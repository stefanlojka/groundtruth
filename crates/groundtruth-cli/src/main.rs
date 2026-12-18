//! `groundtruth`: classify satellite image tiles and scan whole scenes for planes and ships.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use groundtruth::{
    Classifier, Detection, Device, ModelMeta, Prediction, ScanOptions, draw_detections,
};
use image::{Rgb, RgbImage};
use serde::Serialize;

/// Set once stdout stops accepting output, for example when piped into `head`.
static STDOUT_CLOSED: AtomicBool = AtomicBool::new(false);

/// Like `println!`, but a closed pipe silences further output instead of panicking, so
/// the command still finishes its work (such as saving an annotated image). Other stdout
/// errors (such as a full disk when redirecting output) are propagated.
macro_rules! outln {
    ($($arg:tt)*) => {
        write_line(format_args!($($arg)*))
    };
}

fn write_line(line: std::fmt::Arguments) -> Result<()> {
    if STDOUT_CLOSED.load(Ordering::Relaxed) {
        return Ok(());
    }
    match writeln!(std::io::stdout().lock(), "{line}") {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => {
            STDOUT_CLOSED.store(true, Ordering::Relaxed);
            Ok(())
        }
        Err(error) => {
            STDOUT_CLOSED.store(true, Ordering::Relaxed);
            Err(error).context("cannot write to stdout")
        }
    }
}

/// Tiles go through the model in groups of this size when classifying files.
const CLASSIFY_BATCH: usize = 256;

/// Frame colours for annotated scenes, one per `--model` in the order given.
const PALETTE: [Rgb<u8>; 4] =
    [Rgb([255, 64, 64]), Rgb([64, 224, 255]), Rgb([255, 224, 64]), Rgb([224, 96, 255])];

#[derive(Parser)]
#[command(name = "groundtruth", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Which hardware runs the model.
#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    /// CPU in full precision; scores match the Python export exactly.
    Cpu,
    /// Hardware accelerator (CoreML on a Mac); faster, scores differ slightly.
    Fast,
}

impl From<DeviceArg> for Device {
    fn from(arg: DeviceArg) -> Self {
        match arg {
            DeviceArg::Cpu => Device::Cpu,
            DeviceArg::Fast => Device::Accelerated,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Classify image tiles, one verdict per tile.
    Classify {
        /// Model file (`.onnx`) with its `.json` description next to it.
        #[arg(short, long)]
        model: PathBuf,
        /// Tile images, or folders of them.
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Minimum score for a positive verdict [default: the threshold stored with the model].
        #[arg(long)]
        threshold: Option<f32>,
        /// Hardware to run on.
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceArg,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Slide one or more models over a large scene and report what they find.
    Scan {
        /// Model file (`.onnx`). Repeat to look for several things in one pass.
        #[arg(short, long, required = true)]
        model: Vec<PathBuf>,
        /// The scene image to search.
        scene: PathBuf,
        /// Pixels between neighbouring windows [default: a quarter of the tile size].
        #[arg(long)]
        stride: Option<u32>,
        /// Minimum score for a detection [default: the threshold stored with each model].
        #[arg(long)]
        threshold: Option<f32>,
        /// Overlapping detections above this intersection-over-union are merged.
        #[arg(long, default_value_t = 0.2)]
        iou: f32,
        /// How many windows go through the model at once.
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        /// Hardware to run on.
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceArg,
        /// Save a copy of the scene with a frame around each detection.
        #[arg(long, value_name = "FILE")]
        annotate: Option<PathBuf>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Show what a model looks for and how well it did on its test data.
    Info {
        /// Model file (`.onnx`) with its `.json` description next to it.
        model: PathBuf,
    },
}

#[derive(Serialize)]
struct TileResult {
    path: PathBuf,
    #[serde(flatten)]
    prediction: Prediction,
}

#[derive(Serialize)]
struct ScanReport<'a> {
    scene: &'a Path,
    width: u32,
    height: u32,
    detections: &'a [&'a Detection],
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Classify { model, paths, threshold, device, json } => {
            classify(&model, &paths, threshold, device.into(), json)
        }
        Command::Scan {
            model,
            scene,
            stride,
            threshold,
            iou,
            batch_size,
            device,
            annotate,
            json,
        } => {
            let options = ScanOptions { stride, threshold, iou_threshold: iou, batch_size };
            scan(&model, &scene, &options, device.into(), annotate.as_deref(), json)
        }
        Command::Info { model } => info(&model),
    }
}

fn load_model(path: &Path, device: Device) -> Result<Classifier> {
    Classifier::load_on(path, device)
        .with_context(|| format!("cannot load model {}", path.display()))
}

fn load_image(path: &Path) -> Result<RgbImage> {
    let image =
        image::open(path).with_context(|| format!("cannot read image {}", path.display()))?;
    Ok(image.to_rgb8())
}

/// Expand folders into the image files directly inside them, sorted by name.
fn collect_images(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    const EXTENSIONS: [&str; 5] = ["png", "jpg", "jpeg", "tif", "tiff"];
    let mut files = Vec::new();
    for path in paths {
        if !path.is_dir() {
            files.push(path.clone());
            continue;
        }
        let entries =
            std::fs::read_dir(path).with_context(|| format!("cannot list {}", path.display()))?;
        let mut inside = Vec::new();
        for entry in entries {
            let file = entry?.path();
            let is_image = file
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()));
            if is_image && file.is_file() {
                inside.push(file);
            }
        }
        inside.sort();
        files.extend(inside);
    }
    if files.is_empty() {
        bail!("no image files found");
    }
    Ok(files)
}

fn classify(
    model: &Path,
    paths: &[PathBuf],
    threshold: Option<f32>,
    device: Device,
    json: bool,
) -> Result<()> {
    let mut classifier = load_model(model, device)?;
    let threshold = threshold.unwrap_or(classifier.meta().threshold);
    let files = collect_images(paths)?;

    let mut results = Vec::with_capacity(files.len());
    for group in files.chunks(CLASSIFY_BATCH) {
        let tiles = group.iter().map(|p| load_image(p)).collect::<Result<Vec<_>>>()?;
        let predictions = classifier.classify_batch_with_threshold(&tiles, threshold)?;
        for (path, prediction) in group.iter().zip(predictions) {
            results.push(TileResult { path: path.clone(), prediction });
        }
    }

    if json {
        outln!("{}", serde_json::to_string_pretty(&results)?)?;
        return Ok(());
    }
    let label_width = results.iter().map(|r| r.prediction.label.len()).max().unwrap_or(0);
    for r in &results {
        outln!(
            "{:<label_width$}  {:.3}  {}",
            r.prediction.label,
            r.prediction.score,
            r.path.display()
        )?;
    }
    let positives = results.iter().filter(|r| r.prediction.positive).count();
    let meta = classifier.meta();
    outln!(
        "{} tiles: {} {}, {} {}",
        results.len(),
        positives,
        meta.positive_label,
        results.len() - positives,
        meta.negative_label
    )?;
    Ok(())
}

fn scan(
    models: &[PathBuf],
    scene_path: &Path,
    options: &ScanOptions,
    device: Device,
    annotate: Option<&Path>,
    json: bool,
) -> Result<()> {
    // Load models before decoding the scene so bad model paths fail fast.
    let mut classifiers: Vec<(&PathBuf, Classifier)> = models
        .iter()
        .map(|path| load_model(path, device).map(|c| (path, c)))
        .collect::<Result<_>>()?;
    let mut scene = load_image(scene_path)?;
    let mut per_model: Vec<Vec<Detection>> = Vec::with_capacity(classifiers.len());

    for (model_path, classifier) in &mut classifiers {
        let started = Instant::now();
        let detections = classifier
            .scan(&scene, options)
            .with_context(|| format!("scanning with {}", model_path.display()))?;
        if !json {
            outln!(
                "{}: {} found in {:.1}s",
                classifier.meta().task,
                detections.len(),
                started.elapsed().as_secs_f32()
            )?;
        }
        per_model.push(detections);
    }

    let all: Vec<&Detection> = per_model.iter().flat_map(|ds| ds.iter()).collect();
    if json {
        let report = ScanReport {
            scene: scene_path,
            width: scene.width(),
            height: scene.height(),
            detections: &all,
        };
        outln!("{}", serde_json::to_string_pretty(&report)?)?;
    } else if !all.is_empty() {
        let label_width = all.iter().map(|d| d.label.len()).max().unwrap_or(0).max(5);
        outln!("{:<label_width$}  {:>6}  {:>6}  {:>4}  score", "label", "x", "y", "size")?;
        for d in &all {
            outln!(
                "{:<label_width$}  {:>6}  {:>6}  {:>4}  {:.3}",
                d.label,
                d.x,
                d.y,
                d.size,
                d.score
            )?;
        }
    }

    if let Some(path) = annotate {
        for (index, detections) in per_model.iter().enumerate() {
            draw_detections(&mut scene, detections, PALETTE[index % PALETTE.len()], 2);
        }
        scene.save(path).with_context(|| format!("cannot write {}", path.display()))?;
        if !json {
            outln!("wrote {}", path.display())?;
        }
    }
    Ok(())
}

fn info(model: &Path) -> Result<()> {
    let is_json = model.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let sidecar = if is_json {
        model.to_path_buf()
    } else {
        if !model.is_file() {
            bail!("model file {} does not exist", model.display());
        }
        ModelMeta::sidecar_path(model)
    };
    let meta = ModelMeta::load(&sidecar)
        .with_context(|| format!("cannot load model description {}", sidecar.display()))?;
    outln!("task        {}", meta.task)?;
    outln!("labels      {} / {}", meta.positive_label, meta.negative_label)?;
    outln!("tile size   {0}x{0} px", meta.tile_size)?;
    outln!("threshold   {:.3}", meta.threshold)?;
    if let Some(arch) = &meta.arch {
        outln!("network     {arch}")?;
    }
    if let Some(m) = &meta.test_metrics {
        outln!(
            "test set    accuracy {:.4}, precision {:.4}, recall {:.4}, F1 {:.4}",
            m.accuracy,
            m.precision,
            m.recall,
            m.f1
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_images_filters_and_sorts_directory_entries() {
        let dir = std::env::temp_dir()
            .join(format!("groundtruth-cli-test-collect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nested")).unwrap();
        std::fs::write(dir.join("b.PNG"), b"").unwrap();
        std::fs::write(dir.join("a.jpg"), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        std::fs::write(dir.join("nested/c.png"), b"").unwrap();

        let found = collect_images(std::slice::from_ref(&dir)).unwrap();
        let names: Vec<_> =
            found.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect();
        assert_eq!(names, vec!["a.jpg", "b.PNG"]);

        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(collect_images(std::slice::from_ref(&empty)).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

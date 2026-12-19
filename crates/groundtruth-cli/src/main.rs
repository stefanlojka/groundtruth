//! `groundtruth`: classify satellite image tiles and scan whole scenes for planes and ships.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use groundtruth::{
    Classifier, Detection, Device, GeoReference, ModelMeta, Prediction, ScanOptions,
    draw_detections,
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

/// Both datasets are Planet imagery at 3 m per pixel. A scene whose pixels are more than
/// this factor larger or smaller gets a warning: the models have not seen objects that size.
const TRAINED_PIXEL_SIZE_M: f64 = 3.0;
const PIXEL_SIZE_TOLERANCE: f64 = 1.5;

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
        /// Save the detections as GeoJSON, for a GeoTIFF scene.
        #[arg(long, value_name = "FILE")]
        geojson: Option<PathBuf>,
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
    /// The scene's map projection, such as `EPSG:32610`, for a GeoTIFF that names one.
    #[serde(skip_serializing_if = "Option::is_none")]
    crs: Option<String>,
    /// Ground size of a pixel at the centre of the scene, for a GeoTIFF.
    #[serde(skip_serializing_if = "Option::is_none")]
    pixel_size_m: Option<f64>,
    detections: Vec<Located<'a>>,
}

/// A detection, with the longitude and latitude of its centre when the scene has them.
#[derive(Serialize)]
struct Located<'a> {
    #[serde(flatten)]
    detection: &'a Detection,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
}

impl<'a> Located<'a> {
    fn new(detection: &'a Detection, geo: Option<&GeoReference>) -> Self {
        let half = f64::from(detection.size) / 2.0;
        let centre = geo.and_then(|g| {
            g.to_lon_lat(f64::from(detection.x) + half, f64::from(detection.y) + half)
        });
        Self { detection, lon: centre.map(|c| c.0), lat: centre.map(|c| c.1) }
    }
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
            geojson,
            json,
        } => {
            let options = ScanOptions { stride, threshold, iou_threshold: iou, batch_size };
            let outputs =
                Outputs { annotate: annotate.as_deref(), geojson: geojson.as_deref(), json };
            scan(&model, &scene, &options, device.into(), &outputs)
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
    let color = image.color();
    if color.bytes_per_pixel() != color.channel_count() {
        // Scaling, say, 12-bit values stored in 16 bits down to 8 bits gives a nearly black
        // image, which the models would score without complaint.
        bail!(
            "{} has {} bits per channel; the models expect 8-bit colour images, such as \
             Planet's visual products",
            path.display(),
            color.bits_per_pixel() / u16::from(color.channel_count())
        );
    }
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

/// Where `scan` reports its results.
struct Outputs<'a> {
    annotate: Option<&'a Path>,
    geojson: Option<&'a Path>,
    json: bool,
}

fn scan(
    models: &[PathBuf],
    scene_path: &Path,
    options: &ScanOptions,
    device: Device,
    outputs: &Outputs,
) -> Result<()> {
    let json = outputs.json;
    // Load models before decoding the scene so bad model paths fail fast.
    let mut classifiers: Vec<(&PathBuf, Classifier)> = models
        .iter()
        .map(|path| load_model(path, device).map(|c| (path, c)))
        .collect::<Result<_>>()?;
    let mut scene = load_image(scene_path)?;
    let geo = GeoReference::read(scene_path)?;
    if outputs.geojson.is_some() && geo.and_then(|g| g.to_lon_lat(0.0, 0.0)).is_none() {
        bail!(
            "--geojson needs a GeoTIFF scene in WGS 84 (EPSG:4326), a WGS 84 UTM zone or Web \
             Mercator (EPSG:3857); {} {}",
            scene_path.display(),
            match geo.map(|g| g.epsg()) {
                None => "has no georeference".to_string(),
                Some(None) => "does not name its projection".to_string(),
                Some(Some(code)) => format!("is in EPSG:{code}"),
            }
        );
    }
    let pixel_size_m = geo.and_then(|g| {
        g.pixel_size_m(f64::from(scene.width()) / 2.0, f64::from(scene.height()) / 2.0)
    });
    if let Some(size) = pixel_size_m {
        let ratio = size / TRAINED_PIXEL_SIZE_M;
        if !(1.0 / PIXEL_SIZE_TOLERANCE..=PIXEL_SIZE_TOLERANCE).contains(&ratio) {
            eprintln!(
                "warning: {} has {size:.2} m pixels, but the models were trained on \
                 {TRAINED_PIXEL_SIZE_M} m pixels and may miss or invent objects; resample it \
                 to {TRAINED_PIXEL_SIZE_M} m pixels first",
                scene_path.display()
            );
        }
    }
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

    let all: Vec<Located> =
        per_model.iter().flatten().map(|d| Located::new(d, geo.as_ref())).collect();
    if json {
        let report = ScanReport {
            scene: scene_path,
            width: scene.width(),
            height: scene.height(),
            crs: geo.and_then(|g| g.epsg()).map(|code| format!("EPSG:{code}")),
            pixel_size_m,
            detections: all,
        };
        outln!("{}", serde_json::to_string_pretty(&report)?)?;
    } else if !all.is_empty() {
        let label_width = all.iter().map(|d| d.detection.label.len()).max().unwrap_or(0).max(5);
        let located = all.iter().any(|d| d.lon.is_some());
        let place = if located { "         lon         lat" } else { "" };
        outln!("{:<label_width$}  {:>6}  {:>6}  {:>4}  score{place}", "label", "x", "y", "size")?;
        for d in &all {
            let place = match (d.lon, d.lat) {
                (Some(lon), Some(lat)) => format!("  {lon:>10.6}  {lat:>10.6}"),
                _ => String::new(),
            };
            let det = d.detection;
            outln!(
                "{:<label_width$}  {:>6}  {:>6}  {:>4}  {:.3}{place}",
                det.label,
                det.x,
                det.y,
                det.size,
                det.score
            )?;
        }
    }

    if let (Some(path), Some(geo)) = (outputs.geojson, geo) {
        let text = serde_json::to_string_pretty(&geojson(&per_model, &geo))?;
        std::fs::write(path, text + "\n")
            .with_context(|| format!("cannot write {}", path.display()))?;
        if !json {
            outln!("wrote {}", path.display())?;
        }
    }

    if let Some(path) = outputs.annotate {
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

/// The detections as a GeoJSON feature collection of boxes in longitude and latitude.
/// The caller checks that the georeference converts to longitude and latitude.
fn geojson(per_model: &[Vec<Detection>], geo: &GeoReference) -> serde_json::Value {
    let features: Vec<_> = per_model
        .iter()
        .flatten()
        .map(|d| {
            let (x0, y0) = (f64::from(d.x), f64::from(d.y));
            let (x1, y1) = (x0 + f64::from(d.size), y0 + f64::from(d.size));
            // Counter-clockwise on a north-up map, as RFC 7946 asks of an outer ring.
            let ring: Vec<_> = [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]
                .iter()
                .map(|&(col, row)| {
                    let (lon, lat) = geo.to_lon_lat(col, row).expect("checked by the caller");
                    [lon, lat]
                })
                .collect();
            serde_json::json!({
                "type": "Feature",
                "geometry": { "type": "Polygon", "coordinates": [ring] },
                "properties": {
                    "label": d.label, "score": d.score, "x": d.x, "y": d.y, "size": d.size,
                },
            })
        })
        .collect();
    serde_json::json!({ "type": "FeatureCollection", "features": features })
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

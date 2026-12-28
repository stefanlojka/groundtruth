//! `groundtruth`: classify satellite image tiles and scan whole scenes for planes and ships.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use groundtruth::{
    Classifier, Detection, DetectorMeta, Device, GeoReference, ModelMeta, Prediction, ScanOptions,
    draw_detections, optical::OPTICAL_KIND, planes::PLANE_KIND, radar::RADAR_KIND,
};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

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

// After `outln!`, which they use.
mod planes;
mod ships;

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

impl DeviceArg {
    /// The name `--device` takes, as a report records it.
    fn name(self) -> &'static str {
        match self {
            DeviceArg::Cpu => "cpu",
            DeviceArg::Fast => "fast",
        }
    }

    fn from_name(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(DeviceArg::Cpu),
            "fast" => Ok(DeviceArg::Fast),
            other => bail!("the report names an unknown device {other:?}"),
        }
    }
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
    /// Find planes in a scene of an airport.
    ///
    /// The scene is an 8-bit colour image with pixels of about 3 m. Where `scan` slides a
    /// classifier of tiles across a scene, this network marks each plane's centre and box,
    /// and keeps planes parked side by side apart.
    Planes {
        /// The plane detector (`.onnx`) with its `.json` description next to it.
        #[arg(short, long)]
        model: PathBuf,
        /// The scene image to search.
        scene: PathBuf,
        /// Minimum score for a detection [default: the threshold stored with the model].
        #[arg(long)]
        threshold: Option<f32>,
        /// Hardware to run on.
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceArg,
        /// Save a copy of the scene with a frame around each plane.
        #[arg(long, value_name = "FILE")]
        annotate: Option<PathBuf>,
        /// Save the planes as GeoJSON boxes, for a GeoTIFF scene.
        #[arg(long, value_name = "FILE")]
        geojson: Option<PathBuf>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Find ships in a Sentinel-1 radar scene.
    ///
    /// The scene is a folder with VV_dB.tif and VH_dB.tif, the backscatter in dB, and
    /// water.tif, 0 on land, on one grid of 10 m pixels.
    Radar {
        /// The radar model (`.onnx`) with its `.json` description next to it.
        #[arg(short, long)]
        model: PathBuf,
        /// The scene folder.
        scene: PathBuf,
        /// Scene folders of the same place. Detections at spots that were already bright on
        /// earlier days, such as buoys and turbines, are left out. Needs scene.json, with
        /// the time of the pass in `start`, in every folder; later days are never used.
        #[arg(long, num_args = 1.., value_name = "FOLDER")]
        history: Vec<PathBuf>,
        /// Minimum score for a detection [default: the threshold stored with the model].
        #[arg(long)]
        threshold: Option<f32>,
        /// Hardware to run on.
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceArg,
        /// Save the ships as GeoJSON points.
        #[arg(long, value_name = "FILE")]
        geojson: Option<PathBuf>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Find ships in a Sentinel-2 image.
    ///
    /// The scene is a folder with image.tif, the bands B02, B03, B04 and B08 as 16-bit
    /// numbers, clear.tif, 0 under clouds, and water.tif, 0 on land, on one grid of 10 m
    /// pixels.
    Optical {
        /// The optical model (`.onnx`) with its `.json` description next to it.
        #[arg(short, long)]
        model: PathBuf,
        /// The scene folder.
        scene: PathBuf,
        /// Minimum score for a detection [default: the threshold stored with the model].
        #[arg(long)]
        threshold: Option<f32>,
        /// Hardware to run on.
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceArg,
        /// Save the ships as GeoJSON points.
        #[arg(long, value_name = "FILE")]
        geojson: Option<PathBuf>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Repeat a scan or a search from its report and check that it finds the same, with the
    /// same files.
    Verify {
        /// The report: what `scan`, `planes`, `radar` or `optical` printed with `--json`, or
        /// the file they saved with `--geojson`.
        report: PathBuf,
        /// The scene, if it is no longer where the report says.
        #[arg(long)]
        scene: Option<PathBuf>,
        /// The models, in the report's order, if they are no longer where it says.
        #[arg(short, long)]
        model: Vec<PathBuf>,
        /// The earlier scenes of a radar report, in its order, if they are no longer where
        /// it says.
        #[arg(long, num_args = 1.., value_name = "FOLDER")]
        history: Vec<PathBuf>,
        /// Largest difference in a detection's score that still counts as the same.
        #[arg(long, default_value_t = 1e-4)]
        score_tolerance: f32,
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
    provenance: &'a Provenance,
    detections: Vec<Located<'a>>,
}

/// What a scan ran on and with: enough for anyone with the same files to repeat it and
/// check that it finds the same (`groundtruth verify`).
#[derive(Serialize, Deserialize)]
struct Provenance {
    /// This program and its version.
    tool: String,
    /// When the scan finished, in UTC.
    created: String,
    scene: SceneRecord,
    /// One per `--model`, in the order given.
    models: Vec<ModelRecord>,
    /// Overlapping detections above this intersection-over-union were merged.
    iou: f32,
    batch_size: usize,
    /// `cpu` or `fast`, as `--device` takes it.
    device: String,
}

#[derive(Serialize, Deserialize)]
struct SceneRecord {
    path: PathBuf,
    sha256: String,
    width: u32,
    height: u32,
    /// The scene's map projection, such as `EPSG:32610`, for a GeoTIFF that names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    crs: Option<String>,
    /// Ground size of a pixel at the centre of the scene, for a GeoTIFF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pixel_size_m: Option<f64>,
}

#[derive(Serialize, Deserialize)]
struct ModelRecord {
    path: PathBuf,
    sha256: String,
    /// Checksum of the model's `.json` description, which holds its default threshold.
    description_sha256: String,
    task: String,
    tile_size: u32,
    /// The threshold and stride the scan used, given or the model's defaults.
    threshold: f32,
    stride: u32,
    found: usize,
    seconds: f32,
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
            scan(&model, &scene, &options, device, &outputs)
        }
        Command::Planes { model, scene, threshold, device, annotate, geojson, json } => {
            planes::run(&planes::Options {
                model: &model,
                scene: &scene,
                threshold,
                device,
                annotate: annotate.as_deref(),
                geojson: geojson.as_deref(),
                json,
            })
        }
        Command::Radar { model, scene, history, threshold, device, geojson, json } => {
            ships::run(&ships::Options {
                sensor: ships::Sensor::Radar { history: &history },
                model: &model,
                scene: &scene,
                threshold,
                device,
                geojson: geojson.as_deref(),
                json,
            })
        }
        Command::Optical { model, scene, threshold, device, geojson, json } => {
            ships::run(&ships::Options {
                sensor: ships::Sensor::Optical,
                model: &model,
                scene: &scene,
                threshold,
                device,
                geojson: geojson.as_deref(),
                json,
            })
        }
        Command::Verify { report, scene, model, history, score_tolerance } => {
            verify(&report, scene.as_deref(), &model, &history, score_tolerance)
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

/// Fail unless the scene's pixels can be given longitude and latitude, which `--geojson`
/// needs.
fn require_lon_lat(scene_path: &Path, geo: Option<&GeoReference>) -> Result<()> {
    if geo.and_then(|g| g.to_lon_lat(0.0, 0.0)).is_none() {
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
    Ok(())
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
    device_arg: DeviceArg,
    outputs: &Outputs,
) -> Result<()> {
    let json = outputs.json;
    let device = Device::from(device_arg);
    // Load models before decoding the scene so bad model paths fail fast.
    let mut classifiers: Vec<(&PathBuf, Classifier)> = models
        .iter()
        .map(|path| load_model(path, device).map(|c| (path, c)))
        .collect::<Result<_>>()?;
    let mut scene = load_image(scene_path)?;
    let geo = GeoReference::read(scene_path)?;
    if outputs.geojson.is_some() {
        require_lon_lat(scene_path, geo.as_ref())?;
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
    let mut model_records = Vec::with_capacity(classifiers.len());

    for (model_path, classifier) in &mut classifiers {
        let started = Instant::now();
        let detections = classifier
            .scan(&scene, options)
            .with_context(|| format!("scanning with {}", model_path.display()))?;
        let seconds = started.elapsed().as_secs_f32();
        let meta = classifier.meta();
        if !json {
            outln!("{}: {} found in {seconds:.1}s", meta.task, detections.len())?;
        }
        model_records.push(ModelRecord {
            path: model_path.to_path_buf(),
            sha256: sha256(model_path)?,
            description_sha256: sha256(&ModelMeta::sidecar_path(model_path))?,
            task: meta.task.clone(),
            tile_size: meta.tile_size,
            threshold: options.threshold_for(meta),
            stride: options.stride_for(meta.tile_size),
            found: detections.len(),
            seconds,
        });
        per_model.push(detections);
    }
    let provenance = Provenance {
        tool: format!("groundtruth {}", env!("CARGO_PKG_VERSION")),
        created: utc_now(),
        scene: SceneRecord {
            path: scene_path.to_path_buf(),
            sha256: sha256(scene_path)?,
            width: scene.width(),
            height: scene.height(),
            crs: geo.and_then(|g| g.epsg()).map(|code| format!("EPSG:{code}")),
            pixel_size_m,
        },
        models: model_records,
        iou: options.iou_threshold,
        batch_size: options.batch_size,
        device: device_arg.name().to_string(),
    };

    let all: Vec<Located> =
        per_model.iter().flatten().map(|d| Located::new(d, geo.as_ref())).collect();
    if json {
        let report = ScanReport { provenance: &provenance, detections: all };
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
        let text = serde_json::to_string_pretty(&geojson(&per_model, &geo, &provenance))?;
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

/// A GeoJSON feature collection, with the scan's provenance as its `properties`.
#[derive(Serialize)]
struct FeatureCollection<'a> {
    r#type: &'static str,
    properties: CollectionProperties<'a>,
    features: Vec<Feature<'a>>,
}

#[derive(Serialize)]
struct CollectionProperties<'a> {
    provenance: &'a Provenance,
}

#[derive(Serialize)]
struct Feature<'a> {
    r#type: &'static str,
    geometry: Polygon,
    properties: &'a Detection,
}

#[derive(Serialize)]
struct Polygon {
    r#type: &'static str,
    coordinates: [Vec<[f64; 2]>; 1],
}

impl Polygon {
    /// The box from `x0`, `y0` to `x1`, `y1` in pixels, in longitude and latitude. The
    /// caller checks that the georeference converts to them.
    fn around([x0, y0, x1, y1]: [f64; 4], geo: &GeoReference) -> Self {
        // Counter-clockwise on a north-up map, as RFC 7946 asks of an outer ring.
        let ring = [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]
            .iter()
            .map(|&(col, row)| {
                let (lon, lat) = geo.to_lon_lat(col, row).expect("checked by the caller");
                [lon, lat]
            })
            .collect();
        Self { r#type: "Polygon", coordinates: [ring] }
    }
}

/// The detections as a GeoJSON feature collection of boxes in longitude and latitude.
/// The caller checks that the georeference converts to longitude and latitude. Written
/// with types rather than `json!`, which would turn the `f32` scores into `f64` noise.
fn geojson<'a>(
    per_model: &'a [Vec<Detection>],
    geo: &GeoReference,
    provenance: &'a Provenance,
) -> FeatureCollection<'a> {
    let features = per_model
        .iter()
        .flatten()
        .map(|d| {
            let (x0, y0) = (f64::from(d.x), f64::from(d.y));
            let (x1, y1) = (x0 + f64::from(d.size), y0 + f64::from(d.size));
            Feature {
                r#type: "Feature",
                geometry: Polygon::around([x0, y0, x1, y1], geo),
                properties: d,
            }
        })
        .collect();
    FeatureCollection {
        r#type: "FeatureCollection",
        properties: CollectionProperties { provenance },
        features,
    }
}

/// The SHA-256 checksum of a file, in hexadecimal.
fn sha256(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut hash = hmac_sha256::Hash::new();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).with_context(|| format!("reading {}", path.display()))?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// The current time in UTC, as RFC 3339 to the second.
fn utc_now() -> String {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (year, month, day) = civil_from_days((seconds / 86_400) as i64);
    let rest = seconds % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// Year, month and day of a count of days since 1970-01-01, in the Gregorian calendar
/// (Howard Hinnant's `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153; // March is 0
    let day = (day_of_year - (153 * month_index + 2) / 5 + 1) as u32;
    let month = if month_index < 10 { month_index + 3 } else { month_index - 9 } as u32;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// A detection as a report records it: what and where, and its score.
#[derive(Deserialize)]
struct Recorded {
    label: String,
    x: u32,
    y: u32,
    size: u32,
    score: f32,
}

/// A report as written: `--json` output or a `--geojson` file, of `scan`, `planes`, `radar`
/// or `optical`.
struct Report {
    provenance: serde_json::Value,
    detections: Vec<serde_json::Value>,
    /// What `radar --history` left out; only its JSON output lists it.
    left_out: Option<Vec<serde_json::Value>>,
}

fn read_report(path: &Path) -> Result<Report> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("{} is not JSON", path.display()))?;
    let report = if value["type"] == "FeatureCollection" {
        let detections = value["features"]
            .as_array()
            .map(|features| features.iter().map(|f| f["properties"].clone()).collect())
            .unwrap_or_default();
        let provenance = value["properties"]["provenance"].clone();
        Report { provenance, detections, left_out: None }
    } else {
        Report {
            provenance: value["provenance"].clone(),
            detections: value["detections"].as_array().cloned().unwrap_or_default(),
            left_out: value["left_out"].as_array().cloned(),
        }
    };
    if report.provenance.is_null() {
        bail!("{} has no provenance: it was not written by `groundtruth`", path.display());
    }
    Ok(report)
}

/// Check a file against the checksum a report gives for it; prints the outcome.
fn check_file(kind: &str, path: &Path, expected: &str) -> Result<bool> {
    let actual = sha256(path)?;
    let same = actual == expected;
    let verdict = if same { "same" } else { "DIFFERENT" };
    outln!("{kind:<6} {verdict:<9} sha256 {actual}  {}", path.display())?;
    Ok(same)
}

fn verify(
    report_path: &Path,
    scene: Option<&Path>,
    models: &[PathBuf],
    history: &[PathBuf],
    score_tolerance: f32,
) -> Result<()> {
    let Report { provenance, detections, left_out } = read_report(report_path)?;
    // A scan's report doesn't say what kind it is; the others do.
    if provenance["kind"] == planes::REPORT_KIND {
        if !history.is_empty() {
            bail!("--history is only for radar reports; {} is of planes", report_path.display());
        }
        return planes::verify(planes::Repeat {
            report: report_path,
            provenance,
            detections,
            scene,
            models,
            score_tolerance,
        });
    }
    if !provenance["kind"].is_null() {
        return ships::verify(ships::Repeat {
            report: report_path,
            provenance,
            detections,
            left_out,
            scene,
            models,
            history,
            score_tolerance,
        });
    }
    if !history.is_empty() {
        bail!("--history is only for radar reports; {} is a scan's", report_path.display());
    }
    let provenance: Provenance = serde_json::from_value(provenance)
        .with_context(|| format!("cannot read the provenance in {}", report_path.display()))?;
    let recorded: Vec<Recorded> = detections
        .into_iter()
        .map(serde_json::from_value)
        .collect::<Result<_, _>>()
        .with_context(|| format!("cannot read the detections in {}", report_path.display()))?;
    if !models.is_empty() && models.len() != provenance.models.len() {
        bail!(
            "the report has {} models, but {} were given with --model",
            provenance.models.len(),
            models.len()
        );
    }
    outln!("report {} by {}, {}", report_path.display(), provenance.tool, provenance.created)?;
    let scene_path = scene.unwrap_or(&provenance.scene.path);
    let mut same = check_file("scene", scene_path, &provenance.scene.sha256)?;
    let model_paths: Vec<&Path> = if models.is_empty() {
        provenance.models.iter().map(|m| m.path.as_path()).collect()
    } else {
        models.iter().map(PathBuf::as_path).collect()
    };
    for (path, record) in model_paths.iter().zip(&provenance.models) {
        same &= check_file("model", path, &record.sha256)?;
        let description = ModelMeta::sidecar_path(path);
        same &= check_file("model", &description, &record.description_sha256)?;
    }
    if !same {
        bail!("the files differ from the ones scanned, so the scan cannot be repeated");
    }

    let device = Device::from(DeviceArg::from_name(&provenance.device)?);
    let image = load_image(scene_path)?;
    // Every score found for a window: two models with the same label can find the same one,
    // and a report doesn't say which model a detection came from.
    let mut found: BTreeMap<_, Vec<f32>> = BTreeMap::new();
    for (path, record) in model_paths.iter().zip(&provenance.models) {
        let options = ScanOptions {
            stride: Some(record.stride),
            threshold: Some(record.threshold),
            iou_threshold: provenance.iou,
            batch_size: provenance.batch_size,
        };
        let mut classifier = load_model(path, device)?;
        for d in classifier.scan(&image, &options)? {
            found.entry((d.label, d.x, d.y, d.size)).or_default().push(d.score);
        }
    }
    let mut matched = 0;
    let mut largest_difference = 0.0_f32;
    let mut problems = Vec::new();
    for r in &recorded {
        // Of the scores found for this window and not yet paired, the closest.
        let scores = found.get_mut(&(r.label.clone(), r.x, r.y, r.size));
        let closest = scores.and_then(|scores| {
            let nearest = (0..scores.len()).min_by(|&a, &b| {
                (scores[a] - r.score).abs().total_cmp(&(scores[b] - r.score).abs())
            })?;
            Some(scores.swap_remove(nearest))
        });
        match closest {
            Some(score) if (score - r.score).abs() <= score_tolerance => {
                matched += 1;
                largest_difference = largest_difference.max((score - r.score).abs());
            }
            Some(score) => problems.push(format!(
                "{} at ({}, {}) scores {score:.6}, not {:.6}",
                r.label, r.x, r.y, r.score
            )),
            None => problems.push(format!("{} at ({}, {}) is not found again", r.label, r.x, r.y)),
        }
    }
    for ((label, x, y, _), scores) in &found {
        for _ in scores {
            problems.push(format!("{label} at ({x}, {y}) is found, but not in the report"));
        }
    }
    for problem in &problems {
        outln!("  {problem}")?;
    }
    outln!(
        "detections: {matched} of {} found again, scores within {largest_difference:.2e}",
        recorded.len()
    )?;
    if !problems.is_empty() {
        bail!("the scan finds something other than the report");
    }
    outln!("verified")?;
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
    let problem = || format!("cannot load model description {}", sidecar.display());
    let text = std::fs::read_to_string(&sidecar).with_context(problem)?;
    let kind = serde_json::from_str::<serde_json::Value>(&text).with_context(problem)?;
    let whole_scenes = [
        (PLANE_KIND, "in scenes of airports (`groundtruth planes`)"),
        (RADAR_KIND, "in radar scenes (`groundtruth radar`)"),
        (OPTICAL_KIND, "in Sentinel-2 images (`groundtruth optical`)"),
    ];
    if let Some((kind, where_)) = whole_scenes.into_iter().find(|(k, _)| kind["kind"] == *k) {
        let meta = DetectorMeta::load(&sidecar, kind).with_context(problem)?;
        outln!("task        {}", meta.task)?;
        outln!("finds       {} {where_}", meta.label)?;
        outln!("pixel size  {} m", meta.pixel_size_m)?;
        outln!("threshold   {:.3}", meta.threshold)?;
        for credit in &meta.credits {
            outln!("credit      {credit}")?;
        }
        return Ok(());
    }
    let meta = ModelMeta::load(&sidecar).with_context(problem)?;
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
    fn days_since_1970_become_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(20_807), (2026, 12, 20));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }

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

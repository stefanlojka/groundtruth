//! `groundtruth radar` and `groundtruth optical`: find ships in a Sentinel-1 radar scene or a
//! Sentinel-2 image, and report them the same way.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use groundtruth::radar::{EarlierDays, earlier_days, scene_day};
use groundtruth::{
    COAST_M, DetectorMeta, GeoReference, ModelMeta, OpticalDetector, OpticalScene, RadarDetector,
    RadarScene, ShipDetection,
};
use serde::Serialize;

use crate::{DeviceArg, PIXEL_SIZE_TOLERANCE, sha256, utc_now, write_line};

/// What took the scene.
pub enum Sensor<'a> {
    /// Sentinel-1 radar, with earlier scenes to compare with.
    Radar { history: &'a [PathBuf] },
    /// Sentinel-2 images.
    Optical,
}

impl Sensor<'_> {
    /// What a report's provenance says it is, so that `verify` can tell it from a `scan`'s.
    pub const REPORT_KINDS: [&str; 2] = ["radar", "optical"];

    fn report_kind(&self) -> &'static str {
        Self::REPORT_KINDS[usize::from(matches!(self, Self::Optical))]
    }

    /// The files of a scene folder.
    fn files(&self) -> &'static [&'static str] {
        match self {
            Self::Radar { .. } => &RadarScene::FILES,
            Self::Optical => &OpticalScene::FILES,
        }
    }
}

pub struct Options<'a> {
    pub sensor: Sensor<'a>,
    pub model: &'a Path,
    pub scene: &'a Path,
    pub threshold: Option<f32>,
    pub device: DeviceArg,
    pub geojson: Option<&'a Path>,
    pub json: bool,
}

/// What a search ran on and with.
#[derive(Serialize)]
struct Provenance {
    kind: &'static str,
    tool: String,
    created: String,
    scene: FolderRecord,
    model: ModelRecord,
    /// The earlier scenes that showed at least one detection's spot; only for radar.
    #[serde(skip_serializing_if = "Option::is_none")]
    history: Option<Vec<FolderRecord>>,
    /// Ships closer to land than this were not looked for.
    coast_m: f64,
    device: &'static str,
}

#[derive(Serialize)]
struct FolderRecord {
    path: PathBuf,
    /// The day the satellite passed, when `--history` needed it.
    #[serde(skip_serializing_if = "Option::is_none")]
    day: Option<String>,
    files: Vec<FileRecord>,
}

#[derive(Serialize)]
struct FileRecord {
    name: &'static str,
    sha256: String,
}

impl FolderRecord {
    fn new(folder: &Path, names: &[&'static str], day: Option<String>) -> Result<Self> {
        let record = |&name| Ok(FileRecord { name, sha256: sha256(&folder.join(name))? });
        let files = names.iter().map(record).collect::<Result<_>>()?;
        Ok(Self { path: folder.to_path_buf(), day, files })
    }
}

#[derive(Serialize)]
struct ModelRecord {
    path: PathBuf,
    sha256: String,
    description_sha256: String,
    task: String,
    threshold: f32,
}

#[derive(Serialize)]
struct Ship<'a> {
    #[serde(flatten)]
    detection: &'a ShipDetection,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
    /// What earlier scenes show at its spot, with `--history`.
    #[serde(flatten)]
    earlier: Option<EarlierDays>,
}

#[derive(Serialize)]
struct Report<'a> {
    provenance: &'a Provenance,
    detections: &'a [Ship<'a>],
    /// Detections at spots that were bright on earlier days: fixed objects, or ships at
    /// anchor since.
    #[serde(skip_serializing_if = "Option::is_none")]
    left_out: Option<&'a [Ship<'a>]>,
}

/// What a network found in a scene.
struct Search {
    found: Vec<ShipDetection>,
    seconds: f32,
    meta: DetectorMeta,
    geo: GeoReference,
    /// With `--history`.
    earlier: Option<Earlier>,
}

struct Earlier {
    /// The scene's own day.
    day: String,
    /// What earlier scenes show at each detection's spot.
    spots: Vec<EarlierDays>,
    /// The folders that showed any.
    used: Vec<PathBuf>,
}

fn search_radar(options: &Options, history: &[PathBuf]) -> Result<Search> {
    let mut detector = RadarDetector::load_on(options.model, options.device.into())
        .with_context(|| format!("cannot load model {}", options.model.display()))?;
    let day = if history.is_empty() { None } else { Some(scene_day(options.scene)?) };
    let scene = RadarScene::read(options.scene)
        .with_context(|| format!("cannot read scene {}", options.scene.display()))?;
    let (geo, meta) = (*scene.geo(), detector.meta().clone());
    check_grid(options, &geo, (scene.width(), scene.height()), &meta)?;
    let started = Instant::now();
    let found = detector.detect(&scene, options.threshold)?;
    let seconds = started.elapsed().as_secs_f32();
    let earlier = match day {
        Some(day) => {
            let (spots, used) = earlier_days(&scene, &day, &found, history)
                .context("cannot compare with the earlier scenes")?;
            Some(Earlier { day, spots, used })
        }
        None => None,
    };
    Ok(Search { found, seconds, meta, geo, earlier })
}

fn search_optical(options: &Options) -> Result<Search> {
    let mut detector = OpticalDetector::load_on(options.model, options.device.into())
        .with_context(|| format!("cannot load model {}", options.model.display()))?;
    let scene = OpticalScene::read(options.scene)
        .with_context(|| format!("cannot read scene {}", options.scene.display()))?;
    let (geo, meta) = (*scene.geo(), detector.meta().clone());
    check_grid(options, &geo, (scene.width(), scene.height()), &meta)?;
    if scene.sea_km2() == 0.0 {
        eprintln!(
            "warning: {} shows no sea under a clear sky at least {COAST_M} m from land, where \
             ships are looked for",
            options.scene.display()
        );
    }
    let started = Instant::now();
    let found = detector.detect(&scene, options.threshold)?;
    let seconds = started.elapsed().as_secs_f32();
    Ok(Search { found, seconds, meta, geo, earlier: None })
}

/// Fail if the scene can't be placed on the map but should be; warn if its pixels have
/// another size than the network was trained on.
fn check_grid(
    options: &Options,
    geo: &GeoReference,
    (width, height): (usize, usize),
    meta: &DetectorMeta,
) -> Result<()> {
    if options.geojson.is_some() && geo.to_lon_lat(0.0, 0.0).is_none() {
        bail!("--geojson needs a scene in WGS 84, a WGS 84 UTM zone or Web Mercator");
    }
    let trained_m = meta.pixel_size_m;
    if let Some(size) = geo.pixel_size_m(width as f64 / 2.0, height as f64 / 2.0)
        && !(1.0 / PIXEL_SIZE_TOLERANCE..=PIXEL_SIZE_TOLERANCE).contains(&(size / trained_m))
    {
        eprintln!(
            "warning: {} has {size:.2} m pixels, but the model was trained on {trained_m} m \
             pixels and may miss or invent ships",
            options.scene.display()
        );
    }
    Ok(())
}

pub fn run(options: &Options) -> Result<()> {
    let Search { found, seconds, meta, geo, earlier } = match options.sensor {
        Sensor::Radar { history } => search_radar(options, history)?,
        Sensor::Optical => search_optical(options)?,
    };
    let spots = match &earlier {
        Some(earlier) => earlier.spots.iter().copied().map(Some).collect(),
        None => vec![None; found.len()],
    };
    let ship = |(detection, earlier): (_, Option<EarlierDays>)| {
        let detection: &ShipDetection = detection;
        let place = geo.to_lon_lat(detection.x, detection.y);
        Ship { detection, lon: place.map(|p| p.0), lat: place.map(|p| p.1), earlier }
    };
    let (left_out, ships): (Vec<_>, Vec<_>) = found
        .iter()
        .zip(spots)
        .map(ship)
        .partition(|s| s.earlier.is_some_and(|earlier| earlier.is_fixed()));

    // Checksums take a while on scenes this large, so only a report gets them.
    let provenance = if options.json || options.geojson.is_some() {
        let files = options.sensor.files();
        let used = earlier.as_ref().map_or(&[][..], |e| &e.used);
        let history = used
            .iter()
            .map(|folder| FolderRecord::new(folder, files, Some(scene_day(folder)?)))
            .collect::<Result<_>>()?;
        Some(Provenance {
            kind: options.sensor.report_kind(),
            tool: format!("groundtruth {}", env!("CARGO_PKG_VERSION")),
            created: utc_now(),
            scene: FolderRecord::new(
                options.scene,
                files,
                earlier.as_ref().map(|e| e.day.clone()),
            )?,
            model: ModelRecord {
                path: options.model.to_path_buf(),
                sha256: sha256(options.model)?,
                description_sha256: sha256(&ModelMeta::sidecar_path(options.model))?,
                task: meta.task.clone(),
                threshold: options.threshold.unwrap_or(meta.threshold),
            },
            history: matches!(options.sensor, Sensor::Radar { .. }).then_some(history),
            coast_m: COAST_M,
            device: options.device.name(),
        })
    } else {
        None
    };

    if let (true, Some(provenance)) = (options.json, &provenance) {
        let left_out = earlier.is_some().then_some(&*left_out);
        let report = Report { provenance, detections: &ships, left_out };
        outln!("{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        outln!("{}: {} found in {seconds:.1}s", meta.task, found.len())?;
        if let Some(earlier) = &earlier {
            outln!(
                "{} left out: their spots were bright in earlier scenes ({} used)",
                left_out.len(),
                earlier.used.len()
            )?;
        }
        if !ships.is_empty() {
            outln!("{:>9}  {:>9}  length  score         lon         lat", "x", "y")?;
        }
        for s in &ships {
            let d = s.detection;
            let place = match (s.lon, s.lat) {
                (Some(lon), Some(lat)) => format!("  {lon:>10.6}  {lat:>10.6}"),
                _ => String::new(),
            };
            outln!("{:>9.1}  {:>9.1}  {:>4.0} m  {:.3}{place}", d.x, d.y, d.length_m, d.score)?;
        }
    }
    if let (Some(path), Some(provenance)) = (options.geojson, &provenance) {
        let text = serde_json::to_string_pretty(&geojson(&ships, provenance))?;
        std::fs::write(path, text + "\n")
            .with_context(|| format!("cannot write {}", path.display()))?;
        if !options.json {
            outln!("wrote {}", path.display())?;
        }
    }
    Ok(())
}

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
    geometry: Point,
    properties: &'a Ship<'a>,
}

#[derive(Serialize)]
struct Point {
    r#type: &'static str,
    coordinates: [f64; 2],
}

/// The ships as GeoJSON points. The caller checks that the scene has longitude and latitude.
fn geojson<'a>(ships: &'a [Ship], provenance: &'a Provenance) -> FeatureCollection<'a> {
    let feature = |ship: &'a Ship| {
        let coordinates = [ship.lon?, ship.lat?];
        let geometry = Point { r#type: "Point", coordinates };
        Some(Feature { r#type: "Feature", geometry, properties: ship })
    };
    FeatureCollection {
        r#type: "FeatureCollection",
        properties: CollectionProperties { provenance },
        features: ships.iter().filter_map(feature).collect(),
    }
}

//! `groundtruth radar` and `groundtruth optical`: find ships in a Sentinel-1 radar scene or a
//! Sentinel-2 image, and report them the same way. `groundtruth verify` repeats a search
//! from its report.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use groundtruth::radar::{EarlierDays, earlier_days, scene_day};
use groundtruth::{
    COAST_M, DetectorMeta, GeoReference, ModelMeta, OpticalDetector, OpticalScene, RadarDetector,
    RadarScene, ShipDetection,
};
use serde::{Deserialize, Serialize};

use crate::{DeviceArg, PIXEL_SIZE_TOLERANCE, check_file, sha256, utc_now, write_line};

/// What took the scene.
pub enum Sensor<'a> {
    /// Sentinel-1 radar, with earlier scenes to compare with.
    Radar { history: &'a [PathBuf] },
    /// Sentinel-2 images.
    Optical,
}

impl Sensor<'_> {
    /// What a report's provenance says it is, so that `verify` can tell it from a `scan`'s.
    fn report_kind(&self) -> &'static str {
        match self {
            Self::Radar { .. } => "radar",
            Self::Optical => "optical",
        }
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

/// What a search ran on and with: enough to repeat it (`verify`).
#[derive(Serialize, Deserialize)]
struct Provenance {
    kind: String,
    tool: String,
    created: String,
    scene: FolderRecord,
    model: ModelRecord,
    /// The earlier scenes that showed at least one detection's spot; only for radar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    history: Option<Vec<FolderRecord>>,
    /// Ships closer to land than this were not looked for.
    coast_m: f64,
    device: String,
}

#[derive(Serialize, Deserialize)]
struct FolderRecord {
    path: PathBuf,
    /// The day the satellite passed, when `--history` needed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    day: Option<String>,
    files: Vec<FileRecord>,
}

#[derive(Serialize, Deserialize)]
struct FileRecord {
    name: String,
    sha256: String,
}

impl FolderRecord {
    fn new(folder: &Path, names: &[&str], day: Option<String>) -> Result<Self> {
        let record = |&name: &&str| {
            Ok(FileRecord { name: name.to_owned(), sha256: sha256(&folder.join(name))? })
        };
        let files = names.iter().map(record).collect::<Result<_>>()?;
        Ok(Self { path: folder.to_path_buf(), day, files })
    }

    /// Check the folder at `path` against this record: each file's checksum, and the day if
    /// the record has one. Prints the outcomes. A report is not trusted, so one that lists
    /// other files than a scene's own is refused instead of read.
    fn check(&self, kind: &str, path: &Path, sensor: &Sensor) -> Result<bool> {
        if !self.files.iter().map(|f| f.name.as_str()).eq(sensor.files().iter().copied()) {
            bail!("the report does not list the files of a {} scene", sensor.report_kind());
        }
        let mut same = true;
        for file in &self.files {
            same &= check_file(kind, &path.join(&file.name), &file.sha256)?;
        }
        if let Some(expected) = &self.day {
            let day = scene_day(path)?;
            let verdict = if day == *expected { "same" } else { "DIFFERENT" };
            same &= day == *expected;
            outln!("{kind:<6} {verdict:<9} day {day}  {}", path.join("scene.json").display())?;
        }
        Ok(same)
    }
}

/// The model of a search, and the threshold the search used.
#[derive(Serialize, Deserialize)]
pub struct ModelRecord {
    pub path: PathBuf,
    pub sha256: String,
    /// Checksum of the model's `.json` description, which holds its default threshold.
    pub description_sha256: String,
    pub task: String,
    pub threshold: f32,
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
            kind: options.sensor.report_kind().to_owned(),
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
            device: options.device.name().to_owned(),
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

/// A report as `verify` read it, and where its files are now if they have moved.
pub struct Repeat<'a> {
    pub report: &'a Path,
    pub provenance: serde_json::Value,
    pub detections: Vec<serde_json::Value>,
    /// What `--history` left out; only a JSON report lists it.
    pub left_out: Option<Vec<serde_json::Value>>,
    pub scene: Option<&'a Path>,
    pub models: &'a [PathBuf],
    pub history: &'a [PathBuf],
    pub score_tolerance: f32,
}

/// A ship as a report records it.
#[derive(Deserialize)]
struct Recorded {
    x: f64,
    y: f64,
    length_m: f32,
    score: f32,
    #[serde(flatten)]
    earlier: Option<EarlierDays>,
}

/// A ship of a report or of the repeated search, to compare the two by.
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    x: f64,
    y: f64,
    length_m: f32,
    score: f32,
    earlier: Option<EarlierDays>,
    /// Left out for what earlier scenes show at its spot.
    left_out: bool,
}

/// A repeated search places a ship within this of where the report has it, in pixels.
const SAME_SPOT_PX: f64 = 0.5;
/// And gives it this length at most apart, in meters.
const LENGTH_TOLERANCE_M: f32 = 1.0;

#[derive(Debug, Default, PartialEq)]
struct Comparison {
    /// Recorded ships found again as recorded: those kept, and those left out.
    again: [usize; 2],
    largest_difference: f32,
    problems: Vec<String>,
}

/// Compare the ships a report records with those the repeated search finds.
fn compare(recorded: &[Entry], found: &[Entry], score_tolerance: f32) -> Comparison {
    let mut result = Comparison::default();
    let mut unpaired: Vec<&Entry> = found.iter().collect();
    let days = |e: Option<EarlierDays>| {
        e.map_or("no".to_owned(), |e| format!("{} of {}", e.bright_days, e.earlier_days))
    };
    let list = |left_out| if left_out { "left out" } else { "kept" };
    for r in recorded {
        let at = format!("ship at ({:.1}, {:.1})", r.x, r.y);
        let distance = |f: &Entry| (f.x - r.x).hypot(f.y - r.y);
        let nearest = (0..unpaired.len())
            .min_by(|&a, &b| distance(unpaired[a]).total_cmp(&distance(unpaired[b])))
            .filter(|&i| distance(unpaired[i]) <= SAME_SPOT_PX);
        let Some(nearest) = nearest else {
            result.problems.push(format!("{at} is not found again"));
            continue;
        };
        let f = unpaired.swap_remove(nearest);
        let before = result.problems.len();
        let difference = (f.score - r.score).abs();
        if difference > score_tolerance {
            result.problems.push(format!("{at} scores {:.6}, not {:.6}", f.score, r.score));
        }
        if (f.length_m - r.length_m).abs() > LENGTH_TOLERANCE_M {
            let lengths = format!("is {:.0} m long, not {:.0} m", f.length_m, r.length_m);
            result.problems.push(format!("{at} {lengths}"));
        }
        if f.earlier != r.earlier {
            let (found, recorded) = (days(f.earlier), days(r.earlier));
            result
                .problems
                .push(format!("{at} was bright on {found} earlier days, not {recorded}"));
        }
        if f.left_out != r.left_out {
            let lists = format!("is {}, not {}", list(f.left_out), list(r.left_out));
            result.problems.push(format!("{at} {lists}"));
        }
        if result.problems.len() == before {
            result.again[usize::from(r.left_out)] += 1;
            result.largest_difference = result.largest_difference.max(difference);
        }
    }
    for f in unpaired {
        let problem = format!("ship at ({:.1}, {:.1}) is found, but not in the report", f.x, f.y);
        result.problems.push(problem);
    }
    result
}

/// Repeat a radar or optical search from its report and check that it finds the same, with
/// the same files.
pub fn verify(repeat: Repeat) -> Result<()> {
    let report = repeat.report.display();
    let provenance: Provenance = serde_json::from_value(repeat.provenance)
        .with_context(|| format!("cannot read the provenance in {report}"))?;
    let entries = |list: Vec<serde_json::Value>, left_out| {
        let entry = |value| {
            let Recorded { x, y, length_m, score, earlier } = serde_json::from_value(value)?;
            Ok(Entry { x, y, length_m, score, earlier, left_out })
        };
        list.into_iter()
            .map(entry)
            .collect::<serde_json::Result<Vec<_>>>()
            .with_context(|| format!("cannot read the detections in {report}"))
    };
    let lists_left_out = repeat.left_out.is_some();
    let mut recorded = entries(repeat.detections, false)?;
    recorded.extend(entries(repeat.left_out.unwrap_or_default(), true)?);

    let is_radar = match provenance.kind.as_str() {
        "radar" => true,
        "optical" => false,
        other => bail!("{report} is a {other} report, which this version cannot repeat"),
    };
    if !is_radar && !repeat.history.is_empty() {
        bail!("--history is only for radar reports; {report} is an optical one");
    }
    if repeat.models.len() > 1 {
        bail!("the report has one model, but {} were given with --model", repeat.models.len());
    }
    let earlier = provenance.history.as_deref().unwrap_or_default();
    if !repeat.history.is_empty() && repeat.history.len() != earlier.len() {
        bail!(
            "the report has {} earlier scenes, but {} were given with --history",
            earlier.len(),
            repeat.history.len()
        );
    }
    if provenance.coast_m != COAST_M {
        bail!(
            "the report looked for ships from {} m off land, this version from {COAST_M} m",
            provenance.coast_m
        );
    }
    let history: Vec<PathBuf> = if repeat.history.is_empty() {
        earlier.iter().map(|folder| folder.path.clone()).collect()
    } else {
        repeat.history.to_vec()
    };
    let sensor = if is_radar { Sensor::Radar { history: &history } } else { Sensor::Optical };
    let scene = repeat.scene.unwrap_or(&provenance.scene.path);
    let model = repeat.models.first().unwrap_or(&provenance.model.path);

    outln!("report {report} by {}, {}", provenance.tool, provenance.created)?;
    let mut same = provenance.scene.check("scene", scene, &sensor)?;
    same &= check_file("model", model, &provenance.model.sha256)?;
    let description = ModelMeta::sidecar_path(model);
    same &= check_file("model", &description, &provenance.model.description_sha256)?;
    for (folder, record) in history.iter().zip(earlier) {
        same &= record.check("older", folder, &sensor)?;
    }
    if !same {
        bail!("the files differ from the ones searched, so the search cannot be repeated");
    }

    // A report with a day for its scene was made with `--history`, even if no earlier
    // scene showed any of its spots.
    let with_history = provenance.scene.day.is_some();
    let options = Options {
        sensor,
        model,
        scene,
        threshold: Some(provenance.model.threshold),
        device: DeviceArg::from_name(&provenance.device)?,
        geojson: None,
        json: false,
    };
    let Search { found, earlier, .. } = match options.sensor {
        Sensor::Radar { history } => search_radar(&options, history)?,
        Sensor::Optical => search_optical(&options)?,
    };
    let spots: Vec<Option<EarlierDays>> = match earlier {
        Some(earlier) => earlier.spots.into_iter().map(Some).collect(),
        None => vec![with_history.then(EarlierDays::default); found.len()],
    };
    let found: Vec<Entry> = found
        .iter()
        .zip(spots)
        .map(|(d, earlier)| {
            let left_out = earlier.is_some_and(|earlier| earlier.is_fixed());
            Entry { x: d.x, y: d.y, length_m: d.length_m, score: d.score, earlier, left_out }
        })
        // A GeoJSON file holds only the ships kept.
        .filter(|entry| lists_left_out || !entry.left_out)
        .collect();

    let Comparison { again, largest_difference, problems } =
        compare(&recorded, &found, repeat.score_tolerance);
    for problem in &problems {
        outln!("  {problem}")?;
    }
    let left_out = recorded.iter().filter(|r| r.left_out).count();
    outln!(
        "detections: {} of {} found again, scores within {largest_difference:.2e}",
        again[0],
        recorded.len() - left_out
    )?;
    if lists_left_out {
        outln!("left out: {} of {left_out} found again", again[1])?;
    }
    if !problems.is_empty() {
        bail!("the search finds something other than the report");
    }
    outln!("verified")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(x: f64, score: f32) -> Entry {
        Entry { x, y: 10.0, length_m: 80.0, score, earlier: None, left_out: false }
    }

    #[test]
    fn ships_are_compared_by_place_then_by_what_was_recorded() {
        let found = [entry(10.0, 0.9), entry(20.0, 0.8), entry(21.0, 0.7)];
        // The same ships in another order, a hair off: all found again.
        let recorded = [entry(21.0, 0.7), entry(20.2, 0.8), entry(10.0, 0.9 + 5e-5)];
        let same = compare(&recorded, &found, 1e-4);
        assert_eq!((same.again, same.problems.len()), ([3, 0], 0));
        assert!((same.largest_difference - 5e-5).abs() < 1e-6);

        // Each kind of difference is named, and such a ship doesn't count as found again.
        let days = |bright_days| Some(EarlierDays { earlier_days: 4, bright_days });
        let recorded = [
            entry(10.0, 0.5),
            Entry { length_m: 82.0, ..entry(20.0, 0.8) },
            Entry { earlier: days(2), left_out: true, ..entry(21.0, 0.7) },
            entry(40.0, 0.6),
        ];
        let found = [
            found[0].clone(),
            found[1].clone(),
            Entry { earlier: days(0), ..entry(21.0, 0.7) },
            entry(60.0, 0.6),
        ];
        let differs = compare(&recorded, &found, 1e-4);
        assert_eq!(differs.again, [0, 0]);
        assert_eq!(
            differs.problems,
            [
                "ship at (10.0, 10.0) scores 0.900000, not 0.500000",
                "ship at (20.0, 10.0) is 80 m long, not 82 m",
                "ship at (21.0, 10.0) was bright on 0 of 4 earlier days, not 2 of 4",
                "ship at (21.0, 10.0) is kept, not left out",
                "ship at (40.0, 10.0) is not found again",
                "ship at (60.0, 10.0) is found, but not in the report",
            ]
        );
    }
}

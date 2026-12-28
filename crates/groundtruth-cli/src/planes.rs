//! `groundtruth planes`: find planes in a scene of an airport with the plane detector, which
//! marks each plane's centre and box. `groundtruth verify` repeats a search from its report.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use groundtruth::{GeoReference, ModelMeta, PlaneDetection, PlaneDetector, draw_boxes};
use serde::{Deserialize, Serialize};

use crate::ships::ModelRecord;
use crate::{
    DeviceArg, PALETTE, PIXEL_SIZE_TOLERANCE, Polygon, SceneRecord, check_file, load_image,
    require_lon_lat, sha256, utc_now, write_line,
};

/// What a report's provenance says it is, so that `verify` can tell it from the others.
pub const REPORT_KIND: &str = "planes";

pub struct Options<'a> {
    pub model: &'a Path,
    pub scene: &'a Path,
    pub threshold: Option<f32>,
    pub device: DeviceArg,
    pub annotate: Option<&'a Path>,
    pub geojson: Option<&'a Path>,
    pub json: bool,
}

/// What a search ran on and with: enough to repeat it (`verify`).
#[derive(Serialize, Deserialize)]
struct Provenance {
    kind: String,
    tool: String,
    created: String,
    scene: SceneRecord,
    model: ModelRecord,
    device: String,
}

/// A plane, with the longitude and latitude of its centre when the scene has them.
#[derive(Serialize)]
struct Plane<'a> {
    #[serde(flatten)]
    detection: &'a PlaneDetection,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
}

#[derive(Serialize)]
struct Report<'a> {
    provenance: &'a Provenance,
    detections: &'a [Plane<'a>],
}

pub fn run(options: &Options) -> Result<()> {
    // Load the model before decoding the scene so a bad model path fails fast.
    let mut detector = PlaneDetector::load_on(options.model, options.device.into())
        .with_context(|| format!("cannot load model {}", options.model.display()))?;
    let mut scene = load_image(options.scene)?;
    let geo = GeoReference::read(options.scene)?;
    if options.geojson.is_some() {
        require_lon_lat(options.scene, geo.as_ref())?;
    }
    let meta = detector.meta().clone();
    let pixel_size_m = geo.and_then(|g| {
        g.pixel_size_m(f64::from(scene.width()) / 2.0, f64::from(scene.height()) / 2.0)
    });
    if let Some(size) = pixel_size_m
        && !(1.0 / PIXEL_SIZE_TOLERANCE..=PIXEL_SIZE_TOLERANCE)
            .contains(&(size / meta.pixel_size_m))
    {
        eprintln!(
            "warning: {} has {size:.2} m pixels, but the model was trained on {} m pixels and \
             may miss or invent planes; resample it to {} m pixels first",
            options.scene.display(),
            meta.pixel_size_m,
            meta.pixel_size_m
        );
    }
    let started = Instant::now();
    let found = detector.detect(&scene, options.threshold)?;
    let seconds = started.elapsed().as_secs_f32();
    let planes: Vec<Plane> = found
        .iter()
        .map(|detection| {
            let place = geo.and_then(|g| g.to_lon_lat(detection.x, detection.y));
            Plane { detection, lon: place.map(|p| p.0), lat: place.map(|p| p.1) }
        })
        .collect();

    let provenance = Provenance {
        kind: REPORT_KIND.to_owned(),
        tool: format!("groundtruth {}", env!("CARGO_PKG_VERSION")),
        created: utc_now(),
        scene: SceneRecord {
            path: options.scene.to_path_buf(),
            sha256: sha256(options.scene)?,
            width: scene.width(),
            height: scene.height(),
            crs: geo.and_then(|g| g.epsg()).map(|code| format!("EPSG:{code}")),
            pixel_size_m,
        },
        model: ModelRecord {
            path: options.model.to_path_buf(),
            sha256: sha256(options.model)?,
            description_sha256: sha256(&ModelMeta::sidecar_path(options.model))?,
            task: meta.task.clone(),
            threshold: options.threshold.unwrap_or(meta.threshold),
        },
        device: options.device.name().to_owned(),
    };

    if options.json {
        let report = Report { provenance: &provenance, detections: &planes };
        outln!("{}", serde_json::to_string_pretty(&report)?)?;
    } else {
        outln!("{}: {} found in {seconds:.1}s", meta.task, found.len())?;
        if !planes.is_empty() {
            let located = planes.iter().any(|p| p.lon.is_some());
            let place = if located { "         lon         lat" } else { "" };
            outln!("{:>8}  {:>8}  {:>5}  {:>6}  score{place}", "x", "y", "width", "height")?;
        }
        for p in &planes {
            let d = p.detection;
            let place = match (p.lon, p.lat) {
                (Some(lon), Some(lat)) => format!("  {lon:>10.6}  {lat:>10.6}"),
                _ => String::new(),
            };
            outln!(
                "{:>8.1}  {:>8.1}  {:>5.1}  {:>6.1}  {:.3}{place}",
                d.x,
                d.y,
                d.width,
                d.height,
                d.score
            )?;
        }
    }
    if let (Some(path), Some(geo)) = (options.geojson, geo) {
        let text = serde_json::to_string_pretty(&geojson(&planes, &geo, &provenance))?;
        std::fs::write(path, text + "\n")
            .with_context(|| format!("cannot write {}", path.display()))?;
        if !options.json {
            outln!("wrote {}", path.display())?;
        }
    }
    if let Some(path) = options.annotate {
        draw_boxes(&mut scene, found.iter().map(PlaneDetection::bounds), PALETTE[0], 2);
        scene.save(path).with_context(|| format!("cannot write {}", path.display()))?;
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
    geometry: Polygon,
    properties: &'a Plane<'a>,
}

/// The planes as GeoJSON boxes in longitude and latitude. The caller checks that the scene
/// has them.
fn geojson<'a>(
    planes: &'a [Plane],
    geo: &GeoReference,
    provenance: &'a Provenance,
) -> FeatureCollection<'a> {
    let feature = |plane: &'a Plane| {
        let geometry = Polygon::around(plane.detection.bounds(), geo);
        Feature { r#type: "Feature", geometry, properties: plane }
    };
    FeatureCollection {
        r#type: "FeatureCollection",
        properties: CollectionProperties { provenance },
        features: planes.iter().map(feature).collect(),
    }
}

/// A report as `verify` read it, and where its files are now if they have moved.
pub struct Repeat<'a> {
    pub report: &'a Path,
    pub provenance: serde_json::Value,
    pub detections: Vec<serde_json::Value>,
    pub scene: Option<&'a Path>,
    pub models: &'a [PathBuf],
    pub score_tolerance: f32,
}

/// A plane as a report records it, or as the repeated search finds it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Entry {
    x: f64,
    y: f64,
    width: f32,
    height: f32,
    score: f32,
}

/// A repeated search places a plane within this of where the report has it, in pixels,
const SAME_SPOT_PX: f64 = 0.5;
/// and gives its box sides this much at most apart, in pixels.
const SIZE_TOLERANCE_PX: f32 = 1.0;

#[derive(Debug, Default, PartialEq)]
struct Comparison {
    again: usize,
    largest_difference: f32,
    problems: Vec<String>,
}

/// Compare the planes a report records with those the repeated search finds.
fn compare(recorded: &[Entry], found: &[Entry], score_tolerance: f32) -> Comparison {
    let mut result = Comparison::default();
    let mut unpaired: Vec<&Entry> = found.iter().collect();
    for r in recorded {
        let at = format!("plane at ({:.1}, {:.1})", r.x, r.y);
        let distance = |f: &Entry| (f.x - r.x).hypot(f.y - r.y);
        let nearest = (0..unpaired.len())
            .min_by(|&a, &b| distance(unpaired[a]).total_cmp(&distance(unpaired[b])))
            .filter(|&i| distance(unpaired[i]) <= SAME_SPOT_PX);
        let Some(nearest) = nearest else {
            result.problems.push(format!("{at} is not found again"));
            continue;
        };
        let f = unpaired.swap_remove(nearest);
        let difference = (f.score - r.score).abs();
        let same_size = (f.width - r.width).abs() <= SIZE_TOLERANCE_PX
            && (f.height - r.height).abs() <= SIZE_TOLERANCE_PX;
        if difference > score_tolerance {
            result.problems.push(format!("{at} scores {:.6}, not {:.6}", f.score, r.score));
        }
        if !same_size {
            result.problems.push(format!(
                "{at} has a box of {:.1} x {:.1} px, not {:.1} x {:.1}",
                f.width, f.height, r.width, r.height
            ));
        }
        if difference <= score_tolerance && same_size {
            result.again += 1;
            result.largest_difference = result.largest_difference.max(difference);
        }
    }
    for f in unpaired {
        let problem = format!("plane at ({:.1}, {:.1}) is found, but not in the report", f.x, f.y);
        result.problems.push(problem);
    }
    result
}

/// Repeat a search for planes from its report and check that it finds the same, with the
/// same files.
pub fn verify(repeat: Repeat) -> Result<()> {
    let report = repeat.report.display();
    let provenance: Provenance = serde_json::from_value(repeat.provenance)
        .with_context(|| format!("cannot read the provenance in {report}"))?;
    let recorded: Vec<Entry> = repeat
        .detections
        .into_iter()
        .map(serde_json::from_value)
        .collect::<serde_json::Result<_>>()
        .with_context(|| format!("cannot read the detections in {report}"))?;
    if repeat.models.len() > 1 {
        bail!("the report has one model, but {} were given with --model", repeat.models.len());
    }
    let scene_path = repeat.scene.unwrap_or(&provenance.scene.path);
    let model = repeat.models.first().unwrap_or(&provenance.model.path);

    outln!("report {report} by {}, {}", provenance.tool, provenance.created)?;
    let mut same = check_file("scene", scene_path, &provenance.scene.sha256)?;
    same &= check_file("model", model, &provenance.model.sha256)?;
    let description = ModelMeta::sidecar_path(model);
    same &= check_file("model", &description, &provenance.model.description_sha256)?;
    if !same {
        bail!("the files differ from the ones searched, so the search cannot be repeated");
    }

    let device = DeviceArg::from_name(&provenance.device)?;
    let mut detector = PlaneDetector::load_on(model, device.into())
        .with_context(|| format!("cannot load model {}", model.display()))?;
    let scene = load_image(scene_path)?;
    let found: Vec<Entry> = detector
        .detect(&scene, Some(provenance.model.threshold))?
        .into_iter()
        .map(|d| Entry { x: d.x, y: d.y, width: d.width, height: d.height, score: d.score })
        .collect();

    let Comparison { again, largest_difference, problems } =
        compare(&recorded, &found, repeat.score_tolerance);
    for problem in &problems {
        outln!("  {problem}")?;
    }
    outln!(
        "detections: {again} of {} found again, scores within {largest_difference:.2e}",
        recorded.len()
    )?;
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
        Entry { x, y: 10.0, width: 12.0, height: 9.0, score }
    }

    #[test]
    fn planes_are_compared_by_place_then_by_score_and_box() {
        let found = [entry(10.0, 0.9), entry(20.0, 0.8), entry(21.0, 0.7)];
        // The same planes in another order, a hair off: all found again.
        let recorded = [entry(21.0, 0.7), entry(20.2, 0.8), entry(10.0, 0.9 + 5e-5)];
        let same = compare(&recorded, &found, 1e-4);
        assert_eq!((same.again, same.problems.len()), (3, 0));
        assert!((same.largest_difference - 5e-5).abs() < 1e-6);

        // Each kind of difference is named, and such a plane doesn't count as found again.
        let recorded = [
            entry(10.0, 0.5),
            Entry { height: 11.0, ..entry(20.0, 0.8) },
            entry(21.0, 0.7),
            entry(40.0, 0.6),
        ];
        let found = [found[0].clone(), found[1].clone(), found[2].clone(), entry(60.0, 0.6)];
        let differs = compare(&recorded, &found, 1e-4);
        assert_eq!(differs.again, 1);
        assert_eq!(
            differs.problems,
            [
                "plane at (10.0, 10.0) scores 0.900000, not 0.500000",
                "plane at (20.0, 10.0) has a box of 12.0 x 9.0 px, not 12.0 x 11.0",
                "plane at (40.0, 10.0) is not found again",
                "plane at (60.0, 10.0) is found, but not in the report",
            ]
        );
    }
}

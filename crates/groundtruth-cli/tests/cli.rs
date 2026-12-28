//! End-to-end tests for the `groundtruth` binary using the brightness ONNX fixture.

use std::path::PathBuf;
use std::process::Command;

use image::{Rgb, RgbImage};
use serde_json::Value;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_groundtruth"))
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../groundtruth/tests/fixtures").join(name)
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("groundtruth-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn info_prints_metadata_for_onnx_and_json() {
    let out = bin().arg("info").arg(fixture("radar.onnx")).output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("ship in radar scenes"));
    assert!(stdout.contains("credit      No training data"));
    let out = bin().arg("info").arg(fixture("optical.onnx")).output().unwrap();
    assert!(String::from_utf8(out.stdout).unwrap().contains("ship in Sentinel-2 images"));
    let out = bin().arg("info").arg(fixture("planes.onnx")).output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("plane in scenes of airports") && stdout.contains("pixel size  3 m"));
    for file in ["brightness.onnx", "brightness.json"] {
        let out = bin().arg("info").arg(fixture(file)).output().unwrap();
        assert!(out.status.success(), "{file}: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("task        brightness"));
        assert!(stdout.contains("labels      bright / dark"));
        assert!(stdout.contains("tile size   8x8 px"));
    }
}

#[test]
fn classify_json_and_threshold_override() {
    let dir = temp_dir("classify");
    let white = dir.join("a_white.png");
    let red = dir.join("b_red.png");
    RgbImage::from_pixel(8, 8, Rgb([255, 255, 255])).save(&white).unwrap();
    RgbImage::from_pixel(8, 8, Rgb([255, 0, 0])).save(&red).unwrap();

    // Default threshold (0.5): white is bright, red (1/3) is dark.
    let out = bin()
        .args(["classify", "-m"])
        .arg(fixture("brightness.onnx"))
        .arg(&dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    let items = parsed.as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["label"], "bright");
    assert_eq!(items[0]["positive"], true);
    assert_eq!(items[1]["label"], "dark");
    assert_eq!(items[1]["positive"], false);

    // Lower threshold (0.3): both white and red count as bright.
    let out = bin()
        .args(["classify", "-m"])
        .arg(fixture("brightness.onnx"))
        .args(["--threshold", "0.3", "--json"])
        .arg(&red)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed[0]["positive"], true);

    // An out-of-range threshold is rejected, and the message does not blame scanning.
    let out = bin()
        .args(["classify", "-m"])
        .arg(fixture("brightness.onnx"))
        .args(["--threshold", "1.5"])
        .arg(&red)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("threshold 1.5 is outside 0..=1"), "{stderr}");
    assert!(!stderr.contains("scan"), "{stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scan_json_and_annotate_output() {
    let dir = temp_dir("scan");
    let scene_path = dir.join("scene.png");
    let annotated_path = dir.join("annotated.png");

    let mut scene = RgbImage::new(32, 32);
    for y in 8..16 {
        for x in 12..20 {
            scene.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    scene.save(&scene_path).unwrap();

    let out = bin()
        .args(["scan", "-m"])
        .arg(fixture("brightness.onnx"))
        .arg(&scene_path)
        .args(["--stride", "2", "--json", "--annotate"])
        .arg(&annotated_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let provenance = &report["provenance"];
    assert_eq!(provenance["scene"]["width"], 32);
    assert_eq!(provenance["scene"]["height"], 32);
    assert_eq!(provenance["scene"]["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(provenance["models"][0]["stride"], 2);
    assert_eq!(provenance["models"][0]["threshold"], 0.5);
    assert_eq!(provenance["models"][0]["found"], 1);
    assert_eq!(provenance["device"], "cpu");
    let detections = report["detections"].as_array().unwrap();
    assert_eq!(detections.len(), 1);
    assert_eq!(detections[0]["label"], "bright");
    assert_eq!(detections[0]["x"], 12);
    assert_eq!(detections[0]["y"], 8);
    assert_eq!(detections[0]["size"], 8);

    // Annotated image was written and has the first palette color on the box corner.
    let annotated = image::open(&annotated_path).unwrap().to_rgb8();
    assert_eq!(*annotated.get_pixel(12, 8), Rgb([255, 64, 64]));

    let _ = std::fs::remove_dir_all(&dir);
}

/// A 32x32 scene with a white 8x8 square at (12, 8), the brightness model's one detection.
fn scene_with_square() -> RgbImage {
    let mut scene = RgbImage::new(32, 32);
    for y in 8..16 {
        for x in 12..20 {
            scene.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    scene
}

/// Save a scene as a GeoTIFF in UTM zone 10N, `pixel_m` map units per pixel, with map
/// (500000, 4200000) at the top-left corner of the top-left pixel, or at its centre if
/// `pixel_is_point`.
fn write_geotiff(path: &std::path::Path, scene: &RgbImage, pixel_is_point: bool, pixel_m: f64) {
    use tiff::encoder::{TiffEncoder, colortype::RGB8};
    use tiff::tags::Tag;
    let raster_type = if pixel_is_point { 2 } else { 1 };
    let keys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, raster_type, 3072, 0, 1, 32610];
    let mut file = std::fs::File::create(path).unwrap();
    let mut tiff = TiffEncoder::new(&mut file).unwrap();
    let mut image = tiff.new_image::<RGB8>(scene.width(), scene.height()).unwrap();
    let tags = image.encoder();
    tags.write_tag(Tag::ModelTiepointTag, &[0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0][..])
        .unwrap();
    tags.write_tag(Tag::ModelPixelScaleTag, &[pixel_m, pixel_m, 0.0][..]).unwrap();
    tags.write_tag(Tag::GeoKeyDirectoryTag, &keys[..]).unwrap();
    image.write_data(scene.as_raw()).unwrap();
}

#[test]
fn scan_reports_longitude_and_latitude_of_a_geotiff() {
    let dir = temp_dir("geotiff");
    // With pixel-is-point tags, the tie point is a pixel centre, half a pixel (1.5 m)
    // right of and below the top-left corner.
    for (pixel_is_point, corner) in
        [(false, (500_000.0, 4_200_000.0)), (true, (499_998.5, 4_200_001.5))]
    {
        let scene_path = dir.join(format!("scene-{pixel_is_point}.tif"));
        let geojson_path = dir.join(format!("found-{pixel_is_point}.geojson"));
        write_geotiff(&scene_path, &scene_with_square(), pixel_is_point, 3.0);

        let out = bin()
            .args(["scan", "-m"])
            .arg(fixture("brightness.onnx"))
            .arg(&scene_path)
            .args(["--stride", "2", "--json", "--geojson"])
            .arg(&geojson_path)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        let scene = &report["provenance"]["scene"];
        assert_eq!(scene["crs"], "EPSG:32610");
        // 3 m in UTM is 3 / 0.9996 m on the ground near the zone's central meridian.
        let pixel_size = scene["pixel_size_m"].as_f64().unwrap();
        assert!((pixel_size - 3.0 / 0.9996).abs() < 0.01, "{pixel_size}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("warning"), "{stderr}");
        let found = &report["detections"][0];
        assert_eq!((found["x"].as_u64(), found["y"].as_u64()), (Some(12), Some(8)));

        let at = |col: f64, row: f64| {
            groundtruth::geo::lon_lat(32610, corner.0 + 3.0 * col, corner.1 - 3.0 * row).unwrap()
        };
        let (lon, lat) = at(16.0, 12.0); // the centre of the 8x8 window at (12, 8)
        assert!((found["lon"].as_f64().unwrap() - lon).abs() < 1e-12, "{found}");
        assert!((found["lat"].as_f64().unwrap() - lat).abs() < 1e-12, "{found}");

        let geojson: Value =
            serde_json::from_str(&std::fs::read_to_string(&geojson_path).unwrap()).unwrap();
        assert_eq!(geojson["type"], "FeatureCollection");
        assert_eq!(geojson["properties"]["provenance"], report["provenance"]);
        let feature = &geojson["features"][0];
        assert_eq!(feature["properties"]["label"], "bright");
        let ring = feature["geometry"]["coordinates"][0].as_array().unwrap();
        let expected =
            [at(12.0, 8.0), at(12.0, 16.0), at(20.0, 16.0), at(20.0, 8.0), at(12.0, 8.0)];
        assert_eq!(ring.len(), expected.len());
        for (point, (lon, lat)) in ring.iter().zip(expected) {
            assert!((point[0].as_f64().unwrap() - lon).abs() < 1e-12, "{point}");
            assert!((point[1].as_f64().unwrap() - lat).abs() < 1e-12, "{point}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scan_of_a_plain_image_has_no_coordinates_and_refuses_geojson() {
    let dir = temp_dir("plain");
    let scene_path = dir.join("scene.png");
    scene_with_square().save(&scene_path).unwrap();
    let scan = |extra: &[&str]| {
        bin()
            .args(["scan", "-m"])
            .arg(fixture("brightness.onnx"))
            .arg(&scene_path)
            .args(extra)
            .output()
            .unwrap()
    };

    let out = scan(&["--json"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(report["provenance"]["scene"].get("crs").is_none(), "{report}");
    assert!(report["detections"][0].get("lon").is_none(), "{report}");

    let out = scan(&["--geojson", dir.join("found.geojson").to_str().unwrap()]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("has no georeference"), "{stderr}");
    assert!(!dir.join("found.geojson").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scan_refuses_images_with_more_than_8_bits_per_channel() {
    let dir = temp_dir("16-bit");
    let scene_path = dir.join("scene.png");
    image::ImageBuffer::<Rgb<u16>, _>::from_pixel(32, 32, Rgb([4095, 4095, 4095]))
        .save(&scene_path)
        .unwrap();
    let out = bin()
        .args(["scan", "-m"])
        .arg(fixture("brightness.onnx"))
        .arg(&scene_path)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("has 16 bits per channel"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scan_warns_when_pixels_are_far_from_the_trained_size() {
    let dir = temp_dir("pixel-size");
    for (pixel_m, warned) in [(1.9, true), (2.1, false), (4.4, false), (4.6, true), (0.5, true)] {
        let scene_path = dir.join(format!("scene-{pixel_m}.tif"));
        write_geotiff(&scene_path, &scene_with_square(), false, pixel_m);
        let out = bin()
            .args(["scan", "-m"])
            .arg(fixture("brightness.onnx"))
            .arg(&scene_path)
            .arg("--json")
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(stderr.contains("warning:"), warned, "{pixel_m} m: {stderr}");
        if warned {
            assert!(stderr.contains("trained on 3 m pixels"), "{stderr}");
        }
        // The warning goes to stderr, so the JSON on stdout still parses.
        serde_json::from_slice::<Value>(&out.stdout).unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `verify` repeats a scan from its report: from `--json` output and from a `--geojson`
/// file. It fails when the scene was changed, and when the report's detections were.
#[test]
fn verify_repeats_a_scan_from_its_report() {
    let dir = temp_dir("verify");
    let scene_path = dir.join("scene.tif");
    let geojson_path = dir.join("found.geojson");
    let json_path = dir.join("found.json");
    write_geotiff(&scene_path, &scene_with_square(), false, 3.0);
    let out = bin()
        .args(["scan", "-m"])
        .arg(fixture("brightness.onnx"))
        .arg(&scene_path)
        .args(["--stride", "2", "--json", "--geojson"])
        .arg(&geojson_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    std::fs::write(&json_path, &out.stdout).unwrap();

    for report in [&json_path, &geojson_path] {
        let (ok, text) = verify(report, &[]);
        assert!(ok, "{text}");
        assert!(text.contains("detections: 1 of 1 found again") && text.contains("verified"));
    }

    // A report whose detection was moved.
    let mut edited: Value = serde_json::from_slice(&out.stdout).unwrap();
    edited["detections"][0]["x"] = 14.into();
    let edited_path = dir.join("edited.json");
    std::fs::write(&edited_path, edited.to_string()).unwrap();
    let (ok, text) = verify(&edited_path, &[]);
    assert!(!ok);
    assert!(text.contains("bright at (14, 8) is not found again"), "{text}");
    assert!(text.contains("bright at (12, 8) is found, but not in the report"), "{text}");

    // A scene that changed: same size, one more bright pixel.
    let mut changed = scene_with_square();
    changed.put_pixel(0, 0, Rgb([255, 255, 255]));
    let changed_path = dir.join("changed.tif");
    write_geotiff(&changed_path, &changed, false, 3.0);
    let (ok, text) = verify(&json_path, &["--scene".as_ref(), changed_path.as_os_str()]);
    assert!(!ok);
    assert!(text.contains("scene  DIFFERENT"), "{text}");
    assert!(text.contains("the files differ"), "{text}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Two models with the same label can find the same window; `verify` must find both again,
/// and still notice when one of the two scores was changed.
#[test]
fn verify_accepts_two_models_that_find_the_same_window() {
    let dir = temp_dir("verify-two-models");
    let scene_path = dir.join("scene.tif");
    write_geotiff(&scene_path, &scene_with_square(), false, 3.0);
    let out = bin()
        .args(["scan", "-m"])
        .arg(fixture("brightness.onnx"))
        .arg("-m")
        .arg(fixture("brightness.onnx"))
        .arg(&scene_path)
        .args(["--stride", "2", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["detections"].as_array().unwrap().len(), 2);
    assert_eq!(report["detections"][0]["x"], report["detections"][1]["x"]);

    let verify = |report: &Value, name: &str| {
        let path = dir.join(name);
        std::fs::write(&path, report.to_string()).unwrap();
        let out = bin().arg("verify").arg(&path).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        (out.status.success(), text)
    };
    let (ok, text) = verify(&report, "found.json");
    assert!(ok, "{text}");
    assert!(text.contains("detections: 2 of 2 found again") && text.contains("verified"), "{text}");

    let mut edited = report.clone();
    edited["detections"][1]["score"] = 0.5.into();
    let (ok, text) = verify(&edited, "edited.json");
    assert!(!ok);
    assert!(text.contains("detections: 1 of 2 found again"), "{text}");
    assert!(text.contains(", not 0.500000"), "{text}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// A radar scene folder of 160 x 160 pixels of 10 m in UTM zone 32N: sea at -25 dB, land in
/// the 20 western columns, one spot at 0 dB per `ships` (column, row), and one on land.
fn write_radar_scene(folder: &std::path::Path, start: &str, ships: &[(usize, usize)]) {
    use tiff::encoder::{TiffEncoder, colortype};
    use tiff::tags::Tag;
    const SIDE: usize = 160;
    std::fs::create_dir_all(folder).unwrap();
    let mut db = vec![-25.0_f32; SIDE * SIDE];
    for &(col, row) in ships.iter().chain(&[(10, 80)]) {
        db[row * SIDE + col] = 0.0;
    }
    db[159 * SIDE + 159] = f32::NAN;
    let water: Vec<u8> = (0..SIDE * SIDE).map(|i| u8::from(i % SIDE >= 20)).collect();
    for name in ["VV_dB.tif", "VH_dB.tif", "water.tif"] {
        let mut file = std::fs::File::create(folder.join(name)).unwrap();
        let mut tiff = TiffEncoder::new(&mut file).unwrap();
        macro_rules! write {
            ($color:ty, $data:expr) => {{
                let mut image = tiff.new_image::<$color>(SIDE as u32, SIDE as u32).unwrap();
                let tags = image.encoder();
                let corner = [0.0, 0.0, 0.0, 600_000.0, 6_200_000.0, 0.0];
                tags.write_tag(Tag::ModelTiepointTag, &corner[..]).unwrap();
                tags.write_tag(Tag::ModelPixelScaleTag, &[10.0, 10.0, 0.0][..]).unwrap();
                let keys: [u16; 8] = [1, 1, 0, 1, 3072, 0, 1, 32632];
                tags.write_tag(Tag::GeoKeyDirectoryTag, &keys[..]).unwrap();
                image.write_data(&$data).unwrap();
            }};
        }
        if name == "water.tif" {
            write!(colortype::Gray8, water)
        } else {
            write!(colortype::Gray32Float, db)
        }
    }
    std::fs::write(folder.join("scene.json"), format!(r#"{{"start": "{start}"}}"#)).unwrap();
}

/// Run `groundtruth radar --json` on a scene and return the report.
fn radar(scene: &std::path::Path, history: &[PathBuf]) -> Value {
    let mut command = bin();
    command.args(["radar", "--json", "-m"]).arg(fixture("radar.onnx")).arg(scene);
    if !history.is_empty() {
        command.arg("--history").args(history);
    }
    let out = command.output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn radar_finds_ships_on_the_open_sea() {
    let dir = temp_dir("radar");
    let scene = dir.join("scene");
    // One lies on a tile's edge, and one, 110 m from land, is not on the open sea.
    write_radar_scene(&scene, "2026-12-11T05:32:00Z", &[(100, 60), (64, 96), (30, 40)]);
    let report = radar(&scene, &[]);
    let places = |list: &Value| -> Vec<(f64, f64)> {
        let mut places: Vec<_> = list
            .as_array()
            .unwrap()
            .iter()
            .map(|d| (d["x"].as_f64().unwrap(), d["y"].as_f64().unwrap()))
            .collect();
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        places
    };
    assert_eq!(places(&report["detections"]), [(65.0, 97.0), (101.0, 61.0)]);
    assert!(report.get("left_out").is_none());
    let ship = &report["detections"][0];
    assert_eq!((&ship["label"], ship["length_m"].as_f64()), (&"ship".into(), Some(100.0)));
    assert_eq!(ship["score"], 1.0);
    let provenance = &report["provenance"];
    assert_eq!(provenance["scene"]["files"].as_array().unwrap().len(), 3);
    assert_eq!(provenance["model"]["threshold"], 0.5);

    // GeoJSON points, at the place PROJ gives for (601010, 6199390) in zone 32N.
    let file = dir.join("ships.geojson");
    let out = bin()
        .args(["radar", "-m"])
        .arg(fixture("radar.onnx"))
        .arg(&scene)
        .arg("--geojson")
        .arg(&file)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8(out.stdout).unwrap().contains("radar brightness: 2 found"));
    let geojson: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let points: Vec<_> = geojson["features"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["properties"]["x"] == 101.0)
        .map(|f| f["geometry"]["coordinates"].clone())
        .collect();
    assert_eq!(points.len(), 1);
    assert!((points[0][0].as_f64().unwrap() - 10.6167145531).abs() < 1e-7, "{points:?}");
    assert!((points[0][1].as_f64().unwrap() - 55.9292863575).abs() < 1e-7, "{points:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Run `groundtruth verify` and return whether it passed and all that it printed.
fn verify(report: &std::path::Path, extra: &[&std::ffi::OsStr]) -> (bool, String) {
    let out = bin().arg("verify").arg(report).args(extra).output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), text)
}

/// Write a report, edited by `edit`, and return what `verify` says of it.
fn verify_edited(dir: &std::path::Path, report: &Value, edit: impl Fn(&mut Value)) -> String {
    let mut edited = report.clone();
    edit(&mut edited);
    let path = dir.join("edited.json");
    std::fs::write(&path, edited.to_string()).unwrap();
    let (ok, text) = verify(&path, &[]);
    assert!(!ok, "{text}");
    text
}

/// `verify` repeats a radar search from its report, as JSON and as GeoJSON, and fails when
/// the report's ships or the scene's files were changed.
#[test]
fn verify_repeats_a_radar_search_from_its_report() {
    let dir = temp_dir("verify-radar");
    let scene = dir.join("scene");
    write_radar_scene(&scene, "2026-12-11T05:32:00Z", &[(100, 60), (64, 96)]);
    let geojson_path = dir.join("ships.geojson");
    let out = bin()
        .args(["radar", "--json", "-m"])
        .arg(fixture("radar.onnx"))
        .arg(&scene)
        .arg("--geojson")
        .arg(&geojson_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json_path = dir.join("ships.json");
    std::fs::write(&json_path, &out.stdout).unwrap();
    for report in [&json_path, &geojson_path] {
        let (ok, text) = verify(report, &[]);
        assert!(ok, "{text}");
        assert!(text.contains("detections: 2 of 2 found again") && text.contains("verified"));
        assert_eq!(text.matches("scene  same").count(), 3, "{text}");
        assert_eq!(text.matches("model  same").count(), 2, "{text}");
    }

    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let text = verify_edited(&dir, &report, |r| r["detections"][0]["score"] = 0.9.into());
    assert!(text.contains("scores 1.000000, not 0.900000"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["detections"][0]["length_m"] = 250.into());
    assert!(text.contains("is 100 m long, not 250 m"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["detections"][0]["x"] = 70.into());
    assert!(text.contains("ship at (70.0, ") && text.contains("is not found again"), "{text}");
    assert!(text.contains("is found, but not in the report"), "{text}");
    let text = verify_edited(&dir, &report, |r| {
        r["detections"].as_array_mut().unwrap().pop();
    });
    assert!(text.contains("detections: 1 of 1 found again"), "{text}");
    assert!(text.contains("is found, but not in the report"), "{text}");
    // A report can't make `verify` read files outside the scene folder.
    let text = verify_edited(&dir, &report, |r| {
        r["provenance"]["scene"]["files"][0]["name"] = "../ships.json".into();
    });
    assert!(text.contains("does not list the files of a radar scene"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["provenance"]["kind"] = "sonar".into());
    assert!(text.contains("is a sonar report, which this version cannot repeat"), "{text}");

    // A scene with one more ship, where the report says the first one was.
    let changed = dir.join("changed");
    write_radar_scene(&changed, "2026-12-11T05:32:00Z", &[(100, 60), (64, 96), (120, 120)]);
    let (ok, text) = verify(&json_path, &["--scene".as_ref(), changed.as_os_str()]);
    assert!(!ok);
    assert!(text.contains("scene  DIFFERENT") && text.contains("the files differ"), "{text}");
    assert!(!text.contains("detections:"), "{text}");
    // The scene and the model, moved.
    let moved = dir.join("moved");
    std::fs::rename(&scene, &moved).unwrap();
    assert!(!verify(&json_path, &[]).0);
    for name in ["radar.onnx", "radar.json"] {
        std::fs::copy(fixture(name), dir.join(name)).unwrap();
    }
    let model = dir.join("radar.onnx");
    let places: [&std::ffi::OsStr; 4] =
        ["--scene".as_ref(), moved.as_os_str(), "--model".as_ref(), model.as_os_str()];
    let (ok, text) = verify(&json_path, &places);
    assert!(ok && text.contains("verified"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn radar_reads_compressed_scenes() {
    // Written by Pillow with deflate, as GDAL does, by scripts/make_test_fixture.py.
    let report = radar(&fixture("radar_scene"), &[]);
    let ships = report["detections"].as_array().unwrap();
    assert_eq!(ships.len(), 1);
    assert!((ships[0]["x"].as_f64().unwrap() - 64.0).abs() <= 6.0);
    assert!((ships[0]["y"].as_f64().unwrap() - 64.0).abs() <= 6.0);
}

#[test]
fn radar_leaves_out_what_was_there_on_earlier_days() {
    let dir = temp_dir("radar-history");
    // A buoy lies at (100, 60) every day; the ship at (64, 96) comes on the last one, and
    // is still there a day later.
    let days: Vec<PathBuf> = ["2026-12-11", "2026-12-12", "2026-12-13", "2026-12-14"]
        .iter()
        .map(|day| {
            let folder = dir.join(day);
            let ships = [(100, 60), (64, 96)];
            let shown = if *day < "2026-12-13" { &ships[..1] } else { &ships[..] };
            write_radar_scene(&folder, &format!("{day}T05:32:00Z"), shown);
            folder
        })
        .collect();
    let report = radar(&days[2], &days);
    let ships = report["detections"].as_array().unwrap();
    assert_eq!(ships.len(), 1);
    assert_eq!((&ships[0]["x"], &ships[0]["y"]), (&65.0.into(), &97.0.into()));
    assert_eq!((&ships[0]["earlier_days"], &ships[0]["bright_days"]), (&2.into(), &0.into()));
    let left_out = report["left_out"].as_array().unwrap();
    assert_eq!(left_out.len(), 1);
    assert_eq!((&left_out[0]["x"], &left_out[0]["bright_days"]), (&101.0.into(), &2.into()));
    // Later days are never used, so the report names only the two earlier ones.
    let used = report["provenance"]["history"].as_array().unwrap();
    let used: Vec<_> = used.iter().map(|f| f["day"].as_str().unwrap()).collect();
    assert_eq!(used, ["2026-12-11", "2026-12-12"]);
    // A single earlier day is too few to judge by.
    let report = radar(&days[1], &days);
    assert_eq!(report["detections"].as_array().unwrap().len(), 1);
    assert_eq!(report["detections"][0]["bright_days"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `verify` repeats the comparison with earlier scenes too: what each spot showed on
/// earlier days, and which detections that left out.
#[test]
fn verify_repeats_a_radar_search_with_earlier_scenes() {
    let dir = temp_dir("verify-radar-history");
    // As above: a buoy every day, and a ship that comes on the third.
    let days: Vec<PathBuf> = ["2026-12-11", "2026-12-12", "2026-12-13"]
        .iter()
        .map(|day| {
            let folder = dir.join(day);
            let ships = [(100, 60), (64, 96)];
            let shown = if *day < "2026-12-13" { &ships[..1] } else { &ships[..] };
            write_radar_scene(&folder, &format!("{day}T05:32:00Z"), shown);
            folder
        })
        .collect();
    let geojson_path = dir.join("ships.geojson");
    let out = bin()
        .args(["radar", "--json", "-m"])
        .arg(fixture("radar.onnx"))
        .arg(&days[2])
        .arg("--geojson")
        .arg(&geojson_path)
        .arg("--history")
        .args(&days)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json_path = dir.join("ships.json");
    std::fs::write(&json_path, &out.stdout).unwrap();
    let (ok, text) = verify(&json_path, &[]);
    assert!(ok, "{text}");
    assert!(text.contains("detections: 1 of 1 found again"), "{text}");
    assert!(text.contains("left out: 1 of 1 found again") && text.contains("verified"), "{text}");
    assert_eq!(text.matches("older  same").count(), 8, "{text}");
    // The GeoJSON file holds only the ships kept.
    let (ok, text) = verify(&geojson_path, &[]);
    assert!(ok, "{text}");
    assert!(text.contains("detections: 1 of 1 found again"), "{text}");
    assert!(!text.contains("left out:") && text.contains("verified"), "{text}");

    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let text = verify_edited(&dir, &report, |r| r["detections"][0]["bright_days"] = 1.into());
    assert!(text.contains("was bright on 0 of 2 earlier days, not 1 of 2"), "{text}");
    // The buoy, passed off as a ship.
    let text = verify_edited(&dir, &report, |r| {
        let buoy = r["left_out"].as_array_mut().unwrap().pop().unwrap();
        r["detections"].as_array_mut().unwrap().push(buoy);
    });
    assert!(text.contains("ship at (101.0, 61.0) is left out, not kept"), "{text}");
    let text = verify_edited(&dir, &report, |r| {
        r["provenance"]["scene"]["day"] = "2026-12-14".into();
    });
    assert!(text.contains("scene  DIFFERENT day 2026-12-13"), "{text}");

    // An earlier scene that changed, and the earlier scenes moved.
    std::fs::write(days[0].join("scene.json"), r#"{"start": "2026-12-10T05:32:00Z"}"#).unwrap();
    let (ok, text) = verify(&json_path, &[]);
    assert!(!ok && text.contains("older  DIFFERENT day 2026-12-10"), "{text}");
    std::fs::write(days[0].join("scene.json"), r#"{"start": "2026-12-11T05:32:00Z"}"#).unwrap();
    let moved = [dir.join("a"), dir.join("b")];
    for (from, to) in days.iter().zip(&moved) {
        std::fs::rename(from, to).unwrap();
    }
    assert!(!verify(&json_path, &[]).0);
    let places: [&std::ffi::OsStr; 3] =
        ["--history".as_ref(), moved[0].as_os_str(), moved[1].as_os_str()];
    let (ok, text) = verify(&json_path, &places);
    assert!(ok && text.contains("verified"), "{text}");
    let (ok, text) = verify(&json_path, &places[..2]);
    assert!(!ok && text.contains("2 earlier scenes, but 1 were given"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn radar_explains_what_is_wrong_with_a_scene() {
    let dir = temp_dir("radar-errors");
    write_radar_scene(&dir, "yesterday", &[]);
    let run = |history: bool, model: &str| {
        let mut command = bin();
        command.args(["radar", "-m"]).arg(fixture(model)).arg(&dir);
        if history {
            command.arg("--history").arg(&dir);
        }
        let out = command.output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    assert!(run(false, "radar.onnx").0);
    let (ok, error) = run(true, "radar.onnx");
    assert!(!ok && error.contains("is not a date and time"), "{error}");
    assert!(!run(false, "brightness.onnx").0);
    std::fs::remove_file(dir.join("VH_dB.tif")).unwrap();
    let (ok, error) = run(false, "radar.onnx");
    assert!(!ok && error.contains("VH_dB.tif"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Sentinel-2 scene folder of 160 x 160 pixels of 10 m in UTM zone 32N: sea at 1,100, land
/// in the 20 western columns, one spot at 40,000 per `ships` (column, row), and a cloud over
/// the 40 northern rows.
fn write_optical_scene(folder: &std::path::Path, ships: &[(usize, usize)]) {
    use tiff::encoder::{TiffEncoder, colortype};
    use tiff::tags::Tag;
    const SIDE: usize = 160;
    std::fs::create_dir_all(folder).unwrap();
    let mut bands = vec![1100_u16; 4 * SIDE * SIDE];
    for &(col, row) in ships {
        bands[4 * (row * SIDE + col)..][..4].fill(40_000);
    }
    let water: Vec<u8> = (0..SIDE * SIDE).map(|i| u8::from(i % SIDE >= 20)).collect();
    let clear: Vec<u8> = (0..SIDE * SIDE).map(|i| u8::from(i / SIDE >= 40)).collect();
    for name in ["image.tif", "clear.tif", "water.tif"] {
        let mut file = std::fs::File::create(folder.join(name)).unwrap();
        let mut tiff = TiffEncoder::new(&mut file).unwrap();
        macro_rules! write {
            ($color:ty, $data:expr) => {{
                let mut image = tiff.new_image::<$color>(SIDE as u32, SIDE as u32).unwrap();
                let tags = image.encoder();
                let corner = [0.0, 0.0, 0.0, 600_000.0, 6_200_000.0, 0.0];
                tags.write_tag(Tag::ModelTiepointTag, &corner[..]).unwrap();
                tags.write_tag(Tag::ModelPixelScaleTag, &[10.0, 10.0, 0.0][..]).unwrap();
                let keys: [u16; 8] = [1, 1, 0, 1, 3072, 0, 1, 32632];
                tags.write_tag(Tag::GeoKeyDirectoryTag, &keys[..]).unwrap();
                image.write_data($data).unwrap();
            }};
        }
        match name {
            "image.tif" => write!(colortype::RGBA16, &bands),
            "clear.tif" => write!(colortype::Gray8, &clear),
            _ => write!(colortype::Gray8, &water),
        }
    }
}

#[test]
fn optical_finds_ships_on_the_clear_open_sea() {
    let dir = temp_dir("optical");
    let scene = dir.join("scene");
    // The third lies under the cloud, the fourth 110 m from land.
    write_optical_scene(&scene, &[(100, 60), (64, 96), (100, 20), (30, 100)]);
    let file = dir.join("ships.geojson");
    let out = bin()
        .args(["optical", "--json", "-m"])
        .arg(fixture("optical.onnx"))
        .arg(&scene)
        .arg("--geojson")
        .arg(&file)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let mut places: Vec<_> = report["detections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| (d["x"].as_f64().unwrap() as u32, d["y"].as_f64().unwrap() as u32))
        .collect();
    places.sort();
    assert_eq!(places, [(65, 97), (101, 61)]);
    let provenance = &report["provenance"];
    assert_eq!(provenance["kind"], "optical");
    let files = provenance["scene"]["files"].as_array().unwrap();
    let names: Vec<_> = files.iter().map(|f| f["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["image.tif", "clear.tif", "water.tif"]);
    assert!(provenance.get("history").is_none());
    let geojson: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(geojson["features"].as_array().unwrap().len(), 2);

    // `verify` repeats the search from both reports, and fails for a changed one.
    let json_path = dir.join("ships.json");
    std::fs::write(&json_path, &out.stdout).unwrap();
    for path in [&json_path, &file] {
        let (ok, text) = verify(path, &[]);
        assert!(ok, "{text}");
        assert!(text.contains("detections: 2 of 2 found again") && text.contains("verified"));
        assert_eq!(text.matches("scene  same").count(), 3, "{text}");
    }
    let text = verify_edited(&dir, &report, |r| r["detections"][1]["score"] = 0.6.into());
    assert!(text.contains(", not 0.600000"), "{text}");
    let (ok, text) = verify(&json_path, &["--history".as_ref(), scene.as_os_str()]);
    assert!(!ok && text.contains("--history is only for radar reports"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn optical_explains_what_is_wrong_with_a_scene() {
    let dir = temp_dir("optical-errors");
    write_optical_scene(&dir, &[]);
    let run = |model: &str| {
        let out = bin().args(["optical", "-m"]).arg(fixture(model)).arg(&dir).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    assert_eq!(run("optical.onnx"), (true, String::new()));
    let (ok, error) = run("radar.onnx");
    assert!(!ok && error.contains("optical-detector"), "{error}");
    std::fs::copy(dir.join("water.tif"), dir.join("kept.tif")).unwrap();
    std::fs::copy(fixture("radar_scene").join("water.tif"), dir.join("water.tif")).unwrap();
    let (ok, error) = run("optical.onnx");
    assert!(!ok && error.contains("not on the same grid"), "{error}");
    std::fs::copy(dir.join("kept.tif"), dir.join("image.tif")).unwrap();
    let (ok, error) = run("optical.onnx");
    assert!(!ok && error.contains("has 1 bands, expected 4"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A scene of 75 x 61 pixels, no multiple of a cell or a tile, black but for one red pixel
/// per plane: (x, y, red). `planes.onnx` scores a cell 0 at a red of 51 and 1 at 255.
fn scene_with_planes(planes: &[(u32, u32, u8)]) -> RgbImage {
    let mut scene = RgbImage::new(75, 61);
    for &(x, y, red) in planes {
        scene.put_pixel(x, y, Rgb([red, 0, 0]));
    }
    scene
}

/// The first is in the middle of a tile, the second scores 0.75, the third lies in the
/// corner, where the scene ends halfway through a cell, and the fourth scores 0.38.
const PLANES: [(u32, u32, u8); 4] = [(40, 20, 255), (10, 50, 204), (74, 60, 230), (60, 30, 128)];

#[test]
fn planes_finds_each_plane_with_its_box() {
    let dir = temp_dir("planes");
    let scene_path = dir.join("airport.tif");
    write_geotiff(&scene_path, &scene_with_planes(&PLANES), false, 3.0);
    let (geojson_path, annotated_path) = (dir.join("planes.geojson"), dir.join("planes.png"));
    let out = bin()
        .args(["planes", "--json", "-m"])
        .arg(fixture("planes.onnx"))
        .arg(&scene_path)
        .arg("--geojson")
        .arg(&geojson_path)
        .arg("--annotate")
        .arg(&annotated_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!String::from_utf8_lossy(&out.stderr).contains("warning"));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let found = report["detections"].as_array().unwrap();
    // Best first, each in the middle of its cell of 2 x 2 pixels.
    let places: Vec<_> = found.iter().map(|d| (d["x"].as_f64(), d["y"].as_f64())).collect();
    let expected = [(41.0, 21.0), (75.0, 61.0), (11.0, 51.0)];
    assert_eq!(places, expected.map(|(x, y)| (Some(x), Some(y))));
    let scores: Vec<_> = found.iter().map(|d| d["score"].as_f64().unwrap()).collect();
    assert_eq!(scores[0], 1.0);
    assert!((scores[1] - (230.0 / 255.0 - 0.2) / 0.8).abs() < 1e-6, "{scores:?}");
    assert!((scores[2] - 0.75).abs() < 1e-6, "{scores:?}");
    let plane = &found[0];
    assert_eq!(
        (&plane["label"], &plane["width"], &plane["height"]),
        (&"plane".into(), &12.0.into(), &8.0.into())
    );
    let at = |col: f64, row: f64| {
        groundtruth::geo::lon_lat(32610, 500_000.0 + 3.0 * col, 4_200_000.0 - 3.0 * row).unwrap()
    };
    let (lon, lat) = at(41.0, 21.0);
    assert!((plane["lon"].as_f64().unwrap() - lon).abs() < 1e-12, "{plane}");
    assert!((plane["lat"].as_f64().unwrap() - lat).abs() < 1e-12, "{plane}");
    let provenance = &report["provenance"];
    assert_eq!((&provenance["kind"], &provenance["device"]), (&"planes".into(), &"cpu".into()));
    assert_eq!(provenance["scene"]["crs"], "EPSG:32610");
    assert_eq!(provenance["model"]["threshold"], 0.5);

    // GeoJSON holds each plane's box, 12 x 8 pixels around its centre.
    let geojson: Value =
        serde_json::from_str(&std::fs::read_to_string(&geojson_path).unwrap()).unwrap();
    assert_eq!(geojson["properties"]["provenance"], report["provenance"]);
    assert_eq!(geojson["features"].as_array().unwrap().len(), 3);
    let feature = &geojson["features"][0];
    assert_eq!(feature["properties"], *plane);
    let ring = feature["geometry"]["coordinates"][0].as_array().unwrap();
    let corners = [at(35.0, 17.0), at(35.0, 25.0), at(47.0, 25.0), at(47.0, 17.0), at(35.0, 17.0)];
    assert_eq!(ring.len(), corners.len());
    for (point, (lon, lat)) in ring.iter().zip(corners) {
        assert!((point[0].as_f64().unwrap() - lon).abs() < 1e-12, "{point}");
        assert!((point[1].as_f64().unwrap() - lat).abs() < 1e-12, "{point}");
    }

    // The annotated copy has a frame along each box's edge and nothing inside it.
    let annotated = image::open(&annotated_path).unwrap().to_rgb8();
    let frame = Rgb([255, 64, 64]);
    assert_eq!((*annotated.get_pixel(35, 17), *annotated.get_pixel(46, 24)), (frame, frame));
    assert_eq!(*annotated.get_pixel(41, 21), Rgb([0, 0, 0]));
    // The corner plane's box is cut by the scene's edges, which get no frame of their own.
    assert_eq!(*annotated.get_pixel(69, 60), frame);
    assert_eq!(*annotated.get_pixel(74, 60), Rgb([230, 0, 0]));

    // A table by default, and a lower threshold finds the faint plane too.
    let out = bin()
        .args(["planes", "-m"])
        .arg(fixture("planes.onnx"))
        .arg(&scene_path)
        .args(["--threshold", "0.3"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let table = String::from_utf8(out.stdout).unwrap();
    assert!(table.starts_with("plane brightness: 4 found in "), "{table}");
    assert!(table.contains("    61.0      31.0   12.0     8.0  0.377  "), "{table}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_repeats_a_search_for_planes_from_its_report() {
    let dir = temp_dir("verify-planes");
    let scene_path = dir.join("airport.tif");
    write_geotiff(&scene_path, &scene_with_planes(&PLANES), false, 3.0);
    let geojson_path = dir.join("planes.geojson");
    let out = bin()
        .args(["planes", "--json", "-m"])
        .arg(fixture("planes.onnx"))
        .arg(&scene_path)
        .arg("--geojson")
        .arg(&geojson_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let json_path = dir.join("planes.json");
    std::fs::write(&json_path, &out.stdout).unwrap();
    for path in [&json_path, &geojson_path] {
        let (ok, text) = verify(path, &[]);
        assert!(ok, "{text}");
        assert!(text.contains("detections: 3 of 3 found again") && text.contains("verified"));
        assert!(text.contains("scene  same") && text.matches("model  same").count() == 2);
    }

    // A report that says something else than the search finds is not verified.
    let text = verify_edited(&dir, &report, |r| r["detections"][2]["score"] = 0.6.into());
    assert!(text.contains("plane at (11.0, 51.0) scores 0.750000, not 0.600000"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["detections"][0]["width"] = 20.into());
    assert!(text.contains("has a box of 12.0 x 8.0 px, not 20.0 x 8.0"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["detections"][1]["x"] = 30.into());
    assert!(text.contains("plane at (30.0, 61.0) is not found again"), "{text}");
    assert!(text.contains("plane at (75.0, 61.0) is found, but not in the report"), "{text}");
    let text = verify_edited(&dir, &report, |r| r["provenance"]["model"]["threshold"] = 0.3.into());
    assert!(text.contains("plane at (61.0, 31.0) is found, but not in the report"), "{text}");
    let (ok, text) = verify(&json_path, &["--history".as_ref(), dir.as_os_str()]);
    assert!(!ok && text.contains("--history is only for radar reports"), "{text}");

    // Nor is one whose scene has changed, wherever the scene is now.
    let moved = dir.join("moved.tif");
    std::fs::rename(&scene_path, &moved).unwrap();
    let (ok, text) = verify(&json_path, &["--scene".as_ref(), moved.as_os_str()]);
    assert!(ok, "{text}");
    write_geotiff(&moved, &scene_with_planes(&PLANES[..3]), false, 3.0);
    let (ok, text) = verify(&json_path, &["--scene".as_ref(), moved.as_os_str()]);
    assert!(!ok && text.contains("scene  DIFFERENT"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn planes_explains_what_is_wrong_with_a_model_or_a_scene() {
    let dir = temp_dir("planes-errors");
    let scene_path = dir.join("airport.png");
    scene_with_planes(&PLANES).save(&scene_path).unwrap();
    let run = |args: &[&str], model: &str| {
        let out = bin()
            .arg("planes")
            .args(args)
            .arg("-m")
            .arg(fixture(model))
            .arg(&scene_path)
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    assert_eq!(run(&[], "planes.onnx"), (true, String::new()));
    // A model of another kind, a threshold that is none, and a scene without a place.
    let (ok, error) = run(&[], "radar.onnx");
    assert!(!ok && error.contains("plane-detector"), "{error}");
    let (ok, error) = run(&[], "brightness.onnx");
    assert!(!ok && error.contains("cannot load model"), "{error}");
    let (ok, error) = run(&["--threshold", "1.5"], "planes.onnx");
    assert!(!ok && error.contains("threshold 1.5 is outside 0..=1"), "{error}");
    let (ok, error) = run(&["--geojson", "planes.geojson"], "planes.onnx");
    assert!(!ok && error.contains("has no georeference"), "{error}");
    // And `scan`, which slides a classifier, says that a detector is none.
    let out =
        bin().args(["scan", "-m"]).arg(fixture("planes.onnx")).arg(&scene_path).output().unwrap();
    assert!(!out.status.success());
    let _ = std::fs::remove_dir_all(&dir);
}

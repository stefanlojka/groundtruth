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

    let verify = |report: &std::path::Path, extra: &[&std::ffi::OsStr]| {
        let out = bin().arg("verify").arg(report).args(extra).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        (out.status.success(), text)
    };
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

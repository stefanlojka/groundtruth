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
    assert_eq!(report["width"], 32);
    assert_eq!(report["height"], 32);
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

//! End-to-end tests through ONNX Runtime, using a stand-in model that scores a tile by
//! its mean brightness (see `scripts/make_test_fixture.py`).

use std::path::PathBuf;

use groundtruth::{Classifier, Device, Error, ModelMeta, ScanOptions};
use image::{Rgb, RgbImage};

const TILE: u32 = 8;
const WHITE: Rgb<u8> = Rgb([255, 255, 255]);

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn classifier() -> Classifier {
    Classifier::load(fixture("brightness.onnx")).expect("fixture model loads")
}

/// A black scene with white squares of side `TILE` at the given top-left corners.
fn scene_with_squares(width: u32, height: u32, corners: &[(u32, u32)]) -> RgbImage {
    let mut scene = RgbImage::new(width, height);
    for &(left, top) in corners {
        for y in top..top + TILE {
            for x in left..left + TILE {
                scene.put_pixel(x, y, WHITE);
            }
        }
    }
    scene
}

#[test]
fn loads_metadata_from_the_sidecar() {
    let classifier = classifier();
    assert_eq!(classifier.meta().tile_size, TILE);
    assert_eq!(classifier.meta().positive_label, "bright");
}

#[test]
fn classifies_tiles_in_order() {
    let tiles = [
        RgbImage::from_pixel(TILE, TILE, WHITE),
        RgbImage::new(TILE, TILE),
        RgbImage::from_pixel(TILE, TILE, Rgb([255, 0, 0])),
    ];
    let predictions = classifier().classify_batch(&tiles).unwrap();

    assert_eq!(predictions.len(), 3);
    assert!((predictions[0].score - 1.0).abs() < 1e-6);
    assert!(predictions[0].positive);
    assert_eq!(predictions[0].label, "bright");
    assert_eq!(predictions[1].score, 0.0);
    assert_eq!(predictions[1].label, "dark");
    // Pure red is one bright channel out of three.
    assert!((predictions[2].score - 1.0 / 3.0).abs() < 1e-6);
    assert!(!predictions[2].positive);
}

#[test]
fn resizes_tiles_of_another_size() {
    let big = RgbImage::from_pixel(TILE * 3, TILE * 3, WHITE);
    let prediction = classifier().classify(&big).unwrap();
    assert!((prediction.score - 1.0).abs() < 1e-6);
}

#[test]
fn an_empty_batch_gives_no_predictions() {
    assert!(classifier().classify_batch(&[]).unwrap().is_empty());
}

#[test]
fn scan_finds_each_square_once() {
    let corners = [(4, 4), (40, 20)];
    let scene = scene_with_squares(64, 48, &corners);
    // A tiny batch size forces the scan through many partial and full batches.
    let options = ScanOptions { stride: Some(2), batch_size: 7, ..ScanOptions::default() };
    let mut detections = classifier().scan(&scene, &options).unwrap();

    detections.sort_by_key(|d| d.x);
    let found: Vec<(u32, u32)> = detections.iter().map(|d| (d.x, d.y)).collect();
    assert_eq!(found, corners);
    assert!(detections.iter().all(|d| d.size == TILE && d.label == "bright" && d.score > 0.99));
}

#[test]
fn scan_reaches_the_far_edges() {
    // The square sits flush in the bottom-right corner, where a stride of 5 would not
    // land on its own (59 - 8 = 51 is not a multiple of 5).
    let scene = scene_with_squares(59, 37, &[(51, 29)]);
    let options = ScanOptions { stride: Some(5), ..ScanOptions::default() };
    let detections = classifier().scan(&scene, &options).unwrap();
    assert_eq!(detections.len(), 1);
    assert_eq!((detections[0].x, detections[0].y), (51, 29));
}

#[test]
fn scan_threshold_can_be_overridden() {
    let scene = scene_with_squares(32, 32, &[(8, 8)]);
    let strict = ScanOptions { threshold: Some(1.0), stride: Some(3), ..ScanOptions::default() };
    // With stride 3 no window lines up exactly with the square at (8, 8), so nothing is
    // fully white and a threshold of 1.0 finds nothing.
    assert!(classifier().scan(&scene, &strict).unwrap().is_empty());
    let loose = ScanOptions { threshold: Some(0.3), stride: Some(3), ..ScanOptions::default() };
    assert!(!classifier().scan(&scene, &loose).unwrap().is_empty());
}

#[test]
fn scan_rejects_scenes_smaller_than_a_tile() {
    let scene = RgbImage::new(TILE - 1, 100);
    let error = classifier().scan(&scene, &ScanOptions::default()).unwrap_err();
    assert!(matches!(error, Error::SceneTooSmall { .. }));
}

#[test]
fn scan_rejects_bad_options() {
    let scene = RgbImage::new(32, 32);
    for options in [
        ScanOptions { stride: Some(0), ..ScanOptions::default() },
        ScanOptions { batch_size: 0, ..ScanOptions::default() },
        ScanOptions { threshold: Some(1.5), ..ScanOptions::default() },
        ScanOptions { iou_threshold: -0.1, ..ScanOptions::default() },
    ] {
        let error = classifier().scan(&scene, &options).unwrap_err();
        assert!(matches!(error, Error::InvalidOptions(_)), "{options:?}");
    }
}

#[test]
fn accelerated_device_gives_the_same_verdicts() {
    let tiles = [RgbImage::from_pixel(TILE, TILE, WHITE), RgbImage::new(TILE, TILE)];
    let mut classifier =
        Classifier::load_on(fixture("brightness.onnx"), Device::Accelerated).unwrap();
    let predictions = classifier.classify_batch(&tiles).unwrap();
    assert!((predictions[0].score - 1.0).abs() < 1e-2);
    assert!(predictions[1].score.abs() < 1e-2);
}

#[test]
fn load_fails_without_a_sidecar() {
    let error = Classifier::load(fixture("missing.onnx")).err().expect("must fail");
    assert!(matches!(error, Error::Io { .. }));
}

#[test]
fn load_fails_when_tensor_names_do_not_match() {
    let mut meta = ModelMeta::load(&fixture("brightness.json")).unwrap();
    meta.input.name = "pixels".into();
    let error = Classifier::with_meta(fixture("brightness.onnx"), meta, Device::Cpu)
        .err()
        .expect("must fail");
    assert!(matches!(error, Error::InvalidModel(_)));
}

#[test]
fn load_fails_when_the_batch_dimension_is_fixed() {
    let meta = ModelMeta::load(&fixture("brightness.json")).unwrap();
    let error = Classifier::with_meta(fixture("brightness_fixed_batch.onnx"), meta, Device::Cpu)
        .err()
        .expect("must fail");
    assert!(matches!(&error, Error::InvalidModel(message) if message.contains("batch")), "{error}");
}

#[test]
fn load_fails_when_tile_size_mismatches_onnx_shape() {
    let mut meta = ModelMeta::load(&fixture("brightness.json")).unwrap();
    meta.tile_size = TILE * 2;
    let error = Classifier::with_meta(fixture("brightness.onnx"), meta, Device::Cpu)
        .err()
        .expect("must fail");
    assert!(matches!(error, Error::InvalidModel(_)));
}

#[test]
fn classify_supports_custom_threshold_and_chunked_batches() {
    let red = RgbImage::from_pixel(TILE, TILE, Rgb([255, 0, 0])); // mean brightness 1/3
    let mut c = classifier();
    assert!(!c.classify(&red).unwrap().positive);
    assert!(c.classify_with_threshold(&red, 0.3).unwrap().positive);
    assert!(matches!(c.classify_with_threshold(&red, 1.5), Err(Error::InvalidOptions(_))));

    // Exceeds internal batch chunk size (256).
    let many: Vec<RgbImage> = (0..300)
        .map(|i| {
            if i % 2 == 0 {
                RgbImage::from_pixel(TILE, TILE, WHITE)
            } else {
                RgbImage::new(TILE, TILE)
            }
        })
        .collect();
    let preds = c.classify_batch(&many).unwrap();
    assert_eq!(preds.len(), 300);
    assert!(preds.iter().enumerate().all(|(i, p)| p.positive == (i % 2 == 0)));
}

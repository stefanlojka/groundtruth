//! Finding planes in a scene of an airport.
//!
//! The tile classifiers answer "is there a plane in this window?", and a scan slides them
//! across a scene. This network looks at the scene itself and marks each plane's centre and
//! the size of its box, so planes parked wing to wing stay apart. It expects an 8-bit colour
//! image with pixels of about 3 m, and was trained and measured on images taken at 1 m or
//! finer and shrunk to that.
//!
//! `python/groundtruth/detector.py` does the same in Python, where the network is trained:
//! the two must agree.

use std::path::Path;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::classifier::Device;
use crate::error::Result;
use crate::network::{DetectorMeta, Network, peaks};

/// What `kind` says in the description of a plane detector.
pub const PLANE_KIND: &str = "plane-detector";

/// Red, green and blue.
const BANDS: usize = 3;
/// What the network sees beyond the scene's edge: black.
const NO_DATA: f32 = 0.0;

/// A plane found in a scene.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct PlaneDetection {
    pub label: String,
    /// The plane's centre, in pixels from the top-left corner of the scene.
    pub x: f64,
    pub y: f64,
    /// The size of the box around the plane, in pixels.
    pub width: f32,
    pub height: f32,
    pub score: f32,
}

impl PlaneDetection {
    /// The box around the plane: left, top, right and bottom, in pixels. It may reach past
    /// the scene's edge.
    pub fn bounds(&self) -> [f64; 4] {
        let (half_width, half_height) = (f64::from(self.width) / 2.0, f64::from(self.height) / 2.0);
        [self.x - half_width, self.y - half_height, self.x + half_width, self.y + half_height]
    }
}

/// The plane detector, backed by an ONNX Runtime session.
pub struct PlaneDetector(Network);

impl PlaneDetector {
    /// Load `model.onnx` together with the `model.json` description next to it.
    pub fn load_on(model_path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Network::load(model_path.as_ref(), PLANE_KIND, device).map(Self)
    }

    pub fn meta(&self) -> &DetectorMeta {
        &self.0.meta
    }

    /// Find the planes in a scene, best first. `None` uses the threshold stored with the
    /// model.
    pub fn detect(
        &mut self,
        scene: &RgbImage,
        threshold: Option<f32>,
    ) -> Result<Vec<PlaneDetection>> {
        let threshold = self.0.threshold(threshold)?;
        let (width, height) = (scene.width() as usize, scene.height() as usize);
        let stride = self.0.meta.stride;
        // Pixels left over at the far edges begin a cell of their own, as in Python.
        let grid = (height.div_ceil(stride), width.div_ceil(stride));
        let pixels = scene.as_raw();
        let cells = self.0.cells::<BANDS, 5>(
            (height, width),
            grid,
            NO_DATA,
            |_, _| true,
            |band, tile, stride, plane| {
                for (row, line) in tile.rows.clone().zip(plane.chunks_exact_mut(stride)) {
                    for (col, out) in tile.columns.clone().zip(line) {
                        *out = f32::from(pixels[(row * width + col) * BANDS + band]) / 255.0;
                    }
                }
            },
        )?;
        let mut found: Vec<_> = peaks(&cells, grid, stride, threshold)
            .map(|(x, y, [score, _, _, width, height])| {
                let label = self.0.meta.label.clone();
                PlaneDetection { label, x, y, width, height, score }
            })
            .collect();
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(found)
    }
}

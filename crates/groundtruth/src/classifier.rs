//! Loading an exported model and running it on tiles or whole scenes.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use image::RgbImage;
use image::imageops::FilterType;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::meta::ModelMeta;
use crate::scan::{Detection, Window, non_max_suppression, sliding_windows};

/// The verdict for one tile.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Prediction {
    /// The positive or negative label of the model, depending on the score.
    pub label: String,
    /// Whether the score reached the threshold.
    pub positive: bool,
    /// Model probability of the positive label, between 0 and 1.
    pub score: f32,
}

/// Settings for [`Classifier::scan`]. `ScanOptions::default()` is a sensible start.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanOptions {
    /// Pixels between neighbouring windows. `None` uses a quarter of the tile size.
    pub stride: Option<u32>,
    /// Minimum score for a detection. `None` uses the threshold stored with the model.
    pub threshold: Option<f32>,
    /// Overlapping detections above this intersection-over-union are merged.
    pub iou_threshold: f32,
    /// How many windows go through the model at once.
    pub batch_size: usize,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self { stride: None, threshold: None, iou_threshold: 0.2, batch_size: 256 }
    }
}

/// Which hardware runs the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// The CPU, in full 32-bit precision. Scores match the Python export check to about
    /// six decimal places, so the metrics stored with the model apply exactly.
    #[default]
    Cpu,
    /// Whatever accelerator ONNX Runtime prefers on this machine (CoreML on a Mac).
    /// Several times faster on large scenes, but accelerators compute at reduced
    /// precision: scores of borderline tiles can shift by a few hundredths, which can
    /// flip a verdict that sits right at the threshold.
    Accelerated,
}

/// A binary tile classifier backed by an ONNX Runtime session.
pub struct Classifier {
    session: Session,
    meta: ModelMeta,
}

impl Classifier {
    /// Load `model.onnx` together with the `model.json` sidecar next to it, on the CPU.
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_on(model_path, Device::default())
    }

    /// Like [`Classifier::load`], but on the chosen [`Device`].
    pub fn load_on(model_path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let model_path = model_path.as_ref();
        let meta = ModelMeta::load(&ModelMeta::sidecar_path(model_path))?;
        Self::with_meta(model_path, meta, device)
    }

    /// Load a model with an explicitly supplied description.
    pub fn with_meta(
        model_path: impl AsRef<Path>,
        meta: ModelMeta,
        device: Device,
    ) -> Result<Self> {
        meta.validate()?;
        // Left alone, `ort` picks an accelerator by itself, so the choice is always
        // spelled out here to keep results reproducible.
        let policy = match device {
            Device::Cpu => AutoDevicePolicy::PreferCPU,
            Device::Accelerated => AutoDevicePolicy::MaxEfficiency,
        };
        let mut builder = Session::builder(&environment()?)?
            .with_auto_device(policy)
            .map_err(ort::Error::from)?;
        let session = builder.commit_from_file(model_path)?;

        let has =
            |outlets: &[ort::value::Outlet], name: &str| outlets.iter().any(|o| o.name() == name);
        if !has(session.inputs(), &meta.input.name) {
            return Err(Error::InvalidModel(format!(
                "the model has no input named {:?}",
                meta.input.name
            )));
        }
        if !has(session.outputs(), &meta.output.name) {
            return Err(Error::InvalidModel(format!(
                "the model has no output named {:?}",
                meta.output.name
            )));
        }
        Ok(Self { session, meta })
    }

    /// The description the model was loaded with.
    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    /// Classify one tile. See [`Classifier::classify_batch`].
    pub fn classify(&mut self, tile: &RgbImage) -> Result<Prediction> {
        Ok(self.classify_batch(std::slice::from_ref(tile))?.remove(0))
    }

    /// Classify tiles, one prediction per tile in the same order.
    ///
    /// A tile whose size differs from the model's tile size is resized first. That keeps
    /// the call convenient, but the model was trained at one ground resolution, so tiles
    /// cut at a different scale will be classified less reliably.
    pub fn classify_batch(&mut self, tiles: &[RgbImage]) -> Result<Vec<Prediction>> {
        let size = self.meta.tile_size;
        let per_tile = tile_len(size);
        let mut buffer = vec![0.0_f32; tiles.len() * per_tile];
        for (tile, out) in tiles.iter().zip(buffer.chunks_exact_mut(per_tile)) {
            if tile.dimensions() == (size, size) {
                fill_chw(tile, Window { x: 0, y: 0, size }, out);
            } else {
                let resized = image::imageops::resize(tile, size, size, FilterType::Triangle);
                fill_chw(&resized, Window { x: 0, y: 0, size }, out);
            }
        }
        let scores = self.run(&buffer, tiles.len())?;
        Ok(scores.into_iter().map(|score| self.prediction(score, self.meta.threshold)).collect())
    }

    /// Slide the model's tile over a scene and report where the object was found.
    ///
    /// Every window scoring at or above the threshold becomes a candidate, and
    /// overlapping candidates are merged with non-maximum suppression. Detections come
    /// back sorted by score, best first.
    pub fn scan(&mut self, scene: &RgbImage, options: &ScanOptions) -> Result<Vec<Detection>> {
        let size = self.meta.tile_size;
        let stride = options.stride.unwrap_or((size / 4).max(1));
        let threshold = options.threshold.unwrap_or(self.meta.threshold);
        if stride == 0 {
            return Err(Error::InvalidOptions("stride must be positive".into()));
        }
        if options.batch_size == 0 {
            return Err(Error::InvalidOptions("batch size must be positive".into()));
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::InvalidOptions(format!("threshold {threshold} is outside 0..=1")));
        }
        if !(0.0..=1.0).contains(&options.iou_threshold) {
            return Err(Error::InvalidOptions(format!(
                "IoU threshold {} is outside 0..=1",
                options.iou_threshold
            )));
        }
        let (width, height) = scene.dimensions();
        if width < size || height < size {
            return Err(Error::SceneTooSmall { width, height, tile_size: size });
        }

        let per_tile = tile_len(size);
        let windows = sliding_windows(width, height, size, stride);
        let mut buffer = vec![0.0_f32; options.batch_size.min(windows.len()) * per_tile];
        let mut candidates = Vec::new();
        for batch in windows.chunks(options.batch_size) {
            let used = &mut buffer[..batch.len() * per_tile];
            for (window, out) in batch.iter().zip(used.chunks_exact_mut(per_tile)) {
                fill_chw(scene, *window, out);
            }
            let scores = self.run(used, batch.len())?;
            for (window, score) in batch.iter().zip(scores) {
                if score >= threshold {
                    candidates.push(Detection {
                        label: self.meta.positive_label.clone(),
                        x: window.x,
                        y: window.y,
                        size,
                        score,
                    });
                }
            }
        }
        Ok(non_max_suppression(candidates, options.iou_threshold))
    }

    fn prediction(&self, score: f32, threshold: f32) -> Prediction {
        let positive = score >= threshold;
        let label = if positive { &self.meta.positive_label } else { &self.meta.negative_label };
        Prediction { label: label.clone(), positive, score }
    }

    /// Run `count` tiles, already packed as NCHW floats, and return one score per tile.
    fn run(&mut self, data: &[f32], count: usize) -> Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let size = self.meta.tile_size as usize;
        let input = TensorRef::from_array_view(([count, 3, size, size], data))?;
        let outputs = self.session.run(ort::inputs![self.meta.input.name.as_str() => input])?;
        let (_, scores) = outputs[self.meta.output.name.as_str()].try_extract_tensor::<f32>()?;
        if scores.len() != count {
            return Err(Error::InvalidModel(format!(
                "expected {count} scores from the model, got {}",
                scores.len()
            )));
        }
        Ok(scores.to_vec())
    }
}

/// One ONNX Runtime environment shared by every classifier in the process.
fn environment() -> Result<Environment> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut slot = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort::init().with_name("groundtruth").build()?;
    *slot = Some(environment.clone());
    Ok(environment)
}

/// Number of floats one tile occupies in a tensor.
fn tile_len(size: u32) -> usize {
    3 * (size as usize).pow(2)
}

/// Copy one window of an image into `out` as planar RGB floats in `0..=1`.
///
/// Images store pixels interleaved (`RGBRGB...`, row by row); the model wants one full
/// plane per channel (`RRR...GGG...BBB...`), which is the "CHW" layout.
fn fill_chw(image: &RgbImage, window: Window, out: &mut [f32]) {
    let size = window.size as usize;
    let plane = size * size;
    debug_assert_eq!(out.len(), 3 * plane);
    let image_width = image.width() as usize;
    let pixels = image.as_raw();
    for row in 0..size {
        let start = ((window.y as usize + row) * image_width + window.x as usize) * 3;
        let source = &pixels[start..start + size * 3];
        for (col, &[r, g, b]) in source.as_chunks::<3>().0.iter().enumerate() {
            let at = row * size + col;
            out[at] = f32::from(r) / 255.0;
            out[plane + at] = f32::from(g) / 255.0;
            out[2 * plane + at] = f32::from(b) / 255.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn fill_chw_separates_channels_and_respects_the_window() {
        // Each pixel encodes its own position: R = x, G = y, B = 255.
        let image = RgbImage::from_fn(4, 3, |x, y| Rgb([x as u8, y as u8, 255]));
        let mut out = vec![0.0; tile_len(2)];
        fill_chw(&image, Window { x: 2, y: 1, size: 2 }, &mut out);

        let expect = |values: [u8; 4]| values.map(|v| f32::from(v) / 255.0);
        assert_eq!(out[0..4], expect([2, 3, 2, 3])); // red plane: x coordinates
        assert_eq!(out[4..8], expect([1, 1, 2, 2])); // green plane: y coordinates
        assert_eq!(out[8..12], [1.0; 4]); // blue plane
    }
}

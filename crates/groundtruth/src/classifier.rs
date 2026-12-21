//! Loading an exported model and running it on tiles or whole scenes.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use image::RgbImage;
use image::imageops::FilterType;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;
use ort::value::{Outlet, TensorElementType, TensorRef, ValueType};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::meta::ModelMeta;
use crate::scan::{Detection, Window, non_max_suppression, sliding_windows};

/// Default batch size used internally when classifying large slices of tiles.
const DEFAULT_BATCH_SIZE: usize = 256;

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

impl ScanOptions {
    /// The stride a scan with these options uses for a model with tiles of `tile_size`.
    pub fn stride_for(&self, tile_size: u32) -> u32 {
        self.stride.unwrap_or((tile_size / 4).max(1))
    }

    /// The threshold a scan with these options uses for a model described by `meta`.
    pub fn threshold_for(&self, meta: &ModelMeta) -> f32 {
        self.threshold.unwrap_or(meta.threshold)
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
        let session = open_session(model_path.as_ref(), device)?;

        let input =
            session.inputs().iter().find(|o| o.name() == meta.input.name).ok_or_else(|| {
                Error::InvalidModel(format!("the model has no input named {:?}", meta.input.name))
            })?;
        validate_input_outlet(input, meta.tile_size)?;

        let output =
            session.outputs().iter().find(|o| o.name() == meta.output.name).ok_or_else(|| {
                Error::InvalidModel(format!("the model has no output named {:?}", meta.output.name))
            })?;
        validate_output_outlet(output)?;

        Ok(Self { session, meta })
    }

    /// The description the model was loaded with.
    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    /// Classify one tile using the model's default threshold. See [`Classifier::classify_batch`].
    pub fn classify(&mut self, tile: &RgbImage) -> Result<Prediction> {
        self.classify_with_threshold(tile, self.meta.threshold)
    }

    /// Classify one tile using an explicit decision threshold in `0..=1`.
    pub fn classify_with_threshold(
        &mut self,
        tile: &RgbImage,
        threshold: f32,
    ) -> Result<Prediction> {
        Ok(self.classify_batch_with_threshold(std::slice::from_ref(tile), threshold)?.remove(0))
    }

    /// Classify tiles using the model's default threshold, one prediction per tile in order.
    ///
    /// A tile whose size differs from the model's tile size is resized first. That keeps
    /// the call convenient, but the model was trained at one ground resolution, so tiles
    /// cut at a different scale will be classified less reliably.
    pub fn classify_batch(&mut self, tiles: &[RgbImage]) -> Result<Vec<Prediction>> {
        self.classify_batch_with_threshold(tiles, self.meta.threshold)
    }

    /// Like [`Classifier::classify_batch`], with an explicit decision threshold in `0..=1`.
    pub fn classify_batch_with_threshold(
        &mut self,
        tiles: &[RgbImage],
        threshold: f32,
    ) -> Result<Vec<Prediction>> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::InvalidOptions(format!("threshold {threshold} is outside 0..=1")));
        }
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        let size = self.meta.tile_size;
        let per_tile = tile_len(size)?;
        let chunk_len = tiles.len().min(DEFAULT_BATCH_SIZE);
        let buf_len = chunk_len
            .checked_mul(per_tile)
            .ok_or_else(|| Error::InvalidOptions("batch buffer size overflow".into()))?;
        let mut buffer = vec![0.0_f32; buf_len];
        let mut predictions = Vec::with_capacity(tiles.len());
        for chunk in tiles.chunks(DEFAULT_BATCH_SIZE) {
            let used = &mut buffer[..chunk.len() * per_tile];
            for (tile, out) in chunk.iter().zip(used.chunks_exact_mut(per_tile)) {
                if tile.dimensions() == (size, size) {
                    fill_chw(tile, Window { x: 0, y: 0, size }, out);
                } else {
                    let resized = image::imageops::resize(tile, size, size, FilterType::Triangle);
                    fill_chw(&resized, Window { x: 0, y: 0, size }, out);
                }
            }
            let scores = self.run(used, chunk.len())?;
            predictions.extend(scores.into_iter().map(|score| self.prediction(score, threshold)));
        }
        Ok(predictions)
    }

    /// Slide the model's tile over a scene and report where the object was found.
    ///
    /// Every window scoring at or above the threshold becomes a candidate, and
    /// overlapping candidates are merged with non-maximum suppression. Detections come
    /// back sorted by score, best first.
    pub fn scan(&mut self, scene: &RgbImage, options: &ScanOptions) -> Result<Vec<Detection>> {
        let size = self.meta.tile_size;
        let stride = options.stride_for(size);
        let threshold = options.threshold_for(&self.meta);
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

        let per_tile = tile_len(size)?;
        let windows = sliding_windows(width, height, size, stride);
        let buf_len = options
            .batch_size
            .min(windows.len())
            .checked_mul(per_tile)
            .ok_or_else(|| Error::InvalidOptions("batch size is too large".into()))?;
        let mut buffer = vec![0.0_f32; buf_len];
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
        let output = outputs.get(self.meta.output.name.as_str()).ok_or_else(|| {
            Error::InvalidModel(format!(
                "model run did not return output {:?}",
                self.meta.output.name
            ))
        })?;
        let (_, scores) = output.try_extract_tensor::<f32>()?;
        if scores.len() != count {
            return Err(Error::InvalidModel(format!(
                "expected {count} scores from the model, got {}",
                scores.len()
            )));
        }
        Ok(scores.to_vec())
    }
}

fn validate_input_outlet(outlet: &Outlet, tile_size: u32) -> Result<()> {
    let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
        return Err(Error::InvalidModel(format!(
            "input {:?} must be a tensor, got {}",
            outlet.name(),
            outlet.dtype()
        )));
    };
    if *ty != TensorElementType::Float32 {
        return Err(Error::InvalidModel(format!(
            "input {:?} must have element type f32, got {ty}",
            outlet.name()
        )));
    }
    let expected = i64::from(tile_size);
    let dims: &[i64] = shape;
    let valid = dims.len() == 4
        && (dims[1] == -1 || dims[1] == 3)
        && (dims[2] == -1 || dims[2] == expected)
        && (dims[3] == -1 || dims[3] == expected);
    if !valid {
        return Err(Error::InvalidModel(format!(
            "input {:?} has shape {dims:?}, expected [batch, 3, {tile_size}, {tile_size}]",
            outlet.name()
        )));
    }
    // Classification and scanning both run many tiles per call, so a fixed batch size
    // would load fine and then fail on the first batch of a different size.
    if dims[0] != -1 {
        return Err(Error::InvalidModel(format!(
            "input {:?} has a fixed batch size of {}; export it with a dynamic batch dimension",
            outlet.name(),
            dims[0]
        )));
    }
    Ok(())
}

fn validate_output_outlet(outlet: &Outlet) -> Result<()> {
    let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
        return Err(Error::InvalidModel(format!(
            "output {:?} must be a tensor, got {}",
            outlet.name(),
            outlet.dtype()
        )));
    };
    if *ty != TensorElementType::Float32 {
        return Err(Error::InvalidModel(format!(
            "output {:?} must have element type f32, got {ty}",
            outlet.name()
        )));
    }
    let dims: &[i64] = shape;
    if dims.len() != 1 || !(dims[0] == -1 || dims[0] >= 1) {
        return Err(Error::InvalidModel(format!(
            "output {:?} has shape {dims:?}, expected [batch]",
            outlet.name()
        )));
    }
    Ok(())
}

/// Load an ONNX file on the chosen device.
pub(crate) fn open_session(model_path: &Path, device: Device) -> Result<Session> {
    // Left alone, `ort` picks an accelerator by itself, so the choice is always
    // spelled out here to keep results reproducible.
    let policy = match device {
        Device::Cpu => AutoDevicePolicy::PreferCPU,
        Device::Accelerated => AutoDevicePolicy::MaxEfficiency,
    };
    let mut builder =
        Session::builder(&environment()?)?.with_auto_device(policy).map_err(ort::Error::from)?;
    Ok(builder.commit_from_file(model_path)?)
}

/// One ONNX Runtime environment shared by every model in the process.
///
/// ONNX Runtime environments are process-global; the first [`Classifier`] load initializes
/// it with the name `"groundtruth"`.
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
fn tile_len(size: u32) -> Result<usize> {
    let side = size as usize;
    side.checked_mul(side)
        .and_then(|plane| plane.checked_mul(3))
        .ok_or_else(|| Error::InvalidModel(format!("tile_size {size} is too large")))
}

/// Copy one window of an image into `out` as planar RGB floats in `0..=1`.
///
/// Images store pixels interleaved (`RGBRGB...`, row by row); the model wants one full
/// plane per channel (`RRR...GGG...BBB...`), which is the "CHW" layout.
fn fill_chw(image: &RgbImage, window: Window, out: &mut [f32]) {
    let size = window.size as usize;
    let plane = size * size;
    debug_assert_eq!(out.len(), 3 * plane);
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    let image_width = image.width() as usize;
    let pixels = image.as_raw();
    for row in 0..size {
        let start = ((window.y as usize + row) * image_width + window.x as usize) * 3;
        let source = &pixels[start..start + size * 3];
        let row_offset = row * size;
        let r_row = &mut r_plane[row_offset..row_offset + size];
        let g_row = &mut g_plane[row_offset..row_offset + size];
        let b_row = &mut b_plane[row_offset..row_offset + size];
        for (col, &[r, g, b]) in source.as_chunks::<3>().0.iter().enumerate() {
            r_row[col] = f32::from(r) / 255.0;
            g_row[col] = f32::from(g) / 255.0;
            b_row[col] = f32::from(b) / 255.0;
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
        let mut out = vec![0.0; tile_len(2).unwrap()];
        fill_chw(&image, Window { x: 2, y: 1, size: 2 }, &mut out);

        let expect = |values: [u8; 4]| values.map(|v| f32::from(v) / 255.0);
        assert_eq!(out[0..4], expect([2, 3, 2, 3])); // red plane: x coordinates
        assert_eq!(out[4..8], expect([1, 1, 2, 2])); // green plane: y coordinates
        assert_eq!(out[8..12], [1.0; 4]); // blue plane
    }
}

//! What the detectors for whole scenes share, of ships in radar ([`crate::radar`]) and
//! optical images ([`crate::optical`]) and of planes ([`crate::planes`]): the network's
//! description, running it over a scene in tiles, and reading its output's peaks.

use std::ops::Range;
use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};

use crate::classifier::{Device, open_session};
use crate::error::{Error, Result};
use crate::meta::{ModelMeta, SCHEMA_VERSION, TensorSpec};

/// Coasts are bright and moored ships can't be told from the quay, so ships are looked for
/// only this far from land. The networks were trained and measured there.
pub const COAST_M: f64 = 200.0;

/// The JSON description next to an exported detector for whole scenes.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct DetectorMeta {
    pub schema_version: u32,
    pub kind: String,
    pub task: String,
    /// What the network finds, for example `ship`.
    pub label: String,
    /// Detections scoring at least this count.
    pub threshold: f32,
    pub pixel_size_m: f64,
    /// Scenes go through the network in squares of this many pixels, plus `margin` on
    /// each side; their sides are rounded up to a multiple of `multiple`.
    pub tile_size: usize,
    pub margin: usize,
    pub multiple: usize,
    /// Scene pixels per cell of the output.
    pub stride: usize,
    pub input: TensorSpec,
    pub output: TensorSpec,
    /// Credits the training data asks for, to pass on with the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credits: Vec<String>,
}

impl DetectorMeta {
    /// Read and validate a description of the given `kind`, such as
    /// [`RADAR_KIND`](crate::radar::RADAR_KIND).
    pub fn load(path: &Path, kind: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let meta: Self = serde_json::from_str(&text)
            .map_err(|source| Error::Meta { path: path.to_path_buf(), source })?;
        meta.validate(kind)?;
        Ok(meta)
    }

    /// Reject descriptions this crate cannot act on.
    pub fn validate(&self, kind: &str) -> Result<()> {
        let invalid = |what: String| Err(Error::InvalidModel(what));
        if self.kind != kind {
            return invalid(format!("kind {:?} is not {kind:?}", self.kind));
        }
        if self.schema_version != SCHEMA_VERSION {
            return invalid(format!(
                "schema version {} is not supported (expected {SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return invalid(format!("threshold {} is outside 0..=1", self.threshold));
        }
        if self.pixel_size_m.is_nan() || self.pixel_size_m <= 0.0 {
            return invalid(format!("pixel size {} is not positive", self.pixel_size_m));
        }
        let (stride, multiple) = (self.stride, self.multiple);
        if stride == 0
            || multiple == 0
            || self.tile_size == 0
            || !multiple.is_multiple_of(stride)
            || !self.tile_size.is_multiple_of(multiple)
            || !self.margin.is_multiple_of(multiple)
            || self.tile_size > 1 << 14
            || self.margin > self.tile_size
        {
            return invalid(format!(
                "tile {}, margin {}, multiple {multiple} and stride {stride} do not fit together",
                self.tile_size, self.margin
            ));
        }
        Ok(())
    }
}

/// A ship found in a scene.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ShipDetection {
    pub label: String,
    /// The ship's centre, in pixels from the top-left corner of the scene.
    pub x: f64,
    pub y: f64,
    pub length_m: f32,
    pub score: f32,
}

/// Part of a scene that goes through the network at once, margin included.
pub(crate) struct Tile {
    pub rows: Range<usize>,
    pub columns: Range<usize>,
}

/// A detector's network, backed by an ONNX Runtime session.
pub(crate) struct Network {
    session: Session,
    pub meta: DetectorMeta,
}

impl Network {
    /// Load `model.onnx` together with the `model.json` description next to it.
    pub fn load(model_path: &Path, kind: &str, device: Device) -> Result<Self> {
        let meta = DetectorMeta::load(&ModelMeta::sidecar_path(model_path), kind)?;
        let session = open_session(model_path, device)?;
        if !session.inputs().iter().any(|o| o.name() == meta.input.name) {
            return Err(Error::InvalidModel(format!("no input named {:?}", meta.input.name)));
        }
        if !session.outputs().iter().any(|o| o.name() == meta.output.name) {
            return Err(Error::InvalidModel(format!("no output named {:?}", meta.output.name)));
        }
        Ok(Self { session, meta })
    }

    /// The threshold to use: the one given, or the one stored with the model.
    pub fn threshold(&self, given: Option<f32>) -> Result<f32> {
        let threshold = given.unwrap_or(self.meta.threshold);
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::InvalidOptions(format!("threshold {threshold} is outside 0..=1")));
        }
        Ok(threshold)
    }

    /// Find the ships in a scene of `height` x `width` pixels, best first, at `threshold`
    /// or the one stored with the model.
    ///
    /// `is_water` tells where a ship could be: tiles without any are skipped. `read` writes
    /// one band of a tile into a slice of its rows, `stride` values apart, that holds
    /// `no_data`. Only ships whose centre is on the `is_sea` pixels count.
    pub fn detect<const BANDS: usize>(
        &mut self,
        (height, width): (usize, usize),
        threshold: Option<f32>,
        no_data: f32,
        is_water: impl Fn(usize, usize) -> bool,
        read: impl Fn(usize, &Tile, usize, &mut [f32]),
        is_sea: impl Fn(usize, usize) -> bool,
    ) -> Result<Vec<ShipDetection>> {
        let threshold = self.threshold(threshold)?;
        // A cell is `stride` whole pixels: what is left over at the far edges has none.
        let grid = (height / self.meta.stride, width / self.meta.stride);
        let cells = self.cells::<BANDS, 4>((height, width), grid, no_data, is_water, read)?;
        let mut found = Vec::new();
        for (x, y, [score, _, _, length_m]) in peaks(&cells, grid, self.meta.stride, threshold) {
            let pixel_row = (y.max(0.0) as usize).min(height - 1);
            let pixel_col = (x.max(0.0) as usize).min(width - 1);
            if is_sea(pixel_row, pixel_col) {
                let label = self.meta.label.clone();
                found.push(ShipDetection { label, x, y, length_m, score });
            }
        }
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(found)
    }

    /// The network's output for the whole scene, in overlapping tiles so that memory stays
    /// bounded: per cell of a grid of `height` x `width` cells, the score, the offsets x and
    /// y, and what else the network tells of an object there. The grid may count the cells
    /// that pixels left over at the far edges begin; their missing pixels hold `no_data`.
    ///
    /// Tiles without any `is_wanted` pixel are skipped. `read` writes one band of a tile
    /// into a slice of its rows, `stride` values apart, that holds `no_data`.
    pub fn cells<const BANDS: usize, const CHANNELS: usize>(
        &mut self,
        (scene_height, scene_width): (usize, usize),
        (height, width): (usize, usize),
        no_data: f32,
        is_wanted: impl Fn(usize, usize) -> bool,
        read: impl Fn(usize, &Tile, usize, &mut [f32]),
    ) -> Result<Vec<[f32; CHANNELS]>> {
        let DetectorMeta { tile_size, margin, multiple, stride, .. } = self.meta;
        let mut cells = vec![[0.0_f32; CHANNELS]; height * width];
        for top in (0..scene_height).step_by(tile_size) {
            for left in (0..scene_width).step_by(tile_size) {
                let columns = left..(left + tile_size).min(scene_width);
                let mut rows = top..(top + tile_size).min(scene_height);
                if !rows.any(|r| columns.clone().any(|c| is_wanted(r, c))) {
                    continue; // nothing is looked for here, such as ships on land
                }
                let (y0, x0) = (top.saturating_sub(margin), left.saturating_sub(margin));
                let y1 = (top + tile_size + margin).min(scene_height);
                let x1 = (left + tile_size + margin).min(scene_width);
                let rows = (y1 - y0).next_multiple_of(multiple);
                let columns = (x1 - x0).next_multiple_of(multiple);
                let tile = Tile { rows: y0..y1, columns: x0..x1 };
                let mut input = vec![no_data; BANDS * rows * columns];
                for (band, plane) in input.chunks_exact_mut(rows * columns).enumerate() {
                    read(band, &tile, columns, plane);
                }
                let tensor = TensorRef::from_array_view(([1, BANDS, rows, columns], &*input))?;
                let outputs =
                    self.session.run(ort::inputs![self.meta.input.name.as_str() => tensor])?;
                let output = outputs.get(self.meta.output.name.as_str()).ok_or_else(|| {
                    Error::InvalidModel(format!("no output {:?}", self.meta.output.name))
                })?;
                let (shape, values) = output.try_extract_tensor::<f32>()?;
                let (out_rows, out_columns) = (rows / stride, columns / stride);
                if shape[..] != [1, CHANNELS as i64, out_rows as i64, out_columns as i64] {
                    return Err(Error::InvalidModel(format!(
                        "the output has shape {shape:?}, expected [1, {CHANNELS}, {out_rows}, \
                         {out_columns}]"
                    )));
                }
                // Keep the tile's own cells; those of its margin come from its neighbours.
                let bottom = ((top + tile_size) / stride).min(height);
                let right = ((left + tile_size) / stride).min(width);
                let plane = out_rows * out_columns;
                for row in top / stride..bottom {
                    for col in left / stride..right {
                        let at = (row - y0 / stride) * out_columns + col - x0 / stride;
                        cells[row * width + col] = std::array::from_fn(|k| values[k * plane + at]);
                    }
                }
            }
        }
        Ok(cells)
    }
}

/// The objects in a network's output: the cells of a grid of `rows` x `columns` that no
/// neighbour outscores, scoring at least `threshold`. Gives each one's centre, x and y in
/// scene pixels, and its cell's values.
pub(crate) fn peaks<const CHANNELS: usize>(
    cells: &[[f32; CHANNELS]],
    (rows, columns): (usize, usize),
    stride: usize,
    threshold: f32,
) -> impl Iterator<Item = (f64, f64, [f32; CHANNELS])> + '_ {
    (0..rows * columns).filter_map(move |at| {
        let (row, col) = (at / columns, at % columns);
        let values = cells[at];
        let [score, offset_x, offset_y] = [values[0], values[1], values[2]];
        let is_peak = score >= threshold
            && (row.saturating_sub(1)..(row + 2).min(rows)).all(|r| {
                (col.saturating_sub(1)..(col + 2).min(columns))
                    .all(|c| cells[r * columns + c][0] <= score)
            });
        let x = (col as f64 + f64::from(offset_x)) * stride as f64;
        let y = (row as f64 + f64::from(offset_y)) * stride as f64;
        is_peak.then_some((x, y, values))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radar::RADAR_KIND;

    #[test]
    fn a_peak_is_a_cell_no_neighbour_outscores() {
        let score = |s: f32| [s, 0.5, 0.25, 7.0];
        #[rustfmt::skip]
        let cells = [
            0.9, 0.2, 0.0, 0.6,
            0.1, 0.3, 0.0, 0.6,
            0.4, 0.0, 0.5, 0.0,
        ].map(score);
        let found: Vec<_> = peaks(&cells, (3, 4), 2, 0.5).collect();
        // Two neighbours with the same score both count. The 0.5 has a neighbour above it,
        // and the 0.4 is under the threshold.
        assert_eq!(found, [(1.0, 0.5, score(0.9)), (7.0, 0.5, score(0.6)), (7.0, 2.5, score(0.6))]);
        assert_eq!(peaks(&cells, (3, 4), 2, 0.35).count(), 4);
    }

    #[test]
    fn descriptions_that_cannot_work_are_rejected() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/radar.json");
        let good = DetectorMeta::load(&path, RADAR_KIND).unwrap();
        for bad in [
            DetectorMeta { kind: "classifier".into(), ..good.clone() },
            DetectorMeta { schema_version: 2, ..good.clone() },
            DetectorMeta { threshold: 1.5, ..good.clone() },
            DetectorMeta { stride: 0, ..good.clone() },
            DetectorMeta { margin: 9, ..good.clone() },
            DetectorMeta { tile_size: 0, ..good.clone() },
            DetectorMeta { pixel_size_m: 0.0, ..good.clone() },
        ] {
            assert!(matches!(bad.validate(RADAR_KIND), Err(Error::InvalidModel(_))), "{bad:?}");
        }
    }
}

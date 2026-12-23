//! Finding ships in Sentinel-2 images.
//!
//! Like the radar network ([`crate::radar`]), the optical one looks at a whole scene and
//! marks each ship's centre and length. Its scene is a folder with these files, on the same
//! grid of 10 m pixels:
//!
//! - `image.tif`: the bands B02, B03, B04 and B08 (blue, green, red and near infrared) as
//!   16-bit numbers, 0 where there is no data;
//! - `clear.tif`: 0 under clouds and their shadows, anything else where the sky is clear;
//! - `water.tif`: 0 on land, anything else on water.
//!
//! The network sees how far each pixel is above the sea around it, as the sea's own
//! brightness changes from day to day. `scripts/sentinel2_detector.py` does the same in
//! Python, where the network is trained: the two must agree.

use std::path::Path;

use crate::classifier::Device;
use crate::error::{Error, Result};
use crate::geo::GeoReference;
use crate::network::{COAST_M, DetectorMeta, Network, ShipDetection};
use crate::raster::{Bands, Raster, georeference};

/// What `kind` says in the description of an optical detector.
pub const OPTICAL_KIND: &str = "optical-detector";

/// Blue, green, red and near infrared.
const BANDS: usize = 4;
/// The sea's level is measured on blocks this many pixels wide.
const BLOCK: usize = 10;
/// And is the median over this many blocks to each side, so that a ship doesn't hide itself.
const BLOCK_REACH: usize = 2;
/// Brightness above the sea is linear up to about this many digital numbers, then logarithmic.
const SCALE: f32 = 100.0;
/// What the network sees where there is no data: darker than any sea.
const NO_DATA: f32 = -5.0;
/// A patch of the cloud map of at most this many pixels, 0.04 km², counts as clear: many are
/// bright ships taken for clouds.
const CLOUD_PX: usize = 400;

/// A Sentinel-2 scene: four bands, and where its clear open sea is.
pub struct OpticalScene {
    image: Bands,
    /// Water, whatever the sky.
    water: Vec<bool>,
    /// Water under a clear sky, at least [`COAST_M`] from land, with data in every band.
    sea: Vec<bool>,
    /// The sea's level per band and block.
    levels: Vec<Levels>,
    geo: GeoReference,
}

impl OpticalScene {
    /// The files of a scene folder that a detector reads.
    pub const FILES: [&str; 3] = ["image.tif", "clear.tif", "water.tif"];

    /// Read a scene folder.
    ///
    /// # Errors
    ///
    /// Fails when a file is missing or unreadable, or the files don't share one grid of
    /// pixels of about 10 m.
    pub fn read(folder: impl AsRef<Path>) -> Result<Self> {
        let [image_path, clear_path, water_path] = Self::FILES.map(|n| folder.as_ref().join(n));
        let geo = georeference(&image_path)?;
        let image = Bands::read(&image_path, BANDS)?;
        let (width, height) = (image.width, image.height);
        if width < 2 * BLOCK || height < 2 * BLOCK {
            return Err(Error::GeoTiff(format!(
                "{}: is only {width} x {height} pixels",
                image_path.display()
            )));
        }
        let mask = |path: &Path| -> Result<Vec<bool>> {
            let raster = Raster::read_where(path, |_| true)?;
            if (raster.width, raster.height) != (width, height) || georeference(path)? != geo {
                return Err(Error::GeoTiff(format!(
                    "{}: is not on the same grid as image.tif",
                    path.display()
                )));
            }
            Ok(raster.data.iter().map(|&v| v > 0.0).collect()) // false for NaN
        };
        let clear = clear_sky(mask(&clear_path)?, width);
        let water = mask(&water_path)?;
        let mut sea = open_sea(&water, width, COAST_M / 10.0);
        for (i, sea) in sea.iter_mut().enumerate() {
            *sea &= clear[i] && (0..BANDS).all(|band| image.band(band)[i] > 0);
        }
        let levels = (0..BANDS).map(|b| Levels::measure(image.band(b), &sea, width)).collect();
        Ok(Self { image, water, sea, levels, geo })
    }

    pub fn width(&self) -> usize {
        self.image.width
    }

    pub fn height(&self) -> usize {
        self.image.height
    }

    pub fn geo(&self) -> &GeoReference {
        &self.geo
    }

    /// The clear open sea in km², where ships are looked for.
    pub fn sea_km2(&self) -> f64 {
        self.sea.iter().filter(|&&sea| sea).count() as f64 * 1e-4
    }
}

/// The optical ship detector, backed by an ONNX Runtime session.
pub struct OpticalDetector(Network);

impl OpticalDetector {
    /// Load `model.onnx` together with the `model.json` description next to it.
    pub fn load_on(model_path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Network::load(model_path.as_ref(), OPTICAL_KIND, device).map(Self)
    }

    pub fn meta(&self) -> &DetectorMeta {
        &self.0.meta
    }

    /// Find the ships on the clear open sea, best first. `None` uses the threshold stored
    /// with the model.
    pub fn detect(
        &mut self,
        scene: &OpticalScene,
        threshold: Option<f32>,
    ) -> Result<Vec<ShipDetection>> {
        let width = scene.width();
        self.0.detect::<BANDS>(
            (scene.height(), width),
            threshold,
            NO_DATA,
            |row, col| scene.water[row * width + col],
            |band, tile, stride, plane| {
                let values = scene.image.band(band);
                for (row, line) in tile.rows.clone().zip(plane.chunks_exact_mut(stride)) {
                    let level = scene.levels[band].row(row);
                    for (col, out) in tile.columns.clone().zip(line) {
                        let value = values[row * width + col];
                        if value > 0 {
                            *out = ((f32::from(value) - level.at(col)) / SCALE).asinh();
                        }
                    }
                }
            },
            |row, col| scene.sea[row * width + col],
        )
    }
}

/// The cloud map's clear pixels, and its patches of at most [`CLOUD_PX`] of anything else.
fn clear_sky(mut clear: Vec<bool>, width: usize) -> Vec<bool> {
    let height = clear.len() / width;
    let mut seen = clear.clone();
    let mut patch = Vec::new();
    for start in 0..clear.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        patch.clear();
        patch.push(start);
        let mut next = 0;
        while next < patch.len() {
            let (row, col) = (patch[next] / width, patch[next] % width);
            next += 1;
            for r in row.saturating_sub(1)..(row + 2).min(height) {
                for c in col.saturating_sub(1)..(col + 2).min(width) {
                    let at = r * width + c;
                    if !seen[at] {
                        seen[at] = true;
                        patch.push(at);
                    }
                }
            }
        }
        if patch.len() <= CLOUD_PX {
            for &at in &patch {
                clear[at] = true;
            }
        }
    }
    clear
}

/// Water with no land within `coast_px`; what lies beyond the edge doesn't count as land.
fn open_sea(water: &[bool], width: usize, coast_px: f64) -> Vec<bool> {
    let height = water.len() / width;
    let reach = coast_px.ceil() as usize;
    // How far the nearest land is along each pixel's column, up to `reach`.
    let mut away = vec![reach as u16; water.len()];
    for down in [true, false] {
        let mut last = vec![reach as u16; width];
        for step in 0..height {
            let row = if down { step } else { height - 1 - step };
            for (col, last) in last.iter_mut().enumerate() {
                let at = row * width + col;
                *last = if water[at] { (*last + 1).min(reach as u16) } else { 0 };
                away[at] = away[at].min(*last);
            }
        }
    }
    let mut open = vec![false; water.len()];
    for (away, open) in away.chunks_exact(width).zip(open.chunks_exact_mut(width)) {
        if away.iter().all(|&d| usize::from(d) == reach) {
            open.fill(true); // most rows of a scene at sea
            continue;
        }
        for (col, open) in open.iter_mut().enumerate() {
            *open = (col.saturating_sub(reach)..(col + reach + 1).min(width)).all(|c| {
                let (dy, dx) = (f64::from(away[c]), c.abs_diff(col) as f64);
                usize::from(away[c]) == reach || dy * dy + dx * dx >= coast_px * coast_px
            });
        }
    }
    open
}

/// The level of one band's sea, measured on blocks and interpolated between their middles.
struct Levels {
    blocks: Vec<f32>,
    rows: usize,
    columns: usize,
}

impl Levels {
    fn measure(band: &[u16], sea: &[bool], width: usize) -> Self {
        let (rows, columns) = (band.len() / width / BLOCK, width / BLOCK);
        let mut middles = vec![None; rows * columns];
        let mut values = Vec::with_capacity(BLOCK * BLOCK);
        for (i, middle) in middles.iter_mut().enumerate() {
            let (top, left) = (i / columns * BLOCK, i % columns * BLOCK);
            values.clear();
            for row in top..top + BLOCK {
                let line = row * width + left..row * width + left + BLOCK;
                let known = band[line.clone()].iter().zip(&sea[line]).filter(|(_, sea)| **sea);
                values.extend(known.map(|(&v, _)| f32::from(v)));
            }
            *middle = median(&mut values);
        }
        // Blocks beyond the edge mirror those within it.
        let mirrored = |at: isize, size: usize| {
            let size = size as isize;
            let at = at.rem_euclid(2 * size);
            (if at < size { at } else { 2 * size - 1 - at }) as usize
        };
        let around = |i: usize| -> Vec<f32> {
            let (row, col) = ((i / columns) as isize, (i % columns) as isize);
            let reach = -(BLOCK_REACH as isize)..=BLOCK_REACH as isize;
            reach
                .clone()
                .flat_map(|dr| reach.clone().map(move |dc| (row + dr, col + dc)))
                .filter_map(|(r, c)| middles[mirrored(r, rows) * columns + mirrored(c, columns)])
                .collect()
        };
        let overall = median_of_sea(band, sea);
        let blocks = (0..middles.len()).map(|i| median(&mut around(i)).unwrap_or(overall));
        Self { blocks: blocks.collect(), rows, columns }
    }

    /// The levels along one row of pixels.
    fn row(&self, row: usize) -> RowLevels<'_> {
        let (block, share) = between(row, self.rows);
        let line = |r: usize| &self.blocks[r * self.columns..(r + 1) * self.columns];
        RowLevels { above: line(block), below: line(block + 1), share }
    }
}

struct RowLevels<'a> {
    above: &'a [f32],
    below: &'a [f32],
    share: f32,
}

impl RowLevels<'_> {
    fn at(&self, col: usize) -> f32 {
        let (block, share) = between(col, self.above.len());
        let mix = |c: usize| self.above[c] * (1.0 - self.share) + self.below[c] * self.share;
        mix(block) * (1.0 - share) + mix(block + 1) * share
    }
}

/// The block whose middle comes before a pixel's, and how far the pixel is towards the next
/// block's middle, 0 to 1.
fn between(pixel: usize, blocks: usize) -> (usize, f32) {
    let at = (pixel as f64 + 0.5) / BLOCK as f64 - 0.5;
    let block = (at.max(0.0) as usize).min(blocks - 2);
    (block, (at - block as f64).clamp(0.0, 1.0) as f32)
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    let half = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[half]
    } else {
        values[half - 1] + (values[half] - values[half - 1]) * 0.5
    })
}

/// The median of all of a band's sea, 0 if there is none.
fn median_of_sea(band: &[u16], sea: &[bool]) -> f32 {
    let mut counts = vec![0_usize; 1 << 16];
    for (&value, _) in band.iter().zip(sea).filter(|(_, sea)| **sea) {
        counts[usize::from(value)] += 1;
    }
    let total: usize = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    // The value at a place in the sorted sea.
    let nth = |place: usize| {
        let mut before = 0;
        counts
            .iter()
            .position(|count| {
                before += count;
                before > place
            })
            .unwrap_or(0) as f32
    };
    (nth((total - 1) / 2) + nth(total / 2)) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_patches_of_the_cloud_map_count_as_clear() {
        let width = 60;
        let mut clear = vec![true; width * 60];
        let mut cloud = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| {
            for row in rows {
                clear[row * width + columns.start..row * width + columns.end].fill(false);
            }
        };
        cloud(0..20, 0..20); // 400 pixels
        cloud(30..50, 10..30); // 401 with the corner below, joined diagonally
        cloud(50..51, 30..31);
        let sky = clear_sky(clear, width);
        assert!(sky[0] && sky[19 * width + 19]);
        assert!(!sky[30 * width + 10] && !sky[50 * width + 30]);
        assert_eq!(sky.iter().filter(|&&c| !c).count(), 401);
    }

    #[test]
    fn the_open_sea_starts_200_m_from_land() {
        let width = 60;
        let mut water = vec![true; width * 60];
        water[30 * width + 30] = false;
        let sea = open_sea(&water, width, 20.0);
        assert!(!sea[30 * width + 49] && sea[30 * width + 50]);
        assert!(!sea[49 * width + 30] && sea[50 * width + 30]);
        assert!(sea[42 * width + 46] && !sea[42 * width + 45]); // 12 and 16 make 20
        assert!(sea[0]); // beyond the edge is not land
    }

    #[test]
    fn the_sea_level_follows_a_step_and_not_a_ship() {
        let (width, height) = (200, 100);
        let mut band: Vec<u16> =
            (0..width * height).map(|i| if i % width < 100 { 1100 } else { 1400 }).collect();
        for row in 40..60 {
            band[row * width + 30..row * width + 40].fill(9000); // two whole blocks
        }
        let levels = Levels::measure(&band, &vec![true; band.len()], width);
        assert_eq!(levels.row(50).at(35), 1100.0);
        assert_eq!(levels.row(50).at(150), 1400.0);
        // Without any sea around, the level is that of all the sea.
        let far: Vec<bool> = (0..band.len()).map(|i| i % width >= 150).collect();
        assert_eq!(Levels::measure(&band, &far, width).row(0).at(0), 1400.0);
        assert_eq!(Levels::measure(&band, &vec![false; band.len()], width).row(0).at(0), 0.0);
    }
}

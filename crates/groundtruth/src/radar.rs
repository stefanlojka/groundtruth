//! Finding ships in Sentinel-1 radar scenes.
//!
//! Unlike the tile classifiers, the radar network looks at a whole scene and marks each
//! ship's centre and length. Its scene is a folder with the backscatter of both
//! polarizations and a water mask, on the same grid of 10 m pixels:
//!
//! - `VV_dB.tif` and `VH_dB.tif`: backscatter in dB, NaN or the file's no-data value where
//!   there is none;
//! - `water.tif`: 0 on land, anything else on water;
//! - `scene.json`: only for [`earlier_days`], with the time the satellite passed in `start`.
//!
//! In one radar image a buoy or a wind turbine looks much like a ship. [`earlier_days`]
//! looks at the same spot in earlier scenes, and [`EarlierDays::is_fixed`] tells the
//! objects that were there before.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::classifier::Device;
use crate::error::{Error, Result};
use crate::geo::GeoReference;
use crate::network::{COAST_M, DetectorMeta, Network, ShipDetection};
use crate::raster::{Block, Raster, georeference};

/// What `kind` says in the description of a radar detector.
pub const RADAR_KIND: &str = "radar-detector";
/// A spot this much brighter than the sea around it, in VV and VH on average, is bright.
const BRIGHT_DB: f64 = 6.0;
/// How far, in pixels, a fixed object's bright spot may lie from the detection.
const SPOT_REACH: usize = 3;
/// The sea around a pixel is a square this far to each side, less the middle one.
const BACKGROUND_REACH: usize = 25;
const GUARD_REACH: usize = 5;
/// Fewer earlier days than this can't tell a fixed object from a ship that lay there.
const MIN_EARLIER_DAYS: usize = 2;

/// A radar scene: both polarizations and the water mask, on one grid.
pub struct RadarScene {
    vv: Raster,
    vh: Raster,
    water: Raster,
    geo: GeoReference,
}

impl RadarScene {
    /// The files of a scene folder that a detector reads.
    pub const FILES: [&str; 3] = ["VV_dB.tif", "VH_dB.tif", "water.tif"];

    /// Read a scene folder.
    ///
    /// # Errors
    ///
    /// Fails when a file is missing or unreadable, or the files don't share one grid.
    pub fn read(folder: impl AsRef<Path>) -> Result<Self> {
        Self::read_where(folder.as_ref(), |_| true)
    }

    fn read_where(folder: &Path, wanted: impl Fn(Block) -> bool) -> Result<Self> {
        let [vv, vh, water] = Self::FILES.map(|name| folder.join(name));
        let geo = georeference(&vv)?;
        let scene = Self {
            vv: Raster::read_where(&vv, &wanted)?,
            vh: Raster::read_where(&vh, &wanted)?,
            water: Raster::read_where(&water, &wanted)?,
            geo,
        };
        for (path, raster) in [(&vh, &scene.vh), (&water, &scene.water)] {
            if (raster.width, raster.height) != (scene.vv.width, scene.vv.height)
                || georeference(path)? != geo
            {
                return Err(Error::GeoTiff(format!(
                    "{}: is not on the same grid as VV_dB.tif",
                    path.display()
                )));
            }
        }
        Ok(scene)
    }

    pub fn width(&self) -> usize {
        self.vv.width
    }

    pub fn height(&self) -> usize {
        self.vv.height
    }

    pub fn geo(&self) -> &GeoReference {
        &self.geo
    }

    fn is_water(&self, row: usize, col: usize) -> bool {
        self.water.at(row, col) > 0.0 // false for NaN
    }

    /// Whether a pixel has data and no land within `coast_px`; what lies beyond the
    /// scene's edge is not known, and doesn't count as land.
    fn is_open_sea(&self, row: usize, col: usize, coast_px: f64) -> bool {
        if self.vv.at(row, col).is_nan() || !self.is_water(row, col) {
            return false;
        }
        let reach = coast_px.ceil() as usize;
        let rows = row.saturating_sub(reach)..(row + reach + 1).min(self.height());
        rows.into_iter().all(|r| {
            let columns = col.saturating_sub(reach)..(col + reach + 1).min(self.width());
            columns.into_iter().all(|c| {
                let (dy, dx) = (r.abs_diff(row) as f64, c.abs_diff(col) as f64);
                dy * dy + dx * dx >= coast_px * coast_px || self.is_water(r, c)
            })
        })
    }

    /// How much brighter a pixel is than the sea around it in dB, as the mean of VV and VH;
    /// `None` where it has no data, is land, or has too little sea around it. The pixel
    /// must lie at least `BACKGROUND_REACH` from the scene's edge.
    fn contrast(&self, row: usize, col: usize) -> Option<f64> {
        let mut sum = 0.0;
        for band in [&self.vv, &self.vh] {
            if !self.is_water(row, col) || !band.at(row, col).is_finite() {
                return None;
            }
            let (mut power, mut count) = (0.0, 0_usize);
            for r in row - BACKGROUND_REACH..=row + BACKGROUND_REACH {
                for c in col - BACKGROUND_REACH..=col + BACKGROUND_REACH {
                    let guarded = r.abs_diff(row) <= GUARD_REACH && c.abs_diff(col) <= GUARD_REACH;
                    let db = band.at(r, c);
                    if !guarded && db.is_finite() && self.is_water(r, c) {
                        power += 10_f64.powf(f64::from(db) / 10.0);
                        count += 1;
                    }
                }
            }
            let ring = (2 * BACKGROUND_REACH + 1).pow(2) - (2 * GUARD_REACH + 1).pow(2);
            if 4 * count <= ring {
                return None;
            }
            sum += f64::from(band.at(row, col)) - 10.0 * (power / count as f64).log10();
        }
        Some(sum / 2.0)
    }
}

/// The radar ship detector, backed by an ONNX Runtime session.
pub struct RadarDetector(Network);

impl RadarDetector {
    /// Load `model.onnx` together with the `model.json` description next to it.
    pub fn load_on(model_path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Network::load(model_path.as_ref(), RADAR_KIND, device).map(Self)
    }

    pub fn meta(&self) -> &DetectorMeta {
        &self.0.meta
    }

    /// Find the ships at least [`COAST_M`] from land, best first. `None` uses the threshold
    /// stored with the model.
    pub fn detect(
        &mut self,
        scene: &RadarScene,
        threshold: Option<f32>,
    ) -> Result<Vec<ShipDetection>> {
        let coast_px = COAST_M / self.0.meta.pixel_size_m;
        let width = scene.width();
        let bands = [&scene.vv, &scene.vh];
        self.0.detect::<2>(
            (scene.height(), width),
            threshold,
            f32::NAN,
            |row, col| scene.is_water(row, col),
            |band, tile, stride, plane| {
                for (row, line) in tile.rows.clone().zip(plane.chunks_exact_mut(stride)) {
                    let columns = row * width + tile.columns.start..row * width + tile.columns.end;
                    line[..columns.len()].copy_from_slice(&bands[band].data[columns]);
                }
            },
            |row, col| scene.is_open_sea(row, col, coast_px),
        )
    }
}

/// What earlier scenes show at a detection's spot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
pub struct EarlierDays {
    /// Earlier days whose scene shows the spot.
    pub earlier_days: usize,
    /// Those on which it was bright.
    pub bright_days: usize,
}

impl EarlierDays {
    /// Whether the spot was bright on at least a third of the earlier days, given at least
    /// two: a fixed object, such as a buoy or a turbine, or a ship at anchor since.
    pub fn is_fixed(&self) -> bool {
        self.earlier_days >= MIN_EARLIER_DAYS
            && self.bright_days >= 1
            && 3 * self.bright_days >= self.earlier_days
    }
}

/// The day a scene was taken, `YYYY-MM-DD` in UTC, from its `scene.json`.
pub fn scene_day(folder: impl AsRef<Path>) -> Result<String> {
    #[derive(Deserialize)]
    struct Info {
        start: String,
    }
    let path = folder.as_ref().join("scene.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|source| Error::Io { path: path.clone(), source })?;
    let info: Info =
        serde_json::from_str(&text).map_err(|source| Error::Meta { path: path.clone(), source })?;
    let day = info.start.get(..10).filter(|day| {
        day.bytes().enumerate().all(|(i, b)| match i {
            4 | 7 => b == b'-',
            _ => b.is_ascii_digit(),
        })
    });
    day.map(str::to_owned).ok_or_else(|| {
        let what = format!("start {:?} is not a date and time", info.start);
        Error::InvalidOptions(format!("{}: {what}", path.display()))
    })
}

/// Look at each detection's spot in the scenes of `history` taken on days before `day`;
/// later ones, and the scene itself, are never used. Also returns the folders that showed
/// at least one of the detections.
pub fn earlier_days(
    scene: &RadarScene,
    day: &str,
    detections: &[ShipDetection],
    history: &[PathBuf],
) -> Result<(Vec<EarlierDays>, Vec<PathBuf>)> {
    const EDGE: usize = BACKGROUND_REACH + SPOT_REACH;
    // Several scenes of one day count once.
    let mut shown: Vec<BTreeSet<String>> = vec![BTreeSet::new(); detections.len()];
    let mut bright = shown.clone();
    let mut used = Vec::new();
    for folder in history {
        let other_day = scene_day(folder)?;
        if other_day.as_str() >= day {
            continue;
        }
        let vv_path = folder.join(RadarScene::FILES[0]);
        let geo = georeference(&vv_path)?;
        let spots = detections
            .iter()
            .map(|d| scene.geo.pixel_in(&geo, d.x, d.y))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                Error::GeoTiff(format!(
                    "{}: cannot be laid over the scene; both need WGS 84, a WGS 84 UTM zone \
                     or Web Mercator",
                    vv_path.display()
                ))
            })?;
        // Read only the parts of the earlier scene around the detections.
        let near = |start: usize, end: usize, at: f64| {
            at + EDGE as f64 + 1.0 >= start as f64 && at - (EDGE as f64) <= end as f64
        };
        let earlier = RadarScene::read_where(folder, |b| {
            spots.iter().any(|&(x, y)| near(b.left, b.right, x) && near(b.top, b.bottom, y))
        })?;
        let mut any = false;
        for (i, &(x, y)) in spots.iter().enumerate() {
            let inside =
                |at: f64, size: usize| at >= EDGE as f64 && at < size.saturating_sub(EDGE) as f64;
            if !inside(x, earlier.width()) || !inside(y, earlier.height()) {
                continue;
            }
            let (row, col) = (y as usize, x as usize);
            if earlier.contrast(row, col).is_none() {
                continue;
            }
            any = true;
            shown[i].insert(other_day.clone());
            let is_bright = (row - SPOT_REACH..=row + SPOT_REACH).any(|r| {
                (col - SPOT_REACH..=col + SPOT_REACH)
                    .any(|c| earlier.contrast(r, c).is_some_and(|db| db >= BRIGHT_DB))
            });
            if is_bright {
                bright[i].insert(other_day.clone());
            }
        }
        if any {
            used.push(folder.clone());
        }
    }
    let days = shown.iter().zip(&bright);
    let days = days.map(|(s, b)| EarlierDays { earlier_days: s.len(), bright_days: b.len() });
    Ok((days.collect(), used))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_third_of_at_least_two_earlier_days_makes_a_fixed_object() {
        let fixed =
            |bright_days, earlier_days| EarlierDays { earlier_days, bright_days }.is_fixed();
        assert!(!fixed(0, 0) && !fixed(1, 1) && !fixed(0, 2));
        assert!(fixed(1, 2) && fixed(1, 3) && fixed(2, 6));
        assert!(!fixed(1, 4) && !fixed(3, 10) && fixed(4, 10));
    }

    /// A sea of `width` x `height` pixels at -20 dB, with land in column 0.
    fn sea(width: usize, height: usize) -> RadarScene {
        let band = Raster { width, height, data: vec![-20.0; width * height] };
        let mut water = Raster { data: vec![1.0; width * height], ..band.clone() };
        for row in 0..height {
            water.data[row * width] = 0.0;
        }
        let geo = GeoReference::new([600_000.0, 10.0, 0.0, 6_400_000.0, 0.0, -10.0], Some(32632));
        RadarScene { vv: band.clone(), vh: band, water, geo }
    }

    #[test]
    fn the_open_sea_starts_200_m_from_land() {
        let mut scene = sea(60, 60);
        assert!(!scene.is_open_sea(30, 19, 20.0));
        assert!(scene.is_open_sea(30, 20, 20.0));
        assert!(scene.is_open_sea(0, 20, 20.0)); // beyond the edge is not land
        scene.vv.data[30 * 60 + 25] = f32::NAN;
        assert!(!scene.is_open_sea(30, 25, 20.0));
    }

    #[test]
    fn contrast_is_measured_against_the_sea_around() {
        let mut scene = sea(80, 80);
        scene.vv.data[40 * 80 + 40] = -8.0;
        scene.vh.data[40 * 80 + 40] = -10.0;
        assert!((scene.contrast(40, 40).unwrap() - 11.0).abs() < 1e-6);
        // The bright pixel lies within the guard of its neighbour, not in its background.
        assert!(scene.contrast(40, 41).unwrap().abs() < 1e-6);
        scene.water.data[40 * 80 + 40] = 0.0;
        assert_eq!(scene.contrast(40, 40), None);
    }
}

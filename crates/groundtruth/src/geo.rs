//! Where a scene's pixels are on the Earth, read from GeoTIFF tags.
//!
//! A GeoTIFF maps pixel positions to coordinates in a map projection, and names the
//! projection by its EPSG code. [`GeoReference`] reads that mapping, and converts map
//! coordinates to longitude and latitude for WGS 84 (EPSG:4326), the WGS 84 UTM zones
//! (EPSG:32601 to 32660 north, 32701 to 32760 south) and Web Mercator (EPSG:3857). Other
//! projections keep their map coordinates only.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use tiff::decoder::Decoder;
use tiff::tags::Tag;

use crate::error::{Error, Result};

const MODEL_PIXEL_SCALE: Tag = Tag::ModelPixelScaleTag;
const MODEL_TIEPOINT: Tag = Tag::ModelTiepointTag;
const MODEL_TRANSFORMATION: Tag = Tag::ModelTransformationTag;
const GEO_KEY_DIRECTORY: Tag = Tag::GeoKeyDirectoryTag;

const RASTER_TYPE_KEY: u16 = 1025;
const GEOGRAPHIC_TYPE_KEY: u16 = 2048;
const PROJECTED_TYPE_KEY: u16 = 3072;
const PIXEL_IS_POINT: u16 = 2;
/// GeoTIFF's code for a coordinate system defined in the file rather than by EPSG.
const USER_DEFINED: u16 = 32767;

/// The mapping from a scene's pixels to map coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoReference {
    /// `x = t[0] + t[1] * col + t[2] * row` and `y = t[3] + t[4] * col + t[5] * row`, where
    /// `(col, row)` counts pixels from the top-left corner of the top-left pixel.
    transform: [f64; 6],
    epsg: Option<u16>,
}

impl GeoReference {
    /// Build one from an affine transform (see [`GeoReference::to_map`]) and an EPSG code.
    pub fn new(transform: [f64; 6], epsg: Option<u16>) -> Self {
        Self { transform, epsg }
    }

    /// Read the georeference of a GeoTIFF. Returns `None` for a file that is not a TIFF,
    /// or a TIFF without GeoTIFF tags.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read, or its GeoTIFF tags are malformed or describe
    /// the position only by control points, which this reader does not support.
    pub fn read(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let path = path.as_ref();
        let io = |source| Error::Io { path: path.to_path_buf(), source };
        let invalid = |what: String| Error::GeoTiff(format!("{}: {what}", path.display()));

        let mut file = BufReader::new(File::open(path).map_err(io)?);
        let mut magic = [0u8; 4];
        if file.read_exact(&mut magic).is_err() || !is_tiff(&magic) {
            return Ok(None);
        }
        file.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut tiff = Decoder::new(file).map_err(|e| invalid(e.to_string()))?;
        let mut f64s = |tag| -> Result<Option<Vec<f64>>> {
            match tiff.find_tag(tag).map_err(|e| invalid(e.to_string()))? {
                Some(value) => value.into_f64_vec().map(Some).map_err(|e| invalid(e.to_string())),
                None => Ok(None),
            }
        };
        let matrix = f64s(MODEL_TRANSFORMATION)?;
        let tiepoints = f64s(MODEL_TIEPOINT)?;
        let scale = f64s(MODEL_PIXEL_SCALE)?;
        let keys = match tiff.find_tag(GEO_KEY_DIRECTORY).map_err(|e| invalid(e.to_string()))? {
            Some(value) => value.into_u16_vec().map_err(|e| invalid(e.to_string()))?,
            None => Vec::new(),
        };

        let transform = match (matrix, tiepoints, scale) {
            (Some(m), _, _) => {
                if m.len() != 16 {
                    return Err(invalid(format!("transformation has {} values, not 16", m.len())));
                }
                [m[3], m[0], m[1], m[7], m[4], m[5]]
            }
            (None, Some(t), Some(s)) if t.len() == 6 && s.len() >= 2 => {
                // Pixel (I, J) is at map (X, Y); rows go down while map y goes up.
                let (i, j, x, y) = (t[0], t[1], t[3], t[4]);
                [x - i * s[0], s[0], 0.0, y + j * s[1], 0.0, -s[1]]
            }
            (None, Some(t), _) if t.len() > 6 => {
                return Err(invalid(
                    "the position is given by control points, which are not supported; \
                     warp the image to a map projection first"
                        .into(),
                ));
            }
            (None, None, None) if keys.is_empty() => return Ok(None),
            _ => return Err(invalid("incomplete georeference tags".into())),
        };

        let key = |id: u16| geo_key(&keys, id);
        let mut reference = Self {
            transform,
            epsg: key(PROJECTED_TYPE_KEY)
                .or_else(|| key(GEOGRAPHIC_TYPE_KEY))
                .filter(|&code| code != USER_DEFINED),
        };
        if key(RASTER_TYPE_KEY) == Some(PIXEL_IS_POINT) {
            // The tags place pixel centres; shift by half a pixel to place pixel corners.
            let (x, y) = reference.to_map(-0.5, -0.5);
            reference.transform[0] = x;
            reference.transform[3] = y;
        }
        Ok(Some(reference))
    }

    /// The EPSG code of the map coordinates, when the file gives one.
    pub fn epsg(&self) -> Option<u16> {
        self.epsg
    }

    /// Map coordinates of a position in pixels from the top-left corner of the scene.
    pub fn to_map(&self, col: f64, row: f64) -> (f64, f64) {
        let t = &self.transform;
        (t[0] + t[1] * col + t[2] * row, t[3] + t[4] * col + t[5] * row)
    }

    /// Longitude and latitude in degrees of a position in pixels, when the map
    /// coordinates are in a projection this crate can convert.
    pub fn to_lon_lat(&self, col: f64, row: f64) -> Option<(f64, f64)> {
        let (x, y) = self.to_map(col, row);
        lon_lat(self.epsg?, x, y)
    }

    /// Where a position in this image's pixels lies in the pixels of `other`, when both
    /// share a projection or each converts to longitude and latitude.
    pub fn pixel_in(&self, other: &Self, col: f64, row: f64) -> Option<(f64, f64)> {
        let (x, y) = if self.epsg.is_some() && self.epsg == other.epsg {
            self.to_map(col, row)
        } else {
            let (lon, lat) = self.to_lon_lat(col, row)?;
            from_lon_lat(other.epsg?, lon, lat)?
        };
        let t = &other.transform;
        let determinant = t[1] * t[5] - t[2] * t[4];
        if determinant == 0.0 {
            return None;
        }
        let (dx, dy) = (x - t[0], y - t[3]);
        Some(((t[5] * dx - t[2] * dy) / determinant, (t[1] * dy - t[4] * dx) / determinant))
    }

    /// The size of a pixel on the ground in metres, as the mean of its width and height at
    /// `(col, row)`, when the map coordinates convert to longitude and latitude.
    pub fn pixel_size_m(&self, col: f64, row: f64) -> Option<f64> {
        let here = self.to_lon_lat(col, row)?;
        let right = self.to_lon_lat(col + 1.0, row)?;
        let below = self.to_lon_lat(col, row + 1.0)?;
        Some((ground_distance_m(here, right) + ground_distance_m(here, below)) / 2.0)
    }
}

/// Great-circle distance between two longitude and latitude pairs, on a sphere of the
/// Earth's mean radius: within half a percent of the ellipsoid, plenty for a pixel size.
fn ground_distance_m(a: (f64, f64), b: (f64, f64)) -> f64 {
    const MEAN_RADIUS_M: f64 = 6_371_008.8;
    let (lat1, lat2) = (a.1.to_radians(), b.1.to_radians());
    let half_dlat = (lat2 - lat1) / 2.0;
    let half_dlon = (b.0 - a.0).to_radians() / 2.0;
    let h = half_dlat.sin().powi(2) + lat1.cos() * lat2.cos() * half_dlon.sin().powi(2);
    2.0 * MEAN_RADIUS_M * h.sqrt().asin()
}

fn is_tiff(magic: &[u8; 4]) -> bool {
    matches!(magic, [b'I', b'I', 42 | 43, 0] | [b'M', b'M', 0, 42 | 43])
}

/// A GeoKey stored directly in the key directory.
fn geo_key(directory: &[u16], id: u16) -> Option<u16> {
    // A four-number header, then four numbers per key: id, location, count, value. A
    // location of 0 means the value is the fourth number itself.
    directory
        .get(4..)?
        .as_chunks::<4>()
        .0
        .iter()
        .find(|&&[key, location, _, _]| key == id && location == 0)
        .map(|entry| entry[3])
}

/// Longitude and latitude in degrees of map coordinates `(x, y)` in the projection with
/// the given EPSG code, for WGS 84, its UTM zones and Web Mercator; `None` for others.
pub fn lon_lat(epsg: u16, x: f64, y: f64) -> Option<(f64, f64)> {
    match epsg {
        4326 => Some((x, y)),
        3857 => {
            let lon = (x / WGS84_A).to_degrees();
            let lat = (y / WGS84_A).sinh().atan().to_degrees();
            Some((lon, lat))
        }
        32601..=32660 => Some(utm_to_lon_lat(epsg - 32600, true, x, y)),
        32701..=32760 => Some(utm_to_lon_lat(epsg - 32700, false, x, y)),
        _ => None,
    }
}

/// Map coordinates of a longitude and latitude in degrees: the inverse of [`lon_lat`], for
/// the same projections.
pub fn from_lon_lat(epsg: u16, lon: f64, lat: f64) -> Option<(f64, f64)> {
    match epsg {
        4326 => Some((lon, lat)),
        3857 => Some((WGS84_A * lon.to_radians(), WGS84_A * lat.to_radians().tan().asinh())),
        32601..=32660 => Some(lon_lat_to_utm(epsg - 32600, true, lon, lat)),
        32701..=32760 => Some(lon_lat_to_utm(epsg - 32700, false, lon, lat)),
        _ => None,
    }
}

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;

/// Inverse transverse Mercator on the WGS 84 ellipsoid, in Krüger's series to the third
/// order in `n`, which is accurate to about a millimetre within a zone.
fn utm_to_lon_lat(zone: u16, north: bool, easting: f64, northing: f64) -> (f64, f64) {
    const K0: f64 = 0.9996;
    let n = WGS84_F / (2.0 - WGS84_F);
    let (n2, n3) = (n * n, n * n * n);
    let a = WGS84_A / (1.0 + n) * (1.0 + n2 / 4.0 + n2 * n2 / 64.0);
    let beta =
        [n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0, n2 / 48.0 + n3 / 15.0, 17.0 * n3 / 480.0];
    let delta =
        [2.0 * n - 2.0 * n2 / 3.0 - 2.0 * n3, 7.0 * n2 / 3.0 - 8.0 * n3 / 5.0, 56.0 * n3 / 15.0];

    let false_northing = if north { 0.0 } else { 10_000_000.0 };
    let xi = (northing - false_northing) / (K0 * a);
    let eta = (easting - 500_000.0) / (K0 * a);
    let (mut xi1, mut eta1) = (xi, eta);
    for (j, b) in (1..=3).zip(beta) {
        let k = 2.0 * f64::from(j);
        xi1 -= b * (k * xi).sin() * (k * eta).cosh();
        eta1 -= b * (k * xi).cos() * (k * eta).sinh();
    }
    let chi = (xi1.sin() / eta1.cosh()).asin();
    let mut lat = chi;
    for (j, d) in (1..=3).zip(delta) {
        lat += d * (2.0 * f64::from(j) * chi).sin();
    }
    let central_meridian = f64::from(zone) * 6.0 - 183.0;
    let lon = central_meridian + eta1.sinh().atan2(xi1.cos()).to_degrees();
    (lon, lat.to_degrees())
}

/// Transverse Mercator on the WGS 84 ellipsoid, in the same series as [`utm_to_lon_lat`].
fn lon_lat_to_utm(zone: u16, north: bool, lon: f64, lat: f64) -> (f64, f64) {
    const K0: f64 = 0.9996;
    let n = WGS84_F / (2.0 - WGS84_F);
    let (n2, n3) = (n * n, n * n * n);
    let a = WGS84_A / (1.0 + n) * (1.0 + n2 / 4.0 + n2 * n2 / 64.0);
    let alpha = [
        n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0,
        13.0 * n2 / 48.0 - 3.0 * n3 / 5.0,
        61.0 * n3 / 240.0,
    ];
    let from_meridian = (lon - (f64::from(zone) * 6.0 - 183.0)).to_radians();
    let sin_lat = lat.to_radians().sin();
    let e = 2.0 * n.sqrt() / (1.0 + n);
    let t = (sin_lat.atanh() - e * (e * sin_lat).atanh()).sinh();
    let xi1 = t.atan2(from_meridian.cos());
    let eta1 = (from_meridian.sin() / t.hypot(1.0)).atanh();
    let (mut xi, mut eta) = (xi1, eta1);
    for (j, a) in (1..=3).zip(alpha) {
        let k = 2.0 * f64::from(j);
        xi += a * (k * xi1).sin() * (k * eta1).cosh();
        eta += a * (k * xi1).cos() * (k * eta1).sinh();
    }
    let false_northing = if north { 0.0 } else { 10_000_000.0 };
    (500_000.0 + K0 * a * eta, false_northing + K0 * a * xi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (EPSG, x, y, longitude, latitude), converted by pyproj 3 (PROJ).
    const REFERENCE: [(u16, f64, f64, f64, f64); 12] = [
        (32610, 551000.0, 4166000.0, -122.4219357989, 37.6397240601),
        (32610, 500000.0, 0.0, -123.0, 0.0),
        (32610, 166021.0, 4000000.0, -126.7089151868, 36.0872671950),
        (32610, 833978.0, 7000000.0, -116.4034667938, 62.9753857422),
        (32610, 389000.0, 3730000.0, -124.1978071839, 33.7041734619),
        (32611, 384000.0, 3738000.0, -118.2527998097, 33.7757756991),
        (32756, 334000.0, 6252000.0, 151.2055146869, -33.8592617045),
        (32756, 700000.0, 9990000.0, 154.7970550363, -0.0904283392),
        (32633, 500000.0, 9300000.0, 15.0, 83.7483453572),
        (3857, -13627000.0, 4546000.0, -122.4134237670, 37.7630031986),
        (3857, 0.0, 0.0, 0.0, 0.0),
        (3857, 20037508.34, 15000000.0, 179.9999999749, 79.1237548351),
    ];

    #[test]
    fn converts_map_coordinates_as_proj_does() {
        for (epsg, x, y, lon, lat) in REFERENCE {
            let (got_lon, got_lat) = lon_lat(epsg, x, y).unwrap();
            // 1e-8 degrees is about a millimetre.
            assert!((got_lon - lon).abs() < 1e-8, "EPSG:{epsg} ({x}, {y}): lon {got_lon} vs {lon}");
            assert!((got_lat - lat).abs() < 1e-8, "EPSG:{epsg} ({x}, {y}): lat {got_lat} vs {lat}");
            let (got_x, got_y) = from_lon_lat(epsg, lon, lat).unwrap();
            assert!((got_x - x).abs() < 2e-3, "EPSG:{epsg} ({lon}, {lat}): x {got_x} vs {x}");
            assert!((got_y - y).abs() < 2e-3, "EPSG:{epsg} ({lon}, {lat}): y {got_y} vs {y}");
        }
        assert_eq!(lon_lat(4326, -122.4, 37.6), Some((-122.4, 37.6)));
        assert_eq!(lon_lat(27700, 530000.0, 180000.0), None); // British National Grid
        assert_eq!(from_lon_lat(27700, 0.0, 51.5), None);
    }

    #[test]
    fn reads_geo_keys_stored_in_the_directory() {
        let directory = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 2, 3072, 0, 1, 32610];
        assert_eq!(geo_key(&directory, PROJECTED_TYPE_KEY), Some(32610));
        assert_eq!(geo_key(&directory, RASTER_TYPE_KEY), Some(PIXEL_IS_POINT));
        assert_eq!(geo_key(&directory, GEOGRAPHIC_TYPE_KEY), None);
        // A key whose value is stored in another tag is not read as a number.
        assert_eq!(geo_key(&[1, 1, 0, 1, 3072, 34737, 1, 0], PROJECTED_TYPE_KEY), None);
        assert_eq!(geo_key(&[], PROJECTED_TYPE_KEY), None);
    }

    #[test]
    fn maps_pixels_through_the_affine_transform() {
        let reference =
            GeoReference::new([500_000.0, 3.0, 0.0, 4_200_000.0, 0.0, -3.0], Some(32610));
        assert_eq!(reference.to_map(0.0, 0.0), (500_000.0, 4_200_000.0));
        assert_eq!(reference.to_map(10.0, 20.0), (500_030.0, 4_199_940.0));
        let (lon, lat) = reference.to_lon_lat(0.0, 0.0).unwrap();
        assert!((lon + 123.0).abs() < 1e-9 && (37.0..38.0).contains(&lat));
        assert_eq!(GeoReference::new([0.0; 6], None).to_lon_lat(0.0, 0.0), None);
    }

    #[test]
    fn finds_a_pixel_in_another_image() {
        let utm = |x, zone| GeoReference::new([x, 10.0, 0.0, 6.2e6, 0.0, -10.0], Some(zone));
        // 50 pixels further east in the same zone.
        let here = utm(700_000.0, 32632);
        assert_eq!(here.pixel_in(&utm(700_500.0, 32632), 60.5, 7.25), Some((10.5, 7.25)));
        // The next zone's image, and back.
        let there = utm(300_000.0, 32633);
        let (col, row) = here.pixel_in(&there, 60.5, 7.25).unwrap();
        let (back_col, back_row) = there.pixel_in(&here, col, row).unwrap();
        assert!((back_col - 60.5).abs() < 1e-3 && (back_row - 7.25).abs() < 1e-3);
        let (a, b) = (here.to_lon_lat(60.5, 7.25).unwrap(), there.to_lon_lat(col, row).unwrap());
        assert!((a.0 - b.0).abs() < 1e-7 && (a.1 - b.1).abs() < 1e-7);
        assert_eq!(here.pixel_in(&GeoReference::new([0.0; 6], None), 0.0, 0.0), None);
    }

    #[test]
    fn measures_pixels_on_the_ground() {
        let size =
            |transform, epsg| GeoReference::new(transform, Some(epsg)).pixel_size_m(0.0, 0.0);
        let close = |got: Option<f64>, want: f64| {
            let got = got.unwrap();
            assert!((got / want - 1.0).abs() < 0.005, "{got} m, expected {want} m");
        };
        // UTM shrinks distances by 0.9996 on the central meridian.
        close(size([500_000.0, 3.0, 0.0, 4_166_000.0, 0.0, -3.0], 32610), 3.0 / 0.9996);
        close(size([500_000.0, 0.5, 0.0, 4_166_000.0, 0.0, -0.5], 32610), 0.5 / 0.9996);
        // Web Mercator stretches distances by 1 / cos(latitude): 3.8 m at 37.6 degrees.
        close(
            size([-13_627_000.0, 3.8, 0.0, 4_524_000.0, 0.0, -3.8], 3857),
            3.8 * 37.6f64.to_radians().cos(),
        );
        // Degrees: 3.4e-5 of longitude and 2.7e-5 of latitude, about 3 m each at 37.6 degrees.
        close(size([-122.4, 3.4e-5, 0.0, 37.6, 0.0, -2.7e-5], 4326), 3.0);
        assert_eq!(
            GeoReference::new([0.0, 3.0, 0.0, 0.0, 0.0, -3.0], Some(27700)).pixel_size_m(0.0, 0.0),
            None
        );
    }
}

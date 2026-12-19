// Where an image's pixels are on the Earth, from GeoTIFF tags: the same rules as the Rust
// crate's geo module (crates/groundtruth/src/geo.rs), and the same projections. Map
// coordinates convert to longitude and latitude for WGS 84 (EPSG:4326), its UTM zones
// (EPSG:32601 to 32660 north, 32701 to 32760 south) and Web Mercator (EPSG:3857).

const WGS84_A = 6378137;
const WGS84_F = 1 / 298.257223563;
const PIXEL_IS_POINT = 2;
const USER_DEFINED = 32767; // GeoTIFF's code for a coordinate system not named by EPSG

/**
 * The georeference given by GeoTIFF tag values, or null when there are none.
 * `transformation`, `tiepoint` and `pixelScale` are the ModelTransformation, ModelTiepoint and
 * ModelPixelScale tags (arrays of numbers, or undefined); `geoKeys` maps GeoKey names to values.
 * Returns { transform, epsg }: x = t[0] + t[1] col + t[2] row, y = t[3] + t[4] col + t[5] row,
 * where (col, row) counts pixels from the top-left corner of the top-left pixel.
 */
export function georeference({ transformation, tiepoint, pixelScale, geoKeys = {} }) {
  let transform;
  if (transformation) {
    if (transformation.length !== 16) {
      throw new Error(`the transformation has ${transformation.length} values, not 16`);
    }
    const m = transformation;
    transform = [m[3], m[0], m[1], m[7], m[4], m[5]];
  } else if (tiepoint?.length === 6 && pixelScale?.length >= 2) {
    // Pixel (I, J) is at map (X, Y); rows go down while map y goes up.
    const [i, j, , x, y] = tiepoint;
    transform = [x - i * pixelScale[0], pixelScale[0], 0, y + j * pixelScale[1], 0, -pixelScale[1]];
  } else if (tiepoint?.length > 6) {
    throw new Error(
      "the position is given by control points, which are not supported; " +
        "warp the image to a map projection first",
    );
  } else if (!tiepoint && !pixelScale && Object.keys(geoKeys).length === 0) {
    return null;
  } else {
    throw new Error("incomplete georeference tags");
  }

  const code = geoKeys.ProjectedCSTypeGeoKey ?? geoKeys.GeographicTypeGeoKey;
  const reference = { transform, epsg: code && code !== USER_DEFINED ? code : null };
  if (geoKeys.GTRasterTypeGeoKey === PIXEL_IS_POINT) {
    // The tags place pixel centres; shift by half a pixel to place pixel corners.
    const [x, y] = toMap(reference, -0.5, -0.5);
    transform[0] = x;
    transform[3] = y;
  }
  return reference;
}

/** Map coordinates of a position in pixels from the top-left corner of the image. */
export function toMap({ transform: t }, col, row) {
  return [t[0] + t[1] * col + t[2] * row, t[3] + t[4] * col + t[5] * row];
}

/** [longitude, latitude] in degrees of a position in pixels, or null for other projections. */
export function toLonLat(reference, col, row) {
  return reference.epsg ? lonLat(reference.epsg, ...toMap(reference, col, row)) : null;
}

/** The ground size in metres of a pixel at (col, row): the mean of its width and height. */
export function pixelSizeM(reference, col, row) {
  const here = toLonLat(reference, col, row);
  if (!here) return null;
  const right = toLonLat(reference, col + 1, row);
  const below = toLonLat(reference, col, row + 1);
  return (groundDistanceM(here, right) + groundDistanceM(here, below)) / 2;
}

/** Great-circle distance on a sphere of the Earth's mean radius; within half a percent. */
function groundDistanceM([lon1, lat1], [lon2, lat2]) {
  const rad = Math.PI / 180;
  const h =
    Math.sin(((lat2 - lat1) * rad) / 2) ** 2 +
    Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(((lon2 - lon1) * rad) / 2) ** 2;
  return 2 * 6371008.8 * Math.asin(Math.sqrt(h));
}

/** [longitude, latitude] in degrees of map coordinates (x, y), or null for other projections. */
export function lonLat(epsg, x, y) {
  const deg = 180 / Math.PI;
  if (epsg === 4326) return [x, y];
  if (epsg === 3857) return [(x / WGS84_A) * deg, Math.atan(Math.sinh(y / WGS84_A)) * deg];
  if (epsg >= 32601 && epsg <= 32660) return utmToLonLat(epsg - 32600, true, x, y);
  if (epsg >= 32701 && epsg <= 32760) return utmToLonLat(epsg - 32700, false, x, y);
  return null;
}

// Inverse transverse Mercator on the WGS 84 ellipsoid, in Krüger's series to the third order
// in n, which is accurate to about a millimetre within a zone.
function utmToLonLat(zone, north, easting, northing) {
  const k0 = 0.9996;
  const n = WGS84_F / (2 - WGS84_F);
  const [n2, n3] = [n * n, n * n * n];
  const a = (WGS84_A / (1 + n)) * (1 + n2 / 4 + (n2 * n2) / 64);
  const beta = [n / 2 - (2 * n2) / 3 + (37 * n3) / 96, n2 / 48 + n3 / 15, (17 * n3) / 480];
  const delta = [2 * n - (2 * n2) / 3 - 2 * n3, (7 * n2) / 3 - (8 * n3) / 5, (56 * n3) / 15];

  const xi = (northing - (north ? 0 : 10000000)) / (k0 * a);
  const eta = (easting - 500000) / (k0 * a);
  let [xi1, eta1] = [xi, eta];
  beta.forEach((b, i) => {
    const k = 2 * (i + 1);
    xi1 -= b * Math.sin(k * xi) * Math.cosh(k * eta);
    eta1 -= b * Math.cos(k * xi) * Math.sinh(k * eta);
  });
  const chi = Math.asin(Math.sin(xi1) / Math.cosh(eta1));
  let lat = chi;
  delta.forEach((d, i) => (lat += d * Math.sin(2 * (i + 1) * chi)));
  const deg = 180 / Math.PI;
  const lon = zone * 6 - 183 + Math.atan2(Math.sinh(eta1), Math.cos(xi1)) * deg;
  return [lon, lat * deg];
}

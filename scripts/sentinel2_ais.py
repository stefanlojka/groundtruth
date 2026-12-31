"""See how well ships that report their position by AIS show in Sentinel-2 images.

Sentinel-2 photographs land and coastal seas at 10 m every few days, for free. As with
radar (scripts/sentinel1_ais.py), ships' own reports can say where the ships are, with no
hand labels, once each is moved to where it was when the satellite passed. This is a first
look, before training a detector: do the reports line up with the image, and how long must
a ship be to stand out from the sea?

    uv run --group sentinel1 python scripts/sentinel2_ais.py scene 2026-07-15 \\
        --bbox 10.9 56.6 11.9 57.2 --name kattegat_n
    uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais \\
        data/ais/aisdk-2026-07-15.zip data/sentinel2/2026-07-15_kattegat_n
    uv run --group sentinel1 python scripts/sentinel2_ais.py look data/sentinel2/*
    uv run --group sentinel1 python scripts/sentinel2_ais.py baseline data/sentinel2/*

`scene` reads a window of the day's tiles (sentinel-2-l2a) from Microsoft's Planetary
Computer, without an account, into one image: B02, B03, B04 and B08, blue, green, red and
near infrared. `look` measures, at every reporting ship on the open sea, how far the
brightest near-infrared pixel nearby stands out, and does the same at places 1 km away for
comparison: water is dark in the near infrared, and most ships are not. `baseline` marks
every such bright spot on the clear open sea, the simple detector a trained one must beat.

The catalog's time is that of the whole recording, which can be minutes from when the
satellite passed a place; the time used here is the tile's own, from its metadata.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentinel1_ais import (  # noqa: E402
    COAST_M,
    HTTP_OPTIONS,
    STAC,
    TOKENS,
    _get_json,
    _signed,
    _time,
    close_pairs,
    open_sea,
    ships_at_pass,
    water_mask,
)

BANDS = ("B02", "B03", "B04", "B08")
PIXEL_M = 10.0
TILE_M = 109_800.0
GROUND_SPEED = 6_700.0  # m/s, of the point beneath the satellite
ANGLE_GRID_M = 5000.0  # a tile's metadata gives the sun's and the view's angles this far apart
NIR_BAND_ID = 7  # B08 in the metadata's count of bands, from 0
CLOUD_CLASSES = (0, 1, 3, 8, 9, 10)  # scene classification: no data, defective, shadow, cloud
SEARCH_M = 100.0  # a ship is looked for this close to where its reports put it
AWAY_M = 1000.0  # the empty places to compare with are this far from a ship
BLOCK = 10  # pixels; the baseline's sea level is measured on blocks this wide
SIGMAS = (10, 15, 20, 30, 50, 100)
LENGTHS = (0, 15, 30, 50, 100, 1000)


def tile_metadata(item: dict, token: str) -> str:
    """A tile's own metadata, as text."""
    url = f"{item['assets']['granule-metadata']['href']}?{token}"
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read().decode()


def tile_time(item: dict, token: str):
    """When the satellite passed the tile, and the tile's top-left corner, from its metadata."""
    text = tile_metadata(item, token)
    when = re.search(r"<SENSING_TIME[^>]*>([^<]+)<", text).group(1)
    x, y = re.search(r"<ULX>(\d+)</ULX>\s*<ULY>(\d+)</ULY>", text).groups()
    return _time(when), float(x), float(y)


def northing(tile_name: str, y: float) -> float:
    """A tile's northing on its zone's northern grid, which windows are on: tiles south of the
    equator, with a latitude band before N in their name, count from 10,000 km further south."""
    return y if tile_name[3] >= "N" else y - 10_000_000.0


def covered(items: list[dict], bbox: list[float], steps: int = 30) -> float:
    """The share of ``bbox`` (degrees) inside the outlines of ``items``, from a grid of
    points: catalog cloud cover and coverage are a whole tile's, not the window's."""
    lon, lat = np.meshgrid(*(np.linspace(bbox[i], bbox[i + 2], steps) for i in (0, 1)))
    hit = np.zeros(lon.shape, bool)
    for item in items:
        shape = item["geometry"]
        polygons = [shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]
        for polygon in polygons:
            x, y = np.asarray(polygon[0], np.float64).T
            inside = np.zeros(lon.shape, bool)
            # A point is inside if a ray from it eastward crosses the outline an odd number
            # of times.
            for x0, y0, x1, y1 in zip(x[:-1], y[:-1], x[1:], y[1:], strict=True):
                if y0 != y1:
                    crosses = ((y0 > lat) != (y1 > lat)) & (
                        lon < x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
                    )
                    inside ^= crosses
            hit |= inside  # tiles overlap
    return float(hit.mean())


def pick_pass(items: list[dict], bbox: list[float]) -> tuple[dict, float]:
    """The tiles ``{name: item}`` of the day's pass that covers most of ``bbox``, the newest
    processing of each, and how much of it they cover. A day can have two passes, on
    neighboring orbits, that each show only part of a window, at times minutes apart: mixing
    them would put ships in the wrong place."""
    passes: dict[str, dict] = {}
    for item in sorted(items, key=lambda f: f["id"]):
        _, _, _, orbit, tile, _ = item["id"].split("_")
        passes.setdefault(orbit, {})[tile] = item
    if not passes:
        return {}, 0.0
    shares = {orbit: covered(list(tiles.values()), bbox) for orbit, tiles in passes.items()}
    best = max(passes, key=lambda orbit: (shares[orbit], orbit))
    return passes[best], shares[best]


def window_grid(bbox: list[float]):
    """The 10 m grid of ``bbox`` (degrees) in its UTM zone: the zone, its CRS, the grid's
    transform and its shape."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    zone = int(((bbox[0] + bbox[2]) / 2 + 180) // 6) + 1
    crs = f"EPSG:{32600 + zone}"
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox)
    west, north = np.floor(west / PIXEL_M) * PIXEL_M, np.ceil(north / PIXEL_M) * PIXEL_M
    shape = int(np.ceil((north - south) / PIXEL_M)), int(np.ceil((east - west) / PIXEL_M))
    return zone, crs, from_origin(west, north, PIXEL_M, PIXEL_M), shape


def read_layers(tiles: dict, bands: tuple[str, ...], zone: int, crs: str, transform, shape):
    """Each of ``bands`` of a pass's ``tiles`` on a grid: uint16, or uint8 for the scene
    classification (SCL), 0 where the pass shows nothing. Run it inside
    ``rasterio.Env(**HTTP_OPTIONS)``."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    # Tiles overlap and repeat the same pixels: those already on the grid go on top.
    # A tile's name starts with its UTM zone, as in T32VPJ.
    order = sorted(tiles, key=lambda name: int(name[1:3]) == zone)
    layers = [np.zeros(shape, np.uint8 if band == "SCL" else np.uint16) for band in bands]
    for tile_name in order:
        tile, same = tiles[tile_name], int(tile_name[1:3]) == zone
        for band, layer in zip(bands, layers, strict=True):
            part = np.zeros(shape, layer.dtype)
            smooth = Resampling.nearest if same or band == "SCL" else Resampling.bilinear
            href = _signed(tile["assets"][band]["href"], "sentinel-2-l2a")
            with rasterio.open(href) as src:
                reproject(
                    rasterio.band(src, 1),
                    part,
                    dst_transform=transform,
                    dst_crs=crs,
                    src_nodata=0,
                    dst_nodata=0,
                    resampling=smooth,
                )
            layer[part > 0] = part[part > 0]
    return layers


def pass_times(tiles: dict, zone: int, transform, shape: tuple[int, int]):
    """When a pass saw a grid's northern and its southern edge. The satellite flies south:
    counted from the tile nearest the grid's middle."""
    west, north = transform.c, transform.f
    token = _get_json(f"{TOKENS}/sentinel-2-l2a")["token"]
    middle = west + shape[1] * PIXEL_M / 2, north - shape[0] * PIXEL_M / 2
    times = []
    for tile_name, tile in tiles.items():
        if int(tile_name[1:3]) == zone:
            when, x, y = tile_time(tile, token)
            times.append((when, x, northing(tile_name, y)))
    when, _, y = min(
        times, key=lambda t: np.hypot(t[1] + TILE_M / 2 - middle[0], t[2] - TILE_M / 2 - middle[1])
    )
    first = when + timedelta(seconds=(y - TILE_M / 2 - north) / GROUND_SPEED)
    return first, first + timedelta(seconds=shape[0] * PIXEL_M / GROUND_SPEED)


def _angle_grid(block: str, name: str) -> np.ndarray:
    """One grid of angles from a tile's metadata, in degrees: a value each ``ANGLE_GRID_M``."""
    rows = re.findall(
        r"<VALUES>([^<]+)</VALUES>", re.search(rf"<{name}>(.*?)</{name}>", block, re.S)[1]
    )
    return np.array([[float(value) for value in row.split()] for row in rows])


def angles_at(text: str, x: float, y: float) -> tuple[float, float, float, float] | None:
    """Where the sun stood and from where the satellite looked at a place of a tile, from
    the tile's metadata ``text``: the sun's zenith angle and azimuth, then the view's, in
    degrees, at the grid point nearest ``x``, ``y`` (in the tile's own coordinates). The view
    is the near-infrared band's, the mean direction of the detectors that see the place.
    None outside the tile or where no detector looks."""
    left, top = map(float, re.search(r"<ULX>(\d+)</ULX>\s*<ULY>(\d+)</ULY>", text).groups())
    column, row = round((x - left) / ANGLE_GRID_M), round((top - y) / ANGLE_GRID_M)
    sun = re.search(r"<Sun_Angles_Grid>(.*?)</Sun_Angles_Grid>", text, re.S)[1]
    zenith, azimuth = _angle_grid(sun, "Zenith"), _angle_grid(sun, "Azimuth")
    if not (0 <= row < zenith.shape[0] and 0 <= column < zenith.shape[1]):
        return None
    views = re.findall(
        rf'<Viewing_Incidence_Angles_Grids bandId="{NIR_BAND_ID}"[^>]*>(.*?)'
        r"</Viewing_Incidence_Angles_Grids>",
        text,
        re.S,
    )
    seen = [
        (_angle_grid(v, "Zenith")[row, column], _angle_grid(v, "Azimuth")[row, column])
        for v in views
    ]
    seen = np.radians([(z, a) for z, a in seen if np.isfinite(z) and np.isfinite(a)])
    if not len(seen):
        return None
    # Neighboring detectors look ahead and behind, so near the track their azimuths lie far
    # apart, and on either side of north: the directions are averaged, not the angles.
    up = np.cos(seen[:, 0]).mean()
    north = (np.sin(seen[:, 0]) * np.cos(seen[:, 1])).mean()
    east = (np.sin(seen[:, 0]) * np.sin(seen[:, 1])).mean()
    return (
        float(zenith[row, column]),
        float(azimuth[row, column]),
        float(np.degrees(np.arctan2(np.hypot(north, east), up))),
        float(np.degrees(np.arctan2(east, north)) % 360),
    )


def glint_angle(
    sun_zenith: float, sun_azimuth: float, view_zenith: float, view_azimuth: float
) -> float:
    """The angle, in degrees, between the satellite's view of a place and the sun's mirror
    image on a flat sea there. Near 0 the satellite looks into the reflected sun: sun glint."""
    sun, view = np.radians(sun_zenith), np.radians(view_zenith)
    apart = np.radians(sun_azimuth - view_azimuth)
    cosine = np.cos(sun) * np.cos(view) - np.sin(sun) * np.sin(view) * np.cos(apart)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def pass_glint(tiles: dict, zone: int, transform, shape: tuple[int, int]) -> float | None:
    """The glint angle of a pass at a grid's middle, from the metadata of the first of its
    tiles in the grid's zone that holds it. No image is read."""
    token = _get_json(f"{TOKENS}/sentinel-2-l2a")["token"]
    column, row = shape[1] / 2, shape[0] / 2
    x = transform.a * column + transform.b * row + transform.c
    y = transform.d * column + transform.e * row + transform.f
    for tile_name in sorted(tiles):
        if int(tile_name[1:3]) == zone:
            found = angles_at(tile_metadata(tiles[tile_name], token), x, y)
            if found:
                return glint_angle(*found)
    return None


def clear_mask(classes: np.ndarray) -> np.ndarray:
    """1 where the scene classification shows neither cloud, shadow nor a defect."""
    return (~np.isin(classes, CLOUD_CLASSES)).astype(np.uint8)


def write_scene(out: Path, image: np.ndarray, clear: np.ndarray, water: np.ndarray, crs, transform):
    """Write a scene folder's image.tif, clear.tif and water.tif."""
    import rasterio

    out.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": image.shape[2], "height": image.shape[1], "crs": crs}
    profile |= {"transform": transform, "compress": "deflate", "tiled": True}
    with rasterio.open(out / "image.tif", "w", count=4, dtype="uint16", nodata=0, **profile) as f:
        f.write(image)
        f.descriptions = BANDS
    for file, mask in (("clear.tif", clear), ("water.tif", water)):
        with rasterio.open(out / file, "w", count=1, dtype="uint8", **profile) as f:
            f.write(mask, 1)


def fetch_scene(day: str, bbox: list[float], out_root: Path, name: str = "") -> Path:
    """Write the day's image of ``bbox`` (degrees), a cloud mask and a water mask into
    ``out_root``/<day>, or <day>_<name> for a named window; returns that folder."""
    import rasterio

    query = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 100}
    query["datetime"] = f"{day}T00:00:00Z/{day}T23:59:59Z"
    tiles, share = pick_pass(_get_json(f"{STAC}/search", query)["features"], bbox)
    if not tiles:
        sys.exit(f"no Sentinel-2 image of {bbox} on {day}")

    zone, crs, transform, shape = window_grid(bbox)
    out = out_root / (f"{day}_{name}" if name else day)
    with rasterio.Env(**HTTP_OPTIONS):
        *bands, classes = read_layers(tiles, (*BANDS, "SCL"), zone, crs, transform, shape)
        water = water_mask(bbox, shape, transform, crs)[0]
    image = np.stack(bands)
    first, last = pass_times(tiles, zone, transform, shape)
    clear = clear_mask(classes)
    write_scene(out, image, clear, water, crs, transform)
    info = {
        "items": sorted(t["id"] for t in tiles.values()),
        "covered": round(share, 3),
        "window": name,
        "start": first.isoformat(),
        "end": last.isoformat(),
        "orbit_state": "descending",
        "bbox": bbox,
        "item_bbox": bbox,
    }
    (out / "scene.json").write_text(json.dumps(info, indent=1))
    sea = water > 0
    size = (
        f"{shape[1]} x {shape[0]} px, {sea.mean():.0%} water, {clear[sea].mean():.0%} of it clear"
    )
    print(f"{out.name}: {size}, seen {first:%H:%M:%S} to {last:%H:%M:%S}")
    return out


def standout(nir: np.ndarray, sea: np.ndarray, row: float, col: float, reach_m: float = SEARCH_M):
    """How far the brightest near-infrared pixel within ``reach_m`` of a place stands out from
    the sea around it, in standard deviations of that sea, and where it is: ``(sigmas, row,
    col)``. None where the place, or most of what is around it, isn't clear open sea."""
    reach = reach_m / PIXEL_M
    half = int(3 * reach)
    r, c = int(row), int(col)
    if not (half <= r < nir.shape[0] - half and half <= c < nir.shape[1] - half):
        return None
    cut = slice(r - half, r + half + 1), slice(c - half, c + half + 1)
    patch, known = nir[cut].astype(np.float64), sea[cut]
    rows, cols = np.mgrid[-half : half + 1, -half : half + 1]
    away = np.hypot(rows + r + 0.5 - row, cols + c + 0.5 - col)
    around, near = known & (away > reach + 5), known & (away <= reach)
    if not sea[r, c] or around.sum() < 1000 or near.sum() < 0.9 * (away <= reach).sum():
        return None
    level = np.median(patch[around])
    # The spread of the sea from its middle half, so that other ships don't widen it.
    spread = max(np.subtract(*np.percentile(patch[around], [75, 25])) / 1.349, 1.0)
    k = np.unravel_index(np.argmax(np.where(near, patch, -np.inf)), patch.shape)
    return (patch[k] - level) / spread, r + rows[k] + 0.5, c + cols[k] + 0.5


def read_scene(folder: Path) -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray]:
    """A scene's near infrared, its clear open sea, the ships reporting around it, and their
    places ``(N, 2)``, row and column."""
    import rasterio
    from rasterio.warp import transform as warp

    with rasterio.open(folder / "image.tif") as src:
        nir, inverse, crs = src.read(4), ~src.transform, src.crs
    with rasterio.open(folder / "water.tif") as water, rasterio.open(folder / "clear.tif") as clear:
        sea = open_sea(water.read(1), COAST_M) & (clear.read(1) > 0) & (nir > 0)
    ships = ships_at_pass(folder)
    xs, ys = warp("EPSG:4326", crs, [s["lon"] for s in ships], [s["lat"] for s in ships])
    places = np.array([inverse @ xy for xy in zip(xs, ys, strict=True)]).reshape(-1, 2)[:, ::-1]
    return nir, sea, ships, places


def _percentiles(values: np.ndarray, shares: tuple[float, ...]) -> list[np.ndarray]:
    """``np.nanpercentile`` over the last axis, without its slow path for missing values."""
    values = np.sort(values, axis=-1)  # NaN last
    last = np.isfinite(values).sum(-1) - 1
    out = []
    for share in shares:
        at = np.maximum(last, 0) * share
        low = np.floor(at).astype(int)
        high = np.minimum(low + 1, np.maximum(last, 0))
        a, b = (np.take_along_axis(values, k[..., None], -1)[..., 0] for k in (low, high))
        out.append(np.where(last >= 0, a + (b - a) * (at - low), np.nan))
    return out


def sea_level(band: np.ndarray, sea: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The median and spread of a band's sea around each block of ``BLOCK`` pixels, NaN
    where there is none within two blocks."""
    height, width = (n // BLOCK for n in band.shape)
    known = np.where(sea, band, np.nan).astype(np.float32)[: height * BLOCK, : width * BLOCK]
    blocks = known.reshape(height, BLOCK, width, BLOCK).swapaxes(1, 2).reshape(height, width, -1)
    low, middle, high = _percentiles(blocks, (0.25, 0.5, 0.75))
    # Over 5 x 5 blocks, so that a ship filling a block doesn't hide itself.
    around = lambda a: np.lib.stride_tricks.sliding_window_view(  # noqa: E731
        np.pad(a, 2, mode="symmetric"), (5, 5)
    ).reshape(height, width, 25)
    return tuple(_percentiles(around(a), (0.5,))[0] for a in (middle, (high - low) / 1.349))


def whole(blocks: np.ndarray, shape: tuple[int, int], fill: float) -> np.ndarray:
    """A value per block as one per pixel of an image of ``shape``."""
    out = np.full(shape, fill, np.float32)
    wide = np.repeat(np.repeat(blocks, BLOCK, 0), BLOCK, 1)
    out[: wide.shape[0], : wide.shape[1]] = wide
    return out


def above_sea(nir: np.ndarray, sea: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far each pixel of the sea stands above the sea around it, in the band's units, and
    the standard deviation of that sea, at least 1; NaN elsewhere."""
    level, spread = sea_level(nir, sea)
    above = np.where(sea, nir, np.nan).astype(np.float32) - whole(level, nir.shape, np.nan)
    return above, np.maximum(whole(spread, nir.shape, np.nan), 1)


def brightness(nir: np.ndarray, sea: np.ndarray) -> np.ndarray:
    """How far each pixel of the sea stands above the sea around it, in standard deviations of
    that sea; -inf elsewhere."""
    above, spread = above_sea(nir, sea)
    sigmas = above / spread
    sigmas[~np.isfinite(sigmas)] = -np.inf
    return sigmas


def bright_spots(nir: np.ndarray, sea: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Places ``(N, 2)`` of the pixels that are the brightest within 50 m and at least
    ``floor`` standard deviations above the sea around them, and by how many they are."""
    from scipy import ndimage

    sigmas = brightness(nir, sea)
    peaks = (sigmas == ndimage.maximum_filter(sigmas, 11)) & (sigmas >= floor)
    return np.argwhere(peaks) + 0.5, sigmas[peaks]


def baseline(folder: Path) -> dict:
    """Reporting ships on the clear open sea found by brightness alone, within ``SEARCH_M``,
    and bright spots without one, at each of ``SIGMAS``."""
    nir, sea, _, places = read_scene(folder)
    rows, cols = np.floor(places).astype(int).T
    inside = (rows >= 0) & (rows < sea.shape[0]) & (cols >= 0) & (cols < sea.shape[1])
    inside[inside] = sea[rows[inside], cols[inside]]
    spots, sigmas = bright_spots(nir, sea, min(SIGMAS))
    found = [len(close_pairs(spots[sigmas >= s], places[inside], SEARCH_M)) for s in SIGMAS]
    unmatched = [int((sigmas >= s).sum()) - n for s, n in zip(SIGMAS, found, strict=True)]
    km2 = float(sea.sum()) * PIXEL_M**2 / 1e6
    return {"ships": int(inside.sum()), "found": found, "unmatched": unmatched, "km2": km2}


def look(folder: Path) -> dict:
    """The reporting ships of a scene on clear open sea, each with how far it stands out, and
    the same measure at empty places ``AWAY_M`` from them."""
    nir, sea, ships, places = read_scene(folder)
    seen, empty = [], []
    for ship, (row, col) in zip(ships, places, strict=True):
        found = standout(nir, sea, row, col)
        if found is None:
            continue
        wide = standout(nir, sea, row, col, 250.0)
        ship |= {"sigmas": float(found[0]), "row": float(row), "col": float(col)}
        if wide is not None:
            ship |= {
                "wide_sigmas": float(wide[0]),
                "south_m": float(wide[1] - row) * PIXEL_M,
                "east_m": float(wide[2] - col) * PIXEL_M,
            }
        seen.append(ship)
        for turn in range(4):
            angle = np.pi / 2 * turn
            place = np.array([row, col]) + AWAY_M / PIXEL_M * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            if np.hypot(*(places - place).T).min() * PIXEL_M < AWAY_M / 2:
                continue  # near another reporting ship
            other = standout(nir, sea, *place)
            if other is not None:
                empty.append(float(other[0]))
    return {"scene": folder.name, "ships": seen, "empty": empty}


def report(results: list[dict], share: float = 0.05) -> None:
    """Print, for each scene and overall, how many ships stand out more than all but ``share``
    of the scene's empty places do, by length, and how the time fits."""
    total = {}
    ahead, speeds = [], []
    for result in results:
        if not result["empty"]:
            print(f"{result['scene']}: no clear open sea near reporting ships")
            continue
        level = float(np.quantile(result["empty"], 1 - share))
        out = 0
        for ship in result["ships"]:
            length = ship["length"]
            group = "unknown"
            for low, high in pairwise(LENGTHS):
                if low < length <= high:
                    group = f"{low} to {high} m" if high < 1000 else f"over {low} m"
            count = total.setdefault(group, [0, 0])
            count[0] += ship["sigmas"] > level
            count[1] += 1
            out += ship["sigmas"] > level
            # A clearly visible ship under way: how far ahead of its predicted place it is.
            if ship["sog"] >= 5 and ship.get("wide_sigmas", 0) > 3 * level and length > 30:
                course = np.radians(ship["cog"])
                ahead.append(ship["east_m"] * np.sin(course) - ship["south_m"] * np.cos(course))
                speeds.append(ship["sog"] * 1852 / 3600)
        print(
            f"{result['scene']}: {out} of {len(result['ships'])} ships stand out, over "
            f"{level:.0f} sigmas, which {share:.0%} of {len(result['empty'])} empty places do"
        )
    order = [f"{a} to {b} m" for a, b in pairwise(LENGTHS[:-1])]
    for group in [*order, f"over {LENGTHS[-2]} m", "unknown"]:
        if group not in total:
            continue
        found, n = total[group]
        print(f"  {group:12} {found:4} of {n:4} ({found / n:.0%})")
    if ahead:
        late = np.array(ahead) / np.array(speeds)
        low, middle, high = np.percentile(ahead, [25, 50, 75])
        print(
            f"{len(late)} ships under way lie {middle:+.0f} m ahead of their predicted place "
            f"(middle half {low:+.0f} to {high:+.0f}), as if seen {np.median(late):+.1f} s "
            f"later than the time used"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scene = commands.add_parser("scene", help="read a window of a day's Sentinel-2 image")
    scene.add_argument("day", help="YYYY-MM-DD")
    scene.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    scene.add_argument("--name", default="", help="name of the window, for its folder")
    scene.add_argument("--out", type=Path, default=ROOT / "data" / "sentinel2")
    run = commands.add_parser("look", help="measure how reporting ships stand out")
    run.add_argument("scenes", type=Path, nargs="+")
    simple = commands.add_parser("baseline", help="find ships by brightness alone")
    simple.add_argument("scenes", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "scene":
        fetch_scene(args.day, args.bbox, args.out, args.name)
    elif args.command == "baseline":
        results = [baseline(folder) for folder in args.scenes]
        ships, km2 = (sum(r[k] for r in results) for k in ("ships", "km2"))
        for i, sigmas in enumerate(SIGMAS):
            found, unmatched = (sum(r[k][i] for r in results) for k in ("found", "unmatched"))
            print(f"{sigmas:3} sigmas: found {found} of {ships} ({found / max(ships, 1):.0%}), "
                  f"{unmatched} unmatched, {1000 * unmatched / km2:.0f} per 1,000 km2")  # fmt: skip
    else:
        results = [look(folder) for folder in args.scenes]
        for folder, result in zip(args.scenes, results, strict=True):
            (folder / "look.json").write_text(json.dumps(result, indent=1))
        report(results)


if __name__ == "__main__":
    main()

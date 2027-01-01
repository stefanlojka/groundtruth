"""Whole-airport scenes from Satellogic's EarthView images, for the plane detector.

EarthView (https://registry.opendata.aws/satellogic-earthview/, CC BY 4.0) holds 1 m images
from July to December 2022, cut into tiles of 384 m. This script finds the captures that
cover the 5 x 5 km around an airport of the roadmap, downloads their tiles, and joins them
into one scene at 3 m: a PNG with a JSON file beside it in data/earthview/3m/<split>, the
format scripts/evaluate_scenes.py and scripts/label_scenes.py read, and a 1 m picture
beside them to label from.

    uv run --group rareplanes python scripts/earthview.py captures DEN
    uv run --group rareplanes python scripts/earthview.py fetch DEN 2022-10-30
    uv run --group rareplanes python scripts/earthview.py prepare DEN 2022-10-30
    uv run --group rareplanes python scripts/earthview.py label ATL 2022-11-21

The scene is made from the unadjusted (top-of-atmosphere) tiles with one brightness scale
for the whole scene: the ready-made pictures brighten each tile on its own, which leaves a
checkerboard. The scale is set from the scene's own darkest and brightest pixels, to the
values those have in a typical RarePlanes scene, which the detector learned from. The
split is fixed per airport (docs/roadmap.md), so no airport is in both. Scenes start
without labels. `label` lets the plane detector mark the planes of a training scene, to be
corrected by hand in scripts/label_scenes.py; test scenes are labeled entirely by hand, so
`label` refuses them.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from planet_import import CLIP_PX, PIXEL_M, utm_epsg  # noqa: E402
from rareplanes import _download  # noqa: E402

BUCKET = "https://satellogic-earthview.s3.us-west-2.amazonaws.com"
TILE_M = 384
# Each 3 m pixel is the mean of this many 1 m pixels a side, which imitates a coarser sensor.
SHRINK = round(PIXEL_M)
# The clip's side in meters, and in pixels at 1 m: the 5 km of the other scenes' clips.
SIDE_M = CLIP_PX * SHRINK
# The brightness scale is a straight line through two points: the values that 0.5% and
# 99.5% of the scene's covered pixels lie below, over the three bands together, become DARK
# and BRIGHT of 255. Those are the medians of the same two values over the 187 RarePlanes
# training scenes at 3 m, whose middle value then falls close to theirs too.
SHARES = (0.005, 0.995)
DARK, BRIGHT = 6.0, 181.0
# `label` also shows detections scoring under the detector's threshold, down to this share
# of it, as doubtful spots for the hand review to decide: most planes the detector misses at
# its threshold have a detection there.
DOUBT = 0.3


@dataclass(frozen=True)
class Airport:
    code: str  # IATA
    name: str
    lon: float  # middle of the airfield; check it against the imagery
    lat: float
    split: str


AIRPORTS = {
    a.code: a
    for a in [
        Airport("CDG", "Paris Charles de Gaulle", 2.5479, 49.0097, "train"),
        Airport("LIS", "Lisbon", -9.1354, 38.7756, "test"),
        Airport("ATL", "Atlanta", -84.4277, 33.6407, "train"),
        Airport("ORD", "Chicago O'Hare", -87.9048, 41.9786, "train"),
        Airport("LAX", "Los Angeles", -118.4085, 33.9416, "train"),
        Airport("DFW", "Dallas/Fort Worth", -97.0403, 32.8998, "train"),
        Airport("DEN", "Denver", -104.6737, 39.8561, "test"),
        Airport("PHX", "Phoenix", -112.0116, 33.4342, "train"),
        Airport("IAH", "Houston", -95.3414, 29.9844, "train"),
        Airport("SFO", "San Francisco", -122.3790, 37.6213, "train"),
        Airport("SEA", "Seattle", -122.3088, 47.4502, "train"),
        Airport("LAS", "Las Vegas", -115.1537, 36.0840, "train"),
        Airport("MSP", "Minneapolis", -93.2218, 44.8820, "train"),
        Airport("SAN", "San Diego", -117.1897, 32.7336, "train"),
        Airport("YVR", "Vancouver", -123.1815, 49.1947, "test"),
        Airport("MEX", "Mexico City", -99.0721, 19.4363, "train"),
        Airport("GRU", "Sao Paulo Guarulhos", -46.4731, -23.4356, "test"),
        Airport("GIG", "Rio de Janeiro Galeao", -43.2506, -22.8100, "train"),
        Airport("BSB", "Brasilia", -47.9186, -15.8711, "train"),
        Airport("MVD", "Montevideo", -56.0308, -34.8384, "train"),
        Airport("JNB", "Johannesburg", 28.2420, -26.1337, "test"),
        Airport("CMN", "Casablanca", -7.5898, 33.3675, "train"),
        Airport("DXB", "Dubai", 55.3657, 25.2532, "test"),
        Airport("DOH", "Doha", 51.6081, 25.2731, "train"),
        Airport("JED", "Jeddah", 39.1565, 21.6796, "train"),
        Airport("HND", "Tokyo Haneda", 139.7798, 35.5494, "test"),
        Airport("DEL", "Delhi", 77.1000, 28.5562, "train"),
        Airport("PEK", "Beijing Capital", 116.5975, 40.0725, "train"),
        Airport("SYD", "Sydney", 151.1753, -33.9399, "train"),
        Airport("AKL", "Auckland", 174.7850, -37.0082, "test"),
        # A second test set, for ideas that came after the first eight had been read.
        Airport("MDW", "Chicago Midway", -87.7522, 41.7868, "test"),
        Airport("DAL", "Dallas Love Field", -96.8518, 32.8471, "test"),
        Airport("GYE", "Guayaquil", -79.8836, -2.1574, "test"),
        Airport("ASU", "Asuncion", -57.5200, -25.2400, "test"),
        Airport("LAD", "Luanda", 13.2312, -8.8584, "test"),
        Airport("KWI", "Kuwait", 47.9689, 29.2266, "test"),
        Airport("DMK", "Bangkok Don Mueang", 100.6070, 13.9126, "test"),
        # A third, to decide between two detectors that the first two sets disagreed on.
        Airport("OMA", "Omaha", -95.8941, 41.3032, "test"),
        Airport("HOU", "Houston Hobby", -95.2789, 29.6454, "test"),
        Airport("BAH", "Bahrain", 50.6336, 26.2708, "test"),
    ]
}


@dataclass(frozen=True)
class Tile:
    key: str  # in the bucket
    size: int  # bytes
    day: str  # 2022-10-30
    capture: str  # 20221030_174512_SN24: one satellite pass
    left: int  # UTM meters of the top-left corner, in the tile's own zone
    top: int

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[1]


TILE_KEY = re.compile(
    r"data/tif/zone=\w+/region=(\d+)_(\d+)/date=([\d-]+)/(\d{8}_\d{6}_SN\d+)_\w+_TOA\.tif$"
)


def clip_grid(airport: Airport) -> tuple[int, tuple[float, ...]]:
    """The UTM zone's EPSG code and the 3 m grid of the airport's 5 x 5 km clip, as an
    affine transform (a, b, c, d, e, f) from pixel column and row to map coordinates. Its
    corner is at whole meters, so the 1 m tiles fall on it without resampling."""
    from rasterio.warp import transform

    epsg = utm_epsg(airport.lon, airport.lat)
    (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [airport.lon], [airport.lat])
    left, top = float(round(x - SIDE_M / 2)), float(round(y + SIDE_M / 2))
    return epsg, (PIXEL_M, 0.0, left, 0.0, -PIXEL_M, top)


def parse_tiles(xml: str) -> tuple[list[Tile], str | None]:
    """The top-of-atmosphere tiles in one page of the bucket's listing, and the token of
    the next page."""
    root = ElementTree.fromstring(xml)
    space = root.tag.partition("}")[0] + "}" if root.tag.startswith("{") else ""
    tiles = []
    for item in root.iter(f"{space}Contents"):
        key = item.findtext(f"{space}Key")
        found = TILE_KEY.match(key)
        if found:
            left, top, day, capture = found.groups()
            size = int(item.findtext(f"{space}Size"))
            tiles.append(Tile(key, size, day, capture, int(left), int(top)))
    return tiles, root.findtext(f"{space}NextContinuationToken")


def _read(url: str, attempts: int = 4) -> str:
    """The text at ``url``; S3 sometimes resets a connection, so it gets a few tries."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read().decode()
        except OSError:  # URLError and connection resets are OSErrors
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def _list(prefix: str) -> list[Tile]:
    tiles, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        page, token = parse_tiles(_read(f"{BUCKET}/?{urllib.parse.urlencode(query)}"))
        tiles += page
        if not token:
            return tiles


def in_clip(tile: Tile, grid: tuple[float, ...]) -> bool:
    """Whether any of the tile lies in the clip."""
    left, top = grid[2], grid[5]
    return (
        tile.left < left + SIDE_M
        and tile.left + TILE_M > left
        and tile.top > top - SIDE_M
        and tile.top - TILE_M < top
    )


def find_tiles(airport: Airport) -> list[Tile]:
    """Every tile of the airport's clip, on any day. The bucket is keyed by zone and by the
    tile's corner, so each listing covers a strip 100 m wide through the whole zone."""
    epsg, grid = clip_grid(airport)
    zone = f"{epsg % 100:02d}{'S' if epsg // 100 == 327 else 'N'}"
    first, last = int(grid[2] - TILE_M) // 100, int(grid[2] + SIDE_M) // 100
    prefixes = [f"data/tif/zone={zone}/region={strip:04d}" for strip in range(first, last + 1)]
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        strips = pool.map(_list, prefixes)
        return sorted((t for strip in strips for t in strip if in_clip(t, grid)), key=str)


def coverage(tiles: list[Tile], grid: tuple[float, ...]) -> float:
    """The share of the clip that the tiles' footprints cover."""
    covered = np.zeros((SIDE_M, SIDE_M), bool)
    for tile in tiles:
        col, row = round(tile.left - grid[2]), round(grid[5] - tile.top)
        covered[max(row, 0) : max(row + TILE_M, 0), max(col, 0) : max(col + TILE_M, 0)] = True
    return float(covered.mean())


def by_day(tiles: list[Tile]) -> dict[str, list[Tile]]:
    """The tiles of each day. Where two passes of a day show the same place, the pass with
    more tiles in the clip is kept, so a scene mixes passes only to fill gaps."""
    days: dict[str, dict[str, list[Tile]]] = defaultdict(lambda: defaultdict(list))
    for tile in tiles:
        days[tile.day][tile.capture].append(tile)
    chosen = {}
    for day, captures in sorted(days.items()):
        places: dict[tuple[int, int], Tile] = {}
        for _, group in sorted(captures.items(), key=lambda item: (-len(item[1]), item[0])):
            for tile in group:
                places.setdefault((tile.left, tile.top), tile)
        chosen[day] = sorted(places.values(), key=str)
    return chosen


def brightness_scale(values: np.ndarray) -> tuple[float, float]:
    """The slope and offset that bring a scene's reflectance values to 0..255, from its
    covered pixels of all three bands together (see SHARES)."""
    dark, bright = (float(v) for v in np.quantile(values, SHARES))
    if bright <= dark:
        raise ValueError("the scene has one brightness only")
    slope = (BRIGHT - DARK) / (bright - dark)
    return slope, DARK - slope * dark


def to_picture(bands: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """An (H, W, 3) uint8 picture of (3, H, W) reflectance values, with one brightness
    scale for the scene and all bands, so colors and tiles keep their relation. Covered
    pixels are at least 1; pixels the scene does not cover are black."""
    slope, offset = brightness_scale(bands[:, covered])
    picture = np.clip(bands.astype(np.float32) * slope + offset, 1, 255)
    picture = np.where(covered, picture, 0).round().astype(np.uint8)
    return picture.transpose(1, 2, 0)


def shrink(picture: np.ndarray, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The picture at a third of its size, each pixel the mean of 3 x 3; a pixel counts as
    covered if all nine were."""
    height, width = (side // SHRINK for side in covered.shape)
    blocks = picture[: height * SHRINK, : width * SHRINK].astype(np.float32)
    blocks = blocks.reshape(height, SHRINK, width, SHRINK, 3).mean((1, 3))
    whole = covered[: height * SHRINK, : width * SHRINK]
    whole = whole.reshape(height, SHRINK, width, SHRINK).all((1, 3))
    return np.where(whole[..., None], blocks.clip(1), 0).round().astype(np.uint8), whole


def read_mosaic(files: list[Path], epsg: int, grid: tuple[float, ...]) -> np.ndarray:
    """The tiles' red, green and blue bands on the clip's grid at 1 m, as (3, H, W) with 0
    where no tile has data. Where tiles overlap, the first in ``files`` with data wins."""
    import rasterio

    side = SIDE_M
    mosaic = np.zeros((3, side, side), np.uint16)
    for path in files:
        with rasterio.open(path) as src:
            on_grid = (
                src.crs.to_epsg() == epsg
                and tuple(src.transform)[:2] == (1.0, 0.0)
                and tuple(src.transform)[3:5] == (0.0, -1.0)
                and src.transform.c.is_integer()
                and src.transform.f.is_integer()
            )
            if src.count < 3 or src.dtypes[0] != "uint16" or not on_grid:
                raise ValueError(
                    f"{path.name}: expected a 16-bit top-of-atmosphere tile at 1 m in EPSG:{epsg}"
                )
            tile = src.read([1, 2, 3])
            col, row = round(src.transform.c - grid[2]), round(grid[5] - src.transform.f)
        top, left = max(row, 0), max(col, 0)
        bottom, right = min(row + tile.shape[1], side), min(col + tile.shape[2], side)
        if bottom <= top or right <= left:
            continue
        part = tile[:, top - row : bottom - row, left - col : right - col]
        target = mosaic[:, top:bottom, left:right]
        empty = ~target.any(0)
        target[:, empty] = part[:, empty]
    return mosaic


def scene_id(airport: Airport, day: str) -> str:
    return f"{airport.code}_{day.replace('-', '')}"


def raw_folder(data_dir: Path, airport: Airport, day: str) -> Path:
    return data_dir / "raw" / airport.code / day


def captures(airport: Airport) -> None:
    _, grid = clip_grid(airport)
    days = by_day(find_tiles(airport))
    print(f"{airport.code} {airport.name} ({airport.split}): {len(days)} days")
    for day, tiles in days.items():
        passes = len({t.capture for t in tiles})
        megabytes = sum(t.size for t in tiles) / 1e6
        print(
            f"  {day}: {coverage(tiles, grid):4.0%} covered, {len(tiles)} tiles"
            f" of {passes} pass{'es' if passes > 1 else ''}, {megabytes:.0f} MB"
        )


def fetch(airport: Airport, day: str, data_dir: Path, workers: int) -> None:
    tiles = by_day(find_tiles(airport)).get(day)
    if not tiles:
        raise SystemExit(f"{airport.code} has no tiles on {day}; see `captures {airport.code}`")
    folder = raw_folder(data_dir, airport, day)
    folder.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(_download, f"{BUCKET}/{t.key}", folder / t.name) for t in tiles]
        results = [job.result() for job in concurrent.futures.as_completed(jobs)]
    megabytes = sum(t.size for t in tiles) / 1e6
    print(f"{folder}: {len(tiles)} tiles, {megabytes:.0f} MB, {results.count('fetched')} fetched")


def prepare(airport: Airport, day: str, data_dir: Path, force: bool = False) -> str:
    from PIL import Image

    files = sorted(raw_folder(data_dir, airport, day).glob("*_TOA.tif"))
    if not files:
        raise SystemExit(f"no tiles in {raw_folder(data_dir, airport, day)}; fetch them first")
    image_id = scene_id(airport, day)
    out = data_dir / "3m" / airport.split
    json_path = out / f"{image_id}.json"
    if json_path.exists() and json.loads(json_path.read_text()).get("reviewed") and not force:
        return f"{image_id}: already reviewed, kept (--force replaces it)"
    epsg, grid = clip_grid(airport)
    mosaic = read_mosaic(files, epsg, grid)
    covered = mosaic.any(0)
    fine = to_picture(mosaic, covered)
    image, whole = shrink(fine, covered)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out / f"{image_id}.png")
    Image.fromarray(fine).save(out / f"{image_id}.1m.jpg", quality=92)
    record = {
        "image_id": image_id,
        "location": airport.code,
        "airport": airport.name,
        "split": airport.split,
        "epsg": epsg,
        "transform": list(grid),
        "pixel_m": PIXEL_M,
        "covered": round(float(whole.mean()), 3),
        "acquired": day,
        "source": sorted({f.name.rsplit("_", 5)[0] for f in files}),
        "width": image.shape[1],
        "height": image.shape[0],
        "reviewed": False,
        "planes": [],
    }
    json_path.write_text(json.dumps(record, indent=1))
    return f"{image_id}: {airport.split}, {record['covered']:.0%} covered, no labels yet"


def first_labels(boxes: list[dict], threshold: float) -> list[dict]:
    """The detector's boxes as the scene JSON's ``planes`` list. Lengths are nominal: 30 m
    marks a plane, found at the threshold or above, and 0 m a doubtful spot below it."""
    return [
        {
            "box": [round(float(v), 1) for v in b["box"]],
            "length_m": 30.0 if b["score"] >= threshold else 0.0,
        }
        for b in boxes
    ]


def label(airport: Airport, day: str, data_dir: Path, detector: Path, device: str) -> str:
    from PIL import Image

    image_id = scene_id(airport, day)
    if airport.split != "train":
        raise SystemExit(f"{image_id} is a test scene: those are labeled entirely by hand")
    json_path = data_dir / "3m" / airport.split / f"{image_id}.json"
    if not json_path.exists():
        raise SystemExit(f"no scene {json_path}; prepare it first")
    record = json.loads(json_path.read_text())
    if record.get("reviewed"):
        return f"{image_id}: already reviewed, kept"
    sys.path.insert(0, str(ROOT / "python"))
    from groundtruth.detector import load_detector, scene_boxes
    from groundtruth.train import pick_device

    model, checkpoint = load_detector(detector)
    where = pick_device(device)
    image = np.array(Image.open(json_path.with_suffix(".png")).convert("RGB"))
    threshold = checkpoint["threshold"]
    planes = first_labels(scene_boxes(model.to(where), image, where, DOUBT * threshold), threshold)
    record |= {"planes": planes, "labeled": "marked by the plane detector, to correct by hand"}
    json_path.write_text(json.dumps(record, indent=1))
    sure = sum(p["length_m"] > 0 for p in planes)
    return f"{image_id}: {sure} planes, {len(planes) - sure} doubtful spots, to correct by hand"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["captures", "fetch", "prepare", "label"])
    parser.add_argument("airport", choices=sorted(AIRPORTS), metavar="AIRPORT", help="IATA code")
    parser.add_argument("day", nargs="?", help="2022-10-30; for fetch, prepare and label")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "earthview")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="replace a reviewed scene too")
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "plane_detector.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    airport = AIRPORTS[args.airport]
    if args.command == "captures":
        captures(airport)
        return
    if not args.day:
        parser.error(f"{args.command} needs the day")
    if args.command == "fetch":
        fetch(airport, args.day, args.data_dir, args.workers)
    elif args.command == "label":
        print(label(airport, args.day, args.data_dir, args.detector, args.device))
    else:
        print(prepare(airport, args.day, args.data_dir, args.force))


if __name__ == "__main__":
    main()

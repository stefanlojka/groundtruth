"""Count the large ships at one place on every clear day Sentinel-2 passed over it.

    S="uv run --group sentinel1 python scripts/ship_counts.py"
    $S fetch 2019-07-01 2022-12-31 --bbox -118.30 33.50 -117.95 33.77 \
        --out data/sentinel2/counts/san_pedro_bay
    $S report data/sentinel2/counts/san_pedro_bay --usual 2019-07-01 2020-06-30
    $S check data/sentinel2/counts/san_pedro_bay data/ais/us2019/AIS_2019_07_03.zip
    $S dataset data/sentinel2/counts/san_pedro_bay
    $S radar 2020-10-01 2021-09-30 --bbox 32.40 29.62 32.72 29.94 \
        --out data/sentinel1/counts/suez

`fetch` reads only the window from Microsoft's Planetary Computer, pass by pass: first the
scene classification, and the bands only if enough of the window's open sea is clear. Each
clear pass is searched by `groundtruth optical`, whose report is kept (with the checksums of
what it read); the image is deleted unless --keep is given. A run that stops goes on where it
stopped.

A searched pass is counted only if few small clouds are scattered over it: at most one to
10 km² of open sea, by the patches the cloud map shows away from every detection. A sky
full of small clouds holds more than the map shows, and the detector marks some as large
ships; off Galveston that made a day's count 91 where 48 ships reported. `fetch` counts
those patches, also for passes it searched before it did (their cloud maps are read again).
The limit is a cautious choice and leaves out days that were right; --cloud-km2 sets
another, and with 0 every searched day is counted.

A searched pass in sun glint isn't counted either. `fetch` keeps each searched pass's glint
angle, from the tiles' metadata: the angle at the window's middle between the satellite's
view and the sun's mirror image on a flat sea. Under 25 degrees the sea can be bright and
streaked, and on such days fewer of the reporting ships were found: 74% of those of 100 m and
more on seven days chosen by their angle alone, where days above it had 96%. Not every such
day is bad, since the wind decides how bright the sea is, but the angle is known before any
image is read. --glint-deg sets another limit, and with 0 no pass is left out for it. For
passes it searched before it did, `fetch` reads their metadata again.

`fetch` also measures, at each detection, the bright shape in the image: its length along
its long axis, and how far the bright area around it reaches beyond it, as a wake does. For
passes it searched before it did, it reads the near-infrared band again. The detector's own
estimate of a length stops rising near 190 m, so it can't tell a ship of 300 m from one of
200 m; the measured length can.

`report` counts, for each day, the detections with an estimated length of at least
--length: small boats mostly don't report by AIS, so they can't be checked, and waves and
foam are small too. Of two detections within 200 m only the better counts, and places with
a detection of any length on most days (platforms, moles) are left out. With --usual it
sets the usual range on the days of that period and marks the months whose median count
lies above it, and with --low those as far under the usual median too. The range is three
times the days' spread above their median, and the spread is taken as no less than that
of ships coming and going independently, so that a few days close together don't make it
narrow. It also sets the range with every two of the usual days left out, and marks a
month that is unusual with some and not with others: it turns on a few days. Where the shapes
were measured it counts the long ships as well: the shapes of 262 to 420 m without a wake,
each once, which stand for ships of 260 m and more lying still or moving slowly. Their
months are set against their own usual range, of the days --usual-long names.

`check` compares the count of a counted day with the ships that reported by AIS that day (a
daily file as `scripts/sentinel1_ais.py ais` takes it): those on the clear open sea of the
window when the satellite passed, of the counted length and more. Without a file it names
the days to check, spread evenly over the counts from the lowest to the highest, so that
they are chosen before any ship report is read. A day whose file has no report in the window
around the pass is left out: the files have gaps. A ship without a length in its day's file
takes the one it reports in another of the files given. It also sets the length estimated
for each reporting ship beside the one it reports, by class of reported length. With
--cloud-km2 0 a day that the rule for scattered clouds leaves out can be checked too, and
with --glint-deg 0 one in sun glint; days checked by different rules are kept apart in the
rank correlation. Where the shapes were
measured, the long ships are compared with the reporting ships of 260 m and more, and the
measured lengths are set beside the reported ones. --kept does that for the days checked
before, from the ship reports kept of them, without their files. A long ship reports where
its antenna is, which can be more than 200 m from the middle of its detection: two figures
also take a detection as the ship's up to three quarters of its length away, if it lies
along the heading the ship reports, and --kept adds them to days checked before they were
made. A radar folder is checked
the same way, against the ships on the open sea when the radar pass saw it.

`dataset` puts the reports, passes and counts of one or more places into dist/ship-counts
with a dataset card, without this computer's paths. A radar folder given with them goes
under `radar/`, with its own lines on the card:

    hf upload <user>/<dataset> dist/ship-counts . --repo-type dataset --exclude .groundtruth-dataset

`radar` makes a series of Sentinel-1 passes in a folder of its own. For each day it takes the
earliest pass that shows the whole window in one image of the Planetary Computer's
terrain-corrected collection, puts it on the window's grid and has `groundtruth radar` search
it. Clouds and sun glint don't hide ships from radar, so every such pass is counted. `report`
reads the folder as it reads Sentinel-2's, with the radar detector's own estimate of a length;
there is no measured shape, so no count of long ships. Fixed places are looked for
among the passes of one direction, since a tall structure leans toward the radar and the two
directions put it some 100 m apart; a direction needs ten passes to show one.

The count is not a number of ships: on two days off Los Angeles it was 22 and 22 where 24
and 18 ships of that length reported by AIS, and lengths are estimates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentinel1_ais import (  # noqa: E402
    AIS_WINDOW,
    COAST_M,
    HTTP_OPTIONS,
    STAC,
    _get_json,
    _signed,
    _time,
    extract_ais,
    lengths_in,
    open_sea,
    ships_at_pass,
    water_mask,
)
from sentinel2_ais import (  # noqa: E402
    BANDS,
    PIXEL_M,
    above_sea,
    clear_mask,
    pass_glint,
    pass_times,
    pick_pass,
    read_layers,
    window_grid,
    write_scene,
)
from sentinel2_ais import covered as covered_by  # noqa: E402
from sentinel2_detector import CLOUD_PX, clear_sky  # noqa: E402

MODEL = ROOT / "models" / "sentinel2" / "ships.onnx"
RADAR_MODEL = ROOT / "models" / "radar" / "ships.onnx"
RADAR = "sentinel-1"  # the `sensor` of a folder that `radar` made
BINARY = ROOT / "target" / "release" / "groundtruth"
COVERED = 0.99  # a pass has to show this share of the window
CLEAR = 0.9  # and this share of its open sea has to be clear
SEA_KM2_A_CLOUD = 10.0  # a day counts with at most one scattered cloud to this much open sea
GLINT_DEG = 25.0  # and with a glint angle of at least this: under it the sea is in sun glint
LENGTH_EDGES_M = (150.0, 200.0, 250.0, 300.0)  # classes of reported length
MEASURE = 2  # the shape measure's version: `fetch` measures the shapes of an earlier one anew
SHAPE_SIGMAS = 10.0  # a shape is the area this many of the sea's standard deviations above it,
SHAPE_SHARE = 0.25  # and of it the part this bright against its brightest tenth is measured
SHAPE_M = 50.0  # a detection's shape lies on it or this close
LONG_M = (262.0, 420.0)  # a long ship's shape measures this: one of 260 m and more, and no more
WAKE_M = 40.0  # than this of the area lies beyond the shape along it: farther is a wake
EDGE_M = LONG_M[1] / 2  # a long ship counts with its middle this far inside the window: nearer
# to the edge a whole one doesn't fit, and the shape of a hull across the edge is cut short
LONG_SHIP_M = 260.0  # the reported length the long shapes are compared with
LENGTH_M = 100.0  # the shortest estimated length that is counted
TWICE_M = 200.0  # two detections this close are one ship
REACH = 0.75  # of a ship's length: how far from its antenna a detection on it can lie
AXIS_DEG = 25.0  # and how far off the ship's heading, or the opposite, it can lie there
ALONG = ("reported_counted_along", "on_any_ship_along")  # what `check` keeps of that reach
FIXED_M = 50.0  # a fixed place has a detection this close
FIXED_SHARE = 0.8  # on this share of the days
FIXED_DAYS = 10  # with fewer days than this, no place is taken as fixed
FLOOR = 0.05  # reports keep detections down to this score; the count uses the model's own
SPREADS = 3.0  # above the usual median, in the usual days' spread
AT_LEAST = 5.0  # and at least this many above it
LEFT_OUT = 2  # the limit is set again with every this many of the usual days left out
CHECK_DAYS = 8  # days whose count is compared with ship reports
# Marks a folder `dataset` made, so it only ever replaces its own output.
MARKER = ".groundtruth-dataset"

CARD = """\
---
license: cc-by-4.0
pretty_name: Large ships counted in Sentinel-2 passes
tags:
  - satellite-imagery
  - remote-sensing
  - sentinel-2
  - ships
size_categories:
  - n<1K
viewer: false
---

# Large ships counted in Sentinel-2 passes

What the Sentinel-2 ship detector of [groundtruth](https://github.com/stefanlojka/groundtruth)
found at a place on every clear day a satellite passed over it: {reports} reports with
{detections:,} detections at its threshold, and the count of large ships made from them. The
repository's README says what the count showed, how it was checked and where it is wrong.

| Place | Window (west, south, east, north) | Days | Passes | Searched | Counted | Detections |
| ----- | --------------------------------- | ---- | ------ | -------- | ------- | ---------- |
{places}

A pass is searched if at least {clear:.0%} of the window's open sea is clear, and counted if also
few small clouds are scattered over it: at most one to {sea:g} km² of open sea, by the patches of
up to {cloud:g} km² that the cloud map shows away from every detection. Where the map shows many
small clouds there are more it doesn't show, and the detector marks some as large ships. A
pass in sun glint isn't counted either: one whose glint angle, between the satellite's view of
the window's middle and the sun's mirror image on a flat sea, is under {glint:g} degrees. On such
days fewer of the ships that reported were found. The other passes are listed and left out; no
count is scaled up.
{radar}
## What is in it

One folder per place:

- `days.json`: the window (`bbox`) and every pass that covers it, with its day, the Sentinel-2
  products it is made of (`items`), the share of the open sea that was clear (`clear`), whether
  it was searched (`counted`), how many small clouds were scattered over it (`scattered`) and
  its glint angle in degrees (`glint`).
  `sea_km2` is the window's open sea and `size` its rows and columns of 10 m.
- `reports/<day>.json`: the report of `groundtruth optical` for a searched day. `detections` holds,
  for each detection, its place in the window (`x` and `y` in pixels of 10 m, `lon`, `lat`), its
  estimated length in meters and its score. The detector's threshold is {threshold:g}; the reports
  also hold what scored under it, down to {floor:g}. `provenance` holds the checksums of the
  files it read and of the model.
- `shapes/<day>.json`, where a place has them: for each detection of the day's report, in its
  order and with its `x` and `y`, the bright shape measured at it in the image's near-infrared
  band. `at` is the shape's middle, `length_m` its length along its long axis, `width_m` its
  mean width, and `beyond_m` how far the bright area around it reaches beyond it along that
  axis: a wake is fainter than a hull and trails behind it. `length_m` is null where there
  is no shape, and detections on the same shape have the same entry. `spread` is the standard
  deviation of the sea under the shape, in the band's units, and the file's own `spread` the
  median of it over the clear open sea: a shape is what stands {sigmas:g} of them above the sea,
  so on a sea with glint or waves a dim deck is measured in part or not at all.
  `items` are the products the shapes were measured in, and `measure` is the measure's version.
- `counts.json`: the count of each counted day and the median of each month, as
  `scripts/ship_counts.py report` wrote them, and the searched days left out as in sun glint
  (`in_glint`) or for their scattered clouds (`scattered_clouds`). A month is `unusual` with
  a median above `limit`; `limit_span` is the lowest and highest limit with every two of the
  usual days left out, and a month `turns` if it is unusual with some of them and not with
  others. Where a place has shapes,
  each day also has its count of long ships (`long`), and `long` holds their months.
- `check.json`, where a place has one: for some days, the count beside the ships that
  reported by AIS on the clear open sea when the satellite passed, as `scripts/ship_counts.py
  check` wrote it. `reported` are those of {length:g} m and more, `reported_counted` those of
  them with a counted detection within {twice:g} m, `on_any_ship` the counted detections that
  close to a reporting ship of any length. `reported_counted_along` and `on_any_ship_along`,
  where a check has them, are those two with a longer reach along a long ship, which reports
  where its antenna is: a detection is the ship's too up to {reach:g} of its reported length
  away, if it lies within {axis:g} degrees of the heading it reports or of the opposite.
  `lengths` holds, for each of the `reported` ships
  with a detection that close, the length it reports and the longest estimated there. A day
  that `counts.json` leaves out was checked with the rule that leaves it out turned off
  (`cloud_km2` of 0, or `glint_deg` of 0; a day checked before the rule on sun glint has no
  `glint_deg`). Where a place has shapes:
  `long` is the day's count of long ships,
  `reported_long` the ships of {long_ship:g} m and more that reported, `reported_long_marked`
  those of them with a long shape within {twice:g} m, `long_on_long_ship` and `long_on_any_ship`
  the long shapes that close to such a ship and to any reporting ship, and `measured` holds,
  like `lengths`, the length each ship reports and the longest measured there.

## What a count is

The detections of a day with a score of {threshold:g} and more and an estimated length of
{length:g} m and more, on the open sea over 200 m from land. Of two within {twice:g} m of each
other only the better counts, and places with a detection of any length within {fixed:g} m on
{share:.0%} of the counted days (platforms, moles) are left out.

It is not a number of ships. Lengths are estimates, large ships underway are found less often
than ships at anchor, a fast boat's wake can make it count as large, and ships at quays are not
looked for.

The estimated length is far too short for ships of 250 m and more. The count of long ships
takes the measured shapes instead: the detections with a score of {threshold:g} and more whose
shape measures {long_from:g} to {long_to:g} m, with at most {wake:g} m of bright area beyond it,
each shape once, without fixed places, and with its middle {edge:g} m and more inside the window,
where a whole long ship fits. It stands for the ships of {long_ship:g} m and more that
lie still or move slowly: a long ship underway with a wake is left out, like a shorter ship
whose wake makes its shape long.

## Repeating a day

The images are not in the dataset. To read a day's image again and repeat the search, in a copy
of the repository with the models of a
[release](https://github.com/stefanlojka/groundtruth/releases) unpacked in it:

```
uv run --group sentinel1 python scripts/sentinel2_ais.py scene <day> \\
    --bbox <west> <south> <east> <north> --out scenes
groundtruth verify <place>/reports/<day>.json --scene scenes/<day>
```

`verify` says whether the files have the same checksums and whether every detection is found
again. An image that was processed anew since has other checksums.

## Credits and license

Contains modified Copernicus Sentinel data ({years}), read from Microsoft's Planetary
Computer. Sea and land are told apart with the WorldCover land-cover map, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reports and counts are licensed
under CC BY 4.0 as well.
"""


# --- the passes -----------------------------------------------------------------------


def catalog(collection: str, start: str, end: str, bbox: list[float]) -> list[dict]:
    """The catalog's items of ``collection`` that touch ``bbox`` from ``start`` to ``end``."""
    body = {"collections": [collection], "bbox": bbox, "limit": 100}
    body["datetime"] = f"{start}T00:00:00Z/{end}T23:59:59Z"
    items: list[dict] = []
    while body:
        page = _get_json(f"{STAC}/search", body)
        items += page["features"]
        following = [link for link in page.get("links", []) if link.get("rel") == "next"]
        if not following or not page["features"]:
            break
        link = following[0]
        body = {**body, **link["body"]} if link.get("merge") else link["body"]
    return items


def passes(start: str, end: str, bbox: list[float], covered: float = COVERED) -> dict[str, tuple]:
    """The pass of each day from ``start`` to ``end`` that shows ``covered`` of ``bbox``:
    ``{day: (tiles, share)}`` as ``pick_pass`` gives them, in order of day."""
    by_day: dict[str, list[dict]] = {}
    for item in catalog("sentinel-2-l2a", start, end, bbox):
        by_day.setdefault(item["properties"]["datetime"][:10], []).append(item)
    found = {}
    for day in sorted(by_day):
        tiles, share = pick_pass(by_day[day], bbox)
        if tiles and share >= covered:
            found[day] = (tiles, share)
    return found


def search(scene: Path, model: Path, binary: Path, floor: float, how: str = "optical") -> dict:
    """What `groundtruth optical`, or `groundtruth radar` for ``how``, finds in a scene folder
    down to the score ``floor``: its report. Those above the model's own threshold are the
    same as in a search at it."""
    if not binary.exists():
        sys.exit(f"{binary} is missing: build it with `cargo build --release`")
    command = [str(binary), how, "-m", str(model), str(scene), "--json"]
    command += ["--threshold", str(floor)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"groundtruth {how} failed on {scene}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def scattered_clouds(clear: np.ndarray, sea: np.ndarray, marked: np.ndarray) -> int:
    """How many small clouds lie scattered over the open sea ``sea``: the cloud map's patches
    of at most the size `clear_sky` takes for clear sky, without those within ``TWICE_M`` of
    a detection ``marked`` ``(N, 2)``, which are mostly bright ships. Where the map shows
    many, there are more it doesn't show, too small or too thin, and the detector marks
    some of them as ships."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    cloud = clear == 0
    patches, n = ndimage.label(cloud, np.ones((3, 3)))
    if not n:
        return 0
    ids = np.arange(1, n + 1)
    alone = np.bincount(patches.ravel())[1:] <= CLOUD_PX
    alone &= ndimage.maximum(sea, patches, ids).astype(bool)
    if len(marked):
        centers = np.array(ndimage.center_of_mass(cloud, patches, ids))[:, ::-1]
        near = TWICE_M / PIXEL_M
        alone &= cKDTree(marked).query(centers, distance_upper_bound=near)[0] == np.inf
    return int(alone.sum())


def shape_at(areas: np.ndarray, boxes: list, above: np.ndarray, spread: np.ndarray, x, y):
    """The bright shape at a detection, measured in the image: of the area of ``areas`` that the
    detection lies on or within ``SHAPE_M`` of, the largest joined part at least
    ``SHAPE_SHARE`` as bright as the area's brightest tenth. Its middle (``at``, x and y in
    pixels), its length along its long axis and its mean width, and how far the area reaches
    beyond it along that axis, in meters: a ship's wake is fainter than its hull and trails
    behind it. Also the sea's ``spread`` under it. None where there is no area.

    Brightness is what ``above`` gives, a pixel's value above the sea around it, and not that
    in spreads of the sea: the spread is taken per block, and where it jumps from one block
    to the next, as at the seam of two image tiles, it would cut a hull in two."""
    from scipy import ndimage

    row, col, reach = int(y), int(x), int(SHAPE_M / PIXEL_M)
    if not (0 <= row < areas.shape[0] and 0 <= col < areas.shape[1]):
        return None
    top, left = max(row - reach, 0), max(col - reach, 0)
    near = areas[top : row + reach + 1, left : col + reach + 1]
    there = np.argwhere(near)
    if not len(there):
        return None
    away = np.hypot(*(there - np.array([row - top, col - left])).T)
    if away.min() > reach:
        return None
    area = near[tuple(there[away.argmin()])]
    box = boxes[area - 1]
    inside = np.where(areas[box] == area, above[box], 0)
    peak = np.percentile(inside[inside > 0], 90)
    parts, _ = ndimage.label(inside >= SHAPE_SHARE * peak, np.ones((3, 3)))
    pixels = np.argwhere(parts == np.bincount(parts.ravel())[1:].argmax() + 1)
    middle = pixels.mean(0)
    at = [
        round(float(middle[1] + box[1].start + 0.5), 1),
        round(float(middle[0] + box[0].start + 0.5), 1),
    ]
    sea = {"spread": round(float(np.median(spread[box][tuple(pixels.T)])), 1)}
    if len(pixels) < 2:
        return {"at": at, "length_m": PIXEL_M, "width_m": PIXEL_M, "beyond_m": 0.0} | sea
    axis = np.linalg.svd(pixels - middle, full_matrices=False)[2][0]
    along, whole = (pixels - middle) @ axis, (np.argwhere(inside > 0) - middle) @ axis
    length = (np.ptp(along) + 1) * PIXEL_M
    beyond = max(along.min() - whole.min(), whole.max() - along.max()) * PIXEL_M
    width = len(pixels) * PIXEL_M**2 / length
    return {
        "at": at,
        "length_m": round(float(length), 1),
        "width_m": round(float(width), 1),
        "beyond_m": round(float(beyond), 1),
    } | sea


def shapes_in(nir: np.ndarray, sea: np.ndarray, report: dict) -> dict:
    """The ``shapes`` of a report: for each of its detections, in their order, its place and
    what `shape_at` measures there in the near-infrared band ``nir``, on the clear open sea
    ``sea``. And that sea's ``spread``, the median of its standard deviation around each
    pixel: an area is what stands ``SHAPE_SIGMAS`` of them above the sea."""
    from scipy import ndimage

    above, spread = above_sea(nir, sea & (nir > 0))
    areas, _ = ndimage.label(
        np.nan_to_num(above / spread, nan=-np.inf) >= SHAPE_SIGMAS, np.ones((3, 3))
    )
    boxes = ndimage.find_objects(areas)
    found = []
    for d in report["detections"]:
        shape = shape_at(areas, boxes, above, spread, d["x"], d["y"])
        found.append({"x": d["x"], "y": d["y"]} | (shape or {"length_m": None}))
    known = spread[np.isfinite(spread)]
    return {"spread": round(float(np.median(known)), 1) if len(known) else None, "shapes": found}


def write_shapes(out: Path, row: dict, items: list[str], nir, clear, sea, report: dict) -> None:
    """Keep the shapes of a searched pass in ``out``/shapes/<day>.json, with the products
    they were measured in: those of the search, unless they were processed anew since."""
    (out / "shapes").mkdir(exist_ok=True)
    kept = {"items": items, "measure": MEASURE} | shapes_in(nir, sea & clear_sky(clear), report)
    (out / "shapes" / f"{row['day']}.json").write_text(json.dumps(kept))


def is_long(shape: dict) -> bool:
    """Whether a measured shape is a long ship's: as long as one, without a wake."""
    length = shape.get("length_m")
    return bool(length and LONG_M[0] <= length <= LONG_M[1] and shape["beyond_m"] <= WAKE_M)


def patiently(what: str, look):
    """``look()``, tried three times: the server or the network fails now and then. None if
    it failed each time."""
    for attempt in range(3):
        try:
            return look()
        except OSError as error:
            print(f"{what}: {error} (try {attempt + 1})", flush=True)
            time.sleep(30)
    return None


def glint_of(tiles: dict, grid) -> float:
    """A pass's glint angle at the window's middle, in degrees."""
    zone, _, transform, shape = grid
    angle = pass_glint(tiles, zone, transform, shape)
    if angle is None:
        raise OSError("no tile's metadata gives the sun's and the view's angles there")
    return round(angle, 2)


def fetch_day(day, tiles, share, grid, water, out: Path, args, threshold: float) -> dict:
    """Look at one pass: its clear share, and if that is enough, the ships found in it and
    the clouds scattered over it."""
    import rasterio

    zone, crs, transform, shape = grid
    with rasterio.Env(**HTTP_OPTIONS):
        (classes,) = read_layers(tiles, ("SCL",), zone, crs, transform, shape)
        clear = clear_mask(classes)
        sea = open_sea(water, COAST_M)
        row = {
            "day": day,
            "items": sorted(t["id"] for t in tiles.values()),
            "covered": round(share, 3),
            "clear": round(float(clear_sky(clear)[sea].mean()), 3),
        }
        row["counted"] = row["clear"] >= args.clear
        if not row["counted"]:
            return row
        image = np.stack(read_layers(tiles, BANDS, zone, crs, transform, shape))
    first, last = pass_times(tiles, zone, transform, shape)
    row["seen"] = [first.isoformat(), last.isoformat()]
    row["glint"] = glint_of(tiles, grid)
    scene = out / "scenes" / day
    write_scene(scene, image, clear, water, crs, transform)
    report = search(scene, args.model, args.binary, args.floor)
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / f"{day}.json").write_text(json.dumps(report))
    row["scattered"] = scattered_clouds(clear, sea, marks(report, threshold))
    write_shapes(out, row, row["items"], image[3], clear, sea, report)
    row["megabytes"] = round(sum(f.stat().st_size for f in scene.iterdir()) / 1e6, 1)
    if not args.keep:
        shutil.rmtree(scene)
    return row


def window_water(out: Path, known: dict, grid) -> np.ndarray:
    """The window's water mask, read once and kept in the folder; the open sea's area and the
    window's size go into ``known``."""
    import rasterio

    water_file = out / "water.npy"
    if not water_file.exists():
        with rasterio.Env(**HTTP_OPTIONS):
            np.save(water_file, water_mask(known["bbox"], grid[3], grid[2], grid[1])[0])
    water = np.load(water_file)
    known["sea_km2"] = round(float(open_sea(water, COAST_M).sum()) * PIXEL_M**2 / 1e6, 3)
    known["size"] = list(grid[3])
    return water


def fetch(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = out / "days.json"
    threshold = json.loads(args.model.with_suffix(".json").read_text())["threshold"]
    new = {"bbox": args.bbox, "threshold": threshold, "floor": args.floor, "days": []}
    known = json.loads(index.read_text()) if index.exists() else new
    if known.get("sensor") == RADAR:
        sys.exit(f"{out} holds radar passes: `radar` goes on with it")
    if any(known[key] != new[key] for key in ("bbox", "threshold", "floor")):
        sys.exit(f"{out} holds another window or search: {known['bbox']}, {known['threshold']}")
    done = {row["day"] for row in known["days"]}
    todo = {d: p for d, p in passes(args.start, args.end, args.bbox).items() if d not in done}
    print(f"{len(todo)} passes to look at, {len(done)} looked at before", flush=True)
    grid = window_grid(args.bbox)
    water = window_water(out, known, grid)
    sea = open_sea(water, COAST_M)
    index.write_text(json.dumps(known, indent=1))
    # Passes searched before scattered clouds were counted: their cloud maps are read again.
    behind = [row for row in known["days"] if row["counted"] and "scattered" not in row]
    if behind:
        print(f"{len(behind)} searched passes get their scattered clouds counted", flush=True)
    for row in behind:
        day = row["day"]
        clear = patiently(day, partial(clear_of, day, args.bbox, grid))
        if clear is None:
            continue
        found = json.loads((out / "reports" / f"{day}.json").read_text())
        row["scattered"] = scattered_clouds(clear, sea, marks(found, threshold))
        index.write_text(json.dumps(known, indent=1))
    # Passes searched before the glint angle was kept: their tiles' metadata is read again.
    angleless = [row for row in known["days"] if row["counted"] and "glint" not in row]
    if angleless:
        print(f"{len(angleless)} searched passes get their glint angle", flush=True)
    for row in angleless:
        angle = patiently(row["day"], partial(glint_on, row["day"], args.bbox, grid))
        if angle is None:
            continue
        row["glint"] = angle
        index.write_text(json.dumps(known, indent=1))
    # Passes searched before shapes were measured, or measured as they no longer are: their
    # near-infrared band is read again.
    shapeless = [row for row in known["days"] if row["counted"] and not shapes_of(out, row["day"])]
    if shapeless:
        print(f"{len(shapeless)} searched passes get their shapes measured", flush=True)
    for row in shapeless:
        day = row["day"]
        read = patiently(day, partial(layers_of, day, args.bbox, grid, ("SCL", "B08")))
        if read is None:
            continue
        items, (classes, nir) = read
        if items != row["items"]:
            print(f"{day}: measured in {', '.join(items)}, processed anew since the search")
        found = json.loads((out / "reports" / f"{day}.json").read_text())
        write_shapes(out, row, items, nir, clear_mask(classes), sea, found)
    for day in list(todo)[: args.most]:
        tiles, share = todo[day]
        look = partial(fetch_day, day, tiles, share, grid, water, out, args, threshold)
        row = patiently(day, look)
        if row is None:  # go on with the next pass
            continue
        known["days"] = sorted([*known["days"], row], key=lambda r: r["day"])
        index.write_text(json.dumps(known, indent=1))
        what = "searched" if row["counted"] else "left out"
        print(f"{day}: {row['clear']:.0%} of the open sea clear, {what}", flush=True)


# --- radar ----------------------------------------------------------------------------


def radar_passes(
    start: str, end: str, bbox: list[float], covered: float = COVERED
) -> dict[str, tuple[dict, float]]:
    """The radar pass of each day from ``start`` to ``end`` that shows ``covered`` of
    ``bbox`` in one catalog item: ``{day: (item, share)}``, in order of day, the earlier of
    a day with two. A pass that the catalog cuts in two within the window is not used."""
    found: dict[str, tuple[dict, float]] = {}
    items = catalog("sentinel-1-rtc", start, end, bbox)
    for item in sorted(items, key=lambda i: i["properties"]["start_datetime"]):
        day = item["properties"]["start_datetime"][:10]
        share = covered_by([item], bbox)
        if share >= covered and day not in found:
            found[day] = (item, share)
    return found


def read_radar(item: dict, grid) -> list[np.ndarray]:
    """A radar pass's VV and VH backscatter in dB on the window's grid, NaN where it shows
    nothing. The catalog's images have 10 m pixels too, so each pixel is the nearest of
    theirs. Run it inside ``rasterio.Env(**HTTP_OPTIONS)``."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    _, crs, transform, shape = grid
    bands = []
    for band in ("vv", "vh"):
        power = np.full(shape, np.nan, np.float32)
        with rasterio.open(_signed(item["assets"][band]["href"], "sentinel-1-rtc")) as src:
            reproject(
                rasterio.band(src, 1),
                power,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
        bands.append(to_db(power))
    return bands


def to_db(power: np.ndarray) -> np.ndarray:
    """Backscatter power in dB, NaN where there is none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(power > 0, 10 * np.log10(power), np.nan).astype(np.float32)


def write_radar_scene(out: Path, bands: list[np.ndarray], water: np.ndarray, grid, item: dict):
    """A scene folder as `groundtruth radar` reads it."""
    import rasterio

    _, crs, transform, shape = grid
    out.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": shape[1], "height": shape[0], "count": 1}
    profile |= {"crs": crs, "transform": transform, "compress": "deflate", "tiled": True}
    for name, band in zip(("VV", "VH"), bands, strict=True):
        with rasterio.open(
            out / f"{name}_dB.tif", "w", dtype="float32", nodata=np.nan, **profile
        ) as f:
            f.write(band, 1)
    with rasterio.open(out / "water.tif", "w", dtype="uint8", **profile) as f:
        f.write(water, 1)
    props = item["properties"]
    info = {"item": item["id"], "start": props["start_datetime"], "end": props["end_datetime"]}
    (out / "scene.json").write_text(json.dumps(info | {"orbit_state": props["sat:orbit_state"]}))


def radar_day(day: str, item: dict, share: float, grid, water, out: Path, args) -> dict:
    """Look at one radar pass: how much of the open sea it shows, and if that is enough,
    the ships found in it."""
    import rasterio

    with rasterio.Env(**HTTP_OPTIONS):
        bands = read_radar(item, grid)
    sea = open_sea(water, COAST_M)
    props = item["properties"]
    row = {
        "day": day,
        "items": [item["id"]],
        "covered": round(share, 3),
        "shown": round(float(np.isfinite(bands[0])[sea].mean()), 3),
        "seen": [props["start_datetime"], props["end_datetime"]],
        "orbit": props["sat:orbit_state"],
        "item_bbox": item["bbox"],  # the pass's time over a place depends on where in it
    }
    row["counted"] = row["shown"] >= COVERED
    if not row["counted"]:
        return row
    scene = out / "scenes" / day
    write_radar_scene(scene, bands, water, grid, item)
    report = search(scene, args.model, args.binary, args.floor, "radar")
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / f"{day}.json").write_text(json.dumps(report))
    row["megabytes"] = round(sum(f.stat().st_size for f in scene.iterdir()) / 1e6, 1)
    if not args.keep:
        shutil.rmtree(scene)
    return row


def radar(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = out / "days.json"
    threshold = json.loads(args.model.with_suffix(".json").read_text())["threshold"]
    new = {"sensor": RADAR, "bbox": args.bbox, "threshold": threshold, "floor": args.floor}
    known = json.loads(index.read_text()) if index.exists() else new | {"days": []}
    if any(known.get(key) != value for key, value in new.items()):
        sys.exit(f"{out} holds another sensor, window or search: {known['bbox']}")
    done = {row["day"] for row in known["days"]}
    found = radar_passes(args.start, args.end, args.bbox)
    todo = {day: pass_ for day, pass_ in found.items() if day not in done}
    print(f"{len(todo)} radar passes to look at, {len(done)} looked at before", flush=True)
    grid = window_grid(args.bbox)
    water = window_water(out, known, grid)
    index.write_text(json.dumps(known, indent=1))
    for day in list(todo)[: args.most]:
        item, share = todo[day]
        row = patiently(day, partial(radar_day, day, item, share, grid, water, out, args))
        if row is None:  # go on with the next pass
            continue
        known["days"] = sorted([*known["days"], row], key=lambda r: r["day"])
        index.write_text(json.dumps(known, indent=1))
        what = "searched" if row["counted"] else "left out"
        print(f"{day}: {row['shown']:.0%} of the open sea shown, {what}", flush=True)


# --- the counts -----------------------------------------------------------------------


def once(points: np.ndarray, scores: np.ndarray, within_m: float = TWICE_M) -> np.ndarray:
    """Which of the detections at ``points`` ``(N, 2)`` in pixels to keep, best first: one
    of those within ``within_m`` of each other."""
    keep = np.zeros(len(points), bool)
    for i in np.argsort(-scores, kind="stable"):
        near = np.hypot(*(points[keep] - points[i]).T) * PIXEL_M < within_m
        keep[i] = not near.any()
    return keep


def large(report: dict, threshold: float, length_m: float = LENGTH_M) -> np.ndarray:
    """A report's large ships, each once: ``(N, 2)`` x and y in pixels."""
    found = [
        d for d in report["detections"] if d["score"] >= threshold and d["length_m"] >= length_m
    ]
    points = np.array([[d["x"], d["y"]] for d in found], float).reshape(-1, 2)
    scores = np.array([d["score"] for d in found], float)
    return points[once(points, scores)]


def shapes_of(out: Path, day: str) -> list[dict] | None:
    """The shapes `fetch` measured on a day, None if it didn't, or not by today's measure."""
    file = out / "shapes" / f"{day}.json"
    kept = json.loads(file.read_text()) if file.exists() else {}
    return kept["shapes"] if kept.get("measure") == MEASURE else None


def measured(out: Path, days: list[str]) -> dict[str, list[dict]] | None:
    """The shapes `fetch` measured on each of ``days``, None unless it did on all of them."""
    shapes = {day: shapes_of(out, day) for day in days}
    return None if any(found is None for found in shapes.values()) else shapes


def whole_inside(places: np.ndarray, size: list[int]) -> np.ndarray:
    """Which of the ``places`` ``(N, 2)``, x and y in pixels, lie where a whole long ship fits
    into a window of ``size`` (rows and columns): ``EDGE_M`` and more from its edge."""
    x, y = places.reshape(-1, 2).T
    edge = EDGE_M / PIXEL_M
    return (x >= edge) & (x <= size[1] - edge) & (y >= edge) & (y <= size[0] - edge)


def with_shapes(report: dict, shapes: list[dict], threshold: float) -> list[tuple[dict, dict]]:
    """A report's detections at the threshold, each with its measured shape."""
    found = report["detections"]
    if [(d["x"], d["y"]) for d in found] != [(s["x"], s["y"]) for s in shapes]:
        sys.exit("the shapes are not those of this report: `fetch` measures them")
    return [(d, s) for d, s in zip(found, shapes, strict=True) if d["score"] >= threshold]


def long_ships(report: dict, shapes: list[dict], threshold: float, size: list[int]) -> np.ndarray:
    """A report's long ships by their measured shapes: ``(N, 2)`` x and y in pixels of each
    long shape's middle, where a whole long ship fits into the window of ``size``. A shape
    counts once, however many detections lie on it: on a long hull two can lie farther apart
    than ``TWICE_M``. The estimated length plays no part: it is far too short for long ships."""
    found = with_shapes(report, shapes, threshold)
    middles = dict.fromkeys(tuple(shape["at"]) for _, shape in found if is_long(shape))
    middles = np.array(list(middles), float).reshape(-1, 2)
    return middles[whole_inside(middles, size)]


def marks(report: dict, threshold: float) -> np.ndarray:
    """A report's detections of every length: ``(N, 2)`` x and y in pixels."""
    found = [[d["x"], d["y"]] for d in report["detections"] if d["score"] >= threshold]
    return np.array(found, float).reshape(-1, 2)


def at_fixed_places(
    days: list[np.ndarray], marked: list[np.ndarray] | None = None, share: float = FIXED_SHARE
) -> list[np.ndarray]:
    """For each day's points, which lie at a fixed place: one with a mark within
    ``FIXED_M`` on at least ``share`` of the days. ``marked`` are each day's marks, the
    points themselves if not given: a platform's estimated length is over the count's limit
    on some days and under it on others, so detections of every length show it. Fewer than
    ``FIXED_DAYS`` days can't show a fixed place."""
    from scipy.spatial import cKDTree

    if len(days) < FIXED_DAYS:
        return [np.zeros(len(points), bool) for points in days]
    trees = [cKDTree(m) if len(m) else None for m in (days if marked is None else marked)]
    fixed = []
    for points in days:
        seen = np.zeros(len(points))
        for tree in trees:
            if tree is not None and len(points):
                seen += tree.query(points, distance_upper_bound=FIXED_M / PIXEL_M)[0] < np.inf
        fixed.append(seen >= share * len(days))
    return fixed


def fixed_by_direction(
    rows: list[dict], days: list[np.ndarray], marked: list[np.ndarray]
) -> list[np.ndarray]:
    """`at_fixed_places` among the passes of the same direction. A tall structure leans
    toward the radar, so a pass going north and one going south put an oil platform some
    100 m apart, farther than ``FIXED_M``, and all passes together show it at neither
    spot often enough. Sentinel-2 days have no direction and are taken together."""
    fixed: list[np.ndarray] = [np.zeros(0, bool)] * len(rows)
    for direction in {row.get("orbit") for row in rows}:
        own = [i for i, row in enumerate(rows) if row.get("orbit") == direction]
        found = at_fixed_places([days[i] for i in own], [marked[i] for i in own])
        for i, there in zip(own, found, strict=True):
            fixed[i] = there
    return fixed


def usual_limit(counts: list[float]) -> tuple[float, float]:
    """The median of the usual days' counts, and the count above which a month's median is
    unusual: ``SPREADS`` of the days' spread above that median, and ``AT_LEAST`` above it.

    The spread is measured by the median distance from the median, and is never taken as
    less than the median's square root: ships that come and go independently give a count
    that spreads that much, and a few days that happen to lie closer together don't show
    that the sea is that steady."""
    middle = float(np.median(counts))
    measured = 1.4826 * float(np.median(np.abs(np.array(counts) - middle)))
    spread = max(measured, max(middle, 0.0) ** 0.5)
    return middle, middle + max(SPREADS * spread, AT_LEAST)


def without_some(counts: list[float]) -> list[tuple[float, float]]:
    """The usual median and limit with every ``LEFT_OUT`` of the usual days left out: how
    much they turn on a few days. Nothing with too few days to leave them out."""
    if len(counts) < LEFT_OUT + 3:
        return []
    kept = itertools.combinations(counts, len(counts) - LEFT_OUT)
    return [usual_limit(list(rest)) for rest in kept]


def limit_span(others: list[tuple[float, float]], low: bool = False) -> list[float] | None:
    """The lowest and highest limit of `without_some`, or with ``low`` of the limit under the
    median."""
    limits = [2 * middle - limit if low else limit for middle, limit in others]
    return [min(limits), max(limits)] if limits else None


def mark_turning(months: list[dict], others: list[tuple[float, float]], low: bool = False) -> None:
    """Mark the months that ``turn``: whether they are unusual depends on which of the usual
    days are left out."""
    above, under = limit_span(others), limit_span(others, low=True) if low else None
    for month in months:
        middle, enough = month["median"], month["days"] >= 2
        month["turns"] = bool(above) and enough and above[0] < middle <= above[1]
        if under:
            month["turns"] |= enough and under[0] <= middle < under[1]


def say_span(others: list[tuple[float, float]], low: bool = False) -> None:
    above = limit_span(others)
    under = limit_span(others, low=True) if low else None
    if above and above[0] == above[1] and not under:
        print(f"with any {LEFT_OUT} of those days left out it is the same")
    elif above:
        print(
            f"with any {LEFT_OUT} of those days left out it lies from {above[0]:.1f} to "
            f"{above[1]:.1f}"
            + (f", and the one under from {under[0]:.1f} to {under[1]:.1f}" if under else "")
            + "; a month that depends on which is marked (turns)"
        )


def by_month(
    rows: list[dict], limit: float | None, low: float | None = None, of: str = "count"
) -> list[dict]:
    """Each month's days, median count and whether that is unusual: it takes two days. With
    ``low``, a month is also marked if its median lies under that. ``of`` names the count."""
    months: dict[str, list[int]] = {}
    for row in rows:
        months.setdefault(row["day"][:7], []).append(row[of])
    table = []
    for month, counts in sorted(months.items()):
        middle = float(np.median(counts))
        unusual = limit is not None and len(counts) >= 2 and middle > limit
        table.append({"month": month, "days": len(counts), "median": middle, "unusual": unusual})
        if low is not None:
            table[-1]["low"] = len(counts) >= 2 and middle < low
    return table


def searched(
    index: dict, out: Path, cloud_km2: float = SEA_KM2_A_CLOUD, glint_deg: float = GLINT_DEG
) -> list[dict]:
    """The searched passes of a `fetch` folder, each with whether too many clouds are
    scattered over it to count it (``cloudy``): more than one to ``cloud_km2`` of open sea;
    and whether it is in sun glint (``in_glint``): its glint angle is under ``glint_deg``.
    With 0, none is, and none of a radar folder is either: radar passes through cloud, and
    the sun plays no part in it."""
    rows = [dict(row) for row in index["days"] if row["counted"]]
    if index.get("sensor") == RADAR:
        cloud_km2 = glint_deg = 0.0
    clouds = "sea_km2" in index and all("scattered" in row for row in rows)
    if cloud_km2 and rows and not clouds:
        sys.exit(f"{out} was fetched before scattered clouds were counted: `fetch` it again")
    if glint_deg and any("glint" not in row for row in rows):
        sys.exit(f"{out} was fetched before the glint angle was kept: `fetch` it again")
    for row in rows:
        row["cloudy"] = bool(cloud_km2) and row["scattered"] > index["sea_km2"] / cloud_km2
        row["in_glint"] = bool(glint_deg) and row["glint"] < glint_deg
    return rows


def counted(
    out: Path,
    length_m: float = LENGTH_M,
    cloud_km2: float = SEA_KM2_A_CLOUD,
    glint_deg: float = GLINT_DEG,
) -> tuple[list[dict], list[np.ndarray], list[np.ndarray] | None]:
    """The counted days of a `fetch` folder with their counts, and each day's counted
    detections as ``(N, 2)`` x and y. A searched day with too many scattered clouds or in
    sun glint is not counted, and fixed places are those of the counted days. Where `fetch`
    measured the shapes, each day also has its count of long ships (``long``), and their
    places are given third; None otherwise."""
    index = json.loads((out / "days.json").read_text())
    rows = searched(index, out, cloud_km2, glint_deg)
    rows = [row for row in rows if not row["cloudy"] and not row["in_glint"]]
    reports = [json.loads((out / "reports" / f"{r['day']}.json").read_text()) for r in rows]
    limit = index["threshold"]
    points = [large(report, limit, length_m) for report in reports]
    marked = [marks(report, limit) for report in reports]
    fixed_places = fixed_by_direction(rows, points, marked)
    for row, report, ships, fixed in zip(rows, reports, points, fixed_places, strict=True):
        del row["cloudy"], row["in_glint"]
        row |= {
            "detections": sum(d["score"] >= limit for d in report["detections"]),
            "large": len(ships),
            "fixed": int(fixed.sum()),
            "count": int((~fixed).sum()),
        }
    kept = [ships[~fixed] for ships, fixed in zip(points, fixed_places, strict=True)]
    shapes = measured(out, [row["day"] for row in rows])
    if shapes is None:
        return rows, kept, None
    if rows and "size" not in index:
        sys.exit(
            f"{out} was fetched before long ships were counted inside the edge: `fetch` it again"
        )
    long = [
        long_ships(report, shapes[row["day"]], limit, index.get("size"))
        for report, row in zip(reports, rows, strict=True)
    ]
    at_fixed = fixed_by_direction(rows, long, marked)
    long = [ships[~fixed] for ships, fixed in zip(long, at_fixed, strict=True)]
    for row, ships in zip(rows, long, strict=True):
        row["long"] = len(ships)
    return rows, kept, long


def count_days(
    out: Path,
    length_m: float = LENGTH_M,
    cloud_km2: float = SEA_KM2_A_CLOUD,
    glint_deg: float = GLINT_DEG,
) -> list[dict]:
    """The counted days of a `fetch` folder with their counts."""
    return counted(out, length_m, cloud_km2, glint_deg)[0]


def report(args) -> None:
    index = json.loads((args.folder / "days.json").read_text())
    rows = count_days(args.folder, args.length, args.cloud_km2, args.glint_deg)
    left_out = [row for row in index["days"] if not row["counted"]]
    looked_at = searched(index, args.folder, args.cloud_km2, args.glint_deg)
    # What the cloud map shows on a sea in glint is mostly the glint: such a day is listed
    # as in glint, whatever its clouds.
    glinting = [r for r in looked_at if r.pop("in_glint")]
    cloudy = [r for r in looked_at if r.pop("cloudy") and r not in glinting]
    clouds = f"more than one scattered cloud to {args.cloud_km2:g} km² of open sea"
    glint = f"in sun glint, with a glint angle under {args.glint_deg:g}°"
    by_radar = index.get("sensor") == RADAR
    if by_radar:
        print(
            f"{len(index['days'])} radar passes, {len(rows)} counted, {len(left_out)} left out "
            f"(under {COVERED:.0%} of the open sea shown)"
        )
    else:
        print(
            f"{len(index['days'])} passes, {len(rows)} counted, {len(left_out)} left out "
            f"(under {CLEAR:.0%} of the open sea clear)"
            + (f", {len(glinting)} left out ({glint})" if args.glint_deg else "")
            + (f", {len(cloudy)} left out ({clouds})" if args.cloud_km2 else "")
        )
    middle = limit = low = None
    others: list[tuple[float, float]] = []
    if args.usual:
        usual = [r["count"] for r in rows if args.usual[0] <= r["day"] <= args.usual[1]]
        if not usual:
            sys.exit(f"no counted day from {args.usual[0]} to {args.usual[1]}")
        middle, limit = usual_limit(usual)
        low = 2 * middle - limit if args.low else None  # as far under the median as over it
        print(
            f"usual, on {len(usual)} days from {args.usual[0]} to {args.usual[1]}: median "
            f"{middle:g}; a month is unusual with a median above {limit:.1f}"
            + (f" or under {low:.1f}" if args.low else "")
        )
        others = without_some(usual)
        say_span(others, args.low)
    months = by_month(rows, limit, low)
    mark_turning(months, others, args.low)
    print("month    days  median")
    for m in months:
        what = "  unusual" if m["unusual"] else "  unusually low" if m.get("low") else ""
        print(f"{m['month']}  {m['days']:4d}  {m['median']:6.1f}{what}" + "  (turns)" * m["turns"])
    long = long_report(rows, args.usual_long or args.usual) if rows and "long" in rows[0] else None
    if args.days and by_radar:
        print("day         pass        detections  large  fixed  count")
        for r in rows:
            print(
                f"{r['day']}  {r['orbit']:10}  {r['detections']:10d}  "
                f"{r['large']:5d}  {r['fixed']:5d}  {r['count']:5d}"
            )
    elif args.days:
        print("day         clear  clouds  detections  large  fixed  count" + "  long" * bool(long))
        for r in rows:
            clouds = r.get("scattered", "")  # not there in a window fetched before
            print(
                f"{r['day']}  {r['clear']:5.0%}  {clouds:>6}  {r['detections']:10d}  "
                f"{r['large']:5d}  {r['fixed']:5d}  {r['count']:5d}"
                + (f"  {r['long']:4d}" if long else "")
            )
    result = {"length_m": args.length, "usual": args.usual, "usual_median": middle}
    if by_radar:
        result = {"sensor": RADAR} | result
    result |= {"limit": limit, "limit_span": limit_span(others), "months": months}
    result |= {"days": rows, "left_out": left_out}
    result |= {"cloud_km2": args.cloud_km2, "scattered_clouds": cloudy}
    result |= {"glint_deg": args.glint_deg, "in_glint": glinting}
    if args.low:
        result["low_limit"] = low
    if long:
        result["long"] = long
    (args.folder / "counts.json").write_text(json.dumps(result, indent=1))


def long_report(rows: list[dict], usual: list[str] | None) -> dict:
    """Print the long ships of each month, by the rule the count has, and return what
    counts.json keeps of them."""
    middle = limit = None
    others: list[tuple[float, float]] = []
    print(f"long ships: shapes of {LONG_M[0]:g} to {LONG_M[1]:g} m without a wake")
    if usual:
        days = [r["long"] for r in rows if usual[0] <= r["day"] <= usual[1]]
        if not days:
            sys.exit(f"no counted day from {usual[0]} to {usual[1]}")
        middle, limit = usual_limit(days)
        print(
            f"usual, on {len(days)} days from {usual[0]} to {usual[1]}: median {middle:g}; "
            f"a month is unusual with a median above {limit:.1f}"
        )
        others = without_some(days)
        say_span(others)
    months = by_month(rows, limit, of="long")
    mark_turning(months, others)
    print("month    days  median")
    for m in months:
        what = "  unusual" * m["unusual"] + "  (turns)" * m["turns"]
        print(f"{m['month']}  {m['days']:4d}  {m['median']:6.1f}{what}")
    shape = {"from_m": LONG_M[0], "to_m": LONG_M[1], "wake_m": WAKE_M}
    shape |= {"usual": usual, "usual_median": middle, "limit": limit}
    return shape | {"limit_span": limit_span(others), "months": months}


# --- against ship reports -------------------------------------------------------------


def check_days(rows: list[dict], most: int = CHECK_DAYS) -> list[str]:
    """The days to compare with ship reports: of the counted days in order of count (the
    earlier first among equals), ``most`` evenly spread from the lowest to the highest."""
    ordered = sorted(rows, key=lambda row: (row["count"], row["day"]))
    if len(ordered) <= most:
        return [row["day"] for row in ordered]
    places = {round(i * (len(ordered) - 1) / (most - 1)) for i in range(most)}
    return [ordered[place]["day"] for place in sorted(places)]


def layers_of(day: str, bbox: list[float], grid, bands: tuple[str, ...]) -> tuple[list, list]:
    """The products of a day's pass and their ``bands``, read again: the series keeps no
    image."""
    import rasterio

    tiles, _ = passes(day, day, bbox)[day]
    zone, crs, transform, shape = grid
    with rasterio.Env(**HTTP_OPTIONS):
        layers = read_layers(tiles, bands, zone, crs, transform, shape)
    return sorted(t["id"] for t in tiles.values()), layers


def glint_on(day: str, bbox: list[float], grid) -> float:
    """A day's glint angle at the window's middle, from its tiles' metadata read again."""
    return glint_of(passes(day, day, bbox)[day][0], grid)


def clear_of(day: str, bbox: list[float], grid) -> np.ndarray:
    """A day's cloud mask, read again."""
    return clear_mask(layers_of(day, bbox, grid, ("SCL",))[1][0])


def reporting(out: Path, row: dict, archive: Path, index: dict) -> list[dict]:
    """The ships that reported by AIS in the window when the pass of ``row`` saw it, each
    with its ``x`` and ``y`` in the window and whether that is on the clear open sea
    (``sea``), where the detector looks; for a radar pass, on the open sea. Their reports
    around the pass are kept in ``out``/ais/<day>."""
    folder = out / "ais" / row["day"]
    folder.mkdir(parents=True, exist_ok=True)
    bbox = index["bbox"]
    scene = {"start": row["seen"][0], "end": row["seen"][1]}
    scene["orbit_state"] = row.get("orbit", "descending")  # Sentinel-2 always goes south
    scene |= {"bbox": bbox, "item_bbox": row.get("item_bbox", bbox)}
    (folder / "scene.json").write_text(json.dumps(scene))
    extract_ais(archive, [folder])
    return placed(out, row, index)


def reports_at_pass(folder: Path) -> int:
    """How many of a checked day's kept reports were sent when the satellite passed, within
    ``AIS_WINDOW`` of it. With none, the day's file has a gap there: the ships are placed
    from reports up to two hours off, which says where those lying still were and too
    little of the others."""
    import csv

    scene = json.loads((folder / "scene.json").read_text())
    first, last = _time(scene["start"]) - AIS_WINDOW, _time(scene["end"]) + AIS_WINDOW
    with (folder / "ais.csv").open(newline="") as rows:
        return sum(first <= _time(row["time"]) <= last for row in csv.DictReader(rows))


def placed(out: Path, row: dict, index: dict) -> list[dict]:
    """The ships of `reporting`, from the reports kept of a day checked before."""
    from rasterio.transform import rowcol
    from rasterio.warp import transform as to_grid

    folder, bbox = out / "ais" / row["day"], index["bbox"]
    grid = window_grid(bbox)
    _, crs, transform, shape = grid
    sea = open_sea(np.load(out / "water.npy"), COAST_M)
    if index.get("sensor") != RADAR:  # radar looks through the clouds
        sea &= clear_sky(clear_of(row["day"], bbox, grid))
    ships = ships_at_pass(folder)
    east, north = to_grid("EPSG:4326", crs, [s["lon"] for s in ships], [s["lat"] for s in ships])
    ys, xs = rowcol(transform, east, north, op=lambda v: v)
    there = []
    for ship, x, y in zip(ships, xs, ys, strict=True):
        if 0 <= x < shape[1] and 0 <= y < shape[0]:
            there.append(ship | {"x": float(x), "y": float(y), "sea": bool(sea[int(y), int(x)])})
    return there


def compare(marks: np.ndarray, ships: list[dict], length_m: float = LENGTH_M) -> dict:
    """A day's counted detections against the ships reporting in the window: how many ships
    of ``length_m`` and more reported on the clear open sea, how many of them have a detection
    within ``TWICE_M``, and how many detections lie that close to a ship. For that last, ships
    off the clear open sea count too: a long ship's antenna can lie on the other side of its
    edge.

    A ship reports where its antenna is, which on a long ship can be near either end, and
    the middle of a detection on it then lies up to three quarters of its length away, along
    the ship. The two figures ``ALONG`` take such a detection as the ship's too: farther than
    ``TWICE_M`` and within ``REACH`` of the ship's length, where it lies within ``AXIS_DEG``
    of the heading the ship reports or of the opposite. A ship that reports no heading, or
    whose place is its middle already, keeps ``TWICE_M``, and so do the other figures."""
    places = np.array([[s["x"], s["y"]] for s in ships], float).reshape(-1, 2)
    lengths = np.array([s["length"] for s in ships], float)
    large_ship = lengths >= length_m
    sea = np.array([s["sea"] for s in ships], bool)
    east, south = (marks[:, None, :] - places[None, :, :]).transpose(2, 0, 1)
    apart = np.hypot(east, south) * PIXEL_M
    near = apart <= TWICE_M
    # The window's grid north stands in for north: the two are about a degree apart.
    headings = np.array([np.nan if s["at_centre"] else s["heading"] for s in ships], float)
    turn = np.abs((np.degrees(np.arctan2(east, -south)) - headings + 180) % 360 - 180)
    on_axis = np.minimum(turn, 180 - turn) <= AXIS_DEG  # never with a heading that is NaN
    reached = near | (on_axis & (apart <= REACH * np.nan_to_num(lengths)))
    return {
        "count": len(marks),
        "reported": int((large_ship & sea).sum()),
        "reported_counted": int(near[:, large_ship & sea].any(axis=0).sum()),
        "reported_counted_along": int(reached[:, large_ship & sea].any(axis=0).sum()),
        "on_large_ship": int(near[:, large_ship].any(axis=1).sum()),
        "on_any_ship": int(near.any(axis=1).sum()),
        "on_any_ship_along": int(reached.any(axis=1).sum()),
        "ships": int(sea.sum()),
        "of_unknown_length": int((np.isnan(lengths) & sea).sum()),
    }


def estimated(found: list[dict], ships: list[dict], length_m: float = LENGTH_M) -> list[list]:
    """For each ship of ``length_m`` and more that reports on the clear open sea and has one
    of the detections ``found`` within ``TWICE_M``: the length it reports and the longest
    length estimated there, in meters."""
    places = np.array([[d["x"], d["y"]] for d in found], float).reshape(-1, 2)
    lengths = np.array([d["length_m"] for d in found], float)
    pairs = []
    for ship in ships:
        if ship["sea"] and ship["length"] >= length_m:
            near = np.hypot(*(places - [ship["x"], ship["y"]]).T) * PIXEL_M <= TWICE_M
            if near.any():
                pairs.append([float(ship["length"]), round(float(lengths[near].max()), 1)])
    return pairs


def compare_long(marks: np.ndarray, ships: list[dict], size: list[int]) -> dict:
    """A day's long ships by their shapes against the ships of ``LONG_SHIP_M`` and more
    reporting on the clear open sea, where a whole long ship fits into the window of
    ``size``, as the shapes are counted: how many those are, how many of them have a long
    shape within ``TWICE_M``, and how many long shapes lie that close to a ship that long,
    or to any reporting ship."""
    places = np.array([[s["x"], s["y"]] for s in ships], float).reshape(-1, 2)
    long = np.array([s["length"] for s in ships], float) >= LONG_SHIP_M
    sea = np.array([s["sea"] for s in ships], bool) & whole_inside(places, size)
    apart = np.hypot(*(marks[:, None, :] - places[None, :, :]).transpose(2, 0, 1)) * PIXEL_M
    near = apart <= TWICE_M
    return {
        "long": len(marks),
        "reported_long": int((long & sea).sum()),
        "reported_long_marked": int(near[:, long & sea].any(axis=0).sum()),
        "long_on_long_ship": int(near[:, long].any(axis=1).sum()),
        "long_on_any_ship": int(near.any(axis=1).sum()),
    }


def kept_lengths(out: Path) -> dict[str, float]:
    """The length of each ship that reports one on a day whose ship reports are kept, or
    whose length a check before took from another day's file (ais/lengths.json)."""
    import csv

    looked_up = out / "ais" / "lengths.json"
    lengths = json.loads(looked_up.read_text()) if looked_up.exists() else {}
    for file in sorted((out / "ais").glob("*/ais.csv")):
        with file.open(newline="") as rows:
            for row in csv.DictReader(rows):
                if float(row["length"] or 0) > 0:  # not one that is missing or not a number
                    lengths[row["mmsi"]] = float(row["length"])
    return lengths


def by_length(pairs: list[list], edges: tuple = LENGTH_EDGES_M) -> list[tuple]:
    """Reported and estimated lengths by class of reported length: ``(from, to, ships,
    median estimate)`` for each class that has a ship."""
    reported, found = np.array(pairs, float).reshape(-1, 2).T
    table = []
    for low, high in itertools.pairwise((LENGTH_M, *edges, np.inf)):
        inside = (reported >= low) & (reported < high)
        if inside.any():
            table.append((low, high, int(inside.sum()), float(np.median(found[inside]))))
    return table


def with_lengths(ships: list[dict], known: dict[str, float]) -> list[dict]:
    """``ships``, those that report no length with the one ``known`` of them, by MMSI."""
    return [
        s | {"length": known[s["mmsi"]]} if np.isnan(s["length"]) and s["mmsi"] in known else s
        for s in ships
    ]


def check_long(out: Path, day: str, long: np.ndarray, ships: list[dict], index: dict) -> dict:
    """What `check` keeps of a day's long ships: `compare_long`, and for each reporting ship
    of the counted length with a detection within ``TWICE_M`` the length it reports and the
    longest measured there (``measured``)."""
    report = json.loads((out / "reports" / f"{day}.json").read_text())
    shapes = shapes_of(out, day)
    found = [s for _, s in with_shapes(report, shapes, index["threshold"]) if s["length_m"]]
    return compare_long(long, ships, index["size"]) | {"measured": estimated(found, ships)}


def print_lengths(results: list[dict], of: str, name: str) -> None:
    lengths = [pair for r in results for pair in r.get(of, [])]
    if lengths:
        print(f"reported length  ships  {name} length, median")
        for low, high, ships, median in by_length(lengths):
            span = f"{low:g} to {high:g} m" if np.isfinite(high) else f"{low:g} m and more"
            print(f"{span:15s}  {ships:5d}  {median:7.0f} m")


def check(args) -> None:
    from scipy.stats import spearmanr

    index = json.loads((args.folder / "days.json").read_text())
    rows, kept, long = counted(args.folder, args.length, args.cloud_km2, args.glint_deg)
    if not args.archives and not args.kept:
        for day in check_days(rows):
            count = next(row["count"] for row in rows if row["day"] == day)
            print(f"{day}  count {count}")
        return
    saved = args.folder / "check.json"
    results = {r["day"]: r for r in (json.loads(saved.read_text()) if saved.exists() else [])}
    marks = {row["day"]: (row, points) for row, points in zip(rows, kept, strict=True)}
    long = dict(zip(marks, long, strict=True)) if long else {}

    # Days checked by another rule for scattered clouds are counted otherwise: not mixed.
    # Nor is a day of the window that the present rules leave out, as one in sun glint.
    left_out = {row["day"] for row in index["days"]} - set(marks)

    def same(r: dict) -> bool:
        return r.get("cloud_km2", SEA_KM2_A_CLOUD) == args.cloud_km2 and r["day"] not in left_out

    if args.kept:
        lengths = kept_lengths(args.folder)
        looked_up = args.folder / "ais" / "lengths.json"
        looked_up = json.loads(looked_up.read_text()) if looked_up.exists() else {}
        for day in [d for d, r in results.items() if same(r) and d in marks]:
            ships = placed(args.folder, marks[day][0], index)
            if ALONG[0] not in results[day]:  # a day checked before these figures were made
                # They are shares of the ships the check counted then. Other kept days may
                # have told more lengths since: taken with the lengths that give its figures.
                for known in (lengths, looked_up, {}):
                    again = compare(marks[day][1], with_lengths(ships, known), args.length)
                    if all(v == results[day][k] for k, v in again.items() if k not in ALONG):
                        results[day] |= {key: again[key] for key in ALONG}
                        break
                else:
                    print(f"{day}: other lengths are known now; no figures along a ship")
            ships = with_lengths(ships, lengths)
            if long:
                results[day] |= check_long(args.folder, day, long[day], ships, index)
    files = {"-".join(re.findall(r"\d+", a.stem)[:3]): a for a in args.archives}
    for day, archive in files.items():
        if day not in marks:
            sys.exit(f"{archive.name}: {day} is not a counted day of {args.folder}")
    there = {d: reporting(args.folder, marks[d][0], a, index) for d, a in files.items()}
    # A ship without a length in its day's file takes the one it reports in another.
    unknown = {s["mmsi"] for ships in there.values() for s in ships if np.isnan(s["length"])}
    elsewhere: dict[str, float] = {}
    for archive in args.archives if unknown else []:
        elsewhere |= lengths_in(archive, unknown)
    if elsewhere:  # kept, so that the check can be made again without the files
        looked_up = args.folder / "ais" / "lengths.json"
        before = json.loads(looked_up.read_text()) if looked_up.exists() else {}
        looked_up.write_text(json.dumps(before | elsewhere))
    for day, ships in there.items():
        # A gap in the file, not an empty sea: no ship at all, or none reporting at the pass.
        if not ships or not reports_at_pass(args.folder / "ais" / day):
            print(f"{day}: no ship reported in the window around the pass; left out")
            results.pop(day, None)
            continue
        looked_up = [s for s in ships if np.isnan(s["length"]) and s["mmsi"] in elsewhere]
        for ship in looked_up:
            ship["length"] = elsewhere[ship["mmsi"]]
        results[day] = {"day": day} | compare(marks[day][1], ships, args.length)
        results[day]["lengths_from_another_file"] = len(looked_up)
        found = json.loads((args.folder / "reports" / f"{day}.json").read_text())["detections"]
        found = [d for d in found if d["score"] >= index["threshold"]]
        if index.get("sensor") != RADAR:
            results[day] |= {"cloud_km2": args.cloud_km2, "glint_deg": args.glint_deg}
        results[day]["lengths"] = estimated(found, ships)
        if long:
            results[day] |= check_long(args.folder, day, long[day], ships, index)
    saved.write_text(json.dumps([results[d] for d in sorted(results)], indent=1))
    print(
        "day         count  reported  of them counted  count on a large ship  on any ship  unknown"
    )
    for day in sorted(results):
        r = results[day]
        print(
            f"{day}  {r['count']:5d}  {r['reported']:8d}  {r['reported_counted']:15d}  "
            f"{r['on_large_ship']:21d}  {r['on_any_ship']:11d}  {r['of_unknown_length']:7d}"
        )
    alike = [r for r in results.values() if same(r)]
    if len(alike) >= 3:
        pairs = [(r["count"], r["reported"]) for r in alike]
        rank = spearmanr(*zip(*pairs, strict=True)).statistic
        print(f"rank correlation of count and reported ships over {len(pairs)} days: {rank:.2f}")
    along = [r for r in results.values() if ALONG[0] in r]
    if along:  # a day checked before these figures were made has none: --kept adds them
        total = {key: sum(r[key] for r in along) for key in ("count", "reported", *ALONG)}
        print(
            f"along a long ship too, within {REACH:g} of its length: {total[ALONG[0]]} of "
            f"{total['reported']} reported ships counted, {total[ALONG[1]]} of "
            f"{total['count']} counted on any ship, over {len(along)} days"
        )
    print_lengths(list(results.values()), "lengths", "estimated")
    with_long = [results[day] for day in sorted(results) if "long" in results[day]]
    if with_long:
        print(
            f"day         long  reported, {LONG_SHIP_M:g} m and more  of them marked  "
            "long on such a ship  on any ship"
        )
    for r in with_long:
        print(
            f"{r['day']}  {r['long']:4d}  {r['reported_long']:24d}  "
            f"{r['reported_long_marked']:14d}  {r['long_on_long_ship']:19d}  "
            f"{r['long_on_any_ship']:11d}"
        )
    alike = [r for r in with_long if same(r)]
    if len(alike) >= 3:
        pairs = [(r["long"], r["reported_long"]) for r in alike]
        rank = spearmanr(*zip(*pairs, strict=True)).statistic
        print(
            f"rank correlation of long and reported long ships over {len(pairs)} days: {rank:.2f}"
        )
    print_lengths(with_long, "measured", "measured")


def portable(report: dict, day: str) -> dict:
    """A report without this computer's paths: its scene named by the day, its model by the
    place it has in the repository."""
    report = json.loads(json.dumps(report))
    report["provenance"]["scene"]["path"] = f"scenes/{day}"
    model = report["provenance"]["model"]
    kind = "radar" if report["provenance"].get("kind") == "radar" else "sentinel2"
    model["path"] = f"models/{kind}/{Path(model['path']).name}"
    return report


RADAR_CARD = """
## Radar passes

The folders under `radar/` hold the same for Sentinel-1 radar passes, searched with the
repository's radar ship detector: {reports} reports with {detections:,} detections at its
threshold of {threshold:g}. Clouds and sun glint don't hide ships from radar, so every pass that
shows at least {covered:.0%} of the window's open sea in one image is searched and counted, and
the two rules above play no part. Fixed places are looked for among the passes of one
direction: a tall structure leans toward the radar, and passes going north and south put it
some 100 m apart. A place can be in both: the counts are made the same way, but by another
detector at another hour, and the two are not at the same level. Compare each with its own
usual days.

The radar count runs higher than the ships there. On 24 passes over San Pedro Bay it is
1,124 where 928 ships of 100 m and more reported their position: 6 to 64% more on a pass. 94%
of those ships have a counted detection within 200 m, and 89% of the counted detections
lie that close to a reporting ship of any length. A long ship reports where its antenna is,
which can be farther than that from the middle of its detection. Taking a detection along
the ship's heading as the ship's too, up to three quarters of its length away, 96% of the
ships have one and 92% of the detections lie on a reporting ship, on the 22 passes whose
check has those figures. The surplus is second detections on long ships, ships that report
a shorter length or none, ships under way, which radar shows beside their place, and ships
that don't report: of 17 detections with no reporting ship near that were looked at in the
radar images, 14 are vessels. On six of the days Sentinel-2 passed too, and it counts 266
where 242 reported. At Suez no ship reports check the count, and radar counts a median of
15 more than Sentinel-2 there. Most of that is likely the hour: half of radar's unmatched
ships lie at waiting places that fill before a convoy, and on the one day no convoy had
left, Sentinel-2 finds ships at three in four of them.

- `days.json` has `sensor` (`sentinel-1`) and, for each pass, the share of the open sea it
  shows (`shown`), whether the satellite was going north or south (`orbit`) and the box of the
  whole image (`item_bbox`), in place of `clear`, `scattered` and `glint`.
- `reports/<day>.json` is the report of `groundtruth radar`.
- There are no shapes, and so no count of long ships.
- `check.json`, where a place has one, compares a pass with the ships that reported on the
  open sea when the radar saw it.

To repeat a pass, `scripts/ship_counts.py radar <day> <day> --bbox <west> <south> <east> <north>
--out <folder> --keep` reads it again and keeps the image in `<folder>/scenes/<day>`, which
`groundtruth verify` takes with the report.
"""


def dataset(folders: list[Path], out: Path) -> dict:
    """Write the reports, passes and counts of the `fetch` folders, and a card that counts
    what is in them, into ``out``; returns the card's numbers. A `radar` folder goes under
    ``out``/radar, since a place can have both, and the card says what differs."""
    if out.exists() and not (out / MARKER).exists() and any(out.iterdir()):
        sys.exit(f"{out} was not made by this script: not replacing it")
    places = []
    for folder in folders:
        if not (folder / "counts.json").exists():
            sys.exit(f"{folder} has no counts.json: run `report` on it first")
        index = json.loads((folder / "days.json").read_text())
        searched = [row["day"] for row in index["days"] if row["counted"]]
        counted = json.loads((folder / "counts.json").read_text())["days"]
        places.append((folder, index, searched, len(counted)))
    places.sort(key=lambda place: place[1].get("sensor") == RADAR)  # Sentinel-2's first
    if places[0][1].get("sensor") == RADAR:
        sys.exit("the dataset holds radar passes beside Sentinel-2 days: name a `fetch` folder too")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / MARKER).write_text("")
    rows, days = [], []
    numbers = {"reports": 0, "detections": 0}
    by_radar = {"reports": 0, "detections": 0}
    for folder, index, searched, counted in places:
        radar = index.get("sensor") == RADAR
        name = f"radar/{folder.name}" if radar else folder.name
        (out / name / "reports").mkdir(parents=True)
        for file in ("days.json", "counts.json", "check.json"):
            if file != "check.json" or (folder / file).exists():
                shutil.copy(folder / file, out / name / file)
        here = 0
        for day in searched:
            report = json.loads((folder / "reports" / f"{day}.json").read_text())
            here += sum(d["score"] >= index["threshold"] for d in report["detections"])
            text = json.dumps(portable(report, day), indent=1)
            (out / name / "reports" / f"{day}.json").write_text(text)
            if (folder / "shapes" / f"{day}.json").exists():
                (out / name / "shapes").mkdir(exist_ok=True)
                shutil.copy(folder / "shapes" / f"{day}.json", out / name / "shapes")
        every = [row["day"] for row in index["days"]]
        box = ", ".join(f"{v:g}" for v in index["bbox"])
        rows.append(
            f"| `{name}` | {box} | {every[0]} to {every[-1]} | {len(every)} | "
            f"{len(searched)} | {counted} | {here:,} |"
        )
        sums = by_radar if radar else numbers
        sums["reports"] += len(searched)
        sums["detections"] += here
        days += every
    index = places[0][1]
    years = sorted({day[:4] for day in days})
    radar_card = ""
    if by_radar["reports"]:
        threshold = next(i["threshold"] for _, i, _, _ in places if i.get("sensor") == RADAR)
        radar_card = RADAR_CARD.format(**by_radar, threshold=threshold, covered=COVERED)
    card = CARD.format(
        **numbers,
        radar=radar_card,
        places="\n".join(rows),
        floor=index["floor"],
        threshold=index["threshold"],
        length=LENGTH_M,
        twice=TWICE_M,
        reach=REACH,
        axis=AXIS_DEG,
        fixed=FIXED_M,
        share=FIXED_SHARE,
        clear=CLEAR,
        sea=SEA_KM2_A_CLOUD,
        glint=GLINT_DEG,
        cloud=CLOUD_PX * PIXEL_M**2 / 1e6,
        long_ship=LONG_SHIP_M,
        long_from=LONG_M[0],
        long_to=LONG_M[1],
        wake=WAKE_M,
        edge=EDGE_M,
        sigmas=SHAPE_SIGMAS,
        years=years[0] if len(years) == 1 else f"{years[0]} to {years[-1]}",
    )
    (out / "README.md").write_text(card)
    return numbers | {"radar_reports": by_radar["reports"]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="search every clear pass over a window")
    get.add_argument("start", help="first day, as 2019-07-01")
    get.add_argument("end", help="last day")
    get.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    get.add_argument("--out", type=Path, required=True)
    get.add_argument("--clear", type=float, default=CLEAR, help="share of the open sea to be clear")
    get.add_argument("--most", type=int, help="look at no more passes than this in one run")
    get.add_argument("--keep", action="store_true", help="keep the images")
    get.add_argument("--floor", type=float, default=FLOOR, help="lowest score the reports keep")
    get.add_argument("--model", type=Path, default=MODEL)
    get.add_argument("--binary", type=Path, default=BINARY)
    by_radar = commands.add_parser("radar", help="search every radar pass over a window")
    by_radar.add_argument("start", help="first day, as 2020-10-01")
    by_radar.add_argument("end", help="last day")
    window = {"type": float, "nargs": 4, "required": True, "metavar": ("W", "S", "E", "N")}
    by_radar.add_argument("--bbox", **window)
    by_radar.add_argument("--out", type=Path, required=True)
    by_radar.add_argument("--most", type=int, help="look at no more passes than this in one run")
    by_radar.add_argument("--keep", action="store_true", help="keep the images")
    by_radar.add_argument(
        "--floor", type=float, default=FLOOR, help="lowest score the reports keep"
    )
    by_radar.add_argument("--model", type=Path, default=RADAR_MODEL)
    by_radar.add_argument("--binary", type=Path, default=BINARY)
    show = commands.add_parser("report", help="the counts of a fetched window")
    show.add_argument("folder", type=Path)
    show.add_argument("--length", type=float, default=LENGTH_M, help="shortest length counted, m")
    show.add_argument("--usual", nargs=2, metavar=("FROM", "TO"), help="the days that are usual")
    show.add_argument("--low", action="store_true", help="mark months far under the usual too")
    usual_long = "the days that are usual for the long ships, if other than --usual"
    show.add_argument("--usual-long", nargs=2, metavar=("FROM", "TO"), help=usual_long)
    show.add_argument("--days", action="store_true", help="list each day too")
    clouds = "open sea to one scattered cloud, km²; with 0 every searched day is counted"
    show.add_argument("--cloud-km2", type=float, default=SEA_KM2_A_CLOUD, help=clouds)
    glint = "smallest glint angle counted, degrees; with 0 no pass is left out as in sun glint"
    show.add_argument("--glint-deg", type=float, default=GLINT_DEG, help=glint)
    test = commands.add_parser("check", help="compare counted days with ship reports")
    test.add_argument("folder", type=Path)
    test.add_argument("archives", type=Path, nargs="*", help="AIS files, each of a counted day")
    test.add_argument("--length", type=float, default=LENGTH_M, help="shortest length counted, m")
    test.add_argument("--cloud-km2", type=float, default=SEA_KM2_A_CLOUD, help=clouds)
    test.add_argument("--glint-deg", type=float, default=GLINT_DEG, help=glint)
    again = "compare the days checked before again, from their kept ship reports: the long "
    again += "ships, and the reach along a long ship where a day has none yet"
    test.add_argument("--kept", action="store_true", help=again)
    share = commands.add_parser("dataset", help="reports and counts as a dataset to publish")
    share.add_argument("folders", type=Path, nargs="+", help="`fetch` folders with their counts")
    share.add_argument("--out", type=Path, default=ROOT / "dist" / "ship-counts")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args)
    elif args.command == "radar":
        radar(args)
    elif args.command == "report":
        report(args)
    elif args.command == "check":
        check(args)
    else:
        numbers = dataset(args.folders, args.out)
        also = f", and {numbers['radar_reports']} radar reports" * bool(numbers["radar_reports"])
        print(
            f"{args.out}: {numbers['reports']} reports, {numbers['detections']:,} detections{also}"
        )


if __name__ == "__main__":
    main()

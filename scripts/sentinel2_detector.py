"""Train a ship detector for Sentinel-2 images on the ships' own position reports.

As for radar (scripts/sentinel1_detector.py), no one labels the images: the ships reporting
by AIS are the labels, each at the bright spot where its reports put it. Many other things on
the sea are bright too, so every other bright area is sorted by rule:

- no ship, for the network to learn to leave out: clouds, surf and sandbars (large, or part of
  something large), foam and waves (many close together), and spots that are bright in the same
  place on other days, such as turbines and buoys;
- counted little, as it may be a boat without AIS: a small spot on its own.

A reporting ship that doesn't show, or is under a cloud, is left out of the training. The
cloud map that comes with the images takes many bright ships for small clouds, so its small
patches count as clear.

    S2="uv run --group sentinel1 python scripts/sentinel2_detector.py"
    $S2 prepare data/sentinel2/train/* data/sentinel2/val/*
    $S2 train --train data/sentinel2/train --val data/sentinel2/val
    $S2 evaluate data/sentinel2/test --tune data/sentinel2/train
    $S2 reports data/sentinel2/test/*
    $S2 export                       # models/sentinel2/ships.onnx for `groundtruth optical`

Before testing in a new sea, `reports` checks that its position reports are complete: it finds
the large ships that show in the images by their shape alone, with no network, and counts how
many have a report. A network can't be blamed for finding ships that the reports leave out.

Scenes are folders made by sentinel2_ais.py's `scene` and sentinel1_ais.py's `ais` commands.
`evaluate` counts as for radar: reporting ships on the clear open sea found within 200 m, and
detections without a reporting ship per 1,000 km2. The baseline takes every connected area
brighter than the sea by a threshold as one ship, unless it is too large or too crowded;
these two limits are chosen on the scenes of ``--tune``. Networks and baseline are compared at
the same number of detections without a reporting ship.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
from sentinel1_ais import COAST_M, TOLERANCE_M, close_pairs, open_sea  # noqa: E402
from sentinel1_detector import (  # noqa: E402
    CREDITS,
    CROP,
    Scenes,
    _near,
    at_threshold,
    detect,
    export,
    length_error,
    train,
)
from sentinel2_ais import (  # noqa: E402
    BANDS,
    BLOCK,
    PIXEL_M,
    bright_spots,
    brightness,
    read_scene,
    sea_level,
)
from xview3 import stored_threshold  # noqa: E402

MODEL = ROOT / "models" / "sentinel2" / "ships.pt"
ABOUT = {
    "kind": "optical-detector",
    "task": "optical ships",
    "input": {
        "name": "scene",
        "channels": list(BANDS),
        "unit": "asinh of the digital number above the sea around it / 100",
    },
    "credits": ["Contains modified Copernicus Sentinel data 2026", *CREDITS[1:]],
}
SCALE = 100.0  # digital numbers; the sea's own noise is some 30
CLOUD_PX = 400  # a smaller patch of the cloud map may be a ship: 400 pixels are 0.04 km2
FLOOR = 10.0  # standard deviations above the sea: the faintest spot looked at
SHIP_M = 100.0  # a ship's spot is at most this far from where its reports put it
BOAT_PX = 150  # a spot larger than this, wake included, is no boat without AIS
CROWD_PX = 50  # spots this close together are waves or foam,
CROWD = 5  # if there are this many others
FIXED_PX = 3  # a fixed object's spot lies in the same place each day
FIXED_SHARE = 1 / 3
LEVELS = np.round(10 * 1.2 ** np.arange(21), 1)  # the baseline's thresholds, 10 to 383
LARGEST = (None, 400, 150)  # pixels; the limits the baseline can choose from
CROWDS = (None, 5, 2)
DOUBT = 0.25  # the weight in training of a small spot on its own, which may be a boat
HULL_M = (100.0, 420.0)  # how long and
BEAM_M = (15.0, 60.0)  # how wide a shape is that `reports` takes for a large ship;
OFF_AXIS_M = 30.0  # none of it is farther from its axis,
WAKE_M = 60.0  # its wake is no longer, as a fast boat's wake looks like a hull,
HULL_SIGMAS = 60.0  # and it is at least this bright
COMPLETE = 0.85  # a sea's reports will do for a test if this share of the shapes has one,
ENOUGH = 30  # of at least this many
SPREAD = 1 / 3  # how uncertain a ship's middle is, as a share of its length


# --- the sea and the network's input ------------------------------------------------------


def clear_sky(clear: np.ndarray) -> np.ndarray:
    """The cloud map's clear pixels, and its patches of at most ``CLOUD_PX`` of anything
    else: a bright ship with its wake is often taken for a cloud."""
    from scipy import ndimage

    patches, _ = ndimage.label(clear == 0, np.ones((3, 3)))
    size = np.bincount(patches.ravel())
    size[0] = 0
    return size[patches] <= CLOUD_PX


def scale(image: np.ndarray, sea: np.ndarray) -> np.ndarray:
    """The network's input ``(4, H, W)`` float16: how far each band is above the sea around it,
    linear near the sea's level and logarithmic far from it, so that both a faint boat and a
    white hull fit. The sea's level changes between days and, by a step, between tiles."""
    out = np.empty(image.shape, np.float16)
    for k, band in enumerate(image):
        level, _ = sea_level(band, sea)
        middle = float(np.median(band[sea])) if sea.any() else 0.0
        level = np.where(np.isfinite(level), level, middle)
        difference = band.astype(np.float32) - _smooth(level, band.shape)
        out[k] = np.where(band > 0, np.arcsinh(difference / SCALE), -5.0)
    return out


def _smooth(blocks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A value per block, interpolated between the blocks' middles."""
    rows, cols = ((np.arange(n) + 0.5) / BLOCK - 0.5 for n in shape)
    r0, c0 = (
        np.clip(np.floor(v).astype(int), 0, n - 2)
        for v, n in zip((rows, cols), blocks.shape, strict=True)
    )
    fr = np.clip(rows - r0, 0, 1)[:, None].astype(np.float32)
    fc = np.clip(cols - c0, 0, 1)[None, :].astype(np.float32)
    blocks = blocks.astype(np.float32)
    down = blocks[r0] * (1 - fr) + blocks[r0 + 1] * fr
    return down[:, c0] * (1 - fc) + down[:, c0 + 1] * fc


def read_image(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A scene's bands, its open sea, and which of it is clear."""
    import rasterio

    read = lambda name: rasterio.open(folder / name).read()  # noqa: E731
    image = read("image.tif")
    water = open_sea(read("water.tif")[0], COAST_M) & (image > 0).all(0)
    return image, water, water & clear_sky(read("clear.tif")[0])


def load(folder: Path):
    """What ``read_image`` gives, the reporting ships, and their places ``(N, 2)``, row and
    column."""
    _, _, ships, places = read_scene(folder)
    return *read_image(folder), ships, places


def _at(mask: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The mask's value at each place, False outside it."""
    r, c = np.floor(places).astype(int).reshape(-1, 2).T
    inside = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
    out = np.zeros(len(r), bool)
    out[inside] = mask[r[inside], c[inside]]
    return out


# --- labels --------------------------------------------------------------------------------


def spot(sigmas: np.ndarray, place: np.ndarray, share: float) -> np.ndarray:
    """The pixels ``(N, 2)`` joined to the one at ``place`` that are at least ``share`` as
    bright, within 40 pixels."""
    from scipy import ndimage

    r, c = int(place[0]), int(place[1])
    r0, c0 = max(r - 40, 0), max(c - 40, 0)
    window = sigmas[r0 : r + 41, c0 : c + 41]
    areas, _ = ndimage.label(window >= share * sigmas[r, c], np.ones((3, 3)))
    return np.argwhere(areas == areas[r - r0, c - c0]) + np.array([r0, c0])


def label(sigmas: np.ndarray, spots: np.ndarray, places: np.ndarray, elsewhere: list) -> dict:
    """Which of the bright ``spots`` are ships, and which may be: ``ships`` ``(N, 3)``, the
    middle of each ship and the index of its place in ``places``; ``ignore`` ``(M, 2)``, the
    small spots on their own; ``clutter`` ``(K, 2)``, all others. ``elsewhere`` has, for each
    other day, its spots and the sea it shows."""
    from scipy.spatial import cKDTree

    if not len(spots):
        empty = np.zeros((0, 2))
        return {"ships": np.zeros((0, 3)), "ignore": empty, "clutter": empty}
    tree = cKDTree(spots)
    others = np.array([len(n) - 1 for n in tree.query_ball_point(spots, CROWD_PX)])
    strength = sigmas[tuple(np.floor(spots).astype(int).T)]
    # In foam, the spot nearest a ship's place may be a wave: there it has to be brighter.
    candidate = np.flatnonzero((others < CROWD) | (strength >= 5 * FLOOR))
    pairs = close_pairs(spots[candidate], places, SHIP_M)
    ships = []
    taken = np.zeros(len(spots), bool)
    for d, s in pairs:
        pixels = spot(sigmas, spots[candidate[d]], 0.5)
        on_it = np.hypot(*(pixels + 0.5 - places[s]).T).min() <= 2
        # Reports are good to a pixel or two, and a wake moves the spot's middle.
        ships.append([*(places[s] if on_it else pixels.mean(0) + 0.5), s])
        taken[candidate[d]] = True
    lone = others < CROWD
    seen, looked = np.zeros(len(spots)), np.zeros(len(spots))
    for day_spots, day_sea in elsewhere:
        looked += _at(day_sea, spots)
        seen += _near(spots, day_spots, FIXED_PX) & _at(day_sea, spots)
    fixed = (seen >= 1) & (seen >= looked * FIXED_SHARE)
    small = np.zeros(len(spots), bool)
    for i in np.flatnonzero(lone & ~fixed & ~taken):
        small[i] = len(spot(sigmas, spots[i], 0.2)) <= BOAT_PX
    near_ship = _near(spots, np.array(ships)[:, :2] if ships else np.zeros((0, 2)), 20)
    maybe = small & ~near_ship
    return {
        "ships": np.array(ships).reshape(-1, 3),
        "ignore": spots[maybe],
        "clutter": spots[~maybe & ~taken],
    }


def day_spots(folder: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """A day's bright spots that aren't in a crowd, and its clear open sea, as packed bits
    and their shape: what ``prepare`` needs of a window's other days."""
    from scipy.spatial import cKDTree

    image, _, sea, _, _ = load(folder)
    spots, _ = bright_spots(image[3], sea, FLOOR)
    if len(spots):
        near = cKDTree(spots).query_ball_point(spots, CROWD_PX)
        spots = spots[[len(n) <= CROWD for n in near]]
    return spots, np.packbits(sea, axis=1), sea.shape


def prepare(folder: Path, others: list[tuple] = ()) -> str:
    """Write a scene's input (input.npy), its clear open sea (sea.npy), the sea to learn from
    (learn.npy) and its labels (labels.json); ``others`` are the ``day_spots`` of the same
    window's other days."""
    image, water, sea, ships, places = load(folder)
    sigmas = brightness(image[3], sea)
    spots, _ = bright_spots(image[3], sea, FLOOR)
    elsewhere = []
    for other_spots, packed, shape in others:
        if shape == sea.shape:
            elsewhere.append((other_spots, np.unpackbits(packed, axis=1, count=shape[1]) > 0))
    found = label(sigmas, spots, places, elsewhere)
    lengths = np.array([s["length"] or np.nan for s in ships], float)
    lengths[~(lengths > 0)] = np.nan
    on_sea = _at(sea, places)
    seen = np.zeros(len(places), bool)
    seen[found["ships"][:, 2].astype(int)] = True
    unseen = places[~seen & _at(water, places)]
    # Stored column by column, with a pixel's bands together: training reads small crops from
    # disk, and row by row for each band would make it read some four times as much for each.
    np.save(folder / "input.npy", np.asfortranarray(scale(image, sea)))
    np.save(folder / "sea.npy", sea.astype(np.uint8))
    np.save(folder / "learn.npy", water.astype(np.uint8))  # clouds too: they are no ships
    labels = {
        "scene": folder.name,
        "open_sea_km2": round(float(sea.sum()) * PIXEL_M**2 / 1e6, 1),
        "ships": [[r, c, lengths[int(s)], "spot"] for r, c, s in found["ships"].tolist()],
        "ignore": found["ignore"].tolist(),
        "unseen": unseen.tolist(),
        "clutter": found["clutter"].tolist(),
        "ais": np.column_stack([places, lengths])[on_sea].tolist(),
    }
    (folder / "labels.json").write_text(json.dumps(labels))
    return (
        f"{folder.name}: {int(on_sea.sum())} ships reporting on the clear open sea, "
        f"{len(labels['ships'])} labeled; of the other bright spots, {len(found['clutter'])} are "
        f"no ship and {len(found['ignore'])} may be; {len(unseen)} ships not seen"
    )


def _window(folder: Path) -> str:
    return json.loads((folder / "scene.json").read_text())["window"]


# --- training -----------------------------------------------------------------------------


class Images(Scenes):
    """Prepared Sentinel-2 scenes. Half the crops are around a ship, a quarter around a bright
    spot that is no ship, and a quarter anywhere on the sea; the last two from each scene as
    often, as the days with clutter are not the ones with ships."""

    spread = SPREAD
    doubt = DOUBT

    def __init__(self, folders: list[Path]):
        super().__init__(folders)
        for item, folder in zip(self.items, folders, strict=True):
            labels = json.loads((folder / "labels.json").read_text())
            item["clutter"] = np.array(labels["clutter"], np.float64).reshape(-1, 2)
            unseen = np.array(labels["unseen"], np.float64).reshape(-1, 2)
            item["doubt"] = np.repeat([self.doubt, 0.0], [len(item["ignore"]), len(unseen)])
            item["ignore"] = np.concatenate([item["ignore"], unseen])
            item["learn"] = np.load(folder / "learn.npy", mmap_mode="r")
        self.ships = np.array([len(s["ships"]) for s in self.items], float)

    def place(self, rng: np.random.Generator) -> tuple[dict, int, int]:
        kind = rng.random()
        if kind < 0.5 and self.ships.sum():
            scene = self.items[rng.choice(len(self.items), p=self.ships / self.ships.sum())]
            points = scene["ships"]
        else:
            scene = self.items[rng.integers(len(self.items))]
            points = scene["clutter"] if kind < 0.75 else []
        height, width = scene["sea"].shape
        if len(points):
            row, col = points[rng.integers(len(points))]
            top = int(row) - CROP // 2 + int(rng.integers(-96, 97))
            left = int(col) - CROP // 2 + int(rng.integers(-96, 97))
        else:
            for _ in range(20):
                top, left = int(rng.integers(0, height - CROP)), int(rng.integers(0, width - CROP))
                if scene["learn"][top + CROP // 2, left + CROP // 2]:
                    break
        return scene | {"sea": scene["learn"]}, top, left

    def vary(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sun and haze change how bright things are, and each band a little by itself."""
        return super().vary(image * np.float32(rng.uniform(0.8, 1.2)), rng)


# --- are a sea's reports complete? --------------------------------------------------------


def large_shapes(sigmas: np.ndarray) -> np.ndarray:
    """The long, narrow, bright shapes without a long wake that lie alone on the sea, ``(N, 3)``:
    the row and column of the middle, and the length in meters. The shape is what is at least
    half as bright as its brightest part; the wake is how much farther along its axis the area
    20 standard deviations above the sea goes."""
    from scipy import ndimage

    around = np.ones((3, 3))
    areas, _ = ndimage.label(sigmas >= 2 * FLOOR, around)
    out = []
    for i, box in enumerate(ndimage.find_objects(areas), 1):
        if max(s.stop - s.start for s in box) * PIXEL_M < 0.7 * HULL_M[0]:
            continue
        inside = np.where(areas[box] == i, sigmas[box], 0)
        peak = np.percentile(inside[inside > 0], 90)
        parts, _ = ndimage.label(inside >= peak / 2, around)
        pixels = np.argwhere(parts == np.bincount(parts.ravel())[1:].argmax() + 1)
        middle = pixels.mean(0)
        axes = np.linalg.svd(pixels - middle, full_matrices=False)[2]
        if len(axes) < 2:
            continue
        along, across = (pixels - middle) @ axes.T[:, 0], (pixels - middle) @ axes.T[:, 1]
        length = (np.ptp(along) + 1) * PIXEL_M
        width = len(pixels) * PIXEL_M**2 / length
        off = np.abs(across).max() * PIXEL_M
        if not (HULL_M[0] <= length <= HULL_M[1] and BEAM_M[0] <= width <= BEAM_M[1]):
            continue
        if length < 3 * width or off > OFF_AXIS_M or peak < HULL_SIGMAS:
            continue
        whole = (np.argwhere(inside > 0) - middle) @ axes.T[:, 0]
        if max(along.min() - whole.min(), whole.max() - along.max()) * PIXEL_M > WAKE_M:
            continue
        row, col = middle + [s.start for s in box]
        near = tuple(slice(max(int(v) - 40, 0), int(v) + 41) for v in (row, col))
        known = np.isfinite(sigmas[near])
        rest = known & ~ndimage.binary_dilation(areas[near] == i, iterations=3)
        # Clouds, surf and foam are seldom alone; land or cloud nearby hides whether they are.
        if known.sum() < 0.9 * 81**2 or (sigmas[near][rest] >= FLOOR).mean() > 0.005:
            continue
        out.append((row + 0.5, col + 0.5, length))
    return np.array(out).reshape(-1, 3)


def shapes_of(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """A scene's ``large_shapes``, and how far in meters each is from the nearest ship placed
    by its reports."""
    image, _, sea, _, places = load(folder)
    shapes = large_shapes(brightness(image[3], sea))
    if not len(places):
        return shapes, np.full(len(shapes), np.inf)
    away = np.hypot(*(shapes[:, None, :2] - places[None]).transpose(2, 0, 1))
    return shapes, away.min(1) * PIXEL_M


def reports(folders: list[Path], workers: int) -> bool:
    """Print how many of the large ships that show in the scenes have a report within
    ``TOLERANCE_M``, by scene, and whether that is enough to test a detector there. Shapes in
    the same place on another day of the window are left out."""
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(shapes_of, folders))
    windows = [_window(f) for f in folders]
    total = reporting = 0
    for i, (folder, (shapes, away)) in enumerate(zip(folders, found, strict=True)):
        fixed = np.zeros(len(shapes), bool)
        for j, (other, _) in enumerate(found):
            if i != j and windows[i] == windows[j] and folder.name != folders[j].name:
                fixed |= _near(shapes[:, :2], other[:, :2], FIXED_PX)
        near = away[~fixed] <= TOLERANCE_M
        total, reporting = total + len(near), reporting + int(near.sum())
        print(f"  {folder.name:26} {near.sum():3} of {len(near):3} large ship shapes have a report")
    share = reporting / max(total, 1)
    good = total >= ENOUGH and share >= COMPLETE
    verdict = f"{'' if good else 'not '}complete enough for a test (at least {COMPLETE:.0%})"
    if total < ENOUGH:
        verdict = f"too few to tell (at least {ENOUGH})"
    print(f"{reporting} of {total} ({share:.0%}): {verdict}")
    return good


# --- the baseline and the comparison ------------------------------------------------------


def bright_areas(sigmas: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The connected areas at least ``level`` above the sea: their middles ``(N, 2)`` and
    sizes in pixels."""
    from scipy import ndimage

    areas, n = ndimage.label(sigmas >= level, np.ones((3, 3)))
    r, c = np.nonzero(areas)
    which = areas[r, c]
    size = np.bincount(which, minlength=n + 1)[1:]
    middles = [np.bincount(which, v + 0.5, n + 1)[1:] / size for v in (r, c)]
    return np.stack(middles, 1), size


def baseline_curve(folder: Path) -> list[list[tuple[int, int]]]:
    """For each choice of limits, and each of ``LEVELS``: ships found, and areas without one."""
    from scipy.spatial import cKDTree

    image, _, sea, _, _ = load(folder)
    sigmas = brightness(image[3], sea)
    ais = np.array(json.loads((folder / "labels.json").read_text())["ais"]).reshape(-1, 3)
    out = [[] for _ in range(len(LARGEST) * len(CROWDS))]
    for level in LEVELS:
        middles, size = bright_areas(sigmas, level)
        others = np.zeros(len(middles))
        if len(middles):
            near = cKDTree(middles).query_ball_point(middles, CROWD_PX, return_length=True)
            others = near - 1
        for k, (largest, crowd) in enumerate((a, b) for a in LARGEST for b in CROWDS):
            keep = np.ones(len(middles), bool)
            if largest:
                keep &= size <= largest
            if crowd:
                keep &= others < crowd
            found = len(close_pairs(middles[keep], ais[:, :2], TOLERANCE_M))
            out[k].append((found, int(keep.sum()) - found))
    return out


def found_at(curve: np.ndarray, unmatched: float) -> float:
    """Ships a curve of (found, unmatched) finds with ``unmatched`` detections without a
    ship, interpolated between its thresholds."""
    curve = curve[np.lexsort((curve[:, 0], curve[:, 1]))]
    best = np.maximum.accumulate(curve[:, 0])
    return float(np.interp(unmatched, curve[:, 1], best))


def evaluate(args) -> None:
    import torch

    from groundtruth.radar import RadarDetector
    from groundtruth.train import pick_device

    folders = sorted(p for p in args.scenes.iterdir() if (p / "labels.json").exists())
    tune = sorted(p for p in args.tune.iterdir() if (p / "labels.json").exists())
    with ProcessPoolExecutor(args.workers) as pool:
        curves = np.array(list(pool.map(baseline_curve, tune + folders)), float)
    km2 = lambda paths: sum(  # noqa: E731
        json.loads((p / "labels.json").read_text())["open_sea_km2"] for p in paths
    )
    tuned = curves[: len(tune)].sum(0)
    allowed = args.target_unmatched * km2(tune) / 1000
    choice = int(np.argmax([found_at(c, allowed) for c in tuned]))
    limits = [(a, b) for a in LARGEST for b in CROWDS][choice]
    by_scene = curves[len(tune) :, choice]
    curve, sea = by_scene.sum(0), km2(folders)
    scenes = Images(folders)
    ships = sum(len(s["ais"]) for s in scenes.items)
    print(f"{len(folders)} scenes, {sea:.0f} km2 of clear open sea, {ships} reporting ships")
    print(f"baseline, tuned on {len(tune)} scenes: largest {limits[0]} px, crowd {limits[1]}")
    for level, (found, unmatched) in zip(LEVELS, curve, strict=True):
        print(f"  {level:6.1f}: {found:3.0f} found, {1000 * unmatched / sea:6.1f} per 1,000 km2")
    device = pick_device(args.device)

    def run(path: Path) -> tuple[float, list[dict], np.ndarray]:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = RadarDetector(bands=len(BANDS)).to(device)
        model.load_state_dict(checkpoint["model"])
        results = detect(model, scenes, device)
        counts = [at_threshold(results, t) for t in args.levels]
        net = np.array([[c["found"], c["unmatched"]] for c in counts], float)
        return stored_threshold(checkpoint, path), results, net

    others = args.against or [None] * len(args.model)
    for path, other in zip(args.model, others, strict=True):
        threshold, results, net = run(path)
        m = at_threshold(results, threshold)
        same = found_at(curve, m["unmatched"])
        print(f"{path.stem}, threshold {threshold:.2f} from the validation scenes:")
        print(
            f"  found {m['found']} of {ships}, {m['unmatched']} unmatched, "
            f"{m['unmatched_per_1000_km2']:.1f} per 1,000 km2; the baseline finds {same:.0f} "
            f"with as many unmatched"
        )
        print(f"  by length {m['by_length']}")
        print(f"  length {length_error(m['lengths'], m['estimates'])}")
        # The baseline's level with as many unmatched over all scenes, here scene by scene.
        level = int(np.argmin(np.abs(curve[:, 1] - m["unmatched"])))
        print(f"  by scene, ships found and unmatched (baseline at {LEVELS[level]:.1f}):")
        for r, simple in zip(results, by_scene[:, level], strict=True):
            one = at_threshold([r], threshold)
            print(
                f"    {r['name']:26} {one['found']:3} of {len(r['ais']):3}, {one['unmatched']:4} "
                f"unmatched, {one['unmatched_per_1000_km2']:6.1f} per 1,000 km2; "
                f"baseline {simple[0]:3.0f}, {simple[1]:4.0f} unmatched"
            )
        if other:
            before = run(other)[2]
            same = found_at(before, m["unmatched"])
            print(f"  {other.stem} finds {same:.0f} with as many unmatched")
        for rate in (10, 20, 40, 80, 160):
            n = rate * sea / 1000
            print(f"  at {rate:3d}: {found_at(net, n):5.0f}, baseline {found_at(curve, n):5.0f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="labels and inputs of scene folders")
    prep.add_argument("scenes", type=Path, nargs="+")
    prep.add_argument("--workers", type=int, default=3)
    run = commands.add_parser("train", help="train the network")
    run.add_argument("--train", type=Path, required=True, help="folder of prepared scenes")
    run.add_argument("--val", type=Path, help="folder of prepared scenes to set the threshold")
    run.add_argument("--out", type=Path, default=MODEL)
    run.add_argument("--steps", type=int, default=3000)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--lr", type=float, default=2e-3)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", default="auto")
    test = commands.add_parser("evaluate", help="measure networks and the baseline")
    test.add_argument("scenes", type=Path)
    test.add_argument("--tune", type=Path, required=True, help="scenes to set the baseline on")
    test.add_argument("--model", type=Path, nargs="+", default=[MODEL])
    test.add_argument(
        "--against", type=Path, nargs="+", help="for each --model, a network to compare it with"
    )
    test.add_argument("--device", default="auto")
    test.add_argument("--workers", type=int, default=3)
    check = commands.add_parser("reports", help="check that a sea's position reports are complete")
    check.add_argument("scenes", type=Path, nargs="+", help="scene folders with their reports")
    check.add_argument("--workers", type=int, default=3)
    out = commands.add_parser("export", help="write the network for `groundtruth optical`")
    out.add_argument("--model", type=Path, default=MODEL)
    out.add_argument("--out", type=Path, default=MODEL.with_suffix(".onnx"))
    for command in (run, test):
        command.add_argument(
            "--target-unmatched",
            type=float,
            default=40.0,
            help="detections without a reporting ship per 1,000 km2 to allow",
        )
    args = parser.parse_args(argv)
    if args.command == "prepare":
        folders = [f for f in args.scenes if (f / "ais.csv").exists()]
        # Other days are looked up within the same split only.
        same = lambda a, b: a != b and a.parent == b.parent and _window(a) == _window(b)  # noqa: E731
        with ProcessPoolExecutor(args.workers) as pool:
            days = dict(zip(folders, pool.map(day_spots, folders), strict=True))
            others = [[days[o] for o in folders if same(o, f)] for f in folders]
            for line in pool.map(prepare, folders, others):
                print(line, flush=True)
    elif args.command == "train":
        train(args, scenes_of=Images, bands=len(BANDS))
    elif args.command == "reports":
        reports(args.scenes, args.workers)
    elif args.command == "export":
        export(args.model, args.out, ABOUT)
    else:
        args.levels = np.round(np.arange(0.05, 0.96, 0.025), 3)
        evaluate(args)


if __name__ == "__main__":
    main()

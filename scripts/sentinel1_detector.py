"""Train a ship detector for Sentinel-1 radar scenes on the ships' own position reports.

No one labels the scenes: scripts/sentinel1_ais.py places each ship reporting by AIS where
the radar should show it, and that is the label. A ship the CFAR baseline found there is
centered on the middle of its echo; one it missed is centered on that of the brightest spot
within 150 m, if it stands out from the sea at all, and otherwise left out. A CFAR detection with no
reporting ship nearby is no ship if the same spot is bright on a third of the other days,
like the turbines of a wind farm; otherwise it may be a ship without AIS, so the network is
neither rewarded nor penalized there. Everything else on the open sea is sea.

    S1="uv run --group sentinel1 python scripts/sentinel1_detector.py"
    $S1 fixed data/sentinel1/train/* data/sentinel1/val/* --out data/sentinel1/fixed.json
    $S1 prepare data/sentinel1/*/* --fixed data/sentinel1/fixed.json
    $S1 train --train data/sentinel1/train --val data/sentinel1/val
    $S1 evaluate data/sentinel1/test --calibrate data/sentinel1/train
    $S1 export   # models/radar/ships.onnx, for `groundtruth radar`

Scenes are folders made by sentinel1_ais.py's `scene` and `ais` commands; fixed places
come from the training and validation days only. `evaluate` measures the network and the
CFAR baseline the same way as sentinel1_ais.py's `compare`: ships reporting by AIS found
within 200 m, and detections with no reporting ship nearby per 1,000 km2 of open sea,
also leaving out those at fixed places, for a range of thresholds. It also compares each
found ship's estimated length with the length it reports. With `--history`, it also
leaves out detections at spots that were bright on earlier days.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
from sentinel1_ais import COAST_M, TOLERANCE_M, close_pairs, compare, open_sea  # noqa: E402
from xview3 import contrast_map, read_band, scan_scene, stored_threshold  # noqa: E402

FIXED_M = 100.0  # a detection this close to a fixed object is that object
FIXED_DB = 6  # a spot this far above the sea, in VV and VH on average, is bright
FIXED_SHARE = 1 / 3  # a spot bright on this share of the other days holds a fixed object
HISTORY_DAYS = 2  # leave_out_fixed judges a spot only if this many earlier days show it
SPOT_REACH = 3  # pixels: how exactly a fixed object's spot lies in the same place each day
REFINE_PX = 15  # a missed ship's echo is looked for this far from its predicted place
REFINE_DB = 6.0  # and must stand this far above the sea
CROP = 256
MODEL = ROOT / "models" / "radar" / "ships.pt"
# What the terms of the training data ask to be named wherever the model is shared.
CREDITS = [
    "Contains modified Copernicus Sentinel data 2026, terrain-corrected by Catalyst and "
    "Microsoft for the Planetary Computer (sentinel-1-rtc, CC BY 4.0)",
    "Labels made with AIS data from the Danish Maritime Authority, 2026",
    "Water mask: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
    "(2021) processed by ESA WorldCover consortium (CC BY 4.0), doi.org/10.5281/zenodo.7254221",
]


# --- labels ----------------------------------------------------------------------------


def _bright_spots(folder: Path, coast_m: float) -> tuple[np.ndarray, str, np.ndarray, int]:
    """For ``fixed_places``: CFAR's detections (lon, lat), the scene's day, and two masks,
    where it has data and where it is bright, as packed bits with the width of a row."""
    import rasterio
    from rasterio.warp import transform as warp

    water = read_band(folder / "water.tif") > 0
    both = contrast_map(read_band(folder / "VV_dB.tif"), water)
    both += contrast_map(read_band(folder / "VH_dB.tif"), water)
    masks = np.stack([np.isfinite(both), both / 2 >= FIXED_DB])
    centres, _, _ = scan_scene(
        folder,
        water_file="water.tif",
        is_water=lambda w: open_sea(w > 0, coast_m),
        contrast_db=float(CFAR_DB[0]),
    )
    with rasterio.open(folder / "VV_dB.tif") as src:
        xs, ys = rasterio.transform.xy(src.transform, centres[:, 0], centres[:, 1])
        lon, lat = warp(src.crs, "EPSG:4326", xs, ys)
    day = json.loads((folder / "scene.json").read_text())["start"][:10]
    lonlat = np.stack([np.asarray(lon), np.asarray(lat)], 1).reshape(-1, 2)
    return lonlat, day, np.packbits(masks, axis=2), masks.shape[2]


def fixed_places(folders: list[Path], coast_m: float = COAST_M, workers: int = 1) -> np.ndarray:
    """Places ``(N, 2)`` lon, lat of fixed objects: wind turbines, buoys, platforms and the
    like, which have no AIS but are no ships either.

    A place is a spot CFAR sees at 7 dB on one day that is bright, in VV and VH on average,
    on at least a third of the other days that show it, and on one at least. Random open
    sea is that bright on about 1 day in 200, and ships rarely stay in one place."""
    import rasterio
    from rasterio.warp import transform as warp

    measure = partial(_bright_spots, coast_m=coast_m)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            scenes = list(pool.map(measure, folders))
    else:
        scenes = [measure(folder) for folder in folders]
    points = np.concatenate([lonlat for lonlat, *_ in scenes] or [np.zeros((0, 2))])
    if not len(points):
        return points
    days = np.concatenate([[day] * len(lonlat) for lonlat, day, *_ in scenes])
    # Per spot, the other days that show it and those on which it is bright.
    looked: list[set] = [set() for _ in points]
    seen: list[set] = [set() for _ in points]
    for folder, (_, day, packed, width) in zip(folders, scenes, strict=True):
        known, spots = np.unpackbits(packed, axis=2, count=width).astype(bool)
        with rasterio.open(folder / "VV_dB.tif") as src:
            xs, ys = warp("EPSG:4326", src.crs, points[:, 0], points[:, 1])
            rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        n = SPOT_REACH
        for i, (r, c) in enumerate(zip(rows, cols, strict=True)):
            if days[i] == day or not (n <= r < spots.shape[0] - n and n <= c < spots.shape[1] - n):
                continue
            if not known[r, c]:
                continue
            looked[i].add(day)
            if spots[r - n : r + n + 1, c - n : c + n + 1].any():
                seen[i].add(day)
    share = np.array([len(s) / len(k) if k else 0.0 for s, k in zip(seen, looked, strict=True)])
    return points[share >= FIXED_SHARE]


def _meters(lonlat: np.ndarray) -> np.ndarray:
    """Lon, lat as east, north meters; close enough over Danish waters for 100 m."""
    lat0 = math.radians(56.0)
    return np.stack([lonlat[:, 0] * 111_320 * math.cos(lat0), lonlat[:, 1] * 110_540], 1)


def to_pixels(folder: Path, lonlat: np.ndarray) -> np.ndarray:
    """Lon, lat ``(N, 2)`` as row, column ``(M, 2)`` of the scene, those inside it."""
    import rasterio
    from rasterio.warp import transform as warp

    if not len(lonlat):
        return np.zeros((0, 2))
    with rasterio.open(folder / "VV_dB.tif") as src:
        xs, ys = warp("EPSG:4326", src.crs, lonlat[:, 0], lonlat[:, 1])
        cols, rows = rasterio.transform.rowcol(src.transform, xs, ys, op=lambda v: v)[::-1]
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    return np.stack([rows[inside], cols[inside]], 1)


def _near(points: np.ndarray, places: np.ndarray, radius_px: float) -> np.ndarray:
    """Whether each point lies within ``radius_px`` of any place."""
    from scipy.spatial import cKDTree

    if not len(points) or not len(places):
        return np.zeros(len(points), bool)
    return np.isfinite(cKDTree(places).query(points, distance_upper_bound=radius_px)[0])


def prepare(folder: Path, coast_m: float = COAST_M, fixed: np.ndarray | None = None) -> dict:
    """Write the network's input (input.npy), the open sea (sea.npy) and the labels
    (labels.json) of a scene folder holding VV_dB.tif, VH_dB.tif, water.tif and ais.csv.

    ``fixed`` are places ``(N, 2)`` lon, lat of fixed objects (``fixed_places``): a CFAR
    detection there with no reporting ship is no ship, so it is sea in the labels."""
    with contextlib.redirect_stdout(io.StringIO()):
        result = compare(folder, coast_m=coast_m)
    from groundtruth.radar import scale

    vv, vh = read_band(folder / "VV_dB.tif"), read_band(folder / "VH_dB.tif")
    sea = open_sea(read_band(folder / "water.tif") > 0, coast_m) & np.isfinite(vv)
    np.save(folder / "input.npy", scale(vv, vh))
    np.save(folder / "sea.npy", sea.astype(np.uint8))

    features = [f["properties"] for f in result["features"]]
    detections = {d["ais_mmsi"]: d for d in features if d["kind"] == "detection"}
    ships, ignore, ais = [], [], []
    contrast = None
    for s in features:
        if s["kind"] != "ais" or not s["on_water"]:
            continue
        length = s["length"] if s["length"] and s["length"] > 0 else float("nan")
        ais.append([s["row"], s["col"], length])
        if s["found"]:
            d = detections[s["mmsi"]]
            # The middle of the echo, not its brightest pixel: that is often one end of a
            # large ship, which would teach the network to mark either end.
            middle, _ = echo(vv, sea, int(d["row"]), int(d["col"]))
            ships.append([*middle.tolist(), length, "cfar"])
            continue
        if contrast is None:
            contrast = contrast_map(vv, sea)
        r, c = int(s["row"]), int(s["col"])
        r0, c0 = max(r - REFINE_PX, 0), max(c - REFINE_PX, 0)
        window = contrast[r0 : r + REFINE_PX + 1, c0 : c + REFINE_PX + 1]
        rows, cols = np.mgrid[r0 : r0 + window.shape[0], c0 : c0 + window.shape[1]]
        window = np.where((rows - r) ** 2 + (cols - c) ** 2 <= REFINE_PX**2, window, -np.inf)
        best = np.unravel_index(np.argmax(window), window.shape)
        if window[best] >= REFINE_DB:
            middle, _ = echo(vv, sea, int(r0 + best[0]), int(c0 + best[1]))
            ships.append([*middle.tolist(), length, "refined"])
        else:
            ignore.append([s["row"], s["col"]])
    fixed_px = to_pixels(folder, np.zeros((0, 2)) if fixed is None else fixed)
    unmatched = np.array(
        [
            [d["row"] + 0.5, d["col"] + 0.5]
            for d in features
            if d["kind"] == "detection" and d["ais_mmsi"] is None
        ]
    ).reshape(-1, 2)
    at_fixed = _near(unmatched, fixed_px, FIXED_M / 10)
    ignore += unmatched[~at_fixed].tolist()
    labels = {
        "scene": folder.name,
        "open_sea_km2": round(float(sea.sum()) * 100 / 1e6, 1),
        "ships": ships,
        "ignore": ignore,
        "ais": ais,
        "fixed": fixed_px.tolist(),
    }
    (folder / "labels.json").write_text(json.dumps(labels))
    kinds = [s[3] for s in ships]
    print(
        f"{folder.name}: {len(ais)} ships reporting on the open sea: "
        f"{kinds.count('cfar')} at a CFAR echo, {kinds.count('refined')} at a fainter one, "
        f"{len(ais) - len(ships)} not seen; of the other CFAR detections, "
        f"{int(at_fixed.sum())} at fixed places, {int((~at_fixed).sum())} ignored"
    )
    return labels


# --- training --------------------------------------------------------------------------


def dihedral(image, sea, points, turns: int, flip: bool):
    """One of the eight flips and quarter turns of a crop ``(C, H, W)``, its sea mask and
    its points ``(N, 2)`` row, column in continuous pixel coordinates."""
    points = np.array(points, np.float64).reshape(-1, 2)
    if flip:
        image, sea = image[:, :, ::-1], sea[:, ::-1]
        points[:, 1] = sea.shape[1] - points[:, 1]
    for _ in range(turns):  # np.rot90 moves (r, c) to (W - c, r)
        width = sea.shape[1]
        image, sea = np.rot90(image, 1, (1, 2)), np.rot90(sea)
        points = np.stack([width - points[:, 1], points[:, 0]], 1)
    return np.ascontiguousarray(image), np.ascontiguousarray(sea), points


class Scenes:
    """Prepared scenes, read from disk crop by crop."""

    spread = 0.0  # see radar.targets

    def __init__(self, folders: list[Path]):
        self.items = []
        for folder in folders:
            labels = json.loads((folder / "labels.json").read_text())
            self.items.append(
                {
                    "name": folder.name,
                    "image": np.load(folder / "input.npy", mmap_mode="r"),
                    "sea": np.load(folder / "sea.npy", mmap_mode="r"),
                    "ships": np.array([s[:2] for s in labels["ships"]], np.float64).reshape(-1, 2),
                    "lengths": np.array([s[2] for s in labels["ships"]], np.float64),
                    "ignore": np.array(labels["ignore"], np.float64).reshape(-1, 2),
                    "ais": np.array(labels["ais"], np.float64).reshape(-1, 3),
                    "fixed": np.array(labels.get("fixed", []), np.float64).reshape(-1, 2),
                    "open_sea_km2": labels["open_sea_km2"],
                }
            )

    def place(self, rng: np.random.Generator) -> tuple[dict, int, int]:
        """A scene to crop, and the crop's top and left: half of them around a ship."""
        weights = np.array([len(s["ships"]) + 1.0 for s in self.items])
        scene = self.items[rng.choice(len(self.items), p=weights / weights.sum())]
        _, height, width = scene["image"].shape
        if len(scene["ships"]) and rng.random() < 0.5:
            row, col = scene["ships"][rng.integers(len(scene["ships"]))]
            top = int(row) - CROP // 2 + int(rng.integers(-96, 97))
            left = int(col) - CROP // 2 + int(rng.integers(-96, 97))
        else:
            for _ in range(20):  # somewhere on the open sea
                top, left = int(rng.integers(0, height - CROP)), int(rng.integers(0, width - CROP))
                if scene["sea"][top + CROP // 2, left + CROP // 2]:
                    break
        return scene, top, left

    def vary(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Calibration and wind change the sea's brightness: shift each band a little."""
        return image + rng.normal(0, 0.15, (len(image), 1, 1)).astype(np.float32)

    def crop(self, rng: np.random.Generator):
        from groundtruth.radar import NO_DATA, targets

        scene, top, left = self.place(rng)
        bands, height, width = scene["image"].shape
        image = np.full((bands, CROP, CROP), NO_DATA, np.float32)
        sea = np.zeros((CROP, CROP), bool)
        y0, x0 = max(top, 0), max(left, 0)
        y1, x1 = min(top + CROP, height), min(left + CROP, width)
        image[:, y0 - top : y1 - top, x0 - left : x1 - left] = scene["image"][:, y0:y1, x0:x1]
        sea[y0 - top : y1 - top, x0 - left : x1 - left] = scene["sea"][y0:y1, x0:x1] > 0
        # Only what is in or near the crop: a scene can have thousands of points.
        ships, ignore = (scene[k] - [top, left] for k in ("ships", "ignore"))
        near = [((p > -40) & (p < CROP + 40)).all(1) for p in (ships, ignore)]
        points = np.concatenate([ships[near[0]], ignore[near[1]]])
        doubt = scene["doubt"][near[1]] if "doubt" in scene else None
        image, sea, points = dihedral(image, sea, points, int(rng.integers(4)), rng.random() < 0.5)
        image = self.vary(image, rng)
        n = int(near[0].sum())
        heat, weight, has_centre, regression = targets(
            points[:n],
            scene["lengths"][near[0]],
            points[n:],
            sea,
            doubt=doubt,
            spread=self.spread,
        )
        return image, heat, weight, has_centre, regression


def train(args, scenes_of=Scenes, bands: int = 2) -> None:
    """Train on the prepared scenes that ``scenes_of`` reads, of ``bands`` channels."""
    import torch

    from groundtruth.radar import RadarDetector, loss
    from groundtruth.train import pick_device

    device = pick_device(args.device)
    folders = sorted(p for p in args.train.iterdir() if (p / "labels.json").exists())
    scenes = scenes_of(folders)
    ships = sum(len(s["ships"]) for s in scenes.items)
    print(f"{len(folders)} scenes, {ships} ships, on {device}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = RadarDetector(bands=bands).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)
    started, running = time.time(), {}
    model.train()

    def crops() -> list[np.ndarray]:
        batch = [scenes.crop(rng) for _ in range(args.batch_size)]
        return [np.stack(part) for part in zip(*batch, strict=True)]

    ahead = ThreadPoolExecutor(1)  # cuts the next batch while the GPU works on this one
    upcoming = ahead.submit(crops)
    for step in range(1, args.steps + 1):
        batch = [torch.from_numpy(part).to(device) for part in upcoming.result()]
        if step < args.steps:
            upcoming = ahead.submit(crops)
        total, parts = loss(model(batch[0]), *batch[1:])
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        schedule.step()
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        if step % 200 == 0:
            text = ", ".join(f"{k} {v / 200:.3f}" for k, v in running.items())
            print(f"step {step}: {text} ({time.time() - started:.0f}s)", flush=True)
            running = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "steps": args.steps, "seed": args.seed}, args.out)
    print(f"wrote {args.out}")
    if args.val:
        val = sorted(p for p in args.val.iterdir() if (p / "labels.json").exists())
        results = detect(model, scenes_of(val), device)
        threshold = pick_threshold(results, args.target_unmatched)
        checkpoint = torch.load(args.out, weights_only=False)
        checkpoint["threshold"] = threshold
        torch.save(checkpoint, args.out)
        print(f"threshold {threshold:.2f}, chosen on {len(val)} validation scenes")
        print_curve(results)


# --- evaluation ------------------------------------------------------------------------


def detect(model, scenes: Scenes, device, floor: float = 0.05) -> list[dict]:
    """The network's detections on the open sea of each scene, with that scene's ships."""
    import torch

    from groundtruth.radar import decode, predict

    results = []
    for scene in scenes.items:
        output = predict(model, np.asarray(scene["image"], np.float32), device)
        centres, lengths, scores = decode(output, floor)
        r = np.clip(centres[:, 0].astype(int), 0, scene["sea"].shape[0] - 1)
        c = np.clip(centres[:, 1].astype(int), 0, scene["sea"].shape[1] - 1)
        on_sea = scene["sea"][r, c] > 0
        results.append(
            {
                "name": scene["name"],
                "centres": centres[on_sea],
                "lengths": lengths[on_sea],
                "scores": scores[on_sea],
                "ais": scene["ais"],
                "fixed": scene["fixed"],
                "open_sea_km2": scene["open_sea_km2"],
            }
        )
        if device.type == "mps":
            torch.mps.empty_cache()
    return results


def at_threshold(results: list[dict], threshold: float) -> dict:
    """Ships found within 200 m and detections without one, over all scenes."""
    found = unmatched = moving = second = 0
    lengths, estimates, by_length, matched = [], [], {}, {}
    for i, r in enumerate(results):
        keep = r["scores"] >= threshold
        centres, est = r["centres"][keep], r["lengths"][keep]
        ais = r["ais"]
        pairs = close_pairs(centres, ais[:, :2], TOLERANCE_M)
        found += len(pairs)
        unmatched += int(keep.sum()) - len(pairs)
        lone = np.ones(len(centres), bool)
        lone[pairs[:, 0]] = False
        moving += int((~_near(centres[lone], r["fixed"], FIXED_M / 10)).sum())
        second += int(_near(centres[lone], ais[:, :2], TOLERANCE_M / 10).sum())
        hit = np.zeros(len(ais), bool)
        hit[pairs[:, 1]] = True
        for name, pick in LENGTH_CLASSES:
            k = pick(ais[:, 2])
            f, n = by_length.get(name, (0, 0))
            by_length[name] = (f + int(hit[k].sum()), n + int(k.sum()))
        for d, s in pairs:
            if np.isfinite(ais[s, 2]):
                lengths.append(ais[s, 2])
                estimates.append(est[d])
                matched[(i, int(s))] = (float(ais[s, 2]), float(est[d]))
    ships = sum(len(r["ais"]) for r in results)
    sea = sum(r["open_sea_km2"] for r in results)
    return {
        "threshold": threshold,
        "found": found,
        "ships": ships,
        "by_length": by_length,
        "unmatched": unmatched,
        "unmatched_per_1000_km2": 1000 * unmatched / sea,
        # Of those, the ones away from fixed places (see fixed_places).
        "unmatched_moving": moving,
        "unmatched_moving_per_1000_km2": 1000 * moving / sea,
        # And those within 200 m of a reporting ship, mostly one ship marked twice.
        "second": second,
        "lengths": np.array(lengths),
        "estimates": np.array(estimates),
        "matched": matched,
    }


LENGTH_CLASSES = [
    ("under 30 m", lambda n: n < 30),
    ("30 to 100 m", lambda n: (n >= 30) & (n < 100)),
    ("100 m or more", lambda n: n >= 100),
    ("length unknown", lambda n: np.isnan(n)),
]
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def pick_threshold(results: list[dict], target_unmatched: float) -> float:
    """The lowest threshold with at most ``target_unmatched`` detections without a
    reporting ship per 1,000 km2."""
    for threshold in THRESHOLDS:
        if at_threshold(results, threshold)["unmatched_per_1000_km2"] <= target_unmatched:
            return float(threshold)
    return float(THRESHOLDS[-1])


def print_curve(results: list[dict], thresholds=THRESHOLDS, label: str = "threshold") -> None:
    print(f"{label:>9}  found        unmatched per 1,000 km2   not at fixed places")
    for threshold in thresholds:
        m = at_threshold(results, threshold)
        print(
            f"{threshold:9.2f}  {m['found']:3d} of {m['ships']:3d}  "
            f"{m['unmatched']:4d}  {m['unmatched_per_1000_km2']:5.1f}"
            f"                {m['unmatched_moving']:4d}  {m['unmatched_moving_per_1000_km2']:5.1f}"
        )


def length_error(lengths: np.ndarray, estimates: np.ndarray) -> dict:
    """xView3's length score (1 minus the mean relative error, capped at 1) and the median
    relative error."""
    relative = np.abs(estimates - lengths) / lengths
    return {
        "ships": len(lengths),
        "score": float(1 - np.minimum(relative, 1).mean()) if len(lengths) else None,
        "median_relative_error": float(np.median(relative)) if len(lengths) else None,
    }


CFAR_DB = np.arange(7.0, 15.0)


SPOT_DB = 6.0  # a ship's echo: pixels this far above the sea around it
SPOT_PX = 40  # looked for this far from a detection: a 400 m ship's half length is 20 px


def spot(
    contrast: np.ndarray, row: int, col: int, floor_db: float = SPOT_DB
) -> tuple[np.ndarray, float]:
    """The middle (row, column) and the length in meters of the bright spot at ``row``,
    ``col`` of a contrast map (see xview3.contrast_map): the spot is the pixels at least
    ``floor_db`` above the sea joined to that pixel, its middle is their mean, and its
    length is that of a line of pixels with the same spread along its main axis: n pixels in
    a row have a variance of (n^2 - 1) / 12."""
    from scipy import ndimage

    spots, _ = ndimage.label(contrast >= floor_db, np.ones((3, 3)))
    if spots[row, col] == 0:
        return np.array([row + 0.5, col + 0.5]), 10.0
    pixels = np.argwhere(spots == spots[row, col]).astype(float)
    middle = pixels.mean(0) + 0.5
    if len(pixels) < 2:
        return middle, 10.0
    spread = np.linalg.eigvalsh(np.cov(pixels.T, bias=True))[-1]
    return middle, 10.0 * math.sqrt(12 * max(spread, 0.0) + 1)


def echo(vv: np.ndarray, sea: np.ndarray, row: int, col: int) -> tuple[np.ndarray, float]:
    """The middle and length of the ``spot`` at ``row``, ``col`` of a scene."""
    r0, c0 = max(row - SPOT_PX - 30, 0), max(col - SPOT_PX - 30, 0)
    window = (slice(r0, row + SPOT_PX + 31), slice(c0, col + SPOT_PX + 31))
    contrast = contrast_map(vv[window], np.asarray(sea[window]) > 0)
    middle, length = spot(contrast, row - r0, col - c0)
    return middle + np.array([r0, c0]), length


def cfar_detect(folders: list[Path], scenes: Scenes, coast_m: float = COAST_M) -> list[dict]:
    """CFAR's detections at 7 dB with their contrast as the score, so that thresholds on it
    stand for CFAR run at higher contrasts (nearly: a higher contrast can split a spot), and
    each spot's length (``echo``), uncalibrated."""
    results = []
    for folder, scene in zip(folders, scenes.items, strict=True):
        centres, scores, _ = scan_scene(
            folder,
            water_file="water.tif",
            is_water=lambda w: open_sea(w > 0, coast_m),
            contrast_db=float(CFAR_DB[0]),
        )
        # Like the network's, on the open sea as the whole scene shows it.
        sea = scene["sea"]
        on_sea = sea[centres[:, 0].astype(int), centres[:, 1].astype(int)] > 0
        centres, scores = centres[on_sea], scores[on_sea]
        vv = read_band(folder / "VV_dB.tif")
        lengths = []
        for r, c in centres.astype(int):
            lengths.append(echo(vv, sea, r, c)[1])
        results.append(
            {
                "name": scene["name"],
                "centres": centres + 0.5,
                "lengths": np.array(lengths),
                "scores": scores,
                "ais": scene["ais"],
                "fixed": scene["fixed"],
                "open_sea_km2": scene["open_sea_km2"],
            }
        )
    return results


def bright_before(folder: Path, centres: np.ndarray, history: list[Path]) -> np.ndarray:
    """For places ``(M, 2)`` row, column of a scene: on how many earlier days in ``history``
    the same spot is bright, and how many earlier days show it, ``(M, 2)``.

    Bright is as in ``fixed_places``. Only a patch around each place is read, so a few
    hundred detections take seconds per earlier scene."""
    import rasterio
    from rasterio.warp import transform as warp
    from rasterio.windows import Window

    days = lambda f: json.loads((f / "scene.json").read_text())["start"][:10]  # noqa: E731
    seen: list[set] = [set() for _ in centres]
    looked: list[set] = [set() for _ in centres]
    if not len(centres):
        return np.zeros((0, 2), int)
    with rasterio.open(folder / "VV_dB.tif") as src:
        crs = src.crs
        xs, ys = rasterio.transform.xy(src.transform, *centres.T, offset="ul")
    n, half = SPOT_REACH, SPOT_REACH + 25  # 25: half of contrast_map's background square
    for other in history:
        day = days(other)
        if day >= days(folder):
            continue
        with (
            rasterio.open(other / "VV_dB.tif") as vv,
            rasterio.open(other / "VH_dB.tif") as vh,
            rasterio.open(other / "water.tif") as water,
        ):
            rows, cols = rasterio.transform.rowcol(vv.transform, *warp(crs, vv.crs, xs, ys))
            for i, (r, c) in enumerate(zip(rows, cols, strict=True)):
                if not (half <= r < vv.height - half and half <= c < vv.width - half):
                    continue
                window = Window(c - half, r - half, 2 * half + 1, 2 * half + 1)
                sea = water.read(1, window=window) > 0
                both = np.zeros(sea.shape)
                for band in (vv, vh):
                    db = band.read(1, window=window).astype(np.float32)
                    db[db == band.nodata] = np.nan
                    both += contrast_map(db, sea) / 2
                if not np.isfinite(both[half, half]):
                    continue
                looked[i].add(day)
                if (both[half - n : half + n + 1, half - n : half + n + 1] >= FIXED_DB).any():
                    seen[i].add(day)
    return np.array([[len(s), len(k)] for s, k in zip(seen, looked, strict=True)])


def leave_out_fixed(
    results: list[dict], folders: list[Path], history: list[Path], threshold: float
) -> list[dict]:
    """Detections at ``threshold`` less those at spots that were bright on at least a third
    of the earlier days: fixed objects. With fewer than ``HISTORY_DAYS`` earlier days, a
    ship that happened to lie there looks the same, so the detection stays."""
    out = []
    for r, folder in zip(results, folders, strict=True):
        keep = r["scores"] >= threshold
        r = r | {k: r[k][keep] for k in ("centres", "lengths", "scores")}
        seen, looked = bright_before(folder, r["centres"], history).T
        moving = (looked < HISTORY_DAYS) | (seen < np.maximum(looked * FIXED_SHARE, 1))
        out.append(r | {k: r[k][moving] for k in ("centres", "lengths", "scores")})
    return out


def calibrate(lengths: np.ndarray, measured: np.ndarray) -> tuple[float, float]:
    """A, b of the fit log(length) = a + b log(measured), by least squares."""
    b, a = np.polyfit(np.log(measured), np.log(lengths), 1)
    return float(a), float(b)


def evaluate(args) -> None:
    import torch

    from groundtruth.radar import RadarDetector
    from groundtruth.train import pick_device

    device = pick_device(args.device)
    folders = sorted(p for p in args.scenes.iterdir() if (p / "labels.json").exists())
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    model = RadarDetector().to(device)
    model.load_state_dict(checkpoint["model"])
    scenes = Scenes(folders)
    print(f"CFAR, {len(folders)} scenes:")
    cfar = cfar_detect(folders, scenes)
    print_curve(cfar, CFAR_DB, "CFAR dB")
    c = at_threshold(cfar, 10.0)
    print(f"  at 10 dB: found {c['found']} of {c['ships']}, by length {c['by_length']}")
    print(f"  {c['unmatched']} unmatched, {c['unmatched_per_1000_km2']:.1f} per 1,000 km2")
    print(f"  {c['second']} of them within 200 m of a reporting ship")
    print(f"  spot length, uncalibrated: {length_error(c['lengths'], c['estimates'])}")
    if args.calibrate:
        train = sorted(p for p in args.calibrate.iterdir() if (p / "labels.json").exists())
        fit = at_threshold(cfar_detect(train, Scenes(train)), 10.0)
        a, b = calibrate(fit["lengths"], fit["estimates"])
        c["estimates"] = np.exp(a + b * np.log(c["estimates"]))
        c["matched"] = {k: (n, math.exp(a + b * math.log(e))) for k, (n, e) in c["matched"].items()}
        print(
            f"  spot length, calibrated on {len(train)} scenes ({len(fit['lengths'])} ships): "
            f"{length_error(c['lengths'], c['estimates'])}"
        )
    results = detect(model, scenes, device)
    threshold = checkpoint.get("threshold", 0.5)
    print(f"network, {len(folders)} scenes:")
    print_curve(results)
    m = at_threshold(results, threshold)
    print(f"at its threshold {threshold:.2f}, chosen on the validation scenes:")
    print(f"  found {m['found']} of {m['ships']}, by length {m['by_length']}")
    print(f"  {m['unmatched']} unmatched, {m['unmatched_per_1000_km2']:.1f} per 1,000 km2")
    print(f"  {m['second']} of them within 200 m of a reporting ship")
    print(f"  length: {length_error(m['lengths'], m['estimates'])}")
    if args.history:
        print("less those at spots that were bright on a third of the earlier days:")
        for name, found, level in (("network", results, threshold), ("CFAR", cfar, 10.0)):
            f = at_threshold(leave_out_fixed(found, folders, args.history, level), level)
            print(
                f"  {name}: found {f['found']} of {f['ships']}, by length {f['by_length']}, "
                f"{f['unmatched']} unmatched, {f['unmatched_per_1000_km2']:.1f} per 1,000 km2"
            )
    both = sorted(set(m["matched"]) & set(c["matched"]))
    true = np.array([m["matched"][k][0] for k in both])
    print(f"  on the {len(both)} ships of known length that both found:")
    print(f"    network {length_error(true, np.array([m['matched'][k][1] for k in both]))}")
    print(f"    CFAR    {length_error(true, np.array([c['matched'][k][1] for k in both]))}")


ABOUT = {
    "kind": "radar-detector",
    "task": "radar ships",
    "input": {"name": "backscatter", "channels": ["VV", "VH"], "unit": "dB"},
    "credits": CREDITS,
}


def export(checkpoint_path: Path, onnx_path: Path, about: dict = ABOUT) -> None:
    """Write the network as ONNX, with the JSON description `groundtruth radar` reads, once
    ONNX Runtime gives what PyTorch does. ``about`` tells what is special to the sensor."""
    import onnx
    import onnxruntime as ort
    import torch

    from groundtruth.radar import MULTIPLE, NO_DATA, STRIDE, ExportModel, RadarDetector

    in_db = about["input"]["unit"] == "dB"
    name, bands = about["input"]["name"], len(about["input"]["channels"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    threshold = stored_threshold(checkpoint, checkpoint_path)  # before anything is written
    detector = RadarDetector(bands=bands)
    detector.load_state_dict(checkpoint["model"])
    model = ExportModel(detector, scaled=not in_db).eval()
    height, width = (MULTIPLE * torch.export.Dim(name, min=2, max=4096) for name in "hw")
    part = onnx_path.with_name(onnx_path.name + ".part")
    try:
        torch.onnx.export(
            model,
            (torch.full((1, bands, 64, 96), -20.0 if in_db else 0.0),),
            str(part),
            input_names=[name],
            output_names=["ships"],
            dynamic_shapes={"scene": {2: height, 3: width}},
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=False,
        )
        # The exporter notes where in the source each node came from, with this computer's paths.
        graph = onnx.load(str(part))
        for item in (*graph.graph.node, *graph.graph.value_info, graph.graph, graph):
            item.ClearField("metadata_props")
            item.ClearField("doc_string")
        onnx.save(graph, str(part))
        session = ort.InferenceSession(str(part), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        for shape in ((128, 128), (256, 200)):  # sizes other than the one it was traced at
            sea, spread, ship, no_data = (-22, 4, -2, np.nan) if in_db else (0, 0.3, 3, NO_DATA)
            scene = rng.normal(sea, spread, (1, bands, *shape)).astype(np.float32)
            scene[:, :, 60:66, 60:72] = ship
            scene[:, :, :, :10] = no_data
            with torch.no_grad():
                expected = model(torch.from_numpy(scene)).numpy()
            got = session.run(["ships"], {name: scene})[0]
            worst = float(np.abs(got[:, :3] - expected[:, :3]).max())
            longer = float(np.abs(got[:, 3] / expected[:, 3] - 1).max())
            if worst > 1e-3 or longer > 1e-3:
                raise RuntimeError(f"ONNX differs from PyTorch by {worst:.1e}, {longer:.1e}")
            print(f"{shape}: ONNX matches PyTorch within {worst:.1e}, lengths {longer:.1e}")
        part.replace(onnx_path)
    finally:
        part.unlink(missing_ok=True)
    description = {
        "schema_version": 1,
        "kind": about["kind"],
        "task": about["task"],
        "label": "ship",
        "threshold": round(threshold, 4),
        "pixel_size_m": 10.0,
        "tile_size": 1024,
        "margin": 64,
        "multiple": MULTIPLE,
        "stride": STRIDE,
        "input": about["input"],
        "output": {"name": "ships", "channels": ["score", "offset x", "offset y", "length m"]},
        "credits": about["credits"],
    }
    onnx_path.with_suffix(".json").write_text(json.dumps(description, indent=2) + "\n")
    print(f"wrote {onnx_path} and {onnx_path.with_suffix('.json').name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="labels and inputs of scene folders")
    prep.add_argument("scenes", type=Path, nargs="+")
    prep.add_argument("--fixed", type=Path, help="fixed places, from the fixed command")
    places = commands.add_parser("fixed", help="find fixed objects: bright on other days too")
    places.add_argument("scenes", type=Path, nargs="+")
    places.add_argument("--out", type=Path, required=True, help="JSON file to write")
    places.add_argument("--workers", type=int, default=3, help="scenes measured at once")
    run = commands.add_parser("train", help="train the network")
    run.add_argument("--train", type=Path, required=True, help="folder of prepared scenes")
    run.add_argument("--val", type=Path, help="folder of prepared scenes to set the threshold")
    run.add_argument("--out", type=Path, default=MODEL)
    run.add_argument("--steps", type=int, default=3000)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--lr", type=float, default=2e-3)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", default="auto")
    run.add_argument(
        "--target-unmatched",
        type=float,
        default=10.7,
        help="detections without a reporting ship per 1,000 km2 to allow: CFAR's 10.7",
    )
    test = commands.add_parser("evaluate", help="measure the network on prepared scenes")
    test.add_argument("scenes", type=Path)
    test.add_argument("--model", type=Path, default=MODEL)
    test.add_argument("--device", default="auto")
    test.add_argument(
        "--calibrate", type=Path, help="folder of prepared scenes to calibrate CFAR's lengths on"
    )
    test.add_argument(
        "--history",
        type=Path,
        nargs="+",
        help="scene folders of other days, to leave out "
        "fixed objects: only those before each scene's day are used",
    )
    out = commands.add_parser("export", help="write the network for `groundtruth radar`")
    out.add_argument("--model", type=Path, default=MODEL)
    out.add_argument("--out", type=Path, default=MODEL.with_suffix(".onnx"))
    args = parser.parse_args(argv)
    if args.command == "fixed":
        found = fixed_places(args.scenes, workers=args.workers)
        args.out.write_text(json.dumps({"lonlat": found.tolist()}))
        print(f"{len(found)} detections at spots bright on other days too")
    elif args.command == "prepare":
        fixed = np.array(json.loads(args.fixed.read_text())["lonlat"]) if args.fixed else None
        for folder in args.scenes:
            if (folder / "ais.csv").exists():
                prepare(folder, fixed=fixed)
    elif args.command == "train":
        train(args)
    elif args.command == "export":
        export(args.model, args.out)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

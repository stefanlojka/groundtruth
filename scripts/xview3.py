"""Ships in Sentinel-1 radar scenes: read xView3, score detections as xView3 does, and a
classical baseline for a trained detector to beat.

xView3 (https://iuu.xview.us/, sign-up needed to download) labels vessels and other
objects at sea in Sentinel-1 scenes of 10 m pixels. Each scene is a folder named after its
scene ID holding VV_dB.tif and VH_dB.tif (backscatter in dB) and bathymetry.tif, among
others; the labels are one CSV per split. Detections are scored the way xView3's reference
code does it (github.com/DIUx-xView/xview3-reference, metric.py): each label is paired
with at most one detection, by the Hungarian algorithm on distance, and a pair counts if
it is closer than 200 m. Only HIGH and MEDIUM confidence labels are scored, and a
detection paired with a LOW confidence label counts neither way (metric.py with
--drop_low_detect). This is xView3's detection F1; its aggregate score also weighs vessel
classification, length and detection near shore, which are not scored here.

The baseline is a constant false alarm rate (CFAR) detector: a ship is a spot much
brighter in VV than the sea around it. It needs no training, so it shows what a model has
to add.

    uv run --group sentinel1 python scripts/xview3.py baseline data/xview3/validation \\
        --labels data/xview3/validation.csv --save data/xview3/baseline.csv

Land is masked with the bathymetry, taking elevations below 0 m as water; the share of each
scene taken as water is printed so this can be checked. Its pixels are 500 m wide, so the
coast is only roughly right.

`detect` runs the baseline at several thresholds and trained detectors
(scripts/sentinel1_detector.py) over scenes in one pass and saves what they find, one file
per scene, so the images, 2.5 GB a scene, can be deleted. `score` scores the saved files:

    uv run --group sentinel1 python scripts/xview3.py detect data/xview3/validation \\
        --models models/radar/ships.pt --out data/xview3/detections
    uv run --group sentinel1 python scripts/xview3.py score data/xview3/detections \\
        --labels data/xview3/validation.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIXEL_M = 10.0
TOLERANCE_M = 200.0
NODATA = -32768.0
SCORED = ("HIGH", "MEDIUM")
CONTRASTS_DB = (8, 9, 10, 11, 12, 13, 14, 16, 18, 20)  # the baseline's thresholds in `detect`
FLOOR = 0.05  # `detect` saves a trained detector's detections from this score up


@dataclass
class Labels:
    """A scene's labels: pixel centres ``(N, 2)`` as row, column, and per label its
    confidence (HIGH, MEDIUM or LOW), whether it is a vessel, and, where known, its length in
    meters and its distance to the shore in kilometers (NaN otherwise)."""

    centres: np.ndarray
    confidence: np.ndarray
    is_vessel: np.ndarray
    lengths: np.ndarray | None = None
    shore_km: np.ndarray | None = None


def read_labels(path: Path) -> dict[str, Labels]:
    """xView3 labels by scene ID, from a label CSV."""

    def number(text: str | None) -> float:
        value = float(text) if text else float("nan")
        return value if value != 9999.99 else float("nan")  # xView3's "unknown"

    rows: dict[str, list[dict]] = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            rows.setdefault(row["scene_id"], []).append(row)
    return {
        scene: Labels(
            np.array(
                [[float(r["detect_scene_row"]), float(r["detect_scene_column"])] for r in rs]
            ).reshape(-1, 2),
            np.array([r["confidence"] for r in rs], dtype=object),
            np.array([r["is_vessel"].strip().lower() == "true" for r in rs]),
            np.array([number(r.get("vessel_length_m")) for r in rs]),
            np.array([number(r.get("distance_from_shore_km")) for r in rs]),
        )
        for scene, rs in rows.items()
    }


def stored_threshold(checkpoint: dict, path: Path) -> float:
    """The threshold a trained detector was saved with. Training sets one only when it is
    given validation scenes, so a network trained without them can't be used as it is."""
    if "threshold" not in checkpoint:
        sys.exit(f"{path} has no threshold: train it with --val, which sets one")
    return float(checkpoint["threshold"])


@dataclass
class Score:
    found: int
    false_positives: int
    missed: int

    @property
    def precision(self) -> float:
        n = self.found + self.false_positives
        return self.found / n if n else 0.0

    @property
    def recall(self) -> float:
        n = self.found + self.missed
        return self.found / n if n else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __add__(self, other: Score) -> Score:
        return Score(
            self.found + other.found,
            self.false_positives + other.false_positives,
            self.missed + other.missed,
        )

    def __str__(self) -> str:
        return (
            f"found {self.found} of {self.found + self.missed} (recall {self.recall:.3f}), "
            f"{self.false_positives} false (precision {self.precision:.3f}), F1 {self.f1:.3f}"
        )


def _pairs(detections: np.ndarray, labels: np.ndarray, tolerance_m: float) -> np.ndarray:
    """Hungarian pairs ``(K, 2)`` of detection and label indices closer than the tolerance."""
    from scipy.optimize import linear_sum_assignment

    if not len(detections) or not len(labels):
        return np.zeros((0, 2), int)
    distance = np.hypot(*(detections[:, None] - labels[None]).transpose(2, 0, 1)) * PIXEL_M
    rows, cols = linear_sum_assignment(distance)
    close = distance[rows, cols] < tolerance_m
    return np.stack([rows[close], cols[close]], 1)


def score(detections: np.ndarray, labels: Labels, tolerance_m: float = TOLERANCE_M) -> Score:
    """Score one scene's detections ``(M, 2)`` row, column against its labels, as xView3's
    metric.py does with --drop_low_detect: LOW labels are left out, and detections paired
    with them are dropped first."""
    kept, scored, pairs = match(detections, labels, tolerance_m)
    return Score(len(pairs), len(kept) - len(pairs), len(scored) - len(pairs))


def match(
    detections: np.ndarray, labels: Labels, tolerance_m: float = TOLERANCE_M
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What ``score`` counts: the indices of the detections kept, those of the labels scored,
    and the pairs ``(K, 2)``, as indices into these two."""
    detections = np.asarray(detections, np.float64).reshape(-1, 2)
    low = np.flatnonzero(labels.confidence == "LOW")
    # xView3 pairs all detections with all labels, then drops those paired with LOW labels.
    pairs = _pairs(detections, labels.centres, tolerance_m)
    kept = np.setdiff1d(np.arange(len(detections)), pairs[np.isin(pairs[:, 1], low), 0])
    scored = np.flatnonzero(np.isin(labels.confidence, SCORED))
    return kept, scored, _pairs(detections[kept], labels.centres[scored], tolerance_m)


def contrast_map(
    vv_db: np.ndarray, water: np.ndarray, background_px: int = 51, guard_px: int = 11
) -> np.ndarray:
    """How much brighter each water pixel is than the sea around it, in dB; -inf off water.

    The background of a pixel is the mean backscatter (in power, not dB: the mean of dB
    values lies some 2.5 dB under it) over a ``background_px`` square around it, less a
    ``guard_px`` square in its middle, so a ship does not raise its own background; only
    water counts, and pixels with too little water around them get none.
    """
    from scipy import ndimage

    valid = water & np.isfinite(vv_db)
    x = np.where(valid, 10.0 ** (np.where(valid, vv_db, 0.0) / 10.0), 0.0).astype(np.float64)
    weight = valid.astype(np.float64)

    def box_sum(a, size):
        return ndimage.uniform_filter(a, size, mode="constant") * size * size

    total = box_sum(x, background_px) - box_sum(x, guard_px)
    count = box_sum(weight, background_px) - box_sum(weight, guard_px)
    ring = background_px**2 - guard_px**2
    background = np.divide(total, count, out=np.full_like(total, np.inf), where=count > 0.25 * ring)
    with np.errstate(divide="ignore"):
        return np.where(valid, 10.0 * np.log10(x / background), -np.inf)


def cfar(
    vv_db: np.ndarray,
    water: np.ndarray,
    contrast_db: float = 10.0,
    background_px: int = 51,
    guard_px: int = 11,
    merge_px: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Spots much brighter than the sea around them: centres ``(M, 2)`` row, column, and
    scores, each the spot's brightest pixel above its background, in dB (see
    ``contrast_map``).

    Neighboring bright pixels form one spot, and spots closer than ``merge_px`` to a
    brighter one are dropped, which joins the bright parts of one large ship: a 300 m ship
    is 30 px long.
    """
    contrast = contrast_map(vv_db, water, background_px, guard_px)
    return spots_over(contrast, contrast_db, merge_px)


def spots_over(
    contrast: np.ndarray, contrast_db: float, merge_px: float = 15.0
) -> tuple[np.ndarray, np.ndarray]:
    """The spots of ``cfar`` on a contrast map."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    spots, n = ndimage.label(contrast >= contrast_db, np.ones((3, 3)))
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0)
    # Each spot's brightest pixel: the last of its pixels, sorted by spot and brightness.
    # ndimage.maximum_position would sort the whole scene for this.
    pixels = np.flatnonzero(spots)
    spot, value = spots.ravel()[pixels], contrast.ravel()[pixels]
    order = np.lexsort((value, spot))
    brightest = order[np.append(np.diff(spot[order]) > 0, True)]
    centres = np.stack(np.unravel_index(pixels[brightest], spots.shape), 1).astype(np.float64)
    scores = value[brightest].astype(np.float64)
    # Each spot's neighbors closer than merge_px, itself included.
    near = cKDTree(centres).query_ball_point(centres, np.nextafter(merge_px, 0))
    keep, dropped = [], np.zeros(n, bool)
    for i in np.argsort(-scores, kind="stable"):
        if not dropped[i]:
            keep.append(i)
            dropped[near[i]] = True
    keep = np.array(keep, int)
    return centres[keep], scores[keep]


def read_band(path: Path, window=None) -> np.ndarray:
    """A band as float32, NaN where it has no data."""
    import rasterio

    with rasterio.open(path) as src:
        data = src.read(1, window=window).astype(np.float32)
        nodata = src.nodata if src.nodata is not None else NODATA
    data[data == nodata] = np.nan
    return data


def read_onto(path: Path, scene, window) -> np.ndarray:
    """A band on the pixels of a ``window`` of ``scene``, an open raster. A band with wider
    pixels, such as xView3's 500 m bathymetry, is interpolated between their centers, and
    outside the band the nearest value counts."""
    import rasterio
    from scipy import ndimage

    with rasterio.open(path) as src:
        if src.transform.almost_equals(scene.transform) and src.shape == scene.shape:
            return read_band(path, window)
        if src.crs != scene.crs:
            raise ValueError(f"{path} is not in the scene's projection")
        to_band = ~src.transform @ scene.transform
    band = read_band(path)
    rows = np.arange(window.row_off, window.row_off + window.height) + 0.5
    cols = np.arange(window.col_off, window.col_off + window.width) + 0.5
    # Both grids are north up, so a row depends only on the row, and a column on the column.
    at = np.meshgrid(to_band.e * rows + to_band.f - 0.5, to_band.a * cols + to_band.c - 0.5,
                     indexing="ij")  # fmt: skip
    return ndimage.map_coordinates(band, at, order=1, mode="nearest").astype(np.float32)


def scan_scene(
    folder: Path,
    tile: int = 4096,
    water_file: str = "bathymetry.tif",
    is_water=lambda depth: depth < 0,
    **cfar_options,
) -> tuple[np.ndarray, ...]:
    """CFAR detections of a whole scene, in tiles with overlapping margins so memory stays
    bounded; returns centres, scores and the share of the scene taken as water.

    The scene is a folder holding VV_dB.tif and ``water_file`` (see ``read_onto``), which
    ``is_water`` turns into a water mask: by default xView3's bathymetry, below 0 m."""
    import rasterio
    from rasterio.windows import Window

    margin = cfar_options.get("background_px", 51)
    scene = rasterio.open(folder / "VV_dB.tif")
    height, width = scene.shape
    centres, scores, water_px = [], [], 0
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            y0, x0 = max(top - margin, 0), max(left - margin, 0)
            y1, x1 = min(top + tile + margin, height), min(left + tile + margin, width)
            window = Window(x0, y0, x1 - x0, y1 - y0)
            vv = read_band(folder / "VV_dB.tif", window)
            water = is_water(read_onto(folder / water_file, scene, window))
            core = (slice(top - y0, top - y0 + tile), slice(left - x0, left - x0 + tile))
            water_px += int(water[core].sum())
            found, found_scores = cfar(vv, water, **cfar_options)
            # A spot belongs to the tile whose core holds it, so overlaps don't count twice.
            rows, cols = found[:, 0] + y0, found[:, 1] + x0
            mine = (rows >= top) & (rows < top + tile) & (cols >= left) & (cols < left + tile)
            centres.append(np.stack([rows[mine], cols[mine]], 1))
            scores.append(found_scores[mine])
    scene.close()
    return np.concatenate(centres), np.concatenate(scores), water_px / (height * width)


def scan_all(folder: Path, models: dict, device, tile: int = 4096, margin: int = 64) -> dict:
    """What the baseline, at each of ``CONTRASTS_DB``, and trained detectors find on a scene's
    water, in one pass: per name an array ``(N, 4)`` of row, column, score (the baseline's in
    dB) and length in meters (the baseline's unknown). ``info`` tells about the scene."""
    from concurrent.futures import ThreadPoolExecutor

    import rasterio
    from rasterio.windows import Window

    from groundtruth.radar import decode, predict, scale

    found = {name: [np.zeros((0, 4))] for name in [f"cfar{db}" for db in CONTRASTS_DB] + [*models]}
    water_px = data_px = 0
    sea_db = []
    scene = rasterio.open(folder / "VV_dB.tif")
    height, width = scene.shape

    def baseline_spots(vv, water):
        contrast = contrast_map(vv, water)
        return {f"cfar{db}": spots_over(contrast, db) for db in CONTRASTS_DB}

    def bands(top, left):
        y0, x0 = max(top - margin, 0), max(left - margin, 0)
        y1, x1 = min(top + tile + margin, height), min(left + tile + margin, width)
        window = Window(x0, y0, x1 - x0, y1 - y0)
        water = read_onto(folder / "bathymetry.tif", scene, window) < 0
        vv, vh = (read_band(folder / f"{band}_dB.tif", window) for band in ("VV", "VH"))
        water &= np.isfinite(vv)
        spots = baseline_spots(vv, water) if water.any() else {}
        return y0, x0, vv, scale(vv, vh), water, spots

    tops = [(top, left) for top in range(0, height, tile) for left in range(0, width, tile)]
    # Tiles are read, and the baseline run, two ahead of the network: more would fill memory.
    with ThreadPoolExecutor(2) as pool:
        waiting = [pool.submit(bands, *at) for at in tops[:2]]
        for i, (top, left) in enumerate(tops):
            y0, x0, vv, image, water, spots = waiting.pop(0).result()
            if i + 2 < len(tops):
                waiting.append(pool.submit(bands, *tops[i + 2]))
            core = (slice(top - y0, top - y0 + tile), slice(left - x0, left - x0 + tile))
            water_px += int(water[core].sum())
            data_px += int(np.isfinite(vv[core]).sum())
            if not water.any():
                continue
            sea_db.append(vv[core][water[core]][::997])
            parts = {k: (c + 0.5, s, np.full(len(s), np.nan)) for k, (c, s) in spots.items()}
            for name, model in models.items():
                centres, lengths, scores = decode(
                    predict(model, image.astype(np.float32), device), FLOOR
                )
                at = np.minimum(centres.astype(int), np.array(water.shape) - 1)
                on = water[at[:, 0], at[:, 1]]
                parts[name] = (centres[on], scores[on], lengths[on])
            for name, (centres, scores, lengths) in parts.items():
                rows, cols = centres[:, 0] + y0, centres[:, 1] + x0
                mine = (rows >= top) & (rows < top + tile) & (cols >= left) & (cols < left + tile)
                found[name].append(np.stack([rows, cols, scores, lengths], 1)[mine])
    scene.close()
    sea = np.concatenate(sea_db) if sea_db else np.array([np.nan])
    info = {"water_km2": water_px * PIXEL_M**2 / 1e6, "water_share": water_px / max(data_px, 1)}
    info |= {"sea_vv_db": float(np.median(sea)), "height": height, "width": width}
    return {name: np.concatenate(parts) for name, parts in found.items()} | {"info": info}


def detect(args) -> None:
    import torch

    sys.path.insert(0, str(ROOT / "python"))
    from groundtruth.radar import RadarDetector

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models, thresholds = {}, {}
    for path in args.models:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        models[path.stem] = RadarDetector().to(device).eval()
        models[path.stem].load_state_dict(checkpoint["model"])
        thresholds[path.stem] = stored_threshold(checkpoint, path)
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in args.scenes.iterdir() if (p / "VV_dB.tif").exists()):
        found = scan_all(folder, models, device)
        info = found.pop("info") | {"thresholds": thresholds}
        # Written whole or not at all, so a file always holds a finished scene.
        part = args.out / f"{folder.name}.part.npz"
        np.savez_compressed(part, info=json.dumps(info), **found)
        part.rename(args.out / f"{folder.name}.npz")
        counts = {k: int((found[k][:, 2] >= t).sum()) for k, t in thresholds.items()}
        print(f"{folder.name}: {info['water_share']:.0%} water, sea at {info['sea_vv_db']:.1f} dB; "
              f"cfar10 {len(found['cfar10'])}, {counts}", flush=True)  # fmt: skip


def _score_file(job) -> dict:
    """The scores of a saved scene's detectors at each threshold, and which of its scored
    labels each finds at its own threshold (the baseline: at 10 dB)."""
    path, labels = job
    with np.load(path) as saved:
        info = json.loads(str(saved["info"]))
        found = {k: saved[k] for k in saved.files if k != "info"}
    scores = {("CFAR", float(db)): score(found[f"cfar{db}"][:, :2], labels) for db in CONTRASTS_DB}
    own = {name: (found[name], t) for name, t in info["thresholds"].items()}
    for name, (rows, threshold) in own.items():
        for t in sorted({round(0.05 * i, 2) for i in range(1, 20)} | {threshold}):
            scores[name, t] = score(rows[rows[:, 2] >= t][:, :2], labels)
    own = {"CFAR": (found["cfar10"], 10.0)} | own
    hits = {}
    for name, (rows, threshold) in own.items():
        _, scored, pairs = match(rows[rows[:, 2] >= threshold][:, :2], labels)
        hits[name] = np.isin(np.arange(len(scored)), pairs[:, 1])
    groups = {
        "vessel": labels.is_vessel,
        "not a vessel": ~labels.is_vessel,
        "vessel under 30 m": labels.is_vessel & (labels.lengths < 30),
        "vessel 30 to 100 m": labels.is_vessel & (labels.lengths >= 30) & (labels.lengths < 100),
        "vessel 100 m or more": labels.is_vessel & (labels.lengths >= 100),
        "vessel, length unknown": labels.is_vessel & np.isnan(labels.lengths),
        "within 2 km of the shore": labels.shore_km <= 2,
        "farther out, or unknown": ~(labels.shore_km <= 2),
    }
    recall = {
        (name, group): (int((hit & pick[scored]).sum()), int(pick[scored].sum()))
        for name, hit in hits.items()
        for group, pick in groups.items()
    }
    return {"scene": path.stem, "scores": scores, "recall": recall, "info": info,
            "own": {name: t for name, (_, t) in own.items()}}  # fmt: skip


def score_saved(args) -> None:
    from multiprocessing import Pool

    labels = read_labels(args.labels)
    jobs = [(p, labels[p.stem]) for p in sorted(args.detections.glob("*.npz")) if p.stem in labels]
    if not jobs:
        sys.exit(f"no saved scenes in {args.detections} that {args.labels} labels")
    with Pool(4) as pool:
        results = pool.map(_score_file, jobs, chunksize=1)
    km2 = sum(r["info"]["water_km2"] for r in results)
    print(f"{len(results)} of {len(labels)} labeled scenes, {km2:,.0f} km2 of water")
    for name, own in results[0]["own"].items():
        thresholds = [t for n, t in results[0]["scores"] if n == name]
        total = {
            t: sum((r["scores"][name, t] for r in results), Score(0, 0, 0)) for t in thresholds
        }
        best = max(thresholds, key=lambda t: total[t].f1)
        better = sum(r["scores"][name, own].f1 > r["scores"]["CFAR", 10.0].f1 for r in results)
        print(f"\n{name}\n  at its own threshold {own:g}: {total[own]}")
        print(f"  at the best on these scenes, {best:g}: {total[best]}")
        if name != "CFAR":
            print(f"  F1 above CFAR's at 10 dB in {better} of {len(results)} scenes")
        for group in [g for n, g in results[0]["recall"] if n == name]:
            hit, n = (sum(r["recall"][name, group][i] for r in results) for i in (0, 1))
            print(f"  {group:25s} {hit:5d} of {n:5d} ({hit / max(n, 1):.0%})")
        if args.curve:
            for t in thresholds:
                print(f"  {t:5g}: {total[t]}")


def baseline(args) -> None:
    labels = read_labels(args.labels) if args.labels else {}
    folders = sorted(p for p in args.scenes.iterdir() if (p / "VV_dB.tif").exists())
    if args.scene:
        folders = [p for p in folders if p.name in args.scene]
    if not folders:
        sys.exit(f"no scenes in {args.scenes} (folders holding VV_dB.tif)")
    total, rows_out = Score(0, 0, 0), []
    for folder in folders:
        centres, scores, water = scan_scene(folder, contrast_db=args.contrast_db)
        rows_out += [(folder.name, r, c, s) for (r, c), s in zip(centres, scores, strict=True)]
        line = f"{folder.name}: {len(centres)} detections, {water:.0%} water"
        if folder.name in labels:
            result = score(centres, labels[folder.name])
            total += result
            line += f"; {result}"
        print(line, flush=True)
    if labels:
        print(f"all {len(folders)} scenes: {total}")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["scene_id", "detect_scene_row", "detect_scene_column", "score"])
            out.writerows((s, int(r), int(c), round(float(v), 2)) for s, r, c, v in rows_out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("baseline", help="run the CFAR baseline on scenes, and score it")
    run.add_argument("scenes", type=Path, help="folder of scene folders")
    run.add_argument("--labels", type=Path, help="the split's label CSV")
    run.add_argument("--scene", nargs="+", help="only these scene IDs")
    run.add_argument("--contrast-db", type=float, default=10.0)
    run.add_argument("--save", type=Path, help="write the detections as CSV")
    run = commands.add_parser("detect", help="save the baseline's and models' detections")
    run.add_argument("scenes", type=Path, help="folder of scene folders")
    run.add_argument("--models", type=Path, nargs="*", default=[], help="trained checkpoints")
    run.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("score", help="score what `detect` saved")
    run.add_argument("detections", type=Path, help="folder that `detect` wrote")
    run.add_argument("--labels", type=Path, required=True, help="the split's label CSV")
    run.add_argument("--curve", action="store_true", help="print every threshold")
    args = parser.parse_args(argv)
    {"baseline": baseline, "detect": detect, "score": score_saved}[args.command](args)


if __name__ == "__main__":
    main()

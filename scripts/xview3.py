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
scene taken as water is printed so this can be checked.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIXEL_M = 10.0
TOLERANCE_M = 200.0
NODATA = -32768.0
SCORED = ("HIGH", "MEDIUM")


@dataclass
class Labels:
    """A scene's labels: pixel centres ``(N, 2)`` as row, column, and per label its
    confidence (HIGH, MEDIUM or LOW) and whether it is a vessel."""

    centres: np.ndarray
    confidence: np.ndarray
    is_vessel: np.ndarray


def read_labels(path: Path) -> dict[str, Labels]:
    """xView3 labels by scene ID, from a label CSV."""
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
        )
        for scene, rs in rows.items()
    }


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
    detections = np.asarray(detections, np.float64).reshape(-1, 2)
    low = np.flatnonzero(labels.confidence == "LOW")
    # xView3 pairs all detections with all labels, then drops those paired with LOW labels.
    dropped = {d for d, lab in _pairs(detections, labels.centres, tolerance_m) if lab in low}
    kept = detections[[i for i in range(len(detections)) if i not in dropped]]
    scored = labels.centres[np.isin(labels.confidence, SCORED)]
    found = len(_pairs(kept, scored, tolerance_m))
    return Score(found, len(kept) - found, len(scored) - found)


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
    from scipy import ndimage

    contrast = contrast_map(vv_db, water, background_px, guard_px)
    spots, n = ndimage.label(contrast >= contrast_db, np.ones((3, 3)))
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0)
    index = np.arange(1, n + 1)
    centres = np.array(ndimage.maximum_position(contrast, spots, index), np.float64)
    scores = np.asarray(ndimage.maximum(contrast, spots, index), np.float64)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if all(math.dist(centres[i], centres[j]) >= merge_px for j in keep):
            keep.append(i)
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


def scan_scene(
    folder: Path,
    tile: int = 4096,
    water_file: str = "bathymetry.tif",
    is_water=lambda depth: depth < 0,
    **cfar_options,
) -> tuple[np.ndarray, ...]:
    """CFAR detections of a whole scene, in tiles with overlapping margins so memory stays
    bounded; returns centres, scores and the share of the scene taken as water.

    The scene is a folder holding VV_dB.tif and, on the same grid, ``water_file``, which
    ``is_water`` turns into a water mask: by default xView3's bathymetry, below 0 m."""
    import rasterio
    from rasterio.windows import Window

    margin = cfar_options.get("background_px", 51)
    with rasterio.open(folder / "VV_dB.tif") as src:
        height, width = src.height, src.width
    centres, scores, water_px = [], [], 0
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            y0, x0 = max(top - margin, 0), max(left - margin, 0)
            y1, x1 = min(top + tile + margin, height), min(left + tile + margin, width)
            window = Window(x0, y0, x1 - x0, y1 - y0)
            vv = read_band(folder / "VV_dB.tif", window)
            water = is_water(read_band(folder / water_file, window))
            core = (slice(top - y0, top - y0 + tile), slice(left - x0, left - x0 + tile))
            water_px += int(water[core].sum())
            found, found_scores = cfar(vv, water, **cfar_options)
            # A spot belongs to the tile whose core holds it, so overlaps don't count twice.
            rows, cols = found[:, 0] + y0, found[:, 1] + x0
            mine = (rows >= top) & (rows < top + tile) & (cols >= left) & (cols < left + tile)
            centres.append(np.stack([rows[mine], cols[mine]], 1))
            scores.append(found_scores[mine])
    return np.concatenate(centres), np.concatenate(scores), water_px / (height * width)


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
    args = parser.parse_args(argv)
    baseline(args)


if __name__ == "__main__":
    main()

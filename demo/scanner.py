"""Scene scanning with an exported groundtruth model, using only NumPy and ONNX Runtime.

A Python port of the Rust runtime's ``scan`` (``crates/groundtruth/src/scan.rs`` and
``Classifier::scan``): windows are placed, scored and merged the same way, so it reports the
same detections as ``groundtruth scan --device cpu``. The web demo's build uses it to
precompute window scores, and its tests use it as the reference for ``demo/detect.js``.
``tests/test_demo_scanner.py`` checks it against the Rust CLI.

``Detector`` ports ``groundtruth planes`` in the same way (``crates/groundtruth/src/planes.rs``
and ``network.rs``): the plane detector, which sees a whole scene in tiles and marks each
plane with a box of its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Detection:
    label: str
    x: int
    y: int
    size: int
    score: float


class Model:
    """An ONNX tile classifier and its JSON sidecar (``planes.onnx`` + ``planes.json``)."""

    def __init__(self, onnx_path: Path, threads: int | None = None) -> None:
        onnx_path = Path(onnx_path)
        self.meta = json.loads(onnx_path.with_suffix(".json").read_text())
        if self.meta["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"{onnx_path}: unsupported schema version")
        self.tile_size: int = self.meta["tile_size"]
        self.threshold: float = self.meta["threshold"]
        self.label: str = self.meta["positive_label"]
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )
        self._input = self.meta["input"]["name"]
        self._output = self.meta["output"]["name"]

    def scores(self, tiles: np.ndarray) -> np.ndarray:
        """Score ``(N, size, size, 3)`` uint8 RGB tiles; returns ``N`` probabilities."""
        batch = tiles.transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255.0)
        return self._session.run([self._output], {self._input: batch})[0]


def axis_origins(length: int, size: int, stride: int) -> list[int]:
    """Window start positions along one axis; the last window is flush with the edge."""
    if size <= 0 or stride <= 0:
        raise ValueError("size and stride must be positive")
    if length < size:
        return []
    last = length - size
    origins = list(range(0, last + 1, stride))
    if origins[-1] != last:
        origins.append(last)
    return origins


def window_count(width: int, height: int, size: int, stride: int) -> int:
    return len(axis_origins(width, size, stride)) * len(axis_origins(height, size, stride))


def iou(a: Detection, b: Detection) -> float:
    def overlap(a0: int, a_len: int, b0: int, b_len: int) -> int:
        return max(0, min(a0 + a_len, b0 + b_len) - max(a0, b0))

    intersection = overlap(a.x, a.size, b.x, b.size) * overlap(a.y, a.size, b.y, b.size)
    union = a.size**2 + b.size**2 - intersection
    return 0.0 if union == 0 else intersection / union


def non_max_suppression(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Keep the best-scoring detection of each overlapping group, best first."""
    # Stable, like Rust's sort_by: equal scores keep their scan order.
    ordered = sorted(detections, key=lambda d: -d.score)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(iou(k, candidate) <= iou_threshold for k in kept):
            kept.append(candidate)
    return kept


def score_windows(
    model: Model, scene: np.ndarray, stride: int | None = None, batch_size: int = 256
) -> tuple[list[int], list[int], np.ndarray]:
    """Score every window of an ``(H, W, 3)`` uint8 scene.

    Returns the window origins along x and y, and a float32 ``(len(ys), len(xs))`` array of
    scores. The default stride is a quarter tile, as in the Rust CLI.
    """
    size = model.tile_size
    stride = stride if stride is not None else max(size // 4, 1)
    if scene.ndim != 3 or scene.shape[2] != 3 or scene.dtype != np.uint8:
        raise ValueError("scene must be an (H, W, 3) uint8 RGB array")
    height, width = scene.shape[:2]
    if width < size or height < size:
        raise ValueError(f"the scene is {width}x{height}; it must be at least {size}x{size}")
    xs = axis_origins(width, size, stride)
    ys = axis_origins(height, size, stride)
    windows = [(x, y) for y in ys for x in xs]  # row by row, like the Rust runtime
    scores = np.empty(len(windows), dtype=np.float32)
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        tiles = np.stack([scene[y : y + size, x : x + size] for x, y in batch])
        scores[start : start + len(batch)] = model.scores(tiles)
    return xs, ys, scores.reshape(len(ys), len(xs))


def detect(
    xs: list[int],
    ys: list[int],
    scores: np.ndarray,
    size: int,
    label: str,
    threshold: float,
    iou_threshold: float = 0.2,
) -> list[Detection]:
    """Keep the windows scoring at least ``threshold`` and merge overlapping ones."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold {threshold} is outside 0..=1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"IoU threshold {iou_threshold} is outside 0..=1")
    rows, cols = np.nonzero(scores >= np.float32(threshold))  # row-major: scan order
    candidates = [
        Detection(label, xs[c], ys[r], size, float(scores[r, c]))
        for r, c in zip(rows, cols, strict=True)
    ]
    return non_max_suppression(candidates, iou_threshold)


def scan(
    model: Model,
    scene: np.ndarray,
    stride: int | None = None,
    threshold: float | None = None,
    iou_threshold: float = 0.2,
) -> list[Detection]:
    """Slide the model's tile over an ``(H, W, 3)`` uint8 scene and return merged detections.

    Defaults match the Rust CLI: a stride of a quarter tile, the threshold stored with the
    model, and an IoU of 0.2 for merging.
    """
    threshold = threshold if threshold is not None else model.threshold
    if not 0.0 <= threshold <= 1.0:  # checked before the slow part
        raise ValueError(f"threshold {threshold} is outside 0..=1")
    xs, ys, scores = score_windows(model, scene, stride)
    return detect(xs, ys, scores, model.tile_size, model.label, threshold, iou_threshold)


# --- The plane detector ---------------------------------------------------------------------

DETECTOR_KIND = "plane-detector"
# The page keeps the peaks that score at least this much, for its threshold slider.
PEAK_FLOOR = 0.05


@dataclass(frozen=True)
class Plane:
    """A plane the detector found: the centre and the size of its box, in scene pixels."""

    label: str
    x: float
    y: float
    width: float
    height: float
    score: float


class Detector:
    """An ONNX plane detector and its JSON sidecar (``plane_detector.onnx`` + ``.json``)."""

    def __init__(self, onnx_path: Path, threads: int | None = None) -> None:
        onnx_path = Path(onnx_path)
        self.meta = json.loads(onnx_path.with_suffix(".json").read_text())
        if self.meta["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"{onnx_path}: unsupported schema version")
        if self.meta.get("kind") != DETECTOR_KIND:
            raise ValueError(f"{onnx_path} is no {DETECTOR_KIND}")
        self.threshold: float = self.meta["threshold"]
        self.label: str = self.meta["label"]
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )

    def cells(self, scene: np.ndarray) -> np.ndarray:
        """The network's output for an ``(H, W, 3)`` uint8 scene, put together from its
        tiles: float32 ``(5, ceil(H / stride), ceil(W / stride))``, with a cell's score, the
        offset of the plane's centre from the cell's corner (x, y, in cells) and its box's
        width and height in pixels.

        A tile is ``tile_size`` pixels a side. The network sees it with ``margin`` pixels
        around it where the scene has them, filled up with black to a multiple of
        ``multiple``, and only the tile's own cells are kept.
        """
        if scene.ndim != 3 or scene.shape[2] != 3 or scene.dtype != np.uint8:
            raise ValueError("scene must be an (H, W, 3) uint8 RGB array")
        size, margin = self.meta["tile_size"], self.meta["margin"]
        multiple, stride = self.meta["multiple"], self.meta["stride"]
        height, width = scene.shape[:2]
        rows, columns = -(-height // stride), -(-width // stride)
        cells = np.zeros((5, rows, columns), dtype=np.float32)
        names = self.meta["input"]["name"], self.meta["output"]["name"]

        def filled(length: int) -> int:
            return -(-length // multiple) * multiple

        for top in range(0, height, size):
            for left in range(0, width, size):
                y0, x0 = max(top - margin, 0), max(left - margin, 0)
                y1, x1 = min(top + size + margin, height), min(left + size + margin, width)
                seen = np.zeros((filled(y1 - y0), filled(x1 - x0), 3), dtype=np.uint8)
                seen[: y1 - y0, : x1 - x0] = scene[y0:y1, x0:x1]
                batch = seen.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0)
                out = self._session.run([names[1]], {names[0]: batch})[0][0]
                # The tile's own cells, in the scene's grid and in the network's output.
                own_rows = slice(top // stride, min((top + size) // stride, rows))
                own_columns = slice(left // stride, min((left + size) // stride, columns))
                out_rows = slice(own_rows.start - y0 // stride, own_rows.stop - y0 // stride)
                out_columns = slice(
                    own_columns.start - x0 // stride, own_columns.stop - x0 // stride
                )
                cells[:, own_rows, own_columns] = out[:, out_rows, out_columns]
        return cells

    def peaks(self, scene: np.ndarray, floor: float = PEAK_FLOOR) -> np.ndarray:
        return find_peaks(self.cells(scene), self.meta["stride"], floor)


def find_peaks(cells: np.ndarray, stride: int, floor: float = PEAK_FLOOR) -> np.ndarray:
    """The cells no neighbor outscores, scoring at least ``floor``: float32 ``(N, 5)``, the
    centre's x and y, the box's width and height and the score of each, best first."""
    scores = cells[0]
    around = np.pad(scores, 1, constant_values=-np.inf)
    rows, columns = scores.shape
    best = np.max([around[r : r + rows, c : c + columns] for r in range(3) for c in range(3)], 0)
    at_rows, at_columns = np.nonzero((scores >= np.float32(floor)) & (scores >= best))
    offset_x, offset_y, width, height = cells[1:, at_rows, at_columns].astype(np.float64)
    x, y = (at_columns + offset_x) * stride, (at_rows + offset_y) * stride
    found = np.stack([x, y, width, height, scores[at_rows, at_columns]], 1).astype(np.float32)
    # Stable, like Rust's sort_by: equal scores keep their order, row by row.
    return found[np.argsort(-found[:, 4], kind="stable")]


def planes(peaks: np.ndarray, label: str, threshold: float) -> list[Plane]:
    """The planes among a scene's peaks: those scoring at least ``threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold {threshold} is outside 0..=1")
    return [Plane(label, *map(float, p)) for p in peaks if p[4] >= np.float32(threshold)]

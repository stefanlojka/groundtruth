"""Scene scanning with an exported groundtruth model, using only NumPy and ONNX Runtime.

A Python port of the Rust runtime's ``scan`` (``crates/groundtruth/src/scan.rs`` and
``Classifier::scan``): windows are placed, scored and merged the same way, so it reports the
same detections as ``groundtruth scan --device cpu``. The web demo's build uses it to
precompute window scores, and its tests use it as the reference for ``demo/detect.js``.
``tests/test_demo_scanner.py`` checks it against the Rust CLI.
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

"""Whole scenes with every plane labeled: evaluating a scan, and cutting training tiles.

The scenes are RarePlanes airports shrunk to 3 m by ``scripts/rareplanes.py``: a PNG and a
JSON file per scene, the JSON giving each plane's box in pixels and its length. Planes
shorter than :data:`TARGET_LENGTH_M` are a few pixels across at 3 m; they are neither
expected to be found nor counted against a detection that lands on one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

TARGET_LENGTH_M = 20.0
# A detection finds a plane if its centre is this close to the plane's, or within half the
# plane's longer side for planes larger than that.
MATCH_RADIUS_PX = 10.0


@dataclass
class Scene:
    image_id: str
    location: str
    split: str
    image: np.ndarray  # (H, W, 3) uint8
    boxes: np.ndarray  # (N, 4) float: x0, y0, x1, y1 in pixels
    lengths: np.ndarray  # (N,) meters

    @property
    def centres(self) -> np.ndarray:
        return np.stack([self.boxes[:, [0, 2]].mean(1), self.boxes[:, [1, 3]].mean(1)], 1)

    @property
    def targets(self) -> np.ndarray:
        """Which planes are large enough to be found at 3 m."""
        return self.lengths >= TARGET_LENGTH_M


def load_scene(json_path: Path) -> Scene:
    info = json.loads(Path(json_path).read_text())
    image = np.array(Image.open(Path(json_path).with_suffix(".png")).convert("RGB"))
    boxes = np.array([p["box"] for p in info["planes"]], np.float64).reshape(-1, 4)
    lengths = np.array([p["length_m"] for p in info["planes"]], np.float64)
    return Scene(info["image_id"], info["location"], info["split"], image, boxes, lengths)


def load_scenes(root: Path, split: str) -> list[Scene]:
    paths = sorted((Path(root) / split).glob("*.json"))
    if not paths:
        raise FileNotFoundError(
            f"no scenes in {Path(root) / split}; run scripts/rareplanes.py fetch and prepare"
        )
    return [load_scene(p) for p in paths]


@dataclass
class SceneResult:
    """Detections of one scene, each marked as finding a plane, landing on a small plane
    (ignored) or neither (a false positive), and how many planes there were to find."""

    scores: np.ndarray
    found: np.ndarray  # bool per detection
    ignored: np.ndarray  # bool per detection
    targets: int
    missed: list[int] = field(default_factory=list)  # indices of target planes not found


def match(centres: np.ndarray, scores: np.ndarray, scene: Scene) -> SceneResult:
    """Pair detections with planes one to one, best-scoring detection first.

    ``centres`` is ``(M, 2)`` x, y in pixels. A detection takes the nearest unclaimed target
    plane within reach; failing that, it is ignored if it lies within reach of a small plane.
    """
    centres = np.asarray(centres, np.float64).reshape(-1, 2)
    scores = np.asarray(scores, np.float64).reshape(-1)
    plane_xy = scene.centres if len(scene.boxes) else np.zeros((0, 2))
    sides = np.maximum(scene.boxes[:, 2] - scene.boxes[:, 0], scene.boxes[:, 3] - scene.boxes[:, 1])
    reach = np.maximum(MATCH_RADIUS_PX, sides / 2)
    is_target = scene.targets
    claimed = np.zeros(len(plane_xy), bool)
    found = np.zeros(len(scores), bool)
    ignored = np.zeros(len(scores), bool)
    for i in np.argsort(-scores, kind="stable"):
        distance = np.hypot(*(plane_xy - centres[i]).T) if len(plane_xy) else np.zeros(0)
        near = distance <= reach
        free = near & is_target & ~claimed
        if free.any():
            j = np.flatnonzero(free)[np.argmin(distance[free])]
            claimed[j] = found[i] = True
        elif (near & ~is_target).any():
            # On a small plane. A second detection of a plane already found is false.
            ignored[i] = True
    missed = [int(j) for j in np.flatnonzero(is_target & ~claimed)]
    return SceneResult(scores, found, ignored, int(is_target.sum()), missed)


@dataclass
class Summary:
    targets: int
    found: int
    false_positives: int
    average_precision: float

    @property
    def recall(self) -> float:
        return self.found / self.targets if self.targets else 0.0

    @property
    def precision(self) -> float:
        counted = self.found + self.false_positives
        return self.found / counted if counted else 1.0

    def __str__(self) -> str:
        return (
            f"found {self.found} of {self.targets} planes (recall {self.recall:.3f}), "
            f"{self.false_positives} false (precision {self.precision:.3f}), "
            f"AP {self.average_precision:.3f}"
        )


def summarize(results: list[SceneResult], threshold: float) -> Summary:
    """Recall and precision at ``threshold``, and average precision over all scores.

    Average precision pools every scene's detections, sorted by score, and averages the
    precision reached at each plane found; planes never found count as zero.
    """
    targets = sum(r.targets for r in results)
    scores = np.concatenate([r.scores for r in results]) if results else np.zeros(0)
    found = np.concatenate([r.found for r in results]) if results else np.zeros(0, bool)
    ignored = np.concatenate([r.ignored for r in results]) if results else np.zeros(0, bool)
    keep = ~ignored
    scores, found = scores[keep], found[keep]
    above = scores >= threshold
    order = np.argsort(-scores, kind="stable")
    hits = found[order]
    precision_at = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    ap = float(precision_at[hits].sum() / targets) if targets else 0.0
    return Summary(targets, int(found[above].sum()), int((~found[above]).sum()), ap)


def mostly_blank(tile: np.ndarray) -> bool:
    """True if over a tenth of the tile is pure black: outside the imaged area."""
    return (tile.max(axis=-1) == 0).mean() > 0.1


def _snap(c: float, size: int) -> float:
    """The centre of the tile :func:`_cut` cuts around ``c``: tiles start on whole pixels."""
    return round(c - size / 2) + size / 2


def _cut(scene: Scene, cx: float, cy: float, size: int) -> np.ndarray | None:
    """The ``size`` px tile centred on (cx, cy), unless it leaves the scene or is mostly blank."""
    h, w = scene.image.shape[:2]
    x, y = round(cx - size / 2), round(cy - size / 2)
    if x < 0 or y < 0 or x + size > w or y + size > h:
        return None
    tile = scene.image[y : y + size, x : x + size]
    return None if mostly_blank(tile) else tile


def _clear_of_planes(scene: Scene, cx: float, cy: float, margin: float) -> bool:
    """True if no plane, large or small, has its centre within ``margin`` px (each axis)."""
    if not len(scene.boxes):
        return True
    return bool((np.abs(scene.centres - (cx, cy)).max(1) > margin).all())


def classifier_tiles(
    scenes: list[Scene], size: int, seed: int = 0, negatives_per_plane: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Cut ``size`` px training tiles from labeled scenes, PlanesNet-style.

    A positive is centred on a target plane, give or take a tenth of the tile. For each,
    ``negatives_per_plane`` negatives follow: one partial plane, a target plane's centre
    well off the middle of the tile, and the rest random ground, no plane centre anywhere
    near. No negative has any plane's centre, large or small, near its middle.
    """
    rng = np.random.default_rng(seed)
    images, labels = [], []
    jitter = max(1, size // 10)
    for scene in scenes:
        h, w = scene.image.shape[:2]
        for cx, cy in scene.centres[scene.targets]:
            dx, dy = rng.integers(-jitter, jitter + 1, size=2)
            tile = _cut(scene, cx + dx, cy + dy, size)
            if tile is None:
                continue
            images.append(tile)
            labels.append(1)
            # A partial plane: its centre 40-55% of a tile away from the middle.
            angle = rng.uniform(0, 2 * np.pi)
            reach = rng.uniform(0.4, 0.55) * size
            px = _snap(cx + reach * np.cos(angle), size)
            py = _snap(cy + reach * np.sin(angle), size)
            tile = _cut(scene, px, py, size)
            if tile is not None and _clear_of_planes(scene, px, py, 0.3 * size):
                images.append(tile)
                labels.append(0)
            for _ in range(negatives_per_plane - 1):
                for _attempt in range(20):
                    rx = _snap(rng.uniform(size / 2, w - size / 2), size)
                    ry = _snap(rng.uniform(size / 2, h - size / 2), size)
                    tile = _cut(scene, rx, ry, size)
                    if tile is not None and _clear_of_planes(scene, rx, ry, 0.75 * size):
                        images.append(tile)
                        labels.append(0)
                        break
    if not images:
        return np.zeros((0, size, size, 3), np.uint8), np.zeros(0, np.uint8)
    return np.stack(images), np.array(labels, np.uint8)

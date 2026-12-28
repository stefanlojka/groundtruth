"""A plane detector: finds each plane's centre and box in a whole 3 m scene.

The tile classifiers answer "is there a plane in this 20 px window?", so a scan has to slide
them across the scene, and planes parked close together blur into one another's windows.
This network looks at the whole scene at once, CenterNet-style (Zhou et al., "Objects as
Points", 2019): every 2 px it predicts how likely a plane's centre is there, where exactly,
and how large the plane's box is. A plane is a local peak of that heatmap.

The backbone is the same ImageNet ResNet-18 as the classifier's. The scene is upscaled 2x
first, for the same reason the classifier upscales its tiles, and features from three depths
are added up at the finest one (a small feature pyramid), so that even a 7 px plane gets a
peak of its own. It is trained on random crops, mostly around planes, in any of the eight
orientations, with wide changes of brightness, haze and sharpness (see photometric): of the
RarePlanes scenes (scripts/rareplanes.py), of mosaics of PlanesNet tiles, and optionally of
PlanetScope scenes labeled by the planes models (scripts/planet_labels.py) and of other
labeled airport scenes, such as EarthView's (scripts/earthview.py).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .model import IMAGENET_MEAN, IMAGENET_STD
from .scenes import Scene, load_scenes, match, summarize

STRIDE = 2  # scene pixels per heatmap cell
MULTIPLE = 8  # the network's input sides must be multiples of this
TILE = 512  # a scene goes through the network in squares of this many pixels,
MARGIN = 32  # of which this many on each side only give their neighbors context
HEAT, OFFSET, SIZE = slice(0, 1), slice(1, 3), slice(3, 5)


class PlaneDetector(nn.Module):
    """Input ``(N, 3, H, W)`` RGB in ``[0, 1]``, H and W multiples of 8. Output
    ``(N, 5, H/2, W/2)``: centre logit, the centre's offset within the cell (x, y, in cells),
    and the log of the box's width and height in scene pixels."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (64, 128, 256))
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 5, 1),
        )
        # Start by calling almost every cell empty, as almost every cell is (CenterNet).
        nn.init.constant_(self.head[-1].bias[HEAT], -math.log((1 - 0.01) / 0.01))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images, scale_factor=2, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        c1 = self.layer1(self.stem(x))  # 1/4 of the upscaled scene: one cell per 2 px
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        size = c1.shape[-2:]
        p = self.lateral[0](c1)
        p = p + F.interpolate(self.lateral[1](c2), size=size, mode="nearest")
        p = p + F.interpolate(self.lateral[2](c3), size=size, mode="nearest")
        return self.head(p)

    def new_parameters(self) -> list[nn.Parameter]:
        return [*self.lateral.parameters(), *self.head.parameters()]

    def pretrained_parameters(self) -> list[nn.Parameter]:
        new = {id(p) for p in self.new_parameters()}
        return [p for p in self.parameters() if id(p) not in new]


class ExportModel(nn.Module):
    """The network as the command-line tool and the web demo run it. Output
    ``(N, 5, H/2, W/2)``: score, the centre's offset within the cell (x, y, in cells), and the
    box's width and height in scene pixels."""

    def __init__(self, detector: PlaneDetector):
        super().__init__()
        self.detector = detector

    def forward(self, scene: torch.Tensor) -> torch.Tensor:
        out = self.detector(scene)
        return torch.cat([out[:, HEAT].sigmoid(), out[:, OFFSET], out[:, SIZE].exp()], 1)


# --- targets ---------------------------------------------------------------------------


def targets(
    boxes: np.ndarray,
    is_target: np.ndarray,
    height: int,
    width: int,
    sized: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training targets for a crop of ``height`` x ``width`` scene pixels.

    Returns the heatmap ``(h, w)``: 1 at each plane's centre cell, falling off as a Gaussian
    a sixth of the plane's size wide; the loss weight ``(h, w)``: 0 around small planes,
    which are neither to be found nor to be called empty; and, per cell holding a centre,
    a mask ``(h, w)`` and the regression target ``(4, h, w)``: offset x, y and log w, h.
    Boxes are ``(N, 4)`` x0, y0, x1, y1 in crop pixels; planes may lie partly outside.
    Where ``sized`` is False only the centre is known (roughly), so the plane's regression
    target is NaN, which the loss leaves out.
    """
    sized = np.ones(len(boxes), bool) if sized is None else sized
    h, w = height // STRIDE, width // STRIDE
    heat = np.zeros((h, w), np.float32)
    weight = np.ones((h, w), np.float32)
    has_centre = np.zeros((h, w), bool)
    regression = np.zeros((4, h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for (x0, y0, x1, y1), wanted, known in zip(boxes, is_target, sized, strict=True):
        cx, cy = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE
        col, row = math.floor(cx), math.floor(cy)
        side = max(x1 - x0, y1 - y0) / STRIDE
        if not wanted:
            radius = max(2.0, side / 2)
            weight[(xs - cx) ** 2 + (ys - cy) ** 2 <= radius**2] = 0
            continue
        sigma = max(0.8, side / 6)
        bump = np.exp(-((xs - col) ** 2 + (ys - row) ** 2) / (2 * sigma**2))
        heat = np.maximum(heat, bump.astype(np.float32))  # float32: Apple GPUs lack float64
        if 0 <= col < w and 0 <= row < h:
            has_centre[row, col] = True
            regression[:, row, col] = (
                (cx - col, cy - row, math.log(max(x1 - x0, 1.0)), math.log(max(y1 - y0, 1.0)))
                if known
                else np.nan
            )
    weight[has_centre] = 1  # a plane's own centre counts even next to a small plane
    return heat, weight, has_centre, regression


def focal_loss(logits: torch.Tensor, heat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss, averaged over the planes."""
    positive = (heat >= 1.0).float() * weight
    negative = (heat < 1.0).float() * weight
    log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
    p = log_p.exp()
    pos = (log_p * (1 - p) ** 2 * positive).sum()
    neg = (log_not_p * p**2 * (1 - heat) ** 4 * negative).sum()
    return -(pos + neg) / positive.sum().clamp(min=1.0)


def detector_loss(
    output: torch.Tensor, heat: torch.Tensor, weight: torch.Tensor, has_centre, regression
) -> tuple[torch.Tensor, dict[str, float]]:
    heat_loss = focal_loss(output[:, 0], heat, weight)
    mask = (has_centre & regression[:, 0].isfinite()).unsqueeze(1).float()
    count = mask.sum().clamp(min=1.0)
    regression = regression.nan_to_num(0.0)
    offset_loss = (F.l1_loss(output[:, OFFSET], regression[:, :2], reduction="none") * mask).sum()
    size_loss = (F.l1_loss(output[:, SIZE], regression[:, 2:], reduction="none") * mask).sum()
    total = heat_loss + (offset_loss + size_loss) / count
    return total, {
        "heat": heat_loss.item(),
        "offset": (offset_loss / count).item(),
        "size": (size_loss / count).item(),
    }


# --- inference -------------------------------------------------------------------------


def decode(output: torch.Tensor, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Peaks of one ``(5, h, w)`` output scoring at least ``floor``: centres ``(M, 2)`` and
    box sizes ``(M, 2)`` in scene pixels, and scores ``(M,)``, best first."""
    heat = torch.sigmoid(output[HEAT])
    peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= floor)
    _, rows, cols = torch.nonzero(peaks, as_tuple=True)
    scores = heat[0, rows, cols]
    order = torch.argsort(scores, descending=True)
    rows, cols, scores = rows[order], cols[order], scores[order]
    cx = (cols + output[1, rows, cols]) * STRIDE
    cy = (rows + output[2, rows, cols]) * STRIDE
    sizes = torch.stack([output[3, rows, cols], output[4, rows, cols]], 1).exp()
    centres = torch.stack([cx, cy], 1)
    return centres.cpu().numpy(), sizes.cpu().numpy(), scores.cpu().numpy()


@torch.no_grad()
def predict_scene(
    model: PlaneDetector,
    image: np.ndarray,
    device: torch.device,
    tile: int = TILE,
    margin: int = MARGIN,
) -> torch.Tensor:
    """The ``(5, H/2, W/2)`` output for a whole ``(H, W, 3)`` uint8 scene, run in overlapping
    tiles so that large scenes fit in memory; each tile keeps only its middle."""
    model.eval()
    h, w = image.shape[:2]
    full = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1).float() / 255
    out_h, out_w = math.ceil(h / STRIDE), math.ceil(w / STRIDE)
    out = torch.zeros((5, out_h, out_w), device=device)
    core = tile - 2 * margin
    for y in range(0, h, core):
        for x in range(0, w, core):
            # The input reaches `margin` px past the core on every side, within the scene.
            x0, y0 = max(x - margin, 0), max(y - margin, 0)
            x1, y1 = min(x + core + margin, w), min(y + core + margin, h)
            crop = full[:, y0:y1, x0:x1]
            pad_w, pad_h = (-crop.shape[2]) % MULTIPLE, (-crop.shape[1]) % MULTIPLE
            crop = F.pad(crop, (0, pad_w, 0, pad_h))
            result = model(crop.unsqueeze(0))[0]
            cy0, cx0 = y // STRIDE, x // STRIDE
            cy1, cx1 = min(y + core, h + 1) // STRIDE, min(x + core, w + 1) // STRIDE
            cy1, cx1 = min(cy1, out_h), min(cx1, out_w)
            oy, ox = (y - y0) // STRIDE, (x - x0) // STRIDE
            out[:, cy0:cy1, cx0:cx1] = result[:, oy : oy + cy1 - cy0, ox : ox + cx1 - cx0]
    return out


def scene_detections(
    model: PlaneDetector, image: np.ndarray, device: torch.device, floor: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Centres ``(M, 2)`` and scores ``(M,)`` of the planes found in a scene."""
    centres, _, scores = decode(predict_scene(model, image, device), floor)
    return centres, scores


def scene_boxes(model, image, device, threshold: float) -> list[dict]:
    """Planes found in a scene, as boxes in pixels with their scores."""
    centres, sizes, scores = decode(predict_scene(model, image, device), threshold)
    return [
        {"box": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], "score": float(s)}
        for (cx, cy), (bw, bh), s in zip(centres, sizes, scores, strict=True)
    ]


# --- training --------------------------------------------------------------------------

PSEUDO_PLANE_PX = 12  # the nominal box of a pseudo-labeled plane, as of a PlanesNet plane
PSEUDO_DOUBT_PX = 20  # the box around a detection neither trusted nor ruled out


def pseudo_labels(
    first: tuple[np.ndarray, np.ndarray, float],
    second: tuple[np.ndarray, np.ndarray, float],
    *,
    doubt: float = 0.5,
    reach: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Label a scene with the detections of two models: ``(centres, scores, threshold)``.

    A plane is where one model scores at or above its threshold and the other at least
    ``doubt`` times its own, within ``reach`` px, at the first model's centre: one model
    alone mistakes boat wakes and rooftops for planes, but where it is sure, the other
    rarely sees nothing. Any other detection scoring at least ``doubt`` times its model's
    threshold marks a doubtful spot, which training leaves out. The rest of the scene is
    taken as ground. Returns boxes ``(N, 4)`` and lengths ``(N,)`` for a :class:`Scene`:
    30 m for planes, 0 m (not a target) for doubtful spots.
    """
    (xy1, s1, t1), (xy2, s2, t2) = first, second
    keep1, keep2 = s1 >= doubt * t1, s2 >= doubt * t2
    xy1, s1, xy2, s2 = xy1[keep1], s1[keep1], xy2[keep2], s2[keep2]
    close = np.hypot(*(xy1[:, None] - xy2[None]).transpose(2, 0, 1)) <= reach
    sure = (s1 >= t1)[:, None] | (s2 >= t2)[None]
    is_plane = (close & sure).any(1)
    planes = xy1[is_plane].reshape(-1, 2)
    doubtful = np.concatenate([xy1[~is_plane], xy2]).reshape(-1, 2)
    if len(planes) and len(doubtful):
        near = np.hypot(*(doubtful[:, None] - planes[None]).transpose(2, 0, 1)).min(1)
        doubtful = doubtful[near > reach]

    def boxes(centres, side):
        return np.concatenate([centres - side / 2, centres + side / 2], 1).reshape(-1, 4)

    return (
        np.concatenate([boxes(planes, PSEUDO_PLANE_PX), boxes(doubtful, PSEUDO_DOUBT_PX)]),
        np.concatenate([np.full(len(planes), 30.0), np.zeros(len(doubtful))]),
    )


@dataclass
class DetectorConfig:
    epochs: int = 30
    crops_per_epoch: int = 3000
    crop: int = 160
    batch_size: int = 24
    new_lr: float = 2e-3
    pretrained_lr: float = 5e-4
    weight_decay: float = 1e-4
    around_planes: float = 0.7  # share of crops chosen to hold a plane
    # Share of crops that are mosaics of PlanesNet training tiles: real PlanetScope pixels,
    # each plane tile giving a plane's centre but not its size.
    planesnet_share: float = 0.3
    # Share of crops cut from PlanetScope scenes labeled by the planes models themselves
    # (pseudo_labels): real Planet airports, planes given by their centres only.
    planet_share: float = 0.0
    val_share: float = 0.15  # of training airports, held out to pick the epoch and threshold
    seed: int = 0
    device: str = "auto"


def is_val_location(location: str, share: float) -> bool:
    digest = hashlib.sha256(f"rareplanes-val:{location}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


def training_scenes(roots: list[Path], val_share: float) -> tuple[list[Scene], list[Scene]]:
    """The training scenes of every root, and those held out to pick the epoch and the
    threshold: all the scenes of ``val_share`` of the locations, by the same rule in each
    root, so no airport is on both sides."""
    scenes = [s for root in roots for s in load_scenes(root, "train")]
    val = [s for s in scenes if is_val_location(s.location, val_share)]
    train = [s for s in scenes if not is_val_location(s.location, val_share)]
    return train, val


def dihedral(image: np.ndarray, boxes: np.ndarray, turns: int, flip: bool):
    """Turn a square crop ``turns`` quarter turns anticlockwise, after a left-right flip if
    ``flip``, moving its boxes along."""
    size = image.shape[0]
    boxes = boxes.copy()
    if flip:
        image = image[:, ::-1]
        boxes[:, [0, 2]] = size - boxes[:, [2, 0]]
    for _ in range(turns):
        image = np.rot90(image)
        # np.rot90 sends pixel (x, y) to (y, size - x).
        x0, y0, x1, y1 = boxes.T.copy()
        boxes = np.stack([y0, size - x1, y1, size - x0], 1)
    return np.ascontiguousarray(image), boxes


class _ScenePool:
    """Scenes to crop from: their planes, and each scene's share of the total area."""

    def __init__(self, scenes: list[Scene]):
        self.scenes = scenes
        self.planes = [(i, j) for i, s in enumerate(scenes) for j in np.flatnonzero(s.targets)]
        areas = np.array([s.image.shape[0] * s.image.shape[1] for s in scenes], np.float64)
        self.area_share = areas / areas.sum() if scenes else areas


class CropSampler:
    """Random training crops from labeled scenes, with their targets."""

    def __init__(
        self,
        scenes: list[Scene],
        config: DetectorConfig,
        rng: np.random.Generator,
        tiles: tuple[np.ndarray, np.ndarray] | None = None,
        planet: list[Scene] | None = None,
    ):
        self.config, self.rng, self.tiles = config, rng, tiles
        self.scenes, self.planet = _ScenePool(scenes), _ScenePool(planet or [])

    def mosaic(self):
        """A crop tiled with random PlanesNet tiles; a plane tile has a plane at its middle."""
        images, labels = self.tiles
        size = images.shape[1]
        per_side = self.config.crop // size
        picks = self.rng.integers(len(images), size=per_side**2)
        rows = [
            np.concatenate(list(images[picks[r * per_side : (r + 1) * per_side]]), 1)
            for r in range(per_side)
        ]
        image = np.zeros((self.config.crop, self.config.crop, 3), np.uint8)
        grid = np.concatenate(rows, 0)
        image[: grid.shape[0], : grid.shape[1]] = grid
        boxes = []
        for k in np.flatnonzero(labels[picks]):
            cx, cy = (k % per_side + 0.5) * size, (k // per_side + 0.5) * size
            boxes.append((cx - 6, cy - 6, cx + 6, cy + 6))  # a nominal 12 px box
        boxes = np.array(boxes, np.float64).reshape(-1, 4)
        image, boxes = dihedral(
            image, boxes, int(self.rng.integers(4)), bool(self.rng.random() < 0.5)
        )
        planes = np.ones(len(boxes), bool)
        return image, targets(boxes, planes, image.shape[0], image.shape[1], sized=~planes)

    def crop(self):
        draw = self.rng.random()
        if self.tiles is not None and draw < self.config.planesnet_share:
            return self.mosaic()
        if self.planet.scenes and draw < self.config.planesnet_share + self.config.planet_share:
            return self.scene_crop(self.planet, sized=False)
        return self.scene_crop(self.scenes, sized=True)

    def scene_crop(self, pool: _ScenePool, sized: bool):
        c, rng = self.config.crop, self.rng
        if pool.planes and rng.random() < self.config.around_planes:
            i, j = pool.planes[rng.integers(len(pool.planes))]
            scene = pool.scenes[i]
            cx, cy = scene.centres[j]
            x = int(cx - rng.uniform(0.1, 0.9) * c)
            y = int(cy - rng.uniform(0.1, 0.9) * c)
        else:
            scene = pool.scenes[rng.choice(len(pool.scenes), p=pool.area_share)]
            h, w = scene.image.shape[:2]
            x, y = int(rng.integers(0, max(w - c, 0) + 1)), int(rng.integers(0, max(h - c, 0) + 1))
        h, w = scene.image.shape[:2]
        x, y = min(max(x, 0), max(w - c, 0)), min(max(y, 0), max(h - c, 0))
        image = np.zeros((c, c, 3), np.uint8)
        part = scene.image[y : y + c, x : x + c]
        image[: part.shape[0], : part.shape[1]] = part
        boxes = scene.boxes - (x, y, x, y)
        image, boxes = dihedral(image, boxes, int(rng.integers(4)), bool(rng.random() < 0.5))
        known = np.full(len(boxes), sized)
        return image, targets(boxes, scene.targets, c, c, sized=known)

    def batch(self, n: int, device: torch.device):
        crops = [self.crop() for _ in range(n)]
        images = torch.from_numpy(np.stack([im for im, _ in crops])).to(device)
        heat, weight, has_centre, regression = (
            torch.from_numpy(np.stack([t[k] for _, t in crops])).to(device) for k in range(4)
        )
        return images, heat, weight, has_centre, regression


def photometric(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Tone, haze, contrast, color balance and sharpness changes, per crop.

    The ranges are wide on purpose. Shrunk WorldView-3 scenes are dark (median RGB about
    55, 43, 32) and crisp; PlanetScope scenes are about three times brighter (about 176,
    156, 128), hazier and softer. The crops have to cover both, and what lies between.
    """
    n = x.shape[0]

    def uniform(low, high, *shape):
        return (low + (high - low) * torch.rand(n, *shape, generator=gen)).to(x.device)

    # A gamma below 1 brightens: 0.25 lifts a median of 0.2 to about 0.67.
    x = x.clamp(min=1e-4) ** torch.exp(uniform(math.log(0.25), math.log(1.1), 1, 1, 1))
    haze = uniform(0.0, 0.4, 1, 1, 1)
    x = x * (1 - haze) + haze * uniform(0.6, 0.9, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * uniform(0.85, 1.15, 1, 1, 1) + mean
    x = x * uniform(0.85, 1.15, 1, 1, 1) * uniform(0.95, 1.05, 3, 1, 1)
    # Blur most crops by a Gaussian of up to 1.5 px, as a softer sensor would.
    sigma = 1.5 * torch.rand(n, generator=gen) * (torch.rand(n, generator=gen) < 0.75)
    taps = torch.arange(-2, 3, dtype=torch.float32)
    kernels = torch.exp(-(taps**2) / (2 * sigma.clamp(min=1e-3).view(n, 1) ** 2))
    kernels = (kernels / kernels.sum(1, keepdim=True)).to(x.device)
    kx = kernels.view(n, 1, 1, 5).repeat_interleave(3, 0)
    ky = kernels.view(n, 1, 5, 1).repeat_interleave(3, 0)
    flat = x.reshape(1, n * 3, *x.shape[2:])
    flat = F.conv2d(F.pad(flat, (2, 2, 0, 0), mode="reflect"), kx, groups=n * 3)
    flat = F.conv2d(F.pad(flat, (0, 0, 2, 2), mode="reflect"), ky, groups=n * 3)
    return flat.reshape(x.shape).clamp(0, 1)


def best_f1_threshold(results, floor: float) -> float:
    """The score threshold with the highest F1 over the pooled detections of ``results``."""
    best = (-1.0, floor)
    for t in np.unique(np.concatenate([r.scores for r in results] + [np.array([floor])])):
        s = summarize(results, float(t))
        f1 = 2 * s.found / (2 * s.found + s.false_positives + (s.targets - s.found) or 1)
        best = max(best, (f1, float(t)))
    return best[1]


@dataclass
class DetectorResult:
    config: DetectorConfig
    state_dict: dict[str, torch.Tensor]
    threshold: float
    val: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)


def evaluate_scenes(model, scenes: list[Scene], device, floor: float = 0.05):
    return [match(*scene_detections(model, s.image, device, floor), s) for s in scenes]


def train_detector(
    config: DetectorConfig,
    scenes_dir: Path,
    *,
    more_scenes: tuple[Path, ...] = (),
    tiles_dir: Path | None = None,
    planet_dir: Path | None = None,
    log=print,
) -> DetectorResult:
    """Train on the scenes in ``scenes_dir`` and in each of ``more_scenes``: directories of
    scenes with every plane boxed, pooled, so a crop around a plane is as likely from one
    plane as from another."""
    from .train import pick_device

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    gen = torch.Generator().manual_seed(config.seed)
    device = pick_device(config.device)
    train, val = training_scenes([scenes_dir, *more_scenes], config.val_share)
    if not train or not val:
        raise ValueError("too few airports to hold some out for validation")
    count = sum(int(s.targets.sum()) for s in train), sum(int(s.targets.sum()) for s in val)
    log(f"train: {len(train)} scenes, {count[0]} planes; val: {len(val)} scenes, {count[1]} planes")

    model = PlaneDetector(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.new_parameters(), "lr": config.new_lr},
            {"params": model.pretrained_parameters(), "lr": config.pretrained_lr},
        ],
        weight_decay=config.weight_decay,
    )
    steps = config.crops_per_epoch // config.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[config.new_lr, config.pretrained_lr],
        total_steps=config.epochs * steps,
        pct_start=0.15,
    )
    tiles = None
    if config.planesnet_share > 0:
        from .data import load_tiles

        if tiles_dir is None:
            raise ValueError("planesnet_share needs the PlanesNet tiles: pass tiles_dir")
        # The training split only: PlanesNet's test tiles stay unseen, as for the classifier.
        tiles = load_tiles("planes", tiles_dir).subset("train", 0)
        log(f"PlanesNet mosaics: {config.planesnet_share:.0%} of crops, from {len(tiles[0])} tiles")
    planet = None
    if config.planet_share > 0:
        if planet_dir is None:
            raise ValueError("planet_share needs pseudo-labeled scenes: pass planet_dir")
        planet = load_scenes(planet_dir, "train")
        planes = sum(int(s.targets.sum()) for s in planet)
        log(f"Planet: {config.planet_share:.0%} of crops, {len(planet)} scenes, {planes} planes")
    sampler = CropSampler(train, config, rng, tiles, planet)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        totals: dict[str, float] = {}
        for _ in range(steps):
            images, heat, weight, has_centre, regression = sampler.batch(config.batch_size, device)
            x = photometric(images.permute(0, 3, 1, 2).float() / 255, gen)
            loss, parts = detector_loss(model(x), heat, weight, has_centre, regression)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + v / steps
        val_summary = summarize(evaluate_scenes(model, val, device), 0.5)
        record = {"epoch": epoch, **totals, "val_ap": val_summary.average_precision}
        record["seconds"] = time.perf_counter() - started
        history.append(record)
        marker = ""
        if val_summary.average_precision > best:
            best = val_summary.average_precision
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = "  *"
        log(
            f"epoch {epoch:>2}/{config.epochs}  heat {totals['heat']:.3f}  "
            f"offset {totals['offset']:.3f}  size {totals['size']:.3f}  "
            f"val AP {val_summary.average_precision:.3f}  {record['seconds']:.0f}s{marker}"
        )
    model.load_state_dict(best_state)
    results = evaluate_scenes(model, val, device)
    threshold = best_f1_threshold(results, 0.05)
    summary = summarize(results, threshold)
    log(f"validation at threshold {threshold:.3f}: {summary}")
    return DetectorResult(
        config,
        best_state,
        threshold,
        {
            "recall": summary.recall,
            "precision": summary.precision,
            "average_precision": summary.average_precision,
        },
        history,
    )


def save_detector(result: DetectorResult, path: Path, trained_on: tuple[str, ...] = ()) -> Path:
    """Save a training's result. ``trained_on`` names the datasets it learned from, which
    an export credits (see ``export.DETECTOR_CREDITS``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(result.config),
            "state_dict": result.state_dict,
            "threshold": result.threshold,
            "val": result.val,
            "history": result.history,
            "trained_on": list(trained_on),
        },
        path,
    )
    return path


def load_detector(path: Path) -> tuple[PlaneDetector, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PlaneDetector(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint

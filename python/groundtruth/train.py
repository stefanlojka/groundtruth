"""Fine-tuning loop.

The datasets are small enough to keep entirely on the GPU as ``uint8`` tensors, so there is
no ``DataLoader``: batches are index slices and augmentation runs on the device.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics as M
from .data import DATASETS, TileSet, load_tiles
from .model import DEFAULT_INPUT_SIZE, TileClassifier


@dataclass
class TrainConfig:
    task: str
    arch: str = "resnet18"
    input_size: int | None = None  # None -> DEFAULT_INPUT_SIZE[task]
    epochs: int = 12
    batch_size: int = 128
    head_lr: float = 2e-3  # the new output layer starts from random weights
    body_lr: float = 5e-4  # the pretrained layers only need a gentle nudge
    weight_decay: float = 1e-4
    seed: int = 0
    split_seed: int = 0
    device: str = "auto"
    pretrained: bool = True
    # Add tiles cut from the RarePlanes scenes (scripts/rareplanes.py) to the planes
    # training split; validation and test stay PlanesNet's.
    rareplanes: bool = False

    def resolved_input_size(self) -> int:
        return self.input_size or DEFAULT_INPUT_SIZE[self.task]


@dataclass
class TrainResult:
    config: TrainConfig
    state_dict: dict[str, torch.Tensor]
    threshold: float
    val: M.Metrics
    test: M.Metrics
    split_sizes: dict[str, dict[str, int]]
    history: list[dict[str, float]] = field(default_factory=list)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_model_input(images_u8: torch.Tensor) -> torch.Tensor:
    """``(N, H, W, 3)`` uint8 -> ``(N, 3, H, W)`` float in ``[0, 1]``."""
    return images_u8.permute(0, 3, 1, 2).float() / 255.0


def augment(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random flips, quarter turns and mild brightness/contrast changes.

    Satellites look straight down, so a plane or ship is equally valid in any orientation.
    A horizontal flip combined with the four rotations covers all eight symmetries of a
    square. Random numbers are drawn on the CPU so runs are reproducible on any device.
    """
    n = x.shape[0]
    flip = (torch.rand(n, generator=rng) < 0.5).to(x.device)
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)

    turns = torch.randint(0, 4, (n,), generator=rng).to(x.device)
    out = torch.empty_like(x)
    for k in range(4):
        mask = turns == k
        if mask.any():
            out[mask] = torch.rot90(x[mask], k, dims=(2, 3))

    brightness = (1.0 + 0.2 * (torch.rand(n, generator=rng) - 0.5)).to(x.device).view(n, 1, 1, 1)
    contrast = (1.0 + 0.2 * (torch.rand(n, generator=rng) - 0.5)).to(x.device).view(n, 1, 1, 1)
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = ((out - mean) * contrast + mean) * brightness
    return out.clamp(0.0, 1.0)


@torch.no_grad()
def predict(
    model: torch.nn.Module, images_u8: torch.Tensor, batch_size: int = 512
) -> tuple[np.ndarray, torch.Tensor]:
    """Return per-tile probabilities (NumPy) and the raw logits (still on the device)."""
    model.eval()
    logits = [
        model(to_model_input(images_u8[i : i + batch_size]))
        for i in range(0, len(images_u8), batch_size)
    ]
    all_logits = torch.cat(logits) if logits else torch.empty(0, device=images_u8.device)
    return torch.sigmoid(all_logits).float().cpu().numpy(), all_logits


def _split_tensors(
    tiles: TileSet, split: str, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    images, labels = tiles.subset(split, seed)
    return (
        torch.from_numpy(images).to(device),
        torch.from_numpy(labels.astype(np.float32)).to(device),
        labels,
    )


def _split_sizes(tiles: TileSet, seed: int) -> dict[str, dict[str, int]]:
    sizes = {}
    for split in ("train", "val", "test"):
        mask = tiles.split_mask(split, seed)
        sizes[split] = {
            "tiles": int(mask.sum()),
            "positives": int(tiles.labels[mask].sum()),
            "scenes": len(set(tiles.scene_ids[mask])),
        }
    return sizes


def train(config: TrainConfig, data_dir: Path, *, log=print) -> TrainResult:
    if config.task not in DATASETS:
        raise ValueError(f"unknown task {config.task!r}; choose from {sorted(DATASETS)}")
    if config.epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {config.epochs}")
    if config.batch_size < 2:
        raise ValueError(
            f"batch_size must be at least 2 (required by BatchNorm), got {config.batch_size}"
        )
    torch.manual_seed(config.seed)
    rng = torch.Generator().manual_seed(config.seed)
    device = pick_device(config.device)

    tiles = load_tiles(config.task, data_dir)
    sizes = _split_sizes(tiles, config.split_seed)
    for split, s in sizes.items():
        log(
            f"{split:>5}: {s['tiles']:>6} tiles, {s['positives']:>5} positive, {s['scenes']} scenes"
        )

    train_x, train_y, _ = _split_tensors(tiles, "train", config.split_seed, device)
    val_x, val_y, val_labels = _split_tensors(tiles, "val", config.split_seed, device)
    test_x, _, test_labels = _split_tensors(tiles, "test", config.split_seed, device)
    if min(len(train_x), len(val_x), len(test_x)) == 0:
        raise ValueError("a split is empty; the dataset is too small to split by scene")
    if config.rareplanes:
        from .scenes import classifier_tiles, load_scenes

        if config.task != "planes":
            raise ValueError("RarePlanes tiles are planes; train the planes task with them")
        scenes = load_scenes(data_dir / "rareplanes" / "3m", "train")
        extra_x, extra_y = classifier_tiles(scenes, tiles.spec.tile_size, seed=config.seed)
        train_x = torch.cat([train_x, torch.from_numpy(extra_x).to(device)])
        train_y = torch.cat([train_y, torch.from_numpy(extra_y.astype(np.float32)).to(device)])
        sizes["rareplanes"] = {
            "tiles": len(extra_y),
            "positives": int(extra_y.sum()),
            "scenes": len(scenes),
        }
        log(
            f"train: + {len(extra_y)} RarePlanes tiles, {int(extra_y.sum())} positive, "
            f"from {len(scenes)} scenes"
        )
    if len(train_x) < 2:
        raise ValueError("train split needs at least 2 tiles for BatchNorm")

    model = TileClassifier(config.arch, config.resolved_input_size(), config.pretrained).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": config.head_lr},
            {"params": model.body_parameters(), "lr": config.body_lr},
        ],
        weight_decay=config.weight_decay,
    )
    # Keep trailing partial batches of size >= 2; only drop a lone leftover of 1 (BatchNorm).
    full_batches, remainder = divmod(len(train_x), config.batch_size)
    steps_per_epoch = full_batches + (1 if remainder >= 2 else 0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[config.head_lr, config.body_lr],
        total_steps=config.epochs * steps_per_epoch,
        pct_start=0.2,
    )

    log(f"training {config.arch} for {config.task} on {device} ({config.epochs} epochs)")
    best_key, best_state, history = (-1.0, float("-inf")), None, []
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_x), generator=rng).to(device)
        running = 0.0
        for step in range(steps_per_epoch):
            idx = order[step * config.batch_size : (step + 1) * config.batch_size]
            x = augment(to_model_input(train_x[idx]), rng)
            loss = F.binary_cross_entropy_with_logits(model(x), train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()

        val_scores, val_logits = predict(model, val_x)
        val_loss = F.binary_cross_entropy_with_logits(val_logits, val_y).item()
        val_ap = M.average_precision(val_labels, val_scores)
        record = {
            "epoch": epoch,
            "train_loss": running / steps_per_epoch,
            "val_loss": val_loss,
            "val_average_precision": val_ap,
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        marker = ""
        # Highest validation AP wins; AP often saturates, so ties go to the lower loss.
        key = (val_ap, -val_loss)
        if math.isfinite(val_loss) and key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = "  *"
        log(
            f"epoch {epoch:>2}/{config.epochs}  train loss {record['train_loss']:.4f}  "
            f"val loss {val_loss:.4f}  val AP {val_ap:.4f}  {record['seconds']:.1f}s{marker}"
        )

    # Report on the epoch that did best on validation, not simply the last one.
    if best_state is None:
        raise RuntimeError("training diverged (non-finite validation loss in every epoch)")
    model.load_state_dict(best_state)
    val_scores, _ = predict(model, val_x)
    test_scores, _ = predict(model, test_x)
    # The decision threshold is tuned on validation data and then frozen, so the test
    # numbers are an honest estimate of how the shipped model behaves on unseen scenes.
    threshold = M.best_f1_threshold(val_labels, val_scores)
    return TrainResult(
        config=config,
        state_dict=best_state,
        threshold=threshold,
        val=M.evaluate(val_labels, val_scores, threshold),
        test=M.evaluate(test_labels, test_scores, threshold),
        split_sizes=sizes,
        history=history,
    )


def checkpoint_path(models_dir: Path, task: str) -> Path:
    return models_dir / f"{task}.pt"


def save_checkpoint(result: TrainResult, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(models_dir, result.config.task)
    torch.save(
        {
            "config": asdict(result.config),
            "state_dict": result.state_dict,
            "threshold": result.threshold,
            "val": result.val.to_dict(),
            "test": result.test.to_dict(),
            "split_sizes": result.split_sizes,
            "history": result.history,
        },
        path,
    )
    return path


def load_checkpoint(models_dir: Path, task: str) -> tuple[TileClassifier, dict]:
    """Rebuild the trained model (on CPU, in eval mode) plus its saved metadata."""
    path = checkpoint_path(models_dir, task)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `gt-train train {task}` first")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    raw_cfg = dict(checkpoint["config"])
    # Older checkpoints used `seed` for both training RNG and dataset splitting.
    raw_cfg.setdefault("split_seed", raw_cfg.get("seed", 0))
    config = TrainConfig(**raw_cfg)
    model = TileClassifier(config.arch, config.resolved_input_size(), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint

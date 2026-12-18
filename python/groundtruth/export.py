"""Export a trained classifier to ONNX plus a JSON sidecar the Rust crate reads.

``models/<task>.onnx`` holds the network, including preprocessing and the final sigmoid.
``models/<task>.json`` tells the consumer how to use it: tile size, labels and the
decision threshold. The sidecar's metrics are measured on the exported ONNX file itself,
through ONNX Runtime, so they describe exactly what the Rust side will run.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from . import metrics as M
from .data import DATASETS, load_tiles
from .model import ProbabilityModel
from .train import load_checkpoint, to_model_input

SCHEMA_VERSION = 1
INPUT_NAME = "tiles"
OUTPUT_NAME = "prob"
OPSET = 18


def onnx_scores(onnx_path: Path, images_u8: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run ``(N, H, W, 3)`` uint8 tiles through an exported model with ONNX Runtime."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, len(images_u8), batch_size):
        batch = images_u8[i : i + batch_size].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        out.append(session.run([OUTPUT_NAME], {INPUT_NAME: batch})[0])
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def export_onnx(model: torch.nn.Module, tile_size: int, onnx_path: Path) -> None:
    """Write ``model`` (probability output, dynamic batch size) as a single ONNX file."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.rand(2, 3, tile_size, tile_size)
    torch.onnx.export(
        model,
        (example,),
        str(onnx_path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes={"tiles": {0: torch.export.Dim("batch")}},
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        verbose=False,
    )


def export(task: str, data_dir: Path, models_dir: Path, *, log=print) -> tuple[Path, Path]:
    spec = DATASETS[task]
    classifier, checkpoint = load_checkpoint(models_dir, task)
    config = checkpoint["config"]
    seed = config["seed"]
    threshold = float(checkpoint["threshold"])
    model = ProbabilityModel(classifier).eval()

    onnx_path = models_dir / f"{task}.onnx"
    export_onnx(model, spec.tile_size, onnx_path)

    # Check the export against PyTorch on real tiles, at more than one batch size.
    tiles = load_tiles(task, data_dir)
    test_images, test_labels = tiles.subset("test", seed)
    worst = 0.0
    for batch in (test_images[:1], test_images[:33]):
        with torch.no_grad():
            expected = model(to_model_input(torch.from_numpy(batch))).numpy()
        worst = max(worst, float(np.abs(onnx_scores(onnx_path, batch) - expected).max()))
    if worst > 1e-4:
        raise RuntimeError(f"ONNX output differs from PyTorch by {worst:.2e}")
    log(f"ONNX matches PyTorch (largest difference {worst:.1e})")

    test_metrics = M.evaluate(test_labels, onnx_scores(onnx_path, test_images), threshold)
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "positive_label": spec.positive_label,
        "negative_label": spec.negative_label,
        "tile_size": spec.tile_size,
        "threshold": threshold,
        "input": {"name": INPUT_NAME, "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
        "output": {"name": OUTPUT_NAME, "meaning": f"probability of {spec.positive_label}"},
        "arch": config["arch"],
        "backbone_input_size": config["input_size"] or classifier.input_size,
        "dataset": {
            "source": f"https://www.kaggle.com/datasets/{spec.kaggle_slug}",
            "license": "CC BY-SA 4.0",
            "split_seed": seed,
            "splits": checkpoint["split_sizes"],
        },
        "test_metrics": test_metrics.to_dict(),
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sidecar_path = models_dir / f"{task}.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    return onnx_path, sidecar_path

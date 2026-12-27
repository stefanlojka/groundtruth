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
import onnx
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


def _session_scores(
    session: ort.InferenceSession, images_u8: np.ndarray, batch_size: int = 512
) -> np.ndarray:
    out = []
    for i in range(0, len(images_u8), batch_size):
        batch = images_u8[i : i + batch_size].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        out.append(session.run([OUTPUT_NAME], {INPUT_NAME: batch})[0])
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def onnx_scores(onnx_path: Path, images_u8: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run ``(N, H, W, 3)`` uint8 tiles through an exported model with ONNX Runtime."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return _session_scores(session, images_u8, batch_size)


def strip_exporter_notes(onnx_path: Path) -> None:
    """Remove the notes the exporter leaves in an ONNX file, in place.

    It notes at each node where in the source the node came from, with the full paths of
    this computer's files, which a published model should not carry. The network and its
    weights are untouched."""

    def clear(message) -> None:
        for field, value in message.ListFields():
            if field.name in ("metadata_props", "doc_string"):
                message.ClearField(field.name)
            elif field.message_type is not None:
                # One message, or a repeated field of them.
                for child in [value] if hasattr(value, "ListFields") else value:
                    clear(child)

    model = onnx.load(str(onnx_path))
    clear(model)
    onnx.save(model, str(onnx_path))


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
    strip_exporter_notes(onnx_path)


def export(task: str, data_dir: Path, models_dir: Path, *, log=print) -> tuple[Path, Path]:
    spec = DATASETS[task]
    classifier, checkpoint = load_checkpoint(models_dir, task)
    config = checkpoint["config"]
    split_seed = config.get("split_seed", config["seed"])
    threshold = float(checkpoint["threshold"])
    model = ProbabilityModel(classifier).eval()

    onnx_path = models_dir / f"{task}.onnx"
    sidecar_path = models_dir / f"{task}.json"
    tmp_onnx = onnx_path.with_name(f"{onnx_path.name}.part")
    tmp_sidecar = sidecar_path.with_name(f"{sidecar_path.name}.part")

    try:
        export_onnx(model, spec.tile_size, tmp_onnx)

        # Check the export against PyTorch on real tiles, at more than one batch size.
        tiles = load_tiles(task, data_dir)
        test_images, test_labels = tiles.subset("test", split_seed)
        if len(test_images) == 0:
            raise ValueError("test split is empty; cannot verify exported ONNX model")

        session = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
        worst = 0.0
        for batch in (test_images[:1], test_images[:33]):
            with torch.no_grad():
                expected = model(to_model_input(torch.from_numpy(batch))).numpy()
            worst = max(worst, float(np.abs(_session_scores(session, batch) - expected).max()))
        if worst > 1e-4:
            raise RuntimeError(f"ONNX output differs from PyTorch by {worst:.2e}")
        log(f"ONNX matches PyTorch (largest difference {worst:.1e})")

        test_metrics = M.evaluate(test_labels, _session_scores(session, test_images), threshold)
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
            "backbone_input_size": classifier.input_size,
            "dataset": {
                "source": f"https://www.kaggle.com/datasets/{spec.kaggle_slug}",
                "license": "CC BY-SA 4.0",
                "split_seed": split_seed,
                "splits": checkpoint["split_sizes"],
            },
            "test_metrics": test_metrics.to_dict(),
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        tmp_sidecar.write_text(json.dumps(sidecar, indent=2) + "\n")
        tmp_onnx.replace(onnx_path)
        tmp_sidecar.replace(sidecar_path)
    except Exception:
        tmp_onnx.unlink(missing_ok=True)
        tmp_sidecar.unlink(missing_ok=True)
        raise

    return onnx_path, sidecar_path

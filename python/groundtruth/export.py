"""Export a trained classifier to ONNX plus a JSON sidecar the Rust crate reads.

``models/<task>.onnx`` holds the network, including preprocessing and the final sigmoid.
``models/<task>.json`` tells the consumer how to use it: tile size, labels and the
decision threshold. The sidecar's metrics are measured on the exported ONNX file itself,
through ONNX Runtime, so they describe exactly what the Rust side will run.

The plane detector is exported the same way (:func:`export_detector`), as
``models/plane_detector.onnx`` and ``.json``.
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
from .detector import MARGIN, MULTIPLE, STRIDE, TILE, ExportModel, load_detector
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


DETECTOR_KIND = "plane-detector"
# What each source of the plane detector's training data asks to be credited with.
DETECTOR_CREDITS = {
    "rareplanes": "RarePlanes by J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis "
    "and D. Kim (In-Q-Tel CosmiQ Works and AI.Reverie, 2020), CC BY-SA 4.0",
    "planesnet": "PlanesNet by Robert Hammell, from Planet imagery, CC BY-SA 4.0",
    "planet": "Sample scenes of PlanesNet and ShipsNet by Robert Hammell, from Planet "
    "imagery, CC BY-SA 4.0",
    "earthview": "EarthView images by Satellogic, CC BY 4.0",
}


def export_detector(
    checkpoint_path: Path,
    onnx_path: Path,
    trained_on: list[str] | None = None,
    *,
    log=print,
) -> tuple[Path, Path]:
    """Write the plane detector as ONNX with the JSON description `groundtruth planes`
    reads, once ONNX Runtime gives what PyTorch does on tiles of several sizes.

    ``trained_on`` names the datasets to credit, for a checkpoint that doesn't record them.
    """
    detector, checkpoint = load_detector(checkpoint_path)
    trained_on = trained_on or checkpoint.get("trained_on")
    if not trained_on:
        known = ", ".join(DETECTOR_CREDITS)
        raise ValueError(
            f"{checkpoint_path} doesn't say what it was trained on, which the export credits: "
            f"name the datasets ({known})"
        )
    if unknown := [name for name in trained_on if name not in DETECTOR_CREDITS]:
        raise ValueError(f"no credit known for {', '.join(unknown)}")
    model = ExportModel(detector).eval()
    sidecar_path = onnx_path.with_suffix(".json")
    tmp_onnx = onnx_path.with_name(f"{onnx_path.name}.part")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = (MULTIPLE * torch.export.Dim(name, min=2, max=1024) for name in "hw")
    try:
        torch.onnx.export(
            model,
            (torch.rand(1, 3, 64, 96),),
            str(tmp_onnx),
            input_names=["scene"],
            output_names=["planes"],
            dynamic_shapes={"scene": {2: height, 3: width}},
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            verbose=False,
        )
        strip_exporter_notes(tmp_onnx)
        session = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        worst, wider = 0.0, 0.0
        for shape in ((TILE, TILE), (232, 320), (64, 48)):  # a full tile, and tiles at an edge
            scene = rng.random((1, 3, *shape), dtype=np.float32) * 0.5
            for _ in range(6):  # bright bars, so that some cells score high
                y, x = rng.integers(0, shape[0] - 16), rng.integers(0, shape[1] - 16)
                scene[:, :, y : y + 4, x : x + 14] = 0.95
            with torch.no_grad():
                expected = model(torch.from_numpy(scene)).numpy()
            got = session.run(["planes"], {"scene": scene})[0]
            worst = max(worst, float(np.abs(got[:, :3] - expected[:, :3]).max()))
            wider = max(wider, float(np.abs(got[:, 3:] / expected[:, 3:] - 1).max()))
        if worst > 1e-4 or wider > 1e-3:
            raise RuntimeError(f"ONNX differs from PyTorch by {worst:.1e}, box sizes {wider:.1e}")
        log(f"ONNX matches PyTorch within {worst:.1e}, box sizes within {wider:.1e}")
        description = {
            "schema_version": SCHEMA_VERSION,
            "kind": DETECTOR_KIND,
            "task": "planes",
            "label": "plane",
            "threshold": float(checkpoint["threshold"]),
            "pixel_size_m": 3.0,
            # As `detector.predict_scene` cuts a scene: a tile is what a square keeps.
            "tile_size": TILE - 2 * MARGIN,
            "margin": MARGIN,
            "multiple": MULTIPLE,
            "stride": STRIDE,
            "input": {"name": "scene", "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
            "output": {
                "name": "planes",
                "channels": ["score", "offset x", "offset y", "width px", "height px"],
            },
            "validation": checkpoint["val"],
            "credits": [DETECTOR_CREDITS[name] for name in trained_on],
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        tmp_onnx.replace(onnx_path)
        sidecar_path.write_text(json.dumps(description, indent=2) + "\n")
    finally:
        tmp_onnx.unlink(missing_ok=True)
    return onnx_path, sidecar_path

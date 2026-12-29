"""Make an 8-bit version of the plane detector, and time detectors on one processor core.

    uv run python scripts/small_models.py shrink models/plane_detector.onnx
    uv run python scripts/small_models.py time models/plane_detector_8bit.onnx

`shrink` stores the network's weights as 8-bit numbers and lets it compute with them, which
makes the file about a quarter the size and the network several times faster on a
processor. It needs example input to learn the range of the numbers inside the network:
crops of the training scenes. The scenes held back in training then pick the new model's
threshold, as they picked the first one's. The last layer keeps computing in 32 bits: with
only 256 possible scores, neighboring cells would tie and one plane would be marked twice.

`time` runs each model on one tile of the size its command cuts scenes into, with a single
thread, and reports the time and the area that tile covers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "demo"))
from groundtruth.detector import DetectorConfig, best_f1_threshold, training_scenes  # noqa: E402
from groundtruth.export import strip_exporter_notes  # noqa: E402
from groundtruth.scenes import Scene, match, summarize  # noqa: E402
from scanner import Detector  # noqa: E402

# What computes in 8 bits. Everything before the first convolution (upscaling, color
# normalization) and after the last one (score, offsets, box size) stays in 32 bits.
EIGHT_BIT_OPS = ["Conv", "Relu", "Add", "MaxPool"]
SCORE_FLOOR = 0.05  # as scripts/evaluate_scenes.py


def calibration_crops(
    scenes: list[Scene], side: int, per_scene: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Crops as the network sees tiles, ``(1, 3, side, side)`` in 0 to 1: of each scene one
    around a labeled plane, if it has any, and the others anywhere."""
    crops = []
    for scene in scenes:
        height, width = scene.image.shape[:2]
        if height < side or width < side:
            continue
        for k in range(per_scene):
            if k == 0 and len(scene.boxes):
                x0, y0, x1, y1 = scene.boxes[rng.integers(len(scene.boxes))]
                left = int(np.clip((x0 + x1) / 2 - side / 2, 0, width - side))
                top = int(np.clip((y0 + y1) / 2 - side / 2, 0, height - side))
            else:
                left = int(rng.integers(0, width - side + 1))
                top = int(rng.integers(0, height - side + 1))
            crop = scene.image[top : top + side, left : left + side]
            crops.append(crop.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255))
    return crops


def quantize(source: Path, target: Path, crops: list[np.ndarray]) -> None:
    """Write ``source`` to ``target`` with its convolutions computing in 8 bits, all but
    the last; ``crops`` show the range of the numbers each layer has to hold."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    name = onnx.load(str(source)).graph.input[0].name

    class Crops(CalibrationDataReader):
        def __init__(self) -> None:
            self.left = iter(crops)

        def get_next(self):
            crop = next(self.left, None)
            return None if crop is None else {name: crop}

    with tempfile.TemporaryDirectory() as folder:
        # Folds each batch normalization into the convolution before it. Without the symbolic
        # shape step, which ONNX Runtime 1.22 fails on for this network: the result computes
        # the same without it.
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
        convolutions = [n.name for n in onnx.load(str(prepared)).graph.node if n.op_type == "Conv"]
        part = Path(folder) / "part.onnx"
        quantize_static(
            str(prepared),
            str(part),
            Crops(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=EIGHT_BIT_OPS,
            nodes_to_exclude=convolutions[-1:],
        )
        strip_exporter_notes(part)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part, target)


def evaluate(model: Detector, scenes: list[Scene]):
    results = []
    for scene in scenes:
        peaks = model.peaks(scene.image, SCORE_FLOOR)
        results.append(match(peaks[:, :2].astype(float), peaks[:, 4].astype(float), scene))
    return results


def shrink(
    source: Path,
    target: Path,
    roots: list[Path],
    *,
    per_scene: int = 3,
    seed: int = 0,
    log=print,
) -> Path:
    """Write the 8-bit model and its description next to each other; returns the model."""
    meta = json.loads(source.with_suffix(".json").read_text())
    train, val = training_scenes(roots, DetectorConfig().val_share)
    side = meta["tile_size"] + 2 * meta["margin"]
    crops = calibration_crops(train, side, per_scene, np.random.default_rng(seed))
    if not crops:
        raise SystemExit(f"no training scene is as large as a tile of {side} px")
    if not val:
        raise SystemExit("no scene is held back to pick the threshold on")
    log(f"{len(crops)} crops of {len(train)} training scenes show the network's ranges")
    quantize(source, target, crops)

    # The description has to stand next to the model before it can be loaded.
    sidecar = target.with_suffix(".json")
    sidecar.write_text(json.dumps(meta))
    results = evaluate(Detector(target), val)
    threshold = best_f1_threshold(results, SCORE_FLOOR)
    before = summarize(evaluate(Detector(source), val), meta["threshold"])
    after = summarize(results, threshold)
    for label, s, t in (("32-bit", before, meta["threshold"]), ("8-bit", after, threshold)):
        log(
            f"{label}, {len(val)} held-back scenes, threshold {t:.3f}: found {s.found} of "
            f"{s.targets}, {s.false_positives} false, AP {s.average_precision:.3f}"
        )
    meta["threshold"] = threshold
    meta["validation"] = {
        "recall": after.recall,
        "precision": after.precision,
        "average_precision": after.average_precision,
    }
    meta["eight_bit"] = {
        "from_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "computes_in_8_bits": EIGHT_BIT_OPS,
        "calibration_crops": len(crops),
    }
    sidecar.write_text(json.dumps(meta, indent=2) + "\n")
    log(f"{target}: {target.stat().st_size / 1e6:.1f} MB, from {source.stat().st_size / 1e6:.1f}")
    return target


def tile_input(meta: dict, rng: np.random.Generator) -> tuple[str, np.ndarray]:
    """One tile as a model's command passes it: its name and ``(1, bands, side, side)``."""
    side = meta["tile_size"] + 2 * meta["margin"]
    bands = len(meta["input"]["channels"])
    values = rng.random((1, bands, side, side), dtype=np.float32)
    if meta["input"].get("unit") == "dB":
        values = values * 30 - 30  # backscatter of sea and ships
    return meta["input"]["name"], values


def time_model(path: Path, runs: int, threads: int) -> dict:
    """Seconds for one tile (the fastest of ``runs``), and what a tile covers."""
    meta = json.loads(path.with_suffix(".json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name, tile = tile_input(meta, np.random.default_rng(0))
    session.run(None, {name: tile})  # the first run also sets the session up
    seconds = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, {name: tile})
        seconds.append(time.perf_counter() - started)
    km = meta["tile_size"] * meta["pixel_size_m"] / 1000
    return {
        "model": str(path),
        "megabytes": path.stat().st_size / 1e6,
        "tile_seconds": min(seconds),
        "tile_km2": km * km,
        "km2_per_second": km * km / min(seconds),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("shrink", help="write an 8-bit version of a plane detector")
    s.add_argument("model", type=Path, help="plane_detector.onnx, with its .json next to it")
    s.add_argument("--out", type=Path, help="default: <model>_8bit.onnx")
    s.add_argument(
        "--scenes",
        type=Path,
        nargs="+",
        default=[ROOT / "data" / "rareplanes" / "3m", ROOT / "data" / "earthview" / "3m"],
        help="the scene sets the detector was trained on",
    )
    t = commands.add_parser("time", help="time one tile of each model")
    t.add_argument("models", type=Path, nargs="+")
    t.add_argument("--runs", type=int, default=5)
    t.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)

    if args.command == "shrink":
        out = args.out or args.model.with_name(f"{args.model.stem}_8bit.onnx")
        shrink(args.model, out, args.scenes)
        return
    print(f"{'model':<40} {'MB':>6} {'tile':>9} {'tile km2':>9} {'km2/s':>8}")
    for path in args.models:
        r = time_model(path, args.runs, args.threads)
        print(
            f"{r['model']:<40} {r['megabytes']:>6.1f} {r['tile_seconds'] * 1000:>6.0f} ms "
            f"{r['tile_km2']:>9.1f} {r['km2_per_second']:>8.1f}"
        )


if __name__ == "__main__":
    sys.exit(main())

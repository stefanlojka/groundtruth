"""Make 8-bit versions of the detectors, and time detectors on one processor core.

    uv run python scripts/small_models.py shrink models/plane_detector.onnx
    uv run --group sentinel1 python scripts/small_models.py shrink-ships \
        models/sentinel2/ships.onnx --train data/sentinel2/train --val data/sentinel2/val
    uv run python scripts/small_models.py time models/plane_detector_8bit.onnx

`shrink` stores the network's weights as 8-bit numbers and lets it compute with them, which
makes the file about a quarter the size and the network several times faster on a
processor. It needs example input to learn the range of the numbers inside the network:
crops of the training scenes. The scenes held back in training then pick the new model's
threshold, as they picked the first one's. The last layer keeps computing in 32 bits: with
only 256 possible scores, neighboring cells would tie and one plane would be marked twice.

`shrink-ships` does the same for a ship detector, radar or Sentinel-2, from scenes prepared
by its training script: tiles of training scenes show the ranges, and the validation scenes
pick the threshold by the rule that set the first one.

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
# A ship detector's threshold is the lowest with at most this many detections without a
# reporting ship per 1,000 km2 of its validation scenes (scripts/sentinel?_detector.py).
SHIP_TARGETS = {"optical-detector": 40.0, "radar-detector": 10.7}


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


def model_input(image: np.ndarray, meta: dict) -> np.ndarray:
    """A piece of a prepared scene's input as the model file takes it: in 32 bits, and for a
    radar model in dB again, which the file scales itself."""
    from groundtruth.radar import CENTRE_DB, SCALE_DB

    image = np.asarray(image, np.float32)
    if meta["input"].get("unit") != "dB":
        return image
    return image * np.float32(SCALE_DB) + np.array(CENTRE_DB, np.float32)[:, None, None]


def ship_tiles(
    scenes: list[dict], meta: dict, per_scene: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Tiles as the command passes them, ``(1, bands, side, side)``: of each prepared scene
    every other one around a labeled ship, if it has any, and the rest around a place on its
    open sea."""
    side = meta["tile_size"] + 2 * meta["margin"]
    tiles = []
    for scene in scenes:
        _, height, width = scene["image"].shape
        if height < side or width < side:
            continue
        for k in range(per_scene):
            if k % 2 == 0 and len(scene["ships"]):
                row, col = scene["ships"][rng.integers(len(scene["ships"]))]
            else:
                for _ in range(100):
                    row, col = rng.integers(0, height), rng.integers(0, width)
                    if scene["sea"][row, col]:
                        break
            top = int(np.clip(row - side // 2, 0, height - side))
            left = int(np.clip(col - side // 2, 0, width - side))
            piece = scene["image"][:, top : top + side, left : left + side]
            tiles.append(model_input(piece, meta)[None])
    return tiles


def run_tiled(session: ort.InferenceSession, image: np.ndarray, meta: dict) -> np.ndarray:
    """The model's output ``(4, H/2, W/2)`` for a prepared scene's whole input, cut into
    tiles with margins as the command and ``groundtruth.radar.predict`` cut it."""
    from groundtruth.radar import NO_DATA

    name = session.get_inputs()[0].name
    tile, margin, multiple, stride = (
        meta[k] for k in ("tile_size", "margin", "multiple", "stride")
    )
    no_data = np.nan if meta["input"].get("unit") == "dB" else NO_DATA
    bands, height, width = image.shape
    out = np.zeros((4, height // stride, width // stride), np.float32)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            y0, x0 = max(top - margin, 0), max(left - margin, 0)
            y1, x1 = min(top + tile + margin, height), min(left + tile + margin, width)
            padded = (-(-(n) // multiple) * multiple for n in (y1 - y0, x1 - x0))
            crop = np.full((1, bands, *padded), no_data, np.float32)
            crop[0, :, : y1 - y0, : x1 - x0] = model_input(image[:, y0:y1, x0:x1], meta)
            result = session.run(None, {name: crop})[0][0]
            # Keep the tile's core; cells of the margin come from the neighboring tiles.
            cy0, cx0 = top // stride, left // stride
            cy1, cx1 = min(top + tile, height) // stride, min(left + tile, width) // stride
            oy, ox = (top - y0) // stride, (left - x0) // stride
            out[:, cy0:cy1, cx0:cx1] = result[:, oy : oy + cy1 - cy0, ox : ox + cx1 - cx0]
    return out


def ship_peaks(output: np.ndarray, floor: float, stride: int):
    """Peaks of a model file's output scoring at least ``floor``: centres ``(M, 2)`` row,
    column in scene pixels, lengths in meters and scores, best first. As
    ``groundtruth.radar.decode``, for an output whose score and length are final."""
    import torch
    import torch.nn.functional as F

    out = torch.from_numpy(output)
    heat = out[:1]
    peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= floor)
    _, rows, cols = torch.nonzero(peaks, as_tuple=True)
    order = torch.argsort(heat[0, rows, cols], descending=True)
    rows, cols = rows[order], cols[order]
    centres = torch.stack([rows + out[2, rows, cols], cols + out[1, rows, cols]], 1) * stride
    return centres.numpy(), out[3, rows, cols].numpy(), heat[0, rows, cols].numpy()


def ship_results(path: Path, scenes: list[dict], threads: int = 0) -> list[dict]:
    """A model file's detections on the open sea of each prepared scene, with that scene's
    ships: what ``sentinel1_detector.detect`` gives for a network."""
    meta = json.loads(path.with_suffix(".json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    results = []
    for scene in scenes:
        output = run_tiled(session, scene["image"], meta)
        centres, lengths, scores = ship_peaks(output, SCORE_FLOOR, meta["stride"])
        r = np.clip(centres[:, 0].astype(int), 0, scene["sea"].shape[0] - 1)
        c = np.clip(centres[:, 1].astype(int), 0, scene["sea"].shape[1] - 1)
        on_sea = scene["sea"][r, c] > 0
        results.append(
            {
                "name": scene["name"],
                "centres": centres[on_sea],
                "lengths": lengths[on_sea],
                "scores": scores[on_sea],
                "ais": scene["ais"],
                "fixed": scene["fixed"],
                "open_sea_km2": scene["open_sea_km2"],
            }
        )
    return results


def prepared_scenes(root: Path) -> list[dict]:
    """The scenes of a folder that a ship detector's training script has prepared."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from sentinel1_detector import Scenes

    return Scenes(sorted(p for p in root.iterdir() if (p / "input.npy").exists())).items


def shrink_ships(
    source: Path,
    target: Path,
    train: Path,
    val: Path,
    *,
    per_scene: int = 4,
    seed: int = 0,
    log=print,
) -> Path:
    """Write the 8-bit ship detector and its description next to each other; returns the
    model. Its threshold is picked on the scenes of ``val`` by the rule that set the first
    one's, which those scenes have to give again for the 32-bit model."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from sentinel1_detector import at_threshold, pick_threshold

    meta = json.loads(source.with_suffix(".json").read_text())
    if meta.get("kind") not in SHIP_TARGETS:
        raise SystemExit(f"{source} is no ship detector: its kind is {meta.get('kind')!r}")
    allowed = SHIP_TARGETS[meta["kind"]]
    training, held_back = prepared_scenes(train), prepared_scenes(val)
    tiles = ship_tiles(training, meta, per_scene, np.random.default_rng(seed))
    if not tiles:
        raise SystemExit(f"no prepared scene in {train} is as large as a tile")
    if not held_back:
        raise SystemExit(f"no prepared scene in {val} to pick the threshold on")
    before = ship_results(source, held_back)
    first = pick_threshold(before, allowed)
    if abs(first - meta["threshold"]) > 1e-6:
        raise SystemExit(
            f"the scenes of {val} give the 32-bit model a threshold of {first:g}, not its "
            f"{meta['threshold']:g}: they are not the scenes that one was picked on"
        )
    log(f"{len(tiles)} tiles of {len(training)} training scenes show the network's ranges")
    quantize(source, target, tiles)

    # The description has to stand next to the model before it can be loaded.
    sidecar = target.with_suffix(".json")
    sidecar.write_text(json.dumps(meta))
    after = ship_results(target, held_back)
    threshold = pick_threshold(after, allowed)
    counts = {}
    for label, results, t in (("32-bit", before, first), ("8-bit", after, threshold)):
        counts[label] = m = at_threshold(results, t)
        log(
            f"{label}, {len(held_back)} validation scenes, threshold {t:.2f}: found "
            f"{m['found']} of {m['ships']}, {m['unmatched_per_1000_km2']:.1f} detections "
            f"without a reporting ship per 1,000 km2"
        )
    meta["threshold"] = threshold
    meta["validation"] = {
        "found": counts["8-bit"]["found"],
        "ships": counts["8-bit"]["ships"],
        "unmatched_per_1000_km2": round(counts["8-bit"]["unmatched_per_1000_km2"], 1),
    }
    meta["eight_bit"] = {
        "from_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "computes_in_8_bits": EIGHT_BIT_OPS,
        "calibration_tiles": len(tiles),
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
    ships = commands.add_parser("shrink-ships", help="write an 8-bit version of a ship detector")
    ships.add_argument("model", type=Path, help="ships.onnx, with its .json next to it")
    ships.add_argument("--out", type=Path, help="default: <model>_8bit.onnx")
    ships.add_argument("--train", type=Path, required=True, help="prepared training scenes")
    ships.add_argument("--val", type=Path, required=True, help="prepared validation scenes")
    t = commands.add_parser("time", help="time one tile of each model")
    t.add_argument("models", type=Path, nargs="+")
    t.add_argument("--runs", type=int, default=5)
    t.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)

    if args.command in ("shrink", "shrink-ships"):
        out = args.out or args.model.with_name(f"{args.model.stem}_8bit.onnx")
        if args.command == "shrink":
            shrink(args.model, out, args.scenes)
        else:
            shrink_ships(args.model, out, args.train, args.val)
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

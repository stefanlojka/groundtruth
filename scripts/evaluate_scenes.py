"""Measure how many of the planes in the RarePlanes scenes a model finds, and what else it finds.

Prepare the scenes first (see scripts/rareplanes.py), then:

    uv run python scripts/evaluate_scenes.py --classifier models          # models/planes.pt
    uv run python scripts/evaluate_scenes.py --detector models/plane_detector.pt
    uv run python scripts/evaluate_scenes.py --onnx models/plane_detector.onnx

A classifier is slid over each scene as `groundtruth scan` does it, a quarter tile at a
time, and overlapping windows are merged the same way; the detector reports boxes itself.
With --onnx, the exported detector runs in ONNX Runtime on the CPU, as the command-line tool
and the web demo run it.
Each detection is paired with at most one plane (see groundtruth.scenes.match). The report
gives recall and precision at the model's threshold, and average precision over all scores,
for every test scene and again for the test scenes of airports with no training scene.

With --planesnet, it scans PlanesNet's own PlanetScope scenes instead (after `gt-train
download planes`), where the planes are the plane tiles cut from them. Only some planes in
them had a tile cut, so detections elsewhere count as false although many are planes:
recall is the measure here. The report gives each scene's PlanesNet split; scenes whose
tiles are in the training split are no test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "demo"))
from groundtruth.scenes import Scene, SceneResult, load_scenes, match, summarize  # noqa: E402
from groundtruth.train import load_checkpoint, pick_device, predict  # noqa: E402
from scanner import Detector, axis_origins, detect  # noqa: E402

PLANESNET_PLANE_PX = 12  # a plane's box in a PlanesNet scene: the middle of its 20 px tile

# Windows scoring below this are dropped before merging; the threshold-free average
# precision only needs the part of the curve a usable threshold could reach.
SCORE_FLOOR = 0.05


def classifier_detections(model, size: int, scene: Scene, device, stride: int | None = None):
    """Centres and scores of the merged detections of a classifier slid over the scene."""
    stride = stride or max(size // 4, 1)
    h, w = scene.image.shape[:2]
    xs, ys = axis_origins(w, size, stride), axis_origins(h, size, stride)
    views = np.lib.stride_tricks.sliding_window_view(scene.image, (size, size), axis=(0, 1))
    rows_per_batch = max(1, 4096 // len(xs))
    scores = np.empty((len(ys), len(xs)), np.float32)
    for r in range(0, len(ys), rows_per_batch):
        rows = ys[r : r + rows_per_batch]
        # (rows, columns, 3, size, size) -> (windows, size, size, 3), as the model takes them
        tiles = views[np.ix_(rows, xs)].transpose(0, 1, 3, 4, 2).reshape(-1, size, size, 3)
        batch = torch.from_numpy(np.ascontiguousarray(tiles)).to(device)
        scores[r : r + len(rows)] = predict(model, batch, batch_size=4096)[0].reshape(len(rows), -1)
    found = detect(xs, ys, scores, size, "plane", SCORE_FLOOR)
    centres = np.array([(d.x + d.size / 2, d.y + d.size / 2) for d in found]).reshape(-1, 2)
    return centres, np.array([d.score for d in found])


def planesnet_scenes(data_dir: Path) -> list[Scene]:
    """PlanesNet's scenes that plane tiles were cut from, labeled with those planes; a
    scene's ``split`` is the split its plane tiles are in."""
    from PIL import Image

    from groundtruth.data import load_tiles, split_for_scene
    from scene_sources import find_tiles

    tiles = load_tiles("planes", data_dir)
    scenes = []
    for path in sorted((data_dir / "planes" / "scenes").glob("*.png")):
        image = np.array(Image.open(path).convert("RGB"))
        found = [(x, y, i) for x, y, i in find_tiles(image, tiles.images) if tiles.labels[i]]
        if not found:
            continue
        split = "/".join(sorted({split_for_scene(tiles.scene_ids[i]) for _, _, i in found}))
        m, side = (tiles.images.shape[1] - PLANESNET_PLANE_PX) / 2, PLANESNET_PLANE_PX
        boxes = np.array([(x + m, y + m, x + m + side, y + m + side) for x, y, _ in found])
        lengths = np.full(len(found), 30.0)  # nominal: every labeled plane is a target
        scenes.append(Scene(path.stem, path.stem, split, image, boxes, lengths))
    return scenes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--classifier", type=Path, metavar="MODELS_DIR", help="holds planes.pt")
    kind.add_argument("--detector", type=Path, metavar="CHECKPOINT")
    kind.add_argument("--onnx", type=Path, metavar="MODEL", help="an exported plane detector")
    parser.add_argument("--scenes", type=Path, default=ROOT / "data" / "rareplanes" / "3m")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--planesnet",
        type=Path,
        metavar="DATA_DIR",
        help="scan PlanesNet's PlanetScope scenes in DATA_DIR instead (e.g. data)",
    )
    parser.add_argument("--threshold", type=float, help="default: the model's own")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", type=Path, help="write every scene's detections as JSON")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    if args.onnx:
        exported = Detector(args.onnx)
        threshold = exported.threshold

        def find(scene):
            peaks = exported.peaks(scene.image, SCORE_FLOOR)
            return peaks[:, :2].astype(np.float64), peaks[:, 4].astype(np.float64)

    elif args.classifier:
        model, checkpoint = load_checkpoint(args.classifier, "planes")
        model = model.to(device)
        size = 20
        threshold = checkpoint["threshold"]

        def find(scene):
            return classifier_detections(model, size, scene, device)
    else:
        from groundtruth.detector import load_detector, scene_detections

        model, checkpoint = load_detector(args.detector)
        model = model.to(device)
        threshold = checkpoint["threshold"]

        def find(scene):
            return scene_detections(model, scene.image, device, floor=SCORE_FLOOR)

    threshold = args.threshold if args.threshold is not None else threshold
    if args.planesnet:
        scenes = planesnet_scenes(args.planesnet)
        trained_at = {s.location for s in scenes if s.split != "test"}
    else:
        scenes = load_scenes(args.scenes, args.split)
        # A set of scenes may be test only, as EarthView's is before any are trained on.
        has_train = any((args.scenes / "train").glob("*.json"))
        trained_at = {s.location for s in load_scenes(args.scenes, "train")} if has_train else set()
    results: dict[str, SceneResult] = {}
    saved = {}
    started = time.perf_counter()
    for i, scene in enumerate(scenes, 1):
        centres, scores = find(scene)
        results[scene.image_id] = result = match(centres, scores, scene)
        saved[scene.image_id] = {
            "centres": centres.round(2).tolist(),
            "scores": scores.round(4).tolist(),
            "found": result.found.tolist(),
            "missed": result.missed,
        }
        split = f" ({scene.split} tiles)" if args.planesnet else ""
        print(
            f"{i}/{len(scenes)} {scene.image_id}{split}: {summarize([result], threshold)}",
            flush=True,
        )
    print(
        f"{len(scenes)} scenes in {time.perf_counter() - started:.0f} s; threshold {threshold:.3f}"
    )
    print(f"all scenes: {summarize(list(results.values()), threshold)}")
    unseen = [results[s.image_id] for s in scenes if s.location not in trained_at]
    never = "with only test tiles" if args.planesnet else "of airports never trained on"
    print(f"{len(unseen)} scenes {never}: {summarize(unseen, threshold)}")
    if args.save:
        args.save.write_text(json.dumps({"threshold": threshold, "scenes": saved}))


if __name__ == "__main__":
    sys.exit(main())

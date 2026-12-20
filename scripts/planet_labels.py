"""Label the planes in PlanetScope scenes with the planes models themselves, for training.

The plane detector learns from RarePlanes, shrunk WorldView-3 imagery, and misses planes
in real PlanetScope scenes, which are brighter, hazier and softer. No public PlanetScope
scenes come with every plane labeled, but the tile classifier, which learned from Planet
tiles, finds most planes in them. This script scans each scene with the classifier and the
detector, and keeps as planes the spots both find (groundtruth.detector.pseudo_labels).
Spots only one of them finds are left out of training; the rest is taken as ground.
`gt-train train-detector --planet-share` then trains on crops of the labeled scenes.

    uv run python scripts/planet_labels.py data/planes/scenes/scene_4.png data/ships/scenes/*.png

Leave out the scenes you evaluate on, and scenes that supplied PlanesNet test tiles
(see scripts/scene_sources.py).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_scenes import classifier_detections  # noqa: E402
from groundtruth.detector import load_detector, pseudo_labels, scene_detections  # noqa: E402
from groundtruth.scenes import Scene  # noqa: E402
from groundtruth.train import load_checkpoint, pick_device  # noqa: E402


def load_models(classifier_dir: Path, detector_path: Path, device):
    """The tile classifier and the plane detector, each with its checkpoint."""
    classifier, classifier_checkpoint = load_checkpoint(classifier_dir, "planes")
    detector, detector_checkpoint = load_detector(detector_path)
    classifier, detector = classifier.to(device), detector.to(device)
    return (classifier, classifier_checkpoint), (detector, detector_checkpoint)


def label_planes(image: np.ndarray, models, device) -> list[dict]:
    """The planes in ``image`` that the two models agree on, and the doubtful spots, as
    the scene JSON's ``planes`` list. Lengths are nominal: 30 m marks a plane, 0 m a spot
    training leaves out."""
    (classifier, classifier_checkpoint), (detector, detector_checkpoint) = models
    scene = Scene("scene", "scene", "train", image, np.zeros((0, 4)), np.zeros(0))
    found = scene_detections(detector, image, device)
    windows = classifier_detections(classifier, 20, scene, device)
    boxes, lengths = pseudo_labels(
        (*found, detector_checkpoint["threshold"]),
        (*windows, classifier_checkpoint["threshold"]),
    )
    return [
        {"box": [round(float(v), 1) for v in box], "length_m": float(length)}
        for box, length in zip(boxes, lengths, strict=True)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenes", type=Path, nargs="+", help="PlanetScope scenes, 3 m, RGB")
    parser.add_argument("--classifier", type=Path, default=ROOT / "models", help="holds planes.pt")
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "plane_detector.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "planet")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    models = load_models(args.classifier, args.detector, device)
    out = args.out / "train"
    out.mkdir(parents=True, exist_ok=True)
    for path in args.scenes:
        image = np.array(Image.open(path).convert("RGB"))
        planes = label_planes(image, models, device)
        shutil.copyfile(path, out / f"{path.stem}.png")
        info = {
            "image_id": path.stem,
            "location": path.stem,
            "split": "train",
            "source": str(path),
            "width": image.shape[1],
            "height": image.shape[0],
            "pixel_m": 3.0,
            "planes": planes,
        }
        (out / f"{path.stem}.json").write_text(json.dumps(info, indent=1))
        sure = sum(p["length_m"] > 0 for p in planes)
        print(f"{path.stem}: {sure} planes, {len(planes) - sure} doubtful spots")


if __name__ == "__main__":
    main()

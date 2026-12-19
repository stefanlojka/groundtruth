"""Assemble the static Hugging Face Space for the web demo in dist/space.

Copies demo/ with the trained models, and scores every window of a few sample scenes so the
page can show them without running a model. The models, datasets and scores are not
tracked in git. Run after `gt-train download all`, `train all` and `export all`:

    uv run python scripts/build_space.py
    hf upload <user>/<space> dist/space . --repo-type space --exclude .groundtruth-space

Scoring the examples takes a few minutes the first time; the scores are cached in
dist/cache, keyed by the model, the scene and the stride.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
sys.path.insert(0, str(DEMO))
from scanner import Model, score_windows  # noqa: E402

DEMO_FILES = [
    "index.html", "app.js", "detect.js", "geo.js", "scan-worker.js", "style.css", "README.md",
]  # fmt: skip
TASKS = ("planes", "ships")
# (id, title, task, scene under the data directory), shown in this order.
EXAMPLES = [
    ("sfo", "San Francisco International Airport", "planes", "planes/scenes/scene_1.png"),
    ("sfbay", "San Francisco Bay", "ships", "ships/scenes/sfbay_1.png"),
    ("long-beach", "Long Beach", "ships", "ships/scenes/lb_1.png"),
]
MARKER = ".groundtruth-space"


def cached_scores(model: Model, model_path: Path, scene_path: Path, stride: int, cache: Path):
    key = hashlib.sha256()
    for part in (model_path.read_bytes(), scene_path.read_bytes(), str(stride).encode()):
        key.update(hashlib.sha256(part).digest())
    path = cache / f"{key.hexdigest()}.bin"
    if not path.exists():
        start = time.perf_counter()
        scene = np.asarray(Image.open(scene_path).convert("RGB"))
        _, _, scores = score_windows(model, scene, stride)
        cache.mkdir(parents=True, exist_ok=True)
        scores.astype("<f4").tofile(path)
        print(f"  scored {scores.size:,} windows in {time.perf_counter() - start:.0f} s")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "space")
    parser.add_argument("--cache", type=Path, default=ROOT / "dist" / "cache")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    out: Path = args.out

    if out.exists() and any(out.iterdir()) and not (out / MARKER).exists():
        sys.exit(f"{out} exists and was not built by this script; choose another --out")
    needed = [args.models_dir / f"{t}{s}" for t in TASKS for s in (".onnx", ".json")]
    needed += [args.data_dir / scene for *_, scene in EXAMPLES]
    if missing := [p for p in needed if not p.is_file()]:
        listed = ", ".join(map(str, missing))
        sys.exit(f"missing: {listed}; run gt-train download, train and export first")

    shutil.rmtree(out, ignore_errors=True)
    (out / "models").mkdir(parents=True)
    (out / "examples").mkdir()
    (out / MARKER).touch()
    for name in DEMO_FILES:
        shutil.copy2(DEMO / name, out / name)
    models = {}
    for task in TASKS:
        for suffix in (".onnx", ".json"):
            shutil.copy2(args.models_dir / f"{task}{suffix}", out / "models" / f"{task}{suffix}")
        models[task] = Model(out / "models" / f"{task}.onnx")  # fails early if broken

    index = []
    for example_id, title, task, scene in EXAMPLES:
        print(f"{title} ({task})")
        model = models[task]
        stride = max(model.tile_size // 4, 1)  # the CLI's and the page's default
        scores = cached_scores(
            model, args.models_dir / f"{task}.onnx", args.data_dir / scene, stride, args.cache
        )
        shutil.copy2(scores, out / "examples" / f"{example_id}.bin")
        with Image.open(args.data_dir / scene) as image:
            image = image.convert("RGB")
            image.save(out / "examples" / f"{example_id}.jpg", quality=90)
            width, height = image.size
            image.thumbnail((240, 240))
            image.save(out / "examples" / f"{example_id}-thumb.jpg", quality=85)
        index.append({
            "id": example_id, "title": title, "task": task,
            "image": f"examples/{example_id}.jpg",
            "thumbnail": f"examples/{example_id}-thumb.jpg",
            "scores": f"examples/{example_id}.bin",
            "width": width, "height": height, "stride": stride,
        })  # fmt: skip
    (out / "examples" / "index.json").write_text(json.dumps(index, indent=2) + "\n")

    files = [p for p in out.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(f"{out}: {len(files)} files, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

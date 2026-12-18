"""Assemble the Hugging Face Space for the web demo in dist/space.

Copies demo/ together with the trained models and example crops of the datasets' sample
scenes, which are not tracked in git. Run after `gt-train download all`, `train all` and
`export all`:

    uv run python scripts/build_space.py
    hf upload <user>/<space> dist/space . --repo-type space --exclude .groundtruth-space
"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
sys.path.insert(0, str(DEMO))
from scanner import Model  # noqa: E402

DEMO_FILES = ["app.py", "scanner.py", "requirements.txt", "README.md"]
# Crops (left, top, width, height) of sample scenes with several objects, small enough to
# scan in well under a minute on a free CPU Space. Kept in step with EXAMPLES in app.py.
CROPS = {
    "sfo-gates.png": ("planes/scenes/scene_1.png", (380, 380, 300, 240)),
    "sfo-terminal.png": ("planes/scenes/scene_1.png", (660, 70, 260, 160)),
    "sfbay-anchorage.png": ("ships/scenes/sfbay_1.png", (1600, 400, 700, 600)),
    "sfbay-east.png": ("ships/scenes/sfbay_1.png", (2080, 1140, 640, 600)),
}
MARKER = ".groundtruth-space"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "space")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    out: Path = args.out

    if out.exists() and any(out.iterdir()) and not (out / MARKER).exists():
        sys.exit(f"{out} exists and was not built by this script; choose another --out")
    missing = [p for p in [*(args.models_dir / f"{t}.onnx" for t in ("planes", "ships")),
                           *(args.data_dir / scene for scene, _ in CROPS.values())]
               if not p.is_file()]  # fmt: skip
    if missing:
        listed = ", ".join(map(str, missing))
        sys.exit(f"missing: {listed}; run gt-train download, train and export first")

    shutil.rmtree(out, ignore_errors=True)
    (out / "models").mkdir(parents=True)
    (out / "examples").mkdir()
    (out / MARKER).touch()
    for name in DEMO_FILES:
        shutil.copy2(DEMO / name, out / name)
    for task in ("planes", "ships"):
        for suffix in (".onnx", ".json"):
            shutil.copy2(args.models_dir / f"{task}{suffix}", out / "models" / f"{task}{suffix}")
        Model(out / "models" / f"{task}.onnx")  # fails early on a broken model or sidecar
    for name, (scene, (left, top, width, height)) in CROPS.items():
        with Image.open(args.data_dir / scene) as image:
            image.convert("RGB").crop((left, top, left + width, top + height)).save(
                out / "examples" / name
            )

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {sum(1 for p in out.rglob('*') if p.is_file())} files, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

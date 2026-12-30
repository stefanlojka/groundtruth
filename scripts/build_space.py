"""Assemble the static Hugging Face Space for the web demo in dist/space.

Copies demo/ with the trained models, and scores every window of a few sample scenes so the
page can show them without running a model. The models, datasets and scores are not
tracked in git. Run after `gt-train download all`, `train all` and `export all`, and for the
plane detector after `train-detector`, `export-detector` and `scripts/earthview.py`, which
makes its example scene:

    uv run python scripts/build_space.py
    hf upload <user>/<space> dist/space . --repo-type space --exclude .groundtruth-space

Scoring the examples takes a few minutes the first time; the scores are cached in
dist/cache, keyed by the model, the scene and the stride.

The sample scenes are PNGs without a georeference, but some of the dataset's tiles were cut
from them, and each tile's file name gives the longitude and latitude of its centre. An
example with enough such tiles gets a georeference fitted to them, so the page shows where
its detections are. An EarthView scene has its own, in the record beside it.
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
from groundtruth.data import TileSet, load_tiles  # noqa: E402
from scanner import PEAK_FLOOR, Detector, Model, score_windows  # noqa: E402
from scene_sources import find_tiles  # noqa: E402

DEMO_FILES = [
    "index.html", "app.js", "detect.js", "geo.js", "scan-worker.js", "style.css", "README.md",
]  # fmt: skip
TASKS = ("planes", "ships")
# The plane detector, which the page calls the task "detector".
DETECTOR = "plane_detector"
# (id, title, task, scene under the data directory), shown in this order.
EXAMPLES = [
    ("dubai", "Dubai International Airport", "detector", "earthview/3m/test/DXB_20221203.png"),
    ("sfo", "San Francisco International Airport", "planes", "planes/scenes/scene_1.png"),
    ("sfbay", "San Francisco Bay", "ships", "ships/scenes/sfbay_1.png"),
    ("long-beach", "Long Beach", "ships", "ships/scenes/lb_1.png"),
]
MARKER = ".groundtruth-space"
# A georeference is fitted only to this many tiles or more, and kept only if it places every
# tile's centre within this many pixels of where the tile was found.
MIN_TILES = 10
MAX_RESIDUAL_PX = 1.0


def georeference(scene: np.ndarray, tiles: TileSet) -> dict | None:
    """Fit longitude and latitude to pixels, from the dataset tiles found in the scene.

    Returns the page's georeference, ``{"transform": [lon0, a, b, lat0, d, e], "epsg": 4326}``
    with lon = lon0 + a col + b row and lat = lat0 + d col + e row, where (col, row) counts
    pixels from the scene's top-left corner; or None with too few tiles. Over a few
    kilometres an affine fit to longitude and latitude is within centimetres of the scenes'
    map projection, so the residuals measure the tiles' coordinates.
    """
    found = find_tiles(scene, tiles.images)
    if len(found) < MIN_TILES:
        return None
    half = tiles.images.shape[1] / 2
    pixels = np.array([[1.0, x + half, y + half] for x, y, _ in found])
    coordinates = tiles.coordinates[[i for *_, i in found]]
    (lon, *_), (lat, *_) = (np.linalg.lstsq(pixels, c, rcond=None) for c in coordinates.T)
    residual = coordinates - np.c_[pixels @ lon, pixels @ lat]
    # In pixels, through the fitted map from pixel steps to degrees.
    worst = np.abs(np.linalg.solve([lon[1:], lat[1:]], residual.T)).max()
    if not worst <= MAX_RESIDUAL_PX:
        raise ValueError(f"tile coordinates disagree by up to {worst:.1f} px; not georeferenced")
    return {"transform": [*lon, *lat], "epsg": 4326, "tiles": len(found), "residual_px": worst}


def recorded_georeference(scene_path: Path) -> dict:
    """The page's georeference of an EarthView scene, from the record `scripts/earthview.py`
    writes beside it: map x = t[0] + t[1] col + t[2] row and y = t[3] + t[4] col + t[5] row."""
    record = json.loads(scene_path.with_suffix(".json").read_text())
    a, b, x0, d, e, y0 = record["transform"]  # as rasterio orders an affine transform
    return {"transform": [x0, a, b, y0, d, e], "epsg": record["epsg"]}


def cached_scores(
    model: Model | Detector, model_path: Path, scene_path: Path, stride: int | None, cache: Path
):
    """A file with every window's score at the given stride, or with the detector's peaks."""
    key = hashlib.sha256()
    setting = f"peaks from {PEAK_FLOOR}" if stride is None else str(stride)
    for part in (model_path.read_bytes(), scene_path.read_bytes(), setting.encode()):
        key.update(hashlib.sha256(part).digest())
    path = cache / f"{key.hexdigest()}.bin"
    if not path.exists():
        start = time.perf_counter()
        scene = np.asarray(Image.open(scene_path).convert("RGB"))
        if stride is None:
            scores = model.peaks(scene)
            print(f"  found {len(scores):,} peaks in {time.perf_counter() - start:.0f} s")
        else:
            _, _, scores = score_windows(model, scene, stride)
            print(f"  scored {scores.size:,} windows in {time.perf_counter() - start:.0f} s")
        cache.mkdir(parents=True, exist_ok=True)
        scores.astype("<f4").tofile(path)
    return path


# 8-bit versions that go out with their detector. Only one that held what was asked of it
# beforehand is listed: an 8-bit radar detector found too few ships and is not.
EIGHT_BIT = {"sentinel2": "ships_8bit"}


def copy_command_line_models(models_dir: Path, out: Path) -> None:
    """The page doesn't use the radar and Sentinel-2 models, but releases take their models
    from the Space. A detector's 8-bit version goes with it if it is listed and there."""
    for sensor, script in (("radar", "sentinel1"), ("sentinel2", "sentinel2")):
        paths = [models_dir / sensor / f"ships{suffix}" for suffix in (".onnx", ".json")]
        if not all(p.is_file() for p in paths):
            print(f"no {sensor} model (scripts/{script}_detector.py export): left out")
            continue
        if sensor in EIGHT_BIT:
            small = [models_dir / sensor / f"{EIGHT_BIT[sensor]}{s}" for s in (".onnx", ".json")]
            paths += small if all(p.is_file() for p in small) else []
        (out / sensor).mkdir()
        for path in paths:
            shutil.copy2(path, out / sensor / path.name)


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
    needed = [args.models_dir / f"{t}{s}" for t in (*TASKS, DETECTOR) for s in (".onnx", ".json")]
    needed += [args.data_dir / scene for *_, scene in EXAMPLES]
    needed += [(args.data_dir / s).with_suffix(".json") for *_, t, s in EXAMPLES if t == "detector"]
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
    for suffix in (".onnx", ".json"):
        shutil.copy2(
            args.models_dir / f"{DETECTOR}{suffix}", out / "models" / f"{DETECTOR}{suffix}"
        )
    models["detector"] = Detector(out / "models" / f"{DETECTOR}.onnx")

    copy_command_line_models(args.models_dir, out / "models")

    tiles = {task: load_tiles(task, args.data_dir) for task in TASKS}
    index = []
    for example_id, title, task, scene in EXAMPLES:
        print(f"{title} ({task})")
        model = models[task]
        detector = task == "detector"
        # The CLI's and the page's default stride; the detector has no windows to place.
        stride = None if detector else max(model.tile_size // 4, 1)
        model_path = args.models_dir / f"{DETECTOR if detector else task}.onnx"
        scores = cached_scores(model, model_path, args.data_dir / scene, stride, args.cache)
        shutil.copy2(scores, out / "examples" / f"{example_id}.bin")
        with Image.open(args.data_dir / scene) as image:
            image = image.convert("RGB")
            if detector:
                geo = recorded_georeference(args.data_dir / scene)
            elif geo := georeference(np.asarray(image), tiles[task]):
                print(f"  georeferenced from {geo['tiles']} tiles, "
                      f"within {geo['residual_px']:.2f} px")  # fmt: skip
            image.save(out / "examples" / f"{example_id}.jpg", quality=90)
            width, height = image.size
            image.thumbnail((240, 240))
            image.save(out / "examples" / f"{example_id}-thumb.jpg", quality=85)
        computed = {"peaks": f"examples/{example_id}.bin", "floor": PEAK_FLOOR}
        if not detector:
            computed = {"scores": f"examples/{example_id}.bin", "stride": stride}
        index.append({
            "id": example_id, "title": title, "task": task,
            "image": f"examples/{example_id}.jpg",
            "thumbnail": f"examples/{example_id}-thumb.jpg",
            "width": width, "height": height,
        } | computed | ({"geo": geo} if geo else {}))  # fmt: skip
    (out / "examples" / "index.json").write_text(json.dumps(index, indent=2) + "\n")

    files = [p for p in out.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(f"{out}: {len(files)} files, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

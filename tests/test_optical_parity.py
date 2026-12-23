"""`groundtruth optical` sees a scene as the Python code its network was trained with does."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentinel2_detector import read_image, scale  # noqa: E402

MODEL = ROOT / "crates/groundtruth/tests/fixtures/optical.onnx"


def write_scene(folder, interleave):
    """A sea with a step between two tiles, land, a cloud, one over a ship, and no data."""
    rng = np.random.default_rng(0)
    height, width = 203, 251  # no multiple of anything
    image = rng.normal(1100, 25, (4, height, width))
    image[:, :, 130:] += 250
    for row, col in rng.integers(0, (height, width), (60, 2)):
        image[:, row : row + 3, col : col + 3] += rng.uniform(300, 9000)
    image[:, 180:, :30] = 0
    image[2, 100:104, 200:204] = 0  # in one band only
    clear = np.ones((height, width), np.uint8)
    clear[20:60, 60:110] = 0  # a cloud
    clear[120:135, 60:80] = 0  # 300 pixels: may be a ship
    image[:, 125:129, 65:75] += 3000
    water = np.ones((height, width), np.uint8)
    water[60:90, :25] = 0
    profile = {"driver": "GTiff", "width": width, "height": height, "crs": "EPSG:32632"}
    profile["transform"] = rasterio.transform.from_origin(600_000, 6_200_000, 10, 10)
    profile |= {"compress": "deflate", "tiled": True, "blockxsize": 64, "blockysize": 64}
    folder.mkdir()
    with rasterio.open(
        folder / "image.tif", "w", count=4, dtype="uint16", interleave=interleave, **profile
    ) as f:
        f.write(image.clip(0, 65535).astype(np.uint16))
    for name, mask in (("clear.tif", clear), ("water.tif", water)):
        with rasterio.open(folder / name, "w", count=1, dtype="uint8", **profile) as f:
            f.write(mask, 1)


@pytest.mark.parametrize("interleave", ["pixel", "band"])
def test_rust_sees_what_python_sees(tmp_path, rust_binary, interleave):
    scene = tmp_path / "scene"
    write_scene(scene, interleave)
    image, _, sea = read_image(scene)
    assert sea[127, 70] and not sea[40, 80] and not sea[102, 202]
    # What the stand-in model scores: a cell's brightest near infrared, 1 at 5.
    rows, cols = (n // 2 for n in sea.shape)
    near = scale(image, sea)[3, : 2 * rows, : 2 * cols].astype(np.float32)
    scores = (near.reshape(rows, 2, cols, 2).max((1, 3)) / 5).clip(0, 1)
    padded = np.lib.stride_tricks.sliding_window_view(np.pad(scores, 1), (3, 3))
    neighbors = np.sort(padded.reshape(rows, cols, 9), -1)[..., :-1].max(-1)
    # Python keeps the input in half precision, so a cell that barely wins may not in Rust.
    close = 1e-3
    on_sea = sea[1::2, 1::2][:rows, :cols] & (scores >= 0.1 + close)
    clear_peaks = {
        (2 * c + 1, 2 * r + 1) for r, c in np.argwhere(on_sea & (scores > neighbors + close))
    }
    assert len(clear_peaks) > 30

    command = [rust_binary, "optical", "-m", MODEL, scene, "--threshold", "0.1", "--json"]
    out = subprocess.run(command, check=True, capture_output=True, text=True)
    found = {(d["x"], d["y"]): d["score"] for d in json.loads(out.stdout)["detections"]}
    assert clear_peaks <= found.keys()
    for (x, y), score in found.items():
        row, col = int(y) // 2, int(x) // 2
        assert sea[int(y), int(x)]
        assert score == pytest.approx(scores[row, col], abs=close)
        assert score >= neighbors[row, col] - 2 * close

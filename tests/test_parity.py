"""Cross-language numerical parity check between Python ONNX Runtime and the Rust CLI."""

import json
import subprocess

import numpy as np
import torch
from PIL import Image

from groundtruth.export import INPUT_NAME, OUTPUT_NAME, SCHEMA_VERSION, export_onnx, onnx_scores
from groundtruth.model import ProbabilityModel, TileClassifier


def test_rust_cli_matches_python_onnx_scores(tmp_path, rust_binary):
    torch.manual_seed(0)
    tile_size = 20
    model = ProbabilityModel(TileClassifier(input_size=32, pretrained=False)).eval()
    onnx_path = tmp_path / "planes.onnx"
    export_onnx(model, tile_size, onnx_path)

    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "task": "planes",
        "positive_label": "plane",
        "negative_label": "no-plane",
        "tile_size": tile_size,
        "threshold": 0.5,
        "input": {"name": INPUT_NAME, "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
        "output": {"name": OUTPUT_NAME, "meaning": "probability of plane"},
    }
    (tmp_path / "planes.json").write_text(json.dumps(sidecar, indent=2) + "\n")

    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, size=(6, tile_size, tile_size, 3), dtype=np.uint8)
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()
    for i, img in enumerate(images):
        Image.fromarray(img).save(tiles_dir / f"tile_{i:02d}.png")

    expected = onnx_scores(onnx_path, images)

    proc = subprocess.run(
        [
            str(rust_binary),
            "classify",
            "-m",
            str(onnx_path),
            str(tiles_dir),
            "--device",
            "cpu",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rust_results = json.loads(proc.stdout)
    rust_scores = np.array([item["score"] for item in rust_results], dtype=np.float32)

    np.testing.assert_allclose(rust_scores, expected, atol=1e-6)

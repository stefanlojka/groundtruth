"""Cross-language numerical parity check between Python ONNX Runtime and the Rust CLI."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from groundtruth.export import INPUT_NAME, OUTPUT_NAME, SCHEMA_VERSION, export_onnx, onnx_scores
from groundtruth.model import ProbabilityModel, TileClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rust_binary() -> Path:
    """The binary to test: ``GROUNDTRUTH_BIN`` as given, else the newest local build.

    Skips when there is no local build, or when it is older than the Rust sources, so a
    stale binary never decides the result.
    """
    if env_bin := os.environ.get("GROUNDTRUTH_BIN"):
        return Path(env_bin)
    builds = [REPO_ROOT / "target" / profile / "groundtruth" for profile in ("debug", "release")]
    builds = [b for b in builds if b.is_file()]
    if not builds:
        pytest.skip("Rust binary not built; run `cargo build` or set GROUNDTRUTH_BIN")
    binary = max(builds, key=lambda b: b.stat().st_mtime_ns)
    sources = [REPO_ROOT / "Cargo.toml", REPO_ROOT / "Cargo.lock"]
    sources += [p for p in (REPO_ROOT / "crates").rglob("*") if p.is_file()]
    if max(p.stat().st_mtime_ns for p in sources) > binary.stat().st_mtime_ns:
        pytest.skip(f"{binary} is older than the Rust sources; run `cargo build`")
    return binary


def test_rust_cli_matches_python_onnx_scores(tmp_path):
    binary = _rust_binary()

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
            str(binary),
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

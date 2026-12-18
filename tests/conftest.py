import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def write_synthetic_tiles(data_dir: Path, task: str, size: int, scenes: int = 40) -> None:
    """Write an easy stand-in dataset: positives have a bright square on a dark tile.

    Uses the real file naming scheme, with several tiles per scene, so the scene-based
    split has something to work with.
    """
    rng = np.random.default_rng(0)
    tiles_dir = data_dir / task / "tiles"
    tiles_dir.mkdir(parents=True)
    for scene in range(scenes):
        scene_id = f"20170101_{scene:06d}_0c0c"
        for k in range(6):
            label = k % 2
            pixels = rng.integers(0, 60, size=(size, size, 3), dtype=np.uint8)
            if label:
                lo, hi = size // 4, 3 * size // 4
                pixels[lo:hi, lo:hi] = rng.integers(200, 256, size=(hi - lo, hi - lo, 3))
            name = f"{label}__{scene_id}__-122.{k}_{37 + scene}.5.png"
            Image.fromarray(pixels).save(tiles_dir / name)


@pytest.fixture
def synthetic_planes(tmp_path: Path) -> Path:
    """A data directory holding a small synthetic ``planes`` dataset."""
    data_dir = tmp_path / "data"
    write_synthetic_tiles(data_dir, "planes", size=20)
    return data_dir


@pytest.fixture
def rust_binary() -> Path:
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

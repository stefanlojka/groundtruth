from pathlib import Path

import numpy as np
import pytest
from PIL import Image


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

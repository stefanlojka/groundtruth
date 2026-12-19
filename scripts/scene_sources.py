"""Report which split each sample scene's tiles went to, by finding the tiles in the scenes.

Each dataset ships a few large scenes beside its tiles, and some tiles were cut from them.
A tile cut from a scene occurs in it pixel for pixel, so searching every scene for every
tile shows which scenes supplied training, validation or test tiles, and which supplied
none. Only scans of a scene that supplied no training tiles say anything about how well
a model generalizes. Run after `gt-train download all`:

    uv run python scripts/scene_sources.py

Tiles of a single colour are left out: they match any blank area, such as the black
border of a scene, whichever scene they were cut from.
"""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from groundtruth.data import DATASETS, SPLITS, load_tiles, split_for_scene  # noqa: E402


def _keys(top_left: np.ndarray, right: np.ndarray, below: np.ndarray) -> np.ndarray:
    """Pack the first two pixels of a tile's top row and two channels of the pixel below
    the first into one 64-bit number. Equal tiles have equal keys; equal keys are then
    checked pixel by pixel."""
    parts = np.concatenate([top_left, right, below[..., :2]], axis=-1).astype(np.uint64)
    key = np.zeros(parts.shape[:-1], np.uint64)
    for i in range(8):
        key |= parts[..., i] << np.uint64(8 * i)
    return key


def find_tiles(scene: np.ndarray, tiles: np.ndarray) -> list[tuple[int, int, int]]:
    """Every place a tile occurs in a scene, as ``(x, y, tile index)``.

    ``scene`` is ``(H, W, 3)`` and ``tiles`` ``(N, n, n, 3)``, both ``uint8``. Tiles of a
    single colour are skipped.
    """
    n = tiles.shape[1]
    h, w = scene.shape[:2]
    if h < n or w < n:
        return []
    flat = tiles.reshape(len(tiles), -1, 3)
    plain = (flat == flat[:, :1]).all(axis=(1, 2))
    candidates = np.flatnonzero(~plain)
    tile_keys = _keys(tiles[candidates, 0, 0], tiles[candidates, 0, 1], tiles[candidates, 1, 0])
    by_key = collections.defaultdict(list)
    for index, key in zip(candidates, tile_keys, strict=True):
        by_key[int(key)].append(int(index))

    # The same key for every position a tile could start at.
    rows, cols = h - n + 1, w - n + 1
    scene_keys = _keys(scene[:rows, :cols], scene[:rows, 1 : cols + 1], scene[1 : rows + 1, :cols])
    found = []
    for y, x in zip(*np.nonzero(np.isin(scene_keys, tile_keys)), strict=True):
        window = scene[y : y + n, x : x + n]
        for index in by_key[int(scene_keys[y, x])]:
            if np.array_equal(window, tiles[index]):
                found.append((int(x), int(y), index))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--split-seed", type=int, default=0, help="as used for training")
    args = parser.parse_args()

    for task in DATASETS:
        tiles = load_tiles(task, args.data)
        print(f"{task}:")
        for path in sorted((args.data / task / "scenes").glob("*.png")):
            with Image.open(path) as img:
                scene = np.asarray(img.convert("RGB"))
            splits = collections.Counter(
                split_for_scene(str(tiles.scene_ids[i]), args.split_seed)
                for *_, i in find_tiles(scene, tiles.images)
            )
            counts = ", ".join(f"{splits[s]} {s}" for s in SPLITS if splits[s]) or "none"
            print(f"  {path.name:14} tiles found: {counts}")


if __name__ == "__main__":
    main()

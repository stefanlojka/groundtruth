import numpy as np

from scene_sources import find_tiles


def test_finds_each_tile_where_it_was_cut_and_nowhere_else():
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 256, size=(50, 60, 3), dtype=np.uint8)
    scene[40:, :] = 0  # a black border
    cut = [scene[3:11, 7:15], scene[30:38, 52:60]]  # one touching the right edge
    near_miss = scene[20:28, 20:28].copy()
    near_miss[7, 7] ^= 1  # one channel of one pixel differs
    other = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    blank = np.zeros((8, 8, 3), np.uint8)  # matches the border, but says nothing
    tiles = np.stack([other, cut[0], near_miss, blank, cut[1]])

    assert find_tiles(scene, tiles) == [(7, 3, 1), (52, 30, 4)]


def test_a_scene_smaller_than_a_tile_has_no_tiles():
    tiles = np.ones((1, 8, 8, 3), np.uint8)
    assert find_tiles(np.ones((7, 20, 3), np.uint8), tiles) == []

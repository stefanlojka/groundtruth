"""The Space builder's georeferencing of example scenes from the dataset tiles cut from them,
and the models it copies for the command-line tool."""

import json
import shutil

import numpy as np
import pytest

from build_space import (
    MIN_TILES,
    copy_command_line_models,
    georeference,
    recorded_georeference,
)
from groundtruth.data import DATASETS, TileSet

# lon = lon0 + a col + b row, lat = lat0 + d col + e row: 3 m pixels near San Francisco, turned
# by about 0.4 degrees as a UTM grid is there.
TRUE = np.array([-122.405, 3.4e-5, -2.2e-7, 37.632, -1.8e-7, -2.7e-5])
SIZE = 20


def _scene_and_tiles(count, rng):
    """A noise scene, and `count` tiles cut from it with their centres' coordinates."""
    scene = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    corners = rng.integers(0, [300 - SIZE, 200 - SIZE], (count, 2))
    images = np.stack([scene[y : y + SIZE, x : x + SIZE] for x, y in corners])
    centres = np.c_[np.ones(count), corners + SIZE / 2]
    coordinates = np.c_[centres @ TRUE[:3], centres @ TRUE[3:]]
    labels = np.zeros(count, dtype=np.uint8)
    tiles = TileSet(DATASETS["planes"], images, labels, np.array(["s"] * count), coordinates)
    return scene, tiles


def test_recovers_the_scenes_georeference_from_its_tiles():
    scene, tiles = _scene_and_tiles(MIN_TILES, np.random.default_rng(0))
    geo = georeference(scene, tiles)
    assert geo["epsg"] == 4326
    assert geo["tiles"] == MIN_TILES
    assert geo["residual_px"] < 1e-6
    # The origin is the scene's top-left corner, not the first tile's centre.
    np.testing.assert_allclose(geo["transform"], TRUE, rtol=0, atol=1e-12)


def test_too_few_tiles_give_no_georeference():
    scene, tiles = _scene_and_tiles(MIN_TILES - 1, np.random.default_rng(1))
    assert georeference(scene, tiles) is None


def test_tiles_that_disagree_by_more_than_a_pixel_are_refused():
    scene, tiles = _scene_and_tiles(MIN_TILES + 5, np.random.default_rng(2))
    tiles.coordinates[0, 0] += 10 * TRUE[1]  # one tile placed 10 pixels to the east
    with pytest.raises(ValueError, match="disagree by up to"):
        georeference(scene, tiles)


def test_a_command_line_model_is_copied_only_with_its_description(tmp_path, capsys):
    models, out = tmp_path / "models", tmp_path / "out"
    out.mkdir()
    for name in ("radar/ships.onnx", "sentinel2/ships.onnx", "sentinel2/ships.json"):
        (models / name).parent.mkdir(parents=True, exist_ok=True)
        (models / name).write_text(name)
    (models / "sentinel2" / "ships.pt").write_text("not published")
    copy_command_line_models(models, out)
    copied = {str(p.relative_to(out)): p.read_text() for p in out.rglob("*") if p.is_file()}
    assert copied == {n: n for n in ("sentinel2/ships.onnx", "sentinel2/ships.json")}
    assert "no radar model" in capsys.readouterr().out


def test_only_a_listed_8_bit_detector_goes_with_its_model(tmp_path):
    models, out = tmp_path / "models", tmp_path / "out"
    out.mkdir()
    for sensor in ("radar", "sentinel2"):
        (models / sensor).mkdir(parents=True)
        for name in ("ships.onnx", "ships.json", "ships_8bit.onnx", "ships_8bit.json"):
            (models / sensor / name).write_text(name)

    def copied():
        shutil.rmtree(out)
        out.mkdir()
        copy_command_line_models(models, out)
        return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())

    # The radar detector's 8-bit version failed its check: there on disk, not published.
    both = ["radar/ships.json", "radar/ships.onnx", "sentinel2/ships.json", "sentinel2/ships.onnx"]
    assert copied() == sorted([*both, "sentinel2/ships_8bit.json", "sentinel2/ships_8bit.onnx"])
    (models / "sentinel2" / "ships_8bit.json").unlink()  # and none without its description
    assert copied() == both


def test_an_earthview_scene_brings_its_own_georeference(tmp_path):
    # As scripts/earthview.py records it: 3 m pixels, north up, in a UTM zone.
    record = {"epsg": 32640, "transform": [3.0, 0.0, 332908.0, 0.0, -3.0, 2796487.0]}
    (tmp_path / "DXB.json").write_text(json.dumps(record))
    geo = recorded_georeference(tmp_path / "DXB.png")
    # The page's order: x = t[0] + t[1] col + t[2] row, y = t[3] + t[4] col + t[5] row.
    assert geo == {"transform": [332908.0, 3.0, 0.0, 2796487.0, 0.0, -3.0], "epsg": 32640}

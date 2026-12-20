"""The importer of PlanetScope airport scenes (scripts/planet_import.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from planet_import import (
    AIRPORTS,
    CLIP_PX,
    PIXEL_M,
    airport_in,
    clip_transform,
    import_scene,
    scene_name,
)


def test_each_airport_is_in_one_split():
    splits = [a.split for a in AIRPORTS.values()]
    assert len(AIRPORTS) == 30
    assert splits.count("train") == 22 and splits.count("test") == 8


def test_a_scene_belongs_to_the_one_airport_it_covers():
    assert airport_in(8.5, 50.0, 8.6, 50.1).code == "FRA"
    with pytest.raises(ValueError, match="none of the airports"):
        airport_in(0.0, 0.0, 0.1, 0.1)
    with pytest.raises(ValueError, match="expected exactly one"):
        airport_in(-5.0, 40.0, 10.0, 53.0)  # Madrid to Amsterdam


def test_planet_file_names_give_the_scene_and_its_date():
    assert scene_name(Path("20240501_101112_12_24a7_3B_Visual_clip.tif")) == (
        "20240501_101112_12_24a7",
        "2024-05-01",
    )
    assert scene_name(Path("frankfurt.tif")) == ("frankfurt", None)


def test_the_clip_is_centred_on_the_airport():
    a, _, c, _, e, f = clip_transform(1000.0, 2000.0)
    assert (c + a * CLIP_PX / 2, f + e * CLIP_PX / 2) == (1000.0, 2000.0)
    assert a == PIXEL_M and e == -PIXEL_M


def _geotiff(path: Path, code: str, dtype=np.uint8, alpha=True) -> Path:
    """A 7.5 x 7.5 km scene in UTM at 3 m around ``code``, grey, with a bright square on
    the airport's reference point; the alpha band marks its east edge as not covered."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    from planet_import import utm_epsg

    airport = AIRPORTS[code]
    epsg = utm_epsg(airport.lon, airport.lat)
    (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [airport.lon], [airport.lat])
    size = 2500
    bands = np.full((4, size, size), 90, dtype)
    middle = size // 2
    bands[:3, middle - 5 : middle + 5, middle - 5 : middle + 5] = 250
    bands[3] = 255
    bands[3, :, -700:] = 0  # the last 2.1 km, reaching into the clip, are outside the scene
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 4 if alpha else 3,
        "dtype": np.dtype(dtype).name,
        "crs": f"EPSG:{epsg}",
        "transform": from_origin(x - size * 1.5, y + size * 1.5, 3.0, 3.0),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands[: profile["count"]])
    return path


def _one_plane(image):
    return [{"box": [10.0, 10.0, 22.0, 22.0], "length_m": 30.0}]


def test_a_training_scene_is_clipped_around_its_airport_and_labeled(tmp_path):
    tif = _geotiff(tmp_path / "20240501_101112_12_24a7_3B_Visual.tif", "FRA")
    out = tmp_path / "planet"
    import_scene(tif, out, _one_plane)

    image_id = "FRA_20240501_101112_12_24a7"
    image = np.array(Image.open(out / "train" / f"{image_id}.png"))
    info = json.loads((out / "train" / f"{image_id}.json").read_text())
    assert image.shape == (CLIP_PX, CLIP_PX, 3)
    centre = CLIP_PX // 2
    assert image[centre, centre].min() > 200  # the square on the airport is in the middle
    assert image[centre, -1].max() == 0  # outside the scene stays black
    assert (info["location"], info["split"], info["acquired"]) == ("FRA", "train", "2024-05-01")
    assert info["planes"] == _one_plane(image) and info["reviewed"] is False
    assert 0.6 < info["covered"] < 0.9


def test_a_test_scene_starts_without_labels(tmp_path):
    tif = _geotiff(tmp_path / "madrid.tif", "MAD", alpha=False)
    out = tmp_path / "planet"
    assert "label it by hand" in import_scene(tif, out, _one_plane)
    info = json.loads((out / "test" / "MAD_madrid.json").read_text())
    assert info["split"] == "test" and info["planes"] == []


def test_a_reviewed_scene_is_kept(tmp_path):
    tif = _geotiff(tmp_path / "frankfurt.tif", "FRA")
    out = tmp_path / "planet"
    import_scene(tif, out, _one_plane)
    path = out / "train" / "FRA_frankfurt.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"reviewed": True, "planes": []}))
    assert "kept" in import_scene(tif, out, _one_plane)
    assert json.loads(path.read_text())["planes"] == []
    import_scene(tif, out, _one_plane, force=True)
    assert json.loads(path.read_text())["planes"] == _one_plane(None)


def test_analytic_products_are_refused(tmp_path):
    tif = _geotiff(tmp_path / "analytic.tif", "FRA", dtype=np.uint16)
    with pytest.raises(ValueError, match="8-bit RGB"):
        import_scene(tif, tmp_path / "planet")

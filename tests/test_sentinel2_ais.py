"""Ships reporting by AIS in Sentinel-2 images: how far a bright spot stands out from the sea."""

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("scipy")

from sentinel2_ais import baseline, bright_spots, look, standout, tile_time

SEA = 1100


def _sea(side=200):
    rng = np.random.default_rng(0)
    nir = (SEA + rng.normal(0, 10, (side, side))).astype(np.uint16)
    return nir, np.ones((side, side), bool)


def test_a_bright_pixel_stands_out_where_it_is():
    nir, sea = _sea()
    nir[103, 98] = SEA + 500
    sigmas, row, col = standout(nir, sea, 100.5, 100.5)
    assert 40 < sigmas < 60
    assert (row, col) == (103.5, 98.5)
    assert standout(nir, sea, 60.5, 140.5)[0] < 6  # only noise there


def test_a_place_near_land_or_the_edge_is_left_out():
    nir, sea = _sea()
    assert standout(nir, sea, 5.0, 100.0) is None
    sea[:, :101] = False
    assert standout(nir, sea, 100.5, 100.5) is None


def test_the_wider_search_still_sees_enough_sea():
    nir, sea = _sea()
    nir[120, 100] = SEA + 500  # 200 m south
    assert standout(nir, sea, 100.5, 100.5)[0] < 6
    assert standout(nir, sea, 100.5, 100.5, 250.0)[1:] == (120.5, 100.5)


def test_bright_spots_are_found_on_the_sea_only():
    nir, sea = _sea()
    nir[50:53, 60:64] = SEA + 800
    nir[51, 61] = SEA + 900  # one ship, one spot
    nir[150, 150] = SEA + 900
    sea[140:160, 140:160] = False
    spots, sigmas = bright_spots(nir, sea, 10)
    assert spots.tolist() == [[51.5, 61.5]]
    assert sigmas[0] > 50


def _write_scene(folder, nir):
    """A scene of two reporting ships, one of them with nothing in the image."""
    import json

    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp

    side = nir.shape[0]
    grid = from_origin(600_000, 6_200_000, 10, 10)
    profile = dict(driver="GTiff", width=side, height=side, crs="EPSG:32632", transform=grid)
    with rasterio.open(folder / "image.tif", "w", count=4, dtype="uint16", **profile) as f:
        f.write(np.stack([nir] * 4))
    for name in ("clear.tif", "water.tif"):
        with rasterio.open(folder / name, "w", count=1, dtype="uint8", **profile) as f:
            f.write(np.ones((side, side), np.uint8), 1)
    places = [(200.5, 200.5), (300.5, 120.5)]
    lons, lats = warp(
        "EPSG:32632", "EPSG:4326", *zip(*[grid @ (c, r) for r, c in places], strict=True)
    )
    bbox = [min(lons) - 1, min(lats) - 1, max(lons) + 1, max(lats) + 1]
    times = {"start": "2026-07-15T10:45:00+00:00", "end": "2026-07-15T10:45:00+00:00"}
    info = {"bbox": bbox, "item_bbox": bbox, "orbit_state": "descending"} | times
    (folder / "scene.json").write_text(json.dumps(info))
    rows = ["time,mmsi,lat,lon,sog,cog,heading,length,type,name"]
    for i, (lon, lat) in enumerate(zip(lons, lats, strict=True)):
        for minute in (44, 46):
            when = f"2026-07-15T10:{minute}:00+00:00"
            rows.append(f"{when},{i},{lat},{lon},0,0,nan,12,Pleasure,")
    (folder / "ais.csv").write_text("\n".join(rows) + "\n")


def test_reporting_ships_are_measured_and_counted(tmp_path):
    nir, _ = _sea(400)
    nir[200, 201] = SEA + 600  # the first ship
    nir[60, 320] = SEA + 600  # a boat that doesn't report
    _write_scene(tmp_path, nir)
    first, second = look(tmp_path)["ships"]
    assert first["sigmas"] > 40 and second["sigmas"] < 6
    result = baseline(tmp_path)
    assert result["ships"] == 2
    assert result["found"][0] == 1
    assert result["unmatched"][0] == 1
    assert result["km2"] == pytest.approx(16.0, rel=0.01)


def test_a_tiles_own_time_is_read_from_its_metadata(tmp_path):
    metadata = tmp_path / "MTD_TL.xml"
    metadata.write_text(
        '<SENSING_TIME metadataLevel="Standard">2026-07-15T10:44:57.437407Z</SENSING_TIME>'
        "<ULX>600000</ULX>\n<ULY>6400020</ULY>"
    )
    item = {"assets": {"granule-metadata": {"href": metadata.as_uri()}}}
    when, x, y = tile_time(item, "")
    assert when.isoformat() == "2026-07-15T10:44:57.437407+00:00"
    assert (x, y) == (600_000, 6_400_020)

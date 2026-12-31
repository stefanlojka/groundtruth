"""Ships reporting by AIS in Sentinel-2 images: how far a bright spot stands out from the sea."""

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("scipy")

from sentinel2_ais import (
    angles_at,
    baseline,
    bright_spots,
    covered,
    glint_angle,
    look,
    northing,
    pass_glint,
    pick_pass,
    standout,
    tile_time,
)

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


def _angles(name, values, band=""):
    rows = "".join(f"<VALUES>{' '.join(map(str, row))}</VALUES>" for row in values)
    return f"<{name}><COL_STEP>5000</COL_STEP><Values_List>{rows}</Values_List></{name}>"


def _tile_metadata(sun_zenith, view_zeniths, corner=(600000, 6400020), view_azimuths=None):
    """A tile's metadata with grids of 2 by 3 points: the sun, and one detector's view per
    entry of ``view_zeniths``, in the near-infrared band and, to be passed over, in another.
    Each detector looks from 100 degrees, or from its entry of ``view_azimuths``."""
    view_azimuths = view_azimuths or [100.0] * len(view_zeniths)
    text = f"<ULX>{corner[0]}</ULX>\n<ULY>{corner[1]}</ULY>"
    sun = _angles("Zenith", sun_zenith) + _angles("Azimuth", [[150.0] * 3] * 2)
    text += f"<Sun_Angles_Grid>{sun}</Sun_Angles_Grid>"
    for band in (7, 8):
        for detector, zenith in enumerate(view_zeniths):
            azimuth = (view_azimuths[detector] + 180 * (band == 8)) % 360
            view = _angles("Zenith", zenith) + _angles("Azimuth", [[azimuth] * 3] * 2)
            text += (
                f'<Viewing_Incidence_Angles_Grids bandId="{band}" detectorId="{detector}">'
                f"{view}</Viewing_Incidence_Angles_Grids>"
            )
    return text


def test_the_glint_angle_is_small_where_the_satellite_looks_into_the_suns_mirror_image():
    assert glint_angle(20.0, 150.0, 0.0, 0.0) == pytest.approx(20.0)  # from straight above
    assert glint_angle(30.0, 150.0, 30.0, 330.0) == pytest.approx(0.0, abs=1e-5)  # into it
    assert glint_angle(30.0, 150.0, 10.0, 330.0) == pytest.approx(20.0)
    assert glint_angle(30.0, 150.0, 10.0, 150.0) == pytest.approx(40.0)  # from the sun's side
    assert glint_angle(30.0, 150.0, 10.0, 240.0) == pytest.approx(31.5, abs=0.05)


def test_the_suns_and_the_views_angles_are_read_at_a_place_of_a_tile(tmp_path, monkeypatch):
    nan = float("nan")
    sun = [[20.0, 21.0, 22.0], [30.0, 31.0, 32.0]]
    # Two detectors: both see the middle of the top row, only the second the right of it.
    views = [[[4.0, 6.0, nan], [nan, nan, nan]], [[nan, 8.0, 9.0], [nan, nan, nan]]]
    text = _tile_metadata(sun, views)
    # 5 km east of the corner, on the top row: the nearest grid point is the second.
    assert angles_at(text, 600000 + 5400, 6400020 - 900) == pytest.approx((21, 150, 7, 100))
    assert angles_at(text, 600000 + 9000, 6400020 - 100) == pytest.approx((22, 150, 9, 100))
    assert angles_at(text, 600000 + 100, 6400020 - 5000) is None  # no detector looks there
    assert angles_at(text, 600000 - 4000, 6400020) is None  # west of the tile
    assert angles_at(text, 600000, 6400020 - 9000) is None  # south of its grid
    # Near the track one detector looks ahead and the next behind, here from either side of
    # north: between them the view is from the north, and nearer to straight down.
    text = _tile_metadata(sun, [[[3.0] * 3] * 2] * 2, view_azimuths=[350.0, 10.0])
    at = angles_at(text, 600000, 6400020)
    assert at[2] == pytest.approx(2.954, abs=1e-3)
    assert min(at[3], 360 - at[3]) == pytest.approx(0.0, abs=1e-6)

    # A pass takes the angle at its window's middle from a tile of the window's own zone.
    from rasterio.transform import from_origin

    import sentinel2_ais

    tiles = {}
    for name, corner, zenith in (
        ("T32VNH", (500000, 6400020), 50.0),
        ("T33VUC", (600000, 6400020), 20.0),
    ):
        file = tmp_path / f"{name}.xml"
        file.write_text(_tile_metadata([[zenith] * 3] * 2, [[[0.0] * 3] * 2], corner))
        tiles[name] = {"assets": {"granule-metadata": {"href": file.as_uri()}}}
    monkeypatch.setattr(sentinel2_ais, "_get_json", lambda url: {"token": ""})
    grid = from_origin(604000, 6400020, 10, 10), (200, 200)  # its middle 5 km east of the corner
    assert pass_glint(tiles, 33, *grid) == pytest.approx(20.0)
    assert pass_glint(tiles, 32, *grid) is None  # that tile's grid ends west of the window
    assert pass_glint({}, 33, *grid) is None


def test_a_southern_tile_lies_where_it_does_on_the_northern_grid():
    from rasterio.warp import transform as warp

    for tile, south, place in (("T34HBH", True, (18.4, -33.8)), ("T32VNH", False, (9.0, 56.0))):
        zone = int(tile[1:3])
        _, (own,) = warp("EPSG:4326", f"EPSG:{(32700 if south else 32600) + zone}", *zip(place))
        _, (north,) = warp("EPSG:4326", f"EPSG:{32600 + zone}", *zip(place))
        assert northing(tile, own) == pytest.approx(north, abs=0.01)


def _item(orbit, tile, processed, west, east, south=55.0, north=56.0):
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {
        "id": f"S2C_MSIL2A_20260306T103021_{orbit}_{tile}_{processed}",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def test_the_window_is_covered_by_outlines_not_tiles():
    window = [10.0, 55.2, 11.0, 55.8]
    assert covered([_item("R065", "T32VNH", "1", 9.0, 10.5)], window) == pytest.approx(
        0.5, abs=0.04
    )
    halves = [_item("R065", "T32VNH", "1", 9.0, 10.5), _item("R065", "T32VPH", "1", 10.5, 12.0)]
    assert covered(halves, window) == 1.0
    # Tiles overlap: what two of them show counts once, not not at all.
    both = [_item("R065", "T32VNH", "1", 9.0, 10.8), _item("R065", "T32VPH", "1", 10.2, 12.0)]
    assert covered(both, window) == 1.0
    assert covered([_item("R065", "T32VNH", "1", 12.0, 13.0)], window) == 0.0


def test_one_pass_is_picked_and_not_mixed_with_another():
    window = [10.0, 55.2, 11.0, 55.8]
    items = [
        _item("R065", "T32VPH", "20260306T140000", 10.6, 12.0),  # covers the east only
        _item("R108", "T32VPH", "20260306T150000", 9.0, 12.0),  # the same tile, all of it
        _item("R108", "T32VPH", "20260306T120000", 9.0, 12.0),  # an older processing
    ]
    tiles, share = pick_pass(items, window)
    assert share == 1.0
    assert [t["id"].split("_")[3:] for t in tiles.values()] == [
        ["R108", "T32VPH", "20260306T150000"]
    ]

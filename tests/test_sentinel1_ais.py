"""Comparing radar detections with AIS (scripts/sentinel1_ais.py), on synthetic data."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
rasterio = pytest.importorskip("rasterio")
from sentinel1_ais import (  # noqa: E402
    compare,
    extract_ais,
    open_sea,
    pass_time,
    ships_at_pass,
)

START = "2026-12-13T05:32:00Z"
INFO = {
    "item": "test",
    "product": "S1X_TEST",
    "start": START,
    "end": "2026-12-13T05:32:20Z",
    "orbit_state": "descending",
    "bbox": [10.95, 55.95, 11.05, 56.05],
    "item_bbox": [10.0, 55.0, 12.0, 57.0],
    "vv_checksum": "abc",
}


def test_a_descending_pass_sees_the_north_first():
    lats = np.array([57.0, 56.0, 55.0])
    assert pass_time(INFO, lats).tolist() == [0.0, 10.0, 20.0]
    rising = pass_time(INFO | {"orbit_state": "ascending"}, lats)
    assert rising.tolist() == [20.0, 10.0, 0.0]


def _ais(folder: Path, rows: list[list]) -> None:
    with (folder / "ais.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["time", "mmsi", "lat", "lon", "sog", "cog", "length", "type", "name"])
        out.writerows(rows)


def test_ships_are_placed_where_they_were_when_the_satellite_passed(tmp_path):
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    # The pass reaches 56.0 N at 05:32:10.
    _ais(
        tmp_path,
        [
            # Reports 20 s before and after: halfway between them.
            ["2026-12-13T05:31:50+00:00", "1", 55.99, 11.0, 10, 0, "", "Cargo", ""],
            ["2026-12-13T05:32:30+00:00", "1", 56.01, 11.0, 10, 0, 120, "Undefined", "ONE"],
            # One report 60 s before, heading east at 10 knots: placed by speed and course.
            ["2026-12-13T05:31:10+00:00", "2", 56.0, 11.0, 10, 90, 30, "Fishing", "TWO"],
            # Only a report 10 minutes old: left out.
            ["2026-12-13T05:22:10+00:00", "3", 56.0, 11.0, 0, 0, 50, "Tanker", "THREE"],
        ],
    )
    ships = {s["mmsi"]: s for s in ships_at_pass(tmp_path)}
    assert set(ships) == {"1", "2"}
    assert ships["1"]["lat"] == pytest.approx(56.0, abs=1e-6)
    assert (ships["1"]["length"], ships["1"]["type"], ships["1"]["name"]) == (120, "Cargo", "ONE")
    east_m = (ships["2"]["lon"] - 11.0) * 111_320 * np.cos(np.radians(56.0))
    assert east_m == pytest.approx(10 * 1852 / 3600 * 60, rel=0.01)


def test_ais_reports_are_kept_by_time_place_and_kind(tmp_path):
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    header = "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,"
    header += "COG,Heading,IMO,Callsign,Name,Ship type,Cargo type,Width,Length\n"
    lines = [
        "13/12/2026 05:30:00,Class A,1,56.0,11.0,,,10.1,90.0,,,,ONE,Cargo,,,120",
        "13/12/2026 05:30:00,Base Station,2,56.0,11.0,,,,,,,,,,,,",  # not a ship
        "13/12/2026 05:10:00,Class A,3,56.0,11.0,,,1,1,,,,,,,,",  # too early
        "13/12/2026 05:40:00,Class B,4,58.0,11.0,,,1,1,,,,,,,,",  # elsewhere
        "13/12/2026 05:47:10,Class B,5,56.0,11.0,,,1,1,,,,FIVE,,,,",  # 14:50 after the end
    ]
    archive = tmp_path / "aisdk-2026-12-13.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("aisdk-2026-12-13.csv", header + "\n".join(lines) + "\n")
    extract_ais(archive, tmp_path)
    rows = list(csv.DictReader((tmp_path / "ais.csv").open()))
    assert [r["mmsi"] for r in rows] == ["1", "5"]
    assert (rows[0]["sog"], rows[0]["length"], rows[0]["name"]) == ("10.1", "120.0", "ONE")


def test_the_open_sea_leaves_a_strip_along_the_coast():
    water = np.ones((5, 60), np.uint8)
    water[:, :10] = 0  # land in the west
    sea = open_sea(water, 200.0)
    # Column 29 is 20 px, 200 m, from the last land column, 9.
    assert not sea[:, :29].any() and sea[:, 29:].all()


def test_detections_are_compared_with_the_ships(tmp_path):
    """A 4 x 4 km scene at 56 N: a ship reporting by AIS, a ship that does not, and a
    bright quay along the coast, which the coastal strip leaves out."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp

    size, crs = 400, "EPSG:32632"
    (x0,), (y0,) = warp("EPSG:4326", crs, [10.97], [56.02])
    transform = from_origin(x0, y0, 10, 10)
    rng = np.random.default_rng(2)
    vv = (10 * np.log10(rng.gamma(4.4, 0.01 / 4.4, (size, size)))).astype(np.float32)
    water = np.ones((size, size), np.uint8)
    water[:, :40] = 0
    vv[:, 40:44] = 5.0  # the quay
    vv[100, 200] = vv[300, 300] = 5.0  # the two ships
    profile = {"driver": "GTiff", "width": size, "height": size, "count": 1, "crs": crs}
    with rasterio.open(
        tmp_path / "VV_dB.tif", "w", dtype="float32", transform=transform, **profile
    ) as f:
        f.write(vv, 1)
    with rasterio.open(
        tmp_path / "water.tif", "w", dtype="uint8", transform=transform, **profile
    ) as f:
        f.write(water, 1)
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    # The reporting ship is 150 m from where it shows, as a moving ship can be.
    (lon,), (lat,) = warp(crs, "EPSG:4326", [x0 + 2005 + 150], [y0 - 1005])
    _ais(
        tmp_path,
        [
            ["2026-12-13T05:31:00+00:00", "7", lat, lon, 0, 0, 80, "Cargo", "SEVEN"],
            ["2026-12-13T05:33:00+00:00", "7", lat, lon, 0, 0, 80, "Cargo", "SEVEN"],
        ],
    )
    result = compare(tmp_path, tolerance_m=500.0, contrast_db=10.0, coast_m=200.0)
    detections = [f for f in result["features"] if f["properties"]["kind"] == "detection"]
    ships = [f for f in result["features"] if f["properties"]["kind"] == "ais"]
    assert len(detections) == 2
    assert sorted(str(f["properties"]["ais_mmsi"]) for f in detections) == ["7", "None"]
    assert ships[0]["properties"]["found"] is True and ships[0]["properties"]["on_water"]
    assert result["properties"]["vv_checksum"] == "abc"
    assert json.loads((tmp_path / "comparison.geojson").read_text()) == result

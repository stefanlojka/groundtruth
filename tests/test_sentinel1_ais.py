"""Comparing radar detections with AIS (scripts/sentinel1_ais.py), on synthetic data."""

from __future__ import annotations

import csv
import json
import struct
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
rasterio = pytest.importorskip("rasterio")
from sentinel1_ais import (  # noqa: E402
    AIS_COLUMNS,
    antenna_to_centre,
    azimuth_shift,
    close_pairs,
    compare,
    extract_ais,
    incidence,
    lengths_in,
    open_sea,
    pass_time,
    satellite_heading,
    ships_at_pass,
    summary,
    water_mask,
)


def test_sea_beyond_the_land_cover_map_is_water(tmp_path, monkeypatch):
    # The map's tile ends in the middle: water, then land, then nothing, off the coast.
    from rasterio.transform import from_origin

    grid = from_origin(600_000, 6_200_000, 10, 10)
    cover = np.zeros((1, 6, 8), np.uint8)
    cover[0, :, :3], cover[0, :, 3:5] = 80, 30
    path = tmp_path / "map.tif"
    kind = {"driver": "GTiff", "width": 8, "height": 6, "count": 1, "dtype": "uint8"}
    with rasterio.open(path, "w", crs="EPSG:32632", transform=grid, nodata=0, **kind) as out:
        out.write(cover)
    tile = {"id": "map_2021_N54E009", "assets": {"map": {"href": str(path)}}}
    monkeypatch.setattr("sentinel1_ais._get_json", lambda *args: {"features": [tile]})
    monkeypatch.setattr("sentinel1_ais._signed", lambda href, collection: href)
    water, tiles = water_mask([10, 55, 11, 56], (6, 12), grid, "EPSG:32632")
    assert water[0].tolist() == [1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    assert tiles == ["map_2021_N54E009"]


def test_all_of_a_window_without_land_is_open_sea():
    assert open_sea(np.ones((40, 40), np.uint8), 200.0).all()


def test_a_ship_keeps_the_detection_beside_it():
    # The second ship has no detection. Least total distance would give it the first
    # ship's, and the first ship the far one: no pair within 200 m.
    ships = np.array([[200.5, 200.5], [300.5, 120.5]])
    detections = np.array([[60.5, 320.5], [200.5, 201.5]])
    assert close_pairs(detections, ships, 200.0).tolist() == [[1, 0]]
    assert close_pairs(detections[:1], ships, 200.0).shape == (0, 2)
    # As many as possible: the nearer detection goes to the ship that has no other.
    crowded = np.array([[200.5, 205.5], [200.5, 190.5]])
    ships = np.array([[200.5, 200.5], [200.5, 215.5]])
    assert sorted(close_pairs(crowded, ships, 120.0).tolist()) == [[0, 1], [1, 0]]


START = "2026-12-13T05:32:00Z"
INFO = {
    "item": "test",
    "product": "S1X_TEST",
    "start": START,
    "end": "2026-12-13T05:32:20Z",
    "orbit_state": "descending",
    "bbox": [10.95, 55.95, 11.05, 56.05],
    "item_bbox": [10.0, 55.0, 12.0, 57.0],
    # A descending pass looks west: the near edge of the swath is in the east.
    "footprint": [[10.0, 55.0], [12.0, 55.0], [12.0, 57.0], [10.0, 57.0], [10.0, 55.0]],
    "vv_checksum": "abc",
}


def _east_m(lon: float, lat: float = 56.0) -> float:
    return (lon - 11.0) * 111_320 * np.cos(np.radians(lat))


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
            # One report 60 s after, not moving and with no course: left where it was.
            ["2026-12-13T05:33:10+00:00", "4", 56.0, 11.0, 0, "nan", 14, "Sailing", "FOUR"],
            # Only a report 10 minutes old: left out.
            ["2026-12-13T05:22:10+00:00", "3", 56.0, 11.0, 0, 0, 50, "Tanker", "THREE"],
        ],
    )
    ships = {s["mmsi"]: s for s in ships_at_pass(tmp_path)}
    assert set(ships) == {"1", "2", "4"}
    assert (ships["4"]["lat"], ships["4"]["lon"]) == (56.0, 11.0)
    assert ships["1"]["lat"] == pytest.approx(56.0, abs=1e-6)
    assert (ships["1"]["length"], ships["1"]["type"], ships["1"]["name"]) == (120, "Cargo", "ONE")
    assert _east_m(ships["2"]["lon"]) == pytest.approx(10 * 1852 / 3600 * 60, rel=0.01)
    # These reports carry no heading: the course places ship 2 and is not given as one.
    assert np.isnan(ships["2"]["heading"]) and not ships["2"]["at_centre"]


def test_ships_with_few_reports_are_placed_if_it_is_known_where_they_were(tmp_path):
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    # The pass reaches 56.0 N at 05:32:10. All reports before and after are over 10 minutes apart.
    rest = [11.0, 10, 0, 100, "Cargo", ""]
    still = [11.0, 0.1, 0, 100, "Cargo", ""]
    _ais(
        tmp_path,
        [
            # The later report is 60 s away: placed by its speed and course, not the older one.
            ["2026-12-13T05:20:10+00:00", "1", 55.99, *rest],
            ["2026-12-13T05:33:10+00:00", "1", 56.0, *rest],
            # Neither is near, but it lay in the same place before and after.
            ["2026-12-13T04:27:10+00:00", "2", 56.0, *still],
            ["2026-12-13T05:40:10+00:00", "2", 56.001, *still],
            # It lay still too, but its later report is only 60 s away: placed by that one.
            ["2026-12-13T05:20:10+00:00", "6", 56.0, *still],
            ["2026-12-13T05:33:10+00:00", "6", 56.001, *still],
            # It moved 1.1 km in between: left out.
            ["2026-12-13T05:27:10+00:00", "3", 56.0, *still],
            ["2026-12-13T05:40:10+00:00", "3", 56.01, *still],
            # In the same place, but under way or at an unknown speed: left out.
            ["2026-12-13T05:27:10+00:00", "4", 56.0, *still],
            ["2026-12-13T05:40:10+00:00", "4", 56.0, *rest],
            ["2026-12-13T05:27:10+00:00", "5", 56.0, *still],
            ["2026-12-13T05:40:10+00:00", "5", 56.0, 11.0, "nan", *still[2:]],
        ],
    )
    ships = {s["mmsi"]: s["lat"] for s in ships_at_pass(tmp_path)}
    assert set(ships) == {"1", "2", "6"}
    assert ships["6"] == pytest.approx(56.001 - 0.1 * 1852 / 3600 * 60 / 111_320, abs=1e-6)
    north_m = -10 * 1852 / 3600 * 60
    assert ships["1"] == pytest.approx(56.0 + north_m / 111_320, abs=1e-5)
    assert 56.0008 < ships["2"] < 56.001  # nearer the report that is nearer in time


def test_a_ship_is_placed_at_its_centre_not_its_antenna(tmp_path):
    # Heading east, with the antenna 90 m from the bow, 10 m from the stern, 16 m from
    # starboard and 4 m from port: the centre is 40 m ahead and 6 m to starboard (south).
    lat, lon = antenna_to_centre(56.0, 11.0, 90.0, 90.0, 10.0, 16.0, 4.0)
    assert _east_m(lon) == pytest.approx(40.0, abs=0.01)
    assert (lat - 56.0) * 111_320 == pytest.approx(-6.0, abs=0.01)
    # Unknown heading: left where it is.
    assert antenna_to_centre(56.0, 11.0, float("nan"), 90, 10, 4, 16) == (56.0, 11.0)
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    with (tmp_path / "ais.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(AIS_COLUMNS)
        report = ["2026-12-13T05:32:10+00:00", "1", 56.0, 11.0, 0, 0, 270, "", "", ""]
        out.writerow([*report, 10, 90, 4, 4])
        # A ship that gives its heading and not where its antenna is stays at the antenna.
        out.writerow(["2026-12-13T05:32:10+00:00", "2", 56.0, 11.0, 0, 0, 135, 300, "", ""])
        out.writerow(["2026-12-13T05:32:10+00:00", "3", 56.0, 11.0, 0, 0, 511, 300, "", ""])
    ship, other, silent = ships_at_pass(tmp_path)
    assert ship["length"] == 100.0
    assert _east_m(ship["lon"]) == pytest.approx(40.0, abs=0.01)  # heading west, stern east
    assert (ship["heading"], ship["at_centre"]) == (270.0, True)
    assert (other["heading"], other["at_centre"], other["lon"]) == (135.0, False, 11.0)
    assert np.isnan(silent["heading"]) and not silent["at_centre"]  # 511: none to give


def test_the_satellite_flies_south_south_west_descending_and_looks_west():
    down = satellite_heading(INFO, 56.0)
    up = satellite_heading(INFO | {"orbit_state": "ascending"}, 56.0)
    assert 190 < down < 200 and 340 < up < 350
    # Incidence grows from the near edge of the swath (east) to the far edge (west).
    angles = [incidence(INFO, 56.0, lon) for lon in (11.99, 11.0, 10.01)]
    assert 29.1 <= angles[0] < angles[1] < angles[2] <= 46.0


def test_a_ship_moving_towards_the_radar_shows_ahead_along_the_track():
    heading = satellite_heading(INFO, 56.0)
    towards = (heading - 90) % 360  # the radar looks right of the track; it sits to the left
    north, east = azimuth_shift(INFO, 56.0, 11.0, 10.0, towards)
    ahead = north * np.cos(np.radians(heading)) + east * np.sin(np.radians(heading))
    assert np.hypot(north, east) == pytest.approx(ahead)
    # Some 115 s of slant range over speed, times the 10 knots' part seen by the radar.
    assert 250 < ahead < 400
    back = azimuth_shift(INFO, 56.0, 11.0, 10.0, (towards + 180) % 360)
    assert back == pytest.approx((-north, -east))
    # Moving along the track: no shift.
    assert np.hypot(*azimuth_shift(INFO, 56.0, 11.0, 10.0, heading)) == pytest.approx(0, abs=1e-6)
    assert azimuth_shift(INFO, 56.0, 11.0, float("nan"), 0.0) == (0.0, 0.0)


def test_ais_reports_are_kept_by_time_place_and_kind(tmp_path):
    morning, evening = tmp_path / "morning", tmp_path / "evening"
    for folder, start in [(morning, START), (evening, "2026-12-13T17:00:00Z")]:
        folder.mkdir()
        info = INFO | {"start": start, "end": start.replace(":00Z", ":20Z")}
        (folder / "scene.json").write_text(json.dumps(info))
    header = "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,"
    header += "COG,Heading,IMO,Callsign,Name,Ship type,Cargo type,Width,Length,"
    header += "Type of position fixing device,Draught,Destination,ETA,Data source type,A,B,C,D\n"
    lines = [
        "13/12/2026 05:30:00,Class A,1,56.0,11.0,,,10.1,90.0,88,,,ONE,Cargo,,,120,,,,,,100,20,5,7",
        "13/12/2026 05:30:00,Base Station,2,56.0,11.0" + "," * 21,  # not a ship
        "13/12/2026 03:30:00,Class A,3,56.0,11.0,,,1,1" + "," * 17,  # too early
        # Between 15 minutes and 2 hours away, a ship's nearest report on each side is kept.
        "13/12/2026 05:00:00,Class A,7,56.01,11.0,,,0,1" + "," * 17,
        "13/12/2026 05:10:00,Class A,7,56.02,11.0,,,0,1" + "," * 17,
        "13/12/2026 05:40:00,Class B,4,58.0,11.0,,,1,1" + "," * 17,  # elsewhere
        "13/12/2026 05:47:10,Class B,5,56.0,11.0,,,1,1,,,,FIVE" + "," * 13,  # 14:50 after
        "13/12/2026 07:10:00,Class A,7,56.03,11.0,,,0,1" + "," * 17,
        "13/12/2026 07:20:00,Class A,7,56.04,11.0,,,0,1" + "," * 17,
        "13/12/2026 17:01:00,Class A,6,56.0,11.0,,,1,1" + "," * 17,  # the evening pass
    ]
    archive = tmp_path / "aisdk-2026-12-13.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("aisdk-2026-12-13.csv", header + "\n".join(lines) + "\n")
    extract_ais(archive, [morning, evening])
    rows = list(csv.DictReader((morning / "ais.csv").open()))
    assert [r["mmsi"] for r in rows] == ["1", "5", "7", "7"]
    assert sorted(r["lat"] for r in rows[2:]) == ["56.02", "56.03"]
    assert (rows[0]["sog"], rows[0]["length"], rows[0]["name"]) == ("10.1", "120.0", "ONE")
    assert (rows[0]["heading"], rows[0]["to_bow"], rows[0]["to_starboard"]) == (
        "88.0",
        "100.0",
        "7.0",
    )
    assert [r["mmsi"] for r in csv.DictReader((evening / "ais.csv").open())] == ["6"]


def test_us_reports_are_read_like_danish_ones(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    folder = tmp_path / "scene"
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps(INFO))
    at = lambda hour, minute, second=0: datetime(2026, 12, 13, hour, minute, second)  # noqa: E731
    rows = [
        # time, class, lat, lon, sog, heading, name, type, length
        (at(1, 0), "A", 56.0, 11.0, 1.0, 90, "NIGHT", 70, 100.0),
        (at(3, 10), "A", 56.0, 11.0, 1.0, 90, "EARLY", 70, 100.0),
        (at(5, 30), "A", 56.0, 11.01, 10.5, 88, "ONE", 70, 120.0),
        (at(5, 30), "B", 58.0, 11.0, 1.0, 90, "ELSEWHERE", 70, 100.0),
        (at(5, 30), None, 56.0, 11.0, 1.0, 90, "STATION", 70, 100.0),
        (at(5, 47, 10), "B", 56.0, 11.0, None, None, None, None, None),
    ]
    when, kind, lat, lon, sog, heading, name, code, length = map(list, zip(*rows, strict=True))
    table = pa.table(
        {
            "mmsi": pa.array(range(1, 7), pa.int32()),
            "base_date_time": pa.array(when, pa.timestamp("ms")),
            "sog": pa.array(sog, pa.float32()),
            "cog": pa.array(sog, pa.float32()),
            "heading": pa.array(heading, pa.int32()),
            "vessel_name": name,
            "vessel_type": pa.array(code, pa.int32()),
            "length": pa.array(length, pa.float32()),
            "transceiver": kind,
            "geometry": [struct.pack("<bIdd", 1, 1, x, y) for x, y in zip(lon, lat, strict=True)],
        }
    )
    archive = tmp_path / "ais-2026-12-13.parquet"
    pq.write_table(table, archive, row_group_size=2)  # the first group is from other hours
    extract_ais(archive, [folder])
    first, last = csv.DictReader((folder / "ais.csv").open())
    assert (first["mmsi"], first["lat"], first["lon"]) == ("3", "56.0", "11.01")
    assert (first["time"], first["sog"]) == ("2026-12-13T05:30:00+00:00", "10.5")
    assert (first["name"], first["type"], first["length"]) == ("ONE", "Cargo", "120.0")
    assert (last["mmsi"], last["sog"], last["type"], last["name"]) == ("6", "nan", "Undefined", "")
    # Without its antenna's place, a ship is where its reports put it.
    ships = {ship["mmsi"]: ship for ship in ships_at_pass(folder)}
    assert ships["3"]["length"] == 120.0


# The files of early 2021 spell the last heading wrongly.
@pytest.mark.parametrize("heading", ["TransceiverClass", "TranscieverClass"])
def test_older_us_reports_come_as_a_zipped_table(tmp_path, heading):
    folder = tmp_path / "scene"
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps(INFO))
    header = "MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName,IMO,CallSign,VesselType,"
    header += f"Status,Length,Width,Draft,Cargo,{heading}"
    rows = [
        "1,2026-12-13T01:00:00,56.0,11.0,1.0,90.0,90.0,NIGHT,,,70,0,100,,,,A",
        "3,2026-12-13T05:30:00,56.0,11.01,10.5,88.0,88.0,ONE,IMO1,CALL,70,0,120,20,,,A",
        "4,2026-12-13T05:30:00,58.0,11.0,1.0,90.0,90.0,ELSEWHERE,,,70,0,100,,,,B",
        "6,2026-12-13T05:47:10,56.0,11.0,,,511.0,,,,,,,,,,B",
    ]
    archive = tmp_path / "AIS_2026_12_13.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2026_12_13.csv", "\n".join([header, *rows]) + "\n")
    extract_ais(archive, [folder])
    first, last = csv.DictReader((folder / "ais.csv").open())
    assert (first["mmsi"], first["lat"], first["lon"]) == ("3", "56.0", "11.01")
    assert (first["time"], first["sog"]) == ("2026-12-13T05:30:00+00:00", "10.5")
    assert (first["name"], first["type"], first["length"]) == ("ONE", "Cargo", "120.0")
    assert (last["mmsi"], last["sog"], last["type"], last["name"]) == ("6", "nan", "Undefined", "")
    ships = {ship["mmsi"]: ship for ship in ships_at_pass(folder)}
    assert ships["3"]["length"] == 120.0
    # A length is looked up over the whole file, at any place and hour, for the ships asked.
    assert lengths_in(archive, {"1", "4", "6", "7"}) == {"1": 100.0, "4": 100.0}
    assert lengths_in(archive, set()) == {}


def test_reports_of_port_areas_are_read_like_danish_ones(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    folder = tmp_path / "scene"
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps(INFO))
    at = lambda hour, minute: datetime(2026, 12, 13, hour, minute, tzinfo=UTC)  # noqa: E731
    rows = [
        # ship, time, lat, lon, sog, cog, heading
        (1, at(5, 30), 56.0, 11.01, 10.5, 90.0, 88),
        (1, at(8, 0), 56.0, 11.0, 1.0, 90.0, 90),
        (2, at(5, 29), 58.0, 11.0, 1.0, 90.0, 90),  # elsewhere
        (3, at(5, 33), 56.0, 11.0, None, None, None),
        (0, at(5, 33), 56.0, 11.0, 1.0, 90.0, 90),  # no ship's number
    ]
    names = ["mmsi", "ts", "lat", "lon", "sog", "cog", "heading"]
    table = pa.table(dict(zip(names, map(list, zip(*rows, strict=True)), strict=True)))
    archive = tmp_path / "aisstream_positions_2026-12.parquet"
    pq.write_table(table, archive, row_group_size=2)
    static = {
        "mmsi": [1, 1, 1, 3],
        "ship_type": [None, 70, None, None],
        "dim_a": [None, 90, None, 0],
        "dim_b": [None, 30, None, 0],
        "dim_c": [None, 5, None, 0],
        "dim_d": [None, 15, None, 0],
        "ship_name": ["ONE ", "ONE ", "ONE ", None],
    }
    pq.write_table(pa.table(static), tmp_path / "aisstream_static_2026-12.parquet")
    extract_ais(archive, [folder])
    first, last = csv.DictReader((folder / "ais.csv").open())
    assert (first["time"], first["mmsi"]) == ("2026-12-13T05:30:00+00:00", "1")
    assert (first["name"], first["type"], first["length"]) == ("ONE", "Cargo", "120.0")
    assert [first[f"to_{side}"] for side in ("bow", "stern", "port", "starboard")] == [
        "90.0",
        "30.0",
        "5.0",
        "15.0",
    ]
    assert (last["mmsi"], last["sog"], last["length"], last["to_bow"]) == ("3", "nan", "nan", "nan")


def test_piraeus_reports_are_read_like_danish_ones(tmp_path):
    folder = tmp_path / "scene"
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps(INFO))
    at = lambda minute, hour=5: datetime(2026, 12, 13, hour, minute, tzinfo=UTC).timestamp() * 1000  # noqa: E731
    lines = [
        "timestamp,vessel_id,lon,lat,heading,speed,course",
        f"{at(59, 7):.0f},late,11.0,56.0,90,1.0,90.0",  # the file isn't in order of time
        f"{at(30):.0f},one,11.01,56.0,88,10.5,90.0",
        f"{at(30):.0f},elsewhere,11.0,58.0,88,1.0,90.0",
        f"{at(33):.0f},two,11.0,56.0,,0.0,",
    ]
    archive = tmp_path / "unipi_ais_dynamic_2026.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("README.md", "")
        z.writestr("unipi_ais_dynamic_nov2026.csv", "not read")
        z.writestr("unipi_ais_dynamic_dec2026.csv", "\n".join(lines) + "\n")
    extract_ais(archive, [folder])
    first, last = csv.DictReader((folder / "ais.csv").open())
    assert (first["time"], first["mmsi"]) == ("2026-12-13T05:30:00+00:00", "one")
    assert (first["lat"], first["lon"], first["sog"]) == ("56.0", "11.01", "10.5")
    assert (first["cog"], first["heading"], first["length"]) == ("90.0", "88.0", "nan")
    assert (last["mmsi"], last["heading"], last["type"]) == ("two", "nan", "Undefined")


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
    assert ships[0]["properties"]["offset_m"] == pytest.approx(150, abs=15)
    assert result["properties"]["vv_checksum"] == "abc"
    assert json.loads((tmp_path / "comparison.geojson").read_text()) == result
    # Open sea starts 20 px from the last land column, 39: 400 x 341 px of 100 m2.
    assert result["properties"]["open_sea_km2"] == pytest.approx(13.6, abs=0.1)
    totals = summary([result, result])
    assert totals["scenes"] == 2 and totals["ships"] == 2 and totals["found"] == 2
    assert totals["by_length"]["30 to 100 m"] == [2, 2]
    assert totals["unmatched"] == 2
    assert totals["unmatched_per_1000_km2"] == pytest.approx(1000 * 2 / 27.2, rel=0.01)


def test_the_predicted_shift_moves_a_ship_to_where_the_radar_shows_it(tmp_path):
    """A ship sailing west, towards a descending pass's radar, at 10 knots, reported 300 m
    behind its echo along the track: found within 100 m only once its shift is predicted."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp

    size, crs = 400, "EPSG:32632"
    (x0,), (y0,) = warp("EPSG:4326", crs, [10.97], [56.02])
    transform = from_origin(x0, y0, 10, 10)
    vv = np.full((size, size), -20.0, np.float32)
    vv[200, 200] = 5.0
    profile = {"driver": "GTiff", "width": size, "height": size, "count": 1, "crs": crs}
    with rasterio.open(
        tmp_path / "VV_dB.tif", "w", dtype="float32", transform=transform, **profile
    ) as f:
        f.write(vv, 1)
    with rasterio.open(
        tmp_path / "water.tif", "w", dtype="uint8", transform=transform, **profile
    ) as f:
        f.write(np.ones((size, size), np.uint8), 1)
    (tmp_path / "scene.json").write_text(json.dumps(INFO))
    (echo_lon,), (echo_lat,) = warp(crs, "EPSG:4326", [x0 + 2005], [y0 - 2005])
    heading = satellite_heading(INFO, echo_lat)
    cog = (heading - 90) % 360
    north, east = azimuth_shift(INFO, echo_lat, echo_lon, 10.0, cog)
    lat = echo_lat - north / 111_320
    lon = echo_lon - east / (111_320 * np.cos(np.radians(echo_lat)))
    _ais(
        tmp_path,
        [
            ["2026-12-13T05:32:00+00:00", "7", lat, lon, 10, cog, 80, "Cargo", "SEVEN"],
            ["2026-12-13T05:32:20+00:00", "7", lat, lon, 10, cog, 80, "Cargo", "SEVEN"],
        ],
    )
    plain = compare(tmp_path, tolerance_m=100.0, shift=False)
    (ship,) = [f["properties"] for f in plain["features"] if f["properties"]["kind"] == "ais"]
    assert ship["found"] is False
    shifted = compare(tmp_path, tolerance_m=100.0)
    (ship,) = [f["properties"] for f in shifted["features"] if f["properties"]["kind"] == "ais"]
    assert ship["found"] is True and ship["offset_m"] < 20
    assert ship["shift_m"] == pytest.approx(np.hypot(north, east), abs=0.1)

"""Counting large ships over many days: each once, without fixed places, against a usual range."""

import json
import zipfile

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("rasterio")

import ship_counts
from ship_counts import (
    at_fixed_places,
    by_month,
    check_days,
    count_days,
    large,
    once,
    passes,
    usual_limit,
)


def _ship(x, y, length_m=200.0, score=0.6):
    return {"label": "ship", "x": x, "y": y, "length_m": length_m, "score": score}


def _item(day, orbit, tile, corners):
    return {
        "id": f"S2A_MSIL2A_{day.replace('-', '')}T184921_{orbit}_{tile}_20201001T000000",
        "properties": {"datetime": f"{day}T18:49:21Z"},
        "geometry": {"type": "Polygon", "coordinates": [corners]},
    }


def _box(west, south, east, north):
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


def test_a_ship_marked_twice_counts_once_and_the_better_mark_stays():
    points = np.array([[100.0, 100.0], [105.0, 108.0], [100.0, 130.0]])
    keep = once(points, np.array([0.5, 0.7, 0.4]))
    # The second lies 94 m from the first and wins; the third lies 226 m from it.
    assert keep.tolist() == [False, True, True]


def test_only_large_ships_above_the_threshold_count():
    report = {
        "detections": [
            _ship(10, 10),
            _ship(500, 10, length_m=99.0),
            _ship(900, 10, score=0.2),
            _ship(11, 12, score=0.9),
        ]
    }
    assert large(report, 0.3).tolist() == [[11.0, 12.0]]
    assert len(large(report, 0.1)) == 2
    assert len(large(report, 0.3, length_m=50.0)) == 2
    assert large({"detections": []}, 0.3).shape == (0, 2)


def test_a_place_marked_on_most_days_is_fixed_and_a_ship_at_anchor_for_a_while_is_not():
    platform, anchored = [300.0, 300.0], [800.0, 500.0]
    days = []
    for day in range(20):
        points = [[platform[0] + day % 3, platform[1]]] if day != 7 else []
        if day < 6:
            points.append(anchored)
        points.append([50.0 * day, 1000.0])  # a ship somewhere else each day
        days.append(np.array(points))
    fixed = at_fixed_places(days)
    assert fixed[0].tolist() == [True, False, False]  # the platform, 19 of 20 days
    assert fixed[7].tolist() == [False]
    assert sum(int(f.sum()) for f in fixed) == 19


def test_a_platform_is_fixed_though_its_length_is_under_the_limit_on_many_days(tmp_path):
    days, reports = [], tmp_path / "reports"
    reports.mkdir()
    for n in range(20):
        day = f"2020-01-{n + 1:02d}"
        # The platform's estimated length is 100 m and more on 12 of 20 days only.
        ships = [_ship(300, 300, length_m=120.0 if n % 5 < 3 else 80.0), _ship(900 + 30 * n, 50)]
        (reports / f"{day}.json").write_text(json.dumps({"detections": ships}))
        days.append({"day": day, "clear": 1.0, "counted": True})
    index = {"bbox": [0, 0, 1, 1], "threshold": 0.3, "floor": 0.05, "days": days}
    (tmp_path / "days.json").write_text(json.dumps(index))
    rows = count_days(tmp_path)
    assert [r["count"] for r in rows] == [1] * 20
    assert sum(r["fixed"] for r in rows) == 12


def test_a_few_days_cannot_show_a_fixed_place():
    days = [np.array([[300.0, 300.0]])] * (ship_counts.FIXED_DAYS - 1)
    assert not any(f.any() for f in at_fixed_places(days))
    assert all(f.all() for f in at_fixed_places([*days, days[0]]))
    assert at_fixed_places([np.zeros((0, 2))] * 12)[0].shape == (0,)


def test_the_usual_limit_lies_well_above_the_usual_days():
    middle, limit = usual_limit([10, 12, 14, 16, 18])
    assert middle == 14
    assert limit == pytest.approx(14 + 3 * 1.4826 * 2)
    # Days that are all alike still leave room: at least five above.
    assert usual_limit([7, 7, 7, 7]) == (7.0, 12.0)


def test_a_month_is_unusual_only_with_two_days_above_the_limit():
    rows = [
        {"day": "2021-01-03", "count": 30},
        {"day": "2021-01-13", "count": 40},
        {"day": "2021-02-02", "count": 50},
        {"day": "2021-03-04", "count": 10},
        {"day": "2021-03-09", "count": 30},
    ]
    months = by_month(rows, 22.9)
    assert [m["unusual"] for m in months] == [True, False, False]
    assert [m["median"] for m in months] == [35.0, 50.0, 20.0]
    assert not any(m["unusual"] for m in by_month(rows, None))
    assert all("low" not in m for m in months)
    # Under the low limit too, a month takes two days: February has one.
    assert [m["low"] for m in by_month(rows, 60.0, low=25.0)] == [False, False, True]
    assert [m["low"] for m in by_month(rows[:3], 60.0, low=55.0)] == [True, False]


def test_each_days_pass_is_kept_if_it_shows_the_window(monkeypatch):
    bbox = [-118.3, 33.5, -117.95, 33.77]
    whole, half = _box(-119, 33, -117, 34.5), _box(-119, 33, -118.1, 34.5)
    pages = [
        {
            "features": [
                _item("2020-01-05", "R027", "T11SLT", whole),
                _item("2020-01-08", "R070", "T11SLT", half),
            ],
            "links": [{"rel": "next", "body": {"token": "next:1"}, "merge": True}],
        },
        {"features": [_item("2020-01-10", "R027", "T11SMT", whole)], "links": []},
    ]
    asked = []

    def get(url, body=None):
        asked.append(body)
        return pages[len(asked) - 1]

    monkeypatch.setattr(ship_counts, "_get_json", get)
    found = passes("2020-01-01", "2020-01-31", bbox)
    assert list(found) == ["2020-01-05", "2020-01-10"]  # the half-covered day is left out
    assert asked[0]["datetime"] == "2020-01-01T00:00:00Z/2020-01-31T23:59:59Z"
    assert asked[1]["token"] == "next:1" and asked[1]["bbox"] == bbox
    tiles, share = found["2020-01-10"]
    assert list(tiles) == ["T11SMT"] and share == 1.0


def test_days_are_counted_from_their_reports(tmp_path, capsys):
    days, reports = [], tmp_path / "reports"
    reports.mkdir()
    for n in range(12):
        day = f"2020-{1 + n // 3:02d}-{1 + 5 * (n % 3):02d}"
        ships = [_ship(300, 300), _ship(302, 301, score=0.4)]  # a platform, marked twice
        ships += [_ship(1000 + 40 * k, 100 * n) for k in range(n)]
        ships += [_ship(2000, 2000, score=0.1), _ship(2500, 2000, length_m=30.0)]
        (reports / f"{day}.json").write_text(json.dumps({"detections": ships}))
        days.append({"day": day, "clear": 0.95, "counted": True})
    days.append({"day": "2020-05-01", "clear": 0.4, "counted": False})
    index = {"bbox": [0, 0, 1, 1], "threshold": 0.3, "floor": 0.05, "days": days}
    (tmp_path / "days.json").write_text(json.dumps(index))

    rows = count_days(tmp_path)
    assert [r["count"] for r in rows] == list(range(12))
    assert {r["fixed"] for r in rows} == {1}
    assert rows[3]["detections"] == 2 + 3 + 1 and rows[3]["large"] == 4

    ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28", "--days"])
    out = capsys.readouterr().out
    assert "13 passes, 12 counted, 1 left out" in out
    assert "usual, on 6 days from 2020-01-01 to 2020-02-28: median 2.5" in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    # Usual: 0 to 5, median 2.5, spread 1.5, limit 2.5 + 6.7 = 9.2. April's median is 10.
    assert [m["unusual"] for m in saved["months"]] == [False, False, False, True]
    assert saved["left_out"] == [days[-1]]
    assert "2020-04  " in out and out.count("unusual") == 2  # the heading's line and April
    assert "low" not in out and "low_limit" not in saved

    # With --low, a month as far under the usual median as April is over it is marked too.
    ship_counts.main(["report", str(tmp_path), "--usual", "2020-03-01", "2020-04-30", "--low"])
    out = capsys.readouterr().out
    # Usual: 6 to 11, median 8.5, spread 1.5, limits 8.5 - 6.7 = 1.8 and 15.2. January: 1.
    assert "median above 15.2 or under 1.8" in out
    assert [line for line in out.splitlines() if "low" in line[10:]] == [
        "2020-01     3     1.0  unusually low"
    ]
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert [m["low"] for m in saved["months"]] == [True, False, False, False]
    assert saved["low_limit"] == pytest.approx(8.5 - 3 * 1.4826 * 1.5)


def test_no_usual_day_is_an_error(tmp_path):
    index = {"bbox": [0, 0, 1, 1], "threshold": 0.3, "floor": 0.05, "days": []}
    (tmp_path / "days.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="no counted day"):
        ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28"])


def _series(folder, days=3):
    """A small `fetch` folder with its counts, whose reports name this computer's paths."""
    (folder / "reports").mkdir(parents=True)
    rows = []
    for n in range(days):
        day = f"2020-01-{1 + 5 * n:02d}"
        scene = {"path": f"/home/someone/data/scenes/{day}", "files": [{"name": "image.tif"}]}
        model = {"path": "/home/someone/groundtruth/models/sentinel2/ships.onnx", "sha256": "ab"}
        found = {"provenance": {"scene": scene, "model": model}}
        found["detections"] = [_ship(100 * k, 100) for k in range(n + 1)]
        found["detections"].append(_ship(900, 900, score=0.1))  # under the threshold
        (folder / "reports" / f"{day}.json").write_text(json.dumps(found))
        rows.append({"day": day, "clear": 0.95, "counted": True})
    rows.append({"day": "2020-02-01", "clear": 0.2, "counted": False})
    index = {"bbox": [-118.3, 33.5, -117.95, 33.77], "threshold": 0.3, "floor": 0.05}
    (folder / "days.json").write_text(json.dumps(index | {"days": rows}))
    ship_counts.main(["report", str(folder)])


def test_a_dataset_holds_the_reports_without_this_computers_paths(tmp_path, capsys):
    _series(tmp_path / "bay")
    _series(tmp_path / "roads", days=2)
    out = tmp_path / "out"
    ship_counts.main(["dataset", str(tmp_path / "bay"), str(tmp_path / "roads"), "--out", str(out)])
    assert "5 reports, 9 detections" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "bay" / "reports").iterdir()) == [
        "2020-01-01.json",
        "2020-01-06.json",
        "2020-01-11.json",
    ]
    everything = "".join(p.read_text() for p in out.rglob("*.json"))
    assert "someone" not in everything
    report = json.loads((out / "bay" / "reports" / "2020-01-06.json").read_text())
    assert report["provenance"]["scene"]["path"] == "scenes/2020-01-06"
    assert report["provenance"]["scene"]["files"] == [{"name": "image.tif"}]
    assert report["provenance"]["model"] == {"path": "models/sentinel2/ships.onnx", "sha256": "ab"}
    original = json.loads((tmp_path / "bay" / "reports" / "2020-01-06.json").read_text())
    assert report["detections"] == original["detections"]
    assert json.loads((out / "bay" / "days.json").read_text())["days"][-1]["counted"] is False
    assert (out / "roads" / "counts.json").exists()
    card = (out / "README.md").read_text()
    assert "5 reports with\n9 detections at its threshold" in card
    assert "| `bay` | -118.3, 33.5, -117.95, 33.77 | 2020-01-01 to 2020-02-01 | 4 | 3 | 6 |" in card
    assert "| `roads` |" in card and "Copernicus Sentinel data (2020)" in card
    assert "{" not in card.split("---", 2)[2]

    # A second run replaces the first; a folder it did not make is left alone.
    (out / "bay" / "reports" / "old.json").write_text("{}")
    ship_counts.main(["dataset", str(tmp_path / "bay"), "--out", str(out)])
    assert not (out / "roads").exists() and not (out / "bay" / "reports" / "old.json").exists()
    other = tmp_path / "other"
    other.mkdir()
    (other / "mine.txt").write_text("keep")
    with pytest.raises(SystemExit, match="not made by this script"):
        ship_counts.main(["dataset", str(tmp_path / "bay"), "--out", str(other)])
    assert (other / "mine.txt").read_text() == "keep"


def test_a_dataset_needs_the_counts(tmp_path):
    _series(tmp_path / "bay")
    (tmp_path / "bay" / "counts.json").unlink()
    with pytest.raises(SystemExit, match="run `report` on it first"):
        ship_counts.main(["dataset", str(tmp_path / "bay"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_check_days_are_spread_over_the_counts():
    rows = [{"day": f"2020-01-{n + 1:02d}", "count": (7 * n) % 22} for n in range(22)]
    days = check_days(rows)
    counts = [next(r["count"] for r in rows if r["day"] == day) for day in days]
    assert counts == [0, 3, 6, 9, 12, 15, 18, 21]
    # Among equals the earlier day; with few days, all of them.
    same = [{"day": "2020-02-02", "count": 4}, {"day": "2020-02-01", "count": 4}]
    assert check_days(same) == ["2020-02-01", "2020-02-02"]


def test_a_counted_day_is_compared_with_the_ships_that_reported(tmp_path, monkeypatch, capsys):
    from rasterio.transform import xy
    from rasterio.warp import transform as to_degrees

    from sentinel2_ais import window_grid

    bbox = [-94.80, 29.05, -94.74, 29.10]
    _, crs, transform, shape = window_grid(bbox)

    def place(x, y):
        east, north = xy(transform, y, x, offset="ul")
        lon, lat = to_degrees(crs, "EPSG:4326", [east], [north])
        return lat[0], lon[0]

    # The day's detections: two on ship 1, on ships 3 and 5, one where no ship reports, and
    # one at the cloud's edge, on the bow of ship 4.
    found = [_ship(100, 100), _ship(300, 100, length_m=120.0), _ship(100, 300), _ship(400, 400)]
    found += [_ship(300, 255), _ship(121, 100)]
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "2020-01-05.json").write_text(json.dumps({"detections": found}))
    seen = ["2020-01-05T17:05:30+00:00", "2020-01-05T17:05:31+00:00"]
    day = {"day": "2020-01-05", "clear": 0.95, "counted": True, "seen": seen}
    index = {"bbox": bbox, "threshold": 0.3, "floor": 0.05, "days": [day]}
    (tmp_path / "days.json").write_text(json.dumps(index))
    np.save(tmp_path / "water.npy", np.ones(shape, np.uint8))
    clear = np.ones(shape, np.uint8)
    clear[150:250, 250:350] = 0  # a cloud, where ships 4 and 5 are
    monkeypatch.setattr(ship_counts, "clear_of", lambda day, bbox, grid: clear)

    ships = [
        (1, place(110, 100), 250),  # large, with a detection at either end
        (2, place(200, 400), 180),  # large, without
        (3, place(302, 101), 40),  # a boat whose detection is estimated at 120 m
        (4, place(300, 240), 200),  # large, under the cloud: the detector doesn't look there
        (5, place(110, 300), ""),  # of unknown length, with a detection
    ]
    header = "MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName,IMO,CallSign,VesselType,"
    header += "Status,Length,Width,Draft,Cargo,TransceiverClass"
    lines = [
        f"{mmsi},2020-01-05T17:{minute}:00,{lat:.6f},{lon:.6f},0.0,0.0,511.0,S{mmsi},,,70,1,{m},,,,A"
        for mmsi, (lat, lon), m in ships
        for minute in ("04", "07")
    ]
    archive = tmp_path / "AIS_2020_01_05.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", "\n".join([header, *lines]) + "\n")

    ship_counts.main(["check", str(tmp_path)])
    assert capsys.readouterr().out == "2020-01-05  count 6\n"
    ship_counts.main(["check", str(tmp_path), str(archive)])
    assert json.loads((tmp_path / "check.json").read_text()) == [
        {
            "day": "2020-01-05",
            "count": 6,
            "reported": 2,
            "reported_counted": 1,
            "on_large_ship": 3,
            "on_any_ship": 5,
            "ships": 4,
            "of_unknown_length": 1,
        }
    ]
    assert "2020-01-05      6         2" in capsys.readouterr().out
    # A file with a gap at the pass says nothing about the day.
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", "\n".join([header, *lines]).replace("T17:", "T09:") + "\n")
    ship_counts.main(["check", str(tmp_path), str(archive)])
    assert "2020-01-05: no ship reported in the window around the pass" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text()) == []
    with pytest.raises(SystemExit, match="2020-01-06 is not a counted day"):
        ship_counts.main(["check", str(tmp_path), str(tmp_path / "AIS_2020_01_06.zip")])

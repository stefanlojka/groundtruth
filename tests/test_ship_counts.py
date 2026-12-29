"""Counting large ships over many days: each once, without fixed places, against a usual range."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("rasterio")

import ship_counts
from ship_counts import (
    at_fixed_places,
    by_month,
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


def test_no_usual_day_is_an_error(tmp_path):
    index = {"bbox": [0, 0, 1, 1], "threshold": 0.3, "floor": 0.05, "days": []}
    (tmp_path / "days.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="no counted day"):
        ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28"])

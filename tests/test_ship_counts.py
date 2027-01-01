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
    is_long,
    large,
    limit_span,
    mark_turning,
    once,
    passes,
    radar_passes,
    scattered_clouds,
    shapes_in,
    to_db,
    usual_limit,
    without_some,
)


def _ship(x, y, length_m=200.0, score=0.6):
    return {"label": "ship", "x": x, "y": y, "length_m": length_m, "score": score}


def _index(days, bbox=(0, 0, 1, 1)):
    """What `fetch` keeps of a window of 20 km by 20 km with 100 km² of open sea: 10
    scattered clouds pass."""
    index = {"bbox": list(bbox), "threshold": 0.3, "floor": 0.05, "sea_km2": 100.0}
    index["size"] = [2000, 2000]
    return index | {"days": days}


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
        days.append({"day": day, "clear": 1.0, "counted": True, "scattered": 0, "glint": 40.0})
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))
    rows = count_days(tmp_path)
    assert [r["count"] for r in rows] == [1] * 20
    assert sum(r["fixed"] for r in rows) == 12


def test_a_few_days_cannot_show_a_fixed_place():
    days = [np.array([[300.0, 300.0]])] * (ship_counts.FIXED_DAYS - 1)
    assert not any(f.any() for f in at_fixed_places(days))
    assert all(f.all() for f in at_fixed_places([*days, days[0]]))
    assert at_fixed_places([np.zeros((0, 2))] * 12)[0].shape == (0,)


def test_the_usual_limit_lies_well_above_the_usual_days():
    middle, limit = usual_limit([20, 40, 60, 80, 100])
    assert middle == 60
    assert limit == pytest.approx(60 + 3 * 1.4826 * 20)
    # Days that are all alike still leave room: at least five above.
    assert usual_limit([1, 1, 1, 1]) == (1.0, 6.0)
    assert usual_limit([0, 0, 0]) == (0.0, 5.0)


def test_a_few_days_close_together_do_not_make_the_usual_range_narrow():
    # Eleven days around 16 with a median distance of 1: by that alone the limit would be
    # 16 + 4.4 and at least 21. A count of 16 ships spreads by 4 on its own, so it is 28.
    close = [12, 13, 14, 15, 15, 16, 16, 17, 17, 21, 25]
    assert usual_limit(close) == (16.0, pytest.approx(28.0))
    # Leaving two of them out moves it little.
    assert usual_limit(close[:-2])[1] == pytest.approx(15 + 3 * 15**0.5)
    # Days that spread more than that keep their own spread.
    wide = [46, 50, 52, 55, 58, 62, 68, 74, 89]
    assert usual_limit(wide)[1] == pytest.approx(58 + 3 * 1.4826 * 8)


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
        row = {"day": day, "clear": 0.95, "counted": True, "scattered": n % 11}
        days.append(row | {"glint": 25.0 + n})  # at the limit a pass still counts
    days.append({"day": "2020-05-01", "clear": 0.4, "counted": False})
    # A searched day full of small clouds, with five of them marked as large ships.
    cloudy = {"day": "2020-05-06", "clear": 0.93, "counted": True, "scattered": 11, "glint": 30.0}
    marked = [_ship(300, 300), *[_ship(1500 + 40 * k, 1500) for k in range(5)]]
    (reports / "2020-05-06.json").write_text(json.dumps({"detections": marked}))
    days.append(cloudy)
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))

    rows = count_days(tmp_path)
    assert [r["count"] for r in rows] == list(range(12))
    assert {r["fixed"] for r in rows} == {1}
    assert rows[3]["detections"] == 2 + 3 + 1 and rows[3]["large"] == 4

    ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28", "--days"])
    out = capsys.readouterr().out
    assert (
        "14 passes, 12 counted, 1 left out (under 90% of the open sea clear), 0 left out (in" in out
    )
    assert "glint angle under 25°), 1 left out (more than one scattered cloud to 10 km²" in out
    assert "2020-05" not in out  # no month, no day: ten scattered clouds pass, eleven don't
    assert "usual, on 6 days from 2020-01-01 to 2020-02-28: median 2.5" in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    # Usual: 0 to 5, median 2.5, spread 1.5, limit 2.5 + 6.7 = 9.2. April's median is 10.
    assert [m["unusual"] for m in saved["months"]] == [False, False, False, True]
    assert saved["left_out"] == [days[-2]] and saved["scattered_clouds"] == [cloudy]
    assert saved["glint_deg"] == 25 and saved["in_glint"] == []
    assert [r["day"] for r in saved["days"]] == [d["day"] for d in days[:12]]
    assert "2020-01-06    95%       1           4      2      1      1\n" in out

    # The limit can be set: with one cloud to 9 km², eleven pass; with 20 km², five don't.
    ship_counts.main(["report", str(tmp_path), "--cloud-km2", "9", "--days"])
    out = capsys.readouterr().out
    assert "13 counted" in out and "0 left out (more than one scattered cloud to 9 km²" in out
    assert "2020-05-06    93%      11           6      6      1      5\n" in out
    ship_counts.main(["report", str(tmp_path), "--cloud-km2", "20"])
    assert "7 counted" in capsys.readouterr().out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["cloud_km2"] == 20 and len(saved["scattered_clouds"]) == 6
    ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28", "--days"])
    out = capsys.readouterr().out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert "2020-04  " in out and out.count("unusual") == 2  # the heading's line and April
    assert "low" not in out and "low_limit" not in saved

    # With --low, the limit is mirrored under the usual median. Usual: 6 to 11, median 8.5;
    # three times its square root is 8.7, more than the days' own spread gives (6.7). No
    # month's median is under -0.2.
    ship_counts.main(["report", str(tmp_path), "--usual", "2020-03-01", "2020-04-30", "--low"])
    out = capsys.readouterr().out
    assert "median above 17.2 or under -0.2" in out and "unusually low" not in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert [m["low"] for m in saved["months"]] == [False, False, False, False]
    assert saved["low_limit"] == pytest.approx(8.5 - 3 * 8.5**0.5)


def test_the_limit_is_set_again_with_every_two_usual_days_left_out():
    close = [12, 13, 14, 15, 15, 16, 16, 17, 17, 21, 25]
    others = without_some(close)
    assert len(others) == 55 and usual_limit(close[2:]) in others
    assert limit_span(others) == [pytest.approx(15 + 3 * 15**0.5), pytest.approx(28.0)]
    assert limit_span(others, low=True) == [pytest.approx(3.38, abs=0.01), pytest.approx(4.0)]
    # Four days are too few to leave two out, and then no month turns.
    assert without_some([3, 4, 5, 6]) == [] and limit_span([]) is None

    months = [
        {"month": "2022-01", "days": 2, "median": 29.5},  # over the limit whichever are left out
        {"month": "2022-02", "days": 2, "median": 27.0},  # over it with some left out
        {"month": "2022-03", "days": 1, "median": 27.0},  # one day says nothing either way
        {"month": "2022-04", "days": 3, "median": 26.0},
        {"month": "2022-05", "days": 3, "median": 3.6},
    ]
    mark_turning(months, others)
    assert [m["turns"] for m in months] == [False, True, False, False, False]
    mark_turning(months, others, low=True)
    assert [m["turns"] for m in months] == [False, True, False, False, True]
    mark_turning(months, [])
    assert not any(m["turns"] for m in months)


def test_a_month_far_under_the_usual_days_is_marked_low(tmp_path, capsys):
    days, reports = [], tmp_path / "reports"
    reports.mkdir()
    for n, count in enumerate([2, 2, 3, 40, 42, 44, 41, 43, 45]):
        day = f"2020-{1 + n // 3:02d}-{1 + 5 * (n % 3):02d}"
        ships = [_ship(100 + 60 * (k % 30), 100 + 60 * (k // 30) + n) for k in range(count)]
        (reports / f"{day}.json").write_text(json.dumps({"detections": ships}))
        days.append({"day": day, "clear": 0.95, "counted": True, "scattered": 0, "glint": 40.0})
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))

    ship_counts.main(["report", str(tmp_path), "--usual", "2020-02-01", "2020-03-31", "--low"])
    out = capsys.readouterr().out
    # Usual: 40 to 45, median 42.5; its square root, 6.5, is more than the days' own spread:
    # limits 42.5 - 19.6 = 22.9 and 62.1. January's median is 2.
    assert "median above 62.1 or under 22.9" in out
    assert (
        "with any 2 of those days left out it lies from 60.8 to 63.3, and the one under from "
        "22.2 to 23.7; a month that depends on which is marked (turns)\n"
    ) in out
    assert "(turns)" not in out.split("month    days  median")[1]
    assert [line for line in out.splitlines() if "low" in line[10:]] == [
        "2020-01     3     2.0  unusually low"
    ]
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert [m["low"] for m in saved["months"]] == [True, False, False]
    assert not any(m["turns"] for m in saved["months"])
    assert saved["limit_span"] == [pytest.approx(60.83, abs=0.01), pytest.approx(63.29, abs=0.01)]
    assert saved["low_limit"] == pytest.approx(42.5 - 3 * 42.5**0.5)


def test_a_pass_in_sun_glint_is_left_out_of_both_counts(tmp_path, capsys):
    days = []
    (tmp_path / "reports").mkdir()
    (tmp_path / "shapes").mkdir()

    def keep(day, found, shapes, **row):
        (tmp_path / "reports" / f"{day}.json").write_text(json.dumps({"detections": found}))
        (tmp_path / "shapes" / f"{day}.json").write_text(json.dumps(_shapes(found, shapes)))
        days.append({"day": day, "clear": 0.95, "counted": True, "scattered": 0} | row)

    for n in range(6):  # two large ships and a long one a day, at glint angles of 26 to 31
        y = 100 + 200 * n
        found = [_ship(500, y), _ship(900, y), _ship(1300, y, 60.0)]
        keep(
            f"2020-01-{1 + 5 * n:02d}",
            found,
            [_shape(150.0), _shape(180.0), _shape(330.0)],
            glint=26.0 + n,
        )
    # Just under the limit: three large ships and two long ones that no count takes.
    found = [_ship(500, 1500), _ship(900, 1500), _ship(1300, 1500)]
    found += [_ship(1500, 1500, 60.0), _ship(1700, 1500, 60.0)]
    shapes = [_shape(150.0), _shape(180.0), _shape(200.0), _shape(330.0), _shape(300.0)]
    keep("2020-02-01", found, shapes, glint=24.99)
    # Deep in glint, where the cloud map takes the bright sea for clouds.
    keep("2020-02-06", [_ship(500, 1700)], [_shape(150.0)], glint=12.0, scattered=50)
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))

    rows = count_days(tmp_path)
    assert [r["day"] for r in rows] == [d["day"] for d in days[:6]]
    assert {(r["count"], r["long"]) for r in rows} == {(2, 1)}
    every = count_days(tmp_path, glint_deg=0)  # without the rule the day counts, as it did
    assert [(r["day"], r["count"], r["long"]) for r in every][6:] == [("2020-02-01", 3, 2)]

    ship_counts.main(["report", str(tmp_path), "--days"])
    out = capsys.readouterr().out
    assert (
        "8 passes, 6 counted, 0 left out (under 90% of the open sea clear), 2 left out (in sun "
        "glint, with a glint angle under 25°), 0 left out (more than one scattered cloud"
    ) in out
    assert "2020-02" not in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["glint_deg"] == 25 and saved["in_glint"] == days[6:]
    assert saved["scattered_clouds"] == []  # the "clouds" of a day in glint are the glint
    assert [r["glint"] for r in saved["days"]] == [26, 27, 28, 29, 30, 31]

    # The limit can be set, and with 0 only the clouds leave a day out.
    ship_counts.main(["report", str(tmp_path), "--glint-deg", "30"])
    assert "8 passes, 2 counted" in capsys.readouterr().out
    ship_counts.main(["report", str(tmp_path), "--glint-deg", "0", "--days"])
    out = capsys.readouterr().out
    assert "8 passes, 7 counted" in out and "glint" not in out
    assert ", 1 left out (more than one scattered cloud" in out
    assert "2020-02-01    95%       0           5      3      0      3     2\n" in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["glint_deg"] == 0 and saved["in_glint"] == []
    assert saved["scattered_clouds"] == days[7:]


def test_no_usual_day_is_an_error(tmp_path):
    (tmp_path / "days.json").write_text(json.dumps(_index([])))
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
        # The last day is searched and not counted: too many scattered clouds.
        row = {"day": day, "clear": 0.95, "counted": True, "scattered": 20 * (n == 3)}
        rows.append(row | {"glint": 40.0})
    rows.append({"day": "2020-02-01", "clear": 0.2, "counted": False})
    index = _index(rows, bbox=[-118.3, 33.5, -117.95, 33.77])
    (folder / "days.json").write_text(json.dumps(index))
    ship_counts.main(["report", str(folder)])


def test_a_dataset_holds_the_reports_without_this_computers_paths(tmp_path, capsys):
    _series(tmp_path / "bay", days=4)
    _series(tmp_path / "roads", days=2)
    (tmp_path / "bay" / "check.json").write_text('[{"day": "2020-01-06", "count": 2}]')
    (tmp_path / "bay" / "shapes").mkdir()
    (tmp_path / "bay" / "shapes" / "2020-01-06.json").write_text('{"shapes": [1]}')
    (tmp_path / "bay" / "shapes" / "2020-02-01.json").write_text("{}")  # not a searched day
    out = tmp_path / "out"
    ship_counts.main(["dataset", str(tmp_path / "bay"), str(tmp_path / "roads"), "--out", str(out)])
    assert "6 reports, 13 detections" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "bay" / "reports").iterdir()) == [
        "2020-01-01.json",
        "2020-01-06.json",
        "2020-01-11.json",
        "2020-01-16.json",
    ]
    assert json.loads((out / "bay" / "check.json").read_text())[0]["count"] == 2
    assert not (out / "roads" / "check.json").exists() and not (out / "roads" / "shapes").exists()
    assert [p.name for p in (out / "bay" / "shapes").iterdir()] == ["2020-01-06.json"]
    assert json.loads((out / "bay" / "shapes" / "2020-01-06.json").read_text()) == {"shapes": [1]}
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
    assert "6 reports with\n13 detections at its threshold" in card
    # Five passes, four searched, three counted: one has too many scattered clouds.
    assert (
        "| `bay` | -118.3, 33.5, -117.95, 33.77 | 2020-01-01 to 2020-02-01 | 5 | 4 | 3 | 10 |"
        in card
    )
    assert "at most one to 10 km² of open sea" in card and "up to 0.04 km²" in card
    assert "its middle 210 m and more inside the window" in card
    assert "what stands 10 of them above the sea" in card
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


HEADER = (
    "MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName,IMO,CallSign,VesselType,"
    "Status,Length,Width,Draft,Cargo,TransceiverClass"
)


def _checked_window(tmp_path, monkeypatch, lengths=(250, 180, 40, 200, "")):
    """A `fetch` folder with a day of detections and the file of the ships that reported
    that day, of ``lengths``; returns the two days' rows, the window, the file and its lines."""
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
    found += [_ship(300, 255), _ship(121, 100, length_m=230.0)]
    found += [_ship(105, 100, length_m=400.0, score=0.1)]  # under the threshold
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "2020-01-05.json").write_text(json.dumps({"detections": found}))
    seen = ["2020-01-05T17:05:30+00:00", "2020-01-05T17:05:31+00:00"]
    day = {"day": "2020-01-05", "clear": 0.95, "counted": True, "seen": seen, "scattered": 3}
    day["glint"] = 40.0
    later = day | {"day": "2020-01-06", "seen": [t.replace("-05T", "-06T") for t in seen]}
    (tmp_path / "reports" / "2020-01-06.json").write_text(json.dumps({"detections": []}))
    (tmp_path / "days.json").write_text(json.dumps(_index([day, later], bbox)))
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
    ships = [(mmsi, at, length) for (mmsi, at, _), length in zip(ships, lengths, strict=True)]
    lines = [
        f"{mmsi},2020-01-05T17:{minute}:00,{lat:.6f},{lon:.6f},0.0,0.0,511.0,S{mmsi},,,70,1,{m},,,,A"
        for mmsi, (lat, lon), m in ships
        for minute in ("04", "07")
    ]
    archive = tmp_path / "AIS_2020_01_05.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", "\n".join([HEADER, *lines]) + "\n")
    return day, later, bbox, archive, lines


def _reporting(x, y, length=360.0, heading=90.0, at_centre=False):
    return {"x": x, "y": y, "length": length, "heading": heading, "at_centre": at_centre}


def test_a_detection_along_a_long_ship_is_the_ships_beyond_200_m():
    # 10 m pixels, x east and y south. A ship of 360 m heads east and reports from one end;
    # its detection lies 250 m along it, ahead or astern: the ship doesn't say which end.
    nan = float("nan")
    ship = _reporting(100.0, 100.0) | {"sea": True}
    for x, y in ((125.0, 100.0), (75.0, 100.0)):
        found = ship_counts.compare(np.array([[x, y]]), [ship])
        assert (found["reported"], found["reported_counted"], found["on_any_ship"]) == (1, 0, 0)
        assert (found["reported_counted_along"], found["on_any_ship_along"]) == (1, 1)

    def along(mark, **changed):
        found = ship_counts.compare(np.array([mark]), [ship | changed])
        return found["reported_counted_along"], found["on_any_ship_along"]

    assert along([100.0, 75.0]) == (0, 0)  # 250 m abeam: another vessel, or an echo
    assert along([125.0, 100.0], heading=70.0) == (1, 1)  # 20 degrees off the heading
    assert along([125.0, 100.0], heading=60.0) == (0, 0)  # 30 degrees off it
    assert along([128.0, 100.0]) == (0, 0)  # 280 m: beyond three quarters of the ship
    assert along([125.0, 100.0], length=300.0) == (0, 0)  # and so on a shorter one
    assert along([125.0, 100.0], heading=nan) == (0, 0)  # no heading reported
    assert along([125.0, 100.0], at_centre=True) == (0, 0)  # the place is the middle already
    assert along([125.0, 100.0], length=nan) == (0, 0)
    assert along([115.0, 110.0], heading=nan) == (1, 1)  # within 200 m nothing is asked


def test_a_counted_day_is_compared_with_the_ships_that_reported(tmp_path, monkeypatch, capsys):
    day, later, bbox, archive, lines = _checked_window(tmp_path, monkeypatch)
    header = HEADER
    ship_counts.main(["check", str(tmp_path)])
    assert capsys.readouterr().out == "2020-01-06  count 0\n2020-01-05  count 6\n"
    ship_counts.main(["check", str(tmp_path), str(archive)])
    first = {
        "day": "2020-01-05",
        "count": 6,
        "reported": 2,
        "reported_counted": 1,
        "reported_counted_along": 1,  # no ship here reports a heading
        "on_large_ship": 3,
        "on_any_ship": 5,
        "on_any_ship_along": 5,
        "ships": 4,
        "of_unknown_length": 1,
        "lengths_from_another_file": 0,
        "cloud_km2": 10.0,
        "glint_deg": 25.0,
        # Ship 1 with the longer of its two detections; ship 2 has none, ship 4 is under cloud.
        "lengths": [[250.0, 230.0]],
    }
    assert json.loads((tmp_path / "check.json").read_text()) == [first]
    out = capsys.readouterr().out
    assert "2020-01-05      6         2" in out
    assert out.endswith(
        "reported length  ships  estimated length, median\n250 to 300 m         1      230 m\n"
    )
    # Ship 5 gives its length the next morning, far away: that day's file is looked into too.
    other = tmp_path / "AIS_2020_01_06.zip"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr(
            "AIS_2020_01_06.csv", f"{header}\n5,2020-01-06T03:00:00,10,10,,,,S5,,,70,1,150,,,,A\n"
        )
    ship_counts.main(["check", str(tmp_path), str(archive), str(other)])
    assert "2020-01-06: no ship reported in the window around the pass" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text()) == [
        first
        | {"reported": 3, "reported_counted": 2, "on_large_ship": 4, "of_unknown_length": 0}
        | {"reported_counted_along": 2}
        | {"lengths_from_another_file": 1, "lengths": [[250.0, 230.0], [150.0, 200.0]]}
    ]
    # The length from the other file is kept, for a check from the kept reports later.
    assert json.loads((tmp_path / "ais" / "lengths.json").read_text()) == {"5": 150.0}
    assert ship_counts.kept_lengths(tmp_path) == {"1": 250.0, "2": 180.0, "3": 40.0, "4": 200.0} | {
        "5": 150.0
    }
    (tmp_path / "ais" / "lengths.json").write_text(json.dumps({"9": 99.0}))
    ship_counts.main(["check", str(tmp_path), str(archive), str(other)])
    kept = json.loads((tmp_path / "ais" / "lengths.json").read_text())
    assert kept == {"9": 99.0, "5": 150.0}  # added to those of checks before
    capsys.readouterr()
    # A file with a gap at the pass says nothing about the day.
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", "\n".join([header, *lines]).replace("T17:", "T09:") + "\n")
    ship_counts.main(["check", str(tmp_path), str(archive)])
    assert "2020-01-05: no ship reported in the window around the pass" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text()) == []
    # Nor does one with a gap of two hours there, though its ships lie still on either side.
    apart = "\n".join([header, *lines]).replace("T17:04", "T16:04").replace("T17:07", "T18:07")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", apart + "\n")
    index = json.loads((tmp_path / "days.json").read_text())
    assert len(ship_counts.reporting(tmp_path, day, archive, index)) == 5  # placed all the same
    capsys.readouterr()
    ship_counts.main(["check", str(tmp_path), str(archive)])
    assert "2020-01-05: no ship reported in the window around the pass" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text()) == []
    index = _index([day | {"scattered": 9}, later], bbox)  # 30 km² of sea: three clouds pass
    (tmp_path / "days.json").write_text(json.dumps(index | {"sea_km2": 30.0}))
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("AIS_2020_01_05.csv", "\n".join([header, *lines]) + "\n")
    with pytest.raises(SystemExit, match="2020-01-05 is not a counted day"):
        ship_counts.main(["check", str(tmp_path), str(archive)])
    ship_counts.main(["check", str(tmp_path), str(archive), "--cloud-km2", "0"])
    without = first | {"cloud_km2": 0.0}
    assert json.loads((tmp_path / "check.json").read_text()) == [without]
    # Days checked by another rule are counted otherwise: the correlation leaves them out.
    more = [without | {"day": f"2019-01-0{n}", "count": n, "reported": n} for n in (1, 2, 3)]
    more[2]["cloud_km2"] = 10.0
    (tmp_path / "check.json").write_text(json.dumps([*more, without]))
    capsys.readouterr()
    ship_counts.main(["check", str(tmp_path), str(archive), "--cloud-km2", "0"])
    out = capsys.readouterr().out
    assert "rank correlation of count and reported ships over 3 days: 0.87" in out
    assert "250 to 300 m         4      230 m" in out
    with pytest.raises(SystemExit, match="2020-01-07 is not a counted day"):
        ship_counts.main(["check", str(tmp_path), str(tmp_path / "AIS_2020_01_07.zip")])
    # A day in sun glint is no counted day either, and can be checked with the rule off.
    index["days"][0]["glint"] = 20.0
    (tmp_path / "days.json").write_text(json.dumps(index | {"sea_km2": 30.0}))
    with pytest.raises(SystemExit, match="2020-01-05 is not a counted day"):
        ship_counts.main(["check", str(tmp_path), str(archive), "--cloud-km2", "0"])
    capsys.readouterr()
    ship_counts.main(["check", str(tmp_path), str(archive), "--cloud-km2", "0", "--glint-deg", "0"])
    assert "rank correlation of count and reported ships over 3 days" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text())[-1] == without | {"glint_deg": 0.0}


def test_long_shapes_are_compared_with_the_long_ships_that_reported(tmp_path, monkeypatch, capsys):
    # Ships 1 and 4 are long, and 4 lies under the cloud; ship 5 doesn't say.
    lengths = (280, 180, 40, 300, "")
    archive = _checked_window(tmp_path, monkeypatch, lengths)[3]
    found = json.loads((tmp_path / "reports" / "2020-01-05.json").read_text())["detections"]
    # Long shapes on ship 1, on ship 5, where no ship reports and at the cloud's edge on the
    # bow of ship 4; a wake on the boat, a second detection on ship 1 that has no shape, and
    # a long shape under the threshold.
    shapes = [_shape(290.0), _shape(300.0, 150.0), _shape(275.0), _shape(280.0), _shape(310.0)]
    shapes += [None, _shape()]
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "2020-01-05.json").write_text(json.dumps(_shapes(found, shapes)))
    (tmp_path / "shapes" / "2020-01-06.json").write_text(json.dumps(_shapes([], [])))

    ship_counts.main(["check", str(tmp_path), str(archive)])
    row = json.loads((tmp_path / "check.json").read_text())[0]
    # Ship 4 is not one of the reporting long ships: the detector doesn't look under cloud.
    long = {
        "long": 4,
        "reported_long": 1,
        "reported_long_marked": 1,
        "long_on_long_ship": 2,
        "long_on_any_ship": 3,
        "measured": [[280.0, 290.0]],
    }
    assert row == row | long and row["lengths"] == [[280.0, 230.0]]
    assert (row["count"], row["reported"], row["of_unknown_length"]) == (6, 2, 1)
    out = capsys.readouterr().out
    assert "day         long  reported, 260 m and more  of them marked  long on such a ship" in out
    assert "2020-01-05     4                         1               1" in out
    assert out.endswith(
        "reported length  ships  measured length, median\n250 to 300 m         1      290 m\n"
    )

    # Later, without the day's file: from the reports kept of it. Ship 5 says its length on
    # another kept day, and what the check wrote before stays as it is.
    archive.unlink()
    other = tmp_path / "ais" / "2020-01-02"
    other.mkdir()
    columns = "time,mmsi,lat,lon,sog,cog,heading,length,type,name"
    (other / "ais.csv").write_text(
        f"{columns}\n2020-01-02T03:00:00+00:00,5,10,10,0,0,511,270.0,Cargo,S5\n"
        "2020-01-02T03:00:00+00:00,2,10,10,0,0,511,nan,Cargo,S2\n"
    )
    known = {"1": 280.0, "2": 180.0, "3": 40.0, "4": 300.0, "5": 270.0}
    assert ship_counts.kept_lengths(tmp_path) == known
    ship_counts.main(["check", str(tmp_path), "--kept"])
    again = json.loads((tmp_path / "check.json").read_text())[0]
    assert again == row | {
        "reported_long": 2,
        "reported_long_marked": 2,
        "long_on_long_ship": 3,
        "measured": [[280.0, 290.0], [270.0, 275.0]],
    }
    out = capsys.readouterr().out
    assert "2020-01-05     4                         2               2" in out
    # A day checked by another limit for scattered clouds is compared by that limit only.
    (tmp_path / "check.json").write_text(json.dumps([row]))
    ship_counts.main(["check", str(tmp_path), "--kept", "--cloud-km2", "0"])
    assert json.loads((tmp_path / "check.json").read_text()) == [row]
    rows = [row | {"cloud_km2": 0.0}]
    rows += [
        rows[0]
        | {"day": f"2019-01-0{n}", "count": n, "reported": n}
        | {"long": n}
        | {"reported_long": 4 - n}
        for n in (1, 2, 3)
    ]
    rows[3]["cloud_km2"] = 10.0  # and is not in the rank correlation of the others
    (tmp_path / "check.json").write_text(json.dumps(rows))
    capsys.readouterr()
    ship_counts.main(["check", str(tmp_path), "--kept", "--cloud-km2", "0"])
    out = capsys.readouterr().out
    assert "rank correlation of long and reported long ships over 3 days: -0.87" in out
    assert json.loads((tmp_path / "check.json").read_text())[-1] == again | {"cloud_km2": 0.0}
    # A day checked before and now in sun glint is kept as it is, and not put with the others.
    index = json.loads((tmp_path / "days.json").read_text())
    index["days"][0]["glint"] = 20.0
    (tmp_path / "days.json").write_text(json.dumps(index))
    kept = (tmp_path / "check.json").read_text()
    ship_counts.main(["check", str(tmp_path), "--kept", "--cloud-km2", "0"])
    assert "rank correlation" not in capsys.readouterr().out
    assert (tmp_path / "check.json").read_text() == kept
    ship_counts.main(["check", str(tmp_path), "--kept", "--cloud-km2", "0", "--glint-deg", "0"])
    assert "long ships over 3 days: -0.87" in capsys.readouterr().out


def test_scattered_clouds_are_the_small_patches_at_sea_without_a_detection():
    clear = np.ones((400, 400), np.uint8)
    sea = np.ones((400, 400), bool)
    sea[:, 300:] = False  # land
    for y, x in ((50, 50), (50, 150), (150, 50), (150, 350)):
        clear[y : y + 5, x : x + 5] = 0  # small clouds, the last over land
    clear[250:300, 100:200] = 0  # a bank of cloud: 5,000 pixels, not clear sky to begin with
    clear[200:205, 295:305] = 0  # half over the sea
    assert scattered_clouds(clear, sea, np.zeros((0, 2))) == 4
    # A bright ship is taken for a cloud too: a patch within 200 m of a detection isn't one.
    marked = np.array([[52.0, 70.0], [152.0, 73.0]])  # x and y: 180 m and 210 m from a patch
    assert scattered_clouds(clear, sea, marked) == 3
    assert scattered_clouds(np.ones((50, 50), np.uint8), sea[:50, :50], marked) == 0
    # At most 400 pixels are a small cloud, as for `clear_sky`.
    clear[:] = 1
    clear[10:30, 10:30] = 0
    assert scattered_clouds(clear, sea, marked[:0]) == 1
    clear[10:30, 10:31] = 0
    assert scattered_clouds(clear, sea, marked[:0]) == 0
    # Patches that touch at a corner are one patch: two of 225 pixels are no small cloud.
    clear[:] = 1
    clear[10:25, 10:25] = 0
    clear[25:40, 25:40] = 0
    assert scattered_clouds(clear, sea, marked[:0]) == 0


def test_a_window_fetched_before_gets_its_scattered_clouds_counted(tmp_path, monkeypatch, capsys):
    shape = (300, 300)
    np.save(tmp_path / "water.npy", np.ones(shape, np.uint8))
    (tmp_path / "ships.json").write_text(json.dumps({"threshold": 0.3}))
    (tmp_path / "reports").mkdir()
    found = [_ship(102, 102), _ship(202, 202, score=0.2)]  # the second is under the threshold
    (tmp_path / "reports" / "2020-01-05.json").write_text(json.dumps({"detections": found}))
    days = [
        {"day": "2020-01-05", "clear": 0.95, "counted": True, "items": ["S2A_1"]},
        {"day": "2020-01-10", "clear": 0.3, "counted": False, "items": ["S2A_2"]},
    ]
    index = {"bbox": [-94.80, 29.05, -94.77, 29.08], "threshold": 0.3, "floor": 0.05, "days": days}
    (tmp_path / "days.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="before scattered clouds were counted: `fetch` it again"):
        ship_counts.main(["report", str(tmp_path)])
    with pytest.raises(SystemExit, match="before the glint angle was kept: `fetch` it again"):
        ship_counts.main(["report", str(tmp_path), "--cloud-km2", "0"])
    ship_counts.main(["report", str(tmp_path), "--cloud-km2", "0", "--glint-deg", "0", "--days"])
    out = capsys.readouterr().out
    assert "2 passes, 1 counted, 1 left out (under 90% of the open sea clear)\n" in out
    assert "2020-01-05    95%                   1      1      0      1\n" in out

    clear = np.ones(shape, np.uint8)
    for at in (100, 200, 250):
        clear[at : at + 4, at : at + 4] = 0
    asked = []

    def clear_of(day, bbox, grid):
        asked.append(day)
        if len(asked) == 1:
            raise OSError("no answer")
        return clear

    # The image again: a ship of 280 m at the first detection, nothing at the second.
    nir = np.full(shape, 1000, np.uint16)
    nir[101:104, 90:118] = 1400
    classes = np.full(shape, 6, np.uint8)  # water
    classes[100:104, 100:104] = 9  # the cloud map takes the ship's middle for a cloud
    read = []

    def layers_of(day, bbox, grid, bands):
        read.append((day, bands))
        return ["S2A_1"], [classes, nir]

    angles = []

    def glint_on(day, bbox, grid):
        angles.append(day)
        return 31.5

    monkeypatch.setattr(ship_counts, "clear_of", clear_of)
    monkeypatch.setattr(ship_counts, "layers_of", layers_of)
    monkeypatch.setattr(ship_counts, "glint_on", glint_on)
    monkeypatch.setattr(ship_counts, "passes", lambda start, end, bbox: {})
    monkeypatch.setattr(ship_counts.time, "sleep", lambda seconds: None)
    command = ["fetch", "2020-01-01", "2020-01-31", "--bbox", *map(str, index["bbox"])]
    command += ["--out", str(tmp_path), "--model", str(tmp_path / "ships.onnx")]
    ship_counts.main(command)
    out = capsys.readouterr().out
    assert "1 searched passes get their scattered clouds counted" in out
    assert "1 searched passes get their shapes measured" in out and "anew" not in out
    assert "1 searched passes get their glint angle" in out
    assert asked == ["2020-01-05", "2020-01-05"]  # asked again after the failure
    assert read == [("2020-01-05", ("SCL", "B08"))]  # only a searched pass, only two layers
    kept = json.loads((tmp_path / "shapes" / "2020-01-05.json").read_text())
    assert kept == {
        "items": ["S2A_1"],
        "measure": 2,
        "spread": 1.0,  # a sea without any: the least the measure takes
        "shapes": [
            # Its middle: columns 90 to 117 and rows 101 to 103, at the pixels' centers.
            {"x": 102, "y": 102, "at": [104.0, 102.5], "length_m": 280.0, "width_m": 30.0}
            | {"beyond_m": 0.0, "spread": 1.0},
            {"x": 202, "y": 202, "length_m": None},
        ],
    }
    saved = json.loads((tmp_path / "days.json").read_text())
    assert saved["sea_km2"] == 9.0 and saved["size"] == [338, 299]  # the window's own grid
    # Three patches; the one at the detection above the threshold is a ship.
    assert [row.get("scattered") for row in saved["days"]] == [2, None]
    assert [row.get("glint") for row in saved["days"]] == [31.5, None]  # only a searched pass
    ship_counts.main(["report", str(tmp_path)])
    assert "2 passes, 0 counted" in capsys.readouterr().out  # 2 clouds on 9 km²: too many
    ship_counts.main(command)
    assert asked == ["2020-01-05", "2020-01-05"] and len(read) == 1  # nothing is read twice
    assert angles == ["2020-01-05"]
    # Shapes of an earlier measure are measured anew. Products processed anew since the
    # search are named: the shapes are of other pixels.
    del kept["measure"]
    (tmp_path / "shapes" / "2020-01-05.json").write_text(json.dumps(kept))
    monkeypatch.setattr(ship_counts, "layers_of", lambda *a: (["S2A_1_N0500"], [classes, nir]))
    ship_counts.main(command)
    assert "2020-01-05: measured in S2A_1_N0500, processed anew" in capsys.readouterr().out
    assert json.loads((tmp_path / "shapes" / "2020-01-05.json").read_text())["items"] == [
        "S2A_1_N0500"
    ]


def test_lengths_are_set_side_by_side_by_class_of_reported_length():
    pairs = [[100.0, 90.0], [149.0, 130.0], [150.0, 170.0], [260.0, 180.0], [270.0, 200.0]]
    pairs += [[299.0, 190.0], [366.0, 185.0]]
    assert ship_counts.by_length(pairs) == [
        (100.0, 150.0, 2, 110.0),
        (150.0, 200.0, 1, 170.0),
        (250.0, 300.0, 3, 190.0),
        (300.0, np.inf, 1, 185.0),
    ]
    assert ship_counts.by_length([]) == []


def test_a_shape_is_measured_along_its_long_axis_and_a_wake_reaches_beyond_it():
    nir = np.full((300, 300), 1000, np.uint16)
    sea = np.ones((300, 300), bool)
    nir[100:104, 100:130] = 1200  # a hull of 300 m by 40 m, lying west to east
    nir[200:204, 100:128] = 1400  # one of 280 m underway,
    nir[200:204, 128:148] = 1050  # with 200 m of wake behind it, an eighth as bright
    for k in range(20):
        nir[20 + k, 220 + k] = 1300  # a hull lying aslant: 20 pixels from corner to corner
    nir[260:262, 20:63] = 1300  # 430 m: longer than any ship
    nir[280:283, 200:226] = 1300  # 260 m: a tanker
    sea[250:, 250:] = False  # land,
    nir[270:274, 255:285] = 1300  # with a bright roof on it
    nir[120:190, 0:90] = 0  # where the pass shows nothing,
    nir[150:160, 40:50] = 1000  # but for a little sea
    found = [_ship(115, 102), _ship(110, 201), _ship(230, 30), _ship(40, 260), _ship(210, 281)]
    # On no shape: 40 m off the first hull's end, 80 m off it, on the dark sea, on the roof,
    # outside the image, where the pass shows nothing, and on the little sea within that.
    found += [_ship(133, 102), _ship(137, 102), _ship(200, 150), _ship(270, 271), _ship(400, 10)]
    found += [_ship(60, 130), _ship(45, 155)]
    # Off the hull's corner: 50 m is near enough, 57 m is not.
    found += [_ship(133, 106), _ship(133, 107)]
    measured = shapes_in(nir, sea, {"detections": found})
    assert measured["spread"] == 1.0  # the sea is all alike: the least spread there is
    shapes = measured["shapes"]
    assert [(s["x"], s["y"]) for s in shapes] == [(d["x"], d["y"]) for d in found]
    hull = {"at": [115.0, 102.0], "length_m": 300.0, "width_m": 40.0, "beyond_m": 0.0}
    hull["spread"] = 1.0
    assert shapes[0] == {"x": 115, "y": 102} | hull
    # The wake is not in the middle, the length or the width: it lies beyond the shape.
    assert shapes[1] == {"x": 110, "y": 201} | {"at": [114.0, 202.0], "length_m": 280.0} | {
        "width_m": 40.0,
        "beyond_m": 200.0,
        "spread": 1.0,
    }
    assert shapes[2]["at"] == [230.0, 30.0]
    # 19 pixels along the diagonal, and one pixel's width: 19 x 14.14 + 10 m.
    assert shapes[2]["length_m"] == pytest.approx(278.7, abs=0.05)
    assert (shapes[3]["length_m"], shapes[4]["length_m"]) == (430.0, 260.0)
    assert shapes[5] == {"x": 133, "y": 102} | hull  # the hull within 50 m: the same shape
    assert [s["length_m"] for s in shapes[6:12]] == [None] * 6
    assert shapes[12] == {"x": 133, "y": 106} | hull and shapes[13]["length_m"] is None
    assert [is_long(s) for s in shapes[:6]] == [True, False, True, False, False, True]
    # What the pixel beside a hull holds of it makes it longer, if it is bright enough.
    nir[100:104, 130] = 1049  # under a quarter of the hull's 200 above the sea: beyond it
    first = lambda image: shapes_in(image, sea, {"detections": found[:1]})["shapes"][0]  # noqa: E731
    assert first(nir) == {"x": 115, "y": 102} | hull | {"beyond_m": 10.0}
    nir[100:104, 130] = 1050
    assert first(nir)["length_m"] == 310.0
    # A shape counts from 10 of the sea's standard deviations: under that there is none.
    faint = np.full((300, 300), 1000, np.uint16)
    faint[100:104, 100:130] = 1009
    assert first(faint)["length_m"] is None
    faint[100:104, 100:130] = 1010
    assert first(faint)["length_m"] == 300.0
    assert shapes_in(faint, sea & False, {"detections": []}) == {"spread": None, "shapes": []}
    # Limits of a long ship's shape: 262 to 420 m, and at most 40 m of area beyond it.
    shape = {"length_m": 262.0, "width_m": 40.0, "beyond_m": 40.0}
    assert is_long(shape) and is_long(shape | {"length_m": 420.0})
    assert not is_long(shape | {"length_m": 261.9}) and not is_long(shape | {"length_m": 420.1})
    assert not is_long(shape | {"beyond_m": 40.1}) and not is_long({"length_m": None})


def test_a_hull_is_measured_whole_where_the_seas_spread_jumps_under_it():
    # West of column 250 the sea is all alike, as where a dark sea reads as 1; east of it,
    # as across the seam of two image tiles, it goes up and down by 6.
    nir = np.full((300, 400), 1000, np.int32)
    rows, cols = np.indices(nir.shape)
    nir[:, 250:] += np.where((rows + cols)[:, 250:] % 2, 6, -6)
    nir[100:104, 235:265] = 1400  # a hull of 300 m across the jump
    nir[200:204, 240:250] = 1400  # a boat of 100 m on the still sea,
    nir[200:204, 250:290] = 1095  # with a wake of 400 m on the other, under a quarter as bright
    nir[250:254, 300:330] = 1050  # and something 50 above the other sea: under 10 spreads
    nir, sea = nir.astype(np.uint16), np.ones(nir.shape, bool)
    found = [_ship(240, 102), _ship(260, 102), _ship(245, 202), _ship(315, 252)]
    measured = shapes_in(nir, sea, {"detections": found})
    # The east half stands 400 above the sea like the west half, though by nine times fewer
    # of the sea's spreads: the shape is the whole hull, from either end.
    assert [s["at"] for s in measured["shapes"][:2]] == [[250.0, 102.0]] * 2
    assert [s["length_m"] for s in measured["shapes"][:2]] == [300.0] * 2
    assert [s["beyond_m"] for s in measured["shapes"][:2]] == [0.0] * 2
    # The spread under the hull is that of both seas, and the day's that of the larger one.
    assert measured["shapes"][0]["spread"] == pytest.approx((1 + 12 / 1.349) / 2, abs=0.06)
    assert measured["spread"] == 1.0
    # A shape's spread is that under its measured part, not under its wake.
    assert measured["shapes"][2] == {"x": 245, "y": 202, "at": [245.0, 202.0]} | {
        "length_m": 100.0,
        "width_m": 40.0,
        "beyond_m": 400.0,
        "spread": 1.0,
    }
    assert measured["shapes"][3] == {"x": 315, "y": 252, "length_m": None}


def test_a_long_ship_counts_where_a_whole_one_fits_into_the_window():
    size = [1000, 2000]  # rows and columns: 10 km by 20 km
    # 210 m from an edge is far enough, 209 m is not, at each of the four.
    places = np.array([[21, 500], [20.9, 500], [1979, 500], [1979.1, 500]], float)
    assert ship_counts.whole_inside(places, size).tolist() == [True, False, True, False]
    places = np.array([[500, 21], [500, 20.9], [500, 979], [500, 979.1]], float)
    assert ship_counts.whole_inside(places, size).tolist() == [True, False, True, False]
    assert ship_counts.whole_inside(np.zeros((0, 2)), size).tolist() == []
    # A long shape at the edge is not counted, and a reporting long ship there is not one of
    # those the long shapes are compared with: the shape of a hull across the edge is cut.
    found = [_ship(500, 500), _ship(15, 500), _ship(500, 990)]
    shapes = _shapes(found, [_shape(), _shape(), _shape()])["shapes"]
    long = ship_counts.long_ships({"detections": found}, shapes, 0.3, size)
    assert long.tolist() == [[500.0, 500.0]]
    ships = [{"x": 500.0, "y": 500.0, "length": 300.0, "sea": True}]
    ships += [{"x": 10.0, "y": 500.0, "length": 300.0, "sea": True}]
    ships += [{"x": 500.0, "y": 510.0, "length": 40.0, "sea": True}]
    assert ship_counts.compare_long(long, ships, size) == {
        "long": 1,
        "reported_long": 1,
        "reported_long_marked": 1,
        "long_on_long_ship": 1,
        "long_on_any_ship": 1,
    }


def _shape(length_m=300.0, beyond_m=0.0, at=None):
    return {"at": at, "length_m": length_m, "width_m": 45.0, "beyond_m": beyond_m}


def _shapes(found, shapes):
    """What `fetch` keeps of a day's shapes: each at its detection, unless it says where."""
    kept = []
    for d, shape in zip(found, shapes, strict=True):
        shape = shape or {"length_m": None}
        kept.append(
            {"x": d["x"], "y": d["y"]} | shape | {"at": shape.get("at") or [d["x"], d["y"]]}
        )
    return {"items": [], "measure": 2, "shapes": kept}


def test_long_ships_are_counted_by_their_shapes_and_not_their_estimated_length(tmp_path, capsys):
    days = []
    (tmp_path / "reports").mkdir()
    (tmp_path / "shapes").mkdir()
    for n in range(12):
        day = f"2020-{1 + n // 3:02d}-{1 + 5 * (n % 3):02d}"
        # A mole that measures long on every day, a tanker, a boat with a wake, something
        # too long for a ship, a long shape under the threshold, and a detection on no shape.
        found = [_ship(300, 300), _ship(600, 300), _ship(900, 300), _ship(1200, 300)]
        found += [_ship(1500, 300, score=0.2), _ship(1800, 300)]
        shapes = [_shape(), _shape(240.0), _shape(310.0, 150.0), _shape(900.0), _shape(), None]
        # From March on, n - 4 long ships with estimated lengths of 60 m, each marked at both
        # ends, 250 m apart: one shape.
        for k in range(n - 4 if n >= 6 else 0):
            found += [_ship(100 * k, 1000, 60.0), _ship(100 * k + 25, 1000, 60.0, score=0.5)]
            shapes += [_shape(330.0, at=[100 * k + 40, 1000])] * 2
        if n >= 6:  # and one more across the window's edge, which is not counted
            found, shapes = [*found, _ship(1990, 1500, 60.0)], [*shapes, _shape(270.0)]
        (tmp_path / "reports" / f"{day}.json").write_text(json.dumps({"detections": found}))
        kept = _shapes(found, shapes)
        (tmp_path / "shapes" / f"{day}.json").write_text(json.dumps(kept))
        days.append({"day": day, "clear": 0.95, "counted": True, "scattered": 0, "glint": 40.0})
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))
    rows = count_days(tmp_path)
    assert [r["long"] for r in rows] == [0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7]
    # What lies in the same place every day is fixed, and the short estimates are not large.
    assert {(r["large"], r["fixed"], r["count"]) for r in rows} == {(5, 5, 0)}
    index = _index(days)
    del index["size"]  # a window fetched before the edge was left out has to be fetched again
    (tmp_path / "days.json").write_text(json.dumps(index))
    with pytest.raises(SystemExit, match="counted inside the edge: `fetch` it again"):
        count_days(tmp_path)
    (tmp_path / "days.json").write_text(json.dumps(_index(days)))

    command = ["report", str(tmp_path), "--usual", "2020-01-01", "2020-04-30", "--days"]
    ship_counts.main([*command, "--usual-long", "2020-01-01", "2020-02-28"])
    out = capsys.readouterr().out
    long = out[out.index("long ships: shapes of 262 to 420 m without a wake") :]
    # Usual: 0 on six days; a month is unusual above 5, and April's median is 6.
    assert "usual, on 6 days from 2020-01-01 to 2020-02-28: median 0; " in long
    assert "a month is unusual with a median above 5.0" in long
    assert "with any 2 of those days left out it is the same\n" in long
    assert "2020-03     3     3.0\n2020-04     3     6.0  unusual\n" in long
    assert "day         clear  clouds  detections  large  fixed  count  long\n" in long
    assert "2020-04-11    95%       0          20      5      5      0     7\n" in long
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["long"]["usual"] == ["2020-01-01", "2020-02-28"] and saved["long"]["limit"] == 5
    assert (saved["long"]["from_m"], saved["long"]["to_m"], saved["long"]["wake_m"]) == (
        262,
        420,
        40,
    )
    assert [m["median"] for m in saved["long"]["months"]] == [0, 0, 3, 6]
    assert [m["unusual"] for m in saved["long"]["months"]] == [False, False, False, True]
    assert [r["long"] for r in saved["days"]] == [r["long"] for r in rows]
    # Without days of their own, the long ships take the count's usual days: with January to
    # April the median is 1 and the limit 6, and April is not above it.
    ship_counts.main(command)
    out = capsys.readouterr().out
    assert "usual, on 12 days from 2020-01-01 to 2020-04-30: median 1; " in out
    # Without two of the days of 0 the limit is far higher: April, at the limit, turns on them.
    assert "median above 6.0" in out and "2020-04     3     6.0  (turns)\n" in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["long"]["limit_span"] == [5.0, pytest.approx(2.5 + 3 * 1.4826 * 2.5)]
    assert [m["turns"] for m in saved["long"]["months"]] == [False, False, False, True]
    # Without usual days there is no limit, and --low is the count's alone.
    ship_counts.main(["report", str(tmp_path), "--usual-long", "2020-01-01", "2020-02-28"])
    assert "2020-04     3     6.0  unusual\n" in capsys.readouterr().out
    ship_counts.main(["report", str(tmp_path)])
    out = capsys.readouterr().out
    assert "2020-04     3     6.0\n" in out and "usual" not in out
    assert json.loads((tmp_path / "counts.json").read_text())["long"]["limit"] is None
    ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-01-31", "--low"])
    assert "low" not in capsys.readouterr().out.split("long ships")[1]
    with pytest.raises(SystemExit, match="no counted day from 2021-01-01"):
        ship_counts.main(["report", str(tmp_path), "--usual-long", "2021-01-01", "2021-02-28"])

    capsys.readouterr()
    # Shapes of another report are an error; without all its shapes a folder has no long count.
    wrong = json.loads((tmp_path / "shapes" / "2020-01-01.json").read_text())
    wrong["shapes"][0]["x"] += 1
    (tmp_path / "shapes" / "2020-01-01.json").write_text(json.dumps(wrong))
    with pytest.raises(SystemExit, match="not those of this report"):
        count_days(tmp_path)
    # Nor with shapes of an earlier measure, which `fetch` measures anew.
    del wrong["measure"]
    wrong["shapes"][0]["x"] -= 1
    (tmp_path / "shapes" / "2020-01-01.json").write_text(json.dumps(wrong))
    assert all("long" not in r for r in count_days(tmp_path))
    (tmp_path / "shapes" / "2020-01-01.json").unlink()
    assert all("long" not in r for r in count_days(tmp_path))
    ship_counts.main(command)
    out = capsys.readouterr().out
    assert "long" not in out and "long" not in json.loads((tmp_path / "counts.json").read_text())


def _radar_item(start, corners, orbit="descending"):
    stamp = start.replace("-", "").replace(":", "")[:15]
    return {
        "id": f"S1A_IW_GRDH_1SDV_{stamp}_rtc",
        "properties": {
            "start_datetime": f"{start}Z",
            "end_datetime": f"{start[:17]}59Z",
            "sat:orbit_state": orbit,
        },
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "assets": {"vv": {"href": "https://example.test/vv.tif"}, "vh": {"href": "x"}},
    }


def test_each_days_radar_pass_is_one_item_that_shows_the_window(monkeypatch):
    bbox = [32.4, 29.62, 32.72, 29.94]
    whole, north, south = _box(31, 29, 34, 31), _box(31, 29.8, 34, 31), _box(31, 29, 34, 29.8)
    items = [
        _radar_item("2020-10-07T15:56:00", whole, "ascending"),  # the day's second pass
        _radar_item("2020-10-07T03:44:53", whole),
        _radar_item("2020-10-01T15:56:28", north),  # one pass, cut in two within the window
        _radar_item("2020-10-01T15:56:53", south),
        _radar_item("2020-10-10T03:44:13", whole),
    ]
    asked = []

    def get(url, body=None):
        asked.append(body)
        return {"features": items, "links": []}

    monkeypatch.setattr(ship_counts, "_get_json", get)
    found = radar_passes("2020-10-01", "2020-10-31", bbox)
    assert list(found) == ["2020-10-07", "2020-10-10"]
    item, share = found["2020-10-07"]
    assert item["properties"]["sat:orbit_state"] == "descending" and share == 1.0
    assert asked[0]["collections"] == ["sentinel-1-rtc"] and asked[0]["bbox"] == bbox


def test_backscatter_is_in_db_and_nothing_where_the_pass_shows_nothing():
    db = to_db(np.array([1.0, 100.0, 0.0, -32768.0, np.nan], np.float32))
    assert db[:2] == pytest.approx([0.0, 20.0], abs=1e-4) and np.isnan(db[2:]).all()


def test_a_radar_pass_is_searched_if_it_shows_the_open_sea(tmp_path, monkeypatch):
    from types import SimpleNamespace

    grid = ship_counts.window_grid([10.0, 55.0, 10.03, 55.02])
    water = np.ones(grid[3], np.uint8)
    full = np.zeros(grid[3], np.float32)
    half = full.copy()
    half[:, : grid[3][1] // 2] = np.nan
    shown = {"2020-10-04": [full, full - 7], "2020-10-10": [half, half]}
    searches = []

    def search(scene, model, binary, floor, how):
        searches.append((scene.name, how, sorted(f.name for f in scene.iterdir())))
        return {"detections": [_ship(10, 10)]}

    monkeypatch.setattr(ship_counts, "read_radar", lambda item, grid: shown[item["day"]])
    monkeypatch.setattr(ship_counts, "search", search)
    args = SimpleNamespace(model=None, binary=None, floor=0.05, keep=False)
    rows = []
    for day in shown:
        item = _radar_item(f"{day}T03:44:53", _box(9, 54, 11, 56)) | {"day": day}
        item["bbox"] = [9, 54, 11, 56]
        rows.append(ship_counts.radar_day(day, item, 1.0, grid, water, tmp_path, args))

    assert [r["counted"] for r in rows] == [True, False] and rows[1]["shown"] < 0.6
    assert rows[0]["orbit"] == "descending" and rows[0]["seen"][0] == "2020-10-04T03:44:53Z"
    assert rows[0]["item_bbox"] == [9, 54, 11, 56]
    files = ["VH_dB.tif", "VV_dB.tif", "scene.json", "water.tif"]
    assert searches == [("2020-10-04", "radar", files)]  # the half-shown pass isn't searched
    assert json.loads((tmp_path / "reports" / "2020-10-04.json").read_text())["detections"]
    assert not (tmp_path / "scenes" / "2020-10-04").exists()  # deleted without --keep


def _detections(folder, day):
    return json.loads((folder / "reports" / f"{day['day']}.json").read_text())["detections"]


def _radar_folder(folder):
    """Twelve radar days, the nth with n ships and a platform, with no cloud map or glint
    angle: radar has neither."""
    (folder / "reports").mkdir(parents=True)
    days = []
    for n in range(12):
        day = f"2020-{1 + n // 3:02d}-{1 + 5 * (n % 3):02d}"
        ships = [_ship(300, 300), *[_ship(1000 + 40 * k, 100 * n) for k in range(n)]]
        (folder / "reports" / f"{day}.json").write_text(json.dumps({"detections": ships}))
        days.append({"day": day, "shown": 1.0, "counted": True, "orbit": "descending"})
    days.append({"day": "2020-05-01", "shown": 0.5, "counted": False, "orbit": "ascending"})
    (folder / "days.json").write_text(json.dumps(_index(days) | {"sensor": "sentinel-1"}))
    return days


def test_radar_days_are_counted_without_the_rules_for_clouds_and_glint(tmp_path, capsys):
    _radar_folder(tmp_path)
    assert [r["count"] for r in count_days(tmp_path)] == list(range(12))

    ship_counts.main(["report", str(tmp_path), "--usual", "2020-01-01", "2020-02-28", "--days"])
    out = capsys.readouterr().out
    assert "13 radar passes, 12 counted, 1 left out (under 99% of the open sea shown)" in out
    assert "cloud" not in out and "glint" not in out
    assert "2020-01-06  descending           2      2      1      1\n" in out
    saved = json.loads((tmp_path / "counts.json").read_text())
    assert saved["sensor"] == "sentinel-1" and saved["in_glint"] == []
    assert [m["unusual"] for m in saved["months"]] == [False, False, False, True]


def _two_sided(folder, north, south, apart=10):
    """Radar passes with a ship somewhere new each time and a platform that a pass going
    north puts ``apart`` pixels west of where a pass going south puts it."""
    (folder / "reports").mkdir(parents=True)
    days = []
    for n in range(north + south):
        orbit = "ascending" if n < north else "descending"
        day = f"2020-{1 + n // 28:02d}-{1 + n % 28:02d}"
        ships = [_ship(300 - apart * (orbit == "ascending"), 300), _ship(900 + 30 * n, 50)]
        (folder / "reports" / f"{day}.json").write_text(json.dumps({"detections": ships}))
        days.append({"day": day, "shown": 1.0, "counted": True, "orbit": orbit})
    (folder / "days.json").write_text(json.dumps(_index(days) | {"sensor": "sentinel-1"}))
    return days


def test_a_platform_that_leans_toward_the_radar_is_fixed_in_each_direction(tmp_path):
    # 100 m apart by direction: all passes together show it at neither spot on 80% of them.
    days = _two_sided(tmp_path / "both", north=12, south=12)
    together = [
        np.array([[d["x"], d["y"]] for d in _detections(tmp_path / "both", day)]) for day in days
    ]
    assert not any(f.any() for f in at_fixed_places(together))
    rows = count_days(tmp_path / "both")
    assert [(r["fixed"], r["count"]) for r in rows] == [(1, 1)] * 24

    # A direction with too few passes to show a fixed place keeps the platform in its count.
    _two_sided(tmp_path / "few", north=12, south=ship_counts.FIXED_DAYS - 1)
    rows = count_days(tmp_path / "few")
    assert [r["fixed"] for r in rows] == [1] * 12 + [0] * 9
    assert [r["count"] for r in rows] == [1] * 12 + [2] * 9


def test_a_radar_pass_is_compared_with_the_ships_on_the_open_sea(tmp_path, monkeypatch, capsys):
    archive = _checked_window(tmp_path, monkeypatch)[3]
    index = json.loads((tmp_path / "days.json").read_text())
    for row in index["days"]:  # as `radar` keeps a pass: no cloud map, no glint angle
        for key in ("clear", "scattered", "glint"):
            del row[key]
        row |= {"shown": 1.0, "orbit": "ascending", "item_bbox": [-95.0, 28.0, -94.0, 30.0]}
    (tmp_path / "days.json").write_text(json.dumps(index | {"sensor": "sentinel-1"}))

    def no_cloud_map(day, bbox, grid):
        raise AssertionError("a radar pass has no cloud map")

    monkeypatch.setattr(ship_counts, "clear_of", no_cloud_map)
    ship_counts.main(["check", str(tmp_path), str(archive)])
    checked = json.loads((tmp_path / "check.json").read_text())
    # Ship 4, which a cloud hid from Sentinel-2, is a reporting ship here, with its detection.
    assert [checked[0][k] for k in ("count", "reported", "reported_counted")] == [6, 3, 2]
    assert "cloud_km2" not in checked[0] and "glint_deg" not in checked[0]
    scene = json.loads((tmp_path / "ais" / "2020-01-05" / "scene.json").read_text())
    assert scene["orbit_state"] == "ascending" and scene["item_bbox"] == [-95.0, 28.0, -94.0, 30.0]
    out = capsys.readouterr().out
    assert "2020-01-05      6         3" in out
    along = "along a long ship too, within 0.75 of its length: 2 of 3 reported ships counted, "
    assert along + "5 of 6 counted on any ship, over 1 days\n" in out

    # A pass checked before the reach along a ship was made gets it from its kept reports.
    # A radar folder has no shapes, and the rest of what the check wrote stays.
    before = [{k: v for k, v in checked[0].items() if k not in ship_counts.ALONG}]
    (tmp_path / "check.json").write_text(json.dumps(before))
    archive.unlink()
    ship_counts.main(["check", str(tmp_path), "--kept"])
    again = json.loads((tmp_path / "check.json").read_text())
    assert again == [before[0] | {"reported_counted_along": 2, "on_any_ship_along": 5}]
    assert along in capsys.readouterr().out

    # Ship 5 says its length on another kept day. The figures stay shares of the ships the
    # check counted, which didn't know it; where no lengths give those, none are added.
    other = tmp_path / "ais" / "2020-01-02"
    other.mkdir()
    columns = "time,mmsi,lat,lon,sog,cog,heading,length,type,name"
    (other / "ais.csv").write_text(f"{columns}\n2020-01-02T03:00:00+00:00,5,10,10,0,0,511,270,,\n")
    (tmp_path / "check.json").write_text(json.dumps(before))
    ship_counts.main(["check", str(tmp_path), "--kept"])
    assert json.loads((tmp_path / "check.json").read_text()) == again
    capsys.readouterr()
    changed = [before[0] | {"reported": 9}]
    (tmp_path / "check.json").write_text(json.dumps(changed))
    ship_counts.main(["check", str(tmp_path), "--kept"])
    assert json.loads((tmp_path / "check.json").read_text()) == changed
    out = capsys.readouterr().out
    assert "2020-01-05: other lengths are known now; no figures along a ship" in out
    assert "along a long ship too" not in out


def test_a_radar_folder_is_kept_apart_from_sentinel_2(tmp_path):
    radar_folder, optical = tmp_path / "radar", tmp_path / "optical"
    _radar_folder(radar_folder)
    ship_counts.main(["report", str(radar_folder)])
    optical.mkdir()
    (optical / "days.json").write_text(json.dumps(_index([]) | {"threshold": 0.2}))
    model = tmp_path / "ships.onnx"
    model.with_suffix(".json").write_text(json.dumps({"threshold": 0.2}))
    window = ["2020-01-01", "2020-01-31", "--bbox", "0", "0", "1", "1", "--model", str(model)]

    with pytest.raises(SystemExit, match="holds radar passes: `radar` goes on"):
        ship_counts.main(["fetch", *window, "--out", str(radar_folder)])
    with pytest.raises(SystemExit, match="holds another sensor"):
        ship_counts.main(["radar", *window, "--out", str(optical)])
    with pytest.raises(SystemExit, match="name a `fetch` folder too"):
        ship_counts.main(["dataset", str(radar_folder), "--out", str(tmp_path / "dist")])


def test_a_dataset_keeps_radar_passes_apart_under_their_own_folder(tmp_path, capsys):
    _series(tmp_path / "optical" / "bay", days=4)
    _radar_folder(tmp_path / "radar" / "bay")  # the same place, by the other satellite
    model = {"path": "/home/someone/models/radar/ships.onnx", "sha256": "cd"}
    for report in (tmp_path / "radar" / "bay" / "reports").iterdir():
        scene = {"path": f"/home/someone/scenes/{report.stem}", "files": []}
        found = {"provenance": {"kind": "radar", "scene": scene, "model": model}}
        report.write_text(json.dumps(json.loads(report.read_text()) | found))
    ship_counts.main(["report", str(tmp_path / "radar" / "bay")])
    capsys.readouterr()
    out = tmp_path / "out"
    folders = [str(tmp_path / "radar" / "bay"), str(tmp_path / "optical" / "bay")]
    ship_counts.main(["dataset", *folders, "--out", str(out)])
    assert "4 reports, 10 detections, and 12 radar reports" in capsys.readouterr().out
    assert len(list((out / "radar" / "bay" / "reports").iterdir())) == 12
    assert len(list((out / "bay" / "reports").iterdir())) == 4
    kept = json.loads((out / "radar" / "bay" / "reports" / "2020-01-06.json").read_text())
    assert kept["provenance"]["model"] == {"path": "models/radar/ships.onnx", "sha256": "cd"}
    assert kept["provenance"]["scene"]["path"] == "scenes/2020-01-06"
    assert json.loads((out / "radar" / "bay" / "days.json").read_text())["sensor"] == "sentinel-1"
    card = (out / "README.md").read_text()
    # The Sentinel-2 numbers stay Sentinel-2's; radar has its own, and its own row.
    assert "4 reports with\n10 detections at its threshold" in card
    assert "## Radar passes" in card and "12 reports with 78 detections" in card
    assert "| `radar/bay` | 0, 0, 1, 1 | 2020-01-01 to 2020-05-01 | 13 | 12 | 12 | 78 |" in card
    assert "{" not in card.split("---", 2)[2]

    ship_counts.main(["dataset", str(tmp_path / "optical" / "bay"), "--out", str(out)])
    assert not (out / "radar").exists() and "Radar passes" not in (out / "README.md").read_text()

"""The Sentinel-2 detector's labels, input and baseline, on made-up seas."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from sentinel2_detector import (
    bright_areas,
    clear_sky,
    found_at,
    label,
    large_shapes,
    reports,
    scale,
)


def _sea(size=400):
    return np.random.default_rng(0).normal(0, 1, (size, size)).astype(np.float32)


def _label(sigmas, places, elsewhere=()):
    from scipy import ndimage

    peaks = (sigmas == ndimage.maximum_filter(sigmas, 11)) & (sigmas >= 10)
    return label(
        sigmas, np.argwhere(peaks) + 0.5, np.array(places, float).reshape(-1, 2), elsewhere
    )


def test_a_small_patch_of_the_cloud_map_counts_as_clear():
    clear = np.ones((200, 200), np.uint8)
    clear[10:15, 10:40] = 0  # 150 pixels: a ship and its wake
    clear[100:150, 100:150] = 0  # a cloud
    sky = clear_sky(clear)
    assert sky[12, 20]
    assert not sky[120, 120]
    assert sky.sum() == 200 * 200 - 50 * 50


def test_a_reporting_ship_is_labeled_where_it_reports():
    sigmas = _sea()
    sigmas[100:103, 100:120] = 60  # a ship
    sigmas[300, 300] = 30  # a small spot no ship reports from
    found = _label(sigmas, [[101.5, 110.0], [200.0, 200.0]])
    assert found["ships"].tolist() == [[101.5, 110.0, 0]]  # nothing shows at the second place
    assert found["ignore"].tolist() == [[300.5, 300.5]]


def test_foam_large_areas_and_fixed_spots_are_no_ship():
    sigmas = _sea()
    for i in range(3):
        for j in range(3):
            sigmas[40 + 14 * i, 40 + 14 * j] = 25  # foam
    sigmas[200:230, 200:230] = 40  # a sandbar: 900 pixels
    sigmas[300, 100] = 25  # a buoy, there on the other day too
    sigmas[300, 300] = 25
    other = np.array([[301.5, 100.5]]), np.ones(sigmas.shape, bool)
    found = _label(sigmas, [], [other])
    assert found["ignore"].tolist() == [[300.5, 300.5]]
    assert len(found["clutter"]) >= 9 + 1 + 1
    assert [300.5, 100.5] in found["clutter"].tolist()


def test_the_input_follows_the_sea_across_a_step():
    rng = np.random.default_rng(1)
    image = rng.normal(1100, 20, (4, 400, 400))
    image[:, 200:] += 300  # two tiles, corrected differently
    image[:, 300:303, 100:110] += 4000
    out = scale(image.astype(np.uint16), np.ones((400, 400), bool))
    assert abs(float(np.median(out[:, :180]))) < 0.1
    assert abs(float(np.median(out[:, 220:]))) < 0.1
    assert out[:, 301, 105].min() > 4


def test_a_long_ship_is_one_area():
    sigmas = _sea()
    sigmas[100:104, 100:130] = 60
    sigmas[101, [105, 125]] = 90  # two brightest places
    middles, size = bright_areas(sigmas, 10)
    assert middles.tolist() == [[102.0, 115.0]]
    assert size.tolist() == [120]


def test_curves_are_compared_at_as_many_unmatched():
    curve = np.array([[10, 100], [8, 50], [2, 0]], float)
    assert found_at(curve, 75) == 9
    assert found_at(curve, 1000) == 10  # no more than the curve reaches


def _ship(sigmas, row, col, length=16, width=3, bright=200):
    sigmas[row : row + width, col : col + length] = bright


def test_only_a_large_ship_alone_on_the_sea_is_a_large_ship_shape():
    sigmas = _sea()
    _ship(sigmas, 100, 100)  # 160 x 30 m
    _ship(sigmas, 100, 300, length=5)  # a boat
    _ship(sigmas, 200, 100)
    sigmas[201, 116:135] = 40  # a fast boat's wake goes on behind it
    _ship(sigmas, 300, 100, length=40, width=12)  # a cloud
    _ship(sigmas, 300, 300)
    sigmas[320:324, 290:330] = 30  # foam nearby
    assert large_shapes(sigmas).round().tolist() == [[102, 108, 160]]


@pytest.mark.parametrize(
    ("ships", "with_report", "good", "verdict"),
    [(40, 40, True, "complete enough"), (40, 30, False, "not complete"), (9, 9, False, "too few")],
)
def test_reports_are_complete_if_most_large_ships_have_one(
    monkeypatch, capsys, ships, with_report, good, verdict
):
    import sentinel2_detector as detector

    class Here:  # maps in this process, where the stand-in below is known
        def __init__(self, workers): ...
        def __enter__(self):
            return self

        def __exit__(self, *_): ...

        map = staticmethod(map)

    def shapes_of(folder):
        day = int(folder.name[8:10])
        moving = np.column_stack(
            [np.arange(ships) * 50 + day * 10, np.full(ships, 9), [160] * ships]
        )
        away = np.where(np.arange(ships) < with_report, 50.0, 900.0)
        rock = [[5000, 5000, 150]]  # there on both days, and never reports
        return np.vstack([moving, rock]), np.append(away, 9000.0)

    monkeypatch.setattr(detector, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(detector, "shapes_of", shapes_of)
    monkeypatch.setattr(detector, "_window", lambda folder: "bay")
    assert reports([Path("2020-01-01_bay"), Path("2020-01-02_bay")], 1) is good
    out = capsys.readouterr().out
    assert f"{2 * with_report} of {2 * ships} " in out and verdict in out

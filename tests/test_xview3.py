"""Reading xView3, scoring as xView3 does, and the CFAR baseline (scripts/xview3.py)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from xview3 import Labels, cfar, main, read_labels, scan_scene, score


def _labels(centres, confidence=None) -> Labels:
    centres = np.array(centres, np.float64).reshape(-1, 2)
    confidence = confidence or ["HIGH"] * len(centres)
    return Labels(centres, np.array(confidence, dtype=object), np.ones(len(centres), bool))


def test_labels_are_read_by_scene(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "scene_id,detect_scene_row,detect_scene_column,is_vessel,is_fishing,confidence\n"
        "a,10,20,True,False,HIGH\n"
        "b,5.5,6,False,,LOW\n"
        "a,30,40,,,MEDIUM\n"
    )
    labels = read_labels(path)
    assert labels["a"].centres.tolist() == [[10, 20], [30, 40]]
    assert labels["a"].confidence.tolist() == ["HIGH", "MEDIUM"]
    assert labels["a"].is_vessel.tolist() == [True, False]
    assert labels["b"].centres.tolist() == [[5.5, 6]] and labels["b"].is_vessel.tolist() == [False]


def test_a_detection_counts_only_closer_than_200_m():
    labels = _labels([[100, 100]])
    assert score([[100, 119.9]], labels).found == 1
    assert score([[100, 120]], labels).found == 0  # exactly 200 m, at 10 m per pixel


def test_pairs_are_one_to_one_and_minimise_total_distance():
    # Greedy nearest pairing would give detection 0 the label at 110 (5 px away) and leave
    # detection 1 with nothing within 200 m; the Hungarian pairing finds both.
    labels = _labels([[100, 110], [100, 88]])
    result = score([[100, 105], [100, 125]], labels)
    assert (result.found, result.false_positives, result.missed) == (2, 0, 0)
    twice = score([[100, 110], [100, 111]], _labels([[100, 110]]))
    assert (twice.found, twice.false_positives) == (1, 1)


def test_low_confidence_labels_count_neither_way():
    labels = _labels([[100, 100], [500, 500]], ["LOW", "HIGH"])
    result = score([[100, 101], [900, 900]], labels)
    # On the LOW label: dropped. The other: false. The HIGH label: missed.
    assert (result.found, result.false_positives, result.missed) == (0, 1, 1)
    assert result.f1 == 0.0


def test_scores_add_up_and_empty_scenes_work():
    empty = score(np.zeros((0, 2)), _labels([]))
    assert (empty.found, empty.false_positives, empty.missed) == (0, 0, 0)
    total = score([[1, 1]], _labels([])) + score([], _labels([[5, 5]]))
    assert (total.found, total.false_positives, total.missed) == (0, 1, 1)


def _sea(shape=(400, 400), seed=0) -> np.ndarray:
    """VV in dB of a speckled sea around -20 dB: gamma speckle of 4.4 looks, about that of
    Sentinel-1's multilooked GRD products."""
    rng = np.random.default_rng(seed)
    looks, mean = 4.4, 10 ** (-20 / 10)
    return (10 * np.log10(rng.gamma(looks, mean / looks, shape))).astype(np.float32)


def test_cfar_finds_bright_ships_once_each_and_not_on_land():
    vv = _sea()
    vv[100, 100] = 5.0  # a small ship
    vv[200:203, 250:258] = 3.0  # a large one, 30 x 80 m
    vv[200, 252] = 6.0
    water = np.ones(vv.shape, bool)
    water[:, 330:] = False
    vv[300, 360] = 10.0  # bright, but on land
    vv[50, 50] = np.nan  # no data
    centres, scores = cfar(vv, water)
    assert centres.tolist() == [[200, 252], [100, 100]]  # brightest first
    assert (scores > 15).all()


def _geotiff(path: Path, data: np.ndarray) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    profile = {"driver": "GTiff", "width": data.shape[1], "height": data.shape[0], "count": 1}
    profile |= {"dtype": "float32", "crs": "EPSG:32631", "nodata": -32768.0}
    with rasterio.open(path, "w", transform=from_origin(500000, 5000000, 10, 10), **profile) as f:
        f.write(np.nan_to_num(data, nan=-32768.0).astype(np.float32), 1)


def _scene(folder: Path, ships) -> None:
    folder.mkdir(parents=True)
    vv = _sea((500, 450), seed=1)
    for r, c in ships:
        vv[r, c] = 5.0
    vv[:10, :10] = np.nan
    depth = np.full(vv.shape, -50.0, np.float32)
    depth[:, 420:] = 30.0  # land along the east edge
    _geotiff(folder / "VV_dB.tif", vv)
    _geotiff(folder / "bathymetry.tif", depth)


def test_a_scene_is_scanned_in_tiles_without_counting_border_spots_twice(tmp_path):
    ships = [(128, 128), (127, 300), (400, 129), (450, 60)]  # beside the 128 px tile edges
    _scene(tmp_path / "s1", ships)
    centres, _, water = scan_scene(tmp_path / "s1", tile=128)
    assert sorted(map(tuple, centres.astype(int).tolist())) == sorted(ships)
    assert water == pytest.approx(420 / 450, abs=0.001)


def test_the_baseline_command_scores_and_saves_detections(tmp_path, capsys):
    _scene(tmp_path / "scenes" / "abc", [(100, 100), (300, 200)])
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["scene_id", "detect_scene_row", "detect_scene_column", "is_vessel", "confidence"]
        )
        out.writerows([["abc", 101, 99, "True", "HIGH"], ["abc", 450, 400, "True", "MEDIUM"]])
    saved = tmp_path / "out" / "baseline.csv"
    main(["baseline", str(tmp_path / "scenes"), "--labels", str(labels), "--save", str(saved)])
    printed = capsys.readouterr().out
    assert "abc: 2 detections, 93% water" in printed
    assert (
        "all 1 scenes: found 1 of 2 (recall 0.500), 1 false (precision 0.500), F1 0.500" in printed
    )
    rows = list(csv.DictReader(saved.open()))
    saved_rows = sorted(
        (r["scene_id"], r["detect_scene_row"], r["detect_scene_column"]) for r in rows
    )
    assert saved_rows == [("abc", "100", "100"), ("abc", "300", "200")]

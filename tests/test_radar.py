"""The radar ship detector (python/groundtruth/radar.py, scripts/sentinel1_detector.py)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from groundtruth import radar
from groundtruth.radar import RadarDetector, decode, predict, targets


def test_a_ship_is_a_peak_at_its_centre_with_its_length():
    sea = np.ones((64, 64), bool)
    sea[:, :8] = False  # land in the west
    heat, weight, has_centre, regression = targets(
        np.array([[10.5, 20.5]]), np.array([120.0]), np.array([[40.0, 40.0]]), sea
    )
    assert heat.shape == (32, 32) and heat[5, 10] == 1.0 and heat.max() == 1.0
    assert has_centre.sum() == 1 and has_centre[5, 10]
    assert regression[:, 5, 10] == pytest.approx([0.25, 0.25, math.log(120)])
    assert weight[:, :4].sum() == 0  # off the open sea
    assert weight[20, 20] == 0 and weight[20, 25] == 0 and weight[20, 26] == 1  # 10 px: 5 cells
    # An unknown length: no length to learn.
    *_, regression = targets(np.array([[10.5, 20.5]]), np.array([np.nan]), np.zeros((0, 2)), sea)
    assert np.isnan(regression[2, 5, 10])


def test_targets_decode_back_to_the_ships():
    sea = np.ones((64, 64), bool)
    ships, lengths = np.array([[10.5, 20.5], [41.0, 7.25]]), np.array([120.0, 25.0])
    _, _, has_centre, regression = targets(ships, lengths, np.zeros((0, 2)), sea)
    output = torch.full((4, 32, 32), -10.0)
    output[0][torch.from_numpy(has_centre)] = 10.0
    output[1:] = torch.from_numpy(np.nan_to_num(regression))
    centres, found_lengths, scores = decode(output, 0.5)
    order = np.argsort(centres[:, 0])
    assert centres[order] == pytest.approx(ships)
    assert found_lengths[order] == pytest.approx(lengths, rel=1e-5)
    assert len(scores) == 2


def test_a_scene_scanned_in_tiles_is_scanned_as_a_whole():
    torch.manual_seed(0)
    model = RadarDetector().eval()
    image = np.random.default_rng(0).normal(0, 1, (2, 192, 256)).astype(np.float32)
    whole = predict(model, image, torch.device("cpu"), tile=256)
    tiled = predict(model, image, torch.device("cpu"), tile=64, margin=128)
    assert tiled.numpy() == pytest.approx(whole.numpy(), abs=1e-4)


sentinel1_detector = pytest.importorskip("sentinel1_detector")
rasterio = pytest.importorskip("rasterio")


def test_a_bright_pixel_stays_under_its_point_through_flips_and_turns():
    image = np.zeros((2, 16, 32), np.float32)
    image[:, 5, 9] = 1
    sea = np.zeros((16, 32), bool)
    for turns in range(4):
        for flip in (False, True):
            moved, moved_sea, (point,) = sentinel1_detector.dihedral(
                image, sea, [[5.5, 9.5]], turns, flip
            )
            assert moved_sea.shape == moved.shape[1:]
            assert moved[0, int(point[0]), int(point[1])] == 1, (turns, flip)


def _scene(folder, seed=3):
    """A 4 x 4 km scene at 56 N, descending, with four bright or faint spots."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp

    size, crs = 400, "EPSG:32632"
    (x0,), (y0,) = warp("EPSG:4326", crs, [10.97], [56.02])
    transform = from_origin(x0, y0, 10, 10)
    rng = np.random.default_rng(seed)
    sea_db = lambda level: level + 10 * np.log10(rng.gamma(4.4, 1 / 4.4, (size, size)))  # noqa: E731
    vv, vh = sea_db(-20.0).astype(np.float32), sea_db(-27.0).astype(np.float32)
    vv[100, 100] = vh[100, 100] = 5.0  # a reporting ship: CFAR finds it
    vv[100, 305] = -12.0  # a reporting ship, too faint for CFAR: some 8 dB above the sea
    vv[300, 300] = 5.0  # a ship without AIS, or clutter
    profile = {"driver": "GTiff", "width": size, "height": size, "count": 1, "crs": crs}
    for name, band, dtype in [
        ("VV_dB.tif", vv, "float32"),
        ("VH_dB.tif", vh, "float32"),
        ("water.tif", np.ones((size, size), np.uint8), "uint8"),
    ]:
        with rasterio.open(folder / name, "w", dtype=dtype, transform=transform, **profile) as f:
            f.write(band, 1)
    info = {
        "item": "test",
        "product": "S1X_TEST",
        "start": "2026-12-13T05:32:00Z",
        "end": "2026-12-13T05:32:20Z",
        "orbit_state": "descending",
        "bbox": [10.95, 55.95, 11.05, 56.05],
        "item_bbox": [10.0, 55.0, 12.0, 57.0],
        "footprint": [[10.0, 55.0], [12.0, 55.0], [12.0, 57.0], [10.0, 57.0], [10.0, 55.0]],
        "vv_checksum": "abc",
    }
    (folder / "scene.json").write_text(json.dumps(info))

    def lonlat(row, col):
        (lon,), (lat,) = warp(crs, "EPSG:4326", [x0 + 10 * col], [y0 - 10 * row])
        return lat, lon

    with (folder / "ais.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["time", "mmsi", "lat", "lon", "sog", "cog", "length", "type", "name"])
        for mmsi, (row, col), length in [
            ("1", (100.5, 100.5), 150),  # at the bright ship
            ("2", (103.5, 300.5), 20),  # 50 m from the faint one
            ("3", (200.5, 200.5), 10),  # where the radar shows nothing
        ]:
            lat, lon = lonlat(row, col)
            for time in ("2026-12-13T05:31:00+00:00", "2026-12-13T05:33:00+00:00"):
                out.writerow([time, mmsi, lat, lon, 0, 0, length, "Cargo", mmsi])


def test_ships_reporting_by_ais_become_labels(tmp_path):
    _scene(tmp_path)
    labels = sentinel1_detector.prepare(tmp_path, coast_m=0.0)
    ships = sorted(labels["ships"])
    assert [s[3] for s in ships] == ["cfar", "refined"]
    assert ships[0][:3] == pytest.approx([100.5, 100.5, 150])
    assert ships[1][:3] == pytest.approx([100.5, 305.5, 20])
    # The unseen reporting ship and the detection without AIS are left out of training.
    assert np.array(sorted(labels["ignore"])) == pytest.approx(
        np.array([[200.5, 200.5], [300.5, 300.5]]), abs=0.01
    )
    assert len(labels["ais"]) == 3 and labels["open_sea_km2"] == pytest.approx(16.0)
    image = np.load(tmp_path / "input.npy")
    assert image.shape == (2, 400, 400) and image.dtype == np.float16

    scenes = sentinel1_detector.Scenes([tmp_path])
    rng = np.random.default_rng(0)
    for _ in range(10):
        image, heat, weight, has_centre, regression = scenes.crop(rng)
        assert image.shape == (2, 256, 256) and heat.shape == weight.shape == (128, 128)
        assert has_centre.sum() <= 2 and regression.shape == (3, 128, 128)


def test_a_spot_is_as_long_as_its_bright_pixels_reach():
    contrast = np.full((60, 60), -1.0)
    contrast[30, 10:40] = 12.0  # 30 px, 300 m, east-west
    contrast[45:53, 45:53] = np.eye(8) * 12  # 8 px along the diagonal: 113 m
    contrast[45:53, 45:53][np.eye(8) == 0] = -1.0
    middle, length = sentinel1_detector.spot(contrast, 30, 12)  # asked near one end
    assert length == pytest.approx(300.0) and middle.tolist() == [30.5, 25.0]
    middle, length = sentinel1_detector.spot(contrast, 48, 48)
    assert length == pytest.approx(80 * math.sqrt(2), rel=0.01)
    assert middle.tolist() == [49.0, 49.0]
    middle, length = sentinel1_detector.spot(contrast, 5, 5)  # nothing bright there
    assert length == 10.0 and middle.tolist() == [5.5, 5.5]


def test_a_large_ship_is_labeled_at_its_middle_not_its_brightest_end(tmp_path):
    _scene(tmp_path)
    with rasterio.open(tmp_path / "VV_dB.tif", "r+") as f:
        band = f.read(1)
        band[100, 100:115] = -5.0  # 150 m long, and brightest at its west end
        band[100, 100] = 5.0
        f.write(band, 1)
    labels = sentinel1_detector.prepare(tmp_path, coast_m=0.0)
    ship = next(s for s in labels["ships"] if s[2] == 150)
    assert ship[:2] == pytest.approx([100.5, 107.5], abs=0.5)


def test_only_earlier_days_tell_a_fixed_object(tmp_path):
    folders = []
    for seed, day in enumerate(("2026-12-11", "2026-12-12", "2026-12-13")):
        folder = tmp_path / day
        folder.mkdir()
        _scene(folder, seed)
        info = json.loads((folder / "scene.json").read_text())
        (folder / "scene.json").write_text(json.dumps(info | {"start": f"{day}T05:32:00Z"}))
        folders.append(folder)
    centres = np.array([[100.5, 100.5], [200.5, 300.5], [10.0, 10.0]])
    count = lambda i: sentinel1_detector.bright_before(folders[i], centres, folders)  # noqa: E731
    # The bright ship's spot, open sea, and a place too near the edge to judge.
    assert count(2).tolist() == [[2, 2], [0, 2], [0, 0]]
    assert count(1).tolist() == [[1, 1], [0, 1], [0, 0]]
    assert count(0).tolist() == [[0, 0]] * 3  # later days are never used
    result = {"centres": centres, "lengths": np.ones(3), "scores": np.array([0.9, 0.8, 0.1])}
    (left,) = sentinel1_detector.leave_out_fixed([result], [folders[2]], folders, 0.5)
    assert left["centres"].tolist() == [[200.5, 300.5]]
    # One earlier day is too few to judge by.
    (left,) = sentinel1_detector.leave_out_fixed([result], [folders[1]], folders, 0.5)
    assert left["centres"].tolist() == [[100.5, 100.5], [200.5, 300.5]]


def test_a_ship_marked_twice_is_counted_as_a_second_detection():
    result = {
        "centres": np.array([[100.0, 100.0], [100.0, 115.0], [300.0, 300.0]]),
        "scores": np.array([0.9, 0.8, 0.7]),
        "lengths": np.array([200.0, 200.0, 50.0]),
        "ais": np.array([[100.0, 102.0, 220.0]]),
        "fixed": np.array([[300.0, 305.0]]),
        "open_sea_km2": 100.0,
    }
    m = sentinel1_detector.at_threshold([result], 0.5)
    assert (m["found"], m["unmatched"]) == (1, 2)
    assert (m["second"], m["unmatched_moving"]) == (1, 1)
    assert sentinel1_detector.at_threshold([result], 0.85)["second"] == 0


def test_what_radar_sees_in_one_place_day_after_day_is_no_ship(tmp_path):
    folders = []
    for seed, day in enumerate(("2026-12-11", "2026-12-12", "2026-12-13")):
        folder = tmp_path / day
        folder.mkdir()
        _scene(folder, seed)  # the sea differs from day to day
        info = json.loads((folder / "scene.json").read_text())
        (folder / "scene.json").write_text(json.dumps(info | {"start": f"{day}T05:32:00Z"}))
        folders.append(folder)
    # A spot seen on the first day only is no fixed object.
    with rasterio.open(folders[0] / "VV_dB.tif", "r+") as f:
        band = f.read(1)
        band[200, 100] = 5.0
        f.write(band, 1)
    # The bright spots are there every day; only one has no reporting ship.
    places = sentinel1_detector.fixed_places(folders, coast_m=0.0)
    assert len(places) == 6  # two places, three days
    assert len(sentinel1_detector.fixed_places(folders[2:], coast_m=0.0)) == 0  # no other day
    # The ships report on the 13th.
    labels = sentinel1_detector.prepare(folders[2], coast_m=0.0, fixed=places)
    # The spot without AIS is now sea, not ignored; the unseen reporting ship stays ignored.
    assert np.array(labels["ignore"]) == pytest.approx(np.array([[200.5, 200.5]]), abs=0.01)
    assert len(labels["fixed"]) == 6 and len(labels["ships"]) == 2


def test_export_refuses_a_network_without_a_threshold_and_changes_nothing(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    torch.save({"model": RadarDetector().state_dict()}, tmp_path / "ships.pt")  # as without --val
    (tmp_path / "ships.onnx").write_bytes(b"earlier weights")
    (tmp_path / "ships.json").write_text("earlier description")
    with pytest.raises(SystemExit, match=r"has no threshold.*--val"):
        sentinel1_detector.export(tmp_path / "ships.pt", tmp_path / "ships.onnx")
    assert (tmp_path / "ships.onnx").read_bytes() == b"earlier weights"
    assert (tmp_path / "ships.json").read_text() == "earlier description"
    assert sorted(f.name for f in tmp_path.iterdir()) == ["ships.json", "ships.onnx", "ships.pt"]


def test_the_exported_network_takes_backscatter_in_db(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = RadarDetector().eval()
    torch.save({"model": model.state_dict(), "threshold": 0.2}, tmp_path / "ships.pt")
    sentinel1_detector.export(tmp_path / "ships.pt", tmp_path / "ships.onnx")
    description = json.loads((tmp_path / "ships.json").read_text())
    assert description["kind"] == "radar-detector" and description["threshold"] == 0.2
    # None of the exporter's notes, which name this computer's files.
    exported = (tmp_path / "ships.onnx").read_bytes()
    assert str(Path(radar.__file__).parent).encode() not in exported
    assert b"stack_trace" not in exported
    # What the evaluation computes from the same scene, no data included.
    db = np.random.default_rng(0).normal(-22, 4, (2, 72, 104)).astype(np.float32)
    db[:, 10:20, 10:20] = np.nan
    expected = predict(model, radar.scale(*db).astype(np.float32), torch.device("cpu")).numpy()
    session = ort.InferenceSession(tmp_path / "ships.onnx", providers=["CPUExecutionProvider"])
    (got,) = session.run(["ships"], {"backscatter": db[None]})
    assert got.shape == (1, 4, 36, 52)
    assert got[0, 0] == pytest.approx(1 / (1 + np.exp(-expected[0])), abs=1e-3)
    assert got[0, 1:3] == pytest.approx(expected[1:3], abs=1e-2)
    assert got[0, 3] == pytest.approx(np.exp(expected[3]), rel=1e-2)


def test_doubtful_spots_and_long_ships_can_count_less_strictly():
    sea = np.ones((128, 128), bool)
    ships, lengths = np.array([[40.5, 40.5], [90.5, 90.5]]), np.array([20.0, 180.0])
    points = np.array([[20.5, 100.5], [100.5, 20.5]])
    heat, weight, *_ = targets(
        ships, lengths, points, sea, doubt=np.array([0.25, 0.0]), spread=1 / 3
    )
    assert weight[10, 50] == 0.25
    assert weight[50, 10] == 0
    assert heat[20, 22] == pytest.approx(np.exp(-2))  # a short ship's stays one cell wide
    assert heat[45, 48] == pytest.approx(np.exp(-0.5))  # 9 cells long: 3 wide

"""The 8-bit detectors: what they are calibrated on, what stays in 32 bits, their
descriptions, how a ship detector's file is run over prepared scenes, and the timing of a
tile."""

import json

import numpy as np
import onnx
import pytest
import torch
from PIL import Image

from groundtruth.detector import (
    DetectorConfig,
    DetectorResult,
    PlaneDetector,
    is_val_location,
    save_detector,
)
from groundtruth.export import export_detector
from groundtruth.scenes import Scene
from scanner import Detector
from small_models import (
    calibration_crops,
    quantize,
    run_tiled,
    ship_peaks,
    ship_results,
    ship_tiles,
    shrink,
    shrink_ships,
    tile_input,
    time_model,
)

SIDE = 512  # a tile with its margins


def _picture(rng, side=SIDE + 40):
    """Blocks of color with a few bright bars, so that the network's layers see a range."""
    small = rng.integers(0, 200, (side // 8 + 1, side // 8 + 1, 3), dtype=np.uint8)
    image = np.kron(small, np.ones((8, 8, 1), np.uint8))[:side, :side]
    for _ in range(8):
        y, x = rng.integers(0, side - 16, 2)
        image[y : y + 4, x : x + 14] = 245
    return image


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """An untrained detector with its scores spread out, exported as a trained one is."""
    torch.manual_seed(0)
    model = PlaneDetector(pretrained=False).eval()
    with torch.no_grad():
        model.head[-1].weight[0] *= 10
        model.head[-1].bias[0] = 0
    result = DetectorResult(DetectorConfig(), model.state_dict(), 0.5, {"recall": 0.0})
    folder = tmp_path_factory.mktemp("detector")
    checkpoint = save_detector(result, folder / "plane_detector.pt", ("rareplanes",))
    return export_detector(checkpoint, folder / "plane_detector.onnx", log=lambda _: None)[0]


def test_crops_are_tiles_in_0_to_1_and_the_first_holds_a_plane():
    rng = np.random.default_rng(0)
    image = np.zeros((700, 900, 3), np.uint8)
    image[600:620, 800:830] = 255  # the plane, in a corner no crop reaches by chance alone
    scene = Scene("a", "A", "train", image, np.array([[800.0, 600, 830, 620]]), np.array([30.0]))
    small = Scene("b", "B", "train", np.zeros((300, 900, 3), np.uint8), np.zeros((0, 4)), [])
    crops = calibration_crops([small, scene], SIDE, 3, rng)
    assert len(crops) == 3  # none of the scene smaller than a tile
    assert all(c.shape == (1, 3, SIDE, SIDE) and c.dtype == np.float32 for c in crops)
    assert crops[0].max() == 1.0 and min(c.min() for c in crops) == 0.0


def test_all_but_the_last_layer_compute_in_8_bits(exported, tmp_path):
    rng = np.random.default_rng(1)
    crops = [
        _picture(rng, SIDE).transpose(2, 0, 1)[None].astype(np.float32) / 255 for _ in range(4)
    ]
    target = tmp_path / "deep" / "plane_detector_8bit.onnx"
    quantize(exported, target, crops)
    assert target.stat().st_size < exported.stat().st_size / 3
    assert b"site-packages" not in target.read_bytes()  # none of this computer's paths

    graph = onnx.load(str(target)).graph
    made_by = {name: node for node in graph.node for name in node.output}
    convolutions = [n for n in graph.node if n.op_type == "Conv"]
    weights_8_bit = [made_by.get(n.input[1]) is not None for n in convolutions]
    # Every convolution's weights are stored in 8 bits and unpacked, but the last one's.
    assert weights_8_bit == [True] * (len(convolutions) - 1) + [False]
    assert all(made_by[n.input[1]].op_type == "DequantizeLinear" for n in convolutions[:-1])

    target.with_suffix(".json").write_text(exported.with_suffix(".json").read_text())
    scene = _picture(rng)
    before, after = Detector(exported).cells(scene)[0], Detector(target).cells(scene)[0]
    assert len(np.unique(after)) > 5000  # scores are not on a grid of 256 steps
    assert np.corrcoef(before.ravel(), after.ravel())[0, 1] > 0.9


def _scene_set(root, rng):
    """Two training airports, one of them held back, with one marked spot each."""
    names = (f"AP{i}" for i in range(1000))
    val = next(n for n in names if is_val_location(n, DetectorConfig().val_share))
    train = next(n for n in names if not is_val_location(n, DetectorConfig().val_share))
    (root / "train").mkdir(parents=True)
    for location in (val, train):
        record = {
            "image_id": location,
            "location": location,
            "split": "train",
            "planes": [{"box": [100, 100, 114, 110], "length_m": 30.0}],
        }
        (root / "train" / f"{location}.json").write_text(json.dumps(record))
        Image.fromarray(_picture(rng)).save(root / "train" / f"{location}.png")
    return val, train


def test_shrink_writes_a_model_the_tools_can_load(exported, tmp_path):
    _scene_set(tmp_path / "scenes", np.random.default_rng(2))
    lines = []
    target = tmp_path / "out" / "small.onnx"
    shrink(exported, target, [tmp_path / "scenes"], per_scene=2, log=lines.append)
    assert lines[0].startswith("2 crops of 1 training scenes")  # none of the held-back one

    meta = json.loads(target.with_suffix(".json").read_text())
    first = json.loads(exported.with_suffix(".json").read_text())
    assert meta["eight_bit"]["calibration_crops"] == 2
    assert len(meta["eight_bit"]["from_sha256"]) == 64
    assert set(meta["validation"]) == {"recall", "precision", "average_precision"}
    assert 0.05 <= meta["threshold"] <= 1.0
    for key in ("kind", "tile_size", "margin", "stride", "input", "output", "credits"):
        assert meta[key] == first[key]
    assert Detector(target).threshold == meta["threshold"]


def test_shrink_needs_scenes_to_calibrate_and_to_pick_the_threshold(exported, tmp_path):
    rng = np.random.default_rng(3)
    val, train = _scene_set(tmp_path / "scenes", rng)
    (tmp_path / "scenes" / "train" / f"{val}.json").unlink()
    with pytest.raises(SystemExit, match="held back"):
        shrink(exported, tmp_path / "small.onnx", [tmp_path / "scenes"], log=lambda _: None)
    Image.fromarray(_picture(rng, 200)).save(tmp_path / "scenes" / "train" / f"{train}.png")
    with pytest.raises(SystemExit, match="as large as a tile"):
        shrink(exported, tmp_path / "small.onnx", [tmp_path / "scenes"], log=lambda _: None)


def test_a_tile_is_timed_with_the_area_it_covers(exported):
    timed = time_model(exported, runs=1, threads=1)
    assert timed["tile_km2"] == pytest.approx((448 * 3 / 1000) ** 2)
    assert timed["tile_seconds"] > 0
    assert timed["km2_per_second"] == pytest.approx(timed["tile_km2"] / timed["tile_seconds"])
    assert timed["megabytes"] == pytest.approx(exported.stat().st_size / 1e6)

    radar = {"tile_size": 1024, "margin": 64, "input": {"name": "b", "channels": ["VV", "VH"]}}
    radar["input"]["unit"] = "dB"
    name, tile = tile_input(radar, np.random.default_rng(0))
    assert name == "b" and tile.shape == (1, 2, 1152, 1152)
    assert tile.min() >= -30 and tile.max() <= 0


# --- ship detectors ----------------------------------------------------------------------

TILING = {"tile_size": 128, "margin": 64}  # small tiles, so that small scenes have several


def _ship_model(folder, kind, bias=0.0):
    """An untrained ship detector with its scores spread out around ``bias``, exported as a
    trained one is, with a description that cuts small tiles; returns the network, the
    model file and its description."""
    sentinel1_detector = pytest.importorskip("sentinel1_detector")
    from groundtruth.radar import RadarDetector

    about = sentinel1_detector.ABOUT
    if kind == "optical":
        about = pytest.importorskip("sentinel2_detector").ABOUT
    torch.manual_seed(0)
    model = RadarDetector(bands=len(about["input"]["channels"])).eval()
    with torch.no_grad():
        model.head[-1].weight[0] *= 30
        model.head[-1].bias[0] = bias
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "threshold": 0.5}, folder / "ships.pt")
    sentinel1_detector.export(folder / "ships.pt", folder / "ships.onnx", about)
    meta = json.loads((folder / "ships.json").read_text()) | TILING
    (folder / "ships.json").write_text(json.dumps(meta))
    return model, folder / "ships.onnx", meta


def _prepared(folder, rng, bands, shape=(300, 280), ships=((150.5, 140.5),), km2=None):
    """A scene as a ship detector's training script prepares it: sea with a few bright
    bars, none of them a reporting ship but those at ``ships``. With ``km2``, its labels
    give that much open sea."""
    folder.mkdir(parents=True)
    image = rng.normal(0, 0.3, (bands, *shape)).astype(np.float16)
    for _ in range(12):
        y, x = rng.integers(0, shape[0] - 4), rng.integers(0, shape[1] - 12)
        image[:, y : y + 3, x : x + 10] = 3
    for row, col in ships:
        image[:, int(row) - 1 : int(row) + 2, int(col) - 5 : int(col) + 5] = 4
    sea = np.ones(shape, np.uint8)
    sea[:, :20] = 0  # land in the west
    image[:, :, :8] = -5  # and no data beyond it
    np.save(folder / "input.npy", image)
    np.save(folder / "sea.npy", sea)
    labels = {
        "scene": folder.name,
        "open_sea_km2": km2 or float(sea.sum()) / 1e4,
        "ships": [[*place, 120.0, "spot"] for place in ships],
        "ignore": [],
        "ais": [[*place, 120.0] for place in ships],
    }
    (folder / "labels.json").write_text(json.dumps(labels))
    return image


@pytest.mark.parametrize("kind", ["radar", "optical"])
def test_a_ship_model_file_scans_a_prepared_scene_as_the_network_does(tmp_path, kind):
    import onnxruntime as ort

    from groundtruth.radar import decode, predict

    model, path, meta = _ship_model(tmp_path, kind)
    assert (meta["input"].get("unit") == "dB") == (kind == "radar")
    bands = len(meta["input"]["channels"])
    image = _prepared(tmp_path / "scenes" / "a", np.random.default_rng(0), bands)
    expected = predict(model, image.astype(np.float32), torch.device("cpu"), tile=128, margin=64)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = run_tiled(session, image, meta)
    assert got.shape == (4, 150, 140)
    assert got[0] == pytest.approx(torch.sigmoid(expected[0]).numpy(), abs=1e-3)
    assert got[1:3] == pytest.approx(expected[1:3].numpy(), abs=1e-2)
    assert got[3] == pytest.approx(expected[3].exp().numpy(), rel=1e-2)
    assert np.ptp(got[0]) > 0.5  # the scores are spread, so the comparison means something

    # Peaks are read from the file's output as from the network's.
    final = torch.cat([torch.sigmoid(expected[:1]), expected[1:3], expected[3:].exp()])
    centres, lengths, scores = ship_peaks(final.numpy(), 0.3, meta["stride"])
    want = decode(expected, 0.3)
    assert len(scores) > 3 and np.all(np.diff(scores) <= 0)
    for mine, theirs in zip((centres, lengths, scores), want, strict=True):
        assert mine == pytest.approx(theirs, rel=1e-5)

    # And the detections on land are left out.
    from small_models import prepared_scenes

    (result,) = ship_results(path, prepared_scenes(tmp_path / "scenes"))
    assert result["name"] == "a" and len(result["ais"]) == 1
    assert len(result["scores"]) and result["centres"][:, 1].min() >= 20
    assert result["open_sea_km2"] == pytest.approx(300 * 260 / 1e4)


def test_ship_tiles_are_cut_around_ships_and_on_the_sea():
    rng = np.random.default_rng(0)
    side = 256
    image = np.zeros((2, 600, 700), np.float16)
    image[:, 500, 650] = 1.5  # the ship, in a corner
    sea = np.zeros((600, 700), np.uint8)
    sea[:150, :150] = 1  # the open sea, in the opposite one
    image[:, :150, :150] = 0.25
    scene = {"image": image, "sea": sea, "ships": np.array([[500.5, 650.5]])}
    small = {"image": np.zeros((2, 200, 700), np.float16), "sea": sea[:200], "ships": []}
    optical = TILING | {"input": {"channels": ["a", "b"]}}
    tiles = ship_tiles([small, scene], optical, 8, rng)
    assert len(tiles) == 8  # none of the scene smaller than a tile
    assert all(t.shape == (1, 2, side, side) and t.dtype == np.float32 for t in tiles)
    # Every other one holds the ship, and the rest lie around a place on the open sea.
    assert [float(t.max()) for t in tiles] == [1.5, 0.25] * 4

    # A radar model takes dB: the scaled values around each band's usual sea.
    radar = TILING | {"input": {"channels": ["VV", "VH"], "unit": "dB"}}
    (tile, *_) = ship_tiles([scene], radar, 1, rng)
    assert tile[0, :, 0, 0].tolist() == [-20.0, -27.0]
    assert tile[0].max(axis=(1, 2)).tolist() == [-5.0, -12.0]


def test_shrink_ships_picks_the_threshold_by_the_first_ones_rule(tmp_path):
    pytest.importorskip("scipy")  # pairs detections with ships
    sentinel1_detector = pytest.importorskip("sentinel1_detector")
    from small_models import prepared_scenes

    _, source, meta = _ship_model(tmp_path, "optical")
    rng = np.random.default_rng(1)
    for part in ("train", "val"):
        for name in "ab":  # with sea enough for the rule to allow some detections off a ship
            _prepared(tmp_path / part / name, rng, 4, km2=6000.0)
    out = tmp_path / "out" / "small.onnx"
    with pytest.raises(SystemExit, match="not the scenes that one was picked on"):
        shrink_ships(source, out, tmp_path / "train", tmp_path / "val", log=lambda _: None)
    assert not out.exists()

    # With the threshold these validation scenes give the 32-bit model, it goes through.
    val = prepared_scenes(tmp_path / "val")
    before = ship_results(source, val)
    first = sentinel1_detector.pick_threshold(before, 40.0)  # the Sentinel-2 detector's rate
    assert first != sentinel1_detector.pick_threshold(before, 10.7)  # not the radar one's
    source.with_suffix(".json").write_text(json.dumps(meta | {"threshold": first}))
    lines = []
    shrink_ships(source, out, tmp_path / "train", tmp_path / "val", per_scene=2, log=lines.append)
    assert lines[0].startswith("4 tiles of 2 training scenes")
    assert lines[1].startswith(f"32-bit, 2 validation scenes, threshold {first:.2f}: found ")
    assert lines[2].startswith("8-bit, 2 validation scenes, threshold ")
    assert out.stat().st_size < source.stat().st_size / 3

    small = json.loads(out.with_suffix(".json").read_text())
    after = ship_results(out, val)
    assert small["threshold"] == sentinel1_detector.pick_threshold(after, 40.0)
    at = sentinel1_detector.at_threshold(after, small["threshold"])
    assert small["validation"]["found"] == at["found"] and small["validation"]["ships"] == 2
    assert at["unmatched_per_1000_km2"] <= 40.0
    assert small["eight_bit"]["calibration_tiles"] == 4
    assert len(small["eight_bit"]["from_sha256"]) == 64
    for key in ("kind", "tile_size", "margin", "stride", "input", "output", "credits"):
        assert small[key] == meta[key]

    graph = onnx.load(str(out)).graph
    made_by = {name: node for node in graph.node for name in node.output}
    convolutions = [n for n in graph.node if n.op_type == "Conv"]
    assert [made_by.get(n.input[1]) is not None for n in convolutions] == [True] * 14 + [False]


def test_the_8_bit_ship_detector_gets_its_own_threshold(tmp_path, monkeypatch):
    pytest.importorskip("scipy")  # pairs detections with ships
    sentinel1_detector = pytest.importorskip("sentinel1_detector")
    import shutil

    import small_models

    _, source, meta = _ship_model(tmp_path / "first", "radar")
    _, lower, _ = _ship_model(tmp_path / "lower", "radar", bias=-2.0)  # stands for the 8-bit one
    rng = np.random.default_rng(2)
    for part in ("train", "val"):
        _prepared(tmp_path / part / "a", rng, 2, km2=1000.0)
    val = small_models.prepared_scenes(tmp_path / "val")
    first = sentinel1_detector.pick_threshold(ship_results(source, val), 10.7)
    own = sentinel1_detector.pick_threshold(ship_results(lower, val), 10.7)
    assert own < first
    source.with_suffix(".json").write_text(json.dumps(meta | {"threshold": first}))
    monkeypatch.setattr(
        small_models, "quantize", lambda _, target, tiles: shutil.copy(lower, target)
    )
    out = tmp_path / "small.onnx"
    shrink_ships(source, out, tmp_path / "train", tmp_path / "val", log=lambda _: None)
    assert json.loads(out.with_suffix(".json").read_text())["threshold"] == own


def test_shrink_ships_needs_a_ship_detector_and_its_scenes(exported, tmp_path):
    pytest.importorskip("sentinel1_detector")
    with pytest.raises(SystemExit, match="is no ship detector"):
        shrink_ships(exported, tmp_path / "small.onnx", tmp_path, tmp_path)
    _, source, _ = _ship_model(tmp_path, "radar")
    (tmp_path / "train").mkdir()
    _prepared(tmp_path / "val" / "a", np.random.default_rng(0), 2)
    with pytest.raises(SystemExit, match="as large as a tile"):
        shrink_ships(source, tmp_path / "small.onnx", tmp_path / "train", tmp_path / "val")
    with pytest.raises(SystemExit, match="to pick the threshold on"):
        shrink_ships(source, tmp_path / "small.onnx", tmp_path / "val", tmp_path / "train")

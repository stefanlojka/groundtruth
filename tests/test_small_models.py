"""The 8-bit plane detector: what it is calibrated on, what stays in 32 bits, its
description, and the timing of a tile."""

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
from small_models import calibration_crops, quantize, shrink, tile_input, time_model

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

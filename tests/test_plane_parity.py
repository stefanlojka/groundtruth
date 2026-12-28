"""`groundtruth planes` finds in a scene what the Python code the detector is trained and
measured with finds: the exported network, the tiles and the reading of its peaks."""

import json
import subprocess
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from groundtruth.detector import (
    DetectorConfig,
    DetectorResult,
    PlaneDetector,
    decode,
    load_detector,
    predict_scene,
    save_detector,
)
from groundtruth.export import DETECTOR_CREDITS, export_detector


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """An untrained detector, saved and exported as a trained one is."""
    torch.manual_seed(0)
    model = PlaneDetector(pretrained=False).eval()
    # It starts by scoring every cell 0.01, give or take a hair. Spread its scores out
    # around a half, so that peaks stand clear of their neighbors.
    with torch.no_grad():
        model.head[-1].weight[0] *= 10
        model.head[-1].bias[0] = 0
    result = DetectorResult(DetectorConfig(), model.state_dict(), 0.5, {"recall": 0.0})
    folder = tmp_path_factory.mktemp("detector")
    checkpoint = save_detector(result, folder / "plane_detector.pt", ("rareplanes", "earthview"))
    onnx_path, sidecar_path = export_detector(checkpoint, folder / "plane_detector.onnx")
    return checkpoint, onnx_path, sidecar_path


def test_the_export_describes_the_network_and_credits_its_data(exported, tmp_path):
    checkpoint, onnx_path, sidecar_path = exported
    about = json.loads(sidecar_path.read_text())
    assert (about["kind"], about["label"], about["threshold"]) == ("plane-detector", "plane", 0.5)
    # A tile of 448 pixels with 32 around it is the 512 that `predict_scene` cuts.
    assert (about["tile_size"], about["margin"], about["stride"]) == (448, 32, 2)
    assert about["credits"] == [DETECTOR_CREDITS["rareplanes"], DETECTOR_CREDITS["earthview"]]
    assert b"site-packages" not in onnx_path.read_bytes()  # none of the exporter's notes

    # A checkpoint that doesn't say what it learned from is exported only once told.
    saved = torch.load(checkpoint, weights_only=True)
    old = tmp_path / "old.pt"
    torch.save({k: v for k, v in saved.items() if k != "trained_on"}, old)
    with pytest.raises(ValueError, match="doesn't say what it was trained on"):
        export_detector(old, tmp_path / "old.onnx")
    with pytest.raises(ValueError, match="no credit known for moon"):
        export_detector(old, tmp_path / "old.onnx", ["moon"])
    assert not list(tmp_path.glob("old.onnx*"))


def test_rust_finds_what_python_finds(exported, rust_binary, tmp_path):
    checkpoint, onnx_path, _ = exported
    rng = np.random.default_rng(0)
    height, width = 531, 467  # two tiles each way, and no multiple of a cell
    image = rng.integers(0, 256, (height // 9 + 1, width // 9 + 1, 3), dtype=np.uint8)
    image = np.kron(image, np.ones((9, 9, 1), np.uint8))[:height, :width]  # blocks, not noise
    scene = tmp_path / "scene.png"
    Image.fromarray(image).save(scene)

    model, saved = load_detector(checkpoint)
    assert asdict(DetectorConfig()) == saved["config"]
    output = predict_scene(model, image, torch.device("cpu"))
    heat = output[0].sigmoid()
    assert heat.shape == (266, 234)  # the last row and column of pixels begin cells too
    threshold, close = float(heat.median()), 1e-4

    def planes(peaks: torch.Tensor) -> np.ndarray:
        """Centre x and y, box width and height, and score of each cell marked, as `decode`
        reads them."""
        rows, cols = torch.nonzero(peaks, as_tuple=True)
        x, y = cols + output[1, rows, cols], rows + output[2, rows, cols]
        box = output[3:5, rows, cols].exp()
        return torch.stack([x * 2, y * 2, *box, heat[rows, cols]], 1).numpy()

    def nearest(places: np.ndarray, among: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        apart = np.hypot(*(places[:, None, :2] - among[None, :, :2]).transpose(2, 0, 1))
        return apart.argmin(1), apart.min(1)

    # A cell's best neighbor. A peak is clear if neither the threshold nor a neighbor is
    # within rounding of its score, and possible if either may be just under it.
    around = F.unfold(F.pad(heat[None, None], (1, 1, 1, 1)), 3)[0].sort(0).values
    rival = torch.where(around[8] == heat.flatten(), around[7], around[8]).reshape(heat.shape)
    clear = planes((heat >= threshold + close) & (heat > rival + close))
    possible = planes((heat >= threshold - close) & (heat >= rival - close))
    assert len(clear) > 500
    assert clear[:, 0].max() > width - 2 and clear[:, 1].max() > height - 2
    # `decode` reads the clear peaks so, among the others it finds.
    centres, sizes, scores = decode(output, threshold)
    decoded = np.concatenate([centres, sizes, scores[:, None]], 1)
    same, apart = nearest(clear, decoded)
    assert apart.max() < 1e-6 and clear == pytest.approx(decoded[same])

    command = [rust_binary, "planes", "-m", onnx_path, scene, "--json"]
    command += ["--threshold", repr(threshold)]
    out = subprocess.run(command, check=True, capture_output=True, text=True)
    found = json.loads(out.stdout)["detections"]
    found = np.array([[d["x"], d["y"], d["width"], d["height"], d["score"]] for d in found])
    # Rust finds every clear peak, and nothing but peaks, each as Python reads it.
    assert nearest(clear, found)[1].max() < 1e-3
    same, apart = nearest(found, possible)
    assert apart.max() < 1e-3
    assert found[:, 4] == pytest.approx(possible[same, 4], abs=close)
    assert found[:, 2:4] == pytest.approx(possible[same, 2:4], rel=1e-3)
    assert abs(len(found) - len(decoded)) < 20

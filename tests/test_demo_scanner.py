"""The web demo's scanners against the Rust runtime.

demo/scanner.py (NumPy, used to precompute window scores) is checked against the Rust CLI,
and demo/detect.js (the browser's detection step) against demo/scanner.py.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scanner import (
    Detection,
    Model,
    axis_origins,
    detect,
    non_max_suppression,
    scan,
    score_windows,
)

TESTS = Path(__file__).resolve().parent
FIXTURE = TESTS.parent / "crates/groundtruth/tests/fixtures"
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def brightness() -> Model:
    """A model that scores an 8x8 tile by its mean brightness, threshold 0.5."""
    return Model(FIXTURE / "brightness.onnx")


def _scene() -> np.ndarray:
    """Dark noise with bright patches of different sizes and strengths.

    Some patches overlap; a uniform bar gives several windows the same score, so merging
    must break ties by scan order; and a patch in the corner is found only by the window
    placed flush with the right and bottom edges.
    """
    rng = np.random.default_rng(7)
    scene = rng.integers(0, 90, size=(61, 75, 3), dtype=np.uint8)
    for x, y, w, h, value in [(5, 4, 9, 9, 250), (12, 9, 6, 6, 200), (40, 30, 14, 5, 230),
                              (20, 20, 12, 8, 255), (67, 53, 8, 8, 240),
                              (30, 45, 3, 3, 255)]:  # fmt: skip
        scene[y : y + h, x : x + w] = value
    return scene


@pytest.mark.parametrize(
    ("length", "size", "stride", "expected"),
    [(40, 20, 10, [0, 10, 20]), (45, 20, 10, [0, 10, 20, 25]), (20, 20, 5, [0]), (19, 20, 5, [])],
)
def test_axis_origins_match_the_rust_runtime(length, size, stride, expected):
    assert axis_origins(length, size, stride) == expected


def test_nms_keeps_the_best_of_each_cluster_and_breaks_ties_by_scan_order():
    def det(x, y, score):
        return Detection("plane", x, y, 20, score)

    kept = non_max_suppression(
        [det(0, 0, 0.7), det(5, 0, 0.9), det(2, 3, 0.8), det(100, 100, 0.6), det(90, 100, 0.6)],
        0.2,
    )
    assert [(d.x, d.score) for d in kept] == [(5, 0.9), (100, 0.6)]


def test_scan_finds_a_bright_square(brightness):
    scene = np.zeros((32, 32, 3), dtype=np.uint8)
    scene[8:16, 12:20] = 255

    found = scan(brightness, scene, stride=2)

    assert [(d.label, d.x, d.y, d.size) for d in found] == [("bright", 12, 8, 8)]


def test_scan_rejects_a_scene_smaller_than_a_tile(brightness):
    with pytest.raises(ValueError, match="at least 8x8"):
        scan(brightness, np.zeros((7, 30, 3), dtype=np.uint8))


@pytest.mark.parametrize("stride", [1, 3, 5])
def test_scan_matches_the_rust_cli(tmp_path, rust_binary, brightness, stride):
    scene = _scene()
    scene_path = tmp_path / "scene.png"
    Image.fromarray(scene).save(scene_path)
    proc = subprocess.run(
        [str(rust_binary), "scan", "-m", str(FIXTURE / "brightness.onnx"), str(scene_path),
         "--stride", str(stride), "--device", "cpu", "--json"],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    expected = json.loads(proc.stdout)["detections"]

    found = scan(brightness, scene, stride=stride)

    assert len(found) > 1, "the scene should give several detections to compare"
    assert [(d.label, d.x, d.y, d.size) for d in found] == [
        (e["label"], e["x"], e["y"], e["size"]) for e in expected
    ]
    np.testing.assert_allclose([d.score for d in found], [e["score"] for e in expected], atol=1e-6)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
@pytest.mark.parametrize("stride", [1, 3, 5])
def test_browser_detection_matches_the_python_scanner(tmp_path, brightness, stride):
    scene = _scene()
    xs, ys, scores = score_windows(brightness, scene, stride)
    scores_path = tmp_path / "scores.bin"
    scores.astype("<f4").tofile(scores_path)  # the format the web page loads
    # Just above a real score, but equal to it once rounded to float32: the window counts
    # only if the comparison rounds the threshold the way the Rust runtime does.
    middle = float(np.sort(scores, axis=None)[scores.size // 2])
    thresholds = [brightness.threshold, 0.3, 0.71, middle + 1e-9]
    runs = [{"threshold": t, "iou": i} for t in thresholds for i in (0.0, 0.2, 0.5)]
    case = {"scores_path": str(scores_path), "width": scene.shape[1], "height": scene.shape[0],
            "size": brightness.tile_size, "stride": stride, "label": brightness.label,
            "runs": runs}  # fmt: skip
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case))

    proc = subprocess.run(
        [NODE, str(TESTS / "js" / "detect_cli.mjs"), str(case_path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    result = json.loads(proc.stdout)

    assert (result["xs"], result["ys"]) == (xs, ys)
    for run, got in zip(runs, result["detections"], strict=True):
        expected = detect(xs, ys, scores, brightness.tile_size, brightness.label,
                          run["threshold"], run["iou"])  # fmt: skip
        assert [(d["label"], d["x"], d["y"], d["size"], d["score"]) for d in got] == [
            (d.label, d.x, d.y, d.size, d.score) for d in expected
        ], run
    assert any(result["detections"]), "the cases should produce detections to compare"

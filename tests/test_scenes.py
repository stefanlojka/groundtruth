import json

import numpy as np
import pytest
from PIL import Image

from groundtruth.scenes import (
    MATCH_RADIUS_PX,
    Scene,
    classifier_tiles,
    load_scene,
    match,
    summarize,
)


def scene_with(planes: list[tuple[float, float, float]], size: int = 200, seed: int = 0) -> Scene:
    """A noise scene with square planes of the given centre x, y and length (m, at 3 m/px)."""
    rng = np.random.default_rng(seed)
    image = rng.integers(40, 200, (size, size, 3), dtype=np.uint8)
    boxes = []
    for cx, cy, length in planes:
        half = length / 3 / 2
        boxes.append((cx - half, cy - half, cx + half, cy + half))
    boxes = np.array(boxes, np.float64).reshape(-1, 4)
    lengths = np.array([p[2] for p in planes], np.float64)
    return Scene("s", "1", "test", image, boxes, lengths)


def test_a_detection_finds_the_plane_it_lands_on():
    scene = scene_with([(50, 50, 40), (150, 150, 40)])
    result = match([[52, 47]], [0.9], scene)
    assert result.found.tolist() == [True]
    assert result.targets == 2
    assert result.missed == [1]


def test_each_plane_is_found_once():
    scene = scene_with([(50, 50, 40)])
    # Both are near the plane; the better one finds it, the other is a false positive.
    result = match([[55, 50], [50, 52]], [0.6, 0.9], scene)
    assert result.found.tolist() == [False, True]
    assert result.ignored.tolist() == [False, False]


def test_two_planes_side_by_side_need_two_detections():
    scene = scene_with([(50, 50, 40), (62, 50, 40)])
    assert match([[56, 50]], [0.9], scene).found.sum() == 1
    assert match([[50, 50], [62, 50]], [0.9, 0.8], scene).found.sum() == 2


def test_a_detection_on_a_small_plane_is_neither_right_nor_wrong():
    scene = scene_with([(50, 50, 12), (150, 150, 40)])
    result = match([[50, 51], [100, 100]], [0.9, 0.8], scene)
    assert result.found.tolist() == [False, False]
    assert result.ignored.tolist() == [True, False]
    assert result.targets == 1


def test_reach_grows_with_the_plane():
    big = scene_with([(100, 100, 75)])  # 25 px across: reach 12.5 px
    off = MATCH_RADIUS_PX + 2
    assert match([[100 + off, 100]], [0.9], big).found.tolist() == [True]
    small = scene_with([(100, 100, 30)])
    assert match([[100 + off, 100]], [0.9], small).found.tolist() == [False]


def test_summary_counts_and_average_precision():
    scene = scene_with([(50, 50, 40), (150, 150, 40), (100, 30, 40)])
    result = match([[50, 50], [100, 100], [150, 150]], [0.9, 0.8, 0.7], scene)
    summary = summarize([result], 0.75)
    assert (summary.targets, summary.found, summary.false_positives) == (3, 1, 1)
    # Precision 1/1 at the first plane, 2/3 at the second; the third is never found.
    assert summary.average_precision == pytest.approx((1 + 2 / 3) / 3)


def test_ignored_detections_leave_the_summary_alone():
    scene = scene_with([(50, 50, 40), (150, 150, 12)])
    with_small = match([[150, 150], [50, 50]], [0.95, 0.9], scene)
    alone = match([[50, 50]], [0.9], scene)
    assert summarize([with_small], 0.5) == summarize([alone], 0.5)


def test_load_scene_reads_the_prepared_files(tmp_path):
    image = np.zeros((30, 40, 3), np.uint8)
    Image.fromarray(image).save(tmp_path / "a.png")
    info = {
        "image_id": "a",
        "location": "7",
        "split": "test",
        "planes": [{"box": [1, 2, 11, 12], "length_m": 30.0, "role": "x"}],
    }
    (tmp_path / "a.json").write_text(json.dumps(info))
    scene = load_scene(tmp_path / "a.json")
    assert scene.image.shape == (30, 40, 3)
    assert scene.centres.tolist() == [[6, 7]]
    assert scene.targets.tolist() == [True]


def test_classifier_tiles_centre_positives_and_keep_negatives_clear():
    planes = [(40, 40, 45), (120, 60, 45), (80, 150, 45), (160, 160, 12)]
    scene = scene_with(planes)
    images, labels = classifier_tiles([scene], 20, seed=1)
    assert labels.sum() == 3
    assert images.shape[1:] == (20, 20, 3)
    # Find where each tile came from, to check where the planes are in it.
    centres = scene.centres
    for tile, label in zip(images, labels, strict=True):
        hits = [
            (x, y)
            for y in range(200 - 19)
            for x in range(200 - 19)
            if np.array_equal(scene.image[y : y + 20, x : x + 20], tile)
        ]
        assert len(hits) == 1
        x, y = hits[0]
        offset = np.abs(centres - (x + 10, y + 10)).max(1)
        if label:
            assert offset[:3].min() <= 2
        else:
            assert offset.min() > 0.3 * 20


def test_classifier_tiles_avoid_blank_ground():
    scene = scene_with([(60, 60, 45)])
    scene.image[:, 100:] = 0
    _, labels = classifier_tiles([scene], 20, seed=0, negatives_per_plane=30)
    images, _ = classifier_tiles([scene], 20, seed=0, negatives_per_plane=30)
    assert all((tile.max(-1) == 0).mean() <= 0.1 for tile in images)
    assert labels.sum() == 1


def test_partial_planes_stay_clear_of_their_neighbors():
    # Planes parked in a row 10 px apart, as at a gate: a tile half a tile off one plane
    # would often be centred on the next.
    planes = [(30 + 10 * i, 100, 30) for i in range(14)]
    scene = scene_with(planes)
    images, labels = classifier_tiles([scene], 20, seed=3)
    negatives = images[labels == 0]
    assert len(negatives) > 0
    for tile in negatives:
        y, x = next(
            (y, x)
            for y in range(200 - 19)
            for x in range(200 - 19)
            if np.array_equal(scene.image[y : y + 20, x : x + 20], tile)
        )
        assert np.abs(scene.centres - (x + 10, y + 10)).max(1).min() > 0.3 * 20


def test_planesnet_scenes_label_the_plane_tiles_cut_from_them(synthetic_planes):
    from evaluate_scenes import planesnet_scenes
    from groundtruth.data import load_tiles, split_for_scene

    tiles = load_tiles("planes", synthetic_planes)
    plane, ground = np.flatnonzero(tiles.labels == 1)[0], np.flatnonzero(tiles.labels == 0)[0]
    scenes_dir = synthetic_planes / "planes" / "scenes"
    scenes_dir.mkdir()
    image = np.full((80, 100, 3), 30, np.uint8)
    image[20:40, 40:60] = tiles.images[plane]
    image[50:70, 10:30] = tiles.images[ground]
    Image.fromarray(image).save(scenes_dir / "scene_1.png")
    # A scene with no plane tile cut from it says nothing about recall: left out.
    Image.fromarray(np.where(image > 100, 30, image).astype(np.uint8)).save(
        scenes_dir / "scene_2.png"
    )

    [scene] = planesnet_scenes(synthetic_planes)
    assert scene.image_id == "scene_1"
    assert scene.split == split_for_scene(tiles.scene_ids[plane])
    np.testing.assert_allclose(scene.boxes, [[44, 24, 56, 36]])  # the tile's middle 12 px
    assert scene.targets.all()

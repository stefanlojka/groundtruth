import numpy as np
import pytest
import torch

from groundtruth.detector import (
    STRIDE,
    decode,
    dihedral,
    focal_loss,
    predict_scene,
    targets,
)


def test_targets_peak_at_each_plane_and_hold_its_box():
    boxes = np.array([[10.0, 20.0, 22.0, 30.0]])  # centre (16, 25), 12 x 10 px
    heat, weight, has_centre, regression = targets(boxes, np.array([True]), 64, 64)
    assert heat.shape == (32, 32)
    row, col = 25 // STRIDE, 16 // STRIDE
    assert heat[row, col] == 1.0
    assert (heat >= 1.0).sum() == 1
    assert has_centre.sum() == 1 and has_centre[row, col]
    assert regression[:, row, col] == pytest.approx([0.0, 0.5, np.log(12), np.log(10)])
    assert weight.min() == 1.0
    assert {heat.dtype, weight.dtype, regression.dtype} == {np.dtype(np.float32)}


def test_small_planes_are_left_out_of_the_loss():
    boxes = np.array([[30.0, 30.0, 34.0, 34.0]])
    heat, weight, has_centre, _ = targets(boxes, np.array([False]), 64, 64)
    assert heat.max() == 0.0
    assert not has_centre.any()
    assert weight[16, 16] == 0.0 and weight[0, 0] == 1.0


def test_a_plane_centred_outside_the_crop_has_no_peak():
    boxes = np.array([[-10.0, 10.0, -2.0, 18.0]])
    heat, _, has_centre, _ = targets(boxes, np.array([True]), 32, 32)
    assert not has_centre.any()
    assert heat.max() < 1.0


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_dihedral_moves_boxes_with_the_pixels(turns, flip):
    image = np.zeros((16, 16, 3), np.uint8)
    image[2:5, 9:14] = 255  # a 5 x 3 block at x 9..14, y 2..5
    box = np.array([[9.0, 2.0, 14.0, 5.0]])
    moved, moved_box = dihedral(image, box, turns, flip)
    x0, y0, x1, y1 = moved_box[0].astype(int)
    lit = moved.max(-1) > 0
    assert lit[y0:y1, x0:x1].all() and lit.sum() == (x1 - x0) * (y1 - y0)


def test_decode_reads_peaks_back_as_planes():
    output = torch.full((5, 16, 16), -10.0)
    output[0, 4, 6] = 3.0  # a plane centred in cell (6, 4)
    output[0, 4, 7] = 1.0  # its shoulder: not a peak
    output[1:3, 4, 6] = torch.tensor([0.25, 0.75])
    output[3:5, 4, 6] = torch.log(torch.tensor([12.0, 8.0]))
    centres, sizes, scores = decode(output, floor=0.05)
    assert len(scores) == 1
    assert centres[0] == pytest.approx([(6 + 0.25) * STRIDE, (4 + 0.75) * STRIDE])
    assert sizes[0] == pytest.approx([12.0, 8.0])
    assert scores[0] == pytest.approx(torch.sigmoid(torch.tensor(3.0)).item())


def test_focal_loss_rewards_peaks_where_planes_are():
    heat = torch.zeros(1, 8, 8)
    heat[0, 3, 3] = 1.0
    weight = torch.ones(1, 8, 8)
    right = torch.full((1, 8, 8), -6.0)
    right[0, 3, 3] = 6.0
    wrong = torch.full((1, 8, 8), -6.0)
    wrong[0, 5, 5] = 6.0
    assert focal_loss(right, heat, weight) < focal_loss(wrong, heat, weight)


class CellMeans(torch.nn.Module):
    """Stands in for the detector: each output cell is the mean of its own 2 x 2 pixels,
    so stitching tiles together must give exactly the single-pass result."""

    def forward(self, images):
        means = torch.nn.functional.avg_pool2d(images, STRIDE)
        return torch.cat([means, means[:, :2]], 1)


@pytest.mark.parametrize("shape", [(136, 200), (97, 61), (20, 300)])
def test_scene_prediction_in_tiles_matches_one_pass(shape):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (*shape, 3), dtype=np.uint8)
    whole = predict_scene(CellMeans(), image, torch.device("cpu"), tile=1024, margin=0)
    tiled = predict_scene(CellMeans(), image, torch.device("cpu"), tile=48, margin=8)
    assert whole.shape == (5, (shape[0] + 1) // 2, (shape[1] + 1) // 2)
    assert torch.equal(whole, tiled)


def test_a_plane_of_unknown_size_marks_a_centre_but_no_box():
    boxes = np.array([[10.0, 10.0, 22.0, 22.0]])
    heat, _, has_centre, regression = targets(
        boxes, np.array([True]), 32, 32, sized=np.array([False])
    )
    assert heat[8, 8] == 1.0 and has_centre[8, 8]
    assert np.isnan(regression[:, 8, 8]).all()
    # The loss leaves the unknown box out instead of turning NaN.
    from groundtruth.detector import detector_loss

    as_batch = [
        torch.from_numpy(a).unsqueeze(0) for a in (heat, np.ones_like(heat), has_centre, regression)
    ]
    _, parts = detector_loss(torch.zeros(1, 5, 16, 16), *as_batch)
    assert parts["size"] == 0.0 and parts["offset"] == 0.0 and np.isfinite(parts["heat"])


def test_planesnet_mosaics_mark_each_plane_tile():
    from groundtruth.detector import CropSampler, DetectorConfig

    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (50, 20, 20, 3), dtype=np.uint8)
    labels = (np.arange(50) % 4 == 0).astype(np.uint8)
    config = DetectorConfig(crop=160, planesnet_share=1.0)
    sampler = CropSampler([], config, rng, (images, labels))
    image, (_, _, has_centre, regression) = sampler.crop()
    assert image.shape == (160, 160, 3)
    # Each 20 px tile is one of the given tiles, so the plane centres can be counted.
    planes = 0
    for r in range(8):
        for c in range(8):
            tile = image[20 * r : 20 * r + 20, 20 * c : 20 * c + 20]
            index = next(
                i
                for i in range(50)
                if any(
                    np.array_equal(np.rot90(np.fliplr(images[i]) if f else images[i], k), tile)
                    for k in range(4)
                    for f in (False, True)
                )
            )
            planes += labels[index]
            if labels[index]:
                assert has_centre[10 * r + 5, 10 * c + 5]
    assert has_centre.sum() == planes
    assert np.isnan(regression[:, has_centre]).all()


def test_pseudo_labels_keep_planes_both_models_find():
    from groundtruth.detector import pseudo_labels

    first = (
        np.array([[50.0, 50], [200, 200], [400, 400], [603, 600]]),
        np.array([0.9, 0.8, 0.3, 0.3]),
        0.5,
    )
    # A plane the second model also finds, 6 px off; one it misses; two each model is unsure
    # of; one only the second model is sure of, where the first is unsure (603, 600).
    second = (np.array([[54.0, 46], [600, 600], [402, 398]]), np.array([0.6, 0.9, 0.2]), 0.4)
    boxes, lengths = pseudo_labels(first, second)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    planes, doubtful = centres[lengths >= 20], centres[lengths < 20]
    np.testing.assert_allclose(planes, [[50, 50], [603, 600]])  # at the first model's centres
    # Doubtful: found by one model only (200), or by both but unsure (400, 402); the
    # second model's echoes of the planes are the planes, not doubts.
    np.testing.assert_allclose(
        sorted(doubtful.tolist()),
        [[200, 200], [400, 400], [402, 398]],
    )
    # A detection well under its threshold is ground, and confirms nothing.
    _, lengths = pseudo_labels(first, second, doubt=0.9)
    assert (lengths >= 20).sum() == 1 and (lengths < 20).sum() == 2


def test_pseudo_labels_without_detections():
    from groundtruth.detector import pseudo_labels

    none = (np.zeros((0, 2)), np.zeros(0), 0.5)
    boxes, lengths = pseudo_labels(none, none)
    assert boxes.shape == (0, 4) and lengths.shape == (0,)
    one = (np.array([[10.0, 10]]), np.array([0.9]), 0.5)
    boxes, lengths = pseudo_labels(one, none)
    assert boxes.shape == (1, 4) and lengths.tolist() == [0.0]


def test_planet_crops_give_centres_but_no_sizes():
    from groundtruth.detector import CropSampler, DetectorConfig
    from groundtruth.scenes import Scene

    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    labeled = Scene("a", "a", "train", image, np.array([[90.0, 90, 110, 110]]), np.array([40.0]))
    planet = Scene("p", "p", "train", image, np.array([[44.0, 44, 56, 56]]), np.array([30.0]))
    config = DetectorConfig(crop=160, planesnet_share=0.0, planet_share=1.0, around_planes=1.0)
    for _ in range(5):
        _, (_, _, has_centre, regression) = CropSampler(
            [labeled], config, rng, None, [planet]
        ).crop()
        assert has_centre.sum() == 1 and np.isnan(regression[:, has_centre]).all()
    config = DetectorConfig(crop=160, planesnet_share=0.0, planet_share=0.0, around_planes=1.0)
    _, (_, _, has_centre, regression) = CropSampler([labeled], config, rng, None, [planet]).crop()
    assert has_centre.sum() == 1 and np.isfinite(regression[:, has_centre]).all()


def test_training_scenes_pool_directories_and_hold_out_whole_airports(tmp_path):
    import json

    from PIL import Image

    from groundtruth.detector import is_val_location, training_scenes

    names = [f"airport{i}" for i in range(40)]
    for root, picked in (("a", names[:25]), ("b", names[20:])):
        (tmp_path / root / "train").mkdir(parents=True)
        for name in picked:
            for day in (1, 2):
                stem = tmp_path / root / "train" / f"{name}_{day}"
                Image.new("RGB", (8, 8)).save(stem.with_suffix(".png"))
                info = {"image_id": f"{root}_{stem.name}", "location": name, "split": "train"}
                planes = [{"box": [1, 1, 7, 7], "length_m": 30.0}]
                stem.with_suffix(".json").write_text(json.dumps({**info, "planes": planes}))
    train, val = training_scenes([tmp_path / "a", tmp_path / "b"], 0.3)
    assert len(train) + len(val) == 90 and train and val
    assert {s.image_id[0] for s in train} == {s.image_id[0] for s in val} == {"a", "b"}
    assert not {s.location for s in train} & {s.location for s in val}
    assert all(is_val_location(s.location, 0.3) for s in val)

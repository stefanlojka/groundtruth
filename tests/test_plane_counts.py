"""Counting planes over several days: only on ground every day shows, and against labels."""

import json

import numpy as np
import pytest
from PIL import Image

from plane_counts import count_day, load_days, on_ground, report, shared_ground

SIDE = 60


def _scene(folder, day, blank=(), planes=(), labeled="", location="HND", transform=(3.0, 0.0)):
    """A grey scene of SIDE pixels; ``blank`` lists (x0, y0, x1, y1) areas it does not cover."""
    folder.mkdir(parents=True, exist_ok=True)
    image = np.full((SIDE, SIDE, 3), 90, np.uint8)
    for x0, y0, x1, y1 in blank:
        image[y0:y1, x0:x1] = 0
    image_id = f"{location}_{day.replace('-', '')}"
    record = {
        "image_id": image_id,
        "location": location,
        "split": "test",
        "epsg": 32654,
        "transform": list(transform),
        "acquired": day,
        "source": [f"{day.replace('-', '')}_010654"],
        "planes": [{"box": list(box), "length_m": m} for box, m in planes],
    }
    if labeled:
        record["labeled"] = labeled
    (folder / f"{image_id}.json").write_text(json.dumps(record))
    Image.fromarray(image).save(folder / f"{image_id}.png")


def test_only_ground_that_every_day_shows_is_shared(tmp_path):
    _scene(tmp_path / "a", "2022-11-12", blank=[(0, 0, 20, SIDE)])
    _scene(tmp_path / "b", "2022-12-08", blank=[(50, 0, SIDE, SIDE)])
    _scene(tmp_path / "b", "2022-12-08", location="DEN")  # another airport is left out
    days = load_days([tmp_path / "b", tmp_path / "a"], "HND")
    assert [d.acquired for d in days] == ["2022-11-12", "2022-12-08"]
    only = load_days([tmp_path / "b", tmp_path / "a"], "HND", without=("2022-11-12",))
    assert [d.acquired for d in only] == ["2022-12-08"]
    assert days[0].times == "01:06"
    ground = shared_ground(days)
    assert ground[:, :20].sum() == 0 and ground[:, 50:].sum() == 0
    assert ground[:, 20:50].all()
    assert on_ground(
        [[19.9, 5], [20.0, 5], [49.9, 5], [50.0, 5], [-1, 5], [30, 99]], ground
    ).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
    ]


def test_a_black_pixel_inside_the_picture_is_ground(tmp_path):
    # A dark pixel can be black in a scene that covers it. Only the black that reaches the
    # scene's edge is ground the capture does not show.
    _scene(tmp_path, "2022-11-12", blank=[(0, 0, 20, SIDE), (40, 30, 42, 31)])
    _scene(tmp_path, "2022-12-08", blank=[(50, 50, 51, 51)])
    ground = shared_ground(load_days([tmp_path], "HND"))
    assert ground[:, :20].sum() == 0
    assert ground[:, 20:].all()
    assert on_ground([[40.5, 30.5], [50.2, 50.9], [19.5, 30.5]], ground).tolist() == [
        True,
        True,
        False,
    ]


def test_scenes_on_different_grids_are_refused(tmp_path):
    _scene(tmp_path, "2022-11-12")
    _scene(tmp_path, "2022-12-08", transform=(3.0, 1.0))
    with pytest.raises(SystemExit, match="not on the same grid"):
        shared_ground(load_days([tmp_path], "HND"))


def test_two_scenes_of_one_day_are_refused(tmp_path):
    _scene(tmp_path / "a", "2022-11-12")
    _scene(tmp_path / "b", "2022-11-12")
    with pytest.raises(SystemExit, match="same day"):
        load_days([tmp_path / "a", tmp_path / "b"], "HND")


def test_a_day_counts_detections_on_shared_ground_at_the_threshold(tmp_path):
    _scene(tmp_path, "2022-11-12", blank=[(0, 0, 20, SIDE)])
    _scene(tmp_path, "2022-12-08")
    days = load_days([tmp_path], "HND")
    ground = shared_ground(days)
    centres = [[10, 10], [30, 10], [40, 40], [45, 20]]  # the first is off the shared ground
    scores = [0.9, 0.8, 0.6, 0.4]  # the last is under the threshold
    row = count_day(days[1], centres, scores, 0.5, ground)
    assert row["count"] == 2 and "planes" not in row
    assert row["day"] == "2022-12-08" and row["covered"] == 1.0
    assert count_day(days[0], centres, scores, 0.5, ground)["covered"] == pytest.approx(
        2 / 3, abs=1e-3
    )


def test_a_labeled_day_is_compared_with_its_labels_on_shared_ground(tmp_path):
    planes = [
        ((26, 6, 34, 14), 30.0),  # found
        ((36, 36, 44, 44), 30.0),  # missed
        ((6, 46, 14, 54), 30.0),  # off the shared ground: not counted
        ((46, 6, 54, 14), 0.0),  # too small to count
    ]
    _scene(tmp_path, "2022-11-12", planes=planes, labeled="by eye")
    _scene(tmp_path, "2022-12-08", blank=[(0, 0, 20, SIDE)])
    days = load_days([tmp_path], "HND")
    ground = shared_ground(days)
    centres = [[30, 10], [50, 10], [30, 50], [10, 50]]  # a plane, the small one, ground, off
    row = count_day(days[0], centres, [0.9, 0.8, 0.7, 0.9], 0.5, ground)
    assert row["count"] == 3
    assert (row["planes"], row["found"], row["missed"]) == (2, 1, 1)
    assert (row["on_small"], row["other"]) == (1, 1)
    text = report([row, count_day(days[1], centres, [0.9, 0.8, 0.7, 0.9], 0.5, ground)], ground)
    assert "1 labeled days: count minus labeled planes +1 to +1" in text
    assert "counts: 3 to 3" in text

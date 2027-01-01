"""The dataset builder: what it copies, what its card counts, and what it refuses to replace."""

import json

import numpy as np
import pytest
from PIL import Image

from build_dataset import MARKER, build


def _scene(root, split, image_id, airport, lengths, blank=0, **more):
    """A grey scene of 40 pixels whose first ``blank`` columns the capture does not cover."""
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    day = image_id.split("_")[1]
    record = {
        "image_id": image_id,
        "location": image_id.split("_")[0],
        "airport": airport,
        "split": split,
        "width": 1667,
        "covered": 0.9,
        "epsg": 32654,
        "transform": [3.0, 0.0],
        "acquired": f"{day[:4]}-{day[4:6]}-{day[6:]}",
        "source": [f"{day}_010654"],
        "planes": [{"box": [0.0, 0.0, 10.0, 10.0], "length_m": m} for m in lengths],
    }
    (folder / f"{image_id}.json").write_text(json.dumps(record | more))
    image = np.full((40, 40, 3), 90, np.uint8)
    image[:, :blank] = 0
    Image.fromarray(image).save(folder / f"{image_id}.png")
    (folder / f"{image_id}.1m.jpg").write_bytes(b"jpg")


def test_copies_the_scenes_and_counts_planes_and_ignored_objects(tmp_path):
    scenes, out = tmp_path / "3m", tmp_path / "out"
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0, 30.0, 0.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0, 0.0, 0.0])
    (scenes / "extra").mkdir()
    (scenes / "extra" / "DEN_20221030.json").write_text("{}")

    numbers = build(scenes, out)

    assert numbers["scenes"] == 2 and numbers["planes"] == 3 and numbers["ignored"] == 3
    assert numbers["test_planes"] == 2 and numbers["train_planes"] == 1
    assert sorted(p.name for p in (out / "test").iterdir()) == [
        "DEN_20221109.1m.jpg",
        "DEN_20221109.json",
        "DEN_20221109.png",
    ]
    assert not (out / "extra").exists()
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "| Denver | `DEN_20221109` | test | 2 | 1 | 90% |" in card
    assert "| Atlanta | `ATL_20221121` | train | 1 | 2 | 90% |" in card
    assert "{" not in card.split("---", 2)[2]


def test_more_days_go_into_their_own_folder_and_out_of_the_counts(tmp_path):
    scenes, out, days = tmp_path / "3m", tmp_path / "out", tmp_path / "series"
    _scene(scenes, "test", "HND_20221112", "Tokyo Haneda", [30.0, 0.0])
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0])
    # A checked day that lacks a quarter of the scene, a day under cloud that lacks half of
    # it, a day with nothing said about it, and a day of a second airport.
    _scene(days, "test", "HND_20221215", "Tokyo Haneda", [30.0, 30.0, 0.0], 10, labeled="checked")
    _scene(days, "test", "HND_20220815", "Tokyo Haneda", [], 20, cloud="haze over the aprons")
    _scene(days, "test", "HND_20221229", "Tokyo Haneda", [])
    _scene(days, "test", "DEN_20221024", "Denver", [])

    numbers = build(scenes, out, days / "test")

    assert numbers["scenes"] == 3 and numbers["planes"] == 3 and numbers["ignored"] == 1
    assert len(list((out / "days").iterdir())) == 12
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "holds 4 more days of Denver (1) and Tokyo Haneda (3)" in card
    # The check covers the ground the test scene and the days without cloud show: the
    # cloudy day's missing half takes nothing from it.
    assert (
        "| Tokyo Haneda | `HND_20221215` | 2022-12-15 | 90% "
        "| checked detections on 75% of the scene: 2 planes, 1 ignored |"
    ) in card
    assert (
        "| Tokyo Haneda | `HND_20220815` | 2022-08-15 | 90% | none; haze over the aprons |" in card
    )
    assert "| Tokyo Haneda | `HND_20221229` | 2022-12-29 | 90% | none |" in card
    assert "| Denver | `DEN_20221024` | 2022-10-24 | 90% | none |" in card
    assert "{" not in card.split("---", 2)[2]

    build(scenes, out)
    assert not (out / "days").exists()
    assert "days/" not in (out / "README.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        build(scenes, out, tmp_path / "3m" / "extra")


def test_kinds_go_into_the_copies_and_the_card_and_leave_the_scenes_alone(tmp_path):
    scenes, out, kinds = tmp_path / "3m", tmp_path / "out", tmp_path / "kinds.json"
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0, 0.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0, 0.0, 0.0, 0.0])
    before = (scenes / "train" / "ATL_20221121.json").read_text()
    box = [0.0, 0.0, 10.0, 10.0]
    calls = [
        {"scene": "ATL_20221121", "plane": 1, "box": box, "kind": "small"},
        {"scene": "ATL_20221121", "plane": 3, "box": box, "kind": "unclear"},
    ]
    kinds.write_text(json.dumps(calls))

    numbers = build(scenes, out, kinds=kinds)

    assert numbers["kinds"] == {"small": 1, "near": 0, "tiny": 0, "unclear": 1}
    assert numbers["planes"] == 2 and numbers["ignored"] == 4
    planes = json.loads((out / "train" / "ATL_20221121.json").read_text())["planes"]
    assert [p.get("kind") for p in planes] == [None, "small", None, "unclear"]
    assert [p["length_m"] for p in planes] == [30.0, 0.0, 0.0, 0.0]
    assert (scenes / "train" / "ATL_20221121.json").read_text() == before
    assert "kind" not in (out / "test" / "DEN_20221109.json").read_text()
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "- `kind`, on 2 ignored marks of the training scenes" in card
    assert "1 `small`, 0\n`near`, 0 `tiny` and 1 `unclear`" in card
    assert "{" not in card.split("---", 2)[2]

    build(scenes, out)
    assert "`kind`" not in (out / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "call",
    [
        {"scene": "ATL_20221121", "plane": 0, "box": [0.0, 0.0, 10.0, 10.0], "kind": "small"},
        {"scene": "ATL_20221121", "plane": 1, "box": [1.0, 0.0, 10.0, 10.0], "kind": "small"},
        {"scene": "ATL_20221121", "plane": 5, "box": [0.0, 0.0, 10.0, 10.0], "kind": "small"},
        {"scene": "ATL_20221121", "plane": 1, "box": [0.0, 0.0, 10.0, 10.0], "kind": "big"},
        {"scene": "DEN_20221109", "plane": 1, "box": [0.0, 0.0, 10.0, 10.0], "kind": "small"},
    ],
    ids=["on a plane", "another box", "no such mark", "no such kind", "a test scene"],
)
def test_a_call_that_fits_no_ignored_training_mark_is_refused(tmp_path, call):
    scenes, kinds = tmp_path / "3m", tmp_path / "kinds.json"
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0, 0.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0, 0.0])
    kinds.write_text(json.dumps([call]))
    with pytest.raises(SystemExit):
        build(scenes, tmp_path / "out", kinds=kinds)


def test_later_test_scenes_go_into_their_own_folder_and_out_of_the_counts(tmp_path):
    scenes, out = tmp_path / "3m", tmp_path / "out"
    fresh, third = tmp_path / "fresh" / "test", tmp_path / "third" / "test"
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0, 0.0])
    _scene(tmp_path / "fresh", "test", "MDW_20221101", "Chicago Midway", [30.0, 0.0, 0.0])
    _scene(tmp_path / "third", "test", "DMK_20221218", "Bangkok Don Mueang", [30.0, 30.0])
    for folder, name in ((fresh, "MDW_20221101"), (third, "DMK_20221218")):
        record = json.loads((folder / f"{name}.json").read_text())
        record["labeled"] = "by eye on the 1 m picture, before any detector"
        record["planes"][-1] |= {"added": "after the first detector run"}
        (folder / f"{name}.json").write_text(json.dumps(record))

    numbers = build(scenes, out, later=[fresh, third])

    assert numbers["scenes"] == 2 and numbers["planes"] == 2  # the 30 airports' own numbers
    assert numbers["later"] == {"scenes": 2, "airports": 2, "planes": 3, "ignored": 2}
    assert sorted(p.name for p in (out / "test_later").glob("*.json")) == [
        "DMK_20221218.json",
        "MDW_20221101.json",
    ]
    assert (out / "test_later" / "MDW_20221101.1m.jpg").exists()
    assert not (out / "test" / "MDW_20221101.json").exists()
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "holds 2 scenes of 2 more airports, with 3 planes and\n2 aircraft set aside" in card
    assert "| Chicago Midway | `MDW_20221101` | 1 | 2 | 1 | 90% |" in card
    assert "| Bangkok Don Mueang | `DMK_20221218` | 2 | 0 | 1 | 90% |" in card
    assert "{" not in card.split("---", 2)[2]
    build(scenes, out)
    assert "Later test scenes" not in (out / "README.md").read_text(encoding="utf-8")
    assert not (out / "test_later").exists()

    # A scene that is no labeled one, or one the dataset has already, is refused.
    _scene(tmp_path / "raw", "test", "OMA_20221120", "Omaha", [])
    with pytest.raises(SystemExit, match="OMA_20221120\\.json is not labeled"):
        build(scenes, out, later=[tmp_path / "raw" / "test"])
    with pytest.raises(SystemExit, match="is in the dataset already"):
        build(scenes, out, later=[fresh, fresh])
    with pytest.raises(SystemExit, match="no scenes in"):
        build(scenes, out, later=[tmp_path / "nothing"])


def test_replaces_its_own_output_but_no_other_folder(tmp_path):
    scenes, out = tmp_path / "3m", tmp_path / "out"
    _scene(scenes, "test", "DEN_20221109", "Denver", [30.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0])
    build(scenes, out)
    (out / "stale.txt").write_text("old")
    build(scenes, out)
    assert not (out / "stale.txt").exists() and (out / MARKER).exists()

    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        build(scenes, other)
    assert (other / "keep.txt").read_text() == "mine"

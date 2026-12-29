"""The dataset builder: what it copies, what its card counts, and what it refuses to replace."""

import json

import pytest

from build_dataset import MARKER, build


def _scene(root, split, image_id, airport, lengths):
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "image_id": image_id,
        "location": image_id.split("_")[0],
        "airport": airport,
        "split": split,
        "width": 1667,
        "covered": 0.9,
        "planes": [{"box": [0.0, 0.0, 10.0, 10.0], "length_m": m} for m in lengths],
    }
    (folder / f"{image_id}.json").write_text(json.dumps(record))
    (folder / f"{image_id}.png").write_bytes(b"png")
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

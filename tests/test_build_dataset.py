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


def test_more_days_go_into_their_own_folder_and_out_of_the_counts(tmp_path):
    scenes, out, days = tmp_path / "3m", tmp_path / "out", tmp_path / "series"
    _scene(scenes, "test", "HND_20221112", "Tokyo Haneda", [30.0, 0.0])
    _scene(scenes, "train", "ATL_20221121", "Atlanta", [30.0])
    for image_id, lengths, labeled in (
        ("HND_20221215", [30.0, 30.0, 0.0], "checked"),
        ("HND_20221229", [], None),
    ):
        _scene(days, "test", image_id, "Tokyo Haneda", lengths)
        path = days / "test" / f"{image_id}.json"
        record = json.loads(path.read_text()) | {"acquired": f"2022-12-{image_id[-2:]}"}
        path.write_text(json.dumps(record | ({"labeled": labeled} if labeled else {})))

    numbers = build(scenes, out, days / "test")

    assert numbers["scenes"] == 2 and numbers["planes"] == 2 and numbers["ignored"] == 1
    assert len(list((out / "days").iterdir())) == 6
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "holds Tokyo Haneda on 2 more days" in card
    assert "| `HND_20221215` | 2022-12-15 | 90% | checked detections: 2 planes, 1 ignored |" in card
    assert "| `HND_20221229` | 2022-12-29 | 90% | none |" in card
    assert "{" not in card.split("---", 2)[2]

    build(scenes, out)
    assert not (out / "days").exists()
    assert "days/" not in (out / "README.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        build(scenes, out, tmp_path / "3m" / "extra")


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

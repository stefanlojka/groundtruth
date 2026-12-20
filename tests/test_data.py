import io
import shutil
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from groundtruth import data
from groundtruth.data import (
    DATASETS,
    TileInfo,
    _extract,
    download,
    load_tiles,
    parse_tile_name,
    split_for_scene,
)


def test_parse_tile_name():
    info = parse_tile_name("1__20160714_165520_0c59__-118.4316_33.9376.png")
    assert info == TileInfo(1, "20160714_165520_0c59", -118.4316, 33.9376)
    assert parse_tile_name("1__20160714_165520_0c59__-118.4316_33.9376.PNG") == info


def test_parse_tile_name_with_extra_underscore_in_scene_id():
    # Some scene ids carry an extra numeric part, e.g. 20150830_000652_1_0b07.
    info = parse_tile_name("0__20150830_000652_1_0b07__-122.32_37.72.png")
    assert info.scene_id == "20150830_000652_1_0b07"
    assert info.label == 0


@pytest.mark.parametrize(
    "name",
    [
        "scene_1.png",
        "2__20160714_165520_0c59__-118.4_33.9.png",
        "1__scene__nocoords.png",
        "1____-118.4_33.9.png",
        "1__scene__nan_33.9.png",
    ],
)
def test_parse_tile_name_rejects_other_files(name):
    with pytest.raises(ValueError):
        parse_tile_name(name)


def test_split_is_stable_and_roughly_70_15_15():
    scenes = [f"scene_{i}" for i in range(4000)]
    first = [split_for_scene(s) for s in scenes]
    assert first == [split_for_scene(s) for s in scenes]
    share = {k: v / len(scenes) for k, v in Counter(first).items()}
    assert share["train"] == pytest.approx(0.70, abs=0.03)
    assert share["val"] == pytest.approx(0.15, abs=0.03)
    assert share["test"] == pytest.approx(0.15, abs=0.03)


def test_split_depends_on_seed():
    scenes = [f"scene_{i}" for i in range(200)]
    assert [split_for_scene(s, 0) for s in scenes] != [split_for_scene(s, 1) for s in scenes]


def test_load_tiles_reads_labels_and_caches(synthetic_planes):
    tiles = load_tiles("planes", synthetic_planes)
    assert tiles.images.shape == (240, 20, 20, 3)
    assert tiles.images.dtype == np.uint8
    assert int(tiles.labels.sum()) == 120
    assert (synthetic_planes / "planes" / "tiles.npz").exists()

    again = load_tiles("planes", synthetic_planes)  # served from the cache
    np.testing.assert_array_equal(again.images, tiles.images)
    np.testing.assert_array_equal(again.scene_ids, tiles.scene_ids)
    np.testing.assert_array_equal(again.coordinates, tiles.coordinates)


def test_load_tiles_reads_each_tiles_coordinates(synthetic_planes):
    tiles_dir = synthetic_planes / "planes" / "tiles"
    names = sorted(p.name for p in tiles_dir.glob("*.png"))  # load_tiles orders tiles by name
    tiles = load_tiles("planes", synthetic_planes)
    expected = [(parse_tile_name(n).longitude, parse_tile_name(n).latitude) for n in names]
    np.testing.assert_array_equal(tiles.coordinates, expected)
    assert tiles.coordinates.dtype == np.float64


def test_a_cache_without_coordinates_is_read_again(synthetic_planes):
    tiles = load_tiles("planes", synthetic_planes)
    cache = synthetic_planes / "planes" / "tiles.npz"
    with np.load(cache) as z:
        old = {k: z[k] for k in z.files if k != "coordinates"}
    np.savez(cache, **old)  # as written before coordinates were recorded

    np.testing.assert_array_equal(
        load_tiles("planes", synthetic_planes).coordinates, tiles.coordinates
    )
    with np.load(cache) as z:
        assert "coordinates" in z.files  # and the cache was brought up to date


def test_load_tiles_cache_follows_changes_to_the_tiles(synthetic_planes):
    tiles_dir = synthetic_planes / "planes" / "tiles"
    tiles = load_tiles("planes", synthetic_planes)

    # Adding a PNG.
    extra = tiles_dir / "1__20170101_999999_0c0c__-122.0_37.0.png"
    Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(extra)
    assert len(load_tiles("planes", synthetic_planes)) == len(tiles) + 1

    # Overwriting a PNG in place, which leaves the directory's modification time alone.
    first = sorted(tiles_dir.glob("*.png"))[0]  # load_tiles orders tiles by file name
    assert not (tiles.images[0] == 255).all()
    Image.fromarray(np.full((20, 20, 3), 255, dtype=np.uint8)).save(first)
    assert (load_tiles("planes", synthetic_planes).images[0] == 255).all()

    # Removing a PNG.
    extra.unlink()
    assert len(load_tiles("planes", synthetic_planes)) == len(tiles)


def test_no_scene_appears_in_two_splits(synthetic_planes):
    tiles = load_tiles("planes", synthetic_planes)
    scenes = {s: set(tiles.scene_ids[tiles.split_mask(s)]) for s in ("train", "val", "test")}
    assert not scenes["train"] & scenes["val"]
    assert not scenes["train"] & scenes["test"]
    assert not scenes["val"] & scenes["test"]
    assert sum(tiles.split_mask(s).sum() for s in scenes) == len(tiles)


def test_load_tiles_explains_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="gt-train download planes"):
        load_tiles("planes", tmp_path)


def test_extract_keeps_files_inside_the_target_folders(tmp_path):
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("planesnet/planesnet/1__s__-1.0_2.0.png", b"tile")
        zf.writestr("scenes/scenes/scene_1.png", b"scene")
        zf.writestr("planesnet.json", b"{}")
        zf.writestr("planesnet/../../escaped.png", b"evil")
    tiles_dir, scenes_dir = tmp_path / "out" / "tiles", tmp_path / "out" / "scenes"

    _extract(archive, DATASETS["planes"], tiles_dir, scenes_dir)

    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png"))
    assert written == [
        "out/scenes/scene_1.png",
        "out/tiles/1__s__-1.0_2.0.png",
        "out/tiles/escaped.png",  # base name only: it cannot leave the tiles folder
    ]


def _write_planes_archive(path, tiles: int) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for i in range(tiles):
            zf.writestr(f"planesnet/planesnet/1__scene{i}__-1.0_2.0.png", b"tile")
        zf.writestr("scenes/scenes/scene_1.png", b"scene")


def test_interrupted_extraction_is_not_mistaken_for_a_complete_dataset(tmp_path, monkeypatch):
    out = tmp_path / "planes"
    out.mkdir()
    _write_planes_archive(out / "archive.zip", tiles=20)  # downloaded earlier, not yet unpacked

    real_copy = shutil.copyfileobj
    copied = 0

    def interrupt_after_five(src, dst, *args):
        nonlocal copied
        copied += 1
        if copied > 5:
            raise KeyboardInterrupt
        return real_copy(src, dst, *args)

    monkeypatch.setattr(data.shutil, "copyfileobj", interrupt_after_five)
    with pytest.raises(KeyboardInterrupt):
        download("planes", tmp_path)
    monkeypatch.undo()

    assert not list(out.glob("tiles/*.png")), "partial tiles look like a finished download"
    assert (out / "archive.zip").exists(), "the archive is kept so the next run can resume"

    download("planes", tmp_path)  # resumes from the kept archive, no network needed
    assert len(list(out.glob("tiles/*.png"))) == 20
    assert sorted(p.name for p in out.iterdir()) == ["scenes", "tiles"]


def test_failed_forced_download_keeps_the_existing_dataset(tmp_path, monkeypatch):
    out = tmp_path / "planes"
    (out / "tiles").mkdir(parents=True)
    (out / "scenes").mkdir()
    (out / "tiles" / "1__old__-1.0_2.0.png").write_bytes(b"old tile")
    (out / "scenes" / "old_scene.png").write_bytes(b"old scene")

    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not a zip file")
    )
    with pytest.raises(zipfile.BadZipFile):
        download("planes", tmp_path, force=True)

    assert (out / "tiles" / "1__old__-1.0_2.0.png").read_bytes() == b"old tile"
    assert (out / "scenes" / "old_scene.png").read_bytes() == b"old scene"
    assert sorted(p.name for p in out.iterdir()) == ["scenes", "tiles"]

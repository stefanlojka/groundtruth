"""Airport scenes from EarthView tiles (scripts/earthview.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import earthview
from earthview import (
    AIRPORTS,
    BRIGHT,
    DARK,
    SIDE_M,
    TILE_M,
    Tile,
    by_day,
    coverage,
    first_labels,
    in_clip,
    label,
    parse_tiles,
    prepare,
    shrink,
    to_picture,
)
from groundtruth.scenes import load_scene

GRID = (3.0, 0.0, 500000.0, 0.0, -3.0, 4000000.0)


def tile(left: int, top: int, capture: str = "20221030_203517_SN31", size: int = 1000) -> Tile:
    day = f"{capture[:4]}-{capture[4:6]}-{capture[6:8]}"
    region = f"{left}_{top}"
    key = f"data/tif/zone=13N/region={region}/date={day}/{capture}_13N_{region}_TOA.tif"
    return Tile(key, size, day, capture, left, top)


def test_each_airport_is_in_one_split():
    test = [a.code for a in AIRPORTS.values() if a.split == "test"]
    assert len(AIRPORTS) == 40
    assert sorted(test[:8]) == ["AKL", "DEN", "DXB", "GRU", "HND", "JNB", "LIS", "YVR"]
    # The second test set, labeled after the first eight had been read for several decisions.
    assert test[8:15] == ["MDW", "DAL", "GYE", "ASU", "LAD", "KWI", "DMK"]
    # The third, labeled to decide between two detectors the first two sets disagreed on.
    assert test[15:] == ["OMA", "HOU", "BAH"]
    assert all(a.split in ("train", "test") for a in AIRPORTS.values())


def test_a_listing_gives_the_unadjusted_tiles_and_the_next_page():
    folder = "data/tif/zone=13N/region=525165_4409538/date=2022-10-30"
    stem = "20221030_203517_SN31_13N_525165_4409538"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<NextContinuationToken>abc=</NextContinuationToken>
<Contents><Key>{folder}/{stem}_TOA.tif</Key><Size>1160943</Size></Contents>
<Contents><Key>{folder}/{stem}_VISUAL.tif</Key><Size>317714</Size></Contents>
</ListBucketResult>"""
    tiles, token = parse_tiles(xml)
    assert token == "abc="
    assert tiles == [
        Tile(
            f"{folder}/{stem}_TOA.tif",
            1160943,
            "2022-10-30",
            "20221030_203517_SN31",
            525165,
            4409538,
        )
    ]
    assert tiles[0].name == f"{stem}_TOA.tif"
    assert parse_tiles("<ListBucketResult></ListBucketResult>") == ([], None)


def test_a_tile_counts_if_any_of_it_is_in_the_clip():
    left, top = int(GRID[2]), int(GRID[5])
    assert in_clip(tile(left, top), GRID)
    assert in_clip(tile(left - TILE_M + 1, top + TILE_M - 1), GRID)  # one corner pixel inside
    assert not in_clip(tile(left - TILE_M, top), GRID)
    assert not in_clip(tile(left, top + TILE_M), GRID)
    assert in_clip(tile(left + SIDE_M - 1, top - SIDE_M + 1), GRID)
    assert not in_clip(tile(left + SIDE_M, top), GRID)
    assert not in_clip(tile(left, top - SIDE_M), GRID)


def test_coverage_is_the_share_of_the_clip_under_tiles():
    left, top = int(GRID[2]), int(GRID[5])
    assert coverage([], GRID) == 0.0
    one = TILE_M * TILE_M / SIDE_M**2
    assert coverage([tile(left, top)], GRID) == pytest.approx(one)
    # A tile half outside the clip, and one given twice, count for what they add.
    half = [tile(left, top), tile(left, top), tile(left - TILE_M // 2, top - TILE_M)]
    assert coverage(half, GRID) == pytest.approx(1.5 * one)


def test_a_days_scene_takes_the_larger_pass_and_fills_gaps_from_the_other():
    large, small = "20221030_203517_SN31", "20221030_101010_SN9"
    tiles = [
        tile(0, 0, large),
        tile(384, 0, large),
        tile(1152, 0, large),
        tile(0, 0, small),
        tile(768, 0, small),
        tile(0, 0, "20221109_203000_SN31"),
    ]
    days = by_day(tiles)
    assert list(days) == ["2022-10-30", "2022-11-09"]
    chosen = {(t.left, t.capture) for t in days["2022-10-30"]}
    assert chosen == {(0, large), (384, large), (768, small), (1152, large)}
    assert len(days["2022-11-09"]) == 1


def test_one_brightness_scale_serves_the_whole_scene():
    rng = np.random.default_rng(0)
    bands = rng.integers(900, 4500, (3, 200, 300)).astype(np.uint16)
    bands[2] //= 2  # a darker band stays darker
    covered = np.ones((200, 300), bool)
    covered[:, :50] = False
    picture = to_picture(bands, covered)
    assert picture.shape == (200, 300, 3) and picture.dtype == np.uint8
    assert not picture[:, :50].any() and picture[:, 50:].min() >= 1
    low, high = np.quantile(bands[:, covered], earthview.SHARES)
    values = picture[:, 50:].transpose(2, 0, 1).astype(float)
    inside = (bands[:, covered] > low) & (bands[:, covered] < high)
    line = (bands[:, covered] - low) / (high - low) * (BRIGHT - DARK) + DARK
    assert np.abs(values.reshape(3, -1)[inside] - line[inside]).max() <= 0.51
    assert picture[..., 2][covered].mean() < 0.6 * picture[..., 0][covered].mean()
    with pytest.raises(ValueError, match="one brightness"):
        to_picture(np.full((3, 4, 4), 7, np.uint16), np.ones((4, 4), bool))


def test_shrinking_averages_three_by_three_and_keeps_whole_pixels_only():
    picture = np.zeros((6, 7, 3), np.uint8)
    picture[:3, :3] = 90
    picture[1, 1] = 0
    covered = np.ones((6, 7), bool)
    covered[4, 4] = False
    small, whole = shrink(picture, covered)
    assert small.shape == (2, 2, 3)
    assert small[0, 0].tolist() == [80, 80, 80]
    assert small[0, 1].tolist() == [1, 1, 1]  # covered and dark, not the black of no data
    assert whole.tolist() == [[True, True], [True, False]]
    assert small[1, 1].tolist() == [0, 0, 0]


def _tiles(folder: Path, code: str, places: list[tuple[int, int]], shift: float = 0.0) -> tuple:
    """Top-of-atmosphere tiles in the clip of ``code``, at the given tile columns and rows
    from its corner: a ramp of brightness, and a bright square of 30 m at the clip's own
    (600 m, 300 m). Returns the clip's grid."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    epsg, grid = earthview.clip_grid(AIRPORTS[code])
    folder.mkdir(parents=True)
    for col, row in places:
        left, top = grid[2] + col * TILE_M + shift, grid[5] - row * TILE_M
        ys, xs = np.mgrid[:TILE_M, :TILE_M]
        x, y = xs + col * TILE_M, ys + row * TILE_M
        band = (1000 + x + y).astype(np.uint16)
        band[(x >= 600) & (x < 630) & (y >= 300) & (y < 330)] = 6000
        name = f"20221030_203517_SN31_13N_{int(left)}_{int(top)}_TOA.tif"
        with rasterio.open(
            folder / name,
            "w",
            driver="GTiff",
            width=TILE_M,
            height=TILE_M,
            count=4,
            dtype="uint16",
            crs=f"EPSG:{epsg}",
            transform=from_origin(left, top, 1.0, 1.0),
            nodata=0,
        ) as out:
            for index in range(4):
                out.write(band, index + 1)
    return grid


def test_tiles_become_one_scene_at_3_m(tmp_path):
    raw = tmp_path / "raw" / "DEN" / "2022-10-30"
    grid = _tiles(raw, "DEN", [(0, 0), (1, 0), (1, 1), (-1, 0)])
    assert grid[2].is_integer() and grid[5].is_integer()
    message = prepare(AIRPORTS["DEN"], "2022-10-30", tmp_path)
    assert message.startswith("DEN_20221030: test, ")

    json_path = tmp_path / "3m" / "test" / "DEN_20221030.json"
    info = json.loads(json_path.read_text())
    assert info["location"] == "DEN" and info["split"] == "test"
    assert info["acquired"] == "2022-10-30" and info["source"] == ["20221030_203517"]
    assert info["transform"] == list(grid) and info["pixel_m"] == 3.0
    assert (info["width"], info["height"]) == (1667, 1667)
    assert info["planes"] == [] and info["reviewed"] is False
    assert info["covered"] == pytest.approx(3 * TILE_M**2 / SIDE_M**2, abs=0.001)

    scene = load_scene(json_path)
    assert scene.image.shape == (1667, 1667, 3) and len(scene.boxes) == 0
    image = scene.image.astype(int)
    assert image[100:110, 200:210].min() == 255  # the square, at (600 m, 300 m)
    assert image[100:110, 190:199].max() < 200
    assert image[50, 20, 0] < image[50, 120, 0] < image[50, 250, 0]  # the ramp, across tiles
    assert not image[200:, :100].any() and not image[:, 260:].any()  # no tile there
    fine = Image.open(json_path.with_name("DEN_20221030.1m.jpg"))
    assert fine.size == (SIDE_M, SIDE_M)

    # A scene someone has reviewed is kept.
    info["reviewed"] = True
    info["planes"] = [{"box": [1, 2, 3, 4], "length_m": 30.0}]
    json_path.write_text(json.dumps(info))
    assert "already reviewed" in prepare(AIRPORTS["DEN"], "2022-10-30", tmp_path)
    assert len(json.loads(json_path.read_text())["planes"]) == 1
    assert "no labels yet" in prepare(AIRPORTS["DEN"], "2022-10-30", tmp_path, force=True)
    assert json.loads(json_path.read_text())["planes"] == []


def test_a_tile_off_the_meter_grid_is_refused(tmp_path):
    _tiles(tmp_path / "raw" / "DEN" / "2022-10-30", "DEN", [(0, 0)], shift=0.5)
    with pytest.raises(ValueError, match="at 1 m in EPSG:32613"):
        prepare(AIRPORTS["DEN"], "2022-10-30", tmp_path)


def test_preparing_without_tiles_says_to_fetch_them(tmp_path):
    with pytest.raises(SystemExit, match="fetch them first"):
        prepare(AIRPORTS["DEN"], "2022-10-30", tmp_path)


def test_the_detectors_boxes_become_planes_and_doubtful_spots():
    boxes = [
        {"box": [10.04, 20.0, 22.0, 31.96], "score": 0.9},
        {"box": [50.0, 50.0, 60.0, 60.0], "score": 0.5},
        {"box": [80.0, 80.0, 90.0, 90.0], "score": 0.2},
    ]
    assert first_labels(boxes, 0.5) == [
        {"box": [10.0, 20.0, 22.0, 32.0], "length_m": 30.0},
        {"box": [50.0, 50.0, 60.0, 60.0], "length_m": 30.0},
        {"box": [80.0, 80.0, 90.0, 90.0], "length_m": 0.0},
    ]


def test_the_detector_labels_no_test_scene(tmp_path):
    with pytest.raises(SystemExit, match="labeled entirely by hand"):
        label(AIRPORTS["DEN"], "2022-10-30", tmp_path, tmp_path / "none.pt", "cpu")


def test_the_detector_keeps_a_reviewed_scenes_labels(tmp_path):
    scene = tmp_path / "3m" / "train" / "ATL_20221121.json"
    scene.parent.mkdir(parents=True)
    scene.write_text(json.dumps({"reviewed": True, "planes": []}))
    assert "already reviewed" in label(
        AIRPORTS["ATL"], "2022-11-21", tmp_path, Path("none.pt"), "cpu"
    )
    assert json.loads(scene.read_text()) == {"reviewed": True, "planes": []}


def test_labeling_needs_the_prepared_scene(tmp_path):
    with pytest.raises(SystemExit, match="prepare it first"):
        label(AIRPORTS["ATL"], "2022-11-21", tmp_path, Path("none.pt"), "cpu")

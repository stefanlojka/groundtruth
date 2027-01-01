"""The hand-labeling page (scripts/label_scenes.py): its API, and the page in Chrome.

The browser test is skipped when Google Chrome cannot be started, unless
GROUNDTRUTH_BROWSER_TESTS=required, as in tests/test_demo_page.py.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from label_scenes import scene_files, serve, sharp_picture

PLANE = {"box": [10.0, 10.0, 30.0, 30.0], "length_m": 30.0}
SPOT = {"box": [60.0, 60.0, 80.0, 80.0], "length_m": 0.0}


def _scene(folder: Path, name: str, planes: list[dict], reviewed=False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((100, 120, 3), 80, np.uint8)).save(folder / f"{name}.png")
    info = {"image_id": name, "location": "FRA", "split": folder.name, "width": 120}
    info |= {"height": 100, "pixel_m": 3.0, "reviewed": reviewed, "planes": planes}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(info))
    return path


@pytest.fixture
def scenes(tmp_path) -> list[Path]:
    return [
        _scene(tmp_path / "train", "FRA_a", [PLANE, SPOT]),
        _scene(tmp_path / "test", "MAD_b", [], reviewed=True),
    ]


@pytest.fixture
def url(scenes):
    server = serve(scenes)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _call(url: str, method="GET", body=None, headers=None) -> tuple[int, object]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_scene_files_skip_reviewed_scenes_on_request(scenes, tmp_path):
    (tmp_path / "train" / "orphan.json").write_text("{}")  # no PNG: not a scene
    folders = [tmp_path / "train", tmp_path / "test"]
    assert scene_files(folders) == scenes
    assert scene_files(folders, unreviewed=True) == scenes[:1]


def test_the_scene_list_counts_planes_and_spots(url):
    status, listed = _call(f"{url}/api/scenes")
    assert status == 200
    assert listed[0] | {} == {
        "index": 0,
        "image_id": "FRA_a",
        "split": "train",
        "reviewed": False,
        "planes": 1,
        "ignored": 1,
    }
    assert listed[1]["reviewed"] is True


def test_saving_replaces_the_labels_and_marks_the_scene_reviewed(url, scenes):
    labels = [SPOT | {"length_m": 30.0}, {"box": [1, 2, 3.04, 4], "length_m": 0}]
    status, result = _call(f"{url}/api/scenes/0", "PUT", {"planes": labels})
    assert status == 200 and result["planes"] == 1 and result["ignored"] == 1
    info = json.loads(scenes[0].read_text())
    assert info["reviewed"] is True and info["location"] == "FRA"
    assert info["planes"] == [labels[0], {"box": [1.0, 2.0, 3.0, 4.0], "length_m": 0.0}]


def test_saving_keeps_what_else_is_noted_on_a_mark_left_as_it_was(url, scenes):
    # A scene labeled by eye notes a kind on each spot and which marks came later. The page
    # sends boxes and lengths only: a review that changes nothing must not lose the rest.
    small = SPOT | {"kind": "small"}
    late = PLANE | {"added": "after the first detector run"}
    near = {"box": [90.0, 20.0, 104.0, 34.0], "length_m": 0.0, "kind": "near"}
    info = json.loads(scenes[0].read_text()) | {"planes": [late, small, near]}
    scenes[0].write_text(json.dumps(info))
    bare = [{"box": m["box"], "length_m": m["length_m"]} for m in (late, small, near)]

    assert _call(f"{url}/api/scenes/0", "PUT", {"planes": bare})[0] == 200
    assert json.loads(scenes[0].read_text())["planes"] == [late, small, near]

    # A spot switched to a plane is no longer what its kind said; a new box has nothing noted.
    switched = [bare[0], bare[1] | {"length_m": 30.0}, {"box": [5, 50, 19, 64], "length_m": 0}]
    assert _call(f"{url}/api/scenes/0", "PUT", {"planes": switched})[0] == 200
    assert json.loads(scenes[0].read_text())["planes"] == [
        late,
        {"box": SPOT["box"], "length_m": 30.0},
        {"box": [5.0, 50.0, 19.0, 64.0], "length_m": 0.0},
    ]


@pytest.mark.parametrize(
    "planes",
    [
        None,
        [{"box": [10, 10, 5, 20], "length_m": 30}],  # x1 before x0
        [{"box": [10, 10, 20], "length_m": 30}],
        [{"box": [10, 10, 20, "20"], "length_m": 30}],
        [{"box": [10, 10, 20, 20], "length_m": 12}],
        [{"box": [10, 10, 500, 20], "length_m": 30}],  # far outside the 120 px scene
        ["not a plane"],
    ],
)
def test_bad_labels_are_refused_and_change_nothing(url, scenes, planes):
    before = scenes[0].read_text()
    status, result = _call(f"{url}/api/scenes/0", "PUT", {"planes": planes})
    assert status == 400 and result["error"]
    assert scenes[0].read_text() == before


@pytest.mark.parametrize("path", ["/api/scenes/2", "/api/scenes/../x", "/api/scenes/-1"])
def test_only_the_listed_scenes_are_served(url, path):
    assert _call(f"{url}{path}")[0] == 404


@pytest.mark.parametrize(
    "headers",
    [{"Host": "evil.example:8765"}, {"Host": "evil.example"}, {"Origin": "http://evil.example"}],
    ids=["another host", "another host, no port", "another origin"],
)
def test_requests_from_another_site_are_refused(url, scenes, headers):
    """A page elsewhere whose name is pointed at 127.0.0.1 (DNS rebinding) sends its own name
    as Host, and a page elsewhere that posts here sends its own as Origin."""
    before = scenes[0].read_text()
    for path in ("/", "/api/scenes", "/api/scenes/0", "/api/scenes/0.png"):
        request = urllib.request.Request(url + path, headers=headers)
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request)
        assert refused.value.code == 403, path
    assert _call(f"{url}/api/scenes/0", "PUT", {"planes": []}, headers)[0] == 403
    assert scenes[0].read_text() == before


def test_the_page_works_under_both_names_of_this_computer(url):
    port = url.rsplit(":", 1)[1]
    for name in ("127.0.0.1", "localhost"):
        headers = {"Host": f"{name}:{port}", "Origin": f"http://{name}:{port}"}
        assert _call(f"{url}/api/scenes", headers=headers)[0] == 200
        assert _call(f"{url}/api/scenes/0", "PUT", {"planes": []}, headers)[0] == 200


def test_images_cannot_be_written(url):
    assert _call(f"{url}/api/scenes/0.png", "PUT", {"planes": []})[0] == 405
    assert _call(f"{url}/api/scenes/0.jpg", "PUT", {"planes": []})[0] == 405


def _sharpen(scene: Path) -> None:
    """A picture of the scene with three times as many pixels a side, beside it."""
    Image.fromarray(np.full((300, 360, 3), 80, np.uint8)).save(sharp_picture(scene))


def test_a_scene_says_whether_it_has_a_sharper_picture(url, scenes):
    assert _call(f"{url}/api/scenes/0")[1]["sharp"] is False
    assert _call(f"{url}/api/scenes/0.jpg") == (404, {"error": "this scene has no sharper picture"})
    _sharpen(scenes[0])
    assert _call(f"{url}/api/scenes/0")[1]["sharp"] is True
    with urllib.request.urlopen(f"{url}/api/scenes/0.jpg") as response:
        assert response.headers["Content-Type"] == "image/jpeg"
        assert Image.open(response).size == (360, 300)
    assert _call(f"{url}/api/scenes/1")[1]["sharp"] is False


def test_boxes_on_a_sharper_picture_are_in_the_scenes_pixels(url, scenes):
    playwright = pytest.importorskip("playwright.sync_api")
    _sharpen(scenes[0])
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except playwright.Error as error:
            if os.environ.get("GROUNDTRUTH_BROWSER_TESTS") == "required":
                raise
            pytest.skip(f"Google Chrome could not be started: {error.message.splitlines()[0]}")
        page = browser.new_page(viewport={"width": 1000, "height": 700})
        page.goto(f"{url}/")
        playwright.expect(page.locator("#status")).to_contain_text("1 planes, 1 ignored")
        image = page.locator("#image")
        assert image.get_attribute("src").endswith("/api/scenes/0.jpg")
        origin = image.bounding_box()
        assert (origin["width"], origin["height"]) == (360, 300)  # 120 x 100 at zoom 3
        page.mouse.move(origin["x"] + 270, origin["y"] + 90)  # (90, 30) in the scene
        page.mouse.down()
        page.mouse.move(origin["x"] + 300, origin["y"] + 114, steps=4)
        page.mouse.up()
        page.keyboard.press("s")
        playwright.expect(page.locator("#status")).to_contain_text("2 planes, 1 ignored · saved")
        page.keyboard.press("n")  # a scene without one shows its own picture
        playwright.expect(page.locator("#status")).to_contain_text("0 planes, 0 ignored")
        assert image.get_attribute("src").endswith("/api/scenes/1.png")
        assert image.bounding_box()["width"] == 360
        browser.close()

    planes = json.loads(scenes[0].read_text())["planes"]
    assert [round(v) for v in planes[-1]["box"]] == [90, 30, 100, 38]


def test_the_page_draws_switches_removes_and_saves_labels(url, scenes):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except playwright.Error as error:
            if os.environ.get("GROUNDTRUTH_BROWSER_TESTS") == "required":
                raise
            pytest.skip(f"Google Chrome could not be started: {error.message.splitlines()[0]}")
        page = browser.new_page(viewport={"width": 1000, "height": 700})
        page.goto(f"{url}/")
        status = page.locator("#status")
        playwright.expect(status).to_contain_text("1 planes, 1 ignored · not reviewed")
        zoom = 3
        origin = page.locator("#image").bounding_box()

        def at(x, y):
            return origin["x"] + x * zoom, origin["y"] + y * zoom

        page.mouse.click(*at(20, 20))  # inside the plane: it becomes a spot to ignore
        page.mouse.click(*at(70, 70), button="right")  # removes the spot
        page.mouse.move(*at(90, 30))  # drags a new plane
        page.mouse.down()
        page.mouse.move(*at(100, 38), steps=4)
        page.mouse.up()
        page.keyboard.press("2")
        page.mouse.click(*at(50, 80))  # a click adds a 20 px box of the chosen kind
        playwright.expect(status).to_contain_text("1 planes, 2 ignored · unsaved")
        page.keyboard.press("n")  # unsaved: the first Next only warns
        playwright.expect(status).to_contain_text("Unsaved changes")
        page.keyboard.press("s")
        playwright.expect(status).to_contain_text("1 planes, 2 ignored · saved")
        playwright.expect(page.locator("#scene-list option").first).to_contain_text("✓ FRA_a")
        browser.close()

    info = json.loads(scenes[0].read_text())
    assert info["reviewed"] is True
    kinds = [(p["length_m"], [round(v) for v in p["box"]]) for p in info["planes"]]
    assert kinds == [
        (0.0, [10, 10, 30, 30]),
        (30.0, [90, 30, 100, 38]),
        (0.0, [40, 70, 60, 90]),
    ]

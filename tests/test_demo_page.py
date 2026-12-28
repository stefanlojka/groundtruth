"""The web demo's page in a real browser, checked against the Python scanner.

Serves a site laid out like the Space, with the 8x8 brightness model standing in for both
trained classifiers and the fixtures' plane model for the detector, so no trained weights are
needed; ONNX Runtime Web still comes from its CDN.
Runs the installed Google Chrome through Playwright, once as it comes, which scans on the GPU
where Chrome offers WebGPU, and once with the GPU switched off, which scans on the CPU. When
Chrome cannot be started the tests are skipped, unless GROUNDTRUTH_BROWSER_TESTS=required (as
in CI), which makes that a failure.
"""

import json
import os
import re
import shutil
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from build_space import DEMO, DEMO_FILES
from scanner import PEAK_FLOOR, Detector, Model, axis_origins, detect, planes, scan, score_windows

playwright = pytest.importorskip("playwright.sync_api")

FIXTURE = Path(__file__).resolve().parent.parent / "crates/groundtruth/tests/fixtures"
# Off the threshold slider's 0.001 grid, like a trained model's threshold. The scene has a
# window scoring exactly 0.5, which counts only if the page uses the threshold unrounded.
THRESHOLD = 0.5004
EXAMPLE_STRIDE = 4
UPLOAD_STRIDE = 2  # the page's default for an 8 px tile
SCAN_TIMEOUT_MS = 60_000  # includes fetching ONNX Runtime Web from its CDN


def _scene() -> np.ndarray:
    """Dark noise with bright patches, and an 8x8 checkerboard on black at (8, 40).

    The window exactly on the checkerboard scores 0.5; every window around it covers at
    most half of it, so it is the only window there that reaches 0.5.
    """
    rng = np.random.default_rng(3)
    scene = rng.integers(0, 80, size=(60, 72, 3), dtype=np.uint8)
    for x, y, w, h, value in [(4, 4, 8, 8, 250), (30, 10, 10, 6, 220), (50, 40, 8, 8, 240)]:
        scene[y : y + h, x : x + w] = value
    scene[32:56, 0:24] = 0
    checks = (np.indices((8, 8)).sum(axis=0) % 2) * 255
    scene[40:48, 8:16] = checks[..., None]
    return scene


def _airport() -> np.ndarray:
    """Dark noise, 75 x 61 pixels: six of the stand-in detector's tiles, and no multiple of a
    cell. It scores a cell by its reddest pixel, 0 at 51 and 1 at 255. The square is a plateau
    of four peaks with one score; one plane is in the last column and one in the last row."""
    rng = np.random.default_rng(11)
    scene = rng.integers(0, 100, size=(61, 75, 3), dtype=np.uint8)
    for x, y, w, h, red in [(40, 20, 1, 1, 255), (10, 50, 4, 4, 204), (74, 33, 1, 1, 230),
                            (31, 60, 2, 1, 180), (60, 30, 1, 1, 128)]:  # fmt: skip
        scene[y : y + h, x : x + w, 0] = red
    return scene


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("site")
    for name in DEMO_FILES:
        shutil.copy2(DEMO / name, root / name)
    sidecar = json.loads((FIXTURE / "brightness.json").read_text())
    sidecar |= {
        "threshold": THRESHOLD,
        "test_metrics": {"accuracy": 1.0, "precision": 1.0, "recall": 1.0},
        "dataset": {"splits": {"test": {"tiles": 1}}},
    }
    (root / "models").mkdir()
    for task in ("planes", "ships"):
        shutil.copy2(FIXTURE / "brightness.onnx", root / "models" / f"{task}.onnx")
        (root / "models" / f"{task}.json").write_text(json.dumps(sidecar))

    about = json.loads((FIXTURE / "planes.json").read_text())
    about |= {"threshold": THRESHOLD, "validation": {"recall": 1.0, "precision": 0.5}}
    shutil.copy2(FIXTURE / "planes.onnx", root / "models" / "plane_detector.onnx")
    (root / "models" / "plane_detector.json").write_text(json.dumps(about))

    scene = _scene()
    (root / "examples").mkdir()
    Image.fromarray(scene).save(root / "examples" / "scene.png")
    Image.fromarray(scene).save(root / "examples" / "thumb.png")
    _, _, scores = score_windows(Model(root / "models" / "planes.onnx"), scene, EXAMPLE_STRIDE)
    scores.astype("<f4").tofile(root / "examples" / "scene.bin")
    example = {"id": "scene", "title": "Test scene", "task": "planes",
               "image": "examples/scene.png", "thumbnail": "examples/thumb.png",
               "scores": "examples/scene.bin", "width": scene.shape[1],
               "height": scene.shape[0], "stride": EXAMPLE_STRIDE,
               # As scripts/build_space.py fits it from dataset tiles; placed as geo.tif is.
               "geo": {"transform": [GEO_ORIGIN[0], GEO_SCALE[0], 0,
                                     GEO_ORIGIN[1], 0, -GEO_SCALE[1]],
                       "epsg": 4326, "tiles": 12, "residual_px": 0.2}}  # fmt: skip
    airport = _airport()
    Image.fromarray(airport).save(root / "examples" / "airport.png")
    peaks = Detector(root / "models" / "plane_detector.onnx").peaks(airport)
    peaks.astype("<f4").tofile(root / "examples" / "airport.bin")
    # As scripts/build_space.py takes it from an EarthView scene's record: no tiles.
    detected = {"id": "airport", "title": "Test airport", "task": "detector",
                "image": "examples/airport.png", "thumbnail": "examples/airport.png",
                "peaks": "examples/airport.bin", "floor": PEAK_FLOOR, "width": 75, "height": 61,
                "geo": {"transform": example["geo"]["transform"], "epsg": 4326}}  # fmt: skip
    (root / "examples" / "index.json").write_text(json.dumps([example, detected]))
    Image.fromarray(scene).save(root / "upload.png")
    _save_geotiff(root / "airport.tif", airport, GEO_SCALE)
    big = np.zeros((140, 140, 3), dtype=np.uint8)  # at stride 1, 17,689 windows: under the cap
    Image.fromarray(big).save(root / "big.png")
    _save_geotiff(root / "geo.tif", scene, GEO_SCALE)
    _save_geotiff(root / "coarse.tif", scene, (3e-4, 3e-4))  # pixels about 26 m on the ground
    Image.fromarray(scene[..., 0].astype(np.uint16) * 257).save(root / "deep.tif")
    return root


# Where geo.tif is: the top-left corner of its top-left pixel, and pixel width and height, in
# degrees of longitude and latitude (about 3 m on the ground at this latitude).
GEO_ORIGIN = (-122.4, 37.6)
GEO_SCALE = (3.4e-5, 2.7e-5)


def _save_geotiff(path, scene, scale):
    """Save `scene` as a GeoTIFF in longitude and latitude (EPSG:4326) at GEO_ORIGIN."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    short, double = 3, 12
    tags = ImageFileDirectory_v2()
    tags[33550], tags.tagtype[33550] = (*scale, 0.0), double  # ModelPixelScale
    tags[33922], tags.tagtype[33922] = (0.0, 0.0, 0.0, *GEO_ORIGIN, 0.0), double  # ModelTiepoint
    # GeoKeyDirectory: version 1.1.0 with 3 keys, then geographic model (1024 = 2), pixels as
    # areas (1025 = 1) and WGS 84 (2048 = 4326).
    keys = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)
    tags[34735], tags.tagtype[34735] = keys, short
    Image.fromarray(scene).save(path, tiffinfo=tags)


@pytest.fixture(scope="module")
def base_url(site):
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


@pytest.fixture(scope="module", params=["as-installed", "no-gpu"])
def browser(request):
    args = ["--disable-gpu"] if request.param == "no-gpu" else []
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", args=args)
        except playwright.Error as error:
            if os.environ.get("GROUNDTRUTH_BROWSER_TESTS") == "required":
                raise
            pytest.skip(f"Google Chrome could not be started: {error.message.splitlines()[0]}")
        yield browser
        browser.close()


@pytest.fixture
def viewport():
    """The browser window's size; wide enough for the page's two columns."""
    return {"width": 1280, "height": 720}


@pytest.fixture
def page(browser, base_url, request, viewport):
    page = browser.new_page(viewport=viewport)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def console(message):
        if message.type == "error" and not message.location["url"].endswith("/favicon.ico"):
            errors.append(message.text)

    page.on("console", console)
    page.goto(base_url)
    playwright.expect(page.locator("#summary")).to_contain_text("Test scene")
    # Where scans should run: on the GPU if this Chrome offers a WebGPU adapter.
    has_gpu = page.evaluate("async () => Boolean(await navigator.gpu?.requestAdapter())")
    page.expected_device = "GPU" if has_gpu else "CPU"
    if request.node.callspec.params["browser"] == "no-gpu":
        assert page.expected_device == "CPU", "--disable-gpu no longer hides the GPU"
    yield page
    page.close()
    assert errors == []


def _wait_for_scan(page):
    """Wait until the scan ends; fail at once with the page's message if it failed, or ran
    somewhere other than expected."""
    status = page.locator("#status")
    playwright.expect(status).to_have_text(
        re.compile(r"^(Scanned on |Scan failed|Scan cancelled)"), timeout=SCAN_TIMEOUT_MS
    )
    assert status.inner_text().startswith(f"Scanned on the {page.expected_device} in "), (
        status.inner_text()
    )


def _table(page) -> list[tuple[int, int, float]]:
    rows = page.locator("#table tbody tr").all()
    cells = [row.locator("td").all_inner_texts() for row in rows]
    return [(int(c[1]), int(c[2]), float(c[4])) for c in cells]


def _assert_shows(page, title, task, found, windows):
    noun = "bright" if len(found) == 1 else task  # the label for one, the task for several
    playwright.expect(page.locator("#summary")).to_contain_text(
        f"{title}: {len(found)} {noun} found among {windows:,} windows"
    )
    shown = _table(page)
    assert [(x, y) for x, y, _ in shown] == [(d.x, d.y) for d in found]
    for (_, _, score), d in zip(shown, found, strict=True):
        assert abs(score - d.score) <= 0.0005 + 1e-9  # the table shows 3 decimals


def test_an_example_shows_the_detections_of_its_precomputed_scores(page, site):
    xs, ys = axis_origins(72, 8, EXAMPLE_STRIDE), axis_origins(60, 8, EXAMPLE_STRIDE)
    scores = np.fromfile(site / "examples" / "scene.bin", dtype="<f4").reshape(len(ys), len(xs))
    assert scores[ys.index(40), xs.index(8)] == np.float32(0.5), "scene lost its 0.5 window"

    found = detect(xs, ys, scores, 8, "bright", THRESHOLD, 0.2)
    assert all((d.x, d.y) != (8, 40) for d in found)
    _assert_shows(page, "Test scene", "planes", found, len(xs) * len(ys))


def test_an_example_shows_where_its_detections_are(page, site):
    playwright.expect(page.locator("#status")).to_have_text(
        "Longitude and latitude are fitted to the 12 dataset tiles cut from this scene, "
        "which they place within 0.2 px."
    )
    xs, ys = axis_origins(72, 8, EXAMPLE_STRIDE), axis_origins(60, 8, EXAMPLE_STRIDE)
    scores = np.fromfile(site / "examples" / "scene.bin", dtype="<f4").reshape(len(ys), len(xs))
    found = detect(xs, ys, scores, 8, "bright", THRESHOLD, 0.2)

    (lon0, lat0), (sx, sy) = GEO_ORIGIN, GEO_SCALE
    rows = page.locator("#table tbody tr").all_inner_texts()
    for row, d in zip(rows, found, strict=True):
        lon, lat = (float(v) for v in row.split("\t")[5:7])
        assert lon == pytest.approx(lon0 + (d.x + d.size / 2) * sx, abs=1e-6), row
        assert lat == pytest.approx(lat0 - (d.y + d.size / 2) * sy, abs=1e-6), row
    playwright.expect(page.locator("#geojson")).to_be_visible()


def test_the_sliders_rerun_detection(page, site):
    xs, ys = axis_origins(72, 8, EXAMPLE_STRIDE), axis_origins(60, 8, EXAMPLE_STRIDE)
    scores = np.fromfile(site / "examples" / "scene.bin", dtype="<f4").reshape(len(ys), len(xs))

    page.locator("#threshold").fill("0.3")
    page.locator("#iou").fill("0.5")

    found = detect(xs, ys, scores, 8, "bright", 0.3, 0.5)
    assert len(found) > len(detect(xs, ys, scores, 8, "bright", THRESHOLD, 0.2))
    _assert_shows(page, "Test scene", "planes", found, len(xs) * len(ys))


def test_an_uploaded_image_is_scanned_in_the_browser(page, site):
    page.locator("#file").set_input_files(site / "upload.png")
    page.locator('input[name="task"][value="ships"]').check()
    playwright.expect(page.locator("#stride")).to_have_value(str(UPLOAD_STRIDE))
    page.locator("#scan").click()
    _wait_for_scan(page)

    found = scan(Model(site / "models" / "ships.onnx"), _scene(), stride=UPLOAD_STRIDE)
    windows = len(axis_origins(72, 8, UPLOAD_STRIDE)) * len(axis_origins(60, 8, UPLOAD_STRIDE))
    assert len(found) > 1
    _assert_shows(page, "upload.png", "ships", found, windows)


def test_a_scan_can_be_cancelled_and_another_started(page, site):
    page.locator("#file").set_input_files(site / "big.png")
    page.locator("#stride").fill("1")
    page.locator("#scan").click()
    page.locator("#cancel").click()

    playwright.expect(page.locator("#status")).to_have_text("Scan cancelled.")
    playwright.expect(page.locator("#cancel")).to_be_hidden()
    playwright.expect(page.locator("#scan")).to_be_enabled()
    playwright.expect(page.locator("#summary")).to_contain_text("Test scene")  # result kept

    page.locator("#file").set_input_files(site / "upload.png")
    page.locator("#scan").click()
    _wait_for_scan(page)
    playwright.expect(page.locator("#summary")).to_contain_text("upload.png:")


def test_the_scan_button_stays_off_while_a_scan_runs(page, site):
    """Changing the stride or the task re-estimates the scan, which must not offer a second
    scan on the worker that is still busy with the first."""
    page.locator("#file").set_input_files(site / "big.png")
    page.locator("#stride").fill("1")
    page.locator("#scan").click()
    page.locator("#stride").fill("2")
    page.locator('input[name="task"][value="ships"]').check()

    # Read both at once, so the scan can't end between the two.
    running, off = page.evaluate(
        "() => [!document.getElementById('cancel').hidden,"
        " document.getElementById('scan').disabled]"
    )
    assert running, "the scan ended before the check: use a larger image"
    assert off
    page.locator("#cancel").click()
    playwright.expect(page.locator("#status")).to_have_text("Scan cancelled.")
    playwright.expect(page.locator("#scan")).to_be_enabled()


def test_on_a_wide_screen_the_result_is_beside_the_controls_and_nothing_scrolls(page, site):
    scroll = "window.scrollY"
    # Playwright scrolls a button into view to click it, so compare with just after.
    page.locator(".examples button").first.click()
    clicked_at = page.evaluate(scroll)
    page.wait_for_timeout(500)  # long enough for a smooth scroll to have started
    assert page.evaluate(scroll) == clicked_at

    page.locator("#file").set_input_files(site / "upload.png")
    page.locator("#scan").click()
    clicked_at = page.evaluate(scroll)
    _wait_for_scan(page)
    page.wait_for_timeout(500)
    assert page.evaluate(scroll) == clicked_at
    playwright.expect(page.locator(".view")).to_be_in_viewport()


@pytest.mark.parametrize("viewport", [{"width": 390, "height": 844}], ids=["phone"])
def test_on_a_phone_the_result_comes_into_view_after_a_choice(page, site):
    view = page.locator(".view")
    # Opening the page shows its top, although the first example's result is further down.
    page.wait_for_timeout(500)  # long enough for a smooth scroll to have started
    assert page.evaluate("window.scrollY") == 0
    playwright.expect(view).not_to_be_in_viewport()

    page.locator(".examples button").first.click()
    playwright.expect(view).to_be_in_viewport()

    # A GeoTIFF's table has two more columns, which must not widen the page.
    page.evaluate("window.scrollTo(0, 0)")
    page.locator("#file").set_input_files(site / "geo.tif")
    page.locator("#scan").click()
    _wait_for_scan(page)
    playwright.expect(view).to_be_in_viewport()
    playwright.expect(page.locator("th.geo").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_a_geotiff_is_scanned_and_its_detections_located_and_saved(page, site):
    page.locator("#file").set_input_files(site / "geo.tif")
    playwright.expect(page.locator("#status")).to_contain_text("pixels are 3.00 m on the ground")
    page.locator("#scan").click()
    _wait_for_scan(page)

    found = scan(Model(site / "models" / "planes.onnx"), _scene(), stride=UPLOAD_STRIDE)
    assert len(found) > 1
    windows = len(axis_origins(72, 8, UPLOAD_STRIDE)) * len(axis_origins(60, 8, UPLOAD_STRIDE))
    _assert_shows(page, "geo.tif", "planes", found, windows)

    (lon0, lat0), (sx, sy) = GEO_ORIGIN, GEO_SCALE

    def lon_lat(x, y):
        return [lon0 + x * sx, lat0 - y * sy]

    playwright.expect(page.locator("th.geo").first).to_be_visible()
    rows = page.locator("#table tbody tr").all_inner_texts()
    for row, d in zip(rows, found, strict=True):
        lon, lat = (float(v) for v in row.split("\t")[5:7])
        centre = lon_lat(d.x + d.size / 2, d.y + d.size / 2)
        assert [lon, lat] == pytest.approx(centre, abs=1e-6), row

    with page.expect_download() as download:
        page.locator("#geojson").click()
    assert download.value.suggested_filename == "geo.geojson"
    features = json.loads(Path(download.value.path()).read_text())["features"]
    assert len(features) == len(found)
    d, ring = found[0], features[0]["geometry"]["coordinates"][0]
    x0, y0, x1, y1 = d.x, d.y, d.x + d.size, d.y + d.size
    corners = [lon_lat(x0, y0), lon_lat(x0, y1), lon_lat(x1, y1), lon_lat(x1, y0), lon_lat(x0, y0)]
    assert np.allclose(ring, corners, rtol=0, atol=1e-9)
    assert features[0]["properties"]["label"] == "bright"

    # A plain image has no coordinates to show or save.
    page.locator("#file").set_input_files(site / "upload.png")
    page.locator("#scan").click()
    _wait_for_scan(page)
    playwright.expect(page.locator("th.geo").first).to_be_hidden()
    playwright.expect(page.locator("#geojson")).to_be_hidden()


def test_a_geotiff_with_the_wrong_pixel_size_warns_and_a_16_bit_one_is_refused(page, site):
    status = page.locator("#status")
    page.locator("#file").set_input_files(site / "coarse.tif")
    playwright.expect(status).to_contain_text("may miss or invent objects")
    playwright.expect(status).to_have_class(re.compile("error"))
    playwright.expect(page.locator("#upload")).to_be_visible()  # it can still be scanned

    page.locator("#file").set_input_files(site / "deep.tif")
    playwright.expect(status).to_contain_text("has 16 bits per channel")


def _assert_shows_planes(page, title, found):
    noun = "plane" if len(found) == 1 else "plane brightness"  # the label, or the task
    playwright.expect(page.locator("#summary")).to_have_text(
        f"{title}: {len(found)} {noun} found (75x61 px)"
    )
    heads = page.locator("#table thead th").all_inner_texts()
    assert heads[:6] == ["label", "x", "y", "width", "height", "score"]
    rows = [r.split("\t") for r in page.locator("#table tbody tr").all_inner_texts()]
    assert [r[0] for r in rows] == ["plane"] * len(found)
    shown = np.array([[float(v) for v in r[1:6]] for r in rows])
    expected = np.array([[d.x, d.y, d.width, d.height, d.score] for d in found])
    assert shown[:, :4].tolist() == expected[:, :4].tolist()  # the stand-in's are whole or half
    assert np.abs(shown[:, 4] - expected[:, 4]).max() <= 0.0005 + 1e-9  # 3 decimals
    return rows


def test_a_detector_example_shows_its_precomputed_planes(page, site):
    page.locator(".examples button").nth(1).click()
    playwright.expect(page.locator(".examples button small").nth(1)).to_have_text(
        "planes, with the detector"
    )
    peaks = np.fromfile(site / "examples" / "airport.bin", dtype="<f4").reshape(-1, 5)
    found = planes(peaks, "plane", THRESHOLD)
    assert len(found) == 8 and found[0].score == 1.0
    assert [d.score for d in found[2:6]] == [float(np.float32(0.75))] * 4  # the plateau
    rows = _assert_shows_planes(page, "Test airport", found)
    playwright.expect(page.locator("#status")).to_have_text(
        "Longitude and latitude are the image's own."
    )
    (lon0, lat0), (sx, sy) = GEO_ORIGIN, GEO_SCALE
    for row, d in zip(rows, found, strict=True):
        place = [lon0 + d.x * sx, lat0 - d.y * sy]  # of the plane's centre
        assert [float(v) for v in row[6:8]] == pytest.approx(place, abs=1e-6), row
    playwright.expect(page.locator("#model-card")).to_contain_text("recall 1.000, precision 0.500")

    # Planes are peaks, which don't overlap: only the threshold is left to set, down to the
    # floor that peaks are kept from.
    playwright.expect(page.locator("#iou-slider")).to_be_hidden()
    page.locator("#threshold").fill("0.3")
    more = planes(peaks, "plane", 0.3)
    assert len(more) > len(found)
    _assert_shows_planes(page, "Test airport", more)
    assert page.locator("#threshold").get_attribute("min") == str(PEAK_FLOOR)

    # A classifier's example brings its own table and both sliders back.
    page.locator(".examples button").first.click()
    playwright.expect(page.locator("#summary")).to_contain_text("Test scene")
    playwright.expect(page.locator("#iou-slider")).to_be_visible()
    assert page.locator("#table thead th").all_inner_texts()[:5] == [
        "label",
        "x",
        "y",
        "size",
        "score",
    ]
    assert page.locator("#threshold").get_attribute("min") == "0"


def test_an_uploaded_image_is_searched_by_the_detector_in_the_browser(page, site):
    page.locator("#file").set_input_files(site / "airport.tif")
    playwright.expect(page.locator("#stride-row")).to_be_visible()
    page.locator('input[name="task"][value="detector"]').check()
    playwright.expect(page.locator("#stride-row")).to_be_hidden()
    playwright.expect(page.locator("#estimate")).to_have_text(
        "75x61 px: 6 tiles of up to 32x32 px."
    )
    page.locator("#scan").click()
    _wait_for_scan(page)

    detector = Detector(site / "models" / "plane_detector.onnx")
    found = planes(detector.peaks(_airport()), "plane", THRESHOLD)
    assert len(found) == 8
    assert max(d.x for d in found) == 75 and max(d.y for d in found) == 61  # the far edges
    _assert_shows_planes(page, "airport.tif", found)
    playwright.expect(page.locator("#iou-slider")).to_be_hidden()

    # Saved as GeoJSON, a plane is its box around its centre.
    with page.expect_download() as download:
        page.locator("#geojson").click()
    features = json.loads(Path(download.value.path()).read_text())["features"]
    assert len(features) == len(found)
    d, ring = found[0], features[0]["geometry"]["coordinates"][0]
    assert (d.x, d.y, d.width, d.height) == (41, 21, 12, 8)
    (lon0, lat0), (sx, sy) = GEO_ORIGIN, GEO_SCALE
    corners = [(35, 17), (35, 25), (47, 25), (47, 17), (35, 17)]
    assert np.allclose(
        ring, [[lon0 + x * sx, lat0 - y * sy] for x, y in corners], rtol=0, atol=1e-9
    )
    assert features[0]["properties"] == {
        "label": "plane", "x": 41, "y": 21, "width": 12, "height": 8, "score": 1,
    }  # fmt: skip

    # The windows of a classifier come back with their stride.
    page.locator('input[name="task"][value="planes"]').check()
    playwright.expect(page.locator("#stride-row")).to_be_visible()
    playwright.expect(page.locator("#estimate")).to_contain_text("windows")

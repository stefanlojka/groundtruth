"""The web demo's georeferencing (demo/geo.js) against PROJ's numbers and GeoTIFF's rules."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

# (EPSG, x, y, longitude, latitude), converted by pyproj 3 (PROJ); the Rust crate's geo
# module is tested against the same points.
REFERENCE = [
    (32610, 551000.0, 4166000.0, -122.4219357989, 37.6397240601),
    (32610, 500000.0, 0.0, -123.0, 0.0),
    (32610, 166021.0, 4000000.0, -126.7089151868, 36.0872671950),
    (32610, 833978.0, 7000000.0, -116.4034667938, 62.9753857422),
    (32610, 389000.0, 3730000.0, -124.1978071839, 33.7041734619),
    (32611, 384000.0, 3738000.0, -118.2527998097, 33.7757756991),
    (32756, 334000.0, 6252000.0, 151.2055146869, -33.8592617045),
    (32756, 700000.0, 9990000.0, 154.7970550363, -0.0904283392),
    (32633, 500000.0, 9300000.0, 15.0, 83.7483453572),
    (3857, -13627000.0, 4546000.0, -122.4134237670, 37.7630031986),
    (3857, 0.0, 0.0, 0.0, 0.0),
    (3857, 20037508.34, 15000000.0, 179.9999999749, 79.1237548351),
]

UTM_10N = {"ProjectedCSTypeGeoKey": 32610}
TIE = [0, 0, 0, 500000, 4200000, 0]


def _run(points, references, tmp_path):
    case = tmp_path / "case.json"
    case.write_text(json.dumps({"points": points, "references": references}))
    out = subprocess.run(
        [NODE, str(TESTS / "js" / "geo_cli.mjs"), str(case)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return json.loads(out.stdout)


def test_converts_map_coordinates_as_proj_does(tmp_path):
    points = [[epsg, x, y] for epsg, x, y, _, _ in REFERENCE] + [
        [4326, -122.4, 37.6],
        [27700, 1, 2],
    ]
    got = _run(points, [], tmp_path)["points"]
    for (epsg, x, y, lon, lat), (got_lon, got_lat) in zip(REFERENCE, got, strict=False):
        # 1e-8 degrees is about a millimetre.
        assert got_lon == pytest.approx(lon, abs=1e-8), (epsg, x, y)
        assert got_lat == pytest.approx(lat, abs=1e-8), (epsg, x, y)
    assert got[-2] == [-122.4, 37.6]
    assert got[-1] is None  # British National Grid is not converted


def test_reads_georeference_tags_as_the_cli_does(tmp_path):
    references = [
        # A tie point and pixel scale; pixel (10, 20) is 30 m east and 60 m south.
        {"tags": {"tiepoint": TIE, "pixelScale": [3, 3, 0], "geoKeys": UTM_10N}, "pixel": [10, 20]},
        # The same, with the tie point at the centre of the top-left pixel.
        {"tags": {"tiepoint": TIE, "pixelScale": [3, 3, 0],
                  "geoKeys": {**UTM_10N, "GTRasterTypeGeoKey": 2}}, "pixel": [10, 20]},
        # A rotated transformation matrix, in degrees.
        {"tags": {"transformation": [3.4e-5, -2e-7, 0, -122.4, -2e-7, -2.7e-5, 0, 37.6,
                                     0, 0, 0, 0, 0, 0, 0, 1],
                  "geoKeys": {"GeographicTypeGeoKey": 4326}}, "pixel": [100, 200]},
        # A projection without an EPSG code: map coordinates only.
        {"tags": {"tiepoint": TIE, "pixelScale": [3, 3, 0],
                  "geoKeys": {"ProjectedCSTypeGeoKey": 32767}}, "pixel": [0, 0]},
        {"tags": {}, "pixel": [0, 0]},  # no georeference at all
        {"tags": {"tiepoint": TIE * 2, "geoKeys": UTM_10N}, "pixel": [0, 0]},  # control points
        {"tags": {"pixelScale": [3, 3, 0], "geoKeys": UTM_10N}, "pixel": [0, 0]},  # incomplete
    ]  # fmt: skip
    got = _run([], references, tmp_path)["references"]

    assert got[0]["epsg"] == 32610
    assert got[0]["map"] == [500030, 4199940]
    assert got[0]["pixelSizeM"] == pytest.approx(3 / 0.9996, rel=0.005)
    assert got[1]["map"] == [500028.5, 4199941.5]
    lon, lat = got[2]["map"]
    assert got[2]["lonLat"] == [lon, lat]
    assert lon == pytest.approx(-122.4 + 100 * 3.4e-5 - 200 * 2e-7)
    assert lat == pytest.approx(37.6 - 100 * 2e-7 - 200 * 2.7e-5)
    assert got[3] == {"epsg": None, "map": [500000, 4200000], "lonLat": None, "pixelSizeM": None}
    assert got[4] is None
    assert "control points" in got[5]["error"]
    assert got[6] == {"error": "incomplete georeference tags"}

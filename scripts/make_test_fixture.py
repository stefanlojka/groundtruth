"""Build the tiny ONNX model the Rust tests run against.

The "model" scores a tile by its mean brightness: an all-white tile scores 1, an all-black
tile scores 0. That makes the expected output of every Rust test obvious without shipping
trained weights in the repository. It has the same interface as a real export: an input
named ``tiles`` of shape (batch, 3, 8, 8) and an output named ``prob`` of shape (batch,).

It also writes ``brightness_fixed_batch.onnx``, the same graph with the batch dimension
fixed to 1, which the runtime must reject at load time because it always runs batches.

``radar.onnx`` stands in for the radar ship detector: a cell of 2 x 2 pixels scores 0 at
-20 dB in VV and 1 at 0 dB, by its brightest pixel, with the ship in the middle of the cell
and 100 m long. Pixels without data (NaN) score 0.

``optical.onnx`` stands in for the Sentinel-2 ship detector in the same way: a cell scores 0 at
the sea's level in near infrared and 1 at 5, in the network's units.

``planes.onnx`` stands in for the plane detector: a cell scores 0 where its reddest pixel is
0.2 and 1 where it is 1, with the plane in the middle of the cell, in a box of 12 x 8 pixels.

``radar_scene/`` is a scene for either radar model: 128 x 128 pixels of 10 m of noisy sea in
UTM zone 32N, with one ship, brightest amidships, in the middle. ``optical_scene/`` is the same
for either Sentinel-2 model.

    uv run --group sentinel1 python scripts/make_test_fixture.py
"""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image, TiffImagePlugin, TiffTags

TILE_SIZE = 8
OUT_DIR = Path(__file__).resolve().parent.parent / "crates/groundtruth/tests/fixtures"


def build_model(batch: str | int) -> onnx.ModelProto:
    tiles = helper.make_tensor_value_info(
        "tiles", TensorProto.FLOAT, [batch, 3, TILE_SIZE, TILE_SIZE]
    )
    prob = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [batch])
    axes = helper.make_tensor("axes", TensorProto.INT64, [3], np.array([1, 2, 3], dtype=np.int64))
    mean = helper.make_node("ReduceMean", ["tiles", "axes"], ["prob"], keepdims=0)
    graph = helper.make_graph([mean], "brightness", [tiles], [prob], initializer=[axes])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="groundtruth-tests"
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


SHIP = ("ships", [("length_m", "length", 100)])  # every ship is 100 m long
PLANE = ("planes", [("width_px", "width", 12), ("height_px", "height", 8)])


def build_ship_model(name: str, bands: int, band: int, dark: float, bright: float, found=SHIP):
    """A cell scores 0 at ``dark`` in the given band and 1 at ``bright``. ``found`` names the
    output and what it says of every object besides score and offsets: a constant's name,
    its channel's and its value."""
    output, extras = found
    size = ["batch", bands, "height", "width"]
    scene = helper.make_tensor_value_info(name, TensorProto.FLOAT, size)
    shape = ["batch", 3 + len(extras), "h", "w"]
    ships = helper.make_tensor_value_info(output, TensorProto.FLOAT, shape)
    constants = {
        "first": np.array([band], np.int64),
        "second": np.array([band + 1], np.int64),
        "channel": np.array([1], np.int64),
        "dark": np.array(dark, np.float32),
        "range": np.array(bright - dark, np.float32),
        "zero": np.array(0, np.float32),
        "one": np.array(1, np.float32),
        "half": np.array(0.5, np.float32),
    }
    constants |= {constant: np.array(value, np.float32) for constant, _, value in extras}
    node = helper.make_node
    nodes = [
        node("Slice", [name, "first", "second", "channel"], ["one_band"]),
        node("IsNaN", ["one_band"], ["missing"]),
        node("Where", ["missing", "dark", "one_band"], ["known"]),
        node("MaxPool", ["known"], ["brightest"], kernel_shape=[2, 2], strides=[2, 2]),
        node("Sub", ["brightest", "dark"], ["above"]),
        node("Div", ["above", "range"], ["share"]),
        node("Clip", ["share", "zero", "one"], ["score"]),
        node("Mul", ["score", "zero"], ["nothing"]),
        node("Add", ["nothing", "half"], ["offset"]),
        *(node("Add", ["nothing", constant], [channel]) for constant, channel, _ in extras),
        node("Concat", ["score", "offset", "offset", *(e[1] for e in extras)], [output], axis=1),
    ]
    values = [onnx.numpy_helper.from_array(v, k) for k, v in constants.items()]
    graph = helper.make_graph(nodes, output, [scene], [ships], initializer=values)
    opset = [helper.make_opsetid("", 18)]
    model = helper.make_model(graph, opset_imports=opset, producer_name="groundtruth-tests")
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def ship_shape(side: int) -> np.ndarray:
    """A ship heading north-east in the middle of a square scene, 1 amidships, 0 far from it."""
    rows, cols = np.mgrid[:side, :side]
    along, across = (cols - rows) / 2**0.5, (cols + rows - side) / 2**0.5
    return np.exp(-((along / 5) ** 2) - (across / 1.5) ** 2)


def write_radar_scene(folder: Path) -> None:
    side = 128
    rng = np.random.default_rng(0)
    ship = 18 * ship_shape(side)  # below the 0 dB at which every cell of radar.onnx scores 1
    folder.mkdir(exist_ok=True)
    geotags = {
        33550: (10.0, 10.0, 0.0),  # pixel size
        33922: (0.0, 0.0, 0.0, 600_000.0, 6_200_000.0, 0.0),  # the top-left corner's place
        34735: (1, 1, 0, 1, 3072, 0, 1, 32632),  # EPSG:32632
    }
    for name, level in (("VV_dB", -20.0), ("VH_dB", -27.0), ("water", None)):
        if level is None:
            image = Image.fromarray(np.ones((side, side), np.uint8))
        else:
            db = level + rng.normal(0, 1, (side, side)) + ship
            image = Image.fromarray(db.astype(np.float32))
        info = TiffImagePlugin.ImageFileDirectory_v2()
        for tag, value in geotags.items():
            info.tagtype[tag] = TiffTags.SHORT if tag == 34735 else TiffTags.DOUBLE
            info[tag] = value
        path = folder / f"{name}.tif"
        image.save(path, tiffinfo=info, compression="tiff_adobe_deflate")
    (folder / "scene.json").write_text(json.dumps({"start": "2026-12-11T05:32:00Z"}) + "\n")


def write_optical_scene(folder: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    side = 128
    rng = np.random.default_rng(0)
    # The sea's level and noise in B02, B03, B04 and B08, in steps of 5 to keep the file small.
    sea = np.array([1300, 1250, 1150, 1100])[:, None, None]
    image = sea + rng.normal(0, 15, (4, side, side)) + 3000 * ship_shape(side)
    folder.mkdir(exist_ok=True)
    grid = {"driver": "GTiff", "width": side, "height": side, "crs": "EPSG:32632"}
    grid |= {"transform": from_origin(600_000, 6_200_000, 10, 10), "compress": "deflate"}
    with rasterio.open(folder / "image.tif", "w", count=4, dtype="uint16", **grid) as out:
        out.write((image / 5).round().astype(np.uint16) * 5)
    for name in ("clear", "water"):
        with rasterio.open(folder / f"{name}.tif", "w", count=1, dtype="uint8", **grid) as out:
            out.write(np.ones((1, side, side), np.uint8))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(build_model("batch"), OUT_DIR / "brightness.onnx")
    onnx.save(build_model(1), OUT_DIR / "brightness_fixed_batch.onnx")
    sidecar = {
        "schema_version": 1,
        "task": "brightness",
        "positive_label": "bright",
        "negative_label": "dark",
        "tile_size": TILE_SIZE,
        "threshold": 0.5,
        "input": {"name": "tiles", "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
        "output": {"name": "prob", "meaning": "mean brightness of the tile"},
    }
    (OUT_DIR / "brightness.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    onnx.save(build_ship_model("backscatter", 2, 0, -20, 0), OUT_DIR / "radar.onnx")
    radar = {
        "schema_version": 1,
        "kind": "radar-detector",
        "task": "radar brightness",
        "label": "ship",
        "threshold": 0.5,
        "pixel_size_m": 10.0,
        "tile_size": 32,  # smaller than the test scene, so tiles are exercised
        "margin": 8,
        "multiple": 8,
        "stride": 2,
        "input": {"name": "backscatter", "channels": ["VV", "VH"], "unit": "dB"},
        "output": {"name": "ships", "channels": ["score", "offset x", "offset y", "length m"]},
        "credits": ["No training data: made by scripts/make_test_fixture.py"],
    }
    (OUT_DIR / "radar.json").write_text(json.dumps(radar, indent=2) + "\n")
    onnx.save(build_ship_model("scene", 4, 3, 0, 5), OUT_DIR / "optical.onnx")
    optical = radar | {
        "kind": "optical-detector",
        "task": "optical brightness",
        "input": {"name": "scene", "channels": ["B02", "B03", "B04", "B08"]},
    }
    (OUT_DIR / "optical.json").write_text(json.dumps(optical, indent=2) + "\n")
    onnx.save(build_ship_model("scene", 3, 0, 0.2, 1.0, PLANE), OUT_DIR / "planes.onnx")
    planes = radar | {
        "kind": "plane-detector",
        "task": "plane brightness",
        "label": "plane",
        "pixel_size_m": 3.0,
        "input": {"name": "scene", "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
        "output": {
            "name": "planes",
            "channels": ["score", "offset x", "offset y", "width px", "height px"],
        },
    }
    (OUT_DIR / "planes.json").write_text(json.dumps(planes, indent=2) + "\n")
    write_radar_scene(OUT_DIR / "radar_scene")
    write_optical_scene(OUT_DIR / "optical_scene")
    print(f"wrote the brightness, radar, optical and plane models and two scenes in {OUT_DIR}")


if __name__ == "__main__":
    main()

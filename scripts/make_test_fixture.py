"""Build the tiny ONNX model the Rust tests run against.

The "model" scores a tile by its mean brightness: an all-white tile scores 1, an all-black
tile scores 0. That makes the expected output of every Rust test obvious without shipping
trained weights in the repository. It has the same interface as a real export: an input
named ``tiles`` of shape (batch, 3, 8, 8) and an output named ``prob`` of shape (batch,).

    uv run python scripts/make_test_fixture.py
"""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

TILE_SIZE = 8
OUT_DIR = Path(__file__).resolve().parent.parent / "crates/groundtruth/tests/fixtures"


def main() -> None:
    tiles = helper.make_tensor_value_info(
        "tiles", TensorProto.FLOAT, ["batch", 3, TILE_SIZE, TILE_SIZE]
    )
    prob = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch"])
    axes = helper.make_tensor("axes", TensorProto.INT64, [3], np.array([1, 2, 3], dtype=np.int64))
    mean = helper.make_node("ReduceMean", ["tiles", "axes"], ["prob"], keepdims=0)
    graph = helper.make_graph([mean], "brightness", [tiles], [prob], initializer=[axes])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="groundtruth-tests"
    )
    model.ir_version = 9
    onnx.checker.check_model(model)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT_DIR / "brightness.onnx")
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
    print(f"wrote {OUT_DIR / 'brightness.onnx'} and {OUT_DIR / 'brightness.json'}")


if __name__ == "__main__":
    main()

"""Hugging Face Spaces demo: find planes or ships in a satellite image.

Expects the layout that ``scripts/build_space.py`` assembles: ``models/{planes,ships}.onnx``
with their JSON sidecars, and ``examples/*.png``, next to this file.
"""

import time
from pathlib import Path

import gradio as gr
import numpy as np

from scanner import Model, draw_detections, scan, window_count

HERE = Path(__file__).resolve().parent
MODELS = {task: Model(HERE / "models" / f"{task}.onnx") for task in ("planes", "ships")}
COLORS = {"planes": (255, 64, 64), "ships": (64, 224, 255)}  # the Rust CLI's palette
# A free CPU Space scores roughly 100-200 windows a second, so this keeps a scan under
# about half a minute; larger requests are refused with advice instead of timing out.
MAX_WINDOWS = 3000
EXAMPLES = [
    [str(HERE / "examples" / name), task]
    for name, task in [
        ("sfo-gates.png", "planes"),
        ("sfo-terminal.png", "planes"),
        ("sfbay-anchorage.png", "ships"),
        ("sfbay-east.png", "ships"),
    ]
]


def defaults(task: str) -> tuple[dict, dict]:
    """Stride and threshold sliders reset to the model's own defaults."""
    model = MODELS[task]
    size = model.tile_size
    return (
        gr.update(minimum=1, maximum=size, value=max(size // 4, 1), step=1),
        gr.update(value=round(model.threshold, 3)),
    )


def model_card(task: str) -> str:
    meta = MODELS[task].meta
    m = meta["test_metrics"]
    split = meta["dataset"]["splits"]["test"]
    return (
        f"**{task}** · ResNet-18, {meta['tile_size']}x{meta['tile_size']} px tiles · "
        f"held-out test set ({split['tiles']:,} tiles): accuracy {m['accuracy']:.3f}, "
        f"precision {m['precision']:.3f}, recall {m['recall']:.3f}"
    )


def run(image: np.ndarray | None, task: str, stride: int, threshold: float):
    if image is None:
        raise gr.Error("Upload an image or pick one of the examples.")
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    scene = np.ascontiguousarray(image[..., :3], dtype=np.uint8)
    model = MODELS[task]
    height, width = scene.shape[:2]
    size = model.tile_size
    if width < size or height < size:
        raise gr.Error(f"The image is {width}x{height} px; the {task} model needs {size}x{size}.")
    windows = window_count(width, height, size, int(stride))
    if windows > MAX_WINDOWS:
        raise gr.Error(
            f"A {width}x{height} px image needs {windows:,} windows at stride {stride}; this "
            f"demo scans at most {MAX_WINDOWS:,}. Crop the image or raise the stride."
        )
    start = time.perf_counter()
    found = scan(model, scene, stride=int(stride), threshold=float(threshold))
    seconds = time.perf_counter() - start
    annotated = draw_detections(scene, found, COLORS[task])
    rows = [[d.label, d.x, d.y, d.size, round(d.score, 3)] for d in found]
    summary = (
        f"**{len(found)} {task if len(found) != 1 else model.label} found** "
        f"in {seconds:.1f} s · {windows:,} windows of {size}x{size} px at stride {stride}"
    )
    return annotated, summary, rows


with gr.Blocks(title="groundtruth: planes and ships in satellite imagery") as demo:
    gr.Markdown(
        "# groundtruth\n"
        "Finds **planes** or **ships** in 3 m per pixel satellite imagery. A ResNet-18 tile "
        "classifier slides across the image; overlapping hits are merged so each object is "
        "reported once. The models were trained on Planet imagery of California and work "
        "best on similar images: other resolutions or regions need retraining. "
        "[Source code](https://github.com/stefanlojka/groundtruth)"
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Satellite image", type="numpy", image_mode="RGB")
            task = gr.Radio(["planes", "ships"], value="planes", label="Look for")
            card = gr.Markdown(model_card("planes"))
            with gr.Accordion("Options", open=False):
                stride = gr.Slider(1, 20, value=5, step=1, label="Stride (pixels between windows)")
                threshold = gr.Slider(0.0, 1.0, value=round(MODELS["planes"].threshold, 3),
                                      step=0.001, label="Threshold (minimum score)")  # fmt: skip
            button = gr.Button("Scan", variant="primary")
        with gr.Column():
            result = gr.Image(label="Detections", type="numpy", interactive=False)
            summary = gr.Markdown()
            table = gr.Dataframe(headers=["label", "x", "y", "size", "score"], interactive=False)
    gr.Examples(EXAMPLES, inputs=[image, task], label="Examples (crops of the datasets' scenes)")
    gr.Markdown(
        "Example images are crops of sample scenes from "
        "[PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet) and "
        "[ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) by "
        "Robert Hammell, from Planet imagery, licensed under "
        "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Those scenes may "
        "have contributed training tiles, so they show the tool working rather than how well "
        "it generalises; the accuracy figures come from scenes held out of training."
    )

    task.change(defaults, task, [stride, threshold]).then(model_card, task, card)
    button.click(run, [image, task, stride, threshold], [result, summary, table])

if __name__ == "__main__":
    demo.launch()

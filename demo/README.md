---
title: groundtruth
emoji: 🛰️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Find planes and ships in satellite imagery
---

# groundtruth: planes and ships in satellite imagery

Upload a 3 m per pixel satellite image, or pick an example, and choose whether to look for
planes or ships. A ResNet-18 tile classifier scores a window sliding across the image, and
overlapping hits are merged so each object is reported once.

This is the web demo of [groundtruth](https://github.com/stefanlojka/groundtruth), which
trains the models in Python and runs them in Rust. The demo runs the same ONNX models with a
NumPy port of the Rust scanner, which the project's tests check against the Rust command-line
tool, so it reports the same detections.

## Models

| Model  | Tile size | Held-out test accuracy | Training data |
| ------ | --------- | ---------------------- | ------------- |
| planes | 20x20 px  | 0.995 (5,036 tiles)    | [PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet) |
| ships  | 80x80 px  | 1.000 (559 tiles)      | [ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) |

Test tiles come from scenes held out of training. The small ship test set means "no errors in
559 tiles", not a perfect model.

## Limitations

- Trained on Planet imagery of Californian airports and harbours at 3 m per pixel. Other
  resolutions, sensors or regions need retraining; resizing an image does not fix this.
- Boxes have the fixed size of the model's tile. Ships moored along a quay are often missed.
- This free CPU Space scans at most 3,000 windows per image. Crop large scenes, or raise the
  stride in the options.

## Licence and attribution

The code is released under the MIT License. PlanesNet and ShipsNet were assembled by Robert
Hammell from Planet imagery and are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example images are crops
of sample scenes from those datasets and are distributed under the same licence; those scenes
may have contributed training tiles.

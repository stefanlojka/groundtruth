---
title: groundtruth
emoji: 🛰️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
license: other
license_name: mit-no-military
license_link: https://github.com/stefanlojka/groundtruth/blob/main/LICENSE
short_description: Find planes and ships in satellite imagery
---

# groundtruth: planes and ships in satellite imagery

Pick an example scene, or scan your own 3 m per pixel satellite image for planes or ships.
A ResNet-18 tile classifier scores a window sliding across the image, and overlapping hits
are merged so each object is reported once.

This is the web demo of [groundtruth](https://github.com/stefanlojka/groundtruth), which
trains the models in Python and runs them in Rust. Everything runs in your browser:

- **Examples** come with the score of every window computed in advance, so they open
  instantly and download no model. The threshold and overlap sliders re-run detection live.
- **Your own image** is scored with [ONNX Runtime Web](https://onnxruntime.ai), on your GPU
  where the browser supports WebGPU and otherwise on your CPU. The model (about 43 MB)
  downloads on the first scan and is cached by the browser.
- **A GeoTIFF**, such as a Planet visual product, also gets the longitude and latitude of each
  detection, which you can save as GeoJSON. So do the airport and San Francisco Bay
  examples, from the coordinates of the dataset tiles cut from them.

Detection follows the Rust runtime step for step; the project's tests check the page's code
against the Python port of the scanner, and that against the Rust command-line tool.

## Models

| Model  | Tile size | Held-out test accuracy | Training data |
| ------ | --------- | ---------------------- | ------------- |
| planes | 20x20 px  | 0.995 (5,036 tiles)    | [PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet) |
| ships  | 80x80 px  | 1.000 (559 tiles)      | [ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) |

Test tiles come from scenes held out of training. The small ship test set means "no errors in
559 tiles", not a perfect model.

## Limitations

- Trained on Planet imagery of airports and harbors in California at 3 m per pixel. Other
  resolutions, sensors or regions need retraining; resizing an image does not fix this.
- Boxes have the fixed size of the model's tile. Ships moored along a quay are often missed.
- On the GPU of an Apple M1 Pro, a scan covers about 900 (ships) to 2,000 (planes) windows a
  second, and the page scans up to 100,000 windows. Without WebGPU it runs on one CPU thread,
  at 45 to 80 windows a second, and scans up to 20,000. Crop large images, or raise the
  stride.
- GPU scores have been compared with the CPU's only on an Apple M1 Pro, where they agreed to
  within 1e-5. Other GPUs may round differently, which can rarely change a borderline result.

## License and attribution

The code is source-available under
[MIT with a no-military condition](https://github.com/stefanlojka/groundtruth/blob/main/LICENSE):
it may not be used for military purposes, while open source intelligence is allowed. The
condition doesn't cover the models or the example images. PlanesNet and ShipsNet were assembled by Robert
Hammell from Planet imagery and are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example images are sample
scenes from those datasets and are distributed under the same license. The San Francisco
Bay scene supplied training tiles; the airport scene supplied only test tiles, and the Long
Beach scene none.

`models/radar/` holds a ship detector for Sentinel-1 radar scenes, which this page doesn't
use: it is here for the [command-line
tool](https://github.com/stefanlojka/groundtruth#command-line). It is trained on modified
Copernicus Sentinel data (2026) and other sources, credited in `models/radar/ships.json`.

`models/sentinel2/` holds one for Sentinel-2 optical images, also for the command-line tool only.
It learned from ships' position reports in Danish waters. On days it wasn't trained on, it finds
91% of the reporting ships there and 73% in US waters, with about twice as many other
detections. Near Piraeus it was no better than looking for bright spots, in a test weakened by
missing reports. It works only by day, under a clear sky and at least 200 m from land. The [project's
page](https://github.com/stefanlojka/groundtruth#ships-in-sentinel-2-images) has the full
results, and `models/sentinel2/ships.json` the credits.

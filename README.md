# groundtruth

Aircraft and ship detection in satellite imagery, with model training in Python and
inference in Rust.

![Aircraft detected at San Francisco International Airport](docs/planes-scan.jpg)

*Aircraft detected by `groundtruth scan` on a 3 m per pixel scene of San Francisco
International Airport.*

## Overview

groundtruth is an end-to-end machine learning pipeline in two parts:

- **Training (Python, PyTorch).** Fine-tunes two ImageNet-pretrained ResNet-18 classifiers
  on public satellite tile datasets and exports them to ONNX.
- **Inference (Rust, ONNX Runtime).** A library and command-line tool that classify
  individual tiles or scan full scenes with a sliding window, reporting the location and
  confidence of each detection.

The two halves share one contract: an ONNX file containing the network and its
preprocessing, and a JSON file describing how to use it. The Rust side reproduces the
Python scores exactly on CPU, which is verified tile by tile across both datasets.

### Highlights

- 99.5% test accuracy on aircraft and 100% on ships, measured on scenes the models never
  saw during training.
- Leak-free evaluation: data is split by source scene, not by tile.
- Verified numerical parity: the ONNX export matches PyTorch to within 1e-6, and the Rust
  runtime matches the Python ONNX scores exactly.
- Optional hardware acceleration through CoreML, roughly ten times faster on Apple
  Silicon, with the accuracy trade-off measured and documented.
- 95 automated tests across both languages, with linting and formatting enforced in CI.

### Technology

| Area      | Tools                                                             |
| --------- | ----------------------------------------------------------------- |
| Training  | Python 3.11+, PyTorch, torchvision, ONNX, ONNX Runtime            |
| Inference | Rust (2024 edition), `ort`, `image`, `clap`                       |
| Tooling   | uv, ruff, pytest, rustfmt, clippy, GitHub Actions                 |

## Results

Metrics are computed on the held-out test split using the exported ONNX models, the same
files the Rust runtime loads.

| Model  | Test tiles (positive) | Accuracy | Precision | Recall | F1     |
| ------ | --------------------- | -------- | --------- | ------ | ------ |
| planes | 5,036 (1,152)         | 0.9950   | 0.9887    | 0.9896 | 0.9892 |
| ships  | 559 (118)             | 1.0000   | 1.0000    | 1.0000 | 1.0000 |

The ship test split is small, so its result should be read as "no errors in 559 tiles"
and not as evidence of a perfect model. Training takes about three minutes for planes and
under one minute for ships on an Apple M1 Pro.

![Ships detected in San Francisco Bay](docs/ships-scan.jpg)

*Ships detected in San Francisco Bay. Vessels in open water are found reliably; vessels
moored along a quay are a known weakness (see [Limitations](#limitations)).*

## Architecture

```
 Python (training)                                  Rust (inference)
 ─────────────────                                  ────────────────
 download tiles ─► split by scene ─► fine-tune ─►   planes.onnx + planes.json ─► classify tiles
 (Kaggle)          (train/val/test)   ResNet-18     ships.onnx  + ships.json  ─► scan scenes
```

Each model answers a single yes/no question and is trained at the native tile size of its
dataset:

| Model  | Question                    | Tile size | Training data                                                                                |
| ------ | --------------------------- | --------- | -------------------------------------------------------------------------------------------- |
| planes | Does this tile show a plane? | 20×20 px  | [PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet), 32,000 tiles                 |
| ships  | Does this tile show a ship?  | 80×80 px  | [ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery), 4,000 tiles |

Both datasets are drawn from 3 m per pixel Planet imagery of California.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and Rust 1.92 or newer. uv installs
Python 3.14 and all Python dependencies on first use.

```sh
# Train and export (Python)
uv run gt-train download all     # fetch both datasets into data/ (about 290 MB)
uv run gt-train train all        # fine-tune; writes models/planes.pt and models/ships.pt
uv run gt-train export all       # write models/*.onnx and models/*.json

# Run inference (Rust)
cargo build --release
./target/release/groundtruth info models/planes.onnx
./target/release/groundtruth classify -m models/ships.onnx data/ships/tiles
./target/release/groundtruth scan -m models/planes.onnx data/planes/scenes/scene_1.png \
    --device fast --annotate planes.png
```

## Usage

### Command line

`classify` returns one verdict per tile. Arguments may be image files or directories.

```
$ groundtruth classify -m models/ships.onnx tile_a.png tile_b.png
no-ship  0.000  tile_a.png
ship     1.000  tile_b.png
2 tiles: 1 ship, 1 no-ship
```

`scan` slides the model's tile across a scene, keeps every window scoring above the
decision threshold, and merges overlapping windows with non-maximum suppression so that
each object is reported once. Supplying `--model` more than once searches for several
object types in a single run.

```
$ groundtruth scan -m models/ships.onnx data/ships/scenes/sfbay_1.png --device fast
ships: 9 found in 4.4s
label       x       y  size  score
ship     2460    1260    80  1.000
ship     2180     460    80  0.999
...
```

| Option            | Purpose                                                           |
| ----------------- | ----------------------------------------------------------------- |
| `--stride N`      | Pixels between windows (default: a quarter of the tile size)      |
| `--threshold T`   | Minimum score for a detection (default: stored with the model)    |
| `--iou F`         | Overlap above which two detections are merged (default: 0.2)      |
| `--device D`      | `cpu` (default) or `fast`; see [Performance](#performance)        |
| `--annotate FILE` | Save the scene with a frame drawn around each detection           |
| `--json`          | Emit machine-readable output                                      |

### Web demo

`demo/` is a static web page, published as a Hugging Face Space:
[stefanlojka/groundtruth](https://huggingface.co/spaces/stefanlojka/groundtruth). It runs
entirely in the browser:

- Example scenes ship with the score of every window, computed at build time, so they open
  instantly without a model; the threshold and overlap sliders re-run detection live.
- An uploaded image is scored with ONNX Runtime Web, which downloads the model on first use.

`demo/detect.js` follows the Rust runtime's detection step, and the tests check it against
`demo/scanner.py`, a NumPy port of the scanner that is itself checked against the Rust CLI.

```sh
uv run python scripts/build_space.py     # assemble dist/space: page, models, scored examples
python3 -m http.server -d dist/space     # try it at http://localhost:8000
hf upload <user>/<space> dist/space . --repo-type space --exclude .groundtruth-space
```

### Library

```rust
use groundtruth::{Classifier, Device, ScanOptions};

let mut ships = Classifier::load_on("models/ships.onnx", Device::Accelerated)?;
let scene = image::open("harbour.png")?.to_rgb8();
for hit in ships.scan(&scene, &ScanOptions::default())? {
    println!("{} at ({}, {}), score {:.2}", hit.label, hit.x, hit.y, hit.score);
}
```

## Performance

Scan times on an Apple M1 Pro:

| Scene                          | Windows | `--device cpu` | `--device fast` |
| ------------------------------ | ------- | -------------- | --------------- |
| `sfbay_1.png`, ships model     | 11,954  | 45 s           | 4 s             |
| `scene_1.png`, planes model    | 54,450  | 189 s          | 15 s            |

- **`cpu`** (default) runs in full 32-bit precision. Its scores are identical to those
  computed in Python at export time, so the results table applies exactly.
- **`fast`** delegates to Apple's CoreML, which is roughly ten times faster but computes
  at reduced precision. Scores of borderline tiles shift by up to 0.03. Across all 36,000
  dataset tiles this changed 3 verdicts, all in the planes dataset.

## Engineering decisions

- **Scene-based data split.** Tiles cut from the same satellite pass are near-duplicates.
  A random per-tile split would place them in both training and test data and inflate the
  metrics, so each scene is assigned wholly to train (70%), validation (15%) or test
  (15%) by a stable hash of its identifier.
- **Preprocessing inside the model graph.** Upscaling and ImageNet normalisation are
  exported as part of the ONNX graph. The Rust side only crops pixels and scales them to
  the 0–1 range, which removes the usual risk of training and serving preprocessing
  drifting apart.
- **Decision threshold stored with the model.** The threshold is selected on validation
  data to maximise F1, frozen before test evaluation, and written to the JSON sidecar
  together with the tile size and labels.
- **Verified export.** `gt-train export` runs the ONNX file through ONNX Runtime and
  fails if its output differs from PyTorch by more than 1e-4.
- **Explicit execution device.** The `ort` crate selects a hardware accelerator by
  default, which silently changes model outputs. This project always sets the device
  explicitly and defaults to the reproducible one.

## Testing and quality

| Suite  | Scope                                                                                    |
| ------ | ---------------------------------------------------------------------------------------- |
| Python | 58 tests: data parsing and splitting, metrics, model, CLI, cross-language parity (model scores, and the web demo's detection against the Python scanner and the Rust CLI), and a full train-and-export run on a synthetic dataset |
| Rust   | 37 tests: window geometry, non-maximum suppression, metadata/shape validation, CLI end-to-end, and inference through ONNX Runtime |

The Rust integration tests run against a 172-byte ONNX model that scores a tile by its
mean brightness, so the suite needs neither trained weights nor downloaded data.

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
cargo test
cargo clippy --all-targets -- -D warnings && cargo fmt --all --check
```

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs the same checks on every push
and pull request.

## Limitations

- **Sample scenes overlap the training data.** The scenes bundled with the datasets are
  likely the source of some training tiles. Scans of them demonstrate the tool but are
  not evidence of generalisation; the results table, computed on held-out scenes, is.
- **Narrow domain.** The models were trained on 3 m per pixel imagery of Californian
  airports and harbours. Other resolutions, sensors or regions require retraining.
- **Classifier, not detector.** A sliding window over a binary classifier yields
  fixed-size boxes and one class per model. Ships moored along a quay are often missed,
  because the positive training examples are mostly ships in open water.

### Possible extensions

- Hard-negative mining: retrain on false positives collected from full-scene scans.
- GeoTIFF input, with detections reported in geographic coordinates.
- A dedicated object detection model for variable-size and oriented bounding boxes.

## Project structure

```
python/groundtruth/     training package: data, model, train, metrics, export, cli
tests/                  Python test suite
crates/groundtruth/     Rust library: model loading, tile classification, scene scanning
crates/groundtruth-cli/ the `groundtruth` command-line tool
demo/                   static web demo for Hugging Face Spaces (ONNX Runtime Web)
scripts/                ONNX test fixture generator; Space builder for the demo
docs/                   images used in this README
data/, models/, dist/   datasets, trained models and the built Space (not tracked in git)
```

`gt-train train` also accepts `--arch mobilenet_v3_small` for a lighter network, along
with `--epochs`, `--seed` and learning-rate options; see `uv run gt-train train --help`.

## Licence and attribution

The code is released under the [MIT License](LICENSE).

PlanesNet and ShipsNet were assembled by Robert Hammell from Planet imagery and are
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The images
in `docs/` are derived from sample scenes in those datasets and are distributed under the
same licence.

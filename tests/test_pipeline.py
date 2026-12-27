"""End-to-end: train on a synthetic dataset, save, reload, export, and check the files."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from groundtruth import export as export_mod
from groundtruth.data import load_tiles
from groundtruth.export import export, export_onnx, onnx_scores
from groundtruth.model import ProbabilityModel, TileClassifier
from groundtruth.train import (
    TrainConfig,
    load_checkpoint,
    predict,
    save_checkpoint,
    to_model_input,
    train,
)


def test_export_matches_pytorch_for_any_batch_size(tmp_path):
    torch.manual_seed(0)
    model = ProbabilityModel(TileClassifier(input_size=32, pretrained=False)).eval()
    onnx_path = tmp_path / "model.onnx"
    export_onnx(model, 20, onnx_path)

    # Weights are stored inside the one file, not in a side file next to it.
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]
    rng = np.random.default_rng(0)
    for batch in (1, 5):
        images = rng.integers(0, 256, size=(batch, 20, 20, 3), dtype=np.uint8)
        with torch.no_grad():
            expected = model(to_model_input(torch.from_numpy(images))).numpy()
        np.testing.assert_allclose(onnx_scores(onnx_path, images), expected, atol=1e-5)


def test_an_exported_model_names_no_file_of_this_computer(tmp_path):
    # The exporter notes at each node where in the source it came from, with full paths.
    model = ProbabilityModel(TileClassifier(input_size=32, pretrained=False)).eval()
    onnx_path = tmp_path / "model.onnx"
    export_onnx(model, 20, onnx_path)
    data = onnx_path.read_bytes()
    for folder in (Path(export_mod.__file__).parent, Path(torch.__file__).parent, Path.home()):
        assert str(folder).encode() not in data, folder
    assert b"stack_trace" not in data


def test_train_save_load_export(synthetic_planes, tmp_path):
    models_dir = tmp_path / "models"
    config = TrainConfig(
        task="planes",
        input_size=32,
        epochs=3,
        batch_size=16,
        device="cpu",
        pretrained=False,
    )
    lines = []
    result = train(config, synthetic_planes, log=lines.append)

    assert len(result.history) == 3
    assert sum(s["tiles"] for s in result.split_sizes.values()) == 240
    # Bright square versus dark tile is easy even for an untrained network.
    assert result.test.average_precision > 0.9
    assert 0.0 <= result.threshold <= 1.0

    save_checkpoint(result, models_dir)
    model, checkpoint = load_checkpoint(models_dir, "planes")
    assert checkpoint["config"]["input_size"] == 32
    tiles = load_tiles("planes", synthetic_planes)
    test_images, _ = tiles.subset("test")
    reloaded_scores, _ = predict(model, torch.from_numpy(test_images))

    onnx_path, sidecar_path = export("planes", synthetic_planes, models_dir, log=lines.append)
    np.testing.assert_allclose(onnx_scores(onnx_path, test_images), reloaded_scores, atol=1e-4)

    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["schema_version"] == 1
    assert sidecar["tile_size"] == 20
    assert sidecar["positive_label"] == "plane"
    assert sidecar["input"]["name"] == "tiles"
    assert sidecar["output"]["name"] == "prob"
    assert sidecar["threshold"] == checkpoint["threshold"]
    assert sidecar["backbone_input_size"] == 32
    assert set(sidecar["test_metrics"]) >= {"accuracy", "precision", "recall", "f1"}


def test_train_validates_config_and_decouples_split_seed(synthetic_planes):
    with pytest.raises(ValueError, match="epochs"):
        train(TrainConfig(task="planes", epochs=0, device="cpu"), synthetic_planes)
    with pytest.raises(ValueError, match="batch_size"):
        train(TrainConfig(task="planes", batch_size=1, device="cpu"), synthetic_planes)

    r1 = train(
        TrainConfig(
            task="planes",
            input_size=32,
            epochs=1,
            batch_size=16,
            seed=1,
            split_seed=0,
            device="cpu",
            pretrained=False,
        ),
        synthetic_planes,
        log=lambda _: None,
    )
    r2 = train(
        TrainConfig(
            task="planes",
            input_size=32,
            epochs=1,
            batch_size=16,
            seed=2,
            split_seed=0,
            device="cpu",
            pretrained=False,
        ),
        synthetic_planes,
        log=lambda _: None,
    )
    assert r1.split_sizes == r2.split_sizes


def test_export_does_not_leave_broken_onnx_on_parity_failure(
    synthetic_planes, tmp_path, monkeypatch
):
    models_dir = tmp_path / "models"
    result = train(
        TrainConfig(
            task="planes", input_size=32, epochs=1, batch_size=16, device="cpu", pretrained=False
        ),
        synthetic_planes,
        log=lambda _: None,
    )
    save_checkpoint(result, models_dir)

    monkeypatch.setattr(
        export_mod,
        "_session_scores",
        lambda _session, imgs, _batch=512: np.full(len(imgs), -99.0, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="ONNX output differs"):
        export("planes", synthetic_planes, models_dir, log=lambda _: None)

    assert not (models_dir / "planes.onnx").exists()
    assert not (models_dir / "planes.json").exists()
    assert not list(models_dir.glob("*.part"))

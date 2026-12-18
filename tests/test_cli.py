"""Tests for the ``gt-train`` CLI."""

from pathlib import Path

import pytest

from groundtruth.cli import build_parser, format_metrics, main
from groundtruth.metrics import Metrics


def test_global_dirs_accepted_before_or_after_subcommand():
    parser = build_parser()

    before = parser.parse_args(["--data-dir", "d1", "--models-dir", "m1", "export", "planes"])
    assert before.data_dir == Path("d1")
    assert before.models_dir == Path("m1")

    after = parser.parse_args(["export", "planes", "--data-dir", "d2", "--models-dir", "m2"])
    assert after.data_dir == Path("d2")
    assert after.models_dir == Path("m2")

    train_args = parser.parse_args(["train", "ships", "--seed", "3", "--split-seed", "7"])
    assert train_args.seed == 3
    assert train_args.split_seed == 7


def test_format_metrics_includes_key_fields():
    m = Metrics(
        threshold=0.5,
        accuracy=0.95,
        precision=0.9,
        recall=0.8,
        f1=0.847,
        average_precision=0.92,
        roc_auc=0.98,
        true_positives=8,
        false_positives=1,
        true_negatives=10,
        false_negatives=2,
    )
    text = format_metrics("test", m)
    assert "test (threshold 0.500)" in text
    assert "accuracy 0.9500" in text
    assert "TP 8  FP 1  TN 10  FN 2" in text


def test_cli_train_evaluate_export_roundtrip(synthetic_planes, tmp_path, capsys):
    models_dir = tmp_path / "models"
    main(
        [
            "train",
            "planes",
            "--data-dir",
            str(synthetic_planes),
            "--models-dir",
            str(models_dir),
            "--input-size",
            "32",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--device",
            "cpu",
            "--from-scratch",
        ]
    )
    assert (models_dir / "planes.pt").exists()

    main(
        [
            "evaluate",
            "planes",
            "--data-dir",
            str(synthetic_planes),
            "--models-dir",
            str(models_dir),
            "--device",
            "cpu",
        ]
    )
    out = capsys.readouterr().out
    assert "planes: resnet18" in out
    assert "val (threshold" in out
    assert "test (threshold" in out

    with pytest.raises(SystemExit):
        main(
            [
                "evaluate",
                "planes",
                "--data-dir",
                str(synthetic_planes),
                "--models-dir",
                str(models_dir),
                "--threshold",
                "1.5",
            ]
        )

    main(
        [
            "export",
            "planes",
            "--data-dir",
            str(synthetic_planes),
            "--models-dir",
            str(models_dir),
        ]
    )
    assert (models_dir / "planes.onnx").exists()
    assert (models_dir / "planes.json").exists()

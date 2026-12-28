"""``gt-train``: download data, fine-tune, evaluate and export."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DATASETS
from .metrics import Metrics
from .model import ARCHITECTURES

TASKS = sorted(DATASETS)


def format_metrics(title: str, m: Metrics) -> str:
    return (
        f"{title} (threshold {m.threshold:.3f})\n"
        f"  accuracy {m.accuracy:.4f}   precision {m.precision:.4f}   "
        f"recall {m.recall:.4f}   F1 {m.f1:.4f}\n"
        f"  average precision {m.average_precision:.4f}   ROC AUC {m.roc_auc:.4f}\n"
        f"  TP {m.true_positives}  FP {m.false_positives}  "
        f"TN {m.true_negatives}  FN {m.false_negatives}"
    )


def _tasks(choice: str) -> list[str]:
    return TASKS if choice == "all" else [choice]


def cmd_download(args: argparse.Namespace) -> None:
    from .data import download

    for task in _tasks(args.task):
        print(f"downloading {task} ...")
        out = download(task, args.data_dir, force=args.force)
        tiles = sum(1 for _ in (out / "tiles").glob("*.png"))
        scenes = sum(1 for _ in (out / "scenes").glob("*.png"))
        print(f"  {out}: {tiles} tiles, {scenes} scenes")


def cmd_train(args: argparse.Namespace) -> None:
    from .train import TrainConfig, save_checkpoint, train

    for task in _tasks(args.task):
        config = TrainConfig(
            task=task,
            arch=args.arch,
            input_size=args.input_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            head_lr=args.head_lr,
            body_lr=args.body_lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            split_seed=args.split_seed,
            device=args.device,
            pretrained=not args.from_scratch,
            rareplanes=args.rareplanes,
        )
        result = train(config, args.data_dir)
        path = save_checkpoint(result, args.models_dir)
        print(format_metrics("validation", result.val))
        print(format_metrics("test", result.test))
        print(f"saved {path}")


def cmd_train_detector(args: argparse.Namespace) -> None:
    from .detector import DetectorConfig, save_detector, train_detector

    config = DetectorConfig(
        epochs=args.epochs,
        crops_per_epoch=args.crops_per_epoch,
        planesnet_share=args.planesnet_share,
        planet_share=args.planet_share,
        seed=args.seed,
        device=args.device,
    )
    result = train_detector(
        config,
        args.data_dir / "rareplanes" / "3m",
        more_scenes=(args.data_dir / "earthview" / "3m",) if args.earthview else (),
        tiles_dir=args.data_dir,
        planet_dir=args.data_dir / "planet",
    )
    trained_on = ["rareplanes"]
    trained_on += ["planesnet"] if args.planesnet_share > 0 else []
    trained_on += ["planet"] if args.planet_share > 0 else []
    trained_on += ["earthview"] if args.earthview else []
    path = save_detector(result, args.models_dir / "plane_detector.pt", tuple(trained_on))
    print(f"saved {path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    import torch

    from . import metrics as M
    from .data import load_tiles
    from .train import load_checkpoint, pick_device, predict

    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        raise SystemExit(f"error: --threshold must be between 0 and 1, got {args.threshold}")

    device = pick_device(args.device)
    for task in _tasks(args.task):
        model, checkpoint = load_checkpoint(args.models_dir, task)
        model = model.to(device)
        tiles = load_tiles(task, args.data_dir)
        cfg = checkpoint["config"]
        split_seed = cfg.get("split_seed", cfg["seed"])
        threshold = checkpoint["threshold"] if args.threshold is None else args.threshold
        print(f"{task}: {cfg['arch']}")
        for split in ("val", "test"):
            images, labels = tiles.subset(split, split_seed)
            scores, _ = predict(model, torch.from_numpy(images).to(device))
            print(format_metrics(split, M.evaluate(labels, scores, threshold)))


def cmd_export(args: argparse.Namespace) -> None:
    from .export import export

    for task in _tasks(args.task):
        onnx_path, sidecar_path = export(task, args.data_dir, args.models_dir)
        print(f"wrote {onnx_path} and {sidecar_path}")


def cmd_export_detector(args: argparse.Namespace) -> None:
    from .export import export_detector

    checkpoint = args.checkpoint or args.models_dir / "plane_detector.pt"
    try:
        paths = export_detector(checkpoint, checkpoint.with_suffix(".onnx"), args.trained_on)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from None
    print("wrote {} and {}".format(*paths))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gt-train", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="default: data")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="default: models")

    # Also accept --data-dir / --models-dir after the subcommand name.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=argparse.SUPPRESS, help="default: data")
    common.add_argument(
        "--models-dir", type=Path, default=argparse.SUPPRESS, help="default: models"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    def task_argument(p: argparse.ArgumentParser) -> None:
        p.add_argument("task", choices=[*TASKS, "all"], help="which dataset/model")

    p = sub.add_parser("download", parents=[common], help="fetch and unpack a dataset")
    task_argument(p)
    p.add_argument("--force", action="store_true", help="download again even if present")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser(
        "train", parents=[common], help="fine-tune a classifier and save a checkpoint"
    )
    task_argument(p)
    p.add_argument("--arch", choices=ARCHITECTURES, default="resnet18")
    p.add_argument("--input-size", type=int, help="side length the backbone sees")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--head-lr", type=float, default=2e-3)
    p.add_argument("--body-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0, help="training RNG seed")
    p.add_argument("--split-seed", type=int, default=0, help="scene split seed")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--from-scratch", action="store_true", help="skip the ImageNet weights")
    p.add_argument(
        "--rareplanes",
        action="store_true",
        help="planes: also train on tiles cut from the RarePlanes scenes (scripts/rareplanes.py)",
    )
    p.set_defaults(func=cmd_train)

    p = sub.add_parser(
        "train-detector",
        parents=[common],
        help="train the plane detector on the RarePlanes scenes",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--crops-per-epoch", type=int, default=3000)
    p.add_argument(
        "--planesnet-share",
        type=float,
        default=0.3,
        help="share of crops made of PlanesNet training tiles (real PlanetScope pixels); "
        "default: 0.3",
    )
    p.add_argument(
        "--planet-share",
        type=float,
        default=0.0,
        help="share of crops cut from PlanetScope scenes labeled by scripts/planet_labels.py",
    )
    p.add_argument(
        "--earthview",
        action="store_true",
        help="also train on the EarthView training scenes labeled with scripts/earthview.py",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.set_defaults(func=cmd_train_detector)

    p = sub.add_parser("evaluate", parents=[common], help="report metrics for a saved checkpoint")
    task_argument(p)
    p.add_argument("--threshold", type=float, help="override the saved decision threshold")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", parents=[common], help="write the ONNX model and its JSON sidecar")
    task_argument(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser(
        "export-detector",
        parents=[common],
        help="write the plane detector's ONNX model and its JSON sidecar",
    )
    p.add_argument("--checkpoint", type=Path, help="default: plane_detector.pt in --models-dir")
    p.add_argument(
        "--trained-on",
        nargs="+",
        metavar="DATASET",
        help="the datasets to credit (rareplanes, planesnet, planet, earthview), for a "
        "checkpoint saved before these were recorded",
    )
    p.set_defaults(func=cmd_export_detector)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

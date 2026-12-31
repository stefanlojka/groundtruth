"""Count the planes at one airport on every day it was imaged, on the ground all days show.

    uv run python scripts/plane_counts.py HND data/earthview/3m/test data/earthview_series/3m/test

The scenes of an airport share one grid (scripts/earthview.py), but each day's images cover
a different part of it, so counts of whole scenes can't be compared. This counts only the
detections on ground that every day's scene covers. Clouds hide planes, and nothing here
looks for clouds: check each scene and leave cloudy days out with --without.

Where a day's scene is labeled, it also gives the planes labeled on that ground and what
the detector made of them: found, missed, detections on aircraft too small to count, and
other detections.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from groundtruth.scenes import Scene, load_scene, match  # noqa: E402


@dataclass
class Day:
    scene: Scene
    acquired: str  # 2022-11-12
    passes: list[str]  # 20221112_010654: day and time (UTC) of each satellite pass
    labeled: bool
    grid: tuple[float, ...]

    @property
    def times(self) -> str:
        """The passes' times of day, UTC, as 01:06."""
        clocks = sorted({p.split("_")[1][:4] for p in self.passes if "_" in p})
        return ", ".join(f"{c[:2]}:{c[2:]}" for c in clocks)


def load_days(folders: list[Path], location: str, without: tuple[str, ...] = ()) -> list[Day]:
    """The location's scenes in the folders, oldest first, leaving out the days ``without``."""
    days = []
    for path in sorted(p for folder in folders for p in Path(folder).glob("*.json")):
        info = json.loads(path.read_text())
        if info.get("location") != location or info.get("acquired") in without:
            continue
        grid = (*info.get("transform", ()), info.get("epsg"))
        passes = list(info.get("source", []))
        days.append(
            Day(load_scene(path), info["acquired"], passes, bool(info.get("labeled")), grid)
        )
    days.sort(key=lambda d: d.acquired)
    dates = [d.acquired for d in days]
    if len(set(dates)) < len(dates):
        raise SystemExit(f"two scenes of {location} are from the same day: {dates}")
    return days


def shown(image: np.ndarray) -> np.ndarray:
    """True where the scene has a picture. Pixels a scene does not cover are black, and so
    are a few dark ones inside the picture: only the black that reaches the scene's edge
    through black pixels is ground the capture does not show."""
    black = ~image.any(2)
    outside = np.zeros_like(black)
    outside[[0, -1], :] = black[[0, -1], :]
    outside[:, [0, -1]] = black[:, [0, -1]]
    height, width = black.shape
    front = np.flatnonzero(outside)
    while len(front):
        rows, cols = np.divmod(front, width)
        rows = np.concatenate([rows - 1, rows + 1, rows, rows])
        cols = np.concatenate([cols, cols, cols - 1, cols + 1])
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows, cols = rows[inside], cols[inside]
        new = black[rows, cols] & ~outside[rows, cols]
        outside[rows[new], cols[new]] = True
        front = np.unique(rows[new] * width + cols[new])
    return ~outside


def shared_ground(days: list[Day]) -> np.ndarray:
    """True where every day's scene has a picture."""
    first = days[0]
    for day in days[1:]:
        if day.grid != first.grid or day.scene.image.shape != first.scene.image.shape:
            raise SystemExit(
                f"{day.scene.image_id} and {first.scene.image_id} are not on the same grid"
            )
    return np.all([shown(d.scene.image) for d in days], axis=0)


def on_ground(points: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Which of the points ``(N, 2)``, x and y in pixels, lie on the ground."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    cols, rows = np.floor(points).astype(int).T
    inside = (rows >= 0) & (cols >= 0) & (rows < ground.shape[0]) & (cols < ground.shape[1])
    result = np.zeros(len(points), bool)
    result[inside] = ground[rows[inside], cols[inside]]
    return result


def count_day(
    day: Day, centres: np.ndarray, scores: np.ndarray, threshold: float, ground: np.ndarray
) -> dict:
    """The day's count on the shared ground and, for a labeled scene, its comparison with
    the labels there."""
    centres = np.asarray(centres, np.float64).reshape(-1, 2)
    scores = np.asarray(scores, np.float64).reshape(-1)
    keep = (scores >= threshold) & on_ground(centres, ground)
    row = {"day": day.acquired, "time_utc": day.times, "count": int(keep.sum())}
    row["covered"] = round(float(day.scene.image.any(2).mean()), 3)
    if day.labeled:
        scene = day.scene
        there = on_ground(scene.centres, ground) if len(scene.boxes) else np.zeros(0, bool)
        part = Scene(
            scene.image_id,
            scene.location,
            scene.split,
            scene.image,
            scene.boxes[there],
            scene.lengths[there],
        )
        result = match(centres[keep], scores[keep], part)
        found, small = int(result.found.sum()), int(result.ignored.sum())
        row |= {
            "planes": result.targets,
            "found": found,
            "missed": result.targets - found,
            "on_small": small,
            "other": row["count"] - found - small,
        }
    return row


def report(rows: list[dict], ground: np.ndarray, pixel_m: float = 3.0) -> str:
    lines = [
        f"ground every day shows: {ground.mean():.0%} of the scene,"
        f" {ground.sum() * pixel_m**2 / 1e6:.1f} km2",
        "day         time UTC  covered  count  planes  found  missed  on small  other",
    ]
    for row in rows:
        line = f"{row['day']}  {row['time_utc']:>8}  {row['covered']:>7.0%}  {row['count']:>5}"
        if "planes" in row:
            line += (
                f"  {row['planes']:>6}  {row['found']:>5}  {row['missed']:>6}"
                f"  {row['on_small']:>8}  {row['other']:>5}"
            )
        lines.append(line)
    counts = [row["count"] for row in rows]
    lines.append(f"counts: {min(counts)} to {max(counts)}, median {np.median(counts):.0f}")
    checked = [row for row in rows if "planes" in row]
    if checked:
        differences = [row["count"] - row["planes"] for row in checked]
        lines.append(
            f"{len(checked)} labeled days: count minus labeled planes"
            f" {min(differences):+d} to {max(differences):+d}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("location", help="the scenes' location, such as HND")
    parser.add_argument("folders", nargs="+", type=Path, help="folders of scenes (JSON and PNG)")
    parser.add_argument(
        "--without",
        nargs="+",
        default=[],
        metavar="DAY",
        help="days to leave out, such as 2022-08-15: a scene under cloud hides planes",
    )
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "plane_detector.pt")
    parser.add_argument("--threshold", type=float, help="default: the detector's own")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", type=Path, help="write the counts and detections as JSON")
    args = parser.parse_args(argv)

    from groundtruth.detector import load_detector, scene_detections
    from groundtruth.train import pick_device

    days = load_days(args.folders, args.location, tuple(args.without))
    if len(days) < 2:
        raise SystemExit(f"{len(days)} scenes of {args.location} in the folders; two are needed")
    ground = shared_ground(days)
    device = pick_device(args.device)
    model, checkpoint = load_detector(args.detector)
    model = model.to(device)
    threshold = args.threshold if args.threshold is not None else checkpoint["threshold"]
    rows, detections = [], {}
    for day in days:
        centres, scores = scene_detections(model, day.scene.image, device, floor=threshold)
        rows.append(count_day(day, centres, scores, threshold, ground))
        keep = on_ground(centres, ground)
        detections[day.scene.image_id] = {
            "centres": np.asarray(centres)[keep].round(2).tolist(),
            "scores": np.asarray(scores)[keep].round(4).tolist(),
        }
    print(f"{args.location}: {len(days)} days, threshold {threshold:.3f}")
    print(report(rows, ground))
    if args.save:
        saved = {"location": args.location, "threshold": threshold, "days": rows}
        saved |= {"shared_ground": round(float(ground.mean()), 4), "detections": detections}
        args.save.write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()

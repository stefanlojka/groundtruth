"""Count the large ships at one place on every clear day Sentinel-2 passed over it.

    S="uv run --group sentinel1 python scripts/ship_counts.py"
    $S fetch 2019-07-01 2022-12-31 --bbox -118.30 33.50 -117.95 33.77 \
        --out data/sentinel2/counts/san_pedro_bay
    $S report data/sentinel2/counts/san_pedro_bay --usual 2019-07-01 2020-06-30

`fetch` reads only the window from Microsoft's Planetary Computer, pass by pass: first the
scene classification, and the bands only if enough of the window's open sea is clear. Each
clear pass is searched by `groundtruth optical`, whose report is kept (with the checksums of
what it read); the image is deleted unless --keep is given. A run that stops goes on where it
stopped.

`report` counts, for each day, the detections with an estimated length of at least
--length: small boats mostly don't report by AIS, so they can't be checked, and waves and
foam are small too. Of two detections within 200 m only the better counts, and places with
a detection of any length on most days (platforms, moles) are left out. With --usual it
sets the usual range on the days of that period and marks the months whose median count
lies above it.

The count is not a number of ships: on two days off Los Angeles it was 22 and 22 where 24
and 18 ships of that length reported by AIS, and lengths are estimates.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentinel1_ais import COAST_M, HTTP_OPTIONS, STAC, _get_json, open_sea, water_mask  # noqa: E402
from sentinel2_ais import (  # noqa: E402
    BANDS,
    PIXEL_M,
    clear_mask,
    pass_times,
    pick_pass,
    read_layers,
    window_grid,
    write_scene,
)
from sentinel2_detector import clear_sky  # noqa: E402

MODEL = ROOT / "models" / "sentinel2" / "ships.onnx"
BINARY = ROOT / "target" / "release" / "groundtruth"
COVERED = 0.99  # a pass has to show this share of the window
CLEAR = 0.9  # and this share of its open sea has to be clear
LENGTH_M = 100.0  # the shortest estimated length that is counted
TWICE_M = 200.0  # two detections this close are one ship
FIXED_M = 50.0  # a fixed place has a detection this close
FIXED_SHARE = 0.8  # on this share of the days
FIXED_DAYS = 10  # with fewer days than this, no place is taken as fixed
FLOOR = 0.05  # reports keep detections down to this score; the count uses the model's own
SPREADS = 3 * 1.4826  # above the usual median, in median distances from it
AT_LEAST = 5.0  # and at least this many above it


# --- the passes -----------------------------------------------------------------------


def passes(start: str, end: str, bbox: list[float], covered: float = COVERED) -> dict[str, tuple]:
    """The pass of each day from ``start`` to ``end`` that shows ``covered`` of ``bbox``:
    ``{day: (tiles, share)}`` as ``pick_pass`` gives them, in order of day."""
    body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 100}
    body["datetime"] = f"{start}T00:00:00Z/{end}T23:59:59Z"
    by_day: dict[str, list[dict]] = {}
    while body:
        page = _get_json(f"{STAC}/search", body)
        for item in page["features"]:
            by_day.setdefault(item["properties"]["datetime"][:10], []).append(item)
        following = [link for link in page.get("links", []) if link.get("rel") == "next"]
        if not following or not page["features"]:
            break
        link = following[0]
        body = {**body, **link["body"]} if link.get("merge") else link["body"]
    found = {}
    for day in sorted(by_day):
        tiles, share = pick_pass(by_day[day], bbox)
        if tiles and share >= covered:
            found[day] = (tiles, share)
    return found


def search(scene: Path, model: Path, binary: Path, floor: float) -> dict:
    """What `groundtruth optical` finds in a scene folder down to the score ``floor``: its
    report. Those above the model's own threshold are the same as in a search at it."""
    if not binary.exists():
        sys.exit(f"{binary} is missing: build it with `cargo build --release`")
    command = [str(binary), "optical", "-m", str(model), str(scene), "--json"]
    command += ["--threshold", str(floor)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"groundtruth optical failed on {scene}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def fetch_day(day, tiles, share, grid, water, out: Path, args) -> dict:
    """Look at one pass: its clear share, and if that is enough, the ships found in it."""
    import rasterio

    zone, crs, transform, shape = grid
    with rasterio.Env(**HTTP_OPTIONS):
        (classes,) = read_layers(tiles, ("SCL",), zone, crs, transform, shape)
        clear = clear_mask(classes)
        sea = open_sea(water, COAST_M)
        row = {
            "day": day,
            "items": sorted(t["id"] for t in tiles.values()),
            "covered": round(share, 3),
            "clear": round(float(clear_sky(clear)[sea].mean()), 3),
        }
        row["counted"] = row["clear"] >= args.clear
        if not row["counted"]:
            return row
        image = np.stack(read_layers(tiles, BANDS, zone, crs, transform, shape))
    first, last = pass_times(tiles, zone, transform, shape)
    row["seen"] = [first.isoformat(), last.isoformat()]
    scene = out / "scenes" / day
    write_scene(scene, image, clear, water, crs, transform)
    report = search(scene, args.model, args.binary, args.floor)
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / f"{day}.json").write_text(json.dumps(report))
    row["megabytes"] = round(sum(f.stat().st_size for f in scene.iterdir()) / 1e6, 1)
    if not args.keep:
        shutil.rmtree(scene)
    return row


def fetch(args) -> None:
    import rasterio

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = out / "days.json"
    threshold = json.loads(args.model.with_suffix(".json").read_text())["threshold"]
    new = {"bbox": args.bbox, "threshold": threshold, "floor": args.floor, "days": []}
    known = json.loads(index.read_text()) if index.exists() else new
    if any(known[key] != new[key] for key in ("bbox", "threshold", "floor")):
        sys.exit(f"{out} holds another window or search: {known['bbox']}, {known['threshold']}")
    done = {row["day"] for row in known["days"]}
    todo = {d: p for d, p in passes(args.start, args.end, args.bbox).items() if d not in done}
    print(f"{len(todo)} passes to look at, {len(done)} looked at before", flush=True)
    grid = window_grid(args.bbox)
    water_file = out / "water.npy"
    if not water_file.exists():
        with rasterio.Env(**HTTP_OPTIONS):
            np.save(water_file, water_mask(args.bbox, grid[3], grid[2], grid[1])[0])
    water = np.load(water_file)
    for day in list(todo)[: args.most]:
        tiles, share = todo[day]
        for attempt in range(3):
            try:
                row = fetch_day(day, tiles, share, grid, water, out, args)
                break
            except OSError as error:  # the server, or the network: try again, then go on
                print(f"{day}: {error} (try {attempt + 1})", flush=True)
                time.sleep(30)
        else:
            continue
        known["days"] = sorted([*known["days"], row], key=lambda r: r["day"])
        index.write_text(json.dumps(known, indent=1))
        what = "searched" if row["counted"] else "left out"
        print(f"{day}: {row['clear']:.0%} of the open sea clear, {what}", flush=True)


# --- the counts -----------------------------------------------------------------------


def once(points: np.ndarray, scores: np.ndarray, within_m: float = TWICE_M) -> np.ndarray:
    """Which of the detections at ``points`` ``(N, 2)`` in pixels to keep, best first: one
    of those within ``within_m`` of each other."""
    keep = np.zeros(len(points), bool)
    for i in np.argsort(-scores, kind="stable"):
        near = np.hypot(*(points[keep] - points[i]).T) * PIXEL_M < within_m
        keep[i] = not near.any()
    return keep


def large(report: dict, threshold: float, length_m: float = LENGTH_M) -> np.ndarray:
    """A report's large ships, each once: ``(N, 2)`` x and y in pixels."""
    found = [
        d for d in report["detections"] if d["score"] >= threshold and d["length_m"] >= length_m
    ]
    points = np.array([[d["x"], d["y"]] for d in found], float).reshape(-1, 2)
    scores = np.array([d["score"] for d in found], float)
    return points[once(points, scores)]


def marks(report: dict, threshold: float) -> np.ndarray:
    """A report's detections of every length: ``(N, 2)`` x and y in pixels."""
    found = [[d["x"], d["y"]] for d in report["detections"] if d["score"] >= threshold]
    return np.array(found, float).reshape(-1, 2)


def at_fixed_places(
    days: list[np.ndarray], marked: list[np.ndarray] | None = None, share: float = FIXED_SHARE
) -> list[np.ndarray]:
    """For each day's points, which lie at a fixed place: one with a mark within
    ``FIXED_M`` on at least ``share`` of the days. ``marked`` are each day's marks, the
    points themselves if not given: a platform's estimated length is over the count's limit
    on some days and under it on others, so detections of every length show it. Fewer than
    ``FIXED_DAYS`` days can't show a fixed place."""
    from scipy.spatial import cKDTree

    if len(days) < FIXED_DAYS:
        return [np.zeros(len(points), bool) for points in days]
    trees = [cKDTree(m) if len(m) else None for m in (days if marked is None else marked)]
    fixed = []
    for points in days:
        seen = np.zeros(len(points))
        for tree in trees:
            if tree is not None and len(points):
                seen += tree.query(points, distance_upper_bound=FIXED_M / PIXEL_M)[0] < np.inf
        fixed.append(seen >= share * len(days))
    return fixed


def usual_limit(counts: list[float]) -> tuple[float, float]:
    """The median of the usual days' counts, and the count above which a month's median is
    unusual: ``SPREADS`` median distances above that median, and ``AT_LEAST`` above it."""
    middle = float(np.median(counts))
    spread = float(np.median(np.abs(np.array(counts) - middle)))
    return middle, max(middle + SPREADS * spread, middle + AT_LEAST)


def by_month(rows: list[dict], limit: float | None) -> list[dict]:
    """Each month's days, median count and whether that is unusual: it takes two days."""
    months: dict[str, list[int]] = {}
    for row in rows:
        months.setdefault(row["day"][:7], []).append(row["count"])
    table = []
    for month, counts in sorted(months.items()):
        middle = float(np.median(counts))
        unusual = limit is not None and len(counts) >= 2 and middle > limit
        table.append({"month": month, "days": len(counts), "median": middle, "unusual": unusual})
    return table


def count_days(out: Path, length_m: float = LENGTH_M) -> list[dict]:
    """The counted days of a `fetch` folder with their counts."""
    index = json.loads((out / "days.json").read_text())
    rows = [dict(row) for row in index["days"] if row["counted"]]
    reports = [json.loads((out / "reports" / f"{r['day']}.json").read_text()) for r in rows]
    limit = index["threshold"]
    points = [large(report, limit, length_m) for report in reports]
    fixed_places = at_fixed_places(points, [marks(report, limit) for report in reports])
    for row, report, ships, fixed in zip(rows, reports, points, fixed_places, strict=True):
        row |= {
            "detections": sum(d["score"] >= limit for d in report["detections"]),
            "large": len(ships),
            "fixed": int(fixed.sum()),
            "count": int((~fixed).sum()),
        }
    return rows


def report(args) -> None:
    index = json.loads((args.folder / "days.json").read_text())
    rows = count_days(args.folder, args.length)
    left_out = [row for row in index["days"] if not row["counted"]]
    print(
        f"{len(index['days'])} passes, {len(rows)} counted, {len(left_out)} left out "
        f"(under {CLEAR:.0%} of the open sea clear)"
    )
    middle = limit = None
    if args.usual:
        usual = [r["count"] for r in rows if args.usual[0] <= r["day"] <= args.usual[1]]
        if not usual:
            sys.exit(f"no counted day from {args.usual[0]} to {args.usual[1]}")
        middle, limit = usual_limit(usual)
        print(
            f"usual, on {len(usual)} days from {args.usual[0]} to {args.usual[1]}: median "
            f"{middle:g}; a month is unusual with a median above {limit:.1f}"
        )
    months = by_month(rows, limit)
    print("month    days  median")
    for m in months:
        print(
            f"{m['month']}  {m['days']:4d}  {m['median']:6.1f}{'  unusual' if m['unusual'] else ''}"
        )
    if args.days:
        print("day         clear  detections  large  fixed  count")
        for r in rows:
            print(
                f"{r['day']}  {r['clear']:5.0%}  {r['detections']:10d}  {r['large']:5d}  "
                f"{r['fixed']:5d}  {r['count']:5d}"
            )
    result = {"length_m": args.length, "usual": args.usual, "usual_median": middle}
    result |= {"limit": limit, "months": months, "days": rows, "left_out": left_out}
    (args.folder / "counts.json").write_text(json.dumps(result, indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="search every clear pass over a window")
    get.add_argument("start", help="first day, as 2019-07-01")
    get.add_argument("end", help="last day")
    get.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    get.add_argument("--out", type=Path, required=True)
    get.add_argument("--clear", type=float, default=CLEAR, help="share of the open sea to be clear")
    get.add_argument("--most", type=int, help="look at no more passes than this in one run")
    get.add_argument("--keep", action="store_true", help="keep the images")
    get.add_argument("--floor", type=float, default=FLOOR, help="lowest score the reports keep")
    get.add_argument("--model", type=Path, default=MODEL)
    get.add_argument("--binary", type=Path, default=BINARY)
    show = commands.add_parser("report", help="the counts of a fetched window")
    show.add_argument("folder", type=Path)
    show.add_argument("--length", type=float, default=LENGTH_M, help="shortest length counted, m")
    show.add_argument("--usual", nargs=2, metavar=("FROM", "TO"), help="the days that are usual")
    show.add_argument("--days", action="store_true", help="list each day too")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args)
    else:
        report(args)


if __name__ == "__main__":
    main()

"""Assemble the labeled EarthView airport scenes as a dataset in dist/airports.

Copies every test and training scene under data/earthview/3m (the 3 m picture, the 1 m
picture the labels were made on and the record with the labels) and writes a dataset card
that counts what is in them. With --days, the scenes of that folder go into `days/`: more
days of an airport, for counting over time, which are not labeled as the others are. Run
after `scripts/earthview.py prepare` and the labeling:

    uv run python scripts/build_dataset.py --days data/earthview_series/3m/test
    hf upload <user>/<dataset> dist/airports . --repo-type dataset --exclude .groundtruth-dataset
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from groundtruth.detector import DetectorConfig, is_val_location  # noqa: E402

SPLITS = ("test", "train")
SUFFIXES = (".json", ".png", ".1m.jpg")
# Marks a folder this script made, so it only ever replaces its own output.
MARKER = ".groundtruth-dataset"

CARD = """\
---
license: cc-by-4.0
pretty_name: Planes at 30 airports in EarthView images
task_categories:
  - object-detection
tags:
  - satellite-imagery
  - remote-sensing
  - aircraft
  - airports
size_categories:
  - n<1K
viewer: false
---

# Planes at 30 airports in EarthView images

{scenes} satellite scenes of {airports} civil airports on six continents, 5 by 5 km each, with
every plane of about 26 m and more marked by hand: {planes:,} planes, and {ignored} smaller or
unclear objects marked to be ignored. The images are from Satellogic's
[EarthView](https://registry.opendata.aws/satellogic-earthview/) dataset, taken from July to
December 2022. The labels were made for [groundtruth](https://github.com/stefanlojka/groundtruth),
which trains a plane detector on them and tests it on airports it never saw.

## What is in it

One scene per airport, in `test/` ({test_scenes} airports, {test_planes} planes) and `train/`
({train_scenes} airports, {train_planes:,} planes). Each scene is three files:

- `<ID>.png`: the scene at 3 m per pixel, {size} by {size} pixels, RGB. Parts the capture did not
  cover are black.
- `<ID>.1m.jpg`: the same scene at 1 m per pixel, which the labels were made on.
- `<ID>.json`: the labels and the scene's record.

The record's fields:

- `planes`: one entry per mark. `box` is `[x0, y0, x1, y1]` in pixels of the 3 m picture
  (multiply by 3 for the 1 m picture). `length_m` is a class and no measurement: `30.0`
  means a plane that a detector is expected to find, `0.0` an object to ignore, which is
  neither expected nor counted against a detection.
- `epsg` and `transform`: the scene's georeference. A pixel's column and row give the UTM
  coordinates `x = a·col + b·row + c`, `y = d·col + e·row + f` for `transform = [a, b, c, d, e, f]`.
- `airport`, `location` (the airport's IATA code), `acquired` (the day) and `source` (the
  EarthView captures it was joined from).
- `covered`: the share of the scene the capture covers.
- `labeled`, `review`, `added_after_baseline` and `recheck`: how the scene was labeled and
  what was changed later, with the boxes concerned.

| Airport | Scene | Split | Planes | Ignored | Covered |
| --- | --- | --- | --- | --- | --- |
{table}
{days}
## How the scenes were labeled

**The rule.** A plane counts from about 26 m, the larger of its length and wingspan, since
sizes read from a picture are good to a few meters. Smaller aircraft (business jets, light
planes, helicopters) and unclear objects (wrecks, mock-ups, aircraft mostly hidden by a
building or cut by the picture's edge) are marked to be ignored.

**Test scenes.** The planes were boxed by eye on the 1 m pictures before any detector ran
on them, and the boxes were then reviewed in a labeling page. A first run of a detector
turned up six aircraft the labels lacked, which were added.

**Training scenes.** A plane detector marked each scene, and the marks were corrected by eye
on the 1 m pictures: marks on jet bridges, runway markings, roofs and shadows removed,
planes it doubted or missed added, small or unclear aircraft set aside. Most of their boxes
are the detector's, so they are less exact than the test boxes.
{held} are the airports groundtruth holds back from training to pick the detector's epoch and
threshold.

**The second pass.** All {scenes} scenes were then marked a second time without looking at
the labels, and the two passes were compared. In the test scenes they agree on 614 of 632
aircraft that either pass calls a plane, in the training scenes on 1,913 of 2,108. About nine
in ten disagreements are about the size limit: aircraft that read 20 to 30 m. Looked at again,
the comparison changed 3 test labels (one plane added, one set to ignore, one object to
ignore added) and 43 training labels (3 marks on jet bridges and a building removed, 40
aircraft that read under about 22 m or are unclear set to ignore).

## Limits

- One labeler made both passes, so their agreement says how repeatable the labeling is and
  not how right it is.
- Planes that the labeling, the detector and the second pass all missed are not labeled.
- At the size limit either answer is defensible. Regional jets at the gates read 20 to 25 m
  in several scenes and are kept as planes; business jets of that size are mostly ignored.
- All images are from one half-year and one satellite constellation. Vancouver's scene has
  snow and long shadows, Montevideo's and Delhi's haze.

## Credits and license

The images are by Satellogic, from [EarthView](https://registry.opendata.aws/satellogic-earthview/),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Here they are
joined from the capture's tiles, rescaled in brightness and shrunk to 3 m and 1 m. The
labels are licensed under CC BY 4.0 as well.
"""

DAYS = """
## More days of one airport

`days/` holds Tokyo Haneda on {count} more days, on the grid of its test scene
`HND_20221112`, for counting planes over time. Each day's capture covers a different part
of the scene. These scenes are not labeled as the ones above are:

- A scene without a `labeled` field is not labeled at all: its empty `planes` list says
  nothing about the planes in it.
- A scene with one holds a check of the detections of groundtruth's plane detector (release
  0.5.0, at its own threshold), and no labels made from nothing. Each detection was looked
  at on the 1 m picture, and the airfield searched for planes without one. `planes` lists
  the detections on aircraft (`30.0` for a plane, `0.0` for a smaller one) and the planes
  found without a detection; `check` lists the detections that are no plane or on a smaller
  aircraft, and the planes missed. A box is a square of 14 pixels around the detection's
  center and no outline. Only the ground that the test scene and all these days but
  15 August show was checked, 86% of the scene. A plane the detector missed is easier to
  overlook this way than in a scene labeled from nothing.

The scene of 15 August is under cloud and haze.

| Scene | Day | Covered | Labels |
| --- | --- | --- | --- |
{table}
"""


def days_section(days_root: Path, out: Path) -> str:
    """Copy the scenes of ``days_root`` to ``out`` and describe them for the card."""
    out.mkdir(parents=True)
    rows = []
    for record in sorted(days_root.glob("*.json")):
        for suffix in SUFFIXES:
            shutil.copy2(record.with_name(record.stem + suffix), out)
        scene = json.loads(record.read_text())
        labels = "none"
        if "labeled" in scene:
            planes = sum(p["length_m"] >= 20 for p in scene["planes"])
            ignored = len(scene["planes"]) - planes
            labels = f"checked detections: {planes} planes, {ignored} ignored"
        rows.append(
            f"| `{scene['image_id']}` | {scene['acquired']} | {scene['covered']:.0%} | {labels} |"
        )
    if not rows:
        raise SystemExit(f"no scenes in {days_root}")
    return DAYS.format(count=len(rows), table="\n".join(rows))


def build(scenes_root: Path, out: Path, days_root: Path | None = None) -> dict:
    """Copy the scenes to ``out`` and write the card; returns the card's numbers."""
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not made by this script; choose another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).touch()
    rows, held = [], []
    counts = {split: [0, 0, 0] for split in SPLITS}  # scenes, planes, ignored
    size = 0
    for split in SPLITS:
        (out / split).mkdir(parents=True)
        for record in sorted((scenes_root / split).glob("*.json")):
            for suffix in SUFFIXES:
                shutil.copy2(record.with_name(record.stem + suffix), out / split)
            scene = json.loads(record.read_text())
            planes = sum(p["length_m"] >= 20 for p in scene["planes"])
            ignored = len(scene["planes"]) - planes
            counts[split][0] += 1
            counts[split][1] += planes
            counts[split][2] += ignored
            size = scene["width"]
            if split == "train" and is_val_location(scene["location"], DetectorConfig.val_share):
                held.append(scene["airport"])
            rows.append(
                (scene["airport"], scene["image_id"], split, planes, ignored, scene["covered"])
            )
    rows.sort(key=lambda r: (r[2], r[0]))
    numbers = {
        "scenes": len(rows),
        "airports": len({r[1].split("_")[0] for r in rows}),
        "planes": sum(c[1] for c in counts.values()),
        "ignored": sum(c[2] for c in counts.values()),
        "test_scenes": counts["test"][0],
        "test_planes": counts["test"][1],
        "train_scenes": counts["train"][0],
        "train_planes": counts["train"][1],
        "size": size,
        "held": ", ".join(held[:-1]) + (" and " if len(held) > 1 else "") + "".join(held[-1:]),
    }
    table = "\n".join(f"| {a} | `{i}` | {s} | {p} | {g} | {c:.0%} |" for a, i, s, p, g, c in rows)
    days = days_section(days_root, out / "days") if days_root else ""
    card = CARD.format(table=table, days=days, **numbers)
    (out / "README.md").write_text(card, encoding="utf-8")
    return numbers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=Path, default=ROOT / "data" / "earthview" / "3m")
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "airports")
    parser.add_argument("--days", type=Path, help="scenes of more days of one airport")
    args = parser.parse_args(argv)
    numbers = build(args.scenes, args.out, args.days)
    print(
        f"{numbers['scenes']} scenes, {numbers['planes']} planes, "
        f"{numbers['ignored']} ignored, in {args.out}"
    )


if __name__ == "__main__":
    sys.exit(main())

"""Assemble the labeled EarthView airport scenes as a dataset in dist/airports.

Copies every test and training scene under data/earthview/3m (the 3 m picture, the 1 m
picture the labels were made on and the record with the labels) and writes a dataset card
that counts what is in them. With --days, the scenes of that folder go into `days/`: more
days of some of the airports, for counting over time, which are not labeled as the others
are. A day's record may say that it is under cloud (`cloud`) or hold a check of a detector's
finds (`labeled`). With --kinds, the ignored marks that the file names get a `kind`: what
each was called by eye in a later pass. With --later, the scenes of those folders go into
`test_later/`: test airports labeled after the first eight had been read for several
decisions. The scenes' own records are not changed. Run after `scripts/earthview.py prepare`
and the labeling:

    uv run python scripts/build_dataset.py --days data/earthview_series/3m/test \
        --later data/earthview_fresh/3m/test data/earthview_third/3m/test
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
from plane_counts import load_days, shared_ground  # noqa: E402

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
  neither expected nor counted against a detection.{kind_field}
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
{kinds}{held} are the airports groundtruth holds back from training to pick the detector's epoch and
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

KINDS = ("small", "near", "tiny", "unclear")
KIND_FIELD = """
- `kind`, on {count} ignored marks of the training scenes: what the object was called by eye
  on the 1 m picture in a later pass. `small` is an aircraft of about 15 to 23 m,
  helicopters among them; `near` one of 23 to 26 m or of a size that can't be said; `tiny`
  one under about 15 m; `unclear` a wreck, an exhibit, an aircraft hidden or in motion, or
  nothing that can be told. An ignored mark without a `kind` was not called."""
KINDS_TEXT = """
**What the ignored marks are.** For a detector taught every aircraft, {count} ignored marks
of the training scenes were each called by eye on the 1 m picture: {small} `small`, {near}
`near`, {tiny} `tiny` and {unclear} `unclear` (see `kind` above). The sizes are good to about
4 m. `length_m` is as before, so the marks stay ignored for anything that reads it alone.

"""

DAYS = """
## More days of some airports

`days/` holds {count} more days of {airports}, each on the grid of the airport's test scene,
for counting planes over time. Each day's capture covers a different part of the scene.
These scenes are not labeled as the ones above are:

- A scene without a `labeled` field is not labeled at all: its empty `planes` list says
  nothing about the planes in it.
- A scene with a `cloud` field has cloud, haze or cloud shadow over an apron. That was
  judged by eye on the whole scene, and the field says what was seen. Planes may be hidden
  there, so the day is left out of counts.
- A scene with a `labeled` field holds a check of the detections of groundtruth's plane
  detector (release 0.5.0, at its own threshold), and no labels made from nothing. Each
  detection was looked at on the 1 m picture, and the airfield searched for planes without
  one. `planes` lists the detections on aircraft (`30.0` for a plane, `0.0` for a smaller
  one or one too near 26 m to call) and the planes found without a detection. `check` lists
  the detections on a smaller aircraft (`small`), on one of 23 to 25 m by eye (`near`) or on
  no aircraft (`other` or `false`), and the planes missed (`missed`). A box is a square of
  14 pixels around the detection's center and no outline. Only the ground that the
  airport's test scene and all its days without cloud show was checked: the table gives
  its share of the scene. A plane the detector missed is easier to overlook this way than
  in a scene labeled from nothing.

| Airport | Scene | Day | Covered | Labels |
| --- | --- | --- | --- | --- |
{table}
"""

LATER = """
## Later test scenes

`test_later/` holds {scenes} scenes of {airports} more airports, with {planes} planes and
{ignored} aircraft set aside. They were labeled once the test airports above had been read
for several decisions and could no longer judge a new idea fairly. Like the test scenes they
were labeled by eye on the 1 m pictures before any detector ran on them. They differ in this:

- Every ignored mark has a `kind`, what it was called by eye: `small` (an aircraft of about 15
  to 23 m), `near` (too near 26 m to call), `tiny` (under about 15 m) or `unclear`.
- A mark with an `added` field was made in the one look after the first detector run, at
  places the first labeling had left out. Those places were then labeled whole, whether a
  detector had found the aircraft or not. Leave these marks out to score against labels
  made with no detector at all.
- A box is a square of 14 pixels around the aircraft's middle and no outline.
- One labeler made them. A second person then reviewed them in the labeling page and changed
  none. No blind second pass was made. Before that review the same labeler had looked again
  at the marks that detectors disagreed with and changed the kind of five, from `small` to
  `near`.

| Airport | Scene | Planes | Ignored | Added later | Covered |
| --- | --- | --- | --- | --- | --- |
{table}
"""


def later_section(folders: list[Path], out: Path, taken: set[str]) -> tuple[str, dict]:
    """Copy the labeled scenes of ``folders`` to ``out`` and describe them for the card;
    also returns their numbers. A scene must be labeled and must not be one of ``taken``,
    the scenes of the test and training folders."""
    out.mkdir(parents=True)
    rows, planes, ignored, airports = [], 0, 0, set()
    for folder in folders:
        records = sorted(folder.glob("*.json"))
        if not records:
            raise SystemExit(f"no scenes in {folder}")
        for record in records:
            scene = json.loads(record.read_text())
            if scene["image_id"] in taken:
                raise SystemExit(f"{record} is in the dataset already")
            if "labeled" not in scene:
                raise SystemExit(f"{record} is not labeled")
            taken.add(scene["image_id"])
            for suffix in SUFFIXES:
                shutil.copy2(record.with_name(record.stem + suffix), out)
            large = sum(p["length_m"] >= 20 for p in scene["planes"])
            added = sum("added" in p for p in scene["planes"])
            planes += large
            ignored += len(scene["planes"]) - large
            airports.add(scene["location"])
            rows.append(
                f"| {scene['airport']} | `{scene['image_id']}` | {large} "
                f"| {len(scene['planes']) - large} | {added} | {scene['covered']:.0%} |"
            )
    numbers = {"scenes": len(rows), "airports": len(airports), "planes": planes}
    numbers["ignored"] = ignored
    return LATER.format(**numbers, table="\n".join(sorted(rows))), numbers


def days_section(days_root: Path, out: Path, test_root: Path) -> str:
    """Copy the scenes of ``days_root`` to ``out`` and describe them for the card. The
    ground a check covers is what the airport's test scene in ``test_root`` and its days
    without cloud all show."""
    out.mkdir(parents=True)
    scenes = [json.loads(record.read_text()) for record in sorted(days_root.glob("*.json"))]
    if not scenes:
        raise SystemExit(f"no scenes in {days_root}")
    for scene in scenes:
        for suffix in SUFFIXES:
            shutil.copy2(days_root / (scene["image_id"] + suffix), out)
    rows, names = [], []
    for location, airport in sorted(
        {(s["location"], s["airport"]) for s in scenes}, key=lambda a: a[1]
    ):
        mine = [scene for scene in scenes if scene["location"] == location]
        names.append(f"{airport} ({len(mine)})")
        cloudy = tuple(scene["acquired"] for scene in mine if scene.get("cloud"))
        ground = None
        if any("labeled" in scene for scene in mine):
            ground = float(
                shared_ground(load_days([test_root, days_root], location, cloudy)).mean()
            )
        for scene in mine:
            labels = f"none; {scene['cloud']}" if scene.get("cloud") else "none"
            if "labeled" in scene:
                planes = sum(p["length_m"] >= 20 for p in scene["planes"])
                ignored = len(scene["planes"]) - planes
                labels = (
                    f"checked detections on {ground:.0%} of the scene: "
                    f"{planes} planes, {ignored} ignored"
                )
            rows.append(
                f"| {airport} | `{scene['image_id']}` | {scene['acquired']} "
                f"| {scene['covered']:.0%} | {labels} |"
            )
    airports = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    return DAYS.format(count=len(rows), airports=airports, table="\n".join(rows))


def read_kinds(path: Path) -> dict[str, dict[int, dict]]:
    """The calls in ``path``, a list of ``{"scene", "plane", "box", "kind"}``, by scene and by
    the mark's place in the scene's ``planes``."""
    calls: dict[str, dict[int, dict]] = {}
    for call in json.loads(path.read_text()):
        if call["kind"] not in KINDS:
            raise SystemExit(f"{path}: {call['kind']!r} is no kind; the kinds are {KINDS}")
        calls.setdefault(call["scene"], {})[int(call["plane"])] = call
    return calls


def add_kinds(record: Path, calls: dict[int, dict]) -> dict[str, int]:
    """Write each call's kind into the copied record; returns how many of each kind. A call
    has to name an ignored mark with the box it was made on, or the labels have changed
    since and nothing can be said about which mark was meant."""
    scene = json.loads(record.read_text())
    tally = dict.fromkeys(KINDS, 0)
    for index, call in calls.items():
        mark = scene["planes"][index] if index < len(scene["planes"]) else None
        if mark is None or mark["box"] != call["box"] or mark["length_m"] >= 20:
            raise SystemExit(
                f"{record.stem}: mark {index} is not the ignored mark the call was made on"
            )
        mark["kind"] = call["kind"]
        tally[call["kind"]] += 1
    record.write_text(json.dumps(scene))
    return tally


def build(
    scenes_root: Path,
    out: Path,
    days_root: Path | None = None,
    kinds: Path | None = None,
    later: list[Path] | None = None,
) -> dict:
    """Copy the scenes to ``out`` and write the card; returns the card's numbers. The later
    test scenes are counted apart (``later``), not among the scenes and planes."""
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not made by this script; choose another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).touch()
    rows, held = [], []
    calls = read_kinds(kinds) if kinds else {}
    called = dict.fromkeys(KINDS, 0)
    counts = {split: [0, 0, 0] for split in SPLITS}  # scenes, planes, ignored
    size = 0
    for split in SPLITS:
        (out / split).mkdir(parents=True)
        for record in sorted((scenes_root / split).glob("*.json")):
            for suffix in SUFFIXES:
                shutil.copy2(record.with_name(record.stem + suffix), out / split)
            scene = json.loads(record.read_text())
            if split == "train" and scene["image_id"] in calls:
                tally = add_kinds(out / split / record.name, calls.pop(scene["image_id"]))
                called = {kind: called[kind] + tally[kind] for kind in KINDS}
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
    if calls:
        raise SystemExit(f"{kinds} names scenes that are no training scenes: {sorted(calls)}")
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
    days = days_section(days_root, out / "days", scenes_root / "test") if days_root else ""
    if later:
        text, numbers["later"] = later_section(later, out / "test_later", {r[1] for r in rows})
        days += text
    count = sum(called.values())
    numbers["kinds"] = called
    card = CARD.format(
        table=table,
        days=days,
        kind_field=KIND_FIELD.format(count=count) if count else "",
        kinds=KINDS_TEXT.format(count=count, **called) if count else "",
        **{key: value for key, value in numbers.items() if key not in ("kinds", "later")},
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    return numbers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=Path, default=ROOT / "data" / "earthview" / "3m")
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "airports")
    parser.add_argument("--days", type=Path, help="scenes of more days of some airports")
    parser.add_argument("--kinds", type=Path, help="calls of what ignored marks are, as JSON")
    parser.add_argument("--later", type=Path, nargs="+", help="folders of later test scenes")
    args = parser.parse_args(argv)
    numbers = build(args.scenes, args.out, args.days, args.kinds, args.later)
    print(
        f"{numbers['scenes']} scenes, {numbers['planes']} planes, "
        f"{numbers['ignored']} ignored, in {args.out}"
    )
    if args.later:
        more = numbers["later"]
        print(f"{more['scenes']} later test scenes, {more['planes']} planes", end="")
        print(f", {more['ignored']} ignored")


if __name__ == "__main__":
    sys.exit(main())

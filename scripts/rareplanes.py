"""Fetch the RarePlanes airport scenes and shrink them to the 3 m pixels of PlanetScope.

RarePlanes (https://www.cosmiqworks.org/rareplanes/, CC BY-SA 4.0) labels every aircraft in
253 WorldView-3 scenes of airports, at about 0.3 m, with an outline. Averaged down to 3 m UTM
pixels, the scenes look like the PlanetScope imagery the models are trained on, and their
labels say where every plane is: the scene evaluation and the plane detector use them.

    uv run --group rareplanes python scripts/rareplanes.py fetch
    uv run --group rareplanes python scripts/rareplanes.py prepare

`fetch` downloads the labels and the scenes' compressed RGB copies (about 3.9 GB) into
data/rareplanes/raw; `prepare` writes each scene at 3 m as a PNG, with a JSON file beside
it giving its georeference and every plane's box in pixels, into data/rareplanes/3m.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "https://rareplanes-public.s3.amazonaws.com"
ANNOTATIONS = "real/metadata_annotations/RarePlanes_Public_All_Annotations.geojson"
METADATA = "real/metadata_annotations/RarePlanes_Public_Metadata.csv"
PIXEL_M = 3.0


def scene_list(raw: Path) -> list[dict[str, str]]:
    """One row per scene: image_id, location and split, from the RarePlanes metadata."""
    rows = list(csv.DictReader((raw / "metadata.csv").open()))
    return [
        {
            "image_id": row["image_id"],
            "location": row["loc_id"],
            "airfield": row["Air_Field"],
            "split": "train" if row["Train"] == "1" else "test",
        }
        for row in rows
    ]


def _download(url: str, path: Path, attempts: int = 4) -> str:
    """Fetch ``url`` to ``path`` unless a copy of the right size is there; S3 sometimes
    resets a connection, so each file gets a few tries."""
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(url, path)
        except OSError as error:  # URLError and connection resets are OSErrors
            if attempt == attempts:
                raise
            print(f"{url}: {error}; trying again", flush=True)
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def _download_once(url: str, path: Path) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    if path.exists() and path.stat().st_size == size:
        return "kept"
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, partial.open("wb") as out:
        while chunk := r.read(1 << 20):
            out.write(chunk)
    if partial.stat().st_size != size:
        raise OSError(f"{url}: got {partial.stat().st_size} bytes of {size}")
    partial.replace(path)
    return "fetched"


def fetch(raw: Path, splits: list[str], workers: int) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    _download(f"{BUCKET}/{ANNOTATIONS}", raw / "annotations.geojson")
    _download(f"{BUCKET}/{METADATA}", raw / "metadata.csv")
    _download(f"{BUCKET}/LICENSE.txt", raw / "LICENSE.txt")
    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for scene in scene_list(raw):
            if scene["split"] not in splits:
                continue
            folder = raw / scene["split"]
            folder.mkdir(exist_ok=True)
            name = f"{scene['image_id']}.tif"
            url = f"{BUCKET}/real/{scene['split']}/PS-RGB_cog/{name}"
            jobs[pool.submit(_download, url, folder / name)] = name
        for done, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            print(f"{done}/{len(jobs)} {jobs[future]}: {future.result()}", flush=True)


def utm_epsg(lon: float, lat: float) -> int:
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def plane_boxes(features: list[dict], to_pixels) -> list[dict]:
    """Each plane's outline as an axis-aligned box in scene pixels, with its length and role.

    ``to_pixels`` maps lists of longitudes and latitudes to lists of pixel columns and rows.
    """
    planes = []
    for feature in features:
        ring = feature["geometry"]["coordinates"][0]
        cols, rows = to_pixels([p[0] for p in ring], [p[1] for p in ring])
        props = feature["properties"]
        planes.append(
            {
                "box": [min(cols), min(rows), max(cols), max(rows)],
                "length_m": props["length"],
                "role": props["role"],
            }
        )
    return planes


def prepare_scene(tif: Path, scene: dict, features: list[dict], out: Path) -> str:
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    from rasterio.warp import transform as warp

    with rasterio.open(tif) as src:
        west, south, east, north = rasterio.warp.transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        epsg = utm_epsg((west + east) / 2, (south + north) / 2)
        crs = f"EPSG:{epsg}"
        transform, width, height = calculate_default_transform(
            src.crs, crs, src.width, src.height, *src.bounds, resolution=PIXEL_M
        )
        pixels = np.zeros((3, height, width), np.uint8)
        for band in range(3):
            # Averaging the ~100 source pixels under each 3 m pixel imitates a coarser sensor.
            reproject(
                rasterio.band(src, band + 1),
                pixels[band],
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.average,
            )
    inverse = ~transform

    def to_pixels(lons, lats):
        xs, ys = warp("EPSG:4326", crs, lons, lats)
        cols, rows = zip(*(inverse * (x, y) for x, y in zip(xs, ys, strict=True)), strict=True)
        return list(cols), list(rows)

    Image.fromarray(pixels.transpose(1, 2, 0)).save(out / f"{scene['image_id']}.png")
    info = scene | {
        "width": width,
        "height": height,
        "epsg": epsg,
        "transform": list(transform)[:6],
        "pixel_m": PIXEL_M,
        "planes": plane_boxes(features, to_pixels),
    }
    (out / f"{scene['image_id']}.json").write_text(json.dumps(info, indent=1))
    return f"{width}x{height}, {len(info['planes'])} planes"


def prepare(raw: Path, out_root: Path, workers: int) -> None:
    features: dict[str, list[dict]] = {}
    for feature in json.loads((raw / "annotations.geojson").read_text())["features"]:
        p = feature["properties"]
        features.setdefault(f"{p['loc_id']}_{p['cat_id']}", []).append(feature)
    jobs = {}
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for scene in scene_list(raw):
            tif = raw / scene["split"] / f"{scene['image_id']}.tif"
            if not tif.exists():
                continue
            out = out_root / scene["split"]
            out.mkdir(parents=True, exist_ok=True)
            if (out / f"{scene['image_id']}.json").exists():
                continue
            args = (tif, scene, features.get(scene["image_id"], []), out)
            jobs[pool.submit(prepare_scene, *args)] = scene["image_id"]
        for done, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            print(f"{done}/{len(jobs)} {jobs[future]}: {future.result()}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fetch", "prepare"])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "rareplanes")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    raw = args.data_dir / "raw"
    if args.command == "fetch":
        splits = ["train", "test"] if args.split == "all" else [args.split]
        fetch(raw, splits, args.workers)
    else:
        prepare(raw, args.data_dir / "3m", args.workers)


if __name__ == "__main__":
    sys.exit(main())

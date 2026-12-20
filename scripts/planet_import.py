"""Import PlanetScope scenes of the roadmap's airports, for the plane detector.

Each PlanetScope Visual scene (orthorectified 8-bit RGB GeoTIFF, with or without its alpha
band) is matched to the airport it covers, reprojected to 3 m UTM pixels, and clipped to
5 x 5 km around the airport. It is written as a PNG with a JSON file beside it into
data/planet/<split>, the format `gt-train train-detector --planet-share` and
scripts/evaluate_scenes.py read.

The split is fixed per airport (docs/roadmap.md), so no airport is in both. Training
scenes are labeled by the two models (scripts/planet_labels.py), to be checked by hand
with scripts/label_scenes.py; test scenes start empty, to be labeled entirely by hand, so
that the test does not inherit the models' mistakes.

    uv run --group rareplanes python scripts/planet_import.py downloads/*.tif

The imagery may not be shared: keep it in data/, which git ignores.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIXEL_M = 3.0
CLIP_M = 5000.0
CLIP_PX = round(CLIP_M / PIXEL_M)


@dataclass(frozen=True)
class Airport:
    code: str  # IATA
    name: str
    lon: float  # airport reference point; check it against the imagery
    lat: float
    split: str


AIRPORTS = {
    a.code: a
    for a in [
        Airport("FRA", "Frankfurt", 8.5706, 50.0333, "train"),
        Airport("AMS", "Amsterdam Schiphol", 4.7639, 52.3086, "train"),
        Airport("LHR", "London Heathrow", -0.4543, 51.4700, "train"),
        Airport("CDG", "Paris Charles de Gaulle", 2.5479, 49.0097, "train"),
        Airport("MAD", "Madrid Barajas", -3.5626, 40.4719, "test"),
        Airport("HEL", "Helsinki", 24.9633, 60.3172, "test"),
        Airport("ATL", "Atlanta", -84.4277, 33.6407, "train"),
        Airport("ORD", "Chicago O'Hare", -87.9048, 41.9786, "train"),
        Airport("LAX", "Los Angeles", -118.4085, 33.9416, "train"),
        Airport("DFW", "Dallas/Fort Worth", -97.0403, 32.8998, "train"),
        Airport("DEN", "Denver", -104.6737, 39.8561, "test"),
        Airport("PHX", "Phoenix", -112.0116, 33.4342, "train"),
        Airport("ANC", "Anchorage", -149.9963, 61.1743, "train"),
        Airport("YYZ", "Toronto Pearson", -79.6248, 43.6777, "train"),
        Airport("MEX", "Mexico City", -99.0721, 19.4363, "train"),
        Airport("GRU", "Sao Paulo Guarulhos", -46.4731, -23.4356, "train"),
        Airport("BOG", "Bogota", -74.1469, 4.7016, "test"),
        Airport("SCL", "Santiago de Chile", -70.7858, -33.3930, "train"),
        Airport("JNB", "Johannesburg", 28.2420, -26.1337, "train"),
        Airport("NBO", "Nairobi", 36.9278, -1.3192, "test"),
        Airport("CMN", "Casablanca", -7.5898, 33.3675, "train"),
        Airport("DXB", "Dubai", 55.3657, 25.2532, "train"),
        Airport("DOH", "Doha", 51.6081, 25.2731, "test"),
        Airport("SIN", "Singapore Changi", 103.9915, 1.3644, "train"),
        Airport("HND", "Tokyo Haneda", 139.7798, 35.5494, "train"),
        Airport("ICN", "Seoul Incheon", 126.4407, 37.4602, "test"),
        Airport("BKK", "Bangkok Suvarnabhumi", 100.7501, 13.6900, "train"),
        Airport("DEL", "Delhi", 77.1000, 28.5562, "train"),
        Airport("SYD", "Sydney", 151.1753, -33.9399, "train"),
        Airport("AKL", "Auckland", 174.7850, -37.0082, "test"),
    ]
}


def airport_in(west: float, south: float, east: float, north: float) -> Airport:
    """The one airport whose reference point lies in these bounds (degrees)."""
    inside = [a for a in AIRPORTS.values() if west <= a.lon <= east and south <= a.lat <= north]
    if len(inside) != 1:
        names = ", ".join(a.code for a in inside) or "none of the airports"
        raise ValueError(f"the scene covers {names}; expected exactly one")
    return inside[0]


def scene_name(path: Path) -> tuple[str, str | None]:
    """The scene's identifier and acquisition date from a Planet file name such as
    20240501_101112_12_24a7_3B_Visual_clip.tif; other names are kept as they are."""
    stem = path.stem.split("_3B_")[0]
    date = re.match(r"(\d{4})(\d{2})(\d{2})_", stem)
    return stem, "-".join(date.groups()) if date else None


def utm_epsg(lon: float, lat: float) -> int:
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def clip_transform(x: float, y: float) -> tuple[float, ...]:
    """The 3 m grid of the 5 x 5 km clip centred on UTM ``x``, ``y``, as an affine
    transform (a, b, c, d, e, f) from pixel column and row to map coordinates."""
    half = CLIP_PX * PIXEL_M / 2
    return (PIXEL_M, 0.0, x - half, 0.0, -PIXEL_M, y + half)


def read_clip(tif: Path) -> tuple[np.ndarray, dict]:
    """The scene's clip around its airport as an (H, W, 3) uint8 image, with what the JSON
    file records about it. Pixels the scene does not cover are black."""
    import rasterio
    from affine import Affine
    from rasterio.warp import Resampling, reproject, transform, transform_bounds

    with rasterio.open(tif) as src:
        if src.count < 3 or src.dtypes[0] != "uint8":
            raise ValueError(f"{tif.name}: expected an 8-bit RGB Visual product")
        airport = airport_in(*transform_bounds(src.crs, "EPSG:4326", *src.bounds))
        epsg = utm_epsg(airport.lon, airport.lat)
        (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [airport.lon], [airport.lat])
        grid = clip_transform(x, y)
        bands = np.zeros((4, CLIP_PX, CLIP_PX), np.uint8)
        alpha = src.count >= 4
        for band in range(4 if alpha else 3):
            reproject(
                rasterio.band(src, band + 1),
                bands[band],
                dst_transform=Affine(*grid),
                dst_crs=f"EPSG:{epsg}",
                # Bilinear for the image; the alpha band only says where the scene is.
                resampling=Resampling.nearest if band == 3 else Resampling.bilinear,
            )
    covered = bands[3] > 0 if alpha else bands[:3].any(0)
    image = np.where(covered[..., None], bands[:3].transpose(1, 2, 0), 0).astype(np.uint8)
    info = {
        "location": airport.code,
        "airport": airport.name,
        "split": airport.split,
        "epsg": epsg,
        "transform": [round(v, 3) for v in grid],
        "pixel_m": PIXEL_M,
        "covered": round(float(covered.mean()), 3),
    }
    return image, info


def import_scene(tif: Path, out_root: Path, label=None, force: bool = False) -> str:
    """Write the clip of one scene into ``out_root``/<split>; ``label`` maps an image to
    the JSON's ``planes`` list and is used for training scenes only."""
    from PIL import Image

    image, info = read_clip(tif)
    stem, acquired = scene_name(tif)
    image_id = f"{info['location']}_{stem}"
    out = out_root / info["split"]
    json_path = out / f"{image_id}.json"
    if json_path.exists() and json.loads(json_path.read_text()).get("reviewed") and not force:
        return f"{image_id}: already reviewed, kept (--force replaces it)"
    planes = label(image) if label and info["split"] == "train" else []
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out / f"{image_id}.png")
    record = {"image_id": image_id, **info, "acquired": acquired, "source": tif.name}
    record |= {"width": CLIP_PX, "height": CLIP_PX, "reviewed": False, "planes": planes}
    json_path.write_text(json.dumps(record, indent=1))
    sure = sum(p["length_m"] > 0 for p in planes)
    if label and info["split"] == "train":
        note = f"{sure} planes, {len(planes) - sure} doubtful spots"
    else:
        note = "no labels yet: label it by hand"
    return f"{image_id}: {info['split']}, {info['covered']:.0%} covered, {note}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenes", type=Path, nargs="+", help="PlanetScope Visual GeoTIFFs")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "planet")
    parser.add_argument("--classifier", type=Path, default=ROOT / "models", help="holds planes.pt")
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "plane_detector.pt")
    parser.add_argument("--no-labels", action="store_true", help="leave training scenes empty")
    parser.add_argument("--force", action="store_true", help="replace reviewed scenes too")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    label = None
    if not args.no_labels:
        sys.path.insert(0, str(ROOT / "python"))
        sys.path.insert(0, str(ROOT / "scripts"))
        from groundtruth.train import pick_device
        from planet_labels import label_planes, load_models

        device = pick_device(args.device)
        models = load_models(args.classifier, args.detector, device)

        def label(image):
            return label_planes(image, models, device)

    failed = 0
    for tif in args.scenes:
        try:
            print(import_scene(tif, args.out, label, args.force), flush=True)
        except ValueError as error:
            failed += 1
            print(f"{tif.name}: skipped: {error}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""Compare ships found in a Sentinel-1 radar scene with the ships' own position reports.

Ships report their position by AIS; the Danish Maritime Authority publishes every report
received in Danish waters, a day per file (http://aisdata.ais.dk). Where a ship that
reports its position was at the moment the satellite passed, a radar detection should be.
So AIS measures the detector without labels: recall on ships that report, and detections
with no ship nearby, which are false alarms or ships not reporting (the interesting kind).

    uv run --group sentinel1 python scripts/sentinel1_ais.py scene \\
        S1D_IW_GRDH_1SDV_20261213T053202_20261213T053227_005882_00B58B_rtc \\
        --bbox 10.6 55.5 11.6 56.1
    uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais \\
        data/ais/aisdk-2026-12-13.zip data/sentinel1/<scene>
    uv run --group sentinel1 python scripts/sentinel1_ais.py compare data/sentinel1/<scene>

`scene` reads a window of a terrain-corrected Sentinel-1 scene (sentinel-1-rtc) from
Microsoft's Planetary Computer, without an account, and the WorldCover land-cover map's
water class for the same window as the water mask; only the window is downloaded. `ais`
keeps the reports from 15 minutes either side of the pass. `compare` runs the CFAR
detector of scripts/xview3.py and writes the result as GeoJSON beside the scene.

A moving ship appears shifted along the satellite's track in a radar image, by roughly
110 s times its speed towards or away from the radar: a few hundred meters for a ship at
10 knots. Detections are therefore paired with ships up to 500 m away by default.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from xview3 import _pairs, scan_scene  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
TOKENS = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
WATER_CLASS = 80  # WorldCover land-cover map: permanent water bodies
AIS_WINDOW = timedelta(minutes=15)
TOLERANCE_M = 500.0
# Coasts are bright in radar (beaches, quays, piers, pixels half land), and moored ships
# can't be told from the quay; the open sea starts this far from land.
COAST_M = 200.0


def _get_json(url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


# Blob storage sometimes drops a range request; GDAL retries it, and lists no folders.
HTTP_OPTIONS = {
    "GDAL_HTTP_MAX_RETRY": 5,
    "GDAL_HTTP_RETRY_DELAY": 2,
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
}


def _signed(href: str, collection: str) -> str:
    token = _get_json(f"{TOKENS}/{collection}")["token"]
    return f"/vsicurl/{href}?{token}"


def fetch_scene(item_id: str, bbox: list[float], out_root: Path) -> Path:
    """Write the scene's VV backscatter in dB and a water mask, for ``bbox`` (degrees),
    into ``out_root``/<item_id>; returns that folder."""
    import rasterio
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds

    item = _get_json(f"{STAC}/collections/sentinel-1-rtc/items/{item_id}")
    out = out_root / item_id
    out.mkdir(parents=True, exist_ok=True)
    env = rasterio.Env(**HTTP_OPTIONS)
    env.__enter__()
    with rasterio.open(_signed(item["assets"]["vv"]["href"], "sentinel-1-rtc")) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        power = src.read(1, window=window)
        transform, crs = src.window_transform(window), src.crs
    with np.errstate(divide="ignore", invalid="ignore"):
        vv_db = np.where((power > 0) & (power != -32768), 10 * np.log10(power), np.nan)
    profile = {"driver": "GTiff", "width": power.shape[1], "height": power.shape[0], "count": 1}
    profile |= {"crs": crs, "transform": transform, "compress": "deflate", "tiled": True}
    with rasterio.open(out / "VV_dB.tif", "w", dtype="float32", nodata=np.nan, **profile) as f:
        f.write(vv_db.astype(np.float32), 1)

    water = np.zeros(power.shape, np.uint8)
    found = _get_json(f"{STAC}/search", {"collections": ["esa-worldcover"], "bbox": bbox})
    # IDs end in the tile's name and sort by year: keep the newest map of each tile.
    tiles = sorted(found["features"], key=lambda t: t["id"])
    newest = {t["id"].rsplit("_", 1)[1]: t for t in tiles}
    for tile in newest.values():
        landcover = np.zeros(power.shape, np.uint8)
        with rasterio.open(_signed(tile["assets"]["map"]["href"], "esa-worldcover")) as src:
            reproject(
                rasterio.band(src, 1),
                landcover,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
        water |= landcover == WATER_CLASS
    env.__exit__(None, None, None)
    with rasterio.open(out / "water.tif", "w", dtype="uint8", **profile) as f:
        f.write(water, 1)

    props = item["properties"]
    info = {
        "item": item_id,
        "product": props.get("s1:product_identifier"),
        "start": props["start_datetime"],
        "end": props["end_datetime"],
        "orbit_state": props["sat:orbit_state"],
        "bbox": bbox,
        "item_bbox": item["bbox"],
        "vv_checksum": item["assets"]["vv"].get("file:checksum"),
        "landcover": sorted(t["id"] for t in newest.values()),
    }
    (out / "scene.json").write_text(json.dumps(info, indent=1))
    print(f"{item_id}: {power.shape[1]} x {power.shape[0]} px, {water.mean():.0%} water")
    return out


def pass_time(info: dict, lat: np.ndarray) -> np.ndarray:
    """When the satellite saw latitude ``lat``, as seconds after the scene's start: the
    scene is taken from north to south when descending and the other way when ascending."""
    start, end = (datetime.fromisoformat(info[k].replace("Z", "+00:00")) for k in ("start", "end"))
    south, north = info["item_bbox"][1], info["item_bbox"][3]
    along = (north - lat) / (north - south)
    if info["orbit_state"] == "ascending":
        along = 1 - along
    return np.clip(along, 0, 1) * (end - start).total_seconds()


def _number(text: str) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return float("nan")


def extract_ais(archive: Path, folder: Path) -> Path:
    """The scene's AIS reports, from 15 minutes before to 15 minutes after its pass and
    within its box, as ais.csv in ``folder``. Only ships (AIS class A and B) are kept."""
    info = json.loads((folder / "scene.json").read_text())
    start, end = (datetime.fromisoformat(info[k].replace("Z", "+00:00")) for k in ("start", "end"))
    first, last = start - AIS_WINDOW, end + AIS_WINDOW
    west, south, east, north = info["bbox"]
    margin = 0.05
    kept = 0
    out_path = folder / "ais.csv"
    with zipfile.ZipFile(archive) as z, out_path.open("w", newline="") as out_file:
        (member,) = [n for n in z.namelist() if n.endswith(".csv")]
        out = csv.writer(out_file)
        out.writerow(["time", "mmsi", "lat", "lon", "sog", "cog", "length", "type", "name"])
        reader = csv.reader(io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace"))
        header = [h.lstrip("# ").strip() for h in next(reader)]
        col = {name: header.index(name) for name in header}
        for row in reader:
            when = datetime.strptime(row[col["Timestamp"]], "%d/%m/%Y %H:%M:%S")
            when = when.replace(tzinfo=UTC)
            if not first <= when <= last:
                continue
            if row[col["Type of mobile"]] not in ("Class A", "Class B"):
                continue
            lat, lon = _number(row[col["Latitude"]]), _number(row[col["Longitude"]])
            if not (
                south - margin <= lat <= north + margin and west - margin <= lon <= east + margin
            ):
                continue
            out.writerow(
                [
                    when.isoformat(),
                    row[col["MMSI"]],
                    lat,
                    lon,
                    _number(row[col["SOG"]]),
                    _number(row[col["COG"]]),
                    _number(row[col["Length"]]),
                    row[col["Ship type"]],
                    row[col["Name"]],
                ]
            )
            kept += 1
    print(f"{kept} reports kept in {out_path}")
    return out_path


def ships_at_pass(folder: Path) -> list[dict]:
    """Each ship's position when the satellite passed over it, interpolated between its
    reports before and after; ships with reports on one side only are placed by speed and
    course, if the report is at most 3 minutes old."""
    info = json.loads((folder / "scene.json").read_text())
    start = datetime.fromisoformat(info["start"].replace("Z", "+00:00"))
    tracks: dict[str, list[dict]] = {}
    with (folder / "ais.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            row["t"] = (datetime.fromisoformat(row["time"]) - start).total_seconds()
            tracks.setdefault(row["mmsi"], []).append(row)
    ships = []
    for mmsi, reports in tracks.items():
        reports.sort(key=lambda r: r["t"])
        lats = np.array([float(r["lat"]) for r in reports])
        lons = np.array([float(r["lon"]) for r in reports])
        times = np.array([r["t"] for r in reports])
        t = float(pass_time(info, np.array([np.median(lats)]))[0])
        before, after = times <= t, times >= t
        if before.any() and after.any():
            i, j = np.flatnonzero(before)[-1], np.flatnonzero(after)[0]
            share = 0.0 if times[j] == times[i] else (t - times[i]) / (times[j] - times[i])
            lat = lats[i] + share * (lats[j] - lats[i])
            lon = lons[i] + share * (lons[j] - lons[i])
            gap = times[j] - times[i]
            if gap > 600:
                continue
        else:
            k = np.flatnonzero(before)[-1] if before.any() else np.flatnonzero(after)[0]
            dt = t - times[k]
            if abs(dt) > 180:
                continue
            sog, cog = float(reports[k]["sog"]), float(reports[k]["cog"])
            speed = 0.0 if np.isnan(sog) or np.isnan(cog) else sog * 1852 / 3600
            north_m = speed * np.cos(np.radians(cog)) * dt
            east_m = speed * np.sin(np.radians(cog)) * dt
            lat = lats[k] + north_m / 111_320
            lon = lons[k] + east_m / (111_320 * np.cos(np.radians(lats[k])))
        # Static data (length, name, type) comes with some reports only.
        lengths = [float(r["length"]) for r in reports if r["length"] not in ("", "nan")]
        ships.append(
            {
                "mmsi": mmsi,
                "lat": float(lat),
                "lon": float(lon),
                "sog": float(reports[-1]["sog"]),
                "length": max(lengths) if lengths else float("nan"),
                "type": next((r["type"] for r in reports if r["type"] != "Undefined"), ""),
                "name": next((r["name"] for r in reports if r["name"]), ""),
            }
        )
    return ships


def open_sea(water: np.ndarray, coast_m: float) -> np.ndarray:
    """Water at least ``coast_m`` from land; land beyond the array's edge is not known."""
    from scipy import ndimage

    return ndimage.distance_transform_edt(water > 0) * 10.0 >= coast_m


def compare(folder: Path, tolerance_m: float, contrast_db: float, coast_m: float) -> dict:
    import rasterio
    from rasterio.warp import transform as warp

    # Tiles overlap by 51 px, more than the strip, so it is the same across tile edges.
    centres, scores, water_share = scan_scene(
        folder,
        water_file="water.tif",
        is_water=lambda w: open_sea(w, coast_m),
        contrast_db=contrast_db,
    )
    with rasterio.open(folder / "VV_dB.tif") as src:
        crs, inverse, transform = src.crs, ~src.transform, src.transform
        height, width = src.height, src.width
        vv = src.read(1)
    with rasterio.open(folder / "water.tif") as src:
        water = open_sea(src.read(1), coast_m)

    ships = ships_at_pass(folder)
    xs, ys = warp("EPSG:4326", crs, [s["lon"] for s in ships], [s["lat"] for s in ships])
    seen = []
    for ship, x, y in zip(ships, xs, ys, strict=True):
        col, row = inverse @ (x, y)
        ship["row"], ship["col"] = row, col
        r, c = int(row), int(col)
        inside = 0 <= r < height and 0 <= c < width
        # Ships in harbours and near the coast are outside the scan of the open sea.
        ship["on_water"] = bool(inside and water[r, c] and np.isfinite(vv[r, c]))
        if ship["on_water"]:
            seen.append(ship)

    ship_rc = np.array([[s["row"], s["col"]] for s in seen]).reshape(-1, 2)
    pairs = _pairs(centres, ship_rc, tolerance_m)
    found_ship = set(pairs[:, 1].tolist())
    found_detection = dict(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist(), strict=True))
    for k, ship in enumerate(seen):
        ship["found"] = k in found_ship
    offsets = [float(np.hypot(*(centres[d] - ship_rc[s])) * 10) for d, s in pairs.tolist()]

    def lonlat(row, col):
        x, y = transform @ (col + 0.5, row + 0.5)
        (lon,), (lat,) = warp(crs, "EPSG:4326", [x], [y])
        return [round(lon, 6), round(lat, 6)]

    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": lonlat(r, c)},
            "properties": {
                "kind": "detection",
                "contrast_db": round(float(v), 1),
                "ais_mmsi": seen[found_detection[i]]["mmsi"] if i in found_detection else None,
            },
        }
        for i, ((r, c), v) in enumerate(zip(centres, scores, strict=True))
    ] + [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(s["lon"], 6), round(s["lat"], 6)]},
            "properties": {"kind": "ais"}
            | {k: s[k] for k in ("mmsi", "name", "type", "length")}
            | {"sog_knots": s["sog"], "on_water": s["on_water"], "found": s.get("found")},
        }
        for s in ships
    ]
    info = json.loads((folder / "scene.json").read_text())
    collection = {
        "type": "FeatureCollection",
        "properties": {"scene": info["product"], "vv_checksum": info["vv_checksum"]}
        | {"contrast_db": contrast_db, "tolerance_m": tolerance_m, "coast_m": coast_m},
        "features": features,
    }
    (folder / "comparison.geojson").write_text(json.dumps(collection))

    lengths = np.array([s["length"] for s in seen])
    found = np.array([s["found"] for s in seen], bool)
    print(f"{folder.name}: {water_share:.0%} open sea, {coast_m:.0f} m or more from land")
    print(f"AIS: {len(ships)} ships in the box, {len(seen)} on the open sea in the scene")
    print(f"CFAR: {len(centres)} detections at {contrast_db} dB")
    for name, pick in [
        ("all", np.ones(len(seen), bool)),
        ("length unknown", np.isnan(lengths)),
        ("under 30 m", lengths < 30),
        ("30 to 100 m", (lengths >= 30) & (lengths < 100)),
        ("100 m or more", lengths >= 100),
    ]:
        if pick.any():
            print(f"  ships {name}: {found[pick].sum()} of {pick.sum()} found")
    unmatched = len(centres) - len(pairs)
    print(f"  detections with no reporting ship within {tolerance_m:.0f} m: {unmatched}")
    if offsets:
        print(f"  distance detection to ship: median {np.median(offsets):.0f} m")
    return collection


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scene = commands.add_parser("scene", help="read a window of a Sentinel-1 scene")
    scene.add_argument("item", help="sentinel-1-rtc item ID on the Planetary Computer")
    scene.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    scene.add_argument("--out", type=Path, default=ROOT / "data" / "sentinel1")
    ais = commands.add_parser("ais", help="keep the AIS reports around the scene's pass")
    ais.add_argument("archive", type=Path, help="a daily aisdk-YYYY-MM-DD.zip")
    ais.add_argument("scene", type=Path)
    run = commands.add_parser("compare", help="run CFAR and compare it with AIS")
    run.add_argument("scene", type=Path)
    run.add_argument("--tolerance-m", type=float, default=TOLERANCE_M)
    run.add_argument("--contrast-db", type=float, default=10.0)
    run.add_argument("--coast-m", type=float, default=COAST_M, help="leave out this strip")
    args = parser.parse_args(argv)
    if args.command == "scene":
        fetch_scene(args.item, args.bbox, args.out)
    elif args.command == "ais":
        extract_ais(args.archive, args.scene)
    else:
        compare(args.scene, args.tolerance_m, args.contrast_db, args.coast_m)


if __name__ == "__main__":
    main()

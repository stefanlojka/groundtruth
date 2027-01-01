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
        data/ais/aisdk-2026-12-13.zip data/sentinel1/<scene> [<scene of the same day> ...]
    uv run --group sentinel1 python scripts/sentinel1_ais.py compare data/sentinel1/<scene> ...

`scene` reads a window of a terrain-corrected Sentinel-1 scene (sentinel-1-rtc) from
Microsoft's Planetary Computer, without an account, and the WorldCover land-cover map's
water class for the same window as the water mask; only the window is downloaded. `ais`
keeps the reports from 15 minutes either side of each scene's pass, reading the day's file
once; it also takes the daily files of US waters (https://marinecadastre.gov/ais), as
GeoParquet (ais-YYYY-MM-DD.parquet) or the earlier years' AIS_YYYY_MM_DD.zip.
`compare` runs the CFAR detector of scripts/xview3.py, writes the result as GeoJSON
beside each scene, and sums up several scenes.

A ship's AIS position is that of its GPS antenna, which AIS also places relative to the
bow, stern and sides, so each ship is moved to its centre. A moving ship also appears
shifted along the satellite's track in a radar image, by the slant range over the
satellite's speed (some 120 s) times the ship's speed towards the radar: a few hundred
meters for a ship at 10 knots. `compare` predicts that shift from the ship's speed and
course and the viewing geometry, and places each ship where the radar shows it. On ten
scenes of Danish waters the shift seen on 146 moving ships followed the prediction (slope
0.98, correlation 0.95), and every detection paired with a ship lay within 250 m of it,
so detections are paired with ships up to 200 m away by default.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from xview3 import scan_scene  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
TOKENS = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
WATER_CLASS = 80  # WorldCover land-cover map: permanent water bodies
MAX_GAP_S = 600.0  # a ship is placed between two reports at most this far apart
MAX_AGE_S = 180.0  # or from one report at most this far from the pass
STILL_M = 200.0  # or where it lay, if its reports before and after are at most this far apart
STILL_KNOTS = 1.0  # and both slower than this
AIS_WINDOW = timedelta(minutes=15)
STILL_WINDOW = timedelta(hours=2)  # reports this far from the pass show where a ship lay
TOLERANCE_M = 200.0
# Sentinel-1's orbit and its interferometric wide swath (IW) mode.
INCLINATION_DEG = 98.18
ALTITUDE_M = 693_000.0
SATELLITE_SPEED = 7_600.0  # m/s
GROUND_TRACK_SPEED = 6_800.0  # m/s, the speed of the point beneath the satellite
IW_INCIDENCE_DEG = (29.1, 46.0)  # near and far edge of the swath
EARTH_RADIUS_M = 6_371_000.0
EARTH_ROTATION = 7.2921e-5  # rad/s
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


def water_mask(bbox: list[float], shape, transform, crs) -> tuple[np.ndarray, list[str]]:
    """1 on the WorldCover land-cover map's water and 0 on its land, on the given grid, and the
    IDs of the map tiles read. The map holds all land but ends some way off the coast: where
    it has nothing is open sea."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    water = np.ones(shape, np.uint8)
    found = _get_json(f"{STAC}/search", {"collections": ["esa-worldcover"], "bbox": bbox})
    # IDs end in the tile's name and sort by year: keep the newest map of each tile.
    tiles = sorted(found["features"], key=lambda t: t["id"])
    newest = {t["id"].rsplit("_", 1)[1]: t for t in tiles}
    for tile in newest.values():
        landcover = np.zeros(shape, np.uint8)
        with rasterio.open(_signed(tile["assets"]["map"]["href"], "esa-worldcover")) as src:
            reproject(
                rasterio.band(src, 1),
                landcover,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
        water[(landcover != 0) & (landcover != WATER_CLASS)] = 0
    return water, sorted(t["id"] for t in newest.values())


def fetch_scene(item_id: str, bbox: list[float], out_root: Path, name: str = "") -> Path:
    """Write the scene's VV and VH backscatter in dB and a water mask, for ``bbox``
    (degrees), into ``out_root``/<item_id>, or <item_id>_<name> for a named window; returns
    that folder."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    item = _get_json(f"{STAC}/collections/sentinel-1-rtc/items/{item_id}")
    out = out_root / (f"{item_id}_{name}" if name else item_id)
    out.mkdir(parents=True, exist_ok=True)
    env = rasterio.Env(**HTTP_OPTIONS)
    env.__enter__()
    # Both polarizations share the grid; the window is the same in each.
    for band in ("vv", "vh"):
        with rasterio.open(_signed(item["assets"][band]["href"], "sentinel-1-rtc")) as src:
            bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
            window = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            power = src.read(1, window=window)
            transform, crs = src.window_transform(window), src.crs
        with np.errstate(divide="ignore", invalid="ignore"):
            db = np.where((power > 0) & (power != -32768), 10 * np.log10(power), np.nan)
        profile = {"driver": "GTiff", "width": power.shape[1], "height": power.shape[0]}
        profile |= {"count": 1, "crs": crs, "transform": transform}
        profile |= {"compress": "deflate", "tiled": True}
        path = out / f"{band.upper()}_dB.tif"
        with rasterio.open(path, "w", dtype="float32", nodata=np.nan, **profile) as f:
            f.write(db.astype(np.float32), 1)

    water, landcover = water_mask(bbox, power.shape, transform, crs)
    env.__exit__(None, None, None)
    with rasterio.open(out / "water.tif", "w", dtype="uint8", **profile) as f:
        f.write(water, 1)

    props = item["properties"]
    geometry = item["geometry"]
    rings = geometry["coordinates"] if geometry["type"] == "Polygon" else geometry["coordinates"][0]
    info = {
        "item": item_id,
        "window": name,
        "product": props.get("s1:product_identifier"),
        "start": props["start_datetime"],
        "end": props["end_datetime"],
        "orbit_state": props["sat:orbit_state"],
        "bbox": bbox,
        "item_bbox": item["bbox"],
        "footprint": rings[0],
        "vv_checksum": item["assets"]["vv"].get("file:checksum"),
        "vh_checksum": item["assets"]["vh"].get("file:checksum"),
        "landcover": landcover,
    }
    (out / "scene.json").write_text(json.dumps(info, indent=1))
    print(f"{out.name}: {power.shape[1]} x {power.shape[0]} px, {water.mean():.0%} water")
    return out


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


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


AIS_COLUMNS = ["time", "mmsi", "lat", "lon", "sog", "cog", "heading", "length", "type", "name"]
# AIS places the GPS antenna by its distances to the bow (A), stern (B), port (C) and
# starboard (D).
AIS_COLUMNS += ["to_bow", "to_stern", "to_port", "to_starboard"]


def _danish_reports(archive: Path, windows: list[tuple]):
    """The ships' reports in a daily file of the Danish Maritime Authority, each as its time
    and a row of ``AIS_COLUMNS``."""
    with zipfile.ZipFile(archive) as z:
        (member,) = [n for n in z.namelist() if n.endswith(".csv")]
        reader = csv.reader(io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace"))
        header = [h.lstrip("# ").strip() for h in next(reader)]
        col = {name: header.index(name) for name in header}
        for row in reader:
            when = datetime.strptime(row[col["Timestamp"]], "%d/%m/%Y %H:%M:%S")
            when = when.replace(tzinfo=UTC)
            if not any(first <= when <= last for first, last, _, _ in windows):
                continue
            if row[col["Type of mobile"]] not in ("Class A", "Class B"):
                continue
            values = [when.isoformat(), row[col["MMSI"]]]
            values += [_number(row[col[c]]) for c in ("Latitude", "Longitude")]
            values += [_number(row[col[c]]) for c in ("SOG", "COG", "Heading", "Length")]
            values += [row[col["Ship type"]], row[col["Name"]]]
            values += [_number(row[col[c]]) if c in col else float("nan") for c in "ABCD"]
            yield when, values


def _ship_type(code: float) -> str:
    """The kind of ship an AIS ship type number stands for, as the Danish files name it."""
    if not np.isfinite(code):
        return "Undefined"
    special = {30: "Fishing", 31: "Towing", 32: "Towing", 36: "Sailing", 37: "Pleasure"}
    tens = {4: "HSC", 5: "Service", 6: "Passenger", 7: "Cargo", 8: "Tanker"}
    return special.get(int(code), tens.get(int(code) // 10, "Other"))


def _us_reports(archive: Path, windows: list[tuple]):
    """The same from a daily file of the United States' MarineCadastre, which has a ship's
    length but not where its antenna is. Parts of the file from other hours aren't read."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    file = pq.ParquetFile(archive)
    column = file.schema_arrow.names.index("base_date_time")
    numbers = ["sog", "cog", "heading", "length", "vessel_type"]
    # The file's times are UTC without saying so.
    spans = [tuple(t.replace(tzinfo=None) for t in window[:2]) for window in windows]
    for i in range(file.num_row_groups):
        times = file.metadata.row_group(i).column(column).statistics
        known = times is not None and times.has_min_max
        if known and all(times.min > last or times.max < first for first, last in spans):
            continue
        when = file.read_row_group(i, columns=["base_date_time"])["base_date_time"]
        near = [pc.and_(pc.greater_equal(when, a), pc.less_equal(when, b)) for a, b in spans]
        keep = near[0]
        for other in near[1:]:
            keep = pc.or_(keep, other)
        if not pc.any(keep).as_py():
            continue
        names = ["base_date_time", "mmsi", *numbers, "vessel_name", "transceiver", "geometry"]
        rows = file.read_row_group(i, columns=names).filter(keep).to_pylist()
        for row in rows:
            if row["transceiver"] not in ("A", "B") or row["geometry"] is None:
                continue
            order, kind, lon, lat = struct.unpack("<bIdd", row["geometry"])
            if (order, kind) != (1, 1):
                raise ValueError(f"{archive.name}: a position isn't a little-endian WKB point")
            at = row["base_date_time"].replace(tzinfo=UTC)
            sog, cog, heading, length, code = (
                float("nan") if row[n] is None else float(row[n]) for n in numbers
            )
            values = [at.isoformat(), str(row["mmsi"]), lat, lon, sog, cog, heading, length]
            values += [_ship_type(code), row["vessel_name"] or "", *[float("nan")] * 4]
            yield at, values


def _us_table_reports(archive: Path, windows: list[tuple]):
    """The same from MarineCadastre's daily files of the years before the GeoParquet ones,
    AIS_YYYY_MM_DD.zip: a table as text, with times in UTC."""
    with zipfile.ZipFile(archive) as z:
        (member,) = [n for n in z.namelist() if n.endswith(".csv")]
        reader = csv.reader(io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace"))
        header = next(reader)
        col = {name: header.index(name) for name in header}
        # The files of early 2021 spell this heading "TranscieverClass".
        (kind,) = [n for n in header if n in ("TransceiverClass", "TranscieverClass")]
        spans = [(first.isoformat()[:19], last.isoformat()[:19]) for first, last, _, _ in windows]
        for row in reader:
            text = row[col["BaseDateTime"]]
            # Compared as text first: a day has millions of rows, most from other hours.
            if not any(first <= text <= last for first, last in spans):
                continue
            if row[col[kind]] not in ("A", "B"):
                continue
            when = datetime.fromisoformat(text).replace(tzinfo=UTC)
            values = [when.isoformat(), row[col["MMSI"]]]
            values += [_number(row[col[c]]) for c in ("LAT", "LON", "SOG", "COG", "Heading")]
            values += [_number(row[col["Length"]]), _ship_type(_number(row[col["VesselType"]]))]
            values += [row[col["VesselName"]], *[float("nan")] * 4]
            yield when, values


def _piraeus_reports(archive: Path, windows: list[tuple]):
    """The same from a year of the Piraeus AIS dataset, a file per month, not in order of time.
    It names ships by a made-up number and holds neither their length nor their type."""
    unknown = float("nan")
    months = {f"{t:%b%Y}".lower() for window in windows for t in window[:2]}
    spans = [tuple(t.timestamp() * 1000 for t in window[:2]) for window in windows]
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.removesuffix(".csv")[-7:] in months]
        for name in names:
            with io.TextIOWrapper(z.open(name), encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    at = float(row.get("t") or row["timestamp"])  # named so in 2019, 2017-18
                    if not any(first <= at <= last for first, last in spans):
                        continue
                    when = datetime.fromtimestamp(at / 1000, UTC)
                    values = [when.isoformat(), row["vessel_id"]]
                    values += [
                        _number(row[k]) for k in ("lat", "lon", "speed", "course", "heading")
                    ]
                    yield when, [*values, unknown, "Undefined", "", *[unknown] * 4]


def _port_reports(archive: Path, windows: list[tuple]):
    """The same from a month of the dataset of 11 port areas, aisstream_positions_*.parquet,
    in order of ship, not of time. The ships' sizes and types come from the month's
    aisstream_static_*.parquet next to it. Its time is when a report was received."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    sizes = ["dim_a", "dim_b", "dim_c", "dim_d"]  # to bow, stern, port and starboard
    ships: dict[int, dict] = {}
    static = pq.ParquetFile(archive.with_name(archive.name.replace("positions", "static")))
    for i in range(static.num_row_groups):
        rows = static.read_row_group(i, columns=["mmsi", "ship_type", *sizes, "ship_name"])
        # A ship's name, type and size can come in different reports; the last known count.
        last = rows.group_by("mmsi", use_threads=False).aggregate(
            [(name, "last") for name in ("ship_type", *sizes, "ship_name")]
        )
        for row in last.to_pylist():
            known = {k.removesuffix("_last"): v for k, v in row.items() if v is not None}
            ships.setdefault(row["mmsi"], {}).update(known)
    file = pq.ParquetFile(archive)
    names = ["mmsi", "lat", "lon", "sog", "cog", "heading"]
    for i in range(file.num_row_groups):
        when = file.read_row_group(i, columns=["ts"])["ts"]
        keep = pa.chunked_array([pa.array(np.zeros(len(when), bool))])
        for first, last, *_ in windows:
            keep = pc.or_(keep, pc.and_(pc.greater_equal(when, first), pc.less_equal(when, last)))
        if not pc.any(keep).as_py():
            continue
        for row in file.read_row_group(i, columns=["ts", *names]).filter(keep).to_pylist():
            if not row["mmsi"] or row["lat"] is None or row["lon"] is None:
                continue
            at, ship = row["ts"], ships.get(row["mmsi"], {})
            values = [float("nan") if row[n] is None else float(row[n]) for n in names[1:]]
            bow, stern, port, starboard = (float(ship.get(n) or 0) for n in sizes)
            length = bow + stern or float("nan")
            if not (bow and stern and port and starboard):  # the antenna's place isn't known
                bow = stern = port = starboard = float("nan")
            kind = _ship_type(float(ship.get("ship_type") or "nan"))
            text = [length, kind, (ship.get("ship_name") or "").strip()]
            yield (
                at,
                [at.isoformat(), str(row["mmsi"]), *values, *text, bow, stern, port, starboard],
            )


def _reader(archive: Path):
    """What reads the reports of ``archive``, told by its name."""
    if archive.name.startswith("unipi_ais_dynamic"):
        return _piraeus_reports
    if archive.name.startswith("aisstream_positions"):
        return _port_reports
    if archive.name.startswith("AIS_"):
        return _us_table_reports
    return _us_reports if archive.suffix == ".parquet" else _danish_reports


def lengths_in(archive: Path, ships: set[str]) -> dict[str, float]:
    """The length each of ``ships`` (by MMSI) reports anywhere in ``archive``, at whatever
    place and hour: a day's file can lack the length of a ship that another day's holds."""
    always = (datetime(1970, 1, 1, tzinfo=UTC), datetime(2200, 1, 1, tzinfo=UTC), None, None)
    found = {}
    for _, values in _reader(archive)(archive, [always]):
        if values[1] in ships and values[7] > 0:
            found[values[1]] = values[7]
    return found


def extract_ais(archive: Path, folders: list[Path]) -> None:
    """Each scene's AIS reports, from 15 minutes before to 15 minutes after its pass and
    within its box, as ais.csv in its folder, in one pass over the day's archive. Of each
    ship's reports up to 2 hours before and after, the nearest on either side are kept too.
    Only ships (AIS class A and B) are kept."""
    windows = []
    for folder in folders:
        info = json.loads((folder / "scene.json").read_text())
        start, end = (_time(info[k]) for k in ("start", "end"))
        windows.append((start - STILL_WINDOW, end + STILL_WINDOW, info["bbox"], folder))
    margin = 0.05
    files = [(w[3] / "ais.csv").open("w", newline="") for w in windows]
    writers = [csv.writer(f) for f in files]
    kept = [0] * len(windows)
    nearest: list[dict] = [{} for _ in windows]  # beyond AIS_WINDOW, by ship and side
    for out in writers:
        out.writerow(AIS_COLUMNS)
    for when, values in _reader(archive)(archive, windows):
        lat, lon = values[2:4]
        for k, (first, last, (west, south, east, north), _) in enumerate(windows):
            if (
                first <= when <= last
                and south - margin <= lat <= north + margin
                and west - margin <= lon <= east + margin
            ):
                early = first + STILL_WINDOW - AIS_WINDOW - when
                late = when - (last - STILL_WINDOW + AIS_WINDOW)
                away = max(early, late)
                if away <= timedelta(0):
                    writers[k].writerow(values)
                    kept[k] += 1
                    continue
                side = values[1], early > late
                if side not in nearest[k] or away < nearest[k][side][0]:
                    nearest[k][side] = away, values
    for out, more in zip(writers, nearest, strict=True):
        out.writerows(values for _, values in more.values())
    for f, n, w in zip(files, kept, windows, strict=True):
        f.close()
        print(f"{w[3].name}: {n} reports kept")


def ships_at_pass(folder: Path) -> list[dict]:
    """Each ship's position when the satellite passed over it, interpolated between its
    reports before and after, if they are at most 10 minutes apart. Otherwise a ship is placed
    by the speed and course of its nearest report, if that is at most 3 minutes away, or where
    it lay, if it lay in the same place before and after. Others are left out."""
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
        i, j = np.searchsorted(times, t, "right") - 1, np.searchsorted(times, t, "left")
        k = int(np.argmin(np.abs(times - t)))
        dt = t - times[k]
        between = i >= 0 and j < len(times)
        if between and times[j] - times[i] > MAX_GAP_S:
            east = (lons[j] - lons[i]) * np.cos(np.radians(lats[i]))
            moved = np.hypot(lats[j] - lats[i], east) * 111_320
            slow = all(float(reports[n]["sog"]) < STILL_KNOTS for n in (i, j))
            between = abs(dt) > MAX_AGE_S and moved <= STILL_M and slow
        if between:
            share = 0.0 if times[j] == times[i] else (t - times[i]) / (times[j] - times[i])
            lat = lats[i] + share * (lats[j] - lats[i])
            lon = lons[i] + share * (lons[j] - lons[i])
        else:
            if abs(dt) > MAX_AGE_S:
                continue
            sog, cog = float(reports[k]["sog"]), float(reports[k]["cog"])
            lat, lon = lats[k], lons[k]
            if np.isfinite(sog) and np.isfinite(cog):  # else left where it was
                speed = sog * 1852 / 3600
                north_m = speed * np.cos(np.radians(cog)) * dt
                east_m = speed * np.sin(np.radians(cog)) * dt
                lat, lon = _move(lat, lon, north_m, east_m)
        nearest = reports[int(np.argmin(np.abs(times - t)))]
        sog, cog = float(nearest["sog"]), float(nearest["cog"])

        # Static data (length, name, type, antenna position) comes with some reports only.
        def static(key, reports=reports):
            values = [float(r.get(key, "nan") or "nan") for r in reports]
            values = [v for v in values if np.isfinite(v)]
            return max(values) if values else float("nan")

        bow, stern, starboard, port = (
            static(k) for k in ("to_bow", "to_stern", "to_starboard", "to_port")
        )
        length = static("length")
        if np.isnan(length) and np.isfinite(bow + stern):
            length = bow + stern
        reported = float(nearest.get("heading", "nan") or "nan")
        if not 0 <= reported < 360:  # 511 means not available
            reported = float("nan")
        heading = cog if np.isnan(reported) and sog >= 1 else reported
        at_centre = bool(np.isfinite([heading, bow, stern, starboard, port]).all())
        lat, lon = antenna_to_centre(lat, lon, heading, bow, stern, starboard, port)
        ships.append(
            {
                "mmsi": mmsi,
                "lat": float(lat),
                "lon": float(lon),
                "sog": sog,
                "cog": cog,
                "heading": reported,  # as reported at the pass, NaN where the ship gives none
                "at_centre": at_centre,  # the place is the ship's middle, not its antenna
                "length": length,
                "type": next((r["type"] for r in reports if r["type"] != "Undefined"), ""),
                "name": next((r["name"] for r in reports if r["name"]), ""),
            }
        )
    return ships


def _move(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    return lat + north_m / 111_320, lon + east_m / (111_320 * np.cos(np.radians(lat)))


def antenna_to_centre(lat, lon, heading, bow, stern, starboard, port) -> tuple[float, float]:
    """The ship's centre, from its GPS antenna's position and the antenna's distances to
    bow, stern, starboard and port; unchanged where the heading or a distance is unknown."""
    if not np.isfinite([heading, bow, stern, starboard, port]).all():
        return lat, lon
    ahead, right = (bow - stern) / 2, (starboard - port) / 2
    h = np.radians(heading)
    north = ahead * np.cos(h) - right * np.sin(h)
    east = ahead * np.sin(h) + right * np.cos(h)
    return _move(lat, lon, north, east)


def satellite_heading(info: dict, lat: float) -> float:
    """The direction the satellite flies over latitude ``lat``, degrees from north, seen
    from the turning Earth."""
    phi = np.radians(lat)
    sin_psi = np.clip(np.cos(np.radians(INCLINATION_DEG)) / np.cos(phi), -1, 1)
    north = GROUND_TRACK_SPEED * np.sqrt(1 - sin_psi**2)
    if info["orbit_state"] == "descending":
        north = -north
    east = GROUND_TRACK_SPEED * sin_psi - EARTH_ROTATION * EARTH_RADIUS_M * np.cos(phi)
    return float(np.degrees(np.arctan2(east, north)) % 360)


def incidence(info: dict, lat: float, lon: float) -> float:
    """The radar's incidence angle at a point, degrees, from where the point lies across
    the swath: Sentinel-1 looks to the right of its track, from the near edge of the
    swath at 29.1 degrees to the far edge at 46 degrees."""
    look = np.radians(satellite_heading(info, lat) + 90)
    ring = np.array(info["footprint"], np.float64)
    east = (ring[:, 0] - lon) * 111_320 * np.cos(np.radians(lat))
    north = (ring[:, 1] - lat) * 111_320
    across = east * np.sin(look) + north * np.cos(look)  # towards the far edge
    share = -across.min() / (across.max() - across.min())
    near, far = IW_INCIDENCE_DEG
    return float(near + np.clip(share, 0, 1) * (far - near))


def azimuth_shift(info: dict, lat: float, lon: float, sog: float, cog: float):
    """How far the radar image shows a moving ship from where it is: ``(north_m, east_m)``.

    The radar places a target where its echo has no Doppler shift. A ship moving towards
    the radar adds a Doppler shift that the satellite's own motion cancels only after the
    satellite has passed, so the ship appears ahead along the track, by the slant range
    over the satellite's speed times the ship's speed towards the radar.
    """
    if not np.isfinite([sog, cog]).all() or sog == 0:
        return 0.0, 0.0
    heading = satellite_heading(info, lat)
    theta = np.radians(incidence(info, lat, lon))
    above = EARTH_RADIUS_M + ALTITUDE_M
    slant = np.sqrt(above**2 - (EARTH_RADIUS_M * np.sin(theta)) ** 2)
    slant -= EARTH_RADIUS_M * np.cos(theta)
    away = sog * 1852 / 3600 * np.cos(np.radians(cog - heading - 90))
    ahead = slant * (-away * np.sin(theta)) / SATELLITE_SPEED
    h = np.radians(heading)
    return float(ahead * np.cos(h)), float(ahead * np.sin(h))


def close_pairs(detections: np.ndarray, ships: np.ndarray, tolerance_m: float) -> np.ndarray:
    """Pairs ``(K, 2)`` of detection and ship indices closer than the tolerance: as many as
    possible, and of those the closest.

    xView3's scoring (``xview3.score``) instead makes the total distance of all pairs least
    and then drops the far ones. That can give a ship a far detection although its own is
    beside it, so it is kept for xView3 only."""
    from scipy.optimize import linear_sum_assignment

    if not len(detections) or not len(ships):
        return np.zeros((0, 2), int)
    distance = np.hypot(*(detections[:, None] - ships[None]).transpose(2, 0, 1)) * 10.0
    far = 1e6  # more than all close pairs together, so that one more close pair always wins
    rows, cols = linear_sum_assignment(np.where(distance < tolerance_m, distance, far))
    close = distance[rows, cols] < tolerance_m
    return np.stack([rows[close], cols[close]], 1)


def open_sea(water: np.ndarray, coast_m: float) -> np.ndarray:
    """Water at least ``coast_m`` from land; land beyond the array's edge is not known."""
    from scipy import ndimage

    if np.all(water):  # with no land, the distance to it is not defined
        return np.ones(np.shape(water), bool)
    return ndimage.distance_transform_edt(water > 0) * 10.0 >= coast_m


def compare(
    folder: Path,
    tolerance_m: float = TOLERANCE_M,
    contrast_db: float = 10.0,
    coast_m: float = COAST_M,
    shift: bool = True,
) -> dict:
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

    info = json.loads((folder / "scene.json").read_text())
    ships = ships_at_pass(folder)
    for s in ships:
        north, east = azimuth_shift(info, s["lat"], s["lon"], s["sog"], s["cog"])
        if not shift:
            north = east = 0.0
        s["shift_m"] = round(float(np.hypot(north, east)), 1)
        # Where the radar shows the ship.
        s["image_lat"], s["image_lon"] = _move(s["lat"], s["lon"], north, east)
    xs, ys = warp(
        "EPSG:4326", crs, [s["image_lon"] for s in ships], [s["image_lat"] for s in ships]
    )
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
    pairs = close_pairs(centres, ship_rc, tolerance_m)
    found_ship = set(pairs[:, 1].tolist())
    found_detection = dict(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist(), strict=True))
    for k, ship in enumerate(seen):
        ship["found"] = k in found_ship
    for d, s in pairs.tolist():
        seen[s]["offset_m"] = round(float(np.hypot(*(centres[d] - ship_rc[s])) * 10), 1)
    offsets = [s["offset_m"] for s in seen if s["found"]]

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
                "row": float(r),
                "col": float(c),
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
            | {k: s[k] for k in ("mmsi", "name", "type", "length", "on_water", "shift_m")}
            | {"sog_knots": s["sog"], "cog": s["cog"], "found": s.get("found")}
            | {"offset_m": s.get("offset_m")}
            # Where the radar should show the ship, in the scene's pixels.
            | {"row": round(float(s["row"]), 2), "col": round(float(s["col"]), 2)},
        }
        for s in ships
    ]
    sea_km2 = float((water & np.isfinite(vv)).sum()) * 100 / 1e6
    collection = {
        "type": "FeatureCollection",
        "properties": {"scene": info["product"], "window": info.get("window", "")}
        | {"vv_checksum": info["vv_checksum"], "open_sea_km2": round(sea_km2, 1)}
        | {"contrast_db": contrast_db, "tolerance_m": tolerance_m, "coast_m": coast_m}
        | {"shift": shift},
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


LENGTHS = [
    ("length unknown", lambda n: np.isnan(n)),
    ("under 30 m", lambda n: n < 30),
    ("30 to 100 m", lambda n: (n >= 30) & (n < 100)),
    ("100 m or more", lambda n: n >= 100),
]


def summary(results: list[dict]) -> dict:
    """Totals over the compared scenes: ships found by length, detections with no
    reporting ship per 1,000 km2 of open sea, and how far detections lie from ships."""
    ships = [f["properties"] for r in results for f in r["features"]]
    ships = [s for s in ships if s["kind"] == "ais" and s["on_water"]]
    detections = [f["properties"] for r in results for f in r["features"]]
    detections = [d for d in detections if d["kind"] == "detection"]
    sea_km2 = sum(r["properties"]["open_sea_km2"] for r in results)
    lengths = np.array([s["length"] if s["length"] is not None else np.nan for s in ships])
    found = np.array([bool(s["found"]) for s in ships])
    offsets = np.array([s["offset_m"] for s in ships if s["found"]])
    unmatched = sum(d["ais_mmsi"] is None for d in detections)
    out = {
        "scenes": len(results),
        "open_sea_km2": round(sea_km2),
        "ships": len(ships),
        "found": int(found.sum()),
        "by_length": {
            name: [int(found[pick(lengths)].sum()), int(pick(lengths).sum())]
            for name, pick in LENGTHS
        },
        "detections": len(detections),
        "unmatched": unmatched,
        "unmatched_per_1000_km2": round(1000 * unmatched / sea_km2, 1) if sea_km2 else None,
        "offset_m_median": round(float(np.median(offsets)), 1) if len(offsets) else None,
        "offset_m_p90": round(float(np.percentile(offsets, 90)), 1) if len(offsets) else None,
    }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scene = commands.add_parser("scene", help="read a window of a Sentinel-1 scene")
    scene.add_argument("item", help="sentinel-1-rtc item ID on the Planetary Computer")
    scene.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    scene.add_argument("--name", default="", help="name of the window, for its folder")
    scene.add_argument("--out", type=Path, default=ROOT / "data" / "sentinel1")
    ais = commands.add_parser("ais", help="keep the AIS reports around the scenes' passes")
    ais.add_argument("archive", type=Path, help="aisdk-YYYY-MM-DD.zip or ais-YYYY-MM-DD.parquet")
    ais.add_argument("scenes", type=Path, nargs="+", help="scene folders of that day")
    run = commands.add_parser("compare", help="run CFAR and compare it with AIS")
    run.add_argument("scenes", type=Path, nargs="+")
    run.add_argument("--tolerance-m", type=float, default=TOLERANCE_M)
    run.add_argument("--contrast-db", type=float, default=10.0)
    run.add_argument("--coast-m", type=float, default=COAST_M, help="leave out this strip")
    run.add_argument("--no-shift", action="store_true", help="don't predict moving ships' shift")
    args = parser.parse_args(argv)
    if args.command == "scene":
        fetch_scene(args.item, args.bbox, args.out, args.name)
    elif args.command == "ais":
        extract_ais(args.archive, args.scenes)
    else:
        results = []
        for folder in args.scenes:
            results.append(
                compare(folder, args.tolerance_m, args.contrast_db, args.coast_m, not args.no_shift)
            )
            print()
        if len(results) > 1:
            totals = summary(results)
            print(f"{totals['scenes']} scenes, {totals['open_sea_km2']} km2 of open sea")
            print(f"ships found: {totals['found']} of {totals['ships']}")
            for name, (found, count) in totals["by_length"].items():
                if count:
                    print(f"  {name}: {found} of {count}")
            print(
                f"detections: {totals['detections']}, with no reporting ship within "
                f"{args.tolerance_m:.0f} m: {totals['unmatched']}, "
                f"{totals['unmatched_per_1000_km2']} per 1,000 km2"
            )
            if totals["offset_m_median"] is not None:
                print(
                    f"distance detection to ship: median {totals['offset_m_median']:.0f} m, "
                    f"90% within {totals['offset_m_p90']:.0f} m"
                )


if __name__ == "__main__":
    main()

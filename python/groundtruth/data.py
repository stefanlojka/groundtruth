"""Dataset download, parsing and splitting.

Both datasets are published by Planet/rhammell on Kaggle under CC BY-SA 4.0 and share a
file naming scheme: ``{label}__{scene id}__{longitude}_{latitude}.png`` where label is
``1`` for the object (plane or ship) and ``0`` for anything else.

Tiles cut from the same satellite scene look alike, so the train/validation/test split is
made per *scene*, never per tile. A random per-tile split would leak near-duplicates
between splits and inflate the reported metrics.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")
_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
_DOWNLOAD_TIMEOUT_S = 60


@dataclass(frozen=True)
class DatasetSpec:
    """Static facts about one of the two tile datasets."""

    task: str
    kaggle_slug: str
    archive_dir: str  # folder inside the zip that holds the tiles
    tile_size: int  # tiles are square, tile_size x tile_size pixels
    positive_label: str
    negative_label: str


DATASETS: dict[str, DatasetSpec] = {
    "planes": DatasetSpec(
        task="planes",
        kaggle_slug="rhammell/planesnet",
        archive_dir="planesnet",
        tile_size=20,
        positive_label="plane",
        negative_label="no-plane",
    ),
    "ships": DatasetSpec(
        task="ships",
        kaggle_slug="rhammell/ships-in-satellite-imagery",
        archive_dir="shipsnet",
        tile_size=80,
        positive_label="ship",
        negative_label="no-ship",
    ),
}


@dataclass(frozen=True)
class TileInfo:
    label: int
    scene_id: str
    longitude: float
    latitude: float


def parse_tile_name(name: str) -> TileInfo:
    """Parse ``1__20160714_165520_0c59__-118.4316_33.9376.png`` into its parts."""
    stem = name[:-4] if name.lower().endswith(".png") else name
    parts = stem.split("__")
    if len(parts) != 3:
        raise ValueError(f"unexpected tile name: {name!r}")
    label_text, scene_id, coords = parts
    if label_text not in ("0", "1"):
        raise ValueError(f"unexpected label {label_text!r} in tile name: {name!r}")
    if not scene_id:
        raise ValueError(f"empty scene id in tile name: {name!r}")
    lon_text, sep, lat_text = coords.partition("_")
    if not sep:
        raise ValueError(f"unexpected coordinates in tile name: {name!r}")
    lon, lat = float(lon_text), float(lat_text)
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise ValueError(f"non-finite coordinates in tile name: {name!r}")
    return TileInfo(int(label_text), scene_id, lon, lat)


def split_for_scene(scene_id: str, seed: int = 0) -> str:
    """Assign a scene to train (70%), val (15%) or test (15%).

    The assignment hashes the scene id, so it is stable across runs and machines and does
    not depend on which other scenes exist.
    """
    digest = hashlib.sha256(f"{seed}:{scene_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


@dataclass
class TileSet:
    """All tiles of one dataset, held in memory (they are tiny)."""

    spec: DatasetSpec
    images: np.ndarray  # uint8, shape (N, H, W, 3), RGB
    labels: np.ndarray  # uint8, shape (N,), 1 = positive
    scene_ids: np.ndarray  # str, shape (N,)
    # float64, shape (N, 2): longitude and latitude of each tile's centre, from its file name
    # (NaN when only a cache from before they were recorded is left).
    coordinates: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def split_mask(self, split: str, seed: int = 0) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        return np.array([split_for_scene(s, seed) == split for s in self.scene_ids], dtype=bool)

    def subset(self, split: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        mask = self.split_mask(split, seed)
        return self.images[mask], self.labels[mask]


def _from_cache(spec: DatasetSpec, z) -> TileSet:
    if "coordinates" in z.files:
        coordinates = z["coordinates"]
    else:
        coordinates = np.full((len(z["labels"]), 2), np.nan)
    return TileSet(spec, z["images"], z["labels"], z["scene_ids"], coordinates)


def dataset_dir(data_dir: Path, task: str) -> Path:
    return data_dir / task


def download(task: str, data_dir: Path, *, force: bool = False) -> Path:
    """Download and unpack one dataset into ``data_dir/<task>/{tiles,scenes}``."""
    spec = DATASETS[task]
    out = dataset_dir(data_dir, task)
    tiles_dir, scenes_dir = out / "tiles", out / "scenes"
    if tiles_dir.is_dir() and any(tiles_dir.iterdir()) and not force:
        return out

    out.mkdir(parents=True, exist_ok=True)
    archive = out / "archive.zip"
    if not archive.exists() or force:
        url = _DOWNLOAD_URL.format(slug=spec.kaggle_slug)
        request = urllib.request.Request(url, headers={"User-Agent": "groundtruth"})
        partial = archive.with_suffix(".part")
        try:
            with (
                urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT_S) as response,
                partial.open("wb") as fh,
            ):
                shutil.copyfileobj(response, fh, length=1 << 20)
            partial.replace(archive)
        except Exception:
            partial.unlink(missing_ok=True)
            raise

    # Unpack beside the dataset and swap the result in only once it is complete. A non-empty
    # tiles folder is what marks a dataset as downloaded, so an interrupted extraction must
    # never leave a partial one, and a failed forced download must not destroy the old one.
    staged_tiles, staged_scenes = out / "tiles.extracting", out / "scenes.extracting"
    for staged in (staged_tiles, staged_scenes):
        shutil.rmtree(staged, ignore_errors=True)  # left over from an earlier interruption
    try:
        _extract(archive, spec, staged_tiles, staged_scenes)
    except BaseException as error:  # including Ctrl-C, which also leaves a partial folder
        shutil.rmtree(staged_tiles, ignore_errors=True)
        shutil.rmtree(staged_scenes, ignore_errors=True)
        if isinstance(error, zipfile.BadZipFile):
            archive.unlink(missing_ok=True)  # a broken archive must be downloaded again
        raise
    for staged, final in ((staged_scenes, scenes_dir), (staged_tiles, tiles_dir)):  # tiles last
        shutil.rmtree(final, ignore_errors=True)
        staged.replace(final)
    (out / "tiles.npz").unlink(missing_ok=True)  # cache is stale after a fresh extract
    archive.unlink()
    return out


def _extract(archive: Path, spec: DatasetSpec, tiles_dir: Path, scenes_dir: Path) -> None:
    """Unpack tiles and scenes, skipping the large JSON duplicate of the tiles.

    Members are written under their base name only, so a crafted archive cannot place
    files outside the two target folders.
    """
    tiles_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            path = PurePosixPath(member.filename)
            if member.is_dir() or not path.parts or path.suffix.lower() != ".png":
                continue
            if path.parts[0] == spec.archive_dir:
                target = tiles_dir / path.name
            elif path.parts[0] == "scenes":
                target = scenes_dir / path.name
            else:
                continue
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def load_tiles(task: str, data_dir: Path) -> TileSet:
    """Load every tile of a dataset, using an ``.npz`` cache after the first read.

    The cache records a fingerprint of the tile files and is used only while it matches,
    so adding, removing, renaming or overwriting a PNG makes the next call re-read them.
    """
    spec = DATASETS[task]
    out = dataset_dir(data_dir, task)
    tiles_dir = out / "tiles"
    cache = out / "tiles.npz"

    if not tiles_dir.is_dir():
        if cache.exists():  # the PNGs were deleted after caching; the cache is all there is
            with np.load(cache) as z:
                return _from_cache(spec, z)
        raise FileNotFoundError(f"{tiles_dir} does not exist; run `gt-train download {task}` first")
    # scandir knows each entry's type without a stat call, unlike Path.is_file; this
    # listing runs on every call, cached or not.
    with os.scandir(tiles_dir) as entries:
        names = sorted(e.name for e in entries if e.is_file() and e.name.lower().endswith(".png"))
    paths = [tiles_dir / name for name in names]
    fingerprint = _fingerprint(paths)
    if cache.exists():
        with np.load(cache) as z:
            # A cache without coordinates predates them: read the PNGs again to add them.
            current = "fingerprint" in z.files and str(z["fingerprint"]) == fingerprint
            if current and "coordinates" in z.files:
                return _from_cache(spec, z)

    if not paths:
        raise FileNotFoundError(f"no tiles found in {tiles_dir}")

    size = spec.tile_size
    images = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    labels = np.empty(len(paths), dtype=np.uint8)
    coordinates = np.empty((len(paths), 2), dtype=np.float64)
    scene_ids = []
    for i, path in enumerate(paths):
        info = parse_tile_name(path.name)
        with Image.open(path) as img:
            if img.size != (size, size):
                raise ValueError(f"{path.name} is {img.size}, expected {size}x{size}")
            images[i] = np.asarray(img.convert("RGB"))
        labels[i] = info.label
        coordinates[i] = info.longitude, info.latitude
        scene_ids.append(info.scene_id)

    tiles = TileSet(spec, images, labels, np.array(scene_ids), coordinates)
    tmp_cache = cache.with_suffix(".part")
    try:
        with tmp_cache.open("wb") as fh:
            np.savez(
                fh,
                images=tiles.images,
                labels=tiles.labels,
                scene_ids=tiles.scene_ids,
                coordinates=tiles.coordinates,
                fingerprint=np.array(fingerprint),
            )
        tmp_cache.replace(cache)
    except Exception:
        tmp_cache.unlink(missing_ok=True)
        raise
    return tiles


def _fingerprint(paths: list[Path]) -> str:
    """Identify a set of files by name, size and modification time, without reading them."""
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()

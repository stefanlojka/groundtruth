"""A ship detector for Sentinel-1 radar scenes: finds each ship's center and length.

Like the plane detector (detector.py), it is CenterNet-style: every 2 pixels (20 m) it
predicts how likely a ship's center is there, where exactly, and how long the ship is, and
a ship is a local peak of that heatmap. Radar is not a photograph, so the network is small
and learns from scratch, on two channels: VV and VH backscatter in dB.

Its labels come from the ships' own position reports (AIS), not from people: see
scripts/sentinel1_detector.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .detector import focal_loss

STRIDE = 2  # scene pixels per heatmap cell
MULTIPLE = 8  # the network's input sides must be multiples of this
HEAT, OFFSET, LENGTH = slice(0, 1), slice(1, 3), slice(3, 4)
# Typical open-sea backscatter, and its spread, in dB: inputs are scaled around them.
CENTRE_DB = (-20.0, -27.0)  # VV, VH
SCALE_DB = 10.0
NO_DATA = -5.0  # scaled value of pixels without data: darker than any sea


def scale(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    """The network's input ``(2, H, W)`` float16 from VV and VH in dB."""
    out = np.empty((2, *vv_db.shape), np.float16)
    for k, (band, centre) in enumerate(zip((vv_db, vh_db), CENTRE_DB, strict=True)):
        scaled = (band - centre) / SCALE_DB
        out[k] = np.clip(np.nan_to_num(scaled, nan=NO_DATA), NO_DATA, 5.0)
    return out


def _block(c_in: int, c_out: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class RadarDetector(nn.Module):
    """Input ``(N, 2, H, W)`` from ``scale``, H and W multiples of 8; with ``bands``, as many
    channels of another sensor (scripts/sentinel2_detector.py). Output
    ``(N, 4, H/2, W/2)``: center logit, the center's offset within the cell (x, y, in
    cells), and the log of the ship's length in meters."""

    def __init__(self, width: int = 32, bands: int = 2):
        super().__init__()
        w = width
        self.enc1 = nn.Sequential(_block(bands, w), _block(w, w))  # 10 m
        self.enc2 = nn.Sequential(_block(w, 2 * w, 2), _block(2 * w, 2 * w))  # 20 m
        self.enc3 = nn.Sequential(_block(2 * w, 3 * w, 2), _block(3 * w, 3 * w))  # 40 m
        self.enc4 = nn.Sequential(  # 80 m, seeing some 2 km around
            _block(3 * w, 4 * w, 2),
            _block(4 * w, 4 * w, dilation=2),
            _block(4 * w, 4 * w, dilation=4),
        )
        self.lateral = nn.ModuleList(nn.Conv2d(c, 2 * w, 1) for c in (2 * w, 3 * w, 4 * w))
        self.down1 = nn.Conv2d(w, 2 * w, 2, stride=2)  # the finest features, onto the grid
        self.head = nn.Sequential(_block(2 * w, 2 * w), nn.Conv2d(2 * w, 4, 1))
        # Start by calling almost every cell empty, as almost every cell is (CenterNet).
        nn.init.constant_(self.head[-1].bias[HEAT], -math.log((1 - 0.01) / 0.01))
        nn.init.constant_(self.head[-1].bias[LENGTH], math.log(80.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        size = e2.shape[-2:]
        p = self.lateral[0](e2) + self.down1(e1)
        p = p + F.interpolate(self.lateral[1](e3), size=size, mode="nearest")
        p = p + F.interpolate(self.lateral[2](e4), size=size, mode="nearest")
        return self.head(p)


class ExportModel(nn.Module):
    """The network as the command-line tool runs it: from VV and VH in dB ``(N, 2, H, W)``,
    NaN where there is no data, to ``(N, 4, H/2, W/2)``: score, the center's offset within
    the cell (x, y, in cells) and the ship's length in meters. With ``scaled``, the input is
    what the network was trained on, as for Sentinel-2 images."""

    def __init__(self, detector: RadarDetector, scaled: bool = False):
        super().__init__()
        self.detector = detector
        self.scaled = scaled
        self.register_buffer("centre_db", torch.tensor(CENTRE_DB).view(1, 2, 1, 1))

    def forward(self, scene: torch.Tensor) -> torch.Tensor:
        if not self.scaled:
            scene = (scene - self.centre_db) / SCALE_DB
            scene = torch.where(torch.isnan(scene), NO_DATA, scene).clamp(NO_DATA, 5.0)
        out = self.detector(scene)
        return torch.cat([out[:, HEAT].sigmoid(), out[:, OFFSET], out[:, LENGTH].exp()], 1)


# --- targets ---------------------------------------------------------------------------


def targets(
    ships: np.ndarray,
    lengths: np.ndarray,
    ignore: np.ndarray,
    sea: np.ndarray,
    ignore_px: float = 10.0,
    doubt: np.ndarray | None = None,
    spread: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training targets for a crop whose open-sea mask is ``sea`` ``(H, W)``.

    ``ships`` ``(N, 2)`` and ``ignore`` ``(M, 2)`` are row, column in crop pixels; a ship's
    length is NaN where unknown. Returns the heatmap ``(h, w)``: 1 at each ship's center
    cell, falling off as a Gaussian one cell wide; the loss weight ``(h, w)``: 0 off the open
    sea and within ``ignore_px`` of a point to ignore, as such a point may or may not be a
    ship; a mask of the cells holding a center; and their regression target ``(3, h, w)``:
    offset x, y and log length, NaN where the length is unknown.

    ``doubt`` ``(M,)`` is the loss weight around each point to ignore, instead of 0. With
    ``spread``, a long ship's Gaussian is that share of its length wide, up to 4 cells, as
    its center is less certain.
    """
    height, width = sea.shape
    h, w = height // STRIDE, width // STRIDE
    heat = np.zeros((h, w), np.float32)
    # A cell counts only if all its pixels are open sea.
    weight = sea[: h * STRIDE, : w * STRIDE].reshape(h, STRIDE, w, STRIDE).all((1, 3))
    weight = weight.astype(np.float32)
    has_centre = np.zeros((h, w), bool)
    regression = np.zeros((3, h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for (row, col), most in zip(
        ignore, np.zeros(len(ignore)) if doubt is None else doubt, strict=True
    ):
        cy, cx = row / STRIDE, col / STRIDE
        around = (xs - cx) ** 2 + (ys - cy) ** 2 <= (ignore_px / STRIDE) ** 2
        weight[around] = np.minimum(weight[around], most)
    for (row, col), length in zip(ships, lengths, strict=True):
        cy, cx = row / STRIDE, col / STRIDE
        r, c = math.floor(cy), math.floor(cx)
        cells = length / (10.0 * STRIDE) if np.isfinite(length) else 0.0
        wide = min(max(spread * cells, 1.0), 4.0)
        bump = np.exp(-((xs - c) ** 2 + (ys - r) ** 2) / (2.0 * wide**2)).astype(np.float32)
        heat = np.maximum(heat, bump)
        if 0 <= c < w and 0 <= r < h:
            has_centre[r, c] = True
            weight[r, c] = 1  # a ship counts even on the coastal strip's edge
            log_length = math.log(length) if np.isfinite(length) and length > 0 else np.nan
            regression[:, r, c] = (cx - c, cy - r, log_length)
    return heat, weight, has_centre, regression


def loss(output, heat, weight, has_centre, regression) -> tuple[torch.Tensor, dict[str, float]]:
    heat_loss = focal_loss(output[:, 0], heat, weight)
    offset_mask = has_centre.unsqueeze(1).float()
    length_mask = (has_centre & regression[:, 2].isfinite()).unsqueeze(1).float()
    regression = regression.nan_to_num(0.0)
    offset = F.l1_loss(output[:, OFFSET], regression[:, :2], reduction="none") * offset_mask
    length = F.l1_loss(output[:, LENGTH], regression[:, 2:], reduction="none") * length_mask
    offset_loss = offset.sum() / offset_mask.sum().clamp(min=1.0)
    length_loss = length.sum() / length_mask.sum().clamp(min=1.0)
    total = heat_loss + offset_loss + length_loss
    return total, {
        "heat": heat_loss.item(),
        "offset": offset_loss.item(),
        "length": length_loss.item(),
    }


# --- inference -------------------------------------------------------------------------


def decode(output: torch.Tensor, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Peaks of one ``(4, h, w)`` output scoring at least ``floor``: centres ``(M, 2)`` row,
    column in scene pixels, lengths ``(M,)`` in meters and scores ``(M,)``, best first."""
    heat = torch.sigmoid(output[HEAT])
    peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= floor)
    _, rows, cols = torch.nonzero(peaks, as_tuple=True)
    scores = heat[0, rows, cols]
    order = torch.argsort(scores, descending=True)
    rows, cols, scores = rows[order], cols[order], scores[order]
    cy = (rows + output[2, rows, cols]) * STRIDE
    cx = (cols + output[1, rows, cols]) * STRIDE
    lengths = output[3, rows, cols].exp()
    centres = torch.stack([cy, cx], 1)
    return centres.cpu().numpy(), lengths.cpu().numpy(), scores.cpu().numpy()


@torch.no_grad()
def predict(
    model: RadarDetector,
    image: np.ndarray,
    device: torch.device,
    tile: int = 1024,
    margin: int = 64,
) -> torch.Tensor:
    """The network's output ``(4, H/2, W/2)`` for a whole scene ``(C, H, W)``, in tiles
    that overlap by ``margin`` pixels, so memory stays bounded and tile edges don't show."""
    model.eval()
    bands, height, width = image.shape
    out_h, out_w = height // STRIDE, width // STRIDE
    out = torch.zeros((4, out_h, out_w), device=device)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            y0, x0 = max(top - margin, 0), max(left - margin, 0)
            y1, x1 = min(top + tile + margin, height), min(left + tile + margin, width)
            crop = np.full((bands, _up(y1 - y0), _up(x1 - x0)), NO_DATA, np.float32)
            crop[:, : y1 - y0, : x1 - x0] = image[:, y0:y1, x0:x1]
            result = model(torch.from_numpy(crop)[None].to(device))[0]
            # Keep the tile's core; cells of the margin come from the neighboring tiles.
            cy0, cx0 = top // STRIDE, left // STRIDE
            cy1 = min(top + tile, height) // STRIDE
            cx1 = min(left + tile, width) // STRIDE
            oy, ox = (top - y0) // STRIDE, (left - x0) // STRIDE
            out[:, cy0:cy1, cx0:cx1] = result[:, oy : oy + cy1 - cy0, ox : ox + cx1 - cx0]
    return out


def _up(n: int) -> int:
    return -(-n // MULTIPLE) * MULTIPLE

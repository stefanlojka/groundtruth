// Window placement and detection merging for the web demo: a port of demo/scanner.py,
// which ports the Rust runtime (crates/groundtruth/src/scan.rs). So are the plane detector's
// tiles and the reading of its output (crates/groundtruth/src/network.rs).
// tests/test_demo_scanner.py checks that this file gives the same detections as the Python
// scanner.

/** Window start positions along one axis; the last window is flush with the edge. */
export function axisOrigins(length, size, stride) {
  if (!(size > 0 && stride > 0)) throw new Error("size and stride must be positive");
  if (length < size) return [];
  const last = length - size;
  const origins = [];
  for (let o = 0; o <= last; o += stride) origins.push(o);
  if (origins[origins.length - 1] !== last) origins.push(last);
  return origins;
}

export function iou(a, b) {
  const overlap = (a0, aLen, b0, bLen) =>
    Math.max(0, Math.min(a0 + aLen, b0 + bLen) - Math.max(a0, b0));
  const intersection = overlap(a.x, a.size, b.x, b.size) * overlap(a.y, a.size, b.y, b.size);
  const union = a.size ** 2 + b.size ** 2 - intersection;
  return union === 0 ? 0 : intersection / union;
}

/** Keep the best-scoring detection of each overlapping group, best first. */
export function nonMaxSuppression(detections, iouThreshold) {
  // Array.prototype.sort is stable, like Rust's sort_by: equal scores keep scan order.
  const ordered = [...detections].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const candidate of ordered) {
    if (kept.every((k) => iou(k, candidate) <= iouThreshold)) kept.push(candidate);
  }
  return kept;
}

/**
 * Detections from window scores: `scores` is a Float32Array in scan order (row by row over
 * `ys`, then `xs`). A window counts when its score reaches `threshold` rounded to float32,
 * the comparison the Rust runtime makes.
 */
export function detect(xs, ys, scores, size, label, threshold, iouThreshold = 0.2) {
  if (scores.length !== xs.length * ys.length) {
    throw new Error(`expected ${xs.length * ys.length} scores, got ${scores.length}`);
  }
  const limit = Math.fround(threshold);
  const candidates = [];
  for (let r = 0; r < ys.length; r++) {
    for (let c = 0; c < xs.length; c++) {
      const score = scores[r * xs.length + c];
      if (score >= limit) candidates.push({ label, x: xs[c], y: ys[r], size, score });
    }
  }
  return nonMaxSuppression(candidates, iouThreshold);
}

// --- The plane detector, which marks each plane of a whole scene ---------------------------

/** The page keeps the detector's peaks that score at least this much, for its threshold slider. */
export const PEAK_FLOOR = 0.05;
/** A peak is five numbers: its centre x and y, its box's width and height, and its score. */
export const PEAK_VALUES = 5;

/**
 * The tiles a detector sees a scene of `width` x `height` pixels in. Each is `tile_size` pixels
 * a side, at (left, top), or what the scene has of it; the network sees it with `margin` pixels
 * around it where the scene has them, from (x0, y0) to (x1, y1), filled up with black to
 * `columns` x `rows` pixels, multiples of `multiple`.
 */
export function tiles(width, height, { tile_size, margin, multiple }) {
  const fill = (length) => Math.ceil(length / multiple) * multiple;
  const found = [];
  for (let top = 0; top < height; top += tile_size) {
    for (let left = 0; left < width; left += tile_size) {
      const [x0, y0] = [Math.max(left - margin, 0), Math.max(top - margin, 0)];
      const x1 = Math.min(left + tile_size + margin, width);
      const y1 = Math.min(top + tile_size + margin, height);
      found.push({ left, top, x0, y0, x1, y1, columns: fill(x1 - x0), rows: fill(y1 - y0) });
    }
  }
  return found;
}

/**
 * The detector's output for a whole scene, put together from its tiles: a grid with a cell
 * for every `stride` pixels each way. Every cell's score is kept, and the rest of what the
 * network says of a cell only where it scores at least `floor`.
 */
export class PeakGrid {
  constructor(width, height, { tile_size, stride }, floor = PEAK_FLOOR) {
    Object.assign(this, { tileSize: tile_size, stride, floor: Math.fround(floor) });
    this.columns = Math.ceil(width / stride);
    this.rows = Math.ceil(height / stride);
    this.scores = new Float32Array(this.rows * this.columns);
    this.kept = []; // [cell, offset x, offset y, width, height]
  }

  /**
   * Take a tile's own cells from the network's output for it, `values`: five channels of
   * (tile.rows / stride) x (tile.columns / stride) cells. Those of its margin come from its
   * neighbors.
   */
  add(tile, values) {
    const { stride, columns } = this;
    const [outRows, outColumns] = [tile.rows / stride, tile.columns / stride];
    const plane = outRows * outColumns;
    if (values.length !== PEAK_VALUES * plane) {
      throw new Error(`the model gave ${values.length} values for ${PEAK_VALUES * plane}`);
    }
    const bottom = Math.min(Math.floor((tile.top + this.tileSize) / stride), this.rows);
    const right = Math.min(Math.floor((tile.left + this.tileSize) / stride), columns);
    const [row0, column0] = [Math.floor(tile.y0 / stride), Math.floor(tile.x0 / stride)];
    for (let row = Math.floor(tile.top / stride); row < bottom; row++) {
      for (let column = Math.floor(tile.left / stride); column < right; column++) {
        const at = (row - row0) * outColumns + column - column0;
        const cell = row * columns + column;
        this.scores[cell] = values[at];
        if (values[at] >= this.floor) {
          this.kept.push([cell, ...[1, 2, 3, 4].map((k) => values[k * plane + at])]);
        }
      }
    }
  }

  /**
   * The cells no neighbor outscores, best first, as a Float32Array of PEAK_VALUES numbers
   * each. A centre is its cell's corner plus the offset the network gives, in scene pixels.
   */
  peaks() {
    const { rows, columns, stride, scores } = this;
    const isPeak = (cell) => {
      const [row, column] = [Math.floor(cell / columns), cell % columns];
      for (let r = Math.max(row - 1, 0); r < Math.min(row + 2, rows); r++) {
        for (let c = Math.max(column - 1, 0); c < Math.min(column + 2, columns); c++) {
          if (scores[r * columns + c] > scores[cell]) return false;
        }
      }
      return true;
    };
    // Row by row, then best first: sort is stable, so equal scores keep that order, as in Rust.
    const found = this.kept.filter(([cell]) => isPeak(cell)).sort((a, b) => a[0] - b[0]);
    found.sort((a, b) => scores[b[0]] - scores[a[0]]);
    const peaks = new Float32Array(found.length * PEAK_VALUES);
    found.forEach(([cell, offsetX, offsetY, width, height], i) => {
      const [row, column] = [Math.floor(cell / columns), cell % columns];
      peaks.set([(column + offsetX) * stride, (row + offsetY) * stride, width, height, scores[cell]],
                i * PEAK_VALUES);
    });
    return peaks;
  }
}

/**
 * The planes among a scene's peaks (best first, as PeakGrid gives them): those scoring at
 * least `threshold` rounded to float32, the comparison the Rust runtime makes. x and y are a
 * plane's centre.
 */
export function planes(peaks, label, threshold) {
  if (peaks.length % PEAK_VALUES) throw new Error(`${peaks.length} numbers are no list of peaks`);
  const limit = Math.fround(threshold);
  const found = [];
  for (let i = 0; i < peaks.length && peaks[i + 4] >= limit; i += PEAK_VALUES) {
    const [x, y, width, height, score] = peaks.subarray(i, i + PEAK_VALUES);
    found.push({ label, x, y, width, height, score });
  }
  return found;
}

// Window placement and detection merging for the web demo: a port of demo/scanner.py,
// which ports the Rust runtime (crates/groundtruth/src/scan.rs). tests/test_demo_detect.py
// checks that this file gives the same detections as the Python scanner.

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

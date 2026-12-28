// Runs the plane detector's part of demo/detect.js on a case file for
// tests/test_demo_scanner.py. The case names a little-endian float32 file with the network's
// output for a whole scene, five channels of cells. Each tile is given what the network would
// say of it: the scene's cells where the tile is, and around it, in its margin and its fill, a
// score of 2, which no cell has and which would show if it were taken.
import { readFileSync } from "node:fs";
import { PeakGrid, planes, tiles } from "../../demo/detect.js";

const c = JSON.parse(readFileSync(process.argv[2], "utf8"));
const bytes = readFileSync(c.cells_path);
const cells = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const { stride, tile_size: size } = c.meta;
const [rows, columns] = [Math.ceil(c.height / stride), Math.ceil(c.width / stride)];
const grid = new PeakGrid(c.width, c.height, c.meta, c.floor);
const seen = tiles(c.width, c.height, c.meta);
for (const tile of seen) {
  const [outRows, outColumns] = [tile.rows / stride, tile.columns / stride];
  const values = new Float32Array(5 * outRows * outColumns).fill(2);
  for (let r = 0; r < outRows; r++) {
    for (let col = 0; col < outColumns; col++) {
      const [row, column] = [Math.floor(tile.y0 / stride) + r, Math.floor(tile.x0 / stride) + col];
      const own =
        row * stride >= tile.top && row < Math.min((tile.top + size) / stride, rows) &&
        column * stride >= tile.left && column < Math.min((tile.left + size) / stride, columns);
      if (!own) continue;
      for (let k = 0; k < 5; k++) {
        values[(k * outRows + r) * outColumns + col] = cells[(k * rows + row) * columns + column];
      }
    }
  }
  grid.add(tile, values);
}
const peaks = grid.peaks();
const found = c.thresholds.map((threshold) => planes(peaks, c.label, threshold));
process.stdout.write(JSON.stringify({ tiles: seen, peaks: Array.from(peaks), planes: found }));

// Runs demo/detect.js on a case file for tests/test_demo_scanner.py. The case JSON names a
// little-endian float32 scores file, read into a Float32Array as the web page does.
import { readFileSync } from "node:fs";
import { axisOrigins, detect } from "../../demo/detect.js";

const c = JSON.parse(readFileSync(process.argv[2], "utf8"));
const bytes = readFileSync(c.scores_path);
const scores = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const xs = axisOrigins(c.width, c.size, c.stride);
const ys = axisOrigins(c.height, c.size, c.stride);
const out = c.runs.map((run) => detect(xs, ys, scores, c.size, c.label, run.threshold, run.iou));
process.stdout.write(JSON.stringify({ xs, ys, detections: out }));

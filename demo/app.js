// The groundtruth web demo. Examples come with every window's score computed in advance
// (scripts/build_space.py), so they need no model; an uploaded image is scored in the browser
// by scan-worker.js with ONNX Runtime Web, on the GPU where the browser offers WebGPU. The
// runtime, like the model, is only downloaded for that. So is geotiff.js, for a GeoTIFF upload,
// whose detections then get longitude and latitude and can be saved as GeoJSON.

import { axisOrigins, detect } from "./detect.js";
import { georeference, pixelSizeM, toLonLat } from "./geo.js";

const GEOTIFF_JS = "https://cdn.jsdelivr.net/npm/geotiff@3.0.5/+esm";
// Both datasets are 3 m per pixel; pixels more than 1.5 times larger or smaller get a warning,
// as in the command-line tool.
const TRAINED_PIXEL_SIZE_M = 3;
const PIXEL_SIZE_TOLERANCE = 1.5;

const TASKS = ["planes", "ships"];
const COLORS = { planes: "rgb(255, 64, 64)", ships: "rgb(64, 224, 255)" }; // the CLI's palette
// The most windows a scan may have: on an Apple M1 Pro the GPU scored about 900 (ships) to 2,000
// (planes) windows a second, one CPU thread 45 to 80, so these take at most a few minutes.
const MAX_WINDOWS = { GPU: 100000, CPU: 20000 };

const $ = (id) => document.getElementById(id);
// `threshold` is kept apart from its slider, which would round the model's to 0.001.
// `device` is where scans are expected to run, "GPU" or "CPU"; the worker reports where they did.
// `scanning` is true while an upload is being scanned: the worker takes one scan at a time.
const state = {
  meta: {}, result: null, threshold: 0.5, device: "CPU", upload: null, worker: null, cancelScan: null,
  scanning: false,
};

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function defaultStride(task) {
  return Math.max(Math.floor(state.meta[task].tile_size / 4), 1);
}

// --- Showing a result --------------------------------------------------------------------

/** Show scored windows: `scores` is a Float32Array in scan order for the given grid. */
function showResult({ title, task, image, width, height, stride, scores, geo = null }) {
  const meta = state.meta[task];
  const xs = axisOrigins(width, meta.tile_size, stride);
  const ys = axisOrigins(height, meta.tile_size, stride);
  if (scores.length !== xs.length * ys.length) {
    throw new Error(`${title}: ${scores.length} scores for ${xs.length * ys.length} windows`);
  }
  state.result = { title, task, image, width, height, stride, xs, ys, scores, geo, found: [] };
  state.threshold = meta.threshold;
  $("threshold").value = meta.threshold;
  $("iou").value = 0.2;
  const m = meta.test_metrics;
  const split = meta.dataset.splits.test;
  $("model-card").textContent =
    `${task} model: ResNet-18 on ${meta.tile_size}x${meta.tile_size} px tiles. Held-out test ` +
    `set (${split.tiles.toLocaleString("en")} tiles): accuracy ${m.accuracy.toFixed(3)}, ` +
    `precision ${m.precision.toFixed(3)}, recall ${m.recall.toFixed(3)}.`;
  redraw();
}

function redraw() {
  const r = state.result;
  const threshold = state.threshold;
  const iou = Number($("iou").value);
  $("threshold-value").textContent = threshold.toFixed(3);
  $("iou-value").textContent = iou.toFixed(2);
  if (!r) return;
  const meta = state.meta[r.task];
  const found = detect(r.xs, r.ys, r.scores, meta.tile_size, meta.positive_label, threshold, iou);

  const canvas = $("canvas");
  canvas.width = r.width;
  canvas.height = r.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(r.image, 0, 0);
  // Keep frames about 2 screen pixels wide however far the image is scaled down.
  const scale = canvas.clientWidth ? r.width / canvas.clientWidth : 1;
  const line = Math.max(2, Math.round(2 * scale));
  ctx.lineWidth = line;
  ctx.strokeStyle = COLORS[r.task];
  for (const d of found) {
    ctx.strokeRect(d.x + line / 2, d.y + line / 2, d.size - line, d.size - line);
  }

  const noun = found.length === 1 ? meta.positive_label : r.task;
  const windows = r.scores.length.toLocaleString("en");
  $("summary").textContent =
    `${r.title}: ${found.length} ${noun} found among ${windows} windows ` +
    `(${r.width}x${r.height} px, stride ${r.stride})`;
  // Longitude and latitude of each detection's centre, for a GeoTIFF in a known projection.
  const located = r.geo?.epsg && toLonLat(r.geo, 0, 0) !== null;
  r.found = found;
  document.querySelectorAll(".geo").forEach((cell) => (cell.hidden = !located));
  $("geojson").hidden = !located || found.length === 0;
  const place = (d) => {
    if (!located) return "";
    const [lon, lat] = toLonLat(r.geo, d.x + d.size / 2, d.y + d.size / 2);
    return `<td>${lon.toFixed(6)}</td><td>${lat.toFixed(6)}</td>`;
  };
  const rows = found.slice(0, 200).map(
    (d) =>
      `<tr><td>${d.label}</td><td>${d.x}</td><td>${d.y}</td><td>${d.size}</td>` +
      `<td>${d.score.toFixed(3)}</td>${place(d)}</tr>`,
  );
  const columns = located ? 7 : 5;
  if (found.length > 200) {
    rows.push(`<tr><td colspan="${columns}">… ${found.length - 200} more</td></tr>`);
  }
  $("table").querySelector("tbody").innerHTML = rows.join("");
}

/** Save the shown detections as GeoJSON boxes, as the command-line tool's --geojson does. */
function saveGeoJson() {
  const r = state.result;
  const features = r.found.map((d) => {
    const [x0, y0, x1, y1] = [d.x, d.y, d.x + d.size, d.y + d.size];
    // Counter-clockwise on a north-up map, as RFC 7946 asks of an outer ring.
    const corners = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]];
    return {
      type: "Feature",
      geometry: { type: "Polygon", coordinates: [corners.map(([c, w]) => toLonLat(r.geo, c, w))] },
      properties: { label: d.label, score: d.score, x: d.x, y: d.y, size: d.size },
    };
  });
  const text = JSON.stringify({ type: "FeatureCollection", features }, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/geo+json" }));
  link.download = `${r.title.replace(/\.[^.]*$/, "")}.geojson`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 0);
}

// --- Examples ----------------------------------------------------------------------------

/** Scroll to the result if it is out of sight, as on a phone, where it sits below the controls. */
function revealResult() {
  const view = document.querySelector(".view");
  if (view.getBoundingClientRect().top > window.innerHeight - 120) {
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    view.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
  }
}

async function loadExample(example, button) {
  document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
  button.classList.add("active");
  setStatus(`Loading ${example.title}…`);
  const [image, bytes] = await Promise.all([
    new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`cannot load ${example.image}`));
      img.src = example.image;
    }),
    fetchOk(example.scores).then((r) => r.arrayBuffer()),
  ]);
  showResult({ ...example, image, scores: new Float32Array(bytes) });
  // The examples are plain images; scripts/build_space.py fits their georeference, if any.
  const geo = example.geo;
  setStatus(geo ? `Longitude and latitude are fitted to the ${geo.tiles} dataset tiles cut ` +
    `from this scene, which they place within ${geo.residual_px.toFixed(1)} px.` : "");
}

// --- Scanning an uploaded image -----------------------------------------------------------

/**
 * Score every window of an RGBA image in the scan worker, which keeps the model loaded between
 * scans. Resolves to { scores (Float32Array in scan order), device }, or null if cancelled.
 */
function scoreInWorker(task, pixels, width, xs, ys, onProgress) {
  state.worker ??= new Worker("scan-worker.js");
  const worker = state.worker;
  return new Promise((resolve, reject) => {
    state.cancelScan = () => {
      // The worker is busy inside the model and cannot read messages: stop it outright.
      worker.terminate();
      state.worker = null;
      resolve(null);
    };
    worker.onmessage = ({ data }) => {
      if (data.type === "status") setStatus(data.text);
      else if (data.type === "progress") onProgress(data.done, data.total, data.device);
      else if (data.type === "done") resolve({ scores: data.scores, device: data.device });
      else reject(new Error(data.message));
    };
    worker.onerror = (event) => {
      event.preventDefault();
      worker.terminate();
      state.worker = null;
      reject(new Error(event.message || "the scan worker failed to start"));
    };
    const { tile_size, input, output } = state.meta[task];
    const meta = { tile_size, input, output };
    const message = { task, modelUrl: `models/${task}.onnx`, meta, pixels, width, xs, ys };
    worker.postMessage(message, [pixels.buffer]);
  }).finally(() => (state.cancelScan = null));
}

function currentTask() {
  return document.querySelector('input[name="task"]:checked').value;
}

function updateEstimate() {
  const upload = state.upload;
  if (!upload) return;
  const size = state.meta[currentTask()].tile_size;
  const stride = Number($("stride").value);
  const count =
    axisOrigins(upload.width, size, stride).length * axisOrigins(upload.height, size, stride).length;
  let text = `${upload.width}x${upload.height} px: ${count.toLocaleString("en")} windows.`;
  if (count === 0) text += ` The ${currentTask()} model needs at least ${size}x${size} px.`;
  else if (count > MAX_WINDOWS[state.device]) text += ` At most ${MAX_WINDOWS[state.device].toLocaleString("en")} can be scanned here: crop the image or raise the stride.`;
  $("estimate").textContent = text;
  $("scan").disabled = state.scanning || count === 0 || count > MAX_WINDOWS[state.device];
}

async function isTiff(file) {
  const magic = new Uint8Array(await file.slice(0, 4).arrayBuffer());
  const [a, b, c, d] = magic;
  return (a === 0x49 && b === 0x49 && (c === 42 || c === 43) && d === 0) || // "II*\0", BigTIFF
    (a === 0x4d && b === 0x4d && c === 0 && (d === 42 || d === 43)); // "MM\0*"
}

/**
 * Decode a TIFF with geotiff.js, which browsers cannot show themselves. Returns its first three
 * bands as RGBA pixels (a single band as grey) and its georeference, or null for a plain TIFF.
 */
async function readTiff(file) {
  setStatus(`Reading ${file.name}…`);
  const { fromArrayBuffer } = await import(GEOTIFF_JS);
  const image = await (await fromArrayBuffer(await file.arrayBuffer())).getImage();
  const bits = image.getBitsPerSample();
  if (bits !== 8) {
    // Scaling, say, 12-bit values stored in 16 bits down to 8 bits gives a nearly black image.
    throw new Error(
      `${file.name} has ${bits} bits per channel; the models expect 8-bit color images, ` +
        "such as Planet's visual products.",
    );
  }
  const [width, height] = [image.getWidth(), image.getHeight()];
  const samples = image.getSamplesPerPixel() >= 3 ? [0, 1, 2] : [0, 0, 0];
  const rgb = await image.readRasters({ samples, interleave: true });
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    pixels.set(rgb.subarray(3 * i, 3 * i + 3), 4 * i);
    pixels[4 * i + 3] = 255;
  }
  const tags = { geoKeys: image.getGeoKeys() ?? {} };
  const names = { transformation: "ModelTransformation", tiepoint: "ModelTiepoint",
                  pixelScale: "ModelPixelScale" };
  for (const [key, tag] of Object.entries(names)) {
    if (image.fileDirectory.hasTag(tag)) {
      tags[key] = Array.from(await image.fileDirectory.loadValue(tag));
    }
  }
  return { width, height, pixels, geo: georeference(tags) };
}

/** What the page can say about a GeoTIFF's position, and a warning if its pixels are off size. */
function describeGeo(geo, width, height) {
  if (!geo) return { note: "", warn: false };
  const size = pixelSizeM(geo, width / 2, height / 2);
  if (size === null) {
    const where = geo.epsg ? `EPSG:${geo.epsg}` : "a projection without an EPSG code";
    return { note: ` It is in ${where}, so detections get pixel positions only.`, warn: false };
  }
  const ratio = size / TRAINED_PIXEL_SIZE_M;
  if (ratio < 1 / PIXEL_SIZE_TOLERANCE || ratio > PIXEL_SIZE_TOLERANCE) {
    return {
      note: ` Its pixels are ${size.toFixed(2)} m, but the models were trained on ` +
        `${TRAINED_PIXEL_SIZE_M} m pixels and may miss or invent objects; resample it to ` +
        `${TRAINED_PIXEL_SIZE_M} m first.`,
      warn: true,
    };
  }
  return { note: ` Its pixels are ${size.toFixed(2)} m on the ground.`, warn: false };
}

async function chooseFile(file) {
  if (!file) return;
  let upload;
  try {
    if (await isTiff(file)) {
      const { width, height, pixels, geo } = await readTiff(file);
      const bitmap = await createImageBitmap(new ImageData(pixels, width, height));
      upload = { name: file.name, bitmap, width, height, pixels, geo };
    } else {
      // Exact pixel values, as the Python and Rust runtimes read them: no color management.
      const bitmap = await createImageBitmap(file, {
        colorSpaceConversion: "none",
        premultiplyAlpha: "none",
      });
      upload = { name: file.name, bitmap, width: bitmap.width, height: bitmap.height, geo: null };
    }
  } catch (error) {
    const reason = error.message.includes("bits per channel") ? error.message : null;
    setStatus(reason ?? `${file.name} could not be read as an image: ${error.message}`, true);
    return;
  }
  state.upload = upload;
  $("upload").hidden = false;
  $("stride").value = defaultStride(currentTask());
  updateEstimate();
  const { note, warn } = describeGeo(upload.geo, upload.width, upload.height);
  setStatus(`${file.name} loaded.${note} Choose what to look for, then scan.`, warn);
}

async function scanUpload() {
  if (state.scanning) return;
  const upload = state.upload;
  const task = currentTask();
  const size = state.meta[task].tile_size;
  const stride = Number($("stride").value);
  const xs = axisOrigins(upload.width, size, stride);
  const ys = axisOrigins(upload.height, size, stride);
  state.scanning = true; // from here on, `finally` clears it whatever happens
  $("scan").disabled = true;
  $("cancel").hidden = false;
  try {
    let pixels;
    if (upload.pixels) {
      pixels = upload.pixels.slice(); // the worker takes the buffer; keep ours for the next scan
    } else {
      const canvas = new OffscreenCanvas(upload.width, upload.height);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(upload.bitmap, 0, 0);
      pixels = ctx.getImageData(0, 0, upload.width, upload.height).data;
    }
    const progress = $("progress");
    progress.value = 0;
    progress.hidden = false;
    setStatus(`Starting the ${task} model…`);
    let started;
    const scanned = await scoreInWorker(task, pixels, upload.width, xs, ys, (done, total, device) => {
      started ??= performance.now(); // the first report comes before the first window: time
      progress.value = done / total; // the scan, not the model download
      const counted = `${done.toLocaleString("en")} of ${total.toLocaleString("en")} windows`;
      if (done === 0) {
        setStatus(`Scanning on the ${device}: ${counted}`);
        return;
      }
      const rate = done / ((performance.now() - started) / 1000);
      const left = Math.round((total - done) / rate);
      setStatus(`Scanning on the ${device}: ${counted}, about ${left} s left`);
    });
    if (!scanned) {
      setStatus("Scan cancelled.");
      return;
    }
    const elapsed = (performance.now() - (started ?? performance.now())) / 1000;
    const seconds = elapsed.toFixed(elapsed < 1 ? 2 : 1);
    document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
    showResult({ title: upload.name, task, image: upload.bitmap, width: upload.width,
                 height: upload.height, stride, scores: scanned.scores, geo: upload.geo });
    setStatus(`Scanned on the ${scanned.device} in ${seconds} s.`);
    revealResult();
    state.device = scanned.device; // the size limit follows where scans really run
  } catch (error) {
    setStatus(`Scan failed: ${error.message}`, true);
  } finally {
    $("progress").hidden = true;
    $("cancel").hidden = true;
    state.scanning = false;
    updateEstimate();
  }
}

// --- Start-up ----------------------------------------------------------------------------

async function init() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  state.device = adapter ? "GPU" : "CPU";
  const metas = await Promise.all(TASKS.map((t) => fetchOk(`models/${t}.json`).then((r) => r.json())));
  TASKS.forEach((task, i) => (state.meta[task] = metas[i]));
  const examples = await fetchOk("examples/index.json").then((r) => r.json());

  for (const example of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = `<img src="${example.thumbnail}" alt="" /><span>${example.title}</span>` +
      `<small>${example.task}</small>`;
    button.addEventListener("click", () =>
      loadExample(example, button).then(revealResult).catch((e) => setStatus(e.message, true)),
    );
    $("examples").append(button);
  }

  $("threshold").addEventListener("input", (e) => {
    state.threshold = Number(e.target.value);
    redraw();
  });
  $("iou").addEventListener("input", redraw);
  $("actual-size").addEventListener("change", (e) => {
    $("frame").classList.toggle("actual", e.target.checked);
    redraw();
  });
  window.addEventListener("resize", redraw);
  $("file").addEventListener("change", (e) => chooseFile(e.target.files[0]));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    chooseFile(e.dataTransfer.files[0]);
  });
  document.querySelectorAll('input[name="task"]').forEach((radio) =>
    radio.addEventListener("change", () => {
      $("stride").value = defaultStride(currentTask());
      updateEstimate();
    }),
  );
  $("stride").addEventListener("input", updateEstimate);
  $("scan").addEventListener("click", scanUpload);
  $("geojson").addEventListener("click", saveGeoJson);
  $("cancel").addEventListener("click", () => state.cancelScan?.());

  const first = $("examples").querySelector("button");
  if (first) loadExample(examples[0], first).catch((e) => setStatus(e.message, true)); // no scroll
}

init().catch((error) => setStatus(`The demo failed to start: ${error.message}`, true));

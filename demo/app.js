// The groundtruth web demo. Examples come with every window's score computed in advance
// (scripts/build_space.py), so they need no model; an uploaded image is scored in the browser
// with ONNX Runtime Web, which, like the model, is only downloaded for that.

import { axisOrigins, detect } from "./detect.js";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js";
const TASKS = ["planes", "ships"];
const COLORS = { planes: "rgb(255, 64, 64)", ships: "rgb(64, 224, 255)" }; // the CLI's palette
const BATCH = 8; // windows per model call: a fraction of a second, so the page stays responsive
// Scoring runs on one CPU thread in the browser, roughly 20-100 windows a second.
const MAX_WINDOWS = 20000;

const $ = (id) => document.getElementById(id);
const state = { meta: {}, sessions: {}, result: null, upload: null, cancelled: false };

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
function showResult({ title, task, image, width, height, stride, scores }) {
  const meta = state.meta[task];
  const xs = axisOrigins(width, meta.tile_size, stride);
  const ys = axisOrigins(height, meta.tile_size, stride);
  if (scores.length !== xs.length * ys.length) {
    throw new Error(`${title}: ${scores.length} scores for ${xs.length * ys.length} windows`);
  }
  state.result = { title, task, image, width, height, stride, xs, ys, scores };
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
  const threshold = Number($("threshold").value);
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
  const rows = found.slice(0, 200).map(
    (d) =>
      `<tr><td>${d.label}</td><td>${d.x}</td><td>${d.y}</td><td>${d.size}</td>` +
      `<td>${d.score.toFixed(3)}</td></tr>`,
  );
  if (found.length > 200) rows.push(`<tr><td colspan="5">… ${found.length - 200} more</td></tr>`);
  $("table").querySelector("tbody").innerHTML = rows.join("");
}

// --- Examples ----------------------------------------------------------------------------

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
  setStatus("");
}

// --- Scanning an uploaded image -----------------------------------------------------------

function loadOrt() {
  if (window.ort) return Promise.resolve(window.ort);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = ORT_URL;
    script.onload = () => resolve(window.ort);
    script.onerror = () => reject(new Error("cannot load ONNX Runtime Web"));
    document.head.append(script);
  });
}

async function modelSession(task) {
  if (state.sessions[task]) return state.sessions[task];
  const ort = await loadOrt();
  const response = await fetchOk(`models/${task}.onnx`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const mb = (n) => (n / 1e6).toFixed(0);
    setStatus(`Downloading the ${task} model: ${mb(received)}${total ? ` of ${mb(total)}` : ""} MB`);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  setStatus(`Preparing the ${task} model…`);
  // The CPU (WebAssembly) backend computes in float32, like the Rust runtime's default.
  state.sessions[task] = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return state.sessions[task];
}

/** Score every window of the uploaded image; returns a Float32Array in scan order. */
async function scoreWindows(session, meta, pixels, width, xs, ys, onProgress) {
  const ort = window.ort;
  const size = meta.tile_size;
  const windows = ys.flatMap((y) => xs.map((x) => [x, y]));
  const scores = new Float32Array(windows.length);
  const plane = size * size;
  const unit = new Float32Array(256).map((_, v) => v / 255); // pixel / 255, as in Rust
  for (let start = 0; start < windows.length; start += BATCH) {
    if (state.cancelled) return null;
    const batch = windows.slice(start, start + BATCH);
    const data = new Float32Array(batch.length * 3 * plane);
    batch.forEach(([x, y], i) => {
      const base = i * 3 * plane;
      for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
          const p = ((y + row) * width + x + col) * 4; // RGBA
          const o = base + row * size + col;
          data[o] = unit[pixels[p]];
          data[o + plane] = unit[pixels[p + 1]];
          data[o + 2 * plane] = unit[pixels[p + 2]];
        }
      }
    });
    const input = new ort.Tensor("float32", data, [batch.length, 3, size, size]);
    const output = await session.run({ [meta.input.name]: input });
    scores.set(output[meta.output.name].data, start);
    onProgress(start + batch.length, windows.length);
  }
  return scores;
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
  else if (count > MAX_WINDOWS) text += ` At most ${MAX_WINDOWS.toLocaleString("en")} can be scanned here: crop the image or raise the stride.`;
  $("estimate").textContent = text;
  $("scan").disabled = count === 0 || count > MAX_WINDOWS;
}

async function chooseFile(file) {
  if (!file) return;
  try {
    // Exact pixel values, as the Python and Rust runtimes read them: no colour management.
    const bitmap = await createImageBitmap(file, {
      colorSpaceConversion: "none",
      premultiplyAlpha: "none",
    });
    state.upload = { name: file.name, bitmap, width: bitmap.width, height: bitmap.height };
    $("upload").hidden = false;
    $("stride").value = defaultStride(currentTask());
    updateEstimate();
    setStatus(`${file.name} loaded. Choose what to look for, then scan.`);
  } catch {
    setStatus(`${file.name} could not be read as an image.`, true);
  }
}

async function scanUpload() {
  const upload = state.upload;
  const task = currentTask();
  const size = state.meta[task].tile_size;
  const stride = Number($("stride").value);
  const xs = axisOrigins(upload.width, size, stride);
  const ys = axisOrigins(upload.height, size, stride);
  state.cancelled = false;
  $("scan").disabled = true;
  $("cancel").hidden = false;
  try {
    const session = await modelSession(task);
    const canvas = new OffscreenCanvas(upload.width, upload.height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(upload.bitmap, 0, 0);
    const pixels = ctx.getImageData(0, 0, upload.width, upload.height).data;
    const progress = $("progress");
    progress.hidden = false;
    const started = performance.now();
    const scores = await scoreWindows(session, state.meta[task], pixels, upload.width, xs, ys, (done, total) => {
      progress.value = done / total;
      const rate = done / ((performance.now() - started) / 1000);
      const left = Math.round((total - done) / rate);
      setStatus(`Scanning: ${done.toLocaleString("en")} of ${total.toLocaleString("en")} windows, about ${left} s left`);
    });
    if (!scores) {
      setStatus("Scan cancelled.");
      return;
    }
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
    showResult({ title: upload.name, task, image: upload.bitmap, width: upload.width,
                 height: upload.height, stride, scores });
    setStatus(`Scanned in ${seconds} s.`);
  } catch (error) {
    setStatus(`Scan failed: ${error.message}`, true);
  } finally {
    $("progress").hidden = true;
    $("cancel").hidden = true;
    updateEstimate();
  }
}

// --- Start-up ----------------------------------------------------------------------------

async function init() {
  const metas = await Promise.all(TASKS.map((t) => fetchOk(`models/${t}.json`).then((r) => r.json())));
  TASKS.forEach((task, i) => (state.meta[task] = metas[i]));
  const examples = await fetchOk("examples/index.json").then((r) => r.json());

  for (const example of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = `<img src="${example.thumbnail}" alt="" /><span>${example.title}</span>` +
      `<small>${example.task}</small>`;
    button.addEventListener("click", () =>
      loadExample(example, button).catch((e) => setStatus(e.message, true)),
    );
    $("examples").append(button);
  }

  $("threshold").addEventListener("input", redraw);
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
  $("cancel").addEventListener("click", () => (state.cancelled = true));

  $("examples").querySelector("button")?.click();
}

init().catch((error) => setStatus(`The demo failed to start: ${error.message}`, true));

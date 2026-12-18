// Scores the windows of an uploaded image off the page's main thread. ONNX Runtime Web runs
// each model call to completion without yielding, so on the main thread a scan would freeze
// the page until it finished. The page cancels a scan by terminating this worker.
//
// Messages in:  { task, modelUrl, meta, pixels (RGBA, transferred), width, xs, ys }
// Messages out: { type: "status", text } | { type: "progress", done, total }
//               { type: "done", scores (Float32Array in scan order) } | { type: "error", message }

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const BATCH = 8; // windows per model call: 8 to 64 run equally fast, and small calls give smooth progress

importScripts(`${ORT_DIST}ort.wasm.min.js`);
ort.env.wasm.wasmPaths = ORT_DIST; // the runtime's own files sit beside the script on the CDN
ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which the Space lacks

const sessions = {};

async function downloadModel(task, url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const bytes = new Uint8Array(total || 64e6);
  let received = 0;
  const mb = (n) => (n / 1e6).toFixed(0);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > bytes.length) throw new Error(`${url}: longer than announced`);
    bytes.set(value, received);
    received += value.length;
    const of = total ? ` of ${mb(total)}` : "";
    postMessage({ type: "status", text: `Downloading the ${task} model: ${mb(received)}${of} MB` });
  }
  return bytes.subarray(0, received);
}

async function modelSession(task, url) {
  if (!sessions[task]) {
    const bytes = await downloadModel(task, url);
    postMessage({ type: "status", text: `Preparing the ${task} model…` });
    // The CPU (WebAssembly) backend computes in float32, like the Rust runtime's default.
    sessions[task] = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  }
  return sessions[task];
}

async function scan({ task, modelUrl, meta, pixels, width, xs, ys }) {
  const session = await modelSession(task, modelUrl);
  const size = meta.tile_size;
  const plane = size * size;
  const total = xs.length * ys.length;
  const scores = new Float32Array(total);
  const unit = new Float32Array(256).map((_, v) => v / 255); // pixel / 255, as in Rust
  for (let start = 0; start < total; start += BATCH) {
    const count = Math.min(BATCH, total - start);
    const data = new Float32Array(count * 3 * plane);
    for (let i = 0; i < count; i++) {
      const x = xs[(start + i) % xs.length]; // windows go row by row, as in Rust
      const y = ys[Math.floor((start + i) / xs.length)];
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
    }
    const input = new ort.Tensor("float32", data, [count, 3, size, size]);
    const output = await session.run({ [meta.input.name]: input });
    scores.set(output[meta.output.name].data, start);
    postMessage({ type: "progress", done: start + count, total });
  }
  return scores;
}

onmessage = async ({ data }) => {
  try {
    const scores = await scan(data);
    postMessage({ type: "done", scores }, [scores.buffer]);
  } catch (error) {
    postMessage({ type: "error", message: error.message });
  }
};

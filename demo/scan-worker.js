// Scores the windows of an uploaded image off the page's main thread. ONNX Runtime Web runs
// each model call to completion without yielding, so on the main thread a scan would freeze
// the page until it finished. The page cancels a scan by terminating this worker.
//
// Runs the model on the GPU through WebGPU where the browser offers it, else on the CPU. On an
// Apple M1 Pro the GPU scored 20-25 times as many windows a second, and across the example scenes
// its scores stayed within 1e-5 of the CPU's, with the same detections.
//
// Messages in:  { task, modelUrl, meta, pixels (RGBA, transferred), width, xs, ys }
// Messages out: { type: "status", text } | { type: "progress", done, total, device }
//               { type: "done", scores (Float32Array in scan order), device } | { type: "error", message }
// where device is "GPU" or "CPU".

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// Windows per model call. The CPU ran 8 to 64 equally fast, so small calls give smooth progress;
// the GPU ran about 1.5 times faster with 32 than with 8.
const BATCH = { GPU: 32, CPU: 8 };

importScripts(`${ORT_DIST}ort.webgpu.min.js`); // WebGPU, with the WebAssembly (CPU) backend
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

async function createSession(bytes) {
  const adapter = await self.navigator.gpu?.requestAdapter().catch(() => null);
  if (adapter) {
    try {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
      return { session, device: "GPU" };
    } catch (error) {
      console.warn("WebGPU is unavailable, scanning on the CPU:", error);
    }
  }
  // The CPU (WebAssembly) backend computes in float32, like the Rust runtime's default.
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return { session, device: "CPU" };
}

async function modelSession(task, url) {
  if (!sessions[task]) {
    const bytes = await downloadModel(task, url);
    postMessage({ type: "status", text: `Preparing the ${task} model…` });
    sessions[task] = await createSession(bytes);
  }
  return sessions[task];
}

async function scan({ task, modelUrl, meta, pixels, width, xs, ys }) {
  const { session, device } = await modelSession(task, modelUrl);
  const size = meta.tile_size;
  const plane = size * size;
  const total = xs.length * ys.length;
  const scores = new Float32Array(total);
  const unit = new Float32Array(256).map((_, v) => v / 255); // pixel / 255, as in Rust
  postMessage({ type: "progress", done: 0, total, device }); // the scan starts now
  for (let start = 0; start < total; start += BATCH[device]) {
    const count = Math.min(BATCH[device], total - start);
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
    scores.set(await output[meta.output.name].getData(), start);
    postMessage({ type: "progress", done: start + count, total, device });
  }
  return { scores, device };
}

onmessage = async ({ data }) => {
  try {
    const { scores, device } = await scan(data);
    postMessage({ type: "done", scores, device }, [scores.buffer]);
  } catch (error) {
    postMessage({ type: "error", message: error.message });
  }
};

import * as ort from "onnxruntime-web/wasm";
import { cacheName, modelUrl } from "../cache";
import { ACTION_TOTAL } from "../game/actions";

let session: ort.InferenceSession | null = null;

export function isModelReady(): boolean {
  return session !== null;
}

export function getModelReadyStatus(): { ready: boolean; reason: string } {
  if (session) {
    return { ready: true, reason: "Model ready" };
  }
  return { ready: false, reason: "Baseline MCTS (uniform policy)" };
}

export async function loadModel(): Promise<void> {
  if (session) {
    return;
  }

  // Use the installed WASM backend in both Vite and the production worker.
  ort.env.logLevel = "error";
  ort.env.wasm.numThreads = 1;

  // On the first visit the search worker can start before the service
  // worker takes control. Use their shared cache directly, including offline.
  const cache = import.meta.env.PROD && "caches" in self
    ? await caches.open(cacheName).catch(() => undefined) : undefined;
  const saved = await cache?.match(modelUrl).catch(() => undefined);
  if (!saved && !navigator.onLine) return;
  const response = saved ?? await fetch(modelUrl);
  if (response.status !== 200 || response.headers.get("content-type")?.includes("text/html")) return;
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.byteLength < 256) {
    // A Git LFS pointer is served as a successful response on fresh clones.
    console.warn("ONNX model unavailable. Check Git LFS.");
    return;
  }
  console.log("[ONNX] Creating inference session...");
  session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  console.log("[ONNX] Session created successfully. Input names:", session.inputNames, "Output names:", session.outputNames);
  if (cache && !saved) {
    // Never persist a partial download, an HTML fallback, or a corrupt model.
    // Storage limits must not disable a session that already works in memory.
    await cache.put(modelUrl, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }))
      .catch(error => console.warn("Model available for this session only.", error));
  }
}

let evalCount = 0;

export async function evaluate(encoded: Float32Array): Promise<{ policy: Float32Array; value: number }> {
  if (!session) {
    if (evalCount === 0) {
      console.warn("[ONNX] evaluate called but session is NULL — using uniform fallback");
    }
    evalCount++;
    return { policy: new Float32Array(ACTION_TOTAL), value: 0 };
  }
  const inputTensor = new ort.Tensor("float32", encoded, [1, 5, 5, 9]);
  const output = await session.run({ input: inputTensor });
  const policy = output.policy.data as Float32Array;
  const valueArray = output.value.data as Float32Array;
  if (evalCount < 3) {
    const topIdx = Array.from(policy).reduce((best, v, i, arr) => v > arr[best] ? i : best, 0);
    console.log(`[ONNX] eval #${evalCount}: value=${valueArray[0]?.toFixed(4)}, topAction=${topIdx} (${policy[topIdx]?.toFixed(4)}), policyMax=${Math.max(...policy).toFixed(4)}`);
  }
  evalCount++;
  return { policy, value: valueArray[0] ?? 0 };
}

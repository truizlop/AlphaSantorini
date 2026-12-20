import { readdirSync } from "node:fs";
import { defineConfig, normalizePath, type Plugin } from "vite";

const buildId = process.env.GITHUB_SHA ?? String(Date.now());

// ORT 1.23.2's bundled Emscripten loader requests a 4 GiB shared memory
// reservation even with one thread. Safari on iPhone can reject this on
// subsequent launches. ORT exposes no setting for this maximum. Limit only
// its heap to 8192 × 64 KiB (512 MiB) and leave the Swift engine untouched.
function limitOnnxMemory(): Plugin {
  return {
    name: "santorini-onnx-memory",
    enforce: "pre",
    transform(source, id) {
      if (!normalizePath(id).split("?")[0].endsWith("/onnxruntime-web/dist/ort.wasm.bundle.min.mjs")) return;
      const allocation = "new WebAssembly.Memory({initial:256,maximum:65536,shared:!0})";
      if (!source.includes(allocation)) this.error("Review the WebAssembly memory limit for this ONNX Runtime version.");
      return source.replace(allocation, allocation.replace("65536", "8192"));
    },
  };
}

export default defineConfig({
  base: "./",
  // Preserve the module-relative URL of the WASM binary in development.
  optimizeDeps: { include: ["santoriniwasm"], exclude: ["onnxruntime-web/wasm"] },
  define: {
    __BUILD_ID__: JSON.stringify(buildId),
  },
  build: {
    rollupOptions: {
      input: ["index.html", "src/sw.ts"],
      output: {
        entryFileNames: entry => entry.name === "sw" ? "sw.js" : "assets/[name]-[hash].js",
      },
    },
  },
  plugins: [limitOnnxMemory(), {
    name: "santorini-offline",
    apply: "build",
    generateBundle: {
      order: "post",
      handler(_, bundle) {
        // Include Vite's hashed output (worker chunks and ONNX Runtime WASM
        // included) plus static artwork and the Swift engine. The model is
        // only cached after the AI has successfully loaded it.
        const worker = bundle["sw.js"];
        if (worker?.type !== "chunk") this.error("Missing service worker entry");
        const files = Object.keys(bundle).filter(file => file !== "sw.js" && !file.endsWith(".map"));
        const assets = readdirSync("public", { recursive: true })
          .filter(file => /\.(webmanifest|wasm|glb|png|webp|svg)$/.test(file)).map(normalizePath);
        worker.code = `const PRECACHE = ${JSON.stringify([...files, ...assets].sort())};\n${worker.code}`;
      },
    },
  }],
  worker: {
    format: "es",
    plugins: () => [limitOnnxMemory()],
    // Keep the search worker beside index.html so the existing relative
    // model URL resolves under the same base path on GitHub Pages.
    rollupOptions: { output: { entryFileNames: "[name]-[hash].js" } },
  },
  server: { headers: isolationHeaders() },
  preview: { headers: isolationHeaders() },
});

function isolationHeaders() {
  return {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
  };
}

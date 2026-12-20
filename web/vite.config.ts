import { readdirSync } from "node:fs";
import { defineConfig, normalizePath } from "vite";

const buildId = process.env.GITHUB_SHA ?? String(Date.now());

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
  plugins: [{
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
          .filter(file => /\.(webmanifest|wasm|glb|png|svg)$/.test(file)).map(normalizePath);
        worker.code = `const PRECACHE = ${JSON.stringify([...files, ...assets].sort())};\n${worker.code}`;
      },
    },
  }],
  worker: {
    format: "es",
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

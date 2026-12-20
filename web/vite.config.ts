import { defineConfig } from "vite";

const buildId = process.env.GITHUB_SHA ?? String(Date.now());

export default defineConfig({
  base: "./",
  // Preserve the module-relative URL of the WASM binary in development.
  optimizeDeps: { include: ["santoriniwasm"], exclude: ["onnxruntime-web/wasm"] },
  define: {
    __BUILD_ID__: JSON.stringify(buildId),
  },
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

// Both workers are emitted beside index.html. Separate caches per deployment
// directory so two games served under the same origin cannot evict each other.
const root = new URL(import.meta.env.BASE_URL, self.location.href);
export const cachePrefix = `alpha-santorini:${root.pathname}:`;
export const cacheName = cachePrefix + __BUILD_ID__;
export const modelUrl = new URL(`models/santorini.onnx?v=${encodeURIComponent(__BUILD_ID__)}`, root).href;

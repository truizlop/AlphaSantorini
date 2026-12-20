/// <reference lib="webworker" />
import { cacheName, cachePrefix, modelUrl } from "./cache";

declare const self: ServiceWorkerGlobalScope;
declare const PRECACHE: string[];

const scope = self.registration.scope;
const index = new URL("index.html", scope).href;
const shell = new Set(PRECACHE.map(file => new URL(file, scope).href));

self.addEventListener("install", event => {
  // Revalidate unversioned assets and only activate a complete shell. Let
  // open games finish on their original version before replacing its cache.
  event.waitUntil(caches.open(cacheName).then(cache =>
    cache.addAll([...shell].map(url => new Request(url, { cache: "no-cache" })))));
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(key => key.startsWith(cachePrefix) && key !== cacheName)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  let key = request.url;
  if (request.mode === "navigate") {
    const page = key.split("?")[0];
    if (page === scope || page === index) key = index;
  }
  if (!shell.has(key) && key !== modelUrl) return;

  // Return the original response, including COOP/COEP and the WASM MIME type.
  event.respondWith(caches.match(key, { cacheName }).then(response => {
    if (response) return response;
    // A disconnected device can still report navigator.onLine. An absent
    // optional model is a normal baseline game, even on the first offline run.
    if (key === modelUrl) return fetch(request).catch(() => new Response(null, { status: 204 }));
    return fetch(request);
  }));
});

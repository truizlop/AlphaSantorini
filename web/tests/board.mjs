import assert from "node:assert/strict";
import { test } from "node:test";
import { webkit } from "playwright";
import { preview } from "vite";

const folded = { width: 390, height: 844 };
const square = { width: 820, height: 820 };
const portrait = { width: 768, height: 1024 };
const landscape = { width: 1024, height: 768 };

async function resize(page, viewport, insets = {}) {
  // WebKit's desktop test shell has no display cutout or home indicator.
  await page.evaluate(values => {
    for (const edge of ["left", "right", "top", "bottom"]) {
      document.documentElement.style.setProperty("--" + edge, (values[edge] ?? 0) + "px");
    }
  }, insets);
  await page.setViewportSize(viewport);
  await page.waitForFunction(() => {
    const canvas = document.querySelector("#scene canvas");
    const box = canvas.getBoundingClientRect();
    return box.width && box.height && Math.abs(box.width / box.height - canvas.width / canvas.height) < 0.005;
  });
  const issues = await page.evaluate(({ left = 0, right = 0, top = 0, bottom = 0 }) => {
    const bad = [];
    for (const control of document.querySelectorAll("main button, main select")) {
      const r = control.getBoundingClientRect();
      if (!r.width || !r.height) continue;
      const center = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
      if (r.width < 44 || r.height < 44 || r.top < top - 1 || r.left < left - 1 ||
        r.bottom > innerHeight - bottom + 1 || r.right > innerWidth - right + 1 ||
        !control.contains(center)) bad.push(control.id);
    }
    if (document.body.scrollWidth > innerWidth || document.body.scrollHeight > innerHeight) bad.push("overflow");
    if (document.querySelector("#scene canvas").getContext("webgl2").isContextLost()) bad.push("WebGL");
    return bad;
  }, insets);
  assert.deepEqual(issues, [], `Viewport ${viewport.width} × ${viewport.height}`);
}

async function openGame(t, base = "/") {
  const server = await preview({ base, preview: { host: "127.0.0.1", port: 0 } });
  const disconnect = async () => {
    if (server.httpServer.listening) await new Promise(resolve => server.httpServer.close(resolve));
  };
  t.after(disconnect);
  const browser = await webkit.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: folded, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", event => { if (event.type() === "error") errors.push(event.text()); });
  const url = `http://127.0.0.1:${server.httpServer.address().port}${base}`;
  await page.goto(url);
  await page.locator("#loading-overlay").waitFor({ state: "detached" });
  const board = page.locator("#scene canvas");
  const history = page.locator("#history .move");
  const occupied = async () => (await history.allTextContents()).map(move => move.slice(-2));
  const choose = async square => {
    await board.focus();
    await page.keyboard.press(square[0].toLowerCase());
    await page.keyboard.press(square[1]);
    await page.keyboard.press("Enter");
  };
  const waitForReply = count => page.waitForFunction(expected =>
    document.querySelectorAll("#history li").length === expected, count);
  return { page, errors, url, disconnect, board, history, occupied, choose, waitForReply };
}

// Before the first build every empty neighbor is reachable. The vacated
// square is then always a legal place to build.
function emptyNeighbor(first, pieces) {
  const squares = [..."ABCDE"].flatMap(file => [..."12345"].map(rank => file + rank));
  return squares.find(square => !pieces.includes(square) &&
    Math.abs(square.charCodeAt(0) - first.charCodeAt(0)) <= 1 && Math.abs(square[1] - first[1]) <= 1);
}

test("a touch preview, move and AI reply survive folding in WebKit", { timeout: 120000 }, async t => {
  const { page, errors, board, history, occupied, choose, waitForReply } = await openGame(t);
  await page.selectOption("#difficulty", "easy");
  const phase = page.locator("#phase");
  const status = page.locator("#status");

  await resize(page, folded, { top: 59, bottom: 34 });
  const box = await board.boundingBox();
  await board.tap({ position: { x: box.width / 2, y: box.height * 0.42 } });
  const previewText = await status.innerText();
  assert.match(previewText, /^[A-E][1-5] · Place a worker/);
  const first = previewText.slice(0, 2);
  await resize(page, portrait);
  assert.equal(await status.innerText(), previewText);
  await page.locator("#confirm-move").tap();
  await resize(page, { width: 844, height: 390 }, { left: 59, right: 59, bottom: 21 });
  await waitForReply(2);
  assert.equal(await history.last().textContent(), `Place ${first}`);

  const placed = await occupied();
  await choose(first);
  assert.match(await status.innerText(), /occupied/);
  assert.equal(await history.count(), 2);
  await choose(["D4", "B2", "C4"].find(square => !placed.includes(square)));
  await waitForReply(4);
  await resize(page, square);
  await choose(first);
  assert.equal(await phase.innerText(), "Move a worker");

  const move = emptyNeighbor(first, await occupied());
  await choose(move);
  await resize(page, landscape);
  assert.equal(await phase.innerText(), "Build a level");
  assert.equal(await history.count(), 4);
  await resize(page, { width: 812, height: 375 }, { left: 44, right: 44, bottom: 21 });
  await choose(move);
  assert.match(await status.innerText(), /empty tile/);
  assert.equal(await history.count(), 4);
  await page.locator("#cancel-move").tap();
  assert.equal(await phase.innerText(), "Move a worker");
  await choose(move);
  await choose(first);
  await resize(page, folded);
  await waitForReply(6);
  assert.equal(await history.nth(1).textContent(), `${first} → ${move}`);
  assert.equal(await page.locator("#history .build").nth(1).textContent(), `${first} · Level 1`);
  await page.locator("#open-history").tap();
  assert.equal(await page.locator("#history-dialog li").count(), 6);
  await page.locator("#history-dialog button").tap();
  assert.deepEqual(errors, []);
});

test("the installed subpath plays with the preview server stopped", { timeout: 120000 }, async t => {
  const { page, errors, url, disconnect, history, occupied, choose, waitForReply } =
    await openGame(t, "/AlphaSantorini/");
  const manifestUrl = await page.locator('link[rel="manifest"]').evaluate(link => link.href);
  assert.equal(manifestUrl, url + "manifest.webmanifest");
  const response = await page.request.get(manifestUrl);
  assert.equal(response.status(), 200);
  const manifest = await response.json();
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.orientation, "any");
  assert.equal(new URL(manifest.start_url, manifestUrl).href, url);
  assert.equal(new URL(manifest.scope, manifestUrl).href, url);
  assert.ok(manifest.icons.some(icon => icon.sizes === "512x512" && icon.purpose === "maskable"));
  const apple = await page.locator('link[rel="apple-touch-icon"]').evaluate(link => link.href);
  const icons = [apple, ...manifest.icons.map(icon => new URL(icon.src, manifestUrl).href)];
  assert.ok(icons.every(icon => icon.startsWith(url)));
  const artwork = await page.evaluate(urls => Promise.all(urls.map(async src => {
    const image = new Image();
    image.src = src;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 32;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0, 32, 32);
    return { size: [image.naturalWidth, image.naturalHeight], rgba: [...ctx.getImageData(0, 0, 32, 32).data] };
  })), icons);
  assert.deepEqual(artwork.map(icon => icon.size), [[180, 180], [192, 192], [512, 512], [512, 512]]);
  assert.ok(artwork[0].rgba.every((channel, i) => i % 4 !== 3 || channel === 255));
  // Catch clipped or tiled artwork in the two smaller rasterizations.
  for (const { rgba } of artwork.slice(0, 2)) {
    const difference = rgba.reduce((sum, channel, i) => sum + Math.abs(channel - artwork[2].rgba[i]), 0);
    assert.ok(difference / rgba.length < 8);
  }
  await page.waitForFunction(() => navigator.serviceWorker.controller?.state === "activated");
  assert.equal(await page.evaluate(async () => (await navigator.serviceWorker.ready).scope), url);

  const place = async () => {
    await page.selectOption("#difficulty", "easy");
    await choose("C3");
    await waitForReply(2);
    assert.equal(await history.last().innerText(), "Place C3");
    return page.locator("#ai-status").textContent();
  };
  const opponent = await place();
  assert.doesNotMatch(opponent, /random/i);
  // The checked-in LFS pointer and a full model are both valid test setups.
  const cachedModels = await page.evaluate(async () => {
    const requests = await Promise.all((await caches.keys()).map(async key => (await caches.open(key)).keys()));
    return requests.flat().filter(request => new URL(request.url).pathname.endsWith(".onnx")).length;
  });
  assert.equal(cachedModels, opponent.includes("Baseline") ? 0 : 1);
  // Stopping the actual origin keeps the WebKit service worker running
  // and also disconnects requests made by the dedicated search worker.
  await disconnect();
  await assert.rejects(() => fetch(url));
  const reload = await page.reload({ waitUntil: "domcontentloaded" });
  assert.equal(reload.fromServiceWorker(), true);
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  await page.locator("#loading-overlay").waitFor({ state: "detached" });
  await resize(page, folded, { top: 59, bottom: 34 });
  assert.equal(await place(), opponent);
  await resize(page, { width: 382, height: 678 }, { bottom: 31 });
  await choose(emptyNeighbor("C3", await occupied()));
  await waitForReply(4);
  const move = emptyNeighbor("C3", await occupied());
  await choose("C3");
  await choose(move);
  await choose("C3");
  await waitForReply(6);
  assert.equal(await history.nth(1).textContent(), `C3 → ${move}`);
  assert.equal(await page.locator("#history .build").nth(1).textContent(), "C3 · Level 1");
  assert.deepEqual(errors, []);
});

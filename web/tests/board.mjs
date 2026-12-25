import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { test } from "node:test";
import { webkit } from "playwright";
import { preview } from "vite";

const folded = { width: 390, height: 844 };
const safari = { width: 382, height: 580 };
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
    // The old canvas can still have the correct aspect until WebKit sends
    // resize. In the compact layout the surface must fit the new window.
    if (document.querySelector("#open-menu").offsetWidth &&
        (box.width !== outerWidth || box.height !== outerHeight)) return false;
    return box.width && box.height && Math.abs(box.width / box.height - canvas.width / canvas.height) < 0.005;
  });
  const issues = await page.evaluate(({ left = 0, right = 0, top = 0, bottom = 0 }) => {
    const bad = [];
    const controls = document.querySelector("dialog[open]:not(#game-menu)") ??
      document.querySelector("#game-menu[open]") ?? document.querySelector("main");
    for (const control of controls.querySelectorAll("button, select")) {
      const r = control.getBoundingClientRect();
      if (!r.width || !r.height || getComputedStyle(control).visibility === "hidden") continue;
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

async function openGame(t, base = "/", { locale = "en-US", ...config } = {}) {
  // GitHub Pages serves the same static build without Vite's COOP/COEP headers.
  const server = await preview({ base, ...config, preview: { host: "127.0.0.1", port: 0 } });
  const disconnect = async () => {
    if (server.httpServer.listening) await new Promise(resolve => server.httpServer.close(resolve));
  };
  t.after(disconnect);
  const browser = await webkit.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ locale, viewport: folded, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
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
  const setEasy = async () => {
    await page.locator("#open-menu").tap();
    await page.selectOption("#difficulty", "easy");
    await page.locator("#close-menu").tap();
  };
  return { page, errors, url, disconnect, board, history, occupied, choose, waitForReply, setEasy };
}

// Before the first build every empty neighbor is reachable. The vacated
// square is then always a legal place to build.
function emptyNeighbor(first, pieces) {
  const squares = [..."ABCDE"].flatMap(file => [..."12345"].map(rank => file + rank));
  return squares.find(square => !pieces.includes(square) &&
    Math.abs(square.charCodeAt(0) - first.charCodeAt(0)) <= 1 && Math.abs(square[1] - first[1]) <= 1);
}

test("Safari chrome expands the sea without moving playable tiles or the guide", { timeout: 90000 }, async t => {
  const { page, board, errors } = await openGame(t);
  await resize(page, safari);
  const strip = page.locator("#current");
  const compact = page.locator("#compact-turn");
  const original = await strip.boundingBox();
  // The actual folded simulator reports a 382 × 580 viewport inside a
  // 466 × 678 window. Desktop WebKit doesn't have floating browser chrome.
  const restoreWindow = await page.evaluateHandle(() => {
    const outerWidth = Object.getOwnPropertyDescriptor(window, "outerWidth");
    const outerHeight = Object.getOwnPropertyDescriptor(window, "outerHeight");
    Object.defineProperties(window, {
      outerWidth: { configurable: true, get: () => innerWidth + 84 },
      outerHeight: { configurable: true, get: () => innerHeight + (innerWidth === 382 ? 98 : 0) },
    });
    window.dispatchEvent(new Event("resize"));
    return () => { Object.defineProperties(window, { outerWidth, outerHeight }); };
  });
  assert.deepEqual(await board.boundingBox(), { x: 0, y: 0, width: 466, height: 678 });
  assert.deepEqual(await strip.boundingBox(), original);
  for (const [file, x] of [["A", 56], ["E", 326], ["C", 191]]) {
    await page.touchscreen.tap(x, 211);
    assert.match(await compact.innerText(), new RegExp("^" + file + "3 · Place"));
  }
  await page.locator("#open-menu").tap();
  await page.locator("#open-rules").tap();
  const guide = page.locator("#rules-dialog");
  const step = guide.locator("figure:visible");
  const next = page.locator("#next-rule");
  const sheet = await guide.boundingBox();
  assert.ok(sheet.x >= 0 && sheet.x + sheet.width <= safari.width);
  assert.ok(sheet.y >= 0 && sheet.y + sheet.height <= safari.height);
  assert.equal(await step.locator("h3").innerText(), "Place two workers");
  assert.equal(await page.locator("#previous-rule").isDisabled(), true);
  await page.mouse.move(295, 308);
  await page.mouse.down();
  await page.mouse.move(72, 300, { steps: 5 });
  await page.mouse.up();
  assert.equal(await step.locator("h3").innerText(), "Move one space");
  await next.tap();
  assert.equal(await page.locator("#rule-count").innerText(), "3 of 5");
  await page.locator("#previous-rule").tap();
  await page.keyboard.press("ArrowRight");
  assert.match(await step.locator("h3").innerText(), /Build/);
  // The installed app keeps the side column even when unfolded.
  await page.setViewportSize({ width: 867, height: 669 });
  await page.waitForFunction(() => document.querySelector("#scene canvas").offsetWidth === 951);
  const rail = await page.locator("#hud").boundingBox();
  assert.equal(rail.x + rail.width, 867);
  // The canvas runs behind the rail, so the rail must stack above it.
  assert.deepEqual(await page.evaluate(() => ["masthead", "phase", "new-game"].filter(id => {
    const r = document.getElementById(id).getBoundingClientRect();
    const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
    return !document.getElementById(id).contains(hit) && !hit.closest("dialog[open]");
  })), []);
  assert.equal(await page.locator("#hud").evaluate(hud => getComputedStyle(hud).zIndex), "1");
  assert.deepEqual(await board.boundingBox(), { x: 0, y: 0, width: 951, height: 669 });
  // The same guide must also fit when Safari shows the tab bar.
  await restoreWindow.evaluate(restore => restore());
  await resize(page, { width: 951, height: 537 }, { bottom: 34 });
  await page.keyboard.press("End");
  assert.equal(await next.innerText(), "Done");
  await page.keyboard.press("ArrowLeft");
  assert.match(await step.locator("h3").innerText(), /dome/);
  await resize(page, { width: 568, height: 272 }, { bottom: 21 });
  await resize(page, { width: 844, height: 390 }, { left: 59, right: 59, bottom: 21 });
  await next.tap();
  assert.match(await step.locator("h3").innerText(), /win/);
  await next.tap();
  assert.equal(await guide.isVisible(), false);
  await resize(page, safari);
  assert.equal(await compact.innerText(), "C3 · Place");
  assert.equal(await page.locator("#confirm-move").isVisible(), true);
  assert.deepEqual(errors, []);
});

test("a touch preview, move and AI reply survive folding in WebKit", { timeout: 120000 }, async t => {
  const { page, errors, board, history, occupied, choose, waitForReply, setEasy } = await openGame(t);
  await setEasy();
  const phase = page.locator("#phase");
  const status = page.locator("#status");
  const compact = page.locator("#compact-turn");

  await resize(page, safari);
  assert.deepEqual(await board.boundingBox(), { x: 0, y: 0, ...safari });
  assert.equal(await compact.innerText(), "Your turn · Place");
  for (const id of ["masthead", "phase", "journal", "settings", "status", "cancel-move", "confirm-move"]) {
    assert.equal(await page.locator("#" + id).isVisible(), false, id);
  }
  // Both outer files must be playable near the edges of a folded display.
  for (const [file, x] of [["A", 0.15], ["E", 0.85]]) {
    await board.tap({ position: { x: safari.width * x, y: safari.height * 0.4 } });
    assert.match(await compact.innerText(), new RegExp("^" + file + "[1-5] · Place"));
    await page.locator("#cancel-move").tap();
    assert.equal(await page.locator("#confirm-move").isVisible(), false);
  }
  await resize(page, folded, { top: 59, bottom: 34 });
  const box = await board.boundingBox();
  assert.equal(box.height, folded.height);
  await board.tap({ position: { x: box.width / 2, y: box.height * 0.42 } });
  const previewText = await compact.innerText();
  assert.match(previewText, /^[A-E][1-5] · Place$/);
  const first = previewText.slice(0, 2);
  await page.locator("#open-menu").tap();
  await resize(page, folded, { top: 59, bottom: 34 });
  assert.equal(await page.locator("#difficulty").inputValue(), "easy");
  await page.locator("#open-rules").tap();
  await page.locator("#rules-dialog header button").tap();
  await page.waitForFunction(() => !document.querySelector("#rules-dialog").open);
  await page.setViewportSize(portrait);
  await page.waitForFunction(() => !document.querySelector("#game-menu").open &&
    document.querySelector("#hud #settings"));
  await resize(page, portrait);
  assert.equal(await status.innerText(), previewText + " a worker");
  assert.equal(await page.locator("#zoom-in").isVisible(), false);
  await page.locator("#confirm-move").tap();
  await resize(page, { width: 844, height: 390 }, { left: 59, right: 59, bottom: 21 });
  await waitForReply(2);
  assert.equal(await history.last().textContent(), `Place ${first}`);

  const placed = await occupied();
  await choose(first);
  assert.match(await compact.innerText(), /occupied/);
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
  assert.match(await compact.innerText(), /empty tile/);
  assert.equal(await history.count(), 4);
  await page.locator("#cancel-move").tap();
  assert.equal(await compact.innerText(), "Your turn · Move");
  await choose(move);
  await choose(first);
  await resize(page, folded);
  await waitForReply(6);
  assert.equal(await history.nth(1).textContent(), `${first} → ${move}`);
  assert.equal(await page.locator("#history .build").nth(1).textContent(), `${first} · Level 1`);
  await page.locator("#open-menu").tap();
  await page.locator("#open-history").tap();
  assert.equal(await page.locator("#history-dialog li").count(), 6);
  await page.locator("#history-dialog button").tap();
  await page.locator("#reset-view").tap();
  assert.equal(await page.locator("#game-menu").isVisible(), false);
  assert.deepEqual(errors, []);
});

test("the Pages build can retry AI and reload without cross-origin isolation", { timeout: 120000 }, async t => {
  let requests = 0;
  const { page, board, errors, waitForReply } = await openGame(t, "/AlphaSantorini/", {
    configFile: false,
    plugins: [{
      name: "unavailable-model-on-first-request",
      configurePreviewServer(server) {
        server.middlewares.use((request, response, next) => {
          if (!request.url.includes("santorini.onnx") || ++requests > 1) return next();
          // Same response as the service worker when an uncached transfer fails.
          response.writeHead(204).end();
        });
      },
    }],
  });
  const hasWeights = statSync("dist/models/santorini.onnx", { throwIfNoEntry: false })?.size > 256;
  for (const viewport of [safari, { width: 382, height: 678 }]) {
    await resize(page, viewport);
    assert.equal(await page.evaluate(() => crossOriginIsolated), false);
    await board.tap({ position: { x: 190, y: viewport.height * 0.4 } });
    const preview = await page.locator("#compact-turn").innerText();
    assert.match(preview, /^[A-E][1-5] · Place$/);
    await page.locator("#open-menu").tap();
    const model = page.locator("#ai-status");
    await page.selectOption("#difficulty", "easy");
    if (viewport === safari) {
      await page.locator("#retry-ai").waitFor();
      assert.match(await model.innerText(), /Baseline/);
      await page.locator("#retry-ai").tap();
    }
    await page.waitForFunction(() => !document.querySelector("#ai-status").textContent.includes("Loading"));
    assert.equal(await model.innerText(), hasWeights ? "Neural AI ready" : "Baseline AI · model unavailable");
    assert.equal(await page.locator("#retry-ai").isVisible(), !hasWeights);
    assert.equal(await page.locator("#zoom-out").isVisible(), false);
    await page.locator("#close-menu").tap();
    assert.equal(await page.locator("#compact-turn").innerText(), preview);
    await page.locator("#confirm-move").tap();
    await waitForReply(2);
    if (viewport === safari) {
      await page.reload();
      await page.locator("#loading-overlay").waitFor({ state: "detached" });
    }
  }
  assert.equal(requests, hasWeights ? 2 : 3);
  assert.deepEqual(errors, []);
});

test("the installed subpath plays with the preview server stopped", { timeout: 120000 }, async t => {
  const { page, errors, url, disconnect, history, occupied, choose, waitForReply, setEasy } =
    await openGame(t, "/AlphaSantorini/");
  const manifestUrl = await page.locator('link[rel="manifest"]').evaluate(link => link.href);
  assert.equal(manifestUrl, url + "manifest.webmanifest");
  const response = await page.request.get(manifestUrl);
  assert.equal(response.status(), 200);
  const manifest = await response.json();
  assert.match(await page.locator('meta[name="viewport"]').getAttribute("content"), /shrink-to-fit=no/);
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.orientation, "any");
  assert.equal(manifest.theme_color, await page.locator('meta[name="theme-color"]').getAttribute("content"));
  assert.equal(manifest.background_color, manifest.theme_color);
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
    await setEasy();
    await choose("C3");
    await waitForReply(2);
    assert.equal(await history.last().textContent(), "Place C3");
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
  await page.locator("#open-menu").tap();
  await page.locator("#open-rules").tap();
  for (const name of ["place", "move", "build", "dome", "win"]) {
    const image = page.locator("#rule-steps figure:visible img");
    const src = url + "assets/guide/" + name + ".webp";
    assert.equal(await image.evaluate(image => image.src), src);
    assert.ok(await image.getAttribute("alt"));
    assert.equal(await image.evaluate(async image => {
      await image.decode();
      return image.naturalWidth > 0 && (await caches.match(image.src))?.ok;
    }), true);
    await page.locator("#next-rule").tap();
  }
  await page.locator("#close-menu").tap();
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

// Inspect the exported track itself without making ffmpeg a test dependency.
function box(data, type) {
  for (let offset = 0; offset + 8 <= data.length;) {
    const size = data.readUInt32BE(offset);
    assert.ok(size >= 8 && offset + size <= data.length, "invalid MP4 box size");
    if (data.toString("ascii", offset + 4, offset + 8) === type) {
      return data.subarray(offset + 8, offset + size);
    }
    offset += size;
  }
  assert.fail(`Missing ${type} box`);
}

async function winOffline({ page, choose, disconnect, history }) {
  await page.waitForFunction(() => navigator.serviceWorker.controller?.state === "activated");
  await page.addInitScript(() => {
    // Script only the opponent. The Swift engine still validates and
    // applies both sides' actions, including a defensive dome at C3.
    const replies = [8, 9, 46, 67, 46, 67, 76, 60, 53, 60, 53];
    window.Worker = class {
      constructor() {
        queueMicrotask(() => this.onmessage({ data: { type: "ready", model: true } }));
      }
      postMessage({ actions }) {
        const actionId = replies[(actions.length - 1) / 2];
        queueMicrotask(() => this.onmessage({ data: { type: "result", actionId, before: 0, after: 0 } }));
      }
    };
    Object.defineProperty(navigator, "canShare", { value: () => false });
  });
  await disconnect();
  await page.reload();
  await page.locator("#loading-overlay").waitFor({ state: "detached" });
  for (const turn of [
    "C3", "A2", "C3 C2 C3", "C2 C3 C2", "C3 C2 C3", "C2 C3 C2", "C3 C2 C3",
    "C2 B2 B3", "B2 B3 B2", "B3 C2 B3", "C2 B3 C2", "B3 C2",
  ]) {
    for (const tile of turn.split(" ")) await choose(tile);
  }
  assert.equal(await history.count(), 23);
  await page.locator("#result").waitFor();
  await page.waitForFunction(() => document.getElementById("result").getAnimations({ subtree: true })
    .every(animation => animation.playState === "finished"));
}

test("Spanish follows the device locale and fits small phones in WebKit", { timeout: 120000 }, async t => {
  const game = await openGame(t, "/", { locale: "es-ES" });
  const { page, board, errors } = game;
  const fits = async selector => {
    for (const viewport of [{ width: 360, height: 640 }, { width: 320, height: 568 }]) {
      await resize(page, viewport);
      // Check the text itself, too. A button can fit the viewport while its label is clipped.
      const clipped = await page.locator(selector).evaluate(root => {
        const labels = root.querySelectorAll("button, select, h1, h2, h3, p, dt, #compact-turn, #rule-count, #ai-status");
        return [root, ...labels].filter(node => node.clientWidth &&
          (node.scrollWidth > node.clientWidth + 1 || node.scrollHeight > node.clientHeight + 1))
          .map(node => node.id || node.textContent);
      });
      assert.deepEqual(clipped, [], `${selector} at ${viewport.width}px`);
    }
  };
  assert.equal(await page.locator("html").getAttribute("lang"), "es");
  assert.match(await board.getAttribute("aria-label"), /Tablero de Santorini/);
  assert.equal(await page.locator("#compact-turn").innerText(), "Tu turno · Coloca");
  await fits("#current");
  await board.tap({ position: { x: 160, y: 230 } });
  assert.match(await page.locator("#compact-turn").innerText(), /^[A-E][1-5] · Coloca$/);
  assert.equal(await page.locator("#confirm-move").innerText(), "Confirmar");
  await fits("#current");
  await page.getByRole("button", { name: /Menú/ }).tap();
  assert.equal(await page.locator("#new-game").innerText(), "Nueva partida");
  assert.equal(await page.locator("#difficulty").getAttribute("aria-label"), "Dificultad de la IA");
  assert.equal(await page.locator("#difficulty option:checked").textContent(), "Media");
  await fits("#game-menu");
  await page.getByRole("button", { name: "Cómo jugar" }).tap();
  assert.equal(await page.locator("#rule-steps figure:visible h3").innerText(), "Coloca dos trabajadores");
  assert.match(await page.locator("#rule-steps figure:visible img").getAttribute("alt"), /trabajadores azules/);
  for (let n = 1; n <= 5; n++) {
    assert.equal(await page.locator("#rule-count").innerText(), `${n} de 5`);
    assert.equal(await page.locator("#next-rule").innerText(), n === 5 ? "Listo" : "Siguiente");
    await fits("#rules-dialog");
    await page.locator("#next-rule").tap();
  }
  await winOffline(game);
  assert.equal(await page.locator("#result-title").innerText(), "Victoria");
  assert.equal(await page.locator("#result-kicker").textContent(), "Gana Azul · 19 turnos");
  assert.equal(await page.locator("#result-reason").innerText(), "Has subido al nivel 3 en C2.");
  assert.equal(await page.locator("#export-replay").innerText(), "Exportar repetición");
  assert.equal(await page.locator("#result-again").innerText(), "Jugar otra vez");
  await fits("#result");
  await page.locator("#export-replay").tap();
  await page.locator("#replay-label").filter({ hasText: "Creando" }).waitFor();
  await page.locator("#cancel-replay").tap();
  await page.getByText("Exportación cancelada").waitFor();
  await fits("#result");
  await page.locator("#close-result").tap();
  await page.locator("#open-result").waitFor();
  await fits("#current");
  await page.locator("#open-menu").tap();
  assert.deepEqual((await page.locator("#history .player").allTextContents()).slice(0, 2), ["Tú", "IA"]);
  assert.equal(await page.locator("#history .build").first().innerText(), "B3 · Nivel 3");
  await fits("#game-menu");
  await page.goto(game.url + "?lang=en");
  await page.locator("#loading-overlay").waitFor({ state: "detached" });
  assert.equal(await page.locator("html").getAttribute("lang"), "en");
  assert.equal(await page.locator("#compact-turn").innerText(), "Your turn · Place");
  assert.deepEqual(errors, []);
});

test("a finished game can cancel and export a portrait H.264 replay offline", { timeout: 180000 }, async t => {
  const game = await openGame(t, "/AlphaSantorini/");
  const { page, errors, board } = game;
  await winOffline(game);
  const button = page.locator("#export-replay");
  // The result dialog sits in the middle of the screen once it settles.
  const card = await page.locator("#result").boundingBox();
  const screen = page.viewportSize();
  assert.ok(Math.abs(card.x + card.width / 2 - screen.width / 2) < 1.5, `result x: ${card.x}`);
  assert.ok(Math.abs(card.y + card.height / 2 - screen.height / 2) < 1.5, `result y: ${card.y}`);
  assert.ok(await page.locator("#result-portrait").isVisible(), "winner portrait");
  if (process.env.RESULT_SHOT) await page.screenshot({ path: process.env.RESULT_SHOT });
  assert.equal(await page.locator("#stat-turns").innerText(), "19");
  assert.equal(await page.locator("#stat-domes").innerText(), "1");
  await button.tap();
  await page.locator("#replay-label").filter({ hasText: "Rendering" }).waitFor();
  await page.locator("#cancel-replay").tap();
  await page.getByText("Export canceled").waitFor();
  const [download] = await Promise.all([page.waitForEvent("download", { timeout: 120000 }), button.tap()]);
  assert.match(download.suggestedFilename(), /^alphasantorini-replay-\d{8}\.mp4$/);
  const file = readFileSync(await download.path());
  const media = box(box(box(file, "moov"), "trak"), "mdia");
  const mdhd = box(media, "mdhd");
  const seconds = mdhd.readUInt32BE(16) / mdhd.readUInt32BE(12);
  assert.ok(seconds >= 15 && seconds <= 30, `duration: ${seconds}s`);
  const samples = box(box(media, "minf"), "stbl");
  const avc = box(box(samples, "stsd").subarray(8), "avc1");
  assert.deepEqual([avc.readUInt16BE(24), avc.readUInt16BE(26)], [1080, 1920]);
  assert.equal(box(samples, "stsz").readUInt32BE(8), Math.round(seconds * 30));
  assert.ok(box(file, "mdat").length > 100_000);
  assert.equal(await board.evaluate(canvas => canvas.getContext("webgl2").isContextLost()), false);
  assert.deepEqual(errors, []);
});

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

test("a touch preview, move and AI reply survive folding in WebKit", { timeout: 120000 }, async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.httpServer.close());
  const browser = await webkit.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: folded, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", event => { if (event.type() === "error") errors.push(event.text()); });
  await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/`);
  await page.locator("#loading-overlay").waitFor({ state: "detached" });
  await page.selectOption("#difficulty", "easy");

  const board = page.locator("#scene canvas");
  const phase = page.locator("#phase");
  const status = page.locator("#status");
  const history = page.locator("#history .move");
  const choose = async square => {
    await board.focus();
    await page.keyboard.press(square[0].toLowerCase());
    await page.keyboard.press(square[1]);
    await page.keyboard.press("Enter");
  };
  const waitForReply = count => page.waitForFunction(expected =>
    document.querySelectorAll("#history li").length === expected, count);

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

  const occupied = async () => (await history.allTextContents()).map(move => move.slice(-2));
  const placed = await occupied();
  await choose(first);
  assert.match(await status.innerText(), /occupied/);
  assert.equal(await history.count(), 2);
  await choose(["D4", "B2", "C4"].find(square => !placed.includes(square)));
  await waitForReply(4);
  await resize(page, square);
  await choose(first);
  assert.equal(await phase.innerText(), "Move a worker");

  // Every empty neighbor is reachable before the first build. The square
  // vacated by this worker is always a legal place to build.
  const pieces = await occupied();
  const neighbors = [..."ABCDE"].flatMap(file => [..."12345"].map(rank => file + rank));
  const move = neighbors.find(square => !pieces.includes(square) &&
    Math.abs(square.charCodeAt(0) - first.charCodeAt(0)) <= 1 && Math.abs(square[1] - first[1]) <= 1);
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

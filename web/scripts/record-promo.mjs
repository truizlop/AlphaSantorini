// npm run promo:footage
// npm run promo:footage -- vertical 05-tower 06-win
// PROMO_LANG=es npm run promo:footage   -> Spanish UI into promo/footage-es/
// Requires ffmpeg (libx264) and Chrome. Only the Vite capture session is
// instrumented. The game, its WASM rules and its neural search run as usual.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";

const root = new URL("../", import.meta.url);
const fps = 30;
const formats = {
  vertical: { viewport: { width: 360, height: 640 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
  wide: { viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1.5 },
};

// Each cue is a frame number. Coordinates preview the target and Enter
// commits it, so the blue move tiles and the gold build tiles have a beat.
const shots = [
  { name: "01-hero", frames: 150, still: 102, orbit: true },
  { name: "02-place", frames: 99, still: 77, opening: true, cues: {
    5: "B2", 12: "Enter", 26: "AI", 34: "D4", 43: "Enter", 58: "AI",
  } },
  { name: "03-move-build", frames: 120, still: 28, opening: true, cues: {
    6: "B2", 13: "Enter", 33: "C2", 43: "Enter", 65: "D2", 80: "Enter",
  } },
  { name: "04-ai-reply", frames: 120, still: 56, opening: true, cues: { 44: "AI" } },
  { name: "05-tower", frames: 150, still: 84, orbit: true, replay: 38 },
  { name: "06-win", frames: 150, still: 128, replay: 60, cues: {
    5: "C2", 12: "Enter", 33: "B1", 49: "Enter",
  } },
  { name: "07-guide", frames: 180, still: 95, replay: 6, cues: {
    0: "open-rules", 36: "next-rule", 72: "next-rule", 108: "next-rule", 144: "next-rule",
  } },
  // The app has a mobile menu with neural status, but no install prompt.
  { name: "08-install", frames: 96, still: 54, phone: true, replay: 6, cues: { 16: "open-menu" } },
];

// A recorded match against the same seeded Medium neural player. The first
// six actions are played live for 02–04. Replay the intervening legal turns
// off camera for the skyline and the final climb from C2 to B1.
const match = [
  16, 12, 8, 7, 61, 88, 36, 152, 74, 151, 85, 96, 131, 135, 53, 109, 59, 104, 125, 131,
  93, 117, 120, 147, 139, 112, 106, 54, 39, 76, 73, 48, 25, 65, 130, 95, 59, 115, 34, 53,
  68, 61, 63, 128, 138, 119, 38, 110, 125, 133, 32, 42, 36, 121, 70, 94, 59, 142, 28, 68,
];

const promoLang = process.env.PROMO_LANG === "es" ? "es" : "en";
const footageDir = promoLang === "es" ? "footage-es" : "footage";

const args = new Set(process.argv.slice(2));
for (const arg of args) {
  if (!Object.hasOwn(formats, arg) && !shots.some(shot => shot.name === arg)) {
    throw Error(`Unknown format or clip: ${arg}`);
  }
}
const selected = shots.filter(shot => args.has(shot.name));
const requested = selected.length ? selected : shots;

async function loadWeights() {
  const local = await readFile(new URL("public/models/santorini.onnx", root));
  if (local.length > 256) return local;
  const [, digest, size] = local.toString().match(/oid sha256:([a-f0-9]{64})\s+size (\d+)/) ?? [];
  if (!digest) throw Error("Could not read the ONNX Git LFS pointer.");
  const cache = new URL("node_modules/.cache/alphasantorini/", root);
  const path = new URL("santorini.onnx", cache);
  const valid = bytes => bytes?.length === Number(size) && createHash("sha256").update(bytes).digest("hex") === digest;
  const saved = await readFile(path).catch(() => null);
  if (valid(saved)) return saved;
  const response = await fetch("https://truizlop.github.io/AlphaSantorini/models/santorini.onnx");
  if (!response.ok) throw Error(`Fetching the neural model failed with HTTP ${response.status}.`);
  const weights = Buffer.from(await response.arrayBuffer());
  if (!valid(weights)) throw Error("The live model differs from the LFS pointer. Check out the matching weights.");
  await mkdir(cache, { recursive: true });
  await writeFile(path, weights);
  return weights;
}

function capturePlugin(weights) {
  return {
    name: "promo-capture", enforce: "pre",
    configureServer(server) {
      server.middlewares.use("/models/santorini.onnx", (_req, res) => {
        res.setHeader("Content-Type", "application/octet-stream");
        res.end(weights);
      });
    },
    transform(source, id) {
      if (id.endsWith("/src/main.ts")) {
        return source.replace("controller.newGame();", "window.game = controller; controller.newGame();");
      }
      // Seed just the final draw from the real MCTS visit distribution.
      if (id.endsWith("/src/ai/mcts.ts")) {
        return "let seed = 2026;\n" + source.replace("Math.random()",
          "((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296)");
      }
    },
  };
}

function clock() {
  let time = 0, id = 0;
  const callbacks = new Map();
  const timers = new Map();
  const raf = window.requestAnimationFrame.bind(window);
  window.afterLayout = () => new Promise(resolve => raf(() => raf(resolve)));
  const epoch = Date.UTC(2026, 0, 1);
  window.Date = class extends Date {
    constructor(...args) { super(...(args.length ? args : [epoch + time])); }
    static now() { return Math.floor(epoch + time); }
  };
  performance.now = () => time;
  window.requestAnimationFrame = fn => { callbacks.set(++id, fn); return id; };
  window.cancelAnimationFrame = key => callbacks.delete(key);
  // Install after loading so startup and model initialization use real timers.
  window.controlTimers = () => {
    window.setTimeout = (fn, delay = 0, ...args) => {
      timers.set(++id, { due: time + delay, run: () => fn(...args) });
      return id;
    };
    window.clearTimeout = key => timers.delete(key);
  };
  const starts = new WeakMap();
  window.tick = (ms, cue) => {
    time = ms;
    for (const [key, timer] of [...timers]) {
      if (time >= timer.due && timers.delete(key)) timer.run();
    }
    cue();
    for (const [key, fn] of [...callbacks]) {
      if (callbacks.delete(key)) fn(time);
    }
    // Both the thinking dot and victory card use CSS animations.
    for (const animation of document.getAnimations()) {
      if (!starts.has(animation)) {
        starts.set(animation, time);
        animation.pause();
      }
      animation.currentTime = time - starts.get(animation);
    }
  };
}

async function prepare({ phone, match }) {
  const { scene: board, search } = game;
  const { orbit, renderer } = board;
  const canvas = renderer.domElement;
  const byId = id => document.getElementById(id);
  await Promise.all([
    document.fonts.load('500 26px Newsreader'), document.fonts.load('660 14px "DM Sans"'),
    ...[...document.images].filter(image => image.getAttribute("src")).map(image => image.decode()),
  ]);
  await document.fonts.ready;
  controlTimers();
  // Hold a completed search until its cue. If a slow CPU is still doing
  // inference, the Node side waits with the game clock completely stopped.
  const deliver = search.onmessage;
  search.onmessage = event => {
    if (event.data.type === "result") window.reply = event;
    else deliver.call(search, event);
  };
  const shadow = (board.world ?? board).sun.shadow;
  const inset = phone ? { top: 166, bottom: 42, left: 10, right: 10 }
    : { top: 98, bottom: 10, left: 40, right: 0 };
  let victoryAt;
  window.stage = async ({ orbit: clean = false, replay }) => {
    if (replay) {
      // Suppress new searches only while seeking through recorded moves.
      const think = game.think;
      game.think = () => {};
      try {
        for (const id of match.slice(0, replay)) {
          if (!SantoriniWasm.legalActions(game.stateHandle).includes(id)) throw Error(`Illegal replay action ${id}`);
          game.applyAction(id);
        }
      } finally {
        game.think = think;
      }
    }
    document.documentElement.classList.toggle("cinematic", clean);
    // Let ResizeObserver finish before supersampling the drawing buffer.
    await afterLayout();
    board.finishMotion();
    board.resize();
    const { width, height } = board.viewport;
    // Supersample only the 3D surface. Leave the HUD and CSS breakpoints
    // at native device scale, including the real mobile touch layout.
    renderer.setDrawingBufferSize(width, height, 2 * devicePixelRatio);
    if (shadow.mapSize.width !== 4096) {
      shadow.mapSize.set(4096, 4096);
      shadow.map?.dispose();
      shadow.map = null;
    }
    renderer.shadowMap.needsUpdate = true;
    if (clean) {
      board.markers.update({ ...game.view, targets: new Map(), last: [] }, null, null);
    } else {
      board.paintMarkers();
      orbit.reset();
      // Reserve sea above the action for the editor's captions.
      orbit.resize({ width, height, ...inset });
      Object.assign(orbit.target, phone ? { tilt: -0.19, yaw: 0.05, zoom: 0.98 } : { tilt: -0.07, zoom: 1.04 });
      orbit.step(0, true);
    }
  };

  function fly(t, towers) {
    const { camera } = orbit;
    const { width, height } = board.viewport;
    const u = t * 0.6 + (3 - 2 * t) * t * t * 0.4;
    const yaw = towers ? 0.11 + 0.56 * u : 0.67 - 0.52 * u;
    const pitch = towers ? 0.75 - 0.18 * u : 0.61 + 0.18 * u;
    const span = phone ? (towers ? 8.15 + 1.65 * u : 10.4 - 2 * u)
      : (towers ? 15.9 + 1.4 * u : 17.4 - 2.4 * u);
    // Keep the entire phone frustum inside the finite ocean mesh.
    const distance = 29;
    const aim = towers ? 0.36 : 0;
    const radius = Math.cos(pitch) * distance;
    camera.position.set(radius * Math.sin(yaw), aim + distance * Math.sin(pitch), radius * Math.cos(yaw));
    camera.lookAt(0, aim, 0);
    camera.zoom = 2 * Math.tan(camera.fov * Math.PI / 360) * distance * width / (height * span);
    const dy = phone ? 56 : towers ? -12 : 32 - 40 * u;
    camera.setViewOffset(width, height, phone ? 0 : -76, -dy, width, height);
  }

  function cue(action) {
    if (!action) return;
    if (action === "AI") {
      const at = byId("history").childElementCount;
      if (window.reply?.data.actionId !== match[at]) throw Error(`Neural reply changed at move ${at + 1}.`);
      deliver.call(search, window.reply);
      window.reply = null;
    } else if (action === "Enter" || /^[A-E][1-5]$/.test(action)) {
      for (const key of action === "Enter" ? [action] : [...action]) {
        canvas.dispatchEvent(new KeyboardEvent("keydown", { key, cancelable: true }));
      }
    } else {
      if (phone && action === "open-rules") byId("open-menu").click();
      byId(action).click();
      // Avoid a keyboard focus ring on the dialog's first button.
      document.activeElement?.blur();
    }
  }
  window.draw = ({ time, action, progress, towers }) => {
    tick(time, () => {
      cue(action);
      if (progress !== undefined) fly(progress, towers);
      if (!phone && game.ended) {
        // Ease the desktop board below the result card after the hop.
        // The game's own victory camera still turns toward the winner.
        victoryAt ??= time;
        const t = Math.min(1, Math.max(0, (time - victoryAt - 250) / 900));
        orbit.resize({ ...board.viewport, ...inset, top: inset.top + 166 * t * t * (3 - 2 * t) });
      }
    });
    if (game.model !== "model" || !["Neural AI ready", "IA neuronal lista"].includes(byId("ai-status").textContent) ||
        byId("status").dataset.invalid === "true" || renderer.getContext().isContextLost() ||
        byId("loading-overlay") || document.querySelector("vite-error-overlay, [data-degraded=true]")) {
      throw Error(`Bad frame: ${byId("ai-status").textContent}, ${byId("status").textContent}`);
    }
  };
}

async function record(page, format, shot, offset, errors) {
  const dir = new URL(`promo/${footageDir}/${format}/`, root);
  await mkdir(dir, { recursive: true });
  const file = suffix => fileURLToPath(new URL(shot.name + suffix, dir));
  const { viewport, deviceScaleFactor } = formats[format];
  const temporary = file(`.${process.pid}.part.mp4`);
  const encoder = spawn("ffmpeg", [
    "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", String(fps), "-i", "pipe:0",
    "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-movflags", "+faststart", temporary,
  ], { stdio: ["pipe", "ignore", "inherit"] });
  let still;
  async function* frames() {
    let last;
    for (let frame = 0; frame < shot.frames; frame++) {
      const action = shot.cues?.[frame];
      if (action === "AI") await waitForReply(page);
      await page.evaluate(data => draw(data), {
        action, time: (offset + frame) * 1000 / fps,
        progress: shot.orbit ? frame / (shot.frames - 1) : undefined, towers: shot.name === "05-tower",
      });
      const png = await page.screenshot({ scale: "device", type: "png" });
      if (errors.length) throw Error(errors.join("\n"));
      if (png.readUInt32BE(16) !== viewport.width * deviceScaleFactor ||
          png.readUInt32BE(20) !== viewport.height * deviceScaleFactor) throw Error("Unexpected screenshot size.");
      if (last?.equals(png)) throw Error(`Repeated frame ${frame} in ${shot.name}`);
      last = png;
      if (frame === shot.still) still = png;
      yield png;
    }
  }
  try {
    const [[exit]] = await Promise.all([once(encoder, "close"), pipeline(frames(), encoder.stdin)]);
    if (exit !== 0) throw Error(`ffmpeg failed for ${shot.name} with code ${exit}`);
    if (shot.name === "06-win") {
      const victory = await page.evaluate(() => game.winner === "one" &&
        game.summary.boardHeights[game.view.winner] === 3 && document.getElementById("result")?.hidden === false);
      if (!victory) throw Error("The game did not reach the level-three victory screen.");
    }
    await writeFile(file(".png"), still);
    await rename(temporary, file(".mp4"));
  } catch (error) {
    await unlink(temporary).catch(() => {});
    throw error;
  }
  console.log(`${format}/${shot.name}  ${shot.frames / fps}s`);
}

async function waitForReply(page) {
  await page.waitForFunction(() => window.reply || game.model !== "model", undefined,
    { polling: 50, timeout: 120000 });
}

async function render(browser, url, format, options, sequence) {
  const page = await browser.newPage({ ...options, reducedMotion: "no-preference" });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("response", response => {
    if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });
  page.on("console", event => {
    if (event.type() === "error" || /simplified towers|baseline MCTS|uniform fallback/i.test(event.text())) {
      errors.push(event.text());
    }
    if (event.text().includes("[ONNX] eval #0")) console.log(event.text());
  });
  await page.addInitScript(clock);
  // Keep the install pill out of the footage; the captions own the top.
  await page.addInitScript(() => localStorage.setItem("install-dismissed", "1"));
  await page.goto(`${url}${url.includes("?") ? "&" : "?"}lang=${promoLang}`);
  if (errors.length) throw Error(errors.join("\n"));
  await page.waitForFunction(() => (window.game && game.model !== "loading" && !document.getElementById("loading-overlay")) ||
    document.querySelector("vite-error-overlay, #retry:not([hidden])"), undefined, { polling: 100, timeout: 120000 });
  if (errors.length) throw Error(errors.join("\n"));
  if (await page.evaluate(() => game.model !== "model")) throw Error(`Neural AI unavailable. ${errors.join(" ")}`);
  await page.addStyleTag({ content: `
    .cinematic #hud { display: none; }
    .cinematic #app { grid-template-columns: 100%; }
    * { cursor: none !important; }
  ` });
  await page.evaluate(prepare, { phone: !!options.isMobile, match });
  let offset = 90;
  for (const shot of shots) {
    if (sequence.includes(shot)) {
      await page.evaluate(shot => stage(shot), shot);
      await record(page, format, shot, offset, errors);
    } else if (shot.opening && sequence.some(item => item.opening)) {
      // Partial renders still run the same searches and consume the same
      // seeded draws as a full run. Only skip the intervening pictures.
      for (const [frame, action] of Object.entries(shot.cues)) {
        if (action === "AI") await waitForReply(page);
        await page.evaluate(data => draw(data), { time: (offset + Number(frame)) * 1000 / fps, action });
      }
    }
    if (errors.length) throw Error(errors.join("\n"));
    offset += shot.frames;
  }
  await page.close();
}

const weights = await loadWeights();
console.log(`Using ${weights.length} bytes of ONNX weights`);
const server = await createServer({
  root: fileURLToPath(root), server: { host: "127.0.0.1", port: 0, hmr: false, watch: null },
  plugins: [capturePlugin(weights)],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ channel: "chrome" });
  for (const [format, options] of Object.entries(formats)) {
    if (Object.keys(formats).some(key => args.has(key)) && !args.has(format)) continue;
    // Keep the live match in one page. Give each independent replay its
    // own page so earlier dialogs and compositing layers cannot affect it.
    const clips = requested.filter(shot => !shot.phone || options.isMobile);
    const live = clips.filter(shot => !shot.replay);
    if (live.length) await render(browser, server.resolvedUrls.local[0], format, options, live);
    for (const shot of clips.filter(shot => shot.replay)) {
      await render(browser, server.resolvedUrls.local[0], format, options, [shot]);
    }
  }
} finally {
  await browser?.close();
  await server.close();
}

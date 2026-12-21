// Assembles the social promo from the footage that `npm run promo:footage`
// records: cuts and crossfades with ffmpeg, typography rendered by Chromium
// frame by frame with the game's own fonts, then composited on top.
//
//   npm run promo            -> web/promo/alphasantorini-{vertical,wide}.mp4
//   npm run promo -- wide    -> only one format
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { writeFile } from "node:fs/promises";
import { chromium } from "playwright";

const root = new URL("../", import.meta.url);
const promo = new URL("promo/", root);
// PROMO_LANG=es renders the Spanish cut from promo/footage-es/.
const spanish = process.env.PROMO_LANG === "es";
const suffix = spanish ? "-es" : "";
const footage = new URL(process.env.PROMO_FOOTAGE ? pathToFileURL(process.env.PROMO_FOOTAGE + "/").href : `footage${suffix}/`, promo);
const copy = spanish
  ? { tagline: "¿Te atreves a ganarle?", facts: ["Gratis", "Sin App Store", "Funciona sin conexión", "Añádela a tu inicio"] }
  : { tagline: "Can you outbuild it?", facts: ["Free", "No App Store", "Plays offline", "Add to Home Screen"] };
const fps = 30;
const fade = 0.4; // crossfade between shots, seconds

const formats = {
  vertical: { width: 1080, height: 1920, scale: 3 },
  wide: { width: 1920, height: 1080, scale: 1.5 },
};

// Each shot shows `dur` seconds of a clip starting at `from`. Captions are
// timed relative to the start of their shot.
const shots = [
  { clip: "01-hero", dur: 3.4, from: 0,
    caption: { at: 0.35, kicker: "AlphaSantorini", line: "An AI that learned Santorini by playing <em>itself</em>.",
      es: ["AlphaSantorini", "Una IA que aprendió Santorini jugando <em>contra sí misma</em>."] } },
  { clip: "02-place", dur: 2.8, from: 0,
    caption: { at: 0.2, kicker: "1 · Place", line: "Set down two builders.",
      es: ["1 · Coloca", "Sitúa a tus dos constructores."] } },
  { clip: "03-move-build", dur: 3.6, from: 0,
    caption: { at: 0.2, kicker: "2 · Move, then build", line: "Every turn raises the island.",
      es: ["2 · Mueve y construye", "Cada turno, la isla crece."] } },
  { clip: "04-ai-reply", dur: 3.8, from: 0,
    caption: { at: 0.2, kicker: "Its turn", line: "Neural network + tree search, running <em>on your phone</em>.",
      es: ["Su turno", "Red neuronal + búsqueda en árbol, <em>en tu móvil</em>."] } },
  { clip: "05-tower", dur: 3.6, from: 0,
    caption: { at: 0.2, kicker: "3 · Domes block", line: "Cap a tower before it’s climbed.",
      es: ["3 · Las cúpulas bloquean", "Cierra una torre antes de que la suban."] } },
  // The result card slides in at ~2.9 s; the caption leaves before it.
  { clip: "06-win", dur: 5.0, from: 0,
    caption: { at: 0.2, until: 2.6, kicker: "4 · Win", line: "Step up to the third level.",
      es: ["4 · Gana", "Sube al tercer nivel."] } },
  // A real export from the game: the vertical film, pillarboxed in the wide cut.
  { clip: "09-replay", dur: 4.6, from: 8.4, fit: "contain",
    caption: { at: 0.25, kicker: "Export replay", line: "Your game, retold as a <em>highlight film</em>.",
      es: ["Exportar repetición", "Tu partida, contada como una <em>película</em>."] } },
];
const endCard = 4.0;

const total = shots.reduce((sum, shot) => sum + shot.dur, 0) - fade * (shots.length - 1) + endCard;
// Where each shot begins on the final timeline once crossfades overlap.
let clock = 0;
for (const shot of shots) { shot.start = clock; clock += shot.dur - fade; }
const endStart = clock + fade;

function run(command, args) {
  execFileSync(command, args, { stdio: ["ignore", "ignore", "inherit"] });
}

function overlayPage(format) {
  const font = name => pathToFileURL(fileURLToPath(new URL(`node_modules/@fontsource-variable/${name}`, root))).href;
  const icon = pathToFileURL(fileURLToPath(new URL("public/icons/icon-512.png", root))).href;
  const vertical = format.height > format.width;
  return `<!doctype html><html><head><style>
@font-face { font-family: Newsreader; font-weight: 200 800; src: url("${font("newsreader/files/newsreader-latin-standard-normal.woff2")}"); }
@font-face { font-family: Newsreader; font-style: italic; font-weight: 200 800; src: url("${font("newsreader/files/newsreader-latin-standard-italic.woff2")}"); }
@font-face { font-family: "DM Sans"; font-weight: 100 1000; src: url("${font("dm-sans/files/dm-sans-latin-wght-normal.woff2")}"); }
html, body { margin: 0; background: transparent; }
#stage { position: relative; width: ${format.width / format.scale}px; height: ${format.height / format.scale}px; overflow: hidden;
  color: #f8f6ee; font: 500 16px/1.2 "DM Sans", sans-serif; -webkit-font-smoothing: antialiased; }
.scrim { position: absolute; inset: 0 0 auto 0; height: ${vertical ? 48 : 46}%;
  background: linear-gradient(180deg, rgba(8,30,44,.62) 0%, rgba(8,30,44,.34) 52%, rgba(8,30,44,0) 100%); opacity: 0; }
.cap { position: absolute; left: ${vertical ? 26 : 56}px; right: ${vertical ? 26 : 56}px; top: ${vertical ? 92 : 50}px; opacity: 0; }
.kicker { font-weight: 650; font-size: ${vertical ? 13 : 15}px; letter-spacing: .16em; text-transform: uppercase; color: #ffd98a; }
.kicker::before { content: ""; display: inline-block; width: 22px; height: 2px; margin: 0 10px 4px 0; background: currentColor; vertical-align: middle; }
.line { margin-top: 10px; font: 500 ${vertical ? 34 : 46}px/1.06 Newsreader, serif; letter-spacing: -.012em;
  text-shadow: 0 2px 18px rgba(4,22,34,.45); max-width: ${vertical ? 330 : 760}px; }
.line em { font-style: italic; color: #ffe3a8; }
${vertical ? "" : ".side .line { max-width: 360px; font-size: 40px; }"}
.end { position: absolute; inset: 0; background: #f8f6ee; color: #132f43; display: grid; place-content: center; justify-items: center;
  text-align: center; opacity: 0; }
.end img { width: ${vertical ? 132 : 128}px; height: auto; border-radius: 22.5%; box-shadow: 0 18px 40px rgba(19,47,67,.22); }
.end h1 { margin: ${vertical ? 30 : 26}px 0 0; font: 500 ${vertical ? 46 : 58}px/1 Newsreader, serif; letter-spacing: -.02em; }
.end p { margin: 14px 0 0; font: italic 400 ${vertical ? 21 : 26}px/1.25 Newsreader, serif; color: #2a4d62; }
.end .facts { margin-top: ${vertical ? 34 : 30}px; display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; max-width: 330px; }
.end .facts span { font-size: ${vertical ? 13 : 14}px; font-weight: 600; padding: 7px 12px; border-radius: 999px; background: #e9e6d9; }
.end .url { margin-top: ${vertical ? 30 : 26}px; font-weight: 700; font-size: ${vertical ? 17 : 20}px; color: #0059b3; letter-spacing: .01em; }
.end .rule { width: 46px; height: 2px; background: #c33b20; margin-top: 22px; }
</style></head><body><div id="stage">
<div class="scrim"></div>
${shots.map((shot, i) => `<div class="cap${shot.fit ? " side" : ""}" id="cap${i}"><div class="kicker">${spanish ? shot.caption.es[0] : shot.caption.kicker}</div><div class="line">${spanish ? shot.caption.es[1] : shot.caption.line}</div></div>`).join("")}
<div class="end"><img src="${icon}" alt=""><h1>AlphaSantorini</h1><p>${copy.tagline}</p><div class="rule"></div>
<div class="facts">${copy.facts.map(fact => `<span>${fact}</span>`).join("")}</div>
<div class="url">truizlop.github.io/AlphaSantorini</div></div>
</div></body></html>`;
}

// Pose of every overlay element at time t (seconds on the final timeline).
function pose(t) {
  const ease = x => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
  const caps = shots.map(shot => {
    const local = t - shot.start - shot.caption.at;
    const out = shot.start + (shot.caption.until ?? shot.dur - fade - 0.05) - t; // leave before the cut
    const enter = ease(local / 0.55);
    const leave = ease(out / 0.3);
    return { opacity: Math.min(enter, leave), y: (1 - enter) * 16 };
  });
  const scrim = Math.max(...caps.map(cap => cap.opacity));
  const end = ease((t - endStart + 0.25) / 0.6);
  return { caps, scrim, end, endRise: (1 - end) * 14 };
}

async function renderOverlay(name, format, dir) {
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: format.width / format.scale, height: format.height / format.scale }, deviceScaleFactor: format.scale });
  const html = fileURLToPath(new URL(`overlay-${name}${suffix}.html`, promo));
  await writeFile(html, overlayPage(format));
  await page.goto(pathToFileURL(html).href);
  await page.evaluate(() => document.fonts.ready);
  const stage = page.locator("#stage");
  const frames = Math.round(total * fps);
  for (let frame = 0; frame < frames; frame++) {
    await page.evaluate(state => {
      state.caps.forEach((cap, i) => {
        const el = document.getElementById("cap" + i);
        el.style.opacity = cap.opacity;
        el.style.transform = `translateY(${cap.y}px)`;
      });
      document.querySelector(".scrim").style.opacity = state.scrim;
      const end = document.querySelector(".end");
      end.style.opacity = state.end;
      for (const child of end.children) child.style.transform = `translateY(${state.endRise}px)`;
    }, pose(frame / fps));
    await stage.screenshot({ path: `${dir}/${String(frame).padStart(5, "0")}.png`, omitBackground: true });
  }
  await browser.close();
}

function renderBase(name, format, out) {
  const inputs = [];
  const filters = [];
  shots.forEach((shot, i) => {
    const file = fileURLToPath(new URL(`${name}/${shot.clip}.mp4`, footage));
    if (!existsSync(file)) throw new Error(`Missing footage: ${file}`);
    inputs.push("-i", file);
    // Hold the last frame if a clip is shorter than its slot.
    const { width, height } = format;
    const head = `[${i}:v]trim=start=${shot.from},setpts=PTS-STARTPTS,fps=${fps}`;
    const tail = `setsar=1,tpad=stop_mode=clone:stop_duration=${shot.dur},trim=duration=${shot.dur}[s${i}]`;
    const cover = `scale=${width}:${height}:force_original_aspect_ratio=increase,crop=${width}:${height}`;
    if (shot.fit === "contain" && width > height) {
      // Blurred, dimmed copy behind the upright film.
      filters.push(`${head},split[f${i}][g${i}]`,
        `[g${i}]${cover},gblur=sigma=40,eq=brightness=-0.12:saturation=0.8[b${i}]`,
        `[f${i}]scale=-2:${height - 96}[c${i}]`,
        `[b${i}][c${i}]overlay=(W-w)/2:48,${tail}`);
    } else {
      filters.push(`${head},${cover},${tail}`);
    }
  });
  let last = "s0";
  let offset = 0;
  for (let i = 1; i < shots.length; i++) {
    offset += shots[i - 1].dur - fade;
    filters.push(`[${last}][s${i}]xfade=transition=fade:duration=${fade}:offset=${offset.toFixed(3)}[x${i}]`);
    last = `x${i}`;
  }
  // The end card covers the frame; hold the final shot underneath it.
  filters.push(`[${last}]tpad=stop_mode=clone:stop_duration=${endCard}[base]`);
  run("ffmpeg", ["-y", "-loglevel", "error", ...inputs, "-filter_complex", filters.join(";"), "-map", "[base]",
    "-t", total.toFixed(3), "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p", out]);
}

const only = process.argv[2];
mkdirSync(promo, { recursive: true });
for (const [name, format] of Object.entries(formats)) {
  if (only && only !== name) continue;
  const base = fileURLToPath(new URL(`base-${name}${suffix}.mp4`, promo));
  const frames = fileURLToPath(new URL(`overlay-${name}${suffix}`, promo));
  const out = fileURLToPath(new URL(`alphasantorini-${name}${suffix}.mp4`, promo));
  renderBase(name, format, base);
  await renderOverlay(name, format, frames);
  run("ffmpeg", ["-y", "-loglevel", "error", "-i", base, "-framerate", String(fps), "-i", `${frames}/%05d.png`,
    // Silent track: platforms treat videos without audio inconsistently.
    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
    "-filter_complex", "[0:v][1:v]overlay=format=auto,format=yuv420p[v]", "-map", "[v]", "-map", "2:a",
    "-t", total.toFixed(3),
    "-c:v", "libx264", "-profile:v", "high", "-crf", "17", "-preset", "slow", "-movflags", "+faststart",
    "-c:a", "aac", "-b:a", "128k", out]);
  rmSync(frames, { recursive: true, force: true });
  console.log(`${out}  ${total.toFixed(1)} s`);
}

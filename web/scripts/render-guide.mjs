import { mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = new URL("../public/assets/guide/", import.meta.url);
const width = 900;
const height = 540;

// Close-ups use board coordinates. Each example isolates the relevant
// markers so that the reader can see the roof underneath each target.
const steps = [
  {
    name: "place", workers: ["B4", "B5", "C4", "C5"],
    focus: [-0.5, 0.28, -1.45], span: 3.7, tilt: 0.78,
  },
  {
    name: "move", heights: { B4: 1, C4: 2 }, selected: "B4",
    targets: { C4: "move" },
    focus: [-0.5, 0.56, -1], span: 3.2, tilt: 0.64,
  },
  {
    name: "build", worker: "C4", heights: { B4: 1, C4: 2 }, selected: "C4",
    targets: { B4: "build", B5: "build" },
    focus: [-0.5, 0.62, -1.1], span: 3.55, tilt: 0.78,
  },
  {
    name: "dome", heights: { B4: 2, C4: 4 },
    focus: [-0.5, 0.75, -1], span: 3.7, tilt: 0.52,
  },
  {
    name: "win", heights: { B4: 2, C4: 3 }, selected: "B4", targets: { C4: "win" },
    focus: [-0.5, 0.75, -1], span: 3.7, tilt: 0.68,
  },
];

await mkdir(output, { recursive: true });
const server = await createServer({ root, server: { host: "127.0.0.1", port: 0, hmr: false } });
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({
    viewport: { width: width * 2, height: height * 2 }, reducedMotion: "reduce",
  });
  // Load the game's modules via Vite without starting a match or an AI worker.
  await page.route("**/src/main.ts*", route => route.fulfill({ contentType: "text/javascript", body: "" }));
  await page.goto(server.resolvedUrls.local[0]);
  const frames = await page.evaluate(async ({ steps, width, height }) => {
    const { BoardScene } = await import("/src/ui/scene.ts");
    const board = document.querySelector("#scene");
    board.style.cssText = "width:100vw;height:100dvh;overflow:hidden";
    const game = new BoardScene(board, {});
    await game.ready;
    const { renderer, scene } = game;
    renderer.setAnimationLoop(null);
    const camera = game.orbit.camera.clone();
    camera.clearViewOffset();
    camera.aspect = width / height;
    camera.zoom = 1;
    camera.updateProjectionMatrix();
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { alpha: false });
    context.imageSmoothingQuality = "high";
    const cell = square => (5 - Number(square[1])) * 5 + "ABCDE".indexOf(square[0]);

    return steps.map(step => {
      const boardHeights = Array(25).fill(0);
      for (const [square, level] of Object.entries(step.heights ?? {})) boardHeights[cell(square)] = level;
      const pieces = step.workers ?? [step.worker ?? "B4", "E2", "A1", "D1"];
      const workers = pieces.map((square, i) => ({
        player: i < 2 ? "one" : "two", id: i % 2 ? "two" : "one",
        row: Math.floor(cell(square) / 5), col: cell(square) % 5,
      }));
      game.update({
        summary: { phase: "play", turn: "one", workers, boardHeights },
        targets: new Map(Object.entries(step.targets ?? {}).map(([square, mark]) => [cell(square), mark])),
        selected: step.selected ? cell(step.selected) : null, last: [], winner: null,
      }, true);
      game.finishMotion();

      const [x, y, z] = step.focus;
      const distance = step.span / (2 * camera.aspect * Math.tan(camera.fov * Math.PI / 360));
      const radius = Math.cos(step.tilt) * distance;
      const yaw = 0.24;
      camera.position.set(x + radius * Math.sin(yaw), y + distance * Math.sin(step.tilt), z + radius * Math.cos(yaw));
      camera.lookAt(x, y, z);
      renderer.render(scene, camera);
      context.drawImage(renderer.domElement, 0, 0, width, height);
      return canvas.toDataURL("image/webp", 0.82).split(",")[1];
    });
  }, { steps, width, height });
  for (const [index, frame] of frames.entries()) {
    const file = steps[index].name + ".webp";
    const bytes = Buffer.from(frame, "base64");
    await writeFile(new URL(file, output), bytes);
    console.log(file, bytes.length, "bytes");
  }
} finally {
  await browser?.close();
  await server.close();
}

import * as THREE from "three";
import { strings } from "../strings";
import type { Highlight } from "./highlights";
import type { Player } from "../ui/sceneAssets";

// Upload one transparent plate per shot. Compositing on the GPU avoids
// copying the full WebGL drawing buffer to a second canvas every frame.
export function titles(width: number, height: number, winner: Player | null, moves: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.generateMipmaps = false;
  map.minFilter = THREE.LinearFilter;
  const material = new THREE.MeshBasicMaterial({
    map, transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
  });
  const plate = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  camera.position.z = 1;
  const paper = "#f8f6ee";
  const center = width / 2;
  ctx.textAlign = "center";

  function shade(edge: "opening" | "top" | "bottom"): void {
    const bottom = edge === "bottom";
    const end = edge === "opening" ? 770 : height * (bottom ? 0.64 : 0.36);
    const gradient = ctx.createLinearGradient(0, bottom ? height : 0, 0, end);
    if (edge === "opening") {
      gradient.addColorStop(0, "rgba(7, 31, 51, .84)");
      gradient.addColorStop(0.5, "rgba(7, 31, 51, .64)");
      gradient.addColorStop(1, "rgba(7, 31, 51, 0)");
    } else {
      // Hold the darker part of the gradient through the gold label
      // so it stays legible when a white roof passes behind it.
      gradient.addColorStop(0, "rgba(8, 30, 44, .84)");
      gradient.addColorStop(0.5, "rgba(8, 30, 44, .78)");
      gradient.addColorStop(0.66, "rgba(8, 30, 44, .71)");
      gradient.addColorStop(0.92, "rgba(8, 30, 44, .06)");
      gradient.addColorStop(1, "rgba(8, 30, 44, 0)");
    }
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);
  }

  function text(value: string, y: number, size: number, serif = false, tracking = 0, color = paper): void {
    const font = (px: number) => serif ? `500 ${px}px Newsreader, Georgia, serif` : `600 ${px}px "DM Sans", sans-serif`;
    ctx.font = font(size);
    ctx.letterSpacing = `${tracking}px`;
    const fit = (width - 144) / ctx.measureText(value).width;
    if (fit < 1) ctx.font = font(Math.floor(size * fit));
    ctx.fillStyle = color;
    ctx.fillText(value, center, y);
  }

  function kicker(value: string, y: number): void {
    const size = 34;
    text(value, y, size, false, 0.14 * size, "#ffd98a");
  }

  type Title = "opening" | Highlight | "result";
  let previous: Title | undefined;
  function draw(renderer: THREE.WebGLRenderer, title: Title, opacity: number): void {
    if (opacity <= 0) return;
    if (title !== previous) {
      ctx.clearRect(0, 0, width, height);
      ctx.save();
      if (title !== "opening") {
        shade("bottom");
        if (title === "result") shade("top");
        ctx.shadowColor = "rgba(3, 16, 25, .75)";
        ctx.shadowBlur = 8;
        ctx.shadowOffsetY = 3;
      }
      if (title === "opening") {
        shade("opening");
        text("AlphaSantorini", 323, 114, true, -5);
        text(`${strings.sides.one}   ·   ${strings.sides.two}`.toUpperCase(), 398, 31, false, 5);
      } else if (title === "result") {
        text(winner ? strings.wins(winner) : strings.draw, 350, 148, true, -5);
        kicker(strings.moveCount(moves).toUpperCase(), 428);
        text("AlphaSantorini", 1549, 87, true, -4);
        text("truizlop.github.io/AlphaSantorini", 1615, 37);
      } else {
        kicker(strings.moveNumber(title.move).toUpperCase(), 1487);
        text(title.caption, 1588, 78, true, -2);
      }
      ctx.restore();
      map.needsUpdate = true;
      previous = title;
    }
    material.opacity = opacity;
    renderer.autoClear = false;
    renderer.render(plate, camera);
    renderer.autoClear = true;
  }
  function dispose(): void {
    plate.geometry.dispose();
    map.dispose();
    material.dispose();
    canvas.width = canvas.height = 0;
  }
  return { draw, dispose };
}

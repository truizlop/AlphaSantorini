import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import type { StateSummary } from "../engine/wasmBridge";
import { BOARD_SIZE } from "../game/actions";
import { TILE_TOP } from "./island";
import { bakeColors, paint, randomSequence } from "./materials";
import { createSantoriniWorkerModel } from "./workerModel";

export type Player = StateSummary["turn"];
export type Worker = StateSummary["workers"][number];
export const PLAYER_COLOR = { one: 0x065ed6, two: 0xe4391c };
export const LEVEL_HEIGHT = 0.348;
export const WIDTH = [0.976, 0.92, 0.775, 0.635];
export const support = (height: number) => TILE_TOP + Math.min(height, 3) * LEVEL_HEIGHT;
export const position = (index: number, height: number) =>
  new THREE.Vector3(index % BOARD_SIZE - 2, support(height), Math.floor(index / BOARD_SIZE) - 2);
export const workerKey = (worker: Pick<Worker, "player" | "id">) => worker.player + "-" + worker.id;

const palette = {
  WhiteStucco: 0xfffcf4,
  Limestone: 0xf5ebd6,
  Cobalt: 0x0363ba,
  CobaltRib: 0x2373c1,
  DarkBasalt: 0x10243a,
  TerracottaBrick: 0xbb6848,
};

function fallbackPart(level: number): THREE.BufferGeometry {
  const block = new THREE.Group();
  const white = new THREE.MeshStandardMaterial({ color: palette.WhiteStucco });
  if (level === 3) {
    block.add(new THREE.Mesh(new THREE.SphereGeometry(0.289, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: palette.Cobalt })));
  } else {
    const size = WIDTH[level + 1];
    block.add(new THREE.Mesh(new RoundedBoxGeometry(size - 0.11, 0.28, size - 0.11, 2, 0.025), white));
    const ledge = new THREE.Mesh(new RoundedBoxGeometry(size, 0.038, size, 1, 0.013), white);
    ledge.position.y = 0.131;
    block.add(ledge);
    const door = new THREE.Mesh(new THREE.BoxGeometry(0.143, 0.198, 0.024),
      new THREE.MeshStandardMaterial({ color: palette.Cobalt }));
    door.position.set(0, -0.035, (size - 0.11) / 2);
    block.add(door);
  }
  return bakeColors(block);
}

// Painted joinery sits inside the kit's arched recesses and on either side
// of the upper windows. It gets baked into the same draw as the whitewash.
function joinery(part: THREE.Object3D, level: number): void {
  const wood = new THREE.BoxGeometry();
  const add = (color: number, x: number, y: number, z: number, w: number, h: number, d = 0.008) => {
    const piece = new THREE.Mesh(wood, new THREE.MeshBasicMaterial({ color }));
    piece.position.set(x, y, z);
    piece.scale.set(w, h, d);
    part.add(piece);
  };
  const front = [0.34, 0.275, 0.215][level];
  if (level < 2) {
    const x = level === 0 ? 0 : -0.105;
    const y = level === 0 ? -0.043 : -0.019;
    for (const sign of [-1, 1]) {
      const width = level === 0 ? 0.069 : 0.052;
      add(0x0869b2, x + sign * width * 0.53, y, front + 0.016, width, level === 0 ? 0.103 : 0.066);
      add(0xe4aa51, x + sign * 0.012, y, front + 0.023, 0.01, 0.012);
    }
    add(0x3598cf, x, 0.01, front + 0.016, level === 0 ? 0.144 : 0.104, 0.009);
  }
  const windows = [[], [0.135], [-0.105, 0.105]][level];
  for (const x of windows) {
    add(0x77b5d8, x, 0.015, front + 0.015, 0.008, 0.094);
    for (const sign of [-1, 1]) {
      add(sign < 0 ? 0x065097 : 0x0974bd, x + sign * (level === 1 ? 0.073 : 0.062),
        0.015, front + 0.011, 0.032, 0.108, 0.015);
    }
  }
}

async function towerKit(): Promise<THREE.BufferGeometry[]> {
  const url = `${import.meta.env.BASE_URL}assets/models/santorini-kit.glb`;
  try {
    const { scene } = await new GLTFLoader().loadAsync(url);
    return ["Level1", "Level2", "Level3", "Dome"].map((name, i) => {
      const part = scene.getObjectByName(name);
      if (!part) return fallbackPart(i);
      if (i === 3) {
        return bakeColors(part, { ...palette, Cobalt: 0x0349b4, CobaltRib: 0x1465c7 });
      }
      joinery(part, i);
      return bakeColors(part, palette);
    });
  } catch (error) {
    console.warn("Using simplified towers. The architecture kit could not load.", error);
    return [0, 1, 2, 3].map(fallbackPart);
  }
}

// A single atlas holds the wall finish and the three roof terraces. The
// number of glazed tiles on each rim gives the height from any orbit angle.
function limestone(stucco: THREE.Texture): THREE.CanvasTexture {
  const random = randomSequence(318);
  return paint(512, ctx => {
    for (let tier = 0; tier <= 3; tier++) {
      ctx.setTransform(1, 0, 0, 1, (tier % 2) * 256, Math.floor(tier / 2) * 256);
      ctx.drawImage(stucco.image, 0, 0);
      if (!tier) continue;
      ctx.translate(128, 128);
      ctx.beginPath();
      ctx.roundRect(-103, -103, 206, 206, 10);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#b4a4898a";
      ctx.stroke();
      ctx.fillStyle = "#d9d4bf56";
      ctx.fill();
      for (let side = 0; side < 4; side++) {
        for (let i = 0; i < tier; i++) {
          ctx.fillStyle = "#1c6999";
          ctx.fillRect((i - (tier - 1) / 2) * 21 - 8, 102, 16, 13);
        }
        for (let i = 0; i < 36; i++) {
          ctx.fillStyle = "rgba(133,105,73,.25)";
          ctx.fillRect(random() * 248 - 124, 101 + random() * 20, random() * 6, 1 + random() * 3);
        }
        ctx.rotate(Math.PI / 2);
      }
    }
  });
}

function decorateRoof(geometry: THREE.BufferGeometry, level: number): void {
  const { position, color, normal, uv } = geometry.attributes;
  const width = WIDTH[level + 1] / 1.02;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i);
    const y = position.getY(i);
    const z = position.getZ(i);
    // Warm occlusion at the foot and below the projecting cornice. Preserve
    // both support planes, including the flat landing on the final tier.
    const bottom = THREE.MathUtils.smoothstep(y, -0.15, -0.07);
    const eave = THREE.MathUtils.smoothstep(y, 0.052, 0.119);
    const tint = 1 - 0.31 * (1 - bottom) - (y < 0.127 ? eave * 0.35 : 0);
    color.setXYZ(i, color.getX(i) * tint, color.getY(i) * tint, color.getZ(i) * tint);
    // Choose the atlas cell per triangle so the bevel never interpolates
    // between unrelated finishes. bakeColors emits non-indexed triangles.
    const start = i - i % 3;
    const roof = position.getY(start) > 0.149 && position.getY(start + 1) > 0.149 &&
      position.getY(start + 2) > 0.149;
    const tile = roof ? level + 1 : 0;
    const u = Math.abs(normal.getX(i)) > 0.7 ? z : x;
    const v = Math.abs(normal.getY(i)) > 0.7 ? z : -y;
    uv.setXY(i, (tile % 2 + 0.5 + u * 0.98 / width) / 2,
      1 - (Math.floor(tile / 2) + 0.5 + v * 0.98 / (width - 0.04)) / 2);
  }
  geometry.translate(0, 0.15, 0).scale(1.02, LEVEL_HEIGHT / 0.3, 1.02);
}

export class Towers extends THREE.Group {
  private batches: THREE.InstancedMesh[];
  private heights: number[] = [];
  private transform = new THREE.Object3D();
  readonly previews: THREE.Mesh[];

  static async create(stucco: THREE.Texture): Promise<Towers> {
    return new Towers(await towerKit(), stucco);
  }

  private constructor(geometry: THREE.BufferGeometry[], stucco: THREE.Texture) {
    super();
    const stone = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.85, map: limestone(stucco), roughnessMap: stucco,
      bumpMap: stucco, bumpScale: 0.058,
    });
    const ceramic = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.32, metalness: 0.045, roughnessMap: stucco,
    });
    this.batches = geometry.map((part, level) => {
      if (level < 3) decorateRoof(part, level);
      else part.scale(1.12, 1.09, 1.12);
      const mesh = new THREE.InstancedMesh(part, level === 3 ? ceramic : stone, BOARD_SIZE ** 2);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.count = 0;
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.add(mesh);
      return mesh;
    });
    // Keep depth writes on the preview. Otherwise the white drum inside a
    // dome, drawn last in the kit, washes out its blue outer surface.
    const preview = new THREE.MeshStandardMaterial({
      color: 0xffcd61, vertexColors: true, transparent: true, opacity: 0.64, roughness: 0.8,
    });
    const domePreview = ceramic.clone();
    domePreview.transparent = true;
    domePreview.opacity = 0.72;
    this.previews = geometry.map((part, level) => {
      const ghost = new THREE.Mesh(part, level === 3 ? domePreview : preview);
      ghost.visible = false;
      ghost.renderOrder = 4;
      this.add(ghost);
      return ghost;
    });
  }

  private place(object: THREE.Object3D, index: number, level: number, lift: number, scale = 1): void {
    const x = index % BOARD_SIZE - 2;
    const z = Math.floor(index / BOARD_SIZE) - 2;
    object.position.set(x, support(level) + lift, z);
    object.scale.setScalar(scale);
    object.rotation.y = Math.abs(x) > Math.abs(z) && x > 0 ? Math.PI / 2 : 0;
    object.updateMatrix();
  }

  update(heights: number[]): void {
    if (heights === this.heights) return;
    this.heights = heights;
    this.batches.forEach((batch, level) => {
      batch.count = 0;
      heights.forEach((height, index) => {
        if (height <= level) return;
        this.place(this.transform, index, level, 0);
        batch.setMatrixAt(batch.count++, this.transform.matrix);
      });
      batch.instanceMatrix.needsUpdate = true;
    });
  }

  drop(index: number, lift: number, scale = 1): void {
    const level = this.heights[index] - 1;
    const batch = this.batches[level];
    let slot = 0;
    for (let i = 0; i < index; i++) if (this.heights[i] > level) slot++;
    this.place(this.transform, index, level, lift, scale);
    batch.setMatrixAt(slot, this.transform.matrix);
    batch.instanceMatrix.needsUpdate = true;
  }

  preview(index: number | null): void {
    this.previews.forEach(mesh => { mesh.visible = false; });
    if (index === null) return;
    const level = this.heights[index];
    const mesh = this.previews[level];
    if (!mesh) return;
    this.place(mesh, index, level, 0.016);
    mesh.visible = true;
  }
}

export function createPawn(player: Player, id: Worker["id"]): THREE.Mesh {
  const figure = createSantoriniWorkerModel({ player, workerId: id });
  figure.scale.setScalar(1.14);
  figure.position.y = 0.059;
  figure.rotation.y = id === "one" ? 0.43 : 0.12;
  const model = new THREE.Group();
  model.add(figure);
  const base = [
    [0.253, 0.249, 0.024, 0.012, player === "one" ? 0x09366f : 0x842817],
    [0.257, 0.257, 0.012, 0.029, 0xffedb5],
    [0.228, 0.256, 0.029, 0.046, PLAYER_COLOR[player]],
  ];
  base.forEach(([top, bottom, height, y, color]) => {
    const plinth = new THREE.Mesh(new THREE.CylinderGeometry(top, bottom, height, 40),
      new THREE.MeshStandardMaterial({ color }));
    plinth.position.y = y;
    model.add(plinth);
  });
  const mesh = new THREE.Mesh(bakeColors(model), new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.69, metalness: 0.015,
  }));
  mesh.name = workerKey({ player, id });
  mesh.visible = false;
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

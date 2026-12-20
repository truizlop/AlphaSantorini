import * as THREE from "three";
import { BOARD_SIZE } from "../game/actions";
import type { StateSummary } from "../engine/wasmBridge";
import { paint } from "./materials";
import { type Player, position, WIDTH } from "./sceneAssets";

export type Target = "place" | "select" | "move" | "build" | "win";
export interface BoardView {
  summary: StateSummary;
  targets: Map<number, Target>;
  selected: number | null;
  last: Array<{ player: Player; to: number; build: number | null }>;
  winner: number | null;
}

type Mark = Target | "taken" | "base" | "selected" | "focus" | "reject" | "winner" | "one" | "two";

function artwork(mark: Mark): THREE.Texture {
  const size = 256;
  return paint(size, (ctx) => {
    ctx.translate(128, 128);
    ctx.lineJoin = ctx.lineCap = "round";
    const line = (stroke: string, width: number) => {
      ctx.lineWidth = width;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    };
    const circle = (r: number) => {
      ctx.beginPath();
      ctx.arc(0, 0, r, 0, Math.PI * 2);
    };
    const fill = (color: string) => {
      ctx.fillStyle = color;
      ctx.fill();
    };
    const square = (r: number) => {
      ctx.beginPath();
      ctx.roundRect(-r, -r, 2 * r, 2 * r, 14);
    };

    if (mark === "base") {
      const shade = ctx.createRadialGradient(0, 0, 53, 0, 0, 126);
      shade.addColorStop(0, "rgba(36,15,4,.72)");
      shade.addColorStop(0.55, "rgba(36,15,4,.24)");
      shade.addColorStop(1, "rgba(36,15,4,0)");
      ctx.fillStyle = shade;
      ctx.fillRect(-128, -128, 256, 256);
    } else if (mark === "taken") {
      ctx.shadowColor = "rgba(35,24,7,.82)";
      ctx.shadowBlur = 20;
      square(101);
      fill("rgba(51,32,14,.62)");
    } else if (mark === "place") {
      circle(10);
      fill("rgba(255,253,213,.73)");
      line("rgba(68,96,44,.53)", 2);
    } else if (mark === "one" || mark === "two") {
      // Both players can build on the same roof on consecutive turns.
      // Keep each pair of corners visible even when the squares coincide.
      if (mark === "two") ctx.rotate(Math.PI / 2);
      for (let i = 0; i < 2; i++) {
        ctx.beginPath();
        ctx.moveTo(-109, -53);
        ctx.lineTo(-109, -101);
        ctx.quadraticCurveTo(-109, -109, -101, -109);
        ctx.lineTo(-53, -109);
        line("#fff9df", 18);
        line(mark === "one" ? "#0051bc" : "#c42a12", 11);
        ctx.rotate(Math.PI);
      }
    } else if (mark === "select" || mark === "selected" || mark === "winner") {
      circle(97);
      line(mark === "winner" ? "#805217" : "#143447", 16);
      if (mark === "select") ctx.setLineDash([35, 16]);
      line(mark === "select" ? "#ffffec" : "#ffda53", 10);
    } else if (mark === "focus" || mark === "reject") {
      square(114);
      line(mark === "focus" ? "#153d58" : "#94220d", 14);
      line(mark === "focus" ? "#fffac1" : "#ff9366", 7);
      fill(mark === "focus" ? "rgba(255,251,210,.17)" : "rgba(196,42,18,.36)");
      if (mark === "reject") {
        ctx.beginPath();
        ctx.moveTo(-26, -26);
        ctx.lineTo(26, 26);
        ctx.moveTo(-26, 26);
        ctx.lineTo(26, -26);
        line("#fffce3", 11);
      }
    } else {
      const color = mark === "move" ? "#0064b9" : "#ab5205";
      square(114);
      fill(mark === "move" ? "rgba(26,169,231,.34)" : "rgba(255,172,18,.44)");
      line(color, 9);
      line("#fffef1", 4);
      circle(37);
      fill(color);
      line("#ffffed", 6);
      if (mark === "move") {
        circle(13);
        fill("#fcffff");
      } else {
        ctx.beginPath();
        ctx.moveTo(0, -18);
        ctx.lineTo(0, 18);
        if (mark === "win") {
          ctx.moveTo(-17, -1);
          ctx.lineTo(0, -18);
          ctx.lineTo(17, -1);
        } else {
          ctx.moveTo(-18, 0);
          ctx.lineTo(18, 0);
        }
        line("#ffffed", 9);
      }
    }
  });
}

export class Markers extends THREE.Group {
  private marks = new Map<Mark, THREE.InstancedMesh>();
  private transform = new THREE.Object3D();

  constructor() {
    super();
    const shape = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    const order: Mark[] = ["taken", "base", "one", "two", "place", "select", "selected",
      "move", "build", "win", "winner", "focus", "reject"];
    order.forEach((mark, i) => {
      const material = new THREE.MeshBasicMaterial({
        map: artwork(mark), transparent: true, depthWrite: false, toneMapped: false,
      });
      const mesh = new THREE.InstancedMesh(shape, material, BOARD_SIZE ** 2);
      mesh.frustumCulled = false;
      mesh.count = 0;
      mesh.renderOrder = 10 + i;
      this.marks.set(mark, mesh);
      this.add(mesh);
    });
  }

  update(view: BoardView, focus: number | null, invalid: number | null): void {
    this.marks.forEach(batch => { batch.count = 0; });
    const { boardHeights, workers } = view.summary;
    const show = (mark: Mark, index: number, size?: number, level = boardHeights[index]) => {
      const mesh = this.marks.get(mark)!;
      this.transform.position.copy(position(index, level));
      this.transform.position.y += 0.006;
      this.transform.scale.setScalar(size ?? WIDTH[Math.min(3, level)]);
      this.transform.updateMatrix();
      mesh.setMatrixAt(mesh.count++, this.transform.matrix);
      mesh.instanceMatrix.needsUpdate = true;
    };
    boardHeights.forEach((height, index) => {
      if (height) show("taken", index, 1.083, 0);
    });
    for (const worker of workers) {
      show("base", worker.row * BOARD_SIZE + worker.col, 0.81);
    }
    for (const { player, to, build } of view.last) {
      show(player, to);
      if (build !== null) show(player, build);
    }
    view.targets.forEach((mark, index) => {
      if (index !== view.selected && (index !== focus || mark === "select")) {
        show(mark, index, mark === "select" ? 0.82 : undefined);
      }
    });
    if (view.selected !== null) show("selected", view.selected, 0.85);
    if (view.winner !== null) show("winner", view.winner, 0.80);
    if (focus !== null) show("focus", focus);
    if (invalid !== null) show("reject", invalid);
  }
}

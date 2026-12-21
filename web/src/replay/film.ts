import * as THREE from "three";
import type { StateSummary } from "../engine/wasmBridge";
import { BOARD_SIZE } from "../game/actions";
import { strings } from "../strings";
import { buildLift, createBoardWorld, hopPawn, placePawn } from "../ui/boardWorld";
import { position, workerKey, type Player } from "../ui/sceneAssets";
import { direct, frame } from "./camera";
import { highlights, type ReplayTurn } from "./highlights";
import { titles } from "./titles";

export const FPS = 30;
const WIDTH = 1080;
const HEIGHT = 1920;
const OPENING = 108;
const HIGHLIGHT = 76;
const FINISH = 114;
const RESULT = 96;
const { smoothstep, clamp, lerp } = THREE.MathUtils;

export type Film = {
  canvas: HTMLCanvasElement;
  frames: number;
  draw: (index: number) => string;
};

export async function renderFilm(history: ReplayTurn[], winner: Player | null, signal: AbortSignal,
  encode: (film: Film) => Promise<Blob>): Promise<Blob> {
  const shots = highlights(history).map(direct);
  const last = shots[shots.length - 1];
  const opening = history.filter(turn => turn.from === null);
  const frames = OPENING + (shots.length - 1) * HIGHLIGHT + FINISH + RESULT;
  const camera = new THREE.PerspectiveCamera(31, WIDTH / HEIGHT, 0.1, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  const canvas = renderer.domElement;
  let world: ReturnType<typeof createBoardWorld> | undefined;
  let overlay: ReturnType<typeof titles> | undefined;
  try {
    renderer.setSize(WIDTH, HEIGHT, false);
    world = createBoardWorld(renderer);
    const { pawns, sun, scene, water } = world;
    sun.shadow.mapSize.set(1024, 1024);
    const [towers] = await Promise.all([
      world.towers,
      document.fonts.load("500 78px Newsreader"),
      document.fonts.load('600 37px "DM Sans"'),
    ]);
    signal.throwIfAborted();
    const captions = overlay = titles(WIDTH, HEIGHT, winner, last.move);
    const center = new THREE.Vector3();
    let staticShadows: StateSummary | undefined;
    const draw = (index: number) => {
      if (renderer.getContext().isContextLost()) throw new Error("The replay lost its WebGL context.");
      water(index / FPS);
      pawns.forEach(pawn => { pawn.visible = false; });
      if (index < OPENING) {
        staticShadows = undefined;
        renderer.shadowMap.needsUpdate = true;
        const t = index / OPENING;
        const ease = 1 - (1 - t) ** 1.65;
        frame(camera, center, lerp(10, 6.95, ease), lerp(0.52, 0.12, ease), lerp(0.68, 1, ease));
        towers.update(opening[0].before.boardHeights);
        opening.forEach(({ after, to }, i) => {
          const progress = (index - 23 - i * 18) / 15;
          if (progress <= 0) return;
          const worker = after.workers.find(w => w.row * BOARD_SIZE + w.col === to)!;
          const pawn = pawns.get(workerKey(worker))!;
          pawn.visible = true;
          placePawn(pawn, position(to, 0), Math.min(1, progress));
          pawn.scale.multiplyScalar(smoothstep(progress, 0, 0.29));
        });
        renderer.render(scene, camera);
        captions.draw(renderer, "opening", smoothstep(index, 0, 13) * smoothstep(OPENING - index, 0, 11));
        return strings.renderingOpening;
      }

      const cut = Math.min(shots.length - 1, Math.floor((index - OPENING) / HIGHLIGHT));
      const shot = shots[cut];
      const { turn, start, end, last: final } = shot;
      const { after, before, build, to } = turn;
      const local = index - OPENING - cut * HIGHLIGHT;
      const duration = final ? FINISH : HIGHLIGHT;
      const t = local / duration;
      shot.place(camera, local / (final ? FINISH + RESULT : HIGHLIGHT));
      // Spend more frames on the last part of the hop and the dome landing.
      const hop = clamp((t - 0.1) / (final ? 0.46 : 0.4), 0, 1);
      const drop = clamp((t - (final ? 0.59 : 0.54)) / (turn.height === 4 ? 0.34 : 0.28), 0, 1);
      for (const worker of after.workers) {
        const cell = worker.row * BOARD_SIZE + worker.col;
        const pawn = pawns.get(workerKey(worker))!;
        pawn.visible = true;
        pawn.scale.setScalar(1);
        if (cell === to) hopPawn(pawn, start, end, 1 - (1 - hop) ** (final ? 1.65 : 1.35));
        else pawn.position.copy(position(cell, after.boardHeights[cell]));
      }
      towers.update(drop > 0 ? after.boardHeights : before.boardHeights);
      if (drop > 0) towers.drop(build, buildLift(1 - (1 - drop) ** 1.18), smoothstep(drop, 0, 0.24));
      // Camera and water keep moving through the holds, but the sun and
      // all shadow casters are stationary once a build settles.
      const still = hop === 0 ? before : drop === 1 ? after : undefined;
      renderer.shadowMap.needsUpdate = !still || still !== staticShadows;
      staticShadows = still;
      renderer.render(scene, camera);
      if (local >= duration) {
        captions.draw(renderer, "result", smoothstep(local - duration, 0, 15));
        return strings.renderingResult;
      }
      captions.draw(renderer, shot, smoothstep(local, 0, 8) * smoothstep(duration - local, 0, 8));
      return strings.renderingHighlight(cut + 1, shots.length);
    };
    return await encode({ canvas, frames, draw });
  } finally {
    overlay?.dispose();
    world?.sun.shadow.dispose();
    world?.environment.dispose();
    // Nothing in the off-screen context is shared with the live renderer.
    // Drop the context as well as Three's caches on success, error or abort.
    renderer.dispose();
    renderer.forceContextLoss();
    canvas.width = canvas.height = 0;
  }
}

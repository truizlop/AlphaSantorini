import * as THREE from "three";
import { BOARD_SIZE } from "../game/actions";
import { position, support } from "../ui/sceneAssets";
import type { Highlight } from "./highlights";

const { smoothstep, lerp } = THREE.MathUtils;

// Width of the shot on the focal plane, in board squares.
export function frame(camera: THREE.PerspectiveCamera, target: THREE.Vector3, width: number, yaw: number, pitch: number) {
  const distance = width / (2 * camera.aspect * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  camera.position.setFromSphericalCoords(distance, Math.PI / 2 - pitch, yaw).add(target);
  camera.lookAt(target);
}

// Test sight lines from the worker and the new roof back towards the lens.
// Prefer a low three-quarter view, raising the lens on crowded boards.
function angle({ turn, last }: Highlight, arc: number, start: THREE.Vector3, end: THREE.Vector3, roof: THREE.Vector3) {
  const { after } = turn;
  const obstacles = after.boardHeights.map((height, index) => {
    const pawn = after.workers.some(w => w.row * BOARD_SIZE + w.col === index);
    const top = support(height) + (height === 4 ? 0.39 : pawn ? 0.84 : 0);
    return { point: position(index, height), top, radius: pawn && !height ? 0.3 : 0.5 };
  });
  const preferred = last ? 0.45 - arc / 2 : arc > 0 ? -0.5 : 0.67;
  for (const extra of [0, 0.18, 0.36, 0.54]) {
    for (const yaw of [preferred, -0.53, 0.77, 0.12, 1.16, -1.08]) {
      const pitch = (last ? 0.47 : 0.63) + extra;
      const clear = (focus: THREE.Vector3, bearing: number, tilt: number) => obstacles.every(({ point, top, radius }) => {
        const x = point.x - focus.x;
        const z = point.z - focus.z;
        const depth = x * Math.sin(bearing) + z * Math.cos(bearing);
        const offset = Math.abs(x * Math.cos(bearing) - z * Math.sin(bearing));
        return depth <= 0 || offset > radius + 0.18 || focus.y + 0.22 + (depth - radius) * Math.tan(tilt) > top;
      });
      if (clear(start, yaw - arc / 2, pitch + 0.18) && clear(end, yaw + arc / 2, pitch) &&
          clear(roof, yaw, pitch + 0.08)) return { yaw, pitch };
    }
  }
  return { yaw: preferred, pitch: 1.15 };
}

export function direct(shot: Highlight, order: number) {
  const { turn, last } = shot;
  const { before, from, to, build } = turn;
  const start = position(from, before.boardHeights[from]);
  const end = position(to, before.boardHeights[to]);
  const roof = position(build, turn.height);
  const arc = (order % 2 ? 1 : -1) * (last ? 0.56 : 0.32);
  const { yaw, pitch } = angle(shot, arc, start, end, roof);
  const first = start.clone().lerp(end, 0.3);
  const summit = end.clone();
  summit.y += 0.33;
  const second = end.clone().lerp(roof, 0.38);
  first.y += 0.37;
  second.y += 0.24;
  if (last && before.boardHeights[to] === 3) second.copy(summit);
  const target = new THREE.Vector3();
  const wide = order % 3 === 0;
  return {
    ...shot, start, end,
    place(camera: THREE.PerspectiveCamera, t: number) {
      const travel = 0.55 * t + 0.45 * smoothstep(t, 0, 1);
      target.lerpVectors(first, second, smoothstep(t, 0.08, last ? 0.4 : 0.64));
      if (last) target.lerp(summit, smoothstep(t, 0.46, 0.75));
      const width = last ? 4.1 - 2.35 * (1 - (1 - t) ** 2.2) : lerp(wide ? 5.2 : 4.2, wide ? 3.8 : 3.1, travel);
      frame(camera, target, width, yaw + (travel - 0.5) * arc,
        lerp(Math.min(1.25, pitch + (last ? 0.36 : 0.2)), pitch, travel));
    },
  };
}

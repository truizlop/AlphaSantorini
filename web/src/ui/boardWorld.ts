import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { createIsland } from "./island";
import { surfaceTexture } from "./materials";
import { createPawn, Towers } from "./sceneAssets";
import { createSea, WATER_Y } from "./sea";

// Each renderer owns its environment, materials and animation state. Both
// the interactive board and the film use this set, without sharing a clock.
export function createBoardWorld(renderer: THREE.WebGLRenderer) {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.96;
  renderer.setClearColor(0x196588);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const environment = pmrem.fromScene(room, 0.03);
  scene.environment = environment.texture;
  scene.environmentIntensity = 0.21;
  room.dispose();
  pmrem.dispose();
  const sky = new THREE.HemisphereLight(0xd8efff, 0xffc895, 0.95);
  const bounce = new THREE.DirectionalLight(0x9acfef, 0.55);
  bounce.position.set(1, 3, -6);
  const sun = new THREE.DirectionalLight(0xffedcd, 2.85);
  sun.position.set(-6.3, 8.2, 3.1);
  sun.castShadow = true;
  const shadow = sun.shadow;
  shadow.bias = -0.00014;
  shadow.normalBias = 0.009;
  Object.assign(shadow.camera, { left: -4.7, right: 4.7, top: 4.8, bottom: -4.8, near: 3, far: 18 });
  shadow.camera.updateProjectionMatrix();
  scene.add(sun, sky, bounce);

  const stucco = surfaceTexture();
  const { land, shore, boat } = createIsland(stucco);
  const sea = createSea(shore);
  scene.add(sea, land);
  const pawns = new Map<string, THREE.Mesh>();
  for (const player of ["one", "two"] as const) {
    for (const id of ["one", "two"] as const) {
      const pawn = createPawn(player, id);
      pawns.set(pawn.name, pawn);
      scene.add(pawn);
    }
  }

  function water(t: number): void {
    sea.material.uniforms.time.value = t;
    boat.position.y = WATER_Y + Math.sin(t * 1.28) * 0.011;
    boat.rotation.z = Math.sin(t * 1.55) * 0.036;
  }

  const towers = Towers.create(stucco).then(towers => {
    scene.add(towers);
    return towers;
  });
  return { scene, sun, pawns, towers, water, environment };
}

export function placePawn(mesh: THREE.Mesh, end: THREE.Vector3, t: number): void {
  mesh.position.copy(end);
  mesh.position.y += (1 - t) ** 2 * 0.54;
  mesh.scale.setScalar(1 - 0.3 * (1 - t) ** 2);
}

export function hopPawn(mesh: THREE.Mesh, start: THREE.Vector3, end: THREE.Vector3, t: number): void {
  const rise = Math.abs(start.y - end.y);
  mesh.position.lerpVectors(start, end, t * t * (3 - 2 * t));
  mesh.position.y = THREE.MathUtils.lerp(start.y, end.y, t) + 4 * t * (1 - t) * (0.25 + 0.48 * rise);
}

export function buildLift(t: number): number {
  return t < 0 ? -4 : t < 0.76
    ? 0.47 * (1 - (t / 0.76) ** 2)
    : 0.032 * Math.sin((t - 0.76) / 0.24 * Math.PI);
}

import * as THREE from "three";
import { createSantoriniWorkerModel, type SantoriniWorkerId } from "./workerModel";
import type { Player } from "./sceneAssets";

const cache = new Map<string, string>();

// A transparent still of the winning worker for the result dialog, lit like
// the island. Rendered once per figure with a short-lived WebGL context.
export function workerPortrait(player: Player, workerId: SantoriniWorkerId, width = 240, height = 280): string {
  const key = `${player}:${workerId}:${width}x${height}`;
  const hit = cache.get(key);
  if (hit) return hit;

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  try {
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;

    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xfdfbf2, 0x6d6150, 2.1));
    const sun = new THREE.DirectionalLight(0xfff0cc, 3);
    sun.position.set(2.6, 4, 4.2);
    scene.add(sun);
    const rim = new THREE.DirectionalLight(0xbfe6ff, 1.6);
    rim.position.set(-3, 2.5, -3);
    scene.add(rim);

    const worker = createSantoriniWorkerModel({ player, workerId });
    worker.rotation.y = -0.42;
    scene.add(worker);
    const box = new THREE.Box3().setFromObject(worker);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    // Fit the figure's height with a little air above the head.
    const span = size.y * 1.08 / 2;
    const aspect = width / height;
    const camera = new THREE.OrthographicCamera(-span * aspect, span * aspect, span, -span, 0.1, 50);
    camera.position.set(center.x, center.y + size.y * 0.2, center.z + 6);
    camera.lookAt(center.x, center.y + size.y * 0.03, center.z);
    renderer.render(scene, camera);
    const url = renderer.domElement.toDataURL("image/png");

    // Geometry and materials may be shared with the board; losing this
    // context frees the GPU copies without touching the main renderer's.
    cache.set(key, url);
    return url;
  } finally {
    renderer.dispose();
    renderer.forceContextLoss();
  }
}

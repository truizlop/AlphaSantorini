import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export type SantoriniAssetKit = {
  level1: THREE.Group;
  level2: THREE.Group;
  level3: THREE.Group;
  dome: THREE.Group;
  islandBase: THREE.Group;
};

const MODEL_URL = `${import.meta.env.BASE_URL}assets/models/santorini-kit.glb`;

function configureMesh(mesh: THREE.Mesh): void {
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.sharedGeometry = true;

  const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  for (const material of materials) {
    if (material instanceof THREE.MeshStandardMaterial) {
      material.userData.defaultEmissive = {
        color: material.emissive.clone(),
        intensity: material.emissiveIntensity,
      };
    }
  }

  if (mesh.material instanceof THREE.MeshStandardMaterial) {
    mesh.userData.defaultEmissive = {
      color: mesh.material.emissive.clone(),
      intensity: mesh.material.emissiveIntensity,
    };
  }
}

export function cloneTemplate(template: THREE.Object3D): THREE.Group {
  const clone = template.clone(true);
  clone.traverse((object: THREE.Object3D) => {
    if (!(object instanceof THREE.Mesh)) {
      return;
    }

    object.material = Array.isArray(object.material)
      ? object.material.map((material: THREE.Material) => material.clone())
      : object.material.clone();
    configureMesh(object);
  });

  if (clone instanceof THREE.Group) {
    return clone;
  }

  const group = new THREE.Group();
  group.name = clone.name;
  group.add(clone);
  return group;
}

export async function loadSantoriniAssetKit(): Promise<SantoriniAssetKit | null> {
  try {
    const { scene } = await new GLTFLoader().loadAsync(MODEL_URL);
    const level1 = scene.getObjectByName("Level1");
    const level2 = scene.getObjectByName("Level2");
    const level3 = scene.getObjectByName("Level3");
    const dome = scene.getObjectByName("Dome");
    const islandBase = scene.getObjectByName("IslandBase");

    if (!level1 || !level2 || !level3 || !dome || !islandBase) {
      throw new Error("Asset kit is missing required nodes");
    }

    return {
      level1: cloneTemplate(level1),
      level2: cloneTemplate(level2),
      level3: cloneTemplate(level3),
      dome: cloneTemplate(dome),
      islandBase: cloneTemplate(islandBase),
    };
  } catch {
    console.warn("Santorini asset kit unavailable; using procedural fallback.");
    return null;
  }
}

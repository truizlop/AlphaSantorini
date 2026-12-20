import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

export type SantoriniWorkerPlayer = "one" | "two";
export type SantoriniWorkerId = "one" | "two";

export interface SantoriniWorkerModelOptions {
  player: SantoriniWorkerPlayer;
  workerId: SantoriniWorkerId;
}

type WorkerMaterials = {
  team: THREE.MeshStandardMaterial;
  teamDeep: THREE.MeshStandardMaterial;
  trim: THREE.MeshStandardMaterial;
  skin: THREE.MeshStandardMaterial;
  hair: THREE.MeshStandardMaterial;
  leather: THREE.MeshStandardMaterial;
  eye: THREE.MeshStandardMaterial;
  metal: THREE.MeshStandardMaterial;
  paper: THREE.MeshStandardMaterial;
  hidden: THREE.MeshBasicMaterial;
};

type Transform = {
  position?: [number, number, number];
  rotation?: [number, number, number];
  scale?: [number, number, number];
};

const geometryCache = new Map<string, THREE.BufferGeometry>();
const instanceDummy = new THREE.Object3D();

function cachedGeometry<T extends THREE.BufferGeometry>(
  key: string,
  create: () => T
): T {
  const existing = geometryCache.get(key);
  if (existing) {
    return existing as T;
  }
  const geometry = create();
  geometry.name = "WorkerGeometry." + key;
  geometry.userData.sharedGeometry = true;
  geometryCache.set(key, geometry);
  return geometry;
}

function createMaterials(player: SantoriniWorkerPlayer): WorkerMaterials {
  const isPlayerOne = player === "one";
  const standard = (
    name: string,
    color: number,
    roughness: number,
    metalness = 0
  ): THREE.MeshStandardMaterial => {
    const material = new THREE.MeshStandardMaterial({
      color,
      roughness,
      metalness,
    });
    material.name = name;
    return material;
  };

  return {
    team: standard(
      "worker-team-cloth",
      isPlayerOne ? 0x075ed2 : 0xda381e,
      0.82
    ),
    teamDeep: standard(
      "worker-team-deep",
      isPlayerOne ? 0x082b68 : 0x862320,
      0.84
    ),
    trim: standard(
      "worker-team-trim",
      isPlayerOne ? 0xfff3d9 : 0xffcd6b,
      0.78
    ),
    skin: standard("worker-warm-skin", 0xe59a62, 0.67),
    hair: standard("worker-dark-hair", 0x2c2019, 0.68),
    leather: standard("worker-chestnut-leather", 0x60381f, 0.72),
    eye: standard("worker-glossy-eye", 0x1c1613, 0.18),
    metal: standard("worker-muted-steel", 0x90979b, 0.32, 0.75),
    paper: standard("worker-plan-paper", 0xe0c48e, 0.78),
    hidden: new THREE.MeshBasicMaterial({
      color: 0x000000,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      colorWrite: false,
    }),
  };
}

function applyTransform(object: THREE.Object3D, transform: Transform = {}): void {
  if (transform.position) {
    object.position.set(...transform.position);
  }
  if (transform.rotation) {
    object.rotation.set(...transform.rotation);
  }
  if (transform.scale) {
    object.scale.set(...transform.scale);
  }
}

function addMesh(
  parent: THREE.Object3D,
  name: string,
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  transform: Transform = {},
  castsShadow = true
): THREE.Mesh {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = name;
  mesh.castShadow = castsShadow;
  mesh.receiveShadow = false;
  mesh.userData.sharedGeometry = true;
  mesh.userData.sculptPart = name;
  applyTransform(mesh, transform);
  parent.add(mesh);
  return mesh;
}

function addInstances(
  parent: THREE.Object3D,
  name: string,
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  transforms: Transform[],
  castsShadow = true
): THREE.InstancedMesh {
  const mesh = new THREE.InstancedMesh(geometry, material, transforms.length);
  mesh.name = name;
  mesh.castShadow = castsShadow;
  mesh.receiveShadow = false;
  mesh.userData.sharedGeometry = true;
  mesh.userData.sculptPart = name;
  transforms.forEach((transform, index) => {
    instanceDummy.position.set(0, 0, 0);
    instanceDummy.rotation.set(0, 0, 0);
    instanceDummy.scale.set(1, 1, 1);
    applyTransform(instanceDummy, transform);
    instanceDummy.updateMatrix();
    mesh.setMatrixAt(index, instanceDummy.matrix);
  });
  mesh.instanceMatrix.needsUpdate = true;
  parent.add(mesh);
  return mesh;
}

function createSemanticGroup(
  name: string,
  parent: THREE.Object3D,
  position?: [number, number, number]
): THREE.Group {
  const group = new THREE.Group();
  group.name = name;
  if (position) {
    group.position.set(...position);
  }
  group.userData.sculptPart = name;
  parent.add(group);
  return group;
}

// Both the pleats and the diagonal sash follow the same cross-sections.
// The y coordinates are measured from the sole of the miniature.
const robe = [
  [0.163, 0.168], [0.166, 0.184], [0.158, 0.218], [0.141, 0.269],
  [0.14, 0.294], [0.151, 0.336], [0.146, 0.376], [0.137, 0.397],
  [0.112, 0.415], [0.074, 0.432], [0.03, 0.434],
];

function drape(profile: number[][]): THREE.LatheGeometry {
  const cloth = new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), 24);
  const points = cloth.attributes.position;
  for (let i = 0; i < points.count; i++) {
    const x = points.getX(i);
    const z = points.getZ(i);
    const y = points.getY(i);
    const fold = Math.cos(8 * Math.atan2(x, z) + y * 4);
    const radius = 1 + 0.04 * fold * (1 - THREE.MathUtils.smoothstep(y, 0.174, 0.265));
    points.setXYZ(i, x * radius, y, z * radius * 0.78);
  }
  cloth.computeVertexNormals();
  return cloth;
}

function sash(): THREE.PlaneGeometry {
  const band = new THREE.PlaneGeometry(1, 1, 2, 12);
  const points = band.attributes.position;
  for (let i = 0; i < points.count; i++) {
    const t = points.getY(i) + 0.5;
    const y = 0.19 + t * 0.227;
    const x = -0.084 + t * 0.163 + points.getX(i) * 0.049;
    const j = robe.findIndex(([, height]) => height >= y);
    const [r1, y1] = robe[j - 1];
    const [r2, y2] = robe[j];
    const radius = THREE.MathUtils.lerp(r1, r2, (y - y1) / (y2 - y1));
    const z = Math.sqrt(Math.max(0, radius * radius - x * x)) * 0.78;
    points.setXYZ(i, x, y, z + 0.008);
  }
  band.computeVertexNormals();
  return band;
}

function addSharedBody(
  visual: THREE.Group,
  materials: WorkerMaterials,
  workerId: SantoriniWorkerId
): { headPivot: THREE.Group; accessorySocket: THREE.Group } {
  const lowerBody = createSemanticGroup("LowerBody", visual);
  const torsoPivot = createSemanticGroup("TorsoPivot", visual);
  const neck = createSemanticGroup("Neck", visual, [0, 0.54, 0]);
  const headPivot = createSemanticGroup("HeadPivot", neck);
  headPivot.rotation.x = -0.22;
  const leftShoulder = createSemanticGroup(
    "Shoulder.L",
    torsoPivot,
    [-0.155, 0.365, 0]
  );
  const rightShoulder = createSemanticGroup(
    "Shoulder.R",
    torsoPivot,
    [0.155, 0.365, 0]
  );
  leftShoulder.userData.socket = "shoulder-l";
  rightShoulder.userData.socket = "shoulder-r";
  const accessorySocket = createSemanticGroup(
    "AccessorySocket",
    torsoPivot,
    [0, 0.27, 0]
  );
  accessorySocket.userData.socket = "belt-accessory";

  addMesh(torsoPivot, "Tunic", cachedGeometry("tunic", () => drape(robe)), materials.team);

  addMesh(
    torsoPivot,
    "Undershirt",
    cachedGeometry("undershirt", () => drape([
      [0.113, 0.411], [0.12, 0.416], [0.108, 0.429], [0.071, 0.442], [0.045, 0.435],
    ])),
    materials.trim
  );

  addMesh(
    torsoPivot,
    "HemBand",
    cachedGeometry("hem-band", () => drape([
      [0.001, 0.165], [0.162, 0.165], [0.168, 0.17], [0.169, 0.182], [0.163, 0.185],
    ])),
    materials.trim,
    {},
    false
  );

  addMesh(
    torsoPivot,
    "Belt",
    cachedGeometry("belt", () => drape([
      [0.14, 0.265], [0.155, 0.268], [0.155, 0.294], [0.139, 0.298],
    ])),
    materials.leather
  );

  addMesh(
    torsoPivot,
    "Sash",
    cachedGeometry("sash", sash),
    materials.trim,
    {},
    false
  );

  addMesh(
    torsoPivot,
    "BeltBuckle",
    cachedGeometry("buckle", () => new RoundedBoxGeometry(0.044, 0.036, 0.015, 1, 0.005)),
    materials.trim,
    { position: [0, 0.281, 0.124] },
    false
  );

  addInstances(
    lowerBody,
    "Legs",
    cachedGeometry(
      "leg",
      () => new THREE.CapsuleGeometry(0.037, 0.1, 4, 10)
    ),
    materials.skin,
    [
      { position: [-0.064, 0.125, 0] },
      { position: [0.064, 0.125, 0] },
    ]
  );

  addInstances(
    lowerBody,
    "SandalBands",
    cachedGeometry("sandal-band", () => new THREE.CylinderGeometry(0.039, 0.04, 0.014, 12)),
    materials.leather,
    [-1, 1].map(side => ({ position: [side * 0.064, 0.099, 0] }))
  );

  addInstances(
    lowerBody,
    "Feet",
    cachedGeometry("foot", () => new THREE.SphereGeometry(1, 10, 7)),
    materials.leather,
    [
      { position: [-0.072, 0.035, 0.025], scale: [0.072, 0.035, 0.105] },
      { position: [0.072, 0.035, 0.025], scale: [0.072, 0.035, 0.105] },
    ]
  );

  addInstances(
    lowerBody,
    "SandalCrossStraps",
    cachedGeometry("sandal-strap", () =>
      new THREE.TorusGeometry(0.06, 0.006, 4, 6, Math.PI).scale(1, 0.57, 1)
    ),
    materials.trim,
    [
      {
        position: [-0.072, 0.036, 0.058],
        rotation: [0, -0.5, 0],
      },
      {
        position: [-0.072, 0.036, 0.058],
        rotation: [0, 0.5, 0],
      },
      {
        position: [0.072, 0.036, 0.058],
        rotation: [0, -0.5, 0],
      },
      {
        position: [0.072, 0.036, 0.058],
        rotation: [0, 0.5, 0],
      },
    ],
    false
  );

  addInstances(
    torsoPivot,
    "Sleeves",
    cachedGeometry("sleeve", () => new THREE.SphereGeometry(1, 10, 6)),
    materials.team,
    [-1, 1].map((side) => ({
      position: [side * 0.149, 0.381, 0],
      scale: [0.067, 0.058, 0.068],
    }))
  );
  const armGeometry = cachedGeometry(
    "arm",
    () => new THREE.CapsuleGeometry(0.039, 0.14, 4, 8)
  );
  const handGeometry = cachedGeometry(
    "hand",
    () => new THREE.SphereGeometry(1, 9, 7)
  );
  addMesh(leftShoulder, "Arm.L", armGeometry, materials.skin, {
    position: [-0.02, -0.065, 0.006],
    rotation: [-0.12, 0, -0.16],
  });
  addMesh(rightShoulder, "Arm.R", armGeometry, materials.skin, {
    position: [0.02, -0.065, 0.016],
    rotation: [-0.34, 0, 0.16],
  });
  addMesh(
    leftShoulder,
    "Hand.L",
    handGeometry,
    materials.skin,
    { position: [-0.04, -0.16, 0.012], scale: [0.045, 0.052, 0.04] },
    false
  );
  addMesh(
    rightShoulder,
    "Hand.R",
    handGeometry,
    materials.skin,
    { position: [0.04, -0.148, 0.053], scale: [0.045, 0.05, 0.04] },
    false
  );

  addMesh(
    headPivot,
    "Head",
    cachedGeometry("head", () => new THREE.SphereGeometry(1, 20, 12)),
    materials.skin,
    { scale: [0.115, 0.135, 0.108] }
  );

  addInstances(
    headPivot,
    "Ears",
    cachedGeometry("ear", () => new THREE.SphereGeometry(1, 7, 4)),
    materials.skin,
    [-1, 1].map(side => ({ position: [side * 0.111, -0.003, 0.004], scale: [0.02, 0.025, 0.018] })),
    false
  );

  addInstances(
    headPivot,
    "Eyes",
    cachedGeometry("eye", () => new THREE.SphereGeometry(1, 8, 5)),
    materials.eye,
    [
      { position: [-0.043, 0.019, 0.098], scale: [0.014, 0.018, 0.009] },
      { position: [0.043, 0.019, 0.098], scale: [0.014, 0.018, 0.009] },
    ],
    false
  );

  addInstances(
    headPivot,
    "Brows",
    cachedGeometry("brow", () => new THREE.CapsuleGeometry(0.004, 0.027, 2, 6).rotateZ(Math.PI / 2)),
    materials.hair,
    [
      { position: [-0.043, 0.048, 0.092], rotation: [0, -0.38, 0.08] },
      { position: [0.043, 0.048, 0.092], rotation: [0, 0.38, -0.08] },
    ],
    false
  );

  addMesh(
    headPivot,
    "Nose",
    cachedGeometry("nose", () => new THREE.SphereGeometry(1, 10, 7)),
    materials.skin,
    {
      position: [0, -0.009, 0.108],
      scale: [0.013, 0.014, 0.014],
    },
    false
  );

  addMesh(
    headPivot,
    "Smile",
    cachedGeometry(
      "smile",
      () => new THREE.TubeGeometry(new THREE.CatmullRomCurve3([
        new THREE.Vector3(-0.031, -0.041, 0.099),
        new THREE.Vector3(-0.014, -0.052, 0.099),
        new THREE.Vector3(0, -0.054, 0.099),
        new THREE.Vector3(0.014, -0.052, 0.099),
        new THREE.Vector3(0.031, -0.041, 0.099),
      ]), 8, 0.0036, 4)
    ),
    materials.hair,
    {},
    false
  );

  addInstances(
    torsoPivot,
    workerId === "two" ? "RolledSleeveCuffs" : "UndershirtSleeveCuffs",
    cachedGeometry("cuff", () => new THREE.CylinderGeometry(0.053, 0.05, 0.016, 16)),
    materials.trim,
    [-1, 1].map(side => ({
      position: [side * 0.166, 0.343, 0.004], rotation: [-0.04, 0, side * 0.24],
    })),
    false
  );

  return { headPivot, accessorySocket };
}

function addBuilderDetails(
  headPivot: THREE.Group,
  accessorySocket: THREE.Group,
  materials: WorkerMaterials
): void {
  addMesh(
    headPivot,
    "ScarfCap",
    cachedGeometry(
      "scarf-cap",
      () =>
        new THREE.SphereGeometry(
          1,
          16,
          8,
          0,
          Math.PI * 2,
          0,
          Math.PI * 0.4
        )
    ),
    materials.team,
    {
      position: [0, 0.014, -0.004],
      scale: [0.126, 0.128, 0.116],
    }
  );

  addMesh(
    headPivot,
    "ScarfBand",
    cachedGeometry(
      "scarf-band",
      () => new THREE.TorusGeometry(0.108, 0.011, 6, 22)
    ),
    materials.trim,
    {
      position: [0, 0.059, -0.004],
      rotation: [Math.PI / 2, 0, 0],
      scale: [1.08, 1, 0.96],
    },
    false
  );

  addInstances(
    headPivot,
    "ScarfHairFringe",
    cachedGeometry("scarf-hair-fringe", () => new THREE.SphereGeometry(1, 8, 5)),
    materials.hair,
    [
      {
        position: [-0.053, 0.076, 0.087],
        rotation: [0.08, 0, -0.18],
        scale: [0.038, 0.027, 0.025],
      },
      {
        position: [0, 0.084, 0.091],
        rotation: [0.08, 0, 0.08],
        scale: [0.042, 0.029, 0.026],
      },
      {
        position: [0.052, 0.074, 0.087],
        rotation: [0.08, 0, 0.2],
        scale: [0.036, 0.026, 0.024],
      },
    ],
    false
  );

  addMesh(
    headPivot,
    "ScarfKnot",
    cachedGeometry("scarf-knot", () => new THREE.SphereGeometry(1, 8, 5)),
    materials.team,
    {
      position: [0.104, -0.006, -0.087],
      scale: [0.037, 0.033, 0.032],
    }
  );

  addInstances(
    headPivot,
    "ScarfTails",
    cachedGeometry("scarf-tail", () => new THREE.ConeGeometry(0.032, 0.125, 6)),
    materials.team,
    [
      {
        position: [0.092, -0.073, -0.087],
        rotation: [0.08, 0, -0.22],
        scale: [1, 1, 0.7],
      },
      {
        position: [0.132, -0.074, -0.076],
        rotation: [-0.08, 0, 0.22],
        scale: [0.82, 0.92, 0.65],
      },
    ]
  );

  addMesh(
    accessorySocket,
    "Pouch",
    cachedGeometry("pouch", () => new THREE.SphereGeometry(1, 10, 7)),
    materials.leather,
    {
      position: [0.15, -0.035, 0.045],
      scale: [0.06, 0.073, 0.035],
      rotation: [0, 0, 0.08],
    }
  );

  addMesh(
    accessorySocket,
    "PouchFlap",
    cachedGeometry("pouch-flap", () => new THREE.BoxGeometry(0.09, 0.025, 0.01)),
    materials.teamDeep,
    {
      position: [0.15, 0.005, 0.079],
      rotation: [0, 0, 0.08],
    },
    false
  );

  addMesh(
    accessorySocket,
    "TrowelHandle",
    cachedGeometry(
      "trowel-handle",
      () => new THREE.CapsuleGeometry(0.012, 0.075, 3, 6)
    ),
    materials.leather,
    {
      position: [0.198, 0.012, 0.035],
      rotation: [0, 0, -0.18],
    },
    false
  );

  addMesh(
    accessorySocket,
    "TrowelBlade",
    cachedGeometry("trowel-blade", () => {
      const shape = new THREE.Shape();
      shape.moveTo(0, -0.046);
      shape.lineTo(-0.03, 0.033);
      shape.lineTo(0.03, 0.033);
      shape.closePath();
      return new THREE.ExtrudeGeometry(shape, {
        depth: 0.006, bevelSegments: 1, bevelSize: 0.002, bevelThickness: 0.002,
      });
    }),
    materials.metal,
    {
      position: [0.185, -0.06, 0.035],
      rotation: [0, 0, -0.18],
    },
    false
  );
}

function addArchitectDetails(
  headPivot: THREE.Group,
  accessorySocket: THREE.Group,
  materials: WorkerMaterials
): void {
  addMesh(
    headPivot,
    "HairCap",
    cachedGeometry(
      "hair-cap",
      () =>
        new THREE.SphereGeometry(
          1,
          16,
          9,
          0,
          Math.PI * 2,
          0,
          Math.PI * 0.57
        )
    ),
    materials.hair,
    {
      position: [0, 0.026, -0.012],
      scale: [0.123, 0.125, 0.103],
    }
  );

  const hairClumps: Transform[] = [
    { position: [-0.077, 0.102, 0.004], scale: [0.054, 0.044, 0.045] },
    { position: [-0.028, 0.126, 0.006], scale: [0.055, 0.047, 0.046] },
    { position: [0.026, 0.128, 0.004], scale: [0.056, 0.048, 0.046] },
    { position: [0.075, 0.102, 0.001], scale: [0.054, 0.044, 0.045] },
    { position: [-0.103, 0.056, -0.01], scale: [0.043, 0.052, 0.042] },
    { position: [0.103, 0.056, -0.01], scale: [0.043, 0.052, 0.042] },
    { position: [0, 0.105, -0.079], scale: [0.062, 0.05, 0.046] },
  ];
  addInstances(
    headPivot,
    "HairClumps",
    cachedGeometry("hair-clump", () => new THREE.SphereGeometry(1, 8, 5)),
    materials.hair,
    hairClumps
  );
  addMesh(
    headPivot,
    "Headband",
    cachedGeometry("headband", () => new THREE.TorusGeometry(0.121, 0.015, 6, 24)),
    materials.team,
    { position: [0, 0.068, -0.01], rotation: [Math.PI / 2, 0, 0], scale: [1.035, 0.88, 1] }
  );

  addMesh(
    accessorySocket,
    "RolledPlan",
    cachedGeometry(
      "rolled-plan",
      () => new THREE.CylinderGeometry(0.027, 0.027, 0.19, 10)
    ),
    materials.paper,
    {
      position: [0.138, -0.046, 0.114],
      rotation: [0, 0, Math.PI / 2],
    },
    false
  );

  addInstances(
    accessorySocket,
    "PlanRolledEnds",
    cachedGeometry(
      "plan-end",
      () => new THREE.TorusGeometry(0.026, 0.006, 5, 10)
    ),
    materials.teamDeep,
    [
      {
        position: [0.044, -0.046, 0.114],
        rotation: [0, Math.PI / 2, 0],
      },
      {
        position: [0.232, -0.046, 0.114],
        rotation: [0, Math.PI / 2, 0],
      },
    ],
    false
  );
}

export function createSantoriniWorkerModel({
  player,
  workerId,
}: SantoriniWorkerModelOptions): THREE.Group {
  const materials = createMaterials(player);
  const root = new THREE.Group();
  root.name = "SantoriniWorkerRoot";

  const visual = createSemanticGroup("WorkerVisual", root);
  const { headPivot, accessorySocket } = addSharedBody(
    visual,
    materials,
    workerId
  );

  if (workerId === "one") {
    addBuilderDetails(headPivot, accessorySocket, materials);
  } else {
    addArchitectDetails(headPivot, accessorySocket, materials);
  }

  const hitProxy = addMesh(
    root,
    "WorkerHitProxy",
    cachedGeometry(
      "hit-proxy",
      () => new THREE.CylinderGeometry(0.25, 0.27, 0.72, 10)
    ),
    materials.hidden,
    { position: [0, 0.36, 0] },
    false
  );
  materials.hidden.visible = false;
  hitProxy.userData.collider = {
    type: "cylinder",
    radius: 0.27,
    height: 0.72,
    center: [0, 0.36, 0],
  };

  const variant = workerId === "one" ? "builder" : "architect";
  const partNames: string[] = [];
  root.traverse((object) => {
    if (object !== root && object.name) {
      partNames.push(object.name);
    }
  });

  const componentMap: Record<
    string,
    { object: string; instance?: number; instances?: number[]; objects?: string[] }
  > = {
    root: { object: "SantoriniWorkerRoot" },
    tunic: { object: "Tunic" },
    head: { object: "Head" },
    "arm-l": { object: "Arm.L" },
    "arm-r": { object: "Arm.R" },
    "leg-l": { object: "Legs", instance: 0 },
    "leg-r": { object: "Legs", instance: 1 },
    undershirt: { object: "Undershirt" },
    sleeves: { object: "Sleeves", instances: [0, 1] },
    ears: { object: "Ears", instances: [0, 1] },
    belt: { object: "Belt" },
    sash: { object: "Sash" },
    "hand-l": { object: "Hand.L" },
    "hand-r": { object: "Hand.R" },
    "foot-l": { object: "Feet", instance: 0 },
    "foot-r": { object: "Feet", instance: 1 },
    "sandal-l": { object: "SandalCrossStraps", instances: [0, 1] },
    "sandal-r": { object: "SandalCrossStraps", instances: [2, 3] },
    eyes: { object: "Eyes", instances: [0, 1] },
  };
  if (workerId === "one") {
    Object.assign(componentMap, {
      "scarf-a": { object: "ScarfCap" },
      "pouch-a": { object: "Pouch" },
      "trowel-a": {
        object: "TrowelHandle",
        objects: ["TrowelHandle", "TrowelBlade"],
      },
      "scarf-knot-a": { object: "ScarfKnot" },
      "scarf-tail-l": { object: "ScarfTails", instance: 0 },
      "scarf-tail-r": { object: "ScarfTails", instance: 1 },
    });
  } else {
    Object.assign(componentMap, {
      "hair-b": {
        object: "HairCap",
        objects: ["HairCap", "HairClumps", "Headband"],
      },
      "scroll-b": {
        object: "RolledPlan",
        objects: ["RolledPlan", "PlanRolledEnds"],
      },
    });
  }

  const visualSize = new THREE.Box3()
    .setFromObject(visual)
    .getSize(new THREE.Vector3());
  const measured = (value: number): number => Number(value.toFixed(3));

  root.userData.sculptRuntime = {
    schemaVersion: "2.1",
    factory: "createSantoriniWorkerModel",
    profile: "character",
    variant,
    player,
    dimensions: {
      height: measured(visualSize.y),
      footprint: [measured(visualSize.x), measured(visualSize.z)],
      pivot: "sole-plane",
      forward: "+Z",
    },
    nodes: {
      root: "SantoriniWorkerRoot",
      visual: "WorkerVisual",
      lowerBody: "LowerBody",
      torso: "TorsoPivot",
      head: "HeadPivot",
      leftShoulder: "Shoulder.L",
      rightShoulder: "Shoulder.R",
      accessory: "AccessorySocket",
    },
    sockets: {
      root: [0, 0, 0],
      head: [0, 0.54, 0],
      leftShoulder: [-0.155, 0.365, 0],
      rightShoulder: [0.155, 0.365, 0],
      beltAccessory: [0, 0.27, 0],
    },
    colliders: [
      {
        objectName: "WorkerHitProxy",
        type: "cylinder",
        radius: 0.27,
        height: 0.72,
        center: [0, 0.36, 0],
      },
    ],
    repetitionSystems: {
      hairClumps: workerId === "two" ? 7 : 0,
      sandalStraps: 4,
    },
    componentMap,
    componentIds: Object.keys(componentMap),
    parts: partNames,
  };
  root.userData.variant = variant;
  root.userData.player = player;
  root.userData.workerId = workerId;

  return root;
}

import fs from "node:fs";

const specPath = new URL("../../docs/design/santorini-worker-sculpt-spec.json", import.meta.url);
const spec = JSON.parse(fs.readFileSync(specPath, "utf8"));

const rgbaByMaterial = {
  hidden: [0, 0, 0, 0],
  skin: [205, 132, 76, 1],
  "cloth-team": [24, 95, 174, 1],
  "cloth-trim": [242, 231, 209, 1],
  hair: [44, 32, 25, 1],
  leather: [96, 56, 31, 1],
  eye: [28, 22, 19, 1],
  metal: [144, 151, 155, 1],
  paper: [224, 196, 142, 1],
};

const secondaryByMaterial = {
  hidden: [0, 0, 0, 0],
  skin: [232, 168, 111, 1],
  "cloth-team": [69, 66, 59, 1],
  "cloth-trim": [214, 163, 76, 1],
  hair: [72, 48, 34, 1],
  leather: [126, 76, 40, 1],
  eye: [245, 238, 221, 1],
  metal: [210, 215, 214, 1],
  paper: [244, 226, 186, 1],
};

const materialClassByMaterial = {
  hidden: "unknown",
  skin: "skin",
  "cloth-team": "fabric",
  "cloth-trim": "fabric",
  hair: "fabric",
  leather: "fabric",
  eye: "glass",
  metal: "metal",
  paper: "fabric",
};

const toRgba = (value) => `rgba(${value[0]}, ${value[1]}, ${value[2]}, ${value[3]})`;
const toHex = (value) => `#${value.slice(0, 3).map((channel) => channel.toString(16).padStart(2, "0")).join("")}`;
const deepClone = (value) => JSON.parse(JSON.stringify(value));

const baseMaterial = deepClone(spec.materials.find((material) => material.id === "base"));

function createMaterial(id, name, roughness, metalness = 0) {
  const color = rgbaByMaterial[id];
  const secondary = secondaryByMaterial[id];
  const material = deepClone(baseMaterial);
  material.id = id;
  material.name = name;
  material.baseColor = toHex(color);
  material.color = toHex(color);
  material.albedo = {
    dominant: toHex(color),
    secondary: [toHex(secondary)],
    samplingNotes: "Sampled from the admitted turnaround; solid color is intentional at 65–90 px game scale.",
  };
  material.colorVariation = {
    palette: [toHex(color), toHex(secondary)],
    pattern: id === "cloth-team" ? "player-palette-switch" : "subtle-part-variation",
    amplitude: id === "hidden" ? 0 : 0.04,
    heightCorrelation: 0,
  };
  material.textureResolution = 256;
  material.textureProjection = {
    mode: "procedural-object-space",
    repeat: [1, 1],
    anisotropy: 1,
    texelDensityIntent: "No photo texture; scalar PBR and geometric seams remain stable across component scale.",
  };
  material.surfaceFrequencyBands = [
    { id: "macro", frequency: 1, amplitude: 0.08, role: "team and garment color zones" },
    { id: "meso", frequency: 8, amplitude: 0.03, role: "part seams and cavity response" },
    { id: "micro", frequency: 32, amplitude: 0.01, role: "restrained highlight breakup" },
  ];
  material.roughness = {
    base: roughness,
    variation: id === "hidden" ? 0 : 0.04,
    map: "independent-procedural-scalar-field",
    localResponse: "Slightly rougher in seams and slightly smoother on raised trim.",
  };
  material.metalness = { base: metalness, variation: 0 };
  material.normal = { pattern: "none-at-game-scale", strength: 0, scale: 1, space: "tangent" };
  material.bump = { pattern: "none", amplitude: 0, scale: 1 };
  material.displacement = { pattern: "none", amplitude: 0, scale: 1, silhouetteAffects: false };
  material.ambientOcclusion = {
    cavityStrength: id === "hidden" ? 0 : 0.18,
    contactShadowBias: 0.25,
    notes: "Only part intersections, garment seams, hair roots, and sandal straps receive cavity darkening.",
  };
  material.wear = { edgeWear: 0, scratches: [], chips: [] };
  material.dirt = { amount: 0.01, cavityBias: 0.08, color: "#3a2d22" };
  material.localOverrides = id === "cloth-team"
    ? [{
        id: "worker-team-cloth",
        region: "tunic, sash, and sleeve color zones",
        change: "Player One uses cobalt/cream; Player Two uses graphite/sand-gold.",
        evidenceRefs: ["full-object"],
      }]
    : [{
        id: `${id}-seam-response`,
        region: "part overlaps and recessed seams",
        change: "roughness +0.04 and albedo value -4%",
        evidenceRefs: ["full-object"],
      }];
  material.qualityTier = id === "hidden" ? "utility" : "game-scale-stylized";
  material.notes = "Procedural scalar PBR chosen over reference projection because the final worker is a small game piece.";
  delete material.referencePbr;
  return material;
}

spec.materials = [
  createMaterial("hidden", "Hidden runtime material", 1),
  createMaterial("skin", "Warm stylized skin", 0.55),
  createMaterial("cloth-team", "Team cloth", 0.82),
  createMaterial("cloth-trim", "Cream or sand-gold cloth trim", 0.78),
  createMaterial("hair", "Dark wavy hair", 0.68),
  createMaterial("leather", "Chestnut leather", 0.72),
  createMaterial("eye", "Glossy dark eye", 0.18),
  createMaterial("metal", "Muted trowel steel", 0.32, 0.75),
  createMaterial("paper", "Warm rolled-plan paper", 0.78),
];

function attachment(parent, height, radius) {
  return {
    parentId: parent,
    parentSocket: `${parent}-socket`,
    localStart: [0, 0, 0],
    localEnd: [0, Math.max(height, 0.02), 0],
    contactType: "overlap",
    baseRadius: Math.max(radius, 0.01),
    endRadius: Math.max(radius * 0.85, 0.008),
    embedDepth: 0.012,
    overlap: 0.012,
    gapTolerance: 0.004,
    evidenceRefs: ["full-object"],
  };
}

function createComponent({
  id,
  name,
  level,
  role,
  primitive,
  parent = null,
  material = "hidden",
  position = [0, 0, 0],
  scale = [0.1, 0.1, 0.1],
  rotation = [0, 0, 0],
  localFeatures = [],
  sockets = [],
  pivotMode = "base",
}) {
  const color = rgbaByMaterial[material];
  const secondary = secondaryByMaterial[material];
  const component = {
    id,
    name,
    level,
    role,
    importance: level === "macro" ? 1 : level === "meso" ? 0.8 : 0.55,
    confidence: 0.9,
    primitive,
    topologyClass: "assembled-solid",
    topologyRationale: `${name} is a closed volumetric game-piece part with a stable semantic pivot; it is neither a flat card nor a material-only mark.`,
    geometryDescriptor: {
      topologyIntent: "rounded low-poly real-time character part",
      edgeTreatment: { type: "round", bevelRadius: 0.01, segments: 2 },
      deformationStack: [],
      uvStrategy: "generated procedural coordinates",
      normalStrategy: "smooth vertex normals",
    },
    parent,
    attachment: parent ? attachment(parent, scale[1], Math.max(scale[0], scale[2]) * 0.35) : null,
    dimensions: {
      width: scale[0],
      height: scale[1],
      depth: scale[2],
      units: "board-world-units",
      confidence: 0.9,
    },
    transform: { position, rotation, scale },
    actionProfile: {
      animationRole: parent ? "static-part" : "root",
      pivot: { mode: pivotMode, localPosition: [0, 0, 0], axis: [0, 1, 0], confidence: 0.95 },
      transformChannels: {
        translate: true,
        rotate: true,
        scale: true,
        bend: false,
        twist: false,
        detach: false,
        visibility: true,
        materialState: material === "cloth-team",
      },
      sockets: sockets.map((socket) => ({ id: socket, localPosition: [0, 0, 0], axis: [0, 1, 0] })),
      collider: {
        type: id === "root" ? "capsule" : "box",
        offset: [0, 0, 0],
        scale: id === "root" ? [0.23, 0.68, 0.23] : [1, 1, 1],
        isTrigger: false,
        notes: id === "root" ? "One compound worker picking proxy" : "Semantic part proxy metadata",
      },
      constraints: [],
      destruction: {
        breakable: false,
        fractureGroup: id,
        seamRefs: [],
        detachableFragments: [],
        breakImpulse: 0,
        debrisMaterial: material,
      },
    },
    material,
    materialLayers: [material],
    deformations: [],
    joints: [],
    seams: [],
    localFeatures,
    surfaceDetail: {
      macroRoughness: spec.materials.find((entry) => entry.id === material)?.roughness?.base ?? 0.7,
      microRoughness: 0.04,
      bumpAmplitude: 0,
      normalPattern: "none-at-game-scale",
      displacementPattern: "none",
      occlusionPattern: "part-intersection-cavity-only",
      edgeWearPattern: "none",
      notes: "Silhouette and material separation carry the detail at final board scale.",
    },
    colorMaterialRecipe: {
      dominantAlbedo: toRgba(color),
      secondaryAlbedo: toRgba(secondary),
      materialClass: materialClassByMaterial[material],
      materialClassConfidence: material === "hidden" ? 1 : 0.9,
    },
    evidenceRefs: ["full-object"],
    details: localFeatures.map((feature) => typeof feature === "string" ? feature : feature.id),
    fidelityTier: "game-scale-stylized",
  };
  return component;
}

const C = createComponent;
spec.componentTree = [
  C({ id: "root", name: "Foot-plane worker root", level: "macro", role: "root", primitive: "box", material: "hidden", scale: [1, 1, 1], sockets: ["torso-socket", "hit-proxy-socket"] }),
  C({ id: "tunic", name: "Flared tunic torso", level: "macro", role: "torso", primitive: "lathe", parent: "root", material: "cloth-team", position: [0, 0.27, 0], scale: [0.33, 0.24, 0.24], localFeatures: [{ id: "worker-a-tunic", type: "ridge" }, { id: "hem-key-band", type: "linework" }, { id: "worker-rear-continuity", type: "linework" }], sockets: ["neck-socket", "shoulder-l-socket", "shoulder-r-socket", "belt-socket"] }),
  C({ id: "head", name: "Rounded continuous head", level: "macro", role: "head", primitive: "ellipsoid", parent: "tunic", material: "skin", position: [0, 0.535, 0], scale: [0.25, 0.28, 0.23], localFeatures: [{ id: "worker-head", type: "contour" }, { id: "arched-brows", type: "contour" }, { id: "smile-groove", type: "groove" }], sockets: ["hair-socket", "face-socket"] }),
  C({ id: "arm-l", name: "Left rounded arm", level: "macro", role: "arm", primitive: "capsule", parent: "tunic", material: "skin", position: [-0.19, 0.31, 0], scale: [0.075, 0.25, 0.075], rotation: [0, 0, 8], sockets: ["hand-l-socket"] }),
  C({ id: "arm-r", name: "Right rounded arm", level: "macro", role: "arm", primitive: "capsule", parent: "tunic", material: "skin", position: [0.19, 0.31, 0], scale: [0.075, 0.25, 0.075], rotation: [0, 0, -8], sockets: ["hand-r-socket"] }),
  C({ id: "leg-l", name: "Left short leg", level: "macro", role: "leg", primitive: "capsule", parent: "root", material: "skin", position: [-0.075, 0.115, 0], scale: [0.07, 0.16, 0.075], sockets: ["foot-l-socket"] }),
  C({ id: "leg-r", name: "Right short leg", level: "macro", role: "leg", primitive: "capsule", parent: "root", material: "skin", position: [0.075, 0.115, 0], scale: [0.07, 0.16, 0.075], sockets: ["foot-r-socket"] }),
  C({ id: "undershirt", name: "Cream undershirt and sleeves", level: "meso", role: "garment", primitive: "lathe", parent: "tunic", material: "cloth-trim", position: [0, 0.36, 0], scale: [0.27, 0.12, 0.21], localFeatures: [{ id: "sleeve-cuffs", type: "ridge" }] }),
  C({ id: "belt", name: "Leather belt and buckle", level: "meso", role: "garment", primitive: "torus", parent: "tunic", material: "leather", position: [0, 0.27, 0], scale: [0.34, 0.035, 0.25], localFeatures: [{ id: "belt-buckle", type: "fastener" }], sockets: ["belt-accessory-l", "belt-accessory-r"] }),
  C({ id: "sash", name: "Diagonal team sash", level: "meso", role: "garment", primitive: "tube", parent: "tunic", material: "cloth-trim", position: [0, 0.36, 0.12], scale: [0.03, 0.27, 0.02], rotation: [0, 0, -32], localFeatures: [{ id: "sash-border", type: "seam" }] }),
  C({ id: "hand-l", name: "Left simplified hand", level: "meso", role: "hand", primitive: "ellipsoid", parent: "arm-l", material: "skin", position: [-0.205, 0.19, 0], scale: [0.075, 0.085, 0.065] }),
  C({ id: "hand-r", name: "Right simplified hand", level: "meso", role: "hand", primitive: "ellipsoid", parent: "arm-r", material: "skin", position: [0.205, 0.19, 0], scale: [0.075, 0.085, 0.065] }),
  C({ id: "foot-l", name: "Left broad foot", level: "meso", role: "foot", primitive: "ellipsoid", parent: "leg-l", material: "skin", position: [-0.075, 0.045, 0.035], scale: [0.13, 0.07, 0.18] }),
  C({ id: "foot-r", name: "Right broad foot", level: "meso", role: "foot", primitive: "ellipsoid", parent: "leg-r", material: "skin", position: [0.075, 0.045, 0.035], scale: [0.13, 0.07, 0.18] }),
  C({ id: "sandal-l", name: "Left strapped sandal", level: "meso", role: "footwear", primitive: "box", parent: "foot-l", material: "leather", position: [-0.075, 0.02, 0.045], scale: [0.15, 0.035, 0.2], localFeatures: [{ id: "worker-sandals", type: "ridge" }, { id: "cross-straps", type: "ridge" }] }),
  C({ id: "sandal-r", name: "Right strapped sandal", level: "meso", role: "footwear", primitive: "box", parent: "foot-r", material: "leather", position: [0.075, 0.02, 0.045], scale: [0.15, 0.035, 0.2], localFeatures: [{ id: "cross-straps-r", type: "ridge" }] }),
  C({ id: "eyes", name: "Paired convex eyes", level: "meso", role: "face", primitive: "sphere", parent: "head", material: "eye", position: [0, 0.545, 0.115], scale: [0.12, 0.055, 0.025], localFeatures: [{ id: "eye-cornea-gloss", type: "gloss" }] }),
  C({ id: "scarf-a", name: "Worker A scarf cap", level: "meso", role: "headwear", primitive: "ellipsoid", parent: "head", material: "cloth-trim", position: [0, 0.64, -0.015], scale: [0.27, 0.16, 0.24], localFeatures: [{ id: "worker-a-headscarf", type: "contour" }, { id: "rear-knot-tails", type: "contour" }] }),
  C({ id: "hair-b", name: "Worker B volumetric hair crown", level: "meso", role: "hair", primitive: "ellipsoid", parent: "head", material: "hair", position: [0, 0.645, -0.015], scale: [0.27, 0.17, 0.24], localFeatures: [{ id: "worker-b-hair", type: "ridge" }, { id: "wavy-lock-cluster", type: "ridge" }] }),
  C({ id: "pouch-a", name: "Worker A leather pouch", level: "meso", role: "accessory", primitive: "box", parent: "belt", material: "leather", position: [0.16, 0.245, 0.02], scale: [0.09, 0.11, 0.055], localFeatures: [{ id: "worker-a-belt-accessories", type: "contour" }, { id: "flap-seam", type: "seam" }] }),
  C({ id: "trowel-a", name: "Worker A masonry trowel", level: "micro", role: "accessory", primitive: "extrude", parent: "pouch-a", material: "metal", position: [0.2, 0.2, 0.02], scale: [0.055, 0.14, 0.018], localFeatures: [{ id: "trowel-blade-bevel", type: "bevel" }] }),
  C({ id: "scroll-b", name: "Worker B rolled plan", level: "meso", role: "accessory", primitive: "cylinder", parent: "belt", material: "paper", position: [0.16, 0.24, 0.02], scale: [0.055, 0.16, 0.055], localFeatures: [{ id: "worker-b-belt-accessories", type: "ridge" }, { id: "rolled-end", type: "ridge" }] }),
  C({ id: "scarf-knot-a", name: "Worker A rear scarf knot", level: "micro", role: "headwear-detail", primitive: "sphere", parent: "scarf-a", material: "cloth-trim", position: [0, 0.59, -0.135], scale: [0.07, 0.065, 0.06] }),
  C({ id: "scarf-tail-l", name: "Worker A left scarf tail", level: "micro", role: "headwear-detail", primitive: "capsule", parent: "scarf-knot-a", material: "cloth-trim", position: [-0.045, 0.52, -0.13], scale: [0.035, 0.13, 0.025], rotation: [0, 0, 24] }),
  C({ id: "scarf-tail-r", name: "Worker A right scarf tail", level: "micro", role: "headwear-detail", primitive: "capsule", parent: "scarf-knot-a", material: "cloth-trim", position: [0.045, 0.515, -0.13], scale: [0.035, 0.14, 0.025], rotation: [0, 0, -18] }),
];

const componentIds = spec.componentTree.map((component) => component.id);
spec.repetitionSystems = [
  {
    id: "worker-b-hair-clumps",
    componentRef: "hair-b",
    primitive: "ellipsoid",
    count: 7,
    distribution: "deterministic crown arc with front, side, and rear coverage",
    seed: 23,
    evidenceRefs: ["full-object"],
  },
  {
    id: "sandal-strap-pairs",
    componentRefs: ["sandal-l", "sandal-r"],
    primitive: "torus-segment",
    count: 4,
    distribution: "two cross-straps per foot",
    seed: 1,
    evidenceRefs: ["full-object"],
  },
];

const pass = (id, goal, acceptance) => ({ id, goal, componentRefs: componentIds, acceptance });
spec.buildPasses = [
  pass("blockout", "Lock the 0.68-unit, 2.4-HU silhouette and 0.46-unit footprint.", ["Head, tunic, arms, legs, and feet read as a compact miniature without materials."]),
  pass("proportion-lock", "Lock head, crown-to-hip, and hip-to-floor ratios.", ["Front and profile ratios agree with the turnaround within the accepted stylized tolerance."]),
  pass("structural-pass", "Build named pivots, limb overlaps, headwear, footwear, and belt accessory sockets.", ["No floating joints or accessories; every part has a stable parent and semantic name."]),
  pass("feature-placement", "Place face, scarf, hair clumps, sash, trowel, and scroll.", ["A and B remain distinguishable in front, profile, and rear views at game scale."]),
  pass("material-pass", "Apply independent team palettes and scalar PBR response.", ["Team color covers at least 35% of the visible silhouette and remains readable after board rotation."]),
  pass("lighting-pass", "Verify the figures under the game's Mediterranean key, fill, rim, ACES exposure, and contact shadows.", ["Skin, cloth, hair, leather, eye, and metal responses remain distinct without emissive fill."]),
  pass("interaction-pass", "Expose root, head, shoulder, belt, accessory, and picking metadata.", ["Selection ring stays visible; picking uses one stable proxy; whole-root move/build animations remain compatible."]),
  pass("optimization-pass", "Protect 60 fps and shared immutable geometry ownership.", ["Each worker remains below 6k triangles and 28 visible parts before renderer batching."]),
];

spec.featureReviewTargets = [
  { id: "anatomy-proportion", name: "2.4-HU miniature proportions", tier: "critical", passIds: ["blockout", "proportion-lock"], minimumScore: 0.78, mustPass: true, componentRefs: ["root", "tunic", "head"], evidenceRefs: ["full-object"] },
  { id: "pose-silhouette", name: "Neutral compact stance", tier: "critical", passIds: ["blockout", "proportion-lock"], minimumScore: 0.76, mustPass: true, componentRefs: ["arm-l", "arm-r", "leg-l", "leg-r"], evidenceRefs: ["full-object"] },
  { id: "face-landmark-placement", name: "Readable face and eye line", tier: "critical", passIds: ["feature-placement"], minimumScore: 0.72, mustPass: true, componentRefs: ["head", "eyes"], evidenceRefs: ["full-object"] },
  { id: "worker-a-headscarf-tool", name: "Worker A scarf and trowel identity", tier: "critical", passIds: ["feature-placement"], minimumScore: 0.75, mustPass: true, componentRefs: ["scarf-a", "pouch-a", "trowel-a"], evidenceRefs: ["full-object"] },
  { id: "worker-b-hair-scroll", name: "Worker B hair and scroll identity", tier: "critical", passIds: ["feature-placement"], minimumScore: 0.75, mustPass: true, componentRefs: ["hair-b", "scroll-b"], evidenceRefs: ["full-object"] },
  { id: "outfit-and-palette", name: "Independent archetype and team palette", tier: "important", passIds: ["material-pass"], minimumScore: 0.75, mustPass: false, componentRefs: ["tunic", "sash", "undershirt"], evidenceRefs: ["full-object"] },
  { id: "game-scale-readability", name: "Board-scale readability", tier: "important", passIds: ["material-pass", "interaction-pass"], minimumScore: 0.72, mustPass: false, componentRefs: ["root", "head", "tunic"], evidenceRefs: ["full-object"] },
  { id: "attachment-integrity", name: "No detached limbs or accessories", tier: "important", passIds: ["structural-pass"], minimumScore: 0.8, mustPass: false, componentRefs: ["arm-l", "arm-r", "scarf-tail-l", "scarf-tail-r", "trowel-a", "scroll-b"], evidenceRefs: ["full-object"] },
];

spec.preSpecAssessment.objectClass.primaryType = "paired-stylized-cycladic-game-workers";
spec.preSpecAssessment.objectClass.formLanguage = ["organic", "character-like", "sculptural", "fabric-like", "rounded"];
spec.preSpecAssessment.objectClass.motionPotential = ["whole-object-transform", "pivot-articulated"];
spec.preSpecAssessment.objectClass.materialFamilies = ["skin", "cloth", "hair", "leather", "painted-metal"];
spec.preSpecAssessment.complexity.scores = {
  silhouetteComplexity: 2,
  componentCount: 3,
  hierarchyDepth: 2,
  repetitionDensity: 1,
  materialLayerCount: 2,
  localDetailDensity: 2,
  occlusionRisk: 2,
  actionReadinessNeed: 2,
};
spec.preSpecAssessment.complexity.estimatedCounts = {
  macroComponents: 7,
  mesoComponents: 13,
  microFeatureGroups: 12,
  materialLayers: 9,
  repetitionSystems: 2,
};
spec.preSpecAssessment.specDepthDecision.needsRepetitionSystems = true;
spec.preSpecAssessment.specDepthDecision.needsMaterialLocalOverrides = true;
spec.preSpecAssessment.specDepthDecision.needsMultipleReviewViews = true;
spec.preSpecAssessment.specDepthDecision.needsActionReadyHierarchy = true;
spec.preSpecAssessment.unknownsToResolveBeforeImplementation = [];
spec.preSpecAssessment.anatomy.styleHeads = 2.4;
spec.preSpecAssessment.anatomy.proportions = { headUnit: 0.417, torso: 1.58, legs: 0.82, shoulderWidth: 1.02, hipWidth: 0.76 };
spec.preSpecAssessment.anatomy.faceLandmarks = { eyeLine: 0.5, eyeSpacing: 0.25, noseBase: 0.67, mouthLine: 0.81, hairline: 0.12 };

const validDetailKinds = {
  "a-headscarf-silhouette": "contour",
  "a-diagonal-sash": "ridge",
  "a-tool-pouch-trowel": "bevel",
  "face-eye-brow-group": "contour",
  "team-palette-zones": "linework",
  "sandal-strap-group": "ridge",
  "b-wavy-hair-crown": "ridge",
  "b-belt-scroll": "ridge",
  "rear-coverage-and-trim": "linework",
};
for (const detail of spec.preSpecAssessment.detailInventory.details) {
  detail.kind = validDetailKinds[detail.id];
}

spec.qualityContract.minimumSpecDepth = {
  macroComponents: 6,
  mesoComponents: 12,
  microFeatureGroups: 10,
  materialLayers: 8,
  repetitionSystems: 2,
  reviewViewpoints: 5,
};
spec.qualityContract.definitionOfDone = [
  "Each team receives one scarfed mason and one wavy-haired architect; archetype geometry and player palette are independent.",
  "Both workers stay within a 0.46-unit footprint and 0.68-unit height with their root on the foot plane.",
  "Worker A reads by scarf, sash, pouch, and trowel; Worker B reads by wavy crown, cuffs, and scroll.",
  "Cobalt/cream versus graphite/sand-gold remains readable from front, profile, rear, desktop board, and mobile board views.",
  "Named parts, sockets, collider, and selection-safe visual group are exposed through sculptRuntime.",
];

spec.lookDevTargets.qualityPriority = "game-scale-stylized";
spec.lookDevTargets.materialPass.minimumTextureResolution = 256;
spec.lookDevTargets.materialPass.preferredTextureResolution = 256;
spec.lookDevTargets.materialPass.referencePbrExtraction.requiredWhenSourceImagePresent = false;
spec.lookDevTargets.materialPass.referencePbrExtraction.acceptedLimitation = "The admitted reference is a generated flat-color design sheet; projected/baked photo maps are intentionally excluded at final board scale.";
spec.lookDevTargets.screenshotReview = [
  "Inspect archetype silhouette and team color at the actual 65–90 px board scale.",
  "Inspect front, profile, rear, rotated-board, and mobile views for attachment and readability.",
  "Confirm scalar roughness differences survive the game's Mediterranean key/fill/rim lighting.",
];

spec.lightingFromPhoto = [
  "Warm Mediterranean key light from upper right, soft PCF contact shadow, intensity matched to the existing board sun.",
  "Cool sky fill from upper left separates dark hair and charcoal cloth without emissive materials.",
  "Warm rim/environment cue outlines scarf tails and hair clumps; ACES filmic tone mapping at exposure 1.08 preserves skin and cream trim.",
  "Board contact shadow and ambient-occlusion response ground sandals on tile/building support planes.",
];

spec.performanceBudget = {
  qualityPriority: "game-scale-stylized",
  targetTriangles: 6000,
  maxDrawCalls: 28,
  textureSize: 256,
  fpsTarget: 60,
  optimizationPolicy: "Share immutable geometries, clone per-instance materials, and keep micro detail only when it changes silhouette or color at board scale.",
};

spec.viewEvidence[0].observations = [
  "Front/three-quarter/profile/rear views establish scarf and hair silhouettes.",
  "Two palette rows establish geometry-independent player colors.",
  "Neutral stance and broad feet establish a foot-plane root and compact tile footprint.",
];
spec.viewEvidence[0].confidence = 0.94;

spec.assumptions = [
  "The design sheet is a stylized art direction reference, not a real-person likeness target.",
  "Garment interiors, sole undersides, and individual fingers are resolved as closed simplified game-piece geometry.",
  "Whole-root motion is the shipped animation path; semantic pivots preserve later articulation without a skinned mesh in this task.",
];
spec.risks = [
  "Fine face and accessory detail may alias below 65 px; remove dark-noise details rather than enlarging the footprint.",
  "Headwear and hair must not intercept gameplay raycasts; picking uses one scene-owned proxy.",
  "Team palette must never be inferred from worker archetype; both archetypes support both players.",
];

spec.proceduralStrategy = [
  "Author a plain Three.js factory with a foot-plane root, named semantic pivot groups, lathed tunic, rounded capsules/ellipsoids, volumetric scarf and hair, and attached belt accessories.",
  "Cache immutable primitive geometry and clone instance materials so scene hover/selection state never mutates another worker.",
  "Expose nodes, sockets, collider metadata, archetype, and palette through root.userData.sculptRuntime.",
];

delete spec.rig;

fs.writeFileSync(specPath, `${JSON.stringify(spec, null, 2)}\n`);

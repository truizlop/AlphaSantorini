import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { BOARD_SIZE } from "../game/actions";
import { bakeColors, Instances, paint, randomSequence, surfaceTexture } from "./materials";
import { WATER_Y, type Shoreline } from "./sea";

export const TILE_TOP = 0.1;
const HALF_PI = Math.PI / 2;
const QUAY_X = -0.82;
const STONE = [0xe8cba1, 0xf6dfbd, 0xe7d2ab, 0xffe6c6];

function sidePoint(side: number, along: number, out: number): THREE.Vector2 {
  const theta = side * HALF_PI;
  return new THREE.Vector2(
    along * Math.cos(theta) + out * Math.sin(theta),
    out * Math.cos(theta) - along * Math.sin(theta),
  );
}

function cliffs(shore: Shoreline, plaster: THREE.Texture): THREE.Mesh {
  const random = randomSequence(214);
  const positions: number[] = [];
  const colors: number[] = [];
  const uv: number[] = [];
  const strata = [0xedd5ae, 0xc49974, 0xb4805e, 0x8e6655, 0x645056, 0x54454b, 0x443b40];
  const layers = [0, -0.07, -0.16, -0.31, -0.39, -0.63, -0.75, -1.08];
  const ledges = [0, 0.025, -0.035, -0.03, 0.04, 0.08, 0.14, 0.24];
  const sections: THREE.Vector3[][] = [];
  for (let side = 0; side < 4; side++) {
    for (let i = 0; i <= 20; i++) {
      const along = (i / 20 - 0.5) * 5.32 + (random() - 0.5) * 0.115;
      const atSteps = side === 0 && Math.abs(along - QUAY_X) < 0.48;
      const radius = atSteps ? 2.77 : 2.91 + random() * 0.18 + Math.sin(i * 0.9 + side) * 0.055;
      const slope = (random() - 0.5) * 0.23;
      const section = layers.map((y, layer) => {
        const d = (layer + 1) / layers.length;
        const p = sidePoint(side, along + d * slope + random() * 0.045,
          radius + ledges[layer] + (random() - 0.5) * d * 0.2);
        return new THREE.Vector3(p.x, y + Math.min(d, 1 + y) * slope * 0.42 - random() * 0.038, p.y);
      });
      const base = section[6].clone().lerp(section[7], 0.23);
      shore.outline.push(new THREE.Vector2(base.x, base.z));
      sections.push(section);
    }
  }

  const triangle = (a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, color: THREE.Color) => {
    for (const p of [a, b, c]) {
      positions.push(p.x, p.y, p.z);
      uv.push((p.x + p.z) * 0.91, p.y * 1.4);
      const shade = THREE.MathUtils.smoothstep(p.y, WATER_Y, -0.22);
      colors.push(color.r * (0.53 + 0.47 * shade), color.g * (0.67 + 0.33 * shade), color.b);
    }
  };
  const center = new THREE.Vector3(0, -0.07, 0);
  sections.forEach((section, index) => {
    const next = sections[(index + 1) % sections.length];
    triangle(center, section[0], next[0], new THREE.Color(0xe4c89e));
    const shade = 0.8 + random() * 0.32;
    strata.forEach((tone, i) => {
      const color = new THREE.Color(tone).multiplyScalar(shade * (0.85 + random() * 0.28));
      triangle(section[i], section[i + 1], next[i], color);
      triangle(section[i + 1], next[i + 1], next[i], color.multiplyScalar(0.86 + random() * 0.23));
    });
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.96, map: plaster, bumpMap: plaster, bumpScale: 0.16,
  }));
  mesh.receiveShadow = mesh.castShadow = true;
  return mesh;
}

// Distort the shared rock once. Per-vertex shading keeps the undersides of
// the overhangs and the foliage dark even when their shadows are cached.
function coastalForm(rock: boolean): THREE.BufferGeometry {
  const shape = rock ? new THREE.DodecahedronGeometry(1) : new THREE.IcosahedronGeometry(1);
  const { position, normal } = shape.attributes;
  const colors = new Float32Array(position.count * 3);
  const vertex = new THREE.Vector3();
  const face = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    vertex.fromBufferAttribute(position, i);
    const { x, y, z } = vertex;
    const shade = THREE.MathUtils.smoothstep(y, -0.68, 0.96);
    if (rock) {
      vertex.multiplyScalar(0.94 + Math.sin(4 * x + 7 * y + 3 * z) * 0.12);
      vertex.x += 0.15 * y;
      vertex.y = Math.min(vertex.y, 0.65 + 0.12 * z);
      position.setXYZ(i, vertex.x, vertex.y, vertex.z);
    } else {
      face.fromBufferAttribute(normal, i).lerp(vertex, 0.73).normalize();
      normal.setXYZ(i, face.x, face.y, face.z);
    }
    colors.set([0.38 + 0.76 * shade, 0.46 + 0.57 * shade, 0.68 + 0.26 * shade], i * 3);
  }
  if (rock) shape.computeVertexNormals();
  shape.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return shape;
}

function planting(land: THREE.Group, shore: Shoreline, plaster: THREE.Texture): void {
  const random = randomSequence(378);
  const rocks = new Instances();
  const bushes = new Instances();
  const leaves = new Instances();
  const wood = new Instances();
  const flowers = new Instances();
  const volcanic = [0x986e59, 0x906954, 0x805a4b, 0xb39072, 0x665159, 0x745855];
  const greenery = [0x4b7936, 0x839839, 0x6a833a, 0x60833b, 0x295940, 0x5d8658];
  const pick = (palette: number[]) => palette[Math.floor(random() * palette.length)];
  const cluster = (x: number, z: number, y: number, size: number, bloom: boolean) => {
    for (let i = 0; i < 10; i++) {
      const angle = random() * Math.PI * 2;
      const r = random() * size;
      const px = x + Math.cos(angle) * r;
      const pz = z + Math.sin(angle) * r;
      const h = size * (0.27 + random() * 0.5);
      bushes.add(pick(greenery), px, y + h * 0.3, pz, h, h * 0.85, h, random() * 5);
      if (bloom && i % 2 === 0) {
        for (let j = 0; j < 5; j++) {
          const s = h * (0.19 + random() * 0.22);
          flowers.add(pick([0xcf245d, 0xf54466, 0xf75093, 0xa61050, 0xfa8478]),
            px + (random() - 0.5) * h * 1.4, y + h * (0.93 + 0.26 * random()),
            pz + (random() - 0.5) * h, s, s, s);
        }
      }
    }
  };

  for (let side = 0; side < 4; side++) {
    for (let i = 0; i < 45; i++) {
      const t = (random() - 0.5) * 5.8;
      if (side === 0 && Math.abs(t - QUAY_X) < 0.52) continue;
      const base = sidePoint(side, t, 3.02 + random() * 0.19);
      const r = 0.055 + random() ** 2 * 0.38;
      const h = r * (0.68 + random() * 0.8);
      const y = WATER_Y + random() * 0.1;
      rocks.add(pick(volcanic), base.x, y, base.y, r, h, r * 0.88, random() * 4, random() * 0.45);
      shore.rocks.push({ x: base.x, z: base.y, radius: r * 0.8 });
      if (i % 3 === 0) {
        const p = sidePoint(side, t, 2.98);
        rocks.add(pick(volcanic), p.x, -0.42, p.y, r * 1.4, r * 0.84, r * 0.97, random());
        if (r > 0.15) cluster(p.x, p.y, -0.45 + r * 0.64, r * 0.57, i % 2 === 0);
      }
    }
    for (let i = 0; i < 32; i++) {
      const t = random() * 5.64 - 2.82;
      if (side === 0 && Math.abs(t - QUAY_X) < 0.4) continue;
      const p = sidePoint(side, t, 2.79 + 0.1 * random());
      const s = 0.025 + random() * 0.065;
      rocks.add(pick(STONE), p.x, -0.005, p.y, s, s * 0.58, s * 0.76, random() * 6);
      if (i % 3 === 0) cluster(p.x, p.y, -0.016, s * 1.5, i % 5 === 0);
      if (i % 4 === 1) {
        for (let j = 0; j < 8; j++) {
          leaves.add(pick([0x477758, 0x99a945, 0x629441]), p.x, 0.025, p.y,
            0.022, 0.05 + random() * 0.095, 0.015, j * 2.4, random() * 1.25);
        }
      }
    }
  }

  const cypress = (x: number, z: number, height: number) => {
    wood.add(0x75452b, x, height * 0.19, z, 0.036, height * 0.45, 0.036);
    for (let i = 0; i < 14; i++) {
      const t = i / 14;
      const r = height * (0.16 - 0.13 * t);
      const dx = Math.cos(i * 2.4) * r * 0.32;
      const dz = Math.sin(i * 2.4) * r * 0.32;
      const color = new THREE.Color(0x1d4e34).lerp(new THREE.Color(0x66822a), t * 0.8 + random() * 0.2);
      bushes.add(color, x + dx, height * (0.31 + t * 0.6), z + dz, r, r * 1.95, r, i * 0.75);
    }
    cluster(x, z, 0, 0.135, false);
  };
  cypress(-2.78, -2.51, 0.83);
  cypress(-2.83, -2.14, 0.55);
  cypress(2.79, -2.46, 0.72);
  cypress(2.48, -2.79, 0.51);
  cypress(-2.79, 1.54, 0.62);
  for (const [x, z] of [[-2.74, 2.69], [2.78, 1.64], [2.65, -2.73], [-2.75, -1.87],
    [1.73, 2.82], [2.84, -0.81], [-1.33, 2.83]]) {
    cluster(x, z, -0.018, 0.18, true);
  }

  // Bougainvillea spilling over the cliff, clear of the coordinate strip.
  for (const [side, along] of [[0, -2.07], [0, 0.41], [0, 1.76], [1, 1.36], [1, -0.7], [3, 0.86]]) {
    const p = sidePoint(side, along, 2.94);
    cluster(p.x, p.y, 0.007, 0.155, true);
    for (let i = 0; i < 7; i++) {
      const t = along + (random() - 0.5) * 0.35;
      const length = 4 + random() * 8;
      for (let j = 0; j < length; j++) {
        const q = sidePoint(side, t + Math.sin(j * 2.5) * 0.015, 2.96 + Math.min(j, 4) * 0.041);
        const r = 0.071 - j * 0.0037;
        const y = 0.038 - Math.max(j - 2, 0) * 0.049;
        bushes.add(pick(greenery), q.x, y, q.y, r, r, r, random() * 6);
        if (random() < 0.46) {
          const bloom = sidePoint(side, t + 0.022, 2.96 + Math.min(j, 4) * 0.041 + r * 0.76);
          flowers.add(pick([0xe32a65, 0xff6a86, 0xc01862]), bloom.x, y + r * 0.48,
            bloom.y, 0.03, 0.033, 0.028);
        }
      }
    }
  }

  for (let side = 0; side < 4; side++) {
    for (let i = 0; i < 34; i++) {
      const along = random() * 5.94 - 2.97;
      if (side === 0 && Math.abs(along - QUAY_X) < 0.62) continue;
      const p = sidePoint(side, along, 3.13 + random() * 0.26);
      const r = 0.035 + random() * 0.089;
      rocks.add(pick(volcanic), p.x, WATER_Y, p.y, r, r * 0.93, r * 1.2, random() * 6);
      shore.rocks.push({ x: p.x, z: p.y, radius: r * 0.59 });
    }
  }
  const matte = new THREE.MeshStandardMaterial({ roughness: 0.92 });
  land.add(
    rocks.mesh(coastalForm(true), new THREE.MeshStandardMaterial({
      vertexColors: true, map: plaster, bumpMap: plaster, bumpScale: 0.11, roughness: 0.93,
    })),
    bushes.mesh(coastalForm(false), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.91 })),
    flowers.mesh(new THREE.IcosahedronGeometry(1), matte, false),
    leaves.mesh(new THREE.OctahedronGeometry(1), matte),
    wood.mesh(new THREE.CylinderGeometry(0.65, 1, 1, 8), matte),
  );
}

function terrace(land: THREE.Group, plaster: THREE.Texture): void {
  const blocks = new Instances();
  const trim = new Instances();
  const grass = new Instances();
  const sprigs = new Instances();
  const random = randomSequence(829);
  const stone = new THREE.MeshStandardMaterial({
    roughness: 0.88, map: plaster, bumpMap: plaster, bumpScale: 0.032,
  });
  blocks.add(0x786941, 0, -0.045, 0, 5.54, 0.123, 5.54);
  for (let side = 0; side < 4; side++) {
    const p = sidePoint(side, 0, 2.743);
    trim.add(0x2d678e, p.x, 0.053, p.y, 5.51, 0.041, 0.03, side * HALF_PI);
    for (let i = 0; i < BOARD_SIZE; i++) {
      const paver = sidePoint(side, i - 2, 2.618);
      blocks.add(STONE[(i + side * 3) % 4], paver.x, 0.035, paver.y,
        0.994, 0.11, 0.246, side * HALF_PI);
    }
    const corner = sidePoint(side, 2.62, 2.62);
    blocks.add(0xf8e2c4, corner.x, 0.04, corner.y, 0.245, 0.12, 0.245);
    trim.add(0x28688b, corner.x, 0.1, corner.y, 0.1, 0.008, 0.1, HALF_PI / 2);
    trim.add(0xffdf8c, corner.x, 0.105, corner.y, 0.05, 0.008, 0.05, HALF_PI / 2);
  }

  // The coordinate strip shares one atlas and stays fixed to the stone rim.
  const labels = paint(512, (ctx) => {
    ctx.fillStyle = "#18364a";
    ctx.font = "bold 83px Georgia, serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    [..."ABCDE54321"].forEach((letter, i) => ctx.fillText(letter, (i % 5 + 0.5) * 102.4, (Math.floor(i / 5) + 0.53) * 102.4));
  });
  const labelPositions: number[] = [];
  const labelUV: number[] = [];
  for (let side = 0; side < 4; side++) {
    for (let i = 0; i < BOARD_SIZE; i++) {
      const entry = side === 0 || side === 3 ? i : 4 - i;
      for (const [u, v] of [[0, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 0]]) {
        const p = sidePoint(side, i - 2 + (u - 0.5) * 0.254, 2.62 + (0.5 - v) * 0.254);
        labelPositions.push(p.x, 0.092, p.y);
        labelUV.push((entry + u) / 5, 1 - (side % 2 + 1 - v) / 5);
      }
    }
  }
  const letters = new THREE.BufferGeometry();
  letters.setAttribute("position", new THREE.Float32BufferAttribute(labelPositions, 3));
  letters.setAttribute("uv", new THREE.Float32BufferAttribute(labelUV, 2));
  land.add(new THREE.Mesh(letters, new THREE.MeshBasicMaterial({
    map: labels, transparent: true, depthWrite: false, toneMapped: false,
  })));

  for (let row = 0; row < BOARD_SIZE; row++) {
    for (let col = 0; col < BOARD_SIZE; col++) {
      const x = col - 2;
      const z = row - 2;
      const tone = new THREE.Color(0x7eb153).offsetHSL((random() - 0.5) * 0.027, 0, (random() - 0.5) * 0.061);
      grass.add(tone, x, TILE_TOP - 0.052, z, 1, 1, 1, Math.floor(random() * 4) * HALF_PI);
      for (let i = 0; i < 4; i++) {
        const angle = Math.floor(random() * 4);
        const t = random() * 0.83 - 0.415;
        for (let j = 0; j < 5; j++) {
          const p = sidePoint(angle, t + (random() - 0.5) * 0.073, 0.42 + random() * 0.055);
          sprigs.add(j % 2 ? 0xb3c853 : 0x6a922d, x + p.x, TILE_TOP - 0.002, z + p.y,
            0.012, 0.025 + random() * 0.045, 0.011, random() * 5, random() - 0.5);
        }
      }
    }
  }
  const turf = surfaceTexture(true);
  land.add(
    blocks.mesh(new RoundedBoxGeometry(1, 1, 1, 2, 0.065), stone),
    trim.mesh(new THREE.BoxGeometry(), stone, false),
    grass.mesh(new RoundedBoxGeometry(0.974, 0.104, 0.974, 2, 0.038),
      new THREE.MeshStandardMaterial({ map: turf, bumpMap: turf, bumpScale: 0.095, roughness: 0.93 })),
    sprigs.mesh(new THREE.ConeGeometry(1, 1, 4), stone, false),
  );
}

function harbor(land: THREE.Group): THREE.Mesh {
  const masonry = new Instances();
  const piles = new Instances();
  for (let i = 0; i < 11; i++) {
    const y = 0.076 - i * 0.078;
    const z = 2.795 + i * 0.093;
    masonry.add(STONE[i % 4], QUAY_X, y - 0.083, z, 0.45, 0.166, 0.126);
    for (const side of [-1, 1]) {
      masonry.add(0xffefd7, QUAY_X + side * 0.244, (y - 0.81) / 2, z, 0.09, y + 0.98, 0.118);
    }
  }
  for (let i = 0; i < 7; i++) {
    masonry.add(i % 2 ? 0xb87742 : 0xc2854f, QUAY_X, WATER_Y + 0.093, 3.79 + i * 0.071, 0.71, 0.058, 0.068);
  }
  for (const side of [-1, 1]) {
    for (const z of [3.8, 4.2]) {
      piles.add(0x784025, QUAY_X + side * 0.322, WATER_Y + 0.057, z, 0.033, 0.31, 0.033);
      piles.add(0xeac690, QUAY_X + side * 0.322, WATER_Y + 0.169, z, 0.034, 0.032, 0.034);
    }
  }
  const matte = new THREE.MeshStandardMaterial({ roughness: 0.8 });
  land.add(
    masonry.mesh(new RoundedBoxGeometry(1, 1, 1, 1, 0.06), matte),
    piles.mesh(new THREE.CylinderGeometry(1, 1, 1, 9), matte),
  );

  // A clinker-built skiff with a painted gunwale and three wooden thwarts.
  const boat = new THREE.Group();
  const plank = (geometry: THREE.BufferGeometry, color: number, y: number) => {
    const part = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color }));
    part.position.y = y;
    boat.add(part);
    return part;
  };
  const hull = new THREE.Shape();
  hull.moveTo(-0.109, -0.35);
  hull.bezierCurveTo(-0.21, 0.01, -0.12, 0.31, 0, 0.45);
  hull.bezierCurveTo(0.12, 0.31, 0.21, 0.01, 0.109, -0.35);
  hull.closePath();
  const form = (thickness: number) => new THREE.ExtrudeGeometry(hull, {
    depth: thickness, bevelThickness: 0.009, bevelSize: 0.008, bevelSegments: 2, curveSegments: 14,
  }).rotateX(-HALF_PI);
  plank(form(0.105), 0xf9eed2, -0.036);
  plank(form(0.027), 0x0065ad, 0.07);
  plank(form(0.01), 0x533c2a, 0.094).scale.set(0.83, 1, 0.86);
  for (const z of [-0.202, -0.012, 0.208]) {
    plank(new THREE.BoxGeometry(0.237, 0.019, 0.058), 0xe6a45e, 0.123).position.z = z;
  }
  plank(new THREE.BoxGeometry(0.013, 0.013, 0.6), 0xf3ddad, 0.137).rotation.y = -0.24;
  const skiff = new THREE.Mesh(bakeColors(boat),
    new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6 }));
  skiff.position.set(QUAY_X + 0.61, WATER_Y, 3.92);
  skiff.rotation.y = -0.21;
  skiff.castShadow = skiff.receiveShadow = true;
  land.add(skiff);
  return skiff;
}

export function createIsland(stucco: THREE.Texture) {
  const land = new THREE.Group();
  const shore: Shoreline = { outline: [], rocks: [] };
  const plaster = stucco.clone();
  plaster.wrapS = plaster.wrapT = THREE.RepeatWrapping;
  land.add(cliffs(shore, plaster));
  planting(land, shore, plaster);
  terrace(land, stucco);
  const boat = harbor(land);
  return { land, shore, boat };
}

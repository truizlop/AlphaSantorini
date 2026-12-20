import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

// Local seeds keep the same garden, stonework and waves across games.
export function randomSequence(seed: number): () => number {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

export function paint(size: number, draw: (ctx: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  draw(canvas.getContext("2d")!);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

// Tileable, smooth value noise. Each band has an independent random lattice.
export function noiseBand(size: number, grid: number, random: () => number): Float32Array {
  const lattice = Float32Array.from({ length: grid * grid }, random);
  const values = new Float32Array(size * size);
  const sample = (x: number, y: number) => lattice[(y % grid) * grid + (x % grid)];
  const smooth = (t: number) => t * t * (3 - 2 * t);
  for (let y = 0; y < size; y++) {
    const v = y * grid / size;
    const iy = Math.floor(v);
    const dy = smooth(v - iy);
    for (let x = 0; x < size; x++) {
      const u = x * grid / size;
      const ix = Math.floor(u);
      const dx = smooth(u - ix);
      values[y * size + x] = THREE.MathUtils.lerp(
        THREE.MathUtils.lerp(sample(ix, iy), sample(ix + 1, iy), dx),
        THREE.MathUtils.lerp(sample(ix, iy + 1), sample(ix + 1, iy + 1), dx),
        dy,
      );
    }
  }
  return values;
}

export function surfaceTexture(grass = false): THREE.CanvasTexture {
  const size = 256;
  const random = randomSequence(grass ? 31 : 47);
  const broad = noiseBand(size, 5, random);
  const fine = noiseBand(size, 35, random);
  const texture = paint(size, (ctx) => {
    const image = ctx.createImageData(size, size);
    for (let i = 0; i < size * size; i++) {
      const x = i % size;
      const y = Math.floor(i / size);
      const edge = Math.min(x, size - x, y, size - y) / size;
      const grain = broad[i] * 0.44 + fine[i] * 0.32 + random() * 0.24;
      const wear = 1 - THREE.MathUtils.smoothstep(edge, 0, 0.13);
      const shade = grass ? 0.78 + grain * 0.27 - wear * 0.14 : 0.9 + grain * 0.12 - 0.025 * wear;
      image.data[i * 4] = shade * 255;
      image.data[i * 4 + 1] = shade * 255;
      image.data[i * 4 + 2] = (shade - wear * 0.035) * 255;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    if (!grass) return;
    ctx.lineCap = "round";
    for (let i = 0; i < 1450; i++) {
      const x = random() * size;
      const y = random() * size;
      ctx.strokeStyle = random() > 0.45 ? "rgba(255,255,194,.72)" : "rgba(61,104,54,.36)";
      ctx.lineWidth = random() * 1.7 + 0.6;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + random() * 4 - 2, y - 1 - random() * 3);
      ctx.stroke();
    }
  });
  return texture;
}

// Collapse the kit's separate material parts, including the workers' repeated
// hair and straps, into a single draw per sculpt without losing their colors.
export function bakeColors(
  root: THREE.Object3D,
  palette: Record<string, number> = {},
): THREE.BufferGeometry {
  root.updateMatrixWorld(true);
  const parts: THREE.BufferGeometry[] = [];
  const matrix = new THREE.Matrix4();
  root.traverseVisible((object) => {
    if (!(object instanceof THREE.Mesh) || !object.material.visible) return;
    const color = new THREE.Color(palette[object.material.name] ?? object.material.color);
    const count = object instanceof THREE.InstancedMesh ? object.count : 1;
    for (let index = 0; index < count; index++) {
      const geometry = object.geometry.index ? object.geometry.toNonIndexed() : object.geometry.clone();
      if (object instanceof THREE.InstancedMesh) {
        object.getMatrixAt(index, matrix);
        geometry.applyMatrix4(matrix);
      }
      geometry.applyMatrix4(object.matrixWorld);
      const vertices = geometry.attributes.position.count;
      if (!geometry.attributes.uv) {
        geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(vertices * 2), 2));
      }
      const colors = new Float32Array(vertices * 3);
      for (let i = 0; i < vertices; i++) color.toArray(colors, i * 3);
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      parts.push(geometry);
    }
  });
  return mergeGeometries(parts);
}

export class Instances {
  private matrices: THREE.Matrix4[] = [];
  private colors: THREE.Color[] = [];
  private transform = new THREE.Object3D();

  add(color: THREE.ColorRepresentation, x: number, y: number, z: number,
      width = 1, height = 1, depth = 1, yaw = 0, tilt = 0, roll = 0): void {
    this.transform.position.set(x, y, z);
    this.transform.scale.set(width, height, depth);
    this.transform.rotation.set(tilt, yaw, roll, "YXZ");
    this.transform.updateMatrix();
    this.matrices.push(this.transform.matrix.clone());
    this.colors.push(new THREE.Color(color));
  }

  mesh(geometry: THREE.BufferGeometry, material: THREE.Material, castShadow = true): THREE.InstancedMesh {
    const mesh = new THREE.InstancedMesh(geometry, material, this.matrices.length);
    this.matrices.forEach((matrix, i) => {
      mesh.setMatrixAt(i, matrix);
      mesh.setColorAt(i, this.colors[i]);
    });
    mesh.receiveShadow = true;
    mesh.castShadow = castShadow;
    return mesh;
  }
}

import * as THREE from "three";
import { noiseBand, randomSequence } from "./materials";

export const WATER_Y = -0.84;
const SHORE_SIZE = 12;

export type Shoreline = {
  outline: THREE.Vector2[];
  rocks: { x: number; z: number; radius: number }[];
};

// Distance to dry land, including the outlying rocks. Two chamfer passes let
// foam follow the actual coast without per-fragment geometry or depth reads.
function shoreDistance({ outline, rocks }: Shoreline): THREE.DataTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  ctx.translate(size / 2, size / 2);
  ctx.scale(size / SHORE_SIZE, size / SHORE_SIZE);
  ctx.beginPath();
  outline.forEach(({ x, y }) => ctx.lineTo(x, y));
  ctx.fill();
  for (const { x, z, radius } of rocks) {
    ctx.beginPath();
    ctx.arc(x, z, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  const image = ctx.getImageData(0, 0, size, size).data;
  const d = Float32Array.from({ length: size * size }, (_, i) => image[i * 4 + 3] > 127 ? 0 : size);
  for (const step of [1, -1]) {
    const row = step * size;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const i = step === 1 ? y * size + x : (size - y - 1) * size + size - x - 1;
        d[i] = Math.min(d[i], d[i - step] + 1, d[i - row] + 1,
          d[i - row - 1] + Math.SQRT2, d[i - row + 1] + Math.SQRT2);
      }
    }
  }
  const data = Uint8Array.from(d, distance => Math.min(255, distance * SHORE_SIZE / size * 100));
  const map = new THREE.DataTexture(data, size, size, THREE.RedFormat);
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

function swell(): THREE.DataTexture {
  const size = 256;
  const random = randomSequence(77);
  const a = noiseBand(size, 8, random);
  const b = noiseBand(size, 17, random);
  const c = noiseBand(size, 37, random);
  const d = noiseBand(size, 78, random);
  const pixels = new Uint8Array(size * size * 4);
  for (let i = 0; i < a.length; i++) {
    pixels[i * 4] = a[i] * 134 + b[i] * 72 + c[i] * 36 + d[i] * 13;
    pixels[i * 4 + 1] = b[i] * 160 + c[i] * 70 + d[i] * 25;
    pixels[i * 4 + 2] = c[i] * 160 + d[i] * 95;
    pixels[i * 4 + 3] = 255;
  }
  const map = new THREE.DataTexture(pixels, size, size);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

export function createSea(shore: Shoreline) {
  const material = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      shore: { value: shoreDistance(shore) },
      swell: { value: swell() },
      shoreSize: { value: SHORE_SIZE },
    },
    vertexShader: `
      varying vec2 sea;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.);
        sea = world.xz;
        gl_Position = projectionMatrix * viewMatrix * world;
      }
    `,
    fragmentShader: `
      uniform float time;
      uniform float shoreSize;
      uniform sampler2D shore;
      uniform sampler2D swell;
      varying vec2 sea;

      float depth(vec2 p) {
        return texture2D(shore, .5 + p / shoreSize).r * 2.55;
      }

      void main() {
        vec2 drift = time * vec2(.003, -.005);
        vec3 broad = texture2D(swell, sea * .083 + drift).rgb;
        vec2 p = sea + .17 * (broad.rg - .5);
        vec3 a = texture2D(swell, p * vec2(.16,.29) + drift * 2.).rgb;
        vec3 b = texture2D(swell, p * vec2(.21,.57) - drift * 1.65 + .16 * a.r).rgb;
        float ripples = .55 * a.g + .45 * b.g;
        float distanceToLand = depth(p) + .09 * (ripples - .5);
        float shallows = 1. - smoothstep(.06, 1.95, distanceToLand + .8 * (broad.r - .5));
        float sun = clamp(.55 - .052 * sea.x - .075 * sea.y + .28 * (broad.r - .5), 0., 1.);
        vec3 deep = mix(vec3(.002,.067,.209), vec3(.013,.29,.45), sun);
        vec3 color = mix(deep, vec3(.052,.65,.6), .8 * shallows);
        color *= .77 + .25 * broad.g + .21 * ripples;
        float caustic = 1. - smoothstep(.0,.071,abs(a.g + .5*b.g - .75));
        color += caustic * shallows * vec3(.025,.052,.045);
        float glint = smoothstep(.72,.85,.66*b.b + .21*b.g + .13*a.b);
        color += vec3(.9,.96,1.) * glint * (.085 + .67 * pow(sun, 3.));
        float foam = 1. - smoothstep(.022,.18,distanceToLand + .21 * (b.b-.5));
        float crest = abs(distanceToLand - .22 - .055 * sin(time * 1.1 + 6. * a.r));
        foam += (1. - smoothstep(.003,.052,crest)) * smoothstep(.43,.68,a.g);
        color = mix(color, vec3(.77,.96,.96), clamp(foam * (.24 + .92*b.b),0.,1.));
        gl_FragColor = vec4(color, 1.);
        #include <colorspace_fragment>
      }
    `,
  });
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(100, 100), material);
  sea.rotation.x = -Math.PI / 2;
  sea.position.y = WATER_Y;
  sea.renderOrder = 2;
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(10, 10),
    new THREE.ShadowMaterial({ color: 0x07374d, opacity: 0.44, depthWrite: false }));
  shadow.receiveShadow = true;
  shadow.position.z = 0.001;
  sea.add(shadow);
  return sea;
}

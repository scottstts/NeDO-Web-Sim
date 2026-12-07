/**
 * Procedural woven-fabric textures and TSL node materials for Atelier Nocturne.
 *
 * Every fabric is generated in code from a thread-level weave simulation:
 * - a tileable weave height field (plain / twill / satin) with per-thread slub variation,
 * - a tangent-space normal map derived from that height field,
 * - a data map (R = thread-gap occlusion, G = roughness, B = warp-visibility mask),
 * - a print map (stripes / ticking / slub streaks) sampled in a rotated "bias" frame.
 *
 * Mesh UVs are authored in metres, so thread and print scales are physical.
 */

import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cos,
  float,
  fract,
  frontFacing,
  mix,
  normalMap,
  select,
  sin,
  smoothstep,
  step,
  texture,
  uniform,
  uv,
  vec2,
} from 'three/tsl';

export type FabricId = 'silk' | 'cotton' | 'denim' | 'canvas';

type WeaveKind = 'plain' | 'twill' | 'satin' | 'basket';

interface FabricSpec {
  readonly label: string;
  readonly note: string;
  readonly weave: WeaveKind;
  /** Threads per texture tile edge. */
  readonly threads: number;
  /** Physical thread pitch in metres (stylised ~2x for legibility at studio distance). */
  readonly pitch: number;
  readonly warp: string;
  readonly weft: string;
  readonly lining: string;
  readonly topstitch: string;
  readonly roughLo: number;
  readonly roughHi: number;
  readonly liningRough: number;
  readonly sheen: number;
  readonly sheenColor: string;
  readonly sheenRough: number;
  readonly normalScale: number;
  /** Print period in metres along the stripe-normal axis. */
  readonly printPeriod: number;
  /** Bias angle of the print relative to the warp (radians). */
  readonly printAngle: number;
  readonly drawPrint: (ctx: CanvasRenderingContext2D, size: number) => void;
}

const TAU = Math.PI * 2;

function hash1(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function fillStripe(ctx: CanvasRenderingContext2D, size: number, x0: number, w: number, color: string): void {
  ctx.fillStyle = color;
  const px = (x0 % 1) * size;
  const pw = Math.max(1, w * size);
  ctx.fillRect(px, 0, pw, size);
  if (px + pw > size) ctx.fillRect(px - size, 0, pw, size);
}

export const FABRICS: Record<FabricId, FabricSpec> = {
  silk: {
    label: 'Silk',
    note: 'Bordeaux charmeuse · satin jacquard',
    weave: 'satin',
    threads: 60,
    pitch: 0.00045,
    warp: '#7a1626',
    weft: '#5a0f1b',
    lining: '#d8c29b',
    topstitch: '#3e0911',
    roughLo: 0.2,
    roughHi: 0.42,
    liningRough: 0.55,
    sheen: 1.0,
    sheenColor: '#ff9a9a',
    sheenRough: 0.32,
    normalScale: 0.35,
    printPeriod: 0.028,
    printAngle: Math.PI / 6,
    drawPrint(ctx, size) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size, size);
      // Tonal satin stripe: matte band + fine float lines.
      fillStripe(ctx, size, 0.0, 0.46, '#e6dada');
      fillStripe(ctx, size, 0.52, 0.025, '#efe6e6');
      fillStripe(ctx, size, 0.6, 0.025, '#efe6e6');
    },
  },
  cotton: {
    label: 'Cotton',
    note: 'Ivory shirting · bias pinstripe',
    weave: 'plain',
    threads: 36,
    pitch: 0.0009,
    warp: '#efe7d6',
    weft: '#e6dcc8',
    lining: '#1d2a48',
    topstitch: '#24345a',
    roughLo: 0.72,
    roughHi: 0.95,
    liningRough: 0.85,
    sheen: 0.35,
    sheenColor: '#fff4e0',
    sheenRough: 0.75,
    normalScale: 0.7,
    printPeriod: 0.022,
    printAngle: Math.PI / 6,
    drawPrint(ctx, size) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size, size);
      fillStripe(ctx, size, 0.08, 0.085, '#23325a');
      fillStripe(ctx, size, 0.24, 0.03, '#9c2b2b');
      fillStripe(ctx, size, 0.62, 0.03, '#23325a');
    },
  },
  denim: {
    label: 'Denim',
    note: 'Indigo 3/1 twill · copper topstitch',
    weave: 'twill',
    threads: 30,
    pitch: 0.0012,
    warp: '#14264a',
    weft: '#8a877d',
    lining: '#9a4a2a',
    topstitch: '#d08b3a',
    roughLo: 0.78,
    roughHi: 0.98,
    liningRough: 0.9,
    sheen: 0.15,
    sheenColor: '#b9c6e8',
    sheenRough: 0.8,
    normalScale: 0.9,
    printPeriod: 0.09,
    printAngle: 0,
    drawPrint(ctx, size) {
      // Warp slub streaks: irregular ring-dyed indigo intensity along the grain.
      for (let x = 0; x < size; x++) {
        const n = hash1(Math.floor(x / 3)) * 0.6 + hash1(Math.floor(x / 11) + 50) * 0.4;
        const v = Math.round(214 + n * 41);
        ctx.fillStyle = `rgb(${v},${v},${Math.min(255, v + 6)})`;
        ctx.fillRect(x, 0, 1, size);
      }
    },
  },
  canvas: {
    label: 'Canvas',
    note: 'Ecru duck · charcoal ticking',
    weave: 'basket',
    threads: 20,
    pitch: 0.0019,
    warp: '#d4c5a3',
    weft: '#c7b690',
    lining: '#5a1a1e',
    topstitch: '#2a2622',
    roughLo: 0.8,
    roughHi: 1.0,
    liningRough: 0.9,
    sheen: 0.1,
    sheenColor: '#ffffff',
    sheenRough: 0.9,
    normalScale: 1.1,
    printPeriod: 0.05,
    printAngle: Math.PI / 6,
    drawPrint(ctx, size) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size, size);
      fillStripe(ctx, size, 0.1, 0.2, '#3a3833');
      fillStripe(ctx, size, 0.36, 0.045, '#3a3833');
      fillStripe(ctx, size, 0.46, 0.045, '#3a3833');
    },
  },
};

export const FABRIC_ORDER: readonly FabricId[] = ['silk', 'cotton', 'denim', 'canvas'];

// ── Weave height-field synthesis ───────────────────────────────────────────

interface WeaveMaps {
  normal: THREE.Texture;
  data: THREE.Texture;
}

/** Returns +1 when the warp (vertical thread) floats over the weft at cell (i, j). */
function warpUp(kind: WeaveKind, i: number, j: number): boolean {
  switch (kind) {
    case 'plain':
      return ((i + j) & 1) === 0;
    case 'basket':
      return (((i >> 1) + (j >> 1)) & 1) === 0;
    case 'twill':
      return (((i - j) % 4) + 4) % 4 !== 3; // 3/1 warp-faced twill (denim)
    case 'satin':
      return (((i * 2 - j) % 5) + 5) % 5 !== 0; // 5-harness warp-faced satin
  }
}

function buildWeave(spec: FabricSpec, size: number): WeaveMaps {
  const N = spec.threads;
  const cell = size / N;
  const height = new Float32Array(size * size);
  const warpMask = new Float32Array(size * size);
  const gap = new Float32Array(size * size);
  const slubWarp = new Float32Array(N);
  const slubWeft = new Float32Array(N);
  for (let k = 0; k < N; k++) {
    slubWarp[k] = 0.82 + 0.18 * hash1(k * 3.1 + spec.threads);
    slubWeft[k] = 0.82 + 0.18 * hash1(k * 7.7 + 19 + spec.threads);
  }

  for (let y = 0; y < size; y++) {
    const fy = y / cell;
    const j = Math.floor(fy);
    const ty = fy - j; // 0..1 inside weft thread j
    for (let x = 0; x < size; x++) {
      const fx = x / cell;
      const i = Math.floor(fx);
      const tx = fx - i;
      const up = warpUp(spec.weave, i % N, j % N);
      // Thread cross-section bumps (rounded yarns with a small gap between them).
      const warpProfile = Math.max(0, Math.sin(Math.PI * Math.min(1, Math.max(0, (tx - 0.06) / 0.88))));
      const weftProfile = Math.max(0, Math.sin(Math.PI * Math.min(1, Math.max(0, (ty - 0.06) / 0.88))));
      // Undulation along the yarn as it dives under the crossing thread.
      const warpDive = 0.5 + 0.5 * Math.cos(TAU * (ty - 0.5) * 0.5);
      const weftDive = 0.5 + 0.5 * Math.cos(TAU * (tx - 0.5) * 0.5);
      const hWarp = Math.sqrt(warpProfile) * slubWarp[i % N] * (up ? 0.75 + 0.25 * warpDive : 0.35);
      const hWeft = Math.sqrt(weftProfile) * slubWeft[j % N] * (up ? 0.35 : 0.75 + 0.25 * weftDive);
      const h = Math.max(hWarp, hWeft);
      const idx = y * size + x;
      height[idx] = h;
      warpMask[idx] = hWarp >= hWeft ? 1 : 0;
      gap[idx] = Math.min(1, h * 1.6);
    }
  }

  // Normal map via wrapped central differences.
  const nCanvas = document.createElement('canvas');
  nCanvas.width = nCanvas.height = size;
  const nCtx = nCanvas.getContext('2d')!;
  const nImg = nCtx.createImageData(size, size);
  const dCanvas = document.createElement('canvas');
  dCanvas.width = dCanvas.height = size;
  const dCtx = dCanvas.getContext('2d')!;
  const dImg = dCtx.createImageData(size, size);
  const strength = 2.4;
  for (let y = 0; y < size; y++) {
    const ym = ((y - 1 + size) % size) * size;
    const yp = ((y + 1) % size) * size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (height[y * size + xp] - height[y * size + xm]) * strength;
      const dy = (height[yp + x] - height[ym + x]) * strength;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const o = (y * size + x) * 4;
      nImg.data[o] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
      nImg.data[o + 1] = Math.round((dy * inv * 0.5 + 0.5) * 255);
      nImg.data[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      nImg.data[o + 3] = 255;
      const idx = y * size + x;
      const ao = 0.45 + 0.55 * gap[idx];
      const rough = 1 - 0.75 * height[idx];
      dImg.data[o] = Math.round(ao * 255);
      dImg.data[o + 1] = Math.round(Math.min(1, Math.max(0, rough)) * 255);
      dImg.data[o + 2] = Math.round(warpMask[idx] * 255);
      dImg.data[o + 3] = 255;
    }
  }
  nCtx.putImageData(nImg, 0, 0);
  dCtx.putImageData(dImg, 0, 0);

  const normal = new THREE.CanvasTexture(nCanvas);
  const data = new THREE.CanvasTexture(dCanvas);
  for (const t of [normal, data]) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.NoColorSpace;
    t.anisotropy = 8;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
  }
  return { normal, data };
}

function buildPrint(spec: FabricSpec, size: number): { tex: THREE.Texture; canvas: HTMLCanvasElement } {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d')!;
  spec.drawPrint(ctx, size);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return { tex, canvas: c };
}

export interface FabricTextures {
  readonly normal: THREE.Texture;
  readonly data: THREE.Texture;
  readonly print: THREE.Texture;
  readonly printCanvas: HTMLCanvasElement;
}

export function generateFabricTextures(): Record<FabricId, FabricTextures> {
  const out = {} as Record<FabricId, FabricTextures>;
  for (const id of FABRIC_ORDER) {
    const spec = FABRICS[id];
    const weave = buildWeave(spec, 256);
    const print = buildPrint(spec, 256);
    out[id] = { normal: weave.normal, data: weave.data, print: print.tex, printCanvas: print.canvas };
  }
  return out;
}

/** Small round swatch preview (data URL) for the HUD chips. */
export function swatchDataUrl(id: FabricId, textures: Record<FabricId, FabricTextures>): string {
  const spec = FABRICS[id];
  const s = 64;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = spec.warp;
  ctx.fillRect(0, 0, s, s);
  ctx.save();
  ctx.globalCompositeOperation = 'multiply';
  ctx.translate(s / 2, s / 2);
  ctx.rotate(-spec.printAngle);
  ctx.scale(0.5, 0.5);
  const pat = ctx.createPattern(textures[id].printCanvas, 'repeat');
  if (pat) {
    ctx.fillStyle = pat;
    ctx.fillRect(-s * 2, -s * 2, s * 4, s * 4);
  }
  ctx.restore();
  // Diagonal light falloff for a tactile chip.
  const g = ctx.createLinearGradient(0, 0, s, s);
  g.addColorStop(0, 'rgba(255,240,220,0.22)');
  g.addColorStop(1, 'rgba(0,0,0,0.35)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);
  return c.toDataURL();
}

const _c = new THREE.Color();
/** Writes an sRGB hex colour as linear RGB into a vec3 uniform value. */
function setLinear(out: THREE.Vector3, hex: string, scale = 1): void {
  _c.set(hex);
  out.set(_c.r * scale, _c.g * scale, _c.b * scale);
}

// ── Garment node material ──────────────────────────────────────────────────

export interface GarmentMaterialHandle {
  readonly material: THREE.MeshPhysicalNodeMaterial;
  apply(id: FabricId): void;
}

/**
 * Double-sided woven shirt material. Construction details (topstitched seams, turned hems, a
 * bound neckline) are drawn from the per-vertex `cut` attribute: metric distances to the nearest
 * seam, hem and the neckline.
 */
export function createGarmentMaterial(
  textures: Record<FabricId, FabricTextures>,
  initial: FabricId,
): GarmentMaterialHandle {
  const t0 = textures[initial];
  const normalNode = texture(t0.normal);
  const dataNode = texture(t0.data);
  const printNode = texture(t0.print);

  const uWeaveScale = uniform(1);
  const uPrintScale = uniform(1);
  const uPrintAngle = uniform(0);
  const uWarp = uniform(new THREE.Vector3());
  const uWeft = uniform(new THREE.Vector3());
  const uLining = uniform(new THREE.Vector3());
  const uStitch = uniform(new THREE.Vector3());
  const uRoughLo = uniform(0.5);
  const uRoughHi = uniform(0.9);
  const uLiningRough = uniform(0.8);
  const uSheen = uniform(new THREE.Vector3());
  const uSheenRough = uniform(0.5);
  const uNormalScale = uniform(new THREE.Vector2(1, 1));

  const uvM = uv();
  const weaveUv = uvM.mul(uWeaveScale);
  const ca = cos(uPrintAngle);
  const sa = sin(uPrintAngle);
  const printUv = vec2(uvM.x.mul(ca).add(uvM.y.mul(sa)), uvM.y.mul(ca).sub(uvM.x.mul(sa))).mul(uPrintScale);

  const d = dataNode.sample(weaveUv);
  const p = printNode.sample(printUv);
  const ao = d.r;
  const warpMask = d.b;

  // Construction details, measured in metres from the pattern edges.
  const cutV = attribute('cut', 'vec4').toVarying('vCut');
  const seamDist = cutV.x;
  const hemDist = cutV.y;
  const neckDist = cutV.z;
  const line = (dist: THREE.Node<'float'>, at: number) => float(1).sub(smoothstep(float(0.0005), float(0.0011), abs(dist.sub(at))));
  const dash = step(fract(uvM.x.add(uvM.y).mul(260)), float(0.62));
  // Topstitching: one row beside every seam, a twin-needle hem, and the edge of the neck binding.
  const stitch = line(seamDist, 0.0055)
    .max(line(hemDist, 0.016))
    .max(line(hemDist, 0.0195))
    .max(line(neckDist, 0.0125))
    .mul(dash);
  // Pressed seams read as soft grooves; hems and the neck binding are a double layer (slightly darker).
  const fold = (dist: THREE.Node<'float'>) => smoothstep(float(0.0), float(0.003), dist).mul(0.35).add(0.65);
  const doubled = (dist: THREE.Node<'float'>, w: number) => mix(float(0.9), float(1), smoothstep(float(w), float(w + 0.002), dist));
  const grooveMix = fold(seamDist).mul(doubled(hemDist, 0.02)).mul(doubled(neckDist, 0.013));

  const cloth = mix(uWeft, uWarp, warpMask).mul(p.rgb).mul(ao.mul(0.55).add(0.45)).mul(grooveMix);
  const outer = mix(cloth, uStitch, stitch);
  const lining = uLining.mul(ao.mul(0.4).add(0.6));

  const mat = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide });
  mat.colorNode = select(frontFacing, outer, lining);
  mat.roughnessNode = select(frontFacing, mix(uRoughLo, uRoughHi, d.g), uLiningRough.mul(d.g.mul(0.2).add(0.8)));
  mat.metalnessNode = float(0);
  mat.normalNode = normalMap(normalNode.sample(weaveUv), uNormalScale);
  mat.sheenNode = select(frontFacing, uSheen, uSheen.mul(0.3));
  mat.sheenRoughnessNode = uSheenRough;

  function apply(id: FabricId): void {
    const spec = FABRICS[id];
    const tex = textures[id];
    normalNode.value = tex.normal;
    dataNode.value = tex.data;
    printNode.value = tex.print;
    uWeaveScale.value = 1 / (spec.threads * spec.pitch);
    uPrintScale.value = 1 / spec.printPeriod;
    uPrintAngle.value = spec.printAngle;
    setLinear(uWarp.value, spec.warp);
    setLinear(uWeft.value, spec.weft);
    setLinear(uLining.value, spec.lining);
    setLinear(uStitch.value, spec.topstitch);
    uRoughLo.value = spec.roughLo;
    uRoughHi.value = spec.roughHi;
    uLiningRough.value = spec.liningRough;
    setLinear(uSheen.value, spec.sheenColor, spec.sheen);
    uSheenRough.value = spec.sheenRough;
    uNormalScale.value.set(spec.normalScale, spec.normalScale);
  }
  apply(initial);
  return { material: mat, apply };
}

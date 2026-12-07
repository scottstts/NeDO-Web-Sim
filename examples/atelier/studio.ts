/**
 * Atelier Nocturne studio: dress-form collider rig (+ registered visual geometry), turntable,
 * cyclorama, props, lighting and a procedural lightformer environment.
 */

import * as THREE from 'three/webgpu';
import type { ColliderDescriptor, QuatTuple, Vec3Tuple } from '../../src/index.ts';
import { buildFabricBolts, buildFloorLamp, buildPlinth, buildSideTable, buildTurntableRig, createPropMaterials, shadowed, type RigDatums } from './props.ts';

type V3 = readonly [number, number, number];

export type FormPart =
  | { readonly kind: 'sphere'; readonly label: string; readonly c: V3; readonly r: number; readonly friction: number; readonly torso: boolean }
  | {
      readonly kind: 'capsule';
      readonly label: string;
      readonly a: V3;
      readonly b: V3;
      readonly r: number;
      readonly friction: number;
      readonly torso: boolean;
    }
  | { readonly kind: 'box'; readonly label: string; readonly c: V3; readonly h: V3; readonly yaw: number; readonly friction: number; readonly torso: false };

/** Torso bottom (flat, wood-capped) height. */
export const TORSO_BOTTOM = 0.805;
export const TURNTABLE_RADIUS = 0.4;
export const TURNTABLE_TOP = 0.06;

/**
 * Dress-form body as a stack of horizontal capsules (stadium cross-sections ≈ the oval of a
 * real form): [height, half-width, half-depth, centre z]. 4.5 cm spacing keeps the
 * scalloping between slices under 3 mm, so cloth reads the silhouette, not the slices.
 */
const SLICES: readonly (readonly [number, number, number, number])[] = [
  [0.9, 0.156, 0.104, -0.018],
  [0.948, 0.165, 0.112, -0.018],
  [0.995, 0.152, 0.104, -0.016],
  [1.04, 0.13, 0.093, -0.014],
  [1.085, 0.126, 0.09, -0.012],
  [1.13, 0.138, 0.096, -0.011],
  [1.175, 0.15, 0.103, -0.011],
  [1.22, 0.151, 0.1, -0.012],
  [1.265, 0.147, 0.09, -0.013],
];

/**
 * Every kinematic collider of the turntable rig, in turntable-local coordinates (angle 0).
 * All parts are posed per substep from the turntable angle (pivot rotated about +Y).
 * Body slices are spheres, not capsules: the solver gives a sphere/box surface the full rigid
 * velocity (centre motion + spin) for friction, whereas a capsule only reports the motion of
 * its axis, so capsule-built torsos would let the garment lag behind the turntable.
 * Parts on the axis (neck, stand pole) get low friction for the same reason.
 */
export const FORM_PARTS: readonly FormPart[] = [
  ...SLICES.flatMap(([y, a, b, cz], k): FormPart[] => {
    const off = a - b;
    return [-1, 0, 1].map((s) => ({
      kind: 'sphere' as const,
      label: `torso-${k}-${s + 1}`,
      c: [s * off, y, cz] as const,
      r: b,
      friction: 0.65,
      torso: true,
    }));
  }),
  { kind: 'sphere', label: 'bust-l', c: [-0.068, 1.162, 0.036], r: 0.07, friction: 0.7, torso: true },
  { kind: 'sphere', label: 'bust-r', c: [0.068, 1.162, 0.036], r: 0.07, friction: 0.7, torso: true },
  // Shoulders: a chain of spheres along each sloping shoulder line (sphere friction carries the
  // full rigid surface velocity, so the garment rides the turntable instead of lagging).
  ...[-1, 1].flatMap((side): FormPart[] =>
    [0, 1, 2, 3].map((k) => {
      const t = k / 3;
      return {
        kind: 'sphere' as const,
        label: `shoulder-${side < 0 ? 'l' : 'r'}-${k}`,
        c: [side * (0.018 + 0.12 * t), 1.32 - 0.03 * t, -0.012] as const,
        r: 0.058,
        friction: 0.9,
        torso: true,
      };
    }),
  ),
  { kind: 'capsule', label: 'neck', a: [0, 1.33, -0.008], b: [0, 1.428, -0.008], r: 0.046, friction: 0, torso: false },
  { kind: 'capsule', label: 'stand-pole', a: [0, 0.14, 0], b: [0, 0.8, 0], r: 0.024, friction: 0.1, torso: false },
  { kind: 'sphere', label: 'stand-foot', c: [0, 0.005, 0], r: 0.128, friction: 0.6, torso: false },
  { kind: 'box', label: 'turntable-a', c: [0, 0.03, 0], h: [0.372, 0.03, 0.372], yaw: 0, friction: 0.6, torso: false },
  { kind: 'box', label: 'turntable-b', c: [0, 0.03, 0], h: [0.372, 0.03, 0.372], yaw: Math.PI / 4, friction: 0.6, torso: false },
];

export function partDescriptor(p: FormPart): ColliderDescriptor {
  switch (p.kind) {
    case 'sphere':
      return { type: 'sphere', center: [...p.c], radius: p.r, friction: p.friction, label: p.label };
    case 'capsule':
      return { type: 'capsule', a: [...p.a], b: [...p.b], radius: p.r, friction: p.friction, label: p.label };
    case 'box':
      return {
        type: 'box',
        center: [...p.c],
        halfExtents: [...p.h],
        rotation: [0, Math.sin(p.yaw / 2), 0, Math.cos(p.yaw / 2)],
        friction: p.friction,
        label: p.label,
      };
  }
}

/** Local pivot passed to `setTransform` for each part (sphere/box centre, capsule midpoint). */
export function partPivot(p: FormPart): V3 {
  if (p.kind === 'capsule') return [(p.a[0] + p.b[0]) / 2, (p.a[1] + p.b[1]) / 2, (p.a[2] + p.b[2]) / 2];
  return p.c;
}

/** Writes the world pivot + rotation of a part for turntable angle `angle` (about +Y). */
export function partPose(p: FormPart, angle: number, outPos: [number, number, number], outRot: [number, number, number, number]): void {
  const [lx, ly, lz] = partPivot(p);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  outPos[0] = lx * c + lz * s;
  outPos[1] = ly;
  outPos[2] = -lx * s + lz * c;
  const yaw = angle + (p.kind === 'box' ? p.yaw : 0);
  outRot[0] = 0;
  outRot[1] = Math.sin(yaw / 2);
  outRot[2] = 0;
  outRot[3] = Math.cos(yaw / 2);
}

export type { QuatTuple, Vec3Tuple };

// ── Signed distance of the torso (visual registration) ─────────────────────

function sdPart(p: FormPart, x: number, y: number, z: number): number {
  if (p.kind === 'sphere') return Math.hypot(x - p.c[0], y - p.c[1], z - p.c[2]) - p.r;
  if (p.kind === 'capsule') {
    const abx = p.b[0] - p.a[0], aby = p.b[1] - p.a[1], abz = p.b[2] - p.a[2];
    const apx = x - p.a[0], apy = y - p.a[1], apz = z - p.a[2];
    const t = Math.min(1, Math.max(0, (apx * abx + apy * aby + apz * abz) / (abx * abx + aby * aby + abz * abz)));
    return Math.hypot(apx - abx * t, apy - aby * t, apz - abz * t) - p.r;
  }
  return 1e9;
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

const TORSO_PARTS = FORM_PARTS.filter((p) => p.torso);
// The visible form must sit inside the collision shape everywhere, or it shows through cloth that
// has settled into the hollows. A chained smooth-min inflates by up to k/4 per overlapping part,
// so the blend is kept tight and the inset covers its worst case.
const VISUAL_BLEND = 0.012;
const VISUAL_INSET = 0.01;

function torsoField(x: number, y: number, z: number): number {
  let d = 1e9;
  for (const p of TORSO_PARTS) d = smin(d, sdPart(p, x, y, z), VISUAL_BLEND);
  return Math.max(d, TORSO_BOTTOM - y) + VISUAL_INSET;
}

/**
 * Star-shaped ray-cast of the smooth torso field from an interior centre point, giving a
 * lat/long mesh that sits 3.5 mm inside the hard collider union (cloth rests on top).
 */
function buildTorsoGeometry(): THREE.BufferGeometry {
  const cx = 0, cy = 1.08, cz = -0.012;
  const NL = 96;
  const NT = 144;
  const pos = new Float32Array((NL + 1) * (NT + 1) * 3);
  const nrm = new Float32Array((NL + 1) * (NT + 1) * 3);
  const uv = new Float32Array((NL + 1) * (NT + 1) * 2);
  const e = 0.0008;
  for (let i = 0; i <= NL; i++) {
    // Denser sampling near the poles (shoulder top and flat base) via a cosine warp.
    const t = i / NL;
    const phi = Math.PI * (t - Math.sin(2 * Math.PI * t) * 0.06);
    for (let j = 0; j <= NT; j++) {
      const theta = -Math.PI + (2 * Math.PI * j) / NT;
      const dx = Math.sin(phi) * Math.sin(theta);
      const dy = Math.cos(phi);
      const dz = Math.sin(phi) * Math.cos(theta);
      let r = 0.45;
      const step = 0.005;
      while (r > 0 && torsoField(cx + dx * r, cy + dy * r, cz + dz * r) > 0) r -= step;
      let lo = Math.max(0, r);
      let hi = r + step;
      for (let k = 0; k < 24; k++) {
        const m = 0.5 * (lo + hi);
        if (torsoField(cx + dx * m, cy + dy * m, cz + dz * m) > 0) hi = m;
        else lo = m;
      }
      const px = cx + dx * lo, py = cy + dy * lo, pz = cz + dz * lo;
      const o = (i * (NT + 1) + j) * 3;
      pos[o] = px; pos[o + 1] = py; pos[o + 2] = pz;
      const gx = torsoField(px + e, py, pz) - torsoField(px - e, py, pz);
      const gy = torsoField(px, py + e, pz) - torsoField(px, py - e, pz);
      const gz = torsoField(px, py, pz + e) - torsoField(px, py, pz - e);
      const gl = Math.hypot(gx, gy, gz) || 1;
      nrm[o] = gx / gl; nrm[o + 1] = gy / gl; nrm[o + 2] = gz / gl;
      const uo = (i * (NT + 1) + j) * 2;
      uv[uo] = j / NT;
      uv[uo + 1] = (py - TORSO_BOTTOM) / 0.6;
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < NL; i++) {
    for (let j = 0; j < NT; j++) {
      const a = i * (NT + 1) + j;
      const b = a + 1;
      const c = a + NT + 1;
      const d = c + 1;
      idx.push(a, c, b, b, c, d); // outward-facing (positive signed volume)
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

// ── Procedural textures ────────────────────────────────────────────────────

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function canvasTex(w: number, h: number, srgb: boolean, draw: (img: ImageData) => void, post?: (ctx: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  draw(img);
  ctx.putImageData(img, 0, 0);
  post?.(ctx);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 8;
  return t;
}

function heightToNormal(height: Float32Array, w: number, h: number, strength: number): THREE.CanvasTexture {
  return canvasTex(w, h, false, (img) => {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const xm = (x - 1 + w) % w, xp = (x + 1) % w;
        const ym = (y - 1 + h) % h, yp = (y + 1) % h;
        const dx = (height[y * w + xp] - height[y * w + xm]) * strength;
        const dy = (height[yp * w + x] - height[ym * w + x]) * strength;
        const inv = 1 / Math.hypot(dx, dy, 1);
        const o = (y * w + x) * 4;
        img.data[o] = (-dx * inv * 0.5 + 0.5) * 255;
        img.data[o + 1] = (dy * inv * 0.5 + 0.5) * 255;
        img.data[o + 2] = (inv * 0.5 + 0.5) * 255;
        img.data[o + 3] = 255;
      }
    }
  });
}

/** Linen toile dress-form cover with princess seams, stitching, and black twill tapes. */
function buildFormMaterial(): THREE.MeshPhysicalMaterial {
  const W = 1024, H = 512;
  const height = new Float32Array(W * H);
  const seamsU = [0.5, 0.41, 0.59, 0.25, 0.75, 0.16, 0.84, 0.0, 1.0];
  const tapeU = 0.5;
  const tapeV = (1.062 - TORSO_BOTTOM) / 0.6; // waist tape height
  const bustV = (1.165 - TORSO_BOTTOM) / 0.6;
  const map = canvasTex(W, H, true, (img) => {
    for (let y = 0; y < H; y++) {
      const v = 1 - y / H;
      for (let x = 0; x < W; x++) {
        const u = x / W;
        // Slubby linen: coarse warp/weft streaks + fine thread ridges.
        const warp = hash2(x, 3.3) * 0.6 + hash2(Math.floor(x / 5), 9.1) * 0.4;
        const weft = hash2(7.7, y) * 0.6 + hash2(1.3, Math.floor(y / 4)) * 0.4;
        const ridge = 0.5 + 0.5 * Math.sin(x * 1.9) * Math.sin(y * 1.7);
        let hgt = 0.35 * warp + 0.35 * weft + 0.3 * ridge;
        let r = 192, g = 170, b = 133;
        const shade = 0.94 + 0.06 * (warp * 0.5 + weft * 0.5);
        r *= shade; g *= shade; b *= shade;
        let seamDist = 1;
        for (const su of seamsU) seamDist = Math.min(seamDist, Math.abs(u - su) * W);
        if (seamDist < 2.5) {
          const k = 1 - seamDist / 2.5;
          r *= 1 - 0.28 * k; g *= 1 - 0.3 * k; b *= 1 - 0.32 * k;
          hgt -= 0.6 * k;
        } else if (Math.abs(seamDist - 6) < 1.1 && (y % 9) < 6) {
          r *= 0.78; g *= 0.74; b *= 0.68; // topstitch
          hgt += 0.4;
        }
        const tape = Math.abs(v - tapeV) * H < 5 || Math.abs(u - tapeU) * W < 4 || Math.abs(v - bustV) * H < 2.2;
        if (tape) {
          const twill = ((x + y) % 4) < 2 ? 0.9 : 1.0;
          r = 26 * twill; g = 24 * twill; b = 24 * twill;
          hgt += 0.8;
        }
        const o = (y * W + x) * 4;
        img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
        height[y * W + x] = hgt;
      }
    }
  });
  map.wrapS = THREE.ClampToEdgeWrapping;
  const normalMap = heightToNormal(height, W, H, 1.2);
  return new THREE.MeshPhysicalMaterial({
    map,
    normalMap,
    normalScale: new THREE.Vector2(0.4, 0.4),
    roughness: 0.9,
    sheen: 0.25,
    sheenColor: new THREE.Color('#d9bf90'),
    sheenRoughness: 0.75,
  });
}

function buildWoodMaterial(base: string, streak: string): THREE.MeshPhysicalMaterial {
  const W = 256, H = 512;
  const c0 = new THREE.Color(base);
  const c1 = new THREE.Color(streak);
  const height = new Float32Array(W * H);
  const map = canvasTex(W, H, true, (img) => {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const warp = Math.sin(y * 0.021 + Math.sin(x * 0.05) * 1.3) * 6 + Math.sin(y * 0.007) * 14;
        const ring = 0.5 + 0.5 * Math.sin((x + warp) * 0.42 + hash2(Math.floor((x + warp) / 7), 1) * 2);
        const fleck = hash2(x, y) * 0.08;
        const t = Math.pow(ring, 3) * 0.75 + fleck;
        const o = (y * W + x) * 4;
        img.data[o] = (c0.r + (c1.r - c0.r) * t) * 255;
        img.data[o + 1] = (c0.g + (c1.g - c0.g) * t) * 255;
        img.data[o + 2] = (c0.b + (c1.b - c0.b) * t) * 255;
        img.data[o + 3] = 255;
        height[y * W + x] = ring * 0.3 + fleck;
      }
    }
  });
  map.colorSpace = THREE.SRGBColorSpace;
  return new THREE.MeshPhysicalMaterial({
    map,
    normalMap: heightToNormal(height, W, H, 1.2),
    normalScale: new THREE.Vector2(0.25, 0.25),
    roughness: 0.42,
    clearcoat: 0.55,
    clearcoatRoughness: 0.22,
  });
}

function buildCycMaterial(): THREE.MeshStandardMaterial {
  const W = 512, H = 512;
  const height = new Float32Array(W * H);
  const map = canvasTex(W, H, true, (img) => {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const n = hash2(x, y) * 0.5 + hash2(Math.floor(x / 3), Math.floor(y / 3)) * 0.5;
        const v = 0.94 + 0.06 * n;
        const o = (y * W + x) * 4;
        img.data[o] = 112 * v; img.data[o + 1] = 104 * v; img.data[o + 2] = 92 * v; img.data[o + 3] = 255;
        height[y * W + x] = n;
      }
    }
  });
  map.repeat.set(6, 6);
  const normalMap = heightToNormal(height, W, H, 0.6);
  normalMap.repeat.set(6, 6);
  return new THREE.MeshStandardMaterial({ map, normalMap, normalScale: new THREE.Vector2(0.35, 0.35), roughness: 0.96 });
}

// ── Studio assembly ────────────────────────────────────────────────────────

export interface Studio {
  readonly turntable: THREE.Group;
  readonly keyLight: THREE.SpotLight;
  readonly lampBulb: THREE.MeshStandardMaterial;
  dispose(): void;
}

/** Turntable-rig datums shared by colliders (FORM_PARTS) and the modelled hardware. */
const NECK = FORM_PARTS.find((p) => p.label === 'neck');
const FOOT = FORM_PARTS.find((p) => p.label === 'stand-foot');
const RIG: RigDatums = {
  turntableTop: TURNTABLE_TOP,
  turntableRadius: TURNTABLE_RADIUS,
  footRadius: FOOT && FOOT.kind === 'sphere' ? FOOT.r : 0.128,
  footCenterY: FOOT && FOOT.kind === 'sphere' ? FOOT.c[1] : 0.005,
  poleTop: TORSO_BOTTOM + 0.02,
  torsoBottom: TORSO_BOTTOM,
  neckBottom: 1.3,
  neckTop: NECK && NECK.kind === 'capsule' ? NECK.b[1] : 1.428,
  neckRadius: NECK && NECK.kind === 'capsule' ? NECK.r : 0.046,
  neckZ: NECK && NECK.kind === 'capsule' ? NECK.a[2] : -0.008,
};

export function buildStudio(scene: THREE.Scene, boltPrints: readonly THREE.Texture[] = []): Studio {
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T): T => {
    disposables.push(x);
    return x;
  };

  const walnut = track(buildWoodMaterial('#1f1009', '#3d2212'));
  const m = createPropMaterials(track, walnut);
  const linen = track(buildFormMaterial());

  // ── Cyclorama sweep (floor → cove → wall) ──
  const prof: THREE.Vector2[] = [];
  const coveR = 0.9;
  const wallZ = -1.9;
  for (let i = 0; i <= 8; i++) prof.push(new THREE.Vector2(2.6 - (i / 8) * (2.6 - (wallZ + coveR)), 0));
  for (let i = 1; i <= 16; i++) {
    const a = (i / 16) * (Math.PI / 2);
    prof.push(new THREE.Vector2(wallZ + coveR - Math.sin(a) * coveR, coveR - Math.cos(a) * coveR));
  }
  for (let i = 1; i <= 6; i++) prof.push(new THREE.Vector2(wallZ, coveR + (i / 6) * 3.0));
  const cols = 40;
  const cycPos: number[] = [];
  const cycUv: number[] = [];
  const cycIdx: number[] = [];
  let arc = 0;
  for (let r = 0; r < prof.length; r++) {
    if (r > 0) arc += prof[r].distanceTo(prof[r - 1]);
    for (let c = 0; c <= cols; c++) {
      const x = -4 + (8 * c) / cols;
      cycPos.push(x, prof[r].y, prof[r].x);
      cycUv.push(x / 8, arc / 8);
    }
  }
  for (let r = 0; r < prof.length - 1; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * (cols + 1) + c;
      const b = a + 1;
      const d = a + cols + 1;
      const e = d + 1;
      cycIdx.push(a, b, d, b, e, d);
    }
  }
  const cycGeo = track(new THREE.BufferGeometry());
  cycGeo.setAttribute('position', new THREE.Float32BufferAttribute(cycPos, 3));
  cycGeo.setAttribute('uv', new THREE.Float32BufferAttribute(cycUv, 2));
  cycGeo.setIndex(cycIdx);
  cycGeo.computeVertexNormals();
  const cyc = new THREE.Mesh(cycGeo, track(buildCycMaterial()));
  cyc.receiveShadow = true;
  scene.add(cyc);

  // ── Turntable rig: plinth (static), platter + stand + form hardware (rotating) ──
  scene.add(buildPlinth(m, track, RIG));
  const rig = buildTurntableRig(m, track, RIG, linen);
  const turntable = rig.group;
  scene.add(turntable);
  const torso = new THREE.Mesh(track(buildTorsoGeometry()), linen);
  turntable.add(shadowed(torso));

  // ── Props ──
  const bolts = buildFabricBolts(m, track, [
    { map: boltPrints[0] ?? null, color: new THREE.Color('#7a1626'), repeat: 18 },
    { map: boltPrints[1] ?? null, color: new THREE.Color('#1f3561'), repeat: 6 },
    { map: boltPrints[2] ?? null, color: new THREE.Color('#efe7d6'), repeat: 22 },
  ]);
  bolts.position.set(-1.08, 0, -0.78);
  bolts.rotation.y = 0.38;
  scene.add(bolts);

  const lamp = buildFloorLamp(m, track);
  lamp.group.position.set(-1.62, 0, -1.25);
  lamp.group.rotation.y = -0.95; // shade swings toward the bolts and the cyc
  scene.add(lamp.group);

  const table = buildSideTable(m, track);
  table.position.set(1.08, 0, -0.58);
  table.rotation.y = 0.4;
  scene.add(table);

  // ── Lights ──
  // Key: warm tungsten (2700 K) from high camera-left, ~33° elevation, ~55° off the lens axis.
  // Shadow depth range fitted to the casters; bias 0 and normalBias ≈ 2 texels (~1.1 mm/texel).
  const key = new THREE.SpotLight('#ffc58f', 85, 10, 0.3, 0.9, 2);
  key.position.set(-1.9, 2.8, 2.2);
  key.target.position.set(0.02, 1.0, 0);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.near = 2.2;
  key.shadow.camera.far = 6.2;
  key.shadow.bias = 0;
  key.shadow.normalBias = 0.0025;
  key.shadow.radius = 3;
  scene.add(key, key.target);

  // Rim: cool moonlight from high behind camera-right (separates the silhouette from the cyc).
  const rim = new THREE.SpotLight('#8fb0ff', 55, 9, 0.36, 0.6, 2);
  rim.position.set(1.7, 2.45, -1.8);
  rim.target.position.set(0, 1.08, 0);
  rim.castShadow = true;
  rim.shadow.mapSize.set(1024, 1024);
  rim.shadow.camera.near = 2.0;
  rim.shadow.camera.far = 5.5;
  rim.shadow.bias = 0;
  rim.shadow.normalBias = 0.005;
  rim.shadow.radius = 4;
  scene.add(rim, rim.target);

  // Soft halo on the cyc behind the form (lookbook backlight gradient), no shadows.
  const halo = new THREE.SpotLight('#ffd2a0', 8, 8, 0.42, 1.0, 2);
  halo.position.set(0.15, 2.7, 0.2);
  halo.target.position.set(0, 0.9, -1.85);
  scene.add(halo, halo.target);

  // Fill ≈ 20 % of key from the camera side (motivated bounce off the floor), no shadows.
  const fill = new THREE.SpotLight('#ffe0bf', 9, 9, 0.5, 1.0, 2);
  fill.position.set(1.6, 1.2, 3.0);
  fill.target.position.set(0, 1.0, 0);
  scene.add(fill, fill.target);

  scene.add(new THREE.HemisphereLight('#2e3242', '#1c120b', 0.12));

  return {
    turntable,
    keyLight: key,
    lampBulb: lamp.bulb,
    dispose() {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Builds a small "lightformer" environment (dark umber room with a warm softbox, a cool window
 * strip and a dim ceiling card) for brass and satin reflections.
 */
export function buildEnvironment(renderer: THREE.WebGPURenderer): THREE.Texture {
  const env = new THREE.Scene();
  env.background = new THREE.Color('#0d0a08');
  const room = new THREE.Mesh(
    new THREE.BoxGeometry(12, 6, 12),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#17110c'), side: THREE.BackSide }),
  );
  room.position.y = 2;
  env.add(room);
  const card = (w: number, h: number, color: string, intensity: number, pos: [number, number, number], look: [number, number, number]) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide }),
    );
    m.position.set(...pos);
    m.lookAt(...look);
    env.add(m);
  };
  card(2.2, 2.2, '#ffc890', 4.0, [-3.2, 3.2, 3.6], [0, 1, 0]); // tungsten softbox
  card(0.6, 3.2, '#9cbcff', 2.6, [3.6, 2.4, -3.4], [0, 1, 0]); // moonlit window strip
  card(4.0, 1.0, '#ffe8cc', 0.5, [0, 4.8, 0], [0, 0, 0]); // ceiling bounce
  card(3.0, 0.4, '#ffb46a', 1.4, [-4.5, 1.2, -2.5], [0, 1, 0]); // lamp spill
  const pmrem = new THREE.PMREMGenerator(renderer);
  const rt = pmrem.fromScene(env, 0.035);
  pmrem.dispose();
  env.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
  });
  return rt.texture;
}

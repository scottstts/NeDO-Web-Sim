/**
 * Gelée — procedural tetrahedral cages and high-resolution visual skins.
 *
 * Every dessert is a coarse tet cage (simulated) plus a dense, smooth render surface that is
 * barycentrically embedded in that cage. Because the embedding binding only moves positions on
 * the GPU, each visual vertex also carries three embedded "stencil" points (an inward base point
 * and two tangent offsets). They are skinned by the same cage, and the material rebuilds a smooth
 * deformed normal from their cross product in the vertex shader.
 */

import * as THREE from 'three/webgpu';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  computeBarycentricEmbedding,
  createTetBox,
  validateTetMesh,
  type BarycentricEmbedding,
} from '../../src/index.ts';

export type V3 = [number, number, number];

export interface Cage {
  readonly positions: Float32Array;
  readonly tetrahedra: Uint32Array;
  readonly vertexCount: number;
  readonly tetCount: number;
}

export interface CageReport {
  readonly valid: boolean;
  readonly reoriented: number;
  readonly minVolume: number;
  readonly maxVolume: number;
  readonly volumeRatio: number;
}

export interface SkinData {
  /** Render geometry (positions in world space at the cage's drop pose). */
  readonly geometry: THREE.BufferGeometry;
  readonly embedding: BarycentricEmbedding;
  /** Stencil attributes (base, tangent-u, tangent-v) and their embeddings. */
  readonly stencilAttributes: readonly THREE.BufferAttribute[];
  readonly stencilEmbeddings: readonly BarycentricEmbedding[];
  readonly stencilExterior: number;
  readonly exteriorSamples: number[][];
}

// ── Cage utilities ────────────────────────────────────────────────────────────

function tetSignedVolume(p: Float32Array, a: number, b: number, c: number, d: number): number {
  const x0 = p[a * 3], y0 = p[a * 3 + 1], z0 = p[a * 3 + 2];
  const e1x = p[b * 3] - x0, e1y = p[b * 3 + 1] - y0, e1z = p[b * 3 + 2] - z0;
  const e2x = p[c * 3] - x0, e2y = p[c * 3 + 1] - y0, e2z = p[c * 3 + 2] - z0;
  const e3x = p[d * 3] - x0, e3y = p[d * 3 + 1] - y0, e3z = p[d * 3 + 2] - z0;
  return (e1x * (e2y * e3z - e2z * e3y) + e1y * (e2z * e3x - e2x * e3z) + e1z * (e2x * e3y - e2y * e3x)) / 6;
}

/** Re-orients warped tets to positive volume (in place) and reports cage quality. */
export function finalizeCage(cage: Cage): CageReport {
  const { positions: p, tetrahedra: t } = cage;
  let reoriented = 0;
  let minV = Infinity;
  let maxV = 0;
  for (let k = 0; k < cage.tetCount; k++) {
    let v = tetSignedVolume(p, t[k * 4], t[k * 4 + 1], t[k * 4 + 2], t[k * 4 + 3]);
    if (v < 0) {
      const tmp = t[k * 4 + 1];
      t[k * 4 + 1] = t[k * 4 + 2];
      t[k * 4 + 2] = tmp;
      v = -v;
      reoriented++;
    }
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const report = validateTetMesh(p, t);
  return { valid: report.valid, reoriented, minVolume: minV, maxVolume: maxV, volumeRatio: maxV / Math.max(minV, 1e-30) };
}

/** Per-tet centroid callback helper. */
export function perTet(cage: Cage, fn: (cx: number, cy: number, cz: number) => number): Float32Array {
  const out = new Float32Array(cage.tetCount);
  const p = cage.positions;
  const t = cage.tetrahedra;
  for (let k = 0; k < cage.tetCount; k++) {
    let cx = 0, cy = 0, cz = 0;
    for (let c = 0; c < 4; c++) {
      const i = t[k * 4 + c];
      cx += p[i * 3]; cy += p[i * 3 + 1]; cz += p[i * 3 + 2];
    }
    out[k] = fn(cx * 0.25, cy * 0.25, cz * 0.25);
  }
  return out;
}

export function cageMass(cage: Cage, density: number | Float32Array): number {
  let m = 0;
  const p = cage.positions;
  const t = cage.tetrahedra;
  for (let k = 0; k < cage.tetCount; k++) {
    const v = Math.abs(tetSignedVolume(p, t[k * 4], t[k * 4 + 1], t[k * 4 + 2], t[k * 4 + 3]));
    m += v * (typeof density === 'number' ? density : density[k]);
  }
  return m;
}

// ── Grid-accelerated point-in-tet location (for stencil points) ──────────────

export interface TetLocator {
  /** Writes barycentric weights into `out` and returns the tet index; `penalty` 0 means inside. */
  locate(px: number, py: number, pz: number, out: number[]): { tet: number; penalty: number };
}

/**
 * Uniform grid over the tet AABBs. Same weight convention as `computeBarycentricEmbedding`
 * (weights in the tet's own vertex order), but fast enough to place three extra stencil points
 * per render vertex without stalling start-up.
 */
export function createTetLocator(cage: Cage): TetLocator {
  const { positions: tp, tetrahedra: tt, tetCount } = cage;
  const tMin = new Float32Array(tetCount * 3);
  const tMax = new Float32Array(tetCount * 3);
  const inv = new Float64Array(tetCount * 9);
  let gMinX = Infinity, gMinY = Infinity, gMinZ = Infinity, gMaxX = -Infinity, gMaxY = -Infinity, gMaxZ = -Infinity;
  let avgExtent = 0;
  for (let t = 0; t < tetCount; t++) {
    const ids = [tt[t * 4], tt[t * 4 + 1], tt[t * 4 + 2], tt[t * 4 + 3]];
    let mnx = Infinity, mny = Infinity, mnz = Infinity, mxx = -Infinity, mxy = -Infinity, mxz = -Infinity;
    for (const i of ids) {
      const x = tp[i * 3], y = tp[i * 3 + 1], z = tp[i * 3 + 2];
      mnx = Math.min(mnx, x); mny = Math.min(mny, y); mnz = Math.min(mnz, z);
      mxx = Math.max(mxx, x); mxy = Math.max(mxy, y); mxz = Math.max(mxz, z);
    }
    tMin[t * 3] = mnx; tMin[t * 3 + 1] = mny; tMin[t * 3 + 2] = mnz;
    tMax[t * 3] = mxx; tMax[t * 3 + 1] = mxy; tMax[t * 3 + 2] = mxz;
    gMinX = Math.min(gMinX, mnx); gMinY = Math.min(gMinY, mny); gMinZ = Math.min(gMinZ, mnz);
    gMaxX = Math.max(gMaxX, mxx); gMaxY = Math.max(gMaxY, mxy); gMaxZ = Math.max(gMaxZ, mxz);
    avgExtent += (mxx - mnx + mxy - mny + mxz - mnz) / 3;
    const x0 = tp[ids[0] * 3], y0 = tp[ids[0] * 3 + 1], z0 = tp[ids[0] * 3 + 2];
    const m00 = tp[ids[1] * 3] - x0, m01 = tp[ids[2] * 3] - x0, m02 = tp[ids[3] * 3] - x0;
    const m10 = tp[ids[1] * 3 + 1] - y0, m11 = tp[ids[2] * 3 + 1] - y0, m12 = tp[ids[3] * 3 + 1] - y0;
    const m20 = tp[ids[1] * 3 + 2] - z0, m21 = tp[ids[2] * 3 + 2] - z0, m22 = tp[ids[3] * 3 + 2] - z0;
    const c00 = m11 * m22 - m12 * m21;
    const c01 = -(m10 * m22 - m12 * m20);
    const c02 = m10 * m21 - m11 * m20;
    const det = m00 * c00 + m01 * c01 + m02 * c02;
    const id = det !== 0 ? 1 / det : 0;
    const c10 = -(m01 * m22 - m02 * m21);
    const c11 = m00 * m22 - m02 * m20;
    const c12 = -(m00 * m21 - m01 * m20);
    const c20 = m01 * m12 - m02 * m11;
    const c21 = -(m00 * m12 - m02 * m10);
    const c22 = m00 * m11 - m01 * m10;
    const b = t * 9;
    inv[b] = c00 * id; inv[b + 1] = c10 * id; inv[b + 2] = c20 * id;
    inv[b + 3] = c01 * id; inv[b + 4] = c11 * id; inv[b + 5] = c21 * id;
    inv[b + 6] = c02 * id; inv[b + 7] = c12 * id; inv[b + 8] = c22 * id;
  }
  const cell = Math.max(1e-4, avgExtent / tetCount);
  const pad = cell * 0.5;
  gMinX -= pad; gMinY -= pad; gMinZ -= pad;
  const gx = Math.max(1, Math.ceil((gMaxX + pad - gMinX) / cell));
  const gy = Math.max(1, Math.ceil((gMaxY + pad - gMinY) / cell));
  const gz = Math.max(1, Math.ceil((gMaxZ + pad - gMinZ) / cell));
  const buckets: number[][] = new Array(gx * gy * gz);
  const clampI = (v: number, m: number) => Math.min(m - 1, Math.max(0, v));
  for (let t = 0; t < tetCount; t++) {
    const ax = clampI(Math.floor((tMin[t * 3] - gMinX) / cell), gx), bx = clampI(Math.floor((tMax[t * 3] - gMinX) / cell), gx);
    const ay = clampI(Math.floor((tMin[t * 3 + 1] - gMinY) / cell), gy), by = clampI(Math.floor((tMax[t * 3 + 1] - gMinY) / cell), gy);
    const az = clampI(Math.floor((tMin[t * 3 + 2] - gMinZ) / cell), gz), bz = clampI(Math.floor((tMax[t * 3 + 2] - gMinZ) / cell), gz);
    for (let i = ax; i <= bx; i++) for (let j = ay; j <= by; j++) for (let k = az; k <= bz; k++) {
      (buckets[(i * gy + j) * gz + k] ??= []).push(t);
    }
  }
  const evalTet = (t: number, px: number, py: number, pz: number, out: number[]) => {
    const i0 = tt[t * 4];
    const dx = px - tp[i0 * 3], dy = py - tp[i0 * 3 + 1], dz = pz - tp[i0 * 3 + 2];
    const b = t * 9;
    const w1 = inv[b] * dx + inv[b + 1] * dy + inv[b + 2] * dz;
    const w2 = inv[b + 3] * dx + inv[b + 4] * dy + inv[b + 5] * dz;
    const w3 = inv[b + 6] * dx + inv[b + 7] * dy + inv[b + 8] * dz;
    out[0] = 1 - w1 - w2 - w3; out[1] = w1; out[2] = w2; out[3] = w3;
    return Math.min(out[0], w1, w2, w3);
  };
  const w = [0, 0, 0, 0];
  return {
    locate(px, py, pz, out) {
      let best = -1;
      let bestPenalty = Infinity;
      const ci = clampI(Math.floor((px - gMinX) / cell), gx);
      const cj = clampI(Math.floor((py - gMinY) / cell), gy);
      const ck = clampI(Math.floor((pz - gMinZ) / cell), gz);
      for (let ring = 0; ring <= 1 && bestPenalty > 0; ring++) {
        for (let i = ci - ring; i <= ci + ring; i++) for (let j = cj - ring; j <= cj + ring; j++) for (let k = ck - ring; k <= ck + ring; k++) {
          if (i < 0 || j < 0 || k < 0 || i >= gx || j >= gy || k >= gz) continue;
          const list = buckets[(i * gy + j) * gz + k];
          if (!list) continue;
          for (const t of list) {
            const minW = evalTet(t, px, py, pz, w);
            const pen = minW >= -1e-6 ? 0 : -minW;
            if (pen < bestPenalty) {
              bestPenalty = pen;
              best = t;
              out[0] = w[0]; out[1] = w[1]; out[2] = w[2]; out[3] = w[3];
              if (pen === 0) break;
            }
          }
        }
      }
      if (best < 0) {
        for (let t = 0; t < tetCount; t++) {
          const pen = -Math.min(0, evalTet(t, px, py, pz, w));
          if (pen < bestPenalty) { bestPenalty = pen; best = t; out[0] = w[0]; out[1] = w[1]; out[2] = w[2]; out[3] = w[3]; }
        }
      }
      return { tet: best, penalty: bestPenalty };
    },
  };
}

// ── Skin assembly ─────────────────────────────────────────────────────────────

/**
 * Builds render attributes for an indexed, welded geometry with world-space rest positions:
 * `restPos` (for procedural shading that sticks to the material) plus three stencil attributes
 * (an inward base point and two tangent offsets). Each stencil triple is pulled further inside
 * (and its tangent span shortened) until all three points lie strictly inside the cage, so their
 * skinned positions are true interpolations and the reconstructed normal can never flip.
 */
export function buildSkin(
  geometry: THREE.BufferGeometry,
  cage: Cage,
  opts: { inward: number; tangent: number },
): SkinData {
  geometry.computeVertexNormals();
  const pos = geometry.getAttribute('position') as THREE.BufferAttribute;
  const nrm = geometry.getAttribute('normal') as THREE.BufferAttribute;
  const n = pos.count;
  const rest = new Float32Array(pos.array as Float32Array);
  geometry.setAttribute('restPos', new THREE.BufferAttribute(new Float32Array(rest), 3));

  const embedding = computeBarycentricEmbedding(rest, cage.positions, cage.tetrahedra);

  const locator = createTetLocator(cage);
  const S = [new Float32Array(n * 3), new Float32Array(n * 3), new Float32Array(n * 3)];
  const ids = [new Uint32Array(n), new Uint32Array(n), new Uint32Array(n)];
  const wts = [new Float32Array(n * 4), new Float32Array(n * 4), new Float32Array(n * 4)];
  const exterior = [0, 0, 0];
  const exteriorSamples: number[][] = [];
  const attempts: [number, number, number][] = [
    [1, 1, 0], [1.4, 0.8, 0], [1.9, 0.62, 0], [2.6, 0.48, 0], [3.4, 0.36, 0], [4.4, 0.27, 0], [3.4, 0.3, 0.12], [3.4, 0.3, 0.25], [3.4, 0.3, 0.4],
  ];
  let gcx = 0, gcy = 0, gcz = 0;
  for (let v = 0; v < cage.vertexCount; v++) { gcx += cage.positions[v * 3]; gcy += cage.positions[v * 3 + 1]; gcz += cage.positions[v * 3 + 2]; }
  gcx /= cage.vertexCount; gcy /= cage.vertexCount; gcz /= cage.vertexCount;
  const wTmp = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const pts = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const hits = [{ tet: 0, penalty: 0 }, { tet: 0, penalty: 0 }, { tet: 0, penalty: 0 }];
  for (let i = 0; i < n; i++) {
    let nx = nrm.getX(i), ny = nrm.getY(i), nz = nrm.getZ(i);
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    // t1 = normalize(n x a), t2 = n x t1  =>  t1 x t2 = n
    const ax = Math.abs(ny) < 0.9 ? 0 : 1, ay = Math.abs(ny) < 0.9 ? 1 : 0, az = 0;
    let t1x = ny * az - nz * ay, t1y = nz * ax - nx * az, t1z = nx * ay - ny * ax;
    const tl = Math.hypot(t1x, t1y, t1z) || 1;
    t1x /= tl; t1y /= tl; t1z /= tl;
    let t2x = ny * t1z - nz * t1y, t2y = nz * t1x - nx * t1z, t2z = nx * t1y - ny * t1x;
    // Point the meridian tangent upwards (away from the flat foot) and flip t1 with it so that
    // t1 x t2 = n still holds; near the floor a downward tangent would leave the cage.
    if (t2y < 0) { t2x = -t2x; t2y = -t2y; t2z = -t2z; t1x = -t1x; t1y = -t1y; t1z = -t1z; }
    for (let a = 0; a < attempts.length; a++) {
      const inward = opts.inward * attempts[a][0];
      const tangent = opts.tangent * attempts[a][1];
      const pull = attempts[a][2];
      const bx0 = rest[i * 3] - nx * inward, by0 = rest[i * 3 + 1] - ny * inward, bz0 = rest[i * 3 + 2] - nz * inward;
      // last resort: slide the whole stencil towards the cage centroid (differences are unchanged)
      const bx = bx0 + (gcx - bx0) * pull, by = by0 + (gcy - by0) * pull, bz = bz0 + (gcz - bz0) * pull;
      pts[0][0] = bx; pts[0][1] = by; pts[0][2] = bz;
      pts[1][0] = bx + t1x * tangent; pts[1][1] = by + t1y * tangent; pts[1][2] = bz + t1z * tangent;
      pts[2][0] = bx + t2x * tangent; pts[2][1] = by + t2y * tangent; pts[2][2] = bz + t2z * tangent;
      let ok = true;
      for (let k = 0; k < 3; k++) {
        const h = locator.locate(pts[k][0], pts[k][1], pts[k][2], wTmp[k]);
        hits[k].tet = h.tet; hits[k].penalty = h.penalty;
        if (h.penalty > 0) ok = false;
      }
      if (ok || a === attempts.length - 1) break;
    }
    for (let k = 0; k < 3; k++) {
      S[k][i * 3] = pts[k][0]; S[k][i * 3 + 1] = pts[k][1]; S[k][i * 3 + 2] = pts[k][2];
      ids[k][i] = hits[k].tet;
      wts[k].set(wTmp[k], i * 4);
      if (hits[k].penalty > 0) { exterior[k]++; if (exteriorSamples.length < 12) exteriorSamples.push([k, +pts[k][0].toFixed(4), +pts[k][1].toFixed(4), +pts[k][2].toFixed(4), +hits[k].penalty.toFixed(3)]); }
    }
  }
  const stencilEmbeddings: BarycentricEmbedding[] = [0, 1, 2].map((k) => ({
    tetIds: ids[k],
    weights: wts[k],
    exteriorCount: exterior[k],
  }));
  const stencilAttributes = S.map((a) => new THREE.BufferAttribute(a, 3));
  geometry.setAttribute('skinS0', stencilAttributes[0]);
  geometry.setAttribute('skinS1', stencilAttributes[1]);
  geometry.setAttribute('skinS2', stencilAttributes[2]);
  geometry.computeBoundingSphere();
  return {
    geometry,
    embedding,
    stencilAttributes,
    stencilEmbeddings,
    stencilExterior: exterior[0] + exterior[1] + exterior[2],
    exteriorSamples,
  };
}

// ── Lathe solids: cage and authored skin share one (rho, theta, v) map ────────
//
// A Kuhn-split tet box is mapped square→disc (its boundary lands exactly on the unit circle),
// then through an authored radius(v) / height(v, rho) profile. The render skin is a revolved
// profile authored in the same (rho, v) parameter space with rho <= 0.955, so it always lies
// just inside the piecewise-linear cage and every vertex has a true interior embedding.

export interface LatheSolid {
  readonly base: V3; // bottom centre at the drop pose
  readonly R0: number; // radius scale (m)
  readonly H: number; // height scale (m)
  readonly cells: readonly [number, number]; // [radial cells across, vertical cells]
  /** Cage radius at normalised height v, as a fraction of R0. */
  readonly radius: (v: number) => number;
  /** Normalised height (fraction of H) of a point at height-parameter v and radial parameter rho. */
  readonly height: (v: number, rho: number) => number;
}

export function latheMap(s: LatheSolid, rho: number, theta: number, v: number, out: number[]): void {
  const R = s.R0 * s.radius(v);
  out[0] = s.base[0] + Math.cos(theta) * rho * R;
  out[1] = s.base[1] + s.H * s.height(v, rho);
  out[2] = s.base[2] + Math.sin(theta) * rho * R;
}

export function buildLatheCage(s: LatheSolid): Cage {
  const [nr, nv] = s.cells;
  const box = createTetBox({ size: [2, 1, 2], cells: [nr, nv, nr], center: [0, 0.5, 0] });
  const pos = new Float32Array(box.positions.length);
  for (let i = 0; i < box.vertexCount; i++) {
    const u = box.positions[i * 3], v = box.positions[i * 3 + 1], w = box.positions[i * 3 + 2];
    const a = u * Math.sqrt(Math.max(0, 1 - (w * w) / 2));
    const b = w * Math.sqrt(Math.max(0, 1 - (u * u) / 2));
    const rho = Math.min(1, Math.hypot(a, b));
    const R = s.R0 * s.radius(v);
    pos[i * 3] = s.base[0] + a * R;
    pos[i * 3 + 1] = s.base[1] + s.H * s.height(v, rho);
    pos[i * 3 + 2] = s.base[2] + b * R;
  }
  return { positions: pos, tetrahedra: new Uint32Array(box.tetrahedra), vertexCount: box.vertexCount, tetCount: box.tetCount };
}

/** Dense polyline authoring in (rho, v) parameter space. */
export class Profile {
  readonly pts: [number, number][] = [];
  moveTo(r: number, v: number): this { this.pts.push([r, v]); return this; }
  lineTo(r: number, v: number, n = 12): this {
    const [r0, v0] = this.pts[this.pts.length - 1];
    for (let i = 1; i <= n; i++) this.pts.push([r0 + (r - r0) * (i / n), v0 + (v - v0) * (i / n)]);
    return this;
  }
  /** Elliptical arc about (cr, cv) with radii (rr, rv) from angle a0 to a1 (radians). */
  arc(cr: number, cv: number, rr: number, rv: number, a0: number, a1: number, n = 16): this {
    for (let i = 1; i <= n; i++) {
      const a = a0 + (a1 - a0) * (i / n);
      this.pts.push([cr + Math.cos(a) * rr, cv + Math.sin(a) * rv]);
    }
    return this;
  }
}

/**
 * Revolves an authored profile through the lathe map. The profile must start and end on the axis
 * (rho = 0); both poles are welded. `radialMul(rho, theta, v)` (<= 1) carves flutes and tiers.
 */
export function buildLatheSkin(
  s: LatheSolid,
  profile: Profile,
  opts: { segments: number; samples: number; cage?: Cage; radialMul?: (rho: number, theta: number, v: number) => number },
): THREE.BufferGeometry {
  const raw = profile.pts;
  const cum = [0];
  for (let i = 1; i < raw.length; i++) {
    const dr = (raw[i][0] - raw[i - 1][0]) * s.R0;
    const dv = (raw[i][1] - raw[i - 1][1]) * s.H;
    cum.push(cum[i - 1] + Math.hypot(dr, dv));
  }
  const total = cum[cum.length - 1];
  const prof: [number, number][] = [];
  let seg = 0;
  for (let k = 0; k < opts.samples; k++) {
    const target = (k / (opts.samples - 1)) * total;
    while (seg < raw.length - 2 && cum[seg + 1] < target) seg++;
    const f = (target - cum[seg]) / Math.max(1e-12, cum[seg + 1] - cum[seg]);
    prof.push([raw[seg][0] + (raw[seg + 1][0] - raw[seg][0]) * f, raw[seg][1] + (raw[seg + 1][1] - raw[seg][1]) * f]);
  }
  prof[0][0] = 0;
  prof[prof.length - 1][0] = 0;
  const segments = opts.segments;
  const rings = prof.length - 2;
  const vertCount = 2 + rings * segments;
  const positions = new Float32Array(vertCount * 3);
  const tmp = [0, 0, 0];
  // The skin is authored against the smooth map; the cage is its piecewise-linear sampling. Where a
  // coarse cage's chords cut inside the smooth surface, ease that vertex inward (sub-millimetre)
  // until it has a true interior embedding.
  const locator = opts.cage ? createTetLocator(opts.cage) : null;
  const wScratch = [0, 0, 0, 0];
  const shrink = [1, 0.99, 0.98, 0.97, 0.955, 0.94, 0.92, 0.9];
  const put = (rho: number, theta: number, v: number, idx: number) => {
    const m = opts.radialMul ? opts.radialMul(rho, theta, v) : 1;
    for (const f of shrink) {
      const vv = 0.45 + (v - 0.45) * (0.5 + 0.5 * f);
      latheMap(s, rho * m * f, theta, vv, tmp);
      if (!locator || locator.locate(tmp[0], tmp[1], tmp[2], wScratch).penalty === 0) break;
    }
    positions[idx * 3] = tmp[0]; positions[idx * 3 + 1] = tmp[1]; positions[idx * 3 + 2] = tmp[2];
  };
  put(0, 0, prof[0][1], 0);
  for (let r = 0; r < rings; r++) {
    for (let k = 0; k < segments; k++) put(prof[r + 1][0], (k / segments) * Math.PI * 2, prof[r + 1][1], 1 + r * segments + k);
  }
  put(0, 0, prof[prof.length - 1][1], vertCount - 1);
  const idx: number[] = [];
  const ring = (r: number, k: number) => 1 + r * segments + (k % segments);
  for (let k = 0; k < segments; k++) idx.push(0, ring(0, k), ring(0, k + 1));
  for (let r = 0; r < rings - 1; r++) {
    for (let k = 0; k < segments; k++) {
      const a = ring(r, k), b = ring(r, k + 1), c = ring(r + 1, k), d = ring(r + 1, k + 1);
      idx.push(a, c, b, b, c, d);
    }
  }
  const top = vertCount - 1;
  for (let k = 0; k < segments; k++) idx.push(ring(rings - 1, k), top, ring(rings - 1, k + 1));
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  g.setIndex(idx);
  fixWinding(g, s.base[0], s.base[1] + s.H * 0.4, s.base[2]);
  return g;
}

// ── Hero: a two-tier Victorian jelly mould (scalloped panna cotta, twisted rose crown) ──

export interface DomeParams {
  readonly R0: number;
  readonly H: number;
  readonly base: V3;
  readonly cells: readonly [number, number];
  readonly layerV: number; // normalised height of the tier step (panna cotta → jelly)
}

export function domeSolid(p: DomeParams): LatheSolid {
  return {
    base: p.base, R0: p.R0, H: p.H, cells: p.cells,
    // the cage itself steps in at the tier so the crown skin hugs it (contact reads true)
    radius: (v) => (1 - 0.1 * v - 0.32 * v * v * v) * (1 - 0.08 * smooth(p.layerV - 0.06, p.layerV + 0.06, v)),
    height: (v, rho) => v * (1 - 0.1 * v * v * rho * rho),
  };
}

export function buildDomeVisual(p: DomeParams, cage?: Cage): THREE.BufferGeometry {
  const s = domeSolid(p);
  const rm = 0.97;
  const vb = 0.004;
  const vt = 0.975;
  const fr = 0.006 / p.R0, fv = 0.006 / p.H; // 6 mm foot fillet
  const tr = 0.3, tv = 0.16; // crown shoulder
  const prof = new Profile()
    .moveTo(0, vb)
    .lineTo(rm - fr, vb, 30)
    .arc(rm - fr, vb + fv, fr, fv, -Math.PI / 2, 0, 18)
    .lineTo(rm, vt - tv, 90)
    .arc(rm - tr, vt - tv, tr, tv, 0, Math.PI / 2, 48)
    .lineTo(0, vt, 30);
  const L = p.layerV;
  return buildLatheSkin(s, prof, {
    segments: 160,
    cage,
    samples: 150,
    radialMul: (rho, theta, v) => {
      const wall = smooth(0.35, 0.92, rho / rm);
      const foot = smooth(vb + 0.035, vb + 0.1, v); // plain flared foot band
      const upper = smooth(L - 0.01, L + 0.035, v); // tier step
      // lower tier: ten broad lobes separated by narrow rounded grooves
      const groove = Math.pow(0.5 + 0.5 * Math.cos(10 * theta), 10);
      const ring = 0.05 * Math.exp(-(((v - (L - 0.004)) / 0.012) ** 2)); // incised ring between the tiers
      const lower = 1 - 0.085 * groove - ring;
      // upper tier: fourteen twisted flutes, inset from the base so the crown reads as a separate tier
      const tw = theta + 0.3 * v;
      const flute = Math.pow(0.5 - 0.5 * Math.cos(14 * tw), 1.5);
      const crown = 1 - 0.065 * flute;
      const m = lower + (crown - ring - lower) * upper;
      return 1 + (Math.min(m, 1) - 1) * foot * wall;
    },
  });
}

// ── Mirror-glaze entremet on a sablé disc, with a gilded well ────────────────

export interface EntremetParams {
  readonly R0: number;
  readonly H: number;
  readonly base: V3;
}

export function entremetSolid(p: EntremetParams): LatheSolid {
  return {
    // Three flat layers and a level rim: with four layers or a dipped rim this stiff, squat cage never
    // comes to rest on the tray (it chatters at ~0.3 mm per substep); this layout settles fully.
    base: p.base, R0: p.R0, H: p.H, cells: [5, 3],
    radius: (v) => 1 - 0.1 * v - 0.38 * v * v * v,
    height: (v) => v,
  };
}

/** Height (fraction of H) of the sablé band under the glaze. */
export const ENTREMET_BISCUIT_V = 0.12;

export function buildEntremetVisual(p: EntremetParams, cage?: Cage): THREE.BufferGeometry {
  const s = entremetSolid(p);
  const rm = 0.97;
  const fr = 0.05, fv = 0.06;
  const bv = ENTREMET_BISCUIT_V;
  const prof = new Profile()
    .moveTo(0, 0.004)
    .lineTo(rm - fr, 0.004, 24)
    .arc(rm - fr, 0.004 + fv, fr, fv, -Math.PI / 2, 0, 12) // sablé bottom edge
    .lineTo(rm, bv - 0.02, 6)
    .arc(rm - 0.02, bv - 0.02, 0.02, 0.02, 0, Math.PI / 2, 6) // sablé top arris
    .lineTo(0.925, bv, 4)
    .arc(0.925, bv + 0.035, 0.025, 0.035, -Math.PI / 2, 0, 10) // glaze drip bead
    .lineTo(0.95, 0.62, 40)
    .arc(0.62, 0.62, 0.33, 0.33, 0, Math.PI / 2, 40) // dome shoulder
    .lineTo(0.44, 0.95, 8)
    .arc(0.44, 0.9, 0.08, 0.05, Math.PI / 2, Math.PI, 12) // crown ring lip
    .lineTo(0.36, 0.85, 6)
    .arc(0.28, 0.85, 0.08, 0.06, 0, -Math.PI / 2, 10) // well fillet
    .lineTo(0, 0.79, 16);
  return buildLatheSkin(s, prof, { segments: 128, samples: 120, cage });
}

// ── Apricot pâte-de-fruit gumdrop: flat foot, tapered sugared dome ───────────

export interface GumdropParams {
  readonly R0: number;
  readonly H: number;
  readonly base: V3;
}

export function gumdropSolid(p: GumdropParams): LatheSolid {
  return {
    base: p.base, R0: p.R0, H: p.H, cells: [5, 5],
    radius: (v) => 1 - 0.25 * v - 0.25 * v * v * v,
    height: (v, rho) => v * (1 - 0.12 * v * v * rho * rho),
  };
}

export function buildGumdropVisual(p: GumdropParams, cage?: Cage): THREE.BufferGeometry {
  const s = gumdropSolid(p);
  const rm = 0.97;
  const fr = 0.085, fv = 0.08;
  const prof = new Profile()
    .moveTo(0, 0.004)
    .lineTo(rm - fr, 0.004, 24)
    .arc(rm - fr, 0.004 + fv, fr, fv, -Math.PI / 2, 0, 14)
    .lineTo(rm, 0.62, 40)
    .arc(0, 0.62, rm, 0.355, 0, Math.PI / 2, 70);
  return buildLatheSkin(s, prof, { segments: 128, samples: 110, cage });
}

// ── Guimauve: a hand-cut marshmallow square (pillowed faces, sagging foot) ────

export interface CubeParams {
  readonly half: V3;
  readonly center: V3;
  readonly cells: number;
  readonly exponent: number;
  readonly yaw: number;
}

/** Rounded cube → hand-cut guimauve: bulging sides, softly domed top, sagging foot, lumps. */
function shapeGuimauve(x: number, y: number, z: number, e: number, out: number[]): void {
  const m = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  const ne = Math.pow(Math.abs(x) ** e + Math.abs(y) ** e + Math.abs(z) ** e, 1 / e);
  const k = ne > 1e-9 ? m / ne : 0;
  let qx = x * k, qy = y * k, qz = z * k;
  const bulge = 1 + 0.07 * (1 - qy * qy) + 0.045 * Math.max(0, -qy);
  qx *= bulge * (1 + 0.025 * Math.sin(2.7 * qy + 1.9 * qz + 0.4));
  qz *= bulge * (1 + 0.025 * Math.sin(2.3 * qy - 2.1 * qx + 1.7));
  if (qy > 0) qy *= 1 + 0.07 * (1 - qx * qx) * (1 - qz * qz) + 0.02 * Math.sin(3.1 * qx + 2.2 * qz);
  out[0] = qx; out[1] = qy; out[2] = qz;
}

function placeCube(p: CubeParams, q: number[], out: Float32Array, o: number): void {
  const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
  const x = q[0] * p.half[0], y = q[1] * p.half[1], z = q[2] * p.half[2];
  out[o] = p.center[0] + x * c + z * s;
  out[o + 1] = p.center[1] + y;
  out[o + 2] = p.center[2] - x * s + z * c;
}

export function buildCubeCage(p: CubeParams): Cage {
  const box = createTetBox({ size: [2, 2, 2], cells: [p.cells, p.cells, p.cells], center: [0, 0, 0] });
  const pos = new Float32Array(box.positions.length);
  const q = [0, 0, 0];
  for (let i = 0; i < box.vertexCount; i++) {
    shapeGuimauve(box.positions[i * 3], box.positions[i * 3 + 1], box.positions[i * 3 + 2], p.exponent, q);
    placeCube(p, q, pos, i * 3);
  }
  return { positions: pos, tetrahedra: new Uint32Array(box.tetrahedra), vertexCount: box.vertexCount, tetCount: box.tetCount };
}

export function buildCubeVisual(p: CubeParams, inset: number, seg = 30): THREE.BufferGeometry {
  let g: THREE.BufferGeometry = new THREE.BoxGeometry(2, 2, 2, seg, seg, seg);
  g.deleteAttribute('normal');
  g.deleteAttribute('uv');
  g = mergeVertices(g, 1e-6);
  const pa = g.getAttribute('position') as THREE.BufferAttribute;
  const q = [0, 0, 0];
  const out = new Float32Array(3);
  for (let i = 0; i < pa.count; i++) {
    shapeGuimauve(pa.getX(i) * inset, pa.getY(i) * inset, pa.getZ(i) * inset, p.exponent, q);
    placeCube(p, q, out, 0);
    pa.setXYZ(i, out[0], out[1], out[2]);
  }
  return g;
}

// ── helpers ───────────────────────────────────────────────────────────────────

function smooth(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Ensures triangles wind outward relative to an interior point (for star-shaped solids). */
export function fixWinding(g: THREE.BufferGeometry, cx: number, cy: number, cz: number): void {
  const index = g.getIndex()!;
  const pa = g.getAttribute('position') as THREE.BufferAttribute;
  const arr = index.array as Uint32Array | Uint16Array;
  for (let f = 0; f < arr.length; f += 3) {
    const a = arr[f], b = arr[f + 1], c = arr[f + 2];
    const ax = pa.getX(a), ay = pa.getY(a), az = pa.getZ(a);
    const e1x = pa.getX(b) - ax, e1y = pa.getY(b) - ay, e1z = pa.getZ(b) - az;
    const e2x = pa.getX(c) - ax, e2y = pa.getY(c) - ay, e2z = pa.getZ(c) - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const dot = nx * (ax - cx) + ny * (ay - cy) + nz * (az - cz);
    if (dot < 0) { arr[f + 1] = c; arr[f + 2] = b; }
  }
  index.needsUpdate = true;
}

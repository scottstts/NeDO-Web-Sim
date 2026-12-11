// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NeDO Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Exact TypeScript CPU reference implementation of upstream `zhojyu/nedo`:
// - VT & EE narrowphase contact detection (`nedo/collision/hash_kernels.py`)
// - VT & EE contact barrier & smoothed Coulomb friction (`nedo/energy/kernels.py`)
// - Separating-plane Divide-and-Truncate (`nedo/collision/{dat,separators}.py`)
//
// Used as the ground-truth parity oracle for GPU self-contact & DAT shaders.

import type { CSRGraph } from '../mesh/topology.ts';
import { evalContactPotential, evalFrictionWork } from './energyRef.ts';

const SMALL_LEN_EPS = 1e-9;
const SEPARATION_EPS = 1e-6;
const FP32_EPS = 1.1920929e-7;
const ULP_FACTOR = 4.0;
const MARGIN_SCALE = 1.0 / 0.94;

export interface CpuContactSnapshot {
  refPos: Float32Array;
  vtPairs: Uint32Array; // [count * 2]: (v, f)
  vtCount: number;
  eePairs: Uint32Array; // [count * 2]: (e0, e1)
  eeCount: number;
}

function separationEps(scale: number): number {
  return Math.max(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale);
}

function isFiltered(csr: CSRGraph, row: number, target: number): boolean {
  let lo = csr.rowPtr[row];
  let hi = csr.rowPtr[row + 1];
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const val = csr.colIndices[mid];
    if (val === target) return true;
    if (val < target) lo = mid + 1;
    else hi = mid;
  }
  return false;
}

function pointSegmentClosest(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
): { x: number; y: number; z: number; t: number; d2: number } {
  const dx = bx - ax, dy = by - ay, dz = bz - az;
  const denom = dx * dx + dy * dy + dz * dz;
  let t = 0;
  if (denom > 0) {
    t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / denom));
  }
  const qx = ax + t * dx, qy = ay + t * dy, qz = az + t * dz;
  const ex = px - qx, ey = py - qy, ez = pz - qz;
  return { x: qx, y: qy, z: qz, t, d2: ex * ex + ey * ey + ez * ez };
}

export function triangleClosestPoint(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  px: number, py: number, pz: number,
): { x: number; y: number; z: number; u: number; v: number; w: number; d2: number } {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const nx = aby * acz - abz * acy;
  const ny = abz * acx - abx * acz;
  const nz = abx * acy - aby * acx;
  const areaSq = nx * nx + ny * ny + nz * nz;
  if (areaSq > 0) {
    const pax = px - ax, pay = py - ay, paz = pz - az;
    const c1x = pay * acz - paz * acy;
    const c1y = paz * acx - pax * acz;
    const c1z = pax * acy - pay * acx;
    const v = (c1x * nx + c1y * ny + c1z * nz) / areaSq;
    const c2x = aby * paz - abz * pay;
    const c2y = abz * pax - abx * paz;
    const c2z = abx * pay - aby * pax;
    const w = (c2x * nx + c2y * ny + c2z * nz) / areaSq;
    const u = 1.0 - v - w;
    if (u >= 0 && v >= 0 && w >= 0) {
      const qx = ax + v * abx + w * acx;
      const qy = ay + v * aby + w * acy;
      const qz = az + v * abz + w * acz;
      const dx = px - qx, dy = py - qy, dz = pz - qz;
      return { x: qx, y: qy, z: qz, u, v, w, d2: dx * dx + dy * dy + dz * dz };
    }
  }
  let bestX = ax, bestY = ay, bestZ = az;
  let bestU = 1, bestV = 0, bestW = 0;
  let bestD2 = (px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2;

  const sAB = pointSegmentClosest(px, py, pz, ax, ay, az, bx, by, bz);
  if (sAB.d2 < bestD2) {
    bestD2 = sAB.d2; bestX = sAB.x; bestY = sAB.y; bestZ = sAB.z;
    bestU = 1 - sAB.t; bestV = sAB.t; bestW = 0;
  }
  const sBC = pointSegmentClosest(px, py, pz, bx, by, bz, cx, cy, cz);
  if (sBC.d2 < bestD2) {
    bestD2 = sBC.d2; bestX = sBC.x; bestY = sBC.y; bestZ = sBC.z;
    bestU = 0; bestV = 1 - sBC.t; bestW = sBC.t;
  }
  const sCA = pointSegmentClosest(px, py, pz, cx, cy, cz, ax, ay, az);
  if (sCA.d2 < bestD2) {
    bestD2 = sCA.d2; bestX = sCA.x; bestY = sCA.y; bestZ = sCA.z;
    bestU = sCA.t; bestV = 0; bestW = 1 - sCA.t;
  }
  return { x: bestX, y: bestY, z: bestZ, u: bestU, v: bestV, w: bestW, d2: bestD2 };
}

export function closestEdgeEdge(
  px: number, py: number, pz: number,
  qx: number, qy: number, qz: number,
  cx: number, cy: number, cz: number,
  dx: number, dy: number, dz: number,
  eps: number,
): { s: number; t: number; sepX: number; sepY: number; sepZ: number; d2: number } {
  const ux = qx - px, uy = qy - py, uz = qz - pz;
  const vx = dx - cx, vy = dy - cy, vz = dz - cz;
  const rx = px - cx, ry = py - cy, rz = pz - cz;
  const a = ux * ux + uy * uy + uz * uz;
  const e = vx * vx + vy * vy + vz * vz;
  const f = vx * rx + vy * ry + vz * rz;
  const cDot = ux * rx + uy * ry + uz * rz;
  const b = ux * vx + uy * vy + uz * vz;

  let s = 0;
  let t = 0;
  if (a <= eps && e <= eps) {
    s = 0; t = 0;
  } else if (a <= eps) {
    s = 0;
    t = Math.max(0, Math.min(1, f / e));
  } else if (e <= eps) {
    t = 0;
    s = Math.max(0, Math.min(1, -cDot / a));
  } else {
    const denom = a * e - b * b;
    s = denom > 0 ? Math.max(0, Math.min(1, (b * f - cDot * e) / denom)) : 0;
    t = (b * s + f) / e;
    if (t < 0) {
      t = 0;
      s = Math.max(0, Math.min(1, -cDot / a));
    } else if (t > 1) {
      t = 1;
      s = Math.max(0, Math.min(1, (b - cDot) / a));
    }
  }
  const sepX = (px + s * ux) - (cx + t * vx);
  const sepY = (py + s * uy) - (cy + t * vy);
  const sepZ = (pz + s * uz) - (cz + t * vz);
  return { s, t, sepX, sepY, sepZ, d2: sepX * sepX + sepY * sepY + sepZ * sepZ };
}

/**
 * Exact narrowphase VT & EE contact detection matching upstream `nedo/collision/hash_kernels.py`.
 */
export function detectSelfContactPairsCpu(
  pos: Float32Array,
  numVerts: number,
  surfVertMask: Uint8Array,
  vertBodyIds: Uint32Array,
  vertAllowSelf: Uint8Array,
  surfFaces: Uint32Array, // [nf * 4]: a, b, c, bodyIdx
  surfEdges: Uint32Array, // [ne * 2]: u, v
  vtExcluded: CSRGraph,
  eeExcluded: CSRGraph,
  queryRadius: number,
  edgeEps: number,
  disabled?: Uint8Array,
  inactive?: Uint8Array,
  vertCollisionFilter?: Uint32Array,
): CpuContactSnapshot {
  const rSq = queryRadius * queryRadius;
  const rAabb = queryRadius + 1e-6;
  const numFaces = surfFaces.length / 4;
  const numEdges = surfEdges.length / 2;

  const isFinitePt = (x: number, y: number, z: number): boolean =>
    Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) &&
    Math.abs(x) < 1e12 && Math.abs(y) < 1e12 && Math.abs(z) < 1e12;

  // Precompute face AABBs
  const fLo = new Float32Array(numFaces * 3);
  const fHi = new Float32Array(numFaces * 3);
  const fDisabled = new Uint8Array(numFaces);
  for (let f = 0; f < numFaces; f++) {
    const aIdx = surfFaces[f * 4];
    if (disabled && disabled[aIdx] !== 0) {
      fDisabled[f] = 1;
      continue;
    }
    const a = aIdx * 3;
    const b = surfFaces[f * 4 + 1] * 3;
    const c = surfFaces[f * 4 + 2] * 3;
    if (
      !isFinitePt(pos[a], pos[a + 1], pos[a + 2]) ||
      !isFinitePt(pos[b], pos[b + 1], pos[b + 2]) ||
      !isFinitePt(pos[c], pos[c + 1], pos[c + 2])
    ) {
      fDisabled[f] = 1;
      continue;
    }
    fLo[f * 3] = Math.min(pos[a], pos[b], pos[c]);
    fLo[f * 3 + 1] = Math.min(pos[a + 1], pos[b + 1], pos[c + 1]);
    fLo[f * 3 + 2] = Math.min(pos[a + 2], pos[b + 2], pos[c + 2]);
    fHi[f * 3] = Math.max(pos[a], pos[b], pos[c]);
    fHi[f * 3 + 1] = Math.max(pos[a + 1], pos[b + 1], pos[c + 1]);
    fHi[f * 3 + 2] = Math.max(pos[a + 2], pos[b + 2], pos[c + 2]);
  }

  const vtList: number[] = [];
  for (let v = 0; v < numVerts; v++) {
    if (!surfVertMask[v]) continue;
    if (disabled && disabled[v] !== 0) continue;
    const vInact = inactive ? inactive[v] !== 0 : false;
    const allowSelf = vertAllowSelf[v] !== 0;
    const vBody = vertBodyIds[v];
    const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
    if (!isFinitePt(px, py, pz)) continue;
    const loX = px - rAabb, loY = py - rAabb, loZ = pz - rAabb;
    const hiX = px + rAabb, hiY = py + rAabb, hiZ = pz + rAabb;

    for (let f = 0; f < numFaces; f++) {
      if (fDisabled[f]) continue;
      if (!(fHi[f * 3] >= loX && fLo[f * 3] <= hiX &&
            fHi[f * 3 + 1] >= loY && fLo[f * 3 + 1] <= hiY &&
            fHi[f * 3 + 2] >= loZ && fLo[f * 3 + 2] <= hiZ)) {
        continue;
      }
      const fBody = surfFaces[f * 4 + 3];
      if (!allowSelf && fBody === vBody) continue;
      const t0 = surfFaces[f * 4];
      if (vInact && inactive && inactive[t0] !== 0) continue;
      if (fBody !== vBody && vertCollisionFilter) {
        const fA = vertCollisionFilter[v];
        const fB = vertCollisionFilter[t0];
        if (((fA & 0xffff) & (fB >>> 16)) === 0 || ((fB & 0xffff) & (fA >>> 16)) === 0) continue;
      }
      const t1 = surfFaces[f * 4 + 1];
      const t2 = surfFaces[f * 4 + 2];
      if (v === t0 || v === t1 || v === t2) continue;

      const cl = triangleClosestPoint(
        pos[t0 * 3], pos[t0 * 3 + 1], pos[t0 * 3 + 2],
        pos[t1 * 3], pos[t1 * 3 + 1], pos[t1 * 3 + 2],
        pos[t2 * 3], pos[t2 * 3 + 1], pos[t2 * 3 + 2],
        px, py, pz,
      );
      if (!(cl.d2 < rSq)) continue;
      if (isFiltered(vtExcluded, v, f)) continue;
      vtList.push(v, f);
    }
  }

  // Precompute edge AABBs
  const eLo = new Float32Array(numEdges * 3);
  const eHi = new Float32Array(numEdges * 3);
  const eDisabled = new Uint8Array(numEdges);
  for (let e = 0; e < numEdges; e++) {
    const aIdx = surfEdges[e * 2];
    if (disabled && disabled[aIdx] !== 0) {
      eDisabled[e] = 1;
      continue;
    }
    const a = aIdx * 3;
    const b = surfEdges[e * 2 + 1] * 3;
    if (
      !isFinitePt(pos[a], pos[a + 1], pos[a + 2]) ||
      !isFinitePt(pos[b], pos[b + 1], pos[b + 2])
    ) {
      eDisabled[e] = 1;
      continue;
    }
    eLo[e * 3] = Math.min(pos[a], pos[b]);
    eLo[e * 3 + 1] = Math.min(pos[a + 1], pos[b + 1]);
    eLo[e * 3 + 2] = Math.min(pos[a + 2], pos[b + 2]);
    eHi[e * 3] = Math.max(pos[a], pos[b]);
    eHi[e * 3 + 1] = Math.max(pos[a + 1], pos[b + 1]);
    eHi[e * 3 + 2] = Math.max(pos[a + 2], pos[b + 2]);
  }

  const eeList: number[] = [];
  for (let e0 = 0; e0 < numEdges; e0++) {
    if (eDisabled[e0]) continue;
    const a0 = surfEdges[e0 * 2];
    const a1 = surfEdges[e0 * 2 + 1];
    const e0Inact = inactive ? inactive[a0] !== 0 : false;
    const allowSelf = vertAllowSelf[a0] !== 0;
    const e0Body = vertBodyIds[a0];
    const loX = eLo[e0 * 3] - rAabb, loY = eLo[e0 * 3 + 1] - rAabb, loZ = eLo[e0 * 3 + 2] - rAabb;
    const hiX = eHi[e0 * 3] + rAabb, hiY = eHi[e0 * 3 + 1] + rAabb, hiZ = eHi[e0 * 3 + 2] + rAabb;

    for (let e1 = e0 + 1; e1 < numEdges; e1++) {
      if (eDisabled[e1]) continue;
      if (!(eHi[e1 * 3] >= loX && eLo[e1 * 3] <= hiX &&
            eHi[e1 * 3 + 1] >= loY && eLo[e1 * 3 + 1] <= hiY &&
            eHi[e1 * 3 + 2] >= loZ && eLo[e1 * 3 + 2] <= hiZ)) {
        continue;
      }
      const b0 = surfEdges[e1 * 2];
      if (e0Inact && inactive && inactive[b0] !== 0) continue;
      const b1 = surfEdges[e1 * 2 + 1];
      if (a0 === b0 || a0 === b1 || a1 === b0 || a1 === b1) continue;
      const e1Body = vertBodyIds[b0];
      if (!allowSelf && e1Body === e0Body) continue;
      if (e1Body !== e0Body && vertCollisionFilter) {
        const fA = vertCollisionFilter[a0];
        const fB = vertCollisionFilter[b0];
        if (((fA & 0xffff) & (fB >>> 16)) === 0 || ((fB & 0xffff) & (fA >>> 16)) === 0) continue;
      }

      const cl = closestEdgeEdge(
        pos[a0 * 3], pos[a0 * 3 + 1], pos[a0 * 3 + 2],
        pos[a1 * 3], pos[a1 * 3 + 1], pos[a1 * 3 + 2],
        pos[b0 * 3], pos[b0 * 3 + 1], pos[b0 * 3 + 2],
        pos[b1 * 3], pos[b1 * 3 + 1], pos[b1 * 3 + 2],
        edgeEps,
      );
      if (!(cl.d2 < rSq)) continue;
      if (isFiltered(eeExcluded, e0, e1)) continue;
      eeList.push(e0, e1);
    }
  }

  return {
    refPos: new Float32Array(pos),
    vtPairs: new Uint32Array(vtList),
    vtCount: vtList.length / 2,
    eePairs: new Uint32Array(eeList),
    eeCount: eeList.length / 2,
  };
}

/**
 * Exact VT & EE self/inter-body contact barrier + smoothed Coulomb friction gradients
 * matching upstream `nedo/energy/kernels.py::cloth_vt_gradient` and `cloth_ee_gradient`.
 */
export function evalSelfContactGradientsCpu(
  cand: Float32Array,
  prev: Float32Array,
  clothFriction: Float32Array,
  surfFaces: Uint32Array,
  surfEdges: Uint32Array,
  snapshot: CpuContactSnapshot,
  radius: number,
  stiffness: number,
  frictionSmooth: number,
  edgeEps: number,
  gradOut: Float32Array,
): void {
  if (stiffness <= 0) return;
  const rSq = radius * radius;

  // VT pairs
  for (let pIdx = 0; pIdx < snapshot.vtCount; pIdx++) {
    const vId = snapshot.vtPairs[pIdx * 2];
    const fId = snapshot.vtPairs[pIdx * 2 + 1];
    const t0 = surfFaces[fId * 4];
    const t1 = surfFaces[fId * 4 + 1];
    const t2 = surfFaces[fId * 4 + 2];

    const px = cand[vId * 3], py = cand[vId * 3 + 1], pz = cand[vId * 3 + 2];
    const ax = cand[t0 * 3], ay = cand[t0 * 3 + 1], az = cand[t0 * 3 + 2];
    const bx = cand[t1 * 3], by = cand[t1 * 3 + 1], bz = cand[t1 * 3 + 2];
    const cx = cand[t2 * 3], cy = cand[t2 * 3 + 1], cz = cand[t2 * 3 + 2];

    const gxLo = Math.max(Math.min(ax, bx, cx) - px, px - Math.max(ax, bx, cx), 0);
    const gyLo = Math.max(Math.min(ay, by, cy) - py, py - Math.max(ay, by, cy), 0);
    const gzLo = Math.max(Math.min(az, bz, cz) - pz, pz - Math.max(az, bz, cz), 0);
    if (gxLo * gxLo + gyLo * gyLo + gzLo * gzLo >= rSq) continue;

    const cl = triangleClosestPoint(ax, ay, az, bx, by, bz, cx, cy, cz, px, py, pz);
    const sepX = px - cl.x, sepY = py - cl.y, sepZ = pz - cl.z;
    const dist = Math.hypot(sepX, sepY, sepZ);
    if (dist <= SMALL_LEN_EPS || dist >= radius) continue;

    const nx = sepX / dist, ny = sepY / dist, nz = sepZ / dist;
    const { load } = evalContactPotential(dist, radius, stiffness);

    const w0 = 1.0, w1 = -cl.u, w2 = -cl.v, w3 = -cl.w;
    const relX = w0 * (px - prev[vId * 3]) + w1 * (ax - prev[t0 * 3]) + w2 * (bx - prev[t1 * 3]) + w3 * (cx - prev[t2 * 3]);
    const relY = w0 * (py - prev[vId * 3 + 1]) + w1 * (ay - prev[t0 * 3 + 1]) + w2 * (by - prev[t1 * 3 + 1]) + w3 * (cy - prev[t2 * 3 + 1]);
    const relZ = w0 * (pz - prev[vId * 3 + 2]) + w1 * (az - prev[t0 * 3 + 2]) + w2 * (bz - prev[t1 * 3 + 2]) + w3 * (cz - prev[t2 * 3 + 2]);

    const muF = Math.min(clothFriction[vId], clothFriction[t0]);
    const fr = evalFrictionWork(relX, relY, relZ, nx, ny, nz, muF * load, frictionSmooth);
    const fx = -load * nx + fr.gx;
    const fy = -load * ny + fr.gy;
    const fz = -load * nz + fr.gz;

    gradOut[vId * 3] += w0 * fx; gradOut[vId * 3 + 1] += w0 * fy; gradOut[vId * 3 + 2] += w0 * fz;
    gradOut[t0 * 3] += w1 * fx; gradOut[t0 * 3 + 1] += w1 * fy; gradOut[t0 * 3 + 2] += w1 * fz;
    gradOut[t1 * 3] += w2 * fx; gradOut[t1 * 3 + 1] += w2 * fy; gradOut[t1 * 3 + 2] += w2 * fz;
    gradOut[t2 * 3] += w3 * fx; gradOut[t2 * 3 + 1] += w3 * fy; gradOut[t2 * 3 + 2] += w3 * fz;
  }

  // EE pairs
  for (let pIdx = 0; pIdx < snapshot.eeCount; pIdx++) {
    const e0 = snapshot.eePairs[pIdx * 2];
    const e1 = snapshot.eePairs[pIdx * 2 + 1];
    const a0 = surfEdges[e0 * 2], a1 = surfEdges[e0 * 2 + 1];
    const b0 = surfEdges[e1 * 2], b1 = surfEdges[e1 * 2 + 1];

    const pa0x = cand[a0 * 3], pa0y = cand[a0 * 3 + 1], pa0z = cand[a0 * 3 + 2];
    const pa1x = cand[a1 * 3], pa1y = cand[a1 * 3 + 1], pa1z = cand[a1 * 3 + 2];
    const pb0x = cand[b0 * 3], pb0y = cand[b0 * 3 + 1], pb0z = cand[b0 * 3 + 2];
    const pb1x = cand[b1 * 3], pb1y = cand[b1 * 3 + 1], pb1z = cand[b1 * 3 + 2];

    const gx = Math.max(Math.min(pa0x, pa1x) - Math.max(pb0x, pb1x), Math.min(pb0x, pb1x) - Math.max(pa0x, pa1x), 0);
    const gy = Math.max(Math.min(pa0y, pa1y) - Math.max(pb0y, pb1y), Math.min(pb0y, pb1y) - Math.max(pa0y, pa1y), 0);
    const gz = Math.max(Math.min(pa0z, pa1z) - Math.max(pb0z, pb1z), Math.min(pb0z, pb1z) - Math.max(pa0z, pa1z), 0);
    if (gx * gx + gy * gy + gz * gz >= rSq) continue;

    const cl = closestEdgeEdge(pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z, edgeEps);
    const dist = Math.hypot(cl.sepX, cl.sepY, cl.sepZ);
    if (dist <= SMALL_LEN_EPS || dist >= radius) continue;

    const nx = cl.sepX / dist, ny = cl.sepY / dist, nz = cl.sepZ / dist;
    const { load } = evalContactPotential(dist, radius, stiffness);

    const w0 = 1.0 - cl.s, w1 = cl.s, w2 = cl.t - 1.0, w3 = -cl.t;
    const relX = w0 * (pa0x - prev[a0 * 3]) + w1 * (pa1x - prev[a1 * 3]) + w2 * (pb0x - prev[b0 * 3]) + w3 * (pb1x - prev[b1 * 3]);
    const relY = w0 * (pa0y - prev[a0 * 3 + 1]) + w1 * (pa1y - prev[a1 * 3 + 1]) + w2 * (pb0y - prev[b0 * 3 + 1]) + w3 * (pb1y - prev[b1 * 3 + 1]);
    const relZ = w0 * (pa0z - prev[a0 * 3 + 2]) + w1 * (pa1z - prev[a1 * 3 + 2]) + w2 * (pb0z - prev[b0 * 3 + 2]) + w3 * (pb1z - prev[b1 * 3 + 2]);

    const muF = Math.min(clothFriction[a0], clothFriction[b0]);
    const fr = evalFrictionWork(relX, relY, relZ, nx, ny, nz, muF * load, frictionSmooth);
    const fx = -load * nx + fr.gx;
    const fy = -load * ny + fr.gy;
    const fz = -load * nz + fr.gz;

    gradOut[a0 * 3] += w0 * fx; gradOut[a0 * 3 + 1] += w0 * fy; gradOut[a0 * 3 + 2] += w0 * fz;
    gradOut[a1 * 3] += w1 * fx; gradOut[a1 * 3 + 1] += w1 * fy; gradOut[a1 * 3 + 2] += w1 * fz;
    gradOut[b0 * 3] += w2 * fx; gradOut[b0 * 3 + 1] += w2 * fy; gradOut[b0 * 3 + 2] += w2 * fz;
    gradOut[b1 * 3] += w3 * fx; gradOut[b1 * 3 + 1] += w3 * fy; gradOut[b1 * 3 + 2] += w3 * fz;
  }
}

interface SepResult {
  valid: boolean;
  nx: number; ny: number; nz: number;
  sx: number; sy: number; sz: number;
  gap: number;
}

function certifyVt(
  rx: number, ry: number, rz: number,
  vx: number, vy: number, vz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): SepResult {
  const l = Math.hypot(rx, ry, rz);
  if (l <= SMALL_LEN_EPS) return { valid: false, nx: 0, ny: 0, nz: 0, sx: ax, sy: ay, sz: az, gap: 0 };
  const nx = rx / l, ny = ry / l, nz = rz / l;
  const pv = nx * (vx - ax) + ny * (vy - ay) + nz * (vz - az);
  let negMax = 0, sx = ax, sy = ay, sz = az;
  const pb = nx * (bx - ax) + ny * (by - ay) + nz * (bz - az);
  if (pb > negMax) { negMax = pb; sx = bx; sy = by; sz = bz; }
  const pc = nx * (cx - ax) + ny * (cy - ay) + nz * (cz - az);
  if (pc > negMax) { negMax = pc; sx = cx; sy = cy; sz = cz; }
  const gap = pv - negMax;
  return { valid: gap > 0, nx, ny, nz, sx, sy, sz, gap };
}

function certifyVtUnoriented(
  rx: number, ry: number, rz: number,
  vx: number, vy: number, vz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): SepResult {
  const r1 = certifyVt(rx, ry, rz, vx, vy, vz, ax, ay, az, bx, by, bz, cx, cy, cz);
  if (r1.valid) return r1;
  return certifyVt(-rx, -ry, -rz, vx, vy, vz, ax, ay, az, bx, by, bz, cx, cy, cz);
}

function certifyEe(
  rx: number, ry: number, rz: number,
  a0x: number, a0y: number, a0z: number,
  a1x: number, a1y: number, a1z: number,
  b0x: number, b0y: number, b0z: number,
  b1x: number, b1y: number, b1z: number,
): SepResult {
  const l = Math.hypot(rx, ry, rz);
  if (l <= SMALL_LEN_EPS) return { valid: false, nx: 0, ny: 0, nz: 0, sx: b0x, sy: b0y, sz: b0z, gap: 0 };
  const nx = rx / l, ny = ry / l, nz = rz / l;
  const pa0 = nx * (a0x - b0x) + ny * (a0y - b0y) + nz * (a0z - b0z);
  const pa1 = nx * (a1x - b0x) + ny * (a1y - b0y) + nz * (a1z - b0z);
  const posMin = Math.min(pa0, pa1);
  let negMax = 0, sx = b0x, sy = b0y, sz = b0z;
  const pb1 = nx * (b1x - b0x) + ny * (b1y - b0y) + nz * (b1z - b0z);
  if (pb1 > negMax) { negMax = pb1; sx = b1x; sy = b1y; sz = b1z; }
  const gap = posMin - negMax;
  return { valid: gap > 0, nx, ny, nz, sx, sy, sz, gap };
}

function certifyEeUnoriented(
  rx: number, ry: number, rz: number,
  a0x: number, a0y: number, a0z: number,
  a1x: number, a1y: number, a1z: number,
  b0x: number, b0y: number, b0z: number,
  b1x: number, b1y: number, b1z: number,
): SepResult {
  const r1 = certifyEe(rx, ry, rz, a0x, a0y, a0z, a1x, a1y, a1z, b0x, b0y, b0z, b1x, b1y, b1z);
  if (r1.valid) return r1;
  return certifyEe(-rx, -ry, -rz, a0x, a0y, a0z, a1x, a1y, a1z, b0x, b0y, b0z, b1x, b1y, b1z);
}

function featureCross(ux: number, uy: number, uz: number, vx: number, vy: number, vz: number): [number, number, number] {
  const u2 = ux * ux + uy * uy + uz * uz;
  const v2 = vx * vx + vy * vy + vz * vz;
  if (u2 <= SMALL_LEN_EPS * SMALL_LEN_EPS || v2 <= SMALL_LEN_EPS * SMALL_LEN_EPS) return [0, 0, 0];
  const cx = uy * vz - uz * vy;
  const cy = uz * vx - ux * vz;
  const cz = ux * vy - uy * vx;
  const c2 = cx * cx + cy * cy + cz * cz;
  if (c2 <= 1e-8 * u2 * v2) return [0, 0, 0];
  const inv = 1 / Math.sqrt(c2);
  return [cx * inv, cy * inv, cz * inv];
}

function closestOnSegment(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
): [number, number, number] {
  const dx = bx - ax, dy = by - ay, dz = bz - az;
  const d2 = dx * dx + dy * dy + dz * dz;
  if (d2 <= SMALL_LEN_EPS * SMALL_LEN_EPS) return [ax, ay, az];
  const pa2 = (px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2;
  const pb2 = (px - bx) ** 2 + (py - by) ** 2 + (pz - bz) ** 2;
  if (pa2 <= pb2) {
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / d2));
    return [ax + t * dx, ay + t * dy, az + t * dz];
  }
  const t = Math.max(0, Math.min(1, ((px - bx) * (-dx) + (py - by) * (-dy) + (pz - bz) * (-dz)) / d2));
  return [bx - t * dx, by - t * dy, bz - t * dz];
}

function planeTruncationT(
  vx: number, vy: number, vz: number,
  dvx: number, dvy: number, dvz: number,
  nx: number, ny: number, nz: number,
  dx: number, dy: number, dz: number,
  gamma: number,
  minDist: number,
): number {
  const s0 = nx * (vx - dx) + ny * (vy - dy) + nz * (vz - dz) - minDist;
  const s1 = s0 + nx * dvx + ny * dvy + nz * dvz;
  if (s0 < 0) return s1 >= s0 ? 1.0 : 0.0;
  if (s1 >= 0) return 1.0;
  return Math.max(0, Math.min(1, (s0 / (s0 - s1)) * gamma));
}

function clipVertex(
  fractions: Float32Array,
  vid: number,
  vx: number, vy: number, vz: number,
  dvx: number, dvy: number, dvz: number,
  nx: number, ny: number, nz: number,
  px: number, py: number, pz: number,
  gamma: number,
  eps: number,
): void {
  const t = planeTruncationT(vx, vy, vz, dvx, dvy, dvz, nx, ny, nz, px, py, pz, gamma, eps);
  if (t < fractions[vid]) fractions[vid] = t;
}

export interface CpuTetDatGuard {
  /** Tetrahedra as vertex-index quadruples. */
  tets: Uint32Array;
  /** Row-major Dm_inv per tet, 9 floats each (same layout as the GPU tetData rows). */
  tetDmInv: Float32Array;
  /** Minimum protected Jacobian ratio J = det(F). */
  minJacobian: number;
}

function det3(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): number {
  return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
}

/**
 * CPU mirror of `datTruncateTet.wgsl`: exact cubic J(s) = det(F(current + s * disp))
 * truncation with the same two-threshold hysteresis, Bernstein early-out, and
 * critical-point monotone bisection. Min-reduces the safe fraction into all four
 * vertices of each tet, exactly like the GPU atomicMin. Without this the CPU
 * reference had no tet-inversion truncation at all (only the soft energy barrier),
 * so CPU and GPU diverged structurally whenever the guard engaged.
 */
export function applyTetDatTruncationCpu(
  fractions: Float32Array,
  current: Float32Array,
  disp: Float32Array,
  guard: CpuTetDatGuard,
  gamma: number,
): void {
  const { tets, tetDmInv, minJacobian: jMin } = guard;
  const jFloor = Math.max(0.005, jMin * 0.1);
  const numTets = tets.length / 4;
  for (let t = 0; t < numTets; t++) {
    const i0 = tets[t * 4], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
    const x0 = current[i0 * 3], y0 = current[i0 * 3 + 1], z0 = current[i0 * 3 + 2];
    const a0x = current[i1 * 3] - x0, a0y = current[i1 * 3 + 1] - y0, a0z = current[i1 * 3 + 2] - z0;
    const b0x = current[i2 * 3] - x0, b0y = current[i2 * 3 + 1] - y0, b0z = current[i2 * 3 + 2] - z0;
    const c0x = current[i3 * 3] - x0, c0y = current[i3 * 3 + 1] - y0, c0z = current[i3 * 3 + 2] - z0;
    const d0x = disp[i0 * 3], d0y = disp[i0 * 3 + 1], d0z = disp[i0 * 3 + 2];
    const dax = disp[i1 * 3] - d0x, day = disp[i1 * 3 + 1] - d0y, daz = disp[i1 * 3 + 2] - d0z;
    const dbx = disp[i2 * 3] - d0x, dby = disp[i2 * 3 + 1] - d0y, dbz = disp[i2 * 3 + 2] - d0z;
    const dcx = disp[i3 * 3] - d0x, dcy = disp[i3 * 3 + 1] - d0y, dcz = disp[i3 * 3 + 2] - d0z;
    if (dax * dax + day * day + daz * daz + dbx * dbx + dby * dby + dbz * dbz + dcx * dcx + dcy * dcy + dcz * dcz < 1e-24) {
      continue;
    }
    const m = t * 9;
    const invRestDet6 = det3(
      tetDmInv[m], tetDmInv[m + 1], tetDmInv[m + 2],
      tetDmInv[m + 3], tetDmInv[m + 4], tetDmInv[m + 5],
      tetDmInv[m + 6], tetDmInv[m + 7], tetDmInv[m + 8],
    );
    if (!(invRestDet6 > 0)) continue;

    const k0 = det3(a0x, a0y, a0z, b0x, b0y, b0z, c0x, c0y, c0z) * invRestDet6;
    // Already inverted / severely collapsed: let the soft barrier pop it back freely.
    if (k0 <= jFloor) continue;
    const k1 = (det3(dax, day, daz, b0x, b0y, b0z, c0x, c0y, c0z)
      + det3(a0x, a0y, a0z, dbx, dby, dbz, c0x, c0y, c0z)
      + det3(a0x, a0y, a0z, b0x, b0y, b0z, dcx, dcy, dcz)) * invRestDet6;
    const k2 = (det3(dax, day, daz, dbx, dby, dbz, c0x, c0y, c0z)
      + det3(dax, day, daz, b0x, b0y, b0z, dcx, dcy, dcz)
      + det3(a0x, a0y, a0z, dbx, dby, dbz, dcx, dcy, dcz)) * invRestDet6;
    const k3 = det3(dax, day, daz, dbx, dby, dbz, dcx, dcy, dcz) * invRestDet6;

    const targetJ = k0 > jMin + 1e-4 ? jMin : jFloor;
    const bz1 = k0 + k1 / 3;
    const bz2 = k0 + (2 * k1) / 3 + k2 / 3;
    const bz3 = k0 + k1 + k2 + k3;
    if (Math.min(k0, bz1, bz2, bz3) >= targetJ) continue;

    const evalCubic = (s: number): number => ((k3 * s + k2) * s + k1) * s + k0;
    const pts = [0];
    const qa = 3 * k3, qb = 2 * k2, qc = k1;
    let rA = -1, rB = -1;
    if (Math.abs(qa) > 1e-12) {
      const disc = qb * qb - 4 * qa * qc;
      if (disc >= 0) {
        const sq = Math.sqrt(disc);
        const inv2a = 0.5 / qa;
        const t1 = (-qb - sq) * inv2a;
        const t2 = (-qb + sq) * inv2a;
        rA = Math.min(t1, t2);
        rB = Math.max(t1, t2);
      }
    } else if (Math.abs(qb) > 1e-12) {
      rA = -qc / qb;
    }
    if (rA > 1e-6 && rA < 1 - 1e-6) pts.push(rA);
    if (rB > 1e-6 && rB < 1 - 1e-6 && rB > rA + 1e-6) pts.push(rB);
    pts.push(1);

    let tSafe = 1;
    for (let sIdx = 0; sIdx + 1 < pts.length; sIdx++) {
      const u0 = pts[sIdx], u1 = pts[sIdx + 1];
      if (evalCubic(u1) < targetJ) {
        let lo = u0, hi = u1;
        for (let it = 0; it < 12; it++) {
          const mid = 0.5 * (lo + hi);
          if (evalCubic(mid) >= targetJ) lo = mid;
          else hi = mid;
        }
        tSafe = Math.max(0, Math.min(1, lo * gamma));
        break;
      }
    }
    if (tSafe < 1) {
      if (tSafe < fractions[i0]) fractions[i0] = tSafe;
      if (tSafe < fractions[i1]) fractions[i1] = tSafe;
      if (tSafe < fractions[i2]) fractions[i2] = tSafe;
      if (tSafe < fractions[i3]) fractions[i3] = tSafe;
    }
  }
}

/**
 * Exact VT + EE separating-plane DAT projection + snapshot sphere budget matching upstream
 * `nedo/collision/{dat,separators}.py`, plus Tet-DAT inversion truncation mirroring
 * `datTruncateTet.wgsl` when `tetGuard` is given (GPU parity).
 * Modifies `current` in place and returns whether a contact snapshot refresh is needed.
 */
export function datProjectCpu(
  current: Float32Array,
  proposed: Float32Array,
  pinned: Uint8Array,
  surfFaces: Uint32Array,
  surfEdges: Uint32Array,
  snapshot: CpuContactSnapshot | null,
  gamma: number,
  budgetRadius: number,
  colliderProject?: (vid: number, cx: number, cy: number, cz: number, disp: Float32Array, offset: number) => void,
  tetGuard?: CpuTetDatGuard | null,
  surfaceColliderProject?: (current: Float32Array, disp: Float32Array) => void,
  rigidDatTruncate?: (current: Float32Array, disp: Float32Array, fractions: Float32Array) => void,
  pinSweepOptions?: { enable: boolean; clampPinBudget: boolean; kinDriven?: Uint8Array },
): boolean {
  const N = current.length / 3;
  const disp = new Float32Array(N * 3);
  const fractions = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const o = i * 3;
    const dx = proposed[o] - current[o];
    const dy = proposed[o + 1] - current[o + 1];
    const dz = proposed[o + 2] - current[o + 2];
    disp[o] = dx; disp[o + 1] = dy; disp[o + 2] = dz;
    if (!pinned[i] && colliderProject) {
      colliderProject(i, current[o], current[o + 1], current[o + 2], disp, o);
    }
    fractions[i] = 1.0;
  }

  if (surfaceColliderProject) {
    surfaceColliderProject(current, disp);
  }

  // Swept moving-pinned-vertex vs free-cloth push (mirrors datPinSweep.wgsl):
  // Moving pinned vertices are Dirichlet BCs (frac = 1.0) and cannot truncate behind a static separating plane;
  // carry adjacent free cloth ahead of their swept path so moving collars/cuffs never pierce free cloth layers.
  if (snapshot && pinSweepOptions?.enable) {
    const kinDriven = pinSweepOptions.kinDriven;
    const isDrv = (vid: number): boolean => pinned[vid] !== 0 || (kinDriven !== undefined && kinDriven[vid] !== 0);
    // On retry sweeps (clampPinBudget), cap pinned step to 0.75 * budgetRadius so free cloth has
    // 25% headroom inside budgetRadius for tangential sliding + clearance without being overtaken!
    const pinMaxStep = pinSweepOptions.clampPinBudget && budgetRadius > 0 ? budgetRadius * 0.75 : 0;
    const capDisp = (dx: number, dy: number, dz: number, maxLen: number): [number, number, number] => {
      if (maxLen > 0) {
        const lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq > maxLen * maxLen) {
          const s = maxLen / Math.sqrt(lenSq);
          return [dx * s, dy * s, dz * s];
        }
      }
      return [dx, dy, dz];
    };
    const capPinDisp = (dx: number, dy: number, dz: number): [number, number, number] => capDisp(dx, dy, dz, pinMaxStep);
    const capFreeDisp = (dx: number, dy: number, dz: number): [number, number, number] => capDisp(dx, dy, dz, budgetRadius);
    // Component-wise posMax - negMax accumulation (bit-for-bit deterministic, zero under-push,
    // exact L-corner clearance, and pinch-safe cancellation on opposing walls; mirrors atomicMax in WGSL).
    const pushPos = new Float32Array(N * 3);
    const pushNeg = new Float32Array(N * 3);
    let anyPush = false;
    const accumPush = (vid: number, nx: number, ny: number, nz: number, need: number) => {
      if (need <= 0 || isDrv(vid)) return;
      const px = nx * need, py = ny * need, pz = nz * need;
      const o = vid * 3;
      if (px > pushPos[o]) pushPos[o] = px;
      if (-px > pushNeg[o]) pushNeg[o] = -px;
      if (py > pushPos[o + 1]) pushPos[o + 1] = py;
      if (-py > pushNeg[o + 1]) pushNeg[o + 1] = -py;
      if (pz > pushPos[o + 2]) pushPos[o + 2] = pz;
      if (-pz > pushNeg[o + 2]) pushNeg[o + 2] = -pz;
      anyPush = true;
    };

    // VT moving-pin / collider-driven sweep
    for (let pIdx = 0; pIdx < snapshot.vtCount; pIdx++) {
      const v: number = snapshot.vtPairs[pIdx * 2];
      const f: number = snapshot.vtPairs[pIdx * 2 + 1];
      const t0 = surfFaces[f * 4], t1 = surfFaces[f * 4 + 1], t2 = surfFaces[f * 4 + 2];
      const vPin = pinned[v] !== 0;
      const p0Pin = pinned[t0] !== 0, p1Pin = pinned[t1] !== 0, p2Pin = pinned[t2] !== 0;
      const vDrv = isDrv(v);
      const p0Drv = isDrv(t0), p1Drv = isDrv(t1), p2Drv = isDrv(t2);
      if (vDrv && p0Drv && p1Drv && p2Drv) continue;

      const dvx = disp[v * 3], dvy = disp[v * 3 + 1], dvz = disp[v * 3 + 2];
      const dt0x = disp[t0 * 3], dt0y = disp[t0 * 3 + 1], dt0z = disp[t0 * 3 + 2];
      const dt1x = disp[t1 * 3], dt1y = disp[t1 * 3 + 1], dt1z = disp[t1 * 3 + 2];
      const dt2x = disp[t2 * 3], dt2y = disp[t2 * 3 + 1], dt2z = disp[t2 * 3 + 2];
      const dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
      const dt02 = dt0x * dt0x + dt0y * dt0y + dt0z * dt0z;
      const dt12 = dt1x * dt1x + dt1y * dt1y + dt1z * dt1z;
      const dt22 = dt2x * dt2x + dt2y * dt2y + dt2z * dt2z;
      const anyDrvOnV = vDrv && dv2 > 0;
      const anyDrvOnT = (p0Drv && dt02 > 0) || (p1Drv && dt12 > 0) || (p2Drv && dt22 > 0);
      if (!anyDrvOnV && !anyDrvOnT) continue;

      const pvx = current[v * 3], pvy = current[v * 3 + 1], pvz = current[v * 3 + 2];
      const p0x = current[t0 * 3], p0y = current[t0 * 3 + 1], p0z = current[t0 * 3 + 2];
      const p1x = current[t1 * 3], p1y = current[t1 * 3 + 1], p1z = current[t1 * 3 + 2];
      const p2x = current[t2 * 3], p2y = current[t2 * 3 + 1], p2z = current[t2 * 3 + 2];

      const [evx, evy, evz] = vPin ? capPinDisp(dvx, dvy, dvz) : capFreeDisp(dvx, dvy, dvz);
      const [et0x, et0y, et0z] = p0Pin ? capPinDisp(dt0x, dt0y, dt0z) : capFreeDisp(dt0x, dt0y, dt0z);
      const [et1x, et1y, et1z] = p1Pin ? capPinDisp(dt1x, dt1y, dt1z) : capFreeDisp(dt1x, dt1y, dt1z);
      const [et2x, et2y, et2z] = p2Pin ? capPinDisp(dt2x, dt2y, dt2z) : capFreeDisp(dt2x, dt2y, dt2z);

      // Swept AABB overlap reject so side-neighbor triangles outside the swept path never apply spurious sideways nudges
      const vLoX = Math.min(pvx, pvx + evx), vHiX = Math.max(pvx, pvx + evx);
      const vLoY = Math.min(pvy, pvy + evy), vHiY = Math.max(pvy, pvy + evy);
      const vLoZ = Math.min(pvz, pvz + evz), vHiZ = Math.max(pvz, pvz + evz);
      const tLoX = Math.min(p0x, p1x, p2x, p0x + et0x, p1x + et1x, p2x + et2x);
      const tHiX = Math.max(p0x, p1x, p2x, p0x + et0x, p1x + et1x, p2x + et2x);
      const tLoY = Math.min(p0y, p1y, p2y, p0y + et0y, p1y + et1y, p2y + et2y);
      const tHiY = Math.max(p0y, p1y, p2y, p0y + et0y, p1y + et1y, p2y + et2y);
      const tLoZ = Math.min(p0z, p1z, p2z, p0z + et0z, p1z + et1z, p2z + et2z);
      const tHiZ = Math.max(p0z, p1z, p2z, p0z + et0z, p1z + et1z, p2z + et2z);
      const aabbSlack = 5e-4;
      if (vHiX + aabbSlack < tLoX || tHiX + aabbSlack < vLoX ||
          vHiY + aabbSlack < tLoY || tHiY + aabbSlack < vLoY ||
          vHiZ + aabbSlack < tLoZ || tHiZ + aabbSlack < vLoZ) {
        continue;
      }

      const pairScale = Math.max(
        1.0,
        Math.abs(pvx), Math.abs(pvy), Math.abs(pvz),
        Math.abs(p0x), Math.abs(p0y), Math.abs(p0z),
        Math.abs(p1x), Math.abs(p1y), Math.abs(p1z),
        Math.abs(p2x), Math.abs(p2y), Math.abs(p2z),
      );
      const eps = separationEps(pairScale);

      const cl = triangleClosestPoint(p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z, pvx, pvy, pvz);
      let best = certifyVtUnoriented(pvx - cl.x, pvy - cl.y, pvz - cl.z, pvx, pvy, pvz, p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z);
      if (!best.valid) best.gap = 0;
      if (!best.valid || best.gap < 2.0 * eps) {
        const [fnx, fny, fnz] = featureCross(p1x - p0x, p1y - p0y, p1z - p0z, p2x - p0x, p2y - p0y, p2z - p0z);
        const axes: [number, number, number][] = [
          [fnx, fny, fnz],
          [fny * (p1z - p0z) - fnz * (p1y - p0y), fnz * (p1x - p0x) - fnx * (p1z - p0z), fnx * (p1y - p0y) - fny * (p1x - p0x)],
          [fny * (p2z - p0z) - fnz * (p2y - p0y), fnz * (p2x - p0x) - fnx * (p2z - p0z), fnx * (p2y - p0y) - fny * (p2x - p0x)],
          [fny * (p2z - p1z) - fnz * (p2y - p1y), fnz * (p2x - p1x) - fnx * (p2z - p1z), fnx * (p2y - p1y) - fny * (p2x - p1x)],
        ];
        for (const [ax, ay, az] of axes) {
          const cand = certifyVtUnoriented(ax, ay, az, pvx, pvy, pvz, p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z);
          if (cand.valid && cand.gap > best.gap) best = cand;
        }
      }
      if (!best.valid || best.gap <= 0) continue;

      const margin = Math.max(2.0 * eps, Math.min(best.gap * (1.0 - gamma), 2e-4));
      const nx = best.nx, ny = best.ny, nz = best.nz;

      if (anyDrvOnV && (!p0Drv || !p1Drv || !p2Drv)) {
        if (nx * evx + ny * evy + nz * evz < 0) {
          const vNextProj = nx * (pvx + evx) + ny * (pvy + evy) + nz * (pvz + evz);
          if (!p0Drv) accumPush(t0, -nx, -ny, -nz, (nx * (p0x + et0x) + ny * (p0y + et0y) + nz * (p0z + et0z)) - (vNextProj - margin));
          if (!p1Drv) accumPush(t1, -nx, -ny, -nz, (nx * (p1x + et1x) + ny * (p1y + et1y) + nz * (p1z + et1z)) - (vNextProj - margin));
          if (!p2Drv) accumPush(t2, -nx, -ny, -nz, (nx * (p2x + et2x) + ny * (p2y + et2y) + nz * (p2z + et2z)) - (vNextProj - margin));
        }
      }
      if (!vDrv && anyDrvOnT) {
        let drvMaxProj = -Infinity;
        let approaching = false;
        if (p0Drv) {
          if (nx * et0x + ny * et0y + nz * et0z > 0) approaching = true;
          drvMaxProj = Math.max(drvMaxProj, nx * (p0x + et0x) + ny * (p0y + et0y) + nz * (p0z + et0z));
        }
        if (p1Drv) {
          if (nx * et1x + ny * et1y + nz * et1z > 0) approaching = true;
          drvMaxProj = Math.max(drvMaxProj, nx * (p1x + et1x) + ny * (p1y + et1y) + nz * (p1z + et1z));
        }
        if (p2Drv) {
          if (nx * et2x + ny * et2y + nz * et2z > 0) approaching = true;
          drvMaxProj = Math.max(drvMaxProj, nx * (p2x + et2x) + ny * (p2y + et2y) + nz * (p2z + et2z));
        }
        if (approaching) {
          const vEndProj = nx * (pvx + evx) + ny * (pvy + evy) + nz * (pvz + evz);
          accumPush(v, nx, ny, nz, (drvMaxProj + margin) - vEndProj);
        }
      }
    }

    // EE moving-pin / collider-driven sweep
    for (let pIdx = 0; pIdx < snapshot.eeCount; pIdx++) {
      const e0: number = snapshot.eePairs[pIdx * 2];
      const e1: number = snapshot.eePairs[pIdx * 2 + 1];
      const a0 = surfEdges[e0 * 2], a1 = surfEdges[e0 * 2 + 1];
      const b0 = surfEdges[e1 * 2], b1 = surfEdges[e1 * 2 + 1];
      const a0Pin = pinned[a0] !== 0, a1Pin = pinned[a1] !== 0;
      const b0Pin = pinned[b0] !== 0, b1Pin = pinned[b1] !== 0;
      const a0Drv = isDrv(a0), a1Drv = isDrv(a1);
      const b0Drv = isDrv(b0), b1Drv = isDrv(b1);
      if (a0Drv && a1Drv && b0Drv && b1Drv) continue;

      const da0x = disp[a0 * 3], da0y = disp[a0 * 3 + 1], da0z = disp[a0 * 3 + 2];
      const da1x = disp[a1 * 3], da1y = disp[a1 * 3 + 1], da1z = disp[a1 * 3 + 2];
      const db0x = disp[b0 * 3], db0y = disp[b0 * 3 + 1], db0z = disp[b0 * 3 + 2];
      const db1x = disp[b1 * 3], db1y = disp[b1 * 3 + 1], db1z = disp[b1 * 3 + 2];
      const anyDrvOnA = (a0Drv && da0x * da0x + da0y * da0y + da0z * da0z > 0) || (a1Drv && da1x * da1x + da1y * da1y + da1z * da1z > 0);
      const anyDrvOnB = (b0Drv && db0x * db0x + db0y * db0y + db0z * db0z > 0) || (b1Drv && db1x * db1x + db1y * db1y + db1z * db1z > 0);
      if (!anyDrvOnA && !anyDrvOnB) continue;

      const pa0x = current[a0 * 3], pa0y = current[a0 * 3 + 1], pa0z = current[a0 * 3 + 2];
      const pa1x = current[a1 * 3], pa1y = current[a1 * 3 + 1], pa1z = current[a1 * 3 + 2];
      const pb0x = current[b0 * 3], pb0y = current[b0 * 3 + 1], pb0z = current[b0 * 3 + 2];
      const pb1x = current[b1 * 3], pb1y = current[b1 * 3 + 1], pb1z = current[b1 * 3 + 2];

      const [ea0x, ea0y, ea0z] = a0Pin ? capPinDisp(da0x, da0y, da0z) : capFreeDisp(da0x, da0y, da0z);
      const [ea1x, ea1y, ea1z] = a1Pin ? capPinDisp(da1x, da1y, da1z) : capFreeDisp(da1x, da1y, da1z);
      const [eb0x, eb0y, eb0z] = b0Pin ? capPinDisp(db0x, db0y, db0z) : capFreeDisp(db0x, db0y, db0z);
      const [eb1x, eb1y, eb1z] = b1Pin ? capPinDisp(db1x, db1y, db1z) : capFreeDisp(db1x, db1y, db1z);

      const aLoX = Math.min(pa0x, pa1x, pa0x + ea0x, pa1x + ea1x);
      const aHiX = Math.max(pa0x, pa1x, pa0x + ea0x, pa1x + ea1x);
      const aLoY = Math.min(pa0y, pa1y, pa0y + ea0y, pa1y + ea1y);
      const aHiY = Math.max(pa0y, pa1y, pa0y + ea0y, pa1y + ea1y);
      const aLoZ = Math.min(pa0z, pa1z, pa0z + ea0z, pa1z + ea1z);
      const aHiZ = Math.max(pa0z, pa1z, pa0z + ea0z, pa1z + ea1z);
      const bLoX = Math.min(pb0x, pb1x, pb0x + eb0x, pb1x + eb1x);
      const bHiX = Math.max(pb0x, pb1x, pb0x + eb0x, pb1x + eb1x);
      const bLoY = Math.min(pb0y, pb1y, pb0y + eb0y, pb1y + eb1y);
      const bHiY = Math.max(pb0y, pb1y, pb0y + eb0y, pb1y + eb1y);
      const bLoZ = Math.min(pb0z, pb1z, pb0z + eb0z, pb1z + eb1z);
      const bHiZ = Math.max(pb0z, pb1z, pb0z + eb0z, pb1z + eb1z);
      const aabbSlack = 5e-4;
      if (aHiX + aabbSlack < bLoX || bHiX + aabbSlack < aLoX ||
          aHiY + aabbSlack < bLoY || bHiY + aabbSlack < aLoY ||
          aHiZ + aabbSlack < bLoZ || bHiZ + aabbSlack < aLoZ) {
        continue;
      }

      const pairScale = Math.max(
        1.0,
        Math.abs(pa0x), Math.abs(pa0y), Math.abs(pa0z),
        Math.abs(pa1x), Math.abs(pa1y), Math.abs(pa1z),
        Math.abs(pb0x), Math.abs(pb0y), Math.abs(pb0z),
        Math.abs(pb1x), Math.abs(pb1y), Math.abs(pb1z),
      );
      const eps = separationEps(pairScale);

      const dax = pa1x - pa0x, day = pa1y - pa0y, daz = pa1z - pa0z;
      const dbx = pb1x - pb0x, dby = pb1y - pb0y, dbz = pb1z - pb0z;
      const st = closestEdgeEdge(pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z, SMALL_LEN_EPS * SMALL_LEN_EPS);
      const a0x = st.sepX, a0y = st.sepY, a0z = st.sepZ;
      let best = certifyEeUnoriented(a0x, a0y, a0z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
      if (!best.valid) best.gap = 0;
      if (!best.valid || best.gap < 2.0 * eps) {
        const da2 = dax * dax + day * day + daz * daz;
        const db2 = dbx * dbx + dby * dby + dbz * dbz;
        const crAxis = featureCross(dbx, dby, dbz, dax, day, daz);
        const c2 = closestOnSegment(pa0x, pa0y, pa0z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
        const c3 = closestOnSegment(pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
        const c4 = closestOnSegment(pb0x, pb0y, pb0z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z);
        const c5 = closestOnSegment(pb1x, pb1y, pb1z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z);
        const dotA = da2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? (a0x * dax + a0y * day + a0z * daz) / da2 : 0;
        const dotB = db2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? (a0x * dbx + a0y * dby + a0z * dbz) / db2 : 0;
        const axes: [number, number, number][] = [
          crAxis,
          [pa0x - c2[0], pa0y - c2[1], pa0z - c2[2]],
          [pa1x - c3[0], pa1y - c3[1], pa1z - c3[2]],
          [c4[0] - pb0x, c4[1] - pb0y, c4[2] - pb0z],
          [c5[0] - pb1x, c5[1] - pb1y, c5[2] - pb1z],
          da2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? [a0x - dotA * dax, a0y - dotA * day, a0z - dotA * daz] : [0, 0, 0],
          db2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? [a0x - dotB * dbx, a0y - dotB * dby, a0z - dotB * dbz] : [0, 0, 0],
        ];
        for (const [ax, ay, az] of axes) {
          const cand = certifyEeUnoriented(ax, ay, az, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
          if (cand.valid && cand.gap > best.gap) best = cand;
        }
      }
      if (!best.valid || best.gap <= 0) continue;

      const margin = Math.max(2.0 * eps, Math.min(best.gap * (1.0 - gamma), 2e-4));
      const nx = best.nx, ny = best.ny, nz = best.nz;

      if (anyDrvOnA && (!b0Drv || !b1Drv)) {
        let aMinProj = Infinity;
        let approaching = false;
        if (a0Drv) {
          if (nx * ea0x + ny * ea0y + nz * ea0z < 0) approaching = true;
          aMinProj = Math.min(aMinProj, nx * (pa0x + ea0x) + ny * (pa0y + ea0y) + nz * (pa0z + ea0z));
        }
        if (a1Drv) {
          if (nx * ea1x + ny * ea1y + nz * ea1z < 0) approaching = true;
          aMinProj = Math.min(aMinProj, nx * (pa1x + ea1x) + ny * (pa1y + ea1y) + nz * (pa1z + ea1z));
        }
        if (approaching) {
          if (!b0Drv) accumPush(b0, -nx, -ny, -nz, (nx * (pb0x + eb0x) + ny * (pb0y + eb0y) + nz * (pb0z + eb0z)) - (aMinProj - margin));
          if (!b1Drv) accumPush(b1, -nx, -ny, -nz, (nx * (pb1x + eb1x) + ny * (pb1y + eb1y) + nz * (pb1z + eb1z)) - (aMinProj - margin));
        }
      }
      if (anyDrvOnB && (!a0Drv || !a1Drv)) {
        let bMaxProj = -Infinity;
        let approaching = false;
        if (b0Drv) {
          if (nx * eb0x + ny * eb0y + nz * eb0z > 0) approaching = true;
          bMaxProj = Math.max(bMaxProj, nx * (pb0x + eb0x) + ny * (pb0y + eb0y) + nz * (pb0z + eb0z));
        }
        if (b1Drv) {
          if (nx * eb1x + ny * eb1y + nz * eb1z > 0) approaching = true;
          bMaxProj = Math.max(bMaxProj, nx * (pb1x + eb1x) + ny * (pb1y + eb1y) + nz * (pb1z + eb1z));
        }
        if (approaching) {
          if (!a0Drv) accumPush(a0, nx, ny, nz, (bMaxProj + margin) - (nx * (pa0x + ea0x) + ny * (pa0y + ea0y) + nz * (pa0z + ea0z)));
          if (!a1Drv) accumPush(a1, nx, ny, nz, (bMaxProj + margin) - (nx * (pa1x + ea1x) + ny * (pa1y + ea1y) + nz * (pa1z + ea1z)));
        }
      }
    }

    if (anyPush) {
      for (let i = 0; i < N; i++) {
        if (isDrv(i)) continue;
        const o = i * 3;
        const dx = pushPos[o] - pushNeg[o];
        const dy = pushPos[o + 1] - pushNeg[o + 1];
        const dz = pushPos[o + 2] - pushNeg[o + 2];
        if (dx !== 0 || dy !== 0 || dz !== 0) {
          disp[o] += dx;
          disp[o + 1] += dy;
          disp[o + 2] += dz;
          proposed[o] = current[o] + disp[o];
          proposed[o + 1] = current[o + 1] + disp[o + 1];
          proposed[o + 2] = current[o + 2] + disp[o + 2];
        }
      }
    }
  }

  if (rigidDatTruncate) {
    rigidDatTruncate(current, disp, fractions);
  }

  if (tetGuard && tetGuard.tets.length > 0) {
    applyTetDatTruncationCpu(fractions, current, disp, tetGuard, gamma);
  }

  if (snapshot) {
    // VT truncation
    for (let pIdx = 0; pIdx < snapshot.vtCount; pIdx++) {
      const v: number = snapshot.vtPairs[pIdx * 2];
      const f: number = snapshot.vtPairs[pIdx * 2 + 1];
      const t0 = surfFaces[f * 4], t1 = surfFaces[f * 4 + 1], t2 = surfFaces[f * 4 + 2];
      const dvx = disp[v * 3], dvy = disp[v * 3 + 1], dvz = disp[v * 3 + 2];
      const dt0x = disp[t0 * 3], dt0y = disp[t0 * 3 + 1], dt0z = disp[t0 * 3 + 2];
      const dt1x = disp[t1 * 3], dt1y = disp[t1 * 3 + 1], dt1z = disp[t1 * 3 + 2];
      const dt2x = disp[t2 * 3], dt2y = disp[t2 * 3 + 1], dt2z = disp[t2 * 3 + 2];
      const dv2 = dvx * dvx + dvy * dvy + dvz * dvz;
      const dt02 = dt0x * dt0x + dt0y * dt0y + dt0z * dt0z;
      const dt12 = dt1x * dt1x + dt1y * dt1y + dt1z * dt1z;
      const dt22 = dt2x * dt2x + dt2y * dt2y + dt2z * dt2z;
      if (dv2 === 0 && dt02 === 0 && dt12 === 0 && dt22 === 0) continue;

      const pvx = current[v * 3], pvy = current[v * 3 + 1], pvz = current[v * 3 + 2];
      const p0x = current[t0 * 3], p0y = current[t0 * 3 + 1], p0z = current[t0 * 3 + 2];
      const p1x = current[t1 * 3], p1y = current[t1 * 3 + 1], p1z = current[t1 * 3 + 2];
      const p2x = current[t2 * 3], p2y = current[t2 * 3 + 1], p2z = current[t2 * 3 + 2];

      const scaleV = Math.max(1.0, Math.abs(pvx), Math.abs(pvy), Math.abs(pvz));
      const padV = (Math.sqrt(dv2) + 24.0 * separationEps(scaleV)) * MARGIN_SCALE + 1e-5 * scaleV;
      const tLoX = Math.min(p0x, p1x, p2x), tLoY = Math.min(p0y, p1y, p2y), tLoZ = Math.min(p0z, p1z, p2z);
      const tHiX = Math.max(p0x, p1x, p2x), tHiY = Math.max(p0y, p1y, p2y), tHiZ = Math.max(p0z, p1z, p2z);
      const scaleT = Math.max(1.0, Math.abs(tLoX), Math.abs(tLoY), Math.abs(tLoZ), Math.abs(tHiX), Math.abs(tHiY), Math.abs(tHiZ));
      const extT = Math.max(tHiX - tLoX, tHiY - tLoY, tHiZ - tLoZ);
      const padT = (Math.sqrt(Math.max(dt02, dt12, dt22)) + 24.0 * separationEps(scaleT) + 0.01 * extT) * MARGIN_SCALE + 1e-5 * scaleT;
      const sumPad = padV + padT;
      if (pvx + sumPad < tLoX || tHiX + sumPad < pvx ||
          pvy + sumPad < tLoY || tHiY + sumPad < pvy ||
          pvz + sumPad < tLoZ || tHiZ + sumPad < pvz) continue;

      const pairScale = Math.max(1.0, scaleV, Math.abs(p0x), Math.abs(p0y), Math.abs(p0z), Math.abs(p1x), Math.abs(p1y), Math.abs(p1z), Math.abs(p2x), Math.abs(p2y), Math.abs(p2z));
      const eps = separationEps(pairScale);

      const cl = triangleClosestPoint(p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z, pvx, pvy, pvz);
      let best = certifyVtUnoriented(pvx - cl.x, pvy - cl.y, pvz - cl.z, pvx, pvy, pvz, p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z);
      if (!best.valid) best.gap = 0;
      if (!best.valid || best.gap < 2.0 * eps) {
        const [fnx, fny, fnz] = featureCross(p1x - p0x, p1y - p0y, p1z - p0z, p2x - p0x, p2y - p0y, p2z - p0z);
        const axes: [number, number, number][] = [
          [fnx, fny, fnz],
          [fny * (p1z - p0z) - fnz * (p1y - p0y), fnz * (p1x - p0x) - fnx * (p1z - p0z), fnx * (p1y - p0y) - fny * (p1x - p0x)],
          [fny * (p2z - p0z) - fnz * (p2y - p0y), fnz * (p2x - p0x) - fnx * (p2z - p0z), fnx * (p2y - p0y) - fny * (p2x - p0x)],
          [fny * (p2z - p1z) - fnz * (p2y - p1y), fnz * (p2x - p1x) - fnx * (p2z - p1z), fnx * (p2y - p1y) - fny * (p2x - p1x)],
        ];
        for (const [ax, ay, az] of axes) {
          const cand = certifyVtUnoriented(ax, ay, az, pvx, pvy, pvz, p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z);
          if (cand.valid && cand.gap > best.gap) best = cand;
        }
      }
      if (!best.valid || best.gap <= 0) continue;

      const vApp = Math.max(-(best.nx * dvx + best.ny * dvy + best.nz * dvz), 0);
      const tApp = Math.max(
        0,
        best.nx * dt0x + best.ny * dt0y + best.nz * dt0z,
        best.nx * dt1x + best.ny * dt1y + best.nz * dt1z,
        best.nx * dt2x + best.ny * dt2y + best.nz * dt2z,
      );
      let ratio = 0.5;
      if (best.gap >= 2.0 * eps) {
        const total = vApp + tApp;
        if (total > 0) ratio = tApp / total;
        const loR = Math.max(0.05, eps / best.gap);
        ratio = Math.max(loR, Math.min(1.0 - loR, ratio));
      }
      const plx = best.sx + ratio * best.gap * best.nx;
      const ply = best.sy + ratio * best.gap * best.ny;
      const plz = best.sz + ratio * best.gap * best.nz;

      clipVertex(fractions, v, pvx, pvy, pvz, dvx, dvy, dvz, best.nx, best.ny, best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, t0, p0x, p0y, p0z, dt0x, dt0y, dt0z, -best.nx, -best.ny, -best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, t1, p1x, p1y, p1z, dt1x, dt1y, dt1z, -best.nx, -best.ny, -best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, t2, p2x, p2y, p2z, dt2x, dt2y, dt2z, -best.nx, -best.ny, -best.nz, plx, ply, plz, gamma, eps);
    }

    // EE truncation
    for (let pIdx = 0; pIdx < snapshot.eeCount; pIdx++) {
      const e0: number = snapshot.eePairs[pIdx * 2];
      const e1: number = snapshot.eePairs[pIdx * 2 + 1];
      const a0 = surfEdges[e0 * 2], a1 = surfEdges[e0 * 2 + 1];
      const b0 = surfEdges[e1 * 2], b1 = surfEdges[e1 * 2 + 1];

      const da0x = disp[a0 * 3], da0y = disp[a0 * 3 + 1], da0z = disp[a0 * 3 + 2];
      const da1x = disp[a1 * 3], da1y = disp[a1 * 3 + 1], da1z = disp[a1 * 3 + 2];
      const db0x = disp[b0 * 3], db0y = disp[b0 * 3 + 1], db0z = disp[b0 * 3 + 2];
      const db1x = disp[b1 * 3], db1y = disp[b1 * 3 + 1], db1z = disp[b1 * 3 + 2];
      const da02 = da0x * da0x + da0y * da0y + da0z * da0z;
      const da12 = da1x * da1x + da1y * da1y + da1z * da1z;
      const db02 = db0x * db0x + db0y * db0y + db0z * db0z;
      const db12 = db1x * db1x + db1y * db1y + db1z * db1z;
      if (da02 === 0 && da12 === 0 && db02 === 0 && db12 === 0) continue;

      const pa0x = current[a0 * 3], pa0y = current[a0 * 3 + 1], pa0z = current[a0 * 3 + 2];
      const pa1x = current[a1 * 3], pa1y = current[a1 * 3 + 1], pa1z = current[a1 * 3 + 2];
      const pb0x = current[b0 * 3], pb0y = current[b0 * 3 + 1], pb0z = current[b0 * 3 + 2];
      const pb1x = current[b1 * 3], pb1y = current[b1 * 3 + 1], pb1z = current[b1 * 3 + 2];

      const lo0x = Math.min(pa0x, pa1x), lo0y = Math.min(pa0y, pa1y), lo0z = Math.min(pa0z, pa1z);
      const hi0x = Math.max(pa0x, pa1x), hi0y = Math.max(pa0y, pa1y), hi0z = Math.max(pa0z, pa1z);
      const sc0 = Math.max(1.0, Math.abs(lo0x), Math.abs(lo0y), Math.abs(lo0z), Math.abs(hi0x), Math.abs(hi0y), Math.abs(hi0z));
      const ex0 = Math.max(hi0x - lo0x, hi0y - lo0y, hi0z - lo0z);
      const pad0 = (Math.sqrt(Math.max(da02, da12)) + 24.0 * separationEps(sc0) + 0.01 * ex0) * MARGIN_SCALE + 1e-5 * sc0;

      const lo1x = Math.min(pb0x, pb1x), lo1y = Math.min(pb0y, pb1y), lo1z = Math.min(pb0z, pb1z);
      const hi1x = Math.max(pb0x, pb1x), hi1y = Math.max(pb0y, pb1y), hi1z = Math.max(pb0z, pb1z);
      const sc1 = Math.max(1.0, Math.abs(lo1x), Math.abs(lo1y), Math.abs(lo1z), Math.abs(hi1x), Math.abs(hi1y), Math.abs(hi1z));
      const ex1 = Math.max(hi1x - lo1x, hi1y - lo1y, hi1z - lo1z);
      const pad1 = (Math.sqrt(Math.max(db02, db12)) + 24.0 * separationEps(sc1) + 0.01 * ex1) * MARGIN_SCALE + 1e-5 * sc1;

      const sumPad = pad0 + pad1;
      if (hi0x + sumPad < lo1x || hi1x + sumPad < lo0x ||
          hi0y + sumPad < lo1y || hi1y + sumPad < lo0y ||
          hi0z + sumPad < lo1z || hi1z + sumPad < lo0z) continue;

      const pairScale = Math.max(sc0, sc1);
      const eps = separationEps(pairScale);

      const dax = pa1x - pa0x, day = pa1y - pa0y, daz = pa1z - pa0z;
      const dbx = pb1x - pb0x, dby = pb1y - pb0y, dbz = pb1z - pb0z;
      const st = closestEdgeEdge(pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z, SMALL_LEN_EPS * SMALL_LEN_EPS);
      const a0x = st.sepX, a0y = st.sepY, a0z = st.sepZ;
      let best = certifyEeUnoriented(a0x, a0y, a0z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
      if (!best.valid) best.gap = 0;

      if (!best.valid || best.gap < 2.0 * eps) {
        const da2 = dax * dax + day * day + daz * daz;
        const db2 = dbx * dbx + dby * dby + dbz * dbz;
        const crAxis = featureCross(dbx, dby, dbz, dax, day, daz);
        const c2 = closestOnSegment(pa0x, pa0y, pa0z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
        const c3 = closestOnSegment(pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
        const c4 = closestOnSegment(pb0x, pb0y, pb0z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z);
        const c5 = closestOnSegment(pb1x, pb1y, pb1z, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z);
        const dotA = da2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? (a0x * dax + a0y * day + a0z * daz) / da2 : 0;
        const dotB = db2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? (a0x * dbx + a0y * dby + a0z * dbz) / db2 : 0;
        const axes: [number, number, number][] = [
          crAxis,
          [pa0x - c2[0], pa0y - c2[1], pa0z - c2[2]],
          [pa1x - c3[0], pa1y - c3[1], pa1z - c3[2]],
          [c4[0] - pb0x, c4[1] - pb0y, c4[2] - pb0z],
          [c5[0] - pb1x, c5[1] - pb1y, c5[2] - pb1z],
          da2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? [a0x - dotA * dax, a0y - dotA * day, a0z - dotA * daz] : [0, 0, 0],
          db2 > SMALL_LEN_EPS * SMALL_LEN_EPS ? [a0x - dotB * dbx, a0y - dotB * dby, a0z - dotB * dbz] : [0, 0, 0],
        ];
        for (const [ax, ay, az] of axes) {
          const cand = certifyEeUnoriented(ax, ay, az, pa0x, pa0y, pa0z, pa1x, pa1y, pa1z, pb0x, pb0y, pb0z, pb1x, pb1y, pb1z);
          if (cand.valid && cand.gap > best.gap) best = cand;
        }
      }
      if (!best.valid || best.gap <= 0) continue;

      const aApp = Math.max(0, -(best.nx * da0x + best.ny * da0y + best.nz * da0z), -(best.nx * da1x + best.ny * da1y + best.nz * da1z));
      const bApp = Math.max(0, best.nx * db0x + best.ny * db0y + best.nz * db0z, best.nx * db1x + best.ny * db1y + best.nz * db1z);
      let ratio = 0.5;
      if (best.gap >= 2.0 * eps) {
        const total = aApp + bApp;
        if (total > 0) ratio = bApp / total;
        const loR = Math.max(0.05, eps / best.gap);
        ratio = Math.max(loR, Math.min(1.0 - loR, ratio));
      }
      const plx = best.sx + ratio * best.gap * best.nx;
      const ply = best.sy + ratio * best.gap * best.ny;
      const plz = best.sz + ratio * best.gap * best.nz;

      clipVertex(fractions, a0, pa0x, pa0y, pa0z, da0x, da0y, da0z, best.nx, best.ny, best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, a1, pa1x, pa1y, pa1z, da1x, da1y, da1z, best.nx, best.ny, best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, b0, pb0x, pb0y, pb0z, db0x, db0y, db0z, -best.nx, -best.ny, -best.nz, plx, ply, plz, gamma, eps);
      clipVertex(fractions, b1, pb1x, pb1y, pb1z, db1x, db1y, db1z, -best.nx, -best.ny, -best.nz, plx, ply, plz, gamma, eps);
    }
  }

  // Apply truncation + snapshot displacement-sphere budget
  const refreshR = budgetRadius * (1.0 - 1e-6);
  let needsRefresh = false;
  const refPos = snapshot?.refPos ?? null;

  const clampPinBudget = Boolean(pinSweepOptions?.clampPinBudget);
  for (let i = 0; i < N; i++) {
    const o = i * 3;
    const px = current[o], py = current[o + 1], pz = current[o + 2];
    const frac = pinned[i] ? 1.0 : fractions[i];
    const dx = disp[o] * frac, dy = disp[o + 1] * frac, dz = disp[o + 2] * frac;
    let budget = 1.0;
    const effBudgetR = pinned[i] ? budgetRadius * 0.75 : budgetRadius;
    if (refPos && (!pinned[i] || clampPinBudget) && effBudgetR > 0) {
      const ox = px - refPos[o], oy = py - refPos[o + 1], oz = pz - refPos[o + 2];
      const a = dx * dx + dy * dy + dz * dz;
      const nx = ox + dx, ny = oy + dy, nz = oz + dz;
      if (Math.hypot(nx, ny, nz) > effBudgetR && a > 0) {
        const b = 2.0 * (ox * dx + oy * dy + oz * dz);
        const c = (ox * ox + oy * oy + oz * oz) - effBudgetR * effBudgetR;
        const disc = Math.sqrt(Math.max(b * b - 4.0 * a * c, 0));
        const root = b >= 0 ? (-2.0 * c) / Math.max(b + disc, 1e-30) : (-b + disc) / Math.max(2.0 * a, 1e-30);
        budget = Math.max(0, Math.min(1, root));
      }
    }
    const nextX = px + dx * budget;
    const nextY = py + dy * budget;
    const nextZ = pz + dz * budget;
    current[o] = nextX;
    current[o + 1] = nextY;
    current[o + 2] = nextZ;

    if (refPos && budgetRadius > 0) {
      if (budget < 1.0 || Math.hypot(nextX - refPos[o], nextY - refPos[o + 1], nextZ - refPos[o + 2]) >= refreshR) {
        needsRefresh = true;
      }
    }
  }

  return needsRefresh;
}

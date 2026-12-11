/**
 * Exact TypeScript CPU Reference Solver for deterministic Node.js CI parity tests
 * and small-mesh (< 200 vertex) verification without WebGPU.
 */

import { NEDO_MAX_LOG_SCALE, NEDO_MIN_LOG_SCALE, type ParsedNedoWeights } from '../weights.ts';
import type { CSRGraph } from '../mesh/topology.ts';
import {
  computeLameParameters,
  computeStretchingCoefficients,
  evalContactPotential,
  evalFrictionWork,
  evalHingeBending,
  evalStitchConstraint,
  evalTetStableNeoHookean,
  evalTriangleStretching,
  evalWeightedSpring,
} from './energyRef.ts';
import {
  createInitialHistory,
  nedoForwardRef,
  type OptimizerHistory,
} from './nnRef.ts';
import {
  accumulateAttachmentsCpu,
  accumulateRigidDeformableContactCpu,
  applyRigidDatTruncationCpu,
  beginRigidSubstepCpu,
  evalRigidBaseForcesCpu,
  finalizeRigidSubstepCpu,
  iterateRigidOptimizerCpu,
  type CpuRigidScene,
} from './rigidRef.ts';
import { detectRigidContactsCpu } from './rigidContacts.ts';
import {
  datProjectCpu,
  detectSelfContactPairsCpu,
  evalSelfContactGradientsCpu,
  type CpuContactSnapshot,
  type CpuTetDatGuard,
} from './datRef.ts';

export interface CpuAnalyticCollider {
  type: 'plane' | 'sphere' | 'capsule' | 'box' | 'cylinder';
  enabled: boolean;
  friction: number;
  // Current & previous pose parameters
  p0: [number, number, number]; // plane normal / sphere center / capsule a / box center
  p1: [number, number, number]; // capsule b / box halfExtents / [offset, 0, 0]
  prevP0: [number, number, number];
  prevP1: [number, number, number];
  quat: [number, number, number, number];
  prevQuat: [number, number, number, number];
  radius: number;
  collisionGroup?: number;
  collisionMask?: number;
}

export interface CpuSceneState {
  numVertices: number;
  numGroups: number;
  positions: Float32Array;
  velocities: Float32Array;
  prevVelocities: Float32Array;
  masses: Float32Array;
  pinned: Uint8Array;
  /** Per-vertex inactive flag (1 = sleeping or disabled -> skip solver, elasticity, GNN, DAT, finalize). */
  inactive?: Uint8Array;
  /** Per-vertex disabled flag (1 = disabled -> also excluded from collisions & self-contact). */
  disabled?: Uint8Array;
  pinTargets: Float32Array;
  externalForces: Float32Array;
  groupIds: Uint32Array;
  dampingRates: Float32Array; // per vertex
  frictionCoefs: Float32Array; // per vertex
  clothFrictionCoefs?: Float32Array; // per vertex (defaults to frictionCoefs)
  contactRadii: Float32Array; // per vertex (0 = fallback to cfg.bodyContactRadius)
  faceStrainDamping: Float32Array; // per cloth face (Rayleigh beta in s)
  tetStrainDamping: Float32Array; // per tet (Rayleigh beta in s)
  graph: CSRGraph;
  // Surface collision topology for exact self-contact & DAT oracle
  surfFaces?: Uint32Array; // [numSurfFaces * 4]: a, b, c, bodyIdx
  surfEdges?: Uint32Array; // [numSurfEdges * 2]: u, v
  surfVertMask?: Uint8Array;
  vertBodyIds?: Uint32Array;
  vertAllowSelf?: Uint8Array;
  /** Packed per-vertex collision filter: `(collisionGroup & 0xffff) | ((collisionMask & 0xffff) << 16)`. */
  vertCollisionFilter?: Uint32Array;
  vtExcluded?: CSRGraph;
  eeExcluded?: CSRGraph;
  contactSnapshot?: CpuContactSnapshot | null;
  // Cloth elements
  faces: Uint32Array;
  dmInv: Float32Array;
  faceArea: Float32Array;
  faceMu: Float32Array;
  faceBulk: Float32Array;
  faceSlope: Float32Array;
  hinges: Uint32Array;
  hingeWeight: Float32Array;
  hingeRestAngle: Float32Array;
  // Tet elements
  tets: Uint32Array;
  tetDmInv: Float32Array;
  tetEffVolume: Float32Array; // volume * stiffnessScale
  tetMu: Float32Array;
  tetLam: Float32Array;
  // Springs & stitches
  springs: Array<{
    verts: [number, number, number, number];
    weights: [number, number, number, number];
    tx: number;
    ty: number;
    tz: number;
    k: number;
    maxForce: number;
    damping: number;
  }>;
  stitches: Array<{ i: number; j: number; k: number; r: number; stiffness: number }>;
  colliders: CpuAnalyticCollider[];
  history: OptimizerHistory;
}

export interface CpuStepConfig {
  dt: number;
  gravity: readonly [number, number, number];
  iterations: number;
  initialization: 'adaptive' | 'inertial' | 'gravity';
  bodyContactRadius: number;
  bodyContactStiffness: number;
  analyticSurfaceContact?: boolean;
  frictionEps: number;
  tetInversionGuard?: boolean;
  tetMinJacobian?: number;
  dat?: boolean;
  datGamma?: number;
  selfContact?: boolean;
  refreshMode?: 'dat-exact' | 'substep';
  queryRadius?: number;
  clothContactRadius?: number;
  clothContactStiffness?: number;
  edgeEps?: number;
}

function quatConj(q: readonly [number, number, number, number]): [number, number, number, number] {
  return [-q[0], -q[1], -q[2], q[3]];
}

function quatRotate(
  q: readonly [number, number, number, number],
  vx: number,
  vy: number,
  vz: number,
): [number, number, number] {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

interface TriClosestCpu {
  px: number; py: number; pz: number;
  bu: number; bv: number; bw: number;
}

function triangleClosestPointCpu(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  px: number, py: number, pz: number,
): TriClosestCpu {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const nx = aby * acz - abz * acy;
  const ny = abz * acx - abx * acz;
  const nz = abx * acy - aby * acx;
  const areaSq = nx * nx + ny * ny + nz * nz;
  if (areaSq > 1e-14) {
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
      return {
        px: ax + v * abx + w * acx,
        py: ay + v * aby + w * acy,
        pz: az + v * abz + w * acz,
        bu: u, bv: v, bw: w,
      };
    }
  }
  let bestPx = ax, bestPy = ay, bestPz = az;
  let bestU = 1, bestV = 0, bestW = 0;
  let bestD2 = (px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2;

  const checkEdge = (
    ex0: number, ey0: number, ez0: number,
    edx: number, edy: number, edz: number,
    baryMode: 0 | 1 | 2,
  ) => {
    const l2 = edx * edx + edy * edy + edz * edz;
    if (l2 > 1e-14) {
      const t = Math.max(0, Math.min(1, ((px - ex0) * edx + (py - ey0) * edy + (pz - ez0) * edz) / l2));
      const qx = ex0 + t * edx, qy = ey0 + t * edy, qz = ez0 + t * edz;
      const d2 = (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestPx = qx; bestPy = qy; bestPz = qz;
        if (baryMode === 0) { bestU = 1 - t; bestV = t; bestW = 0; }
        else if (baryMode === 1) { bestU = 0; bestV = 1 - t; bestW = t; }
        else { bestU = t; bestV = 0; bestW = 1 - t; }
      }
    }
  };
  checkEdge(ax, ay, az, abx, aby, abz, 0);
  checkEdge(bx, by, bz, cx - bx, cy - by, cz - bz, 1);
  checkEdge(cx, cy, cz, ax - cx, ay - cy, az - cz, 2);
  return { px: bestPx, py: bestPy, pz: bestPz, bu: bestU, bv: bestV, bw: bestW };
}

function segSegParamsCpu(
  p1x: number, p1y: number, p1z: number,
  q1x: number, q1y: number, q1z: number,
  p2x: number, p2y: number, p2z: number,
  q2x: number, q2y: number, q2z: number,
): [number, number] {
  const d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
  const d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
  const rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
  const a = d1x * d1x + d1y * d1y + d1z * d1z;
  const e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;
  let s = 0, t = 0;
  if (a <= 1e-12 && e <= 1e-12) return [0, 0];
  if (a <= 1e-12) {
    t = Math.max(0, Math.min(1, f / e));
  } else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= 1e-12) {
      s = Math.max(0, Math.min(1, -c / a));
    } else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const nx = d1y * d2z - d1z * d2y;
      const ny = d1z * d2x - d1x * d2z;
      const nz = d1x * d2y - d1y * d2x;
      const denom = nx * nx + ny * ny + nz * nz;
      if (denom > 1e-8 * a * e) {
        const crx = d2y * rz - d2z * ry;
        const cry = d2z * rx - d2x * rz;
        const crz = d2x * ry - d2y * rx;
        s = Math.max(0, Math.min(1, (nx * crx + ny * cry + nz * crz) / denom));
        t = (b * s + f) / e;
        if (t < 0) {
          t = 0;
          s = Math.max(0, Math.min(1, -c / a));
        } else if (t > 1) {
          t = 1;
          s = Math.max(0, Math.min(1, (b - c) / a));
        }
      } else {
        const sLo = Math.max(0, Math.min(1, -c / a));
        const sHi = Math.max(0, Math.min(1, (b - c) / a));
        s = 0.5 * (sLo + sHi);
        t = Math.max(0, Math.min(1, (b * s + f) / e));
      }
    }
  }
  return [s, t];
}

interface TriSegCpu {
  bu: number; bv: number; bw: number;
  tpx: number; tpy: number; tpz: number;
  spx: number; spy: number; spz: number;
  segT: number;
  distSq: number;
}

function closestTriSegmentCpu(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  s0x: number, s0y: number, s0z: number,
  s1x: number, s1y: number, s1z: number,
): TriSegCpu {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const nx = aby * acz - abz * acy;
  const ny = abz * acx - abx * acz;
  const nz = abx * acy - aby * acx;
  const areaSq = nx * nx + ny * ny + nz * nz;
  const sdx = s1x - s0x, sdy = s1y - s0y, sdz = s1z - s0z;
  if (areaSq > 1e-14) {
    const denom = nx * sdx + ny * sdy + nz * sdz;
    if (Math.abs(denom) > 1e-10) {
      const tHit = (nx * (ax - s0x) + ny * (ay - s0y) + nz * (az - s0z)) / denom;
      if (tHit >= 0 && tHit <= 1) {
        const hx = s0x + tHit * sdx, hy = s0y + tHit * sdy, hz = s0z + tHit * sdz;
        const hax = hx - ax, hay = hy - ay, haz = hz - az;
        const v = ((hay * acz - haz * acy) * nx + (haz * acx - hax * acz) * ny + (hax * acy - hay * acx) * nz) / areaSq;
        const w = ((aby * haz - abz * hay) * nx + (abz * hax - abx * haz) * ny + (abx * hay - aby * hax) * nz) / areaSq;
        const u = 1 - v - w;
        if (u >= 0 && v >= 0 && w >= 0) {
          return { bu: u, bv: v, bw: w, tpx: hx, tpy: hy, tpz: hz, spx: hx, spy: hy, spz: hz, segT: tHit, distSq: 0 };
        }
      }
    }
  }
  const cands: TriSegCpu[] = [];
  const c0 = triangleClosestPointCpu(ax, ay, az, bx, by, bz, cx, cy, cz, s0x, s0y, s0z);
  cands.push({
    bu: c0.bu, bv: c0.bv, bw: c0.bw,
    tpx: c0.px, tpy: c0.py, tpz: c0.pz,
    spx: s0x, spy: s0y, spz: s0z,
    segT: 0,
    distSq: (c0.px - s0x) ** 2 + (c0.py - s0y) ** 2 + (c0.pz - s0z) ** 2,
  });
  const c1 = triangleClosestPointCpu(ax, ay, az, bx, by, bz, cx, cy, cz, s1x, s1y, s1z);
  cands.push({
    bu: c1.bu, bv: c1.bv, bw: c1.bw,
    tpx: c1.px, tpy: c1.py, tpz: c1.pz,
    spx: s1x, spy: s1y, spz: s1z,
    segT: 1,
    distSq: (c1.px - s1x) ** 2 + (c1.py - s1y) ** 2 + (c1.pz - s1z) ** 2,
  });
  const pushSegEdge = (
    e0x: number, e0y: number, e0z: number,
    e1x: number, e1y: number, e1z: number,
    mode: 0 | 1 | 2,
  ) => {
    const [s, t] = segSegParamsCpu(e0x, e0y, e0z, e1x, e1y, e1z, s0x, s0y, s0z, s1x, s1y, s1z);
    const tpx = e0x + s * (e1x - e0x), tpy = e0y + s * (e1y - e0y), tpz = e0z + s * (e1z - e0z);
    const spx = s0x + t * sdx, spy = s0y + t * sdy, spz = s0z + t * sdz;
    cands.push({
      bu: mode === 0 ? 1 - s : mode === 1 ? 0 : s,
      bv: mode === 0 ? s : mode === 1 ? 1 - s : 0,
      bw: mode === 0 ? 0 : mode === 1 ? s : 1 - s,
      tpx, tpy, tpz, spx, spy, spz, segT: t,
      distSq: (tpx - spx) ** 2 + (tpy - spy) ** 2 + (tpz - spz) ** 2,
    });
  };
  pushSegEdge(ax, ay, az, bx, by, bz, 0);
  pushSegEdge(bx, by, bz, cx, cy, cz, 1);
  pushSegEdge(cx, cy, cz, ax, ay, az, 2);

  let minD2 = cands[0].distSq;
  for (let k = 1; k < 5; k++) if (cands[k].distSq < minD2) minD2 = cands[k].distSq;
  const band = 1e-4 * Math.max(minD2, 1e-4);
  let wSum = 0;
  let bu = 0, bv = 0, bw = 0, tpx = 0, tpy = 0, tpz = 0, spx = 0, spy = 0, spz = 0, segT = 0;
  for (let k = 0; k < 5; k++) {
    const diff = cands[k].distSq - minD2;
    if (diff < band) {
      const w = 1.0 - diff / band;
      wSum += w;
      bu += w * cands[k].bu; bv += w * cands[k].bv; bw += w * cands[k].bw;
      tpx += w * cands[k].tpx; tpy += w * cands[k].tpy; tpz += w * cands[k].tpz;
      spx += w * cands[k].spx; spy += w * cands[k].spy; spz += w * cands[k].spz;
      segT += w * cands[k].segT;
    }
  }
  const invW = 1.0 / Math.max(wSum, 1e-12);
  bu *= invW; bv *= invW; bw *= invW;
  tpx *= invW; tpy *= invW; tpz *= invW;
  spx *= invW; spy *= invW; spz *= invW;
  segT *= invW;
  return {
    bu, bv, bw, tpx, tpy, tpz, spx, spy, spz, segT,
    distSq: (tpx - spx) ** 2 + (tpy - spy) ** 2 + (tpz - spz) ** 2,
  };
}

export function evalAnalyticColliderSDF(
  c: CpuAnalyticCollider,
  px: number,
  py: number,
  pz: number,
): { gap: number; nx: number; ny: number; nz: number; dispX: number; dispY: number; dispZ: number } {
  if (c.type === 'plane') {
    const nx = c.p0[0], ny = c.p0[1], nz = c.p0[2];
    const gap = px * nx + py * ny + pz * nz - c.p1[0];
    const dOff = c.p1[0] - c.prevP1[0];
    return { gap, nx, ny, nz, dispX: nx * dOff, dispY: ny * dOff, dispZ: nz * dOff };
  }
  if (c.type === 'sphere') {
    const dx = px - c.p0[0], dy = py - c.p0[1], dz = pz - c.p0[2];
    const len = Math.hypot(dx, dy, dz);
    const nx = len > 1e-7 ? dx / len : 0;
    const ny = len > 1e-7 ? dy / len : 1;
    const nz = len > 1e-7 ? dz / len : 0;
    const gap = len - c.radius;
    // Surface point in current local frame -> previous world frame for rotational + translational motion
    const [lx, ly, lz] = quatRotate(quatConj(c.quat), nx * c.radius, ny * c.radius, nz * c.radius);
    const [prevRx, prevRy, prevRz] = quatRotate(c.prevQuat, lx, ly, lz);
    const dispX = (c.p0[0] + nx * c.radius) - (c.prevP0[0] + prevRx);
    const dispY = (c.p0[1] + ny * c.radius) - (c.prevP0[1] + prevRy);
    const dispZ = (c.p0[2] + nz * c.radius) - (c.prevP0[2] + prevRz);
    return { gap, nx, ny, nz, dispX, dispY, dispZ };
  }
  if (c.type === 'capsule') {
    const abx = c.p1[0] - c.p0[0], aby = c.p1[1] - c.p0[1], abz = c.p1[2] - c.p0[2];
    const abLenSq = abx * abx + aby * aby + abz * abz;
    let t = 0;
    if (abLenSq > 1e-12) {
      t = Math.max(0, Math.min(1, ((px - c.p0[0]) * abx + (py - c.p0[1]) * aby + (pz - c.p0[2]) * abz) / abLenSq));
    }
    const cx = c.p0[0] + t * abx, cy = c.p0[1] + t * aby, cz = c.p0[2] + t * abz;
    const prevCx = c.prevP0[0] + t * (c.prevP1[0] - c.prevP0[0]);
    const prevCy = c.prevP0[1] + t * (c.prevP1[1] - c.prevP0[1]);
    const prevCz = c.prevP0[2] + t * (c.prevP1[2] - c.prevP0[2]);
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    const len = Math.hypot(dx, dy, dz);
    const nx = len > 1e-7 ? dx / len : 0;
    const ny = len > 1e-7 ? dy / len : 1;
    const nz = len > 1e-7 ? dz / len : 0;
    const r = c.radius;
    const [lx, ly, lz] = quatRotate(quatConj(c.quat), nx * r, ny * r, nz * r);
    const [prevRx, prevRy, prevRz] = quatRotate(c.prevQuat, lx, ly, lz);
    return {
      gap: len - r,
      nx,
      ny,
      nz,
      dispX: (cx + nx * r) - (prevCx + prevRx),
      dispY: (cy + ny * r) - (prevCy + prevRy),
      dispZ: (cz + nz * r) - (prevCz + prevRz),
    };
  }
  if (c.type === 'cylinder') {
    const [lx, ly, lz] = quatRotate(quatConj(c.quat), px - c.p0[0], py - c.p0[1], pz - c.p0[2]);
    const r = c.radius;
    const hh = c.p1[0];
    const rLen = Math.hypot(lx, lz);
    const radDist = rLen - r;
    const yDist = Math.abs(ly) - hh;
    const rx = rLen > 1e-7 ? lx / rLen : 1;
    const rz = rLen > 1e-7 ? lz / rLen : 0;
    const sy = ly < 0 ? -1 : 1;
    let gap: number;
    let lnx = 0, lny = 0, lnz = 0;
    let clx = 0, cly = 0, clz = 0;
    if (radDist > 0 || yDist > 0) {
      const outR = Math.max(radDist, 0);
      const outY = Math.max(yDist, 0);
      gap = Math.hypot(outR, outY);
      const inv = gap > 1e-7 ? 1 / gap : 0;
      lnx = rx * outR * inv;
      lny = sy * outY * inv;
      lnz = rz * outR * inv;
      const clR = Math.min(rLen, r);
      clx = rx * clR;
      cly = Math.max(-hh, Math.min(hh, ly));
      clz = rz * clR;
    } else if (radDist >= yDist) {
      gap = radDist;
      lnx = rx; lny = 0; lnz = rz;
      clx = rx * r; cly = ly; clz = rz * r;
    } else {
      gap = yDist;
      lnx = 0; lny = sy; lnz = 0;
      clx = lx; cly = sy * hh; clz = lz;
    }
    const [nx, ny, nz] = quatRotate(c.quat, lnx, lny, lnz);
    const [curWx, curWy, curWz] = quatRotate(c.quat, clx, cly, clz);
    const [prevWx, prevWy, prevWz] = quatRotate(c.prevQuat, clx, cly, clz);
    return {
      gap, nx, ny, nz,
      dispX: (c.p0[0] + curWx) - (c.prevP0[0] + prevWx),
      dispY: (c.p0[1] + curWy) - (c.prevP0[1] + prevWy),
      dispZ: (c.p0[2] + curWz) - (c.prevP0[2] + prevWz),
    };
  }
  // Oriented box
  const [lx, ly, lz] = quatRotate(quatConj(c.quat), px - c.p0[0], py - c.p0[1], pz - c.p0[2]);
  const hx = c.p1[0], hy = c.p1[1], hz = c.p1[2];
  const qx = Math.abs(lx) - hx, qy = Math.abs(ly) - hy, qz = Math.abs(lz) - hz;
  let gap: number;
  let lnx = 0, lny = 0, lnz = 0;
  let clx = Math.max(-hx, Math.min(hx, lx));
  let cly = Math.max(-hy, Math.min(hy, ly));
  let clz = Math.max(-hz, Math.min(hz, lz));

  if (qx > 0 || qy > 0 || qz > 0) {
    const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
    gap = Math.hypot(ox, oy, oz);
    const inv = gap > 1e-7 ? 1 / gap : 0;
    lnx = (lx < 0 ? -ox : ox) * inv;
    lny = (ly < 0 ? -oy : oy) * inv;
    lnz = (lz < 0 ? -oz : oz) * inv;
  } else {
    if (qx >= qy && qx >= qz) {
      gap = qx;
      lnx = lx < 0 ? -1 : 1;
      clx = lx < 0 ? -hx : hx;
    } else if (qy >= qz) {
      gap = qy;
      lny = ly < 0 ? -1 : 1;
      cly = ly < 0 ? -hy : hy;
    } else {
      gap = qz;
      lnz = lz < 0 ? -1 : 1;
      clz = lz < 0 ? -hz : hz;
    }
  }
  const [nx, ny, nz] = quatRotate(c.quat, lnx, lny, lnz);
  const [curWx, curWy, curWz] = quatRotate(c.quat, clx, cly, clz);
  const [prevWx, prevWy, prevWz] = quatRotate(c.prevQuat, clx, cly, clz);
  return {
    gap,
    nx,
    ny,
    nz,
    dispX: (c.p0[0] + curWx) - (c.prevP0[0] + prevWx),
    dispY: (c.p0[1] + curWy) - (c.prevP0[1] + prevWy),
    dispZ: (c.p0[2] + curWz) - (c.prevP0[2] + prevWz),
  };
}

function colliderMovedCpu(c: CpuAnalyticCollider): boolean {
  return (
    c.p0[0] !== c.prevP0[0] || c.p0[1] !== c.prevP0[1] || c.p0[2] !== c.prevP0[2] ||
    c.p1[0] !== c.prevP1[0] || c.p1[1] !== c.prevP1[1] || c.p1[2] !== c.prevP1[2] ||
    c.quat[0] !== c.prevQuat[0] || c.quat[1] !== c.prevQuat[1] ||
    c.quat[2] !== c.prevQuat[2] || c.quat[3] !== c.prevQuat[3]
  );
}

function rotateShortestArcCpu(
  ux: number, uy: number, uz: number,
  vx: number, vy: number, vz: number,
  px: number, py: number, pz: number,
): [number, number, number] {
  const d = ux * vx + uy * vy + uz * vz;
  if (d > 0.999999) return [px, py, pz];
  if (d < -0.999999) {
    const rx = Math.abs(ux) > 0.9 ? 0 : 1;
    const ry = Math.abs(ux) > 0.9 ? 1 : 0;
    const ax0 = uy * 0 - uz * ry;
    const ay0 = uz * rx - ux * 0;
    const az0 = ux * ry - uy * rx;
    const invA = 1.0 / (Math.hypot(ax0, ay0, az0) || 1);
    const ax = ax0 * invA, ay = ay0 * invA, az = az0 * invA;
    const pDotA = px * ax + py * ay + pz * az;
    return [2.0 * pDotA * ax - px, 2.0 * pDotA * ay - py, 2.0 * pDotA * az - pz];
  }
  const cx = uy * vz - uz * vy;
  const cy = uz * vx - ux * vz;
  const cz = ux * vy - uy * vx;
  const qw = 1.0 + d;
  const invLen = 1.0 / Math.hypot(cx, cy, cz, qw);
  return quatRotate([cx * invLen, cy * invLen, cz * invLen, qw * invLen], px, py, pz);
}

function evalSweptSupportCpu(
  c: CpuAnalyticCollider,
  px: number,
  py: number,
  pz: number,
  dx: number,
  dy: number,
  dz: number,
  minGap: number,
): { hit: boolean; gapPrev: number; nx: number; ny: number; nz: number; sx: number; sy: number; sz: number } {
  const ex = px + dx, ey = py + dy, ez = pz + dz;
  if (c.type === 'plane') {
    const gapPrev = px * c.prevP0[0] + py * c.prevP0[1] + pz * c.prevP0[2] - c.prevP1[0];
    const nx = c.p0[0], ny = c.p0[1], nz = c.p0[2];
    const gapNext = ex * nx + ey * ny + ez * nz - c.p1[0];
    return {
      hit: gapPrev > minGap && gapNext < minGap,
      gapPrev,
      nx, ny, nz,
      sx: nx * c.p1[0], sy: ny * c.p1[0], sz: nz * c.p1[0],
    };
  }
  if (c.type === 'sphere') {
    const rx = px - c.prevP0[0], ry = py - c.prevP0[1], rz = pz - c.prevP0[2];
    const len = Math.hypot(rx, ry, rz);
    const r = c.radius;
    const gapPrev = len - r;
    if (gapPrev <= -0.5 * r) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    const dRelX = dx - (c.p0[0] - c.prevP0[0]);
    const dRelY = dy - (c.p0[1] - c.prevP0[1]);
    const dRelZ = dz - (c.p0[2] - c.prevP0[2]);
    const dRelSq = dRelX * dRelX + dRelY * dRelY + dRelZ * dRelZ;
    const tau = dRelSq > 1e-12
      ? Math.max(0, Math.min(1, -(rx * dRelX + ry * dRelY + rz * dRelZ) / dRelSq))
      : 0;
    const qx = rx + tau * dRelX, qy = ry + tau * dRelY, qz = rz + tau * dRelZ;
    const thr = r + minGap;
    const nex = ex - c.p0[0], ney = ey - c.p0[1], nez = ez - c.p0[2];
    const nx = len > 1e-7 ? rx / len : 0;
    const ny = len > 1e-7 ? ry / len : 1;
    const nz = len > 1e-7 ? rz / len : 0;
    const sx = c.p0[0] + nx * r, sy = c.p0[1] + ny * r, sz = c.p0[2] + nz * r;
    let hit = false;
    if (gapPrev > minGap) {
      const insideNext = nex * nex + ney * ney + nez * nez < thr * thr;
      const tunneled = (qx * qx + qy * qy + qz * qz < thr * thr) && (nx * nex + ny * ney + nz * nez < 0);
      hit = insideNext || tunneled;
    } else {
      const sNext = nx * (ex - sx) + ny * (ey - sy) + nz * (ez - sz) - minGap;
      hit = sNext < gapPrev - 1e-4;
    }
    if (!hit) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    return { hit: true, gapPrev, nx, ny, nz, sx, sy, sz };
  }
  if (c.type === 'capsule') {
    const abx = c.prevP1[0] - c.prevP0[0];
    const aby = c.prevP1[1] - c.prevP0[1];
    const abz = c.prevP1[2] - c.prevP0[2];
    const abSq = abx * abx + aby * aby + abz * abz;
    const t = abSq > 1e-12
      ? Math.max(0, Math.min(1, ((px - c.prevP0[0]) * abx + (py - c.prevP0[1]) * aby + (pz - c.prevP0[2]) * abz) / abSq))
      : 0;
    const pcx = c.prevP0[0] + t * abx, pcy = c.prevP0[1] + t * aby, pcz = c.prevP0[2] + t * abz;
    const rx = px - pcx, ry = py - pcy, rz = pz - pcz;
    const len = Math.hypot(rx, ry, rz);
    const r = c.radius;
    const gapPrev = len - r;
    if (gapPrev <= -0.5 * r) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    const curAbx = c.p1[0] - c.p0[0], curAby = c.p1[1] - c.p0[1], curAbz = c.p1[2] - c.p0[2];
    const cx = c.p0[0] + t * curAbx, cy = c.p0[1] + t * curAby, cz = c.p0[2] + t * curAbz;
    const dRelX = dx - (cx - pcx), dRelY = dy - (cy - pcy), dRelZ = dz - (cz - pcz);
    const dRelSq = dRelX * dRelX + dRelY * dRelY + dRelZ * dRelZ;
    const tau = dRelSq > 1e-12
      ? Math.max(0, Math.min(1, -(rx * dRelX + ry * dRelY + rz * dRelZ) / dRelSq))
      : 0;
    const qx = rx + tau * dRelX, qy = ry + tau * dRelY, qz = rz + tau * dRelZ;
    const thr = r + minGap;
    const curAbSq = curAbx * curAbx + curAby * curAby + curAbz * curAbz;
    const tNext = curAbSq > 1e-12
      ? Math.max(0, Math.min(1, ((ex - c.p0[0]) * curAbx + (ey - c.p0[1]) * curAby + (ez - c.p0[2]) * curAbz) / curAbSq))
      : 0;
    const curCNextX = c.p0[0] + tNext * curAbx;
    const curCNextY = c.p0[1] + tNext * curAby;
    const curCNextZ = c.p0[2] + tNext * curAbz;
    const nex = ex - curCNextX, ney = ey - curCNextY, nez = ez - curCNextZ;
    let nx = len > 1e-7 ? rx / len : 0;
    let ny = len > 1e-7 ? ry / len : 1;
    let nz = len > 1e-7 ? rz / len : 0;
    if (abSq > 1e-12 && curAbSq > 1e-12) {
      const invPrev = 1.0 / Math.sqrt(abSq);
      const invCur = 1.0 / Math.sqrt(curAbSq);
      [nx, ny, nz] = rotateShortestArcCpu(
        abx * invPrev, aby * invPrev, abz * invPrev,
        curAbx * invCur, curAby * invCur, curAbz * invCur,
        nx, ny, nz,
      );
    }
    let useCx = cx, useCy = cy, useCz = cz;
    if (curAbSq > 1e-12 && tNext > 1e-4 && tNext < 0.9999) {
      const invCur = 1.0 / Math.sqrt(curAbSq);
      const ax = curAbx * invCur, ay = curAby * invCur, az = curAbz * invCur;
      const proj = nx * ax + ny * ay + nz * az;
      const npx = nx - proj * ax, npy = ny - proj * ay, npz = nz - proj * az;
      const npLen = Math.hypot(npx, npy, npz);
      if (npLen > 1e-3) {
        nx = npx / npLen; ny = npy / npLen; nz = npz / npLen;
        useCx = curCNextX; useCy = curCNextY; useCz = curCNextZ;
      }
    }
    const sx = useCx + nx * r, sy = useCy + ny * r, sz = useCz + nz * r;
    let hit = false;
    if (gapPrev > minGap) {
      const insideNext = nex * nex + ney * ney + nez * nez < thr * thr;
      const tunneled = (qx * qx + qy * qy + qz * qz < thr * thr) && (nx * (ex - useCx) + ny * (ey - useCy) + nz * (ez - useCz) < 0);
      hit = insideNext || tunneled;
    } else {
      const sNext = nx * (ex - sx) + ny * (ey - sy) + nz * (ez - sz) - minGap;
      hit = sNext < gapPrev - 1e-4;
    }
    if (!hit) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    return { hit: true, gapPrev, nx, ny, nz, sx, sy, sz };
  }
  if (c.type === 'cylinder') {
    const [lx, ly, lz] = quatRotate(quatConj(c.prevQuat), px - c.prevP0[0], py - c.prevP0[1], pz - c.prevP0[2]);
    const r = c.radius;
    const hh = c.prevP1[0];
    const evalCylLocal = (x: number, y: number, z: number): number => {
      const rd = Math.hypot(x, z) - r;
      const yd = Math.abs(y) - hh;
      if (rd > 0 || yd > 0) return Math.hypot(Math.max(rd, 0), Math.max(yd, 0));
      return Math.max(rd, yd);
    };
    const rLen = Math.hypot(lx, lz);
    const radDist = rLen - r;
    const yDist = Math.abs(ly) - hh;
    const rx = rLen > 1e-7 ? lx / rLen : 1;
    const rz = rLen > 1e-7 ? lz / rLen : 0;
    const sy = ly < 0 ? -1 : 1;
    let gapPrev: number;
    let lnx = 0, lny = 0, lnz = 0;
    let clx = 0, cly = 0, clz = 0;
    if (radDist > 0 || yDist > 0) {
      const outR = Math.max(radDist, 0), outY = Math.max(yDist, 0);
      gapPrev = Math.hypot(outR, outY);
      const inv = gapPrev > 1e-7 ? 1 / gapPrev : 0;
      lnx = rx * outR * inv; lny = sy * outY * inv; lnz = rz * outR * inv;
      const clR = Math.min(rLen, r);
      clx = rx * clR; cly = Math.max(-hh, Math.min(hh, ly)); clz = rz * clR;
    } else {
      return { hit: false, gapPrev: Math.max(radDist, yDist), nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    }
    if (gapPrev <= minGap) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    const [l1x, l1y, l1z] = quatRotate(quatConj(c.quat), ex - c.p0[0], ey - c.p0[1], ez - c.p0[2]);
    const insideNext = evalCylLocal(l1x, l1y, l1z) < minGap;
    const midHit =
      evalCylLocal(0.75 * lx + 0.25 * l1x, 0.75 * ly + 0.25 * l1y, 0.75 * lz + 0.25 * l1z) < minGap ||
      evalCylLocal(0.5 * (lx + l1x), 0.5 * (ly + l1y), 0.5 * (lz + l1z)) < minGap ||
      evalCylLocal(0.25 * lx + 0.75 * l1x, 0.25 * ly + 0.75 * l1y, 0.25 * lz + 0.75 * l1z) < minGap;
    if (!(insideNext || (midHit && lnx * l1x + lny * l1y + lnz * l1z < 0))) {
      return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
    }
    const [nx, ny, nz] = quatRotate(c.quat, lnx, lny, lnz);
    const [wx, wy, wz] = quatRotate(c.quat, clx, cly, clz);
    return { hit: true, gapPrev, nx, ny, nz, sx: c.p0[0] + wx, sy: c.p0[1] + wy, sz: c.p0[2] + wz };
  }
  // Box
  const [lx, ly, lz] = quatRotate(quatConj(c.prevQuat), px - c.prevP0[0], py - c.prevP0[1], pz - c.prevP0[2]);
  const hx = c.prevP1[0], hy = c.prevP1[1], hz = c.prevP1[2];
  const evalBoxLocal = (x: number, y: number, z: number): number => {
    const qx = Math.abs(x) - hx, qy = Math.abs(y) - hy, qz = Math.abs(z) - hz;
    if (qx > 0 || qy > 0 || qz > 0) return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
    return Math.max(qx, qy, qz);
  };
  const qx = Math.abs(lx) - hx, qy = Math.abs(ly) - hy, qz = Math.abs(lz) - hz;
  if (!(qx > 0 || qy > 0 || qz > 0)) {
    return { hit: false, gapPrev: Math.max(qx, qy, qz), nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
  }
  const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
  const gapPrev = Math.hypot(ox, oy, oz);
  if (gapPrev <= minGap) return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
  const inv = gapPrev > 1e-7 ? 1 / gapPrev : 0;
  const lnx = (lx < 0 ? -ox : ox) * inv;
  const lny = (ly < 0 ? -oy : oy) * inv;
  const lnz = (lz < 0 ? -oz : oz) * inv;
  const [l1x, l1y, l1z] = quatRotate(quatConj(c.quat), ex - c.p0[0], ey - c.p0[1], ez - c.p0[2]);
  const insideNext = evalBoxLocal(l1x, l1y, l1z) < minGap;
  const midHit =
    evalBoxLocal(0.75 * lx + 0.25 * l1x, 0.75 * ly + 0.25 * l1y, 0.75 * lz + 0.25 * l1z) < minGap ||
    evalBoxLocal(0.5 * (lx + l1x), 0.5 * (ly + l1y), 0.5 * (lz + l1z)) < minGap ||
    evalBoxLocal(0.25 * lx + 0.75 * l1x, 0.25 * ly + 0.75 * l1y, 0.25 * lz + 0.75 * l1z) < minGap;
  if (!(insideNext || (midHit && lnx * l1x + lny * l1y + lnz * l1z < 0))) {
    return { hit: false, gapPrev, nx: 0, ny: 1, nz: 0, sx: 0, sy: 0, sz: 0 };
  }
  const clx = Math.max(-hx, Math.min(hx, lx));
  const cly = Math.max(-hy, Math.min(hy, ly));
  const clz = Math.max(-hz, Math.min(hz, lz));
  const [nx, ny, nz] = quatRotate(c.quat, lnx, lny, lnz);
  const [wx, wy, wz] = quatRotate(c.quat, clx, cly, clz);
  return { hit: true, gapPrev, nx, ny, nz, sx: c.p0[0] + wx, sy: c.p0[1] + wy, sz: c.p0[2] + wz };
}

export interface CpuRigidStepBinding {
  scene: CpuRigidScene;
  weights: ParsedNedoWeights;
  iterations: number;
  planes?: readonly CpuAnalyticCollider[];
}

/**
 * Execute one exact NeDO implicit Euler substep on CPU (matches GPU solver equations).
 */
export function stepCpuReference(
  state: CpuSceneState | null,
  weights: ParsedNedoWeights,
  cfg: CpuStepConfig,
  rigid?: CpuRigidStepBinding | null,
): { gradRms: Float32Array; logScale: Float32Array } {
  const hasRig = rigid != null && rigid.scene.numBodies > 0;
  if (!state || state.numVertices === 0) {
    if (hasRig) {
      const dt = cfg.dt;
      const [gx, gy, gz] = cfg.gravity;
      const rs = rigid!.scene;
      const planes = rigid!.planes ?? (state ? state.colliders : []);
      beginRigidSubstepCpu(rs, [gx, gy, gz], dt, cfg.initialization);
      rs.activeContacts = rs.rigidContactEnabled
        ? detectRigidContactsCpu(rs, planes, rs.contactDetectionMargin)
        : [];
      for (let iter = 0; iter < rigid!.iterations; iter++) {
        evalRigidBaseForcesCpu(rs, planes, dt, cfg.frictionEps);
        iterateRigidOptimizerCpu(rs, rigid!.weights, iter === 0);
      }
      finalizeRigidSubstepCpu(rs, [gx, gy, gz], dt);
    }
    return { gradRms: new Float32Array(0), logScale: new Float32Array(0) };
  }

  const N = state.numVertices;
  const dt = cfg.dt;
  const invDt2 = 1.0 / (dt * dt);
  const [gx, gy, gz] = cfg.gravity;
  const gMag = Math.hypot(gx, gy, gz);
  const gHatX = gMag > 0 ? gx / gMag : 0;
  const gHatY = gMag > 0 ? gy / gMag : -1;
  const gHatZ = gMag > 0 ? gz / gMag : 0;
  const frictionSmooth = cfg.frictionEps * dt;

  if (hasRig) {
    beginRigidSubstepCpu(rigid!.scene, [gx, gy, gz], dt, cfg.initialization);
    rigid!.scene.activeContacts = rigid!.scene.rigidContactEnabled
      ? detectRigidContactsCpu(rigid!.scene, state.colliders, rigid!.scene.contactDetectionMargin)
      : [];
  }

  const datEnabled = Boolean(cfg.dat);
  const datGamma = cfg.datGamma ?? 0.85;
  const queryRadius = cfg.queryRadius ?? 0.01;
  const clothContactRadius = cfg.clothContactRadius ?? 0.002;
  const clothContactStiffness = cfg.clothContactStiffness ?? 1000.0;
  const edgeEps = cfg.edgeEps ?? 1e-5;
  const exactRefresh = (cfg.refreshMode ?? 'dat-exact') === 'dat-exact';
  const hasSurface =
    Boolean(cfg.selfContact) &&
    state.surfFaces !== undefined &&
    state.surfEdges !== undefined &&
    state.surfVertMask !== undefined &&
    state.vertBodyIds !== undefined &&
    state.vertAllowSelf !== undefined &&
    state.vtExcluded !== undefined &&
    state.eeExcluded !== undefined &&
    (state.surfFaces.length > 0 || state.surfEdges.length > 0);
  const budgetR = hasSurface && exactRefresh ? 0.5 * datGamma * queryRadius : 0.0;
  // Tet-DAT inversion truncation, mirroring the GPU datTruncateTet pass (predict + every
  // solver iteration, only when DAT is enabled). Previously CPU had no counterpart, so the
  // guard changed GPU trajectories with no CPU equivalent.
  const tetGuard: CpuTetDatGuard | null =
    cfg.tetInversionGuard && state.tets.length > 0
      ? { tets: state.tets, tetDmInv: state.tetDmInv, minJacobian: cfg.tetMinJacobian ?? 0.05 }
      : null;

  const refreshSnapshot = (refPositions: Float32Array): void => {
    if (!hasSurface) return;
    state.contactSnapshot = detectSelfContactPairsCpu(
      refPositions,
      N,
      state.surfVertMask!,
      state.vertBodyIds!,
      state.vertAllowSelf!,
      state.surfFaces!,
      state.surfEdges!,
      state.vtExcluded!,
      state.eeExcluded!,
      queryRadius,
      edgeEps,
      state.disabled,
      state.inactive,
      state.vertCollisionFilter,
    );
  };

  const colliderFilterMatches = (vid: number, col: CpuAnalyticCollider): boolean => {
    const vf = state.vertCollisionFilter ? state.vertCollisionFilter[vid] : 0xffffffff;
    const vg = vf & 0xffff;
    const vm = vf >>> 16;
    const cg = (col.collisionGroup ?? 0xffff) & 0xffff;
    const cm = (col.collisionMask ?? 0xffff) & 0xffff;
    return (vg & cm) !== 0 && (cg & vm) !== 0;
  };

  const target = new Float32Array(N * 3);

  const predictKinDriven = new Uint8Array(N);
  const makeColliderProject = (isPredict: boolean) => (
    vid: number,
    cx: number, cy: number, cz: number,
    disp: Float32Array,
    o: number,
  ): void => {
    if (state.colliders.length === 0) return;
    const minGap = 1e-5;
    let dx = disp[o], dy = disp[o + 1], dz = disp[o + 2];

    if (isPredict) {
      let swX = 0, swY = 0, swZ = 0, swW = 0, swHits = 0;
      let swMvX = 0, swMvY = 0, swMvZ = 0;
      for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
        const col = state.colliders[cIdx];
        if (!col.enabled || !colliderFilterMatches(vid, col)) continue;
        if (!colliderMovedCpu(col)) continue;
        const sw = evalSweptSupportCpu(col, cx, cy, cz, dx, dy, dz, minGap);
        if (sw.hit) {
          const sCur = evalAnalyticColliderSDF(col, cx, cy, cz).gap;
          const sPrev = sw.gapPrev - minGap;
          const targetS = sCur > minGap ? Math.max(minGap, sPrev * (1.0 - datGamma)) : minGap;
          const sNext = sw.nx * ((cx + dx) - sw.sx) + sw.ny * ((cy + dy) - sw.sy) + sw.nz * ((cz + dz) - sw.sz) - minGap;
          if (sNext < targetS) {
            const push = targetS - sNext;
            swX += push * push * sw.nx;
            swY += push * push * sw.ny;
            swZ += push * push * sw.nz;
            const cmx = col.type === 'capsule'
              ? 0.5 * ((col.p0[0] + col.p1[0]) - (col.prevP0[0] + col.prevP1[0]))
              : col.p0[0] - col.prevP0[0];
            const cmy = col.type === 'capsule'
              ? 0.5 * ((col.p0[1] + col.p1[1]) - (col.prevP0[1] + col.prevP1[1]))
              : col.p0[1] - col.prevP0[1];
            const cmz = col.type === 'capsule'
              ? 0.5 * ((col.p0[2] + col.p1[2]) - (col.prevP0[2] + col.prevP1[2]))
              : col.p0[2] - col.prevP0[2];
            swMvX += push * cmx;
            swMvY += push * cmy;
            swMvZ += push * cmz;
            swW += push;
            swHits++;
          }
        }
      }
      let swPushX = 0, swPushY = 0, swPushZ = 0, swPushLen = 0;
      let swColMvX = 0, swColMvY = 0, swColMvZ = 0;
      if (swW > 0) {
        let effW = swW;
        if (swHits >= 2) {
          const swLen = Math.hypot(swX, swY, swZ);
          if (swLen > 1e-8) {
            const ux = swX / swLen, uy = swY / swLen, uz = swZ / swLen;
            let projW = 0;
            for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
              const col = state.colliders[cIdx];
              if (!col.enabled || !colliderFilterMatches(vid, col)) continue;
              if (!colliderMovedCpu(col)) continue;
              const sw = evalSweptSupportCpu(col, cx, cy, cz, dx, dy, dz, minGap);
              if (sw.hit) {
                const sCur = evalAnalyticColliderSDF(col, cx, cy, cz).gap;
                const sPrev = sw.gapPrev - minGap;
                const targetS = sCur > minGap ? Math.max(minGap, sPrev * (1.0 - datGamma)) : minGap;
                const sNext = sw.nx * ((cx + dx) - sw.sx) + sw.ny * ((cy + dy) - sw.sy) + sw.nz * ((cz + dz) - sw.sz) - minGap;
                if (sNext < targetS) {
                  const push = targetS - sNext;
                  const c = Math.max(sw.nx * ux + sw.ny * uy + sw.nz * uz, 0);
                  projW += push * c * c;
                }
              }
            }
            effW = Math.max(projW, 0.35 * swW);
          }
        }
        const invW = 1.0 / effW;
        swPushX = swX * invW;
        swPushY = swY * invW;
        swPushZ = swZ * invW;
        swPushLen = Math.hypot(swPushX, swPushY, swPushZ);
        swColMvX = swMvX / swW;
        swColMvY = swMvY / swW;
        swColMvZ = swMvZ / swW;
        dx += swPushX;
        dy += swPushY;
        dz += swPushZ;
      }

      if (dx * dx + dy * dy + dz * dz > 0) {
        // Two-phase static clamp: non-plane colliders first, then plane boundaries (floors/walls)
        // last so no capsule/sphere/box/cylinder can ever push a vertex through an earlier-indexed floor plane!
        for (let phase = 0; phase < 2; phase++) {
          for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
            const col = state.colliders[cIdx];
            if (!col.enabled) continue;
            if ((col.type === 'plane') !== (phase === 1)) continue;
            if (!colliderFilterMatches(vid, col)) continue;
            const sdf = evalAnalyticColliderSDF(col, cx, cy, cz);
            const s0 = sdf.gap - minGap;
            const isStaticCol = !colliderMovedCpu(col);
            const effGap = isStaticCol ? (s0 > 0 ? s0 : sdf.gap) : s0;
            const dn = sdf.nx * dx + sdf.ny * dy + sdf.nz * dz;
            if ((effGap > 0 && effGap + dn < 0) || (isStaticCol && effGap <= 0 && dn < 0)) {
              const allowedDn = effGap > 0 ? -effGap * datGamma : 0;
              const blocked = allowedDn - dn;
              dx += blocked * sdf.nx;
              dy += blocked * sdf.ny;
              dz += blocked * sdf.nz;
              // Tangent-preserving floor/wall pinch slide: if a moving collider pushes into a static
              // collider (e.g. foot stepping onto cloth on floor), glide laterally along the static surface
              // instead of trapping the vertex inside the moving collider.
              if (swPushLen > 1e-7 && isStaticCol) {
                const swDot = swPushX * sdf.nx + swPushY * sdf.ny + swPushZ * sdf.nz;
                if (swDot < -0.25 * swPushLen) {
                  const tx = swPushX - swDot * sdf.nx;
                  const ty = swPushY - swDot * sdf.ny;
                  const tz = swPushZ - swDot * sdf.nz;
                  const tLen = Math.hypot(tx, ty, tz);
                  if (tLen > 0.08 * swPushLen) {
                    const addT = Math.min(blocked, swPushLen - tLen);
                    if (addT > 0) {
                      const invT = addT / tLen;
                      dx += tx * invT;
                      dy += ty * invT;
                      dz += tz * invT;
                    }
                  } else {
                    const mvDot = swColMvX * sdf.nx + swColMvY * sdf.ny + swColMvZ * sdf.nz;
                    const mtx = swColMvX - mvDot * sdf.nx;
                    const mty = swColMvY - mvDot * sdf.ny;
                    const mtz = swColMvZ - mvDot * sdf.nz;
                    const mvLen = Math.hypot(mtx, mty, mtz);
                    if (mvLen > 1e-6) {
                      const invM = Math.min(blocked, mvLen) / mvLen;
                      dx += mtx * invM;
                      dy += mty * invM;
                      dz += mtz * invM;
                    }
                  }
                }
              }
            }
          }
        }
      }

      if (swW > 0) {
        predictKinDriven[vid] = 1;
        // Persist post-clamp target so subsequent predict DAT sweeps (sw = 1, 2) never pull underground
        target[o] = cx + dx;
        target[o + 1] = cy + dy;
        target[o + 2] = cz + dz;
      }
      disp[o] = dx;
      disp[o + 1] = dy;
      disp[o + 2] = dz;
      return;
    }

    if (dx * dx + dy * dy + dz * dz > 0) {
      for (let phase = 0; phase < 2; phase++) {
        for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
          const col = state.colliders[cIdx];
          if (!col.enabled) continue;
          if ((col.type === 'plane') !== (phase === 1)) continue;
          if (!colliderFilterMatches(vid, col)) continue;
          const sdf = evalAnalyticColliderSDF(col, cx, cy, cz);
          const s0 = sdf.gap - minGap;
          const dn = sdf.nx * dx + sdf.ny * dy + sdf.nz * dz;
          if (s0 + dn < 0 && dn < 0) {
            const allow = Math.max(Math.max(s0, 0) * datGamma, 1e-4);
            if (dn < -allow) {
              const push = (-allow) - dn;
              dx += push * sdf.nx;
              dy += push * sdf.ny;
              dz += push * sdf.nz;
            }
          }
        }
      }
    }
    disp[o] = dx;
    disp[o + 1] = dy;
    disp[o + 2] = dz;
  };
  const colliderProjectPredict = makeColliderProject(true);
  const colliderProjectIter = makeColliderProject(false);

  const doAnalyticSurface =
    Boolean(cfg.analyticSurfaceContact) &&
    state.surfFaces !== undefined &&
    state.surfFaces.length > 0 &&
    state.colliders.some((c) => c.enabled && c.type !== 'plane');

  const makeSurfaceColliderProject = (isPredict: boolean) =>
    doAnalyticSurface
      ? (current: Float32Array, disp: Float32Array): void => {
        const sf: Uint32Array = state.surfFaces!;
        const numFaces = sf.length / 4;
        const minGap = 1e-5;
        const corrBuf = new Float32Array(N * 4);
        for (let f = 0; f < numFaces; f++) {
          const t0 = sf[f * 4], t1 = sf[f * 4 + 1], t2 = sf[f * 4 + 2];
          if ((state.inactive && state.inactive[t0] !== 0) || (state.disabled && state.disabled[t0] !== 0)) {
            continue;
          }
          const free0 = state.pinned[t0] === 0;
          const free1 = state.pinned[t1] === 0;
          const free2 = state.pinned[t2] === 0;
          if (!free0 && !free1 && !free2) continue;
          const d0x = disp[t0 * 3], d0y = disp[t0 * 3 + 1], d0z = disp[t0 * 3 + 2];
          const d1x = disp[t1 * 3], d1y = disp[t1 * 3 + 1], d1z = disp[t1 * 3 + 2];
          const d2x = disp[t2 * 3], d2y = disp[t2 * 3 + 1], d2z = disp[t2 * 3 + 2];
          const hasDisp = (d0x * d0x + d0y * d0y + d0z * d0z + d1x * d1x + d1y * d1y + d1z * d1z + d2x * d2x + d2y * d2y + d2z * d2z) > 0;
          if (!isPredict && !hasDisp) continue;

          const p0x = current[t0 * 3], p0y = current[t0 * 3 + 1], p0z = current[t0 * 3 + 2];
          const p1x = current[t1 * 3], p1y = current[t1 * 3 + 1], p1z = current[t1 * 3 + 2];
          const p2x = current[t2 * 3], p2y = current[t2 * 3 + 1], p2z = current[t2 * 3 + 2];

          const e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
          const e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
          const rfnx = e1y * e2z - e1z * e2y;
          const rfny = e1z * e2x - e1x * e2z;
          const rfnz = e1x * e2y - e1y * e2x;
          const fnLen = Math.hypot(rfnx, rfny, rfnz);
          const invFnx = fnLen > 1e-8 ? -rfnx / fnLen : 0;
          const invFny = fnLen > 1e-8 ? -rfny / fnLen : 1;
          const invFnz = fnLen > 1e-8 ? -rfnz / fnLen : 0;

          for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
            const col = state.colliders[cIdx];
            if (!col.enabled || col.type === 'plane' || !colliderFilterMatches(t0, col)) continue;
            const moved = colliderMovedCpu(col);
            if (!hasDisp && !(isPredict && moved)) continue;

            if (isPredict && moved && (col.type === 'capsule' || col.type === 'sphere')) {
              let gapPrev = 1e9;
              let pnx = 0, pny = 1, pnz = 0;
              let bu = 1 / 3, bv = 1 / 3, bw = 1 / 3;
              let sx = 0, sy = 0, sz = 0;
              let sweptHit = false;
              const end0x = p0x + d0x, end0y = p0y + d0y, end0z = p0z + d0z;
              const end1x = p1x + d1x, end1y = p1y + d1y, end1z = p1z + d1z;
              const end2x = p2x + d2x, end2y = p2y + d2y, end2z = p2z + d2z;
              if (col.type === 'capsule') {
                const res = closestTriSegmentCpu(
                  p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                  col.prevP0[0], col.prevP0[1], col.prevP0[2], col.prevP1[0], col.prevP1[1], col.prevP1[2],
                );
                const d = Math.sqrt(Math.max(res.distSq, 0));
                gapPrev = d - col.radius;
                bu = res.bu; bv = res.bv; bw = res.bw;
                if (gapPrev > -0.5 * col.radius) {
                  const ex = bu * end0x + bv * end1x + bw * end2x;
                  const ey = bu * end0y + bv * end1y + bw * end2y;
                  const ez = bu * end0z + bv * end1z + bw * end2z;
                  const curAbx = col.p1[0] - col.p0[0], curAby = col.p1[1] - col.p0[1], curAbz = col.p1[2] - col.p0[2];
                  const cx = col.p0[0] + res.segT * curAbx;
                  const cy = col.p0[1] + res.segT * curAby;
                  const cz = col.p0[2] + res.segT * curAbz;
                  const rx = res.tpx - res.spx, ry = res.tpy - res.spy, rz = res.tpz - res.spz;
                  const dRelX = (ex - res.tpx) - (cx - res.spx);
                  const dRelY = (ey - res.tpy) - (cy - res.spy);
                  const dRelZ = (ez - res.tpz) - (cz - res.spz);
                  const dRelSq = dRelX * dRelX + dRelY * dRelY + dRelZ * dRelZ;
                  const tau = dRelSq > 1e-12
                    ? Math.max(0, Math.min(1, -(rx * dRelX + ry * dRelY + rz * dRelZ) / dRelSq))
                    : 0;
                  const qx = rx + tau * dRelX, qy = ry + tau * dRelY, qz = rz + tau * dRelZ;
                  const thr = col.radius + minGap;
                  const curAbSq = curAbx * curAbx + curAby * curAby + curAbz * curAbz;
                  const tNext = curAbSq > 1e-12
                    ? Math.max(0, Math.min(1, ((ex - col.p0[0]) * curAbx + (ey - col.p0[1]) * curAby + (ez - col.p0[2]) * curAbz) / curAbSq))
                    : 0;
                  const curCNextX = col.p0[0] + tNext * curAbx;
                  const curCNextY = col.p0[1] + tNext * curAby;
                  const curCNextZ = col.p0[2] + tNext * curAbz;
                  const nex = ex - curCNextX, ney = ey - curCNextY, nez = ez - curCNextZ;
                  if (d > 1e-6) { pnx = rx / d; pny = ry / d; pnz = rz / d; }
                  const pAbx = col.prevP1[0] - col.prevP0[0], pAby = col.prevP1[1] - col.prevP0[1], pAbz = col.prevP1[2] - col.prevP0[2];
                  const pAbSq = pAbx * pAbx + pAby * pAby + pAbz * pAbz;
                  if (pAbSq > 1e-12 && curAbSq > 1e-12) {
                    const invP = 1.0 / Math.sqrt(pAbSq), invC = 1.0 / Math.sqrt(curAbSq);
                    [pnx, pny, pnz] = rotateShortestArcCpu(
                      pAbx * invP, pAby * invP, pAbz * invP,
                      curAbx * invC, curAby * invC, curAbz * invC,
                      pnx, pny, pnz,
                    );
                  }
                  let useCx = cx, useCy = cy, useCz = cz;
                  if (curAbSq > 1e-12 && tNext > 1e-4 && tNext < 0.9999) {
                    const invC = 1.0 / Math.sqrt(curAbSq);
                    const ax = curAbx * invC, ay = curAby * invC, az = curAbz * invC;
                    const proj = pnx * ax + pny * ay + pnz * az;
                    const npx = pnx - proj * ax, npy = pny - proj * ay, npz = pnz - proj * az;
                    const npLen = Math.hypot(npx, npy, npz);
                    if (npLen > 1e-3) {
                      pnx = npx / npLen; pny = npy / npLen; pnz = npz / npLen;
                      useCx = curCNextX; useCy = curCNextY; useCz = curCNextZ;
                    }
                  }
                  sx = useCx + pnx * col.radius; sy = useCy + pny * col.radius; sz = useCz + pnz * col.radius;
                  if (gapPrev > minGap) {
                    const insideNext = nex * nex + ney * ney + nez * nez < thr * thr;
                    const tunneled = (qx * qx + qy * qy + qz * qz < thr * thr) && (pnx * (ex - useCx) + pny * (ey - useCy) + pnz * (ez - useCz) < 0);
                    sweptHit = insideNext || tunneled;
                  } else {
                    const sNext = pnx * (ex - sx) + pny * (ey - sy) + pnz * (ez - sz) - minGap;
                    sweptHit = sNext < gapPrev - 1e-4;
                  }
                }
              } else {
                const cl = triangleClosestPointCpu(
                  p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                  col.prevP0[0], col.prevP0[1], col.prevP0[2],
                );
                const rx = cl.px - col.prevP0[0], ry = cl.py - col.prevP0[1], rz = cl.pz - col.prevP0[2];
                const d = Math.hypot(rx, ry, rz);
                gapPrev = d - col.radius;
                bu = cl.bu; bv = cl.bv; bw = cl.bw;
                if (gapPrev > -0.5 * col.radius) {
                  const ex = bu * end0x + bv * end1x + bw * end2x;
                  const ey = bu * end0y + bv * end1y + bw * end2y;
                  const ez = bu * end0z + bv * end1z + bw * end2z;
                  const dRelX = (ex - cl.px) - (col.p0[0] - col.prevP0[0]);
                  const dRelY = (ey - cl.py) - (col.p0[1] - col.prevP0[1]);
                  const dRelZ = (ez - cl.pz) - (col.p0[2] - col.prevP0[2]);
                  const dRelSq = dRelX * dRelX + dRelY * dRelY + dRelZ * dRelZ;
                  const tau = dRelSq > 1e-12
                    ? Math.max(0, Math.min(1, -(rx * dRelX + ry * dRelY + rz * dRelZ) / dRelSq))
                    : 0;
                  const qx = rx + tau * dRelX, qy = ry + tau * dRelY, qz = rz + tau * dRelZ;
                  const thr = col.radius + minGap;
                  const nex = ex - col.p0[0], ney = ey - col.p0[1], nez = ez - col.p0[2];
                  if (d > 1e-6) { pnx = rx / d; pny = ry / d; pnz = rz / d; }
                  sx = col.p0[0] + pnx * col.radius; sy = col.p0[1] + pny * col.radius; sz = col.p0[2] + pnz * col.radius;
                  if (gapPrev > minGap) {
                    const insideNext = nex * nex + ney * ney + nez * nez < thr * thr;
                    const tunneled = (qx * qx + qy * qy + qz * qz < thr * thr) && (pnx * nex + pny * ney + pnz * nez < 0);
                    sweptHit = insideNext || tunneled;
                  } else {
                    const sNext = pnx * (ex - sx) + pny * (ey - sy) + pnz * (ez - sz) - minGap;
                    sweptHit = sNext < gapPrev - 1e-4;
                  }
                }
              }
              if (sweptHit) {
                const ex = bu * end0x + bv * end1x + bw * end2x;
                const ey = bu * end0y + bv * end1y + bw * end2y;
                const ez = bu * end0z + bv * end1z + bw * end2z;
                const curPtX = bu * p0x + bv * p1x + bw * p2x;
                const curPtY = bu * p0y + bv * p1y + bw * p2y;
                const curPtZ = bu * p0z + bv * p1z + bw * p2z;
                const sCur = evalAnalyticColliderSDF(col, curPtX, curPtY, curPtZ).gap;
                const sPrev = gapPrev - minGap;
                const targetS = sCur > minGap ? Math.max(minGap, sPrev * (1.0 - datGamma)) : minGap;
                const sNext = pnx * (ex - sx) + pny * (ey - sy) + pnz * (ez - sz) - minGap;
                if (sNext < targetS) {
                  const deltaDn = targetS - sNext;
                  const m0 = Math.min(1, Math.max(0, bu * 50));
                  const m1 = Math.min(1, Math.max(0, bv * 50));
                  const m2 = Math.min(1, Math.max(0, bw * 50));
                  const r0 = free0 && bu > 0 ? m0 * Math.max(0, targetS - (pnx * (end0x - sx) + pny * (end0y - sy) + pnz * (end0z - sz) - minGap)) : 0;
                  const r1 = free1 && bv > 0 ? m1 * Math.max(0, targetS - (pnx * (end1x - sx) + pny * (end1y - sy) + pnz * (end1z - sz) - minGap)) : 0;
                  const r2 = free2 && bw > 0 ? m2 * Math.max(0, targetS - (pnx * (end2x - sx) + pny * (end2y - sy) + pnz * (end2z - sz) - minGap)) : 0;
                  const rBary = bu * r0 + bv * r1 + bw * r2;
                  if (rBary > 1e-9) {
                    const sc = Math.min(deltaDn / rBary, 1.0);
                    if (r0 > 0) {
                      const dv = r0 * sc;
                      if (dv > 1e-9) {
                        const w = bu * dv; const b = t0 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                    if (r1 > 0) {
                      const dv = r1 * sc;
                      if (dv > 1e-9) {
                        const w = bv * dv; const b = t1 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                    if (r2 > 0) {
                      const dv = r2 * sc;
                      if (dv > 1e-9) {
                        const w = bw * dv; const b = t2 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                  }
                }
                continue;
              }
            }

            let gap = 1e9;
            let nx = invFnx, ny = invFny, nz = invFnz;
            let bu = 1 / 3, bv = 1 / 3, bw = 1 / 3;
            if (col.type === 'capsule') {
              const res = closestTriSegmentCpu(
                p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                col.p0[0], col.p0[1], col.p0[2], col.p1[0], col.p1[1], col.p1[2],
              );
              const d = Math.sqrt(Math.max(res.distSq, 0));
              gap = d - col.radius;
              bu = res.bu; bv = res.bv; bw = res.bw;
              if (d > 1e-6) {
                nx = (res.tpx - res.spx) / d;
                ny = (res.tpy - res.spy) / d;
                nz = (res.tpz - res.spz) / d;
              } else if (moved) {
                const mvx = 0.5 * ((col.p0[0] + col.p1[0]) - (col.prevP0[0] + col.prevP1[0]));
                const mvy = 0.5 * ((col.p0[1] + col.p1[1]) - (col.prevP0[1] + col.prevP1[1]));
                const mvz = 0.5 * ((col.p0[2] + col.p1[2]) - (col.prevP0[2] + col.prevP1[2]));
                const mLen = Math.hypot(mvx, mvy, mvz);
                if (mLen > 1e-7) { nx = mvx / mLen; ny = mvy / mLen; nz = mvz / mLen; }
              }
            } else if (col.type === 'sphere') {
              const cl = triangleClosestPointCpu(
                p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
                col.p0[0], col.p0[1], col.p0[2],
              );
              const sx = cl.px - col.p0[0], sy = cl.py - col.p0[1], sz = cl.pz - col.p0[2];
              const d = Math.hypot(sx, sy, sz);
              gap = d - col.radius;
              bu = cl.bu; bv = cl.bv; bw = cl.bw;
              if (d > 1e-6) { nx = sx / d; ny = sy / d; nz = sz / d; }
              else if (moved) {
                const mvx = col.p0[0] - col.prevP0[0], mvy = col.p0[1] - col.prevP0[1], mvz = col.p0[2] - col.prevP0[2];
                const mLen = Math.hypot(mvx, mvy, mvz);
                if (mLen > 1e-7) { nx = mvx / mLen; ny = mvy / mLen; nz = mvz / mLen; }
              }
            } else {
              const pts: Array<[number, number, number, number, number, number]> = [
                [0.5 * (p0x + p1x), 0.5 * (p0y + p1y), 0.5 * (p0z + p1z), 0.5, 0.5, 0],
                [0.5 * (p1x + p2x), 0.5 * (p1y + p2y), 0.5 * (p1z + p2z), 0, 0.5, 0.5],
                [0.5 * (p2x + p0x), 0.5 * (p2y + p0y), 0.5 * (p2z + p0z), 0.5, 0, 0.5],
                [(p0x + p1x + p2x) / 3, (p0y + p1y + p2y) / 3, (p0z + p1z + p2z) / 3, 1 / 3, 1 / 3, 1 / 3],
              ];
              for (let s = 0; s < 4; s++) {
                const pt = pts[s];
                const smp = evalAnalyticColliderSDF(col, pt[0], pt[1], pt[2]);
                if (smp.gap < gap) {
                  gap = smp.gap;
                  nx = smp.nx; ny = smp.ny; nz = smp.nz;
                  bu = pt[3]; bv = pt[4]; bw = pt[5];
                }
              }
            }
            if (isPredict && moved && (col.type === 'capsule' || col.type === 'sphere') && gap < minGap) {
              // Secondary swept-CCD fallback at the post-move closest point (bu, bv, bw)
              const curPtX = bu * p0x + bv * p1x + bw * p2x;
              const curPtY = bu * p0y + bv * p1y + bw * p2y;
              const curPtZ = bu * p0z + bv * p1z + bw * p2z;
              const end0x = p0x + d0x, end0y = p0y + d0y, end0z = p0z + d0z;
              const end1x = p1x + d1x, end1y = p1y + d1y, end1z = p1z + d1z;
              const end2x = p2x + d2x, end2y = p2y + d2y, end2z = p2z + d2z;
              const endPtX = bu * end0x + bv * end1x + bw * end2x;
              const endPtY = bu * end0y + bv * end1y + bw * end2y;
              const endPtZ = bu * end0z + bv * end1z + bw * end2z;
              let prevCx = col.prevP0[0], prevCy = col.prevP0[1], prevCz = col.prevP0[2];
              let curCx = col.p0[0], curCy = col.p0[1], curCz = col.p0[2];
              let tC = 0;
              if (col.type === 'capsule') {
                const pAbx = col.prevP1[0] - col.prevP0[0], pAby = col.prevP1[1] - col.prevP0[1], pAbz = col.prevP1[2] - col.prevP0[2];
                const pAbSq = pAbx * pAbx + pAby * pAby + pAbz * pAbz;
                const tP = pAbSq > 1e-12
                  ? Math.max(0, Math.min(1, ((curPtX - col.prevP0[0]) * pAbx + (curPtY - col.prevP0[1]) * pAby + (curPtZ - col.prevP0[2]) * pAbz) / pAbSq))
                  : 0;
                prevCx = col.prevP0[0] + tP * pAbx;
                prevCy = col.prevP0[1] + tP * pAby;
                prevCz = col.prevP0[2] + tP * pAbz;
                const cAbx = col.p1[0] - col.p0[0], cAby = col.p1[1] - col.p0[1], cAbz = col.p1[2] - col.p0[2];
                const cAbSq = cAbx * cAbx + cAby * cAby + cAbz * cAbz;
                tC = cAbSq > 1e-12
                  ? Math.max(0, Math.min(1, ((endPtX - col.p0[0]) * cAbx + (endPtY - col.p0[1]) * cAby + (endPtZ - col.p0[2]) * cAbz) / cAbSq))
                  : 0;
                curCx = col.p0[0] + tC * cAbx;
                curCy = col.p0[1] + tC * cAby;
                curCz = col.p0[2] + tC * cAbz;
              }
              const rx = curPtX - prevCx, ry = curPtY - prevCy, rz = curPtZ - prevCz;
              const dPrev = Math.hypot(rx, ry, rz);
              const gapPrev2 = dPrev - col.radius;
              if (gapPrev2 > -0.5 * col.radius) {
                const dRelX = (endPtX - curPtX) - (curCx - prevCx);
                const dRelY = (endPtY - curPtY) - (curCy - prevCy);
                const dRelZ = (endPtZ - curPtZ) - (curCz - prevCz);
                let pnx = nx, pny = ny, pnz = nz;
                if (gapPrev2 > minGap) {
                  const thr = col.radius + minGap;
                  const qa = dRelX * dRelX + dRelY * dRelY + dRelZ * dRelZ;
                  const qb = rx * dRelX + ry * dRelY + rz * dRelZ;
                  const qc = rx * rx + ry * ry + rz * rz - thr * thr;
                  let tauHit = 0;
                  if (qa > 1e-12 && qc > 0) {
                    const disc = Math.max(qb * qb - qa * qc, 0);
                    tauHit = Math.max(0, Math.min(1, (-qb - Math.sqrt(disc)) / qa));
                  }
                  const hx = rx + tauHit * dRelX, hy = ry + tauHit * dRelY, hz = rz + tauHit * dRelZ;
                  const hLen = Math.hypot(hx, hy, hz);
                  if (hLen > 1e-6) { pnx = hx / hLen; pny = hy / hLen; pnz = hz / hLen; }
                } else if (dPrev > 1e-6) {
                  pnx = rx / dPrev; pny = ry / dPrev; pnz = rz / dPrev;
                }
                if (col.type === 'capsule') {
                  const cAbx = col.p1[0] - col.p0[0], cAby = col.p1[1] - col.p0[1], cAbz = col.p1[2] - col.p0[2];
                  const cAbSq = cAbx * cAbx + cAby * cAby + cAbz * cAbz;
                  if (cAbSq > 1e-12 && tC > 1e-4 && tC < 0.9999) {
                    const invC = 1 / Math.sqrt(cAbSq);
                    const ax = cAbx * invC, ay = cAby * invC, az = cAbz * invC;
                    const proj = pnx * ax + pny * ay + pnz * az;
                    const npx = pnx - proj * ax, npy = pny - proj * ay, npz = pnz - proj * az;
                    const npLen = Math.hypot(npx, npy, npz);
                    if (npLen > 1e-3) { pnx = npx / npLen; pny = npy / npLen; pnz = npz / npLen; }
                  }
                }
                const sx = curCx + pnx * col.radius, sy = curCy + pny * col.radius, sz = curCz + pnz * col.radius;
                const sNext = pnx * (endPtX - sx) + pny * (endPtY - sy) + pnz * (endPtZ - sz) - minGap;
                const targetS = minGap;
                const hitCond = gapPrev2 > minGap ? sNext < targetS : sNext < gapPrev2 - 1e-4;
                if (hitCond && sNext < targetS) {
                  const deltaDn = targetS - sNext;
                  const m0 = Math.min(1, Math.max(0, bu * 50));
                  const m1 = Math.min(1, Math.max(0, bv * 50));
                  const m2 = Math.min(1, Math.max(0, bw * 50));
                  const r0 = free0 && bu > 0 ? m0 * Math.max(0, targetS - (pnx * (end0x - sx) + pny * (end0y - sy) + pnz * (end0z - sz) - minGap)) : 0;
                  const r1 = free1 && bv > 0 ? m1 * Math.max(0, targetS - (pnx * (end1x - sx) + pny * (end1y - sy) + pnz * (end1z - sz) - minGap)) : 0;
                  const r2 = free2 && bw > 0 ? m2 * Math.max(0, targetS - (pnx * (end2x - sx) + pny * (end2y - sy) + pnz * (end2z - sz) - minGap)) : 0;
                  const rBary = bu * r0 + bv * r1 + bw * r2;
                  if (rBary > 1e-9) {
                    const sc = Math.min(deltaDn / rBary, 1.0);
                    if (r0 > 0) {
                      const dv = r0 * sc;
                      if (dv > 1e-9) {
                        const w = bu * dv; const b = t0 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                    if (r1 > 0) {
                      const dv = r1 * sc;
                      if (dv > 1e-9) {
                        const w = bv * dv; const b = t1 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                    if (r2 > 0) {
                      const dv = r2 * sc;
                      if (dv > 1e-9) {
                        const w = bw * dv; const b = t2 * 4;
                        corrBuf[b] += w * dv * pnx; corrBuf[b + 1] += w * dv * pny; corrBuf[b + 2] += w * dv * pnz; corrBuf[b + 3] += w;
                      }
                    }
                  }
                }
                continue;
              }
            }

            const s0 = gap - minGap;
            const dpx = bu * d0x + bv * d1x + bw * d2x;
            const dpy = bu * d0y + bv * d1y + bw * d2y;
            const dpz = bu * d0z + bv * d1z + bw * d2z;
            const dn = nx * dpx + ny * dpy + nz * dpz;
            let allowedDn = 0;
            let deltaDn = 0;
            if (isPredict) {
              if (s0 > 0 && s0 + dn < 0) {
                allowedDn = -s0 * datGamma;
                deltaDn = allowedDn - dn;
              }
            } else if (s0 + dn < 0 && dn < 0) {
              const allow = Math.max(Math.max(s0, 0) * datGamma, 1e-4);
              if (dn < -allow) {
                allowedDn = -allow;
                deltaDn = allowedDn - dn;
              }
            }
            if (deltaDn > 0) {
              const m0 = Math.min(1, Math.max(0, bu * 50));
              const m1 = Math.min(1, Math.max(0, bv * 50));
              const m2 = Math.min(1, Math.max(0, bw * 50));
              const r0 = free0 && bu > 0 ? m0 * Math.max(0, allowedDn - (nx * d0x + ny * d0y + nz * d0z)) : 0;
              const r1 = free1 && bv > 0 ? m1 * Math.max(0, allowedDn - (nx * d1x + ny * d1y + nz * d1z)) : 0;
              const r2 = free2 && bw > 0 ? m2 * Math.max(0, allowedDn - (nx * d2x + ny * d2y + nz * d2z)) : 0;
              const rBary = bu * r0 + bv * r1 + bw * r2;
              if (rBary > 1e-9) {
                const sc = Math.min(deltaDn / rBary, 1.0);
                if (r0 > 0) {
                  const dv = r0 * sc;
                  if (dv > 1e-9) {
                    const w = bu * dv; const b = t0 * 4;
                    corrBuf[b] += w * dv * nx; corrBuf[b + 1] += w * dv * ny; corrBuf[b + 2] += w * dv * nz; corrBuf[b + 3] += w;
                  }
                }
                if (r1 > 0) {
                  const dv = r1 * sc;
                  if (dv > 1e-9) {
                    const w = bv * dv; const b = t1 * 4;
                    corrBuf[b] += w * dv * nx; corrBuf[b + 1] += w * dv * ny; corrBuf[b + 2] += w * dv * nz; corrBuf[b + 3] += w;
                  }
                }
                if (r2 > 0) {
                  const dv = r2 * sc;
                  if (dv > 1e-9) {
                    const w = bw * dv; const b = t2 * 4;
                    corrBuf[b] += w * dv * nx; corrBuf[b + 1] += w * dv * ny; corrBuf[b + 2] += w * dv * nz; corrBuf[b + 3] += w;
                  }
                }
              }
            }
          }
        }
        for (let i = 0; i < N; i++) {
          const wSum = corrBuf[i * 4 + 3];
          if (wSum > 0) {
            const invW = 1 / wSum;
            const cpx = corrBuf[i * 4] * invW;
            const cpy = corrBuf[i * 4 + 1] * invW;
            const cpz = corrBuf[i * 4 + 2] * invW;
            let dx = disp[i * 3] + cpx;
            let dy = disp[i * 3 + 1] + cpy;
            let dz = disp[i * 3 + 2] + cpz;
            const cpLen = Math.hypot(cpx, cpy, cpz);
            const curX = current[i * 3], curY = current[i * 3 + 1], curZ = current[i * 3 + 2];
            // Re-enforce static plane colliders so downward triangle-surface pushes never drive vertices underground
            for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
              const col = state.colliders[cIdx];
              if (!col.enabled || col.type !== 'plane' || colliderMovedCpu(col)) continue;
              if (!colliderFilterMatches(i, col)) continue;
              const nx = col.p0[0], ny = col.p0[1], nz = col.p0[2];
              const gap = (curX * nx + curY * ny + curZ * nz) - col.p1[0];
              const s0 = gap - minGap;
              const effGap = s0 > 0 ? s0 : gap;
              const dn = nx * dx + ny * dy + nz * dz;
              if ((effGap > 0 && effGap + dn < 0) || (effGap <= 0 && dn < 0)) {
                const allowedDn = effGap > 0 ? -effGap * datGamma : 0;
                const blocked = allowedDn - dn;
                dx += blocked * nx;
                dy += blocked * ny;
                dz += blocked * nz;
                if (isPredict && cpLen > 1e-7) {
                  const cpDot = cpx * nx + cpy * ny + cpz * nz;
                  if (cpDot < -0.25 * cpLen) {
                    const tx = cpx - cpDot * nx;
                    const ty = cpy - cpDot * ny;
                    const tz = cpz - cpDot * nz;
                    const tLen = Math.hypot(tx, ty, tz);
                    if (tLen > 0.08 * cpLen) {
                      const addT = Math.min(blocked, cpLen - tLen);
                      if (addT > 0) {
                        const invT = addT / tLen;
                        dx += tx * invT;
                        dy += ty * invT;
                        dz += tz * invT;
                      }
                    }
                  }
                }
              }
            }
            disp[i * 3] = dx;
            disp[i * 3 + 1] = dy;
            disp[i * 3 + 2] = dz;
            if (isPredict) {
              predictKinDriven[i] = 1;
              target[i * 3] = curX + dx;
              target[i * 3 + 1] = curY + dy;
              target[i * 3 + 2] = curZ + dz;
            }
          }
        }
      }
    : undefined;
  const surfaceColliderProjectPredict = makeSurfaceColliderProject(true);
  const surfaceColliderProjectIter = makeSurfaceColliderProject(false);

  // 1. Predict inertial & adaptive initial candidate
  const inertial = new Float32Array(N * 3);
  const inactive = state.inactive;
  const disabled = state.disabled;

  for (let i = 0; i < N; i++) {
    const o = i * 3;
    if (inactive && inactive[i] !== 0) {
      inertial[o] = state.positions[o];
      inertial[o + 1] = state.positions[o + 1];
      inertial[o + 2] = state.positions[o + 2];
      target[o] = state.positions[o];
      target[o + 1] = state.positions[o + 1];
      target[o + 2] = state.positions[o + 2];
      continue;
    }
    if (state.pinned[i]) {
      inertial[o] = state.pinTargets[o];
      inertial[o + 1] = state.pinTargets[o + 1];
      inertial[o + 2] = state.pinTargets[o + 2];
      target[o] = state.pinTargets[o];
      target[o + 1] = state.pinTargets[o + 1];
      target[o + 2] = state.pinTargets[o + 2];
      continue;
    }
    const damp = state.dampingRates[i] > 0 ? Math.exp(-state.dampingRates[i] * dt) : 1.0;
    const vs = dt * damp;
    const vx = state.velocities[o], vy = state.velocities[o + 1], vz = state.velocities[o + 2];
    const ix = state.positions[o] + vs * vx;
    const iy = state.positions[o + 1] + vs * vy;
    const iz = state.positions[o + 2] + vs * vz;
    inertial[o] = ix;
    inertial[o + 1] = iy;
    inertial[o + 2] = iz;

    if (cfg.initialization === 'inertial' || gMag === 0) {
      target[o] = ix;
      target[o + 1] = iy;
      target[o + 2] = iz;
    } else if (cfg.initialization === 'gravity') {
      target[o] = ix + gx * dt * dt;
      target[o + 1] = iy + gy * dt * dt;
      target[o + 2] = iz + gz * dt * dt;
    } else {
      // Adaptive VBD init generalized to arbitrary 3D gravity vector
      const dvx = vx - state.prevVelocities[o];
      const dvy = vy - state.prevVelocities[o + 1];
      const dvz = vz - state.prevVelocities[o + 2];
      const aProj = (dvx * gHatX + dvy * gHatY + dvz * gHatZ) / dt;
      const scale = Math.max(0, Math.min(1, aProj / gMag));
      target[o] = ix + scale * gx * dt * dt;
      target[o + 1] = iy + scale * gy * dt * dt;
      target[o + 2] = iz + scale * gz * dt * dt;
    }
  }

  const rigidDatTruncate =
    hasRig && rigid!.scene.shapes.length > 0
      ? (cur: Float32Array, disp: Float32Array, fractions: Float32Array) => {
          applyRigidDatTruncationCpu(
            rigid!.scene,
            cur,
            disp,
            fractions,
            state.pinned,
            inactive,
            state.vertCollisionFilter,
            datGamma,
          );
        }
      : undefined;

  const candidate = new Float32Array(datEnabled ? state.positions : target);
  if (hasSurface && (!state.contactSnapshot || !datEnabled)) {
    refreshSnapshot(candidate);
  }
  if (datEnabled) {
    const predictSweeps = hasSurface && exactRefresh ? 6 : 1;
    for (let sw = 0; sw < predictSweeps; sw++) {
      const needsRef = datProjectCpu(
        candidate,
        target,
        state.pinned,
        state.surfFaces ?? new Uint32Array(0),
        state.surfEdges ?? new Uint32Array(0),
        hasSurface ? (state.contactSnapshot ?? null) : null,
        datGamma,
        budgetR,
        sw === 0 ? colliderProjectPredict : colliderProjectIter,
        tetGuard,
        sw === 0 ? surfaceColliderProjectPredict : surfaceColliderProjectIter,
        rigidDatTruncate,
        { enable: hasSurface, clampPinBudget: sw < predictSweeps - 1, kinDriven: predictKinDriven },
      );
      if (hasSurface && exactRefresh && needsRef) {
        refreshSnapshot(candidate);
      } else {
        break;
      }
    }
    if (hasSurface && !exactRefresh) {
      refreshSnapshot(candidate);
    }
  }

  // 2. Iterative NeDO optimization loop
  const grad = new Float32Array(N * 3);
  let lastGradRms: Float32Array = new Float32Array(state.numGroups);
  const rigidIters = hasRig ? rigid!.iterations : 0;
  const totalIters = Math.max(cfg.iterations, rigidIters);

  for (let iter = 0; iter < totalIters; iter++) {
    const runDef = iter < cfg.iterations;
    const runRig = hasRig && iter < rigidIters;
    if (runDef) {
      grad.fill(0);

    // Vertex terms: inertia + gravity + external forces + analytic colliders
    for (let i = 0; i < N; i++) {
      if (inactive && inactive[i] !== 0) continue;
      const o = i * 3;
      const m = state.masses[i];
      const mInvDt2 = m * invDt2;
      let totalX = mInvDt2 * (candidate[o] - inertial[o]) - m * gx - state.externalForces[o];
      let totalY = mInvDt2 * (candidate[o + 1] - inertial[o + 1]) - m * gy - state.externalForces[o + 1];
      let totalZ = mInvDt2 * (candidate[o + 2] - inertial[o + 2]) - m * gz - state.externalForces[o + 2];

      if (cfg.bodyContactStiffness > 0) {
        const contactR = state.contactRadii[i] > 0 ? state.contactRadii[i] : cfg.bodyContactRadius;
        for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
          const col = state.colliders[cIdx];
          if (!col.enabled) continue;
          if (!colliderFilterMatches(i, col)) continue;
          const sdf = evalAnalyticColliderSDF(col, candidate[o], candidate[o + 1], candidate[o + 2]);
          const { load } = evalContactPotential(sdf.gap, contactR, cfg.bodyContactStiffness);
          if (load > 0) {
            totalX -= load * sdf.nx;
            totalY -= load * sdf.ny;
            totalZ -= load * sdf.nz;
            const muF = Math.min(state.frictionCoefs[i], col.friction);
            if (muF > 0) {
              const relX = candidate[o] - state.positions[o] - sdf.dispX;
              const relY = candidate[o + 1] - state.positions[o + 1] - sdf.dispY;
              const relZ = candidate[o + 2] - state.positions[o + 2] - sdf.dispZ;
              const fr = evalFrictionWork(relX, relY, relZ, sdf.nx, sdf.ny, sdf.nz, muF * load, frictionSmooth);
              totalX += fr.gx;
              totalY += fr.gy;
              totalZ += fr.gz;
            }
          }
        }
      }

      grad[o] = totalX;
      grad[o + 1] = totalY;
      grad[o + 2] = totalZ;
    }

    // Optional surface-triangle analytic SDF contact for non-plane colliders (mirrors energyAnalyticSurface.wgsl)
    if (doAnalyticSurface && cfg.bodyContactStiffness > 0) {
      const sf: Uint32Array = state.surfFaces!;
      const numSurfFaces = sf.length / 4;
      const k = cfg.bodyContactStiffness;
      for (let f = 0; f < numSurfFaces; f++) {
        const t0 = sf[f * 4], t1 = sf[f * 4 + 1], t2 = sf[f * 4 + 2];
        if ((inactive && inactive[t0] !== 0) || (disabled && disabled[t0] !== 0)) continue;
        const p0x = candidate[t0 * 3], p0y = candidate[t0 * 3 + 1], p0z = candidate[t0 * 3 + 2];
        const p1x = candidate[t1 * 3], p1y = candidate[t1 * 3 + 1], p1z = candidate[t1 * 3 + 2];
        const p2x = candidate[t2 * 3], p2y = candidate[t2 * 3 + 1], p2z = candidate[t2 * 3 + 2];
        const prev0x = state.positions[t0 * 3], prev0y = state.positions[t0 * 3 + 1], prev0z = state.positions[t0 * 3 + 2];
        const prev1x = state.positions[t1 * 3], prev1y = state.positions[t1 * 3 + 1], prev1z = state.positions[t1 * 3 + 2];
        const prev2x = state.positions[t2 * 3], prev2y = state.positions[t2 * 3 + 1], prev2z = state.positions[t2 * 3 + 2];

        const r = state.contactRadii[t0] > 0 ? state.contactRadii[t0] : cfg.bodyContactRadius;
        const vFric = state.frictionCoefs[t0];

        const e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
        const e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
        const rfnx = e1y * e2z - e1z * e2y;
        const rfny = e1z * e2x - e1x * e2z;
        const rfnz = e1x * e2y - e1y * e2x;
        const fnLen = Math.hypot(rfnx, rfny, rfnz);
        const invFnx = fnLen > 1e-8 ? -rfnx / fnLen : 0;
        const invFny = fnLen > 1e-8 ? -rfny / fnLen : 1;
        const invFnz = fnLen > 1e-8 ? -rfnz / fnLen : 0;

        for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
          const col = state.colliders[cIdx];
          if (!col.enabled || col.type === 'plane' || !colliderFilterMatches(t0, col)) continue;
          let hit = false;
          let weight = 1.0;
          let bu = 1 / 3, bv = 1 / 3, bw = 1 / 3;
          let gap = 1e9;
          let nx = 0, ny = 1, nz = 0;
          let dispX = 0, dispY = 0, dispZ = 0;

          if (col.type === 'capsule') {
            const res = closestTriSegmentCpu(
              p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
              col.p0[0], col.p0[1], col.p0[2], col.p1[0], col.p1[1], col.p1[2],
            );
            const d = Math.sqrt(Math.max(res.distSq, 0));
            gap = d - col.radius;
            const maxBary = Math.max(res.bu, res.bv, res.bw);
            if (gap < r && maxBary < 0.99) {
              const u = Math.max(0, Math.min(1, (0.99 - maxBary) / 0.09));
              weight = u * u * (3 - 2 * u);
              hit = weight > 0;
              bu = res.bu; bv = res.bv; bw = res.bw;
              if (d > 1e-6) {
                nx = (res.tpx - res.spx) / d;
                ny = (res.tpy - res.spy) / d;
                nz = (res.tpz - res.spz) / d;
              } else if (colliderMovedCpu(col)) {
                const mvx = 0.5 * ((col.p0[0] + col.p1[0]) - (col.prevP0[0] + col.prevP1[0]));
                const mvy = 0.5 * ((col.p0[1] + col.p1[1]) - (col.prevP0[1] + col.prevP1[1]));
                const mvz = 0.5 * ((col.p0[2] + col.p1[2]) - (col.prevP0[2] + col.prevP1[2]));
                const mLen = Math.hypot(mvx, mvy, mvz);
                if (mLen > 1e-7) { nx = mvx / mLen; ny = mvy / mLen; nz = mvz / mLen; }
                else { nx = invFnx; ny = invFny; nz = invFnz; }
              } else {
                nx = invFnx; ny = invFny; nz = invFnz;
              }
              const rad = col.radius;
              const radLocal = quatRotate(quatConj(col.quat), nx * rad, ny * rad, nz * rad);
              const prevCx = col.prevP0[0] + res.segT * (col.prevP1[0] - col.prevP0[0]);
              const prevCy = col.prevP0[1] + res.segT * (col.prevP1[1] - col.prevP0[1]);
              const prevCz = col.prevP0[2] + res.segT * (col.prevP1[2] - col.prevP0[2]);
              const prevRad = quatRotate(col.prevQuat, radLocal[0], radLocal[1], radLocal[2]);
              dispX = (res.spx + nx * rad) - (prevCx + prevRad[0]);
              dispY = (res.spy + ny * rad) - (prevCy + prevRad[1]);
              dispZ = (res.spz + nz * rad) - (prevCz + prevRad[2]);
            }
          } else if (col.type === 'sphere') {
            const cl = triangleClosestPointCpu(
              p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z,
              col.p0[0], col.p0[1], col.p0[2],
            );
            const sx = cl.px - col.p0[0], sy = cl.py - col.p0[1], sz = cl.pz - col.p0[2];
            const d = Math.hypot(sx, sy, sz);
            gap = d - col.radius;
            const maxBary = Math.max(cl.bu, cl.bv, cl.bw);
            if (gap < r && maxBary < 0.99) {
              const u = Math.max(0, Math.min(1, (0.99 - maxBary) / 0.09));
              weight = u * u * (3 - 2 * u);
              hit = weight > 0;
              bu = cl.bu; bv = cl.bv; bw = cl.bw;
              if (d > 1e-6) { nx = sx / d; ny = sy / d; nz = sz / d; }
              else { nx = invFnx; ny = invFny; nz = invFnz; }
              const rad = col.radius;
              const surfLocal = quatRotate(quatConj(col.quat), nx * rad, ny * rad, nz * rad);
              const prevRad = quatRotate(col.prevQuat, surfLocal[0], surfLocal[1], surfLocal[2]);
              dispX = (col.p0[0] + nx * rad) - (col.prevP0[0] + prevRad[0]);
              dispY = (col.p0[1] + ny * rad) - (col.prevP0[1] + prevRad[1]);
              dispZ = (col.p0[2] + nz * rad) - (col.prevP0[2] + prevRad[2]);
            }
          } else {
            const gV0 = evalAnalyticColliderSDF(col, p0x, p0y, p0z).gap;
            const gV1 = evalAnalyticColliderSDF(col, p1x, p1y, p1z).gap;
            const gV2 = evalAnalyticColliderSDF(col, p2x, p2y, p2z).gap;
            const minVertGap = Math.min(gV0, gV1, gV2);
            const pts: Array<[number, number, number, number, number, number]> = [
              [0.5 * (p0x + p1x), 0.5 * (p0y + p1y), 0.5 * (p0z + p1z), 0.5, 0.5, 0],
              [0.5 * (p1x + p2x), 0.5 * (p1y + p2y), 0.5 * (p1z + p2z), 0, 0.5, 0.5],
              [0.5 * (p2x + p0x), 0.5 * (p2y + p0y), 0.5 * (p2z + p0z), 0.5, 0, 0.5],
              [(p0x + p1x + p2x) / 3, (p0y + p1y + p2y) / 3, (p0z + p1z + p2z) / 3, 1 / 3, 1 / 3, 1 / 3],
            ];
            for (let s = 0; s < 4; s++) {
              const pt = pts[s];
              const smp = evalAnalyticColliderSDF(col, pt[0], pt[1], pt[2]);
              if (smp.gap < gap) {
                gap = smp.gap;
                nx = smp.nx; ny = smp.ny; nz = smp.nz;
                dispX = smp.dispX; dispY = smp.dispY; dispZ = smp.dispZ;
                bu = pt[3]; bv = pt[4]; bw = pt[5];
              }
            }
            if (gap < r && gap < minVertGap - 5e-5) {
              const u = Math.max(0, Math.min(1, ((minVertGap - gap) - 5e-5) / 2e-4));
              weight = u * u * (3 - 2 * u);
              hit = weight > 0;
            }
          }

          if (hit) {
            const { load } = evalContactPotential(gap, r, 0.5 * k * weight);
            let fx = -load * nx;
            let fy = -load * ny;
            let fz = -load * nz;
            const muF = Math.min(vFric, col.friction);
            if (muF > 0) {
              const curX = bu * p0x + bv * p1x + bw * p2x;
              const curY = bu * p0y + bv * p1y + bw * p2y;
              const curZ = bu * p0z + bv * p1z + bw * p2z;
              const prevX = bu * prev0x + bv * prev1x + bw * prev2x;
              const prevY = bu * prev0y + bv * prev1y + bw * prev2y;
              const prevZ = bu * prev0z + bv * prev1z + bw * prev2z;
              const fr = evalFrictionWork(
                (curX - prevX) - dispX,
                (curY - prevY) - dispY,
                (curZ - prevZ) - dispZ,
                nx, ny, nz,
                muF * load,
                frictionSmooth,
              );
              fx += fr.gx; fy += fr.gy; fz += fr.gz;
            }
            grad[t0 * 3] += bu * fx; grad[t0 * 3 + 1] += bu * fy; grad[t0 * 3 + 2] += bu * fz;
            grad[t1 * 3] += bv * fx; grad[t1 * 3 + 1] += bv * fy; grad[t1 * 3 + 2] += bv * fz;
            grad[t2 * 3] += bw * fx; grad[t2 * 3 + 1] += bw * fy; grad[t2 * 3 + 2] += bw * fz;
          }
        }
      }
    }

    // Cloth stretching
    const invDtIter = 1.0 / dt;
    const numFaces = state.faces.length / 3;
    for (let f = 0; f < numFaces; f++) {
      const f0 = state.faces[f * 3];
      if (inactive && inactive[f0] !== 0) continue;
      evalTriangleStretching(
        candidate,
        f0,
        state.faces[f * 3 + 1],
        state.faces[f * 3 + 2],
        state.dmInv[f * 4],
        state.dmInv[f * 4 + 1],
        state.dmInv[f * 4 + 2],
        state.dmInv[f * 4 + 3],
        state.faceArea[f],
        state.faceMu[f],
        state.faceBulk[f],
        state.faceSlope[f],
        grad,
        state.positions,
        state.faceStrainDamping[f],
        invDtIter,
      );
    }

    // Cloth bending
    const numHinges = state.hinges.length / 4;
    for (let h = 0; h < numHinges; h++) {
      const h0 = state.hinges[h * 4];
      if (inactive && inactive[h0] !== 0) continue;
      evalHingeBending(
        candidate,
        h0,
        state.hinges[h * 4 + 1],
        state.hinges[h * 4 + 2],
        state.hinges[h * 4 + 3],
        state.hingeWeight[h],
        state.hingeRestAngle[h],
        grad,
      );
    }

    // Tetrahedral Stable Neo-Hookean
    const barrierJ = cfg.tetInversionGuard ? Math.max((cfg.tetMinJacobian ?? 0.05) * 2.5, 0.15) : 0;
    const numTets = state.tets.length / 4;
    for (let t = 0; t < numTets; t++) {
      const t0 = state.tets[t * 4];
      if (inactive && inactive[t0] !== 0) continue;
      evalTetStableNeoHookean(
        candidate,
        t0,
        state.tets[t * 4 + 1],
        state.tets[t * 4 + 2],
        state.tets[t * 4 + 3],
        state.tetDmInv,
        t * 9,
        state.tetEffVolume[t],
        state.tetMu[t],
        state.tetLam[t],
        grad,
        state.positions,
        state.tetStrainDamping[t],
        invDtIter,
        barrierJ,
      );
    }

    // Springs & stitches
    const invDtSpring = 1.0 / dt;
    for (let s = 0; s < state.springs.length; s++) {
      const sp = state.springs[s];
      if (inactive && inactive[sp.verts[0]] !== 0) continue;
      evalWeightedSpring(
        candidate,
        state.positions,
        sp.verts,
        sp.weights,
        sp.tx,
        sp.ty,
        sp.tz,
        sp.k,
        sp.maxForce,
        sp.damping,
        invDtSpring,
        grad,
      );
    }
    for (let s = 0; s < state.stitches.length; s++) {
      const st = state.stitches[s];
      if (disabled && (disabled[st.i] !== 0 || disabled[st.j] !== 0)) continue;
      if (inactive && inactive[st.i] !== 0 && inactive[st.j] !== 0) continue;
      evalStitchConstraint(candidate, st.i, st.j, st.k, st.r, st.stiffness, grad);
    }

    // Dynamic VT & EE self/inter-body contact & friction
    if (hasSurface && state.contactSnapshot && clothContactStiffness > 0) {
      evalSelfContactGradientsCpu(
        candidate,
        state.positions,
        state.clothFrictionCoefs ?? state.frictionCoefs,
        state.surfFaces!,
        state.surfEdges!,
        state.contactSnapshot,
        clothContactRadius,
        clothContactStiffness,
        frictionSmooth,
        edgeEps,
        grad,
      );
    }
    } // end if (runDef) base forces

    if (runRig) {
      evalRigidBaseForcesCpu(rigid!.scene, state.colliders, dt, cfg.frictionEps);
    }

    if (hasRig) {
      accumulateRigidDeformableContactCpu(
        rigid!.scene,
        N,
        candidate,
        state.positions,
        state.frictionCoefs,
        state.contactRadii,
        cfg.bodyContactRadius,
        cfg.bodyContactStiffness,
        cfg.frictionEps,
        dt,
        grad,
        state.disabled,
        state.vertCollisionFilter,
      );
      accumulateAttachmentsCpu(rigid!.scene, candidate, state.positions, dt, grad, state.disabled);
    }

    if (runDef) {
    // When dat-exact snapshot budget is active (budgetR > 0), datProjectCpu caps every vertex's
    // per-iteration step to budgetR. Bounding logScale <= ln(budgetR) keeps exp(logScale)
    // realizable so histUpd / exp(logScale) never collapses toward 0 under local pinches.
    const maxLogScale = budgetR > 0
      ? Math.max(NEDO_MIN_LOG_SCALE, Math.min(NEDO_MAX_LOG_SCALE, Math.log(2.5 * budgetR)))
      : NEDO_MAX_LOG_SCALE;
    // NeDO neural optimizer forward
    const nnOut = nedoForwardRef(
      weights.fp32,
      grad,
      state.history,
      state.pinned,
      state.graph,
      state.groupIds,
      state.numGroups,
      inactive,
      maxLogScale,
    );
    lastGradRms = nnOut.groupGradRms;

    // Apply proposed update + enforce pins + DAT projection + record accepted displacement in history
    const proposed = new Float32Array(N * 3);
    const prevCand = new Float32Array(candidate);
    for (let i = 0; i < N; i++) {
      const o = i * 3;
      if (inactive && inactive[i] !== 0) {
        proposed[o] = candidate[o];
        proposed[o + 1] = candidate[o + 1];
        proposed[o + 2] = candidate[o + 2];
      } else if (state.pinned[i]) {
        proposed[o] = state.pinTargets[o];
        proposed[o + 1] = state.pinTargets[o + 1];
        proposed[o + 2] = state.pinTargets[o + 2];
      } else {
        proposed[o] = candidate[o] + nnOut.update[o];
        proposed[o + 1] = candidate[o + 1] + nnOut.update[o + 1];
        proposed[o + 2] = candidate[o + 2] + nnOut.update[o + 2];
      }
    }
    if (datEnabled) {
      const needsRef = datProjectCpu(
        candidate,
        proposed,
        state.pinned,
        state.surfFaces ?? new Uint32Array(0),
        state.surfEdges ?? new Uint32Array(0),
        hasSurface ? (state.contactSnapshot ?? null) : null,
        datGamma,
        budgetR,
        colliderProjectIter,
        tetGuard,
        surfaceColliderProjectIter,
        rigidDatTruncate,
      );
      if (hasSurface && exactRefresh && needsRef) {
        refreshSnapshot(candidate);
      }
    } else {
      candidate.set(proposed);
    }
    for (let i = 0; i < N; i++) {
      if (inactive && inactive[i] !== 0) continue;
      const o = i * 3;
      state.history.lastGradient[o] = nnOut.rawGradient[o];
      state.history.lastGradient[o + 1] = nnOut.rawGradient[o + 1];
      state.history.lastGradient[o + 2] = nnOut.rawGradient[o + 2];
      state.history.lastUpdate[o] = candidate[o] - prevCand[o];
      state.history.lastUpdate[o + 1] = candidate[o + 1] - prevCand[o + 1];
      state.history.lastUpdate[o + 2] = candidate[o + 2] - prevCand[o + 2];
    }
    state.history.logScale.set(nnOut.nextLogScale);
    } // end if (runDef) optimizer

    if (runRig) {
      iterateRigidOptimizerCpu(rigid!.scene, rigid!.weights, iter === 0);
    }
  }

  // 3. Finalize step
  const invDt = 1.0 / dt;
  for (let i = 0; i < N; i++) {
    if (inactive && inactive[i] !== 0) continue;
    const o = i * 3;
    state.prevVelocities[o] = state.velocities[o];
    state.prevVelocities[o + 1] = state.velocities[o + 1];
    state.prevVelocities[o + 2] = state.velocities[o + 2];
    state.velocities[o] = (candidate[o] - state.positions[o]) * invDt;
    state.velocities[o + 1] = (candidate[o + 1] - state.positions[o + 1]) * invDt;
    state.velocities[o + 2] = (candidate[o + 2] - state.positions[o + 2]) * invDt;
    state.positions[o] = candidate[o];
    state.positions[o + 1] = candidate[o + 1];
    state.positions[o + 2] = candidate[o + 2];
  }
  if (hasRig) {
    finalizeRigidSubstepCpu(rigid!.scene, [gx, gy, gz], dt);
  }

  return { gradRms: lastGradRms, logScale: state.history.logScale.slice() };
}

export { computeLameParameters, computeStretchingCoefficients, createInitialHistory };

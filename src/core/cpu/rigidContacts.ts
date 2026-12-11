/**
 * CPU reference broadphase, narrowphase contact manifold generation, and Newton
 * `body_body_contact` quadratic-penalty + Coulomb-friction force evaluation for
 * rigid–rigid primitive pairs ({sphere, box, capsule}) and rigid–analytic colliders
 * ({sphere, capsule, box, cylinder}).
 *
 * Designed for 1:1 algorithmic and numerical parity with the WebGPU WGSL shaders
 * (`rigidBroadphase.wgsl`, `rigidNarrowphase.wgsl`, `rigidContactsEval.wgsl`).
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream contact math)
 * SPDX-License-Identifier: Apache-2.0
 */

import type { CpuAnalyticCollider } from './CpuReferenceBackend.ts';
import {
  computeProjectedIsotropicFriction,
  quatMul,
  quatRotate,
  quatRotateInv,
  SHAPE_TYPE_BOX,
  SHAPE_TYPE_CAPSULE,
  SHAPE_TYPE_SPHERE,
  type CpuRigidScene,
  type Quat,
  type Vec3,
} from './rigidRef.ts';

/**
 * Contact record mirroring the 96-byte (6 x vec4<f32>) GPU `RigidContact` layout.
 * Normal `n` is a unit vector in world space pointing from entity 0 -> body 1.
 */
export interface CpuRigidContact {
  /** >= 0: rigid body 0 index; -1: analytic sphere/box/cylinder collider; -2: analytic capsule collider. */
  body0: number;
  /** Rigid body 1 index (always >= 0). */
  body1: number;
  /** Analytic collider index when `body0 < 0`, else 0. */
  colliderIndex: number;
  /** Body0-local (or collider-local, or `[t, 0, 0]` for capsule collider) skeleton point. */
  point0: Vec3;
  /** Body1-local skeleton point. */
  point1: Vec3;
  /** Body0-local (or collider-local) offset from skeleton point to contact surface. */
  offset0: Vec3;
  /** Body1-local offset from skeleton point to contact surface. */
  offset1: Vec3;
  /** Effective margin of entity 0 (`radius0 + shapeMargin0`). */
  margin0: number;
  /** Effective margin of body 1 (`radius1 + shapeMargin1`). */
  margin1: number;
  /** World-space unit contact normal pointing from 0 -> 1. */
  normal: Vec3;
  /** Combined Coulomb friction coefficient `sqrt(mu0 * mu1)`. */
  friction: number;
  /** Combined normal penalty stiffness `0.5 * (ke0 + ke1)` (or `ke1` vs analytic collider). */
  ke: number;
  /** Combined approach damping `0.5 * (kd0 + kd1)` (or `kd1` vs analytic collider). */
  kd: number;
}

export interface WorldShapeSnap {
  bodyIdx: number;
  type: number;
  kinematic: boolean;
  pos: Vec3;
  rot: Quat;
  extents: Vec3;
  friction: number;
  margin: number;
  ke: number;
  kd: number;
  collisionGroup: number;
  collisionMask: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
}

// ── Small Vector Helpers ────────────────────────────────────────────────────

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function len3(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalizeOr(v: Vec3, fallback: Vec3): Vec3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  if (l > 1e-7) {
    const inv = 1.0 / l;
    return [v[0] * inv, v[1] * inv, v[2] * inv];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

function anyPerp(u: Vec3): Vec3 {
  const ref: Vec3 = Math.abs(u[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
  return normalizeOr(cross3(u, ref), [0, 1, 0]);
}

function transformPoint(pos: Vec3, rot: Quat, p: Vec3): Vec3 {
  const r = quatRotate(rot, p);
  return [pos[0] + r[0], pos[1] + r[1], pos[2] + r[2]];
}

function invTransformPoint(pos: Vec3, rot: Quat, pW: Vec3): Vec3 {
  return quatRotateInv(rot, [pW[0] - pos[0], pW[1] - pos[1], pW[2] - pos[2]]);
}

function quatFromToUnitY(dir: Vec3): Quat {
  // Unit quaternion rotating local +Y (0, 1, 0) to unit vector `dir`.
  const d = dir[1];
  if (d > 1.0 - 1e-6) return [0, 0, 0, 1];
  if (d < -1.0 + 1e-6) return [1, 0, 0, 0];
  // cross((0,1,0), dir) = (dir.z, 0, -dir.x)
  const cx = dir[2];
  const cy = 0.0;
  const cz = -dir[0];
  const w = 1.0 + d;
  const inv = 1.0 / Math.hypot(cx, cy, cz, w);
  return [cx * inv, cy * inv, cz * inv, w * inv];
}

// ── World Shape Snapshot & AABB ─────────────────────────────────────────────

function computePrimitiveAabb(
  type: number,
  pos: Vec3,
  rot: Quat,
  extents: Vec3,
  pad: number,
): { min: Vec3; max: Vec3 } {
  if (type === SHAPE_TYPE_SPHERE) {
    const r = extents[0] + pad;
    return {
      min: [pos[0] - r, pos[1] - r, pos[2] - r],
      max: [pos[0] + r, pos[1] + r, pos[2] + r],
    };
  }
  if (type === SHAPE_TYPE_CAPSULE) {
    const r = extents[0] + pad;
    const hh = extents[1];
    const axis = quatRotate(rot, [0, 1, 0]);
    const ex = Math.abs(axis[0]) * hh + r;
    const ey = Math.abs(axis[1]) * hh + r;
    const ez = Math.abs(axis[2]) * hh + r;
    return {
      min: [pos[0] - ex, pos[1] - ey, pos[2] - ez],
      max: [pos[0] + ex, pos[1] + ey, pos[2] + ez],
    };
  }
  // Box
  const ax = quatRotate(rot, [1, 0, 0]);
  const ay = quatRotate(rot, [0, 1, 0]);
  const az = quatRotate(rot, [0, 0, 1]);
  const hx = extents[0], hy = extents[1], hz = extents[2];
  const ex = Math.abs(ax[0]) * hx + Math.abs(ay[0]) * hy + Math.abs(az[0]) * hz + pad;
  const ey = Math.abs(ax[1]) * hx + Math.abs(ay[1]) * hy + Math.abs(az[1]) * hz + pad;
  const ez = Math.abs(ax[2]) * hx + Math.abs(ay[2]) * hy + Math.abs(az[2]) * hz + pad;
  return {
    min: [pos[0] - ex, pos[1] - ey, pos[2] - ez],
    max: [pos[0] + ex, pos[1] + ey, pos[2] + ez],
  };
}

function aabbOverlap(aMin: Vec3, aMax: Vec3, bMin: Vec3, bMax: Vec3): boolean {
  return (
    aMin[0] <= bMax[0] && aMax[0] >= bMin[0] &&
    aMin[1] <= bMax[1] && aMax[1] >= bMin[1] &&
    aMin[2] <= bMax[2] && aMax[2] >= bMin[2]
  );
}

// ── Closest-Point Primitives ────────────────────────────────────────────────

/** Ericson §5.1.9 exact closest points between segments [p1,q1] and [p2,q2]. */
function closestPointsSegments(
  p1: Vec3,
  q1: Vec3,
  p2: Vec3,
  q2: Vec3,
): { s: number; t: number; c1: Vec3; c2: Vec3 } {
  const d1 = sub3(q1, p1);
  const d2 = sub3(q2, p2);
  const r = sub3(p1, p2);
  const a = dot3(d1, d1);
  const e = dot3(d2, d2);
  const f = dot3(d2, r);
  const EPS = 1e-12;

  let s = 0.0;
  let t = 0.0;
  if (a <= EPS && e <= EPS) {
    return { s: 0, t: 0, c1: p1, c2: p2 };
  }
  if (a <= EPS) {
    s = 0.0;
    t = clamp(f / e, 0.0, 1.0);
  } else {
    const c = dot3(d1, r);
    if (e <= EPS) {
      t = 0.0;
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      const b = dot3(d1, d2);
      const denom = a * e - b * b;
      if (denom > 1e-12) {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
      } else {
        s = 0.0;
      }
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  const c1: Vec3 = [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s];
  const c2: Vec3 = [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t];
  return { s, t, c1, c2 };
}

/**
 * Exact piecewise-quadratic closest point between segment L(t) = A + t*(B - A), t in [0,1],
 * and axis-aligned box [-h, +h].
 */
function closestPointSegmentAabb(
  a: Vec3,
  b: Vec3,
  h: Vec3,
): { t: number; segPt: Vec3; boxPt: Vec3; distSq: number } {
  const d = sub3(b, a);
  const breaks: number[] = [0.0, 1.0];
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) > 1e-12) {
      const tLo = (-h[k] - a[k]) / d[k];
      if (tLo > 0.0 && tLo < 1.0) breaks.push(tLo);
      const tHi = (h[k] - a[k]) / d[k];
      if (tHi > 0.0 && tHi < 1.0) breaks.push(tHi);
    }
  }
  // Small insertion sort (n <= 8)
  for (let i = 1; i < breaks.length; i++) {
    const key = breaks[i];
    let j = i - 1;
    while (j >= 0 && breaks[j] > key) {
      breaks[j + 1] = breaks[j];
      j--;
    }
    breaks[j + 1] = key;
  }

  let bestT = 0.0;
  let bestDistSq = Infinity;

  const evalCandidate = (tCand: number) => {
    const px = a[0] + d[0] * tCand;
    const py = a[1] + d[1] * tCand;
    const pz = a[2] + d[2] * tCand;
    const cx = clamp(px, -h[0], h[0]);
    const cy = clamp(py, -h[1], h[1]);
    const cz = clamp(pz, -h[2], h[2]);
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestT = tCand;
    }
  };

  evalCandidate(0.0);
  evalCandidate(1.0);

  for (let i = 0; i < breaks.length - 1; i++) {
    const t0 = breaks[i];
    const t1 = breaks[i + 1];
    if (t1 - t0 <= 1e-12) continue;
    const tMid = 0.5 * (t0 + t1);
    let alpha = 0.0;
    let beta = 0.0;
    for (let k = 0; k < 3; k++) {
      const pm = a[k] + d[k] * tMid;
      if (pm < -h[k]) {
        alpha += d[k] * d[k];
        beta += d[k] * (a[k] + h[k]);
      } else if (pm > h[k]) {
        alpha += d[k] * d[k];
        beta += d[k] * (a[k] - h[k]);
      }
    }
    if (alpha > 1e-14) {
      const tStar = clamp(-beta / alpha, t0, t1);
      evalCandidate(tStar);
    } else {
      // Segment interior to box on this interval
      evalCandidate(tMid);
    }
  }

  const segPt: Vec3 = [a[0] + d[0] * bestT, a[1] + d[1] * bestT, a[2] + d[2] * bestT];
  const boxPt: Vec3 = [
    clamp(segPt[0], -h[0], h[0]),
    clamp(segPt[1], -h[1], h[1]),
    clamp(segPt[2], -h[2], h[2]),
  ];
  return { t: bestT, segPt, boxPt, distSq: bestDistSq };
}

/** Liang–Barsky 2D segment clip against [-hu, +hu] x [-hv, +hv]. */
function clipSegment2D(
  u0: number,
  v0: number,
  du: number,
  dv: number,
  hu: number,
  hv: number,
): { ok: boolean; t0: number; t1: number } {
  let t0 = 0.0;
  let t1 = 1.0;
  const clipEdge = (p: number, q: number): boolean => {
    if (Math.abs(p) < 1e-12) return q >= 0.0;
    const r = q / p;
    if (p < 0.0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (!clipEdge(-du, u0 + hu)) return { ok: false, t0: 0, t1: 0 };
  if (!clipEdge(du, hu - u0)) return { ok: false, t0: 0, t1: 0 };
  if (!clipEdge(-dv, v0 + hv)) return { ok: false, t0: 0, t1: 0 };
  if (!clipEdge(dv, hv - v0)) return { ok: false, t0: 0, t1: 0 };
  return { ok: t0 <= t1, t0, t1 };
}

// ── Raw Contact Point (World Space Skeleton Points + Normal 0 -> 1) ─────────

interface RawContact {
  p0W: Vec3;
  p1W: Vec3;
  normal: Vec3; // unit, pointing 0 -> 1
}

// ── Narrowphase: All 6 Primitive Pairs ──────────────────────────────────────

function narrowSphereSphere(
  pos0: Vec3, r0: number,
  pos1: Vec3, r1: number,
  pad: number,
  out: RawContact[],
): void {
  const diff = sub3(pos1, pos0);
  const dist = len3(diff);
  if (dist > r0 + r1 + pad) return;
  const n = normalizeOr(diff, [0, 1, 0]);
  out.push({ p0W: pos0, p1W: pos1, normal: n });
}

function narrowSphereCapsule(
  posSph: Vec3, rSph: number,
  posCap: Vec3, rotCap: Quat, rCap: number, hhCap: number,
  pad: number,
  flip: boolean,
  out: RawContact[],
): void {
  const axis = quatRotate(rotCap, [0, 1, 0]);
  const proj = clamp(dot3(sub3(posSph, posCap), axis), -hhCap, hhCap);
  const pCap = add3(posCap, scale3(axis, proj));
  const diff = sub3(pCap, posSph);
  const dist = len3(diff);
  if (dist > rSph + rCap + pad) return;
  const nSphToCap = normalizeOr(diff, anyPerp(axis));
  if (flip) {
    out.push({ p0W: pCap, p1W: posSph, normal: scale3(nSphToCap, -1) });
  } else {
    out.push({ p0W: posSph, p1W: pCap, normal: nSphToCap });
  }
}

function narrowSphereBox(
  posSph: Vec3, rSph: number,
  posBox: Vec3, rotBox: Quat, hBox: Vec3,
  pad: number,
  flip: boolean,
  out: RawContact[],
): void {
  const local = invTransformPoint(posBox, rotBox, posSph);
  const clamped: Vec3 = [
    clamp(local[0], -hBox[0], hBox[0]),
    clamp(local[1], -hBox[1], hBox[1]),
    clamp(local[2], -hBox[2], hBox[2]),
  ];
  const diff = sub3(local, clamped);
  const distSq = dot3(diff, diff);
  let pBoxLocal: Vec3;
  let nBoxToSphLocal: Vec3;

  if (distSq > 1e-14) {
    const dist = Math.sqrt(distSq);
    if (dist > rSph + pad) return;
    pBoxLocal = clamped;
    nBoxToSphLocal = scale3(diff, 1.0 / dist);
  } else {
    // Sphere center inside box: project to nearest face
    let bestAxis = 0;
    let bestPen = hBox[0] - Math.abs(local[0]);
    for (let k = 1; k < 3; k++) {
      const pen = hBox[k] - Math.abs(local[k]);
      if (pen < bestPen) {
        bestPen = pen;
        bestAxis = k;
      }
    }
    const sign = local[bestAxis] >= 0.0 ? 1.0 : -1.0;
    pBoxLocal = [local[0], local[1], local[2]];
    pBoxLocal[bestAxis] = sign * hBox[bestAxis];
    nBoxToSphLocal = [0, 0, 0];
    nBoxToSphLocal[bestAxis] = sign;
  }

  const pBoxW = transformPoint(posBox, rotBox, pBoxLocal);
  const nBoxToSph = quatRotate(rotBox, nBoxToSphLocal);
  if (flip) {
    // Box is 0, Sphere is 1 -> normal points Box -> Sphere
    out.push({ p0W: pBoxW, p1W: posSph, normal: nBoxToSph });
  } else {
    // Sphere is 0, Box is 1 -> normal points Sphere -> Box
    out.push({ p0W: posSph, p1W: pBoxW, normal: scale3(nBoxToSph, -1) });
  }
}

function narrowCapsuleCapsule(
  pos0: Vec3, rot0: Quat, r0: number, hh0: number,
  pos1: Vec3, rot1: Quat, r1: number, hh1: number,
  pad: number,
  out: RawContact[],
): void {
  const ax0 = quatRotate(rot0, [0, 1, 0]);
  const ax1 = quatRotate(rot1, [0, 1, 0]);
  const a0 = sub3(pos0, scale3(ax0, hh0));
  const b0 = add3(pos0, scale3(ax0, hh0));
  const a1 = sub3(pos1, scale3(ax1, hh1));
  const b1 = add3(pos1, scale3(ax1, hh1));

  const cp = closestPointsSegments(a0, b0, a1, b1);
  const diff = sub3(cp.c2, cp.c1);
  const dist = len3(diff);
  const maxDist = r0 + r1 + pad;
  if (dist > maxDist) return;

  let n: Vec3;
  if (dist > 1e-7) {
    n = scale3(diff, 1.0 / dist);
  } else {
    const cr = cross3(ax0, ax1);
    n = len3(cr) > 1e-6 ? normalizeOr(cr, [0, 1, 0]) : anyPerp(ax0);
  }

  // Parallel capsules: emit 2 contacts at overlap interval endpoints so capsules don't rock
  const d0Len = 2.0 * hh0;
  const d1Len = 2.0 * hh1;
  if (d0Len > 1e-5 && d1Len > 1e-5 && Math.abs(dot3(ax0, ax1)) > 0.995) {
    const sA1 = dot3(sub3(a1, a0), ax0);
    const sB1 = dot3(sub3(b1, a0), ax0);
    const lo = Math.max(0.0, Math.min(sA1, sB1));
    const hi = Math.min(d0Len, Math.max(sA1, sB1));
    if (hi - lo > 1e-4 * (r0 + r1)) {
      let emitted = 0;
      const samples = [lo, hi];
      for (let i = 0; i < 2; i++) {
        const q0 = add3(a0, scale3(ax0, samples[i]));
        const t1 = clamp(dot3(sub3(q0, a1), ax1), 0.0, d1Len);
        const q1 = add3(a1, scale3(ax1, t1));
        if (dot3(n, sub3(q1, q0)) <= maxDist) {
          out.push({ p0W: q0, p1W: q1, normal: n });
          emitted++;
        }
      }
      if (emitted > 0) return;
    }
  }

  out.push({ p0W: cp.c1, p1W: cp.c2, normal: n });
}

function narrowCapsuleBox(
  posCap: Vec3, rotCap: Quat, rCap: number, hhCap: number,
  posBox: Vec3, rotBox: Quat, hBox: Vec3,
  pad: number,
  flip: boolean,
  out: RawContact[],
): void {
  const axW = quatRotate(rotCap, [0, 1, 0]);
  const aW = sub3(posCap, scale3(axW, hhCap));
  const bW = add3(posCap, scale3(axW, hhCap));
  const aL = invTransformPoint(posBox, rotBox, aW);
  const bL = invTransformPoint(posBox, rotBox, bW);
  const dL = sub3(bL, aL);
  const maxDist = rCap + pad;

  const cp = closestPointSegmentAabb(aL, bL, hBox);
  let pCapL = cp.segPt;
  let pBoxL = cp.boxPt;
  let nBoxToCapL: Vec3;

  if (cp.distSq > 1e-14) {
    const dist = Math.sqrt(cp.distSq);
    if (dist > maxDist) return;
    nBoxToCapL = scale3(sub3(pCapL, pBoxL), 1.0 / dist);
  } else {
    // Segment intersects box interior: find slab interval [tEnter, tExit]
    let tEnter = 0.0;
    let tExit = 1.0;
    for (let k = 0; k < 3; k++) {
      if (Math.abs(dL[k]) < 1e-12) {
        if (aL[k] < -hBox[k] || aL[k] > hBox[k]) {
          tEnter = 1.0;
          tExit = 0.0;
          break;
        }
      } else {
        let ta = (-hBox[k] - aL[k]) / dL[k];
        let tb = (hBox[k] - aL[k]) / dL[k];
        if (ta > tb) { const tmp = ta; ta = tb; tb = tmp; }
        if (ta > tEnter) tEnter = ta;
        if (tb < tExit) tExit = tb;
      }
    }
    const tMid = tEnter <= tExit ? 0.5 * (tEnter + tExit) : cp.t;
    pCapL = [aL[0] + dL[0] * tMid, aL[1] + dL[1] * tMid, aL[2] + dL[2] * tMid];
    let bestAxis = 0;
    let bestPen = hBox[0] - Math.abs(pCapL[0]);
    for (let k = 1; k < 3; k++) {
      const pen = hBox[k] - Math.abs(pCapL[k]);
      if (pen < bestPen) {
        bestPen = pen;
        bestAxis = k;
      }
    }
    const sign = pCapL[bestAxis] >= 0.0 ? 1.0 : -1.0;
    pBoxL = [
      clamp(pCapL[0], -hBox[0], hBox[0]),
      clamp(pCapL[1], -hBox[1], hBox[1]),
      clamp(pCapL[2], -hBox[2], hBox[2]),
    ];
    pBoxL[bestAxis] = sign * hBox[bestAxis];
    nBoxToCapL = [0, 0, 0];
    nBoxToCapL[bestAxis] = sign;
  }

  const pushLocal = (capPtL: Vec3, boxPtL: Vec3, nOutL: Vec3) => {
    const capW = transformPoint(posBox, rotBox, capPtL);
    const boxW = transformPoint(posBox, rotBox, boxPtL);
    const nOutW = quatRotate(rotBox, nOutL);
    if (flip) {
      out.push({ p0W: boxW, p1W: capW, normal: nOutW });
    } else {
      out.push({ p0W: capW, p1W: boxW, normal: scale3(nOutW, -1) });
    }
  };

  // Check for 2-point contact when capsule lies nearly parallel to a box face
  const segLen = len3(dL);
  if (segLen > 1e-5) {
    let fAxis = -1;
    for (let k = 0; k < 3; k++) {
      if (Math.abs(nBoxToCapL[k]) > 0.995) {
        fAxis = k;
        break;
      }
    }
    if (fAxis >= 0 && Math.abs(dot3(dL, nBoxToCapL)) / segLen < 0.1) {
      const uAxis = (fAxis + 1) % 3;
      const vAxis = (fAxis + 2) % 3;
      const sign = nBoxToCapL[fAxis] >= 0.0 ? 1.0 : -1.0;
      const clipped = clipSegment2D(aL[uAxis], aL[vAxis], dL[uAxis], dL[vAxis], hBox[uAxis], hBox[vAxis]);
      if (clipped.ok && clipped.t1 - clipped.t0 > 1e-4) {
        const ts = [clipped.t0, clipped.t1];
        let emitted = 0;
        for (let i = 0; i < 2; i++) {
          const ti = ts[i];
          const cPt: Vec3 = [aL[0] + dL[0] * ti, aL[1] + dL[1] * ti, aL[2] + dL[2] * ti];
          const bPt: Vec3 = [
            clamp(cPt[0], -hBox[0], hBox[0]),
            clamp(cPt[1], -hBox[1], hBox[1]),
            clamp(cPt[2], -hBox[2], hBox[2]),
          ];
          bPt[fAxis] = sign * hBox[fAxis];
          const sep = sign * (cPt[fAxis] - bPt[fAxis]);
          if (sep <= maxDist) {
            const faceN: Vec3 = [0, 0, 0];
            faceN[fAxis] = sign;
            pushLocal(cPt, bPt, faceN);
            emitted++;
          }
        }
        if (emitted > 0) return;
      }
    }
  }

  pushLocal(pCapL, pBoxL, nBoxToCapL);
}

/**
 * Box 0 vs Box 1 SAT + Reference/Incident Face Sutherland–Hodgman Clipping
 * + 4-point area-maximizing manifold reduction.
 */
function narrowBoxBox(
  pos0: Vec3, rot0: Quat, h0: Vec3,
  pos1: Vec3, rot1: Quat, h1: Vec3,
  pad: number,
  out: RawContact[],
): void {
  const A: [Vec3, Vec3, Vec3] = [
    quatRotate(rot0, [1, 0, 0]),
    quatRotate(rot0, [0, 1, 0]),
    quatRotate(rot0, [0, 0, 1]),
  ];
  const B: [Vec3, Vec3, Vec3] = [
    quatRotate(rot1, [1, 0, 0]),
    quatRotate(rot1, [0, 1, 0]),
    quatRotate(rot1, [0, 0, 1]),
  ];
  const T = sub3(pos1, pos0);
  const tA: Vec3 = [dot3(T, A[0]), dot3(T, A[1]), dot3(T, A[2])];
  const tB: Vec3 = [dot3(T, B[0]), dot3(T, B[1]), dot3(T, B[2])];

  // C[i][j] = dot(A[i], B[j])
  const C: number[] = new Array(9);
  const absC: number[] = new Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const c = dot3(A[i], B[j]);
      C[i * 3 + j] = c;
      absC[i * 3 + j] = Math.abs(c) + 1e-6;
    }
  }

  // 1. Box 0 face axes (0..2)
  let bestFace0Sep = -Infinity;
  let bestFace0Idx = 0;
  for (let i = 0; i < 3; i++) {
    const rA = h0[i];
    const rB = h1[0] * absC[i * 3 + 0] + h1[1] * absC[i * 3 + 1] + h1[2] * absC[i * 3 + 2];
    const sep = Math.abs(tA[i]) - (rA + rB);
    if (sep > pad) return;
    if (sep > bestFace0Sep) {
      bestFace0Sep = sep;
      bestFace0Idx = i;
    }
  }

  // 2. Box 1 face axes (3..5)
  let bestFace1Sep = -Infinity;
  let bestFace1Idx = 0;
  for (let j = 0; j < 3; j++) {
    const rA = h0[0] * absC[0 * 3 + j] + h0[1] * absC[1 * 3 + j] + h0[2] * absC[2 * 3 + j];
    const rB = h1[j];
    const sep = Math.abs(tB[j]) - (rA + rB);
    if (sep > pad) return;
    if (sep > bestFace1Sep) {
      bestFace1Sep = sep;
      bestFace1Idx = j;
    }
  }

  // Prefer Box 0 face on ties for determinism
  let bestFaceSep = bestFace0Sep;
  let bestFaceCode = bestFace0Idx; // 0..2 = Box 0, 3..5 = Box 1
  if (bestFace1Sep > bestFace0Sep + 1e-5) {
    bestFaceSep = bestFace1Sep;
    bestFaceCode = 3 + bestFace1Idx;
  }

  // 3. 9 edge-edge cross axes (A_i x B_j)
  let bestEdgeSep = -Infinity;
  let bestEdgeI = -1;
  let bestEdgeJ = -1;
  let bestEdgeAxis: Vec3 = [0, 1, 0];

  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const cr = cross3(A[i], B[j]);
      const lenSq = dot3(cr, cr);
      if (lenSq < 1e-6) continue;
      const invLen = 1.0 / Math.sqrt(lenSq);
      let L: Vec3 = [cr[0] * invLen, cr[1] * invLen, cr[2] * invLen];
      if (dot3(L, T) < 0.0) L = [-L[0], -L[1], -L[2]];
      const rA =
        h0[0] * Math.abs(dot3(L, A[0])) +
        h0[1] * Math.abs(dot3(L, A[1])) +
        h0[2] * Math.abs(dot3(L, A[2]));
      const rB =
        h1[0] * Math.abs(dot3(L, B[0])) +
        h1[1] * Math.abs(dot3(L, B[1])) +
        h1[2] * Math.abs(dot3(L, B[2]));
      const sep = dot3(T, L) - (rA + rB);
      if (sep > pad) return;
      if (sep > bestEdgeSep) {
        bestEdgeSep = sep;
        bestEdgeI = i;
        bestEdgeJ = j;
        bestEdgeAxis = L;
      }
    }
  }

  // Gregorius face-preference bias so face stacks never chatter to edge-edge
  const edgeThreshold = bestFaceSep < 0.0 ? 0.95 * bestFaceSep + 1e-3 : bestFaceSep + 1e-3;
  if (bestEdgeI >= 0 && bestEdgeSep > edgeThreshold) {
    // Edge-edge contact
    const L = bestEdgeAxis; // already oriented 0 -> 1
    let c0: Vec3 = [pos0[0], pos0[1], pos0[2]];
    for (let k = 0; k < 3; k++) {
      if (k === bestEdgeI) continue;
      const s = dot3(A[k], L) >= 0.0 ? h0[k] : -h0[k];
      c0 = add3(c0, scale3(A[k], s));
    }
    const e0a = sub3(c0, scale3(A[bestEdgeI], h0[bestEdgeI]));
    const e0b = add3(c0, scale3(A[bestEdgeI], h0[bestEdgeI]));

    let c1: Vec3 = [pos1[0], pos1[1], pos1[2]];
    for (let k = 0; k < 3; k++) {
      if (k === bestEdgeJ) continue;
      const s = dot3(B[k], L) >= 0.0 ? -h1[k] : h1[k];
      c1 = add3(c1, scale3(B[k], s));
    }
    const e1a = sub3(c1, scale3(B[bestEdgeJ], h1[bestEdgeJ]));
    const e1b = add3(c1, scale3(B[bestEdgeJ], h1[bestEdgeJ]));

    const cp = closestPointsSegments(e0a, e0b, e1a, e1b);
    out.push({ p0W: cp.c1, p1W: cp.c2, normal: L });
    return;
  }

  // Face-face contact via Reference/Incident Sutherland-Hodgman clipping
  const refIs0 = bestFaceCode < 3;
  const refAxis = refIs0 ? bestFaceCode : bestFaceCode - 3;
  const refPos = refIs0 ? pos0 : pos1;
  const refRot = refIs0 ? rot0 : rot1;
  const refH = refIs0 ? h0 : h1;
  const refAxes = refIs0 ? A : B;
  const incPos = refIs0 ? pos1 : pos0;
  const incH = refIs0 ? h1 : h0;
  const incAxes = refIs0 ? B : A;

  const refToInc = sub3(incPos, refPos);
  const refSign = dot3(refAxes[refAxis], refToInc) >= 0.0 ? 1.0 : -1.0;
  const nRefW = scale3(refAxes[refAxis], refSign); // points Ref -> Inc
  const normal0To1 = refIs0 ? nRefW : scale3(nRefW, -1.0);

  // Pick incident face most anti-parallel to nRefW
  let incAxis = 0;
  let minDot = Infinity;
  let incSign = 1.0;
  for (let k = 0; k < 3; k++) {
    const d = dot3(incAxes[k], nRefW);
    if (d < minDot) {
      minDot = d;
      incAxis = k;
      incSign = 1.0;
    }
    if (-d < minDot) {
      minDot = -d;
      incAxis = k;
      incSign = -1.0;
    }
  }

  // Build 4 incident face vertices in Reference box local coordinates
  const iu = (incAxis + 1) % 3;
  const iv = (incAxis + 2) % 3;
  const incCenter = add3(incPos, scale3(incAxes[incAxis], incSign * incH[incAxis]));
  const incU = scale3(incAxes[iu], incH[iu]);
  const incV = scale3(incAxes[iv], incH[iv]);
  const quadW: Vec3[] = [
    add3(sub3(incCenter, incU), scale3(incV, -1)),
    add3(add3(incCenter, incU), scale3(incV, -1)),
    add3(add3(incCenter, incU), incV),
    add3(sub3(incCenter, incU), incV),
  ];

  let poly: Vec3[] = [
    invTransformPoint(refPos, refRot, quadW[0]),
    invTransformPoint(refPos, refRot, quadW[1]),
    invTransformPoint(refPos, refRot, quadW[2]),
    invTransformPoint(refPos, refRot, quadW[3]),
  ];

  // Sutherland-Hodgman clip against the 4 side planes of Reference box face
  const ru = (refAxis + 1) % 3;
  const rv = (refAxis + 2) % 3;
  const clipPlane = (verts: Vec3[], axisIdx: number, signSide: number, limit: number): Vec3[] => {
    const res: Vec3[] = [];
    const n = verts.length;
    if (n === 0) return res;
    for (let i = 0; i < n; i++) {
      const a = verts[i];
      const b = verts[(i + 1) % n];
      const da = signSide * a[axisIdx] - limit; // <= 0 is inside
      const db = signSide * b[axisIdx] - limit;
      if (da <= 0.0) {
        res.push(a);
        if (db > 0.0) {
          const frac = da / (da - db);
          res.push([
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
          ]);
        }
      } else if (db <= 0.0) {
        const frac = da / (da - db);
        res.push([
          a[0] + (b[0] - a[0]) * frac,
          a[1] + (b[1] - a[1]) * frac,
          a[2] + (b[2] - a[2]) * frac,
        ]);
      }
    }
    return res;
  };

  poly = clipPlane(poly, ru, 1.0, refH[ru]);
  poly = clipPlane(poly, ru, -1.0, refH[ru]);
  poly = clipPlane(poly, rv, 1.0, refH[rv]);
  poly = clipPlane(poly, rv, -1.0, refH[rv]);

  // Filter vertices within `pad` of reference face plane
  const kept: Array<{ q: Vec3; sep: number }> = [];
  for (let i = 0; i < poly.length; i++) {
    const q = poly[i];
    const sep = refSign * q[refAxis] - refH[refAxis];
    if (sep <= pad) {
      kept.push({ q, sep });
    }
  }
  if (kept.length === 0) return;

  // Reduce to at most 4 well-spread points if needed
  let selectedIndices: number[];
  if (kept.length <= 4) {
    selectedIndices = kept.map((_, idx) => idx);
  } else {
    // 1. Deepest point
    let idx0 = 0;
    for (let i = 1; i < kept.length; i++) {
      if (kept[i].sep < kept[idx0].sep) idx0 = i;
    }
    // 2. Farthest in (ru, rv) from idx0
    let idx1 = idx0;
    let maxD2 = -1.0;
    for (let i = 0; i < kept.length; i++) {
      const du = kept[i].q[ru] - kept[idx0].q[ru];
      const dv = kept[i].q[rv] - kept[idx0].q[rv];
      const d2 = du * du + dv * dv;
      if (d2 > maxD2) {
        maxD2 = d2;
        idx1 = i;
      }
    }
    // 3. Largest triangle area with (idx0, idx1)
    let idx2 = idx0;
    let maxArea2 = -1.0;
    let s2 = 1.0;
    const e01u = kept[idx1].q[ru] - kept[idx0].q[ru];
    const e01v = kept[idx1].q[rv] - kept[idx0].q[rv];
    for (let i = 0; i < kept.length; i++) {
      const c = e01u * (kept[i].q[rv] - kept[idx0].q[rv]) - e01v * (kept[i].q[ru] - kept[idx0].q[ru]);
      const ac = Math.abs(c);
      if (ac > maxArea2) {
        maxArea2 = ac;
        idx2 = i;
        s2 = c >= 0.0 ? 1.0 : -1.0;
      }
    }
    // 4. Largest exterior triangle area extending quad (idx0, idx1, idx2)
    let idx3 = idx0;
    let maxArea3 = -1.0;
    const p0u = kept[idx0].q[ru], p0v = kept[idx0].q[rv];
    const p1u = kept[idx1].q[ru], p1v = kept[idx1].q[rv];
    const p2u = kept[idx2].q[ru], p2v = kept[idx2].q[rv];
    for (let i = 0; i < kept.length; i++) {
      if (i === idx0 || i === idx1 || i === idx2) continue;
      const pu = kept[i].q[ru], pv = kept[i].q[rv];
      const c01 = -s2 * ((p1u - p0u) * (pv - p0v) - (p1v - p0v) * (pu - p0u));
      const c12 = -s2 * ((p2u - p1u) * (pv - p1v) - (p2v - p1v) * (pu - p1u));
      const c20 = -s2 * ((p0u - p2u) * (pv - p2v) - (p0v - p2v) * (pu - p2u));
      const best = Math.max(c01, Math.max(c12, c20));
      if (best > maxArea3) {
        maxArea3 = best;
        idx3 = i;
      }
    }
    selectedIndices = [idx0];
    for (const cand of [idx1, idx2, idx3]) {
      if (!selectedIndices.includes(cand)) selectedIndices.push(cand);
    }
  }

  for (let k = 0; k < selectedIndices.length; k++) {
    const qIncL = kept[selectedIndices[k]].q;
    const qRefL: Vec3 = [qIncL[0], qIncL[1], qIncL[2]];
    qRefL[refAxis] = refSign * refH[refAxis];
    const pIncW = transformPoint(refPos, refRot, qIncL);
    const pRefW = transformPoint(refPos, refRot, qRefL);
    if (refIs0) {
      out.push({ p0W: pRefW, p1W: pIncW, normal: normal0To1 });
    } else {
      out.push({ p0W: pIncW, p1W: pRefW, normal: normal0To1 });
    }
  }
}

/** Dispatch any ordered pair of primitive shapes (sphere=0, box=1, capsule=2). */
export function narrowPrimitivePair(
  type0: number, pos0: Vec3, rot0: Quat, ext0: Vec3,
  type1: number, pos1: Vec3, rot1: Quat, ext1: Vec3,
  pad: number,
  out: RawContact[],
): void {
  if (type0 === SHAPE_TYPE_SPHERE) {
    if (type1 === SHAPE_TYPE_SPHERE) {
      narrowSphereSphere(pos0, ext0[0], pos1, ext1[0], pad, out);
    } else if (type1 === SHAPE_TYPE_CAPSULE) {
      narrowSphereCapsule(pos0, ext0[0], pos1, rot1, ext1[0], ext1[1], pad, false, out);
    } else {
      narrowSphereBox(pos0, ext0[0], pos1, rot1, ext1, pad, false, out);
    }
  } else if (type0 === SHAPE_TYPE_CAPSULE) {
    if (type1 === SHAPE_TYPE_SPHERE) {
      narrowSphereCapsule(pos1, ext1[0], pos0, rot0, ext0[0], ext0[1], pad, true, out);
    } else if (type1 === SHAPE_TYPE_CAPSULE) {
      narrowCapsuleCapsule(pos0, rot0, ext0[0], ext0[1], pos1, rot1, ext1[0], ext1[1], pad, out);
    } else {
      narrowCapsuleBox(pos0, rot0, ext0[0], ext0[1], pos1, rot1, ext1, pad, false, out);
    }
  } else {
    // Box 0
    if (type1 === SHAPE_TYPE_SPHERE) {
      narrowSphereBox(pos1, ext1[0], pos0, rot0, ext0, pad, true, out);
    } else if (type1 === SHAPE_TYPE_CAPSULE) {
      narrowCapsuleBox(pos1, rot1, ext1[0], ext1[1], pos0, rot0, ext0, pad, true, out);
    } else {
      narrowBoxBox(pos0, rot0, ext0, pos1, rot1, ext1, pad, out);
    }
  }
}

// ── Analytic Cylinder Collider (entity 0) vs Rigid Primitive (entity 1) ─────

function evalCylinderLocalSdf(
  ptL: Vec3,
  r: number,
  hh: number,
): { gap: number; normalL: Vec3; closestL: Vec3 } {
  const lx = ptL[0], ly = ptL[1], lz = ptL[2];
  const rLen = Math.hypot(lx, lz);
  const radDist = rLen - r;
  const yDist = Math.abs(ly) - hh;
  const rx = rLen > 1e-7 ? lx / rLen : 1.0;
  const rz = rLen > 1e-7 ? lz / rLen : 0.0;
  const sy = ly < 0.0 ? -1.0 : 1.0;

  if (radDist > 0.0 || yDist > 0.0) {
    const outR = Math.max(radDist, 0.0);
    const outY = Math.max(yDist, 0.0);
    const gap = Math.hypot(outR, outY);
    const inv = gap > 1e-7 ? 1.0 / gap : 0.0;
    const clR = Math.min(rLen, r);
    return {
      gap,
      normalL: [rx * outR * inv, sy * outY * inv, rz * outR * inv],
      closestL: [rx * clR, clamp(ly, -hh, hh), rz * clR],
    };
  }
  if (radDist >= yDist) {
    return {
      gap: radDist,
      normalL: [rx, 0.0, rz],
      closestL: [rx * r, ly, rz * r],
    };
  }
  return {
    gap: yDist,
    normalL: [0.0, sy, 0.0],
    closestL: [lx, sy * hh, lz],
  };
}

function narrowCylinderShape(
  colPos: Vec3, colRot: Quat, cylR: number, cylHH: number,
  shType: number, shPos: Vec3, shRot: Quat, shExt: Vec3,
  pad: number,
  out: RawContact[],
): void {
  if (shType === SHAPE_TYPE_SPHERE) {
    const ptL = invTransformPoint(colPos, colRot, shPos);
    const sdf = evalCylinderLocalSdf(ptL, cylR, cylHH);
    if (sdf.gap > shExt[0] + pad) return;
    out.push({
      p0W: transformPoint(colPos, colRot, sdf.closestL),
      p1W: shPos,
      normal: quatRotate(colRot, sdf.normalL),
    });
    return;
  }

  if (shType === SHAPE_TYPE_CAPSULE) {
    const axW = quatRotate(shRot, [0, 1, 0]);
    const aW = sub3(shPos, scale3(axW, shExt[1]));
    const bW = add3(shPos, scale3(axW, shExt[1]));
    const aL = invTransformPoint(colPos, colRot, aW);
    const bL = invTransformPoint(colPos, colRot, bW);
    const maxDist = shExt[0] + pad;

    // Evaluate capsule endpoints + closest point to cylinder axis
    const cpAxis = closestPointsSegments([0, -cylHH, 0], [0, cylHH, 0], aL, bL);
    const cands: Vec3[] = [aL, bL, cpAxis.c2];
    const results: Array<{ gap: number; p0W: Vec3; p1W: Vec3; nW: Vec3 }> = [];
    for (let i = 0; i < cands.length; i++) {
      const sdf = evalCylinderLocalSdf(cands[i], cylR, cylHH);
      if (sdf.gap <= maxDist) {
        results.push({
          gap: sdf.gap,
          p0W: transformPoint(colPos, colRot, sdf.closestL),
          p1W: transformPoint(colPos, colRot, cands[i]),
          nW: quatRotate(colRot, sdf.normalL),
        });
      }
    }
    if (results.length === 0) return;
    results.sort((x, y) => x.gap - y.gap);
    out.push({ p0W: results[0].p0W, p1W: results[0].p1W, normal: results[0].nW });
    // Add second distinct point if capsule lies flat on cylinder cap/side
    for (let i = 1; i < results.length; i++) {
      if (len3(sub3(results[i].p1W, results[0].p1W)) > 1e-3) {
        out.push({ p0W: results[i].p0W, p1W: results[i].p1W, normal: results[i].nW });
        break;
      }
    }
    return;
  }

  // Cylinder 0 vs Box 1: test box's 8 corners + box center + cap closest points against cylinder SDF
  const hx = shExt[0], hy = shExt[1], hz = shExt[2];
  const cands: Array<{ gap: number; p0W: Vec3; p1W: Vec3; nW: Vec3 }> = [];

  const testBoxPointW = (p1W: Vec3) => {
    const ptL = invTransformPoint(colPos, colRot, p1W);
    const sdf = evalCylinderLocalSdf(ptL, cylR, cylHH);
    if (sdf.gap <= pad) {
      cands.push({
        gap: sdf.gap,
        p0W: transformPoint(colPos, colRot, sdf.closestL),
        p1W,
        nW: quatRotate(colRot, sdf.normalL),
      });
    }
  };

  // 8 box corners
  for (let sx = -1; sx <= 1; sx += 2) {
    for (let sy = -1; sy <= 1; sy += 2) {
      for (let sz = -1; sz <= 1; sz += 2) {
        testBoxPointW(transformPoint(shPos, shRot, [sx * hx, sy * hy, sz * hz]));
      }
    }
  }

  // Also test cylinder cap centers & rim points projected onto box (handles wide box resting on small cylinder!)
  const cylSamplesL: Vec3[] = [
    [0, cylHH, 0],
    [0, -cylHH, 0],
    [cylR, cylHH, 0],
    [-cylR, cylHH, 0],
    [0, cylHH, cylR],
    [0, cylHH, -cylR],
    [cylR, -cylHH, 0],
    [-cylR, -cylHH, 0],
    [0, -cylHH, cylR],
    [0, -cylHH, -cylR],
    [cylR, 0, 0],
    [-cylR, 0, 0],
    [0, 0, cylR],
    [0, 0, -cylR],
  ];
  for (let i = 0; i < cylSamplesL.length; i++) {
    const pCylW = transformPoint(colPos, colRot, cylSamplesL[i]);
    const pInBox = invTransformPoint(shPos, shRot, pCylW);
    const cl: Vec3 = [
      clamp(pInBox[0], -hx, hx),
      clamp(pInBox[1], -hy, hy),
      clamp(pInBox[2], -hz, hz),
    ];
    const diff = sub3(pInBox, cl);
    const d2 = dot3(diff, diff);
    if (d2 > 1e-14) {
      const dist = Math.sqrt(d2);
      if (dist <= pad) {
        const pBoxW = transformPoint(shPos, shRot, cl);
        // Normal from cylinder 0 -> box 1 is opposite of (pInBox - cl)
        const nW = quatRotate(shRot, scale3(diff, -1.0 / dist));
        cands.push({ gap: dist, p0W: pCylW, p1W: pBoxW, nW });
      }
    } else {
      let bestAxis = 0;
      let bestPen = hx - Math.abs(pInBox[0]);
      if (hy - Math.abs(pInBox[1]) < bestPen) { bestPen = hy - Math.abs(pInBox[1]); bestAxis = 1; }
      if (hz - Math.abs(pInBox[2]) < bestPen) { bestPen = hz - Math.abs(pInBox[2]); bestAxis = 2; }
      const sign = pInBox[bestAxis] >= 0.0 ? 1.0 : -1.0;
      const facePt: Vec3 = [pInBox[0], pInBox[1], pInBox[2]];
      facePt[bestAxis] = sign * shExt[bestAxis];
      const nBoxOutL: Vec3 = [0, 0, 0];
      nBoxOutL[bestAxis] = sign;
      cands.push({
        gap: -bestPen,
        p0W: pCylW,
        p1W: transformPoint(shPos, shRot, facePt),
        nW: quatRotate(shRot, scale3(nBoxOutL, -1.0)),
      });
    }
  }

  if (cands.length === 0) return;
  cands.sort((a, b) => a.gap - b.gap);
  const kept: typeof cands = [];
  for (let i = 0; i < cands.length && kept.length < 4; i++) {
    const c = cands[i];
    let dup = false;
    for (let j = 0; j < kept.length; j++) {
      if (len3(sub3(c.p1W, kept[j].p1W)) < 1e-3) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push(c);
  }
  for (let i = 0; i < kept.length; i++) {
    out.push({ p0W: kept[i].p0W, p1W: kept[i].p1W, normal: kept[i].nW });
  }
}

// ── Broadphase + Contact Record Packing (Detect Once Per Substep) ───────────

function isBodyPairExcluded(scene: CpuRigidScene, b0: number, b1: number): boolean {
  const graph = scene.excludedBodyPairs;
  if (!graph || graph.rowPtr.length <= b0 + 1) return false;
  const start = graph.rowPtr[b0];
  const end = graph.rowPtr[b0 + 1];
  for (let k = start; k < end; k++) {
    if (graph.colIndices[k] === b1) return true;
  }
  return false;
}

export function detectRigidContactsCpu(
  scene: CpuRigidScene,
  colliders: readonly CpuAnalyticCollider[],
  queryGap: number,
): CpuRigidContact[] {
  const S = scene.shapes.length;
  const contacts: CpuRigidContact[] = [];
  if (S === 0) return contacts;

  // Build world-space shape snapshots + AABBs (expanded by margin + 0.5 * queryGap)
  const snaps: WorldShapeSnap[] = new Array(S);
  const halfGap = 0.5 * queryGap;
  for (let s = 0; s < S; s++) {
    const sh = scene.shapes[s];
    const b = sh.bodyIndex;
    const bPos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const bRot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    const pos = transformPoint(bPos, bRot, sh.localPos);
    const rot = quatMul(bRot, sh.localRot);
    const aabb = computePrimitiveAabb(sh.type, pos, rot, sh.extents, sh.margin + halfGap);
    snaps[s] = {
      bodyIdx: b,
      type: sh.type,
      kinematic: scene.bodyKinematic[b] !== 0,
      pos,
      rot,
      extents: sh.extents,
      friction: sh.friction,
      margin: sh.margin,
      ke: sh.ke,
      kd: sh.kd,
      collisionGroup: scene.bodyCollisionGroup[b],
      collisionMask: scene.bodyCollisionMask[b],
      aabbMin: aabb.min,
      aabbMax: aabb.max,
    };
  }

  const rawBuf: RawContact[] = [];

  // 1. Rigid shape <-> Rigid shape pairs (s0 < s1)
  for (let s0 = 0; s0 < S; s0++) {
    const a = snaps[s0];
    const b0 = a.bodyIdx;
    const b0Pos: Vec3 = [scene.bodyPos[b0 * 3], scene.bodyPos[b0 * 3 + 1], scene.bodyPos[b0 * 3 + 2]];
    const b0Rot: Quat = [scene.bodyRot[b0 * 4], scene.bodyRot[b0 * 4 + 1], scene.bodyRot[b0 * 4 + 2], scene.bodyRot[b0 * 4 + 3]];

    for (let s1 = s0 + 1; s1 < S; s1++) {
      const b = snaps[s1];
      const b1 = b.bodyIdx;
      if (b0 === b1) continue;
      if (a.kinematic && b.kinematic) continue;
      if ((a.collisionGroup & b.collisionMask) === 0 || (b.collisionGroup & a.collisionMask) === 0) continue;
      if (isBodyPairExcluded(scene, b0, b1)) continue;
      if (!aabbOverlap(a.aabbMin, a.aabbMax, b.aabbMin, b.aabbMax)) continue;

      rawBuf.length = 0;
      const pad = a.margin + b.margin + queryGap;
      narrowPrimitivePair(a.type, a.pos, a.rot, a.extents, b.type, b.pos, b.rot, b.extents, pad, rawBuf);
      if (rawBuf.length === 0) continue;

      const b1Pos: Vec3 = [scene.bodyPos[b1 * 3], scene.bodyPos[b1 * 3 + 1], scene.bodyPos[b1 * 3 + 2]];
      const b1Rot: Quat = [scene.bodyRot[b1 * 4], scene.bodyRot[b1 * 4 + 1], scene.bodyRot[b1 * 4 + 2], scene.bodyRot[b1 * 4 + 3]];
      const r0 = a.type === SHAPE_TYPE_BOX ? 0.0 : a.extents[0];
      const r1 = b.type === SHAPE_TYPE_BOX ? 0.0 : b.extents[0];
      const margin0 = r0 + a.margin;
      const margin1 = r1 + b.margin;
      const ke = 0.5 * (a.ke + b.ke);
      const kd = 0.5 * (a.kd + b.kd);
      const mu = Math.sqrt(Math.max(0.0, a.friction) * Math.max(0.0, b.friction));

      for (let k = 0; k < rawBuf.length; k++) {
        const rc = rawBuf[k];
        contacts.push({
          body0: b0,
          body1: b1,
          colliderIndex: 0,
          point0: invTransformPoint(b0Pos, b0Rot, rc.p0W),
          point1: invTransformPoint(b1Pos, b1Rot, rc.p1W),
          offset0: r0 > 0.0 ? quatRotateInv(b0Rot, scale3(rc.normal, r0)) : [0, 0, 0],
          offset1: r1 > 0.0 ? quatRotateInv(b1Rot, scale3(rc.normal, -r1)) : [0, 0, 0],
          margin0,
          margin1,
          normal: rc.normal,
          friction: mu,
          ke,
          kd,
        });
      }
    }
  }

  // 2. Non-plane analytic colliders (sphere, capsule, box, cylinder) <-> dynamic rigid shapes
  for (let cIdx = 0; cIdx < colliders.length; cIdx++) {
    const col = colliders[cIdx];
    if (!col.enabled || col.type === 'plane') continue;

    // Precompute collider world pose & AABB
    let colType = SHAPE_TYPE_SPHERE;
    let colPos: Vec3 = [col.p0[0], col.p0[1], col.p0[2]];
    let colRot: Quat = [col.quat[0], col.quat[1], col.quat[2], col.quat[3]];
    let colExt: Vec3 = [col.radius, 0, 0];
    let colAabbMin: Vec3;
    let colAabbMax: Vec3;
    let colSurfRadius = 0.0;

    if (col.type === 'sphere') {
      colType = SHAPE_TYPE_SPHERE;
      colSurfRadius = col.radius;
      const ab = computePrimitiveAabb(SHAPE_TYPE_SPHERE, colPos, colRot, colExt, halfGap);
      colAabbMin = ab.min;
      colAabbMax = ab.max;
    } else if (col.type === 'capsule') {
      colType = SHAPE_TYPE_CAPSULE;
      colSurfRadius = col.radius;
      const abVec = sub3(col.p1, col.p0);
      const abLen = len3(abVec);
      colPos = [0.5 * (col.p0[0] + col.p1[0]), 0.5 * (col.p0[1] + col.p1[1]), 0.5 * (col.p0[2] + col.p1[2])];
      colRot = abLen > 1e-7 ? quatFromToUnitY(scale3(abVec, 1.0 / abLen)) : [0, 0, 0, 1];
      colExt = [col.radius, 0.5 * abLen, 0];
      const padR = col.radius + halfGap;
      colAabbMin = [
        Math.min(col.p0[0], col.p1[0]) - padR,
        Math.min(col.p0[1], col.p1[1]) - padR,
        Math.min(col.p0[2], col.p1[2]) - padR,
      ];
      colAabbMax = [
        Math.max(col.p0[0], col.p1[0]) + padR,
        Math.max(col.p0[1], col.p1[1]) + padR,
        Math.max(col.p0[2], col.p1[2]) + padR,
      ];
    } else if (col.type === 'box') {
      colType = SHAPE_TYPE_BOX;
      colExt = [col.p1[0], col.p1[1], col.p1[2]];
      const ab = computePrimitiveAabb(SHAPE_TYPE_BOX, colPos, colRot, colExt, halfGap);
      colAabbMin = ab.min;
      colAabbMax = ab.max;
    } else {
      // cylinder: enclose with bounding box of half-extents [radius, halfHeight, radius]
      const cylBoxExt: Vec3 = [col.radius, col.p1[0], col.radius];
      const ab = computePrimitiveAabb(SHAPE_TYPE_BOX, colPos, colRot, cylBoxExt, halfGap);
      colAabbMin = ab.min;
      colAabbMax = ab.max;
    }

    const colGrp = col.collisionGroup ?? 0xffff;
    const colMsk = col.collisionMask ?? 0xffff;
    for (let s = 0; s < S; s++) {
      const sh = snaps[s];
      if (sh.kinematic) continue;
      if ((colGrp & sh.collisionMask) === 0 || (sh.collisionGroup & colMsk) === 0) continue;
      if (!aabbOverlap(colAabbMin, colAabbMax, sh.aabbMin, sh.aabbMax)) continue;

      rawBuf.length = 0;
      const pad = sh.margin + queryGap;
      if (col.type === 'cylinder') {
        narrowCylinderShape(colPos, colRot, col.radius, col.p1[0], sh.type, sh.pos, sh.rot, sh.extents, pad, rawBuf);
      } else {
        narrowPrimitivePair(colType, colPos, colRot, colExt, sh.type, sh.pos, sh.rot, sh.extents, pad, rawBuf);
      }
      if (rawBuf.length === 0) continue;

      const b1 = sh.bodyIdx;
      const b1Pos: Vec3 = [scene.bodyPos[b1 * 3], scene.bodyPos[b1 * 3 + 1], scene.bodyPos[b1 * 3 + 2]];
      const b1Rot: Quat = [scene.bodyRot[b1 * 4], scene.bodyRot[b1 * 4 + 1], scene.bodyRot[b1 * 4 + 2], scene.bodyRot[b1 * 4 + 3]];
      const r1 = sh.type === SHAPE_TYPE_BOX ? 0.0 : sh.extents[0];
      const margin0 = colSurfRadius;
      const margin1 = r1 + sh.margin;
      const mu = Math.sqrt(Math.max(0.0, col.friction) * Math.max(0.0, sh.friction));
      const isCap = col.type === 'capsule';
      const capAb = isCap ? sub3(col.p1, col.p0) : ([0, 0, 0] as Vec3);
      const capAbLenSq = dot3(capAb, capAb);

      for (let k = 0; k < rawBuf.length; k++) {
        const rc = rawBuf[k];
        let p0Local: Vec3;
        if (isCap) {
          const t = capAbLenSq > 1e-12 ? clamp(dot3(sub3(rc.p0W, col.p0), capAb) / capAbLenSq, 0.0, 1.0) : 0.0;
          p0Local = [t, 0, 0];
        } else {
          p0Local = invTransformPoint(col.p0, col.quat, rc.p0W);
        }
        const off0: Vec3 = colSurfRadius > 0.0 ? quatRotateInv(col.quat, scale3(rc.normal, colSurfRadius)) : [0, 0, 0];
        contacts.push({
          body0: isCap ? -2 : -1,
          body1: b1,
          colliderIndex: cIdx,
          point0: p0Local,
          point1: invTransformPoint(b1Pos, b1Rot, rc.p1W),
          offset0: off0,
          offset1: r1 > 0.0 ? quatRotateInv(b1Rot, scale3(rc.normal, -r1)) : [0, 0, 0],
          margin0,
          margin1,
          normal: rc.normal,
          friction: mu,
          ke: sh.ke,
          kd: sh.kd,
        });
      }
    }
  }

  return contacts;
}

// ── Exact Newton `body_body_contact` Force & Torque Accumulation ────────────

export function accumulateRigidContactsCpu(
  scene: CpuRigidScene,
  contacts: readonly CpuRigidContact[],
  colliders: readonly CpuAnalyticCollider[],
  dt: number,
  frictionEps: number,
): void {
  const epsDist = frictionEps * dt;
  const invDt = 1.0 / dt;

  for (let i = 0; i < contacts.length; i++) {
    const c = contacts[i];
    const b0 = c.body0;
    const b1 = c.body1;

    // Entity 0 current & previous skeleton/surface positions
    let xsA: Vec3;
    let xsAPrev: Vec3;
    let xcA: Vec3;
    let xcAPrev: Vec3;
    let comA: Vec3 = [0, 0, 0];
    let applyA = false;

    if (b0 >= 0) {
      const p0: Vec3 = [scene.bodyPos[b0 * 3], scene.bodyPos[b0 * 3 + 1], scene.bodyPos[b0 * 3 + 2]];
      const q0: Quat = [scene.bodyRot[b0 * 4], scene.bodyRot[b0 * 4 + 1], scene.bodyRot[b0 * 4 + 2], scene.bodyRot[b0 * 4 + 3]];
      const p0Prev: Vec3 = [scene.bodyPosPrev[b0 * 3], scene.bodyPosPrev[b0 * 3 + 1], scene.bodyPosPrev[b0 * 3 + 2]];
      const q0Prev: Quat = [scene.bodyRotPrev[b0 * 4], scene.bodyRotPrev[b0 * 4 + 1], scene.bodyRotPrev[b0 * 4 + 2], scene.bodyRotPrev[b0 * 4 + 3]];
      xsA = transformPoint(p0, q0, c.point0);
      xsAPrev = transformPoint(p0Prev, q0Prev, c.point0);
      const pc0 = add3(c.point0, c.offset0);
      xcA = transformPoint(p0, q0, pc0);
      xcAPrev = transformPoint(p0Prev, q0Prev, pc0);
      comA = transformPoint(p0, q0, [scene.bodyCom[b0 * 3], scene.bodyCom[b0 * 3 + 1], scene.bodyCom[b0 * 3 + 2]]);
      applyA = scene.bodyKinematic[b0] === 0;
    } else {
      const col = colliders[c.colliderIndex];
      if (!col || !col.enabled) continue;
      if (b0 === -2) {
        // Analytic capsule collider
        const t = c.point0[0];
        xsA = [
          col.p0[0] + (col.p1[0] - col.p0[0]) * t,
          col.p0[1] + (col.p1[1] - col.p0[1]) * t,
          col.p0[2] + (col.p1[2] - col.p0[2]) * t,
        ];
        xsAPrev = [
          col.prevP0[0] + (col.prevP1[0] - col.prevP0[0]) * t,
          col.prevP0[1] + (col.prevP1[1] - col.prevP0[1]) * t,
          col.prevP0[2] + (col.prevP1[2] - col.prevP0[2]) * t,
        ];
        xcA = add3(xsA, quatRotate(col.quat, c.offset0));
        xcAPrev = add3(xsAPrev, quatRotate(col.prevQuat, c.offset0));
      } else {
        xsA = transformPoint(col.p0, col.quat, c.point0);
        xsAPrev = transformPoint(col.prevP0, col.prevQuat, c.point0);
        const pc0 = add3(c.point0, c.offset0);
        xcA = transformPoint(col.p0, col.quat, pc0);
        xcAPrev = transformPoint(col.prevP0, col.prevQuat, pc0);
      }
    }

    // Body 1 current & previous skeleton/surface positions
    const p1: Vec3 = [scene.bodyPos[b1 * 3], scene.bodyPos[b1 * 3 + 1], scene.bodyPos[b1 * 3 + 2]];
    const q1: Quat = [scene.bodyRot[b1 * 4], scene.bodyRot[b1 * 4 + 1], scene.bodyRot[b1 * 4 + 2], scene.bodyRot[b1 * 4 + 3]];
    const p1Prev: Vec3 = [scene.bodyPosPrev[b1 * 3], scene.bodyPosPrev[b1 * 3 + 1], scene.bodyPosPrev[b1 * 3 + 2]];
    const q1Prev: Quat = [scene.bodyRotPrev[b1 * 4], scene.bodyRotPrev[b1 * 4 + 1], scene.bodyRotPrev[b1 * 4 + 2], scene.bodyRotPrev[b1 * 4 + 3]];
    const xsB = transformPoint(p1, q1, c.point1);
    const xsBPrev = transformPoint(p1Prev, q1Prev, c.point1);
    const pc1 = add3(c.point1, c.offset1);
    const xcB = transformPoint(p1, q1, pc1);
    const xcBPrev = transformPoint(p1Prev, q1Prev, pc1);
    const comB = transformPoint(p1, q1, [scene.bodyCom[b1 * 3], scene.bodyCom[b1 * 3 + 1], scene.bodyCom[b1 * 3 + 2]]);
    const applyB = scene.bodyKinematic[b1] === 0;

    // Exact Newton `body_body_contact` math (kernels.py:875-973)
    const n = c.normal;
    const pen = (c.margin0 + c.margin1) - dot3(n, sub3(xsB, xsA));
    if (pen <= 0.0) continue;

    const load = c.ke * pen;
    const relSkeletonDisp = sub3(sub3(xsB, xsBPrev), sub3(xsA, xsAPrev));
    const approach = dot3(n, relSkeletonDisp) * invDt;
    let fNormMag = load;
    if (c.kd > 0.0 && approach < 0.0) {
      fNormMag -= c.kd * approach;
    }
    const fN = scale3(n, fNormMag);

    const slip = sub3(sub3(xcB, xcBPrev), sub3(xcA, xcAPrev));
    const fT = computeProjectedIsotropicFriction(c.friction, load, n, slip, epsDist);

    const fTot = add3(fN, fT);
    if (applyA) {
      const tauA = add3(cross3(sub3(xsA, comA), scale3(fN, -1)), cross3(sub3(xcA, comA), scale3(fT, -1)));
      scene.bodyForces[b0 * 3] -= fTot[0];
      scene.bodyForces[b0 * 3 + 1] -= fTot[1];
      scene.bodyForces[b0 * 3 + 2] -= fTot[2];
      scene.bodyTorques[b0 * 3] += tauA[0];
      scene.bodyTorques[b0 * 3 + 1] += tauA[1];
      scene.bodyTorques[b0 * 3 + 2] += tauA[2];
    }
    if (applyB) {
      const tauB = add3(cross3(sub3(xsB, comB), fN), cross3(sub3(xcB, comB), fT));
      scene.bodyForces[b1 * 3] += fTot[0];
      scene.bodyForces[b1 * 3 + 1] += fTot[1];
      scene.bodyForces[b1 * 3 + 2] += fTot[2];
      scene.bodyTorques[b1 * 3] += tauB[0];
      scene.bodyTorques[b1 * 3 + 1] += tauB[1];
      scene.bodyTorques[b1 * 3 + 2] += tauB[2];
    }
  }
}

/**
 * Scalar quadratic penalty potential for a single contact pair (for finite-difference verification):
 * `U = 0.5 * ke * max(0, (margin0 + margin1) - dot(n, xsB - xsA))^2`
 * whose negative gradient w.r.t. `(comA, rotA, comB, rotB)` equals `(-fN, -(xsA - comA) x fN, +fN, +(xsB - comB) x fN)`.
 */
export function evalRigidContactNormalEnergyCpu(
  scene: CpuRigidScene,
  contact: CpuRigidContact,
  overridePos?: readonly [Vec3, Vec3],
  overrideRot?: readonly [Quat, Quat],
): number {
  const b0 = contact.body0;
  const b1 = contact.body1;
  if (b0 < 0) return 0.0;
  const p0: Vec3 = overridePos
    ? overridePos[0]
    : [scene.bodyPos[b0 * 3], scene.bodyPos[b0 * 3 + 1], scene.bodyPos[b0 * 3 + 2]];
  const q0: Quat = overrideRot
    ? overrideRot[0]
    : [scene.bodyRot[b0 * 4], scene.bodyRot[b0 * 4 + 1], scene.bodyRot[b0 * 4 + 2], scene.bodyRot[b0 * 4 + 3]];
  const p1: Vec3 = overridePos
    ? overridePos[1]
    : [scene.bodyPos[b1 * 3], scene.bodyPos[b1 * 3 + 1], scene.bodyPos[b1 * 3 + 2]];
  const q1: Quat = overrideRot
    ? overrideRot[1]
    : [scene.bodyRot[b1 * 4], scene.bodyRot[b1 * 4 + 1], scene.bodyRot[b1 * 4 + 2], scene.bodyRot[b1 * 4 + 3]];
  const xsA = transformPoint(p0, q0, contact.point0);
  const xsB = transformPoint(p1, q1, contact.point1);
  const pen = (contact.margin0 + contact.margin1) - dot3(contact.normal, sub3(xsB, xsA));
  if (pen <= 0.0) return 0.0;
  return 0.5 * contact.ke * pen * pen;
}

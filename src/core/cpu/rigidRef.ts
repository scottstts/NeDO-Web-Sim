/**
 * CPU reference implementation of NeDORigid (Neural Dynamics Optimizer for rigid bodies
 * & articulations), Newton-derived plain-penalty joints, primitive-vs-plane contact,
 * and two-way rigid-deformable coupling.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  NEDO_LAYER_NORM_EPS,
  type ParsedNedoWeights,
} from '../weights.ts';
import type { CSRGraph } from '../mesh/topology.ts';
import { evalAnalyticColliderSDF, type CpuAnalyticCollider } from './CpuReferenceBackend.ts';
import { accumulateRigidContactsCpu, type CpuRigidContact } from './rigidContacts.ts';

const F32_TINY = 1.17549435e-38;
const SOFT_CLIP = 10.0;
const SMALL_ANGLE = 1e-7;
const SMALL_JAC_EPS = 1e-4;
const TWO_PI = 2.0 * Math.PI;

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [x, y, z, w]
/** Row-major 3x3 matrix [m00,m01,m02, m10,m11,m12, m20,m21,m22] */
export type Mat3 = [number, number, number, number, number, number, number, number, number];

// ── Math Helpers (Exact parity with Warp / optimizer_kernels.py) ────────────

function softClip(x: number): number {
  return SOFT_CLIP * Math.tanh(x / SOFT_CLIP);
}

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function geluExact(x: number): number {
  return 0.5 * x * (1.0 + erfApprox(x * Math.SQRT1_2));
}

export function quatMul(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

export function quatConj(q: Quat): Quat {
  return [-q[0], -q[1], -q[2], q[3]];
}

export function quatNormalize(q: Quat): Quat {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len <= 1e-12) return [0, 0, 0, 1];
  const inv = 1.0 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

/** Exact match to optimizer_kernels.rotate (does not assume unit length). */
export function quatRotate(q: Quat, v: Vec3): Vec3 {
  const ux = q[0];
  const uy = q[1];
  const uz = q[2];
  const w = q[3];
  const tx = 2.0 * (uy * v[2] - uz * v[1]);
  const ty = 2.0 * (uz * v[0] - ux * v[2]);
  const tz = 2.0 * (ux * v[1] - uy * v[0]);
  return [
    v[0] + w * tx + (uy * tz - uz * ty),
    v[1] + w * ty + (uz * tx - ux * tz),
    v[2] + w * tz + (ux * ty - uy * tx),
  ];
}

/** Exact match to optimizer_kernels.rotate_inverse. */
export function quatRotateInv(q: Quat, v: Vec3): Vec3 {
  const ux = q[0];
  const uy = q[1];
  const uz = q[2];
  const w = q[3];
  const tx = 2.0 * (uy * v[2] - uz * v[1]);
  const ty = 2.0 * (uz * v[0] - ux * v[2]);
  const tz = 2.0 * (ux * v[1] - uy * v[0]);
  return [
    v[0] - w * tx + (uy * tz - uz * ty),
    v[1] - w * ty + (uz * tx - ux * tz),
    v[2] - w * tz + (ux * ty - uy * tx),
  ];
}

/** Exact match to optimizer_kernels.relative_rotation(a, b) = inverse(a) * b. */
export function relativeRotation(a: Quat, b: Quat): Quat {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const bx = dot < 0 ? -b[0] : b[0];
  const by = dot < 0 ? -b[1] : b[1];
  const bz = dot < 0 ? -b[2] : b[2];
  const bw = dot < 0 ? -b[3] : b[3];
  const ax = -a[0];
  const ay = -a[1];
  const az = -a[2];
  const aw = a[3];
  const dx = bx - a[0];
  const dy = by - a[1];
  const dz = bz - a[2];
  const dw = bw - a[3];
  return [
    aw * dx + ax * dw + ay * dz - az * dy,
    aw * dy - ax * dz + ay * dw + az * dx,
    aw * dz + ax * dy - ay * dx + az * dw,
    a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw,
  ];
}

export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  const half = 0.5 * angle;
  const s = Math.sin(half);
  const c = Math.cos(half);
  return [axis[0] * s, axis[1] * s, axis[2] * s, c];
}

export function quatToAxisAngle(qIn: Quat): { axis: Vec3; angle: number } {
  const q: Quat = qIn[3] < 0 ? [-qIn[0], -qIn[1], -qIn[2], -qIn[3]] : [qIn[0], qIn[1], qIn[2], qIn[3]];
  const vLen = Math.hypot(q[0], q[1], q[2]);
  if (vLen > 1e-12) {
    const angle = 2.0 * Math.atan2(vLen, q[3]);
    const inv = 1.0 / vLen;
    return { axis: [q[0] * inv, q[1] * inv, q[2] * inv], angle };
  }
  return { axis: [1, 0, 0], angle: 0 };
}

export function quatToRotVec(q: Quat): Vec3 {
  const { axis, angle } = quatToAxisAngle(q);
  return [axis[0] * angle, axis[1] * angle, axis[2] * angle];
}

export function quatVelocity(q: Quat, qPrev: Quat, dt: number): Vec3 {
  const dq = quatMul(q, quatConj(qPrev));
  const rv = quatToRotVec(dq);
  const invDt = 1.0 / dt;
  return [rv[0] * invDt, rv[1] * invDt, rv[2] * invDt];
}

export function quatToMat3(q: Quat): Mat3 {
  const x = q[0];
  const y = q[1];
  const z = q[2];
  const w = q[3];
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;
  const xy = x * y;
  const xz = x * z;
  const yz = y * z;
  const wx = w * x;
  const wy = w * y;
  const wz = w * z;
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
    2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
  ];
}

export function mat3MulVec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

export function mat3TransposeMulVec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
    m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
    m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
  ];
}

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function mat3Transpose(m: Mat3): Mat3 {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

export function mat3Invert(m: Mat3): Mat3 {
  const c00 = m[4] * m[8] - m[5] * m[7];
  const c01 = -(m[3] * m[8] - m[5] * m[6]);
  const c02 = m[3] * m[7] - m[4] * m[6];
  const det = m[0] * c00 + m[1] * c01 + m[2] * c02;
  if (Math.abs(det) < 1e-18) return [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const inv = 1.0 / det;
  return [
    c00 * inv,
    -(m[1] * m[8] - m[2] * m[7]) * inv,
    (m[1] * m[5] - m[2] * m[4]) * inv,
    c01 * inv,
    (m[0] * m[8] - m[2] * m[6]) * inv,
    -(m[0] * m[5] - m[2] * m[3]) * inv,
    c02 * inv,
    -(m[0] * m[7] - m[1] * m[6]) * inv,
    (m[0] * m[4] - m[1] * m[3]) * inv,
  ];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function transformPoint(pos: Vec3, rot: Quat, p: Vec3): Vec3 {
  const r = quatRotate(rot, p);
  return [pos[0] + r[0], pos[1] + r[1], pos[2] + r[2]];
}

function transformMul(pA: Vec3, qA: Quat, pB: Vec3, qB: Quat): { pos: Vec3; rot: Quat } {
  return {
    pos: transformPoint(pA, qA, pB),
    rot: quatMul(qA, qB),
  };
}

// ── NeDORigid History Transport, Features & GNN Forward Pass ────────────────

export interface RigidHistoryState {
  /** Body rotations in whose frame history vectors are stored [B * 4]. */
  rotation: Float32Array;
  /** Last iteration gradient in body frame [B * 6]. */
  lastGradient: Float32Array;
  /** Last iteration unitless direction in body frame [B * 6]. */
  lastUpdate: Float32Array;
  /** Older (grad, dir) pairs newest first [B * 12 * (H - 1)]. */
  older: Float32Array;
  /** Current log step scales [G * 2]: [linear, angular]. */
  logScale: Float32Array;
  /** Initial log step scales [G * 2]. */
  initialLogScale: Float32Array;
  /** History window H (3 for packaged nedo_rigid.pt). */
  historyWindow: number;
}

export function createRigidHistory(
  numBodies: number,
  numGroups: number,
  weights: ParsedNedoWeights,
): RigidHistoryState {
  const rotation = new Float32Array(numBodies * 4);
  for (let b = 0; b < numBodies; b++) rotation[b * 4 + 3] = 1.0;
  const H = weights.historyWindow;
  const initLin = Math.log(weights.initialScale);
  const initAng = Math.log(weights.initialRotationalScale > 0 ? weights.initialRotationalScale : weights.initialScale);
  const initialLogScale = new Float32Array(numGroups * 2);
  const logScale = new Float32Array(numGroups * 2);
  for (let g = 0; g < numGroups; g++) {
    initialLogScale[g * 2] = initLin;
    initialLogScale[g * 2 + 1] = initAng;
    logScale[g * 2] = initLin;
    logScale[g * 2 + 1] = initAng;
  }
  return {
    rotation,
    lastGradient: new Float32Array(numBodies * 6),
    lastUpdate: new Float32Array(numBodies * 6),
    older: new Float32Array(numBodies * 12 * Math.max(H - 1, 0)),
    logScale,
    initialLogScale,
    historyWindow: H,
  };
}

/**
 * Parallel-transport stored rigid history vectors from previous body rotation `history.rotation`
 * into current body orientation `bodyQuats` [B * 4]. Exact parity with `transport_rigid_history`.
 */
export function transportRigidHistory(
  numBodies: number,
  bodyQuats: Float32Array,
  history: RigidHistoryState,
): void {
  const olderStride = 12 * Math.max(history.historyWindow - 1, 0);
  for (let b = 0; b < numBodies; b++) {
    const qCur: Quat = [
      bodyQuats[b * 4],
      bodyQuats[b * 4 + 1],
      bodyQuats[b * 4 + 2],
      bodyQuats[b * 4 + 3],
    ];
    const qOld: Quat = [
      history.rotation[b * 4],
      history.rotation[b * 4 + 1],
      history.rotation[b * 4 + 2],
      history.rotation[b * 4 + 3],
    ];
    const rel = relativeRotation(qCur, qOld);

    for (let col = 0; col < 6; col += 3) {
      const i = b * 6 + col;
      const g = quatRotate(rel, [history.lastGradient[i], history.lastGradient[i + 1], history.lastGradient[i + 2]]);
      history.lastGradient[i] = g[0];
      history.lastGradient[i + 1] = g[1];
      history.lastGradient[i + 2] = g[2];

      const u = quatRotate(rel, [history.lastUpdate[i], history.lastUpdate[i + 1], history.lastUpdate[i + 2]]);
      history.lastUpdate[i] = u[0];
      history.lastUpdate[i + 1] = u[1];
      history.lastUpdate[i + 2] = u[2];
    }

    for (let col = 0; col < olderStride; col += 3) {
      const i = b * olderStride + col;
      const v = quatRotate(rel, [history.older[i], history.older[i + 1], history.older[i + 2]]);
      history.older[i] = v[0];
      history.older[i + 1] = v[1];
      history.older[i + 2] = v[2];
    }

    history.rotation[b * 4] = qCur[0];
    history.rotation[b * 4 + 1] = qCur[1];
    history.rotation[b * 4 + 2] = qCur[2];
    history.rotation[b * 4 + 3] = qCur[3];
  }
}

/**
 * Evaluate body-frame 6D gradients (-force, -torque in body frame), per-object force/torque RMS,
 * and 42D soft-clipped input features. Exact parity with `evaluate_rigid_gradient` + `evaluate_rigid_features`.
 */
export function buildRigidFeaturesFromGradients(
  numBodies: number,
  numObjects: number,
  bodyObject: Int32Array | Uint32Array,
  kinematic: Uint8Array,
  gradientBodyFrame: Float32Array, // [B * 6]
  lastGradient: Float32Array, // [B * 6]
  lastUpdate: Float32Array, // [B * 6]
  older: Float32Array, // [B * 12 * (H - 1)]
  historyWindow: number,
): { features: Float32Array; objectRms: Float32Array } {
  const inputSize = 6 + 12 * historyWindow;
  const olderStride = 12 * Math.max(historyWindow - 1, 0);
  const peak = new Float32Array(numObjects * 2);
  const freeCount = new Float32Array(numObjects);

  for (let b = 0; b < numBodies; b++) {
    if (kinematic[b]) continue;
    const o = bodyObject[b];
    freeCount[o] += 1;
    const p0 = Math.max(
      Math.abs(gradientBodyFrame[b * 6]),
      Math.abs(gradientBodyFrame[b * 6 + 1]),
      Math.abs(gradientBodyFrame[b * 6 + 2]),
    );
    const p1 = Math.max(
      Math.abs(gradientBodyFrame[b * 6 + 3]),
      Math.abs(gradientBodyFrame[b * 6 + 4]),
      Math.abs(gradientBodyFrame[b * 6 + 5]),
    );
    if (p0 > peak[o * 2]) peak[o * 2] = p0;
    if (p1 > peak[o * 2 + 1]) peak[o * 2 + 1] = p1;
  }

  const scaledSq = new Float32Array(numObjects * 2);
  for (let b = 0; b < numBodies; b++) {
    if (kinematic[b]) continue;
    const o = bodyObject[b];
    for (let part = 0; part < 2; part++) {
      let div = peak[o * 2 + part];
      if (!(div > 0)) div = 1.0;
      const base = b * 6 + part * 3;
      const x = gradientBodyFrame[base] / div;
      const y = gradientBodyFrame[base + 1] / div;
      const z = gradientBodyFrame[base + 2] / div;
      scaledSq[o * 2 + part] += x * x + y * y + z * z;
    }
  }

  const objectRms = new Float32Array(numObjects * 2);
  for (let o = 0; o < numObjects; o++) {
    const denom = 3.0 * Math.max(freeCount[o], 1.0);
    for (let part = 0; part < 2; part++) {
      const v = peak[o * 2 + part] * Math.sqrt(scaledSq[o * 2 + part] / denom);
      objectRms[o * 2 + part] = v < F32_TINY ? F32_TINY : v;
    }
  }

  const features = new Float32Array(numBodies * inputSize);
  for (let b = 0; b < numBodies; b++) {
    if (kinematic[b]) continue;
    const o = bodyObject[b];
    const rmsT = objectRms[o * 2];
    const rmsR = objectRms[o * 2 + 1];
    const fBase = b * inputSize;
    for (let c = 0; c < 6; c++) {
      const rms = c < 3 ? rmsT : rmsR;
      features[fBase + c] = softClip(gradientBodyFrame[b * 6 + c] / rms);
      features[fBase + 6 + c] = softClip(lastGradient[b * 6 + c] / rms);
      features[fBase + 12 + c] = softClip(lastUpdate[b * 6 + c]);
      for (let start = 0; start < olderStride; start += 12) {
        features[fBase + 18 + start + c] = softClip(older[b * olderStride + start + c] / rms);
        features[fBase + 24 + start + c] = softClip(older[b * olderStride + start + 6 + c]);
      }
    }
  }
  return { features, objectRms };
}

function linearRow(
  input: Float32Array,
  inOff: number,
  inDim: number,
  w: Float32Array,
  wOff: number,
  b: Float32Array,
  bOff: number,
  outDim: number,
  out: Float32Array,
  outOff: number,
): void {
  for (let o = 0; o < outDim; o++) {
    let sum = b[bOff + o];
    const row = wOff + o * inDim;
    for (let k = 0; k < inDim; k++) {
      sum += w[row + k] * input[inOff + k];
    }
    out[outOff + o] = sum;
  }
}

function layerNormRow(
  input: Float32Array,
  inOff: number,
  dim: number,
  w: Float32Array,
  wOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  outOff: number,
): void {
  let mean = 0;
  for (let c = 0; c < dim; c++) mean += input[inOff + c];
  mean /= dim;
  let varSum = 0;
  for (let c = 0; c < dim; c++) {
    const d = input[inOff + c] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / dim + NEDO_LAYER_NORM_EPS);
  for (let c = 0; c < dim; c++) {
    out[outOff + c] = (input[inOff + c] - mean) * invStd * w[wOff + c] + b[bOff + c];
  }
}

export interface RigidNnForwardOutput {
  direction: Float32Array; // [B * 6]
  newLogScale: Float32Array; // [G * 2]
}

/**
 * Exact FP32 forward pass of NeDONetwork for NeDORigid (input=42, width=192, depth=1, vec=6, scale=2).
 */
export function runRigidNnForward(
  weights: ParsedNedoWeights,
  graph: CSRGraph,
  numGroups: number,
  bodyGroup: Int32Array | Uint32Array,
  features: Float32Array, // [B * inputSize]
  logScale: Float32Array, // [G * 2]
): RigidNnForwardOutput {
  const B = graph.rowPtr.length - 1;
  const W = weights.width;
  const IN = weights.inputSize;
  const V = weights.vectorSize;
  const S = weights.scaleSize;
  const wp = weights.fp32;
  const off = weights.offsets;

  const h0 = new Float32Array(B * W);
  const v = new Float32Array(B * W);
  const tmpW = new Float32Array(W);
  const tmpMlp = new Float32Array(4 * W);

  // 1. Input encoder + norm1
  for (let b = 0; b < B; b++) {
    linearRow(features, b * IN, IN, wp, off.inputEnc0W, wp, off.inputEnc0B, W, tmpW, 0);
    for (let c = 0; c < W; c++) tmpW[c] = silu(tmpW[c]);
    linearRow(tmpW, 0, W, wp, off.inputEnc2W, wp, off.inputEnc2B, W, h0, b * W);
    layerNormRow(h0, b * W, W, wp, off.norm1W, wp, off.norm1B, v, b * W);
  }

  // 2. Graph block (neighbor mean + projection + MLP + output norm + direction head + group pool)
  const direction = new Float32Array(B * V);
  const pooled = new Float32Array(numGroups * W);
  const groupCounts = new Float32Array(numGroups);
  const meanVec = new Float32Array(W);
  const projOut = new Float32Array(W);
  const rVec = new Float32Array(W);
  const norm2Out = new Float32Array(W);
  const mlpOut = new Float32Array(W);
  const zVec = new Float32Array(W);

  for (let b = 0; b < B; b++) {
    const start = graph.rowPtr[b];
    const end = graph.rowPtr[b + 1];
    const invDeg = 1.0 / Math.max(end - start, 1);
    meanVec.fill(0);
    for (let e = start; e < end; e++) {
      const nb = graph.colIndices[e];
      const nbOff = nb * W;
      for (let c = 0; c < W; c++) meanVec[c] += v[nbOff + c];
    }
    for (let c = 0; c < W; c++) meanVec[c] *= invDeg;

    linearRow(meanVec, 0, W, wp, off.projW, wp, off.projB, W, projOut, 0);
    const bOff = b * W;
    for (let c = 0; c < W; c++) rVec[c] = h0[bOff + c] + projOut[c];

    layerNormRow(rVec, 0, W, wp, off.norm2W, wp, off.norm2B, norm2Out, 0);
    linearRow(norm2Out, 0, W, wp, off.mlp0W, wp, off.mlp0B, 4 * W, tmpMlp, 0);
    for (let c = 0; c < 4 * W; c++) tmpMlp[c] = geluExact(tmpMlp[c]);
    linearRow(tmpMlp, 0, 4 * W, wp, off.mlp2W, wp, off.mlp2B, W, mlpOut, 0);
    for (let c = 0; c < W; c++) rVec[c] += mlpOut[c];

    layerNormRow(rVec, 0, W, wp, off.outNormW, wp, off.outNormB, zVec, 0);

    // Direction head
    linearRow(zVec, 0, W, wp, off.dir0W, wp, off.dir0B, W, tmpW, 0);
    for (let c = 0; c < W; c++) tmpW[c] = silu(tmpW[c]);
    linearRow(tmpW, 0, W, wp, off.dir2W, wp, off.dir2B, V, direction, b * V);
    for (let c = 0; c < V; c++) direction[b * V + c] = Math.tanh(direction[b * V + c]);

    // Accumulate group mean pool
    const g = bodyGroup[b];
    const gOff = g * W;
    groupCounts[g] += 1;
    for (let c = 0; c < W; c++) pooled[gOff + c] += zVec[c];
  }

  // 3. Scale head per group
  const newLogScale = new Float32Array(numGroups * S);
  const ctrl = new Float32Array(S);
  for (let g = 0; g < numGroups; g++) {
    const gOff = g * W;
    const invCnt = 1.0 / Math.max(groupCounts[g], 1.0);
    for (let c = 0; c < W; c++) pooled[gOff + c] *= invCnt;
    linearRow(pooled, gOff, W, wp, off.scale0W, wp, off.scale0B, W, tmpW, 0);
    for (let c = 0; c < W; c++) tmpW[c] = silu(tmpW[c]);
    linearRow(tmpW, 0, W, wp, off.scale2W, wp, off.scale2B, S, ctrl, 0);
    for (let s = 0; s < S; s++) {
      const cVal = ctrl[s];
      let delta: number;
      if (weights.scaleResponse === 'log_reciprocal') {
        const mag = Math.log1p(Math.log1p(Math.abs(cVal)));
        delta = cVal >= 0 ? mag : -mag;
      } else {
        delta = 2.0 * Math.tanh(cVal * 0.5) - 1.0;
      }
      newLogScale[g * S + s] = logScale[g * S + s] + delta;
    }
  }

  return { direction, newLogScale };
}

export function evaluateRigidWorldUpdate(
  numBodies: number,
  rotations: Float32Array, // [B * 4]
  kinematic: Uint8Array,
  bodyGroup: Int32Array | Uint32Array,
  networkDirection: Float32Array, // [B * 6]
  newLogScale: Float32Array, // [G * 2]
): { keptDirection: Float32Array; proposedWorld: Float32Array } {
  const keptDirection = new Float32Array(numBodies * 6);
  const proposedWorld = new Float32Array(numBodies * 6);
  for (let b = 0; b < numBodies; b++) {
    if (kinematic[b]) continue;
    const g = bodyGroup[b];
    const sLin = Math.exp(newLogScale[g * 2]);
    const sAng = Math.exp(newLogScale[g * 2 + 1]);
    const q: Quat = [rotations[b * 4], rotations[b * 4 + 1], rotations[b * 4 + 2], rotations[b * 4 + 3]];
    const dt: Vec3 = [networkDirection[b * 6], networkDirection[b * 6 + 1], networkDirection[b * 6 + 2]];
    const dr: Vec3 = [networkDirection[b * 6 + 3], networkDirection[b * 6 + 4], networkDirection[b * 6 + 5]];
    keptDirection[b * 6] = dt[0];
    keptDirection[b * 6 + 1] = dt[1];
    keptDirection[b * 6 + 2] = dt[2];
    keptDirection[b * 6 + 3] = dr[0];
    keptDirection[b * 6 + 4] = dr[1];
    keptDirection[b * 6 + 5] = dr[2];

    const dxW = quatRotate(q, [sLin * dt[0], sLin * dt[1], sLin * dt[2]]);
    const dwW = quatRotate(q, [sAng * dr[0], sAng * dr[1], sAng * dr[2]]);
    proposedWorld[b * 6] = dxW[0];
    proposedWorld[b * 6 + 1] = dxW[1];
    proposedWorld[b * 6 + 2] = dxW[2];
    proposedWorld[b * 6 + 3] = dwW[0];
    proposedWorld[b * 6 + 4] = dwW[1];
    proposedWorld[b * 6 + 5] = dwW[2];
  }
  return { keptDirection, proposedWorld };
}

export function storeRigidHistory(
  numBodies: number,
  numGroups: number,
  bodyGroup: Int32Array | Uint32Array,
  gradientBodyFrame: Float32Array,
  appliedDirection: Float32Array,
  proposedWorld: Float32Array,
  newLogScale: Float32Array,
  history: RigidHistoryState,
): void {
  const groupFlag = new Uint8Array(numGroups);
  for (let g = 0; g < numGroups; g++) {
    if (!Number.isFinite(newLogScale[g * 2]) || !Number.isFinite(newLogScale[g * 2 + 1])) {
      groupFlag[g] = 1;
    }
  }
  for (let b = 0; b < numBodies; b++) {
    const g = bodyGroup[b];
    if (groupFlag[g]) continue;
    for (let c = 0; c < 6; c++) {
      if (
        !Number.isFinite(gradientBodyFrame[b * 6 + c]) ||
        !Number.isFinite(appliedDirection[b * 6 + c]) ||
        !Number.isFinite(proposedWorld[b * 6 + c])
      ) {
        groupFlag[g] = 1;
        break;
      }
    }
  }
  const olderStride = 12 * Math.max(history.historyWindow - 1, 0);
  for (let b = 0; b < numBodies; b++) {
    const g = bodyGroup[b];
    if (groupFlag[g]) {
      for (let c = 0; c < 6; c++) {
        history.lastGradient[b * 6 + c] = 0;
        history.lastUpdate[b * 6 + c] = 0;
      }
      for (let c = 0; c < olderStride; c++) history.older[b * olderStride + c] = 0;
      continue;
    }
    if (olderStride > 0) {
      for (let c = olderStride - 1; c >= 12; c--) {
        history.older[b * olderStride + c] = history.older[b * olderStride + c - 12];
      }
      for (let c = 0; c < 6; c++) {
        history.older[b * olderStride + c] = history.lastGradient[b * 6 + c];
        history.older[b * olderStride + 6 + c] = history.lastUpdate[b * 6 + c];
      }
    }
    for (let c = 0; c < 6; c++) {
      history.lastGradient[b * 6 + c] = gradientBodyFrame[b * 6 + c];
      history.lastUpdate[b * 6 + c] = appliedDirection[b * 6 + c];
    }
  }
  for (let g = 0; g < numGroups; g++) {
    if (groupFlag[g]) {
      history.logScale[g * 2] = history.initialLogScale[g * 2];
      history.logScale[g * 2 + 1] = history.initialLogScale[g * 2 + 1];
    } else {
      history.logScale[g * 2] = newLogScale[g * 2];
      history.logScale[g * 2 + 1] = newLogScale[g * 2 + 1];
    }
  }
}

export function clampRigidLogScaleCarry(history: RigidHistoryState, scaleCarryRatio: number): void {
  if (!(scaleCarryRatio >= 1.0)) return;
  const radius = Math.log(scaleCarryRatio);
  for (let i = 0; i < history.logScale.length; i++) {
    const lo = history.initialLogScale[i] - radius;
    const hi = history.initialLogScale[i] + radius;
    if (history.logScale[i] < lo) history.logScale[i] = lo;
    if (history.logScale[i] > hi) history.logScale[i] = hi;
  }
}

// ── Rigid Body Kinematics & Implicit Euler Inertia ──────────────────────────

/** Exact mirror of Newton `integrate_rigid_body`. */
export function integrateRigidBody(
  pos: Vec3,
  rot: Quat,
  linVel: Vec3,
  angVel: Vec3,
  extForce: Vec3,
  extTorque: Vec3,
  com: Vec3,
  inertia: Mat3,
  invMass: number,
  invInertia: Mat3,
  gravity: Vec3,
  angularDamping: number,
  dt: number,
): { pos: Vec3; rot: Quat; linVel: Vec3; angVel: Vec3 } {
  const xCom = transformPoint(pos, rot, com);
  const gScale = invMass !== 0 ? 1.0 : 0.0;
  const v1: Vec3 = [
    linVel[0] + (extForce[0] * invMass + gravity[0] * gScale) * dt,
    linVel[1] + (extForce[1] * invMass + gravity[1] * gScale) * dt,
    linVel[2] + (extForce[2] * invMass + gravity[2] * gScale) * dt,
  ];
  const x1: Vec3 = [xCom[0] + v1[0] * dt, xCom[1] + v1[1] * dt, xCom[2] + v1[2] * dt];

  const wb = quatRotateInv(rot, angVel);
  const Iwb = mat3MulVec(inertia, wb);
  const coriolis = cross3(wb, Iwb);
  const tbExt = quatRotateInv(rot, extTorque);
  const tb: Vec3 = [tbExt[0] - coriolis[0], tbExt[1] - coriolis[1], tbExt[2] - coriolis[2]];
  const invITb = mat3MulVec(invInertia, tb);
  const wb1: Vec3 = [wb[0] + invITb[0] * dt, wb[1] + invITb[1] * dt, wb[2] + invITb[2] * dt];
  const w1Raw = quatRotate(rot, wb1);

  const damp = angularDamping > 0.0 ? Math.exp(-angularDamping * dt) : 1.0;
  const w1: Vec3 = [w1Raw[0] * damp, w1Raw[1] * damp, w1Raw[2] * damp];

  // r1 = normalize(r0 + quat(w1, 0) * r0 * 0.5 * dt)
  const wq = quatMul([w1[0], w1[1], w1[2], 0.0], rot);
  const halfDt = 0.5 * dt;
  const r1 = quatNormalize([
    rot[0] + wq[0] * halfDt,
    rot[1] + wq[1] * halfDt,
    rot[2] + wq[2] * halfDt,
    rot[3] + wq[3] * halfDt,
  ]);

  const comRot = quatRotate(r1, com);
  return {
    pos: [x1[0] - comRot[0], x1[1] - comRot[1], x1[2] - comRot[2]],
    rot: r1,
    linVel: v1,
    angVel: w1,
  };
}

export function applyRigidBodyUpdate(
  pos: Vec3,
  rot: Quat,
  com: Vec3,
  dx: Vec3,
  w: Vec3,
): { pos: Vec3; rot: Quat } {
  const comW = transformPoint(pos, rot, com);
  const angle = Math.hypot(w[0], w[1], w[2]);
  let dq: Quat;
  if (angle > SMALL_ANGLE) {
    const inv = 1.0 / angle;
    dq = quatFromAxisAngle([w[0] * inv, w[1] * inv, w[2] * inv], angle);
  } else {
    dq = quatNormalize([0.5 * w[0], 0.5 * w[1], 0.5 * w[2], 1.0]);
  }
  const rotNew = quatNormalize(quatMul(dq, rot));
  const comNew: Vec3 = [comW[0] + dx[0], comW[1] + dx[1], comW[2] + dx[2]];
  const comRot = quatRotate(rotNew, com);
  return {
    pos: [comNew[0] - comRot[0], comNew[1] - comRot[1], comNew[2] - comRot[2]],
    rot: rotNew,
  };
}

export function evalBodyInertiaForce(
  pos: Vec3,
  rot: Quat,
  inertiaPos: Vec3,
  inertiaRot: Quat,
  mass: number,
  invMass: number,
  inertia: Mat3,
  com: Vec3,
  dt: number,
): { force: Vec3; torque: Vec3 } {
  if (invMass === 0) return { force: [0, 0, 0], torque: [0, 0, 0] };
  const invDt2 = 1.0 / (dt * dt);
  const comW = transformPoint(pos, rot, com);
  const comStar = transformPoint(inertiaPos, inertiaRot, com);
  const force: Vec3 = [
    (comStar[0] - comW[0]) * mass * invDt2,
    (comStar[1] - comW[1]) * mass * invDt2,
    (comStar[2] - comW[2]) * mass * invDt2,
  ];
  const qDelta = quatMul(quatConj(rot), inertiaRot);
  const rv = quatToRotVec(qDelta);
  const tauBody = mat3MulVec(inertia, [rv[0] * invDt2, rv[1] * invDt2, rv[2] * invDt2]);
  const torque = quatRotate(rot, tauBody);
  return { force, torque };
}

// ── Joint Penalty Force Evaluators (Newton SolverVBD plain penalty + Distance) ─

export const JOINT_TYPE_FIXED = 0;
export const JOINT_TYPE_BALL = 1;
export const JOINT_TYPE_REVOLUTE = 2;
export const JOINT_TYPE_PRISMATIC = 3;
export const JOINT_TYPE_DISTANCE = 4;

export interface CpuJoint {
  type: number; // 0=fixed, 1=ball, 2=revolute, 3=prismatic, 4=distance
  enabled: boolean;
  parent: number; // -1 for world
  child: number;
  parentAnchor: Vec3;
  parentRot: Quat;
  childAnchor: Vec3;
  childRot: Quat;
  axis: Vec3; // unit local axis in parent joint frame
  linearKe: number;
  angularKe: number;
  linearKd: number;
  angularKd: number;
  limitLower: number; // -1e30 = unbounded (or < 0 for distance)
  limitUpper: number; // +1e30 = unbounded (or < 0 for distance)
  limitKe: number;
  limitKd: number;
  targetQ: number;
  targetQd: number;
  driveKe: number;
  driveKd: number;
  restAngle: number;
  anglePrev: number;
}

function skewMat3(v: Vec3): Mat3 {
  return [
    0, -v[2], v[1],
    v[2], 0, -v[0],
    -v[1], v[0], 0,
  ];
}

export function computeRightJacobianInverse(kappa: Vec3): Mat3 {
  const theta = Math.hypot(kappa[0], kappa[1], kappa[2]);
  const K = skewMat3(kappa);
  const K2 = mat3Mul(K, K);
  const b =
    theta < SMALL_JAC_EPS
      ? 1.0 / 12.0
      : 1.0 / (theta * theta) - Math.cos(0.5 * theta) / (2.0 * theta * Math.sin(0.5 * theta));
  return [
    1.0 + 0.5 * K[0] + b * K2[0],
    0.5 * K[1] + b * K2[1],
    0.5 * K[2] + b * K2[2],
    0.5 * K[3] + b * K2[3],
    1.0 + 0.5 * K[4] + b * K2[4],
    0.5 * K[5] + b * K2[5],
    0.5 * K[6] + b * K2[6],
    0.5 * K[7] + b * K2[7],
    1.0 + 0.5 * K[8] + b * K2[8],
  ];
}

export function computeKappaAndJacobian(
  qWp: Quat,
  qWc: Quat,
  qWpRest: Quat,
  qWcRest: Quat,
): { kappa: Vec3; jWorld: Mat3 } {
  const qRel = quatMul(quatConj(qWp), qWc);
  const qRelRest = quatMul(quatConj(qWpRest), qWcRest);
  let qAlign = quatMul(qRel, quatConj(qRelRest));
  if (qAlign[3] < 0) qAlign = [-qAlign[0], -qAlign[1], -qAlign[2], -qAlign[3]];
  const kappa = quatToRotVec(qAlign);
  const jrInv = computeRightJacobianInverse(kappa);
  const rWp = quatToMat3(qWp);
  const rAlign = quatToMat3(qAlign);
  const jWorld = mat3Mul(rWp, mat3Mul(rAlign, mat3Transpose(jrInv)));
  return { kappa, jWorld };
}

function unwrapHingeAngle(angle: number, reference: number): number {
  return angle + TWO_PI * Math.round((reference - angle) / TWO_PI);
}

function distanceBeyondRange(length: number, lower: number, upper: number): number {
  let nearest = length;
  if (upper >= 0.0) nearest = Math.min(nearest, upper);
  return length - Math.max(nearest, lower);
}

function projIminusOuter(a: Vec3): Mat3 {
  return [
    1 - a[0] * a[0], -a[0] * a[1], -a[0] * a[2],
    -a[1] * a[0], 1 - a[1] * a[1], -a[1] * a[2],
    -a[2] * a[0], -a[2] * a[1], 1 - a[2] * a[2],
  ];
}

function evalScalarDriveLimit(
  q: number,
  rate: number,
  targetQ: number,
  targetQd: number,
  driveKe: number,
  driveKd: number,
  limitLower: number,
  limitUpper: number,
  limitKe: number,
  limitKd: number,
): number {
  let f = 0.0;
  if (driveKe > 0.0 || driveKd > 0.0) {
    f += driveKe * (q - targetQ) + driveKd * (rate - targetQd);
  }
  if (limitKe > 0.0) {
    if (limitLower > -1e20 && q < limitLower) {
      const limF = limitKe * (q - limitLower) + limitKd * rate;
      if (limF < 0.0) f += limF;
    } else if (limitUpper < 1e20 && q > limitUpper) {
      const limF = limitKe * (q - limitUpper) + limitKd * rate;
      if (limF > 0.0) f += limF;
    }
  }
  return f;
}

/**
 * Evaluate plain-penalty force and torque of one joint and accumulate onto `forces` & `torques` [B * 3].
 * Force/torque convention matches Newton SolverNeDO (`f = -grad E`).
 */
export function accumulateJointForceCpu(
  joint: CpuJoint,
  bodyPos: Float32Array, // [B * 3]
  bodyRot: Float32Array, // [B * 4]
  bodyPosPrev: Float32Array,
  bodyRotPrev: Float32Array,
  bodyPosRest: Float32Array,
  bodyRotRest: Float32Array,
  bodyCom: Float32Array, // [B * 3]
  dt: number,
  forces: Float32Array, // [B * 3]
  torques: Float32Array, // [B * 3]
): void {
  if (!joint.enabled) return;
  const pIdx = joint.parent;
  const cIdx = joint.child;

  const pPos: Vec3 = pIdx >= 0 ? [bodyPos[pIdx * 3], bodyPos[pIdx * 3 + 1], bodyPos[pIdx * 3 + 2]] : [0, 0, 0];
  const pRot: Quat =
    pIdx >= 0 ? [bodyRot[pIdx * 4], bodyRot[pIdx * 4 + 1], bodyRot[pIdx * 4 + 2], bodyRot[pIdx * 4 + 3]] : [0, 0, 0, 1];
  const pPosPrev: Vec3 =
    pIdx >= 0 ? [bodyPosPrev[pIdx * 3], bodyPosPrev[pIdx * 3 + 1], bodyPosPrev[pIdx * 3 + 2]] : [0, 0, 0];
  const pRotPrev: Quat =
    pIdx >= 0
      ? [bodyRotPrev[pIdx * 4], bodyRotPrev[pIdx * 4 + 1], bodyRotPrev[pIdx * 4 + 2], bodyRotPrev[pIdx * 4 + 3]]
      : [0, 0, 0, 1];
  const pCom: Vec3 = pIdx >= 0 ? [bodyCom[pIdx * 3], bodyCom[pIdx * 3 + 1], bodyCom[pIdx * 3 + 2]] : [0, 0, 0];

  const cPos: Vec3 = [bodyPos[cIdx * 3], bodyPos[cIdx * 3 + 1], bodyPos[cIdx * 3 + 2]];
  const cRot: Quat = [bodyRot[cIdx * 4], bodyRot[cIdx * 4 + 1], bodyRot[cIdx * 4 + 2], bodyRot[cIdx * 4 + 3]];
  const cPosPrev: Vec3 = [bodyPosPrev[cIdx * 3], bodyPosPrev[cIdx * 3 + 1], bodyPosPrev[cIdx * 3 + 2]];
  const cRotPrev: Quat = [
    bodyRotPrev[cIdx * 4],
    bodyRotPrev[cIdx * 4 + 1],
    bodyRotPrev[cIdx * 4 + 2],
    bodyRotPrev[cIdx * 4 + 3],
  ];
  const cCom: Vec3 = [bodyCom[cIdx * 3], bodyCom[cIdx * 3 + 1], bodyCom[cIdx * 3 + 2]];

  const xWp = transformMul(pPos, pRot, joint.parentAnchor, joint.parentRot);
  const xWc = transformMul(cPos, cRot, joint.childAnchor, joint.childRot);
  const xWpPrev = transformMul(pPosPrev, pRotPrev, joint.parentAnchor, joint.parentRot);
  const xWcPrev = transformMul(cPosPrev, cRotPrev, joint.childAnchor, joint.childRot);

  const comWp = pIdx >= 0 ? transformPoint(pPos, pRot, pCom) : ([0, 0, 0] as Vec3);
  const comWc = transformPoint(cPos, cRot, cCom);
  const rP = sub3(xWp.pos, comWp);
  const rC = sub3(xWc.pos, comWc);

  const addForceTorque = (fOnParent: Vec3, tauP: Vec3, tauC: Vec3) => {
    if (pIdx >= 0) {
      forces[pIdx * 3] += fOnParent[0];
      forces[pIdx * 3 + 1] += fOnParent[1];
      forces[pIdx * 3 + 2] += fOnParent[2];
      torques[pIdx * 3] += tauP[0];
      torques[pIdx * 3 + 1] += tauP[1];
      torques[pIdx * 3 + 2] += tauP[2];
    }
    forces[cIdx * 3] -= fOnParent[0];
    forces[cIdx * 3 + 1] -= fOnParent[1];
    forces[cIdx * 3 + 2] -= fOnParent[2];
    torques[cIdx * 3] += tauC[0];
    torques[cIdx * 3 + 1] += tauC[1];
    torques[cIdx * 3 + 2] += tauC[2];
  };

  // Distance joint (exact match to PR #8 accumulate_distance_joint_force)
  if (joint.type === JOINT_TYPE_DISTANCE) {
    const offset = sub3(xWc.pos, xWp.pos);
    const length = Math.sqrt(dot3(offset, offset) + 1e-24);
    const beyond = distanceBeyondRange(length, joint.limitLower, joint.limitUpper);
    if (beyond === 0.0) return;
    let load = joint.linearKe * beyond;
    if (joint.linearKd > 0.0) {
      const offsetPrev = sub3(xWcPrev.pos, xWpPrev.pos);
      const lengthPrev = Math.sqrt(dot3(offsetPrev, offsetPrev) + 1e-24);
      load += (joint.linearKd / dt) * (beyond - distanceBeyondRange(lengthPrev, joint.limitLower, joint.limitUpper));
    }
    const fParent = scale3(offset, load / length);
    const tauP = pIdx >= 0 ? cross3(rP, fParent) : ([0, 0, 0] as Vec3);
    const tauC = cross3(rC, [-fParent[0], -fParent[1], -fParent[2]]);
    addForceTorque(fParent, tauP, tauC);
    return;
  }

  const invDt = 1.0 / dt;
  const C = sub3(xWc.pos, xWp.pos);
  const CPrev = sub3(xWcPrev.pos, xWpPrev.pos);
  const dCdt = scale3(sub3(C, CPrev), invDt);

  // Linear constraint projector
  const pLin: Mat3 =
    joint.type === JOINT_TYPE_PRISMATIC
      ? projIminusOuter(quatRotate(xWp.rot, joint.axis))
      : [1, 0, 0, 0, 1, 0, 0, 0, 1];

  let fAttach: Vec3 = [0, 0, 0];
  if (joint.linearKe > 0.0 || joint.linearKd > 0.0) {
    const cPerp = mat3MulVec(pLin, C);
    fAttach = scale3(cPerp, joint.linearKe);
    if (joint.linearKd > 0.0) {
      const dPerp = mat3MulVec(pLin, dCdt);
      fAttach = add3(fAttach, scale3(dPerp, joint.linearKd));
    }
  }

  // Prismatic linear drive & limits
  if (joint.type === JOINT_TYPE_PRISMATIC) {
    const axisW = quatRotate(xWp.rot, joint.axis);
    const dAlong = dot3(C, axisW);
    const ddDt = dot3(dCdt, axisW);
    const fScalar = evalScalarDriveLimit(
      dAlong,
      ddDt,
      joint.targetQ,
      joint.targetQd,
      joint.driveKe,
      joint.driveKd,
      joint.limitLower,
      joint.limitUpper,
      joint.limitKe,
      joint.limitKd,
    );
    if (fScalar !== 0.0) {
      fAttach = add3(fAttach, scale3(axisW, fScalar));
    }
  }

  let tauP: Vec3 = pIdx >= 0 ? cross3(rP, fAttach) : [0, 0, 0];
  let tauC: Vec3 = cross3(rC, [-fAttach[0], -fAttach[1], -fAttach[2]]);

  // Angular constraint (FIXED, REVOLUTE, PRISMATIC)
  if (joint.type !== JOINT_TYPE_BALL) {
    const pPosRest: Vec3 =
      pIdx >= 0 ? [bodyPosRest[pIdx * 3], bodyPosRest[pIdx * 3 + 1], bodyPosRest[pIdx * 3 + 2]] : [0, 0, 0];
    const pRotRest: Quat =
      pIdx >= 0
        ? [bodyRotRest[pIdx * 4], bodyRotRest[pIdx * 4 + 1], bodyRotRest[pIdx * 4 + 2], bodyRotRest[pIdx * 4 + 3]]
        : [0, 0, 0, 1];
    const cPosRest: Vec3 = [bodyPosRest[cIdx * 3], bodyPosRest[cIdx * 3 + 1], bodyPosRest[cIdx * 3 + 2]];
    const cRotRest: Quat = [
      bodyRotRest[cIdx * 4],
      bodyRotRest[cIdx * 4 + 1],
      bodyRotRest[cIdx * 4 + 2],
      bodyRotRest[cIdx * 4 + 3],
    ];
    const qWpRest = transformMul(pPosRest, pRotRest, joint.parentAnchor, joint.parentRot).rot;
    const qWcRest = transformMul(cPosRest, cRotRest, joint.childAnchor, joint.childRot).rot;

    const { kappa, jWorld } = computeKappaAndJacobian(xWp.rot, xWc.rot, qWpRest, qWcRest);
    const pAng: Mat3 =
      joint.type === JOINT_TYPE_REVOLUTE ? projIminusOuter(joint.axis) : [1, 0, 0, 0, 1, 0, 0, 0, 1];

    let tauAngParent: Vec3 = [0, 0, 0];
    let dKappaDt: Vec3 | null = null;
    const getDKappaDt = (): Vec3 => {
      if (dKappaDt) return dKappaDt;
      const omegaP = quatVelocity(xWp.rot, xWpPrev.rot, dt);
      const omegaC = quatVelocity(xWc.rot, xWcPrev.rot, dt);
      dKappaDt = mat3TransposeMulVec(jWorld, sub3(omegaC, omegaP));
      return dKappaDt;
    };

    if (joint.angularKe > 0.0 || joint.angularKd > 0.0) {
      let fLocal = scale3(mat3MulVec(pAng, kappa), joint.angularKe);
      if (joint.angularKd > 0.0) {
        fLocal = add3(fLocal, scale3(mat3MulVec(pAng, getDKappaDt()), joint.angularKd));
      }
      tauAngParent = mat3MulVec(jWorld, fLocal);
    }

    if (joint.type === JOINT_TYPE_REVOLUTE) {
      const hasDrive = joint.driveKe > 0.0 || joint.driveKd > 0.0;
      const hasLimits = joint.limitKe > 0.0 && (joint.limitLower > -1e20 || joint.limitUpper < 1e20);
      if (hasDrive || hasLimits) {
        const theta = dot3(kappa, joint.axis);
        const thetaAbs = unwrapHingeAngle(theta + joint.restAngle, joint.anglePrev);
        const dThetaDt = dot3(getDKappaDt(), joint.axis);
        const fScalar = evalScalarDriveLimit(
          thetaAbs,
          dThetaDt,
          joint.targetQ,
          joint.targetQd,
          joint.driveKe,
          joint.driveKd,
          joint.limitLower,
          joint.limitUpper,
          joint.limitKe,
          joint.limitKd,
        );
        if (fScalar !== 0.0) {
          const jA = mat3MulVec(jWorld, joint.axis);
          tauAngParent = add3(tauAngParent, scale3(jA, fScalar));
        }
      }
    }

    tauP = add3(tauP, tauAngParent);
    tauC = sub3(tauC, tauAngParent);
  }

  addForceTorque(fAttach, tauP, tauC);
}

// ── Primitive Rigid Shapes, Ground Contact & Two-Way Deformable Coupling ────

export const SHAPE_TYPE_SPHERE = 0;
export const SHAPE_TYPE_BOX = 1;
export const SHAPE_TYPE_CAPSULE = 2;

export interface CpuRigidShape {
  bodyIndex: number;
  type: number; // 0=sphere, 1=box, 2=capsule
  localPos: Vec3;
  localRot: Quat;
  /** sphere: [r,0,0]; box: [hx,hy,hz]; capsule: [r, halfHeight, 0] (local Y axis) */
  extents: Vec3;
  friction: number;
  ke: number;
  kd: number;
  margin: number;
}

export interface CpuAttachment {
  enabled: boolean;
  bodyIndex: number;
  vertexIndex: number;
  localPoint: Vec3;
  stiffness: number;
  damping: number;
}

export interface CpuRigidScene {
  numBodies: number;
  numObjects: number;
  numGroups: number;
  bodyPos: Float32Array; // [B * 3]
  bodyRot: Float32Array; // [B * 4]
  bodyPosPrev: Float32Array;
  bodyRotPrev: Float32Array;
  bodyPosRest: Float32Array;
  bodyRotRest: Float32Array;
  bodyLinVel: Float32Array; // [B * 3]
  bodyAngVel: Float32Array; // [B * 3]
  bodyExtForce: Float32Array; // [B * 3]
  bodyExtTorque: Float32Array; // [B * 3]
  bodyCom: Float32Array; // [B * 3]
  bodyMass: Float32Array; // [B]
  bodyInvMass: Float32Array; // [B]
  bodyInertia: Float32Array; // [B * 9]
  bodyInvInertia: Float32Array; // [B * 9]
  bodyAngDamping: Float32Array; // [B]
  bodyKinematic: Uint8Array; // [B]
  bodyCollisionGroup: Uint16Array; // [B]
  bodyCollisionMask: Uint16Array; // [B]
  bodyObject: Int32Array; // [B]
  bodyGroup: Int32Array; // [B]
  adaptiveScale: Float32Array; // [B]
  graph: CSRGraph;
  excludedBodyPairs?: CSRGraph;
  rigidContactEnabled: boolean;
  contactDetectionMargin: number;
  activeContacts: CpuRigidContact[];
  joints: CpuJoint[];
  shapes: CpuRigidShape[];
  attachments: CpuAttachment[];
  history: RigidHistoryState;
  historyAtStepStart: 'carry' | 'clear' | 'keep_scale' | 'reset_scale';
  scaleCarryRatio: number;
  // Working buffers
  bodyInertiaPos: Float32Array;
  bodyInertiaRot: Float32Array;
  bodyForces: Float32Array;
  bodyTorques: Float32Array;
  gradBodyFrame: Float32Array;
}

export function computeProjectedIsotropicFriction(
  mu: number,
  load: number,
  normal: Vec3,
  slip: Vec3,
  eps: number,
): Vec3 {
  const vn = dot3(slip, normal);
  const t: Vec3 = [slip[0] - vn * normal[0], slip[1] - vn * normal[1], slip[2] - vn * normal[2]];
  const dist = Math.hypot(t[0], t[1], t[2]);
  if (dist <= 0 || mu <= 0 || load <= 0) return [0, 0, 0];
  let mag = mu * load;
  if (dist < eps && eps > 0) {
    const r = dist / eps;
    mag *= r * (2.0 - r);
  }
  const s = -mag / dist;
  return [t[0] * s, t[1] * s, t[2] * s];
}

/**
 * Evaluate quadratic penalty + approach damping + isotropic friction for dynamic rigid shapes
 * against static plane colliders.
 */
export function accumulateRigidPlaneContactsCpu(
  scene: CpuRigidScene,
  planes: readonly CpuAnalyticCollider[],
  dt: number,
  frictionEps: number,
): void {
  const epsDist = frictionEps * dt;
  const invDt = 1.0 / dt;

  for (let pIdx = 0; pIdx < planes.length; pIdx++) {
    const pl = planes[pIdx];
    if (!pl.enabled || pl.type !== 'plane') continue;
    const n: Vec3 = [pl.p0[0], pl.p0[1], pl.p0[2]];
    const offset = pl.p1[0];
    const planeDisp = scale3(n, pl.p1[0] - pl.prevP1[0]);
    const plGrp = pl.collisionGroup ?? 0xffff;
    const plMsk = pl.collisionMask ?? 0xffff;

    for (let sIdx = 0; sIdx < scene.shapes.length; sIdx++) {
      const sh = scene.shapes[sIdx];
      const b = sh.bodyIndex;
      if (scene.bodyKinematic[b]) continue;
      const bGrp = scene.bodyCollisionGroup[b];
      const bMsk = scene.bodyCollisionMask[b];
      if ((plGrp & bMsk) === 0 || (bGrp & plMsk) === 0) continue;

      const bPos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
      const bRot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
      const bPosPrev: Vec3 = [scene.bodyPosPrev[b * 3], scene.bodyPosPrev[b * 3 + 1], scene.bodyPosPrev[b * 3 + 2]];
      const bRotPrev: Quat = [
        scene.bodyRotPrev[b * 4],
        scene.bodyRotPrev[b * 4 + 1],
        scene.bodyRotPrev[b * 4 + 2],
        scene.bodyRotPrev[b * 4 + 3],
      ];
      const comW = transformPoint(bPos, bRot, [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]]);
      const shW = transformMul(bPos, bRot, sh.localPos, sh.localRot);
      const shWPrev = transformMul(bPosPrev, bRotPrev, sh.localPos, sh.localRot);
      const mu = 0.5 * (sh.friction + pl.friction);

      const evalContactPoint = (localPt: Vec3, radius: number) => {
        const ptW = transformPoint(shW.pos, shW.rot, localPt);
        const surfOffset = scale3(n, -radius);
        const sep = dot3(ptW, n) - offset - radius - sh.margin;
        const pen = -sep;
        if (pen <= 0.0) return;
        const load = sh.ke * pen;
        const ptWPrev = transformPoint(shWPrev.pos, shWPrev.rot, localPt);
        // Surface anchor on body (for friction torque lever arm)
        const xSurf = add3(ptW, surfOffset);
        const xSurfPrev = add3(ptWPrev, surfOffset);
        const rel = sub3(sub3(xSurf, xSurfPrev), planeDisp);
        const approach = dot3(rel, n) * invDt;
        let fNormMag = load;
        if (sh.kd > 0.0 && approach < 0.0) {
          fNormMag -= sh.kd * approach;
        }
        const fN = scale3(n, fNormMag);
        const fT = computeProjectedIsotropicFriction(mu, load, n, rel, epsDist);
        const fTot = add3(fN, fT);
        const tau = add3(cross3(sub3(ptW, comW), fN), cross3(sub3(xSurf, comW), fT));
        scene.bodyForces[b * 3] += fTot[0];
        scene.bodyForces[b * 3 + 1] += fTot[1];
        scene.bodyForces[b * 3 + 2] += fTot[2];
        scene.bodyTorques[b * 3] += tau[0];
        scene.bodyTorques[b * 3 + 1] += tau[1];
        scene.bodyTorques[b * 3 + 2] += tau[2];
      };

      if (sh.type === SHAPE_TYPE_SPHERE) {
        evalContactPoint([0, 0, 0], sh.extents[0]);
      } else if (sh.type === SHAPE_TYPE_CAPSULE) {
        const r = sh.extents[0];
        const hh = sh.extents[1];
        evalContactPoint([0, -hh, 0], r);
        evalContactPoint([0, hh, 0], r);
      } else {
        // Box: 8 corners
        const hx = sh.extents[0];
        const hy = sh.extents[1];
        const hz = sh.extents[2];
        for (let sx = -1; sx <= 1; sx += 2) {
          for (let sy = -1; sy <= 1; sy += 2) {
            for (let sz = -1; sz <= 1; sz += 2) {
              evalContactPoint([sx * hx, sy * hy, sz * hz], 0.0);
            }
          }
        }
      }
    }
  }
}

/**
 * Evaluate two-way deformable vertex <-> dynamic rigid body shape contact.
 * Adds particle gradients (+grad = -force) to `particleGrad` AND reaction forces/torques
 * to `scene.bodyForces` / `scene.bodyTorques`.
 */
export function accumulateRigidDeformableContactCpu(
  scene: CpuRigidScene,
  numVerts: number,
  xCand: Float32Array, // [N * 3]
  xPrev: Float32Array, // [N * 3]
  vertFriction: Float32Array,
  vertContactRadius: Float32Array,
  bodyContactRadius: number,
  bodyContactStiffness: number,
  frictionEps: number,
  dt: number,
  particleGrad: Float32Array, // [N * 3]
  vertexDisabled?: Uint8Array,
  vertCollisionFilter?: Uint32Array,
): void {
  if (scene.shapes.length === 0 || bodyContactStiffness <= 0 || numVerts === 0) return;
  const epsDist = frictionEps * dt;

  // Build world-space CpuAnalyticCollider snapshot for each rigid shape
  const shapeColliders: {
    col: CpuAnalyticCollider;
    bodyIndex: number;
    comW: Vec3;
    bodyGroup: number;
    bodyMask: number;
  }[] = [];
  for (let sIdx = 0; sIdx < scene.shapes.length; sIdx++) {
    const sh = scene.shapes[sIdx];
    const b = sh.bodyIndex;
    const bPos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const bRot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    const bPosPrev: Vec3 = [scene.bodyPosPrev[b * 3], scene.bodyPosPrev[b * 3 + 1], scene.bodyPosPrev[b * 3 + 2]];
    const bRotPrev: Quat = [
      scene.bodyRotPrev[b * 4],
      scene.bodyRotPrev[b * 4 + 1],
      scene.bodyRotPrev[b * 4 + 2],
      scene.bodyRotPrev[b * 4 + 3],
    ];
    const shW = transformMul(bPos, bRot, sh.localPos, sh.localRot);
    const shWPrev = transformMul(bPosPrev, bRotPrev, sh.localPos, sh.localRot);
    const comW = transformPoint(bPos, bRot, [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]]);

    let col: CpuAnalyticCollider;
    if (sh.type === SHAPE_TYPE_SPHERE) {
      col = {
        type: 'sphere',
        enabled: true,
        friction: sh.friction,
        p0: shW.pos,
        p1: [0, 0, 0],
        prevP0: shWPrev.pos,
        prevP1: [0, 0, 0],
        quat: shW.rot,
        prevQuat: shWPrev.rot,
        radius: sh.extents[0],
      };
    } else if (sh.type === SHAPE_TYPE_CAPSULE) {
      const hh = sh.extents[1];
      const aW = transformPoint(shW.pos, shW.rot, [0, -hh, 0]);
      const bW = transformPoint(shW.pos, shW.rot, [0, hh, 0]);
      const aPrev = transformPoint(shWPrev.pos, shWPrev.rot, [0, -hh, 0]);
      const bPrev = transformPoint(shWPrev.pos, shWPrev.rot, [0, hh, 0]);
      col = {
        type: 'capsule',
        enabled: true,
        friction: sh.friction,
        p0: aW,
        p1: bW,
        prevP0: aPrev,
        prevP1: bPrev,
        quat: shW.rot,
        prevQuat: shWPrev.rot,
        radius: sh.extents[0],
      };
    } else {
      col = {
        type: 'box',
        enabled: true,
        friction: sh.friction,
        p0: shW.pos,
        p1: [sh.extents[0], sh.extents[1], sh.extents[2]],
        prevP0: shWPrev.pos,
        prevP1: [sh.extents[0], sh.extents[1], sh.extents[2]],
        quat: shW.rot,
        prevQuat: shWPrev.rot,
        radius: 0,
      };
    }
    shapeColliders.push({
      col,
      bodyIndex: b,
      comW,
      bodyGroup: scene.bodyCollisionGroup[b] ?? 0xffff,
      bodyMask: scene.bodyCollisionMask[b] ?? 0xffff,
    });
  }

  for (let i = 0; i < numVerts; i++) {
    if (vertexDisabled && vertexDisabled[i]) continue;
    const vFilt = vertCollisionFilter ? vertCollisionFilter[i] : 0xffffffff;
    const vGrp = vFilt & 0xffff;
    const vMsk = (vFilt >>> 16) & 0xffff;
    const px = xCand[i * 3];
    const py = xCand[i * 3 + 1];
    const pz = xCand[i * 3 + 2];
    const r = vertContactRadius[i] > 0 ? vertContactRadius[i] : bodyContactRadius;
    const vFric = vertFriction[i];

    for (let sIdx = 0; sIdx < shapeColliders.length; sIdx++) {
      const { col, bodyIndex, comW, bodyGroup, bodyMask } = shapeColliders[sIdx];
      if ((vGrp & bodyMask) === 0 || (bodyGroup & vMsk) === 0) continue;
      const sdf = evalAnalyticColliderSDF(col, px, py, pz);
      const pen = r - sdf.gap;
      if (pen <= 0.0) continue;

      const load = bodyContactStiffness * (pen / r) * pen;
      // Particle force = +load * n + fFric (so particle gradient = -force)
      let fx = load * sdf.nx;
      let fy = load * sdf.ny;
      let fz = load * sdf.nz;
      const mu = Math.min(vFric, col.friction);
      if (mu > 0.0) {
        const rel: Vec3 = [
          px - xPrev[i * 3] - sdf.dispX,
          py - xPrev[i * 3 + 1] - sdf.dispY,
          pz - xPrev[i * 3 + 2] - sdf.dispZ,
        ];
        const fT = computeProjectedIsotropicFriction(mu, load, [sdf.nx, sdf.ny, sdf.nz], rel, epsDist);
        fx += fT[0];
        fy += fT[1];
        fz += fT[2];
      }
      particleGrad[i * 3] -= fx;
      particleGrad[i * 3 + 1] -= fy;
      particleGrad[i * 3 + 2] -= fz;

      if (!scene.bodyKinematic[bodyIndex]) {
        // Equal & opposite reaction on rigid body at surface point
        const bx = px - sdf.gap * sdf.nx;
        const by = py - sdf.gap * sdf.ny;
        const bz = pz - sdf.gap * sdf.nz;
        const rx = bx - comW[0];
        const ry = by - comW[1];
        const rz = bz - comW[2];
        const rfx = -fx;
        const rfy = -fy;
        const rfz = -fz;
        scene.bodyForces[bodyIndex * 3] += rfx;
        scene.bodyForces[bodyIndex * 3 + 1] += rfy;
        scene.bodyForces[bodyIndex * 3 + 2] += rfz;
        scene.bodyTorques[bodyIndex * 3] += ry * rfz - rz * rfy;
        scene.bodyTorques[bodyIndex * 3 + 1] += rz * rfx - rx * rfz;
        scene.bodyTorques[bodyIndex * 3 + 2] += rx * rfy - ry * rfx;
      }
    }
  }
}

/**
 * Anti-tunneling DAT truncation of deformable vertex displacements against rigid primitive shapes,
 * mirroring `rigidDatTruncate.wgsl` identically (sphere, capsule, box SDFs + collisionGroup/Mask).
 */
export function applyRigidDatTruncationCpu(
  scene: CpuRigidScene,
  current: Float32Array,
  disp: Float32Array,
  fractions: Float32Array,
  pinned: Uint8Array,
  inactive: Uint8Array | undefined,
  vertCollisionFilter: Uint32Array | undefined,
  gamma: number,
): void {
  const numShapes = scene.shapes.length;
  if (numShapes === 0) return;
  const numVerts = current.length / 3;
  const shapeCols: { col: CpuAnalyticCollider; bodyGroup: number; bodyMask: number }[] = [];
  for (let sIdx = 0; sIdx < numShapes; sIdx++) {
    const sh = scene.shapes[sIdx];
    const b = sh.bodyIndex;
    const bPos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const bRot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    const shW = transformMul(bPos, bRot, sh.localPos, sh.localRot);
    let col: CpuAnalyticCollider;
    if (sh.type === SHAPE_TYPE_SPHERE) {
      col = {
        type: 'sphere', enabled: true, friction: sh.friction,
        p0: shW.pos, p1: [0, 0, 0], prevP0: shW.pos, prevP1: [0, 0, 0],
        quat: shW.rot, prevQuat: shW.rot, radius: sh.extents[0],
      };
    } else if (sh.type === SHAPE_TYPE_CAPSULE) {
      const hh = sh.extents[1];
      const aW = transformPoint(shW.pos, shW.rot, [0, -hh, 0]);
      const bW = transformPoint(shW.pos, shW.rot, [0, hh, 0]);
      col = {
        type: 'capsule', enabled: true, friction: sh.friction,
        p0: aW, p1: bW, prevP0: aW, prevP1: bW,
        quat: shW.rot, prevQuat: shW.rot, radius: sh.extents[0],
      };
    } else {
      col = {
        type: 'box', enabled: true, friction: sh.friction,
        p0: shW.pos, p1: [sh.extents[0], sh.extents[1], sh.extents[2]],
        prevP0: shW.pos, prevP1: [sh.extents[0], sh.extents[1], sh.extents[2]],
        quat: shW.rot, prevQuat: shW.rot, radius: 0,
      };
    }
    shapeCols.push({
      col,
      bodyGroup: scene.bodyCollisionGroup[b] ?? 0xffff,
      bodyMask: scene.bodyCollisionMask[b] ?? 0xffff,
    });
  }

  const minGap = 1e-5;
  for (let i = 0; i < numVerts; i++) {
    if (pinned[i] || (inactive && inactive[i] !== 0)) continue;
    const o = i * 3;
    const dx = disp[o], dy = disp[o + 1], dz = disp[o + 2];
    if (dx * dx + dy * dy + dz * dz <= 0.0) continue;

    const vFilt = vertCollisionFilter ? vertCollisionFilter[i] : 0xffffffff;
    const vGrp = vFilt & 0xffff;
    const vMsk = (vFilt >>> 16) & 0xffff;
    const cx = current[o], cy = current[o + 1], cz = current[o + 2];

    let tMin = fractions[i];
    for (let sIdx = 0; sIdx < shapeCols.length; sIdx++) {
      const { col, bodyGroup, bodyMask } = shapeCols[sIdx];
      if ((vGrp & bodyMask) === 0 || (bodyGroup & vMsk) === 0) continue;
      const sdf = evalAnalyticColliderSDF(col, cx, cy, cz);
      const s0 = sdf.gap - minGap;
      const dn = sdf.nx * dx + sdf.ny * dy + sdf.nz * dz;
      if (s0 > 0.0 && s0 + dn < 0.0) {
        const rawT = (s0 / (-dn)) * gamma;
        const t = rawT < 0.0 ? 0.0 : rawT > 1.0 ? 1.0 : rawT;
        if (t < tMin) tMin = t;
      }
    }
    fractions[i] = tMin;
  }
}

/**
 * Evaluate two-way particle-to-rigid-body attachments.
 */
export function accumulateAttachmentsCpu(
  scene: CpuRigidScene,
  xCand: Float32Array,
  xPrev: Float32Array,
  dt: number,
  particleGrad: Float32Array,
  vertexDisabled?: Uint8Array,
): void {
  const invDt = 1.0 / dt;
  for (let aIdx = 0; aIdx < scene.attachments.length; aIdx++) {
    const att = scene.attachments[aIdx];
    if (!att.enabled || !(att.stiffness > 0)) continue;
    const p = att.vertexIndex;
    if (vertexDisabled && vertexDisabled[p]) continue;
    const b = att.bodyIndex;
    const bPos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const bRot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    const bPosPrev: Vec3 = [scene.bodyPosPrev[b * 3], scene.bodyPosPrev[b * 3 + 1], scene.bodyPosPrev[b * 3 + 2]];
    const bRotPrev: Quat = [
      scene.bodyRotPrev[b * 4],
      scene.bodyRotPrev[b * 4 + 1],
      scene.bodyRotPrev[b * 4 + 2],
      scene.bodyRotPrev[b * 4 + 3],
    ];
    const anchor = transformPoint(bPos, bRot, att.localPoint);
    const anchorPrev = transformPoint(bPosPrev, bRotPrev, att.localPoint);
    const cx = xCand[p * 3] - anchor[0];
    const cy = xCand[p * 3 + 1] - anchor[1];
    const cz = xCand[p * 3 + 2] - anchor[2];
    const cxPrev = xPrev[p * 3] - anchorPrev[0];
    const cyPrev = xPrev[p * 3 + 1] - anchorPrev[1];
    const czPrev = xPrev[p * 3 + 2] - anchorPrev[2];
    const fx = -att.stiffness * cx - att.damping * (cx - cxPrev) * invDt;
    const fy = -att.stiffness * cy - att.damping * (cy - cyPrev) * invDt;
    const fz = -att.stiffness * cz - att.damping * (cz - czPrev) * invDt;

    particleGrad[p * 3] -= fx;
    particleGrad[p * 3 + 1] -= fy;
    particleGrad[p * 3 + 2] -= fz;

    if (!scene.bodyKinematic[b]) {
      const comW = transformPoint(bPos, bRot, [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]]);
      const lever = sub3(anchor, comW);
      const tau = cross3(lever, [-fx, -fy, -fz]);
      scene.bodyForces[b * 3] -= fx;
      scene.bodyForces[b * 3 + 1] -= fy;
      scene.bodyForces[b * 3 + 2] -= fz;
      scene.bodyTorques[b * 3] += tau[0];
      scene.bodyTorques[b * 3 + 1] += tau[1];
      scene.bodyTorques[b * 3 + 2] += tau[2];
    }
  }
}

// ── Full Rigid Substep (Predict, Iterate, Finalize) ─────────────────────────

export function beginRigidSubstepCpu(
  scene: CpuRigidScene,
  gravity: Vec3,
  dt: number,
  initMode: 'adaptive' | 'inertial' | 'gravity',
): void {
  const B = scene.numBodies;
  // Save step start poses for dynamic bodies (kinematic bodyPosPrev/bodyRotPrev are preserved
  // so coupling and finalize observe caller-driven setTransform() motion).
  for (let b = 0; b < B; b++) {
    if (scene.bodyKinematic[b]) continue;
    scene.bodyPosPrev[b * 3] = scene.bodyPos[b * 3];
    scene.bodyPosPrev[b * 3 + 1] = scene.bodyPos[b * 3 + 1];
    scene.bodyPosPrev[b * 3 + 2] = scene.bodyPos[b * 3 + 2];
    scene.bodyRotPrev[b * 4] = scene.bodyRot[b * 4];
    scene.bodyRotPrev[b * 4 + 1] = scene.bodyRot[b * 4 + 1];
    scene.bodyRotPrev[b * 4 + 2] = scene.bodyRot[b * 4 + 2];
    scene.bodyRotPrev[b * 4 + 3] = scene.bodyRot[b * 4 + 3];
  }

  for (let j = 0; j < scene.joints.length; j++) {
    const jt = scene.joints[j];
    if (jt.type !== JOINT_TYPE_REVOLUTE || !jt.enabled) continue;
    const pIdx = jt.parent;
    const cIdx = jt.child;
    const pRot: Quat =
      pIdx >= 0 ? [scene.bodyRot[pIdx * 4], scene.bodyRot[pIdx * 4 + 1], scene.bodyRot[pIdx * 4 + 2], scene.bodyRot[pIdx * 4 + 3]] : [0, 0, 0, 1];
    const cRot: Quat = [scene.bodyRot[cIdx * 4], scene.bodyRot[cIdx * 4 + 1], scene.bodyRot[cIdx * 4 + 2], scene.bodyRot[cIdx * 4 + 3]];
    const pRotRest: Quat =
      pIdx >= 0
        ? [scene.bodyRotRest[pIdx * 4], scene.bodyRotRest[pIdx * 4 + 1], scene.bodyRotRest[pIdx * 4 + 2], scene.bodyRotRest[pIdx * 4 + 3]]
        : [0, 0, 0, 1];
    const cRotRest: Quat = [
      scene.bodyRotRest[cIdx * 4],
      scene.bodyRotRest[cIdx * 4 + 1],
      scene.bodyRotRest[cIdx * 4 + 2],
      scene.bodyRotRest[cIdx * 4 + 3],
    ];
    const qWp = quatMul(pRot, jt.parentRot);
    const qWc = quatMul(cRot, jt.childRot);
    const qWpRest = quatMul(pRotRest, jt.parentRot);
    const qWcRest = quatMul(cRotRest, jt.childRot);
    const { kappa } = computeKappaAndJacobian(qWp, qWc, qWpRest, qWcRest);
    jt.anglePrev = unwrapHingeAngle(dot3(kappa, jt.axis) + jt.restAngle, jt.anglePrev);
  }

  for (let b = 0; b < B; b++) {
    const pos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const rot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    if (scene.bodyKinematic[b]) {
      scene.bodyInertiaPos[b * 3] = pos[0];
      scene.bodyInertiaPos[b * 3 + 1] = pos[1];
      scene.bodyInertiaPos[b * 3 + 2] = pos[2];
      scene.bodyInertiaRot[b * 4] = rot[0];
      scene.bodyInertiaRot[b * 4 + 1] = rot[1];
      scene.bodyInertiaRot[b * 4 + 2] = rot[2];
      scene.bodyInertiaRot[b * 4 + 3] = rot[3];
      continue;
    }
    const lv: Vec3 = [scene.bodyLinVel[b * 3], scene.bodyLinVel[b * 3 + 1], scene.bodyLinVel[b * 3 + 2]];
    const av: Vec3 = [scene.bodyAngVel[b * 3], scene.bodyAngVel[b * 3 + 1], scene.bodyAngVel[b * 3 + 2]];
    const ef: Vec3 = [scene.bodyExtForce[b * 3], scene.bodyExtForce[b * 3 + 1], scene.bodyExtForce[b * 3 + 2]];
    const et: Vec3 = [scene.bodyExtTorque[b * 3], scene.bodyExtTorque[b * 3 + 1], scene.bodyExtTorque[b * 3 + 2]];
    const com: Vec3 = [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]];
    const I = Array.from(scene.bodyInertia.subarray(b * 9, b * 9 + 9)) as Mat3;
    const invI = Array.from(scene.bodyInvInertia.subarray(b * 9, b * 9 + 9)) as Mat3;
    const invM = scene.bodyInvMass[b];

    // Full inertial target (always full gravity + external wrench)
    const target = integrateRigidBody(pos, rot, lv, av, ef, et, com, I, invM, invI, gravity, scene.bodyAngDamping[b], dt);
    scene.bodyInertiaPos[b * 3] = target.pos[0];
    scene.bodyInertiaPos[b * 3 + 1] = target.pos[1];
    scene.bodyInertiaPos[b * 3 + 2] = target.pos[2];
    scene.bodyInertiaRot[b * 4] = target.rot[0];
    scene.bodyInertiaRot[b * 4 + 1] = target.rot[1];
    scene.bodyInertiaRot[b * 4 + 2] = target.rot[2];
    scene.bodyInertiaRot[b * 4 + 3] = target.rot[3];

    // Initial iterate guess
    let guessPos = target.pos;
    let guessRot = target.rot;
    if (initMode === 'adaptive') {
      const s = scene.adaptiveScale[b];
      const g = integrateRigidBody(
        pos,
        rot,
        lv,
        av,
        ef,
        et,
        com,
        I,
        invM,
        invI,
        [gravity[0] * s, gravity[1] * s, gravity[2] * s],
        scene.bodyAngDamping[b],
        dt,
      );
      guessPos = g.pos;
      guessRot = g.rot;
    } else if (initMode === 'inertial') {
      const g = integrateRigidBody(pos, rot, lv, av, [0, 0, 0], [0, 0, 0], com, I, invM, invI, [0, 0, 0], scene.bodyAngDamping[b], dt);
      guessPos = g.pos;
      guessRot = g.rot;
    }
    scene.bodyPos[b * 3] = guessPos[0];
    scene.bodyPos[b * 3 + 1] = guessPos[1];
    scene.bodyPos[b * 3 + 2] = guessPos[2];
    scene.bodyRot[b * 4] = guessRot[0];
    scene.bodyRot[b * 4 + 1] = guessRot[1];
    scene.bodyRot[b * 4 + 2] = guessRot[2];
    scene.bodyRot[b * 4 + 3] = guessRot[3];
  }
}

export function evalRigidBaseForcesCpu(
  scene: CpuRigidScene,
  planes: readonly CpuAnalyticCollider[],
  dt: number,
  frictionEps: number,
): void {
  const B = scene.numBodies;
  for (let b = 0; b < B; b++) {
    if (scene.bodyKinematic[b]) {
      scene.bodyForces[b * 3] = 0;
      scene.bodyForces[b * 3 + 1] = 0;
      scene.bodyForces[b * 3 + 2] = 0;
      scene.bodyTorques[b * 3] = 0;
      scene.bodyTorques[b * 3 + 1] = 0;
      scene.bodyTorques[b * 3 + 2] = 0;
      continue;
    }
    const I = Array.from(scene.bodyInertia.subarray(b * 9, b * 9 + 9)) as Mat3;
    const { force, torque } = evalBodyInertiaForce(
      [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]],
      [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]],
      [scene.bodyInertiaPos[b * 3], scene.bodyInertiaPos[b * 3 + 1], scene.bodyInertiaPos[b * 3 + 2]],
      [
        scene.bodyInertiaRot[b * 4],
        scene.bodyInertiaRot[b * 4 + 1],
        scene.bodyInertiaRot[b * 4 + 2],
        scene.bodyInertiaRot[b * 4 + 3],
      ],
      scene.bodyMass[b],
      scene.bodyInvMass[b],
      I,
      [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]],
      dt,
    );
    scene.bodyForces[b * 3] = force[0];
    scene.bodyForces[b * 3 + 1] = force[1];
    scene.bodyForces[b * 3 + 2] = force[2];
    scene.bodyTorques[b * 3] = torque[0];
    scene.bodyTorques[b * 3 + 1] = torque[1];
    scene.bodyTorques[b * 3 + 2] = torque[2];
  }

  for (let j = 0; j < scene.joints.length; j++) {
    accumulateJointForceCpu(
      scene.joints[j],
      scene.bodyPos,
      scene.bodyRot,
      scene.bodyPosPrev,
      scene.bodyRotPrev,
      scene.bodyPosRest,
      scene.bodyRotRest,
      scene.bodyCom,
      dt,
      scene.bodyForces,
      scene.bodyTorques,
    );
  }

  accumulateRigidPlaneContactsCpu(scene, planes, dt, frictionEps);
  if (scene.rigidContactEnabled && scene.activeContacts.length > 0) {
    accumulateRigidContactsCpu(scene, scene.activeContacts, planes, dt, frictionEps);
  }
}

export function iterateRigidOptimizerCpu(
  scene: CpuRigidScene,
  weights: ParsedNedoWeights,
  isFirstIterOfStep: boolean,
): void {
  const B = scene.numBodies;
  if (isFirstIterOfStep) {
    if (scene.historyAtStepStart === 'clear' || scene.historyAtStepStart === 'keep_scale') {
      scene.history.lastGradient.fill(0);
      scene.history.lastUpdate.fill(0);
      scene.history.older.fill(0);
    }
    if (scene.historyAtStepStart === 'clear' || scene.historyAtStepStart === 'reset_scale') {
      scene.history.logScale.set(scene.history.initialLogScale);
    }
    clampRigidLogScaleCarry(scene.history, scene.scaleCarryRatio);
  }

  // Mask kinematic forces
  for (let b = 0; b < B; b++) {
    if (scene.bodyKinematic[b]) {
      scene.bodyForces[b * 3] = 0;
      scene.bodyForces[b * 3 + 1] = 0;
      scene.bodyForces[b * 3 + 2] = 0;
      scene.bodyTorques[b * 3] = 0;
      scene.bodyTorques[b * 3 + 1] = 0;
      scene.bodyTorques[b * 3 + 2] = 0;
    }
  }

  transportRigidHistory(B, scene.bodyRot, scene.history);

  // Transform (-force, -torque) into body frame
  for (let b = 0; b < B; b++) {
    if (scene.bodyKinematic[b]) {
      for (let c = 0; c < 6; c++) scene.gradBodyFrame[b * 6 + c] = 0;
      continue;
    }
    const q: Quat = [
      scene.history.rotation[b * 4],
      scene.history.rotation[b * 4 + 1],
      scene.history.rotation[b * 4 + 2],
      scene.history.rotation[b * 4 + 3],
    ];
    const gt = quatRotateInv(q, [scene.bodyForces[b * 3], scene.bodyForces[b * 3 + 1], scene.bodyForces[b * 3 + 2]]);
    const gr = quatRotateInv(q, [scene.bodyTorques[b * 3], scene.bodyTorques[b * 3 + 1], scene.bodyTorques[b * 3 + 2]]);
    scene.gradBodyFrame[b * 6] = -gt[0];
    scene.gradBodyFrame[b * 6 + 1] = -gt[1];
    scene.gradBodyFrame[b * 6 + 2] = -gt[2];
    scene.gradBodyFrame[b * 6 + 3] = -gr[0];
    scene.gradBodyFrame[b * 6 + 4] = -gr[1];
    scene.gradBodyFrame[b * 6 + 5] = -gr[2];
  }

  const { features } = buildRigidFeaturesFromGradients(
    B,
    scene.numObjects,
    scene.bodyObject,
    scene.bodyKinematic,
    scene.gradBodyFrame,
    scene.history.lastGradient,
    scene.history.lastUpdate,
    scene.history.older,
    scene.history.historyWindow,
  );

  const { direction, newLogScale } = runRigidNnForward(
    weights,
    scene.graph,
    scene.numGroups,
    scene.bodyGroup,
    features,
    scene.history.logScale,
  );

  const { keptDirection, proposedWorld } = evaluateRigidWorldUpdate(
    B,
    scene.history.rotation,
    scene.bodyKinematic,
    scene.bodyGroup,
    direction,
    newLogScale,
  );

  // Filter non-finite rows & apply body pose updates
  for (let b = 0; b < B; b++) {
    if (scene.bodyKinematic[b]) continue;
    let finite = true;
    for (let c = 0; c < 6; c++) {
      if (!Number.isFinite(proposedWorld[b * 6 + c])) {
        finite = false;
        break;
      }
    }
    if (!finite) continue;
    const upd = applyRigidBodyUpdate(
      [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]],
      [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]],
      [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]],
      [proposedWorld[b * 6], proposedWorld[b * 6 + 1], proposedWorld[b * 6 + 2]],
      [proposedWorld[b * 6 + 3], proposedWorld[b * 6 + 4], proposedWorld[b * 6 + 5]],
    );
    scene.bodyPos[b * 3] = upd.pos[0];
    scene.bodyPos[b * 3 + 1] = upd.pos[1];
    scene.bodyPos[b * 3 + 2] = upd.pos[2];
    scene.bodyRot[b * 4] = upd.rot[0];
    scene.bodyRot[b * 4 + 1] = upd.rot[1];
    scene.bodyRot[b * 4 + 2] = upd.rot[2];
    scene.bodyRot[b * 4 + 3] = upd.rot[3];
  }

  storeRigidHistory(
    B,
    scene.numGroups,
    scene.bodyGroup,
    scene.gradBodyFrame,
    keptDirection,
    proposedWorld,
    newLogScale,
    scene.history,
  );
}

export function finalizeRigidSubstepCpu(
  scene: CpuRigidScene,
  gravity: Vec3,
  dt: number,
): void {
  const B = scene.numBodies;
  const gg = dot3(gravity, gravity);
  const invDt = 1.0 / dt;

  for (let b = 0; b < B; b++) {
    const pos: Vec3 = [scene.bodyPos[b * 3], scene.bodyPos[b * 3 + 1], scene.bodyPos[b * 3 + 2]];
    const rot: Quat = [scene.bodyRot[b * 4], scene.bodyRot[b * 4 + 1], scene.bodyRot[b * 4 + 2], scene.bodyRot[b * 4 + 3]];
    const posPrev: Vec3 = [scene.bodyPosPrev[b * 3], scene.bodyPosPrev[b * 3 + 1], scene.bodyPosPrev[b * 3 + 2]];
    const rotPrev: Quat = [
      scene.bodyRotPrev[b * 4],
      scene.bodyRotPrev[b * 4 + 1],
      scene.bodyRotPrev[b * 4 + 2],
      scene.bodyRotPrev[b * 4 + 3],
    ];
    const com: Vec3 = [scene.bodyCom[b * 3], scene.bodyCom[b * 3 + 1], scene.bodyCom[b * 3 + 2]];
    const comCur = transformPoint(pos, rot, com);
    const comPrev = transformPoint(posPrev, rotPrev, com);
    const vNew = scale3(sub3(comCur, comPrev), invDt);

    if (!scene.bodyKinematic[b] && gg > 0) {
      const ax = (vNew[0] - scene.bodyLinVel[b * 3]) * invDt;
      const ay = (vNew[1] - scene.bodyLinVel[b * 3 + 1]) * invDt;
      const az = (vNew[2] - scene.bodyLinVel[b * 3 + 2]) * invDt;
      const proj = (ax * gravity[0] + ay * gravity[1] + az * gravity[2]) / gg;
      scene.adaptiveScale[b] = Math.max(0.0, Math.min(1.0, proj));
    } else if (scene.bodyKinematic[b]) {
      scene.adaptiveScale[b] = 0.0;
    }

    const omega = quatVelocity(rot, rotPrev, dt);
    scene.bodyLinVel[b * 3] = vNew[0];
    scene.bodyLinVel[b * 3 + 1] = vNew[1];
    scene.bodyLinVel[b * 3 + 2] = vNew[2];
    scene.bodyAngVel[b * 3] = omega[0];
    scene.bodyAngVel[b * 3 + 1] = omega[1];
    scene.bodyAngVel[b * 3 + 2] = omega[2];
    scene.bodyPosPrev[b * 3] = pos[0];
    scene.bodyPosPrev[b * 3 + 1] = pos[1];
    scene.bodyPosPrev[b * 3 + 2] = pos[2];
    scene.bodyRotPrev[b * 4] = rot[0];
    scene.bodyRotPrev[b * 4 + 1] = rot[1];
    scene.bodyRotPrev[b * 4 + 2] = rot[2];
    scene.bodyRotPrev[b * 4 + 3] = rot[3];
  }
}

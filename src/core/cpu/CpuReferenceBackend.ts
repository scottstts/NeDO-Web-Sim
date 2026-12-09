/**
 * Exact TypeScript CPU Reference Solver for deterministic Node.js CI parity tests
 * and small-mesh (< 200 vertex) verification without WebGPU.
 */

import type { ParsedNedoWeights } from '../weights.ts';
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

  const colliderClip = (
    vid: number,
    cx: number, cy: number, cz: number,
    dx: number, dy: number, dz: number,
  ): number => {
    if (state.colliders.length === 0) return 1.0;
    let tMin = 1.0;
    const minGap = 1e-5;
    for (let cIdx = 0; cIdx < state.colliders.length; cIdx++) {
      const col = state.colliders[cIdx];
      if (!col.enabled) continue;
      if (!colliderFilterMatches(vid, col)) continue;
      const sdf = evalAnalyticColliderSDF(col, cx, cy, cz);
      const s0 = sdf.gap - minGap;
      const dn = sdf.nx * dx + sdf.ny * dy + sdf.nz * dz;
      if (s0 > 0 && s0 + dn < 0) {
        const t = Math.max(0, Math.min(1, (s0 / -dn) * datGamma));
        if (t < tMin) tMin = t;
      }
    }
    return tMin;
  };

  // 1. Predict inertial & adaptive initial candidate
  const inertial = new Float32Array(N * 3);
  const target = new Float32Array(N * 3);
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

  const candidate = new Float32Array(datEnabled ? state.positions : target);
  if (hasSurface && (!state.contactSnapshot || !datEnabled || !exactRefresh)) {
    refreshSnapshot(candidate);
  }
  if (datEnabled) {
    const predictSweeps = hasSurface && exactRefresh ? 3 : 1;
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
        colliderClip,
        tetGuard,
      );
      if (hasSurface && exactRefresh && needsRef) {
        refreshSnapshot(candidate);
      } else {
        break;
      }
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
      );
      accumulateAttachmentsCpu(rigid!.scene, candidate, state.positions, dt, grad);
    }

    if (runDef) {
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
        colliderClip,
        tetGuard,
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

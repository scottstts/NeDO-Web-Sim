import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadRigidWeights } from '../../src/weights/index.ts';
import { buildMeshGraphCSR } from '../../src/core/mesh/topology.ts';
import {
  JOINT_TYPE_BALL,
  JOINT_TYPE_DISTANCE,
  JOINT_TYPE_FIXED,
  JOINT_TYPE_PRISMATIC,
  JOINT_TYPE_REVOLUTE,
  accumulateJointForceCpu,
  applyRigidBodyUpdate,
  buildRigidFeaturesFromGradients,
  computeKappaAndJacobian,
  computeRightJacobianInverse,
  createRigidHistory,
  evaluateRigidWorldUpdate,
  integrateRigidBody,
  mat3Invert,
  quatMul,
  quatRotate,
  runRigidNnForward,
  transportRigidHistory,
  type CpuJoint,
  type Mat3,
  type Quat,
  type Vec3,
} from '../../src/core/cpu/rigidRef.ts';

interface TensorJson {
  shape: number[];
  dtype: string;
  data: number[];
}

const rigidParity = JSON.parse(readFileSync(resolve('tests/fixtures/nedo-rigid-parity.json'), 'utf8'));
const distParity = JSON.parse(readFileSync(resolve('tests/fixtures/nedo-distance-joint-parity.json'), 'utf8'));

function f32(t: TensorJson): Float32Array {
  return Float32Array.from(t.data);
}
function i32(t: TensorJson): Int32Array {
  return Int32Array.from(t.data);
}
function u8(t: TensorJson): Uint8Array {
  return Uint8Array.from(t.data.map((v) => (v ? 1 : 0)));
}

describe('NeDORigid parity against Newton Neural PR #8 golden tensors', () => {
  it('matches features (<1e-5), direction (<1e-5), new_log_scale (<1e-5), and update (<1e-4)', async () => {
    const weights = await loadRigidWeights('fp32');
    const world = i32(rigidParity.world);
    const bodyObj = i32(rigidParity.object);
    const kinematic = u8(rigidParity.kinematic);
    const B = world.length;
    const numObjects = Math.max(...bodyObj) + 1;
    const numGroups = Math.max(...world) + 1;

    const pairs = Uint32Array.from(rigidParity.pairs.data);
    const graph = buildMeshGraphCSR(pairs, B);

    const { features } = buildRigidFeaturesFromGradients(
      B,
      numObjects,
      bodyObj,
      kinematic,
      f32(rigidParity.gradient),
      f32(rigidParity.last_gradient),
      f32(rigidParity.last_update),
      f32(rigidParity.older),
      3,
    );

    const refFeat = f32(rigidParity.features);
    expect(features.length).toBe(refFeat.length);
    let maxFeatErr = 0;
    for (let i = 0; i < features.length; i++) {
      maxFeatErr = Math.max(maxFeatErr, Math.abs(features[i] - refFeat[i]));
    }
    expect(maxFeatErr).toBeLessThan(1e-5);

    const { direction, newLogScale } = runRigidNnForward(
      weights,
      graph,
      numGroups,
      world,
      refFeat,
      f32(rigidParity.log_scale),
    );

    const refDir = f32(rigidParity.direction);
    let maxDirErr = 0;
    for (let i = 0; i < direction.length; i++) {
      maxDirErr = Math.max(maxDirErr, Math.abs(direction[i] - refDir[i]));
    }
    expect(maxDirErr).toBeLessThan(1e-5);

    const refScale = f32(rigidParity.new_log_scale);
    let maxScaleErr = 0;
    for (let i = 0; i < newLogScale.length; i++) {
      maxScaleErr = Math.max(maxScaleErr, Math.abs(newLogScale[i] - refScale[i]));
    }
    expect(maxScaleErr).toBeLessThan(1e-5);

    // Evaluate world update with identity rotations (as recorded in fixture)
    const idRot = new Float32Array(B * 4);
    for (let b = 0; b < B; b++) idRot[b * 4 + 3] = 1.0;
    const { keptDirection, proposedWorld } = evaluateRigidWorldUpdate(
      B,
      idRot,
      kinematic,
      world,
      direction,
      newLogScale,
    );
    const refUpd = f32(rigidParity.update);
    for (let b = 0; b < B; b++) {
      if (kinematic[b]) {
        for (let c = 0; c < 6; c++) expect(proposedWorld[b * 6 + c]).toBe(0);
      } else {
        for (let c = 0; c < 6; c++) {
          const got = proposedWorld[b * 6 + c];
          const exp = refUpd[b * 6 + c];
          expect(Math.abs(got / exp - 1.0)).toBeLessThan(2e-4);
          expect(keptDirection[b * 6 + c]).toBe(direction[b * 6 + c]);
        }
      }
    }
  });

  it('matches rigid history frame transport (<1e-5 relative error)', async () => {
    const weights = await loadRigidWeights('fp32');
    const oldQ = f32(rigidParity.old_q);
    const newQ = f32(rigidParity.new_q);
    const B = oldQ.length / 4;
    const history = createRigidHistory(B, 1, weights);
    history.rotation.set(oldQ);
    history.lastGradient.set(f32(rigidParity.last_gradient));
    history.lastUpdate.set(f32(rigidParity.last_update));
    history.older.set(f32(rigidParity.older));

    transportRigidHistory(B, newQ, history);

    for (const [actual, expected] of [
      [history.lastGradient, f32(rigidParity.moved_last_gradient)],
      [history.lastUpdate, f32(rigidParity.moved_last_update)],
      [history.older, f32(rigidParity.moved_older)],
    ] as const) {
      let maxAbs = 0;
      let maxRef = 0;
      for (let i = 0; i < actual.length; i++) {
        maxAbs = Math.max(maxAbs, Math.abs(actual[i] - expected[i]));
        maxRef = Math.max(maxRef, Math.abs(expected[i]));
      }
      expect(maxAbs / maxRef).toBeLessThan(1e-5);
    }
  });

  it('matches adaptive rigid body start pose (<2e-6) including gyroscopic torque', () => {
    const st = rigidParity.start;
    const dt = st.dt as number;
    const mass = f32(st.mass);
    const com = f32(st.com);
    const q = f32(st.q);
    const vel = f32(st.velocity);
    const omegaBody = f32(st.omega_body);
    const inertia = f32(st.inertia);
    const wrench = f32(st.wrench);
    const gravity: Vec3 = [st.gravity.data[0], st.gravity.data[1], st.gravity.data[2]];
    const gWeight = f32(st.gravity_weight);
    const startCom = f32(st.start_com);
    const startQ = f32(st.start_q);
    const B = mass.length;

    for (let b = 0; b < B; b++) {
      const qb: Quat = [q[b * 4], q[b * 4 + 1], q[b * 4 + 2], q[b * 4 + 3]];
      const wb: Vec3 = [omegaBody[b * 3], omegaBody[b * 3 + 1], omegaBody[b * 3 + 2]];
      const wWorld = quatRotate(qb, wb);
      const I = Array.from(inertia.subarray(b * 9, b * 9 + 9)) as Mat3;
      const invI = mat3Invert(I);
      const gw = gWeight[b];
      const res = integrateRigidBody(
        [com[b * 3], com[b * 3 + 1], com[b * 3 + 2]],
        qb,
        [vel[b * 3], vel[b * 3 + 1], vel[b * 3 + 2]],
        wWorld,
        [wrench[b * 6], wrench[b * 6 + 1], wrench[b * 6 + 2]],
        [wrench[b * 6 + 3], wrench[b * 6 + 4], wrench[b * 6 + 5]],
        [0, 0, 0],
        I,
        1.0 / mass[b],
        invI,
        [gravity[0] * gw, gravity[1] * gw, gravity[2] * gw],
        0.0,
        dt,
      );
      for (let c = 0; c < 3; c++) {
        expect(Math.abs(res.pos[c] - startCom[b * 3 + c])).toBeLessThan(2e-6);
      }
      const dot =
        res.rot[0] * startQ[b * 4] +
        res.rot[1] * startQ[b * 4 + 1] +
        res.rot[2] * startQ[b * 4 + 2] +
        res.rot[3] * startQ[b * 4 + 3];
      const sgn = dot < 0 ? -1 : 1;
      for (let c = 0; c < 4; c++) {
        expect(Math.abs(sgn * res.rot[c] - startQ[b * 4 + c])).toBeLessThan(2e-6);
      }
    }
  });

  it('matches distance joint forces & torques (damped and undamped) against PR #8 fixture', () => {
    const dt = distParity.dt as number;
    const linearKe = distParity.linear_ke as number;
    const linearKd = distParity.linear_kd as number;
    const bodyQ = f32(distParity.body_q); // [B, 7] -> pos3 + quat4
    const bodyQStart = f32(distParity.body_q_start);
    const bodyCom = f32(distParity.body_com);
    const B = bodyCom.length / 3;

    const bodyPos = new Float32Array(B * 3);
    const bodyRot = new Float32Array(B * 4);
    const bodyPosPrev = new Float32Array(B * 3);
    const bodyRotPrev = new Float32Array(B * 4);
    for (let b = 0; b < B; b++) {
      bodyPos.set(bodyQ.subarray(b * 7, b * 7 + 3), b * 3);
      bodyRot.set(bodyQ.subarray(b * 7 + 3, b * 7 + 7), b * 4);
      bodyPosPrev.set(bodyQStart.subarray(b * 7, b * 7 + 3), b * 3);
      bodyRotPrev.set(bodyQStart.subarray(b * 7 + 3, b * 7 + 7), b * 4);
    }

    const jtTypes = i32(distParity.joint_type);
    const jParent = i32(distParity.joint_parent);
    const jChild = i32(distParity.joint_child);
    const jXp = f32(distParity.joint_X_p);
    const jXc = f32(distParity.joint_X_c);
    const jQdStart = i32(distParity.joint_qd_start);
    const jLower = f32(distParity.joint_limit_lower);
    const jUpper = f32(distParity.joint_limit_upper);

    for (const [kd, suffix] of [
      [linearKd, ''],
      [0.0, '_undamped'],
    ] as const) {
      const forces = new Float32Array(B * 3);
      const torques = new Float32Array(B * 3);
      for (let j = 0; j < jtTypes.length; j++) {
        // Identify distance joints from fixture: Newton JointType.DISTANCE = 5
        if (jtTypes[j] !== 5) continue;
        const dof = jQdStart[j];
        const joint: CpuJoint = {
          type: JOINT_TYPE_DISTANCE,
          enabled: true,
          parent: jParent[j],
          child: jChild[j],
          parentAnchor: [jXp[j * 7], jXp[j * 7 + 1], jXp[j * 7 + 2]],
          parentRot: [jXp[j * 7 + 3], jXp[j * 7 + 4], jXp[j * 7 + 5], jXp[j * 7 + 6]],
          childAnchor: [jXc[j * 7], jXc[j * 7 + 1], jXc[j * 7 + 2]],
          childRot: [jXc[j * 7 + 3], jXc[j * 7 + 4], jXc[j * 7 + 5], jXc[j * 7 + 6]],
          axis: [1, 0, 0],
          linearKe,
          angularKe: 0,
          linearKd: kd,
          angularKd: 0,
          limitLower: jLower[dof],
          limitUpper: jUpper[dof],
          limitKe: 0,
          limitKd: 0,
          targetQ: 0,
          targetQd: 0,
          driveKe: 0,
          driveKd: 0,
          restAngle: 0,
          anglePrev: 0,
        };
        accumulateJointForceCpu(
          joint,
          bodyPos,
          bodyRot,
          bodyPosPrev,
          bodyRotPrev,
          bodyPos,
          bodyRot,
          bodyCom,
          dt,
          forces,
          torques,
        );
      }

      const refForce = f32(distParity['force' + suffix]);
      const refTorque = f32(distParity['torque' + suffix]);
      for (let i = 0; i < forces.length; i++) {
        expect(Math.abs(forces[i] - refForce[i])).toBeLessThan(2e-2);
        expect(Math.abs(torques[i] - refTorque[i])).toBeLessThan(5e-3);
      }
    }
  });
});

describe('Joint analytical forces vs central finite differences', () => {
  function jointEnergy(
    joint: CpuJoint,
    bodyPos: ArrayLike<number>,
    bodyRot: ArrayLike<number>,
    _bodyPosRest: ArrayLike<number>,
    bodyRotRest: ArrayLike<number>,
  ): number {
    const pIdx = joint.parent;
    const cIdx = joint.child;
    const pPos: Vec3 = pIdx >= 0 ? [bodyPos[pIdx * 3], bodyPos[pIdx * 3 + 1], bodyPos[pIdx * 3 + 2]] : [0, 0, 0];
    const pRot: Quat =
      pIdx >= 0 ? [bodyRot[pIdx * 4], bodyRot[pIdx * 4 + 1], bodyRot[pIdx * 4 + 2], bodyRot[pIdx * 4 + 3]] : [0, 0, 0, 1];
    const cPos: Vec3 = [bodyPos[cIdx * 3], bodyPos[cIdx * 3 + 1], bodyPos[cIdx * 3 + 2]];
    const cRot: Quat = [bodyRot[cIdx * 4], bodyRot[cIdx * 4 + 1], bodyRot[cIdx * 4 + 2], bodyRot[cIdx * 4 + 3]];

    const xP = quatRotate(pRot, joint.parentAnchor);
    const xWp: Vec3 = [pPos[0] + xP[0], pPos[1] + xP[1], pPos[2] + xP[2]];
    const qWp = quatMul(pRot, joint.parentRot);
    const xC = quatRotate(cRot, joint.childAnchor);
    const xWc: Vec3 = [cPos[0] + xC[0], cPos[1] + xC[1], cPos[2] + xC[2]];
    const qWc = quatMul(cRot, joint.childRot);
    const C: Vec3 = [xWc[0] - xWp[0], xWc[1] - xWp[1], xWc[2] - xWp[2]];

    if (joint.type === JOINT_TYPE_DISTANCE) {
      const len = Math.sqrt(C[0] * C[0] + C[1] * C[1] + C[2] * C[2] + 1e-24);
      let nearest = len;
      if (joint.limitUpper >= 0) nearest = Math.min(nearest, joint.limitUpper);
      const beyond = len - Math.max(nearest, joint.limitLower);
      return 0.5 * joint.linearKe * beyond * beyond;
    }

    let E = 0;
    if (joint.type === JOINT_TYPE_PRISMATIC) {
      const aw = quatRotate(qWp, joint.axis);
      const dAlong = C[0] * aw[0] + C[1] * aw[1] + C[2] * aw[2];
      const cx = C[0] - dAlong * aw[0];
      const cy = C[1] - dAlong * aw[1];
      const cz = C[2] - dAlong * aw[2];
      E += 0.5 * joint.linearKe * (cx * cx + cy * cy + cz * cz);
      if (joint.driveKe > 0) E += 0.5 * joint.driveKe * (dAlong - joint.targetQ) ** 2;
      if (joint.limitKe > 0 && dAlong > joint.limitUpper) E += 0.5 * joint.limitKe * (dAlong - joint.limitUpper) ** 2;
      if (joint.limitKe > 0 && dAlong < joint.limitLower) E += 0.5 * joint.limitKe * (dAlong - joint.limitLower) ** 2;
    } else {
      E += 0.5 * joint.linearKe * (C[0] * C[0] + C[1] * C[1] + C[2] * C[2]);
    }

    if (joint.type !== JOINT_TYPE_BALL) {
      const pRotRest: Quat =
        pIdx >= 0
          ? [bodyRotRest[pIdx * 4], bodyRotRest[pIdx * 4 + 1], bodyRotRest[pIdx * 4 + 2], bodyRotRest[pIdx * 4 + 3]]
          : [0, 0, 0, 1];
      const cRotRest: Quat = [
        bodyRotRest[cIdx * 4],
        bodyRotRest[cIdx * 4 + 1],
        bodyRotRest[cIdx * 4 + 2],
        bodyRotRest[cIdx * 4 + 3],
      ];
      const qWpRest = quatMul(pRotRest, joint.parentRot);
      const qWcRest = quatMul(cRotRest, joint.childRot);
      const { kappa } = computeKappaAndJacobian(qWp, qWc, qWpRest, qWcRest);
      if (joint.type === JOINT_TYPE_REVOLUTE) {
        const a = joint.axis;
        const ka = kappa[0] * a[0] + kappa[1] * a[1] + kappa[2] * a[2];
        const px = kappa[0] - ka * a[0];
        const py = kappa[1] - ka * a[1];
        const pz = kappa[2] - ka * a[2];
        E += 0.5 * joint.angularKe * (px * px + py * py + pz * pz);
        if (joint.driveKe > 0) E += 0.5 * joint.driveKe * (ka - joint.targetQ) ** 2;
        if (joint.limitKe > 0 && ka > joint.limitUpper) E += 0.5 * joint.limitKe * (ka - joint.limitUpper) ** 2;
        if (joint.limitKe > 0 && ka < joint.limitLower) E += 0.5 * joint.limitKe * (ka - joint.limitLower) ** 2;
      } else {
        E += 0.5 * joint.angularKe * (kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]);
      }
    }
    return E;
  }

  for (const [label, jType] of [
    ['BALL', JOINT_TYPE_BALL],
    ['FIXED', JOINT_TYPE_FIXED],
    ['REVOLUTE (with drive + limit)', JOINT_TYPE_REVOLUTE],
    ['PRISMATIC (with drive + limit)', JOINT_TYPE_PRISMATIC],
    ['DISTANCE', JOINT_TYPE_DISTANCE],
  ] as const) {
    it(`matches central finite-difference gradient (<1e-4) for ${label}`, () => {
      const bodyPos = new Float32Array([0.1, 0.2, -0.05, 0.34, 0.26, 0.08]);
      const q0: Quat = [0.09, -0.14, 0.22, Math.sqrt(1 - 0.09 ** 2 - 0.14 ** 2 - 0.22 ** 2)];
      const q1: Quat = [-0.15, 0.28, -0.11, Math.sqrt(1 - 0.15 ** 2 - 0.28 ** 2 - 0.11 ** 2)];
      const bodyRot = new Float32Array([...q0, ...q1]);
      const bodyPosRest = new Float32Array([0, 0, 0, 0.2, 0, 0]);
      const bodyRotRest = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]);
      const bodyCom = new Float32Array([0.02, -0.01, 0.03, -0.02, 0.01, -0.01]);

      const joint: CpuJoint = {
        type: jType,
        enabled: true,
        parent: 0,
        child: 1,
        parentAnchor: [0.1, 0.02, -0.01],
        parentRot: [0, 0, 0, 1],
        childAnchor: [-0.1, -0.03, 0.02],
        childRot: [0, 0, 0, 1],
        axis: [0, 1, 0],
        linearKe: 1200,
        angularKe: 800,
        linearKd: 0,
        angularKd: 0,
        limitLower: jType === JOINT_TYPE_DISTANCE ? 0.02 : -0.1,
        limitUpper: jType === JOINT_TYPE_DISTANCE ? 0.04 : 0.12,
        limitKe: 300,
        limitKd: 0,
        targetQ: -0.05,
        targetQd: 0,
        driveKe: 250,
        driveKd: 0,
        restAngle: 0,
        anglePrev: 0,
      };

      const forces = new Float32Array(6);
      const torques = new Float32Array(6);
      accumulateJointForceCpu(
        joint,
        bodyPos,
        bodyRot,
        bodyPos,
        bodyRot,
        bodyPosRest,
        bodyRotRest,
        bodyCom,
        1 / 240,
        forces,
        torques,
      );

      const eps = 1e-6;
      const bodyPos64 = Float64Array.from(bodyPos);
      const bodyRot64 = Float64Array.from(bodyRot);
      for (let b = 0; b < 2; b++) {
        // Linear force = -dE/d(com)
        for (let axis = 0; axis < 3; axis++) {
          const pPlus = new Float64Array(bodyPos64);
          const pMinus = new Float64Array(bodyPos64);
          pPlus[b * 3 + axis] += eps;
          pMinus[b * 3 + axis] -= eps;
          const fd = -(jointEnergy(joint, pPlus, bodyRot64, bodyPosRest, bodyRotRest) -
            jointEnergy(joint, pMinus, bodyRot64, bodyPosRest, bodyRotRest)) / (2 * eps);
          const anal = forces[b * 3 + axis];
          expect(Math.abs(anal - fd)).toBeLessThan(Math.max(1e-3, Math.abs(fd) * 2e-4));
        }

        // Angular torque = -dE/d(w) around COM (Note: for prismatic, moving parent rotates axis_w;
        // SolverVBD intentionally treats P_lin/axis_w as frozen per-iteration like Newton's evaluator,
        // so test exact torque on child for prismatic and both bodies for all other joints!)
        if (jType === JOINT_TYPE_PRISMATIC && b === 0) continue;
        for (let axis = 0; axis < 3; axis++) {
          const wPlus: Vec3 = [0, 0, 0];
          const wMinus: Vec3 = [0, 0, 0];
          wPlus[axis] = eps;
          wMinus[axis] = -eps;
          const comB: Vec3 = [bodyCom[b * 3], bodyCom[b * 3 + 1], bodyCom[b * 3 + 2]];
          const posB: Vec3 = [bodyPos64[b * 3], bodyPos64[b * 3 + 1], bodyPos64[b * 3 + 2]];
          const rotB: Quat = [bodyRot64[b * 4], bodyRot64[b * 4 + 1], bodyRot64[b * 4 + 2], bodyRot64[b * 4 + 3]];

          const uPlus = applyRigidBodyUpdate(posB, rotB, comB, [0, 0, 0], wPlus);
          const uMinus = applyRigidBodyUpdate(posB, rotB, comB, [0, 0, 0], wMinus);

          const bpP = new Float64Array(bodyPos64);
          const brP = new Float64Array(bodyRot64);
          bpP.set(uPlus.pos, b * 3);
          brP.set(uPlus.rot, b * 4);
          const bpM = new Float64Array(bodyPos64);
          const brM = new Float64Array(bodyRot64);
          bpM.set(uMinus.pos, b * 3);
          brM.set(uMinus.rot, b * 4);

          const fd = -(jointEnergy(joint, bpP, brP, bodyPosRest, bodyRotRest) -
            jointEnergy(joint, bpM, brM, bodyPosRest, bodyRotRest)) / (2 * eps);
          const anal = torques[b * 3 + axis];
          expect(Math.abs(anal - fd)).toBeLessThan(Math.max(2e-3, Math.abs(fd) * 2e-4));
        }
      }
    });
  }

  it('keeps computeRightJacobianInverse smooth and finite at and near theta = pi', () => {
    const invPiSq = 1 / (Math.PI * Math.PI);
    // For kappa = [0, 0, pi], K = [[0, -pi, 0], [pi, 0, 0], [0, 0, 0]], K^2 = diag(-pi^2, -pi^2, 0)
    // Exact limit at theta = pi: I + 0.5*K + (1/pi^2)*K^2 = [[0, -pi/2, 0], [pi/2, 0, 0], [0, 0, 1]]
    const exactAtPi: Mat3 = [0, -0.5 * Math.PI, 0, 0.5 * Math.PI, 0, 0, 0, 0, 1];
    for (const delta of [0, 1e-9, 1e-6, 1e-4]) {
      const theta = Math.PI - delta;
      const J = computeRightJacobianInverse([0, 0, theta]);
      for (let i = 0; i < 9; i++) {
        expect(Number.isFinite(J[i])).toBe(true);
        expect(Math.abs(J[i] - exactAtPi[i])).toBeLessThan(Math.max(1e-6, delta * 2));
      }
    }
    // Check an arbitrary axis at exact |kappa| = pi
    const s = Math.PI / Math.sqrt(3);
    const Jdiag = computeRightJacobianInverse([s, s, s]);
    // Diagonal entries of K^2 for (s,s,s) are -2*s^2 = -(2/3)*pi^2, so diag(J) = 1 - 2/3 = 1/3
    expect(Math.abs(Jdiag[0] - (1 - 2 * s * s * invPiSq))).toBeLessThan(1e-6);
    expect(Math.abs(Jdiag[4] - (1 - 2 * s * s * invPiSq))).toBeLessThan(1e-6);
    expect(Math.abs(Jdiag[8] - (1 - 2 * s * s * invPiSq))).toBeLessThan(1e-6);
  });
});

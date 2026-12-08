// Plain-penalty joint force & torque evaluator for FIXED, BALL, REVOLUTE, PRISMATIC, DISTANCE joints.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct JointForceParams {
  dt: f32,
  invDt: f32,
  numJoints: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> jParams: JointForceParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyPoseRest: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> jointMeta: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> jointControl: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> bodyForceTorqueAtomic: array<atomic<u32>>;

const TWO_PI: f32 = 6.283185307179586;

fn atomicAddF32(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits = atomicLoad(&bodyForceTorqueAtomic[idx]);
  loop {
    let newBits = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&bodyForceTorqueAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addBodyWrench(bodyIdx: i32, f: vec3<f32>, tau: vec3<f32>) {
  if (bodyIdx < 0) { return; }
  let base = u32(bodyIdx) * 8u;
  atomicAddF32(base + 0u, f.x);
  atomicAddF32(base + 1u, f.y);
  atomicAddF32(base + 2u, f.z);
  atomicAddF32(base + 4u, tau.x);
  atomicAddF32(base + 5u, tau.y);
  atomicAddF32(base + 6u, tau.z);
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_to_rot_vec(qIn: vec4<f32>) -> vec3<f32> {
  let q = select(qIn, -qIn, qIn.w < 0.0);
  let vLen = length(q.xyz);
  if (vLen > 1e-12) {
    let angle = 2.0 * atan2(vLen, q.w);
    return (q.xyz / vLen) * angle;
  }
  return vec3<f32>(0.0);
}

fn quat_velocity(q: vec4<f32>, qPrev: vec4<f32>, invDt: f32) -> vec3<f32> {
  return quat_to_rot_vec(quat_mul(q, quat_conj(qPrev))) * invDt;
}

// Column-major mat3x3<f32> in WGSL: m[col][row], so m * v = m[0]*v.x + m[1]*v.y + m[2]*v.z
fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z;
  let wx = w * x; let wy = w * y; let wz = w * z;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
  );
}

fn skew_mat3(v: vec3<f32>) -> mat3x3<f32> {
  // Row 0: (0, -vz, vy), Row 1: (vz, 0, -vx), Row 2: (-vy, vx, 0)
  return mat3x3<f32>(
    vec3<f32>(0.0, v.z, -v.y),
    vec3<f32>(-v.z, 0.0, v.x),
    vec3<f32>(v.y, -v.x, 0.0),
  );
}

fn right_jac_inv(kappa: vec3<f32>) -> mat3x3<f32> {
  let theta = length(kappa);
  let K = skew_mat3(kappa);
  let K2 = K * K;
  var b = 1.0 / 12.0;
  if (theta >= 1e-4) {
    let halfTheta = 0.5 * theta;
    b = 1.0 / (theta * theta) - cos(halfTheta) / (2.0 * theta * sin(halfTheta));
  }
  let I = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
  return I + 0.5 * K + b * K2;
}

fn distance_beyond_range(len: f32, lower: f32, upper: f32) -> f32 {
  var nearest = len;
  if (upper >= 0.0) { nearest = min(nearest, upper); }
  return len - max(nearest, lower);
}

fn eval_scalar_drive_limit(
  q: f32,
  rate: f32,
  targetQ: f32,
  targetQd: f32,
  driveKe: f32,
  driveKd: f32,
  limitLower: f32,
  limitUpper: f32,
  limitKe: f32,
  limitKd: f32,
) -> f32 {
  var f = 0.0;
  if (driveKe > 0.0 || driveKd > 0.0) {
    f = f + driveKe * (q - targetQ) + driveKd * (rate - targetQd);
  }
  if (limitKe > 0.0) {
    if (limitLower > -1e20 && q < limitLower) {
      let limF = limitKe * (q - limitLower) + limitKd * rate;
      if (limF < 0.0) { f = f + limF; }
    } else if (limitUpper < 1e20 && q > limitUpper) {
      let limF = limitKe * (q - limitUpper) + limitKd * rate;
      if (limF > 0.0) { f = f + limF; }
    }
  }
  return f;
}

@compute @workgroup_size(64)
fn rigid_joint_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= jParams.numJoints) { return; }

  let m0 = jointMeta[j * 8u];
  let jType = bitcast<u32>(m0.x);
  let enabled = bitcast<u32>(m0.y);
  if (enabled == 0u) { return; }
  let pIdx = bitcast<i32>(m0.z);
  let cIdx = bitcast<i32>(m0.w);

  let m1 = jointMeta[j * 8u + 1u];
  let pAnchor = m1.xyz;
  let restAngle = m1.w;
  let pJointRot = jointMeta[j * 8u + 2u];
  let m3 = jointMeta[j * 8u + 3u];
  let cAnchor = m3.xyz;
  let linearKe = m3.w;
  let cJointRot = jointMeta[j * 8u + 4u];
  let m5 = jointMeta[j * 8u + 5u];
  let axis = m5.xyz;
  let angularKe = m5.w;
  let m6 = jointMeta[j * 8u + 6u];
  let linearKd = m6.x;
  let angularKd = m6.y;
  let limitLower = m6.z;
  let limitUpper = m6.w;
  let m7 = jointMeta[j * 8u + 7u];
  let limitKe = m7.x;
  let limitKd = m7.y;
  let driveKe = m7.z;
  let driveKd = m7.w;
  let ctrl = jointControl[j];

  var pPos = vec3<f32>(0.0);
  var pRot = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var pPosPrev = vec3<f32>(0.0);
  var pRotPrev = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var pCom = vec3<f32>(0.0);
  if (pIdx >= 0) {
    let pu = u32(pIdx);
    pPos = bodyPose[pu * 2u].xyz;
    pRot = bodyPose[pu * 2u + 1u];
    pPosPrev = bodyPosePrev[pu * 2u].xyz;
    pRotPrev = bodyPosePrev[pu * 2u + 1u];
    pCom = bodyMassProps[pu * 7u].xyz;
  }

  let cu = u32(cIdx);
  let cPos = bodyPose[cu * 2u].xyz;
  let cRot = bodyPose[cu * 2u + 1u];
  let cPosPrev = bodyPosePrev[cu * 2u].xyz;
  let cRotPrev = bodyPosePrev[cu * 2u + 1u];
  let cCom = bodyMassProps[cu * 7u].xyz;

  let xWp = pPos + quat_rot(pRot, pAnchor);
  let qWp = quat_mul(pRot, pJointRot);
  let xWc = cPos + quat_rot(cRot, cAnchor);
  let qWc = quat_mul(cRot, cJointRot);

  let xWpPrev = pPosPrev + quat_rot(pRotPrev, pAnchor);
  let qWpPrev = quat_mul(pRotPrev, pJointRot);
  let xWcPrev = cPosPrev + quat_rot(cRotPrev, cAnchor);
  let qWcPrev = quat_mul(cRotPrev, cJointRot);

  let comWp = select(vec3<f32>(0.0), pPos + quat_rot(pRot, pCom), pIdx >= 0);
  let comWc = cPos + quat_rot(cRot, cCom);
  let rP = xWp - comWp;
  let rC = xWc - comWc;

  // DISTANCE joint (type == 4)
  if (jType == 4u) {
    let offset = xWc - xWp;
    let len = sqrt(dot(offset, offset) + 1e-24);
    let beyond = distance_beyond_range(len, limitLower, limitUpper);
    if (beyond == 0.0) { return; }
    var load = linearKe * beyond;
    if (linearKd > 0.0) {
      let offPrev = xWcPrev - xWpPrev;
      let lenPrev = sqrt(dot(offPrev, offPrev) + 1e-24);
      load = load + (linearKd * jParams.invDt) * (beyond - distance_beyond_range(lenPrev, limitLower, limitUpper));
    }
    let fP = offset * (load / len);
    addBodyWrench(pIdx, fP, cross(rP, fP));
    addBodyWrench(cIdx, -fP, cross(rC, -fP));
    return;
  }

  let C = xWc - xWp;
  let dCdt = (C - (xWcPrev - xWpPrev)) * jParams.invDt;

  var fAttach = vec3<f32>(0.0);
  if (jType == 3u) {
    // PRISMATIC: project perpendicular to world axis
    let axisW = quat_rot(qWp, axis);
    let dAlong = dot(C, axisW);
    let cPerp = C - axisW * dAlong;
    if (linearKe > 0.0 || linearKd > 0.0) {
      fAttach = cPerp * linearKe;
      if (linearKd > 0.0) {
        let dPerp = dCdt - axisW * dot(dCdt, axisW);
        fAttach = fAttach + dPerp * linearKd;
      }
    }
    let ddDt = dot(dCdt, axisW);
    let fScalar = eval_scalar_drive_limit(dAlong, ddDt, ctrl.x, ctrl.y, driveKe, driveKd, limitLower, limitUpper, limitKe, limitKd);
    fAttach = fAttach + axisW * fScalar;
  } else {
    // FIXED, BALL, REVOLUTE: isotropic 3D anchor constraint
    if (linearKe > 0.0 || linearKd > 0.0) {
      fAttach = C * linearKe + dCdt * linearKd;
    }
  }

  var tauP = cross(rP, fAttach);
  var tauC = cross(rC, -fAttach);

  // Angular constraints (FIXED=0, REVOLUTE=2, PRISMATIC=3)
  if (jType != 1u) {
    var pRotRest = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (pIdx >= 0) {
      pRotRest = bodyPoseRest[u32(pIdx) * 2u + 1u];
    }
    let cRotRest = bodyPoseRest[cu * 2u + 1u];
    let qWpRest = quat_mul(pRotRest, pJointRot);
    let qWcRest = quat_mul(cRotRest, cJointRot);

    let qRel = quat_mul(quat_conj(qWp), qWc);
    let qRelRest = quat_mul(quat_conj(qWpRest), qWcRest);
    var qAlign = quat_mul(qRel, quat_conj(qRelRest));
    if (qAlign.w < 0.0) { qAlign = -qAlign; }
    let kappa = quat_to_rot_vec(qAlign);

    let jrInv = right_jac_inv(kappa);
    let jWorld = quat_to_mat3(qWp) * (quat_to_mat3(qAlign) * transpose(jrInv));
    let omegaP = quat_velocity(qWp, qWpPrev, jParams.invDt);
    let omegaC = quat_velocity(qWc, qWcPrev, jParams.invDt);
    let dKappaDt = transpose(jWorld) * (omegaC - omegaP);

    var tauAngP = vec3<f32>(0.0);
    if (jType == 2u) {
      // REVOLUTE: constrain perpendicular to local axis + optional drive/limits
      let ka = dot(kappa, axis);
      let kPerp = kappa - axis * ka;
      var fLocal = kPerp * angularKe;
      if (angularKd > 0.0) {
        let dkPerp = dKappaDt - axis * dot(dKappaDt, axis);
        fLocal = fLocal + dkPerp * angularKd;
      }
      tauAngP = jWorld * fLocal;

      let hasDrive = (driveKe > 0.0 || driveKd > 0.0);
      let hasLimits = (limitKe > 0.0 && (limitLower > -1e20 || limitUpper < 1e20));
      if (hasDrive || hasLimits) {
        let rawAngle = ka + restAngle;
        let thetaAbs = rawAngle + TWO_PI * round((ctrl.z - rawAngle) / TWO_PI);
        let dThetaDt = dot(dKappaDt, axis);
        let fScalar = eval_scalar_drive_limit(thetaAbs, dThetaDt, ctrl.x, ctrl.y, driveKe, driveKd, limitLower, limitUpper, limitKe, limitKd);
        tauAngP = tauAngP + (jWorld * axis) * fScalar;
      }
    } else {
      // FIXED or PRISMATIC: lock all 3 angular DOFs
      var fLocal = kappa * angularKe;
      if (angularKd > 0.0) {
        fLocal = fLocal + dKappaDt * angularKd;
      }
      tauAngP = jWorld * fLocal;
    }

    tauP = tauP + tauAngP;
    tauC = tauC - tauAngP;
  }

  addBodyWrench(pIdx, fAttach, tauP);
  addBodyWrench(cIdx, -fAttach, tauC);
}

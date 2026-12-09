// Exact Newton `body_body_contact` quadratic penalty + approach damping + isotropic
// Coulomb friction evaluation for rigid-rigid & rigid-analytic contacts.
// Dispatched indirectly every NeDORigid iteration over active contacts.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream contact math)
// SPDX-License-Identifier: Apache-2.0

struct RigidContactEvalParams {
  invDt: f32,
  frictionSmooth: f32,
  contactCap: u32,
  _p0: u32,
}

struct AnalyticCollider {
  info: vec4<f32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  prevP0: vec4<f32>,
  prevP1: vec4<f32>,
  quat: vec4<f32>,
  prevQuat: vec4<f32>,
}

@group(0) @binding(0) var<uniform> ce: RigidContactEvalParams;
@group(0) @binding(1) var<storage, read> rigidContacts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rigidContactMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(7) var<storage, read_write> bodyForceTorqueAtomic: array<atomic<u32>>;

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

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn friction_force(mu: f32, load: f32, n: vec3<f32>, slip: vec3<f32>, eps: f32) -> vec3<f32> {
  let t = slip - dot(slip, n) * n;
  let dist = length(t);
  if (dist <= 0.0 || mu <= 0.0 || load <= 0.0) { return vec3<f32>(0.0); }
  var mag = mu * load;
  if (dist < eps && eps > 0.0) {
    let r = dist / eps;
    mag = mag * r * (2.0 - r);
  }
  return t * (-mag / dist);
}

@compute @workgroup_size(64)
fn rigid_contacts_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cIdx = gid.x;
  let nContacts = min(rigidContactMeta[1], ce.contactCap);
  if (cIdx >= nContacts) { return; }

  let base = cIdx * 6u;
  let c0 = rigidContacts[base + 0u];
  let c1 = rigidContacts[base + 1u];
  let c2 = rigidContacts[base + 2u];
  let c3 = rigidContacts[base + 3u];
  let c4 = rigidContacts[base + 4u];
  let c5 = rigidContacts[base + 5u];

  let p0Local = c0.xyz;
  let b0 = bitcast<i32>(c0.w);
  let p1Local = c1.xyz;
  let b1 = bitcast<u32>(c1.w);
  let off0 = c2.xyz;
  let m0 = c2.w;
  let off1 = c3.xyz;
  let m1 = c3.w;
  let n = c4.xyz;
  let mu = c4.w;
  let ke = c5.x;
  let kd = c5.y;
  let colIdx = bitcast<u32>(c5.z);

  var xsA: vec3<f32>;
  var xsAPrev: vec3<f32>;
  var xcA: vec3<f32>;
  var xcAPrev: vec3<f32>;
  var comA = vec3<f32>(0.0);
  var applyA = false;

  if (b0 >= 0) {
    let b0u = u32(b0);
    let bp0 = bodyPose[b0u * 2u].xyz;
    let bq0 = bodyPose[b0u * 2u + 1u];
    let bp0Prev = bodyPosePrev[b0u * 2u].xyz;
    let bq0Prev = bodyPosePrev[b0u * 2u + 1u];
    xsA = bp0 + quat_rot(bq0, p0Local);
    xsAPrev = bp0Prev + quat_rot(bq0Prev, p0Local);
    let pc0 = p0Local + off0;
    xcA = bp0 + quat_rot(bq0, pc0);
    xcAPrev = bp0Prev + quat_rot(bq0Prev, pc0);
    comA = bp0 + quat_rot(bq0, bodyMassProps[b0u * 7u].xyz);
    let flags0 = bitcast<u32>(bodyMassProps[b0u * 7u + 2u].w);
    applyA = (flags0 & 1u) == 0u;
  } else {
    let col = colliders[colIdx];
    if (col.info.y <= 0.5) { return; }
    if (b0 == -2) {
      let t = p0Local.x;
      xsA = mix(col.p0.xyz, col.p1.xyz, t);
      xsAPrev = mix(col.prevP0.xyz, col.prevP1.xyz, t);
      xcA = xsA + quat_rot(col.quat, off0);
      xcAPrev = xsAPrev + quat_rot(col.prevQuat, off0);
    } else {
      xsA = col.p0.xyz + quat_rot(col.quat, p0Local);
      xsAPrev = col.prevP0.xyz + quat_rot(col.prevQuat, p0Local);
      let pc0 = p0Local + off0;
      xcA = col.p0.xyz + quat_rot(col.quat, pc0);
      xcAPrev = col.prevP0.xyz + quat_rot(col.prevQuat, pc0);
    }
  }

  let bp1 = bodyPose[b1 * 2u].xyz;
  let bq1 = bodyPose[b1 * 2u + 1u];
  let bp1Prev = bodyPosePrev[b1 * 2u].xyz;
  let bq1Prev = bodyPosePrev[b1 * 2u + 1u];
  let xsB = bp1 + quat_rot(bq1, p1Local);
  let xsBPrev = bp1Prev + quat_rot(bq1Prev, p1Local);
  let pc1 = p1Local + off1;
  let xcB = bp1 + quat_rot(bq1, pc1);
  let xcBPrev = bp1Prev + quat_rot(bq1Prev, pc1);
  let comB = bp1 + quat_rot(bq1, bodyMassProps[b1 * 7u].xyz);
  let flags1 = bitcast<u32>(bodyMassProps[b1 * 7u + 2u].w);
  let applyB = (flags1 & 1u) == 0u;

  let pen = (m0 + m1) - dot(n, xsB - xsA);
  if (pen <= 0.0) { return; }

  let load = ke * pen;
  let approach = dot(n, (xsB - xsBPrev) - (xsA - xsAPrev)) * ce.invDt;
  var fNormMag = load;
  if (kd > 0.0 && approach < 0.0) {
    fNormMag = fNormMag - kd * approach;
  }
  let fN = n * fNormMag;
  let slip = (xcB - xcBPrev) - (xcA - xcAPrev);
  let fT = friction_force(mu, load, n, slip, ce.frictionSmooth);
  let fTot = fN + fT;

  if (applyA) {
    let b0u = u32(b0);
    let tauA = cross(xsA - comA, -fN) + cross(xcA - comA, -fT);
    let fOff = b0u * 8u;
    atomicAddF32(fOff + 0u, -fTot.x);
    atomicAddF32(fOff + 1u, -fTot.y);
    atomicAddF32(fOff + 2u, -fTot.z);
    atomicAddF32(fOff + 4u, tauA.x);
    atomicAddF32(fOff + 5u, tauA.y);
    atomicAddF32(fOff + 6u, tauA.z);
  }
  if (applyB) {
    let tauB = cross(xsB - comB, fN) + cross(xcB - comB, fT);
    let fOff = b1 * 8u;
    atomicAddF32(fOff + 0u, fTot.x);
    atomicAddF32(fOff + 1u, fTot.y);
    atomicAddF32(fOff + 2u, fTot.z);
    atomicAddF32(fOff + 4u, tauB.x);
    atomicAddF32(fOff + 5u, tauB.y);
    atomicAddF32(fOff + 6u, tauB.z);
  }
}

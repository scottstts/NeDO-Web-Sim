// Dynamic rigid primitive shapes vs static/kinematic plane colliders.
// Quadratic penalty (N = ke * pen) + approach damping + isotropic Coulomb friction.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidPlaneParams {
  invDt: f32,
  frictionSmooth: f32,
  numShapes: u32,
  numColliders: u32,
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

@group(0) @binding(0) var<uniform> pParams: RigidPlaneParams;
@group(0) @binding(1) var<storage, read> shapeWorld: array<vec4<f32>>; // 7 vec4s/shape
@group(0) @binding(2) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(3) var<storage, read_write> bodyForceTorqueAtomic: array<atomic<u32>>;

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

fn friction_force(mu: f32, load: f32, n: vec3<f32>, rel: vec3<f32>, eps: f32) -> vec3<f32> {
  let t = rel - dot(rel, n) * n;
  let dist = length(t);
  if (dist <= 0.0 || mu <= 0.0 || load <= 0.0) { return vec3<f32>(0.0); }
  var mag = mu * load;
  if (dist < eps && eps > 0.0) {
    let r = dist / eps;
    mag = mag * r * (2.0 - r);
  }
  return t * (-mag / dist);
}

struct WrenchAcc {
  f: vec3<f32>,
  tau: vec3<f32>,
}

fn eval_pt_plane(
  localPt: vec3<f32>,
  radius: f32,
  curPos: vec3<f32>, curRot: vec4<f32>,
  prevPos: vec3<f32>, prevRot: vec4<f32>,
  comW: vec3<f32>,
  n: vec3<f32>, offset: f32, planeDisp: vec3<f32>,
  ke: f32, kd: f32, mu: f32, margin: f32,
  invDt: f32, eps: f32,
) -> WrenchAcc {
  let ptW = curPos + quat_rot(curRot, localPt);
  let sep = dot(ptW, n) - offset - radius - margin;
  let pen = -sep;
  if (pen <= 0.0) { return WrenchAcc(vec3<f32>(0.0), vec3<f32>(0.0)); }
  let load = ke * pen;
  let ptWPrev = prevPos + quat_rot(prevRot, localPt);
  let surfOff = n * (-radius);
  let xSurf = ptW + surfOff;
  let xSurfPrev = ptWPrev + surfOff;
  let rel = (xSurf - xSurfPrev) - planeDisp;
  let approach = dot(rel, n) * invDt;
  var fNormMag = load;
  if (kd > 0.0 && approach < 0.0) {
    fNormMag = fNormMag - kd * approach;
  }
  let fN = n * fNormMag;
  let fT = friction_force(mu, load, n, rel, eps);
  let fTot = fN + fT;
  let tau = cross(ptW - comW, fN) + cross(xSurf - comW, fT);
  return WrenchAcc(fTot, tau);
}

@compute @workgroup_size(64)
fn rigid_plane_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= pParams.numShapes || pParams.numColliders == 0u) { return; }

  let base = s * 7u;
  let w0 = shapeWorld[base + 0u];
  let curPos = w0.xyz;
  let bodyIdx = bitcast<u32>(w0.w);
  let curRot = shapeWorld[base + 1u];
  let w2 = shapeWorld[base + 2u];
  let prevPos = w2.xyz;
  let packed = bitcast<u32>(w2.w);
  let shapeType = packed & 0xffu;
  let isKin = (packed >> 8u) & 1u;
  if (isKin != 0u) { return; }

  let prevRot = shapeWorld[base + 3u];
  let w4 = shapeWorld[base + 4u];
  let comW = w4.xyz;
  let shFric = w4.w;
  let w5 = shapeWorld[base + 5u];
  let extents = w5.xyz;
  let margin = w5.w;
  let w6 = shapeWorld[base + 6u];
  let ke = w6.x;
  let kd = w6.y;
  let shFilt = bitcast<u32>(w6.z);
  let shGrp = shFilt & 0xffffu;
  let shMsk = (shFilt >> 16u) & 0xffffu;

  var sumF = vec3<f32>(0.0);
  var sumT = vec3<f32>(0.0);

  for (var cIdx = 0u; cIdx < pParams.numColliders; cIdx = cIdx + 1u) {
    let col = colliders[cIdx];
    if (col.info.y < 0.5) { continue; }
    let ctype = u32(col.info.x + 0.5);
    if (ctype != 0u) { continue; } // planes only
    let colFilt = bitcast<u32>(col.p0.w);
    let colGrp = colFilt & 0xffffu;
    let colMsk = (colFilt >> 16u) & 0xffffu;
    if ((colGrp & shMsk) == 0u || (shGrp & colMsk) == 0u) { continue; }

    let n = col.p0.xyz;
    let offset = col.p1.x;
    let planeDisp = n * (col.p1.x - col.prevP1.x);
    let mu = 0.5 * (shFric + col.info.z);

    if (shapeType == 0u) {
      // Sphere
      let r = eval_pt_plane(vec3<f32>(0.0), extents.x, curPos, curRot, prevPos, prevRot, comW, n, offset, planeDisp, ke, kd, mu, margin, pParams.invDt, pParams.frictionSmooth);
      sumF = sumF + r.f; sumT = sumT + r.tau;
    } else if (shapeType == 2u) {
      // Capsule along local Y
      let r0 = eval_pt_plane(vec3<f32>(0.0, -extents.y, 0.0), extents.x, curPos, curRot, prevPos, prevRot, comW, n, offset, planeDisp, ke, kd, mu, margin, pParams.invDt, pParams.frictionSmooth);
      let r1 = eval_pt_plane(vec3<f32>(0.0, extents.y, 0.0), extents.x, curPos, curRot, prevPos, prevRot, comW, n, offset, planeDisp, ke, kd, mu, margin, pParams.invDt, pParams.frictionSmooth);
      sumF = sumF + r0.f + r1.f; sumT = sumT + r0.tau + r1.tau;
    } else {
      // Box: 8 corners
      let hx = extents.x; let hy = extents.y; let hz = extents.z;
      for (var bit = 0u; bit < 8u; bit = bit + 1u) {
        let sx = select(-1.0, 1.0, (bit & 1u) != 0u);
        let sy = select(-1.0, 1.0, (bit & 2u) != 0u);
        let sz = select(-1.0, 1.0, (bit & 4u) != 0u);
        let r = eval_pt_plane(vec3<f32>(sx * hx, sy * hy, sz * hz), 0.0, curPos, curRot, prevPos, prevRot, comW, n, offset, planeDisp, ke, kd, mu, margin, pParams.invDt, pParams.frictionSmooth);
        sumF = sumF + r.f; sumT = sumT + r.tau;
      }
    }
  }

  let outBase = bodyIdx * 8u;
  atomicAddF32(outBase + 0u, sumF.x);
  atomicAddF32(outBase + 1u, sumF.y);
  atomicAddF32(outBase + 2u, sumF.z);
  atomicAddF32(outBase + 4u, sumT.x);
  atomicAddF32(outBase + 5u, sumT.y);
  atomicAddF32(outBase + 6u, sumT.z);
}

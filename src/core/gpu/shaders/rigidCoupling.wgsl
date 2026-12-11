// Two-way deformable vertex <-> dynamic rigid primitive shape contact & friction.
// Adds contact gradient (-force) to deformable gradBufAtomic AND equal-and-opposite
// reaction force & torque to bodyForceTorqueAtomic.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidCouplingParams {
  bodyContactRadius: f32,
  bodyContactStiffness: f32,
  frictionSmooth: f32,
  numVerts: u32,
  numShapes: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> cParams: RigidCouplingParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vertProps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> shapeWorld: array<vec4<f32>>; // 7 vec4s/shape
@group(0) @binding(5) var<storage, read_write> gradBufAtomic: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bodyForceTorqueAtomic: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> bodyRanges: array<vec4<u32>>; // x=vOff, y=vCnt, z=id, w=collisionFilter

fn atomicAddGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits = atomicLoad(&gradBufAtomic[idx]);
  loop {
    let newBits = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradBufAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn atomicAddBody(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits = atomicLoad(&bodyForceTorqueAtomic[idx]);
  loop {
    let newBits = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&bodyForceTorqueAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

struct SdfSample {
  gap: f32,
  normal: vec3<f32>,
  disp: vec3<f32>,
}

fn eval_shape_sdf(
  shapeType: u32,
  curPos: vec3<f32>, curRot: vec4<f32>,
  prevPos: vec3<f32>, prevRot: vec4<f32>,
  extents: vec3<f32>,
  p: vec3<f32>,
) -> SdfSample {
  if (shapeType == 0u) {
    // Sphere
    let d = p - curPos;
    let lenD = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / lenD, lenD > 1e-7);
    let r = extents.x;
    let surfLocal = quat_rot(quat_conj(curRot), n * r);
    let prevSurf = prevPos + quat_rot(prevRot, surfLocal);
    let curSurf = curPos + n * r;
    return SdfSample(lenD - r, n, curSurf - prevSurf);
  }
  if (shapeType == 2u) {
    // Capsule along local Y
    let hh = extents.y;
    let r = extents.x;
    let aCur = curPos + quat_rot(curRot, vec3<f32>(0.0, -hh, 0.0));
    let bCur = curPos + quat_rot(curRot, vec3<f32>(0.0, hh, 0.0));
    let aPrev = prevPos + quat_rot(prevRot, vec3<f32>(0.0, -hh, 0.0));
    let bPrev = prevPos + quat_rot(prevRot, vec3<f32>(0.0, hh, 0.0));
    let ab = bCur - aCur;
    let abSq = dot(ab, ab);
    var t = 0.0;
    if (abSq > 1e-12) { t = clamp(dot(p - aCur, ab) / abSq, 0.0, 1.0); }
    let curC = aCur + ab * t;
    let prevC = aPrev + (bPrev - aPrev) * t;
    let d = p - curC;
    let lenD = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / lenD, lenD > 1e-7);
    let radLocal = quat_rot(quat_conj(curRot), n * r);
    let prevSurf = prevC + quat_rot(prevRot, radLocal);
    let curSurf = curC + n * r;
    return SdfSample(lenD - r, n, curSurf - prevSurf);
  }
  // Box
  let localP = quat_rot(quat_conj(curRot), p - curPos);
  let h = extents;
  let q = abs(localP) - h;
  var gap = 0.0;
  var localN = vec3<f32>(0.0, 1.0, 0.0);
  var closestLocal = clamp(localP, -h, h);
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    let outside = max(q, vec3<f32>(0.0));
    gap = length(outside);
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), localP < vec3<f32>(0.0));
    localN = select(vec3<f32>(0.0, 1.0, 0.0), (outside * s) / gap, gap > 1e-7);
  } else if (q.x >= q.y && q.x >= q.z) {
    gap = q.x;
    let sx = select(1.0, -1.0, localP.x < 0.0);
    localN = vec3<f32>(sx, 0.0, 0.0);
    closestLocal.x = sx * h.x;
  } else if (q.y >= q.z) {
    gap = q.y;
    let sy = select(1.0, -1.0, localP.y < 0.0);
    localN = vec3<f32>(0.0, sy, 0.0);
    closestLocal.y = sy * h.y;
  } else {
    gap = q.z;
    let sz = select(1.0, -1.0, localP.z < 0.0);
    localN = vec3<f32>(0.0, 0.0, sz);
    closestLocal.z = sz * h.z;
  }
  let worldN = quat_rot(curRot, localN);
  let curW = curPos + quat_rot(curRot, closestLocal);
  let prevW = prevPos + quat_rot(prevRot, closestLocal);
  return SdfSample(gap, worldN, curW - prevW);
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

@compute @workgroup_size(64)
fn rigid_deformable_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cParams.numVerts || cParams.numShapes == 0u || cParams.bodyContactStiffness <= 0.0) { return; }

  let cVec = candPin[i];
  let flags = bitcast<u32>(cVec.w);
  if ((flags & 0x20000000u) != 0u) { return; }
  let bIdx = (flags >> 16u) & 0x0fffu;
  let vFilt = bodyRanges[bIdx].w;
  let vGrp = vFilt & 0xffffu;
  let vMsk = (vFilt >> 16u) & 0xffffu;
  let x = cVec.xyz;
  let prevX = posMass[i].xyz;
  let vp = vertProps[i];
  let r = select(cParams.bodyContactRadius, vp.w, vp.w > 0.0);
  let k = cParams.bodyContactStiffness;
  let vFric = vp.y;

  var gradAcc = vec3<f32>(0.0);
  for (var s = 0u; s < cParams.numShapes; s = s + 1u) {
    let base = s * 7u;
    let sFilt = bitcast<u32>(shapeWorld[base + 6u].z);
    let sGrp = sFilt & 0xffffu;
    let sMsk = (sFilt >> 16u) & 0xffffu;
    if ((vGrp & sMsk) == 0u || (sGrp & vMsk) == 0u) { continue; }
    let w0 = shapeWorld[base + 0u];
    let curPos = w0.xyz;
    let bodyIdx = bitcast<u32>(w0.w);
    let curRot = shapeWorld[base + 1u];
    let w2 = shapeWorld[base + 2u];
    let prevPos = w2.xyz;
    let packed = bitcast<u32>(w2.w);
    let shapeType = packed & 0xffu;
    let isKin = (packed >> 8u) & 1u;
    let prevRot = shapeWorld[base + 3u];
    let w4 = shapeWorld[base + 4u];
    let comW = w4.xyz;
    let shFric = w4.w;
    let extents = shapeWorld[base + 5u].xyz;

    let sdf = eval_shape_sdf(shapeType, curPos, curRot, prevPos, prevRot, extents, x);
    let pen = r - sdf.gap;
    if (pen <= 0.0) { continue; }

    let load = k * (pen / r) * pen;
    var fPart = sdf.normal * load;
    let mu = min(vFric, shFric);
    if (mu > 0.0) {
      let rel = (x - prevX) - sdf.disp;
      fPart = fPart + friction_force(mu, load, sdf.normal, rel, cParams.frictionSmooth);
    }
    gradAcc = gradAcc - fPart;

    if (isKin == 0u) {
      let surfPt = x - sdf.normal * sdf.gap;
      let rf = -fPart;
      let rTau = cross(surfPt - comW, rf);
      let bOff = bodyIdx * 8u;
      atomicAddBody(bOff + 0u, rf.x);
      atomicAddBody(bOff + 1u, rf.y);
      atomicAddBody(bOff + 2u, rf.z);
      atomicAddBody(bOff + 4u, rTau.x);
      atomicAddBody(bOff + 5u, rTau.y);
      atomicAddBody(bOff + 6u, rTau.z);
    }
  }

  if (gradAcc.x != 0.0 || gradAcc.y != 0.0 || gradAcc.z != 0.0) {
    let gOff = i * 4u;
    atomicAddGrad(gOff + 0u, gradAcc.x);
    atomicAddGrad(gOff + 1u, gradAcc.y);
    atomicAddGrad(gOff + 2u, gradAcc.z);
  }
}

// Two-way particle <-> rigid body spring-damper attachments.
// Storage buffers: 8 (exact WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct AttachmentParams {
  invDt: f32,
  numAttachments: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> aParams: AttachmentParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> attachments: array<vec4<f32>>; // 2 vec4s/attachment
@group(0) @binding(7) var<storage, read_write> gradBufAtomic: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> bodyForceTorqueAtomic: array<atomic<u32>>;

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

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64)
fn rigid_attachment_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= aParams.numAttachments) { return; }

  let a0 = attachments[idx * 2u];
  let a1 = attachments[idx * 2u + 1u];
  let bIdx = bitcast<u32>(a0.x);
  let vIdx = bitcast<u32>(a0.y);
  let enabled = bitcast<u32>(a0.z);
  let k = a0.w;
  if (enabled == 0u || !(k > 0.0)) { return; }
  let localPt = a1.xyz;
  let kd = a1.w;

  let bPos = bodyPose[bIdx * 2u].xyz;
  let bRot = bodyPose[bIdx * 2u + 1u];
  let bPosPrev = bodyPosePrev[bIdx * 2u].xyz;
  let bRotPrev = bodyPosePrev[bIdx * 2u + 1u];
  let comLocal = bodyMassProps[bIdx * 7u].xyz;
  let bodyFlags = bitcast<u32>(bodyMassProps[bIdx * 7u + 2u].w);

  let cVec = candPin[vIdx];
  if ((bitcast<u32>(cVec.w) & 0x20000000u) != 0u) { return; }
  let anchor = bPos + quat_rot(bRot, localPt);
  let anchorPrev = bPosPrev + quat_rot(bRotPrev, localPt);
  let C = cVec.xyz - anchor;
  let CPrev = posMass[vIdx].xyz - anchorPrev;
  let fPart = -k * C - kd * (C - CPrev) * aParams.invDt;

  // Particle gradient = -fPart
  let gOff = vIdx * 4u;
  atomicAddGrad(gOff + 0u, -fPart.x);
  atomicAddGrad(gOff + 1u, -fPart.y);
  atomicAddGrad(gOff + 2u, -fPart.z);

  if ((bodyFlags & 1u) == 0u) {
    let comW = bPos + quat_rot(bRot, comLocal);
    let rf = -fPart;
    let tau = cross(anchor - comW, rf);
    let bOff = bIdx * 8u;
    atomicAddBody(bOff + 0u, rf.x);
    atomicAddBody(bOff + 1u, rf.y);
    atomicAddBody(bOff + 2u, rf.z);
    atomicAddBody(bOff + 4u, tau.x);
    atomicAddBody(bOff + 5u, tau.y);
    atomicAddBody(bOff + 6u, tau.z);
  }
}

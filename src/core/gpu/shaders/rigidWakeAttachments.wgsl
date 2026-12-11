// Post-solve rigid-attachment -> sleeping-deformable wake pass (runs once per substep on
// converged bodyPose vs bodyPosePrev, strictly when sleeping.enabled is true).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidWakeParams {
  numVerts: u32,
  numShapes: u32,
  numAttachments: u32,
  _pad: u32,
  bodyContactRadius: f32,
  wakeDistSq: f32,
  _p0: f32,
  _p1: f32,
}

@group(0) @binding(0) var<uniform> wParams: RigidWakeParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> attachments: array<vec4<f32>>; // 2 vec4s/attachment
@group(0) @binding(5) var<storage, read_write> wakeSticky: array<atomic<u32>>;

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64)
fn rigid_wake_attachments(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= wParams.numAttachments) { return; }

  let a0 = attachments[idx * 2u];
  let a1 = attachments[idx * 2u + 1u];
  let rbIdx = bitcast<u32>(a0.x);
  let vIdx = bitcast<u32>(a0.y);
  let enabled = bitcast<u32>(a0.z);
  let k = a0.w;
  if (enabled == 0u || !(k > 0.0)) { return; }

  let flags = bitcast<u32>(candPin[vIdx].w);
  // Skip disabled vertices; fire for both sleeping (to wake immediately) and awake
  // (to reset quietTime while the attached rigid anchor is actively moving).
  if ((flags & 0x20000000u) != 0u) { return; }

  let localPt = a1.xyz;
  let bPos = bodyPose[rbIdx * 2u].xyz;
  let bRot = bodyPose[rbIdx * 2u + 1u];
  let bPosPrev = bodyPosePrev[rbIdx * 2u].xyz;
  let bRotPrev = bodyPosePrev[rbIdx * 2u + 1u];

  let anchor = bPos + quat_rot(bRot, localPt);
  let anchorPrev = bPosPrev + quat_rot(bRotPrev, localPt);
  let d = anchor - anchorPrev;
  if (dot(d, d) > wParams.wakeDistSq) {
    let defBodyIdx = (flags >> 16u) & 0x0fffu;
    atomicStore(&wakeSticky[defBodyIdx], 1u);
  }
}

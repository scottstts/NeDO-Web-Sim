// Stage 1 of NeDORigid pre-network:
// 1. Parallel-transport 36-float history into current body orientation
// 2. Transform (-force, -torque) into body frame (zero on kinematic)
// 3. Atomic-max per-object translation & rotation gradient peaks
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidPreParams {
  numBodies: u32,
  numObjects: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidPreParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyForceTorque: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rigidHistRot: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rigidHistData: array<f32>; // B * 36
@group(0) @binding(6) var<storage, read_write> rigidGradBody: array<f32>; // B * 6
@group(0) @binding(7) var<storage, read_write> rigidObjStats: array<atomic<u32>>; // O * 4: peak0, peak1, sq0, sq1

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v - q.w * t + cross(q.xyz, t);
}

fn relative_rotation(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let near = select(b, -b, dot(a, b) < 0.0);
  let ax = -a.x; let ay = -a.y; let az = -a.z; let aw = a.w;
  let d = near - a;
  return vec4<f32>(
    aw * d.x + ax * d.w + ay * d.z - az * d.y,
    aw * d.y - ax * d.z + ay * d.w + az * d.x,
    aw * d.z + ax * d.y - ay * d.x + az * d.w,
    dot(a, near),
  );
}

@compute @workgroup_size(64)
fn rigid_transport_and_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let qCur = bodyPose[b * 2u + 1u];
  let qOld = rigidHistRot[b];
  let rel = relative_rotation(qCur, qOld);

  // Rotate all 12 vec3 slices in rigidHistData[b*36 .. b*36+36)
  let hBase = b * 36u;
  for (var col = 0u; col < 36u; col = col + 3u) {
    let v = vec3<f32>(rigidHistData[hBase + col], rigidHistData[hBase + col + 1u], rigidHistData[hBase + col + 2u]);
    let rv = quat_rot(rel, v);
    rigidHistData[hBase + col] = rv.x;
    rigidHistData[hBase + col + 1u] = rv.y;
    rigidHistData[hBase + col + 2u] = rv.z;
  }
  rigidHistRot[b] = qCur;

  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let isKin = (flags & 1u) != 0u;
  let objId = (flags >> 1u) & 0x7fffu;

  var gt = vec3<f32>(0.0);
  var gr = vec3<f32>(0.0);
  if (!isKin) {
    let f = bodyForceTorque[b * 2u].xyz;
    let tau = bodyForceTorque[b * 2u + 1u].xyz;
    gt = -quat_rot_inv(qCur, f);
    gr = -quat_rot_inv(qCur, tau);
  }

  let gBase = b * 6u;
  rigidGradBody[gBase + 0u] = gt.x;
  rigidGradBody[gBase + 1u] = gt.y;
  rigidGradBody[gBase + 2u] = gt.z;
  rigidGradBody[gBase + 3u] = gr.x;
  rigidGradBody[gBase + 4u] = gr.y;
  rigidGradBody[gBase + 5u] = gr.z;

  // Non-negative f32 preserves order under u32 atomicMax
  let p0 = max(max(abs(gt.x), abs(gt.y)), abs(gt.z));
  let p1 = max(max(abs(gr.x), abs(gr.y)), abs(gr.z));
  atomicMax(&rigidObjStats[objId * 4u + 0u], bitcast<u32>(p0));
  atomicMax(&rigidObjStats[objId * 4u + 1u], bitcast<u32>(p1));
}

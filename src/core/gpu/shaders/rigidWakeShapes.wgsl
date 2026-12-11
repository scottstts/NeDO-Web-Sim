// Post-solve rigid-shape -> sleeping-deformable wake pass (runs once per substep on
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
@group(0) @binding(2) var<storage, read> vertProps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> shapeWorld: array<vec4<f32>>; // 7 vec4s/shape
@group(0) @binding(4) var<storage, read> bodyRanges: array<vec4<u32>>; // .w = collisionFilter
@group(0) @binding(5) var<storage, read_write> wakeSticky: array<atomic<u32>>;

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn eval_shape_gap(shapeType: u32, pos: vec3<f32>, rot: vec4<f32>, extents: vec3<f32>, p: vec3<f32>) -> f32 {
  if (shapeType == 0u) {
    return length(p - pos) - extents.x;
  }
  if (shapeType == 2u) {
    let hh = extents.y;
    let a = pos + quat_rot(rot, vec3<f32>(0.0, -hh, 0.0));
    let b = pos + quat_rot(rot, vec3<f32>(0.0, hh, 0.0));
    let ab = b - a;
    let abSq = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - a, ab) / abSq, 0.0, 1.0), abSq > 1e-12);
    return length(p - (a + ab * t)) - extents.x;
  }
  let localP = quat_rot(quat_conj(rot), p - pos);
  let q = abs(localP) - extents;
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    return length(max(q, vec3<f32>(0.0)));
  }
  return max(q.x, max(q.y, q.z));
}

@compute @workgroup_size(64)
fn rigid_wake_shapes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= wParams.numVerts || wParams.numShapes == 0u) { return; }

  let cVec = candPin[i];
  let flags = bitcast<u32>(cVec.w);
  // Only test sleeping (FLAG_INACTIVE) non-disabled vertices
  if ((flags & 0x20000000u) != 0u || (flags & 0x8000u) == 0u) { return; }

  let bIdx = (flags >> 16u) & 0x0fffu;
  let vFilt = bodyRanges[bIdx].w;
  let vGrp = vFilt & 0xffffu;
  let vMsk = (vFilt >> 16u) & 0xffffu;
  let x = cVec.xyz;
  let vp = vertProps[i];
  let r = select(wParams.bodyContactRadius, vp.w, vp.w > 0.0);

  for (var s = 0u; s < wParams.numShapes; s = s + 1u) {
    let base = s * 7u;
    let sFilt = bitcast<u32>(shapeWorld[base + 6u].z);
    let sGrp = sFilt & 0xffffu;
    let sMsk = (sFilt >> 16u) & 0xffffu;
    if ((vGrp & sMsk) == 0u || (sGrp & vMsk) == 0u) { continue; }

    let curPos = shapeWorld[base + 0u].xyz;
    let curRot = shapeWorld[base + 1u];
    let w2 = shapeWorld[base + 2u];
    let prevPos = w2.xyz;
    let prevRot = shapeWorld[base + 3u];

    let shapeType = bitcast<u32>(w2.w) & 0xffu;
    let extents = shapeWorld[base + 5u].xyz;
    // Only consider shapes within contact radius at current (incoming) or previous (support loss) pose
    if (eval_shape_gap(shapeType, curPos, curRot, extents, x) >= r &&
        eval_shape_gap(shapeType, prevPos, prevRot, extents, x) >= r) {
      continue;
    }

    // Wake iff the rigid shape actually moved faster than speedThreshold at its center or at x
    let dPos = curPos - prevPos;
    var shapeMoved = dot(dPos, dPos) > wParams.wakeDistSq;
    if (!shapeMoved) {
      let localPrev = quat_rot(quat_conj(prevRot), x - prevPos);
      let dCarry = (curPos + quat_rot(curRot, localPrev)) - x;
      shapeMoved = dot(dCarry, dCarry) > wParams.wakeDistSq;
    }
    if (shapeMoved) {
      atomicStore(&wakeSticky[bIdx], 1u);
      return;
    }
  }
}

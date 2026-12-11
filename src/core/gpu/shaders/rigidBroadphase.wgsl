// Rigid-rigid & rigid-analytic broadphase pair generation + indirect dispatch setup.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidBroadphaseParams {
  numShapes: u32,
  numColliders: u32,
  pairCap: u32,
  contactCap: u32,
  queryGap: f32,
  _p0: f32,
  _p1: f32,
  _p2: f32,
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

struct Aabb {
  bMin: vec3<f32>,
  bMax: vec3<f32>,
}

@group(0) @binding(0) var<uniform> bp: RigidBroadphaseParams;
@group(0) @binding(1) var<storage, read> shapeWorld: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(3) var<storage, read> excludedRowPtr: array<u32>;
@group(0) @binding(4) var<storage, read> excludedColIdx: array<u32>;
@group(0) @binding(5) var<storage, read_write> candidatePairs: array<vec2<u32>>;
// rigidContactMeta[0] = numPairs (per substep)
// rigidContactMeta[1] = numContacts (per substep)
// rigidContactMeta[2] = pairOverflow (sticky until cleared by CPU)
// rigidContactMeta[3] = contactOverflow (sticky until cleared by CPU)
@group(0) @binding(6) var<storage, read_write> rigidContactMeta: array<atomic<u32>>;
// rigidIndirectArgs[0..2] = narrowphase dispatch (x, y, z)
// rigidIndirectArgs[4..6] = contactsEval dispatch (x, y, z)
@group(0) @binding(7) var<storage, read_write> rigidIndirectArgs: array<u32>;

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn shape_aabb(shapeType: u32, pos: vec3<f32>, rot: vec4<f32>, ext: vec3<f32>, pad: f32) -> Aabb {
  if (shapeType == 0u) {
    let r = vec3<f32>(ext.x + pad);
    return Aabb(pos - r, pos + r);
  }
  if (shapeType == 2u) {
    let ax = quat_rot(rot, vec3<f32>(0.0, 1.0, 0.0));
    let half = abs(ax) * ext.y + vec3<f32>(ext.x + pad);
    return Aabb(pos - half, pos + half);
  }
  let ax = quat_rot(rot, vec3<f32>(1.0, 0.0, 0.0));
  let ay = quat_rot(rot, vec3<f32>(0.0, 1.0, 0.0));
  let az = quat_rot(rot, vec3<f32>(0.0, 0.0, 1.0));
  let half = abs(ax) * ext.x + abs(ay) * ext.y + abs(az) * ext.z + vec3<f32>(pad);
  return Aabb(pos - half, pos + half);
}

fn aabb_overlap(a: Aabb, b: Aabb) -> bool {
  return all(a.bMin <= b.bMax) && all(a.bMax >= b.bMin);
}

fn is_body_pair_excluded(b0: u32, b1: u32) -> bool {
  let start = excludedRowPtr[b0];
  let end = excludedRowPtr[b0 + 1u];
  for (var k = start; k < end; k = k + 1u) {
    if (excludedColIdx[k] == b1) { return true; }
  }
  return false;
}

@compute @workgroup_size(1)
fn rigid_broadphase_clear() {
  atomicStore(&rigidContactMeta[0], 0u);
  atomicStore(&rigidContactMeta[1], 0u);
  rigidIndirectArgs[0] = 0u;
  rigidIndirectArgs[1] = 1u;
  rigidIndirectArgs[2] = 1u;
  rigidIndirectArgs[3] = 0u;
  rigidIndirectArgs[4] = 0u;
  rigidIndirectArgs[5] = 1u;
  rigidIndirectArgs[6] = 1u;
  rigidIndirectArgs[7] = 0u;
}

@compute @workgroup_size(8, 8)
fn rigid_broadphase_shapes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s0 = gid.x;
  let s1 = gid.y;
  if (s0 >= s1 || s1 >= bp.numShapes) { return; }

  let base0 = s0 * 7u;
  let base1 = s1 * 7u;
  let w00 = shapeWorld[base0 + 0u];
  let w10 = shapeWorld[base1 + 0u];
  let b0 = bitcast<u32>(w00.w);
  let b1 = bitcast<u32>(w10.w);
  if (b0 == b1) { return; }

  let packed0 = bitcast<u32>(shapeWorld[base0 + 2u].w);
  let packed1 = bitcast<u32>(shapeWorld[base1 + 2u].w);
  let kin0 = (packed0 >> 8u) & 1u;
  let kin1 = (packed1 >> 8u) & 1u;
  if (kin0 != 0u && kin1 != 0u) { return; }

  let filt0 = bitcast<u32>(shapeWorld[base0 + 6u].z);
  let filt1 = bitcast<u32>(shapeWorld[base1 + 6u].z);
  let grp0 = filt0 & 0xffffu;
  let msk0 = (filt0 >> 16u) & 0xffffu;
  let grp1 = filt1 & 0xffffu;
  let msk1 = (filt1 >> 16u) & 0xffffu;
  if ((grp0 & msk1) == 0u || (grp1 & msk0) == 0u) { return; }

  if (is_body_pair_excluded(b0, b1)) { return; }

  let halfGap = 0.5 * bp.queryGap;
  let t0 = packed0 & 0xffu;
  let t1 = packed1 & 0xffu;
  let rot0 = shapeWorld[base0 + 1u];
  let rot1 = shapeWorld[base1 + 1u];
  let extM0 = shapeWorld[base0 + 5u];
  let extM1 = shapeWorld[base1 + 5u];

  let ab0 = shape_aabb(t0, w00.xyz, rot0, extM0.xyz, extM0.w + halfGap);
  let ab1 = shape_aabb(t1, w10.xyz, rot1, extM1.xyz, extM1.w + halfGap);
  if (!aabb_overlap(ab0, ab1)) { return; }

  let slot = atomicAdd(&rigidContactMeta[0], 1u);
  if (slot < bp.pairCap) {
    candidatePairs[slot] = vec2<u32>(s0, s1);
  } else {
    atomicAdd(&rigidContactMeta[2], 1u);
  }
}

@compute @workgroup_size(64)
fn rigid_broadphase_colliders(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = bp.numColliders * bp.numShapes;
  let idx = gid.x;
  if (idx >= total || bp.numShapes == 0u || bp.numColliders == 0u) { return; }

  let cIdx = idx / bp.numShapes;
  let s = idx - cIdx * bp.numShapes;

  let col = colliders[cIdx];
  let cType = u32(col.info.x + 0.5);
  let enabled = col.info.y > 0.5;
  if (!enabled || cType == 0u) { return; } // skip disabled and planes (handled by rigidPlaneContacts)

  let base = s * 7u;
  let packed = bitcast<u32>(shapeWorld[base + 2u].w);
  let isKin = (packed >> 8u) & 1u;
  if (isKin != 0u) { return; }

  let colFilt = bitcast<u32>(col.p0.w);
  let shFilt = bitcast<u32>(shapeWorld[base + 6u].z);
  let colGrp = colFilt & 0xffffu;
  let colMsk = (colFilt >> 16u) & 0xffffu;
  let shGrp = shFilt & 0xffffu;
  let shMsk = (shFilt >> 16u) & 0xffffu;
  if ((colGrp & shMsk) == 0u || (shGrp & colMsk) == 0u) { return; }

  let halfGap = 0.5 * bp.queryGap;
  var colAb: Aabb;
  if (cType == 1u) {
    // Sphere
    let r = vec3<f32>(col.info.w + halfGap);
    colAb = Aabb(col.p0.xyz - r, col.p0.xyz + r);
  } else if (cType == 2u) {
    // Capsule
    let r = vec3<f32>(col.info.w + halfGap);
    colAb = Aabb(min(col.p0.xyz, col.p1.xyz) - r, max(col.p0.xyz, col.p1.xyz) + r);
  } else if (cType == 3u) {
    // Box
    colAb = shape_aabb(1u, col.p0.xyz, col.quat, col.p1.xyz, halfGap);
  } else {
    // Cylinder (type == 4) bounded by box [radius, halfHeight, radius]
    let cylExt = vec3<f32>(col.info.w, col.p1.x, col.info.w);
    colAb = shape_aabb(1u, col.p0.xyz, col.quat, cylExt, halfGap);
  }

  let shType = packed & 0xffu;
  let shPos = shapeWorld[base + 0u].xyz;
  let shRot = shapeWorld[base + 1u];
  let extM = shapeWorld[base + 5u];
  let shAb = shape_aabb(shType, shPos, shRot, extM.xyz, extM.w + halfGap);
  if (!aabb_overlap(colAb, shAb)) { return; }

  let slot = atomicAdd(&rigidContactMeta[0], 1u);
  if (slot < bp.pairCap) {
    candidatePairs[slot] = vec2<u32>(0x80000000u | cIdx, s);
  } else {
    atomicAdd(&rigidContactMeta[2], 1u);
  }
}

@compute @workgroup_size(1)
fn rigid_broadphase_finalize() {
  let nPairs = min(atomicLoad(&rigidContactMeta[0]), bp.pairCap);
  rigidIndirectArgs[0] = (nPairs + 63u) / 64u;
  rigidIndirectArgs[1] = 1u;
  rigidIndirectArgs[2] = 1u;
}

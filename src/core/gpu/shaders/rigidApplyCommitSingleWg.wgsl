// Fused single-workgroup NeDORigid Stage 4 (for numBodies <= 64 && numGroups <= 64):
// combines rigid_apply_and_check + rigid_commit_history into 1 dispatch using workgroup bad-group flags.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidApplyParams {
  numBodies: u32,
  numGroups: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidApplyParams;
@group(0) @binding(1) var<storage, read> rigidHistRot: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rigidGradBody: array<f32>;
@group(0) @binding(4) var<storage, read_write> rigidDirProp: array<f32>; // B * 12
@group(0) @binding(5) var<storage, read_write> bodyPose: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> rigidGroupState: array<vec4<f32>>; // G * 2
@group(0) @binding(7) var<storage, read_write> rigidHistData: array<f32>; // B * 36

var<workgroup> smBad: array<atomic<u32>, 64>;

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
}

fn quat_norm(q: vec4<f32>) -> vec4<f32> {
  let l = length(q);
  if (l <= 1e-12) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return q / l;
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64)
fn rigid_apply_commit_single_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.x;
  atomicStore(&smBad[idx], 0u);
  workgroupBarrier();

  var bodyGroup = 0u;
  if (idx < params.numBodies) {
    let flags = bitcast<u32>(bodyMassProps[idx * 7u + 2u].w);
    let isKin = (flags & 1u) != 0u;
    bodyGroup = (flags >> 16u) & 0x7fffu;
    let gs1 = rigidGroupState[bodyGroup * 2u + 1u];
    let sLin = exp(gs1.x);
    let sAng = exp(gs1.y);

    let dpBase = idx * 12u;
    var dirT = vec3<f32>(0.0);
    var dirR = vec3<f32>(0.0);
    if (!isKin) {
      dirT = vec3<f32>(rigidDirProp[dpBase + 0u], rigidDirProp[dpBase + 1u], rigidDirProp[dpBase + 2u]);
      dirR = vec3<f32>(rigidDirProp[dpBase + 3u], rigidDirProp[dpBase + 4u], rigidDirProp[dpBase + 5u]);
    }
    rigidDirProp[dpBase + 0u] = dirT.x;
    rigidDirProp[dpBase + 1u] = dirT.y;
    rigidDirProp[dpBase + 2u] = dirT.z;
    rigidDirProp[dpBase + 3u] = dirR.x;
    rigidDirProp[dpBase + 4u] = dirR.y;
    rigidDirProp[dpBase + 5u] = dirR.z;

    let qHist = rigidHistRot[idx];
    let dxW = quat_rot(qHist, dirT * sLin);
    let dwW = quat_rot(qHist, dirR * sAng);
    rigidDirProp[dpBase + 6u] = dxW.x;
    rigidDirProp[dpBase + 7u] = dxW.y;
    rigidDirProp[dpBase + 8u] = dxW.z;
    rigidDirProp[dpBase + 9u] = dwW.x;
    rigidDirProp[dpBase + 10u] = dwW.y;
    rigidDirProp[dpBase + 11u] = dwW.z;

    var allFinite = is_finite_f32(dxW.x) && is_finite_f32(dxW.y) && is_finite_f32(dxW.z) &&
                    is_finite_f32(dwW.x) && is_finite_f32(dwW.y) && is_finite_f32(dwW.z) &&
                    is_finite_f32(dirT.x) && is_finite_f32(dirT.y) && is_finite_f32(dirT.z) &&
                    is_finite_f32(dirR.x) && is_finite_f32(dirR.y) && is_finite_f32(dirR.z);
    let gBase = idx * 6u;
    for (var c = 0u; c < 6u; c = c + 1u) {
      if (!is_finite_f32(rigidGradBody[gBase + c])) { allFinite = false; }
    }
    if (!allFinite) {
      atomicStore(&smBad[bodyGroup], 1u);
    } else if (!isKin) {
      let pos = bodyPose[idx * 2u].xyz;
      let rot = bodyPose[idx * 2u + 1u];
      let com = bodyMassProps[idx * 7u].xyz;
      let comW = pos + quat_rot(rot, com);

      let angle = length(dwW);
      var dq = vec4<f32>(0.0, 0.0, 0.0, 1.0);
      if (angle > 1e-7) {
        let halfA = 0.5 * angle;
        dq = vec4<f32>((dwW / angle) * sin(halfA), cos(halfA));
      } else {
        dq = quat_norm(vec4<f32>(0.5 * dwW, 1.0));
      }
      let rotNew = quat_norm(quat_mul(dq, rot));
      let comNew = comW + dxW;
      let posNew = comNew - quat_rot(rotNew, com);
      bodyPose[idx * 2u] = vec4<f32>(posNew, 0.0);
      bodyPose[idx * 2u + 1u] = rotNew;
    }
  }
  workgroupBarrier();

  if (idx < params.numBodies) {
    let bad = atomicLoad(&smBad[bodyGroup]);
    let hBase = idx * 36u;
    if (bad != 0u) {
      for (var c = 0u; c < 36u; c = c + 1u) {
        rigidHistData[hBase + c] = 0.0;
      }
    } else {
      for (var c = 0u; c < 12u; c = c + 1u) {
        rigidHistData[hBase + 24u + c] = rigidHistData[hBase + 12u + c];
      }
      for (var c = 0u; c < 12u; c = c + 1u) {
        rigidHistData[hBase + 12u + c] = rigidHistData[hBase + c];
      }
      let gBase = idx * 6u;
      let dBase = idx * 12u;
      for (var c = 0u; c < 6u; c = c + 1u) {
        rigidHistData[hBase + c] = rigidGradBody[gBase + c];
        rigidHistData[hBase + 6u + c] = rigidDirProp[dBase + c];
      }
    }
  }
  if (idx < params.numGroups) {
    var gs0 = rigidGroupState[idx * 2u];
    let gs1 = rigidGroupState[idx * 2u + 1u];
    let bad = atomicLoad(&smBad[idx]);
    if (bad != 0u) {
      gs0.x = gs0.z;
      gs0.y = gs0.w;
    } else {
      gs0.x = gs1.x;
      gs0.y = gs1.y;
    }
    rigidGroupState[idx * 2u] = gs0;
  }
}

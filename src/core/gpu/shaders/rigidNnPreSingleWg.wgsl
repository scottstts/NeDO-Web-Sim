// Fused single-workgroup NeDORigid pre-network (for numBodies <= 64 && numObjects <= 64):
// combines rigid_transport_and_grad + rigid_accum_sq + rigid_build_features into 1 dispatch
// with workgroup-shared peak/sumSq reductions (zero global rigidObjStats atomics).
// Storage buffers: 8 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidPreParams {
  numBodies: u32,
  numObjects: u32,
  _p0: u32,
  _p1: u32,
}

const F32_TINY: f32 = 1.17549435e-38;

@group(0) @binding(0) var<uniform> params: RigidPreParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyForceTorque: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rigidHistRot: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rigidHistData: array<f32>; // B * 36
@group(0) @binding(6) var<storage, read_write> rigidGradBody: array<f32>; // B * 6
@group(0) @binding(7) var<storage, read> rigidObjMeta: array<f32>;        // O (freeCount)
@group(0) @binding(8) var<storage, read_write> rigidFeatures: array<f32>; // B * 42

var<workgroup> smPeak0: array<atomic<u32>, 64>;
var<workgroup> smPeak1: array<atomic<u32>, 64>;
var<workgroup> smBodySq0: array<f32, 64>;
var<workgroup> smBodySq1: array<f32, 64>;
var<workgroup> smBodyObj: array<u32, 64>;
var<workgroup> smObjSq0: array<f32, 64>;
var<workgroup> smObjSq1: array<f32, 64>;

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

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn at_least(v: f32, lo: f32) -> f32 {
  if (v < lo) { return lo; }
  return v;
}

@compute @workgroup_size(64)
fn rigid_pre_single_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
  let b = lid.x;
  atomicStore(&smPeak0[b], 0u);
  atomicStore(&smPeak1[b], 0u);
  smBodySq0[b] = 0.0;
  smBodySq1[b] = 0.0;
  smBodyObj[b] = 0xffffffffu;
  workgroupBarrier();

  let isValid = b < params.numBodies;
  var isKin = true;
  var objId = 0u;
  var gt = vec3<f32>(0.0);
  var gr = vec3<f32>(0.0);

  // Stage 1: parallel-transport history + body-frame gradient + per-object peak
  if (isValid) {
    let qCur = bodyPose[b * 2u + 1u];
    let qOld = rigidHistRot[b];
    let rel = relative_rotation(qCur, qOld);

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
    isKin = (flags & 1u) != 0u;
    objId = (flags >> 1u) & 0x7fffu;

    if (!isKin) {
      let f = bodyForceTorque[b * 2u].xyz;
      let tau = bodyForceTorque[b * 2u + 1u].xyz;
      gt = -quat_rot_inv(qCur, f);
      gr = -quat_rot_inv(qCur, tau);
      smBodyObj[b] = objId;
    }

    let gBase = b * 6u;
    rigidGradBody[gBase + 0u] = gt.x;
    rigidGradBody[gBase + 1u] = gt.y;
    rigidGradBody[gBase + 2u] = gt.z;
    rigidGradBody[gBase + 3u] = gr.x;
    rigidGradBody[gBase + 4u] = gr.y;
    rigidGradBody[gBase + 5u] = gr.z;

    let p0 = max(max(abs(gt.x), abs(gt.y)), abs(gt.z));
    let p1 = max(max(abs(gr.x), abs(gr.y)), abs(gr.z));
    atomicMax(&smPeak0[objId], bitcast<u32>(p0));
    atomicMax(&smPeak1[objId], bitcast<u32>(p1));
  }
  workgroupBarrier();

  // Stage 2: deterministic per-object peak-scaled sum of squares (zero atomics!)
  if (isValid && !isKin) {
    let peak0 = bitcast<f32>(atomicLoad(&smPeak0[objId]));
    let peak1 = bitcast<f32>(atomicLoad(&smPeak1[objId]));
    let div0 = select(1.0, peak0, peak0 > 0.0);
    let div1 = select(1.0, peak1, peak1 > 0.0);
    let st = gt / div0;
    let sr = gr / div1;
    smBodySq0[b] = dot(st, st);
    smBodySq1[b] = dot(sr, sr);
  }
  workgroupBarrier();

  if (b < params.numObjects) {
    var s0 = 0.0;
    var s1 = 0.0;
    for (var j = 0u; j < params.numBodies; j = j + 1u) {
      if (smBodyObj[j] == b) {
        s0 = s0 + smBodySq0[j];
        s1 = s1 + smBodySq1[j];
      }
    }
    smObjSq0[b] = s0;
    smObjSq1[b] = s1;
  }
  workgroupBarrier();

  // Stage 3: pack 42D soft-clipped body features
  if (!isValid) { return; }
  let fBase = b * 42u;
  if (isKin) {
    for (var c = 0u; c < 42u; c = c + 1u) {
      rigidFeatures[fBase + c] = 0.0;
    }
    return;
  }

  let freeCnt = max(rigidObjMeta[objId], 1.0);
  let denom = 3.0 * freeCnt;
  let peak0 = bitcast<f32>(atomicLoad(&smPeak0[objId]));
  let peak1 = bitcast<f32>(atomicLoad(&smPeak1[objId]));
  let sq0 = smObjSq0[objId];
  let sq1 = smObjSq1[objId];
  let rmsT = at_least(peak0 * sqrt(sq0 / denom), F32_TINY);
  let rmsR = at_least(peak1 * sqrt(sq1 / denom), F32_TINY);

  let hBase = b * 36u;
  var gArr = array<f32, 6>(gt.x, gt.y, gt.z, gr.x, gr.y, gr.z);
  for (var c = 0u; c < 6u; c = c + 1u) {
    let rms = select(rmsR, rmsT, c < 3u);
    rigidFeatures[fBase + c] = soft_clip(gArr[c] / rms);
    rigidFeatures[fBase + 6u + c] = soft_clip(rigidHistData[hBase + c] / rms);
    rigidFeatures[fBase + 12u + c] = soft_clip(rigidHistData[hBase + 6u + c]);
    rigidFeatures[fBase + 18u + c] = soft_clip(rigidHistData[hBase + 12u + c] / rms);
    rigidFeatures[fBase + 24u + c] = soft_clip(rigidHistData[hBase + 18u + c]);
    rigidFeatures[fBase + 30u + c] = soft_clip(rigidHistData[hBase + 24u + c] / rms);
    rigidFeatures[fBase + 36u + c] = soft_clip(rigidHistData[hBase + 30u + c]);
  }
}

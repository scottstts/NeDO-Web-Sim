// Stage 3 of NeDORigid pre-network: pack 42D soft-clipped body features.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).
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
@group(0) @binding(1) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rigidGradBody: array<f32>;  // B * 6
@group(0) @binding(3) var<storage, read> rigidHistData: array<f32>;  // B * 36
@group(0) @binding(4) var<storage, read> rigidObjStats: array<f32>;  // O * 4
@group(0) @binding(5) var<storage, read> rigidObjMeta: array<f32>;   // O (freeCount)
@group(0) @binding(6) var<storage, read_write> rigidFeatures: array<f32>; // B * 42

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn at_least(v: f32, lo: f32) -> f32 {
  if (v < lo) { return lo; }
  return v;
}

@compute @workgroup_size(64)
fn rigid_build_features(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let fBase = b * 42u;
  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  if ((flags & 1u) != 0u) {
    for (var c = 0u; c < 42u; c = c + 1u) {
      rigidFeatures[fBase + c] = 0.0;
    }
    return;
  }

  let objId = (flags >> 1u) & 0x7fffu;
  let freeCnt = max(rigidObjMeta[objId], 1.0);
  let denom = 3.0 * freeCnt;
  let peak0 = rigidObjStats[objId * 4u + 0u];
  let peak1 = rigidObjStats[objId * 4u + 1u];
  let sq0 = rigidObjStats[objId * 4u + 2u];
  let sq1 = rigidObjStats[objId * 4u + 3u];
  let rmsT = at_least(peak0 * sqrt(sq0 / denom), F32_TINY);
  let rmsR = at_least(peak1 * sqrt(sq1 / denom), F32_TINY);

  let gBase = b * 6u;
  let hBase = b * 36u; // [0..5]=lastGrad, [6..11]=lastUpd, [12..23]=older0(grad6,dir6), [24..35]=older1(grad6,dir6)
  for (var c = 0u; c < 6u; c = c + 1u) {
    let rms = select(rmsR, rmsT, c < 3u);
    rigidFeatures[fBase + c] = soft_clip(rigidGradBody[gBase + c] / rms);
    rigidFeatures[fBase + 6u + c] = soft_clip(rigidHistData[hBase + c] / rms);
    rigidFeatures[fBase + 12u + c] = soft_clip(rigidHistData[hBase + 6u + c]);
    rigidFeatures[fBase + 18u + c] = soft_clip(rigidHistData[hBase + 12u + c] / rms);
    rigidFeatures[fBase + 24u + c] = soft_clip(rigidHistData[hBase + 18u + c]);
    rigidFeatures[fBase + 30u + c] = soft_clip(rigidHistData[hBase + 24u + c] / rms);
    rigidFeatures[fBase + 36u + c] = soft_clip(rigidHistData[hBase + 30u + c]);
  }
}

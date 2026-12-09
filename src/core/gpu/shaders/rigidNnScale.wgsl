// NeDORigid Stage 3 GNN: scale_head(192 -> 192 -> 2) per group + log_reciprocal/original response.
// @workgroup_size(192): 1 group per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// scale0 uses transposed [192, 192] weights; scale2 uses row-major [2, 192] with cooperative tree reduction.
// Zeroes rigidPool in-place after loading to eliminate a separate clear pass.
// Shared memory: sPool[192] + sHid[192] = 1,536 bytes.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32, // 0=original, 1=log_reciprocal
  _pad: u32,
}

const W_SCALE0_W: u32 = 417606u;
const W_SCALE0_B: u32 = 454470u;
const W_SCALE2_W: u32 = 454662u;
const W_SCALE2_B: u32 = 455046u;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read_write> rigidPool: array<f32>; // G * 192 (zeroed in-place after load)
@group(0) @binding(2) var<storage, read> rigidWeights: array<f32>;
@group(0) @binding(3) var<storage, read_write> rigidGroupState: array<vec4<f32>>; // G * 2

var<workgroup> sPool: array<f32, 192>;
var<workgroup> sHid: array<f32, 192>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn scale_delta(acc: f32, resp: u32) -> f32 {
  if (resp == 1u) {
    let mag = log(1.0 + log(1.0 + abs(acc)));
    return select(-mag, mag, acc >= 0.0);
  }
  return 2.0 * tanh(clamp(acc * 0.5, -20.0, 20.0)) - 1.0;
}

@compute @workgroup_size(192)
fn rigid_nn_scale(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let g = wgId.x;
  if (g >= params.numGroups) { return; }
  let t = lid.x; // 0..191

  let gs0 = rigidGroupState[g * 2u];
  let gs1 = rigidGroupState[g * 2u + 1u];
  let invSize = gs1.z;
  let pIdx = g * 192u + t;
  sPool[t] = rigidPool[pIdx] * invSize;
  rigidPool[pIdx] = 0.0;
  workgroupBarrier();

  // scale_head.0 (192 -> 192, SiLU) (transposed [192, 192])
  var a0 = rigidWeights[W_SCALE0_B + t];
  var a1 = 0.0;
  var a2 = 0.0;
  var a3 = 0.0;
  for (var k = 0u; k < 192u; k = k + 4u) {
    let base = W_SCALE0_W + k * 192u + t;
    a0 = fma(rigidWeights[base + 0u], sPool[k + 0u], a0);
    a1 = fma(rigidWeights[base + 192u], sPool[k + 1u], a1);
    a2 = fma(rigidWeights[base + 384u], sPool[k + 2u], a2);
    a3 = fma(rigidWeights[base + 576u], sPool[k + 3u], a3);
  }
  let hid = silu((a0 + a1) + (a2 + a3));
  workgroupBarrier();

  // scale_head.2 (192 -> 2): cooperative 192-thread tree reduction (row-major [2, 192])
  sPool[t] = rigidWeights[W_SCALE2_W + t] * hid;
  sHid[t]  = rigidWeights[W_SCALE2_W + 192u + t] * hid;
  workgroupBarrier();

  if (t < 64u) {
    sPool[t] = sPool[t] + sPool[t + 128u];
    sHid[t]  = sHid[t]  + sHid[t + 128u];
  }
  workgroupBarrier();
  if (t < 64u) {
    sPool[t] = sPool[t] + sPool[t + 64u];
    sHid[t]  = sHid[t]  + sHid[t + 64u];
  }
  workgroupBarrier();
  if (t < 32u) {
    sPool[t] = sPool[t] + sPool[t + 32u];
    sHid[t]  = sHid[t]  + sHid[t + 32u];
  }
  workgroupBarrier();
  if (t < 16u) {
    sPool[t] = sPool[t] + sPool[t + 16u];
    sHid[t]  = sHid[t]  + sHid[t + 16u];
  }
  workgroupBarrier();
  if (t < 8u) {
    sPool[t] = sPool[t] + sPool[t + 8u];
    sHid[t]  = sHid[t]  + sHid[t + 8u];
  }
  workgroupBarrier();

  if (t == 0u) {
    let acc0 = rigidWeights[W_SCALE2_B + 0u]
      + sPool[0] + sPool[1] + sPool[2] + sPool[3] + sPool[4] + sPool[5] + sPool[6] + sPool[7];
    let acc1 = rigidWeights[W_SCALE2_B + 1u]
      + sHid[0] + sHid[1] + sHid[2] + sHid[3] + sHid[4] + sHid[5] + sHid[6] + sHid[7];
    let newLin = gs0.x + scale_delta(acc0, params.scaleResponse);
    let newAng = gs0.y + scale_delta(acc1, params.scaleResponse);
    let bad = select(0u, 1u, !(is_finite_f32(newLin) && is_finite_f32(newAng)));
    rigidGroupState[g * 2u + 1u] = vec4<f32>(newLin, newAng, invSize, bitcast<f32>(bad));
  }
}

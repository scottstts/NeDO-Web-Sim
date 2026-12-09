// FP16-accelerated NeDORigid Stage 1 GNN: input_encoder(42 -> 192 -> 192, SiLU) + LayerNorm1 -> rigidH0V.
// @workgroup_size(192): 1 body per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// Uses K-blocked vec4<f16> weights & native vec4<f16> FMAs (4x fewer load instructions + 2x FP16 ALU).
// Input features, SiLU, LayerNorm stats, and rigidH0V output stay strictly FP32.
// Shared memory: sFeat4[11] (88 B) + sVec4[48] (384 B) + sRed[192] (768 B) = 1,240 bytes.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

enable f16;

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32,
  _pad: u32,
}

const WV_ENC0_W: u32 = 0u;
const WV_ENC0_B: u32 = 2112u;
const WV_ENC2_W: u32 = 2160u;
const WV_ENC2_B: u32 = 11376u;
const WV_NORM1_W: u32 = 11424u;
const WV_NORM1_B: u32 = 11472u;
const LN_EPS: f32 = 1e-5;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read> rigidFeatures: array<f32>;
@group(0) @binding(2) var<storage, read> rigidWeights: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> rigidH0V: array<f32>; // B * 384 (192 h0 + 192 v)

var<workgroup> sFeat4: array<vec4<f16>, 11>;
var<workgroup> sVec4: array<vec4<f16>, 48>;
var<workgroup> sRed: array<f32, 192>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn hsum4(v: vec4<f16>) -> f32 {
  let vf = vec4<f32>(v);
  return (vf.x + vf.y) + (vf.z + vf.w);
}

@compute @workgroup_size(192)
fn rigid_nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let t = lid.x; // 0..191

  if (t < 42u) {
    sRed[t] = rigidFeatures[b * 42u + t];
  } else if (t < 44u) {
    sRed[t] = 0.0;
  }
  workgroupBarrier();
  if (t < 11u) {
    let i4 = t * 4u;
    sFeat4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // Linear(42 -> 192) + SiLU (11 vec4<f16> K-blocks)
  var a0 = vec4<f16>(0.0h);
  var a1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 10u; kb = kb + 2u) {
    let base = WV_ENC0_W + kb * 192u + t;
    a0 = fma(rigidWeights[base], sFeat4[kb], a0);
    a1 = fma(rigidWeights[base + 192u], sFeat4[kb + 1u], a1);
  }
  a0 = fma(rigidWeights[WV_ENC0_W + 10u * 192u + t], sFeat4[10u], a0);
  let enc0Bias = f32(rigidWeights[WV_ENC0_B + (t >> 2u)][t & 3u]);
  let s0 = silu(enc0Bias + hsum4(a0 + a1));
  sRed[t] = s0;
  workgroupBarrier();
  if (t < 48u) {
    let i4 = t * 4u;
    sVec4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // Linear(192 -> 192) -> h0 (48 vec4<f16> K-blocks)
  var h0 = vec4<f16>(0.0h);
  var h1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 48u; kb = kb + 2u) {
    let base = WV_ENC2_W + kb * 192u + t;
    h0 = fma(rigidWeights[base], sVec4[kb], h0);
    h1 = fma(rigidWeights[base + 192u], sVec4[kb + 1u], h1);
  }
  let enc2Bias = f32(rigidWeights[WV_ENC2_B + (t >> 2u)][t & 3u]);
  let h = enc2Bias + hsum4(h0 + h1);

  let outBase = b * 384u;
  rigidH0V[outBase + t] = h;

  // LayerNorm1(h0) -> v (strictly FP32)
  sRed[t] = h;
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 128u]; }
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 64u]; }
  workgroupBarrier();
  if (t < 32u) { sRed[t] = sRed[t] + sRed[t + 32u]; }
  workgroupBarrier();
  if (t < 16u) { sRed[t] = sRed[t] + sRed[t + 16u]; }
  workgroupBarrier();
  if (t < 8u) { sRed[t] = sRed[t] + sRed[t + 8u]; }
  workgroupBarrier();
  let mean = (sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7]) * (1.0 / 192.0);
  workgroupBarrier();

  let d = h - mean;
  sRed[t] = d * d;
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 128u]; }
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 64u]; }
  workgroupBarrier();
  if (t < 32u) { sRed[t] = sRed[t] + sRed[t + 32u]; }
  workgroupBarrier();
  if (t < 16u) { sRed[t] = sRed[t] + sRed[t + 16u]; }
  workgroupBarrier();
  if (t < 8u) { sRed[t] = sRed[t] + sRed[t + 8u]; }
  workgroupBarrier();
  let varVal = (sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7]) * (1.0 / 192.0);
  let invStd = inverseSqrt(varVal + LN_EPS);

  let nw = f32(rigidWeights[WV_NORM1_W + (t >> 2u)][t & 3u]);
  let nb = f32(rigidWeights[WV_NORM1_B + (t >> 2u)][t & 3u]);
  rigidH0V[outBase + 192u + t] = d * invStd * nw + nb;
}

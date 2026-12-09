// NeDORigid Stage 1 GNN: input_encoder(42 -> 192 -> 192, SiLU) + LayerNorm1 -> rigidH0V.
// @workgroup_size(192): 1 body per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// Weights are transposed [in, out] for 100% unit-stride coalesced loads across all 192 threads.
// Shared memory: sFeat[42] + sVec[192] + sRed[192] = 1,704 bytes.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32, // 0=original, 1=log_reciprocal
  _pad: u32,
}

const W_ENC0_W: u32 = 0u;
const W_ENC0_B: u32 = 8064u;
const W_ENC2_W: u32 = 8256u;
const W_ENC2_B: u32 = 45120u;
const W_NORM1_W: u32 = 45312u;
const W_NORM1_B: u32 = 45504u;
const LN_EPS: f32 = 1e-5;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read> rigidFeatures: array<f32>;
@group(0) @binding(2) var<storage, read> rigidWeights: array<f32>;
@group(0) @binding(3) var<storage, read_write> rigidH0V: array<f32>; // B * 384 (192 h0 + 192 v)

var<workgroup> sFeat: array<f32, 42>;
var<workgroup> sVec: array<f32, 192>;
var<workgroup> sRed: array<f32, 192>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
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
    sFeat[t] = rigidFeatures[b * 42u + t];
  }
  workgroupBarrier();

  // Linear(42 -> 192) + SiLU (transposed [42, 192], 100% coalesced)
  var a0 = rigidWeights[W_ENC0_B + t];
  var a1 = 0.0;
  var a2 = 0.0;
  var a3 = 0.0;
  for (var k = 0u; k < 40u; k = k + 4u) {
    let base = W_ENC0_W + k * 192u + t;
    a0 = fma(rigidWeights[base + 0u], sFeat[k + 0u], a0);
    a1 = fma(rigidWeights[base + 192u], sFeat[k + 1u], a1);
    a2 = fma(rigidWeights[base + 384u], sFeat[k + 2u], a2);
    a3 = fma(rigidWeights[base + 576u], sFeat[k + 3u], a3);
  }
  let base40 = W_ENC0_W + 40u * 192u + t;
  a0 = fma(rigidWeights[base40 + 0u], sFeat[40u], a0);
  a1 = fma(rigidWeights[base40 + 192u], sFeat[41u], a1);
  sVec[t] = silu((a0 + a1) + (a2 + a3));
  workgroupBarrier();

  // Linear(192 -> 192) -> h0 (transposed [192, 192], 100% coalesced)
  var h0 = rigidWeights[W_ENC2_B + t];
  var h1 = 0.0;
  var h2 = 0.0;
  var h3 = 0.0;
  for (var k = 0u; k < 192u; k = k + 4u) {
    let base = W_ENC2_W + k * 192u + t;
    h0 = fma(rigidWeights[base + 0u], sVec[k + 0u], h0);
    h1 = fma(rigidWeights[base + 192u], sVec[k + 1u], h1);
    h2 = fma(rigidWeights[base + 384u], sVec[k + 2u], h2);
    h3 = fma(rigidWeights[base + 576u], sVec[k + 3u], h3);
  }
  let h = (h0 + h1) + (h2 + h3);

  let outBase = b * 384u;
  rigidH0V[outBase + t] = h;

  // LayerNorm1(h0) -> v (parallel 192-thread tree reduction in FP32)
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

  rigidH0V[outBase + 192u + t] = d * invStd * rigidWeights[W_NORM1_W + t] + rigidWeights[W_NORM1_B + t];
}

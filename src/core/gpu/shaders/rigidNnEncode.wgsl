// NeDORigid Stage 1 GNN: input_encoder(42 -> 192 -> 192, SiLU) + LayerNorm1 -> rigidH0V.
// @workgroup_size(48): 1 body per workgroup, each thread owns 4 consecutive channels (48 * 4 = 192).
// Shared memory: sFeat[42] + sVec[192] + sRed[48] = 1,128 bytes.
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
@group(0) @binding(3) var<storage, read_write> rigidH0V: array<vec4<f32>>; // B * 96 (48 h0 + 48 v)

var<workgroup> sFeat: array<f32, 42>;
var<workgroup> sVec: array<f32, 192>;
var<workgroup> sRed: array<f32, 48>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

@compute @workgroup_size(48)
fn rigid_nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let t = lid.x; // 0..47
  let c0 = t * 4u;

  if (t < 42u) {
    sFeat[t] = rigidFeatures[b * 42u + t];
  }
  workgroupBarrier();

  // Linear(42 -> 192) + SiLU
  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_ENC0_B + o];
    let row = W_ENC0_W + o * 42u;
    for (var k = 0u; k < 42u; k = k + 1u) {
      acc = fma(rigidWeights[row + k], sFeat[k], acc);
    }
    sVec[o] = silu(acc);
  }
  workgroupBarrier();

  // Linear(192 -> 192) -> h0
  var h = vec4<f32>(0.0);
  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_ENC2_B + o];
    let row = W_ENC2_W + o * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sVec[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sVec[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sVec[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sVec[k + 3u], acc);
    }
    h[j] = acc;
  }

  let outBase = b * 96u;
  rigidH0V[outBase + t] = h;

  // LayerNorm1(h0) -> v
  sRed[t] = h.x + h.y + h.z + h.w;
  workgroupBarrier();
  var mean = 0.0;
  for (var i = 0u; i < 48u; i = i + 1u) { mean = mean + sRed[i]; }
  mean = mean * (1.0 / 192.0);
  workgroupBarrier();
  let d = h - vec4<f32>(mean);
  sRed[t] = dot(d, d);
  workgroupBarrier();
  var varSum = 0.0;
  for (var i = 0u; i < 48u; i = i + 1u) { varSum = varSum + sRed[i]; }
  workgroupBarrier();
  let invStd = inverseSqrt(varSum * (1.0 / 192.0) + LN_EPS);

  let nw = vec4<f32>(
    rigidWeights[W_NORM1_W + c0 + 0u],
    rigidWeights[W_NORM1_W + c0 + 1u],
    rigidWeights[W_NORM1_W + c0 + 2u],
    rigidWeights[W_NORM1_W + c0 + 3u],
  );
  let nb = vec4<f32>(
    rigidWeights[W_NORM1_B + c0 + 0u],
    rigidWeights[W_NORM1_B + c0 + 1u],
    rigidWeights[W_NORM1_B + c0 + 2u],
    rigidWeights[W_NORM1_B + c0 + 3u],
  );
  rigidH0V[outBase + 48u + t] = d * invStd * nw + nb;
}

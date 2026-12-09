// FP16-accelerated NeDORigid Stage 3 GNN: scale_head(192 -> 192 -> 2) per group + log_reciprocal/original response.
// @workgroup_size(192): 1 group per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// scale0 uses K-blocked vec4<f16> weights & native vec4<f16> FMAs; scale2 reduction & log_scale stay strictly FP32.
// Zeroes rigidPool in-place after loading to eliminate a separate clear pass.
// Shared memory: sPool4[48] (384 B) + sRed[192] (768 B) + sRed2[192] (1,536 B) = 2,688 bytes.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

enable f16;

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32, // 0=original, 1=log_reciprocal
  _pad: u32,
}

const WV_SCALE0_W: u32 = 104594u;
const WV_SCALE0_B: u32 = 113810u;
const WV_SCALE2_W: u32 = 113858u;
const WV_SCALE2_B: u32 = 114050u;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read_write> rigidPool: array<f32>; // G * 192 (zeroed in-place after load)
@group(0) @binding(2) var<storage, read> rigidWeights: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> rigidGroupState: array<vec4<f32>>; // G * 2

var<workgroup> sPool4: array<vec4<f16>, 48>;
var<workgroup> sRed: array<f32, 192>;
var<workgroup> sRed2: array<vec2<f32>, 192>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn hsum4(v: vec4<f16>) -> f32 {
  let vf = vec4<f32>(v);
  return (vf.x + vf.y) + (vf.z + vf.w);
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
  sRed[t] = rigidPool[pIdx] * invSize;
  rigidPool[pIdx] = 0.0;
  workgroupBarrier();
  if (t < 48u) {
    let i4 = t * 4u;
    sPool4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // scale_head.0 (192 -> 192, SiLU) (48 vec4<f16> K-blocks)
  var a0 = vec4<f16>(0.0h);
  var a1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 48u; kb = kb + 2u) {
    let base = WV_SCALE0_W + kb * 192u + t;
    a0 = fma(rigidWeights[base], sPool4[kb], a0);
    a1 = fma(rigidWeights[base + 192u], sPool4[kb + 1u], a1);
  }
  let s0Bias = f32(rigidWeights[WV_SCALE0_B + (t >> 2u)][t & 3u]);
  let hid = silu(s0Bias + hsum4(a0 + a1));

  // scale_head.2 (192 -> 2): cooperative 192-thread tree reduction in FP32
  sRed2[t] = vec2<f32>(rigidWeights[WV_SCALE2_W + t].xy) * hid;
  workgroupBarrier();

  if (t < 64u) { sRed2[t] = sRed2[t] + sRed2[t + 128u]; }
  workgroupBarrier();
  if (t < 64u) { sRed2[t] = sRed2[t] + sRed2[t + 64u]; }
  workgroupBarrier();
  if (t < 32u) { sRed2[t] = sRed2[t] + sRed2[t + 32u]; }
  workgroupBarrier();
  if (t < 16u) { sRed2[t] = sRed2[t] + sRed2[t + 16u]; }
  workgroupBarrier();
  if (t < 8u) { sRed2[t] = sRed2[t] + sRed2[t + 8u]; }
  workgroupBarrier();

  if (t == 0u) {
    let acc = vec2<f32>(rigidWeights[WV_SCALE2_B].xy)
      + sRed2[0] + sRed2[1] + sRed2[2] + sRed2[3] + sRed2[4] + sRed2[5] + sRed2[6] + sRed2[7];
    let newLin = gs0.x + scale_delta(acc.x, params.scaleResponse);
    let newAng = gs0.y + scale_delta(acc.y, params.scaleResponse);
    let bad = select(0u, 1u, !(is_finite_f32(newLin) && is_finite_f32(newAng)));
    rigidGroupState[g * 2u + 1u] = vec4<f32>(newLin, newAng, invSize, bitcast<f32>(bad));
  }
}

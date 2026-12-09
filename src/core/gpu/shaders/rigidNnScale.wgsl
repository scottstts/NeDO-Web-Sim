// NeDORigid Stage 3 GNN: scale_head(192 -> 192 -> 2) per group + log_reciprocal/original response.
// @workgroup_size(48): 1 group per workgroup.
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
var<workgroup> sCtrl: array<f32, 2>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(48)
fn rigid_nn_scale(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let g = wgId.x;
  if (g >= params.numGroups) { return; }
  let t = lid.x;
  let c0 = t * 4u;

  let gs0 = rigidGroupState[g * 2u];
  let gs1 = rigidGroupState[g * 2u + 1u];
  let invSize = gs1.z;
  let pBase = g * 192u + c0;
  sPool[c0 + 0u] = rigidPool[pBase + 0u] * invSize;
  sPool[c0 + 1u] = rigidPool[pBase + 1u] * invSize;
  sPool[c0 + 2u] = rigidPool[pBase + 2u] * invSize;
  sPool[c0 + 3u] = rigidPool[pBase + 3u] * invSize;
  rigidPool[pBase + 0u] = 0.0;
  rigidPool[pBase + 1u] = 0.0;
  rigidPool[pBase + 2u] = 0.0;
  rigidPool[pBase + 3u] = 0.0;
  workgroupBarrier();

  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_SCALE0_B + o];
    let row = W_SCALE0_W + o * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sPool[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sPool[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sPool[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sPool[k + 3u], acc);
    }
    sHid[o] = silu(acc);
  }
  workgroupBarrier();

  if (t < 2u) {
    var acc = rigidWeights[W_SCALE2_B + t];
    let row = W_SCALE2_W + t * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sHid[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sHid[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sHid[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sHid[k + 3u], acc);
    }
    var delta = 0.0;
    if (params.scaleResponse == 1u) {
      let mag = log(1.0 + log(1.0 + abs(acc)));
      delta = select(-mag, mag, acc >= 0.0);
    } else {
      delta = 2.0 * tanh(clamp(acc * 0.5, -20.0, 20.0)) - 1.0;
    }
    sCtrl[t] = delta;
  }
  workgroupBarrier();

  if (t == 0u) {
    let newLin = gs0.x + sCtrl[0];
    let newAng = gs0.y + sCtrl[1];
    let bad = select(0u, 1u, !(is_finite_f32(newLin) && is_finite_f32(newAng)));
    rigidGroupState[g * 2u + 1u] = vec4<f32>(newLin, newAng, invSize, bitcast<f32>(bad));
  }
}

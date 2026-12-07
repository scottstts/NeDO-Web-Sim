// FP16-storage variant of Stage 2 (nn_encode) when `shader-f16` is supported.
// Weights and h0/v activations stored in f16 (2x lower memory bandwidth); all dot products
// and LayerNorm reductions accumulate strictly in f32!
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

enable f16;

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
}

const F32_TINY: f32 = 1.17549435e-38;
const LN_EPS: f32 = 1e-5;
const W_ENC0_W: u32 = 0u;
const W_ENC0_B: u32 = 864u;
const W_ENC2_W: u32 = 960u;
const W_ENC2_B: u32 = 10176u;
const W_NORM1_W: u32 = 10272u;
const W_NORM1_B: u32 = 10368u;

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> histGrad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> histUpd: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> groupState: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> weights: array<f16>;
@group(0) @binding(7) var<storage, read_write> h0AndV: array<f16>;

var<workgroup> smem: array<f32, 96>;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(x * 0.1);
}

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn reduce_mean_96(c: u32, val: f32) -> f32 {
  smem[c] = val;
  workgroupBarrier();
  if (c < 32u) { smem[c] = smem[c] + smem[c + 64u]; }
  workgroupBarrier();
  if (c < 32u) { smem[c] = smem[c] + smem[c + 32u]; }
  workgroupBarrier();
  if (c < 16u) { smem[c] = smem[c] + smem[c + 16u]; }
  workgroupBarrier();
  if (c < 8u) { smem[c] = smem[c] + smem[c + 8u]; }
  workgroupBarrier();
  if (c < 4u) { smem[c] = smem[c] + smem[c + 4u]; }
  workgroupBarrier();
  if (c < 2u) { smem[c] = smem[c] + smem[c + 2u]; }
  workgroupBarrier();
  if (c == 0u) { smem[0] = (smem[0] + smem[1]) * (1.0 / 96.0); }
  workgroupBarrier();
  return smem[0];
}

@compute @workgroup_size(96)
fn nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let vid = wgId.y * params.wgStride + wgId.x;
  if (vid >= params.numVerts) { return; }
  let c = lid.x;

  if (c < 9u) {
    let flags = bitcast<u32>(candPin[vid].w);
    let isPinned = (flags & 1u) != 0u;
    let g = (flags >> 1u) & 0x3fffffffu;
    let gs = groupState[g];
    let rms = gs.w;

    var val = 0.0;
    if (c < 3u) {
      val = soft_clip(rawGrad[vid][c] / rms);
    } else if (c < 6u) {
      let comp = c - 3u;
      let lg = select(histGrad[vid][comp], 0.0, isPinned);
      val = soft_clip(lg / rms);
    } else {
      let comp = c - 6u;
      let lu = select(histUpd[vid][comp], 0.0, isPinned);
      let stepScale = max(exp(gs[comp]), F32_TINY);
      val = soft_clip(lu / stepScale);
    }
    smem[c] = val;
  }
  workgroupBarrier();

  var acc0 = f32(weights[W_ENC0_B + c]);
  for (var k = 0u; k < 9u; k = k + 1u) {
    acc0 = fma(smem[k], f32(weights[W_ENC0_W + k * 96u + c]), acc0);
  }
  let e0 = silu(acc0);
  workgroupBarrier();
  smem[c] = e0;
  workgroupBarrier();

  var h0 = f32(weights[W_ENC2_B + c]);
  for (var k = 0u; k < 96u; k = k + 1u) {
    h0 = fma(smem[k], f32(weights[W_ENC2_W + k * 96u + c]), h0);
  }

  let base = vid * 96u;
  h0AndV[base + c] = f16(h0);

  let mean = reduce_mean_96(c, h0);
  let diff = h0 - mean;
  let variance = reduce_mean_96(c, diff * diff);
  let vVal = diff * inverseSqrt(variance + LN_EPS) * f32(weights[W_NORM1_W + c]) + f32(weights[W_NORM1_B + c]);
  h0AndV[params.numVerts * 96u + base + c] = f16(vVal);
}

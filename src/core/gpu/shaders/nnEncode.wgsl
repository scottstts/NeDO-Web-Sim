// Stage 2 of NeDO GNN: Build 9D normalized node features + input_encoder(9->96->96, SiLU) + norm1.
// 1 workgroup of 96 threads = 1 vertex (1 thread = 1 feature channel c in 0..95).
// All weight reads are 100% coalesced across the 96 threads (transposed [inDim, outDim] layout).
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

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
@group(0) @binding(5) var<storage, read> groupState: array<vec4<f32>>; // xyz=logScale, w=rms
@group(0) @binding(6) var<storage, read> weights: array<f32>;
// Single packed buffer: h0 at [0 .. N*96), v = norm1(h0) at [N*96 .. 2*N*96)
@group(0) @binding(7) var<storage, read_write> h0AndV: array<f32>;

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

  // Build 9 normalized input features in smem[0..8]
  if (c < 9u) {
    let flags = bitcast<u32>(candPin[vid].w);
    let isPinned = (flags & 1u) != 0u;
    let g = (flags >> 1u) & 0x3fffffffu;
    let gs = groupState[g];
    let rms = gs.w;

    var val = 0.0;
    if (c < 3u) {
      let rg = rawGrad[vid];
      val = soft_clip(rg[c] / rms);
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

  // input_encoder.0: Linear(9 -> 96) + SiLU
  var acc0 = weights[W_ENC0_B + c];
  for (var k = 0u; k < 9u; k = k + 1u) {
    acc0 = fma(smem[k], weights[W_ENC0_W + k * 96u + c], acc0);
  }
  let e0 = silu(acc0);
  workgroupBarrier();
  smem[c] = e0;
  workgroupBarrier();

  // input_encoder.2: Linear(96 -> 96) -> h0
  var h0 = weights[W_ENC2_B + c];
  for (var k = 0u; k < 96u; k = k + 1u) {
    h0 = fma(smem[k], weights[W_ENC2_W + k * 96u + c], h0);
  }

  let base = vid * 96u;
  h0AndV[base + c] = h0;

  // blocks.0.norm1: LayerNorm(h0) -> v
  let mean = reduce_mean_96(c, h0);
  let diff = h0 - mean;
  let variance = reduce_mean_96(c, diff * diff);
  let vVal = diff * inverseSqrt(variance + LN_EPS) * weights[W_NORM1_W + c] + weights[W_NORM1_B + c];
  h0AndV[params.numVerts * 96u + base + c] = vVal;
}

// Stage 2 of NeDO GNN (4-vertex vectorized): 9D features + input_encoder(9->96->96, SiLU) + norm1.
// 1 workgroup of 96 threads processes 4 vertices simultaneously (vec4<f32>), achieving 4x weight
// reuse from registers/L1, 4x fewer barriers, and 100% coalesced weight reads.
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
@group(0) @binding(7) var<storage, read_write> h0AndV: array<f32>;

var<workgroup> smem: array<vec4<f32>, 96>;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn load_feat(vid: u32, c: u32) -> f32 {
  if (vid >= params.numVerts) { return 0.0; }
  let flags = bitcast<u32>(candPin[vid].w);
  let isPinned = (flags & 1u) != 0u;
  let g = (flags >> 1u) & 0x3fffffffu;
  let gs = groupState[g];
  let rms = gs.w;

  if (c < 3u) {
    return soft_clip(rawGrad[vid][c] / rms);
  } else if (c < 6u) {
    let comp = c - 3u;
    let lg = select(histGrad[vid][comp], 0.0, isPinned);
    return soft_clip(lg / rms);
  }
  let comp = c - 6u;
  let lu = select(histUpd[vid][comp], 0.0, isPinned);
  let stepScale = max(exp(gs[comp]), F32_TINY);
  return soft_clip(lu / stepScale);
}

fn reduce_mean_96_v4(c: u32, val: vec4<f32>) -> vec4<f32> {
  workgroupBarrier();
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
  let res = smem[0];
  workgroupBarrier();
  return res;
}

@compute @workgroup_size(96)
fn nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 4u;
  if (baseVid >= params.numVerts) { return; }
  let c = lid.x;

  if (c < 9u) {
    smem[c] = vec4<f32>(
      load_feat(baseVid, c),
      load_feat(baseVid + 1u, c),
      load_feat(baseVid + 2u, c),
      load_feat(baseVid + 3u, c),
    );
  }
  workgroupBarrier();

  // input_encoder.0: Linear(9 -> 96) + SiLU
  var acc0 = vec4<f32>(weights[W_ENC0_B + c]);
  for (var k = 0u; k < 9u; k = k + 1u) {
    acc0 = fma(smem[k], vec4<f32>(weights[W_ENC0_W + k * 96u + c]), acc0);
  }
  let e0 = silu4(acc0);
  workgroupBarrier();
  smem[c] = e0;
  workgroupBarrier();

  // input_encoder.2: Linear(96 -> 96) -> h0
  var h0 = vec4<f32>(weights[W_ENC2_B + c]);
  for (var k = 0u; k < 96u; k = k + 1u) {
    h0 = fma(smem[k], vec4<f32>(weights[W_ENC2_W + k * 96u + c]), h0);
  }

  // blocks.0.norm1: LayerNorm(h0) -> v
  let mean = reduce_mean_96_v4(c, h0);
  let diff = h0 - mean;
  let variance = reduce_mean_96_v4(c, diff * diff);
  let vVal = diff * inverseSqrt(variance + vec4<f32>(LN_EPS)) * weights[W_NORM1_W + c] + vec4<f32>(weights[W_NORM1_B + c]);

  let vBase = params.numVerts * 96u;
  for (var lane = 0u; lane < 4u; lane = lane + 1u) {
    let vid = baseVid + lane;
    if (vid < params.numVerts) {
      let off = vid * 96u + c;
      h0AndV[off] = h0[lane];
      h0AndV[vBase + off] = vVal[lane];
    }
  }
}

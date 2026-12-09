// FP16-accelerated 2D register-tiled 4x12 Stage 2 (nn_encode) when `shader-f16` is supported.
// @workgroup_size(8, 16) = 128 threads, 64 vertices/workgroup, exact power-of-2 SIMDgroup alignment!
// Input feature extraction, SiLU, and LayerNorm stats stay strictly in FP32; hidden linear
// weights and activations use f16 for 2x bandwidth + 2x ALU throughput.
// Shared memory: sFeat[64*9] (2.3 KB) + sA[64*3] f16 (1.5 KB) + sW[12*25] f16 (2.4 KB)
//              + sRed[128] f32 (2.0 KB) = 8.2 KB <= 16 KB baseline!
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

const WV_ENC0_W: u32 = 0u;
const WV_ENC0_B: u32 = 216u;
const WV_ENC2_W: u32 = 240u;
const WV_ENC2_B: u32 = 2544u;
const WV_NORM1_W: u32 = 2568u;
const WV_NORM1_B: u32 = 2592u;

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> histGrad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> histUpd: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> groupState: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(7) var<storage, read_write> h0AndV: array<vec4<f16>>;

var<workgroup> sFeat: array<f32, 576>;     // 64 verts x 9 features (2304 B)
var<workgroup> sA: array<vec4<f16>, 192>;  // 64 verts x 3 vec4<f16> (BK=12, 1536 B)
var<workgroup> sW: array<vec4<f16>, 300>;  // 12 K-rows x 25 vec4<f16> padded (2400 B)
var<workgroup> sRed: array<vec4<f32>, 128>;// 16 ty x 8 tx (2048 B)
var<workgroup> smSkip: u32;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn reduce_mean_8_x4(tx: u32, ty: u32, v: vec4<f32>) -> vec4<f32> {
  let r = ty * 8u;
  sRed[r + tx] = v;
  workgroupBarrier();
  let sum = sRed[r] + sRed[r + 1u] + sRed[r + 2u] + sRed[r + 3u]
          + sRed[r + 4u] + sRed[r + 5u] + sRed[r + 6u] + sRed[r + 7u];
  workgroupBarrier();
  return sum * (1.0 / 96.0);
}

@compute @workgroup_size(8, 16)
fn nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 64u;
  if (baseVid >= params.numVerts) { return; }
  let tx = lid.x; // 0..7  (3 vec4s = 12 channels)
  let ty = lid.y; // 0..15 (4 verts)
  let tid = ty * 8u + tx;
  // Bodies are 64-vertex aligned, so bit 15 (isInactive) at baseVid is uniform across this 64-vert tile
  if (tid == 0u) {
    smSkip = bitcast<u32>(candPin[baseVid].w) & 0x8000u;
  }
  if (workgroupUniformLoad(&smSkip) != 0u) { return; }
  let vBase = ty * 4u;
  let vid0 = baseVid + vBase;
  let c0 = tx * 3u;

  // 1. Load 9D soft-clipped features for 64 vertices (first 64 threads load 1 vertex each!)
  if (tid < 64u) {
    let vid = baseVid + tid;
    let fOff = tid * 9u;
    var activeVert = false;
    var flags = 0u;
    if (vid < params.numVerts) {
      flags = bitcast<u32>(candPin[vid].w);
      activeVert = (flags & 0x8000u) == 0u;
    }
    if (activeVert) {
      let isPinned = (flags & 1u) != 0u;
      let g = (flags >> 1u) & 0x3fffu;
      let gs = groupState[g];
      let invRms = 1.0 / gs.w;
      let rg = rawGrad[vid].xyz;
      let hg = select(histGrad[vid].xyz, vec3<f32>(0.0), isPinned);
      let hu = select(histUpd[vid].xyz, vec3<f32>(0.0), isPinned);
      let s0 = max(exp(gs.x), F32_TINY);
      let s1 = max(exp(gs.y), F32_TINY);
      let s2 = max(exp(gs.z), F32_TINY);
      sFeat[fOff + 0u] = soft_clip(rg.x * invRms);
      sFeat[fOff + 1u] = soft_clip(rg.y * invRms);
      sFeat[fOff + 2u] = soft_clip(rg.z * invRms);
      sFeat[fOff + 3u] = soft_clip(hg.x * invRms);
      sFeat[fOff + 4u] = soft_clip(hg.y * invRms);
      sFeat[fOff + 5u] = soft_clip(hg.z * invRms);
      sFeat[fOff + 6u] = soft_clip(hu.x / s0);
      sFeat[fOff + 7u] = soft_clip(hu.y / s1);
      sFeat[fOff + 8u] = soft_clip(hu.z / s2);
    } else {
      for (var k = 0u; k < 9u; k = k + 1u) { sFeat[fOff + k] = 0.0; }
    }
  }
  // Cooperatively load W_ENC0_W (9 * 24 = 216 vec4<f16>) with 128 threads!
  {
    sW[(tid / 24u) * 25u + (tid % 24u)] = weights[WV_ENC0_W + tid];
    if (tid < 88u) {
      let i1 = tid + 128u;
      sW[(i1 / 24u) * 25u + (i1 % 24u)] = weights[WV_ENC0_W + i1];
    }
  }
  workgroupBarrier();

  // 2. input_encoder.0: Linear(9 -> 96) in FP32 + SiLU -> f16
  let b0A = vec4<f32>(weights[WV_ENC0_B + c0]);
  let b0B = vec4<f32>(weights[WV_ENC0_B + c0 + 1u]);
  let b0C = vec4<f32>(weights[WV_ENC0_B + c0 + 2u]);
  var tA0 = b0A; var tB0 = b0B; var tC0 = b0C;
  var tA1 = b0A; var tB1 = b0B; var tC1 = b0C;
  var tA2 = b0A; var tB2 = b0B; var tC2 = b0C;
  var tA3 = b0A; var tB3 = b0B; var tC3 = b0C;
  let f0 = (vBase + 0u) * 9u;
  let f1 = (vBase + 1u) * 9u;
  let f2 = (vBase + 2u) * 9u;
  let f3 = (vBase + 3u) * 9u;
  for (var k = 0u; k < 9u; k = k + 1u) {
    let wA = vec4<f32>(sW[k * 25u + c0]);
    let wB = vec4<f32>(sW[k * 25u + c0 + 1u]);
    let wC = vec4<f32>(sW[k * 25u + c0 + 2u]);
    let x0 = vec4<f32>(sFeat[f0 + k]);
    let x1 = vec4<f32>(sFeat[f1 + k]);
    let x2 = vec4<f32>(sFeat[f2 + k]);
    let x3 = vec4<f32>(sFeat[f3 + k]);
    tA0 = fma(x0, wA, tA0); tB0 = fma(x0, wB, tB0); tC0 = fma(x0, wC, tC0);
    tA1 = fma(x1, wA, tA1); tB1 = fma(x1, wB, tB1); tC1 = fma(x1, wC, tC1);
    tA2 = fma(x2, wA, tA2); tB2 = fma(x2, wB, tB2); tC2 = fma(x2, wC, tC2);
    tA3 = fma(x3, wA, tA3); tB3 = fma(x3, wB, tB3); tC3 = fma(x3, wC, tC3);
  }
  let eA0 = vec4<f16>(silu4(tA0)); let eB0 = vec4<f16>(silu4(tB0)); let eC0 = vec4<f16>(silu4(tC0));
  let eA1 = vec4<f16>(silu4(tA1)); let eB1 = vec4<f16>(silu4(tB1)); let eC1 = vec4<f16>(silu4(tC1));
  let eA2 = vec4<f16>(silu4(tA2)); let eB2 = vec4<f16>(silu4(tB2)); let eC2 = vec4<f16>(silu4(tC2));
  let eA3 = vec4<f16>(silu4(tA3)); let eB3 = vec4<f16>(silu4(tB3)); let eC3 = vec4<f16>(silu4(tC3));
  workgroupBarrier();

  // 3. input_encoder.2: Linear(96 -> 96) -> h0 (2D-tiled 4x12 f16 GEMM, BK=12)
  let b2A = weights[WV_ENC2_B + c0];
  let b2B = weights[WV_ENC2_B + c0 + 1u];
  let b2C = weights[WV_ENC2_B + c0 + 2u];
  var mA0 = b2A; var mB0 = b2B; var mC0 = b2C;
  var mA1 = b2A; var mB1 = b2B; var mC1 = b2C;
  var mA2 = b2A; var mB2 = b2B; var mC2 = b2C;
  var mA3 = b2A; var mB3 = b2B; var mC3 = b2C;

  let dst0 = (tid / 24u) * 25u + (tid % 24u);
  let i1 = tid + 128u;
  let dst1 = (i1 / 24u) * 25u + (i1 % 24u);
  let i2 = tid + 256u;
  let dst2 = (i2 / 24u) * 25u + (i2 % 24u);

  for (var kb = 0u; kb < 8u; kb = kb + 1u) {
    if (tx == kb) {
      sA[(vBase + 0u) * 3u + 0u] = eA0; sA[(vBase + 0u) * 3u + 1u] = eB0; sA[(vBase + 0u) * 3u + 2u] = eC0;
      sA[(vBase + 1u) * 3u + 0u] = eA1; sA[(vBase + 1u) * 3u + 1u] = eB1; sA[(vBase + 1u) * 3u + 2u] = eC1;
      sA[(vBase + 2u) * 3u + 0u] = eA2; sA[(vBase + 2u) * 3u + 1u] = eB2; sA[(vBase + 2u) * 3u + 2u] = eC2;
      sA[(vBase + 3u) * 3u + 0u] = eA3; sA[(vBase + 3u) * 3u + 1u] = eB3; sA[(vBase + 3u) * 3u + 2u] = eC3;
    }
    let wOff = WV_ENC2_W + kb * 288u;
    sW[dst0] = weights[wOff + tid];
    sW[dst1] = weights[wOff + i1];
    if (tid < 32u) { sW[dst2] = weights[wOff + i2]; }
    workgroupBarrier();

    for (var col = 0u; col < 3u; col = col + 1u) {
      let x0 = sA[(vBase + 0u) * 3u + col];
      let x1 = sA[(vBase + 1u) * 3u + col];
      let x2 = sA[(vBase + 2u) * 3u + col];
      let x3 = sA[(vBase + 3u) * 3u + col];
      let kr = col * 4u;
      {
        let wA = sW[(kr + 0u) * 25u + c0]; let wB = sW[(kr + 0u) * 25u + c0 + 1u]; let wC = sW[(kr + 0u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.x), wA, mA0); mB0 = fma(vec4<f16>(x0.x), wB, mB0); mC0 = fma(vec4<f16>(x0.x), wC, mC0);
        mA1 = fma(vec4<f16>(x1.x), wA, mA1); mB1 = fma(vec4<f16>(x1.x), wB, mB1); mC1 = fma(vec4<f16>(x1.x), wC, mC1);
        mA2 = fma(vec4<f16>(x2.x), wA, mA2); mB2 = fma(vec4<f16>(x2.x), wB, mB2); mC2 = fma(vec4<f16>(x2.x), wC, mC2);
        mA3 = fma(vec4<f16>(x3.x), wA, mA3); mB3 = fma(vec4<f16>(x3.x), wB, mB3); mC3 = fma(vec4<f16>(x3.x), wC, mC3);
      }
      {
        let wA = sW[(kr + 1u) * 25u + c0]; let wB = sW[(kr + 1u) * 25u + c0 + 1u]; let wC = sW[(kr + 1u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.y), wA, mA0); mB0 = fma(vec4<f16>(x0.y), wB, mB0); mC0 = fma(vec4<f16>(x0.y), wC, mC0);
        mA1 = fma(vec4<f16>(x1.y), wA, mA1); mB1 = fma(vec4<f16>(x1.y), wB, mB1); mC1 = fma(vec4<f16>(x1.y), wC, mC1);
        mA2 = fma(vec4<f16>(x2.y), wA, mA2); mB2 = fma(vec4<f16>(x2.y), wB, mB2); mC2 = fma(vec4<f16>(x2.y), wC, mC2);
        mA3 = fma(vec4<f16>(x3.y), wA, mA3); mB3 = fma(vec4<f16>(x3.y), wB, mB3); mC3 = fma(vec4<f16>(x3.y), wC, mC3);
      }
      {
        let wA = sW[(kr + 2u) * 25u + c0]; let wB = sW[(kr + 2u) * 25u + c0 + 1u]; let wC = sW[(kr + 2u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.z), wA, mA0); mB0 = fma(vec4<f16>(x0.z), wB, mB0); mC0 = fma(vec4<f16>(x0.z), wC, mC0);
        mA1 = fma(vec4<f16>(x1.z), wA, mA1); mB1 = fma(vec4<f16>(x1.z), wB, mB1); mC1 = fma(vec4<f16>(x1.z), wC, mC1);
        mA2 = fma(vec4<f16>(x2.z), wA, mA2); mB2 = fma(vec4<f16>(x2.z), wB, mB2); mC2 = fma(vec4<f16>(x2.z), wC, mC2);
        mA3 = fma(vec4<f16>(x3.z), wA, mA3); mB3 = fma(vec4<f16>(x3.z), wB, mB3); mC3 = fma(vec4<f16>(x3.z), wC, mC3);
      }
      {
        let wA = sW[(kr + 3u) * 25u + c0]; let wB = sW[(kr + 3u) * 25u + c0 + 1u]; let wC = sW[(kr + 3u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.w), wA, mA0); mB0 = fma(vec4<f16>(x0.w), wB, mB0); mC0 = fma(vec4<f16>(x0.w), wC, mC0);
        mA1 = fma(vec4<f16>(x1.w), wA, mA1); mB1 = fma(vec4<f16>(x1.w), wB, mB1); mC1 = fma(vec4<f16>(x1.w), wC, mC1);
        mA2 = fma(vec4<f16>(x2.w), wA, mA2); mB2 = fma(vec4<f16>(x2.w), wB, mB2); mC2 = fma(vec4<f16>(x2.w), wC, mC2);
        mA3 = fma(vec4<f16>(x3.w), wA, mA3); mB3 = fma(vec4<f16>(x3.w), wB, mB3); mC3 = fma(vec4<f16>(x3.w), wC, mC3);
      }
    }
    workgroupBarrier();
  }

  // 4. blocks.0.norm1: LayerNorm(h0) strictly in FP32 -> store h0 & v as vec4<f16>
  let hA0 = vec4<f32>(mA0); let hB0 = vec4<f32>(mB0); let hC0 = vec4<f32>(mC0);
  let hA1 = vec4<f32>(mA1); let hB1 = vec4<f32>(mB1); let hC1 = vec4<f32>(mC1);
  let hA2 = vec4<f32>(mA2); let hB2 = vec4<f32>(mB2); let hC2 = vec4<f32>(mC2);
  let hA3 = vec4<f32>(mA3); let hB3 = vec4<f32>(mB3); let hC3 = vec4<f32>(mC3);

  let ones = vec4<f32>(1.0);
  let mean = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(hA0 + hB0 + hC0, ones), dot(hA1 + hB1 + hC1, ones),
    dot(hA2 + hB2 + hC2, ones), dot(hA3 + hB3 + hC3, ones),
  ));
  let dA0 = hA0 - mean.x; let dB0 = hB0 - mean.x; let dC0 = hC0 - mean.x;
  let dA1 = hA1 - mean.y; let dB1 = hB1 - mean.y; let dC1 = hC1 - mean.y;
  let dA2 = hA2 - mean.z; let dB2 = hB2 - mean.z; let dC2 = hC2 - mean.z;
  let dA3 = hA3 - mean.w; let dB3 = hB3 - mean.w; let dC3 = hC3 - mean.w;
  let variance = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(dA0, dA0) + dot(dB0, dB0) + dot(dC0, dC0),
    dot(dA1, dA1) + dot(dB1, dB1) + dot(dC1, dC1),
    dot(dA2, dA2) + dot(dB2, dB2) + dot(dC2, dC2),
    dot(dA3, dA3) + dot(dB3, dB3) + dot(dC3, dC3),
  ));
  let inv = inverseSqrt(variance + vec4<f32>(LN_EPS));
  let nwA = vec4<f32>(weights[WV_NORM1_W + c0]); let nbA = vec4<f32>(weights[WV_NORM1_B + c0]);
  let nwB = vec4<f32>(weights[WV_NORM1_W + c0 + 1u]); let nbB = vec4<f32>(weights[WV_NORM1_B + c0 + 1u]);
  let nwC = vec4<f32>(weights[WV_NORM1_W + c0 + 2u]); let nbC = vec4<f32>(weights[WV_NORM1_B + c0 + 2u]);

  let vBufBase = params.numVerts * 24u;
  if (vid0 + 0u < params.numVerts) {
    let o = (vid0 + 0u) * 24u + c0;
    h0AndV[o] = mA0; h0AndV[o + 1u] = mB0; h0AndV[o + 2u] = mC0;
    h0AndV[vBufBase + o] = vec4<f16>(dA0 * inv.x * nwA + nbA);
    h0AndV[vBufBase + o + 1u] = vec4<f16>(dB0 * inv.x * nwB + nbB);
    h0AndV[vBufBase + o + 2u] = vec4<f16>(dC0 * inv.x * nwC + nbC);
  }
  if (vid0 + 1u < params.numVerts) {
    let o = (vid0 + 1u) * 24u + c0;
    h0AndV[o] = mA1; h0AndV[o + 1u] = mB1; h0AndV[o + 2u] = mC1;
    h0AndV[vBufBase + o] = vec4<f16>(dA1 * inv.y * nwA + nbA);
    h0AndV[vBufBase + o + 1u] = vec4<f16>(dB1 * inv.y * nwB + nbB);
    h0AndV[vBufBase + o + 2u] = vec4<f16>(dC1 * inv.y * nwC + nbC);
  }
  if (vid0 + 2u < params.numVerts) {
    let o = (vid0 + 2u) * 24u + c0;
    h0AndV[o] = mA2; h0AndV[o + 1u] = mB2; h0AndV[o + 2u] = mC2;
    h0AndV[vBufBase + o] = vec4<f16>(dA2 * inv.z * nwA + nbA);
    h0AndV[vBufBase + o + 1u] = vec4<f16>(dB2 * inv.z * nwB + nbB);
    h0AndV[vBufBase + o + 2u] = vec4<f16>(dC2 * inv.z * nwC + nbC);
  }
  if (vid0 + 3u < params.numVerts) {
    let o = (vid0 + 3u) * 24u + c0;
    h0AndV[o] = mA3; h0AndV[o + 1u] = mB3; h0AndV[o + 2u] = mC3;
    h0AndV[vBufBase + o] = vec4<f16>(dA3 * inv.w * nwA + nbA);
    h0AndV[vBufBase + o + 1u] = vec4<f16>(dB3 * inv.w * nwB + nbB);
    h0AndV[vBufBase + o + 2u] = vec4<f16>(dC3 * inv.w * nwC + nbC);
  }
}

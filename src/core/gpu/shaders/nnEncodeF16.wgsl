// FP16-accelerated 2D register-tiled 2x12 double-buffered Stage 2 (nn_encode) when `shader-f16` is supported.
// @workgroup_size(8, 16) = 128 threads, 32 vertices/workgroup (2x workgroup occupancy, half live registers).
// Input feature extraction, SiLU, and LayerNorm stats stay strictly in FP32; hidden linear
// weights and activations use f16 for 2x bandwidth + 2x ALU throughput.
// Shared memory: sFeat[32*9] (1.15 KB) + sA[2*96] f16 (1.5 KB) + sW[2*300] f16 (4.8 KB)
//              + sRed[128] vec2<f32> (1.0 KB) = 8.5 KB <= 16 KB baseline!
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

var<workgroup> sFeat: array<f32, 288>;      // 32 verts x 9 features (1152 B)
var<workgroup> sA: array<vec4<f16>, 192>;   // double-buffered 2 x (32 verts x 3 vec4<f16>) (1536 B)
var<workgroup> sW: array<vec4<f16>, 600>;   // double-buffered 2 x (12 K-rows x 25 vec4<f16>) (4800 B)
var<workgroup> sRed: array<vec2<f32>, 128>; // 16 ty x 8 tx (1024 B)
var<workgroup> smSkip: u32;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn reduce_mean_8_x2(tx: u32, ty: u32, v: vec2<f32>) -> vec2<f32> {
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
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 32u;
  if (baseVid >= params.numVerts) { return; }
  let tx = lid.x; // 0..7  (3 vec4s = 12 channels)
  let ty = lid.y; // 0..15 (2 verts)
  let tid = ty * 8u + tx;
  // Bodies are 64-vertex aligned (divisible by 32), so bit 15 (isInactive) at baseVid is uniform across this tile
  if (tid == 0u) {
    smSkip = bitcast<u32>(candPin[baseVid].w) & 0x8000u;
  }
  if (workgroupUniformLoad(&smSkip) != 0u) { return; }
  let vBase = ty * 2u;
  let vid0 = baseVid + vBase;
  let c0 = tx * 3u;

  // 1. Load 9D soft-clipped features for 32 vertices
  if (tid < 32u) {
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
  // Cooperatively load W_ENC0_W (9 * 24 = 216 vec4<f16>) into sW slot 0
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
  let f0 = (vBase + 0u) * 9u;
  let f1 = (vBase + 1u) * 9u;
  for (var k = 0u; k < 9u; k = k + 1u) {
    let wA = vec4<f32>(sW[k * 25u + c0]);
    let wB = vec4<f32>(sW[k * 25u + c0 + 1u]);
    let wC = vec4<f32>(sW[k * 25u + c0 + 2u]);
    let x0 = vec4<f32>(sFeat[f0 + k]);
    let x1 = vec4<f32>(sFeat[f1 + k]);
    tA0 = fma(x0, wA, tA0); tB0 = fma(x0, wB, tB0); tC0 = fma(x0, wC, tC0);
    tA1 = fma(x1, wA, tA1); tB1 = fma(x1, wB, tB1); tC1 = fma(x1, wC, tC1);
  }
  let eA0 = vec4<f16>(silu4(tA0)); let eB0 = vec4<f16>(silu4(tB0)); let eC0 = vec4<f16>(silu4(tC0));
  let eA1 = vec4<f16>(silu4(tA1)); let eB1 = vec4<f16>(silu4(tB1)); let eC1 = vec4<f16>(silu4(tC1));
  workgroupBarrier();

  // 3. input_encoder.2: Linear(96 -> 96) -> h0 (2D-tiled 2x12 double-buffered f16 GEMM, BK=12)
  let b2A = weights[WV_ENC2_B + c0];
  let b2B = weights[WV_ENC2_B + c0 + 1u];
  let b2C = weights[WV_ENC2_B + c0 + 2u];
  var mA0 = b2A; var mB0 = b2B; var mC0 = b2C;
  var mA1 = b2A; var mB1 = b2B; var mC1 = b2C;

  let dst0 = (tid / 24u) * 25u + (tid % 24u);
  let i1 = tid + 128u;
  let dst1 = (i1 / 24u) * 25u + (i1 % 24u);
  let i2 = tid + 256u;
  let dst2 = (i2 / 24u) * 25u + (i2 % 24u);

  for (var kb = 0u; kb < 8u; kb = kb + 1u) {
    let buf = kb & 1u;
    let aOff = buf * 96u;
    let wSlot = buf * 300u;
    if (tx == kb) {
      sA[aOff + (vBase + 0u) * 3u + 0u] = eA0; sA[aOff + (vBase + 0u) * 3u + 1u] = eB0; sA[aOff + (vBase + 0u) * 3u + 2u] = eC0;
      sA[aOff + (vBase + 1u) * 3u + 0u] = eA1; sA[aOff + (vBase + 1u) * 3u + 1u] = eB1; sA[aOff + (vBase + 1u) * 3u + 2u] = eC1;
    }
    let wOff = WV_ENC2_W + kb * 288u;
    sW[wSlot + dst0] = weights[wOff + tid];
    sW[wSlot + dst1] = weights[wOff + i1];
    if (tid < 32u) { sW[wSlot + dst2] = weights[wOff + i2]; }
    workgroupBarrier();

    for (var col = 0u; col < 3u; col = col + 1u) {
      let x0 = sA[aOff + (vBase + 0u) * 3u + col];
      let x1 = sA[aOff + (vBase + 1u) * 3u + col];
      let kr = col * 4u;
      {
        let wA = sW[wSlot + (kr + 0u) * 25u + c0]; let wB = sW[wSlot + (kr + 0u) * 25u + c0 + 1u]; let wC = sW[wSlot + (kr + 0u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.x), wA, mA0); mB0 = fma(vec4<f16>(x0.x), wB, mB0); mC0 = fma(vec4<f16>(x0.x), wC, mC0);
        mA1 = fma(vec4<f16>(x1.x), wA, mA1); mB1 = fma(vec4<f16>(x1.x), wB, mB1); mC1 = fma(vec4<f16>(x1.x), wC, mC1);
      }
      {
        let wA = sW[wSlot + (kr + 1u) * 25u + c0]; let wB = sW[wSlot + (kr + 1u) * 25u + c0 + 1u]; let wC = sW[wSlot + (kr + 1u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.y), wA, mA0); mB0 = fma(vec4<f16>(x0.y), wB, mB0); mC0 = fma(vec4<f16>(x0.y), wC, mC0);
        mA1 = fma(vec4<f16>(x1.y), wA, mA1); mB1 = fma(vec4<f16>(x1.y), wB, mB1); mC1 = fma(vec4<f16>(x1.y), wC, mC1);
      }
      {
        let wA = sW[wSlot + (kr + 2u) * 25u + c0]; let wB = sW[wSlot + (kr + 2u) * 25u + c0 + 1u]; let wC = sW[wSlot + (kr + 2u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.z), wA, mA0); mB0 = fma(vec4<f16>(x0.z), wB, mB0); mC0 = fma(vec4<f16>(x0.z), wC, mC0);
        mA1 = fma(vec4<f16>(x1.z), wA, mA1); mB1 = fma(vec4<f16>(x1.z), wB, mB1); mC1 = fma(vec4<f16>(x1.z), wC, mC1);
      }
      {
        let wA = sW[wSlot + (kr + 3u) * 25u + c0]; let wB = sW[wSlot + (kr + 3u) * 25u + c0 + 1u]; let wC = sW[wSlot + (kr + 3u) * 25u + c0 + 2u];
        mA0 = fma(vec4<f16>(x0.w), wA, mA0); mB0 = fma(vec4<f16>(x0.w), wB, mB0); mC0 = fma(vec4<f16>(x0.w), wC, mC0);
        mA1 = fma(vec4<f16>(x1.w), wA, mA1); mB1 = fma(vec4<f16>(x1.w), wB, mB1); mC1 = fma(vec4<f16>(x1.w), wC, mC1);
      }
    }
  }
  workgroupBarrier();

  // 4. blocks.0.norm1: LayerNorm(h0) strictly in FP32 -> store h0 & v as vec4<f16>
  let hA0 = vec4<f32>(mA0); let hB0 = vec4<f32>(mB0); let hC0 = vec4<f32>(mC0);
  let hA1 = vec4<f32>(mA1); let hB1 = vec4<f32>(mB1); let hC1 = vec4<f32>(mC1);

  let ones = vec4<f32>(1.0);
  let mean = reduce_mean_8_x2(tx, ty, vec2<f32>(
    dot(hA0 + hB0 + hC0, ones),
    dot(hA1 + hB1 + hC1, ones),
  ));
  let dA0 = hA0 - mean.x; let dB0 = hB0 - mean.x; let dC0 = hC0 - mean.x;
  let dA1 = hA1 - mean.y; let dB1 = hB1 - mean.y; let dC1 = hC1 - mean.y;
  let variance = reduce_mean_8_x2(tx, ty, vec2<f32>(
    dot(dA0, dA0) + dot(dB0, dB0) + dot(dC0, dC0),
    dot(dA1, dA1) + dot(dB1, dB1) + dot(dC1, dC1),
  ));
  let inv = inverseSqrt(variance + vec2<f32>(LN_EPS));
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
}

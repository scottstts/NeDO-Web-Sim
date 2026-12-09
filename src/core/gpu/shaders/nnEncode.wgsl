// Stage 2 of NeDO GNN (2D register-tiled 4x8 GEMM, 32 vertices/workgroup, FP32):
// 9D soft-clipped features -> input_encoder(9->96->96, SiLU) -> norm1 -> vec4-packed h0 & v.
// @workgroup_size(12, 8) = 96 threads: tx=0..11 owns 2 vec4s (8 channels), ty=0..7 owns 4 vertices.
// Shared memory: sFeat[32*9] (1.15 KB) + sA[32*4] (2 KB) + sW[16*25] padded (6.4 KB) = 9.55 KB <= 16 KB.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
}

const F32_TINY: f32 = 1.17549435e-38;
const LN_EPS: f32 = 1e-5;

// Offsets in vec4<f32> units (element offset / 4):
const WV_ENC0_W: u32 = 0u;      // 0 / 4      (9 * 24)
const WV_ENC0_B: u32 = 216u;    // 864 / 4    (24)
const WV_ENC2_W: u32 = 240u;    // 960 / 4    (96 * 24)
const WV_ENC2_B: u32 = 2544u;   // 10176 / 4  (24)
const WV_NORM1_W: u32 = 2568u;  // 10272 / 4  (24)
const WV_NORM1_B: u32 = 2592u;  // 10368 / 4  (24)

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> histGrad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> histUpd: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> groupState: array<vec4<f32>>; // xyz=logScale, w=rms
@group(0) @binding(6) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> h0AndV: array<vec4<f32>>;

var<workgroup> sFeat: array<f32, 288>;    // 32 verts x 9 features (1152 B)
var<workgroup> sA: array<vec4<f32>, 128>; // 32 verts x 4 vec4s (BK=16, 2048 B)
var<workgroup> sW: array<vec4<f32>, 400>; // 16 K-rows x 25 vec4s padded (6400 B), reused for LN
var<workgroup> smSkip: u32;

fn soft_clip(x: f32) -> f32 {
  return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn reduce_mean_12_x4(tx: u32, ty: u32, v: vec4<f32>) -> vec4<f32> {
  let r = ty * 12u;
  sW[r + tx] = v;
  workgroupBarrier();
  let sum = sW[r + 0u] + sW[r + 1u] + sW[r + 2u] + sW[r + 3u]
          + sW[r + 4u] + sW[r + 5u] + sW[r + 6u] + sW[r + 7u]
          + sW[r + 8u] + sW[r + 9u] + sW[r + 10u] + sW[r + 11u];
  workgroupBarrier();
  return sum * (1.0 / 96.0);
}

@compute @workgroup_size(12, 8)
fn nn_encode(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 32u;
  if (baseVid >= params.numVerts) { return; }
  let tx = lid.x; // 0..11 (2 vec4s = 8 channels)
  let ty = lid.y; // 0..7  (4 verts)
  let tid = ty * 12u + tx;
  // Bodies are 64-vertex aligned, so bit 15 (isInactive) at baseVid is uniform across this 32-vert tile
  if (tid == 0u) {
    smSkip = bitcast<u32>(candPin[baseVid].w) & 0x8000u;
  }
  if (workgroupUniformLoad(&smSkip) != 0u) { return; }
  let vBase = ty * 4u;
  let vid0 = baseVid + vBase;
  let c0 = tx * 2u;

  // 1. Load 9D soft-clipped features for 32 vertices (first 32 threads load 1 vertex each!)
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
  // Cooperatively load W_ENC0_W (9 * 24 = 216 vec4s) into sW with 96 threads!
  {
    let r0 = tid / 24u; let col0 = tid % 24u;
    sW[r0 * 25u + col0] = weights[WV_ENC0_W + tid];
    let i1 = tid + 96u;
    sW[(i1 / 24u) * 25u + (i1 % 24u)] = weights[WV_ENC0_W + i1];
    if (tid < 24u) {
      sW[8u * 25u + tid] = weights[WV_ENC0_W + 192u + tid];
    }
  }
  workgroupBarrier();

  // 2. input_encoder.0: Linear(9 -> 96) + SiLU
  let b0A = weights[WV_ENC0_B + c0];
  let b0B = weights[WV_ENC0_B + c0 + 1u];
  var eA0 = b0A; var eB0 = b0B;
  var eA1 = b0A; var eB1 = b0B;
  var eA2 = b0A; var eB2 = b0B;
  var eA3 = b0A; var eB3 = b0B;
  let f0 = (vBase + 0u) * 9u;
  let f1 = (vBase + 1u) * 9u;
  let f2 = (vBase + 2u) * 9u;
  let f3 = (vBase + 3u) * 9u;
  for (var k = 0u; k < 9u; k = k + 1u) {
    let wA = sW[k * 25u + c0];
    let wB = sW[k * 25u + c0 + 1u];
    let x0 = vec4<f32>(sFeat[f0 + k]);
    let x1 = vec4<f32>(sFeat[f1 + k]);
    let x2 = vec4<f32>(sFeat[f2 + k]);
    let x3 = vec4<f32>(sFeat[f3 + k]);
    eA0 = fma(x0, wA, eA0); eB0 = fma(x0, wB, eB0);
    eA1 = fma(x1, wA, eA1); eB1 = fma(x1, wB, eB1);
    eA2 = fma(x2, wA, eA2); eB2 = fma(x2, wB, eB2);
    eA3 = fma(x3, wA, eA3); eB3 = fma(x3, wB, eB3);
  }
  eA0 = silu4(eA0); eB0 = silu4(eB0);
  eA1 = silu4(eA1); eB1 = silu4(eB1);
  eA2 = silu4(eA2); eB2 = silu4(eB2);
  eA3 = silu4(eA3); eB3 = silu4(eB3);
  workgroupBarrier();

  // 3. input_encoder.2: Linear(96 -> 96) -> h0 (2D-tiled 4x8 GEMM, BK=16)
  let b2A = weights[WV_ENC2_B + c0];
  let b2B = weights[WV_ENC2_B + c0 + 1u];
  var hA0 = b2A; var hB0 = b2B;
  var hA1 = b2A; var hB1 = b2B;
  var hA2 = b2A; var hB2 = b2B;
  var hA3 = b2A; var hB3 = b2B;

  let row0 = tid / 24u; let col0 = tid % 24u;
  let dst0 = row0 * 25u + col0;
  let dst1 = (row0 + 4u) * 25u + col0;
  let dst2 = (row0 + 8u) * 25u + col0;
  let dst3 = (row0 + 12u) * 25u + col0;

  for (var kb = 0u; kb < 6u; kb = kb + 1u) {
    if (tx >= kb * 2u && tx < kb * 2u + 2u) {
      let col = (tx - kb * 2u) * 2u;
      sA[(vBase + 0u) * 4u + col] = eA0; sA[(vBase + 0u) * 4u + col + 1u] = eB0;
      sA[(vBase + 1u) * 4u + col] = eA1; sA[(vBase + 1u) * 4u + col + 1u] = eB1;
      sA[(vBase + 2u) * 4u + col] = eA2; sA[(vBase + 2u) * 4u + col + 1u] = eB2;
      sA[(vBase + 3u) * 4u + col] = eA3; sA[(vBase + 3u) * 4u + col + 1u] = eB3;
    }
    let wOff = WV_ENC2_W + kb * 384u + tid;
    sW[dst0] = weights[wOff + 0u];
    sW[dst1] = weights[wOff + 96u];
    sW[dst2] = weights[wOff + 192u];
    sW[dst3] = weights[wOff + 288u];
    workgroupBarrier();

    for (var col = 0u; col < 4u; col = col + 1u) {
      let x0 = sA[(vBase + 0u) * 4u + col];
      let x1 = sA[(vBase + 1u) * 4u + col];
      let x2 = sA[(vBase + 2u) * 4u + col];
      let x3 = sA[(vBase + 3u) * 4u + col];
      let kr = col * 4u;
      {
        let wA = sW[(kr + 0u) * 25u + c0]; let wB = sW[(kr + 0u) * 25u + c0 + 1u];
        hA0 = fma(vec4<f32>(x0.x), wA, hA0); hB0 = fma(vec4<f32>(x0.x), wB, hB0);
        hA1 = fma(vec4<f32>(x1.x), wA, hA1); hB1 = fma(vec4<f32>(x1.x), wB, hB1);
        hA2 = fma(vec4<f32>(x2.x), wA, hA2); hB2 = fma(vec4<f32>(x2.x), wB, hB2);
        hA3 = fma(vec4<f32>(x3.x), wA, hA3); hB3 = fma(vec4<f32>(x3.x), wB, hB3);
      }
      {
        let wA = sW[(kr + 1u) * 25u + c0]; let wB = sW[(kr + 1u) * 25u + c0 + 1u];
        hA0 = fma(vec4<f32>(x0.y), wA, hA0); hB0 = fma(vec4<f32>(x0.y), wB, hB0);
        hA1 = fma(vec4<f32>(x1.y), wA, hA1); hB1 = fma(vec4<f32>(x1.y), wB, hB1);
        hA2 = fma(vec4<f32>(x2.y), wA, hA2); hB2 = fma(vec4<f32>(x2.y), wB, hB2);
        hA3 = fma(vec4<f32>(x3.y), wA, hA3); hB3 = fma(vec4<f32>(x3.y), wB, hB3);
      }
      {
        let wA = sW[(kr + 2u) * 25u + c0]; let wB = sW[(kr + 2u) * 25u + c0 + 1u];
        hA0 = fma(vec4<f32>(x0.z), wA, hA0); hB0 = fma(vec4<f32>(x0.z), wB, hB0);
        hA1 = fma(vec4<f32>(x1.z), wA, hA1); hB1 = fma(vec4<f32>(x1.z), wB, hB1);
        hA2 = fma(vec4<f32>(x2.z), wA, hA2); hB2 = fma(vec4<f32>(x2.z), wB, hB2);
        hA3 = fma(vec4<f32>(x3.z), wA, hA3); hB3 = fma(vec4<f32>(x3.z), wB, hB3);
      }
      {
        let wA = sW[(kr + 3u) * 25u + c0]; let wB = sW[(kr + 3u) * 25u + c0 + 1u];
        hA0 = fma(vec4<f32>(x0.w), wA, hA0); hB0 = fma(vec4<f32>(x0.w), wB, hB0);
        hA1 = fma(vec4<f32>(x1.w), wA, hA1); hB1 = fma(vec4<f32>(x1.w), wB, hB1);
        hA2 = fma(vec4<f32>(x2.w), wA, hA2); hB2 = fma(vec4<f32>(x2.w), wB, hB2);
        hA3 = fma(vec4<f32>(x3.w), wA, hA3); hB3 = fma(vec4<f32>(x3.w), wB, hB3);
      }
    }
    workgroupBarrier();
  }

  // 4. blocks.0.norm1: LayerNorm(h0) -> v
  let ones = vec4<f32>(1.0);
  let mean = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(hA0 + hB0, ones), dot(hA1 + hB1, ones), dot(hA2 + hB2, ones), dot(hA3 + hB3, ones),
  ));
  let dA0 = hA0 - mean.x; let dB0 = hB0 - mean.x;
  let dA1 = hA1 - mean.y; let dB1 = hB1 - mean.y;
  let dA2 = hA2 - mean.z; let dB2 = hB2 - mean.z;
  let dA3 = hA3 - mean.w; let dB3 = hB3 - mean.w;
  let variance = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(dA0, dA0) + dot(dB0, dB0), dot(dA1, dA1) + dot(dB1, dB1),
    dot(dA2, dA2) + dot(dB2, dB2), dot(dA3, dA3) + dot(dB3, dB3),
  ));
  let inv = inverseSqrt(variance + vec4<f32>(LN_EPS));
  let nwA = weights[WV_NORM1_W + c0]; let nbA = weights[WV_NORM1_B + c0];
  let nwB = weights[WV_NORM1_W + c0 + 1u]; let nbB = weights[WV_NORM1_B + c0 + 1u];

  let vBufBase = params.numVerts * 24u;
  if (vid0 + 0u < params.numVerts) {
    let o = (vid0 + 0u) * 24u + c0;
    h0AndV[o] = hA0; h0AndV[o + 1u] = hB0;
    h0AndV[vBufBase + o] = dA0 * inv.x * nwA + nbA;
    h0AndV[vBufBase + o + 1u] = dB0 * inv.x * nwB + nbB;
  }
  if (vid0 + 1u < params.numVerts) {
    let o = (vid0 + 1u) * 24u + c0;
    h0AndV[o] = hA1; h0AndV[o + 1u] = hB1;
    h0AndV[vBufBase + o] = dA1 * inv.y * nwA + nbA;
    h0AndV[vBufBase + o + 1u] = dB1 * inv.y * nwB + nbB;
  }
  if (vid0 + 2u < params.numVerts) {
    let o = (vid0 + 2u) * 24u + c0;
    h0AndV[o] = hA2; h0AndV[o + 1u] = hB2;
    h0AndV[vBufBase + o] = dA2 * inv.z * nwA + nbA;
    h0AndV[vBufBase + o + 1u] = dB2 * inv.z * nwB + nbB;
  }
  if (vid0 + 3u < params.numVerts) {
    let o = (vid0 + 3u) * 24u + c0;
    h0AndV[o] = hA3; h0AndV[o + 1u] = hB3;
    h0AndV[vBufBase + o] = dA3 * inv.w * nwA + nbA;
    h0AndV[vBufBase + o + 1u] = dB3 * inv.w * nwB + nbB;
  }
}

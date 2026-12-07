// Stage 3 of NeDO GNN: Neighbor mean aggregation + MeanGraphBlock(96->384->96 GELU)
// + output_norm + direction_head(96->96->3, tanh) + striped group pool accumulation.
// 1 workgroup of 96 threads = 1 vertex (zero register spills, 100% coalesced reads!).
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
}

const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

const W_PROJ_W: u32 = 10464u;
const W_PROJ_B: u32 = 19680u;
const W_NORM2_W: u32 = 19776u;
const W_NORM2_B: u32 = 19872u;
const W_MLP0_W: u32 = 19968u;
const W_MLP0_B: u32 = 56832u;
const W_MLP2_W: u32 = 57216u;
const W_MLP2_B: u32 = 94080u;
const W_OUTNORM_W: u32 = 94176u;
const W_OUTNORM_B: u32 = 94272u;
const W_DIR0_W: u32 = 94368u;
const W_DIR0_B: u32 = 103584u;
const W_DIR2_W: u32 = 103680u;
const W_DIR2_B: u32 = 103968u;

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> h0AndV: array<f32>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> direction: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> poolBuckets: array<atomic<u32>>;

var<workgroup> smem: array<f32, 96>;
var<workgroup> smem2: array<f32, 96>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7)
fn erf_approx(x: f32) -> f32 {
  let signVal = select(1.0, -1.0, x < 0.0);
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return signVal * (1.0 - poly * exp(-ax * ax));
}

fn gelu_exact(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erf_approx(x * INV_SQRT2));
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

fn atomic_add_pool(idx: u32, delta: f32) {
  var oldBits = atomicLoad(&poolBuckets[idx]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&poolBuckets[idx], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(96)
fn nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let vid = wgId.y * params.wgStride + wgId.x;
  if (vid >= params.numVerts) { return; }
  let c = lid.x;

  // 1. Neighbor mean aggregation of v = norm1(h0)
  let vBase = params.numVerts * 96u;
  let rStart = graphRowPtr[vid];
  let rEnd = graphRowPtr[vid + 1u];
  let deg = max(rEnd - rStart, 1u);
  var mSum = 0.0;
  for (var e = rStart; e < rEnd; e = e + 1u) {
    let nbr = graphColIdx[e];
    mSum = mSum + h0AndV[vBase + nbr * 96u + c];
  }
  smem[c] = mSum / f32(deg);
  workgroupBarrier();

  // 2. r = h0 + projection(mean)
  var r = h0AndV[vid * 96u + c] + weights[W_PROJ_B + c];
  for (var k = 0u; k < 96u; k = k + 1u) {
    r = fma(smem[k], weights[W_PROJ_W + k * 96u + c], r);
  }
  workgroupBarrier();

  // 3. norm2(r) -> stored in smem2[0..95]
  let meanR = reduce_mean_96(c, r);
  let diffR = r - meanR;
  let varR = reduce_mean_96(c, diffR * diffR);
  let n2 = diffR * inverseSqrt(varR + LN_EPS) * weights[W_NORM2_W + c] + weights[W_NORM2_B + c];
  smem2[c] = n2;
  workgroupBarrier();

  // 4. MLP: Linear(96 -> 384, GELU) -> Linear(384 -> 96) + r, in 4 slices of 96!
  var x = r + weights[W_MLP2_B + c];
  for (var slice = 0u; slice < 4u; slice = slice + 1u) {
    let outIdx = slice * 96u + c;
    var h = weights[W_MLP0_B + outIdx];
    for (var k = 0u; k < 96u; k = k + 1u) {
      h = fma(smem2[k], weights[W_MLP0_W + k * 384u + outIdx], h);
    }
    smem[c] = gelu_exact(h);
    workgroupBarrier();

    let wBase = W_MLP2_W + slice * 96u * 96u;
    for (var k = 0u; k < 96u; k = k + 1u) {
      x = fma(smem[k], weights[wBase + k * 96u + c], x);
    }
    workgroupBarrier();
  }

  // 5. output_norm(x) -> z
  let meanX = reduce_mean_96(c, x);
  let diffX = x - meanX;
  let varX = reduce_mean_96(c, diffX * diffX);
  let z = diffX * inverseSqrt(varX + LN_EPS) * weights[W_OUTNORM_W + c] + weights[W_OUTNORM_B + c];
  smem2[c] = z;
  workgroupBarrier();

  // 6. Accumulate z into striped group pool bucket (32 buckets/group => minimal contention)
  let flags = bitcast<u32>(candPin[vid].w);
  let g = (flags >> 1u) & 0x3fffffffu;
  let bucket = vid % params.poolBuckets;
  atomic_add_pool((g * params.poolBuckets + bucket) * 96u + c, z);

  // 7. direction_head: Linear(96 -> 96, SiLU) -> Linear(96 -> 3, tanh)
  var d0 = weights[W_DIR0_B + c];
  for (var k = 0u; k < 96u; k = k + 1u) {
    d0 = fma(smem2[k], weights[W_DIR0_W + k * 96u + c], d0);
  }
  smem[c] = silu(d0);
  workgroupBarrier();

  if (c < 3u) {
    var d1 = weights[W_DIR2_B + c];
    for (var k = 0u; k < 96u; k = k + 1u) {
      d1 = fma(smem[k], weights[W_DIR2_W + k * 3u + c], d1);
    }
    smem2[c] = tanh(d1);
  }
  workgroupBarrier();

  if (c == 0u) {
    direction[vid] = vec4<f32>(smem2[0], smem2[1], smem2[2], 0.0);
  }
}

// Stage 3 of NeDO GNN (4-vertex vectorized): Neighbor mean + MeanGraphBlock(96->384->96 GELU)
// + output_norm + direction_head(96->96->3, tanh) + coalesced striped group pool.
// 1 workgroup of 96 threads processes 4 vertices simultaneously (vec4<f32>), cutting weight
// memory traffic by 4x and pool atomics by up to 4x!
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

var<workgroup> smem: array<vec4<f32>, 96>;
var<workgroup> smem2: array<vec4<f32>, 96>;

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

fn erf_approx4(x: vec4<f32>) -> vec4<f32> {
  let signVal = select(vec4<f32>(1.0), vec4<f32>(-1.0), x < vec4<f32>(0.0));
  let ax = abs(x);
  let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return signVal * (vec4<f32>(1.0) - poly * exp(-ax * ax));
}

fn gelu_exact4(x: vec4<f32>) -> vec4<f32> {
  return 0.5 * x * (vec4<f32>(1.0) + erf_approx4(x * INV_SQRT2));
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

fn atomic_add_pool(idx: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&poolBuckets[idx]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&poolBuckets[idx], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn agg_neighbor_mean(vid: u32, c: u32, vBase: u32) -> f32 {
  if (vid >= params.numVerts) { return 0.0; }
  let rStart = graphRowPtr[vid];
  let rEnd = graphRowPtr[vid + 1u];
  let deg = max(rEnd - rStart, 1u);
  var mSum = 0.0;
  for (var e = rStart; e < rEnd; e = e + 1u) {
    let nbr = graphColIdx[e];
    mSum = mSum + h0AndV[vBase + nbr * 96u + c];
  }
  return mSum / f32(deg);
}

fn load_h0(vid: u32, c: u32) -> f32 {
  if (vid >= params.numVerts) { return 0.0; }
  return h0AndV[vid * 96u + c];
}

@compute @workgroup_size(96)
fn nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 4u;
  if (baseVid >= params.numVerts) { return; }
  let c = lid.x;

  // 1. Neighbor mean aggregation for 4 vertices
  let vBase = params.numVerts * 96u;
  smem[c] = vec4<f32>(
    agg_neighbor_mean(baseVid, c, vBase),
    agg_neighbor_mean(baseVid + 1u, c, vBase),
    agg_neighbor_mean(baseVid + 2u, c, vBase),
    agg_neighbor_mean(baseVid + 3u, c, vBase),
  );
  workgroupBarrier();

  // 2. r = h0 + projection(mean)
  let h0 = vec4<f32>(
    load_h0(baseVid, c),
    load_h0(baseVid + 1u, c),
    load_h0(baseVid + 2u, c),
    load_h0(baseVid + 3u, c),
  );
  var r = h0 + vec4<f32>(weights[W_PROJ_B + c]);
  for (var k = 0u; k < 96u; k = k + 1u) {
    r = fma(smem[k], vec4<f32>(weights[W_PROJ_W + k * 96u + c]), r);
  }

  // 3. norm2(r) -> smem2[0..95]
  let meanR = reduce_mean_96_v4(c, r);
  let diffR = r - meanR;
  let varR = reduce_mean_96_v4(c, diffR * diffR);
  let n2 = diffR * inverseSqrt(varR + vec4<f32>(LN_EPS)) * weights[W_NORM2_W + c] + vec4<f32>(weights[W_NORM2_B + c]);
  smem2[c] = n2;
  workgroupBarrier();

  // 4. MLP: Linear(96 -> 384, GELU) -> Linear(384 -> 96) + r, in 4 slices of 96
  var x = r + vec4<f32>(weights[W_MLP2_B + c]);
  for (var slice = 0u; slice < 4u; slice = slice + 1u) {
    let outIdx = slice * 96u + c;
    var h = vec4<f32>(weights[W_MLP0_B + outIdx]);
    for (var k = 0u; k < 96u; k = k + 1u) {
      h = fma(smem2[k], vec4<f32>(weights[W_MLP0_W + k * 384u + outIdx]), h);
    }
    smem[c] = gelu_exact4(h);
    workgroupBarrier();

    let wBase = W_MLP2_W + slice * 96u * 96u;
    for (var k = 0u; k < 96u; k = k + 1u) {
      x = fma(smem[k], vec4<f32>(weights[wBase + k * 96u + c]), x);
    }
    workgroupBarrier();
  }

  // 5. output_norm(x) -> z
  let meanX = reduce_mean_96_v4(c, x);
  let diffX = x - meanX;
  let varX = reduce_mean_96_v4(c, diffX * diffX);
  let z = diffX * inverseSqrt(varX + vec4<f32>(LN_EPS)) * weights[W_OUTNORM_W + c] + vec4<f32>(weights[W_OUTNORM_B + c]);
  smem2[c] = z;
  workgroupBarrier();

  // 6. Coalesced striped group pool accumulation (1 atomic if all valid lanes share group!)
  let g0 = (bitcast<u32>(candPin[baseVid].w) >> 1u) & 0x3fffffffu;
  let bucket = (baseVid >> 2u) % params.poolBuckets;
  var g0Sum = z.x;
  for (var lane = 1u; lane < 4u; lane = lane + 1u) {
    let vid = baseVid + lane;
    if (vid < params.numVerts) {
      let g = (bitcast<u32>(candPin[vid].w) >> 1u) & 0x3fffffffu;
      if (g == g0) {
        g0Sum = g0Sum + z[lane];
      } else {
        atomic_add_pool((g * params.poolBuckets + bucket) * 96u + c, z[lane]);
      }
    }
  }
  atomic_add_pool((g0 * params.poolBuckets + bucket) * 96u + c, g0Sum);

  // 7. direction_head: Linear(96 -> 96, SiLU) -> Linear(96 -> 3, tanh)
  var d0 = vec4<f32>(weights[W_DIR0_B + c]);
  for (var k = 0u; k < 96u; k = k + 1u) {
    d0 = fma(smem2[k], vec4<f32>(weights[W_DIR0_W + k * 96u + c]), d0);
  }
  smem[c] = silu4(d0);
  workgroupBarrier();

  if (c < 3u) {
    var d1 = vec4<f32>(weights[W_DIR2_B + c]);
    for (var k = 0u; k < 96u; k = k + 1u) {
      d1 = fma(smem[k], vec4<f32>(weights[W_DIR2_W + k * 3u + c]), d1);
    }
    smem2[c] = tanh(clamp(d1, vec4<f32>(-20.0), vec4<f32>(20.0)));
  }
  workgroupBarrier();

  if (c < 4u) {
    let vid = baseVid + c;
    if (vid < params.numVerts) {
      direction[vid] = vec4<f32>(smem2[0][c], smem2[1][c], smem2[2][c], 0.0);
    }
  }
}

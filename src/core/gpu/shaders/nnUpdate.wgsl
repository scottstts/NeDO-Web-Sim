// Stage 3 of NeDO GNN (2D register-tiled 4x8 GEMM, 32 vertices/workgroup, FP32):
// Neighbor mean + MeanGraphBlock(96->384->96 GELU) + output_norm + direction_head(96->96->3, tanh)
// + coalesced striped group pool (1 atomic per 32 vertices).
// @workgroup_size(12, 8) = 96 threads: tx=0..11 owns 2 vec4s (8 channels), ty=0..7 owns 4 vertices.
// Shared memory: sA[32*4] (2 KB) + sW[16*25] padded (6.4 KB) = 8.4 KB <= 16 KB baseline!
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
}

const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

// Offsets in vec4<f32> units (element offset / 4):
const WV_PROJ_W: u32 = 2616u;    // 10464 / 4
const WV_PROJ_B: u32 = 4920u;    // 19680 / 4
const WV_NORM2_W: u32 = 4944u;   // 19776 / 4
const WV_NORM2_B: u32 = 4968u;   // 19872 / 4
const WV_MLP0_W: u32 = 4992u;    // 19968 / 4 (4 contiguous [96, 96] slices!)
const WV_MLP0_B: u32 = 14208u;   // 56832 / 4
const WV_MLP2_W: u32 = 14304u;   // 57216 / 4 (4 contiguous [96, 96] slices!)
const WV_MLP2_B: u32 = 23520u;   // 94080 / 4
const WV_OUTNORM_W: u32 = 23544u;// 94176 / 4
const WV_OUTNORM_B: u32 = 23568u;// 94272 / 4
const WV_DIR0_W: u32 = 23592u;   // 94368 / 4
const WV_DIR0_B: u32 = 25896u;   // 103584 / 4
const WV_DIR2_W: u32 = 25920u;   // 103680 / 4 ([96, 4] padded)
const WV_DIR2_B: u32 = 26016u;   // 104064 / 4 ([4] padded)

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> h0AndV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> direction: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> poolBuckets: array<atomic<u32>>;

var<workgroup> sA: array<vec4<f32>, 128>; // 32 verts x 4 vec4s (BK=16, 2048 B)
var<workgroup> sW: array<vec4<f32>, 400>; // 16 K-rows x 25 vec4s padded (6400 B), reused for LN/pool/dir2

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

struct M4x8 {
  a0: vec4<f32>, b0: vec4<f32>,
  a1: vec4<f32>, b1: vec4<f32>,
  a2: vec4<f32>, b2: vec4<f32>,
  a3: vec4<f32>, b3: vec4<f32>,
}

fn agg_nbr8(vid: u32, c0: u32, vBase: u32) -> array<vec4<f32>, 2> {
  if (vid >= params.numVerts) { return array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0)); }
  let rStart = graphRowPtr[vid];
  let rEnd = graphRowPtr[vid + 1u];
  let invDeg = 1.0 / f32(max(rEnd - rStart, 1u));
  var s0 = vec4<f32>(0.0);
  var s1 = vec4<f32>(0.0);
  for (var e = rStart; e < rEnd; e = e + 1u) {
    let off = vBase + graphColIdx[e] * 24u + c0;
    s0 = s0 + h0AndV[off];
    s1 = s1 + h0AndV[off + 1u];
  }
  return array<vec4<f32>, 2>(s0 * invDeg, s1 * invDeg);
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

fn gemm_96x96(tx: u32, ty: u32, tid: u32, wVecBase: u32, inp: M4x8, init: M4x8) -> M4x8 {
  var a0 = init.a0; var b0 = init.b0;
  var a1 = init.a1; var b1 = init.b1;
  var a2 = init.a2; var b2 = init.b2;
  var a3 = init.a3; var b3 = init.b3;
  let vBase = ty * 4u;
  let c0 = tx * 2u;
  let row0 = tid / 24u;
  let col0 = tid % 24u;
  let dst0 = row0 * 25u + col0;
  let dst1 = (row0 + 4u) * 25u + col0;
  let dst2 = (row0 + 8u) * 25u + col0;
  let dst3 = (row0 + 12u) * 25u + col0;

  for (var kb = 0u; kb < 6u; kb = kb + 1u) {
    if (tx >= kb * 2u && tx < kb * 2u + 2u) {
      let col = (tx - kb * 2u) * 2u;
      sA[(vBase + 0u) * 4u + col] = inp.a0; sA[(vBase + 0u) * 4u + col + 1u] = inp.b0;
      sA[(vBase + 1u) * 4u + col] = inp.a1; sA[(vBase + 1u) * 4u + col + 1u] = inp.b1;
      sA[(vBase + 2u) * 4u + col] = inp.a2; sA[(vBase + 2u) * 4u + col + 1u] = inp.b2;
      sA[(vBase + 3u) * 4u + col] = inp.a3; sA[(vBase + 3u) * 4u + col + 1u] = inp.b3;
    }
    let wOff = wVecBase + kb * 384u + tid;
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
        a0 = fma(vec4<f32>(x0.x), wA, a0); b0 = fma(vec4<f32>(x0.x), wB, b0);
        a1 = fma(vec4<f32>(x1.x), wA, a1); b1 = fma(vec4<f32>(x1.x), wB, b1);
        a2 = fma(vec4<f32>(x2.x), wA, a2); b2 = fma(vec4<f32>(x2.x), wB, b2);
        a3 = fma(vec4<f32>(x3.x), wA, a3); b3 = fma(vec4<f32>(x3.x), wB, b3);
      }
      {
        let wA = sW[(kr + 1u) * 25u + c0]; let wB = sW[(kr + 1u) * 25u + c0 + 1u];
        a0 = fma(vec4<f32>(x0.y), wA, a0); b0 = fma(vec4<f32>(x0.y), wB, b0);
        a1 = fma(vec4<f32>(x1.y), wA, a1); b1 = fma(vec4<f32>(x1.y), wB, b1);
        a2 = fma(vec4<f32>(x2.y), wA, a2); b2 = fma(vec4<f32>(x2.y), wB, b2);
        a3 = fma(vec4<f32>(x3.y), wA, a3); b3 = fma(vec4<f32>(x3.y), wB, b3);
      }
      {
        let wA = sW[(kr + 2u) * 25u + c0]; let wB = sW[(kr + 2u) * 25u + c0 + 1u];
        a0 = fma(vec4<f32>(x0.z), wA, a0); b0 = fma(vec4<f32>(x0.z), wB, b0);
        a1 = fma(vec4<f32>(x1.z), wA, a1); b1 = fma(vec4<f32>(x1.z), wB, b1);
        a2 = fma(vec4<f32>(x2.z), wA, a2); b2 = fma(vec4<f32>(x2.z), wB, b2);
        a3 = fma(vec4<f32>(x3.z), wA, a3); b3 = fma(vec4<f32>(x3.z), wB, b3);
      }
      {
        let wA = sW[(kr + 3u) * 25u + c0]; let wB = sW[(kr + 3u) * 25u + c0 + 1u];
        a0 = fma(vec4<f32>(x0.w), wA, a0); b0 = fma(vec4<f32>(x0.w), wB, b0);
        a1 = fma(vec4<f32>(x1.w), wA, a1); b1 = fma(vec4<f32>(x1.w), wB, b1);
        a2 = fma(vec4<f32>(x2.w), wA, a2); b2 = fma(vec4<f32>(x2.w), wB, b2);
        a3 = fma(vec4<f32>(x3.w), wA, a3); b3 = fma(vec4<f32>(x3.w), wB, b3);
      }
    }
    workgroupBarrier();
  }
  return M4x8(a0, b0, a1, b1, a2, b2, a3, b3);
}

@compute @workgroup_size(12, 8)
fn nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 32u;
  if (baseVid >= params.numVerts) { return; }
  let tx = lid.x; // 0..11
  let ty = lid.y; // 0..7
  let tid = ty * 12u + tx;
  let vid0 = baseVid + ty * 4u;
  let c0 = tx * 2u;
  let vBase = params.numVerts * 24u;

  // 1. Neighbor mean aggregation for 32 vertices
  let nb0 = agg_nbr8(vid0 + 0u, c0, vBase);
  let nb1 = agg_nbr8(vid0 + 1u, c0, vBase);
  let nb2 = agg_nbr8(vid0 + 2u, c0, vBase);
  let nb3 = agg_nbr8(vid0 + 3u, c0, vBase);
  let nbr = M4x8(nb0[0], nb0[1], nb1[0], nb1[1], nb2[0], nb2[1], nb3[0], nb3[1]);

  // 2. r = h0 + projection(mean)
  let bpA = weights[WV_PROJ_B + c0];
  let bpB = weights[WV_PROJ_B + c0 + 1u];
  var rA0 = bpA; var rB0 = bpB; if (vid0 + 0u < params.numVerts) { let o = (vid0 + 0u) * 24u + c0; rA0 = rA0 + h0AndV[o]; rB0 = rB0 + h0AndV[o + 1u]; }
  var rA1 = bpA; var rB1 = bpB; if (vid0 + 1u < params.numVerts) { let o = (vid0 + 1u) * 24u + c0; rA1 = rA1 + h0AndV[o]; rB1 = rB1 + h0AndV[o + 1u]; }
  var rA2 = bpA; var rB2 = bpB; if (vid0 + 2u < params.numVerts) { let o = (vid0 + 2u) * 24u + c0; rA2 = rA2 + h0AndV[o]; rB2 = rB2 + h0AndV[o + 1u]; }
  var rA3 = bpA; var rB3 = bpB; if (vid0 + 3u < params.numVerts) { let o = (vid0 + 3u) * 24u + c0; rA3 = rA3 + h0AndV[o]; rB3 = rB3 + h0AndV[o + 1u]; }
  let r = gemm_96x96(tx, ty, tid, WV_PROJ_W, nbr, M4x8(rA0, rB0, rA1, rB1, rA2, rB2, rA3, rB3));

  // 3. norm2(r) -> n2
  let ones = vec4<f32>(1.0);
  let meanR = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(r.a0 + r.b0, ones), dot(r.a1 + r.b1, ones), dot(r.a2 + r.b2, ones), dot(r.a3 + r.b3, ones),
  ));
  let da0 = r.a0 - meanR.x; let db0 = r.b0 - meanR.x;
  let da1 = r.a1 - meanR.y; let db1 = r.b1 - meanR.y;
  let da2 = r.a2 - meanR.z; let db2 = r.b2 - meanR.z;
  let da3 = r.a3 - meanR.w; let db3 = r.b3 - meanR.w;
  let varR = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(da0, da0) + dot(db0, db0), dot(da1, da1) + dot(db1, db1),
    dot(da2, da2) + dot(db2, db2), dot(da3, da3) + dot(db3, db3),
  ));
  let iR = inverseSqrt(varR + vec4<f32>(LN_EPS));
  let nwA = weights[WV_NORM2_W + c0]; let nbA = weights[WV_NORM2_B + c0];
  let nwB = weights[WV_NORM2_W + c0 + 1u]; let nbB = weights[WV_NORM2_B + c0 + 1u];
  let n2 = M4x8(
    da0 * iR.x * nwA + nbA, db0 * iR.x * nwB + nbB,
    da1 * iR.y * nwA + nbA, db1 * iR.y * nwB + nbB,
    da2 * iR.z * nwA + nbA, db2 * iR.z * nwB + nbB,
    da3 * iR.w * nwA + nbA, db3 * iR.w * nwB + nbB,
  );

  // 4. MLP: Linear(96->384, GELU) -> Linear(384->96) + r, in 4 slices of 96
  let bmA = weights[WV_MLP2_B + c0];
  let bmB = weights[WV_MLP2_B + c0 + 1u];
  var x = M4x8(
    r.a0 + bmA, r.b0 + bmB, r.a1 + bmA, r.b1 + bmB,
    r.a2 + bmA, r.b2 + bmB, r.a3 + bmA, r.b3 + bmB,
  );
  for (var slice = 0u; slice < 4u; slice = slice + 1u) {
    let b0A = weights[WV_MLP0_B + slice * 24u + c0];
    let b0B = weights[WV_MLP0_B + slice * 24u + c0 + 1u];
    let h = gemm_96x96(
      tx, ty, tid, WV_MLP0_W + slice * 96u * 24u, n2,
      M4x8(b0A, b0B, b0A, b0B, b0A, b0B, b0A, b0B),
    );
    let hAct = M4x8(
      gelu_exact4(h.a0), gelu_exact4(h.b0), gelu_exact4(h.a1), gelu_exact4(h.b1),
      gelu_exact4(h.a2), gelu_exact4(h.b2), gelu_exact4(h.a3), gelu_exact4(h.b3),
    );
    x = gemm_96x96(tx, ty, tid, WV_MLP2_W + slice * 96u * 24u, hAct, x);
  }

  // 5. output_norm(x) -> z
  let meanX = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(x.a0 + x.b0, ones), dot(x.a1 + x.b1, ones), dot(x.a2 + x.b2, ones), dot(x.a3 + x.b3, ones),
  ));
  let xa0 = x.a0 - meanX.x; let xb0 = x.b0 - meanX.x;
  let xa1 = x.a1 - meanX.y; let xb1 = x.b1 - meanX.y;
  let xa2 = x.a2 - meanX.z; let xb2 = x.b2 - meanX.z;
  let xa3 = x.a3 - meanX.w; let xb3 = x.b3 - meanX.w;
  let varX = reduce_mean_12_x4(tx, ty, vec4<f32>(
    dot(xa0, xa0) + dot(xb0, xb0), dot(xa1, xa1) + dot(xb1, xb1),
    dot(xa2, xa2) + dot(xb2, xb2), dot(xa3, xa3) + dot(xb3, xb3),
  ));
  let iX = inverseSqrt(varX + vec4<f32>(LN_EPS));
  let owA = weights[WV_OUTNORM_W + c0]; let obA = weights[WV_OUTNORM_B + c0];
  let owB = weights[WV_OUTNORM_W + c0 + 1u]; let obB = weights[WV_OUTNORM_B + c0 + 1u];
  let z = M4x8(
    xa0 * iX.x * owA + obA, xb0 * iX.x * owB + obB,
    xa1 * iX.y * owA + obA, xb1 * iX.y * owB + obB,
    xa2 * iX.z * owA + obA, xb2 * iX.z * owB + obB,
    xa3 * iX.w * owA + obA, xb3 * iX.w * owB + obB,
  );

  // 6. Coalesced striped group pool (unrolled — zero local array spills, 1 atomic per 32 verts!)
  let g0 = (bitcast<u32>(candPin[baseVid].w) >> 1u) & 0x3fffffffu;
  let bucket = (baseVid >> 5u) % params.poolBuckets;
  var sumA = vec4<f32>(0.0);
  var sumB = vec4<f32>(0.0);
  if (vid0 + 0u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 0u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + z.a0; sumB = sumB + z.b0; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, z.a0.x); atomic_add_pool(bIdx + 1u, z.a0.y); atomic_add_pool(bIdx + 2u, z.a0.z); atomic_add_pool(bIdx + 3u, z.a0.w);
      atomic_add_pool(bIdx + 4u, z.b0.x); atomic_add_pool(bIdx + 5u, z.b0.y); atomic_add_pool(bIdx + 6u, z.b0.z); atomic_add_pool(bIdx + 7u, z.b0.w);
    }
  }
  if (vid0 + 1u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 1u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + z.a1; sumB = sumB + z.b1; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, z.a1.x); atomic_add_pool(bIdx + 1u, z.a1.y); atomic_add_pool(bIdx + 2u, z.a1.z); atomic_add_pool(bIdx + 3u, z.a1.w);
      atomic_add_pool(bIdx + 4u, z.b1.x); atomic_add_pool(bIdx + 5u, z.b1.y); atomic_add_pool(bIdx + 6u, z.b1.z); atomic_add_pool(bIdx + 7u, z.b1.w);
    }
  }
  if (vid0 + 2u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 2u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + z.a2; sumB = sumB + z.b2; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, z.a2.x); atomic_add_pool(bIdx + 1u, z.a2.y); atomic_add_pool(bIdx + 2u, z.a2.z); atomic_add_pool(bIdx + 3u, z.a2.w);
      atomic_add_pool(bIdx + 4u, z.b2.x); atomic_add_pool(bIdx + 5u, z.b2.y); atomic_add_pool(bIdx + 6u, z.b2.z); atomic_add_pool(bIdx + 7u, z.b2.w);
    }
  }
  if (vid0 + 3u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 3u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + z.a3; sumB = sumB + z.b3; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, z.a3.x); atomic_add_pool(bIdx + 1u, z.a3.y); atomic_add_pool(bIdx + 2u, z.a3.z); atomic_add_pool(bIdx + 3u, z.a3.w);
      atomic_add_pool(bIdx + 4u, z.b3.x); atomic_add_pool(bIdx + 5u, z.b3.y); atomic_add_pool(bIdx + 6u, z.b3.z); atomic_add_pool(bIdx + 7u, z.b3.w);
    }
  }
  sW[ty * 24u + c0] = sumA;
  sW[ty * 24u + c0 + 1u] = sumB;
  workgroupBarrier();
  if (ty < 4u) {
    sW[ty * 24u + c0] = sW[ty * 24u + c0] + sW[(ty + 4u) * 24u + c0];
    sW[ty * 24u + c0 + 1u] = sW[ty * 24u + c0 + 1u] + sW[(ty + 4u) * 24u + c0 + 1u];
  }
  workgroupBarrier();
  if (ty < 2u) {
    sW[ty * 24u + c0] = sW[ty * 24u + c0] + sW[(ty + 2u) * 24u + c0];
    sW[ty * 24u + c0 + 1u] = sW[ty * 24u + c0 + 1u] + sW[(ty + 2u) * 24u + c0 + 1u];
  }
  workgroupBarrier();
  if (ty == 0u) {
    let tA = sW[c0] + sW[24u + c0];
    let tB = sW[c0 + 1u] + sW[24u + c0 + 1u];
    let bIdx = (g0 * params.poolBuckets + bucket) * 96u + c0 * 4u;
    atomic_add_pool(bIdx + 0u, tA.x); atomic_add_pool(bIdx + 1u, tA.y);
    atomic_add_pool(bIdx + 2u, tA.z); atomic_add_pool(bIdx + 3u, tA.w);
    atomic_add_pool(bIdx + 4u, tB.x); atomic_add_pool(bIdx + 5u, tB.y);
    atomic_add_pool(bIdx + 6u, tB.z); atomic_add_pool(bIdx + 7u, tB.w);
  }
  workgroupBarrier();

  // 7. direction_head: Linear(96->96, SiLU) -> Linear(96->3, tanh)
  let bdA = weights[WV_DIR0_B + c0];
  let bdB = weights[WV_DIR0_B + c0 + 1u];
  let d0Raw = gemm_96x96(
    tx, ty, tid, WV_DIR0_W, z,
    M4x8(bdA, bdB, bdA, bdB, bdA, bdB, bdA, bdB),
  );

  let wd0 = weights[WV_DIR2_W + c0 * 4u + 0u].xyz;
  let wd1 = weights[WV_DIR2_W + c0 * 4u + 1u].xyz;
  let wd2 = weights[WV_DIR2_W + c0 * 4u + 2u].xyz;
  let wd3 = weights[WV_DIR2_W + c0 * 4u + 3u].xyz;
  let wd4 = weights[WV_DIR2_W + c0 * 4u + 4u].xyz;
  let wd5 = weights[WV_DIR2_W + c0 * 4u + 5u].xyz;
  let wd6 = weights[WV_DIR2_W + c0 * 4u + 6u].xyz;
  let wd7 = weights[WV_DIR2_W + c0 * 4u + 7u].xyz;
  {
    let a = silu4(d0Raw.a0); let b = silu4(d0Raw.b0);
    sW[(ty * 4u + 0u) * 12u + tx] = vec4<f32>(a.x * wd0 + a.y * wd1 + a.z * wd2 + a.w * wd3 + b.x * wd4 + b.y * wd5 + b.z * wd6 + b.w * wd7, 0.0);
  }
  {
    let a = silu4(d0Raw.a1); let b = silu4(d0Raw.b1);
    sW[(ty * 4u + 1u) * 12u + tx] = vec4<f32>(a.x * wd0 + a.y * wd1 + a.z * wd2 + a.w * wd3 + b.x * wd4 + b.y * wd5 + b.z * wd6 + b.w * wd7, 0.0);
  }
  {
    let a = silu4(d0Raw.a2); let b = silu4(d0Raw.b2);
    sW[(ty * 4u + 2u) * 12u + tx] = vec4<f32>(a.x * wd0 + a.y * wd1 + a.z * wd2 + a.w * wd3 + b.x * wd4 + b.y * wd5 + b.z * wd6 + b.w * wd7, 0.0);
  }
  {
    let a = silu4(d0Raw.a3); let b = silu4(d0Raw.b3);
    sW[(ty * 4u + 3u) * 12u + tx] = vec4<f32>(a.x * wd0 + a.y * wd1 + a.z * wd2 + a.w * wd3 + b.x * wd4 + b.y * wd5 + b.z * wd6 + b.w * wd7, 0.0);
  }
  workgroupBarrier();

  if (tid < 32u) {
    let vid = baseVid + tid;
    if (vid < params.numVerts) {
      let rOff = tid * 12u;
      var s3 = weights[WV_DIR2_B].xyz;
      for (var j = 0u; j < 12u; j = j + 1u) {
        s3 = s3 + sW[rOff + j].xyz;
      }
      direction[vid] = vec4<f32>(tanh(clamp(s3, vec3<f32>(-20.0), vec3<f32>(20.0))), 0.0);
    }
  }
}

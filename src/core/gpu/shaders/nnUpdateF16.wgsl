// FP16-accelerated 2D register-tiled 4x12 Stage 3 (nn_update) when `shader-f16` is supported.
// @workgroup_size(8, 16) = 128 threads, 64 vertices/workgroup, exact power-of-2 SIMDgroup alignment!
// Weights and hidden linear activations use f16 (2x bandwidth + 2x ALU throughput);
// LayerNorm stats, residual accumulation, GELU, SiLU, group pooling, and direction head output stay strictly FP32.
// Shared memory: sA[64*3] f16 (1.5 KB) + sW[12*25] f16 (2.4 KB) + sRed[384] f32 (6.1 KB) = 10.0 KB <= 16 KB!
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

enable f16;

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
}

const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

const WV_PROJ_W: u32 = 2616u;
const WV_PROJ_B: u32 = 4920u;
const WV_NORM2_W: u32 = 4944u;
const WV_NORM2_B: u32 = 4968u;
const WV_MLP0_W: u32 = 4992u;
const WV_MLP0_B: u32 = 14208u;
const WV_MLP2_W: u32 = 14304u;
const WV_MLP2_B: u32 = 23520u;
const WV_OUTNORM_W: u32 = 23544u;
const WV_OUTNORM_B: u32 = 23568u;
const WV_DIR0_W: u32 = 23592u;
const WV_DIR0_B: u32 = 25896u;
const WV_DIR2_W: u32 = 25920u;
const WV_DIR2_B: u32 = 26016u;

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read> h0AndV: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> direction: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> poolBuckets: array<atomic<u32>>;

var<workgroup> sA: array<vec4<f16>, 192>;  // 64 verts x 3 vec4<f16> (BK=12, 1536 B)
var<workgroup> sW: array<vec4<f16>, 300>;  // 12 K-rows x 25 vec4<f16> padded (2400 B)
var<workgroup> sRed: array<vec4<f32>, 384>;// FP32 scratch for LN, pool, and dir2 (6144 B)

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

struct M4x12H {
  a0: vec4<f16>, b0: vec4<f16>, c0: vec4<f16>,
  a1: vec4<f16>, b1: vec4<f16>, c1: vec4<f16>,
  a2: vec4<f16>, b2: vec4<f16>, c2: vec4<f16>,
  a3: vec4<f16>, b3: vec4<f16>, c3: vec4<f16>,
}

fn agg_nbr12(vid: u32, col0: u32, vBase: u32) -> array<vec4<f16>, 3> {
  if (vid >= params.numVerts) {
    return array<vec4<f16>, 3>(vec4<f16>(0.0h), vec4<f16>(0.0h), vec4<f16>(0.0h));
  }
  let rStart = graphRowPtr[vid];
  let rEnd = graphRowPtr[vid + 1u];
  let invDeg = 1.0 / f32(max(rEnd - rStart, 1u));
  var s0 = vec4<f32>(0.0);
  var s1 = vec4<f32>(0.0);
  var s2 = vec4<f32>(0.0);
  for (var e = rStart; e < rEnd; e = e + 1u) {
    let off = vBase + graphColIdx[e] * 24u + col0;
    s0 = s0 + vec4<f32>(h0AndV[off]);
    s1 = s1 + vec4<f32>(h0AndV[off + 1u]);
    s2 = s2 + vec4<f32>(h0AndV[off + 2u]);
  }
  return array<vec4<f16>, 3>(vec4<f16>(s0 * invDeg), vec4<f16>(s1 * invDeg), vec4<f16>(s2 * invDeg));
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

fn gemm_96x96(
  tx: u32, ty: u32, tid: u32, wVecBase: u32, inp: M4x12H,
  bA: vec4<f16>, bB: vec4<f16>, bC: vec4<f16>,
) -> M4x12H {
  var a0 = bA; var b0 = bB; var c0v = bC;
  var a1 = bA; var b1 = bB; var c1v = bC;
  var a2 = bA; var b2 = bB; var c2v = bC;
  var a3 = bA; var b3 = bB; var c3v = bC;
  let vBase = ty * 4u;
  let col0 = tx * 3u;
  let dst0 = (tid / 24u) * 25u + (tid % 24u);
  let i1 = tid + 128u;
  let dst1 = (i1 / 24u) * 25u + (i1 % 24u);
  let i2 = tid + 256u;
  let dst2 = (i2 / 24u) * 25u + (i2 % 24u);

  for (var kb = 0u; kb < 8u; kb = kb + 1u) {
    if (tx == kb) {
      sA[(vBase + 0u) * 3u + 0u] = inp.a0; sA[(vBase + 0u) * 3u + 1u] = inp.b0; sA[(vBase + 0u) * 3u + 2u] = inp.c0;
      sA[(vBase + 1u) * 3u + 0u] = inp.a1; sA[(vBase + 1u) * 3u + 1u] = inp.b1; sA[(vBase + 1u) * 3u + 2u] = inp.c1;
      sA[(vBase + 2u) * 3u + 0u] = inp.a2; sA[(vBase + 2u) * 3u + 1u] = inp.b2; sA[(vBase + 2u) * 3u + 2u] = inp.c2;
      sA[(vBase + 3u) * 3u + 0u] = inp.a3; sA[(vBase + 3u) * 3u + 1u] = inp.b3; sA[(vBase + 3u) * 3u + 2u] = inp.c3;
    }
    let wOff = wVecBase + kb * 288u;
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
        let wA = sW[(kr + 0u) * 25u + col0]; let wB = sW[(kr + 0u) * 25u + col0 + 1u]; let wC = sW[(kr + 0u) * 25u + col0 + 2u];
        a0 = fma(vec4<f16>(x0.x), wA, a0); b0 = fma(vec4<f16>(x0.x), wB, b0); c0v = fma(vec4<f16>(x0.x), wC, c0v);
        a1 = fma(vec4<f16>(x1.x), wA, a1); b1 = fma(vec4<f16>(x1.x), wB, b1); c1v = fma(vec4<f16>(x1.x), wC, c1v);
        a2 = fma(vec4<f16>(x2.x), wA, a2); b2 = fma(vec4<f16>(x2.x), wB, b2); c2v = fma(vec4<f16>(x2.x), wC, c2v);
        a3 = fma(vec4<f16>(x3.x), wA, a3); b3 = fma(vec4<f16>(x3.x), wB, b3); c3v = fma(vec4<f16>(x3.x), wC, c3v);
      }
      {
        let wA = sW[(kr + 1u) * 25u + col0]; let wB = sW[(kr + 1u) * 25u + col0 + 1u]; let wC = sW[(kr + 1u) * 25u + col0 + 2u];
        a0 = fma(vec4<f16>(x0.y), wA, a0); b0 = fma(vec4<f16>(x0.y), wB, b0); c0v = fma(vec4<f16>(x0.y), wC, c0v);
        a1 = fma(vec4<f16>(x1.y), wA, a1); b1 = fma(vec4<f16>(x1.y), wB, b1); c1v = fma(vec4<f16>(x1.y), wC, c1v);
        a2 = fma(vec4<f16>(x2.y), wA, a2); b2 = fma(vec4<f16>(x2.y), wB, b2); c2v = fma(vec4<f16>(x2.y), wC, c2v);
        a3 = fma(vec4<f16>(x3.y), wA, a3); b3 = fma(vec4<f16>(x3.y), wB, b3); c3v = fma(vec4<f16>(x3.y), wC, c3v);
      }
      {
        let wA = sW[(kr + 2u) * 25u + col0]; let wB = sW[(kr + 2u) * 25u + col0 + 1u]; let wC = sW[(kr + 2u) * 25u + col0 + 2u];
        a0 = fma(vec4<f16>(x0.z), wA, a0); b0 = fma(vec4<f16>(x0.z), wB, b0); c0v = fma(vec4<f16>(x0.z), wC, c0v);
        a1 = fma(vec4<f16>(x1.z), wA, a1); b1 = fma(vec4<f16>(x1.z), wB, b1); c1v = fma(vec4<f16>(x1.z), wC, c1v);
        a2 = fma(vec4<f16>(x2.z), wA, a2); b2 = fma(vec4<f16>(x2.z), wB, b2); c2v = fma(vec4<f16>(x2.z), wC, c2v);
        a3 = fma(vec4<f16>(x3.z), wA, a3); b3 = fma(vec4<f16>(x3.z), wB, b3); c3v = fma(vec4<f16>(x3.z), wC, c3v);
      }
      {
        let wA = sW[(kr + 3u) * 25u + col0]; let wB = sW[(kr + 3u) * 25u + col0 + 1u]; let wC = sW[(kr + 3u) * 25u + col0 + 2u];
        a0 = fma(vec4<f16>(x0.w), wA, a0); b0 = fma(vec4<f16>(x0.w), wB, b0); c0v = fma(vec4<f16>(x0.w), wC, c0v);
        a1 = fma(vec4<f16>(x1.w), wA, a1); b1 = fma(vec4<f16>(x1.w), wB, b1); c1v = fma(vec4<f16>(x1.w), wC, c1v);
        a2 = fma(vec4<f16>(x2.w), wA, a2); b2 = fma(vec4<f16>(x2.w), wB, b2); c2v = fma(vec4<f16>(x2.w), wC, c2v);
        a3 = fma(vec4<f16>(x3.w), wA, a3); b3 = fma(vec4<f16>(x3.w), wB, b3); c3v = fma(vec4<f16>(x3.w), wC, c3v);
      }
    }
    workgroupBarrier();
  }
  return M4x12H(a0, b0, c0v, a1, b1, c1v, a2, b2, c2v, a3, b3, c3v);
}

@compute @workgroup_size(8, 16)
fn nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let baseVid = (wgId.y * params.wgStride + wgId.x) * 64u;
  if (baseVid >= params.numVerts) { return; }
  let tx = lid.x; // 0..7
  let ty = lid.y; // 0..15
  let tid = ty * 8u + tx;
  let vid0 = baseVid + ty * 4u;
  let c0 = tx * 3u;
  let vBase = params.numVerts * 24u;

  // 1. Neighbor mean aggregation for 64 vertices
  let nb0 = agg_nbr12(vid0 + 0u, c0, vBase);
  let nb1 = agg_nbr12(vid0 + 1u, c0, vBase);
  let nb2 = agg_nbr12(vid0 + 2u, c0, vBase);
  let nb3 = agg_nbr12(vid0 + 3u, c0, vBase);
  let nbr = M4x12H(
    nb0[0], nb0[1], nb0[2], nb1[0], nb1[1], nb1[2],
    nb2[0], nb2[1], nb2[2], nb3[0], nb3[1], nb3[2],
  );

  // 2. r = h0 + projection(mean) (residual addition strictly in FP32)
  let pOut = gemm_96x96(
    tx, ty, tid, WV_PROJ_W, nbr,
    weights[WV_PROJ_B + c0], weights[WV_PROJ_B + c0 + 1u], weights[WV_PROJ_B + c0 + 2u],
  );
  var rA0 = vec4<f32>(pOut.a0); var rB0 = vec4<f32>(pOut.b0); var rC0 = vec4<f32>(pOut.c0);
  var rA1 = vec4<f32>(pOut.a1); var rB1 = vec4<f32>(pOut.b1); var rC1 = vec4<f32>(pOut.c1);
  var rA2 = vec4<f32>(pOut.a2); var rB2 = vec4<f32>(pOut.b2); var rC2 = vec4<f32>(pOut.c2);
  var rA3 = vec4<f32>(pOut.a3); var rB3 = vec4<f32>(pOut.b3); var rC3 = vec4<f32>(pOut.c3);
  if (vid0 + 0u < params.numVerts) { let o = (vid0 + 0u) * 24u + c0; rA0 = rA0 + vec4<f32>(h0AndV[o]); rB0 = rB0 + vec4<f32>(h0AndV[o + 1u]); rC0 = rC0 + vec4<f32>(h0AndV[o + 2u]); }
  if (vid0 + 1u < params.numVerts) { let o = (vid0 + 1u) * 24u + c0; rA1 = rA1 + vec4<f32>(h0AndV[o]); rB1 = rB1 + vec4<f32>(h0AndV[o + 1u]); rC1 = rC1 + vec4<f32>(h0AndV[o + 2u]); }
  if (vid0 + 2u < params.numVerts) { let o = (vid0 + 2u) * 24u + c0; rA2 = rA2 + vec4<f32>(h0AndV[o]); rB2 = rB2 + vec4<f32>(h0AndV[o + 1u]); rC2 = rC2 + vec4<f32>(h0AndV[o + 2u]); }
  if (vid0 + 3u < params.numVerts) { let o = (vid0 + 3u) * 24u + c0; rA3 = rA3 + vec4<f32>(h0AndV[o]); rB3 = rB3 + vec4<f32>(h0AndV[o + 1u]); rC3 = rC3 + vec4<f32>(h0AndV[o + 2u]); }

  // 3. norm2(r) strictly in FP32 -> n2 (f16)
  let ones = vec4<f32>(1.0);
  let meanR = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(rA0 + rB0 + rC0, ones), dot(rA1 + rB1 + rC1, ones),
    dot(rA2 + rB2 + rC2, ones), dot(rA3 + rB3 + rC3, ones),
  ));
  let da0 = rA0 - meanR.x; let db0 = rB0 - meanR.x; let dc0 = rC0 - meanR.x;
  let da1 = rA1 - meanR.y; let db1 = rB1 - meanR.y; let dc1 = rC1 - meanR.y;
  let da2 = rA2 - meanR.z; let db2 = rB2 - meanR.z; let dc2 = rC2 - meanR.z;
  let da3 = rA3 - meanR.w; let db3 = rB3 - meanR.w; let dc3 = rC3 - meanR.w;
  let varR = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(da0, da0) + dot(db0, db0) + dot(dc0, dc0),
    dot(da1, da1) + dot(db1, db1) + dot(dc1, dc1),
    dot(da2, da2) + dot(db2, db2) + dot(dc2, dc2),
    dot(da3, da3) + dot(db3, db3) + dot(dc3, dc3),
  ));
  let iR = inverseSqrt(varR + vec4<f32>(LN_EPS));
  let nwA = vec4<f32>(weights[WV_NORM2_W + c0]); let nbA = vec4<f32>(weights[WV_NORM2_B + c0]);
  let nwB = vec4<f32>(weights[WV_NORM2_W + c0 + 1u]); let nbB = vec4<f32>(weights[WV_NORM2_B + c0 + 1u]);
  let nwC = vec4<f32>(weights[WV_NORM2_W + c0 + 2u]); let nbC = vec4<f32>(weights[WV_NORM2_B + c0 + 2u]);
  let n2 = M4x12H(
    vec4<f16>(da0 * iR.x * nwA + nbA), vec4<f16>(db0 * iR.x * nwB + nbB), vec4<f16>(dc0 * iR.x * nwC + nbC),
    vec4<f16>(da1 * iR.y * nwA + nbA), vec4<f16>(db1 * iR.y * nwB + nbB), vec4<f16>(dc1 * iR.y * nwC + nbC),
    vec4<f16>(da2 * iR.z * nwA + nbA), vec4<f16>(db2 * iR.z * nwB + nbB), vec4<f16>(dc2 * iR.z * nwC + nbC),
    vec4<f16>(da3 * iR.w * nwA + nbA), vec4<f16>(db3 * iR.w * nwB + nbB), vec4<f16>(dc3 * iR.w * nwC + nbC),
  );

  // 4. MLP: Linear(96->384, GELU) -> Linear(384->96) + r (FP32 residual accumulation!)
  let bmA = vec4<f32>(weights[WV_MLP2_B + c0]);
  let bmB = vec4<f32>(weights[WV_MLP2_B + c0 + 1u]);
  let bmC = vec4<f32>(weights[WV_MLP2_B + c0 + 2u]);
  rA0 = rA0 + bmA; rB0 = rB0 + bmB; rC0 = rC0 + bmC;
  rA1 = rA1 + bmA; rB1 = rB1 + bmB; rC1 = rC1 + bmC;
  rA2 = rA2 + bmA; rB2 = rB2 + bmB; rC2 = rC2 + bmC;
  rA3 = rA3 + bmA; rB3 = rB3 + bmB; rC3 = rC3 + bmC;
  let zeroH = vec4<f16>(0.0h);
  for (var slice = 0u; slice < 4u; slice = slice + 1u) {
    let h = gemm_96x96(
      tx, ty, tid, WV_MLP0_W + slice * 96u * 24u, n2,
      weights[WV_MLP0_B + slice * 24u + c0],
      weights[WV_MLP0_B + slice * 24u + c0 + 1u],
      weights[WV_MLP0_B + slice * 24u + c0 + 2u],
    );
    let hAct = M4x12H(
      vec4<f16>(gelu_exact4(vec4<f32>(h.a0))), vec4<f16>(gelu_exact4(vec4<f32>(h.b0))), vec4<f16>(gelu_exact4(vec4<f32>(h.c0))),
      vec4<f16>(gelu_exact4(vec4<f32>(h.a1))), vec4<f16>(gelu_exact4(vec4<f32>(h.b1))), vec4<f16>(gelu_exact4(vec4<f32>(h.c1))),
      vec4<f16>(gelu_exact4(vec4<f32>(h.a2))), vec4<f16>(gelu_exact4(vec4<f32>(h.b2))), vec4<f16>(gelu_exact4(vec4<f32>(h.c2))),
      vec4<f16>(gelu_exact4(vec4<f32>(h.a3))), vec4<f16>(gelu_exact4(vec4<f32>(h.b3))), vec4<f16>(gelu_exact4(vec4<f32>(h.c3))),
    );
    let m = gemm_96x96(tx, ty, tid, WV_MLP2_W + slice * 96u * 24u, hAct, zeroH, zeroH, zeroH);
    rA0 = rA0 + vec4<f32>(m.a0); rB0 = rB0 + vec4<f32>(m.b0); rC0 = rC0 + vec4<f32>(m.c0);
    rA1 = rA1 + vec4<f32>(m.a1); rB1 = rB1 + vec4<f32>(m.b1); rC1 = rC1 + vec4<f32>(m.c1);
    rA2 = rA2 + vec4<f32>(m.a2); rB2 = rB2 + vec4<f32>(m.b2); rC2 = rC2 + vec4<f32>(m.c2);
    rA3 = rA3 + vec4<f32>(m.a3); rB3 = rB3 + vec4<f32>(m.b3); rC3 = rC3 + vec4<f32>(m.c3);
  }

  // 5. output_norm(x) strictly in FP32 -> z
  let meanX = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(rA0 + rB0 + rC0, ones), dot(rA1 + rB1 + rC1, ones),
    dot(rA2 + rB2 + rC2, ones), dot(rA3 + rB3 + rC3, ones),
  ));
  let xa0 = rA0 - meanX.x; let xb0 = rB0 - meanX.x; let xc0 = rC0 - meanX.x;
  let xa1 = rA1 - meanX.y; let xb1 = rB1 - meanX.y; let xc1 = rC1 - meanX.y;
  let xa2 = rA2 - meanX.z; let xb2 = rB2 - meanX.z; let xc2 = rC2 - meanX.z;
  let xa3 = rA3 - meanX.w; let xb3 = rB3 - meanX.w; let xc3 = rC3 - meanX.w;
  let varX = reduce_mean_8_x4(tx, ty, vec4<f32>(
    dot(xa0, xa0) + dot(xb0, xb0) + dot(xc0, xc0),
    dot(xa1, xa1) + dot(xb1, xb1) + dot(xc1, xc1),
    dot(xa2, xa2) + dot(xb2, xb2) + dot(xc2, xc2),
    dot(xa3, xa3) + dot(xb3, xb3) + dot(xc3, xc3),
  ));
  let iX = inverseSqrt(varX + vec4<f32>(LN_EPS));
  let owA = vec4<f32>(weights[WV_OUTNORM_W + c0]); let obA = vec4<f32>(weights[WV_OUTNORM_B + c0]);
  let owB = vec4<f32>(weights[WV_OUTNORM_W + c0 + 1u]); let obB = vec4<f32>(weights[WV_OUTNORM_B + c0 + 1u]);
  let owC = vec4<f32>(weights[WV_OUTNORM_W + c0 + 2u]); let obC = vec4<f32>(weights[WV_OUTNORM_B + c0 + 2u]);
  let zA0 = xa0 * iX.x * owA + obA; let zB0 = xb0 * iX.x * owB + obB; let zC0 = xc0 * iX.x * owC + obC;
  let zA1 = xa1 * iX.y * owA + obA; let zB1 = xb1 * iX.y * owB + obB; let zC1 = xc1 * iX.y * owC + obC;
  let zA2 = xa2 * iX.z * owA + obA; let zB2 = xb2 * iX.z * owB + obB; let zC2 = xc2 * iX.z * owC + obC;
  let zA3 = xa3 * iX.w * owA + obA; let zB3 = xb3 * iX.w * owB + obB; let zC3 = xc3 * iX.w * owC + obC;

  // 6. Coalesced striped group pool (unrolled — zero local array spills, 1 atomic per 64 verts!)
  let g0 = (bitcast<u32>(candPin[baseVid].w) >> 1u) & 0x3fffffffu;
  let bucket = (baseVid >> 6u) % params.poolBuckets;
  var sumA = vec4<f32>(0.0);
  var sumB = vec4<f32>(0.0);
  var sumC = vec4<f32>(0.0);
  if (vid0 + 0u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 0u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + zA0; sumB = sumB + zB0; sumC = sumC + zC0; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, zA0.x); atomic_add_pool(bIdx + 1u, zA0.y); atomic_add_pool(bIdx + 2u, zA0.z); atomic_add_pool(bIdx + 3u, zA0.w);
      atomic_add_pool(bIdx + 4u, zB0.x); atomic_add_pool(bIdx + 5u, zB0.y); atomic_add_pool(bIdx + 6u, zB0.z); atomic_add_pool(bIdx + 7u, zB0.w);
      atomic_add_pool(bIdx + 8u, zC0.x); atomic_add_pool(bIdx + 9u, zC0.y); atomic_add_pool(bIdx + 10u, zC0.z); atomic_add_pool(bIdx + 11u, zC0.w);
    }
  }
  if (vid0 + 1u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 1u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + zA1; sumB = sumB + zB1; sumC = sumC + zC1; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, zA1.x); atomic_add_pool(bIdx + 1u, zA1.y); atomic_add_pool(bIdx + 2u, zA1.z); atomic_add_pool(bIdx + 3u, zA1.w);
      atomic_add_pool(bIdx + 4u, zB1.x); atomic_add_pool(bIdx + 5u, zB1.y); atomic_add_pool(bIdx + 6u, zB1.z); atomic_add_pool(bIdx + 7u, zB1.w);
      atomic_add_pool(bIdx + 8u, zC1.x); atomic_add_pool(bIdx + 9u, zC1.y); atomic_add_pool(bIdx + 10u, zC1.z); atomic_add_pool(bIdx + 11u, zC1.w);
    }
  }
  if (vid0 + 2u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 2u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + zA2; sumB = sumB + zB2; sumC = sumC + zC2; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, zA2.x); atomic_add_pool(bIdx + 1u, zA2.y); atomic_add_pool(bIdx + 2u, zA2.z); atomic_add_pool(bIdx + 3u, zA2.w);
      atomic_add_pool(bIdx + 4u, zB2.x); atomic_add_pool(bIdx + 5u, zB2.y); atomic_add_pool(bIdx + 6u, zB2.z); atomic_add_pool(bIdx + 7u, zB2.w);
      atomic_add_pool(bIdx + 8u, zC2.x); atomic_add_pool(bIdx + 9u, zC2.y); atomic_add_pool(bIdx + 10u, zC2.z); atomic_add_pool(bIdx + 11u, zC2.w);
    }
  }
  if (vid0 + 3u < params.numVerts) {
    let g = (bitcast<u32>(candPin[vid0 + 3u].w) >> 1u) & 0x3fffffffu;
    if (g == g0) { sumA = sumA + zA3; sumB = sumB + zB3; sumC = sumC + zC3; }
    else {
      let bIdx = (g * params.poolBuckets + bucket) * 96u + c0 * 4u;
      atomic_add_pool(bIdx + 0u, zA3.x); atomic_add_pool(bIdx + 1u, zA3.y); atomic_add_pool(bIdx + 2u, zA3.z); atomic_add_pool(bIdx + 3u, zA3.w);
      atomic_add_pool(bIdx + 4u, zB3.x); atomic_add_pool(bIdx + 5u, zB3.y); atomic_add_pool(bIdx + 6u, zB3.z); atomic_add_pool(bIdx + 7u, zB3.w);
      atomic_add_pool(bIdx + 8u, zC3.x); atomic_add_pool(bIdx + 9u, zC3.y); atomic_add_pool(bIdx + 10u, zC3.z); atomic_add_pool(bIdx + 11u, zC3.w);
    }
  }
  sRed[ty * 24u + c0] = sumA;
  sRed[ty * 24u + c0 + 1u] = sumB;
  sRed[ty * 24u + c0 + 2u] = sumC;
  workgroupBarrier();
  if (ty < 8u) {
    sRed[ty * 24u + c0] = sRed[ty * 24u + c0] + sRed[(ty + 8u) * 24u + c0];
    sRed[ty * 24u + c0 + 1u] = sRed[ty * 24u + c0 + 1u] + sRed[(ty + 8u) * 24u + c0 + 1u];
    sRed[ty * 24u + c0 + 2u] = sRed[ty * 24u + c0 + 2u] + sRed[(ty + 8u) * 24u + c0 + 2u];
  }
  workgroupBarrier();
  if (ty < 4u) {
    sRed[ty * 24u + c0] = sRed[ty * 24u + c0] + sRed[(ty + 4u) * 24u + c0];
    sRed[ty * 24u + c0 + 1u] = sRed[ty * 24u + c0 + 1u] + sRed[(ty + 4u) * 24u + c0 + 1u];
    sRed[ty * 24u + c0 + 2u] = sRed[ty * 24u + c0 + 2u] + sRed[(ty + 4u) * 24u + c0 + 2u];
  }
  workgroupBarrier();
  if (ty < 2u) {
    sRed[ty * 24u + c0] = sRed[ty * 24u + c0] + sRed[(ty + 2u) * 24u + c0];
    sRed[ty * 24u + c0 + 1u] = sRed[ty * 24u + c0 + 1u] + sRed[(ty + 2u) * 24u + c0 + 1u];
    sRed[ty * 24u + c0 + 2u] = sRed[ty * 24u + c0 + 2u] + sRed[(ty + 2u) * 24u + c0 + 2u];
  }
  workgroupBarrier();
  if (ty == 0u) {
    let tA = sRed[c0] + sRed[24u + c0];
    let tB = sRed[c0 + 1u] + sRed[24u + c0 + 1u];
    let tC = sRed[c0 + 2u] + sRed[24u + c0 + 2u];
    let bIdx = (g0 * params.poolBuckets + bucket) * 96u + c0 * 4u;
    atomic_add_pool(bIdx + 0u, tA.x); atomic_add_pool(bIdx + 1u, tA.y);
    atomic_add_pool(bIdx + 2u, tA.z); atomic_add_pool(bIdx + 3u, tA.w);
    atomic_add_pool(bIdx + 4u, tB.x); atomic_add_pool(bIdx + 5u, tB.y);
    atomic_add_pool(bIdx + 6u, tB.z); atomic_add_pool(bIdx + 7u, tB.w);
    atomic_add_pool(bIdx + 8u, tC.x); atomic_add_pool(bIdx + 9u, tC.y);
    atomic_add_pool(bIdx + 10u, tC.z); atomic_add_pool(bIdx + 11u, tC.w);
  }
  workgroupBarrier();

  // 7. direction_head: Linear(96->96, SiLU) -> Linear(96->3, tanh) (final projection in FP32)
  let zMat = M4x12H(
    vec4<f16>(zA0), vec4<f16>(zB0), vec4<f16>(zC0),
    vec4<f16>(zA1), vec4<f16>(zB1), vec4<f16>(zC1),
    vec4<f16>(zA2), vec4<f16>(zB2), vec4<f16>(zC2),
    vec4<f16>(zA3), vec4<f16>(zB3), vec4<f16>(zC3),
  );
  let d0Raw = gemm_96x96(
    tx, ty, tid, WV_DIR0_W, zMat,
    weights[WV_DIR0_B + c0], weights[WV_DIR0_B + c0 + 1u], weights[WV_DIR0_B + c0 + 2u],
  );

  let wd0 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 0u]).xyz;
  let wd1 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 1u]).xyz;
  let wd2 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 2u]).xyz;
  let wd3 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 3u]).xyz;
  let wd4 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 4u]).xyz;
  let wd5 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 5u]).xyz;
  let wd6 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 6u]).xyz;
  let wd7 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 7u]).xyz;
  let wd8 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 8u]).xyz;
  let wd9 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 9u]).xyz;
  let wd10 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 10u]).xyz;
  let wd11 = vec4<f32>(weights[WV_DIR2_W + c0 * 4u + 11u]).xyz;
  let pA0 = silu4(vec4<f32>(d0Raw.a0)); let pB0 = silu4(vec4<f32>(d0Raw.b0)); let pC0 = silu4(vec4<f32>(d0Raw.c0));
  let pA1 = silu4(vec4<f32>(d0Raw.a1)); let pB1 = silu4(vec4<f32>(d0Raw.b1)); let pC1 = silu4(vec4<f32>(d0Raw.c1));
  let pA2 = silu4(vec4<f32>(d0Raw.a2)); let pB2 = silu4(vec4<f32>(d0Raw.b2)); let pC2 = silu4(vec4<f32>(d0Raw.c2));
  let pA3 = silu4(vec4<f32>(d0Raw.a3)); let pB3 = silu4(vec4<f32>(d0Raw.b3)); let pC3 = silu4(vec4<f32>(d0Raw.c3));
  let d3_0 = pA0.x * wd0 + pA0.y * wd1 + pA0.z * wd2 + pA0.w * wd3 + pB0.x * wd4 + pB0.y * wd5 + pB0.z * wd6 + pB0.w * wd7 + pC0.x * wd8 + pC0.y * wd9 + pC0.z * wd10 + pC0.w * wd11;
  let d3_1 = pA1.x * wd0 + pA1.y * wd1 + pA1.z * wd2 + pA1.w * wd3 + pB1.x * wd4 + pB1.y * wd5 + pB1.z * wd6 + pB1.w * wd7 + pC1.x * wd8 + pC1.y * wd9 + pC1.z * wd10 + pC1.w * wd11;
  let d3_2 = pA2.x * wd0 + pA2.y * wd1 + pA2.z * wd2 + pA2.w * wd3 + pB2.x * wd4 + pB2.y * wd5 + pB2.z * wd6 + pB2.w * wd7 + pC2.x * wd8 + pC2.y * wd9 + pC2.z * wd10 + pC2.w * wd11;
  let d3_3 = pA3.x * wd0 + pA3.y * wd1 + pA3.z * wd2 + pA3.w * wd3 + pB3.x * wd4 + pB3.y * wd5 + pB3.z * wd6 + pB3.w * wd7 + pC3.x * wd8 + pC3.y * wd9 + pC3.z * wd10 + pC3.w * wd11;
  let bDir2 = vec4<f32>(weights[WV_DIR2_B]).xyz;
  for (var half = 0u; half < 2u; half = half + 1u) {
    if ((ty >> 3u) == half) {
      let tyRel = ty & 7u;
      sRed[(tyRel * 4u + 0u) * 8u + tx] = vec4<f32>(d3_0, 0.0);
      sRed[(tyRel * 4u + 1u) * 8u + tx] = vec4<f32>(d3_1, 0.0);
      sRed[(tyRel * 4u + 2u) * 8u + tx] = vec4<f32>(d3_2, 0.0);
      sRed[(tyRel * 4u + 3u) * 8u + tx] = vec4<f32>(d3_3, 0.0);
    }
    workgroupBarrier();
    if (tid < 32u) {
      let vid = baseVid + half * 32u + tid;
      if (vid < params.numVerts) {
        let rOff = tid * 8u;
        let s3 = bDir2 + sRed[rOff].xyz + sRed[rOff + 1u].xyz + sRed[rOff + 2u].xyz + sRed[rOff + 3u].xyz
               + sRed[rOff + 4u].xyz + sRed[rOff + 5u].xyz + sRed[rOff + 6u].xyz + sRed[rOff + 7u].xyz;
        direction[vid] = vec4<f32>(tanh(clamp(s3, vec3<f32>(-20.0), vec3<f32>(20.0))), 0.0);
      }
    }
    workgroupBarrier();
  }
}

// FP16-accelerated NeDORigid Stage 2 GNN: CSR joint neighbor mean -> proj(192->192) -> norm2
// -> MLP(192->768->192, exact erf-GELU) -> output_norm -> direction_head(192->192->6, tanh)
// + group mean pool scatter into rigidPoolAtomic[G * 192].
// @workgroup_size(192): 1 body per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// Hidden linears use K-blocked vec4<f16> weights & native vec4<f16> FMAs (4x fewer loads + 2x ALU);
// LayerNorm stats, residual adds, GELU, SiLU, pool scatter, and direction head stay strictly FP32.
// Shared memory: sVec4[48] (384 B) + sMlp4[192] (1,536 B) + sRed[192] (768 B)
//              + sDirA[192] (3,072 B) + sDirB[192] (1,536 B) = 7,296 bytes.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

enable f16;

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32,
  _pad: u32,
}

const WV_PROJ_W: u32 = 11520u;
const WV_PROJ_B: u32 = 20736u;
const WV_NORM2_W: u32 = 20784u;
const WV_NORM2_B: u32 = 20832u;
const WV_MLP0_W: u32 = 20880u;
const WV_MLP0_B: u32 = 57744u;
const WV_MLP2_W: u32 = 57936u;
const WV_MLP2_B: u32 = 94800u;
const WV_OUTNORM_W: u32 = 94848u;
const WV_OUTNORM_B: u32 = 94896u;
const WV_DIR0_W: u32 = 94944u;
const WV_DIR0_B: u32 = 104160u;
const WV_DIR2_W0: u32 = 104208u;
const WV_DIR2_W1: u32 = 104400u;
const WV_DIR2_B: u32 = 104592u;
const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read> rigidH0V: array<f32>; // B * 384 (192 h0 + 192 v)
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rigidWeights: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> rigidDirProp: array<f32>; // B * 12
@group(0) @binding(7) var<storage, read_write> rigidPoolAtomic: array<atomic<u32>>; // G * 192

var<workgroup> sVec4: array<vec4<f16>, 48>;
var<workgroup> sMlp4: array<vec4<f16>, 192>;
var<workgroup> sRed: array<f32, 192>;
var<workgroup> sDirA: array<vec4<f32>, 192>;
var<workgroup> sDirB: array<vec2<f32>, 192>;

fn atomicAddPool(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits = atomicLoad(&rigidPoolAtomic[idx]);
  loop {
    let newBits = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&rigidPoolAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn erf_approx(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - poly * exp(-ax * ax);
  return select(y, -y, x < 0.0);
}

fn gelu_exact(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erf_approx(x * INV_SQRT2));
}

fn hsum4(v: vec4<f16>) -> f32 {
  let vf = vec4<f32>(v);
  return (vf.x + vf.y) + (vf.z + vf.w);
}

fn layernorm192(t: u32, val: f32, wvOff: u32, bvOff: u32) -> f32 {
  sRed[t] = val;
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 128u]; }
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 64u]; }
  workgroupBarrier();
  if (t < 32u) { sRed[t] = sRed[t] + sRed[t + 32u]; }
  workgroupBarrier();
  if (t < 16u) { sRed[t] = sRed[t] + sRed[t + 16u]; }
  workgroupBarrier();
  if (t < 8u) { sRed[t] = sRed[t] + sRed[t + 8u]; }
  workgroupBarrier();
  let mean = (sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7]) * (1.0 / 192.0);
  workgroupBarrier();

  let d = val - mean;
  sRed[t] = d * d;
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 128u]; }
  workgroupBarrier();
  if (t < 64u) { sRed[t] = sRed[t] + sRed[t + 64u]; }
  workgroupBarrier();
  if (t < 32u) { sRed[t] = sRed[t] + sRed[t + 32u]; }
  workgroupBarrier();
  if (t < 16u) { sRed[t] = sRed[t] + sRed[t + 16u]; }
  workgroupBarrier();
  if (t < 8u) { sRed[t] = sRed[t] + sRed[t + 8u]; }
  workgroupBarrier();
  let varVal = (sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7]) * (1.0 / 192.0);
  let invStd = inverseSqrt(varVal + LN_EPS);
  let w = f32(rigidWeights[wvOff + (t >> 2u)][t & 3u]);
  let b = f32(rigidWeights[bvOff + (t >> 2u)][t & 3u]);
  return d * invStd * w + b;
}

@compute @workgroup_size(192)
fn rigid_nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let t = lid.x; // 0..191

  // 1. CSR joint neighbor mean of v -> sVec4[0..47]
  let rowStart = graphRowPtr[b];
  let rowEnd = graphRowPtr[b + 1u];
  let invDeg = 1.0 / f32(max(rowEnd - rowStart, 1u));
  var m = 0.0;
  for (var e = rowStart; e < rowEnd; e = e + 1u) {
    let nb = graphColIdx[e];
    m = m + rigidH0V[nb * 384u + 192u + t];
  }
  sRed[t] = m * invDeg;
  workgroupBarrier();
  if (t < 48u) {
    let i4 = t * 4u;
    sVec4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // 2. r = h0 + proj(m) (48 vec4<f16> K-blocks)
  var r0 = vec4<f16>(0.0h);
  var r1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 48u; kb = kb + 2u) {
    let base = WV_PROJ_W + kb * 192u + t;
    r0 = fma(rigidWeights[base], sVec4[kb], r0);
    r1 = fma(rigidWeights[base + 192u], sVec4[kb + 1u], r1);
  }
  let projBias = f32(rigidWeights[WV_PROJ_B + (t >> 2u)][t & 3u]);
  var r = rigidH0V[b * 384u + t] + projBias + hsum4(r0 + r1);

  // 3. norm2(r) -> sVec4[0..47]
  let n2 = layernorm192(t, r, WV_NORM2_W, WV_NORM2_B);
  workgroupBarrier();
  sRed[t] = n2;
  workgroupBarrier();
  if (t < 48u) {
    let i4 = t * 4u;
    sVec4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // 4. mlp0(192 -> 768) + GELU -> sMlp4[t] (thread t computes 4 consecutive outputs 4*t + 0..3!)
  var m0 = vec4<f16>(0.0h);
  var m1 = vec4<f16>(0.0h);
  var m2 = vec4<f16>(0.0h);
  var m3 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 48u; kb = kb + 1u) {
    let x4 = sVec4[kb];
    let base = WV_MLP0_W + kb * 768u + t;
    m0 = fma(rigidWeights[base + 0u], x4, m0);
    m1 = fma(rigidWeights[base + 192u], x4, m1);
    m2 = fma(rigidWeights[base + 384u], x4, m2);
    m3 = fma(rigidWeights[base + 576u], x4, m3);
  }
  let mb = vec4<f32>(rigidWeights[WV_MLP0_B + t]);
  sMlp4[t] = vec4<f16>(
    f16(gelu_exact(mb.x + hsum4(m0))),
    f16(gelu_exact(mb.y + hsum4(m1))),
    f16(gelu_exact(mb.z + hsum4(m2))),
    f16(gelu_exact(mb.w + hsum4(m3))),
  );
  workgroupBarrier();

  // 5. x = r + mlp2(768 -> 192) (192 vec4<f16> K-blocks, 2x unrolled)
  var p0 = vec4<f16>(0.0h);
  var p1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 192u; kb = kb + 2u) {
    let base = WV_MLP2_W + kb * 192u + t;
    p0 = fma(rigidWeights[base], sMlp4[kb], p0);
    p1 = fma(rigidWeights[base + 192u], sMlp4[kb + 1u], p1);
  }
  let mlp2Bias = f32(rigidWeights[WV_MLP2_B + (t >> 2u)][t & 3u]);
  r = r + mlp2Bias + hsum4(p0 + p1);

  // 6. z = output_norm(x) (strictly FP32)
  let z = layernorm192(t, r, WV_OUTNORM_W, WV_OUTNORM_B);
  workgroupBarrier();
  sRed[t] = z;

  // Scatter z into group pool sum (strictly FP32)
  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let g = (flags >> 16u) & 0x7fffu;
  atomicAddPool(g * 192u + t, z);
  workgroupBarrier();
  if (t < 48u) {
    let i4 = t * 4u;
    sVec4[t] = vec4<f16>(f16(sRed[i4]), f16(sRed[i4 + 1u]), f16(sRed[i4 + 2u]), f16(sRed[i4 + 3u]));
  }
  workgroupBarrier();

  // 7. direction_head.0 (192 -> 192, SiLU) -> FP32 hid
  var d0 = vec4<f16>(0.0h);
  var d1 = vec4<f16>(0.0h);
  for (var kb = 0u; kb < 48u; kb = kb + 2u) {
    let base = WV_DIR0_W + kb * 192u + t;
    d0 = fma(rigidWeights[base], sVec4[kb], d0);
    d1 = fma(rigidWeights[base + 192u], sVec4[kb + 1u], d1);
  }
  let dir0Bias = f32(rigidWeights[WV_DIR0_B + (t >> 2u)][t & 3u]);
  let hid = silu(dir0Bias + hsum4(d0 + d1));

  // 8. direction_head.2 (192 -> 6, tanh): vectorized cooperative 192-thread tree reduction in FP32
  sDirA[t] = vec4<f32>(rigidWeights[WV_DIR2_W0 + t]) * hid;
  sDirB[t] = vec2<f32>(rigidWeights[WV_DIR2_W1 + t].xy) * hid;
  workgroupBarrier();

  if (t < 64u) {
    sDirA[t] = sDirA[t] + sDirA[t + 128u];
    sDirB[t] = sDirB[t] + sDirB[t + 128u];
  }
  workgroupBarrier();
  if (t < 64u) {
    sDirA[t] = sDirA[t] + sDirA[t + 64u];
    sDirB[t] = sDirB[t] + sDirB[t + 64u];
  }
  workgroupBarrier();
  if (t < 32u) {
    sDirA[t] = sDirA[t] + sDirA[t + 32u];
    sDirB[t] = sDirB[t] + sDirB[t + 32u];
  }
  workgroupBarrier();
  if (t < 16u) {
    sDirA[t] = sDirA[t] + sDirA[t + 16u];
    sDirB[t] = sDirB[t] + sDirB[t + 16u];
  }
  workgroupBarrier();
  if (t < 8u) {
    sDirA[t] = sDirA[t] + sDirA[t + 8u];
    sDirB[t] = sDirB[t] + sDirB[t + 8u];
  }
  workgroupBarrier();

  if (t == 0u) {
    let sumA = vec4<f32>(rigidWeights[WV_DIR2_B])
      + sDirA[0] + sDirA[1] + sDirA[2] + sDirA[3] + sDirA[4] + sDirA[5] + sDirA[6] + sDirA[7];
    let sumB = vec2<f32>(rigidWeights[WV_DIR2_B + 1u].xy)
      + sDirB[0] + sDirB[1] + sDirB[2] + sDirB[3] + sDirB[4] + sDirB[5] + sDirB[6] + sDirB[7];
    let outA = tanh(clamp(sumA, vec4<f32>(-20.0), vec4<f32>(20.0)));
    let outB = tanh(clamp(sumB, vec2<f32>(-20.0), vec2<f32>(20.0)));
    let baseOut = b * 12u;
    rigidDirProp[baseOut + 0u] = outA.x;
    rigidDirProp[baseOut + 1u] = outA.y;
    rigidDirProp[baseOut + 2u] = outA.z;
    rigidDirProp[baseOut + 3u] = outA.w;
    rigidDirProp[baseOut + 4u] = outB.x;
    rigidDirProp[baseOut + 5u] = outB.y;
  }
}

// NeDORigid Stage 2 GNN: CSR joint neighbor mean -> proj(192->192) -> norm2
// -> MLP(192->768->192, exact erf-GELU) -> output_norm -> direction_head(192->192->6, tanh)
// + group mean pool scatter into rigidPoolAtomic[G * 192].
// @workgroup_size(192): 1 body per workgroup (6 exact 32-wide SIMDgroups), 1 channel per thread.
// Hidden linears use transposed [in, out] weights; dir2 uses row-major [6, 192] with parallel reduction.
// Shared memory: sVec[192] + sMlp[768] + sRed[192] = 4,608 bytes.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct RigidNnParams {
  numBodies: u32,
  numGroups: u32,
  scaleResponse: u32,
  _pad: u32,
}

const W_PROJ_W: u32 = 45696u;
const W_PROJ_B: u32 = 82560u;
const W_NORM2_W: u32 = 82752u;
const W_NORM2_B: u32 = 82944u;
const W_MLP0_W: u32 = 83136u;
const W_MLP0_B: u32 = 230592u;
const W_MLP2_W: u32 = 231360u;
const W_MLP2_B: u32 = 378816u;
const W_OUTNORM_W: u32 = 379008u;
const W_OUTNORM_B: u32 = 379200u;
const W_DIR0_W: u32 = 379392u;
const W_DIR0_B: u32 = 416256u;
const W_DIR2_W: u32 = 416448u;
const W_DIR2_B: u32 = 417600u;
const LN_EPS: f32 = 1e-5;
const INV_SQRT2: f32 = 0.7071067811865475;

@group(0) @binding(0) var<uniform> params: RigidNnParams;
@group(0) @binding(1) var<storage, read> rigidH0V: array<f32>; // B * 384 (192 h0 + 192 v)
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rigidWeights: array<f32>;
@group(0) @binding(6) var<storage, read_write> rigidDirProp: array<f32>; // B * 12
@group(0) @binding(7) var<storage, read_write> rigidPoolAtomic: array<atomic<u32>>; // G * 192

var<workgroup> sVec: array<f32, 192>;
var<workgroup> sMlp: array<f32, 768>;
var<workgroup> sRed: array<f32, 192>;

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

fn layernorm192(t: u32, val: f32, wOff: u32, bOff: u32) -> f32 {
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
  return d * invStd * rigidWeights[wOff + t] + rigidWeights[bOff + t];
}

@compute @workgroup_size(192)
fn rigid_nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let t = lid.x; // 0..191

  // 1. CSR joint neighbor mean of v
  let rowStart = graphRowPtr[b];
  let rowEnd = graphRowPtr[b + 1u];
  let invDeg = 1.0 / f32(max(rowEnd - rowStart, 1u));
  var m = 0.0;
  for (var e = rowStart; e < rowEnd; e = e + 1u) {
    let nb = graphColIdx[e];
    m = m + rigidH0V[nb * 384u + 192u + t];
  }
  sVec[t] = m * invDeg;
  workgroupBarrier();

  // 2. r = h0 + proj(m) (transposed [192, 192])
  var r0 = rigidH0V[b * 384u + t] + rigidWeights[W_PROJ_B + t];
  var r1 = 0.0;
  var r2 = 0.0;
  var r3 = 0.0;
  for (var k = 0u; k < 192u; k = k + 4u) {
    let base = W_PROJ_W + k * 192u + t;
    r0 = fma(rigidWeights[base + 0u], sVec[k + 0u], r0);
    r1 = fma(rigidWeights[base + 192u], sVec[k + 1u], r1);
    r2 = fma(rigidWeights[base + 384u], sVec[k + 2u], r2);
    r3 = fma(rigidWeights[base + 576u], sVec[k + 3u], r3);
  }
  var r = (r0 + r1) + (r2 + r3);

  // 3. norm2(r) -> sVec
  let n2 = layernorm192(t, r, W_NORM2_W, W_NORM2_B);
  sVec[t] = n2;
  workgroupBarrier();

  // 4. mlp0(192 -> 768) + GELU -> sMlp (transposed [192, 768], 4 output blocks per thread)
  var m0 = rigidWeights[W_MLP0_B + t];
  var m1 = rigidWeights[W_MLP0_B + 192u + t];
  var m2 = rigidWeights[W_MLP0_B + 384u + t];
  var m3 = rigidWeights[W_MLP0_B + 576u + t];
  for (var k = 0u; k < 192u; k = k + 2u) {
    let x0 = sVec[k];
    let x1 = sVec[k + 1u];
    let b0 = W_MLP0_W + k * 768u + t;
    let b1 = b0 + 768u;
    m0 = fma(rigidWeights[b0 + 0u], x0, m0);
    m1 = fma(rigidWeights[b0 + 192u], x0, m1);
    m2 = fma(rigidWeights[b0 + 384u], x0, m2);
    m3 = fma(rigidWeights[b0 + 576u], x0, m3);
    m0 = fma(rigidWeights[b1 + 0u], x1, m0);
    m1 = fma(rigidWeights[b1 + 192u], x1, m1);
    m2 = fma(rigidWeights[b1 + 384u], x1, m2);
    m3 = fma(rigidWeights[b1 + 576u], x1, m3);
  }
  sMlp[t] = gelu_exact(m0);
  sMlp[192u + t] = gelu_exact(m1);
  sMlp[384u + t] = gelu_exact(m2);
  sMlp[576u + t] = gelu_exact(m3);
  workgroupBarrier();

  // 5. x = r + mlp2(768 -> 192) (transposed [768, 192])
  var p0 = rigidWeights[W_MLP2_B + t];
  var p1 = 0.0;
  var p2 = 0.0;
  var p3 = 0.0;
  for (var k = 0u; k < 768u; k = k + 4u) {
    let base = W_MLP2_W + k * 192u + t;
    p0 = fma(rigidWeights[base + 0u], sMlp[k + 0u], p0);
    p1 = fma(rigidWeights[base + 192u], sMlp[k + 1u], p1);
    p2 = fma(rigidWeights[base + 384u], sMlp[k + 2u], p2);
    p3 = fma(rigidWeights[base + 576u], sMlp[k + 3u], p3);
  }
  r = r + (p0 + p1) + (p2 + p3);

  // 6. z = output_norm(x)
  let z = layernorm192(t, r, W_OUTNORM_W, W_OUTNORM_B);
  sVec[t] = z;

  // Scatter z into group pool sum
  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let g = (flags >> 16u) & 0x7fffu;
  atomicAddPool(g * 192u + t, z);
  workgroupBarrier();

  // 7. direction_head.0 (192 -> 192, SiLU) -> register hid (transposed [192, 192])
  var d0 = rigidWeights[W_DIR0_B + t];
  var d1 = 0.0;
  var d2 = 0.0;
  var d3 = 0.0;
  for (var k = 0u; k < 192u; k = k + 4u) {
    let base = W_DIR0_W + k * 192u + t;
    d0 = fma(rigidWeights[base + 0u], sVec[k + 0u], d0);
    d1 = fma(rigidWeights[base + 192u], sVec[k + 1u], d1);
    d2 = fma(rigidWeights[base + 384u], sVec[k + 2u], d2);
    d3 = fma(rigidWeights[base + 576u], sVec[k + 3u], d3);
  }
  let hid = silu((d0 + d1) + (d2 + d3));
  workgroupBarrier();

  // 8. direction_head.2 (192 -> 6, tanh): cooperative 192-thread tree reduction (row-major [6, 192])
  sMlp[t]        = rigidWeights[W_DIR2_W + 0u * 192u + t] * hid;
  sMlp[192u + t] = rigidWeights[W_DIR2_W + 1u * 192u + t] * hid;
  sMlp[384u + t] = rigidWeights[W_DIR2_W + 2u * 192u + t] * hid;
  sMlp[576u + t] = rigidWeights[W_DIR2_W + 3u * 192u + t] * hid;
  sVec[t]        = rigidWeights[W_DIR2_W + 4u * 192u + t] * hid;
  sRed[t]        = rigidWeights[W_DIR2_W + 5u * 192u + t] * hid;
  workgroupBarrier();

  if (t < 64u) {
    sMlp[t]        = sMlp[t]        + sMlp[t + 128u];
    sMlp[192u + t] = sMlp[192u + t] + sMlp[192u + t + 128u];
    sMlp[384u + t] = sMlp[384u + t] + sMlp[384u + t + 128u];
    sMlp[576u + t] = sMlp[576u + t] + sMlp[576u + t + 128u];
    sVec[t]        = sVec[t]        + sVec[t + 128u];
    sRed[t]        = sRed[t]        + sRed[t + 128u];
  }
  workgroupBarrier();
  if (t < 64u) {
    sMlp[t]        = sMlp[t]        + sMlp[t + 64u];
    sMlp[192u + t] = sMlp[192u + t] + sMlp[192u + t + 64u];
    sMlp[384u + t] = sMlp[384u + t] + sMlp[384u + t + 64u];
    sMlp[576u + t] = sMlp[576u + t] + sMlp[576u + t + 64u];
    sVec[t]        = sVec[t]        + sVec[t + 64u];
    sRed[t]        = sRed[t]        + sRed[t + 64u];
  }
  workgroupBarrier();
  if (t < 32u) {
    sMlp[t]        = sMlp[t]        + sMlp[t + 32u];
    sMlp[192u + t] = sMlp[192u + t] + sMlp[192u + t + 32u];
    sMlp[384u + t] = sMlp[384u + t] + sMlp[384u + t + 32u];
    sMlp[576u + t] = sMlp[576u + t] + sMlp[576u + t + 32u];
    sVec[t]        = sVec[t]        + sVec[t + 32u];
    sRed[t]        = sRed[t]        + sRed[t + 32u];
  }
  workgroupBarrier();
  if (t < 16u) {
    sMlp[t]        = sMlp[t]        + sMlp[t + 16u];
    sMlp[192u + t] = sMlp[192u + t] + sMlp[192u + t + 16u];
    sMlp[384u + t] = sMlp[384u + t] + sMlp[384u + t + 16u];
    sMlp[576u + t] = sMlp[576u + t] + sMlp[576u + t + 16u];
    sVec[t]        = sVec[t]        + sVec[t + 16u];
    sRed[t]        = sRed[t]        + sRed[t + 16u];
  }
  workgroupBarrier();
  if (t < 8u) {
    sMlp[t]        = sMlp[t]        + sMlp[t + 8u];
    sMlp[192u + t] = sMlp[192u + t] + sMlp[192u + t + 8u];
    sMlp[384u + t] = sMlp[384u + t] + sMlp[384u + t + 8u];
    sMlp[576u + t] = sMlp[576u + t] + sMlp[576u + t + 8u];
    sVec[t]        = sVec[t]        + sVec[t + 8u];
    sRed[t]        = sRed[t]        + sRed[t + 8u];
  }
  workgroupBarrier();

  if (t < 6u) {
    var acc = rigidWeights[W_DIR2_B + t];
    if (t < 4u) {
      let base = t * 192u;
      acc = acc + sMlp[base + 0u] + sMlp[base + 1u] + sMlp[base + 2u] + sMlp[base + 3u]
                + sMlp[base + 4u] + sMlp[base + 5u] + sMlp[base + 6u] + sMlp[base + 7u];
    } else if (t == 4u) {
      acc = acc + sVec[0] + sVec[1] + sVec[2] + sVec[3] + sVec[4] + sVec[5] + sVec[6] + sVec[7];
    } else {
      acc = acc + sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7];
    }
    rigidDirProp[b * 12u + t] = tanh(clamp(acc, -20.0, 20.0));
  }
}

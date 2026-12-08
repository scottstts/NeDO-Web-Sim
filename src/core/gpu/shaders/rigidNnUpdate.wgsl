// NeDORigid Stage 2 GNN: CSR joint neighbor mean -> proj(192->192) -> norm2
// -> MLP(192->768->192, exact erf-GELU) -> output_norm -> direction_head(192->192->6, tanh)
// + group mean pool scatter into rigidPoolAtomic[G * 192].
// @workgroup_size(48): 1 body per workgroup, 4 channels/thread.
// Shared memory: sVec[192] + sMlp[768] + sRed[48] = 4,032 bytes.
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
@group(0) @binding(1) var<storage, read> rigidH0V: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rigidWeights: array<f32>;
@group(0) @binding(6) var<storage, read_write> rigidDirProp: array<f32>; // B * 12
@group(0) @binding(7) var<storage, read_write> rigidPoolAtomic: array<atomic<u32>>; // G * 192

var<workgroup> sVec: array<f32, 192>;
var<workgroup> sMlp: array<f32, 768>;
var<workgroup> sRed: array<f32, 48>;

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

fn layernorm192(t: u32, val: vec4<f32>, wOff: u32, bOff: u32) -> vec4<f32> {
  sRed[t] = val.x + val.y + val.z + val.w;
  workgroupBarrier();
  var mean = 0.0;
  for (var i = 0u; i < 48u; i = i + 1u) { mean = mean + sRed[i]; }
  mean = mean * (1.0 / 192.0);
  workgroupBarrier();
  let d = val - vec4<f32>(mean);
  sRed[t] = dot(d, d);
  workgroupBarrier();
  var varSum = 0.0;
  for (var i = 0u; i < 48u; i = i + 1u) { varSum = varSum + sRed[i]; }
  workgroupBarrier();
  let invStd = inverseSqrt(varSum * (1.0 / 192.0) + LN_EPS);
  let c0 = t * 4u;
  let w = vec4<f32>(
    rigidWeights[wOff + c0 + 0u],
    rigidWeights[wOff + c0 + 1u],
    rigidWeights[wOff + c0 + 2u],
    rigidWeights[wOff + c0 + 3u],
  );
  let b = vec4<f32>(
    rigidWeights[bOff + c0 + 0u],
    rigidWeights[bOff + c0 + 1u],
    rigidWeights[bOff + c0 + 2u],
    rigidWeights[bOff + c0 + 3u],
  );
  return d * invStd * w + b;
}

@compute @workgroup_size(48)
fn rigid_nn_update(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let t = lid.x;
  let c0 = t * 4u;

  // 1. CSR joint neighbor mean of v
  let rowStart = graphRowPtr[b];
  let rowEnd = graphRowPtr[b + 1u];
  let invDeg = 1.0 / f32(max(rowEnd - rowStart, 1u));
  var m = vec4<f32>(0.0);
  for (var e = rowStart; e < rowEnd; e = e + 1u) {
    let nb = graphColIdx[e];
    m = m + rigidH0V[nb * 96u + 48u + t];
  }
  m = m * invDeg;
  sVec[c0 + 0u] = m.x;
  sVec[c0 + 1u] = m.y;
  sVec[c0 + 2u] = m.z;
  sVec[c0 + 3u] = m.w;
  workgroupBarrier();

  // 2. r = h0 + proj(m)
  var r = rigidH0V[b * 96u + t];
  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_PROJ_B + o];
    let row = W_PROJ_W + o * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sVec[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sVec[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sVec[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sVec[k + 3u], acc);
    }
    r[j] = r[j] + acc;
  }

  // 3. norm2(r) -> sVec
  let n2 = layernorm192(t, r, W_NORM2_W, W_NORM2_B);
  sVec[c0 + 0u] = n2.x;
  sVec[c0 + 1u] = n2.y;
  sVec[c0 + 2u] = n2.z;
  sVec[c0 + 3u] = n2.w;
  workgroupBarrier();

  // 4. mlp0(192 -> 768) + GELU -> sMlp (each thread computes 16 rows)
  let m0Base = t * 16u;
  for (var j = 0u; j < 16u; j = j + 1u) {
    let o = m0Base + j;
    var acc = rigidWeights[W_MLP0_B + o];
    let row = W_MLP0_W + o * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sVec[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sVec[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sVec[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sVec[k + 3u], acc);
    }
    sMlp[o] = gelu_exact(acc);
  }
  workgroupBarrier();

  // 5. x = r + mlp2(768 -> 192)
  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_MLP2_B + o];
    let row = W_MLP2_W + o * 768u;
    for (var k = 0u; k < 768u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sMlp[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sMlp[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sMlp[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sMlp[k + 3u], acc);
    }
    r[j] = r[j] + acc;
  }

  // 6. z = output_norm(x)
  let z = layernorm192(t, r, W_OUTNORM_W, W_OUTNORM_B);
  sVec[c0 + 0u] = z.x;
  sVec[c0 + 1u] = z.y;
  sVec[c0 + 2u] = z.z;
  sVec[c0 + 3u] = z.w;

  // Scatter z into group pool sum
  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let g = (flags >> 16u) & 0x7fffu;
  let poolBase = g * 192u + c0;
  atomicAddPool(poolBase + 0u, z.x);
  atomicAddPool(poolBase + 1u, z.y);
  atomicAddPool(poolBase + 2u, z.z);
  atomicAddPool(poolBase + 3u, z.w);
  workgroupBarrier();

  // 7. direction_head.0 (192 -> 192, SiLU) -> store in sMlp[0..191]
  for (var j = 0u; j < 4u; j = j + 1u) {
    let o = c0 + j;
    var acc = rigidWeights[W_DIR0_B + o];
    let row = W_DIR0_W + o * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sVec[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sVec[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sVec[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sVec[k + 3u], acc);
    }
    sMlp[o] = silu(acc);
  }
  workgroupBarrier();

  // 8. direction_head.2 (192 -> 6, tanh)
  if (t < 6u) {
    var acc = rigidWeights[W_DIR2_B + t];
    let row = W_DIR2_W + t * 192u;
    for (var k = 0u; k < 192u; k = k + 4u) {
      acc = fma(rigidWeights[row + k + 0u], sMlp[k + 0u], acc);
      acc = fma(rigidWeights[row + k + 1u], sMlp[k + 1u], acc);
      acc = fma(rigidWeights[row + k + 2u], sMlp[k + 2u], acc);
      acc = fma(rigidWeights[row + k + 3u], sMlp[k + 3u], acc);
    }
    rigidDirProp[b * 12u + t] = tanh(clamp(acc, -20.0, 20.0));
  }
}

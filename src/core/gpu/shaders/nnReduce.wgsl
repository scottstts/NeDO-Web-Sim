// Stage 1 of NeDO GNN: Pin masking + overflow-safe per-group free-vertex RMS reduction.
// Workgroup-reduced @workgroup_size(128) for BOTH peak/counts and sumSq (128x fewer global atomics!).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).
//
// groupStats layout (4 u32s per solver group g):
//   [g*4 + 0] = bitcast<u32>(peak)   (atomicMax on non-negative f32)
//   [g*4 + 1] = bitcast<u32>(sumSq)  (CAS atomicAddF32)
//   [g*4 + 2] = freeCount            (atomicAdd)
//   [g*4 + 3] = vertCount            (atomicAdd)

struct NnReduceParams {
  numVerts: u32,
  numGroups: u32,
  _pad0: u32,
  _pad1: u32,
}

const F32_TINY: f32 = 1.17549435e-38;

@group(0) @binding(0) var<uniform> params: NnReduceParams;
@group(0) @binding(1) var<storage, read> gradBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rawGrad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> groupStats: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> groupState: array<vec4<f32>>; // xyz = logScale, w = rms

var<workgroup> smemF32: array<f32, 128>;
var<workgroup> smemFree: array<u32, 128>;
var<workgroup> smemVert: array<u32, 128>;
var<workgroup> smemGrp: array<u32, 128>;

fn atomic_add_f32(idx: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&groupStats[idx]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&groupStats[idx], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(128)
fn nn_reduce_peak(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;

  var g = 0xffffffffu;
  var pk = 0.0;
  var isFree = 0u;
  var isValid = 0u;
  if (i < params.numVerts) {
    isValid = 1u;
    let flags = bitcast<u32>(candPin[i].w);
    let isPinned = (flags & 1u) != 0u;
    g = (flags >> 1u) & 0x3fffffffu;
    if (isPinned) {
      rawGrad[i] = vec4<f32>(0.0);
    } else {
      let gr = gradBuf[i].xyz;
      rawGrad[i] = vec4<f32>(gr, 0.0);
      isFree = 1u;
      pk = max(abs(gr.x), max(abs(gr.y), abs(gr.z)));
    }
  }

  smemGrp[lane] = g;
  workgroupBarrier();

  let g0 = smemGrp[0];
  let inG0 = (g0 != 0xffffffffu) && (g == g0);
  smemF32[lane] = select(0.0, pk, inG0);
  smemFree[lane] = select(0u, isFree, inG0);
  smemVert[lane] = select(0u, isValid, inG0);
  workgroupBarrier();

  if (lane < 64u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 64u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 64u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 64u];
  }
  workgroupBarrier();
  if (lane < 32u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 32u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 32u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 32u];
  }
  workgroupBarrier();
  if (lane < 16u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 16u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 16u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 16u];
  }
  workgroupBarrier();
  if (lane < 8u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 8u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 8u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 8u];
  }
  workgroupBarrier();
  if (lane < 4u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 4u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 4u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 4u];
  }
  workgroupBarrier();
  if (lane < 2u) {
    smemF32[lane] = max(smemF32[lane], smemF32[lane + 2u]);
    smemFree[lane] = smemFree[lane] + smemFree[lane + 2u];
    smemVert[lane] = smemVert[lane] + smemVert[lane + 2u];
  }
  workgroupBarrier();

  if (lane == 0u && g0 != 0xffffffffu) {
    let maxPk = max(smemF32[0], smemF32[1]);
    let totFree = smemFree[0] + smemFree[1];
    let totVert = smemVert[0] + smemVert[1];
    if (maxPk > 0.0) { atomicMax(&groupStats[g0 * 4u], bitcast<u32>(maxPk)); }
    if (totFree > 0u) { atomicAdd(&groupStats[g0 * 4u + 2u], totFree); }
    if (totVert > 0u) { atomicAdd(&groupStats[g0 * 4u + 3u], totVert); }
  }
  if (!inG0 && g != 0xffffffffu) {
    atomicAdd(&groupStats[g * 4u + 3u], 1u);
    if (isFree != 0u) {
      atomicAdd(&groupStats[g * 4u + 2u], 1u);
      if (pk > 0.0) { atomicMax(&groupStats[g * 4u], bitcast<u32>(pk)); }
    }
  }
}

@compute @workgroup_size(128)
fn nn_reduce_sq(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = gid.x;
  let lane = lid.x;

  var sq = 0.0;
  var g = 0xffffffffu;
  if (i < params.numVerts) {
    let flags = bitcast<u32>(candPin[i].w);
    let isPinned = (flags & 1u) != 0u;
    g = (flags >> 1u) & 0x3fffffffu;
    if (!isPinned) {
      let pk = bitcast<f32>(atomicLoad(&groupStats[g * 4u]));
      let denom = select(1.0, pk, pk > 0.0);
      let s = rawGrad[i].xyz / denom;
      sq = dot(s, s);
    }
  }
  smemGrp[lane] = g;
  workgroupBarrier();

  let g0 = smemGrp[0];
  let inG0 = (g0 != 0xffffffffu) && (g == g0);
  smemF32[lane] = select(0.0, sq, inG0);
  workgroupBarrier();

  if (lane < 64u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 64u]; }
  workgroupBarrier();
  if (lane < 32u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 32u]; }
  workgroupBarrier();
  if (lane < 16u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smemF32[lane] = smemF32[lane] + smemF32[lane + 2u]; }
  workgroupBarrier();

  if (lane == 0u && g0 != 0xffffffffu) {
    let tot = smemF32[0] + smemF32[1];
    if (tot > 0.0) {
      atomic_add_f32(g0 * 4u + 1u, tot);
    }
  }
  if (!inG0 && g != 0xffffffffu && sq > 0.0) {
    atomic_add_f32(g * 4u + 1u, sq);
  }
}

@compute @workgroup_size(64)
fn nn_reduce_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.numGroups) { return; }

  let pk = bitcast<f32>(atomicLoad(&groupStats[g * 4u]));
  let sumSq = bitcast<f32>(atomicLoad(&groupStats[g * 4u + 1u]));
  let freeCount = atomicLoad(&groupStats[g * 4u + 2u]);
  let count = max(f32(freeCount * 3u), 1.0);
  let meanSq = max(sumSq / count, F32_TINY);
  let rms = max(pk * sqrt(meanSq), F32_TINY);

  let prev = groupState[g];
  groupState[g] = vec4<f32>(prev.xyz, rms);
}

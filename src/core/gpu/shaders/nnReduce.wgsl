// Stage 1 of NeDO GNN: Pin masking + overflow-safe per-group free-vertex RMS reduction.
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

@compute @workgroup_size(64)
fn nn_reduce_peak(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let flags = bitcast<u32>(candPin[i].w);
  let isPinned = (flags & 1u) != 0u;
  let g = (flags >> 1u) & 0x3fffffffu;

  atomicAdd(&groupStats[g * 4u + 3u], 1u);

  if (isPinned) {
    rawGrad[i] = vec4<f32>(0.0);
    return;
  }

  let gr = gradBuf[i].xyz;
  rawGrad[i] = vec4<f32>(gr, 0.0);
  atomicAdd(&groupStats[g * 4u + 2u], 1u);

  let pk = max(abs(gr.x), max(abs(gr.y), abs(gr.z)));
  if (pk > 0.0) {
    atomicMax(&groupStats[g * 4u], bitcast<u32>(pk));
  }
}

var<workgroup> smemSq: array<f32, 64>;
var<workgroup> smemGrp: array<u32, 64>;

@compute @workgroup_size(64)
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
  smemSq[lane] = sq;
  smemGrp[lane] = g;
  workgroupBarrier();

  // Fast path: check if all active lanes belong to the same group
  let g0 = smemGrp[0];
  var sameGroup = (g0 != 0xffffffffu);
  if (sameGroup) {
    for (var k = 1u; k < 64u; k = k + 1u) {
      let gk = smemGrp[k];
      if (gk != 0xffffffffu && gk != g0) {
        sameGroup = false;
        break;
      }
    }
  }

  if (sameGroup) {
    if (lane < 32u) { smemSq[lane] = smemSq[lane] + smemSq[lane + 32u]; }
    workgroupBarrier();
    if (lane < 16u) { smemSq[lane] = smemSq[lane] + smemSq[lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smemSq[lane] = smemSq[lane] + smemSq[lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smemSq[lane] = smemSq[lane] + smemSq[lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smemSq[lane] = smemSq[lane] + smemSq[lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u) {
      atomic_add_f32(g0 * 4u + 1u, smemSq[0] + smemSq[1]);
    }
  } else if (g != 0xffffffffu && sq > 0.0) {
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

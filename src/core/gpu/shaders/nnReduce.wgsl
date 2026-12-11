// Stage 1 of NeDO GNN: Pin masking + overflow-safe per-group free-vertex RMS reduction.
// Workgroup-reduced @workgroup_size(128) for BOTH peak/counts and sumSq (128x fewer global atomics!).
// Storage buffers: 6 (<= 8 WebGPU baseline limit).
//
// groupStats layout (4 u32s per solver group g):
//   [g*4 + 0] = bitcast<u32>(peak)   (atomicMax on non-negative f32)
//   [g*4 + 1] = bitcast<u32>(sumSq)  (CAS atomicAddF32)
//   [g*4 + 2] = freeCount            (atomicAdd)
//   [g*4 + 3] = vertCount            (atomicAdd)
//
// groupRanges layout (1 vec4<u32> per solver group g):
//   .x = startVert (64-vert aligned)
//   .y = spanVerts (64-vert aligned)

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
@group(0) @binding(6) var<storage, read> groupRanges: array<vec4<u32>>;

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
    let flags = bitcast<u32>(candPin[i].w);
    if ((flags & 0x8000u) == 0u) {
      isValid = 1u;
      let isPinned = (flags & 1u) != 0u;
      g = (flags >> 1u) & 0x3fffu;
      if (isPinned) {
        rawGrad[i] = vec4<f32>(0.0);
      } else {
        let gr = gradBuf[i].xyz;
        let grFinite = (gr.x == gr.x) && (gr.y == gr.y) && (gr.z == gr.z)
                    && (abs(gr.x) < 1e30) && (abs(gr.y) < 1e30) && (abs(gr.z) < 1e30);
        if (grFinite) {
          rawGrad[i] = vec4<f32>(gr, 0.0);
          isFree = 1u;
          pk = max(abs(gr.x), max(abs(gr.y), abs(gr.z)));
        } else {
          rawGrad[i] = vec4<f32>(0.0);
        }
      }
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
    if ((flags & 0x8000u) == 0u) {
      let isPinned = (flags & 1u) != 0u;
      g = (flags >> 1u) & 0x3fffu;
      if (!isPinned) {
        let pk = bitcast<f32>(atomicLoad(&groupStats[g * 4u]));
        let denom = select(1.0, pk, pk > 0.0);
        let s = rawGrad[i].xyz / denom;
        sq = dot(s, s);
      }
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

  let vertCount = atomicLoad(&groupStats[g * 4u + 3u]);
  if (vertCount == 0u) { return; }

  let pk = bitcast<f32>(atomicLoad(&groupStats[g * 4u]));
  let sumSq = bitcast<f32>(atomicLoad(&groupStats[g * 4u + 1u]));
  let freeCount = atomicLoad(&groupStats[g * 4u + 2u]);
  let count = max(f32(freeCount * 3u), 1.0);
  let meanSq = max(sumSq / count, F32_TINY);
  let rms = max(pk * sqrt(meanSq), F32_TINY);

  let prev = groupState[g];
  groupState[g] = vec4<f32>(prev.xyz, rms);
}

// Generalized per-group fused reduction (1 workgroup per solver group, arbitrary numGroups):
// replaces nn_reduce_peak + nn_reduce_sq + nn_reduce_finalize (3 dispatches -> 1 dispatch)
// with deterministic 256-lane tree reductions and zero atomics.
var<workgroup> smPerGrpF32: array<f32, 256>;
var<workgroup> smPerGrpFree: array<u32, 256>;
var<workgroup> smPerGrpVert: array<u32, 256>;
var<workgroup> smRngStart: u32;
var<workgroup> smRngSpan: u32;
var<workgroup> smPerGrpPeak: f32;
var<workgroup> smPerGrpTotFree: u32;
var<workgroup> smPerGrpTotVert: u32;

@compute @workgroup_size(256)
fn nn_reduce_per_group(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let g = wgId.x;
  if (g >= params.numGroups) { return; }
  let lane = lid.x;

  if (lane == 0u) {
    let rng = groupRanges[g];
    smRngStart = rng.x;
    smRngSpan = rng.y;
  }
  let startVert = workgroupUniformLoad(&smRngStart);
  let spanVerts = workgroupUniformLoad(&smRngSpan);

  // Pass 1: copy/mask rawGrad and accumulate per-lane peak, freeCount, vertCount
  var myPk = 0.0;
  var myFree = 0u;
  var myVert = 0u;
  for (var k = lane; k < spanVerts; k = k + 256u) {
    let i = startVert + k;
    let flags = bitcast<u32>(candPin[i].w);
    if ((flags & 0x8000u) != 0u) { continue; }
    myVert = myVert + 1u;
    if ((flags & 1u) != 0u) {
      rawGrad[i] = vec4<f32>(0.0);
    } else {
      let gr = gradBuf[i].xyz;
      let grFinite = (gr.x == gr.x) && (gr.y == gr.y) && (gr.z == gr.z)
                  && (abs(gr.x) < 1e30) && (abs(gr.y) < 1e30) && (abs(gr.z) < 1e30);
      if (grFinite) {
        rawGrad[i] = vec4<f32>(gr, 0.0);
        myFree = myFree + 1u;
        myPk = max(myPk, max(abs(gr.x), max(abs(gr.y), abs(gr.z))));
      } else {
        rawGrad[i] = vec4<f32>(0.0);
      }
    }
  }

  smPerGrpF32[lane] = myPk;
  smPerGrpFree[lane] = myFree;
  smPerGrpVert[lane] = myVert;
  workgroupBarrier();

  if (lane < 128u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 128u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 128u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 128u];
  }
  workgroupBarrier();
  if (lane < 64u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 64u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 64u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 64u];
  }
  workgroupBarrier();
  if (lane < 32u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 32u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 32u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 32u];
  }
  workgroupBarrier();
  if (lane < 16u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 16u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 16u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 16u];
  }
  workgroupBarrier();
  if (lane < 8u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 8u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 8u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 8u];
  }
  workgroupBarrier();
  if (lane < 4u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 4u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 4u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 4u];
  }
  workgroupBarrier();
  if (lane < 2u) {
    smPerGrpF32[lane] = max(smPerGrpF32[lane], smPerGrpF32[lane + 2u]);
    smPerGrpFree[lane] = smPerGrpFree[lane] + smPerGrpFree[lane + 2u];
    smPerGrpVert[lane] = smPerGrpVert[lane] + smPerGrpVert[lane + 2u];
  }
  workgroupBarrier();

  if (lane == 0u) {
    let totVert = smPerGrpVert[0] + smPerGrpVert[1];
    smPerGrpPeak = max(smPerGrpF32[0], smPerGrpF32[1]);
    smPerGrpTotFree = smPerGrpFree[0] + smPerGrpFree[1];
    smPerGrpTotVert = totVert;
    atomicStore(&groupStats[g * 4u + 3u], totVert);
  }
  let totVertU = workgroupUniformLoad(&smPerGrpTotVert);
  if (totVertU == 0u) { return; }

  // Pass 2: overflow-safe peak-scaled sum of squares
  let pk = smPerGrpPeak;
  let denom = select(1.0, pk, pk > 0.0);
  var mySq = 0.0;
  for (var k = lane; k < spanVerts; k = k + 256u) {
    let i = startVert + k;
    let flags = bitcast<u32>(candPin[i].w);
    if ((flags & 0x8001u) != 0u) { continue; }
    let s = rawGrad[i].xyz / denom;
    mySq = mySq + dot(s, s);
  }

  smPerGrpF32[lane] = mySq;
  workgroupBarrier();
  if (lane < 128u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 128u]; }
  workgroupBarrier();
  if (lane < 64u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 64u]; }
  workgroupBarrier();
  if (lane < 32u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 32u]; }
  workgroupBarrier();
  if (lane < 16u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smPerGrpF32[lane] = smPerGrpF32[lane] + smPerGrpF32[lane + 2u]; }
  workgroupBarrier();

  if (lane == 0u) {
    let sumSq = smPerGrpF32[0] + smPerGrpF32[1];
    let count = max(f32(smPerGrpTotFree * 3u), 1.0);
    let meanSq = max(sumSq / count, F32_TINY);
    let rms = max(pk * sqrt(meanSq), F32_TINY);
    let prev = groupState[g];
    groupState[g] = vec4<f32>(prev.xyz, rms);
  }
}

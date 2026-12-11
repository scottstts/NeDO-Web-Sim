// Adaptive 2-Tier AABB-rasterized multi-cell spatial hash builder:
//   - Small tier (HASH_CELLS = 2,048):  Fine 16x16x6 (0..1,535) + Coarse 8x8x4 (1,536..1,791) + ovBucket (2,047)
//   - Large tier (HASH_CELLS = 32,768): Fine 32x32x29 (0..29,695) + Coarse 16x16x8 (29,696..31,743) + ovBucket (32,767)
// Uses a 64-bin half-octave IEEE-754 exponent histogram (scale-invariant from 15 um to 24 km) to select:
//   - fineCell (~65th percentile extent) for dense/fine regions
//   - coarseCell (~99th percentile extent, enabled when coarseCell > 1.35 * fineCell) for larger primitives
//   - ovBucket (mathematically bounded <= 32) for extreme mega-outliers (e.g., 4 m floor triangles).
// Every regular primitive in either tier spans at most 2x2x2 = 8 cells, eliminating both +/- 0.5*maxExt bloat
// and mixed-scale bucket poisoning on non-uniform meshes.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct HashBuildParams {
  numPrims: u32,
  primKind: u32,    // 0 = triangles (vec4<u32> faces), 1 = edges (vec2<u32> edges)
  queryRadius: f32,
  hashCells: u32,   // 2048 or 32768
  maskXY: u32,      // 15 or 31
  shiftY: u32,      // 4 or 5
  shiftZ: u32,      // 8 or 10
  modZ: i32,        // 6 or 29
}

const META_HIST_OFFSET: u32 = 4u;
const HIST_BINS: u32 = 64u;
const HIST_BIAS: i32 = 220;

@group(0) @binding(0) var<uniform> params: HashBuildParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsU32: array<u32>; // 4 u32/face OR 2 u32/edge
@group(0) @binding(3) var<storage, read_write> centers: array<vec4<f32>>; // [2*p]=vec4(lo, ext), [2*p+1]=vec4(hi, bitcast(bFilter))
@group(0) @binding(4) var<storage, read_write> countsOrCursors: array<atomic<u32>>; // length 2 * hashCells
@group(0) @binding(5) var<storage, read_write> metaU32: array<atomic<u32>>;         // [0]=active, [1]=fineCell, [2]=maxExt, [3]=coarseCell, [4..67]=hist
@group(0) @binding(6) var<storage, read_write> orderOut: array<vec4<f32>>;          // [2*s]=vec4(lo, bitcast(p)), [2*s+1]=vec4(hi, bitcast(bFilter))
@group(0) @binding(7) var<storage, read_write> offsetsOut: array<u32>;              // length 2 * (hashCells + 3) + 2 * numBodies

var<workgroup> smHist: array<atomic<u32>, 64>;
var<workgroup> smActive: atomic<u32>;
var<workgroup> smMaxExt: atomic<u32>;
var<workgroup> smFineCell: f32;
var<workgroup> smCoarseCell: f32;

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
  return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn mod_pos(v: i32, m: i32) -> u32 {
  let r = v % m;
  return u32(select(r, r + m, r < 0));
}

fn is_2x2x2(cLo: vec3<i32>, cHi: vec3<i32>) -> bool {
  let d = cHi - cLo;
  return d.x >= 0 && d.y >= 0 && d.z >= 0 && d.x <= 1 && d.y <= 1 && d.z <= 1;
}

@compute @workgroup_size(64)
fn hash_centers_extent(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let p = gid.x;
  let lane = lid.x;

  atomicStore(&smHist[lane], 0u);
  if (lane == 0u) {
    atomicStore(&smActive, 0u);
    atomicStore(&smMaxExt, 0u);
  }
  workgroupBarrier();

  if (p < params.numPrims) {
    let bodyMetaBase = (params.hashCells + 3u) * 2u;
    var lo = vec3<f32>(0.0);
    var hi = vec3<f32>(0.0);
    var skip = false;
    var bFilter = 0xffffffffu;
    if (params.primKind == 0u) {
      let va = candPin[primsU32[p * 4u]];
      let flags = bitcast<u32>(va.w);
      let bIdx = (flags >> 16u) & 0x0fffu;
      let needsHash = offsetsOut[bodyMetaBase + bIdx * 2u + 1u];
      skip = ((flags & 0x20000000u) != 0u) || (needsHash == 0u);
      if (!skip) {
        bFilter = offsetsOut[bodyMetaBase + bIdx * 2u + 0u];
        let a = va.xyz;
        let b = candPin[primsU32[p * 4u + 1u]].xyz;
        let c = candPin[primsU32[p * 4u + 2u]].xyz;
        if (!is_finite_vec3(a) || !is_finite_vec3(b) || !is_finite_vec3(c)) {
          skip = true;
        } else {
          lo = min(a, min(b, c));
          hi = max(a, max(b, c));
        }
      }
    } else {
      let va = candPin[primsU32[p * 2u]];
      let flags = bitcast<u32>(va.w);
      let bIdx = (flags >> 16u) & 0x0fffu;
      let needsHash = offsetsOut[bodyMetaBase + bIdx * 2u + 1u];
      skip = ((flags & 0x20000000u) != 0u) || (needsHash == 0u);
      if (!skip) {
        bFilter = offsetsOut[bodyMetaBase + bIdx * 2u + 0u];
        let a = va.xyz;
        let b = candPin[primsU32[p * 2u + 1u]].xyz;
        if (!is_finite_vec3(a) || !is_finite_vec3(b)) {
          skip = true;
        } else {
          lo = min(a, b);
          hi = max(a, b);
        }
      }
    }

    if (skip) {
      centers[p * 2u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
      centers[p * 2u + 1u] = vec4<f32>(0.0);
    } else {
      let ext = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z));
      centers[p * 2u] = vec4<f32>(lo, ext);
      centers[p * 2u + 1u] = vec4<f32>(hi, bitcast<f32>(bFilter));
      let rawBin = i32(bitcast<u32>(max(ext, 1e-6)) >> 22u) - HIST_BIAS;
      let bin = u32(clamp(rawBin, 0, i32(HIST_BINS - 1u)));
      atomicAdd(&smHist[bin], 1u);
      atomicAdd(&smActive, 1u);
      if (ext > 0.0) {
        atomicMax(&smMaxExt, bitcast<u32>(ext));
      }
    }
  }

  workgroupBarrier();
  let h = atomicLoad(&smHist[lane]);
  if (h > 0u) {
    atomicAdd(&metaU32[META_HIST_OFFSET + lane], h);
  }
  if (lane == 0u) {
    let act = atomicLoad(&smActive);
    if (act > 0u) {
      atomicAdd(&metaU32[0u], act);
    }
    let mExt = atomicLoad(&smMaxExt);
    if (mExt > 0u) {
      atomicMax(&metaU32[2u], mExt);
    }
  }
}

@compute @workgroup_size(64)
fn hash_keys_histogram(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let p = gid.x;
  let lane = lid.x;

  // Cooperatively load the 64-bin histogram into shared memory in 1 coalesced transaction
  atomicStore(&smHist[lane], atomicLoad(&metaU32[META_HIST_OFFSET + lane]));
  workgroupBarrier();
  if (lane == 0u) {
    let total = atomicLoad(&metaU32[0u]);
    let maxExt = bitcast<f32>(atomicLoad(&metaU32[2u]));
    let maxOv = min(32u, max(4u, total >> 6u));
    // Target ~60% of primitives in Tier 0 (Fine) and ~40% in Tier 1 (Coarse) when mixed-scale
    let fineTail = max(maxOv, (total * 40u) / 100u);
    var above = 0u;
    var coarseBin = 0u;
    var fineBin = 0u;
    var foundCoarse = false;
    for (var b = i32(HIST_BINS) - 1; b >= 0; b = b - 1) {
      above = above + atomicLoad(&smHist[u32(b)]);
      if (!foundCoarse && above > maxOv) {
        coarseBin = u32(b);
        foundCoarse = true;
      }
      if (above > fineTail) {
        fineBin = u32(b);
        break;
      }
    }
    let minCell = params.queryRadius * 2.0;
    let coarseUpper = bitcast<f32>((coarseBin + u32(HIST_BIAS) + 1u) << 22u);
    let fineUpper = bitcast<f32>((fineBin + u32(HIST_BIAS) + 1u) << 22u);
    let pCoarse = select(0.0, min(coarseUpper, maxExt), total > 0u && maxExt > 0.0);
    let pFine = select(0.0, min(fineUpper, maxExt), total > 0u && maxExt > 0.0);
    let coarseCand = max(pCoarse, minCell) * 1.001 + 1e-6;
    let fineCand = max(pFine, minCell) * 1.001 + 1e-6;

    // Activate 2-tier mode only when mesh has meaningful scale spread (> 1.35x);
    // uniform meshes stay single-tier (coarseCell = 0.0) with zero Tier-1 query cost.
    var fineVal = coarseCand;
    var coarseVal = 0.0;
    if (coarseCand > fineCand * 1.35) {
      fineVal = fineCand;
      coarseVal = coarseCand;
    }
    smFineCell = fineVal;
    smCoarseCell = coarseVal;
    if (p == 0u) {
      let fineBits = bitcast<u32>(fineVal);
      let coarseBits = bitcast<u32>(coarseVal);
      let offsetsBase = params.primKind * (params.hashCells + 3u);
      atomicStore(&metaU32[1u], fineBits);
      atomicStore(&metaU32[3u], coarseBits);
      offsetsOut[offsetsBase + params.hashCells + 1u] = fineBits;
      offsetsOut[offsetsBase + params.hashCells + 2u] = coarseBits;
    }
  }
  let fineCell = workgroupUniformLoad(&smFineCell);
  let coarseCell = workgroupUniformLoad(&smCoarseCell);
  if (p >= params.numPrims) { return; }

  let loExt = centers[p * 2u];
  if (!(loExt.w >= 0.0) || !is_finite_f32(loExt.w)) { return; }
  let hi = centers[p * 2u + 1u].xyz;
  let invFine = 1.0 / fineCell;
  let cLoF = vec3<i32>(floor(loExt.xyz * invFine));
  let cHiF = vec3<i32>(floor(hi * invFine));
  let countsBase = params.primKind * params.hashCells;

  if (is_2x2x2(cLoF, cHiF)) {
    let modZu = u32(params.modZ);
    var kz = mod_pos(cLoF.z, params.modZ);
    let nZ = u32(cHiF.z - cLoF.z + 1);
    for (var dz = 0u; dz < nZ; dz = dz + 1u) {
      let kzOff = kz << params.shiftZ;
      for (var gy = cLoF.y; gy <= cHiF.y; gy = gy + 1) {
        let rowBase = kzOff | ((u32(gy) & params.maskXY) << params.shiftY);
        for (var gx = cLoF.x; gx <= cHiF.x; gx = gx + 1) {
          let key = rowBase | (u32(gx) & params.maskXY);
          atomicAdd(&countsOrCursors[countsBase + key], 1u);
        }
      }
      kz = select(kz + 1u, 0u, kz + 1u == modZu);
    }
  } else if (coarseCell > 0.0) {
    let invCoarse = 1.0 / coarseCell;
    let cLoC = vec3<i32>(floor(loExt.xyz * invCoarse));
    let cHiC = vec3<i32>(floor(hi * invCoarse));
    if (is_2x2x2(cLoC, cHiC)) {
      let isLarge = params.hashCells > 4096u;
      let coarseBase = select(1536u, 29696u, isLarge);
      let cMaskXY = select(7u, 15u, isLarge);
      let cShiftY = select(3u, 4u, isLarge);
      let cShiftZ = select(6u, 8u, isLarge);
      let cMaskZ = select(3u, 7u, isLarge);
      for (var gz = cLoC.z; gz <= cHiC.z; gz = gz + 1) {
        let kzOff = (u32(gz) & cMaskZ) << cShiftZ;
        for (var gy = cLoC.y; gy <= cHiC.y; gy = gy + 1) {
          let rowBase = coarseBase + (kzOff | ((u32(gy) & cMaskXY) << cShiftY));
          for (var gx = cLoC.x; gx <= cHiC.x; gx = gx + 1) {
            let key = rowBase + (u32(gx) & cMaskXY);
            atomicAdd(&countsOrCursors[countsBase + key], 1u);
          }
        }
      }
    } else {
      atomicAdd(&countsOrCursors[countsBase + params.hashCells - 1u], 1u);
    }
  } else {
    atomicAdd(&countsOrCursors[countsBase + params.hashCells - 1u], 1u);
  }
}

@compute @workgroup_size(64)
fn hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.numPrims) { return; }

  let loExt = centers[p * 2u];
  if (!(loExt.w >= 0.0) || !is_finite_f32(loExt.w)) { return; }
  let fineCell = bitcast<f32>(atomicLoad(&metaU32[1u]));
  if (!(fineCell > 0.0)) { return; }
  let coarseCell = bitcast<f32>(atomicLoad(&metaU32[3u]));
  let invFine = 1.0 / fineCell;
  let lo = loExt.xyz;
  let hiAndFilter = centers[p * 2u + 1u];
  let hi = hiAndFilter.xyz;
  let cLoF = vec3<i32>(floor(lo * invFine));
  let cHiF = vec3<i32>(floor(hi * invFine));
  let countsBase = params.primKind * params.hashCells;
  let entry0 = vec4<f32>(lo, bitcast<f32>(p));

  if (is_2x2x2(cLoF, cHiF)) {
    let modZu = u32(params.modZ);
    var kz = mod_pos(cLoF.z, params.modZ);
    let nZ = u32(cHiF.z - cLoF.z + 1);
    for (var dz = 0u; dz < nZ; dz = dz + 1u) {
      let kzOff = kz << params.shiftZ;
      for (var gy = cLoF.y; gy <= cHiF.y; gy = gy + 1) {
        let rowBase = kzOff | ((u32(gy) & params.maskXY) << params.shiftY);
        for (var gx = cLoF.x; gx <= cHiF.x; gx = gx + 1) {
          let key = rowBase | (u32(gx) & params.maskXY);
          let slot = atomicAdd(&countsOrCursors[countsBase + key], 1u);
          orderOut[slot * 2u] = entry0;
          orderOut[slot * 2u + 1u] = hiAndFilter;
        }
      }
      kz = select(kz + 1u, 0u, kz + 1u == modZu);
    }
  } else if (coarseCell > 0.0) {
    let invCoarse = 1.0 / coarseCell;
    let cLoC = vec3<i32>(floor(lo * invCoarse));
    let cHiC = vec3<i32>(floor(hi * invCoarse));
    if (is_2x2x2(cLoC, cHiC)) {
      let isLarge = params.hashCells > 4096u;
      let coarseBase = select(1536u, 29696u, isLarge);
      let cMaskXY = select(7u, 15u, isLarge);
      let cShiftY = select(3u, 4u, isLarge);
      let cShiftZ = select(6u, 8u, isLarge);
      let cMaskZ = select(3u, 7u, isLarge);
      for (var gz = cLoC.z; gz <= cHiC.z; gz = gz + 1) {
        let kzOff = (u32(gz) & cMaskZ) << cShiftZ;
        for (var gy = cLoC.y; gy <= cHiC.y; gy = gy + 1) {
          let rowBase = coarseBase + (kzOff | ((u32(gy) & cMaskXY) << cShiftY));
          for (var gx = cLoC.x; gx <= cHiC.x; gx = gx + 1) {
            let key = rowBase + (u32(gx) & cMaskXY);
            let slot = atomicAdd(&countsOrCursors[countsBase + key], 1u);
            orderOut[slot * 2u] = entry0;
            orderOut[slot * 2u + 1u] = hiAndFilter;
          }
        }
      }
    } else {
      let slot = atomicAdd(&countsOrCursors[countsBase + params.hashCells - 1u], 1u);
      orderOut[slot * 2u] = entry0;
      orderOut[slot * 2u + 1u] = hiAndFilter;
    }
  } else {
    let slot = atomicAdd(&countsOrCursors[countsBase + params.hashCells - 1u], 1u);
    orderOut[slot * 2u] = entry0;
    orderOut[slot * 2u + 1u] = hiAndFilter;
  }
}

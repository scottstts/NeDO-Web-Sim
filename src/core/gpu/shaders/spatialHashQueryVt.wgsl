// Adaptive 2-Tier AABB-rasterized multi-cell + oversized-bucket Vertex-Triangle (VT) broadphase & narrowphase query.
// Supports per-body `selfContact` opt-out (bit 30 of candPin.w) while keeping inter-body contact active.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct QueryVtParams {
  numVerts: u32,
  numFaces: u32,
  queryRadius: f32,
  vtCap: u32,
  hashCells: u32,
  maskXY: u32,
  shiftY: u32,
  shiftZ: u32,
  modZ: i32,
  offsetsBase: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: QueryVtParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfFaces: array<vec4<u32>>; // w = bodyIdx
@group(0) @binding(3) var<storage, read> hashOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> hashOrder: array<vec4<f32>>; // [2*s]=vec4(lo, bitcast(f)), [2*s+1]=vec4(hi, bitcast(bFilter))
@group(0) @binding(5) var<storage, read> filterRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> filterColIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> vtPairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>; // [0]=vtCount, [2]=vtOverflow

fn is_finite_vec3(v: vec3<f32>) -> bool {
  return (v.x == v.x) && (v.y == v.y) && (v.z == v.z) &&
         (abs(v.x) < 1e30) && (abs(v.y) < 1e30) && (abs(v.z) < 1e30);
}

fn mod_pos(v: i32, m: i32) -> u32 {
  let r = v % m;
  return u32(select(r, r + m, r < 0));
}

fn point_segment_sq(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
  let d = b - a;
  let denom = dot(d, d);
  var t = 0.0;
  if (denom > 0.0) {
    t = clamp(dot(p - a, d) / denom, 0.0, 1.0);
  }
  let diff = p - (a + t * d);
  return dot(diff, diff);
}

fn point_triangle_dist_sq(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, rSq: f32) -> f32 {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  if (areaSq > 0.0) {
    let pa = p - a;
    let pn = dot(pa, n);
    // 6-FLOP infinite-plane slab early-out: if perpendicular plane distance >= r, triangle distance >= r
    let planeDistSqScaled = pn * pn;
    if (planeDistSqScaled >= rSq * areaSq * 1.0001) {
      return rSq;
    }
    let v = dot(cross(pa, ac), n) / areaSq;
    let w = dot(cross(ab, pa), n) / areaSq;
    if (v >= 0.0 && w >= 0.0 && (1.0 - v - w) >= 0.0) {
      return planeDistSqScaled / areaSq;
    }
  }
  let d0 = point_segment_sq(p, a, b);
  let d1 = point_segment_sq(p, b, c);
  let d2 = point_segment_sq(p, c, a);
  return min(d0, min(d1, d2));
}

fn is_filtered_range(loIn: u32, hiIn: u32, f: u32) -> bool {
  var lo = loIn;
  var hi = hiIn;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    let val = filterColIdx[mid];
    if (val == f) { return true; }
    if (val < f) { lo = mid + 1u; } else { hi = mid; }
  }
  return false;
}

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

fn test_vt_face(
  v: u32,
  p: vec3<f32>,
  f: u32,
  rSq: f32,
  allowSelf: bool,
  vBody: u32,
  vInactive: bool,
  vFilter: u32,
  fFilter: u32,
  filtLo: u32,
  filtHi: u32,
) {
  // Early filter rejection skips random surfFaces + candPin loads for excluded cloth neighbors
  if (filtLo < filtHi && is_filtered_range(filtLo, filtHi, f)) { return; }
  let tri = surfFaces[f];
  if (tri.w == vBody) {
    if (!allowSelf) { return; }
  } else {
    if (!filters_match(vFilter, fFilter)) { return; }
  }
  if (v == tri.x || v == tri.y || v == tri.z) { return; }

  let va = candPin[tri.x];
  let fFlags = bitcast<u32>(va.w);
  if ((fFlags & 0x20000000u) != 0u) { return; }
  if (vInactive && (fFlags & 0x8000u) != 0u) { return; }
  let a = va.xyz;
  let b = candPin[tri.y].xyz;
  let c = candPin[tri.z].xyz;
  if (!(point_triangle_dist_sq(p, a, b, c, rSq) < rSq)) { return; }

  let slot = atomicAdd(&counters[0], 1u);
  if (slot < params.vtCap) {
    vtPairs[slot] = vec2<u32>(v, f);
  } else {
    atomicAdd(&counters[2], 1u);
  }
}

@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= params.numVerts || params.numFaces == 0u) { return; }

  let flags = bitcast<u32>(candPin[v].w);
  // Bit 31 marks surface vertices; bit 29 marks disabled/padding vertices
  if ((flags & 0x80000000u) == 0u || (flags & 0x20000000u) != 0u) { return; }
  let allowSelf = (flags & 0x40000000u) != 0u;
  let vInactive = (flags & 0x8000u) != 0u;
  let vBody = (flags >> 16u) & 0x0fffu;

  let bodyMetaBase = (params.hashCells + 3u) * 2u;
  if (hashOffsets[bodyMetaBase + vBody * 2u + 1u] == 0u) { return; }
  let vFilter = hashOffsets[bodyMetaBase + vBody * 2u + 0u];

  let p = candPin[v].xyz;
  if (!is_finite_vec3(p)) { return; }
  let oBase = params.offsetsBase;
  let fineCell = bitcast<f32>(hashOffsets[oBase + params.hashCells + 1u]);
  if (!(fineCell > 0.0)) { return; }
  let coarseCell = bitcast<f32>(hashOffsets[oBase + params.hashCells + 2u]);

  let filtLo = filterRowPtr[v];
  let filtHi = filterRowPtr[v + 1u];

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabb = r + 1e-6;
  let lo0Exp = p - vec3<f32>(rAabb);
  let hi0Exp = p + vec3<f32>(rAabb);

  // Tier 0 (Fine Grid): fineCell >= 2*r guarantees <= 2x2x2 = 8 cells.
  let invFine = 1.0 / fineCell;
  let qLo = vec3<i32>(floor(lo0Exp * invFine));
  let qHi = vec3<i32>(floor(hi0Exp * invFine));
  let modZu = u32(params.modZ);
  var kz = mod_pos(qLo.z, params.modZ);
  let nZ = u32(max(0, qHi.z - qLo.z + 1));
  for (var dz = 0u; dz < nZ; dz = dz + 1u) {
    let gz = qLo.z + i32(dz);
    let kzOff = kz << params.shiftZ;
    for (var gy = qLo.y; gy <= qHi.y; gy = gy + 1) {
      let rowBase = kzOff | ((u32(gy) & params.maskXY) << params.shiftY);
      for (var gx = qLo.x; gx <= qHi.x; gx = gx + 1) {
        let key = rowBase | (u32(gx) & params.maskXY);
        let start = hashOffsets[oBase + key];
        let end = hashOffsets[oBase + key + 1u];
        for (var row = start; row < end; row = row + 1u) {
          let w0 = hashOrder[row * 2u];
          if (w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
          let w1 = hashOrder[row * 2u + 1u];
          if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
          let fLo = vec3<i32>(floor(w0.xyz * invFine));
          if (gx != max(qLo.x, fLo.x) || gy != max(qLo.y, fLo.y) || gz != max(qLo.z, fLo.z)) { continue; }
          test_vt_face(v, p, bitcast<u32>(w0.w), rSq, allowSelf, vBody, vInactive, vFilter, bitcast<u32>(w1.w), filtLo, filtHi);
        }
      }
    }
    kz = select(kz + 1u, 0u, kz + 1u == modZu);
  }

  // Tier 1 (Coarse Grid, enabled only on mixed-scale scenes): typically 1-2 coarse cells per vertex.
  if (coarseCell > 0.0) {
    let invCoarse = 1.0 / coarseCell;
    let qLoC = vec3<i32>(floor(lo0Exp * invCoarse));
    let qHiC = vec3<i32>(floor(hi0Exp * invCoarse));
    let isLarge = params.hashCells > 4096u;
    let coarseBase = select(1536u, 29696u, isLarge);
    let cMaskXY = select(7u, 15u, isLarge);
    let cShiftY = select(3u, 4u, isLarge);
    let cShiftZ = select(6u, 8u, isLarge);
    let cMaskZ = select(3u, 7u, isLarge);
    for (var gz = qLoC.z; gz <= qHiC.z; gz = gz + 1) {
      let kzOff = (u32(gz) & cMaskZ) << cShiftZ;
      for (var gy = qLoC.y; gy <= qHiC.y; gy = gy + 1) {
        let rowBase = coarseBase + (kzOff | ((u32(gy) & cMaskXY) << cShiftY));
        for (var gx = qLoC.x; gx <= qHiC.x; gx = gx + 1) {
          let key = rowBase + (u32(gx) & cMaskXY);
          let start = hashOffsets[oBase + key];
          let end = hashOffsets[oBase + key + 1u];
          for (var row = start; row < end; row = row + 1u) {
            let w0 = hashOrder[row * 2u];
            if (w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
            let w1 = hashOrder[row * 2u + 1u];
            if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
            let fLo = vec3<i32>(floor(w0.xyz * invCoarse));
            if (gx != max(qLoC.x, fLo.x) || gy != max(qLoC.y, fLo.y) || gz != max(qLoC.z, fLo.z)) { continue; }
            test_vt_face(v, p, bitcast<u32>(w0.w), rSq, allowSelf, vBody, vInactive, vFilter, bitcast<u32>(w1.w), filtLo, filtHi);
          }
        }
      }
    }
  }

  // Tier 2 (Oversized bucket, mathematically bounded <= 32 entries)
  let ovBucket = params.hashCells - 1u;
  let ovStart = hashOffsets[oBase + ovBucket];
  let ovEnd = hashOffsets[oBase + ovBucket + 1u];
  for (var row = ovStart; row < ovEnd; row = row + 1u) {
    let w0 = hashOrder[row * 2u];
    if (w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
    let w1 = hashOrder[row * 2u + 1u];
    if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
    test_vt_face(v, p, bitcast<u32>(w0.w), rSq, allowSelf, vBody, vInactive, vFilter, bitcast<u32>(w1.w), filtLo, filtHi);
  }
}

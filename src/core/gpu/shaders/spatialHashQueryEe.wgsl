// Adaptive 2-Tier AABB-rasterized multi-cell + oversized-bucket Edge-Edge (EE) broadphase & narrowphase query.
// Supports per-body `selfContact` opt-out (bit 30 of candPin.w) while keeping inter-body contact active.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

fn is_2x2x2(cLo: vec3<i32>, cHi: vec3<i32>) -> bool {
  let d = cHi - cLo;
  return d.x >= 0 && d.y >= 0 && d.z >= 0 && d.x <= 1 && d.y <= 1 && d.z <= 1;
}

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

struct QueryEeParams {
  numEdges: u32,
  queryRadius: f32,
  edgeEps: f32,
  eeCap: u32,
  hashCells: u32,
  maskXY: u32,
  shiftY: u32,
  shiftZ: u32,
  modZ: i32,
  offsetsBase: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: QueryEeParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfEdges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> hashOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> hashOrder: array<vec4<f32>>; // [2*s]=vec4(lo, bitcast(e)), [2*s+1]=vec4(hi, bitcast(bFilter))
@group(0) @binding(5) var<storage, read> filterRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> filterColIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> eePairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>; // [1]=eeCount, [3]=eeOverflow

fn is_finite_vec3(v: vec3<f32>) -> bool {
  return (v.x == v.x) && (v.y == v.y) && (v.z == v.z) &&
         (abs(v.x) < 1e30) && (abs(v.y) < 1e30) && (abs(v.z) < 1e30);
}

fn mod_pos(v: i32, m: i32) -> u32 {
  let r = v % m;
  return u32(select(r, r + m, r < 0));
}

fn diff_prod(a: f32, b: f32, c: f32, d: f32) -> f32 {
  let cd = c * d;
  return fma(a, b, -cd) + fma(-c, d, cd);
}

fn segment_dist_sq(p: vec3<f32>, q: vec3<f32>, c: vec3<f32>, d: vec3<f32>, eps: f32, rSq: f32) -> f32 {
  let u = q - p;
  let v = d - c;
  let r = p - c;
  let a = dot(u, u);
  let e = dot(v, v);
  // Skew infinite-line separation early-out: skips diff_prod & branch cascade for separated crossing edges
  let cr = cross(u, v);
  let cr2 = dot(cr, cr);
  if (cr2 > 1e-8 * a * e && cr2 > 1e-12) {
    let rn = dot(r, cr);
    if (rn * rn >= rSq * cr2 * 1.0001) {
      return rSq;
    }
  }
  let f = dot(v, r);
  let cDot = dot(u, r);
  let b = dot(u, v);

  var s = 0.0;
  var t = 0.0;
  if (a <= eps && e <= eps) {
    return dot(r, r);
  } else if (a <= eps) {
    t = clamp(f / e, 0.0, 1.0);
  } else if (e <= eps) {
    s = clamp(-cDot / a, 0.0, 1.0);
  } else {
    let denom = diff_prod(a, e, b, b);
    if (denom > 0.0) {
      s = clamp(diff_prod(b, f, cDot, e) / denom, 0.0, 1.0);
    }
    t = (b * s + f) / e;
    if (t < 0.0) {
      t = 0.0;
      s = clamp(-cDot / a, 0.0, 1.0);
    } else if (t > 1.0) {
      t = 1.0;
      s = clamp((b - cDot) / a, 0.0, 1.0);
    }
  }
  let sep = t * v - s * u - r;
  return dot(sep, sep);
}

fn is_filtered_range(loIn: u32, hiIn: u32, e1: u32) -> bool {
  var lo = loIn;
  var hi = hiIn;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    let val = filterColIdx[mid];
    if (val == e1) { return true; }
    if (val < e1) { lo = mid + 1u; } else { hi = mid; }
  }
  return false;
}

fn test_ee_pair(
  e0: u32,
  ea: vec2<u32>,
  p: vec3<f32>,
  q: vec3<f32>,
  e1: u32,
  rSq: f32,
  allowSelf: bool,
  e0Body: u32,
  e0Inactive: bool,
  e0Filter: u32,
  e1Filter: u32,
  filtLo: u32,
  filtHi: u32,
) {
  // Early filter rejection skips random surfEdges + candPin loads for excluded cloth neighbors
  if (filtLo < filtHi && is_filtered_range(filtLo, filtHi, e1)) { return; }
  let eb = surfEdges[e1];
  if (ea.x == eb.x || ea.x == eb.y || ea.y == eb.x || ea.y == eb.y) { return; }
  let vu = candPin[eb.x];
  let flags1 = bitcast<u32>(vu.w);
  if ((flags1 & 0x20000000u) != 0u) { return; }
  if (e0Inactive && (flags1 & 0x8000u) != 0u) { return; }
  let e1Body = (flags1 >> 16u) & 0x0fffu;
  if (e1Body == e0Body) {
    if (!allowSelf) { return; }
  } else {
    if (!filters_match(e0Filter, e1Filter)) { return; }
  }

  let u = vu.xyz;
  let v = candPin[eb.y].xyz;
  if (!(segment_dist_sq(p, q, u, v, params.edgeEps, rSq) < rSq)) { return; }

  let slot = atomicAdd(&counters[1], 1u);
  if (slot < params.eeCap) {
    eePairs[slot] = vec2<u32>(min(e0, e1), max(e0, e1));
  } else {
    atomicAdd(&counters[3], 1u);
  }
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e0 = gid.x;
  if (e0 >= params.numEdges) { return; }

  let oBase = params.offsetsBase;
  let fineCell = bitcast<f32>(hashOffsets[oBase + params.hashCells + 1u]);
  if (!(fineCell > 0.0)) { return; }
  let coarseCell = bitcast<f32>(hashOffsets[oBase + params.hashCells + 2u]);

  let ea = surfEdges[e0];
  let pVec = candPin[ea.x];
  let flags0 = bitcast<u32>(pVec.w);
  if ((flags0 & 0x20000000u) != 0u) { return; }
  let e0Body = (flags0 >> 16u) & 0x0fffu;
  let bodyMetaBase = (params.hashCells + 3u) * 2u;
  if (hashOffsets[bodyMetaBase + e0Body * 2u + 1u] == 0u) { return; }
  let e0Filter = hashOffsets[bodyMetaBase + e0Body * 2u + 0u];

  let p = pVec.xyz;
  let q = candPin[ea.y].xyz;
  if (!is_finite_vec3(p) || !is_finite_vec3(q)) { return; }
  let allowSelf = (flags0 & 0x40000000u) != 0u;
  let e0Inactive = (flags0 & 0x8000u) != 0u;

  let lo0 = min(p, q);
  let hi0 = max(p, q);
  let filtLo = filterRowPtr[e0];
  let filtHi = filterRowPtr[e0 + 1u];

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabb = r + 1e-6;
  let lo0Exp = lo0 - vec3<f32>(rAabb);
  let hi0Exp = hi0 + vec3<f32>(rAabb);

  let invFine = 1.0 / fineCell;
  let cLoF = vec3<i32>(floor(lo0 * invFine));
  let cHiF = vec3<i32>(floor(hi0 * invFine));

  // Classify e0 identically to spatialHashBuild: 0 = Fine, 1 = Coarse, 2 = Oversized
  var tier = 2u;
  if (is_2x2x2(cLoF, cHiF)) {
    tier = 0u;
  } else if (coarseCell > 0.0) {
    let invCoarse = 1.0 / coarseCell;
    let cLoC = vec3<i32>(floor(lo0 * invCoarse));
    let cHiC = vec3<i32>(floor(hi0 * invCoarse));
    if (is_2x2x2(cLoC, cHiC)) {
      tier = 1u;
    }
  }

  let ovBucket = params.hashCells - 1u;
  let ovStart = hashOffsets[oBase + ovBucket];
  let ovEnd = hashOffsets[oBase + ovBucket + 1u];

  // Tier 0 queries Tier 0 (e1 > e0)
  if (tier == 0u) {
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
            let e1 = bitcast<u32>(w0.w);
            if (e1 <= e0 || w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
            let w1 = hashOrder[row * 2u + 1u];
            if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
            let fLo = vec3<i32>(floor(w0.xyz * invFine));
            if (gx != max(qLo.x, fLo.x) || gy != max(qLo.y, fLo.y) || gz != max(qLo.z, fLo.z)) { continue; }
            test_ee_pair(e0, ea, p, q, e1, rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
          }
        }
      }
      kz = select(kz + 1u, 0u, kz + 1u == modZu);
    }
  }

  // Tier 0 queries ALL Tier 1 edges (asymmetric cross-tier); Tier 1 queries Tier 1 (e1 > e0)
  if (tier <= 1u && coarseCell > 0.0) {
    let invCoarse = 1.0 / coarseCell;
    let qLoC = vec3<i32>(floor(lo0Exp * invCoarse));
    let qHiC = vec3<i32>(floor(hi0Exp * invCoarse));
    let isLarge = params.hashCells > 4096u;
    let coarseBase = select(1536u, 29696u, isLarge);
    let cMaskXY = select(7u, 15u, isLarge);
    let cShiftY = select(3u, 4u, isLarge);
    let cShiftZ = select(6u, 8u, isLarge);
    let cMaskZ = select(3u, 7u, isLarge);
    let sameTier = (tier == 1u);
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
            let e1 = bitcast<u32>(w0.w);
            if ((sameTier && e1 <= e0) || w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
            let w1 = hashOrder[row * 2u + 1u];
            if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
            let fLo = vec3<i32>(floor(w0.xyz * invCoarse));
            if (gx != max(qLoC.x, fLo.x) || gy != max(qLoC.y, fLo.y) || gz != max(qLoC.z, fLo.z)) { continue; }
            test_ee_pair(e0, ea, p, q, e1, rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
          }
        }
      }
    }
  }

  // Tier 0 & Tier 1 query ALL Tier 2 (ovBucket); Tier 2 queries Tier 2 (e1 > e0)
  let sameOv = (tier == 2u);
  for (var row = ovStart; row < ovEnd; row = row + 1u) {
    let w0 = hashOrder[row * 2u];
    let e1 = bitcast<u32>(w0.w);
    if ((sameOv && e1 <= e0) || w0.x > hi0Exp.x || w0.y > hi0Exp.y || w0.z > hi0Exp.z) { continue; }
    let w1 = hashOrder[row * 2u + 1u];
    if (w1.x < lo0Exp.x || w1.y < lo0Exp.y || w1.z < lo0Exp.z) { continue; }
    test_ee_pair(e0, ea, p, q, e1, rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
  }
}

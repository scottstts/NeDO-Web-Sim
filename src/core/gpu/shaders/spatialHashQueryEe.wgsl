// 27-cell adaptive spatial hash + oversized-bucket Edge-Edge (EE) broadphase & narrowphase query.
// Supports per-body `selfContact` opt-out (bit 30 of candPin.w) while keeping inter-body contact active.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

fn scale_safe_ext_cap(queryRadius: f32) -> f32 {
  return max(queryRadius * 8.0, 0.12);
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
@group(0) @binding(4) var<storage, read> hashOrder: array<vec4<f32>>; // [2*s]=vec4(lo, bitcast(e)), [2*s+1]=vec4(hi, 0)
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

fn segment_dist_sq(p: vec3<f32>, q: vec3<f32>, c: vec3<f32>, d: vec3<f32>, eps: f32) -> f32 {
  let u = q - p;
  let v = d - c;
  let r = p - c;
  let a = dot(u, u);
  let e = dot(v, v);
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
  let eb = surfEdges[e1];
  if (ea.x == eb.x || ea.x == eb.y || ea.y == eb.x || ea.y == eb.y) { return; }
  // Early filter rejection skips random candPin loads + segment_dist_sq for excluded cloth neighbors
  if (filtLo < filtHi && is_filtered_range(filtLo, filtHi, e1)) { return; }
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
  if (!(segment_dist_sq(p, q, u, v, params.edgeEps) < rSq)) { return; }

  let slot = atomicAdd(&counters[1], 1u);
  if (slot < params.eeCap) {
    eePairs[slot] = vec2<u32>(min(e0, e1), max(e0, e1));
  } else {
    atomicAdd(&counters[3], 1u);
  }
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tid = gid.x;
  let oBase = params.offsetsBase;
  let activeEdges = hashOffsets[oBase + params.hashCells];
  if (tid >= activeEdges) { return; }

  let cell = bitcast<f32>(hashOffsets[oBase + params.hashCells + 1u]);
  if (!(cell > 0.0)) { return; }

  let self0 = hashOrder[tid * 2u];
  let self1 = hashOrder[tid * 2u + 1u];
  let e0 = bitcast<u32>(self0.w);
  let e0Filter = bitcast<u32>(self1.w);
  let lo0 = self0.xyz;
  let hi0 = self1.xyz;
  let ea = surfEdges[e0];
  let pVec = candPin[ea.x];
  let p = pVec.xyz;
  let q = candPin[ea.y].xyz;
  if (!is_finite_vec3(p) || !is_finite_vec3(q)) { return; }
  let flags0 = bitcast<u32>(pVec.w);
  if ((flags0 & 0x20000000u) != 0u) { return; }
  let allowSelf = (flags0 & 0x40000000u) != 0u;
  let e0Inactive = (flags0 & 0x8000u) != 0u;
  let e0Body = (flags0 >> 16u) & 0x0fffu;
  let ext0 = max(hi0.x - lo0.x, max(hi0.y - lo0.y, hi0.z - lo0.z));

  let filtLo = filterRowPtr[e0];
  let filtHi = filterRowPtr[e0 + 1u];

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabb = r + 1e-6;
  let lo0Exp = lo0 - vec3<f32>(rAabb);
  let hi0Exp = hi0 + vec3<f32>(rAabb);

  let ovBucket = params.hashCells - 1u;
  let ovStart = hashOffsets[oBase + ovBucket];
  let ovEnd = hashOffsets[oBase + ovBucket + 1u];

  let extCap = scale_safe_ext_cap(r);
  if (ext0 <= extCap) {
    let mid = 0.5 * (lo0 + hi0);
    let invCell = 1.0 / cell;
    let cx = i32(floor(mid.x * invCell));
    let cy = i32(floor(mid.y * invCell));
    let cz = i32(floor(mid.z * invCell));

    // Exact tight cell bounds for regular-grid neighbor centers:
    // Any regular edge e1 has half-extent <= 0.5 * maxExt <= 0.5 * (cell - r), so its hashed center
    // must lie within [lo0Exp - halfMaxExt, hi0Exp + halfMaxExt]. For short edges inside mixed-scale
    // meshes, this typically visits 8..12 cells instead of all 27 with zero false negatives.
    let halfMaxExt = max(0.0, 0.5 * (cell - r)) + 1e-6;
    let minCx = max(cx - 1, i32(floor((lo0Exp.x - halfMaxExt) * invCell)));
    let maxCx = min(cx + 1, i32(floor((hi0Exp.x + halfMaxExt) * invCell)));
    let minCy = max(cy - 1, i32(floor((lo0Exp.y - halfMaxExt) * invCell)));
    let maxCy = min(cy + 1, i32(floor((hi0Exp.y + halfMaxExt) * invCell)));
    let minCz = max(cz - 1, i32(floor((lo0Exp.z - halfMaxExt) * invCell)));
    let maxCz = min(cz + 1, i32(floor((hi0Exp.z + halfMaxExt) * invCell)));

    let modZu = u32(params.modZ);
    var kz = mod_pos(minCz, params.modZ);
    let nZ = u32(max(0, maxCz - minCz + 1));
    for (var dz = 0u; dz < nZ; dz = dz + 1u) {
      let kzOff = kz << params.shiftZ;
      for (var gy = minCy; gy <= maxCy; gy = gy + 1) {
        let rowBase = kzOff | ((u32(gy) & params.maskXY) << params.shiftY);
        for (var gx = minCx; gx <= maxCx; gx = gx + 1) {
          let key = rowBase | (u32(gx) & params.maskXY);
          let end = hashOffsets[oBase + key + 1u];
          if (end <= tid + 1u) { continue; }
          let start = max(hashOffsets[oBase + key], tid + 1u);
          for (var row = start; row < end; row = row + 1u) {
            let w0 = hashOrder[row * 2u];
            let w1 = hashOrder[row * 2u + 1u];
            if (!(w1.x >= lo0Exp.x && w0.x <= hi0Exp.x &&
                  w1.y >= lo0Exp.y && w0.y <= hi0Exp.y &&
                  w1.z >= lo0Exp.z && w0.z <= hi0Exp.z)) { continue; }
            test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
          }
        }
      }
      kz = select(kz + 1u, 0u, kz + 1u == modZu);
    }

    for (var row = ovStart; row < ovEnd; row = row + 1u) {
      let w0 = hashOrder[row * 2u];
      let w1 = hashOrder[row * 2u + 1u];
      if (!(w1.x >= lo0Exp.x && w0.x <= hi0Exp.x &&
            w1.y >= lo0Exp.y && w0.y <= hi0Exp.y &&
            w1.z >= lo0Exp.z && w0.z <= hi0Exp.z)) { continue; }
      test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
    }
  } else {
    let start = max(ovStart, tid + 1u);
    for (var row = start; row < ovEnd; row = row + 1u) {
      let w0 = hashOrder[row * 2u];
      let w1 = hashOrder[row * 2u + 1u];
      if (!(w1.x >= lo0Exp.x && w0.x <= hi0Exp.x &&
            w1.y >= lo0Exp.y && w0.y <= hi0Exp.y &&
            w1.z >= lo0Exp.z && w0.z <= hi0Exp.z)) { continue; }
      test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq, allowSelf, e0Body, e0Inactive, e0Filter, bitcast<u32>(w1.w), filtLo, filtHi);
    }
  }
}

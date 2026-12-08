// 27-cell spatial hash + oversized-bucket Edge-Edge (EE) broadphase & narrowphase candidate query.
// Undirected deduplication (e1 > e0 for same-tier, normal->oversized for cross-tier),
// exact segment distance, binary-search k-ring filter, and explicit overflow counting.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

const OVERSIZED_EXTENT_CAP: f32 = 1.0;
const OVERSIZED_BUCKET: u32 = 32767u;

struct QueryEeParams {
  numEdges: u32,
  queryRadius: f32,
  edgeEps: f32,
  eeCap: u32,
}

@group(0) @binding(0) var<uniform> params: QueryEeParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfEdges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> hashOffsets: array<u32>; // [32769] = bitcast<u32>(cellSize)
@group(0) @binding(4) var<storage, read> hashOrder: array<vec4<f32>>; // [2*s]=vec4(lo, bitcast(e)), [2*s+1]=vec4(hi, 0)
@group(0) @binding(5) var<storage, read> filterRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> filterColIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> eePairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>; // [1]=eeCount, [3]=eeOverflow

fn mod31(v: i32) -> u32 {
  let r = v % 31;
  return u32(select(r, r + 31, r < 0));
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

fn is_filtered(e0: u32, e1: u32) -> bool {
  var lo = filterRowPtr[e0];
  var hi = filterRowPtr[e0 + 1u];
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
) {
  let eb = surfEdges[e1];
  if (ea.x == eb.x || ea.x == eb.y || ea.y == eb.x || ea.y == eb.y) { return; }

  let u = candPin[eb.x].xyz;
  let v = candPin[eb.y].xyz;
  if (segment_dist_sq(p, q, u, v, params.edgeEps) >= rSq) { return; }
  if (is_filtered(e0, e1)) { return; }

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
  if (tid >= params.numEdges) { return; }

  let cell = bitcast<f32>(hashOffsets[32769u]);
  if (cell <= 0.0) { return; }

  // Traverse edges in spatially sorted hash order with packed AABBs:
  // - All threads in a SIMDgroup share the same bucket -> uniform loop bounds & L1 broadcast.
  // - Sequential packed AABB reject eliminates random surfEdges/candPin loads for ~99% of candidates.
  // - Undirected deduplication via `row > tid` skips ~13 of 27 neighbor buckets (`end <= tid + 1`).
  let self0 = hashOrder[tid * 2u];
  let self1 = hashOrder[tid * 2u + 1u];
  let e0 = bitcast<u32>(self0.w);
  let lo0 = self0.xyz;
  let hi0 = self1.xyz;
  let ea = surfEdges[e0];
  let p = candPin[ea.x].xyz;
  let q = candPin[ea.y].xyz;
  let ext0 = max(hi0.x - lo0.x, max(hi0.y - lo0.y, hi0.z - lo0.z));

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabb = r + 1e-6;
  let lo0Exp = lo0 - vec3<f32>(rAabb);
  let hi0Exp = hi0 + vec3<f32>(rAabb);

  let ovStart = hashOffsets[OVERSIZED_BUCKET];
  let ovEnd = hashOffsets[OVERSIZED_BUCKET + 1u];

  if (ext0 <= OVERSIZED_EXTENT_CAP) {
    let mid = 0.5 * (lo0 + hi0);
    let cx = i32(floor(mid.x / cell));
    let cy = i32(floor(mid.y / cell));
    let cz = i32(floor(mid.z / cell));

    // Normal vs normal (emit once via `row > tid`; 27-neighborhood is symmetric even under hash wrap)
    var kz = mod31(cz - 1);
    for (var dz = 0u; dz < 3u; dz = dz + 1u) {
      let kzOff = kz * 1024u;
      for (var dy = -1; dy <= 1; dy = dy + 1) {
        let rowBase = kzOff + u32((cy + dy) & 31) * 32u;
        for (var dx = -1; dx <= 1; dx = dx + 1) {
          let key = rowBase + u32((cx + dx) & 31);
          let end = hashOffsets[key + 1u];
          if (end <= tid + 1u) { continue; }
          let start = max(hashOffsets[key], tid + 1u);
          for (var row = start; row < end; row = row + 1u) {
            let w0 = hashOrder[row * 2u];
            let w1 = hashOrder[row * 2u + 1u];
            if (w1.x < lo0Exp.x || w0.x > hi0Exp.x ||
                w1.y < lo0Exp.y || w0.y > hi0Exp.y ||
                w1.z < lo0Exp.z || w0.z > hi0Exp.z) { continue; }
            test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq);
          }
        }
      }
      kz = select(kz + 1u, 0u, kz == 30u);
    }

    // Normal vs oversized (emitted once from the normal edge's thread)
    for (var row = ovStart; row < ovEnd; row = row + 1u) {
      let w0 = hashOrder[row * 2u];
      let w1 = hashOrder[row * 2u + 1u];
      if (w1.x < lo0Exp.x || w0.x > hi0Exp.x ||
          w1.y < lo0Exp.y || w0.y > hi0Exp.y ||
          w1.z < lo0Exp.z || w0.z > hi0Exp.z) { continue; }
      test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq);
    }
  } else {
    // Oversized vs oversized (emit once via `row > tid`)
    let start = max(ovStart, tid + 1u);
    for (var row = start; row < ovEnd; row = row + 1u) {
      let w0 = hashOrder[row * 2u];
      let w1 = hashOrder[row * 2u + 1u];
      if (w1.x < lo0Exp.x || w0.x > hi0Exp.x ||
          w1.y < lo0Exp.y || w0.y > hi0Exp.y ||
          w1.z < lo0Exp.z || w0.z > hi0Exp.z) { continue; }
      test_ee_pair(e0, ea, p, q, bitcast<u32>(w0.w), rSq);
    }
  }
}

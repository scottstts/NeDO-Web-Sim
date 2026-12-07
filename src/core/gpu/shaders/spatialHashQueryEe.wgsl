// 27-cell spatial hash Edge-Edge (EE) broadphase + narrowphase candidate query.
// Undirected deduplication (e1 > e0), exact segment distance, binary-search k-ring filter,
// and explicit overflow counting.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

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
@group(0) @binding(4) var<storage, read> hashOrder: array<u32>;
@group(0) @binding(5) var<storage, read> filterRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> filterColIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> eePairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>; // [1]=eeCount, [3]=eeOverflow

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

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e0 = gid.x;
  if (e0 >= params.numEdges) { return; }

  let cell = bitcast<f32>(hashOffsets[32769u]);
  if (cell <= 0.0) { return; }

  let ea = surfEdges[e0];
  let p = candPin[ea.x].xyz;
  let q = candPin[ea.y].xyz;
  let mid = 0.5 * (p + q);
  let lo0 = min(p, q);
  let hi0 = max(p, q);

  let cx = i32(floor(mid.x / cell));
  let cy = i32(floor(mid.y / cell));
  let cz = i32(floor(mid.z / cell));

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabbSq = (r + 1e-6) * (r + 1e-6);

  for (var dz = -1; dz <= 1; dz = dz + 1) {
    let kz = u32((cz + dz) & 31) * 1024u;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      let ky = u32((cy + dy) & 31) * 32u;
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        let key = kz + ky + u32((cx + dx) & 31);
        let start = hashOffsets[key];
        let end = hashOffsets[key + 1u];
        for (var row = start; row < end; row = row + 1u) {
          let e1 = hashOrder[row];
          if (e1 <= e0) { continue; }

          let eb = surfEdges[e1];
          if (ea.x == eb.x || ea.x == eb.y || ea.y == eb.x || ea.y == eb.y) { continue; }

          let u = candPin[eb.x].xyz;
          let v = candPin[eb.y].xyz;
          let lo1 = min(u, v);
          let hi1 = max(u, v);
          let gapV = max(max(lo0 - hi1, lo1 - hi0), vec3<f32>(0.0));
          if (dot(gapV, gapV) >= rAabbSq) { continue; }

          if (segment_dist_sq(p, q, u, v, params.edgeEps) >= rSq) { continue; }
          if (is_filtered(e0, e1)) { continue; }

          let slot = atomicAdd(&counters[1], 1u);
          if (slot < params.eeCap) {
            eePairs[slot] = vec2<u32>(e0, e1);
          } else {
            atomicAdd(&counters[3], 1u);
          }
        }
      }
    }
  }
}

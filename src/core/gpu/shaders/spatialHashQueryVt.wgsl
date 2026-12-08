// 27-cell spatial hash + oversized-bucket Vertex-Triangle (VT) broadphase & narrowphase candidate query.
// Emits active VT pairs directly with explicit overflow counting (never silently drops contacts!).
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

const OVERSIZED_BUCKET: u32 = 32767u;

struct QueryVtParams {
  numVerts: u32,
  numFaces: u32,
  queryRadius: f32,
  vtCap: u32,
}

@group(0) @binding(0) var<uniform> params: QueryVtParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfFaces: array<vec4<u32>>;
// offsets[0..32768] + offsets[32769] = bitcast<u32>(cellSize)
@group(0) @binding(3) var<storage, read> hashOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> hashOrder: array<vec4<f32>>; // [2*s]=vec4(lo, bitcast(f)), [2*s+1]=vec4(hi, 0)
@group(0) @binding(5) var<storage, read> filterRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> filterColIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> vtPairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>; // [0]=vtCount, [2]=vtOverflow

fn mod31(v: i32) -> u32 {
  let r = v % 31;
  return u32(select(r, r + 31, r < 0));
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

fn point_triangle_dist_sq(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  if (areaSq > 0.0) {
    let pa = p - a;
    let v = dot(cross(pa, ac), n) / areaSq;
    let w = dot(cross(ab, pa), n) / areaSq;
    if (v >= 0.0 && w >= 0.0 && (1.0 - v - w) >= 0.0) {
      let diff = p - (a + v * ab + w * ac);
      return dot(diff, diff);
    }
  }
  let d0 = point_segment_sq(p, a, b);
  let d1 = point_segment_sq(p, b, c);
  let d2 = point_segment_sq(p, c, a);
  return min(d0, min(d1, d2));
}

fn is_filtered(v: u32, f: u32) -> bool {
  var lo = filterRowPtr[v];
  var hi = filterRowPtr[v + 1u];
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    let val = filterColIdx[mid];
    if (val == f) { return true; }
    if (val < f) { lo = mid + 1u; } else { hi = mid; }
  }
  return false;
}

fn test_vt_face(v: u32, p: vec3<f32>, f: u32, rSq: f32) {
  let tri = surfFaces[f];
  if (v == tri.x || v == tri.y || v == tri.z) { return; }

  let a = candPin[tri.x].xyz;
  let b = candPin[tri.y].xyz;
  let c = candPin[tri.z].xyz;
  if (point_triangle_dist_sq(p, a, b, c) >= rSq) { return; }
  if (is_filtered(v, f)) { return; }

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
  // Bit 31 marks surface vertices (all cloth verts + tet boundary verts)
  if ((flags & 0x80000000u) == 0u) { return; }

  let p = candPin[v].xyz;
  let cell = bitcast<f32>(hashOffsets[32769u]);
  if (cell <= 0.0) { return; }

  let cx = i32(floor(p.x / cell));
  let cy = i32(floor(p.y / cell));
  let cz = i32(floor(p.z / cell));

  let r = params.queryRadius;
  let rSq = r * r;
  let rAabb = r + 1e-6;
  let lo0Exp = p - vec3<f32>(rAabb);
  let hi0Exp = p + vec3<f32>(rAabb);

  var kz = mod31(cz - 1);
  for (var dz = 0u; dz < 3u; dz = dz + 1u) {
    let kzOff = kz * 1024u;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      let rowBase = kzOff + u32((cy + dy) & 31) * 32u;
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        let key = rowBase + u32((cx + dx) & 31);
        let start = hashOffsets[key];
        let end = hashOffsets[key + 1u];
        for (var row = start; row < end; row = row + 1u) {
          let w0 = hashOrder[row * 2u];
          let w1 = hashOrder[row * 2u + 1u];
          if (w1.x < lo0Exp.x || w0.x > hi0Exp.x ||
              w1.y < lo0Exp.y || w0.y > hi0Exp.y ||
              w1.z < lo0Exp.z || w0.z > hi0Exp.z) { continue; }
          test_vt_face(v, p, bitcast<u32>(w0.w), rSq);
        }
      }
    }
    kz = select(kz + 1u, 0u, kz == 30u);
  }

  // Always check the oversized-triangle bucket (empty in typical fine meshes -> 0 extra iterations)
  let ovStart = hashOffsets[OVERSIZED_BUCKET];
  let ovEnd = hashOffsets[OVERSIZED_BUCKET + 1u];
  for (var row = ovStart; row < ovEnd; row = row + 1u) {
    let w0 = hashOrder[row * 2u];
    let w1 = hashOrder[row * 2u + 1u];
    if (w1.x < lo0Exp.x || w0.x > hi0Exp.x ||
        w1.y < lo0Exp.y || w0.y > hi0Exp.y ||
        w1.z < lo0Exp.z || w0.z > hi0Exp.z) { continue; }
    test_vt_face(v, p, bitcast<u32>(w0.w), rSq);
  }
}

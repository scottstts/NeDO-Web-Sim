// Spatial hash counting-sort builder for 32^3 = 32,768 cells (triangles OR edges).
// Supports GPU-resident conditional execution via dispatchWorkgroupsIndirect.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct HashBuildParams {
  numPrims: u32,
  primKind: u32,    // 0 = triangles (vec4<u32> faces), 1 = edges (vec2<u32> edges)
  queryRadius: f32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: HashBuildParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsU32: array<u32>; // 4 u32/face OR 2 u32/edge
@group(0) @binding(3) var<storage, read_write> centers: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> countsOrCursors: array<atomic<u32>>; // length 32768
@group(0) @binding(6) var<storage, read_write> metaU32: array<atomic<u32>>;         // [0]=maxExtentU32, [1]=cellSizeU32
@group(0) @binding(7) var<storage, read_write> orderOut: array<u32>;

@compute @workgroup_size(64)
fn hash_centers_extent(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.numPrims) { return; }

  var lo = vec3<f32>(0.0);
  var hi = vec3<f32>(0.0);
  if (params.primKind == 0u) {
    let a = candPin[primsU32[p * 4u]].xyz;
    let b = candPin[primsU32[p * 4u + 1u]].xyz;
    let c = candPin[primsU32[p * 4u + 2u]].xyz;
    lo = min(a, min(b, c));
    hi = max(a, max(b, c));
  } else {
    let a = candPin[primsU32[p * 2u]].xyz;
    let b = candPin[primsU32[p * 2u + 1u]].xyz;
    lo = min(a, b);
    hi = max(a, b);
  }

  centers[p] = vec4<f32>(0.5 * (lo + hi), 0.0);
  let ext = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z));
  // Clamp pathological outlier extent to prevent cell collapse while preserving valid primitives
  let clampedExt = min(ext, 1.0);
  if (clampedExt > 0.0) {
    atomicMax(&metaU32[0], bitcast<u32>(clampedExt));
  }
}

@compute @workgroup_size(64)
fn hash_keys_histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  let maxExt = bitcast<f32>(atomicLoad(&metaU32[0]));
  let bound = select(maxExt * 0.5, maxExt, params.primKind != 0u);
  let cell = (params.queryRadius + bound) * 1.001 + 1e-6;
  if (p == 0u) {
    atomicStore(&metaU32[1], bitcast<u32>(cell));
  }
  if (p >= params.numPrims) { return; }

  let c = centers[p].xyz;
  let kx = u32(i32(floor(c.x / cell)) & 31);
  let ky = u32(i32(floor(c.y / cell)) & 31);
  let kz = u32(i32(floor(c.z / cell)) & 31);
  let key = kx + 32u * ky + 1024u * kz;
  keys[p] = key;
  atomicAdd(&countsOrCursors[key], 1u);
}

@compute @workgroup_size(64)
fn hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.numPrims) { return; }

  let key = keys[p];
  let slot = atomicAdd(&countsOrCursors[key], 1u);
  orderOut[slot] = p;
}

// GPU area-weighted smooth vertex normal recomputation for deformed barycentric-skinned visual meshes.
// Supports both indexed and non-indexed Three.js BufferGeometries.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

struct SkinNormParams {
  numVerts: u32,
  numTris: u32,
  isIndexed: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: SkinNormParams;
@group(0) @binding(1) var<storage, read> visPos: array<f32>;                // 3 * numVerts
@group(0) @binding(2) var<storage, read> visIndices: array<u32>;            // 3 * numTris (when isIndexed != 0)
@group(0) @binding(3) var<storage, read_write> outNormU32: array<atomic<u32>>; // 3 * numVerts

fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&outNormU32[slot]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&outNormU32[slot], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(64)
fn skin_norm_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }
  let base = i * 3u;
  atomicStore(&outNormU32[base], 0u);
  atomicStore(&outNormU32[base + 1u], 0u);
  atomicStore(&outNormU32[base + 2u], 0u);
}

@compute @workgroup_size(64)
fn skin_norm_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params.numTris) { return; }
  let base = f * 3u;
  var i0 = base;
  var i1 = base + 1u;
  var i2 = base + 2u;
  if (params.isIndexed != 0u) {
    i0 = visIndices[base];
    i1 = visIndices[base + 1u];
    i2 = visIndices[base + 2u];
  }
  let a = vec3<f32>(visPos[i0 * 3u], visPos[i0 * 3u + 1u], visPos[i0 * 3u + 2u]);
  let b = vec3<f32>(visPos[i1 * 3u], visPos[i1 * 3u + 1u], visPos[i1 * 3u + 2u]);
  let c = vec3<f32>(visPos[i2 * 3u], visPos[i2 * 3u + 1u], visPos[i2 * 3u + 2u]);
  let fnArea = cross(b - a, c - a);

  atomic_add_f32(i0 * 3u, fnArea.x);
  atomic_add_f32(i0 * 3u + 1u, fnArea.y);
  atomic_add_f32(i0 * 3u + 2u, fnArea.z);
  atomic_add_f32(i1 * 3u, fnArea.x);
  atomic_add_f32(i1 * 3u + 1u, fnArea.y);
  atomic_add_f32(i1 * 3u + 2u, fnArea.z);
  atomic_add_f32(i2 * 3u, fnArea.x);
  atomic_add_f32(i2 * 3u + 1u, fnArea.y);
  atomic_add_f32(i2 * 3u + 2u, fnArea.z);
}

@compute @workgroup_size(64)
fn skin_norm_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }
  let base = i * 3u;
  let n = vec3<f32>(
    bitcast<f32>(atomicLoad(&outNormU32[base])),
    bitcast<f32>(atomicLoad(&outNormU32[base + 1u])),
    bitcast<f32>(atomicLoad(&outNormU32[base + 2u])),
  );
  let lenN = length(n);
  let unit = select(vec3<f32>(0.0, 1.0, 0.0), n / lenN, lenN > 1e-12);
  atomicStore(&outNormU32[base], bitcast<u32>(unit.x));
  atomicStore(&outNormU32[base + 1u], bitcast<u32>(unit.y));
  atomicStore(&outNormU32[base + 2u], bitcast<u32>(unit.z));
}

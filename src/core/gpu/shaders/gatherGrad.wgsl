// Generic deterministic static CSR corner-gradient gather pass.
// Reusable for cloth stretching, cloth bending, and tetrahedral elasticity.
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct GatherParams {
  numVerts: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: GatherParams;
@group(0) @binding(1) var<storage, read> rowPtr: array<u32>;
@group(0) @binding(2) var<storage, read> colIdx: array<u32>;
@group(0) @binding(3) var<storage, read> cornerGrad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outGrad: array<vec4<f32>>;

@compute @workgroup_size(64)
fn gather_corner_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= params.numVerts) { return; }

  let start = rowPtr[v];
  let end = rowPtr[v + 1u];
  if (start == end) { return; }

  var sum = vec3<f32>(0.0);
  for (var k = start; k < end; k = k + 1u) {
    sum = sum + cornerGrad[colIdx[k]].xyz;
  }
  outGrad[v] = vec4<f32>(outGrad[v].xyz + sum, 0.0);
}

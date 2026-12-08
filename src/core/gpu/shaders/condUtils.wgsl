// Conditional GPU buffer utilities (fused dual-histogram clear, copy candPin->refPos)
// all driven by dispatchWorkgroupsIndirect so they become 0-cost no-ops when refreshFlag == 0!
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct UtilParams {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: UtilParams;
@group(0) @binding(1) var<storage, read_write> dstU32A: array<u32>;
@group(0) @binding(2) var<storage, read_write> dstU32B: array<u32>;
@group(0) @binding(3) var<storage, read> srcVec4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dstVec4: array<vec4<f32>>;

@compute @workgroup_size(128)
fn cond_zero_two_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.count) {
    dstU32A[i] = 0u;
    dstU32B[i] = 0u;
  }
}

@compute @workgroup_size(64)
fn cond_copy_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.count) {
    dstVec4[i] = srcVec4[i];
  }
}

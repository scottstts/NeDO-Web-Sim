// Conditional GPU buffer utilities (clear 32768 histogram cells, copy offsets->cursors, copy candPin->refPos)
// all driven by dispatchWorkgroupsIndirect so they become 0-cost no-ops when refreshFlag == 0!
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct UtilParams {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: UtilParams;
@group(0) @binding(1) var<storage, read> srcU32: array<u32>;
@group(0) @binding(2) var<storage, read_write> dstU32: array<u32>;
@group(0) @binding(3) var<storage, read> srcVec4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dstVec4: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cond_zero_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.count) {
    dstU32[i] = 0u;
  }
}

@compute @workgroup_size(64)
fn cond_copy_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.count) {
    dstU32[i] = srcU32[i];
  }
}

@compute @workgroup_size(64)
fn cond_copy_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.count) {
    dstVec4[i] = srcVec4[i];
  }
}

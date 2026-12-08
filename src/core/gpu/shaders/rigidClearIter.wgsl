// In-pass zeroing of per-iteration rigid atomic accumulators (objStats & poolAtomic)
// so coupled rigid+deformable frames stay inside ONE single GPUComputePassEncoder.
// Storage buffers: 2 (<= 8 WebGPU baseline limit).

struct RigidClearParams {
  objStatsLen: u32,  // numObjects * 4
  poolLen: u32,      // numGroups * 192
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidClearParams;
@group(0) @binding(1) var<storage, read_write> rigidObjStats: array<u32>;
@group(0) @binding(2) var<storage, read_write> rigidPool: array<u32>;

@compute @workgroup_size(64)
fn rigid_clear_iter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.objStatsLen) {
    rigidObjStats[i] = 0u;
  }
  if (i < params.poolLen) {
    rigidPool[i] = 0u;
  }
}

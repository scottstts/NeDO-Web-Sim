// Step-start history option & scale carry clamping for NeDORigid.
// Storage buffers: 2 (<= 8 WebGPU baseline limit).

struct RigidStepStartParams {
  numBodies: u32,
  numGroups: u32,
  clearVectors: u32, // 1 for 'clear' | 'keep_scale'
  resetScale: u32,   // 1 for 'clear' | 'reset_scale'
  carryRadius: f32,  // log(scaleCarryRatio)
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: RigidStepStartParams;
@group(0) @binding(1) var<storage, read_write> rigidHistData: array<f32>;     // B * 36
@group(0) @binding(2) var<storage, read_write> rigidGroupState: array<vec4<f32>>; // G * 2

@compute @workgroup_size(64)
fn rigid_step_start_history(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (params.clearVectors != 0u && idx < params.numBodies) {
    let base = idx * 36u;
    for (var c = 0u; c < 36u; c = c + 1u) {
      rigidHistData[base + c] = 0.0;
    }
  }
  if (idx < params.numGroups) {
    var gs = rigidGroupState[idx * 2u]; // x=logLin, y=logAng, z=initLin, w=initAng
    if (params.resetScale != 0u) {
      gs.x = gs.z;
      gs.y = gs.w;
    }
    if (params.carryRadius > 0.0) {
      gs.x = clamp(gs.x, gs.z - params.carryRadius, gs.z + params.carryRadius);
      gs.y = clamp(gs.y, gs.w - params.carryRadius, gs.w + params.carryRadius);
    }
    rigidGroupState[idx * 2u] = gs;
  }
}

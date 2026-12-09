// NeDORigid Stage 4b: shift 3-step history window, commit log scales (resetting any flagged group),
// and zero per-object RMS stats in-place for the next iteration.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct RigidCommitParams {
  numBodies: u32,
  numGroups: u32,
  numObjects: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidCommitParams;
@group(0) @binding(1) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rigidGradBody: array<f32>;
@group(0) @binding(3) var<storage, read> rigidDirProp: array<f32>;
@group(0) @binding(4) var<storage, read_write> rigidGroupState: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rigidHistData: array<f32>; // B * 36
@group(0) @binding(6) var<storage, read_write> rigidObjStats: array<u32>; // O * 4

@compute @workgroup_size(64)
fn rigid_commit_history(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < params.numBodies) {
    let flags = bitcast<u32>(bodyMassProps[idx * 7u + 2u].w);
    let g = (flags >> 16u) & 0x7fffu;
    let bad = bitcast<u32>(rigidGroupState[g * 2u + 1u].w);
    let hBase = idx * 36u;
    if (bad != 0u) {
      for (var c = 0u; c < 36u; c = c + 1u) {
        rigidHistData[hBase + c] = 0.0;
      }
    } else {
      // Shift older: [12..23] -> [24..35], [0..11] -> [12..23]
      for (var c = 0u; c < 12u; c = c + 1u) {
        rigidHistData[hBase + 24u + c] = rigidHistData[hBase + 12u + c];
      }
      for (var c = 0u; c < 12u; c = c + 1u) {
        rigidHistData[hBase + 12u + c] = rigidHistData[hBase + c];
      }
      let gBase = idx * 6u;
      let dBase = idx * 12u;
      for (var c = 0u; c < 6u; c = c + 1u) {
        rigidHistData[hBase + c] = rigidGradBody[gBase + c];
        rigidHistData[hBase + 6u + c] = rigidDirProp[dBase + c];
      }
    }
  }
  if (idx < params.numGroups) {
    var gs0 = rigidGroupState[idx * 2u];
    let gs1 = rigidGroupState[idx * 2u + 1u];
    let bad = bitcast<u32>(gs1.w);
    if (bad != 0u) {
      gs0.x = gs0.z;
      gs0.y = gs0.w;
    } else {
      gs0.x = gs1.x;
      gs0.y = gs1.y;
    }
    rigidGroupState[idx * 2u] = gs0;
  }
  if (idx < params.numObjects) {
    let o4 = idx * 4u;
    rigidObjStats[o4 + 0u] = 0u;
    rigidObjStats[o4 + 1u] = 0u;
    rigidObjStats[o4 + 2u] = 0u;
    rigidObjStats[o4 + 3u] = 0u;
  }
}

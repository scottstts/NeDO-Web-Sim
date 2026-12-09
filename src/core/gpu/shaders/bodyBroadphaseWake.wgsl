// Clears FLAG_INACTIVE (0x8000u) on vertices belonging to any body auto-woken
// by cull_body_broadphase (or by wake_overlapping_body when a supporting body is
// disabled or reset) so sleepers react immediately without floating in mid-air.
// Storage buffers: <= 2 (<= 8 WebGPU baseline limit).

struct BroadphaseParams {
  numBodies: u32,
  numVerts: u32,
  numColliders: u32,
  bodyMetaBase: u32,
  dt: f32,
  aabbPad: f32,
  sleepingEnabled: u32,
  targetBodyIdx: u32, // used by wake_overlapping_body
}

const META_DISABLED: u32 = 1u;
const META_INACTIVE: u32 = 2u;

@group(0) @binding(0) var<uniform> params: BroadphaseParams;
@group(0) @binding(1) var<storage, read> wakeSticky: array<u32>;
@group(0) @binding(2) var<storage, read_write> candPin: array<vec4<f32>>;

@compute @workgroup_size(64)
fn apply_broadphase_wake(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }
  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  // Skip padding/disabled vertices or already-active vertices
  if ((flags & 0x20000000u) != 0u || (flags & 0x8000u) == 0u) { return; }
  let bIdx = (flags >> 16u) & 0x0fffu;
  if (wakeSticky[bIdx] != 0u) {
    let newFlags = flags & (~0x8000u);
    candPin[i] = vec4<f32>(cur.xyz, bitcast<f32>(newFlags));
  }
}

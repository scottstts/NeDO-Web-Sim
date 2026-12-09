// Marks any sleeping body whose AABB overlaps a target body's previous AABB
// (when that supporting body is disabled or reset/teleported) so stacked sleepers
// never remain frozen in mid-air while distant sleepers stay asleep.
// Storage buffers: 2 (<= 8 WebGPU baseline limit).

struct BroadphaseParams {
  numBodies: u32,
  numVerts: u32,
  numColliders: u32,
  bodyMetaBase: u32,
  dt: f32,
  aabbPad: f32,
  sleepingEnabled: u32,
  targetBodyIdx: u32,
}

const META_DISABLED: u32 = 1u;
const META_INACTIVE: u32 = 2u;

@group(0) @binding(0) var<uniform> params: BroadphaseParams;
@group(0) @binding(1) var<storage, read> bodyAabbs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> wakeSticky: array<u32>;

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

@compute @workgroup_size(64)
fn wake_overlapping_body(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let t = params.targetBodyIdx;
  if (b >= params.numBodies || t >= params.numBodies || b == t) { return; }

  let t0 = bodyAabbs[t * 2u + 0u];
  let t1 = bodyAabbs[t * 2u + 1u];
  let tMeta = bitcast<u32>(t0.w);
  if ((tMeta & META_DISABLED) != 0u) { return; }

  let b0 = bodyAabbs[b * 2u + 0u];
  let bMeta = bitcast<u32>(b0.w);
  // Skip disabled bodies; mark any overlapping enabled body (including newly-slept ones)
  if ((bMeta & META_DISABLED) != 0u) { return; }

  let b1 = bodyAabbs[b * 2u + 1u];
  let tFilter = bitcast<u32>(t1.w);
  let bFilter = bitcast<u32>(b1.w);
  if (!filters_match(bFilter, tFilter)) { return; }

  let pad = vec3<f32>(max(params.aabbPad, 0.03));
  let tLo = t0.xyz - pad;
  let tHi = t1.xyz + pad;
  if (b1.x >= tLo.x && b0.x <= tHi.x &&
      b1.y >= tLo.y && b0.y <= tHi.y &&
      b1.z >= tLo.z && b0.z <= tHi.z) {
    wakeSticky[b] = 1u;
  }
}

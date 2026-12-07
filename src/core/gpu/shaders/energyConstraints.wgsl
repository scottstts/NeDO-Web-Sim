// Point spring (grab/attachment) and garment edge stitch gradient passes.
// Uses lock-free CAS atomicAddF32 on gradBuf viewed as array<atomic<u32>> (4 u32/vertex).
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct ConstraintParams {
  numSprings: u32,
  numStitches: u32,
  _pad0: u32,
  _pad1: u32,
}

// 32-byte spring record
struct SpringRecord {
  targetAndK: vec4<f32>, // xyz = target, w = stiffness
  info: vec4<u32>,       // x = vertexId, y = enabled (0/1)
}

// 32-byte stitch record
struct StitchRecord {
  ids: vec4<u32>,        // x = i, y = j, z = k, w = enabled (0/1)
  params: vec4<f32>,     // x = ratio, y = stiffness
}

@group(0) @binding(0) var<uniform> cParams: ConstraintParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> springs: array<SpringRecord>;
@group(0) @binding(3) var<storage, read> stitches: array<StitchRecord>;
@group(0) @binding(4) var<storage, read_write> gradU32: array<atomic<u32>>;

fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&gradU32[slot]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&gradU32[slot], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn atomic_add_vec3(vid: u32, g: vec3<f32>) {
  let base = vid * 4u;
  atomic_add_f32(base, g.x);
  atomic_add_f32(base + 1u, g.y);
  atomic_add_f32(base + 2u, g.z);
}

@compute @workgroup_size(64)
fn eval_constraints(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;

  if (idx < cParams.numSprings) {
    let sp = springs[idx];
    if (sp.info.y != 0u && sp.targetAndK.w > 0.0) {
      let v = sp.info.x;
      let gap = candPin[v].xyz - sp.targetAndK.xyz;
      atomic_add_vec3(v, sp.targetAndK.w * gap);
    }
  }

  if (idx < cParams.numStitches) {
    let st = stitches[idx];
    if (st.ids.w != 0u && st.params.y > 0.0) {
      let i = st.ids.x;
      let j = st.ids.y;
      let k = st.ids.z;
      let r = st.params.x;
      let stiff = st.params.y;
      let xi = candPin[i].xyz;
      let xj = candPin[j].xyz;
      let xk = candPin[k].xyz;
      let gap = (xi - xj) - r * (xk - xj);
      let f = stiff * gap;
      atomic_add_vec3(i, f);
      atomic_add_vec3(j, -(1.0 - r) * f);
      atomic_add_vec3(k, -r * f);
    }
  }
}

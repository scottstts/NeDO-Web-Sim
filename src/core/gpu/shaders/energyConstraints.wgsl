// Point / barycentric / patch spring (grab/attachment with optional force cap & damping)
// and garment edge stitch gradient passes.
// Uses lock-free CAS atomicAddF32 on gradBuf viewed as array<atomic<u32>> (4 u32/vertex).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct ConstraintParams {
  numSprings: u32,
  numStitches: u32,
  invDt: f32,
  _pad1: u32,
}

// 64-byte spring record supporting 1-to-4 weighted vertices (single, triangle, tet, or patch grab)
struct SpringRecord {
  targetAndK: vec4<f32>,  // xyz = target, w = stiffness (N/m)
  verts: vec4<u32>,       // up to 4 global vertex IDs
  weights: vec4<f32>,     // normalized weights summing to 1 (unused slots = 0)
  extra: vec4<f32>,       // x = maxForce (N, 0 = uncapped), y = damping (N*s/m), z = enabled (>0.5), w = 0
}

// 32-byte stitch record
struct StitchRecord {
  ids: vec4<u32>,        // x = i, y = j, z = k, w = enabled (0/1)
  params: vec4<f32>,     // x = ratio, y = stiffness
}

@group(0) @binding(0) var<uniform> cParams: ConstraintParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> springs: array<SpringRecord>;
@group(0) @binding(4) var<storage, read> stitches: array<StitchRecord>;
@group(0) @binding(5) var<storage, read_write> gradU32: array<atomic<u32>>;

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
    if (sp.extra.z > 0.5 && sp.targetAndK.w > 0.0 && (bitcast<u32>(candPin[sp.verts.x].w) & 0x8000u) == 0u) {
      let w = sp.weights;
      var p = vec3<f32>(0.0);
      var pPrev = vec3<f32>(0.0);
      if (w.x > 0.0) {
        p = p + w.x * candPin[sp.verts.x].xyz;
        pPrev = pPrev + w.x * posMass[sp.verts.x].xyz;
      }
      if (w.y > 0.0) {
        p = p + w.y * candPin[sp.verts.y].xyz;
        pPrev = pPrev + w.y * posMass[sp.verts.y].xyz;
      }
      if (w.z > 0.0) {
        p = p + w.z * candPin[sp.verts.z].xyz;
        pPrev = pPrev + w.z * posMass[sp.verts.z].xyz;
      }
      if (w.w > 0.0) {
        p = p + w.w * candPin[sp.verts.w].xyz;
        pPrev = pPrev + w.w * posMass[sp.verts.w].xyz;
      }

      let gap = p - sp.targetAndK.xyz;
      var f = sp.targetAndK.w * gap;

      // Optional velocity damping opposing anchor motion: +damping * (p - pPrev) / dt
      let damp = sp.extra.y;
      if (damp > 0.0) {
        f = f + (damp * cParams.invDt) * (p - pPrev);
      }

      // Optional smooth force magnitude cap (Newtons)
      let maxF = sp.extra.x;
      if (maxF > 0.0) {
        let fLen = length(f);
        if (fLen > maxF) {
          f = f * (maxF / fLen);
        }
      }

      if (w.x > 0.0) { atomic_add_vec3(sp.verts.x, w.x * f); }
      if (w.y > 0.0) { atomic_add_vec3(sp.verts.y, w.y * f); }
      if (w.z > 0.0) { atomic_add_vec3(sp.verts.z, w.z * f); }
      if (w.w > 0.0) { atomic_add_vec3(sp.verts.w, w.w * f); }
    }
  }

  if (idx < cParams.numStitches) {
    let st = stitches[idx];
    if (st.ids.w != 0u && st.params.y > 0.0) {
      let i = st.ids.x;
      let j = st.ids.y;
      let k = st.ids.z;
      let fi = bitcast<u32>(candPin[i].w);
      let fj = bitcast<u32>(candPin[j].w);
      if (((fi | fj) & 0x20000000u) == 0u && ((fi & fj) & 0x8000u) == 0u) {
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
}

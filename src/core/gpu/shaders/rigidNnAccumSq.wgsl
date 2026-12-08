// Stage 2 of NeDORigid pre-network: accumulate peak-scaled squares per object.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

struct RigidPreParams {
  numBodies: u32,
  numObjects: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidPreParams;
@group(0) @binding(1) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rigidGradBody: array<f32>;
@group(0) @binding(3) var<storage, read_write> rigidObjStats: array<atomic<u32>>; // O * 4

fn atomicAddF32(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits = atomicLoad(&rigidObjStats[idx]);
  loop {
    let newBits = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&rigidObjStats[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(64)
fn rigid_accum_sq(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  if ((flags & 1u) != 0u) { return; }
  let objId = (flags >> 1u) & 0x7fffu;

  let peak0 = bitcast<f32>(atomicLoad(&rigidObjStats[objId * 4u + 0u]));
  let peak1 = bitcast<f32>(atomicLoad(&rigidObjStats[objId * 4u + 1u]));
  let div0 = select(1.0, peak0, peak0 > 0.0);
  let div1 = select(1.0, peak1, peak1 > 0.0);

  let gBase = b * 6u;
  let gt = vec3<f32>(rigidGradBody[gBase], rigidGradBody[gBase + 1u], rigidGradBody[gBase + 2u]) / div0;
  let gr = vec3<f32>(rigidGradBody[gBase + 3u], rigidGradBody[gBase + 4u], rigidGradBody[gBase + 5u]) / div1;

  atomicAddF32(objId * 4u + 2u, dot(gt, gt));
  atomicAddF32(objId * 4u + 3u, dot(gr, gr));
}

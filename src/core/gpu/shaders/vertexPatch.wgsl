// Batched GPU vertex state patches & whole-body impulse application.
// Allows live-state edits (impulses, targetless pin captures, explicit pins, unpins,
// density mass updates, and solverGroup flag updates) directly on GPU buffers in O(edited)
// without stale CPU mirrors or per-vertex queue.writeBuffer loops.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct PatchParams {
  count: u32,       // apply_vertex_patches: numOps; apply_range_*: vertCount
  start: u32,       // apply_range_*: global vertOffset
  arg2: u32,        // apply_range_impulse: skipPinned; apply_range_flags: clearMask
  arg3: u32,        // apply_range_flags: setMask
  dv: vec4<f32>,    // apply_range_impulse: velocity delta (xyz)
}

struct VertexPatchOp {
  op: u32,          // 0=SET_PIN_EXPLICIT, 1=SET_PIN_CAPTURE, 2=UNPIN, 3=ADD_IMPULSE_VERT, 4=SET_MASS, 5=SET_FLAGS
  vertIndex: u32,
  flagsVal: u32,
  _pad: u32,
  val: vec4<f32>,   // xyz = target or dv; w = mass
}

@group(0) @binding(0) var<uniform> params: PatchParams;
@group(0) @binding(1) var<storage, read> ops: array<VertexPatchOp>;
@group(0) @binding(2) var<storage, read_write> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velCurr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pinTargets: array<vec4<f32>>;

@compute @workgroup_size(64)
fn apply_vertex_patches(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.count) { return; }

  let p = ops[idx];
  let v = p.vertIndex;

  if (p.op == 0u) {
    // SET_PIN_EXPLICIT
    pinTargets[v] = vec4<f32>(p.val.xyz, 0.0);
    let flags = bitcast<u32>(candPin[v].w) | 1u;
    candPin[v].w = bitcast<f32>(flags);
  } else if (p.op == 1u) {
    // SET_PIN_CAPTURE: capture live GPU position as pin target
    pinTargets[v] = vec4<f32>(posMass[v].xyz, 0.0);
    let flags = bitcast<u32>(candPin[v].w) | 1u;
    candPin[v].w = bitcast<f32>(flags);
  } else if (p.op == 2u) {
    // UNPIN
    let flags = bitcast<u32>(candPin[v].w) & (~1u);
    candPin[v].w = bitcast<f32>(flags);
  } else if (p.op == 3u) {
    // ADD_IMPULSE_VERT
    let cur = velCurr[v].xyz;
    velCurr[v] = vec4<f32>(cur + p.val.xyz, 0.0);
  } else if (p.op == 4u) {
    // SET_MASS: update mass while keeping live xyz untouched
    posMass[v].w = p.val.w;
  } else if (p.op == 5u) {
    // SET_FLAGS: update solverGroup/surf/pin flags while keeping live xyz untouched
    candPin[v].w = bitcast<f32>(p.flagsVal);
  }
}

@compute @workgroup_size(64)
fn apply_range_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }

  let v = params.start + i;
  if (params.arg2 != 0u) {
    let flags = bitcast<u32>(candPin[v].w);
    if ((flags & 1u) != 0u) { return; }
  }
  let cur = velCurr[v].xyz;
  velCurr[v] = vec4<f32>(cur + params.dv.xyz, 0.0);
}

@compute @workgroup_size(64)
fn apply_range_flags(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }

  let v = params.start + i;
  let flags = (bitcast<u32>(candPin[v].w) & (~params.arg2)) | params.arg3;
  candPin[v].w = bitcast<f32>(flags);
}

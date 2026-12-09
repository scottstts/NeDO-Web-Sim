// Proposes next candidate position = cand + exp(logScale) * direction (enforcing pins),
// and provides a non-DAT commit entry point when DAT is disabled.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct ProposeParams {
  numVerts: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ProposeParams;
@group(0) @binding(1) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> direction: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> groupState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> pinTargets: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> proposed: array<vec4<f32>>;

@compute @workgroup_size(64)
fn nn_propose(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  if ((flags & 0x8000u) != 0u) { return; }
  let isPinned = (flags & 1u) != 0u;
  if (isPinned) {
    proposed[i] = vec4<f32>(pinTargets[i].xyz, 0.0);
    return;
  }
  let g = (flags >> 1u) & 0x3fffu;
  let stepScale = exp(groupState[g].xyz);
  let upd = stepScale * direction[i].xyz;
  proposed[i] = vec4<f32>(cur.xyz + upd, 0.0);
}

// Separate commit pass for non-DAT mode (reads proposed, updates candPin, histGrad, histUpd).
// Uses binding 7 as histUpd via separate pipeline/bindgroup in commitNoDat.wgsl to stay <= 7 buffers!

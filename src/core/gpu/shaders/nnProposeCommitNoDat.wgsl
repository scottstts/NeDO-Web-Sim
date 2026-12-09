// Fused nn_propose + non-DAT iteration commit pass.
// Eliminates the intermediate `proposed` buffer round-trip and 1 compute dispatch per iteration.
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
@group(0) @binding(5) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> histGrad: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> histUpd: array<vec4<f32>>;

@compute @workgroup_size(64)
fn nn_propose_commit_nodat(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  if ((flags & 0x8000u) != 0u) { return; }
  let isPinned = (flags & 1u) != 0u;

  var nextPos: vec3<f32>;
  if (isPinned) {
    nextPos = pinTargets[i].xyz;
  } else {
    let g = (flags >> 1u) & 0x3fffu;
    let stepScale = exp(groupState[g].xyz);
    nextPos = cur.xyz + stepScale * direction[i].xyz;
  }

  candPin[i] = vec4<f32>(nextPos, cur.w);
  histGrad[i] = vec4<f32>(rawGrad[i].xyz, 0.0);
  histUpd[i] = vec4<f32>(nextPos - cur.xyz, 0.0);
}

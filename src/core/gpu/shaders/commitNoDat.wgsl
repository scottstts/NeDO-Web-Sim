// Non-DAT iteration commit pass (commits proposed -> candPin and records history).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct CommitParams {
  numVerts: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: CommitParams;
@group(0) @binding(1) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> proposed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> histGrad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> histUpd: array<vec4<f32>>;

@compute @workgroup_size(64)
fn commit_iteration_nodat(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let prev = candPin[i];
  let nextPos = proposed[i].xyz;
  candPin[i] = vec4<f32>(nextPos, prev.w);
  histGrad[i] = vec4<f32>(rawGrad[i].xyz, 0.0);
  histUpd[i] = vec4<f32>(nextPos - prev.xyz, 0.0);
}

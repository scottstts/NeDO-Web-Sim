// Implicit Euler prediction (inertial / adaptive / gravity) & step finalization.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct PredictParams {
  dt: f32,
  invDt: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,
  gravityMag: f32,
  initMode: u32,    // 0 = inertial, 1 = adaptive, 2 = gravity
  numVerts: u32,
}

@group(0) @binding(0) var<uniform> params: PredictParams;
@group(0) @binding(1) var<storage, read_write> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velCurr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velPrev: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> pinTargets: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> vertProps: array<vec4<f32>>; // x=damping, y=friction, z=clothFriction, w=unused

@compute @workgroup_size(64)
fn predict_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let flags = bitcast<u32>(candPin[i].w);
  let isPinned = (flags & 1u) != 0u;
  if (isPinned) {
    let pt = pinTargets[i].xyz;
    inertial[i] = vec4<f32>(pt, 0.0);
    candPin[i] = vec4<f32>(pt, bitcast<f32>(flags));
    return;
  }

  let dampRate = vertProps[i].x;
  var damp = 1.0;
  if (dampRate > 0.0) {
    damp = exp(-dampRate * params.dt);
  }
  let v = velCurr[i].xyz;
  let inert = posMass[i].xyz + (params.dt * damp) * v;
  inertial[i] = vec4<f32>(inert, 0.0);

  let g = vec3<f32>(params.gravityX, params.gravityY, params.gravityZ);
  var target = inert;
  if (params.initMode == 2u && params.gravityMag > 0.0) {
    target = inert + g * (params.dt * params.dt);
  } else if (params.initMode == 1u && params.gravityMag > 0.0) {
    let gHat = g / params.gravityMag;
    let dv = v - velPrev[i].xyz;
    let aProj = dot(dv, gHat) * params.invDt;
    let scale = clamp(aProj / params.gravityMag, 0.0, 1.0);
    target = inert + (scale * params.dt * params.dt) * g;
  }
  candPin[i] = vec4<f32>(target, bitcast<f32>(flags));
}

@compute @workgroup_size(64)
fn finalize_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let oldPos = posMass[i].xyz;
  let newPos = candPin[i].xyz;
  let oldVel = velCurr[i].xyz;
  velPrev[i] = vec4<f32>(oldVel, 0.0);
  velCurr[i] = vec4<f32>((newPos - oldPos) * params.invDt, 0.0);
  posMass[i] = vec4<f32>(newPos, posMass[i].w);
}

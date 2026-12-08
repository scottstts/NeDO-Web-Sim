// Rigid-body substep finalization: update adaptive gravity scale, velocities (v, omega),
// advance bodyPosePrev, and pack bodyReadbackBuf for zero-stall staging ring copy.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct RigidFinalParams {
  invDt: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,
  numBodies: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: RigidFinalParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> bodyVel: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bodyReadback: array<vec4<f32>>; // B * 4: pos, quat, linVel, angVel

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_to_rot_vec(qIn: vec4<f32>) -> vec3<f32> {
  let q = select(qIn, -qIn, qIn.w < 0.0);
  let vLen = length(q.xyz);
  if (vLen > 1e-12) {
    let angle = 2.0 * atan2(vLen, q.w);
    return (q.xyz / vLen) * angle;
  }
  return vec3<f32>(0.0);
}

@compute @workgroup_size(64)
fn rigid_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let pos = bodyPose[b * 2u].xyz;
  let rot = bodyPose[b * 2u + 1u];
  let posPrev = bodyPosePrev[b * 2u].xyz;
  let rotPrev = bodyPosePrev[b * 2u + 1u];
  let com = bodyMassProps[b * 7u].xyz;
  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let isKin = (flags & 1u) != 0u;

  let comCur = pos + quat_rot(rot, com);
  let comPrev = posPrev + quat_rot(rotPrev, com);
  let vNew = (comCur - comPrev) * params.invDt;
  let omegaNew = quat_to_rot_vec(quat_mul(rot, quat_conj(rotPrev))) * params.invDt;

  let oldVel0 = bodyVel[b * 2u];
  let oldVel1 = bodyVel[b * 2u + 1u];
  var adaptScale = oldVel0.w;
  let grav = vec3<f32>(params.gravityX, params.gravityY, params.gravityZ);
  let gg = dot(grav, grav);
  if (isKin) {
    adaptScale = 0.0;
  } else if (gg > 0.0) {
    let acc = (vNew - oldVel0.xyz) * params.invDt;
    adaptScale = clamp(dot(acc, grav) / gg, 0.0, 1.0);
  }

  bodyVel[b * 2u] = vec4<f32>(vNew, adaptScale);
  bodyVel[b * 2u + 1u] = vec4<f32>(omegaNew, oldVel1.w);
  bodyPosePrev[b * 2u] = vec4<f32>(pos, 0.0);
  bodyPosePrev[b * 2u + 1u] = rot;

  bodyReadback[b * 4u + 0u] = vec4<f32>(pos, 0.0);
  bodyReadback[b * 4u + 1u] = rot;
  bodyReadback[b * 4u + 2u] = vec4<f32>(vNew, adaptScale);
  bodyReadback[b * 4u + 3u] = vec4<f32>(omegaNew, 0.0);
}

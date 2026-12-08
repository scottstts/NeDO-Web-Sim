// Rigid-body substep prediction (gyroscopic semi-implicit Euler inertial target + adaptive/inertial/gravity start)
// and revolute joint angle_prev tracking.
// Storage buffers: <= 6 per entry point (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidPredictParams {
  dt: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,
  numBodies: u32,
  numJoints: u32,
  initMode: u32, // 0=inertial (velocity-only), 1=adaptive, 2=gravity (full)
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: RigidPredictParams;
@group(0) @binding(1) var<storage, read_write> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bodyInertiaPose: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bodyVel: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bodyExtWrench: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> bodyMassProps: array<vec4<f32>>;

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
}

fn quat_norm(q: vec4<f32>) -> vec4<f32> {
  let l = length(q);
  if (l <= 1e-12) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  return q / l;
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v - q.w * t + cross(q.xyz, t);
}

fn mat3_mul_vec(r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(dot(r0, v), dot(r1, v), dot(r2, v));
}

struct RigidTransform {
  pos: vec3<f32>,
  rot: vec4<f32>,
}

fn integrate_body(
  pos: vec3<f32>,
  rot: vec4<f32>,
  linVel: vec3<f32>,
  angVel: vec3<f32>,
  extF: vec3<f32>,
  extT: vec3<f32>,
  com: vec3<f32>,
  i0: vec3<f32>, i1: vec3<f32>, i2: vec3<f32>,
  invMass: f32,
  invI0: vec3<f32>, invI1: vec3<f32>, invI2: vec3<f32>,
  grav: vec3<f32>,
  angDamping: f32,
  dt: f32,
) -> RigidTransform {
  let xCom = pos + quat_rot(rot, com);
  let gScale = select(0.0, 1.0, invMass != 0.0);
  let v1 = linVel + (extF * invMass + grav * gScale) * dt;
  let x1 = xCom + v1 * dt;

  let wb = quat_rot_inv(rot, angVel);
  let Iwb = mat3_mul_vec(i0, i1, i2, wb);
  let tb = quat_rot_inv(rot, extT) - cross(wb, Iwb);
  let invITb = mat3_mul_vec(invI0, invI1, invI2, tb);
  let w1Raw = quat_rot(rot, wb + invITb * dt);
  let damp = select(1.0, exp(-angDamping * dt), angDamping > 0.0);
  let w1 = w1Raw * damp;
  let wq = quat_mul(vec4<f32>(w1, 0.0), rot);
  let r1 = quat_norm(rot + wq * (0.5 * dt));
  let posNew = x1 - quat_rot(r1, com);
  return RigidTransform(posNew, r1);
}

@compute @workgroup_size(64)
fn rigid_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let pos = bodyPose[b * 2u].xyz;
  let rot = bodyPose[b * 2u + 1u];

  let mBase = b * 7u;
  let com = bodyMassProps[mBase].xyz;
  let i0 = bodyMassProps[mBase + 1u].xyz;
  let invMass = bodyMassProps[mBase + 1u].w;
  let i1 = bodyMassProps[mBase + 2u].xyz;
  let flags = bitcast<u32>(bodyMassProps[mBase + 2u].w);
  let i2 = bodyMassProps[mBase + 3u].xyz;
  let invI0 = bodyMassProps[mBase + 4u].xyz;
  let invI1 = bodyMassProps[mBase + 5u].xyz;
  let invI2 = bodyMassProps[mBase + 6u].xyz;

  if ((flags & 1u) != 0u || invMass == 0.0) {
    // Preserve kinematic bodyPosePrev from prior substep so coupling and finalize observe
    // caller-driven setTransform() motion; rigid_finalize advances bodyPosePrev after the substep.
    bodyInertiaPose[b * 2u] = vec4<f32>(pos, 0.0);
    bodyInertiaPose[b * 2u + 1u] = rot;
    return;
  }

  bodyPosePrev[b * 2u] = vec4<f32>(pos, 0.0);
  bodyPosePrev[b * 2u + 1u] = rot;

  let v0 = bodyVel[b * 2u];
  let v1 = bodyVel[b * 2u + 1u];
  let linVel = v0.xyz;
  let adaptScale = v0.w;
  let angVel = v1.xyz;
  let angDamp = v1.w;
  let extF = bodyExtWrench[b * 2u].xyz;
  let extT = bodyExtWrench[b * 2u + 1u].xyz;
  let grav = vec3<f32>(params.gravityX, params.gravityY, params.gravityZ);

  let inertiaTgt = integrate_body(pos, rot, linVel, angVel, extF, extT, com, i0, i1, i2, invMass, invI0, invI1, invI2, grav, angDamp, params.dt);
  bodyInertiaPose[b * 2u] = vec4<f32>(inertiaTgt.pos, 0.0);
  bodyInertiaPose[b * 2u + 1u] = inertiaTgt.rot;

  var guess = inertiaTgt;
  if (params.initMode == 1u) {
    guess = integrate_body(pos, rot, linVel, angVel, extF, extT, com, i0, i1, i2, invMass, invI0, invI1, invI2, grav * adaptScale, angDamp, params.dt);
  } else if (params.initMode == 0u) {
    guess = integrate_body(pos, rot, linVel, angVel, vec3<f32>(0.0), vec3<f32>(0.0), com, i0, i1, i2, invMass, invI0, invI1, invI2, vec3<f32>(0.0), angDamp, params.dt);
  }
  bodyPose[b * 2u] = vec4<f32>(guess.pos, 0.0);
  bodyPose[b * 2u + 1u] = guess.rot;
}

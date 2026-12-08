// NeDORigid Stage 4a: compute world-frame proposed step, filter non-finite/kinematic rows,
// apply pose update to bodyPose, and flag groups with non-finite values.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct RigidApplyParams {
  numBodies: u32,
  numGroups: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: RigidApplyParams;
@group(0) @binding(1) var<storage, read> rigidHistRot: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rigidGradBody: array<f32>;
@group(0) @binding(4) var<storage, read_write> rigidDirProp: array<f32>; // B * 12
@group(0) @binding(5) var<storage, read_write> bodyPose: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> rigidGroupState: array<vec4<f32>>; // G * 2

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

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

@compute @workgroup_size(64)
fn rigid_apply_and_check(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let flags = bitcast<u32>(bodyMassProps[b * 7u + 2u].w);
  let isKin = (flags & 1u) != 0u;
  let g = (flags >> 16u) & 0x7fffu;
  let gs1 = rigidGroupState[g * 2u + 1u];
  let sLin = exp(gs1.x);
  let sAng = exp(gs1.y);

  let dpBase = b * 12u;
  var dirT = vec3<f32>(0.0);
  var dirR = vec3<f32>(0.0);
  if (!isKin) {
    dirT = vec3<f32>(rigidDirProp[dpBase + 0u], rigidDirProp[dpBase + 1u], rigidDirProp[dpBase + 2u]);
    dirR = vec3<f32>(rigidDirProp[dpBase + 3u], rigidDirProp[dpBase + 4u], rigidDirProp[dpBase + 5u]);
  }
  rigidDirProp[dpBase + 0u] = dirT.x;
  rigidDirProp[dpBase + 1u] = dirT.y;
  rigidDirProp[dpBase + 2u] = dirT.z;
  rigidDirProp[dpBase + 3u] = dirR.x;
  rigidDirProp[dpBase + 4u] = dirR.y;
  rigidDirProp[dpBase + 5u] = dirR.z;

  let qHist = rigidHistRot[b];
  let dxW = quat_rot(qHist, dirT * sLin);
  let dwW = quat_rot(qHist, dirR * sAng);
  rigidDirProp[dpBase + 6u] = dxW.x;
  rigidDirProp[dpBase + 7u] = dxW.y;
  rigidDirProp[dpBase + 8u] = dxW.z;
  rigidDirProp[dpBase + 9u] = dwW.x;
  rigidDirProp[dpBase + 10u] = dwW.y;
  rigidDirProp[dpBase + 11u] = dwW.z;

  // Finite check across gradient, direction, and proposed world step
  var allFinite = is_finite_f32(dxW.x) && is_finite_f32(dxW.y) && is_finite_f32(dxW.z) &&
                  is_finite_f32(dwW.x) && is_finite_f32(dwW.y) && is_finite_f32(dwW.z) &&
                  is_finite_f32(dirT.x) && is_finite_f32(dirT.y) && is_finite_f32(dirT.z) &&
                  is_finite_f32(dirR.x) && is_finite_f32(dirR.y) && is_finite_f32(dirR.z);
  let gBase = b * 6u;
  for (var c = 0u; c < 6u; c = c + 1u) {
    if (!is_finite_f32(rigidGradBody[gBase + c])) { allFinite = false; }
  }
  if (!allFinite) {
    rigidGroupState[g * 2u + 1u].w = bitcast<f32>(1u);
    return;
  }
  if (isKin) { return; }

  // Apply body pose update around COM
  let pos = bodyPose[b * 2u].xyz;
  let rot = bodyPose[b * 2u + 1u];
  let com = bodyMassProps[b * 7u].xyz;
  let comW = pos + quat_rot(rot, com);

  let angle = length(dwW);
  var dq = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  if (angle > 1e-7) {
    let halfA = 0.5 * angle;
    dq = vec4<f32>((dwW / angle) * sin(halfA), cos(halfA));
  } else {
    dq = quat_norm(vec4<f32>(0.5 * dwW, 1.0));
  }
  let rotNew = quat_norm(quat_mul(dq, rot));
  let comNew = comW + dxW;
  let posNew = comNew - quat_rot(rotNew, com);
  bodyPose[b * 2u] = vec4<f32>(posNew, 0.0);
  bodyPose[b * 2u + 1u] = rotNew;
}

// Rigid-body revolute joint angle_prev snapshot at substep start.
// Separate module so bind group layouts stay clean (4 storage buffers <= 8).

struct JointAngleParams {
  numJoints: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> jParams: JointAngleParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPoseRest: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> jointMeta: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> jointControl: array<vec4<f32>>;

const TWO_PI: f32 = 6.283185307179586;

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
fn rigid_update_joint_angles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= jParams.numJoints) { return; }
  let m0 = jointMeta[j * 8u];
  let jType = bitcast<u32>(m0.x);
  let enabled = bitcast<u32>(m0.y);
  if (jType != 2u || enabled == 0u) { return; }

  let pIdx = bitcast<i32>(m0.z);
  let cIdx = bitcast<i32>(m0.w);
  let restAngle = jointMeta[j * 8u + 1u].w;
  let parentRot = jointMeta[j * 8u + 2u];
  let childRot = jointMeta[j * 8u + 4u];
  let axis = jointMeta[j * 8u + 5u].xyz;

  var pQ = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var pQRest = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  if (pIdx >= 0) {
    let pu = u32(pIdx);
    pQ = bodyPose[pu * 2u + 1u];
    pQRest = bodyPoseRest[pu * 2u + 1u];
  }
  let cu = u32(cIdx);
  let cQ = bodyPose[cu * 2u + 1u];
  let cQRest = bodyPoseRest[cu * 2u + 1u];

  let qWp = quat_mul(pQ, parentRot);
  let qWc = quat_mul(cQ, childRot);
  let qWpRest = quat_mul(pQRest, parentRot);
  let qWcRest = quat_mul(cQRest, childRot);

  let qRel = quat_mul(quat_conj(qWp), qWc);
  let qRelRest = quat_mul(quat_conj(qWpRest), qWcRest);
  let qAlign = quat_mul(qRel, quat_conj(qRelRest));
  let kappa = quat_to_rot_vec(qAlign);

  let ctrl = jointControl[j];
  let rawAngle = dot(kappa, axis) + restAngle;
  let unwrapped = rawAngle + TWO_PI * round((ctrl.z - rawAngle) / TWO_PI);
  jointControl[j] = vec4<f32>(ctrl.x, ctrl.y, unwrapped, ctrl.w);
}

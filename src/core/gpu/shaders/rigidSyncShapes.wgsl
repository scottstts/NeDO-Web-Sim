// Sync dynamic rigid primitive shapes to world-space poses for plane contacts,
// two-way deformable coupling, and future rigid-rigid narrowphase.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct SyncShapeParams {
  numShapes: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> sParams: SyncShapeParams;
@group(0) @binding(1) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPosePrev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bodyMassProps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rigidShapes: array<vec4<f32>>; // 4 vec4s/shape
// Output: 6 vec4s/shape:
//   [0] curPos.xyz, bitcast(bodyIdx)
//   [1] curRot.xyzw
//   [2] prevPos.xyz, bitcast(shapeType | (kinematic << 8))
//   [3] prevRot.xyzw
//   [4] comW.xyz, friction
//   [5] extents.xyz, margin (and ke/kd copied in [6] -> let's use 7 vec4s/shape so plane contacts need only 1 buffer!)
@group(0) @binding(5) var<storage, read_write> shapeWorld: array<vec4<f32>>;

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

@compute @workgroup_size(64)
fn rigid_sync_shapes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= sParams.numShapes) { return; }

  let inBase = s * 4u;
  let m0 = rigidShapes[inBase + 0u];
  let m1 = rigidShapes[inBase + 1u];
  let m2 = rigidShapes[inBase + 2u];
  let m3 = rigidShapes[inBase + 3u];

  let bodyIdx = bitcast<u32>(m0.x);
  let shapeType = bitcast<u32>(m0.y);
  let friction = m0.z;
  let margin = m0.w;
  let localPos = m1.xyz;
  let ke = m1.w;
  let localRot = m2;
  let extents = m3.xyz;
  let kd = m3.w;

  let bPos = bodyPose[bodyIdx * 2u].xyz;
  let bRot = bodyPose[bodyIdx * 2u + 1u];
  let bPosPrev = bodyPosePrev[bodyIdx * 2u].xyz;
  let bRotPrev = bodyPosePrev[bodyIdx * 2u + 1u];
  let comLocal = bodyMassProps[bodyIdx * 7u].xyz;
  let bodyFlags = bitcast<u32>(bodyMassProps[bodyIdx * 7u + 2u].w);
  let colFilter = bodyMassProps[bodyIdx * 7u + 3u].w;
  let isKin = bodyFlags & 1u;

  let curPos = bPos + quat_rot(bRot, localPos);
  let curRot = quat_mul(bRot, localRot);
  let prevPos = bPosPrev + quat_rot(bRotPrev, localPos);
  let prevRot = quat_mul(bRotPrev, localRot);
  let comW = bPos + quat_rot(bRot, comLocal);

  let outBase = s * 7u;
  shapeWorld[outBase + 0u] = vec4<f32>(curPos, bitcast<f32>(bodyIdx));
  shapeWorld[outBase + 1u] = curRot;
  shapeWorld[outBase + 2u] = vec4<f32>(prevPos, bitcast<f32>(shapeType | (isKin << 8u)));
  shapeWorld[outBase + 3u] = prevRot;
  shapeWorld[outBase + 4u] = vec4<f32>(comW, friction);
  shapeWorld[outBase + 5u] = vec4<f32>(extents, margin);
  shapeWorld[outBase + 6u] = vec4<f32>(ke, kd, colFilter, 0.0);
}

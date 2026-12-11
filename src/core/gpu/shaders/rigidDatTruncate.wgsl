// Anti-tunneling DAT truncation of deformable vertices against dynamic rigid primitive shapes.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct RigidDatParams {
  numVerts: u32,
  numShapes: u32,
  gamma: f32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: RigidDatParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> shapeWorld: array<vec4<f32>>; // 7 vec4s/shape
@group(0) @binding(4) var<storage, read_write> fractionsU32: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> bodyRanges: array<vec4<u32>>; // x=vOff, y=vCnt, z=id, w=collisionFilter

fn quat_conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn eval_shape_gn(shapeType: u32, curPos: vec3<f32>, curRot: vec4<f32>, extents: vec3<f32>, p: vec3<f32>) -> vec4<f32> {
  if (shapeType == 0u) {
    let d = p - curPos;
    let l = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / l, l > 1e-7);
    return vec4<f32>(n, l - extents.x);
  }
  if (shapeType == 2u) {
    let hh = extents.y;
    let a = curPos + quat_rot(curRot, vec3<f32>(0.0, -hh, 0.0));
    let b = curPos + quat_rot(curRot, vec3<f32>(0.0, hh, 0.0));
    let ab = b - a;
    let abSq = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - a, ab) / abSq, 0.0, 1.0), abSq > 1e-12);
    let d = p - (a + ab * t);
    let l = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / l, l > 1e-7);
    return vec4<f32>(n, l - extents.x);
  }
  let localP = quat_rot(quat_conj(curRot), p - curPos);
  let h = extents;
  let q = abs(localP) - h;
  var gap = 0.0;
  var localN = vec3<f32>(0.0, 1.0, 0.0);
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    let outside = max(q, vec3<f32>(0.0));
    gap = length(outside);
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), localP < vec3<f32>(0.0));
    localN = select(vec3<f32>(0.0, 1.0, 0.0), (outside * s) / gap, gap > 1e-7);
  } else if (q.x >= q.y && q.x >= q.z) {
    gap = q.x;
    localN = vec3<f32>(select(1.0, -1.0, localP.x < 0.0), 0.0, 0.0);
  } else if (q.y >= q.z) {
    gap = q.y;
    localN = vec3<f32>(0.0, select(1.0, -1.0, localP.y < 0.0), 0.0);
  } else {
    gap = q.z;
    localN = vec3<f32>(0.0, 0.0, select(1.0, -1.0, localP.z < 0.0));
  }
  return vec4<f32>(quat_rot(curRot, localN), gap);
}

@compute @workgroup_size(64)
fn rigid_dat_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts || params.numShapes == 0u) { return; }

  let flags = bitcast<u32>(candPin[i].w);
  if ((flags & 0x20008001u) != 0u) { return; }
  let d = dispBuf[i].xyz;
  if (dot(d, d) <= 0.0) { return; }

  let bIdx = (flags >> 16u) & 0x0fffu;
  let vFilt = bodyRanges[bIdx].w;
  let vGrp = vFilt & 0xffffu;
  let vMsk = (vFilt >> 16u) & 0xffffu;

  let cur = candPin[i].xyz;
  var tMin = 1.0;
  let minGap = 1e-5;
  for (var s = 0u; s < params.numShapes; s = s + 1u) {
    let base = s * 7u;
    let sFilt = bitcast<u32>(shapeWorld[base + 6u].z);
    let sGrp = sFilt & 0xffffu;
    let sMsk = (sFilt >> 16u) & 0xffffu;
    if ((vGrp & sMsk) == 0u || (sGrp & vMsk) == 0u) { continue; }
    let curPos = shapeWorld[base + 0u].xyz;
    let curRot = shapeWorld[base + 1u];
    let packed = bitcast<u32>(shapeWorld[base + 2u].w);
    let shapeType = packed & 0xffu;
    let extents = shapeWorld[base + 5u].xyz;
    let gn = eval_shape_gn(shapeType, curPos, curRot, extents, cur);
    let s0 = gn.w - minGap;
    let dn = dot(gn.xyz, d);
    if (s0 > 0.0 && s0 + dn < 0.0) {
      let t = clamp((s0 / (-dn)) * params.gamma, 0.0, 1.0);
      tMin = min(tMin, t);
    }
  }
  if (tMin < 1.0) {
    atomicMin(&fractionsU32[i], bitcast<u32>(tMin));
  }
}

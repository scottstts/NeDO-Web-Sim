// Vertex-centric base potential gradient (inertia + gravity + external forces + analytic SDF colliders)
// Uses GPU per-body culled analytic collider lists (uniform per 64-vert aligned workgroup) & collision masks.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct VertexGradParams {
  invDt2: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,
  bodyContactRadius: f32,
  bodyContactStiffness: f32,
  frictionSmooth: f32, // frictionEps * dt
  numVerts: u32,
  numColliders: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

// 96-byte aligned analytic collider record (6 vec4s)
struct AnalyticCollider {
  // type: 0=plane, 1=sphere, 2=capsule, 3=box, 4=cylinder; enabled: 0/1
  info: vec4<f32>,      // x=type(f32), y=enabled(0/1), z=friction, w=radius
  p0: vec4<f32>,        // plane normal / sphere center / capsule a / box center / cylinder center
  p1: vec4<f32>,        // [offset,0,0] / unused / capsule b / box halfExtents / [halfHeight,0,0]
  prevP0: vec4<f32>,
  prevP1: vec4<f32>,
  quat: vec4<f32>,      // current rotation quaternion (x,y,z,w)
  prevQuat: vec4<f32>,  // previous rotation quaternion (x,y,z,w)
}

@group(0) @binding(0) var<uniform> vParams: VertexGradParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> inertial: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> extForce: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vertProps: array<vec4<f32>>; // y=friction
@group(0) @binding(6) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(7) var<storage, read_write> gradBuf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> bodyCull: array<u32>; // stride 128/body: [0]=count(0xffffffff=all), [1]=bodyFilter, [2..127]=colIdx

const CULL_STRIDE: u32 = 128u;
const CULL_OVERFLOW: u32 = 0xffffffffu;

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

struct SdfSample {
  gap: f32,
  normal: vec3<f32>,
  disp: vec3<f32>,
}

fn eval_collider_sdf(c: AnalyticCollider, p: vec3<f32>) -> SdfSample {
  let ctype = u32(c.info.x + 0.5);
  if (ctype == 0u) {
    // Plane: normal = p0.xyz, offset = p1.x
    let n = c.p0.xyz;
    let gap = dot(p, n) - c.p1.x;
    let dOff = c.p1.x - c.prevP1.x;
    return SdfSample(gap, n, n * dOff);
  }
  if (ctype == 1u) {
    // Sphere: center = p0.xyz, radius = meta.w
    let d = p - c.p0.xyz;
    let lenD = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / lenD, lenD > 1e-7);
    let r = c.info.w;
    let surfLocal = quat_rotate(quat_conj(c.quat), n * r);
    let prevSurfWorld = c.prevP0.xyz + quat_rotate(c.prevQuat, surfLocal);
    let curSurfWorld = c.p0.xyz + n * r;
    return SdfSample(lenD - r, n, curSurfWorld - prevSurfWorld);
  }
  if (ctype == 2u) {
    // Capsule: segment a=p0.xyz, b=p1.xyz, radius=info.w (supports both translation and rigid rotation)
    let ab = c.p1.xyz - c.p0.xyz;
    let abSq = dot(ab, ab);
    var t = 0.0;
    if (abSq > 1e-12) {
      t = clamp(dot(p - c.p0.xyz, ab) / abSq, 0.0, 1.0);
    }
    let curC = c.p0.xyz + t * ab;
    let prevC = c.prevP0.xyz + t * (c.prevP1.xyz - c.prevP0.xyz);
    let d = p - curC;
    let lenD = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / lenD, lenD > 1e-7);
    let r = c.info.w;
    let radLocal = quat_rotate(quat_conj(c.quat), n * r);
    let prevSurf = prevC + quat_rotate(c.prevQuat, radLocal);
    let curSurf = curC + n * r;
    return SdfSample(lenD - r, n, curSurf - prevSurf);
  }
  if (ctype == 4u) {
    // Finite oriented cylinder: center = p0.xyz, radius = info.w, halfHeight = p1.x, local axis Y
    let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
    let r = c.info.w;
    let hh = c.p1.x;
    let rLen = length(localP.xz);
    let radDist = rLen - r;
    let yDist = abs(localP.y) - hh;
    let rDir = select(vec2<f32>(1.0, 0.0), localP.xz / rLen, rLen > 1e-7);
    let sy = select(1.0, -1.0, localP.y < 0.0);
    var gap = 0.0;
    var localN = vec3<f32>(0.0, 1.0, 0.0);
    var closestLocal = vec3<f32>(0.0);
    if (radDist > 0.0 || yDist > 0.0) {
      let outR = max(radDist, 0.0);
      let outY = max(yDist, 0.0);
      gap = length(vec2<f32>(outR, outY));
      let rawN = vec3<f32>(rDir.x * outR, sy * outY, rDir.y * outR);
      localN = select(vec3<f32>(0.0, sy, 0.0), rawN / gap, gap > 1e-7);
      let clR = min(rLen, r);
      closestLocal = vec3<f32>(rDir.x * clR, clamp(localP.y, -hh, hh), rDir.y * clR);
    } else if (radDist >= yDist) {
      gap = radDist;
      localN = vec3<f32>(rDir.x, 0.0, rDir.y);
      closestLocal = vec3<f32>(rDir.x * r, localP.y, rDir.y * r);
    } else {
      gap = yDist;
      localN = vec3<f32>(0.0, sy, 0.0);
      closestLocal = vec3<f32>(localP.x, sy * hh, localP.z);
    }
    let worldN = quat_rotate(c.quat, localN);
    let curW = c.p0.xyz + quat_rotate(c.quat, closestLocal);
    let prevW = c.prevP0.xyz + quat_rotate(c.prevQuat, closestLocal);
    return SdfSample(gap, worldN, curW - prevW);
  }
  // Oriented Box: center = p0.xyz, halfExtents = p1.xyz
  let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
  let h = c.p1.xyz;
  let q = abs(localP) - h;
  var gap = 0.0;
  var localN = vec3<f32>(0.0, 1.0, 0.0);
  var closestLocal = clamp(localP, -h, h);

  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    let outside = max(q, vec3<f32>(0.0));
    gap = length(outside);
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), localP < vec3<f32>(0.0));
    localN = select(vec3<f32>(0.0, 1.0, 0.0), (outside * s) / gap, gap > 1e-7);
  } else {
    if (q.x >= q.y && q.x >= q.z) {
      gap = q.x;
      let sx = select(1.0, -1.0, localP.x < 0.0);
      localN = vec3<f32>(sx, 0.0, 0.0);
      closestLocal.x = sx * h.x;
    } else if (q.y >= q.z) {
      gap = q.y;
      let sy = select(1.0, -1.0, localP.y < 0.0);
      localN = vec3<f32>(0.0, sy, 0.0);
      closestLocal.y = sy * h.y;
    } else {
      gap = q.z;
      let sz = select(1.0, -1.0, localP.z < 0.0);
      localN = vec3<f32>(0.0, 0.0, sz);
      closestLocal.z = sz * h.z;
    }
  }

  let worldN = quat_rotate(c.quat, localN);
  let curW = c.p0.xyz + quat_rotate(c.quat, closestLocal);
  let prevW = c.prevP0.xyz + quat_rotate(c.prevQuat, closestLocal);
  return SdfSample(gap, worldN, curW - prevW);
}

fn eval_contact_load(pen: f32, r: f32, k: f32) -> f32 {
  let pen0 = 2.0 * r;
  if (pen <= pen0) {
    return k * (pen / r) * pen;
  }
  let cap = 2.0 * r;
  let u = min((pen - pen0) / cap, 20.0);
  return 4.0 * k * r + 4.0 * k * cap * tanh(u);
}

fn friction_grad(rel: vec3<f32>, n: vec3<f32>, muLoad: f32, eps: f32) -> vec3<f32> {
  let tangent = rel - dot(rel, n) * n;
  let dist = length(tangent);
  if (dist <= 0.0 || muLoad <= 0.0) {
    return vec3<f32>(0.0);
  }
  var deriv = muLoad;
  if (dist < eps) {
    let ratio = dist / eps;
    deriv = muLoad * ratio * (2.0 - ratio);
  }
  let g = (deriv / dist) * tangent;
  return g - dot(g, n) * n;
}

@compute @workgroup_size(64)
fn vertex_base_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= vParams.numVerts) { return; }

  let cVec = candPin[i];
  let flags = bitcast<u32>(cVec.w);
  if ((flags & 0x8000u) != 0u) { return; }
  let pm = posMass[i];
  let m = pm.w;
  let x = cVec.xyz;
  let inert = inertial[i].xyz;
  let gVec = vec3<f32>(vParams.gravityX, vParams.gravityY, vParams.gravityZ);

  var total = (m * vParams.invDt2) * (x - inert) - m * gVec - extForce[i].xyz;

  if (vParams.bodyContactStiffness > 0.0 && vParams.numColliders > 0u) {
    let bIdx = (flags >> 16u) & 0x0fffu;
    let cullBase = bIdx * CULL_STRIDE;
    let cullCount = bodyCull[cullBase];
    if (cullCount != 0u) {
      let vp = vertProps[i];
      let r = select(vParams.bodyContactRadius, vp.w, vp.w > 0.0);
      let k = vParams.bodyContactStiffness;
      let vFric = vp.y;
      let prevX = pm.xyz;

      let isOverflow = cullCount == CULL_OVERFLOW;
      let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
      let loopCount = select(cullCount, vParams.numColliders, isOverflow);
      for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
        let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
        let cInfo = colliders[cIdx].info;
        let cP0 = colliders[cIdx].p0;
        if (isOverflow && (cInfo.y < 0.5 || !filters_match(bFilter, bitcast<u32>(cP0.w)))) { continue; }
        let cP1 = colliders[cIdx].p1;
        let ctype = u32(cInfo.x + 0.5);
        // Conservative per-vertex bounding reject skips full 112B collider load, sqrt, and quat_rotate for distant colliders
        if (ctype == 2u) {
          let thr = cInfo.w + r;
          let lo = min(cP0.xyz, cP1.xyz) - vec3<f32>(thr);
          let hi = max(cP0.xyz, cP1.xyz) + vec3<f32>(thr);
          if (x.x < lo.x || x.y < lo.y || x.z < lo.z || x.x > hi.x || x.y > hi.y || x.z > hi.z) { continue; }
        } else if (ctype == 1u) {
          let d = x - cP0.xyz;
          let thr = cInfo.w + r;
          if (dot(d, d) >= thr * thr) { continue; }
        } else if (ctype == 0u) {
          if (dot(x, cP0.xyz) - cP1.x >= r) { continue; }
        } else if (ctype == 3u) {
          let d = x - cP0.xyz;
          let thr = length(cP1.xyz) + r;
          if (dot(d, d) >= thr * thr) { continue; }
        } else {
          let d = x - cP0.xyz;
          let thr = sqrt(cInfo.w * cInfo.w + cP1.x * cP1.x) + r;
          if (dot(d, d) >= thr * thr) { continue; }
        }
        let col = colliders[cIdx];
        let sdf = eval_collider_sdf(col, x);
        let pen = max(r - sdf.gap, 0.0);
        if (pen > 0.0) {
          let load = eval_contact_load(pen, r, k);
          total = total - load * sdf.normal;
          let muF = min(vFric, cInfo.z);
          if (muF > 0.0) {
            let rel = (x - prevX) - sdf.disp;
            total = total + friction_grad(rel, sdf.normal, muF * load, vParams.frictionSmooth);
          }
        }
      }
    }
  }

  gradBuf[i] = vec4<f32>(total, 0.0);
}

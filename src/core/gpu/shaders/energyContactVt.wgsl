// Vertex-Triangle (VT) self & inter-body contact barrier + smoothed Coulomb friction gradients.
// Matches `zhojyu/nedo/nedo/energy/kernels.py::cloth_vt_gradient`.
// Dispatched via dispatchWorkgroupsIndirect from active VT pair count.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct ContactEvalParams {
  radius: f32,
  stiffness: f32,
  frictionSmooth: f32,
  edgeEps: f32,
  vtCap: u32,
  eeCap: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: ContactEvalParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vertProps: array<vec4<f32>>; // z = clothFriction
@group(0) @binding(4) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> vtPairs: array<vec2<u32>>;   // (vertId, surfFaceId)
@group(0) @binding(6) var<storage, read> counters: array<u32>;        // [0]=vtCount, [1]=eeCount
@group(0) @binding(7) var<storage, read_write> gradU32: array<atomic<u32>>;

fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&gradU32[slot]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&gradU32[slot], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn atomic_add_vec3(vid: u32, g: vec3<f32>) {
  let base = vid * 4u;
  atomic_add_f32(base, g.x);
  atomic_add_f32(base + 1u, g.y);
  atomic_add_f32(base + 2u, g.z);
}

struct TriClosest {
  point: vec3<f32>,
  bary: vec3<f32>,
}

fn triangle_closest_point(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosest {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  if (areaSq > 0.0) {
    let v = dot(cross(p - a, ac), n) / areaSq;
    let w = dot(cross(ab, p - a), n) / areaSq;
    let u = 1.0 - v - w;
    if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
      return TriClosest(a + v * ab + w * ac, vec3<f32>(u, v, w));
    }
  }
  var bestPt = a;
  var bestBary = vec3<f32>(1.0, 0.0, 0.0);
  var bestDistSq = dot(p - a, p - a);

  // Edge AB
  {
    let l2 = dot(ab, ab);
    if (l2 > 0.0) {
      let t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
      let pt = a + t * ab;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(1.0 - t, t, 0.0); }
    }
  }
  // Edge BC
  {
    let bc = c - b;
    let l2 = dot(bc, bc);
    if (l2 > 0.0) {
      let t = clamp(dot(p - b, bc) / l2, 0.0, 1.0);
      let pt = b + t * bc;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(0.0, 1.0 - t, t); }
    }
  }
  // Edge CA
  {
    let ca = a - c;
    let l2 = dot(ca, ca);
    if (l2 > 0.0) {
      let t = clamp(dot(p - c, ca) / l2, 0.0, 1.0);
      let pt = c + t * ca;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestDistSq) { bestDistSq = d2; bestPt = pt; bestBary = vec3<f32>(t, 0.0, 1.0 - t); }
    }
  }
  return TriClosest(bestPt, bestBary);
}

fn friction_grad(rel: vec3<f32>, n: vec3<f32>, muLoad: f32, eps: f32) -> vec3<f32> {
  let tangent = rel - dot(rel, n) * n;
  let dist = length(tangent);
  if (dist <= 0.0 || muLoad <= 0.0) { return vec3<f32>(0.0); }
  var deriv = muLoad;
  if (dist < eps) {
    let ratio = dist / eps;
    deriv = muLoad * ratio * (2.0 - ratio);
  }
  let g = (deriv / dist) * tangent;
  return g - dot(g, n) * n;
}

@compute @workgroup_size(64)
fn cloth_vt_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[0], params.vtCap);
  let pairIdx = gid.x;
  if (pairIdx >= count || params.stiffness <= 0.0) { return; }

  let pair = vtPairs[pairIdx];
  let vId = pair.x;
  let fId = pair.y;
  let tri = surfFaces[fId];
  let t0 = tri.x;
  let t1 = tri.y;
  let t2 = tri.z;

  let p = candPin[vId].xyz;
  let a = candPin[t0].xyz;
  let b = candPin[t1].xyz;
  let c = candPin[t2].xyz;

  // Quick AABB reject
  let lo = min(a, min(b, c));
  let hi = max(a, max(b, c));
  let gapV = max(max(lo - p, p - hi), vec3<f32>(0.0));
  let r = params.radius;
  if (dot(gapV, gapV) >= r * r) { return; }

  let cl = triangle_closest_point(a, b, c, p);
  let sep = p - cl.point;
  let dist = length(sep);
  if (dist <= 1e-9 || dist >= r) { return; }

  let normal = sep / dist;
  let pen = r - dist;
  let load = params.stiffness * (pen / r) * pen;

  let w = vec4<f32>(1.0, -cl.bary.x, -cl.bary.y, -cl.bary.z);
  let rel = w.x * (p - posMass[vId].xyz)
          + w.y * (a - posMass[t0].xyz)
          + w.z * (b - posMass[t1].xyz)
          + w.w * (c - posMass[t2].xyz);

  let muF = min(vertProps[vId].z, vertProps[t0].z);
  let slipG = friction_grad(rel, normal, muF * load, params.frictionSmooth);
  let force = -load * normal + slipG;

  atomic_add_vec3(vId, w.x * force);
  atomic_add_vec3(t0, w.y * force);
  atomic_add_vec3(t1, w.z * force);
  atomic_add_vec3(t2, w.w * force);
}

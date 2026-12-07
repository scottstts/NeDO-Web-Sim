// Edge-Edge (EE) self & inter-body contact barrier + smoothed Coulomb friction gradients.
// Matches `zhojyu/nedo/nedo/energy/kernels.py::cloth_ee_gradient`.
// Dispatched via dispatchWorkgroupsIndirect from active EE pair count.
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
@group(0) @binding(3) var<storage, read> vertProps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> surfEdges: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> eePairs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> counters: array<u32>;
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

fn diff_prod(a: f32, b: f32, c: f32, d: f32) -> f32 {
  let cd = c * d;
  return fma(a, b, -cd) + fma(-c, d, cd);
}

fn closest_edge_edge(p: vec3<f32>, q: vec3<f32>, c: vec3<f32>, d: vec3<f32>, eps: f32) -> vec2<f32> {
  let u = q - p;
  let v = d - c;
  let r = p - c;
  let a = dot(u, u);
  let e = dot(v, v);
  let f = dot(v, r);
  let cDot = dot(u, r);
  let b = dot(u, v);

  var s = 0.0;
  var t = 0.0;
  if (a <= eps && e <= eps) {
    return vec2<f32>(0.0, 0.0);
  }
  if (a <= eps) {
    t = clamp(f / e, 0.0, 1.0);
    return vec2<f32>(0.0, t);
  }
  if (e <= eps) {
    s = clamp(-cDot / a, 0.0, 1.0);
    return vec2<f32>(s, 0.0);
  }

  let denom = diff_prod(a, e, b, b);
  if (denom > 0.0) {
    s = clamp(diff_prod(b, f, cDot, e) / denom, 0.0, 1.0);
  } else {
    s = 0.0;
  }
  t = (b * s + f) / e;
  if (t < 0.0) {
    t = 0.0;
    s = clamp(-cDot / a, 0.0, 1.0);
  } else if (t > 1.0) {
    t = 1.0;
    s = clamp((b - cDot) / a, 0.0, 1.0);
  }
  return vec2<f32>(s, t);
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
fn cloth_ee_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[1], params.eeCap);
  let pairIdx = gid.x;
  if (pairIdx >= count || params.stiffness <= 0.0) { return; }

  let pair = eePairs[pairIdx];
  let ea = surfEdges[pair.x];
  let eb = surfEdges[pair.y];
  let a0 = ea.x;
  let a1 = ea.y;
  let b0 = eb.x;
  let b1 = eb.y;

  let pa0 = candPin[a0].xyz;
  let pa1 = candPin[a1].xyz;
  let pb0 = candPin[b0].xyz;
  let pb1 = candPin[b1].xyz;

  // Quick AABB reject
  let lo0 = min(pa0, pa1);
  let hi0 = max(pa0, pa1);
  let lo1 = min(pb0, pb1);
  let hi1 = max(pb0, pb1);
  let gapV = max(max(lo0 - hi1, lo1 - hi0), vec3<f32>(0.0));
  let r = params.radius;
  if (dot(gapV, gapV) >= r * r) { return; }

  let st = closest_edge_edge(pa0, pa1, pb0, pb1, params.edgeEps);
  let sep = (pa0 + st.x * (pa1 - pa0)) - (pb0 + st.y * (pb1 - pb0));
  let dist = length(sep);
  if (dist <= 1e-9 || dist >= r) { return; }

  let normal = sep / dist;
  let pen = r - dist;
  let load = params.stiffness * (pen / r) * pen;

  let w = vec4<f32>(1.0 - st.x, st.x, st.y - 1.0, -st.y);
  let rel = w.x * (pa0 - posMass[a0].xyz)
          + w.y * (pa1 - posMass[a1].xyz)
          + w.z * (pb0 - posMass[b0].xyz)
          + w.w * (pb1 - posMass[b1].xyz);

  let muF = min(vertProps[a0].z, vertProps[b0].z);
  let slipG = friction_grad(rel, normal, muF * load, params.frictionSmooth);
  let force = -load * normal + slipG;

  atomic_add_vec3(a0, w.x * force);
  atomic_add_vec3(a1, w.y * force);
  atomic_add_vec3(b0, w.z * force);
  atomic_add_vec3(b1, w.w * force);
}

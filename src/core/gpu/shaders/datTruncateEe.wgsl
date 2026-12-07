// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Ported from `zhojyu/nedo/nedo/collision/{dat,separators}.py` (EE separating-plane DAT).
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct DatPairParams {
  gamma: f32,
  vtCap: u32,
  eeCap: u32,
  _pad: u32,
}

const SMALL_LEN_EPS: f32 = 1e-9;
const SEPARATION_EPS: f32 = 1e-6;
const FP32_EPS: f32 = 1.1920929e-7;
const ULP_FACTOR: f32 = 4.0;
const MARGIN_SCALE: f32 = 1.0638298;

@group(0) @binding(0) var<uniform> params: DatPairParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfEdges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> eePairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
@group(0) @binding(6) var<storage, read_write> fractionsU32: array<atomic<u32>>;

fn separation_eps(scale: f32) -> f32 {
  return max(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale);
}

fn vec3_max_abs(v: vec3<f32>) -> f32 {
  let a = abs(v);
  return max(a.x, max(a.y, a.z));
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
  if (a <= eps && e <= eps) { return vec2<f32>(0.0, 0.0); }
  if (a <= eps) { return vec2<f32>(0.0, clamp(f / e, 0.0, 1.0)); }
  if (e <= eps) { return vec2<f32>(clamp(-cDot / a, 0.0, 1.0), 0.0); }
  let denom = diff_prod(a, e, b, b);
  if (denom > 0.0) { s = clamp(diff_prod(b, f, cDot, e) / denom, 0.0, 1.0); }
  t = (b * s + f) / e;
  if (t < 0.0) { t = 0.0; s = clamp(-cDot / a, 0.0, 1.0); }
  else if (t > 1.0) { t = 1.0; s = clamp((b - cDot) / a, 0.0, 1.0); }
  return vec2<f32>(s, t);
}

fn closest_on_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  let d = b - a;
  let d2 = dot(d, d);
  if (d2 <= SMALL_LEN_EPS * SMALL_LEN_EPS) { return a; }
  if (dot(p - a, p - a) <= dot(p - b, p - b)) {
    return a + clamp(dot(p - a, d) / d2, 0.0, 1.0) * d;
  }
  return b - clamp(dot(p - b, -d) / d2, 0.0, 1.0) * d;
}

fn feature_cross(u: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
  let u2 = dot(u, u);
  let v2 = dot(v, v);
  if (u2 <= SMALL_LEN_EPS * SMALL_LEN_EPS || v2 <= SMALL_LEN_EPS * SMALL_LEN_EPS) {
    return vec3<f32>(0.0);
  }
  let cr = cross(u, v);
  let c2 = dot(cr, cr);
  if (c2 <= 1e-8 * u2 * v2) { return vec3<f32>(0.0); }
  return cr / sqrt(c2);
}

struct SepResult {
  valid: bool,
  n: vec3<f32>,
  support: vec3<f32>,
  gap: f32,
}

fn certify_ee(rawN: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> SepResult {
  let lenN = length(rawN);
  if (lenN <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), b0, 0.0); }
  let n = rawN / lenN;
  let posMin = min(dot(n, a0 - b0), dot(n, a1 - b0));
  var negMax = 0.0;
  var negSup = b0;
  let pb1 = dot(n, b1 - b0);
  if (pb1 > negMax) { negMax = pb1; negSup = b1; }
  let gap = posMin - negMax;
  return SepResult(gap > 0.0, n, negSup, gap);
}

fn certify_ee_unoriented(axis: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> SepResult {
  let r1 = certify_ee(axis, a0, a1, b0, b1);
  if (r1.valid) { return r1; }
  return certify_ee(-axis, a0, a1, b0, b1);
}

fn plane_truncation_t(v: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, d: vec3<f32>, gamma: f32, minDist: f32) -> f32 {
  let s0 = dot(n, v - d) - minDist;
  let s1 = s0 + dot(n, dv);
  if (s0 < 0.0) {
    if (s1 >= s0) { return 1.0; }
    return 0.0;
  }
  if (s1 >= 0.0) { return 1.0; }
  return clamp((s0 / (s0 - s1)) * gamma, 0.0, 1.0);
}

fn clip_vertex(vid: u32, pos: vec3<f32>, delta: vec3<f32>, n: vec3<f32>, plane: vec3<f32>, gamma: f32, eps: f32) {
  let t = plane_truncation_t(pos, delta, n, plane, gamma, eps);
  if (t < 1.0) {
    atomicMin(&fractionsU32[vid], bitcast<u32>(t));
  }
}

@compute @workgroup_size(64)
fn dat_ee_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[1], params.eeCap);
  let pairIdx = gid.x;
  if (pairIdx >= count) { return; }

  let pair = eePairs[pairIdx];
  let ea = surfEdges[pair.x];
  let eb = surfEdges[pair.y];
  let a0 = ea.x;
  let a1 = ea.y;
  let b0 = eb.x;
  let b1 = eb.y;

  let da0 = dispBuf[a0].xyz;
  let da1 = dispBuf[a1].xyz;
  let db0 = dispBuf[b0].xyz;
  let db1 = dispBuf[b1].xyz;
  if (dot(da0, da0) == 0.0 && dot(da1, da1) == 0.0 && dot(db0, db0) == 0.0 && dot(db1, db1) == 0.0) {
    return;
  }

  let pa0 = candPin[a0].xyz;
  let pa1 = candPin[a1].xyz;
  let pb0 = candPin[b0].xyz;
  let pb1 = candPin[b1].xyz;

  // Expanded AABB cull
  let lo0 = min(pa0, pa1);
  let hi0 = max(pa0, pa1);
  let sc0 = max(1.0, max(vec3_max_abs(lo0), vec3_max_abs(hi0)));
  let ex0 = max(hi0.x - lo0.x, max(hi0.y - lo0.y, hi0.z - lo0.z));
  let pad0 = (sqrt(max(dot(da0, da0), dot(da1, da1))) + 24.0 * separation_eps(sc0) + 0.01 * ex0) * MARGIN_SCALE + 1e-5 * sc0;

  let lo1 = min(pb0, pb1);
  let hi1 = max(pb0, pb1);
  let sc1 = max(1.0, max(vec3_max_abs(lo1), vec3_max_abs(hi1)));
  let ex1 = max(hi1.x - lo1.x, max(hi1.y - lo1.y, hi1.z - lo1.z));
  let pad1 = (sqrt(max(dot(db0, db0), dot(db1, db1))) + 24.0 * separation_eps(sc1) + 0.01 * ex1) * MARGIN_SCALE + 1e-5 * sc1;

  let sumPad = pad0 + pad1;
  if (hi0.x + sumPad < lo1.x || hi1.x + sumPad < lo0.x ||
      hi0.y + sumPad < lo1.y || hi1.y + sumPad < lo0.y ||
      hi0.z + sumPad < lo1.z || hi1.z + sumPad < lo0.z) {
    return;
  }

  let pairScale = max(1.0, max(max(vec3_max_abs(pa0), vec3_max_abs(pa1)), max(vec3_max_abs(pb0), vec3_max_abs(pb1))));
  let eps = separation_eps(pairScale);

  let da = pa1 - pa0;
  let db = pb1 - pb0;
  let st = closest_edge_edge(pa0, pa1, pb0, pb1, SMALL_LEN_EPS * SMALL_LEN_EPS);
  let axis0 = (pa0 + st.x * da) - (pb0 + st.y * db);
  var best = certify_ee_unoriented(axis0, pa0, pa1, pb0, pb1);
  if (!best.valid) { best.gap = 0.0; }

  if (!best.valid || best.gap < 2.0 * eps) {
    let da2 = dot(da, da);
    let db2 = dot(db, db);
    let crossAxis = feature_cross(db, da);
    for (var k = 1u; k < 8u; k = k + 1u) {
      var axis = crossAxis;
      if (k == 2u) { axis = pa0 - closest_on_segment(pa0, pb0, pb1); }
      else if (k == 3u) { axis = pa1 - closest_on_segment(pa1, pb0, pb1); }
      else if (k == 4u) { axis = closest_on_segment(pb0, pa0, pa1) - pb0; }
      else if (k == 5u) { axis = closest_on_segment(pb1, pa0, pa1) - pb1; }
      else if (k == 6u) {
        axis = select(vec3<f32>(0.0), axis0 - (dot(axis0, da) / da2) * da, da2 > SMALL_LEN_EPS * SMALL_LEN_EPS);
      } else if (k == 7u) {
        axis = select(vec3<f32>(0.0), axis0 - (dot(axis0, db) / db2) * db, db2 > SMALL_LEN_EPS * SMALL_LEN_EPS);
      }
      let cand = certify_ee_unoriented(axis, pa0, pa1, pb0, pb1);
      if (cand.valid && cand.gap > best.gap) { best = cand; }
    }
  }

  if (!best.valid || best.gap <= 0.0) { return; }

  let aApp = max(0.0, max(-dot(best.n, da0), -dot(best.n, da1)));
  let bApp = max(0.0, max(dot(best.n, db0), dot(best.n, db1)));
  var ratio = 0.5;
  if (best.gap >= 2.0 * eps) {
    let total = aApp + bApp;
    if (total > 0.0) { ratio = bApp / total; }
    let loR = max(0.05, eps / best.gap);
    ratio = clamp(ratio, loR, 1.0 - loR);
  }
  let plane = best.support + (ratio * best.gap) * best.n;

  clip_vertex(a0, pa0, da0, best.n, plane, params.gamma, eps);
  clip_vertex(a1, pa1, da1, best.n, plane, params.gamma, eps);
  clip_vertex(b0, pb0, db0, -best.n, plane, params.gamma, eps);
  clip_vertex(b1, pb1, db1, -best.n, plane, params.gamma, eps);
}

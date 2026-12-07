// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Ported from `zhojyu/nedo/nedo/collision/{dat,separators}.py` (VT separating-plane DAT).
// Uses monotonic IEEE-754 non-negative float bitcast for 1-instruction lock-free atomicMin!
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
const MARGIN_SCALE: f32 = 1.0638298; // 1.0 / 0.94

@group(0) @binding(0) var<uniform> params: DatPairParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vtPairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
@group(0) @binding(6) var<storage, read_write> fractionsU32: array<atomic<u32>>;

fn separation_eps(scale: f32) -> f32 {
  return max(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale);
}

fn vec3_max_abs(v: vec3<f32>) -> f32 {
  let a = abs(v);
  return max(a.x, max(a.y, a.z));
}

fn triangle_closest(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  if (areaSq > 0.0) {
    let v = dot(cross(p - a, ac), n) / areaSq;
    let w = dot(cross(ab, p - a), n) / areaSq;
    if (v >= 0.0 && w >= 0.0 && (1.0 - v - w) >= 0.0) {
      return a + v * ab + w * ac;
    }
  }
  var best = a;
  var bestD2 = dot(p - a, p - a);
  {
    let l2 = dot(ab, ab);
    if (l2 > 0.0) {
      let pt = a + clamp(dot(p - a, ab) / l2, 0.0, 1.0) * ab;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; best = pt; }
    }
  }
  {
    let bc = c - b;
    let l2 = dot(bc, bc);
    if (l2 > 0.0) {
      let pt = b + clamp(dot(p - b, bc) / l2, 0.0, 1.0) * bc;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; best = pt; }
    }
  }
  {
    let ca = a - c;
    let l2 = dot(ca, ca);
    if (l2 > 0.0) {
      let pt = c + clamp(dot(p - c, ca) / l2, 0.0, 1.0) * ca;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; best = pt; }
    }
  }
  return best;
}

struct SepResult {
  valid: bool,
  n: vec3<f32>,
  support: vec3<f32>,
  gap: f32,
}

fn certify_vt(rawN: vec3<f32>, v: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> SepResult {
  let lenN = length(rawN);
  if (lenN <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), a, 0.0); }
  let n = rawN / lenN;
  let pv = dot(n, v - a);
  var negMax = 0.0;
  var negSup = a;
  let pb = dot(n, b - a);
  if (pb > negMax) { negMax = pb; negSup = b; }
  let pc = dot(n, c - a);
  if (pc > negMax) { negMax = pc; negSup = c; }
  let gap = pv - negMax;
  return SepResult(gap > 0.0, n, negSup, gap);
}

fn certify_vt_unoriented(axis: vec3<f32>, v: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> SepResult {
  let r1 = certify_vt(axis, v, a, b, c);
  if (r1.valid) { return r1; }
  return certify_vt(-axis, v, a, b, c);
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
fn dat_vt_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[0], params.vtCap);
  let pairIdx = gid.x;
  if (pairIdx >= count) { return; }

  let pair = vtPairs[pairIdx];
  let v = pair.x;
  let f = pair.y;
  let tri = surfFaces[f];
  let t0 = tri.x;
  let t1 = tri.y;
  let t2 = tri.z;

  let dv = dispBuf[v].xyz;
  let dt0 = dispBuf[t0].xyz;
  let dt1 = dispBuf[t1].xyz;
  let dt2 = dispBuf[t2].xyz;
  if (dot(dv, dv) == 0.0 && dot(dt0, dt0) == 0.0 && dot(dt1, dt1) == 0.0 && dot(dt2, dt2) == 0.0) {
    return;
  }

  let pv = candPin[v].xyz;
  let p0 = candPin[t0].xyz;
  let p1 = candPin[t1].xyz;
  let p2 = candPin[t2].xyz;

  // Conservative expanded AABB cull matching upstream dat.py::_expand_box
  let scaleV = max(1.0, vec3_max_abs(pv));
  let padV = (length(dv) + 24.0 * separation_eps(scaleV)) * MARGIN_SCALE + 1e-5 * scaleV;

  let tLo = min(p0, min(p1, p2));
  let tHi = max(p0, max(p1, p2));
  let scaleT = max(1.0, max(vec3_max_abs(tLo), vec3_max_abs(tHi)));
  let extT = max(tHi.x - tLo.x, max(tHi.y - tLo.y, tHi.z - tLo.z));
  let motT = sqrt(max(dot(dt0, dt0), max(dot(dt1, dt1), dot(dt2, dt2))));
  let padT = (motT + 24.0 * separation_eps(scaleT) + 0.01 * extT) * MARGIN_SCALE + 1e-5 * scaleT;

  let sumPad = padV + padT;
  if (pv.x + sumPad < tLo.x || tHi.x + sumPad < pv.x ||
      pv.y + sumPad < tLo.y || tHi.y + sumPad < pv.y ||
      pv.z + sumPad < tLo.z || tHi.z + sumPad < pv.z) {
    return;
  }

  let pairScale = max(1.0, max(max(vec3_max_abs(pv), vec3_max_abs(p0)), max(vec3_max_abs(p1), vec3_max_abs(p2))));
  let eps = separation_eps(pairScale);

  let closest = triangle_closest(p0, p1, p2, pv);
  var best = certify_vt_unoriented(pv - closest, pv, p0, p1, p2);
  if (!best.valid) {
    best.gap = 0.0;
  }
  if (!best.valid || best.gap < 2.0 * eps) {
    let faceN = feature_cross(p1 - p0, p2 - p0);
    for (var k = 0u; k < 4u; k = k + 1u) {
      var axis = faceN;
      if (k == 1u) { axis = cross(faceN, p1 - p0); }
      else if (k == 2u) { axis = cross(faceN, p2 - p0); }
      else if (k == 3u) { axis = cross(faceN, p2 - p1); }
      let cand = certify_vt_unoriented(axis, pv, p0, p1, p2);
      if (cand.valid && cand.gap > best.gap) {
        best = cand;
      }
    }
  }

  if (!best.valid || best.gap <= 0.0) { return; }

  let vApp = max(-dot(best.n, dv), 0.0);
  let tApp = max(0.0, max(dot(best.n, dt0), max(dot(best.n, dt1), dot(best.n, dt2))));
  var ratio = 0.5;
  if (best.gap >= 2.0 * eps) {
    let total = vApp + tApp;
    if (total > 0.0) { ratio = tApp / total; }
    let loR = max(0.05, eps / best.gap);
    ratio = clamp(ratio, loR, 1.0 - loR);
  }
  let plane = best.support + (ratio * best.gap) * best.n;

  clip_vertex(v, pv, dv, best.n, plane, params.gamma, eps);
  clip_vertex(t0, p0, dt0, -best.n, plane, params.gamma, eps);
  clip_vertex(t1, p1, dt1, -best.n, plane, params.gamma, eps);
  clip_vertex(t2, p2, dt2, -best.n, plane, params.gamma, eps);
}

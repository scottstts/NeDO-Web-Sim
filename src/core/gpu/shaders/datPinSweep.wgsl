// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Swept moving-pinned-vertex vs free-cloth DAT pass (mirrors datRef.ts moving-pin sweep).
// Moving pinned vertices are kinematic Dirichlet BCs (frac = 1.0) and cannot truncate behind
// a static separating plane; this pass carries adjacent free cloth ahead of their swept path
// using order-independent monotonic IEEE-754 atomicMax (posMax - negMax) so animated collars,
// cuffs, and pinned panels never pierce free cloth layers.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct DatPinSweepParams {
  gamma: f32,
  vtCap: u32,
  eeCap: u32,
  numVerts: u32,
  pinMaxStep: f32,
  freeMaxStep: f32,
  _pad0: u32,
  _pad1: u32,
}

const SMALL_LEN_EPS: f32 = 1e-9;
const SEPARATION_EPS: f32 = 1e-6;
const FP32_EPS: f32 = 1.1920929e-7;
const ULP_FACTOR: f32 = 4.0;
const AABB_SLACK: f32 = 5e-4;

@group(0) @binding(0) var<uniform> params: DatPinSweepParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> primsU32: array<u32>; // surfFaces (4 u32/face) or surfEdges (2 u32/edge)
@group(0) @binding(4) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
@group(0) @binding(6) var<storage, read_write> pinDatCorr: array<atomic<u32>>; // 6 u32/vert: [posX,posY,posZ,negX,negY,negZ]
@group(0) @binding(7) var<storage, read_write> proposed: array<vec4<f32>>;

fn separation_eps(scale: f32) -> f32 {
  return max(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale);
}

fn vec3_max_abs(v: vec3<f32>) -> f32 {
  let a = abs(v);
  return max(a.x, max(a.y, a.z));
}

fn cap_disp(d: vec3<f32>, maxLen: f32) -> vec3<f32> {
  if (maxLen > 0.0) {
    let l2 = dot(d, d);
    if (l2 > maxLen * maxLen) {
      return d * (maxLen / sqrt(l2));
    }
  }
  return d;
}

fn accum_push(vid: u32, n: vec3<f32>, need: f32) {
  if (!(need > 0.0)) { return; }
  let p = n * need;
  let base = vid * 6u;
  if (p.x > 0.0) { atomicMax(&pinDatCorr[base + 0u], bitcast<u32>(p.x)); }
  else if (p.x < 0.0) { atomicMax(&pinDatCorr[base + 3u], bitcast<u32>(-p.x)); }
  if (p.y > 0.0) { atomicMax(&pinDatCorr[base + 1u], bitcast<u32>(p.y)); }
  else if (p.y < 0.0) { atomicMax(&pinDatCorr[base + 4u], bitcast<u32>(-p.y)); }
  if (p.z > 0.0) { atomicMax(&pinDatCorr[base + 2u], bitcast<u32>(p.z)); }
  else if (p.z < 0.0) { atomicMax(&pinDatCorr[base + 5u], bitcast<u32>(-p.z)); }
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

struct SepResult {
  valid: bool,
  n: vec3<f32>,
  gap: f32,
}

fn certify_vt(rawN: vec3<f32>, v: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> SepResult {
  let lenN = length(rawN);
  if (lenN <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), 0.0); }
  let n = rawN / lenN;
  let pv = dot(n, v - a);
  let negMax = max(0.0, max(dot(n, b - a), dot(n, c - a)));
  let gap = pv - negMax;
  return SepResult(gap > 0.0, n, gap);
}

fn certify_vt_unoriented(axis: vec3<f32>, v: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> SepResult {
  let r1 = certify_vt(axis, v, a, b, c);
  if (r1.valid) { return r1; }
  return certify_vt(-axis, v, a, b, c);
}

fn certify_ee(rawN: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> SepResult {
  let lenN = length(rawN);
  if (lenN <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), 0.0); }
  let n = rawN / lenN;
  let posMin = min(dot(n, a0 - b0), dot(n, a1 - b0));
  let negMax = max(0.0, dot(n, b1 - b0));
  let gap = posMin - negMax;
  return SepResult(gap > 0.0, n, gap);
}

fn certify_ee_unoriented(axis: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> SepResult {
  let r1 = certify_ee(axis, a0, a1, b0, b1);
  if (r1.valid) { return r1; }
  return certify_ee(-axis, a0, a1, b0, b1);
}

@compute @workgroup_size(64)
fn dat_pin_sweep_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[0], params.vtCap);
  let pairIdx = gid.x;
  if (pairIdx >= count) { return; }

  let pair = pairs[pairIdx];
  let v = pair.x;
  let f = pair.y;
  let t0 = primsU32[f * 4u];
  let t1 = primsU32[f * 4u + 1u];
  let t2 = primsU32[f * 4u + 2u];

  let cv = candPin[v];
  let c0 = candPin[t0];
  let c1 = candPin[t1];
  let c2 = candPin[t2];
  let vPin = (bitcast<u32>(cv.w) & 1u) != 0u;
  let p0Pin = (bitcast<u32>(c0.w) & 1u) != 0u;
  let p1Pin = (bitcast<u32>(c1.w) & 1u) != 0u;
  let p2Pin = (bitcast<u32>(c2.w) & 1u) != 0u;

  let dv4 = dispBuf[v];
  let dt04 = dispBuf[t0];
  let dt14 = dispBuf[t1];
  let dt24 = dispBuf[t2];
  let vDrv = vPin || (dv4.w > 0.5);
  let p0Drv = p0Pin || (dt04.w > 0.5);
  let p1Drv = p1Pin || (dt14.w > 0.5);
  let p2Drv = p2Pin || (dt24.w > 0.5);
  if (vDrv && p0Drv && p1Drv && p2Drv) { return; }

  let dv = dv4.xyz;
  let dt0 = dt04.xyz;
  let dt1 = dt14.xyz;
  let dt2 = dt24.xyz;
  let anyDrvOnV = vDrv && dot(dv, dv) > 0.0;
  let anyDrvOnT = (p0Drv && dot(dt0, dt0) > 0.0) || (p1Drv && dot(dt1, dt1) > 0.0) || (p2Drv && dot(dt2, dt2) > 0.0);
  if (!anyDrvOnV && !anyDrvOnT) { return; }

  let pv = cv.xyz;
  let p0 = c0.xyz;
  let p1 = c1.xyz;
  let p2 = c2.xyz;

  let ev = cap_disp(dv, select(params.freeMaxStep, params.pinMaxStep, vPin));
  let et0 = cap_disp(dt0, select(params.freeMaxStep, params.pinMaxStep, p0Pin));
  let et1 = cap_disp(dt1, select(params.freeMaxStep, params.pinMaxStep, p1Pin));
  let et2 = cap_disp(dt2, select(params.freeMaxStep, params.pinMaxStep, p2Pin));

  let vLo = min(pv, pv + ev);
  let vHi = max(pv, pv + ev);
  let tLo = min(min(p0, min(p1, p2)), min(p0 + et0, min(p1 + et1, p2 + et2)));
  let tHi = max(max(p0, max(p1, p2)), max(p0 + et0, max(p1 + et1, p2 + et2)));
  if (vHi.x + AABB_SLACK < tLo.x || tHi.x + AABB_SLACK < vLo.x ||
      vHi.y + AABB_SLACK < tLo.y || tHi.y + AABB_SLACK < vLo.y ||
      vHi.z + AABB_SLACK < tLo.z || tHi.z + AABB_SLACK < vLo.z) {
    return;
  }

  let pairScale = max(1.0, max(max(vec3_max_abs(pv), vec3_max_abs(p0)), max(vec3_max_abs(p1), vec3_max_abs(p2))));
  let eps = separation_eps(pairScale);

  let closest = triangle_closest(p0, p1, p2, pv);
  var best = certify_vt_unoriented(pv - closest, pv, p0, p1, p2);
  if (!best.valid) { best.gap = 0.0; }
  if (!best.valid || best.gap < 2.0 * eps) {
    let faceN = feature_cross(p1 - p0, p2 - p0);
    for (var k = 0u; k < 4u; k = k + 1u) {
      var axis = faceN;
      if (k == 1u) { axis = cross(faceN, p1 - p0); }
      else if (k == 2u) { axis = cross(faceN, p2 - p0); }
      else if (k == 3u) { axis = cross(faceN, p2 - p1); }
      let cand = certify_vt_unoriented(axis, pv, p0, p1, p2);
      if (cand.valid && cand.gap > best.gap) { best = cand; }
    }
  }
  if (!best.valid || best.gap <= 0.0) { return; }

  let margin = max(2.0 * eps, min(best.gap * (1.0 - params.gamma), 2e-4));
  let n = best.n;

  if (anyDrvOnV && (!p0Drv || !p1Drv || !p2Drv)) {
    if (dot(n, ev) < 0.0) {
      let vNextProj = dot(n, pv + ev);
      if (!p0Drv) { accum_push(t0, -n, dot(n, p0 + et0) - (vNextProj - margin)); }
      if (!p1Drv) { accum_push(t1, -n, dot(n, p1 + et1) - (vNextProj - margin)); }
      if (!p2Drv) { accum_push(t2, -n, dot(n, p2 + et2) - (vNextProj - margin)); }
    }
  }
  if (!vDrv && anyDrvOnT) {
    var drvMaxProj = -1e30;
    var approaching = false;
    if (p0Drv) {
      if (dot(n, et0) > 0.0) { approaching = true; }
      drvMaxProj = max(drvMaxProj, dot(n, p0 + et0));
    }
    if (p1Drv) {
      if (dot(n, et1) > 0.0) { approaching = true; }
      drvMaxProj = max(drvMaxProj, dot(n, p1 + et1));
    }
    if (p2Drv) {
      if (dot(n, et2) > 0.0) { approaching = true; }
      drvMaxProj = max(drvMaxProj, dot(n, p2 + et2));
    }
    if (approaching) {
      accum_push(v, n, (drvMaxProj + margin) - dot(n, pv + ev));
    }
  }
}

@compute @workgroup_size(64)
fn dat_pin_sweep_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(counters[1], params.eeCap);
  let pairIdx = gid.x;
  if (pairIdx >= count) { return; }

  let pair = pairs[pairIdx];
  let a0 = primsU32[pair.x * 2u];
  let a1 = primsU32[pair.x * 2u + 1u];
  let b0 = primsU32[pair.y * 2u];
  let b1 = primsU32[pair.y * 2u + 1u];

  let ca0 = candPin[a0];
  let ca1 = candPin[a1];
  let cb0 = candPin[b0];
  let cb1 = candPin[b1];
  let a0Pin = (bitcast<u32>(ca0.w) & 1u) != 0u;
  let a1Pin = (bitcast<u32>(ca1.w) & 1u) != 0u;
  let b0Pin = (bitcast<u32>(cb0.w) & 1u) != 0u;
  let b1Pin = (bitcast<u32>(cb1.w) & 1u) != 0u;

  let da04 = dispBuf[a0];
  let da14 = dispBuf[a1];
  let db04 = dispBuf[b0];
  let db14 = dispBuf[b1];
  let a0Drv = a0Pin || (da04.w > 0.5);
  let a1Drv = a1Pin || (da14.w > 0.5);
  let b0Drv = b0Pin || (db04.w > 0.5);
  let b1Drv = b1Pin || (db14.w > 0.5);
  if (a0Drv && a1Drv && b0Drv && b1Drv) { return; }

  let da0 = da04.xyz;
  let da1 = da14.xyz;
  let db0 = db04.xyz;
  let db1 = db14.xyz;
  let anyDrvOnA = (a0Drv && dot(da0, da0) > 0.0) || (a1Drv && dot(da1, da1) > 0.0);
  let anyDrvOnB = (b0Drv && dot(db0, db0) > 0.0) || (b1Drv && dot(db1, db1) > 0.0);
  if (!anyDrvOnA && !anyDrvOnB) { return; }

  let pa0 = ca0.xyz;
  let pa1 = ca1.xyz;
  let pb0 = cb0.xyz;
  let pb1 = cb1.xyz;

  let ea0 = cap_disp(da0, select(params.freeMaxStep, params.pinMaxStep, a0Pin));
  let ea1 = cap_disp(da1, select(params.freeMaxStep, params.pinMaxStep, a1Pin));
  let eb0 = cap_disp(db0, select(params.freeMaxStep, params.pinMaxStep, b0Pin));
  let eb1 = cap_disp(db1, select(params.freeMaxStep, params.pinMaxStep, b1Pin));

  let aLo = min(min(pa0, pa1), min(pa0 + ea0, pa1 + ea1));
  let aHi = max(max(pa0, pa1), max(pa0 + ea0, pa1 + ea1));
  let bLo = min(min(pb0, pb1), min(pb0 + eb0, pb1 + eb1));
  let bHi = max(max(pb0, pb1), max(pb0 + eb0, pb1 + eb1));
  if (aHi.x + AABB_SLACK < bLo.x || bHi.x + AABB_SLACK < aLo.x ||
      aHi.y + AABB_SLACK < bLo.y || bHi.y + AABB_SLACK < aLo.y ||
      aHi.z + AABB_SLACK < bLo.z || bHi.z + AABB_SLACK < aLo.z) {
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

  let margin = max(2.0 * eps, min(best.gap * (1.0 - params.gamma), 2e-4));
  let n = best.n;

  if (anyDrvOnA && (!b0Drv || !b1Drv)) {
    var aMinProj = 1e30;
    var approaching = false;
    if (a0Drv) {
      if (dot(n, ea0) < 0.0) { approaching = true; }
      aMinProj = min(aMinProj, dot(n, pa0 + ea0));
    }
    if (a1Drv) {
      if (dot(n, ea1) < 0.0) { approaching = true; }
      aMinProj = min(aMinProj, dot(n, pa1 + ea1));
    }
    if (approaching) {
      if (!b0Drv) { accum_push(b0, -n, dot(n, pb0 + eb0) - (aMinProj - margin)); }
      if (!b1Drv) { accum_push(b1, -n, dot(n, pb1 + eb1) - (aMinProj - margin)); }
    }
  }
  if (anyDrvOnB && (!a0Drv || !a1Drv)) {
    var bMaxProj = -1e30;
    var approaching = false;
    if (b0Drv) {
      if (dot(n, eb0) > 0.0) { approaching = true; }
      bMaxProj = max(bMaxProj, dot(n, pb0 + eb0));
    }
    if (b1Drv) {
      if (dot(n, eb1) > 0.0) { approaching = true; }
      bMaxProj = max(bMaxProj, dot(n, pb1 + eb1));
    }
    if (approaching) {
      if (!a0Drv) { accum_push(a0, n, (bMaxProj + margin) - dot(n, pa0 + ea0)); }
      if (!a1Drv) { accum_push(a1, n, (bMaxProj + margin) - dot(n, pa1 + ea1)); }
    }
  }
}

@compute @workgroup_size(64)
fn dat_pin_sweep_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let base = i * 6u;
  let px = bitcast<f32>(atomicExchange(&pinDatCorr[base + 0u], 0u));
  let py = bitcast<f32>(atomicExchange(&pinDatCorr[base + 1u], 0u));
  let pz = bitcast<f32>(atomicExchange(&pinDatCorr[base + 2u], 0u));
  let nx = bitcast<f32>(atomicExchange(&pinDatCorr[base + 3u], 0u));
  let ny = bitcast<f32>(atomicExchange(&pinDatCorr[base + 4u], 0u));
  let nz = bitcast<f32>(atomicExchange(&pinDatCorr[base + 5u], 0u));

  let push = vec3<f32>(px - nx, py - ny, pz - nz);
  if (push.x == 0.0 && push.y == 0.0 && push.z == 0.0) { return; }

  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  let curDisp = dispBuf[i];
  if ((flags & 0x8001u) != 0u || curDisp.w > 0.5) { return; }

  let nextDisp = curDisp.xyz + push;
  dispBuf[i] = vec4<f32>(nextDisp, 0.0);
  proposed[i] = vec4<f32>(cur.xyz + nextDisp, 0.0);
}

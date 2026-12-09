// Exact WGSL narrowphase for all 6 rigid primitive pairs ({sphere, box, capsule})
// plus rigid-vs-analytic ({sphere, capsule, box, cylinder}) colliders.
// Mirrors `src/core/cpu/rigidContacts.ts` 1:1.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).
// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
// SPDX-License-Identifier: Apache-2.0

struct RigidNarrowphaseParams {
  pairCap: u32,
  contactCap: u32,
  queryGap: f32,
  _p0: f32,
}

struct AnalyticCollider {
  info: vec4<f32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  prevP0: vec4<f32>,
  prevP1: vec4<f32>,
  quat: vec4<f32>,
  prevQuat: vec4<f32>,
}

struct RawContact {
  p0W: vec3<f32>,
  p1W: vec3<f32>,
  normal: vec3<f32>,
}

struct RawList {
  count: u32,
  items: array<RawContact, 4>,
}

@group(0) @binding(0) var<uniform> np: RigidNarrowphaseParams;
@group(0) @binding(1) var<storage, read> shapeWorld: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodyPose: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(4) var<storage, read> candidatePairs: array<vec2<u32>>;
// Output: 6 vec4<f32> per contact (96 bytes)
@group(0) @binding(5) var<storage, read_write> rigidContacts: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> rigidContactMeta: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> rigidIndirectArgs: array<u32>;

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v - q.w * t + cross(q.xyz, t);
}

fn transform_pt(pos: vec3<f32>, rot: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
  return pos + quat_rot(rot, p);
}

fn inv_transform_pt(pos: vec3<f32>, rot: vec4<f32>, pW: vec3<f32>) -> vec3<f32> {
  return quat_rot_inv(rot, pW - pos);
}

fn normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let l = length(v);
  if (l > 1e-7) { return v / l; }
  return fallback;
}

fn any_perp(u: vec3<f32>) -> vec3<f32> {
  let refV = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u.x) < 0.8);
  return normalize_or(cross(u, refV), vec3<f32>(0.0, 1.0, 0.0));
}

fn quat_from_to_unit_y(dir: vec3<f32>) -> vec4<f32> {
  let d = dir.y;
  if (d > 1.0 - 1e-6) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  if (d < -1.0 + 1e-6) { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
  let q = vec4<f32>(dir.z, 0.0, -dir.x, 1.0 + d);
  return q / length(q);
}

fn vec3_get(v: vec3<f32>, idx: u32) -> f32 {
  if (idx == 0u) { return v.x; }
  if (idx == 1u) { return v.y; }
  return v.z;
}

fn vec3_set(v: vec3<f32>, idx: u32, val: f32) -> vec3<f32> {
  var r = v;
  if (idx == 0u) { r.x = val; }
  else if (idx == 1u) { r.y = val; }
  else { r.z = val; }
  return r;
}

fn push_raw(list: ptr<function, RawList>, p0W: vec3<f32>, p1W: vec3<f32>, n: vec3<f32>) {
  let idx = (*list).count;
  if (idx < 4u) {
    (*list).items[idx] = RawContact(p0W, p1W, n);
    (*list).count = idx + 1u;
  }
}

struct SegSegResult {
  c1: vec3<f32>,
  c2: vec3<f32>,
}

fn closest_pts_segments(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> SegSegResult {
  let d1 = q1 - p1;
  let d2 = q2 - p2;
  let r = p1 - p2;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  let eps = 1e-12;

  var s = 0.0;
  var t = 0.0;
  if (a <= eps && e <= eps) {
    return SegSegResult(p1, p2);
  }
  if (a <= eps) {
    s = 0.0;
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= eps) {
      t = 0.0;
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let denom = a * e - b * b;
      if (denom > 1e-12) {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
      } else {
        s = 0.0;
      }
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  return SegSegResult(p1 + d1 * s, p2 + d2 * t);
}

struct SegAabbResult {
  t: f32,
  segPt: vec3<f32>,
  boxPt: vec3<f32>,
  distSq: f32,
}

fn closest_pt_seg_aabb(a: vec3<f32>, b: vec3<f32>, h: vec3<f32>) -> SegAabbResult {
  let d = b - a;
  var breaks: array<f32, 8>;
  var nBreaks = 2u;
  breaks[0] = 0.0;
  breaks[1] = 1.0;

  for (var k = 0u; k < 3u; k = k + 1u) {
    let dk = vec3_get(d, k);
    if (abs(dk) > 1e-12) {
      let ak = vec3_get(a, k);
      let hk = vec3_get(h, k);
      let tLo = (-hk - ak) / dk;
      if (tLo > 0.0 && tLo < 1.0) {
        breaks[nBreaks] = tLo;
        nBreaks = nBreaks + 1u;
      }
      let tHi = (hk - ak) / dk;
      if (tHi > 0.0 && tHi < 1.0) {
        breaks[nBreaks] = tHi;
        nBreaks = nBreaks + 1u;
      }
    }
  }
  // Insertion sort (nBreaks <= 8)
  for (var i = 1u; i < nBreaks; i = i + 1u) {
    let key = breaks[i];
    var j = i;
    while (j > 0u && breaks[j - 1u] > key) {
      breaks[j] = breaks[j - 1u];
      j = j - 1u;
    }
    breaks[j] = key;
  }

  var bestT = 0.0;
  var bestD2 = 1e30;

  // Test endpoints
  for (var e = 0u; e < 2u; e = e + 1u) {
    let tc = f32(e);
    let p = a + d * tc;
    let c = clamp(p, -h, h);
    let diff = p - c;
    let d2 = dot(diff, diff);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestT = tc;
    }
  }

  // Test exact quadratic minimum on each interval
  for (var i = 0u; i + 1u < nBreaks; i = i + 1u) {
    let t0 = breaks[i];
    let t1 = breaks[i + 1u];
    if (t1 - t0 <= 1e-12) { continue; }
    let tMid = 0.5 * (t0 + t1);
    var alpha = 0.0;
    var beta = 0.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
      let ak = vec3_get(a, k);
      let dk = vec3_get(d, k);
      let hk = vec3_get(h, k);
      let pm = ak + dk * tMid;
      if (pm < -hk) {
        alpha = alpha + dk * dk;
        beta = beta + dk * (ak + hk);
      } else if (pm > hk) {
        alpha = alpha + dk * dk;
        beta = beta + dk * (ak - hk);
      }
    }
    let tc = select(tMid, clamp(-beta / alpha, t0, t1), alpha > 1e-14);
    let p = a + d * tc;
    let c = clamp(p, -h, h);
    let diff = p - c;
    let d2 = dot(diff, diff);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestT = tc;
    }
  }

  let segPt = a + d * bestT;
  let boxPt = clamp(segPt, -h, h);
  return SegAabbResult(bestT, segPt, boxPt, bestD2);
}

struct Clip2DResult {
  ok: bool,
  t0: f32,
  t1: f32,
}

fn clip_seg_2d(u0: f32, v0: f32, du: f32, dv: f32, hu: f32, hv: f32) -> Clip2DResult {
  var t0 = 0.0;
  var t1 = 1.0;
  var ps = array<f32, 4>(-du, du, -dv, dv);
  var qs = array<f32, 4>(u0 + hu, hu - u0, v0 + hv, hv - v0);
  for (var i = 0u; i < 4u; i = i + 1u) {
    let p = ps[i];
    let q = qs[i];
    if (abs(p) < 1e-12) {
      if (q < 0.0) { return Clip2DResult(false, 0.0, 0.0); }
    } else {
      let r = q / p;
      if (p < 0.0) {
        if (r > t1) { return Clip2DResult(false, 0.0, 0.0); }
        if (r > t0) { t0 = r; }
      } else {
        if (r < t0) { return Clip2DResult(false, 0.0, 0.0); }
        if (r < t1) { t1 = r; }
      }
    }
  }
  return Clip2DResult(t0 <= t1, t0, t1);
}

fn narrow_sphere_sphere(
  pos0: vec3<f32>, r0: f32,
  pos1: vec3<f32>, r1: f32,
  pad: f32,
  out: ptr<function, RawList>,
) {
  let diff = pos1 - pos0;
  let dist = length(diff);
  if (dist > r0 + r1 + pad) { return; }
  let n = normalize_or(diff, vec3<f32>(0.0, 1.0, 0.0));
  push_raw(out, pos0, pos1, n);
}

fn narrow_sphere_capsule(
  posSph: vec3<f32>, rSph: f32,
  posCap: vec3<f32>, rotCap: vec4<f32>, rCap: f32, hhCap: f32,
  pad: f32,
  flip: bool,
  out: ptr<function, RawList>,
) {
  let axis = quat_rot(rotCap, vec3<f32>(0.0, 1.0, 0.0));
  let proj = clamp(dot(posSph - posCap, axis), -hhCap, hhCap);
  let pCap = posCap + axis * proj;
  let diff = pCap - posSph;
  let dist = length(diff);
  if (dist > rSph + rCap + pad) { return; }
  let nSphToCap = normalize_or(diff, any_perp(axis));
  if (flip) {
    push_raw(out, pCap, posSph, -nSphToCap);
  } else {
    push_raw(out, posSph, pCap, nSphToCap);
  }
}

fn narrow_sphere_box(
  posSph: vec3<f32>, rSph: f32,
  posBox: vec3<f32>, rotBox: vec4<f32>, hBox: vec3<f32>,
  pad: f32,
  flip: bool,
  out: ptr<function, RawList>,
) {
  let local = inv_transform_pt(posBox, rotBox, posSph);
  let clamped = clamp(local, -hBox, hBox);
  let diff = local - clamped;
  let distSq = dot(diff, diff);
  var pBoxL: vec3<f32>;
  var nBoxToSphL: vec3<f32>;

  if (distSq > 1e-14) {
    let dist = sqrt(distSq);
    if (dist > rSph + pad) { return; }
    pBoxL = clamped;
    nBoxToSphL = diff / dist;
  } else {
    var bestAxis = 0u;
    var bestPen = hBox.x - abs(local.x);
    let penY = hBox.y - abs(local.y);
    if (penY < bestPen) { bestPen = penY; bestAxis = 1u; }
    let penZ = hBox.z - abs(local.z);
    if (penZ < bestPen) { bestPen = penZ; bestAxis = 2u; }
    let signVal = select(-1.0, 1.0, vec3_get(local, bestAxis) >= 0.0);
    pBoxL = vec3_set(local, bestAxis, signVal * vec3_get(hBox, bestAxis));
    nBoxToSphL = vec3_set(vec3<f32>(0.0), bestAxis, signVal);
  }

  let pBoxW = transform_pt(posBox, rotBox, pBoxL);
  let nBoxToSph = quat_rot(rotBox, nBoxToSphL);
  if (flip) {
    push_raw(out, pBoxW, posSph, nBoxToSph);
  } else {
    push_raw(out, posSph, pBoxW, -nBoxToSph);
  }
}

fn narrow_capsule_capsule(
  pos0: vec3<f32>, rot0: vec4<f32>, r0: f32, hh0: f32,
  pos1: vec3<f32>, rot1: vec4<f32>, r1: f32, hh1: f32,
  pad: f32,
  out: ptr<function, RawList>,
) {
  let ax0 = quat_rot(rot0, vec3<f32>(0.0, 1.0, 0.0));
  let ax1 = quat_rot(rot1, vec3<f32>(0.0, 1.0, 0.0));
  let a0 = pos0 - ax0 * hh0;
  let b0 = pos0 + ax0 * hh0;
  let a1 = pos1 - ax1 * hh1;
  let b1 = pos1 + ax1 * hh1;

  let cp = closest_pts_segments(a0, b0, a1, b1);
  let diff = cp.c2 - cp.c1;
  let dist = length(diff);
  let maxDist = r0 + r1 + pad;
  if (dist > maxDist) { return; }

  var n: vec3<f32>;
  if (dist > 1e-7) {
    n = diff / dist;
  } else {
    let cr = cross(ax0, ax1);
    if (length(cr) > 1e-6) {
      n = normalize_or(cr, vec3<f32>(0.0, 1.0, 0.0));
    } else {
      n = any_perp(ax0);
    }
  }

  let d0Len = 2.0 * hh0;
  let d1Len = 2.0 * hh1;
  if (d0Len > 1e-5 && d1Len > 1e-5 && abs(dot(ax0, ax1)) > 0.995) {
    let sA1 = dot(a1 - a0, ax0);
    let sB1 = dot(b1 - a0, ax0);
    let lo = max(0.0, min(sA1, sB1));
    let hi = min(d0Len, max(sA1, sB1));
    if (hi - lo > 1e-4 * (r0 + r1)) {
      var emitted = 0u;
      var samples = array<f32, 2>(lo, hi);
      for (var i = 0u; i < 2u; i = i + 1u) {
        let q0 = a0 + ax0 * samples[i];
        let t1 = clamp(dot(q0 - a1, ax1), 0.0, d1Len);
        let q1 = a1 + ax1 * t1;
        if (dot(n, q1 - q0) <= maxDist) {
          push_raw(out, q0, q1, n);
          emitted = emitted + 1u;
        }
      }
      if (emitted > 0u) { return; }
    }
  }

  push_raw(out, cp.c1, cp.c2, n);
}

fn narrow_capsule_box(
  posCap: vec3<f32>, rotCap: vec4<f32>, rCap: f32, hhCap: f32,
  posBox: vec3<f32>, rotBox: vec4<f32>, hBox: vec3<f32>,
  pad: f32,
  flip: bool,
  out: ptr<function, RawList>,
) {
  let axW = quat_rot(rotCap, vec3<f32>(0.0, 1.0, 0.0));
  let aW = posCap - axW * hhCap;
  let bW = posCap + axW * hhCap;
  let aL = inv_transform_pt(posBox, rotBox, aW);
  let bL = inv_transform_pt(posBox, rotBox, bW);
  let dL = bL - aL;
  let maxDist = rCap + pad;

  let cp = closest_pt_seg_aabb(aL, bL, hBox);
  var pCapL = cp.segPt;
  var pBoxL = cp.boxPt;
  var nBoxToCapL: vec3<f32>;

  if (cp.distSq > 1e-14) {
    let dist = sqrt(cp.distSq);
    if (dist > maxDist) { return; }
    nBoxToCapL = (pCapL - pBoxL) / dist;
  } else {
    var tEnter = 0.0;
    var tExit = 1.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
      let dk = vec3_get(dL, k);
      let ak = vec3_get(aL, k);
      let hk = vec3_get(hBox, k);
      if (abs(dk) < 1e-12) {
        if (ak < -hk || ak > hk) {
          tEnter = 1.0;
          tExit = 0.0;
          break;
        }
      } else {
        var ta = (-hk - ak) / dk;
        var tb = (hk - ak) / dk;
        if (ta > tb) {
          let tmp = ta;
          ta = tb;
          tb = tmp;
        }
        if (ta > tEnter) { tEnter = ta; }
        if (tb < tExit) { tExit = tb; }
      }
    }
    let tMid = select(cp.t, 0.5 * (tEnter + tExit), tEnter <= tExit);
    pCapL = aL + dL * tMid;
    var bestAxis = 0u;
    var bestPen = hBox.x - abs(pCapL.x);
    let penY = hBox.y - abs(pCapL.y);
    if (penY < bestPen) { bestPen = penY; bestAxis = 1u; }
    let penZ = hBox.z - abs(pCapL.z);
    if (penZ < bestPen) { bestPen = penZ; bestAxis = 2u; }
    let signVal = select(-1.0, 1.0, vec3_get(pCapL, bestAxis) >= 0.0);
    pBoxL = clamp(pCapL, -hBox, hBox);
    pBoxL = vec3_set(pBoxL, bestAxis, signVal * vec3_get(hBox, bestAxis));
    nBoxToCapL = vec3_set(vec3<f32>(0.0), bestAxis, signVal);
  }

  let segLen = length(dL);
  if (segLen > 1e-5) {
    var fAxis = 3u;
    if (abs(nBoxToCapL.x) > 0.995) { fAxis = 0u; }
    else if (abs(nBoxToCapL.y) > 0.995) { fAxis = 1u; }
    else if (abs(nBoxToCapL.z) > 0.995) { fAxis = 2u; }

    if (fAxis < 3u && abs(dot(dL, nBoxToCapL)) / segLen < 0.1) {
      let uAxis = (fAxis + 1u) % 3u;
      let vAxis = (fAxis + 2u) % 3u;
      let signVal = select(-1.0, 1.0, vec3_get(nBoxToCapL, fAxis) >= 0.0);
      let clipped = clip_seg_2d(
        vec3_get(aL, uAxis), vec3_get(aL, vAxis),
        vec3_get(dL, uAxis), vec3_get(dL, vAxis),
        vec3_get(hBox, uAxis), vec3_get(hBox, vAxis),
      );
      if (clipped.ok && clipped.t1 - clipped.t0 > 1e-4) {
        var ts = array<f32, 2>(clipped.t0, clipped.t1);
        var emitted = 0u;
        let faceN = vec3_set(vec3<f32>(0.0), fAxis, signVal);
        let nOutW = quat_rot(rotBox, faceN);
        for (var i = 0u; i < 2u; i = i + 1u) {
          let cPt = aL + dL * ts[i];
          var bPt = clamp(cPt, -hBox, hBox);
          bPt = vec3_set(bPt, fAxis, signVal * vec3_get(hBox, fAxis));
          let sep = signVal * (vec3_get(cPt, fAxis) - vec3_get(bPt, fAxis));
          if (sep <= maxDist) {
            let capW = transform_pt(posBox, rotBox, cPt);
            let boxW = transform_pt(posBox, rotBox, bPt);
            if (flip) {
              push_raw(out, boxW, capW, nOutW);
            } else {
              push_raw(out, capW, boxW, -nOutW);
            }
            emitted = emitted + 1u;
          }
        }
        if (emitted > 0u) { return; }
      }
    }
  }

  let capW = transform_pt(posBox, rotBox, pCapL);
  let boxW = transform_pt(posBox, rotBox, pBoxL);
  let nOutW = quat_rot(rotBox, nBoxToCapL);
  if (flip) {
    push_raw(out, boxW, capW, nOutW);
  } else {
    push_raw(out, capW, boxW, -nOutW);
  }
}

struct Poly8 {
  count: u32,
  v: array<vec3<f32>, 8>,
}

fn clip_poly_plane(inPoly: Poly8, axisIdx: u32, signSide: f32, limit: f32) -> Poly8 {
  var outPoly: Poly8;
  outPoly.count = 0u;
  let n = inPoly.count;
  if (n == 0u) { return outPoly; }
  for (var i = 0u; i < n; i = i + 1u) {
    let a = inPoly.v[i];
    let b = inPoly.v[(i + 1u) % n];
    let da = signSide * vec3_get(a, axisIdx) - limit;
    let db = signSide * vec3_get(b, axisIdx) - limit;
    if (da <= 0.0) {
      if (outPoly.count < 8u) {
        outPoly.v[outPoly.count] = a;
        outPoly.count = outPoly.count + 1u;
      }
      if (db > 0.0 && outPoly.count < 8u) {
        let frac = da / (da - db);
        outPoly.v[outPoly.count] = a + (b - a) * frac;
        outPoly.count = outPoly.count + 1u;
      }
    } else if (db <= 0.0 && outPoly.count < 8u) {
      let frac = da / (da - db);
      outPoly.v[outPoly.count] = a + (b - a) * frac;
      outPoly.count = outPoly.count + 1u;
    }
  }
  return outPoly;
}

fn narrow_box_box(
  pos0: vec3<f32>, rot0: vec4<f32>, h0: vec3<f32>,
  pos1: vec3<f32>, rot1: vec4<f32>, h1: vec3<f32>,
  pad: f32,
  out: ptr<function, RawList>,
) {
  var A = array<vec3<f32>, 3>(
    quat_rot(rot0, vec3<f32>(1.0, 0.0, 0.0)),
    quat_rot(rot0, vec3<f32>(0.0, 1.0, 0.0)),
    quat_rot(rot0, vec3<f32>(0.0, 0.0, 1.0)),
  );
  var B = array<vec3<f32>, 3>(
    quat_rot(rot1, vec3<f32>(1.0, 0.0, 0.0)),
    quat_rot(rot1, vec3<f32>(0.0, 1.0, 0.0)),
    quat_rot(rot1, vec3<f32>(0.0, 0.0, 1.0)),
  );
  let T = pos1 - pos0;
  var tA = array<f32, 3>(dot(T, A[0]), dot(T, A[1]), dot(T, A[2]));
  var tB = array<f32, 3>(dot(T, B[0]), dot(T, B[1]), dot(T, B[2]));

  var absC: array<f32, 9>;
  for (var i = 0u; i < 3u; i = i + 1u) {
    for (var j = 0u; j < 3u; j = j + 1u) {
      absC[i * 3u + j] = abs(dot(A[i], B[j])) + 1e-6;
    }
  }

  var bestFace0Sep = -1e30;
  var bestFace0Idx = 0u;
  for (var i = 0u; i < 3u; i = i + 1u) {
    let rA = vec3_get(h0, i);
    let rB = h1.x * absC[i * 3u + 0u] + h1.y * absC[i * 3u + 1u] + h1.z * absC[i * 3u + 2u];
    let sep = abs(tA[i]) - (rA + rB);
    if (sep > pad) { return; }
    if (sep > bestFace0Sep) {
      bestFace0Sep = sep;
      bestFace0Idx = i;
    }
  }

  var bestFace1Sep = -1e30;
  var bestFace1Idx = 0u;
  for (var j = 0u; j < 3u; j = j + 1u) {
    let rA = h0.x * absC[0u * 3u + j] + h0.y * absC[1u * 3u + j] + h0.z * absC[2u * 3u + j];
    let rB = vec3_get(h1, j);
    let sep = abs(tB[j]) - (rA + rB);
    if (sep > pad) { return; }
    if (sep > bestFace1Sep) {
      bestFace1Sep = sep;
      bestFace1Idx = j;
    }
  }

  var bestFaceSep = bestFace0Sep;
  var bestFaceCode = bestFace0Idx;
  if (bestFace1Sep > bestFace0Sep + 1e-5) {
    bestFaceSep = bestFace1Sep;
    bestFaceCode = 3u + bestFace1Idx;
  }

  var bestEdgeSep = -1e30;
  var bestEdgeI = 3u;
  var bestEdgeJ = 3u;
  var bestEdgeAxis = vec3<f32>(0.0, 1.0, 0.0);

  for (var i = 0u; i < 3u; i = i + 1u) {
    for (var j = 0u; j < 3u; j = j + 1u) {
      let cr = cross(A[i], B[j]);
      let lenSq = dot(cr, cr);
      if (lenSq < 1e-6) { continue; }
      var L = cr * inverseSqrt(lenSq);
      if (dot(L, T) < 0.0) { L = -L; }
      let rA = h0.x * abs(dot(L, A[0])) + h0.y * abs(dot(L, A[1])) + h0.z * abs(dot(L, A[2]));
      let rB = h1.x * abs(dot(L, B[0])) + h1.y * abs(dot(L, B[1])) + h1.z * abs(dot(L, B[2]));
      let sep = dot(T, L) - (rA + rB);
      if (sep > pad) { return; }
      if (sep > bestEdgeSep) {
        bestEdgeSep = sep;
        bestEdgeI = i;
        bestEdgeJ = j;
        bestEdgeAxis = L;
      }
    }
  }

  let edgeThreshold = select(bestFaceSep + 1e-3, 0.95 * bestFaceSep + 1e-3, bestFaceSep < 0.0);
  if (bestEdgeI < 3u && bestEdgeSep > edgeThreshold) {
    let L = bestEdgeAxis;
    var c0 = pos0;
    for (var k = 0u; k < 3u; k = k + 1u) {
      if (k == bestEdgeI) { continue; }
      let s = select(-vec3_get(h0, k), vec3_get(h0, k), dot(A[k], L) >= 0.0);
      c0 = c0 + A[k] * s;
    }
    let e0a = c0 - A[bestEdgeI] * vec3_get(h0, bestEdgeI);
    let e0b = c0 + A[bestEdgeI] * vec3_get(h0, bestEdgeI);

    var c1 = pos1;
    for (var k = 0u; k < 3u; k = k + 1u) {
      if (k == bestEdgeJ) { continue; }
      let s = select(vec3_get(h1, k), -vec3_get(h1, k), dot(B[k], L) >= 0.0);
      c1 = c1 + B[k] * s;
    }
    let e1a = c1 - B[bestEdgeJ] * vec3_get(h1, bestEdgeJ);
    let e1b = c1 + B[bestEdgeJ] * vec3_get(h1, bestEdgeJ);

    let cp = closest_pts_segments(e0a, e0b, e1a, e1b);
    push_raw(out, cp.c1, cp.c2, L);
    return;
  }

  // Face-face contact
  let refIs0 = bestFaceCode < 3u;
  let refAxis = select(bestFaceCode - 3u, bestFaceCode, refIs0);
  let refPos = select(pos1, pos0, refIs0);
  let refRot = select(rot1, rot0, refIs0);
  let refH = select(h1, h0, refIs0);
  var refAxes = A;
  var incAxes = B;
  if (!refIs0) {
    refAxes = B;
    incAxes = A;
  }
  let incPos = select(pos0, pos1, refIs0);
  let incH = select(h0, h1, refIs0);

  let refSign = select(-1.0, 1.0, dot(refAxes[refAxis], incPos - refPos) >= 0.0);
  let nRefW = refAxes[refAxis] * refSign;
  let normal0To1 = select(-nRefW, nRefW, refIs0);

  var incAxis = 0u;
  var minDot = 1e30;
  var incSign = 1.0;
  for (var k = 0u; k < 3u; k = k + 1u) {
    let d = dot(incAxes[k], nRefW);
    if (d < minDot) { minDot = d; incAxis = k; incSign = 1.0; }
    if (-d < minDot) { minDot = -d; incAxis = k; incSign = -1.0; }
  }

  let iu = (incAxis + 1u) % 3u;
  let iv = (incAxis + 2u) % 3u;
  let incCenter = incPos + incAxes[incAxis] * (incSign * vec3_get(incH, incAxis));
  let incU = incAxes[iu] * vec3_get(incH, iu);
  let incV = incAxes[iv] * vec3_get(incH, iv);

  var poly: Poly8;
  poly.count = 4u;
  poly.v[0] = inv_transform_pt(refPos, refRot, incCenter - incU - incV);
  poly.v[1] = inv_transform_pt(refPos, refRot, incCenter + incU - incV);
  poly.v[2] = inv_transform_pt(refPos, refRot, incCenter + incU + incV);
  poly.v[3] = inv_transform_pt(refPos, refRot, incCenter - incU + incV);

  let ru = (refAxis + 1u) % 3u;
  let rv = (refAxis + 2u) % 3u;
  poly = clip_poly_plane(poly, ru, 1.0, vec3_get(refH, ru));
  poly = clip_poly_plane(poly, ru, -1.0, vec3_get(refH, ru));
  poly = clip_poly_plane(poly, rv, 1.0, vec3_get(refH, rv));
  poly = clip_poly_plane(poly, rv, -1.0, vec3_get(refH, rv));

  var keptQ: array<vec3<f32>, 8>;
  var keptSep: array<f32, 8>;
  var nKept = 0u;
  let refHLim = vec3_get(refH, refAxis);
  for (var i = 0u; i < poly.count; i = i + 1u) {
    let q = poly.v[i];
    let sep = refSign * vec3_get(q, refAxis) - refHLim;
    if (sep <= pad) {
      keptQ[nKept] = q;
      keptSep[nKept] = sep;
      nKept = nKept + 1u;
    }
  }
  if (nKept == 0u) { return; }

  var selIdx: array<u32, 4>;
  var nSel = 0u;
  if (nKept <= 4u) {
    nSel = nKept;
    for (var i = 0u; i < nKept; i = i + 1u) { selIdx[i] = i; }
  } else {
    var idx0 = 0u;
    for (var i = 1u; i < nKept; i = i + 1u) {
      if (keptSep[i] < keptSep[idx0]) { idx0 = i; }
    }
    var idx1 = idx0;
    var maxD2 = -1.0;
    let p0u = vec3_get(keptQ[idx0], ru);
    let p0v = vec3_get(keptQ[idx0], rv);
    for (var i = 0u; i < nKept; i = i + 1u) {
      let du = vec3_get(keptQ[i], ru) - p0u;
      let dv = vec3_get(keptQ[i], rv) - p0v;
      let d2 = du * du + dv * dv;
      if (d2 > maxD2) { maxD2 = d2; idx1 = i; }
    }
    var idx2 = idx0;
    var maxA2 = -1.0;
    var s2 = 1.0;
    let p1u = vec3_get(keptQ[idx1], ru);
    let p1v = vec3_get(keptQ[idx1], rv);
    let e01u = p1u - p0u;
    let e01v = p1v - p0v;
    for (var i = 0u; i < nKept; i = i + 1u) {
      let c = e01u * (vec3_get(keptQ[i], rv) - p0v) - e01v * (vec3_get(keptQ[i], ru) - p0u);
      let ac = abs(c);
      if (ac > maxA2) {
        maxA2 = ac;
        idx2 = i;
        s2 = select(-1.0, 1.0, c >= 0.0);
      }
    }
    var idx3 = idx0;
    var maxA3 = -1.0;
    let p2u = vec3_get(keptQ[idx2], ru);
    let p2v = vec3_get(keptQ[idx2], rv);
    for (var i = 0u; i < nKept; i = i + 1u) {
      if (i == idx0 || i == idx1 || i == idx2) { continue; }
      let pu = vec3_get(keptQ[i], ru);
      let pv = vec3_get(keptQ[i], rv);
      let c01 = -s2 * ((p1u - p0u) * (pv - p0v) - (p1v - p0v) * (pu - p0u));
      let c12 = -s2 * ((p2u - p1u) * (pv - p1v) - (p2v - p1v) * (pu - p1u));
      let c20 = -s2 * ((p0u - p2u) * (pv - p2v) - (p0v - p2v) * (pu - p2u));
      let best = max(c01, max(c12, c20));
      if (best > maxA3) { maxA3 = best; idx3 = i; }
    }
    var cands = array<u32, 4>(idx0, idx1, idx2, idx3);
    for (var k = 0u; k < 4u; k = k + 1u) {
      let ci = cands[k];
      var dup = false;
      for (var j = 0u; j < nSel; j = j + 1u) {
        if (selIdx[j] == ci) { dup = true; }
      }
      if (!dup) {
        selIdx[nSel] = ci;
        nSel = nSel + 1u;
      }
    }
  }

  for (var k = 0u; k < nSel; k = k + 1u) {
    let qIncL = keptQ[selIdx[k]];
    let qRefL = vec3_set(qIncL, refAxis, refSign * refHLim);
    let pIncW = transform_pt(refPos, refRot, qIncL);
    let pRefW = transform_pt(refPos, refRot, qRefL);
    if (refIs0) {
      push_raw(out, pRefW, pIncW, normal0To1);
    } else {
      push_raw(out, pIncW, pRefW, normal0To1);
    }
  }
}

fn narrow_primitive_pair(
  t0: u32, pos0: vec3<f32>, rot0: vec4<f32>, ext0: vec3<f32>,
  t1: u32, pos1: vec3<f32>, rot1: vec4<f32>, ext1: vec3<f32>,
  pad: f32,
  out: ptr<function, RawList>,
) {
  if (t0 == 0u) {
    if (t1 == 0u) {
      narrow_sphere_sphere(pos0, ext0.x, pos1, ext1.x, pad, out);
    } else if (t1 == 2u) {
      narrow_sphere_capsule(pos0, ext0.x, pos1, rot1, ext1.x, ext1.y, pad, false, out);
    } else {
      narrow_sphere_box(pos0, ext0.x, pos1, rot1, ext1, pad, false, out);
    }
  } else if (t0 == 2u) {
    if (t1 == 0u) {
      narrow_sphere_capsule(pos1, ext1.x, pos0, rot0, ext0.x, ext0.y, pad, true, out);
    } else if (t1 == 2u) {
      narrow_capsule_capsule(pos0, rot0, ext0.x, ext0.y, pos1, rot1, ext1.x, ext1.y, pad, out);
    } else {
      narrow_capsule_box(pos0, rot0, ext0.x, ext0.y, pos1, rot1, ext1, pad, false, out);
    }
  } else {
    if (t1 == 0u) {
      narrow_sphere_box(pos1, ext1.x, pos0, rot0, ext0, pad, true, out);
    } else if (t1 == 2u) {
      narrow_capsule_box(pos1, rot1, ext1.x, ext1.y, pos0, rot0, ext0, pad, true, out);
    } else {
      narrow_box_box(pos0, rot0, ext0, pos1, rot1, ext1, pad, out);
    }
  }
}

struct CylSdf {
  gap: f32,
  normalL: vec3<f32>,
  closestL: vec3<f32>,
}

fn eval_cyl_local_sdf(ptL: vec3<f32>, r: f32, hh: f32) -> CylSdf {
  let rLen = length(vec2<f32>(ptL.x, ptL.z));
  let radDist = rLen - r;
  let yDist = abs(ptL.y) - hh;
  let rx = select(1.0, ptL.x / rLen, rLen > 1e-7);
  let rz = select(0.0, ptL.z / rLen, rLen > 1e-7);
  let sy = select(1.0, -1.0, ptL.y < 0.0);

  if (radDist > 0.0 || yDist > 0.0) {
    let outR = max(radDist, 0.0);
    let outY = max(yDist, 0.0);
    let gap = length(vec2<f32>(outR, outY));
    let inv = select(0.0, 1.0 / gap, gap > 1e-7);
    let clR = min(rLen, r);
    return CylSdf(
      gap,
      vec3<f32>(rx * outR * inv, sy * outY * inv, rz * outR * inv),
      vec3<f32>(rx * clR, clamp(ptL.y, -hh, hh), rz * clR),
    );
  }
  if (radDist >= yDist) {
    return CylSdf(radDist, vec3<f32>(rx, 0.0, rz), vec3<f32>(rx * r, ptL.y, rz * r));
  }
  return CylSdf(yDist, vec3<f32>(0.0, sy, 0.0), vec3<f32>(ptL.x, sy * hh, ptL.z));
}

struct CylCand {
  gap: f32,
  p0W: vec3<f32>,
  p1W: vec3<f32>,
  nW: vec3<f32>,
}

fn narrow_cylinder_shape(
  colPos: vec3<f32>, colRot: vec4<f32>, cylR: f32, cylHH: f32,
  shType: u32, shPos: vec3<f32>, shRot: vec4<f32>, shExt: vec3<f32>,
  pad: f32,
  out: ptr<function, RawList>,
) {
  if (shType == 0u) {
    let ptL = inv_transform_pt(colPos, colRot, shPos);
    let sdf = eval_cyl_local_sdf(ptL, cylR, cylHH);
    if (sdf.gap > shExt.x + pad) { return; }
    push_raw(out, transform_pt(colPos, colRot, sdf.closestL), shPos, quat_rot(colRot, sdf.normalL));
    return;
  }

  if (shType == 2u) {
    let axW = quat_rot(shRot, vec3<f32>(0.0, 1.0, 0.0));
    let aL = inv_transform_pt(colPos, colRot, shPos - axW * shExt.y);
    let bL = inv_transform_pt(colPos, colRot, shPos + axW * shExt.y);
    let maxDist = shExt.x + pad;
    let cpAxis = closest_pts_segments(vec3<f32>(0.0, -cylHH, 0.0), vec3<f32>(0.0, cylHH, 0.0), aL, bL);
    var pts = array<vec3<f32>, 3>(aL, bL, cpAxis.c2);
    var res: array<CylCand, 3>;
    var nRes = 0u;
    for (var i = 0u; i < 3u; i = i + 1u) {
      let sdf = eval_cyl_local_sdf(pts[i], cylR, cylHH);
      if (sdf.gap <= maxDist) {
        res[nRes] = CylCand(
          sdf.gap,
          transform_pt(colPos, colRot, sdf.closestL),
          transform_pt(colPos, colRot, pts[i]),
          quat_rot(colRot, sdf.normalL),
        );
        nRes = nRes + 1u;
      }
    }
    if (nRes == 0u) { return; }
    // Find deepest
    var best0 = 0u;
    for (var i = 1u; i < nRes; i = i + 1u) {
      if (res[i].gap < res[best0].gap) { best0 = i; }
    }
    push_raw(out, res[best0].p0W, res[best0].p1W, res[best0].nW);
    var best1 = 3u;
    var best1Gap = 1e30;
    for (var i = 0u; i < nRes; i = i + 1u) {
      if (i != best0 && length(res[i].p1W - res[best0].p1W) > 1e-3 && res[i].gap < best1Gap) {
        best1Gap = res[i].gap;
        best1 = i;
      }
    }
    if (best1 < 3u) {
      push_raw(out, res[best1].p0W, res[best1].p1W, res[best1].nW);
    }
    return;
  }

  // Cylinder 0 vs Box 1
  var cands: array<CylCand, 22>;
  var nCands = 0u;

  for (var corner = 0u; corner < 8u; corner = corner + 1u) {
    let sx = select(-1.0, 1.0, (corner & 1u) != 0u);
    let sy = select(-1.0, 1.0, (corner & 2u) != 0u);
    let sz = select(-1.0, 1.0, (corner & 4u) != 0u);
    let p1W = transform_pt(shPos, shRot, vec3<f32>(sx * shExt.x, sy * shExt.y, sz * shExt.z));
    let ptL = inv_transform_pt(colPos, colRot, p1W);
    let sdf = eval_cyl_local_sdf(ptL, cylR, cylHH);
    if (sdf.gap <= pad && nCands < 22u) {
      cands[nCands] = CylCand(sdf.gap, transform_pt(colPos, colRot, sdf.closestL), p1W, quat_rot(colRot, sdf.normalL));
      nCands = nCands + 1u;
    }
  }

  var samples = array<vec3<f32>, 14>(
    vec3<f32>(0.0, cylHH, 0.0),
    vec3<f32>(0.0, -cylHH, 0.0),
    vec3<f32>(cylR, cylHH, 0.0),
    vec3<f32>(-cylR, cylHH, 0.0),
    vec3<f32>(0.0, cylHH, cylR),
    vec3<f32>(0.0, cylHH, -cylR),
    vec3<f32>(cylR, -cylHH, 0.0),
    vec3<f32>(-cylR, -cylHH, 0.0),
    vec3<f32>(0.0, -cylHH, cylR),
    vec3<f32>(0.0, -cylHH, -cylR),
    vec3<f32>(cylR, 0.0, 0.0),
    vec3<f32>(-cylR, 0.0, 0.0),
    vec3<f32>(0.0, 0.0, cylR),
    vec3<f32>(0.0, 0.0, -cylR),
  );
  for (var i = 0u; i < 14u; i = i + 1u) {
    let pCylW = transform_pt(colPos, colRot, samples[i]);
    let pInBox = inv_transform_pt(shPos, shRot, pCylW);
    let cl = clamp(pInBox, -shExt, shExt);
    let diff = pInBox - cl;
    let d2 = dot(diff, diff);
    if (d2 > 1e-14) {
      let dist = sqrt(d2);
      if (dist <= pad && nCands < 22u) {
        cands[nCands] = CylCand(dist, pCylW, transform_pt(shPos, shRot, cl), quat_rot(shRot, -diff / dist));
        nCands = nCands + 1u;
      }
    } else if (nCands < 22u) {
      var bestAxis = 0u;
      var bestPen = shExt.x - abs(pInBox.x);
      let py = shExt.y - abs(pInBox.y);
      if (py < bestPen) { bestPen = py; bestAxis = 1u; }
      let pz = shExt.z - abs(pInBox.z);
      if (pz < bestPen) { bestPen = pz; bestAxis = 2u; }
      let signVal = select(-1.0, 1.0, vec3_get(pInBox, bestAxis) >= 0.0);
      let facePt = vec3_set(pInBox, bestAxis, signVal * vec3_get(shExt, bestAxis));
      let nOutL = vec3_set(vec3<f32>(0.0), bestAxis, -signVal);
      cands[nCands] = CylCand(-bestPen, pCylW, transform_pt(shPos, shRot, facePt), quat_rot(shRot, nOutL));
      nCands = nCands + 1u;
    }
  }

  // Pick up to 4 deepest distinct contacts
  var used = array<u32, 4>(99u, 99u, 99u, 99u);
  var nUsed = 0u;
  for (var k = 0u; k < 4u; k = k + 1u) {
    var bestIdx = 99u;
    var bestGap = 1e30;
    for (var i = 0u; i < nCands; i = i + 1u) {
      if (cands[i].gap >= bestGap) { continue; }
      var dup = false;
      for (var j = 0u; j < nUsed; j = j + 1u) {
        if (used[j] == i || length(cands[i].p1W - cands[used[j]].p1W) < 1e-3) {
          dup = true;
        }
      }
      if (!dup) {
        bestGap = cands[i].gap;
        bestIdx = i;
      }
    }
    if (bestIdx >= nCands) { break; }
    used[nUsed] = bestIdx;
    nUsed = nUsed + 1u;
    push_raw(out, cands[bestIdx].p0W, cands[bestIdx].p1W, cands[bestIdx].nW);
  }
}

fn emit_contact(
  b0: i32,
  b1: u32,
  colIdx: u32,
  p0: vec3<f32>,
  p1: vec3<f32>,
  off0: vec3<f32>,
  off1: vec3<f32>,
  m0: f32,
  m1: f32,
  n: vec3<f32>,
  mu: f32,
  ke: f32,
  kd: f32,
) {
  let slot = atomicAdd(&rigidContactMeta[1], 1u);
  if (slot < np.contactCap) {
    let base = slot * 6u;
    rigidContacts[base + 0u] = vec4<f32>(p0, bitcast<f32>(b0));
    rigidContacts[base + 1u] = vec4<f32>(p1, bitcast<f32>(b1));
    rigidContacts[base + 2u] = vec4<f32>(off0, m0);
    rigidContacts[base + 3u] = vec4<f32>(off1, m1);
    rigidContacts[base + 4u] = vec4<f32>(n, mu);
    rigidContacts[base + 5u] = vec4<f32>(ke, kd, bitcast<f32>(colIdx), 0.0);
  } else {
    atomicAdd(&rigidContactMeta[3], 1u);
  }
}

@compute @workgroup_size(64)
fn rigid_narrowphase(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pairIdx = gid.x;
  let nPairs = min(atomicLoad(&rigidContactMeta[0]), np.pairCap);
  if (pairIdx >= nPairs) { return; }

  let pair = candidatePairs[pairIdx];
  let isCol = (pair.x & 0x80000000u) != 0u;
  let s1 = pair.y;
  let base1 = s1 * 7u;
  let w10 = shapeWorld[base1 + 0u];
  let pos1 = w10.xyz;
  let b1 = bitcast<u32>(w10.w);
  let rot1 = shapeWorld[base1 + 1u];
  let t1 = bitcast<u32>(shapeWorld[base1 + 2u].w) & 0xffu;
  let fric1 = shapeWorld[base1 + 4u].w;
  let extM1 = shapeWorld[base1 + 5u];
  let keKd1 = shapeWorld[base1 + 6u];

  let b1Pos = bodyPose[b1 * 2u].xyz;
  let b1Rot = bodyPose[b1 * 2u + 1u];
  let r1 = select(extM1.x, 0.0, t1 == 1u);
  let margin1 = r1 + extM1.w;

  var raw: RawList;
  raw.count = 0u;

  if (!isCol) {
    let s0 = pair.x;
    let base0 = s0 * 7u;
    let w00 = shapeWorld[base0 + 0u];
    let pos0 = w00.xyz;
    let b0 = bitcast<u32>(w00.w);
    let rot0 = shapeWorld[base0 + 1u];
    let t0 = bitcast<u32>(shapeWorld[base0 + 2u].w) & 0xffu;
    let fric0 = shapeWorld[base0 + 4u].w;
    let extM0 = shapeWorld[base0 + 5u];
    let keKd0 = shapeWorld[base0 + 6u];

    let pad = extM0.w + extM1.w + np.queryGap;
    narrow_primitive_pair(t0, pos0, rot0, extM0.xyz, t1, pos1, rot1, extM1.xyz, pad, &raw);
    if (raw.count == 0u) { return; }

    let b0Pos = bodyPose[b0 * 2u].xyz;
    let b0Rot = bodyPose[b0 * 2u + 1u];
    let r0 = select(extM0.x, 0.0, t0 == 1u);
    let margin0 = r0 + extM0.w;
    let ke = 0.5 * (keKd0.x + keKd1.x);
    let kd = 0.5 * (keKd0.y + keKd1.y);
    let mu = sqrt(max(0.0, fric0) * max(0.0, fric1));

    for (var k = 0u; k < raw.count; k = k + 1u) {
      let rc = raw.items[k];
      let p0 = inv_transform_pt(b0Pos, b0Rot, rc.p0W);
      let p1 = inv_transform_pt(b1Pos, b1Rot, rc.p1W);
      let off0 = select(vec3<f32>(0.0), quat_rot_inv(b0Rot, rc.normal * r0), r0 > 0.0);
      let off1 = select(vec3<f32>(0.0), quat_rot_inv(b1Rot, rc.normal * (-r1)), r1 > 0.0);
      emit_contact(i32(b0), b1, 0u, p0, p1, off0, off1, margin0, margin1, rc.normal, mu, ke, kd);
    }
    return;
  }

  // Non-plane analytic collider (0) vs rigid shape (1)
  let cIdx = pair.x & 0x7fffffffu;
  let col = colliders[cIdx];
  let cType = u32(col.info.x + 0.5);
  let pad = extM1.w + np.queryGap;
  var colSurfR = 0.0;

  if (cType == 1u) {
    // Sphere
    colSurfR = col.info.w;
    narrow_primitive_pair(0u, col.p0.xyz, col.quat, vec3<f32>(col.info.w, 0.0, 0.0), t1, pos1, rot1, extM1.xyz, pad, &raw);
  } else if (cType == 2u) {
    // Capsule
    colSurfR = col.info.w;
    let ab = col.p1.xyz - col.p0.xyz;
    let abLen = length(ab);
    let mid = 0.5 * (col.p0.xyz + col.p1.xyz);
    let capRot = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), quat_from_to_unit_y(ab / abLen), abLen > 1e-7);
    narrow_primitive_pair(2u, mid, capRot, vec3<f32>(col.info.w, 0.5 * abLen, 0.0), t1, pos1, rot1, extM1.xyz, pad, &raw);
  } else if (cType == 3u) {
    // Box
    narrow_primitive_pair(1u, col.p0.xyz, col.quat, col.p1.xyz, t1, pos1, rot1, extM1.xyz, pad, &raw);
  } else {
    // Cylinder (4)
    narrow_cylinder_shape(col.p0.xyz, col.quat, col.info.w, col.p1.x, t1, pos1, rot1, extM1.xyz, pad, &raw);
  }
  if (raw.count == 0u) { return; }

  let isCap = cType == 2u;
  let capAb = col.p1.xyz - col.p0.xyz;
  let capAbLenSq = dot(capAb, capAb);
  let mu = sqrt(max(0.0, col.info.z) * max(0.0, fric1));
  let b0Code = select(-1i, -2i, isCap);

  for (var k = 0u; k < raw.count; k = k + 1u) {
    let rc = raw.items[k];
    var p0Local: vec3<f32>;
    if (isCap) {
      let tParam = select(0.0, clamp(dot(rc.p0W - col.p0.xyz, capAb) / capAbLenSq, 0.0, 1.0), capAbLenSq > 1e-12);
      p0Local = vec3<f32>(tParam, 0.0, 0.0);
    } else {
      p0Local = inv_transform_pt(col.p0.xyz, col.quat, rc.p0W);
    }
    let off0 = select(vec3<f32>(0.0), quat_rot_inv(col.quat, rc.normal * colSurfR), colSurfR > 0.0);
    let p1 = inv_transform_pt(b1Pos, b1Rot, rc.p1W);
    let off1 = select(vec3<f32>(0.0), quat_rot_inv(b1Rot, rc.normal * (-r1)), r1 > 0.0);
    emit_contact(b0Code, b1, cIdx, p0Local, p1, off0, off1, colSurfR, margin1, rc.normal, mu, keKd1.x, keKd1.y);
  }
}

@compute @workgroup_size(1)
fn rigid_narrowphase_finalize() {
  let nContacts = min(atomicLoad(&rigidContactMeta[1]), np.contactCap);
  rigidIndirectArgs[4] = (nContacts + 63u) / 64u;
  rigidIndirectArgs[5] = 1u;
  rigidIndirectArgs[6] = 1u;
}

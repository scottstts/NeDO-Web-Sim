// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Surface-triangle analytic collider anti-tunneling sliding DAT projection for non-plane colliders.
// Projects ONLY the inward normal displacement of triangle vertices into each convex collider's
// exterior supporting half-space (preserving 100% of tangential rolling/sliding motion and avoiding
// Zeno's-paradox tangential sticking while preventing thin rods/pegs from skewering coarse triangles).
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct DatInitParams {
  numVerts: u32,
  numColliders: u32,
  gamma: f32,
  bodyContactRadius: f32,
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

@group(0) @binding(0) var<uniform> params: DatInitParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(5) var<storage, read> bodyCull: array<u32>;
@group(0) @binding(6) var<storage, read_write> surfCorrU32: array<atomic<u32>>;

const CULL_STRIDE: u32 = 32u;
const CULL_OVERFLOW: u32 = 0xffffffffu;

fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&surfCorrU32[slot]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&surfCorrU32[slot], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn accum_vert_corr(vid: u32, w: f32, corr: vec3<f32>) {
  let base = vid * 4u;
  atomic_add_f32(base + 0u, w * corr.x);
  atomic_add_f32(base + 1u, w * corr.y);
  atomic_add_f32(base + 2u, w * corr.z);
  atomic_add_f32(base + 3u, w);
}

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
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
  if (areaSq > 1e-14) {
    let v = dot(cross(p - a, ac), n) / areaSq;
    let w = dot(cross(ab, p - a), n) / areaSq;
    let u = 1.0 - v - w;
    if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
      return TriClosest(a + v * ab + w * ac, vec3<f32>(u, v, w));
    }
  }
  var bestPt = a;
  var bestBary = vec3<f32>(1.0, 0.0, 0.0);
  var bestD2 = dot(p - a, p - a);
  {
    let l2 = dot(ab, ab);
    if (l2 > 1e-14) {
      let t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
      let pt = a + t * ab;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; bestPt = pt; bestBary = vec3<f32>(1.0 - t, t, 0.0); }
    }
  }
  {
    let bc = c - b;
    let l2 = dot(bc, bc);
    if (l2 > 1e-14) {
      let t = clamp(dot(p - b, bc) / l2, 0.0, 1.0);
      let pt = b + t * bc;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; bestPt = pt; bestBary = vec3<f32>(0.0, 1.0 - t, t); }
    }
  }
  {
    let ca = a - c;
    let l2 = dot(ca, ca);
    if (l2 > 1e-14) {
      let t = clamp(dot(p - c, ca) / l2, 0.0, 1.0);
      let pt = c + t * ca;
      let d2 = dot(p - pt, p - pt);
      if (d2 < bestD2) { bestD2 = d2; bestPt = pt; bestBary = vec3<f32>(t, 0.0, 1.0 - t); }
    }
  }
  return TriClosest(bestPt, bestBary);
}

fn seg_seg_params(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> vec2<f32> {
  let d1 = q1 - p1;
  let d2 = q2 - p2;
  let r = p1 - p2;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  var s = 0.0;
  var t = 0.0;
  if (a <= 1e-12 && e <= 1e-12) { return vec2<f32>(0.0, 0.0); }
  if (a <= 1e-12) {
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= 1e-12) {
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let n = cross(d1, d2);
      let denom = dot(n, n);
      if (denom > 1e-8 * a * e) {
        s = clamp(dot(n, cross(d2, r)) / denom, 0.0, 1.0);
        t = (b * s + f) / e;
        if (t < 0.0) {
          t = 0.0;
          s = clamp(-c / a, 0.0, 1.0);
        } else if (t > 1.0) {
          t = 1.0;
          s = clamp((b - c) / a, 0.0, 1.0);
        }
      } else {
        let sLo = clamp(-c / a, 0.0, 1.0);
        let sHi = clamp((b - c) / a, 0.0, 1.0);
        s = 0.5 * (sLo + sHi);
        t = clamp((b * s + f) / e, 0.0, 1.0);
      }
    }
  }
  return vec2<f32>(s, t);
}

struct TriSegResult {
  bary: vec3<f32>,
  triPt: vec3<f32>,
  segPt: vec3<f32>,
  distSq: f32,
}

fn closest_tri_segment(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, s0: vec3<f32>, s1: vec3<f32>) -> TriSegResult {
  let ab = b - a;
  let ac = c - a;
  let n = cross(ab, ac);
  let areaSq = dot(n, n);
  let sd = s1 - s0;
  if (areaSq > 1e-14) {
    let denom = dot(n, sd);
    if (abs(denom) > 1e-10) {
      let tHit = dot(n, a - s0) / denom;
      if (tHit >= 0.0 && tHit <= 1.0) {
        let hit = s0 + tHit * sd;
        let v = dot(cross(hit - a, ac), n) / areaSq;
        let w = dot(cross(ab, hit - a), n) / areaSq;
        let u = 1.0 - v - w;
        if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
          return TriSegResult(vec3<f32>(u, v, w), hit, hit, 0.0);
        }
      }
    }
  }
  var candBary: array<vec3<f32>, 5>;
  var candTp: array<vec3<f32>, 5>;
  var candSp: array<vec3<f32>, 5>;
  var candD2: array<f32, 5>;

  let c0 = triangle_closest_point(a, b, c, s0);
  candBary[0] = c0.bary; candTp[0] = c0.point; candSp[0] = s0;
  candD2[0] = dot(c0.point - s0, c0.point - s0);

  let c1 = triangle_closest_point(a, b, c, s1);
  candBary[1] = c1.bary; candTp[1] = c1.point; candSp[1] = s1;
  candD2[1] = dot(c1.point - s1, c1.point - s1);

  {
    let st = seg_seg_params(a, b, s0, s1);
    let tp = a + st.x * ab;
    let sp = s0 + st.y * sd;
    candBary[2] = vec3<f32>(1.0 - st.x, st.x, 0.0); candTp[2] = tp; candSp[2] = sp;
    candD2[2] = dot(tp - sp, tp - sp);
  }
  {
    let st = seg_seg_params(b, c, s0, s1);
    let tp = b + st.x * (c - b);
    let sp = s0 + st.y * sd;
    candBary[3] = vec3<f32>(0.0, 1.0 - st.x, st.x); candTp[3] = tp; candSp[3] = sp;
    candD2[3] = dot(tp - sp, tp - sp);
  }
  {
    let st = seg_seg_params(c, a, s0, s1);
    let tp = c + st.x * (a - c);
    let sp = s0 + st.y * sd;
    candBary[4] = vec3<f32>(st.x, 0.0, 1.0 - st.x); candTp[4] = tp; candSp[4] = sp;
    candD2[4] = dot(tp - sp, tp - sp);
  }

  var minD2 = candD2[0];
  for (var k = 1u; k < 5u; k = k + 1u) {
    minD2 = min(minD2, candD2[k]);
  }
  let band = 1e-4 * max(minD2, 1e-4);
  var wSum = 0.0;
  var outBary = vec3<f32>(0.0);
  var outTp = vec3<f32>(0.0);
  var outSp = vec3<f32>(0.0);
  for (var k = 0u; k < 5u; k = k + 1u) {
    let diff = candD2[k] - minD2;
    if (diff < band) {
      let w = 1.0 - diff / band;
      wSum = wSum + w;
      outBary = outBary + w * candBary[k];
      outTp = outTp + w * candTp[k];
      outSp = outSp + w * candSp[k];
    }
  }
  let invW = 1.0 / max(wSum, 1e-12);
  outBary = outBary * invW;
  outTp = outTp * invW;
  outSp = outSp * invW;
  return TriSegResult(outBary, outTp, outSp, dot(outTp - outSp, outTp - outSp));
}

fn eval_box_or_cyl_gap_normal(c: AnalyticCollider, p: vec3<f32>, ctype: u32) -> vec4<f32> {
  if (ctype == 4u) {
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
    if (radDist > 0.0 || yDist > 0.0) {
      let outR = max(radDist, 0.0);
      let outY = max(yDist, 0.0);
      gap = length(vec2<f32>(outR, outY));
      let rawN = vec3<f32>(rDir.x * outR, sy * outY, rDir.y * outR);
      localN = select(vec3<f32>(0.0, sy, 0.0), rawN / gap, gap > 1e-7);
    } else if (radDist >= yDist) {
      gap = radDist;
      localN = vec3<f32>(rDir.x, 0.0, rDir.y);
    } else {
      gap = yDist;
      localN = vec3<f32>(0.0, sy, 0.0);
    }
    return vec4<f32>(quat_rotate(c.quat, localN), gap);
  }
  let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
  let h = c.p1.xyz;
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
  return vec4<f32>(quat_rotate(c.quat, localN), gap);
}

@compute @workgroup_size(64)
fn dat_analytic_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  let numFaces = arrayLength(&surfFaces);
  if (f >= numFaces || params.numColliders == 0u) { return; }

  let tri = surfFaces[f];
  let t0 = tri.x;
  let t1 = tri.y;
  let t2 = tri.z;

  let c0 = candPin[t0];
  let flags0 = bitcast<u32>(c0.w);
  if ((flags0 & 0x20008000u) != 0u) { return; }

  let bIdx = (flags0 >> 16u) & 0x0fffu;
  let cullBase = bIdx * CULL_STRIDE;
  let cullCount = bodyCull[cullBase];
  if (cullCount == 0u) { return; }

  let d0 = dispBuf[t0].xyz;
  let d1 = dispBuf[t1].xyz;
  let d2 = dispBuf[t2].xyz;
  if (dot(d0, d0) + dot(d1, d1) + dot(d2, d2) <= 0.0) { return; }

  let p0 = c0.xyz;
  let p1 = candPin[t1].xyz;
  let p2 = candPin[t2].xyz;

  let minGap = 1e-5;
  let isOverflow = cullCount == CULL_OVERFLOW;
  let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
  let loopCount = select(cullCount, params.numColliders, isOverflow);

  let free0 = (flags0 & 1u) == 0u;
  let free1 = (bitcast<u32>(candPin[t1].w) & 1u) == 0u;
  let free2 = (bitcast<u32>(candPin[t2].w) & 1u) == 0u;
  if (!free0 && !free1 && !free2) { return; }

  for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
    let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
    let col = colliders[cIdx];
    if (isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }
    let ctype = u32(col.info.x + 0.5);
    if (ctype == 0u) { continue; }

    var gap = 1e9;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var bary = vec3<f32>(1.0 / 3.0);

    if (ctype == 2u) {
      let res = closest_tri_segment(p0, p1, p2, col.p0.xyz, col.p1.xyz);
      let d = sqrt(max(res.distSq, 0.0));
      gap = d - col.info.w;
      bary = res.bary;
      if (d > 1e-6) { normal = (res.triPt - res.segPt) / d; }
    } else if (ctype == 1u) {
      let cl = triangle_closest_point(p0, p1, p2, col.p0.xyz);
      let sep = cl.point - col.p0.xyz;
      let d = length(sep);
      gap = d - col.info.w;
      bary = cl.bary;
      if (d > 1e-6) { normal = sep / d; }
    } else {
      let pts = array<vec3<f32>, 4>(
        0.5 * (p0 + p1),
        0.5 * (p1 + p2),
        0.5 * (p2 + p0),
        (p0 + p1 + p2) * (1.0 / 3.0),
      );
      let barys = array<vec3<f32>, 4>(
        vec3<f32>(0.5, 0.5, 0.0),
        vec3<f32>(0.0, 0.5, 0.5),
        vec3<f32>(0.5, 0.0, 0.5),
        vec3<f32>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
      );
      for (var s = 0u; s < 4u; s = s + 1u) {
        let gn = eval_box_or_cyl_gap_normal(col, pts[s], ctype);
        if (gn.w < gap) {
          gap = gn.w;
          normal = gn.xyz;
          bary = barys[s];
        }
      }
    }

    let s0 = gap - minGap;
    let dp = bary.x * d0 + bary.y * d1 + bary.z * d2;
    let dn = dot(normal, dp);
    let allowedDn = select(0.0, -s0 * params.gamma, s0 > 0.0);
    let deltaDn = allowedDn - dn;
    if (deltaDn > 0.0) {
      if (free0 && bary.x > 0.0) {
        let dv = min(deltaDn, max(0.0, allowedDn - dot(normal, d0)));
        if (dv > 0.0) { accum_vert_corr(t0, bary.x * dv, dv * normal); }
      }
      if (free1 && bary.y > 0.0) {
        let dv = min(deltaDn, max(0.0, allowedDn - dot(normal, d1)));
        if (dv > 0.0) { accum_vert_corr(t1, bary.y * dv, dv * normal); }
      }
      if (free2 && bary.z > 0.0) {
        let dv = min(deltaDn, max(0.0, allowedDn - dot(normal, d2)));
        if (dv > 0.0) { accum_vert_corr(t2, bary.z * dv, dv * normal); }
      }
    }
  }
}

@compute @workgroup_size(64)
fn dat_analytic_surface_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }
  let base = i * 4u;
  let wBits = atomicLoad(&surfCorrU32[base + 3u]);
  if (wBits == 0u) { return; }
  let wSum = bitcast<f32>(wBits);
  if (wSum > 0.0) {
    let cx = bitcast<f32>(atomicLoad(&surfCorrU32[base + 0u]));
    let cy = bitcast<f32>(atomicLoad(&surfCorrU32[base + 1u]));
    let cz = bitcast<f32>(atomicLoad(&surfCorrU32[base + 2u]));
    let curD = dispBuf[i];
    dispBuf[i] = vec4<f32>(curD.xyz + vec3<f32>(cx, cy, cz) / wSum, curD.w);
  }
  atomicStore(&surfCorrU32[base + 0u], 0u);
  atomicStore(&surfCorrU32[base + 1u], 0u);
  atomicStore(&surfCorrU32[base + 2u], 0u);
  atomicStore(&surfCorrU32[base + 3u], 0u);
}

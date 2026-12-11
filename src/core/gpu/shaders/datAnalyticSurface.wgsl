// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Surface-triangle analytic collider anti-tunneling sliding DAT projection for non-plane colliders.
// Projects ONLY the inward normal displacement of triangle vertices into each convex collider's
// exterior supporting half-space (preserving 100% of tangential rolling/sliding motion and avoiding
// Zeno's-paradox tangential sticking while preventing thin rods/pegs from skewering coarse triangles).
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct DatInitParams {
  numVerts: u32,
  numColliders: u32,
  gamma: f32,
  bodyContactRadius: f32,
  isPredict: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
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
@group(0) @binding(6) var<storage, read> surfColPairs: array<u32>;
@group(0) @binding(7) var<storage, read_write> surfCorrU32: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> proposed: array<vec4<f32>>;

const CULL_STRIDE: u32 = 128u;
const CULL_OVERFLOW: u32 = 0xffffffffu;
const PAIR_HEADER_U32: u32 = 8u;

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

fn rotate_shortest_arc(u: vec3<f32>, v: vec3<f32>, vec: vec3<f32>) -> vec3<f32> {
  let d = dot(u, v);
  if (d > 0.999999) { return vec; }
  if (d < -0.999999) {
    let refAxis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(u.x) > 0.9);
    let a = normalize(cross(u, refAxis));
    return 2.0 * dot(a, vec) * a - vec;
  }
  let q = normalize(vec4<f32>(cross(u, v), 1.0 + d));
  return quat_rotate(q, vec);
}

fn collider_moved(c: AnalyticCollider) -> bool {
  return any(c.p0.xyz != c.prevP0.xyz) || any(c.p1.xyz != c.prevP1.xyz) || any(c.quat != c.prevQuat);
}

fn collider_aabb_overlaps(col: AnalyticCollider, ctype: u32, swept: bool, triLo: vec3<f32>, triHi: vec3<f32>) -> bool {
  var cLo = vec3<f32>(0.0);
  var cHi = vec3<f32>(0.0);
  if (ctype == 1u) {
    let rad = vec3<f32>(col.info.w);
    if (swept) {
      cLo = min(col.p0.xyz, col.prevP0.xyz) - rad;
      cHi = max(col.p0.xyz, col.prevP0.xyz) + rad;
    } else {
      cLo = col.p0.xyz - rad;
      cHi = col.p0.xyz + rad;
    }
  } else if (ctype == 2u) {
    let rad = vec3<f32>(col.info.w);
    if (swept) {
      cLo = min(min(col.p0.xyz, col.p1.xyz), min(col.prevP0.xyz, col.prevP1.xyz)) - rad;
      cHi = max(max(col.p0.xyz, col.p1.xyz), max(col.prevP0.xyz, col.prevP1.xyz)) + rad;
    } else {
      cLo = min(col.p0.xyz, col.p1.xyz) - rad;
      cHi = max(col.p0.xyz, col.p1.xyz) + rad;
    }
  } else if (ctype == 4u) {
    let rad = col.info.w;
    let hh = col.p1.x;
    let aCur = quat_rotate(col.quat, vec3<f32>(0.0, 1.0, 0.0));
    let hCur = abs(aCur) * hh + rad * sqrt(max(vec3<f32>(1.0) - aCur * aCur, vec3<f32>(0.0)));
    if (swept) {
      let aPrev = quat_rotate(col.prevQuat, vec3<f32>(0.0, 1.0, 0.0));
      let hPrev = abs(aPrev) * hh + rad * sqrt(max(vec3<f32>(1.0) - aPrev * aPrev, vec3<f32>(0.0)));
      cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
      cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
    } else {
      cLo = col.p0.xyz - hCur;
      cHi = col.p0.xyz + hCur;
    }
  } else {
    let h = col.p1.xyz;
    let hCur = abs(quat_rotate(col.quat, vec3<f32>(h.x, 0.0, 0.0)))
             + abs(quat_rotate(col.quat, vec3<f32>(0.0, h.y, 0.0)))
             + abs(quat_rotate(col.quat, vec3<f32>(0.0, 0.0, h.z)));
    if (swept) {
      let hPrev = abs(quat_rotate(col.prevQuat, vec3<f32>(h.x, 0.0, 0.0)))
                + abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, h.y, 0.0)))
                + abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, 0.0, h.z)));
      cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
      cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
    } else {
      cLo = col.p0.xyz - hCur;
      cHi = col.p0.xyz + hCur;
    }
  }
  return cHi.x >= triLo.x && cLo.x <= triHi.x &&
         cHi.y >= triLo.y && cLo.y <= triHi.y &&
         cHi.z >= triLo.z && cLo.z <= triHi.z;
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
  segT: f32,
  distSq: f32,
}

fn closest_tri_segment(
  a: vec3<f32>,
  b: vec3<f32>,
  c: vec3<f32>,
  s0: vec3<f32>,
  s1: vec3<f32>,
  maxDistSq: f32,
) -> TriSegResult {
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
          return TriSegResult(vec3<f32>(u, v, w), hit, hit, tHit, 0.0);
        }
      }
    }
  }

  let c0 = triangle_closest_point(a, b, c, s0);
  let d0 = dot(c0.point - s0, c0.point - s0);

  let c1 = triangle_closest_point(a, b, c, s1);
  let d1 = dot(c1.point - s1, c1.point - s1);

  let st2 = seg_seg_params(a, b, s0, s1);
  let diff2 = (a + st2.x * ab) - (s0 + st2.y * sd);
  let d2 = dot(diff2, diff2);

  let st3 = seg_seg_params(b, c, s0, s1);
  let diff3 = (b + st3.x * (c - b)) - (s0 + st3.y * sd);
  let d3 = dot(diff3, diff3);

  let st4 = seg_seg_params(c, a, s0, s1);
  let diff4 = (c + st4.x * (a - c)) - (s0 + st4.y * sd);
  let d4 = dot(diff4, diff4);

  let minD2 = min(d0, min(d1, min(d2, min(d3, d4))));
  if (minD2 >= maxDistSq) {
    return TriSegResult(vec3<f32>(1.0, 0.0, 0.0), a, s0, 0.0, minD2);
  }

  let band = 1e-4 * max(minD2, 1e-4);
  let invBand = 1.0 / band;
  let w0 = max(0.0, 1.0 - (d0 - minD2) * invBand);
  let w1 = max(0.0, 1.0 - (d1 - minD2) * invBand);
  let w2 = max(0.0, 1.0 - (d2 - minD2) * invBand);
  let w3 = max(0.0, 1.0 - (d3 - minD2) * invBand);
  let w4 = max(0.0, 1.0 - (d4 - minD2) * invBand);

  let invW = 1.0 / max(w0 + w1 + w2 + w3 + w4, 1e-12);
  let outBary = (
    w0 * c0.bary
    + w1 * c1.bary
    + w2 * vec3<f32>(1.0 - st2.x, st2.x, 0.0)
    + w3 * vec3<f32>(0.0, 1.0 - st3.x, st3.x)
    + w4 * vec3<f32>(st4.x, 0.0, 1.0 - st4.x)
  ) * invW;
  let outT = (w1 + w2 * st2.y + w3 * st3.y + w4 * st4.y) * invW;
  let outTp = outBary.x * a + outBary.y * b + outBary.z * c;
  let outSp = s0 + outT * sd;
  return TriSegResult(outBary, outTp, outSp, outT, dot(outTp - outSp, outTp - outSp));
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
  if (params.numColliders == 0u) { return; }

  let activeCount = surfColPairs[2u];
  let pairFallback = surfColPairs[3u] != 0u;
  if (gid.x >= activeCount) { return; }

  var f = gid.x;
  var singleColIdx = 0u;
  if (!pairFallback) {
    let base = PAIR_HEADER_U32 + gid.x * 2u;
    f = surfColPairs[base];
    singleColIdx = surfColPairs[base + 1u];
  }
  let numFaces = arrayLength(&surfFaces);
  if (f >= numFaces) { return; }

  let tri = surfFaces[f];
  let t0 = tri.x;
  let t1 = tri.y;
  let t2 = tri.z;

  let c0 = candPin[t0];
  let flags0 = bitcast<u32>(c0.w);
  if ((flags0 & 0x20008000u) != 0u) { return; }

  var isOverflow = false;
  var bFilter = 0xffffffffu;
  var cullBase = 0u;
  var loopCount = 1u;
  if (pairFallback) {
    let bIdx = (flags0 >> 16u) & 0x0fffu;
    cullBase = bIdx * CULL_STRIDE;
    let cullCount = bodyCull[cullBase];
    if (cullCount == 0u) { return; }
    isOverflow = cullCount == CULL_OVERFLOW;
    bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
    loopCount = select(cullCount, params.numColliders, isOverflow);
  }

  let d0 = dispBuf[t0].xyz;
  let d1 = dispBuf[t1].xyz;
  let d2 = dispBuf[t2].xyz;
  let isPredict = params.isPredict != 0u;
  let hasDisp = (dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) > 0.0;
  if (!isPredict && !hasDisp) { return; }

  let p0 = c0.xyz;
  let p1 = candPin[t1].xyz;
  let p2 = candPin[t2].xyz;
  let end0 = p0 + d0;
  let end1 = p1 + d1;
  let end2 = p2 + d2;

  let minGap = 1e-5;

  let free0 = (flags0 & 1u) == 0u;
  let free1 = (bitcast<u32>(candPin[t1].w) & 1u) == 0u;
  let free2 = (bitcast<u32>(candPin[t2].w) & 1u) == 0u;
  if (!free0 && !free1 && !free2) { return; }

  let triLo = min(min(p0, min(p1, p2)), min(end0, min(end1, end2))) - vec3<f32>(1e-3);
  let triHi = max(max(p0, max(p1, p2)), max(end0, max(end1, end2))) + vec3<f32>(1e-3);
  let triCenter = (p0 + p1 + p2) * (1.0 / 3.0);
  let triRad = max(length(p0 - triCenter), max(length(p1 - triCenter), length(p2 - triCenter)));
  let maxDisp = max(length(d0), max(length(d1), length(d2)));

  let rawFaceN = cross(p1 - p0, p2 - p0);
  let faceNLen = length(rawFaceN);
  let invFaceN = select(vec3<f32>(0.0, 1.0, 0.0), -rawFaceN / faceNLen, faceNLen > 1e-8);

  for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
    let cIdx = select(singleColIdx, select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow), pairFallback);
    let col = colliders[cIdx];
    if (pairFallback && isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }
    let ctype = u32(col.info.x + 0.5);
    if (ctype == 0u) { continue; }
    let moved = collider_moved(col);
    if (!hasDisp && !(isPredict && moved)) { continue; }
    if (!collider_aabb_overlaps(col, ctype, isPredict && moved, triLo, triHi)) { continue; }

    if (isPredict && moved && (ctype == 2u || ctype == 1u)) {
      var gapPrev = 1e9;
      var pN = vec3<f32>(0.0, 1.0, 0.0);
      var sBary = vec3<f32>(1.0 / 3.0);
      var sPt = vec3<f32>(0.0);
      var sweptHit = false;
      if (ctype == 2u) {
        // Conservative swept bounding-sphere & 4-endpoint plane-slab early-out before closest_tri_segment
        let colMove = max(length(col.p0.xyz - col.prevP0.xyz), length(col.p1.xyz - col.prevP1.xyz));
        let pAbEarly = col.prevP1.xyz - col.prevP0.xyz;
        let pAbEarlySq = dot(pAbEarly, pAbEarly);
        let pTEarly = select(0.0, clamp(dot(triCenter - col.prevP0.xyz, pAbEarly) / pAbEarlySq, 0.0, 1.0), pAbEarlySq > 1e-12);
        let pDiff = triCenter - (col.prevP0.xyz + pTEarly * pAbEarly);
        let pMaxR = triRad + col.info.w + maxDisp + colMove + minGap + 1e-4;
        if (dot(pDiff, pDiff) >= pMaxR * pMaxR) { continue; }
        if (faceNLen > 1e-8) {
          let sR = col.info.w + maxDisp + minGap + 1e-4;
          let sp0 = dot(col.prevP0.xyz - p0, invFaceN);
          let sp1 = dot(col.prevP1.xyz - p0, invFaceN);
          let sc0 = dot(col.p0.xyz - p0, invFaceN);
          let sc1 = dot(col.p1.xyz - p0, invFaceN);
          if ((sp0 > sR && sp1 > sR && sc0 > sR && sc1 > sR) ||
              (sp0 < -sR && sp1 < -sR && sc0 < -sR && sc1 < -sR)) { continue; }
        }
        let maxPrevR = col.info.w + maxDisp + colMove + minGap + 1e-4;
        let res = closest_tri_segment(p0, p1, p2, col.prevP0.xyz, col.prevP1.xyz, maxPrevR * maxPrevR);
        if (res.distSq >= maxPrevR * maxPrevR) { continue; }
        let d = sqrt(max(res.distSq, 0.0));
        gapPrev = d - col.info.w;
        sBary = res.bary;
        if (gapPrev > -0.5 * col.info.w) {
          let ePt = sBary.x * end0 + sBary.y * end1 + sBary.z * end2;
          let curAb = col.p1.xyz - col.p0.xyz;
          let curC = col.p0.xyz + res.segT * curAb;
          let rVec = res.triPt - res.segPt;
          let dRel = (ePt - res.triPt) - (curC - res.segPt);
          let dRelSq = dot(dRel, dRel);
          let tau = select(0.0, clamp(-dot(rVec, dRel) / dRelSq, 0.0, 1.0), dRelSq > 1e-12);
          let q = rVec + tau * dRel;
          let thr = col.info.w + minGap;
          let curAbSq = dot(curAb, curAb);
          let tNext = select(0.0, clamp(dot(ePt - col.p0.xyz, curAb) / curAbSq, 0.0, 1.0), curAbSq > 1e-12);
          let curCNext = col.p0.xyz + tNext * curAb;
          let ne = ePt - curCNext;
          if (d > 1e-6) { pN = rVec / d; }
          let pAb = col.prevP1.xyz - col.prevP0.xyz;
          let pAbSq = dot(pAb, pAb);
          if (pAbSq > 1e-12 && curAbSq > 1e-12) {
            pN = rotate_shortest_arc(pAb / sqrt(pAbSq), curAb / sqrt(curAbSq), pN);
          }
          var useC = curC;
          if (curAbSq > 1e-12 && tNext > 1e-4 && tNext < 0.9999) {
            let curAxis = curAb / sqrt(curAbSq);
            let nPerp = pN - dot(pN, curAxis) * curAxis;
            let nPerpLen = length(nPerp);
            if (nPerpLen > 1e-3) {
              pN = nPerp / nPerpLen;
              useC = curCNext;
            }
          }
          sPt = useC + pN * col.info.w;
          if (gapPrev > minGap) {
            let insideNext = dot(ne, ne) < thr * thr;
            let tunneled = (dot(q, q) < thr * thr) && (dot(pN, ePt - useC) < 0.0);
            sweptHit = insideNext || tunneled;
          } else {
            let sNext = dot(pN, ePt - sPt) - minGap;
            sweptHit = sNext < gapPrev - 1e-4;
          }
        }
      } else {
        let cl = triangle_closest_point(p0, p1, p2, col.prevP0.xyz);
        let rVec = cl.point - col.prevP0.xyz;
        let d = length(rVec);
        gapPrev = d - col.info.w;
        sBary = cl.bary;
        if (gapPrev > -0.5 * col.info.w) {
          let ePt = sBary.x * end0 + sBary.y * end1 + sBary.z * end2;
          let dRel = (ePt - cl.point) - (col.p0.xyz - col.prevP0.xyz);
          let dRelSq = dot(dRel, dRel);
          let tau = select(0.0, clamp(-dot(rVec, dRel) / dRelSq, 0.0, 1.0), dRelSq > 1e-12);
          let q = rVec + tau * dRel;
          let thr = col.info.w + minGap;
          let ne = ePt - col.p0.xyz;
          if (d > 1e-6) { pN = rVec / d; }
          sPt = col.p0.xyz + pN * col.info.w;
          if (gapPrev > minGap) {
            let insideNext = dot(ne, ne) < thr * thr;
            let tunneled = (dot(q, q) < thr * thr) && (dot(pN, ne) < 0.0);
            sweptHit = insideNext || tunneled;
          } else {
            let sNext = dot(pN, ePt - sPt) - minGap;
            sweptHit = sNext < gapPrev - 1e-4;
          }
        }
      }
      if (sweptHit) {
        let ePt = sBary.x * end0 + sBary.y * end1 + sBary.z * end2;
        let curPt = sBary.x * p0 + sBary.y * p1 + sBary.z * p2;
        var sCur = 0.0;
        if (ctype == 2u) {
          let cAb = col.p1.xyz - col.p0.xyz;
          let cAbSq = dot(cAb, cAb);
          let tc = select(0.0, clamp(dot(curPt - col.p0.xyz, cAb) / cAbSq, 0.0, 1.0), cAbSq > 1e-12);
          sCur = length(curPt - (col.p0.xyz + tc * cAb)) - col.info.w;
        } else {
          sCur = length(curPt - col.p0.xyz) - col.info.w;
        }
        let sPrev = gapPrev - minGap;
        let targetS = select(minGap, max(minGap, sPrev * (1.0 - params.gamma)), sCur > minGap);
        let sNext = dot(pN, ePt - sPt) - minGap;
        if (sNext < targetS) {
          let deltaDn = targetS - sNext;
          // Proportional distribution so tilted triangles clear 100% of deltaDn at ePt without
          // pushing vertices that are already outside the supporting half-space.
          // Smooth collar fade for near-zero barycentric weights (bary < 0.02) so FP32/FP64 epsilon
          // weights on far vertices never receive 100% of deltaDn after weighted averaging, while
          // keeping 100% exact clearance across edges, faces, and tilted triangles.
          let m0 = clamp(sBary.x * 50.0, 0.0, 1.0);
          let m1 = clamp(sBary.y * 50.0, 0.0, 1.0);
          let m2 = clamp(sBary.z * 50.0, 0.0, 1.0);
          let r0 = select(0.0, m0 * max(0.0, targetS - (dot(pN, end0 - sPt) - minGap)), free0 && sBary.x > 0.0);
          let r1 = select(0.0, m1 * max(0.0, targetS - (dot(pN, end1 - sPt) - minGap)), free1 && sBary.y > 0.0);
          let r2 = select(0.0, m2 * max(0.0, targetS - (dot(pN, end2 - sPt) - minGap)), free2 && sBary.z > 0.0);
          let rBary = sBary.x * r0 + sBary.y * r1 + sBary.z * r2;
          if (rBary > 1e-9) {
            let sc = min(deltaDn / rBary, 1.0);
            if (r0 > 0.0) { let dv = r0 * sc; if (dv > 1e-9) { accum_vert_corr(t0, sBary.x * dv, dv * pN); } }
            if (r1 > 0.0) { let dv = r1 * sc; if (dv > 1e-9) { accum_vert_corr(t1, sBary.y * dv, dv * pN); } }
            if (r2 > 0.0) { let dv = r2 * sc; if (dv > 1e-9) { accum_vert_corr(t2, sBary.z * dv, dv * pN); } }
          }
        }
        continue;
      }
    }

    var gap = 1e9;
    var normal = invFaceN;
    var bary = vec3<f32>(1.0 / 3.0);

    if (ctype == 2u) {
      let cAb = col.p1.xyz - col.p0.xyz;
      let cAbSq = dot(cAb, cAb);
      let cT = select(0.0, clamp(dot(triCenter - col.p0.xyz, cAb) / cAbSq, 0.0, 1.0), cAbSq > 1e-12);
      let cDiff = triCenter - (col.p0.xyz + cT * cAb);
      let maxHitR = col.info.w + maxDisp + minGap + 1e-4;
      let cMaxR = triRad + maxHitR;
      if (dot(cDiff, cDiff) >= cMaxR * cMaxR) { continue; }
      if (faceNLen > 1e-8) {
        let sd0 = dot(col.p0.xyz - p0, invFaceN);
        let sd1 = dot(col.p1.xyz - p0, invFaceN);
        if ((sd0 > maxHitR && sd1 > maxHitR) || (sd0 < -maxHitR && sd1 < -maxHitR)) { continue; }
      }
      let res = closest_tri_segment(p0, p1, p2, col.p0.xyz, col.p1.xyz, maxHitR * maxHitR);
      if (res.distSq >= maxHitR * maxHitR) { continue; }
      let d = sqrt(max(res.distSq, 0.0));
      gap = d - col.info.w;
      bary = res.bary;
      if (d > 1e-6) {
        normal = (res.triPt - res.segPt) / d;
      } else if (moved) {
        let mv = 0.5 * ((col.p0.xyz + col.p1.xyz) - (col.prevP0.xyz + col.prevP1.xyz));
        let mLen = length(mv);
        if (mLen > 1e-7) { normal = mv / mLen; }
      }
    } else if (ctype == 1u) {
      let sDiff = triCenter - col.p0.xyz;
      let maxHitR = col.info.w + maxDisp + minGap + 1e-4;
      let sMaxR = triRad + maxHitR;
      if (dot(sDiff, sDiff) >= sMaxR * sMaxR) { continue; }
      if (faceNLen > 1e-8 && abs(dot(col.p0.xyz - p0, invFaceN)) > maxHitR) { continue; }
      let cl = triangle_closest_point(p0, p1, p2, col.p0.xyz);
      let sep = cl.point - col.p0.xyz;
      let d = length(sep);
      gap = d - col.info.w;
      bary = cl.bary;
      if (d > 1e-6) {
        normal = sep / d;
      } else if (moved) {
        let mv = col.p0.xyz - col.prevP0.xyz;
        let mLen = length(mv);
        if (mLen > 1e-7) { normal = mv / mLen; }
      }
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

    if (isPredict && moved && (ctype == 2u || ctype == 1u) && gap < minGap) {
      // Secondary swept-CCD fallback at the post-move closest point `bary`: catches diagonal/tangential
      // sweeps across coarse triangles where the old closest point `sBary_prev` missed the shifted
      // collider at T_next while the new closest point `bary` penetrated it.
      let curPt = bary.x * p0 + bary.y * p1 + bary.z * p2;
      let endPt = bary.x * end0 + bary.y * end1 + bary.z * end2;
      var prevC = col.prevP0.xyz;
      var curC = col.p0.xyz;
      var tC = 0.0;
      if (ctype == 2u) {
        let pAb = col.prevP1.xyz - col.prevP0.xyz;
        let pAbSq = dot(pAb, pAb);
        let tP = select(0.0, clamp(dot(curPt - col.prevP0.xyz, pAb) / pAbSq, 0.0, 1.0), pAbSq > 1e-12);
        prevC = col.prevP0.xyz + tP * pAb;
        let cAb = col.p1.xyz - col.p0.xyz;
        let cAbSq = dot(cAb, cAb);
        tC = select(0.0, clamp(dot(endPt - col.p0.xyz, cAb) / cAbSq, 0.0, 1.0), cAbSq > 1e-12);
        curC = col.p0.xyz + tC * cAb;
      }
      let rVec = curPt - prevC;
      let dPrev = length(rVec);
      let gapPrev2 = dPrev - col.info.w;
      if (gapPrev2 > -0.5 * col.info.w) {
        let dRel = (endPt - curPt) - (curC - prevC);
        var pN = normal;
        if (gapPrev2 > minGap) {
          let thr = col.info.w + minGap;
          let qa = dot(dRel, dRel);
          let qb = dot(rVec, dRel);
          let qc = dot(rVec, rVec) - thr * thr;
          var tauHit = 0.0;
          if (qa > 1e-12 && qc > 0.0) {
            let disc = max(qb * qb - qa * qc, 0.0);
            tauHit = clamp((-qb - sqrt(disc)) / qa, 0.0, 1.0);
          }
          let hitVec = rVec + tauHit * dRel;
          let hLen = length(hitVec);
          if (hLen > 1e-6) { pN = hitVec / hLen; }
        } else if (dPrev > 1e-6) {
          pN = rVec / dPrev;
        }
        if (ctype == 2u) {
          let cAb = col.p1.xyz - col.p0.xyz;
          let cAbSq = dot(cAb, cAb);
          if (cAbSq > 1e-12 && tC > 1e-4 && tC < 0.9999) {
            let curAxis = cAb / sqrt(cAbSq);
            let nPerp = pN - dot(pN, curAxis) * curAxis;
            let nPerpLen = length(nPerp);
            if (nPerpLen > 1e-3) { pN = nPerp / nPerpLen; }
          }
        }
        let sPt = curC + pN * col.info.w;
        let sNext = dot(pN, endPt - sPt) - minGap;
        let targetS = minGap;
        let hitCond = select((sNext < gapPrev2 - 1e-4), (sNext < targetS), (gapPrev2 > minGap));
        if (hitCond && sNext < targetS) {
          let deltaDn = targetS - sNext;
          let m0 = clamp(bary.x * 50.0, 0.0, 1.0);
          let m1 = clamp(bary.y * 50.0, 0.0, 1.0);
          let m2 = clamp(bary.z * 50.0, 0.0, 1.0);
          let r0 = select(0.0, m0 * max(0.0, targetS - (dot(pN, end0 - sPt) - minGap)), free0 && bary.x > 0.0);
          let r1 = select(0.0, m1 * max(0.0, targetS - (dot(pN, end1 - sPt) - minGap)), free1 && bary.y > 0.0);
          let r2 = select(0.0, m2 * max(0.0, targetS - (dot(pN, end2 - sPt) - minGap)), free2 && bary.z > 0.0);
          let rBary = bary.x * r0 + bary.y * r1 + bary.z * r2;
          if (rBary > 1e-9) {
            let sc = min(deltaDn / rBary, 1.0);
            if (r0 > 0.0) { let dv = r0 * sc; if (dv > 1e-9) { accum_vert_corr(t0, bary.x * dv, dv * pN); } }
            if (r1 > 0.0) { let dv = r1 * sc; if (dv > 1e-9) { accum_vert_corr(t1, bary.y * dv, dv * pN); } }
            if (r2 > 0.0) { let dv = r2 * sc; if (dv > 1e-9) { accum_vert_corr(t2, bary.z * dv, dv * pN); } }
          }
        }
        continue;
      }
    }

    let s0 = gap - minGap;
    let dp = bary.x * d0 + bary.y * d1 + bary.z * d2;
    let dn = dot(normal, dp);
    var deltaDn = 0.0;
    var allowedDn = 0.0;
    if (isPredict) {
      if (s0 > 0.0 && s0 + dn < 0.0) {
        allowedDn = -s0 * params.gamma;
        deltaDn = allowedDn - dn;
      }
    } else if (s0 + dn < 0.0 && dn < 0.0) {
      let allow = max(max(s0, 0.0) * params.gamma, 1e-4);
      if (dn < -allow) {
        allowedDn = -allow;
        deltaDn = allowedDn - dn;
      }
    }
    if (deltaDn > 0.0) {
      let m0 = clamp(bary.x * 50.0, 0.0, 1.0);
      let m1 = clamp(bary.y * 50.0, 0.0, 1.0);
      let m2 = clamp(bary.z * 50.0, 0.0, 1.0);
      let r0 = select(0.0, m0 * max(0.0, allowedDn - dot(normal, d0)), free0 && bary.x > 0.0);
      let r1 = select(0.0, m1 * max(0.0, allowedDn - dot(normal, d1)), free1 && bary.y > 0.0);
      let r2 = select(0.0, m2 * max(0.0, allowedDn - dot(normal, d2)), free2 && bary.z > 0.0);
      let rBary = bary.x * r0 + bary.y * r1 + bary.z * r2;
      if (rBary > 1e-9) {
        let sc = min(deltaDn / rBary, 1.0);
        if (r0 > 0.0) { let dv = r0 * sc; if (dv > 1e-9) { accum_vert_corr(t0, bary.x * dv, dv * normal); } }
        if (r1 > 0.0) { let dv = r1 * sc; if (dv > 1e-9) { accum_vert_corr(t1, bary.y * dv, dv * normal); } }
        if (r2 > 0.0) { let dv = r2 * sc; if (dv > 1e-9) { accum_vert_corr(t2, bary.z * dv, dv * normal); } }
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
    let corr = vec3<f32>(cx, cy, cz) / wSum;
    let cpLen = length(corr);
    var nextD = dispBuf[i].xyz + corr;
    let curVec = candPin[i];
    let cur = curVec.xyz;
    let flags = bitcast<u32>(curVec.w);
    // Re-enforce static plane colliders so downward triangle-surface pushes never drive vertices underground
    if (params.numColliders > 0u) {
      let bIdx = (flags >> 16u) & 0x0fffu;
      let cullBase = bIdx * CULL_STRIDE;
      let cullCount = bodyCull[cullBase];
      if (cullCount != 0u) {
        let minGap = 1e-5;
        let isOverflow = cullCount == CULL_OVERFLOW;
        let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
        let loopCount = select(cullCount, params.numColliders, isOverflow);
        for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
          let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
          let cInfo = colliders[cIdx].info;
          if (u32(cInfo.x + 0.5) != 0u) { continue; }
          let cP0 = colliders[cIdx].p0;
          if (isOverflow && (cInfo.y < 0.5 || !filters_match(bFilter, bitcast<u32>(cP0.w)))) { continue; }
          let col = colliders[cIdx];
          if (collider_moved(col)) { continue; }
          let n = cP0.xyz;
          let gap = dot(cur, n) - col.p1.x;
          let s0 = gap - minGap;
          let effGap = select(gap, s0, s0 > 0.0);
          let dn = dot(n, nextD);
          if ((effGap > 0.0 && effGap + dn < 0.0) || (effGap <= 0.0 && dn < 0.0)) {
            let allowedDn = select(0.0, -effGap * params.gamma, effGap > 0.0);
            let blocked = allowedDn - dn;
            nextD = nextD + blocked * n;
            if (params.isPredict != 0u && cpLen > 1e-7) {
              let cpDot = dot(corr, n);
              if (cpDot < -0.25 * cpLen) {
                let cpTan = corr - cpDot * n;
                let tLen = length(cpTan);
                if (tLen > 0.08 * cpLen) {
                  let addT = min(blocked, cpLen - tLen);
                  if (addT > 0.0) {
                    nextD = nextD + (addT / tLen) * cpTan;
                  }
                }
              }
            }
          }
        }
      }
    }
    let kinTag = select(dispBuf[i].w, 1.0, params.isPredict != 0u);
    dispBuf[i] = vec4<f32>(nextD, kinTag);
    if (params.isPredict != 0u) {
      proposed[i] = vec4<f32>(cur + nextD, 1.0);
    }
  }
  atomicStore(&surfCorrU32[base + 0u], 0u);
  atomicStore(&surfCorrU32[base + 1u], 0u);
  atomicStore(&surfCorrU32[base + 2u], 0u);
  atomicStore(&surfCorrU32[base + 3u], 0u);
}

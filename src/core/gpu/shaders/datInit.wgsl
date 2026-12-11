// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Adapted from Newton / zhojyu/nedo DAT projection & analytic collider truncation.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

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
@group(0) @binding(2) var<storage, read_write> proposed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(4) var<storage, read_write> dispBuf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> fractionsU32: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> bodyCull: array<u32>;

const CULL_STRIDE: u32 = 128u;
const CULL_OVERFLOW: u32 = 0xffffffffu;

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

struct SweptSupport {
  hit: bool,
  gapPrev: f32,
  normal: vec3<f32>,
  surfPt: vec3<f32>,
}

fn eval_cyl_local_gap(p: vec3<f32>, r: f32, hh: f32) -> f32 {
  let rd = length(p.xz) - r;
  let yd = abs(p.y) - hh;
  if (rd > 0.0 || yd > 0.0) {
    return length(vec2<f32>(max(rd, 0.0), max(yd, 0.0)));
  }
  return max(rd, yd);
}

fn eval_box_local_gap(p: vec3<f32>, h: vec3<f32>) -> f32 {
  let q = abs(p) - h;
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    return length(max(q, vec3<f32>(0.0)));
  }
  return max(q.x, max(q.y, q.z));
}

fn eval_swept_support(c: AnalyticCollider, p: vec3<f32>, d: vec3<f32>, minGap: f32) -> SweptSupport {
  let ctype = u32(c.info.x + 0.5);
  let endPt = p + d;
  if (ctype == 0u) {
    let gapPrev = dot(p, c.prevP0.xyz) - c.prevP1.x;
    let n = c.p0.xyz;
    let gapNext = dot(endPt, n) - c.p1.x;
    return SweptSupport(gapPrev > minGap && gapNext < minGap, gapPrev, n, n * c.p1.x);
  }
  if (ctype == 1u) {
    let rVec = p - c.prevP0.xyz;
    let lenR = length(rVec);
    let r = c.info.w;
    let gapPrev = lenR - r;
    if (gapPrev <= -0.5 * r) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
    let dRel = d - (c.p0.xyz - c.prevP0.xyz);
    let dRelSq = dot(dRel, dRel);
    let tau = select(0.0, clamp(-dot(rVec, dRel) / dRelSq, 0.0, 1.0), dRelSq > 1e-12);
    let q = rVec + tau * dRel;
    let thr = r + minGap;
    let ne = endPt - c.p0.xyz;
    let n = select(vec3<f32>(0.0, 1.0, 0.0), rVec / lenR, lenR > 1e-7);
    let surfPt = c.p0.xyz + n * r;
    var hit = false;
    if (gapPrev > minGap) {
      let insideNext = dot(ne, ne) < thr * thr;
      let tunneled = (dot(q, q) < thr * thr) && (dot(n, ne) < 0.0);
      hit = insideNext || tunneled;
    } else {
      // Shallowly inside (-0.5*r < gapPrev <= minGap): only push if collider advances deeper
      // along the outward normal so retreating/tangential overlapping capsules never interfere.
      let sNext = dot(n, endPt - surfPt) - minGap;
      hit = sNext < gapPrev - 1e-4;
    }
    if (!hit) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
    return SweptSupport(true, gapPrev, n, surfPt);
  }
  if (ctype == 2u) {
    let pAb = c.prevP1.xyz - c.prevP0.xyz;
    let pAbSq = dot(pAb, pAb);
    let t = select(0.0, clamp(dot(p - c.prevP0.xyz, pAb) / pAbSq, 0.0, 1.0), pAbSq > 1e-12);
    let prevC = c.prevP0.xyz + t * pAb;
    let rVec = p - prevC;
    let lenR = length(rVec);
    let r = c.info.w;
    let gapPrev = lenR - r;
    if (gapPrev <= -0.5 * r) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
    let curAb = c.p1.xyz - c.p0.xyz;
    let curC = c.p0.xyz + t * curAb;
    let dRel = d - (curC - prevC);
    let dRelSq = dot(dRel, dRel);
    let tau = select(0.0, clamp(-dot(rVec, dRel) / dRelSq, 0.0, 1.0), dRelSq > 1e-12);
    let q = rVec + tau * dRel;
    let thr = r + minGap;
    let curAbSq = dot(curAb, curAb);
    let tNext = select(0.0, clamp(dot(endPt - c.p0.xyz, curAb) / curAbSq, 0.0, 1.0), curAbSq > 1e-12);
    let curCNext = c.p0.xyz + tNext * curAb;
    let ne = endPt - curCNext;
    var n = select(vec3<f32>(0.0, 1.0, 0.0), rVec / lenR, lenR > 1e-7);
    if (pAbSq > 1e-12 && curAbSq > 1e-12) {
      n = rotate_shortest_arc(pAb / sqrt(pAbSq), curAb / sqrt(curAbSq), n);
    }
    var useC = curC;
    if (curAbSq > 1e-12 && tNext > 1e-4 && tNext < 0.9999) {
      let curAxis = curAb / sqrt(curAbSq);
      let nPerp = n - dot(n, curAxis) * curAxis;
      let nPerpLen = length(nPerp);
      if (nPerpLen > 1e-3) {
        n = nPerp / nPerpLen;
        useC = curCNext;
      }
    }
    let surfPt = useC + n * r;
    var hit = false;
    if (gapPrev > minGap) {
      let insideNext = dot(ne, ne) < thr * thr;
      let tunneled = (dot(q, q) < thr * thr) && (dot(n, endPt - useC) < 0.0);
      hit = insideNext || tunneled;
    } else {
      let sNext = dot(n, endPt - surfPt) - minGap;
      hit = sNext < gapPrev - 1e-4;
    }
    if (!hit) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
    return SweptSupport(true, gapPrev, n, surfPt);
  }
  if (ctype == 4u) {
    let l0 = quat_rotate(quat_conj(c.prevQuat), p - c.prevP0.xyz);
    let r = c.info.w;
    let hh = c.prevP1.x;
    let rLen = length(l0.xz);
    let radDist = rLen - r;
    let yDist = abs(l0.y) - hh;
    if (!(radDist > 0.0 || yDist > 0.0)) {
      return SweptSupport(false, max(radDist, yDist), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0));
    }
    let outR = max(radDist, 0.0);
    let outY = max(yDist, 0.0);
    let gapPrev = length(vec2<f32>(outR, outY));
    if (gapPrev <= minGap) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
    let rDir = select(vec2<f32>(1.0, 0.0), l0.xz / rLen, rLen > 1e-7);
    let sy = select(1.0, -1.0, l0.y < 0.0);
    let rawN = vec3<f32>(rDir.x * outR, sy * outY, rDir.y * outR);
    let localN = select(vec3<f32>(0.0, sy, 0.0), rawN / gapPrev, gapPrev > 1e-7);
    let l1 = quat_rotate(quat_conj(c.quat), endPt - c.p0.xyz);
    let insideNext = eval_cyl_local_gap(l1, r, hh) < minGap;
    let midHit = (eval_cyl_local_gap(mix(l0, l1, 0.25), r, hh) < minGap)
              || (eval_cyl_local_gap(mix(l0, l1, 0.5), r, hh) < minGap)
              || (eval_cyl_local_gap(mix(l0, l1, 0.75), r, hh) < minGap);
    if (!(insideNext || (midHit && dot(localN, l1) < 0.0))) {
      return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0));
    }
    let clR = min(rLen, r);
    let closestLocal = vec3<f32>(rDir.x * clR, clamp(l0.y, -hh, hh), rDir.y * clR);
    return SweptSupport(true, gapPrev, quat_rotate(c.quat, localN), c.p0.xyz + quat_rotate(c.quat, closestLocal));
  }
  // Box
  let l0 = quat_rotate(quat_conj(c.prevQuat), p - c.prevP0.xyz);
  let h = c.prevP1.xyz;
  let qv = abs(l0) - h;
  if (!(qv.x > 0.0 || qv.y > 0.0 || qv.z > 0.0)) {
    return SweptSupport(false, max(qv.x, max(qv.y, qv.z)), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0));
  }
  let outside = max(qv, vec3<f32>(0.0));
  let gapPrev = length(outside);
  if (gapPrev <= minGap) { return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0)); }
  let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), l0 < vec3<f32>(0.0));
  let localN = select(vec3<f32>(0.0, 1.0, 0.0), (outside * s) / gapPrev, gapPrev > 1e-7);
  let l1 = quat_rotate(quat_conj(c.quat), endPt - c.p0.xyz);
  let insideNext = eval_box_local_gap(l1, h) < minGap;
  let midHit = (eval_box_local_gap(mix(l0, l1, 0.25), h) < minGap)
            || (eval_box_local_gap(mix(l0, l1, 0.5), h) < minGap)
            || (eval_box_local_gap(mix(l0, l1, 0.75), h) < minGap);
  if (!(insideNext || (midHit && dot(localN, l1) < 0.0))) {
    return SweptSupport(false, gapPrev, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0));
  }
  let closestLocal = clamp(l0, -h, h);
  return SweptSupport(true, gapPrev, quat_rotate(c.quat, localN), c.p0.xyz + quat_rotate(c.quat, closestLocal));
}

fn eval_sdf_gap_normal(c: AnalyticCollider, p: vec3<f32>) -> vec4<f32> {
  let ctype = u32(c.info.x + 0.5);
  if (ctype == 0u) {
    let n = c.p0.xyz;
    return vec4<f32>(n, dot(p, n) - c.p1.x);
  }
  if (ctype == 1u) {
    let d = p - c.p0.xyz;
    let l = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / l, l > 1e-7);
    return vec4<f32>(n, l - c.info.w);
  }
  if (ctype == 2u) {
    let ab = c.p1.xyz - c.p0.xyz;
    let abSq = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - c.p0.xyz, ab) / abSq, 0.0, 1.0), abSq > 1e-12);
    let d = p - (c.p0.xyz + t * ab);
    let l = length(d);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), d / l, l > 1e-7);
    return vec4<f32>(n, l - c.info.w);
  }
  if (ctype == 4u) {
    // Finite oriented cylinder (local axis Y, radius = info.w, halfHeight = p1.x)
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
  // Box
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
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let curVec = candPin[i];
  let flags = bitcast<u32>(curVec.w);
  if ((flags & 0x8000u) != 0u) {
    dispBuf[i] = vec4<f32>(0.0);
    atomicStore(&fractionsU32[i], bitcast<u32>(1.0));
    return;
  }
  let cur = curVec.xyz;
  let isPinned = (flags & 1u) != 0u;
  let propVec = proposed[i];
  var d = propVec.xyz - cur;
  var kinDriven = (!isPinned) && (propVec.w > 0.5);

  // Analytic collider anti-tunneling sliding DAT projection (per-body culled & mask-filtered).
  // Predict pass (isPredict != 0): swept supporting half-space projection from T_prev -> T_next
  // with pinch-safe weighted averaging, followed by static T_next sliding clamp.
  if (!isPinned && params.numColliders > 0u) {
    let bIdx = (flags >> 16u) & 0x0fffu;
    let cullBase = bIdx * CULL_STRIDE;
    let cullCount = bodyCull[cullBase];
    if (cullCount != 0u) {
      let minGap = 1e-5;
      let isOverflow = cullCount == CULL_OVERFLOW;
      let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
      let loopCount = select(cullCount, params.numColliders, isOverflow);

      var swPush = vec3<f32>(0.0);
      var swPushLen = 0.0;
      var swColMove = vec3<f32>(0.0);
      var hadSwept = false;
      if (params.isPredict != 0u) {
        let endPt = cur + d;
        let vLo = min(cur, endPt);
        let vHi = max(cur, endPt);
        var swSum = vec3<f32>(0.0);
        var swMoveSum = vec3<f32>(0.0);
        var swW = 0.0;
        var swHits = 0u;
        var hN0 = vec3<f32>(0.0); var hP0 = 0.0;
        var hN1 = vec3<f32>(0.0); var hP1 = 0.0;
        var hN2 = vec3<f32>(0.0); var hP2 = 0.0;
        var hN3 = vec3<f32>(0.0); var hP3 = 0.0;
        for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
          let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
          let col = colliders[cIdx];
          if (isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }
          if (!collider_moved(col)) { continue; }
          let ctype = u32(col.info.x + 0.5);
          if (ctype == 2u) {
            let thr = col.info.w + minGap + 1e-4;
            let cLo = min(min(col.prevP0.xyz, col.prevP1.xyz), min(col.p0.xyz, col.p1.xyz)) - vec3<f32>(thr);
            let cHi = max(max(col.prevP0.xyz, col.prevP1.xyz), max(col.p0.xyz, col.p1.xyz)) + vec3<f32>(thr);
            if (vHi.x < cLo.x || vHi.y < cLo.y || vHi.z < cLo.z || vLo.x > cHi.x || vLo.y > cHi.y || vLo.z > cHi.z) { continue; }
          } else if (ctype == 1u) {
            let thr = col.info.w + minGap + 1e-4;
            let cLo = min(col.prevP0.xyz, col.p0.xyz) - vec3<f32>(thr);
            let cHi = max(col.prevP0.xyz, col.p0.xyz) + vec3<f32>(thr);
            if (vHi.x < cLo.x || vHi.y < cLo.y || vHi.z < cLo.z || vLo.x > cHi.x || vLo.y > cHi.y || vLo.z > cHi.z) { continue; }
          }
          let sw = eval_swept_support(col, cur, d, minGap);
          if (sw.hit) {
            let sCur = eval_sdf_gap_normal(col, cur).w;
            let sPrev = sw.gapPrev - minGap;
            let targetS = select(minGap, max(minGap, sPrev * (1.0 - params.gamma)), sCur > minGap);
            let sNext = dot(sw.normal, endPt - sw.surfPt) - minGap;
            if (sNext < targetS) {
              let push = targetS - sNext;
              swSum = swSum + (push * push) * sw.normal;
              let cMove = select(
                col.p0.xyz - col.prevP0.xyz,
                0.5 * ((col.p0.xyz + col.p1.xyz) - (col.prevP0.xyz + col.prevP1.xyz)),
                ctype == 2u,
              );
              swMoveSum = swMoveSum + push * cMove;
              swW = swW + push;
              if (swHits == 0u) { hN0 = sw.normal; hP0 = push; }
              else if (swHits == 1u) { hN1 = sw.normal; hP1 = push; }
              else if (swHits == 2u) { hN2 = sw.normal; hP2 = push; }
              else if (swHits == 3u) { hN3 = sw.normal; hP3 = push; }
              swHits = swHits + 1u;
            }
          }
        }
        if (swW > 0.0) {
          var effW = swW;
          if (swHits >= 2u) {
            // Exact orthogonal-corner (e.g. shin + foot ankle) support: divide by projected weight
            // sum(push_k * max(dot(n_k, u), 0)^2) clamped >= 0.35 * swW so parallel hits stay 1x,
            // 90-deg L-corners reach 100% clearance along both normals, and opposing pinches cancel.
            let swLen = length(swSum);
            if (swLen > 1e-8) {
              let u = swSum / swLen;
              var projW = 0.0;
              if (swHits <= 4u) {
                let c0 = max(dot(hN0, u), 0.0); projW = projW + hP0 * c0 * c0;
                let c1 = max(dot(hN1, u), 0.0); projW = projW + hP1 * c1 * c1;
                if (swHits >= 3u) { let c2 = max(dot(hN2, u), 0.0); projW = projW + hP2 * c2 * c2; }
                if (swHits >= 4u) { let c3 = max(dot(hN3, u), 0.0); projW = projW + hP3 * c3 * c3; }
              } else {
                for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
                  let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
                  let col = colliders[cIdx];
                  if (isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }
                  if (!collider_moved(col)) { continue; }
                  let sw = eval_swept_support(col, cur, d, minGap);
                  if (sw.hit) {
                    let sCur = eval_sdf_gap_normal(col, cur).w;
                    let sPrev = sw.gapPrev - minGap;
                    let targetS = select(minGap, max(minGap, sPrev * (1.0 - params.gamma)), sCur > minGap);
                    let sNext = dot(sw.normal, endPt - sw.surfPt) - minGap;
                    if (sNext < targetS) {
                      let push = targetS - sNext;
                      let c = max(dot(sw.normal, u), 0.0);
                      projW = projW + push * c * c;
                    }
                  }
                }
              }
              effW = max(projW, 0.35 * swW);
            }
          }
          swPush = swSum / effW;
          swPushLen = length(swPush);
          swColMove = swMoveSum / swW;
          hadSwept = true;
          d = d + swPush;
        }
      }

      if (dot(d, d) > 0.0) {
        let dMax = length(d) + minGap + 1e-5;
        var hasPlane = false;
        // Phase 0: non-plane colliders first (defers planes to Phase 1 so no capsule/sphere/box/cylinder
        // can push a vertex through an earlier-indexed floor or wall plane).
        for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
          let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
          let cInfo = colliders[cIdx].info;
          let cP0 = colliders[cIdx].p0;
          if (isOverflow && (cInfo.y < 0.5 || !filters_match(bFilter, bitcast<u32>(cP0.w)))) { continue; }
          let ctype = u32(cInfo.x + 0.5);
          if (ctype == 0u) {
            hasPlane = true;
            continue;
          }
          let cP1 = colliders[cIdx].p1;
          if (ctype == 2u) {
            let thr = cInfo.w + dMax;
            let lo = min(cP0.xyz, cP1.xyz) - vec3<f32>(thr);
            let hi = max(cP0.xyz, cP1.xyz) + vec3<f32>(thr);
            if (cur.x < lo.x || cur.y < lo.y || cur.z < lo.z || cur.x > hi.x || cur.y > hi.y || cur.z > hi.z) { continue; }
          } else if (ctype == 1u) {
            let dv = cur - cP0.xyz;
            let thr = cInfo.w + dMax;
            if (dot(dv, dv) >= thr * thr) { continue; }
          } else if (ctype == 3u) {
            let dv = cur - cP0.xyz;
            let thr = length(cP1.xyz) + dMax;
            if (dot(dv, dv) >= thr * thr) { continue; }
          } else {
            let dv = cur - cP0.xyz;
            let thr = sqrt(cInfo.w * cInfo.w + cP1.x * cP1.x) + dMax;
            if (dot(dv, dv) >= thr * thr) { continue; }
          }
          let col = colliders[cIdx];
          let gn = eval_sdf_gap_normal(col, cur);
          let s0 = gn.w - minGap;
          let dn = dot(gn.xyz, d);
          if (params.isPredict != 0u) {
            let isStaticCol = !collider_moved(col);
            let effGap = select(s0, select(gn.w, s0, s0 > 0.0), isStaticCol);
            if ((effGap > 0.0 && effGap + dn < 0.0) || (isStaticCol && effGap <= 0.0 && dn < 0.0)) {
              let allowedDn = select(0.0, -effGap * params.gamma, effGap > 0.0);
              let blocked = allowedDn - dn;
              d = d + blocked * gn.xyz;
              if (swPushLen > 1e-7 && isStaticCol) {
                let swDot = dot(swPush, gn.xyz);
                if (swDot < -0.25 * swPushLen) {
                  let swTan = swPush - swDot * gn.xyz;
                  let tLen = length(swTan);
                  if (tLen > 0.08 * swPushLen) {
                    let addT = min(blocked, swPushLen - tLen);
                    if (addT > 0.0) {
                      d = d + (addT / tLen) * swTan;
                    }
                  } else {
                    let mvTan = swColMove - dot(swColMove, gn.xyz) * gn.xyz;
                    let mvLen = length(mvTan);
                    if (mvLen > 1e-6) {
                      let addT = min(blocked, mvLen);
                      d = d + (addT / mvLen) * mvTan;
                    }
                  }
                }
              }
            }
          } else if (s0 + dn < 0.0 && dn < 0.0) {
            let allow = max(max(s0, 0.0) * params.gamma, 1e-4);
            if (dn < -allow) {
              d = d + ((-allow) - dn) * gn.xyz;
            }
          }
        }
        // Phase 1: plane boundaries (floors/walls) enforced last
        if (hasPlane) {
          for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
            let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
            let cInfo = colliders[cIdx].info;
            if (u32(cInfo.x + 0.5) != 0u) { continue; }
            let cP0 = colliders[cIdx].p0;
            if (isOverflow && (cInfo.y < 0.5 || !filters_match(bFilter, bitcast<u32>(cP0.w)))) { continue; }
            let col = colliders[cIdx];
            let n = cP0.xyz;
            let gap = dot(cur, n) - col.p1.x;
            let s0 = gap - minGap;
            let dn = dot(n, d);
            if (params.isPredict != 0u) {
              let isStaticCol = !collider_moved(col);
              let effGap = select(s0, select(gap, s0, s0 > 0.0), isStaticCol);
              if ((effGap > 0.0 && effGap + dn < 0.0) || (isStaticCol && effGap <= 0.0 && dn < 0.0)) {
                let allowedDn = select(0.0, -effGap * params.gamma, effGap > 0.0);
                let blocked = allowedDn - dn;
                d = d + blocked * n;
                if (swPushLen > 1e-7 && isStaticCol) {
                  let swDot = dot(swPush, n);
                  if (swDot < -0.25 * swPushLen) {
                    let swTan = swPush - swDot * n;
                    let tLen = length(swTan);
                    if (tLen > 0.08 * swPushLen) {
                      let addT = min(blocked, swPushLen - tLen);
                      if (addT > 0.0) {
                        d = d + (addT / tLen) * swTan;
                      }
                    } else {
                      let mvTan = swColMove - dot(swColMove, n) * n;
                      let mvLen = length(mvTan);
                      if (mvLen > 1e-6) {
                        let addT = min(blocked, mvLen);
                        d = d + (addT / mvLen) * mvTan;
                      }
                    }
                  }
                }
              }
            } else if (s0 + dn < 0.0 && dn < 0.0) {
              let allow = max(max(s0, 0.0) * params.gamma, 1e-4);
              if (dn < -allow) {
                d = d + ((-allow) - dn) * n;
              }
            }
          }
        }
      }

      if (hadSwept) {
        kinDriven = true;
        // Persist post-clamp target + kinematic-driver tag (.w = 1.0) so subsequent predict DAT sweeps
        // (sw = 1, 2) never pull underground and continue carrying adjacent folded cloth layers cleanly.
        proposed[i] = vec4<f32>(cur + d, 1.0);
      }
    }
  }

  dispBuf[i] = vec4<f32>(d, select(0.0, 1.0, kinDriven));
  atomicStore(&fractionsU32[i], bitcast<u32>(1.0));
}

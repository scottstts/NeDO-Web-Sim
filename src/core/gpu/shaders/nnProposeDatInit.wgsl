// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Fused nn_propose + dat_init pass for solver iterations.
// Eliminates the `proposed` buffer round-trip and 1 compute dispatch per iteration.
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
  // type: 0=plane, 1=sphere, 2=capsule, 3=box, 4=cylinder; enabled: 0/1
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
@group(0) @binding(2) var<storage, read> direction: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> groupState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> pinTargets: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(6) var<storage, read_write> dispBuf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> fractionsU32: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> bodyCull: array<u32>;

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
  // Box (ctype == 3u)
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
fn nn_propose_dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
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

  var d: vec3<f32>;
  if (isPinned) {
    d = pinTargets[i].xyz - cur;
  } else {
    let g = (flags >> 1u) & 0x3fffu;
    let stepScale = exp(groupState[g].xyz);
    d = stepScale * direction[i].xyz;
  }

  // Analytic collider anti-tunneling sliding DAT projection (normal-only clamp preserves tangential rolling)
  if (!isPinned && dot(d, d) > 0.0 && params.numColliders > 0u) {
    let bIdx = (flags >> 16u) & 0x0fffu;
    let cullBase = bIdx * CULL_STRIDE;
    let cullCount = bodyCull[cullBase];
    let minGap = 1e-5;
    let isOverflow = cullCount == CULL_OVERFLOW;
    let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
    let loopCount = select(cullCount, params.numColliders, isOverflow);
    // Normal-only projection strictly shrinks |d|, so dMax is a sound upper bound across the entire loop
    let dMax = length(d) + minGap + 1e-5;
    var hasPlane = false;
    // Phase 0: non-plane colliders first (defers planes so no collider pushes vertices through a floor/wall plane)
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
      if (s0 + dn < 0.0 && dn < 0.0) {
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
        let n = cP0.xyz;
        let s0 = dot(cur, n) - colliders[cIdx].p1.x - minGap;
        let dn = dot(n, d);
        if (s0 + dn < 0.0 && dn < 0.0) {
          let allow = max(max(s0, 0.0) * params.gamma, 1e-4);
          if (dn < -allow) {
            d = d + ((-allow) - dn) * n;
          }
        }
      }
    }
  }

  dispBuf[i] = vec4<f32>(d, 0.0);
  atomicStore(&fractionsU32[i], bitcast<u32>(1.0));
}

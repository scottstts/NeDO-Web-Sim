// Surface-triangle analytic SDF contact gradient & Coulomb friction for non-plane colliders.
// Prevents thin capsules, rods, pegs, boxes, cylinders, and small spheres from skewering
// through the interior of coarse cloth or tetrahedral surface triangles.
// Skips infinite planes (ctype == 0) because convexity guarantees the minimum is at a vertex.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct VertexGradParams {
  invDt2: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,
  bodyContactRadius: f32,
  bodyContactStiffness: f32,
  frictionSmooth: f32,
  numVerts: u32,
  numColliders: u32,
  numSurfFaces: u32,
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

@group(0) @binding(0) var<uniform> vParams: VertexGradParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vertProps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(6) var<storage, read> bodyCull: array<u32>;
@group(0) @binding(7) var<storage, read_write> gradU32: array<atomic<u32>>;

const CULL_STRIDE: u32 = 32u;
const CULL_OVERFLOW: u32 = 0xffffffffu;

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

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
  if (a <= 1e-12 && e <= 1e-12) {
    return vec2<f32>(0.0, 0.0);
  }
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
        // Parallel / nearly-parallel segments: pick midpoint of overlapping interval for symmetric, deterministic contact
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

fn closest_tri_segment(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, s0: vec3<f32>, s1: vec3<f32>) -> TriSegResult {
  // Check direct interior intersection first (segment piercing triangle plane)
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

  // Evaluate all 5 convex-boundary candidates and blend near-ties smoothly so parallel bars
  // across a triangle have a symmetric, C^1-continuous contact point with zero 1-ULP edge flipping.
  var candBary: array<vec3<f32>, 5>;
  var candTp: array<vec3<f32>, 5>;
  var candSp: array<vec3<f32>, 5>;
  var candT: array<f32, 5>;
  var candD2: array<f32, 5>;

  let c0 = triangle_closest_point(a, b, c, s0);
  candBary[0] = c0.bary; candTp[0] = c0.point; candSp[0] = s0; candT[0] = 0.0;
  candD2[0] = dot(c0.point - s0, c0.point - s0);

  let c1 = triangle_closest_point(a, b, c, s1);
  candBary[1] = c1.bary; candTp[1] = c1.point; candSp[1] = s1; candT[1] = 1.0;
  candD2[1] = dot(c1.point - s1, c1.point - s1);

  {
    let st = seg_seg_params(a, b, s0, s1);
    let tp = a + st.x * ab;
    let sp = s0 + st.y * sd;
    candBary[2] = vec3<f32>(1.0 - st.x, st.x, 0.0); candTp[2] = tp; candSp[2] = sp; candT[2] = st.y;
    candD2[2] = dot(tp - sp, tp - sp);
  }
  {
    let st = seg_seg_params(b, c, s0, s1);
    let tp = b + st.x * (c - b);
    let sp = s0 + st.y * sd;
    candBary[3] = vec3<f32>(0.0, 1.0 - st.x, st.x); candTp[3] = tp; candSp[3] = sp; candT[3] = st.y;
    candD2[3] = dot(tp - sp, tp - sp);
  }
  {
    let st = seg_seg_params(c, a, s0, s1);
    let tp = c + st.x * (a - c);
    let sp = s0 + st.y * sd;
    candBary[4] = vec3<f32>(st.x, 0.0, 1.0 - st.x); candTp[4] = tp; candSp[4] = sp; candT[4] = st.y;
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
  var outT = 0.0;
  for (var k = 0u; k < 5u; k = k + 1u) {
    let diff = candD2[k] - minD2;
    if (diff < band) {
      let w = 1.0 - diff / band;
      wSum = wSum + w;
      outBary = outBary + w * candBary[k];
      outTp = outTp + w * candTp[k];
      outSp = outSp + w * candSp[k];
      outT = outT + w * candT[k];
    }
  }
  let invW = 1.0 / max(wSum, 1e-12);
  outBary = outBary * invW;
  outTp = outTp * invW;
  outSp = outSp * invW;
  outT = outT * invW;
  return TriSegResult(outBary, outTp, outSp, outT, dot(outTp - outSp, outTp - outSp));
}

struct SdfSample {
  gap: f32,
  normal: vec3<f32>,
  disp: vec3<f32>,
}

fn eval_box_or_cyl_sdf(c: AnalyticCollider, p: vec3<f32>, ctype: u32) -> SdfSample {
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
    var closestLocal = vec3<f32>(0.0);
    if (radDist > 0.0 || yDist > 0.0) {
      let outR = max(radDist, 0.0);
      let outY = max(yDist, 0.0);
      gap = length(vec2<f32>(outR, outY));
      let rawN = vec3<f32>(rDir.x * outR, sy * outY, rDir.y * outR);
      localN = select(vec3<f32>(0.0, sy, 0.0), rawN / gap, gap > 1e-7);
      let clR = min(rLen, r);
      closestLocal = vec3<f32>(rDir.x * clR, clamp(localP.y, -hh, hh), rDir.y * clR);
    } else if (radDist >= yDist) {
      gap = radDist;
      localN = vec3<f32>(rDir.x, 0.0, rDir.y);
      closestLocal = vec3<f32>(rDir.x * r, localP.y, rDir.y * r);
    } else {
      gap = yDist;
      localN = vec3<f32>(0.0, sy, 0.0);
      closestLocal = vec3<f32>(localP.x, sy * hh, localP.z);
    }
    let worldN = quat_rotate(c.quat, localN);
    let curW = c.p0.xyz + quat_rotate(c.quat, closestLocal);
    let prevW = c.prevP0.xyz + quat_rotate(c.prevQuat, closestLocal);
    return SdfSample(gap, worldN, curW - prevW);
  }
  // Box (ctype == 3u)
  let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
  let h = c.p1.xyz;
  let q = abs(localP) - h;
  var gap = 0.0;
  var localN = vec3<f32>(0.0, 1.0, 0.0);
  var closestLocal = clamp(localP, -h, h);
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    let outside = max(q, vec3<f32>(0.0));
    gap = length(outside);
    let s = select(vec3<f32>(1.0), vec3<f32>(-1.0), localP < vec3<f32>(0.0));
    localN = select(vec3<f32>(0.0, 1.0, 0.0), (outside * s) / gap, gap > 1e-7);
  } else if (q.x >= q.y && q.x >= q.z) {
    gap = q.x;
    let sx = select(1.0, -1.0, localP.x < 0.0);
    localN = vec3<f32>(sx, 0.0, 0.0);
    closestLocal.x = sx * h.x;
  } else if (q.y >= q.z) {
    gap = q.y;
    let sy = select(1.0, -1.0, localP.y < 0.0);
    localN = vec3<f32>(0.0, sy, 0.0);
    closestLocal.y = sy * h.y;
  } else {
    gap = q.z;
    let sz = select(1.0, -1.0, localP.z < 0.0);
    localN = vec3<f32>(0.0, 0.0, sz);
    closestLocal.z = sz * h.z;
  }
  let worldN = quat_rotate(c.quat, localN);
  let curW = c.p0.xyz + quat_rotate(c.quat, closestLocal);
  let prevW = c.prevP0.xyz + quat_rotate(c.prevQuat, closestLocal);
  return SdfSample(gap, worldN, curW - prevW);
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
fn analytic_surface_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= vParams.numSurfFaces || vParams.bodyContactStiffness <= 0.0 || vParams.numColliders == 0u) {
    return;
  }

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

  let p0 = c0.xyz;
  let p1 = candPin[t1].xyz;
  let p2 = candPin[t2].xyz;
  let prev0 = posMass[t0].xyz;
  let prev1 = posMass[t1].xyz;
  let prev2 = posMass[t2].xyz;

  let vp = vertProps[t0];
  let r = select(vParams.bodyContactRadius, vp.w, vp.w > 0.0);
  let k = vParams.bodyContactStiffness;
  let vFric = vp.y;

  let isOverflow = cullCount == CULL_OVERFLOW;
  let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
  let loopCount = select(cullCount, vParams.numColliders, isOverflow);

  // Outward unit face normal fallback when a capsule axis intersects the face plane directly
  let rawFaceN = cross(p1 - p0, p2 - p0);
  let faceNLen = length(rawFaceN);
  let invFaceN = select(vec3<f32>(0.0, 1.0, 0.0), -rawFaceN / faceNLen, faceNLen > 1e-8);

  var g0 = vec3<f32>(0.0);
  var g1 = vec3<f32>(0.0);
  var g2 = vec3<f32>(0.0);

  for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
    let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
    let col = colliders[cIdx];
    if (isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }

    let ctype = u32(col.info.x + 0.5);
    // Infinite planes always attain minimum SDF at a triangle vertex; skip completely.
    if (ctype == 0u) { continue; }

    var hit = false;
    var weight = 1.0;
    var bary = vec3<f32>(1.0 / 3.0);
    var gap = 1e9;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var disp = vec3<f32>(0.0);

    if (ctype == 2u) {
      // Exact triangle-to-capsule-segment closest point
      let res = closest_tri_segment(p0, p1, p2, col.p0.xyz, col.p1.xyz);
      let d = sqrt(max(res.distSq, 0.0));
      gap = d - col.info.w;
      if (gap < r) {
        // C^1 collar fade near vertices (already handled by energyVertex) while giving 100% strength
        // across edges (maxBary <= 0.90) and face interiors where thin rods could pierce a face
        let maxBary = max(res.bary.x, max(res.bary.y, res.bary.z));
        if (maxBary < 0.99) {
          let u = clamp((0.99 - maxBary) / 0.09, 0.0, 1.0);
          weight = u * u * (3.0 - 2.0 * u);
          hit = weight > 0.0;
          bary = res.bary;
          normal = select(invFaceN, (res.triPt - res.segPt) / d, d > 1e-6);
          let rad = col.info.w;
          let radLocal = quat_rotate(quat_conj(col.quat), normal * rad);
          let prevC = col.prevP0.xyz + res.segT * (col.prevP1.xyz - col.prevP0.xyz);
          let prevSurf = prevC + quat_rotate(col.prevQuat, radLocal);
          let curSurf = res.segPt + normal * rad;
          disp = curSurf - prevSurf;
        }
      }
    } else if (ctype == 1u) {
      // Exact triangle-to-sphere closest point
      let cl = triangle_closest_point(p0, p1, p2, col.p0.xyz);
      let sep = cl.point - col.p0.xyz;
      let d = length(sep);
      gap = d - col.info.w;
      if (gap < r) {
        let maxBary = max(cl.bary.x, max(cl.bary.y, cl.bary.z));
        if (maxBary < 0.99) {
          let u = clamp((0.99 - maxBary) / 0.09, 0.0, 1.0);
          weight = u * u * (3.0 - 2.0 * u);
          hit = weight > 0.0;
          bary = cl.bary;
          normal = select(invFaceN, sep / d, d > 1e-6);
          let rad = col.info.w;
          let surfLocal = quat_rotate(quat_conj(col.quat), normal * rad);
          let prevSurf = col.prevP0.xyz + quat_rotate(col.prevQuat, surfLocal);
          let curSurf = col.p0.xyz + normal * rad;
          disp = curSurf - prevSurf;
        }
      }
    } else {
      // Box or Cylinder: only engage when a sharp box edge/corner or cylinder rim pokes strictly
      // deeper into the triangle interior than all 3 vertices (avoids 6x double-counting flat faces!)
      let gV0 = eval_box_or_cyl_sdf(col, p0, ctype).gap;
      let gV1 = eval_box_or_cyl_sdf(col, p1, ctype).gap;
      let gV2 = eval_box_or_cyl_sdf(col, p2, ctype).gap;
      let minVertGap = min(gV0, min(gV1, gV2));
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
        let smp = eval_box_or_cyl_sdf(col, pts[s], ctype);
        if (smp.gap < gap) {
          gap = smp.gap;
          normal = smp.normal;
          disp = smp.disp;
          bary = barys[s];
        }
      }
      if (gap < r && gap < minVertGap - 5e-5) {
        let u = clamp(((minVertGap - gap) - 5e-5) / 2e-4, 0.0, 1.0);
        weight = u * u * (3.0 - 2.0 * u);
        hit = weight > 0.0;
      }
    }

    if (hit) {
      let pen = r - gap;
      // 0.5x stiffness accounts for shared interior edges between adjacent triangles
      let load = (0.5 * k * weight) * (pen / r) * pen;
      var force = -load * normal;
      let muF = min(vFric, col.info.z);
      if (muF > 0.0) {
        let curPt = bary.x * p0 + bary.y * p1 + bary.z * p2;
        let prevPt = bary.x * prev0 + bary.y * prev1 + bary.z * prev2;
        let rel = (curPt - prevPt) - disp;
        force = force + friction_grad(rel, normal, muF * load, vParams.frictionSmooth);
      }
      g0 = g0 + bary.x * force;
      g1 = g1 + bary.y * force;
      g2 = g2 + bary.z * force;
    }
  }

  if (dot(g0, g0) > 0.0) { atomic_add_vec3(t0, g0); }
  if (dot(g1, g1) > 0.0) { atomic_add_vec3(t1, g1); }
  if (dot(g2, g2) > 0.0) { atomic_add_vec3(t2, g2); }
}

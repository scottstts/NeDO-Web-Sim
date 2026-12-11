// GPU per-body swept analytic collider culling, inter-body mask-aware AABB broadphase
// (spatial-hash participation & sleep auto-wake), and hash-refresh transition flagging.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct BroadphaseParams {
  numBodies: u32,
  numVerts: u32,
  numColliders: u32,
  bodyMetaBase: u32,  // offset in hashOffsets where per-body [filter, needsHash] tail starts
  dt: f32,
  aabbPad: f32,
  sleepingEnabled: u32,
  _pad0: u32,
}

struct AnalyticCollider {
  // info: x=type (0=plane,1=sphere,2=capsule,3=box,4=cylinder), y=enabled, z=friction, w=radius
  // p0.w: bitcast<f32>(collisionFilter) where low16=group, high16=mask
  info: vec4<f32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  prevP0: vec4<f32>,
  prevP1: vec4<f32>,
  quat: vec4<f32>,
  prevQuat: vec4<f32>,
}

const CULL_STRIDE: u32 = 128u;
const CULL_MAX_COLS: u32 = 126u;
const CULL_OVERFLOW: u32 = 0xffffffffu;

const META_DISABLED: u32 = 1u;
const META_INACTIVE: u32 = 2u;
const META_ALLOW_SELF: u32 = 4u;

@group(0) @binding(0) var<uniform> params: BroadphaseParams;
@group(0) @binding(1) var<storage, read> bodyAabbs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(3) var<storage, read_write> bodyCull: array<u32>;
@group(0) @binding(4) var<storage, read_write> hashOffsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> refreshFlag: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> wakeSticky: array<u32>;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn filters_match(fA: u32, fB: u32) -> bool {
  let gA = fA & 0xffffu;
  let mA = fA >> 16u;
  let gB = fB & 0xffffu;
  let mB = fB >> 16u;
  return ((gA & mB) != 0u) && ((gB & mA) != 0u);
}

fn collider_swept_aabb_overlaps(col: AnalyticCollider, bLo: vec3<f32>, bHi: vec3<f32>) -> bool {
  let ctype = u32(col.info.x + 0.5);
  if (ctype == 0u) {
    return true;
  }
  var cLo = vec3<f32>(0.0);
  var cHi = vec3<f32>(0.0);
  if (ctype == 1u) {
    let r = vec3<f32>(col.info.w);
    cLo = min(col.p0.xyz, col.prevP0.xyz) - r;
    cHi = max(col.p0.xyz, col.prevP0.xyz) + r;
  } else if (ctype == 2u) {
    let r = vec3<f32>(col.info.w);
    cLo = min(min(col.p0.xyz, col.p1.xyz), min(col.prevP0.xyz, col.prevP1.xyz)) - r;
    cHi = max(max(col.p0.xyz, col.p1.xyz), max(col.prevP0.xyz, col.prevP1.xyz)) + r;
  } else if (ctype == 4u) {
    let r = col.info.w;
    let hh = col.p1.x;
    let aCur = quat_rotate(col.quat, vec3<f32>(0.0, 1.0, 0.0));
    let hCur = abs(aCur) * hh + r * sqrt(max(vec3<f32>(1.0) - aCur * aCur, vec3<f32>(0.0)));
    let aPrev = quat_rotate(col.prevQuat, vec3<f32>(0.0, 1.0, 0.0));
    let hPrev = abs(aPrev) * hh + r * sqrt(max(vec3<f32>(1.0) - aPrev * aPrev, vec3<f32>(0.0)));
    cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
    cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
  } else {
    let h = col.p1.xyz;
    let exC = abs(quat_rotate(col.quat, vec3<f32>(h.x, 0.0, 0.0)));
    let eyC = abs(quat_rotate(col.quat, vec3<f32>(0.0, h.y, 0.0)));
    let ezC = abs(quat_rotate(col.quat, vec3<f32>(0.0, 0.0, h.z)));
    let hCur = exC + eyC + ezC;
    let exP = abs(quat_rotate(col.prevQuat, vec3<f32>(h.x, 0.0, 0.0)));
    let eyP = abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, h.y, 0.0)));
    let ezP = abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, 0.0, h.z)));
    let hPrev = exP + eyP + ezP;
    cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
    cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
  }
  return cHi.x >= bLo.x && cLo.x <= bHi.x &&
         cHi.y >= bLo.y && cLo.y <= bHi.y &&
         cHi.z >= bLo.z && cLo.z <= bHi.z;
}

@compute @workgroup_size(64)
fn cull_body_broadphase(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.numBodies) { return; }

  let a0 = bodyAabbs[b * 2u + 0u];
  let a1 = bodyAabbs[b * 2u + 1u];
  let bMeta = bitcast<u32>(a0.w);
  let bFilter = bitcast<u32>(a1.w);
  let cullBase = b * CULL_STRIDE;
  let metaIdx = params.bodyMetaBase + b * 2u;

  bodyCull[cullBase + 1u] = bFilter;
  hashOffsets[metaIdx + 0u] = bFilter;

  if ((bMeta & META_DISABLED) != 0u) {
    bodyCull[cullBase + 0u] = 0u;
    hashOffsets[metaIdx + 1u] = 0u;
    return;
  }

  let pad = vec3<f32>(params.aabbPad);
  let bLo = a0.xyz - pad;
  let bHi = a1.xyz + pad;
  let isInactive = (bMeta & META_INACTIVE) != 0u;

  // 1. Inter-body AABB overlap check (mask-aware) for spatial-hash skipping & sleep auto-wake
  var overlapsOther = false;
  var overlapsInactive = false;
  var shouldWake = isInactive && params.sleepingEnabled != 0u && wakeSticky[b] != 0u;
  let nB = params.numBodies;
  for (var o = 0u; o < nB; o = o + 1u) {
    if (o == b) { continue; }
    let o0 = bodyAabbs[o * 2u + 0u];
    let oMeta = bitcast<u32>(o0.w);
    if ((oMeta & META_DISABLED) != 0u) { continue; }
    let o1 = bodyAabbs[o * 2u + 1u];
    let oFilter = bitcast<u32>(o1.w);
    if (!filters_match(bFilter, oFilter)) { continue; }

    if (o1.x >= bLo.x && o0.x <= bHi.x &&
        o1.y >= bLo.y && o0.y <= bHi.y &&
        o1.z >= bLo.z && o0.z <= bHi.z) {
      overlapsOther = true;
      if ((oMeta & META_INACTIVE) == 0u) {
        if (isInactive && params.sleepingEnabled != 0u) {
          shouldWake = true;
        }
      } else {
        overlapsInactive = true;
      }
    }
  }

  // Also check if a moving kinematic analytic collider swept into a sleeping body
  let nCol = params.numColliders;
  if (isInactive && !shouldWake && params.sleepingEnabled != 0u) {
    for (var cIdx = 0u; cIdx < nCol; cIdx = cIdx + 1u) {
      let col = colliders[cIdx];
      if (col.info.y < 0.5) { continue; }
      let cFilter = bitcast<u32>(col.p0.w);
      if (!filters_match(bFilter, cFilter)) { continue; }
      let moved = any(col.p0.xyz != col.prevP0.xyz) || any(col.p1.xyz != col.prevP1.xyz) || any(col.quat != col.prevQuat);
      if (!moved) { continue; }
      let ctype = u32(col.info.x + 0.5);
      if (ctype == 0u) {
        let n = col.p0.xyz;
        let nearPt = select(bHi, bLo, n >= vec3<f32>(0.0));
        if (dot(nearPt, n) <= max(col.p1.x, col.prevP1.x)) {
          shouldWake = true;
          break;
        }
      } else if (collider_swept_aabb_overlaps(col, bLo, bHi)) {
        shouldWake = true;
        break;
      }
    }
  }

  // Multi-tier sleeping stack safety (A active -> B sleeping -> C sleeping):
  // If `b` stays asleep this substep but overlaps an inactive neighbor `o` that is waking up right now
  // (because `o` overlaps an active body `a`), keep `b` in the spatial hash on this substep so `o`
  // never misses VT/EE contact or DAT against `b` while undisturbed sleeping piles stay excluded.
  var neighborWaking = false;
  if (isInactive && !shouldWake && overlapsInactive && params.sleepingEnabled != 0u) {
    for (var o = 0u; o < nB; o = o + 1u) {
      if (o == b) { continue; }
      let o0 = bodyAabbs[o * 2u + 0u];
      let oMeta = bitcast<u32>(o0.w);
      if ((oMeta & META_DISABLED) != 0u || (oMeta & META_INACTIVE) == 0u) { continue; }
      let o1 = bodyAabbs[o * 2u + 1u];
      let oFilter = bitcast<u32>(o1.w);
      if (!filters_match(bFilter, oFilter)) { continue; }
      if (!(o1.x >= bLo.x && o0.x <= bHi.x && o1.y >= bLo.y && o0.y <= bHi.y && o1.z >= bLo.z && o0.z <= bHi.z)) {
        continue;
      }
      let oLo = o0.xyz - pad;
      let oHi = o1.xyz + pad;
      for (var a = 0u; a < nB; a = a + 1u) {
        if (a == o || a == b) { continue; }
        let a0v = bodyAabbs[a * 2u + 0u];
        let aMeta = bitcast<u32>(a0v.w);
        if ((aMeta & (META_DISABLED | META_INACTIVE)) != 0u) { continue; }
        let a1v = bodyAabbs[a * 2u + 1u];
        if (!filters_match(oFilter, bitcast<u32>(a1v.w))) { continue; }
        if (a1v.x >= oLo.x && a0v.x <= oHi.x && a1v.y >= oLo.y && a0v.y <= oHi.y && a1v.z >= oLo.z && a0v.z <= oHi.z) {
          neighborWaking = true;
          break;
        }
      }
      if (neighborWaking) { break; }
    }
  }

  let allowSelf = (bMeta & META_ALLOW_SELF) != 0u;
  let activeNow = (!isInactive) || shouldWake;
  let needsHash = (activeNow && (allowSelf || overlapsOther)) || neighborWaking;
  let newNeedsU32 = select(0u, 1u, needsHash);
  let prevNeedsU32 = hashOffsets[metaIdx + 1u];
  hashOffsets[metaIdx + 1u] = newNeedsU32;
  if (needsHash) {
    atomicMax(&refreshFlag[1u], 1u);
  }

  if (shouldWake) {
    wakeSticky[b] = 1u;
    atomicMax(&refreshFlag[0u], 1u);
  } else if (newNeedsU32 != 0u && prevNeedsU32 == 0u) {
    atomicMax(&refreshFlag[0u], 1u);
  }

  // 2. Analytic collider AABB + mask culling (skip work for still-sleeping bodies)
  if (!activeNow) {
    bodyCull[cullBase + 0u] = 0u;
    return;
  }

  var count = 0u;
  for (var cIdx = 0u; cIdx < nCol; cIdx = cIdx + 1u) {
    let col = colliders[cIdx];
    if (col.info.y < 0.5) { continue; }
    let cFilter = bitcast<u32>(col.p0.w);
    if (!filters_match(bFilter, cFilter)) { continue; }
    if (!collider_swept_aabb_overlaps(col, bLo, bHi)) { continue; }
    if (count < CULL_MAX_COLS) {
      bodyCull[cullBase + 2u + count] = cIdx;
      count = count + 1u;
    } else {
      count = CULL_OVERFLOW;
      atomicAdd(&refreshFlag[2u], 1u);
      break;
    }
  }
  bodyCull[cullBase + 0u] = count;
}

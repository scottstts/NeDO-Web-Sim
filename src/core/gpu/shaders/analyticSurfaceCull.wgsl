// Per-substep broadphase pair builder for surface-triangle analytic collider contact & DAT.
// Runs ONCE per substep after `predict_step` to emit only overlapping `(faceIdx, colliderIdx)`
// pairs into `surfColPairs`, eliminating repeated O(F * C) collider scans across all
// `energyAnalyticSurface` and `datAnalyticSurface` passes inside the substep.
// If `surfColPairs` reaches capacity, sets `overflowMode = 1u` so downstream passes fall back
// losslessly to per-face `bodyCull` scanning (zero dropped contacts).
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct SurfCullParams {
  numSurfFaces: u32,
  numColliders: u32,
  pairCapacity: u32,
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

@group(0) @binding(0) var<uniform> params: SurfCullParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> proposed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(5) var<storage, read> bodyCull: array<u32>;
// Header layout (u32 indices):
//   [0] = atomic pairCount, [1] = atomic overflowCount,
//   [2] = finalized activeCount (pairs or faces), [3] = overflowMode (0 = pairs, 1 = face fallback),
//   [8 + 2*k] = faceIdx, [8 + 2*k + 1] = colliderIdx.
@group(0) @binding(6) var<storage, read_write> surfColPairs: array<atomic<u32>>;
// Indirect dispatch args (6 u32s = 24 B):
//   [0..2] = unconditional (wgX, 1, 1)
//   [3..5] = refresh-gated (wgX or 0, 1, 1)
@group(0) @binding(7) var<storage, read_write> surfColIndirect: array<u32>;
// Bound to `indirectArgs`: entry [12] is `refreshVertWg` (> 0 iff the previous DAT commit
// triggered a conditional spatial-hash refresh in `prepare_refresh_indirect`).
@group(0) @binding(8) var<storage, read> indirectArgs: array<u32>;

const CULL_STRIDE: u32 = 128u;
const CULL_OVERFLOW: u32 = 0xffffffffu;
const PAIR_HEADER_U32: u32 = 8u;

fn filters_match(fA: u32, fB: u32) -> bool {
  return (((fA & 0xffffu) & (fB >> 16u)) != 0u) && (((fB & 0xffffu) & (fA >> 16u)) != 0u);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn collider_swept_aabb_overlaps(col: AnalyticCollider, ctype: u32, triLo: vec3<f32>, triHi: vec3<f32>) -> bool {
  var cLo = vec3<f32>(0.0);
  var cHi = vec3<f32>(0.0);
  if (ctype == 1u) {
    let rad = vec3<f32>(col.info.w);
    cLo = min(col.p0.xyz, col.prevP0.xyz) - rad;
    cHi = max(col.p0.xyz, col.prevP0.xyz) + rad;
  } else if (ctype == 2u) {
    let rad = vec3<f32>(col.info.w);
    cLo = min(min(col.p0.xyz, col.p1.xyz), min(col.prevP0.xyz, col.prevP1.xyz)) - rad;
    cHi = max(max(col.p0.xyz, col.p1.xyz), max(col.prevP0.xyz, col.prevP1.xyz)) + rad;
  } else if (ctype == 4u) {
    let rad = col.info.w;
    let hh = col.p1.x;
    let aCur = quat_rotate(col.quat, vec3<f32>(0.0, 1.0, 0.0));
    let hCur = abs(aCur) * hh + rad * sqrt(max(vec3<f32>(1.0) - aCur * aCur, vec3<f32>(0.0)));
    let aPrev = quat_rotate(col.prevQuat, vec3<f32>(0.0, 1.0, 0.0));
    let hPrev = abs(aPrev) * hh + rad * sqrt(max(vec3<f32>(1.0) - aPrev * aPrev, vec3<f32>(0.0)));
    cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
    cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
  } else {
    let h = col.p1.xyz;
    let hCur = abs(quat_rotate(col.quat, vec3<f32>(h.x, 0.0, 0.0)))
             + abs(quat_rotate(col.quat, vec3<f32>(0.0, h.y, 0.0)))
             + abs(quat_rotate(col.quat, vec3<f32>(0.0, 0.0, h.z)));
    let hPrev = abs(quat_rotate(col.prevQuat, vec3<f32>(h.x, 0.0, 0.0)))
              + abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, h.y, 0.0)))
              + abs(quat_rotate(col.prevQuat, vec3<f32>(0.0, 0.0, h.z)));
    cLo = min(col.p0.xyz - hCur, col.prevP0.xyz - hPrev);
    cHi = max(col.p0.xyz + hCur, col.prevP0.xyz + hPrev);
  }
  return cHi.x >= triLo.x && cLo.x <= triHi.x &&
         cHi.y >= triLo.y && cLo.y <= triHi.y &&
         cHi.z >= triLo.z && cLo.z <= triHi.z;
}

@compute @workgroup_size(1)
fn analytic_surface_cull_reset() {
  atomicStore(&surfColPairs[0u], 0u);
  atomicStore(&surfColPairs[1u], 0u);
  atomicStore(&surfColPairs[2u], 0u);
  atomicStore(&surfColPairs[3u], 0u);
}

@compute @workgroup_size(64)
fn analytic_surface_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params.numSurfFaces || params.numColliders == 0u) { return; }

  let tri = surfFaces[f];
  let t0 = tri.x;
  let t1 = tri.y;
  let t2 = tri.z;

  let c0 = candPin[t0];
  let flags0 = bitcast<u32>(c0.w);
  // Skip disabled (0x8000) or sleeping/inactive (0x20000000) bodies
  if ((flags0 & 0x20008000u) != 0u) { return; }

  let bIdx = (flags0 >> 16u) & 0x0fffu;
  let cullBase = bIdx * CULL_STRIDE;
  let cullCount = bodyCull[cullBase];
  if (cullCount == 0u) { return; }

  let p0 = c0.xyz;
  let p1 = candPin[t1].xyz;
  let p2 = candPin[t2].xyz;
  let e0 = proposed[t0].xyz;
  let e1 = proposed[t1].xyz;
  let e2 = proposed[t2].xyz;

  let maxDisp = max(length(e0 - p0), max(length(e1 - p1), length(e2 - p2)));
  if (!(maxDisp < 1e6)) { return; }
  // Conservative slack covering predict + all solver iterations inside this substep
  let pad = max(params.bodyContactRadius * 2.5, 0.03) + maxDisp * 1.5;
  let triLo = min(min(p0, min(p1, p2)), min(e0, min(e1, e2))) - vec3<f32>(pad);
  let triHi = max(max(p0, max(p1, p2)), max(e0, max(e1, e2))) + vec3<f32>(pad);
  let triCenter = (p0 + p1 + p2) * (1.0 / 3.0);
  let triRad = max(length(p0 - triCenter), max(length(p1 - triCenter), length(p2 - triCenter)));

  let isOverflow = cullCount == CULL_OVERFLOW;
  let bFilter = select(0xffffffffu, bodyCull[cullBase + 1u], isOverflow);
  let loopCount = select(cullCount, params.numColliders, isOverflow);

  for (var kIdx = 0u; kIdx < loopCount; kIdx = kIdx + 1u) {
    let cIdx = select(bodyCull[cullBase + 2u + kIdx], kIdx, isOverflow);
    let col = colliders[cIdx];
    if (isOverflow && (col.info.y < 0.5 || !filters_match(bFilter, bitcast<u32>(col.p0.w)))) { continue; }
    let ctype = u32(col.info.x + 0.5);
    if (ctype == 0u) { continue; }
    if (!collider_swept_aabb_overlaps(col, ctype, triLo, triHi)) { continue; }

    // Additional conservative bounding-sphere check for capsules & spheres
    if (ctype == 2u) {
      let colMove = max(length(col.p0.xyz - col.prevP0.xyz), length(col.p1.xyz - col.prevP1.xyz));
      let cAb = col.p1.xyz - col.p0.xyz;
      let cAbSq = dot(cAb, cAb);
      let cT = select(0.0, clamp(dot(triCenter - col.p0.xyz, cAb) / cAbSq, 0.0, 1.0), cAbSq > 1e-12);
      let cDiff = triCenter - (col.p0.xyz + cT * cAb);
      let cMaxR = triRad + col.info.w + pad + maxDisp + colMove;
      if (dot(cDiff, cDiff) >= cMaxR * cMaxR) { continue; }
    } else if (ctype == 1u) {
      let colMove = length(col.p0.xyz - col.prevP0.xyz);
      let sDiff = triCenter - col.p0.xyz;
      let sMaxR = triRad + col.info.w + pad + maxDisp + colMove;
      if (dot(sDiff, sDiff) >= sMaxR * sMaxR) { continue; }
    }

    let slot = atomicAdd(&surfColPairs[0u], 1u);
    if (slot < params.pairCapacity) {
      let dst = PAIR_HEADER_U32 + slot * 2u;
      atomicStore(&surfColPairs[dst], f);
      atomicStore(&surfColPairs[dst + 1u], cIdx);
    } else {
      atomicAdd(&surfColPairs[1u], 1u);
    }
  }
}

@compute @workgroup_size(1)
fn analytic_surface_cull_finalize() {
  let cnt = atomicLoad(&surfColPairs[0u]);
  let ov = atomicLoad(&surfColPairs[1u]);
  if (ov == 0u) {
    atomicStore(&surfColPairs[2u], cnt);
    atomicStore(&surfColPairs[3u], 0u);
    surfColIndirect[0u] = (cnt + 63u) / 64u;
  } else {
    atomicStore(&surfColPairs[2u], params.numSurfFaces);
    atomicStore(&surfColPairs[3u], 1u);
    surfColIndirect[0u] = (params.numSurfFaces + 63u) / 64u;
  }
  surfColIndirect[1u] = 1u;
  surfColIndirect[2u] = 1u;
  surfColIndirect[3u] = 0u;
  surfColIndirect[4u] = 1u;
  surfColIndirect[5u] = 1u;
}

@compute @workgroup_size(1)
fn analytic_surface_cull_gate() {
  let doRun = indirectArgs[12u] != 0u;
  surfColIndirect[3u] = select(0u, surfColIndirect[0u], doRun);
  surfColIndirect[4u] = 1u;
  surfColIndirect[5u] = 1u;
}

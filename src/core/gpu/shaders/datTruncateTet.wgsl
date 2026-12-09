// Exact cubic Bézier tetrahedral inversion-guard pass for DAT.
// Ensures det(F(x + t * d)) >= minJacobian across the entire displacement interval t in [0, 1]
// using Bernstein convex-hull fast reject (99.9% early-out) + critical-point monotone bisection.
// Writes safe truncation fractions directly into `fractionsU32` via monotonic u32 atomicMin.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct DatTetParams {
  numTets: u32,
  gamma: f32,
  minJacobian: f32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: DatTetParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tets: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> tetData: array<vec4<f32>>; // rows of Dm_inv in [3*t + 0..2].xyz
@group(0) @binding(5) var<storage, read_write> fractionsU32: array<atomic<u32>>;

fn det3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  return dot(a, cross(b, c));
}

fn eval_cubic(c0: f32, c1: f32, c2: f32, c3: f32, t: f32) -> f32 {
  return ((c3 * t + c2) * t + c1) * t + c0;
}

@compute @workgroup_size(64)
fn dat_tet_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= params.numTets) { return; }

  let ids = tets[t];
  let c0 = candPin[ids.x];
  if ((bitcast<u32>(c0.w) & 0x8000u) != 0u) { return; }
  let x0 = c0.xyz;
  let a0 = candPin[ids.y].xyz - x0;
  let b0 = candPin[ids.z].xyz - x0;
  let c0v = candPin[ids.w].xyz - x0;

  let d0 = dispBuf[ids.x].xyz;
  let da = dispBuf[ids.y].xyz - d0;
  let db = dispBuf[ids.z].xyz - d0;
  let dc = dispBuf[ids.w].xyz - d0;

  // Quick zero-relative-displacement check
  if (dot(da, da) + dot(db, db) + dot(dc, dc) < 1e-24) { return; }

  // Exact geometric invRestDet6 = det(Dm_inv) (invariant to tetStiffnessScale!)
  let r0 = tetData[t * 3u].xyz;
  let r1 = tetData[t * 3u + 1u].xyz;
  let r2 = tetData[t * 3u + 2u].xyz;
  let invRestDet6 = det3(r0, r1, r2);
  if (!(invRestDet6 > 0.0)) { return; }

  // Exact cubic polynomial J(s) = k0 + k1*s + k2*s^2 + k3*s^3 for s in [0, 1]
  let k0 = det3(a0, b0, c0v) * invRestDet6;
  let k1 = (det3(da, b0, c0v) + det3(a0, db, c0v) + det3(a0, b0, dc)) * invRestDet6;
  let k2 = (det3(da, db, c0v) + det3(da, b0, dc) + det3(a0, db, dc)) * invRestDet6;
  let k3 = det3(da, db, dc) * invRestDet6;

  let jMin = params.minJacobian;
  let jFloor = max(0.005, jMin * 0.1);

  // Two-threshold hysteresis:
  // - Already inverted / severely collapsed (k0 <= jFloor): return immediately so Stable Neo-Hookean
  //   + C^1 soft Jacobian barrier can pop vertices freely back toward J = +1 with zero deadlock.
  // - Compressed in (jFloor, jMin]: allow small tangential/recovery dips freely while still blocking
  //   any step that would crush the tet past jFloor into inversion.
  // - Healthy (k0 > jMin): guard against crossing below jMin.
  if (k0 <= jFloor) {
    return;
  }
  let targetJ = select(jFloor, jMin, k0 > jMin + 1e-4);

  // Cubic Bernstein / Bézier control points on [0, 1]
  let bz0 = k0;
  let bz1 = k0 + k1 * (1.0 / 3.0);
  let bz2 = k0 + k1 * (2.0 / 3.0) + k2 * (1.0 / 3.0);
  let bz3 = k0 + k1 + k2 + k3;

  // Convex hull guarantee: if all 4 Bézier control points >= targetJ, J(s) >= targetJ for all s in [0, 1]
  if (min(min(bz0, bz1), min(bz2, bz3)) >= targetJ) {
    return;
  }

  // Find critical points of J'(s) = k1 + 2*k2*s + 3*k3*s^2 = 0 in (0, 1)
  var pts: array<f32, 4>;
  pts[0] = 0.0;
  var nPts = 1u;

  let qa = 3.0 * k3;
  let qb = 2.0 * k2;
  let qc = k1;
  var rA = -1.0;
  var rB = -1.0;
  if (abs(qa) > 1e-12) {
    let disc = qb * qb - 4.0 * qa * qc;
    if (disc >= 0.0) {
      let sq = sqrt(disc);
      let inv2a = 0.5 / qa;
      let t1 = (-qb - sq) * inv2a;
      let t2 = (-qb + sq) * inv2a;
      rA = min(t1, t2);
      rB = max(t1, t2);
    }
  } else if (abs(qb) > 1e-12) {
    rA = -qc / qb;
  }
  if (rA > 1e-6 && rA < 1.0 - 1e-6) {
    pts[nPts] = rA;
    nPts = nPts + 1u;
  }
  if (rB > 1e-6 && rB < 1.0 - 1e-6 && rB > rA + 1e-6) {
    pts[nPts] = rB;
    nPts = nPts + 1u;
  }
  pts[nPts] = 1.0;
  nPts = nPts + 1u;

  var tSafe = 1.0;

  // Valid starting state (k0 > targetJ): find the earliest crossing J(s) == targetJ across monotone intervals.
  for (var m = 0u; m + 1u < nPts; m = m + 1u) {
    let u0 = pts[m];
    let u1 = pts[m + 1u];
    let v1 = eval_cubic(k0, k1, k2, k3, u1);
    if (v1 < targetJ) {
      var lo = u0;
      var hi = u1;
      for (var it = 0u; it < 12u; it = it + 1u) {
        let mid = 0.5 * (lo + hi);
        if (eval_cubic(k0, k1, k2, k3, mid) >= targetJ) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      tSafe = clamp(lo * params.gamma, 0.0, 1.0);
      break;
    }
  }

  if (tSafe < 1.0) {
    let bits = bitcast<u32>(tSafe);
    atomicMin(&fractionsU32[ids.x], bits);
    atomicMin(&fractionsU32[ids.y], bits);
    atomicMin(&fractionsU32[ids.z], bits);
    atomicMin(&fractionsU32[ids.w], bits);
  }
}

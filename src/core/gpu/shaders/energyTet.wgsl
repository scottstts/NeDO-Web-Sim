// Deterministic element-centric Stable Neo-Hookean tetrahedral elasticity pass
// with optional rotation-invariant Rayleigh strain-rate damping and C^1 Jacobian inversion barrier.
// Matches Smith et al. (2018) and upstream `zhojyu/nedo/nedo/energy/tet.py`.
// Storage buffers: 6 (<= 8 WebGPU baseline limit).

struct TetParams {
  numTets: u32,
  invDt: f32,
  inversionGuard: u32, // 1 = enable C^1 soft Jacobian barrier below barrierJ
  barrierJ: f32,       // Jacobian threshold where soft barrier begins (e.g. 0.15)
}

@group(0) @binding(0) var<uniform> tetParams: TetParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tets: array<vec4<u32>>;
// Packed per tet: 3 vec4s:
//   [3*t + 0] = (d00, d01, d02, effVolume)
//   [3*t + 1] = (d10, d11, d12, mu)
//   [3*t + 2] = (d20, d21, d22, lam)
@group(0) @binding(4) var<storage, read> tetData: array<vec4<f32>>;
// Per-body extra material params: x = strainDamping (Rayleigh beta in s)
@group(0) @binding(5) var<storage, read> bodyParams: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> tetCornerGrad: array<vec4<f32>>;

@compute @workgroup_size(64)
fn tet_snh_elements(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= tetParams.numTets) { return; }

  let ids = tets[t];
  let c0v = candPin[ids.x];
  let flags0 = bitcast<u32>(c0v.w);
  if ((flags0 & 0x8000u) != 0u) { return; }
  let x0 = c0v.xyz;
  let e0 = candPin[ids.y].xyz - x0;
  let e1 = candPin[ids.z].xyz - x0;
  let e2 = candPin[ids.w].xyz - x0;

  let r0 = tetData[t * 3u];
  let r1 = tetData[t * 3u + 1u];
  let r2 = tetData[t * 3u + 2u];
  let vol = r0.w;
  let mu = r1.w;
  let lam = r2.w;

  // F = [e0, e1, e2] * Dm_inv -> columns f0, f1, f2
  let f0 = e0 * r0.x + e1 * r1.x + e2 * r2.x;
  let f1 = e0 * r0.y + e1 * r1.y + e2 * r2.y;
  let f2 = e0 * r0.z + e1 * r1.z + e2 * r2.z;

  // Cofactor columns
  let c0 = cross(f1, f2);
  let c1 = cross(f2, f0);
  let c2 = cross(f0, f1);

  let J = dot(f0, c0);
  var pressure = lam * (J - 1.0 - mu / lam);

  // Optional C^1 soft orientation barrier below barrierJ (identically 0 during normal deformation)
  if (tetParams.inversionGuard != 0u && J < tetParams.barrierJ) {
    let kBar = 4.0 * max(lam, mu);
    pressure = pressure + kBar * (J - tetParams.barrierJ);
  }

  var p0 = mu * f0 + pressure * c0;
  var p1 = mu * f1 + pressure * c1;
  var p2 = mu * f2 + pressure * c2;

  // Optional rotation-invariant Rayleigh strain-rate damping:
  //   dE = 0.5 * (F^T F - F_prev^T F_prev)  (exact 0 under rigid translation or rotation!)
  //   P_visc = (beta / dt) * F * (2 * mu * dE + lam * tr(dE) * I)
  let bodyIdx = (flags0 >> 16u) & 0x0fffu;
  let beta = bodyParams[bodyIdx].x;
  if (beta > 0.0) {
    let px0 = posMass[ids.x].xyz;
    let pe0 = posMass[ids.y].xyz - px0;
    let pe1 = posMass[ids.z].xyz - px0;
    let pe2 = posMass[ids.w].xyz - px0;

    let fp0 = pe0 * r0.x + pe1 * r1.x + pe2 * r2.x;
    let fp1 = pe0 * r0.y + pe1 * r1.y + pe2 * r2.y;
    let fp2 = pe0 * r0.z + pe1 * r1.z + pe2 * r2.z;

    var d00 = 0.5 * (dot(f0, f0) - dot(fp0, fp0));
    var d11 = 0.5 * (dot(f1, f1) - dot(fp1, fp1));
    var d22 = 0.5 * (dot(f2, f2) - dot(fp2, fp2));
    var d01 = 0.5 * (dot(f0, f1) - dot(fp0, fp1));
    var d02 = 0.5 * (dot(f0, f2) - dot(fp0, fp2));
    var d12 = 0.5 * (dot(f1, f2) - dot(fp1, fp2));

    let dNorm = sqrt(d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12));
    if (dNorm > 6.0) {
      let sc = 6.0 / dNorm;
      d00 = d00 * sc; d11 = d11 * sc; d22 = d22 * sc;
      d01 = d01 * sc; d02 = d02 * sc; d12 = d12 * sc;
    }
    let fNorm = sqrt(dot(f0, f0) + dot(f1, f1) + dot(f2, f2));
    let fScale = select(1.0, 5.0 / fNorm, fNorm > 5.0);
    let tr = d00 + d11 + d22;
    let rate = beta * tetParams.invDt * fScale;
    let twoMu = 2.0 * mu;
    let s00 = rate * (twoMu * d00 + lam * tr);
    let s11 = rate * (twoMu * d11 + lam * tr);
    let s22 = rate * (twoMu * d22 + lam * tr);
    let s01 = rate * (twoMu * d01);
    let s02 = rate * (twoMu * d02);
    let s12 = rate * (twoMu * d12);

    p0 = p0 + f0 * s00 + f1 * s01 + f2 * s02;
    p1 = p1 + f0 * s01 + f1 * s11 + f2 * s12;
    p2 = p2 + f0 * s02 + f1 * s12 + f2 * s22;
  }

  // H = vol * P * Dm_inv^T
  let gj = vol * (p0 * r0.x + p1 * r0.y + p2 * r0.z);
  let gk = vol * (p0 * r1.x + p1 * r1.y + p2 * r1.z);
  let gl = vol * (p0 * r2.x + p1 * r2.y + p2 * r2.z);
  let gi = -gj - gk - gl;

  let base = t * 4u;
  tetCornerGrad[base] = vec4<f32>(gi, 0.0);
  tetCornerGrad[base + 1u] = vec4<f32>(gj, 0.0);
  tetCornerGrad[base + 2u] = vec4<f32>(gk, 0.0);
  tetCornerGrad[base + 3u] = vec4<f32>(gl, 0.0);
}

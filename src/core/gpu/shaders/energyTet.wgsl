// Deterministic element-centric Stable Neo-Hookean tetrahedral elasticity pass.
// Matches Smith et al. (2018) and upstream `zhojyu/nedo/nedo/energy/tet.py`.
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct TetParams {
  numTets: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> tetParams: TetParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tets: array<vec4<u32>>;
// Packed per tet: 3 vec4s:
//   [3*t + 0] = (d00, d01, d02, effVolume)
//   [3*t + 1] = (d10, d11, d12, mu)
//   [3*t + 2] = (d20, d21, d22, lam)
@group(0) @binding(3) var<storage, read> tetData: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tetCornerGrad: array<vec4<f32>>;

@compute @workgroup_size(64)
fn tet_snh_elements(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= tetParams.numTets) { return; }

  let ids = tets[t];
  let x0 = candPin[ids.x].xyz;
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
  let pressure = lam * (J - 1.0 - mu / lam);

  let p0 = mu * f0 + pressure * c0;
  let p1 = mu * f1 + pressure * c1;
  let p2 = mu * f2 + pressure * c2;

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

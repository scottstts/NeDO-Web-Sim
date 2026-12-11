// Deterministic element-centric cloth stretching gradient pass
// with optional rotation-invariant 2D Rayleigh strain-rate damping.
// Writes per-corner gradients (zero atomics!) for subsequent static CSR vertex gather.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct ClothStretchParams {
  numFaces: u32,
  invDt: f32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ClothStretchParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> faces: array<vec4<u32>>;     // w = bodyIdx
@group(0) @binding(4) var<storage, read> faceDmInv: array<vec4<f32>>; // dm00, dm01, dm10, dm11
@group(0) @binding(5) var<storage, read> faceMat: array<vec4<f32>>;   // area, mu, bulk, slope
@group(0) @binding(6) var<storage, read> bodyParams: array<vec4<f32>>;// x = strainDamping (s)
@group(0) @binding(7) var<storage, read_write> faceCornerGrad: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cloth_stretch_elements(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params.numFaces) { return; }

  let tri = faces[f];
  let ci = candPin[tri.x];
  if ((bitcast<u32>(ci.w) & 0x8000u) != 0u) { return; }
  let xi = ci.xyz;
  let xj = candPin[tri.y].xyz;
  let xk = candPin[tri.z].xyz;
  let a = xj - xi;
  let b = xk - xi;

  let dm = faceDmInv[f];
  let mat = faceMat[f];
  let area = mat.x;
  let mu = mat.y;
  let bulk = mat.z;
  let slope = mat.w;

  let f0 = a * dm.x + b * dm.z;
  let f1 = a * dm.y + b * dm.w;
  let cr = cross(f0, f1);
  let det = dot(cr, cr);
  let ratio = sqrt(max(det, 1e-20));

  var deriv = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
  if (det < 1e-20) {
    deriv = slope;
  }

  var p0 = area * (mu * f0 + 2.0 * deriv * cross(f1, cr));
  var p1 = area * (mu * f1 + 2.0 * deriv * cross(cr, f0));

  // Optional 2D rotation-invariant Rayleigh strain-rate damping
  let beta = bodyParams[tri.w].x;
  if (beta > 0.0) {
    let pxi = posMass[tri.x].xyz;
    let pa = posMass[tri.y].xyz - pxi;
    let pb = posMass[tri.z].xyz - pxi;
    let fp0 = pa * dm.x + pb * dm.z;
    let fp1 = pa * dm.y + pb * dm.w;

    var d00 = 0.5 * (dot(f0, f0) - dot(fp0, fp0));
    var d11 = 0.5 * (dot(f1, f1) - dot(fp1, fp1));
    var d01 = 0.5 * (dot(f0, f1) - dot(fp0, fp1));
    // Bit-exact for normal strains (<= ~280% stretch); saturate extreme snags to prevent O(||F||^3 / dt) FP32 overflow
    let dNorm = sqrt(d00 * d00 + d11 * d11 + 2.0 * d01 * d01);
    if (dNorm > 6.0) {
      let sc = 6.0 / dNorm;
      d00 = d00 * sc;
      d11 = d11 * sc;
      d01 = d01 * sc;
    }
    let fNorm = sqrt(dot(f0, f0) + dot(f1, f1));
    let fViscScale = select(1.0, 4.0 / fNorm, fNorm > 4.0);
    let tr = d00 + d11;
    let rate = area * beta * params.invDt * fViscScale;
    let s00 = rate * (2.0 * mu * d00 + bulk * tr);
    let s11 = rate * (2.0 * mu * d11 + bulk * tr);
    let s01 = rate * (2.0 * mu * d01);

    p0 = p0 + f0 * s00 + f1 * s01;
    p1 = p1 + f0 * s01 + f1 * s11;
  }

  let g1 = p0 * dm.x + p1 * dm.y;
  let g2 = p0 * dm.z + p1 * dm.w;
  let g0 = -g1 - g2;

  let base = f * 3u;
  faceCornerGrad[base] = vec4<f32>(g0, 0.0);
  faceCornerGrad[base + 1u] = vec4<f32>(g1, 0.0);
  faceCornerGrad[base + 2u] = vec4<f32>(g2, 0.0);
}

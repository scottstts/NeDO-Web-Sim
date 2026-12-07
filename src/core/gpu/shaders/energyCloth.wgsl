// Deterministic element-centric cloth stretching gradient pass.
// Writes per-corner gradients (zero atomics!) for subsequent static CSR vertex gather.
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct ClothStretchParams {
  numFaces: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ClothStretchParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> faceDmInv: array<vec4<f32>>; // dm00, dm01, dm10, dm11
@group(0) @binding(4) var<storage, read> faceMat: array<vec4<f32>>;   // area, mu, bulk, slope
@group(0) @binding(5) var<storage, read_write> faceCornerGrad: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cloth_stretch_elements(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params.numFaces) { return; }

  let tri = faces[f];
  let xi = candPin[tri.x].xyz;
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

  let p0 = area * (mu * f0 + 2.0 * deriv * cross(f1, cr));
  let p1 = area * (mu * f1 + 2.0 * deriv * cross(cr, f0));
  let g1 = p0 * dm.x + p1 * dm.y;
  let g2 = p0 * dm.z + p1 * dm.w;
  let g0 = -g1 - g2;

  let base = f * 3u;
  faceCornerGrad[base] = vec4<f32>(g0, 0.0);
  faceCornerGrad[base + 1u] = vec4<f32>(g1, 0.0);
  faceCornerGrad[base + 2u] = vec4<f32>(g2, 0.0);
}

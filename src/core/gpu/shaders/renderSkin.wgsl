// GPU visual mesh skinning / remapping shader:
// - mode 0 (remap): copies sim positions & normals through renderToSim index map (UV-seam splits)
// - mode 1 (barycentric): evaluates sum_{c=0..3} w_c * x_{tet[c]} (normals computed separately by skinNormals.wgsl)
// - mode 2 (barycentric + cofactor normals): evaluates positions AND transforms rest normals by
//           cofactor(F) = [f1 x f2, f2 x f0, f0 x f1] in ONE single O(V) pass with ZERO atomics!
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct SkinParams {
  numRenderVerts: u32,
  mode: u32,        // 0 = index remap, 1 = barycentric pos only, 2 = barycentric pos + cof(F) normals
  vertOffset: u32,  // global vertex offset of body inside world posMass
  tetOffset: u32,   // global tet offset of body inside world tets
}

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> normInF32: array<f32>;     // mode 0: simNormF32; mode 2: visual restNormF32
@group(0) @binding(3) var<storage, read> tets: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> tetData: array<vec4<f32>>; // Dm_inv rows at [3*t + 0..2].xyz
@group(0) @binding(5) var<storage, read> mapIds: array<u32>;        // renderToSim OR tetIds
@group(0) @binding(6) var<storage, read> baryWeights: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> outPos: array<f32>;  // 3 * numRenderVerts
@group(0) @binding(8) var<storage, read_write> outNorm: array<f32>; // 3 * numRenderVerts

@compute @workgroup_size(64)
fn skin_visual_mesh(@builtin(global_invocation_id) gid: vec3<u32>) {
  let rv = gid.x;
  if (rv >= params.numRenderVerts) { return; }

  let dst = rv * 3u;
  if (params.mode == 0u) {
    let sv = params.vertOffset + mapIds[rv];
    let p = posMass[sv].xyz;
    outPos[dst] = p.x;
    outPos[dst + 1u] = p.y;
    outPos[dst + 2u] = p.z;
    let srcN = sv * 3u;
    outNorm[dst] = normInF32[srcN];
    outNorm[dst + 1u] = normInF32[srcN + 1u];
    outNorm[dst + 2u] = normInF32[srcN + 2u];
    return;
  }

  let tid = params.tetOffset + mapIds[rv];
  let ids = tets[tid];
  let w = baryWeights[rv];
  let p0 = posMass[ids.x].xyz;
  let p1 = posMass[ids.y].xyz;
  let p2 = posMass[ids.z].xyz;
  let p3 = posMass[ids.w].xyz;
  let p = w.x * p0 + w.y * p1 + w.z * p2 + w.w * p3;
  outPos[dst] = p.x;
  outPos[dst + 1u] = p.y;
  outPos[dst + 2u] = p.z;

  if (params.mode == 2u) {
    let e0 = p1 - p0;
    let e1 = p2 - p0;
    let e2 = p3 - p0;
    let r0 = tetData[tid * 3u];
    let r1 = tetData[tid * 3u + 1u];
    let r2 = tetData[tid * 3u + 2u];
    let f0 = e0 * r0.x + e1 * r1.x + e2 * r2.x;
    let f1 = e0 * r0.y + e1 * r1.y + e2 * r2.y;
    let f2 = e0 * r0.z + e1 * r1.z + e2 * r2.z;
    let c0 = cross(f1, f2);
    let c1 = cross(f2, f0);
    let c2 = cross(f0, f1);
    let rn = vec3<f32>(normInF32[dst], normInF32[dst + 1u], normInF32[dst + 2u]);
    let dn = c0 * rn.x + c1 * rn.y + c2 * rn.z;
    let lenN = length(dn);
    let unitN = select(rn, dn / lenN, lenN > 1e-12);
    outNorm[dst] = unitN.x;
    outNorm[dst + 1u] = unitN.y;
    outNorm[dst + 2u] = unitN.z;
  }
}

// GPU visual mesh skinning / remapping shader:
// - mode 0 (remap): copies sim positions & normals through renderToSim index map (UV-seam splits)
// - mode 1 (barycentric): evaluates sum_{c=0..3} w_c * x_{tet[c]} for high-res visual meshes embedded in tet cages
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct SkinParams {
  numRenderVerts: u32,
  mode: u32,        // 0 = index remap, 1 = barycentric tet embedding
  vertOffset: u32,  // global vertex offset of body inside world posMass
  tetOffset: u32,   // global tet offset of body inside world tets
}

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> simNormF32: array<f32>;     // 3 * numWorldVerts
@group(0) @binding(3) var<storage, read> tets: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> mapIds: array<u32>;         // renderToSim OR tetIds
@group(0) @binding(5) var<storage, read> baryWeights: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> outPos: array<f32>;   // 3 * numRenderVerts
@group(0) @binding(7) var<storage, read_write> outNorm: array<f32>;  // 3 * numRenderVerts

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
    outNorm[dst] = simNormF32[srcN];
    outNorm[dst + 1u] = simNormF32[srcN + 1u];
    outNorm[dst + 2u] = simNormF32[srcN + 2u];
  } else {
    let tid = params.tetOffset + mapIds[rv];
    let ids = tets[tid];
    let w = baryWeights[rv];
    let p = w.x * posMass[ids.x].xyz + w.y * posMass[ids.y].xyz + w.z * posMass[ids.z].xyz + w.w * posMass[ids.w].xyz;
    outPos[dst] = p.x;
    outPos[dst + 1u] = p.y;
    outPos[dst + 2u] = p.z;
  }
}

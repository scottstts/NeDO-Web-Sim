// GPU Render Export, Smooth Vertex Normal Computation, and Diagnostics Scan.
// Exports packed float32x3 positions and unit normals compatible with bare WebGPU
// and Three.js WebGPURenderer (GPU-to-GPU copy into geometry.attributes.position/normal).
// Render-aware skipping: bodies with FLAG_SKIP_EXPORT (bit 28, e.g. barycentric-embedded-only),
// FLAG_DISABLED (bit 29), or FLAG_INACTIVE (bit 15, sleeping) skip redundant position packing
// and atomic smooth face-normal accumulation while preserving NaN, maxSpeed, and tet inversion
// diagnostics.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct ExportParams {
  numVerts: u32,
  numSurfFaces: u32,
  numTets: u32,
  forceExportAll: u32,
}

const SKIP_EXPORT_MASK: u32 = 0x30008000u; // bit 29 (disabled) | bit 28 (skipExport) | bit 15 (inactive/sleeping)
const FLAG_DISABLED: u32 = 0x20000000u;
const FLAG_INACTIVE: u32 = 0x00008000u;

@group(0) @binding(0) var<uniform> params: ExportParams;
@group(0) @binding(1) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> velCurr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> surfFaces: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> tets: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> packedPos: array<f32>;     // 3 * numVerts
@group(0) @binding(6) var<storage, read_write> packedNormU32: array<atomic<u32>>; // 3 * numVerts (atomic for face accum, then normalized)
@group(0) @binding(7) var<storage, read_write> diagU32: array<atomic<u32>>; // [0]=invertedTets, [1]=maxSpeedU32, [2]=nanFlag
@group(0) @binding(8) var<storage, read> candPin: array<vec4<f32>>;

fn atomic_add_norm_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  var oldBits = atomicLoad(&packedNormU32[slot]);
  loop {
    let nextBits = bitcast<u32>(bitcast<f32>(oldBits) + delta);
    let res = atomicCompareExchangeWeak(&packedNormU32[slot], oldBits, nextBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(64)
fn export_pack_pos_and_zero_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let flags = bitcast<u32>(candPin[i].w);
  let isDisabled = (flags & FLAG_DISABLED) != 0u;
  if (isDisabled && params.forceExportAll == 0u) { return; }

  let p = posMass[i].xyz;
  let bad = (p.x != p.x) || (p.y != p.y) || (p.z != p.z) || (abs(p.x) > 1e12) || (abs(p.y) > 1e12) || (abs(p.z) > 1e12);
  if (bad) {
    atomicMax(&diagU32[2u], 1u);
  }
  if ((flags & FLAG_INACTIVE) == 0u) {
    let v = velCurr[i].xyz;
    let speed = length(v);
    if (speed == speed && speed > 0.0) {
      atomicMax(&diagU32[1u], bitcast<u32>(speed));
    }
  }

  if (params.forceExportAll == 0u && (flags & SKIP_EXPORT_MASK) != 0u) {
    return;
  }

  let base = i * 3u;
  packedPos[base] = p.x;
  packedPos[base + 1u] = p.y;
  packedPos[base + 2u] = p.z;

  atomicStore(&packedNormU32[base], 0u);
  atomicStore(&packedNormU32[base + 1u], 0u);
  atomicStore(&packedNormU32[base + 2u], 0u);
}

@compute @workgroup_size(64)
fn export_accum_face_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f < params.numSurfFaces) {
    let tri = surfFaces[f];
    let fFlags = bitcast<u32>(candPin[tri.x].w);
    if (params.forceExportAll != 0u || (fFlags & SKIP_EXPORT_MASK) == 0u) {
      let a = posMass[tri.x].xyz;
      let b = posMass[tri.y].xyz;
      let c = posMass[tri.z].xyz;
      let fnArea = cross(b - a, c - a);
      atomic_add_norm_f32(tri.x * 3u, fnArea.x);
      atomic_add_norm_f32(tri.x * 3u + 1u, fnArea.y);
      atomic_add_norm_f32(tri.x * 3u + 2u, fnArea.z);
      atomic_add_norm_f32(tri.y * 3u, fnArea.x);
      atomic_add_norm_f32(tri.y * 3u + 1u, fnArea.y);
      atomic_add_norm_f32(tri.y * 3u + 2u, fnArea.z);
      atomic_add_norm_f32(tri.z * 3u, fnArea.x);
      atomic_add_norm_f32(tri.z * 3u + 1u, fnArea.y);
      atomic_add_norm_f32(tri.z * 3u + 2u, fnArea.z);
    }
  }

  if (f < params.numTets) {
    let ids = tets[f];
    let tFlags = bitcast<u32>(candPin[ids.x].w);
    if ((tFlags & FLAG_DISABLED) == 0u) {
      let x0 = posMass[ids.x].xyz;
      let e0 = posMass[ids.y].xyz - x0;
      let e1 = posMass[ids.z].xyz - x0;
      let e2 = posMass[ids.w].xyz - x0;
      let vol6 = dot(e0, cross(e1, e2));
      if (vol6 <= 0.0) {
        atomicAdd(&diagU32[0u], 1u);
      }
    }
  }
}

@compute @workgroup_size(64)
fn export_normalize_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let flags = bitcast<u32>(candPin[i].w);
  if (params.forceExportAll == 0u && (flags & SKIP_EXPORT_MASK) != 0u) {
    return;
  }

  let base = i * 3u;
  let n = vec3<f32>(
    bitcast<f32>(atomicLoad(&packedNormU32[base])),
    bitcast<f32>(atomicLoad(&packedNormU32[base + 1u])),
    bitcast<f32>(atomicLoad(&packedNormU32[base + 2u])),
  );
  let lenN = length(n);
  let unit = select(vec3<f32>(0.0, 1.0, 0.0), n / lenN, lenN > 1e-12);
  atomicStore(&packedNormU32[base], bitcast<u32>(unit.x));
  atomicStore(&packedNormU32[base + 1u], bitcast<u32>(unit.y));
  atomicStore(&packedNormU32[base + 2u], bitcast<u32>(unit.z));
}

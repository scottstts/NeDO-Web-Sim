// Adaptive spatial hash counting-sort builder supporting BOTH:
//   - Small tier: 16x16x7 = 1,792 cells + bucket 2,047 oversized (HASH_CELLS = 2,048)
//   - Large tier: 32x32x31 = 31,744 cells + bucket 32,767 oversized (HASH_CELLS = 32,768)
// Uses unified [face | edge] histogram/offset buffers + per-body broadphase meta tail
// (skipping separated selfContact=false/sleeping bodies and propagating collisionFilter).
// Scale-safe extent cap keeps cellSize tight for fine meshes even alongside coarse meshes.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

fn scale_safe_ext_cap(queryRadius: f32) -> f32 {
  return max(queryRadius * 8.0, 0.12);
}

struct HashBuildParams {
  numPrims: u32,
  primKind: u32,    // 0 = triangles (vec4<u32> faces), 1 = edges (vec2<u32> edges)
  queryRadius: f32,
  hashCells: u32,   // 2048 or 32768
  maskXY: u32,      // 15 or 31
  shiftY: u32,      // 4 or 5
  shiftZ: u32,      // 8 or 10
  modZ: i32,        // 7 or 31
}

@group(0) @binding(0) var<uniform> params: HashBuildParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsU32: array<u32>; // 4 u32/face OR 2 u32/edge
@group(0) @binding(3) var<storage, read_write> centers: array<vec4<f32>>; // [2*p]=vec4(lo, ext), [2*p+1]=vec4(hi, 0)
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> countsOrCursors: array<atomic<u32>>; // length 2 * hashCells
@group(0) @binding(6) var<storage, read_write> metaU32: array<atomic<u32>>;         // [0]=maxExtentU32, [1]=cellSizeU32
@group(0) @binding(7) var<storage, read_write> orderOut: array<vec4<f32>>;          // [2*s]=vec4(lo, bitcast(p)), [2*s+1]=vec4(hi, 0)
@group(0) @binding(8) var<storage, read_write> offsetsOut: array<u32>;              // length 2 * (hashCells + 2)

var<workgroup> smemExt: array<f32, 64>;

fn is_finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 1e30);
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
  return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn mod_pos(v: i32, m: i32) -> u32 {
  let r = v % m;
  return u32(select(r, r + m, r < 0));
}

@compute @workgroup_size(64)
fn hash_centers_extent(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let p = gid.x;
  let lane = lid.x;
  var localExt = 0.0;

  if (p < params.numPrims) {
    let bodyMetaBase = (params.hashCells + 2u) * 2u;
    let extCap = scale_safe_ext_cap(params.queryRadius);
    var lo = vec3<f32>(0.0);
    var hi = vec3<f32>(0.0);
    var skip = false;
    var bFilter = 0xffffffffu;
    if (params.primKind == 0u) {
      let va = candPin[primsU32[p * 4u]];
      let flags = bitcast<u32>(va.w);
      let bIdx = (flags >> 16u) & 0x0fffu;
      let needsHash = offsetsOut[bodyMetaBase + bIdx * 2u + 1u];
      skip = ((flags & 0x20000000u) != 0u) || (needsHash == 0u);
      if (!skip) {
        bFilter = offsetsOut[bodyMetaBase + bIdx * 2u + 0u];
        let a = va.xyz;
        let b = candPin[primsU32[p * 4u + 1u]].xyz;
        let c = candPin[primsU32[p * 4u + 2u]].xyz;
        if (!is_finite_vec3(a) || !is_finite_vec3(b) || !is_finite_vec3(c)) {
          skip = true;
        } else {
          lo = min(a, min(b, c));
          hi = max(a, max(b, c));
        }
      }
    } else {
      let va = candPin[primsU32[p * 2u]];
      let flags = bitcast<u32>(va.w);
      let bIdx = (flags >> 16u) & 0x0fffu;
      let needsHash = offsetsOut[bodyMetaBase + bIdx * 2u + 1u];
      skip = ((flags & 0x20000000u) != 0u) || (needsHash == 0u);
      if (!skip) {
        bFilter = offsetsOut[bodyMetaBase + bIdx * 2u + 0u];
        let a = va.xyz;
        let b = candPin[primsU32[p * 2u + 1u]].xyz;
        if (!is_finite_vec3(a) || !is_finite_vec3(b)) {
          skip = true;
        } else {
          lo = min(a, b);
          hi = max(a, b);
        }
      }
    }

    if (skip) {
      centers[p * 2u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
      centers[p * 2u + 1u] = vec4<f32>(0.0);
    } else {
      let ext = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z));
      centers[p * 2u] = vec4<f32>(lo, ext);
      centers[p * 2u + 1u] = vec4<f32>(hi, bitcast<f32>(bFilter));
      if (ext > 0.0 && ext <= extCap) {
        localExt = ext;
      }
    }
  }

  smemExt[lane] = localExt;
  workgroupBarrier();
  if (lane < 32u) { smemExt[lane] = max(smemExt[lane], smemExt[lane + 32u]); }
  workgroupBarrier();
  if (lane < 16u) { smemExt[lane] = max(smemExt[lane], smemExt[lane + 16u]); }
  workgroupBarrier();
  if (lane < 8u) { smemExt[lane] = max(smemExt[lane], smemExt[lane + 8u]); }
  workgroupBarrier();
  if (lane < 4u) { smemExt[lane] = max(smemExt[lane], smemExt[lane + 4u]); }
  workgroupBarrier();
  if (lane < 2u) { smemExt[lane] = max(smemExt[lane], smemExt[lane + 2u]); }
  workgroupBarrier();
  if (lane == 0u) {
    let wgMax = max(smemExt[0], smemExt[1]);
    if (wgMax > 0.0) {
      atomicMax(&metaU32[0], bitcast<u32>(wgMax));
    }
  }
}

@compute @workgroup_size(64)
fn hash_keys_histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  let maxExt = bitcast<f32>(atomicLoad(&metaU32[0]));
  let bound = select(maxExt * 0.5, maxExt, params.primKind != 0u);
  let cell = (params.queryRadius + bound) * 1.001 + 1e-6;
  let offsetsBase = params.primKind * (params.hashCells + 2u);
  if (p == 0u) {
    let cellBits = bitcast<u32>(cell);
    atomicStore(&metaU32[1], cellBits);
    offsetsOut[offsetsBase + params.hashCells + 1u] = cellBits;
  }
  if (p >= params.numPrims) { return; }

  let loExt = centers[p * 2u];
  if (!(loExt.w >= 0.0) || !is_finite_f32(loExt.w)) {
    keys[p] = 0xffffffffu;
    return;
  }
  let extCap = scale_safe_ext_cap(params.queryRadius);
  var key = params.hashCells - 1u; // oversized bucket
  if (loExt.w <= extCap) {
    let hi = centers[p * 2u + 1u].xyz;
    let c = 0.5 * (loExt.xyz + hi);
    let kx = u32(i32(floor(c.x / cell))) & params.maskXY;
    let ky = u32(i32(floor(c.y / cell))) & params.maskXY;
    let kz = mod_pos(i32(floor(c.z / cell)), params.modZ);
    key = kx | (ky << params.shiftY) | (kz << params.shiftZ);
  }
  keys[p] = key;
  let countsBase = params.primKind * params.hashCells;
  atomicAdd(&countsOrCursors[countsBase + key], 1u);
}

@compute @workgroup_size(64)
fn hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.numPrims) { return; }

  let key = keys[p];
  if (key == 0xffffffffu) { return; }
  let countsBase = params.primKind * params.hashCells;
  let slot = atomicAdd(&countsOrCursors[countsBase + key], 1u);
  let lo = centers[p * 2u].xyz;
  let hiAndFilter = centers[p * 2u + 1u];
  orderOut[slot * 2u] = vec4<f32>(lo, bitcast<f32>(p));
  orderOut[slot * 2u + 1u] = hiAndFilter;
}

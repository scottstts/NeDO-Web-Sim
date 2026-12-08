// Spatial hash counting-sort builder for 32x32x31 = 31,744 grid cells + bucket 32,767 for oversized primitives.
// Guarantees 100% conservative detection at ANY mesh scale without collapsing the hash grid on mixed-scale scenes.
// Uses workgroup max-reduction for extent (64x fewer global atomics) and writes cellSize directly to offsets[32769].
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

const OVERSIZED_EXTENT_CAP: f32 = 1.0;
const OVERSIZED_BUCKET: u32 = 32767u;

struct HashBuildParams {
  numPrims: u32,
  primKind: u32,    // 0 = triangles (vec4<u32> faces), 1 = edges (vec2<u32> edges)
  queryRadius: f32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: HashBuildParams;
@group(0) @binding(1) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsU32: array<u32>; // 4 u32/face OR 2 u32/edge
@group(0) @binding(3) var<storage, read_write> centers: array<vec4<f32>>; // [2*p]=vec4(lo, ext), [2*p+1]=vec4(hi, 0)
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> countsOrCursors: array<atomic<u32>>; // length 32768
@group(0) @binding(6) var<storage, read_write> metaU32: array<atomic<u32>>;         // [0]=maxExtentU32, [1]=cellSizeU32
@group(0) @binding(7) var<storage, read_write> orderOut: array<vec4<f32>>;          // [2*s]=vec4(lo, bitcast(p)), [2*s+1]=vec4(hi, 0)
@group(0) @binding(8) var<storage, read_write> offsetsOut: array<u32>;              // [32769] = bitcast<u32>(cellSize)

var<workgroup> smemExt: array<f32, 64>;

fn mod31(v: i32) -> u32 {
  let r = v % 31;
  return u32(select(r, r + 31, r < 0));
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
    var lo = vec3<f32>(0.0);
    var hi = vec3<f32>(0.0);
    if (params.primKind == 0u) {
      let a = candPin[primsU32[p * 4u]].xyz;
      let b = candPin[primsU32[p * 4u + 1u]].xyz;
      let c = candPin[primsU32[p * 4u + 2u]].xyz;
      lo = min(a, min(b, c));
      hi = max(a, max(b, c));
    } else {
      let a = candPin[primsU32[p * 2u]].xyz;
      let b = candPin[primsU32[p * 2u + 1u]].xyz;
      lo = min(a, b);
      hi = max(a, b);
    }

    let ext = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z));
    centers[p * 2u] = vec4<f32>(lo, ext);
    centers[p * 2u + 1u] = vec4<f32>(hi, 0.0);
    if (ext > 0.0 && ext <= OVERSIZED_EXTENT_CAP) {
      localExt = ext;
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
  if (p == 0u) {
    let cellBits = bitcast<u32>(cell);
    atomicStore(&metaU32[1], cellBits);
    offsetsOut[32769u] = cellBits;
  }
  if (p >= params.numPrims) { return; }

  let loExt = centers[p * 2u];
  var key = OVERSIZED_BUCKET;
  if (loExt.w <= OVERSIZED_EXTENT_CAP) {
    let hi = centers[p * 2u + 1u].xyz;
    let c = 0.5 * (loExt.xyz + hi);
    let kx = u32(i32(floor(c.x / cell)) & 31);
    let ky = u32(i32(floor(c.y / cell)) & 31);
    let kz = mod31(i32(floor(c.z / cell)));
    key = kx + 32u * ky + 1024u * kz; // strictly in [0, 31743], disjoint from OVERSIZED_BUCKET
  }
  keys[p] = key;
  atomicAdd(&countsOrCursors[key], 1u);
}

@compute @workgroup_size(64)
fn hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.numPrims) { return; }

  let key = keys[p];
  let slot = atomicAdd(&countsOrCursors[key], 1u);
  let lo = centers[p * 2u].xyz;
  let hi = centers[p * 2u + 1u].xyz;
  orderOut[slot * 2u] = vec4<f32>(lo, bitcast<f32>(p));
  orderOut[slot * 2u + 1u] = vec4<f32>(hi, 0.0);
}

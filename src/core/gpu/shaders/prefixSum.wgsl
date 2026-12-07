// 3-level Blelloch exclusive prefix sum for 32^3 = 32,768 spatial hash cells.
// Level 1: 128 workgroups of 128 threads (256 elements/wg) -> offsets[32768], blockSums[128]
// Level 2: 1 workgroup of 64 threads (128 elements) -> scanned blockSums[128], total in offsets[32768]
// Level 3: 128 workgroups of 128 threads -> adds blockSums[wgId] to offsets[0..32767]
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> offsets: array<u32>;   // length 32770 (32769 + cellSize slot)
@group(0) @binding(2) var<storage, read_write> blockSums: array<u32>; // length 128

var<workgroup> temp: array<u32, 256>;

@compute @workgroup_size(128)
fn scan_blocks(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let base = wgId.x * 256u;
  temp[2u * tid] = counts[base + 2u * tid];
  temp[2u * tid + 1u] = counts[base + 2u * tid + 1u];

  var offset = 1u;
  for (var d = 128u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
  }

  if (tid == 0u) {
    blockSums[wgId.x] = temp[255u];
    temp[255u] = 0u;
  }

  for (var d = 1u; d < 256u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
  }
  workgroupBarrier();

  offsets[base + 2u * tid] = temp[2u * tid];
  offsets[base + 2u * tid + 1u] = temp[2u * tid + 1u];
}

var<workgroup> tempB: array<u32, 128>;

@compute @workgroup_size(64)
fn scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  tempB[2u * tid] = blockSums[2u * tid];
  tempB[2u * tid + 1u] = blockSums[2u * tid + 1u];

  var offset = 1u;
  for (var d = 64u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      tempB[bi] = tempB[bi] + tempB[ai];
    }
    offset = offset << 1u;
  }

  if (tid == 0u) {
    offsets[32768u] = tempB[127u];
    tempB[127u] = 0u;
  }

  for (var d = 1u; d < 128u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = tempB[ai];
      tempB[ai] = tempB[bi];
      tempB[bi] = tempB[bi] + t;
    }
  }
  workgroupBarrier();

  blockSums[2u * tid] = tempB[2u * tid];
  blockSums[2u * tid + 1u] = tempB[2u * tid + 1u];
}

@compute @workgroup_size(128)
fn scan_add_offsets(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let base = wgId.x * 256u;
  let add = blockSums[wgId.x];
  offsets[base + 2u * tid] = offsets[base + 2u * tid] + add;
  offsets[base + 2u * tid + 1u] = offsets[base + 2u * tid + 1u] + add;
}

// Adaptive & fused Face+Edge exclusive prefix sum for spatial hash histograms.
// Supports TWO tiers via unified [face | edge] buffers (wgId.y = 0 for faces, 1 for edges):
//   - Small tier (2,048 cells): `scan_single_2048` finishes BOTH face & edge scans in ONE dispatch!
//   - Large tier (32,768 cells): 3-level Blelloch scan finishes BOTH face & edge scans in 3 dispatches (vs 6).
// Always writes finalized offsets into `counts` in-place so `counts` acts immediately as scatter cursors.
// Storage buffers: 3 (<= 8 WebGPU baseline limit).

struct ScanParams {
  hashCells: u32,      // 2048 or 32768
  offsetsStride: u32,  // hashCells + 2 (leaves room for [total, cellSize])
  blocksPerGrid: u32,  // hashCells / 256 (8 or 128)
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ScanParams;
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;    // length 2 * hashCells
@group(0) @binding(2) var<storage, read_write> offsets: array<u32>;   // length 2 * (hashCells + 2)
@group(0) @binding(3) var<storage, read_write> blockSums: array<u32>; // length 2 * 128

var<workgroup> temp: array<u32, 256>;

// ── Small Tier: 1-Pass 2048-Element Scan (wgId.x = 0 faces, 1 edges) ────────
@compute @workgroup_size(256)
fn scan_single_2048(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let grid = wgId.x; // 0 = faces, 1 = edges
  let tid = lid.x;
  let cBase = grid * params.hashCells + tid * 8u;
  let oBase = grid * params.offsetsStride + tid * 8u;

  var v0 = counts[cBase + 0u];
  var v1 = counts[cBase + 1u];
  var v2 = counts[cBase + 2u];
  var v3 = counts[cBase + 3u];
  var v4 = counts[cBase + 4u];
  var v5 = counts[cBase + 5u];
  var v6 = counts[cBase + 6u];
  var v7 = counts[cBase + 7u];

  // Local exclusive prefix sum of 8 elements
  let s0 = 0u;
  let s1 = v0;
  let s2 = s1 + v1;
  let s3 = s2 + v2;
  let s4 = s3 + v3;
  let s5 = s4 + v4;
  let s6 = s5 + v5;
  let s7 = s6 + v6;
  let localSum = s7 + v7;

  temp[tid] = localSum;
  workgroupBarrier();

  // Blelloch up-sweep over 256 thread sums
  var offset = 1u;
  for (var d = 128u; d > 0u; d = d >> 1u) {
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
    workgroupBarrier();
  }

  if (tid == 0u) {
    offsets[grid * params.offsetsStride + params.hashCells] = temp[255u];
    temp[255u] = 0u;
  }
  workgroupBarrier();

  // Blelloch down-sweep
  for (var d = 1u; d < 256u; d = d << 1u) {
    offset = offset >> 1u;
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
    workgroupBarrier();
  }

  let prefix = temp[tid];
  let r0 = prefix + s0;
  let r1 = prefix + s1;
  let r2 = prefix + s2;
  let r3 = prefix + s3;
  let r4 = prefix + s4;
  let r5 = prefix + s5;
  let r6 = prefix + s6;
  let r7 = prefix + s7;

  offsets[oBase + 0u] = r0; counts[cBase + 0u] = r0;
  offsets[oBase + 1u] = r1; counts[cBase + 1u] = r1;
  offsets[oBase + 2u] = r2; counts[cBase + 2u] = r2;
  offsets[oBase + 3u] = r3; counts[cBase + 3u] = r3;
  offsets[oBase + 4u] = r4; counts[cBase + 4u] = r4;
  offsets[oBase + 5u] = r5; counts[cBase + 5u] = r5;
  offsets[oBase + 6u] = r6; counts[cBase + 6u] = r6;
  offsets[oBase + 7u] = r7; counts[cBase + 7u] = r7;
}

// ── Large Tier: Fused 3-Level Blelloch Scan (wgId.y = 0 faces, 1 edges) ─────
@compute @workgroup_size(128)
fn scan_blocks(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let grid = wgId.y;
  let tid = lid.x;
  let cBase = grid * params.hashCells + wgId.x * 256u;
  let oBase = grid * params.offsetsStride + wgId.x * 256u;
  temp[2u * tid] = counts[cBase + 2u * tid];
  temp[2u * tid + 1u] = counts[cBase + 2u * tid + 1u];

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
    blockSums[grid * 128u + wgId.x] = temp[255u];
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

  offsets[oBase + 2u * tid] = temp[2u * tid];
  offsets[oBase + 2u * tid + 1u] = temp[2u * tid + 1u];
}

var<workgroup> tempB: array<u32, 128>;

@compute @workgroup_size(64)
fn scan_block_sums(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let grid = wgId.y;
  let tid = lid.x;
  let bBase = grid * 128u;
  tempB[2u * tid] = blockSums[bBase + 2u * tid];
  tempB[2u * tid + 1u] = blockSums[bBase + 2u * tid + 1u];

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
    offsets[grid * params.offsetsStride + params.hashCells] = tempB[127u];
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

  blockSums[bBase + 2u * tid] = tempB[2u * tid];
  blockSums[bBase + 2u * tid + 1u] = tempB[2u * tid + 1u];
}

@compute @workgroup_size(128)
fn scan_add_offsets(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let grid = wgId.y;
  let tid = lid.x;
  let cBase = grid * params.hashCells + wgId.x * 256u;
  let oBase = grid * params.offsetsStride + wgId.x * 256u;
  let add = blockSums[grid * 128u + wgId.x];
  let v0 = offsets[oBase + 2u * tid] + add;
  let v1 = offsets[oBase + 2u * tid + 1u] + add;
  offsets[oBase + 2u * tid] = v0;
  offsets[oBase + 2u * tid + 1u] = v1;
  counts[cBase + 2u * tid] = v0;
  counts[cBase + 2u * tid + 1u] = v1;
}

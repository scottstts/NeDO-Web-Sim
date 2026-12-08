// GPU-resident indirect dispatch control for zero-stall conditional spatial-hash refresh
// and pair-count-driven contact & DAT passes (including gated inactive DAT retry sweeps).
// Storage buffers: 5 (<= 8 WebGPU baseline limit).

struct IndirectParams {
  numVerts: u32,
  numFaces: u32,
  numEdges: u32,
  vtCap: u32,
  eeCap: u32,
  forceRefresh: u32,
  _pad0: u32,
  _pad1: u32,
}

// indirectArgs layout (each entry = 3 u32s = (x, y, z) for dispatchWorkgroupsIndirect):
//   [0..2]   = vtPairWg        (ceil(min(vtCount, vtCap) / 64), 1, 1)
//   [3..5]   = eePairWg        (ceil(min(eeCount, eeCap) / 64), 1, 1)
//   [6..8]   = refreshFaceWg   (ceil(numFaces / 64) if refresh else 0)
//   [9..11]  = refreshEdgeWg   (ceil(numEdges / 64) if refresh else 0)
//   [12..14] = refreshVertWg   (ceil(numVerts / 64) if refresh else 0)
//   [15..17] = refreshScanWg   (128 if refresh else 0)
//   [18..20] = refreshScan1Wg  (1 if refresh else 0)
//   [21..23] = refreshClearWg  (256 if refresh else 0 -> clears 32768 cells @ wg_size(128))
//   [24..26] = refreshVtPairWg (vtPairWg if refresh just ran else 0 -> gates inactive DAT retries!)
//   [27..29] = refreshEePairWg (eePairWg if refresh just ran else 0 -> gates inactive DAT retries!)

@group(0) @binding(0) var<uniform> params: IndirectParams;
@group(0) @binding(1) var<storage, read_write> refreshFlag: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<u32>;      // [0]=vtCount, [1]=eeCount, [2]=vtOv, [3]=eeOv
@group(0) @binding(3) var<storage, read_write> indirectArgs: array<u32>;  // length 30
@group(0) @binding(4) var<storage, read_write> faceHashMeta: array<u32>;  // [0]=maxExt, [1]=cellSize
@group(0) @binding(5) var<storage, read_write> edgeHashMeta: array<u32>;

@compute @workgroup_size(1)
fn prepare_refresh_indirect() {
  let doRefresh = (params.forceRefresh != 0u) || (refreshFlag[0] != 0u);
  if (doRefresh) {
    let faceWg = select(0u, (params.numFaces + 63u) / 64u, params.numFaces > 0u);
    let edgeWg = select(0u, (params.numEdges + 63u) / 64u, params.numEdges > 0u);
    let vertWg = (params.numVerts + 63u) / 64u;

    indirectArgs[6u] = faceWg; indirectArgs[7u] = 1u; indirectArgs[8u] = 1u;
    indirectArgs[9u] = edgeWg; indirectArgs[10u] = 1u; indirectArgs[11u] = 1u;
    indirectArgs[12u] = vertWg; indirectArgs[13u] = 1u; indirectArgs[14u] = 1u;
    indirectArgs[15u] = 128u; indirectArgs[16u] = 1u; indirectArgs[17u] = 1u;
    indirectArgs[18u] = 1u; indirectArgs[19u] = 1u; indirectArgs[20u] = 1u;
    indirectArgs[21u] = 256u; indirectArgs[22u] = 1u; indirectArgs[23u] = 1u;

    counters[0u] = 0u;
    counters[1u] = 0u;
    faceHashMeta[0u] = 0u;
    faceHashMeta[1u] = 0u;
    edgeHashMeta[0u] = 0u;
    edgeHashMeta[1u] = 0u;
  } else {
    for (var s = 6u; s < 30u; s = s + 3u) {
      indirectArgs[s] = 0u;
      indirectArgs[s + 1u] = 1u;
      indirectArgs[s + 2u] = 1u;
    }
  }
}

@compute @workgroup_size(1)
fn finalize_pair_indirect() {
  let vtN = min(counters[0u], params.vtCap);
  let eeN = min(counters[1u], params.eeCap);
  let vtWg = select(0u, (vtN + 63u) / 64u, vtN > 0u);
  let eeWg = select(0u, (eeN + 63u) / 64u, eeN > 0u);
  indirectArgs[0u] = vtWg;
  indirectArgs[1u] = 1u;
  indirectArgs[2u] = 1u;
  indirectArgs[3u] = eeWg;
  indirectArgs[4u] = 1u;
  indirectArgs[5u] = 1u;

  let didRefresh = indirectArgs[12u] != 0u;
  indirectArgs[24u] = select(0u, vtWg, didRefresh);
  indirectArgs[25u] = 1u;
  indirectArgs[26u] = 1u;
  indirectArgs[27u] = select(0u, eeWg, didRefresh);
  indirectArgs[28u] = 1u;
  indirectArgs[29u] = 1u;
}

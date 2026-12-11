// Stage 4 of NeDO GNN: Finalize per-group mean pool -> scale_head(96->96->3) -> update log_scale,
// and clear poolBuckets & groupStats in-place so the solver runs in a single compute pass with zero blit clears!
// 1 workgroup of 96 threads = 1 solver group g.
// Storage buffers: 4 (<= 8 WebGPU baseline limit).

struct NnStageParams {
  numVerts: u32,
  numGroups: u32,
  wgStride: u32,
  poolBuckets: u32,
  maxLogScale: f32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

const MIN_LOG_SCALE: f32 = -20.0;
const MAX_LOG_SCALE: f32 = 2.0;
const W_SCALE0_W: u32 = 104068u;
const W_SCALE0_B: u32 = 113284u;
const W_SCALE2_W: u32 = 113380u;
const W_SCALE2_B: u32 = 113668u;

@group(0) @binding(0) var<uniform> params: NnStageParams;
@group(0) @binding(1) var<storage, read_write> poolBuckets: array<u32>;
@group(0) @binding(2) var<storage, read_write> groupStats: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> groupState: array<vec4<f32>>;

var<workgroup> smem: array<f32, 96>;
var<workgroup> smemOut: array<f32, 4>;
var<workgroup> smVertCount: u32;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

@compute @workgroup_size(96)
fn nn_scale_head(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let g = wgId.x;
  if (g >= params.numGroups) { return; }
  let c = lid.x;

  if (c == 0u) {
    smVertCount = groupStats[g * 4u + 3u];
  }
  let vertCountU = workgroupUniformLoad(&smVertCount);
  // Clear groupStats[g * 4 .. g * 4 + 3] in-place after reading vertCount
  if (c < 4u) {
    groupStats[g * 4u + c] = 0u;
  }
  if (vertCountU == 0u) { return; }

  // Sum across all striped pool buckets for group g, clearing each slot in-place for the next iteration
  var sum = 0.0;
  let baseBucket = g * params.poolBuckets;
  for (var b = 0u; b < params.poolBuckets; b = b + 1u) {
    let idx = (baseBucket + b) * 96u + c;
    sum = sum + bitcast<f32>(poolBuckets[idx]);
    poolBuckets[idx] = 0u;
  }
  let vertCount = max(f32(vertCountU), 1.0);
  smem[c] = sum / vertCount;
  workgroupBarrier();

  // scale_head.0: Linear(96 -> 96, SiLU)
  var s0 = weights[W_SCALE0_B + c];
  for (var k = 0u; k < 96u; k = k + 1u) {
    s0 = fma(smem[k], weights[W_SCALE0_W + k * 96u + c], s0);
  }
  let h = silu(s0);
  workgroupBarrier();
  smem[c] = h;
  workgroupBarrier();

  // scale_head.2: Linear(96 -> 3) -> controller = 2 * tanh(z / 2) - 1
  if (c < 3u) {
    var z = weights[W_SCALE2_B + c];
    for (var k = 0u; k < 96u; k = k + 1u) {
      z = fma(smem[k], weights[W_SCALE2_W + k * 3u + c], z);
    }
    let zFinite = (z == z) && (abs(z) < 1e30);
    let ctrl = select(0.0, 2.0 * tanh(clamp(z * 0.5, -20.0, 20.0)) - 1.0, zFinite);
    let prev = groupState[g];
    let prevVal = prev[c];
    let prevFinite = (prevVal == prevVal) && (abs(prevVal) < 1e30);
    let prevSafe = select(-9.0, prevVal, prevFinite);
    let upperLogScale = clamp(params.maxLogScale, MIN_LOG_SCALE, MAX_LOG_SCALE);
    smemOut[c] = clamp(prevSafe + ctrl, MIN_LOG_SCALE, upperLogScale);
  }
  workgroupBarrier();

  if (c == 0u) {
    let prev = groupState[g];
    groupState[g] = vec4<f32>(smemOut[0], smemOut[1], smemOut[2], prev.w);
  }
}

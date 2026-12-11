// GPU per-body AABB reduction (1 workgroup of 128 threads per body).
// Computes tight world AABB covering posMass (plus posMass + velCurr * dt and driven pinTargets
// for active bodies) and packs live body state flags + collisionFilter into bodyAabbs[b*2+0..1].w.
// Storage buffers: 7 (<= 8 WebGPU baseline limit).

struct BroadphaseParams {
  numBodies: u32,
  numVerts: u32,
  numColliders: u32,
  bodyMetaBase: u32,
  dt: f32,
  aabbPad: f32,
  sleepingEnabled: u32,
  _pad0: u32,
}

const META_DISABLED: u32 = 1u;
const META_INACTIVE: u32 = 2u;
const META_ALLOW_SELF: u32 = 4u;

@group(0) @binding(0) var<uniform> params: BroadphaseParams;
@group(0) @binding(1) var<storage, read> bodyRanges: array<vec4<u32>>; // x=vOff, y=vCnt, z=id, w=collisionFilter
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> velCurr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> candPin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bodyAabbs: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> refreshFlag: array<u32>; // [1]=anyNeedsHash reset each substep
@group(0) @binding(7) var<storage, read> pinTargets: array<vec4<f32>>;

var<workgroup> smMin: array<vec3<f32>, 128>;
var<workgroup> smMax: array<vec3<f32>, 128>;

@compute @workgroup_size(128)
fn reduce_body_aabbs(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let lane = lid.x;
  let range = bodyRanges[b];
  let vOff = range.x;
  let vCnt = range.y;

  var lo = vec3<f32>(1e30);
  var hi = vec3<f32>(-1e30);

  if (vCnt > 0u) {
    let flags0 = bitcast<u32>(candPin[vOff].w);
    let isDisabled = (flags0 & 0x20000000u) != 0u;
    let isInactive = (flags0 & 0x8000u) != 0u;
    if (!isDisabled) {
      let dt = params.dt;
      for (var i = lane; i < vCnt; i = i + 128u) {
        let gv = vOff + i;
        let p = posMass[gv].xyz;
        if (p.x == p.x && p.y == p.y && p.z == p.z && abs(p.x) < 1e30 && abs(p.y) < 1e30 && abs(p.z) < 1e30) {
          lo = min(lo, p);
          hi = max(hi, p);
          if (!isInactive) {
            let vFlags = bitcast<u32>(candPin[gv].w);
            let pNext = select(p + velCurr[gv].xyz * dt, pinTargets[gv].xyz, (vFlags & 1u) != 0u);
            if (pNext.x == pNext.x && pNext.y == pNext.y && pNext.z == pNext.z &&
                abs(pNext.x) < 1e30 && abs(pNext.y) < 1e30 && abs(pNext.z) < 1e30) {
              lo = min(lo, pNext);
              hi = max(hi, pNext);
            }
          }
        }
      }
    }
  }

  smMin[lane] = lo;
  smMax[lane] = hi;
  workgroupBarrier();

  for (var s = 64u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smMin[lane] = min(smMin[lane], smMin[lane + s]);
      smMax[lane] = max(smMax[lane], smMax[lane + s]);
    }
    workgroupBarrier();
  }

  if (lane == 0u) {
    var bMeta = 0u;
    if (vCnt > 0u) {
      let f0 = bitcast<u32>(candPin[vOff].w);
      if ((f0 & 0x20000000u) != 0u) { bMeta = bMeta | META_DISABLED; }
      if ((f0 & 0x8000u) != 0u) { bMeta = bMeta | META_INACTIVE; }
      if ((f0 & 0x40000000u) != 0u) { bMeta = bMeta | META_ALLOW_SELF; }
      let grp = (f0 >> 1u) & 0x3fffu;
      bMeta = bMeta | (grp << 4u);
    } else {
      bMeta = META_DISABLED | META_INACTIVE;
    }
    let valid = (vCnt > 0u) && ((bMeta & META_DISABLED) == 0u);
    let outLo = select(vec3<f32>(0.0), smMin[0], valid);
    let outHi = select(vec3<f32>(0.0), smMax[0], valid);
    bodyAabbs[b * 2u + 0u] = vec4<f32>(outLo, bitcast<f32>(bMeta));
    bodyAabbs[b * 2u + 1u] = vec4<f32>(outHi, bitcast<f32>(range.w));
    if (b == 0u) {
      refreshFlag[1u] = 0u;
    }
  }
}

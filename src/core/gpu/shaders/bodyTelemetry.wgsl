// Compact per-body GPU telemetry reduction (80 bytes / body, zero global atomics).
// 1 workgroup of 128 threads = 1 deformable body.
// Computes: center of mass, total mass, mass-weighted mean velocity, kinetic energy,
// max vertex speed, world-space AABB, active collider contact vertex count, grounded mass,
// and total analytic collider contact normal load.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct TelemetryParams {
  numBodies: u32,
  numColliders: u32,
  bodyContactRadius: f32,
  bodyContactStiffness: f32,
}

struct AnalyticCollider {
  info: vec4<f32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  prevP0: vec4<f32>,
  prevP1: vec4<f32>,
  quat: vec4<f32>,
  prevQuat: vec4<f32>,
}

// Output layout per body b (5 vec4<f32> = 80 bytes):
//   [5*b + 0] = vec4(com.x, com.y, com.z, totalMass)
//   [5*b + 1] = vec4(meanVel.x, meanVel.y, meanVel.z, kineticEnergy)
//   [5*b + 2] = vec4(aabbMin.x, aabbMin.y, aabbMin.z, maxSpeed)
//   [5*b + 3] = vec4(aabbMax.x, aabbMax.y, aabbMax.z, totalContactLoad)
//   [5*b + 4] = vec4(f32(contactVertexCount), groundedMassFraction, f32(wakeSticky), 0.0)

@group(0) @binding(0) var<uniform> params: TelemetryParams;
@group(0) @binding(1) var<storage, read> bodyRanges: array<vec4<u32>>; // x=vertOffset, y=vertCount, z=id, w=collisionFilter
@group(0) @binding(2) var<storage, read> posMass: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> velCurr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> vertProps: array<vec4<f32>>;  // w=per-body contactRadius
@group(0) @binding(5) var<storage, read> colliders: array<AnalyticCollider>;
@group(0) @binding(6) var<storage, read_write> outTelemetry: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> wakeSticky: array<u32>;
@group(0) @binding(8) var<storage, read> candPin: array<vec4<f32>>;

var<workgroup> smComM: array<vec4<f32>, 128>;
var<workgroup> smVelKe: array<vec4<f32>, 128>;
var<workgroup> smMinSpd: array<vec4<f32>, 128>;
var<workgroup> smMaxLoad: array<vec4<f32>, 128>;
var<workgroup> smContact: array<vec2<f32>, 128>; // x=contactCount, y=groundedMass

fn quat_conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn eval_sdf_gap(c: AnalyticCollider, p: vec3<f32>) -> f32 {
  let ctype = u32(c.info.x + 0.5);
  if (ctype == 0u) {
    return dot(p, c.p0.xyz) - c.p1.x;
  }
  if (ctype == 1u) {
    return length(p - c.p0.xyz) - c.info.w;
  }
  if (ctype == 2u) {
    let ab = c.p1.xyz - c.p0.xyz;
    let abSq = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - c.p0.xyz, ab) / abSq, 0.0, 1.0), abSq > 1e-12);
    return length(p - (c.p0.xyz + t * ab)) - c.info.w;
  }
  if (ctype == 4u) {
    let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
    let radDist = length(localP.xz) - c.info.w;
    let yDist = abs(localP.y) - c.p1.x;
    if (radDist > 0.0 || yDist > 0.0) {
      return length(vec2<f32>(max(radDist, 0.0), max(yDist, 0.0)));
    }
    return max(radDist, yDist);
  }
  let localP = quat_rotate(quat_conj(c.quat), p - c.p0.xyz);
  let q = abs(localP) - c.p1.xyz;
  if (q.x > 0.0 || q.y > 0.0 || q.z > 0.0) {
    return length(max(q, vec3<f32>(0.0)));
  }
  return max(q.x, max(q.y, q.z));
}

@compute @workgroup_size(128)
fn reduce_body_telemetry(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wgId.x;
  if (b >= params.numBodies) { return; }
  let lane = lid.x;
  let range = bodyRanges[b];
  let vOff = range.x;
  let vCnt = range.y;

  var com = vec3<f32>(0.0);
  var massSum = 0.0;
  var mom = vec3<f32>(0.0);
  var ke = 0.0;
  var lo = vec3<f32>(1e30);
  var hi = vec3<f32>(-1e30);
  var maxSpd = 0.0;
  var loadSum = 0.0;
  var contactCnt = 0.0;
  var groundedM = 0.0;

  let isDisabled = (vCnt == 0u) || ((bitcast<u32>(candPin[vOff].w) & 0x20000000u) != 0u);

  for (var i = lane; i < vCnt; i = i + 128u) {
    let gv = vOff + i;
    let pm = posMass[gv];
    let p = pm.xyz;
    let m = pm.w;

    com = com + m * p;
    massSum = massSum + m;
    lo = min(lo, p);
    hi = max(hi, p);

    if (!isDisabled) {
      let v = velCurr[gv].xyz;
      let spd2 = dot(v, v);
      let spd = sqrt(spd2);
      mom = mom + m * v;
      ke = ke + 0.5 * m * spd2;
      maxSpd = max(maxSpd, spd);

      if (params.numColliders > 0u && params.bodyContactStiffness > 0.0) {
        let bFilter = range.w;
        let bGroup = bFilter & 0xffffu;
        let bMask = bFilter >> 16u;
        let r = select(params.bodyContactRadius, vertProps[gv].w, vertProps[gv].w > 0.0);
        var vInContact = false;
        for (var cIdx = 0u; cIdx < params.numColliders; cIdx = cIdx + 1u) {
          let col = colliders[cIdx];
          if (col.info.y < 0.5) { continue; }
          let cFilter = bitcast<u32>(col.p0.w);
          if (((bGroup & (cFilter >> 16u)) == 0u) || (((cFilter & 0xffffu) & bMask) == 0u)) { continue; }
          let gap = eval_sdf_gap(col, p);
          let pen = max(r - gap, 0.0);
          if (pen > 0.0) {
            vInContact = true;
            let k = params.bodyContactStiffness;
            if (pen <= 2.0 * r) {
              loadSum = loadSum + k * (pen / r) * pen;
            } else {
              let x = (pen - 2.0 * r) / (2.0 * r);
              loadSum = loadSum + k * r * (4.0 + 8.0 * tanh(clamp(x, 0.0, 20.0)));
            }
          }
        }
        if (vInContact) {
          contactCnt = contactCnt + 1.0;
          groundedM = groundedM + m;
        }
      }
    }
  }

  smComM[lane] = vec4<f32>(com, massSum);
  smVelKe[lane] = vec4<f32>(mom, ke);
  smMinSpd[lane] = vec4<f32>(lo, maxSpd);
  smMaxLoad[lane] = vec4<f32>(hi, loadSum);
  smContact[lane] = vec2<f32>(contactCnt, groundedM);
  workgroupBarrier();

  for (var s = 64u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      smComM[lane] = smComM[lane] + smComM[lane + s];
      smVelKe[lane] = smVelKe[lane] + smVelKe[lane + s];
      let aMin = smMinSpd[lane];
      let bMin = smMinSpd[lane + s];
      smMinSpd[lane] = vec4<f32>(min(aMin.xyz, bMin.xyz), max(aMin.w, bMin.w));
      let aMax = smMaxLoad[lane];
      let bMax = smMaxLoad[lane + s];
      smMaxLoad[lane] = vec4<f32>(max(aMax.xyz, bMax.xyz), aMax.w + bMax.w);
      smContact[lane] = smContact[lane] + smContact[lane + s];
    }
    workgroupBarrier();
  }

  if (lane == 0u) {
    let cm = smComM[0];
    let vk = smVelKe[0];
    let ms = smMinSpd[0];
    let ml = smMaxLoad[0];
    let ct = smContact[0];
    let invM = select(0.0, 1.0 / cm.w, cm.w > 1e-12);
    let base = b * 5u;
    outTelemetry[base + 0u] = vec4<f32>(cm.xyz * invM, cm.w);
    outTelemetry[base + 1u] = vec4<f32>(vk.xyz * invM, vk.w);
    outTelemetry[base + 2u] = vec4<f32>(select(vec3<f32>(0.0), ms.xyz, vCnt > 0u), ms.w);
    outTelemetry[base + 3u] = vec4<f32>(select(vec3<f32>(0.0), ml.xyz, vCnt > 0u), ml.w);
    let woke = wakeSticky[b];
    if (params.bodyContactStiffness < 0.0) {
      wakeSticky[b] = 0u;
    }
    outTelemetry[base + 4u] = vec4<f32>(ct.x, ct.y * invM, f32(woke), 0.0);
  }
}

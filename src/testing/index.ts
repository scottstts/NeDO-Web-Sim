/**
 * `nedo-web-sim/testing` — Deterministic CPU reference runner and verification helpers.
 */

export {
  createInitialHistory,
  nedoForwardRef,
  erfApprox,
  silu,
  geluExact,
  softClip,
  type OptimizerHistory,
  type NnForwardDebug,
} from '../core/cpu/nnRef.ts';

export {
  computeStretchingCoefficients,
  computeLameParameters,
  evalTriangleStretching,
  evalHingeBending,
  evalTetStableNeoHookean,
  evalContactPotential,
  evalFrictionWork,
  evalPointSpring,
  evalStitchConstraint,
} from '../core/cpu/energyRef.ts';

export {
  stepCpuReference,
  type CpuSceneState,
  type CpuStepConfig,
  type CpuAnalyticCollider,
} from '../core/cpu/CpuReferenceBackend.ts';

/**
 * Count intersecting non-adjacent triangle pairs in a triangle mesh (exact Moller triangle-triangle test).
 * Used by automated contact integrity tests to verify 0 self-intersections / inter-layer penetrations.
 */
export function countTriangleIntersections(
  positions: Float32Array,
  triangles: Uint32Array,
): number {
  const numTris = triangles.length / 3;
  // Precompute AABBs
  const bMin = new Float32Array(numTris * 3);
  const bMax = new Float32Array(numTris * 3);
  for (let f = 0; f < numTris; f++) {
    const i0 = triangles[f * 3], i1 = triangles[f * 3 + 1], i2 = triangles[f * 3 + 2];
    bMin[f * 3] = Math.min(positions[i0 * 3], positions[i1 * 3], positions[i2 * 3]);
    bMin[f * 3 + 1] = Math.min(positions[i0 * 3 + 1], positions[i1 * 3 + 1], positions[i2 * 3 + 1]);
    bMin[f * 3 + 2] = Math.min(positions[i0 * 3 + 2], positions[i1 * 3 + 2], positions[i2 * 3 + 2]);
    bMax[f * 3] = Math.max(positions[i0 * 3], positions[i1 * 3], positions[i2 * 3]);
    bMax[f * 3 + 1] = Math.max(positions[i0 * 3 + 1], positions[i1 * 3 + 1], positions[i2 * 3 + 1]);
    bMax[f * 3 + 2] = Math.max(positions[i0 * 3 + 2], positions[i1 * 3 + 2], positions[i2 * 3 + 2]);
  }

  let count = 0;
  for (let a = 0; a < numTris; a++) {
    const a0 = triangles[a * 3], a1 = triangles[a * 3 + 1], a2 = triangles[a * 3 + 2];
    const axMin = bMin[a * 3], ayMin = bMin[a * 3 + 1], azMin = bMin[a * 3 + 2];
    const axMax = bMax[a * 3], ayMax = bMax[a * 3 + 1], azMax = bMax[a * 3 + 2];

    for (let b = a + 1; b < numTris; b++) {
      if (
        axMax < bMin[b * 3] || bMax[b * 3] < axMin ||
        ayMax < bMin[b * 3 + 1] || bMax[b * 3 + 1] < ayMin ||
        azMax < bMin[b * 3 + 2] || bMax[b * 3 + 2] < azMin
      ) {
        continue;
      }
      const b0 = triangles[b * 3], b1 = triangles[b * 3 + 1], b2 = triangles[b * 3 + 2];
      // Skip triangles sharing any vertex
      if (
        a0 === b0 || a0 === b1 || a0 === b2 ||
        a1 === b0 || a1 === b1 || a1 === b2 ||
        a2 === b0 || a2 === b1 || a2 === b2
      ) {
        continue;
      }
      if (triTriIntersectStrict(positions, a0, a1, a2, b0, b1, b2)) {
        count++;
      }
    }
  }
  return count;
}

function segTriIntersect(
  p: Float32Array,
  u: number,
  v: number,
  a: number,
  b: number,
  c: number,
): boolean {
  const ox = p[u * 3], oy = p[u * 3 + 1], oz = p[u * 3 + 2];
  const dx = p[v * 3] - ox, dy = p[v * 3 + 1] - oy, dz = p[v * 3 + 2] - oz;
  const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
  const e1x = p[b * 3] - ax, e1y = p[b * 3 + 1] - ay, e1z = p[b * 3 + 2] - az;
  const e2x = p[c * 3] - ax, e2y = p[c * 3 + 1] - ay, e2z = p[c * 3 + 2] - az;

  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-12) return false;
  const invDet = 1 / det;

  const tx = ox - ax, ty = oy - ay, tz = oz - az;
  const uB = (tx * px + ty * py + tz * pz) * invDet;
  if (uB < 1e-7 || uB > 1 - 1e-7) return false;

  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const vB = (dx * qx + dy * qy + dz * qz) * invDet;
  if (vB < 1e-7 || uB + vB > 1 - 1e-7) return false;

  const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
  return t > 1e-7 && t < 1 - 1e-7;
}

function triTriIntersectStrict(
  p: Float32Array,
  a0: number, a1: number, a2: number,
  b0: number, b1: number, b2: number,
): boolean {
  return (
    segTriIntersect(p, a0, a1, b0, b1, b2) ||
    segTriIntersect(p, a1, a2, b0, b1, b2) ||
    segTriIntersect(p, a2, a0, b0, b1, b2) ||
    segTriIntersect(p, b0, b1, a0, a1, a2) ||
    segTriIntersect(p, b1, b2, a0, a1, a2) ||
    segTriIntersect(p, b2, b0, a0, a1, a2)
  );
}

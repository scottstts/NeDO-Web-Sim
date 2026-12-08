import { describe, expect, it } from 'vitest';
import {
  computeLameParameters,
  computeStretchingCoefficients,
  evalContactPotential,
  evalFrictionWork,
  evalHingeBending,
  evalPointSpring,
  evalStitchConstraint,
  evalTetStableNeoHookean,
  evalTriangleStretching,
  evalWeightedSpring,
} from '../../src/core/cpu/energyRef.ts';
import { buildClothTopology, buildTetTopology } from '../../src/core/mesh/topology.ts';
import { buildContactExclusionFilters } from '../../src/core/mesh/filters.ts';
import { createClothGrid, createTetBox } from '../../src/core/mesh/primitives.ts';

function checkFiniteDiff(
  pos: Float32Array,
  evalEnergyAndGrad: (p: Float32Array, g?: Float32Array) => number,
  eps = 1e-4,
  relTol = 1e-3,
): { maxRelErr: number; maxAbsErr: number } {
  const grad = new Float32Array(pos.length);
  evalEnergyAndGrad(pos, grad);

  let maxRelErr = 0;
  let maxAbsErr = 0;
  const perturbed = new Float32Array(pos);

  for (let i = 0; i < pos.length; i++) {
    const orig = pos[i];
    perturbed[i] = orig + eps;
    const ePlus = evalEnergyAndGrad(perturbed);
    perturbed[i] = orig - eps;
    const eMinus = evalEnergyAndGrad(perturbed);
    perturbed[i] = orig;

    const fd = (ePlus - eMinus) / (2 * eps);
    const absErr = Math.abs(grad[i] - fd);
    const denom = Math.max(1.0, Math.abs(fd), Math.abs(grad[i]));
    const relErr = absErr / denom;
    if (absErr > maxAbsErr) maxAbsErr = absErr;
    if (relErr > maxRelErr) maxRelErr = relErr;
  }

  expect(maxRelErr).toBeLessThan(relTol);
  return { maxRelErr, maxAbsErr };
}

describe('Physical energy analytical gradients vs central finite differences', () => {
  it('verifies cloth membrane stretching gradient', () => {
    const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2 });
    const topo = buildClothTopology(grid.positions, grid.triangles);
    const { mu, bulk, slope } = computeStretchingCoefficients(15.0, 30.0);

    // Deform non-uniformly so energy & gradient are non-zero
    const deformed = new Float32Array(grid.positions);
    for (let i = 0; i < deformed.length; i++) {
      deformed[i] += 0.04 * Math.sin(i * 1.7 + 0.3);
    }

    checkFiniteDiff(
      deformed,
      (p, g) => {
        let total = 0;
        for (let f = 0; f < topo.numFaces; f++) {
          total += evalTriangleStretching(
            p,
            topo.faces[f * 3],
            topo.faces[f * 3 + 1],
            topo.faces[f * 3 + 2],
            topo.dmInv[f * 4],
            topo.dmInv[f * 4 + 1],
            topo.dmInv[f * 4 + 2],
            topo.dmInv[f * 4 + 3],
            topo.faceArea[f],
            mu,
            bulk,
            slope,
            g,
          );
        }
        return total;
      },
      1e-4,
      1e-3,
    );
  });

  it('verifies cloth dihedral bending gradient (zero and non-zero rest angle)', () => {
    const grid = createClothGrid({ width: 0.5, height: 0.5, segmentsX: 2, segmentsY: 2 });
    const topo = buildClothTopology(grid.positions, grid.triangles);
    const deformed = new Float32Array(grid.positions);
    for (let i = 0; i < grid.vertexCount; i++) {
      deformed[i * 3 + 1] += 0.08 * Math.cos(i * 1.3);
      deformed[i * 3] += 0.02 * Math.sin(i * 2.1);
    }

    checkFiniteDiff(
      deformed,
      (p, g) => {
        let total = 0;
        for (let h = 0; h < topo.numHinges; h++) {
          total += evalHingeBending(
            p,
            topo.hinges[h * 4],
            topo.hinges[h * 4 + 1],
            topo.hinges[h * 4 + 2],
            topo.hinges[h * 4 + 3],
            0.05 * topo.hingeRestLength[h],
            0.15,
            g,
          );
        }
        return total;
      },
      1e-4,
      1e-3,
    );
  });

  it('verifies Stable Neo-Hookean tetrahedral gradient (normal + inverted tet)', () => {
    const box = createTetBox({ size: [0.2, 0.2, 0.2], cells: [1, 1, 1] });
    const topo = buildTetTopology(box.positions, box.tetrahedra);
    const { mu, lam } = computeLameParameters(50_000, 0.4, true);

    const deformed = new Float32Array(box.positions);
    for (let i = 0; i < deformed.length; i++) {
      deformed[i] += 0.03 * Math.sin(i * 2.3 + 0.7);
    }
    // Invert vertex 0 across the box to verify inversion-safe analytical gradient
    deformed[1] -= 0.25;

    checkFiniteDiff(
      deformed,
      (p, g) => {
        let total = 0;
        for (let t = 0; t < topo.numTets; t++) {
          total += evalTetStableNeoHookean(
            p,
            topo.tets[t * 4],
            topo.tets[t * 4 + 1],
            topo.tets[t * 4 + 2],
            topo.tets[t * 4 + 3],
            topo.tetDmInv,
            t * 9,
            topo.tetVolume[t],
            mu,
            lam,
            g,
          );
        }
        return total;
      },
      1e-4,
      1e-3,
    );
  });

  it('verifies contact potential, smoothed Coulomb friction, springs, and stitches', () => {
    // Contact potential dE/dd = -load
    const eps = 1e-6;
    const d = 0.0012;
    const r = 0.002;
    const k = 1500;
    const { load } = evalContactPotential(d, r, k);
    const ePlus = evalContactPotential(d + eps, r, k).energy;
    const eMinus = evalContactPotential(d - eps, r, k).energy;
    const fd = (ePlus - eMinus) / (2 * eps);
    expect(Math.abs(-load - fd)).toBeLessThan(1e-3);

    // Friction work gradient in both sticking (dist < eps) and slipping (dist > eps) regimes
    const n = [0, 1, 0] as const;
    for (const rel of [
      [0.0002, 0.001, -0.0001], // sticking
      [0.02, -0.005, 0.015], // slipping
    ]) {
      const f0 = evalFrictionWork(rel[0], rel[1], rel[2], n[0], n[1], n[2], 12.5, 0.001);
      const grads = [f0.gx, f0.gy, f0.gz];
      for (let c = 0; c < 3; c++) {
        const p1 = [...rel]; p1[c] += 1e-6;
        const p2 = [...rel]; p2[c] -= 1e-6;
        const fPlus = evalFrictionWork(p1[0], p1[1], p1[2], n[0], n[1], n[2], 12.5, 0.001).energy;
        const fMinus = evalFrictionWork(p2[0], p2[1], p2[2], n[0], n[1], n[2], 12.5, 0.001).energy;
        expect(Math.abs(grads[c] - (fPlus - fMinus) / 2e-6)).toBeLessThan(1e-3);
      }
    }

    // Spring + stitch finite difference (quadratic energy: central FD is exact; eps=1e-3 avoids FP32 rounding noise)
    const pts = new Float32Array([0.1, 0.2, 0.3, -0.2, 0.4, 0.1, 0.3, -0.1, 0.5]);
    checkFiniteDiff(
      pts,
      (p, g) =>
        evalPointSpring(p, 0, 0.5, 0.6, -0.1, 250, g) +
        evalStitchConstraint(p, 0, 1, 2, 0.35, 800, g),
      1e-3,
      1e-4,
    );
  });

  it('verifies rotation-invariant Rayleigh strain-rate damping (3D tet + 2D cloth) and C^1 Jacobian barrier gradients', () => {
    const box = createTetBox({ size: [0.2, 0.2, 0.2], cells: [1, 1, 1] });
    const topo = buildTetTopology(box.positions, box.tetrahedra);
    const { mu, lam } = computeLameParameters(30_000, 0.44, true);

    const prevPos = new Float32Array(box.positions);
    const deformed = new Float32Array(box.positions);
    for (let i = 0; i < deformed.length; i++) {
      deformed[i] += 0.025 * Math.sin(i * 1.9 + 0.5);
    }

    // 1. Central FD check on 3D tet with Rayleigh strainDamping + C^1 Jacobian barrier
    checkFiniteDiff(
      deformed,
      (p, g) => {
        let total = 0;
        for (let t = 0; t < topo.numTets; t++) {
          total += evalTetStableNeoHookean(
            p,
            topo.tets[t * 4], topo.tets[t * 4 + 1], topo.tets[t * 4 + 2], topo.tets[t * 4 + 3],
            topo.tetDmInv, t * 9, topo.tetVolume[t], mu, lam,
            g, prevPos, 0.005, 300.0, 0.95,
          );
        }
        return total;
      },
      1e-4,
      1e-3,
    );

    // 2. Exact zero viscous force under large rigid 3D rotation + translation!
    const theta = 0.73;
    const c = Math.cos(theta), s = Math.sin(theta);
    const rotated = new Float32Array(prevPos.length);
    for (let i = 0; i < prevPos.length / 3; i++) {
      const x = prevPos[i * 3], y = prevPos[i * 3 + 1], z = prevPos[i * 3 + 2];
      rotated[i * 3] = c * x + s * z + 1.25;
      rotated[i * 3 + 1] = y - 0.85;
      rotated[i * 3 + 2] = -s * x + c * z + 0.42;
    }
    const gNoDamp = new Float32Array(rotated.length);
    const gWithDamp = new Float32Array(rotated.length);
    for (let t = 0; t < topo.numTets; t++) {
      evalTetStableNeoHookean(
        rotated, topo.tets[t * 4], topo.tets[t * 4 + 1], topo.tets[t * 4 + 2], topo.tets[t * 4 + 3],
        topo.tetDmInv, t * 9, topo.tetVolume[t], mu, lam, gNoDamp, prevPos, 0.0, 300.0, 0,
      );
      evalTetStableNeoHookean(
        rotated, topo.tets[t * 4], topo.tets[t * 4 + 1], topo.tets[t * 4 + 2], topo.tets[t * 4 + 3],
        topo.tetDmInv, t * 9, topo.tetVolume[t], mu, lam, gWithDamp, prevPos, 0.005, 300.0, 0,
      );
    }
    let maxRigidDiff = 0;
    for (let i = 0; i < gNoDamp.length; i++) {
      maxRigidDiff = Math.max(maxRigidDiff, Math.abs(gWithDamp[i] - gNoDamp[i]));
    }
    expect(maxRigidDiff).toBeLessThan(1e-3);

    // 3. Central FD check on 2D cloth membrane with Rayleigh strainDamping
    const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2 });
    const cTopo = buildClothTopology(grid.positions, grid.triangles);
    const { mu: cMu, bulk: cBulk, slope: cSlope } = computeStretchingCoefficients(15.0, 30.0);
    const cDef = new Float32Array(grid.positions);
    for (let i = 0; i < cDef.length; i++) cDef[i] += 0.03 * Math.cos(i * 1.4);
    checkFiniteDiff(
      cDef,
      (p, g) => {
        let total = 0;
        for (let f = 0; f < cTopo.numFaces; f++) {
          total += evalTriangleStretching(
            p, cTopo.faces[f * 3], cTopo.faces[f * 3 + 1], cTopo.faces[f * 3 + 2],
            cTopo.dmInv[f * 4], cTopo.dmInv[f * 4 + 1], cTopo.dmInv[f * 4 + 2], cTopo.dmInv[f * 4 + 3],
            cTopo.faceArea[f], cMu, cBulk, cSlope, g, grid.positions, 0.008, 300.0,
          );
        }
        return total;
      },
      1e-4,
      1e-3,
    );
  });

  it('verifies 4-vertex barycentric weighted spring gradient, force cap, and velocity damping', () => {
    const pts = new Float32Array([0, 0, 0, 0.2, 0, 0, 0, 0.2, 0, 0, 0, 0.2]);
    const verts: [number, number, number, number] = [0, 1, 2, 3];
    const weights: [number, number, number, number] = [0.4, 0.3, 0.2, 0.1];

    // Uncapped weighted spring matches central FD
    checkFiniteDiff(
      pts,
      (p, g) => evalWeightedSpring(p, null, verts, weights, 0.5, 0.4, -0.2, 200, 0, 0, 0, g),
      1e-3,
      1e-4,
    );

    // Force-capped weighted spring bounds total nodal force magnitude strictly to maxForce
    const gradCap = new Float32Array(pts.length);
    evalWeightedSpring(pts, null, verts, weights, 10.0, 0.0, 0.0, 500, 3.5, 0, 0, gradCap);
    let sumFx = 0, sumFy = 0, sumFz = 0;
    for (let i = 0; i < 4; i++) {
      sumFx += gradCap[i * 3];
      sumFy += gradCap[i * 3 + 1];
      sumFz += gradCap[i * 3 + 2];
    }
    expect(Math.hypot(sumFx, sumFy, sumFz)).toBeCloseTo(3.5, 5);
  });

  it('wraps dihedral bending across ±π when preserveRestCurvature is active and matches central FD', () => {
    const angRest = 2.88; // +165 deg
    const angPert = -2.88; // -165 deg (30 deg across the ±π cut from angRest)
    const restPos = new Float32Array([
      0, 0, 0,
      0, 0, 1,
      1, 0, 0.5,
      Math.cos(Math.PI - angRest), Math.sin(Math.PI - angRest), 0.5,
    ]);
    const pertPos = new Float32Array([
      0, 0, 0,
      0, 0, 1,
      1, 0, 0.5,
      Math.cos(Math.PI - angPert), Math.sin(Math.PI - angPert), 0.5,
    ]);
    const tris = new Uint32Array([2, 0, 1, 3, 1, 0]);
    const topo = buildClothTopology(restPos, tris, true);
    expect(topo.numHinges).toBe(1);
    const h = topo.hinges;
    const w = 0.01 * topo.hingeRestLength[0];
    const rAng = topo.hingeRestAngle[0];

    // Gradient must push v3 in +Y (shortest 30-deg path through π, NOT -330 deg the long way)
    const grad = new Float32Array(pertPos.length);
    const e = evalHingeBending(pertPos, h[0], h[1], h[2], h[3], w, rAng, grad);
    const expectedDelta = 2 * Math.PI - 2 * angRest; // ~0.5236 rad
    expect(e).toBeCloseTo(0.5 * w * expectedDelta * expectedDelta, 4);
    expect(grad[3 * 3 + 1]).toBeLessThan(0); // -grad_y > 0 pulls v3 upward in +Y

    // Central FD must match wrapped analytical gradient
    checkFiniteDiff(
      pertPos,
      (p, g) => evalHingeBending(p, h[0], h[1], h[2], h[3], w, rAng, g),
      1e-4,
      1e-3,
    );
  });

  it('builds upstream stitch_contact_filter_keys equivalence exclusions for r=0 and fractional stitches', () => {
    // Two disjoint 1-triangle panels: panel A (0,1,2), panel B (3,4,5)
    const faces = new Uint32Array([0, 1, 2, 3, 4, 5]);
    const edges = new Uint32Array([0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3]);
    // Stitch v0 to v3 (r=0) and v1 to midpoint of edge (4,5) (r=0.5)
    const filters = buildContactExclusionFilters(faces, edges, 6, 1, undefined, 0, 1e-5, [
      { i: 0, j: 3, k: 4, r: 0.0 },
      { i: 1, j: 4, k: 5, r: 0.5 },
    ]);
    const hasVt = (v: number, f: number) => {
      const s = filters.vtExcluded.rowPtr[v];
      const e = filters.vtExcluded.rowPtr[v + 1];
      for (let k = s; k < e; k++) if (filters.vtExcluded.colIndices[k] === f) return true;
      return false;
    };
    const hasEe = (e0: number, e1: number) => {
      const s = filters.eeExcluded.rowPtr[e0];
      const e = filters.eeExcluded.rowPtr[e0 + 1];
      for (let k = s; k < e; k++) if (filters.eeExcluded.colIndices[k] === e1) return true;
      return false;
    };
    // v0 merged with v3 -> v0 excludes panel B face 1; v3 excludes panel A face 0
    expect(hasVt(0, 1)).toBe(true);
    expect(hasVt(3, 0)).toBe(true);
    // v1 inserted into edge (4,5) on face 1 -> v1 excludes face 1, edge (0,1) excludes edge (4,5)
    expect(hasVt(1, 1)).toBe(true);
    expect(hasEe(0, 4)).toBe(true);
    expect(hasEe(4, 0)).toBe(true);
  });
});

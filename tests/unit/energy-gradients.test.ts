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
} from '../../src/core/cpu/energyRef.ts';
import { buildClothTopology, buildTetTopology } from '../../src/core/mesh/topology.ts';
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
});

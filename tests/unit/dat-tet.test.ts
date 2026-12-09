import { describe, expect, it } from 'vitest';
import { applyTetDatTruncationCpu } from '../../src/core/cpu/datRef.ts';

// Rest tet = unit simplex, so Dm_inv = I and J(s) is the signed volume ratio x6.
const tets = new Uint32Array([0, 1, 2, 3]);
const tetDmInv = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
const rest = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]);

function fractionsFor(current: Float32Array, disp: Float32Array): Float32Array {
  const fractions = new Float32Array([1, 1, 1, 1]);
  applyTetDatTruncationCpu(fractions, current, disp, { tets, tetDmInv, minJacobian: 0.05 }, 0.85);
  return fractions;
}

describe('CPU Tet-DAT truncation (mirror of datTruncateTet.wgsl)', () => {
  it('truncates a crushing step at J = minJacobian, scaled by gamma, on all 4 vertices', () => {
    // Vertex 1 moves -2 in x: J(s) = 1 - 2s, crosses 0.05 at s = 0.475.
    const disp = new Float32Array([0, 0, 0, -2, 0, 0, 0, 0, 0, 0, 0, 0]);
    const f = fractionsFor(rest, disp);
    for (const v of f) expect(v).toBeCloseTo(0.475 * 0.85, 3);
  });

  it('leaves a healthy non-crushing step untruncated', () => {
    const disp = new Float32Array([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1]);
    const f = fractionsFor(rest, disp);
    for (const v of f) expect(v).toBe(1);
  });

  it('never deadlocks an already-inverted tet (hysteresis free band)', () => {
    // J = -0.1 <= jFloor: recovery displacement must pass through untruncated.
    const inverted = new Float32Array([0, 0, 0, -0.1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const disp = new Float32Array([0, 0, 0, 1.1, 0, 0, 0, 0, 0, 0, 0, 0]);
    const f = fractionsFor(inverted, disp);
    for (const v of f) expect(v).toBe(1);
  });
});

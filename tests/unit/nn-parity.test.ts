import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadDefaultWeights } from '../../src/weights/index.ts';
import { buildMeshGraphCSR } from '../../src/core/mesh/topology.ts';
import { createInitialHistory, nedoForwardRef } from '../../src/core/cpu/nnRef.ts';

interface ParityFixture {
  upstream_commit: string;
  checkpoint: string;
  cases: Array<{
    name: string;
    num_vertices: number;
    undirected_edges: [number, number][];
    pinned: boolean[];
    iterations: Array<{
      gradient: [number, number, number][];
      accepted_scale_v4?: number;
      expected: {
        features: number[][];
        h0_sample: number[][];
        v_sample: number[][];
        mean_sample: number[][];
        normalized_sample: number[][];
        pooled: number[];
        direction: [number, number, number][];
        log_scale: [number, number, number];
        update: [number, number, number][];
      };
    }>;
  }>;
}

function maxAbsDiffFlat(actual: Float32Array, expected: number[][], stride: number, cols = stride): number {
  let maxErr = 0;
  for (let i = 0; i < expected.length; i++) {
    for (let c = 0; c < cols; c++) {
      const err = Math.abs(actual[i * stride + c] - expected[i][c]);
      if (err > maxErr) maxErr = err;
    }
  }
  return maxErr;
}

describe('NeDO GNN parity against upstream PyTorch LearnedOptimizer', () => {
  const fixture: ParityFixture = JSON.parse(
    readFileSync(resolve('tests/fixtures/gnn-parity.json'), 'utf8'),
  );

  for (const tc of fixture.cases) {
    it(`matches PyTorch intermediates & outputs (< 1e-5) for ${tc.name}`, async () => {
      const weights = await loadDefaultWeights('fp32');
      const edgeArr = new Uint32Array(tc.undirected_edges.length * 2);
      for (let e = 0; e < tc.undirected_edges.length; e++) {
        edgeArr[e * 2] = tc.undirected_edges[e][0];
        edgeArr[e * 2 + 1] = tc.undirected_edges[e][1];
      }
      const graph = buildMeshGraphCSR(edgeArr, tc.num_vertices);
      const pinned = new Uint8Array(tc.pinned.map((p) => (p ? 1 : 0)));
      const history = createInitialHistory(tc.num_vertices, weights.initialScale, 1);

      for (let iter = 0; iter < tc.iterations.length; iter++) {
        const step = tc.iterations[iter];
        const grad = new Float32Array(tc.num_vertices * 3);
        for (let i = 0; i < tc.num_vertices; i++) {
          grad[i * 3] = step.gradient[i][0];
          grad[i * 3 + 1] = step.gradient[i][1];
          grad[i * 3 + 2] = step.gradient[i][2];
        }

        const out = nedoForwardRef(weights.fp32, grad, history, pinned, graph);

        expect(maxAbsDiffFlat(out.features, step.expected.features, 9)).toBeLessThan(1e-5);
        expect(maxAbsDiffFlat(out.h0, step.expected.h0_sample, 96, 8)).toBeLessThan(1e-5);
        expect(maxAbsDiffFlat(out.v, step.expected.v_sample, 96, 8)).toBeLessThan(1e-5);
        expect(maxAbsDiffFlat(out.mean, step.expected.mean_sample, 96, 8)).toBeLessThan(1e-5);
        // After 96->384->96 GELU MLP + LayerNorm (values ~ O(3)), FP32 accumulation tolerance is 5e-5 (~1e-5 rel)
        expect(maxAbsDiffFlat(out.normalized, step.expected.normalized_sample, 96, 8)).toBeLessThan(5e-5);
        expect(maxAbsDiffFlat(out.direction, step.expected.direction, 3)).toBeLessThan(1e-5);
        expect(maxAbsDiffFlat(out.update, step.expected.update, 3)).toBeLessThan(1e-6);

        let pooledErr = 0;
        for (let c = 0; c < 96; c++) {
          pooledErr = Math.max(pooledErr, Math.abs(out.pooled[c] - step.expected.pooled[c]));
        }
        expect(pooledErr).toBeLessThan(1e-4);

        for (let c = 0; c < 3; c++) {
          expect(Math.abs(out.nextLogScale[c] - step.expected.log_scale[c])).toBeLessThan(1e-5);
        }

        // Advance history (including optional DAT truncation test on vertex 4)
        history.lastGradient.set(out.rawGradient);
        history.lastUpdate.set(out.update);
        if (step.accepted_scale_v4 !== undefined && step.accepted_scale_v4 !== 1.0) {
          history.lastUpdate[4 * 3] *= step.accepted_scale_v4;
          history.lastUpdate[4 * 3 + 1] *= step.accepted_scale_v4;
          history.lastUpdate[4 * 3 + 2] *= step.accepted_scale_v4;
        }
        history.logScale.set(out.nextLogScale);
      }
    });
  }

  it('produces identical outputs per group in multi-group mode compared to independent runs', async () => {
    const weights = await loadDefaultWeights('fp32');
    const c0 = fixture.cases[0];
    const c1 = fixture.cases[1];
    const n0 = c0.num_vertices;
    const n1 = c1.num_vertices;
    const N = n0 + n1;

    // Combine graphs cleanly with offset n0
    const edges: number[] = [];
    for (const [u, v] of c0.undirected_edges) edges.push(u, v);
    for (const [u, v] of c1.undirected_edges) edges.push(u + n0, v + n0);
    const graph = buildMeshGraphCSR(new Uint32Array(edges), N);

    const pinned = new Uint8Array(N);
    c0.pinned.forEach((p, i) => (pinned[i] = p ? 1 : 0));
    c1.pinned.forEach((p, i) => (pinned[n0 + i] = p ? 1 : 0));

    const groupIds = new Uint32Array(N);
    for (let i = 0; i < n0; i++) groupIds[i] = 0;
    for (let i = 0; i < n1; i++) groupIds[n0 + i] = 1;

    const grad = new Float32Array(N * 3);
    c0.iterations[0].gradient.forEach((g, i) => {
      grad[i * 3] = g[0]; grad[i * 3 + 1] = g[1]; grad[i * 3 + 2] = g[2];
    });
    c1.iterations[0].gradient.forEach((g, i) => {
      grad[(n0 + i) * 3] = g[0]; grad[(n0 + i) * 3 + 1] = g[1]; grad[(n0 + i) * 3 + 2] = g[2];
    });

    const hist = createInitialHistory(N, weights.initialScale, 2);
    const out = nedoForwardRef(weights.fp32, grad, hist, pinned, graph, groupIds, 2);

    // Group 0 must match case 0; Group 1 must match case 1 — despite 500x gradient ratio!
    const upd0 = out.update.subarray(0, n0 * 3);
    const upd1 = out.update.subarray(n0 * 3, N * 3);
    expect(maxAbsDiffFlat(upd0, c0.iterations[0].expected.update, 3)).toBeLessThan(1e-6);
    expect(maxAbsDiffFlat(upd1, c1.iterations[0].expected.update, 3)).toBeLessThan(1e-6);
  });
});

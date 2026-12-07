import { expect, test } from '@playwright/test';

interface BenchRow {
  scene: string;
  precision: string;
  verts: number;
  elements: string;
  dt: string;
  iters: number;
  dat: boolean;
  substepsRun: number;
  totalMs: number;
  msPerSubstep: number;
  effectiveFps60Hz: number;
  realTimeFactor: number;
  activeVt: number;
  activeEe: number;
  invertedTets: number;
}

test.describe('nedo-web-sim Apple Silicon WebGPU benchmarks', () => {
  test('measures simulation throughput and WebGL readback latency across workloads', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const report = await page.evaluate(async () => {
      const { Nedo, NedoWebGL } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      const rows: BenchRow[] = [];

      async function benchWorkload(
        scene: string,
        precision: 'fp32' | 'f16',
        iters: number,
        setup: (w: ReturnType<typeof Nedo.createWorld> extends Promise<infer W> ? W : never) => string,
        warmupSteps = 10,
        benchSteps = 60,
      ) {
        const w = await Nedo.createWorld({
          precision,
          fixedDt: 1 / 300,
          solverIterations: iters,
          contact: { dat: true, selfContact: true, queryRadius: 0.015 },
        });
        const elements = setup(w);
        w.step(warmupSteps);
        await w.device!.queue.onSubmittedWorkDone();

        const t0 = performance.now();
        // Submit in 60Hz batches of 5 substeps (matching real 60 FPS game loop at 300 Hz physics)
        for (let f = 0; f < benchSteps / 5; f++) {
          w.step(5);
        }
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;

        const diag = await w.readDiagnostics();
        const msPerSubstep = totalMs / benchSteps;
        const simSec = benchSteps / 300;
        const realTimeFactor = simSec / (totalMs / 1000);
        // Effective FPS = 60 * realTimeFactor (frames per second at 5 substeps/frame)
        const effectiveFps60Hz = 1000 / (msPerSubstep * 5);

        rows.push({
          scene,
          precision,
          verts: diag.vertexCount,
          elements,
          dt: '1/300 s',
          iters,
          dat: true,
          substepsRun: benchSteps,
          totalMs: Number(totalMs.toFixed(2)),
          msPerSubstep: Number(msPerSubstep.toFixed(3)),
          effectiveFps60Hz: Number(effectiveFps60Hz.toFixed(1)),
          realTimeFactor: Number(realTimeFactor.toFixed(2)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
        });
        w.dispose();
      }

      const precs: ('fp32' | 'f16')[] = caps.shaderF16 ? ['fp32', 'f16'] : ['fp32'];

      for (const prec of precs) {
        // 1. Squishy ball (~1,331 verts, 6,000 tets — matches ~2K/6K squishy ball class)
        await benchWorkload('Squishy Ball (tets)', prec, 5, (w) => {
          const s = Nedo.createTetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] });
          w.addSoftBody({ positions: s.positions, tetrahedra: s.tetrahedra, material: Nedo.SoftBodyPresets.rubber });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${s.tetCount} tets`;
        });

        // 2. 3-Layer Cloth Sphere (3 x 31x31 = 2,883 verts, 5,400 tris — exact official demo resolution!)
        await benchWorkload('3-Layer Cloth Sphere', prec, 5, (w) => {
          let totalTris = 0;
          for (let l = 0; l < 3; l++) {
            const g = Nedo.createClothGrid({
              width: 1.1,
              height: 1.1,
              segmentsX: 30,
              segmentsY: 30,
              center: [0, 0.5 + l * 0.008, 0],
            });
            w.addCloth({ positions: g.positions, triangles: g.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 0 });
            totalTris += g.triangleCount;
          }
          w.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.2 });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${totalTris} tris`;
        });

        // 3. High-res Cloth (10,201 verts, 20,000 tris)
        await benchWorkload('High-Res Cloth (10K)', prec, 5, (w) => {
          const g = Nedo.createClothGrid({ width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] });
          w.addCloth({
            positions: g.positions,
            triangles: g.triangles,
            material: Nedo.ClothPresets.cotton,
            pinnedVertices: [0, 100],
          });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${g.triangleCount} tris`;
        });
      }

      // 4. WebGL Async Readback ring latency benchmark (2,883 verts)
      const wGl = await Nedo.createWorld({ precision: 'fp32', solverIterations: 5 });
      const gGl = Nedo.createClothGrid({ width: 1.0, height: 1.0, segmentsX: 52, segmentsY: 52, center: [0, 0.5, 0] });
      const bGl = wGl.addCloth({ positions: gGl.positions, triangles: gGl.triangles, pinnedVertices: [0, 52] });
      const ring = NedoWebGL.createWebGLReadbackBridge({ world: wGl, body: bGl, includeNormals: true });
      const dstPos = new Float32Array(gGl.vertexCount * 3);
      const dstNorm = new Float32Array(gGl.vertexCount * 3);

      let completedSnapshots = 0;
      const tGl0 = performance.now();
      for (let f = 0; f < 30; f++) {
        wGl.step(5);
        ring.scheduleReadback();
        if (ring.consumeLatest(dstPos, dstNorm)) completedSnapshots++;
        await new Promise((r) => setTimeout(r, 8));
      }
      const glTotalMs = performance.now() - tGl0;
      const ringStats = ring.getStats();
      ring.dispose();
      wGl.dispose();

      // 5. Interactive Edit Overhead Benchmark (10,201 verts: move 1 pin + apply force to 1 vertex every frame)
      const wEdit = await Nedo.createWorld({ precision: 'fp32', solverIterations: 5, contact: { dat: true, selfContact: false } });
      const gEdit = Nedo.createClothGrid({ width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] });
      const bEdit = wEdit.addCloth({
        positions: gEdit.positions,
        triangles: gEdit.triangles,
        material: Nedo.ClothPresets.cotton,
        pinnedVertices: [0, 100],
      });
      wEdit.step(5);
      await wEdit.device!.queue.onSubmittedWorkDone();

      const editEncodeTimes: number[] = [];
      const editT0 = performance.now();
      for (let f = 0; f < 30; f++) {
        const te0 = performance.now();
        bEdit.pinVertex(0, [-0.6 + 0.002 * Math.sin(f * 0.2), 0.7, -0.6]);
        bEdit.applyForce([0.05, 0, 0], 5050);
        wEdit.step(5);
        editEncodeTimes.push(performance.now() - te0);
      }
      await wEdit.device!.queue.onSubmittedWorkDone();
      const editTotalMs = performance.now() - editT0;
      editEncodeTimes.sort((a, b) => a - b);
      const editEncodeP50 = editEncodeTimes[Math.floor(editEncodeTimes.length * 0.5)];
      const editEncodeP95 = editEncodeTimes[Math.floor(editEncodeTimes.length * 0.95)];
      wEdit.dispose();

      return {
        userAgent: navigator.userAgent,
        adapter: caps.adapterInfo ?? {},
        shaderF16: caps.shaderF16,
        rows,
        webglRing: {
          verts: gGl.vertexCount,
          frames: 30,
          completedSnapshots,
          submittedSeqId: ringStats.submittedSeqId,
          completedSeqId: ringStats.completedSeqId,
          avgLoopMs: Number((glTotalMs / 30).toFixed(2)),
        },
        interactiveEdit10k: {
          verts: gEdit.vertexCount,
          frames: 30,
          substepsPerFrame: 5,
          cpuEncodeP50Ms: Number(editEncodeP50.toFixed(3)),
          cpuEncodeP95Ms: Number(editEncodeP95.toFixed(3)),
          avgFrameGpuMs: Number((editTotalMs / 30).toFixed(2)),
        },
      };
    });

    console.log('\n=== NEDO-WEB-SIM REAL HARDWARE BENCHMARKS ===');
    console.log(JSON.stringify(report, null, 2));
    expect(report.rows.length).toBeGreaterThan(0);
    for (const r of report.rows) {
      expect(r.invertedTets).toBe(0);
      expect(r.msPerSubstep).toBeGreaterThan(0);
    }
    expect(report.webglRing.completedSeqId).toBeGreaterThan(0);
  });
});

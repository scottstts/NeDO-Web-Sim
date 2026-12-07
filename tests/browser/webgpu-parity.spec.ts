import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim real WebGPU browser capabilities & numerical parity', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('probes WebGPU capabilities and verifies zero WGSL validation errors on FP32 and FP16', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      if (!caps.webgpu) return { caps, gpuErrors: ['WebGPU unavailable'] };

      const gpuErrors: string[] = [];
      for (const prec of (caps.shaderF16 ? ['fp32', 'f16'] : ['fp32']) as ('fp32' | 'f16')[]) {
        const w = await Nedo.createWorld({ precision: prec, solverIterations: 3 });
        w.device!.onuncapturederror = (e) => gpuErrors.push(`[${prec}] ${e.error.message}`);
        const cloth = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [0, 0.5, 0] });
        const box = Nedo.createTetBox({ size: [0.15, 0.15, 0.15], cells: [2, 2, 2], center: [0.5, 0.4, 0] });
        w.addCloth({ positions: cloth.positions, triangles: cloth.triangles, pinnedVertices: [0, 4] });
        w.addSoftBody({ positions: box.positions, tetrahedra: box.tetrahedra });
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        w.step(3);
        await w.device!.queue.onSubmittedWorkDone();
        const diag = await w.readDiagnostics();
        if (diag.nanDetected) gpuErrors.push(`[${prec}] NaN detected`);
        w.dispose();
      }
      return { caps, gpuErrors };
    });

    expect(res.caps.webgpu).toBe(true);
    expect(res.gpuErrors).toEqual([]);
  });

  test('matches CPU reference solver within < 1e-4 across 10 substeps (cloth + tet + plane + heterogeneous groups)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const opts = {
        gravity: [0, -9.81, 0] as const,
        fixedDt: 1 / 300,
        solverIterations: 5,
        initialization: 'adaptive' as const,
        contact: { dat: false, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 1000 },
      };

      const cpuWorld = await Nedo.createWorld({ ...opts, backend: 'cpu-ref' });
      const gpuWorld = await Nedo.createWorld({ ...opts, backend: 'webgpu', precision: 'fp32' });
      const gpuErrors: string[] = [];
      gpuWorld.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const clothMesh = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [0, 0.4, 0] });
      const tetMesh = Nedo.createTetBox({ size: [0.15, 0.15, 0.15], cells: [2, 2, 2], center: [0.6, 0.12, 0] });

      const cpuCloth = cpuWorld.addCloth({
        positions: clothMesh.positions,
        triangles: clothMesh.triangles,
        material: Nedo.ClothPresets.cotton,
        pinnedVertices: [0, 3],
      });
      const gpuCloth = gpuWorld.addCloth({
        positions: clothMesh.positions,
        triangles: clothMesh.triangles,
        material: Nedo.ClothPresets.cotton,
        pinnedVertices: [0, 3],
      });

      const cpuTet = cpuWorld.addSoftBody({
        positions: tetMesh.positions,
        tetrahedra: tetMesh.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
      });
      const gpuTet = gpuWorld.addSoftBody({
        positions: tetMesh.positions,
        tetrahedra: tetMesh.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
      });

      cpuWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
      gpuWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

      cpuWorld.step(10);
      gpuWorld.step(10);

      const [cPosCpu, cPosGpu, tPosCpu, tPosGpu] = await Promise.all([
        cpuCloth.readPositions(),
        gpuCloth.readPositions(),
        cpuTet.readPositions(),
        gpuTet.readPositions(),
      ]);

      let maxClothDiff = 0;
      for (let i = 0; i < cPosCpu.length; i++) {
        maxClothDiff = Math.max(maxClothDiff, Math.abs(cPosCpu[i] - cPosGpu[i]));
      }
      let maxTetDiff = 0;
      for (let i = 0; i < tPosCpu.length; i++) {
        maxTetDiff = Math.max(maxTetDiff, Math.abs(tPosCpu[i] - tPosGpu[i]));
      }

      const diag = await gpuWorld.readDiagnostics();
      cpuWorld.dispose();
      gpuWorld.dispose();

      return { maxClothDiff, maxTetDiff, gpuErrors, nanDetected: diag.nanDetected, invertedTets: diag.invertedTetCount };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.maxClothDiff).toBeLessThan(1e-4);
    expect(res.maxTetDiff).toBeLessThan(1e-4);
  });

  test('verifies FP16 vs FP32 WebGPU trajectory parity (< 2e-3) when shader-f16 is supported', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      if (!caps.shaderF16) return { skipped: true, maxDiff: 0 };

      const clothMesh = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 5, segmentsY: 5, center: [0, 0.5, 0] });
      const w32 = await Nedo.createWorld({ precision: 'fp32', solverIterations: 5, contact: { dat: false, selfContact: false } });
      const w16 = await Nedo.createWorld({ precision: 'f16', solverIterations: 5, contact: { dat: false, selfContact: false } });

      const c32 = w32.addCloth({ positions: clothMesh.positions, triangles: clothMesh.triangles, pinnedVertices: [0, 5] });
      const c16 = w16.addCloth({ positions: clothMesh.positions, triangles: clothMesh.triangles, pinnedVertices: [0, 5] });

      w32.step(10);
      w16.step(10);

      const [p32, p16] = await Promise.all([c32.readPositions(), c16.readPositions()]);
      let maxDiff = 0;
      for (let i = 0; i < p32.length; i++) maxDiff = Math.max(maxDiff, Math.abs(p32[i] - p16[i]));
      w32.dispose();
      w16.dispose();
      return { skipped: false, maxDiff };
    });

    if (!res.skipped) {
      expect(res.maxDiff).toBeLessThan(2e-3);
    }
  });
});

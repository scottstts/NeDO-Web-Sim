import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim WebGPU physics & contact integrity', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('layered cloth draping onto rotating sphere with DAT completes with 0 intersections & 0 overflows', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoTesting } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        solverIterations: 5,
        fixedDt: 1 / 300,
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.015,
          clothContactRadius: 0.004,
          clothContactStiffness: 1500,
          bodyContactRadius: 0.004,
          bodyContactStiffness: 1500,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // 2 stacked cloth layers dropping onto a rotating sphere
      const layer0 = Nedo.createClothGrid({ width: 0.55, height: 0.55, segmentsX: 10, segmentsY: 10, center: [0, 0.45, 0] });
      const layer1 = Nedo.createClothGrid({ width: 0.55, height: 0.55, segmentsX: 10, segmentsY: 10, center: [0, 0.47, 0] });

      const b0 = world.addCloth({ positions: layer0.positions, triangles: layer0.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 0 });
      const b1 = world.addCloth({ positions: layer1.positions, triangles: layer1.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 0 });

      const sphere = world.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.16, friction: 0.7 });
      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });

      // Simulate 0.5s (150 substeps): drape + rotate sphere
      for (let step = 0; step < 150; step++) {
        if (step >= 60) {
          const angle = ((step - 60) / 90) * Math.PI * 0.5;
          sphere.setTransform([0, 0.2, 0], [0, Math.sin(angle * 0.5), 0, Math.cos(angle * 0.5)]);
        }
        world.step(1);
      }

      const [p0, p1, diag] = await Promise.all([b0.readPositions(), b1.readPositions(), world.readDiagnostics()]);

      // Combine both layers into one mesh and run exact Moller triangle-triangle intersection test
      const combinedPos = new Float32Array(p0.length + p1.length);
      combinedPos.set(p0, 0);
      combinedPos.set(p1, p0.length);
      const n0 = layer0.vertexCount;
      const combinedTris = new Uint32Array(layer0.triangles.length + layer1.triangles.length);
      combinedTris.set(layer0.triangles, 0);
      for (let i = 0; i < layer1.triangles.length; i++) {
        combinedTris[layer0.triangles.length + i] = layer1.triangles[i] + n0;
      }
      const intersections = NedoTesting.countTriangleIntersections(combinedPos, combinedTris);

      // Verify cloth draped over sphere (center stayed above sphere top ~0.36, edges fell below 0.36)
      let minY = Infinity, maxY = -Infinity;
      for (let i = 0; i < combinedPos.length; i += 3) {
        if (combinedPos[i + 1] < minY) minY = combinedPos[i + 1];
        if (combinedPos[i + 1] > maxY) maxY = combinedPos[i + 1];
      }

      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();
      return {
        gpuErrors,
        intersections,
        activeVt: diag.activeVtPairs,
        activeEe: diag.activeEePairs,
        overflow: diag.vtOverflow + diag.eeOverflow,
        nanDetected: diag.nanDetected,
        minY,
        maxY,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.overflow).toBe(0);
    expect(res.intersections).toBe(0);
    expect(res.maxY).toBeGreaterThan(0.32); // draped over sphere crown
    expect(res.minY).toBeLessThan(0.30);    // corners draped down around sphere
  });

  test('volumetric squishy ball drop onto floor & GPU BVH trimesh collider complete with 0 inverted tets', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, THREE } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        solverIterations: 5,
        fixedDt: 1 / 300,
        contact: { dat: true, selfContact: true, queryRadius: 0.015 },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const sphereTets = Nedo.createTetSphere({ radius: 0.12, resolution: 4, center: [0, 0.35, 0] });
      const ball = world.addSoftBody({
        positions: sphereTets.positions,
        tetrahedra: sphereTets.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
      });

      // Use a triangulated Three.js BoxGeometry as a GPU Flat-BVH trimesh floor collider!
      const boxGeom = new THREE.BoxGeometry(2.0, 0.2, 2.0, 2, 1, 2);
      const posAttr = boxGeom.getAttribute('position');
      const idxAttr = boxGeom.getIndex()!;
      const col = world.addCollider({
        type: 'trimesh',
        positions: new Float32Array(posAttr.array),
        indices: new Uint32Array(idxAttr.array),
        position: [0, -0.1, 0], // top face at y = 0.0
        friction: 0.6,
      });
      boxGeom.dispose();

      // Drop and impact (180 substeps = 0.6 s in realistic 5-substep 60Hz batches)
      for (let f = 0; f < 36; f++) world.step(5);

      const [pos, diag] = await Promise.all([ball.readPositions(), world.readDiagnostics()]);
      let minY = Infinity;
      for (let i = 0; i < pos.length; i += 3) {
        if (pos[i + 1] < minY) minY = pos[i + 1];
      }

      world.removeCollider(col);
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();
      return { gpuErrors, minY, invertedTets: diag.invertedTetCount, nanDetected: diag.nanDetected };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    // Ball must be supported by the BVH trimesh floor (top at y = 0)
    expect(res.minY).toBeGreaterThan(-0.02);
    expect(res.minY).toBeLessThan(0.25);
  });
});

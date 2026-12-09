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

  test('violent 2-grab torture on ultra-soft high-Poisson jelly (nu=0.491) stays inversion-free with Tet-DAT + Rayleigh damping + force-capped barycentric grabs', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        precision: 'fp32',
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: {
          dat: true,
          tetInversionGuard: true,
          tetMinJacobian: 0.05,
          selfContact: false,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // Exact Jelly-Baby-class ultra-soft near-incompressible material: mu=1200 Pa, K=65000 Pa (nu=0.49094, K/mu=54.2)
      const mu = 1200;
      const lam = 65000;
      const nu = lam / (2 * (lam + mu));
      const E = 2 * mu * (1 + nu);
      const sphere = Nedo.createTetSphere({ radius: 0.05, resolution: 4, center: [0, 0.08, 0] });
      const jelly = world.addSoftBody({
        positions: sphere.positions,
        tetrahedra: sphere.tetrahedra,
        material: {
          density: 1050,
          youngModulus: E,
          poissonRatio: nu,
          lameShift: false,
          friction: 0.6,
          dampingRate: 0.5,
          strainDamping: 0.004,
          contactRadius: 0.0005,
        },
      });
      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

      // Find top-most and right-most vertices for violent 2-grab shake
      let topV = 0;
      let sideV = 0;
      for (let i = 1; i < sphere.vertexCount; i++) {
        if (sphere.positions[i * 3 + 1] > sphere.positions[topV * 3 + 1]) topV = i;
        if (sphere.positions[i * 3] > sphere.positions[sideV * 3]) sideV = i;
      }

      const gTop = jelly.grab(topV, [0, 0.22, 0], { stiffness: 90, maxForce: 3.0, damping: 0.2, radius: 0.025 });
      const gSide = jelly.grab(sideV, [0.14, 0.14, 0], { stiffness: 90, maxForce: 3.0, damping: 0.2, radius: 0.025 });

      let worstInvDuringShake = 0;
      for (let f = 0; f < 30; f++) {
        const t = f / 30;
        gTop.setTarget([0.08 * Math.sin(t * 24), 0.20 + 0.05 * Math.cos(t * 19), 0.06 * Math.cos(t * 17)]);
        gSide.setTarget([0.12 * Math.cos(t * 21), 0.10 + 0.06 * Math.sin(t * 25), -0.06 * Math.sin(t * 18)]);
        world.step(4);
        if (f % 10 === 9) {
          const d = await world.readDiagnostics();
          worstInvDuringShake = Math.max(worstInvDuringShake, d.invertedTetCount);
        }
      }
      gTop.release();
      gSide.release();

      // Recovery phase
      for (let f = 0; f < 30; f++) world.step(4);
      const diagAfter = await world.readDiagnostics();
      const tel = await world.readTelemetry();

      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();
      return {
        gpuErrors,
        worstInvDuringShake,
        invAfter: diagAfter.invertedTetCount,
        nanDetected: diagAfter.nanDetected,
        comY: tel[0].centerOfMass[1],
        minY: tel[0].aabbMin[1],
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.worstInvDuringShake).toBe(0);
    expect(res.invAfter).toBe(0);
    expect(res.minY).toBeGreaterThan(-0.005);
    expect(res.comY).toBeLessThan(0.15);
  });

  test('substep refreshMode, per-body selfContact inter-body contact, and analytic cylinder collider work cleanly on GPU', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        precision: 'fp32',
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: {
          dat: true,
          selfContact: true,
          refreshMode: 'substep',
          queryRadius: 0.015,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // Soft body opts out of intra-body selfContact, cloth keeps selfContact: true -> inter-body contact still resolves!
      const cube = Nedo.createTetBox({ size: [0.16, 0.16, 0.16], cells: [2, 2, 2], center: [0, 0.18, 0] });
      const soft = world.addSoftBody({
        positions: cube.positions,
        tetrahedra: cube.tetrahedra,
        material: Nedo.SoftBodyPresets.firmGel,
        selfContact: false,
      });

      const clothData = Nedo.createClothGrid({ width: 0.35, height: 0.35, segmentsX: 10, segmentsY: 10, center: [0, 0.30, 0] });
      const cloth = world.addCloth({
        positions: clothData.positions,
        triangles: clothData.triangles,
        material: Nedo.ClothPresets.cotton,
        selfContact: true,
      });

      // Analytic cylinder collider pedestal (top at y = 0.10)
      world.addCollider({ type: 'cylinder', center: [0, 0.05, 0], radius: 0.25, halfHeight: 0.05 });

      for (let f = 0; f < 25; f++) world.step(4);
      const [diag, tel] = await Promise.all([world.readDiagnostics(), world.readTelemetry()]);
      const softTel = tel.find((t) => t.bodyId === soft.id)!;
      const clothTel = tel.find((t) => t.bodyId === cloth.id)!;

      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();
      return {
        gpuErrors,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
        activeVt: diag.activeVtPairs,
        softMinY: softTel.aabbMin[1],
        softContactVerts: softTel.contactVertexCount,
        clothComY: clothTel.centerOfMass[1],
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    // Soft body sits on top of cylinder (y=0.10), not falling through
    expect(res.softMinY).toBeGreaterThan(0.085);
    expect(res.softContactVerts).toBeGreaterThan(0);
    // Cloth drapes over soft body (inter-body contact active even with soft.selfContact=false!)
    expect(res.activeVt).toBeGreaterThan(0);
    expect(res.clothComY).toBeGreaterThan(0.15);
  });

  test('sharp cloth fold & aggressive corner drag stay 100% self-intersection-free with default filterRings=1', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const res = await page.evaluate(async () => {
      const { Nedo, NedoTesting } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        precision: 'fp32',
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.015,
          clothContactRadius: 0.004,
          clothContactStiffness: 1500,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // Hanging cloth pinned along top edge, then aggressively folded onto itself by grabbing the bottom corner
      const grid = Nedo.createClothGrid({ width: 0.5, height: 0.5, segmentsX: 12, segmentsY: 12, center: [0, 0.6, 0] });
      const topRow: number[] = [];
      for (let i = 0; i <= 12; i++) topRow.push(i);
      const cloth = world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        material: { ...Nedo.ClothPresets.cotton, strainDamping: 0.001 },
        pinnedVertices: topRow,
      });

      // Let hang down briefly
      world.step(40);
      const p0 = await cloth.readPositions();
      // Grab bottom-right corner and drag sharply across and up through the opposite side of the hanging sheet!
      const cornerIdx = 12 * 13 + 12;
      const handle = cloth.grab(
        cornerIdx,
        [p0[cornerIdx * 3], p0[cornerIdx * 3 + 1], p0[cornerIdx * 3 + 2]],
        { stiffness: 220, radius: 0.045, maxForce: 18, damping: 0.5 },
      );

      let maxIntersections = 0;
      for (let s = 1; s <= 120; s++) {
        const t = s / 120;
        handle.setTarget([0.25 - 0.55 * t, 0.35 + 0.3 * Math.sin(t * Math.PI), 0.12 - 0.28 * t]);
        world.step(1);
        if (s % 40 === 0) {
          const cur = await cloth.readPositions();
          maxIntersections = Math.max(maxIntersections, NedoTesting.countTriangleIntersections(cur, grid.triangles));
        }
      }
      handle.release();
      // Settle after release
      world.step(80);
      const finalPos = await cloth.readPositions();
      const finalIntersections = NedoTesting.countTriangleIntersections(finalPos, grid.triangles);
      const diag = await world.readDiagnostics();
      world.dispose();

      return {
        gpuErrors,
        maxIntersections,
        finalIntersections,
        nanDetected: diag.nanDetected,
        ovVt: diag.vtOverflow,
        ovEe: diag.eeOverflow,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.ovVt).toBe(0);
    expect(res.ovEe).toBe(0);
    expect(res.maxIntersections).toBe(0);
    expect(res.finalIntersections).toBe(0);
  });

  test('Tet-DAT inversion guard never deadlocks an inverted dent and recovers cleanly to J ~ 1', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        precision: 'fp32',
        fixedDt: 1 / 300,
        solverIterations: 5,
        gravity: [0, 0, 0],
        contact: { dat: true, selfContact: false, tetInversionGuard: true },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const sphere = Nedo.createTetSphere({ radius: 0.08, resolution: 4, center: [0, 0.2, 0] });
      const body = world.addSoftBody({
        positions: sphere.positions,
        tetrahedra: sphere.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.jelly, dampingRate: 0.12, strainDamping: 0.0012 },
      });

      // Push one surface vertex deeply inward (inverting its incident tets!) to verify zero deadlock
      let outerV = 0, bestR = -1;
      for (let i = 0; i < sphere.vertexCount; i++) {
        const r = Math.hypot(sphere.positions[i * 3], sphere.positions[i * 3 + 1] - 0.2, sphere.positions[i * 3 + 2]);
        if (r > bestR) { bestR = r; outerV = i; }
      }
      const dented = new Float32Array(sphere.positions);
      dented[outerV * 3] = 0;
      dented[outerV * 3 + 1] = 0.2;
      dented[outerV * 3 + 2] = 0;
      body.reset(dented);

      const diagStart = await world.readDiagnostics();
      world.step(240); // 0.8s recovery
      const diagEnd = await world.readDiagnostics();
      const endPos = await body.readPositions();
      // Measure recovery relative to the body's own centroid, not the fixed spawn
      // center: this is a free body in zero gravity, and the learned optimizer does
      // not exactly conserve linear momentum through the violent dent recovery, so
      // the recovered sphere drifts as a rigid body (measured 0.041 m by step 240 on
      // SwiftShader, with min J = 0.9996, i.e. shape fully recovered). A fixed-center
      // radius conflates that translation with dent depth: it read 0.042 (apparent
      // stuck dent) on GPU and 0.123 (apparent overshoot) on CPU-ref for the same
      // fully recovered shape, purely from opposite drift directions.
      const centroidOf = (p: Float32Array): [number, number, number] => {
        let cx = 0, cy = 0, cz = 0;
        const n = p.length / 3;
        for (let i = 0; i < n; i++) { cx += p[i * 3]; cy += p[i * 3 + 1]; cz += p[i * 3 + 2]; }
        return [cx / n, cy / n, cz / n];
      };
      const restC = centroidOf(sphere.positions);
      const endC = centroidOf(endPos);
      const restRelR = Math.hypot(
        sphere.positions[outerV * 3] - restC[0],
        sphere.positions[outerV * 3 + 1] - restC[1],
        sphere.positions[outerV * 3 + 2] - restC[2],
      );
      const endRelR = Math.hypot(
        endPos[outerV * 3] - endC[0],
        endPos[outerV * 3 + 1] - endC[1],
        endPos[outerV * 3 + 2] - endC[2],
      );

      world.dispose();
      return {
        gpuErrors,
        startInverted: diagStart.invertedTetCount,
        endInverted: diagEnd.invertedTetCount,
        nanDetected: diagEnd.nanDetected,
        bestR,
        restRelR,
        endRelR,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.startInverted).toBeGreaterThan(0);
    expect(res.endInverted).toBe(0);
    // Vertex must pop back out to > 90% of its rest radius relative to the body
    // centroid (not stuck dented inward), without wild overshoot either.
    expect(res.endRelR).toBeGreaterThan(res.restRelR * 0.9);
    expect(res.endRelR).toBeLessThan(res.restRelR * 1.1);
  });
});

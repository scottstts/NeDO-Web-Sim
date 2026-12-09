import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim WebGPU multi-instance scaling, aligned groups & active-mask sleep', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('matches CPU reference across > 8 independent solver groups + shared multi-layer group in FP32 and F16', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const runScene = async (backend: 'cpu-ref' | 'webgpu', precision: 'fp32' | 'f16') => {
        const world = await Nedo.createWorld({
          backend,
          precision,
          fixedDt: 1 / 300,
          solverIterations: 4,
          contact: { dat: false, selfContact: false },
        });
        const gpuErrors: string[] = [];
        if (world.device) {
          world.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        }

        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });

        const bodies: import('../../src/index.ts').DeformableBody[] = [];
        // 11 independent bodies (mix of cloths & soft bodies with non-multiple-of-64 vertex counts)
        // plus 2 cloths sharing solverGroup 100 (13 bodies across 12 groups > 8!)
        for (let i = 0; i < 11; i++) {
          const cx = (i % 4) * 1.2;
          const cz = Math.floor(i / 4) * 1.2;
          if (i % 2 === 0) {
            const seg = 2 + (i % 3); // 9, 16, or 25 verts (non-aligned)
            const g = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: seg, segmentsY: seg, center: [cx, 0.5, cz] });
            bodies.push(
              world.addCloth({
                positions: g.positions,
                triangles: g.triangles,
                material: Nedo.ClothPresets.cotton,
                pinnedVertices: [0, seg],
              }),
            );
          } else {
            const b = Nedo.createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [cx, 0.25, cz] });
            bodies.push(
              world.addSoftBody({
                positions: b.positions,
                tetrahedra: b.tetrahedra,
                material: Nedo.SoftBodyPresets.jelly,
              }),
            );
          }
        }

        // Two stacked cloths explicitly sharing solverGroup 100
        const gA = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [5.0, 0.5, 0] });
        const gB = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [5.0, 0.55, 0] });
        bodies.push(
          world.addCloth({
            positions: gA.positions,
            triangles: gA.triangles,
            material: Nedo.ClothPresets.silk,
            pinnedVertices: [0, 3],
            solverGroup: 100,
          }),
        );
        bodies.push(
          world.addCloth({
            positions: gB.positions,
            triangles: gB.triangles,
            material: Nedo.ClothPresets.silk,
            pinnedVertices: [0, 3],
            solverGroup: 100,
          }),
        );

        world.step(10);
        const positions = await Promise.all(bodies.map((b) => b.readPositions()));
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        const actualPrecision = world.precision;
        world.dispose();
        return { positions, diag, gpuErrors, actualPrecision };
      };

      const cpu = await runScene('cpu-ref', 'fp32');
      const gpuFp32 = await runScene('webgpu', 'fp32');
      const gpuF16 = await runScene('webgpu', 'f16');

      const maxDiff = (a: Float32Array[], b: Float32Array[]) => {
        let m = 0;
        for (let k = 0; k < a.length; k++) {
          for (let i = 0; i < a[k]!.length; i++) {
            const d = Math.abs(a[k]![i]! - b[k]![i]!);
            if (d > m) m = d;
          }
        }
        return m;
      };

      return {
        fp32Err: maxDiff(cpu.positions, gpuFp32.positions),
        f16Err: maxDiff(cpu.positions, gpuF16.positions),
        f16Active: gpuF16.actualPrecision === 'f16',
        fp32Groups: gpuFp32.diag.groupGradRms.length,
        fp32Nan: gpuFp32.diag.nanDetected,
        f16Nan: gpuF16.diag.nanDetected,
        gpuErrors: [...gpuFp32.gpuErrors, ...gpuF16.gpuErrors],
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.fp32Nan).toBe(false);
    expect(res.f16Nan).toBe(false);
    expect(res.fp32Groups).toBe(12);
    expect(res.fp32Err).toBeLessThan(1e-4);
    expect(res.f16Err).toBeLessThan(res.f16Active ? 5e-3 : 1e-4);
  });

  test('supports rebuild-free body.setEnabled(false/true) on WebGPU without topology rebuild or phantom collisions', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.03,
          clothContactRadius: 0.01,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      let rebuildCount = 0;
      world.on('topologyRebuilt', () => {
        rebuildCount++;
      });

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

      const boxA = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [2, 2, 2], center: [0, 0.2, 0] });
      const boxB = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [2, 2, 2], center: [0, 0.42, 0] });

      const bodyA = world.addSoftBody({
        positions: boxA.positions,
        tetrahedra: boxA.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
        enabled: false,
      });
      const bodyB = world.addSoftBody({
        positions: boxB.positions,
        tetrahedra: boxB.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });

      world.step(1);
      const viewBefore = bodyB.getPositionBufferView();
      const posA0 = await bodyA.readPositions();

      // Step 45 substeps: bodyB falls through bodyA's disabled position, bodyA stays strictly frozen
      world.step(45);
      const posA1 = await bodyA.readPositions();
      const posB1 = await bodyB.readPositions();

      let maxFrozenDriftA = 0;
      for (let i = 0; i < posA0.length; i++) {
        maxFrozenDriftA = Math.max(maxFrozenDriftA, Math.abs(posA1[i]! - posA0[i]!));
      }

      const meanY = (p: Float32Array) => {
        let s = 0;
        for (let i = 1; i < p.length; i += 3) s += p[i]!;
        return s / (p.length / 3);
      };
      const dropB = meanY(boxB.positions) - meanY(posB1);

      // Re-enable bodyA without topology rebuild
      bodyA.setEnabled(true);
      bodyB.setEnabled(false);
      const posBDisabled = await bodyB.readPositions();

      world.step(30);
      const viewAfter = bodyB.getPositionBufferView();
      const posA2 = await bodyA.readPositions();
      const posB2 = await bodyB.readPositions();

      let maxFrozenDriftB = 0;
      for (let i = 0; i < posBDisabled.length; i++) {
        maxFrozenDriftB = Math.max(maxFrozenDriftB, Math.abs(posB2[i]! - posBDisabled[i]!));
      }
      const dropA = meanY(posA0) - meanY(posA2);

      const diag = await world.readDiagnostics();
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();

      return {
        gpuErrors,
        rebuildCount,
        sameBuffer: viewBefore.buffer === viewAfter.buffer && viewBefore.byteOffset === viewAfter.byteOffset,
        maxFrozenDriftA,
        maxFrozenDriftB,
        dropB,
        dropA,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.rebuildCount).toBe(1);
    expect(res.sameBuffer).toBe(true);
    expect(res.maxFrozenDriftA).toBe(0);
    expect(res.maxFrozenDriftB).toBe(0);
    expect(res.dropB).toBeGreaterThan(0.08);
    expect(res.dropA).toBeGreaterThan(0.03);
  });

  test('runs per-body GPU active-mask sleep while awake bodies keep simulating and wakes cleanly on impulse', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        fixedDt: 1 / 200,
        solverIterations: 4,
        sleeping: {
          enabled: true,
          speedThreshold: 0.08,
          quietTime: 0.04,
        },
        contact: { dat: true, selfContact: false },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

      const boxA = Nedo.createTetBox({ size: [0.12, 0.12, 0.12], cells: [2, 2, 2], center: [0, 0.062, 0] });
      const bodyA = world.addSoftBody({
        positions: boxA.positions,
        tetrahedra: boxA.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.rubber, dampingRate: 30.0 },
      });

      const boxB = Nedo.createTetBox({ size: [0.12, 0.12, 0.12], cells: [2, 2, 2], center: [1.5, 2.5, 0] });
      const bodyB = world.addSoftBody({
        positions: boxB.positions,
        tetrahedra: boxB.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.rubber, dampingRate: 0.1 },
      });

      // Wait for async telemetry-driven sleep to engage on bodyA while bodyB keeps falling
      for (let f = 0; f < 40; f++) {
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        // Give microtask/mapAsync callback a tick to update sleep state
        await new Promise((r) => setTimeout(r, 4));
        if (bodyA.isSleeping) break;
      }

      const aSleepingBefore = bodyA.isSleeping;
      const bSleepingBefore = bodyB.isSleeping;
      const posASleep0 = await bodyA.readPositions();
      const posBAwake0 = await bodyB.readPositions();

      world.step(20);
      const posASleep1 = await bodyA.readPositions();
      const posBAwake1 = await bodyB.readPositions();

      let maxSleepDriftA = 0;
      for (let i = 0; i < posASleep0.length; i++) {
        maxSleepDriftA = Math.max(maxSleepDriftA, Math.abs(posASleep1[i]! - posASleep0[i]!));
      }
      const meanY = (p: Float32Array) => {
        let s = 0;
        for (let i = 1; i < p.length; i += 3) s += p[i]!;
        return s / (p.length / 3);
      };
      const awakeDropB = meanY(posBAwake0) - meanY(posBAwake1);

      // Wake bodyA with an upward impulse
      bodyA.applyImpulse([0, 3.0, 0]);
      const aSleepingAfterImpulse = bodyA.isSleeping;
      world.step(15);
      const posAWoke = await bodyA.readPositions();
      const liftA = meanY(posAWoke) - meanY(posASleep1);

      const diag = await world.readDiagnostics();
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();

      return {
        gpuErrors,
        aSleepingBefore,
        bSleepingBefore,
        maxSleepDriftA,
        awakeDropB,
        aSleepingAfterImpulse,
        liftA,
        nanDetected: diag.nanDetected,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.aSleepingBefore).toBe(true);
    expect(res.bSleepingBefore).toBe(false);
    expect(res.maxSleepDriftA).toBe(0);
    expect(res.awakeDropB).toBeGreaterThan(0.08);
    expect(res.aSleepingAfterImpulse).toBe(false);
    expect(res.liftA).toBeGreaterThan(0.02);
  });
});

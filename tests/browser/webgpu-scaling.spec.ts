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

  test('matches uncullled CPU reference on multi-character cloth + 97 colliders with GPU per-body collider culling', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const runScene = async (backend: 'cpu-ref' | 'webgpu') => {
        const world = await Nedo.createWorld({
          backend,
          precision: 'fp32',
          fixedDt: 1 / 300,
          solverIterations: 4,
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.005 },
        });
        const gpuErrors: string[] = [];
        if (world.device) {
          world.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        }

        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

        const bodies: import('../../src/index.ts').ClothBody[] = [];
        const limbColliders: Array<{ col: import('../../src/index.ts').Collider; baseX: number; baseZ: number }> = [];

        // 8 spatially separated characters, each with a cape + 12 local moving limb capsules (97 colliders total)
        for (let c = 0; c < 8; c++) {
          const cx = (c % 4) * 3.0;
          const cz = Math.floor(c / 4) * 3.0;
          const cape = Nedo.createClothGrid({
            width: 0.45,
            height: 0.45,
            segmentsX: 4,
            segmentsY: 4,
            center: [cx, 0.72, cz],
          });
          bodies.push(
            world.addCloth({
              positions: cape.positions,
              triangles: cape.triangles,
              material: Nedo.ClothPresets.cotton,
              pinnedVertices: [0, 4],
            }),
          );

          // 12 limb capsules around each character (1 touching directly below cape + 11 nearby limbs)
          for (let l = 0; l < 12; l++) {
            const lx = cx + (l === 0 ? 0 : Math.cos((l * Math.PI) / 6) * 0.28);
            const lz = cz + (l === 0 ? 0 : Math.sin((l * Math.PI) / 6) * 0.28);
            const ly = l === 0 ? 0.56 : 0.35 + (l % 3) * 0.15;
            const col = world.addCollider({
              type: 'capsule',
              a: [lx - 0.08, ly, lz],
              b: [lx + 0.08, ly, lz],
              radius: 0.06,
              friction: 0.5,
            });
            if (l === 0) limbColliders.push({ col, baseX: lx, baseZ: lz });
          }
        }

        // Step 12 substeps with moving limb capsules to test dynamic AABB culling parity
        for (let s = 0; s < 12; s++) {
          const offset = Math.sin((s + 1) * 0.25) * 0.03;
          for (let k = 0; k < limbColliders.length; k++) {
            const item = limbColliders[k]!;
            item.col.setTransform([item.baseX + offset, 0.56, item.baseZ]);
          }
          world.step(1);
        }

        const positions = await Promise.all(bodies.map((b) => b.readPositions()));
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.dispose();
        return { positions, diag, gpuErrors };
      };

      const cpu = await runScene('cpu-ref');
      const gpu = await runScene('webgpu');
      let maxErr = 0;
      for (let b = 0; b < cpu.positions.length; b++) {
        for (let i = 0; i < cpu.positions[b]!.length; i++) {
          const d = Math.abs(cpu.positions[b]![i]! - gpu.positions[b]![i]!);
          if (d > maxErr) maxErr = d;
        }
      }
      return {
        gpuErrors: gpu.gpuErrors,
        nanDetected: gpu.diag.nanDetected,
        maxErr,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.maxErr).toBeLessThan(2e-4);
  });

  test('enforces deformable collisionGroup/collisionMask and mixed-scale spatial hash safety on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.025,
          clothContactRadius: 0.006,
          bodyContactRadius: 0.006,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

      // Layer-2 sphere at origin
      world.addCollider({
        type: 'sphere',
        center: [0, 0.25, 0],
        radius: 0.12,
        friction: 0.4,
        collisionGroup: 2,
        collisionMask: 2,
      });

      const gA = Nedo.createClothGrid({ width: 0.26, height: 0.26, segmentsX: 4, segmentsY: 4, center: [0, 0.42, 0] });
      const clothPass = world.addCloth({
        positions: gA.positions,
        triangles: gA.triangles,
        material: Nedo.ClothPresets.cotton,
        collisionGroup: 1,
        collisionMask: 1,
      });

      const gB = Nedo.createClothGrid({ width: 0.26, height: 0.26, segmentsX: 4, segmentsY: 4, center: [0, 0.42, 0] });
      const clothHit = world.addCloth({
        positions: gB.positions,
        triangles: gB.triangles,
        material: Nedo.ClothPresets.cotton,
        collisionGroup: 2,
        collisionMask: 2,
      });

      // Giant coarse curtain far away (edge length 0.8m) that would previously poison the global hash cellSize!
      const coarse = Nedo.createClothGrid({ width: 2.4, height: 2.4, segmentsX: 3, segmentsY: 3, center: [10.0, 2.0, 0] });
      world.addCloth({
        positions: coarse.positions,
        triangles: coarse.triangles,
        material: Nedo.ClothPresets.cotton,
        pinnedVertices: [0, 1, 2, 3],
        selfContact: false,
      });

      // Two fine soft bodies colliding locally at X=2.5 (small ~0.04m edges)
      const fineBotM = Nedo.createTetBox({ size: [0.12, 0.12, 0.12], cells: [2, 2, 2], center: [2.5, 0.065, 0] });
      const fineTopM = Nedo.createTetBox({ size: [0.12, 0.12, 0.12], cells: [2, 2, 2], center: [2.5, 0.21, 0] });
      const fineBot = world.addSoftBody({
        positions: fineBotM.positions,
        tetrahedra: fineBotM.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });
      const fineTop = world.addSoftBody({
        positions: fineTopM.positions,
        tetrahedra: fineTopM.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });

      world.step(80);
      const pPass = await clothPass.readPositions();
      const pHit = await clothHit.readPositions();
      const pBot = await fineBot.readPositions();
      const pTop = await fineTop.readPositions();
      const diag = await world.readDiagnostics();
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();

      let maxYBot = -Infinity;
      let minYTop = Infinity;
      for (let i = 1; i < pBot.length; i += 3) if (pBot[i]! > maxYBot) maxYBot = pBot[i]!;
      for (let i = 1; i < pTop.length; i += 3) if (pTop[i]! < minYTop) minYTop = pTop[i]!;

      return {
        gpuErrors,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
        vtOverflow: diag.vtOverflow,
        eeOverflow: diag.eeOverflow,
        passCenterY: pPass[12 * 3 + 1]!,
        hitCenterY: pHit[12 * 3 + 1]!,
        maxYBot,
        minYTop,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.vtOverflow).toBe(0);
    expect(res.eeOverflow).toBe(0);
    expect(res.hitCenterY).toBeGreaterThan(0.35);
    expect(res.passCenterY).toBeLessThan(0.25);
    expect(res.minYTop).toBeGreaterThan(res.maxYBot - 0.025);
  });

  test('auto-wakes a sleeping GPU body when an awake body falls onto it without tunneling', async ({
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
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.03,
          clothContactRadius: 0.008,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

      const boxA = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [2, 2, 2], center: [0, 0.072, 0] });
      const sleeper = world.addSoftBody({
        positions: boxA.positions,
        tetrahedra: boxA.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.rubber, dampingRate: 25.0 },
      });

      const boxB = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [2, 2, 2], center: [0, 0.72, 0] });
      const dropper = world.addSoftBody({
        positions: boxB.positions,
        tetrahedra: boxB.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.rubber, dampingRate: 0.2 },
      });

      for (let f = 0; f < 30; f++) {
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 4));
        if (sleeper.isSleeping) break;
      }
      const sleptFirst = sleeper.isSleeping && !dropper.isSleeping;

      let wokeOnContact = false;
      for (let f = 0; f < 50; f++) {
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 4));
        if (!sleeper.isSleeping) {
          wokeOnContact = true;
          break;
        }
      }

      world.step(15);
      const pSleep = await sleeper.readPositions();
      const pDrop = await dropper.readPositions();
      const diag = await world.readDiagnostics();
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();

      let maxYSleep = -Infinity;
      let minYDrop = Infinity;
      for (let i = 1; i < pSleep.length; i += 3) if (pSleep[i]! > maxYSleep) maxYSleep = pSleep[i]!;
      for (let i = 1; i < pDrop.length; i += 3) if (pDrop[i]! < minYDrop) minYDrop = pDrop[i]!;

      return {
        gpuErrors,
        nanDetected: diag.nanDetected,
        sleptFirst,
        wokeOnContact,
        maxYSleep,
        minYDrop,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.sleptFirst).toBe(true);
    expect(res.wokeOnContact).toBe(true);
    expect(res.minYDrop).toBeGreaterThan(res.maxYSleep - 0.03);
  });

  test('batches sim + heterogeneous ThreeBinding skinning/copies into 1 submit via ThreeSyncGroup with exact parity', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      renderer.setSize(400, 300, false);
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      const gpuErrors: string[] = [];
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const readGpuBuf = async (buf: GPUBuffer, byteLen: number): Promise<Float32Array> => {
        const stg = dev.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(buf, 0, stg, 0, byteLen);
        dev.queue.submit([enc.finish()]);
        await stg.mapAsync(GPUMapMode.READ, 0, byteLen);
        const out = new Float32Array(stg.getMappedRange(0, byteLen)).slice();
        stg.unmap();
        stg.destroy();
        return out;
      };

      const runMode = async (batched: boolean) => {
        const world = await Nedo.createWorld({
          device: dev,
          precision: 'fp32',
          fixedDt: 1 / 240,
          solverIterations: 4,
          contact: { dat: true, selfContact: false },
        });
        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });

        const scene = new THREE.Scene();
        const cam = new THREE.PerspectiveCamera(45, 400 / 300, 0.1, 50);
        cam.position.set(0, 1.5, 4);
        cam.lookAt(0, 0.3, 0);

        const bindings: import('../../src/three/index.ts').ThreeBinding[] = [];
        const mat = new THREE.MeshStandardMaterial({ color: 0x38bdf8 });

        // 2 embedded soft bodies (1 cofactor, 1 recompute) + 2 direct cloths
        for (let i = 0; i < 2; i++) {
          const cage = Nedo.createTetSphere({ radius: 0.14, resolution: 3, center: [-0.8 + i * 0.6, 0.45, 0] });
          const sb = world.addSoftBody({
            positions: cage.positions,
            tetrahedra: cage.tetrahedra,
            material: Nedo.SoftBodyPresets.jelly,
          });
          const vis = new THREE.SphereGeometry(0.13, 12, 10);
          vis.translate(-0.8 + i * 0.6, 0.45, 0);
          const emb = Nedo.computeBarycentricEmbedding(
            new Float32Array(vis.getAttribute('position').array),
            cage.positions,
            cage.tetrahedra,
          );
          const mesh = new THREE.Mesh(vis, mat);
          scene.add(mesh);
          bindings.push(
            NedoThree.createThreeBinding({
              renderer,
              world,
              body: sb,
              mesh,
              embedding: emb,
              normalMode: i === 0 ? 'cofactor' : 'recompute',
            }),
          );
        }
        for (let i = 0; i < 2; i++) {
          const g = Nedo.createClothGrid({
            width: 0.35,
            height: 0.35,
            segmentsX: 4,
            segmentsY: 4,
            center: [0.5 + i * 0.6, 0.5, 0],
          });
          const cb = world.addCloth({
            positions: g.positions,
            triangles: g.triangles,
            pinnedVertices: [0, 4],
            material: Nedo.ClothPresets.cotton,
          });
          const mesh = new THREE.Mesh(NedoThree.createGeometryFromCloth(g.positions, g.triangles, g.uvs), mat);
          scene.add(mesh);
          bindings.push(NedoThree.createThreeBinding({ renderer, world, body: cb, mesh }));
        }

        // Prime Three.js GPU vertex buffers & initial world topology
        renderer.render(scene, cam);
        const syncGroup = batched ? NedoThree.createThreeSyncGroup({ renderer, world, bindings }) : null;
        if (syncGroup) {
          syncGroup.stepAndSync(1);
        } else {
          world.step(1);
          for (const b of bindings) b.update();
        }
        await dev.queue.onSubmittedWorkDone();

        // Count queue.submit calls during 1 steady-state frame of 4 substeps + 4 binding syncs
        let submitCount = 0;
        const origSubmit = dev.queue.submit.bind(dev.queue);
        dev.queue.submit = ((cmdBufs: Iterable<GPUCommandBuffer>) => {
          submitCount++;
          return origSubmit(cmdBufs);
        }) as typeof dev.queue.submit;

        try {
          if (syncGroup) {
            syncGroup.stepAndSync(4);
          } else {
            world.step(4);
            for (const b of bindings) b.update();
          }
        } finally {
          dev.queue.submit = origSubmit;
        }
        await dev.queue.onSubmittedWorkDone();

        const posSnaps: Float32Array[] = [];
        const normSnaps: Float32Array[] = [];
        for (const b of bindings) {
          const bufs = b.getGpuBuffers()!;
          const vCnt = b.mesh.geometry.getAttribute('position').count;
          posSnaps.push(await readGpuBuf(bufs.position, vCnt * 12));
          normSnaps.push(await readGpuBuf(bufs.normal!, vCnt * 12));
        }

        syncGroup?.dispose();
        for (const b of bindings) b.dispose();
        world.dispose();
        return { submitCount, posSnaps, normSnaps };
      };

      const unbatched = await runMode(false);
      const batched = await runMode(true);
      renderer.dispose();

      let maxPosDiff = 0;
      let maxNormDiff = 0;
      for (let i = 0; i < unbatched.posSnaps.length; i++) {
        for (let k = 0; k < unbatched.posSnaps[i]!.length; k++) {
          maxPosDiff = Math.max(maxPosDiff, Math.abs(unbatched.posSnaps[i]![k]! - batched.posSnaps[i]![k]!));
          maxNormDiff = Math.max(maxNormDiff, Math.abs(unbatched.normSnaps[i]![k]! - batched.normSnaps[i]![k]!));
        }
      }

      return {
        gpuErrors,
        unbatchedSubmits: unbatched.submitCount,
        batchedSubmits: batched.submitCount,
        maxPosDiff,
        maxNormDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.unbatchedSubmits).toBeGreaterThanOrEqual(5);
    expect(res.batchedSubmits).toBe(1);
    expect(res.maxPosDiff).toBeLessThan(1e-6);
    expect(res.maxNormDiff).toBeLessThan(1e-5);
  });

  test('skips redundant renderExport for embedded-only bodies while keeping readPositions() and diagnostics exact', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      renderer.setSize(400, 300, false);
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      const gpuErrors: string[] = [];
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const world = await Nedo.createWorld({
        device: dev,
        precision: 'fp32',
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: false },
      });
      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });

      const cage = Nedo.createTetSphere({ radius: 0.14, resolution: 3, center: [0, 0.55, 0] });
      const sb = world.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
        renderExport: false,
      });

      const vis = new THREE.SphereGeometry(0.13, 12, 10);
      vis.translate(0, 0.55, 0);
      const emb = Nedo.computeBarycentricEmbedding(
        new Float32Array(vis.getAttribute('position').array),
        cage.positions,
        cage.tetrahedra,
      );
      const mesh = new THREE.Mesh(vis, new THREE.MeshStandardMaterial());
      const scene = new THREE.Scene();
      scene.add(mesh);
      const cam = new THREE.PerspectiveCamera(45, 400 / 300, 0.1, 50);
      cam.position.set(0, 1, 3);
      renderer.render(scene, cam);

      const binding = NedoThree.createThreeBinding({
        renderer,
        world,
        body: sb,
        mesh,
        embedding: emb,
        normalMode: 'cofactor',
      });

      // Compare against CPU reference to ensure readPositions() returns exact live posMass even with renderExport=false
      const cpuWorld = await Nedo.createWorld({
        backend: 'cpu-ref',
        precision: 'fp32',
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: false },
      });
      cpuWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });
      const cpuSb = cpuWorld.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
      });

      const exportDisabledInitially = !sb.renderExportEnabled;
      world.step(15);
      binding.update();
      cpuWorld.step(15);

      const gpuPos = await sb.readPositions();
      const cpuPos = await cpuSb.readPositions();
      let maxErr = 0;
      for (let i = 0; i < cpuPos.length; i++) {
        maxErr = Math.max(maxErr, Math.abs(gpuPos[i]! - cpuPos[i]!));
      }

      // Re-enabling renderExport must restore packedPos updates cleanly
      sb.setRenderExportEnabled(true);
      const exportEnabledAfterToggle = sb.renderExportEnabled;
      world.step(5);
      cpuWorld.step(5);
      const gpuPosAfter = await sb.readPositions();
      const cpuPosAfter = await cpuSb.readPositions();
      let maxErrAfter = 0;
      for (let i = 0; i < cpuPosAfter.length; i++) {
        maxErrAfter = Math.max(maxErrAfter, Math.abs(gpuPosAfter[i]! - cpuPosAfter[i]!));
      }

      const diag = await world.readDiagnostics();
      await dev.queue.onSubmittedWorkDone();
      binding.dispose();
      world.dispose();
      cpuWorld.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        exportDisabledInitially,
        exportEnabledAfterToggle,
        maxErr,
        maxErrAfter,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.exportDisabledInitially).toBe(true);
    expect(res.exportEnabledAfterToggle).toBe(true);
    expect(res.maxErr).toBeLessThan(2e-4);
    expect(res.maxErrAfter).toBeLessThan(2e-4);
  });

  test('auto-updates Three.js boundingSphere from non-blocking GPU bodyAabbs for safe frustum culling', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      renderer.setSize(400, 300, false);
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      const gpuErrors: string[] = [];
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const world = await Nedo.createWorld({
        device: dev,
        precision: 'fp32',
        fixedDt: 1 / 120,
        solverIterations: 4,
        contact: { dat: true, selfContact: false },
      });
      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });

      const box = Nedo.createTetBox({ size: [0.2, 0.2, 0.2], cells: [2, 2, 2], center: [0, 2.0, 0] });
      const sb = world.addSoftBody({
        positions: box.positions,
        tetrahedra: box.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });

      const geom = NedoThree.createGeometryFromTetMesh(box.positions, box.tetrahedra);
      const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial());
      const scene = new THREE.Scene();
      scene.add(mesh);
      const cam = new THREE.PerspectiveCamera(45, 400 / 300, 0.1, 50);
      cam.position.set(0, 1.5, 4);
      renderer.render(scene, cam);

      const binding = NedoThree.createThreeBinding({
        renderer,
        world,
        body: sb,
        mesh,
        disableFrustumCulling: false,
      });
      const syncGroup = NedoThree.createThreeSyncGroup({
        renderer,
        world,
        bindings: [binding],
        autoUpdateBounds: true,
        boundsUpdateInterval: 1,
        boundsPadding: 0.05,
      });

      // Step enough for the box to fall > 0.6 m while letting async GPU-AABB readbacks complete
      for (let f = 0; f < 30; f++) {
        syncGroup.stepAndSync(2);
        await dev.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 4));
      }

      const pos = await sb.readPositions();
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let i = 0; i < pos.length; i += 3) {
        if (pos[i]! < minX) minX = pos[i]!;
        if (pos[i + 1]! < minY) minY = pos[i + 1]!;
        if (pos[i + 2]! < minZ) minZ = pos[i + 2]!;
        if (pos[i]! > maxX) maxX = pos[i]!;
        if (pos[i + 1]! > maxY) maxY = pos[i + 1]!;
        if (pos[i + 2]! > maxZ) maxZ = pos[i + 2]!;
      }
      const trueCy = 0.5 * (minY + maxY);
      const bs = geom.boundingSphere;

      let maxOutside = 0;
      if (bs) {
        for (let i = 0; i < pos.length; i += 3) {
          const d = Math.hypot(pos[i]! - bs.center.x, pos[i + 1]! - bs.center.y, pos[i + 2]! - bs.center.z);
          if (d - bs.radius > maxOutside) maxOutside = d - bs.radius;
        }
      }

      const frustumCulled = mesh.frustumCulled;
      syncGroup.dispose();
      binding.dispose();
      world.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        frustumCulled,
        hasSphere: Boolean(bs),
        sphereCy: bs?.center.y ?? 0,
        sphereRadius: bs?.radius ?? 0,
        trueCy,
        maxOutside,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.frustumCulled).toBe(true);
    expect(res.hasSphere).toBe(true);
    expect(res.trueCy).toBeLessThan(1.4);
    expect(Math.abs(res.sphereCy - res.trueCy)).toBeLessThan(0.15);
    expect(res.sphereRadius).toBeGreaterThan(0.15);
    expect(res.maxOutside).toBeLessThan(0.02);
  });

  test('wakes sleeping bodies resting on a disabled or reset supporting body while leaving distant sleepers asleep', async ({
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
        contact: {
          dat: true,
          selfContact: true,
          queryRadius: 0.03,
          clothContactRadius: 0.008,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

      const mat = { ...Nedo.SoftBodyPresets.rubber, dampingRate: 18.0 };
      const boxBot = Nedo.createTetBox({ size: [0.16, 0.16, 0.16], cells: [2, 2, 2], center: [0, 0.082, 0] });
      const boxTop = Nedo.createTetBox({ size: [0.16, 0.16, 0.16], cells: [2, 2, 2], center: [0, 0.248, 0] });
      const boxFar = Nedo.createTetBox({ size: [0.16, 0.16, 0.16], cells: [2, 2, 2], center: [1.5, 0.082, 0] });

      const bot = world.addSoftBody({ positions: boxBot.positions, tetrahedra: boxBot.tetrahedra, material: mat });
      const top = world.addSoftBody({ positions: boxTop.positions, tetrahedra: boxTop.tetrahedra, material: mat });
      const far = world.addSoftBody({ positions: boxFar.positions, tetrahedra: boxFar.tetrahedra, material: mat });

      // Wait for all 3 bodies to fall asleep in a resting stack + distant sleeper
      for (let f = 0; f < 40; f++) {
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 4));
        if (bot.isSleeping && top.isSleeping && far.isSleeping) break;
      }
      const allSlept = bot.isSleeping && top.isSleeping && far.isSleeping;

      // Remove support by disabling `bot` (simulating pooled body recycling)
      bot.setEnabled(false);

      // Step enough for `top` to fall down to the floor
      for (let f = 0; f < 50; f++) {
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 3));
      }

      const pTop = await top.readPositions();
      let topAvgY = 0;
      for (let i = 1; i < pTop.length; i += 3) topAvgY += pTop[i]!;
      topAvgY /= pTop.length / 3;

      const farStillSleeping = far.isSleeping;
      const diag = await world.readDiagnostics();
      world.dispose();

      return {
        gpuErrors,
        nanDetected: diag.nanDetected,
        allSlept,
        topAvgY,
        farStillSleeping,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.allSlept).toBe(true);
    expect(res.topAvgY, 'top body must wake and fall to floor when supporting body is disabled').toBeLessThan(0.14);
    expect(res.farStillSleeping, 'distant unrelated sleeper must remain asleep').toBe(true);
  });

  test('prevents thin capsule bars from skewering coarse soft-body triangles when analyticSurfaceContact is enabled', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: {
          dat: true,
          tetInversionGuard: true,
          selfContact: false,
          bodyContactRadius: 0.004,
          bodyContactStiffness: 1600,
          analyticSurfaceContact: true,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // Thin vertical peg (r = 1.2 cm) pointing straight up into the center of a bottom face of a
      // coarse 64-vert sphere (r = 5.8 cm) — reproduces Image 1 peg-tip skewering without surface contact!
      const pegTopY = 0.25;
      const pegR = 0.012;
      world.addCollider({
        type: 'capsule',
        a: [0, 0.05, 0],
        b: [0, pegTopY, 0],
        radius: pegR,
        friction: 0.25,
      });

      const sphere = Nedo.createTetSphere({ radius: 0.058, resolution: 3, center: [0.004, pegTopY + 0.16, 0.004] });
      const orb = world.addSoftBody({
        positions: sphere.positions,
        tetrahedra: sphere.tetrahedra,
        selfContact: false,
        material: {
          ...Nedo.SoftBodyPresets.rubber,
          density: 380,
          youngModulus: 60_000,
          poissonRatio: 0.41,
          dampingRate: 0.35,
          strainDamping: 0.002,
        },
      });

      const surfTris = (() => {
        const faceCounts = new Map<string, [number, number, number]>();
        const addF = (a: number, b: number, c: number) => {
          const key = [a, b, c].sort((x, y) => x - y).join(',');
          if (faceCounts.has(key)) faceCounts.delete(key);
          else faceCounts.set(key, [a, b, c]);
        };
        const tets = sphere.tetrahedra;
        for (let t = 0; t < tets.length; t += 4) {
          const i0 = tets[t]!, i1 = tets[t + 1]!, i2 = tets[t + 2]!, i3 = tets[t + 3]!;
          addF(i0, i2, i1); addF(i0, i1, i3); addF(i1, i2, i3); addF(i2, i0, i3);
        }
        return Array.from(faceCounts.values());
      })();

      const triSegMinDist = (
        ax: number, ay: number, az: number,
        bx: number, by: number, bz: number,
        cx: number, cy: number, cz: number,
        s0y: number, s1y: number,
      ): number => {
        const abx = bx - ax, aby = by - ay, abz = bz - az;
        const acx = cx - ax, acy = cy - ay, acz = cz - az;
        const nx = aby * acz - abz * acy;
        const ny = abz * acx - abx * acz;
        const nz = abx * acy - aby * acx;
        const areaSq = nx * nx + ny * ny + nz * nz;
        const sdY = s1y - s0y;
        if (areaSq > 1e-14 && Math.abs(ny * sdY) > 1e-10) {
          const tHit = (nx * ax + ny * (ay - s0y) + nz * az) / (ny * sdY);
          if (tHit >= 0 && tHit <= 1) {
            const hy = s0y + tHit * sdY;
            const px = -ax, py = hy - ay, pz = -az;
            const v = ((py * acz - pz * acy) * nx + (pz * acx - px * acz) * ny + (px * acy - py * acx) * nz) / areaSq;
            const w = ((aby * pz - abz * py) * nx + (abz * px - abx * pz) * ny + (abx * py - aby * px) * nz) / areaSq;
            if (v >= 0 && w >= 0 && 1 - v - w >= 0) return 0;
          }
        }
        const edges: Array<[number, number, number, number, number, number]> = [
          [ax, ay, az, bx, by, bz], [bx, by, bz, cx, cy, cz], [cx, cy, cz, ax, ay, az],
        ];
        const ptTriD2 = (py: number) => {
          if (areaSq > 1e-14) {
            const rx = -ax, ry = py - ay, rz = -az;
            const v = ((ry * acz - rz * acy) * nx + (rz * acx - rx * acz) * ny + (rx * acy - ry * acx) * nz) / areaSq;
            const w = ((aby * rz - abz * ry) * nx + (abz * rx - abx * rz) * ny + (abx * ry - aby * rx) * nz) / areaSq;
            if (v >= 0 && w >= 0 && 1 - v - w >= 0) {
              const qx = ax + v * abx + w * acx, qy = ay + v * aby + w * acy, qz = az + v * abz + w * acz;
              return qx * qx + (qy - py) * (qy - py) + qz * qz;
            }
          }
          let best = Infinity;
          for (const [p0x, p0y, p0z, p1x, p1y, p1z] of edges) {
            const ex = p1x - p0x, ey = p1y - p0y, ez = p1z - p0z;
            const l2 = ex * ex + ey * ey + ez * ez;
            const t = l2 > 1e-14 ? Math.max(0, Math.min(1, (-p0x * ex + (py - p0y) * ey - p0z * ez) / l2)) : 0;
            const dx = p0x + t * ex, dy = p0y + t * ey - py, dz = p0z + t * ez;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best) best = d2;
          }
          return best;
        };
        let bestD2 = Math.min(ptTriD2(s0y), ptTriD2(s1y));
        for (const [p0x, p0y, p0z, p1x, p1y, p1z] of edges) {
          const dx = p1x - p0x, dy = p1y - p0y, dz = p1z - p0z;
          const a = dx * dx + dy * dy + dz * dz;
          const e = sdY * sdY;
          const f = sdY * (p0y - s0y);
          const c = p0x * dx + (p0y - s0y) * dy + p0z * dz;
          const b = dy * sdY;
          const denom = a * e - b * b;
          let s = denom > 1e-12 ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0;
          let t = (b * s + f) / e;
          if (t < 0) { t = 0; s = a > 1e-12 ? Math.max(0, Math.min(1, -c / a)) : 0; }
          else if (t > 1) { t = 1; s = a > 1e-12 ? Math.max(0, Math.min(1, (b - c) / a)) : 0; }
          const qx = p0x + s * dx, qy = p0y + s * dy - (s0y + t * sdY), qz = p0z + s * dz;
          const d2 = qx * qx + qy * qy + qz * qz;
          if (d2 < bestD2) bestD2 = d2;
        }
        return Math.sqrt(Math.max(0, bestD2));
      };

      // Drop directly onto the thin peg tip and track minimum COM and surface-triangle clearance
      let minComDistToPeg = Infinity;
      let minSurfaceTriDistToPegAxis = Infinity;
      for (let k = 0; k < 12; k++) {
        world.step(20);
        const pos = await orb.readPositions();
        let avgX = 0, avgY = 0, avgZ = 0;
        const nV = pos.length / 3;
        for (let i = 0; i < nV; i++) {
          avgX += pos[i * 3]!;
          avgY += pos[i * 3 + 1]!;
          avgZ += pos[i * 3 + 2]!;
        }
        avgX /= nV; avgY /= nV; avgZ /= nV;
        const clY = Math.max(0.05, Math.min(pegTopY, avgY));
        const d = Math.hypot(avgX, avgY - clY, avgZ);
        if (d < minComDistToPeg) minComDistToPeg = d;
        for (const [i0, i1, i2] of surfTris) {
          const td = triSegMinDist(
            pos[i0 * 3]!, pos[i0 * 3 + 1]!, pos[i0 * 3 + 2]!,
            pos[i1 * 3]!, pos[i1 * 3 + 1]!, pos[i1 * 3 + 2]!,
            pos[i2 * 3]!, pos[i2 * 3 + 1]!, pos[i2 * 3 + 2]!,
            0.05, pegTopY,
          );
          if (td < minSurfaceTriDistToPegAxis) minSurfaceTriDistToPegAxis = td;
        }
      }
      const diag = await world.readDiagnostics();
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();

      return {
        gpuErrors,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
        minComDistToPeg,
        minSurfaceTriDistToPegAxis,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    // Sphere center (r=0.058) must stay strictly outside the peg tip (r=0.012); never skewered!
    expect(res.minComDistToPeg, 'coarse orb must not be skewered by thin peg tip').toBeGreaterThan(0.045);
    // Direct surface-triangle clearance: no surface triangle ever intersects the peg axis or penetrates deep into the capsule
    expect(res.minSurfaceTriDistToPegAxis, 'surface triangles must maintain clearance from peg capsule axis').toBeGreaterThan(0.009);
  });

  test('preserves sNaN-pattern collisionMask bits, pinned targets under analyticSurfaceContact (+ CPU parity), stale-export readPositions, disabled telemetry, and 0-substep AABB guard', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE, THREE_GPU } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Signaling-NaN collisionMask bit-preservation:
      //    group = 0x0001, mask = 0xffbf (excludes layer 6 = 0x0040) packs to 0xffbf0001 (IEEE-754 sNaN!).
      //    A cloth on layer 0x0040 must NOT collide with the sphere.
      const maskWorld = await Nedo.createWorld({
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.006, bodyContactStiffness: 1500 },
      });
      maskWorld.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      maskWorld.addCollider({
        type: 'sphere',
        center: [0, 0.22, 0],
        radius: 0.14,
        collisionGroup: 0x0001,
        collisionMask: 0xffbf, // excludes 0x0040!
      });
      const gLayer6 = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.40, 0] });
      const clothLayer6 = maskWorld.addCloth({
        positions: gLayer6.positions,
        triangles: gLayer6.triangles,
        material: Nedo.ClothPresets.cotton,
        collisionGroup: 0x0040,
        collisionMask: 0xffff,
      });
      maskWorld.step(70);
      const pLayer6 = await clothLayer6.readPositions();
      const layer6CenterY = pLayer6[4 * 3 + 1]!;
      maskWorld.dispose();

      // 1b. Separated selfContact:false bodies inside a world with contact.selfContact:true + refreshMode:'dat-exact'
      //     must fall freely past budgetRadius (0.01275 m) when refreshFlag[1] (anyNeedsHash) is 0.
      const exactWorld = await Nedo.createWorld({
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: true, refreshMode: 'dat-exact', queryRadius: 0.03 },
      });
      exactWorld.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const sepBoxA = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [-1.2, 0.5, 0] });
      const sepBoxB = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [1.2, 0.5, 0] });
      const sepA = exactWorld.addSoftBody({
        positions: sepBoxA.positions,
        tetrahedra: sepBoxA.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
        selfContact: false,
      });
      exactWorld.addSoftBody({
        positions: sepBoxB.positions,
        tetrahedra: sepBoxB.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
        selfContact: false,
      });
      exactWorld.step(40);
      const pSepA = await sepA.readPositions();
      const sepADrop = 0.5 - (pSepA[1]! + pSepA[4]! + pSepA[7]! + pSepA[10]! + pSepA[13]! + pSepA[16]! + pSepA[19]! + pSepA[22]!) / 8;
      exactWorld.dispose();

      // 2. Pinned vertex exact target tracking under analyticSurfaceContact + WebGPU vs CPU parity (< 1e-4)
      const makeSurfWorld = async (backend: 'webgpu' | 'cpu-ref') => {
        const w = await Nedo.createWorld({
          backend,
          fixedDt: 1 / 240,
          solverIterations: 5,
          contact: {
            dat: true,
            selfContact: false,
            bodyContactRadius: 0.005,
            bodyContactStiffness: 1400,
            analyticSurfaceContact: true,
          },
        });
        if (w.device) w.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        // Horizontal capsule bar directly beneath cloth and touching its pinned front corners
        w.addCollider({
          type: 'capsule',
          a: [-0.25, 0.18, 0.0],
          b: [0.25, 0.18, 0.0],
          radius: 0.025,
          friction: 0.3,
        });
        const cg = Nedo.createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.22, 0] });
        const cloth = w.addCloth({
          positions: cg.positions,
          triangles: cg.triangles,
          material: Nedo.ClothPresets.canvas,
          pinnedVertices: [0, 2],
        });
        return { w, cloth, cg };
      };

      const gpuSurf = await makeSurfWorld('webgpu');
      const cpuSurf = await makeSurfWorld('cpu-ref');
      // Drive pinned vertices [0, 2] downward right past/along the capsule collider
      const pinTargets = new Float32Array([
        -0.12, 0.14, -0.12,
         0.12, 0.14, -0.12,
      ]);
      gpuSurf.cloth.setPinTargets([0, 2], pinTargets);
      cpuSurf.cloth.setPinTargets([0, 2], pinTargets);
      gpuSurf.w.step(1);
      cpuSurf.w.step(1);
      const pGpuSurf1 = await gpuSurf.cloth.readPositions();
      const pCpuSurf1 = await cpuSurf.cloth.readPositions();
      let step1SurfParityErr = 0;
      for (let i = 0; i < pGpuSurf1.length; i++) {
        step1SurfParityErr = Math.max(step1SurfParityErr, Math.abs(pGpuSurf1[i]! - pCpuSurf1[i]!));
      }
      gpuSurf.w.step(9);
      cpuSurf.w.step(9);
      const pGpuSurf = await gpuSurf.cloth.readPositions();
      const pCpuSurf = await cpuSurf.cloth.readPositions();
      const pin0Err = Math.hypot(
        pGpuSurf[0]! - pinTargets[0]!,
        pGpuSurf[1]! - pinTargets[1]!,
        pGpuSurf[2]! - pinTargets[2]!,
      );
      let maxSurfParityErr = 0;
      for (let i = 0; i < pGpuSurf.length; i++) {
        maxSurfParityErr = Math.max(maxSurfParityErr, Math.abs(pGpuSurf[i]! - pCpuSurf[i]!));
      }
      gpuSurf.w.dispose();
      cpuSurf.w.dispose();

      // 3. Stale-export readPositions + disabled GPU telemetry + 0-substep ThreeSyncGroup AABB guard
      const canvas = document.createElement('canvas');
      canvas.width = 64;
      canvas.height = 64;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const poolWorld = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 120,
        solverIterations: 4,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.01, bodyContactStiffness: 1200 },
      });
      poolWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
      const boxMesh = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [0, 0.072, 0] });
      const body = poolWorld.addSoftBody({
        positions: boxMesh.positions,
        tetrahedra: boxMesh.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });

      // Step once with exportRender=true to seed packedPos at y ~ 0.072
      poolWorld.step(1);
      // Apply 4.5 N·s upward impulse to 3.02 kg rubber cube (v0 ~ 1.49 m/s) and step 8 substeps with exportRender:false
      body.applyImpulse([0, 4.5, 0]);
      const encNoExport = dev.createCommandEncoder();
      poolWorld.encodeStep(encNoExport, 8, { exportRender: false });
      dev.queue.submit([encNoExport.finish()]);
      const posAfterNoExport = await body.readPositions();
      let meanYNoExport = 0;
      for (let i = 1; i < posAfterNoExport.length; i += 3) meanYNoExport += posAfterNoExport[i]!;
      meanYNoExport /= boxMesh.vertexCount;

      // Also test setRenderExportEnabled(false) -> step(6) -> setRenderExportEnabled(true) -> readPositions()
      body.setRenderExportEnabled(false);
      poolWorld.step(6);
      body.setRenderExportEnabled(true);
      const posAfterReenableExport = await body.readPositions();
      let meanYReenableExport = 0;
      for (let i = 1; i < posAfterReenableExport.length; i += 3) meanYReenableExport += posAfterReenableExport[i]!;
      meanYReenableExport /= boxMesh.vertexCount;

      // Move body onto floor with downward velocity, disable it, and check GPU readTelemetry()
      body.reset(boxMesh.positions);
      body.applyImpulse([0, -0.8, 0]);
      poolWorld.step(2);
      body.setEnabled(false);
      poolWorld.step(1); // flush disabled flag + disabled bodyAabb = (0,0,0)
      const telDisabled = (await poolWorld.readTelemetry()).find((t) => t.bodyId === body.id)!;

      // Bind mesh + ThreeSyncGroup with autoUpdateBounds: true, respawn at Y = 2.2 m, then run 0-substep advanceAndSync!
      const geom = NedoThree.createGeometryFromTetMesh(boxMesh.positions, boxMesh.tetrahedra);
      const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
      const binding = NedoThree.createThreeBinding({
        renderer,
        world: poolWorld,
        body,
        mesh,
        disableFrustumCulling: false,
      });
      const syncGroup = NedoThree.createThreeSyncGroup({
        renderer,
        world: poolWorld,
        bindings: [binding],
        autoUpdateBounds: true,
        boundsUpdateInterval: 1,
      });

      const highPos = new Float32Array(boxMesh.positions.length);
      for (let i = 0; i < boxMesh.vertexCount; i++) {
        highPos[i * 3] = boxMesh.positions[i * 3]!;
        highPos[i * 3 + 1] = boxMesh.positions[i * 3 + 1]! + 2.1;
        highPos[i * 3 + 2] = boxMesh.positions[i * 3 + 2]!;
      }
      body.setEnabled(true);
      body.reset(highPos);
      geom.computeBoundingSphere();
      geom.boundingSphere!.center.set(0, 2.17, 0);

      // Simulate a 0-substep high-refresh frame (dt = 0.0005 < fixedDt = 1/120):
      // sync() runs BEFORE any substep has recomputed bodyAabbs (which still holds (0,0,0) META_DISABLED!).
      const zeroSubsteps = syncGroup.advanceAndSync(0.0005);
      await dev.queue.onSubmittedWorkDone();
      await new Promise((r) => setTimeout(r, 15));
      const sphereYAfterZeroSubstep = geom.boundingSphere!.center.y;

      syncGroup.dispose();
      binding.dispose();
      poolWorld.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        layer6CenterY,
        sepADrop,
        pin0Err,
        step1SurfParityErr,
        maxSurfParityErr,
        meanYNoExport,
        meanYReenableExport,
        telDisabledMaxSpeed: telDisabled.maxSpeed,
        telDisabledContactCount: telDisabled.contactVertexCount,
        zeroSubsteps,
        sphereYAfterZeroSubstep,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.layer6CenterY, 'sNaN collisionMask 0xffbf must not collide with layer 0x0040').toBeLessThan(0.24);
    expect(res.sepADrop, 'separated selfContact:false bodies in dat-exact world must not be trapped in budgetRadius').toBeGreaterThan(0.10);
    expect(res.pin0Err, 'pinned vertices must reach exact pinTarget under analyticSurfaceContact').toBeLessThan(1e-5);
    expect(res.step1SurfParityErr, 'Step-1 WebGPU vs CPU parity on analyticSurfaceContact').toBeLessThan(1e-5);
    expect(res.maxSurfParityErr, '10-step WebGPU vs CPU parity on analyticSurfaceContact').toBeLessThan(1e-3);
    expect(res.meanYNoExport, 'readPositions after encodeStep({exportRender:false}) must read fresh posMass').toBeGreaterThan(0.11);
    expect(res.meanYReenableExport, 'readPositions after setRenderExportEnabled(true) must not read stale packedPos').toBeGreaterThan(0.14);
    expect(res.telDisabledMaxSpeed, 'disabled body telemetry maxSpeed must be 0').toBe(0);
    expect(res.telDisabledContactCount, 'disabled body telemetry contactVertexCount must be 0').toBe(0);
    expect(res.zeroSubsteps).toBe(0);
    expect(res.sphereYAfterZeroSubstep, '0-substep sync must not overwrite boundingSphere with stale (0,0,0) AABB').toBeGreaterThan(1.5);
  });

  test('handles disabled fallback readback, external-encoder sync with autoUpdateBounds, sleeping stitch wake, and immediate disabled telemetry on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE, THREE_GPU } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      const canvas = document.createElement('canvas');
      canvas.width = 64;
      canvas.height = 64;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // 1. Disabled binding falling back from webgpu-direct -> webgl-async-ring inside ThreeSyncGroup:
      //    must NOT be locked out by lastSyncedDisabledEpoch before its completed async snapshot is consumed!
      const fbWorld = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 120,
        solverIterations: 4,
        contact: { dat: false, selfContact: false },
      });
      const fbMeshData = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.2, 0] });
      const fbBody = fbWorld.addCloth({
        positions: fbMeshData.positions,
        triangles: fbMeshData.triangles,
        material: Nedo.ClothPresets.cotton,
      });
      fbWorld.step(1);

      // Fake renderer wrapper that shares the WebGPU device (so createThreeBinding starts in 'webgpu-direct')
      // but cannot expose attribute GPUBuffers (forcing fallback to 'webgl-async-ring' on first sync).
      const fallbackRenderer = {
        backend: {
          device: dev,
          get: () => undefined,
          createAttribute: () => {},
        },
      };
      const fbGeom = NedoThree.createGeometryFromCloth(fbMeshData.positions, fbMeshData.triangles);
      const fbMesh = new THREE.Mesh(fbGeom, new THREE.MeshBasicMaterial());
      const fbBinding = NedoThree.createThreeBinding({
        renderer: fallbackRenderer as unknown as import('../../src/three/gpuBridge.ts').ThreeRendererLike,
        world: fbWorld,
        body: fbBody,
        mesh: fbMesh,
      });
      const fbGroup = NedoThree.createThreeSyncGroup({
        renderer: fallbackRenderer as unknown as import('../../src/three/gpuBridge.ts').ThreeRendererLike,
        world: fbWorld,
        bindings: [fbBinding],
      });

      // Reset body to Y = 1.75 m and disable immediately (pooled body parked at new pose)
      const parkedPos = new Float32Array(fbMeshData.positions.length);
      for (let i = 0; i < fbMeshData.vertexCount; i++) {
        parkedPos[i * 3] = fbMeshData.positions[i * 3]!;
        parkedPos[i * 3 + 1] = fbMeshData.positions[i * 3 + 1]! + 1.55;
        parkedPos[i * 3 + 2] = fbMeshData.positions[i * 3 + 2]!;
      }
      fbBody.reset(parkedPos);
      fbBody.setEnabled(false);

      // Pump sync() across frames so fallback schedules and then consumes the completed async snapshot
      for (let f = 0; f < 6; f++) {
        fbGroup.sync();
        await dev.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 8));
      }
      const fbAttr = fbGeom.getAttribute('position') as InstanceType<typeof THREE.BufferAttribute>;
      const fbSyncedY = fbAttr.getY(0);
      const fbFinalMode = fbBinding.mode;
      fbGroup.dispose();
      fbBinding.dispose();
      fbWorld.dispose();

      // 2. External command encoder passed to ThreeSyncGroup.sync(externalEncoder) with autoUpdateBounds: true
      //    must NOT call mapAsync() before the caller submits externalEncoder (which causes a WebGPU validation error).
      const extWorld = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 120,
        solverIterations: 4,
        contact: { dat: false, selfContact: false },
      });
      extWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });
      const extBox = Nedo.createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [0, 0.5, 0] });
      const extBody = extWorld.addSoftBody({
        positions: extBox.positions,
        tetrahedra: extBox.tetrahedra,
        material: Nedo.SoftBodyPresets.rubber,
      });
      const extGeom = NedoThree.createGeometryFromTetMesh(extBox.positions, extBox.tetrahedra);
      const extMesh = new THREE.Mesh(extGeom, new THREE.MeshBasicMaterial());
      const extBinding = NedoThree.createThreeBinding({
        renderer,
        world: extWorld,
        body: extBody,
        mesh: extMesh,
        disableFrustumCulling: false,
      });
      const extGroup = NedoThree.createThreeSyncGroup({
        renderer,
        world: extWorld,
        bindings: [extBinding],
        autoUpdateBounds: true,
        boundsUpdateInterval: 1,
      });

      // Step once so hasValidBodyAabbs === true, then use sync(externalEncoder) across 3 frames
      extWorld.step(2);
      for (let f = 0; f < 3; f++) {
        const enc = dev.createCommandEncoder({ label: 'caller-ext-enc' });
        extWorld.encodeStep(enc, 1);
        extGroup.sync(enc);
        dev.queue.submit([enc.finish()]);
        await dev.queue.onSubmittedWorkDone();
      }
      // Also verify immediate readTelemetry() right after setEnabled(false) WITHOUT stepping!
      extBody.applyImpulse([0, -2.0, 0]);
      extWorld.step(2);
      extBody.setEnabled(false);
      const immediateDisabledTel = (await extWorld.readTelemetry()).find((t) => t.bodyId === extBody.id)!;

      extGroup.dispose();
      extBinding.dispose();
      extWorld.dispose();

      // 3. Stitched sleeping bodies on WebGPU: impulse on panelA must immediately wake panelB
      //    and let panelB respond within 5 substeps (well before the 10-step sleep poll).
      const stWorld = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 200,
        solverIterations: 4,
        sleeping: {
          enabled: true,
          speedThreshold: 0.08,
          quietTime: 0.03,
        },
        contact: { dat: false, selfContact: false },
      });
      stWorld.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });
      const gA = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.005, 0] });
      const gB = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0.21, 0.005, 0] });
      const stMat = { ...Nedo.ClothPresets.cotton, dampingRate: 35.0 };
      const stA = stWorld.addCloth({ positions: gA.positions, triangles: gA.triangles, material: stMat });
      const stB = stWorld.addCloth({ positions: gB.positions, triangles: gB.triangles, material: stMat });
      stWorld.addStitch({ bodyA: stA, vertexA: 2, bodyB: stB, edgeVertexB0: 0, edgeVertexB1: 3, ratio: 0.5, stiffness: 1200 });

      for (let f = 0; f < 40; f++) {
        stWorld.step(2);
        await dev.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 4));
        if (stA.isSleeping && stB.isSleeping) break;
      }
      const bothSlept = stA.isSleeping && stB.isSleeping;
      const posBBefore = await stB.readPositions();
      stA.applyImpulse([0, 4.0, 0]);
      const bSleepingImmediatelyAfterImpulse = stB.isSleeping;
      stWorld.step(5); // < 10-step GPU telemetry poll interval
      const posBAfter = await stB.readPositions();
      let maxDeltaB = 0;
      for (let i = 0; i < posBBefore.length; i++) {
        maxDeltaB = Math.max(maxDeltaB, Math.abs(posBAfter[i]! - posBBefore[i]!));
      }
      stWorld.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        fbFinalMode,
        fbSyncedY,
        immediateDisabledMaxSpeed: immediateDisabledTel.maxSpeed,
        immediateDisabledKE: immediateDisabledTel.kineticEnergy,
        bothSlept,
        bSleepingImmediatelyAfterImpulse,
        maxDeltaB,
      };
    });

    expect(res.gpuErrors, 'no WebGPU validation errors (including external-encoder sync with autoUpdateBounds)').toEqual([]);
    expect(res.fbFinalMode).toBe('webgl-async-ring');
    expect(res.fbSyncedY, 'disabled fallback binding must consume its async readback snapshot').toBeGreaterThan(1.5);
    expect(res.immediateDisabledMaxSpeed, 'immediate readTelemetry() after setEnabled(false) must flush flags').toBe(0);
    expect(res.immediateDisabledKE, 'immediate readTelemetry() after setEnabled(false) must zero KE').toBe(0);
    expect(res.bothSlept).toBe(true);
    expect(res.bSleepingImmediatelyAfterImpulse, 'stitched partner must wake immediately on impulse').toBe(false);
    expect(res.maxDeltaB, 'woken stitched partner must move within first 5 substeps').toBeGreaterThan(1e-4);
  });

  test('never Zeno-glues off-center orbs onto frictionless thin bars under analytic collider DAT on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];
      const finalYs: number[] = [];
      for (const dz of [-0.012, -0.015]) {
        const w = await Nedo.createWorld({
          fixedDt: 1 / 240,
          solverIterations: 5,
          contact: {
            dat: true,
            datGamma: 0.85,
            tetInversionGuard: true,
            tetMinJacobian: 0.06,
            selfContact: false,
            bodyContactRadius: 0.004,
            bodyContactStiffness: 1600,
            analyticSurfaceContact: true,
          },
        });
        w.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        w.addCollider({ type: 'capsule', a: [-0.5, 0.46, 0.31], b: [0.5, 0.46, 0.31], radius: 0.010, friction: 0.0 });
        const sp = Nedo.createTetSphere({ radius: 0.052, resolution: 3, center: [0, 0.77, 0.31 + dz] });
        const orb = w.addSoftBody({
          positions: sp.positions,
          tetrahedra: sp.tetrahedra,
          selfContact: false,
          material: {
            ...Nedo.SoftBodyPresets.rubber,
            density: 380,
            youngModulus: 61_000,
            poissonRatio: 0.41,
            dampingRate: 0.30,
            strainDamping: 0.0018,
            friction: 0.0,
            lameShift: true,
          },
        });
        w.step(576);
        const p = await orb.readPositions();
        let meanY = 0;
        const nV = p.length / 3;
        for (let i = 0; i < nV; i++) meanY += p[i * 3 + 1]!;
        meanY /= nV;
        finalYs.push(meanY);
        const diag = await w.readDiagnostics();
        if (diag.nanDetected || diag.invertedTetCount > 0) {
          gpuErrors.push(`invalid diag: nan=${diag.nanDetected} inv=${diag.invertedTetCount}`);
        }
        w.dispose();
      }
      return { gpuErrors, finalYs };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.finalYs[0], 'dz=-0.012 orb must slide off frictionless bar instead of sticking at minGap').toBeLessThan(-1.0);
    expect(res.finalYs[1], 'dz=-0.015 orb must slide off frictionless bar instead of sticking at minGap').toBeLessThan(-1.0);
  });
});

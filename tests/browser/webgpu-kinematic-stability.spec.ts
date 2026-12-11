import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim WebGPU kinematic stability, swept DAT, NaN containment & 60+ collider scaling', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('swept kinematic capsule (6 m/s, crossing centerline) carries cloth cleanly on WebGPU with CPU parity', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const run = async (backend: 'cpu-ref' | 'webgpu') => {
        const world = await Nedo.createWorld({
          backend,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 6,
          contact: {
            dat: true,
            datGamma: 0.85,
            selfContact: false,
            analyticSurfaceContact: true,
            bodyContactRadius: 0.008,
            bodyContactStiffness: 1000,
          },
        });
        const gpuErrors: string[] = [];
        if (world.device) {
          world.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        }

        const segs = 4;
        const grid = Nedo.createClothGrid({
          width: 0.36,
          height: 0.36,
          segmentsX: segs,
          segmentsY: segs,
          center: [0, 0.5, 0],
          orientation: 'xy',
        });
        const pinned: number[] = [];
        for (let x = 0; x <= segs; x++) pinned.push(x);

        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: pinned,
          material: { ...Nedo.ClothPresets.silk, strainDamping: 0.002, dampingRate: 0.4 },
        });

        const radius = 0.018;
        let cz = -0.022;
        const cap = world.addCollider({
          type: 'capsule',
          a: [-0.30, 0.44, cz],
          b: [0.30, 0.44, cz],
          radius,
          friction: 0.2,
        });

        for (let s = 0; s < 5; s++) {
          cz += 0.025;
          cap.setTransform([0, 0.44, cz]);
          world.step(1);
        }

        const pos = await cloth.readPositions();
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.dispose();

        let behindCenterline = 0;
        let maxZ = -Infinity;
        for (let i = segs + 1; i < grid.vertexCount; i++) {
          const y = pos[i * 3 + 1]!;
          const z = pos[i * 3 + 2]!;
          if (z > maxZ) maxZ = z;
          if (y >= 0.40 && y <= 0.48 && z < cz) behindCenterline++;
        }
        return { pos: Array.from(pos), behindCenterline, maxZ, cz, radius, nan: diag.nanDetected, gpuErrors };
      };

      const cpu = await run('cpu-ref');
      const gpu = await run('webgpu');
      let maxDiff = 0;
      for (let i = 0; i < cpu.pos.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(cpu.pos[i]! - gpu.pos[i]!));
      }
      return {
        gpuErrors: gpu.gpuErrors,
        cpuNan: cpu.nan,
        gpuNan: gpu.nan,
        cpuBehind: cpu.behindCenterline,
        gpuBehind: gpu.behindCenterline,
        gpuMaxZ: gpu.maxZ,
        cz: gpu.cz,
        radius: gpu.radius,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuBehind).toBe(0);
    expect(res.gpuBehind).toBe(0);
    expect(res.gpuMaxZ).toBeGreaterThan(res.cz + res.radius * 0.5);
    expect(res.maxDiff).toBeLessThan(2e-3);
  });

  test('survives overlapping scissor-closing moving capsules (40 mm overlap) without NaN or logScale runaway', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 6,
        contact: {
          dat: true,
          datGamma: 0.85,
          selfContact: true,
          refreshMode: 'dat-exact',
          analyticSurfaceContact: true,
          bodyContactRadius: 0.008,
          bodyContactStiffness: 1000,
          clothContactRadius: 0.0025,
          clothContactStiffness: 500,
          queryRadius: 0.015,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const segs = 6;
      const grid = Nedo.createClothGrid({
        width: 0.36,
        height: 0.36,
        segmentsX: segs,
        segmentsY: segs,
        center: [0, 0.5, 0],
        orientation: 'xy',
      });
      const pinned: number[] = [];
      for (let x = 0; x <= segs; x++) pinned.push(x);

      world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        pinnedVertices: pinned,
        material: { ...Nedo.ClothPresets.silk, strainDamping: 0.0025, dampingRate: 0.4 },
      });

      const r = 0.045;
      const colL = world.addCollider({ type: 'capsule', a: [-0.25, 0.42, -0.06], b: [0.25, 0.42, -0.06], radius: r });
      const colR = world.addCollider({ type: 'capsule', a: [-0.25, 0.42, +0.06], b: [0.25, 0.42, +0.06], radius: r });

      // Sweep both capsules inward until they overlap by 40 mm (centers at z=-0.025 and z=+0.025, 2*r - 0.05 = 40mm),
      // hold briefly, then separate cleanly.
      let maxLogScale = -Infinity;
      for (let s = 0; s < 40; s++) {
        let z = 0.06;
        if (s < 12) z = 0.06 - (0.035 * (s + 1)) / 12;
        else if (s < 20) z = 0.025;
        else z = 0.025 + (0.045 * (s - 19)) / 20;
        colL.setTransform([0, 0.42, -z]);
        colR.setTransform([0, 0.42, +z]);
        world.step(1);
      }
      const diag = await world.readDiagnostics();
      for (const ls of diag.groupLogScale) {
        for (const v of ls) maxLogScale = Math.max(maxLogScale, v);
      }
      await world.device!.queue.onSubmittedWorkDone();
      world.dispose();
      return {
        gpuErrors,
        nan: diag.nanDetected,
        maxSpeed: diag.maxSpeed,
        maxLogScale,
        vtOv: diag.vtOverflow,
        eeOv: diag.eeOverflow,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nan).toBe(false);
    expect(res.maxLogScale).toBeLessThanOrEqual(2.0);
    expect(res.maxSpeed).toBeLessThan(30);
    expect(res.vtOv).toBe(0);
    expect(res.eeOv).toBe(0);
  });

  test('handles 60 overlapping colliders on one body with analyticSurfaceContact without cull overflow or CPU divergence', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const run = async (backend: 'cpu-ref' | 'webgpu') => {
        const world = await Nedo.createWorld({
          backend,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 4,
          contact: {
            dat: true,
            selfContact: false,
            analyticSurfaceContact: true,
            bodyContactRadius: 0.006,
            bodyContactStiffness: 1000,
          },
        });
        const gpuErrors: string[] = [];
        if (world.device) world.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);

        const grid = Nedo.createClothGrid({ width: 0.5, height: 0.5, segmentsX: 4, segmentsY: 4, center: [0, 0.6, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 4],
          material: Nedo.ClothPresets.cotton,
        });

        // Add 60 capsules all overlapping the cloth's broadphase AABB (> old CULL_MAX_COLS = 30!)
        for (let i = 0; i < 60; i++) {
          const x = -0.22 + (i % 10) * 0.048;
          const z = -0.22 + Math.floor(i / 10) * 0.085;
          const y = 0.56 - (i % 3) * 0.015;
          world.addCollider({
            type: 'capsule',
            a: [x - 0.02, y, z],
            b: [x + 0.02, y, z],
            radius: 0.015,
          });
        }

        world.step(8);
        const pos = await cloth.readPositions();
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.dispose();
        return {
          pos: Array.from(pos),
          nan: diag.nanDetected,
          cullOv: diag.colliderCullOverflow,
          gpuErrors,
        };
      };

      const cpu = await run('cpu-ref');
      const gpu = await run('webgpu');
      let maxDiff = 0;
      for (let i = 0; i < cpu.pos.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(cpu.pos[i]! - gpu.pos[i]!));
      }
      return {
        gpuErrors: gpu.gpuErrors,
        nan: gpu.nan,
        cullOv: gpu.cullOv,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nan).toBe(false);
    expect(res.cullOv).toBe(0);
    expect(res.maxDiff).toBeLessThan(1e-4);
  });

  test('interpolates kinematic colliders and pin targets smoothly inside 1 GPUCommandEncoder when kinematicInterpolation is true', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const run = async (useInterp: boolean) => {
        const world = await Nedo.createWorld({
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 4,
          kinematicInterpolation: useInterp,
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.006, bodyContactStiffness: 1000 },
        });
        const gpuErrors: string[] = [];
        world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

        const grid = Nedo.createClothGrid({
          width: 0.24,
          height: 0.24,
          segmentsX: 3,
          segmentsY: 3,
          center: [0, 0.5, 0],
          orientation: 'xy',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 1, 2, 3],
          material: Nedo.ClothPresets.cotton,
        });
        const sphere = world.addCollider({ type: 'sphere', center: [0, 0.45, -0.06], radius: 0.04 });

        const pinIdx = new Uint32Array([0, 1, 2, 3]);
        const pinStart = new Float32Array(12);
        for (let k = 0; k < 4; k++) {
          pinStart[k * 3] = grid.positions[k * 3]!;
          pinStart[k * 3 + 1] = grid.positions[k * 3 + 1]!;
          pinStart[k * 3 + 2] = grid.positions[k * 3 + 2]!;
        }
        const pinTarget = new Float32Array(12);

        if (useInterp) {
          for (let k = 0; k < 4; k++) {
            pinTarget[k * 3] = pinStart[k * 3]! + 0.04;
            pinTarget[k * 3 + 1] = pinStart[k * 3 + 1]!;
            pinTarget[k * 3 + 2] = pinStart[k * 3 + 2]!;
          }
          cloth.setPinTargets(pinIdx, pinTarget);
          sphere.setTransform([0, 0.45, -0.02]);
          world.step(4);
        } else {
          for (let s = 1; s <= 4; s++) {
            const u = s / 4;
            for (let k = 0; k < 4; k++) {
              pinTarget[k * 3] = pinStart[k * 3]! + 0.04 * u;
              pinTarget[k * 3 + 1] = pinStart[k * 3 + 1]!;
              pinTarget[k * 3 + 2] = pinStart[k * 3 + 2]!;
            }
            cloth.setPinTargets(pinIdx, pinTarget);
            sphere.setTransform([0, 0.45, -0.06 + 0.04 * u]);
            world.step(1);
          }
        }

        const pos = await cloth.readPositions();
        await world.device!.queue.onSubmittedWorkDone();
        world.dispose();
        return { pos: Array.from(pos), gpuErrors };
      };

      const manual = await run(false);
      const interp = await run(true);
      let maxDiff = 0;
      for (let i = 0; i < manual.pos.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(manual.pos[i]! - interp.pos[i]!));
      }
      return { gpuErrors: [...manual.gpuErrors, ...interp.gpuErrors], maxDiff };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxDiff).toBeLessThan(1e-4);
  });

  test('contains GPU NaN in one body without spatial-hash overflow storm, pair buffer bloat, or poisoning healthy bodies', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const world = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: {
          dat: true,
          selfContact: true,
          refreshMode: 'dat-exact',
          queryRadius: 0.015,
          vtPairCapacity: 4096,
          eePairCapacity: 4096,
        },
      });
      const gpuErrors: string[] = [];
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      let nanEvents = 0;
      let overflowEvents = 0;
      world.on('nanDetected', () => { nanEvents++; });
      world.on('contactOverflow', () => { overflowEvents++; });

      const gA = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 4, segmentsY: 4, center: [0, 0.5, 0] });
      const gB = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 4, segmentsY: 4, center: [1.0, 0.5, 0] });
      const bodyA = world.addCloth({
        positions: gA.positions,
        triangles: gA.triangles,
        pinnedVertices: [0, 4],
        solverGroup: 0,
        material: Nedo.ClothPresets.cotton,
      });
      const bodyB = world.addCloth({
        positions: gB.positions,
        triangles: gB.triangles,
        pinnedVertices: [0, 4],
        solverGroup: 1,
        material: Nedo.ClothPresets.cotton,
      });

      // Step cleanly once (frame 1), wait for its async monitor poll to finish, then inject a NaN pin target (frame 2)
      world.step(2);
      await world.device!.queue.onSubmittedWorkDone();
      await new Promise((r) => setTimeout(r, 30));
      bodyA.setPinTargets([0], new Float32Array([Number.NaN, Number.NaN, Number.NaN]));
      world.step(6);
      await world.device!.queue.onSubmittedWorkDone();
      // Give background async poll a tick to resolve and emit nanDetected automatically
      await new Promise((r) => setTimeout(r, 50));

      const eventsBeforeDiag = nanEvents;
      const posB = await bodyB.readPositions();
      const diag = await world.readDiagnostics();
      let bAllFinite = true;
      for (let i = 0; i < posB.length; i++) {
        if (!Number.isFinite(posB[i]!)) { bAllFinite = false; break; }
      }
      world.dispose();
      return {
        gpuErrors,
        eventsBeforeDiag,
        overflowEvents,
        bAllFinite,
        nanDetected: diag.nanDetected,
        vtOverflow: diag.vtOverflow,
        eeOverflow: diag.eeOverflow,
        vtCapacity: diag.vtCapacity,
        eeCapacity: diag.eeCapacity,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nanDetected).toBe(true);
    expect(res.eventsBeforeDiag).toBeGreaterThanOrEqual(1);
    expect(res.bAllFinite).toBe(true);
    expect(res.vtOverflow).toBe(0);
    expect(res.eeOverflow).toBe(0);
    expect(res.overflowEvents).toBe(0);
    expect(res.vtCapacity).toBe(4096);
    expect(res.eeCapacity).toBe(4096);
  });

  test('mid-motion body.reset() + { teleport: true } matches a fresh world on WebGPU under kinematicInterpolation', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const makeWorld = async () => {
        const world = await Nedo.createWorld({
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 4,
          kinematicInterpolation: true,
          contact: {
            dat: true,
            selfContact: true,
            refreshMode: 'dat-exact',
            bodyContactRadius: 0.008,
            bodyContactStiffness: 1000,
          },
        });
        const gpuErrors: string[] = [];
        world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        const grid = Nedo.createClothGrid({
          width: 0.24,
          height: 0.24,
          segmentsX: 3,
          segmentsY: 3,
          center: [0, 0.5, 0],
          orientation: 'xy',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 1, 2, 3],
          material: Nedo.ClothPresets.cotton,
        });
        const cap = world.addCollider({
          type: 'capsule',
          a: [-0.2, 0.45, -0.05],
          b: [0.2, 0.45, -0.05],
          radius: 0.03,
        });
        return { world, grid, cloth, cap, gpuErrors };
      };

      const fresh = await makeWorld();
      fresh.world.step(4);
      const freshPos = await fresh.cloth.readPositions();
      await fresh.world.device!.queue.onSubmittedWorkDone();
      fresh.world.dispose();

      const s = await makeWorld();
      const pinIdx = new Uint32Array([0, 1, 2, 3]);
      const restPins = new Float32Array(12);
      const movedPins = new Float32Array(12);
      for (let k = 0; k < 4; k++) {
        restPins[k * 3] = s.grid.positions[k * 3]!;
        restPins[k * 3 + 1] = s.grid.positions[k * 3 + 1]!;
        restPins[k * 3 + 2] = s.grid.positions[k * 3 + 2]!;
        movedPins[k * 3] = restPins[k * 3]! + 0.4;
        movedPins[k * 3 + 1] = restPins[k * 3 + 1]!;
        movedPins[k * 3 + 2] = restPins[k * 3 + 2]! + 0.3;
      }
      s.cloth.setPinTargets(pinIdx, movedPins);
      s.cap.setTransform([0, 0.45, 0.35]);
      s.world.step(8);

      // Reset without calling setPinTargets: GPU pinTargets must reset to rest positions!
      s.cloth.reset();
      s.cap.setTransform([0, 0.45, -0.05], undefined, { teleport: true });
      s.world.step(4);
      const pos1 = await s.cloth.readPositions();

      // Move again, then reset + explicit setPinTargets(..., { teleport: true })
      s.cloth.setPinTargets(pinIdx, movedPins);
      s.cap.setTransform([0, 0.45, 0.35]);
      s.world.step(8);
      s.cloth.reset(s.grid.positions);
      s.cloth.setPinTargets(pinIdx, restPins, { teleport: true });
      s.cap.setTransform([0, 0.45, -0.05], undefined, { teleport: true });
      s.world.step(4);
      const pos2 = await s.cloth.readPositions();
      await s.world.device!.queue.onSubmittedWorkDone();
      s.world.dispose();

      let maxDiff1 = 0;
      let maxDiff2 = 0;
      for (let i = 0; i < freshPos.length; i++) {
        maxDiff1 = Math.max(maxDiff1, Math.abs(freshPos[i]! - pos1[i]!));
        maxDiff2 = Math.max(maxDiff2, Math.abs(freshPos[i]! - pos2[i]!));
      }
      return { gpuErrors: [...fresh.gpuErrors, ...s.gpuErrors], maxDiff1, maxDiff2 };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxDiff1).toBeLessThan(1e-4);
    expect(res.maxDiff2).toBeLessThan(1e-4);
  });

  test('WebGPU kinematicInterpolation interpolates springs, bulk setSpringTargets, and step(count > 16) with CPU parity', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const run = async (backend: 'cpu-ref' | 'webgpu', manual: boolean) => {
        const world = await Nedo.createWorld({
          backend,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 4,
          kinematicInterpolation: !manual,
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.006, bodyContactStiffness: 1000 },
        });
        const gpuErrors: string[] = [];
        if (world.device) world.device.onuncapturederror = (e) => gpuErrors.push(e.error.message);

        const grid = Nedo.createClothGrid({
          width: 0.24,
          height: 0.24,
          segmentsX: 2,
          segmentsY: 2,
          center: [0, 0.5, 0],
          orientation: 'xy',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0],
          material: Nedo.ClothPresets.cotton,
        });
        const sp = world.addSpring({
          body: cloth,
          vertexIndex: 2,
          target: [grid.positions[6]!, grid.positions[7]!, grid.positions[8]!],
          stiffness: 600,
          damping: 2,
        });
        const sphere = world.addCollider({ type: 'sphere', center: [0, 0.45, -0.06], radius: 0.04 });

        if (!manual) {
          world.setSpringTargets([sp], new Float32Array([grid.positions[6]! + 0.08, grid.positions[7]!, grid.positions[8]! + 0.05]));
          sphere.setTransform([0, 0.45, 0.02]);
          // 20 > 16 triggers multi-encoder chunking on WebGPU; must still interpolate across all 20 substeps!
          world.step(20);
        } else {
          const tEnd = new Float32Array([grid.positions[6]! + 0.08, grid.positions[7]!, grid.positions[8]! + 0.05]);
          for (let s = 1; s <= 20; s++) {
            const u = s / 20;
            sp.setTarget([
              grid.positions[6]! + (tEnd[0]! - grid.positions[6]!) * u,
              grid.positions[7]! + (tEnd[1]! - grid.positions[7]!) * u,
              grid.positions[8]! + (tEnd[2]! - grid.positions[8]!) * u,
            ]);
            sphere.setTransform([0, 0.45, -0.06 + (0.02 - (-0.06)) * u]);
            world.step(1);
          }
        }
        const pos = await cloth.readPositions();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.dispose();
        return { pos: Array.from(pos), gpuErrors };
      };

      const cpu = await run('cpu-ref', false);
      const cpuManual = await run('cpu-ref', true);
      const gpu = await run('webgpu', false);
      const gpuManual = await run('webgpu', true);
      let maxDiffCpu = 0;
      let maxDiffCpuManual = 0;
      let maxDiffGpuManual = 0;
      for (let i = 0; i < cpu.pos.length; i++) {
        maxDiffCpu = Math.max(maxDiffCpu, Math.abs(cpu.pos[i]! - gpu.pos[i]!));
        maxDiffCpuManual = Math.max(maxDiffCpuManual, Math.abs(cpu.pos[i]! - cpuManual.pos[i]!));
        maxDiffGpuManual = Math.max(maxDiffGpuManual, Math.abs(gpuManual.pos[i]! - gpu.pos[i]!));
      }
      return {
        gpuErrors: [...gpu.gpuErrors, ...gpuManual.gpuErrors],
        maxDiffCpu,
        maxDiffCpuManual,
        maxDiffGpuManual,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxDiffCpuManual).toBe(0);
    expect(res.maxDiffGpuManual).toBe(0);
    expect(res.maxDiffCpu).toBeLessThan(5e-4);
  });

  test('WebGPU multi-sweep predict DAT, grazing/axial-slide stability, shared-group NaN guard, plane rotation & deep telemetry parity', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Multi-sweep predict DAT with selfContact dat-exact (6 m/s capsule)
      let multiSweepBehind = 0;
      {
        const world = await Nedo.createWorld({
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 6,
          contact: {
            dat: true,
            datGamma: 0.85,
            selfContact: true,
            refreshMode: 'dat-exact',
            queryRadius: 0.015,
            analyticSurfaceContact: true,
            bodyContactRadius: 0.008,
            bodyContactStiffness: 1000,
          },
        });
        world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        const segs = 4;
        const grid = Nedo.createClothGrid({ width: 0.36, height: 0.36, segmentsX: segs, segmentsY: segs, center: [0, 0.5, 0], orientation: 'xy' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 1, 2, 3, 4],
          material: { ...Nedo.ClothPresets.silk, strainDamping: 0.002, dampingRate: 0.4 },
        });
        let cz = -0.022;
        const cap = world.addCollider({ type: 'capsule', a: [-0.30, 0.44, cz], b: [0.30, 0.44, cz], radius: 0.018, friction: 0.2 });
        for (let s = 0; s < 5; s++) {
          cz += 0.025;
          cap.setTransform([0, 0.44, cz]);
          world.step(1);
        }
        const pos = await cloth.readPositions();
        for (let i = segs + 1; i < grid.vertexCount; i++) {
          const y = pos[i * 3 + 1]!;
          const z = pos[i * 3 + 2]!;
          if (y >= 0.40 && y <= 0.48 && z < cz) multiSweepBehind++;
        }
        await world.device!.queue.onSubmittedWorkDone();
        world.dispose();
      }

      // 2. Shared solverGroup NaN containment (both bodies in solverGroup 0!) + exportRender:false diag preservation
      let sharedSiblingFinite = true;
      let diagPreservedAfterNoExport = false;
      {
        const world = await Nedo.createWorld({
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 4,
          contact: { dat: true, selfContact: false },
        });
        world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
        const gA = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0] });
        const gB = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [1.0, 0.5, 0] });
        const bodyA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, pinnedVertices: [0], solverGroup: 0, material: Nedo.ClothPresets.cotton });
        const bodyB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, pinnedVertices: [0], solverGroup: 0, material: Nedo.ClothPresets.cotton });
        world.step(2);
        bodyA.setPinTargets([0], new Float32Array([Number.NaN, Number.NaN, Number.NaN]));
        world.step(2);
        const posB = await bodyB.readPositions();
        for (let i = 0; i < posB.length; i++) {
          if (!Number.isFinite(posB[i]!)) { sharedSiblingFinite = false; break; }
        }
        // Encode an extra substep with exportRender: false — prior nanDetected in diagU32 must NOT be silently wiped!
        const enc = world.device!.createCommandEncoder();
        world.encodeStep(enc, 1, { exportRender: false });
        world.device!.queue.submit([enc.finish()]);
        const diag = await world.readDiagnostics();
        diagPreservedAfterNoExport = diag.nanDetected;
        await world.device!.queue.onSubmittedWorkDone();
        world.dispose();
      }

      // 3. Deep contact bodyTelemetry parity (pen > 2*r) CPU vs GPU
      let telemetryRelErr = 0;
      {
        const runTel = async (backend: 'cpu-ref' | 'webgpu') => {
          const world = await Nedo.createWorld({
            backend,
            gravity: [0, 0, 0],
            fixedDt: 1 / 240,
            solverIterations: 1,
            contact: { dat: false, selfContact: false, bodyContactRadius: 0.008, bodyContactStiffness: 1000 },
          });
          const g = Nedo.createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0, -0.04, 0] });
          world.addCloth({ positions: g.positions, triangles: g.triangles, pinnedVertices: [0, 1, 2, 3], material: Nedo.ClothPresets.cotton });
          world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          world.step(1);
          const tel = await world.readTelemetry();
          if (world.device) await world.device.queue.onSubmittedWorkDone();
          world.dispose();
          return tel[0]!.totalContactLoad;
        };
        const cpuLoad = await runTel('cpu-ref');
        const gpuLoad = await runTel('webgpu');
        telemetryRelErr = Math.abs(cpuLoad - gpuLoad) / Math.max(1e-6, Math.abs(cpuLoad));
      }

      return { gpuErrors, multiSweepBehind, sharedSiblingFinite, diagPreservedAfterNoExport, telemetryRelErr };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.multiSweepBehind).toBe(0);
    expect(res.sharedSiblingFinite).toBe(true);
    expect(res.diagPreservedAfterNoExport).toBe(true);
    expect(res.telemetryRelErr).toBeLessThan(1e-3);
  });

  test('WebGPU tears down last deformable body cleanly in hybrid rigid world & safely defers mid-encoder buffer retirement', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. Hybrid rigid + cloth world: remove the last cloth body and keep stepping rigid body + floor collider
      let afterRemoveDiag: {
        bodyCount: number;
        vertexCount: number;
        groupGradRmsLen: number;
        groupLogScaleLen: number;
        activeVtPairs: number;
        nanDetected: boolean;
      };
      let rigidYAfterRemove = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 1000 },
        });
        const onErr = (e: Event) => gpuErrors.push(`hybrid:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0],
          material: ClothPresets.cotton,
        });
        const box = world.addRigidBody({
          position: [0, 0.35, 0],
          mass: 1.0,
          shapes: [{ type: 'box', halfExtents: [0.1, 0.1, 0.1] }],
        });

        world.step(4);
        world.removeBody(cloth);
        world.step(30);
        const diag = await world.readDiagnostics();
        const st = await box.readState();
        afterRemoveDiag = {
          bodyCount: diag.bodyCount,
          vertexCount: diag.vertexCount,
          groupGradRmsLen: diag.groupGradRms.length,
          groupLogScaleLen: diag.groupLogScale.length,
          activeVtPairs: diag.activeVtPairs,
          nanDetected: diag.nanDetected,
        };
        rigidYAfterRemove = st.position[1];
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. Mid-encoder buffer retirement stress: trigger >= 8 buffer growths (analyticColliders, springsBuf,
      //    vertexPatchOps, uploadArena) across multi-substep kinematicInterpolation and bare encodeStep()
      let stressNan = false;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 240,
          solverIterations: 3,
          kinematicInterpolation: true,
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 1000 },
        });
        const onErr = (e: Event) => gpuErrors.push(`retire:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.6, height: 0.6, segmentsX: 16, segmentsY: 16, center: [0, 1.2, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 16],
          material: ClothPresets.cotton,
        });

        // Grow analyticColliders (>16 -> 32 -> 64 -> 128) and springsBuf (>64 -> 128 -> 256 -> 512)
        // AND push >280 pin patches mid-encoder so uploadArena + storage buffers retire >= 10 buffers in 1 encoder!
        const cols = [];
        for (let i = 0; i < 18; i++) {
          cols.push(world.addCollider({ type: 'sphere', center: [i * 0.5 + 2, 0, 0], radius: 0.05 }));
        }
        const springs = [];
        for (let i = 0; i < 70; i++) {
          springs.push(world.addSpring({ body: cloth, vertexIndex: i, target: [grid.positions[i * 3], grid.positions[i * 3 + 1], grid.positions[i * 3 + 2]], stiffness: 20 }));
        }
        world.step(1);

        // Now add many more colliders & springs and call encodeStep() multiple times into ONE encoder before submitting
        const enc = world.device!.createCommandEncoder({ label: 'retire-stress' });
        for (let round = 0; round < 4; round++) {
          const addC = 20 << round;
          for (let i = 0; i < addC; i++) {
            cols.push(world.addCollider({ type: 'sphere', center: [10 + round * 2 + i * 0.1, 0, 0], radius: 0.03 }));
          }
          const addS = 70 << round;
          for (let i = 0; i < addS; i++) {
            const vi = i % cloth.vertexCount;
            springs.push(world.addSpring({ body: cloth, vertexIndex: vi, target: [grid.positions[vi * 3], grid.positions[vi * 3 + 1] + 0.01 * round, grid.positions[vi * 3 + 2]], stiffness: 10 }));
          }
          for (let v = 0; v < 280; v++) {
            cloth.pinVertex(v, [grid.positions[v * 3], grid.positions[v * 3 + 1] + 0.001 * round, grid.positions[v * 3 + 2]]);
          }
          world.encodeStep(enc, 2, { exportRender: round === 3 });
        }
        // Yield a microtask BEFORE submitting enc so any buggy premature onSubmittedWorkDone() destroy fires BEFORE submit!
        await Promise.resolve();
        await new Promise((r) => setTimeout(r, 15));
        world.device!.queue.submit([enc.finish()]);
        await world.device!.queue.onSubmittedWorkDone();
        const diag = await world.readDiagnostics();
        stressNan = diag.nanDetected;
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, afterRemoveDiag, rigidYAfterRemove, stressNan };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.afterRemoveDiag.bodyCount).toBe(0);
    expect(res.afterRemoveDiag.vertexCount).toBe(0);
    expect(res.afterRemoveDiag.groupGradRmsLen).toBe(0);
    expect(res.afterRemoveDiag.groupLogScaleLen).toBe(0);
    expect(res.afterRemoveDiag.activeVtPairs).toBe(0);
    expect(res.afterRemoveDiag.nanDetected).toBe(false);
    expect(res.rigidYAfterRemove).toBeGreaterThan(0.05);
    expect(res.rigidYAfterRemove).toBeLessThan(0.35);
    expect(res.stressNan).toBe(false);
  });

  test('WebGPU external-encoder BodyReadbackStream, live rigid-body GPU migration on topology rebuild, and bare encodeStep() ring/retirement safety', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. BodyReadbackStream.scheduleReadback(externalEncoder) with caller-submitted encoder
      let streamCompletedSeq = 0;
      let streamMinY = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 240,
          solverIterations: 3,
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`stream:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);
        const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0] });
        const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles, material: ClothPresets.cotton });
        const stream = cloth.createReadbackStream({ includeVelocities: true, includeNormals: true });

        const enc = world.device!.createCommandEncoder({ label: 'ext-stream-test' });
        world.encodeStep(enc, 4);
        const ok = stream.scheduleReadback(enc);
        if (!ok) throw new Error('scheduleReadback(enc) returned false');
        world.device!.queue.submit([enc.finish()]);
        await world.device!.queue.onSubmittedWorkDone();
        // Wait a microtask + short tick for mapAsync to settle
        await new Promise((r) => setTimeout(r, 30));
        streamCompletedSeq = stream.completedSequence;
        const pos = new Float32Array(cloth.vertexCount * 3);
        stream.consumeLatest(pos);
        streamMinY = pos[1];
        stream.dispose();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. WebGPU rigid body live GPU migration across synchronous step() -> addJoint / joint.setEnabled / addAttachment / addRigidBody
      let rigidBeforeY = 0;
      let rigidAfterY = 0;
      let rigidAfterVy = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`rigmig:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const rbA = world.addRigidBody({ position: [0, 2.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
        const rbB = world.addRigidBody({ position: [1.0, 2.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
        const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [2.0, 2.0, 0] });
        const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 1], material: ClothPresets.cotton });

        // Step synchronously WITHOUT waiting for the async readback ring, then immediately trigger rigidTopologyDirty!
        world.step(40);
        const before = await rbA.readState();
        rigidBeforeY = before.position[1];

        // Trigger multiple rigidTopologyDirty paths WITHOUT waiting
        const j = world.addJoint({ type: 'distance', parent: rbA, child: rbB, limitLower: 0, limitUpper: 5, linearStiffness: 50 });
        j.setEnabled(false);
        const att = world.addAttachment({ body: rbB, deformable: cloth, vertexIndex: 2, stiffness: 10, enabled: false });
        att.setStiffness(20);
        world.addRigidBody({ position: [-2.0, 2.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });

        world.step(1);
        const after = await rbA.readState();
        rigidAfterY = after.position[1];
        rigidAfterVy = after.linearVelocity[1];
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 3. Bare world.encodeStep(enc) loop with rigid body + collider growth does NOT wedge rigid readback ring
      let ringPosYAfterStep = 2.0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 120,
          solverIterations: 3,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`encstep:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);
        const rb = world.addRigidBody({ position: [0, 2.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });

        for (let f = 0; f < 25; f++) {
          const enc = world.device!.createCommandEncoder({ label: `bare-${f}` });
          world.encodeStep(enc, 1);
          world.device!.queue.submit([enc.finish()]);
        }
        // After bare encodeStep loop, a normal world.step(1) must STILL update the non-blocking rigid ring!
        world.step(1);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 30));
        ringPosYAfterStep = rb.getPosition()[1];
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, streamCompletedSeq, streamMinY, rigidBeforeY, rigidAfterY, rigidAfterVy, ringPosYAfterStep };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.streamCompletedSeq).toBe(1);
    expect(res.streamMinY).toBeLessThan(1.0);
    expect(res.rigidBeforeY).toBeLessThan(1.55);
    expect(res.rigidAfterY).toBeLessThan(res.rigidBeforeY);
    expect(res.rigidAfterVy).toBeLessThan(-2.5);
    expect(res.ringPosYAfterStep).toBeLessThan(1.85);
  });

  test('WebGPU RigidBody partial setTransform/setVelocity preserves live spin, syncs readState(), and migrates revolute anglePrev', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. Partial setTransform(pos) & setVelocity(linVel) preserve live rotation/angVel AND sync readState()
      let rotKeptDot = 0;
      let angVelKeptZ = 0;
      let readStatePosX = 0;
      let readStateVelX = 0;
      let dirtyPosY = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`partial:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const rb = world.addRigidBody({
          position: [0, 4.0, 0],
          angularVelocity: [0, 0, 8.0],
          mass: 1.0,
          shapes: [{ type: 'box', halfExtents: [0.2, 0.1, 0.1] }],
        });
        const rb2 = world.addRigidBody({
          position: [2, 4.0, 0],
          mass: 1.0,
          shapes: [{ type: 'sphere', radius: 0.1 }],
        });

        // Step 25 times -> rotates significantly (~1.6 rad) and falls below y=3.8
        world.step(25);
        await world.device!.queue.onSubmittedWorkDone();
        const before = await rb.readState();

        // Partial setTransform omitting rotation & partial setVelocity omitting angularVelocity
        rb.setTransform([5.0, 2.0, 0]);
        rb.setVelocity([1.5, 0, 0]);
        // readState() BEFORE stepping must immediately reflect [5, 2, 0] and [1.5, 0, 0] while preserving live rot & angVel!
        const immediate = await rb.readState();
        readStatePosX = immediate.position[0];
        readStateVelX = immediate.linearVelocity[0];
        rotKeptDot = Math.abs(
          before.rotation[0] * immediate.rotation[0] +
            before.rotation[1] * immediate.rotation[1] +
            before.rotation[2] * immediate.rotation[2] +
            before.rotation[3] * immediate.rotation[3],
        );
        angVelKeptZ = immediate.angularVelocity[2];

        // Trigger addJoint -> must snapshot live rigid positions so getPosition() does NOT flash back to y = 4.0!
        world.addJoint({ type: 'distance', parent: rb, child: rb2, limitLower: 0, limitUpper: 10, linearStiffness: 10 });
        dirtyPosY = rb.getPosition()[1];

        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. Revolute joint unwrapped anglePrev (> pi) migrates across addRigidBody on WebGPU without 2pi jump
      let angVelSpike = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, 0, 0],
          fixedDt: 1 / 240,
          rigid: { iterations: 10 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`rev:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const link = world.addRigidBody({
          position: [0, 0, 0],
          mass: 1.0,
          shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.05] }],
        });
        const joint = world.addJoint({
          type: 'revolute',
          parent: null,
          child: link,
          axis: [0, 0, 1],
          linearStiffness: 1e5,
          angularStiffness: 1e5,
          driveStiffness: 500,
          driveDamping: 40,
          targetPosition: 0,
        });
        for (let s = 0; s < 200; s++) {
          joint.setTargetPosition((4.2 * (s + 1)) / 200);
          world.step(1);
        }
        const beforeSt = await link.readState();
        // Trigger rigid topology rebuild
        world.addRigidBody({ position: [5, 0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
        world.step(5);
        const afterSt = await link.readState();
        angVelSpike = Math.abs(afterSt.angularVelocity[2] - beforeSt.angularVelocity[2]);

        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, rotKeptDot, angVelKeptZ, readStatePosX, readStateVelX, dirtyPosY, angVelSpike };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.readStatePosX).toBeCloseTo(5.0, 4);
    expect(res.readStateVelX).toBeCloseTo(1.5, 4);
    expect(res.rotKeptDot).toBeGreaterThan(0.999);
    expect(res.angVelKeptZ).toBeGreaterThan(6.0);
    expect(res.dirtyPosY).toBeCloseTo(2.0, 4);
    expect(res.angVelSpike).toBeLessThan(8.0);
  });

  test('WebGPU RigidBody.reset() resets revolute anglePrev & BodyReadbackStream streams live positions even when renderExport: false', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. RigidBody.reset() resets unwrapped anglePrev on attached revolute joints (no phantom 2pi launch)
      let angVelAfterReset = 999;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, 0, 0],
          fixedDt: 1 / 240,
          rigid: { iterations: 10 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`rstrev:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const rotor = world.addRigidBody({
          position: [0, 0, 0],
          mass: 1.0,
          shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.05] }],
        });
        const joint = world.addJoint({
          type: 'revolute',
          parent: null,
          child: rotor,
          axis: [0, 0, 1],
          linearStiffness: 1e5,
          angularStiffness: 1e5,
          driveStiffness: 500,
          driveDamping: 40,
          targetPosition: 0,
        });
        for (let s = 0; s < 300; s++) {
          joint.setTargetPosition((6.8 * (s + 1)) / 300);
          world.step(1);
        }
        joint.setTargetPosition(0);
        rotor.reset();
        world.step(10);
        const st = await rotor.readState();
        angVelAfterReset = Math.abs(st.angularVelocity[2]);
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. BodyReadbackStream on a body with renderExport: false must stream live stepped positions (not frozen t=0!)
      let streamY = 2.0;
      let readPosY = 2.0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 240,
          solverIterations: 3,
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`rexport:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 2.0, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          renderExport: false,
          material: ClothPresets.cotton,
        });
        const stream = cloth.createReadbackStream();
        world.step(40);
        stream.scheduleReadback();
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 30));
        const out = new Float32Array(cloth.vertexCount * 3);
        stream.consumeLatest(out);
        streamY = out[1];
        const exact = await cloth.readPositions();
        readPosY = exact[1];
        stream.dispose();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, angVelAfterReset, streamY, readPosY };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.angVelAfterReset).toBeLessThan(0.1);
    expect(res.readPosY).toBeLessThan(1.9);
    expect(Math.abs(res.streamY - res.readPosY)).toBeLessThan(1e-4);
  });

  test('WebGPU AsyncReadbackBridge streams live positions even when renderExport: false and disposes pending slots safely', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const { createWebGLReadbackBridge } = window.__nedoHarness.NedoWebGL;
      const gpuErrors: string[] = [];

      const world = await createWorld({
        backend: 'webgpu',
        fixedDt: 1 / 240,
        solverIterations: 3,
        contact: { dat: false, selfContact: false },
      });
      const onErr = (e: Event) => gpuErrors.push(`webglbridge:${(e as GPUUncapturedErrorEvent).error.message}`);
      world.device?.addEventListener('uncapturederror', onErr);

      const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 2.0, 0] });
      const cloth = world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        renderExport: false,
        material: ClothPresets.cotton,
      });

      const bridge = createWebGLReadbackBridge({ world, body: cloth, includeNormals: true });
      world.step(40);
      bridge.scheduleReadback();
      await world.device!.queue.onSubmittedWorkDone();
      await new Promise((r) => setTimeout(r, 30));

      const outPos = new Float32Array(cloth.vertexCount * 3);
      const got = bridge.consumeLatest(outPos);
      const exact = await cloth.readPositions();

      // Now kick off another readback and immediately dispose while pending -> must produce zero WebGPU errors
      world.step(4);
      bridge.scheduleReadback();
      bridge.dispose();
      await world.device!.queue.onSubmittedWorkDone();
      await new Promise((r) => setTimeout(r, 20));

      world.device?.removeEventListener('uncapturederror', onErr);
      world.dispose();
      return { gpuErrors, got, bridgeY: outPos[1], exactY: exact[1] };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.got).toBe(true);
    expect(res.exactY).toBeLessThan(1.9);
    expect(Math.abs(res.bridgeY - res.exactY)).toBeLessThan(1e-4);
  });

  test('WebGPU rest-exclusion filters stay immutable across readPositions()+addCloth() and stay body-scoped for SoftBodyDescriptor.restExclusionRadius', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, createTetBox, ClothPresets, SoftBodyPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. clothB falls onto clothA -> readPositions() -> addCloth(clothC) triggers rebuild; clothB must NOT tunnel through clothA!
      let minClothB = -999;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 6,
          contact: {
            dat: true,
            selfContact: true,
            queryRadius: 0.015,
            restExclusionRadius: 0.03,
            clothContactStiffness: 2000,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`restimm:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const gA = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 4, segmentsY: 4, center: [0, 0.2, 0] });
        const allPinnedA = Array.from({ length: gA.vertexCount }, (_, i) => i);
        world.addCloth({
          positions: gA.positions,
          triangles: gA.triangles,
          pinnedVertices: allPinnedA,
          material: ClothPresets.cotton,
        });
        const gB = createClothGrid({ width: 0.14, height: 0.14, segmentsX: 2, segmentsY: 2, center: [0, 0.26, 0] });
        const clothB = world.addCloth({
          positions: gB.positions,
          triangles: gB.triangles,
          material: ClothPresets.cotton,
        });
        world.step(50);
        await clothB.readPositions();

        const gC = createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [2.0, 0.2, 0] });
        world.addCloth({
          positions: gC.positions,
          triangles: gC.triangles,
          pinnedVertices: [0, 1, 2, 3],
          material: ClothPresets.cotton,
        });

        world.step(40);
        const posB = await clothB.readPositions();
        minClothB = Infinity;
        for (let i = 0; i < clothB.vertexCount; i++) {
          if (posB[i * 3 + 1]! < minClothB) minClothB = posB[i * 3 + 1]!;
        }
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. SoftBody with large per-body restExclusionRadius must NOT disable contact with a nearby cloth!
      let clothMinYOverSoft = -999;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          solverIterations: 6,
          contact: {
            dat: true,
            selfContact: true,
            queryRadius: 0.015,
            restExclusionRadius: 0.0,
            clothContactStiffness: 2000,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`softrest:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const box = createTetBox({ size: [0.3, 0.1, 0.3], cells: [2, 1, 2], center: [0, 0.05, 0] });
        const allPinnedBox = Array.from({ length: box.vertexCount }, (_, i) => i);
        world.addSoftBody({
          positions: box.positions,
          tetrahedra: box.tetrahedra,
          pinnedVertices: allPinnedBox,
          restExclusionRadius: 0.5,
          material: SoftBodyPresets.rubber,
        });
        const clothGrid = createClothGrid({ width: 0.14, height: 0.14, segmentsX: 2, segmentsY: 2, center: [0, 0.125, 0] });
        const cloth = world.addCloth({
          positions: clothGrid.positions,
          triangles: clothGrid.triangles,
          material: ClothPresets.cotton,
        });

        world.step(55);
        const pos = await cloth.readPositions();
        clothMinYOverSoft = Infinity;
        for (let i = 0; i < cloth.vertexCount; i++) {
          if (pos[i * 3 + 1]! < clothMinYOverSoft) clothMinYOverSoft = pos[i * 3 + 1]!;
        }
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, minClothB, clothMinYOverSoft };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.minClothB).toBeGreaterThan(0.185);
    expect(res.clothMinYOverSoft).toBeGreaterThan(0.085);
  });

  test('WebGPU external-encoder AsyncReadbackBridge/ThreeSyncGroup fallback, mid-encoder stitch filters, dirty-topology export flush, and rigid-collider masks', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const { createWebGLReadbackBridge } = window.__nedoHarness.NedoWebGL;
      const { createThreeBinding, createThreeSyncGroup } = window.__nedoHarness.NedoThree;
      const THREE = window.__nedoHarness.THREE;
      const gpuErrors: string[] = [];

      // 1. AsyncReadbackBridge(externalEncoder) + ThreeSyncGroup.sync(externalEncoder) fallback: ZERO nested queue.submit!
      let bridgeSeq = 0;
      let bridgeY = 2.0;
      let syncFallbackSubmits = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 240,
          solverIterations: 3,
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`extbridge:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 2.0, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          renderExport: false,
          material: ClothPresets.cotton,
        });
        const bridge = createWebGLReadbackBridge({ world, body: cloth, includeNormals: true });
        world.step(1); // build initial topology before testing single-encoder hot path

        // Spy on queue.submit while encoding step + bridge.scheduleReadback(enc)
        const dev = world.device!;
        const origSubmit = dev.queue.submit.bind(dev.queue);
        let nestedSubmits = 0;
        dev.queue.submit = ((cmds: Iterable<GPUCommandBuffer>) => {
          nestedSubmits++;
          return origSubmit(cmds);
        }) as typeof dev.queue.submit;

        const enc = dev.createCommandEncoder({ label: 'ext-bridge-test' });
        world.encodeStep(enc, 12);
        const ok = bridge.scheduleReadback(enc);
        if (!ok) throw new Error('AsyncReadbackBridge.scheduleReadback(enc) returned false');
        if (nestedSubmits !== 0) throw new Error(`Expected 0 nested submits, got ${nestedSubmits}`);
        origSubmit([enc.finish()]);
        dev.queue.submit = origSubmit;

        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 30));
        bridgeSeq = bridge.getStats().completedSeqId;
        const pos = new Float32Array(cloth.vertexCount * 3);
        bridge.consumeLatest(pos);
        bridgeY = pos[1];
        bridge.dispose();

        // Also verify ThreeSyncGroup.sync(externalEncoder) fallback does NOT call queue.submit while enc is open
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(grid.positions), 3));
        geom.setIndex(Array.from(grid.triangles));
        geom.computeVertexNormals();
        const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
        // Fake WebGPU renderer whose backend.get returns null -> forces fallback inside prepareDirectSync(enc)
        const fakeGpuRenderer = {
          domElement: document.createElement('canvas'),
          isWebGPURenderer: true,
          backend: {
            device: world.device!,
            isWebGPUBackend: true,
            get: () => undefined,
          },
        };
        const binding = createThreeBinding({ renderer: fakeGpuRenderer, world, body: cloth, mesh });
        const syncGroup = createThreeSyncGroup({ renderer: fakeGpuRenderer, world, bindings: [binding] });

        dev.queue.submit = ((cmds: Iterable<GPUCommandBuffer>) => {
          syncFallbackSubmits++;
          return origSubmit(cmds);
        }) as typeof dev.queue.submit;

        const enc2 = world.device!.createCommandEncoder({ label: 'ext-sync-fallback' });
        world.encodeStep(enc2, 4);
        syncGroup.sync(enc2);
        // Must have performed ZERO nested submits prior to caller submitting enc2!
        const submitsBeforeCaller = syncFallbackSubmits;
        origSubmit([enc2.finish()]);
        world.device!.queue.submit = origSubmit;
        syncFallbackSubmits = submitsBeforeCaller;

        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 30));
        syncGroup.dispose();
        binding.dispose();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. Mid-encoder stitch filter rebuilds (>= 2 rebuilds = 8 buffers retired in one unsubmitted encoder) + dirty-topology flush guard
      let stitchClean = false;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 240,
          solverIterations: 3,
          contact: { dat: true, selfContact: true, filterRings: 1 },
        });
        const onErr = (e: Event) => gpuErrors.push(`stitch:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const gA = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0] });
        const gB = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0.3, 1.0, 0] });
        const clothA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, pinnedVertices: [0], renderExport: false, material: ClothPresets.cotton });
        const clothB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, pinnedVertices: [0], material: ClothPresets.cotton });
        world.step(2);

        const enc = world.device!.createCommandEncoder({ label: 'mid-enc-stitch' });
        world.encodeStep(enc, 1);
        world.addStitch({ bodyA: clothA, vertexA: 1, bodyB: clothB, edgeVertexB0: 0, edgeVertexB1: 1, stiffness: 100 });
        world.encodeStep(enc, 1);
        world.addStitch({ bodyA: clothA, vertexA: 2, bodyB: clothB, edgeVertexB0: 1, edgeVertexB1: 2, stiffness: 100 });
        world.encodeStep(enc, 1);
        world.addStitch({ bodyA: clothA, vertexA: 3, bodyB: clothB, edgeVertexB0: 2, edgeVertexB1: 3, stiffness: 100 });
        world.encodeStep(enc, 1);
        // Yield before submit so any premature onSubmittedWorkDone() destroy would trigger a validation error
        await new Promise((r) => setTimeout(r, 15));
        world.device!.queue.submit([enc.finish()]);
        await world.device!.queue.onSubmittedWorkDone();

        // Bug 3: Add clothC + stitch between clothA & clothC (topologyDirty = true), then call setRenderExportEnabled(true) BEFORE step()
        const gC = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 4, segmentsY: 4, center: [0.6, 1.0, 0] });
        const clothC = world.addCloth({ positions: gC.positions, triangles: gC.triangles, pinnedVertices: [0], material: ClothPresets.cotton });
        world.addStitch({ bodyA: clothA, vertexA: 4, bodyB: clothC, edgeVertexB0: 20, edgeVertexB1: 21, stiffness: 100 });
        clothA.setRenderExportEnabled(true);
        const s = clothA.createReadbackStream();
        world.step(2);
        await world.device!.queue.onSubmittedWorkDone();
        s.dispose();
        stitchClean = true;
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 3. Bug 4: Rigid body vs analytic plane & sphere collisionGroup/collisionMask on WebGPU
      let rigidPlaneY = 999;
      let rigidMaskedSphereY = 999;
      let rigidMatchSphereY = -999;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`rigmask:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, collisionGroup: 0x0002, collisionMask: 0x0002 });
        world.addCollider({ type: 'sphere', center: [2.0, 0.0, 0], radius: 0.25, collisionGroup: 0x0002, collisionMask: 0x0002 });
        world.addCollider({ type: 'sphere', center: [-2.0, 0.0, 0], radius: 0.25, collisionGroup: 0x0001, collisionMask: 0x0001 });

        const rbPlane = world.addRigidBody({ position: [0, 0.2, 0], mass: 1.0, collisionGroup: 0x0001, collisionMask: 0x0001, shapes: [{ type: 'sphere', radius: 0.1 }] });
        const rbMasked = world.addRigidBody({ position: [2.0, 0.35, 0], mass: 1.0, collisionGroup: 0x0001, collisionMask: 0x0001, shapes: [{ type: 'sphere', radius: 0.1 }] });
        const rbMatch = world.addRigidBody({ position: [-2.0, 0.35, 0], mass: 1.0, collisionGroup: 0x0001, collisionMask: 0x0001, shapes: [{ type: 'sphere', radius: 0.1 }] });

        world.step(40);
        rigidPlaneY = (await rbPlane.readState()).position[1];
        rigidMaskedSphereY = (await rbMasked.readState()).position[1];
        rigidMatchSphereY = (await rbMatch.readState()).position[1];
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, bridgeSeq, bridgeY, syncFallbackSubmits, stitchClean, rigidPlaneY, rigidMaskedSphereY, rigidMatchSphereY };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.bridgeSeq).toBe(1);
    expect(res.bridgeY).toBeLessThan(2.0);
    expect(res.syncFallbackSubmits).toBe(0);
    expect(res.stitchClean).toBe(true);
    expect(res.rigidPlaneY).toBeLessThan(-0.15);
    expect(res.rigidMaskedSphereY).toBeLessThan(0.0);
    expect(res.rigidMatchSphereY).toBeGreaterThan(0.28);
  });

  test('WebGPU deformable-rigid collisionGroup/Mask, rigid-hit sleep wake, and createWorld({ weights }) modelKind guard', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const { LOCAL_DEFORMABLE_WEIGHTS_FP16_URL, RIGID_WEIGHTS_FP16_URL } = window.__nedoHarness.NedoWeights;
      const gpuErrors: string[] = [];

      // 1. createWorld({ weights }) rejects deformable-local and rigid checkpoints
      let rejectedLocal = false;
      let rejectedRigid = false;
      try {
        await createWorld({ weights: LOCAL_DEFORMABLE_WEIGHTS_FP16_URL });
      } catch (e) {
        rejectedLocal = /deformable-v1|modelKind|ConfigValidationError/i.test(String(e));
      }
      try {
        await createWorld({ weights: RIGID_WEIGHTS_FP16_URL });
      } catch (e) {
        rejectedRigid = /deformable-v1|modelKind|ConfigValidationError/i.test(String(e));
      }

      // 2. Deformable <-> Rigid collisionGroup/collisionMask on WebGPU
      const runMask = async (rigidLayer: number) => {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
        });
        const onErr = (e: Event) => gpuErrors.push(`defmask:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.6, height: 0.6, segmentsX: 2, segmentsY: 2, center: [0, 0.3, 0], orientation: 'xz' });
        const allPinned = Array.from({ length: grid.vertexCount }, (_, i) => i);
        world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: allPinned,
          collisionGroup: 0x0001,
          collisionMask: 0x0001,
          material: ClothPresets.cotton,
        });
        const sphere = world.addRigidBody({
          position: [0, 0.43, 0],
          mass: 1.0,
          collisionGroup: rigidLayer,
          collisionMask: rigidLayer,
          shapes: [{ type: 'sphere', radius: 0.1 }],
        });
        world.step(35);
        const st = await sphere.readState();
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return st.position[1];
      };
      const yDisjoint = await runMask(0x0002);
      const yMatching = await runMask(0x0001);

      // 3. Sleeping deformable wakes on WebGPU when struck by dynamic RigidBody
      let sleptBeforeHit = false;
      let centerYAfterHit = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, 0, 0],
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false, bodyContactRadius: 0.02, bodyContactStiffness: 4000 },
          sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.05 },
        });
        const onErr = (e: Event) => gpuErrors.push(`rigwake:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 0.0, 0], orientation: 'xz' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 2, 6, 8],
          material: { ...ClothPresets.cotton, dampingRate: 5.0 },
        });
        const ball = world.addRigidBody({
          position: [0, 0.45, 0],
          mass: 1.0,
          shapes: [{ type: 'sphere', radius: 0.1 }],
        });
        const att = world.addAttachment({ body: ball, deformable: cloth, vertexIndex: 4, stiffness: 500, enabled: false });

        // Step in chunks and yield so async GPU sleep poll settles
        for (let c = 0; c < 4; c++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 20));
        }
        sleptBeforeHit = cloth.isSleeping;

        // Launch rigid ball straight downward into sleeping cloth
        ball.setVelocity([0, -2.5, 0]);
        for (let c = 0; c < 3; c++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 15));
        }
        const pos = await cloth.readPositions();
        centerYAfterHit = pos[4 * 3 + 1];
        att.dispose();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, rejectedLocal, rejectedRigid, yDisjoint, yMatching, sleptBeforeHit, centerYAfterHit };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.rejectedLocal).toBe(true);
    expect(res.rejectedRigid).toBe(true);
    expect(res.yDisjoint).toBeLessThan(0.10);
    expect(res.yMatching).toBeGreaterThan(0.32);
    expect(res.sleptBeforeHit).toBe(true);
    expect(res.centerYAfterHit).toBeLessThan(-0.02);
  });

  test('WebGPU refreshes shapeWorld when solverIterations > rigid.iterations, wakes sleepers on removeRigidBody(), and preserves live getPosition() on addRigidBody()', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. solverIterations (8) > rigid.iterations (1): WebGPU vs CPU parity on dynamic rigid + cloth contact
      const runAsym = async (backend: 'cpu-ref' | 'webgpu') => {
        const world = await createWorld({
          backend,
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          solverIterations: 8,
          rigid: { iterations: 1 },
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 3000 },
        });
        const onErr = (e: Event) => gpuErrors.push(`asym:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 0.3, 0], orientation: 'xz' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 2, 6, 8],
          material: ClothPresets.cotton,
        });
        const ball = world.addRigidBody({
          position: [0, 0.42, 0],
          linearVelocity: [0, -1.0, 0],
          mass: 1.0,
          shapes: [{ type: 'sphere', radius: 0.1 }],
        });
        world.step(1);
        const pos1 = await cloth.readPositions();
        const st1 = await ball.readState();
        world.step(1);
        const pos2 = await cloth.readPositions();
        const st2 = await ball.readState();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { pos1: Array.from(pos1), ballY1: st1.position[1], pos2: Array.from(pos2), ballY2: st2.position[1] };
      };
      const cpuAsym = await runAsym('cpu-ref');
      const gpuAsym = await runAsym('webgpu');
      let maxAsymDiff1 = 0;
      let maxAsymDiff2 = 0;
      for (let i = 0; i < cpuAsym.pos1.length; i++) {
        maxAsymDiff1 = Math.max(maxAsymDiff1, Math.abs(cpuAsym.pos1[i]! - gpuAsym.pos1[i]!));
        maxAsymDiff2 = Math.max(maxAsymDiff2, Math.abs(cpuAsym.pos2[i]! - gpuAsym.pos2[i]!));
      }
      const ballDiff1 = Math.abs(cpuAsym.ballY1 - gpuAsym.ballY1);
      const ballDiff2 = Math.abs(cpuAsym.ballY2 - gpuAsym.ballY2);

      // 2. WebGPU addRigidBody() snapshots live poses immediately so getPosition() never flashes back to spawn
      let liveYBeforeAdd = 5.0;
      let yImmediatelyAfterAdd = 5.0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          rigid: { iterations: 8 },
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`addrb:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);
        const rb1 = world.addRigidBody({ position: [0, 5.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
        world.step(40);
        await world.device!.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 30));
        liveYBeforeAdd = rb1.getPosition()[1];

        world.addRigidBody({ position: [2, 5.0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
        yImmediatelyAfterAdd = rb1.getPosition()[1];
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 3. WebGPU removeRigidBody() wakes sleeping cloth resting on removed rigid platform
      let sleptOnPlatform = false;
      let yAfterRemove = 0.06;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
          sleeping: { enabled: true, speedThreshold: 0.2, quietTime: 0.05 },
        });
        const onErr = (e: Event) => gpuErrors.push(`rmrb:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);
        const platform = world.addRigidBody({ position: [0, 0.0, 0], mass: 0, shapes: [{ type: 'box', halfExtents: [0.5, 0.05, 0.5] }] });
        const grid = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.06, 0], orientation: 'xz' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: { ...ClothPresets.cotton, dampingRate: 12.0 },
        });
        for (let c = 0; c < 4; c++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 20));
        }
        sleptOnPlatform = cloth.isSleeping;
        world.removeRigidBody(platform);
        world.step(30);
        const pos = await cloth.readPositions();
        yAfterRemove = pos[1];
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, maxAsymDiff1, maxAsymDiff2, ballDiff1, ballDiff2, liveYBeforeAdd, yImmediatelyAfterAdd, sleptOnPlatform, yAfterRemove };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxAsymDiff1, `step1 ballDiff=${res.ballDiff1}`).toBeLessThan(1e-5);
    expect(res.maxAsymDiff2, `step2 ballDiff=${res.ballDiff2}`).toBeLessThan(2e-4);
    expect(res.ballDiff2).toBeLessThan(1e-5);
    expect(res.liveYBeforeAdd).toBeLessThan(4.6);
    expect(res.yImmediatelyAfterAdd).toBeCloseTo(res.liveYBeforeAdd, 5);
    expect(res.sleptOnPlatform).toBe(true);
    expect(res.yAfterRemove).toBeLessThan(-0.05);
  });

  test('WebGPU stays asleep on stationary RigidBody without thrashing, wakes on support-loss velocity, and syncGroup.sync() handles dirty deformable topology with zero GPU errors', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const { createThreeBinding, createThreeSyncGroup, getWebGPUDevice } = window.__nedoHarness.NedoThree;
      const THREE = window.__nedoHarness.THREE;
      const THREE_GPU = window.__nedoHarness.THREE_GPU;
      const gpuErrors: string[] = [];

      // 1. Stationary RigidBody must NOT thrash sleep/wake across repeated poll cycles; moving away wakes sleeper
      const sleepHistory: boolean[] = [];
      let yAfterDrop = 0.06;
      {
        const world = await createWorld({
          backend: 'webgpu',
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 120,
          solverIterations: 4,
          rigid: { iterations: 8 },
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
          sleeping: { enabled: true, speedThreshold: 0.2, quietTime: 0.05 },
        });
        const onErr = (e: Event) => gpuErrors.push(`sleepthrash:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const platform = world.addRigidBody({
          position: [0, 0.0, 0],
          mass: 0,
          shapes: [{ type: 'box', halfExtents: [0.5, 0.05, 0.5] }],
        });
        const grid = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.06, 0], orientation: 'xz' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: { ...ClothPresets.cotton, dampingRate: 12.0 },
        });

        // Settle until asleep
        for (let c = 0; c < 4; c++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 20));
        }
        // Step 4 more poll cycles with identical stationary platform -> MUST remain asleep on EVERY single poll!
        for (let c = 0; c < 4; c++) {
          platform.setTransform([0, 0.0, 0]);
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 20));
          sleepHistory.push(cloth.isSleeping);
        }

        // Now move platform away downward -> must wake and fall
        platform.setTransform([0, -5.0, 0]);
        world.step(25);
        yAfterDrop = (await cloth.readPositions())[1];
        await world.device!.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. ThreeSyncGroup.sync() with skinned + unskinned bindings while world.topologyDirty === true -> ZERO GPU validation errors!
      {
        const renderer = new THREE_GPU.WebGPURenderer({ antialias: false });
        renderer.setSize(64, 64);
        await renderer.init();
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
        camera.position.set(0, 1, 3);

        const world = await createWorld({
          device: getWebGPUDevice(renderer)!,
          fixedDt: 1 / 120,
          solverIterations: 3,
          contact: { dat: false, selfContact: false },
        });
        const onErr = (e: Event) => gpuErrors.push(`dirtysync:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const gA = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [-0.5, 1.0, 0] });
        const gB = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0.5, 1.0, 0] });
        const clothA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, pinnedVertices: [0], material: ClothPresets.cotton });
        const clothB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, pinnedVertices: [0], material: ClothPresets.cotton });

        const makeMesh = (g: typeof gA) => {
          const geom = new THREE.BufferGeometry();
          geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(g.positions), 3));
          geom.setIndex(Array.from(g.triangles));
          geom.computeVertexNormals();
          const m = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
          scene.add(m);
          return m;
        };
        const meshA = makeMesh(gA);
        const meshB = makeMesh(gB);
        await renderer.compileAsync(scene, camera);
        renderer.render(scene, camera);

        const r2s = new Uint32Array(gA.vertexCount);
        for (let i = 0; i < gA.vertexCount; i++) r2s[i] = i;
        const bindA = createThreeBinding({ renderer, world, body: clothA, mesh: meshA, renderToSim: r2s });
        const bindB = createThreeBinding({ renderer, world, body: clothB, mesh: meshB });
        const group = createThreeSyncGroup({ renderer, world, bindings: [bindA, bindB] });

        // Step once to build skinRes against old topology
        group.stepAndSync(2);
        await world.device!.queue.onSubmittedWorkDone();

        // Mutate deformable topology (sets topologyDirty = true) and immediately call sync() BEFORE next step()!
        const gC = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [2.0, 1.0, 0] });
        world.addCloth({ positions: gC.positions, triangles: gC.triangles, pinnedVertices: [0], material: ClothPresets.cotton });
        group.sync();
        await world.device!.queue.onSubmittedWorkDone();

        group.dispose();
        bindA.dispose();
        bindB.dispose();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        renderer.dispose();
      }

      return { gpuErrors, sleepHistory, yAfterDrop };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.sleepHistory).toEqual([true, true, true, true]);
    expect(res.yAfterDrop).toBeLessThan(0.0);
  });

  test('WebGPU post-solve rigid wake: dynamic resting rigid under gravity init does not false-wake, and dynamic rigid attachment wakes sleeping cloth', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      // 1. Resting DYNAMIC RigidBody on a floor plane under initialization: 'gravity' must NOT false-wake
      //    a sleeping cloth resting on top of it (speculative rigid_predict drops by g*dt^2 > 1e-5 m before solve!).
      const dynSleepHistory: boolean[] = [];
      let dynClothDroppedY = 0;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 60,
          gravity: [0, -9.81, 0],
          solverIterations: 6,
          initialization: 'gravity',
          sleeping: { enabled: true, speedThreshold: 0.15, quietTime: 0.08 },
          contact: { dat: false, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
          rigid: { iterations: 10 },
        });
        const onErr = (e: Event) => gpuErrors.push(`dyn-rest:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const pedestal = world.addRigidBody({
          kinematic: false,
          mass: 5.0,
          position: [0, 0.25, 0],
          shapes: [{ type: 'box', halfExtents: [0.5, 0.25, 0.5] }],
          angularDamping: 5.0,
        });
        const grid = createClothGrid({
          width: 0.25,
          height: 0.25,
          segmentsX: 2,
          segmentsY: 2,
          center: [0, 0.51, 0],
          orientation: 'xz',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: { ...ClothPresets.cotton, dampingRate: 12.0 },
        });

        // Let dynamic pedestal + cloth settle and put cloth to sleep
        for (let k = 0; k < 6; k++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 15));
        }

        // Verify cloth stays asleep across 4 consecutive poll windows despite gravity initialization
        for (let k = 0; k < 4; k++) {
          world.step(12);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 15));
          dynSleepHistory.push(cloth.isSleeping);
        }

        // Now dynamically shove the pedestal sideways -> cloth must wake and move/fall!
        pedestal.setVelocity([6.0, 0, 0]);
        world.step(20);
        await world.device!.queue.onSubmittedWorkDone();
        const posAfter = await cloth.readPositions();
        let sumY = 0;
        for (let i = 0; i < cloth.vertexCount; i++) sumY += posAfter[i * 3 + 1];
        dynClothDroppedY = sumY / cloth.vertexCount;

        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      // 2. Cloth tethered via world.addAttachment() to a stationary dynamic RigidBody (shapes: []) sleeps cleanly,
      //    then wakes immediately and follows when anchor.setVelocity([2.0, 0, 0]) moves the rigid body dynamically!
      let attSlept = false;
      let attXBefore = 0;
      let attXAfter = 0;
      let attWokeAfterMove = false;
      {
        const world = await createWorld({
          backend: 'webgpu',
          fixedDt: 1 / 120,
          gravity: [0, 0, 0],
          solverIterations: 4,
          sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.05 },
          contact: { dat: false, selfContact: false },
          rigid: { iterations: 4 },
        });
        const onErr = (e: Event) => gpuErrors.push(`att-wake:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const anchor = world.addRigidBody({
          kinematic: false,
          mass: 2.0,
          position: [0, 1.0, 0],
          shapes: [],
        });
        const grid = createClothGrid({
          width: 0.2,
          height: 0.2,
          segmentsX: 2,
          segmentsY: 2,
          center: [0, 1.0, 0],
          orientation: 'xz',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: { ...ClothPresets.cotton, dampingRate: 12.0 },
        });
        // Attach vertex 0 directly at its initial position relative to anchor
        world.addAttachment({
          body: anchor,
          deformable: cloth,
          vertexIndex: 0,
          localPoint: [grid.positions[0], grid.positions[1] - 1.0, grid.positions[2]],
          stiffness: 2000,
          damping: 20,
        });

        for (let k = 0; k < 6; k++) {
          world.step(10);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 12));
        }
        attSlept = cloth.isSleeping;
        attXBefore = (await cloth.readPositions())[0];

        // Dynamically move the rigid anchor without calling setTransform -> rigidWakeAttachments must wake cloth!
        anchor.setVelocity([2.0, 0, 0]);
        for (let k = 0; k < 4; k++) {
          world.step(10);
          await world.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 12));
        }
        attWokeAfterMove = !cloth.isSleeping;
        attXAfter = (await cloth.readPositions())[0];

        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
      }

      return { gpuErrors, dynSleepHistory, dynClothDroppedY, attSlept, attXBefore, attXAfter, attWokeAfterMove };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.dynSleepHistory).toEqual([true, true, true, true]);
    expect(res.dynClothDroppedY).toBeLessThan(0.42);
    expect(res.attSlept).toBe(true);
    expect(res.attWokeAfterMove).toBe(true);
    expect(res.attXAfter - res.attXBefore).toBeGreaterThan(0.25);
  });

  test('WebGPU spatialHashQueryVt/Ee early-filter hoisting & tight mixed-scale EE cell bounds match CPU-ref (< 1e-4)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runMixedScale(backend: 'webgpu' | 'cpu-ref', refreshMode: 'substep' | 'dat-exact') {
        const world = await createWorld({
          backend,
          precision: 'fp32',
          fixedDt: 1 / 180,
          gravity: [0, -9.81, 0],
          solverIterations: 4,
          contact: {
            dat: true,
            selfContact: true,
            refreshMode,
            queryRadius: 0.018,
            clothContactRadius: 0.003,
            clothContactStiffness: 600,
            restExclusionRadius: 0.016,
            filterRings: 1,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${refreshMode}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        // Fine cloth (1.8 cm edges) right beneath a coarse cloth (7.5 cm edges) so maxExt >> fine edge length!
        // Exercises tight [minC, maxC] cell bounds in query_ee + hoisted is_filtered_range in query_vt/query_ee.
        const fine = createClothGrid({ width: 0.18, height: 0.18, segmentsX: 10, segmentsY: 10, center: [0, 0.25, 0], orientation: 'xz' });
        const coarse = createClothGrid({ width: 0.30, height: 0.30, segmentsX: 4, segmentsY: 4, center: [0, 0.275, 0], orientation: 'xz' });
        const bFine = world.addCloth({
          positions: fine.positions,
          triangles: fine.triangles,
          pinnedVertices: [0, 10, 110, 120],
          solverGroup: 0,
          material: ClothPresets.silk,
        });
        const bCoarse = world.addCloth({
          positions: coarse.positions,
          triangles: coarse.triangles,
          solverGroup: 1,
          material: ClothPresets.cotton,
        });

        world.step(8);
        const posFine = Array.from(await bFine.readPositions());
        const posCoarse = Array.from(await bCoarse.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { posFine, posCoarse, vtPairs: diag.activeVtPairs, eePairs: diag.activeEePairs };
      }

      const maxDiff = (a: number[], b: number[]) => {
        let m = 0;
        for (let i = 0; i < a.length; i++) {
          const d = Math.abs(a[i] - b[i]);
          if (d > m) m = d;
        }
        return m;
      };

      const gSub = await runMixedScale('webgpu', 'substep');
      const cSub = await runMixedScale('cpu-ref', 'substep');
      const gExact = await runMixedScale('webgpu', 'dat-exact');
      const cExact = await runMixedScale('cpu-ref', 'dat-exact');

      return {
        gpuErrors,
        subFineErr: maxDiff(gSub.posFine, cSub.posFine),
        subCoarseErr: maxDiff(gSub.posCoarse, cSub.posCoarse),
        exactFineErr: maxDiff(gExact.posFine, cExact.posFine),
        exactCoarseErr: maxDiff(gExact.posCoarse, cExact.posCoarse),
        subVtPairs: gSub.vtPairs,
        subEePairs: gSub.eePairs,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.subVtPairs).toBeGreaterThan(20);
    expect(res.subEePairs).toBeGreaterThan(50);
    expect(res.subFineErr).toBeLessThan(1e-4);
    expect(res.subCoarseErr).toBeLessThan(1e-4);
    expect(res.exactFineErr).toBeLessThan(1e-4);
    expect(res.exactCoarseErr).toBeLessThan(1e-4);
  });

  test('WebGPU analyticSurfaceCull pair list & unrolled closest_tri_segment match CPU-ref (< 1e-4) for both dat=true and dat=false', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runScene(backend: 'webgpu' | 'cpu-ref', dat: boolean) {
        const world = await createWorld({
          backend,
          precision: 'fp32',
          fixedDt: 1 / 240,
          gravity: [0, -9.81, 0],
          solverIterations: 4,
          contact: {
            dat,
            selfContact: false,
            analyticSurfaceContact: true,
            bodyContactRadius: 0.006,
            bodyContactStiffness: 1200,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:dat=${dat}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 5, segmentsY: 5, center: [0, 0.45, 0], orientation: 'xz' });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 5],
          material: ClothPresets.cotton,
        });

        // Mix of tilted moving capsule, sphere, and box exercising all analyticSurfaceCull + early-out branches
        const cap = world.addCollider({ type: 'capsule', a: [-0.22, 0.39, -0.05], b: [0.22, 0.43, 0.05], radius: 0.014 });
        const sph = world.addCollider({ type: 'sphere', center: [0.06, 0.38, 0.09], radius: 0.025 });
        world.addCollider({ type: 'box', center: [-0.08, 0.37, -0.08], halfExtents: [0.04, 0.02, 0.04] });

        let step1Pos: number[] = [];
        for (let s = 0; s < 10; s++) {
          cap.setTransform([0, 0.41 + s * 0.0025, 0]);
          sph.setTransform([0.06, 0.38 + s * 0.002, 0.09]);
          world.step(1);
          if (s === 0) step1Pos = Array.from(await cloth.readPositions());
        }
        const pos = Array.from(await cloth.readPositions());
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { step1Pos, pos };
      }

      const maxDiff = (a: number[], b: number[]) => {
        let m = 0;
        for (let i = 0; i < a.length; i++) {
          const d = Math.abs(a[i] - b[i]);
          if (d > m) m = d;
        }
        return m;
      };

      const gDat = await runScene('webgpu', true);
      const cDat = await runScene('cpu-ref', true);
      const gNoDat = await runScene('webgpu', false);
      const cNoDat = await runScene('cpu-ref', false);
      return {
        gpuErrors,
        datStep1Err: maxDiff(gDat.step1Pos, cDat.step1Pos),
        datErr: maxDiff(gDat.pos, cDat.pos),
        noDatStep1Err: maxDiff(gNoDat.step1Pos, cNoDat.step1Pos),
        noDatErr: maxDiff(gNoDat.pos, cNoDat.pos),
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.datStep1Err).toBeLessThan(1e-5);
    expect(res.datErr).toBeLessThan(5e-4);
    expect(res.noDatStep1Err).toBeLessThan(1e-5);
    expect(res.noDatErr).toBeLessThan(5e-4);
  });

  test('VT/EE self-contact never vetoes a fast kinematic capsule sweeping through 2-layer cloth (WebGPU + CPU-ref)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runTwoLayerSweep(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          precision: 'fp32',
          fixedDt: 1 / 180,
          gravity: [0, -9.81, 0],
          solverIterations: 5,
          contact: {
            dat: true,
            selfContact: true,
            refreshMode: 'dat-exact',
            analyticSurfaceContact: true,
            queryRadius: 0.014,
            clothContactRadius: 0.0025,
            clothContactStiffness: 400,
            bodyContactRadius: 0.008,
            bodyContactStiffness: 1400,
            restExclusionRadius: 0.016,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        // Two vertical hanging sheets only 6 mm apart (z = 0 and z = +0.006), top edges pinned
        const gA = createClothGrid({ width: 0.24, height: 0.30, segmentsX: 4, segmentsY: 5, center: [0, 0.35, 0.0], orientation: 'xy' });
        const gB = createClothGrid({ width: 0.24, height: 0.30, segmentsX: 4, segmentsY: 5, center: [0, 0.35, 0.006], orientation: 'xy' });
        const topPins = [0, 1, 2, 3, 4];
        const sheetA = world.addCloth({
          positions: gA.positions,
          triangles: gA.triangles,
          pinnedVertices: topPins,
          solverGroup: 0,
          material: ClothPresets.silk,
        });
        const sheetB = world.addCloth({
          positions: gB.positions,
          triangles: gB.triangles,
          pinnedVertices: topPins,
          solverGroup: 1,
          material: ClothPresets.silk,
        });

        // Horizontal capsule (r = 0.03 m) sweeps from z = -0.05 to z = +0.07 at ~3.6 m/s (20 mm/step)
        const r = 0.03;
        const cap = world.addCollider({
          type: 'capsule',
          a: [-0.20, 0.30, -0.05],
          b: [0.20, 0.30, -0.05],
          radius: r,
        });

        let curZ = -0.05;
        for (let s = 0; s < 10; s++) {
          curZ += 0.012; // ~2.16 m/s (> budgetRadius 5.95 mm per substep!)
          cap.setTransform([0, 0.30, curZ]);
          world.step(1);
        }

        const posA = Array.from(await sheetA.readPositions());
        const posB = Array.from(await sheetB.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();

        // Count any lower-sheet vertices left trapped behind/inside the sweeping capsule centerline
        let trappedA = 0;
        let trappedB = 0;
        for (let i = 5; i < posA.length / 3; i++) {
          const dy = posA[i * 3 + 1] - 0.30;
          const dz = posA[i * 3 + 2] - curZ;
          if (Math.abs(dy) < r * 0.7 && dz < 0) trappedA++;
        }
        for (let i = 5; i < posB.length / 3; i++) {
          const dy = posB[i * 3 + 1] - 0.30;
          const dz = posB[i * 3 + 2] - curZ;
          if (Math.abs(dy) < r * 0.7 && dz < 0) trappedB++;
        }
        return { posA, posB, trappedA, trappedB, nan: diag.nanDetected };
      }

      const gpu = await runTwoLayerSweep('webgpu');
      const cpu = await runTwoLayerSweep('cpu-ref');
      let maxDiff = 0;
      for (let i = 0; i < gpu.posA.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(gpu.posA[i] - cpu.posA[i]), Math.abs(gpu.posB[i] - cpu.posB[i]));
      }
      return {
        gpuErrors,
        gpuTrappedA: gpu.trappedA,
        gpuTrappedB: gpu.trappedB,
        cpuTrappedA: cpu.trappedA,
        cpuTrappedB: cpu.trappedB,
        gpuNan: gpu.nan,
        cpuNan: cpu.nan,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuTrappedA).toBe(0);
    expect(res.gpuTrappedB).toBe(0);
    expect(res.cpuTrappedA).toBe(0);
    expect(res.cpuTrappedB).toBe(0);
    expect(res.maxDiff).toBeLessThan(2e-3);
  });

  test('2-tier adaptive AABB spatial hash matches CPU reference across fine/coarse/mega-scale meshes with zero duplicates', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runMixedScale(backend: 'webgpu' | 'cpu-ref', fineSegs: number) {
        const world = await createWorld({
          backend,
          fixedDt: 1 / 120,
          solverIterations: 4,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          contact: {
            dat: true,
            selfContact: true,
            queryRadius: 0.012,
            bodyContactRadius: 0.004,
            refreshMode: 'dat-exact',
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        // Tier 0 (Fine): dense cloth starting inside queryRadius of Tier 1
        const fineGrid = createClothGrid({
          width: 0.24,
          height: 0.24,
          segmentsX: fineSegs,
          segmentsY: fineSegs,
          center: [0.013, 0.029, 0.017],
          orientation: 'xz',
        });
        const fine = world.addCloth({
          positions: fineGrid.positions,
          triangles: fineGrid.triangles,
          material: ClothPresets.cotton,
          solverGroup: 0,
        });

        // Tier 1 (Coarse): 12 cm edge-length cloth inside queryRadius of Tier 2 (pinned at corners)
        const coarseGrid = createClothGrid({
          width: 0.48,
          height: 0.48,
          segmentsX: 4,
          segmentsY: 4,
          center: [0, 0.019, 0],
          orientation: 'xz',
        });
        const coarsePins = [0, 4, 20, 24];
        const coarse = world.addCloth({
          positions: coarseGrid.positions,
          triangles: coarseGrid.triangles,
          pinnedVertices: coarsePins,
          material: ClothPresets.denim,
          solverGroup: 1,
        });

        // Tier 2 (Mega-outlier -> ovBucket): 4.0 m giant triangle sheet below coarse cloth (pinned)
        const megaGrid = createClothGrid({
          width: 4.0,
          height: 4.0,
          segmentsX: 1,
          segmentsY: 1,
          center: [0.17, 0.008, 0.03],
          orientation: 'xz',
        });
        world.addCloth({
          positions: megaGrid.positions,
          triangles: megaGrid.triangles,
          pinnedVertices: [0, 1, 2, 3],
          material: ClothPresets.denim,
          solverGroup: 2,
        });

        world.step(4);
        const posFine = Array.from(await fine.readPositions());
        const posCoarse = Array.from(await coarse.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();

        // Check that fine cloth stays above coarse/mega sheets (zero pass-through)
        let minFineY = Infinity;
        for (let i = 0; i < posFine.length / 3; i++) {
          if (posFine[i * 3 + 1] < minFineY) minFineY = posFine[i * 3 + 1];
        }
        return {
          posFine,
          posCoarse,
          minFineY,
          vt: diag.activeVtPairs,
          ee: diag.activeEePairs,
          vtOv: diag.vtOverflow,
          eeOv: diag.eeOverflow,
          nan: diag.nanDetected,
        };
      }

      // Small-tier (<= 2,048 prims: 16x16x6 fine + 8x8x4 coarse + ovBucket)
      const gpuSmall = await runMixedScale('webgpu', 12);
      const cpuSmall = await runMixedScale('cpu-ref', 12);
      let maxDiffSmall = 0;
      for (let i = 0; i < gpuSmall.posFine.length; i++) {
        maxDiffSmall = Math.max(maxDiffSmall, Math.abs(gpuSmall.posFine[i] - cpuSmall.posFine[i]));
      }
      for (let i = 0; i < gpuSmall.posCoarse.length; i++) {
        maxDiffSmall = Math.max(maxDiffSmall, Math.abs(gpuSmall.posCoarse[i] - cpuSmall.posCoarse[i]));
      }

      // Large-tier (> 2,048 prims: 32x32x29 fine + 16x16x8 coarse + ovBucket; 28x28 = 2,408 edges)
      const gpuLarge = await runMixedScale('webgpu', 28);
      const cpuLarge = await runMixedScale('cpu-ref', 28);
      let maxDiffLarge = 0;
      for (let i = 0; i < gpuLarge.posFine.length; i++) {
        maxDiffLarge = Math.max(maxDiffLarge, Math.abs(gpuLarge.posFine[i] - cpuLarge.posFine[i]));
      }
      for (let i = 0; i < gpuLarge.posCoarse.length; i++) {
        maxDiffLarge = Math.max(maxDiffLarge, Math.abs(gpuLarge.posCoarse[i] - cpuLarge.posCoarse[i]));
      }

      return {
        gpuErrors,
        maxDiffSmall,
        maxDiffLarge,
        gpuSmallVt: gpuSmall.vt,
        gpuSmallEe: gpuSmall.ee,
        gpuLargeVt: gpuLarge.vt,
        gpuLargeEe: gpuLarge.ee,
        ov: gpuSmall.vtOv + gpuSmall.eeOv + gpuLarge.vtOv + gpuLarge.eeOv,
        nan: gpuSmall.nan || gpuLarge.nan,
        minFineY: Math.min(gpuSmall.minFineY, gpuLarge.minFineY),
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.nan).toBe(false);
    expect(res.ov).toBe(0);
    expect(res.gpuSmallVt).toBeGreaterThan(20);
    expect(res.gpuSmallEe).toBeGreaterThan(20);
    expect(res.gpuLargeVt).toBeGreaterThan(100);
    expect(res.gpuLargeEe).toBeGreaterThan(100);
    expect(res.minFineY).toBeGreaterThan(0.008);
    expect(res.maxDiffSmall).toBeLessThan(1e-4);
    expect(res.maxDiffLarge).toBeLessThan(1e-4);
  });

  test('moving pinned cloth carries adjacent free cloth under DAT with WebGPU/CPU-ref parity and zero piercing', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runPinSweep(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: 1 / 180,
          solverIterations: 5,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          contact: {
            dat: true,
            selfContact: true,
            refreshMode: 'dat-exact',
            queryRadius: 0.014,
            bodyContactRadius: 0.004,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const freeGrid = createClothGrid({
          width: 0.20,
          height: 0.20,
          segmentsX: 4,
          segmentsY: 4,
          center: [0.007, 0.004, 0.009],
          orientation: 'xz',
        });
        const freeCloth = world.addCloth({
          positions: freeGrid.positions,
          triangles: freeGrid.triangles,
          material: ClothPresets.silk,
          solverGroup: 0,
        });

        const pinGrid = createClothGrid({
          width: 0.36,
          height: 0.36,
          segmentsX: 2,
          segmentsY: 2,
          center: [0, 0.0, 0],
          orientation: 'xz',
        });
        const allPinIndices = Array.from({ length: pinGrid.positions.length / 3 }, (_, i) => i);
        const pinCloth = world.addCloth({
          positions: pinGrid.positions,
          triangles: pinGrid.triangles,
          pinnedVertices: allPinIndices,
          material: ClothPresets.denim,
          solverGroup: 1,
        });

        const targets = new Float32Array(pinGrid.positions);
        let pinY = 0.0;
        let step1FreePos: number[] = [];
        for (let s = 0; s < 6; s++) {
          pinY += 0.012; // 2.16 m/s (> 2x budgetRadius = 5.95 mm)
          for (let i = 0; i < allPinIndices.length; i++) targets[i * 3 + 1] = pinY;
          pinCloth.setPinTargets(allPinIndices, targets);
          world.step(1);
          if (s === 0) step1FreePos = Array.from(await freeCloth.readPositions());
        }

        const freePos = Array.from(await freeCloth.readPositions());
        const pinPos = Array.from(await pinCloth.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();

        let maxPinErr = 0;
        for (let i = 0; i < allPinIndices.length; i++) {
          maxPinErr = Math.max(maxPinErr, Math.abs(pinPos[i * 3 + 1] - pinY));
        }
        let minFreeY = Infinity;
        for (let i = 0; i < freePos.length / 3; i++) {
          if (freePos[i * 3 + 1] < minFreeY) minFreeY = freePos[i * 3 + 1];
        }
        return { step1FreePos, freePos, pinPos, pinY, maxPinErr, minFreeY, nan: diag.nanDetected };
      }

      const gpu = await runPinSweep('webgpu');
      const cpu = await runPinSweep('cpu-ref');
      let step1Diff = 0;
      let maxDiff = 0;
      for (let i = 0; i < gpu.freePos.length; i++) {
        step1Diff = Math.max(step1Diff, Math.abs(gpu.step1FreePos[i] - cpu.step1FreePos[i]));
        maxDiff = Math.max(maxDiff, Math.abs(gpu.freePos[i] - cpu.freePos[i]));
      }
      return {
        gpuErrors,
        pinY: gpu.pinY,
        gpuMaxPinErr: gpu.maxPinErr,
        cpuMaxPinErr: cpu.maxPinErr,
        gpuMinFreeY: gpu.minFreeY,
        cpuMinFreeY: cpu.minFreeY,
        gpuNan: gpu.nan,
        cpuNan: cpu.nan,
        step1Diff,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuMaxPinErr).toBeLessThan(1e-5);
    expect(res.cpuMaxPinErr).toBeLessThan(1e-5);
    expect(res.gpuMinFreeY).toBeGreaterThan(res.pinY);
    expect(res.cpuMinFreeY).toBeGreaterThan(res.pinY);
    expect(Math.abs(res.gpuMinFreeY - res.cpuMinFreeY)).toBeLessThan(1e-3);
    expect(res.step1Diff).toBeLessThan(1e-4);
    expect(res.maxDiff).toBeLessThan(5e-3);
  });

  test('downward stepping capsule pinching cloth against static floor slides laterally with WebGPU/CPU-ref parity and zero floor tunnel', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runFloorPinch(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: 1 / 180,
          solverIterations: 5,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          contact: {
            dat: true,
            selfContact: true,
            analyticSurfaceContact: true,
            refreshMode: 'dat-exact',
            queryRadius: 0.014,
            bodyContactRadius: 0.008,
            bodyContactStiffness: 1200,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        // Floor plane added FIRST (cIdx = 0) before stepping capsule (cIdx = 1)
        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

        const grid = createClothGrid({
          width: 0.24,
          height: 0.24,
          segmentsX: 4,
          segmentsY: 4,
          center: [0.06, 0.004, 0],
          orientation: 'xz',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: ClothPresets.silk,
        });

        const r = 0.025;
        let cx = -0.054;
        let cy = 0.033;
        const cap = world.addCollider({
          type: 'capsule',
          a: [cx, cy, -0.06],
          b: [cx, cy, 0.06],
          radius: r,
        });

        for (let s = 0; s < 4; s++) {
          cx -= 0.002;
          cy = Math.max(r + 0.0005, cy - 0.006);
          cap.setTransform([cx, cy, 0]);
          world.step(1);
        }

        const pos = Array.from(await cloth.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();

        let minY = Infinity;
        let minCapGap = Infinity;
        for (let i = 0; i < pos.length / 3; i++) {
          const vx = pos[i * 3], vy = pos[i * 3 + 1], vz = pos[i * 3 + 2];
          if (vy < minY) minY = vy;
          const cz = Math.max(-0.06, Math.min(0.06, vz));
          const gap = Math.hypot(vx - cx, vy - cy, vz - cz) - r;
          if (gap < minCapGap) minCapGap = gap;
        }
        return { pos, minY, minCapGap, nan: diag.nanDetected };
      }

      const gpu = await runFloorPinch('webgpu');
      const cpu = await runFloorPinch('cpu-ref');
      let maxDiff = 0;
      for (let i = 0; i < gpu.pos.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(gpu.pos[i] - cpu.pos[i]));
      }
      return {
        gpuErrors,
        gpuMinY: gpu.minY,
        cpuMinY: cpu.minY,
        gpuMinCapGap: gpu.minCapGap,
        cpuMinCapGap: cpu.minCapGap,
        gpuNan: gpu.nan,
        cpuNan: cpu.nan,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuMinY).toBeGreaterThan(-0.002);
    expect(res.cpuMinY).toBeGreaterThan(-0.002);
    expect(res.gpuMinCapGap).toBeGreaterThan(-0.004);
    expect(res.cpuMinCapGap).toBeGreaterThan(-0.004);
    expect(res.maxDiff).toBeLessThan(2e-4);
  });

  test('diagonally sweeping small capsule across coarse triangle interior matches CPU-ref (< 1e-4) with zero skewering', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runDiagSweep(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: 1 / 180,
          solverIterations: 1,
          precision: 'fp32',
          gravity: [0, 0, 0],
          contact: {
            dat: true,
            selfContact: false,
            analyticSurfaceContact: true,
            refreshMode: 'dat-exact',
            bodyContactRadius: 0.004,
            bodyContactStiffness: 0,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({
          width: 0.20,
          height: 0.20,
          segmentsX: 1,
          segmentsY: 1,
          center: [0, 0.5, 0],
          orientation: 'xy',
        });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: ClothPresets.silk,
        });
        const cap = world.addCollider({
          type: 'capsule',
          a: [-0.045, 0.48, -0.032],
          b: [-0.045, 0.52, -0.032],
          radius: 0.025,
        });
        cap.setTransform([0.040, 0.50, -0.004]);
        world.step(1);

        const pos = Array.from(await cloth.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();

        let maxZ = -Infinity;
        for (let i = 0; i < pos.length / 3; i++) {
          if (pos[i * 3 + 2] > maxZ) maxZ = pos[i * 3 + 2];
        }
        return { pos, maxZ, nan: diag.nanDetected };
      }

      const gpu = await runDiagSweep('webgpu');
      const cpu = await runDiagSweep('cpu-ref');
      let maxDiff = 0;
      for (let i = 0; i < gpu.pos.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(gpu.pos[i] - cpu.pos[i]));
      }
      return { gpuErrors, gpuMaxZ: gpu.maxZ, cpuMaxZ: cpu.maxZ, gpuNan: gpu.nan, cpuNan: cpu.nan, maxDiff };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuMaxZ).toBeGreaterThan(0.015);
    expect(res.cpuMaxZ).toBeGreaterThan(0.015);
    expect(res.maxDiff).toBeLessThan(1e-4);
  });

  test('collider-driven kinematic DAT carries tightly stacked 2-layer cloth folds (1.5 mm apart) with WebGPU/CPU-ref parity (< 1e-4)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];

      async function runFoldCarry(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: 1 / 180,
          solverIterations: 5,
          precision: 'fp32',
          gravity: [0, 0, 0],
          contact: {
            dat: true,
            selfContact: true,
            analyticSurfaceContact: true,
            refreshMode: 'dat-exact',
            queryRadius: 0.014,
            clothContactRadius: 0.002,
            clothContactStiffness: 400,
            bodyContactRadius: 0.004,
            bodyContactStiffness: 0,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const gA = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0], orientation: 'xy' });
        const gB = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0015], orientation: 'xy' });
        const sheetA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, solverGroup: 0, material: ClothPresets.silk });
        const sheetB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, solverGroup: 1, material: ClothPresets.silk });

        const cap = world.addCollider({
          type: 'capsule',
          a: [-0.20, 0.5, -0.032],
          b: [0.20, 0.5, -0.032],
          radius: 0.03,
        });
        cap.setTransform([0, 0.5, -0.022]);
        world.step(1);

        const posA = Array.from(await sheetA.readPositions());
        const posB = Array.from(await sheetB.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { posA, posB, zA: posA[4 * 3 + 2]!, zB: posB[4 * 3 + 2]!, nan: diag.nanDetected };
      }

      const gpu = await runFoldCarry('webgpu');
      const cpu = await runFoldCarry('cpu-ref');
      let maxDiff = 0;
      for (let i = 0; i < gpu.posA.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(gpu.posA[i]! - cpu.posA[i]!), Math.abs(gpu.posB[i]! - cpu.posB[i]!));
      }
      return {
        gpuErrors,
        gpuZA: gpu.zA,
        gpuZB: gpu.zB,
        cpuZA: cpu.zA,
        cpuZB: cpu.zB,
        gpuNan: gpu.nan,
        cpuNan: cpu.nan,
        maxDiff,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuNan).toBe(false);
    expect(res.cpuNan).toBe(false);
    expect(res.gpuZA).toBeGreaterThan(0.005);
    expect(res.cpuZA).toBeGreaterThan(0.005);
    expect(res.gpuZB).toBeGreaterThan(res.gpuZA);
    expect(res.cpuZB).toBeGreaterThan(res.cpuZA);
    expect(res.maxDiff).toBeLessThan(1e-4);
  });

  test('bounds NeDO log_scale to dat-exact step budget under local pinch and decelerates fast ballistic cloth without predict-shortfall energy injection (WebGPU/CPU parity)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { createWorld, createClothGrid, ClothPresets } = window.__nedoHarness.Nedo;
      const gpuErrors: string[] = [];
      const dt = 1 / 180;
      const queryRadius = 0.014;
      const datGamma = 0.85;
      const budgetR = 0.5 * datGamma * queryRadius;
      const maxExpectedLogScale = Math.log(2.5 * budgetR) + 1e-4;

      async function runBallistic(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: dt,
          solverIterations: 5,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          contact: {
            dat: true,
            datGamma,
            selfContact: true,
            refreshMode: 'dat-exact',
            queryRadius,
            clothContactRadius: 0.0025,
            clothContactStiffness: 400,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}-bal:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const grid = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 3, segmentsY: 3, center: [0, 1.0, 0], orientation: 'xz' });
        const initVel = new Float32Array(grid.vertexCount * 3);
        for (let i = 0; i < grid.vertexCount; i++) initVel[i * 3 + 1] = 5.5;
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          material: { ...ClothPresets.silk, dampingRate: 0.0 },
        });
        cloth.reset(grid.positions, initVel);

        let maxVy = 0;
        for (let s = 0; s < 30; s++) {
          world.step(1);
          const vel = await cloth.readVelocities();
          let meanVy = 0;
          for (let i = 0; i < grid.vertexCount; i++) meanVy += vel[i * 3 + 1]!;
          meanVy /= grid.vertexCount;
          maxVy = Math.max(maxVy, meanVy);
        }
        const pos = Array.from(await cloth.readPositions());
        const vel = await cloth.readVelocities();
        let finalMeanVy = 0;
        for (let i = 0; i < grid.vertexCount; i++) finalMeanVy += vel[i * 3 + 1]!;
        finalMeanVy /= grid.vertexCount;
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { pos, maxVy, finalMeanVy };
      }

      async function runPinch(backend: 'webgpu' | 'cpu-ref') {
        const world = await createWorld({
          backend,
          fixedDt: dt,
          solverIterations: 5,
          precision: 'fp32',
          gravity: [0, -9.81, 0],
          contact: {
            dat: true,
            datGamma,
            selfContact: true,
            analyticSurfaceContact: true,
            refreshMode: 'dat-exact',
            queryRadius,
            clothContactRadius: 0.0025,
            clothContactStiffness: 400,
            bodyContactRadius: 0.009,
            bodyContactStiffness: 1600,
          },
        });
        const onErr = (e: Event) => gpuErrors.push(`${backend}-pinch:${(e as GPUUncapturedErrorEvent).error.message}`);
        world.device?.addEventListener('uncapturederror', onErr);

        const sx = 4;
        const sy = 6;
        const grid = createClothGrid({ width: 0.36, height: 0.9, segmentsX: sx, segmentsY: sy, center: [0, 0.8, 0.0], orientation: 'xy' });
        const pinned: number[] = [];
        for (let c = 0; c <= sx; c++) pinned.push(c);
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: pinned,
          material: { ...ClothPresets.silk, dampingRate: 0.75, strainDamping: 0.0022, contactRadius: 0.009 },
        });
        world.addCollider({ type: 'capsule', a: [-0.20, 0.85, -0.065], b: [0.20, 0.85, -0.065], radius: 0.060 });
        const arm = world.addCollider({ type: 'capsule', a: [-0.08, 0.85, +0.055], b: [0.08, 0.85, +0.055], radius: 0.036 });

        let peakLogScale = -Infinity;
        for (let s = 0; s < 24; s++) {
          const z = s < 12 ? 0.055 - (0.040 * (s + 1)) / 12 : 0.015 + (0.045 * (s - 11)) / 12;
          arm.setTransform([0, 0.85, z]);
          world.step(1);
          const diag = await world.readDiagnostics();
          for (const ls of diag.groupLogScale) for (const v of ls) peakLogScale = Math.max(peakLogScale, v);
        }
        const pos = Array.from(await cloth.readPositions());
        const diag = await world.readDiagnostics();
        if (world.device) await world.device.queue.onSubmittedWorkDone();
        world.device?.removeEventListener('uncapturederror', onErr);
        world.dispose();
        return { pos, peakLogScale, nan: diag.nanDetected };
      }

      const gpuBal = await runBallistic('webgpu');
      const cpuBal = await runBallistic('cpu-ref');
      let balMaxDiff = 0;
      for (let i = 0; i < gpuBal.pos.length; i++) balMaxDiff = Math.max(balMaxDiff, Math.abs(gpuBal.pos[i]! - cpuBal.pos[i]!));

      const gpuPinch = await runPinch('webgpu');
      const cpuPinch = await runPinch('cpu-ref');

      return {
        gpuErrors,
        maxExpectedLogScale,
        balMaxDiff,
        gpuBalMaxVy: gpuBal.maxVy,
        gpuBalFinalVy: gpuBal.finalMeanVy,
        gpuPeakLs: gpuPinch.peakLogScale,
        cpuPeakLs: cpuPinch.peakLogScale,
        gpuPinchNan: gpuPinch.nan,
        cpuPinchNan: cpuPinch.nan,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.gpuPinchNan).toBe(false);
    expect(res.cpuPinchNan).toBe(false);
    expect(res.balMaxDiff).toBeLessThan(1e-4);
    expect(res.gpuBalMaxVy).toBeLessThan(5.55);
    expect(res.gpuBalFinalVy).toBeGreaterThan(3.4);
    expect(res.gpuBalFinalVy).toBeLessThan(4.2);
    expect(res.gpuPeakLs).toBeLessThanOrEqual(res.maxExpectedLogScale);
    expect(res.cpuPeakLs).toBeLessThanOrEqual(res.maxExpectedLogScale);
  });
});

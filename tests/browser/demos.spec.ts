import { expect, test } from '@playwright/test';
import { countTriangleIntersections } from '../../src/testing/index.ts';

test.describe('nedo-web-sim standalone demos smoke tests', () => {
  test('loads the gallery root and atelier/gelee/mecanique/cascade showcases with zero console/page/GPU errors', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const captureDir = process.env.NEDO_CAPTURE_DIR;

    // 1. Gallery landing page check
    const rootErrors: string[] = [];
    const onRootPageErr = (err: Error) => rootErrors.push(err.message);
    const onRootConsole = (msg: { type(): string; text(): string }) => {
      if (msg.type() === 'error') rootErrors.push(msg.text());
    };
    page.on('pageerror', onRootPageErr);
    page.on('console', onRootConsole);
    await page.goto('/');
    const links = await page.locator('a.feature').evaluateAll((els) => els.map((e) => e.getAttribute('href')));
    page.off('pageerror', onRootPageErr);
    page.off('console', onRootConsole);
    expect(rootErrors).toEqual([]);
    expect(links).toEqual([
      '/examples/atelier/index.html',
      '/examples/gelee/index.html',
      '/examples/mecanique/index.html',
      '/examples/cascade/index.html',
      '/examples/dancer/index.html',
    ]);

    // 2. Atelier Nocturne live physics, wind, fabric swap, telemetry & visual check
    {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const onPageErr = (err: Error) => pageErrors.push(err.message);
      const onConsole = (msg: { type(): string; text(): string }) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      };
      page.on('pageerror', onPageErr);
      page.on('console', onConsole);

      await page.goto('/examples/atelier/');
      await page.waitForFunction(() => Boolean((window as unknown as { __atelier?: unknown }).__atelier));
      await page.waitForFunction(
        () => (window as unknown as { __atelier: { sceneTime: number } }).__atelier.sceneTime >= 0.55,
        null,
        { timeout: 20_000 },
      );

      if (captureDir) {
        await page.screenshot({ path: `${captureDir}/atelier-live.png` });
      }

      const atelierInfo = await page.evaluate(async () => {
        const a = (window as unknown as {
          __atelier: {
            sceneTime: number;
            setFabric: (id: string) => Promise<void>;
            telemetry: () => Promise<Array<{ bodyId: number; totalMass: number; aabbMin: [number, number, number] }>>;
            world: { readDiagnostics: () => Promise<{ nanDetected: boolean; overflowVt: number; overflowEe: number }> };
          };
        }).__atelier;
        // Trigger wind + fabric swap to exercise setExternalForces() and live setMaterial()
        const windEl = document.getElementById('wind') as HTMLInputElement;
        windEl.value = '60';
        windEl.dispatchEvent(new Event('input'));
        await a.setFabric('silk');
        await new Promise((r) => setTimeout(r, 350));
        const tel = await a.telemetry();
        const diag = await a.world.readDiagnostics();
        const c = document.querySelector('canvas') as HTMLCanvasElement | null;
        return {
          hasCanvas: Boolean(c && c.width > 0 && c.height > 0),
          sceneTime: a.sceneTime,
          stats: document.getElementById('stats')?.textContent ?? '',
          telCount: tel.length,
          totalMass: tel[0]?.totalMass ?? 0,
          nanDetected: diag.nanDetected,
        };
      });

      page.off('pageerror', onPageErr);
      page.off('console', onConsole);
      expect(pageErrors, 'pageErrors on atelier').toEqual([]);
      expect(consoleErrors, 'consoleErrors on atelier').toEqual([]);
      expect(atelierInfo.hasCanvas).toBe(true);
      expect(atelierInfo.sceneTime).toBeGreaterThan(0.5);
      expect(atelierInfo.telCount).toBe(1);
      expect(atelierInfo.totalMass).toBeGreaterThan(0.01);
      expect(atelierInfo.nanDetected).toBe(false);
    }

    // 3. Gelée live physics, 4 native GPU normal bindings, jolt, telemetry, clay check
    {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const onPageErr = (err: Error) => pageErrors.push(err.message);
      const onConsole = (msg: { type(): string; text(): string }) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      };
      page.on('pageerror', onPageErr);
      page.on('console', onConsole);

      await page.goto('/examples/gelee/');
      await page.waitForFunction(() => Boolean((window as unknown as { __gelee?: { ready?: boolean } }).__gelee?.ready));
      await page.waitForTimeout(2200);

      if (captureDir) {
        await page.screenshot({ path: `${captureDir}/gelee-live.png` });
      }

      const geleeInfo = await page.evaluate(async () => {
        const g = (window as unknown as {
          __gelee: {
            bindingModes: string[];
            simClock: () => number;
            nanResets: () => number;
            jolt: () => void;
            telemetry: () => { fps: number; skinVerts: number };
            bodyTelemetry: () => Promise<Array<{ bodyId: number; totalMass: number; groundedMassFraction: number }>>;
            diagnostics: () => Promise<{ invertedTetCount: number; nanDetected: boolean }>;
          };
        }).__gelee;
        g.jolt();
        await new Promise((r) => setTimeout(r, 350));
        const diag = await g.diagnostics();
        const bTel = await g.bodyTelemetry();
        const c = document.querySelector('canvas') as HTMLCanvasElement | null;
        return {
          hasCanvas: Boolean(c && c.width > 0 && c.height > 0),
          bindingCount: g.bindingModes.length,
          allWebGpuDirect: g.bindingModes.every((m) => m === 'webgpu-direct'),
          simClock: g.simClock(),
          nanResets: g.nanResets(),
          invertedTetCount: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
          bodyTelCount: bTel.length,
          fps: g.telemetry().fps,
          stats: document.getElementById('stats')?.textContent ?? '',
        };
      });

      if (captureDir) {
        await page.goto('/examples/gelee/?view=clay');
        await page.waitForFunction(() => Boolean((window as unknown as { __gelee?: { ready?: boolean } }).__gelee?.ready));
        await page.waitForTimeout(800);
        await page.screenshot({ path: `${captureDir}/gelee-clay.png` });
      }

      page.off('pageerror', onPageErr);
      page.off('console', onConsole);
      expect(pageErrors, 'pageErrors on gelee').toEqual([]);
      expect(consoleErrors, 'consoleErrors on gelee').toEqual([]);
      expect(geleeInfo.hasCanvas).toBe(true);
      expect(geleeInfo.bindingCount).toBe(4);
      expect(geleeInfo.allWebGpuDirect).toBe(true);
      expect(geleeInfo.simClock).toBeGreaterThan(0.5);
      expect(geleeInfo.nanResets).toBe(0);
      expect(geleeInfo.invertedTetCount).toBe(0);
      expect(geleeInfo.nanDetected).toBe(false);
      expect(geleeInfo.bodyTelCount).toBe(4);
      await page.goto('about:blank');
    }

    // 4. Mécanique: NeDORigid grasp / mobile / cushion studies, measured physical outcomes, clay check
    {
      test.setTimeout(240_000);
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const onPageErr = (err: Error) => pageErrors.push(err.message);
      const onConsole = (msg: { type(): string; text(): string }) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      };
      page.on('pageerror', onPageErr);
      page.on('console', onConsole);

      type Vec3 = [number, number, number];
      type Quat = [number, number, number, number];
      interface MecaniqueHook {
        ready: boolean;
        study: string;
        setStudy: (name: string) => Promise<void>;
        simTime: () => number;
        rigidStats: () => { rigidBodyCount: number; jointCount: number };
        diagnostics: () => Promise<{ invertedTetCount: number; nanDetected: boolean; contactOverflowCount: number }>;
        bindingModes: () => string[];
        bodyTelemetry: () => Promise<Array<{ centerOfMass: Vec3; aabbMax: Vec3 }>>;
        clothMeshes: () => Promise<Array<{ label?: string; positions: number[]; triangles: number[] }>>;
        rigidStates: () => Promise<Array<{ label?: string; position: Vec3; rotation: Quat; linearVelocity: Vec3; angularVelocity: Vec3 }>>;
        telemetry: () => { fps: number; realTimeFactor: number; substepCap: number; tetCount?: number };
        syncStats: () => { synced: number; sumAbsGap: number; delay: number };
        gpuErrors: string[];
        nanResets: () => number;
        impulse: () => void;
        drop: () => void;
        setAuto: (on: boolean) => void;
        setPaused: (paused: boolean) => void;
        grabPoint: () => { x: number; y: number } | null;
        grabbing: () => boolean;
      }
      const waitReady = () =>
        page.waitForFunction(() => Boolean((window as unknown as { __mecanique?: { ready?: boolean } }).__mecanique?.ready), null, { timeout: 60_000 });
      const waitSim = (t: number) =>
        page.waitForFunction(
          (tt) => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.simTime() >= tt,
          t,
          { timeout: 60_000 },
        );
      const setPaused = (p: boolean) =>
        page.evaluate((pp) => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setPaused(pp), p);
      /** Freezes the solver, reads one consistent state, and resumes. */
      const snapshot = async () => {
        await setPaused(true);
        const s = await read();
        await setPaused(false);
        return s;
      };
      const read = () =>
        page.evaluate(async () => {
          const m = (window as unknown as { __mecanique: MecaniqueHook }).__mecanique;
          const diag = await m.diagnostics();
          const sync = m.syncStats();
          const c = document.querySelector('canvas') as HTMLCanvasElement | null;
            const bodyTel = await m.bodyTelemetry();
            return {
              hasCanvas: Boolean(c && c.width > 0 && c.height > 0),
              study: m.study,
              simTime: m.simTime(),
              stats: m.rigidStats(),
              modes: m.bindingModes(),
              nanDetected: diag.nanDetected,
              invertedTetCount: diag.invertedTetCount,
              contactOverflowCount: diag.contactOverflowCount,
              gpuErrors: m.gpuErrors.slice(),
              nanResets: m.nanResets(),
              com: bodyTel.map((b) => b.centerOfMass),
              aabbMax: bodyTel.map((b) => b.aabbMax),
              clothMeshes: await m.clothMeshes(),
              rigid: await m.rigidStates(),
              fps: m.telemetry().fps,
              realTimeFactor: m.telemetry().realTimeFactor,
              substepCap: m.telemetry().substepCap,
              tetCount: m.telemetry().tetCount ?? 0,
              syncSynced: sync.synced,
              meanSyncGapMs: sync.synced > 0 ? (1000 * sync.sumAbsGap) / sync.synced : 0,
              stats_text: document.getElementById('stats')?.textContent ?? '',
            };
        });
      const qRot = (q: Quat, v: Vec3): Vec3 => {
        const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
        const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
        const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
        return [
          v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
          v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
          v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
        ];
      };
      const maxAnchorGap = (links: Array<{ position: Vec3; rotation: Quat }>, reach: number) => {
        let gap = 0;
        for (let i = 0; i + 1 < links.length; i++) {
          const a = qRot(links[i].rotation, [reach, 0, 0]);
          const b = qRot(links[i + 1].rotation, [-reach, 0, 0]);
          gap = Math.max(
            gap,
            Math.hypot(
              links[i].position[0] + a[0] - links[i + 1].position[0] - b[0],
              links[i].position[1] + a[1] - links[i + 1].position[1] - b[1],
              links[i].position[2] + a[2] - links[i + 1].position[2] - b[2],
            ),
          );
        }
        return gap;
      };
      const expectHealthy = (s: Awaited<ReturnType<typeof snapshot>>, label: string) => {
        expect(s.hasCanvas, `${label} canvas`).toBe(true);
        expect(s.gpuErrors, `${label} WebGPU uncapturederror`).toEqual([]);
        expect(s.nanDetected, `${label} nanDetected`).toBe(false);
        expect(s.nanResets, `${label} nanResets`).toBe(0);
        expect(s.invertedTetCount, `${label} invertedTetCount`).toBe(0);
        expect(s.contactOverflowCount, `${label} contactOverflowCount`).toBe(0);
        expect(s.modes.every((mode) => mode === 'webgpu-direct'), `${label} binding modes`).toBe(true);
        expect(s.stats_text).toMatch(/fps/);
        for (const cm of s.clothMeshes) {
          const x = countTriangleIntersections(new Float32Array(cm.positions), new Uint32Array(cm.triangles));
          expect(x, `${label} ${cm.label ?? 'cloth'} self-intersections`).toBe(0);
        }
      };

      // 4a. Grasp (default on load): driven gripper squeezes, lifts, holds and re-seats a soft rubber ball
      await page.goto('/examples/mecanique/');
      await waitReady();
      await waitSim(3.5); // hold phase of the 6.5 s choreography
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-grasp.png` });
      const grasp = await snapshot();
      expectHealthy(grasp, 'grasp');
      expect(grasp.syncSynced, 'grasp readback sync active').toBeGreaterThan(0);
      expect(grasp.study).toBe('grasp');
      expect(grasp.stats).toMatchObject({ rigidBodyCount: 3, jointCount: 3 });
      expect(grasp.modes.length).toBe(1);
      expect(grasp.com[0][1] - 0.066, 'ball lift height (m)').toBeGreaterThan(0.08);
      // set back down in its cradle, then picked up again on the next cycle (it must not roll away)
      await waitSim(6.3);
      const seated = await snapshot();
      expectHealthy(seated, 'grasp after set-down');
      expect(Math.hypot(seated.com[0][0], seated.com[0][2]), 'ball back in its cradle (m)').toBeLessThan(0.025);
      expect(seated.com[0][1]).toBeLessThan(0.08);
      await waitSim(10.0);
      const second = await snapshot();
      expectHealthy(second, 'grasp second cycle');
      expect(second.com[0][1] - 0.066, 'ball lift height, second cycle (m)').toBeGreaterThan(0.08);
      // released from the top of the lift (manual mode): the cradle must keep the ball within reach
      await page.evaluate(() => {
        const m = (window as unknown as { __mecanique: MecaniqueHook & { grasp: () => { gripGoal: number; liftGoal: number; lift: number; reseats: number } } }).__mecanique;
        const g = m.grasp();
        m.setAuto(false);
        g.liftGoal = g.lift;
        g.gripGoal = 0;
      });
      await waitSim(13.0);
      const dropped = await snapshot();
      expectHealthy(dropped, 'grasp after free drop');
      expect(Math.hypot(dropped.com[0][0], dropped.com[0][2]), 'dropped ball stays in the cradle (m)').toBeLessThan(0.07);
      const reseats = await page.evaluate(() => (window as unknown as { __mecanique: { grasp: () => { reseats: number } } }).__mecanique.grasp().reseats);
      expect(reseats, 'ball never had to be rescued').toBe(0);
      // manual control hands the drives to the sliders and back without disturbing the solver
      await page.evaluate(() => {
        const lift = document.getElementById('lift') as HTMLInputElement;
        lift.value = '900';
        lift.dispatchEvent(new Event('input'));
      });
      await page.waitForTimeout(400);
      const autoOff = await page.evaluate(() => document.getElementById('auto-btn')!.classList.contains('on'));
      expect(autoOff).toBe(false);
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setAuto(true));

      // 4b. Mobile: revolute chain + two-way attached silk pennants (stress test for energy stability,
      // bearing/angular damping, settling without phantom kicks, tight joint anchors, and explicit Impulse)
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setStudy('mobile'));
      await waitReady();
      const mobileEnergy = (links: Array<{ position: Vec3; rotation: Quat; linearVelocity: Vec3; angularVelocity: Vec3 }>) => {
        const hx = 0.1, hy = 0.025, m = 0.5;
        const ix = (m * (hy * hy + hy * hy)) / 3;
        const iyz = (m * (hx * hx + hy * hy)) / 3;
        let ke = 0, pe = 0;
        for (let i = 0; i < links.length; i++) {
          const b = links[i];
          pe += m * 9.81 * b.position[1];
          const v = b.linearVelocity;
          const qInv: Quat = [-b.rotation[0], -b.rotation[1], -b.rotation[2], b.rotation[3]];
          const wb = qRot(qInv, b.angularVelocity);
          ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) +
            0.5 * (ix * wb[0] * wb[0] + iyz * wb[1] * wb[1] + iyz * wb[2] * wb[2]);
        }
        return { ke, pe, total: ke + pe };
      };
      const E0 = 6 * 0.5 * 9.81 * 1.45; // all 6 links horizontal at ROOT_Y = 1.45 m
      const PE_REST = [0, 1, 2, 3, 4, 5].reduce((acc, i) => acc + 0.5 * 9.81 * (1.45 - (0.1 + 0.2 * i)), 0);

      await waitSim(0.55); // hangs naturally straight down from rest without a big drop
      const hanging = await snapshot();
      expect(hanging.rigid[5].position[1], 'chain tip hangs naturally down (m)').toBeLessThan(0.5);
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-mobile.png` });

      let prevE = mobileEnergy(hanging.rigid).total;
      let maxE = prevE;
      let maxEnergyJump = 0;
      let worstGap = maxAnchorGap(hanging.rigid, 0.1);
      expectHealthy(hanging, 'mobile initial drape');
      expect(prevE - PE_REST, 'mobile starts calmly near vertical rest (J)').toBeLessThan(0.5);

      // Sample across 3 seconds of natural resting drape: no phantom energy spikes, tight joint anchors
      for (const targetT of [1.2, 2.0, 3.0]) {
        await waitSim(targetT);
        const s = await snapshot();
        expectHealthy(s, `mobile t=${targetT}s`);
        const e = mobileEnergy(s.rigid).total;
        maxE = Math.max(maxE, e);
        maxEnergyJump = Math.max(maxEnergyJump, e - prevE);
        worstGap = Math.max(worstGap, maxAnchorGap(s.rigid, 0.1));
        prevE = e;
      }
      const settledMobile = await snapshot();
      expectHealthy(settledMobile, 'mobile settled');
      expect(settledMobile.syncSynced, 'mobile readback sync active').toBeGreaterThan(0);
      expect(settledMobile.study).toBe('mobile');
      expect(settledMobile.stats).toMatchObject({ rigidBodyCount: 6, jointCount: 6 });
      expect(settledMobile.modes.length).toBe(2);
      expect(worstGap, 'revolute anchor gap while hanging (m)').toBeLessThan(5e-3);
      expect(maxE, 'mobile energy stays near rest').toBeLessThanOrEqual(PE_REST + 0.5);
      expect(maxEnergyJump, 'mobile has no unprompted energy spikes (J)').toBeLessThan(0.15);

      // Explicit Impulse button/hook cleanly adds energy, then damps naturally without spikes
      const eBeforeImpulse = mobileEnergy(settledMobile.rigid).total;
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.impulse());
      await waitSim(settledMobile.simTime + 0.5);
      const afterImpulse = await snapshot();
      expectHealthy(afterImpulse, 'mobile after impulse');
      const eAfterImpulse = mobileEnergy(afterImpulse.rigid).total;
      expect(eAfterImpulse - eBeforeImpulse, 'explicit Impulse adds mechanical energy (J)').toBeGreaterThan(0.3);
      expect(eAfterImpulse, 'energy after Impulse stays below release energy').toBeLessThan(E0);
      expect(maxAnchorGap(afterImpulse.rigid, 0.1), 'revolute anchor gap after impulse (m)').toBeLessThan(5e-3);
      await waitSim(afterImpulse.simTime + 2.5);
      const dampedAfterImpulse = await snapshot();
      expectHealthy(dampedAfterImpulse, 'mobile damped after impulse');
      expect(mobileEnergy(dampedAfterImpulse.rigid).total, 'impulse swing damps down').toBeLessThan(eAfterImpulse);

      // Interactive pointer grab on the chain: lift the free end sideways/up, verify clean hold, then release to drop
      const beforeGrab = await snapshot();
      const chainHold = await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabPoint());
      expect(chainHold).not.toBeNull();
      await page.mouse.move(chainHold!.x, chainHold!.y);
      await page.mouse.down();
      for (let i = 1; i <= 12; i++) {
        await page.mouse.move(chainHold!.x + i * 18, chainHold!.y - i * 14);
        await page.waitForTimeout(45);
      }
      await page.waitForTimeout(600);
      const heldChain = await snapshot();
      expectHealthy(heldChain, 'mobile during pointer grab');
      expect(await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabbing())).toBe(true);
      expect(heldChain.rigid[5].position[1] - beforeGrab.rigid[5].position[1], 'chain tip lifted by pointer (m)').toBeGreaterThan(0.15);
      expect(maxAnchorGap(heldChain.rigid, 0.1), 'revolute anchor gap during pointer grab (m)').toBeLessThan(6e-3);
      await page.mouse.up();
      await page.waitForTimeout(1000);
      const droppedChain = await snapshot();
      expectHealthy(droppedChain, 'mobile after pointer release');
      expect(await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabbing())).toBe(false);
      expect(maxAnchorGap(droppedChain.rigid, 0.1), 'revolute anchor gap after pointer release (m)').toBeLessThan(5e-3);

      // 4c. Cushion: weight sinks into a big soft cushion and can be picked up with the pointer
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setStudy('cushion'));
      await waitReady();
      await waitSim(2.2);
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-cushion.png` });
      const cushion = await snapshot();
      expectHealthy(cushion, 'cushion');
      expect(cushion.syncSynced, 'cushion readback sync active').toBeGreaterThan(0);
      expect(cushion.study).toBe('cushion');
      expect(cushion.stats).toMatchObject({ rigidBodyCount: 1, jointCount: 0 });
      expect(cushion.tetCount, 'cushion uses refined tet cage (>= 5000 tets)').toBeGreaterThanOrEqual(5000);
      expect(cushion.modes.length).toBe(2); // cover + piping, both skinned by the cushion's cage
      const weight = cushion.rigid.find((b) => b.label === 'proof-weight')!;
      // resting in the cushion: an undeformed 0.124 m cushion would hold the weight's centre at ~0.168 m
      expect(weight.position[1], 'weight has sunk into the cushion (m)').toBeLessThan(0.16);
      expect(weight.position[1]).toBeGreaterThan(0.11);
      expect(Math.hypot(...weight.angularVelocity), 'weight at rest (rad/s)').toBeLessThan(0.5);

      // drag sideways across the cushion (stress-testing tilt/friction) then lift straight up:
      // the weight must lift cleanly without hooking or dragging the cushion up with it
      const hold = await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabPoint());
      expect(hold).not.toBeNull();
      await page.mouse.move(hold!.x, hold!.y + 14); // just under the knob, on the weight's body
      await page.mouse.down();
      for (let i = 1; i <= 8; i++) {
        await page.mouse.move(hold!.x - i * 16, hold!.y + 14 + i * 3);
        await page.waitForTimeout(45);
      }
      let peakPadMaxY = cushion.aabbMax[0][1];
      for (let i = 1; i <= 14; i++) {
        await page.mouse.move(hold!.x - 128, hold!.y + 38 - i * 16);
        await page.waitForTimeout(50);
        const mid = await read();
        peakPadMaxY = Math.max(peakPadMaxY, mid.aabbMax[0][1]);
      }
      await page.waitForTimeout(1200);
      const carried = await snapshot();
      peakPadMaxY = Math.max(peakPadMaxY, carried.aabbMax[0][1]);
      expectHealthy(carried, 'cushion during pointer lift');
      expect(await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabbing())).toBe(true);
      expect(carried.rigid[0].position[1] - weight.position[1], 'weight lifted by the pointer (m)').toBeGreaterThan(0.08);
      expect(peakPadMaxY, 'cushion stays down and is not dragged up by the weight (m)').toBeLessThan(0.15);
      await page.mouse.up();
      await page.waitForTimeout(2500);
      const released = await snapshot();
      expectHealthy(released, 'cushion after pointer drop');
      expect(released.rigid[0].position[1], 'weight fell back after release (m)').toBeLessThan(0.17);
      // re-drop in place, then a full rebuild through Reset
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.drop());
      await page.waitForTimeout(300);
      await page.click('#reset-btn');
      await page.waitForTimeout(100);
      await waitReady();
      await waitSim(0.5);
      expectHealthy(await snapshot(), 'cushion after reset');

      if (captureDir) {
        for (const s of ['grasp', 'mobile', 'cushion']) {
          await page.goto(`/examples/mecanique/?study=${s}&view=clay`);
          await waitReady();
          await page.waitForTimeout(900);
          await page.screenshot({ path: `${captureDir}/mecanique-${s}-clay.png` });
        }
      }

      page.off('pageerror', onPageErr);
      page.off('console', onConsole);
      expect(pageErrors, 'pageErrors on mecanique').toEqual([]);
      expect(consoleErrors, 'consoleErrors on mecanique').toEqual([]);
      await page.goto('about:blank');
    }
  });

  test('runs Cascade multi-instance orb hammock stress showcase with zero rebuilds, inversions, or GPU errors', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const captureDir = process.env.NEDO_CAPTURE_DIR;
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    const onPageErr = (err: Error) => pageErrors.push(err.message);
    const onConsole = (msg: { type(): string; text(): string }) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    };
    page.on('pageerror', onPageErr);
    page.on('console', onConsole);

    await page.goto('/examples/cascade/');
    await page.waitForFunction(() => Boolean((window as unknown as { __cascade?: { ready?: boolean } }).__cascade?.ready), null, {
      timeout: 60_000,
    });

    // Let initial rain build up, burst +12 more orbs into the hammock, then trigger Tilt & Dump
    await page.waitForTimeout(1400);
    await page.evaluate(() => {
      const c = (window as unknown as {
        __cascade: { triggerBurst: (n?: number) => void; triggerDump: () => void };
      }).__cascade;
      c.triggerBurst(6);
    });
    await page.waitForTimeout(900);
    await page.evaluate(() => {
      const c = (window as unknown as {
        __cascade: { triggerBurst: (n?: number) => void; triggerDump: () => void };
      }).__cascade;
      c.triggerBurst(6);
    });
    await page.waitForTimeout(1100);

    if (captureDir) {
      await page.screenshot({ path: `${captureDir}/cascade-hammock.png` });
    }

    // Tilt & Dump the hammock through the brass peg baffle into the stone catch basin
    await page.evaluate(() => {
      (window as unknown as { __cascade: { triggerDump: () => void } }).__cascade.triggerDump();
    });
    await page.waitForTimeout(1100);

    if (captureDir) {
      await page.screenshot({ path: `${captureDir}/cascade-dump.png` });
    }

    const cascadeInfo = await page.evaluate(async () => {
      const c = (window as unknown as {
        __cascade: {
          simTime: () => number;
          topologyRebuilds: () => number;
          activeOrbs: () => number;
          sleepingOrbs: () => number;
          orbStates: () => Promise<Array<{ i: number; sleeping: boolean; y: number; z: number; bsY: number; age: number }>>;
          poolSize: number;
          colliderCount: number;
          bindingModes: () => string[];
          gpuErrors: string[];
          diagnostics: () => Promise<{
            invertedTetCount: number;
            nanDetected: boolean;
            contactOverflowCount: number;
            activeVtPairs: number;
            activeEePairs: number;
            bodyCount: number;
            vertexCount: number;
          }>;
        };
      }).__cascade;
      const diag = await c.diagnostics();
      const canvas = document.querySelector('canvas') as HTMLCanvasElement | null;
      return {
        hasCanvas: Boolean(canvas && canvas.width > 0 && canvas.height > 0),
        simTime: c.simTime(),
        topologyRebuilds: c.topologyRebuilds(),
        activeOrbs: c.activeOrbs(),
        sleepingOrbs: c.sleepingOrbs(),
        orbStates: await c.orbStates(),
        poolSize: c.poolSize,
        colliderCount: c.colliderCount,
        bindingCount: c.bindingModes().length,
        allWebGpuDirect: c.bindingModes().every((m) => m === 'webgpu-direct'),
        gpuErrors: c.gpuErrors.slice(),
        statsText: document.getElementById('stats')?.textContent ?? '',
        ...diag,
      };
    });

    page.off('pageerror', onPageErr);
    page.off('console', onConsole);
    expect(pageErrors, 'pageErrors on cascade').toEqual([]);
    expect(consoleErrors, 'consoleErrors on cascade').toEqual([]);
    expect(cascadeInfo.gpuErrors, 'WebGPU uncapturederror on cascade').toEqual([]);
    expect(cascadeInfo.hasCanvas).toBe(true);
    expect(cascadeInfo.simTime).toBeGreaterThan(0.8);
    expect(cascadeInfo.poolSize).toBe(40);
    expect(cascadeInfo.bodyCount).toBe(41);
    expect(cascadeInfo.colliderCount).toBeGreaterThanOrEqual(35);
    expect(cascadeInfo.bindingCount).toBe(41);
    expect(cascadeInfo.allWebGpuDirect).toBe(true);
    expect(cascadeInfo.topologyRebuilds, 'zero topology rebuilds during live orb pool rain/burst/dump').toBe(0);
    expect(cascadeInfo.activeOrbs).toBeGreaterThanOrEqual(18);
    const stuckInHopper = cascadeInfo.orbStates.filter((o) => o.age > 0.7 && o.y > 1.25);
    expect(stuckInHopper, `orbs stuck in/below hopper: ${JSON.stringify(stuckInHopper)}`).toEqual([]);
    expect(cascadeInfo.invertedTetCount).toBe(0);
    expect(cascadeInfo.nanDetected).toBe(false);
    expect(cascadeInfo.contactOverflowCount).toBe(0);
    expect(cascadeInfo.statsText).toMatch(/fps/);
    await page.goto('about:blank');
  });

  test('runs Dancer two-layer couture cloth across multiple loops of high-energy Dance 2 with zero NaN, overflow, or leg impalement', async ({
    page,
  }) => {
    test.setTimeout(180_000);
    await page.setViewportSize({ width: 1280, height: 800 });
    const captureDir = process.env.NEDO_CAPTURE_DIR;
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    const onPageErr = (err: Error) => pageErrors.push(err.message);
    const onConsole = (msg: { type(): string; text(): string }) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    };
    page.on('pageerror', onPageErr);
    page.on('console', onConsole);

    await page.goto('/examples/dancer/?dance=dance_03');
    await page.waitForFunction(
      () => Boolean((window as unknown as { __dancer?: { ready?: boolean } }).__dancer?.ready),
      null,
      { timeout: 60_000 },
    );

    if (captureDir) {
      await page.waitForTimeout(950);
      await page.screenshot({ path: `${captureDir}/dancer-dance2-start.png` });
    }

    // Drive Dance 2 (`dance_03`, ~10.8s clip) deterministically across TWO full loops (~23s = 5,520 substeps)
    // sampling diagnostics and leg penetration at key moments of loop 1, loop boundary, and loop 2!
    const samples = await page.evaluate(async () => {
      interface DancerHook {
        activeDanceId: string;
        clipTime: number;
        clipDuration: number;
        loopCount: number;
        simTime: number;
        colliderCount: number;
        gpuErrors: string[];
        nanEvents: number;
        bindingModes: () => string[];
        setPaused: (p: boolean) => void;
        stepFixed: (substeps: number) => Promise<void>;
        switchDance: (id: string, fade?: number) => void;
        diagnostics: () => Promise<{
          nanDetected: boolean;
          vtOverflow: number;
          eeOverflow: number;
          colliderCullOverflow: number;
          maxSpeed: number;
          groupLogScale: [number, number, number][];
          groupGradRms: number[];
        }>;
        checkLegPenetration: () => Promise<{ minGap: number; deepCount: number; worstLabel: string }>;
        checkBodyPenetration: () => Promise<{
          minLegTriGap: number;
          piercedLegTris: number;
          deepPiercedLegTris: number;
          worstLegLabel: string;
          minTorsoTriGap: number;
          penetratedTorsoTris: number;
          worstTorsoLabel: string;
        }>;
        checkSkinPokeThrough: () => Promise<{
          pokeCount: number;
          torsoPokeCount: number;
          legPokeCount: number;
          maxPokeDepth: number;
          worstBindY: number;
        }>;
        measureSubstepMs: (batches?: number, substepsPerBatch?: number) => Promise<number>;
        checkGownStretch: () => Promise<{
          maxStretchRatio: number;
          p99StretchRatio: number;
          minY: number;
          maxY: number;
          edgeCount: number;
        }>;
        checkCapeStretch: () => Promise<{
          maxStretchRatio: number;
          p99StretchRatio: number;
          minY: number;
          maxY: number;
          freeMaxY?: number;
          lowerMaxY?: number;
          edgeCount: number;
        }>;
        reset: () => Promise<void>;
      }
      const d = (window as unknown as { __dancer: DancerHook }).__dancer;
      d.setPaused(true);

      interface DancerCheckpoint {
        dance: string;
        simSec: number;
        loop: number;
        clipT: number;
        nan: boolean;
        vtOv: number;
        eeOv: number;
        cullOv: number;
        maxLogScale: number;
        maxSpeed: number;
        p99Stretch: number;
        maxStretch: number;
        capeFreeMaxY: number;
        capeLowerMaxY: number;
        capeP99Stretch: number;
        capeMaxStretch: number;
        minLegTriGap: number;
        piercedLegTris: number;
        deepPiercedLegTris: number;
        worstLegLabel: string;
        minTorsoTriGap: number;
        penetratedTorsoTris: number;
        worstTorsoLabel: string;
        torsoPokeCount: number;
        legPokeCount: number;
        maxPokeDepth: number;
        worstBindY: number;
      }

      const checkpoints: DancerCheckpoint[] = [];
      const sampleCheckpoint = async (dance: string, simSec: number): Promise<DancerCheckpoint> => {
        const diag = await d.diagnostics();
        const bodyPen = await d.checkBodyPenetration();
        const skinPoke = await d.checkSkinPokeThrough();
        const stretch = await d.checkGownStretch();
        const capeStretch = await d.checkCapeStretch();
        let maxLs = -Infinity;
        for (const ls of diag.groupLogScale) {
          for (const v of ls) maxLs = Math.max(maxLs, v);
        }
        const cp: DancerCheckpoint = {
          dance,
          simSec,
          loop: d.loopCount,
          clipT: Number(d.clipTime.toFixed(2)),
          nan: diag.nanDetected,
          vtOv: diag.vtOverflow,
          eeOv: diag.eeOverflow,
          cullOv: diag.colliderCullOverflow,
          maxLogScale: Number(maxLs.toFixed(3)),
          maxSpeed: Number(diag.maxSpeed.toFixed(2)),
          p99Stretch: Number(stretch.p99StretchRatio.toFixed(3)),
          maxStretch: Number(stretch.maxStretchRatio.toFixed(3)),
          capeFreeMaxY: Number((capeStretch.freeMaxY ?? capeStretch.maxY).toFixed(3)),
          capeLowerMaxY: Number((capeStretch.lowerMaxY ?? 0).toFixed(3)),
          capeP99Stretch: Number(capeStretch.p99StretchRatio.toFixed(3)),
          capeMaxStretch: Number(capeStretch.maxStretchRatio.toFixed(3)),
          minLegTriGap: Number(bodyPen.minLegTriGap.toFixed(4)),
          piercedLegTris: bodyPen.piercedLegTris,
          deepPiercedLegTris: bodyPen.deepPiercedLegTris,
          worstLegLabel: bodyPen.worstLegLabel,
          minTorsoTriGap: Number(bodyPen.minTorsoTriGap.toFixed(4)),
          penetratedTorsoTris: bodyPen.penetratedTorsoTris,
          worstTorsoLabel: bodyPen.worstTorsoLabel,
          torsoPokeCount: skinPoke.torsoPokeCount,
          legPokeCount: skinPoke.legPokeCount,
          maxPokeDepth: Number(skinPoke.maxPokeDepth.toFixed(4)),
          worstBindY: Number(skinPoke.worstBindY.toFixed(3)),
        };
        checkpoints.push(cp);
        return cp;
      };

      const stepsPerSec = Math.round(1 / ((d as unknown as { fixedDt?: number }).fixedDt ?? 1 / 180));

      // 1. Advance 26 seconds of high-energy Dance 2 (2+ full 12.8s loops), sampling EVERY second
      for (let sec = 1; sec <= 26; sec++) {
        await d.stepFixed(stepsPerSec);
        await sampleCheckpoint('dance_02', sec);
      }
      const d2SubstepMs = await d.measureSubstepMs(16, 3);

      // 2. Exercise mid-dance reset (must cleanly reset + preroll with zero collar/pin explosion)
      await d.reset();
      const afterResetDiag = await d.diagnostics();
      const afterResetStretch = await d.checkGownStretch();
      const afterResetPoke = await d.checkSkinPokeThrough();

      // 3. Switch to Dance 1 and advance through a full 12s cycle, sampling EVERY second
      //    (covers outstretched-arm belly pose, stepping forward, AND t=9s overhead arm raise!)
      d.switchDance('dance_01', 0.0);
      await d.reset();
      for (let sec = 1; sec <= 12; sec++) {
        await d.stepFixed(stepsPerSec);
        await sampleCheckpoint('dance_01', sec);
      }

      // 4. Switch to Dance 3 (dance_04) cleanly and sample 6 seconds
      d.switchDance('dance_04', 0.5);
      for (let sec = 1; sec <= 6; sec++) {
        await d.stepFixed(stepsPerSec);
        await sampleCheckpoint('dance_04', sec);
      }
      (d as unknown as { renderNow?: () => void }).renderNow?.();
      return {
        activeDanceId: d.activeDanceId,
        colliderCount: d.colliderCount,
        bindingModes: d.bindingModes(),
        gpuErrors: d.gpuErrors,
        nanEvents: d.nanEvents,
        d2SubstepMs: Number(d2SubstepMs.toFixed(3)),
        checkpoints,
        afterReset: {
          nan: afterResetDiag.nanDetected,
          maxSpeed: afterResetDiag.maxSpeed,
          p99Stretch: afterResetStretch.p99StretchRatio,
          maxStretch: afterResetStretch.maxStretchRatio,
          torsoPokeCount: afterResetPoke.torsoPokeCount,
        },
      };
    });

    if (captureDir) {
      await page.screenshot({ path: `${captureDir}/dancer-dance2-loop2.png` });
    }

    page.off('pageerror', onPageErr);
    page.off('console', onConsole);
    await page.goto('about:blank');

    expect(pageErrors, 'pageErrors on dancer').toEqual([]);
    expect(consoleErrors, 'consoleErrors on dancer').toEqual([]);
    expect(samples.gpuErrors, 'WebGPU uncapturederror on dancer').toEqual([]);
    expect(samples.nanEvents, 'nanDetected events on dancer').toBe(0);
    expect(samples.colliderCount).toBe(48);
    expect(samples.bindingModes).toEqual(['webgpu-direct', 'webgpu-direct']);
    expect(samples.afterReset.nan, 'mid-dance reset nanDetected').toBe(false);
    expect(samples.afterReset.maxSpeed, 'mid-dance reset maxSpeed').toBeLessThan(4.0);
    expect(samples.afterReset.p99Stretch, 'mid-dance reset p99 edge stretch').toBeLessThan(1.20);
    expect(samples.afterReset.maxStretch, 'mid-dance reset max edge stretch').toBeLessThan(1.5);
    const d2Cps = samples.checkpoints.filter((c) => c.dance === 'dance_02');
    const lastD2 = d2Cps[d2Cps.length - 1]!;
    expect(lastD2.loop, 'completed >= 2 full loops of Dance 2').toBeGreaterThanOrEqual(2);

    const violations: string[] = [];
    // Guard against severe GPU regressions (e.g. unoptimized analyticSurfaceContact) while tolerating shared-GPU contention
    if (samples.d2SubstepMs > 12.0) {
      violations.push(`throughput: d2SubstepMs=${samples.d2SubstepMs}ms (> 12.0ms regression guard)`);
    }
    if (samples.afterReset.torsoPokeCount > 0) {
      violations.push(`afterReset: torsoPokeCount=${samples.afterReset.torsoPokeCount}`);
    }
    for (const cp of samples.checkpoints) {
      const tag = `${cp.dance} t=${cp.simSec}s (clip=${cp.clipT}s loop=${cp.loop})`;
      if (cp.nan) violations.push(`${tag}: nanDetected`);
      if (cp.vtOv > 0) violations.push(`${tag}: vtOverflow=${cp.vtOv}`);
      if (cp.eeOv > 0) violations.push(`${tag}: eeOverflow=${cp.eeOv}`);
      if (cp.cullOv > 0) violations.push(`${tag}: colliderCullOverflow=${cp.cullOv}`);
      if (cp.maxLogScale > -4.18) violations.push(`${tag}: maxLogScale=${cp.maxLogScale} (> dat-exact budget ceiling)`);
      if (cp.maxSpeed >= 12) violations.push(`${tag}: maxSpeed=${cp.maxSpeed}`);
      if (cp.p99Stretch >= 1.45) violations.push(`${tag}: p99Stretch=${cp.p99Stretch}`);
      if (cp.capeFreeMaxY > 1.85) violations.push(`${tag}: capeFreeMaxY=${cp.capeFreeMaxY}m (cape upward blow-up!)`);
      if (cp.capeLowerMaxY > 1.72) violations.push(`${tag}: capeLowerMaxY=${cp.capeLowerMaxY}m (lower cape launch!)`);
      if (cp.capeP99Stretch >= 1.75) violations.push(`${tag}: capeP99Stretch=${cp.capeP99Stretch}`);
      if (cp.capeMaxStretch >= 2.8) violations.push(`${tag}: capeMaxStretch=${cp.capeMaxStretch}`);
      if (cp.deepPiercedLegTris > 0) {
        violations.push(`${tag}: deepPiercedLegTris=${cp.deepPiercedLegTris} (${cp.worstLegLabel}: ${cp.minLegTriGap}m)`);
      }
      if (cp.piercedLegTris > 0) {
        violations.push(`${tag}: piercedLegTris=${cp.piercedLegTris} (${cp.worstLegLabel}: ${cp.minLegTriGap}m)`);
      }
      if (cp.penetratedTorsoTris > 0) {
        violations.push(`${tag}: penetratedTorsoTris=${cp.penetratedTorsoTris} (${cp.worstTorsoLabel}: ${cp.minTorsoTriGap}m)`);
      }
      if (cp.torsoPokeCount > 0 || cp.legPokeCount > 0) {
        violations.push(
          `${tag}: skinPoke(torso=${cp.torsoPokeCount}, leg=${cp.legPokeCount}, max=${(cp.maxPokeDepth * 1000).toFixed(1)}mm @ bindY=${cp.worstBindY}m)`,
        );
      }
    }
    expect(violations, `Dancer airtight physics/penetration violations (d2SubstepMs=${samples.d2SubstepMs}ms)`).toEqual([]);
  });
});

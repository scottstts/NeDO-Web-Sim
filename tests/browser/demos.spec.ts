import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim standalone demos smoke tests', () => {
  test('loads the gallery root and atelier/gelee/mecanique showcases with zero console/page/GPU errors', async ({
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
    expect(links).toEqual(['/examples/atelier/index.html', '/examples/gelee/index.html', '/examples/mecanique/index.html']);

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
      await page.waitForTimeout(2200);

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
        bodyTelemetry: () => Promise<Array<{ centerOfMass: Vec3 }>>;
        rigidStates: () => Promise<Array<{ label?: string; position: Vec3; rotation: Quat; angularVelocity: Vec3 }>>;
        telemetry: () => { fps: number; realTimeFactor: number; substepCap: number };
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
            com: (await m.bodyTelemetry()).map((b) => b.centerOfMass),
            rigid: await m.rigidStates(),
            fps: m.telemetry().fps,
            realTimeFactor: m.telemetry().realTimeFactor,
            substepCap: m.telemetry().substepCap,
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
      };

      // 4a. Grasp (default on load): driven gripper squeezes, lifts, holds and re-seats a soft rubber ball
      await page.goto('/examples/mecanique/');
      await waitReady();
      await waitSim(3.5); // hold phase of the 6.5 s choreography
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-grasp.png` });
      const grasp = await snapshot();
      expectHealthy(grasp, 'grasp');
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

      // 4b. Mobile: revolute chain + two-way attached silk pennants
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setStudy('mobile'));
      await waitReady();
      await waitSim(0.55); // released from horizontal: by now the free end has fallen well below the pivot
      const falling = await snapshot();
      expect(falling.rigid[5].position[1], 'chain tip has swung down (m)').toBeLessThan(1.2);
      await waitSim(1.2);
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.impulse());
      await waitSim(1.8);
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-mobile.png` });
      const mobile = await snapshot();
      expectHealthy(mobile, 'mobile');
      expect(mobile.study).toBe('mobile');
      expect(mobile.stats).toMatchObject({ rigidBodyCount: 6, jointCount: 6 });
      expect(mobile.modes.length).toBe(2);
      expect(maxAnchorGap(mobile.rigid, 0.1), 'revolute anchor gap (m)').toBeLessThan(5e-3);

      // 4c. Cushion: weight sinks into a big soft cushion and can be picked up with the pointer
      await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.setStudy('cushion'));
      await waitReady();
      await waitSim(2.2);
      if (captureDir) await page.screenshot({ path: `${captureDir}/mecanique-cushion.png` });
      const cushion = await snapshot();
      expectHealthy(cushion, 'cushion');
      expect(cushion.study).toBe('cushion');
      expect(cushion.stats).toMatchObject({ rigidBodyCount: 1, jointCount: 0 });
      expect(cushion.modes.length).toBe(2); // cover + piping, both skinned by the cushion's cage
      const weight = cushion.rigid.find((b) => b.label === 'proof-weight')!;
      // resting in the cushion: an undeformed 0.124 m cushion would hold the weight's centre at ~0.168 m
      expect(weight.position[1], 'weight has sunk into the cushion (m)').toBeLessThan(0.16);
      expect(weight.position[1]).toBeGreaterThan(0.11);
      expect(Math.hypot(...weight.angularVelocity), 'weight at rest (rad/s)').toBeLessThan(0.5);

      // pick the weight up by its knob with the pointer, carry it, let go
      const hold = await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabPoint());
      expect(hold).not.toBeNull();
      await page.mouse.move(hold!.x, hold!.y + 14); // just under the knob, on the weight's body
      await page.mouse.down();
      for (let i = 1; i <= 12; i++) {
        await page.mouse.move(hold!.x, hold!.y + 14 - i * 14);
        await page.waitForTimeout(40);
      }
      await page.waitForTimeout(1500);
      const carried = await snapshot();
      expect(await page.evaluate(() => (window as unknown as { __mecanique: MecaniqueHook }).__mecanique.grabbing())).toBe(true);
      expect(carried.rigid[0].position[1] - weight.position[1], 'weight lifted by the pointer (m)').toBeGreaterThan(0.08);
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
});

import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim standalone demos smoke tests', () => {
  test('loads the gallery root and atelier/gelee showcases with zero console/page/GPU errors', async ({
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
    expect(links).toEqual(['/examples/atelier/index.html', '/examples/gelee/index.html']);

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
  });
});

import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim standalone demos smoke tests', () => {
  test('loads bare-webgpu, three-webgpu, and three-webgl demos with zero console/page/GPU errors', async ({
    page,
  }) => {
    const demos = ['/examples/bare-webgpu/', '/examples/three-webgpu/', '/examples/three-webgl/'];
    for (const url of demos) {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const onPageErr = (err: Error) => pageErrors.push(err.message);
      const onConsole = (msg: { type(): string; text(): string }) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      };
      page.on('pageerror', onPageErr);
      page.on('console', onConsole);

      await page.goto(url);
      await page.waitForSelector('canvas');
      // Let live rAF physics + rendering run for ~1 second
      await page.waitForTimeout(1000);

      const info = await page.evaluate(() => {
        const c = document.querySelector('canvas') as HTMLCanvasElement | null;
        const stats = document.getElementById('stats')?.textContent ?? '';
        return {
          hasCanvas: Boolean(c),
          width: c?.width ?? 0,
          height: c?.height ?? 0,
          stats,
        };
      });

      page.off('pageerror', onPageErr);
      page.off('console', onConsole);

      expect(pageErrors, `pageErrors on ${url}`).toEqual([]);
      expect(consoleErrors, `consoleErrors on ${url}`).toEqual([]);
      expect(info.hasCanvas).toBe(true);
      expect(info.width).toBeGreaterThan(0);
      expect(info.height).toBeGreaterThan(0);
      expect(info.stats).not.toContain('Error');
      await page.goto('about:blank');
    }
  });
});

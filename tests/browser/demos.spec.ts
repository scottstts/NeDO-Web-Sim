import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim standalone demos smoke tests', () => {
  test('loads the gallery root and atelier/gelee showcases with zero console/page/GPU errors', async ({
    page,
  }) => {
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

    const demos = [
      '/examples/atelier/',
      '/examples/gelee/',
    ];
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

import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests/browser',
  reporter: 'list',
  timeout: 120_000,
  retries: 0,
  workers: 1,
  use: {
    baseURL: 'http://127.0.0.1:4177',
    channel: 'chrome',
    headless: true,
    launchOptions: {
      args: [
        '--enable-unsafe-webgpu',
        '--use-angle=metal',
      ],
    },
  },
  webServer: {
    command: 'node scripts/vite-test-server.mjs',
    url: 'http://127.0.0.1:4177/tests/browser/harness.html',
    reuseExistingServer: false,
    timeout: 30_000,
  },
});

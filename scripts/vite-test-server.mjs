#!/usr/bin/env node
/**
 * Minimal Vite dev server wrapper for Playwright browser tests that exits immediately on SIGTERM/SIGINT.
 */
import { createServer } from 'vite';

const server = await createServer({
  configFile: false,
  server: {
    host: '127.0.0.1',
    port: 4177,
    strictPort: true,
    hmr: false,
  },
});

await server.listen();
console.log('nedo-web-sim test server ready on http://127.0.0.1:4177');

const shutdown = () => {
  void server.close().finally(() => process.exit(0));
  setTimeout(() => process.exit(0), 250).unref();
};
process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);

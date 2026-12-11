#!/usr/bin/env node
/**
 * Runs all browser WebGPU Playwright spec suites sequentially (one fresh browser lifecycle
 * per suite to avoid Chrome Dawn multi-device teardown stalls and GPU contention).
 */
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

const specs = [
  'tests/browser/webgpu-parity.spec.ts',
  'tests/browser/webgpu-rigid.spec.ts',
  'tests/browser/webgpu-physics.spec.ts',
  'tests/browser/webgpu-contracts.spec.ts',
  'tests/browser/webgpu-scaling.spec.ts',
  'tests/browser/webgpu-kinematic-stability.spec.ts',
  'tests/browser/webgpu-three.spec.ts',
  'tests/browser/demos.spec.ts',
];

const pw = resolve('node_modules/.bin/playwright');
for (const spec of specs) {
  console.log(`\n=== Running ${spec} ===`);
  execFileSync(pw, ['test', '--workers=1', spec], { stdio: 'inherit' });
}
console.log('\nAll browser WebGPU test suites passed!');

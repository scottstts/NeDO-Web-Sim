/**
 * Browser WebGPU test harness exposing `window.__nedoHarness` to Playwright E2E specs.
 */
import * as THREE from 'three';
import * as THREE_GPU from 'three/webgpu';
import * as Nedo from '../../src/index.ts';
import * as NedoThree from '../../src/three/index.ts';
import * as NedoWebGL from '../../src/webgl/index.ts';
import * as NedoTesting from '../../src/testing/index.ts';
import * as NedoWeights from '../../src/weights/index.ts';

declare global {
  interface Window {
    __nedoHarness: {
      THREE: typeof THREE;
      THREE_GPU: typeof THREE_GPU;
      Nedo: typeof Nedo;
      NedoThree: typeof NedoThree;
      NedoWebGL: typeof NedoWebGL;
      NedoTesting: typeof NedoTesting;
      NedoWeights: typeof NedoWeights;
      ready: boolean;
    };
  }
}

window.__nedoHarness = {
  THREE,
  THREE_GPU,
  Nedo,
  NedoThree,
  NedoWebGL,
  NedoTesting,
  NedoWeights,
  ready: true,
};

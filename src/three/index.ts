/**
 * `nedo-web-sim/three` — Three.js integration adapter supporting both
 * `WebGPURenderer` (zero-CPU-readback GPU-to-GPU sync) and `WebGLRenderer`
 * (headless WebGPU + non-blocking async staging ring).
 */

export {
  createThreeBinding,
  createGeometryFromCloth,
  createGeometryFromTetMesh,
  type ThreeBinding,
  type ThreeBindingMode,
  type ThreeBindingOptions,
} from './ThreeBinding.ts';

export {
  getWebGPUDevice,
  isThreeWebGPURenderer,
  type ThreeRendererLike,
} from './gpuBridge.ts';

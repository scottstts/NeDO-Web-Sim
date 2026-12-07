/**
 * Encapsulated Three.js WebGPURenderer backend bridge (verified against `three@0.187.0`).
 *
 * Isolates ALL access to `renderer.backend` into this single small module so any future
 * Three.js internal change degrades gracefully to async ring readback without crashing.
 */

import type { BufferAttribute } from 'three';

interface ThreeBackendLike {
  device?: GPUDevice;
  isWebGPUBackend?: boolean;
  get?(resource: object): { buffer?: GPUBuffer } | undefined;
  createAttribute?(attribute: BufferAttribute): void;
  createStorageAttribute?(attribute: BufferAttribute): void;
}

export interface ThreeRendererLike {
  domElement: HTMLCanvasElement;
  backend?: unknown;
  isWebGPURenderer?: boolean;
  isWebGLRenderer?: boolean;
}

/**
 * Extract the `GPUDevice` owned by a Three.js `WebGPURenderer` (after `await renderer.init()`).
 * Returns `undefined` for `WebGLRenderer` or uninitialized renderers.
 */
export function getWebGPUDevice(renderer: ThreeRendererLike | null | undefined): GPUDevice | undefined {
  const backend = renderer?.backend as ThreeBackendLike | undefined;
  const dev = backend?.device;
  if (dev && typeof dev.createBuffer === 'function' && typeof dev.queue?.submit === 'function') {
    return dev;
  }
  return undefined;
}

export function isThreeWebGPURenderer(renderer: ThreeRendererLike | null | undefined): boolean {
  return getWebGPUDevice(renderer) !== undefined;
}

/**
 * Retrieve (or lazily allocate) the underlying `GPUBuffer` of a Three.js `BufferAttribute`.
 * Returns `null` if the renderer is not WebGPU or uses an unrecognized backend layout,
 * enabling automatic fallback to async staging readback.
 */
export function getOrCreateThreeAttributeBuffer(
  renderer: ThreeRendererLike,
  attribute: BufferAttribute,
  minByteLength: number,
): GPUBuffer | null {
  const backend = renderer.backend as ThreeBackendLike | undefined;
  if (!backend || typeof backend.get !== 'function') return null;

  try {
    let data = backend.get(attribute);
    if (!data?.buffer) {
      const isStorage = Boolean((attribute as { isStorageBufferAttribute?: boolean }).isStorageBufferAttribute);
      if (isStorage && typeof backend.createStorageAttribute === 'function') {
        backend.createStorageAttribute(attribute);
      } else if (typeof backend.createAttribute === 'function') {
        backend.createAttribute(attribute);
      }
      data = backend.get(attribute);
    }
    const buf = data?.buffer;
    if (buf && typeof buf.size === 'number' && buf.size >= minByteLength) {
      return buf;
    }
    return null;
  } catch {
    return null;
  }
}

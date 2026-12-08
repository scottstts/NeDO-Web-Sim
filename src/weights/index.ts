import { parseNedoWeights, type ParsedNedoWeights } from '../core/weights.ts';

export const DEFAULT_WEIGHTS_FP32_URL = new URL(
  '../../assets/weights/nedo-2026-12-05.fp32.nedw',
  import.meta.url,
);

export const DEFAULT_WEIGHTS_FP16_URL = new URL(
  '../../assets/weights/nedo-2026-12-05.fp16.nedw',
  import.meta.url,
);

export const RIGID_WEIGHTS_FP32_URL = new URL(
  '../../assets/weights/nedo-rigid-pr8.fp32.nedw',
  import.meta.url,
);

export const RIGID_WEIGHTS_FP16_URL = new URL(
  '../../assets/weights/nedo-rigid-pr8.fp16.nedw',
  import.meta.url,
);

export const LOCAL_DEFORMABLE_WEIGHTS_FP32_URL = new URL(
  '../../assets/weights/nedo-deformable-local-pr8.fp32.nedw',
  import.meta.url,
);

export const LOCAL_DEFORMABLE_WEIGHTS_FP16_URL = new URL(
  '../../assets/weights/nedo-deformable-local-pr8.fp16.nedw',
  import.meta.url,
);

let _cachedFp32: Promise<ParsedNedoWeights> | null = null;
let _cachedFp16: Promise<ParsedNedoWeights> | null = null;
let _cachedRigidFp32: Promise<ParsedNedoWeights> | null = null;
let _cachedRigidFp16: Promise<ParsedNedoWeights> | null = null;
let _cachedLocalDefFp32: Promise<ParsedNedoWeights> | null = null;
let _cachedLocalDefFp16: Promise<ParsedNedoWeights> | null = null;

async function fetchOrReadUrl(url: URL): Promise<ArrayBuffer> {
  if (url.protocol === 'file:') {
    // Node.js / Vitest path (dynamic specifier keeps browser bundlers clean)
    const fsModule = 'node:fs/promises';
    const fs = (await import(/* @vite-ignore */ fsModule)) as {
      readFile: (path: URL) => Promise<Uint8Array>;
    };
    const buf = await fs.readFile(url);
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch bundled NeDO weights (${url.href}): HTTP ${resp.status}`);
  }
  return resp.arrayBuffer();
}

/**
 * Load and validate the bundled pretrained NeDO deformable checkpoint (`2026-12-05`, Apache-2.0).
 * Cached after first load. Works in browsers (Vite/Rollup/Webpack/ESM) and Node.js.
 */
export function loadDefaultWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cachedFp16) {
      _cachedFp16 = fetchOrReadUrl(DEFAULT_WEIGHTS_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cachedFp16;
  }
  if (!_cachedFp32) {
    _cachedFp32 = fetchOrReadUrl(DEFAULT_WEIGHTS_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cachedFp32;
}

/**
 * Load and validate the bundled pretrained `NeDORigid` checkpoint (Newton Neural PR #8, Apache-2.0).
 * Experimental rigid-body & articulation optimizer (455,048 params: 1.74 MiB FP32 / 889 KiB FP16).
 */
export function loadRigidWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cachedRigidFp16) {
      _cachedRigidFp16 = fetchOrReadUrl(RIGID_WEIGHTS_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cachedRigidFp16;
  }
  if (!_cachedRigidFp32) {
    _cachedRigidFp32 = fetchOrReadUrl(RIGID_WEIGHTS_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cachedRigidFp32;
}

/**
 * Load and validate the optional local-frame isotropic `NeDODeformable` checkpoint
 * (Newton Neural PR #8, Apache-2.0, 113,380 params).
 */
export function loadLocalDeformableWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cachedLocalDefFp16) {
      _cachedLocalDefFp16 = fetchOrReadUrl(LOCAL_DEFORMABLE_WEIGHTS_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cachedLocalDefFp16;
  }
  if (!_cachedLocalDefFp32) {
    _cachedLocalDefFp32 = fetchOrReadUrl(LOCAL_DEFORMABLE_WEIGHTS_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cachedLocalDefFp32;
}

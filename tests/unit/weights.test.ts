import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  NEDO_DEFORMABLE_LOCAL_PARAM_COUNT,
  NEDO_PARAM_COUNT,
  NEDO_RIGID_INPUT_SIZE,
  NEDO_RIGID_PARAM_COUNT,
  NEDO_RIGID_WIDTH,
  NEDO_WIDTH,
  RIGID_WEIGHT_OFFSETS,
  WEIGHT_OFFSETS,
  encodeFloat32ToFloat16Array,
  float16BitsToFloat32,
  parseNedoWeights,
} from '../../src/core/weights.ts';
import {
  loadDefaultWeights,
  loadLocalDeformableWeights,
  loadRigidWeights,
} from '../../src/weights/index.ts';
import { WeightsFormatError } from '../../src/core/types.ts';

const manifestPath = resolve('assets/weights/nedo-2026-12-05.manifest.json');
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
const rigidManifest = JSON.parse(readFileSync(resolve('assets/weights/nedo-rigid-pr8.manifest.json'), 'utf8'));
const localDefManifest = JSON.parse(
  readFileSync(resolve('assets/weights/nedo-deformable-local-pr8.manifest.json'), 'utf8'),
);

describe('NEDW weights format and bundled checkpoint', () => {
  it('loads and validates bundled fp32 weights with exact manifest CRC32 and params', async () => {
    const w = await loadDefaultWeights('fp32');
    expect(w.version).toBe(1);
    expect(w.dtype).toBe('fp32');
    expect(w.width).toBe(NEDO_WIDTH);
    expect(w.depth).toBe(1);
    expect(w.paramCount).toBe(NEDO_PARAM_COUNT);
    expect(w.initialScale).toBeCloseTo(1e-4, 9);
    expect(w.payloadCrc32).toBe(manifest.artifacts.fp32.payloadCrc32);
    expect(w.fp32.length).toBe(NEDO_PARAM_COUNT);
    // Spot check scale2B initialized near log(3) ~ 1.0986
    expect(w.fp32[WEIGHT_OFFSETS.scale2B]).toBeCloseTo(1.09679, 4);
  });

  it('loads and validates bundled fp16 weights closely matching fp32', async () => {
    const w32 = await loadDefaultWeights('fp32');
    const w16 = await loadDefaultWeights('fp16');
    expect(w16.dtype).toBe('fp16');
    expect(w16.payloadCrc32).toBe(manifest.artifacts.fp16.payloadCrc32);
    expect(w16.fp16Bits?.length).toBe(NEDO_PARAM_COUNT);

    let maxErr = 0;
    for (let i = 0; i < NEDO_PARAM_COUNT; i++) {
      const err = Math.abs(w32.fp32[i] - w16.fp32[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(2e-3);
  });

  it('round-trips fp32 -> fp16 -> fp32 accurately', () => {
    const sample = new Float32Array([0, -0, 1, -1, 0.0001, 3.14159, -42.5, 1e-4]);
    const h = encodeFloat32ToFloat16Array(sample);
    for (let i = 0; i < sample.length; i++) {
      const back = float16BitsToFloat32(h[i]);
      expect(Math.abs(back - sample[i])).toBeLessThan(Math.max(1e-6, Math.abs(sample[i]) * 1e-3));
    }
  });

  it('rejects corrupted CRC32 and invalid headers', () => {
    const raw = readFileSync(resolve('assets/weights/nedo-2026-12-05.fp32.nedw'));
    const badCrc = new Uint8Array(raw);
    badCrc[badCrc.length - 1] ^= 0xff;
    expect(() => parseNedoWeights(badCrc)).toThrow(WeightsFormatError);

    const badMagic = new Uint8Array(raw);
    badMagic[0] = 0x00;
    expect(() => parseNedoWeights(badMagic)).toThrow(WeightsFormatError);
  });

  it('loads and validates NEDW v2 NeDORigid fp32 & fp16 checkpoints with exact manifest CRC32', async () => {
    const w32 = await loadRigidWeights('fp32');
    expect(w32.version).toBe(2);
    expect(w32.modelKind).toBe('rigid');
    expect(w32.inputSize).toBe(NEDO_RIGID_INPUT_SIZE);
    expect(w32.width).toBe(NEDO_RIGID_WIDTH);
    expect(w32.depth).toBe(1);
    expect(w32.vectorSize).toBe(6);
    expect(w32.scaleSize).toBe(2);
    expect(w32.historyWindow).toBe(3);
    expect(w32.scaleResponse).toBe('log_reciprocal');
    expect(w32.paramCount).toBe(NEDO_RIGID_PARAM_COUNT);
    expect(w32.offsets.totalParams).toBe(RIGID_WEIGHT_OFFSETS.totalParams);
    expect(w32.initialScale).toBeCloseTo(1e-4, 9);
    expect(w32.initialRotationalScale).toBeCloseTo(1e-4, 9);
    expect(w32.scaleCarryRatio).toBeCloseTo(1e8, -2);
    expect(w32.payloadCrc32).toBe(rigidManifest.artifacts.fp32.payloadCrc32);

    const w16 = await loadRigidWeights('fp16');
    expect(w16.version).toBe(2);
    expect(w16.dtype).toBe('fp16');
    expect(w16.payloadCrc32).toBe(rigidManifest.artifacts.fp16.payloadCrc32);
    expect(w16.fp16Bits?.length).toBe(NEDO_RIGID_PARAM_COUNT);

    let maxErr = 0;
    for (let i = 0; i < NEDO_RIGID_PARAM_COUNT; i++) {
      const err = Math.abs(w32.fp32[i] - w16.fp32[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(3e-3);
  });

  it('loads and validates NEDW v2 local-frame NeDODeformable checkpoint', async () => {
    const w = await loadLocalDeformableWeights('fp32');
    expect(w.version).toBe(2);
    expect(w.modelKind).toBe('deformable-local');
    expect(w.width).toBe(96);
    expect(w.inputSize).toBe(9);
    expect(w.vectorSize).toBe(3);
    expect(w.scaleSize).toBe(1);
    expect(w.scaleResponse).toBe('original');
    expect(w.paramCount).toBe(NEDO_DEFORMABLE_LOCAL_PARAM_COUNT);
    expect(w.payloadCrc32).toBe(localDefManifest.artifacts.fp32.payloadCrc32);
  });
});

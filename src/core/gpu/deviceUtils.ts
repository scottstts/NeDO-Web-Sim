import {
  WebGPUUnavailableError,
  type CapabilityReport,
} from '../types.ts';
import {
  NEDO_PARAM_COUNT,
  WEIGHT_OFFSETS,
  RIGID_WEIGHT_OFFSETS,
  NEDO_RIGID_PARAM_COUNT,
  encodeFloat32ToFloat16Array,
} from '../weights.ts';

/**
 * Probe WebGPU availability, shader-f16 support, and baseline hardware limits.
 * Never throws; returns `{ webgpu: false, ... }` when unavailable.
 */
export async function probeCapabilities(): Promise<CapabilityReport> {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const gpu = nav?.gpu;
  if (!gpu) {
    return {
      webgpu: false,
      shaderF16: false,
      maxStorageBuffersPerShaderStage: 0,
      maxBufferSize: 0,
      maxComputeWorkgroupStorageSize: 0,
    };
  }
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return {
        webgpu: false,
        shaderF16: false,
        maxStorageBuffersPerShaderStage: 0,
        maxBufferSize: 0,
        maxComputeWorkgroupStorageSize: 0,
      };
    }
    const info = adapter.info;
    return {
      webgpu: true,
      shaderF16: adapter.features.has('shader-f16'),
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      adapterInfo: info
        ? {
            vendor: info.vendor ?? '',
            architecture: info.architecture ?? '',
            device: info.device ?? '',
            description: info.description ?? '',
          }
        : undefined,
    };
  } catch {
    return {
      webgpu: false,
      shaderF16: false,
      maxStorageBuffersPerShaderStage: 0,
      maxBufferSize: 0,
      maxComputeWorkgroupStorageSize: 0,
    };
  }
}

/**
 * Request an internally owned GPUDevice, enabling `shader-f16` when requested and supported.
 */
export async function requestInternalWebGPUDevice(
  preferF16: boolean,
): Promise<{ device: GPUDevice; supportsF16: boolean }> {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const gpu = nav?.gpu;
  if (!gpu) {
    throw new WebGPUUnavailableError('navigator.gpu is not available in this browser/runtime.');
  }
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new WebGPUUnavailableError('No WebGPU GPUAdapter could be acquired.');
  }
  const supportsF16 = adapter.features.has('shader-f16');
  const requiredFeatures: GPUFeatureName[] = [];
  if (preferF16 && supportsF16) {
    requiredFeatures.push('shader-f16');
  }
  const device = await adapter.requestDevice({ requiredFeatures });
  return { device, supportsF16: device.features.has('shader-f16') };
}

/**
 * Total float count of the GPU-packed weight buffer (divisible by 4 for `array<vec4<f32/f16>>`).
 *
 * Layout (all offsets through `dir2B` are exact multiples of 4 floats = `vec4` aligned):
 *   0 .. 19967       : inputEnc0..norm2B (same offsets as WEIGHT_OFFSETS, linears transposed [in, out])
 *   19968 .. 56831   : mlp0W repacked as 4 contiguous [96, 96] slices (slice * 9216 + k * 96 + c)
 *   56832 .. 103679  : mlp0B..dir0B (same offsets as WEIGHT_OFFSETS, linears transposed [in, out])
 *   103680 .. 104063 : dir2W padded [96, 4] (xyz = 3 outputs, w = 0)
 *   104064 .. 104067 : dir2B padded [4] (xyz = 3 biases, w = 0)
 *   104068 .. 113283 : scale0W [96, 96] transposed
 *   113284 .. 113379 : scale0B [96]
 *   113380 .. 113667 : scale2W [96, 3] transposed
 *   113668 .. 113671 : scale2B [3] + 1 pad float
 */
export const GPU_PACKED_WEIGHT_FLOATS = 113_672;

export function packWeightsForGpu(fp32: Float32Array): Float32Array {
  if (fp32.length !== NEDO_PARAM_COUNT) {
    throw new Error(
      `packWeightsForGpu expected deformable-v1 weights of length ${NEDO_PARAM_COUNT}, got ${fp32.length}.`,
    );
  }
  const out = new Float32Array(GPU_PACKED_WEIGHT_FLOATS);
  // Copy biases & LayerNorm vectors for inputEnc0..dir0B
  out.set(fp32.subarray(0, WEIGHT_OFFSETS.dir2W), 0);

  const linearSpecs: readonly [number, number, number][] = [
    [WEIGHT_OFFSETS.inputEnc0W, 96, 9],
    [WEIGHT_OFFSETS.inputEnc2W, 96, 96],
    [WEIGHT_OFFSETS.projW, 96, 96],
    [WEIGHT_OFFSETS.mlp2W, 96, 384],
    [WEIGHT_OFFSETS.dir0W, 96, 96],
  ];

  for (const [offset, outDim, inDim] of linearSpecs) {
    for (let o = 0; o < outDim; o++) {
      for (let i = 0; i < inDim; i++) {
        out[offset + i * outDim + o] = fp32[offset + o * inDim + i];
      }
    }
  }

  // Repack mlp0W [384, 96] -> 4 contiguous [96, 96] slices [slice, k, c]
  const mlp0Off = WEIGHT_OFFSETS.mlp0W;
  for (let slice = 0; slice < 4; slice++) {
    for (let k = 0; k < 96; k++) {
      for (let c = 0; c < 96; c++) {
        const o = slice * 96 + c;
        out[mlp0Off + slice * 9216 + k * 96 + c] = fp32[mlp0Off + o * 96 + k];
      }
    }
  }

  // Repack dir2W [3, 96] -> padded [96, 4] and dir2B [3] -> padded [4]
  const dir2WOff = WEIGHT_OFFSETS.dir2W; // 103680
  for (let k = 0; k < 96; k++) {
    out[dir2WOff + k * 4 + 0] = fp32[dir2WOff + 0 * 96 + k];
    out[dir2WOff + k * 4 + 1] = fp32[dir2WOff + 1 * 96 + k];
    out[dir2WOff + k * 4 + 2] = fp32[dir2WOff + 2 * 96 + k];
    out[dir2WOff + k * 4 + 3] = 0;
  }
  const dir2BOff = 104_064;
  out[dir2BOff + 0] = fp32[WEIGHT_OFFSETS.dir2B + 0];
  out[dir2BOff + 1] = fp32[WEIGHT_OFFSETS.dir2B + 1];
  out[dir2BOff + 2] = fp32[WEIGHT_OFFSETS.dir2B + 2];
  out[dir2BOff + 3] = 0;

  // Pack scale_head weights right after dir2B (used by nnFinish.wgsl in FP32)
  const scale0WOut = 104_068;
  for (let o = 0; o < 96; o++) {
    for (let i = 0; i < 96; i++) {
      out[scale0WOut + i * 96 + o] = fp32[WEIGHT_OFFSETS.scale0W + o * 96 + i];
    }
  }
  const scale0BOut = 113_284;
  out.set(fp32.subarray(WEIGHT_OFFSETS.scale0B, WEIGHT_OFFSETS.scale0B + 96), scale0BOut);

  const scale2WOut = 113_380;
  for (let o = 0; o < 3; o++) {
    for (let i = 0; i < 96; i++) {
      out[scale2WOut + i * 3 + o] = fp32[WEIGHT_OFFSETS.scale2W + o * 96 + i];
    }
  }
  const scale2BOut = 113_668;
  out[scale2BOut + 0] = fp32[WEIGHT_OFFSETS.scale2B + 0];
  out[scale2BOut + 1] = fp32[WEIGHT_OFFSETS.scale2B + 1];
  out[scale2BOut + 2] = fp32[WEIGHT_OFFSETS.scale2B + 2];
  out[scale2BOut + 3] = 0;

  return out;
}

export function packWeightsForGpuF16(fp32: Float32Array): Uint16Array {
  const transposed = packWeightsForGpu(fp32);
  // GPU_PACKED_WEIGHT_FLOATS is divisible by 4 -> exact vec4<f16> alignment
  return encodeFloat32ToFloat16Array(transposed);
}

/**
 * Pack the 455,048-parameter NeDORigid checkpoint for 100%-coalesced `@workgroup_size(192)` WGSL kernels.
 *
 * All offsets stay identical to `RIGID_WEIGHT_OFFSETS` (455,048 floats total, divisible by 4):
 * - Hidden/wide linears (`enc0W`, `enc2W`, `projW`, `mlp0W`, `mlp2W`, `dir0W`, `scale0W`) are
 *   transposed from `[out, in]` to `[in, out]` so thread `t = 0..191` reads `W[k * outDim + t]`
 *   with unit stride across all 6 SIMDgroups.
 * - Narrow output heads (`dir2W [6, 192]`, `scale2W [2, 192]`) stay row-major `[out, 192]` so all
 *   192 threads read `W[o * 192 + t]` with unit stride for cooperative tree reduction.
 * - All biases and LayerNorm parameters remain unchanged at their canonical offsets.
 */
export function packRigidWeightsForGpu(fp32: Float32Array): Float32Array {
  const out = new Float32Array(NEDO_RIGID_PARAM_COUNT);
  out.set(fp32);

  const O = RIGID_WEIGHT_OFFSETS;
  const transposeSpecs: readonly [number, number, number][] = [
    [O.inputEnc0W, 192, 42],
    [O.inputEnc2W, 192, 192],
    [O.projW, 192, 192],
    [O.mlp0W, 768, 192],
    [O.mlp2W, 192, 768],
    [O.dir0W, 192, 192],
    [O.scale0W, 192, 192],
  ];

  for (const [offset, outDim, inDim] of transposeSpecs) {
    for (let o = 0; o < outDim; o++) {
      const srcRow = offset + o * inDim;
      for (let k = 0; k < inDim; k++) {
        out[offset + k * outDim + o] = fp32[srcRow + k];
      }
    }
  }

  return out;
}

/** Total `vec4<f16>` count of the K-blocked F16 NeDORigid weight buffer (114,051 vec4s = 456,204 f16s). */
export const GPU_PACKED_RIGID_F16_VEC4S = 114_051;

/**
 * Pack the 455,048-parameter NeDORigid checkpoint into K-blocked `array<vec4<f16>>` layout
 * for native `vec4<f16>` FMA kernels (`rigidNnEncodeF16`, `rigidNnUpdateF16`, `rigidNnScaleF16`):
 *
 * - `enc0W`   [192, 42]  -> [kb=0..10, o=0..191, 4] (k padded 42->44 with zeros)   @ 0      (2,112 vec4s)
 * - `enc0B`   [192]      -> [48, 4]                                                @ 2,112  (48 vec4s)
 * - `enc2W`   [192, 192] -> [kb=0..47, o=0..191, 4]                                @ 2,160  (9,216 vec4s)
 * - `enc2B`   [192]      -> [48, 4]                                                @ 11,376 (48 vec4s)
 * - `norm1W`  [192]      -> [48, 4]                                                @ 11,424 (48 vec4s)
 * - `norm1B`  [192]      -> [48, 4]                                                @ 11,472 (48 vec4s)
 * - `projW`   [192, 192] -> [kb=0..47, o=0..191, 4]                                @ 11,520 (9,216 vec4s)
 * - `projB`   [192]      -> [48, 4]                                                @ 20,736 (48 vec4s)
 * - `norm2W`  [192]      -> [48, 4]                                                @ 20,784 (48 vec4s)
 * - `norm2B`  [192]      -> [48, 4]                                                @ 20,832 (48 vec4s)
 * - `mlp0W`   [768, 192] -> [kb=0..47, j=0..3, t=0..191, 4] where o = 4*t + j      @ 20,880 (36,864 vec4s)
 * - `mlp0B`   [768]      -> [t=0..191, 4]                   where o = 4*t + j      @ 57,744 (192 vec4s)
 * - `mlp2W`   [192, 768] -> [kb=0..191, o=0..191, 4]                               @ 57,936 (36,864 vec4s)
 * - `mlp2B`   [192]      -> [48, 4]                                                @ 94,800 (48 vec4s)
 * - `outNormW`[192]      -> [48, 4]                                                @ 94,848 (48 vec4s)
 * - `outNormB`[192]      -> [48, 4]                                                @ 94,896 (48 vec4s)
 * - `dir0W`   [192, 192] -> [kb=0..47, o=0..191, 4]                                @ 94,944 (9,216 vec4s)
 * - `dir0B`   [192]      -> [48, 4]                                                @ 104,160(48 vec4s)
 * - `dir2W0`  [0..3,192] -> [t=0..191, 4]                                          @ 104,208(192 vec4s)
 * - `dir2W1`  [4..5,192] -> [t=0..191, 4] (zw = 0)                                 @ 104,400(192 vec4s)
 * - `dir2B`   [6]        -> [2, 4]        (zw of [1] = 0)                          @ 104,592(2 vec4s)
 * - `scale0W` [192, 192] -> [kb=0..47, o=0..191, 4]                                @ 104,594(9,216 vec4s)
 * - `scale0B` [192]      -> [48, 4]                                                @ 113,810(48 vec4s)
 * - `scale2W` [2, 192]   -> [t=0..191, 4] (zw = 0)                                 @ 113,858(192 vec4s)
 * - `scale2B` [2]        -> [1, 4]        (zw = 0)                                 @ 114,050(1 vec4s)
 */
export function packRigidWeightsForGpuF16(fp32: Float32Array): Uint16Array {
  const out = new Float32Array(GPU_PACKED_RIGID_F16_VEC4S * 4);
  const O = RIGID_WEIGHT_OFFSETS;

  const packKBlocked = (dstVec4: number, srcOff: number, outDim: number, inDim: number): void => {
    const kBlocks = Math.ceil(inDim / 4);
    for (let kb = 0; kb < kBlocks; kb++) {
      const k0 = kb * 4;
      for (let o = 0; o < outDim; o++) {
        const dst = (dstVec4 + kb * outDim + o) * 4;
        const srcRow = srcOff + o * inDim;
        for (let c = 0; c < 4; c++) {
          const k = k0 + c;
          out[dst + c] = k < inDim ? fp32[srcRow + k] : 0;
        }
      }
    }
  };

  const copyVec = (dstVec4: number, srcOff: number, len: number): void => {
    out.set(fp32.subarray(srcOff, srcOff + len), dstVec4 * 4);
  };

  packKBlocked(0, O.inputEnc0W, 192, 42);
  copyVec(2_112, O.inputEnc0B, 192);
  packKBlocked(2_160, O.inputEnc2W, 192, 192);
  copyVec(11_376, O.inputEnc2B, 192);
  copyVec(11_424, O.norm1W, 192);
  copyVec(11_472, O.norm1B, 192);

  packKBlocked(11_520, O.projW, 192, 192);
  copyVec(20_736, O.projB, 192);
  copyVec(20_784, O.norm2W, 192);
  copyVec(20_832, O.norm2B, 192);

  // mlp0W: [kb=0..47, j=0..3, t=0..191, 4] where o = 4*t + j
  for (let kb = 0; kb < 48; kb++) {
    const k0 = kb * 4;
    for (let j = 0; j < 4; j++) {
      for (let t = 0; t < 192; t++) {
        const o = t * 4 + j;
        const dst = (20_880 + (kb * 4 + j) * 192 + t) * 4;
        const srcRow = O.mlp0W + o * 192 + k0;
        out[dst + 0] = fp32[srcRow + 0];
        out[dst + 1] = fp32[srcRow + 1];
        out[dst + 2] = fp32[srcRow + 2];
        out[dst + 3] = fp32[srcRow + 3];
      }
    }
  }
  copyVec(57_744, O.mlp0B, 768);
  packKBlocked(57_936, O.mlp2W, 192, 768);
  copyVec(94_800, O.mlp2B, 192);
  copyVec(94_848, O.outNormW, 192);
  copyVec(94_896, O.outNormB, 192);
  packKBlocked(94_944, O.dir0W, 192, 192);
  copyVec(104_160, O.dir0B, 192);

  // dir2W0 [t] = (w[0,t], w[1,t], w[2,t], w[3,t]); dir2W1 [t] = (w[4,t], w[5,t], 0, 0)
  for (let t = 0; t < 192; t++) {
    const d0 = (104_208 + t) * 4;
    out[d0 + 0] = fp32[O.dir2W + 0 * 192 + t];
    out[d0 + 1] = fp32[O.dir2W + 1 * 192 + t];
    out[d0 + 2] = fp32[O.dir2W + 2 * 192 + t];
    out[d0 + 3] = fp32[O.dir2W + 3 * 192 + t];
    const d1 = (104_400 + t) * 4;
    out[d1 + 0] = fp32[O.dir2W + 4 * 192 + t];
    out[d1 + 1] = fp32[O.dir2W + 5 * 192 + t];
  }
  copyVec(104_592, O.dir2B, 6);

  packKBlocked(104_594, O.scale0W, 192, 192);
  copyVec(113_810, O.scale0B, 192);
  for (let t = 0; t < 192; t++) {
    const ds = (113_858 + t) * 4;
    out[ds + 0] = fp32[O.scale2W + 0 * 192 + t];
    out[ds + 1] = fp32[O.scale2W + 1 * 192 + t];
  }
  copyVec(114_050, O.scale2B, 2);

  return encodeFloat32ToFloat16Array(out);
}

/** Round byte size up to 4-byte WebGPU buffer alignment (minimum 16 bytes for valid binding). */
export function alignBufferSize(bytes: number): number {
  const aligned = (bytes + 3) & ~3;
  return Math.max(16, aligned);
}

export function createStorageBuffer(
  device: GPUDevice,
  label: string,
  byteLength: number,
  extraUsage = 0,
): GPUBuffer {
  return device.createBuffer({
    label,
    size: alignBufferSize(byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage,
  });
}

export function createStorageBufferWithData(
  device: GPUDevice,
  label: string,
  data: ArrayBufferView,
  extraUsage = 0,
): GPUBuffer {
  const size = alignBufferSize(data.byteLength);
  const buffer = device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage,
    mappedAtCreation: true,
  });
  new Uint8Array(buffer.getMappedRange()).set(
    new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
  );
  buffer.unmap();
  return buffer;
}

import {
  WebGPUUnavailableError,
  type CapabilityReport,
} from '../types.ts';
import {
  WEIGHT_OFFSETS,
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

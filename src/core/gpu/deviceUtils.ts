import {
  WebGPUUnavailableError,
  type CapabilityReport,
} from '../types.ts';
import {
  NEDO_PARAM_COUNT,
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
 * Transpose all Linear weight matrices from PyTorch [outDim, inDim] row-major
 * into GPU-coalesced [inDim, outDim] layout so @workgroup_size(96) threads read
 * 96 contiguous floats per input feature k.
 * Biases and LayerNorm vectors remain unchanged at the exact same WEIGHT_OFFSETS.
 */
export function packWeightsForGpu(fp32: Float32Array): Float32Array {
  const out = new Float32Array(fp32);
  const linearSpecs: readonly [number, number, number][] = [
    [WEIGHT_OFFSETS.inputEnc0W, 96, 9],
    [WEIGHT_OFFSETS.inputEnc2W, 96, 96],
    [WEIGHT_OFFSETS.projW, 96, 96],
    [WEIGHT_OFFSETS.mlp0W, 384, 96],
    [WEIGHT_OFFSETS.mlp2W, 96, 384],
    [WEIGHT_OFFSETS.dir0W, 96, 96],
    [WEIGHT_OFFSETS.dir2W, 3, 96],
    [WEIGHT_OFFSETS.scale0W, 96, 96],
    [WEIGHT_OFFSETS.scale2W, 3, 96],
  ];

  for (const [offset, outDim, inDim] of linearSpecs) {
    for (let o = 0; o < outDim; o++) {
      for (let i = 0; i < inDim; i++) {
        // W_T[i, o] = W[o, i]
        out[offset + i * outDim + o] = fp32[offset + o * inDim + i];
      }
    }
  }
  return out;
}

export function packWeightsForGpuF16(fp32: Float32Array): Uint16Array {
  const transposed = packWeightsForGpu(fp32);
  // Pad length to even u16 count (4-byte aligned GPU buffer)
  const paddedLen = (NEDO_PARAM_COUNT + 1) & ~1;
  const f16 = encodeFloat32ToFloat16Array(transposed);
  if (f16.length === paddedLen) return f16;
  const padded = new Uint16Array(paddedLen);
  padded.set(f16);
  return padded;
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

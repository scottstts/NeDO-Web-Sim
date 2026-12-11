import { WeightsFormatError } from './types.ts';

export const NEDW_MAGIC = 0x5744454e; // 'NEDW' little-endian
export const NEDW_HEADER_BYTES = 32;
export const NEDW_V2_HEADER_BYTES = 64;
export const NEDO_WIDTH = 96;
export const NEDO_DEPTH = 1;
export const NEDO_PARAM_COUNT = 113_574;
export const NEDO_RIGID_INPUT_SIZE = 42;
export const NEDO_RIGID_WIDTH = 192;
export const NEDO_RIGID_DEPTH = 1;
export const NEDO_RIGID_VECTOR_SIZE = 6;
export const NEDO_RIGID_SCALE_SIZE = 2;
export const NEDO_RIGID_HISTORY_WINDOW = 3;
export const NEDO_RIGID_PARAM_COUNT = 455_048;
export const NEDO_DEFORMABLE_LOCAL_PARAM_COUNT = 113_380;
export const NEDO_LAYER_NORM_EPS = 1e-5;
export const NEDO_MIN_LOG_SCALE = -20.0;
/**
 * Upper safety ceiling on NeDO `log_scale` (`exp(2.0) ≈ 7.39 m/iter`).
 * Unreachable in any valid physical step; prevents unbounded `scale_head` drift into `exp(+89) = Infinity`.
 */
export const NEDO_MAX_LOG_SCALE = 2.0;

export type NedoModelKind = 'deformable-v1' | 'rigid' | 'deformable-local';
export type NedoScaleResponse = 'original' | 'log_reciprocal';

export interface NedoWeightOffsets {
  readonly inputEnc0W: number;
  readonly inputEnc0B: number;
  readonly inputEnc2W: number;
  readonly inputEnc2B: number;
  readonly norm1W: number;
  readonly norm1B: number;
  readonly projW: number;
  readonly projB: number;
  readonly norm2W: number;
  readonly norm2B: number;
  readonly mlp0W: number;
  readonly mlp0B: number;
  readonly mlp2W: number;
  readonly mlp2B: number;
  readonly outNormW: number;
  readonly outNormB: number;
  readonly dir0W: number;
  readonly dir0B: number;
  readonly dir2W: number;
  readonly dir2B: number;
  readonly scale0W: number;
  readonly scale0B: number;
  readonly scale2W: number;
  readonly scale2B: number;
  readonly totalParams: number;
}

/**
 * Compute exact flat element offsets for any depth=1 NeDONetwork architecture.
 * Linear weights are stored row-major as [outFeatures, inFeatures].
 */
export function computeNedoWeightOffsets(
  inputSize: number,
  width: number,
  vectorSize: number,
  scaleSize: number,
): NedoWeightOffsets {
  let off = 0;
  const take = (n: number): number => {
    const start = off;
    off += n;
    return start;
  };
  const inputEnc0W = take(width * inputSize);
  const inputEnc0B = take(width);
  const inputEnc2W = take(width * width);
  const inputEnc2B = take(width);
  const norm1W = take(width);
  const norm1B = take(width);
  const projW = take(width * width);
  const projB = take(width);
  const norm2W = take(width);
  const norm2B = take(width);
  const mlp0W = take(4 * width * width);
  const mlp0B = take(4 * width);
  const mlp2W = take(width * 4 * width);
  const mlp2B = take(width);
  const outNormW = take(width);
  const outNormB = take(width);
  const dir0W = take(width * width);
  const dir0B = take(width);
  const dir2W = take(vectorSize * width);
  const dir2B = take(vectorSize);
  const scale0W = take(width * width);
  const scale0B = take(width);
  const scale2W = take(scaleSize * width);
  const scale2B = take(scaleSize);
  return {
    inputEnc0W,
    inputEnc0B,
    inputEnc2W,
    inputEnc2B,
    norm1W,
    norm1B,
    projW,
    projB,
    norm2W,
    norm2B,
    mlp0W,
    mlp0B,
    mlp2W,
    mlp2B,
    outNormW,
    outNormB,
    dir0W,
    dir0B,
    dir2W,
    dir2B,
    scale0W,
    scale0B,
    scale2W,
    scale2B,
    totalParams: off,
  };
}

/**
 * Exact flat element offsets into the 113,574-parameter v1 deformable weight array.
 * Canonical PyTorch layout: Linear weights are stored row-major as [outFeatures, inFeatures].
 */
export const WEIGHT_OFFSETS = {
  inputEnc0W: 0, // [96, 9]   = 864
  inputEnc0B: 864, // [96]     = 96
  inputEnc2W: 960, // [96, 96] = 9216
  inputEnc2B: 10_176, // [96]  = 96
  norm1W: 10_272, // [96]      = 96
  norm1B: 10_368, // [96]      = 96
  projW: 10_464, // [96, 96]   = 9216
  projB: 19_680, // [96]       = 96
  norm2W: 19_776, // [96]      = 96
  norm2B: 19_872, // [96]      = 96
  mlp0W: 19_968, // [384, 96]  = 36864
  mlp0B: 56_832, // [384]      = 384
  mlp2W: 57_216, // [96, 384]  = 36864
  mlp2B: 94_080, // [96]       = 96
  outNormW: 94_176, // [96]    = 96
  outNormB: 94_272, // [96]    = 96
  dir0W: 94_368, // [96, 96]   = 9216
  dir0B: 103_584, // [96]      = 96
  dir2W: 103_680, // [3, 96]   = 288
  dir2B: 103_968, // [3]       = 3
  scale0W: 103_971, // [96, 96]= 9216
  scale0B: 113_187, // [96]    = 96
  scale2W: 113_283, // [3, 96] = 288
  scale2B: 113_571, // [3]     = 3
  totalParams: 113_574,
} as const;

/**
 * Exact flat element offsets into the 455,048-parameter NeDORigid weight array
 * (input=42, width=192, depth=1, vector=6, scale=2).
 */
export const RIGID_WEIGHT_OFFSETS: NedoWeightOffsets = computeNedoWeightOffsets(
  NEDO_RIGID_INPUT_SIZE,
  NEDO_RIGID_WIDTH,
  NEDO_RIGID_VECTOR_SIZE,
  NEDO_RIGID_SCALE_SIZE,
);

export interface ParsedNedoWeights {
  readonly version: number;
  readonly dtype: 'fp32' | 'fp16';
  readonly modelKind: NedoModelKind;
  readonly inputSize: number;
  readonly width: number;
  readonly depth: number;
  readonly vectorSize: number;
  readonly scaleSize: number;
  readonly historyWindow: number;
  readonly scaleResponse: NedoScaleResponse;
  readonly paramCount: number;
  readonly initialScale: number;
  readonly initialRotationalScale: number;
  readonly scaleCarryRatio: number;
  readonly payloadCrc32: number;
  readonly offsets: NedoWeightOffsets;
  /** Always-available FP32 view of the parameters (decoded if source was fp16). */
  readonly fp32: Float32Array;
  /** Optional raw IEEE-754 uint16 bits if source was fp16 (or encoded on demand). */
  readonly fp16Bits?: Uint16Array;
}

// Precomputed standard IEEE 802.3 CRC32 table
const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC32_TABLE[i] = c >>> 0;
}

export function crc32Bytes(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);

/** Convert IEEE-754 float16 uint16 bit pattern to JS float32 number. */
export function float16BitsToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const frac = h & 0x03ff;

  if (exp === 0) {
    if (frac === 0) {
      _u32Tmp[0] = sign;
    } else {
      let m = frac;
      let e = -14;
      while ((m & 0x0400) === 0) {
        m <<= 1;
        e--;
      }
      _u32Tmp[0] = sign | ((e + 127) << 23) | ((m & 0x03ff) << 13);
    }
  } else if (exp === 31) {
    _u32Tmp[0] = sign | 0x7f800000 | (frac << 13);
  } else {
    _u32Tmp[0] = sign | ((exp + 112) << 23) | (frac << 13);
  }
  return _f32Tmp[0];
}

/** Convert JS float32 number to IEEE-754 round-to-nearest-even float16 uint16 bits. */
export function float32ToFloat16Bits(val: number): number {
  _f32Tmp[0] = val;
  const bits = _u32Tmp[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127;
  const frac = bits & 0x7fffff;

  if (exp === 128) {
    return sign | 0x7c00 | (frac !== 0 ? 0x0200 : 0);
  }
  if (exp > 15) {
    return sign | 0x7c00;
  }
  if (exp >= -14) {
    const lsb = (frac >>> 13) & 1;
    let rounded = frac + 0x0fff + lsb;
    if (rounded >= 0x800000) {
      exp += 1;
      rounded = 0;
      if (exp > 15) return sign | 0x7c00;
    }
    return sign | ((exp + 15) << 10) | (rounded >>> 13);
  }
  if (exp >= -24) {
    const shift = -14 - exp;
    const mant = 0x800000 | frac;
    const half = 1 << (shift + 12);
    const lsb = (mant >>> (shift + 13)) & 1;
    const rounded = (mant + (half - 1) + lsb) >>> (shift + 13);
    return sign | rounded;
  }
  return sign;
}

export function encodeFloat32ToFloat16Array(src: Float32Array): Uint16Array {
  const dst = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    dst[i] = float32ToFloat16Bits(src[i]);
  }
  return dst;
}

/**
 * Parse and validate a `.nedw` v1 or v2 binary weights buffer.
 * Verifies magic bytes, header version, architecture dimensions, byte length, finiteness, and CRC32.
 */
export function parseNedoWeights(input: ArrayBuffer | Uint8Array): ParsedNedoWeights {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);

  if (bytes.byteLength < NEDW_HEADER_BYTES) {
    throw new WeightsFormatError(
      `NEDW buffer too small (${bytes.byteLength} bytes; expected at least ${NEDW_HEADER_BYTES}).`,
    );
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== NEDW_MAGIC) {
    throw new WeightsFormatError(
      `Invalid NEDW header magic: 0x${magic.toString(16)} (expected 0x${NEDW_MAGIC.toString(16)} 'NEDW').`,
    );
  }

  const version = view.getUint32(4, true);
  if (version !== 1 && version !== 2) {
    throw new WeightsFormatError(`Unsupported NEDW version ${version} (expected 1 or 2).`);
  }

  const dtypeCode = view.getUint32(8, true);
  if (dtypeCode !== 0 && dtypeCode !== 1) {
    throw new WeightsFormatError(`Unsupported NEDW dtype code ${dtypeCode} (expected 0=fp32 or 1=fp16).`);
  }
  const dtype = dtypeCode === 0 ? 'fp32' : 'fp16';

  const width = view.getUint32(12, true);
  const depth = view.getUint32(16, true);
  const paramCount = view.getUint32(20, true);
  const initialScale = view.getFloat32(24, true);
  const expectedCrc = view.getUint32(28, true);

  let headerBytes = NEDW_HEADER_BYTES;
  let modelKind: NedoModelKind = 'deformable-v1';
  let inputSize = 9;
  let vectorSize = 3;
  let scaleSize = 3;
  let historyWindow = 1;
  let scaleResponse: NedoScaleResponse = 'original';
  let initialRotationalScale = 0;
  let scaleCarryRatio = 0;

  if (version === 1) {
    if (width !== NEDO_WIDTH || depth !== NEDO_DEPTH || paramCount !== NEDO_PARAM_COUNT) {
      throw new WeightsFormatError(
        `Unsupported NEDW v1 architecture: width=${width}, depth=${depth}, params=${paramCount} ` +
          `(expected width=${NEDO_WIDTH}, depth=${NEDO_DEPTH}, params=${NEDO_PARAM_COUNT}).`,
      );
    }
  } else {
    headerBytes = NEDW_V2_HEADER_BYTES;
    if (bytes.byteLength < NEDW_V2_HEADER_BYTES) {
      throw new WeightsFormatError(
        `NEDW v2 buffer too small (${bytes.byteLength} bytes; expected at least ${NEDW_V2_HEADER_BYTES}).`,
      );
    }
    const kindCode = view.getUint32(32, true);
    if (kindCode === 0) modelKind = 'deformable-v1';
    else if (kindCode === 1) modelKind = 'rigid';
    else if (kindCode === 2) modelKind = 'deformable-local';
    else {
      throw new WeightsFormatError(`Unsupported NEDW v2 modelKind code ${kindCode}.`);
    }
    inputSize = view.getUint32(36, true);
    vectorSize = view.getUint32(40, true);
    scaleSize = view.getUint32(44, true);
    historyWindow = view.getUint32(48, true);
    const respCode = view.getUint32(52, true);
    if (respCode === 0) scaleResponse = 'original';
    else if (respCode === 1) scaleResponse = 'log_reciprocal';
    else {
      throw new WeightsFormatError(`Unsupported NEDW v2 scaleResponse code ${respCode}.`);
    }
    initialRotationalScale = view.getFloat32(56, true);
    scaleCarryRatio = view.getFloat32(60, true);

    if (depth !== 1) {
      throw new WeightsFormatError(`Unsupported NEDW v2 depth=${depth} (only depth=1 is supported).`);
    }
    if (modelKind === 'rigid') {
      if (
        width !== NEDO_RIGID_WIDTH ||
        vectorSize !== NEDO_RIGID_VECTOR_SIZE ||
        scaleSize !== NEDO_RIGID_SCALE_SIZE ||
        historyWindow < 1 ||
        inputSize !== 6 + 12 * historyWindow
      ) {
        throw new WeightsFormatError(
          `Unsupported NeDORigid architecture: input=${inputSize}, width=${width}, vec=${vectorSize}, ` +
            `scale=${scaleSize}, historyWindow=${historyWindow}.`,
        );
      }
      if (!(Number.isFinite(initialRotationalScale) && initialRotationalScale > 0)) {
        throw new WeightsFormatError(`Invalid NeDORigid initialRotationalScale=${initialRotationalScale}.`);
      }
      if (!(Number.isFinite(scaleCarryRatio) && scaleCarryRatio >= 1)) {
        throw new WeightsFormatError(`Invalid NeDORigid scaleCarryRatio=${scaleCarryRatio}.`);
      }
    } else if (modelKind === 'deformable-local') {
      if (width !== 96 || inputSize !== 9 || vectorSize !== 3 || scaleSize !== 1 || historyWindow !== 1) {
        throw new WeightsFormatError(
          `Unsupported NeDODeformable local architecture: input=${inputSize}, width=${width}, vec=${vectorSize}, scale=${scaleSize}.`,
        );
      }
    } else {
      if (width !== 96 || inputSize !== 9 || vectorSize !== 3 || scaleSize !== 3 || historyWindow !== 1) {
        throw new WeightsFormatError(
          `Unsupported NeDODeformable v1 architecture: input=${inputSize}, width=${width}, vec=${vectorSize}, scale=${scaleSize}.`,
        );
      }
    }
  }

  const offsets = computeNedoWeightOffsets(inputSize, width, vectorSize, scaleSize);
  if (paramCount !== offsets.totalParams) {
    throw new WeightsFormatError(
      `NEDW paramCount mismatch: header says ${paramCount}, architecture requires ${offsets.totalParams}.`,
    );
  }
  if (!(Number.isFinite(initialScale) && initialScale > 0)) {
    throw new WeightsFormatError(`Invalid NEDW initialScale=${initialScale}.`);
  }

  const elemBytes = dtype === 'fp32' ? 4 : 2;
  const expectedLength = headerBytes + paramCount * elemBytes;
  if (bytes.byteLength !== expectedLength) {
    throw new WeightsFormatError(
      `NEDW payload size mismatch: got ${bytes.byteLength} bytes, expected ${expectedLength}.`,
    );
  }

  const payload = bytes.subarray(headerBytes);
  const actualCrc = crc32Bytes(payload);
  if (actualCrc !== expectedCrc) {
    throw new WeightsFormatError(
      `NEDW CRC32 checksum mismatch: got 0x${actualCrc.toString(16)}, expected 0x${expectedCrc.toString(16)}.`,
    );
  }

  if (dtype === 'fp32') {
    const fp32 = new Float32Array(paramCount);
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    for (let i = 0; i < paramCount; i++) {
      const v = dv.getFloat32(i * 4, true);
      if (!Number.isFinite(v)) {
        throw new WeightsFormatError(`Non-finite fp32 weight at index ${i}.`);
      }
      fp32[i] = v;
    }
    return {
      version,
      dtype,
      modelKind,
      inputSize,
      width,
      depth,
      vectorSize,
      scaleSize,
      historyWindow,
      scaleResponse,
      paramCount,
      initialScale,
      initialRotationalScale,
      scaleCarryRatio,
      payloadCrc32: actualCrc,
      offsets,
      fp32,
    };
  }

  const fp16Bits = new Uint16Array(paramCount);
  const fp32 = new Float32Array(paramCount);
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  for (let i = 0; i < paramCount; i++) {
    const bits = dv.getUint16(i * 2, true);
    fp16Bits[i] = bits;
    const v = float16BitsToFloat32(bits);
    if (!Number.isFinite(v)) {
      throw new WeightsFormatError(`Non-finite fp16 weight at index ${i}.`);
    }
    fp32[i] = v;
  }
  return {
    version,
    dtype,
    modelKind,
    inputSize,
    width,
    depth,
    vectorSize,
    scaleSize,
    historyWindow,
    scaleResponse,
    paramCount,
    initialScale,
    initialRotationalScale,
    scaleCarryRatio,
    payloadCrc32: actualCrc,
    offsets,
    fp32,
    fp16Bits,
  };
}

/**
 * Load weights from an explicit ArrayBuffer, Uint8Array, URL, or fetchable URL string.
 */
export async function resolveWeights(
  source: ArrayBuffer | Uint8Array | string | URL,
): Promise<ParsedNedoWeights> {
  if (source instanceof ArrayBuffer || source instanceof Uint8Array) {
    return parseNedoWeights(source);
  }
  const url = source instanceof URL ? source.href : source;
  const response = await fetch(url);
  if (!response.ok) {
    throw new WeightsFormatError(`Failed to fetch weights from ${url}: HTTP ${response.status}`);
  }
  const buffer = await response.arrayBuffer();
  return parseNedoWeights(buffer);
}

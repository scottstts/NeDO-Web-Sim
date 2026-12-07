import { WeightsFormatError } from './types.ts';

export const NEDW_MAGIC = 0x5744454e; // 'NEDW' little-endian
export const NEDW_HEADER_BYTES = 32;
export const NEDO_WIDTH = 96;
export const NEDO_DEPTH = 1;
export const NEDO_PARAM_COUNT = 113_574;
export const NEDO_LAYER_NORM_EPS = 1e-5;
export const NEDO_MIN_LOG_SCALE = -20.0;

/**
 * Exact flat element offsets into the 113,574-parameter packed weight array.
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

export interface ParsedNedoWeights {
  readonly version: number;
  readonly dtype: 'fp32' | 'fp16';
  readonly width: number;
  readonly depth: number;
  readonly paramCount: number;
  readonly initialScale: number;
  readonly payloadCrc32: number;
  /** Always-available FP32 view of the 113,574 parameters (decoded if source was fp16). */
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
 * Parse and validate a `.nedw` binary weights buffer.
 * Verifies magic bytes, header version, architecture dimensions, byte length, and CRC32.
 */
export function parseNedoWeights(input: ArrayBuffer | Uint8Array): ParsedNedoWeights {
  const bytes =
    input instanceof Uint8Array
      ? input
      : new Uint8Array(input);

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
  if (version !== 1) {
    throw new WeightsFormatError(`Unsupported NEDW version ${version} (expected 1).`);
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

  if (width !== NEDO_WIDTH || depth !== NEDO_DEPTH || paramCount !== NEDO_PARAM_COUNT) {
    throw new WeightsFormatError(
      `Unsupported NeDO architecture: width=${width}, depth=${depth}, params=${paramCount} ` +
        `(expected width=${NEDO_WIDTH}, depth=${NEDO_DEPTH}, params=${NEDO_PARAM_COUNT}).`,
    );
  }

  const elemBytes = dtype === 'fp32' ? 4 : 2;
  const expectedLength = NEDW_HEADER_BYTES + paramCount * elemBytes;
  if (bytes.byteLength !== expectedLength) {
    throw new WeightsFormatError(
      `NEDW payload size mismatch: got ${bytes.byteLength} bytes, expected ${expectedLength}.`,
    );
  }

  const payload = bytes.subarray(NEDW_HEADER_BYTES);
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
    return { version, dtype, width, depth, paramCount, initialScale, payloadCrc32: actualCrc, fp32 };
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
  return { version, dtype, width, depth, paramCount, initialScale, payloadCrc32: actualCrc, fp32, fp16Bits };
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

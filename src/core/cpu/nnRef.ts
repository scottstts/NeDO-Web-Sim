/**
 * Exact TypeScript FP32 reference implementation of NeDO's LearnedOptimizer(width=96, depth=1).
 * Mirrors `zhojyu/nedo/nedo/nn/network.py` (with optional per-group normalization support).
 * Used for deterministic Node.js parity verification and tiny-mesh CPU reference tests.
 */

import type { CSRGraph } from '../mesh/topology.ts';
import {
  NEDO_LAYER_NORM_EPS,
  NEDO_MAX_LOG_SCALE,
  NEDO_MIN_LOG_SCALE,
  NEDO_WIDTH,
  WEIGHT_OFFSETS,
} from '../weights.ts';

export const F32_TINY = 1.1754943508222875e-38;
const INV_SQRT2 = 0.7071067811865475;

/** Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7). */
export function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

export function geluExact(x: number): number {
  return 0.5 * x * (1.0 + erfApprox(x * INV_SQRT2));
}

export function softClip(x: number): number {
  return 10.0 * Math.tanh(x * 0.1);
}

export interface OptimizerHistory {
  lastGradient: Float32Array; // [N * 3]
  lastUpdate: Float32Array; // [N * 3]
  logScale: Float32Array; // [numGroups * 3]
}

export function createInitialHistory(
  numVertices: number,
  initialScale = 1e-4,
  numGroups = 1,
): OptimizerHistory {
  const logInit = Math.log(initialScale);
  const logScale = new Float32Array(numGroups * 3);
  logScale.fill(logInit);
  return {
    lastGradient: new Float32Array(numVertices * 3),
    lastUpdate: new Float32Array(numVertices * 3),
    logScale,
  };
}

export interface NnForwardDebug {
  readonly features: Float32Array; // [N * 9]
  readonly h0: Float32Array; // [N * 96]
  readonly v: Float32Array; // [N * 96]
  readonly mean: Float32Array; // [N * 96]
  readonly normalized: Float32Array; // [N * 96]
  readonly pooled: Float32Array; // [numGroups * 96]
  readonly direction: Float32Array; // [N * 3]
  readonly nextLogScale: Float32Array; // [numGroups * 3]
  readonly update: Float32Array; // [N * 3]
  readonly rawGradient: Float32Array; // [N * 3]
  readonly groupGradRms: Float32Array; // [numGroups]
}

function layerNormRow(
  src: Float32Array,
  srcOff: number,
  dst: Float32Array,
  dstOff: number,
  weights: Float32Array,
  gammaOff: number,
  betaOff: number,
  width = NEDO_WIDTH,
): void {
  let sum = 0;
  for (let c = 0; c < width; c++) sum += src[srcOff + c];
  const mean = sum / width;

  let varSum = 0;
  for (let c = 0; c < width; c++) {
    const d = src[srcOff + c] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / width + NEDO_LAYER_NORM_EPS);
  for (let c = 0; c < width; c++) {
    dst[dstOff + c] =
      (src[srcOff + c] - mean) * invStd * weights[gammaOff + c] + weights[betaOff + c];
  }
}

function linearRow(
  x: Float32Array,
  xOff: number,
  out: Float32Array,
  outOff: number,
  weights: Float32Array,
  wOff: number,
  bOff: number,
  inDim: number,
  outDim: number,
  activation: 'none' | 'silu' | 'gelu' | 'tanh' = 'none',
  addResidualFrom?: Float32Array,
  resOff = 0,
): void {
  for (let o = 0; o < outDim; o++) {
    let acc = weights[bOff + o];
    const rowW = wOff + o * inDim;
    for (let i = 0; i < inDim; i++) {
      acc += weights[rowW + i] * x[xOff + i];
    }
    if (activation === 'silu') acc = silu(acc);
    else if (activation === 'gelu') acc = geluExact(acc);
    else if (activation === 'tanh') acc = Math.tanh(acc);
    if (addResidualFrom !== undefined) {
      acc += addResidualFrom[resOff + o];
    }
    out[outOff + o] = acc;
  }
}

/**
 * Exact reference forward pass of LearnedOptimizer(width=96, depth=1).
 * Supports per-vertex `groupIds` (default all 0 -> single global group, bit-identical to upstream).
 */
export function nedoForwardRef(
  weights: Float32Array,
  gradient: Float32Array,
  history: OptimizerHistory,
  pinned: Uint8Array,
  graph: CSRGraph,
  groupIds?: Uint32Array,
  numGroups = 1,
  inactive?: Uint8Array,
  maxLogScale = NEDO_MAX_LOG_SCALE,
): NnForwardDebug {
  const N = pinned.length;
  const W = NEDO_WIDTH;

  const rawGradient = new Float32Array(N * 3);
  const groupPeak = new Float32Array(numGroups);
  const groupFreeCount = new Uint32Array(numGroups);
  const groupVertCount = new Uint32Array(numGroups);

  // 1. Mask pinned gradients and find per-group peak (skipping inactive/sleeping/disabled vertices)
  for (let i = 0; i < N; i++) {
    if (inactive && inactive[i] !== 0) continue;
    const g = groupIds ? groupIds[i] : 0;
    groupVertCount[g]++;
    if (pinned[i] === 0) {
      const gx = gradient[i * 3];
      const gy = gradient[i * 3 + 1];
      const gz = gradient[i * 3 + 2];
      if (Number.isFinite(gx) && Number.isFinite(gy) && Number.isFinite(gz) && Math.abs(gx) < 1e30 && Math.abs(gy) < 1e30 && Math.abs(gz) < 1e30) {
        groupFreeCount[g]++;
        rawGradient[i * 3] = gx;
        rawGradient[i * 3 + 1] = gy;
        rawGradient[i * 3 + 2] = gz;
        const p = Math.max(Math.abs(gx), Math.abs(gy), Math.abs(gz));
        if (p > groupPeak[g]) groupPeak[g] = p;
      }
    }
  }

  // Overflow-safe per-group free RMS
  const groupSumSq = new Float64Array(numGroups);
  for (let i = 0; i < N; i++) {
    if (pinned[i] !== 0 || (inactive && inactive[i] !== 0)) continue;
    const g = groupIds ? groupIds[i] : 0;
    const pk = groupPeak[g] > 0 ? groupPeak[g] : 1.0;
    const sx = rawGradient[i * 3] / pk;
    const sy = rawGradient[i * 3 + 1] / pk;
    const sz = rawGradient[i * 3 + 2] / pk;
    groupSumSq[g] += sx * sx + sy * sy + sz * sz;
  }

  const groupGradRms = new Float32Array(numGroups);
  for (let g = 0; g < numGroups; g++) {
    const count = Math.max(groupFreeCount[g] * 3, 1);
    const meanSq = Math.max(groupSumSq[g] / count, F32_TINY);
    groupGradRms[g] = Math.max(groupPeak[g] * Math.sqrt(meanSq), F32_TINY);
  }

  // 2. Build 9-channel normalized features + input_encoder + norm1
  const features = new Float32Array(N * 9);
  const h0 = new Float32Array(N * W);
  const v = new Float32Array(N * W);
  const tmpEnc = new Float32Array(W);

  for (let i = 0; i < N; i++) {
    if (inactive && inactive[i] !== 0) continue;
    const g = groupIds ? groupIds[i] : 0;
    const rms = groupGradRms[g];
    const isPin = pinned[i] !== 0;
    const fOff = i * 9;
    const pOff = i * 3;
    const lsOff = g * 3;

    for (let c = 0; c < 3; c++) {
      const s = Math.max(Math.exp(history.logScale[lsOff + c]), F32_TINY);
      const rg = rawGradient[pOff + c];
      const lg = isPin ? 0 : history.lastGradient[pOff + c];
      const lu = isPin ? 0 : history.lastUpdate[pOff + c];
      features[fOff + c] = softClip(rg / rms);
      features[fOff + 3 + c] = softClip(lg / rms);
      features[fOff + 6 + c] = softClip(lu / s);
    }

    linearRow(
      features, fOff, tmpEnc, 0,
      weights, WEIGHT_OFFSETS.inputEnc0W, WEIGHT_OFFSETS.inputEnc0B,
      9, W, 'silu',
    );
    linearRow(
      tmpEnc, 0, h0, i * W,
      weights, WEIGHT_OFFSETS.inputEnc2W, WEIGHT_OFFSETS.inputEnc2B,
      W, W, 'none',
    );
    layerNormRow(
      h0, i * W, v, i * W,
      weights, WEIGHT_OFFSETS.norm1W, WEIGHT_OFFSETS.norm1B, W,
    );
  }

  // 3. MeanGraphBlock + output_norm + direction_head + group mean pool
  const mean = new Float32Array(N * W);
  const normalized = new Float32Array(N * W);
  const direction = new Float32Array(N * 3);
  const pooledAcc = new Float64Array(numGroups * W);

  const tmpR = new Float32Array(W);
  const tmpN2 = new Float32Array(W);
  const tmpMlp = new Float32Array(4 * W);
  const tmpX = new Float32Array(W);
  const tmpDir = new Float32Array(W);

  for (let i = 0; i < N; i++) {
    if (inactive && inactive[i] !== 0) continue;
    const rowStart = graph.rowPtr[i];
    const rowEnd = graph.rowPtr[i + 1];
    const deg = Math.max(rowEnd - rowStart, 1);
    const invDeg = 1.0 / deg;
    const mOff = i * W;

    for (let k = rowStart; k < rowEnd; k++) {
      const nbr = graph.colIndices[k] * W;
      for (let c = 0; c < W; c++) {
        mean[mOff + c] += v[nbr + c];
      }
    }
    for (let c = 0; c < W; c++) {
      mean[mOff + c] *= invDeg;
    }

    // r = h0 + projection(mean)
    linearRow(
      mean, mOff, tmpR, 0,
      weights, WEIGHT_OFFSETS.projW, WEIGHT_OFFSETS.projB,
      W, W, 'none', h0, mOff,
    );

    // norm2(r) -> mlp0 (96->384, GELU) -> mlp2 (384->96) + r
    layerNormRow(
      tmpR, 0, tmpN2, 0,
      weights, WEIGHT_OFFSETS.norm2W, WEIGHT_OFFSETS.norm2B, W,
    );
    linearRow(
      tmpN2, 0, tmpMlp, 0,
      weights, WEIGHT_OFFSETS.mlp0W, WEIGHT_OFFSETS.mlp0B,
      W, 4 * W, 'gelu',
    );
    linearRow(
      tmpMlp, 0, tmpX, 0,
      weights, WEIGHT_OFFSETS.mlp2W, WEIGHT_OFFSETS.mlp2B,
      4 * W, W, 'none', tmpR, 0,
    );

    // output_norm(x)
    layerNormRow(
      tmpX, 0, normalized, mOff,
      weights, WEIGHT_OFFSETS.outNormW, WEIGHT_OFFSETS.outNormB, W,
    );

    // Accumulate group mean pool
    const g = groupIds ? groupIds[i] : 0;
    const pBase = g * W;
    for (let c = 0; c < W; c++) {
      pooledAcc[pBase + c] += normalized[mOff + c];
    }

    // direction = tanh(dir2(silu(dir0(normalized))))
    linearRow(
      normalized, mOff, tmpDir, 0,
      weights, WEIGHT_OFFSETS.dir0W, WEIGHT_OFFSETS.dir0B,
      W, W, 'silu',
    );
    linearRow(
      tmpDir, 0, direction, i * 3,
      weights, WEIGHT_OFFSETS.dir2W, WEIGHT_OFFSETS.dir2B,
      W, 3, 'tanh',
    );
  }

  // 4. Finalize group pool, scale_head, log_scale, and scaled vertex update
  const pooled = new Float32Array(numGroups * W);
  const nextLogScale = new Float32Array(numGroups * 3);
  const tmpScaleH = new Float32Array(W);
  const tmpScaleOut = new Float32Array(3);

  for (let g = 0; g < numGroups; g++) {
    if (groupVertCount[g] === 0) {
      nextLogScale[g * 3] = history.logScale[g * 3];
      nextLogScale[g * 3 + 1] = history.logScale[g * 3 + 1];
      nextLogScale[g * 3 + 2] = history.logScale[g * 3 + 2];
      continue;
    }
    const invN = 1.0 / Math.max(groupVertCount[g], 1);
    const pBase = g * W;
    for (let c = 0; c < W; c++) {
      pooled[pBase + c] = pooledAcc[pBase + c] * invN;
    }
    linearRow(
      pooled, pBase, tmpScaleH, 0,
      weights, WEIGHT_OFFSETS.scale0W, WEIGHT_OFFSETS.scale0B,
      W, W, 'silu',
    );
    linearRow(
      tmpScaleH, 0, tmpScaleOut, 0,
      weights, WEIGHT_OFFSETS.scale2W, WEIGHT_OFFSETS.scale2B,
      W, 3, 'none',
    );
    const upperLogScale = Math.max(NEDO_MIN_LOG_SCALE, Math.min(NEDO_MAX_LOG_SCALE, maxLogScale));
    for (let c = 0; c < 3; c++) {
      const zOut = tmpScaleOut[c];
      const prev = history.logScale[g * 3 + c];
      if (!Number.isFinite(zOut) || !Number.isFinite(prev)) {
        const safePrev = Number.isFinite(prev) ? prev : -9.0;
        nextLogScale[g * 3 + c] = Math.min(upperLogScale, Math.max(safePrev, NEDO_MIN_LOG_SCALE));
      } else {
        const controller = 2.0 * Math.tanh(zOut * 0.5) - 1.0;
        nextLogScale[g * 3 + c] = Math.min(
          upperLogScale,
          Math.max(prev + controller, NEDO_MIN_LOG_SCALE),
        );
      }
    }
  }

  const update = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    if (inactive && inactive[i] !== 0) continue;
    const g = groupIds ? groupIds[i] : 0;
    const lsOff = g * 3;
    update[i * 3] = Math.exp(nextLogScale[lsOff]) * direction[i * 3];
    update[i * 3 + 1] = Math.exp(nextLogScale[lsOff + 1]) * direction[i * 3 + 1];
    update[i * 3 + 2] = Math.exp(nextLogScale[lsOff + 2]) * direction[i * 3 + 2];
  }

  return {
    features,
    h0,
    v,
    mean,
    normalized,
    pooled,
    direction,
    nextLogScale,
    update,
    rawGradient,
    groupGradRms,
  };
}

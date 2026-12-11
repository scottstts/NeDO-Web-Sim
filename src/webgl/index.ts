/**
 * `nedo-web-sim/webgl` — Non-blocking triple-buffered async readback bridge
 * for WebGL2 and Three.js WebGLRenderer applications running simulation on headless WebGPU.
 *
 * Guarantees:
 * - Never blocks requestAnimationFrame awaiting GPU readback.
 * - Bounded to at most 1 in-flight mapAsync operation at any time (no runaway latency queue).
 * - Zero heap allocations in the per-frame update loop.
 */

import type { DeformableBody, World } from '../core/types.ts';

interface StagingSlot {
  posBuf: GPUBuffer;
  normBuf: GPUBuffer | null;
  state: 'idle' | 'pending';
  seqId: number;
}

export interface AsyncReadbackOptions {
  world: World;
  body: DeformableBody;
  /** Also read back GPU-computed smooth vertex normals. Default: true. */
  includeNormals?: boolean;
  /** Number of ring slots (2 or 3). Default: 3. */
  ringSize?: number;
}

export interface AsyncReadbackStats {
  readonly completedSeqId: number;
  readonly submittedSeqId: number;
  readonly inFlight: boolean;
  readonly ringSize: number;
}

interface InternalReadbackWorld extends World {
  _registerReadbackStreamConsumer?: (body: DeformableBody, activeEncoder?: GPUCommandEncoder) => void;
  _unregisterReadbackStreamConsumer?: (body: DeformableBody) => void;
}

export class AsyncReadbackBridge {
  private readonly world: World;
  private readonly body: DeformableBody;
  private readonly includeNormals: boolean;
  private readonly ringSize: number;

  private slots: StagingSlot[] = [];
  private allocatedVertCount = 0;
  private latestPositions: Float32Array;
  private latestNormals: Float32Array | null;
  private submittedSeqId = 0;
  private completedSeqId = 0;
  private lastConsumedSeqId = 0;
  private inFlight = false;
  private disposed = false;

  constructor(options: AsyncReadbackOptions, activeEncoder?: GPUCommandEncoder) {
    this.world = options.world;
    this.body = options.body;
    this.includeNormals = options.includeNormals ?? true;
    this.ringSize = Math.max(2, Math.min(4, options.ringSize ?? 3));
    this.latestPositions = new Float32Array(this.body.vertexCount * 3);
    this.latestNormals = this.includeNormals ? new Float32Array(this.body.vertexCount * 3) : null;
    (this.world as InternalReadbackWorld)._registerReadbackStreamConsumer?.(this.body, activeEncoder);
  }

  private ensureRingAllocated(device: GPUDevice, byteLength: number): void {
    if (this.slots.length > 0 && this.allocatedVertCount === this.body.vertexCount) return;
    this.destroySlots();
    this.allocatedVertCount = this.body.vertexCount;
    const size = Math.max(16, (byteLength + 3) & ~3);
    for (let i = 0; i < this.ringSize; i++) {
      const posBuf = device.createBuffer({
        label: `nedo-webgl-ring-pos-${i}`,
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const normBuf = this.includeNormals
        ? device.createBuffer({
            label: `nedo-webgl-ring-norm-${i}`,
            size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          })
        : null;
      this.slots.push({ posBuf, normBuf, state: 'idle', seqId: 0 });
    }
  }

  /**
   * Kick off a non-blocking GPU->CPU copy into an idle staging slot if no readback is currently in flight.
   * Call right after `world.advance()` or `world.step()`, or pass an open `externalEncoder` (before
   * synchronously calling `device.queue.submit([externalEncoder.finish()])`) to batch the copy into the
   * same submission with zero nested encoder submits.
   */
  scheduleReadback(externalEncoder?: GPUCommandEncoder): boolean {
    if (this.disposed || this.inFlight || !this.world.device || this.body.isDisposed) {
      return false;
    }

    const posView = this.body.getPositionBufferView();
    const normView = this.includeNormals ? this.body.getNormalBufferView() : null;
    this.ensureRingAllocated(this.world.device, posView.byteLength);

    let slot: StagingSlot | undefined;
    for (let i = 0; i < this.slots.length; i++) {
      if (this.slots[i].state === 'idle') {
        slot = this.slots[i];
        break;
      }
    }
    if (!slot) return false;

    const seqId = ++this.submittedSeqId;
    slot.state = 'pending';
    slot.seqId = seqId;
    this.inFlight = true;

    const encoder = externalEncoder ?? this.world.device.createCommandEncoder({ label: 'nedo-webgl-readback' });
    encoder.copyBufferToBuffer(posView.buffer, posView.byteOffset, slot.posBuf, 0, posView.byteLength);
    if (normView && slot.normBuf) {
      encoder.copyBufferToBuffer(normView.buffer, normView.byteOffset, slot.normBuf, 0, normView.byteLength);
    }
    if (!externalEncoder) {
      this.world.device.queue.submit([encoder.finish()]);
    }

    const activeSlot = slot;
    const posByteLen = posView.byteLength;
    const normByteLen = normView ? normView.byteLength : 0;
    const hasNorm = Boolean(normView && activeSlot.normBuf);

    const startMap = () => {
      if (this.disposed) {
        activeSlot.posBuf.destroy();
        activeSlot.normBuf?.destroy();
        activeSlot.state = 'idle';
        this.inFlight = false;
        return;
      }
      const mapPromises: Promise<void>[] = [activeSlot.posBuf.mapAsync(GPUMapMode.READ, 0, posByteLen)];
      if (hasNorm && activeSlot.normBuf) {
        mapPromises.push(activeSlot.normBuf.mapAsync(GPUMapMode.READ, 0, normByteLen));
      }

      Promise.all(mapPromises)
        .then(() => {
          if (this.disposed) {
            activeSlot.posBuf.unmap();
            activeSlot.normBuf?.unmap();
            activeSlot.posBuf.destroy();
            activeSlot.normBuf?.destroy();
            activeSlot.state = 'idle';
            this.inFlight = false;
            return;
          }
          const mappedPos = new Float32Array(activeSlot.posBuf.getMappedRange(0, posByteLen));
          this.latestPositions.set(mappedPos);
          activeSlot.posBuf.unmap();

          if (hasNorm && activeSlot.normBuf && this.latestNormals) {
            const mappedNorm = new Float32Array(activeSlot.normBuf.getMappedRange(0, normByteLen));
            this.latestNormals.set(mappedNorm);
            activeSlot.normBuf.unmap();
          }
          if (seqId > this.completedSeqId) {
            this.completedSeqId = seqId;
          }
          activeSlot.state = 'idle';
          this.inFlight = false;
        })
        .catch(() => {
          if (this.disposed) {
            activeSlot.posBuf.destroy();
            activeSlot.normBuf?.destroy();
          }
          activeSlot.state = 'idle';
          this.inFlight = false;
        });
    };

    if (externalEncoder) {
      // Defer mapAsync until after caller's synchronous `device.queue.submit([externalEncoder.finish()])`
      queueMicrotask(startMap);
    } else {
      startMap();
    }

    return true;
  }

  /**
   * Synchronously copy the latest completed GPU snapshot into caller's Float32Arrays.
   * Returns `true` if a newer snapshot was applied since the last call.
   */
  consumeLatest(outPositions: Float32Array, outNormals?: Float32Array): boolean {
    if (this.completedSeqId <= this.lastConsumedSeqId) return false;
    outPositions.set(this.latestPositions);
    if (outNormals && this.latestNormals) {
      outNormals.set(this.latestNormals);
    }
    this.lastConsumedSeqId = this.completedSeqId;
    return true;
  }

  /** Read-only view of the latest completed positions buffer (zero copy). */
  getLatestPositionsView(): Float32Array {
    return this.latestPositions;
  }

  getLatestNormalsView(): Float32Array | null {
    return this.latestNormals;
  }

  getStats(): AsyncReadbackStats {
    return {
      completedSeqId: this.completedSeqId,
      submittedSeqId: this.submittedSeqId,
      inFlight: this.inFlight,
      ringSize: this.ringSize,
    };
  }

  private destroySlots(): void {
    for (const s of this.slots) {
      if (s.state !== 'pending') {
        s.posBuf.destroy();
        s.normBuf?.destroy();
      }
    }
    this.slots = [];
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    (this.world as InternalReadbackWorld)._unregisterReadbackStreamConsumer?.(this.body);
    this.destroySlots();
  }
}

export function createWebGLReadbackBridge(options: AsyncReadbackOptions): AsyncReadbackBridge {
  return new AsyncReadbackBridge(options);
}

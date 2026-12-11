/**
 * WebGPU compute solver backend for `nedo-web-sim`.
 *
 * Orchestrates:
 * - Zero-allocation per-frame command encoding into a single GPUCommandEncoder
 * - Strict <= 8 storage buffers per compute shader stage
 * - Deterministic element-buffer + static CSR vertex-gather elasticity (cloth + Stable Neo-Hookean tet)
 * - Analytic SDF colliders (plane, sphere, capsule, box, cylinder) + GPU Flat-BVH Triangle Mesh colliders
 * - GPU Spatial Hash counting sort + adaptive 2,048 / 32,768 Blelloch scan + direct VT/EE pair emission
 * - Newton-derived separating-plane DAT + Tet-DAT + snapshot displacement sphere + indirect-dispatch GPU refresh
 * - 4-stage fused NeDO GNN (2D register-tiled FP32 / shader-f16 GEMM) + coupled NeDORigid orchestration
 * - Packed float32x3 GPU position + smooth vertex normal export + body telemetry + diagnostics readback
 */

import { NEDO_MAX_LOG_SCALE, NEDO_MIN_LOG_SCALE, type ParsedNedoWeights } from '../weights.ts';
import type { FlatBvhData } from './bvhBuilder.ts';
import {
  alignBufferSize,
  createStorageBuffer,
  createStorageBufferWithData,
  packWeightsForGpu,
  packWeightsForGpuF16,
} from './deviceUtils.ts';
import {
  buildMeshGraphCSR,
  buildVertexToCornerCSR,
  type CSRGraph,
} from '../mesh/topology.ts';
import { buildContactExclusionFilters, type StitchFilterEntry } from '../mesh/filters.ts';
import type { GPUBufferViewSlice } from '../types.ts';

import {
  getClothPipelinesSync,
  getCorePipelinesAsync,
  getSelfContactPipelinesSync,
  getSkinningPipelinesSync,
  getTelemetryPipelinesSync,
  getTetPipelinesSync,
  getTriMeshPipelinesSync,
  preloadPipelineGroups,
  type ClothPipelines,
  type AnalyticSurfacePipelines,
  getAnalyticSurfacePipelinesSync,
  type CorePipelines,
  type PipelineGroupName,
  type SelfContactPipelines,
  type SkinningPipelines,
  type TelemetryPipelines,
  type TetPipelines,
  type TriMeshPipelines,
} from './pipelineCache.ts';
import type { BodyTelemetry } from '../types.ts';
import {
  RigidGpuPipeline,
  type PackedRigidWorldData,
  type RigidBodyMigration,
  type RigidJointMigration,
} from './RigidGpuPipeline.ts';

const POOL_BUCKETS = 32;
const HASH_CELLS_SMALL = 2_048;
const HASH_CELLS_LARGE = 32_768;
const MAX_WG_X = 65_535;
const ANALYTIC_COLLIDER_FLOATS = 28; // 7 vec4<f32> = 112 bytes
const SPRING_RECORD_BYTES = 64; // 4 vec4s = 64 bytes (4-vert stencil + target/k + maxForce/damp)
const STITCH_RECORD_BYTES = 32;
const VERTEX_PATCH_OP_BYTES = 32;
const INITIAL_UPLOAD_ARENA_BYTES = 512 * 1024;
const MAX_PAIR_CAPACITY_CAP = 4_194_304;
const ZERO_U32_2 = new Uint32Array(2);

export interface SurvivingBodyCopy {
  oldVertOffset: number;
  newVertOffset: number;
  vertexCount: number;
  /** Optional updated candPin.w flags (length = vertexCount) when solverGroup changed. */
  updatedFlags?: Uint32Array;
}

export interface SurvivingGroupCopy {
  oldGroup: number;
  newGroup: number;
}

export interface PackedWorldData {
  numVerts: number;
  numGroups: number;
  numClothFaces: number;
  numHinges: number;
  numTets: number;
  numSurfFaces: number;
  numSurfEdges: number;
  posMass: Float32Array;       // [N * 4]
  velCurr: Float32Array;       // [N * 4]
  velPrev: Float32Array;       // [N * 4]
  candPin: Float32Array;       // [N * 4] w = bitcast((isSurf<<31)|(group<<1)|isPin)
  pinTargets: Float32Array;    // [N * 4]
  extForce: Float32Array;      // [N * 4]
  vertProps: Float32Array;     // [N * 4] x=damping, y=friction, z=clothFriction, w=contactRadius (0=world default)
  bodyParams: Float32Array;    // [numBodies * 4] x=strainDamping (Rayleigh beta s)
  bodyRanges: Uint32Array;     // [numBodies * 4] x=vertOffset, y=vertCount, z=bodyId, w=0
  groupRanges: Uint32Array;    // [numGroups * 4] x=startVert, y=spanVerts, z=0, w=0
  maxGroupSpan: number;
  // Cloth
  clothFaces: Uint32Array;     // [numClothFaces * 4]
  clothDmInv: Float32Array;    // [numClothFaces * 4]
  clothMat: Float32Array;      // [numClothFaces * 4] area, mu, bulk, slope
  hinges: Uint32Array;         // [numHinges * 4]
  hingeMat: Float32Array;      // [numHinges * 4] weight, restAngle, 0, 0
  // Tets
  tets: Uint32Array;           // [numTets * 4]
  tetData: Float32Array;       // [numTets * 12] 3 vec4s per tet
  // Surface collision topology (cloth faces + tet boundary faces)
  surfFaces: Uint32Array;      // [numSurfFaces * 4]
  surfEdges: Uint32Array;      // [numSurfEdges * 2]
  // GNN graph edges (undirected, global vertex IDs)
  graphEdges: Uint32Array;     // [E * 2]
  // Optional topological, stitch & rest-proximity VT/EE exclusions
  restPositions?: Float32Array;
  filterRings: number;
  restExclusionRadius?: number;
  vertexRestExclusionRadius?: Float32Array;
  vertBodyIds?: Uint32Array;
  edgeEps?: number;
  stitches?: ReadonlyArray<StitchFilterEntry>;
}

export interface GpuStepUniforms {
  dt: number;
  gravity: readonly [number, number, number];
  initMode: 0 | 1 | 2;
  iterations: number;
  dat: boolean;
  datGamma: number;
  tetInversionGuard: boolean;
  tetMinJacobian: number;
  selfContact: boolean;
  refreshMode: 'dat-exact' | 'substep';
  queryRadius: number;
  clothContactRadius: number;
  clothContactStiffness: number;
  bodyContactRadius: number;
  maxBodyContactRadius: number;
  bodyContactStiffness: number;
  analyticSurfaceContact: boolean;
  frictionEps: number;
  edgeEps: number;
  numAnalyticColliders: number;
  numPlaneColliders: number;
  numNonPlaneColliders: number;
  numSprings: number;
  numStitches: number;
  aabbPad: number;
  sleepingEnabled: boolean;
  sleepSpeedThreshold?: number;
  rigidIterations?: number;
}

export interface GpuTriMeshColliderResource {
  id: number;
  enabled: boolean;
  friction: number;
  maxQueryDist: number;
  collisionFilter: number;
  pos: [number, number, number];
  prevPos: [number, number, number];
  quat: [number, number, number, number];
  prevQuat: [number, number, number, number];
  nodesBuf: GPUBuffer;
  vertsBuf: GPUBuffer;
  trisBuf: GPUBuffer;
  uniformBuf: GPUBuffer;
  bindGroup: GPUBindGroup | null;
}

export interface GpuDiagnosticsData {
  activeVtPairs: number;
  activeEePairs: number;
  vtOverflow: number;
  eeOverflow: number;
  vtCapacity: number;
  eeCapacity: number;
  colliderCullOverflow: number;
  invertedTetCount: number;
  maxSpeed: number;
  groupGradRms: number[];
  groupLogScale: [number, number, number][];
  nanDetected: boolean;
}

interface TopologyResources {
  numVerts: number;
  numGroups: number;
  numClothFaces: number;
  numHinges: number;
  numTets: number;
  numSurfFaces: number;
  numSurfEdges: number;
  numBodies: number;
  bodyIds: number[];
  maxGroupSpan: number;
  nnWgStride: number;
  vtCap: number;
  eeCap: number;
  // Core state buffers
  posMass: GPUBuffer;
  velCurr: GPUBuffer;
  velPrev: GPUBuffer;
  inertial: GPUBuffer;
  candPin: GPUBuffer;
  pinTargets: GPUBuffer;
  extForce: GPUBuffer;
  vertProps: GPUBuffer;
  bodyParams: GPUBuffer;
  bodyRanges: GPUBuffer;
  bodyAabbs: GPUBuffer;
  bodyCull: GPUBuffer;
  wakeSticky: GPUBuffer;
  uBroadphase: GPUBuffer;
  telemetryOut: GPUBuffer;
  uTelemetry: GPUBuffer;
  bgTelemetry: GPUBindGroup | null;
  gradBuf: GPUBuffer;
  rawGrad: GPUBuffer;
  histGrad: GPUBuffer;
  histUpd: GPUBuffer;
  h0AndV: GPUBuffer;
  direction: GPUBuffer;
  proposed: GPUBuffer;
  groupStats: GPUBuffer;
  groupState: GPUBuffer;
  groupRanges: GPUBuffer;
  poolBuckets: GPUBuffer;
  // Graph CSR
  graphRowPtr: GPUBuffer;
  graphColIdx: GPUBuffer;
  // Cloth static + corner grads
  clothFaces: GPUBuffer;
  clothDmInv: GPUBuffer;
  clothMat: GPUBuffer;
  faceCornerGrad: GPUBuffer;
  v2fRowPtr: GPUBuffer;
  v2fColIdx: GPUBuffer;
  hinges: GPUBuffer;
  hingeMat: GPUBuffer;
  hingeCornerGrad: GPUBuffer;
  v2hRowPtr: GPUBuffer;
  v2hColIdx: GPUBuffer;
  // Tet static + corner grads
  tets: GPUBuffer;
  tetData: GPUBuffer;
  tetCornerGrad: GPUBuffer;
  v2tRowPtr: GPUBuffer;
  v2tColIdx: GPUBuffer;
  // Surface & filters
  surfFaces: GPUBuffer;
  surfEdges: GPUBuffer;
  vtFilterRowPtr: GPUBuffer;
  vtFilterColIdx: GPUBuffer;
  eeFilterRowPtr: GPUBuffer;
  eeFilterColIdx: GPUBuffer;
  // Spatial hash & pairs (adaptive 2048 small tier or 32768 large tier, unified [face | edge])
  hashCells: number;
  hashMaskXY: number;
  hashShiftY: number;
  hashShiftZ: number;
  hashModZ: number;
  smallScan: boolean;
  faceCenters: GPUBuffer;
  faceOrder: GPUBuffer;
  faceHashMeta: GPUBuffer;
  edgeCenters: GPUBuffer;
  edgeOrder: GPUBuffer;
  edgeHashMeta: GPUBuffer;
  hashCounts: GPUBuffer;
  hashOffsets: GPUBuffer;
  hashBlockSums: GPUBuffer;
  vtPairs: GPUBuffer;
  eePairs: GPUBuffer;
  counters: GPUBuffer;
  indirectArgs: GPUBuffer;
  // DAT buffers
  dispBuf: GPUBuffer;
  fractionsU32: GPUBuffer;
  refPos: GPUBuffer;
  refreshFlag: GPUBuffer;
  surfDatCorr: GPUBuffer | null;
  pinDatCorr: GPUBuffer | null;
  surfColPairs: GPUBuffer | null;
  surfColIndirect: GPUBuffer | null;
  surfColCap: number;
  // Dynamic colliders & constraints
  analyticColliders: GPUBuffer;
  analyticCapacity: number;
  springsBuf: GPUBuffer;
  springsCapacity: number;
  stitchesBuf: GPUBuffer;
  stitchesCapacity: number;
  // Batched live vertex-state patch buffers
  uVertexPatch: GPUBuffer;
  vertexPatchOps: GPUBuffer;
  vertexPatchCapacity: number;
  // Render export & diagnostics
  packedPos: GPUBuffer;
  packedNormU32: GPUBuffer;
  diagU32: GPUBuffer;
  // Uniform buffers (pre-allocated, zero per-frame alloc)
  uPredict: GPUBuffer;
  uClothStretch: GPUBuffer;
  uClothBend: GPUBuffer;
  uTet: GPUBuffer;
  uVertexBase: GPUBuffer;
  uGather: GPUBuffer;
  uConstraints: GPUBuffer;
  uContactEval: GPUBuffer;
  uNnReduce: GPUBuffer;
  uNnStage: GPUBuffer;
  uPropose: GPUBuffer;
  uScan: GPUBuffer;
  uHashFace: GPUBuffer;
  uHashEdge: GPUBuffer;
  uQueryVt: GPUBuffer;
  uQueryEe: GPUBuffer;
  uDatInitPredict: GPUBuffer;
  uDatInitIter: GPUBuffer;
  uDatPair: GPUBuffer;
  uDatPinSweepRetry: GPUBuffer;
  uDatPinSweepFinal: GPUBuffer;
  uDatTet: GPUBuffer;
  uDatCommitIter: GPUBuffer;
  uDatCommitInit: GPUBuffer;
  uDatCommitRetry: GPUBuffer;
  uIndirectForce: GPUBuffer;
  uIndirectCond: GPUBuffer;
  uUtilHashCells: GPUBuffer;
  uUtilVerts: GPUBuffer;
  uExport: GPUBuffer;
  uExportForce: GPUBuffer;
  uSurfCull: GPUBuffer;
  // Pre-built BindGroups (optional feature groups built lazily so unused shaders never compile)
  bgPredict: GPUBindGroup;
  bgClothStretch: GPUBindGroup | null;
  bgClothBend: GPUBindGroup | null;
  bgTet: GPUBindGroup | null;
  bgVertexBase: GPUBindGroup;
  bgGatherFace: GPUBindGroup;
  bgGatherHinge: GPUBindGroup;
  bgGatherClothPair: GPUBindGroup;
  bgGatherTet: GPUBindGroup;
  bgConstraints: GPUBindGroup;
  bgContactVt: GPUBindGroup | null;
  bgContactEe: GPUBindGroup | null;
  bgNnReduce: GPUBindGroup;
  bgNnEncode: GPUBindGroup;
  bgNnUpdate: GPUBindGroup;
  bgNnFinish: GPUBindGroup;
  bgNnProposeCommitNoDat: GPUBindGroup;
  bgNnProposeDatInit: GPUBindGroup;
  bgHashFace: GPUBindGroup | null;
  bgHashEdge: GPUBindGroup | null;
  bgScan: GPUBindGroup | null;
  bgQueryVt: GPUBindGroup | null;
  bgQueryEe: GPUBindGroup | null;
  bgDatInitPredict: GPUBindGroup;
  bgDatInitIter: GPUBindGroup;
  bgDatTet: GPUBindGroup | null;
  bgDatVt: GPUBindGroup | null;
  bgDatEe: GPUBindGroup | null;
  bgDatPinSweepVtRetry: GPUBindGroup | null;
  bgDatPinSweepEeRetry: GPUBindGroup | null;
  bgDatPinSweepVtFinal: GPUBindGroup | null;
  bgDatPinSweepEeFinal: GPUBindGroup | null;
  bgDatCommitIter: GPUBindGroup;
  bgDatCommitInit: GPUBindGroup;
  bgDatCommitRetry: GPUBindGroup;
  bgIndirectForce: GPUBindGroup | null;
  bgIndirectCond: GPUBindGroup | null;
  bgUtilZeroHash: GPUBindGroup | null;
  bgUtilCopyRefPos: GPUBindGroup | null;
  bgExport: GPUBindGroup;
  bgExportForce: GPUBindGroup;
  bgVertexPatch: GPUBindGroup;
  bgReduceBodyAabbs: GPUBindGroup;
  bgCullBodyBroadphase: GPUBindGroup;
  bgApplyBroadphaseWake: GPUBindGroup;
  bgWakeNeighbors: GPUBindGroup;
  bgAnalyticSurfaceCull: GPUBindGroup | null;
  bgAnalyticSurfaceGrad: GPUBindGroup | null;
  bgDatAnalyticSurfacePredict: GPUBindGroup | null;
  bgDatAnalyticSurfaceIter: GPUBindGroup | null;
  selfContactBound: boolean;
  // Owned disposable buffer list
  allBuffers: GPUBuffer[];
}

export class GpuSolverBackend {
  readonly device: GPUDevice;
  readonly precision: 'fp32' | 'f16';
  readonly initialScale: number;

  private readonly core: CorePipelines;
  private _clothPipelines: ClothPipelines | null = null;
  private _tetPipelines: TetPipelines | null = null;
  private _selfContactPipelines: SelfContactPipelines | null = null;
  private _triMeshPipelines: TriMeshPipelines | null = null;
  private _analyticSurfacePipelines: AnalyticSurfacePipelines | null = null;
  private _skinningPipelines: SkinningPipelines | null = null;
  private _telemetryPipelines: TelemetryPipelines | null = null;

  private weightsBuf: GPUBuffer;
  private weightsFp32Buf: GPUBuffer;
  private res: TopologyResources | null = null;
  private hasInitialSnapshot = false;
  private hasValidBodyAabbs = false;
  private topologyEpoch = 0;
  private triMeshes: GpuTriMeshColliderResource[] = [];
  private rigid: RigidGpuPipeline | null = null;
  private standaloneColliders: GPUBuffer | null = null;
  private standaloneCollidersCap = 0;

  // Command-order staging upload arena (preserves per-step uniforms/colliders/edits inside deferred encoders)
  private uploadArena: GPUBuffer;
  private uploadArenaSize = INITIAL_UPLOAD_ARENA_BYTES;
  private uploadArenaOffset = 0;
  private lastUploadEncoder: GPUCommandEncoder | null = null;
  private stepUniformsSynced = false;
  private readonly lastStepUniformKey = new Float64Array(26);
  private retiredBuffers: GPUBuffer[] = [];
  private encodeRetiredCurr: GPUBuffer[] = [];
  private encodeRetiredPrev: GPUBuffer[] = [];
  private lastEncodeRetiredEncoder: GPUCommandEncoder | null = null;

  // Reusable non-blocking 16-byte overflow monitor staging buffer (at most 1 in flight)
  private overflowStagingBuf: GPUBuffer;
  private overflowPollInFlight = false;

  // Persistent reusable readback & diagnostics staging buffers (zero alloc on sequential reads)
  private readbackStagingBuf: GPUBuffer | null = null;
  private readbackStagingSize = 0;
  private readbackStagingBusy = false;
  private diagStagingBuf: GPUBuffer | null = null;
  private diagStagingSize = 0;
  private diagStagingBusy = false;
  private telemetryStagingBuf: GPUBuffer | null = null;
  private telemetryStagingSize = 0;
  private telemetryStagingBusy = false;
  private sleepPollBuf: GPUBuffer | null = null;
  private sleepPollSize = 0;
  private sleepPollInFlight = false;
  private sleepSpeedsScratch = new Float32Array(0);
  private sleepWokeScratch = new Uint8Array(0);
  private bodyAabbsStagingBuf: GPUBuffer | null = null;
  private bodyAabbsStagingSize = 0;
  private bodyAabbsPollInFlight = false;
  private bodyAabbsOutScratch = new Float32Array(0);
  private bodyAabbsValidScratch = new Uint8Array(0);
  private readonly bodyAabbsMetaScratch = { numBodies: 0, bodyIds: [] as number[], topologyEpoch: 0 };

  private disposed = false;

  // Scratch CPU typed arrays for zero-allocation uniform updates
  private readonly _u32Scratch = new Uint32Array(24);
  private readonly _f32Scratch = new Float32Array(this._u32Scratch.buffer);
  private readonly _tmUniformScratch = new ArrayBuffer(96);
  private readonly _tmUniformF32 = new Float32Array(this._tmUniformScratch);
  private readonly _tmUniformU32 = new Uint32Array(this._tmUniformScratch);
  private readonly _rigidStepUniforms = {
    dt: 1 / 300,
    gravity: [0, -9.81, 0] as readonly [number, number, number],
    initMode: 0 as 0 | 1 | 2,
    frictionEps: 0.01,
    bodyContactRadius: 0.002,
    bodyContactStiffness: 1000,
    datGamma: 0.85,
    sleepSpeedThreshold: 0.01,
  };

  private constructor(
    device: GPUDevice,
    weights: ParsedNedoWeights,
    precision: 'fp32' | 'f16',
    core: CorePipelines,
  ) {
    this.device = device;
    this.precision = precision;
    this.initialScale = weights.initialScale;
    this.core = core;

    this.uploadArena = device.createBuffer({
      label: 'nedo-upload-arena',
      size: this.uploadArenaSize,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.overflowStagingBuf = device.createBuffer({
      label: 'nedo-overflow-monitor',
      size: 24,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const fp32Data = packWeightsForGpu(weights.fp32);
    this.weightsFp32Buf = createStorageBufferWithData(device, 'nedo-weights-fp32', fp32Data);
    if (precision === 'f16') {
      const f16Data = packWeightsForGpuF16(weights.fp32);
      this.weightsBuf = createStorageBufferWithData(device, 'nedo-weights-f16', f16Data);
    } else {
      this.weightsBuf = this.weightsFp32Buf;
    }
  }

  /**
   * Asynchronously initialize the WebGPU backend with parallel `createComputePipelineAsync()`
   * compilation and per-`GPUDevice` pipeline caching.
   */
  static async create(
    device: GPUDevice,
    weights: ParsedNedoWeights,
    precision: 'fp32' | 'f16',
    preloadGroups?: readonly PipelineGroupName[] | 'all',
  ): Promise<GpuSolverBackend> {
    const groups: readonly PipelineGroupName[] =
      preloadGroups === 'all'
        ? ['cloth', 'tet', 'selfContact', 'trimesh', 'skinning', 'telemetry', 'analyticSurface', 'rigid']
        : (preloadGroups ?? []);
    const [core] = await Promise.all([
      getCorePipelinesAsync(device, precision),
      groups.length > 0 ? preloadPipelineGroups(device, groups, precision) : Promise.resolve(),
    ]);
    return new GpuSolverBackend(device, weights, precision, core);
  }

  async warmPipelines(groups?: readonly PipelineGroupName[] | 'all'): Promise<void> {
    const list: readonly PipelineGroupName[] =
      !groups || groups === 'all'
        ? ['cloth', 'tet', 'selfContact', 'trimesh', 'skinning', 'telemetry', 'analyticSurface', 'rigid']
        : groups;
    await preloadPipelineGroups(this.device, list, this.precision);
  }

  private getClothP(): ClothPipelines {
    if (!this._clothPipelines) this._clothPipelines = getClothPipelinesSync(this.device);
    return this._clothPipelines;
  }

  private getTetP(): TetPipelines {
    if (!this._tetPipelines) this._tetPipelines = getTetPipelinesSync(this.device);
    return this._tetPipelines;
  }

  private getSelfP(): SelfContactPipelines {
    if (!this._selfContactPipelines) this._selfContactPipelines = getSelfContactPipelinesSync(this.device);
    return this._selfContactPipelines;
  }

  private getTriMeshP(): TriMeshPipelines {
    if (!this._triMeshPipelines) this._triMeshPipelines = getTriMeshPipelinesSync(this.device);
    return this._triMeshPipelines;
  }

  private getSkinP(): SkinningPipelines {
    if (!this._skinningPipelines) this._skinningPipelines = getSkinningPipelinesSync(this.device);
    return this._skinningPipelines;
  }

  private getTelemetryP(): TelemetryPipelines {
    if (!this._telemetryPipelines) this._telemetryPipelines = getTelemetryPipelinesSync(this.device);
    return this._telemetryPipelines;
  }

  getMaxPairCapacity(): number {
    const byLimit = Math.floor(this.device.limits.maxStorageBufferBindingSize / 8);
    return Math.max(1, Math.min(MAX_PAIR_CAPACITY_CAP, byLimit));
  }

  /** Retire a buffer NOT referenced by any open (unsubmitted) command encoder. */
  private retireBuffer(buf: GPUBuffer): void {
    this.retiredBuffers.push(buf);
    if (this.retiredBuffers.length >= 8) {
      const batch = this.retiredBuffers;
      this.retiredBuffers = [];
      void this.device.queue.onSubmittedWorkDone().then(() => {
        for (const b of batch) b.destroy();
      });
    }
  }

  /**
   * Retire a buffer replaced during command encoding (potentially referenced by earlier commands
   * in the same open `GPUCommandEncoder`). Never destroyed before `schedulePostSubmitTasks()` runs
   * after `queue.submit()`, or (for bare `encodeStep()` loops) after two subsequent encoder boundaries.
   */
  private retireEncodeBuffer(buf: GPUBuffer, encoder?: GPUCommandEncoder): void {
    if (encoder && encoder !== this.lastEncodeRetiredEncoder) {
      this.advanceEncodeRetirementGeneration(encoder);
    }
    this.encodeRetiredCurr.push(buf);
  }

  private advanceEncodeRetirementGeneration(encoder: GPUCommandEncoder): void {
    if (encoder === this.lastEncodeRetiredEncoder) return;
    if (this.encodeRetiredPrev.length > 0) {
      const batch = this.encodeRetiredPrev;
      this.encodeRetiredPrev = [];
      void this.device.queue.onSubmittedWorkDone().then(() => {
        for (const b of batch) b.destroy();
      });
    }
    if (this.encodeRetiredCurr.length > 0) {
      this.encodeRetiredPrev = this.encodeRetiredCurr;
      this.encodeRetiredCurr = [];
    }
    this.lastEncodeRetiredEncoder = encoder;
  }

  /**
   * Stage `byteLength` bytes from `src` into the command-order upload arena and record
   * `encoder.copyBufferToBuffer` to `dst[dstOffset]` so deferred encoders preserve every step's settings.
   */
  private stageCopy(
    encoder: GPUCommandEncoder,
    dst: GPUBuffer,
    dstOffset: number,
    src: ArrayBufferView,
    byteLength = src.byteLength,
  ): void {
    if (byteLength <= 0) return;
    const aligned = (byteLength + 15) & ~15;
    if (encoder !== this.lastUploadEncoder) {
      this.lastUploadEncoder = encoder;
      this.advanceEncodeRetirementGeneration(encoder);
      // Wrap to 0 at new-encoder boundary once past halfway (or if this copy doesn't fit) so
      // sequential encoders ping-pong in fixed GPU memory without ever crossing the end mid-encoder.
      if (this.uploadArenaOffset >= (this.uploadArenaSize >>> 1) || this.uploadArenaOffset + aligned > this.uploadArenaSize) {
        this.uploadArenaOffset = 0;
      }
    }
    if (this.uploadArenaOffset + aligned > this.uploadArenaSize) {
      let nextSize = this.uploadArenaSize * 2;
      while (nextSize < aligned * 2) nextSize *= 2;
      this.retireEncodeBuffer(this.uploadArena, encoder);
      this.uploadArenaSize = nextSize;
      this.uploadArena = this.device.createBuffer({
        label: 'nedo-upload-arena',
        size: this.uploadArenaSize,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.uploadArenaOffset = 0;
    }

    const srcOff = this.uploadArenaOffset;
    this.uploadArenaOffset += aligned;
    this.device.queue.writeBuffer(this.uploadArena, srcOff, src.buffer, src.byteOffset, byteLength);
    encoder.copyBufferToBuffer(this.uploadArena, srcOff, dst, dstOffset, byteLength);
  }

  get hasTopology(): boolean {
    return this.res !== null;
  }

  get packedPosBuffer(): GPUBuffer | null {
    return this.res?.packedPos ?? null;
  }

  get packedNormBuffer(): GPUBuffer | null {
    return this.res?.packedNormU32 ?? null;
  }

  get posMassBuffer(): GPUBuffer | null {
    return this.res?.posMass ?? null;
  }

  get tetsBuffer(): GPUBuffer | null {
    return this.res?.tets ?? null;
  }

  get velCurrBuffer(): GPUBuffer | null {
    return this.res?.velCurr ?? null;
  }

  get tetDataBuffer(): GPUBuffer | null {
    return this.res?.tetData ?? null;
  }

  get skinPipeline(): GPUComputePipeline {
    return this.getSkinP().pSkinVisual;
  }

  get skinNormalsBindGroupLayout(): GPUBindGroupLayout {
    return this.getSkinP().bglSkinNormals;
  }

  get skinNormalPipelines(): {
    zero: GPUComputePipeline;
    accum: GPUComputePipeline;
    normalize: GPUComputePipeline;
  } {
    const sp = this.getSkinP();
    return {
      zero: sp.pSkinNormZero,
      accum: sp.pSkinNormAccum,
      normalize: sp.pSkinNormNormalize,
    };
  }

  getPositionBufferSlice(vertOffset: number, vertCount: number): GPUBufferViewSlice {
    if (!this.res) throw new Error('World topology not initialized yet.');
    return {
      buffer: this.res.packedPos,
      byteOffset: vertOffset * 12,
      byteLength: vertCount * 12,
      stride: 12,
      vertexCount: vertCount,
    };
  }

  getNormalBufferSlice(vertOffset: number, vertCount: number): GPUBufferViewSlice {
    if (!this.res) throw new Error('World topology not initialized yet.');
    return {
      buffer: this.res.packedNormU32,
      byteOffset: vertOffset * 12,
      byteLength: vertCount * 12,
      stride: 12,
      vertexCount: vertCount,
    };
  }

  /**
   * Build / rebuild all GPU simulation buffers and pre-bound GPUBindGroups from packed world data.
   * Preserves live GPU state (`posMass`, `velCurr`, `velPrev`, `candPin`, `pinTargets`, `histGrad`,
   * `histUpd`, `groupState`) for any surviving bodies/groups via GPU-to-GPU copies before retiring old buffers.
   */
  rebuildTopology(
    data: PackedWorldData,
    vtCap = 65_536,
    eeCap = 131_072,
    survivingBodies?: SurvivingBodyCopy[],
    survivingGroups?: SurvivingGroupCopy[],
  ): void {
    this.stepUniformsSynced = false;
    this.hasValidBodyAabbs = false;
    this.topologyEpoch = (this.topologyEpoch + 1) >>> 0;
    const oldRes = this.res;
    const maxCap = this.getMaxPairCapacity();
    vtCap = Math.max(1, Math.min(vtCap, maxCap));
    eeCap = Math.max(1, Math.min(eeCap, maxCap));

    const dev = this.device;
    const allBuffers: GPUBuffer[] = [];
    const track = (b: GPUBuffer): GPUBuffer => {
      allBuffers.push(b);
      return b;
    };
    const mkUniform = (label: string, bytes: number): GPUBuffer =>
      track(
        dev.createBuffer({
          label,
          size: alignBufferSize(bytes),
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
      );
    const mkBuf = (label: string, bytes: number, extra = 0): GPUBuffer =>
      track(createStorageBuffer(dev, label, bytes, extra));
    const mkData = (label: string, arr: ArrayBufferView, extra = 0): GPUBuffer =>
      track(createStorageBufferWithData(dev, label, arr, extra));

    const N = Math.max(1, data.numVerts);
    const G = Math.max(1, data.numGroups);

    // Core per-vertex buffers
    const posMass = mkData('posMass', data.posMass);
    const velCurr = mkData('velCurr', data.velCurr);
    const velPrev = mkData('velPrev', data.velPrev);
    const inertial = mkBuf('inertial', N * 16);
    const candPin = mkData('candPin', data.candPin);
    const pinTargets = mkData('pinTargets', data.pinTargets);
    const extForce = mkData('extForce', data.extForce);
    const vertProps = mkData('vertProps', data.vertProps);
    const bodyParams = mkData('bodyParams', data.bodyParams.length ? data.bodyParams : new Float32Array(4));
    const numBodies = Math.max(0, Math.floor(data.bodyRanges.length / 4));
    const bodyIds: number[] = [];
    for (let b = 0; b < numBodies; b++) bodyIds.push(data.bodyRanges[b * 4 + 2]);
    const bodyRanges = mkData('bodyRanges', data.bodyRanges.length ? data.bodyRanges : new Uint32Array(4));
    const bodyAabbs = mkBuf('bodyAabbs', Math.max(1, numBodies) * 32);
    const bodyCull = mkBuf('bodyCull', Math.max(1, numBodies) * 128 * 4);
    const wakeSticky = mkBuf('wakeSticky', Math.max(1, numBodies) * 4);
    const uBroadphase = mkUniform('uBroadphase', 32);
    const telemetryOut = mkBuf('telemetryOut', Math.max(1, numBodies) * 80);
    const uTelemetry = mkUniform('uTelemetry', 16);
    const gradBuf = mkBuf('gradBuf', N * 16);
    const rawGrad = mkBuf('rawGrad', N * 16);
    const histGrad = mkBuf('histGrad', N * 16);
    const histUpd = mkBuf('histUpd', N * 16);
    const h0Bytes = this.precision === 'f16' ? N * 96 * 2 * 2 : N * 96 * 2 * 4;
    const h0AndV = mkBuf('h0AndV', h0Bytes);
    const direction = mkBuf('direction', N * 16);
    const proposed = mkBuf('proposed', N * 16);
    const groupStats = mkBuf('groupStats', G * 16);

    const initGroupState = new Float32Array(G * 4);
    const logInit = Math.log(this.initialScale);
    for (let g = 0; g < G; g++) {
      initGroupState[g * 4] = logInit;
      initGroupState[g * 4 + 1] = logInit;
      initGroupState[g * 4 + 2] = logInit;
      initGroupState[g * 4 + 3] = 1.0;
    }
    const groupState = mkData('groupState', initGroupState);
    const groupRanges = mkData('groupRanges', data.groupRanges.length ? data.groupRanges : new Uint32Array(4));
    const poolBuckets = mkBuf('poolBuckets', G * POOL_BUCKETS * 96 * 4);

    // GNN Graph CSR
    const graphCsr: CSRGraph = buildMeshGraphCSR(data.graphEdges, data.numVerts);
    const graphRowPtr = mkData('graphRowPtr', graphCsr.rowPtr);
    const graphColIdx = mkData('graphColIdx', graphCsr.colIndices.length ? graphCsr.colIndices : new Uint32Array(1));

    // Cloth elements + static vertex-to-corner CSR
    const clothFaces = mkData('clothFaces', data.clothFaces.length ? data.clothFaces : new Uint32Array(4));
    const clothDmInv = mkData('clothDmInv', data.clothDmInv.length ? data.clothDmInv : new Float32Array(4));
    const clothMat = mkData('clothMat', data.clothMat.length ? data.clothMat : new Float32Array(4));
    const faceCornerGrad = mkBuf('faceCornerGrad', Math.max(1, data.numClothFaces * 3) * 16);
    const clothTriFlat = new Uint32Array(data.numClothFaces * 3);
    for (let f = 0; f < data.numClothFaces; f++) {
      clothTriFlat[f * 3] = data.clothFaces[f * 4];
      clothTriFlat[f * 3 + 1] = data.clothFaces[f * 4 + 1];
      clothTriFlat[f * 3 + 2] = data.clothFaces[f * 4 + 2];
    }
    const v2f = buildVertexToCornerCSR(clothTriFlat, 3, data.numVerts);
    const v2fRowPtr = mkData('v2fRowPtr', v2f.rowPtr);
    const v2fColIdx = mkData('v2fColIdx', v2f.colIndices.length ? v2f.colIndices : new Uint32Array(1));

    const hinges = mkData('hinges', data.hinges.length ? data.hinges : new Uint32Array(4));
    const hingeMat = mkData('hingeMat', data.hingeMat.length ? data.hingeMat : new Float32Array(4));
    const hingeCornerGrad = mkBuf('hingeCornerGrad', Math.max(1, data.numHinges * 4) * 16);
    const v2h = buildVertexToCornerCSR(data.hinges, 4, data.numVerts);
    const v2hRowPtr = mkData('v2hRowPtr', v2h.rowPtr);
    const v2hColIdx = mkData('v2hColIdx', v2h.colIndices.length ? v2h.colIndices : new Uint32Array(1));

    // Tet elements + static vertex-to-corner CSR
    const tets = mkData('tets', data.tets.length ? data.tets : new Uint32Array(4));
    const tetData = mkData('tetData', data.tetData.length ? data.tetData : new Float32Array(12));
    const tetCornerGrad = mkBuf('tetCornerGrad', Math.max(1, data.numTets * 4) * 16);
    const v2t = buildVertexToCornerCSR(data.tets, 4, data.numVerts);
    const v2tRowPtr = mkData('v2tRowPtr', v2t.rowPtr);
    const v2tColIdx = mkData('v2tColIdx', v2t.colIndices.length ? v2t.colIndices : new Uint32Array(1));

    // Surface collision primitives & k-ring filters
    const surfFaces = mkData('surfFaces', data.surfFaces.length ? data.surfFaces : new Uint32Array(4));
    const surfEdges = mkData('surfEdges', data.surfEdges.length ? data.surfEdges : new Uint32Array(2));

    let vtFilterRowPtr: GPUBuffer;
    let vtFilterColIdx: GPUBuffer;
    let eeFilterRowPtr: GPUBuffer;
    let eeFilterColIdx: GPUBuffer;
    const restExclR = data.restExclusionRadius ?? 0;
    const hasPerVertRestExcl = Boolean(data.vertexRestExclusionRadius && data.vertexRestExclusionRadius.length > 0);
    const hasStitches = Boolean(data.stitches && data.stitches.length > 0);
    if (data.filterRings <= 1 && restExclR <= 0 && !hasPerVertRestExcl && !hasStitches) {
      // Shared-vertex pairs are already excluded directly in query_vt / query_ee register checks,
      // so empty CSR rows skip the BFS build and make is_filtered() a 0-iteration no-op!
      vtFilterRowPtr = mkData('vtFilterRowPtr', new Uint32Array(data.numVerts + 1));
      vtFilterColIdx = mkData('vtFilterColIdx', new Uint32Array(1));
      eeFilterRowPtr = mkData('eeFilterRowPtr', new Uint32Array(data.numSurfEdges + 1));
      eeFilterColIdx = mkData('eeFilterColIdx', new Uint32Array(1));
    } else {
      const surfTriFlat = new Uint32Array(data.numSurfFaces * 3);
      for (let f = 0; f < data.numSurfFaces; f++) {
        surfTriFlat[f * 3] = data.surfFaces[f * 4];
        surfTriFlat[f * 3 + 1] = data.surfFaces[f * 4 + 1];
        surfTriFlat[f * 3 + 2] = data.surfFaces[f * 4 + 2];
      }
      const filters = buildContactExclusionFilters(
        surfTriFlat,
        data.surfEdges,
        data.numVerts,
        data.filterRings,
        data.restPositions,
        restExclR,
        data.edgeEps ?? 1e-5,
        data.stitches,
        data.vertexRestExclusionRadius,
        data.vertBodyIds,
      );
      vtFilterRowPtr = mkData('vtFilterRowPtr', filters.vtExcluded.rowPtr);
      vtFilterColIdx = mkData(
        'vtFilterColIdx',
        filters.vtExcluded.colIndices.length ? filters.vtExcluded.colIndices : new Uint32Array(1),
      );
      eeFilterRowPtr = mkData('eeFilterRowPtr', filters.eeExcluded.rowPtr);
      eeFilterColIdx = mkData(
        'eeFilterColIdx',
        filters.eeExcluded.colIndices.length ? filters.eeExcluded.colIndices : new Uint32Array(1),
      );
    }

    // Adaptive 2-tier spatial hash buffers:
    //   - Small tier (2048): Fine 16x16x6 (1536) + Coarse 8x8x4 (256) + ovBucket (2047)
    //   - Large tier (32768): Fine 32x32x29 (29696) + Coarse 16x16x8 (2048) + ovBucket (32767)
    // Unified [face | edge] histogram/offset buffers halve scan & clear dispatches.
    const nf = Math.max(1, data.numSurfFaces);
    const ne = Math.max(1, data.numSurfEdges);
    const smallScan = Math.max(data.numSurfFaces, data.numSurfEdges) <= 2048;
    const hashCells = smallScan ? HASH_CELLS_SMALL : HASH_CELLS_LARGE;
    const hashMaskXY = smallScan ? 15 : 31;
    const hashShiftY = smallScan ? 4 : 5;
    const hashShiftZ = smallScan ? 8 : 10;
    const hashModZ = smallScan ? 6 : 29;

    const faceCenters = mkBuf('faceCenters', nf * 32);
    // Multi-cell AABB rasterization inserts at most 8 cells per regular primitive (1 for oversized)
    const faceOrder = mkBuf('faceOrder', nf * 8 * 32);
    const faceHashMeta = mkBuf('faceHashMeta', 68 * 4);

    const edgeCenters = mkBuf('edgeCenters', ne * 32);
    const edgeOrder = mkBuf('edgeOrder', ne * 8 * 32);
    const edgeHashMeta = mkBuf('edgeHashMeta', 68 * 4);

    const hashCounts = mkBuf('hashCounts', hashCells * 2 * 4);
    // Tail after 2*(hashCells+3) holds per-body [collisionFilter, needsHash] metadata (2 u32/body);
    // per-grid slots [hashCells]=total, [hashCells+1]=fineCellBits, [hashCells+2]=coarseCellBits.
    const hashOffsets = mkBuf('hashOffsets', ((hashCells + 3) * 2 + Math.max(1, numBodies) * 2) * 4);
    const hashBlockSums = mkBuf('hashBlockSums', 128 * 2 * 4);

    const vtPairs = mkBuf('vtPairs', vtCap * 8);
    const eePairs = mkBuf('eePairs', eeCap * 8);
    const counters = mkBuf('counters', 16);
    const indirectArgs = mkBuf('indirectArgs', 36 * 4, GPUBufferUsage.INDIRECT);

    // DAT buffers
    const dispBuf = mkBuf('dispBuf', N * 16);
    const fractionsU32 = mkBuf('fractionsU32', N * 4);
    const refPos = mkData('refPos', data.posMass);
    const refreshFlag = mkBuf('refreshFlag', 16);

    // Dynamic analytic colliders, springs, stitches (resizable)
    const analyticCapacity = 16;
    const analyticColliders = mkBuf('analyticColliders', analyticCapacity * ANALYTIC_COLLIDER_FLOATS * 4);
    const springsCapacity = 64;
    const springsBuf = mkBuf('springsBuf', springsCapacity * SPRING_RECORD_BYTES);
    const stitchesCapacity = 64;
    const stitchesBuf = mkBuf('stitchesBuf', stitchesCapacity * STITCH_RECORD_BYTES);

    // Batched live vertex-state patch buffers
    const uVertexPatch = mkUniform('uVertexPatch', 32);
    const vertexPatchCapacity = 256;
    const vertexPatchOps = mkBuf('vertexPatchOps', vertexPatchCapacity * VERTEX_PATCH_OP_BYTES);

    // Packed render export buffers (VERTEX | STORAGE | COPY_SRC) + diagnostics
    const packedPos = mkBuf('packedPos', N * 12, GPUBufferUsage.VERTEX);
    const packedNormU32 = mkBuf('packedNormU32', N * 12, GPUBufferUsage.VERTEX);
    const diagU32 = mkBuf('diagU32', 16);

    // Uniform buffers
    const uPredict = mkUniform('uPredict', 48);
    const uClothStretch = mkUniform('uClothStretch', 16);
    const uClothBend = mkUniform('uClothBend', 16);
    const uTet = mkUniform('uTet', 16);
    const uVertexBase = mkUniform('uVertexBase', 48);
    const uGather = mkUniform('uGather', 16);
    const uConstraints = mkUniform('uConstraints', 16);
    const uContactEval = mkUniform('uContactEval', 32);
    const uNnReduce = mkUniform('uNnReduce', 16);
    const uNnStage = mkUniform('uNnStage', 32);
    const uPropose = mkUniform('uPropose', 16);
    const uScan = mkUniform('uScan', 16);
    const uHashFace = mkUniform('uHashFace', 32);
    const uHashEdge = mkUniform('uHashEdge', 32);
    const uQueryVt = mkUniform('uQueryVt', 48);
    const uQueryEe = mkUniform('uQueryEe', 48);
    const uDatInitPredict = mkUniform('uDatInitPredict', 32);
    const uDatInitIter = mkUniform('uDatInitIter', 32);
    const uDatPair = mkUniform('uDatPair', 16);
    const uDatPinSweepRetry = mkUniform('uDatPinSweepRetry', 32);
    const uDatPinSweepFinal = mkUniform('uDatPinSweepFinal', 32);
    const uDatTet = mkUniform('uDatTet', 16);
    const uDatCommitIter = mkUniform('uDatCommitIter', 16);
    const uDatCommitInit = mkUniform('uDatCommitInit', 16);
    const uDatCommitRetry = mkUniform('uDatCommitRetry', 16);
    const uIndirectForce = mkUniform('uIndirectForce', 48);
    const uIndirectCond = mkUniform('uIndirectCond', 48);
    const uUtilHashCells = mkUniform('uUtilHashCells', 16);
    const uUtilVerts = mkUniform('uUtilVerts', 16);
    const uExport = mkUniform('uExport', 16);
    const uExportForce = mkUniform('uExportForce', 16);
    const uSurfCull = mkUniform('uSurfCull', 16);
    const surfColCap = Math.max(32768, data.numSurfFaces * 8);

    // Populate static uniforms once
    const writeU32 = (buf: GPUBuffer, vals: number[]) => {
      const a = new Uint32Array(vals);
      dev.queue.writeBuffer(buf, 0, a);
    };
    writeU32(uClothStretch, [data.numClothFaces, 0, 0, 0]);
    writeU32(uClothBend, [data.numHinges, 0, 0, 0]);
    writeU32(uTet, [data.numTets, 0, 0, 0]);
    writeU32(uGather, [data.numVerts, 0, 0, 0]);
    writeU32(uNnReduce, [data.numVerts, data.numGroups, 0, 0]);
    const nnVertsPerWg = 32;
    const nnWgTotal = Math.ceil(data.numVerts / nnVertsPerWg);
    const wgStride = Math.min(nnWgTotal, MAX_WG_X);
    {
      const ab = new ArrayBuffer(32);
      const u32v = new Uint32Array(ab);
      const f32v = new Float32Array(ab);
      u32v[0] = data.numVerts;
      u32v[1] = data.numGroups;
      u32v[2] = wgStride;
      u32v[3] = POOL_BUCKETS;
      f32v[4] = NEDO_MAX_LOG_SCALE;
      dev.queue.writeBuffer(uNnStage, 0, ab);
    }
    writeU32(uPropose, [data.numVerts, 0, 0, 0]);
    writeU32(uScan, [hashCells, hashCells + 3, hashCells / 256, 0]);
    writeU32(uUtilHashCells, [hashCells * 2, 0, 0, 0]);
    writeU32(uUtilVerts, [data.numVerts, 0, 0, 0]);
    writeU32(uExport, [data.numVerts, data.numSurfFaces, data.numTets, 0]);
    writeU32(uExportForce, [data.numVerts, data.numSurfFaces, data.numTets, 1]);

    const bg = (pipeline: GPUComputePipeline, entries: GPUBuffer[]) =>
      dev.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    const bgL = (layout: GPUBindGroupLayout, entries: GPUBuffer[]) =>
      dev.createBindGroup({
        layout,
        entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });

    const c = this.core;
    const bgPredict = bgL(c.bglPredict, [uPredict, posMass, velCurr, velPrev, inertial, candPin, pinTargets, vertProps, proposed]);
    let bgClothStretch: GPUBindGroup | null = null;
    let bgClothBend: GPUBindGroup | null = null;
    if (data.numClothFaces > 0 || data.numHinges > 0) {
      const cp = this.getClothP();
      bgClothStretch = bg(cp.pClothStretch, [uClothStretch, candPin, posMass, clothFaces, clothDmInv, clothMat, bodyParams, faceCornerGrad]);
      bgClothBend = bg(cp.pClothBend, [uClothBend, candPin, hinges, hingeMat, hingeCornerGrad]);
    }
    let bgTet: GPUBindGroup | null = null;
    let bgDatTet: GPUBindGroup | null = null;
    if (data.numTets > 0) {
      const tp = this.getTetP();
      bgTet = bg(tp.pTetSnh, [uTet, candPin, posMass, tets, tetData, bodyParams, tetCornerGrad]);
      bgDatTet = bg(tp.pDatTet, [uDatTet, candPin, dispBuf, tets, tetData, fractionsU32]);
    }
    const bgVertexBase = bg(c.pVertexBase, [uVertexBase, posMass, candPin, inertial, extForce, vertProps, analyticColliders, gradBuf, bodyCull]);
    const bgGatherFace = bgL(c.bglGather, [uGather, v2fRowPtr, v2fColIdx, faceCornerGrad, v2fRowPtr, v2fColIdx, faceCornerGrad, gradBuf, candPin]);
    const bgGatherHinge = bgL(c.bglGather, [uGather, v2hRowPtr, v2hColIdx, hingeCornerGrad, v2hRowPtr, v2hColIdx, hingeCornerGrad, gradBuf, candPin]);
    const bgGatherClothPair = bgL(c.bglGather, [uGather, v2fRowPtr, v2fColIdx, faceCornerGrad, v2hRowPtr, v2hColIdx, hingeCornerGrad, gradBuf, candPin]);
    const bgGatherTet = bgL(c.bglGather, [uGather, v2tRowPtr, v2tColIdx, tetCornerGrad, v2tRowPtr, v2tColIdx, tetCornerGrad, gradBuf, candPin]);
    const bgConstraints = bg(c.pConstraints, [uConstraints, candPin, posMass, springsBuf, stitchesBuf, gradBuf]);
    const bgNnReduce = bgL(c.bglNnReduce, [uNnReduce, gradBuf, candPin, rawGrad, groupStats, groupState, groupRanges]);
    const bgNnEncode = bg(c.pNnEncode, [uNnStage, rawGrad, histGrad, histUpd, candPin, groupState, this.weightsBuf, h0AndV]);
    const bgNnUpdate = bg(c.pNnUpdate, [uNnStage, h0AndV, graphRowPtr, graphColIdx, candPin, this.weightsBuf, direction, poolBuckets]);
    const bgNnFinish = bg(c.pNnScaleHead, [uNnStage, poolBuckets, groupStats, this.weightsFp32Buf, groupState]);
    const bgNnProposeCommitNoDat = bg(c.pNnProposeCommitNoDat, [uPropose, candPin, direction, groupState, pinTargets, rawGrad, histGrad, histUpd]);
    const bgNnProposeDatInit = bg(c.pNnProposeDatInit, [uDatInitIter, candPin, direction, groupState, pinTargets, analyticColliders, dispBuf, fractionsU32, bodyCull]);

    const bgDatInitPredict = bg(c.pDatInit, [uDatInitPredict, candPin, proposed, analyticColliders, dispBuf, fractionsU32, bodyCull]);
    const bgDatInitIter = bg(c.pDatInit, [uDatInitIter, candPin, proposed, analyticColliders, dispBuf, fractionsU32, bodyCull]);
    const bgDatCommitIter = bg(c.pDatCommit, [uDatCommitIter, refPos, candPin, dispBuf, fractionsU32, rawGrad, histGrad, histUpd, refreshFlag]);
    const bgDatCommitInit = bg(c.pDatCommit, [uDatCommitInit, refPos, candPin, dispBuf, fractionsU32, rawGrad, histGrad, histUpd, refreshFlag]);
    const bgDatCommitRetry = bg(c.pDatCommit, [uDatCommitRetry, refPos, candPin, dispBuf, fractionsU32, rawGrad, histGrad, histUpd, refreshFlag]);

    const bgExport = bgL(c.bglExport, [uExport, posMass, velCurr, surfFaces, tets, packedPos, packedNormU32, diagU32, candPin]);
    const bgExportForce = bgL(c.bglExport, [uExportForce, posMass, velCurr, surfFaces, tets, packedPos, packedNormU32, diagU32, candPin]);
    const bgVertexPatch = bgL(c.bglVertexPatch, [uVertexPatch, vertexPatchOps, posMass, velCurr, candPin, pinTargets]);
    const bgReduceBodyAabbs = bg(c.pReduceBodyAabbs, [uBroadphase, bodyRanges, posMass, velCurr, candPin, bodyAabbs, refreshFlag, pinTargets]);
    const bgCullBodyBroadphase = bg(c.pCullBodyBroadphase, [uBroadphase, bodyAabbs, analyticColliders, bodyCull, hashOffsets, refreshFlag, wakeSticky]);
    const bgApplyBroadphaseWake = bg(c.pApplyBroadphaseWake, [uBroadphase, wakeSticky, candPin]);
    const bgWakeNeighbors = bg(c.pWakeNeighbors, [uBroadphase, bodyAabbs, wakeSticky]);

    this.res = {
      numVerts: data.numVerts,
      numGroups: data.numGroups,
      numClothFaces: data.numClothFaces,
      numHinges: data.numHinges,
      numTets: data.numTets,
      numSurfFaces: data.numSurfFaces,
      numSurfEdges: data.numSurfEdges,
      numBodies,
      bodyIds,
      maxGroupSpan: data.maxGroupSpan,
      nnWgStride: wgStride,
      vtCap,
      eeCap,
      posMass, velCurr, velPrev, inertial, candPin, pinTargets, extForce, vertProps, bodyParams,
      bodyRanges, bodyAabbs, bodyCull, wakeSticky, uBroadphase, telemetryOut, uTelemetry, bgTelemetry: null,
      gradBuf, rawGrad, histGrad, histUpd, h0AndV, direction, proposed,
      groupStats, groupState, groupRanges, poolBuckets,
      graphRowPtr, graphColIdx,
      clothFaces, clothDmInv, clothMat, faceCornerGrad, v2fRowPtr, v2fColIdx,
      hinges, hingeMat, hingeCornerGrad, v2hRowPtr, v2hColIdx,
      tets, tetData, tetCornerGrad, v2tRowPtr, v2tColIdx,
      surfFaces, surfEdges, vtFilterRowPtr, vtFilterColIdx, eeFilterRowPtr, eeFilterColIdx,
      hashCells, hashMaskXY, hashShiftY, hashShiftZ, hashModZ, smallScan,
      faceCenters, faceOrder, faceHashMeta,
      edgeCenters, edgeOrder, edgeHashMeta,
      hashCounts, hashOffsets, hashBlockSums,
      vtPairs, eePairs, counters, indirectArgs,
      dispBuf, fractionsU32, refPos, refreshFlag, surfDatCorr: null, pinDatCorr: null,
      surfColPairs: null, surfColIndirect: null, surfColCap,
      analyticColliders, analyticCapacity, springsBuf, springsCapacity, stitchesBuf, stitchesCapacity,
      uVertexPatch, vertexPatchOps, vertexPatchCapacity,
      packedPos, packedNormU32, diagU32,
      uPredict, uClothStretch, uClothBend, uTet, uVertexBase, uGather, uConstraints, uContactEval,
      uNnReduce, uNnStage, uPropose, uScan, uHashFace, uHashEdge, uQueryVt, uQueryEe,
      uDatInitPredict, uDatInitIter, uDatPair, uDatPinSweepRetry, uDatPinSweepFinal, uDatTet, uDatCommitIter, uDatCommitInit, uDatCommitRetry, uIndirectForce, uIndirectCond,
      uUtilHashCells, uUtilVerts, uExport, uExportForce, uSurfCull,
      bgPredict, bgClothStretch, bgClothBend, bgTet, bgVertexBase,
      bgGatherFace, bgGatherHinge, bgGatherClothPair, bgGatherTet, bgConstraints,
      bgContactVt: null, bgContactEe: null,
      bgNnReduce, bgNnEncode, bgNnUpdate, bgNnFinish, bgNnProposeCommitNoDat, bgNnProposeDatInit,
      bgHashFace: null, bgHashEdge: null, bgScan: null, bgQueryVt: null, bgQueryEe: null,
      bgDatInitPredict, bgDatInitIter, bgDatTet, bgDatVt: null, bgDatEe: null,
      bgDatPinSweepVtRetry: null, bgDatPinSweepEeRetry: null, bgDatPinSweepVtFinal: null, bgDatPinSweepEeFinal: null,
      bgDatCommitIter, bgDatCommitInit, bgDatCommitRetry,
      bgIndirectForce: null, bgIndirectCond: null,
      bgUtilZeroHash: null, bgUtilCopyRefPos: null,
      bgExport, bgExportForce, bgVertexPatch, bgReduceBodyAabbs, bgCullBodyBroadphase, bgApplyBroadphaseWake,
      bgWakeNeighbors, bgAnalyticSurfaceCull: null, bgAnalyticSurfaceGrad: null,
      bgDatAnalyticSurfacePredict: null, bgDatAnalyticSurfaceIter: null,
      selfContactBound: false,
      allBuffers,
    };

    this.hasInitialSnapshot = false;
    this.rebuildTriMeshBindGroups();

    // Migrate live GPU state for surviving bodies/groups & export initial packed positions/normals
    const enc = dev.createCommandEncoder({ label: 'nedo-topology-init' });
    if (oldRes) {
      let totalFlagOps = 0;
      if (survivingBodies) {
        for (const s of survivingBodies) {
          const bytes = s.vertexCount * 16;
          if (bytes <= 0) continue;
          const srcOff = s.oldVertOffset * 16;
          const dstOff = s.newVertOffset * 16;
          enc.copyBufferToBuffer(oldRes.posMass, srcOff, posMass, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.velCurr, srcOff, velCurr, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.velPrev, srcOff, velPrev, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.candPin, srcOff, candPin, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.pinTargets, srcOff, pinTargets, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.histGrad, srcOff, histGrad, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.histUpd, srcOff, histUpd, dstOff, bytes);
          enc.copyBufferToBuffer(oldRes.refPos, srcOff, refPos, dstOff, bytes);
          if (s.updatedFlags) totalFlagOps += s.vertexCount;
        }
      }
      if (survivingGroups) {
        for (const g of survivingGroups) {
          enc.copyBufferToBuffer(oldRes.groupState, g.oldGroup * 16, groupState, g.newGroup * 16, 16);
        }
      }
      if (totalFlagOps > 0 && survivingBodies) {
        const opsU32 = new Uint32Array(totalFlagOps * 8);
        let k = 0;
        for (const s of survivingBodies) {
          if (!s.updatedFlags) continue;
          for (let i = 0; i < s.vertexCount; i++) {
            const o = k * 8;
            opsU32[o] = 5; // OP_SET_FLAGS
            opsU32[o + 1] = s.newVertOffset + i;
            opsU32[o + 2] = s.updatedFlags[i];
            opsU32[o + 3] = 0;
            k++;
          }
        }
        this.encodeVertexPatches(enc, opsU32, totalFlagOps);
      }
    }

    this.encodeRenderExport(enc, true);
    dev.queue.submit([enc.finish()]);

    if (oldRes) {
      for (const b of oldRes.allBuffers) {
        this.retireBuffer(b);
      }
    }
  }

  addTriMeshCollider(
    id: number,
    bvh: FlatBvhData,
    friction: number,
    maxQueryDist: number,
    pos: [number, number, number],
    quat: [number, number, number, number],
    collisionFilter = 0xffffffff,
  ): GpuTriMeshColliderResource {
    const dev = this.device;
    const nodesBuf = createStorageBufferWithData(dev, `trimesh-${id}-bvh`, bvh.nodes);
    const vertsBuf = createStorageBufferWithData(dev, `trimesh-${id}-verts`, bvh.vertPosNorm);
    const trisBuf = createStorageBufferWithData(dev, `trimesh-${id}-tris`, bvh.orderedTris);
    const uniformBuf = dev.createBuffer({
      label: `trimesh-${id}-uniform`,
      size: 96, // 4 vec4s + 8 scalars (collisionFilter + pad)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const res: GpuTriMeshColliderResource = {
      id,
      enabled: true,
      friction,
      maxQueryDist,
      collisionFilter: collisionFilter >>> 0,
      pos: [...pos],
      prevPos: [...pos],
      quat: [...quat],
      prevQuat: [...quat],
      nodesBuf,
      vertsBuf,
      trisBuf,
      uniformBuf,
      bindGroup: null,
    };
    this.triMeshes.push(res);
    this.rebuildTriMeshBindGroups();
    return res;
  }

  updateTriMeshBvh(res: GpuTriMeshColliderResource, bvh: FlatBvhData): void {
    const dev = this.device;
    const oldNodes = res.nodesBuf;
    const oldVerts = res.vertsBuf;
    const oldTris = res.trisBuf;
    res.nodesBuf = createStorageBufferWithData(dev, `trimesh-${res.id}-bvh`, bvh.nodes);
    res.vertsBuf = createStorageBufferWithData(dev, `trimesh-${res.id}-verts`, bvh.vertPosNorm);
    res.trisBuf = createStorageBufferWithData(dev, `trimesh-${res.id}-tris`, bvh.orderedTris);
    this.rebuildTriMeshBindGroups();
    this.retireBuffer(oldNodes);
    this.retireBuffer(oldVerts);
    this.retireBuffer(oldTris);
  }

  removeTriMeshCollider(id: number): void {
    const idx = this.triMeshes.findIndex((m) => m.id === id);
    if (idx >= 0) {
      const m = this.triMeshes[idx];
      this.triMeshes.splice(idx, 1);
      this.retireBuffer(m.nodesBuf);
      this.retireBuffer(m.vertsBuf);
      this.retireBuffer(m.trisBuf);
      this.retireBuffer(m.uniformBuf);
    }
  }

  private ensureSelfContactBound(r: TopologyResources): SelfContactPipelines {
    const sp = this.getSelfP();
    if (r.selfContactBound) return sp;
    const dev = this.device;
    const bg = (pipeline: GPUComputePipeline, entries: GPUBuffer[]) =>
      dev.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    const bgL = (layout: GPUBindGroupLayout, entries: GPUBuffer[]) =>
      dev.createBindGroup({
        layout,
        entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });

    r.bgContactVt = bg(sp.pContactVt, [r.uContactEval, r.candPin, r.posMass, r.vertProps, r.surfFaces, r.vtPairs, r.counters, r.gradBuf]);
    r.bgContactEe = bg(sp.pContactEe, [r.uContactEval, r.candPin, r.posMass, r.vertProps, r.surfEdges, r.eePairs, r.counters, r.gradBuf]);
    r.bgHashFace = bgL(sp.bglHashBuild, [r.uHashFace, r.candPin, r.surfFaces, r.faceCenters, r.hashCounts, r.faceHashMeta, r.faceOrder, r.hashOffsets]);
    r.bgHashEdge = bgL(sp.bglHashBuild, [r.uHashEdge, r.candPin, r.surfEdges, r.edgeCenters, r.hashCounts, r.edgeHashMeta, r.edgeOrder, r.hashOffsets]);
    r.bgScan = bgL(sp.bglPrefixSum, [r.uScan, r.hashCounts, r.hashOffsets, r.hashBlockSums]);
    r.bgQueryVt = bg(sp.pQueryVt, [r.uQueryVt, r.candPin, r.surfFaces, r.hashOffsets, r.faceOrder, r.vtFilterRowPtr, r.vtFilterColIdx, r.vtPairs, r.counters]);
    r.bgQueryEe = bg(sp.pQueryEe, [r.uQueryEe, r.candPin, r.surfEdges, r.hashOffsets, r.edgeOrder, r.eeFilterRowPtr, r.eeFilterColIdx, r.eePairs, r.counters]);
    if (!r.pinDatCorr) {
      r.pinDatCorr = createStorageBuffer(dev, 'pinDatCorr', Math.max(1, r.numVerts) * 6 * 4);
      r.allBuffers.push(r.pinDatCorr);
    }
    r.bgDatVt = bg(sp.pDatVt, [r.uDatPair, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.fractionsU32]);
    r.bgDatEe = bg(sp.pDatEe, [r.uDatPair, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.fractionsU32]);
    r.bgDatPinSweepVtRetry = bgL(sp.bglDatPinSweep, [r.uDatPinSweepRetry, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.pinDatCorr, r.proposed]);
    r.bgDatPinSweepEeRetry = bgL(sp.bglDatPinSweep, [r.uDatPinSweepRetry, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.pinDatCorr, r.proposed]);
    r.bgDatPinSweepVtFinal = bgL(sp.bglDatPinSweep, [r.uDatPinSweepFinal, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.pinDatCorr, r.proposed]);
    r.bgDatPinSweepEeFinal = bgL(sp.bglDatPinSweep, [r.uDatPinSweepFinal, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.pinDatCorr, r.proposed]);
    r.bgIndirectForce = bgL(sp.bglIndirectCtrl, [r.uIndirectForce, r.refreshFlag, r.counters, r.indirectArgs, r.faceHashMeta, r.edgeHashMeta]);
    r.bgIndirectCond = bgL(sp.bglIndirectCtrl, [r.uIndirectCond, r.refreshFlag, r.counters, r.indirectArgs, r.faceHashMeta, r.edgeHashMeta]);
    r.bgUtilZeroHash = bgL(sp.bglCondUtils, [r.uUtilHashCells, r.hashCounts, r.candPin, r.refPos]);
    r.bgUtilCopyRefPos = bgL(sp.bglCondUtils, [r.uUtilVerts, r.hashCounts, r.candPin, r.refPos]);
    r.selfContactBound = true;
    return sp;
  }

  private rebuildTriMeshBindGroups(): void {
    if (!this.res || this.triMeshes.length === 0) return;
    const r = this.res;
    const tp = this.getTriMeshP();
    for (const tm of this.triMeshes) {
      tm.bindGroup = this.device.createBindGroup({
        layout: tp.pBvhTriMesh.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: tm.uniformBuf } },
          { binding: 1, resource: { buffer: r.posMass } },
          { binding: 2, resource: { buffer: r.candPin } },
          { binding: 3, resource: { buffer: r.vertProps } },
          { binding: 4, resource: { buffer: tm.nodesBuf } },
          { binding: 5, resource: { buffer: tm.vertsBuf } },
          { binding: 6, resource: { buffer: tm.trisBuf } },
          { binding: 7, resource: { buffer: r.gradBuf } },
          { binding: 8, resource: { buffer: r.bodyCull } },
        ],
      });
    }
  }

  // ── Command-Order Dynamic Data Uploads & Live Vertex Patches ────────────

  private ensureVertexPatchCapacity(encoder: GPUCommandEncoder, opCount: number): void {
    const r = this.res!;
    if (opCount <= r.vertexPatchCapacity) return;
    let nextCap = r.vertexPatchCapacity * 2;
    while (nextCap < opCount) nextCap *= 2;
    const nb = createStorageBuffer(this.device, 'vertexPatchOps', nextCap * VERTEX_PATCH_OP_BYTES);
    const oldBuf = r.vertexPatchOps;
    const idx = r.allBuffers.indexOf(oldBuf);
    if (idx >= 0) r.allBuffers[idx] = nb;
    else r.allBuffers.push(nb);
    this.retireEncodeBuffer(oldBuf, encoder);
    r.vertexPatchOps = nb;
    r.vertexPatchCapacity = nextCap;
    r.bgVertexPatch = this.device.createBindGroup({
      layout: this.core.bglVertexPatch,
      entries: [r.uVertexPatch, r.vertexPatchOps, r.posMass, r.velCurr, r.candPin, r.pinTargets].map(
        (buffer, binding) => ({ binding, resource: { buffer } }),
      ),
    });
  }

  encodeVertexPatches(encoder: GPUCommandEncoder, opsU32: Uint32Array, opCount: number): void {
    if (!this.res || opCount <= 0) return;
    const r = this.res;
    this.ensureVertexPatchCapacity(encoder, opCount);
    this.stageCopy(encoder, r.vertexPatchOps, 0, opsU32, opCount * VERTEX_PATCH_OP_BYTES);
    const u = this._u32Scratch;
    const f = this._f32Scratch;
    u[0] = opCount; u[1] = 0; u[2] = 0; u[3] = 0;
    f[4] = 0; f[5] = 0; f[6] = 0; f[7] = 0;
    this.stageCopy(encoder, r.uVertexPatch, 0, u, 32);

    const pass = encoder.beginComputePass({ label: 'nedo-vertex-patch' });
    pass.setPipeline(this.core.pApplyVertexPatches);
    pass.setBindGroup(0, r.bgVertexPatch);
    pass.dispatchWorkgroups(Math.ceil(opCount / 64));
    pass.end();
  }

  encodeRangeImpulse(
    encoder: GPUCommandEncoder,
    vertOffset: number,
    vertCount: number,
    skipPinned: boolean,
    dvx: number,
    dvy: number,
    dvz: number,
  ): void {
    if (!this.res || vertCount <= 0) return;
    const r = this.res;
    const u = this._u32Scratch;
    const f = this._f32Scratch;
    u[0] = vertCount;
    u[1] = vertOffset;
    u[2] = skipPinned ? 1 : 0;
    u[3] = 0;
    f[4] = dvx;
    f[5] = dvy;
    f[6] = dvz;
    f[7] = 0;
    this.stageCopy(encoder, r.uVertexPatch, 0, u, 32);

    const pass = encoder.beginComputePass({ label: 'nedo-range-impulse' });
    pass.setPipeline(this.core.pApplyRangeImpulse);
    pass.setBindGroup(0, r.bgVertexPatch);
    pass.dispatchWorkgroups(Math.ceil(vertCount / 64));
    pass.end();
  }

  encodeRangeFlags(
    encoder: GPUCommandEncoder,
    vertOffset: number,
    vertCount: number,
    clearMask: number,
    setMask: number,
  ): void {
    if (!this.res || vertCount <= 0) return;
    const r = this.res;
    const u = this._u32Scratch;
    const f = this._f32Scratch;
    u[0] = vertCount;
    u[1] = vertOffset;
    u[2] = clearMask >>> 0;
    u[3] = setMask >>> 0;
    f[4] = 0; f[5] = 0; f[6] = 0; f[7] = 0;
    this.stageCopy(encoder, r.uVertexPatch, 0, u, 32);

    const pass = encoder.beginComputePass({ label: 'nedo-range-flags' });
    pass.setPipeline(this.core.pApplyRangeFlags);
    pass.setBindGroup(0, r.bgVertexPatch);
    pass.dispatchWorkgroups(Math.ceil(vertCount / 64));
    pass.end();
  }

  invalidateContactSnapshot(): void {
    this.hasInitialSnapshot = false;
  }

  encodeUploadExtForceRange(
    encoder: GPUCommandEncoder,
    globalVertOffset: number,
    data: Float32Array,
    vertCount: number,
  ): void {
    if (!this.res || vertCount <= 0) return;
    this.stageCopy(encoder, this.res.extForce, globalVertOffset * 16, data, vertCount * 16);
  }

  encodeUploadMaterialBuffers(
    encoder: GPUCommandEncoder,
    vertProps?: Float32Array,
    clothMat?: Float32Array,
    hingeMat?: Float32Array,
    tetData?: Float32Array,
    bodyParams?: Float32Array,
  ): void {
    if (!this.res) return;
    if (vertProps && vertProps.byteLength) this.stageCopy(encoder, this.res.vertProps, 0, vertProps, vertProps.byteLength);
    if (clothMat && clothMat.byteLength) this.stageCopy(encoder, this.res.clothMat, 0, clothMat, clothMat.byteLength);
    if (hingeMat && hingeMat.byteLength) this.stageCopy(encoder, this.res.hingeMat, 0, hingeMat, hingeMat.byteLength);
    if (tetData && tetData.byteLength) this.stageCopy(encoder, this.res.tetData, 0, tetData, tetData.byteLength);
    if (bodyParams && bodyParams.byteLength) this.stageCopy(encoder, this.res.bodyParams, 0, bodyParams, bodyParams.byteLength);
  }

  encodeWakeNeighborsOfBody(
    encoder: GPUCommandEncoder,
    targetBodyIdx: number,
    aabbPad = 0.05,
  ): void {
    const r = this.res;
    if (!r || r.numBodies < 2 || targetBodyIdx < 0 || targetBodyIdx >= r.numBodies) return;
    const u = this._u32Scratch;
    const f = this._f32Scratch;
    u[0] = r.numBodies;
    u[1] = r.numVerts;
    u[2] = 0;
    u[3] = (r.hashCells + 3) * 2;
    f[4] = 0;
    f[5] = aabbPad;
    u[6] = 1;
    u[7] = targetBodyIdx >>> 0;
    this.stageCopy(encoder, r.uBroadphase, 0, u, 32);
    // Mark step uniforms dirty so encodeStepUniforms restores uBroadphase (numColliders, dt, aabbPad) on next step
    this.stepUniformsSynced = false;

    const pass = encoder.beginComputePass({ label: 'nedo-wake-neighbors' });
    pass.setPipeline(this.core.pWakeNeighbors);
    pass.setBindGroup(0, r.bgWakeNeighbors);
    pass.dispatchWorkgroups(Math.ceil(r.numBodies / 64));
    pass.setPipeline(this.core.pApplyBroadphaseWake);
    pass.setBindGroup(0, r.bgApplyBroadphaseWake);
    pass.dispatchWorkgroups(Math.ceil(r.numVerts / 64));
    pass.end();
  }

  resetBodyState(
    vertOffset: number,
    vertCount: number,
    groupId: number,
    posMass: Float32Array,
    vel: Float32Array,
    candPin: Float32Array,
    pinTargets: Float32Array,
    bodyIdx = -1,
    wakeNeighbors = false,
    aabbPad = 0.05,
  ): void {
    if (!this.res) return;
    const r = this.res;
    const q = this.device.queue;
    const byteOff = vertOffset * 16;
    const zeros = new Float32Array(vertCount * 4);
    q.writeBuffer(r.posMass, byteOff, posMass.buffer, posMass.byteOffset, posMass.byteLength);
    q.writeBuffer(r.velCurr, byteOff, vel.buffer, vel.byteOffset, vel.byteLength);
    q.writeBuffer(r.velPrev, byteOff, vel.buffer, vel.byteOffset, vel.byteLength);
    q.writeBuffer(r.candPin, byteOff, candPin.buffer, candPin.byteOffset, candPin.byteLength);
    q.writeBuffer(r.pinTargets, byteOff, pinTargets.buffer, pinTargets.byteOffset, pinTargets.byteLength);
    q.writeBuffer(r.extForce, byteOff, zeros);
    q.writeBuffer(r.histGrad, byteOff, zeros);
    q.writeBuffer(r.histUpd, byteOff, zeros);
    const logInit = Math.log(this.initialScale);
    const gs = new Float32Array([logInit, logInit, logInit, 1.0]);
    q.writeBuffer(r.groupState, groupId * 16, gs);
    this.hasInitialSnapshot = false;
    const enc = this.device.createCommandEncoder({ label: 'nedo-reset-export' });
    if (wakeNeighbors && bodyIdx >= 0) {
      // bodyAabbs still holds this body's previous AABB until the next substep's reduce_body_aabbs
      this.encodeWakeNeighborsOfBody(enc, bodyIdx, aabbPad);
    }
    this.encodeRenderExport(enc, true);
    q.submit([enc.finish()]);
  }

  initRigidPipeline(weights: ParsedNedoWeights): RigidGpuPipeline {
    if (!this.rigid) {
      this.rigid = new RigidGpuPipeline(this.device, weights, this.precision);
    }
    return this.rigid;
  }

  getRigidPipeline(): RigidGpuPipeline | null {
    return this.rigid;
  }

  uploadRigidTopology(
    data: PackedRigidWorldData,
    initialStepCount = 0,
    initialSimTime = 0,
    migrations?: readonly RigidBodyMigration[],
    jointMigrations?: readonly RigidJointMigration[],
  ): void {
    if (!this.rigid) {
      throw new Error('Rigid GPU pipeline not initialized before uploading rigid topology.');
    }
    this.rigid.uploadTopology(data, initialStepCount, initialSimTime, migrations, jointMigrations);
  }

  encodeUploadRigidExtWrenches(encoder: GPUCommandEncoder, extWrenches: Float32Array): void {
    this.rigid?.encodeUploadExtWrenches(encoder, this.boundStageCopy, extWrenches);
  }

  private readonly boundStageCopy = (
    encoder: GPUCommandEncoder,
    dst: GPUBuffer,
    dstOffset: number,
    src: ArrayBufferView,
    byteLength?: number,
  ): void => {
    this.stageCopy(encoder, dst, dstOffset, src, byteLength);
  };

  schedulePostSubmitTasks(): void {
    this.rigid?.scheduleRingMap();
    if (
      this.encodeRetiredCurr.length > 0 ||
      this.encodeRetiredPrev.length > 0 ||
      this.retiredBuffers.length > 0
    ) {
      const batch: GPUBuffer[] = [];
      for (let i = 0; i < this.encodeRetiredPrev.length; i++) batch.push(this.encodeRetiredPrev[i]);
      for (let i = 0; i < this.encodeRetiredCurr.length; i++) batch.push(this.encodeRetiredCurr[i]);
      for (let i = 0; i < this.retiredBuffers.length; i++) batch.push(this.retiredBuffers[i]);
      this.encodeRetiredPrev = [];
      this.encodeRetiredCurr = [];
      this.retiredBuffers = [];
      this.lastEncodeRetiredEncoder = null;
      void this.device.queue.onSubmittedWorkDone().then(() => {
        for (const b of batch) b.destroy();
      });
    }
  }

  encodeUploadAnalyticColliders(encoder: GPUCommandEncoder, data: Float32Array, count: number): void {
    if (count === 0) return;
    if (this.res) {
      const r = this.res;
      if (count > r.analyticCapacity) {
        const nextCap = Math.max(count, r.analyticCapacity * 2);
        const newBuf = createStorageBuffer(this.device, 'analyticColliders', nextCap * ANALYTIC_COLLIDER_FLOATS * 4);
        const oldBuf = r.analyticColliders;
        const idx = r.allBuffers.indexOf(oldBuf);
        if (idx >= 0) r.allBuffers[idx] = newBuf;
        else r.allBuffers.push(newBuf);
        this.retireEncodeBuffer(oldBuf, encoder);
        r.analyticColliders = newBuf;
        r.analyticCapacity = nextCap;
        r.bgVertexBase = this.device.createBindGroup({
          layout: this.core.pVertexBase.getBindGroupLayout(0),
          entries: [
            r.uVertexBase, r.posMass, r.candPin, r.inertial, r.extForce, r.vertProps, r.analyticColliders, r.gradBuf, r.bodyCull,
          ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        r.bgDatInitPredict = this.device.createBindGroup({
          layout: this.core.pDatInit.getBindGroupLayout(0),
          entries: [
            r.uDatInitPredict, r.candPin, r.proposed, r.analyticColliders, r.dispBuf, r.fractionsU32, r.bodyCull,
          ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        r.bgDatInitIter = this.device.createBindGroup({
          layout: this.core.pDatInit.getBindGroupLayout(0),
          entries: [
            r.uDatInitIter, r.candPin, r.proposed, r.analyticColliders, r.dispBuf, r.fractionsU32, r.bodyCull,
          ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        r.bgNnProposeDatInit = this.device.createBindGroup({
          layout: this.core.pNnProposeDatInit.getBindGroupLayout(0),
          entries: [
            r.uDatInitIter, r.candPin, r.direction, r.groupState, r.pinTargets, r.analyticColliders, r.dispBuf, r.fractionsU32, r.bodyCull,
          ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        r.bgCullBodyBroadphase = this.device.createBindGroup({
          layout: this.core.pCullBodyBroadphase.getBindGroupLayout(0),
          entries: [
            r.uBroadphase, r.bodyAabbs, r.analyticColliders, r.bodyCull, r.hashOffsets, r.refreshFlag, r.wakeSticky,
          ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        r.bgAnalyticSurfaceCull = null;
        r.bgAnalyticSurfaceGrad = null;
        r.bgDatAnalyticSurfacePredict = null;
        r.bgDatAnalyticSurfaceIter = null;
        r.bgTelemetry = null;
      }
      this.stageCopy(encoder, r.analyticColliders, 0, data, count * ANALYTIC_COLLIDER_FLOATS * 4);
    } else if (this.rigid) {
      if (!this.standaloneColliders || count > this.standaloneCollidersCap) {
        const nextCap = Math.max(count, Math.max(8, this.standaloneCollidersCap * 2));
        const newBuf = createStorageBuffer(this.device, 'rigidAnalyticColliders', nextCap * ANALYTIC_COLLIDER_FLOATS * 4);
        if (this.standaloneColliders) this.retireEncodeBuffer(this.standaloneColliders, encoder);
        this.standaloneColliders = newBuf;
        this.standaloneCollidersCap = nextCap;
      }
      this.stageCopy(encoder, this.standaloneColliders, 0, data, count * ANALYTIC_COLLIDER_FLOATS * 4);
    }
  }

  encodeUploadConstraints(
    encoder: GPUCommandEncoder,
    springsData: Float32Array,
    springCount: number,
    stitchesData: Float32Array,
    stitchCount: number,
  ): void {
    if (!this.res) return;
    const r = this.res;
    let rebind = false;
    if (springCount > r.springsCapacity) {
      const nextCap = Math.max(springCount, r.springsCapacity * 2);
      const nb = createStorageBuffer(this.device, 'springsBuf', nextCap * SPRING_RECORD_BYTES);
      const oldBuf = r.springsBuf;
      const idx = r.allBuffers.indexOf(oldBuf);
      if (idx >= 0) r.allBuffers[idx] = nb;
      this.retireEncodeBuffer(oldBuf, encoder);
      r.springsBuf = nb;
      r.springsCapacity = nextCap;
      rebind = true;
    }
    if (stitchCount > r.stitchesCapacity) {
      const nextCap = Math.max(stitchCount, r.stitchesCapacity * 2);
      const nb = createStorageBuffer(this.device, 'stitchesBuf', nextCap * STITCH_RECORD_BYTES);
      const oldBuf = r.stitchesBuf;
      const idx = r.allBuffers.indexOf(oldBuf);
      if (idx >= 0) r.allBuffers[idx] = nb;
      this.retireEncodeBuffer(oldBuf, encoder);
      r.stitchesBuf = nb;
      r.stitchesCapacity = nextCap;
      rebind = true;
    }
    if (rebind) {
      r.bgConstraints = this.device.createBindGroup({
        layout: this.core.pConstraints.getBindGroupLayout(0),
        entries: [r.uConstraints, r.candPin, r.posMass, r.springsBuf, r.stitchesBuf, r.gradBuf].map(
          (buffer, binding) => ({ binding, resource: { buffer } }),
        ),
      });
    }
    if (springCount > 0) {
      this.stageCopy(encoder, r.springsBuf, 0, springsData, springCount * SPRING_RECORD_BYTES);
    }
    if (stitchCount > 0) {
      this.stageCopy(encoder, r.stitchesBuf, 0, stitchesData, stitchCount * STITCH_RECORD_BYTES);
    }
  }

  clearOverflowCounters(): void {
    if (!this.res) return;
    this.device.queue.writeBuffer(this.res.counters, 8, ZERO_U32_2);
  }

  /**
   * Encode the 24-byte GPU overflow + NaN + collider-cull-overflow monitor copy into an existing command encoder if idle.
   * Call `finishOverflowPollAsync()` immediately after submitting that encoder.
   */
  encodeOverflowCopyIfIdle(encoder: GPUCommandEncoder): { vtCap: number; eeCap: number } | null {
    if (this.disposed || this.overflowPollInFlight || !this.res) return null;
    const r = this.res;
    this.overflowPollInFlight = true;
    encoder.copyBufferToBuffer(r.counters, 0, this.overflowStagingBuf, 0, 16);
    encoder.copyBufferToBuffer(r.diagU32, 8, this.overflowStagingBuf, 16, 4);
    encoder.copyBufferToBuffer(r.refreshFlag, 8, this.overflowStagingBuf, 20, 4);
    return { vtCap: r.vtCap, eeCap: r.eeCap };
  }

  finishOverflowPollAsync(
    caps: { vtCap: number; eeCap: number },
    onResult: (
      vtOverflow: number,
      eeOverflow: number,
      vtCapacity: number,
      eeCapacity: number,
      nanDetected: boolean,
      cullOverflow: number,
    ) => void,
  ): void {
    this.overflowStagingBuf
      .mapAsync(GPUMapMode.READ, 0, 24)
      .then(() => {
        if (this.disposed) {
          this.overflowStagingBuf.unmap();
          this.overflowPollInFlight = false;
          return;
        }
        const u32 = new Uint32Array(this.overflowStagingBuf.getMappedRange(0, 24));
        const vtOv = u32[2];
        const eeOv = u32[3];
        const nanDetected = u32[4] !== 0;
        const cullOv = u32[5];
        this.overflowStagingBuf.unmap();
        this.overflowPollInFlight = false;
        if (vtOv > 0 || eeOv > 0 || nanDetected) {
          onResult(vtOv, eeOv, caps.vtCap, caps.eeCap, nanDetected, cullOv);
        }
      })
      .catch(() => {
        this.overflowPollInFlight = false;
      });
  }

  /**
   * Non-blocking single-in-flight check of GPU overflow + NaN counters.
   * Never stalls the main thread; returns immediately if a poll is already in flight or topology is empty.
   */
  pollOverflowAsync(
    onResult: (
      vtOverflow: number,
      eeOverflow: number,
      vtCapacity: number,
      eeCapacity: number,
      nanDetected: boolean,
      cullOverflow: number,
    ) => void,
  ): void {
    const enc = this.device.createCommandEncoder({ label: 'nedo-overflow-poll' });
    const caps = this.encodeOverflowCopyIfIdle(enc);
    if (!caps) return;
    this.device.queue.submit([enc.finish()]);
    this.finishOverflowPollAsync(caps, onResult);
  }

  growPairBuffers(newVtCap: number, newEeCap: number): { vtCapacity: number; eeCapacity: number } {
    const maxCap = this.getMaxPairCapacity();
    const clampedVt = Math.max(1, Math.min(newVtCap, maxCap));
    const clampedEe = Math.max(1, Math.min(newEeCap, maxCap));
    if (!this.res) return { vtCapacity: clampedVt, eeCapacity: clampedEe };
    const r = this.res;
    let changed = false;
    if (clampedVt > r.vtCap) {
      const nb = createStorageBuffer(this.device, 'vtPairs', clampedVt * 8);
      const oldBuf = r.vtPairs;
      const idx = r.allBuffers.indexOf(oldBuf);
      if (idx >= 0) r.allBuffers[idx] = nb;
      this.retireBuffer(oldBuf);
      r.vtPairs = nb;
      r.vtCap = clampedVt;
      changed = true;
    }
    if (clampedEe > r.eeCap) {
      const nb = createStorageBuffer(this.device, 'eePairs', clampedEe * 8);
      const oldBuf = r.eePairs;
      const idx = r.allBuffers.indexOf(oldBuf);
      if (idx >= 0) r.allBuffers[idx] = nb;
      this.retireBuffer(oldBuf);
      r.eePairs = nb;
      r.eeCap = clampedEe;
      changed = true;
    }
    if (changed) {
      if (r.selfContactBound) {
        const sp = this.getSelfP();
        const bg = (pipeline: GPUComputePipeline, entries: GPUBuffer[]) =>
          this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
          });
        r.bgQueryVt = bg(sp.pQueryVt, [r.uQueryVt, r.candPin, r.surfFaces, r.hashOffsets, r.faceOrder, r.vtFilterRowPtr, r.vtFilterColIdx, r.vtPairs, r.counters]);
        r.bgQueryEe = bg(sp.pQueryEe, [r.uQueryEe, r.candPin, r.surfEdges, r.hashOffsets, r.edgeOrder, r.eeFilterRowPtr, r.eeFilterColIdx, r.eePairs, r.counters]);
        r.bgContactVt = bg(sp.pContactVt, [r.uContactEval, r.candPin, r.posMass, r.vertProps, r.surfFaces, r.vtPairs, r.counters, r.gradBuf]);
        r.bgContactEe = bg(sp.pContactEe, [r.uContactEval, r.candPin, r.posMass, r.vertProps, r.surfEdges, r.eePairs, r.counters, r.gradBuf]);
        r.bgDatVt = bg(sp.pDatVt, [r.uDatPair, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.fractionsU32]);
        r.bgDatEe = bg(sp.pDatEe, [r.uDatPair, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.fractionsU32]);
        if (r.pinDatCorr) {
          const bgL = (layout: GPUBindGroupLayout, entries: GPUBuffer[]) =>
            this.device.createBindGroup({
              layout,
              entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
          r.bgDatPinSweepVtRetry = bgL(sp.bglDatPinSweep, [r.uDatPinSweepRetry, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.pinDatCorr, r.proposed]);
          r.bgDatPinSweepEeRetry = bgL(sp.bglDatPinSweep, [r.uDatPinSweepRetry, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.pinDatCorr, r.proposed]);
          r.bgDatPinSweepVtFinal = bgL(sp.bglDatPinSweep, [r.uDatPinSweepFinal, r.candPin, r.dispBuf, r.surfFaces, r.vtPairs, r.counters, r.pinDatCorr, r.proposed]);
          r.bgDatPinSweepEeFinal = bgL(sp.bglDatPinSweep, [r.uDatPinSweepFinal, r.candPin, r.dispBuf, r.surfEdges, r.eePairs, r.counters, r.pinDatCorr, r.proposed]);
        }
      }
      this.hasInitialSnapshot = false;
      this.stepUniformsSynced = false;
    }
    return { vtCapacity: r.vtCap, eeCapacity: r.eeCap };
  }

  /**
   * Replace VT/EE contact exclusion CSR buffers live (e.g. when stitches are added/removed)
   * without disturbing GPU simulation state.
   */
  updateContactFilters(
    vtExcluded: CSRGraph,
    eeExcluded: CSRGraph,
    encoder?: GPUCommandEncoder,
  ): void {
    if (!this.res) return;
    const r = this.res;
    const dev = this.device;
    const replaceBuf = (oldBuf: GPUBuffer, label: string, data: Uint32Array): GPUBuffer => {
      const nb = createStorageBufferWithData(dev, label, data);
      const idx = r.allBuffers.indexOf(oldBuf);
      if (idx >= 0) r.allBuffers[idx] = nb;
      if (encoder) this.retireEncodeBuffer(oldBuf, encoder);
      else this.retireBuffer(oldBuf);
      return nb;
    };
    r.vtFilterRowPtr = replaceBuf(r.vtFilterRowPtr, 'vtFilterRowPtr', vtExcluded.rowPtr);
    r.vtFilterColIdx = replaceBuf(
      r.vtFilterColIdx,
      'vtFilterColIdx',
      vtExcluded.colIndices.length ? vtExcluded.colIndices : new Uint32Array(1),
    );
    r.eeFilterRowPtr = replaceBuf(r.eeFilterRowPtr, 'eeFilterRowPtr', eeExcluded.rowPtr);
    r.eeFilterColIdx = replaceBuf(
      r.eeFilterColIdx,
      'eeFilterColIdx',
      eeExcluded.colIndices.length ? eeExcluded.colIndices : new Uint32Array(1),
    );
    if (r.selfContactBound) {
      const sp = this.getSelfP();
      const bg = (pipeline: GPUComputePipeline, entries: GPUBuffer[]) =>
        dev.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
      r.bgQueryVt = bg(sp.pQueryVt, [r.uQueryVt, r.candPin, r.surfFaces, r.hashOffsets, r.faceOrder, r.vtFilterRowPtr, r.vtFilterColIdx, r.vtPairs, r.counters]);
      r.bgQueryEe = bg(sp.pQueryEe, [r.uQueryEe, r.candPin, r.surfEdges, r.hashOffsets, r.edgeOrder, r.eeFilterRowPtr, r.eeFilterColIdx, r.eePairs, r.counters]);
    }
    this.hasInitialSnapshot = false;
  }

  // ── Command-Order Uniform Updates (Zero Allocation) ─────────────────────

  private encodeStepUniforms(encoder: GPUCommandEncoder, cfg: GpuStepUniforms): void {
    const r = this.res!;
    const f = this._f32Scratch;
    const u = this._u32Scratch;
    const [gx, gy, gz] = cfg.gravity;

    // Fast skip when step uniforms haven't changed since last upload (saves ~18 queue.writeBuffer + copyBufferToBuffer calls/substep!)
    const k = this.lastStepUniformKey;
    const keyUnchanged =
      this.stepUniformsSynced &&
      k[0] === cfg.dt &&
      k[1] === gx &&
      k[2] === gy &&
      k[3] === gz &&
      k[4] === cfg.initMode &&
      k[5] === (cfg.dat ? 1 : 0) &&
      k[6] === cfg.datGamma &&
      k[7] === (cfg.tetInversionGuard ? 1 : 0) &&
      k[8] === cfg.tetMinJacobian &&
      k[9] === (cfg.selfContact ? 1 : 0) &&
      k[10] === (cfg.refreshMode === 'dat-exact' ? 1 : 0) &&
      k[11] === cfg.queryRadius &&
      k[12] === cfg.clothContactRadius &&
      k[13] === cfg.clothContactStiffness &&
      k[14] === cfg.bodyContactRadius &&
      k[15] === cfg.bodyContactStiffness &&
      k[16] === cfg.frictionEps &&
      k[17] === cfg.edgeEps &&
      k[18] === cfg.numAnalyticColliders &&
      k[19] === cfg.numSprings &&
      k[20] === cfg.numStitches &&
      k[21] === r.vtCap &&
      k[22] === r.eeCap &&
      k[23] === cfg.aabbPad &&
      k[24] === (cfg.sleepingEnabled ? 1 : 0);

    if (!keyUnchanged) {
      k[0] = cfg.dt;
      k[1] = gx;
      k[2] = gy;
      k[3] = gz;
      k[4] = cfg.initMode;
      k[5] = cfg.dat ? 1 : 0;
      k[6] = cfg.datGamma;
      k[7] = cfg.tetInversionGuard ? 1 : 0;
      k[8] = cfg.tetMinJacobian;
      k[9] = cfg.selfContact ? 1 : 0;
      k[10] = cfg.refreshMode === 'dat-exact' ? 1 : 0;
      k[11] = cfg.queryRadius;
      k[12] = cfg.clothContactRadius;
      k[13] = cfg.clothContactStiffness;
      k[14] = cfg.bodyContactRadius;
      k[15] = cfg.bodyContactStiffness;
      k[16] = cfg.frictionEps;
      k[17] = cfg.edgeEps;
      k[18] = cfg.numAnalyticColliders;
      k[19] = cfg.numSprings;
      k[20] = cfg.numStitches;
      k[21] = r.vtCap;
      k[22] = r.eeCap;
      k[23] = cfg.aabbPad;
      k[24] = cfg.sleepingEnabled ? 1 : 0;
      this.stepUniformsSynced = true;

      const gMag = Math.hypot(gx, gy, gz);

      // uPredict (48 B)
      f[0] = cfg.dt;
      f[1] = 1.0 / cfg.dt;
      f[2] = gx;
      f[3] = gy;
      f[4] = gz;
      f[5] = gMag;
      u[6] = cfg.initMode;
      u[7] = r.numVerts;
      u[8] = cfg.dat ? 1 : 0;
      u[9] = 0; u[10] = 0; u[11] = 0;
      this.stageCopy(encoder, r.uPredict, 0, u, 48);

      // uClothStretch (16 B): numFaces, invDt, 0, 0
      if (r.numClothFaces > 0) {
        u[0] = r.numClothFaces; f[1] = 1.0 / cfg.dt; u[2] = 0; u[3] = 0;
        this.stageCopy(encoder, r.uClothStretch, 0, u, 16);
      }

      // uTet (16 B): numTets, invDt, inversionGuard, barrierJ
      if (r.numTets > 0) {
        const barrierJ = Math.max(cfg.tetMinJacobian * 2.5, 0.15);
        u[0] = r.numTets;
        f[1] = 1.0 / cfg.dt;
        u[2] = cfg.tetInversionGuard ? 1 : 0;
        f[3] = barrierJ;
        this.stageCopy(encoder, r.uTet, 0, u, 16);

        // uDatTet (16 B): numTets, gamma, minJacobian, 0
        u[0] = r.numTets;
        f[1] = cfg.datGamma;
        f[2] = cfg.tetMinJacobian;
        u[3] = 0;
        this.stageCopy(encoder, r.uDatTet, 0, u, 16);
      }

      // uVertexBase (48 B)
      f[0] = 1.0 / (cfg.dt * cfg.dt);
      f[1] = gx;
      f[2] = gy;
      f[3] = gz;
      f[4] = cfg.bodyContactRadius;
      f[5] = cfg.bodyContactStiffness;
      f[6] = cfg.frictionEps * cfg.dt;
      u[7] = r.numVerts;
      u[8] = cfg.numAnalyticColliders;
      u[9] = r.numSurfFaces; u[10] = 0; u[11] = 0;
      this.stageCopy(encoder, r.uVertexBase, 0, u, 48);

      // uSurfCull (16 B): numSurfFaces, numColliders, pairCapacity, maxBodyContactRadius
      u[0] = r.numSurfFaces;
      u[1] = cfg.numAnalyticColliders;
      u[2] = r.surfColCap;
      f[3] = Math.max(cfg.bodyContactRadius, cfg.aabbPad - 0.05);
      this.stageCopy(encoder, r.uSurfCull, 0, u, 16);

      // uConstraints (16 B): numSprings, numStitches, invDt, pad
      u[0] = cfg.numSprings;
      u[1] = cfg.numStitches;
      f[2] = 1.0 / cfg.dt;
      u[3] = 0;
      this.stageCopy(encoder, r.uConstraints, 0, u, 16);

      // uContactEval (32 B)
      f[0] = cfg.clothContactRadius;
      f[1] = cfg.selfContact ? cfg.clothContactStiffness : 0.0;
      f[2] = cfg.frictionEps * cfg.dt;
      f[3] = cfg.edgeEps;
      u[4] = r.vtCap;
      u[5] = r.eeCap;
      u[6] = 0; u[7] = 0;
      this.stageCopy(encoder, r.uContactEval, 0, u, 32);

      // uHashFace & uHashEdge (32 B each)
      u[0] = r.numSurfFaces; u[1] = 0; f[2] = cfg.queryRadius; u[3] = r.hashCells;
      u[4] = r.hashMaskXY; u[5] = r.hashShiftY; u[6] = r.hashShiftZ; u[7] = r.hashModZ;
      this.stageCopy(encoder, r.uHashFace, 0, u, 32);
      u[0] = r.numSurfEdges; u[1] = 1; f[2] = cfg.queryRadius; u[3] = r.hashCells;
      this.stageCopy(encoder, r.uHashEdge, 0, u, 32);

      // uQueryVt & uQueryEe (48 B each)
      u[0] = r.numVerts; u[1] = r.numSurfFaces; f[2] = cfg.queryRadius; u[3] = r.vtCap;
      u[4] = r.hashCells; u[5] = r.hashMaskXY; u[6] = r.hashShiftY; u[7] = r.hashShiftZ;
      u[8] = r.hashModZ; u[9] = 0; u[10] = 0; u[11] = 0;
      this.stageCopy(encoder, r.uQueryVt, 0, u, 48);
      u[0] = r.numSurfEdges; f[1] = cfg.queryRadius; f[2] = cfg.edgeEps; u[3] = r.eeCap;
      u[4] = r.hashCells; u[5] = r.hashMaskXY; u[6] = r.hashShiftY; u[7] = r.hashShiftZ;
      u[8] = r.hashModZ; u[9] = r.hashCells + 3; u[10] = 0; u[11] = 0;
      this.stageCopy(encoder, r.uQueryEe, 0, u, 48);

      // uDatInitPredict & uDatInitIter (32 B each)
      u[0] = r.numVerts; u[1] = cfg.numAnalyticColliders; f[2] = cfg.datGamma; f[3] = cfg.bodyContactRadius;
      u[4] = 1; u[5] = 0; u[6] = 0; u[7] = 0;
      this.stageCopy(encoder, r.uDatInitPredict, 0, u, 32);
      u[4] = 0;
      this.stageCopy(encoder, r.uDatInitIter, 0, u, 32);

      // uDatPair (16 B)
      f[0] = cfg.datGamma; u[1] = r.vtCap; u[2] = r.eeCap; u[3] = 0;
      this.stageCopy(encoder, r.uDatPair, 0, u, 16);

      // uDatCommitIter, uDatCommitInit & uDatCommitRetry (16 B) + uDatPinSweepRetry/Final (32 B)
      const hasSelf = cfg.selfContact && (r.numSurfFaces > 0 || r.numSurfEdges > 0);
      const useExactBudget = hasSelf && cfg.refreshMode === 'dat-exact';
      const budgetR = useExactBudget ? 0.5 * cfg.datGamma * cfg.queryRadius : 0.0;
      const refreshR = budgetR * (1.0 - 1e-6);
      const maxLogScale = budgetR > 0
        ? Math.max(NEDO_MIN_LOG_SCALE, Math.min(NEDO_MAX_LOG_SCALE, Math.log(2.5 * budgetR)))
        : NEDO_MAX_LOG_SCALE;
      u[0] = r.numVerts; u[1] = r.numGroups; u[2] = r.nnWgStride; u[3] = POOL_BUCKETS;
      f[4] = maxLogScale; u[5] = 0; u[6] = 0; u[7] = 0;
      this.stageCopy(encoder, r.uNnStage, 0, u, 32);

      u[0] = r.numVerts; f[1] = budgetR; f[2] = refreshR; u[3] = 1;
      this.stageCopy(encoder, r.uDatCommitIter, 0, u, 16);
      u[3] = 0;
      this.stageCopy(encoder, r.uDatCommitInit, 0, u, 16);
      u[3] = 2;
      this.stageCopy(encoder, r.uDatCommitRetry, 0, u, 16);

      f[0] = cfg.datGamma; u[1] = r.vtCap; u[2] = r.eeCap; u[3] = r.numVerts;
      f[4] = budgetR * 0.75; f[5] = budgetR; u[6] = 0; u[7] = 0;
      this.stageCopy(encoder, r.uDatPinSweepRetry, 0, u, 32);
      f[4] = 0.0;
      this.stageCopy(encoder, r.uDatPinSweepFinal, 0, u, 32);

      // uIndirectForce & uIndirectCond (48 B)
      u[0] = r.numVerts; u[1] = r.numSurfFaces; u[2] = r.numSurfEdges;
      u[3] = r.vtCap; u[4] = r.eeCap; u[5] = 1; u[6] = r.hashCells; u[7] = r.smallScan ? 1 : 0;
      u[8] = r.numTets; u[9] = 0; u[10] = 0; u[11] = 0;
      this.stageCopy(encoder, r.uIndirectForce, 0, u, 48);
      u[5] = 0;
      this.stageCopy(encoder, r.uIndirectCond, 0, u, 48);

      // uBroadphase (32 B)
      u[0] = r.numBodies;
      u[1] = r.numVerts;
      u[2] = cfg.numAnalyticColliders;
      u[3] = (r.hashCells + 3) * 2;
      f[4] = cfg.dt;
      f[5] = cfg.aabbPad;
      u[6] = cfg.sleepingEnabled ? 1 : 0;
      u[7] = 0;
      this.stageCopy(encoder, r.uBroadphase, 0, u, 32);
    }

    // TriMesh collider uniforms (zero-alloc scratch, staged in command order)
    const tf = this._tmUniformF32;
    const tu = this._tmUniformU32;
    for (let i = 0; i < this.triMeshes.length; i++) {
      const tm = this.triMeshes[i];
      if (!tm.enabled) continue;
      tf[0] = tm.pos[0]; tf[1] = tm.pos[1]; tf[2] = tm.pos[2]; tf[3] = tm.friction;
      tf[4] = tm.prevPos[0]; tf[5] = tm.prevPos[1]; tf[6] = tm.prevPos[2];
      tf[7] = Math.max(tm.maxQueryDist, cfg.maxBodyContactRadius + 1e-4);
      tf[8] = tm.quat[0]; tf[9] = tm.quat[1]; tf[10] = tm.quat[2]; tf[11] = tm.quat[3];
      tf[12] = tm.prevQuat[0]; tf[13] = tm.prevQuat[1]; tf[14] = tm.prevQuat[2]; tf[15] = tm.prevQuat[3];
      tf[16] = cfg.bodyContactRadius;
      tf[17] = cfg.bodyContactStiffness;
      tf[18] = cfg.frictionEps * cfg.dt;
      tu[19] = r.numVerts;
      tu[20] = tm.collisionFilter;
      tu[21] = 0; tu[22] = 0; tu[23] = 0;
      this.stageCopy(encoder, tm.uniformBuf, 0, tf, 96);
    }
  }

  // ── Conditional Indirect Spatial-Hash Refresh Helper ───────────────────

  private encodeConditionalDetect(pass: GPUComputePassEncoder, force: boolean): void {
    const r = this.res!;
    if (r.numSurfFaces === 0 && r.numSurfEdges === 0) return;
    const sp = this.ensureSelfContactBound(r);

    // 1. Set indirect workgroup counts (0 if !force && refreshFlag == 0)
    pass.setPipeline(sp.pIndirectRefresh);
    pass.setBindGroup(0, force ? r.bgIndirectForce! : r.bgIndirectCond!);
    pass.dispatchWorkgroups(1);

    // 2. Zero unified [face | edge] histogram array in 1 dispatch (indirect offset 21*4 = 84)
    pass.setPipeline(sp.pCondZeroU32);
    pass.setBindGroup(0, r.bgUtilZeroHash!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 21 * 4);

    // 3. Centers & workgroup-reduced max extent
    pass.setPipeline(sp.pHashCenters);
    pass.setBindGroup(0, r.bgHashFace!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 6 * 4);
    pass.setBindGroup(0, r.bgHashEdge!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 9 * 4);

    // 4. Keys & histogram + direct cellSize write into offsets[base + hashCells + 1]
    pass.setPipeline(sp.pHashKeys);
    pass.setBindGroup(0, r.bgHashFace!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 6 * 4);
    pass.setBindGroup(0, r.bgHashEdge!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 9 * 4);

    // 5. Adaptive Fused Face+Edge Exclusive Prefix Sum:
    //    - Small tier (<= 2048 prims): 1 dispatch scans BOTH faces & edges!
    //    - Large tier (> 2048 prims):  3 fused dispatches (y=2) instead of 6!
    pass.setBindGroup(0, r.bgScan!);
    if (r.smallScan) {
      pass.setPipeline(sp.pScanSingle2048);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, 15 * 4);
    } else {
      pass.setPipeline(sp.pScanBlocks);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, 15 * 4);

      pass.setPipeline(sp.pScanBlockSums);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, 18 * 4);

      pass.setPipeline(sp.pScanAddOffsets);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, 15 * 4);
    }

    // 6. Scatter primitive order
    pass.setPipeline(sp.pHashScatter);
    pass.setBindGroup(0, r.bgHashFace!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 6 * 4);
    pass.setBindGroup(0, r.bgHashEdge!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 9 * 4);

    // 7. Query VT and EE pairs
    pass.setPipeline(sp.pQueryVt);
    pass.setBindGroup(0, r.bgQueryVt!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);

    pass.setPipeline(sp.pQueryEe);
    pass.setBindGroup(0, r.bgQueryEe!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 9 * 4);

    // 8. Snapshot refPos = candPin
    pass.setPipeline(sp.pCondCopyVec4);
    pass.setBindGroup(0, r.bgUtilCopyRefPos!);
    pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);

    // 9. Compute indirect pair workgroup counts (1 thread; cannot use dispatchWorkgroupsIndirect(indirectArgs)
    // because this shader writes indirectArgs as storage read_write)
    pass.setPipeline(sp.pIndirectFinalizePairs);
    pass.setBindGroup(0, r.bgIndirectCond!);
    pass.dispatchWorkgroups(1);
  }

  private ensureAnalyticSurfaceBound(r: TopologyResources): AnalyticSurfacePipelines {
    if (!this._analyticSurfacePipelines) {
      this._analyticSurfacePipelines = getAnalyticSurfacePipelinesSync(this.device);
    }
    const ap = this._analyticSurfacePipelines;
    if (!r.surfDatCorr) {
      r.surfDatCorr = createStorageBuffer(this.device, 'surfDatCorr', r.numVerts * 16);
      r.allBuffers.push(r.surfDatCorr);
    }
    if (!r.surfColPairs) {
      r.surfColPairs = createStorageBuffer(this.device, 'surfColPairs', (8 + r.surfColCap * 2) * 4);
      r.allBuffers.push(r.surfColPairs);
    }
    if (!r.surfColIndirect) {
      r.surfColIndirect = createStorageBuffer(this.device, 'surfColIndirect', 24, GPUBufferUsage.INDIRECT);
      r.allBuffers.push(r.surfColIndirect);
    }
    if (!r.bgAnalyticSurfaceCull) {
      r.bgAnalyticSurfaceCull = this.device.createBindGroup({
        layout: ap.bglAnalyticSurfaceCull,
        entries: [
          r.uSurfCull, r.candPin, r.proposed, r.surfFaces, r.analyticColliders, r.bodyCull,
          r.surfColPairs, r.surfColIndirect, r.indirectArgs,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
    if (!r.bgAnalyticSurfaceGrad) {
      r.bgAnalyticSurfaceGrad = this.device.createBindGroup({
        layout: ap.pAnalyticSurfaceGrad.getBindGroupLayout(0),
        entries: [
          r.uVertexBase, r.posMass, r.candPin, r.surfFaces, r.vertProps, r.analyticColliders,
          r.bodyCull, r.surfColPairs, r.gradBuf,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
    if (!r.bgDatAnalyticSurfacePredict) {
      r.bgDatAnalyticSurfacePredict = this.device.createBindGroup({
        layout: ap.bglDatAnalyticSurface,
        entries: [
          r.uDatInitPredict, r.candPin, r.dispBuf, r.surfFaces, r.analyticColliders, r.bodyCull,
          r.surfColPairs, r.surfDatCorr, r.proposed,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
    if (!r.bgDatAnalyticSurfaceIter) {
      r.bgDatAnalyticSurfaceIter = this.device.createBindGroup({
        layout: ap.bglDatAnalyticSurface,
        entries: [
          r.uDatInitIter, r.candPin, r.dispBuf, r.surfFaces, r.analyticColliders, r.bodyCull,
          r.surfColPairs, r.surfDatCorr, r.proposed,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
    return ap;
  }

  private encodeDatProject(
    pass: GPUComputePassEncoder,
    writeHistory: boolean,
    useSelfContact: boolean,
    conditionalOnPrevRefresh = false,
    fusedPropose = false,
    refreshAfterCommit = true,
    tetInversionGuard = false,
    analyticSurface = false,
    isPredict = false,
    pinSweepMode: 'none' | 'retry' | 'final' = 'none',
  ): void {
    const r = this.res!;
    const c = this.core;
    const vertWg = Math.ceil(r.numVerts / 64);

    if (fusedPropose) {
      pass.setPipeline(c.pNnProposeDatInit);
      pass.setBindGroup(0, r.bgNnProposeDatInit);
      pass.dispatchWorkgroups(vertWg);
    } else {
      pass.setPipeline(c.pDatInit);
      pass.setBindGroup(0, isPredict ? r.bgDatInitPredict : r.bgDatInitIter);
      if (conditionalOnPrevRefresh) {
        pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);
      } else {
        pass.dispatchWorkgroups(vertWg);
      }
    }

    if (analyticSurface && r.numSurfFaces > 0) {
      const ap = this.ensureAnalyticSurfaceBound(r);
      const surfBg = isPredict ? r.bgDatAnalyticSurfacePredict! : r.bgDatAnalyticSurfaceIter!;
      if (conditionalOnPrevRefresh) {
        pass.setPipeline(ap.pAnalyticSurfaceCullGate);
        pass.setBindGroup(0, r.bgAnalyticSurfaceCull!);
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(ap.pDatAnalyticSurface);
      pass.setBindGroup(0, surfBg);
      pass.dispatchWorkgroupsIndirect(r.surfColIndirect!, conditionalOnPrevRefresh ? 12 : 0);
      pass.setPipeline(ap.pDatAnalyticSurfaceApply);
      pass.setBindGroup(0, surfBg);
      if (conditionalOnPrevRefresh) {
        pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);
      } else {
        pass.dispatchWorkgroups(vertWg);
      }
    }

    if (this.rigid && this.rigid.shapeCount > 0) {
      this.rigid.encodeDatTruncateInPass(
        pass,
        r.candPin,
        r.dispBuf,
        r.fractionsU32,
        r.bodyRanges,
        r.numVerts,
        conditionalOnPrevRefresh ? r.indirectArgs : null,
        12 * 4,
      );
    }

    if (tetInversionGuard && r.numTets > 0 && r.bgDatTet) {
      const tp = this.getTetP();
      pass.setPipeline(tp.pDatTet);
      pass.setBindGroup(0, r.bgDatTet);
      if (conditionalOnPrevRefresh) {
        pass.dispatchWorkgroupsIndirect(r.indirectArgs, 30 * 4);
      } else {
        pass.dispatchWorkgroups(Math.ceil(r.numTets / 64));
      }
    }

    if (useSelfContact && (r.numSurfFaces > 0 || r.numSurfEdges > 0)) {
      const sp = this.ensureSelfContactBound(r);
      if (pinSweepMode !== 'none') {
        const bgVt = pinSweepMode === 'retry' ? r.bgDatPinSweepVtRetry! : r.bgDatPinSweepVtFinal!;
        const bgEe = pinSweepMode === 'retry' ? r.bgDatPinSweepEeRetry! : r.bgDatPinSweepEeFinal!;
        pass.setPipeline(sp.pDatPinSweepVt);
        pass.setBindGroup(0, bgVt);
        pass.dispatchWorkgroupsIndirect(r.indirectArgs, conditionalOnPrevRefresh ? 24 * 4 : 0);

        pass.setPipeline(sp.pDatPinSweepEe);
        pass.setBindGroup(0, bgEe);
        pass.dispatchWorkgroupsIndirect(r.indirectArgs, conditionalOnPrevRefresh ? 27 * 4 : 3 * 4);

        pass.setPipeline(sp.pDatPinSweepApply);
        pass.setBindGroup(0, bgVt);
        if (conditionalOnPrevRefresh) {
          pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);
        } else {
          pass.dispatchWorkgroups(vertWg);
        }
      }
      pass.setPipeline(sp.pDatVt);
      pass.setBindGroup(0, r.bgDatVt!);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, conditionalOnPrevRefresh ? 24 * 4 : 0);

      pass.setPipeline(sp.pDatEe);
      pass.setBindGroup(0, r.bgDatEe!);
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, conditionalOnPrevRefresh ? 27 * 4 : 3 * 4);
    }

    pass.setPipeline(c.pDatCommit);
    pass.setBindGroup(0, writeHistory ? r.bgDatCommitIter : (pinSweepMode === 'retry' ? r.bgDatCommitRetry : r.bgDatCommitInit));
    if (conditionalOnPrevRefresh) {
      pass.dispatchWorkgroupsIndirect(r.indirectArgs, 12 * 4);
    } else {
      pass.dispatchWorkgroups(vertWg);
    }

    if (useSelfContact && refreshAfterCommit) {
      this.encodeConditionalDetect(pass, false);
    }
  }

  /**
   * Encode `substeps` complete implicit Euler NeDO steps + render export into `encoder`
   * inside ONE single GPUComputePassEncoder (zero encoder transitions, zero CPU-GPU sync, zero heap allocs).
   */
  encodeSubsteps(
    encoder: GPUCommandEncoder,
    substeps: number,
    cfg: GpuStepUniforms,
    postBatchStepCount = 0,
    postBatchSimTime = 0,
    exportRender = true,
    clearCullOverflow = true,
    encodeRigidRingReadback = true,
  ): void {
    const r = this.res;
    const rig = this.rigid && this.rigid.bodyCount > 0 ? this.rigid : null;
    if ((!r && !rig) || substeps <= 0) return;
    this.advanceEncodeRetirementGeneration(encoder);

    const rigidIters = cfg.rigidIterations ?? cfg.iterations;
    const totalIters = Math.max(r ? cfg.iterations : 0, rig ? rigidIters : 0);

    if (rig) {
      const ru = this._rigidStepUniforms;
      ru.dt = cfg.dt;
      ru.gravity = cfg.gravity;
      ru.initMode = cfg.initMode;
      ru.frictionEps = cfg.frictionEps;
      ru.bodyContactRadius = cfg.bodyContactRadius;
      ru.bodyContactStiffness = cfg.bodyContactStiffness;
      ru.datGamma = cfg.datGamma;
      ru.sleepSpeedThreshold = cfg.sleepSpeedThreshold ?? 0.01;
      rig.encodeStepUniforms(
        encoder,
        this.boundStageCopy,
        ru,
        cfg.numAnalyticColliders,
        cfg.numNonPlaneColliders,
        r ? r.numVerts : 0,
      );
    }

    if (!r && rig) {
      // Rigid-only fast path inside a single GPUComputePassEncoder
      const collidersBuf = this.standaloneColliders;
      const pass = encoder.beginComputePass({ label: 'nedo-rigid-substeps' });
      for (let s = 0; s < substeps; s++) {
        rig.encodePredictInPass(pass);
        rig.encodeDetectContactsInPass(pass, collidersBuf, cfg.numAnalyticColliders, cfg.numNonPlaneColliders);
        for (let iter = 0; iter < rigidIters; iter++) {
          rig.encodeBaseForcesInPass(pass, collidersBuf, cfg.numPlaneColliders, cfg.numNonPlaneColliders, iter === 0);
          rig.encodeOptimizerIterationInPass(pass, iter === 0);
        }
        rig.encodeFinalizeInPass(pass);
      }
      pass.end();
      if (encodeRigidRingReadback) {
        rig.encodeRingReadbackCopy(encoder, postBatchStepCount, postBatchSimTime);
      }
      return;
    }

    // Deformable-only or coupled deformable + rigid inside ONE single GPUComputePassEncoder
    const res = r!;
    const c = this.core;
    this.encodeStepUniforms(encoder, cfg);

    const vertWg = Math.ceil(res.numVerts / 64);
    const vertWg128 = Math.ceil(res.numVerts / 128);
    const faceWg = Math.ceil(res.numClothFaces / 64);
    const hingeWg = Math.ceil(res.numHinges / 64);
    const tetWg = Math.ceil(res.numTets / 64);
    const groupWg = Math.ceil(res.numGroups / 64);
    const constraintCount = Math.max(cfg.numSprings, cfg.numStitches);
    const constraintWg = Math.ceil(constraintCount / 64);

    const nnVertsPerWg = 32;
    const nnWgTotal = Math.ceil(res.numVerts / nnVertsPerWg);
    const nnWgX = Math.min(nnWgTotal, MAX_WG_X);
    const nnWgY = Math.ceil(nnWgTotal / MAX_WG_X);

    const doSelf = cfg.selfContact && (res.numSurfFaces > 0 || res.numSurfEdges > 0);
    const doAnalyticSurface = cfg.analyticSurfaceContact && res.numSurfFaces > 0 && cfg.numNonPlaneColliders > 0;
    const surfFaceWg = Math.ceil(res.numSurfFaces / 64);
    const exactRefresh = cfg.refreshMode === 'dat-exact';
    const clothP = (res.numClothFaces > 0 || res.numHinges > 0) ? this.getClothP() : null;
    const tetP = res.numTets > 0 ? this.getTetP() : null;
    const selfP = doSelf ? this.ensureSelfContactBound(res) : null;
    const triMeshP = this.triMeshes.length > 0 ? this.getTriMeshP() : null;

    if (exportRender) {
      encoder.clearBuffer(res.diagU32, 0, 12);
    }
    if (clearCullOverflow) {
      encoder.clearBuffer(res.refreshFlag, 8, 4);
    }
    const pass = encoder.beginComputePass({ label: 'nedo-substeps' });
    for (let s = 0; s < substeps; s++) {
      // Predict rigid first so shapeWorld poses match step start if DAT runs during predict
      if (rig) {
        rig.encodePredictInPass(pass);
        rig.encodeDetectContactsInPass(pass, res.analyticColliders, cfg.numAnalyticColliders, cfg.numNonPlaneColliders);
      }

      // Per-body GPU AABB broadphase: collider culling, spatial-hash participation & sleep auto-wake
      if (res.numBodies > 0) {
        this.hasValidBodyAabbs = true;
        pass.setPipeline(c.pReduceBodyAabbs);
        pass.setBindGroup(0, res.bgReduceBodyAabbs);
        pass.dispatchWorkgroups(res.numBodies);

        pass.setPipeline(c.pCullBodyBroadphase);
        pass.setBindGroup(0, res.bgCullBodyBroadphase);
        pass.dispatchWorkgroups(Math.ceil(res.numBodies / 64));

        if (cfg.sleepingEnabled) {
          pass.setPipeline(c.pApplyBroadphaseWake);
          pass.setBindGroup(0, res.bgApplyBroadphaseWake);
          pass.dispatchWorkgroups(vertWg);
        }
      }

      // Predict (+ initial spatial hash snapshot on first step or substep/!dat mode, + predict DAT projection)
      pass.setPipeline(c.pPredict);
      pass.setBindGroup(0, res.bgPredict);
      pass.dispatchWorkgroups(vertWg);

      // Build per-substep `(faceIdx, colliderIdx)` candidate pair list once for all analytic-surface passes
      if (doAnalyticSurface) {
        const ap = this.ensureAnalyticSurfaceBound(res);
        pass.setPipeline(ap.pAnalyticSurfaceCullReset);
        pass.setBindGroup(0, res.bgAnalyticSurfaceCull!);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(ap.pAnalyticSurfaceCull);
        pass.setBindGroup(0, res.bgAnalyticSurfaceCull!);
        pass.dispatchWorkgroups(surfFaceWg);

        pass.setPipeline(ap.pAnalyticSurfaceCullFinalize);
        pass.setBindGroup(0, res.bgAnalyticSurfaceCull!);
        pass.dispatchWorkgroups(1);
      }

      if (doSelf) {
        if (!this.hasInitialSnapshot || !cfg.dat) {
          this.encodeConditionalDetect(pass, true);
          this.hasInitialSnapshot = true;
        } else if (res.numBodies > 1) {
          // Only rebuilds if cull_body_broadphase flagged refreshFlag (newly overlapping or newly woken body)
          this.encodeConditionalDetect(pass, false);
        }
      }
      if (cfg.dat) {
        const predictSweeps = (doSelf && exactRefresh) ? 6 : 1;
        for (let sw = 0; sw < predictSweeps; sw++) {
          const pinSweepMode = doSelf ? (sw < predictSweeps - 1 ? 'retry' : 'final') : 'none';
          this.encodeDatProject(pass, false, doSelf, sw > 0, false, exactRefresh, cfg.tetInversionGuard, doAnalyticSurface, sw === 0, pinSweepMode);
        }
        if (doSelf && !exactRefresh) {
          // Refresh spatial-hash snapshot once per substep AFTER predict + swept collider push,
          // so all solver iterations see fresh post-predict VT/EE pairs at 1 build/substep cost.
          this.encodeConditionalDetect(pass, true);
        }
      }

      // Solver iterations (groupStats & poolBuckets are cleared in-place by pNnScaleHead!)
      for (let iter = 0; iter < totalIters; iter++) {
        const runDef = iter < cfg.iterations;
        const runRig = rig !== null && iter < rigidIters;

        if (runDef) {
          // 1. Base vertex gradient (inertia + gravity + extForce + analytic colliders)
          pass.setPipeline(c.pVertexBase);
          pass.setBindGroup(0, res.bgVertexBase);
          pass.dispatchWorkgroups(vertWg);

          // 1b. Optional surface-triangle analytic SDF contact for non-plane colliders (prevents thin-bar skewering)
          if (doAnalyticSurface && cfg.bodyContactStiffness > 0) {
            const ap = this.ensureAnalyticSurfaceBound(res);
            pass.setPipeline(ap.pAnalyticSurfaceGrad);
            pass.setBindGroup(0, res.bgAnalyticSurfaceGrad!);
            pass.dispatchWorkgroupsIndirect(res.surfColIndirect!, 0);
          }

          // 2. GPU Flat-BVH Triangle Mesh Colliders
          if (triMeshP) {
            for (let t = 0; t < this.triMeshes.length; t++) {
              const tm = this.triMeshes[t];
              if (!tm.enabled || !tm.bindGroup) continue;
              pass.setPipeline(triMeshP.pBvhTriMesh);
              pass.setBindGroup(0, tm.bindGroup);
              pass.dispatchWorkgroups(vertWg);
            }
          }

          // 3. Deterministic Cloth Stretching + Bending (element -> fused static CSR gather)
          if (clothP && res.numClothFaces > 0 && res.numHinges > 0) {
            pass.setPipeline(clothP.pClothStretch);
            pass.setBindGroup(0, res.bgClothStretch!);
            pass.dispatchWorkgroups(faceWg);
            pass.setPipeline(clothP.pClothBend);
            pass.setBindGroup(0, res.bgClothBend!);
            pass.dispatchWorkgroups(hingeWg);
            pass.setPipeline(c.pGatherGradPair);
            pass.setBindGroup(0, res.bgGatherClothPair);
            pass.dispatchWorkgroups(vertWg);
          } else if (clothP) {
            if (res.numClothFaces > 0) {
              pass.setPipeline(clothP.pClothStretch);
              pass.setBindGroup(0, res.bgClothStretch!);
              pass.dispatchWorkgroups(faceWg);
              pass.setPipeline(c.pGatherGrad);
              pass.setBindGroup(0, res.bgGatherFace);
              pass.dispatchWorkgroups(vertWg);
            }
            if (res.numHinges > 0) {
              pass.setPipeline(clothP.pClothBend);
              pass.setBindGroup(0, res.bgClothBend!);
              pass.dispatchWorkgroups(hingeWg);
              pass.setPipeline(c.pGatherGrad);
              pass.setBindGroup(0, res.bgGatherHinge);
              pass.dispatchWorkgroups(vertWg);
            }
          }

          // 4. Deterministic Stable Neo-Hookean Tetrahedra (element -> static CSR gather)
          if (tetP && res.numTets > 0) {
            pass.setPipeline(tetP.pTetSnh);
            pass.setBindGroup(0, res.bgTet!);
            pass.dispatchWorkgroups(tetWg);
            pass.setPipeline(c.pGatherGrad);
            pass.setBindGroup(0, res.bgGatherTet);
            pass.dispatchWorkgroups(vertWg);
          }

          // 5. Springs & stitches
          if (constraintCount > 0) {
            pass.setPipeline(c.pConstraints);
            pass.setBindGroup(0, res.bgConstraints);
            pass.dispatchWorkgroups(constraintWg);
          }

          // 6. Dynamic VT & EE self/inter-body contact & friction (indirect dispatch!)
          if (selfP && cfg.clothContactStiffness > 0) {
            pass.setPipeline(selfP.pContactVt);
            pass.setBindGroup(0, res.bgContactVt!);
            pass.dispatchWorkgroupsIndirect(res.indirectArgs, 0);

            pass.setPipeline(selfP.pContactEe);
            pass.setBindGroup(0, res.bgContactEe!);
            pass.dispatchWorkgroupsIndirect(res.indirectArgs, 3 * 4);
          }
        }

        // 6b. Rigid base forces (inertia + syncShapes + joints + plane/rigid contacts)
        if (runRig) {
          rig!.encodeBaseForcesInPass(
            pass,
            res.analyticColliders,
            cfg.numPlaneColliders,
            cfg.numNonPlaneColliders,
            iter === 0,
          );
        } else if (rig && runDef && iter === rigidIters) {
          // Refresh shapeWorld once after the final rigid optimizer iteration so remaining
          // deformable iterations see the final rigid poses (matching CpuReferenceBackend).
          rig.encodeSyncShapesInPass(pass);
        }

        // 6c. Two-way deformable <-> rigid coupling (contacts + particle-body attachments)
        if (rig && (runDef || runRig)) {
          rig.encodeDeformableCouplingInPass(
            pass,
            res.posMass,
            res.candPin,
            res.vertProps,
            res.gradBuf,
            res.bodyRanges,
            res.numVerts,
          );
        }

        // 7a. NeDO Deformable GNN Forward + DAT / Commit
        if (runDef) {
          if (res.maxGroupSpan <= 16384) {
            pass.setPipeline(c.pNnReducePerGroup);
            pass.setBindGroup(0, res.bgNnReduce);
            pass.dispatchWorkgroups(res.numGroups);
          } else {
            pass.setPipeline(c.pNnReducePeak);
            pass.setBindGroup(0, res.bgNnReduce);
            pass.dispatchWorkgroups(vertWg128);

            pass.setPipeline(c.pNnReduceSq);
            pass.setBindGroup(0, res.bgNnReduce);
            pass.dispatchWorkgroups(vertWg128);

            pass.setPipeline(c.pNnReduceFinalize);
            pass.setBindGroup(0, res.bgNnReduce);
            pass.dispatchWorkgroups(groupWg);
          }

          pass.setPipeline(c.pNnEncode);
          pass.setBindGroup(0, res.bgNnEncode);
          pass.dispatchWorkgroups(nnWgX, nnWgY);

          pass.setPipeline(c.pNnUpdate);
          pass.setBindGroup(0, res.bgNnUpdate);
          pass.dispatchWorkgroups(nnWgX, nnWgY);

          pass.setPipeline(c.pNnScaleHead);
          pass.setBindGroup(0, res.bgNnFinish);
          pass.dispatchWorkgroups(res.numGroups);

          if (cfg.dat) {
            this.encodeDatProject(pass, true, doSelf, false, true, exactRefresh, cfg.tetInversionGuard, doAnalyticSurface);
          } else {
            pass.setPipeline(c.pNnProposeCommitNoDat);
            pass.setBindGroup(0, res.bgNnProposeCommitNoDat);
            pass.dispatchWorkgroups(vertWg);
          }
        }

        // 7b. NeDORigid GNN Forward + Pose Update + History Commit
        if (runRig) {
          rig!.encodeOptimizerIterationInPass(pass, iter === 0);
        }
      }

      // Finalize substep (evaluate post-solve rigid -> sleeping-deformable wakes BEFORE finalize overwrites posePrev!)
      pass.setPipeline(c.pFinalize);
      pass.setBindGroup(0, res.bgPredict);
      pass.dispatchWorkgroups(vertWg);
      if (rig) {
        if (cfg.sleepingEnabled && res.numVerts > 0 && (rig.shapeCount > 0 || rig.attachmentCount > 0)) {
          rig.encodeWakeDeformablesInPass(pass, res.candPin, res.vertProps, res.bodyRanges, res.wakeSticky, res.numVerts);
        }
        rig.encodeFinalizeInPass(pass);
      }
    }

    if (exportRender) {
      this.encodeRenderExportInPass(pass, false);
    }
    pass.end();
    if (rig && encodeRigidRingReadback) {
      rig.encodeRingReadbackCopy(encoder, postBatchStepCount, postBatchSimTime);
    }
  }

  private encodeRenderExportInPass(pass: GPUComputePassEncoder, forceAll = false): void {
    const r = this.res!;
    const c = this.core;
    const vertWg = Math.ceil(r.numVerts / 64);
    const primWg = Math.ceil(Math.max(r.numSurfFaces, r.numTets) / 64);
    const bg = forceAll ? r.bgExportForce : r.bgExport;

    pass.setPipeline(c.pExportPack);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(vertWg);

    if (primWg > 0) {
      pass.setPipeline(c.pExportNormals);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(primWg);
    }

    pass.setPipeline(c.pExportNormalize);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(vertWg);
  }

  encodeRenderExport(encoder: GPUCommandEncoder, forceAll = true): void {
    if (!this.res) return;
    encoder.clearBuffer(this.res.diagU32, 0, 12);
    const pass = encoder.beginComputePass({ label: 'nedo-render-export' });
    this.encodeRenderExportInPass(pass, forceAll);
    pass.end();
  }

  /**
   * Non-blocking single-in-flight copy of GPU per-body tight world AABBs (`bodyAabbs`, 32 B/body).
   * Call `finishBodyAabbsPollAsync()` right after submitting `encoder`.
   */
  encodeBodyAabbsCopyIfIdle(
    encoder: GPUCommandEncoder,
  ): { numBodies: number; bodyIds: number[]; topologyEpoch: number } | null {
    if (
      this.disposed ||
      this.bodyAabbsPollInFlight ||
      !this.hasValidBodyAabbs ||
      !this.res ||
      this.res.numBodies <= 0
    ) {
      return null;
    }
    const r = this.res;
    const totalBytes = r.numBodies * 32;
    const needed = alignBufferSize(totalBytes);
    if (!this.bodyAabbsStagingBuf || this.bodyAabbsStagingSize < needed) {
      if (this.bodyAabbsStagingBuf) this.bodyAabbsStagingBuf.destroy();
      this.bodyAabbsStagingSize = Math.max(needed, this.bodyAabbsStagingSize * 2);
      this.bodyAabbsStagingBuf = this.device.createBuffer({
        label: 'nedo-body-aabbs-staging',
        size: this.bodyAabbsStagingSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    this.bodyAabbsPollInFlight = true;
    encoder.copyBufferToBuffer(r.bodyAabbs, 0, this.bodyAabbsStagingBuf, 0, totalBytes);
    this.bodyAabbsMetaScratch.numBodies = r.numBodies;
    this.bodyAabbsMetaScratch.bodyIds = r.bodyIds;
    this.bodyAabbsMetaScratch.topologyEpoch = this.topologyEpoch;
    return this.bodyAabbsMetaScratch;
  }

  finishBodyAabbsPollAsync(
    meta: { numBodies: number; bodyIds: number[]; topologyEpoch: number },
    onResult: (bodyIds: number[], aabbs: Float32Array, validMask: Uint8Array, numBodies: number) => void,
  ): void {
    const staging = this.bodyAabbsStagingBuf;
    if (!staging) {
      this.bodyAabbsPollInFlight = false;
      return;
    }
    const numBodies = meta.numBodies;
    const bodyIds = meta.bodyIds;
    const pollTopoEpoch = meta.topologyEpoch;
    const totalBytes = numBodies * 32;
    staging
      .mapAsync(GPUMapMode.READ, 0, totalBytes)
      .then(() => {
        if (this.disposed) {
          staging.unmap();
          staging.destroy();
          this.bodyAabbsStagingBuf = null;
          this.bodyAabbsPollInFlight = false;
          return;
        }
        if (this.topologyEpoch !== pollTopoEpoch) {
          staging.unmap();
          this.bodyAabbsPollInFlight = false;
          return;
        }
        const raw = staging.getMappedRange(0, totalBytes);
        const f32 = new Float32Array(raw);
        const u32 = new Uint32Array(raw);
        if (this.bodyAabbsOutScratch.length < numBodies * 6) {
          this.bodyAabbsOutScratch = new Float32Array(Math.max(numBodies * 6, 64 * 6));
        }
        if (this.bodyAabbsValidScratch.length < numBodies) {
          this.bodyAabbsValidScratch = new Uint8Array(Math.max(numBodies, 64));
        }
        const out = this.bodyAabbsOutScratch;
        const valid = this.bodyAabbsValidScratch;
        for (let b = 0; b < numBodies; b++) {
          const s = b * 8;
          const d = b * 6;
          const bMeta = u32[s + 3];
          valid[b] = (bMeta & 1) === 0 ? 1 : 0; // META_DISABLED == 1
          out[d] = f32[s];
          out[d + 1] = f32[s + 1];
          out[d + 2] = f32[s + 2];
          out[d + 3] = f32[s + 4];
          out[d + 4] = f32[s + 5];
          out[d + 5] = f32[s + 6];
        }
        staging.unmap();
        this.bodyAabbsPollInFlight = false;
        onResult(bodyIds, out, valid, numBodies);
      })
      .catch(() => {
        this.bodyAabbsPollInFlight = false;
      });
  }

  // ── Async Readbacks (Persistent Staging Buffer Reuse) ───────────────────

  async readPackedBufferRange(
    src: GPUBuffer,
    byteOffset: number,
    byteLength: number,
    out?: Float32Array,
  ): Promise<Float32Array> {
    if (byteLength <= 0) return out ?? new Float32Array(0);
    const dev = this.device;
    const needed = alignBufferSize(byteLength);

    let staging: GPUBuffer;
    let isTemp = false;
    if (!this.readbackStagingBusy && !this.disposed) {
      if (!this.readbackStagingBuf || this.readbackStagingSize < needed) {
        if (this.readbackStagingBuf) this.readbackStagingBuf.destroy();
        this.readbackStagingSize = Math.max(needed, this.readbackStagingSize * 2);
        this.readbackStagingBuf = dev.createBuffer({
          label: 'nedo-readback-staging',
          size: this.readbackStagingSize,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
      staging = this.readbackStagingBuf;
      this.readbackStagingBusy = true;
    } else {
      isTemp = true;
      staging = dev.createBuffer({
        label: 'nedo-readback-tmp',
        size: needed,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    try {
      const enc = dev.createCommandEncoder({ label: 'nedo-readback' });
      enc.copyBufferToBuffer(src, byteOffset, staging, 0, byteLength);
      dev.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ, 0, byteLength);
      const mapped = new Float32Array(staging.getMappedRange(0, byteLength));
      const result = out && out.length >= byteLength / 4 ? out : new Float32Array(byteLength / 4);
      result.set(mapped);
      staging.unmap();
      return result;
    } finally {
      if (isTemp) {
        staging.destroy();
      } else {
        this.readbackStagingBusy = false;
        if (this.disposed) {
          staging.destroy();
          this.readbackStagingBuf = null;
        }
      }
    }
  }

  async readBodyPositions(vertOffset: number, vertCount: number, out?: Float32Array): Promise<Float32Array> {
    if (!this.res) return out ?? new Float32Array(0);
    return this.readPackedBufferRange(this.res.packedPos, vertOffset * 12, vertCount * 12, out);
  }

  async readBodyPositionsFromPosMass(
    vertOffset: number,
    vertCount: number,
    out?: Float32Array,
  ): Promise<Float32Array> {
    if (!this.res) return out ?? new Float32Array(0);
    const vec4s = await this.readPackedBufferRange(this.res.posMass, vertOffset * 16, vertCount * 16);
    const result = out && out.length >= vertCount * 3 ? out : new Float32Array(vertCount * 3);
    for (let i = 0; i < vertCount; i++) {
      result[i * 3] = vec4s[i * 4];
      result[i * 3 + 1] = vec4s[i * 4 + 1];
      result[i * 3 + 2] = vec4s[i * 4 + 2];
    }
    return result;
  }

  async readBodyVelocities(vertOffset: number, vertCount: number, out?: Float32Array): Promise<Float32Array> {
    if (!this.res) return out ?? new Float32Array(0);
    const vec4s = await this.readPackedBufferRange(this.res.velCurr, vertOffset * 16, vertCount * 16);
    const result = out && out.length >= vertCount * 3 ? out : new Float32Array(vertCount * 3);
    for (let i = 0; i < vertCount; i++) {
      result[i * 3] = vec4s[i * 4];
      result[i * 3 + 1] = vec4s[i * 4 + 1];
      result[i * 3 + 2] = vec4s[i * 4 + 2];
    }
    return result;
  }

  private ensureTelemetryBound(r: TopologyResources): TelemetryPipelines {
    const tp = this.getTelemetryP();
    if (!r.bgTelemetry) {
      r.bgTelemetry = this.device.createBindGroup({
        layout: tp.pBodyTelemetry.getBindGroupLayout(0),
        entries: [
          r.uTelemetry, r.bodyRanges, r.posMass, r.velCurr, r.vertProps, r.analyticColliders, r.telemetryOut, r.wakeSticky, r.candPin,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
    return tp;
  }

  private encodeTelemetryPass(
    encoder: GPUCommandEncoder,
    numColliders: number,
    bodyContactRadius: number,
    bodyContactStiffness: number,
  ): void {
    const r = this.res;
    if (!r || r.numBodies <= 0) return;
    const tp = this.ensureTelemetryBound(r);
    const u = this._u32Scratch;
    const f = this._f32Scratch;
    u[0] = r.numBodies;
    u[1] = numColliders;
    f[2] = bodyContactRadius;
    f[3] = bodyContactStiffness;
    this.stageCopy(encoder, r.uTelemetry, 0, u, 16);
    const pass = encoder.beginComputePass({ label: 'nedo-body-telemetry' });
    pass.setPipeline(tp.pBodyTelemetry);
    pass.setBindGroup(0, r.bgTelemetry!);
    pass.dispatchWorkgroups(r.numBodies);
    pass.end();
  }

  /**
   * Compact GPU per-body telemetry reduction (~80 bytes/body) using persistent staging buffer reuse.
   */
  async readBodyTelemetry(
    numColliders: number,
    bodyContactRadius: number,
    bodyContactStiffness: number,
  ): Promise<BodyTelemetry[]> {
    if (!this.res || this.res.numBodies <= 0) return [];
    const r = this.res;
    const dev = this.device;
    const numBodies = r.numBodies;
    const bodyIds = r.bodyIds;
    const totalBytes = numBodies * 80;
    const needed = alignBufferSize(totalBytes);

    let staging: GPUBuffer;
    let isTemp = false;
    if (!this.telemetryStagingBusy && !this.disposed) {
      if (!this.telemetryStagingBuf || this.telemetryStagingSize < needed) {
        if (this.telemetryStagingBuf) this.telemetryStagingBuf.destroy();
        this.telemetryStagingSize = Math.max(needed, this.telemetryStagingSize * 2);
        this.telemetryStagingBuf = dev.createBuffer({
          label: 'nedo-telemetry-staging',
          size: this.telemetryStagingSize,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
      staging = this.telemetryStagingBuf;
      this.telemetryStagingBusy = true;
    } else {
      isTemp = true;
      staging = dev.createBuffer({
        label: 'nedo-telemetry-tmp',
        size: needed,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    try {
      const enc = dev.createCommandEncoder({ label: 'nedo-telemetry-read' });
      this.encodeTelemetryPass(enc, numColliders, bodyContactRadius, bodyContactStiffness);
      enc.copyBufferToBuffer(r.telemetryOut, 0, staging, 0, totalBytes);
      dev.queue.submit([enc.finish()]);

      await staging.mapAsync(GPUMapMode.READ, 0, totalBytes);
      const f32 = new Float32Array(staging.getMappedRange(0, totalBytes));
      const out: BodyTelemetry[] = [];
      for (let b = 0; b < numBodies; b++) {
        const o = b * 20;
        out.push({
          bodyId: bodyIds[b],
          centerOfMass: [f32[o], f32[o + 1], f32[o + 2]],
          totalMass: f32[o + 3],
          meanVelocity: [f32[o + 4], f32[o + 5], f32[o + 6]],
          kineticEnergy: f32[o + 7],
          aabbMin: [f32[o + 8], f32[o + 9], f32[o + 10]],
          maxSpeed: f32[o + 11],
          aabbMax: [f32[o + 12], f32[o + 13], f32[o + 14]],
          totalContactLoad: f32[o + 15],
          contactVertexCount: Math.round(f32[o + 16]),
          groundedMassFraction: f32[o + 17],
        });
      }
      staging.unmap();
      return out;
    } finally {
      if (isTemp) {
        staging.destroy();
      } else {
        this.telemetryStagingBusy = false;
        if (this.disposed) {
          staging.destroy();
          this.telemetryStagingBuf = null;
        }
      }
    }
  }

  /**
   * Non-blocking single-in-flight poll of per-body max speeds for optional automatic sleeping.
   * Never stalls the main thread.
   */
  pollBodyMaxSpeedsAsync(onResult: (maxSpeeds: Float32Array, wokeFlags: Uint8Array) => void): boolean {
    if (this.disposed || this.sleepPollInFlight || !this.res || this.res.numBodies <= 0) return false;
    const r = this.res;
    const dev = this.device;
    const numBodies = r.numBodies;
    const totalBytes = numBodies * 80;
    const needed = alignBufferSize(totalBytes);
    if (!this.sleepPollBuf || this.sleepPollSize < needed) {
      if (this.sleepPollBuf) this.sleepPollBuf.destroy();
      this.sleepPollSize = Math.max(needed, this.sleepPollSize * 2);
      this.sleepPollBuf = dev.createBuffer({
        label: 'nedo-sleep-poll',
        size: this.sleepPollSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    const staging = this.sleepPollBuf;
    const pollTopoEpoch = this.topologyEpoch;
    this.sleepPollInFlight = true;

    const enc = dev.createCommandEncoder({ label: 'nedo-sleep-poll' });
    this.encodeTelemetryPass(enc, 0, 0, -1.0);
    enc.copyBufferToBuffer(r.telemetryOut, 0, staging, 0, totalBytes);
    dev.queue.submit([enc.finish()]);

    staging
      .mapAsync(GPUMapMode.READ, 0, totalBytes)
      .then(() => {
        if (this.disposed) {
          staging.unmap();
          staging.destroy();
          this.sleepPollBuf = null;
          this.sleepPollInFlight = false;
          return;
        }
        if (this.topologyEpoch !== pollTopoEpoch) {
          staging.unmap();
          this.sleepPollInFlight = false;
          return;
        }
        const f32 = new Float32Array(staging.getMappedRange(0, totalBytes));
        if (this.sleepSpeedsScratch.length < numBodies) {
          this.sleepSpeedsScratch = new Float32Array(Math.max(numBodies, 64));
          this.sleepWokeScratch = new Uint8Array(Math.max(numBodies, 64));
        }
        const speeds = this.sleepSpeedsScratch.subarray(0, numBodies);
        const wokeFlags = this.sleepWokeScratch.subarray(0, numBodies);
        for (let b = 0; b < numBodies; b++) {
          speeds[b] = f32[b * 20 + 11];
          wokeFlags[b] = f32[b * 20 + 18] > 0.5 ? 1 : 0;
        }
        staging.unmap();
        this.sleepPollInFlight = false;
        onResult(speeds, wokeFlags);
      })
      .catch(() => {
        this.sleepPollInFlight = false;
      });
    return true;
  }

  async readDiagnostics(): Promise<GpuDiagnosticsData> {
    if (!this.res) {
      return {
        activeVtPairs: 0,
        activeEePairs: 0,
        vtOverflow: 0,
        eeOverflow: 0,
        vtCapacity: 0,
        eeCapacity: 0,
        colliderCullOverflow: 0,
        invertedTetCount: 0,
        maxSpeed: 0,
        groupGradRms: [],
        groupLogScale: [],
        nanDetected: false,
      };
    }
    const r = this.res;
    const dev = this.device;
    const gsBytes = r.numGroups * 16;
    const totalBytes = 16 + 16 + 16 + gsBytes; // counters(16) + diagU32(16) + refreshFlag(16) + groupState(G*16)
    const needed = alignBufferSize(totalBytes);

    let staging: GPUBuffer;
    let isTemp = false;
    if (!this.diagStagingBusy && !this.disposed) {
      if (!this.diagStagingBuf || this.diagStagingSize < needed) {
        if (this.diagStagingBuf) this.diagStagingBuf.destroy();
        this.diagStagingSize = Math.max(needed, this.diagStagingSize * 2);
        this.diagStagingBuf = dev.createBuffer({
          label: 'nedo-diag-staging',
          size: this.diagStagingSize,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
      staging = this.diagStagingBuf;
      this.diagStagingBusy = true;
    } else {
      isTemp = true;
      staging = dev.createBuffer({
        label: 'nedo-diag-readback',
        size: needed,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    try {
      const enc = dev.createCommandEncoder({ label: 'nedo-diag-copy' });
      enc.copyBufferToBuffer(r.counters, 0, staging, 0, 16);
      enc.copyBufferToBuffer(r.diagU32, 0, staging, 16, 16);
      enc.copyBufferToBuffer(r.refreshFlag, 0, staging, 32, 16);
      enc.copyBufferToBuffer(r.groupState, 0, staging, 48, gsBytes);
      dev.queue.submit([enc.finish()]);

      await staging.mapAsync(GPUMapMode.READ, 0, totalBytes);
      const raw = staging.getMappedRange(0, totalBytes);
      const u32 = new Uint32Array(raw);
      const f32 = new Float32Array(raw);

      const activeVtPairs = Math.min(u32[0], r.vtCap);
      const activeEePairs = Math.min(u32[1], r.eeCap);
      const vtOverflow = u32[2];
      const eeOverflow = u32[3];
      const invertedTetCount = u32[4];
      const maxSpeed = f32[5];
      const nanDetected = u32[6] !== 0;
      const colliderCullOverflow = u32[10];

      const groupGradRms: number[] = [];
      const groupLogScale: [number, number, number][] = [];
      for (let g = 0; g < r.numGroups; g++) {
        const base = 12 + g * 4;
        groupLogScale.push([f32[base], f32[base + 1], f32[base + 2]]);
        groupGradRms.push(f32[base + 3]);
      }

      staging.unmap();

      return {
        activeVtPairs,
        activeEePairs,
        vtOverflow,
        eeOverflow,
        vtCapacity: r.vtCap,
        eeCapacity: r.eeCap,
        colliderCullOverflow,
        invertedTetCount,
        maxSpeed,
        groupGradRms,
        groupLogScale,
        nanDetected,
      };
    } finally {
      if (isTemp) {
        staging.destroy();
      } else {
        this.diagStagingBusy = false;
        if (this.disposed) {
          staging.destroy();
          this.diagStagingBuf = null;
        }
      }
    }
  }

  /** Tear down deformable GPU topology cleanly (e.g., when the last deformable body is removed). */
  clearTopology(): void {
    if (!this.res) return;
    const oldRes = this.res;
    this.res = null;
    this.hasInitialSnapshot = false;
    this.hasValidBodyAabbs = false;
    this.topologyEpoch = (this.topologyEpoch + 1) >>> 0;
    for (const b of oldRes.allBuffers) {
      this.retiredBuffers.push(b);
    }
    if (this.retiredBuffers.length > 0) {
      const batch = this.retiredBuffers;
      this.retiredBuffers = [];
      void this.device.queue.onSubmittedWorkDone().then(() => {
        for (const b of batch) b.destroy();
      });
    }
  }

  private destroyTopology(): void {
    if (!this.res) return;
    for (const b of this.res.allBuffers) {
      b.destroy();
    }
    this.res = null;
    this.hasInitialSnapshot = false;
    this.hasValidBodyAabbs = false;
    this.topologyEpoch = (this.topologyEpoch + 1) >>> 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.destroyTopology();
    if (this.rigid) {
      this.rigid.dispose();
      this.rigid = null;
    }
    if (this.standaloneColliders) {
      this.standaloneColliders.destroy();
      this.standaloneColliders = null;
    }
    for (const b of this.encodeRetiredPrev) {
      b.destroy();
    }
    this.encodeRetiredPrev = [];
    for (const b of this.encodeRetiredCurr) {
      b.destroy();
    }
    this.encodeRetiredCurr = [];
    this.lastEncodeRetiredEncoder = null;
    for (const b of this.retiredBuffers) {
      b.destroy();
    }
    this.retiredBuffers = [];
    this.uploadArena.destroy();
    this.overflowStagingBuf.destroy();
    if (this.readbackStagingBuf && !this.readbackStagingBusy) {
      this.readbackStagingBuf.destroy();
    }
    this.readbackStagingBuf = null;
    if (this.diagStagingBuf && !this.diagStagingBusy) {
      this.diagStagingBuf.destroy();
    }
    this.diagStagingBuf = null;
    if (this.telemetryStagingBuf && !this.telemetryStagingBusy) {
      this.telemetryStagingBuf.destroy();
    }
    this.telemetryStagingBuf = null;
    if (this.sleepPollBuf && !this.sleepPollInFlight) {
      this.sleepPollBuf.destroy();
    }
    this.sleepPollBuf = null;
    if (this.bodyAabbsStagingBuf && !this.bodyAabbsPollInFlight) {
      this.bodyAabbsStagingBuf.destroy();
    }
    this.bodyAabbsStagingBuf = null;
    for (const tm of this.triMeshes) {
      tm.nodesBuf.destroy();
      tm.vertsBuf.destroy();
      tm.trisBuf.destroy();
      tm.uniformBuf.destroy();
    }
    this.triMeshes = [];
    if (this.weightsBuf !== this.weightsFp32Buf) {
      this.weightsBuf.destroy();
    }
    this.weightsFp32Buf.destroy();
  }
}

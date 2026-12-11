/**
 * Self-contained WebGPU compute pipeline for NeDORigid (rigid bodies, articulations,
 * 6-pair rigid–rigid & rigid–analytic contact manifolds, two-way deformable coupling,
 * and particle-body attachments).
 *
 * - Strictly <= 8 storage buffers per compute stage
 * - FP32 baseline and optional shader-f16 (K-blocked vec4<f16>) NN kernels + single-workgroup fusions
 * - Zero-stall single GPUCommandEncoder encoding with indirect rigid-contact dispatches
 * - Triple-buffered non-blocking MAP_READ staging ring for synchronous zero-alloc transform sync
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers (upstream algorithms)
 * SPDX-License-Identifier: Apache-2.0
 */

import type { ParsedNedoWeights } from '../weights.ts';
import {
  alignBufferSize,
  createStorageBuffer,
  createStorageBufferWithData,
  packRigidWeightsForGpu,
  packRigidWeightsForGpuF16,
} from './deviceUtils.ts';
import { buildMeshGraphCSR } from '../mesh/topology.ts';
import { getRigidPipelinesSync, type RigidPipelines } from './pipelineCache.ts';

export interface RigidBodyMigration {
  oldIndex: number;
  newIndex: number;
  migratePos: boolean;
  migrateRot: boolean;
  migrateLinVel: boolean;
  migrateAngVel: boolean;
  migrateHistory: boolean;
}

export interface RigidJointMigration {
  oldIndex: number;
  newIndex: number;
}

export interface PackedRigidWorldData {
  numBodies: number;
  numObjects: number;
  numGroups: number;
  numJoints: number;
  numShapes: number;
  numAttachments: number;
  bodyPose: Float32Array;       // [B * 8]  (pos.xyz,0, quat.xyzw)
  bodyPoseRest: Float32Array;   // [B * 8]
  bodyVel: Float32Array;        // [B * 8]  (linVel.xyz, adaptScale, angVel.xyz, angDamp)
  bodyExtWrench: Float32Array;  // [B * 8]  (extF.xyz,0, extT.xyz,0)
  bodyMassProps: Float32Array;  // [B * 28] (7 vec4s/body)
  objFreeCount: Float32Array;   // [O]
  groupInvSize: Float32Array;   // [G]
  jointEdges: Uint32Array;      // [E * 2] undirected enabled non-free body-body joint pairs
  excludedBodyEdges?: Uint32Array; // [E_ex * 2] undirected body pairs excluded from rigid-rigid contact
  jointMeta: Float32Array;      // [J * 32] (8 vec4s/joint)
  jointControl: Float32Array;   // [J * 4]  (targetQ, targetQd, anglePrev, 0)
  rigidShapes: Float32Array;    // [S * 16] (4 vec4s/shape)
  attachments: Float32Array;    // [A * 8]  (2 vec4s/attachment)
  historyAtStepStart: 'carry' | 'clear' | 'keep_scale' | 'reset_scale';
  rigidContactEnabled?: boolean;
  contactDetectionMargin?: number;
  contactCapacity?: number;
}

export interface RigidGpuStepUniforms {
  dt: number;
  gravity: readonly [number, number, number];
  initMode: 0 | 1 | 2;
  frictionEps: number;
  bodyContactRadius: number;
  bodyContactStiffness: number;
  datGamma: number;
  sleepSpeedThreshold: number;
}

export type RigidStageCopyFn = (
  encoder: GPUCommandEncoder,
  dst: GPUBuffer,
  dstOffset: number,
  src: ArrayBufferView,
  byteLength?: number,
) => void;

const RING_SLOTS = 3;

interface RigidTopologyResources {
  numBodies: number;
  numObjects: number;
  numGroups: number;
  numJoints: number;
  numShapes: number;
  numAttachments: number;
  historyAtStepStart: 'carry' | 'clear' | 'keep_scale' | 'reset_scale';
  rigidContactEnabled: boolean;
  hadRigidPairSources: boolean;
  contactDetectionMargin: number;
  pairCap: number;
  contactCap: number;
  // Body & force buffers
  bodyPose: GPUBuffer;
  bodyPosePrev: GPUBuffer;
  bodyPoseRest: GPUBuffer;
  bodyInertiaPose: GPUBuffer;
  bodyVel: GPUBuffer;
  bodyExtWrench: GPUBuffer;
  bodyMassProps: GPUBuffer;
  bodyForceTorque: GPUBuffer;
  bodyReadback: GPUBuffer;
  // Joints, shapes, attachments
  jointMeta: GPUBuffer;
  jointControl: GPUBuffer;
  rigidShapes: GPUBuffer;
  shapeWorld: GPUBuffer;
  attachments: GPUBuffer;
  // NeDORigid NN & history buffers
  histRot: GPUBuffer;
  histData: GPUBuffer;
  gradBody: GPUBuffer;
  features: GPUBuffer;
  h0V: GPUBuffer;
  dirProp: GPUBuffer;
  objMeta: GPUBuffer;
  objStats: GPUBuffer;
  groupState: GPUBuffer;
  poolAtomic: GPUBuffer;
  graphRowPtr: GPUBuffer;
  graphColIdx: GPUBuffer;
  // Rigid-rigid & rigid-analytic contact buffers
  excludedRowPtr: GPUBuffer;
  excludedColIdx: GPUBuffer;
  candidatePairs: GPUBuffer;
  rigidContacts: GPUBuffer;
  rigidContactMeta: GPUBuffer;
  rigidIndirectArgs: GPUBuffer;
  // Staging ring (non-blocking transform readback)
  ringBufs: GPUBuffer[];
  ringState: Uint8Array; // 0=idle, 1=copied/pendingMap, 2=mapping
  ringStepCount: Float64Array;
  ringSimTime: Float64Array;
  ringCopySlot: number;
  latestStates: Float32Array; // [B * 16]: pos(4), quat(4), linVel(4), angVel(4)
  latestSeq: number;
  latestStepCount: number;
  latestSimTime: number;
  // Cached static bind groups
  bgPredict: GPUBindGroup;
  bgJointAngles: GPUBindGroup;
  bgInertiaForce: GPUBindGroup;
  bgJointForces: GPUBindGroup;
  bgSyncShapes: GPUBindGroup;
  bgStepStart: GPUBindGroup;
  bgTransportGrad: GPUBindGroup;
  bgAccumSq: GPUBindGroup;
  bgBuildFeatures: GPUBindGroup;
  bgPreSingleWg: GPUBindGroup;
  bgNnEncode: GPUBindGroup;
  bgNnUpdate: GPUBindGroup;
  bgNnScale: GPUBindGroup;
  bgApplyCheck: GPUBindGroup;
  bgCommitHistory: GPUBindGroup;
  bgApplyCommitSingleWg: GPUBindGroup;
  bgFinalize: GPUBindGroup;
  // Cached dynamic-partner bind groups
  bgPlaneContacts: GPUBindGroup | null;
  bgPlaneCollidersRef: GPUBuffer | null;
  bgBroadphase: GPUBindGroup | null;
  bgNarrowphase: GPUBindGroup | null;
  bgNarrowphaseFinalize: GPUBindGroup | null;
  bgContactsEval: GPUBindGroup | null;
  bgRigidContactCollidersRef: GPUBuffer | null;
  bgCoupling: GPUBindGroup | null;
  bgCouplingGradRef: GPUBuffer | null;
  bgCouplingBodyRangesRef: GPUBuffer | null;
  bgAttachments: GPUBindGroup | null;
  bgAttachmentsGradRef: GPUBuffer | null;
  bgDatTruncate: GPUBindGroup | null;
  bgDatRef: GPUBuffer | null;
  bgDatBodyRangesRef: GPUBuffer | null;
  bgWakeShapes: GPUBindGroup | null;
  bgWakeShapesCandRef: GPUBuffer | null;
  bgWakeShapesBodyRangesRef: GPUBuffer | null;
  bgWakeShapesStickyRef: GPUBuffer | null;
  bgWakeAttachments: GPUBindGroup | null;
  bgWakeAttachmentsCandRef: GPUBuffer | null;
  bgWakeAttachmentsStickyRef: GPUBuffer | null;
}

export class RigidGpuPipeline {
  private readonly device: GPUDevice;
  private readonly weights: ParsedNedoWeights;
  private readonly pipes: RigidPipelines;
  private readonly weightsBuf: GPUBuffer;

  // Reusable uniform buffers + typed CPU views (zero per-frame allocations)
  private readonly uPredict: GPUBuffer;
  private readonly uJointAngles: GPUBuffer;
  private readonly uForces: GPUBuffer;
  private readonly uJoints: GPUBuffer;
  private readonly uSyncShapes: GPUBuffer;
  private readonly uPlaneContacts: GPUBuffer;
  private readonly uBroadphase: GPUBuffer;
  private readonly uNarrowphase: GPUBuffer;
  private readonly uContactsEval: GPUBuffer;
  private readonly uCoupling: GPUBuffer;
  private readonly uAttachments: GPUBuffer;
  private readonly uDatTruncate: GPUBuffer;
  private readonly uWake: GPUBuffer;
  private readonly uStepStart: GPUBuffer;
  private readonly uPre: GPUBuffer;
  private readonly uNn: GPUBuffer;
  private readonly uApply: GPUBuffer;
  private readonly uFinalize: GPUBuffer;
  private readonly dummyColliderBuf: GPUBuffer;
  private readonly overflowStagingBuf: GPUBuffer;
  private overflowPollInFlight = false;
  private retiredBuffers: GPUBuffer[] = [];

  private uniformsDirty = true;
  private lastDt = Number.NaN;
  private lastGx = Number.NaN;
  private lastGy = Number.NaN;
  private lastGz = Number.NaN;
  private lastInitMode = -1;
  private lastFricEps = Number.NaN;
  private lastBodyCR = Number.NaN;
  private lastBodyCS = Number.NaN;
  private lastDatGamma = Number.NaN;
  private lastSleepSpeedThresh = Number.NaN;
  private lastNumColliders = -1;
  private lastNumVerts = -1;
  private lastPairCap = -1;
  private lastContactCap = -1;

  private readonly f32Tmp8 = new Float32Array(8);
  private readonly u32Tmp8 = new Uint32Array(this.f32Tmp8.buffer);
  private readonly f32Tmp4 = new Float32Array(4);
  private readonly u32Tmp4 = new Uint32Array(this.f32Tmp4.buffer);
  private readonly f32Zero36 = new Float32Array(36);
  private readonly u32Zero2 = new Uint32Array(2);

  private topo: RigidTopologyResources | null = null;
  private disposed = false;

  constructor(device: GPUDevice, weights: ParsedNedoWeights, precision: 'fp32' | 'f16' = 'fp32') {
    this.device = device;
    this.weights = weights;
    this.pipes = getRigidPipelinesSync(device, precision);

    this.weightsBuf =
      precision === 'f16'
        ? createStorageBufferWithData(device, 'nedo-rigid-weights-f16', packRigidWeightsForGpuF16(weights.fp32))
        : createStorageBufferWithData(device, 'nedo-rigid-weights-fp32', packRigidWeightsForGpu(weights.fp32));

    const mkUniform = (bytes: number, label: string) =>
      device.createBuffer({
        label,
        size: alignBufferSize(bytes),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.uPredict = mkUniform(32, 'u-rigid-predict');
    this.uJointAngles = mkUniform(16, 'u-rigid-joint-angles');
    this.uForces = mkUniform(32, 'u-rigid-forces');
    this.uJoints = mkUniform(16, 'u-rigid-joints');
    this.uSyncShapes = mkUniform(16, 'u-rigid-sync-shapes');
    this.uPlaneContacts = mkUniform(16, 'u-rigid-plane-contacts');
    this.uBroadphase = mkUniform(32, 'u-rigid-broadphase');
    this.uNarrowphase = mkUniform(16, 'u-rigid-narrowphase');
    this.uContactsEval = mkUniform(16, 'u-rigid-contacts-eval');
    this.uCoupling = mkUniform(32, 'u-rigid-coupling');
    this.uAttachments = mkUniform(16, 'u-rigid-attachments');
    this.uDatTruncate = mkUniform(16, 'u-rigid-dat-truncate');
    this.uWake = mkUniform(32, 'u-rigid-wake');
    this.uStepStart = mkUniform(32, 'u-rigid-step-start');
    this.uPre = mkUniform(16, 'u-rigid-pre');
    this.uNn = mkUniform(16, 'u-rigid-nn');
    this.uApply = mkUniform(16, 'u-rigid-apply');
    this.uFinalize = mkUniform(32, 'u-rigid-finalize');
    this.dummyColliderBuf = createStorageBuffer(device, 'rigid-dummy-collider', 28 * 4);
    this.overflowStagingBuf = device.createBuffer({
      label: 'rigid-overflow-staging',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  get rigidContactEnabled(): boolean {
    return this.topo?.rigidContactEnabled ?? false;
  }

  get contactCapacity(): number {
    return this.topo?.contactCap ?? 0;
  }

  get pairCapacity(): number {
    return this.topo?.pairCap ?? 0;
  }

  get bodyCount(): number {
    return this.topo?.numBodies ?? 0;
  }

  get shapeCount(): number {
    return this.topo?.numShapes ?? 0;
  }

  get attachmentCount(): number {
    return this.topo?.numAttachments ?? 0;
  }

  get latestReadbackSeq(): number {
    return this.topo?.latestSeq ?? 0;
  }

  get latestReadbackStepCount(): number {
    return this.topo?.latestStepCount ?? 0;
  }

  get latestReadbackSimTime(): number {
    return this.topo?.latestSimTime ?? 0;
  }

  /** Latest non-blocking GPU readback of [pos(4), quat(4), linVel(4), angVel(4)] per body. */
  getLatestBodyStates(): Float32Array | null {
    return this.topo?.latestStates ?? null;
  }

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

  uploadTopology(
    data: PackedRigidWorldData,
    initialStepCount = 0,
    initialSimTime = 0,
    migrations?: readonly RigidBodyMigration[],
    jointMigrations?: readonly RigidJointMigration[],
  ): void {
    const oldTopo = this.topo;
    this.topo = null;
    this.uniformsDirty = true;
    if (data.numBodies <= 0) {
      if (oldTopo) this.destroyTopologyResource(oldTopo, true);
      return;
    }

    const dev = this.device;
    const B = data.numBodies;
    const O = Math.max(data.numObjects, 1);
    const G = Math.max(data.numGroups, 1);
    const J = data.numJoints;
    const S = data.numShapes;
    const A = data.numAttachments;
    const bodyPose = createStorageBufferWithData(dev, 'rigid-bodyPose', data.bodyPose);
    const bodyPosePrev = createStorageBufferWithData(dev, 'rigid-bodyPosePrev', data.bodyPose);
    const bodyPoseRest = createStorageBufferWithData(dev, 'rigid-bodyPoseRest', data.bodyPoseRest);
    const bodyInertiaPose = createStorageBufferWithData(dev, 'rigid-bodyInertiaPose', data.bodyPose);
    const bodyVel = createStorageBufferWithData(dev, 'rigid-bodyVel', data.bodyVel);
    const bodyExtWrench = createStorageBufferWithData(dev, 'rigid-bodyExtWrench', data.bodyExtWrench);
    const bodyMassProps = createStorageBufferWithData(dev, 'rigid-bodyMassProps', data.bodyMassProps);
    const bodyForceTorque = createStorageBuffer(dev, 'rigid-bodyForceTorque', B * 32);

    const initReadback = new Float32Array(B * 16);
    for (let b = 0; b < B; b++) {
      initReadback[b * 16 + 0] = data.bodyPose[b * 8 + 0];
      initReadback[b * 16 + 1] = data.bodyPose[b * 8 + 1];
      initReadback[b * 16 + 2] = data.bodyPose[b * 8 + 2];
      initReadback[b * 16 + 4] = data.bodyPose[b * 8 + 4];
      initReadback[b * 16 + 5] = data.bodyPose[b * 8 + 5];
      initReadback[b * 16 + 6] = data.bodyPose[b * 8 + 6];
      initReadback[b * 16 + 7] = data.bodyPose[b * 8 + 7];
      initReadback[b * 16 + 8] = data.bodyVel[b * 8 + 0];
      initReadback[b * 16 + 9] = data.bodyVel[b * 8 + 1];
      initReadback[b * 16 + 10] = data.bodyVel[b * 8 + 2];
      initReadback[b * 16 + 11] = data.bodyVel[b * 8 + 3];
      initReadback[b * 16 + 12] = data.bodyVel[b * 8 + 4];
      initReadback[b * 16 + 13] = data.bodyVel[b * 8 + 5];
      initReadback[b * 16 + 14] = data.bodyVel[b * 8 + 6];
    }
    const bodyReadback = createStorageBufferWithData(dev, 'rigid-bodyReadback', initReadback);

    const jointMeta =
      J > 0
        ? createStorageBufferWithData(dev, 'rigid-jointMeta', data.jointMeta)
        : createStorageBuffer(dev, 'rigid-jointMeta-empty', 128);
    const jointControl =
      J > 0
        ? createStorageBufferWithData(dev, 'rigid-jointControl', data.jointControl)
        : createStorageBuffer(dev, 'rigid-jointControl-empty', 16);
    const rigidShapes =
      S > 0
        ? createStorageBufferWithData(dev, 'rigid-shapes', data.rigidShapes)
        : createStorageBuffer(dev, 'rigid-shapes-empty', 64);
    const shapeWorld = createStorageBuffer(dev, 'rigid-shapeWorld', Math.max(S, 1) * 7 * 16);
    const attachments =
      A > 0
        ? createStorageBufferWithData(dev, 'rigid-attachments', data.attachments)
        : createStorageBuffer(dev, 'rigid-attachments-empty', 32);

    // History rotation starts at identity (empty history)
    const histRotArr = new Float32Array(B * 4);
    for (let b = 0; b < B; b++) histRotArr[b * 4 + 3] = 1.0;
    const histRot = createStorageBufferWithData(dev, 'rigid-histRot', histRotArr);
    const histData = createStorageBuffer(dev, 'rigid-histData', B * 36 * 4);
    const gradBody = createStorageBuffer(dev, 'rigid-gradBody', B * 6 * 4);
    const features = createStorageBuffer(dev, 'rigid-features', B * 42 * 4);
    const h0V = createStorageBuffer(dev, 'rigid-h0V', B * 96 * 16);
    const dirProp = createStorageBuffer(dev, 'rigid-dirProp', B * 12 * 4);

    const objMeta = createStorageBufferWithData(
      dev,
      'rigid-objMeta',
      data.objFreeCount.length > 0 ? data.objFreeCount : new Float32Array([1]),
    );
    const objStats = createStorageBuffer(dev, 'rigid-objStats', O * 16);

    const initLin = Math.log(this.weights.initialScale);
    const initAng = Math.log(
      this.weights.initialRotationalScale > 0 ? this.weights.initialRotationalScale : this.weights.initialScale,
    );
    const gsInit = new Float32Array(G * 8);
    for (let g = 0; g < G; g++) {
      gsInit[g * 8 + 0] = initLin;
      gsInit[g * 8 + 1] = initAng;
      gsInit[g * 8 + 2] = initLin;
      gsInit[g * 8 + 3] = initAng;
      gsInit[g * 8 + 4] = initLin;
      gsInit[g * 8 + 5] = initAng;
      gsInit[g * 8 + 6] = data.groupInvSize[g] ?? 1.0;
      gsInit[g * 8 + 7] = 0;
    }
    const groupState = createStorageBufferWithData(dev, 'rigid-groupState', gsInit);
    const poolAtomic = createStorageBuffer(dev, 'rigid-poolAtomic', G * 192 * 4);

    const csr = buildMeshGraphCSR(data.jointEdges, B);
    const graphRowPtr = createStorageBufferWithData(dev, 'rigid-graphRowPtr', csr.rowPtr);
    const graphColIdx = createStorageBufferWithData(dev, 'rigid-graphColIdx', csr.colIndices);

    const exclCsr = buildMeshGraphCSR(data.excludedBodyEdges ?? new Uint32Array(0), B);
    const excludedRowPtr = createStorageBufferWithData(dev, 'rigid-exclRowPtr', exclCsr.rowPtr);
    const excludedColIdx = createStorageBufferWithData(
      dev,
      'rigid-exclColIdx',
      exclCsr.colIndices.length > 0 ? exclCsr.colIndices : new Uint32Array(1),
    );
    const rigidContactEnabled = data.rigidContactEnabled ?? true;
    const contactDetectionMargin = data.contactDetectionMargin ?? 0.01;
    const contactCap = Math.max(1, data.contactCapacity ?? 4096);
    const pairCap = Math.max(256, contactCap);
    const candidatePairs = createStorageBuffer(dev, 'rigid-candidatePairs', pairCap * 8);
    const rigidContacts = createStorageBuffer(dev, 'rigid-contacts', contactCap * 96);
    const rigidContactMeta = dev.createBuffer({
      label: 'rigid-contactMeta',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const rigidIndirectArgs = dev.createBuffer({
      label: 'rigid-indirectArgs',
      size: 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });

    // Static uniforms that only depend on topology counts
    this.u32Tmp4[0] = J;
    this.u32Tmp4[1] = 0;
    this.u32Tmp4[2] = 0;
    this.u32Tmp4[3] = 0;
    dev.queue.writeBuffer(this.uJointAngles, 0, this.u32Tmp4);

    this.u32Tmp4[0] = S;
    dev.queue.writeBuffer(this.uSyncShapes, 0, this.u32Tmp4);

    this.u32Tmp4[0] = B;
    this.u32Tmp4[1] = O;
    dev.queue.writeBuffer(this.uPre, 0, this.u32Tmp4);

    this.u32Tmp4[0] = B;
    this.u32Tmp4[1] = G;
    this.u32Tmp4[2] = this.weights.scaleResponse === 'log_reciprocal' ? 1 : 0;
    this.u32Tmp4[3] = 0;
    dev.queue.writeBuffer(this.uNn, 0, this.u32Tmp4);

    this.u32Tmp4[0] = B;
    this.u32Tmp4[1] = G;
    this.u32Tmp4[2] = O;
    this.u32Tmp4[3] = 0;
    dev.queue.writeBuffer(this.uApply, 0, this.u32Tmp4);

    this.u32Tmp8[0] = B;
    this.u32Tmp8[1] = G;
    this.u32Tmp8[2] = data.historyAtStepStart === 'clear' || data.historyAtStepStart === 'keep_scale' ? 1 : 0;
    this.u32Tmp8[3] = data.historyAtStepStart === 'clear' || data.historyAtStepStart === 'reset_scale' ? 1 : 0;
    this.f32Tmp8[4] = this.weights.scaleCarryRatio >= 1.0 ? Math.log(this.weights.scaleCarryRatio) : 0.0;
    this.u32Tmp8[5] = 0;
    this.u32Tmp8[6] = 0;
    this.u32Tmp8[7] = 0;
    dev.queue.writeBuffer(this.uStepStart, 0, this.u32Tmp8);

    const ringBytes = alignBufferSize(B * 64);
    const ringBufs: GPUBuffer[] = [];
    for (let i = 0; i < RING_SLOTS; i++) {
      ringBufs.push(
        dev.createBuffer({
          label: `rigid-readback-ring-${i}`,
          size: ringBytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }),
      );
    }

    const mkBg = (pipe: GPUComputePipeline, bufs: GPUBuffer[]) =>
      dev.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });

    const p = this.pipes;
    this.topo = {
      numBodies: B,
      numObjects: O,
      numGroups: G,
      numJoints: J,
      numShapes: S,
      numAttachments: A,
      historyAtStepStart: data.historyAtStepStart,
      rigidContactEnabled,
      hadRigidPairSources: false,
      contactDetectionMargin,
      pairCap,
      contactCap,
      bodyPose,
      bodyPosePrev,
      bodyPoseRest,
      bodyInertiaPose,
      bodyVel,
      bodyExtWrench,
      bodyMassProps,
      bodyForceTorque,
      bodyReadback,
      jointMeta,
      jointControl,
      rigidShapes,
      shapeWorld,
      attachments,
      histRot,
      histData,
      gradBody,
      features,
      h0V,
      dirProp,
      objMeta,
      objStats,
      groupState,
      poolAtomic,
      graphRowPtr,
      graphColIdx,
      excludedRowPtr,
      excludedColIdx,
      candidatePairs,
      rigidContacts,
      rigidContactMeta,
      rigidIndirectArgs,
      ringBufs,
      ringState: new Uint8Array(RING_SLOTS),
      ringStepCount: new Float64Array(RING_SLOTS),
      ringSimTime: new Float64Array(RING_SLOTS),
      ringCopySlot: -1,
      latestStates: initReadback,
      latestSeq: 0,
      latestStepCount: initialStepCount,
      latestSimTime: initialSimTime,
      bgPredict: mkBg(p.pPredict, [
        this.uPredict,
        bodyPose,
        bodyPosePrev,
        bodyInertiaPose,
        bodyVel,
        bodyExtWrench,
        bodyMassProps,
      ]),
      bgJointAngles: mkBg(p.pJointAngles, [
        this.uJointAngles,
        bodyPose,
        bodyPoseRest,
        jointMeta,
        jointControl,
      ]),
      bgInertiaForce: mkBg(p.pInertiaForce, [
        this.uForces,
        bodyPose,
        bodyInertiaPose,
        bodyMassProps,
        bodyForceTorque,
      ]),
      bgJointForces: mkBg(p.pJointForces, [
        this.uJoints,
        bodyPose,
        bodyPosePrev,
        bodyPoseRest,
        bodyMassProps,
        jointMeta,
        jointControl,
        bodyForceTorque,
      ]),
      bgSyncShapes: mkBg(p.pSyncShapes, [
        this.uSyncShapes,
        bodyPose,
        bodyPosePrev,
        bodyMassProps,
        rigidShapes,
        shapeWorld,
      ]),
      bgStepStart: mkBg(p.pStepStart, [this.uStepStart, histData, groupState]),
      bgTransportGrad: mkBg(p.pTransportGrad, [
        this.uPre,
        bodyPose,
        bodyMassProps,
        bodyForceTorque,
        histRot,
        histData,
        gradBody,
        objStats,
      ]),
      bgAccumSq: mkBg(p.pAccumSq, [this.uPre, bodyMassProps, gradBody, objStats]),
      bgBuildFeatures: mkBg(p.pBuildFeatures, [
        this.uPre,
        bodyMassProps,
        gradBody,
        histData,
        objStats,
        objMeta,
        features,
      ]),
      bgPreSingleWg: mkBg(p.pPreSingleWg, [
        this.uPre,
        bodyPose,
        bodyMassProps,
        bodyForceTorque,
        histRot,
        histData,
        gradBody,
        objMeta,
        features,
      ]),
      bgNnEncode: mkBg(p.pNnEncode, [this.uNn, features, this.weightsBuf, h0V]),
      bgNnUpdate: mkBg(p.pNnUpdate, [
        this.uNn,
        h0V,
        graphRowPtr,
        graphColIdx,
        bodyMassProps,
        this.weightsBuf,
        dirProp,
        poolAtomic,
      ]),
      bgNnScale: mkBg(p.pNnScale, [this.uNn, poolAtomic, this.weightsBuf, groupState]),
      bgApplyCheck: mkBg(p.pApplyCheck, [
        this.uApply,
        histRot,
        bodyMassProps,
        gradBody,
        dirProp,
        bodyPose,
        groupState,
      ]),
      bgCommitHistory: mkBg(p.pCommitHistory, [
        this.uApply,
        bodyMassProps,
        gradBody,
        dirProp,
        groupState,
        histData,
        objStats,
      ]),
      bgApplyCommitSingleWg: mkBg(p.pApplyCommitSingleWg, [
        this.uApply,
        histRot,
        bodyMassProps,
        gradBody,
        dirProp,
        bodyPose,
        groupState,
        histData,
      ]),
      bgFinalize: mkBg(p.pFinalize, [
        this.uFinalize,
        bodyPose,
        bodyPosePrev,
        bodyMassProps,
        bodyVel,
        bodyReadback,
      ]),
      bgPlaneContacts: null,
      bgPlaneCollidersRef: null,
      bgBroadphase: null,
      bgNarrowphase: null,
      bgNarrowphaseFinalize: null,
      bgContactsEval: null,
      bgRigidContactCollidersRef: null,
      bgCoupling: null,
      bgCouplingGradRef: null,
      bgCouplingBodyRangesRef: null,
      bgAttachments: null,
      bgAttachmentsGradRef: null,
      bgDatTruncate: null,
      bgDatRef: null,
      bgDatBodyRangesRef: null,
      bgWakeShapes: null,
      bgWakeShapesCandRef: null,
      bgWakeShapesBodyRangesRef: null,
      bgWakeShapesStickyRef: null,
      bgWakeAttachments: null,
      bgWakeAttachmentsCandRef: null,
      bgWakeAttachmentsStickyRef: null,
    };

    if (oldTopo && ((migrations && migrations.length > 0) || (jointMigrations && jointMigrations.length > 0))) {
      const migEnc = dev.createCommandEncoder({ label: 'nedo-rigid-migrate' });
      let anyCopy = false;
      if (migrations) {
        for (let i = 0; i < migrations.length; i++) {
          const m = migrations[i];
          if (m.oldIndex < 0 || m.oldIndex >= oldTopo.numBodies || m.newIndex < 0 || m.newIndex >= B) continue;
          const hasOldStates = oldTopo.latestStates.length >= (m.oldIndex + 1) * 16;
          const sb = m.oldIndex * 16;
          const db = m.newIndex * 16;
          if (m.migratePos) {
            migEnc.copyBufferToBuffer(oldTopo.bodyPose, m.oldIndex * 32, bodyPose, m.newIndex * 32, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyPosePrev, m.oldIndex * 32, bodyPosePrev, m.newIndex * 32, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyInertiaPose, m.oldIndex * 32, bodyInertiaPose, m.newIndex * 32, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyReadback, m.oldIndex * 64, bodyReadback, m.newIndex * 64, 16);
            if (hasOldStates) {
              for (let k = 0; k < 4; k++) initReadback[db + k] = oldTopo.latestStates[sb + k];
            }
            anyCopy = true;
          }
          if (m.migrateRot) {
            migEnc.copyBufferToBuffer(oldTopo.bodyPose, m.oldIndex * 32 + 16, bodyPose, m.newIndex * 32 + 16, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyPosePrev, m.oldIndex * 32 + 16, bodyPosePrev, m.newIndex * 32 + 16, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyInertiaPose, m.oldIndex * 32 + 16, bodyInertiaPose, m.newIndex * 32 + 16, 16);
            migEnc.copyBufferToBuffer(oldTopo.bodyReadback, m.oldIndex * 64 + 16, bodyReadback, m.newIndex * 64 + 16, 16);
            if (hasOldStates) {
              for (let k = 4; k < 8; k++) initReadback[db + k] = oldTopo.latestStates[sb + k];
            }
            anyCopy = true;
          }
          if (m.migrateLinVel) {
            migEnc.copyBufferToBuffer(oldTopo.bodyVel, m.oldIndex * 32, bodyVel, m.newIndex * 32, 12);
            migEnc.copyBufferToBuffer(oldTopo.bodyReadback, m.oldIndex * 64 + 32, bodyReadback, m.newIndex * 64 + 32, 12);
            if (hasOldStates) {
              for (let k = 8; k < 11; k++) initReadback[db + k] = oldTopo.latestStates[sb + k];
            }
            anyCopy = true;
          }
          if (m.migrateAngVel) {
            // Preserve live adaptiveScale (+12..16), angVel (+16..28), and angDamping (+28..32)
            migEnc.copyBufferToBuffer(oldTopo.bodyVel, m.oldIndex * 32 + 12, bodyVel, m.newIndex * 32 + 12, 20);
            migEnc.copyBufferToBuffer(oldTopo.bodyReadback, m.oldIndex * 64 + 44, bodyReadback, m.newIndex * 64 + 44, 20);
            if (hasOldStates) {
              for (let k = 11; k < 16; k++) initReadback[db + k] = oldTopo.latestStates[sb + k];
            }
            anyCopy = true;
          } else if (m.migrateHistory) {
            // Even when angVel was overwritten, preserve live adaptiveScale (+12..16) unless reset() ran
            migEnc.copyBufferToBuffer(oldTopo.bodyVel, m.oldIndex * 32 + 12, bodyVel, m.newIndex * 32 + 12, 4);
            migEnc.copyBufferToBuffer(oldTopo.bodyReadback, m.oldIndex * 64 + 44, bodyReadback, m.newIndex * 64 + 44, 4);
            if (hasOldStates) initReadback[db + 11] = oldTopo.latestStates[sb + 11];
            anyCopy = true;
          }
          if (m.migrateHistory) {
            migEnc.copyBufferToBuffer(oldTopo.histRot, m.oldIndex * 16, histRot, m.newIndex * 16, 16);
            migEnc.copyBufferToBuffer(oldTopo.histData, m.oldIndex * 144, histData, m.newIndex * 144, 144);
            anyCopy = true;
          }
        }
      }
      if (jointMigrations && J > 0 && oldTopo.numJoints > 0) {
        for (let i = 0; i < jointMigrations.length; i++) {
          const jm = jointMigrations[i];
          if (jm.oldIndex < 0 || jm.oldIndex >= oldTopo.numJoints || jm.newIndex < 0 || jm.newIndex >= J) continue;
          // Preserve GPU-maintained unwrapped anglePrev (jointControl.z at byte offset +8, 4 bytes)
          migEnc.copyBufferToBuffer(oldTopo.jointControl, jm.oldIndex * 16 + 8, jointControl, jm.newIndex * 16 + 8, 4);
          anyCopy = true;
        }
      }
      if (anyCopy) {
        dev.queue.submit([migEnc.finish()]);
      }
    }
    if (oldTopo) {
      this.destroyTopologyResource(oldTopo, true);
    }
  }

  /** Reset GPU-maintained unwrapped anglePrev (`jointControl[j].z`) for a single joint (e.g., on RigidBody.reset()). */
  resetJointAnglePrev(jointIndex: number, anglePrev: number): void {
    const t = this.topo;
    if (!t || jointIndex < 0 || jointIndex >= t.numJoints) return;
    this.f32Tmp4[0] = anglePrev;
    this.device.queue.writeBuffer(t.jointControl, jointIndex * 16 + 8, this.f32Tmp4, 0, 1);
  }

  /** Write live joint target_q / target_qd without touching GPU-maintained anglePrev (bytes 0..8 per joint). */
  writeJointTargets(jointIndex: number, targetQ: number, targetQd: number): void {
    if (!this.topo || jointIndex < 0 || jointIndex >= this.topo.numJoints) return;
    this.f32Tmp4[0] = targetQ;
    this.f32Tmp4[1] = targetQd;
    this.device.queue.writeBuffer(this.topo.jointControl, jointIndex * 16, this.f32Tmp4, 0, 2);
  }

  encodeUploadExtWrenches(
    encoder: GPUCommandEncoder,
    stageCopy: RigidStageCopyFn,
    extWrenches: Float32Array,
  ): void {
    if (!this.topo || extWrenches.byteLength === 0) return;
    stageCopy(encoder, this.topo.bodyExtWrench, 0, extWrenches, extWrenches.byteLength);
  }

  writeBodyPose(
    bodyIndex: number,
    pos: readonly [number, number, number],
    rot: readonly [number, number, number, number] | null,
    updatePrev = false,
  ): void {
    const t = this.topo;
    if (!t || bodyIndex < 0 || bodyIndex >= t.numBodies) return;
    const base = bodyIndex * 16;
    if (rot !== null) {
      this.f32Tmp8[0] = pos[0];
      this.f32Tmp8[1] = pos[1];
      this.f32Tmp8[2] = pos[2];
      this.f32Tmp8[3] = 0;
      this.f32Tmp8[4] = rot[0];
      this.f32Tmp8[5] = rot[1];
      this.f32Tmp8[6] = rot[2];
      this.f32Tmp8[7] = rot[3];
      this.device.queue.writeBuffer(t.bodyPose, bodyIndex * 32, this.f32Tmp8);
      if (updatePrev) {
        this.device.queue.writeBuffer(t.bodyPosePrev, bodyIndex * 32, this.f32Tmp8);
      }
      this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64, this.f32Tmp8);
      t.latestStates[base + 0] = pos[0];
      t.latestStates[base + 1] = pos[1];
      t.latestStates[base + 2] = pos[2];
      t.latestStates[base + 4] = rot[0];
      t.latestStates[base + 5] = rot[1];
      t.latestStates[base + 6] = rot[2];
      t.latestStates[base + 7] = rot[3];
    } else {
      // Partial position-only write (16 bytes: pos.xyz + pad): preserves live GPU rotation
      this.f32Tmp4[0] = pos[0];
      this.f32Tmp4[1] = pos[1];
      this.f32Tmp4[2] = pos[2];
      this.f32Tmp4[3] = 0;
      this.device.queue.writeBuffer(t.bodyPose, bodyIndex * 32, this.f32Tmp4);
      if (updatePrev) {
        this.device.queue.writeBuffer(t.bodyPosePrev, bodyIndex * 32, this.f32Tmp4);
      }
      this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64, this.f32Tmp4);
      t.latestStates[base + 0] = pos[0];
      t.latestStates[base + 1] = pos[1];
      t.latestStates[base + 2] = pos[2];
    }
  }

  writeBodyVelocity(
    bodyIndex: number,
    linVel: readonly [number, number, number],
    angVel: readonly [number, number, number] | null,
    adaptiveScale?: number,
    angDamping?: number,
  ): void {
    const t = this.topo;
    if (!t || bodyIndex < 0 || bodyIndex >= t.numBodies) return;
    const base = bodyIndex * 16;
    if (angVel !== null && adaptiveScale !== undefined && angDamping !== undefined) {
      // Full 32-byte write (used by resetBody)
      this.f32Tmp8[0] = linVel[0];
      this.f32Tmp8[1] = linVel[1];
      this.f32Tmp8[2] = linVel[2];
      this.f32Tmp8[3] = adaptiveScale;
      this.f32Tmp8[4] = angVel[0];
      this.f32Tmp8[5] = angVel[1];
      this.f32Tmp8[6] = angVel[2];
      this.f32Tmp8[7] = angDamping;
      this.device.queue.writeBuffer(t.bodyVel, bodyIndex * 32, this.f32Tmp8);
      this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64 + 32, this.f32Tmp8);
      t.latestStates[base + 8] = linVel[0];
      t.latestStates[base + 9] = linVel[1];
      t.latestStates[base + 10] = linVel[2];
      t.latestStates[base + 11] = adaptiveScale;
      t.latestStates[base + 12] = angVel[0];
      t.latestStates[base + 13] = angVel[1];
      t.latestStates[base + 14] = angVel[2];
    } else {
      // Partial write: always write linVel (12 bytes at +0), preserving live GPU adaptiveScale (+12..16)
      this.f32Tmp4[0] = linVel[0];
      this.f32Tmp4[1] = linVel[1];
      this.f32Tmp4[2] = linVel[2];
      this.device.queue.writeBuffer(t.bodyVel, bodyIndex * 32, this.f32Tmp4, 0, 3);
      this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64 + 32, this.f32Tmp4, 0, 3);
      t.latestStates[base + 8] = linVel[0];
      t.latestStates[base + 9] = linVel[1];
      t.latestStates[base + 10] = linVel[2];
      if (angVel !== null) {
        this.f32Tmp4[0] = angVel[0];
        this.f32Tmp4[1] = angVel[1];
        this.f32Tmp4[2] = angVel[2];
        this.device.queue.writeBuffer(t.bodyVel, bodyIndex * 32 + 16, this.f32Tmp4, 0, 3);
        this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64 + 48, this.f32Tmp4, 0, 3);
        t.latestStates[base + 12] = angVel[0];
        t.latestStates[base + 13] = angVel[1];
        t.latestStates[base + 14] = angVel[2];
      }
    }
  }

  resetBody(
    bodyIndex: number,
    pos: readonly [number, number, number],
    rot: readonly [number, number, number, number],
    linVel: readonly [number, number, number],
    angVel: readonly [number, number, number],
    adaptiveScale: number,
    angDamping: number,
  ): void {
    const t = this.topo;
    if (!t || bodyIndex < 0 || bodyIndex >= t.numBodies) return;
    this.writeBodyPose(bodyIndex, pos, rot, true);
    this.writeBodyVelocity(bodyIndex, linVel, angVel, adaptiveScale, angDamping);
    // Sync bodyReadback immediately so readState() before stepping reflects the reset
    const rbSlice = t.latestStates.subarray(bodyIndex * 16, bodyIndex * 16 + 16);
    this.device.queue.writeBuffer(t.bodyReadback, bodyIndex * 64, rbSlice as Float32Array<ArrayBuffer>);
    // Zero external wrench and per-body NeDORigid optimizer history, and align histRot
    this.f32Tmp8.fill(0);
    this.device.queue.writeBuffer(t.bodyExtWrench, bodyIndex * 32, this.f32Tmp8);
    this.device.queue.writeBuffer(t.histData, bodyIndex * 36 * 4, this.f32Zero36);
    this.f32Tmp4[0] = rot[0];
    this.f32Tmp4[1] = rot[1];
    this.f32Tmp4[2] = rot[2];
    this.f32Tmp4[3] = rot[3];
    this.device.queue.writeBuffer(t.histRot, bodyIndex * 16, this.f32Tmp4);
  }

  encodeStepUniforms(
    encoder: GPUCommandEncoder,
    stageCopy: RigidStageCopyFn,
    u: RigidGpuStepUniforms,
    numColliders: number,
    numNonPlaneColliders: number,
    numVerts: number,
  ): void {
    const t = this.topo;
    if (!t) return;

    const hasPairs = t.rigidContactEnabled && t.numShapes > 0 && (t.numShapes >= 2 || numNonPlaneColliders > 0);
    if (t.hadRigidPairSources && !hasPairs) {
      encoder.clearBuffer(t.rigidContactMeta, 0, 8);
    }
    t.hadRigidPairSources = hasPairs;

    const gx = u.gravity[0];
    const gy = u.gravity[1];
    const gz = u.gravity[2];
    if (
      !this.uniformsDirty &&
      this.lastDt === u.dt &&
      this.lastGx === gx &&
      this.lastGy === gy &&
      this.lastGz === gz &&
      this.lastInitMode === u.initMode &&
      this.lastFricEps === u.frictionEps &&
      this.lastBodyCR === u.bodyContactRadius &&
      this.lastBodyCS === u.bodyContactStiffness &&
      this.lastDatGamma === u.datGamma &&
      this.lastSleepSpeedThresh === u.sleepSpeedThreshold &&
      this.lastNumColliders === numColliders &&
      this.lastNumVerts === numVerts &&
      this.lastPairCap === t.pairCap &&
      this.lastContactCap === t.contactCap
    ) {
      return;
    }

    this.uniformsDirty = false;
    this.lastDt = u.dt;
    this.lastGx = gx;
    this.lastGy = gy;
    this.lastGz = gz;
    this.lastInitMode = u.initMode;
    this.lastFricEps = u.frictionEps;
    this.lastBodyCR = u.bodyContactRadius;
    this.lastBodyCS = u.bodyContactStiffness;
    this.lastDatGamma = u.datGamma;
    this.lastSleepSpeedThresh = u.sleepSpeedThreshold;
    this.lastNumColliders = numColliders;
    this.lastNumVerts = numVerts;
    this.lastPairCap = t.pairCap;
    this.lastContactCap = t.contactCap;

    const invDt = 1.0 / u.dt;
    const invDt2 = invDt * invDt;

    // uPredict
    this.f32Tmp8[0] = u.dt;
    this.f32Tmp8[1] = gx;
    this.f32Tmp8[2] = gy;
    this.f32Tmp8[3] = gz;
    this.u32Tmp8[4] = t.numBodies;
    this.u32Tmp8[5] = t.numJoints;
    this.u32Tmp8[6] = u.initMode;
    this.u32Tmp8[7] = 0;
    stageCopy(encoder, this.uPredict, 0, this.f32Tmp8, 32);

    // uForces
    this.f32Tmp8[0] = u.dt;
    this.f32Tmp8[1] = invDt;
    this.f32Tmp8[2] = invDt2;
    this.f32Tmp8[3] = u.frictionEps * u.dt;
    this.u32Tmp8[4] = t.numBodies;
    this.u32Tmp8[5] = t.numShapes;
    this.u32Tmp8[6] = numColliders;
    this.u32Tmp8[7] = 0;
    stageCopy(encoder, this.uForces, 0, this.f32Tmp8, 32);

    // uJoints
    this.f32Tmp4[0] = u.dt;
    this.f32Tmp4[1] = invDt;
    this.u32Tmp4[2] = t.numJoints;
    this.u32Tmp4[3] = 0;
    stageCopy(encoder, this.uJoints, 0, this.f32Tmp4, 16);

    // uPlaneContacts
    this.f32Tmp4[0] = invDt;
    this.f32Tmp4[1] = u.frictionEps * u.dt;
    this.u32Tmp4[2] = t.numShapes;
    this.u32Tmp4[3] = numColliders;
    stageCopy(encoder, this.uPlaneContacts, 0, this.f32Tmp4, 16);

    // uBroadphase
    this.u32Tmp8[0] = t.numShapes;
    this.u32Tmp8[1] = numColliders;
    this.u32Tmp8[2] = t.pairCap;
    this.u32Tmp8[3] = t.contactCap;
    this.f32Tmp8[4] = t.contactDetectionMargin;
    this.f32Tmp8[5] = 0;
    this.f32Tmp8[6] = 0;
    this.f32Tmp8[7] = 0;
    stageCopy(encoder, this.uBroadphase, 0, this.f32Tmp8, 32);

    // uNarrowphase
    this.u32Tmp4[0] = t.pairCap;
    this.u32Tmp4[1] = t.contactCap;
    this.f32Tmp4[2] = t.contactDetectionMargin;
    this.u32Tmp4[3] = 0;
    stageCopy(encoder, this.uNarrowphase, 0, this.f32Tmp4, 16);

    // uContactsEval
    this.f32Tmp4[0] = invDt;
    this.f32Tmp4[1] = u.frictionEps * u.dt;
    this.u32Tmp4[2] = t.contactCap;
    this.u32Tmp4[3] = 0;
    stageCopy(encoder, this.uContactsEval, 0, this.f32Tmp4, 16);

    // uCoupling
    this.f32Tmp8[0] = u.bodyContactRadius;
    this.f32Tmp8[1] = u.bodyContactStiffness;
    this.f32Tmp8[2] = u.frictionEps * u.dt;
    this.u32Tmp8[3] = numVerts;
    this.u32Tmp8[4] = t.numShapes;
    this.u32Tmp8[5] = 0;
    this.u32Tmp8[6] = 0;
    this.u32Tmp8[7] = 0;
    stageCopy(encoder, this.uCoupling, 0, this.f32Tmp8, 32);

    // uAttachments
    this.f32Tmp4[0] = invDt;
    this.u32Tmp4[1] = t.numAttachments;
    this.u32Tmp4[2] = 0;
    this.u32Tmp4[3] = 0;
    stageCopy(encoder, this.uAttachments, 0, this.f32Tmp4, 16);

    // uDatTruncate
    this.u32Tmp4[0] = numVerts;
    this.u32Tmp4[1] = t.numShapes;
    this.f32Tmp4[2] = u.datGamma;
    this.u32Tmp4[3] = 0;
    stageCopy(encoder, this.uDatTruncate, 0, this.f32Tmp4, 16);

    // uWake (post-solve rigid -> sleeping deformable wake pass)
    const wakeDist = u.sleepSpeedThreshold * u.dt;
    this.u32Tmp8[0] = numVerts;
    this.u32Tmp8[1] = t.numShapes;
    this.u32Tmp8[2] = t.numAttachments;
    this.u32Tmp8[3] = 0;
    this.f32Tmp8[4] = u.bodyContactRadius;
    this.f32Tmp8[5] = Math.max(1e-10, wakeDist * wakeDist);
    this.f32Tmp8[6] = 0;
    this.f32Tmp8[7] = 0;
    stageCopy(encoder, this.uWake, 0, this.f32Tmp8, 32);

    // uFinalize
    this.f32Tmp8[0] = invDt;
    this.f32Tmp8[1] = gx;
    this.f32Tmp8[2] = gy;
    this.f32Tmp8[3] = gz;
    this.u32Tmp8[4] = t.numBodies;
    this.u32Tmp8[5] = 0;
    this.u32Tmp8[6] = 0;
    this.u32Tmp8[7] = 0;
    stageCopy(encoder, this.uFinalize, 0, this.f32Tmp8, 32);
  }

  encodePredictInPass(pass: GPUComputePassEncoder): void {
    const t = this.topo;
    if (!t || t.numBodies === 0) return;
    if (t.numJoints > 0) {
      pass.setPipeline(this.pipes.pJointAngles);
      pass.setBindGroup(0, t.bgJointAngles);
      pass.dispatchWorkgroups(Math.ceil(t.numJoints / 64));
    }
    pass.setPipeline(this.pipes.pPredict);
    pass.setBindGroup(0, t.bgPredict);
    pass.dispatchWorkgroups(Math.ceil(t.numBodies / 64));
    if (t.numShapes > 0) {
      pass.setPipeline(this.pipes.pSyncShapes);
      pass.setBindGroup(0, t.bgSyncShapes);
      pass.dispatchWorkgroups(Math.ceil(t.numShapes / 64));
    }
  }

  private ensureRigidContactBindGroups(t: RigidTopologyResources, collidersBuf: GPUBuffer | null): void {
    const colBuf = collidersBuf ?? this.dummyColliderBuf;
    if (
      t.bgRigidContactCollidersRef === colBuf &&
      t.bgBroadphase &&
      t.bgNarrowphase &&
      t.bgNarrowphaseFinalize &&
      t.bgContactsEval
    ) {
      return;
    }
    t.bgRigidContactCollidersRef = colBuf;
    t.bgBroadphase = this.device.createBindGroup({
      layout: this.pipes.bglBroadphase,
      entries: [
        { binding: 0, resource: { buffer: this.uBroadphase } },
        { binding: 1, resource: { buffer: t.shapeWorld } },
        { binding: 2, resource: { buffer: colBuf } },
        { binding: 3, resource: { buffer: t.excludedRowPtr } },
        { binding: 4, resource: { buffer: t.excludedColIdx } },
        { binding: 5, resource: { buffer: t.candidatePairs } },
        { binding: 6, resource: { buffer: t.rigidContactMeta } },
        { binding: 7, resource: { buffer: t.rigidIndirectArgs } },
      ],
    });
    // pNarrowphase is dispatched indirectly via rigidIndirectArgs so MUST NOT bind rigidIndirectArgs.
    t.bgNarrowphase = this.device.createBindGroup({
      layout: this.pipes.pNarrowphase.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uNarrowphase } },
        { binding: 1, resource: { buffer: t.shapeWorld } },
        { binding: 2, resource: { buffer: t.bodyPose } },
        { binding: 3, resource: { buffer: colBuf } },
        { binding: 4, resource: { buffer: t.candidatePairs } },
        { binding: 5, resource: { buffer: t.rigidContacts } },
        { binding: 6, resource: { buffer: t.rigidContactMeta } },
      ],
    });
    t.bgNarrowphaseFinalize = this.device.createBindGroup({
      layout: this.pipes.pNarrowphaseFinalize.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uNarrowphase } },
        { binding: 6, resource: { buffer: t.rigidContactMeta } },
        { binding: 7, resource: { buffer: t.rigidIndirectArgs } },
      ],
    });
    t.bgContactsEval = this.device.createBindGroup({
      layout: this.pipes.pContactsEval.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uContactsEval } },
        { binding: 1, resource: { buffer: t.rigidContacts } },
        { binding: 2, resource: { buffer: t.rigidContactMeta } },
        { binding: 3, resource: { buffer: t.bodyPose } },
        { binding: 4, resource: { buffer: t.bodyPosePrev } },
        { binding: 5, resource: { buffer: t.bodyMassProps } },
        { binding: 6, resource: { buffer: colBuf } },
        { binding: 7, resource: { buffer: t.bodyForceTorque } },
      ],
    });
  }

  /** Detect rigid-rigid & rigid-analytic contacts once per substep (right after predict + syncShapes). */
  encodeDetectContactsInPass(
    pass: GPUComputePassEncoder,
    collidersBuf: GPUBuffer | null,
    numColliders: number,
    numNonPlaneColliders: number,
  ): void {
    const t = this.topo;
    if (!t || !t.rigidContactEnabled || t.numShapes === 0) return;
    if (t.numShapes < 2 && numNonPlaneColliders === 0) return;

    this.ensureRigidContactBindGroups(t, collidersBuf);

    pass.setPipeline(this.pipes.pBroadphaseClear);
    pass.setBindGroup(0, t.bgBroadphase!);
    pass.dispatchWorkgroups(1);

    if (t.numShapes >= 2) {
      const wg2d = Math.ceil(t.numShapes / 8);
      pass.setPipeline(this.pipes.pBroadphaseShapes);
      pass.setBindGroup(0, t.bgBroadphase!);
      pass.dispatchWorkgroups(wg2d, wg2d, 1);
    }

    if (numNonPlaneColliders > 0 && numColliders > 0 && collidersBuf) {
      pass.setPipeline(this.pipes.pBroadphaseColliders);
      pass.setBindGroup(0, t.bgBroadphase!);
      pass.dispatchWorkgroups(Math.ceil((numColliders * t.numShapes) / 64));
    }

    pass.setPipeline(this.pipes.pBroadphaseFinalize);
    pass.setBindGroup(0, t.bgBroadphase!);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(this.pipes.pNarrowphase);
    pass.setBindGroup(0, t.bgNarrowphase!);
    pass.dispatchWorkgroupsIndirect(t.rigidIndirectArgs, 0);

    pass.setPipeline(this.pipes.pNarrowphaseFinalize);
    pass.setBindGroup(0, t.bgNarrowphaseFinalize!);
    pass.dispatchWorkgroups(1);
  }

  encodeBaseForcesInPass(
    pass: GPUComputePassEncoder,
    collidersBuf: GPUBuffer | null,
    numPlaneColliders: number,
    numNonPlaneColliders: number,
    skipSyncShapes = false,
  ): void {
    const t = this.topo;
    if (!t || t.numBodies === 0) return;

    if (t.numShapes > 0 && numPlaneColliders > 0 && collidersBuf && t.bgPlaneCollidersRef !== collidersBuf) {
      t.bgPlaneCollidersRef = collidersBuf;
      t.bgPlaneContacts = this.device.createBindGroup({
        layout: this.pipes.pPlaneContacts.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uPlaneContacts } },
          { binding: 1, resource: { buffer: t.shapeWorld } },
          { binding: 2, resource: { buffer: collidersBuf } },
          { binding: 3, resource: { buffer: t.bodyForceTorque } },
        ],
      });
    }

    pass.setPipeline(this.pipes.pInertiaForce);
    pass.setBindGroup(0, t.bgInertiaForce);
    pass.dispatchWorkgroups(Math.ceil(t.numBodies / 64));

    if (t.numShapes > 0 && !skipSyncShapes) {
      pass.setPipeline(this.pipes.pSyncShapes);
      pass.setBindGroup(0, t.bgSyncShapes);
      pass.dispatchWorkgroups(Math.ceil(t.numShapes / 64));
    }

    if (t.numJoints > 0) {
      pass.setPipeline(this.pipes.pJointForces);
      pass.setBindGroup(0, t.bgJointForces);
      pass.dispatchWorkgroups(Math.ceil(t.numJoints / 64));
    }

    if (t.numShapes > 0 && numPlaneColliders > 0 && t.bgPlaneContacts) {
      pass.setPipeline(this.pipes.pPlaneContacts);
      pass.setBindGroup(0, t.bgPlaneContacts);
      pass.dispatchWorkgroups(Math.ceil(t.numShapes / 64));
    }

    if (t.rigidContactEnabled && t.numShapes > 0 && (t.numShapes >= 2 || numNonPlaneColliders > 0)) {
      this.ensureRigidContactBindGroups(t, collidersBuf);
      pass.setPipeline(this.pipes.pContactsEval);
      pass.setBindGroup(0, t.bgContactsEval!);
      pass.dispatchWorkgroupsIndirect(t.rigidIndirectArgs, 4 * 4);
    }
  }

  encodeSyncShapesInPass(pass: GPUComputePassEncoder): void {
    const t = this.topo;
    if (!t || t.numShapes === 0) return;
    pass.setPipeline(this.pipes.pSyncShapes);
    pass.setBindGroup(0, t.bgSyncShapes);
    pass.dispatchWorkgroups(Math.ceil(t.numShapes / 64));
  }

  encodeDeformableCouplingInPass(
    pass: GPUComputePassEncoder,
    posMass: GPUBuffer,
    candPin: GPUBuffer,
    vertProps: GPUBuffer,
    gradBuf: GPUBuffer,
    bodyRanges: GPUBuffer,
    numVerts: number,
  ): void {
    const t = this.topo;
    if (!t || numVerts === 0 || (t.numShapes === 0 && t.numAttachments === 0)) return;

    if (
      t.numShapes > 0 &&
      (t.bgCouplingGradRef !== gradBuf || t.bgCouplingBodyRangesRef !== bodyRanges)
    ) {
      t.bgCouplingGradRef = gradBuf;
      t.bgCouplingBodyRangesRef = bodyRanges;
      t.bgCoupling = this.device.createBindGroup({
        layout: this.pipes.pDeformableCoupling.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uCoupling } },
          { binding: 1, resource: { buffer: posMass } },
          { binding: 2, resource: { buffer: candPin } },
          { binding: 3, resource: { buffer: vertProps } },
          { binding: 4, resource: { buffer: t.shapeWorld } },
          { binding: 5, resource: { buffer: gradBuf } },
          { binding: 6, resource: { buffer: t.bodyForceTorque } },
          { binding: 7, resource: { buffer: bodyRanges } },
        ],
      });
    }

    if (t.numAttachments > 0 && t.bgAttachmentsGradRef !== gradBuf) {
      t.bgAttachmentsGradRef = gradBuf;
      t.bgAttachments = this.device.createBindGroup({
        layout: this.pipes.pAttachments.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uAttachments } },
          { binding: 1, resource: { buffer: posMass } },
          { binding: 2, resource: { buffer: candPin } },
          { binding: 3, resource: { buffer: t.bodyPose } },
          { binding: 4, resource: { buffer: t.bodyPosePrev } },
          { binding: 5, resource: { buffer: t.bodyMassProps } },
          { binding: 6, resource: { buffer: t.attachments } },
          { binding: 7, resource: { buffer: gradBuf } },
          { binding: 8, resource: { buffer: t.bodyForceTorque } },
        ],
      });
    }

    if (t.numShapes > 0 && t.bgCoupling) {
      pass.setPipeline(this.pipes.pDeformableCoupling);
      pass.setBindGroup(0, t.bgCoupling);
      pass.dispatchWorkgroups(Math.ceil(numVerts / 64));
    }
    if (t.numAttachments > 0 && t.bgAttachments) {
      pass.setPipeline(this.pipes.pAttachments);
      pass.setBindGroup(0, t.bgAttachments);
      pass.dispatchWorkgroups(Math.ceil(t.numAttachments / 64));
    }
  }

  encodeDatTruncateInPass(
    pass: GPUComputePassEncoder,
    candPin: GPUBuffer,
    dispBuf: GPUBuffer,
    fractionsU32: GPUBuffer,
    bodyRanges: GPUBuffer,
    numVerts: number,
    indirectArgs: GPUBuffer | null = null,
    indirectOffset = 0,
  ): void {
    const t = this.topo;
    if (!t || t.numShapes === 0 || numVerts === 0) return;

    if (t.bgDatRef !== fractionsU32 || t.bgDatBodyRangesRef !== bodyRanges) {
      t.bgDatRef = fractionsU32;
      t.bgDatBodyRangesRef = bodyRanges;
      t.bgDatTruncate = this.device.createBindGroup({
        layout: this.pipes.pDatTruncate.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uDatTruncate } },
          { binding: 1, resource: { buffer: candPin } },
          { binding: 2, resource: { buffer: dispBuf } },
          { binding: 3, resource: { buffer: t.shapeWorld } },
          { binding: 4, resource: { buffer: fractionsU32 } },
          { binding: 5, resource: { buffer: bodyRanges } },
        ],
      });
    }

    pass.setPipeline(this.pipes.pDatTruncate);
    pass.setBindGroup(0, t.bgDatTruncate!);
    if (indirectArgs) {
      pass.dispatchWorkgroupsIndirect(indirectArgs, indirectOffset);
    } else {
      pass.dispatchWorkgroups(Math.ceil(numVerts / 64));
    }
  }

  encodeOptimizerIterationInPass(pass: GPUComputePassEncoder, isFirstIterOfStep: boolean): void {
    const t = this.topo;
    if (!t || t.numBodies === 0) return;

    const wgBodies = Math.ceil(t.numBodies / 64);
    const wgBodiesOrGroups = Math.ceil(Math.max(t.numBodies, t.numGroups) / 64);

    if (isFirstIterOfStep) {
      pass.setPipeline(this.pipes.pStepStart);
      pass.setBindGroup(0, t.bgStepStart);
      pass.dispatchWorkgroups(wgBodiesOrGroups);
    }

    const singleWg = t.numBodies <= 64 && t.numObjects <= 64 && t.numGroups <= 64;

    if (singleWg) {
      pass.setPipeline(this.pipes.pPreSingleWg);
      pass.setBindGroup(0, t.bgPreSingleWg);
      pass.dispatchWorkgroups(1);
    } else {
      pass.setPipeline(this.pipes.pTransportGrad);
      pass.setBindGroup(0, t.bgTransportGrad);
      pass.dispatchWorkgroups(wgBodies);

      pass.setPipeline(this.pipes.pAccumSq);
      pass.setBindGroup(0, t.bgAccumSq);
      pass.dispatchWorkgroups(wgBodies);

      pass.setPipeline(this.pipes.pBuildFeatures);
      pass.setBindGroup(0, t.bgBuildFeatures);
      pass.dispatchWorkgroups(wgBodies);
    }

    pass.setPipeline(this.pipes.pNnEncode);
    pass.setBindGroup(0, t.bgNnEncode);
    pass.dispatchWorkgroups(t.numBodies);

    pass.setPipeline(this.pipes.pNnUpdate);
    pass.setBindGroup(0, t.bgNnUpdate);
    pass.dispatchWorkgroups(t.numBodies);

    pass.setPipeline(this.pipes.pNnScale);
    pass.setBindGroup(0, t.bgNnScale);
    pass.dispatchWorkgroups(t.numGroups);

    if (singleWg) {
      pass.setPipeline(this.pipes.pApplyCommitSingleWg);
      pass.setBindGroup(0, t.bgApplyCommitSingleWg);
      pass.dispatchWorkgroups(1);
    } else {
      pass.setPipeline(this.pipes.pApplyCheck);
      pass.setBindGroup(0, t.bgApplyCheck);
      pass.dispatchWorkgroups(wgBodies);

      pass.setPipeline(this.pipes.pCommitHistory);
      pass.setBindGroup(0, t.bgCommitHistory);
      pass.dispatchWorkgroups(wgBodiesOrGroups);
    }
  }

  /**
   * Post-solve rigid -> sleeping-deformable wake pass (runs once per substep on converged
   * bodyPose vs bodyPosePrev right before `encodeFinalizeInPass`, only when `sleeping.enabled`).
   */
  encodeWakeDeformablesInPass(
    pass: GPUComputePassEncoder,
    candPin: GPUBuffer,
    vertProps: GPUBuffer,
    bodyRanges: GPUBuffer,
    wakeSticky: GPUBuffer,
    numVerts: number,
  ): void {
    const t = this.topo;
    if (!t || numVerts === 0 || (t.numShapes === 0 && t.numAttachments === 0)) return;

    if (t.numShapes > 0) {
      this.encodeSyncShapesInPass(pass);
      if (
        t.bgWakeShapesCandRef !== candPin ||
        t.bgWakeShapesBodyRangesRef !== bodyRanges ||
        t.bgWakeShapesStickyRef !== wakeSticky
      ) {
        t.bgWakeShapesCandRef = candPin;
        t.bgWakeShapesBodyRangesRef = bodyRanges;
        t.bgWakeShapesStickyRef = wakeSticky;
        t.bgWakeShapes = this.device.createBindGroup({
          layout: this.pipes.pWakeShapes.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.uWake } },
            { binding: 1, resource: { buffer: candPin } },
            { binding: 2, resource: { buffer: vertProps } },
            { binding: 3, resource: { buffer: t.shapeWorld } },
            { binding: 4, resource: { buffer: bodyRanges } },
            { binding: 5, resource: { buffer: wakeSticky } },
          ],
        });
      }
      pass.setPipeline(this.pipes.pWakeShapes);
      pass.setBindGroup(0, t.bgWakeShapes!);
      pass.dispatchWorkgroups(Math.ceil(numVerts / 64));
    }

    if (t.numAttachments > 0) {
      if (t.bgWakeAttachmentsCandRef !== candPin || t.bgWakeAttachmentsStickyRef !== wakeSticky) {
        t.bgWakeAttachmentsCandRef = candPin;
        t.bgWakeAttachmentsStickyRef = wakeSticky;
        t.bgWakeAttachments = this.device.createBindGroup({
          layout: this.pipes.pWakeAttachments.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.uWake } },
            { binding: 1, resource: { buffer: candPin } },
            { binding: 2, resource: { buffer: t.bodyPose } },
            { binding: 3, resource: { buffer: t.bodyPosePrev } },
            { binding: 4, resource: { buffer: t.attachments } },
            { binding: 5, resource: { buffer: wakeSticky } },
          ],
        });
      }
      pass.setPipeline(this.pipes.pWakeAttachments);
      pass.setBindGroup(0, t.bgWakeAttachments!);
      pass.dispatchWorkgroups(Math.ceil(t.numAttachments / 64));
    }
  }

  encodeFinalizeInPass(pass: GPUComputePassEncoder): void {
    const t = this.topo;
    if (!t || t.numBodies === 0) return;
    pass.setPipeline(this.pipes.pFinalize);
    pass.setBindGroup(0, t.bgFinalize);
    pass.dispatchWorkgroups(Math.ceil(t.numBodies / 64));
  }

  /** Non-blocking copy into a free ring slot at the end of a frame's command encoder. */
  encodeRingReadbackCopy(encoder: GPUCommandEncoder, stepCount = 0, simTime = 0): void {
    const t = this.topo;
    if (!t || t.numBodies === 0) return;
    // If multiple encodeSubsteps calls share the same encoder, overwrite the already-reserved slot
    // instead of leaking a second pending slot.
    if (t.ringCopySlot >= 0) {
      const slot = t.ringCopySlot;
      encoder.copyBufferToBuffer(t.bodyReadback, 0, t.ringBufs[slot], 0, t.numBodies * 64);
      t.ringStepCount[slot] = stepCount;
      t.ringSimTime[slot] = simTime;
      return;
    }
    // Allow at most 1 in-flight mapAsync
    for (let k = 0; k < RING_SLOTS; k++) {
      if (t.ringState[k] === 2) return;
    }
    for (let i = 0; i < RING_SLOTS; i++) {
      if (t.ringState[i] !== 0) continue;
      encoder.copyBufferToBuffer(t.bodyReadback, 0, t.ringBufs[i], 0, t.numBodies * 64);
      t.ringStepCount[i] = stepCount;
      t.ringSimTime[i] = simTime;
      t.ringState[i] = 1;
      t.ringCopySlot = i;
      return;
    }
  }

  /** Call immediately after `device.queue.submit([cmd])` to trigger non-blocking async map. */
  scheduleRingMap(): void {
    const t = this.topo;
    if (!t || t.ringCopySlot < 0) return;
    const slot = t.ringCopySlot;
    t.ringCopySlot = -1;
    t.ringState[slot] = 2;
    const buf = t.ringBufs[slot];
    const expectedTopo = t;
    const stampedStep = t.ringStepCount[slot];
    const stampedTime = t.ringSimTime[slot];
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.disposed || this.topo !== expectedTopo) {
          try {
            buf.unmap();
          } catch {
            // Buffer already destroyed
          }
          return;
        }
        const view = new Float32Array(buf.getMappedRange(), 0, expectedTopo.numBodies * 16);
        expectedTopo.latestStates.set(view);
        expectedTopo.latestStepCount = stampedStep;
        expectedTopo.latestSimTime = stampedTime;
        expectedTopo.latestSeq += 1;
        buf.unmap();
        expectedTopo.ringState[slot] = 0;
      })
      .catch(() => {
        if (this.topo === expectedTopo) {
          expectedTopo.ringState[slot] = 0;
        }
      });
  }

  /** Explicit async readback (for tests, diagnostics, and deterministic inspection). */
  async readBodyStatesNow(stepCount?: number, simTime?: number): Promise<Float32Array> {
    const t = this.topo;
    if (!t || t.numBodies === 0) return new Float32Array(0);
    const bytes = alignBufferSize(t.numBodies * 64);
    const staging = this.device.createBuffer({
      label: 'rigid-read-now',
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc = this.device.createCommandEncoder({ label: 'rigid-read-now-enc' });
    enc.copyBufferToBuffer(t.bodyReadback, 0, staging, 0, t.numBodies * 64);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(t.numBodies * 16);
    out.set(new Float32Array(staging.getMappedRange(), 0, t.numBodies * 16));
    staging.unmap();
    staging.destroy();
    t.latestStates.set(out);
    if (stepCount !== undefined) t.latestStepCount = stepCount;
    if (simTime !== undefined) t.latestSimTime = simTime;
    t.latestSeq += 1;
    return out;
  }

  getMaxRigidContactCapacity(): number {
    const maxBind = this.device.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    return Math.max(1024, Math.floor(maxBind / 96));
  }

  clearOverflowCounters(): void {
    const t = this.topo;
    if (!t) return;
    this.device.queue.writeBuffer(t.rigidContactMeta, 8, this.u32Zero2);
  }

  growContactBuffers(newPairCap: number, newContactCap: number): { pairCapacity: number; contactCapacity: number } {
    const t = this.topo;
    if (!t) return { pairCapacity: 0, contactCapacity: 0 };
    const maxContact = this.getMaxRigidContactCapacity();
    const maxPair = Math.max(1024, Math.floor((this.device.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024) / 8));
    const effPair = Math.max(t.pairCap, Math.min(maxPair, Math.floor(newPairCap)));
    const effContact = Math.max(t.contactCap, Math.min(maxContact, Math.floor(newContactCap)));
    if (effPair > t.pairCap) {
      this.retireBuffer(t.candidatePairs);
      t.candidatePairs = createStorageBuffer(this.device, 'rigid-candidatePairs', effPair * 8);
      t.pairCap = effPair;
      t.bgRigidContactCollidersRef = null;
      this.uniformsDirty = true;
    }
    if (effContact > t.contactCap) {
      this.retireBuffer(t.rigidContacts);
      t.rigidContacts = createStorageBuffer(this.device, 'rigid-contacts', effContact * 96);
      t.contactCap = effContact;
      t.bgRigidContactCollidersRef = null;
      this.uniformsDirty = true;
    }
    return { pairCapacity: t.pairCap, contactCapacity: t.contactCap };
  }

  async readContactDiagnostics(): Promise<{
    activeContacts: number;
    pairOverflow: number;
    contactOverflow: number;
    pairCapacity: number;
    contactCapacity: number;
  }> {
    const t = this.topo;
    if (!t || !t.rigidContactEnabled || t.numShapes === 0) {
      return {
        activeContacts: 0,
        pairOverflow: 0,
        contactOverflow: 0,
        pairCapacity: t?.pairCap ?? 0,
        contactCapacity: t?.contactCap ?? 0,
      };
    }
    const staging = this.device.createBuffer({
      label: 'rigid-contact-diag-read',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc = this.device.createCommandEncoder({ label: 'rigid-contact-diag-enc' });
    enc.copyBufferToBuffer(t.rigidContactMeta, 0, staging, 0, 16);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const u32 = new Uint32Array(staging.getMappedRange(), 0, 4);
    const activeContacts = Math.min(u32[1], t.contactCap);
    const pairOverflow = u32[2];
    const contactOverflow = u32[3];
    staging.unmap();
    staging.destroy();
    return {
      activeContacts,
      pairOverflow,
      contactOverflow,
      pairCapacity: t.pairCap,
      contactCapacity: t.contactCap,
    };
  }

  encodeOverflowCopyIfIdle(encoder: GPUCommandEncoder): RigidTopologyResources | null {
    const t = this.topo;
    if (this.disposed || !t || !t.rigidContactEnabled || t.numShapes === 0 || this.overflowPollInFlight) return null;
    this.overflowPollInFlight = true;
    encoder.copyBufferToBuffer(t.rigidContactMeta, 0, this.overflowStagingBuf, 0, 16);
    return t;
  }

  finishOverflowPollAsync(
    expectedTopo: RigidTopologyResources,
    onOverflow: (pairOv: number, contactOv: number, pairCap: number, contactCap: number) => void,
  ): void {
    this.overflowStagingBuf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.disposed) {
          try {
            this.overflowStagingBuf.unmap();
          } catch {
            // Buffer destroyed
          }
          this.overflowPollInFlight = false;
          return;
        }
        const u32 = new Uint32Array(this.overflowStagingBuf.getMappedRange(), 0, 4);
        const pairOv = u32[2];
        const contactOv = u32[3];
        this.overflowStagingBuf.unmap();
        this.overflowPollInFlight = false;
        if (this.topo === expectedTopo && (pairOv > 0 || contactOv > 0)) {
          onOverflow(pairOv, contactOv, expectedTopo.pairCap, expectedTopo.contactCap);
        }
      })
      .catch(() => {
        this.overflowPollInFlight = false;
      });
  }

  pollOverflowAsync(
    onOverflow: (pairOv: number, contactOv: number, pairCap: number, contactCap: number) => void,
  ): void {
    const enc = this.device.createCommandEncoder({ label: 'rigid-overflow-poll' });
    const topo = this.encodeOverflowCopyIfIdle(enc);
    if (!topo) return;
    this.device.queue.submit([enc.finish()]);
    this.finishOverflowPollAsync(topo, onOverflow);
  }

  private destroyTopology(retire = false): void {
    const t = this.topo;
    if (!t) return;
    this.topo = null;
    this.destroyTopologyResource(t, retire);
  }

  private destroyTopologyResource(t: RigidTopologyResources, retire: boolean): void {
    for (const b of [
      t.bodyPose,
      t.bodyPosePrev,
      t.bodyPoseRest,
      t.bodyInertiaPose,
      t.bodyVel,
      t.bodyExtWrench,
      t.bodyMassProps,
      t.bodyForceTorque,
      t.bodyReadback,
      t.jointMeta,
      t.jointControl,
      t.rigidShapes,
      t.shapeWorld,
      t.attachments,
      t.histRot,
      t.histData,
      t.gradBody,
      t.features,
      t.h0V,
      t.dirProp,
      t.objMeta,
      t.objStats,
      t.groupState,
      t.poolAtomic,
      t.graphRowPtr,
      t.graphColIdx,
      t.excludedRowPtr,
      t.excludedColIdx,
      t.candidatePairs,
      t.rigidContacts,
      t.rigidContactMeta,
      t.rigidIndirectArgs,
      ...t.ringBufs,
    ]) {
      if (retire) this.retireBuffer(b);
      else b.destroy();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.destroyTopology(false);
    for (const b of this.retiredBuffers) b.destroy();
    this.retiredBuffers = [];
    for (const b of [
      this.weightsBuf,
      this.uPredict,
      this.uJointAngles,
      this.uForces,
      this.uJoints,
      this.uSyncShapes,
      this.uPlaneContacts,
      this.uBroadphase,
      this.uNarrowphase,
      this.uContactsEval,
      this.uCoupling,
      this.uAttachments,
      this.uDatTruncate,
      this.uWake,
      this.uStepStart,
      this.uPre,
      this.uNn,
      this.uApply,
      this.uFinalize,
      this.dummyColliderBuf,
      this.overflowStagingBuf,
    ]) {
      b.destroy();
    }
  }
}

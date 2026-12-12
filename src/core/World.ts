/**
 * Public `World`, `ClothBody`, `SoftBody`, `Collider`, and `createWorld` implementation.
 * Renderer-independent, zero DOM dependency, SI units, explicit resource ownership.
 */

import {
  ClothPresets,
  ConfigValidationError,
  SoftBodyPresets,
  type AttachmentDescriptor,
  type AttachmentHandle,
  type BodyReadbackStream,
  type BodyReadbackStreamOptions,
  type BodyTelemetry,
  type ClothBody,
  type ClothDescriptor,
  type ClothMaterial,
  type Collider,
  type ColliderDescriptor,
  type ContactOptions,
  type DeformableBody,
  type GPUBufferViewSlice,
  type GrabAnchor,
  type GrabHandle,
  type GrabOptions,
  type JointDescriptor,
  type JointHandle,
  type JointTypeName,
  type KinematicTransformOptions,
  type PipelineGroupName,
  type QuatTuple,
  type RigidBody,
  type RigidBodyDescriptor,
  type RigidShapeDescriptor,
  type SleepingOptions,
  type SoftBody,
  type SoftBodyDescriptor,
  type SoftBodyMaterial,
  type SpringDescriptor,
  type SpringHandle,
  type StitchDescriptor,
  type StitchHandle,
  type Vec3Tuple,
  type World,
  type WorldDiagnostics,
  type WorldEvents,
  type WorldOptions,
  type WorldStats,
} from './types.ts';
import { resolveWeights, type ParsedNedoWeights } from './weights.ts';
import { loadDefaultWeights, loadRigidWeights } from '../weights/index.ts';
import { computeRigidMassProperties } from './rigidMass.ts';
import {
  JOINT_TYPE_BALL,
  JOINT_TYPE_DISTANCE,
  JOINT_TYPE_FIXED,
  JOINT_TYPE_PRISMATIC,
  JOINT_TYPE_REVOLUTE,
  SHAPE_TYPE_BOX,
  SHAPE_TYPE_CAPSULE,
  SHAPE_TYPE_SPHERE,
  createRigidHistory,
  quatRotateInv,
  type CpuAttachment,
  type CpuJoint,
  type CpuRigidScene,
  type CpuRigidShape,
  type Mat3,
} from './cpu/rigidRef.ts';
import type { PackedRigidWorldData, RigidBodyMigration, RigidJointMigration } from './gpu/RigidGpuPipeline.ts';
import {
  buildClothTopology,
  buildMeshGraphCSR,
  buildTetTopology,
  type ClothTopologyData,
  type TetTopologyData,
} from './mesh/topology.ts';
import { buildContactExclusionFilters, type StitchFilterEntry } from './mesh/filters.ts';
import { validateClothMaterial, validateSoftBodyMaterial } from './mesh/validate.ts';
import {
  computeLameParameters,
  computeStretchingCoefficients,
  createInitialHistory,
  evalAnalyticColliderSDF,
  stepCpuReference,
  type CpuAnalyticCollider,
  type CpuSceneState,
} from './cpu/CpuReferenceBackend.ts';
import { evalContactPotential } from './cpu/energyRef.ts';
import { requestInternalWebGPUDevice } from './gpu/deviceUtils.ts';
import { buildFlatBvh } from './gpu/bvhBuilder.ts';
import {
  GpuSolverBackend,
  type GpuStepUniforms,
  type GpuTriMeshColliderResource,
  type PackedWorldData,
  type SurvivingBodyCopy,
  type SurvivingGroupCopy,
} from './gpu/GpuSolverBackend.ts';

function normalizeQuat(q?: QuatTuple): [number, number, number, number] {
  if (!q) return [0, 0, 0, 1];
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(len > 1e-12)) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

function writeNormalizedQuatInPlace(
  out: [number, number, number, number] | Float32Array,
  q: QuatTuple,
): boolean {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  const nx = len > 1e-12 ? q[0] / len : 0;
  const ny = len > 1e-12 ? q[1] / len : 0;
  const nz = len > 1e-12 ? q[2] / len : 0;
  const nw = len > 1e-12 ? q[3] / len : 1;
  if (out[0] === nx && out[1] === ny && out[2] === nz && out[3] === nw) {
    return false;
  }
  out[0] = nx;
  out[1] = ny;
  out[2] = nz;
  out[3] = nw;
  return true;
}

const MAX_DEFORMABLE_BODIES = 4096;

function normalizeVec3(v: Vec3Tuple): [number, number, number] {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-12)) throw new ConfigValidationError(`Expected non-zero normal vector, got [${v.join(', ')}].`);
  return [v[0] / len, v[1] / len, v[2] / len];
}

function validateResetSnapshot(
  values: Float32Array | undefined,
  field: 'positions' | 'velocities',
  expected: number,
): void {
  if (values === undefined) return;
  if (values.length !== expected) {
    throw new ConfigValidationError(
      `DeformableBody.reset ${field} length (${values.length}) must equal vertexCount * 3 (${expected}).`,
    );
  }
  for (let i = 0; i < expected; i++) {
    if (!Number.isFinite(values[i])) {
      throw new ConfigValidationError(`DeformableBody.reset ${field}[${i}] must be finite (got ${values[i]}).`);
    }
  }
}

function validateCollisionBits(val: number | undefined, name: string): number {
  if (val === undefined) return 0xffff;
  if (!Number.isInteger(val) || val < 0 || val > 0xffff) {
    throw new ConfigValidationError(`${name} must be an integer in [0, 0xffff], got ${val}.`);
  }
  return val & 0xffff;
}

function packCollisionFilter(group: number, mask: number): number {
  return ((group & 0xffff) | ((mask & 0xffff) << 16)) >>> 0;
}

interface InternalBodyRecord {
  id: number;
  kind: 'cloth' | 'softbody';
  label?: string;
  solverGroup: number;
  userSolverGroup?: number;
  selfContact: boolean;
  restExclusionRadius: number;
  collisionGroup: number;
  collisionMask: number;
  vertexCount: number;
  vertOffset: number;
  tetOffset: number;
  enabled: boolean;
  renderExport: boolean;
  explicitRenderExport: boolean;
  embeddedSkinRefs: number;
  directRenderRefs: number;
  readbackStreamRefs: number;
  flagsDirty: boolean;
  wakeNeighborsPending: boolean;
  stateEpoch: number;
  aabbGpuEpoch: number;
  disposed: boolean;
  /** True once this body's state has been uploaded into live GPU or CPU solver buffers. */
  hasLiveState: boolean;
  /** Inclusive local vertex range with pending external force updates. */
  extForceDirtyMin: number;
  extForceDirtyMax: number;
  hasActiveExtForce: boolean;
  restPositions: Float32Array;
  /** Immutable creation-time initialPositions (never overwritten by readPositions() or stepping). */
  initialPositions: Float32Array;
  positions: Float32Array;
  velocities: Float32Array;
  masses: Float32Array;
  pinned: Uint8Array;
  pinTargets: Float32Array;
  prevPinTargets: Float32Array;
  movedPins: Uint32Array;
  /** Bit 0 (1): present in `movedPins`; Bit 1 (2): active for kinematic interpolation on next step. */
  pinMovedMark: Uint8Array;
  pinCapturedOnGpu: Uint8Array;
  movedPinCount: number;
  activeMovedPinCount: number;
  extForces: Float32Array;
  clothTopo?: ClothTopologyData;
  clothMat?: ClothMaterial;
  tetTopo?: TetTopologyData;
  tetMat?: SoftBodyMaterial;
  tetDensity?: Float32Array;
  tetStiffnessScale?: Float32Array;
}

interface PendingRangeImpulse {
  body: InternalBodyRecord;
  dvx: number;
  dvy: number;
  dvz: number;
}

const PATCH_OP_SET_PIN_EXPLICIT = 0;
const PATCH_OP_SET_PIN_CAPTURE = 1;
const PATCH_OP_UNPIN = 2;
const PATCH_OP_ADD_IMPULSE_VERT = 3;
const PATCH_OP_SET_MASS = 4;

interface InternalAnalyticCollider {
  id: number;
  type: 'plane' | 'sphere' | 'capsule' | 'box' | 'cylinder';
  label?: string;
  enabled: boolean;
  friction: number;
  p0: [number, number, number];
  p1: [number, number, number];
  prevP0: [number, number, number];
  prevP1: [number, number, number];
  quat: [number, number, number, number];
  prevQuat: [number, number, number, number];
  radius: number;
  collisionGroup: number;
  collisionMask: number;
  // Base local geometry for setTransform (capsule endpoints, plane unit normal)
  baseCapA?: [number, number, number];
  baseCapB?: [number, number, number];
  baseNormal?: [number, number, number];
  // Pre-allocated scratch endpoints for zero-alloc kinematicInterpolation across substeps
  interpStartP0: [number, number, number];
  interpStartP1: [number, number, number];
  interpStartQuat: [number, number, number, number];
  interpEndP0: [number, number, number];
  interpEndP1: [number, number, number];
  interpEndQuat: [number, number, number, number];
}

const FLAG_PINNED = 0x00000001;
const FLAG_INACTIVE = 0x00008000;
const FLAG_SKIP_EXPORT = 0x10000000;
const FLAG_DISABLED = 0x20000000;

function packVertexFlags(
  isSurf: boolean,
  selfContact: boolean,
  bodyIdx: number,
  solverGroup: number,
  isPinned: boolean,
  isInactive = false,
  isDisabled = false,
  skipExport = false,
): number {
  return (
    (isSurf ? 0x80000000 : 0) |
    (selfContact ? 0x40000000 : 0) |
    (isDisabled ? FLAG_DISABLED : 0) |
    (skipExport ? FLAG_SKIP_EXPORT : 0) |
    ((bodyIdx & 0x0fff) << 16) |
    (isInactive ? FLAG_INACTIVE : 0) |
    ((solverGroup & 0x3fff) << 1) |
    (isPinned ? FLAG_PINNED : 0)
  ) >>> 0;
}

interface InternalSpring {
  id: number;
  body: InternalBodyRecord;
  localVerts: [number, number, number, number];
  weights: [number, number, number, number];
  target: [number, number, number];
  prevTarget: [number, number, number];
  interpStart: [number, number, number];
  interpEnd: [number, number, number];
  moved: boolean;
  stiffness: number;
  maxForce: number;
  damping: number;
  enabled: boolean;
}

interface StepInterpWindow {
  stepOffset: number;
  totalSteps: number;
  movedCols: boolean;
  movedPins: boolean;
  movedSprings: boolean;
  isFirstBatch: boolean;
  isLastBatch: boolean;
}

interface InternalStitch {
  id: number;
  bodyA: InternalBodyRecord;
  localA: number;
  bodyB: InternalBodyRecord;
  localB0: number;
  localB1: number;
  ratio: number;
  stiffness: number;
  enabled: boolean;
}

interface InternalRigidShape {
  type: 'sphere' | 'box' | 'capsule';
  localPos: [number, number, number];
  localRot: [number, number, number, number];
  extents: [number, number, number];
  friction: number;
  ke: number;
  kd: number;
  margin: number;
}

interface InternalRigidBody {
  id: number;
  index: number;
  label?: string;
  kinematic: boolean;
  mass: number;
  invMass: number;
  com: [number, number, number];
  inertia: Mat3;
  invInertia: Mat3;
  angularDamping: number;
  pos: [number, number, number];
  rot: [number, number, number, number];
  restPos: [number, number, number];
  restRot: [number, number, number, number];
  linVel: [number, number, number];
  angVel: [number, number, number];
  initLinVel: [number, number, number];
  initAngVel: [number, number, number];
  extForce: [number, number, number];
  extTorque: [number, number, number];
  adaptiveScale: number;
  collisionGroup: number;
  collisionMask: number;
  userArticulation?: number;
  shapes: InternalRigidShape[];
  disposed: boolean;
  hasLiveState: boolean;
  posDirtySinceSync: boolean;
  rotDirtySinceSync: boolean;
  linVelDirtySinceSync: boolean;
  angVelDirtySinceSync: boolean;
}

interface InternalJoint {
  id: number;
  index: number;
  type: JointTypeName;
  typeCode: number;
  label?: string;
  parent: InternalRigidBody | null;
  child: InternalRigidBody;
  parentAnchor: [number, number, number];
  parentRot: [number, number, number, number];
  childAnchor: [number, number, number];
  childRot: [number, number, number, number];
  axis: [number, number, number];
  linearKe: number;
  angularKe: number;
  linearKd: number;
  angularKd: number;
  limitLower: number;
  limitUpper: number;
  limitKe: number;
  limitKd: number;
  targetQ: number;
  targetQd: number;
  driveKe: number;
  driveKd: number;
  restAngle: number;
  collideConnected: boolean;
  enabled: boolean;
  disposed: boolean;
  hasLiveState: boolean;
}

interface InternalAttachment {
  id: number;
  body: InternalRigidBody;
  deformable: InternalBodyRecord;
  localVertex: number;
  localPoint: [number, number, number];
  stiffness: number;
  damping: number;
  enabled: boolean;
  disposed: boolean;
}

const RESOLVED_RIGID_DEFAULTS = {
  iterations: 10,
  scaleBy: 'world' as 'world' | 'articulation',
  historyAtStepStart: 'carry' as 'carry' | 'clear' | 'keep_scale' | 'reset_scale',
  contactStiffness: 30_000,
  contactDamping: 0,
  contactMargin: 0.0025,
  rigidContact: true,
  contactDetectionMargin: 0.01,
  contactCapacity: 4096,
};

const RESOLVED_CONTACT_DEFAULTS: Required<ContactOptions> = {
  dat: true,
  datGamma: 0.85,
  tetInversionGuard: true,
  tetMinJacobian: 0.05,
  selfContact: true,
  refreshMode: 'dat-exact',
  queryRadius: 0.01,
  clothContactRadius: 0.002,
  clothContactStiffness: 1000.0,
  bodyContactRadius: 0.002,
  bodyContactStiffness: 1000.0,
  analyticSurfaceContact: false,
  frictionEps: 0.01,
  edgeEps: 1e-5,
  filterRings: 1,
  restExclusionRadius: 0,
  vtPairCapacity: 65_536,
  eePairCapacity: 131_072,
};

export class NedoWorld implements World {
  readonly device: GPUDevice | null;
  readonly backend: 'webgpu' | 'cpu-ref';
  readonly precision: 'fp32' | 'f16';
  readonly fixedDt: number;

  private readonly ownsDevice: boolean;
  private readonly weights: ParsedNedoWeights;
  private readonly rigidWeights: ParsedNedoWeights | null;
  private readonly gpu: GpuSolverBackend | null;

  private _simTime = 0;
  private _stepCount = 0;
  private _accumulator = 0;
  private _isDisposed = false;
  private _lastSubstepCount = 0;
  private _lastEncodeMs = 0;
  private _contactOverflowCount = 0;
  private _overflowStepToken = 0;
  private _consumedOverflowToken = -1;
  private _rigidOverflowStepToken = 0;
  private _consumedRigidOverflowToken = -1;

  private gravity: [number, number, number];
  private maxSubsteps: number;
  private overloadPolicy: 'drop' | 'slowdown';
  private solverIterations: number;
  private initialization: 'adaptive' | 'inertial' | 'gravity';
  private kinematicInterpolation: boolean;
  private _lastNanEmittedStep = -1;
  private readonly tmInterpScratch = new Map<
    number,
    {
      startPos: [number, number, number];
      startQuat: [number, number, number, number];
      endPos: [number, number, number];
      endQuat: [number, number, number, number];
    }
  >();
  private contact: Required<ContactOptions>;
  private readonly rigidCfg: typeof RESOLVED_RIGID_DEFAULTS;
  private readonly sleepingCfg: Required<SleepingOptions>;
  private groupQuietTime: number[] = [];
  private groupSleeping: boolean[] = [];
  private groupWakeEpoch: number[] = [];
  private sleepPollEpochs = new Uint32Array(8);
  private sleepStepsSincePoll = 0;
  private gpuWakePendingSteps = 0;

  private nextId = 1;
  private bodies: InternalBodyRecord[] = [];
  private bodyHandleMap = new WeakMap<DeformableBody, InternalBodyRecord>();
  private analyticColliders: InternalAnalyticCollider[] = [];
  private triMeshColliders = new Map<number, GpuTriMeshColliderResource>();
  private springs: InternalSpring[] = [];
  private springHandleMap = new WeakMap<SpringHandle, InternalSpring>();
  private movedSpringCount = 0;
  private stitches: InternalStitch[] = [];
  private rigidBodies: InternalRigidBody[] = [];
  private rigidHandleMap = new WeakMap<RigidBody, InternalRigidBody>();
  private joints: InternalJoint[] = [];
  private attachments: InternalAttachment[] = [];

  private topologyDirty = false;
  private rigidTopologyDirty = false;
  private rigidExtWrenchDirty = false;
  private extForceDirty = false;
  private materialDirty = false;
  private collidersDirty = false;
  private constraintsDirty = false;
  private filtersDirty = false;
  private bodyFlagsDirty = false;
  private renderExportStale = false;

  // Coalesced zero-alloc GPU vertex-patch queue (pins, impulses, density mass updates)
  private patchOpsU32 = new Uint32Array(256 * 8);
  private patchOpsF32 = new Float32Array(this.patchOpsU32.buffer);
  private pendingPatchCount = 0;
  private pendingPinSlot = new Map<number, number>();
  private pendingImpulseSlot = new Map<number, number>();
  private pendingMassSlot = new Map<number, number>();
  private pendingRangeImpulses: PendingRangeImpulse[] = [];

  // CPU mirror state (used when backend === 'cpu-ref')
  private cpuState: CpuSceneState | null = null;
  private cpuRigidScene: CpuRigidScene | null = null;
  private rigidExtWrenchScratch = new Float32Array(0);
  private lastCpuGradRms: number[] = [];
  private lastCpuLogScale: [number, number, number][] = [];

  // Reusable packed CPU upload staging arrays (zero per-frame alloc)
  private extForceScratch = new Float32Array(256 * 4);
  private vertPropsScratch = new Float32Array(0);
  private clothMatScratch = new Float32Array(0);
  private hingeMatScratch = new Float32Array(0);
  private tetDataScratch = new Float32Array(0);
  private bodyParamsScratch = new Float32Array(0);
  private analyticScratch = new Float32Array(16 * 28);
  private analyticScratchU32 = new Uint32Array(this.analyticScratch.buffer);
  private springScratch = new Float32Array(64 * 16);
  private springScratchU32 = new Uint32Array(this.springScratch.buffer);
  private stitchScratch = new Float32Array(64 * 8);
  private stitchScratchU32 = new Uint32Array(this.stitchScratch.buffer);
  private readonly _stepExportOpts: { exportRender: boolean } = { exportRender: true };
  private readonly _stepInterpWindow: StepInterpWindow = {
    stepOffset: 0,
    totalSteps: 1,
    movedCols: false,
    movedPins: false,
    movedSprings: false,
    isFirstBatch: true,
    isLastBatch: true,
  };
  private readonly _gpuStepUniforms: GpuStepUniforms = {
    dt: 1 / 300,
    gravity: [0, -9.81, 0],
    initMode: 0,
    iterations: 5,
    dat: true,
    datGamma: 0.85,
    tetInversionGuard: true,
    tetMinJacobian: 0.05,
    selfContact: true,
    refreshMode: 'dat-exact',
    queryRadius: 0.01,
    clothContactRadius: 0.002,
    clothContactStiffness: 1000,
    bodyContactRadius: 0.002,
    maxBodyContactRadius: 0.002,
    bodyContactStiffness: 1000,
    analyticSurfaceContact: false,
    frictionEps: 0.01,
    edgeEps: 1e-5,
    numAnalyticColliders: 0,
    numPlaneColliders: 0,
    numNonPlaneColliders: 0,
    numSprings: 0,
    numStitches: 0,
    aabbPad: 0.06,
    sleepingEnabled: false,
    sleepSpeedThreshold: 0.01,
    rigidIterations: 10,
  };
  private sleepGroupMaxScratch = new Float32Array(8);
  private sleepGroupForceScratch = new Uint8Array(8);
  private sleepGroupEnabledScratch = new Uint8Array(8);
  private wakeVisitedScratch = new Uint8Array(8);
  private wakeQueueScratch = new Int32Array(8);
  private packedSurfFaces3 = new Uint32Array(0);
  private packedSurfEdges = new Uint32Array(0);
  private packedRestPos = new Float32Array(0);
  private packedVertRestExcl: Float32Array | undefined = undefined;
  private packedVertBodyIds: Uint32Array | undefined = undefined;
  private packedVertCount = 0;
  private packedNumGroups = 1;
  private packedClothFaceCount = 0;
  private packedHingeCount = 0;
  private packedTetCount = 0;

  private listeners = new Map<keyof WorldEvents, Set<(payload: unknown) => void>>();

  constructor(
    device: GPUDevice | null,
    ownsDevice: boolean,
    backend: 'webgpu' | 'cpu-ref',
    precision: 'fp32' | 'f16',
    weights: ParsedNedoWeights,
    options: WorldOptions,
    gpu: GpuSolverBackend | null,
    rigidWeights: ParsedNedoWeights | null = null,
  ) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.backend = backend;
    this.precision = precision;
    this.weights = weights;
    this.rigidWeights = rigidWeights;

    this.fixedDt = options.fixedDt ?? 1 / 300;
    this.maxSubsteps = options.maxSubsteps ?? 6;
    this.overloadPolicy = options.overloadPolicy ?? 'drop';
    this.solverIterations = options.solverIterations ?? 5;
    this.initialization = options.initialization ?? 'adaptive';
    this.kinematicInterpolation = options.kinematicInterpolation ?? false;
    this.gravity = options.gravity ? [options.gravity[0], options.gravity[1], options.gravity[2]] : [0, -9.81, 0];
    this.contact = { ...RESOLVED_CONTACT_DEFAULTS, ...(options.contact ?? {}) };
    const rOpt = typeof options.rigid === 'object' && options.rigid !== null ? options.rigid : {};
    this.rigidCfg = {
      iterations: rOpt.iterations ?? RESOLVED_RIGID_DEFAULTS.iterations,
      scaleBy: rOpt.scaleBy ?? RESOLVED_RIGID_DEFAULTS.scaleBy,
      historyAtStepStart: rOpt.historyAtStepStart ?? RESOLVED_RIGID_DEFAULTS.historyAtStepStart,
      contactStiffness: rOpt.contactStiffness ?? RESOLVED_RIGID_DEFAULTS.contactStiffness,
      contactDamping: rOpt.contactDamping ?? RESOLVED_RIGID_DEFAULTS.contactDamping,
      contactMargin: rOpt.contactMargin ?? RESOLVED_RIGID_DEFAULTS.contactMargin,
      rigidContact: rOpt.rigidContact ?? RESOLVED_RIGID_DEFAULTS.rigidContact,
      contactDetectionMargin: rOpt.contactDetectionMargin ?? RESOLVED_RIGID_DEFAULTS.contactDetectionMargin,
      contactCapacity: rOpt.contactCapacity ?? RESOLVED_RIGID_DEFAULTS.contactCapacity,
    };
    if (this.rigidCfg.iterations < 1 || this.rigidCfg.iterations > 100) {
      throw new ConfigValidationError(`rigid.iterations must be in [1, 100] (got ${this.rigidCfg.iterations}).`);
    }
    if (!Number.isFinite(this.rigidCfg.contactDetectionMargin) || this.rigidCfg.contactDetectionMargin < 0) {
      throw new ConfigValidationError(
        `rigid.contactDetectionMargin must be finite and >= 0 (got ${this.rigidCfg.contactDetectionMargin}).`,
      );
    }
    if (!Number.isInteger(this.rigidCfg.contactCapacity) || this.rigidCfg.contactCapacity < 1) {
      throw new ConfigValidationError(
        `rigid.contactCapacity must be an integer >= 1 (got ${this.rigidCfg.contactCapacity}).`,
      );
    }
    this.sleepingCfg = {
      enabled: options.sleeping?.enabled ?? false,
      speedThreshold: options.sleeping?.speedThreshold ?? 0.01,
      quietTime: options.sleeping?.quietTime ?? 0.5,
    };

    if (!(this.fixedDt > 0) || !Number.isFinite(this.fixedDt)) {
      throw new ConfigValidationError(`fixedDt must be finite and > 0 (got ${this.fixedDt}).`);
    }
    if (this.solverIterations < 1 || this.solverIterations > 100) {
      throw new ConfigValidationError(`solverIterations must be in [1, 100] (got ${this.solverIterations}).`);
    }
    if (this.maxSubsteps < 1) {
      throw new ConfigValidationError(`maxSubsteps must be >= 1 (got ${this.maxSubsteps}).`);
    }
    const ct = this.contact;
    if (!Number.isFinite(ct.bodyContactRadius) || ct.bodyContactRadius <= 0) {
      throw new ConfigValidationError(`contact.bodyContactRadius must be finite and > 0 (got ${ct.bodyContactRadius}).`);
    }
    if (!Number.isFinite(ct.clothContactRadius) || ct.clothContactRadius <= 0) {
      throw new ConfigValidationError(`contact.clothContactRadius must be finite and > 0 (got ${ct.clothContactRadius}).`);
    }
    if (!Number.isFinite(ct.queryRadius) || ct.queryRadius < 0) {
      throw new ConfigValidationError(`contact.queryRadius must be finite and >= 0 (got ${ct.queryRadius}).`);
    }
    if (!Number.isFinite(ct.bodyContactStiffness) || ct.bodyContactStiffness < 0) {
      throw new ConfigValidationError(`contact.bodyContactStiffness must be finite and >= 0 (got ${ct.bodyContactStiffness}).`);
    }
    if (!Number.isFinite(ct.clothContactStiffness) || ct.clothContactStiffness < 0) {
      throw new ConfigValidationError(`contact.clothContactStiffness must be finite and >= 0 (got ${ct.clothContactStiffness}).`);
    }
    if (!Number.isFinite(ct.frictionEps) || ct.frictionEps <= 0) {
      throw new ConfigValidationError(`contact.frictionEps must be finite and > 0 (got ${ct.frictionEps}).`);
    }
    if (!Number.isFinite(ct.edgeEps) || ct.edgeEps <= 0) {
      throw new ConfigValidationError(`contact.edgeEps must be finite and > 0 (got ${ct.edgeEps}).`);
    }
    if (!Number.isFinite(ct.datGamma) || ct.datGamma <= 0 || ct.datGamma > 1) {
      throw new ConfigValidationError(`contact.datGamma must be finite and in (0, 1] (got ${ct.datGamma}).`);
    }
    if (!Number.isFinite(ct.tetMinJacobian) || ct.tetMinJacobian <= 0 || ct.tetMinJacobian >= 1) {
      throw new ConfigValidationError(`contact.tetMinJacobian must be finite and in (0, 1) (got ${ct.tetMinJacobian}).`);
    }
    if (!Number.isInteger(ct.filterRings) || ct.filterRings < 0) {
      throw new ConfigValidationError(`contact.filterRings must be an integer >= 0 (got ${ct.filterRings}).`);
    }
    if (!Number.isFinite(ct.restExclusionRadius) || ct.restExclusionRadius < 0) {
      throw new ConfigValidationError(`contact.restExclusionRadius must be finite and >= 0 (got ${ct.restExclusionRadius}).`);
    }
    if (!Number.isInteger(ct.vtPairCapacity) || ct.vtPairCapacity < 1) {
      throw new ConfigValidationError(`contact.vtPairCapacity must be an integer >= 1 (got ${ct.vtPairCapacity}).`);
    }
    if (!Number.isInteger(ct.eePairCapacity) || ct.eePairCapacity < 1) {
      throw new ConfigValidationError(`contact.eePairCapacity must be an integer >= 1 (got ${ct.eePairCapacity}).`);
    }
    if (!Number.isFinite(this.sleepingCfg.speedThreshold) || this.sleepingCfg.speedThreshold < 0) {
      throw new ConfigValidationError(`sleeping.speedThreshold must be finite and >= 0 (got ${this.sleepingCfg.speedThreshold}).`);
    }
    if (!Number.isFinite(this.sleepingCfg.quietTime) || this.sleepingCfg.quietTime < 0) {
      throw new ConfigValidationError(`sleeping.quietTime must be finite and >= 0 (got ${this.sleepingCfg.quietTime}).`);
    }

    this.gpu = gpu;

    if (device) {
      device.lost.then((info) => {
        if (!this._isDisposed) {
          this.emit('deviceLost', {
            reason: info.reason ?? 'unknown',
            message: info.message || 'WebGPU device lost.',
          });
        }
      });
    }
  }

  get simTime(): number { return this._simTime; }
  get stepCount(): number { return this._stepCount; }
  get isDisposed(): boolean { return this._isDisposed; }

  /** Internal accessor for renderer adapters (`nedo-web-sim/three`, `nedo-web-sim/webgl`). */
  get _gpuBackend(): GpuSolverBackend | null {
    return this.gpu;
  }

  /** Internal helper to resolve a body's current global vertex/tet offsets (ensuring topology is built). */
  _getBodyOffsets(body: DeformableBody): { vertOffset: number; tetOffset: number; vertexCount: number; tetCount: number } {
    this.ensureTopologyBuilt();
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed) throw new ConfigValidationError('Body does not belong to this World or was disposed.');
    return {
      vertOffset: rec.vertOffset,
      tetOffset: rec.tetOffset,
      vertexCount: rec.vertexCount,
      tetCount: rec.tetTopo?.numTets ?? 0,
    };
  }

  /** Internal helper for renderer bindings needing local tetrahedra indices for CPU/WebGL barycentric skinning. */
  _getBodyTetrahedra(body: DeformableBody): Uint32Array | null {
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed || !rec.tetTopo) return null;
    return rec.tetTopo.tets;
  }

  /** Internal synchronous position copy for CPU-ref renderer bindings. */
  _readBodyPositionsSync(body: DeformableBody, out: Float32Array): Float32Array {
    this.ensureTopologyBuilt();
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed) throw new ConfigValidationError('Body does not belong to this World or was disposed.');
    if (this.cpuState) {
      out.set(this.cpuState.positions.subarray(rec.vertOffset * 3, (rec.vertOffset + rec.vertexCount) * 3));
    } else {
      out.set(rec.positions);
    }
    return out;
  }

  private assertNotDisposed(): void {
    if (this._isDisposed) {
      throw new ConfigValidationError('Cannot operate on a disposed World.');
    }
  }

  on<K extends keyof WorldEvents>(event: K, listener: (payload: WorldEvents[K]) => void): () => void {
    let set = this.listeners.get(event);
    if (!set) {
      set = new Set();
      this.listeners.set(event, set);
    }
    const fn = listener as (payload: unknown) => void;
    set.add(fn);
    return () => set!.delete(fn);
  }

  private emit<K extends keyof WorldEvents>(event: K, payload: WorldEvents[K]): void {
    const set = this.listeners.get(event);
    if (!set) return;
    for (const cb of set) cb(payload);
  }

  setGravity(gravity: Vec3Tuple): void {
    this.assertNotDisposed();
    this.gravity[0] = gravity[0];
    this.gravity[1] = gravity[1];
    this.gravity[2] = gravity[2];
    this.wakeAll();
  }

  private isBodyRenderExportActive(rec: InternalBodyRecord): boolean {
    if (rec.readbackStreamRefs > 0) return true;
    if (rec.explicitRenderExport) return rec.renderExport;
    if (rec.embeddedSkinRefs > 0 && rec.directRenderRefs === 0) return false;
    return rec.renderExport;
  }

  private flushRenderExportImmediate(activeEncoder?: GPUCommandEncoder): void {
    if (!this.gpu || !this.device || !this.gpu.hasTopology || this.topologyDirty) return;
    if (activeEncoder) {
      this.syncDynamicStateToBackend(activeEncoder);
      this.gpu.encodeRenderExport(activeEncoder, true);
      this.renderExportStale = false;
      return;
    }
    const enc = this.device.createCommandEncoder({ label: 'nedo-refresh-export' });
    this.syncDynamicStateToBackend(enc);
    this.gpu.encodeRenderExport(enc, true);
    this.device.queue.submit([enc.finish()]);
    this.gpu.schedulePostSubmitTasks();
    this.renderExportStale = false;
  }

  /** @internal Zero-alloc fast-path check to flush pending deformable topology rebuilds before encoding Three.js passes. */
  _ensureTopologyBuilt(): void {
    if (this.topologyDirty) {
      this.ensureTopologyBuilt();
    }
  }

  /** @internal Called by `nedo-web-sim/three` bindings so embedded-only bodies skip redundant packed export. */
  _registerThreeBindingConsumer(body: DeformableBody, kind: 'embedded' | 'direct', activeEncoder?: GPUCommandEncoder): void {
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed) return;
    const prev = this.isBodyRenderExportActive(rec);
    if (kind === 'embedded') rec.embeddedSkinRefs++;
    else rec.directRenderRefs++;
    const nowActive = this.isBodyRenderExportActive(rec);
    if (nowActive !== prev) {
      rec.flagsDirty = true;
      this.bodyFlagsDirty = true;
      if (nowActive && rec.hasLiveState) {
        this.flushRenderExportImmediate(activeEncoder);
      }
    }
  }

  /** @internal */
  _unregisterThreeBindingConsumer(body: DeformableBody, kind: 'embedded' | 'direct', activeEncoder?: GPUCommandEncoder): void {
    const rec = this.bodyHandleMap.get(body);
    if (!rec) return;
    const prev = this.isBodyRenderExportActive(rec);
    if (kind === 'embedded') rec.embeddedSkinRefs = Math.max(0, rec.embeddedSkinRefs - 1);
    else rec.directRenderRefs = Math.max(0, rec.directRenderRefs - 1);
    if (!rec.disposed && this.isBodyRenderExportActive(rec) !== prev) {
      rec.flagsDirty = true;
      this.bodyFlagsDirty = true;
      if (this.isBodyRenderExportActive(rec) && rec.hasLiveState) {
        this.flushRenderExportImmediate(activeEncoder);
      }
    }
  }

  /** @internal Called by `nedo-web-sim/webgl` AsyncReadbackBridge so packed export stays live even when renderExport: false. */
  _registerReadbackStreamConsumer(body: DeformableBody, activeEncoder?: GPUCommandEncoder): void {
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed) return;
    const prev = this.isBodyRenderExportActive(rec);
    rec.readbackStreamRefs++;
    const nowActive = this.isBodyRenderExportActive(rec);
    if (nowActive !== prev) {
      rec.flagsDirty = true;
      this.bodyFlagsDirty = true;
      if (nowActive && rec.hasLiveState) {
        this.flushRenderExportImmediate(activeEncoder);
      }
    }
  }

  /** @internal */
  _unregisterReadbackStreamConsumer(body: DeformableBody): void {
    const rec = this.bodyHandleMap.get(body);
    if (!rec) return;
    const prev = this.isBodyRenderExportActive(rec);
    rec.readbackStreamRefs = Math.max(0, rec.readbackStreamRefs - 1);
    if (!rec.disposed && this.isBodyRenderExportActive(rec) !== prev) {
      rec.flagsDirty = true;
      this.bodyFlagsDirty = true;
    }
  }

  /** @internal Advance fixed-step accumulator without stepping yet (used by batched ThreeSyncGroup). */
  _consumeFrameSubsteps(frameDt: number): number {
    this.assertNotDisposed();
    if (!(frameDt > 0) || !Number.isFinite(frameDt)) return 0;
    const clampedDt = Math.min(frameDt, 0.1);
    this._accumulator += clampedDt;
    let substeps = Math.floor(this._accumulator / this.fixedDt);
    if (substeps > this.maxSubsteps) {
      substeps = this.maxSubsteps;
      if (this.overloadPolicy === 'drop') {
        this._accumulator = 0;
      } else {
        this._accumulator -= substeps * this.fixedDt;
      }
    } else {
      this._accumulator -= substeps * this.fixedDt;
    }
    if (substeps === 0) this._lastSubstepCount = 0;
    return substeps;
  }

  /**
   * @internal Encode a WebGPU step batch (<= 16 substeps) + overflow copies into a caller-owned
   * encoder so `ThreeSyncGroup` can append skinning, copies, and AABB polling in ONE `queue.submit()`.
   * Returns a post-submit callback that must be invoked right after `queue.submit()`.
   */
  _encodeStepIntoWithMonitoring(
    encoder: GPUCommandEncoder,
    count: number,
    interpWindow?: StepInterpWindow | null,
  ): () => void {
    this.encodeStepInternal(encoder, count, undefined, interpWindow ?? null, true);
    if (!this.gpu || !this.device) return () => {};
    const defOvCaps =
      this.gpu.hasTopology ? this.gpu.encodeOverflowCopyIfIdle(encoder) : null;
    const defToken = this._overflowStepToken;
    const rigPipe =
      this.rigidCfg.rigidContact && this.rigidBodies.length > 0 ? this.gpu.getRigidPipeline() : null;
    const rigOvTopo = rigPipe ? rigPipe.encodeOverflowCopyIfIdle(encoder) : null;
    const rigToken = this._rigidOverflowStepToken;

    return () => {
      if (!this.gpu || this._isDisposed) return;
      this.gpu.schedulePostSubmitTasks();
      if (defOvCaps) {
        this.gpu.finishOverflowPollAsync(defOvCaps, (vtOv, eeOv, vtCap, eeCap, nanDetected) => {
          if (nanDetected) {
            this.emitNanOnce();
          }
          if (vtOv > 0 || eeOv > 0) {
            this.consumeOverflowIncident(defToken, vtOv, eeOv, vtCap, eeCap, nanDetected);
          }
        });
      }
      if (rigPipe && rigOvTopo) {
        rigPipe.finishOverflowPollAsync(rigOvTopo, (pairOv, contactOv, pairCap, contactCap) => {
          this.consumeRigidOverflowIncident(rigToken, pairOv, contactOv, pairCap, contactCap);
        });
      }
      if (this.sleepingCfg.enabled && this.gpu.hasTopology) {
        if (this.gpuWakePendingSteps > 0) {
          this.gpuWakePendingSteps = Math.max(0, this.gpuWakePendingSteps - count);
        }
        this.sleepStepsSincePoll += count;
        if (this.sleepStepsSincePoll >= 10) {
          const elapsed = this.sleepStepsSincePoll * this.fixedDt;
          const epochCount = this.snapshotSleepPollEpochs();
          const launched = this.gpu.pollBodyMaxSpeedsAsync((speeds, wokeFlags) => {
            this.updateSleepFromBodySpeeds(speeds, elapsed, wokeFlags, epochCount);
          });
          if (launched) {
            this.sleepStepsSincePoll = 0;
          }
        }
      }
    };
  }

  /**
   * @internal Execute `count` WebGPU substeps (preserving `kinematicInterpolation` smoothly across
   * `count > 16` chunk boundaries) and invoke `onFinalEncoder(enc)` on the final batch's encoder
   * right before `queue.submit()`, returning the post-submit monitor callback.
   */
  _stepAndSyncWebGPU(count: number, onFinalEncoder: (encoder: GPUCommandEncoder) => void): () => void {
    this.assertNotDisposed();
    if (!this.gpu || !this.device || count <= 0) return () => {};
    if (this.bodies.length === 0 && this.rigidBodies.length === 0) return () => {};
    if (this.allGroupsSleeping()) {
      const enc = this.device.createCommandEncoder({ label: 'nedo-step-and-sync-sleep' });
      if (this.bodyFlagsDirty && this.gpu.hasTopology) {
        this.syncDynamicStateToBackend(enc);
      }
      onFinalEncoder(enc);
      this.device.queue.submit([enc.finish()]);
      this._stepCount += count;
      this._simTime += count * this.fixedDt;
      this._lastSubstepCount = 0;
      this._lastEncodeMs = 0;
      return () => {};
    }

    const movedCols = this.hasMovedColliders();
    const movedPins = this.hasMovedPins();
    const movedSprings = this.hasMovedSprings();
    const useMultiInterp = count > 1 && this.kinematicInterpolation && (movedCols || movedPins || movedSprings);
    if (useMultiInterp) {
      if (movedCols) this.snapshotColliderInterpEndpoints();
      if (movedSprings) this.snapshotSpringInterpEndpoints();
    }

    let offset = 0;
    let remaining = count;
    let finalPostSubmit: () => void = () => {};
    while (remaining > 0) {
      const batch = Math.min(remaining, 16);
      const isFirstBatch = offset === 0;
      const isLastBatch = remaining === batch;
      const win = this._stepInterpWindow;
      win.stepOffset = offset;
      win.totalSteps = count;
      win.movedCols = movedCols;
      win.movedPins = movedPins;
      win.movedSprings = movedSprings;
      win.isFirstBatch = isFirstBatch;
      win.isLastBatch = isLastBatch;
      const enc = this.device.createCommandEncoder({ label: isLastBatch ? 'nedo-step-and-sync' : 'nedo-world-step' });
      if (isLastBatch) {
        finalPostSubmit = this._encodeStepIntoWithMonitoring(enc, batch, win);
        onFinalEncoder(enc);
        this.device.queue.submit([enc.finish()]);
      } else {
        this._stepExportOpts.exportRender = false;
        this.encodeStepInternal(enc, batch, this._stepExportOpts, win, false);
        this.device.queue.submit([enc.finish()]);
        this.gpu.schedulePostSubmitTasks();
      }
      offset += batch;
      remaining -= batch;
    }
    return finalPostSubmit;
  }

  private syncCpuBodyFlags(b: InternalBodyRecord): void {
    if (!this.cpuState || !b.hasLiveState) return;
    const isDisabled = b.enabled ? 0 : 1;
    const isInactive = !b.enabled || (this.sleepingCfg.enabled && Boolean(this.groupSleeping[b.solverGroup])) ? 1 : 0;
    const end = b.vertOffset + b.vertexCount;
    if (this.cpuState.inactive) this.cpuState.inactive.fill(isInactive, b.vertOffset, end);
    if (this.cpuState.disabled) this.cpuState.disabled.fill(isDisabled, b.vertOffset, end);
    b.flagsDirty = false;
  }

  private snapshotSleepPollEpochs(): number {
    const n = Math.max(this.packedNumGroups, this.groupWakeEpoch.length);
    if (this.sleepPollEpochs.length < n) {
      this.sleepPollEpochs = new Uint32Array(Math.max(n, this.sleepPollEpochs.length * 2));
    }
    for (let g = 0; g < n; g++) {
      this.sleepPollEpochs[g] = this.groupWakeEpoch[g] ?? 0;
    }
    return n;
  }

  wakeAll(): void {
    let changed = false;
    const n = Math.max(this.packedNumGroups, this.groupSleeping.length);
    while (this.groupWakeEpoch.length < n) this.groupWakeEpoch.push(0);
    for (let g = 0; g < n; g++) {
      this.groupWakeEpoch[g] = (this.groupWakeEpoch[g] + 1) >>> 0;
    }
    for (let g = 0; g < this.groupSleeping.length; g++) {
      if (this.groupSleeping[g]) {
        this.groupSleeping[g] = false;
        changed = true;
      }
      this.groupQuietTime[g] = 0;
    }
    this.sleepStepsSincePoll = 0;
    if (changed) {
      for (let i = 0; i < this.bodies.length; i++) {
        const b = this.bodies[i];
        b.flagsDirty = true;
        if (this.cpuState && b.hasLiveState) this.syncCpuBodyFlags(b);
      }
      this.bodyFlagsDirty = true;
    }
  }

  private wakeGroup(groupId: number): void {
    if (groupId < 0) return;

    // Fast path when no stitches exist (zero extra scans)
    if (this.stitches.length === 0) {
      while (this.groupWakeEpoch.length <= groupId) this.groupWakeEpoch.push(0);
      this.groupWakeEpoch[groupId] = (this.groupWakeEpoch[groupId] + 1) >>> 0;
      if (groupId < this.groupSleeping.length) {
        const wasSleeping = this.groupSleeping[groupId];
        this.groupSleeping[groupId] = false;
        this.groupQuietTime[groupId] = 0;
        if (wasSleeping) {
          for (let i = 0; i < this.bodies.length; i++) {
            const b = this.bodies[i];
            if (b.solverGroup === groupId) {
              b.flagsDirty = true;
              if (this.cpuState && b.hasLiveState) this.syncCpuBodyFlags(b);
            }
          }
          this.bodyFlagsDirty = true;
        }
      }
      return;
    }

    // Transitively wake all solver groups connected through active enabled stitches
    let maxG = Math.max(groupId, this.packedNumGroups - 1, this.groupSleeping.length - 1);
    for (let s = 0; s < this.stitches.length; s++) {
      const st = this.stitches[s];
      if (st.bodyA.solverGroup > maxG) maxG = st.bodyA.solverGroup;
      if (st.bodyB.solverGroup > maxG) maxG = st.bodyB.solverGroup;
    }
    const numG = maxG + 1;
    if (this.wakeVisitedScratch.length < numG) {
      const cap = Math.max(numG, this.wakeVisitedScratch.length * 2);
      this.wakeVisitedScratch = new Uint8Array(cap);
      this.wakeQueueScratch = new Int32Array(cap);
    }
    const visited = this.wakeVisitedScratch;
    const queue = this.wakeQueueScratch;
    visited.fill(0, 0, numG);

    let head = 0;
    let tail = 0;
    visited[groupId] = 1;
    queue[tail++] = groupId;

    while (head < tail) {
      const curG = queue[head++];
      for (let s = 0; s < this.stitches.length; s++) {
        const st = this.stitches[s];
        if (!st.enabled || st.stiffness <= 0 || !st.bodyA.enabled || !st.bodyB.enabled) continue;
        const gA = st.bodyA.solverGroup;
        const gB = st.bodyB.solverGroup;
        if (gA === curG && gB >= 0 && visited[gB] === 0) {
          visited[gB] = 1;
          queue[tail++] = gB;
        } else if (gB === curG && gA >= 0 && visited[gA] === 0) {
          visited[gA] = 1;
          queue[tail++] = gA;
        }
      }
    }

    while (this.groupWakeEpoch.length < numG) this.groupWakeEpoch.push(0);
    let anyWokenFromSleep = false;
    for (let k = 0; k < tail; k++) {
      const g = queue[k];
      this.groupWakeEpoch[g] = (this.groupWakeEpoch[g] + 1) >>> 0;
      if (g < this.groupSleeping.length) {
        if (this.groupSleeping[g]) anyWokenFromSleep = true;
        this.groupSleeping[g] = false;
        this.groupQuietTime[g] = 0;
      }
    }
    if (anyWokenFromSleep) {
      for (let i = 0; i < this.bodies.length; i++) {
        const b = this.bodies[i];
        if (b.solverGroup >= 0 && b.solverGroup < numG && visited[b.solverGroup] !== 0) {
          b.flagsDirty = true;
          if (this.cpuState && b.hasLiveState) this.syncCpuBodyFlags(b);
        }
      }
      this.bodyFlagsDirty = true;
    }
  }

  /** @internal Monotonic epoch incremented on body reset/enable transitions (used by ThreeSyncGroup stale-AABB guard). */
  _getBodyStateEpoch(bodyId: number): number {
    for (let i = 0; i < this.bodies.length; i++) {
      if (this.bodies[i].id === bodyId) return this.bodies[i].stateEpoch;
    }
    return 0;
  }

  /** @internal True once GPU `reduce_body_aabbs` has actually executed for this body's current `stateEpoch`. */
  _isBodyAabbReady(bodyId: number): boolean {
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (b.id === bodyId) return b.enabled && b.aabbGpuEpoch === b.stateEpoch;
    }
    return false;
  }

  private wakeCpuNeighborsOf(target: InternalBodyRecord): void {
    const st = this.cpuState;
    if (!st || !this.sleepingCfg.enabled || !target.hasLiveState) return;
    const pos = st.positions;
    const pad = Math.max(this.contact.queryRadius, this.contact.bodyContactRadius) + 0.05;
    let tMinX = Infinity, tMinY = Infinity, tMinZ = Infinity;
    let tMaxX = -Infinity, tMaxY = -Infinity, tMaxZ = -Infinity;
    const tEnd = target.vertOffset + target.vertexCount;
    for (let v = target.vertOffset; v < tEnd; v++) {
      const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
      if (x < tMinX) tMinX = x; if (x > tMaxX) tMaxX = x;
      if (y < tMinY) tMinY = y; if (y > tMaxY) tMaxY = y;
      if (z < tMinZ) tMinZ = z; if (z > tMaxZ) tMaxZ = z;
    }
    tMinX -= pad; tMinY -= pad; tMinZ -= pad;
    tMaxX += pad; tMaxY += pad; tMaxZ += pad;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (b === target || !b.enabled || !b.hasLiveState) continue;
      if (!this.groupSleeping[b.solverGroup]) continue;
      if (!((b.collisionGroup & target.collisionMask) !== 0 && (target.collisionGroup & b.collisionMask) !== 0)) continue;
      let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
      let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
      const bEnd = b.vertOffset + b.vertexCount;
      for (let v = b.vertOffset; v < bEnd; v++) {
        const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
        if (x < bMinX) bMinX = x; if (x > bMaxX) bMaxX = x;
        if (y < bMinY) bMinY = y; if (y > bMaxY) bMaxY = y;
        if (z < bMinZ) bMinZ = z; if (z > bMaxZ) bMaxZ = z;
      }
      if (bMaxX >= tMinX && bMinX <= tMaxX && bMaxY >= tMinY && bMinY <= tMaxY && bMaxZ >= tMinZ && bMinZ <= tMaxZ) {
        this.wakeGroup(b.solverGroup);
      }
    }
  }

  private wakeCpuOverlappingBodies(): void {
    const st = this.cpuState;
    const hasRigidShapes = Boolean(this.cpuRigidScene && this.cpuRigidScene.shapes.length > 0);
    const hasRigidAttachments = Boolean(this.cpuRigidScene && this.cpuRigidScene.attachments.length > 0);
    if (!st || !this.sleepingCfg.enabled || (this.bodies.length < 2 && !hasRigidShapes && !hasRigidAttachments)) return;
    let anySleeping = false;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (b.enabled && this.groupSleeping[b.solverGroup]) {
        anySleeping = true;
        break;
      }
    }
    if (!anySleeping) return;

    const dt = this.fixedDt;
    const speedThreshSq = this.sleepingCfg.speedThreshold * this.sleepingCfg.speedThreshold;
    const wakeDistSq = Math.max(1e-10, (this.sleepingCfg.speedThreshold * dt) * (this.sleepingCfg.speedThreshold * dt));

    // Wake any sleeping deformable tethered by an active attachment to a moving rigid body
    if (hasRigidAttachments && this.cpuRigidScene) {
      const rs = this.cpuRigidScene;
      for (let aIdx = 0; aIdx < this.attachments.length; aIdx++) {
        const att = this.attachments[aIdx];
        if (att.disposed || !att.enabled || att.stiffness <= 0 || !att.deformable.enabled) continue;
        if (!this.groupSleeping[att.deformable.solverGroup]) continue;
        const rb = att.body.index;
        if (rb < 0 || rb >= rs.numBodies) continue;
        const bx = rs.bodyPos[rb * 3], by = rs.bodyPos[rb * 3 + 1], bz = rs.bodyPos[rb * 3 + 2];
        const pbx = rs.bodyPosPrev[rb * 3], pby = rs.bodyPosPrev[rb * 3 + 1], pbz = rs.bodyPosPrev[rb * 3 + 2];
        const qx = rs.bodyRot[rb * 4], qy = rs.bodyRot[rb * 4 + 1], qz = rs.bodyRot[rb * 4 + 2], qw = rs.bodyRot[rb * 4 + 3];
        const pqx = rs.bodyRotPrev[rb * 4], pqy = rs.bodyRotPrev[rb * 4 + 1], pqz = rs.bodyRotPrev[rb * 4 + 2], pqw = rs.bodyRotPrev[rb * 4 + 3];
        const lx = att.localPoint[0], ly = att.localPoint[1], lz = att.localPoint[2];
        const tx = 2 * (qy * lz - qz * ly), ty = 2 * (qz * lx - qx * lz), tz = 2 * (qx * ly - qy * lx);
        const rx = lx + qw * tx + (qy * tz - qz * ty);
        const ry = ly + qw * ty + (qz * tx - qx * tz);
        const rz = lz + qw * tz + (qx * ty - qy * tx);
        const ax = bx + rx, ay = by + ry, az = bz + rz;
        const ptx = 2 * (pqy * lz - pqz * ly), pty = 2 * (pqz * lx - pqx * lz), ptz = 2 * (pqx * ly - pqy * lx);
        const pax = pbx + lx + pqw * ptx + (pqy * ptz - pqz * pty);
        const pay = pby + ly + pqw * pty + (pqz * ptx - pqx * ptz);
        const paz = pbz + lz + pqw * ptz + (pqx * pty - pqy * ptx);
        const dax = ax - pax, day = ay - pay, daz = az - paz;
        let anchorMoved = dax * dax + day * day + daz * daz > wakeDistSq;
        if (!anchorMoved && !rs.bodyKinematic[rb]) {
          const lvX = rs.bodyLinVel[rb * 3], lvY = rs.bodyLinVel[rb * 3 + 1], lvZ = rs.bodyLinVel[rb * 3 + 2];
          const avX = rs.bodyAngVel[rb * 3], avY = rs.bodyAngVel[rb * 3 + 1], avZ = rs.bodyAngVel[rb * 3 + 2];
          const vx = lvX + (avY * rz - avZ * ry);
          const vy = lvY + (avZ * rx - avX * rz);
          const vz = lvZ + (avX * ry - avY * rx);
          anchorMoved = vx * vx + vy * vy + vz * vz > speedThreshSq;
        }
        if (anchorMoved) {
          this.wakeGroup(att.deformable.solverGroup);
          st.contactSnapshot = null;
        }
      }
      // Re-check if any deformable is still sleeping before computing AABBs
      anySleeping = false;
      for (let i = 0; i < this.bodies.length; i++) {
        const b = this.bodies[i];
        if (b.enabled && this.groupSleeping[b.solverGroup]) {
          anySleeping = true;
          break;
        }
      }
      if (!anySleeping || (this.bodies.length < 2 && !hasRigidShapes)) return;
    }

    const B = this.bodies.length;
    const minX = new Float32Array(B);
    const minY = new Float32Array(B);
    const minZ = new Float32Array(B);
    const maxX = new Float32Array(B);
    const maxY = new Float32Array(B);
    const maxZ = new Float32Array(B);
    const pad = Math.max(this.contact.queryRadius, this.contact.bodyContactRadius, 0.02) + 0.03;

    for (let bi = 0; bi < B; bi++) {
      const b = this.bodies[bi];
      if (!b.enabled || !b.hasLiveState) continue;
      let lx = Infinity, ly = Infinity, lz = Infinity;
      let hx = -Infinity, hy = -Infinity, hz = -Infinity;
      const vo = b.vertOffset;
      const isSleep = Boolean(this.groupSleeping[b.solverGroup]);
      for (let i = 0; i < b.vertexCount; i++) {
        const o = (vo + i) * 3;
        const px = st.positions[o], py = st.positions[o + 1], pz = st.positions[o + 2];
        if (px < lx) lx = px; if (py < ly) ly = py; if (pz < lz) lz = pz;
        if (px > hx) hx = px; if (py > hy) hy = py; if (pz > hz) hz = pz;
        if (!isSleep) {
          const nx = px + st.velocities[o] * dt;
          const ny = py + st.velocities[o + 1] * dt;
          const nz = pz + st.velocities[o + 2] * dt;
          if (nx < lx) lx = nx; if (ny < ly) ly = ny; if (nz < lz) lz = nz;
          if (nx > hx) hx = nx; if (ny > hy) hy = ny; if (nz > hz) hz = nz;
        }
      }
      minX[bi] = lx - pad; minY[bi] = ly - pad; minZ[bi] = lz - pad;
      maxX[bi] = hx + pad; maxY[bi] = hy + pad; maxZ[bi] = hz + pad;
    }

    for (let bi = 0; bi < B; bi++) {
      const b = this.bodies[bi];
      if (!b.enabled || !b.hasLiveState || !this.groupSleeping[b.solverGroup]) continue;
      let woke = false;
      for (let oi = 0; oi < B; oi++) {
        if (oi === bi) continue;
        const o = this.bodies[oi];
        if (!o.enabled || !o.hasLiveState || this.groupSleeping[o.solverGroup]) continue;
        if ((b.collisionGroup & o.collisionMask) === 0 || (o.collisionGroup & b.collisionMask) === 0) continue;
        if (
          maxX[bi] >= minX[oi] && minX[bi] <= maxX[oi] &&
          maxY[bi] >= minY[oi] && minY[bi] <= maxY[oi] &&
          maxZ[bi] >= minZ[oi] && minZ[bi] <= maxZ[oi]
        ) {
          this.wakeGroup(b.solverGroup);
          // Force snapshot refresh on CPU so newly woken sleeper enters contact pairs immediately
          st.contactSnapshot = null;
          woke = true;
          break;
        }
      }
      if (!woke && hasRigidShapes && this.cpuRigidScene) {
        const rs = this.cpuRigidScene;
        for (let sIdx = 0; sIdx < rs.shapes.length; sIdx++) {
          const sh = rs.shapes[sIdx];
          const rb = sh.bodyIndex;
          const rGrp = rs.bodyCollisionGroup[rb] ?? 0xffff;
          const rMsk = rs.bodyCollisionMask[rb] ?? 0xffff;
          if ((b.collisionGroup & rMsk) === 0 || (rGrp & b.collisionMask) === 0) continue;

          const bx = rs.bodyPos[rb * 3], by = rs.bodyPos[rb * 3 + 1], bz = rs.bodyPos[rb * 3 + 2];
          const pbx = rs.bodyPosPrev[rb * 3], pby = rs.bodyPosPrev[rb * 3 + 1], pbz = rs.bodyPosPrev[rb * 3 + 2];
          const qx = rs.bodyRot[rb * 4], qy = rs.bodyRot[rb * 4 + 1], qz = rs.bodyRot[rb * 4 + 2], qw = rs.bodyRot[rb * 4 + 3];
          const pqx = rs.bodyRotPrev[rb * 4], pqy = rs.bodyRotPrev[rb * 4 + 1], pqz = rs.bodyRotPrev[rb * 4 + 2], pqw = rs.bodyRotPrev[rb * 4 + 3];

          const dPosSq = (bx - pbx) * (bx - pbx) + (by - pby) * (by - pby) + (bz - pbz) * (bz - pbz);
          const qDot = Math.abs(qx * pqx + qy * pqy + qz * pqz + qw * pqw);
          const lvX = rs.bodyLinVel[rb * 3], lvY = rs.bodyLinVel[rb * 3 + 1], lvZ = rs.bodyLinVel[rb * 3 + 2];
          const avX = rs.bodyAngVel[rb * 3], avY = rs.bodyAngVel[rb * 3 + 1], avZ = rs.bodyAngVel[rb * 3 + 2];
          const moved =
            dPosSq > wakeDistSq ||
            qDot < 0.999999 ||
            (!rs.bodyKinematic[rb] &&
              (lvX * lvX + lvY * lvY + lvZ * lvZ > speedThreshSq || avX * avX + avY * avY + avZ * avZ > 1e-6));
          if (!moved) continue;

          const lx = sh.localPos[0], ly = sh.localPos[1], lz = sh.localPos[2];
          const tx = 2 * (qy * lz - qz * ly);
          const ty = 2 * (qz * lx - qx * lz);
          const tz = 2 * (qx * ly - qy * lx);
          const cx = bx + lx + qw * tx + (qy * tz - qz * ty);
          const cy = by + ly + qw * ty + (qz * tx - qx * tz);
          const cz = bz + lz + qw * tz + (qx * ty - qy * tx);

          const ptx = 2 * (pqy * lz - pqz * ly);
          const pty = 2 * (pqz * lx - pqx * lz);
          const ptz = 2 * (pqx * ly - pqy * lx);
          const pcx = pbx + lx + pqw * ptx + (pqy * ptz - pqz * pty);
          const pcy = pby + ly + pqw * pty + (pqz * ptx - pqx * ptz);
          const pcz = pbz + lz + pqw * ptz + (pqx * pty - pqy * ptx);

          // Conservative bounding sphere radius spanning previous, current, and swept next centers
          const boundR =
            sh.type === SHAPE_TYPE_SPHERE
              ? sh.extents[0]
              : sh.type === SHAPE_TYPE_CAPSULE
                ? sh.extents[0] + sh.extents[1]
                : Math.hypot(sh.extents[0], sh.extents[1], sh.extents[2]);
          const nx = cx + lvX * dt;
          const ny = cy + lvY * dt;
          const nz = cz + lvZ * dt;
          const sMinX = Math.min(pcx, cx, nx) - boundR;
          const sMinY = Math.min(pcy, cy, ny) - boundR;
          const sMinZ = Math.min(pcz, cz, nz) - boundR;
          const sMaxX = Math.max(pcx, cx, nx) + boundR;
          const sMaxY = Math.max(pcy, cy, ny) + boundR;
          const sMaxZ = Math.max(pcz, cz, nz) + boundR;
          if (
            maxX[bi] >= sMinX && minX[bi] <= sMaxX &&
            maxY[bi] >= sMinY && minY[bi] <= sMaxY &&
            maxZ[bi] >= sMinZ && minZ[bi] <= sMaxZ
          ) {
            this.wakeGroup(b.solverGroup);
            st.contactSnapshot = null;
            break;
          }
        }
      }
    }
  }

  private allGroupsSleeping(): boolean {
    if (!this.sleepingCfg.enabled || this.bodies.length === 0 || this.rigidBodies.length > 0) return false;
    if (
      this.topologyDirty ||
      this.rigidTopologyDirty ||
      this.gpuWakePendingSteps > 0 ||
      this.extForceDirty ||
      this.materialDirty ||
      this.collidersDirty ||
      this.constraintsDirty ||
      this.filtersDirty ||
      this.pendingPatchCount > 0 ||
      this.pendingRangeImpulses.length > 0
    ) {
      return false;
    }
    for (let i = 0; i < this.bodies.length; i++) {
      if (this.bodies[i].wakeNeighborsPending) return false;
    }
    for (let i = 0; i < this.springs.length; i++) {
      const sp = this.springs[i];
      if (sp.enabled && sp.body.enabled && sp.stiffness > 0) return false;
    }
    if (this.groupSleeping.length === 0) return false;
    let anyEnabled = false;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (!b.enabled) continue;
      anyEnabled = true;
      if (b.hasActiveExtForce) return false;
      if (!this.groupSleeping[b.solverGroup]) return false;
    }
    return anyEnabled;
  }

  private updateSleepFromBodySpeeds(
    bodyMaxSpeeds: Float32Array,
    elapsedSec: number,
    bodyWokeFlags?: Uint8Array,
    pollEpochCount = -1,
  ): void {
    if (!this.sleepingCfg.enabled || this.bodies.length === 0) return;
    const numGroups = this.packedNumGroups;
    while (this.groupSleeping.length < numGroups) {
      this.groupSleeping.push(false);
      this.groupQuietTime.push(0);
    }
    while (this.groupWakeEpoch.length < numGroups) {
      this.groupWakeEpoch.push(0);
    }
    if (this.sleepGroupMaxScratch.length < numGroups) {
      this.sleepGroupMaxScratch = new Float32Array(numGroups);
      this.sleepGroupForceScratch = new Uint8Array(numGroups);
      this.sleepGroupEnabledScratch = new Uint8Array(numGroups);
    }
    const groupMax = this.sleepGroupMaxScratch;
    const groupHasForce = this.sleepGroupForceScratch;
    const groupHasEnabled = this.sleepGroupEnabledScratch;
    groupMax.fill(0, 0, numGroups);
    groupHasForce.fill(0, 0, numGroups);
    groupHasEnabled.fill(0, 0, numGroups);
    for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
      const b = this.bodies[bIdx];
      if (!b.enabled) continue;
      const g = b.solverGroup;
      groupHasEnabled[g] = 1;
      if (bIdx < bodyMaxSpeeds.length && bodyMaxSpeeds[bIdx] > groupMax[g]) {
        groupMax[g] = bodyMaxSpeeds[bIdx];
      }
      if (b.hasActiveExtForce || (bodyWokeFlags && bIdx < bodyWokeFlags.length && bodyWokeFlags[bIdx] !== 0)) {
        groupHasForce[g] = 1;
      }
    }
    for (let s = 0; s < this.springs.length; s++) {
      const sp = this.springs[s];
      if (sp.enabled && sp.body.enabled) groupHasForce[sp.body.solverGroup] = 1;
    }
    // On WebGPU, `rigidWakeAttachments.wgsl` sets `wakeSticky` -> `bodyWokeFlags` whenever an
    // active attachment's rigid anchor moves > speedThreshold * dt, so stationary attachments allow
    // sleeping cleanly while moving ones wake/keep awake. Mirror that exact check on cpu-ref here.
    if (!bodyWokeFlags && this.cpuRigidScene && this.attachments.length > 0) {
      const rs = this.cpuRigidScene;
      const speedThreshSq = this.sleepingCfg.speedThreshold * this.sleepingCfg.speedThreshold;
      for (let a = 0; a < this.attachments.length; a++) {
        const att = this.attachments[a];
        if (att.disposed || !att.enabled || att.stiffness <= 0 || !att.deformable.enabled) continue;
        const rb = att.body.index;
        if (rb < 0 || rb >= rs.numBodies) continue;
        const lvX = rs.bodyLinVel[rb * 3], lvY = rs.bodyLinVel[rb * 3 + 1], lvZ = rs.bodyLinVel[rb * 3 + 2];
        const avX = rs.bodyAngVel[rb * 3], avY = rs.bodyAngVel[rb * 3 + 1], avZ = rs.bodyAngVel[rb * 3 + 2];
        const qx = rs.bodyRot[rb * 4], qy = rs.bodyRot[rb * 4 + 1], qz = rs.bodyRot[rb * 4 + 2], qw = rs.bodyRot[rb * 4 + 3];
        const lx = att.localPoint[0], ly = att.localPoint[1], lz = att.localPoint[2];
        const tx = 2 * (qy * lz - qz * ly), ty = 2 * (qz * lx - qx * lz), tz = 2 * (qx * ly - qy * lx);
        const rx = lx + qw * tx + (qy * tz - qz * ty);
        const ry = ly + qw * ty + (qz * tx - qx * tz);
        const rz = lz + qw * tz + (qx * ty - qy * tx);
        const vx = lvX + (avY * rz - avZ * ry);
        const vy = lvY + (avZ * rx - avX * rz);
        const vz = lvZ + (avX * ry - avY * rx);
        if (vx * vx + vy * vy + vz * vz > speedThreshSq) {
          groupHasForce[att.deformable.solverGroup] = 1;
        }
      }
    }
    if (this.stitches.length > 0) {
      for (let pass = 0; pass < this.stitches.length; pass++) {
        let changed = false;
        for (let s = 0; s < this.stitches.length; s++) {
          const st = this.stitches[s];
          if (!st.enabled || st.stiffness <= 0 || !st.bodyA.enabled || !st.bodyB.enabled) continue;
          const gA = st.bodyA.solverGroup;
          const gB = st.bodyB.solverGroup;
          if (gA === gB) continue;
          const maxSpd = Math.max(groupMax[gA], groupMax[gB]);
          if (groupMax[gA] < maxSpd) { groupMax[gA] = maxSpd; changed = true; }
          if (groupMax[gB] < maxSpd) { groupMax[gB] = maxSpd; changed = true; }
          const fComb = groupHasForce[gA] | groupHasForce[gB];
          if (groupHasForce[gA] !== fComb) { groupHasForce[gA] = fComb; changed = true; }
          if (groupHasForce[gB] !== fComb) { groupHasForce[gB] = fComb; changed = true; }
        }
        if (!changed) break;
      }
    }
    for (let g = 0; g < numGroups; g++) {
      if (!groupHasEnabled[g]) continue;
      // Ignore stale async speed samples for groups woken/reset/re-enabled after the poll started
      if (pollEpochCount >= 0 && (g >= pollEpochCount || this.groupWakeEpoch[g] !== this.sleepPollEpochs[g])) {
        continue;
      }
      const prevSleep = this.groupSleeping[g];
      if (groupHasForce[g] || groupMax[g] > this.sleepingCfg.speedThreshold) {
        this.groupQuietTime[g] = 0;
        this.groupSleeping[g] = false;
      } else {
        this.groupQuietTime[g] += elapsedSec;
        if (this.groupQuietTime[g] >= this.sleepingCfg.quietTime) {
          this.groupSleeping[g] = true;
        }
      }
      if (this.groupSleeping[g] !== prevSleep) {
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (b.solverGroup === g) {
            b.flagsDirty = true;
            if (this.cpuState && b.hasLiveState) this.syncCpuBodyFlags(b);
          }
        }
        this.bodyFlagsDirty = true;
      }
    }
  }

  setSolverIterations(iterations: number): void {
    this.assertNotDisposed();
    if (!Number.isInteger(iterations) || iterations < 1 || iterations > 100) {
      throw new ConfigValidationError(`solverIterations must be an integer in [1, 100] (got ${iterations}).`);
    }
    this.solverIterations = iterations;
  }

  growContactCapacities(vtCapacity: number, eeCapacity: number): { vtCapacity: number; eeCapacity: number } {
    this.assertNotDisposed();
    if (!Number.isFinite(vtCapacity) || vtCapacity < 1 || !Number.isFinite(eeCapacity) || eeCapacity < 1) {
      throw new ConfigValidationError(`Contact capacities must be finite positive numbers (got vt=${vtCapacity}, ee=${eeCapacity}).`);
    }
    const targetVt = Math.max(this.contact.vtPairCapacity, Math.floor(vtCapacity));
    const targetEe = Math.max(this.contact.eePairCapacity, Math.floor(eeCapacity));
    if (this.gpu) {
      const maxCap = this.gpu.getMaxPairCapacity();
      const clampedVt = Math.min(targetVt, maxCap);
      const clampedEe = Math.min(targetEe, maxCap);
      this.contact.vtPairCapacity = clampedVt;
      this.contact.eePairCapacity = clampedEe;
      if (this.gpu.hasTopology) {
        return this.gpu.growPairBuffers(clampedVt, clampedEe);
      }
      return { vtCapacity: clampedVt, eeCapacity: clampedEe };
    }
    this.contact.vtPairCapacity = targetVt;
    this.contact.eePairCapacity = targetEe;
    return { vtCapacity: targetVt, eeCapacity: targetEe };
  }

  private allocPatchSlot(): number {
    const slot = this.pendingPatchCount;
    if ((slot + 1) * 8 > this.patchOpsU32.length) {
      const nextU32 = new Uint32Array(this.patchOpsU32.length * 2);
      nextU32.set(this.patchOpsU32);
      this.patchOpsU32 = nextU32;
      this.patchOpsF32 = new Float32Array(nextU32.buffer);
    }
    this.pendingPatchCount = slot + 1;
    return slot;
  }

  private queuePinPatch(globalVert: number, op: number, x = 0, y = 0, z = 0): void {
    let slot = this.pendingPinSlot.get(globalVert);
    if (slot === undefined) {
      slot = this.allocPatchSlot();
      this.pendingPinSlot.set(globalVert, slot);
    }
    const o = slot * 8;
    this.patchOpsU32[o] = op;
    this.patchOpsU32[o + 1] = globalVert;
    this.patchOpsU32[o + 2] = 0;
    this.patchOpsU32[o + 3] = 0;
    this.patchOpsF32[o + 4] = x;
    this.patchOpsF32[o + 5] = y;
    this.patchOpsF32[o + 6] = z;
    this.patchOpsF32[o + 7] = 0;
  }

  private queueImpulsePatch(globalVert: number, dvx: number, dvy: number, dvz: number): void {
    let slot = this.pendingImpulseSlot.get(globalVert);
    if (slot === undefined) {
      slot = this.allocPatchSlot();
      this.pendingImpulseSlot.set(globalVert, slot);
      const o = slot * 8;
      this.patchOpsU32[o] = PATCH_OP_ADD_IMPULSE_VERT;
      this.patchOpsU32[o + 1] = globalVert;
      this.patchOpsU32[o + 2] = 0;
      this.patchOpsU32[o + 3] = 0;
      this.patchOpsF32[o + 4] = dvx;
      this.patchOpsF32[o + 5] = dvy;
      this.patchOpsF32[o + 6] = dvz;
      this.patchOpsF32[o + 7] = 0;
    } else {
      const o = slot * 8;
      this.patchOpsF32[o + 4] += dvx;
      this.patchOpsF32[o + 5] += dvy;
      this.patchOpsF32[o + 6] += dvz;
    }
  }

  private queueMassPatch(globalVert: number, mass: number): void {
    let slot = this.pendingMassSlot.get(globalVert);
    if (slot === undefined) {
      slot = this.allocPatchSlot();
      this.pendingMassSlot.set(globalVert, slot);
    }
    const o = slot * 8;
    this.patchOpsU32[o] = PATCH_OP_SET_MASS;
    this.patchOpsU32[o + 1] = globalVert;
    this.patchOpsU32[o + 2] = 0;
    this.patchOpsU32[o + 3] = 0;
    this.patchOpsF32[o + 4] = 0;
    this.patchOpsF32[o + 5] = 0;
    this.patchOpsF32[o + 6] = 0;
    this.patchOpsF32[o + 7] = mass;
  }

  private clearPendingPatches(): void {
    this.pendingPatchCount = 0;
    this.pendingPinSlot.clear();
    this.pendingImpulseSlot.clear();
    this.pendingMassSlot.clear();
    this.pendingRangeImpulses.length = 0;
  }

  private purgePendingPatchesForBody(rec: InternalBodyRecord): void {
    const start = rec.vertOffset;
    const end = start + rec.vertexCount;
    if (this.pendingPatchCount > 0) {
      let writeIdx = 0;
      this.pendingPinSlot.clear();
      this.pendingImpulseSlot.clear();
      this.pendingMassSlot.clear();
      for (let i = 0; i < this.pendingPatchCount; i++) {
        const ro = i * 8;
        const op = this.patchOpsU32[ro];
        const gv = this.patchOpsU32[ro + 1];
        if (gv >= start && gv < end && (op === PATCH_OP_SET_PIN_EXPLICIT || op === PATCH_OP_SET_PIN_CAPTURE || op === PATCH_OP_UNPIN || op === PATCH_OP_ADD_IMPULSE_VERT)) {
          continue;
        }
        if (writeIdx !== i) {
          const wo = writeIdx * 8;
          for (let k = 0; k < 8; k++) this.patchOpsU32[wo + k] = this.patchOpsU32[ro + k];
        }
        if (op === PATCH_OP_SET_PIN_EXPLICIT || op === PATCH_OP_SET_PIN_CAPTURE || op === PATCH_OP_UNPIN) {
          this.pendingPinSlot.set(gv, writeIdx);
        } else if (op === PATCH_OP_ADD_IMPULSE_VERT) {
          this.pendingImpulseSlot.set(gv, writeIdx);
        } else if (op === PATCH_OP_SET_MASS) {
          this.pendingMassSlot.set(gv, writeIdx);
        }
        writeIdx++;
      }
      this.pendingPatchCount = writeIdx;
    }
    if (this.pendingRangeImpulses.length > 0) {
      this.pendingRangeImpulses = this.pendingRangeImpulses.filter((imp) => imp.body !== rec);
    }
  }

  private flushPendingPatchesToEncoder(encoder: GPUCommandEncoder): void {
    if (!this.gpu || !this.gpu.hasTopology) return;
    if (this.pendingPatchCount > 0) {
      this.gpu.encodeVertexPatches(encoder, this.patchOpsU32, this.pendingPatchCount);
    }
    for (let i = 0; i < this.pendingRangeImpulses.length; i++) {
      const imp = this.pendingRangeImpulses[i];
      if (!imp.body.disposed && imp.body.hasLiveState) {
        this.gpu.encodeRangeImpulse(
          encoder,
          imp.body.vertOffset,
          imp.body.vertexCount,
          true,
          imp.dvx,
          imp.dvy,
          imp.dvz,
        );
      }
    }
    this.clearPendingPatches();
  }

  private flushPendingPatchesImmediate(): void {
    if (!this.gpu || !this.device || !this.gpu.hasTopology) return;
    if (this.pendingPatchCount === 0 && this.pendingRangeImpulses.length === 0) return;
    const enc = this.device.createCommandEncoder({ label: 'nedo-flush-patches' });
    this.flushPendingPatchesToEncoder(enc);
    this.device.queue.submit([enc.finish()]);
  }

  // ── Body Creation ───────────────────────────────────────────────────────

  addCloth(desc: ClothDescriptor): ClothBody {
    this.assertNotDisposed();
    if (this.bodies.length >= MAX_DEFORMABLE_BODIES) {
      throw new ConfigValidationError(
        `World supports at most ${MAX_DEFORMABLE_BODIES} deformable bodies per instance (12-bit GPU body index).`,
      );
    }
    const mat: ClothMaterial = {
      ...ClothPresets.cotton,
      ...(desc.material ?? {}),
    };
    validateClothMaterial(mat);

    const topo = buildClothTopology(desc.positions, desc.triangles, desc.preserveRestCurvature ?? false);
    const N = topo.numVertices;
    const rest = new Float32Array(desc.positions);
    const initPos = desc.initialPositions ? new Float32Array(desc.initialPositions) : new Float32Array(rest);
    const initVel = desc.initialVelocities ? new Float32Array(desc.initialVelocities) : new Float32Array(N * 3);
    if (initPos.length !== N * 3 || initVel.length !== N * 3) {
      throw new ConfigValidationError('initialPositions/initialVelocities length must equal vertexCount * 3.');
    }

    const masses = new Float32Array(N);
    for (let i = 0; i < N; i++) masses[i] = topo.vertexArea[i] * mat.density;

    const pinned = new Uint8Array(N);
    const pinTargets = new Float32Array(initPos);
    if (desc.pinnedVertices) {
      for (let k = 0; k < desc.pinnedVertices.length; k++) {
        const idx = desc.pinnedVertices[k];
        if (idx >= N) throw new ConfigValidationError(`Pinned vertex index ${idx} out of bounds (< ${N}).`);
        pinned[idx] = 1;
      }
    }

    const rec: InternalBodyRecord = {
      id: this.nextId++,
      kind: 'cloth',
      label: desc.label,
      solverGroup: 0,
      userSolverGroup: desc.solverGroup,
      selfContact: desc.selfContact ?? true,
      restExclusionRadius: 0,
      collisionGroup: validateCollisionBits(desc.collisionGroup, 'cloth.collisionGroup'),
      collisionMask: validateCollisionBits(desc.collisionMask, 'cloth.collisionMask'),
      vertexCount: N,
      vertOffset: 0,
      tetOffset: 0,
      enabled: desc.enabled ?? true,
      renderExport: desc.renderExport ?? true,
      explicitRenderExport: desc.renderExport !== undefined,
      embeddedSkinRefs: 0,
      directRenderRefs: 0,
      readbackStreamRefs: 0,
      flagsDirty: false,
      wakeNeighborsPending: false,
      stateEpoch: 0,
      aabbGpuEpoch: -1,
      disposed: false,
      hasLiveState: false,
      extForceDirtyMin: Infinity,
      extForceDirtyMax: -1,
      hasActiveExtForce: false,
      restPositions: rest,
      initialPositions: new Float32Array(initPos),
      positions: initPos,
      velocities: initVel,
      masses,
      pinned,
      pinTargets,
      prevPinTargets: new Float32Array(pinTargets),
      movedPins: new Uint32Array(N),
      pinMovedMark: new Uint8Array(N),
      pinCapturedOnGpu: new Uint8Array(N),
      movedPinCount: 0,
      activeMovedPinCount: 0,
      extForces: new Float32Array(N * 3),
      clothTopo: topo,
      clothMat: mat,
    };

    this.bodies.push(rec);
    this.topologyDirty = true;

    const handle = this.createBodyHandle(rec) as ClothBody;
    this.bodyHandleMap.set(handle, rec);
    return handle;
  }

  addSoftBody(desc: SoftBodyDescriptor): SoftBody {
    this.assertNotDisposed();
    if (this.bodies.length >= MAX_DEFORMABLE_BODIES) {
      throw new ConfigValidationError(
        `World supports at most ${MAX_DEFORMABLE_BODIES} deformable bodies per instance (12-bit GPU body index).`,
      );
    }
    const mat: SoftBodyMaterial = {
      ...SoftBodyPresets.rubber,
      ...(desc.material ?? {}),
    };
    validateSoftBodyMaterial(mat);

    const topo = buildTetTopology(desc.positions, desc.tetrahedra, desc.fixInvertedRestTets ?? false);
    const N = topo.numVertices;
    const rest = new Float32Array(desc.positions);
    const initPos = desc.initialPositions ? new Float32Array(desc.initialPositions) : new Float32Array(rest);
    const initVel = desc.initialVelocities ? new Float32Array(desc.initialVelocities) : new Float32Array(N * 3);
    if (initPos.length !== N * 3 || initVel.length !== N * 3) {
      throw new ConfigValidationError('initialPositions/initialVelocities length must equal vertexCount * 3.');
    }

    const masses = new Float32Array(N);
    if (desc.tetDensity) {
      if (desc.tetDensity.length !== topo.numTets) {
        throw new ConfigValidationError(`tetDensity length (${desc.tetDensity.length}) must equal tetCount (${topo.numTets}).`);
      }
      for (let t = 0; t < topo.numTets; t++) {
        const tm = topo.tetVolume[t] * desc.tetDensity[t] * 0.25;
        masses[topo.tets[t * 4]] += tm;
        masses[topo.tets[t * 4 + 1]] += tm;
        masses[topo.tets[t * 4 + 2]] += tm;
        masses[topo.tets[t * 4 + 3]] += tm;
      }
    } else {
      for (let i = 0; i < N; i++) masses[i] = topo.vertexVolume[i] * mat.density;
    }

    if (desc.tetStiffnessScale && desc.tetStiffnessScale.length !== topo.numTets) {
      throw new ConfigValidationError(
        `tetStiffnessScale length (${desc.tetStiffnessScale.length}) must equal tetCount (${topo.numTets}).`,
      );
    }
    const bodyRestExcl = desc.restExclusionRadius ?? 0;
    if (!Number.isFinite(bodyRestExcl) || bodyRestExcl < 0) {
      throw new ConfigValidationError(
        `softBody.restExclusionRadius must be finite and >= 0 (got ${bodyRestExcl}).`,
      );
    }

    const pinned = new Uint8Array(N);
    const pinTargets = new Float32Array(initPos);
    if (desc.pinnedVertices) {
      for (let k = 0; k < desc.pinnedVertices.length; k++) {
        const idx = desc.pinnedVertices[k];
        if (idx >= N) throw new ConfigValidationError(`Pinned vertex index ${idx} out of bounds (< ${N}).`);
        pinned[idx] = 1;
      }
    }

    const rec: InternalBodyRecord = {
      id: this.nextId++,
      kind: 'softbody',
      label: desc.label,
      solverGroup: 0,
      userSolverGroup: desc.solverGroup,
      selfContact: desc.selfContact ?? true,
      restExclusionRadius: bodyRestExcl,
      collisionGroup: validateCollisionBits(desc.collisionGroup, 'softBody.collisionGroup'),
      collisionMask: validateCollisionBits(desc.collisionMask, 'softBody.collisionMask'),
      vertexCount: N,
      vertOffset: 0,
      tetOffset: 0,
      enabled: desc.enabled ?? true,
      renderExport: desc.renderExport ?? true,
      explicitRenderExport: desc.renderExport !== undefined,
      embeddedSkinRefs: 0,
      directRenderRefs: 0,
      readbackStreamRefs: 0,
      flagsDirty: false,
      wakeNeighborsPending: false,
      stateEpoch: 0,
      aabbGpuEpoch: -1,
      disposed: false,
      hasLiveState: false,
      extForceDirtyMin: Infinity,
      extForceDirtyMax: -1,
      hasActiveExtForce: false,
      restPositions: rest,
      initialPositions: new Float32Array(initPos),
      positions: initPos,
      velocities: initVel,
      masses,
      pinned,
      pinTargets,
      prevPinTargets: new Float32Array(pinTargets),
      movedPins: new Uint32Array(N),
      pinMovedMark: new Uint8Array(N),
      pinCapturedOnGpu: new Uint8Array(N),
      movedPinCount: 0,
      activeMovedPinCount: 0,
      extForces: new Float32Array(N * 3),
      tetTopo: topo,
      tetMat: mat,
      tetDensity: desc.tetDensity ? new Float32Array(desc.tetDensity) : undefined,
      tetStiffnessScale: desc.tetStiffnessScale ? new Float32Array(desc.tetStiffnessScale) : undefined,
    };

    this.bodies.push(rec);
    this.topologyDirty = true;

    const handle = this.createBodyHandle(rec) as SoftBody;
    this.bodyHandleMap.set(handle, rec);
    return handle;
  }

  private createBodyHandle(rec: InternalBodyRecord): ClothBody | SoftBody {
    const world = this;
    const base: DeformableBody = {
      id: rec.id,
      kind: rec.kind,
      label: rec.label,
      vertexCount: rec.vertexCount,
      get solverGroup() { return rec.solverGroup; },
      get isDisposed() { return rec.disposed || world._isDisposed; },
      get isEnabled() { return rec.enabled && !rec.disposed && !world._isDisposed; },
      setEnabled(enabled: boolean) {
        if (rec.disposed || world._isDisposed || rec.enabled === enabled) return;
        rec.enabled = enabled;
        rec.stateEpoch = (rec.stateEpoch + 1) >>> 0;
        rec.aabbGpuEpoch = -1;
        rec.flagsDirty = true;
        world.bodyFlagsDirty = true;
        if (enabled) {
          world.wakeGroup(rec.solverGroup);
        } else if (world.sleepingCfg.enabled) {
          rec.wakeNeighborsPending = true;
          if (world.cpuState) world.wakeCpuNeighborsOf(rec);
          // Wake any enabled stitch-connected assembly that may have been supported by this body
          for (let s = 0; s < world.stitches.length; s++) {
            const st = world.stitches[s];
            if (!st.enabled || st.stiffness <= 0) continue;
            if (st.bodyA === rec && st.bodyB.enabled) {
              world.wakeGroup(st.bodyB.solverGroup);
            } else if (st.bodyB === rec && st.bodyA.enabled) {
              world.wakeGroup(st.bodyA.solverGroup);
            }
          }
        }
        world.gpu?.invalidateContactSnapshot();
        if (world.cpuState) {
          world.cpuState.contactSnapshot = null;
          if (rec.hasLiveState) {
            world.syncCpuBodyFlags(rec);
          }
        }
      },
      get isSleeping() {
        return world.sleepingCfg.enabled && Boolean(world.groupSleeping[rec.solverGroup]);
      },
      get renderExportEnabled() {
        return world.isBodyRenderExportActive(rec);
      },
      setRenderExportEnabled(enabled: boolean) {
        if (rec.disposed || world._isDisposed) return;
        const prev = world.isBodyRenderExportActive(rec);
        rec.renderExport = enabled;
        rec.explicitRenderExport = true;
        const nowActive = world.isBodyRenderExportActive(rec);
        if (nowActive !== prev) {
          rec.flagsDirty = true;
          world.bodyFlagsDirty = true;
          if (nowActive && rec.hasLiveState) {
            world.flushRenderExportImmediate();
          }
        }
      },
      wake() {
        if (rec.disposed || world._isDisposed) return;
        world.wakeGroup(rec.solverGroup);
      },

      pinVertex(vertexIndex: number, target?: Vec3Tuple, options?: KinematicTransformOptions) {
        if (rec.disposed || world._isDisposed) return;
        world.wakeGroup(rec.solverGroup);
        if (vertexIndex < 0 || vertexIndex >= rec.vertexCount) {
          throw new ConfigValidationError(`pinVertex index ${vertexIndex} out of bounds (< ${rec.vertexCount}).`);
        }
        const wasPinned = rec.pinned[vertexIndex] !== 0;
        const wasCaptured = rec.pinCapturedOnGpu[vertexIndex] !== 0;
        const teleport = options?.teleport === true;
        rec.pinned[vertexIndex] = 1;
        if (target) {
          rec.pinTargets[vertexIndex * 3] = target[0];
          rec.pinTargets[vertexIndex * 3 + 1] = target[1];
          rec.pinTargets[vertexIndex * 3 + 2] = target[2];
          rec.pinCapturedOnGpu[vertexIndex] = 0;
          if (world.kinematicInterpolation && wasPinned && !wasCaptured && !teleport) {
            const m = rec.pinMovedMark[vertexIndex];
            if ((m & 1) === 0) {
              rec.movedPins[rec.movedPinCount++] = vertexIndex;
            }
            if ((m & 2) === 0) {
              rec.activeMovedPinCount++;
            }
            rec.pinMovedMark[vertexIndex] = 3;
          } else {
            if ((rec.pinMovedMark[vertexIndex] & 2) !== 0) {
              rec.pinMovedMark[vertexIndex] &= ~2;
              rec.activeMovedPinCount = Math.max(0, rec.activeMovedPinCount - 1);
            }
            rec.prevPinTargets[vertexIndex * 3] = target[0];
            rec.prevPinTargets[vertexIndex * 3 + 1] = target[1];
            rec.prevPinTargets[vertexIndex * 3 + 2] = target[2];
            if (rec.hasLiveState) {
              if (world.gpu) {
                world.queuePinPatch(rec.vertOffset + vertexIndex, PATCH_OP_SET_PIN_EXPLICIT, target[0], target[1], target[2]);
              } else if (world.cpuState) {
                const gv = rec.vertOffset + vertexIndex;
                world.cpuState.pinned[gv] = 1;
                world.cpuState.pinTargets[gv * 3] = target[0];
                world.cpuState.pinTargets[gv * 3 + 1] = target[1];
                world.cpuState.pinTargets[gv * 3 + 2] = target[2];
              }
            }
          }
        } else if (rec.hasLiveState) {
          if ((rec.pinMovedMark[vertexIndex] & 2) !== 0) {
            rec.pinMovedMark[vertexIndex] &= ~2;
            rec.activeMovedPinCount = Math.max(0, rec.activeMovedPinCount - 1);
          }
          if (world.gpu) {
            rec.pinCapturedOnGpu[vertexIndex] = 1;
            world.queuePinPatch(rec.vertOffset + vertexIndex, PATCH_OP_SET_PIN_CAPTURE);
          } else if (world.cpuState) {
            const gv = rec.vertOffset + vertexIndex;
            const px = world.cpuState.positions[gv * 3];
            const py = world.cpuState.positions[gv * 3 + 1];
            const pz = world.cpuState.positions[gv * 3 + 2];
            rec.pinTargets[vertexIndex * 3] = px;
            rec.pinTargets[vertexIndex * 3 + 1] = py;
            rec.pinTargets[vertexIndex * 3 + 2] = pz;
            rec.prevPinTargets[vertexIndex * 3] = px;
            rec.prevPinTargets[vertexIndex * 3 + 1] = py;
            rec.prevPinTargets[vertexIndex * 3 + 2] = pz;
            world.cpuState.pinned[gv] = 1;
            world.cpuState.pinTargets[gv * 3] = px;
            world.cpuState.pinTargets[gv * 3 + 1] = py;
            world.cpuState.pinTargets[gv * 3 + 2] = pz;
          }
        } else {
          if ((rec.pinMovedMark[vertexIndex] & 2) !== 0) {
            rec.pinMovedMark[vertexIndex] &= ~2;
            rec.activeMovedPinCount = Math.max(0, rec.activeMovedPinCount - 1);
          }
          rec.pinCapturedOnGpu[vertexIndex] = 0;
          rec.pinTargets[vertexIndex * 3] = rec.positions[vertexIndex * 3];
          rec.pinTargets[vertexIndex * 3 + 1] = rec.positions[vertexIndex * 3 + 1];
          rec.pinTargets[vertexIndex * 3 + 2] = rec.positions[vertexIndex * 3 + 2];
          rec.prevPinTargets[vertexIndex * 3] = rec.positions[vertexIndex * 3];
          rec.prevPinTargets[vertexIndex * 3 + 1] = rec.positions[vertexIndex * 3 + 1];
          rec.prevPinTargets[vertexIndex * 3 + 2] = rec.positions[vertexIndex * 3 + 2];
        }
      },

      unpinVertex(vertexIndex: number) {
        if (rec.disposed || world._isDisposed) return;
        world.wakeGroup(rec.solverGroup);
        if (vertexIndex < 0 || vertexIndex >= rec.vertexCount) return;
        rec.pinned[vertexIndex] = 0;
        if ((rec.pinMovedMark[vertexIndex] & 2) !== 0) {
          rec.pinMovedMark[vertexIndex] &= ~2;
          rec.activeMovedPinCount = Math.max(0, rec.activeMovedPinCount - 1);
        }
        rec.pinCapturedOnGpu[vertexIndex] = 0;
        if (rec.hasLiveState) {
          if (world.gpu) {
            world.queuePinPatch(rec.vertOffset + vertexIndex, PATCH_OP_UNPIN);
          } else if (world.cpuState) {
            world.cpuState.pinned[rec.vertOffset + vertexIndex] = 0;
          }
        }
      },

      setPinTargets(indices: Uint32Array | number[], targets: Float32Array, options?: KinematicTransformOptions) {
        if (rec.disposed || world._isDisposed) return;
        world.wakeGroup(rec.solverGroup);
        const teleport = options?.teleport === true;
        for (let k = 0; k < indices.length; k++) {
          const v = indices[k];
          if (v < 0 || v >= rec.vertexCount || (v | 0) !== v || k * 3 + 2 >= targets.length) continue;
          const tx = targets[k * 3];
          const ty = targets[k * 3 + 1];
          const tz = targets[k * 3 + 2];
          const wasPinned = rec.pinned[v] !== 0;
          const wasCaptured = rec.pinCapturedOnGpu[v] !== 0;
          rec.pinned[v] = 1;
          rec.pinCapturedOnGpu[v] = 0;
          rec.pinTargets[v * 3] = tx;
          rec.pinTargets[v * 3 + 1] = ty;
          rec.pinTargets[v * 3 + 2] = tz;
          if (world.kinematicInterpolation && wasPinned && !wasCaptured && !teleport) {
            const m = rec.pinMovedMark[v];
            if ((m & 1) === 0) {
              rec.movedPins[rec.movedPinCount++] = v;
            }
            if ((m & 2) === 0) {
              rec.activeMovedPinCount++;
            }
            rec.pinMovedMark[v] = 3;
          } else {
            if ((rec.pinMovedMark[v] & 2) !== 0) {
              rec.pinMovedMark[v] &= ~2;
              rec.activeMovedPinCount = Math.max(0, rec.activeMovedPinCount - 1);
            }
            rec.prevPinTargets[v * 3] = tx;
            rec.prevPinTargets[v * 3 + 1] = ty;
            rec.prevPinTargets[v * 3 + 2] = tz;
            if (rec.hasLiveState) {
              if (world.gpu) {
                world.queuePinPatch(rec.vertOffset + v, PATCH_OP_SET_PIN_EXPLICIT, tx, ty, tz);
              } else if (world.cpuState) {
                const gv = rec.vertOffset + v;
                world.cpuState.pinned[gv] = 1;
                world.cpuState.pinTargets[gv * 3] = tx;
                world.cpuState.pinTargets[gv * 3 + 1] = ty;
                world.cpuState.pinTargets[gv * 3 + 2] = tz;
              }
            }
          }
        }
      },

      applyForce(force: Vec3Tuple, vertexIndex?: number) {
        if (rec.disposed || world._isDisposed) return;
        if (force[0] !== 0 || force[1] !== 0 || force[2] !== 0) {
          rec.hasActiveExtForce = true;
          world.wakeGroup(rec.solverGroup);
        }
        if (vertexIndex !== undefined) {
          if (vertexIndex < 0 || vertexIndex >= rec.vertexCount) {
            throw new ConfigValidationError(`applyForce vertexIndex ${vertexIndex} out of bounds.`);
          }
          rec.extForces[vertexIndex * 3] += force[0];
          rec.extForces[vertexIndex * 3 + 1] += force[1];
          rec.extForces[vertexIndex * 3 + 2] += force[2];
          if (vertexIndex < rec.extForceDirtyMin) rec.extForceDirtyMin = vertexIndex;
          if (vertexIndex > rec.extForceDirtyMax) rec.extForceDirtyMax = vertexIndex;
        } else {
          let totalMass = 0;
          for (let i = 0; i < rec.vertexCount; i++) totalMass += rec.masses[i];
          const invM = totalMass > 0 ? 1 / totalMass : 1 / rec.vertexCount;
          for (let i = 0; i < rec.vertexCount; i++) {
            const w = rec.masses[i] * invM;
            rec.extForces[i * 3] += force[0] * w;
            rec.extForces[i * 3 + 1] += force[1] * w;
            rec.extForces[i * 3 + 2] += force[2] * w;
          }
          rec.extForceDirtyMin = 0;
          rec.extForceDirtyMax = rec.vertexCount - 1;
        }
        world.extForceDirty = true;
      },

      setExternalForces(forces: Float32Array) {
        if (rec.disposed || world._isDisposed) return;
        const expected = rec.vertexCount * 3;
        if (forces.length < expected) {
          throw new ConfigValidationError(
            `setExternalForces expected Float32Array of length >= ${expected}, got ${forces.length}.`,
          );
        }
        rec.extForces.set(forces.subarray(0, expected));
        let anyNz = false;
        for (let i = 0; i < expected; i++) {
          if (forces[i] !== 0) { anyNz = true; break; }
        }
        rec.hasActiveExtForce = anyNz;
        if (anyNz) world.wakeGroup(rec.solverGroup);
        rec.extForceDirtyMin = 0;
        rec.extForceDirtyMax = rec.vertexCount - 1;
        world.extForceDirty = true;
      },

      setVertexForces(indices: Uint32Array | number[], forces: Float32Array) {
        if (rec.disposed || world._isDisposed) return;
        const count = indices.length;
        if (count === 0) return;
        if (forces.length < count * 3) {
          throw new ConfigValidationError(
            `setVertexForces expected forces length >= ${count * 3}, got ${forces.length}.`,
          );
        }
        let wroteNonZero = false;
        for (let k = 0; k < count; k++) {
          const v = indices[k];
          if (v < 0 || v >= rec.vertexCount) {
            throw new ConfigValidationError(`setVertexForces vertexIndex ${v} out of bounds.`);
          }
          const fx = forces[k * 3], fy = forces[k * 3 + 1], fz = forces[k * 3 + 2];
          rec.extForces[v * 3] = fx;
          rec.extForces[v * 3 + 1] = fy;
          rec.extForces[v * 3 + 2] = fz;
          if (fx !== 0 || fy !== 0 || fz !== 0) wroteNonZero = true;
          if (v < rec.extForceDirtyMin) rec.extForceDirtyMin = v;
          if (v > rec.extForceDirtyMax) rec.extForceDirtyMax = v;
        }
        if (wroteNonZero) {
          rec.hasActiveExtForce = true;
          world.wakeGroup(rec.solverGroup);
        } else if (rec.hasActiveExtForce) {
          let anyNz = false;
          for (let i = 0; i < rec.extForces.length; i++) {
            if (rec.extForces[i] !== 0) {
              anyNz = true;
              break;
            }
          }
          rec.hasActiveExtForce = anyNz;
        }
        world.extForceDirty = true;
      },

      applyImpulse(impulse: Vec3Tuple, vertexIndex?: number) {
        if (rec.disposed || world._isDisposed) return;
        if (vertexIndex !== undefined && (vertexIndex < 0 || vertexIndex >= rec.vertexCount)) {
          throw new ConfigValidationError(`applyImpulse vertexIndex ${vertexIndex} out of bounds.`);
        }
        if (impulse[0] === 0 && impulse[1] === 0 && impulse[2] === 0) return;
        world.wakeGroup(rec.solverGroup);

        if (vertexIndex !== undefined) {
          const invM = 1.0 / Math.max(rec.masses[vertexIndex], 1e-12);
          const dvx = impulse[0] * invM;
          const dvy = impulse[1] * invM;
          const dvz = impulse[2] * invM;
          if (rec.hasLiveState) {
            if (world.gpu) {
              world.queueImpulsePatch(rec.vertOffset + vertexIndex, dvx, dvy, dvz);
            } else if (world.cpuState) {
              const g3 = (rec.vertOffset + vertexIndex) * 3;
              world.cpuState.velocities[g3] += dvx;
              world.cpuState.velocities[g3 + 1] += dvy;
              world.cpuState.velocities[g3 + 2] += dvz;
              rec.velocities[vertexIndex * 3] = world.cpuState.velocities[g3];
              rec.velocities[vertexIndex * 3 + 1] = world.cpuState.velocities[g3 + 1];
              rec.velocities[vertexIndex * 3 + 2] = world.cpuState.velocities[g3 + 2];
            }
          } else {
            rec.velocities[vertexIndex * 3] += dvx;
            rec.velocities[vertexIndex * 3 + 1] += dvy;
            rec.velocities[vertexIndex * 3 + 2] += dvz;
          }
        } else {
          let totalMass = 0;
          for (let i = 0; i < rec.vertexCount; i++) totalMass += rec.masses[i];
          const invM = 1.0 / Math.max(totalMass, 1e-12);
          const dvx = impulse[0] * invM;
          const dvy = impulse[1] * invM;
          const dvz = impulse[2] * invM;
          if (rec.hasLiveState) {
            if (world.gpu) {
              world.pendingRangeImpulses.push({ body: rec, dvx, dvy, dvz });
            } else if (world.cpuState) {
              for (let i = 0; i < rec.vertexCount; i++) {
                if (rec.pinned[i]) continue;
                const g3 = (rec.vertOffset + i) * 3;
                world.cpuState.velocities[g3] += dvx;
                world.cpuState.velocities[g3 + 1] += dvy;
                world.cpuState.velocities[g3 + 2] += dvz;
                rec.velocities[i * 3] = world.cpuState.velocities[g3];
                rec.velocities[i * 3 + 1] = world.cpuState.velocities[g3 + 1];
                rec.velocities[i * 3 + 2] = world.cpuState.velocities[g3 + 2];
              }
            }
          } else {
            for (let i = 0; i < rec.vertexCount; i++) {
              if (rec.pinned[i]) continue;
              rec.velocities[i * 3] += dvx;
              rec.velocities[i * 3 + 1] += dvy;
              rec.velocities[i * 3 + 2] += dvz;
            }
          }
        }
      },

      clearForces() {
        if (rec.disposed || world._isDisposed) return;
        rec.extForces.fill(0);
        rec.hasActiveExtForce = false;
        rec.extForceDirtyMin = 0;
        rec.extForceDirtyMax = rec.vertexCount - 1;
        world.extForceDirty = true;
      },

      grab(
        anchor: GrabAnchor,
        target: Vec3Tuple,
        stiffnessOrOptions: number | GrabOptions = 500,
      ): GrabHandle {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot grab a disposed body.');
        }
        const opts: GrabOptions =
          typeof stiffnessOrOptions === 'number' ? { stiffness: stiffnessOrOptions } : stiffnessOrOptions;
        const desc: SpringDescriptor =
          typeof anchor === 'number'
            ? {
                body: base,
                vertexIndex: anchor,
                radius: opts.radius,
                target,
                stiffness: opts.stiffness ?? 500,
                maxForce: opts.maxForce,
                damping: opts.damping,
              }
            : {
                body: base,
                vertices: anchor.vertices,
                weights: anchor.weights,
                target,
                stiffness: opts.stiffness ?? 500,
                maxForce: opts.maxForce,
                damping: opts.damping,
              };
        const sp = world.addSpring(desc);
        return {
          id: sp.id,
          setTarget: (t, options) => sp.setTarget(t, options),
          setStiffness: (k) => sp.setStiffness(k),
          setMaxForce: (f) => sp.setMaxForce(f),
          setDamping: (d) => sp.setDamping(d),
          release: () => sp.dispose(),
        };
      },

      getPositionBufferView(): GPUBufferViewSlice {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot access GPU buffers of a disposed body.');
        }
        world.ensureTopologyBuilt();
        if (!world.gpu) throw new ConfigValidationError('GPU buffers are unavailable in cpu-ref backend.');
        return world.gpu.getPositionBufferSlice(rec.vertOffset, rec.vertexCount);
      },

      getNormalBufferView(): GPUBufferViewSlice {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot access GPU buffers of a disposed body.');
        }
        world.ensureTopologyBuilt();
        if (!world.gpu) throw new ConfigValidationError('GPU buffers are unavailable in cpu-ref backend.');
        return world.gpu.getNormalBufferSlice(rec.vertOffset, rec.vertexCount);
      },

      async readPositions(out?: Float32Array): Promise<Float32Array> {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot read positions of a disposed body.');
        }
        world.ensureTopologyBuilt();
        if (world.gpu) {
          const usePosMass = !world.isBodyRenderExportActive(rec) || world.renderExportStale || rec.flagsDirty;
          const res = usePosMass
            ? await world.gpu.readBodyPositionsFromPosMass(rec.vertOffset, rec.vertexCount, out)
            : await world.gpu.readBodyPositions(rec.vertOffset, rec.vertexCount, out);
          rec.positions.set(res.subarray(0, rec.vertexCount * 3));
          return res;
        }
        const dst = out && out.length >= rec.vertexCount * 3 ? out : new Float32Array(rec.vertexCount * 3);
        if (world.cpuState) {
          dst.set(world.cpuState.positions.subarray(rec.vertOffset * 3, (rec.vertOffset + rec.vertexCount) * 3));
        } else {
          dst.set(rec.positions);
        }
        return dst;
      },

      async readVelocities(out?: Float32Array): Promise<Float32Array> {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot read velocities of a disposed body.');
        }
        world.ensureTopologyBuilt();
        if (world.gpu) {
          world.flushPendingPatchesImmediate();
          const res = await world.gpu.readBodyVelocities(rec.vertOffset, rec.vertexCount, out);
          rec.velocities.set(res.subarray(0, rec.vertexCount * 3));
          return res;
        }
        const dst = out && out.length >= rec.vertexCount * 3 ? out : new Float32Array(rec.vertexCount * 3);
        if (world.cpuState) {
          dst.set(world.cpuState.velocities.subarray(rec.vertOffset * 3, (rec.vertOffset + rec.vertexCount) * 3));
        } else {
          dst.set(rec.velocities);
        }
        return dst;
      },

      createReadbackStream(options: BodyReadbackStreamOptions = {}): BodyReadbackStream {
        if (rec.disposed || world._isDisposed) {
          throw new ConfigValidationError('Cannot create readback stream for a disposed body.');
        }
        const includeNormals = options.includeNormals ?? false;
        const includeVelocities = options.includeVelocities ?? false;
        const ringSize = Math.max(2, Math.min(4, options.ringSize ?? 3));
        const vertCount = rec.vertexCount;
        const posBytes = vertCount * 12;
        const velBytes = vertCount * 16;

        // Register readback stream consumer so packedPos/packedNormU32 stay live even when
        // `renderExport: false` or embedded-only; flush flags & packed buffers immediately so
        // an immediate scheduleReadback() before the next step() sees current GPU state.
        const wasExportActive = world.isBodyRenderExportActive(rec);
        rec.readbackStreamRefs++;
        const nowExportActive = world.isBodyRenderExportActive(rec);
        if (nowExportActive !== wasExportActive) {
          rec.flagsDirty = true;
          world.bodyFlagsDirty = true;
          if (nowExportActive && rec.hasLiveState) {
            world.flushRenderExportImmediate();
          }
        }

        interface StreamSlot {
          posBuf: GPUBuffer;
          velBuf: GPUBuffer | null;
          normBuf: GPUBuffer | null;
          busy: boolean;
        }
        let slots: StreamSlot[] = [];
        let streamDisposed = false;
        let inFlight = false;
        let submittedSeq = 0;
        let completedSeq = 0;
        let lastConsumedSeq = 0;

        const latestPos = new Float32Array(vertCount * 3);
        const latestVel = includeVelocities ? new Float32Array(vertCount * 3) : null;
        const latestNorm = includeNormals ? new Float32Array(vertCount * 3) : null;

        const ensureSlots = (dev: GPUDevice) => {
          if (slots.length > 0) return;
          const pSize = Math.max(16, (posBytes + 3) & ~3);
          const vSize = Math.max(16, (velBytes + 3) & ~3);
          for (let i = 0; i < ringSize; i++) {
            slots.push({
              posBuf: dev.createBuffer({
                label: `nedo-stream-pos-${rec.id}-${i}`,
                size: pSize,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              }),
              velBuf: includeVelocities
                ? dev.createBuffer({
                    label: `nedo-stream-vel-${rec.id}-${i}`,
                    size: vSize,
                    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                  })
                : null,
              normBuf: includeNormals
                ? dev.createBuffer({
                    label: `nedo-stream-norm-${rec.id}-${i}`,
                    size: pSize,
                    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                  })
                : null,
              busy: false,
            });
          }
        };

        return {
          get completedSequence() { return completedSeq; },
          get inFlight() { return inFlight; },

          scheduleReadback(externalEncoder?: GPUCommandEncoder): boolean {
            if (streamDisposed || rec.disposed || world._isDisposed || inFlight) return false;
            if (!world.gpu || !world.device) {
              // CPU-ref synchronous snapshot
              world.ensureTopologyBuilt();
              if (world.cpuState) {
                latestPos.set(
                  world.cpuState.positions.subarray(rec.vertOffset * 3, (rec.vertOffset + vertCount) * 3),
                );
                if (latestVel) {
                  latestVel.set(
                    world.cpuState.velocities.subarray(rec.vertOffset * 3, (rec.vertOffset + vertCount) * 3),
                  );
                }
              } else {
                latestPos.set(rec.positions);
                if (latestVel) latestVel.set(rec.velocities);
              }
              completedSeq = ++submittedSeq;
              return true;
            }

            world.ensureTopologyBuilt();
            const dev = world.device;
            const posView = world.gpu.getPositionBufferSlice(rec.vertOffset, vertCount);
            const normView = includeNormals ? world.gpu.getNormalBufferSlice(rec.vertOffset, vertCount) : null;
            const velBufGpu = includeVelocities ? world.gpu.velCurrBuffer : null;
            ensureSlots(dev);

            const slot = slots.find((s) => !s.busy);
            if (!slot) return false;

            const seq = ++submittedSeq;
            slot.busy = true;
            inFlight = true;

            const enc = externalEncoder ?? dev.createCommandEncoder({ label: 'nedo-body-stream-readback' });
            enc.copyBufferToBuffer(posView.buffer, posView.byteOffset, slot.posBuf, 0, posBytes);
            if (velBufGpu && slot.velBuf) {
              enc.copyBufferToBuffer(velBufGpu, rec.vertOffset * 16, slot.velBuf, 0, velBytes);
            }
            if (normView && slot.normBuf) {
              enc.copyBufferToBuffer(normView.buffer, normView.byteOffset, slot.normBuf, 0, posBytes);
            }
            if (!externalEncoder) {
              dev.queue.submit([enc.finish()]);
            }

            const startMap = () => {
              if (streamDisposed || world._isDisposed) {
                if (streamDisposed) {
                  slot.posBuf.destroy();
                  slot.velBuf?.destroy();
                  slot.normBuf?.destroy();
                }
                slot.busy = false;
                inFlight = false;
                return;
              }
              const mapTasks: Promise<void>[] = [slot.posBuf.mapAsync(GPUMapMode.READ, 0, posBytes)];
              if (velBufGpu && slot.velBuf) mapTasks.push(slot.velBuf.mapAsync(GPUMapMode.READ, 0, velBytes));
              if (normView && slot.normBuf) mapTasks.push(slot.normBuf.mapAsync(GPUMapMode.READ, 0, posBytes));

              Promise.all(mapTasks)
                .then(() => {
                  if (streamDisposed) {
                    slot.posBuf.unmap();
                    slot.velBuf?.unmap();
                    slot.normBuf?.unmap();
                    slot.posBuf.destroy();
                    slot.velBuf?.destroy();
                    slot.normBuf?.destroy();
                    slot.busy = false;
                    inFlight = false;
                    return;
                  }
                  latestPos.set(new Float32Array(slot.posBuf.getMappedRange(0, posBytes)));
                  slot.posBuf.unmap();

                  if (slot.velBuf && latestVel && velBufGpu) {
                    const v4 = new Float32Array(slot.velBuf.getMappedRange(0, velBytes));
                    for (let i = 0; i < vertCount; i++) {
                      latestVel[i * 3] = v4[i * 4];
                      latestVel[i * 3 + 1] = v4[i * 4 + 1];
                      latestVel[i * 3 + 2] = v4[i * 4 + 2];
                    }
                    slot.velBuf.unmap();
                  }

                  if (slot.normBuf && latestNorm && normView) {
                    latestNorm.set(new Float32Array(slot.normBuf.getMappedRange(0, posBytes)));
                    slot.normBuf.unmap();
                  }

                  if (seq > completedSeq) completedSeq = seq;
                  slot.busy = false;
                  inFlight = false;
                })
                .catch(() => {
                  if (streamDisposed) {
                    slot.posBuf.destroy();
                    slot.velBuf?.destroy();
                    slot.normBuf?.destroy();
                  }
                  slot.busy = false;
                  inFlight = false;
                });
            };

            if (externalEncoder) {
              // Defer mapAsync until after the caller's synchronous queue.submit([externalEncoder.finish()])
              queueMicrotask(startMap);
            } else {
              startMap();
            }

            return true;
          },

          consumeLatest(
            outPositions: Float32Array,
            outVelocities?: Float32Array,
            outNormals?: Float32Array,
          ): boolean {
            if (completedSeq <= lastConsumedSeq) return false;
            outPositions.set(latestPos);
            if (outVelocities && latestVel) outVelocities.set(latestVel);
            if (outNormals && latestNorm) outNormals.set(latestNorm);
            lastConsumedSeq = completedSeq;
            return true;
          },

          dispose() {
            if (streamDisposed) return;
            streamDisposed = true;
            const prevExport = world.isBodyRenderExportActive(rec);
            rec.readbackStreamRefs = Math.max(0, rec.readbackStreamRefs - 1);
            if (!rec.disposed && world.isBodyRenderExportActive(rec) !== prevExport) {
              rec.flagsDirty = true;
              world.bodyFlagsDirty = true;
            }
            for (const s of slots) {
              if (!s.busy) {
                s.posBuf.destroy();
                s.velBuf?.destroy();
                s.normBuf?.destroy();
              }
            }
            slots = [];
          },
        };
      },

      reset(positions?: Float32Array, velocities?: Float32Array) {
        if (rec.disposed || world._isDisposed) return;
        // Validate both snapshots before changing the body, even if a topology rebuild is pending.
        const expected = rec.vertexCount * 3;
        validateResetSnapshot(positions, 'positions', expected);
        validateResetSnapshot(velocities, 'velocities', expected);
        rec.stateEpoch = (rec.stateEpoch + 1) >>> 0;
        rec.aabbGpuEpoch = -1;
        if (world.sleepingCfg.enabled && world.cpuState) {
          world.wakeCpuNeighborsOf(rec);
        }
        world.wakeGroup(rec.solverGroup);
        rec.positions.set(positions ?? rec.restPositions);
        if (velocities) rec.velocities.set(velocities);
        else rec.velocities.fill(0);
        // Reset pinTargets & prevPinTargets atomically to the reset positions so pinned
        // vertices never snap or interpolate back to stale pre-reset poses!
        rec.pinTargets.set(rec.positions);
        rec.prevPinTargets.set(rec.positions);
        rec.pinMovedMark.fill(0);
        rec.pinCapturedOnGpu.fill(0);
        rec.movedPinCount = 0;
        rec.activeMovedPinCount = 0;
        rec.extForces.fill(0);
        rec.hasActiveExtForce = false;
        rec.extForceDirtyMin = Infinity;
        rec.extForceDirtyMax = -1;
        world.purgePendingPatchesForBody(rec);
        if (!world.topologyDirty && rec.hasLiveState && world.gpu && world.gpu.hasTopology) {
          world.flushPendingPatchesImmediate();
          const pm = new Float32Array(rec.vertexCount * 4);
          const v0 = new Float32Array(rec.vertexCount * 4);
          const cp = new Float32Array(rec.vertexCount * 4);
          const pt = new Float32Array(rec.vertexCount * 4);
          const cpU32 = new Uint32Array(cp.buffer);
          const isSurf = rec.kind === 'cloth' ? null : new Uint8Array(rec.vertexCount);
          if (isSurf && rec.tetTopo) {
            for (let k = 0; k < rec.tetTopo.surfaceVertexIds.length; k++) {
              isSurf[rec.tetTopo.surfaceVertexIds[k]] = 1;
            }
          }
          const bodyIdx = world.bodies.indexOf(rec);
          for (let i = 0; i < rec.vertexCount; i++) {
            const px = rec.positions[i * 3];
            const py = rec.positions[i * 3 + 1];
            const pz = rec.positions[i * 3 + 2];
            pm[i * 4] = px;
            pm[i * 4 + 1] = py;
            pm[i * 4 + 2] = pz;
            pm[i * 4 + 3] = rec.masses[i];
            v0[i * 4] = rec.velocities[i * 3];
            v0[i * 4 + 1] = rec.velocities[i * 3 + 1];
            v0[i * 4 + 2] = rec.velocities[i * 3 + 2];
            pt[i * 4] = px;
            pt[i * 4 + 1] = py;
            pt[i * 4 + 2] = pz;
            const isSurfV = isSurf ? isSurf[i] !== 0 : true;
            const flags = packVertexFlags(
              isSurfV,
              rec.selfContact,
              Math.max(0, bodyIdx),
              rec.solverGroup,
              rec.pinned[i] !== 0,
              !rec.enabled,
              !rec.enabled,
              !world.isBodyRenderExportActive(rec),
            );
            cp[i * 4] = px;
            cp[i * 4 + 1] = py;
            cp[i * 4 + 2] = pz;
            cpU32[i * 4 + 3] = flags;
          }
          rec.flagsDirty = false;
          rec.wakeNeighborsPending = false;
          world.renderExportStale = false;
          const wakePad = Math.max(world.contact.queryRadius, world.contact.bodyContactRadius) + 0.05;
          if (world.sleepingCfg.enabled) {
            world.gpuWakePendingSteps = Math.max(world.gpuWakePendingSteps, 12);
            world.sleepStepsSincePoll = 10;
          }
          world.gpu.resetBodyState(
            rec.vertOffset,
            rec.vertexCount,
            rec.solverGroup,
            pm,
            v0,
            cp,
            pt,
            bodyIdx,
            world.sleepingCfg.enabled,
            wakePad,
          );
        } else if (!world.topologyDirty && rec.hasLiveState && world.cpuState) {
          const vo3 = rec.vertOffset * 3;
          world.cpuState.positions.set(rec.positions, vo3);
          world.cpuState.pinTargets.set(rec.pinTargets, vo3);
          world.cpuState.velocities.set(rec.velocities, vo3);
          world.cpuState.prevVelocities.set(rec.velocities, vo3);
          world.cpuState.externalForces.fill(0, vo3, vo3 + rec.vertexCount * 3);
          world.cpuState.history.lastGradient.fill(0, vo3, vo3 + rec.vertexCount * 3);
          world.cpuState.history.lastUpdate.fill(0, vo3, vo3 + rec.vertexCount * 3);
          const logInit = Math.log(world.weights.initialScale);
          const g3 = rec.solverGroup * 3;
          world.cpuState.history.logScale[g3] = logInit;
          world.cpuState.history.logScale[g3 + 1] = logInit;
          world.cpuState.history.logScale[g3 + 2] = logInit;
          world.cpuState.contactSnapshot = null;
        } else {
          rec.hasLiveState = false;
          world.topologyDirty = true;
        }
      },
    };

    if (rec.kind === 'cloth') {
      return Object.defineProperties(base, Object.getOwnPropertyDescriptors({
        kind: 'cloth' as const,
        triangleCount: rec.clothTopo!.numFaces,
        get material() { return rec.clothMat!; },
        setMaterial(patch: Partial<ClothMaterial>) {
          if (rec.disposed || world._isDisposed) return;
          world.wakeGroup(rec.solverGroup);
          const next = { ...rec.clothMat!, ...patch };
          validateClothMaterial(next);
          const densityChanged = next.density !== rec.clothMat!.density;
          rec.clothMat = next;
          if (densityChanged) {
            for (let i = 0; i < rec.vertexCount; i++) {
              rec.masses[i] = rec.clothTopo!.vertexArea[i] * next.density;
            }
            if (rec.hasLiveState) {
              if (world.gpu) {
                for (let i = 0; i < rec.vertexCount; i++) {
                  world.queueMassPatch(rec.vertOffset + i, rec.masses[i]);
                }
              } else if (world.cpuState) {
                world.cpuState.masses.set(rec.masses, rec.vertOffset);
              }
            }
          }
          world.materialDirty = true;
        },
      })) as ClothBody;
    }

    return Object.defineProperties(base, Object.getOwnPropertyDescriptors({
      kind: 'softbody' as const,
      tetCount: rec.tetTopo!.numTets,
      surfaceTriangleCount: rec.tetTopo!.numSurfaceFaces,
      get material() { return rec.tetMat!; },
      setMaterial(patch: Partial<SoftBodyMaterial>) {
        if (rec.disposed || world._isDisposed) return;
        world.wakeGroup(rec.solverGroup);
        const next = { ...rec.tetMat!, ...patch };
        validateSoftBodyMaterial(next);
        const densityChanged = next.density !== rec.tetMat!.density && !rec.tetDensity;
        rec.tetMat = next;
        if (densityChanged) {
          for (let i = 0; i < rec.vertexCount; i++) {
            rec.masses[i] = rec.tetTopo!.vertexVolume[i] * next.density;
          }
          if (rec.hasLiveState) {
            if (world.gpu) {
              for (let i = 0; i < rec.vertexCount; i++) {
                world.queueMassPatch(rec.vertOffset + i, rec.masses[i]);
              }
            } else if (world.cpuState) {
              world.cpuState.masses.set(rec.masses, rec.vertOffset);
            }
          }
        }
        world.materialDirty = true;
      },
    })) as SoftBody;
  }

  removeBody(body: DeformableBody): void {
    this.assertNotDisposed();
    const rec = this.bodyHandleMap.get(body);
    if (!rec || rec.disposed) return;
    rec.disposed = true;
    this.bodies = this.bodies.filter((b) => b !== rec);
    for (let i = 0; i < this.springs.length; i++) {
      const s = this.springs[i];
      if (s.body === rec) {
        s.enabled = false;
        if (s.moved) {
          s.moved = false;
          this.movedSpringCount = Math.max(0, this.movedSpringCount - 1);
        }
      }
    }
    this.springs = this.springs.filter((s) => s.body !== rec);
    for (let i = 0; i < this.stitches.length; i++) {
      const s = this.stitches[i];
      if (s.bodyA === rec || s.bodyB === rec) {
        s.enabled = false;
      }
    }
    this.stitches = this.stitches.filter((s) => s.bodyA !== rec && s.bodyB !== rec);
    if (this.attachments.some((a) => a.deformable === rec)) {
      for (const a of this.attachments) {
        if (a.deformable === rec) a.disposed = true;
      }
      this.attachments = this.attachments.filter((a) => !a.disposed);
      this.markRigidTopologyDirty();
    }
    this.topologyDirty = true;
    this.constraintsDirty = true;
  }

  // ── Rigid Bodies, Joints & Two-Way Attachments (NeDORigid) ──────────────

  private assertRigidEnabled(): ParsedNedoWeights {
    if (!this.rigidWeights) {
      throw new ConfigValidationError(
        'Rigid body support is not enabled on this World. Pass `rigid: true` (or a `RigidOptions` object) to `createWorld()` to load NeDORigid weights.',
      );
    }
    return this.rigidWeights;
  }

  addRigidBody(desc: RigidBodyDescriptor = {}): RigidBody {
    this.assertNotDisposed();
    this.assertRigidEnabled();

    const shapesIn: readonly RigidShapeDescriptor[] = desc.shapes ?? [];
    const shapes: InternalRigidShape[] = [];
    for (let i = 0; i < shapesIn.length; i++) {
      const sh = shapesIn[i];
      const friction = sh.friction ?? 0.6;
      const ke = sh.contactStiffness ?? this.rigidCfg.contactStiffness;
      const kd = sh.contactDamping ?? this.rigidCfg.contactDamping;
      const margin = sh.margin ?? this.rigidCfg.contactMargin;
      if (!Number.isFinite(friction) || friction < 0) {
        throw new ConfigValidationError(`Rigid shape[${i}] friction must be finite and >= 0.`);
      }
      if (!Number.isFinite(ke) || ke < 0 || !Number.isFinite(kd) || kd < 0 || !Number.isFinite(margin) || margin < 0) {
        throw new ConfigValidationError(`Rigid shape[${i}] contact parameters must be finite and >= 0.`);
      }
      const localPos: [number, number, number] = sh.localPosition
        ? [sh.localPosition[0], sh.localPosition[1], sh.localPosition[2]]
        : [0, 0, 0];
      const localRot = normalizeQuat(sh.localRotation);
      let extents: [number, number, number];
      if (sh.type === 'sphere') {
        if (!(sh.radius > 0) || !Number.isFinite(sh.radius)) {
          throw new ConfigValidationError(`Rigid sphere shape[${i}] radius must be > 0.`);
        }
        extents = [sh.radius, 0, 0];
      } else if (sh.type === 'box') {
        const [hx, hy, hz] = sh.halfExtents;
        if (!(hx > 0 && hy > 0 && hz > 0) || !Number.isFinite(hx + hy + hz)) {
          throw new ConfigValidationError(`Rigid box shape[${i}] halfExtents must all be > 0.`);
        }
        extents = [hx, hy, hz];
      } else {
        if (!(sh.radius > 0) || !(sh.halfHeight >= 0) || !Number.isFinite(sh.radius + sh.halfHeight)) {
          throw new ConfigValidationError(`Rigid capsule shape[${i}] radius must be > 0 and halfHeight >= 0.`);
        }
        extents = [sh.radius, sh.halfHeight, 0];
      }
      shapes.push({ type: sh.type, localPos, localRot, extents, friction, ke, kd, margin });
    }

    const kinematic = Boolean(desc.kinematic) || desc.mass === 0;
    const density = desc.density ?? 1000.0;
    if (!kinematic && desc.mass !== undefined && (!(desc.mass > 0) || !Number.isFinite(desc.mass))) {
      throw new ConfigValidationError(`RigidBody mass must be > 0 (got ${desc.mass}).`);
    }
    if (!(density > 0) || !Number.isFinite(density)) {
      throw new ConfigValidationError(`RigidBody density must be > 0 (got ${density}).`);
    }

    const mp = computeRigidMassProperties({
      kinematic,
      mass: desc.mass,
      density,
      com: desc.com,
      inertia: desc.inertia,
      shapes: shapesIn,
    });

    const pos: [number, number, number] = desc.position ? [desc.position[0], desc.position[1], desc.position[2]] : [0, 0, 0];
    const rot = normalizeQuat(desc.rotation);
    const linVel: [number, number, number] = desc.linearVelocity
      ? [desc.linearVelocity[0], desc.linearVelocity[1], desc.linearVelocity[2]]
      : [0, 0, 0];
    const angVel: [number, number, number] = desc.angularVelocity
      ? [desc.angularVelocity[0], desc.angularVelocity[1], desc.angularVelocity[2]]
      : [0, 0, 0];
    const angularDamping = desc.angularDamping ?? 0.0;
    if (!Number.isFinite(angularDamping) || angularDamping < 0) {
      throw new ConfigValidationError(`RigidBody angularDamping must be finite and >= 0 (got ${angularDamping}).`);
    }
    const collisionGroup = desc.collisionGroup ?? 0xffff;
    const collisionMask = desc.collisionMask ?? 0xffff;
    if (
      !Number.isInteger(collisionGroup) || collisionGroup < 0 || collisionGroup > 0xffff ||
      !Number.isInteger(collisionMask) || collisionMask < 0 || collisionMask > 0xffff
    ) {
      throw new ConfigValidationError(
        `RigidBody collisionGroup (${collisionGroup}) and collisionMask (${collisionMask}) must be integers in [0, 0xffff].`,
      );
    }

    // Preserve live poses of existing rigid bodies before triggering topology rebuild
    this.snapshotLiveRigidBodiesToRecords();

    const id = this.nextId++;
    const rec: InternalRigidBody = {
      id,
      index: this.rigidBodies.length,
      label: desc.label,
      kinematic,
      mass: mp.mass,
      invMass: mp.invMass,
      com: mp.com,
      inertia: mp.inertia,
      invInertia: mp.invInertia,
      angularDamping,
      pos: [...pos],
      rot: [...rot],
      restPos: [...pos],
      restRot: [...rot],
      linVel: [...linVel],
      angVel: [...angVel],
      initLinVel: [...linVel],
      initAngVel: [...angVel],
      extForce: [0, 0, 0],
      extTorque: [0, 0, 0],
      adaptiveScale: kinematic ? 0.0 : 1.0,
      collisionGroup,
      collisionMask,
      userArticulation: desc.articulation,
      shapes,
      disposed: false,
      hasLiveState: false,
      posDirtySinceSync: false,
      rotDirtySinceSync: false,
      linVelDirtySinceSync: false,
      angVelDirtySinceSync: false,
    };
    this.snapshotLiveRigidBodiesToRecords();
    this.rigidBodies.push(rec);
    this.rigidTopologyDirty = true;
    this.wakeAll();

    const world = this;
    const readCachedField = (fieldOffset: number, count: 3 | 4, fallback: number[], out?: Float32Array | number[]) => {
      world.assertNotDisposed();
      if (rec.disposed) throw new ConfigValidationError('RigidBody has been removed/disposed.');
      let src: ArrayLike<number> = fallback;
      let base = 0;
      if (!world.rigidTopologyDirty) {
        if (world.gpu) {
          const states = world.gpu.getRigidPipeline()?.getLatestBodyStates();
          if (states && states.length >= (rec.index + 1) * 16) {
            src = states;
            base = rec.index * 16 + fieldOffset;
          }
        } else if (world.cpuRigidScene) {
          const rs = world.cpuRigidScene;
          if (fieldOffset === 0) { src = rs.bodyPos; base = rec.index * 3; }
          else if (fieldOffset === 4) { src = rs.bodyRot; base = rec.index * 4; }
          else if (fieldOffset === 8) { src = rs.bodyLinVel; base = rec.index * 3; }
          else { src = rs.bodyAngVel; base = rec.index * 3; }
        }
      }
      if (out) {
        for (let c = 0; c < count; c++) out[c] = src[base + c];
        return out;
      }
      if (count === 4) return [src[base], src[base + 1], src[base + 2], src[base + 3]];
      return [src[base], src[base + 1], src[base + 2]];
    };

    const handle: RigidBody = {
      id,
      label: rec.label,
      mass: rec.mass,
      kinematic: rec.kinematic,
      com: rec.com,
      shapeCount: rec.shapes.length,
      get isDisposed() {
        return rec.disposed || world._isDisposed;
      },
      getPosition(out) {
        return readCachedField(0, 3, rec.pos, out) as [number, number, number];
      },
      getRotation(out) {
        return readCachedField(4, 4, rec.rot, out) as [number, number, number, number];
      },
      getLinearVelocity(out) {
        return readCachedField(8, 3, rec.linVel, out) as [number, number, number];
      },
      getAngularVelocity(out) {
        return readCachedField(12, 3, rec.angVel, out) as [number, number, number];
      },
      async readState() {
        world.assertNotDisposed();
        if (rec.disposed) throw new ConfigValidationError('RigidBody has been removed/disposed.');
        world.ensureRigidTopologyBuilt();
        if (world.gpu) {
          const rig = world.gpu.getRigidPipeline();
          if (rig) {
            const states = await rig.readBodyStatesNow(world._stepCount, world._simTime);
            const b = rec.index * 16;
            return {
              position: [states[b], states[b + 1], states[b + 2]],
              rotation: [states[b + 4], states[b + 5], states[b + 6], states[b + 7]],
              linearVelocity: [states[b + 8], states[b + 9], states[b + 10]],
              angularVelocity: [states[b + 12], states[b + 13], states[b + 14]],
            };
          }
        }
        const rs = world.cpuRigidScene;
        if (rs) {
          const i3 = rec.index * 3;
          const i4 = rec.index * 4;
          return {
            position: [rs.bodyPos[i3], rs.bodyPos[i3 + 1], rs.bodyPos[i3 + 2]],
            rotation: [rs.bodyRot[i4], rs.bodyRot[i4 + 1], rs.bodyRot[i4 + 2], rs.bodyRot[i4 + 3]],
            linearVelocity: [rs.bodyLinVel[i3], rs.bodyLinVel[i3 + 1], rs.bodyLinVel[i3 + 2]],
            angularVelocity: [rs.bodyAngVel[i3], rs.bodyAngVel[i3 + 1], rs.bodyAngVel[i3 + 2]],
          };
        }
        return {
          position: [...rec.pos],
          rotation: [...rec.rot],
          linearVelocity: [...rec.linVel],
          angularVelocity: [...rec.angVel],
        };
      },
      setTransform(position: Vec3Tuple, rotation?: QuatTuple) {
        world.assertNotDisposed();
        if (rec.disposed) return;
        let changed =
          !rec.kinematic ||
          rec.pos[0] !== position[0] ||
          rec.pos[1] !== position[1] ||
          rec.pos[2] !== position[2];
        rec.pos[0] = position[0];
        rec.pos[1] = position[1];
        rec.pos[2] = position[2];
        if (rotation) {
          if (writeNormalizedQuatInPlace(rec.rot, rotation)) changed = true;
        }
        if (!world.rigidTopologyDirty) {
          if (world.gpu) {
            world.gpu.getRigidPipeline()?.writeBodyPose(
              rec.index,
              rec.pos,
              rotation ? rec.rot : null,
              !rec.kinematic,
            );
          } else if (world.cpuRigidScene) {
            world.cpuRigidScene.bodyPos.set(rec.pos, rec.index * 3);
            if (rotation) world.cpuRigidScene.bodyRot.set(rec.rot, rec.index * 4);
            if (!rec.kinematic) {
              world.cpuRigidScene.bodyPosPrev.set(rec.pos, rec.index * 3);
              if (rotation) world.cpuRigidScene.bodyRotPrev.set(rec.rot, rec.index * 4);
            }
          }
        } else {
          rec.posDirtySinceSync = true;
          if (rotation) rec.rotDirtySinceSync = true;
        }
        if (changed) {
          world.wakeAll();
        }
      },
      setVelocity(linearVelocity: Vec3Tuple, angularVelocity?: Vec3Tuple) {
        world.assertNotDisposed();
        if (rec.disposed) return;
        rec.linVel[0] = linearVelocity[0];
        rec.linVel[1] = linearVelocity[1];
        rec.linVel[2] = linearVelocity[2];
        if (angularVelocity) {
          rec.angVel[0] = angularVelocity[0];
          rec.angVel[1] = angularVelocity[1];
          rec.angVel[2] = angularVelocity[2];
        }
        if (!world.rigidTopologyDirty) {
          if (world.gpu) {
            world.gpu.getRigidPipeline()?.writeBodyVelocity(
              rec.index,
              rec.linVel,
              angularVelocity ? rec.angVel : null,
            );
          } else if (world.cpuRigidScene) {
            world.cpuRigidScene.bodyLinVel.set(rec.linVel, rec.index * 3);
            if (angularVelocity) world.cpuRigidScene.bodyAngVel.set(rec.angVel, rec.index * 3);
          }
        } else {
          rec.linVelDirtySinceSync = true;
          if (angularVelocity) rec.angVelDirtySinceSync = true;
        }
      },
      applyForce(force: Vec3Tuple) {
        world.assertNotDisposed();
        if (rec.disposed) return;
        rec.extForce[0] += force[0];
        rec.extForce[1] += force[1];
        rec.extForce[2] += force[2];
        world.rigidExtWrenchDirty = true;
      },
      applyTorque(torque: Vec3Tuple) {
        world.assertNotDisposed();
        if (rec.disposed) return;
        rec.extTorque[0] += torque[0];
        rec.extTorque[1] += torque[1];
        rec.extTorque[2] += torque[2];
        world.rigidExtWrenchDirty = true;
      },
      clearForces() {
        world.assertNotDisposed();
        if (rec.disposed) return;
        rec.extForce[0] = 0; rec.extForce[1] = 0; rec.extForce[2] = 0;
        rec.extTorque[0] = 0; rec.extTorque[1] = 0; rec.extTorque[2] = 0;
        world.rigidExtWrenchDirty = true;
      },
      reset(
        position?: Vec3Tuple,
        rotation?: QuatTuple,
        linearVelocity?: Vec3Tuple,
        angularVelocity?: Vec3Tuple,
      ) {
        world.assertNotDisposed();
        if (rec.disposed) return;
        const p = position ?? rec.restPos;
        const q = rotation ? normalizeQuat(rotation) : rec.restRot;
        const lv = linearVelocity ?? rec.initLinVel;
        const av = angularVelocity ?? rec.initAngVel;
        rec.pos[0] = p[0]; rec.pos[1] = p[1]; rec.pos[2] = p[2];
        rec.rot[0] = q[0]; rec.rot[1] = q[1]; rec.rot[2] = q[2]; rec.rot[3] = q[3];
        rec.linVel[0] = lv[0]; rec.linVel[1] = lv[1]; rec.linVel[2] = lv[2];
        rec.angVel[0] = av[0]; rec.angVel[1] = av[1]; rec.angVel[2] = av[2];
        rec.extForce[0] = 0; rec.extForce[1] = 0; rec.extForce[2] = 0;
        rec.extTorque[0] = 0; rec.extTorque[1] = 0; rec.extTorque[2] = 0;
        rec.adaptiveScale = rec.kinematic ? 0.0 : 1.0;
        if (!world.rigidTopologyDirty) {
          if (world.gpu) {
            world.gpu.getRigidPipeline()?.resetBody(
              rec.index,
              rec.pos,
              rec.rot,
              rec.linVel,
              rec.angVel,
              rec.adaptiveScale,
              rec.angularDamping,
            );
          } else if (world.cpuRigidScene) {
            const rs = world.cpuRigidScene;
            const i3 = rec.index * 3;
            const i4 = rec.index * 4;
            const i6 = rec.index * 6;
            rs.bodyPos.set(rec.pos, i3);
            rs.bodyPosPrev.set(rec.pos, i3);
            rs.bodyRot.set(rec.rot, i4);
            rs.bodyRotPrev.set(rec.rot, i4);
            rs.bodyLinVel.set(rec.linVel, i3);
            rs.bodyAngVel.set(rec.angVel, i3);
            rs.bodyExtForce.set(rec.extForce, i3);
            rs.bodyExtTorque.set(rec.extTorque, i3);
            rs.adaptiveScale[rec.index] = rec.adaptiveScale;
            rs.history.rotation.set(rec.rot, i4);
            rs.history.lastGradient.fill(0, i6, i6 + 6);
            rs.history.lastUpdate.fill(0, i6, i6 + 6);
            const w = rs.history.historyWindow;
            if (w > 1) {
              const oOff = rec.index * (w - 1) * 12;
              rs.history.older.fill(0, oOff, oOff + (w - 1) * 12);
            }
          }
          // Reset unwrapped anglePrev on revolute joints attached to this body so reset never triggers phantom 2pi*k torque
          for (let j = 0; j < world.joints.length; j++) {
            const jt = world.joints[j];
            if (jt.disposed || jt.type !== 'revolute') continue;
            if (jt.child !== rec && jt.parent !== rec) continue;
            if (world.gpu) {
              world.gpu.getRigidPipeline()?.resetJointAnglePrev(jt.index, jt.restAngle);
            } else if (world.cpuRigidScene && world.cpuRigidScene.joints[jt.index]) {
              world.cpuRigidScene.joints[jt.index].anglePrev = jt.restAngle;
            }
          }
        } else {
          rec.hasLiveState = false;
          rec.posDirtySinceSync = true;
          rec.rotDirtySinceSync = true;
          rec.linVelDirtySinceSync = true;
          rec.angVelDirtySinceSync = true;
          for (let j = 0; j < world.joints.length; j++) {
            const jt = world.joints[j];
            if (jt.disposed || jt.type !== 'revolute') continue;
            if (jt.child === rec || jt.parent === rec) {
              jt.hasLiveState = false;
            }
          }
        }
        world.wakeAll();
      },
    };
    this.rigidHandleMap.set(handle, rec);
    return handle;
  }

  private markRigidTopologyDirty(): void {
    this.snapshotLiveRigidBodiesToRecords();
    this.rigidTopologyDirty = true;
  }

  private snapshotLiveRigidBodiesToRecords(): void {
    if (this.rigidTopologyDirty || this.rigidBodies.length === 0) return;
    if (this.gpu) {
      const states = this.gpu.getRigidPipeline()?.getLatestBodyStates();
      if (states && states.length >= this.rigidBodies.length * 16) {
        for (let i = 0; i < this.rigidBodies.length; i++) {
          const rb = this.rigidBodies[i];
          if (rb.disposed) continue;
          const b = i * 16;
          rb.pos[0] = states[b]; rb.pos[1] = states[b + 1]; rb.pos[2] = states[b + 2];
          rb.rot[0] = states[b + 4]; rb.rot[1] = states[b + 5]; rb.rot[2] = states[b + 6]; rb.rot[3] = states[b + 7];
          rb.linVel[0] = states[b + 8]; rb.linVel[1] = states[b + 9]; rb.linVel[2] = states[b + 10];
          rb.adaptiveScale = states[b + 11];
          rb.angVel[0] = states[b + 12]; rb.angVel[1] = states[b + 13]; rb.angVel[2] = states[b + 14];
        }
      }
    } else if (this.cpuRigidScene) {
      const rs = this.cpuRigidScene;
      for (let i = 0; i < this.rigidBodies.length; i++) {
        const rb = this.rigidBodies[i];
        if (rb.disposed) continue;
        rb.pos[0] = rs.bodyPos[i * 3]; rb.pos[1] = rs.bodyPos[i * 3 + 1]; rb.pos[2] = rs.bodyPos[i * 3 + 2];
        rb.rot[0] = rs.bodyRot[i * 4]; rb.rot[1] = rs.bodyRot[i * 4 + 1]; rb.rot[2] = rs.bodyRot[i * 4 + 2]; rb.rot[3] = rs.bodyRot[i * 4 + 3];
        rb.linVel[0] = rs.bodyLinVel[i * 3]; rb.linVel[1] = rs.bodyLinVel[i * 3 + 1]; rb.linVel[2] = rs.bodyLinVel[i * 3 + 2];
        rb.angVel[0] = rs.bodyAngVel[i * 3]; rb.angVel[1] = rs.bodyAngVel[i * 3 + 1]; rb.angVel[2] = rs.bodyAngVel[i * 3 + 2];
        rb.adaptiveScale = rs.adaptiveScale[i];
      }
    }
  }

  removeRigidBody(body: RigidBody): void {
    this.assertNotDisposed();
    const rec = this.rigidHandleMap.get(body);
    if (!rec || rec.disposed) return;
    this.snapshotLiveRigidBodiesToRecords();
    rec.disposed = true;
    this.rigidBodies = this.rigidBodies.filter((b) => b !== rec);
    for (const j of this.joints) {
      if (j.parent === rec || j.child === rec) j.disposed = true;
    }
    this.joints = this.joints.filter((j) => !j.disposed);
    for (const a of this.attachments) {
      if (a.body === rec) a.disposed = true;
    }
    this.attachments = this.attachments.filter((a) => !a.disposed);
    this.rigidTopologyDirty = true;
    this.wakeAll();
  }

  addJoint(desc: JointDescriptor): JointHandle {
    this.assertNotDisposed();
    this.assertRigidEnabled();

    const childRec = this.rigidHandleMap.get(desc.child);
    if (!childRec || childRec.disposed) {
      throw new ConfigValidationError('Joint child RigidBody does not belong to this World or was disposed.');
    }
    let parentRec: InternalRigidBody | null = null;
    if (desc.parent !== null) {
      const p = this.rigidHandleMap.get(desc.parent);
      if (!p || p.disposed) {
        throw new ConfigValidationError('Joint parent RigidBody does not belong to this World or was disposed.');
      }
      if (p === childRec) {
        throw new ConfigValidationError('Joint parent and child cannot be the same RigidBody.');
      }
      parentRec = p;
    }

    const typeCode =
      desc.type === 'fixed'
        ? JOINT_TYPE_FIXED
        : desc.type === 'ball'
          ? JOINT_TYPE_BALL
          : desc.type === 'revolute'
            ? JOINT_TYPE_REVOLUTE
            : desc.type === 'prismatic'
              ? JOINT_TYPE_PRISMATIC
              : desc.type === 'distance'
                ? JOINT_TYPE_DISTANCE
                : -1;
    if (typeCode < 0) {
      throw new ConfigValidationError(`Unsupported joint type: ${String(desc.type)}.`);
    }

    const defaultAxis: Vec3Tuple = desc.type === 'prismatic' ? [1, 0, 0] : [0, 1, 0];
    const axis = normalizeVec3(desc.axis ?? defaultAxis);
    const linearKe = desc.linearStiffness ?? 1e5;
    const angularKe = desc.angularStiffness ?? 1e5;
    const linearKd = desc.linearDamping ?? 0.0;
    const angularKd = desc.angularDamping ?? 0.0;
    const limitLower =
      desc.limitLower !== undefined
        ? desc.limitLower
        : desc.type === 'distance'
          ? 0.0
          : -1e30;
    const limitUpper =
      desc.limitUpper !== undefined
        ? desc.limitUpper
        : desc.type === 'distance'
          ? -1.0
          : 1e30;
    const limitKe =
      desc.limitStiffness ?? (desc.type === 'revolute' ? angularKe : linearKe);
    const limitKd = desc.limitDamping ?? 0.0;
    const targetQ = desc.targetPosition ?? 0.0;
    const targetQd = desc.targetVelocity ?? 0.0;
    const driveKe = desc.driveStiffness ?? 0.0;
    const driveKd = desc.driveDamping ?? 0.0;

    const id = this.nextId++;
    const rec: InternalJoint = {
      id,
      index: this.joints.length,
      type: desc.type,
      typeCode,
      label: desc.label,
      parent: parentRec,
      child: childRec,
      parentAnchor: desc.parentAnchor ? [desc.parentAnchor[0], desc.parentAnchor[1], desc.parentAnchor[2]] : [0, 0, 0],
      parentRot: normalizeQuat(desc.parentRotation),
      childAnchor: desc.childAnchor ? [desc.childAnchor[0], desc.childAnchor[1], desc.childAnchor[2]] : [0, 0, 0],
      childRot: normalizeQuat(desc.childRotation),
      axis,
      linearKe,
      angularKe,
      linearKd,
      angularKd,
      limitLower,
      limitUpper,
      limitKe,
      limitKd,
      targetQ,
      targetQd,
      driveKe,
      driveKd,
      restAngle: 0.0,
      collideConnected: desc.collideConnected ?? false,
      enabled: desc.enabled ?? true,
      disposed: false,
      hasLiveState: false,
    };
    this.joints.push(rec);
    this.markRigidTopologyDirty();

    const world = this;
    return {
      id,
      type: rec.type,
      label: rec.label,
      parent: desc.parent,
      child: desc.child,
      get isDisposed() {
        return rec.disposed || world._isDisposed;
      },
      setTargetPosition(target: number) {
        world.assertNotDisposed();
        if (rec.disposed || !Number.isFinite(target)) return;
        rec.targetQ = target;
        if (!world.rigidTopologyDirty) {
          if (world.gpu) {
            world.gpu.getRigidPipeline()?.writeJointTargets(rec.index, rec.targetQ, rec.targetQd);
          } else if (world.cpuRigidScene && world.cpuRigidScene.joints[rec.index]) {
            world.cpuRigidScene.joints[rec.index].targetQ = rec.targetQ;
          }
        }
      },
      setTargetVelocity(targetVelocity: number) {
        world.assertNotDisposed();
        if (rec.disposed || !Number.isFinite(targetVelocity)) return;
        rec.targetQd = targetVelocity;
        if (!world.rigidTopologyDirty) {
          if (world.gpu) {
            world.gpu.getRigidPipeline()?.writeJointTargets(rec.index, rec.targetQ, rec.targetQd);
          } else if (world.cpuRigidScene && world.cpuRigidScene.joints[rec.index]) {
            world.cpuRigidScene.joints[rec.index].targetQd = rec.targetQd;
          }
        }
      },
      setEnabled(enabled: boolean) {
        world.assertNotDisposed();
        if (rec.disposed || rec.enabled === enabled) return;
        rec.enabled = enabled;
        world.markRigidTopologyDirty();
      },
      dispose() {
        if (rec.disposed) return;
        rec.disposed = true;
        world.joints = world.joints.filter((j) => j !== rec);
        world.markRigidTopologyDirty();
      },
    };
  }

  addAttachment(desc: AttachmentDescriptor): AttachmentHandle {
    this.assertNotDisposed();
    this.assertRigidEnabled();

    const bodyRec = this.rigidHandleMap.get(desc.body);
    if (!bodyRec || bodyRec.disposed) {
      throw new ConfigValidationError('Attachment RigidBody does not belong to this World or was disposed.');
    }
    const defRec = this.bodyHandleMap.get(desc.deformable);
    if (!defRec || defRec.disposed) {
      throw new ConfigValidationError('Attachment DeformableBody does not belong to this World or was disposed.');
    }
    if (!Number.isInteger(desc.vertexIndex) || desc.vertexIndex < 0 || desc.vertexIndex >= defRec.vertexCount) {
      throw new ConfigValidationError(
        `Attachment vertexIndex ${desc.vertexIndex} out of bounds [0, ${defRec.vertexCount}).`,
      );
    }
    const stiffness = desc.stiffness ?? 1e4;
    const damping = desc.damping ?? 0.0;
    if (!(stiffness >= 0) || !Number.isFinite(stiffness) || !(damping >= 0) || !Number.isFinite(damping)) {
      throw new ConfigValidationError('Attachment stiffness and damping must be finite and >= 0.');
    }

    this.snapshotLiveRigidBodiesToRecords();
    let localPoint: [number, number, number];
    if (desc.localPoint) {
      localPoint = [desc.localPoint[0], desc.localPoint[1], desc.localPoint[2]];
    } else {
      const v3 = desc.vertexIndex * 3;
      const vx = defRec.positions[v3];
      const vy = defRec.positions[v3 + 1];
      const vz = defRec.positions[v3 + 2];
      const bPos = desc.body.getPosition();
      const bRot = desc.body.getRotation();
      localPoint = quatRotateInv(bRot, [vx - bPos[0], vy - bPos[1], vz - bPos[2]]);
    }

    const id = this.nextId++;
    const rec: InternalAttachment = {
      id,
      body: bodyRec,
      deformable: defRec,
      localVertex: desc.vertexIndex,
      localPoint,
      stiffness,
      damping,
      enabled: desc.enabled ?? true,
      disposed: false,
    };
    this.attachments.push(rec);
    this.rigidTopologyDirty = true;
    if (rec.enabled) this.wakeGroup(defRec.solverGroup);

    const world = this;
    return {
      id,
      body: desc.body,
      deformable: desc.deformable,
      vertexIndex: desc.vertexIndex,
      get isDisposed() {
        return rec.disposed || world._isDisposed;
      },
      setStiffness(k: number) {
        world.assertNotDisposed();
        if (rec.disposed || !(k >= 0) || !Number.isFinite(k)) return;
        rec.stiffness = k;
        world.markRigidTopologyDirty();
        if (rec.enabled) world.wakeGroup(rec.deformable.solverGroup);
      },
      setDamping(d: number) {
        world.assertNotDisposed();
        if (rec.disposed || !(d >= 0) || !Number.isFinite(d)) return;
        rec.damping = d;
        world.markRigidTopologyDirty();
        if (rec.enabled) world.wakeGroup(rec.deformable.solverGroup);
      },
      setEnabled(enabled: boolean) {
        world.assertNotDisposed();
        if (rec.disposed || rec.enabled === enabled) return;
        rec.enabled = enabled;
        world.markRigidTopologyDirty();
        world.wakeGroup(rec.deformable.solverGroup);
      },
      dispose() {
        if (rec.disposed) return;
        rec.disposed = true;
        world.attachments = world.attachments.filter((a) => a !== rec);
        world.markRigidTopologyDirty();
        world.wakeGroup(rec.deformable.solverGroup);
      },
    };
  }

  // ── Colliders ───────────────────────────────────────────────────────────

  addCollider(desc: ColliderDescriptor): Collider {
    this.assertNotDisposed();
    const id = this.nextId++;
    const friction = desc.friction ?? 0.6;
    if (!Number.isFinite(friction) || friction < 0) {
      throw new ConfigValidationError(`Collider friction must be finite and >= 0 (got ${friction}).`);
    }
    const collisionGroup = validateCollisionBits(desc.collisionGroup, 'collider.collisionGroup');
    const collisionMask = validateCollisionBits(desc.collisionMask, 'collider.collisionMask');

    if (desc.type === 'trimesh') {
      if (!this.gpu) {
        throw new ConfigValidationError('trimesh BVH colliders require the WebGPU backend.');
      }
      const bvh = buildFlatBvh(desc.positions, desc.indices);
      const initPos: [number, number, number] = desc.position ? [...desc.position] : [0, 0, 0];
      const initQuat = normalizeQuat(desc.rotation);
      const tm = this.gpu.addTriMeshCollider(
        id,
        bvh,
        friction,
        desc.maxQueryDist ?? 0.05,
        initPos,
        initQuat,
        packCollisionFilter(collisionGroup, collisionMask),
      );
      this.triMeshColliders.set(id, tm);
      this.wakeAll();
      const triIndices = new Uint32Array(desc.indices);
      const world = this;
      return {
        id,
        type: 'trimesh',
        label: desc.label,
        setTransform(position: Vec3Tuple, rotation?: QuatTuple, options?: KinematicTransformOptions) {
          let changed =
            tm.pos[0] !== position[0] || tm.pos[1] !== position[1] || tm.pos[2] !== position[2];
          tm.pos[0] = position[0]; tm.pos[1] = position[1]; tm.pos[2] = position[2];
          if (rotation) {
            if (writeNormalizedQuatInPlace(tm.quat, rotation)) changed = true;
          }
          if (options?.teleport) {
            tm.prevPos[0] = tm.pos[0]; tm.prevPos[1] = tm.pos[1]; tm.prevPos[2] = tm.pos[2];
            tm.prevQuat[0] = tm.quat[0]; tm.prevQuat[1] = tm.quat[1];
            tm.prevQuat[2] = tm.quat[2]; tm.prevQuat[3] = tm.quat[3];
            changed = true;
          }
          if (changed) {
            world.wakeAll();
          }
        },
        updateMeshPositions: (positions: Float32Array) => {
          if (world._isDisposed || !world.triMeshColliders.has(id) || !world.gpu) return;
          const updated = buildFlatBvh(positions, triIndices);
          world.gpu.updateTriMeshBvh(tm, updated);
          world.wakeAll();
        },
        setFriction(f: number) { tm.friction = Math.max(0, f); },
        setEnabled(en: boolean) {
          tm.enabled = en;
          world.wakeAll();
        },
      };
    }

    let col: InternalAnalyticCollider;
    if (desc.type === 'plane') {
      const n = normalizeVec3(desc.normal);
      col = {
        id, type: 'plane', label: desc.label, enabled: true, friction,
        p0: n, p1: [desc.offset, 0, 0],
        prevP0: [...n], prevP1: [desc.offset, 0, 0],
        quat: [0, 0, 0, 1], prevQuat: [0, 0, 0, 1],
        radius: 0, collisionGroup, collisionMask,
        baseNormal: [...n],
        interpStartP0: [...n], interpStartP1: [desc.offset, 0, 0], interpStartQuat: [0, 0, 0, 1],
        interpEndP0: [...n], interpEndP1: [desc.offset, 0, 0], interpEndQuat: [0, 0, 0, 1],
      };
    } else if (desc.type === 'sphere') {
      if (!(desc.radius > 0)) throw new ConfigValidationError(`Sphere collider radius must be > 0.`);
      col = {
        id, type: 'sphere', label: desc.label, enabled: true, friction,
        p0: [...desc.center], p1: [0, 0, 0],
        prevP0: [...desc.center], prevP1: [0, 0, 0],
        quat: [0, 0, 0, 1], prevQuat: [0, 0, 0, 1],
        radius: desc.radius, collisionGroup, collisionMask,
        interpStartP0: [...desc.center], interpStartP1: [0, 0, 0], interpStartQuat: [0, 0, 0, 1],
        interpEndP0: [...desc.center], interpEndP1: [0, 0, 0], interpEndQuat: [0, 0, 0, 1],
      };
    } else if (desc.type === 'capsule') {
      if (!(desc.radius > 0)) throw new ConfigValidationError(`Capsule collider radius must be > 0.`);
      const mid: [number, number, number] = [
        0.5 * (desc.a[0] + desc.b[0]),
        0.5 * (desc.a[1] + desc.b[1]),
        0.5 * (desc.a[2] + desc.b[2]),
      ];
      col = {
        id, type: 'capsule', label: desc.label, enabled: true, friction,
        p0: [...desc.a], p1: [...desc.b],
        prevP0: [...desc.a], prevP1: [...desc.b],
        quat: [0, 0, 0, 1], prevQuat: [0, 0, 0, 1],
        radius: desc.radius, collisionGroup, collisionMask,
        baseCapA: [desc.a[0] - mid[0], desc.a[1] - mid[1], desc.a[2] - mid[2]],
        baseCapB: [desc.b[0] - mid[0], desc.b[1] - mid[1], desc.b[2] - mid[2]],
        interpStartP0: [...desc.a], interpStartP1: [...desc.b], interpStartQuat: [0, 0, 0, 1],
        interpEndP0: [...desc.a], interpEndP1: [...desc.b], interpEndQuat: [0, 0, 0, 1],
      };
    } else if (desc.type === 'cylinder') {
      if (!(desc.radius > 0) || !(desc.halfHeight > 0)) {
        throw new ConfigValidationError(`Cylinder collider radius and halfHeight must be > 0.`);
      }
      const q = normalizeQuat(desc.rotation);
      col = {
        id, type: 'cylinder', label: desc.label, enabled: true, friction,
        p0: [...desc.center], p1: [desc.halfHeight, 0, 0],
        prevP0: [...desc.center], prevP1: [desc.halfHeight, 0, 0],
        quat: q, prevQuat: [...q],
        radius: desc.radius, collisionGroup, collisionMask,
        interpStartP0: [...desc.center], interpStartP1: [desc.halfHeight, 0, 0], interpStartQuat: [...q],
        interpEndP0: [...desc.center], interpEndP1: [desc.halfHeight, 0, 0], interpEndQuat: [...q],
      };
    } else {
      const q = normalizeQuat(desc.rotation);
      col = {
        id, type: 'box', label: desc.label, enabled: true, friction,
        p0: [...desc.center], p1: [...desc.halfExtents],
        prevP0: [...desc.center], prevP1: [...desc.halfExtents],
        quat: q, prevQuat: [...q],
        radius: 0, collisionGroup, collisionMask,
        interpStartP0: [...desc.center], interpStartP1: [...desc.halfExtents], interpStartQuat: [...q],
        interpEndP0: [...desc.center], interpEndP1: [...desc.halfExtents], interpEndQuat: [...q],
      };
    }

    this.analyticColliders.push(col);
    this.collidersDirty = true;
    this.wakeAll();

    const world = this;
    return {
      id,
      type: col.type,
      label: col.label,
      setTransform(position: Vec3Tuple, rotation?: QuatTuple, options?: KinematicTransformOptions) {
        let changed = false;
        if (col.type === 'plane') {
          if (rotation && col.baseNormal) {
            if (writeNormalizedQuatInPlace(col.quat, rotation)) changed = true;
            const qx = col.quat[0], qy = col.quat[1], qz = col.quat[2], qw = col.quat[3];
            const bx = col.baseNormal[0], by = col.baseNormal[1], bz = col.baseNormal[2];
            const tx = 2 * (qy * bz - qz * by);
            const ty = 2 * (qz * bx - qx * bz);
            const tz = 2 * (qx * by - qy * bx);
            const nx = bx + qw * tx + (qy * tz - qz * ty);
            const ny = by + qw * ty + (qz * tx - qx * tz);
            const nz = bz + qw * tz + (qx * ty - qy * tx);
            const inv = 1 / (Math.hypot(nx, ny, nz) || 1);
            const unx = nx * inv, uny = ny * inv, unz = nz * inv;
            if (col.p0[0] !== unx || col.p0[1] !== uny || col.p0[2] !== unz) {
              col.p0[0] = unx; col.p0[1] = uny; col.p0[2] = unz;
              changed = true;
            }
          }
          const nextOff = position[0] * col.p0[0] + position[1] * col.p0[1] + position[2] * col.p0[2];
          if (col.p1[0] !== nextOff) {
            col.p1[0] = nextOff;
            changed = true;
          }
        } else if (col.type === 'capsule' && col.baseCapA && col.baseCapB) {
          if (rotation) {
            if (writeNormalizedQuatInPlace(col.quat, rotation)) changed = true;
          }
          const qx = col.quat[0], qy = col.quat[1], qz = col.quat[2], qw = col.quat[3];
          const ax = col.baseCapA[0], ay = col.baseCapA[1], az = col.baseCapA[2];
          const tax = 2 * (qy * az - qz * ay);
          const tay = 2 * (qz * ax - qx * az);
          const taz = 2 * (qx * ay - qy * ax);
          const nextP0x = position[0] + ax + qw * tax + (qy * taz - qz * tay);
          const nextP0y = position[1] + ay + qw * tay + (qz * tax - qx * taz);
          const nextP0z = position[2] + az + qw * taz + (qx * tay - qy * tax);

          const bx = col.baseCapB[0], by = col.baseCapB[1], bz = col.baseCapB[2];
          const tbx = 2 * (qy * bz - qz * by);
          const tby = 2 * (qz * bx - qx * bz);
          const tbz = 2 * (qx * by - qy * bx);
          const nextP1x = position[0] + bx + qw * tbx + (qy * tbz - qz * tby);
          const nextP1y = position[1] + by + qw * tby + (qz * tbx - qx * tbz);
          const nextP1z = position[2] + bz + qw * tbz + (qx * tby - qy * tbx);
          if (
            col.p0[0] !== nextP0x || col.p0[1] !== nextP0y || col.p0[2] !== nextP0z ||
            col.p1[0] !== nextP1x || col.p1[1] !== nextP1y || col.p1[2] !== nextP1z
          ) {
            col.p0[0] = nextP0x; col.p0[1] = nextP0y; col.p0[2] = nextP0z;
            col.p1[0] = nextP1x; col.p1[1] = nextP1y; col.p1[2] = nextP1z;
            changed = true;
          }
        } else {
          if (col.p0[0] !== position[0] || col.p0[1] !== position[1] || col.p0[2] !== position[2]) {
            col.p0[0] = position[0]; col.p0[1] = position[1]; col.p0[2] = position[2];
            changed = true;
          }
          if (rotation) {
            if (writeNormalizedQuatInPlace(col.quat, rotation)) changed = true;
          }
        }
        if (options?.teleport) {
          col.prevP0[0] = col.p0[0]; col.prevP0[1] = col.p0[1]; col.prevP0[2] = col.p0[2];
          col.prevP1[0] = col.p1[0]; col.prevP1[1] = col.p1[1]; col.prevP1[2] = col.p1[2];
          col.prevQuat[0] = col.quat[0]; col.prevQuat[1] = col.quat[1];
          col.prevQuat[2] = col.quat[2]; col.prevQuat[3] = col.quat[3];
          changed = true;
        }
        if (changed) {
          world.collidersDirty = true;
          world.wakeAll();
        }
      },
      setFriction(f: number) {
        col.friction = Math.max(0, f);
        world.collidersDirty = true;
      },
      setEnabled(en: boolean) {
        col.enabled = en;
        world.collidersDirty = true;
        world.wakeAll();
      },
    };
  }

  removeCollider(collider: Collider): void {
    this.assertNotDisposed();
    if (this.triMeshColliders.has(collider.id)) {
      this.gpu?.removeTriMeshCollider(collider.id);
      this.triMeshColliders.delete(collider.id);
      this.tmInterpScratch.delete(collider.id);
      this.wakeAll();
      return;
    }
    this.analyticColliders = this.analyticColliders.filter((c) => c.id !== collider.id);
    this.collidersDirty = true;
    this.wakeAll();
  }

  // ── Springs & Stitches ──────────────────────────────────────────────────

  addSpring(desc: SpringDescriptor): SpringHandle {
    this.assertNotDisposed();
    const rec = this.bodyHandleMap.get(desc.body);
    if (!rec || rec.disposed) throw new ConfigValidationError('Spring body does not belong to this World.');

    const localVerts: [number, number, number, number] = [0, 0, 0, 0];
    const weights: [number, number, number, number] = [0, 0, 0, 0];

    if (desc.vertices && desc.vertices.length > 0) {
      const n = desc.vertices.length;
      const pairs: Array<{ v: number; w: number }> = [];
      for (let i = 0; i < n; i++) {
        const v = desc.vertices[i];
        if (v < 0 || v >= rec.vertexCount) {
          throw new ConfigValidationError(`Spring vertex ${v} out of bounds [0, ${rec.vertexCount}).`);
        }
        const rawW = desc.weights ? desc.weights[i] : 1 / n;
        if (!Number.isFinite(rawW) || rawW < 0) {
          throw new ConfigValidationError(`Spring weight must be finite and >= 0 (got ${rawW}).`);
        }
        if (rawW > 0) pairs.push({ v, w: rawW });
      }
      if (pairs.length === 0) {
        throw new ConfigValidationError('Spring must have at least one positive weight.');
      }
      if (pairs.length > 4) {
        pairs.sort((a, b) => b.w - a.w);
        pairs.length = 4;
      }
      let wSum = 0;
      for (const p of pairs) wSum += p.w;
      for (let i = 0; i < pairs.length; i++) {
        localVerts[i] = pairs[i].v;
        weights[i] = pairs[i].w / wSum;
      }
    } else if (desc.vertexIndex !== undefined) {
      const v0 = desc.vertexIndex;
      if (v0 < 0 || v0 >= rec.vertexCount) {
        throw new ConfigValidationError(`Spring vertexIndex ${v0} out of bounds.`);
      }
      if (desc.radius && desc.radius > 0) {
        const r2 = desc.radius * desc.radius;
        const cx = rec.restPositions[v0 * 3];
        const cy = rec.restPositions[v0 * 3 + 1];
        const cz = rec.restPositions[v0 * 3 + 2];
        const cands: Array<{ v: number; w: number }> = [];
        for (let i = 0; i < rec.vertexCount; i++) {
          const dx = rec.restPositions[i * 3] - cx;
          const dy = rec.restPositions[i * 3 + 1] - cy;
          const dz = rec.restPositions[i * 3 + 2] - cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < r2) {
            const t = 1 - d2 / r2;
            cands.push({ v: i, w: t * t });
          }
        }
        cands.sort((a, b) => b.w - a.w);
        if (cands.length > 4) cands.length = 4;
        let wSum = 0;
        for (const c of cands) wSum += c.w;
        for (let i = 0; i < cands.length; i++) {
          localVerts[i] = cands[i].v;
          weights[i] = cands[i].w / wSum;
        }
      } else {
        localVerts[0] = v0;
        weights[0] = 1.0;
      }
    } else {
      throw new ConfigValidationError('addSpring requires either `vertexIndex` or `vertices`.');
    }

    const stiffness = desc.stiffness ?? 500;
    const maxForce = Math.max(0, desc.maxForce ?? 0);
    const damping = Math.max(0, desc.damping ?? 0);

    const sp: InternalSpring = {
      id: this.nextId++,
      body: rec,
      localVerts,
      weights,
      target: [desc.target[0], desc.target[1], desc.target[2]],
      prevTarget: [desc.target[0], desc.target[1], desc.target[2]],
      interpStart: [desc.target[0], desc.target[1], desc.target[2]],
      interpEnd: [desc.target[0], desc.target[1], desc.target[2]],
      moved: false,
      stiffness,
      maxForce,
      damping,
      enabled: true,
    };
    this.springs.push(sp);
    this.constraintsDirty = true;
    this.wakeGroup(rec.solverGroup);
    const handle: SpringHandle = {
      id: sp.id,
      setTarget: (t: Vec3Tuple, options?: KinematicTransformOptions) => {
        if (!sp.enabled || sp.body.disposed || this._isDisposed) return;
        this.updateSpringTarget(sp, t[0], t[1], t[2], options?.teleport === true);
      },
      setStiffness: (k: number) => {
        if (!sp.enabled || sp.body.disposed || this._isDisposed) return;
        sp.stiffness = Math.max(0, k);
        this.constraintsDirty = true;
        this.wakeGroup(rec.solverGroup);
      },
      setMaxForce: (f: number) => {
        if (!sp.enabled || sp.body.disposed || this._isDisposed) return;
        sp.maxForce = Math.max(0, f);
        this.constraintsDirty = true;
      },
      setDamping: (d: number) => {
        if (!sp.enabled || sp.body.disposed || this._isDisposed) return;
        sp.damping = Math.max(0, d);
        this.constraintsDirty = true;
      },
      dispose: () => {
        if (!sp.enabled) return;
        sp.enabled = false;
        if (sp.moved) {
          sp.moved = false;
          this.movedSpringCount = Math.max(0, this.movedSpringCount - 1);
        }
        this.springs = this.springs.filter((s) => s !== sp);
        if (!this._isDisposed) {
          this.constraintsDirty = true;
          if (!rec.disposed) this.wakeGroup(rec.solverGroup);
        }
      },
    };
    this.springHandleMap.set(handle, sp);
    return handle;
  }

  private updateSpringTarget(sp: InternalSpring, tx: number, ty: number, tz: number, teleport: boolean): void {
    sp.target[0] = tx;
    sp.target[1] = ty;
    sp.target[2] = tz;
    if (teleport || !this.kinematicInterpolation) {
      sp.prevTarget[0] = tx;
      sp.prevTarget[1] = ty;
      sp.prevTarget[2] = tz;
      if (sp.moved) {
        sp.moved = false;
        this.movedSpringCount = Math.max(0, this.movedSpringCount - 1);
      }
    } else if (sp.prevTarget[0] !== tx || sp.prevTarget[1] !== ty || sp.prevTarget[2] !== tz) {
      if (!sp.moved) {
        sp.moved = true;
        this.movedSpringCount++;
      }
    }
    this.constraintsDirty = true;
    this.wakeGroup(sp.body.solverGroup);
  }

  setSpringTargets(handles: readonly SpringHandle[], targets: Float32Array, options?: KinematicTransformOptions): void {
    this.assertNotDisposed();
    const count = handles.length;
    if (targets.length < count * 3) {
      throw new ConfigValidationError(
        `setSpringTargets: targets length (${targets.length}) must be >= handles.length * 3 (${count * 3}).`,
      );
    }
    const teleport = options?.teleport === true;
    for (let i = 0; i < count; i++) {
      const sp = this.springHandleMap.get(handles[i]);
      if (!sp || !sp.enabled || sp.body.disposed) continue;
      const o = i * 3;
      this.updateSpringTarget(sp, targets[o], targets[o + 1], targets[o + 2], teleport);
    }
  }

  addStitch(desc: StitchDescriptor): StitchHandle {
    this.assertNotDisposed();
    const recA = this.bodyHandleMap.get(desc.bodyA);
    const recB = this.bodyHandleMap.get(desc.bodyB);
    if (!recA || recA.disposed || !recB || recB.disposed) {
      throw new ConfigValidationError('Stitch bodies must belong to this World.');
    }
    if (!Number.isInteger(desc.vertexA) || desc.vertexA < 0 || desc.vertexA >= recA.vertexCount) {
      throw new ConfigValidationError(`Stitch vertexA ${desc.vertexA} out of bounds [0, ${recA.vertexCount}).`);
    }
    if (!Number.isInteger(desc.edgeVertexB0) || desc.edgeVertexB0 < 0 || desc.edgeVertexB0 >= recB.vertexCount) {
      throw new ConfigValidationError(`Stitch edgeVertexB0 ${desc.edgeVertexB0} out of bounds [0, ${recB.vertexCount}).`);
    }
    if (!Number.isInteger(desc.edgeVertexB1) || desc.edgeVertexB1 < 0 || desc.edgeVertexB1 >= recB.vertexCount) {
      throw new ConfigValidationError(`Stitch edgeVertexB1 ${desc.edgeVertexB1} out of bounds [0, ${recB.vertexCount}).`);
    }
    const ratio = desc.ratio ?? 0;
    const stiffness = desc.stiffness ?? 1000;
    if (!Number.isFinite(ratio)) {
      throw new ConfigValidationError(`Stitch ratio must be finite (got ${ratio}).`);
    }
    if (!Number.isFinite(stiffness) || stiffness < 0) {
      throw new ConfigValidationError(`Stitch stiffness must be finite and >= 0 (got ${stiffness}).`);
    }
    const st: InternalStitch = {
      id: this.nextId++,
      bodyA: recA,
      localA: desc.vertexA,
      bodyB: recB,
      localB0: desc.edgeVertexB0,
      localB1: desc.edgeVertexB1,
      ratio,
      stiffness,
      enabled: true,
    };
    this.stitches.push(st);
    this.constraintsDirty = true;
    this.filtersDirty = true;
    this.wakeGroup(recA.solverGroup);
    this.wakeGroup(recB.solverGroup);
    return {
      id: st.id,
      setStiffness: (k: number) => {
        if (!st.enabled || st.bodyA.disposed || st.bodyB.disposed || this._isDisposed) return;
        st.stiffness = Math.max(0, k);
        this.constraintsDirty = true;
        this.wakeGroup(recA.solverGroup);
        this.wakeGroup(recB.solverGroup);
      },
      dispose: () => {
        if (!st.enabled) return;
        st.enabled = false;
        this.stitches = this.stitches.filter((s) => s !== st);
        if (!this._isDisposed) {
          this.constraintsDirty = true;
          this.filtersDirty = true;
          if (!recA.disposed) this.wakeGroup(recA.solverGroup);
          if (!recB.disposed) this.wakeGroup(recB.solverGroup);
        }
      },
    };
  }

  private collectActiveStitchFilters(): StitchFilterEntry[] {
    const out: StitchFilterEntry[] = [];
    for (let s = 0; s < this.stitches.length; s++) {
      const st = this.stitches[s];
      if (!st.enabled || st.bodyA.disposed || st.bodyB.disposed) continue;
      out.push({
        i: st.bodyA.vertOffset + st.localA,
        j: st.bodyB.vertOffset + st.localB0,
        k: st.bodyB.vertOffset + st.localB1,
        r: st.ratio,
      });
    }
    return out;
  }

  // ── Topology Packing & Sync ─────────────────────────────────────────────

  private ensureTopologyBuilt(): void {
    if (!this.topologyDirty && (this.gpu?.hasTopology || this.cpuState !== null || this.bodies.length === 0)) {
      return;
    }
    if (this.bodies.length === 0) {
      this.topologyDirty = false;
      this.packedVertCount = 0;
      this.packedNumGroups = 1;
      this.packedClothFaceCount = 0;
      this.packedHingeCount = 0;
      this.packedTetCount = 0;
      this.packedSurfFaces3 = new Uint32Array(0);
      this.packedSurfEdges = new Uint32Array(0);
      this.packedRestPos = new Float32Array(0);
      this.packedVertRestExcl = undefined;
      this.packedVertBodyIds = undefined;
      this.lastCpuGradRms = [];
      this.lastCpuLogScale = [];
      this.clearPendingPatches();
      if (this.gpu?.hasTopology) {
        this.gpu.clearTopology();
        // Surviving rigid bodies switch from res.analyticColliders to standaloneColliders
        if (this.analyticColliders.length > 0) this.collidersDirty = true;
      }
      this.cpuState = null;
      return;
    }

    // Flush any pending impulses/pins/mass patches onto the existing GPU topology BEFORE migrating
    if (this.gpu && this.gpu.hasTopology) {
      this.flushPendingPatchesImmediate();
    }

    // Snapshot previous offsets & solverGroup IDs of surviving bodies so live state is preserved
    const prevBodyMeta = new Map<InternalBodyRecord, { vertOffset: number; solverGroup: number; hasLiveState: boolean }>();
    for (const b of this.bodies) {
      prevBodyMeta.set(b, { vertOffset: b.vertOffset, solverGroup: b.solverGroup, hasLiveState: b.hasLiveState });
    }

    // Assign compact contiguous solverGroup IDs (0..numGroups-1)
    const userGroupMap = new Map<number, number>();
    let nextGroup = 0;
    for (const b of this.bodies) {
      if (b.userSolverGroup !== undefined) {
        let mapped = userGroupMap.get(b.userSolverGroup);
        if (mapped === undefined) {
          mapped = nextGroup++;
          userGroupMap.set(b.userSolverGroup, mapped);
        }
        b.solverGroup = mapped;
      } else {
        b.solverGroup = nextGroup++;
      }
    }
    const numGroups = Math.max(1, nextGroup);

    // Assign group-contiguous vertex offsets (64-vertex aligned per body on WebGPU so every
    // 64-vert tile belongs to a single body & single solver group for uniform early-out & per-group reduction)
    const alignTo64 = this.gpu !== null;
    const packedOrder = this.bodies.map((body, bodyIdx) => ({ body, bodyIdx }));
    packedOrder.sort((a, b) => a.body.solverGroup - b.body.solverGroup || a.bodyIdx - b.bodyIdx);

    let numVerts = 0;
    let logicalVerts = 0;
    const groupStart = new Int32Array(numGroups).fill(-1);
    const groupEnd = new Int32Array(numGroups).fill(0);
    for (let k = 0; k < packedOrder.length; k++) {
      const b = packedOrder[k].body;
      b.vertOffset = numVerts;
      logicalVerts += b.vertexCount;
      const slotVerts = alignTo64 ? ((b.vertexCount + 63) & ~63) : b.vertexCount;
      const g = b.solverGroup;
      if (groupStart[g] < 0) groupStart[g] = numVerts;
      numVerts += slotVerts;
      groupEnd[g] = numVerts;
    }

    const groupRanges = new Uint32Array(numGroups * 4);
    let maxGroupSpan = 0;
    for (let g = 0; g < numGroups; g++) {
      const st = groupStart[g] >= 0 ? groupStart[g] : 0;
      const sp = groupStart[g] >= 0 ? groupEnd[g] - st : 0;
      groupRanges[g * 4] = st;
      groupRanges[g * 4 + 1] = sp;
      if (sp > maxGroupSpan) maxGroupSpan = sp;
    }

    // Compute element totals & tet offsets in insertion order (preserves bodyParams/bodyRanges/material order)
    let numClothFaces = 0;
    let numHinges = 0;
    let numTets = 0;
    let numSurfFaces = 0;
    let numSurfEdges = 0;
    let numGraphEdges = 0;

    for (const b of this.bodies) {
      b.tetOffset = numTets;
      if (b.clothTopo) {
        numClothFaces += b.clothTopo.numFaces;
        numHinges += b.clothTopo.numHinges;
        numSurfFaces += b.clothTopo.numFaces;
        numSurfEdges += b.clothTopo.numEdges;
        numGraphEdges += b.clothTopo.graphEdges.length / 2;
      } else if (b.tetTopo) {
        numTets += b.tetTopo.numTets;
        numSurfFaces += b.tetTopo.numSurfaceFaces;
        numSurfEdges += b.tetTopo.numSurfaceEdges;
        numGraphEdges += b.tetTopo.graphEdges.length / 2;
      }
    }

    this.packedVertCount = numVerts;
    this.packedNumGroups = numGroups;
    this.packedClothFaceCount = numClothFaces;
    this.packedHingeCount = numHinges;
    this.packedTetCount = numTets;

    const posMass = new Float32Array(numVerts * 4);
    const velCurr = new Float32Array(numVerts * 4);
    const velPrev = new Float32Array(numVerts * 4);
    const candPin = new Float32Array(numVerts * 4);
    const candPinU32 = new Uint32Array(candPin.buffer);
    const pinTargets = new Float32Array(numVerts * 4);
    const extForce = new Float32Array(numVerts * 4);
    const vertProps = new Float32Array(numVerts * 4);
    const bodyParams = new Float32Array(Math.max(1, this.bodies.length) * 4);
    const bodyRanges = new Uint32Array(Math.max(1, this.bodies.length) * 4);
    for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
      const b = this.bodies[bIdx];
      bodyRanges[bIdx * 4] = b.vertOffset;
      bodyRanges[bIdx * 4 + 1] = b.vertexCount;
      bodyRanges[bIdx * 4 + 2] = b.id;
      bodyRanges[bIdx * 4 + 3] = packCollisionFilter(b.collisionGroup, b.collisionMask);
    }

    const clothFaces = new Uint32Array(numClothFaces * 4);
    const clothDmInv = new Float32Array(numClothFaces * 4);
    const clothMat = new Float32Array(numClothFaces * 4);
    const hinges = new Uint32Array(numHinges * 4);
    const hingeMat = new Float32Array(numHinges * 4);

    const tets = new Uint32Array(numTets * 4);
    const tetData = new Float32Array(numTets * 12);

    const surfFaces = new Uint32Array(numSurfFaces * 4);
    const surfEdges = new Uint32Array(numSurfEdges * 2);
    const graphEdges = new Uint32Array(numGraphEdges * 2);

    let cfOff = 0, hOff = 0, tOff = 0, sfOff = 0, seOff = 0, geOff = 0;

    for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
      const b = this.bodies[bIdx];
      const vo = b.vertOffset;
      const damp = b.clothMat?.dampingRate ?? b.tetMat?.dampingRate ?? 0;
      const fric = b.clothMat?.friction ?? b.tetMat?.friction ?? 0.6;
      const cFric = b.clothMat?.clothFriction ?? b.tetMat?.clothFriction ?? fric;
      const cRadius = b.clothMat?.contactRadius ?? b.tetMat?.contactRadius ?? 0;
      const strainDamp = b.clothMat?.strainDamping ?? b.tetMat?.strainDamping ?? 0;
      bodyParams[bIdx * 4] = strainDamp;

      let surfFlags: Uint8Array | null = null;
      if (b.tetTopo) {
        surfFlags = new Uint8Array(b.vertexCount);
        for (let k = 0; k < b.tetTopo.surfaceVertexIds.length; k++) {
          surfFlags[b.tetTopo.surfaceVertexIds[k]] = 1;
        }
      }

      for (let i = 0; i < b.vertexCount; i++) {
        const g4 = (vo + i) * 4;
        const p3 = i * 3;
        posMass[g4] = b.positions[p3];
        posMass[g4 + 1] = b.positions[p3 + 1];
        posMass[g4 + 2] = b.positions[p3 + 2];
        posMass[g4 + 3] = b.masses[i];

        velCurr[g4] = b.velocities[p3];
        velCurr[g4 + 1] = b.velocities[p3 + 1];
        velCurr[g4 + 2] = b.velocities[p3 + 2];
        velPrev[g4] = b.velocities[p3];
        velPrev[g4 + 1] = b.velocities[p3 + 1];
        velPrev[g4 + 2] = b.velocities[p3 + 2];

        const isSurfV = surfFlags ? surfFlags[i] !== 0 : true;
        const flags = packVertexFlags(
          isSurfV,
          b.selfContact,
          bIdx,
          b.solverGroup,
          b.pinned[i] !== 0,
          !b.enabled,
          !b.enabled,
          !this.isBodyRenderExportActive(b),
        );
        candPin[g4] = b.positions[p3];
        candPin[g4 + 1] = b.positions[p3 + 1];
        candPin[g4 + 2] = b.positions[p3 + 2];
        candPinU32[g4 + 3] = flags;

        const srcPins = this.kinematicInterpolation && b.activeMovedPinCount > 0 ? b.prevPinTargets : b.pinTargets;
        pinTargets[g4] = srcPins[p3];
        pinTargets[g4 + 1] = srcPins[p3 + 1];
        pinTargets[g4 + 2] = srcPins[p3 + 2];

        extForce[g4] = b.extForces[p3];
        extForce[g4 + 1] = b.extForces[p3 + 1];
        extForce[g4 + 2] = b.extForces[p3 + 2];

        vertProps[g4] = damp;
        vertProps[g4 + 1] = fric;
        vertProps[g4 + 2] = cFric;
        vertProps[g4 + 3] = cRadius;
      }

      if (alignTo64) {
        const slotVerts = (b.vertexCount + 63) & ~63;
        const padFlagsU32 = packVertexFlags(false, false, bIdx, b.solverGroup, true, true, true, true);
        for (let i = b.vertexCount; i < slotVerts; i++) {
          const g4 = (vo + i) * 4;
          posMass[g4 + 3] = 1.0;
          candPinU32[g4 + 3] = padFlagsU32;
        }
      }

      if (b.clothTopo && b.clothMat) {
        const ct = b.clothTopo;
        const { mu, bulk, slope } = computeStretchingCoefficients(b.clothMat.triKe, b.clothMat.triKa);
        for (let f = 0; f < ct.numFaces; f++) {
          clothFaces[cfOff * 4] = ct.faces[f * 3] + vo;
          clothFaces[cfOff * 4 + 1] = ct.faces[f * 3 + 1] + vo;
          clothFaces[cfOff * 4 + 2] = ct.faces[f * 3 + 2] + vo;
          clothFaces[cfOff * 4 + 3] = bIdx;

          clothDmInv[cfOff * 4] = ct.dmInv[f * 4];
          clothDmInv[cfOff * 4 + 1] = ct.dmInv[f * 4 + 1];
          clothDmInv[cfOff * 4 + 2] = ct.dmInv[f * 4 + 2];
          clothDmInv[cfOff * 4 + 3] = ct.dmInv[f * 4 + 3];

          clothMat[cfOff * 4] = ct.faceArea[f];
          clothMat[cfOff * 4 + 1] = mu;
          clothMat[cfOff * 4 + 2] = bulk;
          clothMat[cfOff * 4 + 3] = slope;

          surfFaces[sfOff * 4] = ct.faces[f * 3] + vo;
          surfFaces[sfOff * 4 + 1] = ct.faces[f * 3 + 1] + vo;
          surfFaces[sfOff * 4 + 2] = ct.faces[f * 3 + 2] + vo;
          surfFaces[sfOff * 4 + 3] = bIdx;

          cfOff++;
          sfOff++;
        }
        for (let h = 0; h < ct.numHinges; h++) {
          hinges[hOff * 4] = ct.hinges[h * 4] + vo;
          hinges[hOff * 4 + 1] = ct.hinges[h * 4 + 1] + vo;
          hinges[hOff * 4 + 2] = ct.hinges[h * 4 + 2] + vo;
          hinges[hOff * 4 + 3] = ct.hinges[h * 4 + 3] + vo;
          hingeMat[hOff * 4] = b.clothMat.edgeKe * ct.hingeRestLength[h];
          hingeMat[hOff * 4 + 1] = ct.hingeRestAngle[h];
          hOff++;
        }
        for (let e = 0; e < ct.numEdges; e++) {
          surfEdges[seOff * 2] = ct.edges[e * 2] + vo;
          surfEdges[seOff * 2 + 1] = ct.edges[e * 2 + 1] + vo;
          graphEdges[geOff * 2] = ct.edges[e * 2] + vo;
          graphEdges[geOff * 2 + 1] = ct.edges[e * 2 + 1] + vo;
          seOff++;
          geOff++;
        }
      } else if (b.tetTopo && b.tetMat) {
        const tt = b.tetTopo;
        const { mu, lam } = computeLameParameters(
          b.tetMat.youngModulus,
          b.tetMat.poissonRatio,
          b.tetMat.lameShift ?? true,
        );
        for (let t = 0; t < tt.numTets; t++) {
          tets[tOff * 4] = tt.tets[t * 4] + vo;
          tets[tOff * 4 + 1] = tt.tets[t * 4 + 1] + vo;
          tets[tOff * 4 + 2] = tt.tets[t * 4 + 2] + vo;
          tets[tOff * 4 + 3] = tt.tets[t * 4 + 3] + vo;

          const effVol = tt.tetVolume[t] * (b.tetStiffnessScale ? b.tetStiffnessScale[t] : 1.0);
          const d9 = t * 9;
          const o12 = tOff * 12;
          tetData[o12] = tt.tetDmInv[d9]; tetData[o12 + 1] = tt.tetDmInv[d9 + 1]; tetData[o12 + 2] = tt.tetDmInv[d9 + 2]; tetData[o12 + 3] = effVol;
          tetData[o12 + 4] = tt.tetDmInv[d9 + 3]; tetData[o12 + 5] = tt.tetDmInv[d9 + 4]; tetData[o12 + 6] = tt.tetDmInv[d9 + 5]; tetData[o12 + 7] = mu;
          tetData[o12 + 8] = tt.tetDmInv[d9 + 6]; tetData[o12 + 9] = tt.tetDmInv[d9 + 7]; tetData[o12 + 10] = tt.tetDmInv[d9 + 8]; tetData[o12 + 11] = lam;
          tOff++;
        }
        for (let f = 0; f < tt.numSurfaceFaces; f++) {
          surfFaces[sfOff * 4] = tt.surfaceFaces[f * 3] + vo;
          surfFaces[sfOff * 4 + 1] = tt.surfaceFaces[f * 3 + 1] + vo;
          surfFaces[sfOff * 4 + 2] = tt.surfaceFaces[f * 3 + 2] + vo;
          surfFaces[sfOff * 4 + 3] = bIdx;
          sfOff++;
        }
        for (let e = 0; e < tt.numSurfaceEdges; e++) {
          surfEdges[seOff * 2] = tt.surfaceEdges[e * 2] + vo;
          surfEdges[seOff * 2 + 1] = tt.surfaceEdges[e * 2 + 1] + vo;
          seOff++;
        }
        const nGe = tt.graphEdges.length / 2;
        for (let e = 0; e < nGe; e++) {
          graphEdges[geOff * 2] = tt.graphEdges[e * 2] + vo;
          graphEdges[geOff * 2 + 1] = tt.graphEdges[e * 2 + 1] + vo;
          geOff++;
        }
      }
    }

    if (this.gpu) {
      const survivingBodies: SurvivingBodyCopy[] = [];
      const survivingGroupMap = new Map<number, number>(); // newGroup -> oldGroup
      if (this.gpu.hasTopology) {
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          const prev = prevBodyMeta.get(b);
          if (!prev || !prev.hasLiveState) continue;
          let updatedFlags: Uint32Array | undefined;
          // Update flags if solverGroup OR bodyIdx may have changed
          updatedFlags = new Uint32Array(b.vertexCount);
          let surfFlags: Uint8Array | null = null;
          if (b.tetTopo) {
            surfFlags = new Uint8Array(b.vertexCount);
            for (let k = 0; k < b.tetTopo.surfaceVertexIds.length; k++) {
              surfFlags[b.tetTopo.surfaceVertexIds[k]] = 1;
            }
          }
          for (let i = 0; i < b.vertexCount; i++) {
            const isSurfV = surfFlags ? surfFlags[i] !== 0 : true;
            updatedFlags[i] = packVertexFlags(
              isSurfV,
              b.selfContact,
              bIdx,
              b.solverGroup,
              b.pinned[i] !== 0,
              !b.enabled,
              !b.enabled,
              !this.isBodyRenderExportActive(b),
            );
          }
          survivingBodies.push({
            oldVertOffset: prev.vertOffset,
            newVertOffset: b.vertOffset,
            vertexCount: b.vertexCount,
            updatedFlags,
          });
          if (!survivingGroupMap.has(b.solverGroup)) {
            survivingGroupMap.set(b.solverGroup, prev.solverGroup);
          }
        }
      }
      const survivingGroups: SurvivingGroupCopy[] = [];
      for (const [newGroup, oldGroup] of survivingGroupMap) {
        survivingGroups.push({ oldGroup, newGroup });
      }

      const restPositions = new Float32Array(numVerts * 3);
      const gpuVertBodyIds = new Uint32Array(numVerts);
      for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
        const b = this.bodies[bIdx];
        restPositions.set(b.initialPositions, b.vertOffset * 3);
        gpuVertBodyIds.fill(bIdx, b.vertOffset, b.vertOffset + b.vertexCount);
      }
      const surfTriFlatCache = new Uint32Array(numSurfFaces * 3);
      for (let f = 0; f < numSurfFaces; f++) {
        surfTriFlatCache[f * 3] = surfFaces[f * 4];
        surfTriFlatCache[f * 3 + 1] = surfFaces[f * 4 + 1];
        surfTriFlatCache[f * 3 + 2] = surfFaces[f * 4 + 2];
      }
      this.packedSurfFaces3 = surfTriFlatCache;
      this.packedSurfEdges = surfEdges;
      this.packedRestPos = restPositions;
      this.packedVertBodyIds = gpuVertBodyIds;
      let anyBodyRestExcl = false;
      for (let i = 0; i < this.bodies.length; i++) {
        if (this.bodies[i].restExclusionRadius > 0) { anyBodyRestExcl = true; break; }
      }
      let vertRestExcl: Float32Array | undefined;
      if (anyBodyRestExcl) {
        vertRestExcl = new Float32Array(numVerts);
        for (let i = 0; i < this.bodies.length; i++) {
          const b = this.bodies[i];
          if (b.restExclusionRadius > 0) {
            vertRestExcl.fill(b.restExclusionRadius, b.vertOffset, b.vertOffset + b.vertexCount);
          }
        }
      }
      this.packedVertRestExcl = vertRestExcl;
      const stitchFilters = this.collectActiveStitchFilters();
      const packed: PackedWorldData = {
        numVerts, numGroups, numClothFaces, numHinges, numTets, numSurfFaces, numSurfEdges,
        posMass, velCurr, velPrev, candPin, pinTargets, extForce, vertProps, bodyParams, bodyRanges,
        groupRanges, maxGroupSpan,
        clothFaces, clothDmInv, clothMat, hinges, hingeMat,
        tets, tetData, surfFaces, surfEdges, graphEdges,
        restPositions,
        filterRings: this.contact.filterRings,
        restExclusionRadius: this.contact.restExclusionRadius,
        vertexRestExclusionRadius: vertRestExcl,
        vertBodyIds: gpuVertBodyIds,
        edgeEps: this.contact.edgeEps,
        stitches: stitchFilters,
      };
      this.gpu.rebuildTopology(
        packed,
        this.contact.vtPairCapacity,
        this.contact.eePairCapacity,
        survivingBodies,
        survivingGroups,
      );
    } else {
      // Build CPU Reference Scene State (preserving live state of surviving bodies)
      const oldCpu = this.cpuState;
      const positions = new Float32Array(numVerts * 3);
      const velocities = new Float32Array(numVerts * 3);
      const prevVelocities = new Float32Array(numVerts * 3);
      const masses = new Float32Array(numVerts);
      const pinned = new Uint8Array(numVerts);
      const cpuPinTargets = new Float32Array(numVerts * 3);
      const externalForces = new Float32Array(numVerts * 3);
      const groupIds = new Uint32Array(numVerts);
      const dampingRates = new Float32Array(numVerts);
      const frictionCoefs = new Float32Array(numVerts);
      const clothFrictionCoefs = new Float32Array(numVerts);
      const contactRadii = new Float32Array(numVerts);
      const surfVertMask = new Uint8Array(numVerts);
      const vertBodyIds = new Uint32Array(numVerts);
      const vertAllowSelf = new Uint8Array(numVerts);
      const vertCollisionFilter = new Uint32Array(numVerts);
      const inactive = new Uint8Array(numVerts);
      const disabled = new Uint8Array(numVerts);
      const faceStrainDamping = new Float32Array(numClothFaces);
      const tetStrainDamping = new Float32Array(numTets);
      let csdOff = 0, tsdOff = 0;
      for (const b of this.bodies) {
        const sDamp = b.clothMat?.strainDamping ?? b.tetMat?.strainDamping ?? 0;
        if (b.clothTopo) {
          faceStrainDamping.fill(sDamp, csdOff, csdOff + b.clothTopo.numFaces);
          csdOff += b.clothTopo.numFaces;
        } else if (b.tetTopo) {
          tetStrainDamping.fill(sDamp, tsdOff, tsdOff + b.tetTopo.numTets);
          tsdOff += b.tetTopo.numTets;
        }
      }
      const history = createInitialHistory(numVerts, this.weights.initialScale, numGroups);
      const copiedGroups = new Set<number>();

      for (const b of this.bodies) {
        const vo = b.vertOffset;
        const prev = prevBodyMeta.get(b);
        if (oldCpu && prev && prev.hasLiveState) {
          const old3 = prev.vertOffset * 3;
          const end3 = old3 + b.vertexCount * 3;
          positions.set(oldCpu.positions.subarray(old3, end3), vo * 3);
          velocities.set(oldCpu.velocities.subarray(old3, end3), vo * 3);
          prevVelocities.set(oldCpu.prevVelocities.subarray(old3, end3), vo * 3);
          cpuPinTargets.set(oldCpu.pinTargets.subarray(old3, end3), vo * 3);
          history.lastGradient.set(oldCpu.history.lastGradient.subarray(old3, end3), vo * 3);
          history.lastUpdate.set(oldCpu.history.lastUpdate.subarray(old3, end3), vo * 3);
          if (!copiedGroups.has(b.solverGroup)) {
            copiedGroups.add(b.solverGroup);
            const og3 = prev.solverGroup * 3;
            const ng3 = b.solverGroup * 3;
            history.logScale[ng3] = oldCpu.history.logScale[og3];
            history.logScale[ng3 + 1] = oldCpu.history.logScale[og3 + 1];
            history.logScale[ng3 + 2] = oldCpu.history.logScale[og3 + 2];
          }
        } else {
          positions.set(b.positions, vo * 3);
          velocities.set(b.velocities, vo * 3);
          prevVelocities.set(b.velocities, vo * 3);
          cpuPinTargets.set(this.kinematicInterpolation && b.movedPinCount > 0 ? b.prevPinTargets : b.pinTargets, vo * 3);
        }
        masses.set(b.masses, vo);
        pinned.set(b.pinned, vo);
        externalForces.set(b.extForces, vo * 3);
        const damp = b.clothMat?.dampingRate ?? b.tetMat?.dampingRate ?? 0;
        const fric = b.clothMat?.friction ?? b.tetMat?.friction ?? 0.6;
        const cFric = b.clothMat?.clothFriction ?? b.tetMat?.clothFriction ?? fric;
        const cRadius = b.clothMat?.contactRadius ?? b.tetMat?.contactRadius ?? 0;
        const bIdx = this.bodies.indexOf(b);
        const allowSelf = b.selfContact ? 1 : 0;
        const cFilter = packCollisionFilter(b.collisionGroup, b.collisionMask);
        if (!b.enabled) {
          inactive.fill(1, vo, vo + b.vertexCount);
          disabled.fill(1, vo, vo + b.vertexCount);
        }
        for (let i = 0; i < b.vertexCount; i++) {
          groupIds[vo + i] = b.solverGroup;
          dampingRates[vo + i] = damp;
          frictionCoefs[vo + i] = fric;
          clothFrictionCoefs[vo + i] = cFric;
          contactRadii[vo + i] = cRadius;
          vertBodyIds[vo + i] = bIdx;
          vertAllowSelf[vo + i] = allowSelf;
          vertCollisionFilter[vo + i] = cFilter;
          if (b.clothTopo) surfVertMask[vo + i] = 1;
        }
        if (b.tetTopo) {
          for (let k = 0; k < b.tetTopo.surfaceVertexIds.length; k++) {
            surfVertMask[vo + b.tetTopo.surfaceVertexIds[k]] = 1;
          }
        }
      }

      const faces3 = new Uint32Array(numClothFaces * 3);
      const faceArea = new Float32Array(numClothFaces);
      const faceMu = new Float32Array(numClothFaces);
      const faceBulk = new Float32Array(numClothFaces);
      const faceSlope = new Float32Array(numClothFaces);
      for (let f = 0; f < numClothFaces; f++) {
        faces3[f * 3] = clothFaces[f * 4];
        faces3[f * 3 + 1] = clothFaces[f * 4 + 1];
        faces3[f * 3 + 2] = clothFaces[f * 4 + 2];
        faceArea[f] = clothMat[f * 4];
        faceMu[f] = clothMat[f * 4 + 1];
        faceBulk[f] = clothMat[f * 4 + 2];
        faceSlope[f] = clothMat[f * 4 + 3];
      }
      const hingeWeight = new Float32Array(numHinges);
      const hingeRestAngle = new Float32Array(numHinges);
      for (let h = 0; h < numHinges; h++) {
        hingeWeight[h] = hingeMat[h * 4];
        hingeRestAngle[h] = hingeMat[h * 4 + 1];
      }
      const tetDmInv = new Float32Array(numTets * 9);
      const tetEffVolume = new Float32Array(numTets);
      const tetMu = new Float32Array(numTets);
      const tetLam = new Float32Array(numTets);
      for (let t = 0; t < numTets; t++) {
        const o12 = t * 12;
        tetDmInv[t * 9] = tetData[o12]; tetDmInv[t * 9 + 1] = tetData[o12 + 1]; tetDmInv[t * 9 + 2] = tetData[o12 + 2];
        tetDmInv[t * 9 + 3] = tetData[o12 + 4]; tetDmInv[t * 9 + 4] = tetData[o12 + 5]; tetDmInv[t * 9 + 5] = tetData[o12 + 6];
        tetDmInv[t * 9 + 6] = tetData[o12 + 8]; tetDmInv[t * 9 + 7] = tetData[o12 + 9]; tetDmInv[t * 9 + 8] = tetData[o12 + 10];
        tetEffVolume[t] = tetData[o12 + 3];
        tetMu[t] = tetData[o12 + 7];
        tetLam[t] = tetData[o12 + 11];
      }

      const surfTriFlat = new Uint32Array(numSurfFaces * 3);
      for (let f = 0; f < numSurfFaces; f++) {
        surfTriFlat[f * 3] = surfFaces[f * 4];
        surfTriFlat[f * 3 + 1] = surfFaces[f * 4 + 1];
        surfTriFlat[f * 3 + 2] = surfFaces[f * 4 + 2];
      }
      const cpuRestPositions = new Float32Array(numVerts * 3);
      for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
        const b = this.bodies[bIdx];
        cpuRestPositions.set(b.initialPositions, b.vertOffset * 3);
      }
      this.packedSurfFaces3 = surfTriFlat;
      this.packedSurfEdges = surfEdges;
      this.packedRestPos = cpuRestPositions;
      this.packedVertBodyIds = vertBodyIds;
      let anyBodyRestExcl = false;
      for (let i = 0; i < this.bodies.length; i++) {
        if (this.bodies[i].restExclusionRadius > 0) { anyBodyRestExcl = true; break; }
      }
      let vertRestExcl: Float32Array | undefined;
      if (anyBodyRestExcl) {
        vertRestExcl = new Float32Array(numVerts);
        for (let i = 0; i < this.bodies.length; i++) {
          const b = this.bodies[i];
          if (b.restExclusionRadius > 0) {
            vertRestExcl.fill(b.restExclusionRadius, b.vertOffset, b.vertOffset + b.vertexCount);
          }
        }
      }
      this.packedVertRestExcl = vertRestExcl;
      const stitchFilters = this.collectActiveStitchFilters();
      const cpuFilters =
        this.contact.filterRings <= 1 && this.contact.restExclusionRadius <= 0 && !vertRestExcl && stitchFilters.length === 0
          ? {
              vtExcluded: { rowPtr: new Uint32Array(numVerts + 1), colIndices: new Uint32Array(0) },
              eeExcluded: { rowPtr: new Uint32Array(numSurfEdges + 1), colIndices: new Uint32Array(0) },
            }
          : buildContactExclusionFilters(
              surfTriFlat,
              surfEdges,
              numVerts,
              this.contact.filterRings,
              cpuRestPositions,
              this.contact.restExclusionRadius,
              this.contact.edgeEps,
              stitchFilters,
              vertRestExcl,
              vertBodyIds,
            );

      this.cpuState = {
        numVertices: numVerts,
        numGroups,
        positions,
        velocities,
        prevVelocities,
        masses,
        pinned,
        pinTargets: cpuPinTargets,
        externalForces,
        groupIds,
        dampingRates,
        frictionCoefs,
        clothFrictionCoefs,
        contactRadii,
        faceStrainDamping,
        tetStrainDamping,
        graph: buildMeshGraphCSR(graphEdges, numVerts),
        surfFaces,
        surfEdges,
        surfVertMask,
        vertBodyIds,
        vertAllowSelf,
        vertCollisionFilter,
        inactive,
        disabled,
        vtExcluded: cpuFilters.vtExcluded,
        eeExcluded: cpuFilters.eeExcluded,
        contactSnapshot: null,
        faces: faces3,
        dmInv: clothDmInv,
        faceArea,
        faceMu,
        faceBulk,
        faceSlope,
        hinges,
        hingeWeight,
        hingeRestAngle,
        tets,
        tetDmInv,
        tetEffVolume,
        tetMu,
        tetLam,
        springs: [],
        stitches: [],
        colliders: [],
        history,
      };
    }

    for (const b of this.bodies) {
      b.hasLiveState = true;
      b.flagsDirty = false;
      b.aabbGpuEpoch = -1;
      b.extForceDirtyMin = Infinity;
      b.extForceDirtyMax = -1;
    }

    this.topologyDirty = false;
    this.bodyFlagsDirty = false;
    this.renderExportStale = false;
    this.extForceDirty = false;
    this.materialDirty = false;
    this.collidersDirty = true;
    this.constraintsDirty = true;
    this.filtersDirty = false;
    this.groupQuietTime = new Array(numGroups).fill(0);
    this.groupSleeping = new Array(numGroups).fill(false);
    const epochLen = Math.max(numGroups, this.groupWakeEpoch.length);
    while (this.groupWakeEpoch.length < epochLen) this.groupWakeEpoch.push(0);
    for (let g = 0; g < epochLen; g++) {
      this.groupWakeEpoch[g] = (this.groupWakeEpoch[g] + 1) >>> 0;
    }
    this.sleepStepsSincePoll = 0;
    if (this.attachments.length > 0) {
      this.markRigidTopologyDirty();
    }
    this.emit('topologyRebuilt', {
      vertexCount: logicalVerts,
      triangleCount: numSurfFaces,
      tetCount: numTets,
    });
  }

  private syncDynamicStateToBackend(encoder?: GPUCommandEncoder): void {
    if (this.bodies.length === 0 && this.rigidBodies.length === 0) return;

    const hasDeformable = this.bodies.length > 0;

    // 1. Batched live GPU vertex patches (pins, targetless pin captures, impulses, density mass updates)
    if (hasDeformable && this.gpu && encoder && (this.pendingPatchCount > 0 || this.pendingRangeImpulses.length > 0)) {
      this.flushPendingPatchesToEncoder(encoder);
    }

    // 1b. Per-body active/disabled/export flag updates (sleep transitions, setEnabled, renderExport)
    if (hasDeformable && this.bodyFlagsDirty) {
      if (this.gpu && encoder) {
        const clearMask = FLAG_INACTIVE | FLAG_DISABLED | FLAG_SKIP_EXPORT;
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (!b.flagsDirty || !b.hasLiveState) continue;
          const isInactive = !b.enabled || (this.sleepingCfg.enabled && Boolean(this.groupSleeping[b.solverGroup]));
          const isDisabled = !b.enabled;
          const skipExport = !this.isBodyRenderExportActive(b);
          const setMask =
            (isInactive ? FLAG_INACTIVE : 0) |
            (isDisabled ? FLAG_DISABLED : 0) |
            (skipExport ? FLAG_SKIP_EXPORT : 0);
          this.gpu.encodeRangeFlags(encoder, b.vertOffset, b.vertexCount, clearMask, setMask);
          b.flagsDirty = false;
        }
        // Wake any sleeping bodies whose previous AABB overlapped a freshly disabled supporting body
        // (runs AFTER encodeRangeFlags so newly-slept neighbors are also woken, and BEFORE reduce_body_aabbs
        // overwrites the disabled body's previous AABB!)
        const wakePad = Math.max(this.contact.queryRadius, this.contact.bodyContactRadius) + 0.05;
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (!b.wakeNeighborsPending) continue;
          if (b.hasLiveState && this.sleepingCfg.enabled) {
            this.gpu.encodeWakeNeighborsOfBody(encoder, bIdx, wakePad);
            this.gpuWakePendingSteps = Math.max(this.gpuWakePendingSteps, 12);
            this.sleepStepsSincePoll = 10;
          }
          b.wakeNeighborsPending = false;
        }
      } else if (this.cpuState) {
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (b.flagsDirty && b.hasLiveState) {
            this.syncCpuBodyFlags(b);
          }
          b.wakeNeighborsPending = false;
        }
      }
      this.bodyFlagsDirty = false;
    }

    // 2. Granular dirty external force uploads (O(dirty range), zero per-frame allocations)
    if (hasDeformable && this.extForceDirty) {
      if (this.gpu && encoder) {
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (b.extForceDirtyMin > b.extForceDirtyMax) continue;
          const lo = b.extForceDirtyMin;
          const count = b.extForceDirtyMax - lo + 1;
          if (count * 4 > this.extForceScratch.length) {
            this.extForceScratch = new Float32Array(Math.max(count, 256) * 4);
          }
          for (let k = 0; k < count; k++) {
            const v3 = (lo + k) * 3;
            const d4 = k * 4;
            this.extForceScratch[d4] = b.extForces[v3];
            this.extForceScratch[d4 + 1] = b.extForces[v3 + 1];
            this.extForceScratch[d4 + 2] = b.extForces[v3 + 2];
            this.extForceScratch[d4 + 3] = 0;
          }
          this.gpu.encodeUploadExtForceRange(encoder, b.vertOffset + lo, this.extForceScratch, count);
          b.extForceDirtyMin = Infinity;
          b.extForceDirtyMax = -1;
        }
      } else if (this.cpuState) {
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          if (b.extForceDirtyMin > b.extForceDirtyMax) continue;
          const lo = b.extForceDirtyMin;
          const hi = b.extForceDirtyMax + 1;
          this.cpuState.externalForces.set(
            b.extForces.subarray(lo * 3, hi * 3),
            (b.vertOffset + lo) * 3,
          );
          b.extForceDirtyMin = Infinity;
          b.extForceDirtyMax = -1;
        }
      }
      this.extForceDirty = false;
    }

    // 3. Material updates (reusable scratch buffers, both GPU and CPU backends!)
    if (hasDeformable && this.materialDirty) {
      if (this.gpu && encoder) {
        if (this.vertPropsScratch.length < this.packedVertCount * 4) {
          this.vertPropsScratch = new Float32Array(this.packedVertCount * 4);
        }
        if (this.clothMatScratch.length < this.packedClothFaceCount * 4) {
          this.clothMatScratch = new Float32Array(this.packedClothFaceCount * 4);
        }
        if (this.hingeMatScratch.length < this.packedHingeCount * 4) {
          this.hingeMatScratch = new Float32Array(this.packedHingeCount * 4);
        }
        if (this.tetDataScratch.length < this.packedTetCount * 12) {
          this.tetDataScratch = new Float32Array(this.packedTetCount * 12);
        }
        const bpLen = Math.max(1, this.bodies.length) * 4;
        if (this.bodyParamsScratch.length < bpLen) {
          this.bodyParamsScratch = new Float32Array(bpLen);
        }
        const vertProps = this.vertPropsScratch.subarray(0, this.packedVertCount * 4);
        const clothMat = this.clothMatScratch.subarray(0, this.packedClothFaceCount * 4);
        const hingeMat = this.hingeMatScratch.subarray(0, this.packedHingeCount * 4);
        const tetData = this.tetDataScratch.subarray(0, this.packedTetCount * 12);
        const bodyParams = this.bodyParamsScratch.subarray(0, bpLen);
        bodyParams.fill(0);
        let cfOff = 0, hOff = 0, tOff = 0;
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          const damp = b.clothMat?.dampingRate ?? b.tetMat?.dampingRate ?? 0;
          const fric = b.clothMat?.friction ?? b.tetMat?.friction ?? 0.6;
          const cFric = b.clothMat?.clothFriction ?? b.tetMat?.clothFriction ?? fric;
          const cRadius = b.clothMat?.contactRadius ?? b.tetMat?.contactRadius ?? 0;
          bodyParams[bIdx * 4] = b.clothMat?.strainDamping ?? b.tetMat?.strainDamping ?? 0;
          for (let i = 0; i < b.vertexCount; i++) {
            const g4 = (b.vertOffset + i) * 4;
            vertProps[g4] = damp; vertProps[g4 + 1] = fric; vertProps[g4 + 2] = cFric; vertProps[g4 + 3] = cRadius;
          }
          if (b.clothTopo && b.clothMat) {
            const { mu, bulk, slope } = computeStretchingCoefficients(b.clothMat.triKe, b.clothMat.triKa);
            for (let f = 0; f < b.clothTopo.numFaces; f++) {
              clothMat[cfOff * 4] = b.clothTopo.faceArea[f];
              clothMat[cfOff * 4 + 1] = mu;
              clothMat[cfOff * 4 + 2] = bulk;
              clothMat[cfOff * 4 + 3] = slope;
              cfOff++;
            }
            for (let h = 0; h < b.clothTopo.numHinges; h++) {
              hingeMat[hOff * 4] = b.clothMat.edgeKe * b.clothTopo.hingeRestLength[h];
              hingeMat[hOff * 4 + 1] = b.clothTopo.hingeRestAngle[h];
              hOff++;
            }
          } else if (b.tetTopo && b.tetMat) {
            const { mu, lam } = computeLameParameters(
              b.tetMat.youngModulus, b.tetMat.poissonRatio, b.tetMat.lameShift ?? true,
            );
            for (let t = 0; t < b.tetTopo.numTets; t++) {
              const effVol = b.tetTopo.tetVolume[t] * (b.tetStiffnessScale ? b.tetStiffnessScale[t] : 1.0);
              const d9 = t * 9, o12 = tOff * 12;
              tetData[o12] = b.tetTopo.tetDmInv[d9]; tetData[o12 + 1] = b.tetTopo.tetDmInv[d9 + 1]; tetData[o12 + 2] = b.tetTopo.tetDmInv[d9 + 2]; tetData[o12 + 3] = effVol;
              tetData[o12 + 4] = b.tetTopo.tetDmInv[d9 + 3]; tetData[o12 + 5] = b.tetTopo.tetDmInv[d9 + 4]; tetData[o12 + 6] = b.tetTopo.tetDmInv[d9 + 5]; tetData[o12 + 7] = mu;
              tetData[o12 + 8] = b.tetTopo.tetDmInv[d9 + 6]; tetData[o12 + 9] = b.tetTopo.tetDmInv[d9 + 7]; tetData[o12 + 10] = b.tetTopo.tetDmInv[d9 + 8]; tetData[o12 + 11] = lam;
              tOff++;
            }
          }
        }
        this.gpu.encodeUploadMaterialBuffers(encoder, vertProps, clothMat, hingeMat, tetData, bodyParams);
      } else if (this.cpuState) {
        let cfOff = 0, hOff = 0, tOff = 0;
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          const damp = b.clothMat?.dampingRate ?? b.tetMat?.dampingRate ?? 0;
          const fric = b.clothMat?.friction ?? b.tetMat?.friction ?? 0.6;
          const cFric = b.clothMat?.clothFriction ?? b.tetMat?.clothFriction ?? fric;
          const cRadius = b.clothMat?.contactRadius ?? b.tetMat?.contactRadius ?? 0;
          const sDamp = b.clothMat?.strainDamping ?? b.tetMat?.strainDamping ?? 0;
          for (let i = 0; i < b.vertexCount; i++) {
            this.cpuState.dampingRates[b.vertOffset + i] = damp;
            this.cpuState.frictionCoefs[b.vertOffset + i] = fric;
            if (this.cpuState.clothFrictionCoefs) this.cpuState.clothFrictionCoefs[b.vertOffset + i] = cFric;
            this.cpuState.contactRadii[b.vertOffset + i] = cRadius;
          }
          if (b.clothTopo && b.clothMat) {
            const { mu, bulk, slope } = computeStretchingCoefficients(b.clothMat.triKe, b.clothMat.triKa);
            for (let f = 0; f < b.clothTopo.numFaces; f++) {
              this.cpuState.faceMu[cfOff] = mu;
              this.cpuState.faceBulk[cfOff] = bulk;
              this.cpuState.faceSlope[cfOff] = slope;
              this.cpuState.faceStrainDamping[cfOff] = sDamp;
              cfOff++;
            }
            for (let h = 0; h < b.clothTopo.numHinges; h++) {
              this.cpuState.hingeWeight[hOff] = b.clothMat.edgeKe * b.clothTopo.hingeRestLength[h];
              hOff++;
            }
          } else if (b.tetTopo && b.tetMat) {
            const { mu, lam } = computeLameParameters(
              b.tetMat.youngModulus, b.tetMat.poissonRatio, b.tetMat.lameShift ?? true,
            );
            for (let t = 0; t < b.tetTopo.numTets; t++) {
              this.cpuState.tetMu[tOff] = mu;
              this.cpuState.tetLam[tOff] = lam;
              this.cpuState.tetStrainDamping[tOff] = sDamp;
              tOff++;
            }
          }
        }
      }
      this.materialDirty = false;
    }

    if (this.collidersDirty) {
      const nCol = this.analyticColliders.length;
      if (this.gpu && encoder) {
        if (nCol * 28 > this.analyticScratch.length) {
          this.analyticScratch = new Float32Array(Math.max(nCol, 16) * 28);
          this.analyticScratchU32 = new Uint32Array(this.analyticScratch.buffer);
        }
        const typeCode = { plane: 0, sphere: 1, capsule: 2, box: 3, cylinder: 4 } as const;
        for (let i = 0; i < nCol; i++) {
          const c = this.analyticColliders[i];
          const o = i * 28;
          this.analyticScratch[o] = typeCode[c.type];
          this.analyticScratch[o + 1] = c.enabled ? 1 : 0;
          this.analyticScratch[o + 2] = c.friction;
          this.analyticScratch[o + 3] = c.radius;
          this.analyticScratch[o + 4] = c.p0[0]; this.analyticScratch[o + 5] = c.p0[1]; this.analyticScratch[o + 6] = c.p0[2];
          this.analyticScratchU32[o + 7] = packCollisionFilter(c.collisionGroup, c.collisionMask);
          this.analyticScratch[o + 8] = c.p1[0]; this.analyticScratch[o + 9] = c.p1[1]; this.analyticScratch[o + 10] = c.p1[2]; this.analyticScratch[o + 11] = 0;
          this.analyticScratch[o + 12] = c.prevP0[0]; this.analyticScratch[o + 13] = c.prevP0[1]; this.analyticScratch[o + 14] = c.prevP0[2]; this.analyticScratch[o + 15] = 0;
          this.analyticScratch[o + 16] = c.prevP1[0]; this.analyticScratch[o + 17] = c.prevP1[1]; this.analyticScratch[o + 18] = c.prevP1[2]; this.analyticScratch[o + 19] = 0;
          this.analyticScratch[o + 20] = c.quat[0]; this.analyticScratch[o + 21] = c.quat[1]; this.analyticScratch[o + 22] = c.quat[2]; this.analyticScratch[o + 23] = c.quat[3];
          this.analyticScratch[o + 24] = c.prevQuat[0]; this.analyticScratch[o + 25] = c.prevQuat[1]; this.analyticScratch[o + 26] = c.prevQuat[2]; this.analyticScratch[o + 27] = c.prevQuat[3];
        }
        this.gpu.encodeUploadAnalyticColliders(encoder, this.analyticScratch, nCol);
      } else if (this.cpuState) {
        this.cpuState.colliders = this.analyticColliders.map<CpuAnalyticCollider>((c) => ({
          type: c.type,
          enabled: c.enabled,
          friction: c.friction,
          p0: [...c.p0], p1: [...c.p1],
          prevP0: [...c.prevP0], prevP1: [...c.prevP1],
          quat: [...c.quat], prevQuat: [...c.prevQuat],
          radius: c.radius,
          collisionGroup: c.collisionGroup,
          collisionMask: c.collisionMask,
        }));
      }
      this.collidersDirty = false;
    }

    if (hasDeformable && this.constraintsDirty) {
      const nSp = this.springs.length;
      const nSt = this.stitches.length;
      if (this.gpu && encoder) {
        if (nSp * 16 > this.springScratch.length) {
          this.springScratch = new Float32Array(Math.max(nSp, 64) * 16);
          this.springScratchU32 = new Uint32Array(this.springScratch.buffer);
        }
        if (nSt * 8 > this.stitchScratch.length) {
          this.stitchScratch = new Float32Array(Math.max(nSt, 64) * 8);
          this.stitchScratchU32 = new Uint32Array(this.stitchScratch.buffer);
        }
        const spU32 = this.springScratchU32;
        for (let i = 0; i < nSp; i++) {
          const s = this.springs[i];
          const vo = s.body.vertOffset;
          const o = i * 16;
          // vec4 0: targetAndK
          this.springScratch[o] = s.target[0];
          this.springScratch[o + 1] = s.target[1];
          this.springScratch[o + 2] = s.target[2];
          this.springScratch[o + 3] = s.stiffness;
          // vec4 1: verts (u32)
          spU32[o + 4] = vo + s.localVerts[0];
          spU32[o + 5] = vo + s.localVerts[1];
          spU32[o + 6] = vo + s.localVerts[2];
          spU32[o + 7] = vo + s.localVerts[3];
          // vec4 2: weights
          this.springScratch[o + 8] = s.weights[0];
          this.springScratch[o + 9] = s.weights[1];
          this.springScratch[o + 10] = s.weights[2];
          this.springScratch[o + 11] = s.weights[3];
          // vec4 3: extra (maxForce, damping, enabled, 0)
          this.springScratch[o + 12] = s.maxForce;
          this.springScratch[o + 13] = s.damping;
          this.springScratch[o + 14] = s.enabled ? 1 : 0;
          this.springScratch[o + 15] = 0;
        }
        const stU32 = this.stitchScratchU32;
        for (let i = 0; i < nSt; i++) {
          const s = this.stitches[i];
          const o = i * 8;
          stU32[o] = s.bodyA.vertOffset + s.localA;
          stU32[o + 1] = s.bodyB.vertOffset + s.localB0;
          stU32[o + 2] = s.bodyB.vertOffset + s.localB1;
          stU32[o + 3] = s.enabled ? 1 : 0;
          this.stitchScratch[o + 4] = s.ratio;
          this.stitchScratch[o + 5] = s.stiffness;
          this.stitchScratch[o + 6] = 0; this.stitchScratch[o + 7] = 0;
        }
        this.gpu.encodeUploadConstraints(encoder, this.springScratch, nSp, this.stitchScratch, nSt);
      } else if (this.cpuState) {
        this.cpuState.springs = this.springs
          .filter((s) => s.enabled)
          .map((s) => {
            const vo = s.body.vertOffset;
            return {
              verts: [
                vo + s.localVerts[0],
                vo + s.localVerts[1],
                vo + s.localVerts[2],
                vo + s.localVerts[3],
              ] as [number, number, number, number],
              weights: [...s.weights] as [number, number, number, number],
              tx: s.target[0], ty: s.target[1], tz: s.target[2],
              k: s.stiffness,
              maxForce: s.maxForce,
              damping: s.damping,
            };
          });
        this.cpuState.stitches = this.stitches
          .filter((s) => s.enabled)
          .map((s) => ({
            i: s.bodyA.vertOffset + s.localA,
            j: s.bodyB.vertOffset + s.localB0,
            k: s.bodyB.vertOffset + s.localB1,
            r: s.ratio,
            stiffness: s.stiffness,
          }));
      }
      this.constraintsDirty = false;
    }

    if (hasDeformable && this.filtersDirty) {
      const stitchFilters = this.collectActiveStitchFilters();
      const numVerts = this.packedVertCount;
      const numSurfEdges = this.packedSurfEdges.length / 2;
      const filters =
        this.contact.filterRings <= 1 && this.contact.restExclusionRadius <= 0 && !this.packedVertRestExcl && stitchFilters.length === 0
          ? {
              vtExcluded: { rowPtr: new Uint32Array(numVerts + 1), colIndices: new Uint32Array(0) },
              eeExcluded: { rowPtr: new Uint32Array(numSurfEdges + 1), colIndices: new Uint32Array(0) },
            }
          : buildContactExclusionFilters(
              this.packedSurfFaces3,
              this.packedSurfEdges,
              numVerts,
              this.contact.filterRings,
              this.packedRestPos,
              this.contact.restExclusionRadius,
              this.contact.edgeEps,
              stitchFilters,
              this.packedVertRestExcl,
              this.packedVertBodyIds,
            );
      if (this.gpu) {
        this.gpu.updateContactFilters(filters.vtExcluded, filters.eeExcluded, encoder);
      } else if (this.cpuState) {
        this.cpuState.vtExcluded = filters.vtExcluded;
        this.cpuState.eeExcluded = filters.eeExcluded;
        this.cpuState.contactSnapshot = null;
      }
      this.filtersDirty = false;
    }
  }

  private emitNanOnce(): void {
    if (this._lastNanEmittedStep === this._stepCount) return;
    this._lastNanEmittedStep = this._stepCount;
    this.emit('nanDetected', { stepCount: this._stepCount, simTime: this._simTime });
  }

  private hasMovedPins(): boolean {
    for (let i = 0; i < this.bodies.length; i++) {
      if (this.bodies[i].activeMovedPinCount > 0) return true;
    }
    return false;
  }

  private hasMovedSprings(): boolean {
    return this.movedSpringCount > 0;
  }

  private snapshotSpringInterpEndpoints(): void {
    for (let i = 0; i < this.springs.length; i++) {
      const s = this.springs[i];
      if (!s.enabled || !s.moved) continue;
      s.interpStart[0] = s.prevTarget[0];
      s.interpStart[1] = s.prevTarget[1];
      s.interpStart[2] = s.prevTarget[2];
      s.interpEnd[0] = s.target[0];
      s.interpEnd[1] = s.target[1];
      s.interpEnd[2] = s.target[2];
    }
  }

  private applyInterpolatedSprings(u: number, isFinal: boolean): void {
    let any = false;
    for (let i = 0; i < this.springs.length; i++) {
      const s = this.springs[i];
      if (!s.enabled || !s.moved) continue;
      if (isFinal) {
        s.target[0] = s.interpEnd[0];
        s.target[1] = s.interpEnd[1];
        s.target[2] = s.interpEnd[2];
      } else {
        s.target[0] = s.interpStart[0] + u * (s.interpEnd[0] - s.interpStart[0]);
        s.target[1] = s.interpStart[1] + u * (s.interpEnd[1] - s.interpStart[1]);
        s.target[2] = s.interpStart[2] + u * (s.interpEnd[2] - s.interpStart[2]);
      }
      any = true;
    }
    if (any) this.constraintsDirty = true;
  }

  private finalizeMovedSprings(): void {
    for (let i = 0; i < this.springs.length; i++) {
      const s = this.springs[i];
      if (!s.moved) continue;
      s.prevTarget[0] = s.target[0];
      s.prevTarget[1] = s.target[1];
      s.prevTarget[2] = s.target[2];
      s.moved = false;
    }
    this.movedSpringCount = 0;
  }

  private slerpQuatInPlace(
    out: [number, number, number, number],
    a: readonly [number, number, number, number],
    b: readonly [number, number, number, number],
    u: number,
  ): void {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const sign = dot < 0 ? -1 : 1;
    const bx = b[0] * sign, by = b[1] * sign, bz = b[2] * sign, bw = b[3] * sign;
    dot *= sign;
    let ox: number, oy: number, oz: number, ow: number;
    if (dot > 0.9995) {
      ox = a[0] + u * (bx - a[0]);
      oy = a[1] + u * (by - a[1]);
      oz = a[2] + u * (bz - a[2]);
      ow = a[3] + u * (bw - a[3]);
    } else {
      const theta = Math.acos(Math.min(1, dot));
      const sinT = Math.sin(theta);
      const w0 = Math.sin((1 - u) * theta) / sinT;
      const w1 = Math.sin(u * theta) / sinT;
      ox = w0 * a[0] + w1 * bx;
      oy = w0 * a[1] + w1 * by;
      oz = w0 * a[2] + w1 * bz;
      ow = w0 * a[3] + w1 * bw;
    }
    const inv = 1 / (Math.hypot(ox, oy, oz, ow) || 1);
    out[0] = ox * inv;
    out[1] = oy * inv;
    out[2] = oz * inv;
    out[3] = ow * inv;
  }

  private snapshotColliderInterpEndpoints(): void {
    for (let i = 0; i < this.analyticColliders.length; i++) {
      const c = this.analyticColliders[i];
      c.interpStartP0[0] = c.prevP0[0]; c.interpStartP0[1] = c.prevP0[1]; c.interpStartP0[2] = c.prevP0[2];
      c.interpStartP1[0] = c.prevP1[0]; c.interpStartP1[1] = c.prevP1[1]; c.interpStartP1[2] = c.prevP1[2];
      c.interpStartQuat[0] = c.prevQuat[0]; c.interpStartQuat[1] = c.prevQuat[1];
      c.interpStartQuat[2] = c.prevQuat[2]; c.interpStartQuat[3] = c.prevQuat[3];
      c.interpEndP0[0] = c.p0[0]; c.interpEndP0[1] = c.p0[1]; c.interpEndP0[2] = c.p0[2];
      c.interpEndP1[0] = c.p1[0]; c.interpEndP1[1] = c.p1[1]; c.interpEndP1[2] = c.p1[2];
      c.interpEndQuat[0] = c.quat[0]; c.interpEndQuat[1] = c.quat[1];
      c.interpEndQuat[2] = c.quat[2]; c.interpEndQuat[3] = c.quat[3];
    }
    for (const [id, tm] of this.triMeshColliders) {
      let sc = this.tmInterpScratch.get(id);
      if (!sc) {
        sc = {
          startPos: [0, 0, 0], startQuat: [0, 0, 0, 1],
          endPos: [0, 0, 0], endQuat: [0, 0, 0, 1],
        };
        this.tmInterpScratch.set(id, sc);
      }
      sc.startPos[0] = tm.prevPos[0]; sc.startPos[1] = tm.prevPos[1]; sc.startPos[2] = tm.prevPos[2];
      sc.startQuat[0] = tm.prevQuat[0]; sc.startQuat[1] = tm.prevQuat[1];
      sc.startQuat[2] = tm.prevQuat[2]; sc.startQuat[3] = tm.prevQuat[3];
      sc.endPos[0] = tm.pos[0]; sc.endPos[1] = tm.pos[1]; sc.endPos[2] = tm.pos[2];
      sc.endQuat[0] = tm.quat[0]; sc.endQuat[1] = tm.quat[1];
      sc.endQuat[2] = tm.quat[2]; sc.endQuat[3] = tm.quat[3];
    }
  }

  private applyInterpolatedColliders(u: number, isFinal: boolean): void {
    let anyAnalytic = false;
    for (let i = 0; i < this.analyticColliders.length; i++) {
      const c = this.analyticColliders[i];
      if (isFinal) {
        c.p0[0] = c.interpEndP0[0]; c.p0[1] = c.interpEndP0[1]; c.p0[2] = c.interpEndP0[2];
        c.p1[0] = c.interpEndP1[0]; c.p1[1] = c.interpEndP1[1]; c.p1[2] = c.interpEndP1[2];
        c.quat[0] = c.interpEndQuat[0]; c.quat[1] = c.interpEndQuat[1];
        c.quat[2] = c.interpEndQuat[2]; c.quat[3] = c.interpEndQuat[3];
        anyAnalytic = true;
        continue;
      }
      if (c.type === 'plane') {
        if (c.baseNormal) {
          this.slerpQuatInPlace(c.quat, c.interpStartQuat, c.interpEndQuat, u);
          const qx = c.quat[0], qy = c.quat[1], qz = c.quat[2], qw = c.quat[3];
          const bx = c.baseNormal[0], by = c.baseNormal[1], bz = c.baseNormal[2];
          const tx = 2 * (qy * bz - qz * by);
          const ty = 2 * (qz * bx - qx * bz);
          const tz = 2 * (qx * by - qy * bx);
          const nx = bx + qw * tx + (qy * tz - qz * ty);
          const ny = by + qw * ty + (qz * tx - qx * tz);
          const nz = bz + qw * tz + (qx * ty - qy * tx);
          const inv = 1 / (Math.hypot(nx, ny, nz) || 1);
          c.p0[0] = nx * inv; c.p0[1] = ny * inv; c.p0[2] = nz * inv;
        }
        c.p1[0] = c.interpStartP1[0] + u * (c.interpEndP1[0] - c.interpStartP1[0]);
      } else if (c.type === 'capsule' && c.baseCapA && c.baseCapB) {
        const sMx = 0.5 * (c.interpStartP0[0] + c.interpStartP1[0]);
        const sMy = 0.5 * (c.interpStartP0[1] + c.interpStartP1[1]);
        const sMz = 0.5 * (c.interpStartP0[2] + c.interpStartP1[2]);
        const eMx = 0.5 * (c.interpEndP0[0] + c.interpEndP1[0]);
        const eMy = 0.5 * (c.interpEndP0[1] + c.interpEndP1[1]);
        const eMz = 0.5 * (c.interpEndP0[2] + c.interpEndP1[2]);
        const mx = sMx + u * (eMx - sMx);
        const my = sMy + u * (eMy - sMy);
        const mz = sMz + u * (eMz - sMz);
        this.slerpQuatInPlace(c.quat, c.interpStartQuat, c.interpEndQuat, u);
        const qx = c.quat[0], qy = c.quat[1], qz = c.quat[2], qw = c.quat[3];
        const ax = c.baseCapA[0], ay = c.baseCapA[1], az = c.baseCapA[2];
        const tax = 2 * (qy * az - qz * ay), tay = 2 * (qz * ax - qx * az), taz = 2 * (qx * ay - qy * ax);
        c.p0[0] = mx + ax + qw * tax + (qy * taz - qz * tay);
        c.p0[1] = my + ay + qw * tay + (qz * tax - qx * taz);
        c.p0[2] = mz + az + qw * taz + (qx * tay - qy * tax);
        const bx = c.baseCapB[0], by = c.baseCapB[1], bz = c.baseCapB[2];
        const tbx = 2 * (qy * bz - qz * by), tby = 2 * (qz * bx - qx * bz), tbz = 2 * (qx * by - qy * bx);
        c.p1[0] = mx + bx + qw * tbx + (qy * tbz - qz * tby);
        c.p1[1] = my + by + qw * tby + (qz * tbx - qx * tbz);
        c.p1[2] = mz + bz + qw * tbz + (qx * tby - qy * tbx);
      } else {
        c.p0[0] = c.interpStartP0[0] + u * (c.interpEndP0[0] - c.interpStartP0[0]);
        c.p0[1] = c.interpStartP0[1] + u * (c.interpEndP0[1] - c.interpStartP0[1]);
        c.p0[2] = c.interpStartP0[2] + u * (c.interpEndP0[2] - c.interpStartP0[2]);
        this.slerpQuatInPlace(c.quat, c.interpStartQuat, c.interpEndQuat, u);
      }
      anyAnalytic = true;
    }
    for (const [id, tm] of this.triMeshColliders) {
      const sc = this.tmInterpScratch.get(id);
      if (!sc) continue;
      if (isFinal) {
        tm.pos[0] = sc.endPos[0]; tm.pos[1] = sc.endPos[1]; tm.pos[2] = sc.endPos[2];
        tm.quat[0] = sc.endQuat[0]; tm.quat[1] = sc.endQuat[1];
        tm.quat[2] = sc.endQuat[2]; tm.quat[3] = sc.endQuat[3];
      } else {
        tm.pos[0] = sc.startPos[0] + u * (sc.endPos[0] - sc.startPos[0]);
        tm.pos[1] = sc.startPos[1] + u * (sc.endPos[1] - sc.startPos[1]);
        tm.pos[2] = sc.startPos[2] + u * (sc.endPos[2] - sc.startPos[2]);
        this.slerpQuatInPlace(tm.quat, sc.startQuat, sc.endQuat, u);
      }
    }
    if (anyAnalytic) this.collidersDirty = true;
  }

  private applyInterpolatedPins(u: number, isFinal: boolean): void {
    for (let bi = 0; bi < this.bodies.length; bi++) {
      const rec = this.bodies[bi];
      const count = rec.movedPinCount;
      if (count === 0 || rec.disposed) continue;
      const moved = rec.movedPins;
      const prev = rec.prevPinTargets;
      const targ = rec.pinTargets;
      for (let k = 0; k < count; k++) {
        const v = moved[k];
        if (rec.pinned[v] === 0 || (rec.pinMovedMark[v] & 2) === 0 || rec.pinCapturedOnGpu[v] !== 0) continue;
        const o = v * 3;
        const x = isFinal ? targ[o] : prev[o] + u * (targ[o] - prev[o]);
        const y = isFinal ? targ[o + 1] : prev[o + 1] + u * (targ[o + 1] - prev[o + 1]);
        const z = isFinal ? targ[o + 2] : prev[o + 2] + u * (targ[o + 2] - prev[o + 2]);
        if (this.gpu) {
          this.queuePinPatch(rec.vertOffset + v, PATCH_OP_SET_PIN_EXPLICIT, x, y, z);
        } else if (this.cpuState) {
          const gv = rec.vertOffset + v;
          this.cpuState.pinned[gv] = 1;
          this.cpuState.pinTargets[gv * 3] = x;
          this.cpuState.pinTargets[gv * 3 + 1] = y;
          this.cpuState.pinTargets[gv * 3 + 2] = z;
        }
      }
    }
  }

  private finalizeMovedPins(): void {
    for (let bi = 0; bi < this.bodies.length; bi++) {
      const rec = this.bodies[bi];
      const count = rec.movedPinCount;
      if (count === 0) continue;
      const moved = rec.movedPins;
      const prev = rec.prevPinTargets;
      const targ = rec.pinTargets;
      const mark = rec.pinMovedMark;
      for (let k = 0; k < count; k++) {
        const v = moved[k];
        if ((mark[v] & 2) !== 0) {
          const o = v * 3;
          prev[o] = targ[o];
          prev[o + 1] = targ[o + 1];
          prev[o + 2] = targ[o + 2];
        }
        mark[v] = 0;
      }
      rec.movedPinCount = 0;
      rec.activeMovedPinCount = 0;
    }
  }

  private hasMovedColliders(): boolean {
    for (let i = 0; i < this.analyticColliders.length; i++) {
      const c = this.analyticColliders[i];
      if (
        c.prevP0[0] !== c.p0[0] || c.prevP0[1] !== c.p0[1] || c.prevP0[2] !== c.p0[2] ||
        c.prevP1[0] !== c.p1[0] || c.prevP1[1] !== c.p1[1] || c.prevP1[2] !== c.p1[2] ||
        c.prevQuat[0] !== c.quat[0] || c.prevQuat[1] !== c.quat[1] ||
        c.prevQuat[2] !== c.quat[2] || c.prevQuat[3] !== c.quat[3]
      ) {
        return true;
      }
    }
    for (const tm of this.triMeshColliders.values()) {
      if (
        tm.prevPos[0] !== tm.pos[0] || tm.prevPos[1] !== tm.pos[1] || tm.prevPos[2] !== tm.pos[2] ||
        tm.prevQuat[0] !== tm.quat[0] || tm.prevQuat[1] !== tm.quat[1] ||
        tm.prevQuat[2] !== tm.quat[2] || tm.prevQuat[3] !== tm.quat[3]
      ) {
        return true;
      }
    }
    return false;
  }

  private advanceColliderPrevPoses(): void {
    let anyMoved = false;
    for (const c of this.analyticColliders) {
      if (
        c.prevP0[0] !== c.p0[0] || c.prevP0[1] !== c.p0[1] || c.prevP0[2] !== c.p0[2] ||
        c.prevP1[0] !== c.p1[0] || c.prevP1[1] !== c.p1[1] || c.prevP1[2] !== c.p1[2] ||
        c.prevQuat[0] !== c.quat[0] || c.prevQuat[1] !== c.quat[1] ||
        c.prevQuat[2] !== c.quat[2] || c.prevQuat[3] !== c.quat[3]
      ) {
        c.prevP0[0] = c.p0[0]; c.prevP0[1] = c.p0[1]; c.prevP0[2] = c.p0[2];
        c.prevP1[0] = c.p1[0]; c.prevP1[1] = c.p1[1]; c.prevP1[2] = c.p1[2];
        c.prevQuat[0] = c.quat[0]; c.prevQuat[1] = c.quat[1];
        c.prevQuat[2] = c.quat[2]; c.prevQuat[3] = c.quat[3];
        anyMoved = true;
      }
    }
    for (const tm of this.triMeshColliders.values()) {
      tm.prevPos[0] = tm.pos[0]; tm.prevPos[1] = tm.pos[1]; tm.prevPos[2] = tm.pos[2];
      tm.prevQuat[0] = tm.quat[0]; tm.prevQuat[1] = tm.quat[1];
      tm.prevQuat[2] = tm.quat[2]; tm.prevQuat[3] = tm.quat[3];
    }
    if (anyMoved) this.collidersDirty = true;
  }

  private ensureRigidTopologyBuilt(): void {
    if (!this.rigidTopologyDirty) return;
    this.rigidTopologyDirty = false;

    const B = this.rigidBodies.length;
    if (B === 0) {
      this.cpuRigidScene = null;
      if (this.gpu?.getRigidPipeline()) {
        this.gpu.uploadRigidTopology({
          numBodies: 0,
          numObjects: 0,
          numGroups: 0,
          numJoints: 0,
          numShapes: 0,
          numAttachments: 0,
          bodyPose: new Float32Array(0),
          bodyPoseRest: new Float32Array(0),
          bodyVel: new Float32Array(0),
          bodyExtWrench: new Float32Array(0),
          bodyMassProps: new Float32Array(0),
          objFreeCount: new Float32Array(0),
          groupInvSize: new Float32Array(0),
          jointEdges: new Uint32Array(0),
          excludedBodyEdges: new Uint32Array(0),
          jointMeta: new Float32Array(0),
          jointControl: new Float32Array(0),
          rigidShapes: new Float32Array(0),
          attachments: new Float32Array(0),
          historyAtStepStart: this.rigidCfg.historyAtStepStart,
          rigidContactEnabled: this.rigidCfg.rigidContact,
          contactDetectionMargin: this.rigidCfg.contactDetectionMargin,
          contactCapacity: this.rigidCfg.contactCapacity,
        });
      }
      return;
    }

    const rWeights = this.assertRigidEnabled();
    const prevCpuRigid = this.cpuRigidScene;
    const migrations: RigidBodyMigration[] = [];
    for (let i = 0; i < B; i++) {
      const rb = this.rigidBodies[i];
      if (rb.hasLiveState && rb.index >= 0) {
        migrations.push({
          oldIndex: rb.index,
          newIndex: i,
          migratePos: !rb.posDirtySinceSync,
          migrateRot: !rb.rotDirtySinceSync,
          migrateLinVel: !rb.linVelDirtySinceSync,
          migrateAngVel: !rb.angVelDirtySinceSync,
          migrateHistory: true,
        });
      }
      rb.index = i;
    }
    const jointMigrations: RigidJointMigration[] = [];
    for (let j = 0; j < this.joints.length; j++) {
      const jt = this.joints[j];
      if (jt.hasLiveState && jt.index >= 0) {
        jointMigrations.push({ oldIndex: jt.index, newIndex: j });
      }
      jt.index = j;
    }

    const ufParent = new Int32Array(B);
    for (let i = 0; i < B; i++) ufParent[i] = i;
    const find = (x: number): number => {
      while (ufParent[x] !== x) {
        ufParent[x] = ufParent[ufParent[x]];
        x = ufParent[x];
      }
      return x;
    };
    const union = (a: number, b: number) => {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) ufParent[rb] = ra;
    };

    const edgePairs: number[] = [];
    const excludedPairs: number[] = [];
    for (const j of this.joints) {
      if (!j.enabled) continue;
      if (j.parent !== null) {
        union(j.parent.index, j.child.index);
        edgePairs.push(j.parent.index, j.child.index);
        if (!j.collideConnected) {
          excludedPairs.push(j.parent.index, j.child.index);
        }
      }
    }

    const objKeyMap = new Map<string, number>();
    const bodyObject = new Int32Array(B);
    let numObjects = 0;
    for (let i = 0; i < B; i++) {
      const rb = this.rigidBodies[i];
      const key = rb.userArticulation !== undefined ? `u:${rb.userArticulation}` : `c:${find(i)}`;
      let oid = objKeyMap.get(key);
      if (oid === undefined) {
        oid = numObjects++;
        objKeyMap.set(key, oid);
      }
      bodyObject[i] = oid;
    }

    const bodyGroup = new Int32Array(B);
    let numGroups = 1;
    if (this.rigidCfg.scaleBy === 'articulation') {
      bodyGroup.set(bodyObject);
      numGroups = numObjects;
    }

    const objFreeCount = new Float32Array(numObjects);
    const groupSize = new Float32Array(numGroups);
    for (let i = 0; i < B; i++) {
      if (!this.rigidBodies[i].kinematic) objFreeCount[bodyObject[i]] += 1;
      groupSize[bodyGroup[i]] += 1;
    }
    const groupInvSize = new Float32Array(numGroups);
    for (let g = 0; g < numGroups; g++) groupInvSize[g] = 1.0 / Math.max(groupSize[g], 1.0);

    const jointEdges = Uint32Array.from(edgePairs);
    const excludedBodyEdges = Uint32Array.from(excludedPairs);

    if (this.gpu) {
      const bodyPose = new Float32Array(B * 8);
      const bodyPoseRest = new Float32Array(B * 8);
      const bodyVel = new Float32Array(B * 8);
      const bodyExtWrench = new Float32Array(B * 8);
      const bodyMassProps = new Float32Array(B * 28);
      const bodyMassPropsU32 = new Uint32Array(bodyMassProps.buffer);

      let totalShapes = 0;
      for (let i = 0; i < B; i++) {
        const rb = this.rigidBodies[i];
        totalShapes += rb.shapes.length;
        bodyPose.set(rb.pos, i * 8);
        bodyPose.set(rb.rot, i * 8 + 4);
        bodyPoseRest.set(rb.restPos, i * 8);
        bodyPoseRest.set(rb.restRot, i * 8 + 4);
        bodyVel.set(rb.linVel, i * 8);
        bodyVel[i * 8 + 3] = rb.adaptiveScale;
        bodyVel.set(rb.angVel, i * 8 + 4);
        bodyVel[i * 8 + 7] = rb.angularDamping;
        bodyExtWrench.set(rb.extForce, i * 8);
        bodyExtWrench.set(rb.extTorque, i * 8 + 4);

        const m = i * 28;
        const flags =
          ((rb.kinematic ? 1 : 0) |
            ((bodyObject[i] & 0x7fff) << 1) |
            ((bodyGroup[i] & 0x7fff) << 16)) >>>
          0;
        bodyMassProps[m + 0] = rb.com[0];
        bodyMassProps[m + 1] = rb.com[1];
        bodyMassProps[m + 2] = rb.com[2];
        bodyMassProps[m + 3] = rb.mass;
        bodyMassProps[m + 4] = rb.inertia[0];
        bodyMassProps[m + 5] = rb.inertia[1];
        bodyMassProps[m + 6] = rb.inertia[2];
        bodyMassProps[m + 7] = rb.invMass;
        bodyMassProps[m + 8] = rb.inertia[3];
        bodyMassProps[m + 9] = rb.inertia[4];
        bodyMassProps[m + 10] = rb.inertia[5];
        bodyMassPropsU32[m + 11] = flags;
        bodyMassProps[m + 12] = rb.inertia[6];
        bodyMassProps[m + 13] = rb.inertia[7];
        bodyMassProps[m + 14] = rb.inertia[8];
        bodyMassPropsU32[m + 15] =
          ((rb.collisionGroup & 0xffff) | ((rb.collisionMask & 0xffff) << 16)) >>> 0;
        bodyMassProps[m + 16] = rb.invInertia[0];
        bodyMassProps[m + 17] = rb.invInertia[1];
        bodyMassProps[m + 18] = rb.invInertia[2];
        bodyMassProps[m + 20] = rb.invInertia[3];
        bodyMassProps[m + 21] = rb.invInertia[4];
        bodyMassProps[m + 22] = rb.invInertia[5];
        bodyMassProps[m + 24] = rb.invInertia[6];
        bodyMassProps[m + 25] = rb.invInertia[7];
        bodyMassProps[m + 26] = rb.invInertia[8];
      }

      const J = this.joints.length;
      const jointMeta = new Float32Array(J * 32);
      const jointControl = new Float32Array(J * 4);
      const jMetaI32 = new Int32Array(jointMeta.buffer);
      const jMetaU32 = new Uint32Array(jointMeta.buffer);
      for (let j = 0; j < J; j++) {
        const jt = this.joints[j];
        const o = j * 32;
        jMetaU32[o + 0] = jt.typeCode;
        jMetaU32[o + 1] = jt.enabled ? 1 : 0;
        jMetaI32[o + 2] = jt.parent ? jt.parent.index : -1;
        jMetaI32[o + 3] = jt.child.index;
        jointMeta[o + 4] = jt.parentAnchor[0];
        jointMeta[o + 5] = jt.parentAnchor[1];
        jointMeta[o + 6] = jt.parentAnchor[2];
        jointMeta[o + 7] = jt.restAngle;
        jointMeta[o + 8] = jt.parentRot[0];
        jointMeta[o + 9] = jt.parentRot[1];
        jointMeta[o + 10] = jt.parentRot[2];
        jointMeta[o + 11] = jt.parentRot[3];
        jointMeta[o + 12] = jt.childAnchor[0];
        jointMeta[o + 13] = jt.childAnchor[1];
        jointMeta[o + 14] = jt.childAnchor[2];
        jointMeta[o + 15] = jt.linearKe;
        jointMeta[o + 16] = jt.childRot[0];
        jointMeta[o + 17] = jt.childRot[1];
        jointMeta[o + 18] = jt.childRot[2];
        jointMeta[o + 19] = jt.childRot[3];
        jointMeta[o + 20] = jt.axis[0];
        jointMeta[o + 21] = jt.axis[1];
        jointMeta[o + 22] = jt.axis[2];
        jointMeta[o + 23] = jt.angularKe;
        jointMeta[o + 24] = jt.linearKd;
        jointMeta[o + 25] = jt.angularKd;
        jointMeta[o + 26] = jt.limitLower;
        jointMeta[o + 27] = jt.limitUpper;
        jointMeta[o + 28] = jt.limitKe;
        jointMeta[o + 29] = jt.limitKd;
        jointMeta[o + 30] = jt.driveKe;
        jointMeta[o + 31] = jt.driveKd;
        jointControl[j * 4 + 0] = jt.targetQ;
        jointControl[j * 4 + 1] = jt.targetQd;
        jointControl[j * 4 + 2] = jt.restAngle;
      }

      const rigidShapes = new Float32Array(totalShapes * 16);
      const rsU32 = new Uint32Array(rigidShapes.buffer);
      let sOff = 0;
      for (let i = 0; i < B; i++) {
        const rb = this.rigidBodies[i];
        for (const sh of rb.shapes) {
          const o = sOff * 16;
          rsU32[o + 0] = i;
          rsU32[o + 1] = sh.type === 'sphere' ? SHAPE_TYPE_SPHERE : sh.type === 'box' ? SHAPE_TYPE_BOX : SHAPE_TYPE_CAPSULE;
          rigidShapes[o + 2] = sh.friction;
          rigidShapes[o + 3] = sh.margin;
          rigidShapes[o + 4] = sh.localPos[0];
          rigidShapes[o + 5] = sh.localPos[1];
          rigidShapes[o + 6] = sh.localPos[2];
          rigidShapes[o + 7] = sh.ke;
          rigidShapes[o + 8] = sh.localRot[0];
          rigidShapes[o + 9] = sh.localRot[1];
          rigidShapes[o + 10] = sh.localRot[2];
          rigidShapes[o + 11] = sh.localRot[3];
          rigidShapes[o + 12] = sh.extents[0];
          rigidShapes[o + 13] = sh.extents[1];
          rigidShapes[o + 14] = sh.extents[2];
          rigidShapes[o + 15] = sh.kd;
          sOff++;
        }
      }

      const A = this.attachments.length;
      const attachments = new Float32Array(A * 8);
      const attU32 = new Uint32Array(attachments.buffer);
      for (let a = 0; a < A; a++) {
        const att = this.attachments[a];
        const o = a * 8;
        attU32[o + 0] = att.body.index;
        attU32[o + 1] = att.deformable.vertOffset + att.localVertex;
        attU32[o + 2] = att.enabled ? 1 : 0;
        attachments[o + 3] = att.stiffness;
        attachments[o + 4] = att.localPoint[0];
        attachments[o + 5] = att.localPoint[1];
        attachments[o + 6] = att.localPoint[2];
        attachments[o + 7] = att.damping;
      }

      const packed: PackedRigidWorldData = {
        numBodies: B,
        numObjects,
        numGroups,
        numJoints: J,
        numShapes: totalShapes,
        numAttachments: A,
        bodyPose,
        bodyPoseRest,
        bodyVel,
        bodyExtWrench,
        bodyMassProps,
        objFreeCount,
        groupInvSize,
        jointEdges,
        excludedBodyEdges,
        jointMeta,
        jointControl,
        rigidShapes,
        attachments,
        historyAtStepStart: this.rigidCfg.historyAtStepStart,
        rigidContactEnabled: this.rigidCfg.rigidContact,
        contactDetectionMargin: this.rigidCfg.contactDetectionMargin,
        contactCapacity: this.rigidCfg.contactCapacity,
      };
      this.gpu.uploadRigidTopology(packed, this._stepCount, this._simTime, migrations, jointMigrations);
      for (let i = 0; i < B; i++) {
        const rb = this.rigidBodies[i];
        rb.hasLiveState = true;
        rb.posDirtySinceSync = false;
        rb.rotDirtySinceSync = false;
        rb.linVelDirtySinceSync = false;
        rb.angVelDirtySinceSync = false;
      }
      for (let j = 0; j < J; j++) this.joints[j].hasLiveState = true;
      this.rigidExtWrenchDirty = false;
      this.collidersDirty = true;
      return;
    }

    const bodyPos = new Float32Array(B * 3);
    const bodyRot = new Float32Array(B * 4);
    const bodyPosRest = new Float32Array(B * 3);
    const bodyRotRest = new Float32Array(B * 4);
    const bodyLinVel = new Float32Array(B * 3);
    const bodyAngVel = new Float32Array(B * 3);
    const bodyExtForce = new Float32Array(B * 3);
    const bodyExtTorque = new Float32Array(B * 3);
    const bodyCom = new Float32Array(B * 3);
    const bodyMass = new Float32Array(B);
    const bodyInvMass = new Float32Array(B);
    const bodyInertia = new Float32Array(B * 9);
    const bodyInvInertia = new Float32Array(B * 9);
    const bodyAngDamping = new Float32Array(B);
    const bodyKinematic = new Uint8Array(B);
    const bodyCollisionGroup = new Uint16Array(B);
    const bodyCollisionMask = new Uint16Array(B);
    const adaptiveScale = new Float32Array(B);
    const shapes: CpuRigidShape[] = [];

    for (let i = 0; i < B; i++) {
      const rb = this.rigidBodies[i];
      bodyPos.set(rb.pos, i * 3);
      bodyRot.set(rb.rot, i * 4);
      bodyPosRest.set(rb.restPos, i * 3);
      bodyRotRest.set(rb.restRot, i * 4);
      bodyLinVel.set(rb.linVel, i * 3);
      bodyAngVel.set(rb.angVel, i * 3);
      bodyExtForce.set(rb.extForce, i * 3);
      bodyExtTorque.set(rb.extTorque, i * 3);
      bodyCom.set(rb.com, i * 3);
      bodyMass[i] = rb.mass;
      bodyInvMass[i] = rb.invMass;
      bodyInertia.set(rb.inertia, i * 9);
      bodyInvInertia.set(rb.invInertia, i * 9);
      bodyAngDamping[i] = rb.angularDamping;
      bodyKinematic[i] = rb.kinematic ? 1 : 0;
      bodyCollisionGroup[i] = rb.collisionGroup;
      bodyCollisionMask[i] = rb.collisionMask;
      adaptiveScale[i] = rb.adaptiveScale;
      for (const sh of rb.shapes) {
        shapes.push({
          bodyIndex: i,
          type: sh.type === 'sphere' ? SHAPE_TYPE_SPHERE : sh.type === 'box' ? SHAPE_TYPE_BOX : SHAPE_TYPE_CAPSULE,
          localPos: [...sh.localPos],
          localRot: [...sh.localRot],
          extents: [...sh.extents],
          friction: sh.friction,
          ke: sh.ke,
          kd: sh.kd,
          margin: sh.margin,
        });
      }
    }

    const cpuJoints: CpuJoint[] = this.joints.map((jt) => ({
      type: jt.typeCode,
      enabled: jt.enabled,
      parent: jt.parent ? jt.parent.index : -1,
      child: jt.child.index,
      parentAnchor: [...jt.parentAnchor],
      parentRot: [...jt.parentRot],
      childAnchor: [...jt.childAnchor],
      childRot: [...jt.childRot],
      axis: [...jt.axis],
      linearKe: jt.linearKe,
      angularKe: jt.angularKe,
      linearKd: jt.linearKd,
      angularKd: jt.angularKd,
      limitLower: jt.limitLower,
      limitUpper: jt.limitUpper,
      limitKe: jt.limitKe,
      limitKd: jt.limitKd,
      targetQ: jt.targetQ,
      targetQd: jt.targetQd,
      driveKe: jt.driveKe,
      driveKd: jt.driveKd,
      restAngle: jt.restAngle,
      anglePrev: jt.restAngle,
    }));

    const cpuAtts: CpuAttachment[] = this.attachments.map((att) => ({
      enabled: att.enabled,
      bodyIndex: att.body.index,
      vertexIndex: att.deformable.vertOffset + att.localVertex,
      localPoint: [...att.localPoint],
      stiffness: att.stiffness,
      damping: att.damping,
    }));

    this.cpuRigidScene = {
      numBodies: B,
      numObjects,
      numGroups,
      bodyPos,
      bodyRot,
      bodyPosPrev: new Float32Array(bodyPos),
      bodyRotPrev: new Float32Array(bodyRot),
      bodyPosRest,
      bodyRotRest,
      bodyLinVel,
      bodyAngVel,
      bodyExtForce,
      bodyExtTorque,
      bodyCom,
      bodyMass,
      bodyInvMass,
      bodyInertia,
      bodyInvInertia,
      bodyAngDamping,
      bodyKinematic,
      bodyCollisionGroup,
      bodyCollisionMask,
      bodyObject,
      bodyGroup,
      adaptiveScale,
      graph: buildMeshGraphCSR(jointEdges, B),
      excludedBodyPairs: buildMeshGraphCSR(excludedBodyEdges, B),
      rigidContactEnabled: this.rigidCfg.rigidContact,
      contactDetectionMargin: this.rigidCfg.contactDetectionMargin,
      activeContacts: [],
      joints: cpuJoints,
      shapes,
      attachments: cpuAtts,
      history: createRigidHistory(B, numGroups, rWeights),
      historyAtStepStart: this.rigidCfg.historyAtStepStart,
      scaleCarryRatio: rWeights.scaleCarryRatio,
      bodyInertiaPos: new Float32Array(B * 3),
      bodyInertiaRot: new Float32Array(B * 4),
      bodyForces: new Float32Array(B * 3),
      bodyTorques: new Float32Array(B * 3),
      gradBodyFrame: new Float32Array(B * 6),
    };
    if (prevCpuRigid && (migrations.length > 0 || jointMigrations.length > 0)) {
      const next = this.cpuRigidScene;
      for (let k = 0; k < migrations.length; k++) {
        const m = migrations[k];
        if (m.oldIndex < 0 || m.oldIndex >= prevCpuRigid.numBodies) continue;
        const o3 = m.oldIndex * 3, n3 = m.newIndex * 3;
        const o4 = m.oldIndex * 4, n4 = m.newIndex * 4;
        const o6 = m.oldIndex * 6, n6 = m.newIndex * 6;
        if (m.migratePos) {
          next.bodyPos.set(prevCpuRigid.bodyPos.subarray(o3, o3 + 3), n3);
          next.bodyPosPrev.set(prevCpuRigid.bodyPosPrev.subarray(o3, o3 + 3), n3);
        }
        if (m.migrateRot) {
          next.bodyRot.set(prevCpuRigid.bodyRot.subarray(o4, o4 + 4), n4);
          next.bodyRotPrev.set(prevCpuRigid.bodyRotPrev.subarray(o4, o4 + 4), n4);
        }
        if (m.migrateLinVel) {
          next.bodyLinVel.set(prevCpuRigid.bodyLinVel.subarray(o3, o3 + 3), n3);
        }
        if (m.migrateAngVel) {
          next.bodyAngVel.set(prevCpuRigid.bodyAngVel.subarray(o3, o3 + 3), n3);
          next.adaptiveScale[m.newIndex] = prevCpuRigid.adaptiveScale[m.oldIndex];
        } else if (m.migrateHistory) {
          next.adaptiveScale[m.newIndex] = prevCpuRigid.adaptiveScale[m.oldIndex];
        }
        if (m.migrateHistory) {
          next.history.rotation.set(prevCpuRigid.history.rotation.subarray(o4, o4 + 4), n4);
          next.history.lastGradient.set(prevCpuRigid.history.lastGradient.subarray(o6, o6 + 6), n6);
          next.history.lastUpdate.set(prevCpuRigid.history.lastUpdate.subarray(o6, o6 + 6), n6);
          const w = next.history.historyWindow;
          if (w > 1 && prevCpuRigid.history.historyWindow === w) {
            const stride = (w - 1) * 12;
            next.history.older.set(
              prevCpuRigid.history.older.subarray(m.oldIndex * stride, (m.oldIndex + 1) * stride),
              m.newIndex * stride,
            );
          }
        }
      }
      for (let k = 0; k < jointMigrations.length; k++) {
        const jm = jointMigrations[k];
        if (jm.oldIndex >= 0 && jm.oldIndex < prevCpuRigid.joints.length && jm.newIndex < next.joints.length) {
          next.joints[jm.newIndex].anglePrev = prevCpuRigid.joints[jm.oldIndex].anglePrev;
        }
      }
    }
    for (let i = 0; i < B; i++) {
      const rb = this.rigidBodies[i];
      rb.hasLiveState = true;
      rb.posDirtySinceSync = false;
      rb.rotDirtySinceSync = false;
      rb.linVelDirtySinceSync = false;
      rb.angVelDirtySinceSync = false;
    }
    for (let j = 0; j < this.joints.length; j++) this.joints[j].hasLiveState = true;
    this.rigidExtWrenchDirty = false;
  }

  private syncRigidDynamicState(encoder?: GPUCommandEncoder): void {
    if (!this.rigidExtWrenchDirty || this.rigidBodies.length === 0) return;
    this.rigidExtWrenchDirty = false;
    const B = this.rigidBodies.length;
    if (this.gpu && encoder) {
      if (this.rigidExtWrenchScratch.length < B * 8) {
        this.rigidExtWrenchScratch = new Float32Array(B * 8);
      }
      for (let i = 0; i < B; i++) {
        const rb = this.rigidBodies[i];
        this.rigidExtWrenchScratch.set(rb.extForce, i * 8);
        this.rigidExtWrenchScratch.set(rb.extTorque, i * 8 + 4);
      }
      this.gpu.encodeUploadRigidExtWrenches(encoder, this.rigidExtWrenchScratch.subarray(0, B * 8));
    } else if (this.cpuRigidScene) {
      for (let i = 0; i < B; i++) {
        const rb = this.rigidBodies[i];
        this.cpuRigidScene.bodyExtForce.set(rb.extForce, i * 3);
        this.cpuRigidScene.bodyExtTorque.set(rb.extTorque, i * 3);
      }
    }
  }

  private buildGpuStepUniforms(): GpuStepUniforms {
    const initMode = this.initialization === 'inertial' ? 0 : this.initialization === 'adaptive' ? 1 : 2;
    const anySelfOrMulti =
      this.contact.selfContact &&
      (this.bodies.length > 1 || (this.bodies.length === 1 && this.bodies[0].selfContact));
    let maxBodyContactRadius = this.contact.bodyContactRadius;
    for (let i = 0; i < this.bodies.length; i++) {
      const r = this.bodies[i].clothMat?.contactRadius ?? this.bodies[i].tetMat?.contactRadius ?? 0;
      if (r > maxBodyContactRadius) maxBodyContactRadius = r;
    }
    let numPlaneColliders = 0;
    let numNonPlaneColliders = 0;
    for (let i = 0; i < this.analyticColliders.length; i++) {
      const c = this.analyticColliders[i];
      if (!c.enabled) continue;
      if (c.type === 'plane') numPlaneColliders++;
      else numNonPlaneColliders++;
    }
    const u = this._gpuStepUniforms;
    u.dt = this.fixedDt;
    u.gravity = this.gravity;
    u.initMode = initMode;
    u.iterations = this.solverIterations;
    u.dat = this.contact.dat;
    u.datGamma = this.contact.datGamma;
    u.tetInversionGuard = this.contact.tetInversionGuard;
    u.tetMinJacobian = this.contact.tetMinJacobian;
    u.selfContact = anySelfOrMulti;
    u.refreshMode = this.contact.refreshMode;
    u.queryRadius = this.contact.queryRadius;
    u.clothContactRadius = this.contact.clothContactRadius;
    u.clothContactStiffness = this.contact.clothContactStiffness;
    u.bodyContactRadius = this.contact.bodyContactRadius;
    u.maxBodyContactRadius = maxBodyContactRadius;
    u.bodyContactStiffness = this.contact.bodyContactStiffness;
    u.analyticSurfaceContact = this.contact.analyticSurfaceContact;
    u.frictionEps = this.contact.frictionEps;
    u.edgeEps = this.contact.edgeEps;
    u.numAnalyticColliders = this.analyticColliders.length;
    u.numPlaneColliders = numPlaneColliders;
    u.numNonPlaneColliders = numNonPlaneColliders;
    u.numSprings = this.springs.length;
    u.numStitches = this.stitches.length;
    u.aabbPad = Math.max(this.contact.queryRadius, maxBodyContactRadius) + 0.05;
    u.sleepingEnabled = this.sleepingCfg.enabled;
    u.sleepSpeedThreshold = this.sleepingCfg.speedThreshold;
    u.rigidIterations = this.rigidCfg.iterations;
    return u;
  }

  // ── Stepping API ────────────────────────────────────────────────────────

  encodeStep(encoder: GPUCommandEncoder, count = 1, options?: { exportRender?: boolean }): void {
    this.encodeStepInternal(encoder, count, options, null, false);
  }

  private encodeStepInternal(
    encoder: GPUCommandEncoder,
    count: number,
    options: { exportRender?: boolean } | undefined,
    interpWindow: StepInterpWindow | null,
    encodeRigidRingReadback: boolean,
  ): void {
    this.assertNotDisposed();
    if (!this.gpu) throw new ConfigValidationError('encodeStep() requires WebGPU backend.');
    if (count <= 0 || (this.bodies.length === 0 && this.rigidBodies.length === 0)) return;

    if (this.allGroupsSleeping()) {
      if (this.bodyFlagsDirty && this.gpu.hasTopology) {
        this.syncDynamicStateToBackend(encoder);
      }
      this._stepCount += count;
      this._simTime += count * this.fixedDt;
      this._lastSubstepCount = 0;
      this._lastEncodeMs = 0;
      return;
    }

    const t0 = performance.now();
    this.ensureTopologyBuilt();
    this.ensureRigidTopologyBuilt();
    this.syncRigidDynamicState(encoder);
    const stepUniforms = this.buildGpuStepUniforms();
    const postStepCount = this._stepCount + count;
    const postSimTime = this._simTime + count * this.fixedDt;
    const exportRender = options?.exportRender ?? true;
    const movedCols = interpWindow ? interpWindow.movedCols : this.hasMovedColliders();
    const movedPins = interpWindow ? interpWindow.movedPins : this.hasMovedPins();
    const movedSprings = interpWindow ? interpWindow.movedSprings : this.hasMovedSprings();
    const stepOffset = interpWindow ? interpWindow.stepOffset : 0;
    const totalSteps = interpWindow ? interpWindow.totalSteps : count;
    const isFirstBatch = interpWindow ? interpWindow.isFirstBatch : true;
    const isLastBatch = interpWindow ? interpWindow.isLastBatch : true;

    if (totalSteps > 1 && this.kinematicInterpolation && (movedCols || movedPins || movedSprings)) {
      if (!interpWindow) {
        if (movedCols) this.snapshotColliderInterpEndpoints();
        if (movedSprings) this.snapshotSpringInterpEndpoints();
      }
      for (let s = 0; s < count; s++) {
        const globalS = stepOffset + s;
        const isGlobalFinal = globalS === totalSteps - 1;
        const isBatchFinal = s === count - 1;
        const u = isGlobalFinal ? 1.0 : (globalS + 1) / totalSteps;
        if (movedCols) this.applyInterpolatedColliders(u, isGlobalFinal);
        if (movedPins) this.applyInterpolatedPins(u, isGlobalFinal);
        if (movedSprings) this.applyInterpolatedSprings(u, isGlobalFinal);
        this.syncDynamicStateToBackend(encoder);
        this.gpu.encodeSubsteps(
          encoder,
          1,
          stepUniforms,
          this._stepCount + s + 1,
          this._simTime + (s + 1) * this.fixedDt,
          isBatchFinal ? exportRender : false,
          isFirstBatch && s === 0,
          encodeRigidRingReadback && isBatchFinal,
        );
        if (movedCols) this.advanceColliderPrevPoses();
      }
      if (isLastBatch) {
        if (movedPins) this.finalizeMovedPins();
        if (movedSprings) this.finalizeMovedSprings();
      }
    } else {
      if (this.kinematicInterpolation && movedPins && isFirstBatch) {
        this.applyInterpolatedPins(1.0, true);
        this.finalizeMovedPins();
      }
      if (this.kinematicInterpolation && movedSprings && isFirstBatch) {
        this.finalizeMovedSprings();
      }
      this.syncDynamicStateToBackend(encoder);
      if (count > 1 && movedCols && isFirstBatch) {
        // Match CPU reference semantics: apply kinematic collider motion on substep 0, then hold
        // the new pose with zero residual velocity for substeps 1..count-1 inside the same encoder.
        this.gpu.encodeSubsteps(
          encoder,
          1,
          stepUniforms,
          this._stepCount + 1,
          this._simTime + this.fixedDt,
          false,
          true,
          false,
        );
        this.advanceColliderPrevPoses();
        this.syncDynamicStateToBackend(encoder);
        this.gpu.encodeSubsteps(
          encoder,
          count - 1,
          stepUniforms,
          postStepCount,
          postSimTime,
          exportRender,
          false,
          encodeRigidRingReadback,
        );
      } else {
        this.gpu.encodeSubsteps(
          encoder,
          count,
          stepUniforms,
          postStepCount,
          postSimTime,
          exportRender,
          isFirstBatch,
          encodeRigidRingReadback,
        );
        if (movedCols) this.advanceColliderPrevPoses();
      }
    }
    this.renderExportStale = !exportRender;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (b.enabled) b.aabbGpuEpoch = b.stateEpoch;
    }

    this._stepCount = postStepCount;
    this._simTime = postSimTime;
    this._overflowStepToken++;
    if (this.rigidBodies.length > 0) {
      this._rigidOverflowStepToken++;
    }
    this._lastSubstepCount = count;
    this._lastEncodeMs = performance.now() - t0;
  }

  step(count = 1): void {
    this.assertNotDisposed();
    if (count <= 0 || (this.bodies.length === 0 && this.rigidBodies.length === 0)) return;

    if (this.allGroupsSleeping()) {
      if (this.bodyFlagsDirty) {
        if (this.gpu && this.device && this.gpu.hasTopology) {
          const enc = this.device.createCommandEncoder({ label: 'nedo-sleep-flag-sync' });
          this.syncDynamicStateToBackend(enc);
          this.device.queue.submit([enc.finish()]);
        } else if (this.cpuState) {
          this.syncDynamicStateToBackend();
        }
      }
      this._stepCount += count;
      this._simTime += count * this.fixedDt;
      this._lastSubstepCount = 0;
      this._lastEncodeMs = 0;
      return;
    }

    if (this.gpu && this.device) {
      // Chunk very large step() calls (e.g. step(180) in headless scripts) into <= 16 substeps
      // per command encoder so GPU drivers never hit single-command-buffer pass limits, while
      // keeping kinematicInterpolation continuous across the full `count` span!
      const movedCols = this.hasMovedColliders();
      const movedPins = this.hasMovedPins();
      const movedSprings = this.hasMovedSprings();
      const useMultiInterp = count > 1 && this.kinematicInterpolation && (movedCols || movedPins || movedSprings);
      if (useMultiInterp) {
        if (movedCols) this.snapshotColliderInterpEndpoints();
        if (movedSprings) this.snapshotSpringInterpEndpoints();
      }
      let offset = 0;
      let remaining = count;
      while (remaining > 0) {
        const batch = Math.min(remaining, 16);
        const isFirstBatch = offset === 0;
        const isLastBatch = remaining === batch;
        const encoder = this.device.createCommandEncoder({ label: 'nedo-world-step' });
        this._stepExportOpts.exportRender = isLastBatch;
        const win = this._stepInterpWindow;
        win.stepOffset = offset;
        win.totalSteps = count;
        win.movedCols = movedCols;
        win.movedPins = movedPins;
        win.movedSprings = movedSprings;
        win.isFirstBatch = isFirstBatch;
        win.isLastBatch = isLastBatch;
        this.encodeStepInternal(encoder, batch, this._stepExportOpts, win, isLastBatch);
        // Batch non-blocking overflow + NaN counter copies into the same command encoder (zero extra queue.submit!)
        const defOvCaps =
          isLastBatch && this.gpu.hasTopology
            ? this.gpu.encodeOverflowCopyIfIdle(encoder)
            : null;
        const rigPipe =
          isLastBatch && this.rigidCfg.rigidContact && this.rigidBodies.length > 0
            ? this.gpu.getRigidPipeline()
            : null;
        const rigOvTopo = rigPipe ? rigPipe.encodeOverflowCopyIfIdle(encoder) : null;
        this.device.queue.submit([encoder.finish()]);
        this.gpu.schedulePostSubmitTasks();
        if (defOvCaps) {
          const token = this._overflowStepToken;
          this.gpu.finishOverflowPollAsync(defOvCaps, (vtOv, eeOv, vtCap, eeCap, nanDetected) => {
            if (nanDetected) {
              this.emitNanOnce();
            }
            if (vtOv > 0 || eeOv > 0) {
              this.consumeOverflowIncident(token, vtOv, eeOv, vtCap, eeCap, nanDetected);
            }
          });
        }
        if (rigPipe && rigOvTopo) {
          const rigToken = this._rigidOverflowStepToken;
          rigPipe.finishOverflowPollAsync(rigOvTopo, (pairOv, contactOv, pairCap, contactCap) => {
            this.consumeRigidOverflowIncident(rigToken, pairOv, contactOv, pairCap, contactCap);
          });
        }
        offset += batch;
        remaining -= batch;
      }
      // Non-blocking sleep monitor when sleeping.enabled === true
      if (this.sleepingCfg.enabled && this.gpu.hasTopology) {
        if (this.gpuWakePendingSteps > 0) {
          this.gpuWakePendingSteps = Math.max(0, this.gpuWakePendingSteps - count);
        }
        this.sleepStepsSincePoll += count;
        if (this.sleepStepsSincePoll >= 10) {
          const elapsed = this.sleepStepsSincePoll * this.fixedDt;
          const epochCount = this.snapshotSleepPollEpochs();
          const launched = this.gpu.pollBodyMaxSpeedsAsync((speeds, wokeFlags) => {
            this.updateSleepFromBodySpeeds(speeds, elapsed, wokeFlags, epochCount);
          });
          if (launched) {
            this.sleepStepsSincePoll = 0;
          }
        }
      }
      return;
    }

    // CPU reference path
    const t0 = performance.now();
    this.ensureTopologyBuilt();
    this.ensureRigidTopologyBuilt();
    const cpuMovedCols = this.hasMovedColliders();
    const cpuMovedPins = this.hasMovedPins();
    const cpuMovedSprings = this.hasMovedSprings();
    const cpuDoInterp = count > 1 && this.kinematicInterpolation && (cpuMovedCols || cpuMovedPins || cpuMovedSprings);
    if (cpuDoInterp) {
      if (cpuMovedCols) this.snapshotColliderInterpEndpoints();
      if (cpuMovedSprings) this.snapshotSpringInterpEndpoints();
    } else {
      if (this.kinematicInterpolation && cpuMovedPins) {
        this.applyInterpolatedPins(1.0, true);
        this.finalizeMovedPins();
      }
      if (this.kinematicInterpolation && cpuMovedSprings) {
        this.finalizeMovedSprings();
      }
      this.syncDynamicStateToBackend();
    }
    this.syncRigidDynamicState();
    if (this.cpuState || this.cpuRigidScene) {
      const anySelfOrMulti =
        this.contact.selfContact &&
        (this.bodies.length > 1 || (this.bodies.length === 1 && this.bodies[0].selfContact));
      const cpuPlanes: CpuAnalyticCollider[] = this.analyticColliders.map((c) => ({
        type: c.type,
        enabled: c.enabled,
        friction: c.friction,
        p0: [...c.p0],
        p1: [...c.p1],
        prevP0: [...c.prevP0],
        prevP1: [...c.prevP1],
        quat: [...c.quat],
        prevQuat: [...c.prevQuat],
        radius: c.radius,
        collisionGroup: c.collisionGroup,
        collisionMask: c.collisionMask,
      }));
      const rigidBinding =
        this.cpuRigidScene && this.rigidWeights
          ? {
              scene: this.cpuRigidScene,
              weights: this.rigidWeights,
              iterations: this.rigidCfg.iterations,
              planes: cpuPlanes,
            }
          : null;
      for (let s = 0; s < count; s++) {
        if (cpuDoInterp) {
          const isFinal = s === count - 1;
          const u = isFinal ? 1.0 : (s + 1) / count;
          if (cpuMovedCols) this.applyInterpolatedColliders(u, isFinal);
          if (cpuMovedPins) this.applyInterpolatedPins(u, isFinal);
          if (cpuMovedSprings) this.applyInterpolatedSprings(u, isFinal);
          this.syncDynamicStateToBackend();
          for (let ci = 0; ci < cpuPlanes.length; ci++) {
            const src = this.analyticColliders[ci];
            const dst = cpuPlanes[ci];
            dst.p0[0] = src.p0[0]; dst.p0[1] = src.p0[1]; dst.p0[2] = src.p0[2];
            dst.p1[0] = src.p1[0]; dst.p1[1] = src.p1[1]; dst.p1[2] = src.p1[2];
            dst.quat[0] = src.quat[0]; dst.quat[1] = src.quat[1];
            dst.quat[2] = src.quat[2]; dst.quat[3] = src.quat[3];
            dst.prevP0[0] = src.prevP0[0]; dst.prevP0[1] = src.prevP0[1]; dst.prevP0[2] = src.prevP0[2];
            dst.prevP1[0] = src.prevP1[0]; dst.prevP1[1] = src.prevP1[1]; dst.prevP1[2] = src.prevP1[2];
            dst.prevQuat[0] = src.prevQuat[0]; dst.prevQuat[1] = src.prevQuat[1];
            dst.prevQuat[2] = src.prevQuat[2]; dst.prevQuat[3] = src.prevQuat[3];
          }
        }
        if (this.cpuState && this.sleepingCfg.enabled) {
          this.wakeCpuOverlappingBodies();
        }
        const res = stepCpuReference(
          this.cpuState,
          this.weights,
          {
            dt: this.fixedDt,
            gravity: this.gravity,
            iterations: this.solverIterations,
            initialization: this.initialization,
            bodyContactRadius: this.contact.bodyContactRadius,
            bodyContactStiffness: this.contact.bodyContactStiffness,
            analyticSurfaceContact: this.contact.analyticSurfaceContact,
            frictionEps: this.contact.frictionEps,
            tetInversionGuard: this.contact.tetInversionGuard,
            tetMinJacobian: this.contact.tetMinJacobian,
            dat: this.contact.dat,
            datGamma: this.contact.datGamma,
            selfContact: anySelfOrMulti,
            refreshMode: this.contact.refreshMode,
            queryRadius: this.contact.queryRadius,
            clothContactRadius: this.contact.clothContactRadius,
            clothContactStiffness: this.contact.clothContactStiffness,
            edgeEps: this.contact.edgeEps,
          },
          rigidBinding,
        );
        if (this.cpuState) {
          this.lastCpuGradRms = Array.from(res.gradRms);
          this.lastCpuLogScale = [];
          for (let g = 0; g < this.packedNumGroups; g++) {
            this.lastCpuLogScale.push([res.logScale[g * 3], res.logScale[g * 3 + 1], res.logScale[g * 3 + 2]]);
          }
        }
        this.advanceColliderPrevPoses();
        for (let ci = 0; ci < cpuPlanes.length; ci++) {
          const src = this.analyticColliders[ci];
          const dst = cpuPlanes[ci];
          dst.prevP0[0] = src.prevP0[0]; dst.prevP0[1] = src.prevP0[1]; dst.prevP0[2] = src.prevP0[2];
          dst.prevP1[0] = src.prevP1[0]; dst.prevP1[1] = src.prevP1[1]; dst.prevP1[2] = src.prevP1[2];
          dst.prevQuat[0] = src.prevQuat[0]; dst.prevQuat[1] = src.prevQuat[1];
          dst.prevQuat[2] = src.prevQuat[2]; dst.prevQuat[3] = src.prevQuat[3];
        }
        if (this.collidersDirty && !cpuDoInterp) this.syncDynamicStateToBackend();
      }
      if (cpuDoInterp && cpuMovedPins) this.finalizeMovedPins();
      if (cpuDoInterp && cpuMovedSprings) this.finalizeMovedSprings();
      // Mirror CPU positions back into body records
      if (this.cpuState) {
        const speeds = this.sleepingCfg.enabled ? new Float32Array(this.bodies.length) : null;
        for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
          const b = this.bodies[bIdx];
          b.positions.set(
            this.cpuState.positions.subarray(b.vertOffset * 3, (b.vertOffset + b.vertexCount) * 3),
          );
          b.velocities.set(
            this.cpuState.velocities.subarray(b.vertOffset * 3, (b.vertOffset + b.vertexCount) * 3),
          );
          if (speeds) {
            let maxS = 0;
            for (let i = 0; i < b.vertexCount; i++) {
              const s = Math.hypot(b.velocities[i * 3], b.velocities[i * 3 + 1], b.velocities[i * 3 + 2]);
              if (s > maxS) maxS = s;
            }
            speeds[bIdx] = maxS;
          }
        }
        if (speeds) {
          this.updateSleepFromBodySpeeds(speeds, count * this.fixedDt);
        }
      }
      if (this.cpuRigidScene) {
        const rs = this.cpuRigidScene;
        for (let i = 0; i < this.rigidBodies.length; i++) {
          const rb = this.rigidBodies[i];
          rb.pos[0] = rs.bodyPos[i * 3]; rb.pos[1] = rs.bodyPos[i * 3 + 1]; rb.pos[2] = rs.bodyPos[i * 3 + 2];
          rb.rot[0] = rs.bodyRot[i * 4]; rb.rot[1] = rs.bodyRot[i * 4 + 1]; rb.rot[2] = rs.bodyRot[i * 4 + 2]; rb.rot[3] = rs.bodyRot[i * 4 + 3];
          rb.linVel[0] = rs.bodyLinVel[i * 3]; rb.linVel[1] = rs.bodyLinVel[i * 3 + 1]; rb.linVel[2] = rs.bodyLinVel[i * 3 + 2];
          rb.angVel[0] = rs.bodyAngVel[i * 3]; rb.angVel[1] = rs.bodyAngVel[i * 3 + 1]; rb.angVel[2] = rs.bodyAngVel[i * 3 + 2];
          rb.adaptiveScale = rs.adaptiveScale[i];
        }
      }
    }
    this._stepCount += count;
    this._simTime += count * this.fixedDt;
    this._lastSubstepCount = count;
    this._lastEncodeMs = performance.now() - t0;
  }

  advance(frameDt: number): number {
    const substeps = this._consumeFrameSubsteps(frameDt);
    if (substeps > 0) {
      this.step(substeps);
    }
    return substeps;
  }

  // ── Diagnostics & Lifecycle ─────────────────────────────────────────────

  async warmPipelines(groups?: PipelineGroupName[] | 'all'): Promise<void> {
    this.assertNotDisposed();
    if (!this.gpu) return;
    await this.gpu.warmPipelines(groups);
  }

  getStats(): WorldStats {
    let verts = 0, tris = 0, tets = 0;
    for (const b of this.bodies) {
      verts += b.vertexCount;
      tris += b.clothTopo ? b.clothTopo.numFaces : (b.tetTopo?.numSurfaceFaces ?? 0);
      tets += b.tetTopo?.numTets ?? 0;
    }
    const rigPipe = this.gpu && this.rigidBodies.length > 0 ? this.gpu.getRigidPipeline() : null;
    const rigidReadbackStepCount = rigPipe && !this.rigidTopologyDirty ? rigPipe.latestReadbackStepCount : this._stepCount;
    const rigidReadbackSimTime = rigPipe && !this.rigidTopologyDirty ? rigPipe.latestReadbackSimTime : this._simTime;
    return {
      backend: this.backend,
      precision: this.precision,
      simTime: this._simTime,
      stepCount: this._stepCount,
      rigidReadbackStepCount,
      rigidReadbackSimTime,
      bodyCount: this.bodies.length,
      rigidBodyCount: this.rigidBodies.length,
      jointCount: this.joints.length,
      colliderCount: this.analyticColliders.length + this.triMeshColliders.size,
      vertexCount: verts,
      triangleCount: tris,
      tetCount: tets,
      solverIterations: this.solverIterations,
      lastSubstepCount: this._lastSubstepCount,
      lastEncodeMs: this._lastEncodeMs,
      contactOverflowCount: this._contactOverflowCount,
      isDisposed: this._isDisposed,
    };
  }

  private consumeOverflowIncident(
    stepToken: number,
    vtOverflow: number,
    eeOverflow: number,
    currentVtCap: number,
    currentEeCap: number,
    nanDetected = false,
  ): boolean {
    if (this._isDisposed || !this.gpu || stepToken <= this._consumedOverflowToken) {
      return false;
    }
    this._consumedOverflowToken = stepToken;
    this.gpu.clearOverflowCounters();

    // Never auto-grow VT/EE buffers to multi-million capacity during a NaN storm
    if (nanDetected) {
      return false;
    }

    const maxCap = this.gpu.getMaxPairCapacity();
    const nextCapFor = (cur: number, ov: number): number => {
      if (ov <= 0) return cur;
      const needed = cur + ov;
      let target = Math.max(cur * 2, needed);
      // Round up to next power of 2 for smooth geometric growth, clamped to device limits
      let p2 = 1;
      while (p2 < target && p2 < maxCap) p2 *= 2;
      return Math.min(maxCap, Math.max(cur, p2));
    };

    const reqVt = nextCapFor(Math.max(currentVtCap, this.contact.vtPairCapacity), vtOverflow);
    const reqEe = nextCapFor(Math.max(currentEeCap, this.contact.eePairCapacity), eeOverflow);
    const grown = this.gpu.growPairBuffers(reqVt, reqEe);
    this.contact.vtPairCapacity = grown.vtCapacity;
    this.contact.eePairCapacity = grown.eeCapacity;
    this._contactOverflowCount += vtOverflow + eeOverflow;

    this.emit('contactOverflow', {
      vtOverflow,
      eeOverflow,
      newVtCapacity: grown.vtCapacity,
      newEeCapacity: grown.eeCapacity,
    });
    return true;
  }

  private consumeRigidOverflowIncident(
    stepToken: number,
    pairOverflow: number,
    contactOverflow: number,
    currentPairCap: number,
    currentContactCap: number,
  ): boolean {
    if (this._isDisposed || !this.gpu || stepToken <= this._consumedRigidOverflowToken) {
      return false;
    }
    const rig = this.gpu.getRigidPipeline();
    if (!rig) return false;
    this._consumedRigidOverflowToken = stepToken;
    rig.clearOverflowCounters();

    const maxContactCap = rig.getMaxRigidContactCapacity();
    const nextCapFor = (cur: number, ov: number, capLimit: number): number => {
      if (ov <= 0) return cur;
      const needed = cur + ov;
      const target = Math.max(cur * 2, needed);
      let p2 = 1;
      while (p2 < target && p2 < capLimit) p2 *= 2;
      return Math.min(capLimit, Math.max(cur, p2));
    };

    const reqPair = nextCapFor(currentPairCap, pairOverflow, maxContactCap);
    const reqContact = nextCapFor(
      Math.max(currentContactCap, this.rigidCfg.contactCapacity),
      contactOverflow,
      maxContactCap,
    );
    const grown = rig.growContactBuffers(reqPair, reqContact);
    this.rigidCfg.contactCapacity = grown.contactCapacity;
    const totalOv = pairOverflow + contactOverflow;
    this._contactOverflowCount += totalOv;

    this.emit('contactOverflow', {
      vtOverflow: 0,
      eeOverflow: 0,
      newVtCapacity: this.contact.vtPairCapacity,
      newEeCapacity: this.contact.eePairCapacity,
      rigidOverflow: totalOv,
      newRigidCapacity: grown.contactCapacity,
    });
    return true;
  }

  async readTelemetry(): Promise<BodyTelemetry[]> {
    this.assertNotDisposed();
    if (this.bodies.length === 0) return [];
    this.ensureTopologyBuilt();
    if (this.gpu && this.device) {
      // Ensure latest collider poses, disabled/active flags, filters, materials, and patches
      // are flushed to GPU before evaluating telemetry (matches cpu-ref behavior without stepping).
      if (
        this.collidersDirty ||
        this.bodyFlagsDirty ||
        this.filtersDirty ||
        this.materialDirty ||
        this.pendingPatchCount > 0 ||
        this.pendingRangeImpulses.length > 0
      ) {
        const enc = this.device.createCommandEncoder({ label: 'nedo-telemetry-sync' });
        this.syncDynamicStateToBackend(enc);
        this.device.queue.submit([enc.finish()]);
      }
      return this.gpu.readBodyTelemetry(
        this.analyticColliders.length,
        this.contact.bodyContactRadius,
        this.contact.bodyContactStiffness,
      );
    }

    // CPU-ref exact telemetry
    this.syncDynamicStateToBackend();
    const out: BodyTelemetry[] = [];
    const st = this.cpuState;
    for (let bIdx = 0; bIdx < this.bodies.length; bIdx++) {
      const b = this.bodies[bIdx];
      let cx = 0, cy = 0, cz = 0, massSum = 0;
      let vx = 0, vy = 0, vz = 0, ke = 0, maxSpeed = 0;
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let contactCount = 0, groundedMass = 0, totalLoad = 0;
      const cRadius = b.clothMat?.contactRadius ?? b.tetMat?.contactRadius ?? 0;
      const r = cRadius > 0 ? cRadius : this.contact.bodyContactRadius;

      for (let i = 0; i < b.vertexCount; i++) {
        const gv = b.vertOffset + i;
        const px = st ? st.positions[gv * 3] : b.positions[i * 3];
        const py = st ? st.positions[gv * 3 + 1] : b.positions[i * 3 + 1];
        const pz = st ? st.positions[gv * 3 + 2] : b.positions[i * 3 + 2];
        const m = b.masses[i];
        cx += m * px; cy += m * py; cz += m * pz; massSum += m;
        if (px < minX) minX = px; if (py < minY) minY = py; if (pz < minZ) minZ = pz;
        if (px > maxX) maxX = px; if (py > maxY) maxY = py; if (pz > maxZ) maxZ = pz;

        if (b.enabled) {
          const vix = st ? st.velocities[gv * 3] : b.velocities[i * 3];
          const viy = st ? st.velocities[gv * 3 + 1] : b.velocities[i * 3 + 1];
          const viz = st ? st.velocities[gv * 3 + 2] : b.velocities[i * 3 + 2];
          const spd2 = vix * vix + viy * viy + viz * viz;
          const spd = Math.sqrt(spd2);
          vx += m * vix; vy += m * viy; vz += m * viz;
          ke += 0.5 * m * spd2;
          if (spd > maxSpeed) maxSpeed = spd;

          if (st && this.contact.bodyContactStiffness > 0) {
            let hit = false;
            for (let cIdx = 0; cIdx < st.colliders.length; cIdx++) {
              const col = st.colliders[cIdx];
              if (!col.enabled) continue;
              if (((b.collisionGroup & (col.collisionMask ?? 0xffff)) === 0) ||
                  (((col.collisionGroup ?? 0xffff) & b.collisionMask) === 0)) {
                continue;
              }
              const sdf = evalAnalyticColliderSDF(col, px, py, pz);
              const { load } = evalContactPotential(sdf.gap, r, this.contact.bodyContactStiffness);
              if (load > 0) {
                hit = true;
                totalLoad += load;
              }
            }
            if (hit) {
              contactCount++;
              groundedMass += m;
            }
          }
        }
      }
      const invM = massSum > 1e-12 ? 1 / massSum : 0;
      out.push({
        bodyId: b.id,
        centerOfMass: [cx * invM, cy * invM, cz * invM],
        meanVelocity: [vx * invM, vy * invM, vz * invM],
        totalMass: massSum,
        kineticEnergy: ke,
        maxSpeed,
        aabbMin: b.vertexCount > 0 ? [minX, minY, minZ] : [0, 0, 0],
        aabbMax: b.vertexCount > 0 ? [maxX, maxY, maxZ] : [0, 0, 0],
        contactVertexCount: contactCount,
        groundedMassFraction: groundedMass * invM,
        totalContactLoad: totalLoad,
      });
    }
    return out;
  }

  async readDiagnostics(): Promise<WorldDiagnostics> {
    this.assertNotDisposed();
    const base = this.getStats();
    if (this.gpu) {
      this.ensureTopologyBuilt();
      this.ensureRigidTopologyBuilt();
      const stepToken = this._overflowStepToken;
      const rigidStepToken = this._rigidOverflowStepToken;
      const d = await this.gpu.readDiagnostics();
      let maxSpeed = d.maxSpeed;
      let nanDetected = d.nanDetected;
      let activeRigidContacts = 0;
      let reportedRigidOv = 0;
      let rigidContactCapacity = this.rigidCfg.contactCapacity;
      if (this.rigidBodies.length > 0) {
        const rig = this.gpu.getRigidPipeline();
        if (rig) {
          const [states, rc] = await Promise.all([
            rig.readBodyStatesNow(this._stepCount, this._simTime),
            rig.readContactDiagnostics(),
          ]);
          activeRigidContacts = rc.activeContacts;
          rigidContactCapacity = rc.contactCapacity;
          if (rc.pairOverflow > 0 || rc.contactOverflow > 0) {
            const consumed = this.consumeRigidOverflowIncident(
              rigidStepToken,
              rc.pairOverflow,
              rc.contactOverflow,
              rc.pairCapacity,
              rc.contactCapacity,
            );
            if (consumed) {
              reportedRigidOv = rc.pairOverflow + rc.contactOverflow;
              rigidContactCapacity = this.rigidCfg.contactCapacity;
            } else {
              reportedRigidOv = 0;
              rigidContactCapacity = this.rigidCfg.contactCapacity;
            }
          }
          const B = this.rigidBodies.length;
          for (let b = 0; b < B; b++) {
            const o = b * 16;
            const px = states[o], py = states[o + 1], pz = states[o + 2];
            const qx = states[o + 4], qy = states[o + 5], qz = states[o + 6], qw = states[o + 7];
            const vx = states[o + 8], vy = states[o + 9], vz = states[o + 10];
            const wx = states[o + 12], wy = states[o + 13], wz = states[o + 14];
            if (
              !Number.isFinite(px + py + pz + qx + qy + qz + qw + vx + vy + vz + wx + wy + wz)
            ) {
              nanDetected = true;
            } else {
              const s = Math.hypot(vx, vy, vz);
              if (s > maxSpeed) maxSpeed = s;
            }
          }
        }
      }
      const updatedBase = this.getStats();
      let reportedVtOv = d.vtOverflow;
      let reportedEeOv = d.eeOverflow;
      let vtCap = d.vtCapacity;
      let eeCap = d.eeCapacity;

      if (d.vtOverflow > 0 || d.eeOverflow > 0) {
        const consumed = this.consumeOverflowIncident(
          stepToken,
          d.vtOverflow,
          d.eeOverflow,
          d.vtCapacity,
          d.eeCapacity,
          nanDetected,
        );
        if (consumed) {
          vtCap = this.contact.vtPairCapacity;
          eeCap = this.contact.eePairCapacity;
        } else {
          // Incident for this step was already consumed (e.g., by background poll or an earlier readDiagnostics call)
          reportedVtOv = 0;
          reportedEeOv = 0;
          vtCap = this.contact.vtPairCapacity;
          eeCap = this.contact.eePairCapacity;
        }
      }
      if (nanDetected) {
        this.emitNanOnce();
      }
      return {
        ...updatedBase,
        ...d,
        activeRigidContacts,
        rigidContactOverflow: reportedRigidOv,
        rigidContactCapacity,
        maxSpeed,
        nanDetected,
        vtOverflow: reportedVtOv,
        eeOverflow: reportedEeOv,
        vtCapacity: vtCap,
        eeCapacity: eeCap,
        contactOverflowCount: this._contactOverflowCount,
      };
    }

    // CPU reference diagnostics
    let maxSpeed = 0;
    let nanDetected = false;
    let invertedTetCount = 0;
    if (this.cpuState) {
      for (let i = 0; i < this.cpuState.numVertices; i++) {
        const px = this.cpuState.positions[i * 3];
        const py = this.cpuState.positions[i * 3 + 1];
        const pz = this.cpuState.positions[i * 3 + 2];
        const vx = this.cpuState.velocities[i * 3];
        const vy = this.cpuState.velocities[i * 3 + 1];
        const vz = this.cpuState.velocities[i * 3 + 2];
        if (!Number.isFinite(px + py + pz + vx + vy + vz)) {
          nanDetected = true;
        } else {
          const s = Math.hypot(vx, vy, vz);
          if (s > maxSpeed) maxSpeed = s;
        }
      }
      const nTets = this.cpuState.tets.length / 4;
      const p = this.cpuState.positions;
      for (let t = 0; t < nTets; t++) {
        const i0 = this.cpuState.tets[t * 4], i1 = this.cpuState.tets[t * 4 + 1], i2 = this.cpuState.tets[t * 4 + 2], i3 = this.cpuState.tets[t * 4 + 3];
        const e0x = p[i1 * 3] - p[i0 * 3], e0y = p[i1 * 3 + 1] - p[i0 * 3 + 1], e0z = p[i1 * 3 + 2] - p[i0 * 3 + 2];
        const e1x = p[i2 * 3] - p[i0 * 3], e1y = p[i2 * 3 + 1] - p[i0 * 3 + 1], e1z = p[i2 * 3 + 2] - p[i0 * 3 + 2];
        const e2x = p[i3 * 3] - p[i0 * 3], e2y = p[i3 * 3 + 1] - p[i0 * 3 + 1], e2z = p[i3 * 3 + 2] - p[i0 * 3 + 2];
        const det = e0x * (e1y * e2z - e1z * e2y) + e0y * (e1z * e2x - e1x * e2z) + e0z * (e1x * e2y - e1y * e2x);
        if (det <= 0) invertedTetCount++;
      }
    }
    if (this.cpuRigidScene) {
      const rs = this.cpuRigidScene;
      for (let b = 0; b < rs.numBodies; b++) {
        const i3 = b * 3;
        const i4 = b * 4;
        const px = rs.bodyPos[i3], py = rs.bodyPos[i3 + 1], pz = rs.bodyPos[i3 + 2];
        const qx = rs.bodyRot[i4], qy = rs.bodyRot[i4 + 1], qz = rs.bodyRot[i4 + 2], qw = rs.bodyRot[i4 + 3];
        const vx = rs.bodyLinVel[i3], vy = rs.bodyLinVel[i3 + 1], vz = rs.bodyLinVel[i3 + 2];
        const wx = rs.bodyAngVel[i3], wy = rs.bodyAngVel[i3 + 1], wz = rs.bodyAngVel[i3 + 2];
        if (!Number.isFinite(px + py + pz + qx + qy + qz + qw + vx + vy + vz + wx + wy + wz)) {
          nanDetected = true;
        } else {
          const s = Math.hypot(vx, vy, vz);
          if (s > maxSpeed) maxSpeed = s;
        }
      }
    }
    if (nanDetected) {
      this.emitNanOnce();
    }
      return {
      ...base,
      activeVtPairs: 0,
      activeEePairs: 0,
      vtOverflow: 0,
      eeOverflow: 0,
      vtCapacity: 0,
      eeCapacity: 0,
      colliderCullOverflow: 0,
      activeRigidContacts: this.cpuRigidScene ? this.cpuRigidScene.activeContacts.length : 0,
      rigidContactOverflow: 0,
      rigidContactCapacity: this.cpuRigidScene ? this.cpuRigidScene.activeContacts.length : 0,
      invertedTetCount,
      maxSpeed,
      groupGradRms: this.lastCpuGradRms,
      groupLogScale: this.lastCpuLogScale,
      nanDetected,
    };
  }

  dispose(): void {
    if (this._isDisposed) return;
    this._isDisposed = true;
    for (const b of this.bodies) b.disposed = true;
    for (const rb of this.rigidBodies) rb.disposed = true;
    for (const j of this.joints) j.disposed = true;
    for (const a of this.attachments) a.disposed = true;
    this.bodies = [];
    this.rigidBodies = [];
    this.joints = [];
    this.attachments = [];
    this.analyticColliders = [];
    this.triMeshColliders.clear();
    this.tmInterpScratch.clear();
    this.springs = [];
    this.movedSpringCount = 0;
    this.stitches = [];
    this.clearPendingPatches();
    this.cpuState = null;
    this.cpuRigidScene = null;
    this.gpu?.dispose();
    if (this.ownsDevice && this.device) {
      this.device.destroy();
    }
  }
}

/**
 * Create a new NeDO deformable physics simulation World.
 *
 * Defaults to WebGPU backend with the bundled pretrained `2026-12-05` NeDO weights.
 * Pass `device` to share an existing Three.js or custom WebGPU `GPUDevice` (never destroyed on dispose).
 */
export async function createWorld(options: WorldOptions = {}): Promise<World> {
  const backend = options.backend ?? 'webgpu';
  const requestedPrec = options.precision ?? 'fp32';

  let device: GPUDevice | null = null;
  let ownsDevice = false;
  let effectivePrecision: 'fp32' | 'f16' = 'fp32';

  if (backend === 'webgpu') {
    if (options.device) {
      device = options.device;
      ownsDevice = false;
      const hasF16 = device.features.has('shader-f16');
      if (requestedPrec === 'f16' && !hasF16) {
        throw new ConfigValidationError(
          'precision: "f16" requested, but the provided GPUDevice does not have the "shader-f16" feature enabled.',
        );
      }
      effectivePrecision = (requestedPrec === 'f16' || (requestedPrec === 'auto' && hasF16)) ? 'f16' : 'fp32';
    } else {
      const wantF16 = requestedPrec === 'f16' || requestedPrec === 'auto';
      const acquired = await requestInternalWebGPUDevice(wantF16);
      device = acquired.device;
      ownsDevice = true;
      if (requestedPrec === 'f16' && !acquired.supportsF16) {
        device.destroy();
        throw new ConfigValidationError(
          'precision: "f16" requested, but this WebGPU adapter does not support "shader-f16".',
        );
      }
      effectivePrecision = (requestedPrec === 'f16' || (requestedPrec === 'auto' && acquired.supportsF16)) ? 'f16' : 'fp32';
    }
  }

  let gpu: GpuSolverBackend | null = null;
  try {
    const weights = options.weights
      ? await resolveWeights(options.weights)
      : await loadDefaultWeights(effectivePrecision === 'f16' ? 'fp16' : 'fp32');
    if (weights.modelKind !== 'deformable-v1') {
      throw new ConfigValidationError(
        `options.weights must be a 'deformable-v1' checkpoint (113,574 params; got modelKind='${weights.modelKind}').`,
      );
    }

    let rigidWeights: ParsedNedoWeights | null = null;
    if (options.rigid) {
      const rOpt = typeof options.rigid === 'object' ? options.rigid : {};
      rigidWeights = rOpt.weights
        ? await resolveWeights(rOpt.weights)
        : await loadRigidWeights(effectivePrecision === 'f16' ? 'fp16' : 'fp32');
      if (rigidWeights.modelKind !== 'rigid') {
        throw new ConfigValidationError(
          `rigid.weights must be a NEDW v2 'rigid' checkpoint (got modelKind='${rigidWeights.modelKind}').`,
        );
      }
    }

    const preloadGroups =
      options.preloadPipelines === 'all'
        ? 'all'
        : options.preloadPipelines
          ? options.preloadPipelines
          : options.rigid
            ? (['rigid'] as PipelineGroupName[])
            : undefined;

    gpu =
      backend === 'webgpu' && device
        ? await GpuSolverBackend.create(device, weights, effectivePrecision, preloadGroups)
        : null;

    if (gpu && rigidWeights) {
      gpu.initRigidPipeline(rigidWeights);
    }

    return new NedoWorld(device, ownsDevice, backend, effectivePrecision, weights, options, gpu, rigidWeights);
  } catch (err) {
    gpu?.dispose();
    if (ownsDevice && device) {
      device.destroy();
    }
    throw err;
  }
}

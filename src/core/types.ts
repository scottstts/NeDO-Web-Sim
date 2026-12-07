/**
 * Public types, physical presets, and structured error classes for `nedo-web-sim`.
 *
 * All physical quantities use SI units in a right-handed Cartesian coordinate system:
 * - Length: meters (m)
 * - Time: seconds (s)
 * - Mass: kilograms (kg)
 * - Force: Newtons (N)
 * - Impulse: Newton-seconds (N·s)
 * - Stress / Young's modulus: Pascals (Pa = N/m²)
 */

export type Vec3Tuple = readonly [number, number, number];
export type QuatTuple = readonly [number, number, number, number]; // [x, y, z, w]

// ── Structured Error Hierarchy ──────────────────────────────────────────────

export class NedoError extends Error {
  readonly code: string;

  constructor(code: string, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'NedoError';
    this.code = code;
  }
}

export class WebGPUUnavailableError extends NedoError {
  constructor(message = 'WebGPU is unavailable in this environment. Provide a GPUDevice or use backend: "cpu-ref" for small test meshes.') {
    super('WEBGPU_UNAVAILABLE', message);
    this.name = 'WebGPUUnavailableError';
  }
}

export class DeviceLostError extends NedoError {
  readonly reason: string;

  constructor(reason: string, message: string) {
    super('DEVICE_LOST', message);
    this.name = 'DeviceLostError';
    this.reason = reason;
  }
}

export class ConfigValidationError extends NedoError {
  constructor(message: string) {
    super('INVALID_CONFIG', message);
    this.name = 'ConfigValidationError';
  }
}

export class WeightsFormatError extends NedoError {
  constructor(message: string) {
    super('INVALID_WEIGHTS', message);
    this.name = 'WeightsFormatError';
  }
}

export interface MeshValidationIssue {
  readonly kind:
    | 'non_finite'
    | 'index_out_of_bounds'
    | 'degenerate_triangle'
    | 'non_manifold_edge'
    | 'inverted_tetrahedron'
    | 'degenerate_tetrahedron'
    | 'unreferenced_vertex'
    | 'duplicate_vertex_index';
  readonly elementIndex: number;
  readonly message: string;
}

export class MeshValidationError extends NedoError {
  readonly issues: readonly MeshValidationIssue[];

  constructor(message: string, issues: readonly MeshValidationIssue[]) {
    super('INVALID_MESH', message);
    this.name = 'MeshValidationError';
    this.issues = issues;
  }
}

// ── Materials & Presets ─────────────────────────────────────────────────────

/** Physical material properties for cloth/shell bodies (SI units). */
export interface ClothMaterial {
  /** Areal mass density in kg/m² (e.g. 0.15 silk, 0.25 cotton, 0.45 denim). */
  density: number;
  /** Thickness-integrated membrane shear/stretch stiffness in N/m (e.g. 10–40). */
  triKe: number;
  /** Thickness-integrated membrane area-preservation stiffness in N/m (e.g. 20–80). */
  triKa: number;
  /** Dihedral bending stiffness in N·m (E = 0.5 * edgeKe * L0 * theta²; e.g. 1e-4 to 5e-3). */
  edgeKe: number;
  /** Coulomb friction coefficient against colliders (dimensionless, >= 0). */
  friction: number;
  /** Coulomb friction coefficient for cloth self/inter-layer contact (defaults to `friction`). */
  clothFriction?: number;
  /** Velocity damping rate in 1/s (v *= exp(-dampingRate * dt)). Default: 0. */
  dampingRate?: number;
}

/** Physical material properties for volumetric tetrahedral soft bodies (SI units). */
export interface SoftBodyMaterial {
  /** Volumetric mass density in kg/m³ (e.g. 1000 for jelly/water, 1100 for rubber). */
  density: number;
  /** Young's modulus in Pascals (Pa) (e.g. 30_000 jelly, 100_000 rubber, 300_000 stiff). */
  youngModulus: number;
  /** Poisson's ratio in (-1, 0.499) (e.g. 0.4–0.45 for near-incompressible jelly). */
  poissonRatio: number;
  /** Coulomb friction coefficient against colliders (dimensionless, >= 0). */
  friction: number;
  /** Coulomb friction coefficient for self/inter-body contact (defaults to `friction`). */
  clothFriction?: number;
  /** Whether to apply Stable Neo-Hookean Lamé shift (λ_snh = λ + μ). Default: true. */
  lameShift?: boolean;
  /** Velocity damping rate in 1/s (v *= exp(-dampingRate * dt)). Default: 0. */
  dampingRate?: number;
}

export const ClothPresets = {
  silk: {
    density: 0.12,
    triKe: 8.0,
    triKa: 16.0,
    edgeKe: 2e-4,
    friction: 0.35,
    clothFriction: 0.3,
    dampingRate: 0.2,
  },
  cotton: {
    density: 0.2,
    triKe: 10.0,
    triKa: 20.0,
    edgeKe: 1e-3,
    friction: 0.6,
    clothFriction: 0.6,
    dampingRate: 0.2,
  },
  denim: {
    density: 0.4,
    triKe: 25.0,
    triKa: 50.0,
    edgeKe: 3e-3,
    friction: 0.75,
    clothFriction: 0.8,
    dampingRate: 0.4,
  },
  canvas: {
    density: 0.5,
    triKe: 40.0,
    triKa: 80.0,
    edgeKe: 5e-3,
    friction: 0.7,
    clothFriction: 0.7,
    dampingRate: 0.5,
  },
} as const satisfies Record<string, ClothMaterial>;

export const SoftBodyPresets = {
  jelly: {
    density: 1000.0,
    youngModulus: 30_000.0,
    poissonRatio: 0.44,
    friction: 0.5,
    clothFriction: 0.5,
    lameShift: true,
    dampingRate: 0.5,
  },
  rubber: {
    density: 1100.0,
    youngModulus: 100_000.0,
    poissonRatio: 0.4,
    friction: 0.6,
    clothFriction: 0.6,
    lameShift: true,
    dampingRate: 0.3,
  },
  foam: {
    density: 250.0,
    youngModulus: 15_000.0,
    poissonRatio: 0.25,
    friction: 0.8,
    clothFriction: 0.8,
    lameShift: true,
    dampingRate: 1.5,
  },
  firmGel: {
    density: 1050.0,
    youngModulus: 300_000.0,
    poissonRatio: 0.42,
    friction: 0.6,
    clothFriction: 0.6,
    lameShift: true,
    dampingRate: 0.4,
  },
} as const satisfies Record<string, SoftBodyMaterial>;

// ── World, Body, Collider & Constraint Descriptors ──────────────────────────

export interface ContactOptions {
  /** Enable Divide-and-Truncate (DAT) penetration-safe projection. Default: true. */
  dat?: boolean;
  /** DAT truncation safety factor in (0, 1). Default: 0.85. */
  datGamma?: number;
  /** Enable deformable self-contact and inter-body VT/EE contact. Default: true. */
  selfContact?: boolean;
  /** Spatial hash candidate detection radius in meters. Default: 0.01. */
  queryRadius?: number;
  /** Deformable contact barrier thickness in meters. Default: 0.002. */
  clothContactRadius?: number;
  /** Deformable contact barrier stiffness. Default: 1000. */
  clothContactStiffness?: number;
  /** Collider contact barrier thickness in meters. Default: 0.002. */
  bodyContactRadius?: number;
  /** Collider contact barrier stiffness. Default: 1000. */
  bodyContactStiffness?: number;
  /** Smoothed Coulomb friction velocity threshold in m/s. Default: 0.01. */
  frictionEps?: number;
  /** Edge-edge closest-point degeneracy epsilon. Default: 1e-5. */
  edgeEps?: number;
  /** Topological exclusion ring radius (default 2: excludes 2-ring neighborhood). */
  filterRings?: number;
  /** Initial VT pair buffer capacity (auto-grows on overflow). Default: 65536. */
  vtPairCapacity?: number;
  /** Initial EE pair buffer capacity (auto-grows on overflow). Default: 131072. */
  eePairCapacity?: number;
}

export interface WorldOptions {
  /** Optional caller-owned WebGPU device. Caller retains destruction ownership. */
  device?: GPUDevice;
  /** Execution backend. Default: 'webgpu'. Use 'cpu-ref' for small deterministic tests. */
  backend?: 'webgpu' | 'cpu-ref';
  /** GNN compute precision. 'fp32' (default) is universal; 'f16' / 'auto' uses shader-f16 when supported. */
  precision?: 'fp32' | 'f16' | 'auto';
  /** Custom .nedw weights binary, URL, or Uint8Array. Defaults to bundled 2026-12-05 checkpoint. */
  weights?: ArrayBuffer | Uint8Array | string | URL;
  /** Gravity vector in m/s². Default: [0, -9.81, 0]. */
  gravity?: Vec3Tuple;
  /** Fixed implicit Euler substep in seconds. Default: 1 / 300. */
  fixedDt?: number;
  /** Maximum physics substeps executed per advance(frameDt) call. Default: 6. */
  maxSubsteps?: number;
  /** Overload behavior when frameDt > maxSubsteps * fixedDt. Default: 'drop'. */
  overloadPolicy?: 'drop' | 'slowdown';
  /** Number of NeDO optimizer iterations per substep (1..60). Default: 5. */
  solverIterations?: number;
  /** Initial guess mode per substep. Default: 'adaptive' (VBD adaptive gravity init). */
  initialization?: 'adaptive' | 'inertial' | 'gravity';
  /** Contact and DAT parameters. */
  contact?: ContactOptions;
}

export interface ClothDescriptor {
  /** Packed rest vertex positions [x0, y0, z0, ...] in meters. */
  positions: Float32Array;
  /** Triangle vertex indices [i0, j0, k0, ...]. */
  triangles: Uint32Array | Uint16Array;
  /** Optional initial positions (defaults to `positions`). */
  initialPositions?: Float32Array;
  /** Optional initial velocities [vx0, vy0, vz0, ...] in m/s. */
  initialVelocities?: Float32Array;
  /** Material parameters (defaults to ClothPresets.cotton). */
  material?: Partial<ClothMaterial>;
  /** Optional pinned vertex indices. */
  pinnedVertices?: Uint32Array | number[];
  /** Optional shared solver group ID (for multi-layer outfits sharing RMS/scale). */
  solverGroup?: number;
  /** Optional non-zero rest dihedral angles; false (default) assumes flat rest angle 0. */
  preserveRestCurvature?: boolean;
  /** Optional label for diagnostics. */
  label?: string;
}

export interface SoftBodyDescriptor {
  /** Packed rest vertex positions [x0, y0, z0, ...] in meters. */
  positions: Float32Array;
  /** Tetrahedral vertex indices [i0, j0, k0, l0, ...]. */
  tetrahedra: Uint32Array;
  /** Optional initial positions (defaults to `positions`). */
  initialPositions?: Float32Array;
  /** Optional initial velocities [vx0, vy0, vz0, ...] in m/s. */
  initialVelocities?: Float32Array;
  /** Material parameters (defaults to SoftBodyPresets.rubber). */
  material?: Partial<SoftBodyMaterial>;
  /** Optional per-tetrahedron density override (kg/m³, length = tetCount). */
  tetDensity?: Float32Array;
  /** Optional per-tetrahedron stiffness multiplier (dimensionless, length = tetCount). */
  tetStiffnessScale?: Float32Array;
  /** Optional pinned vertex indices. */
  pinnedVertices?: Uint32Array | number[];
  /** Optional shared solver group ID. */
  solverGroup?: number;
  /** Automatically fix inverted rest tetrahedra by swapping vertices (1, 2). Default: false. */
  fixInvertedRestTets?: boolean;
  /** Exclude rest-state surface pairs closer than this distance (m) from self-contact. Default: 0. */
  restExclusionRadius?: number;
  /** Optional label for diagnostics. */
  label?: string;
}

export type ColliderDescriptor =
  | {
      type: 'plane';
      normal: Vec3Tuple;
      offset: number;
      friction?: number;
      label?: string;
    }
  | {
      type: 'sphere';
      center: Vec3Tuple;
      radius: number;
      friction?: number;
      label?: string;
    }
  | {
      type: 'capsule';
      a: Vec3Tuple;
      b: Vec3Tuple;
      radius: number;
      friction?: number;
      label?: string;
    }
  | {
      type: 'box';
      center: Vec3Tuple;
      halfExtents: Vec3Tuple;
      rotation?: QuatTuple;
      friction?: number;
      label?: string;
    }
  | {
      type: 'trimesh';
      positions: Float32Array;
      indices: Uint32Array | Uint16Array;
      friction?: number;
      /** Max query distance in meters for BVH pruning. Default: 0.05. */
      maxQueryDist?: number;
      /** Optional initial world translation. */
      position?: Vec3Tuple;
      /** Optional initial world rotation quaternion [x, y, z, w]. */
      rotation?: QuatTuple;
      label?: string;
    };

export interface SpringDescriptor {
  body: DeformableBody;
  vertexIndex: number;
  target: Vec3Tuple;
  /** Spring stiffness in N/m (E = 0.5 * stiffness * ||x - target||²). Default: 500. */
  stiffness?: number;
}

export interface StitchDescriptor {
  bodyA: DeformableBody;
  vertexA: number;
  bodyB: DeformableBody;
  edgeVertexB0: number;
  edgeVertexB1: number;
  /** Interpolation ratio along edge (B0 -> B1) in [0, 1]. Default: 0 (vertex-to-vertex). */
  ratio?: number;
  /** Stitch stiffness in N/m. Default: 1000. */
  stiffness?: number;
}

// ── Runtime Handles & Diagnostics ───────────────────────────────────────────

export interface GPUBufferViewSlice {
  readonly buffer: GPUBuffer;
  readonly byteOffset: number;
  readonly byteLength: number;
  /** Stride in bytes per vertex (12 for packed float32x3, 16 for vec4<f32>). */
  readonly stride: number;
  readonly vertexCount: number;
}

export interface GrabHandle {
  readonly id: number;
  setTarget(target: Vec3Tuple): void;
  setStiffness(stiffness: number): void;
  release(): void;
}

export interface SpringHandle {
  readonly id: number;
  setTarget(target: Vec3Tuple): void;
  setStiffness(stiffness: number): void;
  dispose(): void;
}

export interface StitchHandle {
  readonly id: number;
  setStiffness(stiffness: number): void;
  dispose(): void;
}

export interface Collider {
  readonly id: number;
  readonly type: ColliderDescriptor['type'];
  readonly label?: string;
  /** Updates collider pose for the next substep (linear & angular motion drive friction and DAT). */
  setTransform(position: Vec3Tuple, rotation?: QuatTuple): void;
  /** For `trimesh` colliders: uploads deformed vertex positions and triggers GPU BVH refit. */
  updateMeshPositions?(positions: Float32Array): void;
  setFriction(friction: number): void;
  setEnabled(enabled: boolean): void;
}

export interface DeformableBody {
  readonly id: number;
  readonly kind: 'cloth' | 'softbody';
  readonly label?: string;
  readonly vertexCount: number;
  readonly solverGroup: number;
  readonly isDisposed: boolean;

  pinVertex(vertexIndex: number, target?: Vec3Tuple): void;
  unpinVertex(vertexIndex: number): void;
  setPinTargets(indices: Uint32Array | number[], targets: Float32Array): void;

  /** Applies force in Newtons (N) for the upcoming step(s). Omit vertexIndex to distribute by mass. */
  applyForce(force: Vec3Tuple, vertexIndex?: number): void;
  /** Applies instantaneous impulse in N·s (Δv = J / m). Omit vertexIndex to apply uniformly. */
  applyImpulse(impulse: Vec3Tuple, vertexIndex?: number): void;
  /** Clears accumulated external forces on this body. */
  clearForces(): void;

  /** Creates a soft spring grab handle at a vertex for interactive dragging. */
  grab(vertexIndex: number, target: Vec3Tuple, stiffness?: number): GrabHandle;

  /** Packed float32x3 GPU position buffer slice (valid until topology rebuild or dispose). */
  getPositionBufferView(): GPUBufferViewSlice;
  /** Packed float32x3 GPU smooth normal buffer slice (valid until topology rebuild or dispose). */
  getNormalBufferView(): GPUBufferViewSlice;
  /** Async CPU snapshot of vertex positions (reuses staging buffer; optional `out` for zero-alloc). */
  readPositions(out?: Float32Array): Promise<Float32Array>;
  /** Async CPU snapshot of vertex velocities (m/s). */
  readVelocities(out?: Float32Array): Promise<Float32Array>;

  /** Resets body positions, velocities, and NeDO optimizer history. */
  reset(positions?: Float32Array, velocities?: Float32Array): void;
}

export interface ClothBody extends DeformableBody {
  readonly kind: 'cloth';
  readonly triangleCount: number;
  readonly material: Readonly<ClothMaterial>;
  setMaterial(patch: Partial<ClothMaterial>): void;
}

export interface SoftBody extends DeformableBody {
  readonly kind: 'softbody';
  readonly tetCount: number;
  readonly surfaceTriangleCount: number;
  readonly material: Readonly<SoftBodyMaterial>;
  setMaterial(patch: Partial<SoftBodyMaterial>): void;
}

export interface WorldStats {
  readonly backend: 'webgpu' | 'cpu-ref';
  readonly precision: 'fp32' | 'f16';
  readonly simTime: number;
  readonly stepCount: number;
  readonly bodyCount: number;
  readonly colliderCount: number;
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly tetCount: number;
  readonly solverIterations: number;
  readonly lastSubstepCount: number;
  readonly lastEncodeMs: number;
  readonly contactOverflowCount: number;
  readonly isDisposed: boolean;
}

export interface WorldDiagnostics extends WorldStats {
  readonly activeVtPairs: number;
  readonly activeEePairs: number;
  readonly vtOverflow: number;
  readonly eeOverflow: number;
  readonly vtCapacity: number;
  readonly eeCapacity: number;
  readonly invertedTetCount: number;
  readonly maxSpeed: number;
  readonly groupGradRms: number[];
  readonly groupLogScale: [number, number, number][];
  readonly nanDetected: boolean;
}

export interface WorldEvents {
  contactOverflow: { vtOverflow: number; eeOverflow: number; newVtCapacity: number; newEeCapacity: number };
  deviceLost: { reason: string; message: string };
  nanDetected: { stepCount: number; simTime: number };
  topologyRebuilt: { vertexCount: number; triangleCount: number; tetCount: number };
}

export interface CapabilityReport {
  readonly webgpu: boolean;
  readonly shaderF16: boolean;
  readonly maxStorageBuffersPerShaderStage: number;
  readonly maxBufferSize: number;
  readonly maxComputeWorkgroupStorageSize: number;
  readonly adapterInfo?: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
  };
}

export interface World {
  readonly device: GPUDevice | null;
  readonly backend: 'webgpu' | 'cpu-ref';
  readonly precision: 'fp32' | 'f16';
  readonly simTime: number;
  readonly stepCount: number;
  readonly fixedDt: number;
  readonly isDisposed: boolean;

  addCloth(desc: ClothDescriptor): ClothBody;
  addSoftBody(desc: SoftBodyDescriptor): SoftBody;
  addCollider(desc: ColliderDescriptor): Collider;
  addSpring(desc: SpringDescriptor): SpringHandle;
  addStitch(desc: StitchDescriptor): StitchHandle;

  removeBody(body: DeformableBody): void;
  removeCollider(collider: Collider): void;

  /** Advances physics via fixed-step accumulator; encodes & submits 1 GPU command buffer. Returns substeps run. */
  advance(frameDt: number): number;
  /** Runs exactly `count` fixed substeps synchronously onto the GPU queue (or CPU reference). */
  step(count?: number): void;
  /**
   * Bare WebGPU hook: encodes `count` substeps into caller's GPUCommandEncoder without submitting.
   * Per-step uniforms, collider poses, constraints, forces, and vertex patches are snapshotted in
   * command order so multiple `encodeStep()` calls on the same encoder preserve distinct settings.
   * Note: `simTime` and `stepCount` advance immediately when encoded (even if the caller later discards the encoder).
   */
  encodeStep(encoder: GPUCommandEncoder, count?: number): void;

  setGravity(gravity: Vec3Tuple): void;
  setSolverIterations(iterations: number): void;

  /**
   * Manually resize GPU VT and EE contact pair capacities (clamped to adapter storage-buffer limits).
   * Returns the effective new capacities. Triggers a fresh spatial-hash snapshot on the next step.
   */
  growContactCapacities(vtCapacity: number, eeCapacity: number): { vtCapacity: number; eeCapacity: number };

  /** Synchronous non-blocking telemetry snapshot. */
  getStats(): WorldStats;
  /**
   * Async GPU readback of full solver/contact diagnostics.
   * Consumes any unacknowledged overflow incident once (idempotent across repeated reads without stepping).
   */
  readDiagnostics(): Promise<WorldDiagnostics>;

  on<K extends keyof WorldEvents>(event: K, listener: (payload: WorldEvents[K]) => void): () => void;
  dispose(): void;
}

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
    | 'duplicate_tetrahedron'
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

/**
 * Physical material properties for cloth/shell bodies (SI units).
 *
 * Safe real-time envelopes:
 * - `density`: `0.08–0.55 kg/m²` (NOT g/m² — e.g. 120 g/m² silk = `0.12`)
 * - `triKe`: `5–50 N/m` (thickness-integrated stiffness, NOT Pascals)
 * - `triKa`: `10–100 N/m` (typically `2 × triKe`)
 * - `edgeKe`: `1e-4–3e-3 N·m` (values `>= 0.1` are ~100× too rigid for cloth)
 * - `dampingRate`: `0.1–1.0 1/s`
 * - `strainDamping`: `0.0005–0.005 s`
 */
export interface ClothMaterial {
  /** Areal mass density in kg/m² (NOT g/m²; e.g. 0.12 silk, 0.20 cotton, 0.40 denim). */
  density: number;
  /** Thickness-integrated membrane shear/stretch stiffness in N/m (NOT Pa; safe range ~5–50). */
  triKe: number;
  /** Thickness-integrated membrane area-preservation stiffness in N/m (typically ~2× `triKe`, safe range ~10–100). */
  triKa: number;
  /**
   * Dihedral bending stiffness in N·m (J/m), matching NeDO's E = 0.5 * edgeKe * L0 * theta².
   * Safe range: `1e-4` (silk) to `3e-3` (canvas) for 15–25 mm meshes. Avoid values `>= 0.1`.
   */
  edgeKe: number;
  /** Coulomb friction coefficient against colliders (dimensionless, >= 0; e.g. 0.20–0.75). */
  friction: number;
  /** Coulomb friction coefficient for cloth self/inter-layer contact (defaults to `friction`). */
  clothFriction?: number;
  /** Global viscous velocity damping rate in 1/s (`v *= exp(-dampingRate * dt)`). Typical: `0.1–1.0`. Default: 0. */
  dampingRate?: number;
  /**
   * Rotation-invariant internal Rayleigh strain-rate damping in seconds.
   * Calms high-frequency flutter without dragging large swings. Typical: `0.0005–0.005 s`. Default: 0.
   */
  strainDamping?: number;
  /** Optional per-body collider contact barrier radius in meters (`0.002` tabletop, `0.008–0.010` characters; 0/omitted uses world `bodyContactRadius`). */
  contactRadius?: number;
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
  /** Rotation-invariant internal Rayleigh strain-rate damping in seconds (damps wobble/ringing without air drag). Default: 0. */
  strainDamping?: number;
  /** Optional per-body collider contact barrier radius in meters (0 or omitted uses world `bodyContactRadius`). */
  contactRadius?: number;
}

export const ClothPresets = {
  silk: {
    density: 0.12,
    triKe: 8.0,
    triKa: 16.0,
    edgeKe: 1e-4,
    friction: 0.35,
    clothFriction: 0.3,
    dampingRate: 0.2,
  },
  cotton: {
    density: 0.2,
    triKe: 10.0,
    triKa: 20.0,
    edgeKe: 3e-4,
    friction: 0.6,
    clothFriction: 0.6,
    dampingRate: 0.2,
  },
  denim: {
    density: 0.4,
    triKe: 25.0,
    triKa: 50.0,
    edgeKe: 1.5e-3,
    friction: 0.75,
    clothFriction: 0.8,
    dampingRate: 0.4,
  },
  canvas: {
    density: 0.5,
    triKe: 40.0,
    triKa: 80.0,
    edgeKe: 3e-3,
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
  /**
   * Enable cubic Bézier tetrahedral inversion guard in DAT + soft C¹ Jacobian barrier for soft bodies.
   * Prevents element inversion under violent pulls and high Poisson ratios (`ν > 0.48`). Default: true.
   */
  tetInversionGuard?: boolean;
  /** Minimum protected Jacobian ratio `J = det(F)` for `tetInversionGuard` in (0, 0.5). Default: 0.05. */
  tetMinJacobian?: number;
  /** Enable deformable self-contact and inter-body VT/EE contact. Default: true. */
  selfContact?: boolean;
  /**
   * Broadphase spatial-hash refresh cadence when `selfContact` is enabled:
   * - `'dat-exact'` (default — **always recommended for cloth & multi-layer fabrics**):
   *   keeps DAT's displacement-sphere budget active and triggers GPU-indirect mid-substep
   *   spatial-hash refreshes for penetration-safe fast/multi-layer motion.
   * - `'substep'` (**soft bodies / slow scenes only**): 1 spatial-hash rebuild per substep with
   *   `budgetR = 0` (lower dispatch overhead on compact convex soft bodies with `selfContact: false`,
   *   but does not refresh mid-substep during fast cloth motion).
   */
  refreshMode?: 'dat-exact' | 'substep';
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
  /**
   * Evaluate surface-triangle / edge analytic SDF contacts and DAT truncation against
   * non-plane analytic colliders in addition to vertex contacts across both `'webgpu'` and
   * `'cpu-ref'` backends (`< 1e-4` parity):
   * - `capsule` and `sphere`: exact analytic triangle–segment and triangle–point closest-point
   *   contact & DAT truncation (with smooth C¹ vertex-collar weighting and pinned-vertex DAT
   *   exemption), preventing thin rods, bars, pegs, and small spheres from skewering coarse triangles.
   * - `box` and `cylinder`: 4-point face sampling (3 edge midpoints + triangle centroid) engaged
   *   only when an edge/corner/rim pokes deeper into a triangle than its vertices; sub-edge-sized
   *   `box`/`cylinder` colliders can still pass between sample points (use `capsule`/`sphere` or
   *   finer surface tessellation for very thin obstacles).
   * - `plane`: skipped automatically (convexity guarantees vertex optimality).
   * Default: `false` (upstream vertex-only parity baseline).
   */
  analyticSurfaceContact?: boolean;
  /** Smoothed Coulomb friction velocity threshold in m/s. Default: 0.01. */
  frictionEps?: number;
  /** Edge-edge closest-point degeneracy epsilon. Default: 1e-5. */
  edgeEps?: number;
  /**
   * Topological contact exclusion ring radius.
   * Default: `1` (excludes only pairs that share a vertex, giving full DAT anti-penetration
   * protection across sharp folds and welded seams). Increase to `2` only for ultra-dense meshes
   * whose triangle altitude is smaller than `clothContactRadius`.
   */
  filterRings?: number;
  /**
   * Optional rest-proximity exclusion radius in meters (matches upstream `SolverConfig.rest_exclusion_radius`).
   * Pairs that already start closer than this distance in the rest mesh are excluded from self-contact
   * so tight seams or acute corners never fight the mesh's own rest geometry. Default: 0 (disabled).
   */
  restExclusionRadius?: number;
  /** Initial VT pair buffer capacity (auto-grows on overflow). Default: 65536. */
  vtPairCapacity?: number;
  /** Initial EE pair buffer capacity (auto-grows on overflow). Default: 131072. */
  eePairCapacity?: number;
}

export type PipelineGroupName =
  | 'cloth'
  | 'tet'
  | 'selfContact'
  | 'trimesh'
  | 'skinning'
  | 'telemetry'
  | 'analyticSurface'
  | 'rigid';

/**
 * Configuration for opt-in `NeDORigid` rigid-body, articulation, and two-way coupling support (Newton Neural PR #8).
 * Pass `rigid: true` or a `RigidOptions` object to `createWorld()` to lazy-load `NeDORigid` weights.
 */
export interface RigidOptions {
  /** Optional custom `.nedw` v2 rigid weights binary, URL, or Uint8Array. Defaults to bundled `nedo-rigid-pr8`. */
  weights?: ArrayBuffer | Uint8Array | string | URL;
  /** Number of `NeDORigid` optimizer iterations per substep (1..60). Default: 10 (matches PR #8). */
  iterations?: number;
  /**
   * Normalisation group for rigid step scales (`linear` & `angular`):
   * - `'world'` (default): all rigid bodies share one pair of step scales (matches packaged checkpoint training).
   * - `'articulation'`: each articulation (connected component of joints) has its own pair of step scales.
   */
  scaleBy?: 'world' | 'articulation';
  /**
   * What the first iteration of each substep sees of the previous substep's rigid history.
   * Default: `'carry'` (matches packaged checkpoint training).
   */
  historyAtStepStart?: 'carry' | 'clear' | 'keep_scale' | 'reset_scale';
  /** Default rigid contact penalty stiffness in N/m (plane, rigid–rigid, and analytic colliders). Default: 30_000. */
  contactStiffness?: number;
  /** Default rigid contact approach damping in N·s/m. Default: 0. */
  contactDamping?: number;
  /** Default rigid shape contact margin in meters. Default: 0.0025. */
  contactMargin?: number;
  /** Enable dynamic rigid–rigid and rigid–analytic collider contact manifolds. Default: true. */
  rigidContact?: boolean;
  /**
   * Speculative broadphase/narrowphase detection gap in meters added on top of shape contact margins.
   * Contacts within `margin0 + margin1 + contactDetectionMargin` at substep start are tracked across all
   * optimizer iterations of that substep. Default: 0.01.
   */
  contactDetectionMargin?: number;
  /** Initial GPU rigid contact record capacity (auto-grows 2× on overflow). Default: 4096. */
  contactCapacity?: number;
}

export interface SleepingOptions {
  /** Enable automatic sleep for settled bodies/groups (skips GPU compute when all groups are quiet). Default: false. */
  enabled: boolean;
  /** Maximum vertex speed in m/s below which a group counts as quiet. Default: 0.01. */
  speedThreshold?: number;
  /** Continuous quiet simulation time in seconds before entering sleep. Default: 0.5. */
  quietTime?: number;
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
  /**
   * Smoothly interpolate kinematic collider transforms (linear position lerp + hemisphere-consistent
   * quaternion slerp) and updated pinned vertex targets (`setPinTargets`) across the substeps of
   * each multi-substep `advance()` / `step()` batch inside a single command encoder.
   *
   * Recommended (`true`) for animated character rigs, spinning blades, and moving attachments driven
   * at render frame rate (e.g. 60 Hz) while physics runs at 240–300 Hz.
   * Default: `false` (applies full kinematic motion on substep 0 for legacy parity).
   */
  kinematicInterpolation?: boolean;
  /** Contact and DAT parameters. */
  contact?: ContactOptions;
  /** Optional automatic sleeping for settled scenes (default disabled). */
  sleeping?: SleepingOptions;
  /**
   * Enable opt-in `NeDORigid` rigid-body, articulation, rigid–rigid contact, and two-way rigid–deformable coupling support.
   * Pass `true` for defaults (bundled `nedo-rigid-pr8` weights, 10 rigid iterations/substep) or a `RigidOptions` object.
   */
  rigid?: boolean | RigidOptions;
  /**
   * Optional compute pipeline groups to pre-compile asynchronously during `createWorld()`.
   * By default only core pipelines compile upfront in parallel (`createComputePipelineAsync`),
   * and optional feature groups (`cloth`, `tet`, `selfContact`, `trimesh`, `skinning`, `telemetry`, `rigid`)
   * compile lazily on first use and are cached per `GPUDevice`. Pass `'all'` or a list to pre-warm.
   */
  preloadPipelines?: PipelineGroupName[] | 'all';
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
  /** Enable intra-body VT/EE self-contact on this body (inter-body contact remains active). Default: true. */
  selfContact?: boolean;
  /** 16-bit deformable collision group bitmask (`0..0xffff`). Default: `0xffff`. */
  collisionGroup?: number;
  /**
   * 16-bit deformable collision filter mask (`0..0xffff`). Collides with another deformable body
   * or collider only when `(a.collisionGroup & b.collisionMask) !== 0 && (b.collisionGroup & a.collisionMask) !== 0`.
   * Default: `0xffff`.
   */
  collisionMask?: number;
  /** Whether this body starts enabled for simulation and collisions. Default: true. */
  enabled?: boolean;
  /**
   * Whether to export packed float32x3 positions and atomic smooth vertex normals after each step.
   * Set `false` for headless bodies or bodies rendered exclusively via barycentric GPU skinning
   * (`readPositions()` still returns exact live positions). Default: true.
   */
  renderExport?: boolean;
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
  /** Enable intra-body VT/EE self-contact on this body (inter-body contact remains active). Default: true. */
  selfContact?: boolean;
  /** 16-bit deformable collision group bitmask (`0..0xffff`). Default: `0xffff`. */
  collisionGroup?: number;
  /**
   * 16-bit deformable collision filter mask (`0..0xffff`). Collides with another deformable body
   * or collider only when `(a.collisionGroup & b.collisionMask) !== 0 && (b.collisionGroup & a.collisionMask) !== 0`.
   * Default: `0xffff`.
   */
  collisionMask?: number;
  /** Whether this body starts enabled for simulation and collisions. Default: true. */
  enabled?: boolean;
  /**
   * Whether to export packed float32x3 positions and atomic smooth vertex normals after each step.
   * Set `false` for headless bodies or bodies rendered exclusively via barycentric GPU skinning
   * (`readPositions()` still returns exact live positions). Default: true.
   */
  renderExport?: boolean;
  /** Optional label for diagnostics. */
  label?: string;
}

export type ColliderDescriptor =
  | {
      type: 'plane';
      normal: Vec3Tuple;
      offset: number;
      friction?: number;
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
      label?: string;
    }
  | {
      type: 'sphere';
      center: Vec3Tuple;
      radius: number;
      friction?: number;
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
      label?: string;
    }
  | {
      type: 'capsule';
      a: Vec3Tuple;
      b: Vec3Tuple;
      radius: number;
      friction?: number;
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
      label?: string;
    }
  | {
      type: 'box';
      center: Vec3Tuple;
      halfExtents: Vec3Tuple;
      rotation?: QuatTuple;
      friction?: number;
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
      label?: string;
    }
  | {
      type: 'cylinder';
      center: Vec3Tuple;
      radius: number;
      halfHeight: number;
      rotation?: QuatTuple;
      friction?: number;
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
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
      /** 16-bit collision group bitmask (`0..0xffff`). Default: `0xffff`. */
      collisionGroup?: number;
      /** 16-bit collision filter mask (`0..0xffff`). Default: `0xffff`. */
      collisionMask?: number;
      label?: string;
    };

export interface SpringDescriptor {
  body: DeformableBody;
  /** Single vertex index anchor (omit if providing `vertices`). */
  vertexIndex?: number;
  /** Optional multi-vertex weighted anchor (up to 4 vertices, e.g. 3-node triangle or 4-node tet barycentric stencil). */
  vertices?: Uint32Array | number[];
  /** Optional weights matching `vertices` (automatically normalized to sum to 1). */
  weights?: Float32Array | number[];
  /** Optional Euclidean falloff radius in meters around `vertexIndex` to distribute grab load across nearby nodes. */
  radius?: number;
  target: Vec3Tuple;
  /** Spring stiffness in N/m (E = 0.5 * stiffness * ||x - target||²). Default: 500. */
  stiffness?: number;
  /** Optional maximum spring force magnitude in Newtons (N). 0 or undefined = uncapped. */
  maxForce?: number;
  /** Optional anchor velocity damping in N·s/m opposing anchor motion. Default: 0. */
  damping?: number;
}

export type GrabAnchor =
  | number
  | {
      vertices: Uint32Array | number[];
      weights?: Float32Array | number[];
    };

export interface GrabOptions {
  /** Spring stiffness in N/m. Default: 500. */
  stiffness?: number;
  /** Optional maximum force magnitude in Newtons (N). 0 or undefined = uncapped. */
  maxForce?: number;
  /** Optional anchor velocity damping in N·s/m. Default: 0. */
  damping?: number;
  /** Optional spatial falloff radius in meters around a single vertexIndex to create a smooth patch grab. */
  radius?: number;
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

// ── Rigid Bodies, Articulation Joints & Two-Way Attachments (NeDORigid) ─────

/** Compound primitive collision shape attached to a `RigidBody` (local body coordinates, SI units). */
export type RigidShapeDescriptor =
  | {
      type: 'sphere';
      /** Sphere radius in meters (> 0). */
      radius: number;
      localPosition?: Vec3Tuple;
      localRotation?: QuatTuple;
      /** Coulomb friction coefficient (>= 0). Default: 0.6. */
      friction?: number;
      /** Contact penalty stiffness in N/m. Defaults to world `rigid.contactStiffness`. */
      contactStiffness?: number;
      /** Contact approach damping in N·s/m. Defaults to world `rigid.contactDamping`. */
      contactDamping?: number;
      /** Contact surface margin in meters. Defaults to world `rigid.contactMargin`. */
      margin?: number;
    }
  | {
      type: 'box';
      /** Box half-extents [hx, hy, hz] in meters (all > 0). */
      halfExtents: Vec3Tuple;
      localPosition?: Vec3Tuple;
      localRotation?: QuatTuple;
      /** Coulomb friction coefficient (>= 0). Default: 0.6. */
      friction?: number;
      contactStiffness?: number;
      contactDamping?: number;
      margin?: number;
    }
  | {
      type: 'capsule';
      /** Capsule radius in meters (> 0). */
      radius: number;
      /** Capsule cylindrical half-height along local Y axis in meters (>= 0). Total length = 2 * (halfHeight + radius). */
      halfHeight: number;
      localPosition?: Vec3Tuple;
      localRotation?: QuatTuple;
      /** Coulomb friction coefficient (>= 0). Default: 0.6. */
      friction?: number;
      contactStiffness?: number;
      contactDamping?: number;
      margin?: number;
    };

/** Descriptor for creating a dynamic or kinematic `RigidBody` solved by `NeDORigid` (SI units). */
export interface RigidBodyDescriptor {
  /** Initial world position of the body frame origin in meters. Default: [0, 0, 0]. */
  position?: Vec3Tuple;
  /** Initial world orientation quaternion [x, y, z, w]. Default: [0, 0, 0, 1]. */
  rotation?: QuatTuple;
  /** Initial center-of-mass linear velocity in world frame (m/s). Default: [0, 0, 0]. */
  linearVelocity?: Vec3Tuple;
  /** Initial angular velocity in world frame (rad/s). Default: [0, 0, 0]. */
  angularVelocity?: Vec3Tuple;
  /**
   * Body mass in kg. Omit to auto-compute from `density` × compound shape volume (falls back to 1 kg if no shapes).
   * Set `kinematic: true` or `mass: 0` for a kinematic/infinite-mass body.
   */
  mass?: number;
  /** Volumetric mass density in kg/m³ used when `mass` is omitted. Default: 1000. */
  density?: number;
  /**
   * Body-frame inertia tensor about COM in kg·m²: either principal diagonal `[Ixx, Iyy, Izz]` or row-major 3×3 (9 numbers).
   * Omit to auto-compute analytically from compound primitive shapes via the parallel-axis theorem.
   */
  inertia?: Vec3Tuple | readonly [number, number, number, number, number, number, number, number, number];
  /** Local center-of-mass offset in meters. Omit to auto-compute from compound shapes (or [0, 0, 0]). */
  com?: Vec3Tuple;
  /** True for kinematic / infinite-mass body driven by `setTransform()`. Default: false. */
  kinematic?: boolean;
  /** Optional angular velocity damping rate in 1/s. Default: 0. */
  angularDamping?: number;
  /** Compound primitive shapes attached to this body (rigid–rigid, rigid–collider, and two-way deformable contact). */
  shapes?: readonly RigidShapeDescriptor[];
  /** 16-bit rigid collision group bitmask (`0..0xffff`). Default: `0xffff`. */
  collisionGroup?: number;
  /**
   * 16-bit rigid collision filter mask (`0..0xffff`). Two rigid bodies collide only when
   * `(a.collisionGroup & b.collisionMask) !== 0 && (b.collisionGroup & a.collisionMask) !== 0`.
   * Default: `0xffff`.
   */
  collisionMask?: number;
  /** Optional explicit articulation/object ID for gradient RMS normalization (auto-inferred from joints if omitted). */
  articulation?: number;
  /** Optional label for diagnostics. */
  label?: string;
}

export type JointTypeName = 'fixed' | 'ball' | 'revolute' | 'prismatic' | 'distance';

/**
 * Descriptor for a plain-penalty articulation joint between `parent` (or `null` for world frame) and `child`.
 * Matches Newton `SolverNeDO` joint conventions (SI units).
 */
export interface JointDescriptor {
  type: JointTypeName;
  /** Parent rigid body, or `null` to anchor directly to the static world frame. */
  parent: RigidBody | null;
  /** Child rigid body. */
  child: RigidBody;
  /** Joint frame anchor in parent (or world if `parent === null`) local coordinates (m). Default: [0, 0, 0]. */
  parentAnchor?: Vec3Tuple;
  /** Joint frame orientation in parent (or world) local coordinates [x, y, z, w]. Default: [0, 0, 0, 1]. */
  parentRotation?: QuatTuple;
  /** Joint frame anchor in child local coordinates (m). Default: [0, 0, 0]. */
  childAnchor?: Vec3Tuple;
  /** Joint frame orientation in child local coordinates [x, y, z, w]. Default: [0, 0, 0, 1]. */
  childRotation?: QuatTuple;
  /** Local joint axis in parent joint frame (for `revolute` and `prismatic`). Default: [0, 1, 0] (revolute) or [1, 0, 0] (prismatic). */
  axis?: Vec3Tuple;
  /** Linear constraint penalty stiffness in N/m. Default: 1e5. */
  linearStiffness?: number;
  /** Angular constraint penalty stiffness in N·m/rad. Default: 1e5. */
  angularStiffness?: number;
  /** Linear constraint penalty damping in N·s/m. Default: 0. */
  linearDamping?: number;
  /** Angular constraint penalty damping in N·m·s/rad. Default: 0. */
  angularDamping?: number;
  /** Lower DOF limit (rad for `revolute`, m for `prismatic`/`distance`). Omit for unbounded (or `0` for `distance`). */
  limitLower?: number;
  /** Upper DOF limit (rad for `revolute`, m for `prismatic`/`distance`). Omit (or negative for `distance`) for unbounded. */
  limitUpper?: number;
  /** Limit penalty stiffness (N·m/rad or N/m). Defaults to `angularStiffness` / `linearStiffness`. */
  limitStiffness?: number;
  /** Limit penalty damping (N·m·s/rad or N·s/m). Default: 0. */
  limitDamping?: number;
  /** Initial PD drive target position (rad for `revolute`, m for `prismatic`). Default: 0. */
  targetPosition?: number;
  /** Initial PD drive target velocity (rad/s or m/s). Default: 0. */
  targetVelocity?: number;
  /** PD drive position stiffness (`target_ke`, N·m/rad or N/m). Default: 0 (no drive). */
  driveStiffness?: number;
  /** PD drive velocity damping (`target_kd`, N·m·s/rad or N·s/m). Default: 0. */
  driveDamping?: number;
  /** Whether the two bodies connected by this joint can generate rigid–rigid contacts with each other. Default: false. */
  collideConnected?: boolean;
  /** Whether the joint starts enabled. Default: true. */
  enabled?: boolean;
  label?: string;
}

/** Descriptor for a two-way spring-damper attachment linking a deformable vertex to a point on a `RigidBody`. */
export interface AttachmentDescriptor {
  body: RigidBody;
  deformable: DeformableBody;
  vertexIndex: number;
  /** Local anchor point in `body` frame (m). Omit to capture from the vertex's current world position. */
  localPoint?: Vec3Tuple;
  /** Spring stiffness in N/m. Default: 1e4. */
  stiffness?: number;
  /** Spring damping in N·s/m. Default: 0. */
  damping?: number;
  enabled?: boolean;
  label?: string;
}

/** Runtime handle for a `NeDORigid` rigid body. Pose and velocity reads throw after removal or world disposal. */
export interface RigidBody {
  readonly id: number;
  readonly label?: string;
  readonly mass: number;
  readonly kinematic: boolean;
  readonly com: Readonly<Vec3Tuple>;
  readonly shapeCount: number;
  readonly isDisposed: boolean;

  /** Synchronous non-blocking world position [x, y, z] in meters (latest completed GPU ring snapshot or exact CPU state). */
  getPosition(out?: Float32Array | [number, number, number]): [number, number, number];
  /** Synchronous non-blocking world rotation quaternion [x, y, z, w]. */
  getRotation(out?: Float32Array | [number, number, number, number]): [number, number, number, number];
  /** Synchronous non-blocking COM linear velocity [vx, vy, vz] in m/s. */
  getLinearVelocity(out?: Float32Array | [number, number, number]): [number, number, number];
  /** Synchronous non-blocking world angular velocity [wx, wy, wz] in rad/s. */
  getAngularVelocity(out?: Float32Array | [number, number, number]): [number, number, number];

  /** Explicit async readback of exact GPU (or CPU) pose and velocity. */
  readState(): Promise<{
    position: [number, number, number];
    rotation: [number, number, number, number];
    linearVelocity: [number, number, number];
    angularVelocity: [number, number, number];
  }>;

  /** Sets world pose directly (for kinematic driving or teleporting). */
  setTransform(position: Vec3Tuple, rotation?: QuatTuple): void;
  /** Sets COM linear velocity (m/s) and world angular velocity (rad/s). */
  setVelocity(linearVelocity: Vec3Tuple, angularVelocity?: Vec3Tuple): void;
  /** Accumulates external world force (N) at COM for upcoming substeps. */
  applyForce(force: Vec3Tuple): void;
  /** Accumulates external world torque (N·m) about COM for upcoming substeps. */
  applyTorque(torque: Vec3Tuple): void;
  /** Clears accumulated external force and torque on this body. */
  clearForces(): void;
  /**
   * Resets rigid body pose, velocities, external forces, and `NeDORigid` optimizer history.
   * Any omitted argument restores the body's initial descriptor value.
   */
  reset(
    position?: Vec3Tuple,
    rotation?: QuatTuple,
    linearVelocity?: Vec3Tuple,
    angularVelocity?: Vec3Tuple,
  ): void;
}

/** Runtime handle for an articulation joint. */
export interface JointHandle {
  readonly id: number;
  readonly type: JointTypeName;
  readonly label?: string;
  readonly parent: RigidBody | null;
  readonly child: RigidBody;
  readonly isDisposed: boolean;

  /** Updates live PD drive target position (`target_q`, rad or m) with zero topology rebuild. */
  setTargetPosition(target: number): void;
  /** Updates live PD drive target velocity (`target_qd`, rad/s or m/s) with zero topology rebuild. */
  setTargetVelocity(targetVelocity: number): void;
  /** Enables or disables this joint. */
  setEnabled(enabled: boolean): void;
  dispose(): void;
}

/** Runtime handle for a two-way particle–rigid-body attachment. */
export interface AttachmentHandle {
  readonly id: number;
  readonly body: RigidBody;
  readonly deformable: DeformableBody;
  readonly vertexIndex: number;
  readonly isDisposed: boolean;
  setStiffness(stiffness: number): void;
  setDamping(damping: number): void;
  setEnabled(enabled: boolean): void;
  dispose(): void;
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

export interface KinematicTransformOptions {
  /**
   * When `true`, snaps the kinematic pose/target instantaneously (`prev = current`) so the next
   * substep applies zero swept-collider push, zero sliding friction velocity, and zero substep
   * interpolation under `WorldOptions.kinematicInterpolation: true`.
   * Use for resets, scene cuts, respawns, and pooled body/collider reuse. Default: `false`.
   */
  teleport?: boolean;
}

export interface GrabHandle {
  readonly id: number;
  setTarget(target: Vec3Tuple, options?: KinematicTransformOptions): void;
  setStiffness(stiffness: number): void;
  setMaxForce(maxForce: number): void;
  setDamping(damping: number): void;
  release(): void;
}

export interface SpringHandle {
  readonly id: number;
  setTarget(target: Vec3Tuple, options?: KinematicTransformOptions): void;
  setStiffness(stiffness: number): void;
  setMaxForce(maxForce: number): void;
  setDamping(damping: number): void;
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
  /**
   * Updates collider pose for the next substep (previous → current pose drives swept DAT
   * anti-tunneling and sliding friction; interpolated smoothly across substeps when
   * `WorldOptions.kinematicInterpolation: true`).
   *
   * **Per-type argument semantics:**
   * - `capsule` (created from bind endpoints `a`, `b`):
   *   `position` = world **midpoint** `0.5 * (aNow + bNow)`;
   *   `rotation` = **delta quaternion from bind pose** `qNow * qBindInv` (or shortest-arc
   *   `quatFromUnitVectors(restDir, curDir)`). Do NOT pass endpoint `a` or a raw bone world quaternion!
   * - `sphere`: `position` = world center (`rotation` ignored).
   * - `box` / `cylinder`: `position` = world center, `rotation` = world orientation quaternion `[x, y, z, w]`.
   * - `plane`: `position` = any point on the plane, `rotation` = delta quaternion rotating initial `normal`.
   * - `trimesh`: `position` = world translation, `rotation` = world orientation quaternion.
   *
   * Pass `{ teleport: true }` when resetting/snapping a collider to a discontinuous pose so the
   * engine sets `prev = current` with zero swept push or phantom sliding velocity.
   */
  setTransform(position: Vec3Tuple, rotation?: QuatTuple, options?: KinematicTransformOptions): void;
  /** For `trimesh` colliders: uploads deformed vertex positions and triggers GPU BVH refit. */
  updateMeshPositions?(positions: Float32Array): void;
  setFriction(friction: number): void;
  setEnabled(enabled: boolean): void;
}

export interface BodyReadbackStreamOptions {
  /** Also read back smooth vertex normals (packed float32x3). Default: false. */
  includeNormals?: boolean;
  /** Also read back vertex velocities (packed float32x3 in m/s). Default: false. */
  includeVelocities?: boolean;
  /** Number of staging ring slots (2..4). Default: 3. */
  ringSize?: number;
}

export interface BodyReadbackStream {
  /**
   * Schedule a non-blocking GPU-to-staging copy (no-op if a readback is already in flight).
   * When an external `encoder` is passed, copies are encoded into `encoder` and `mapAsync()` is deferred
   * via microtask — submit `encoder` synchronously in the same turn before microtasks flush.
   */
  scheduleReadback(encoder?: GPUCommandEncoder): boolean;
  /**
   * Synchronously copy the latest completed GPU snapshot into caller-provided typed arrays (zero allocation).
   * Returns true if a newer snapshot was written since the previous call.
   */
  consumeLatest(
    outPositions: Float32Array,
    outVelocities?: Float32Array,
    outNormals?: Float32Array,
  ): boolean;
  readonly completedSequence: number;
  readonly inFlight: boolean;
  dispose(): void;
}

export interface DeformableBody {
  readonly id: number;
  readonly kind: 'cloth' | 'softbody';
  readonly label?: string;
  readonly vertexCount: number;
  readonly solverGroup: number;
  readonly isDisposed: boolean;
  /** True when this body is active for simulation and collisions (toggle via `setEnabled()` without topology rebuild). */
  readonly isEnabled: boolean;
  /** True when this body's solver group is currently asleep (requires `sleeping.enabled: true`). */
  readonly isSleeping: boolean;
  /**
   * True when packed float32x3 position/normal export (`packedPos`/`packedNormU32`) is active for this body.
   * Disabling export skips atomic smooth face-normal accumulation for embedded-only or headless bodies.
   */
  readonly renderExportEnabled: boolean;

  /**
   * Enables or disables simulation and collisions for this body without rebuilding world topology
   * or invalidating GPU buffer slices (ideal for pooling, streaming, and off-screen culling).
   */
  setEnabled(enabled: boolean): void;
  /**
   * Enables or disables packed float32x3 position and smooth vertex normal export for this body
   * without rebuilding topology. `readPositions()` remains exact either way.
   */
  setRenderExportEnabled(enabled: boolean): void;
  /** Immediately wakes this body's solver group from sleep. */
  wake(): void;

  pinVertex(vertexIndex: number, target?: Vec3Tuple, options?: KinematicTransformOptions): void;
  unpinVertex(vertexIndex: number): void;
  setPinTargets(indices: Uint32Array | number[], targets: Float32Array, options?: KinematicTransformOptions): void;

  /** Applies force in Newtons (N) for the upcoming step(s). Omit vertexIndex to distribute by mass. */
  applyForce(force: Vec3Tuple, vertexIndex?: number): void;
  /** Overwrites all per-vertex external forces in bulk (packed [fx0, fy0, fz0, ...] in N, zero-alloc). */
  setExternalForces(forces: Float32Array): void;
  /** Overwrites external forces on specific vertices (forces length = indices.length * 3 in N). */
  setVertexForces(indices: Uint32Array | number[], forces: Float32Array): void;
  /** Applies instantaneous impulse in N·s (Δv = J / m). Omit vertexIndex to apply uniformly. */
  applyImpulse(impulse: Vec3Tuple, vertexIndex?: number): void;
  /** Clears accumulated external forces on this body. */
  clearForces(): void;

  /**
   * Creates a soft spring grab handle for interactive dragging.
   * Supports single-vertex, spatial radius-weighted patch, and multi-vertex barycentric anchors,
   * with optional `maxForce` (N) cap and velocity `damping` (N·s/m).
   */
  grab(anchor: GrabAnchor, target: Vec3Tuple, stiffnessOrOptions?: number | GrabOptions): GrabHandle;

  /** Packed float32x3 GPU position buffer slice (valid until topology rebuild or dispose). */
  getPositionBufferView(): GPUBufferViewSlice;
  /** Packed float32x3 GPU smooth normal buffer slice (valid until topology rebuild or dispose). */
  getNormalBufferView(): GPUBufferViewSlice;
  /** Async CPU snapshot of vertex positions (reuses persistent staging buffer; optional `out` for zero-alloc). */
  readPositions(out?: Float32Array): Promise<Float32Array>;
  /** Async CPU snapshot of vertex velocities (m/s, reuses persistent staging buffer). */
  readVelocities(out?: Float32Array): Promise<Float32Array>;
  /** Creates a non-blocking triple-buffered MAP_READ stream for zero-stall CPU gameplay coupling. */
  createReadbackStream(options?: BodyReadbackStreamOptions): BodyReadbackStream;

  /**
   * Resets positions (meters), velocities (m/s), and NeDO optimizer history.
   * Each supplied snapshot must contain exactly `vertexCount * 3` finite values.
   * Invalid snapshots throw `ConfigValidationError` without changing the state.
   * Defaults to rest positions and zero velocities.
   */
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

export interface BodyTelemetry {
  readonly bodyId: number;
  readonly centerOfMass: [number, number, number];
  readonly meanVelocity: [number, number, number];
  readonly totalMass: number;
  readonly kineticEnergy: number;
  readonly maxSpeed: number;
  readonly aabbMin: [number, number, number];
  readonly aabbMax: [number, number, number];
  readonly contactVertexCount: number;
  readonly groundedMassFraction: number;
  readonly totalContactLoad: number;
}

export interface WorldStats {
  readonly backend: 'webgpu' | 'cpu-ref';
  readonly precision: 'fp32' | 'f16';
  readonly simTime: number;
  readonly stepCount: number;
  /**
   * Step count of the most recent rigid-body pose snapshot available to synchronous getters
   * (`RigidBody.getPosition()` etc.). On WebGPU this lags `stepCount` by the non-blocking
   * readback ring latency; on `cpu-ref` (or when `rigidBodyCount === 0`) it equals `stepCount`.
   */
  readonly rigidReadbackStepCount: number;
  /**
   * Simulation time (s) corresponding to `rigidReadbackStepCount`.
   */
  readonly rigidReadbackSimTime: number;
  readonly bodyCount: number;
  readonly rigidBodyCount: number;
  readonly jointCount: number;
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
  /**
   * Number of bodies whose per-body analytic collider culling list exceeded the GPU fast-path
   * capacity (126 overlapping colliders/body) and fell back to scanning all colliders.
   */
  readonly colliderCullOverflow: number;
  /** Active rigid–rigid and rigid–analytic collider contact points in the last substep. */
  readonly activeRigidContacts: number;
  /** Number of rigid candidate pairs or contact points dropped due to buffer capacity overflow (triggers auto-growth). */
  readonly rigidContactOverflow: number;
  /** Current rigid contact buffer capacity (number of contact points). */
  readonly rigidContactCapacity: number;
  readonly invertedTetCount: number;
  readonly maxSpeed: number;
  readonly groupGradRms: number[];
  readonly groupLogScale: [number, number, number][];
  readonly nanDetected: boolean;
}

export interface WorldEvents {
  contactOverflow: {
    vtOverflow: number;
    eeOverflow: number;
    newVtCapacity: number;
    newEeCapacity: number;
    rigidOverflow?: number;
    newRigidCapacity?: number;
  };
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

  /** Adds a cloth body (up to 4,096 deformable bodies per World instance). */
  addCloth(desc: ClothDescriptor): ClothBody;
  /** Adds a tetrahedral soft body (up to 4,096 deformable bodies per World instance). */
  addSoftBody(desc: SoftBodyDescriptor): SoftBody;
  addRigidBody(desc: RigidBodyDescriptor): RigidBody;
  addJoint(desc: JointDescriptor): JointHandle;
  addAttachment(desc: AttachmentDescriptor): AttachmentHandle;
  addCollider(desc: ColliderDescriptor): Collider;
  addSpring(desc: SpringDescriptor): SpringHandle;
  /**
   * Bulk-updates target positions for multiple springs in a single zero-allocation pass
   * (`targets` length >= `handles.length * 3`, packed `[x0, y0, z0, ...]`).
   * Participates in `WorldOptions.kinematicInterpolation` unless `{ teleport: true }` is passed.
   */
  setSpringTargets(handles: readonly SpringHandle[], targets: Float32Array, options?: KinematicTransformOptions): void;
  addStitch(desc: StitchDescriptor): StitchHandle;

  removeBody(body: DeformableBody): void;
  removeRigidBody(body: RigidBody): void;
  removeCollider(collider: Collider): void;

  /** Advances physics via fixed-step accumulator; encodes & submits 1 GPU command buffer. Returns substeps run. */
  advance(frameDt: number): number;
  /** Runs exactly `count` fixed substeps synchronously onto the GPU queue (or CPU reference). */
  step(count?: number): void;
  /**
   * Bare WebGPU hook: encodes `count` substeps into caller's GPUCommandEncoder without submitting.
   * Per-step uniforms, collider poses, constraints, forces, and vertex patches are snapshotted in
   * command order so multiple `encodeStep()` calls on the same encoder preserve distinct settings.
   * Pass `{ exportRender: false }` on intermediate calls when batching multiple kinematic substeps
   * into one encoder to avoid redundant render-buffer normal recomputes before the final substep.
   * Note: `simTime` and `stepCount` advance immediately when encoded (even if the caller later discards the encoder).
   * Automatic non-blocking rigid-body ring readback (`RigidBody.getPosition()`) requires `world.step()`, `world.advance()`,
   * or `ThreeSyncGroup.stepAndSync()` (under bare `encodeStep()`, use `await rigidBody.readState()` for exact GPU poses).
   */
  encodeStep(encoder: GPUCommandEncoder, count?: number, options?: { exportRender?: boolean }): void;

  setGravity(gravity: Vec3Tuple): void;
  setSolverIterations(iterations: number): void;

  /**
   * Manually resize GPU VT and EE contact pair capacities (clamped to adapter storage-buffer limits).
   * Returns the effective new capacities. Triggers a fresh spatial-hash snapshot on the next step.
   */
  growContactCapacities(vtCapacity: number, eeCapacity: number): { vtCapacity: number; eeCapacity: number };

  /**
   * Pre-compile optional WebGPU compute pipeline groups asynchronously in parallel
   * (`'cloth'`, `'tet'`, `'selfContact'`, `'trimesh'`, `'skinning'`, `'telemetry'`, `'analyticSurface'`, `'rigid'`, or `'all'`).
   * Safe no-op on `cpu-ref` backend.
   */
  warmPipelines(groups?: PipelineGroupName[] | 'all'): Promise<void>;
  /** Synchronous non-blocking telemetry snapshot. */
  getStats(): WorldStats;
  /**
   * Async compact GPU (or sync CPU) per-body telemetry reduction (~80 bytes/body):
   * center of mass, mass-weighted velocity, kinetic energy, max speed, world AABB,
   * active collider contact vertex count, grounded mass fraction, and total contact load.
   * Disabled bodies (`enabled: false`) report zero dynamic velocity, kinetic energy, and contact load.
   */
  readTelemetry(): Promise<BodyTelemetry[]>;
  /** Immediately wake all sleeping bodies/groups. */
  wakeAll(): void;
  /**
   * Async GPU readback of full solver/contact diagnostics.
   * Consumes any unacknowledged overflow incident once (idempotent across repeated reads without stepping).
   */
  readDiagnostics(): Promise<WorldDiagnostics>;

  on<K extends keyof WorldEvents>(event: K, listener: (payload: WorldEvents[K]) => void): () => void;
  dispose(): void;
}

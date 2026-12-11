/**
 * `nedo-web-sim` — Renderer-independent WebGPU deformable, rigid-body, and articulated physics library powered by NeDO & NeDORigid.
 */

export { createWorld, NedoWorld } from './core/World.ts';
export { probeCapabilities } from './core/gpu/deviceUtils.ts';

// Types, Presets & Structured Errors
export {
  ClothPresets,
  SoftBodyPresets,
  NedoError,
  WebGPUUnavailableError,
  DeviceLostError,
  ConfigValidationError,
  WeightsFormatError,
  MeshValidationError,
  type Vec3Tuple,
  type QuatTuple,
  type MeshValidationIssue,
  type ClothMaterial,
  type SoftBodyMaterial,
  type ContactOptions,
  type PipelineGroupName,
  type RigidOptions,
  type SleepingOptions,
  type WorldOptions,
  type ClothDescriptor,
  type SoftBodyDescriptor,
  type RigidShapeDescriptor,
  type RigidBodyDescriptor,
  type JointTypeName,
  type JointDescriptor,
  type AttachmentDescriptor,
  type ColliderDescriptor,
  type SpringDescriptor,
  type GrabAnchor,
  type GrabOptions,
  type StitchDescriptor,
  type GPUBufferViewSlice,
  type KinematicTransformOptions,
  type BodyReadbackStreamOptions,
  type BodyReadbackStream,
  type GrabHandle,
  type SpringHandle,
  type StitchHandle,
  type JointHandle,
  type AttachmentHandle,
  type RigidBody,
  type Collider,
  type DeformableBody,
  type ClothBody,
  type SoftBody,
  type BodyTelemetry,
  type WorldStats,
  type WorldDiagnostics,
  type WorldEvents,
  type CapabilityReport,
  type World,
} from './core/types.ts';

// Weights utilities
export {
  NEDO_WIDTH,
  NEDO_DEPTH,
  NEDO_PARAM_COUNT,
  NEDO_RIGID_INPUT_SIZE,
  NEDO_RIGID_WIDTH,
  NEDO_RIGID_DEPTH,
  NEDO_RIGID_VECTOR_SIZE,
  NEDO_RIGID_SCALE_SIZE,
  NEDO_RIGID_HISTORY_WINDOW,
  NEDO_RIGID_PARAM_COUNT,
  NEDO_DEFORMABLE_LOCAL_PARAM_COUNT,
  WEIGHT_OFFSETS,
  RIGID_WEIGHT_OFFSETS,
  computeNedoWeightOffsets,
  parseNedoWeights,
  resolveWeights,
  type NedoModelKind,
  type NedoScaleResponse,
  type NedoWeightOffsets,
  type ParsedNedoWeights,
} from './core/weights.ts';

// Mesh generators, validators, topology, welding & barycentric embedding
export {
  createClothGrid,
  createTetBox,
  createTetSphere,
  type ClothGridMesh,
  type TetMeshData,
} from './core/mesh/primitives.ts';
export {
  validateClothMesh,
  validateTetMesh,
  type MeshValidationReport,
} from './core/mesh/validate.ts';
export {
  weldSurfaceMesh,
  computeBarycentricEmbedding,
  createTetSurfaceSocket,
  createClothSurfaceSocket,
  sampleSurfaceSocket,
  type WeldedMeshResult,
  type BarycentricEmbedding,
  type SurfaceSocket,
  type SocketSample,
} from './core/mesh/embedding.ts';
export {
  buildClothTopology,
  buildTetTopology,
  buildMeshGraphCSR,
  type ClothTopologyData,
  type TetTopologyData,
  type CSRGraph,
} from './core/mesh/topology.ts';

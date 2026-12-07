/**
 * `nedo-web-sim` — Renderer-independent WebGPU deformable physics library powered by NeDO.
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
  type WorldOptions,
  type ClothDescriptor,
  type SoftBodyDescriptor,
  type ColliderDescriptor,
  type SpringDescriptor,
  type StitchDescriptor,
  type GPUBufferViewSlice,
  type GrabHandle,
  type SpringHandle,
  type StitchHandle,
  type Collider,
  type DeformableBody,
  type ClothBody,
  type SoftBody,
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
  WEIGHT_OFFSETS,
  parseNedoWeights,
  resolveWeights,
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
  type WeldedMeshResult,
  type BarycentricEmbedding,
} from './core/mesh/embedding.ts';
export {
  buildClothTopology,
  buildTetTopology,
  buildMeshGraphCSR,
  type ClothTopologyData,
  type TetTopologyData,
  type CSRGraph,
} from './core/mesh/topology.ts';

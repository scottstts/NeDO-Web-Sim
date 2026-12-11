/**
 * Per-GPUDevice asynchronous & lazy compute pipeline cache for `nedo-web-sim`.
 *
 * - Compiles shaders in parallel via `device.createComputePipelineAsync()` during `createWorld()`.
 * - Lazily compiles optional feature groups (`cloth`, `tet`, `selfContact`, `trimesh`, `skinning`, `telemetry`, `rigid`)
 *   so worlds that don't use a feature never pay its cold shader compilation cost.
 * - Shares compiled shader modules and pipelines across multiple `World` instances on the same `GPUDevice`
 *   via a `WeakMap<GPUDevice, ...>` (automatically GC'd when the device is collected).
 */

import predictWgsl from './shaders/predict.wgsl?raw';
import energyClothWgsl from './shaders/energyCloth.wgsl?raw';
import energyClothBendWgsl from './shaders/energyClothBend.wgsl?raw';
import energyTetWgsl from './shaders/energyTet.wgsl?raw';
import energyVertexWgsl from './shaders/energyVertex.wgsl?raw';
import gatherGradWgsl from './shaders/gatherGrad.wgsl?raw';
import energyConstraintsWgsl from './shaders/energyConstraints.wgsl?raw';
import energyContactVtWgsl from './shaders/energyContactVt.wgsl?raw';
import energyContactEeWgsl from './shaders/energyContactEe.wgsl?raw';
import bvhTrimeshWgsl from './shaders/bvhTrimesh.wgsl?raw';
import nnReduceWgsl from './shaders/nnReduce.wgsl?raw';
import nnEncodeWgsl from './shaders/nnEncode.wgsl?raw';
import nnEncodeF16Wgsl from './shaders/nnEncodeF16.wgsl?raw';
import nnUpdateWgsl from './shaders/nnUpdate.wgsl?raw';
import nnUpdateF16Wgsl from './shaders/nnUpdateF16.wgsl?raw';
import nnFinishWgsl from './shaders/nnFinish.wgsl?raw';
import nnProposeCommitNoDatWgsl from './shaders/nnProposeCommitNoDat.wgsl?raw';
import nnProposeDatInitWgsl from './shaders/nnProposeDatInit.wgsl?raw';
import prefixSumWgsl from './shaders/prefixSum.wgsl?raw';
import spatialHashBuildWgsl from './shaders/spatialHashBuild.wgsl?raw';
import spatialHashQueryVtWgsl from './shaders/spatialHashQueryVt.wgsl?raw';
import spatialHashQueryEeWgsl from './shaders/spatialHashQueryEe.wgsl?raw';
import datInitWgsl from './shaders/datInit.wgsl?raw';
import datTruncateTetWgsl from './shaders/datTruncateTet.wgsl?raw';
import datTruncateVtWgsl from './shaders/datTruncateVt.wgsl?raw';
import datTruncateEeWgsl from './shaders/datTruncateEe.wgsl?raw';
import datPinSweepWgsl from './shaders/datPinSweep.wgsl?raw';
import datCommitWgsl from './shaders/datCommit.wgsl?raw';
import indirectCtrlWgsl from './shaders/indirectCtrl.wgsl?raw';
import condUtilsWgsl from './shaders/condUtils.wgsl?raw';
import renderExportWgsl from './shaders/renderExport.wgsl?raw';
import renderSkinWgsl from './shaders/renderSkin.wgsl?raw';
import skinNormalsWgsl from './shaders/skinNormals.wgsl?raw';
import vertexPatchWgsl from './shaders/vertexPatch.wgsl?raw';
import bodyAabbReduceWgsl from './shaders/bodyAabbReduce.wgsl?raw';
import bodyBroadphaseCullWgsl from './shaders/bodyBroadphaseCull.wgsl?raw';
import bodyBroadphaseWakeWgsl from './shaders/bodyBroadphaseWake.wgsl?raw';
import bodyWakeNeighborsWgsl from './shaders/bodyWakeNeighbors.wgsl?raw';
import analyticSurfaceCullWgsl from './shaders/analyticSurfaceCull.wgsl?raw';
import energyAnalyticSurfaceWgsl from './shaders/energyAnalyticSurface.wgsl?raw';
import datAnalyticSurfaceWgsl from './shaders/datAnalyticSurface.wgsl?raw';
import bodyTelemetryWgsl from './shaders/bodyTelemetry.wgsl?raw';
import rigidPredictWgsl from './shaders/rigidPredict.wgsl?raw';
import rigidJointAnglesWgsl from './shaders/rigidJointAngles.wgsl?raw';
import rigidForcesWgsl from './shaders/rigidForces.wgsl?raw';
import rigidJointsWgsl from './shaders/rigidJoints.wgsl?raw';
import rigidSyncShapesWgsl from './shaders/rigidSyncShapes.wgsl?raw';
import rigidPlaneContactsWgsl from './shaders/rigidPlaneContacts.wgsl?raw';
import rigidBroadphaseWgsl from './shaders/rigidBroadphase.wgsl?raw';
import rigidNarrowphaseWgsl from './shaders/rigidNarrowphase.wgsl?raw';
import rigidContactsEvalWgsl from './shaders/rigidContactsEval.wgsl?raw';
import rigidCouplingWgsl from './shaders/rigidCoupling.wgsl?raw';
import rigidAttachmentsWgsl from './shaders/rigidAttachments.wgsl?raw';
import rigidDatTruncateWgsl from './shaders/rigidDatTruncate.wgsl?raw';
import rigidWakeShapesWgsl from './shaders/rigidWakeShapes.wgsl?raw';
import rigidWakeAttachmentsWgsl from './shaders/rigidWakeAttachments.wgsl?raw';
import rigidNnStepStartWgsl from './shaders/rigidNnStepStart.wgsl?raw';
import rigidNnTransportGradWgsl from './shaders/rigidNnTransportGrad.wgsl?raw';
import rigidNnAccumSqWgsl from './shaders/rigidNnAccumSq.wgsl?raw';
import rigidNnFeaturesWgsl from './shaders/rigidNnFeatures.wgsl?raw';
import rigidNnPreSingleWgWgsl from './shaders/rigidNnPreSingleWg.wgsl?raw';
import rigidNnEncodeWgsl from './shaders/rigidNnEncode.wgsl?raw';
import rigidNnEncodeF16Wgsl from './shaders/rigidNnEncodeF16.wgsl?raw';
import rigidNnUpdateWgsl from './shaders/rigidNnUpdate.wgsl?raw';
import rigidNnUpdateF16Wgsl from './shaders/rigidNnUpdateF16.wgsl?raw';
import rigidNnScaleWgsl from './shaders/rigidNnScale.wgsl?raw';
import rigidNnScaleF16Wgsl from './shaders/rigidNnScaleF16.wgsl?raw';
import rigidApplyWgsl from './shaders/rigidApply.wgsl?raw';
import rigidCommitWgsl from './shaders/rigidCommit.wgsl?raw';
import rigidApplyCommitSingleWgWgsl from './shaders/rigidApplyCommitSingleWg.wgsl?raw';
import rigidFinalizeWgsl from './shaders/rigidFinalize.wgsl?raw';

export type PipelineGroupName =
  | 'cloth'
  | 'tet'
  | 'selfContact'
  | 'trimesh'
  | 'skinning'
  | 'telemetry'
  | 'analyticSurface'
  | 'rigid';

export interface CorePipelines {
  bglPredict: GPUBindGroupLayout;
  bglGather: GPUBindGroupLayout;
  bglNnReduce: GPUBindGroupLayout;
  bglExport: GPUBindGroupLayout;
  bglVertexPatch: GPUBindGroupLayout;
  pPredict: GPUComputePipeline;
  pFinalize: GPUComputePipeline;
  pVertexBase: GPUComputePipeline;
  pGatherGrad: GPUComputePipeline;
  pGatherGradPair: GPUComputePipeline;
  pConstraints: GPUComputePipeline;
  pNnReducePeak: GPUComputePipeline;
  pNnReduceSq: GPUComputePipeline;
  pNnReduceFinalize: GPUComputePipeline;
  pNnReducePerGroup: GPUComputePipeline;
  pNnEncode: GPUComputePipeline;
  pNnUpdate: GPUComputePipeline;
  pNnScaleHead: GPUComputePipeline;
  pNnProposeCommitNoDat: GPUComputePipeline;
  pNnProposeDatInit: GPUComputePipeline;
  pDatInit: GPUComputePipeline;
  pDatCommit: GPUComputePipeline;
  pExportPack: GPUComputePipeline;
  pExportNormals: GPUComputePipeline;
  pExportNormalize: GPUComputePipeline;
  pApplyVertexPatches: GPUComputePipeline;
  pApplyRangeImpulse: GPUComputePipeline;
  pApplyRangeFlags: GPUComputePipeline;
  pReduceBodyAabbs: GPUComputePipeline;
  pCullBodyBroadphase: GPUComputePipeline;
  pApplyBroadphaseWake: GPUComputePipeline;
  pWakeNeighbors: GPUComputePipeline;
}

export interface AnalyticSurfacePipelines {
  bglAnalyticSurfaceCull: GPUBindGroupLayout;
  bglDatAnalyticSurface: GPUBindGroupLayout;
  pAnalyticSurfaceCullReset: GPUComputePipeline;
  pAnalyticSurfaceCull: GPUComputePipeline;
  pAnalyticSurfaceCullFinalize: GPUComputePipeline;
  pAnalyticSurfaceCullGate: GPUComputePipeline;
  pAnalyticSurfaceGrad: GPUComputePipeline;
  pDatAnalyticSurface: GPUComputePipeline;
  pDatAnalyticSurfaceApply: GPUComputePipeline;
}

export interface ClothPipelines {
  pClothStretch: GPUComputePipeline;
  pClothBend: GPUComputePipeline;
}

export interface TetPipelines {
  pTetSnh: GPUComputePipeline;
  pDatTet: GPUComputePipeline;
}

export interface SelfContactPipelines {
  bglPrefixSum: GPUBindGroupLayout;
  bglHashBuild: GPUBindGroupLayout;
  bglIndirectCtrl: GPUBindGroupLayout;
  bglCondUtils: GPUBindGroupLayout;
  bglDatPinSweep: GPUBindGroupLayout;
  pScanSingle2048: GPUComputePipeline;
  pScanBlocks: GPUComputePipeline;
  pScanBlockSums: GPUComputePipeline;
  pScanAddOffsets: GPUComputePipeline;
  pHashCenters: GPUComputePipeline;
  pHashKeys: GPUComputePipeline;
  pHashScatter: GPUComputePipeline;
  pQueryVt: GPUComputePipeline;
  pQueryEe: GPUComputePipeline;
  pContactVt: GPUComputePipeline;
  pContactEe: GPUComputePipeline;
  pDatVt: GPUComputePipeline;
  pDatEe: GPUComputePipeline;
  pDatPinSweepVt: GPUComputePipeline;
  pDatPinSweepEe: GPUComputePipeline;
  pDatPinSweepApply: GPUComputePipeline;
  pIndirectRefresh: GPUComputePipeline;
  pIndirectFinalizePairs: GPUComputePipeline;
  pCondZeroU32: GPUComputePipeline;
  pCondCopyVec4: GPUComputePipeline;
}

export interface TriMeshPipelines {
  pBvhTriMesh: GPUComputePipeline;
}

export interface SkinningPipelines {
  bglSkinNormals: GPUBindGroupLayout;
  pSkinVisual: GPUComputePipeline;
  pSkinNormZero: GPUComputePipeline;
  pSkinNormAccum: GPUComputePipeline;
  pSkinNormNormalize: GPUComputePipeline;
}

export interface TelemetryPipelines {
  pBodyTelemetry: GPUComputePipeline;
}

export interface RigidPipelines {
  bglBroadphase: GPUBindGroupLayout;
  pPredict: GPUComputePipeline;
  pJointAngles: GPUComputePipeline;
  pInertiaForce: GPUComputePipeline;
  pJointForces: GPUComputePipeline;
  pSyncShapes: GPUComputePipeline;
  pPlaneContacts: GPUComputePipeline;
  pBroadphaseClear: GPUComputePipeline;
  pBroadphaseShapes: GPUComputePipeline;
  pBroadphaseColliders: GPUComputePipeline;
  pBroadphaseFinalize: GPUComputePipeline;
  pNarrowphase: GPUComputePipeline;
  pNarrowphaseFinalize: GPUComputePipeline;
  pContactsEval: GPUComputePipeline;
  pDeformableCoupling: GPUComputePipeline;
  pAttachments: GPUComputePipeline;
  pDatTruncate: GPUComputePipeline;
  pWakeShapes: GPUComputePipeline;
  pWakeAttachments: GPUComputePipeline;
  pStepStart: GPUComputePipeline;
  pTransportGrad: GPUComputePipeline;
  pAccumSq: GPUComputePipeline;
  pBuildFeatures: GPUComputePipeline;
  pPreSingleWg: GPUComputePipeline;
  pNnEncode: GPUComputePipeline;
  pNnUpdate: GPUComputePipeline;
  pNnScale: GPUComputePipeline;
  pApplyCheck: GPUComputePipeline;
  pCommitHistory: GPUComputePipeline;
  pApplyCommitSingleWg: GPUComputePipeline;
  pFinalize: GPUComputePipeline;
}

interface DeviceCacheEntry {
  coreFp32?: CorePipelines;
  coreFp32Promise?: Promise<CorePipelines>;
  coreF16?: CorePipelines;
  coreF16Promise?: Promise<CorePipelines>;
  cloth?: ClothPipelines;
  clothPromise?: Promise<ClothPipelines>;
  tet?: TetPipelines;
  tetPromise?: Promise<TetPipelines>;
  selfContact?: SelfContactPipelines;
  selfContactPromise?: Promise<SelfContactPipelines>;
  trimesh?: TriMeshPipelines;
  trimeshPromise?: Promise<TriMeshPipelines>;
  skinning?: SkinningPipelines;
  skinningPromise?: Promise<SkinningPipelines>;
  telemetry?: TelemetryPipelines;
  telemetryPromise?: Promise<TelemetryPipelines>;
  analyticSurface?: AnalyticSurfacePipelines;
  analyticSurfacePromise?: Promise<AnalyticSurfacePipelines>;
  rigidFp32?: RigidPipelines;
  rigidFp32Promise?: Promise<RigidPipelines>;
  rigidF16?: RigidPipelines;
  rigidF16Promise?: Promise<RigidPipelines>;
  modules: Map<string, GPUShaderModule>;
}

const deviceCache = new WeakMap<GPUDevice, DeviceCacheEntry>();

function getEntry(device: GPUDevice): DeviceCacheEntry {
  let entry = deviceCache.get(device);
  if (!entry) {
    entry = { modules: new Map() };
    deviceCache.set(device, entry);
  }
  return entry;
}

function getMod(device: GPUDevice, entry: DeviceCacheEntry, label: string, code: string): GPUShaderModule {
  let mod = entry.modules.get(label);
  if (!mod) {
    mod = device.createShaderModule({ label, code });
    entry.modules.set(label, mod);
  }
  return mod;
}

function mkBgl(
  device: GPUDevice,
  label: string,
  types: GPUBufferBindingType[],
): { bgl: GPUBindGroupLayout; pl: GPUPipelineLayout } {
  const bgl = device.createBindGroupLayout({
    label,
    entries: types.map((type, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    })),
  });
  const pl = device.createPipelineLayout({ label: `${label}:pl`, bindGroupLayouts: [bgl] });
  return { bgl, pl };
}

function mkAsync(
  device: GPUDevice,
  entry: DeviceCacheEntry,
  label: string,
  code: string,
  entryPoint: string,
  layout: GPUPipelineLayout | 'auto' = 'auto',
): Promise<GPUComputePipeline> {
  const module = getMod(device, entry, label, code);
  return device.createComputePipelineAsync({
    label: `${label}:${entryPoint}`,
    layout,
    compute: { module, entryPoint },
  });
}

function mkSync(
  device: GPUDevice,
  entry: DeviceCacheEntry,
  label: string,
  code: string,
  entryPoint: string,
  layout: GPUPipelineLayout | 'auto' = 'auto',
): GPUComputePipeline {
  const module = getMod(device, entry, label, code);
  return device.createComputePipeline({
    label: `${label}:${entryPoint}`,
    layout,
    compute: { module, entryPoint },
  });
}

export async function getCorePipelinesAsync(
  device: GPUDevice,
  precision: 'fp32' | 'f16',
): Promise<CorePipelines> {
  const entry = getEntry(device);
  const existing = precision === 'f16' ? entry.coreF16 : entry.coreFp32;
  if (existing) return existing;
  const inflight = precision === 'f16' ? entry.coreF16Promise : entry.coreFp32Promise;
  if (inflight) return inflight;

  const p = (async (): Promise<CorePipelines> => {
    const predictLayout = mkBgl(device, 'bgl-predict', [
      'uniform', 'storage', 'storage', 'storage', 'storage', 'storage',
      'read-only-storage', 'read-only-storage', 'storage',
    ]);
    const gatherLayout = mkBgl(device, 'bgl-gather', [
      'uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage',
      'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage',
      'read-only-storage',
    ]);
    const nnRedLayout = mkBgl(device, 'bgl-nnReduce', [
      'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage',
      'read-only-storage',
    ]);
    const expLayout = mkBgl(device, 'bgl-export', [
      'uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage',
      'storage', 'storage', 'storage', 'read-only-storage',
    ]);
    const patchLayout = mkBgl(device, 'bgl-vertexPatch', [
      'uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage',
    ]);

    const encLabel = precision === 'f16' ? 'nnEncodeF16' : 'nnEncode';
    const encCode = precision === 'f16' ? nnEncodeF16Wgsl : nnEncodeWgsl;
    const updLabel = precision === 'f16' ? 'nnUpdateF16' : 'nnUpdate';
    const updCode = precision === 'f16' ? nnUpdateF16Wgsl : nnUpdateWgsl;

    const [
      pPredict,
      pFinalize,
      pVertexBase,
      pGatherGrad,
      pGatherGradPair,
      pConstraints,
      pNnReducePeak,
      pNnReduceSq,
      pNnReduceFinalize,
      pNnReducePerGroup,
      pNnEncode,
      pNnUpdate,
      pNnScaleHead,
      pNnProposeCommitNoDat,
      pNnProposeDatInit,
      pDatInit,
      pDatCommit,
      pExportPack,
      pExportNormals,
      pExportNormalize,
      pApplyVertexPatches,
      pApplyRangeImpulse,
      pApplyRangeFlags,
      pReduceBodyAabbs,
      pCullBodyBroadphase,
      pApplyBroadphaseWake,
      pWakeNeighbors,
    ] = await Promise.all([
      mkAsync(device, entry, 'predict', predictWgsl, 'predict_step', predictLayout.pl),
      mkAsync(device, entry, 'predict', predictWgsl, 'finalize_step', predictLayout.pl),
      mkAsync(device, entry, 'energyVertex', energyVertexWgsl, 'vertex_base_grad'),
      mkAsync(device, entry, 'gatherGrad', gatherGradWgsl, 'gather_corner_grad', gatherLayout.pl),
      mkAsync(device, entry, 'gatherGrad', gatherGradWgsl, 'gather_corner_grad_pair', gatherLayout.pl),
      mkAsync(device, entry, 'energyConstraints', energyConstraintsWgsl, 'eval_constraints'),
      mkAsync(device, entry, 'nnReduce', nnReduceWgsl, 'nn_reduce_peak', nnRedLayout.pl),
      mkAsync(device, entry, 'nnReduce', nnReduceWgsl, 'nn_reduce_sq', nnRedLayout.pl),
      mkAsync(device, entry, 'nnReduce', nnReduceWgsl, 'nn_reduce_finalize', nnRedLayout.pl),
      mkAsync(device, entry, 'nnReduce', nnReduceWgsl, 'nn_reduce_per_group', nnRedLayout.pl),
      mkAsync(device, entry, encLabel, encCode, 'nn_encode'),
      mkAsync(device, entry, updLabel, updCode, 'nn_update'),
      mkAsync(device, entry, 'nnFinish', nnFinishWgsl, 'nn_scale_head'),
      mkAsync(device, entry, 'nnProposeCommitNoDat', nnProposeCommitNoDatWgsl, 'nn_propose_commit_nodat'),
      mkAsync(device, entry, 'nnProposeDatInit', nnProposeDatInitWgsl, 'nn_propose_dat_init'),
      mkAsync(device, entry, 'datInit', datInitWgsl, 'dat_init'),
      mkAsync(device, entry, 'datCommit', datCommitWgsl, 'dat_apply_commit'),
      mkAsync(device, entry, 'renderExport', renderExportWgsl, 'export_pack_pos_and_zero_norm', expLayout.pl),
      mkAsync(device, entry, 'renderExport', renderExportWgsl, 'export_accum_face_normals', expLayout.pl),
      mkAsync(device, entry, 'renderExport', renderExportWgsl, 'export_normalize_normals', expLayout.pl),
      mkAsync(device, entry, 'vertexPatch', vertexPatchWgsl, 'apply_vertex_patches', patchLayout.pl),
      mkAsync(device, entry, 'vertexPatch', vertexPatchWgsl, 'apply_range_impulse', patchLayout.pl),
      mkAsync(device, entry, 'vertexPatch', vertexPatchWgsl, 'apply_range_flags', patchLayout.pl),
      mkAsync(device, entry, 'bodyAabbReduce', bodyAabbReduceWgsl, 'reduce_body_aabbs'),
      mkAsync(device, entry, 'bodyBroadphaseCull', bodyBroadphaseCullWgsl, 'cull_body_broadphase'),
      mkAsync(device, entry, 'bodyBroadphaseWake', bodyBroadphaseWakeWgsl, 'apply_broadphase_wake'),
      mkAsync(device, entry, 'bodyWakeNeighbors', bodyWakeNeighborsWgsl, 'wake_overlapping_body'),
    ]);

    const built: CorePipelines = {
      bglPredict: predictLayout.bgl,
      bglGather: gatherLayout.bgl,
      bglNnReduce: nnRedLayout.bgl,
      bglExport: expLayout.bgl,
      bglVertexPatch: patchLayout.bgl,
      pPredict,
      pFinalize,
      pVertexBase,
      pGatherGrad,
      pGatherGradPair,
      pConstraints,
      pNnReducePeak,
      pNnReduceSq,
      pNnReduceFinalize,
      pNnReducePerGroup,
      pNnEncode,
      pNnUpdate,
      pNnScaleHead,
      pNnProposeCommitNoDat,
      pNnProposeDatInit,
      pDatInit,
      pDatCommit,
      pExportPack,
      pExportNormals,
      pExportNormalize,
      pApplyVertexPatches,
      pApplyRangeImpulse,
      pApplyRangeFlags,
      pReduceBodyAabbs,
      pCullBodyBroadphase,
      pApplyBroadphaseWake,
      pWakeNeighbors,
    };
    if (precision === 'f16') entry.coreF16 = built;
    else entry.coreFp32 = built;
    return built;
  })();

  if (precision === 'f16') entry.coreF16Promise = p;
  else entry.coreFp32Promise = p;
  return p;
}

export function getAnalyticSurfacePipelinesSync(device: GPUDevice): AnalyticSurfacePipelines {
  const entry = getEntry(device);
  if (entry.analyticSurface) return entry.analyticSurface;
  const cullLayout = mkBgl(device, 'bgl-analyticSurfaceCull', [
    'uniform',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'storage',
    'storage',
    'read-only-storage',
  ]);
  const datSurfLayout = mkBgl(device, 'bgl-datAnalyticSurface', [
    'uniform',
    'read-only-storage',
    'storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'storage',
    'storage',
  ]);
  const built: AnalyticSurfacePipelines = {
    bglAnalyticSurfaceCull: cullLayout.bgl,
    bglDatAnalyticSurface: datSurfLayout.bgl,
    pAnalyticSurfaceCullReset: mkSync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_reset', cullLayout.pl),
    pAnalyticSurfaceCull: mkSync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull', cullLayout.pl),
    pAnalyticSurfaceCullFinalize: mkSync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_finalize', cullLayout.pl),
    pAnalyticSurfaceCullGate: mkSync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_gate', cullLayout.pl),
    pAnalyticSurfaceGrad: mkSync(device, entry, 'energyAnalyticSurface', energyAnalyticSurfaceWgsl, 'analytic_surface_grad'),
    pDatAnalyticSurface: mkSync(device, entry, 'datAnalyticSurface', datAnalyticSurfaceWgsl, 'dat_analytic_surface', datSurfLayout.pl),
    pDatAnalyticSurfaceApply: mkSync(device, entry, 'datAnalyticSurface', datAnalyticSurfaceWgsl, 'dat_analytic_surface_apply', datSurfLayout.pl),
  };
  entry.analyticSurface = built;
  return built;
}

export async function getAnalyticSurfacePipelinesAsync(device: GPUDevice): Promise<AnalyticSurfacePipelines> {
  const entry = getEntry(device);
  if (entry.analyticSurface) return entry.analyticSurface;
  if (entry.analyticSurfacePromise) return entry.analyticSurfacePromise;
  entry.analyticSurfacePromise = (async () => {
    const cullLayout = mkBgl(device, 'bgl-analyticSurfaceCull', [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
      'read-only-storage',
    ]);
    const datSurfLayout = mkBgl(device, 'bgl-datAnalyticSurface', [
      'uniform',
      'read-only-storage',
      'storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
    ]);
    const [
      pAnalyticSurfaceCullReset,
      pAnalyticSurfaceCull,
      pAnalyticSurfaceCullFinalize,
      pAnalyticSurfaceCullGate,
      pAnalyticSurfaceGrad,
      pDatAnalyticSurface,
      pDatAnalyticSurfaceApply,
    ] = await Promise.all([
      mkAsync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_reset', cullLayout.pl),
      mkAsync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull', cullLayout.pl),
      mkAsync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_finalize', cullLayout.pl),
      mkAsync(device, entry, 'analyticSurfaceCull', analyticSurfaceCullWgsl, 'analytic_surface_cull_gate', cullLayout.pl),
      mkAsync(device, entry, 'energyAnalyticSurface', energyAnalyticSurfaceWgsl, 'analytic_surface_grad'),
      mkAsync(device, entry, 'datAnalyticSurface', datAnalyticSurfaceWgsl, 'dat_analytic_surface', datSurfLayout.pl),
      mkAsync(device, entry, 'datAnalyticSurface', datAnalyticSurfaceWgsl, 'dat_analytic_surface_apply', datSurfLayout.pl),
    ]);
    const built: AnalyticSurfacePipelines = {
      bglAnalyticSurfaceCull: cullLayout.bgl,
      bglDatAnalyticSurface: datSurfLayout.bgl,
      pAnalyticSurfaceCullReset,
      pAnalyticSurfaceCull,
      pAnalyticSurfaceCullFinalize,
      pAnalyticSurfaceCullGate,
      pAnalyticSurfaceGrad,
      pDatAnalyticSurface,
      pDatAnalyticSurfaceApply,
    };
    entry.analyticSurface = built;
    return built;
  })();
  return entry.analyticSurfacePromise;
}

export function getClothPipelinesSync(device: GPUDevice): ClothPipelines {
  const entry = getEntry(device);
  if (entry.cloth) return entry.cloth;
  const built: ClothPipelines = {
    pClothStretch: mkSync(device, entry, 'energyCloth', energyClothWgsl, 'cloth_stretch_elements'),
    pClothBend: mkSync(device, entry, 'energyClothBend', energyClothBendWgsl, 'cloth_bend_elements'),
  };
  entry.cloth = built;
  return built;
}

export async function getClothPipelinesAsync(device: GPUDevice): Promise<ClothPipelines> {
  const entry = getEntry(device);
  if (entry.cloth) return entry.cloth;
  if (entry.clothPromise) return entry.clothPromise;
  entry.clothPromise = (async () => {
    const [pClothStretch, pClothBend] = await Promise.all([
      mkAsync(device, entry, 'energyCloth', energyClothWgsl, 'cloth_stretch_elements'),
      mkAsync(device, entry, 'energyClothBend', energyClothBendWgsl, 'cloth_bend_elements'),
    ]);
    entry.cloth = { pClothStretch, pClothBend };
    return entry.cloth;
  })();
  return entry.clothPromise;
}

export function getTetPipelinesSync(device: GPUDevice): TetPipelines {
  const entry = getEntry(device);
  if (entry.tet) return entry.tet;
  const built: TetPipelines = {
    pTetSnh: mkSync(device, entry, 'energyTet', energyTetWgsl, 'tet_snh_elements'),
    pDatTet: mkSync(device, entry, 'datTruncateTet', datTruncateTetWgsl, 'dat_tet_truncate'),
  };
  entry.tet = built;
  return built;
}

export async function getTetPipelinesAsync(device: GPUDevice): Promise<TetPipelines> {
  const entry = getEntry(device);
  if (entry.tet) return entry.tet;
  if (entry.tetPromise) return entry.tetPromise;
  entry.tetPromise = (async () => {
    const [pTetSnh, pDatTet] = await Promise.all([
      mkAsync(device, entry, 'energyTet', energyTetWgsl, 'tet_snh_elements'),
      mkAsync(device, entry, 'datTruncateTet', datTruncateTetWgsl, 'dat_tet_truncate'),
    ]);
    entry.tet = { pTetSnh, pDatTet };
    return entry.tet;
  })();
  return entry.tetPromise;
}

export function getSelfContactPipelinesSync(device: GPUDevice): SelfContactPipelines {
  const entry = getEntry(device);
  if (entry.selfContact) return entry.selfContact;
  const scanLayout = mkBgl(device, 'bgl-prefixSum', ['uniform', 'storage', 'storage', 'storage']);
  const hashLayout = mkBgl(device, 'bgl-hashBuild', [
    'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'storage',
  ]);
  const indLayout = mkBgl(device, 'bgl-indirectCtrl', [
    'uniform', 'storage', 'storage', 'storage', 'storage', 'storage',
  ]);
  const utilLayout = mkBgl(device, 'bgl-condUtils', [
    'uniform', 'storage', 'read-only-storage', 'storage',
  ]);
  const pinSweepLayout = mkBgl(device, 'bgl-datPinSweep', [
    'uniform', 'read-only-storage', 'storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage',
  ]);
  const built: SelfContactPipelines = {
    bglPrefixSum: scanLayout.bgl,
    bglHashBuild: hashLayout.bgl,
    bglIndirectCtrl: indLayout.bgl,
    bglCondUtils: utilLayout.bgl,
    bglDatPinSweep: pinSweepLayout.bgl,
    pScanSingle2048: mkSync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_single_2048', scanLayout.pl),
    pScanBlocks: mkSync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_blocks', scanLayout.pl),
    pScanBlockSums: mkSync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_block_sums', scanLayout.pl),
    pScanAddOffsets: mkSync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_add_offsets', scanLayout.pl),
    pHashCenters: mkSync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_centers_extent', hashLayout.pl),
    pHashKeys: mkSync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_keys_histogram', hashLayout.pl),
    pHashScatter: mkSync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_scatter', hashLayout.pl),
    pQueryVt: mkSync(device, entry, 'spatialHashQueryVt', spatialHashQueryVtWgsl, 'query_vt'),
    pQueryEe: mkSync(device, entry, 'spatialHashQueryEe', spatialHashQueryEeWgsl, 'query_ee'),
    pContactVt: mkSync(device, entry, 'energyContactVt', energyContactVtWgsl, 'cloth_vt_gradient'),
    pContactEe: mkSync(device, entry, 'energyContactEe', energyContactEeWgsl, 'cloth_ee_gradient'),
    pDatVt: mkSync(device, entry, 'datTruncateVt', datTruncateVtWgsl, 'dat_vt_truncate'),
    pDatEe: mkSync(device, entry, 'datTruncateEe', datTruncateEeWgsl, 'dat_ee_truncate'),
    pDatPinSweepVt: mkSync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_vt', pinSweepLayout.pl),
    pDatPinSweepEe: mkSync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_ee', pinSweepLayout.pl),
    pDatPinSweepApply: mkSync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_apply', pinSweepLayout.pl),
    pIndirectRefresh: mkSync(device, entry, 'indirectCtrl', indirectCtrlWgsl, 'prepare_refresh_indirect', indLayout.pl),
    pIndirectFinalizePairs: mkSync(device, entry, 'indirectCtrl', indirectCtrlWgsl, 'finalize_pair_indirect', indLayout.pl),
    pCondZeroU32: mkSync(device, entry, 'condUtils', condUtilsWgsl, 'cond_zero_u32', utilLayout.pl),
    pCondCopyVec4: mkSync(device, entry, 'condUtils', condUtilsWgsl, 'cond_copy_vec4', utilLayout.pl),
  };
  entry.selfContact = built;
  return built;
}

export async function getSelfContactPipelinesAsync(device: GPUDevice): Promise<SelfContactPipelines> {
  const entry = getEntry(device);
  if (entry.selfContact) return entry.selfContact;
  if (entry.selfContactPromise) return entry.selfContactPromise;
  entry.selfContactPromise = (async () => {
    const scanLayout = mkBgl(device, 'bgl-prefixSum', ['uniform', 'storage', 'storage', 'storage']);
    const hashLayout = mkBgl(device, 'bgl-hashBuild', [
      'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'storage',
    ]);
    const indLayout = mkBgl(device, 'bgl-indirectCtrl', [
      'uniform', 'storage', 'storage', 'storage', 'storage', 'storage',
    ]);
    const utilLayout = mkBgl(device, 'bgl-condUtils', [
      'uniform', 'storage', 'read-only-storage', 'storage',
    ]);
    const pinSweepLayout = mkBgl(device, 'bgl-datPinSweep', [
      'uniform', 'read-only-storage', 'storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage',
    ]);
    const [
      pScanSingle2048,
      pScanBlocks,
      pScanBlockSums,
      pScanAddOffsets,
      pHashCenters,
      pHashKeys,
      pHashScatter,
      pQueryVt,
      pQueryEe,
      pContactVt,
      pContactEe,
      pDatVt,
      pDatEe,
      pDatPinSweepVt,
      pDatPinSweepEe,
      pDatPinSweepApply,
      pIndirectRefresh,
      pIndirectFinalizePairs,
      pCondZeroU32,
      pCondCopyVec4,
    ] = await Promise.all([
      mkAsync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_single_2048', scanLayout.pl),
      mkAsync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_blocks', scanLayout.pl),
      mkAsync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_block_sums', scanLayout.pl),
      mkAsync(device, entry, 'prefixSum', prefixSumWgsl, 'scan_add_offsets', scanLayout.pl),
      mkAsync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_centers_extent', hashLayout.pl),
      mkAsync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_keys_histogram', hashLayout.pl),
      mkAsync(device, entry, 'spatialHashBuild', spatialHashBuildWgsl, 'hash_scatter', hashLayout.pl),
      mkAsync(device, entry, 'spatialHashQueryVt', spatialHashQueryVtWgsl, 'query_vt'),
      mkAsync(device, entry, 'spatialHashQueryEe', spatialHashQueryEeWgsl, 'query_ee'),
      mkAsync(device, entry, 'energyContactVt', energyContactVtWgsl, 'cloth_vt_gradient'),
      mkAsync(device, entry, 'energyContactEe', energyContactEeWgsl, 'cloth_ee_gradient'),
      mkAsync(device, entry, 'datTruncateVt', datTruncateVtWgsl, 'dat_vt_truncate'),
      mkAsync(device, entry, 'datTruncateEe', datTruncateEeWgsl, 'dat_ee_truncate'),
      mkAsync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_vt', pinSweepLayout.pl),
      mkAsync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_ee', pinSweepLayout.pl),
      mkAsync(device, entry, 'datPinSweep', datPinSweepWgsl, 'dat_pin_sweep_apply', pinSweepLayout.pl),
      mkAsync(device, entry, 'indirectCtrl', indirectCtrlWgsl, 'prepare_refresh_indirect', indLayout.pl),
      mkAsync(device, entry, 'indirectCtrl', indirectCtrlWgsl, 'finalize_pair_indirect', indLayout.pl),
      mkAsync(device, entry, 'condUtils', condUtilsWgsl, 'cond_zero_u32', utilLayout.pl),
      mkAsync(device, entry, 'condUtils', condUtilsWgsl, 'cond_copy_vec4', utilLayout.pl),
    ]);
    entry.selfContact = {
      bglPrefixSum: scanLayout.bgl,
      bglHashBuild: hashLayout.bgl,
      bglIndirectCtrl: indLayout.bgl,
      bglCondUtils: utilLayout.bgl,
      bglDatPinSweep: pinSweepLayout.bgl,
      pScanSingle2048,
      pScanBlocks,
      pScanBlockSums,
      pScanAddOffsets,
      pHashCenters,
      pHashKeys,
      pHashScatter,
      pQueryVt,
      pQueryEe,
      pContactVt,
      pContactEe,
      pDatVt,
      pDatEe,
      pDatPinSweepVt,
      pDatPinSweepEe,
      pDatPinSweepApply,
      pIndirectRefresh,
      pIndirectFinalizePairs,
      pCondZeroU32,
      pCondCopyVec4,
    };
    return entry.selfContact;
  })();
  return entry.selfContactPromise;
}

export function getTriMeshPipelinesSync(device: GPUDevice): TriMeshPipelines {
  const entry = getEntry(device);
  if (entry.trimesh) return entry.trimesh;
  const built: TriMeshPipelines = {
    pBvhTriMesh: mkSync(device, entry, 'bvhTrimesh', bvhTrimeshWgsl, 'trimesh_bvh_contact'),
  };
  entry.trimesh = built;
  return built;
}

export async function getTriMeshPipelinesAsync(device: GPUDevice): Promise<TriMeshPipelines> {
  const entry = getEntry(device);
  if (entry.trimesh) return entry.trimesh;
  if (entry.trimeshPromise) return entry.trimeshPromise;
  entry.trimeshPromise = (async () => {
    const pBvhTriMesh = await mkAsync(device, entry, 'bvhTrimesh', bvhTrimeshWgsl, 'trimesh_bvh_contact');
    entry.trimesh = { pBvhTriMesh };
    return entry.trimesh;
  })();
  return entry.trimeshPromise;
}

export function getSkinningPipelinesSync(device: GPUDevice): SkinningPipelines {
  const entry = getEntry(device);
  if (entry.skinning) return entry.skinning;
  const skinNormLayout = mkBgl(device, 'bgl-skinNormals', [
    'uniform', 'read-only-storage', 'read-only-storage', 'storage',
  ]);
  const built: SkinningPipelines = {
    bglSkinNormals: skinNormLayout.bgl,
    pSkinVisual: mkSync(device, entry, 'renderSkin', renderSkinWgsl, 'skin_visual_mesh'),
    pSkinNormZero: mkSync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_zero', skinNormLayout.pl),
    pSkinNormAccum: mkSync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_accum', skinNormLayout.pl),
    pSkinNormNormalize: mkSync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_normalize', skinNormLayout.pl),
  };
  entry.skinning = built;
  return built;
}

export async function getSkinningPipelinesAsync(device: GPUDevice): Promise<SkinningPipelines> {
  const entry = getEntry(device);
  if (entry.skinning) return entry.skinning;
  if (entry.skinningPromise) return entry.skinningPromise;
  entry.skinningPromise = (async () => {
    const skinNormLayout = mkBgl(device, 'bgl-skinNormals', [
      'uniform', 'read-only-storage', 'read-only-storage', 'storage',
    ]);
    const [pSkinVisual, pSkinNormZero, pSkinNormAccum, pSkinNormNormalize] = await Promise.all([
      mkAsync(device, entry, 'renderSkin', renderSkinWgsl, 'skin_visual_mesh'),
      mkAsync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_zero', skinNormLayout.pl),
      mkAsync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_accum', skinNormLayout.pl),
      mkAsync(device, entry, 'skinNormals', skinNormalsWgsl, 'skin_norm_normalize', skinNormLayout.pl),
    ]);
    entry.skinning = {
      bglSkinNormals: skinNormLayout.bgl,
      pSkinVisual,
      pSkinNormZero,
      pSkinNormAccum,
      pSkinNormNormalize,
    };
    return entry.skinning;
  })();
  return entry.skinningPromise;
}

export function getTelemetryPipelinesSync(device: GPUDevice): TelemetryPipelines {
  const entry = getEntry(device);
  if (entry.telemetry) return entry.telemetry;
  const built: TelemetryPipelines = {
    pBodyTelemetry: mkSync(device, entry, 'bodyTelemetry', bodyTelemetryWgsl, 'reduce_body_telemetry'),
  };
  entry.telemetry = built;
  return built;
}

export async function getTelemetryPipelinesAsync(device: GPUDevice): Promise<TelemetryPipelines> {
  const entry = getEntry(device);
  if (entry.telemetry) return entry.telemetry;
  if (entry.telemetryPromise) return entry.telemetryPromise;
  entry.telemetryPromise = (async () => {
    const pBodyTelemetry = await mkAsync(device, entry, 'bodyTelemetry', bodyTelemetryWgsl, 'reduce_body_telemetry');
    entry.telemetry = { pBodyTelemetry };
    return entry.telemetry;
  })();
  return entry.telemetryPromise;
}

export function getRigidPipelinesSync(
  device: GPUDevice,
  precision: 'fp32' | 'f16' = 'fp32',
): RigidPipelines {
  const entry = getEntry(device);
  const existing = precision === 'f16' ? entry.rigidF16 : entry.rigidFp32;
  if (existing) return existing;
  const bpLayout = mkBgl(device, 'bgl-rigidBroadphase', [
    'uniform',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'read-only-storage',
    'storage',
    'storage',
    'storage',
  ]);
  const encLabel = precision === 'f16' ? 'rigidNnEncodeF16' : 'rigidNnEncode';
  const encCode = precision === 'f16' ? rigidNnEncodeF16Wgsl : rigidNnEncodeWgsl;
  const updLabel = precision === 'f16' ? 'rigidNnUpdateF16' : 'rigidNnUpdate';
  const updCode = precision === 'f16' ? rigidNnUpdateF16Wgsl : rigidNnUpdateWgsl;
  const sclLabel = precision === 'f16' ? 'rigidNnScaleF16' : 'rigidNnScale';
  const sclCode = precision === 'f16' ? rigidNnScaleF16Wgsl : rigidNnScaleWgsl;
  const built: RigidPipelines = {
    bglBroadphase: bpLayout.bgl,
    pPredict: mkSync(device, entry, 'rigidPredict', rigidPredictWgsl, 'rigid_predict'),
    pJointAngles: mkSync(device, entry, 'rigidJointAngles', rigidJointAnglesWgsl, 'rigid_update_joint_angles'),
    pInertiaForce: mkSync(device, entry, 'rigidForces', rigidForcesWgsl, 'rigid_inertia_force'),
    pJointForces: mkSync(device, entry, 'rigidJoints', rigidJointsWgsl, 'rigid_joint_forces'),
    pSyncShapes: mkSync(device, entry, 'rigidSyncShapes', rigidSyncShapesWgsl, 'rigid_sync_shapes'),
    pPlaneContacts: mkSync(device, entry, 'rigidPlaneContacts', rigidPlaneContactsWgsl, 'rigid_plane_contacts'),
    pBroadphaseClear: mkSync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_clear', bpLayout.pl),
    pBroadphaseShapes: mkSync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_shapes', bpLayout.pl),
    pBroadphaseColliders: mkSync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_colliders', bpLayout.pl),
    pBroadphaseFinalize: mkSync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_finalize', bpLayout.pl),
    pNarrowphase: mkSync(device, entry, 'rigidNarrowphase', rigidNarrowphaseWgsl, 'rigid_narrowphase'),
    pNarrowphaseFinalize: mkSync(device, entry, 'rigidNarrowphase', rigidNarrowphaseWgsl, 'rigid_narrowphase_finalize'),
    pContactsEval: mkSync(device, entry, 'rigidContactsEval', rigidContactsEvalWgsl, 'rigid_contacts_eval'),
    pDeformableCoupling: mkSync(device, entry, 'rigidCoupling', rigidCouplingWgsl, 'rigid_deformable_contacts'),
    pAttachments: mkSync(device, entry, 'rigidAttachments', rigidAttachmentsWgsl, 'rigid_attachment_forces'),
    pDatTruncate: mkSync(device, entry, 'rigidDatTruncate', rigidDatTruncateWgsl, 'rigid_dat_truncate'),
    pWakeShapes: mkSync(device, entry, 'rigidWakeShapes', rigidWakeShapesWgsl, 'rigid_wake_shapes'),
    pWakeAttachments: mkSync(device, entry, 'rigidWakeAttachments', rigidWakeAttachmentsWgsl, 'rigid_wake_attachments'),
    pStepStart: mkSync(device, entry, 'rigidNnStepStart', rigidNnStepStartWgsl, 'rigid_step_start_history'),
    pTransportGrad: mkSync(device, entry, 'rigidNnTransportGrad', rigidNnTransportGradWgsl, 'rigid_transport_and_grad'),
    pAccumSq: mkSync(device, entry, 'rigidNnAccumSq', rigidNnAccumSqWgsl, 'rigid_accum_sq'),
    pBuildFeatures: mkSync(device, entry, 'rigidNnFeatures', rigidNnFeaturesWgsl, 'rigid_build_features'),
    pPreSingleWg: mkSync(device, entry, 'rigidNnPreSingleWg', rigidNnPreSingleWgWgsl, 'rigid_pre_single_wg'),
    pNnEncode: mkSync(device, entry, encLabel, encCode, 'rigid_nn_encode'),
    pNnUpdate: mkSync(device, entry, updLabel, updCode, 'rigid_nn_update'),
    pNnScale: mkSync(device, entry, sclLabel, sclCode, 'rigid_nn_scale'),
    pApplyCheck: mkSync(device, entry, 'rigidApply', rigidApplyWgsl, 'rigid_apply_and_check'),
    pCommitHistory: mkSync(device, entry, 'rigidCommit', rigidCommitWgsl, 'rigid_commit_history'),
    pApplyCommitSingleWg: mkSync(device, entry, 'rigidApplyCommitSingleWg', rigidApplyCommitSingleWgWgsl, 'rigid_apply_commit_single_wg'),
    pFinalize: mkSync(device, entry, 'rigidFinalize', rigidFinalizeWgsl, 'rigid_finalize'),
  };
  if (precision === 'f16') entry.rigidF16 = built;
  else entry.rigidFp32 = built;
  return built;
}

export async function getRigidPipelinesAsync(
  device: GPUDevice,
  precision: 'fp32' | 'f16' = 'fp32',
): Promise<RigidPipelines> {
  const entry = getEntry(device);
  const existing = precision === 'f16' ? entry.rigidF16 : entry.rigidFp32;
  if (existing) return existing;
  const inflight = precision === 'f16' ? entry.rigidF16Promise : entry.rigidFp32Promise;
  if (inflight) return inflight;
  const p = (async () => {
    const bpLayout = mkBgl(device, 'bgl-rigidBroadphase', [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
      'storage',
    ]);
    const encLabel = precision === 'f16' ? 'rigidNnEncodeF16' : 'rigidNnEncode';
    const encCode = precision === 'f16' ? rigidNnEncodeF16Wgsl : rigidNnEncodeWgsl;
    const updLabel = precision === 'f16' ? 'rigidNnUpdateF16' : 'rigidNnUpdate';
    const updCode = precision === 'f16' ? rigidNnUpdateF16Wgsl : rigidNnUpdateWgsl;
    const sclLabel = precision === 'f16' ? 'rigidNnScaleF16' : 'rigidNnScale';
    const sclCode = precision === 'f16' ? rigidNnScaleF16Wgsl : rigidNnScaleWgsl;
    const [
      pPredict,
      pJointAngles,
      pInertiaForce,
      pJointForces,
      pSyncShapes,
      pPlaneContacts,
      pBroadphaseClear,
      pBroadphaseShapes,
      pBroadphaseColliders,
      pBroadphaseFinalize,
      pNarrowphase,
      pNarrowphaseFinalize,
      pContactsEval,
      pDeformableCoupling,
      pAttachments,
      pDatTruncate,
      pWakeShapes,
      pWakeAttachments,
      pStepStart,
      pTransportGrad,
      pAccumSq,
      pBuildFeatures,
      pPreSingleWg,
      pNnEncode,
      pNnUpdate,
      pNnScale,
      pApplyCheck,
      pCommitHistory,
      pApplyCommitSingleWg,
      pFinalize,
    ] = await Promise.all([
      mkAsync(device, entry, 'rigidPredict', rigidPredictWgsl, 'rigid_predict'),
      mkAsync(device, entry, 'rigidJointAngles', rigidJointAnglesWgsl, 'rigid_update_joint_angles'),
      mkAsync(device, entry, 'rigidForces', rigidForcesWgsl, 'rigid_inertia_force'),
      mkAsync(device, entry, 'rigidJoints', rigidJointsWgsl, 'rigid_joint_forces'),
      mkAsync(device, entry, 'rigidSyncShapes', rigidSyncShapesWgsl, 'rigid_sync_shapes'),
      mkAsync(device, entry, 'rigidPlaneContacts', rigidPlaneContactsWgsl, 'rigid_plane_contacts'),
      mkAsync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_clear', bpLayout.pl),
      mkAsync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_shapes', bpLayout.pl),
      mkAsync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_colliders', bpLayout.pl),
      mkAsync(device, entry, 'rigidBroadphase', rigidBroadphaseWgsl, 'rigid_broadphase_finalize', bpLayout.pl),
      mkAsync(device, entry, 'rigidNarrowphase', rigidNarrowphaseWgsl, 'rigid_narrowphase'),
      mkAsync(device, entry, 'rigidNarrowphase', rigidNarrowphaseWgsl, 'rigid_narrowphase_finalize'),
      mkAsync(device, entry, 'rigidContactsEval', rigidContactsEvalWgsl, 'rigid_contacts_eval'),
      mkAsync(device, entry, 'rigidCoupling', rigidCouplingWgsl, 'rigid_deformable_contacts'),
      mkAsync(device, entry, 'rigidAttachments', rigidAttachmentsWgsl, 'rigid_attachment_forces'),
      mkAsync(device, entry, 'rigidDatTruncate', rigidDatTruncateWgsl, 'rigid_dat_truncate'),
      mkAsync(device, entry, 'rigidWakeShapes', rigidWakeShapesWgsl, 'rigid_wake_shapes'),
      mkAsync(device, entry, 'rigidWakeAttachments', rigidWakeAttachmentsWgsl, 'rigid_wake_attachments'),
      mkAsync(device, entry, 'rigidNnStepStart', rigidNnStepStartWgsl, 'rigid_step_start_history'),
      mkAsync(device, entry, 'rigidNnTransportGrad', rigidNnTransportGradWgsl, 'rigid_transport_and_grad'),
      mkAsync(device, entry, 'rigidNnAccumSq', rigidNnAccumSqWgsl, 'rigid_accum_sq'),
      mkAsync(device, entry, 'rigidNnFeatures', rigidNnFeaturesWgsl, 'rigid_build_features'),
      mkAsync(device, entry, 'rigidNnPreSingleWg', rigidNnPreSingleWgWgsl, 'rigid_pre_single_wg'),
      mkAsync(device, entry, encLabel, encCode, 'rigid_nn_encode'),
      mkAsync(device, entry, updLabel, updCode, 'rigid_nn_update'),
      mkAsync(device, entry, sclLabel, sclCode, 'rigid_nn_scale'),
      mkAsync(device, entry, 'rigidApply', rigidApplyWgsl, 'rigid_apply_and_check'),
      mkAsync(device, entry, 'rigidCommit', rigidCommitWgsl, 'rigid_commit_history'),
      mkAsync(device, entry, 'rigidApplyCommitSingleWg', rigidApplyCommitSingleWgWgsl, 'rigid_apply_commit_single_wg'),
      mkAsync(device, entry, 'rigidFinalize', rigidFinalizeWgsl, 'rigid_finalize'),
    ]);
    const built: RigidPipelines = {
      bglBroadphase: bpLayout.bgl,
      pPredict,
      pJointAngles,
      pInertiaForce,
      pJointForces,
      pSyncShapes,
      pPlaneContacts,
      pBroadphaseClear,
      pBroadphaseShapes,
      pBroadphaseColliders,
      pBroadphaseFinalize,
      pNarrowphase,
      pNarrowphaseFinalize,
      pContactsEval,
      pDeformableCoupling,
      pAttachments,
      pDatTruncate,
      pWakeShapes,
      pWakeAttachments,
      pStepStart,
      pTransportGrad,
      pAccumSq,
      pBuildFeatures,
      pPreSingleWg,
      pNnEncode,
      pNnUpdate,
      pNnScale,
      pApplyCheck,
      pCommitHistory,
      pApplyCommitSingleWg,
      pFinalize,
    };
    if (precision === 'f16') entry.rigidF16 = built;
    else entry.rigidFp32 = built;
    return built;
  })();
  if (precision === 'f16') entry.rigidF16Promise = p;
  else entry.rigidFp32Promise = p;
  return p;
}

export async function preloadPipelineGroups(
  device: GPUDevice,
  groups: readonly PipelineGroupName[],
  precision: 'fp32' | 'f16' = 'fp32',
): Promise<void> {
  const tasks: Promise<unknown>[] = [];
  for (const g of groups) {
    if (g === 'cloth') tasks.push(getClothPipelinesAsync(device));
    else if (g === 'tet') tasks.push(getTetPipelinesAsync(device));
    else if (g === 'selfContact') tasks.push(getSelfContactPipelinesAsync(device));
    else if (g === 'trimesh') tasks.push(getTriMeshPipelinesAsync(device));
    else if (g === 'skinning') tasks.push(getSkinningPipelinesAsync(device));
    else if (g === 'telemetry') tasks.push(getTelemetryPipelinesAsync(device));
    else if (g === 'analyticSurface') tasks.push(getAnalyticSurfacePipelinesAsync(device));
    else if (g === 'rigid') tasks.push(getRigidPipelinesAsync(device, precision));
  }
  await Promise.all(tasks);
}

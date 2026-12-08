/**
 * Per-GPUDevice asynchronous & lazy compute pipeline cache for `nedo-web-sim`.
 *
 * - Compiles shaders in parallel via `device.createComputePipelineAsync()` during `createWorld()`.
 * - Lazily compiles optional feature groups (`cloth`, `tet`, `selfContact`, `trimesh`, `skinning`, `telemetry`)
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
import datCommitWgsl from './shaders/datCommit.wgsl?raw';
import indirectCtrlWgsl from './shaders/indirectCtrl.wgsl?raw';
import condUtilsWgsl from './shaders/condUtils.wgsl?raw';
import renderExportWgsl from './shaders/renderExport.wgsl?raw';
import renderSkinWgsl from './shaders/renderSkin.wgsl?raw';
import skinNormalsWgsl from './shaders/skinNormals.wgsl?raw';
import vertexPatchWgsl from './shaders/vertexPatch.wgsl?raw';
import bodyTelemetryWgsl from './shaders/bodyTelemetry.wgsl?raw';

export type PipelineGroupName = 'cloth' | 'tet' | 'selfContact' | 'trimesh' | 'skinning' | 'telemetry';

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
    ]);
    const nnRedLayout = mkBgl(device, 'bgl-nnReduce', [
      'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage',
    ]);
    const expLayout = mkBgl(device, 'bgl-export', [
      'uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage',
      'storage', 'storage', 'storage',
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
    };
    if (precision === 'f16') entry.coreF16 = built;
    else entry.coreFp32 = built;
    return built;
  })();

  if (precision === 'f16') entry.coreF16Promise = p;
  else entry.coreFp32Promise = p;
  return p;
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
    'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage',
  ]);
  const indLayout = mkBgl(device, 'bgl-indirectCtrl', [
    'uniform', 'storage', 'storage', 'storage', 'storage', 'storage',
  ]);
  const utilLayout = mkBgl(device, 'bgl-condUtils', [
    'uniform', 'storage', 'read-only-storage', 'storage',
  ]);
  const built: SelfContactPipelines = {
    bglPrefixSum: scanLayout.bgl,
    bglHashBuild: hashLayout.bgl,
    bglIndirectCtrl: indLayout.bgl,
    bglCondUtils: utilLayout.bgl,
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
      'uniform', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage',
    ]);
    const indLayout = mkBgl(device, 'bgl-indirectCtrl', [
      'uniform', 'storage', 'storage', 'storage', 'storage', 'storage',
    ]);
    const utilLayout = mkBgl(device, 'bgl-condUtils', [
      'uniform', 'storage', 'read-only-storage', 'storage',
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

export async function preloadPipelineGroups(
  device: GPUDevice,
  groups: readonly PipelineGroupName[],
): Promise<void> {
  const tasks: Promise<unknown>[] = [];
  for (const g of groups) {
    if (g === 'cloth') tasks.push(getClothPipelinesAsync(device));
    else if (g === 'tet') tasks.push(getTetPipelinesAsync(device));
    else if (g === 'selfContact') tasks.push(getSelfContactPipelinesAsync(device));
    else if (g === 'trimesh') tasks.push(getTriMeshPipelinesAsync(device));
    else if (g === 'skinning') tasks.push(getSkinningPipelinesAsync(device));
    else if (g === 'telemetry') tasks.push(getTelemetryPipelinesAsync(device));
  }
  await Promise.all(tasks);
}

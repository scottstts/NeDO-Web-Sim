/**
 * `ThreeBinding` — Seamless integration of `nedo-web-sim` bodies into Three.js meshes
 * for BOTH `WebGPURenderer` (zero-CPU-readback GPU-to-GPU sync) AND `WebGLRenderer`
 * (headless WebGPU + non-blocking triple-buffered async ring readback).
 *
 * Works with EVERY Three.js material (MeshStandardMaterial, MeshPhysicalMaterial,
 * MeshStandardNodeMaterial, custom TSL NodeMaterial) and automatic shadow maps!
 */

import { BufferAttribute, BufferGeometry, Sphere, type Mesh, type Object3D } from 'three';
import type {
  ClothBody,
  DeformableBody,
  RigidBody,
  SoftBody,
  World,
} from '../core/types.ts';
import type { NedoWorld } from '../core/World.ts';
import type { BarycentricEmbedding } from '../core/mesh/embedding.ts';
import { buildTetTopology } from '../core/mesh/topology.ts';
import {
  alignBufferSize,
  createStorageBuffer,
  createStorageBufferWithData,
} from '../core/gpu/deviceUtils.ts';
import { AsyncReadbackBridge } from '../webgl/index.ts';
import {
  getOrCreateThreeAttributeBuffer,
  getWebGPUDevice,
  type ThreeRendererLike,
} from './gpuBridge.ts';

export type ThreeBindingMode = 'webgpu-direct' | 'webgl-async-ring' | 'cpu';

export interface ThreeBindingOptions {
  /** Three.js WebGPURenderer or WebGLRenderer instance. */
  renderer: ThreeRendererLike;
  /** NeDO simulation World. */
  world: World;
  /** ClothBody or SoftBody to bind. */
  body: ClothBody | SoftBody;
  /** Target Three.js Mesh whose BufferGeometry will be updated in place. */
  mesh: Mesh;
  /** Optional UV-seam remap table (from `weldSurfaceMesh().renderToSim`). */
  renderToSim?: Uint32Array;
  /** Optional barycentric embedding (from `computeBarycentricEmbedding`) for high-res visual meshes on tet cages. */
  embedding?: BarycentricEmbedding;
  /** Keep smooth vertex normals synced. Default: true. */
  syncNormals?: boolean;
  /**
   * Normal update strategy for barycentric-embedded tet visual meshes on WebGPU:
   * - `'recompute'` (default): area-weighted smooth triangle normal recomputation on GPU (matches CPU/WebGL `computeVertexNormals`).
   * - `'cofactor'`: fast O(V) zero-atomic `cof(F) * n_rest` normal transform inside `renderSkin.wgsl` (eliminates all triangle atomic passes on high-res visual meshes).
   */
  normalMode?: 'recompute' | 'cofactor';
  /** Disable frustum culling on deforming mesh so it never clips out of bounds. Default: true. */
  disableFrustumCulling?: boolean;
}

export interface ThreeBinding {
  readonly mode: ThreeBindingMode;
  readonly body: DeformableBody;
  readonly mesh: Mesh;
  /**
   * Synchronize visual mesh positions & normals with the latest simulation state.
   * - In `'webgpu-direct'` mode: encodes GPU-to-GPU copy (and optional skin pass) directly into
   *   Three.js's vertex GPUBuffers with ZERO CPU readback.
   * - In `'webgl-async-ring'` mode: kicks off non-blocking readback & applies the latest completed snapshot.
   * - In `'cpu'` mode: copies CPU positions synchronously.
   */
  update(encoder?: GPUCommandEncoder): void;
  /**
   * Returns the live GPU vertex/normal `GPUBuffer` handles backing this mesh in `'webgpu-direct'` mode
   * (useful for custom TSL `NodeMaterial` / `StorageBufferAttribute` pipelines). Returns `null` on WebGL/CPU.
   */
  getGpuBuffers(): { position: GPUBuffer; normal: GPUBuffer | null } | null;
  dispose(): void;
}

interface PreparedDirectSync {
  skin: GpuSkinResources | null;
  threePosBuf: GPUBuffer | null;
  threeNormBuf: GPUBuffer | null;
  posByteLen: number;
  renderVertCount: number;
  body: DeformableBody;
}

interface InternalThreeBinding extends ThreeBinding {
  _prepareDirectSync(encoder?: GPUCommandEncoder): PreparedDirectSync | null;
}

export interface ThreeSyncGroupOptions {
  /** Three.js WebGPURenderer or WebGLRenderer instance. */
  renderer: ThreeRendererLike;
  /** NeDO simulation World. */
  world: World;
  /** Initial deformable body bindings to manage. */
  bindings?: readonly ThreeBinding[];
  /** Initial rigid body bindings to manage. */
  rigidBindings?: readonly ThreeRigidBinding[];
  /**
   * Periodically sync tight GPU world AABBs (`bodyAabbs`) into each enabled binding's `geometry.boundingSphere`
   * via a non-blocking single-in-flight readback (once at least one substep has executed at the body's current
   * lifecycle epoch) so `mesh.frustumCulled = true` tracks moving and deforming bodies with zero CPU-GPU stalls.
   * Runs automatically on `advanceAndSync()`, `stepAndSync()`, and `sync()` without an external encoder;
   * skipped when passing a caller-owned `externalEncoder` to `sync(encoder)` (since `mapAsync` cannot safely
   * begin before the caller submits `encoder`).
   * Default: false.
   */
  autoUpdateBounds?: boolean;
  /** Frames between non-blocking AABB readbacks when `autoUpdateBounds: true`. Default: 2. */
  boundsUpdateInterval?: number;
  /** Extra padding (meters) added to `geometry.boundingSphere.radius`. Default: 0.05. */
  boundsPadding?: number;
}

export interface ThreeSyncGroup {
  readonly bindings: readonly ThreeBinding[];
  readonly rigidBindings: readonly ThreeRigidBinding[];
  /** Add a deformable or rigid Three.js binding to this sync group. */
  add(binding: ThreeBinding | ThreeRigidBinding): void;
  /** Remove a deformable or rigid Three.js binding from this sync group. */
  remove(binding: ThreeBinding | ThreeRigidBinding): void;
  /**
   * Advance the world by `frameDt` (fixed-step accumulator) AND synchronize all bindings
   * inside ONE single `GPUCommandEncoder` + ONE `queue.submit()`.
   * Returns the number of simulation substeps executed.
   */
  advanceAndSync(frameDt: number): number;
  /**
   * Step the world by `substeps` AND synchronize all bindings inside ONE single
   * `GPUCommandEncoder` + ONE `queue.submit()`.
   */
  stepAndSync(substeps?: number): void;
  /**
   * Synchronize all bindings (without stepping the world) inside ONE single
   * `GPUCommandEncoder` and ONE shared GPU compute pass for all active skinned meshes
   * (automatically skipping redundant GPU skinning and buffer copies for settled disabled
   * `'webgpu-direct'` pooled bodies once their disabled epoch has been encoded).
   * Note: when passing an external `encoder`, `autoUpdateBounds` GPU readback is skipped
   * for that call so the staging buffer is never mapped before you submit `encoder`.
   */
  sync(encoder?: GPUCommandEncoder): void;
  /** Releases group tracking (does not dispose the underlying World or individual bindings). */
  dispose(): void;
}
interface GpuSkinResources {
  uniformBuf: GPUBuffer;
  restNormBuf: GPUBuffer | null;
  mapIdsBuf: GPUBuffer;
  weightsBuf: GPUBuffer;
  outPosBuf: GPUBuffer;
  outNormBuf: GPUBuffer;
  bindGroup: GPUBindGroup;
  normUniformBuf: GPUBuffer | null;
  visIndicesBuf: GPUBuffer | null;
  normBindGroup: GPUBindGroup | null;
  numVisTris: number;
  renderVertCount: number;
  mode: 0 | 1 | 2;
}

/**
 * Helper to create a ready-to-render Three.js `BufferGeometry` for a cloth mesh or a
 * tetrahedral soft body's outward boundary surface.
 */
export function createGeometryFromCloth(
  positions: Float32Array,
  triangles: Uint32Array | Uint16Array,
  uvs?: Float32Array,
): BufferGeometry {
  const geom = new BufferGeometry();
  geom.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geom.setAttribute('normal', new BufferAttribute(new Float32Array(positions.length), 3));
  if (uvs) {
    geom.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  }
  geom.setIndex(new BufferAttribute(new Uint32Array(triangles), 1));
  geom.computeVertexNormals();
  return geom;
}

export function createGeometryFromTetMesh(
  positions: Float32Array,
  tetrahedra: Uint32Array,
): BufferGeometry {
  const topo = buildTetTopology(positions, tetrahedra);
  const geom = new BufferGeometry();
  geom.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geom.setAttribute('normal', new BufferAttribute(new Float32Array(positions.length), 3));
  geom.setIndex(new BufferAttribute(new Uint32Array(topo.surfaceFaces), 1));
  geom.computeVertexNormals();
  return geom;
}

export function createThreeBinding(options: ThreeBindingOptions): ThreeBinding {
  const { renderer, world, body, mesh, renderToSim, embedding } = options;
  const syncNormals = options.syncNormals ?? true;
  const normalMode = options.normalMode ?? 'recompute';
  if (options.disableFrustumCulling ?? true) {
    mesh.frustumCulled = false;
  }

  const geometry = mesh.geometry as BufferGeometry;
  const posAttr = geometry.getAttribute('position') as BufferAttribute;
  if (!posAttr || posAttr.itemSize !== 3) {
    throw new Error('createThreeBinding: target mesh geometry must have a float32x3 "position" BufferAttribute.');
  }

  let normAttr = geometry.getAttribute('normal') as BufferAttribute | undefined;
  let hasInitialRestNormals = false;
  if (normAttr && normAttr.itemSize === 3) {
    const arr = normAttr.array as Float32Array;
    for (let i = 0; i < Math.min(arr.length, 96); i++) {
      if (Math.abs(arr[i]) > 1e-6) {
        hasInitialRestNormals = true;
        break;
      }
    }
  }
  if (syncNormals && (!normAttr || normAttr.itemSize !== 3)) {
    geometry.computeVertexNormals();
    normAttr = geometry.getAttribute('normal') as BufferAttribute | undefined;
    if (!normAttr || normAttr.itemSize !== 3) {
      normAttr = new BufferAttribute(new Float32Array(posAttr.count * 3), 3);
      geometry.setAttribute('normal', normAttr);
    } else {
      hasInitialRestNormals = true;
    }
  } else if (syncNormals && !hasInitialRestNormals && embedding && normalMode === 'cofactor') {
    geometry.computeVertexNormals();
    normAttr = geometry.getAttribute('normal') as BufferAttribute;
    hasInitialRestNormals = true;
  }
  // Snapshot rest normals before any GPU/CPU overwrite so cofactor normal skinning stays exact across topology rebuilds
  const restNormalsSnapshot =
    embedding && syncNormals && hasInitialRestNormals && normAttr
      ? new Float32Array(normAttr.array as Float32Array)
      : null;

  const renderVertCount = posAttr.count;
  const rendererDevice = getWebGPUDevice(renderer);
  const sharedWebGPU = Boolean(
    rendererDevice && world.device && rendererDevice === world.device && world.backend === 'webgpu',
  );

  let mode: ThreeBindingMode;
  let readback: AsyncReadbackBridge | null = null;
  let skinRes: GpuSkinResources | null = null;
  let warnedFallback = false;
  let disposed = false;

  if (world.backend === 'cpu-ref') {
    mode = 'cpu';
  } else if (sharedWebGPU) {
    mode = 'webgpu-direct';
  } else {
    mode = 'webgl-async-ring';
    readback = new AsyncReadbackBridge({
      world,
      body,
      includeNormals: syncNormals && !embedding,
    });
  }

  const nedoWorld = world as NedoWorld;
  let registeredConsumerKind: 'embedded' | 'direct' | null = null;
  if (mode === 'webgpu-direct') {
    registeredConsumerKind = embedding ? 'embedded' : 'direct';
    nedoWorld._registerThreeBindingConsumer(body, registeredConsumerKind);
  }

  // Prepare GPU skinning buffers if renderToSim or barycentric embedding is used in webgpu-direct mode
  function ensureGpuSkin(): GpuSkinResources | null {
    if (!renderToSim && !embedding) return null;
    nedoWorld._ensureTopologyBuilt();
    if (skinRes) return skinRes;
    const gpu = nedoWorld._gpuBackend;
    if (!gpu || !world.device) return null;

    // Ensure topology is built so posMass/packedNorm/tets/tetData buffers and offsets are valid
    const { vertOffset, tetOffset } = nedoWorld._getBodyOffsets(body);
    if (!gpu.posMassBuffer || !gpu.packedNormBuffer || !gpu.tetsBuffer || !gpu.tetDataBuffer) {
      return null;
    }

    const dev = world.device;
    const useCofactor = Boolean(embedding && syncNormals && normalMode === 'cofactor' && restNormalsSnapshot);
    const skinMode: 0 | 1 | 2 = embedding ? (useCofactor ? 2 : 1) : 0;

    const uniformData = new Uint32Array([renderVertCount, skinMode, vertOffset, tetOffset]);
    const uniformBuf = dev.createBuffer({
      label: `nedo-three-skin-uniform-${body.id}`,
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint32Array(uniformBuf.getMappedRange()).set(uniformData);
    uniformBuf.unmap();

    const restNormBuf = useCofactor && restNormalsSnapshot
      ? createStorageBufferWithData(dev, `nedo-skin-restnorm-${body.id}`, restNormalsSnapshot)
      : null;
    const idsArr = embedding ? embedding.tetIds : renderToSim!;
    const mapIdsBuf = createStorageBufferWithData(dev, `nedo-skin-ids-${body.id}`, idsArr);
    const weightsArr = embedding ? embedding.weights : new Float32Array(4);
    const weightsBuf = createStorageBufferWithData(dev, `nedo-skin-w-${body.id}`, weightsArr);
    const outPosBuf = createStorageBuffer(dev, `nedo-skin-pos-${body.id}`, renderVertCount * 12);
    const outNormBuf = createStorageBuffer(dev, `nedo-skin-norm-${body.id}`, renderVertCount * 12);

    const bindGroup = dev.createBindGroup({
      layout: gpu.skinPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: gpu.posMassBuffer } },
        { binding: 2, resource: { buffer: restNormBuf ?? gpu.packedNormBuffer } },
        { binding: 3, resource: { buffer: gpu.tetsBuffer } },
        { binding: 4, resource: { buffer: gpu.tetDataBuffer } },
        { binding: 5, resource: { buffer: mapIdsBuf } },
        { binding: 6, resource: { buffer: weightsBuf } },
        { binding: 7, resource: { buffer: outPosBuf } },
        { binding: 8, resource: { buffer: outNormBuf } },
      ],
    });

    // For barycentric embedding with syncNormals=true, recompute smooth deformed visual normals on GPU
    let normUniformBuf: GPUBuffer | null = null;
    let visIndicesBuf: GPUBuffer | null = null;
    let normBindGroup: GPUBindGroup | null = null;
    let numVisTris = 0;

    if (skinMode === 1 && syncNormals) {
      const idxAttr = geometry.getIndex();
      const isIndexed = idxAttr !== null ? 1 : 0;
      let idxU32: Uint32Array;
      if (idxAttr) {
        numVisTris = Math.floor(idxAttr.count / 3);
        idxU32 = idxAttr.array instanceof Uint32Array ? idxAttr.array : new Uint32Array(idxAttr.array);
      } else {
        numVisTris = Math.floor(renderVertCount / 3);
        idxU32 = new Uint32Array(1);
      }
      if (numVisTris > 0) {
        const normUniformData = new Uint32Array([renderVertCount, numVisTris, isIndexed, 0]);
        normUniformBuf = dev.createBuffer({
          label: `nedo-three-skin-norm-u-${body.id}`,
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          mappedAtCreation: true,
        });
        new Uint32Array(normUniformBuf.getMappedRange()).set(normUniformData);
        normUniformBuf.unmap();

        visIndicesBuf = createStorageBufferWithData(dev, `nedo-skin-vis-idx-${body.id}`, idxU32);
        normBindGroup = dev.createBindGroup({
          layout: gpu.skinNormalsBindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: normUniformBuf } },
            { binding: 1, resource: { buffer: outPosBuf } },
            { binding: 2, resource: { buffer: visIndicesBuf } },
            { binding: 3, resource: { buffer: outNormBuf } },
          ],
        });
      }
    }

    skinRes = {
      uniformBuf,
      restNormBuf,
      mapIdsBuf,
      weightsBuf,
      outPosBuf,
      outNormBuf,
      bindGroup,
      normUniformBuf,
      visIndicesBuf,
      normBindGroup,
      numVisTris,
      renderVertCount,
      mode: skinMode,
    };
    return skinRes;
  }

  function destroyGpuSkin(defer = false): void {
    if (!skinRes) return;
    const old = skinRes;
    skinRes = null;
    const doDestroy = () => {
      old.uniformBuf.destroy();
      old.restNormBuf?.destroy();
      old.mapIdsBuf.destroy();
      old.weightsBuf.destroy();
      old.outPosBuf.destroy();
      old.outNormBuf.destroy();
      old.normUniformBuf?.destroy();
      old.visIndicesBuf?.destroy();
    };
    if (defer && world.device && !world.isDisposed) {
      world.device.queue.onSubmittedWorkDone().then(doDestroy).catch(doDestroy);
    } else {
      doDestroy();
    }
  }

  // Re-bind skin if world topology rebuilds (defer destroy until in-flight GPU work completes)
  const unsubRebuild = world.on('topologyRebuilt', () => {
    destroyGpuSkin(true);
  });

  // Reusable scratch buffer for CPU/WebGL remapping
  const simScratchPos = (renderToSim || embedding) ? new Float32Array(body.vertexCount * 3) : null;
  const simScratchNorm = (renderToSim && syncNormals) ? new Float32Array(body.vertexCount * 3) : null;
  // Local tetrahedra indices for barycentric embedding on WebGL/CPU paths
  const embeddedTets: Uint32Array | null = embedding ? nedoWorld._getBodyTetrahedra(body) : null;
  if (embedding && !embeddedTets) {
    throw new Error('createThreeBinding: barycentric embedding requires a tetrahedral SoftBody.');
  }

  function applyCpuSnapshot(simPos: Float32Array, simNorm?: Float32Array | null): void {
    const posDst = posAttr.array as Float32Array;
    if (renderToSim) {
      for (let rv = 0; rv < renderVertCount; rv++) {
        const sv = renderToSim[rv];
        posDst[rv * 3] = simPos[sv * 3];
        posDst[rv * 3 + 1] = simPos[sv * 3 + 1];
        posDst[rv * 3 + 2] = simPos[sv * 3 + 2];
      }
      if (syncNormals && normAttr && simNorm) {
        const normDst = normAttr.array as Float32Array;
        for (let rv = 0; rv < renderVertCount; rv++) {
          const sv = renderToSim[rv];
          normDst[rv * 3] = simNorm[sv * 3];
          normDst[rv * 3 + 1] = simNorm[sv * 3 + 1];
          normDst[rv * 3 + 2] = simNorm[sv * 3 + 2];
        }
        normAttr.needsUpdate = true;
      } else if (syncNormals) {
        geometry.computeVertexNormals();
      }
    } else if (embedding && embeddedTets) {
      for (let rv = 0; rv < renderVertCount; rv++) {
        const t = embedding.tetIds[rv];
        const w0 = embedding.weights[rv * 4];
        const w1 = embedding.weights[rv * 4 + 1];
        const w2 = embedding.weights[rv * 4 + 2];
        const w3 = embedding.weights[rv * 4 + 3];
        const i0 = embeddedTets[t * 4] * 3;
        const i1 = embeddedTets[t * 4 + 1] * 3;
        const i2 = embeddedTets[t * 4 + 2] * 3;
        const i3 = embeddedTets[t * 4 + 3] * 3;
        posDst[rv * 3] = w0 * simPos[i0] + w1 * simPos[i1] + w2 * simPos[i2] + w3 * simPos[i3];
        posDst[rv * 3 + 1] = w0 * simPos[i0 + 1] + w1 * simPos[i1 + 1] + w2 * simPos[i2 + 1] + w3 * simPos[i3 + 1];
        posDst[rv * 3 + 2] = w0 * simPos[i0 + 2] + w1 * simPos[i1 + 2] + w2 * simPos[i2 + 2] + w3 * simPos[i3 + 2];
      }
      if (syncNormals) geometry.computeVertexNormals();
    } else {
      const len = Math.min(posDst.length, simPos.length);
      posDst.set(simPos.subarray(0, len));
      if (syncNormals && normAttr && simNorm) {
        const normDst = normAttr.array as Float32Array;
        normDst.set(simNorm.subarray(0, Math.min(normDst.length, simNorm.length)));
        normAttr.needsUpdate = true;
      } else if (syncNormals) {
        geometry.computeVertexNormals();
      }
    }
    posAttr.needsUpdate = true;
  }

  const prepScratch: PreparedDirectSync = {
    skin: null,
    threePosBuf: null,
    threeNormBuf: null,
    posByteLen: renderVertCount * 12,
    renderVertCount,
    body,
  };

  function prepareDirectSync(activeEncoder?: GPUCommandEncoder): PreparedDirectSync | null {
    if (disposed || body.isDisposed || world.isDisposed) return null;
    if (mode !== 'webgpu-direct' || !world.device) return null;
    nedoWorld._ensureTopologyBuilt();
    const posByteLen = renderVertCount * 12;
    const threePosBuf = getOrCreateThreeAttributeBuffer(renderer, posAttr, posByteLen);
    const threeNormBuf =
      syncNormals && normAttr
        ? getOrCreateThreeAttributeBuffer(renderer, normAttr, posByteLen)
        : null;
    if (!threePosBuf) {
      if (!warnedFallback) {
        warnedFallback = true;
        console.warn(
          '[nedo-web-sim/three] Could not access Three.js WebGPU vertex buffer; falling back to async staging readback.',
        );
      }
      if (registeredConsumerKind) {
        nedoWorld._unregisterThreeBindingConsumer(body, registeredConsumerKind, activeEncoder);
        registeredConsumerKind = null;
      }
      mode = 'webgl-async-ring';
      readback = new AsyncReadbackBridge(
        { world, body, includeNormals: syncNormals && !embedding },
        activeEncoder,
      );
      return null;
    }
    prepScratch.skin = ensureGpuSkin();
    prepScratch.threePosBuf = threePosBuf;
    prepScratch.threeNormBuf = threeNormBuf;
    prepScratch.posByteLen = posByteLen;
    return prepScratch;
  }

  const binding: InternalThreeBinding = {
    get mode() { return mode; },
    body,
    mesh,

    _prepareDirectSync: prepareDirectSync,

    update(externalEncoder?: GPUCommandEncoder) {
      if (disposed || body.isDisposed || world.isDisposed) return;

      if (mode === 'webgpu-direct' && world.device) {
        const prep = prepareDirectSync(externalEncoder);
        if (prep && prep.threePosBuf) {
          const enc = externalEncoder ?? world.device.createCommandEncoder({ label: 'nedo-three-sync' });
          const { skin, threePosBuf, threeNormBuf, posByteLen } = prep;

          if (skin && nedoWorld._gpuBackend) {
            const gpu = nedoWorld._gpuBackend;
            const pass = enc.beginComputePass({ label: 'nedo-three-skin' });
            pass.setPipeline(gpu.skinPipeline);
            pass.setBindGroup(0, skin.bindGroup);
            const vertWg = Math.ceil(renderVertCount / 64);
            pass.dispatchWorkgroups(vertWg);
            if (threeNormBuf && skin.mode === 1 && skin.normBindGroup && skin.numVisTris > 0) {
              const np = gpu.skinNormalPipelines;
              pass.setBindGroup(0, skin.normBindGroup);
              pass.setPipeline(np.zero);
              pass.dispatchWorkgroups(vertWg);
              pass.setPipeline(np.accum);
              pass.dispatchWorkgroups(Math.ceil(skin.numVisTris / 64));
              pass.setPipeline(np.normalize);
              pass.dispatchWorkgroups(vertWg);
            }
            pass.end();
            enc.copyBufferToBuffer(skin.outPosBuf, 0, threePosBuf, 0, posByteLen);
            if (threeNormBuf && (skin.mode === 0 || skin.mode === 2 || (skin.mode === 1 && skin.normBindGroup))) {
              enc.copyBufferToBuffer(skin.outNormBuf, 0, threeNormBuf, 0, posByteLen);
            }
          } else {
            const posView = body.getPositionBufferView();
            const copyBytes = Math.min(posView.byteLength, posByteLen);
            enc.copyBufferToBuffer(posView.buffer, posView.byteOffset, threePosBuf, 0, copyBytes);
            if (threeNormBuf) {
              const normView = body.getNormalBufferView();
              enc.copyBufferToBuffer(normView.buffer, normView.byteOffset, threeNormBuf, 0, copyBytes);
            }
          }

          if (!externalEncoder) {
            world.device.queue.submit([enc.finish()]);
          }
          return;
        }
      }

      if (mode === 'webgl-async-ring') {
        if (!readback) {
          readback = new AsyncReadbackBridge(
            { world, body, includeNormals: syncNormals && !embedding },
            externalEncoder,
          );
        }
        readback.scheduleReadback(externalEncoder);
        if ((renderToSim || embedding) && simScratchPos) {
          if (readback.consumeLatest(simScratchPos, simScratchNorm ?? undefined)) {
            applyCpuSnapshot(simScratchPos, simScratchNorm);
          }
        } else {
          const posDst = posAttr.array as Float32Array;
          const normDst = syncNormals && normAttr ? (normAttr.array as Float32Array) : undefined;
          if (readback.consumeLatest(posDst, normDst)) {
            posAttr.needsUpdate = true;
            if (normDst && normAttr) normAttr.needsUpdate = true;
            else if (syncNormals) geometry.computeVertexNormals();
          }
        }
        return;
      }

      if (mode === 'cpu') {
        const dst = simScratchPos ?? (posAttr.array as Float32Array);
        const p = nedoWorld._readBodyPositionsSync(body, dst);
        applyCpuSnapshot(p, null);
      }
    },

    getGpuBuffers() {
      if (disposed || mode !== 'webgpu-direct' || !world.device) return null;
      const posByteLen = renderVertCount * 12;
      const position = getOrCreateThreeAttributeBuffer(renderer, posAttr, posByteLen);
      if (!position) return null;
      const normal =
        syncNormals && normAttr ? getOrCreateThreeAttributeBuffer(renderer, normAttr, posByteLen) : null;
      return { position, normal };
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      unsubRebuild();
      if (registeredConsumerKind) {
        nedoWorld._unregisterThreeBindingConsumer(body, registeredConsumerKind);
        registeredConsumerKind = null;
      }
      readback?.dispose();
      readback = null;
      destroyGpuSkin();
    },
  };
  return binding;
}

function isDeformableBinding(b: ThreeBinding | ThreeRigidBinding): b is ThreeBinding {
  return 'mesh' in b;
}

/**
 * Create a batched Three.js synchronization group that merges `world.step`/`advance`,
 * GPU barycentric/remap skinning across all managed meshes, vertex/normal buffer copies,
 * and optional non-blocking GPU-AABB frustum-culling bounds updates into **one**
 * `GPUCommandEncoder` and **one** `queue.submit()` per frame.
 */
export function createThreeSyncGroup(options: ThreeSyncGroupOptions): ThreeSyncGroup {
  const { renderer, world } = options;
  const nedoWorld = world as NedoWorld;
  const bindingsList: ThreeBinding[] = options.bindings ? [...options.bindings] : [];
  const rigidList: ThreeRigidBinding[] = options.rigidBindings ? [...options.rigidBindings] : [];
  const autoUpdateBounds = options.autoUpdateBounds ?? false;
  const boundsUpdateInterval = Math.max(1, Math.floor(options.boundsUpdateInterval ?? 2));
  const boundsPadding = Math.max(0, options.boundsPadding ?? 0.05);

  const rendererDevice = getWebGPUDevice(renderer);
  const sharedWebGPU = Boolean(
    rendererDevice && world.device && rendererDevice === world.device && world.backend === 'webgpu',
  );

  // Pre-allocated scratch collections for zero per-frame allocations
  const directPreps: PreparedDirectSync[] = [];
  const fallbackBindings: ThreeBinding[] = [];
  const aabbIndexByBodyId = new Map<number, number>();
  const aabbPollEpochs = new Map<number, number>();
  const lastSyncedDisabledEpoch = new WeakMap<ThreeBinding, number>();
  let framesSinceBounds = boundsUpdateInterval;
  let disposed = false;

  const snapshotAabbEpochs = () => {
    aabbPollEpochs.clear();
    for (let i = 0; i < bindingsList.length; i++) {
      const id = bindingsList[i].body.id;
      if (nedoWorld._isBodyAabbReady(id)) {
        aabbPollEpochs.set(id, nedoWorld._getBodyStateEpoch(id));
      }
    }
  };

  const applyBoundsFromAabbs = (
    bodyIds: number[],
    aabbs: Float32Array,
    validMask: Uint8Array,
    numBodies: number,
  ) => {
    if (disposed) return;
    aabbIndexByBodyId.clear();
    for (let i = 0; i < numBodies; i++) {
      aabbIndexByBodyId.set(bodyIds[i], i);
    }
    for (let i = 0; i < bindingsList.length; i++) {
      const b = bindingsList[i];
      if (b.body.isDisposed || !b.body.isEnabled) continue;
      // Ignore stale or pre-substep async AABBs for bodies reset/re-enabled after the readback was encoded
      const polledEpoch = aabbPollEpochs.get(b.body.id);
      if (
        polledEpoch === undefined ||
        !nedoWorld._isBodyAabbReady(b.body.id) ||
        nedoWorld._getBodyStateEpoch(b.body.id) !== polledEpoch
      ) {
        continue;
      }
      const idx = aabbIndexByBodyId.get(b.body.id);
      if (idx === undefined || validMask[idx] === 0) continue;
      const o = idx * 6;
      const minX = aabbs[o], minY = aabbs[o + 1], minZ = aabbs[o + 2];
      const maxX = aabbs[o + 3], maxY = aabbs[o + 4], maxZ = aabbs[o + 5];
      if (!Number.isFinite(minX + minY + minZ + maxX + maxY + maxZ)) continue;
      const cx = 0.5 * (minX + maxX);
      const cy = 0.5 * (minY + maxY);
      const cz = 0.5 * (minZ + maxZ);
      const hx = Math.max(0, maxX - cx);
      const hy = Math.max(0, maxY - cy);
      const hz = Math.max(0, maxZ - cz);
      const radius = Math.hypot(hx, hy, hz) + boundsPadding;
      const geom = b.mesh.geometry as BufferGeometry;
      if (!geom.boundingSphere) {
        geom.boundingSphere = new Sphere();
      }
      geom.boundingSphere.center.set(cx, cy, cz);
      geom.boundingSphere.radius = radius;
    }
  };

  function encodeAllDirectBindings(encoder: GPUCommandEncoder): void {
    nedoWorld._ensureTopologyBuilt();
    directPreps.length = 0;
    fallbackBindings.length = 0;
    let anySkin = false;
    let anyRecomputeNormals = false;

    for (let i = 0; i < bindingsList.length; i++) {
      const b = bindingsList[i] as InternalThreeBinding;
      if (b.body.isDisposed) {
        lastSyncedDisabledEpoch.delete(b);
        continue;
      }
      const isEnabled = b.body.isEnabled;
      let disabledEpoch = -1;
      if (!isEnabled) {
        disabledEpoch = nedoWorld._getBodyStateEpoch(b.body.id);
        if (b.mode === 'webgpu-direct' && lastSyncedDisabledEpoch.get(b) === disabledEpoch) {
          continue;
        }
      } else {
        lastSyncedDisabledEpoch.delete(b);
      }
      if (b.mode === 'webgpu-direct' && typeof b._prepareDirectSync === 'function') {
        const prep = b._prepareDirectSync(encoder);
        if (prep && prep.threePosBuf) {
          if (!isEnabled) {
            lastSyncedDisabledEpoch.set(b, disabledEpoch);
          }
          directPreps.push(prep);
          if (prep.skin) {
            anySkin = true;
            if (prep.threeNormBuf && prep.skin.mode === 1 && prep.skin.normBindGroup && prep.skin.numVisTris > 0) {
              anyRecomputeNormals = true;
            }
          }
          continue;
        }
      }
      fallbackBindings.push(b);
    }

    const gpu = nedoWorld._gpuBackend;
    if (anySkin && gpu) {
      // ONE shared compute pass for all GPU-skinned visual meshes!
      const pass = encoder.beginComputePass({ label: 'nedo-three-skin-batch' });
      pass.setPipeline(gpu.skinPipeline);
      for (let i = 0; i < directPreps.length; i++) {
        const prep = directPreps[i];
        const skin = prep.skin;
        if (!skin) continue;
        pass.setBindGroup(0, skin.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(prep.renderVertCount / 64));
      }
      if (anyRecomputeNormals) {
        const np = gpu.skinNormalPipelines;
        for (let i = 0; i < directPreps.length; i++) {
          const prep = directPreps[i];
          const skin = prep.skin;
          if (!skin || !prep.threeNormBuf || skin.mode !== 1 || !skin.normBindGroup || skin.numVisTris <= 0) continue;
          const vertWg = Math.ceil(prep.renderVertCount / 64);
          pass.setBindGroup(0, skin.normBindGroup);
          pass.setPipeline(np.zero);
          pass.dispatchWorkgroups(vertWg);
          pass.setPipeline(np.accum);
          pass.dispatchWorkgroups(Math.ceil(skin.numVisTris / 64));
          pass.setPipeline(np.normalize);
          pass.dispatchWorkgroups(vertWg);
        }
      }
      pass.end();
    }

    // Batch all GPU-to-GPU copies into the same encoder
    for (let i = 0; i < directPreps.length; i++) {
      const prep = directPreps[i];
      const { skin, threePosBuf, threeNormBuf, posByteLen, body } = prep;
      if (!threePosBuf) continue;
      if (skin) {
        encoder.copyBufferToBuffer(skin.outPosBuf, 0, threePosBuf, 0, posByteLen);
        if (threeNormBuf && (skin.mode === 0 || skin.mode === 2 || (skin.mode === 1 && skin.normBindGroup))) {
          encoder.copyBufferToBuffer(skin.outNormBuf, 0, threeNormBuf, 0, posByteLen);
        }
      } else {
        const posView = body.getPositionBufferView();
        const copyBytes = Math.min(posView.byteLength, posByteLen);
        encoder.copyBufferToBuffer(posView.buffer, posView.byteOffset, threePosBuf, 0, copyBytes);
        if (threeNormBuf) {
          const normView = body.getNormalBufferView();
          encoder.copyBufferToBuffer(normView.buffer, normView.byteOffset, threeNormBuf, 0, copyBytes);
        }
      }
    }
  }

  function flushNonDirectAndRigid(externalEncoder?: GPUCommandEncoder): void {
    for (let i = 0; i < fallbackBindings.length; i++) {
      fallbackBindings[i].update(externalEncoder);
    }
    for (let i = 0; i < rigidList.length; i++) {
      rigidList[i].update();
    }
    if (autoUpdateBounds && !sharedWebGPU) {
      framesSinceBounds++;
      if (framesSinceBounds >= boundsUpdateInterval) {
        framesSinceBounds = 0;
        for (let i = 0; i < bindingsList.length; i++) {
          const geom = bindingsList[i].mesh.geometry as BufferGeometry;
          geom.computeBoundingSphere();
          if (geom.boundingSphere) geom.boundingSphere.radius += boundsPadding;
        }
      }
    }
  }

  const sync = (externalEncoder?: GPUCommandEncoder): void => {
    if (disposed || world.isDisposed) return;
    if (sharedWebGPU && world.device) {
      const enc = externalEncoder ?? world.device.createCommandEncoder({ label: 'nedo-three-sync-batch' });
      encodeAllDirectBindings(enc);
      let aabbMeta: { numBodies: number; bodyIds: number[]; topologyEpoch: number } | null = null;
      if (!externalEncoder && autoUpdateBounds && nedoWorld._gpuBackend) {
        framesSinceBounds++;
        if (framesSinceBounds >= boundsUpdateInterval) {
          aabbMeta = nedoWorld._gpuBackend.encodeBodyAabbsCopyIfIdle(enc);
          if (aabbMeta) {
            snapshotAabbEpochs();
            framesSinceBounds = 0;
          }
        }
      }
      if (!externalEncoder) {
        world.device.queue.submit([enc.finish()]);
      }
      if (aabbMeta && nedoWorld._gpuBackend) {
        nedoWorld._gpuBackend.finishBodyAabbsPollAsync(aabbMeta, applyBoundsFromAabbs);
      }
      flushNonDirectAndRigid(externalEncoder);
      return;
    }
    for (let i = 0; i < bindingsList.length; i++) {
      bindingsList[i].update(externalEncoder);
    }
    fallbackBindings.length = 0;
    flushNonDirectAndRigid();
  };

  const stepAndSync = (substeps = 1): void => {
    if (disposed || world.isDisposed) return;
    if (substeps <= 0) {
      sync();
      return;
    }
    if (sharedWebGPU && world.device && nedoWorld._gpuBackend) {
      let aabbMeta: { numBodies: number; bodyIds: number[]; topologyEpoch: number } | null = null;
      const postStep = nedoWorld._stepAndSyncWebGPU(substeps, (enc) => {
        encodeAllDirectBindings(enc);
        if (autoUpdateBounds) {
          framesSinceBounds++;
          if (framesSinceBounds >= boundsUpdateInterval) {
            aabbMeta = nedoWorld._gpuBackend!.encodeBodyAabbsCopyIfIdle(enc);
            if (aabbMeta) {
              snapshotAabbEpochs();
              framesSinceBounds = 0;
            }
          }
        }
      });
      postStep();
      if (aabbMeta) {
        nedoWorld._gpuBackend.finishBodyAabbsPollAsync(aabbMeta, applyBoundsFromAabbs);
      }
      flushNonDirectAndRigid();
      return;
    }
    world.step(substeps);
    sync();
  };

  return {
    get bindings() { return bindingsList; },
    get rigidBindings() { return rigidList; },
    add(b: ThreeBinding | ThreeRigidBinding) {
      if (disposed) return;
      if (isDeformableBinding(b)) {
        if (!bindingsList.includes(b)) bindingsList.push(b);
      } else {
        if (!rigidList.includes(b)) rigidList.push(b);
      }
    },
    remove(b: ThreeBinding | ThreeRigidBinding) {
      if (isDeformableBinding(b)) {
        lastSyncedDisabledEpoch.delete(b);
        const idx = bindingsList.indexOf(b);
        if (idx >= 0) bindingsList.splice(idx, 1);
      } else {
        const idx = rigidList.indexOf(b);
        if (idx >= 0) rigidList.splice(idx, 1);
      }
    },
    advanceAndSync(frameDt: number): number {
      if (disposed || world.isDisposed) return 0;
      const substeps = nedoWorld._consumeFrameSubsteps(frameDt);
      if (substeps > 0) {
        stepAndSync(substeps);
      } else {
        sync();
      }
      return substeps;
    },
    stepAndSync,
    sync,
    dispose() {
      disposed = true;
      bindingsList.length = 0;
      rigidList.length = 0;
      directPreps.length = 0;
      fallbackBindings.length = 0;
      aabbIndexByBodyId.clear();
    },
  };
}

export interface ThreeRigidBinding {
  readonly body: RigidBody;
  readonly target: Object3D;
  /**
   * Synchronously copies the latest non-blocking rigid-body pose (`position`, `quaternion`)
   * into `target` with zero heap allocations. Call once per animation frame before `renderer.render()`.
   */
  update(): void;
  dispose(): void;
}

/**
 * Bind a `NeDORigid` `RigidBody` handle to any Three.js `Object3D` (`Mesh`, `Group`, etc.).
 * Works identically on `WebGPURenderer`, `WebGLRenderer`, and `cpu-ref` with zero per-frame allocations.
 */
export function createThreeRigidBinding(body: RigidBody, target: Object3D): ThreeRigidBinding {
  const posScratch = new Float32Array(3);
  const rotScratch = new Float32Array(4);
  let disposed = false;

  const sync = () => {
    if (disposed || body.isDisposed) return;
    body.getPosition(posScratch);
    body.getRotation(rotScratch);
    target.position.set(posScratch[0], posScratch[1], posScratch[2]);
    target.quaternion.set(rotScratch[0], rotScratch[1], rotScratch[2], rotScratch[3]);
  };
  sync();

  return {
    body,
    target,
    update: sync,
    dispose() {
      disposed = true;
    },
  };
}

export { alignBufferSize };

# NeDO Web Sim

![fabric sim](assets/atelier.jpg)
![softbody sim](assets/gelee.jpg)
*Example use cases*

A reusable, production-quality, web-native deformable physics simulation library powered by the pretrained **Neural Deformable Optimizer (NeDO)**, written in handwritten WGSL WebGPU compute shaders with first-class **Three.js (`WebGPURenderer` & `WebGLRenderer`)**, **Bare WebGPU**, and **WebGL** integration.

- **Renderer-independent core (`src/core`)**: zero `three`, DOM, or ML runtime (`onnxruntime-web` / `tfjs`) dependencies.
- **Universal WebGPU baseline compatibility**: every compute pipeline binds **at most 8 storage buffers** (`maxStorageBuffersPerShaderStage = 8`), working across WebGPU adapters without elevated limits.
- **Full NeDO physics & collision fidelity**:
  - Cloth 2D membrane stretching + dihedral bending (with optional rest angles) + rotation-invariant Rayleigh strain-rate damping (`strainDamping`)
  - Volumetric Stable Neo-Hookean tetrahedral soft bodies (Smith et al. 2018) with per-tet stiffness/density fields, rotation-invariant Rayleigh `strainDamping`, C¹ soft Jacobian barrier, and cubic-Bézier **Tet-DAT** anti-inversion truncation (`tetInversionGuard`)
  - Adaptive GPU Spatial Hash (`2,048` small-scene 1-pass scan or `32,768` fused 3-level Blelloch scan) + Vertex-Triangle (VT) & Edge-Edge (EE) self/inter-body contact & IPC-style smoothed Coulomb friction, with per-body `selfContact`, per-body `contactRadius`, and `'dat-exact'` vs `'substep'` broadphase refresh modes
  - Newton-derived separating-plane **Displacement-Aware Truncation (DAT)** with GPU-resident conditional `dispatchWorkgroupsIndirect` spatial-hash refresh and single-compute-pass multi-substep execution (zero CPU-GPU stalls in the inner loop)
  - Static & kinematic analytic SDF colliders (`plane`, `sphere`, `capsule`, `box`, `cylinder`) and **GPU Flat-BVH Triangle Mesh (`trimesh`)** colliders
  - Enhanced interactive constraints: single-vertex, spatial-radius patch, or barycentric-weighted `grab()` with `maxForce` cap and velocity `damping`, bulk `setExternalForces()` / `setVertexForces()`, garment edge stitches (`addStitch()`), per-body heterogeneous `solverGroup` normalization, pinned/kinematic vertices, and optional automatic `sleeping` / `wake()`
  - Asynchronous parallel shader pipeline compilation with per-`GPUDevice` caching (`warmPipelines()`), fused propose/DAT-init/commit kernels, 4-vertex vectorized (`vec4<f32>`) GNN compute kernels with universal **FP32** baseline and optional **`shader-f16`** fast path (keeping physics, reductions, LayerNorm, `log_scale`, and DAT strictly FP32)
  - GPU visual mesh skinning (`renderToSim` UV-seam remapping and tetrahedral `barycentricEmbedding` with `'recompute'` or zero-atomic O(V) `'cofactor'` normals), surface attachment sockets (`createTetSurfaceSocket` / `createClothSurfaceSocket` / `sampleSurfaceSocket`), compact GPU body telemetry (`world.readTelemetry()`), and per-body async readback streams (`body.createReadbackStream()`)
- **Pretrained weights bundled** (`nedo-2026-12-05`, 113,574 parameters, Apache-2.0) in compact binary `.nedw` format with CRC32 verification.

---

## Installation

```bash
npm install nedo-web-sim
```

`three` (`>= 0.180.0`, tested on `0.187.0`) is an **optional peer dependency** — only needed if you import `nedo-web-sim/three`.

### Subpath Exports

| Import Path | Purpose | Dependencies |
| --- | --- | --- |
| `nedo-web-sim` | Core `World`, `createWorld`, `probeCapabilities`, material presets, procedural mesh builders, validation/welding/embedding utilities | None |
| `nedo-web-sim/three` | `createThreeBinding`, `getWebGPUDevice`, `createGeometryFromCloth`, `createGeometryFromTetMesh` | `three` (optional peer) |
| `nedo-web-sim/webgl` | `AsyncReadbackBridge`, `createWebGLReadbackBridge` (triple-buffered non-blocking `MAP_READ` ring for raw WebGL / Canvas) | None |
| `nedo-web-sim/weights` | `loadDefaultWeights('fp32' \| 'f16')` and bundled `.nedw` URLs | None |
| `nedo-web-sim/testing` | CPU reference solver, GNN forward reference, triangle-triangle intersection & inverted-tet diagnostics | None |

---

## Quick Starts

### 1. Three.js `WebGPURenderer` (Shared Device, Zero CPU Readback)

`createThreeBinding()` performs direct GPU-to-GPU `copyBufferToBuffer` into standard `geometry.attributes.position` and `geometry.attributes.normal`, keeping 100% compatibility with all Three.js materials (`MeshStandardMaterial`, `MeshPhysicalMaterial`, `NodeMaterial`) and automatic shadow maps.

```ts
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { createWorld, createClothGrid, ClothPresets } from 'nedo-web-sim';
import { createThreeBinding, createGeometryFromCloth, getWebGPUDevice } from 'nedo-web-sim/three';

const renderer = new WebGPURenderer({ antialias: true });
await renderer.init();

// Share Three.js's GPUDevice (caller-owned: world.dispose() will NEVER destroy it)
const world = await createWorld({
  device: getWebGPUDevice(renderer),
  fixedDt: 1 / 300,
  solverIterations: 5,
  precision: 'auto', // selects shader-f16 GNN when supported, else fp32
});

const clothData = createClothGrid({ width: 0.9, height: 0.9, segmentsX: 28, segmentsY: 28, center: [0, 0.7, 0] });
const cloth = world.addCloth({
  positions: clothData.positions,
  triangles: clothData.triangles,
  material: ClothPresets.cotton,
});
world.addCollider({ type: 'sphere', center: [0, 0.25, 0], radius: 0.22 });
world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

const geom = createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x38bdf8, side: THREE.DoubleSide }));
scene.add(mesh);

const binding = createThreeBinding({ renderer, world, body: cloth, mesh });

// Render loop (zero per-frame heap allocations; real elapsed frame delta)
let prev = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  world.advance(dt);
  binding.update(); // GPU-to-GPU copy (mode === 'webgpu-direct')
  renderer.render(scene, camera);
});
```

### 2. Three.js `WebGLRenderer` (Headless WebGPU + Async Ring Bridge)

When rendering with Three.js `WebGLRenderer`, omit `device` so `nedo-web-sim` creates an internal headless `GPUDevice`. `createThreeBinding()` automatically uses a triple-buffered non-blocking `MAP_READ` ring (at most 1 readback in flight; synchronous `binding.update()` with 1-frame async latency and zero main-thread stalls).

```ts
import * as THREE from 'three';
import { createWorld, createTetBox, SoftBodyPresets } from 'nedo-web-sim';
import { createThreeBinding, createGeometryFromTetMesh } from 'nedo-web-sim/three';

const renderer = new THREE.WebGLRenderer({ antialias: true });
const world = await createWorld({ fixedDt: 1 / 300, solverIterations: 5 });

const cubeData = createTetBox({ size: [0.24, 0.24, 0.24], cells: [4, 4, 4], center: [0, 0.5, 0] });
const jelly = world.addSoftBody({
  positions: cubeData.positions,
  tetrahedra: cubeData.tetrahedra,
  material: SoftBodyPresets.jelly,
});
world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

const mesh = new THREE.Mesh(
  createGeometryFromTetMesh(cubeData.positions, cubeData.tetrahedra),
  new THREE.MeshPhysicalMaterial({ color: 0x34d399, roughness: 0.15 }),
);
scene.add(mesh);

const binding = createThreeBinding({ renderer, world, body: jelly, mesh }); // mode === 'webgl-async-ring'

let prev = performance.now();
function frame(now: number) {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  world.advance(dt);
  binding.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

### 3. Bare WebGPU (Zero Three.js)

Encode physics directly into your own `GPUCommandEncoder` and bind the exported packed `float32x3` vertex/normal buffers directly to your `GPURenderPassEncoder`:

```ts
import { createWorld, createClothGrid, ClothPresets } from 'nedo-web-sim';

const world = await createWorld({ device, fixedDt: 1 / 300, solverIterations: 5 });
const grid = createClothGrid({ width: 1.0, height: 1.0, segmentsX: 28, segmentsY: 28, center: [0, 0.7, 0] });
const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles, material: ClothPresets.cotton });

// Per frame: single command encoder for compute + render!
const encoder = device.createCommandEncoder();
world.encodeStep(encoder, 5);

const posSlice = cloth.getPositionBufferView(); // packed float32x3, VERTEX | STORAGE | COPY_SRC
const normSlice = cloth.getNormalBufferView();  // packed float32x3 smooth unit normals

const renderPass = encoder.beginRenderPass(renderPassDescriptor);
renderPass.setPipeline(myRenderPipeline);
renderPass.setVertexBuffer(0, posSlice.buffer, posSlice.byteOffset, posSlice.byteLength);
renderPass.setVertexBuffer(1, normSlice.buffer, normSlice.byteOffset, normSlice.byteLength);
renderPass.setIndexBuffer(indexBuffer, 'uint32');
renderPass.drawIndexed(grid.triangles.length);
renderPass.end();

device.queue.submit([encoder.finish()]);
```

---

## SI Units & Material Presets

All API quantities use **SI units** in a **right-handed Cartesian** frame: meters (`m`), seconds (`s`), kilograms (`kg`), Newtons (`N`), Pascals (`Pa`). Gravity is an arbitrary 3D vector (default `[0, -9.81, 0]`).

### Cloth Presets (`ClothPresets`)

| Preset | `density` (kg/m²) | `triKe` (N/m) | `triKa` (N/m) | `edgeKe` (N·m) | `friction` | `dampingRate` (1/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `ClothPresets.silk` | `0.12` | `8.0` | `16.0` | `2e-4` | `0.35` | `0.2` |
| `ClothPresets.cotton` | `0.20` | `10.0` | `20.0` | `1e-3` | `0.60` | `0.2` |
| `ClothPresets.denim` | `0.40` | `25.0` | `50.0` | `3e-3` | `0.75` | `0.4` |
| `ClothPresets.canvas` | `0.50` | `40.0` | `80.0` | `5e-3` | `0.70` | `0.5` |

### Soft-Body Presets (`SoftBodyPresets`)

| Preset | `density` (kg/m³) | `youngModulus` (Pa) | `poissonRatio` | `friction` | `dampingRate` (1/s) |
| --- | --- | --- | --- | --- | --- |
| `SoftBodyPresets.jelly` | `1000` | `30_000` | `0.44` | `0.50` | `0.5` |
| `SoftBodyPresets.rubber` | `1100` | `100_000` | `0.40` | `0.60` | `0.3` |
| `SoftBodyPresets.foam` | `250` | `15_000` | `0.25` | `0.80` | `1.5` |
| `SoftBodyPresets.firmGel` | `1050` | `300_000` | `0.42` | `0.60` | `0.4` |

---

## Mesh Preparation & Validation

Imported GLTF/OBJ meshes often contain split UV seam vertices or high-resolution visual surfaces driven by coarser tetrahedral cages. `nedo-web-sim` provides built-in utilities:

- **`validateClothMesh(positions, triangles)` / `validateTetMesh(positions, tetrahedra)`**: checks finiteness, bounds, degenerate triangles, inverted/zero-volume tetrahedra, and throws typed `MeshValidationError` with exact offending indices.
- **`weldSurfaceMesh(positions, triangles, epsilon?)`**: welds duplicate UV/normal-seam vertices for watertight simulation topology and returns `{ simPositions, simTriangles, renderToSim, removedDuplicates }`. Pass `renderToSim` to `createThreeBinding({ ..., renderToSim })` to keep original UV seams intact on GPU!
- **`computeBarycentricEmbedding(visualPositions, tetPositions, tetrahedra)`**: embeds any high-resolution Three.js visual mesh inside a tetrahedral simulation cage. Pass `embedding` to `createThreeBinding({ ..., embedding, normalMode })` for GPU-accelerated barycentric skinning (`renderSkin.wgsl`) with either exact area-weighted `'recompute'` normals (default, `< 1e-3` cross-backend parity) or zero-atomic O(V) `'cofactor'` normals (`cof(F) · n_rest`, ~3× faster on dense meshes).
- **`createTetSurfaceSocket(...)` / `createClothSurfaceSocket(...)` / `sampleSurfaceSocket(socket, positions)`**: attaches rigid accessories (eyes, hats, props, particle emitters) to a deforming cloth or tetrahedral mesh with an orthonormal tangent/normal frame computed via the local deformation gradient.
- **`world.readTelemetry()` & `body.createReadbackStream()`**: GPU-reduced 80-byte-per-body gameplay telemetry (center of mass, total mass, mean velocity, kinetic energy, max speed, world AABB, grounded mass fraction, contact vertex count, total contact load) and non-blocking triple-buffered `MAP_READ` streams for positions, velocities, and normals.

---

## Measured Hardware Benchmarks

Measured via `npm run bench` (Playwright driving real Google Chrome with hardware WebGPU; 60 substeps submitted in 60 Hz batches of 5 substeps at `dt = 1/300 s`, `solverIterations = 5`, `dat = true`, `queryRadius = 0.015 m`):

- **Tested Environment**: Apple M5 (macOS, `vendor: apple`, `architecture: metal-3`), Google Chrome 158, `shader-f16: true`.
- **Untested Environments**: Windows (D3D12/NVIDIA/AMD), Linux (Vulkan), Safari, Firefox, and iOS/Android mobile GPUs are **untested**; do not assume identical throughput without measuring on target hardware.

| Workload | Vertices | Elements | Precision | Active Contacts (VT / EE) | ms / substep | Effective 60 Hz FPS (5 substeps/frame) | Real-Time Factor | Inverted Tets |
| --- | ---: | --- | :---: | --- | ---: | ---: | ---: | ---: |
| **Squishy Ball (`dat-exact`)** | 1,331 | 6,000 tets | `fp32` | 0 / 0 | **1.710 ms** | **117.0 FPS** | **1.95×** | 0 |
| **Squishy Ball (`dat-exact`)** | 1,331 | 6,000 tets | `f16` | 0 / 0 | **1.450 ms** | **137.9 FPS** | **2.30×** | 0 |
| **Squishy Ball (`substep` refresh)** | 1,331 | 6,000 tets | `fp32` | 0 / 0 | **1.475 ms** | **135.6 FPS** | **2.26×** | 0 |
| **Squishy Ball (`substep` refresh)** | 1,331 | 6,000 tets | `f16` | 0 / 0 | **1.198 ms** | **166.9 FPS** | **2.78×** | 0 |
| **Squishy Ball (`selfContact: false`)** | 1,331 | 6,000 tets | `fp32` | 0 / 0 | **1.228 ms** | **162.8 FPS** | **2.71×** | 0 |
| **Squishy Ball (`selfContact: false`)** | 1,331 | 6,000 tets | `f16` | 0 / 0 | **0.940 ms** | **212.8 FPS** | **3.55×** | 0 |
| **3-Layer Cloth Sphere** | 2,883 | 5,400 tris | `fp32` | 26,640 / 81,513 | **3.117 ms** | **64.2 FPS** | **1.07×** | 0 |
| **3-Layer Cloth Sphere** | 2,883 | 5,400 tris | `f16` | 27,052 / 82,989 | **2.480 ms** | **80.6 FPS** | **1.34×** | 0 |
| **High-Res Cloth (10K)** | 10,201 | 20,000 tris | `fp32` | 8 / 18 | **7.448 ms** | **26.9 FPS** | **0.45×** | 0 |
| **High-Res Cloth (10K)** | 10,201 | 20,000 tris | `f16` | 8 / 18 | **5.380 ms** | **37.2 FPS** | **0.62×** | 0 |

- **Pipeline Initialization (per-`GPUDevice` async cache)**: **`11.3 ms`** cold core compilation (`+3.5 ms` optional `warmPipelines(['tet', 'skinning', 'telemetry'])`); **`0.6 ms`** for subsequent `createWorld()` calls sharing the same `GPUDevice`.
- **72,361-Vertex Barycentric GPU Skinning**: **`0.182 ms/frame`** with `normalMode: 'recompute'` vs. **`0.063 ms/frame`** with zero-atomic `normalMode: 'cofactor'` (**2.9× faster**).
- **WebGL Async Staging Ring (`AsyncReadbackBridge`, 2,809 verts, positions + smooth normals)**: non-blocking triple-buffered `MAP_READ` ring averaged `9.83 ms` total main-thread loop time (including `8 ms` frame pacing) with zero GPU stalls and automatic in-flight backpressure.
- **Interactive Edits on 10K Cloth (`pinVertex` + localized `applyForce` every frame, 5 substeps/frame)**: **`0.000 ms` p50 / `0.100 ms` p95** CPU encode time (`31.1 ms` avg GPU frame) via batched GPU vertex patches and dirty-range force uploads.

---

## Known Limitations & Honest Notes

1. **WebGPU required for real-time simulation**: the `'webgpu'` backend requires `navigator.gpu` (Chrome/Edge desktop, Safari 26+, Firefox Nightly/WebGPU). The `'cpu-ref'` backend is intended for deterministic Node.js unit/parity tests and tiny meshes (< ~200 verts), not real-time interactive rendering.
2. **WebGL 1-frame async latency**: `ThreeBinding` in `'webgl-async-ring'` mode (`WebGLRenderer`) and `AsyncReadbackBridge` apply the latest completed GPU snapshot without blocking the main thread, introducing 1 frame of async readback latency.
3. **`trimesh` BVH colliders vs. analytic DAT**: `type: 'trimesh'` colliders evaluate signed closest-point contact & friction via GPU Flat-BVH traversal (`bvhTrimesh.wgsl`), while DAT anti-tunneling truncation currently covers analytic colliders (`plane`, `sphere`, `capsule`, `box`, `cylinder`), VT/EE deformable contacts, and tetrahedral volume preservation (`datTruncateTet.wgsl`). For thin high-speed rigid obstacles, prefer analytic primitives or conservative `fixedDt`.
4. **Contact pair buffer capacity & overflow recovery**: default VT/EE capacities (`65,536` / `131,072`) cover dense multi-layer cloth scenes (~100K pairs). Overflow is never silently ignored: pairs exceeding capacity on the overflowing substep are dropped, a non-blocking GPU monitor (and idempotent `readDiagnostics()`) consumes each incident once, clears the GPU overflow counter, fires `world.on('contactOverflow', ...)` once, grows capacities bounded against `device.limits.maxStorageBufferBindingSize`, and forces a fresh spatial-hash rebuild on the next step. Call `world.growContactCapacities(vtCapacity, eeCapacity)` to pre-allocate manually.
5. **Caller-owned `encodeStep(encoder, count)` semantics**: per-step uniforms, collider poses, constraints, forces, and vertex patches are snapshotted in GPU command order, so multiple `encodeStep()` calls on the same `GPUCommandEncoder` preserve distinct settings. `world.simTime` and `world.stepCount` advance when `encodeStep()` is called; do not discard an encoded command buffer if you rely on those counters staying synchronized with GPU state.

---

## Development, Testing & Demos

```bash
# Launch the showcase gallery (Atelier Nocturne, Gelée — Three.js WebGPURenderer)
npm run dev

# TypeScript strict typecheck
npm run typecheck

# Node unit tests, .nedw integrity, PyTorch GNN parity, central-FD gradient checks
npm run test:unit

# Real-Chrome WebGPU E2E, CPU-vs-WebGPU parity, FP16 parity, DAT intersection & BVH tests, demo smoke tests
npm run test:browser

# Real hardware WebGPU throughput & WebGL readback benchmarks
npm run bench

# Build library + .d.ts and verify npm pack installation into a clean isolated consumer project
npm run verify:pkg
```

### Reproducing `.nedw` Weights from Upstream Checkpoint

The bundled weights (`assets/weights/nedo-2026-12-05.{fp32,fp16}.nedw`) are deterministically converted from upstream `zhojyu/nedo` checkpoint `checkpoints/2026-12-05.pt` (`SHA-256: 2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`) using our dependency-free stdlib Python converter:

```bash
python3 scripts/convert-checkpoint.py /path/to/2026-12-05.pt --out-dir assets/weights
```

---

## Provenance, Attribution & License

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Algorithmic design and pretrained checkpoint (`2026-12-05.pt`) derived from **NeDO** ([zhojyu/nedo](https://github.com/zhojyu/nedo), commit `df8f8945dabcc45cb35e5b664cddb71f00b40c61`, Apache-2.0).
- Separating-plane Displacement-Aware Truncation (DAT) collision shaders adapted from **Newton** / `zhojyu/nedo/nedo/collision/{dat,separators}.py` (Copyright The Newton Developers, Apache-2.0).
- Clean-room WebGPU/WGSL implementation: no code was copied from non-open-source web demo bundles, and no third-party research mesh assets are redistributed (all tests and demos use built-in procedural mesh generators).

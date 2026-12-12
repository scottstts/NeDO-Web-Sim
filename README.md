# NeDO Web Sim

![examples](assets/examples.png)
*Example use cases*

A reusable, production-quality, web-native deformable, rigid-body, and articulated physics simulation library powered by the pretrained **Neural Deformable Optimizer (NeDO / NeDORigid)**, written in handwritten WGSL WebGPU compute shaders with first-class **Three.js (`WebGPURenderer` & `WebGLRenderer`)**, **Bare WebGPU**, and **WebGL** integration.

- **Renderer-independent core (`src/core`)**: zero `three`, DOM, or ML runtime (`onnxruntime-web` / `tfjs`) dependencies.
- **Universal WebGPU baseline compatibility**: every compute pipeline binds **at most 8 storage buffers** (`maxStorageBuffersPerShaderStage = 8`), working across WebGPU adapters without elevated limits.
- **Full NeDO physics & collision fidelity**:
  - Cloth 2D membrane stretching + dihedral bending (with optional rest angles) + rotation-invariant Rayleigh strain-rate damping (`strainDamping`, with extreme-strain norm saturation preventing cubic overflow)
  - Volumetric Stable Neo-Hookean tetrahedral soft bodies (Smith et al. 2018) with per-tet stiffness/density fields, rotation-invariant Rayleigh `strainDamping`, C¹ soft Jacobian barrier, and cubic-Bézier **Tet-DAT** anti-inversion truncation (`tetInversionGuard`)
  - Adaptive 2-tier AABB-rasterized GPU Spatial Hash (`2,048` small-scene 1-pass scan or `32,768` fused 3-level Blelloch scan) with a scale-invariant 64-bin exponent histogram that automatically separates fine and coarse triangle/edge scales (with bounded oversized bucket `<= 32` for mega-outliers), `NaN`-safe finite guards (preventing single-body explosions from poisoning spatial hash buckets or cross-body buffers), per-body GPU AABB broadphase (`bodyAabbReduce.wgsl` + `bodyBroadphaseCull.wgsl`) that skips separated `selfContact: false`/sleeping bodies (and bypasses the entire hash pass when zero bodies need it) and performs swept analytic collider culling (up to **126 overlapping colliders/body** on the GPU fast path + automatic fallback and `colliderCullOverflow` diagnostic) + 16-bit `collisionGroup`/`collisionMask` filtering across deformables and colliders
  - Newton-derived separating-plane **Displacement-Aware Truncation (DAT)** with **twist-free swept kinematic collider DAT** (`T_prev → T_next`, pinch-safe multi-collider averaging, two-phase plane-last static clamping with tangent-preserving floor-pinch glide & dead-center horizontal carry, and swept moving-pinned-cloth DAT `datPinSweep.wgsl` with retry pin-budget stepping), $C^0$-continuous solver-iteration DAT barrier, C¹ bounded deep-contact tail (`pen > 2r`, bit-identical to upstream for normal equilibria), upper-clamped `log_scale` (`<= 2.0`), automatic GPU `nanDetected` monitoring, GPU-resident conditional `dispatchWorkgroupsIndirect` spatial-hash refresh, and single-compute-pass multi-substep execution (zero CPU-GPU stalls in the inner loop)
  - **Built-in kinematic substep interpolation (`kinematicInterpolation: true`)**: pose animated character colliders and `body.setPinTargets()` once per render frame (e.g. 60 Hz) and let `nedo-web-sim` linearly interpolate positions/pins and hemisphere-slerp collider rotations across all substeps inside **1** `GPUCommandEncoder`
  - Static & kinematic analytic SDF colliders (`plane`, `sphere`, `capsule`, `box`, `cylinder`) with optional surface-triangle/edge analytic contact & swept DAT (`contact.analyticSurfaceContact: true`: per-substep GPU indirect `(face, collider)` broadphase pair culling via `analyticSurfaceCull.wgsl` with automatic lossless overflow fallback, conservative per-triangle AABB + bounding-sphere + 6-FLOP plane-slab early-outs, register-unrolled exact triangle–segment/point closest-point for `capsule`/`sphere` with secondary post-move `bary_next` swept-CCD fallback + smooth barycentric collar fade + static-plane re-enforcement, and 4-point face sampling for `box`/`cylinder`) and **GPU Flat-BVH Triangle Mesh (`trimesh`)** colliders, all supporting 16-bit `collisionGroup` / `collisionMask` filtering
  - **Multi-instance scaling & downstream pooling**: 64-vertex aligned, solver-group-contiguous GPU packing (`nn_reduce_per_group` supporting up to 16,384 simultaneous solver groups with zero atomics), per-body GPU active-mask sleeping with automatic AABB-overlap wake (`bodyBroadphaseWake.wgsl`) and support-loss neighbor wake on `setEnabled(false)` / `reset()` (`bodyWakeNeighbors.wgsl`), rebuild-free `body.setEnabled(false/true)` + descriptor `enabled: false`, and render-aware export skipping (`renderExport: false` / `setRenderExportEnabled()`, enabled automatically for barycentric-embedded-only soft bodies)
  - Enhanced interactive constraints: single-vertex, spatial-radius patch, or barycentric-weighted `grab()` with `maxForce` cap and velocity `damping`, bulk `setExternalForces()` / `setVertexForces()`, garment edge stitches (`addStitch()`), per-body heterogeneous `solverGroup` normalization, pinned/kinematic vertices, and optional automatic `sleeping` / `wake()`
  - Asynchronous parallel shader pipeline compilation with per-`GPUDevice` caching (`warmPipelines()`), fused propose/DAT-init/commit and single-workgroup reduction kernels, and vectorized GNN compute kernels (`vec4<f32>` / `vec4<f16>`) across both deformable (`NeDO`) and rigid (`NeDORigid`) solvers — universal **FP32** baseline plus optional **`shader-f16`** fast path (keeping physics, reductions, LayerNorm, `log_scale`, and DAT strictly FP32)
  - GPU visual mesh skinning (`renderToSim` UV-seam remapping and tetrahedral `barycentricEmbedding` with `'recompute'` or zero-atomic O(V) `'cofactor'` normals), batched `createThreeSyncGroup()` (merges `advance`/`step`, all skinned visual meshes, buffer copies, and optional non-blocking GPU-AABB `boundingSphere` updates for frustum culling into **1** `GPUCommandEncoder` & **1** `queue.submit()`), surface attachment sockets (`createTetSurfaceSocket` / `createClothSurfaceSocket` / `sampleSurfaceSocket`), compact GPU body telemetry (`world.readTelemetry()`), and per-body async readback streams (`body.createReadbackStream()`)
  - **Articulated Rigid Bodies & Two-Way Rigid–Deformable Coupling (`NeDORigid`)**: opt-in via `createWorld({ rigid: true | RigidOptions })` (lazy-loaded `.nedw` v2 checkpoint):
    - Compound `sphere`, `box`, and `capsule` rigid bodies with automatic parallel-axis mass/COM/inertia calculation, exponential `angularDamping`, `RigidBody.reset()`, and 16-bit `collisionGroup` / `collisionMask` pair filtering
    - Plain-penalty articulation joints (`fixed`, `ball`, `revolute`, `prismatic`, `distance`) with PD drives, angle/distance limits, live `setTargetPosition()` / `setTargetVelocity()`, and `collideConnected` control
    - Full GPU dynamic **rigid–rigid contact manifolds** across all 6 primitive pairs (including SAT + Sutherland–Hodgman 4-point box–box clipping and piecewise-quadratic capsule–box) plus dynamic rigid bodies against static/kinematic analytic `plane`, `sphere`, `capsule`, `box`, and `cylinder` colliders, with indirect GPU dispatch and automatic `2×` overflow buffer growth
    - Two-way rigid ↔ cloth/soft-body contact coupling + DAT anti-tunneling truncation + two-way particle–rigid-body `addAttachment()` springs, all inside a single shared `GPUComputePassEncoder`
- **Pretrained weights bundled** (`nedo-2026-12-05`, 113,574 params; lazy-loaded `nedo-rigid-pr8`, 455,048 params; optional local-frame `nedo-deformable-local-pr8`, 113,380 params — all Apache-2.0) in compact binary `.nedw` v1/v2 FP32 & FP16 formats with CRC32 verification.

---

## Downstream Integration Guide & Agent Reference

> **Building an app or using an AI coding agent with `nedo-web-sim`?** Every npm install ships two self-contained guides inside `node_modules/nedo-web-sim/`:
> - **[GUIDE.md](GUIDE.md)** (`nedo-web-sim/guide`): Complete task recipes, exact `collider.setTransform` contracts (including Three.js bone-to-capsule helper), SI safe-parameter tables, character-cloth rigging checklist, and Symptom → Fix troubleshooting.
> - **[llms.txt](llms.txt)** (`nedo-web-sim/llms.txt`): Compact, token-efficient API index & top-10 gotchas formatted for coding agents.

### Pick Your Recipe (Task → Configuration)

| Workload | `fixedDt` | `solverIterations` | Key Flags & Helpers |
| --- | :---: | :---: | --- |
| **Static cloth drape / curtains** | `1 / 300` | `5` | `contact: { refreshMode: 'dat-exact' }`, `weldSurfaceMesh()` + `renderToSim`, `createThreeBinding` |
| **Animated character / avatar cloth** | `1 / 180`–`1 / 240` | `4`–`5` | `kinematicInterpolation: true`, `contact: { refreshMode: 'dat-exact', analyticSurfaceContact: true, queryRadius: 0.014, bodyContactRadius: 0.008–0.01 }` (`restExclusionRadius > queryRadius`), `preloadPipelines: ['cloth', 'selfContact', 'skinning', 'analyticSurface']`, `createThreeSyncGroup` |
| **Soft body + high-res visual mesh** | `1 / 300` | `5` | `contact: { refreshMode: 'substep', tetInversionGuard: true }`, `selfContact: false` on convex solids, `computeBarycentricEmbedding()` |
| **Articulated rigid + two-way coupling** | `1 / 240` | `6` (`rigid.iterations: 10`) | `rigid: { iterations: 10 }`, `preloadPipelines: ['rigid', ...]`, `createThreeRigidBinding` |
| **Many pooled bodies (10–40+)** | `1 / 240` | `5` | One `World`, `enabled: false` pool, `body.setEnabled(true)` + `body.reset()`, `sleeping: { enabled: true }`, `createThreeSyncGroup({ autoUpdateBounds: true })` |
| **Three.js `WebGLRenderer`** | `1 / 300` | `5` | Omit `device` in `createWorld()`; `createThreeBinding` auto-uses `'webgl-async-ring'` |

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
| `nedo-web-sim/three` | `createThreeBinding`, `createThreeRigidBinding`, `createThreeSyncGroup`, `getWebGPUDevice`, `createGeometryFromCloth`, `createGeometryFromTetMesh` | `three` (optional peer) |
| `nedo-web-sim/webgl` | `AsyncReadbackBridge`, `createWebGLReadbackBridge` (triple-buffered non-blocking `MAP_READ` ring for raw WebGL / Canvas) | None |
| `nedo-web-sim/weights` | `loadDefaultWeights('fp32' \| 'fp16')`, `loadRigidWeights('fp32' \| 'fp16')`, `loadLocalDeformableWeights('fp32' \| 'fp16')`, and bundled `.nedw` URLs | None |
| `nedo-web-sim/testing` | CPU reference solver, GNN forward reference, triangle-triangle intersection & inverted-tet diagnostics | None |
| `nedo-web-sim/guide` / `nedo-web-sim/llms.txt` | Bundled downstream cookbook (`GUIDE.md`) and compact agent reference (`llms.txt`) | None |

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
// Pre-warm only the pipeline groups your scene uses to avoid first-frame shader compilation hitches
await world.warmPipelines(['cloth', 'selfContact', 'skinning']);

const clothData = createClothGrid({ width: 0.9, height: 0.9, segmentsX: 28, segmentsY: 28, center: [0, 0.7, 0] });
const cloth = world.addCloth({
  positions: clothData.positions,
  triangles: clothData.triangles,
  material: {
    ...ClothPresets.cotton,
    strainDamping: 0.001, // rotation-invariant Rayleigh damping (settles flutter without dragging drape)
  },
});
world.addCollider({ type: 'sphere', center: [0, 0.25, 0], radius: 0.22 });
world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

const geom = createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x38bdf8, side: THREE.DoubleSide }));
scene.add(mesh);

const binding = createThreeBinding({ renderer, world, body: cloth, mesh });

// Render loop (zero per-frame heap allocations; real elapsed frame delta)
let prev = performance.now();
let needsSync = true;
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  // world.advance(dt) batches all substeps into 1 GPU compute pass and returns how many ran
  if (world.advance(dt) > 0 || needsSync) {
    needsSync = false;
    binding.update(); // GPU-to-GPU copy (mode === 'webgpu-direct'), skipped on 0-substep / sleeping frames
  }
  renderer.render(scene, camera);
});
```

#### Production Best Practices (Used in [Atelier Nocturne](examples/atelier/main.ts), [Gelée](examples/gelee/main.ts), [Mécanique](examples/mecanique/main.ts), [Cascade](examples/cascade/main.ts) & [Dancer](examples/dancer/main.ts))
- **Animated characters & moving kinematic rigs**: set `kinematicInterpolation: true`, keep `contact.refreshMode: 'dat-exact'` (default — never use `'substep'` for fast/multi-layer cloth), enable `contact.analyticSurfaceContact: true` so thin limbs/capsules never poke between coarse cloth triangles, pass `(midpoint, deltaQuat)` to `capsule.setTransform()`, update colliders + `setPinTargets()` + bulk `world.setSpringTargets()` once per render frame, pass `{ teleport: true }` (`KinematicTransformOptions`) on resets/cuts (alongside `body.reset()`, which atomically resets `pinTargets`/`prevPinTargets`), and call `syncGroup.advanceAndSync(dt)` for **1** `queue.submit()` per frame. See [GUIDE.md](GUIDE.md) for the copy-pasteable `bindBoneCapsule()` helper and character-rigging checklist.
- **Multi-instance scenes & rebuild-free pooling**: put all simultaneous cloth and soft-body instances in **one** shared `World` (never one `World` per object) so all vertices execute in one batched GNN forward pass per iteration; pre-allocate pooled bodies with `enabled: false` and toggle live with `body.setEnabled(true/false)` + `body.reset(pos, vel)` without topology rebuilds; use `collisionGroup` / `collisionMask` bitmasks on bodies and colliders to isolate layers. When teleport-spawning via `body.reset()`, leave a small air gap from nearby active bodies so separating-plane DAT never starts from an initial interpenetration.
- **Per-body GPU sleeping & support-loss waking**: enable `sleeping: { enabled: true }` so idle bodies enter per-body GPU active-mask sleep while awake bodies keep simulating; sleeping bodies auto-wake on AABB overlap with active bodies, and calling `body.setEnabled(false)` or `body.reset()` automatically wakes any sleeping bodies resting on the moved/disabled body's previous AABB (while leaving distant sleepers asleep).
- **Thin rods, bars, and pegs against coarse meshes**: analytic SDF colliders evaluate at vertices by default (`analyticSurfaceContact: false`) for upstream parity. When thin `capsule` or `sphere` obstacles (or `box`/`cylinder` rims) interact with coarse cloth or tetrahedral meshes, enable `contact: { analyticSurfaceContact: true }` and include `'analyticSurface'` in `preloadPipelines` / `warmPipelines()` to evaluate exact triangle–capsule/sphere closest-point contact & swept DAT truncation (with per-triangle AABB early-out) plus 4-point edge-midpoint/centroid interior sampling for `box`/`cylinder` (infinite planes are skipped automatically with zero double-counting).
- **Batched Three.js frame sync & frustum culling**: for scenes with multiple `ThreeBinding` / `ThreeRigidBinding` instances, pass `disableFrustumCulling: false` on each `createThreeBinding()`, wrap all bindings in `createThreeSyncGroup({ renderer, world, bindings, autoUpdateBounds: true })`, and call `syncGroup.advanceAndSync(dt)` once per frame — merging physics substeps, all GPU skinning passes, all vertex/normal buffer copies, and epoch-guarded non-blocking GPU-AABB `boundingSphere` updates into **1** `GPUCommandEncoder` and **1** `queue.submit()`.
- **Compact convex soft bodies & high-res embedded visual skins**: pass `selfContact: false` per body on `addSoftBody()` (keeps full inter-body collisions active while skipping redundant intra-body VT/EE broadphase work), combine with `contact: { refreshMode: 'substep', tetInversionGuard: true }`, and bind a single `createThreeBinding({ renderer, world, body, mesh, embedding, syncNormals: true })` (`normalMode: 'recompute'` for C¹ smooth mirror-glaze reflections; `'cofactor'` for zero-atomic O(V) normals at ~0.05 ms/frame on 72K verts). In `'webgpu-direct'` mode, embedded-only soft bodies automatically skip redundant packed position/normal export (`renderExport`), while `body.readPositions()` and diagnostics remain exact.
- **Zero-stutter WebGPU startup & shared GPU budget**: pre-warm only the pipeline groups your scene uses via `preloadPipelines` (e.g. `['cloth', 'tet', 'selfContact', 'skinning', 'telemetry', 'analyticSurface']`), share a single Three.js `NodeMaterial` across pooled instances (driving per-instance tints via geometry attributes instead of cloning materials), and call `await renderer.compileAsync(scene, camera); renderer.render(scene, camera);` (with pooled meshes briefly visible) before preroll/revealing the canvas so Three.js allocates vertex `GPUBuffer`s upfront.
- **Rigid bodies & interactive controls**: for rigid/coupled scenes, use `precision: 'auto'` and pre-warm `'rigid'`. For interactivity, use bulk `body.setExternalForces(buf)`, a force-capped patch `body.grab(vertex, target, { stiffness, radius, maxForce, damping })`, `body.createReadbackStream()`, and `world.readTelemetry()`.

### 2. Three.js `WebGLRenderer` (Headless WebGPU + Async Ring Bridge)

When rendering with Three.js `WebGLRenderer`, omit `device` so `nedo-web-sim` creates an internal headless `GPUDevice`. `createThreeBinding()` automatically uses a triple-buffered non-blocking `MAP_READ` ring (at most 1 readback in flight; synchronous `binding.update()` with 1-frame async latency and zero main-thread stalls).

```ts
import * as THREE from 'three';
import { createWorld, createTetBox, SoftBodyPresets } from 'nedo-web-sim';
import { createThreeBinding, createGeometryFromTetMesh } from 'nedo-web-sim/three';

const renderer = new THREE.WebGLRenderer({ antialias: true });
const world = await createWorld({
  fixedDt: 1 / 300,
  solverIterations: 5,
  precision: 'auto',
  contact: { refreshMode: 'substep', tetInversionGuard: true },
  sleeping: { enabled: true, speedThreshold: 0.002, quietTime: 1.5 },
});
await world.warmPipelines(['tet', 'selfContact', 'skinning']);

const cubeData = createTetBox({ size: [0.24, 0.24, 0.24], cells: [4, 4, 4], center: [0, 0.5, 0] });
const jelly = world.addSoftBody({
  positions: cubeData.positions,
  tetrahedra: cubeData.tetrahedra,
  selfContact: false, // convex solid: skip intra-body VT/EE while keeping inter-body collisions
  material: { ...SoftBodyPresets.jelly, dampingRate: 0.12, strainDamping: 0.0015 },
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

### 4. Rigid Bodies, Articulations & Two-Way Coupling (`NeDORigid`)

Pass `rigid: true` (or a `RigidOptions` object) to `createWorld()` to lazy-load `NeDORigid` alongside the deformable solver. Both solvers share a single `GPUComputePassEncoder` per frame, and `precision: 'auto'` automatically selects `shader-f16` `vec4<f16>` kernels and bundled FP16 weights for both when the adapter supports it:

```ts
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { createWorld, createClothGrid, ClothPresets } from 'nedo-web-sim';
import {
  createThreeBinding,
  createThreeRigidBinding,
  createGeometryFromCloth,
  getWebGPUDevice,
} from 'nedo-web-sim/three';

const renderer = new WebGPURenderer({ antialias: true });
await renderer.init();

const world = await createWorld({
  device: getWebGPUDevice(renderer),
  fixedDt: 1 / 240,
  solverIterations: 6, // deformable NeDO iterations/substep
  precision: 'auto',   // uses shader-f16 vec4<f16> kernels for BOTH deformable & NeDORigid when supported
  rigid: {
    iterations: 10,    // NeDORigid iterations/substep (default: 10)
    contactStiffness: 2e4,
    contactDamping: 2.0,
  },
});
await world.warmPipelines(['rigid', 'cloth', 'selfContact', 'skinning']);
world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });

// 1. Dynamic rigid pendulum arm hung from the world via a PD-driven revolute joint
const arm = world.addRigidBody({
  position: [0, 1.0, 0],
  density: 600,
  angularDamping: 0.05,
  shapes: [{ type: 'box', halfExtents: [0.04, 0.25, 0.04], friction: 0.6 }],
});
const hinge = world.addJoint({
  type: 'revolute',
  parent: null,              // anchor directly to the static world frame
  child: arm,
  parentAnchor: [0, 1.25, 0],
  childAnchor: [0, 0.25, 0],
  axis: [0, 0, 1],
  limitLower: -1.2,
  limitUpper: 1.2,
  driveStiffness: 18,
  driveDamping: 2.5,
});

// 2. Two-way coupled silk pennant attached to the swinging rigid arm
const clothData = createClothGrid({ width: 0.36, height: 0.26, segmentsX: 14, segmentsY: 10, center: [0.18, 0.88, 0] });
const pennant = world.addCloth({
  positions: clothData.positions,
  triangles: clothData.triangles,
  material: { ...ClothPresets.silk, strainDamping: 0.001 },
});
// Attach left edge vertices to the rigid arm (two-way force & torque transfer)
for (let row = 0; row <= 10; row++) {
  world.addAttachment({ body: arm, deformable: pennant, vertexIndex: row * 15, stiffness: 8e3, damping: 2.0 });
}

const armBinding = createThreeRigidBinding(arm, armMesh);
const clothMesh = new THREE.Mesh(
  createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs),
  new THREE.MeshStandardMaterial({ color: 0xe11d48, side: THREE.DoubleSide }),
);
scene.add(clothMesh);
const clothBinding = createThreeBinding({ renderer, world, body: pennant, mesh: clothMesh });

// Render loop: live joint target updates (no topology rebuild) + synchronous zero-alloc bindings
let prev = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  hinge.setTargetPosition(0.55 * Math.sin(now * 0.002));
  if (world.advance(dt) > 0) {
    armBinding.update();   // synchronous, zero-alloc (works on both WebGPURenderer & WebGLRenderer)
    clothBinding.update(); // direct GPU-to-GPU copy on WebGPURenderer
  }
  renderer.render(scene, camera);
});
```

### 5. Multi-Instance Pooling, Collision Layers & Batched `ThreeSyncGroup`

For games and interactive scenes with dozens of simultaneous deformables (like [Cascade](examples/cascade/main.ts)), keep all instances inside **one** `World`, pre-allocate pooled bodies with `enabled: false`, isolate layers with 16-bit `collisionGroup`/`collisionMask`, enable `analyticSurfaceContact: true` when thin bars/pegs hit coarse meshes, and batch all physics + skinning + buffer copies + frustum bounds into **1** `queue.submit()` via `createThreeSyncGroup()`:

```ts
import { createWorld, createTetSphere, computeBarycentricEmbedding, SoftBodyPresets } from 'nedo-web-sim';
import { createThreeBinding, createThreeSyncGroup, getWebGPUDevice } from 'nedo-web-sim/three';

const LAYER_ORBS = 1;
const LAYER_STAGE = 2;

const world = await createWorld({
  device: getWebGPUDevice(renderer),
  fixedDt: 1 / 240,
  solverIterations: 5,
  precision: 'auto',
  contact: {
    refreshMode: 'substep',
    tetInversionGuard: true,
    analyticSurfaceContact: true, // exact triangle–capsule/sphere SDF & DAT (prevents thin-bar skewering)
  },
  sleeping: { enabled: true, speedThreshold: 0.045, quietTime: 0.55 },
  preloadPipelines: ['tet', 'selfContact', 'skinning', 'telemetry', 'analyticSurface'],
});

// Thin metal bar collider (requires analyticSurfaceContact: true for coarse 64-vert spheres)
world.addCollider({
  type: 'capsule',
  a: [-0.4, 0.35, 0],
  b: [0.4, 0.35, 0],
  radius: 0.012,
  collisionGroup: LAYER_STAGE,
  collisionMask: LAYER_ORBS,
});

// Pre-allocate 32 pooled soft bodies (zero topology rebuilds when spawning/retiring!)
const unitCage = createTetSphere({ radius: 0.055, resolution: 3, center: [0, 0, 0] }); // 64 verts (aligned!)
const unitEmbedding = computeBarycentricEmbedding(visPositions, unitCage.positions, unitCage.tetrahedra);
const bindings = [];
const pool = [];

for (let i = 0; i < 32; i++) {
  const body = world.addSoftBody({
    positions: unitCage.positions,
    tetrahedra: unitCage.tetrahedra,
    selfContact: false,             // skip intra-body self-contact while keeping inter-orb contact active
    collisionGroup: LAYER_ORBS,
    collisionMask: LAYER_ORBS | LAYER_STAGE,
    enabled: false,                 // disabled in pool; toggle live via body.setEnabled(true/false)
    material: SoftBodyPresets.rubber,
  });
  const mesh = new THREE.Mesh(visGeom.clone(), sharedOrbMaterial);
  mesh.visible = false;
  scene.add(mesh);
  const binding = createThreeBinding({
    renderer,
    world,
    body,
    mesh,
    embedding: unitEmbedding,
    normalMode: 'cofactor',         // zero-atomic O(V) normals; auto-skips unused renderExport on GPU
    disableFrustumCulling: false,   // safe with syncGroup autoUpdateBounds: true
  });
  bindings.push(binding);
  pool.push({ body, mesh });
}

// One batched encoder & queue.submit() for world.advance + 32 GPU skins + copies + GPU-AABB bounds
const syncGroup = createThreeSyncGroup({
  renderer,
  world,
  bindings,
  autoUpdateBounds: true,
  boundsUpdateInterval: 2,
});

// Live spawn / recycle with zero topology rebuild (leave an air gap from active bodies):
function spawnPooled(idx: number, positions: Float32Array, velocities: Float32Array) {
  pool[idx].body.setEnabled(true);
  // Each supplied snapshot must have vertexCount * 3 finite values.
  pool[idx].body.reset(positions, velocities); // wakes any sleepers resting on its old AABB
  pool[idx].mesh.visible = true;
}

// Per-frame loop:
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  syncGroup.advanceAndSync(dt);
  renderer.render(scene, camera);
});
```

### 6. Selecting Model Weights & Precision

Deformable (`NeDO`) and rigid (`NeDORigid`) simulation use separate pretrained `.nedw` checkpoints, both selectable independently via `createWorld()` and `nedo-web-sim/weights`:

```ts
import { createWorld } from 'nedo-web-sim';
import {
  DEFAULT_WEIGHTS_FP16_URL,
  DEFAULT_WEIGHTS_FP32_URL,
  RIGID_WEIGHTS_FP16_URL,
} from 'nedo-web-sim/weights';

// Default behavior:
// - `weights` omitted -> bundled `nedo-2026-12-05` (`modelKind: 'deformable-v1'`, 113,574 params, 444 KiB FP32 / 222 KiB FP16)
// - `rigid` omitted   -> zero rigid weights downloaded
// - `rigid: true`     -> lazy-loads `nedo-rigid-pr8` (`modelKind: 'rigid'`, 455,048 params, 1.74 MiB FP32 / 889 KiB FP16)
// - `precision`       -> `'fp32'` (default), `'f16'`, or `'auto'` (applies to BOTH solvers + bundled downloads)
const world = await createWorld({
  precision: 'auto',
  // Optional: supply a custom/pinned deformable-v1 `.nedw` URL or ArrayBuffer
  weights: DEFAULT_WEIGHTS_FP16_URL, // or DEFAULT_WEIGHTS_FP32_URL
  rigid: {
    // Optional: override the rigid checkpoint (must be a `.nedw` v2 checkpoint with modelKind === 'rigid')
    weights: RIGID_WEIGHTS_FP16_URL,
    iterations: 10,
  },
});
```

> **Note on `LOCAL_DEFORMABLE_WEIGHTS_*`**: `nedo-web-sim/weights` also exports the converted Newton Neural PR #8 local-frame deformable checkpoint (`modelKind: 'deformable-local'`, 113,380 params) as a `.nedw` v2 binary artifact (`loadLocalDeformableWeights`). `createWorld({ weights })` validates `modelKind === 'deformable-v1'` and throws `ConfigValidationError` if given a `'deformable-local'` or `'rigid'` checkpoint.

---

## SI Units & Material Presets

All API quantities use **SI units** in a **right-handed Cartesian** frame: meters (`m`), seconds (`s`), kilograms (`kg`), Newtons (`N`), Pascals (`Pa`). Gravity is an arbitrary 3D vector (default `[0, -9.81, 0]`).

### Cloth Presets (`ClothPresets`)

| Preset | `density` (kg/m²) | `triKe` (N/m) | `triKa` (N/m) | `edgeKe` (N·m) | `friction` | `dampingRate` (1/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `ClothPresets.silk` | `0.12` | `8.0` | `16.0` | `1e-4` | `0.35` | `0.2` |
| `ClothPresets.cotton` | `0.20` | `10.0` | `20.0` | `3e-4` | `0.60` | `0.2` |
| `ClothPresets.denim` | `0.40` | `25.0` | `50.0` | `1.5e-3` | `0.75` | `0.4` |
| `ClothPresets.canvas` | `0.50` | `40.0` | `80.0` | `3e-3` | `0.70` | `0.5` |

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

- **`validateClothMesh(positions, triangles)` / `validateTetMesh(positions, tetrahedra)`**: checks finiteness, bounds, degenerate triangles, and inverted, zero-volume, or duplicate tetrahedra. Reports identify offending indices; body creation rejects invalid meshes with `MeshValidationError`.
- **`weldSurfaceMesh(positions, triangles, epsilon?)`**: welds UV/normal-seam vertices within Euclidean distance `epsilon` (meters) of a retained vertex and returns `{ simPositions, simTriangles, renderToSim, removedDuplicates }`. Pass `renderToSim` to `createThreeBinding({ ..., renderToSim })` to keep original UV seams intact on GPU!
- **`computeBarycentricEmbedding(visualPositions, tetPositions, tetrahedra)`**: embeds a high-resolution Three.js visual mesh into a tetrahedral simulation cage. Exterior vertices use the nearest tetrahedron by surface distance and keep their rest positions through extrapolation. Pass `embedding` to `createThreeBinding({ ..., embedding, normalMode })` for GPU-accelerated barycentric skinning (`renderSkin.wgsl`) with either exact area-weighted `'recompute'` normals (default, `< 1e-3` cross-backend parity) or zero-atomic O(V) `'cofactor'` normals (`cof(F) · n_rest`, ~3× faster on dense meshes).
- **`createTetSurfaceSocket(...)` / `createClothSurfaceSocket(...)` / `sampleSurfaceSocket(socket, positions)`**: attaches rigid accessories (eyes, hats, props, particle emitters) to a deforming cloth or tetrahedral mesh with an orthonormal tangent/normal frame computed via the local deformation gradient.
- **`world.readTelemetry()` & `body.createReadbackStream()`**: GPU-reduced 80-byte-per-body gameplay telemetry (center of mass, total mass, mean velocity, kinetic energy, max speed, world AABB, grounded mass fraction, contact vertex count, total contact load; disabled pooled bodies report zero dynamic/contact metrics) and non-blocking triple-buffered `MAP_READ` streams for positions, velocities, and normals.

---

## Measured Hardware Benchmarks

Measured via `npm run bench` (Playwright driving real Google Chrome with hardware WebGPU; 60 substeps submitted in 60 Hz batches of 5 substeps at `dt = 1/300 s`, `solverIterations = 5`, `dat = true`, `queryRadius = 0.015 m`):

- **Tested Environment**: Apple M5 (macOS, `vendor: apple`, `architecture: metal-3`), Google Chrome 158, `shader-f16: true`.
- **Untested Environments**: Windows (D3D12/NVIDIA/AMD), Linux (Vulkan), Safari, Firefox, and iOS/Android mobile GPUs are **untested**; do not assume identical throughput without measuring on target hardware.

| Workload | Vertices | Elements | Precision | Active Contacts (VT / EE) | ms / substep | Effective 60 Hz FPS (5 substeps/frame) | Real-Time Factor | Inverted Tets |
| --- | ---: | --- | :---: | --- | ---: | ---: | ---: | ---: |
| **Squishy Ball (`dat-exact`)** | 1,331 | 6,000 tets | `fp32` | 409 / 1,503 | **1.933 ms** | **103.4 FPS** | **1.72×** | 0 |
| **Squishy Ball (`dat-exact`)** | 1,331 | 6,000 tets | `f16` | 414 / 1,513 | **1.645 ms** | **121.6 FPS** | **2.03×** | 0 |
| **Squishy Ball (`substep` refresh)** | 1,331 | 6,000 tets | `fp32` | 406 / 1,491 | **1.692 ms** | **118.2 FPS** | **1.97×** | 0 |
| **Squishy Ball (`substep` refresh)** | 1,331 | 6,000 tets | `f16` | 410 / 1,508 | **1.397 ms** | **143.2 FPS** | **2.39×** | 0 |
| **Squishy Ball (`selfContact: false`)** | 1,331 | 6,000 tets | `fp32` | 0 / 0 | **1.295 ms** | **154.4 FPS** | **2.57×** | 0 |
| **Squishy Ball (`selfContact: false`)** | 1,331 | 6,000 tets | `f16` | 0 / 0 | **0.975 ms** | **205.1 FPS** | **3.42×** | 0 |
| **3-Layer Cloth Sphere** | 2,883 | 5,400 tris | `fp32` | 26,633 / 81,718 | **3.107 ms** | **64.4 FPS** | **1.07×** | 0 |
| **3-Layer Cloth Sphere** | 2,883 | 5,400 tris | `f16` | 26,337 / 80,438 | **2.858 ms** | **70.0 FPS** | **1.17×** | 0 |
| **High-Res Cloth (10K)** | 10,201 | 20,000 tris | `fp32` | 138,760 / 316,178 | **8.188 ms** | **24.4 FPS** | **0.41×** | 0 |
| **High-Res Cloth (10K)** | 10,201 | 20,000 tris | `f16` | 138,760 / 316,178 | **7.193 ms** | **27.8 FPS** | **0.46×** | 0 |

### Realistic Downstream Multi-Instance & Render-Contention Benchmarks (`npm run bench`, Apple M5 / Chrome 158 WebGPU, `f16`)

| Workload | Bodies / Colliders | Vertices | Active Contacts (VT / EE) | ms / substep | Effective 60 Hz FPS (5 substeps/frame) | Inverted Tets |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Crowded Level (24 bodies, 24 groups, all awake)** | 24 / 1 | 2,796 | 0 / 0 | **1.910 ms** | **104.7 FPS** | 0 |
| **Crowded Level (24 bodies: 4 active + 20 sleeping)** | 24 / 1 | 2,796 | 0 / 0 | **0.944 ms** | **211.9 FPS** (**2.02×** vs all awake) | 0 |
| **Multi-Character Cloth (8 capes, 97 colliders)** | 8 / 97 | 3,528 | 749 / 1,981 | **2.754 ms** | **72.6 FPS** | 0 |
| **Mixed-Scale World (1 coarse curtain + 8 fine soft bodies)** | 9 / 1 | 1,121 | 0 / 0 | **1.194 ms** | **167.5 FPS** | 0 |

- **Render + Sim Contention (12 embedded soft bodies + 4 cloths = 16 bindings, Three.js `WebGPURenderer` @ 1280×800 PBR + shadows, 5 substeps/frame)**: **`12.5 ms` p50 / `14.7 ms` p95** full rendered frame with `createThreeSyncGroup` (1 `queue.submit()` + `autoUpdateBounds: true`, vs `12.5 ms` p50 / `13.9 ms` p95 unbatched across 17 submits).

### NeDORigid, Articulation & Coupled Rigid–Soft Benchmarks (`npm run bench`, Apple M5 / Chrome 158 WebGPU, FP32)

| Workload | Rigid Bodies / Joints | Soft Verts | Timestep | Iterations | Active Rigid Contacts | ms / substep | Effective 60 Hz FPS | Real-Time Factor | Inverted Tets / Overflow |
| --- | --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **6-Link Revolute Chain** | 6 / 6 revolute | 0 | `1/240 s` | `10r` | 0 | **1.176 ms** | **212.6 FPS** (4 substeps/frame) | **3.54×** | 0 / 0 |
| **5-Box Stack (`nedo_box_stack`)** | 5 / 0 | 0 | `1/240 s` | `10r` | 16 | **1.229 ms** | **203.4 FPS** (4 substeps/frame) | **3.39×** | 0 / 0 |
| **20-Box Dense Pile** | 20 / 0 | 0 | `1/240 s` | `10r` | 65 | **1.221 ms** | **204.8 FPS** (4 substeps/frame) | **3.41×** | 0 / 0 |
| **Coupled Gripper + Soft Cube** | 3 / 3 prismatic | 125 (320 tets) | `1/300 s` | `8d / 10r` | 0 | **2.920 ms** | **68.5 FPS** (5 substeps/frame) | **1.14×** | 0 / 0 |

### Full Rendered Showcase Benchmarks (`npm run bench`, Three.js `WebGPURenderer` @ 1280×800 / 1280×720)

| Showcase | Sim Mesh | Visual Mesh / Bindings | Precision | Rendered Frame (p50 / p95) | Physics ms / substep | Effective 60 Hz Physics FPS | Real-Time Factor | Inverted Tets |
| --- | --- | --- | :---: | --- | ---: | ---: | ---: | ---: |
| **Atelier Nocturne** (`wind=50, turn=50`, 41 kinematic colliders) | 2,138 v / 4,128 tris | welded UV seams / 1 binding | `f16` | **16.7 / 16.7 ms** (60.5 FPS) | **2.205 ms** | **90.7 FPS** | **1.51×** | 0 |
| **Gelée** (4 desserts, active jolt, PBR transmission/clearcoat) | 1,216 v / 4,596 tets | 58,016 verts / 4 bindings | `f16` | **16.7 / 33.2 ms** (57.7 FPS) | **1.617 ms** | **123.7 FPS** | **2.06×** | 0 |
| **Dancer** (Dance 2, 2-layer couture gown + cape, 50 colliders, `analyticSurfaceContact: true`, `1/180 s`) | 2,520 v / 4,560 tris | welded UV seams / 2 bindings | `f16` | **16.7 / 33.4 ms** (52.8 FPS) | **2.737 ms** | **121.8 FPS** (3 substeps/frame) | **2.03×** | 0 |

- **Pipeline Initialization (per-`GPUDevice` async cache)**: **`12.3 ms`** cold core compilation (`+19.3 ms` optional `warmPipelines(['tet', 'skinning', 'telemetry'])`); **`0.6 ms`** for subsequent `createWorld()` calls sharing the same `GPUDevice`.
- **72,361-Vertex Barycentric GPU Skinning**: **`0.172 ms/frame`** with `normalMode: 'recompute'` vs. **`0.067 ms/frame`** with zero-atomic `normalMode: 'cofactor'` (**2.6× faster**).
- **WebGL Async Staging Ring (`AsyncReadbackBridge`, 2,809 verts, positions + smooth normals)**: non-blocking triple-buffered `MAP_READ` ring averaged `8.9 ms` total main-thread loop time (including `8 ms` frame pacing) with zero GPU stalls and automatic in-flight backpressure.
- **Interactive Edits on 10K Cloth (`pinVertex` + localized `applyForce` every frame, 5 substeps/frame)**: **`0.0 ms` p50 / `0.1 ms` p95** CPU encode time (`31.52 ms` avg GPU frame) via batched GPU vertex patches and dirty-range force uploads.

---

## Known Limitations & Honest Notes

1. **WebGPU required for real-time simulation**: the `'webgpu'` backend requires `navigator.gpu` (Chrome/Edge desktop, Safari 26+, Firefox Nightly/WebGPU). The `'cpu-ref'` backend is intended for deterministic Node.js unit/parity tests and tiny meshes (< ~200 verts), not real-time interactive rendering.
2. **WebGL 1-frame async latency**: `ThreeBinding` in `'webgl-async-ring'` mode (`WebGLRenderer`) and `AsyncReadbackBridge` apply the latest completed GPU snapshot without blocking the main thread, introducing 1 frame of async readback latency.
3. **`trimesh` BVH colliders vs. analytic DAT**: `type: 'trimesh'` colliders evaluate signed closest-point contact & friction via GPU Flat-BVH traversal (`bvhTrimesh.wgsl`), while DAT anti-tunneling truncation currently covers analytic colliders (`plane`, `sphere`, `capsule`, `box`, `cylinder`), VT/EE deformable contacts, and tetrahedral volume preservation (`datTruncateTet.wgsl`). For thin high-speed rigid obstacles, prefer analytic primitives or conservative `fixedDt`.
4. **Contact pair buffer capacity, collider culling & overflow recovery**: default VT/EE capacities (`65,536` / `131,072`) cover dense multi-layer cloth scenes (~100K pairs). Overflow is never silently ignored: pairs exceeding capacity on the overflowing substep are dropped, a non-blocking GPU monitor (and idempotent `readDiagnostics()`) consumes each incident once, clears the GPU overflow counter, fires `world.on('contactOverflow', ...)` once, grows capacities bounded against `device.limits.maxStorageBufferBindingSize`, and forces a fresh spatial-hash rebuild on the next step (auto-growth is paused if `nanDetected` is active so a numerical fault never bloats GPU pair buffers). Per-body analytic collider broadphase culling supports up to `126` overlapping colliders per body on the fast path; exceeding `126` falls back safely to scanning all colliders and increments `WorldDiagnostics.colliderCullOverflow`. Call `world.growContactCapacities(vtCapacity, eeCapacity)` to pre-allocate VT/EE capacities manually.
5. **Caller-owned `encodeStep(encoder, count)` semantics**: per-step uniforms, collider poses, constraints, forces, and vertex patches are snapshotted in GPU command order, so multiple `encodeStep()` calls on the same `GPUCommandEncoder` preserve distinct settings. `world.simTime` and `world.stepCount` advance when `encodeStep()` is called; do not discard an encoded command buffer if you rely on those counters staying synchronized with GPU state. Automatic non-blocking rigid-body ring readback (`RigidBody.getPosition()`) requires `world.step()`, `world.advance()`, or `ThreeSyncGroup.stepAndSync()` (under bare `encodeStep()`, use `await rigidBody.readState()` for exact GPU poses).
6. **Thin colliders, body count ceiling & teleport-spawning under DAT**: analytic SDF colliders evaluate at vertices by default (`analyticSurfaceContact: false`) to match the upstream CPU oracle; enable `contact.analyticSurfaceContact: true` (supported identically on both `'webgpu'` and `'cpu-ref'` backends) when thin rods, bars, or pegs interact with coarse cloth/tet meshes — `capsule` and `sphere` use exact triangle–segment/point closest-point contact & DAT, while `box` and `cylinder` use 4-point face sampling (3 edge midpoints + centroid), so sub-edge-sized boxes/cylinders can still pass between sample points. Each `World` supports up to `4,096` deformable bodies (12-bit packed GPU body index, validated via `ConfigValidationError`). Because separating-plane DAT prevents interpenetrating triangles from moving deeper into each other, avoid teleporting two active deformables into initial overlap via `body.reset()` — leave a small clearance gap at spawn time.

---

## Development, Testing & Demos

```bash
# Launch the showcase gallery (Atelier Nocturne, Gelée, Mécanique, Cascade, Dancer — Three.js WebGPURenderer)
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

### Reproducing `.nedw` Weights from Upstream Checkpoints

The bundled deformable weights (`assets/weights/nedo-2026-12-05.{fp32,fp16}.nedw`) are deterministically converted from upstream `zhojyu/nedo` checkpoint `checkpoints/2026-12-05.pt` (`SHA-256: 2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`) using our dependency-free stdlib Python converter, and the Newton Neural PR #8 rigid / local-deformable checkpoints (`nedo-rigid-pr8.{fp32,fp16}.nedw`, `nedo-deformable-local-pr8.{fp32,fp16}.nedw`) are converted via `scripts/convert-newton-checkpoint.py`:

```bash
python3 scripts/convert-checkpoint.py /path/to/2026-12-05.pt --out-dir assets/weights
python3 scripts/convert-newton-checkpoint.py convert rigid /path/to/nedo_rigid.pt --out-dir assets/weights
python3 scripts/convert-newton-checkpoint.py convert deformable-local /path/to/nedo_deformable.pt --out-dir assets/weights
```

---

## Provenance, Attribution & License

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Algorithmic design and pretrained checkpoint (`2026-12-05.pt`) derived from **NeDO** ([zhojyu/nedo](https://github.com/zhojyu/nedo), commit `df8f8945dabcc45cb35e5b664cddb71f00b40c61`, Apache-2.0) and **NeDORigid** ([newton-physics/newton-neural#8](https://github.com/newton-physics/newton-neural/pull/8), Apache-2.0).
- Separating-plane Displacement-Aware Truncation (DAT) collision shaders adapted from **Newton** / `zhojyu/nedo/nedo/collision/{dat,separators}.py` (Copyright The Newton Developers, Apache-2.0).
- Clean-room WebGPU/WGSL implementation: no code was copied from non-open-source web demo bundles, and no third-party research mesh assets are redistributed (all tests and demos use built-in procedural mesh generators).

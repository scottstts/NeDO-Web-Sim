# AGENTS.md — Engineering Rules & Operating Contract for `nedo-web-sim`

This repository builds **`nedo-web-sim`**: a reusable, production-quality, web-native deformable, rigid-body, and articulated physics simulation library powered by the pretrained Neural Deformable Optimizer (`NeDO` & `NeDORigid`).

The project is engineered autonomously with strict correctness, numerical verification, performance, and maintainability standards. Follow every rule in this document without exception.

---

## Design Philosophy & Downstream Reality

`nedo-web-sim` is a **general-purpose real-time physics engine library** built to run inside real downstream applications (interactive Three.js scenes, web games, product configurators, robotics/avatar experiences) — not a narrow benchmark harness for isolated hero demos.

1. **Optimize for Real Downstream Workloads, Never Overfit to Synthetic Hero Cases**
   - Avoid architectural shortcuts that only hold for compact tabletop scenes (1–4 bodies, `<= 8` solver groups, small collider counts, static topology, physics owning 100% of the GPU).
   - Design data structures, broadphases, reductions, and lifecycles to scale smoothly across **many simultaneous heterogeneous instances** (cloths, soft bodies, rigid bodies), **spatial separation**, **mixed active/sleeping/distant states**, **dynamic enable/disable/pooling**, and **shared GPU frame budgets alongside heavy 3D rendering**.
   - Avoid brittle magic thresholds (`numGroups <= 8`, all-or-nothing world sleep, single global hash cell size poisoned by one large triangle, or brute-force $O(V \times C)$ loops) when a clean, general GPU primitive removes the cliff for all inputs.

2. **Upstream Provenance as a Stable Frame of Reference, Not a Straitjacket**
   - Upstream `zhojyu/nedo` and `newton-physics/newton-neural#8` define the mathematical formulation, pretrained model contracts, and numerical parity oracle — they are our stable anchor for physical correctness.
   - Where downstream web/game realities demand architectural extensions (multi-body broadphase/culling, per-body active masking & sleep, aligned group packing, rebuild-free body pooling, render-aware export & Three.js sync batching, simulation LOD/budgeting), build them cleanly on top of the exact solver contract: optimizations must either remain numerically faithful to the reference or be explicitly opt-in.

3. **Test-First Engineering (TDD) Grounded in Real Contracts**
   - For new capabilities, scaling fixes, and architectural upgrades, write the failing behavioral tests and realistic benchmarks **before** implementing the feature or kernel changes.
   - Tests and benchmarks must reflect real downstream usage patterns (multi-instance scenes, mixed active/sleeping bodies, many local colliders, mixed-scale meshes, render+sim GPU contention) alongside unit/parity invariants, keeping implementation focused on outcomes that matter rather than speculative micro-tweaks.

---

## 1. Core Engineering Invariants

1. **Zero Fabrication / Honest Engineering**
   - Never fake physics, claim penetration-free behavior without DAT + measured intersection checks, claim parity without numerical diffs, or invent benchmark numbers.
   - Never silently drop contacts, mask NaNs, or swallow WebGPU validation errors.
   - Every capability in README/API must be backed by automated tests and measured results on real hardware (explicitly state untested platforms as untested).

2. **Upstream Provenance & Clean-Room Hygiene**
   - Upstream algorithmic references:
     - `zhojyu/nedo` @ commit `df8f8945dabcc45cb35e5b664cddb71f00b40c61` (Apache-2.0) and Newton-derived DAT (`nedo/collision/{dat,separators,body}.py`, Apache-2.0).
     - `newton-physics/newton-neural#8` @ commit `64911417bcb9b3fcd5105087c52ba47da4ac3733` (Apache-2.0) for `NeDORigid`, plain-penalty joints, and rigid contact formulations.
   - Pretrained checkpoints:
     - `checkpoints/2026-12-05.pt` (`SHA-256: 2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`).
     - `nedo_rigid.pt` (`SHA-256: 1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be`).
     - `nedo_deformable.pt` (`SHA-256: 11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005`).
   - **Never copy or adapt code from `zhoujingyu.com/nedo/`** (no open-source license grant).
   - **Never redistribute third-party research mesh assets (`nedo-examples.zip`)**. Use our own procedural mesh generators for all demos and tests.
   - Preserve Apache-2.0 attribution for NeDO and The Newton Developers in `NOTICE` and file headers of ported collision/DAT/rigid modules.

3. **Renderer Independence & Dependency Discipline**
   - `src/core/**` MUST have **zero** imports of `three`, DOM globals (`document`, `window`, `HTMLCanvasElement`), or ML runtimes (`onnxruntime-web`, `@tensorflow/tfjs`).
   - `three` is strictly an **optional peer dependency** imported only inside `src/three/**`.
   - Core WebGPU compute uses **handwritten WGSL** only.
   - Never destroy a caller-owned `GPUDevice`. Destroy an internally created `GPUDevice` on `world.dispose()`.

4. **SI Units & Coordinate Conventions**
   - Right-handed Cartesian coordinates, meters (`m`), seconds (`s`), kilograms (`kg`), Newtons (`N`), Pascals (`Pa`).
   - Gravity is an arbitrary 3D vector (default `[0, -9.81, 0] m/s²`).
   - Forces are in Newtons (`N`); impulses are in Newton-seconds (`N·s`, changing velocity by `J / m`).

5. **Documentation & Codebase Synchronization (Mandatory)**
   - Every verified change to APIs, kernels, precision modes, weights, performance, limitations, examples, or architecture MUST be reflected across the entire codebase before committing — especially `README.md` (Quick Starts, Subpath Exports, Presets, Measured Hardware Benchmarks, Known Limitations), `docs/design.md`, living specs, `package.json` metadata, gallery `index.html`, `NOTICE`, and public JSDoc/file headers. (Historical input briefs such as `docs/nedo-web-agent-brief.md` remain untouched as provenance.)
   - Never leave stale API examples, outdated limitation claims, obsolete shader/layout descriptions, or superseded benchmark numbers behind after modifying code.
   - Only document behavior and numbers that are verified by automated tests or fresh measured runs on real hardware.

---

## 2. WebGPU & WGSL Rules

1. **Baseline Spec Compatibility (`<= 8` storage buffers per shader stage)**:
   - Every compute pipeline MUST bind at most **8 storage buffers** (WebGPU default `maxStorageBuffersPerShaderStage = 8`) so the library works on every WebGPU adapter without elevated `requiredLimits`.
   - Pack all GNN weights for each solver into **one** flat `weights` storage buffer (`113,574` deformable / `455,048` rigid).
2. **Alignment & Memory Layout**:
   - Never use `array<vec3<f32>>` in WGSL storage buffers (16-byte stride mismatch with packed JS `Float32Array`). Use `array<vec4<f32>>` for aligned simulation state and flat `array<f32>` (`3u * i + c`) only where packed output is explicitly required (e.g., render vertex export).
3. **Standard Core WGSL Atomics Only**:
   - No `atomic<i64>` and no non-standard float `atomicAdd`.
   - Global 96-channel mean pool uses 2-pass workgroup `var<workgroup>` tree reduction.
   - Static elasticity (`stretching`, `bending`, `tet`) uses deterministic **element-buffer + static CSR vertex-gather** (1× FLOPs, zero atomic contention, bit-for-bit deterministic).
   - Dynamic contacts & springs use lock-free `atomicCompareExchangeWeak` (`atomicAddF32`) on `atomic<u32>`.
   - DAT truncation fractions (`t ∈ [0, 1]`) and non-negative spatial hash extents use monotonic bitcast `u32` `atomicMin` / `atomicMax`.
4. **Zero-Stall Inner Loop**:
   - Never call `mapAsync()` or `onSubmittedWorkDone()` inside `world.advance()` or `world.step()`.
   - Use `dispatchWorkgroupsIndirect` for conditional DAT contact refreshes and pair-count-driven narrow-phase/DAT dispatches so an entire frame encodes into one `GPUCommandEncoder`.
5. **No Silent Overflow**:
   - Spatial hash pair emission MUST check capacity and record overflow into an explicit `overflowCounts` GPU counter.
   - Overflow MUST be surfaced via diagnostics/events and trigger automatic capacity growth before subsequent steps.
6. **Precision Policy**:
   - FP32 is the universal correctness baseline.
   - Optional `f16` (`shader-f16`) applies ONLY to GNN weights and hidden activations (`h0`, `v` in deformable `NeDO`, and `vec4<f16>` linear projections in `NeDORigid`) while keeping physics energies/forces/contacts, parallel-transported history, gradients, RMS reductions, LayerNorm stats, `log_scale`, and DAT strictly in FP32. Always check `device.features.has('shader-f16')` before selecting `f16`.

---

## 3. Three.js & WebGL Interop Rules

1. **Three.js `WebGPURenderer` (target `three >= 0.180.0`, tested on `0.187.0`)**:
   - Isolate ALL access to `renderer.backend` inside `src/three/gpuBridge.ts`.
   - Primary path: GPU-to-GPU `copyBufferToBuffer` into standard `geometry.attributes.position` and `normal` (`VERTEX | COPY_DST`), keeping 100% compatibility with all materials and automatic shadow/depth passes.
   - Optional TSL path: expose `StorageBufferAttribute` handles for custom `NodeMaterial` shaders.
   - Always support automatic graceful fallback to async staging if `gpuBridge` detects an incompatible Three.js internal layout.
   - Keep `boundingSphere` or `frustumCulled` accurate so deforming meshes are never wrongly culled.
2. **Three.js `WebGLRenderer` & Raw WebGL**:
   - Use a headless internal `GPUDevice` + **triple-buffered non-blocking `MAP_READ` staging ring** (at most 1 in-flight readback, sequence IDs, synchronous zero-alloc `binding.update()`).
   - Document 1-frame async latency honestly.

---

## 4. API Design & Agent-Facing Usability Rules

1. **Strict Validation, Actionable Errors**:
   - Validate all meshes and configs at creation time; throw typed errors (`MeshValidationError`, `ConfigValidationError`, `WebGPUUnavailableError`, `DeviceLostError`) with exact offending indices and remediation hints.
2. **Zero Per-Frame Allocations**:
   - `world.advance()`, `world.step()`, `world.encodeStep()`, `collider.setTransform()`, `body.applyForce()`, and `binding.update()` MUST NOT allocate temporary TypedArrays or closures on the hot path.
3. **Complete Typing & Self-Documenting Exports**:
   - Strict TypeScript (`strict: true`, `noUnusedLocals`, `noUnusedParameters`, `verbatimModuleSyntax`).
   - Document SI units and valid ranges in JSDoc on every public option and parameter.
   - Ship presets (`ClothPresets`, `SoftBodyPresets`), procedural mesh builders (`createClothGrid`, `createTetBox`, `createTetSphere`), mesh utilities (`validateClothMesh`, `validateTetMesh`, `weldSurfaceMesh`, `computeBarycentricEmbedding`), and structured `getStats()` / `readDiagnostics()`.

---

## 5. Mandatory Testing & Verification Gates

Every milestone MUST pass its automated verification gate before committing and advancing:

| Suite | Command | Required Pass Criteria |
| --- | --- | --- |
| **Typecheck** | `npm run typecheck` | 0 TypeScript errors across library, tests, and demos |
| **Unit & Parity (Node/Vitest)** | `npm run test:unit` | • `.nedw` SHA-256 & header integrity<br>• CPU reference GNN vs PyTorch golden fixtures: `max_abs_err < 1e-5` on every intermediate & output tensor<br>• Central finite-difference checks on stretching, bending, Stable Neo-Hookean tet, contact, friction, spring, stitch energies: relative error `< 1e-4`<br>• Mesh validation, welding, barycentric embedding, fixed-step accumulator, error paths |
| **Browser WebGPU E2E & Physics** | `npm run test:browser` | Runs in real Chromium with WebGPU enabled (Playwright):<br>• WebGPU GNN & 10-step cloth/tet trajectories vs CPU reference (`< 1e-4`)<br>• `f16` vs `fp32` parity check for both deformable `NeDO` and `NeDORigid`<br>• 0 self-intersections & 0 inverted tets on layered cloth-on-rotating-sphere, volumetric squishy-ball drop, and coupled showcases<br>• Heterogeneous cloth + soft-body + dynamic rigid bodies + articulation joints + rigid–rigid contact manifolds + kinematic SDF + TriMesh BVH collision checks<br>• Zero silent contact overflow (deformable VT/EE and rigid contacts)<br>• Three.js WebGPU, Three.js WebGL, and Bare WebGPU integration + add/remove/dispose + `device.lost` recovery |
| **Benchmarks** | `npm run bench` | Real Apple Silicon WebGPU timings: ms/substep, full rendered frame p50/p95 FPS, real-time factor, memory footprint, WebGL readback latency across mesh sizes |
| **Package Integrity** | `npm run verify:pkg` | `npm run build` + `npm pack` + install packed `.tgz` into a clean temp consumer project + verify ESM imports, subpath exports (`nedo-web-sim`, `/three`, `/webgl`, `/weights`, `/testing`), and `.d.ts` typecheck |

---

## 6. Git & Repository Hygiene

- **Local git only**: Do NOT configure or push to any remote repository unless explicitly instructed by the owner.
- **Atomic, verified commits**:
  - Commit at every green milestone after running typecheck + relevant tests.
  - Never commit broken builds, temporary debug dumps, `node_modules/`, `dist/`, `.DS_Store`, or third-party unlicensed assets.
  - Use clear conventional commit messages (`chore:`, `feat:`, `fix:`, `test:`, `perf:`, `docs:`).
- Keep `README.md`, `docs/design.md`, specs, `package.json`, `NOTICE`, and JSDoc comments synchronized with every verified code, API, kernel, or benchmark change before committing.

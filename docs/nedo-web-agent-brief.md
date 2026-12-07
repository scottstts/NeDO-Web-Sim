# Engineering brief: NeDO-based web deformable physics library

**Purpose:** Self-contained research context, product requirements and engineering instructions for a coding agent.  
**Research snapshot:** 7 December 2026. Recheck upstream before implementation.  
**Status:** Product intent is established; architecture, API, package name, implementation strategy and release scope are **proposals, not settled decisions**.

## 1. Assignment and product intent

I want to build a reusable web-native physics simulation library based on the pretrained Neural Deformable Optimizer (NeDO). The intended audience is developers building interactive 3D games, graphics applications and simulations in JavaScript/TypeScript.

The library should be easy to wire into existing projects using:

- Three.js with WebGPURenderer, including TSL-based projects.
- Three.js with WebGLRenderer and other WebGL applications.
- Bare WebGPU applications, without any three.js dependency.
- Potentially other rendering engines through the same renderer-independent interfaces.

The product should expose useful simulation operations (creating bodies, setting physical materials, registering colliders, applying forces and constraints, advancing time, obtaining deformed geometry), rather than making users manually run a neural network. A developer should be able to integrate it into an existing game loop without learning NeDO's internals.

The goal is a real npm library, not simply a reproduction of the research website, a collection of shaders or a demo that works only with one preselected mesh. Existing projects should retain control of their renderer, scene, camera, update loop and game logic. The library should run locally in the browser, with no inference server or cloud service required. Real-time interactivity and practical performance on consumer hardware matter.

The user already develops three.js/WebGPU games, including a jelly-like soft-body character, and wants physically grounded deformable simulation that can coexist with existing game systems. That is a useful motivating integration example, not a restriction to one game or a mandate to replace its current physics engine.

**Important instruction to the building agent:** The recommendations in this brief are not a finalized technical specification. Begin with research, source audit, feasibility checks and architectural design. Compare viable implementation options, choose and justify an actual design before substantial implementation. Do not blindly implement the suggested API or directory layout. Do not treat speculative capabilities, sample code or estimated effort as established facts. If operating autonomously, document the design decisions and rationale first, then proceed against that design; surface material changes of product scope to the owner.

## 2. Research: what NeDO actually is

Primary references:

1. Official project page and live WebGPU demos: https://zhoujingyu.com/nedo/
2. Paper: https://zhoujingyu.com/nedo.pdf
3. Official source, checkpoint, license and inference examples: https://github.com/zhojyu/nedo
4. Official video: https://www.youtube.com/watch?v=L8yE6wU7ZVw
5. Relevant WebGPU specification: https://www.w3.org/TR/webgpu/
6. Three.js source and documentation (check against the version you actually support): https://github.com/mrdoob/three.js and https://threejs.org/docs/

NeDO stands for Neural Deformable Optimizer. The authors are Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen (Dalian University of Technology and NVIDIA). The official repository records paper release on December 4, 2026, and a simplified implementation release on December 6, 2026.

NeDO is a **learned iterative numerical optimizer**, not an end-to-end predictor of animation or a neural substitute for all physical laws. It uses a graph neural network to propose vertex-position updates while conventional numerical code evaluates the implicit Euler incremental potential, including inertia and physical energies. Collision/contact algorithms can modify or limit the proposed updates before they are accepted. The same network is reused at successive iterations and time steps. The model weights are frozen during simulation.

Conceptually, a time step minimizes a quantity of the form:

```text
Phi(x) = inertial potential(x; predicted positions, masses, dt)
       + material potential(x; rest geometry, material parameters)
       + contact / friction / other supported potentials(x)
```

This is schematic; obtain the exact scaling, gradients, history semantics, force conventions and update rules from the paper and code. Do not infer the network architecture from this equation.

The model takes gradient/update history and graph structure (plus whatever normalization, global aggregation or other derived features the reference implementation requires), and proposes a displacement per vertex. Material properties influence the objective and its gradients; the model does not itself implement a constitutive material law. Consequently, new materials and simulation behaviors require their own physical formulation and kernels even when the pretrained optimizer generalizes to them.

Illustrative flow (not executable or an exact reproduction of the upstream solver):

```python
predicted = predict_positions(x, v, external_forces, dt)
state = initialize_iteration_state(x, predicted)
for i in range(iterations):
    g = evaluate_incremental_potential_gradient(state)
    dx = nedo_forward(g, state.history, state.graph)
    dx = enforce_collision_safety_and_constraints(state, dx)
    state = apply_update_and_advance_history(state, dx)
x, v = finalize_step(state, dt)
```

### Upstream facts and demonstrated results

- Approximately 114,000 model parameters (about 0.44 MiB of raw FP32 weights, excluding packaging and working buffers).
- Training uses an objective derived from physics rather than ground-truth simulation trajectories. The authors report 98 minutes on an RTX 4090, with 15 single-layer garments and 56 motion sequences.
- The repository identifies `checkpoints/2026-12-05.pt` as the pretrained checkpoint. The same trained model is used across the research demonstrations, including multilayer cloth, manipulation, volumetric elasticity, and examples with new energy formulations and changing topology.
- The initial open-source implementation is Python/CUDA-oriented, with Linux/NVIDIA CUDA 12 requirements. It is explicitly a simplified release that omits training and certain configurable features. Do not assume the paper, checkpoint and browser implementation expose identical options.
- The repository declares Apache-2.0. Audit the checkpoint, dependencies, assets, examples, borrowed algorithms and any browser code separately before redistributing them.
- The project page presents local WebGPU demonstrations of shirt manipulation, layered cloth on a rotating sphere and a volumetric squishy ball. The ball is documented as 2,068 vertices, 5,863 Stable Neo-Hookean tetrahedra, a 1/300 s time step and five default iterations, with incremental DAT and dynamic self-contact. This establishes browser feasibility, not portability or universal performance.
- The authors report ~65 effective FPS for their native two-layer, ~45K-triangle benchmark at five solver iterations, and large residual improvements over compared numerical solvers at equal computation time. These are author-reported, scene-specific results; they are not browser/game performance guarantees or a universal speedup.
- DAT (Divide and Truncate) and the associated contact pipeline are key to the reported nonpenetration behavior. The GNN alone does not ensure collision safety. The precise conditions and limitations of the collision algorithm must be respected.

### Critical open question: the existing browser runtime

The project website confirms that the pretrained optimizer runs locally through WebGPU. However, the exact implementation of inference (handwritten WGSL versus an existing ML framework), source availability, public API and redistribution terms have **not** been verified by this brief. No documented npm SDK was identified in the official repository snapshot. Do not assume the web demo code is Apache-licensed simply because the Python repository is.

Before writing a new engine, inspect the live page's script/module imports, network assets, source maps if publicly available, repository branches and relevant community ports. Identify whether a complete and appropriately licensed WebGPU implementation already exists. Prefer reuse when it is demonstrably correct, maintainable and legally permitted. If reuse is not possible, port the released reference algorithms and weights independently. Do not circumvent access controls or copy unlicensed code. Record all source URLs, licenses, exact commits and checkpoint hashes.

The earlier discussion suggested native WGSL inference; that is a **design recommendation**, not a verified description of the official web demo.

## 3. Product scope and non-goals

The core product is deformable physics, initially focused on:

- Cloth and shells: flags, curtains, capes, garments, multiple interacting cloth layers.
- Volumetric elastic soft bodies: rubber, jelly, deformable obstacles and characters, using appropriate volumetric meshes.
- Material configuration, gravity, forces, impulses, pinning and kinematic targets.
- Static/kinematic colliders, deformable-body contacts and self-contact, with clear support boundaries.
- Reliable access to updated simulation positions and binding to visual meshes.

Later candidates: arbitrary mesh/animated character colliders, automatic tetrahedralization, visual mesh embedding, plasticity, stitching, ropes, tearing/fracture and topology changes, rigid-body solver integration, custom energy extensions, simulation LOD and sleeping. These are not all available merely because the same checkpoint can optimize different energies. Each needs implementation, validation and a clear API contract.

Non-goals for the initial project: full rigid-body physics replacement, fluids, combustion, vehicle physics, a general ML inference framework, retraining NeDO, server-based inference, a new rendering engine or building an editor. The eventual library should complement systems such as Rapier rather than compete across every physics domain. One-way kinematic collider coupling is distinct from full two-way momentum exchange; do not promise the latter without implementing it.

## 4. Recommended architecture (provisional)

A renderer-independent TypeScript core and WebGPU-first compute backend, with adapters layered above it:

```text
Three.js adapter      WebGL adapter      Bare WebGPU client
        |                   |                    |
        +-------------------+--------------------+
                            |
                  Public TypeScript API
              World / Body / Material / Collider
                            |
           Simulation orchestration and state management
         implicit time integration / fixed steps / constraints
                            |
      +---------------------+----------------------------+
      |                     |                            |
  Energy kernels      NeDO optimizer             Contact pipeline
      |                     |                            |
      +---------------------+----------------------------+
                            |
           WebGPU device / buffers / dispatch / pipelines
                            |
            GPU position buffers or CPU-readable snapshots
```

Recommended defaults to evaluate:

- TypeScript for public API, scene orchestration and geometry preprocessing.
- Raw WGSL for compute kernels, including model inference. This keeps the core independent of three.js and TSL, and avoids requiring a general ML runtime. TSL may be useful in the optional adapter; compare against an ONNX/WebGPU implementation if supported by the model's graph operations and profiling warrants it.
- Bundle or explicitly load a versioned, browser-safe checkpoint format: typed arrays/binary plus a manifest containing shape, dtype, order, model version, hashes and provenance. A conversion script can use Python offline. No Python or CUDA dependencies at browser runtime. Avoid unsafe pickle loading; use trustworthy inputs and restricted loading when available.
- Keep core data in SI units or document another coherent convention (units for position, time, mass, stiffness, forces, contact thickness). Define coordinate-space rules and transform handling. Use typed arrays for CPU data, explicit GPU layouts for device data, stable IDs for objects.
- Do not require a separate WebGPU device when the host already has one. Accept injected `GPUDevice`; clarify ownership, error handling, queue order and whether the caller or library submits command buffers. Never destroy a caller-owned device.
- Asynchronous initialization, reusable buffers/pipelines, explicit cleanup, device-loss handling, predictable simulation scheduling and no mandatory DOM or canvas in the core.
- A single npm package with subpath exports (e.g. `package/three`) and optional peer dependencies is a reasonable starting point. Multiple packages are also valid if release/compatibility needs justify them. Do not choose a final package name until checking availability and attribution concerns.

### Renderer compatibility: three genuinely different execution paths

| Host | Recommended path | Important limitation |
| --- | --- | --- |
| Bare WebGPU | Use injected device and GPU position buffers; expose command encoding/scheduling as appropriate | Buffers must have suitable usage flags, formats and lifetime guarantees |
| Three.js WebGPU | Share renderer's GPUDevice and use GPU-side geometry binding, storage attributes or a supported integration mechanism | Same device alone does not establish zero-copy; investigate public three.js APIs, buffer ownership and version-specific behavior |
| Three.js WebGL / other WebGL with WebGPU available | Run simulation in WebGPU, then asynchronously read positions into CPU memory and upload to WebGL geometry | WebGL cannot directly consume a WebGPU buffer; transfer cost and latency need profiling |
| WebGL-only environment with no WebGPU | Optional CPU/WASM implementation if selected and validated | WebGPU physics cannot run there; clearly document unsupported environments if fallback not delivered |

For WebGL readback, use staged copies, buffer rings, asynchronous mapping, bounded in-flight work, sequence IDs and the latest completed simulation snapshot. Do not block each rendering frame waiting for a GPU transfer. Show and document latency, especially for game interactions. A full GLSL compute emulation backend is not recommended initially, but the agent may evaluate alternatives if necessary. WebGL support is a product objective; exact fallback policy is a pre-build decision, not a completed feature.

For zero-copy WebGPU integration, prove an actual shared-buffer rendering path. Consider render geometry positions and normals, depth/shadow passes, material compatibility, bounds/frustum culling, GPU picking and optional CPU gameplay queries. A GPU-side vertex displacement only in a visible material is not adequate if shadows and collisions disagree. Avoid relying on undocumented three.js internals unless encapsulated, version-pinned and justified. Ensure independent user render loops and compute submissions compose safely.

## 5. Public API concept (illustrative, not finalized)

A low-level core should support explicit simulation mesh inputs and GPU/CPU outputs; a high-level adapter should make common cases easy. The example below is pseudocode TypeScript; none of these methods are provided by the official NeDO release. The building agent must settle names, async semantics, ownership, errors, lifecycle, material parameters and step scheduling before committing to an API.

```ts
import { createWorld } from 'candidate-package';
import { createThreeBinding } from 'candidate-package/three';

const world = await createWorld({
  device, // optional injected GPUDevice, when available
  gravity: [0, -9.81, 0],
  fixedDt: 1 / 300,
  solverIterations: 5,
});

const cloth = await world.addCloth({
  positions: clothPositions,
  triangles: clothIndices,
  material: { /* validated shell parameters */ },
});

const jelly = await world.addSoftBody({
  positions: tetPositions,
  tetrahedra: tetIndices,
  material: { youngModulus: 30000, poissonRatio: 0.45, density: 1000 },
});

world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
cloth.pinVertex(0);
jelly.applyForce([0, 10, 0]);

const binding = await createThreeBinding({ renderer, world, body: jelly, mesh: visualMesh });

// Illustrative scheduling; actual API must define submission and async readback.
function update(frameDelta: number) {
  world.advance(frameDelta);
  binding.update();
  renderer.render(scene, camera);
}
```

Potential capabilities: per-body material updates, forces at nodes or mapped points, impulses with correct units, kinematic targets and moving colliders, reset/remove/dispose, optional position/velocity snapshots, GPU buffer views, solver diagnostics and events. Explicitly decide which are synchronous, queued, asynchronous, supported in each backend, and safe during topology changes. Avoid per-frame object allocations and needless data transfers.

For advanced users, consider exposing a separate `NeuralOptimizer` primitive and eventually a way to register compatible energy/gradient kernels, but only if their contracts can be made meaningful and stable.

## 6. Implementation problems that must be solved correctly

### Neural inference

Inspect the exact architecture and checkpoint tensor names, shapes, transposes, feature construction and normalization, history update order, graph edges, message aggregation, any global reductions and output scaling. Do not approximate the GNN with an MLP or invent a network topology. Reproduce the upstream mathematical behavior, including pinned nodes and multiple body/batch semantics where applicable. Use FP32 as a correctness baseline; investigate f16 only after testing numerical error and device support. Performance scales with node/edge count and iterations, not parameter count alone.

Develop a small reference fixture suite with known gradients, graph/history inputs, intermediate activations and expected displacements. Compare WGSL results to the official PyTorch model. If the reference requires NVIDIA hardware not available locally, obtain fixtures through a supported environment or a carefully validated CPU reference, and explicitly report what has not been tested. Do not substitute visual similarity for inference parity.

### Physical simulation and contact

Port or implement inertia, shell stretch/bend, volumetric elasticity, contact/friction, external forces, pinning and time integration as needed. Check material stability, objective scaling, gradients (finite difference tests where appropriate), rest states and time-step behavior. Study exact DAT procedures, admissibility conditions, candidate detection, vertex-triangle and edge-edge tests, broad phase, truncation and contact update schedule. Decide what collision cases to implement and how to report unsupported or overflow cases. Initial overlaps, moving colliders, degenerate geometry, tunneling, high stiffness, large mass ratios and inverted tetrahedra are serious correctness risks. Avoid silently dropping contacts or masking numerical failures.

Do not label a simplified collision penalty or unvalidated implementation as penetration-free. If initial milestones omit DAT or self-contact, identify them as restricted experiments rather than full NeDO physics. The paper's contact guarantees and benchmark results do not automatically transfer to a new port.

### Mesh preprocessing and visual binding

Render meshes and simulation meshes are different data structures. Cloth needs suitable triangles and adjacency (UV seams and duplicate vertices may need welding); volumetric soft bodies generally need tetrahedral interior meshes. A normal GLB is usually a surface mesh, not a valid simulation volume. Support explicit validated tet inputs first; evaluate offline tooling or a licensed robust mesher before promising arbitrary GLB-to-soft-body conversion. Handle nonmanifold, open, self-intersecting or degenerate meshes explicitly. A high-resolution render mesh can be embedded into a lower-resolution tet mesh with barycentric mapping, or another validated method. Maintain positions/normals, bounds, mapping across topology changes and local/world transforms. Design any preprocessing to avoid lengthy main-thread stalls.

### Scheduling and performance

Decouple physics time from rendering time: use a fixed-step accumulator, bounded catch-up, explicit iteration budgets and a documented overload policy. Never blindly pass arbitrary frame deltas into an implicit solver configured for a particular dt. At 300 physics Hz and five iterations, a 60 FPS game needs on average 25 optimizer calls per rendered frame (1,500/s), before counting collision and other kernels. Each call processes the mesh graph. This illustrates workload, not actual speed.

Profile model inference, energy gradients, broad/narrow phase, collision safety, memory traffic, dispatch counts, readback and renderer overhead separately. Reuse resources and keep state GPU-resident where practical. Consider kernel fusion, graph adjacency layouts, atomics/reductions and hardware limits after correctness. Probe supported GPU features/limits and report resource overflow. Measure full frame time in an actual rendering workload, not just simulation loop throughput. Consider adaptive iterations or LOD only with clear physical error and stability implications.

## 7. Build plan: determine design first, then implement vertical slices

### Phase 0 — Research and architectural decision (mandatory)

1. Read the paper and clone the reference implementation; pin the upstream commit/checkpoint. Inspect the current browser demo and existing ports, licenses and dependencies. Establish what can be reused.
2. Map the reference call graph: scene setup, mesh preprocessing, physical gradients, neural forward pass, contact/DAT, step finalization and rendering. Produce an upstream-to-web component map and identify omitted upstream features.
3. Evaluate core/backends, inference method, renderer integration, WebGL-only fallback, collision scope, input formats and distribution options. Test high-risk three.js buffer interop in a small isolated experiment before adopting a zero-copy claim.
4. Produce a short design document/ADRs with chosen architecture, alternatives rejected, API contract, data flow, ownership, compatibility matrix, scope/non-goals, milestones, performance targets and licensing plan. Determine acceptance tests and realistic hardware targets. The design is to be decided on evidence, not copied from this brief.

### Phase 1 — Numerical baseline

- Convert the checkpoint reproducibly; implement exact GNN forward inference and test against reference fixtures. Build deterministic small graphs and compare intermediate tensors.
- Implement the minimum implicit solver loop and physical gradients for a simple cloth patch without complex contact. Compare individual iterations and short trajectories with upstream, using documented tolerances.

### Phase 2 — End-to-end deformable simulation

- Add basic primitive/kinematic collisions and the selected self/inter-body contact and safety pipeline; verify contact accuracy and robustness.
- Reproduce a representative cloth scene and a volumetric soft-body scene, using valid supplied meshes. Verify both use the same pretrained checkpoint, with no retraining.
- Add controls for material, pinning and forces. Add timing and correctness diagnostics.

### Phase 3 — Real library integration

- Finalize a consistent world/body lifecycle and documented public API, resource cleanup and error handling.
- Integrate bare WebGPU, three.js WebGPU (ideally zero-copy), and three.js WebGL with the supported readback/fallback path. Provide minimal examples in independent host projects, not just a tightly coupled demo app.
- Test bundling, exports, types, assets/weights loading, optional peer dependencies, initialization, device loss, multiple bodies, removal and recreation. Verify installation from a packed npm tarball.

### Phase 4 — Quality, performance and release

- Benchmark and tune; add robust contact cases, mesh validation, automated tests, browser compatibility, usage documentation, limitations and attribution.
- Expand advanced functionality incrementally only after establishing baseline quality. Do not implement plasticity, fracture, custom energies, automatic meshing and a full WASM backend all at once unless the actual design and resources support it.

## 8. Acceptance criteria and testing strategy

The initial release should not be considered successful merely because one cloth demo looks convincing.

| Area | Evidence required |
| --- | --- |
| Model parity | Frozen checkpoint identity, documented conversion, reference-vs-WebGPU input/output comparisons and error tolerances |
| Numerical parity | Energy/gradient checks, small-scene reference iteration/trajectory tests; errors and convergence measured |
| Deformable functionality | Working cloth and tetrahedral soft-body examples, configurable forces/materials/constraints; collision capability accurately stated |
| Contact | Measured intersections/penetration, stress tests, moving contacts, self/multiple-body cases where advertised; no hidden contact overflow |
| Renderer integration | Existing external game loop and renderer can drive simulation; verified GPU interop or explicit readback path, no mandatory three.js in core |
| Geometry | Validated inputs, correct transforms, visual/physics mapping, normals/shadows/bounds as applicable |
| Runtime | Local inference, no remote server, predictable lifecycle, explicit capability checks and failure modes |
| Performance | Simulation and rendered frame times, p50/p95, real-time factor, mesh sizes, dt, iterations, hardware/browser, memory and readback costs |
| Distribution | Installable typed npm package, reproducible build, checkpoint attribution/license, working minimal integration examples and documentation |

Use a realistic test matrix: Apple Silicon macOS (particularly M5-class hardware), a Windows/NVIDIA system if accessible, and mobile WebGPU devices where possible. Record browser versions and hardware. Report untested environments as untested; browser support does not imply usable performance. Aim for 60 FPS on representative desktop game workloads and configurable lower budgets elsewhere, but set concrete targets after profiling and do not promise them without evidence. Compare against conventional baselines such as XPBD or VBD at equivalent mesh, timestep, contact fidelity and quality where useful; avoid comparing unmatched workloads. Track simulation-time/wall-time ratio separately from rendering FPS.

## 9. Complexity assessment (rough planning, not commitments)

The model is small and frozen, so this is not primarily an ML training problem. The hard work is physics, robust collision handling, GPU memory/parallelism, mesh processing, renderer integration, numerical verification and developer ergonomics.

| Component | Relative difficulty |
| --- | --- |
| Weight export/versioning | Low |
| Exact WGSL GNN inference | Medium; architecture/reductions may raise it |
| Fixed time integration and scheduling | Low–medium |
| Shell/volumetric energy and gradients | Medium–high |
| GPU collision broad/narrow phase, DAT and self-contact | Very high |
| Robust automatic tetrahedralization/mesh embedding | High |
| Zero-copy three.js interop | Medium–high; version-dependent |
| WebGL asynchronous synchronization | Medium–high |
| Full CPU/WASM fallback and two-way rigid-body coupling | High |
| Cross-device tuning, correctness tests and production reliability | High |

Earlier rough planning ranges assumed one experienced developer using coding agents, reuse of reference algorithms and pretrained weights: days for an inference spike, weeks for a cloth/soft-body prototype, roughly one to two months for an initial useful library, several months for robust game-ready behavior. These are highly speculative; a reusable licensed WebGPU port could reduce the work, while collision parity and compatibility could extend it substantially. Do not use line-count estimates or deadlines as implementation requirements. Re-estimate after Phase 0.

## 10. Required project deliverables

- A design document and decision record **before substantial implementation**, with evidence and tradeoffs.
- Upstream research/provenance notes, pinned checkpoint and reproducible conversion workflow.
- A renderer-independent implementation with the chosen public API and tested renderer adapters.
- Minimal independently runnable demos: bare WebGPU, three.js WebGPU, three.js WebGL on a supported device, cloth and volumetric soft body (combinations are acceptable).
- Automated numerical/physics tests, browser integration checks, benchmark suite and results with hardware details.
- README with installation, quick starts, feature/support matrix, material and geometry requirements, known limitations, failure behavior and API examples.
- License and notices, upstream attribution, package exports/types and reproducible release/build instructions. Final project name and project license are owner decisions; Apache-2.0 upstream obligations and third-party terms must be honored. Do not publish externally without authorization.

**Final instruction:** prioritize a correct, physically grounded and reusable implementation over superficial demo effects. Do not conceal unsupported features, fake physics, fabricate performance results or claim exact parity without measurements. Resolve architecture and scope before building; the suggestions above are intended to accelerate that decision, not predetermine it.

# NeDO Web Physics Library — Architecture & Design Document

**Status:** Shipped Architecture & Living Technical Specification (`nedo-web-sim`, Apache-2.0 — Deformable Phases 1–4 + `NeDORigid` Phases 0–4 complete and verified)  
**Last Synced:** 11 December 2026  
**Upstream References:**
- [`zhojyu/nedo`](https://github.com/zhojyu/nedo) @ commit `df8f8945dabcc45cb35e5b664cddb71f00b40c61` (Apache-2.0) — deformable `NeDO` & Newton-derived DAT
- [`newton-physics/newton-neural#8`](https://github.com/newton-physics/newton-neural/pull/8) @ commit `64911417bcb9b3fcd5105087c52ba47da4ac3733` (Apache-2.0) — `NeDORigid`, plain-penalty joints & rigid contacts  
**Pretrained Checkpoints:**
- `checkpoints/2026-12-05.pt` (`SHA-256: 2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`)
- `nedo_rigid.pt` (`SHA-256: 1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be`)
- `nedo_deformable.pt` (`SHA-256: 11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005`)  
**Three.js Reference Audited:** `three@0.187.0` (`WebGPURenderer`, `WebGPUBackend`, `WebGPUAttributeUtils`, `StorageBufferAttribute`)  

---

## 1. Executive Summary & Challenges to the Engineering Brief

Based on an independent audit of the NeDO paper, official repository (`zhojyu/nedo`), pretrained checkpoint, live project-page WebGPU demo, community ports, and Three.js `0.187.0` internals, this document defines the technical architecture, public API, GPU pipeline, compatibility contract, and phased delivery plan for a reusable, production-grade web deformable physics library.

### 1.1 Key Findings from Independent Research

1. **The pretrained NeDO GNN is remarkably compact and clean (`113,574` FP32 params = `443.65 KiB`)**:
   - Architecture (`width = 96`, `depth = 1`): 9-channel per-vertex normalized input → 2-layer `SiLU` encoder (`9→96→96`) → 1 `MeanGraphBlock` (`LayerNorm` + undirected mesh neighbor mean with self-loops + `96→96` projection + `LayerNorm` + `96→384→96` `GELU` MLP) → `LayerNorm` → `direction_head` (`96→96→3`, `tanh`) and globally mean-pooled `scale_head` (`96→96→3`, `2·tanh(·/2) - 1`).
   - Only **one** graph message-passing hop per solver iteration. No attention, no multi-scale pooling, no recurrent hidden state beyond `(last_gradient, last_update, log_scale)`.
2. **Official web demo cannot be reused**:
   - `zhoujingyu.com/nedo/` ships minified Astro bundles (`demo-entry.js` + `solver.MN0bWkCB.js`) with **no license notice, no source repository, and no npm SDK**. Per license hygiene, we will **not** copy or derive code from the website.
   - However, auditing its architecture confirms that handwritten raw WGSL compute shaders (no ONNX/TFJS runtime) executing under WebGPU's baseline `<= 8` storage buffers per shader stage is practical and fast on consumer GPUs.
3. **No reusable Apache/MIT WebGPU npm SDK exists yet**:
   - Community ports as of Dec 7, 2026 (`NeDO-Metal`, CUDA/C++ ports, Blender add-ons, one-off demos) target native Metal/CUDA or single-scene demos. A clean-room TypeScript + WGSL library ported directly from the Apache-2.0 upstream Python/Warp/Triton reference (`zhojyu/nedo` + Newton's Apache-2.0 DAT) is the right engineering path.
4. **The checkpoint can be converted safely without `pickle.load` or PyTorch**:
   - `2026-12-05.pt` is a standard ZIP archive containing 24 contiguous little-endian IEEE-754 `float32` blobs (`archive/data/0`..`23`) and `archive/data.pkl` metadata. An offline Python script using only stdlib (`zipfile`, `pickletools`, `hashlib`, `struct`) parses tensor names, shapes, and strides **without executing pickle**, verifies SHA-256, and emits our versioned binary `.nedw` + JSON manifest.

### 1.2 Where This Design Refines or Challenges the Brief

| Topic | Brief Proposal | Our Evidence-Based Decision | Rationale |
| --- | --- | --- | --- |
| **Multi-body normalization** | Brief assumes one world steps cloth + soft bodies together without addressing global scaling | **Per-solver-group `gradient_rms`, `pooled` mean, and `log_scale`** inside one unified GPU world | Upstream `LearnedOptimizer` computes one global `gradient_rms` and `log_scale` over all vertices. A 100 kPa jelly ball (`~50 N` gradients) mixed with 0.2 kg/m² silk (`~0.01 N` gradients) would crush cloth gradients by `5000×`. Per-group statistics keep single-body/multi-layer parity bit-identical while enabling heterogeneous cloth + soft-body worlds in one GPU pass. |
| **Three.js WebGPU zero-copy** | Brief emphasizes TSL `StorageBufferAttribute` + `positionNode` | **Primary: GPU-to-GPU copy into standard `BufferAttribute` (`position` & `normal`). Secondary: optional TSL `StorageBufferAttribute` view** | Auditing `three@0.187.0` (`WebGPUBackend.js`, `WebGPUAttributeUtils.js`) shows that standard `position`/`normal` attributes already have `VERTEX \| COPY_DST`. A GPU-to-GPU `copyBufferToBuffer` (~1 µs for 10K verts) keeps `float32x3` layout, works with **every** Three.js material (`MeshStandardMaterial`, `MeshPhysicalMaterial`, custom `NodeMaterial`), preserves **all shadow/depth passes automatically**, and handles UV-seam vertex splitting + tet-to-render-mesh barycentric skinning cleanly. `positionNode` alone breaks standard materials and shadows unless patched. |
| **WebGL-only fallback (no WebGPU)** | Brief leaves CPU/WASM fallback open | **No real-time WASM/WebGL2-compute backend in v1; ship WebGL renderer support via headless WebGPU + async ring readback, plus a small TS CPU Reference Runner for tests** | One NeDO iteration requires `~206K FLOPs/vert`. At 2K verts × 25 iters/frame × 60 FPS = `~618 GFLOPs/s`—over 100× single-threaded WASM capacity (~0.5 FPS). Shipping a slow WASM backend creates a false promise. Conversely, headless WebGPU + triple-buffered async `MAP_READ` gives Three.js `WebGLRenderer` apps real-time NeDO on every WebGPU browser (Chrome, Edge, Safari, Firefox), while a compact TS CPU reference powers deterministic Node.js CI parity tests. |
| **Static elasticity scatter atomics** | Upstream uses CUDA/Warp `wp.atomic_add(vec3<f32>)` | **Element-buffer + static CSR vertex-gather for static elasticity; CAS `atomicAddF32` only for dynamic contacts** | Core WGSL lacks native float `atomicAdd`. Writing per-corner gradients (`3*F` or `4*T` slots) in an element pass and summing via static vertex CSR in a vertex pass has `1×` FLOPs, **zero atomic contention**, and **bit-for-bit determinism** (critical for numerical parity tests). |
| **DAT contact refresh CPU stalls** | Upstream CUDA Graph uses conditional graph loops or host-side refresh | **100% GPU-driven conditional refresh via `dispatchWorkgroupsIndirect`** | Standard WebGPU `dispatchWorkgroupsIndirect` treats `(0, 1, 1)` as a GPU no-op. Encoding conditional spatial-hash rebuilds and pair-count-driven narrow-phase/DAT dispatches indirectly lets an entire frame's substeps × iterations submit in **one `GPUCommandEncoder` with zero CPU stalls**. |
| **Colliders (full build)** | Upstream uses Warp BVH triangle mesh colliders only | **Both Analytic SDF colliders (`plane`, `sphere`, `capsule`, `box`, static & kinematic) AND GPU Flat-BVH Triangle Mesh colliders (`trimesh`, static & kinematic/deforming refit) with exact contact + friction + DAT** | Analytic SDFs cover floors, props, and character limbs in O(1), while GPU Flat-BVH `trimesh` handles arbitrary rigid/deforming collider meshes so the library is genuinely complete out of the box. |

---

## 2. Upstream Audit, Provenance & Component Map

### 2.1 Provenance & Licensing

| Source | Exact Identity | License | Usage Policy |
| --- | --- | --- | --- |
| `zhojyu/nedo` | Commit `df8f8945dabcc45cb35e5b664cddb71f00b40c61` (2026-12-07) | Apache-2.0 | Primary algorithmic reference for clean-room TypeScript/WGSL port. Preserve Apache-2.0 license and copyright attribution in `NOTICE`. |
| `checkpoints/2026-12-05.pt` | SHA-256 `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f` (462,235 B) | Apache-2.0 (in `zhojyu/nedo`) | Converted deterministically to `.nedw` binary + manifest; redistributed with full upstream citation and Apache-2.0 attribution. |
| `nedo/collision/{dat,separators,body}.py` | Adapted from `newton-physics/newton` (`Copyright (c) 2025-2026 The Newton Developers`) | Apache-2.0 | Ported to WGSL with SPDX attribution preserved in `NOTICE` and file headers. |
| `newton-physics/newton-neural#8` (`nedo_rigid.pt`, `nedo_deformable.pt`) | Commit `64911417bcb9b3fcd5105087c52ba47da4ac3733` (`Copyright (c) 2026 The Newton Developers`) | Apache-2.0 | Clean-room TypeScript/WGSL port for `NeDORigid`, plain-penalty joints, and rigid contact manifolds; checkpoints converted safely to `.nedw` v2 via `scripts/convert-newton-checkpoint.py`. |
| `zhoujingyu.com/nedo/` web demo | Minified Astro bundles | Unlicensed / proprietary | **Not reused or copied.** Audited only to confirm WebGPU feasibility. |
| Example assets (`nedo-examples.zip`) | Mixed third-party research assets (Gaia, D-LAYERS, Codim-IPC, ContourCraft) | Research / mixed | **Not redistributed.** All demos and tests use our own procedural mesh generators (cloth grids, layered sheets, Kuhn-split tet boxes, subdivided icosphere tet meshes). |

### 2.2 Upstream-to-Web Component Map

| Upstream Module (`zhojyu/nedo` / `newton-neural#8`) | Web Library Equivalent | Notes / Implementation Status |
| --- | --- | --- |
| `nedo/nn/network.py` & `fused.py` | `src/core/gpu/shaders/nn*.wgsl` + `src/core/cpu/nnRef.ts` | Exact parity with `LearnedOptimizer(96, 1)` + multi-group statistics generalization + 2D register-tiled FP32 / `shader-f16` GEMM kernels. |
| `nedo/model.py` (`ModelBuilder`, `TetModelBuilder`) | `src/core/mesh/` (`buildClothTopology`, `buildTetTopology`, validators) | Adds strict validation, winding repair, UV-seam welding, and barycentric render-mesh embedding. Tet validation rejects repeated elements regardless of vertex ordering. |
| `nedo/energy/kernels.py` (`stretching`, `bending`, `vertex_gradient`) | `src/core/gpu/shaders/energy{Cloth,ClothBend,Vertex}.wgsl`, `gatherGrad.wgsl` | Generalized from Y-only gravity to arbitrary 3D `gravity` vector + per-vertex external forces + Rayleigh strain-rate damping + per-body materials. |
| `nedo/energy/tet.py` (Stable Neo-Hookean) | `src/core/gpu/shaders/energyTet.wgsl` | Supports heterogeneous per-tet density/stiffness scales, Rayleigh damping, soft C¹ Jacobian barrier, and simultaneous cloth + tet bodies in one world. |
| `nedo/energy/contact.py` (`contact_potential`, `friction_work`) | `src/core/gpu/shaders/energyContact{Vt,Ee}.wgsl` | Exact C² cubic barrier + C¹ smoothed Coulomb friction for analytic colliders, BVH trimeshes, and VT/EE self/inter-body pairs. |
| `nedo/energy/stitch.py` (`StitchEnergy`) | `src/core/gpu/shaders/energyConstraints.wgsl` | Powers weighted/radius/barycentric force-capped grab/pull springs, soft attachments, and garment panel stitching. |
| `nedo/collision/topology.py` | `src/core/mesh/filters.ts` | Computes `k`-ring VT/EE topological exclusion lists and optional rest-proximity exclusions. |
| `nedo/collision/hash.py` & `hash_kernels.py` | `src/core/gpu/shaders/{spatialHashBuild,prefixSum,spatialHashQueryVt,spatialHashQueryEe}.wgsl` | Adaptive 2,048 / 32,768 GPU Counting Sort + fused Blelloch prefix sum; direct atomic pair emission with explicit overflow tracking. |
| `nedo/collision/dat.py` & `separators.py` | `src/core/gpu/shaders/dat{Init,TruncateVt,TruncateEe,TruncateTet,Commit}.wgsl` | Ported VT + EE separating-plane DAT + cubic-Bézier Tet-DAT + sphere displacement budget + analytic collider plane truncation. |
| `nedo/collision/body.py` & `joint.py` | `energyVertex.wgsl` + `bvhTrimesh.wgsl` + `RigidGpuPipeline.ts` (`rigid*.wgsl`) | Full analytic SDFs (`plane`, `sphere`, `capsule`, `box`, `cylinder`), GPU Flat-BVH `trimesh` collider, and complete `NeDORigid` + joints + 6-pair rigid–rigid & rigid–analytic manifolds + two-way coupling. |
| `nedo/solver/solver.py` & `graph.py` | `src/core/World.ts`, `GpuSolverBackend.ts`, `RigidGpuPipeline.ts` | Decoupled fixed-step accumulator + single-command-encoder indirect-dispatch GPU stepping. |

---

## 3. Exact Mathematical & Algorithmic Specification

All core physics uses **SI units** in a right-handed Cartesian coordinate system (meters `m`, seconds `s`, kilograms `kg`, Newtons `N`, Pascals `Pa = N/m²`):

- Cloth `density`: areal mass density (`kg/m²`, e.g., `0.2` for silk/cotton, `0.4` for heavy cloth).
- Cloth `triKe`, `triKa`: membrane shear/area stiffness (`N/m`, thickness-integrated, e.g., `10–20` / `20–40`).
- Cloth `edgeKe`: dihedral bending stiffness (`N·m`, `E = 0.5 * edgeKe * L_0 * θ²`, e.g., `1e-3`).
- Soft-body `density`: volumetric density (`kg/m³`, e.g., `1000` for water/jelly).
- Soft-body `youngModulus` (`E`, Pa, e.g., `30_000` jelly, `100_000` rubber), `poissonRatio` (`ν ∈ (-1, 0.499)`, e.g., `0.4`–`0.45`), `lameShift` (boolean, default `true` per Smith et al. 2018: `μ = E/(2(1+ν))`, `λ = Eν/((1+ν)(1-2ν)) + μ`).

### 3.1 Implicit Euler Incremental Potential

At each fixed physics substep `dt` (default `1 / 300 s`), given current positions $x^n$, velocities $v^n$, and previous-step velocities $v^{n-1}$:

1. **Inertial & Adaptive Target Prediction** (matching upstream commit `df8f894`):
   - Damping factor: $d = \exp(-r_{\text{damp}} \cdot \Delta t)$ if $r_{\text{damp}} > 0$ else $1$.
   - Inertial prediction: $\tilde{x}_i = x_i^n + (\Delta t \cdot d)\, v_i^n$.
   - Adaptive initial candidate $x_i^{\text{init}}$ (configurable: `'adaptive' | 'inertial' | 'gravity'`):
     - For `'adaptive'` (default) with gravity vector $\mathbf{g}$ and $\hat{g} = \mathbf{g}/\|\mathbf{g}\|$:
       $$s_i = \mathrm{clamp}\!\left(\frac{(v_i^n - v_i^{n-1}) \cdot \hat{g}}{\|\mathbf{g}\|\,\Delta t},\, 0,\, 1\right), \quad x_i^{\text{init}} = \tilde{x}_i + s_i\,\Delta t^2\,\mathbf{g}$$
     - Pinned vertices overwrite $\tilde{x}_i = x_i^{\text{init}} = p_i^{\text{target}}$.
     - When DAT is active, $x^{(0)}$ is obtained by DAT-projecting $x^{\text{init}}$ from $x^n$ (up to 3 indirect-gated sub-projections if refresh triggers).

2. **Incremental Potential $\Phi(x)$ and Analytical Gradient $\nabla \Phi(x)$**:
   $$\Phi(x) = \sum_i \left[\frac{m_i}{2\Delta t^2}\|x_i - \tilde{x}_i\|^2 - m_i\,\mathbf{g}\cdot x_i - \mathbf{f}^{\text{ext}}_i \cdot x_i\right] + E_{\text{stretch}} + E_{\text{bend}} + E_{\text{tet}} + E_{\text{collider}} + E_{\text{contact}} + E_{\text{spring}}$$
   - **Membrane Stretching ($E_{\text{stretch}}$)**: Per triangle $(i, j, k)$ with precomputed $2\times 2$ rest inverse $D_m^{-1}$ and rest area $A_0$:
     - $F = [x_j - x_i,\, x_k - x_i]\,D_m^{-1} = [f_0, f_1]$, $c = f_0 \times f_1$, $\det = c \cdot c$, $J = \sqrt{\max(\det, 10^{-20})}$.
     - $\mu = k_e$, $B = k_a + k_e$, $\text{slope} = \frac{B(10^{-10}-1)-\mu}{2\cdot 10^{-10}}$.
     - $\Psi = \frac{1}{2}\mu(\|f_0\|^2 + \|f_1\|^2 - 2J) + \frac{1}{2}B(J-1)^2$ (+ linear $C^1$ extension below $\det < 10^{-20}$).
   - **Dihedral Bending ($E_{\text{bend}}$)**: Per interior hinge $(i, j, k, l)$ with shared edge $(k, l)$ and weight $w = k_{\text{edge}} L_0$:
     - $E = \frac{1}{2} w (\theta - \theta_0)^2$, $\theta = \mathrm{atan2}(\hat{e} \cdot (n_1 \times n_2), n_1 \cdot n_2)$, exact analytical gradients $(g_i, g_j, g_k, g_l)$ skipped when any triangle/edge norm $< 10^{-6}$.
   - **Stable Neo-Hookean Tetrahedra ($E_{\text{tet}}$)** + **Rayleigh Strain-Rate Damping** + **C¹ Jacobian Barrier**: Per tetrahedron $(i,j,k,l)$ with rest $3\times 3$ inverse $D_m^{-1}$ and volume $V_0$:
     - $F = [x_j-x_i, x_k-x_i, x_l-x_i]\,D_m^{-1}$, cofactors $C = [f_1\times f_2, f_2\times f_0, f_0\times f_1]$, $J = f_0 \cdot c_0$, $\alpha = 1 + \mu/\lambda$.
     - $P = \mu F + \lambda(J - \alpha)C$, $H = V_0 P D_m^{-T} = [g_j, g_k, g_l]$, $g_i = -g_j - g_k - g_l$.
     - Optional rotation-invariant Rayleigh damping (`strainDamping` $\beta > 0$): computes Green-Lagrange strain increment $\Delta E = \frac{1}{2}(F^T F - F_{\text{prev}}^T F_{\text{prev}})$ and adds $P_{\text{damp}} = (\beta / \Delta t)\, F (2\mu\,\Delta E + \lambda\,\mathrm{tr}(\Delta E) I)$ (zero effect on rigid translation or rotation; same 2D form for cloth triangles).
     - Optional `tetInversionGuard` (default `true`): adds a smooth C¹ soft cubic barrier below $J_{\text{soft}} = \max(2.5\,J_{\min}, 0.15)$ plus exact cubic-Bézier **Tet-DAT** truncation (`datTruncateTet.wgsl`) clamping any candidate step where $J(t) < J_{\min}$ (default `0.05`).
   - **Contact Barrier & Smoothed Coulomb Friction ($E_{\text{collider}}, E_{\text{contact}}$)**:
     - Per-body configurable `contactRadius` (stored in `vertProps.w`, falling back to world `clothContactRadius` / `bodyContactRadius`).
     - For gap $d < r$: let $p = r - d$. For $0 < p \le 2r$ (covering all normal cloth and heavy soft-body static equilibria bit-identically to upstream): $\text{load} = k (p / r) p$, $E = \frac{1}{3}\text{load}\cdot p$, $\nabla E_{\text{normal}} = -\text{load}\,\mathbf{n}$. For deep kinematic penetration $p > 2r$, the load transitions $C^1$-continuously to a bounded $\tanh$ tail $\text{load}(p) = 4kr + 8kr\tanh((p - 2r)/(2r)) < 12kr$ so transient collider pinches or extreme impalement cannot inject quadratic energy blowups.
     - Tangential relative displacement $u_t = u - (u\cdot\mathbf{n})\mathbf{n}$, $s = \|u_t\|$, smoothing $\epsilon = \epsilon_{\text{fric}}\Delta t$:
       - $f'(s) = \mu_f\,\text{load} \cdot \min(s/\epsilon, 1)(2 - \min(s/\epsilon, 1))$ for $s < \epsilon$, else $\mu_f\,\text{load}$.
     - Rayleigh `strainDamping` ($\beta > 0$) smoothly saturates extreme Green-Lagrange strain/deformation norms ($\|\Delta E\| > 6$, $\|F\| > 4$ cloth / $5$ tet) — bit-identical for normal strains ($\le 280\%$) while preventing cubic $O(\|F\|^3/\Delta t)$ overflow under violent transient stretching.
   - **Soft Springs / Grab / Stitching ($E_{\text{spring}}$)**:
     - Weighted point/patch/barycentric spring (1–4 vertices with weights $\sum w_k = 1$, anchor $x_a = \sum w_k x_k$, velocity damping $c$, and optional `maxForce` cap $F_{\max}$):
       $r = x_a - p_{\text{target}}$, $f_{\text{spring}} = k r$ clamped to $\|f_{\text{spring}}\| \le F_{\max}$, $f_{\text{damp}} = (c / \Delta t)(x_a - x_a^{\text{prev}})$, $\nabla_{v_k} E = w_k (f_{\text{spring}} + f_{\text{damp}})$.
     - Edge stitch: $g = (x_i - x_j) - r(x_k - x_j)$, $E = \frac{1}{2} k \|g\|^2$.

### 3.2 Exact NeDO Neural Optimizer Forward Pass (Multi-Group Generalized)

For each solver iteration $k = 0 \dots K-1$, every vertex $i$ belongs to a solver group $g = \text{groupId}[i]$ (default: one group per body; optionally shared across coupled multi-layer cloth outfits):

1. **Pin masking & Group RMS**:
   - $g^{\text{raw}}_i = \text{pinned}_i ? \mathbf{0} : \nabla_i \Phi(x^{(k)})$.
   - Per group $g$: compute overflow-safe peak-scaled RMS $\sigma_g = \mathrm{free\_rms}(\{g^{\text{raw}}_i : i \in g\})$, clamped to $\ge \text{TINY}_{\text{f32}}$ (`1.17549435e-38`).
2. **9-Channel Normalized Input Feature**:
   - $s_g = \max(\exp(\ell_g), \text{TINY}_{\text{f32}}) \in \mathbb{R}^3$ where $\ell_g = \text{log\_scale}[g]$.
   - $f_i = \big[\,\mathrm{sc}(g^{\text{raw}}_i / \sigma_g),\; \mathrm{sc}(\tilde{g}^{\text{last}}_i / \sigma_g),\; \mathrm{sc}(\tilde{u}^{\text{last}}_i \oslash s_g)\,\big] \in \mathbb{R}^9$, with $\mathrm{sc}(z) = 10\tanh(z / 10)$ and pinned history entries zeroed.
3. **Encoder + Norm1**:
   - $h^{(0)}_i = W_2\,\mathrm{SiLU}(W_1 f_i + b_1) + b_2 \in \mathbb{R}^{96}$.
   - $v_i = \mathrm{LayerNorm}_1(h^{(0)}_i) \in \mathbb{R}^{96}$ ($\varepsilon = 10^{-5}$).
4. **Graph Neighbor Mean & Block MLP**:
   - Graph adjacency: all undirected body mesh edges (triangle edges for cloth; all 6 unique tetrahedron edges per tet for volumetric bodies) **plus self-loops** $(i, i)$.
   - $m_i = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} v_j$.
   - $r_i = h^{(0)}_i + (P m_i + b_P)$.
   - $x_i = r_i + W_4\,\mathrm{GELU}(W_3\,\mathrm{LayerNorm}_2(r_i) + b_3) + b_4$ (using exact $\mathrm{erf}$-based GELU: $0.5 x (1 + \mathrm{erf}(x/\sqrt{2}))$ or verified max-error `< 1e-6` rational approximation in WGSL, since WGSL lacks built-in `erf`).
   - $z_i = \mathrm{LayerNorm}_{\text{out}}(x_i) \in \mathbb{R}^{96}$.
5. **Direction Head & Global Group Pool**:
   - $d_i = \tanh(D_2\,\mathrm{SiLU}(D_1 z_i + b_{D1}) + b_{D2}) \in (-1, 1)^3$.
   - $\bar{z}_g = \frac{1}{|g|} \sum_{i \in g} z_i \in \mathbb{R}^{96}$.
6. **Scale Controller & Update**:
   - $c_g = 2\tanh\!\big((S_2\,\mathrm{SiLU}(S_1 \bar{z}_g + b_{S1}) + b_{S2}) / 2\big) - 1 \in (-3, 1)^3$.
   - $\ell^{\text{new}}_g = \mathrm{clamp}(\ell_g + c_g,\, -20.0,\, \ell_{\max})$ where $\ell_{\max} = \min(2.0,\, \ln(2.5\,R_{\text{budget}}))$ whenever `dat-exact` snapshot sphere budgeting ($R_{\text{budget}} = 0.5\,\gamma\,r_{\text{query}} > 0$) is active (`NEDO_MAX_LOG_SCALE = 2.0` otherwise, with non-finite guards on $\bar{z}_g$ and $\ell_g$). Coupling $\ell_{\max}$ to the active DAT displacement-sphere budget prevents local DAT-frozen pinches from driving $\exp(\ell_g) \gg R_{\text{budget}}$, which would otherwise collapse `histUpd / exp(log_scale) -> 0` into a positive-feedback runaway and launch unpinched vertices in the same solver group.
   - $\Delta x^{\text{proposed}}_i = \exp(\ell^{\text{new}}_g) \odot d_i$.
7. **Pin Enforcement, DAT Truncation & History Commit**:
   - Apply pins to $x^{(k)} + \Delta x^{\text{proposed}}$.
   - Truncate displacement via DAT (VT + EE + analytic collider separating planes) and snapshot displacement-sphere budget ($R_{\text{budget}} = 0.5\,\gamma\,r_{\text{query}}$) to obtain $x^{(k+1)}$.
   - Store **post-DAT accepted update** in history: $\text{last\_gradient}_i \leftarrow g^{\text{raw}}_i$, $\text{last\_update}_i \leftarrow x^{(k+1)}_i - x^{(k)}_i$, $\text{log\_scale}_g \leftarrow \ell^{\text{new}}_g$.
   - If any vertex hit $R_{\text{budget}}$, refresh contact pairs from $x^{(k+1)}$ on GPU before the next iteration.
8. **Step Finalization**:
   - $v^{n-1} \leftarrow v^n$, $v^n \leftarrow (x^{(K)} - x^n) / \Delta t$, $x^{n+1} \leftarrow x^{(K)}$.
   - History persists across steps (reset only on explicit `body.reset()` or topology change).

---

## 4. System Architecture & WebGPU Compute Pipeline

### 4.1 Layered Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Renderer Adapters (optional subpath exports — zero core coupling)         │
│  ┌──────────────────────────┐  ┌────────────────────────┐  ┌────────────┐ │
│  │ package/three            │  │ package/webgl          │  │ Bare       │ │
│  │ • WebGPURenderer (GPU2GPU│  │ • Headless WebGPU +    │  │ WebGPU     │ │
│  │   + optional TSL nodes)  │  │   async triple-buffer  │  │ • GPUBuffer│ │
│  │ • WebGLRenderer (async   │  │   staging ring         │  │   views &  │ │
│  │   ring readback)         │  │   for raw WebGL2       │  │   encoder  │ │
│  └────────────┬─────────────┘  └───────────┬────────────┘  └─────┬──────┘ │
└───────────────┼────────────────────────────┼─────────────────────┼────────┘
                └────────────────────────────┼─────────────────────┘
                                             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Public TypeScript Core API (renderer-independent, zero DOM required)      │
│  • World, ClothBody, SoftBody, Collider, SpringConstraint, GrabHandle      │
│  • Fixed-step accumulator, overload policies, structured diagnostics       │
│  • Mesh builders, validators, welding, barycentric embedding, presets      │
└────────────────────────────────────────────┬───────────────────────────────┘
                                             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Simulation Backend Interface (ISolverBackend)                             │
│  ┌────────────────────────────────────┐  ┌──────────────────────────────┐ │
│  │ WebGPUSolverBackend (Production)   │  │ CpuReferenceBackend (Tests)  │ │
│  │ • Raw WGSL compute pipelines       │  │ • Exact FP32/FP64 TS mirror  │ │
│  │ • <= 8 storage buffers / stage     │  │ • Node.js Vitest parity &    │ │
│  │ • Indirect GPU dispatch loop       │  │   finite-difference checks   │ │
│  │ • FP32 baseline + optional f16 GNN │  │                              │ │
│  └────────────────────────────────────┘  └──────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 WebGPU Hardware Contract & Buffer Layout

To run reliably across Apple Silicon (Metal/Dawn), NVIDIA/AMD/Intel (D3D12/Vulkan), and mobile GPUs **without requesting elevated device limits**:

- **Strict `<= 8` storage buffers per compute shader** (WebGPU default `maxStorageBuffersPerShaderStage = 8`).
- **All GNN weights packed into 1 single flat `weights` storage buffer** (`113,672` floats = `454,688 B` FP32 / `227,344 B` FP16 when `shader-f16` is supported and enabled, with `mlp0` `[96, 384]` repacked into 4 contiguous `[96, 96]` slices and `dir2` padded to `vec4` for 128-bit `vec4` tiled GEMM loads).
- **2D Register-Tiled GNN Kernels** (`nnEncode` / `nnUpdate`, 100% standard baseline WGSL, `<= 12.5 KiB` threadgroup storage):
  - **FP32**: `4×8` register-tiled GEMM (`@workgroup_size(12, 8)`, `BM = 32` vertices/workgroup, `BK = 16`, padded `sW[16×25]` `vec4<f32>` staging to avoid bank conflicts).
  - **F16** (`shader-f16`): `2×12` double-buffered register-tiled GEMM (`@workgroup_size(8, 16)`, `BM = 32` vertices/workgroup, `BK = 12`, ping-pong `sA[2×96]` + `sW[2×300]` `vec4<f16>` staging, halving live registers/thread to eliminate register spilling and cutting GEMM `workgroupBarrier()` count from `16` to `9`) for linear projections while keeping all LayerNorm statistics, residuals, GELU/SiLU/tanh activations, pooling, and outputs strictly in FP32.
- **16-byte aligned `vec4<f32>` simulation buffers** (zero WGSL `vec3` stride bugs, 128-bit coalesced loads):
  - `posMass[N]`: `xyz = x_curr`, `w = mass`
  - `candPin[N]`: `xyz = x_cand`, `w = bitcast(flags)` (`bit 0 = pinned`, `bits 1..14 = groupId (up to 16,383 groups)`, `bit 15 = isInactive (sleeping/disabled)`, `bits 16..27 = bodyId (up to 4,096 bodies, validated at creation)`, `bit 28 = skipExport`, `bit 29 = isDisabled`, `bit 30 = selfContactEnabled`, `bit 31 = isSurf`; packed directly via `Uint32Array` buffer views so `0xff`-exponent bit patterns are preserved verbatim across all JS engines)
  - **64-vertex aligned, solver-group-contiguous packing**: on WebGPU, every body is aligned to a 64-vertex boundary and bodies are packed contiguously by `solverGroup` (`groupRanges[g] = (startVert, spanVerts)`), keeping 64-thread workgroups warp-uniform in `bodyIdx`, `solverGroup`, and `isInactive` flags with zero cross-body divergence.
  - `velPrev[N]` / `velCurr[N]`: `xyz = velocity`, `w = damping_or_pad`
  - `inertial[N]`: `xyz = x_inertial`, `w = 0`
  - `gradBuf[N]`: `xyz = gradient` (written deterministically for elasticity; `atomic<u32>` overlay for dynamic contacts)
  - `histGrad[N]`, `histUpd[N]`: `vec4<f32>` per vertex
  - `groupState[G]`: `logScale: vec4<f32>`, `rms: f32`, `freeCount: u32`, `vertCount: u32`, `pad: u32`
- **No `atomic<i64>` or native float `atomicAdd` required**:
  - **Global mean pool**: 2-pass workgroup shared-memory reduction (`var<workgroup> smem[64]`) → partial buffer `poolPartials[numWorkgroups, 96]` → summed in `nn_finish` (1 workgroup of 96 threads per group). 100% standard WGSL, zero overflow.
  - **Static elasticity gradients** (`stretching`, `bending`, `tet`):
    - Element pass computes nodal gradients **once** (`1×` FLOPs) and writes to flat `elemCornerGrad` (zero atomics).
    - Vertex pass gathers incident corners via precomputed static CSR lists and sums into `gradBuf` (**100% deterministic, zero atomic contention**).
  - **Dynamic contact gradients** (VT/EE pairs + springs): sparse writes via lock-free WGSL `atomicCompareExchangeWeak` (`atomicAddF32`) on `gradBuf_u32`.
  - **DAT truncation fractions** (`t ∈ [0, 1]`): non-negative IEEE-754 `f32` preserves order under `u32`, so `atomicMin(&frac_u32[v], bitcast<u32>(t))` is a **1-instruction hardware atomic**.

### 4.3 Per-Substep Zero-Stall GPU Command Pipeline

An entire frame (`substeps × iterations`) encodes into **one `GPUCommandEncoder`** with zero mid-step CPU synchronization:

```text
[Host] queue.writeBuffer(frameUniforms, colliderTransforms, pinTargets, forces)
[GPU CommandEncoder]
  For each substep (1..maxSubsteps):
    0. reduce_body_aabbs + cull_body_broadphase (+ apply_broadphase_wake when sleeping)
       -> tight per-body world AABBs (NaN-guarded), swept analytic collider culling (up to 126/body + overflow counter `colliderCullOverflow` & fallback),
          mask-aware inter-body overlap -> spatial-hash participation & immediate GPU sleep auto-wake
    1. predict_step            -> inertial, adaptive target (respecting pins & active-mask sleep)
    2. If DAT enabled:
         cond_detect_contacts  -> indirect dispatch (bypassed completely if 0 bodies need spatial hash)
         dat_project_init      -> up to 3 indirect-gated DAT passes on target
    3. For each solver iteration (0..K-1):
         a. eval_elasticity_elements  (cloth stretch + bend; tet SNH) -> corner grads (skip inactive)
         b. eval_vertex_grad          (inertia + gravity + extForce + culled analytic colliders
                                       + gather corner grads) -> gradBuf
         c. eval_springs_and_contacts (stitches/grabs + indirect VT/EE contact & friction)
         d. nn_reduce                 (mask pinned/inactive, per-group peak & sum_sq; 1-WG/group
                                       `nn_reduce_per_group` for maxGroupSpan<=16384, zero atomics, any numGroups)
         e. nn_encode                 (finalize group RMS, 9D features, 9->96->96 + norm1 -> h0, v;
                                       workgroup early-exit for sleeping/disabled bodies)
         f. nn_graph_update           (CSR neighbor mean, proj + norm2 + 96->384->96 GELU
                                       + out_norm, direction head, workgroup pool partials;
                                       workgroup early-exit for sleeping/disabled bodies)
         g. nn_finish                 (finalize group pool, scale_head, update log_scale,
                                       proposal = cand + exp(log_scale) * dir, apply pins)
         h. If DAT enabled:
              dat_init -> dat_prim_bounds -> indirect dat_vt & dat_ee -> dat_analytic_sdf (culled)
              -> dat_apply_commit (commits x_cand, updates history.last_update = accepted dx,
                                   sets refreshFlag + indirect args if sphere budget exceeded)
              -> indirect_detect_contacts (0 workgroups if refreshFlag == 0 or anyNeedsHash == 0!)
            Else:
              commit_iteration        (commits x_cand, updates history)
    4. finalize_step           -> prevVel = vel; vel = (cand - pos) / dt; pos = cand
  [End substeps]
  5. render_export_and_normals -> skips packedPos/atomic face normals for embedded-only/disabled/sleeping bodies
                                  while keeping NaN, maxSpeed, and tet-inversion diagnostics exact
  6. [ThreeSyncGroup WebGPU]   -> 1 shared compute pass for all GPU-skinned bindings + batched buffer copies
                                  + optional non-blocking bodyAabbs readback for frustum-culling boundingSphere
     [WebGL adapter]           -> copyBufferToBuffer(renderPos -> ringStagingBuf[slot]) (if slot free)
[Host] device.queue.submit([encoder.finish()])
```

### 4.4 Spatial Hash, Pipeline Caching & DAT Contact Pipeline Details

- **Async Per-Device Pipeline Cache (`pipelineCache.ts`)**: `GPUShaderModule`s and `GPUComputePipeline`s are cached per `GPUDevice` via a `WeakMap` and compiled in parallel via `createComputePipelineAsync()` for the `core` group at `createWorld()` time, with optional pre-warming via `world.warmPipelines(['tet', 'cloth', 'selfContact', 'trimesh', 'skinning', 'telemetry', 'analyticSurface', 'rigid'])` and lazy on-demand compilation for unused feature groups.
- **1 Compute Pass per Frame (Multi-Substep + Render Export)**: All substeps (`1..maxSubsteps`) plus render export execute inside a **single** `GPUComputePassEncoder` (`nn_scale_head` clears `poolBuckets` and `groupStats` in-place after reading; cloth stretching + bending corner gathers are fused into `gather_corner_grad_pair`; `nnProposeCommitNoDat.wgsl` and `nnProposeDatInit.wgsl` fuse GNN proposal with either direct commit or DAT initialization, eliminating the `proposed` round-trip).
- **Adaptive 2-Tier AABB-Rasterized Spatial Hash (`2,048` vs `32,768` cells), NaN Containment & Fused Face+Edge Scan**:
  - Small/medium scenes (`<= 2,048` total surface primitives) automatically select the `2,048`-cell tier (**Tier 0 Fine** `16×16×6 = 1,536` + **Tier 1 Coarse** `8×8×4 = 256` + **Tier 2 Oversized** `2,047`) and scan BOTH face and edge histograms simultaneously in **1 dispatch** (`scan_single_2048`).
  - Larger scenes (`> 2,048` primitives) select the `32,768`-cell tier (**Tier 0 Fine** `32×32×29 = 29,696` + **Tier 1 Coarse** `16×16×8 = 2,048` + **Tier 2 Oversized** `32,767`) and scan both histograms in **3 fused dispatches** (`wgId.y = 0, 1`).
  - **Scale-Invariant Exponent-Histogram 2-Tier Hashing, NaN Containment & Broadphase Skipping**: `spatialHashBuild.wgsl`, `spatialHashQuery{Vt,Ee}.wgsl`, and `bodyAabbReduce.wgsl` guard all vertex coordinates with explicit `is_finite` checks and inverted reject tests (`!(...)`) so non-finite primitives are skipped instead of poisoning the oversized bucket or causing cross-body pair-overflow storms. `spatialHashBuild.wgsl` builds a **64-bin half-octave IEEE-754 exponent histogram** (`15 µm`–`24 km`, scale-invariant) of active primitive AABB extents, selects `fineCell` (~60th percentile) and `coarseCell` (~99th percentile, automatically enabled when `coarseCell > 1.35 * fineCell` and bypassed with zero overhead on uniform meshes), and rasterizes each primitive's AABB into at most `2×2×2 = 8` cells in its assigned tier (`ovBucket` mathematically bounded `<= 32` for extreme mega-outliers like 4 m floor triangles). Per-body AABB overlap + `collisionGroup`/`collisionMask` broadphase (`bodyAabbReduce.wgsl` + `bodyBroadphaseCull.wgsl`, `CULL_STRIDE = 128`, `CULL_MAX_COLS = 126` overlapping colliders/body with explicit `colliderCullOverflow` counter in `refreshFlag[2]`) skips separated `selfContact: false`/sleeping bodies from spatial-hash insertion/query and zeros all indirect hash/contact dispatches when zero bodies require spatial hashing.
  - Per-body `selfContact: false` skips intra-body VT/EE pairs in `query_vt`/`query_ee` while preserving inter-body collisions.
  - `contact.refreshMode: 'substep'` runs 1 broadphase build per substep (executed **after** `predict` DAT + swept collider pushes when `dat === true`, using the prior snapshot for `predict` and rebuilding once on first step / topology / reset / enable / filter / wake) + 1 predict DAT sweep and skips per-iteration conditional broadphase dispatches (vs. `'dat-exact'` default).
- **Exact Cell-Min Dedup Query + Direct Pair Emission + Explicit Overflow & NaN Monitoring**:
  - Because `fineCell >= 2 * queryRadius` and every regular primitive is AABB-rasterized into `<= 2×2×2` cells, `query_vt` visits at most `2×2×2 = 8` fine cells (down from 27) plus `1–2` coarse cells on mixed-scale meshes, and `query_ee` queries tight `[lo0Exp, hi0Exp]` bounds with asymmetric cross-tier ownership (`Tier 0 -> Tier 1/2`, `Tier 1 -> Tier 2`, same-tier `e1 > e0`) and exact 1-line cell-min deduplication (`gx == max(qLo.x, fLo.x) && ...`) so every overlapping pair is tested at most once with zero missed pairs and zero `±0.5 * maxExt` bloat. Both `query_vt` and `query_ee` hoist `filterRowPtr` once per thread, reject non-overlapping AABBs before loading `w1`, apply binary-search `k`-ring topological filtering before fetching random `candPin` vertex positions, and only then run exact point-triangle / segment-segment distance tests.
  - Active pairs are emitted directly via `slot = atomicAdd(&pairCounts[kind], 1u)`. If `slot >= capacity`, `atomicAdd(&overflowCounts[kind], 1u)` increments—never silently hidden.
  - Non-blocking 24-byte `overflowStagingBuf` monitor piggybacks `diagU32[2]` (`nanFlag`) and `refreshFlag[2]` (`colliderCullOverflow`) alongside VT/EE/rigid overflow counters: automatically emits `world.on('nanDetected', ...)` during normal GPU stepping, suppresses pair-buffer auto-growth during a `NaN` storm, and otherwise fires `world.on('contactOverflow', info)` AND grows pair buffer capacity `2×` before the next frame.
- **Tet-DAT Inversion Guard, Twist-Free Swept Kinematic DAT & Substep Interpolation**:
  - `datTruncateTet.wgsl` checks every tetrahedron's cubic volume polynomial $J(t) = \det(F(t))$ along the linear step $x^{(k)} \to x^{\text{proposed}}$ using Bernstein convex-hull fast rejection and monotone critical-point bisection, writing `atomicMin` into `fractionsU32` whenever $J(t) < J_{\min}$.
  - Optional predict DAT retry sweeps (`sw = 1..5`, `predictSweeps = 6` in `'dat-exact'` mode) gate vertex init, VT/EE pair truncation (`indirectArgs[24..29]`), and commit on `didRefresh` from the prior sweep so inactive retries are 0-workgroup GPU no-ops while fast ballistic/whipping cloth (up to `6 * R_budget / dt`) reaches its inertial target cleanly inside `predict` instead of forcing solver iterations to chase an unfinished `x_inert` and pump `log_scale`.
  - **Twist-free swept kinematic analytic DAT, multi-collider plane-last floor-pinch DAT & moving-pinned-cloth DAT** (`datInit.wgsl`, `nnProposeDatInit.wgsl`, `datAnalyticSurface.wgsl`, `datPinSweep.wgsl`, `datCommit.wgsl`, `DatInitParams` 32B with `isPredict`): during `isPredict` (`sw == 0`), evaluates collider motion $T_{\text{prev}} \to T_{\text{next}}$ by testing the relative-motion segment against the previous collider surface (catching both centerline impalement, $> 2r$ pass-through, and shallowly-penetrating advancing sweeps `-0.5r < gapPrev <= minGap` without false pushes from retreating or distant joints), transporting capsule normals via twist-free `rotate_shortest_arc(prevAxisHat, curAxisHat, n)`, and combining simultaneous kinematic pushes with orthogonal-corner-preserving, pinch-safe projected weighting so 90° limb joints clear 100% while scissor-closing walls cancel safely. Static collider clamping executes in **two phases** (non-planes first, plane boundaries `ctype == 0u` last) and persists `proposed[i] = cur + d` only *after* clamping so no earlier-indexed floor or wall plane can ever be bypassed by a later-indexed capsule/sphere/box; when a moving collider pinches a vertex against a static collider (`dot(swPush, n) < -0.25 * swPushLen` with off-center tangential component), the blocked normal impulse is smoothly redirected into a tangent-preserving lateral glide along the static surface, and `dat_analytic_surface_apply` re-enforces static plane colliders after applying triangle-surface corrections. For animated pinned vertices and predict collider-driven vertices (`proposed[i].w = 1.0` -> `dispBuf[i].w = 1.0`, zero extra buffers) interacting with free cloth layers (`datPinSweep.wgsl` + `datRef.ts`), predict retry sweeps (`sw < predictSweeps - 1`) advance moving pinned vertices in `0.75 * budgetRadius` increments alongside the spatial-hash displacement sphere while carrying adjacent free cloth ahead of both moving pins and collider-swept inner folds via order-independent monotonic `atomicMax` (`posMax - negMax`), and the final sweep snaps pinned vertices to `100%` of `pinTargets` (`frac = 1.0`) so animated collars/cuffs and folded hems swept by fast limbs neither detach, self-intersect, nor get vetoed into moving colliders. During optimizer iterations (`isPredict == 0`), projects only the inward normal component into the supporting half-space with a $C^0$-continuous floor (`allow = max(max(s0, 0) * gamma, 1e-4)`) that prevents both single-step tunneling and the 1-ULP cliff at `gap = minGap` while allowing heavy soft bodies to settle smoothly into soft-penalty equilibrium without inflating `log_scale`. When `contact.analyticSurfaceContact: true` is enabled (`analyticSurfaceCull.wgsl` + `energyAnalyticSurface.wgsl` + `datAnalyticSurface.wgsl`, mirrored identically on `cpu-ref`), a 1×/substep broadphase pass (`analytic_surface_cull`) emits only overlapping `(faceIdx, colliderIdx)` candidate pairs with conservative swept slack into `surfColPairs` (falling back losslessly to per-face `bodyCull` scanning if capacity overflows), driving all downstream `energyAnalyticSurface` and `datAnalyticSurface` passes via `dispatchWorkgroupsIndirect` (with retry sweeps gated on `indirectArgs[12]` via `analytic_surface_cull_gate`, secondary swept-CCD fallback at the post-move closest point `bary_next` using exact entry-root `tau_hit` normals to catch diagonal/tangential sweeps across coarse triangles, $C^0$-continuous solver-iteration clamping `allow = max(max(s0, 0) * gamma, 1e-4)`, and vertex distribution using exact proportional clearance with a smooth `clamp(bary * 50, 0, 1)` collar fade so near-zero barycentric epsilon weights never receive full triangle pushes). Each pair applies conservative AABB + bounding-sphere + 6-FLOP triangle-plane slab early-outs before register-unrolled exact triangle–segment / triangle–point closest-point evaluation for `capsule` and `sphere` (and 4-point face sampling for `box`/`cylinder`).
  - **Built-in `kinematicInterpolation: true`** (`WorldOptions`): when `advance()`/`step()` executes `count > 1` substeps inside a single `GPUCommandEncoder`, linearly interpolates kinematic collider positions and updated `setPinTargets()` targets and hemisphere-slerps collider quaternions across substeps with zero per-frame allocations (preserving exact capsule lengths and single-submit batching).
- **GPU Telemetry & Zero-Atomic Cofactor Skinning**:
  - `bodyTelemetry.wgsl` (`8` storage buffers `<= 8`) runs 1 workgroup per body to reduce center of mass, total mass, mean velocity, kinetic energy, max speed, world AABB, contact vertex count, grounded mass fraction, and total contact load into an 80-byte-per-body persistent staging buffer (`world.readTelemetry()`, flushing pending collider/flag/filter/patch updates before reading and zeroing dynamic/contact fields on disabled bodies).
  - `renderSkin.wgsl` supports both `'recompute'` (area-weighted deformed mesh normals, default) and zero-atomic O(V) `'cofactor'` normals (`normalize(cof(F) · n_rest)`), reducing 72,361-vertex barycentric skinning from `0.247 ms` to `0.053 ms/frame` on Apple M5 WebGPU.
  - Opt-in `WorldOptions.sleeping` uses per-body GPU active-mask flags (`FLAG_INACTIVE` on `candPin.w`) so idle groups early-exit GNN/elasticity/contact workgroups while awake groups keep simulating, auto-waking sleepers immediately on GPU when an awake body's swept AABB (`posMass`, `posMass + velCurr * dt`, and driven `pinTargets`) or a moving kinematic collider overlaps them (`bodyBroadphaseCull.wgsl` + `bodyBroadphaseWake.wgsl`), preserving 1-hop spatial-hash coverage across multi-tier sleeping stacks, keeping rigid-attached and cross-group stitched assemblies sleep-coupled (both during sleep evaluation and transitively on `wakeGroup()` / disabling a stitched partner), and waking on forces, impulses, pins, grabs, collider motion, gravity changes, or resets.
  - `createThreeSyncGroup` (`src/three/ThreeBinding.ts`) batches `advance`/`step`, all active GPU-skinned visual meshes (1 shared compute pass, skipping settled disabled `'webgpu-direct'` pooled bodies only after encoding their disabled epoch so async fallback bindings still finish readback), all vertex/normal buffer copies, and optional non-blocking `bodyAabbs` readbacks (`autoUpdateBounds: true`, guarded against pre-substep, disabled, and caller-owned external-encoder submissions) into 1 `GPUCommandEncoder` and 1 `queue.submit()`.

### 4.5 Precision Policy (`fp32` vs `f16`)

- **Default: `precision: 'fp32'`** — runs on 100% of WebGPU devices, guarantees numerical parity (`< 1e-5` relative error vs PyTorch FP32 reference).
- **Optional: `precision: 'f16' | 'auto'`** — when `device.features.has('shader-f16')`, uses `vec4<f16>` weights and hidden activations in **both** the deformable `NeDO` GNN (113,574 params) and `NeDORigid` GNN (455,048 params) while keeping **all physics energies/forces/contacts, parallel-transported rigid history, gradients, RMS reductions, LayerNorm stats, `log_scale`, and DAT in `f32`**. Halves GNN weight bandwidth and accelerates GNN-bound scenes significantly on Apple Silicon and desktop GPUs, verified against FP32 parity suites for both solvers.

---

## 5. Renderer Integration & Compatibility Matrix

### 5.1 Compatibility Matrix

| Host Environment | Backend Path | GPU-CPU Sync | Shadows / Materials | Latency | v1 Status |
| --- | --- | --- | --- | --- | --- |
| **Bare WebGPU** | Injected or internal `GPUDevice`; exposes `GPUBuffer` views + `encodeStep(encoder)` | None (0 copies) | Caller-controlled | 0 frames | **Full v1** |
| **Three.js `WebGPURenderer`** (r180–r187+, TSL) | Shares `renderer.backend.device`; GPU-to-GPU `copyBufferToBuffer` into `geometry.attributes.position/normal` + optional TSL `StorageBufferAttribute` view | None (0 CPU readback) | **100% automatic** (all materials + shadows) | 0 frames | **Full v1** |
| **Three.js `WebGLRenderer` / Raw WebGL** (on WebGPU-capable browser) | Headless internal WebGPU `GPUDevice` + triple-buffered async `MAP_READ` staging ring | Non-blocking async (`mapAsync` only on free slot) | 100% automatic via `BufferAttribute.needsUpdate` | 1 frame (documented) | **Full v1** |
| **WebGL-only browser (no WebGPU)** | Throws structured `WebGPUUnavailableError` on `createWorld({ backend: 'webgpu' })`; optional `backend: 'cpu-ref'` for tiny meshes / tests | N/A | N/A | N/A | **Explicitly unsupported for real-time** |

### 5.2 Three.js `WebGPURenderer` Interop Contract (Audited against `three@0.187.0`)

Our audit of `three@0.187.0` revealed:
1. `WebGPURenderer` accepts an external `GPUDevice` via `new WebGPURenderer({ device })` OR exposes its own device at `renderer.backend.device` after `await renderer.init()`.
2. `WebGPUAttributeUtils.createAttribute` creates standard vertex `BufferAttribute`s with `GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST`.
3. `WebGPUAttributeUtils.createStorageAttribute` creates `StorageBufferAttribute`s with `GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST` and pads `itemSize = 3` → `4` (`vec4<f32>`).
4. Three.js does not yet expose a public `renderer.getAttributeGPUBuffer(attr)` method; accessing the `GPUBuffer` requires `renderer.backend.get(attr)?.buffer`.

**Our Encapsulated Interop Design (`src/three/gpuBridge.ts`)**:
- Isolate the **sole** Three.js backend touchpoint inside one 30-line version-tested bridge:
  - Ensures `position` and `normal` `BufferAttribute`s have initialized GPU buffers (calling `backend.createAttribute(attr)` if not yet allocated).
  - Retrieves `GPUBuffer` via `backend.get(attr)?.buffer`, validating `buffer instanceof GPUBuffer` and byte size.
  - **Automatic graceful degradation**: if a future Three.js release changes `backend.get`, the bridge logs one clear warning and cleanly falls back to the async CPU staging ring instead of crashing!
- **Bounding volumes & frustum culling**:
  - Deforming meshes move outside their rest bounding sphere. By default, `createThreeBinding` either sets `mesh.frustumCulled = false` (configurable) OR updates `geometry.boundingSphere` periodically from lightweight GPU-reduced per-body AABBs (only 24 bytes/body!).
- **Render-to-Simulation Topology Decoupling**:
  - **Cloth**: Automatically builds a `renderToSimVertex: Uint32Array` map when a visual Three.js geometry has UV seams or split hard edges (welding coincident vertices for the simulation mesh while preserving UVs/tangents on the visual mesh!).
  - **Volumetric Soft Body**: Supports **two** visual binding modes:
    1. *Boundary surface mode*: extracts outward boundary triangles of the tet mesh directly.
    2. *Barycentric embedding mode* (`bindEmbeddedMesh`): precomputes `(tetId, w0, w1, w2, w3)` for every vertex of an arbitrary high-res GLB/Three.js surface mesh relative to a coarser tetrahedral simulation cage (binding exterior vertices to the nearest tet by surface distance while extrapolating their original rest positions), then evaluates $x^{\text{render}}_k = \sum_{c=0}^3 w_c x^{\text{sim}}_{\text{tet}[c]}$ directly on the GPU every frame!

### 5.3 WebGL Async Ring-Buffer Synchronization

For Three.js `WebGLRenderer` and raw WebGL2 apps on WebGPU-capable browsers:
- Maintain a **3-slot staging buffer ring** (`GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ`), each tracking `{ state: 'idle' | 'pending' | 'ready', seqId: number }`.
- When `world.advance(dt)` finishes GPU submission, if an `'idle'` slot exists, encode `copyBufferToBuffer(renderPos, slot.posBuf)` (+ `renderNorm` if GPU normals enabled), submit, and immediately kick off `slot.mapAsync(GPUMapMode.READ)` without `await`ing it.
- When `mapAsync` resolves in the microtask queue, copy into a reusable double-buffered `Float32Array` CPU snapshot, `unmap()`, mark slot `'idle'`, and bump `completedSeqId`.
- `binding.update()` is **100% synchronous and zero-allocation**: if `completedSeqId > lastAppliedSeqId`, copies into `geometry.attributes.position.array` (and `normal.array`), sets `needsUpdate = true`, and returns `true`.
- Never piles up > 1 in-flight readback; never stalls `requestAnimationFrame`.

---

## 6. Public TypeScript API & Agent-Facing Ergonomics

### 6.1 Design Principles

1. **Zero NeDO internals required**: Developers configure physical quantities (`youngModulus`, `poissonRatio`, `density`, `friction`, `gravity`) or named presets (`SoftBodyPresets.jelly`, `ClothPresets.cotton`), not GNN hyperparameters.
2. **Explicit ownership & sync/async clarity**:
   - Async only where WebGPU requires it: `createWorld()`, `world.readPositions()`, `world.readDiagnostics()`.
   - Synchronous hot loop: `world.advance(frameDt)`, `world.step()`, `body.applyForce()`, `collider.setTransform()`, `binding.update()`.
   - Device ownership: if caller passes `device`, `world.dispose()` **never** destroys it; if library created `device`, `world.dispose()` destroys it cleanly.
3. **Zero per-frame heap allocations** in `advance()`, `step()`, `setTransform()`, `update()`.
4. **Fail-fast validation with actionable errors** (`MeshValidationError`, `ConfigValidationError`, `WebGPUUnavailableError`, `DeviceLostError`) — invaluable for both humans and coding agents!

### 6.2 Core API Surface (Target TypeScript Signatures)

```ts
// ── Package Entrypoints ──────────────────────────────────────────────────
// 'nedo-web-sim'         : Renderer-independent core (World, Bodies, Colliders, Mesh utils, Presets)
// 'nedo-web-sim/three'   : Three.js WebGPURenderer + WebGLRenderer adapter & TSL helpers
// 'nedo-web-sim/webgl'   : Low-level async snapshot bridge for non-Three.js WebGL apps
// 'nedo-web-sim/weights' : Optional inline bundled default weights for zero-config bundlers
// 'nedo-web-sim/testing' : CPU reference runner & numerical verification helpers

// ── Capabilities & World Creation ────────────────────────────────────────
export async function probeCapabilities(): Promise<{
  webgpu: boolean;
  shaderF16: boolean;
  maxStorageBuffersPerShaderStage: number;
  adapterInfo?: GPUAdapterInfo;
}>;

export interface WorldOptions {
  device?: GPUDevice;                     // Optional caller-owned WebGPU device
  backend?: 'webgpu' | 'cpu-ref';         // Default: 'webgpu'
  precision?: 'fp32' | 'f16' | 'auto';    // Default: 'fp32' (f16 gated on shader-f16)
  weights?: ArrayBuffer | Uint8Array | string | URL; // Defaults to bundled 2026-12-05.nedw
  gravity?: readonly [number, number, number]; // Default: [0, -9.81, 0] m/s²
  fixedDt?: number;                       // Default: 1 / 300 s
  maxSubsteps?: number;                   // Default: 6 (overload clamp per advance())
  overloadPolicy?: 'drop' | 'slowdown';   // Default: 'drop' (prevents spiral of death)
  solverIterations?: number;              // Default: 5 (1..60; higher = tighter residual)
  initialization?: 'adaptive' | 'inertial' | 'gravity'; // Default: 'adaptive'
  contact?: ContactOptions;               // dat, datGamma, tetInversionGuard, selfContact, refreshMode, queryRadius, radii/stiffnesses, restExclusionRadius, pair capacities
  sleeping?: SleepingOptions;             // Optional automatic sleep for settled scenes
  rigid?: boolean | RigidOptions;         // Opt-in NeDORigid rigid bodies, joints, rigid contacts & two-way coupling
  preloadPipelines?: PipelineGroupName[] | 'all'; // Pre-compile optional groups asynchronously during createWorld()
}

export async function createWorld(options?: WorldOptions): Promise<World>;

// ── World Lifecycle & Stepping ───────────────────────────────────────────
export interface World {
  readonly device: GPUDevice | null;
  readonly precision: 'fp32' | 'f16';
  readonly simTime: number;
  readonly stepCount: number;
  readonly fixedDt: number;
  readonly isDisposed: boolean;

  addCloth(desc: ClothDescriptor): ClothBody;
  addSoftBody(desc: SoftBodyDescriptor): SoftBody;
  addRigidBody(desc: RigidBodyDescriptor): RigidBody;
  addJoint(desc: JointDescriptor): JointHandle;
  addAttachment(desc: AttachmentDescriptor): AttachmentHandle;
  addCollider(desc: ColliderDescriptor): Collider;
  addSpring(desc: SpringDescriptor): SpringHandle;
  addStitch(desc: StitchDescriptor): StitchHandle;

  removeBody(body: DeformableBody): void;
  removeRigidBody(body: RigidBody): void;
  removeCollider(collider: Collider): void;

  /** Advances physics using fixed-step accumulator. Submits 1 GPU command buffer. Returns substeps run. */
  advance(frameDt: number): number;
  /** Runs exactly `count` fixed substeps synchronously onto the GPU queue. */
  step(count?: number): void;
  /** Bare WebGPU power-user hook: encodes `count` substeps into caller's GPUCommandEncoder without submitting. */
  encodeStep(encoder: GPUCommandEncoder, count?: number, options?: { exportRender?: boolean }): void;

  warmPipelines(groups?: PipelineGroupName[] | 'all'): Promise<void>;
  setGravity(g: readonly [number, number, number]): void;
  setSolverIterations(iterations: number): void;
  wake(): void;

  /** Non-blocking latest diagnostics (CPU counters + latest completed GPU telemetry). */
  getStats(): WorldStats;
  /** Async GPU readback of full diagnostics (Grad RMS, contact counts, inverted tets, overflow). */
  readDiagnostics(): Promise<WorldDiagnostics>;
  /** Compact 80-byte/body GPU telemetry (COM, mass, KE, maxSpeed, AABB, contact load). */
  readTelemetry(): Promise<BodyTelemetry[]>;

  on<K extends keyof WorldEvents>(event: K, cb: (payload: WorldEvents[K]) => void): () => void;
  dispose(): void;
}

// ── Bodies, Materials & Interaction ──────────────────────────────────────
export interface DeformableBody {
  readonly id: number;
  readonly kind: 'cloth' | 'softbody';
  readonly vertexCount: number;
  readonly solverGroup: number;

  pinVertex(vertexIndex: number, target?: readonly [number, number, number]): void;
  unpinVertex(vertexIndex: number): void;
  setPinTargets(indices: Uint32Array, targets: Float32Array): void;

  /** Applies force in Newtons (N) for the next substep(s). Optional vertexIndex or uniform body distribution. */
  applyForce(force: readonly [number, number, number], vertexIndex?: number): void;
  /** Applies instantaneous impulse in N·s (Δv = J / m). */
  applyImpulse(impulse: readonly [number, number, number], vertexIndex?: number): void;

  /** Creates a soft spring grab handle at a vertex (ideal for pointer drag / character grab). */
  grab(vertexIndex: number, target: readonly [number, number, number], stiffness?: number): GrabHandle;

  /** GPU buffer views for bare WebGPU integration (valid until topology rebuild / dispose). */
  getPositionBufferView(): GPUBufferViewSlice;
  getNormalBufferView(): GPUBufferViewSlice;
  /** Async CPU snapshot (uses reusable staging buffer; optional target Float32Array for zero-alloc). */
  readPositions(out?: Float32Array): Promise<Float32Array>;

  reset(positions?: Float32Array, velocities?: Float32Array): void;
}

export interface ClothBody extends DeformableBody {
  readonly kind: 'cloth';
  readonly triangleCount: number;
  setMaterial(patch: Partial<ClothMaterial>): void;
}

export interface SoftBody extends DeformableBody {
  readonly kind: 'softbody';
  readonly tetCount: number;
  readonly surfaceTriangleCount: number;
  setMaterial(patch: Partial<SoftBodyMaterial>): void;
}

export type ColliderDescriptor =
  | { type: 'plane'; normal: readonly [number, number, number]; offset: number; friction?: number; label?: string }
  | { type: 'sphere'; center: readonly [number, number, number]; radius: number; friction?: number; label?: string }
  | { type: 'capsule'; a: readonly [number, number, number]; b: readonly [number, number, number]; radius: number; friction?: number; label?: string }
  | { type: 'box'; center: readonly [number, number, number]; halfExtents: readonly [number, number, number]; rotation?: readonly [number, number, number, number]; friction?: number; label?: string }
  | { type: 'cylinder'; center: readonly [number, number, number]; radius: number; halfHeight: number; rotation?: readonly [number, number, number, number]; friction?: number; label?: string }
  | { type: 'trimesh'; positions: Float32Array; indices: Uint32Array | Uint16Array; friction?: number; maxQueryDist?: number; position?: readonly [number, number, number]; rotation?: readonly [number, number, number, number]; label?: string };

export interface Collider {
  readonly id: number;
  setTransform(position: readonly [number, number, number], rotation?: readonly [number, number, number, number]): void;
  setEnabled(enabled: boolean): void;
}
```

### 6.3 Three.js Integration Ergonomics (`package/three`)

```ts
import * as THREE from 'three/webgpu'; // or 'three' for WebGLRenderer!
import { createWorld, createTetSphere, SoftBodyPresets } from 'nedo-web-sim';
import { createThreeBinding, getWebGPUDevice } from 'nedo-web-sim/three';

const renderer = new THREE.WebGPURenderer({ antialias: true });
await renderer.init();

// Shares Three.js's GPUDevice (or creates headless WebGPU device automatically for WebGLRenderer)
const world = await createWorld({ device: getWebGPUDevice(renderer), solverIterations: 5 });

const tetMesh = createTetSphere({ radius: 0.15, subdivisions: 3 });
const jelly = world.addSoftBody({ ...tetMesh, material: SoftBodyPresets.jelly });
world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

// Automatically binds GPU-to-GPU (WebGPURenderer) or async staging ring (WebGLRenderer)!
// Works with MeshPhysicalMaterial, MeshStandardMaterial, NodeMaterial, and shadow maps untouched.
const binding = createThreeBinding({ renderer, world, body: jelly, mesh: visualMesh });

function animate(dt: number) {
  world.advance(dt);     // Encodes + submits compute step
  binding.update();      // GPU-to-GPU copy (WebGPU) or applies latest async snapshot (WebGL)
  renderer.render(scene, camera);
}
```

### 6.4 Agent-Facing Usability Features

- **Batteries-included procedural mesh & validation toolkit**:
  - `createClothGrid({ width, height, segmentsX, segmentsY, position })`
  - `createTetBox({ size, cells })` (Kuhn-split 6-tet/cell positive-volume generator)
  - `createTetSphere({ radius, resolution })` (valid positive-volume tetrahedral sphere)
  - `validateClothMesh(positions, indices)` & `validateTetMesh(positions, tets)` returning structured diagnostics (`degenerateIndices`, `invertedTets`, `nonManifoldEdges`, `unreferencedVertices`).
  - `weldSurfaceMesh(positions, indices, tolerance)` returning `{ simPositions, simTriangles, renderToSim }`. The grid is a lookup only; welds use Euclidean distance to a retained vertex.
  - `computeBarycentricEmbedding(surfacePositions, tetPositions, tets)` for binding arbitrary high-res visual meshes to coarse tet cages!
- **Named Physical Presets**: `ClothPresets` (`silk`, `cotton`, `denim`, `canvas`) and `SoftBodyPresets` (`jelly`, `rubber`, `foam`, `firmGel`).
- **Mutation Batching & Dirty Rebuild Policy**: Adding/removing bodies marks GPU topology dirty and triggers a clean automatic rebuild at the start of the next `step()` / `advance()`—avoiding redundant N² buffer reallocations when spawning 10 bodies during scene setup.

---

## 7. Checkpoint Format & Reproducible Conversion Workflow

- **Offline Conversion Script**: `scripts/convert-checkpoint.py` (pure Python 3 stdlib, zero PyTorch/pickle execution!):
  1. Verifies input `.pt` SHA-256 (`2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`).
  2. Parses `archive/data.pkl` opcodes via `pickletools.genops` to extract exact tensor names, shapes, strides, and storage IDs (`0..23`) plus `config.network`.
  3. Validates exact tensor shapes against `LearnedOptimizer(width=96, depth=1)` (`113,574` params).
  4. Emits:
     - `assets/weights/nedo-2026-12-05.fp32.nedw` (32-byte header: magic `'NEDW'`, version `1`, dtype `fp32=0 / fp16=1`, `width=96`, `depth=1`, `paramCount=113574`, `initialScale=1e-4`, `crc32` + `454,296 B` raw contiguous tensors in canonical order).
     - `assets/weights/nedo-2026-12-05.fp16.nedw` (IEEE-754 half-precision conversion for `shader-f16` fast path, `227,180 B`).
     - `assets/weights/nedo-2026-12-05.manifest.json` (source URL, upstream commit hash, input/output SHA-256 hashes, exact tensor byte offsets, license & citation).
- **Newton Neural PR #8 Converter**: `scripts/convert-newton-checkpoint.py` (stdlib Python 3, zero `pickle.load` execution) verifies upstream SHA-256 hashes and emits `.nedw` v2 (64-byte self-describing header) FP32/FP16 binaries + manifests for `nedo-rigid-pr8` (`455,048` params) and `nedo-deformable-local-pr8` (`113,380` params), plus extracts parity fixtures (`tests/fixtures/nedo-rigid-parity.json`, `nedo-distance-joint-parity.json`).
- **Fixture Generation Script**: `scripts/generate-parity-fixtures.py` (uses `uv run --with torch --with numpy` offline on CPU — no CUDA required!) to run the **exact** upstream `nedo/nn/network.py::LearnedOptimizer` on deterministic test graphs (small cloth patch, tet cube, pinned vertices, extreme gradient scales) and save golden JSON/binary fixtures (`tests/fixtures/gnn-parity.json`) with intermediate tensors (`features`, `h0`, `v`, `mean`, `normalized`, `direction`, `log_scale`, `update`)!

---

## 8. Repository & Package Layout

Single npm package with clean subpath exports and optional `three` peer dependency:

```text
nedo-web-sim/
├── GUIDE.md                            # Bundled downstream integration cookbook (shipped in npm tarball)
├── llms.txt                            # Compact agent & developer API index (shipped in npm tarball)
├── docs/
│   ├── nedo-web-agent-brief.md         # Original engineering brief (historical input)
│   └── design.md                       # This architecture & living design document
├── scripts/
│   ├── convert-checkpoint.py           # Safe stdlib .pt -> .nedw v1 converter (2026-12-05)
│   ├── convert-newton-checkpoint.py    # Safe stdlib .pt -> .nedw v2 converter (NeDORigid / PR #8)
│   ├── generate-parity-fixtures.py     # PyTorch CPU reference fixture generator
│   ├── run-browser-tests.mjs           # Playwright WebGPU browser test runner
│   ├── verify-pkg.mjs                  # npm pack + clean isolated consumer verifier
│   └── vite-test-server.mjs            # Local Vite server helper for Playwright harness
├── assets/
│   ├── examples.png, atelier.jpg, gelee.jpg, mecanique.jpg, cascade.jpg, dancer.jpg
│   └── weights/
│       ├── nedo-2026-12-05.{fp32,fp16}.nedw + .manifest.json
│       ├── nedo-rigid-pr8.{fp32,fp16}.nedw + .manifest.json
│       └── nedo-deformable-local-pr8.{fp32,fp16}.nedw + .manifest.json
├── src/
│   ├── index.ts                        # Public core exports ('nedo-web-sim')
│   ├── core/
│   │   ├── types.ts                    # Public interfaces, errors, presets
│   │   ├── weights.ts                  # .nedw v1/v2 binary loader & validator
│   │   ├── rigidMass.ts                # Analytical compound shape mass/COM/inertia
│   │   ├── World.ts                    # World, ClothBody, SoftBody, RigidBody, Collider, Joints, Attachments
│   │   ├── mesh/
│   │   │   ├── topology.ts             # Edges, hinges, boundary faces, CSR graphs
│   │   │   ├── filters.ts              # k-ring & rest-radius contact exclusion keys
│   │   │   ├── validate.ts             # Strict mesh & parameter validators
│   │   │   ├── embedding.ts            # Barycentric tet-to-visual embedding, welding, surface sockets
│   │   │   └── primitives.ts           # Cloth grid, tet box, tet sphere generators
│   │   ├── cpu/
│   │   │   ├── CpuReferenceBackend.ts  # Exact FP32/FP64 deformable CPU reference (for CI tests)
│   │   │   ├── nnRef.ts                # Reference deformable GNN forward pass
│   │   │   ├── energyRef.ts            # Reference stretching, bending, tet, contact, springs
│   │   │   ├── datRef.ts               # Reference VT/EE/tet/analytic DAT truncation
│   │   │   ├── rigidRef.ts             # Reference NeDORigid GNN, joints, attachments & coupling
│   │   │   └── rigidContacts.ts        # Reference 6-pair rigid–rigid & rigid–analytic manifolds
│   │   └── gpu/
│   │       ├── GpuSolverBackend.ts     # WebGPU deformable + coupled rigid orchestration
│   │       ├── RigidGpuPipeline.ts     # Self-contained NeDORigid GPU compute & readback ring
│   │       ├── pipelineCache.ts        # Per-GPUDevice async & lazy compute pipeline cache
│   │       ├── bvhBuilder.ts           # Flat-BVH builder for GPU trimesh colliders
│   │       ├── deviceUtils.ts          # Capability probing, device loss, weight packing
│   │       └── shaders/                # Raw .wgsl modules imported via Vite ?raw
│   │           ├── predict.wgsl, energy{Cloth,ClothBend,Tet,Vertex,Constraints}.wgsl, gatherGrad.wgsl
│   │           ├── energyContact{Vt,Ee}.wgsl, bvhTrimesh.wgsl
│   │           ├── nn{Reduce,Encode,EncodeF16,Update,UpdateF16,Finish,ProposeCommitNoDat,ProposeDatInit}.wgsl
│   │           ├── spatialHash{Build,QueryVt,QueryEe}.wgsl, prefixSum.wgsl, indirectCtrl.wgsl, condUtils.wgsl
│   │           ├── dat{Init,PinSweep,TruncateVt,TruncateEe,TruncateTet,Commit}.wgsl
│   │           ├── renderExport.wgsl, renderSkin.wgsl, skinNormals.wgsl, vertexPatch.wgsl, bodyTelemetry.wgsl
│   │           ├── bodyAabbReduce.wgsl, bodyBroadphaseCull.wgsl, bodyBroadphaseWake.wgsl, bodyWakeNeighbors.wgsl
│   │           ├── analyticSurfaceCull.wgsl, energyAnalyticSurface.wgsl, datAnalyticSurface.wgsl
│   │           └── rigid*.wgsl         # Complete NeDORigid FP32/F16 NN, joints, manifolds, coupling & DAT
│   ├── three/
│   │   ├── index.ts                    # 'nedo-web-sim/three' subpath entry
│   │   ├── ThreeBinding.ts             # WebGPURenderer, WebGLRenderer, ThreeRigidBinding & ThreeSyncGroup
│   │   └── gpuBridge.ts                # Encapsulated Three.js r187 GPUBuffer interop
│   ├── webgl/
│   │   └── index.ts                    # 'nedo-web-sim/webgl' async snapshot bridge
│   ├── weights/
│   │   └── index.ts                    # 'nedo-web-sim/weights' bundled .nedw loaders & URLs
│   └── testing/
│       └── index.ts                    # 'nedo-web-sim/testing' CPU reference & diagnostics
├── examples/                           # Three.js WebGPURenderer interactive showcases
│   ├── atelier/                        # Welded shirt (weld + renderToSim) on a kinematic dress form
│   ├── gelee/                          # Graded-stiffness tet soft bodies with barycentric skinning
│   ├── mecanique/                      # NeDORigid: PD gripper + soft ball, grabbable pendulum + silk, weight + cushion
│   ├── cascade/                        # Multi-instance sunlit atrium: 40 pooled orbs + linen hammock + 38 colliders + RenderPipeline/GTAO/Bloom/AgX
│   ├── dancer/                         # Full-length unified silk satin gown + sheer chiffon cape on a 46-collider animated dancer (kinematicInterpolation + swept DAT + analyticSurfaceContact)
│   └── shared/hud.css                  # Shared showcase HUD styling
├── tests/
│   ├── fixtures/                       # Golden PyTorch / PR #8 parity JSON fixtures
│   ├── unit/                           # Vitest Node tests (weights, parity, FD gradients, mesh, rigid)
│   └── browser/                        # Playwright Chrome WebGPU parity, contact, rigid, demos & benchmarks
├── NOTICE                              # Apache-2.0 attribution for NeDO, Newton & Newton Neural
└── LICENSE                             # Apache-2.0 license
```

---

## 9. Phased Implementation Plan & Acceptance Gates

### Phase 1 — Numerical & Model Parity Baseline
**Goal:** Provably exact GNN forward pass + physical energy gradients + simple cloth & tet stepping.
- Implement `scripts/convert-checkpoint.py` and `scripts/generate-parity-fixtures.py`.
- Implement `.nedw` binary loader + exact TypeScript `CpuReferenceBackend` (`nnRef.ts`, `energyRef.ts`).
- Verify `CpuReferenceBackend` against PyTorch golden fixtures:
  - **Gate 1A (Model Parity):** Every intermediate tensor (`features`, `h0`, `v`, `direction`, `log_scale`, `update`) matches PyTorch FP32 within `max_abs_err < 1e-5`.
  - **Gate 1B (Gradient Parity):** Central finite-difference check on stretching, bending, Stable Neo-Hookean tet, analytic contact, friction, and spring energies matches analytical gradients within `< 1e-4` relative error.
- Implement WebGPU compute shaders for the 4-stage GNN + elasticity + predict/finalize (`GpuSolverBackend` v0, no self-contact yet).
- **Gate 1C (WebGPU Parity):** Browser WebGPU GNN output and 10-step free-fall / pinned cloth & tet trajectories match `CpuReferenceBackend` within `< 1e-4`.

### Phase 2 — Full Contact Pipeline, DAT & Multi-Body Simulation
**Goal:** Production-correct collision safety, self-contact, inter-body contact, and simultaneous cloth + soft bodies.
- Implement analytic SDF colliders (`plane`, `sphere`, `capsule`, `box`, static & moving kinematic) with contact barrier, Coulomb friction, and analytic DAT truncation.
- Implement GPU Spatial Hash (counting sort + 3-level Blelloch scan + direct pair emission with overflow detection) + `k`-ring & rest-radius exclusion filters.
- Implement full VT + EE separating-plane DAT + displacement-sphere budget + `dispatchWorkgroupsIndirect` zero-stall contact refresh.
- Implement soft spring grabs (`body.grab()`) and panel stitches (`world.addStitch()`).
- **Gate 2A (Contact Integrity):** Layered cloth drop onto rotating sphere (3 layers, 2,883 verts / 5,400 tris) and volumetric squishy ball drop (2K verts / ~6K tets) complete with **0 triangle-triangle self-intersections**, **0 inverted tets**, and **0 silent contact overflows** across 5, 10, and 20 iterations.
- **Gate 2B (Heterogeneous World):** Simultaneous silk cloth (`0.2 kg/m²`) + soft jelly cube (`E = 30 kPa, 1000 kg/m³`) colliding with each other and a kinematic sphere with stable per-group `log_scale`.

### Phase 3 — Library API, Mesh Tooling & Three Renderer Paths
**Goal:** Complete public API, visual binding, and three clean standalone integration examples.
- Finalize `World`, `ClothBody`, `SoftBody`, `Collider`, `GrabHandle`, presets, strict validators, `weldSurfaceMesh`, and `computeBarycentricEmbedding`.
- Implement GPU `renderExport.wgsl` (1:1, seam-unweld remap, barycentric tet skinning, smooth vertex normals, per-body AABB).
- Implement `src/three/` (`WebGPURenderer` GPU-to-GPU sync + optional TSL `StorageBufferAttribute` export + `WebGLRenderer` async triple-buffered staging ring) and `src/webgl/`.
- Build 4 independent integration showcases (evolved from the initial bare/WebGPU/WebGL smoke demos, while all three renderer paths remain verified in `tests/browser/`):
  1. `examples/atelier/` (Welded cloth shirt with `renderToSim`, kinematic dress form, wind, interactive grab)
  2. `examples/gelee/` (Graded-stiffness Neo-Hookean tet desserts with barycentric visual skinning, sleeping, PBR transmission)
  3. `examples/mecanique/` (`NeDORigid` PD-driven gripper + soft ball, grabbable revolute pendulum + self-contacting silk pennants, grabbable weight on soft cushion)
  4. `examples/cascade/` (Multi-instance sunlit architectural atrium: 40 pre-allocated pooled soft-body orbs + woven linen hammock + 38 colliders + collision layers + per-body sleep + batched `ThreeSyncGroup` + Three.js `RenderPipeline`/GTAO/Bloom/AgX)
- Configure npm library build (Vite library mode + `vite-plugin-dts` / `tsc` declarations, strict `package.json` `exports`, optional `three` peer dependency) and verify installation from `npm pack` tarball.
- **Gate 3A:** All 4 showcases run cleanly; dynamic add/remove/reset/dispose + simulated WebGPU `device.lost` recovery tested with zero resource leaks.

### Phase 4 — Performance Optimization, `shader-f16`, Benchmarks & Release Hardening
**Goal:** Verified real-time performance, optional `f16` fast path, optional triangle-mesh BVH collider, and publication-ready docs.
- Add optional `precision: 'f16'` GNN shaders (verified against FP32 trajectory drift tolerances) and profile/optimize WGSL workgroup sizes, memory coalescing, and dispatch counts.
- Implement GPU Flat-BVH Triangle Mesh Collider (`type: 'trimesh'`, `bvhBuilder.ts` + `bvhTrimesh.wgsl`) and analytic `cylinder` collider.
- Run comprehensive benchmark suite (`npm run bench`) on Apple M5 macOS (Chrome WebGPU) reporting: simulation ms/substep, full rendered frame p50/p95 FPS, real-time factor, and WebGL readback latency across cloth, soft-body, rigid, and coupled workloads. Report untested platforms (Windows/NVIDIA, Linux/Vulkan, Safari, Firefox, mobile) explicitly as untested.
- Write production `README.md`, `NOTICE`, API docs, and agent-friendly quick-start recipes.

---

## 10. Risks, Mitigations & Open Owner Decisions

### Key Technical Risks

1. **WGSL `erf()` accuracy for GELU**: Standard WGSL lacks `erf()`. We will use Abramowitz & Stegun 7.1.26 (`max error < 1.5e-7`) or minimax rational approximation and assert `< 1e-6` error against PyTorch `nn.GELU()` in Gate 1A.
2. **Spatial hash cell explosion under extreme stretching**: If one degenerate triangle stretches to 10 m, `cell = radius + extent` becomes huge and collapses all primitives into 1 cell! Mitigation: clamp `cell` or warn/cap huge primitives (just as upstream `BodyDAT` separates oversized collider triangles from fine cloth primitives) + expose `maxCellOccupancy` in diagnostics.
3. **Three.js `WebGPUBackend` internal drift**: Because Three.js `0.187.0` does not yet expose a public `getGPUBuffer(attr)`, `gpuBridge.ts` pins and tests against `three@^0.180.0` with runtime feature checks and automatic fallback to async staging if an unknown future Three.js version changes `backend.get`.
4. **300 Hz substep budget on lower-end GPUs**: At 300 Hz × 5 iterations = 25 optimizer calls per 60 FPS frame. On Apple M5 this is comfortably real-time for 2K–10K vertices; on weaker GPUs, users can cleanly configure `fixedDt: 1 / 180` or `1 / 240`, `solverIterations: 4–5`, `precision: 'f16'`, and `maxSubsteps` with documented physical stability tradeoffs.

### Settled Project Decisions

1. **Package name**: `nedo-web-sim`.
2. **Project license**: **Apache-2.0** (`LICENSE` + `NOTICE` attributing `zhojyu/nedo` and Newton's DAT).
3. **Full build scope (delivered & verified)**: Analytic SDF colliders (`plane`, `sphere`, `capsule`, `box`, `cylinder`, static + kinematic), GPU Flat-BVH `trimesh` colliders, full VT/EE spatial hash + separating-plane DAT + Tet-DAT, `NeDORigid` rigid bodies, plain-penalty joints, 6-pair rigid–rigid & rigid–analytic manifolds, two-way rigid↔deformable coupling & attachments, `fp32` + `shader-f16` GNN paths for both solvers, all 3 renderer integrations (bare WebGPU, Three.js WebGPU, Three.js WebGL), full Node + browser WebGPU test suites, Apple M5 benchmarks, and verified npm tarball packaging.
4. **Three.js peer version**: `three >= 0.180.0` (verified on `0.187.0`).
5. **Internal build milestones**: Sections 9's stages serve solely as internal engineering verification gates (commit at each green gate) on the way to the complete delivered library.

---

## 11. Extension: Rigid Bodies, Articulations & Two-Way Coupling (`NeDORigid`, Phases 0–4)

To support dynamic rigid bodies, multi-body stacking, articulated chains/grippers, and two-way rigid–deformable scenes alongside the original deformable optimizer, `nedo-web-sim` includes a complete opt-in `NeDORigid` pipeline ported clean-room from upstream [`newton-physics/newton-neural#8`](https://github.com/newton-physics/newton-neural/pull/8) (`AnkaChan/newton-neural` @ commit `64911417bcb9b3fcd5105087c52ba47da4ac3733`, Apache-2.0).

### 11.1 `.nedw` v2 Self-Describing Weights & Lazy Loading (Phase 0)

- `.nedw` v2 extends the 32-byte v1 header to a **64-byte header** carrying `modelKind` (`deformable-v1`, `rigid`, `deformable-local`), `inputSize`, `width`, `depth`, `vectorSize`, `scaleSize`, `historyWindow`, `scaleResponse` (`original` vs `log_reciprocal`), `initialScale`, `initialRotationalScale`, `scaleCarryRatio`, and IEEE-802.3 CRC32.
- All v1 `.nedw` binaries remain 100% backward-compatible.
- `scripts/convert-newton-checkpoint.py` converts PyTorch checkpoints using only Python stdlib (`zipfile`, `pickletools`, `struct`, `hashlib` — zero `pickle.load` execution) and bundles:
  - `assets/weights/nedo-rigid-pr8.{fp32,fp16}.nedw` (`455,048` params, `input=42, width=192, depth=1, vec=6, scale=2, historyWindow=3, log_reciprocal`).
  - `assets/weights/nedo-deformable-local-pr8.{fp32,fp16}.nedw` (`113,380` params, experimental PR #8 local deformable checkpoint).
- Rigid weights are **lazy-loaded** only when `createWorld({ rigid: true | RigidOptions })` is requested (or via `loadRigidWeights()` from `nedo-web-sim/weights`), selecting `fp16` (889 KiB) when `precision` resolves to `'f16'` and `fp32` (1.78 MiB) otherwise, adding zero download/memory cost to deformable-only apps.

### 11.2 `NeDORigid` Solver, Joints & Two-Way Coupling (Phases 1–2)

- **Neural Optimizer (`NeDORigid`)**:
  - 3-step body-frame history `(grad, unitless_dir)` parallel-transported on every iteration by `relative_rotation(q_cur, q_old)`.
  - Per-articulation (connected component of joints) translation/rotation gradient RMS normalization (`42D` soft-clipped body features) and `world` or `articulation` log-scale pooling with `log_reciprocal` response (`sign(c)·log1p(log1p(|c|))`) and `scaleCarryRatio = 1e8` carry clamping.
  - Supports both **FP32** (`@workgroup_size(192)` transposed coalesced hidden weights) and **`shader-f16`** (`@workgroup_size(192)` K-blocked `vec4<f16>` weights and native `vec4<f16>` FMAs when `precision: 'auto'` / `'f16'`), while keeping physics forces/contacts, parallel-transported history, RMS normalization, LayerNorm stats, GELU/SiLU/residuals, group pooling, `dir2`/`scale2` heads, and `log_scale` strictly in FP32.
  - For typical scenes (`numBodies <= 64`, `numObjects <= 64`, `numGroups <= 64`), single-workgroup fused kernels (`rigidNnPreSingleWg.wgsl` and `rigidApplyCommitSingleWg.wgsl`) collapse the 3 pre-network dispatches and 2 post-network apply/commit dispatches into 1 dispatch each, with automatic fallback to multi-workgroup dispatches for larger scenes.
  - In-place zeroing of `rigidPoolAtomic`, `rigidObjStats`, and `rigidGroupState.w` inside `rigidNnScale` and `rigidCommit` eliminates per-iteration clear dispatches.
- **Plain-Penalty Articulation Joints (Tier 1)**:
  - `fixed`, `ball`, `revolute`, `prismatic`, and `distance` joints with optional PD drives (`driveStiffness`, `driveDamping`, live `setTargetPosition` / `setTargetVelocity` without topology rebuild) and angle/distance limits (`limitLower`, `limitUpper`, `limitStiffness`, `limitDamping`), plus `collideConnected` (default `false`).
  - Matches Newton `SolverNeDO` (`rigid_compliant_alm = False`, zero dual multipliers, zero 6×6 Hessians, zero graph coloring).
- **Compound Primitive Shapes & Analytical Mass/Inertia (`src/core/rigidMass.ts`)**:
  - Supports `sphere`, `box`, and local-Y `capsule` shapes per body, automatically computing total mass, center of mass, and body-frame 3×3 inertia tensor via the parallel-axis theorem when omitted. Inertia inversion tests singularity after removing the tensor scale, so small but well-conditioned bodies retain angular response.
  - Supports exponential `angularDamping`, 16-bit `collisionGroup` / `collisionMask` pair filtering, and `RigidBody.reset(pos?, rot?, linVel?, angVel?)` (clearing pose, velocities, external wrench, and per-body optimizer history). Pose and velocity reads reject removed handles, including after dense slot reuse.
- **Two-Way Rigid ↔ Deformable Coupling & Attachments**:
  - Live rigid `bodyPose` syncs into `shapeWorld` inside the single coupled `GPUComputePassEncoder`.
  - Deformable vertices interact with dynamic rigid shapes via C² cubic contact barrier + C¹ Coulomb friction (`rigidCoupling.wgsl`) with equal-and-opposite reaction forces and torques accumulated onto `bodyForceTorqueAtomic` via CAS `atomicAddF32`, plus anti-tunneling DAT truncation (`rigidDatTruncate.wgsl`).
  - Two-way particle–rigid-body spring-damper attachments (`world.addAttachment()`, `rigidAttachments.wgsl`) couple cloth or soft-body vertices directly to local points on dynamic or kinematic rigid bodies.

### 11.3 Dynamic Rigid–Rigid & Rigid–Analytic Contact Manifolds (Phase 3)

- **Broadphase & Pair Filtering (`rigidContacts.ts`, `rigidBroadphase.wgsl`)**:
  - Executed once per substep immediately after `rigidPredict` + `rigidSyncShapes` inside the shared `GPUComputePassEncoder` (zero CPU–GPU stalls).
  - Filters out same-body compound shape pairs, kinematic–kinematic pairs, disjoint 16-bit `collisionGroup`/`collisionMask` pairs (`(grpA & maskB) !== 0 && (grpB & maskA) !== 0`), and joint-connected pairs with `collideConnected: false` (via static CSR `excludedBodyPairs`).
  - Tests world-space AABBs expanded by `shape.margin + 0.5 * contactDetectionMargin` for all `s0 < s1` rigid shape pairs and all `(non-plane analytic collider, dynamic rigid shape)` pairs (`sphere`, `capsule`, `box`, `cylinder`).
  - Writes indirect narrowphase dispatch dimensions into `rigidIndirectArgs[0..2]` and records any capacity exceedance into sticky `rigidContactMeta[2]` (`pairOverflow`).
- **Exact Narrowphase Manifolds (`rigidNarrowphase.wgsl`, `rigidContacts.ts`)**:
  - Dispatched indirectly via `dispatchWorkgroupsIndirect(rigidIndirectArgs, 0)` (with `pNarrowphase` and `pNarrowphaseFinalize` split into distinct bind groups so `rigidIndirectArgs` is never bound as read-write storage during an indirect dispatch).
  - Covers all 6 dynamic rigid primitive pairs:
    1. `sphere–sphere` (1 pt)
    2. `sphere–capsule` (1 pt)
    3. `sphere–box` (1 pt, outside clamping + inside nearest-face fallback)
    4. `capsule–capsule` (Ericson §5.1.9 segment–segment + parallel 2-pt overlap interval)
    5. `capsule–box` (exact piecewise-quadratic segment–OBB distance over slab breakpoints + Liang–Barsky 2-pt face clipping)
    6. `box–box` (Gregorius/Catto SAT across 6 face + 9 cross-edge axes with face-axis bias + Sutherland–Hodgman reference-face clipping + 4-pt area-maximizing manifold reduction)
  - Plus dynamic rigid shapes against static/kinematic non-plane analytic colliders (`sphere`, `capsule`, `box`, `cylinder` with exact local cylinder SDF + multi-point rim/corner sampling).
  - Packs each contact into a compact 96-byte (`6 × vec4<f32>`) record storing body-local skeleton anchors, surface friction offsets, effective margins (`r + margin`), unit normal `0 → 1`, combined `ke = 0.5*(ke0+ke1)`, `kd = 0.5*(kd0+kd1)`, and `mu = sqrt(mu0*mu1)`. Records any capacity exceedance in sticky `rigidContactMeta[3]` (`contactOverflow`).
- **Force & Torque Evaluation (`rigidContactsEval.wgsl`, `rigidContacts.ts`)**:
  - Dispatched indirectly (`dispatchWorkgroupsIndirect(rigidIndirectArgs, 16)`) every NeDORigid iteration, evaluating exact Newton `body_body_contact` quadratic penalty (`ke * pen`) + approach velocity damping (`-kd * min(0, approach)`) + projected isotropic Coulomb friction (`frictionEps * dt` smooth ramp), using skeleton lever arm `xs - com` for normal torque and surface lever arm `xc - com` for friction torque.
- **Zero Silent Overflow & Automatic Growth**:
  - Non-blocking background overflow copies batched into the `nedo-world-step` command encoder in `world.step()` (zero extra `queue.submit()`) and idempotent `world.readDiagnostics()` expose `activeRigidContacts`, `rigidContactOverflow`, and `rigidContactCapacity`, emit `world.on('contactOverflow', { ..., rigidOverflow, newRigidCapacity })`, clear sticky GPU overflow counters, and grow `candidatePairs` and `rigidContacts` by `2×` (next power of 2 bounded by `maxStorageBufferBindingSize`).

### 11.4 Production Verification & WebGPU Resource Budget (Phase 4)

- **Zero-Stall Readback, Live Topology Migration & Three.js Binding**:
  - `rigidFinalize.wgsl` packs `[pos, quat, linVel, angVel]` per body into `bodyReadback`, copied to a 3-slot non-blocking `MAP_READ` ring after each compute pass (when stepped via `world.step()`, `world.advance()`, or `ThreeSyncGroup.stepAndSync()`) so `body.getPosition()` / `getRotation()` and `createThreeRigidBinding(body, object3D)` stay synchronous and zero-allocation across both `WebGPURenderer` and `WebGLRenderer`.
  - Runtime rigid topology rebuilds (`addRigidBody`, `removeRigidBody`, `addJoint`, `joint.setEnabled`, `addAttachment`, `attachment.*`, or coupled deformable add/remove) perform GPU-to-GPU `copyBufferToBuffer` migration of surviving bodies' live poses, velocities, readback state, and 3-step parallel-transported history (`histRot`/`histData`) before retiring old buffers, preventing silent t=0 teleports on both WebGPU and `cpu-ref`.
  - Removing the last deformable body tears down deformable GPU/CPU topology cleanly (`GpuSolverBackend.clearTopology()`, `cpuState = null`) while seamlessly switching surviving rigid bodies to `standaloneColliders`.
- **Kinematic Substep Interpolation, Bulk AnimDrive Springs & Safe Buffer Retirement**:
  - When `kinematicInterpolation: true`, `World` interpolates analytic/trimesh colliders (including `plane.setTransform` normal rotation and hemisphere-aligned quaternion slerp), pinned vertex targets (2-bit deduplicated `pinMovedMark` preventing duplicate patches or overflow), and spring/grab targets (`SpringHandle.setTarget`, `GrabHandle.setTarget`, bulk zero-alloc `World.setSpringTargets()`) continuously across arbitrary `step(N)` spans (including `N > 16` chunk boundaries). Every kinematic mutator accepts `KinematicTransformOptions` (`{ teleport?: boolean }`) for instantaneous resets/cuts, and `body.reset()` atomically resets `pinTargets`/`prevPinTargets`. Deformable reset validates both optional packed snapshots (exact length and finite values) before changing any body state.
  - Mid-encoder dynamic buffer growth (`uploadArena`, `analyticColliders`, `standaloneColliders`, `springsBuf`, `stitchesBuf`, `vertexPatchOps`) uses a 2-encoder generation retirement ring (`encodeRetiredCurr`/`encodeRetiredPrev`) flushed strictly after `queue.submit()` in `schedulePostSubmitTasks()` (or across 2 subsequent encoders in bare `encodeStep()` loops) so no buffer referenced by an open `GPUCommandEncoder` is ever destroyed prematurely.
- **WebGPU Resource Budget**:
  - All `src/core/gpu/shaders/rigid*.wgsl` compute stages stay strictly within WebGPU's baseline `<= 8` storage buffers per stage and execute inside one shared `GPUComputePassEncoder` alongside deformable steps (using command-order uniform staging and deferred retirement for dynamic buffer growth).
- **Verification Coverage**:
  - Node unit suite (`tests/unit/rigid-{parity,world-cpu,contacts}.test.ts`): f64 central finite-difference checks on contact energy/force/torque (`< 1e-5`) and Newton's 3rd law, all 6 primitive pairs (flat, edge–edge, parallel, deep interior), pair filtering, analytic cylinder, 5-box stack (`nedo_box_stack`), and `RigidBody.reset()`.
  - Browser WebGPU suite (`tests/browser/webgpu-rigid.spec.ts` + `demos.spec.ts`): step-1 (`< 1e-5`) & 10-step CPU↔WebGPU parity across all 6 primitive pairs, `f16` vs `fp32` NeDORigid parity on articulated chains & stacks, upstream 5-box stack & mixed primitive pile, non-plane analytic colliders & kinematic pushing, GPU pair filtering, GPU overflow + `2×` growth + event, coupled rigid–rigid + soft body, dynamic add/remove mid-sim, `ThreeRigidBinding` on `WebGPURenderer` & `WebGLRenderer`, `device.lost`, and all 3 `Mécanique` showcase studies (including zero cloth self-intersections on Mobile).

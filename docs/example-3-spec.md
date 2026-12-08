# Example 3 Specification Sheet — Rigid Bodies, Articulations & Two-Way Coupling (`NeDORigid`)

**Target Audience:** Downstream visual & frontend engineering agent building Showcase 03 in `nedo-web-sim`.  
**Engine Baseline:** Phases 0–2 (`NeDORigid` + Tier-1 joints + compound primitive shapes + rigid-vs-plane contact + two-way rigid↔deformable contact & DAT + particle–rigid-body attachments + `ThreeRigidBinding`), fully verified on Apple Silicon Chromium WebGPU.  
**Repository Rules:** Strictly follow [`.agents/AGENTS.md`](../.agents/AGENTS.md) — zero third-party unlicensed assets (all geometry, textures, and lighting generated in code), zero fake physics, zero WebGPU validation errors, SI units throughout.

---

## 1. Mission & Division of Responsibilities

Showcases 01 (`examples/atelier/` — garment cloth) and 02 (`examples/gelee/` — volumetric translucent soft matter) establish the gallery's bar: **editorial-grade, sculptural, procedurally authored 3D studies** rendered with Three.js `WebGPURenderer` and sharing a restrained HUD (`examples/shared/hud.css`).

**Showcase 03** proves the new `NeDORigid` dynamics stack (`addRigidBody`, `addJoint`, `addAttachment`, `createThreeRigidBinding`) working **simultaneously** with deformable cloth and tetrahedral soft bodies inside a single WebGPU compute pass.

- **What this spec locks down (MUST honor):**
  1. Exact `nedo-web-sim` API calls, imports, coordinate conventions, and SI units.
  2. Verified physical parameter regimes (`fixedDt`, iterations, joint/contact stiffnesses, drive schedules) and Phase 0–2 engine boundaries.
  3. Quantitative physical invariants, zero-stall loop contract, and Playwright smoke-test hooks.
- **What is open to creative direction (design freely and ambitiously):**
  1. Aesthetic identity, studio architecture, lighting, camera framing, color palette, and showcase title/slug (e.g., `examples/horologium/`, `examples/pendulum/`, `examples/atelier-mecanique/`, etc.).
  2. High-craft procedural Three.js `Group` meshes attached to each `RigidBody` via `createThreeRigidBinding` (chamfered machined housings, brass knuckles, knurled grip pads, ceramic tiles, bearings, countersunk pins, studio plinths, procedural PBR canvas/normal/roughness maps) — **do not** render raw untextured `BoxGeometry` / `SphereGeometry` primitives!
  3. High-resolution visual skins driven by `computeBarycentricEmbedding` + `createThreeBinding(..., { embedding, syncNormals: true })` for volumetric soft objects (so a 4×4×4 or 6×3×6 simulation tet cage drives a smooth, rounded, studio-lit physical object!).

---

## 2. Phase 0–2 Capabilities & Hard Engine Boundaries

### 2.1 Supported & GPU-Verified in Phases 0–2

| Capability | API / Mechanism | Verified Status |
| --- | --- | --- |
| Dynamic & kinematic rigid bodies | `world.addRigidBody(desc)`, `world.removeRigidBody(body)` | Verified CPU + WebGPU |
| Compound primitive shapes | `shapes: [{ type: 'sphere' \| 'box' \| 'capsule', ... }]` with analytical parallel-axis mass/COM/inertia | Verified CPU + WebGPU |
| Tier-1 plain-penalty joints | `world.addJoint({ type: 'fixed' \| 'ball' \| 'revolute' \| 'prismatic' \| 'distance', ... })` | Verified FD + parity + WebGPU |
| Live PD drives & DOF limits | `driveStiffness`, `driveDamping`, `limitLower`, `limitUpper`, live `joint.setTargetPosition(q)` / `setTargetVelocity(qd)` (zero topology rebuild) | Verified WebGPU |
| Dynamic rigid vs. plane contact | `world.addCollider({ type: 'plane', normal, offset, friction })` | Verified CPU + WebGPU |
| Two-way rigid ↔ deformable contact | Soft tet bodies & cloth collide with dynamic rigid shapes (equal-and-opposite force/torque + Coulomb friction + anti-tunneling DAT) | Verified CPU + WebGPU |
| Two-way particle ↔ rigid attachments | `world.addAttachment({ body, deformable, vertexIndex, localPoint, stiffness, damping })` | Verified CPU + WebGPU |
| Zero-stall Three.js rigid sync | `createThreeRigidBinding(rigidBody, object3D)` (`update()` is synchronous, zero-alloc, reads 3-slot GPU ring) | Verified WebGPU + WebGL |
| Mixed precision | `precision: 'auto'` runs deformable GNN in `f16` (when `shader-f16` is present) while keeping `NeDORigid` strictly in FP32 | Verified WebGPU |

### 2.2 Explicit Phase 0–2 Limitations (Phase 3 Deferred — Design Around These!)

1. **No dynamic rigid–rigid contact manifolds yet (Phase 3):**
   - Two `RigidBody` instances do **not** collide with each other directly (no box–box stacking, no rigid links bouncing off other rigid links).
   - **Required design strategy:**
     - Use **joint limits (`limitLower`, `limitUpper`)** and **bounded PD drive targets** so articulated fingers/links never self-intersect (e.g., gripper jaws close onto the deformable object and stop before touching each other).
     - Keep independent articulated assemblies spatially separated, or have them interact **through deformable bodies** (soft cushions, draped cloth, suspended ribbons).
2. **Rigid bodies collide ONLY with `plane` colliders (not `box` / `sphere` / `cylinder` / `trimesh` colliders):**
   - Deformable bodies collide with all collider types (`plane`, `sphere`, `capsule`, `box`, `cylinder`, `trimesh`), while dynamic rigid shapes collide with `plane` colliders and deformable vertices.
   - **Required design strategy:** Align the top surface of your visual workbench / studio pedestal / marble plinth with a static `plane` collider (e.g., `normal: [0, 1, 0], offset: 0` for the tabletop surface at `y = 0`).

### 2.3 Critical Geometry & API Gotchas (Battle-Tested)

1. **Capsule shape axis is LOCAL Y (`+Y / -Y`):**
   - `{ type: 'capsule', radius, halfHeight }` spans `y ∈ [-(halfHeight + radius), +(halfHeight + radius)]` in shape-local space (matching Three.js `CapsuleGeometry`!).
   - To orient a capsule horizontally along local `+X`, set `localRotation: [0, 0, -Math.SQRT1_2, Math.SQRT1_2]` (-90° around Z).
2. **`createClothGrid` option keys:**
   - Exact signature: `createClothGrid({ width, height, segmentsX, segmentsY, center, orientation, rotationY })` (NOT `cols`/`rows`/`origin`).
   - Returns `{ positions, triangles, uvs, vertexCount, triangleCount }` (note: `triangles`, not `indices`).
3. **Place `addAttachment()` `localPoint` OUTSIDE the rigid shape's SDF:**
   - If a deformable vertex is attached to a rigid body that has collision `shapes`, placing `localPoint` inside the solid box/sphere causes the rigid–deformable SDF barrier to push the vertex outward against the attachment spring!
   - **Rule:** Offset `localPoint` onto or slightly outside the rigid shape surface by at least `shapeSurface + bodyContactRadius` (e.g., for a box with `halfExtents: [0.1, 0.02, 0.02]` and `bodyContactRadius: 0.005`, attach a hanging cloth top edge at `localPoint: [x, -0.025, 0]` and place the initial cloth vertices at that exact world position).
4. **Quaternion convention:**
   - `[x, y, z, w]` everywhere (`QuatTuple`), identical to `THREE.Quaternion`.
5. **Do not call `await` readbacks in the per-frame render loop:**
   - Use `world.advance(frameDt)` → `rigidBinding.update()` + `deformableBinding.update()` → `renderer.render(scene, camera)`.
   - Only call `await world.readDiagnostics()` or `await rigidBody.readState()` on slow HUD telemetry polls (e.g., every 500 ms) or Playwright debug hooks.

---

## 3. Exact Verified Public API Reference

### 3.1 Imports (matching `examples/atelier/` and `examples/gelee/`)

```ts
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  createWorld,
  createClothGrid,
  createTetBox,
  createTetSphere,
  computeBarycentricEmbedding,
  ClothPresets,
  SoftBodyPresets,
  type World,
  type SoftBody,
  type ClothBody,
  type RigidBody,
  type RigidBodyDescriptor,
  type RigidShapeDescriptor,
  type JointDescriptor,
  type JointHandle,
  type AttachmentDescriptor,
  type AttachmentHandle,
  type Vec3Tuple,
  type QuatTuple,
} from '../../src/index.ts';
import {
  createThreeBinding,
  createThreeRigidBinding,
  getWebGPUDevice,
  type ThreeBinding,
  type ThreeRigidBinding,
} from '../../src/three/index.ts';
```

### 3.2 Enabling `NeDORigid` in `createWorld()`

```ts
const renderer = new THREE.WebGPURenderer({ antialias: true });
await renderer.init();

const world = await createWorld({
  device: getWebGPUDevice(renderer), // Shares Three.js GPUDevice (zero-copy deformable sync)
  precision: 'auto',                 // f16 for deformable when available; NeDORigid always FP32
  gravity: [0, -9.81, 0],
  fixedDt: 1 / 300,                  // 1/300 s for coupled grasp/cushion; 1/240 s also works for rigid-only
  maxSubsteps: 5,                    // Smooth 60 FPS budget (5 * 1/300 = 16.67 ms)
  overloadPolicy: 'drop',
  solverIterations: 8,               // Deformable iterations/substep
  initialization: 'adaptive',
  preloadPipelines: ['rigid', 'tet', 'cloth', 'skinning'], // Pre-compile async during init
  contact: {
    dat: true,
    selfContact: false,              // Enable true only if cloth-on-cloth self-fold is needed
    bodyContactRadius: 0.004,        // 4 mm coupling margin
    bodyContactStiffness: 1e4,       // Two-way rigid <-> deformable contact stiffness
  },
  rigid: {
    iterations: 10,                  // Matches PR #8 NeDORigid training & verification
    scaleBy: 'world',                // Default; matches packaged nedo-rigid-pr8 weights
    historyAtStepStart: 'carry',     // Default; matches packaged weights
    contactStiffness: 1e4,           // Rigid-vs-plane contact stiffness (1e4–3e4 N/m)
    contactDamping: 0,
    contactMargin: 0.0025,
  },
});
```

### 3.3 Core Rigid, Joint, Attachment & Binding Methods

```ts
// 1. Add a rigid body (mass/COM/inertia auto-computed from `density` & `shapes` when omitted)
const body: RigidBody = world.addRigidBody({
  position: [0, 0.30, 0],
  rotation: [0, 0, 0, 1],
  mass: 0.8,           // Optional; omit to compute from density (default 1000 kg/m³)
  density: 1000,       // Used when mass is omitted
  angularDamping: 0,   // Optional 1/s
  kinematic: false,
  shapes: [
    { type: 'box', halfExtents: [0.05, 0.04, 0.05], friction: 0.6 },
    // Or: { type: 'sphere', radius: 0.05, localPosition: [0, 0, 0], friction: 0.6 }
    // Or: { type: 'capsule', radius: 0.03, halfHeight: 0.07, localRotation: [0, 0, -Math.SQRT1_2, Math.SQRT1_2] }
  ],
  label: 'jaw-left',
});

// 2. Bind any Three.js Object3D / Group to the RigidBody (zero per-frame alloc)
const rigidBinding: ThreeRigidBinding = createThreeRigidBinding(body, visualGroup);

// 3. Add a joint ('fixed' | 'ball' | 'revolute' | 'prismatic' | 'distance')
const joint: JointHandle = world.addJoint({
  type: 'prismatic',
  parent: null,                 // null = world frame, or another RigidBody
  child: body,
  axis: [0, 1, 0],              // Unit local axis in parent joint frame
  parentAnchor: [0, 0.30, 0],   // Anchor in parent (or world) local coordinates
  childAnchor: [0, 0, 0],       // Anchor in child local coordinates
  linearStiffness: 1e5,         // Default 1e5 N/m
  angularStiffness: 1e5,        // Default 1e5 N·m/rad
  limitLower: -0.30,            // Optional (rad or m)
  limitUpper: 0.50,
  driveStiffness: 4000,         // PD proportional gain (N/m or N·m/rad)
  driveDamping: 40,             // PD derivative gain (N·s/m or N·m·s/rad)
});

// Live per-frame actuation (ZERO topology rebuild, writes 16 B uniform slice):
joint.setTargetPosition(targetQ);
joint.setTargetVelocity(targetQd);

// 4. Attach a deformable vertex to a local point on a RigidBody (two-way force & torque)
const att: AttachmentHandle = world.addAttachment({
  body,
  deformable: clothOrSoftBody,
  vertexIndex: 0,
  localPoint: [-0.08, -0.025, 0], // MUST lie outside body's collision shape!
  stiffness: 1e4,
  damping: 5,
});

// 5. Frame loop (zero heap allocations)
function onFrame(frameDt: number) {
  updateActuators(world.simTime); // joint.setTargetPosition(...)
  world.advance(Math.min(frameDt, 0.05));
  for (const b of rigidBindings) b.update();
  for (const b of deformableBindings) b.update();
  renderer.render(scene, camera);
}

// 6. Clean scene reset / study switch
// Dispose bindings, attachments, joints, removeRigidBody, removeBody — or dispose & rebuild world cleanly.
```

---

## 4. Recommended Showcase Architecture (3 Verified Curated Studies)

Design Example 3 as a cohesive **single studio environment** with a subtle study switcher in the HUD (3 curated studies sharing the same architectural studio plinth, lighting rig, and camera choreography), where **Study 1** is the flagship default on load. All numerical parameters below have been **measured and verified** in `tests/browser/webgpu-rigid.spec.ts`.

### Study 1 (Default Flagship): Precision Soft-Grasp Manipulator (`grasp`)
**Showcases:** 3-DOF PD-driven prismatic articulation + two-way rigid↔soft-body squeezing, friction lifting & elastic compression + barycentric high-res visual skinning + optional attached cloth detail.

- **Verified Physics Configuration:**
  - `fixedDt: 1 / 300`, `solverIterations: 8`, `rigid.iterations: 10`
  - `contact: { dat: true, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 1e4 }`
  - `rigid: { iterations: 10, contactStiffness: 1e4 }`
  - Ground tabletop plane: `{ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 }`
  - **Soft Artifact (volumetric tet cage + high-res embedded visual mesh):**
    - Simulation cage: `createTetBox({ size: [0.10, 0.10, 0.10], cells: [4, 4, 4], center: [0, 0.054, 0] })` (or rounded/sculpted visual mesh embedded into this cage via `computeBarycentricEmbedding(visualPos, cage.positions, cage.tetrahedra)` so it renders as a chamfered translucent elastomer cube / botanical block / sculpted jelly specimen!).
    - Material: `{ density: 300, youngModulus: 1.5e5, poissonRatio: 0.3, friction: 1.0, lameShift: false, strainDamping: 0.002 }`.
    - *(Optional HUD Firmness slider: safe verified range `youngModulus ∈ [8e4, 2.5e5] Pa`.)*
  - **Articulated 3-DOF Gantry Gripper:**
    - `palm`: `position: [0, 0.30, 0]`, `shapes: [{ type: 'box', halfExtents: [0.13, 0.015, 0.03], friction: 0.6 }]`.
    - `lift` joint (`prismatic`, `parent: null`, `child: palm`): `axis: [0, 1, 0]`, `parentAnchor: [0, 0.30, 0]`, `childAnchor: [0, 0, 0]`, `driveStiffness: 4000`, `driveDamping: 40`, `limitLower: -0.30`, `limitUpper: 0.50`.
    - `leftFinger`: `position: [-0.10, 0.20, 0]`, `shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }]`.
    - `rightFinger`: `position: [0.10, 0.20, 0]`, `shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }]`.
    - `jLeft` (`prismatic`, `parent: palm`, `child: leftFinger`): `axis: [1, 0, 0]`, `parentAnchor: [-0.10, -0.10, 0]`, `childAnchor: [0, 0, 0]`, `driveStiffness: 3000`, `driveDamping: 30`, `limitLower: -0.09`, `limitUpper: 0.09`.
    - `jRight` (`prismatic`, `parent: palm`, `child: rightFinger`): `axis: [1, 0, 0]`, `parentAnchor: [0.10, -0.10, 0]`, `childAnchor: [0, 0, 0]`, `driveStiffness: 3000`, `driveDamping: 30`, `limitLower: -0.09`, `limitUpper: 0.09`.
  - **Verified Pick-Lift-Hold-Release Choreography Loop** (period ~`5.5 s`, smooth cosine/ramp easing):
    - `0.0 – 0.8 s`: Descend (`lift = -0.135 * ease(t / 0.8)`).
    - `0.9 – 1.6 s`: Close jaws (`close = 0.044 * ease((t - 0.9) / 0.7)`; `jLeft = +close`, `jRight = -close`).
    - `1.8 – 3.1 s`: Lift cleanly (`lift = -0.135 + 0.22 * ease((t - 1.8) / 1.3)` → target `+0.085 m`).
    - `3.1 – 4.0 s`: Hold suspended (visually showcases elastic sag under gravity + friction grip!).
    - `4.0 – 4.6 s`: Release jaws (`close → 0`) so soft specimen drops cleanly onto the tabletop and rebounds!
    - `4.6 – 5.5 s`: Return carriage to rest (`lift → 0`), repeat (or pause choreography whenever user drags manual **Lift** / **Grip** sliders!).
  - **Expected Physics Outcome:** Soft cube compresses visibly under jaw pinch, lifts `> 0.08 m` (up to `~0.18 m`) cleanly with **0 inverted tets** and **0 NaNs**, then drops and settles cleanly back on `y = 0`.

### Study 2: Articulated Kinetic Pendulum & Silk Pennants (`mobile`)
**Showcases:** Multi-link alternating-axis `revolute` articulation + two-way `addAttachment()` cloth ribbons trailing off swinging rigid links + live impulse / motor actuation.

- **Verified Physics Configuration:**
  - `fixedDt: 1 / 240` (or `1 / 300`), `solverIterations: 8`, `rigid.iterations: 10`
  - `contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 2e4 }`
  - Ground plane at `y = 0`.
  - **6-Link Articulated Arm (`nedo_rigid_chain`):**
    - `hx = 0.10`, `hy = 0.025`, `hz = 0.025`, root anchor at `[0, 1.45, 0]` (or `[0, 1.60, 0]` scaled cleanly to studio frame).
    - Links `i = 0..5`: `position: [hx + 2 * hx * i, rootY, 0]`, `shapes: [{ type: 'box', halfExtents: [hx, hy, hy] }]`, `density: 1000`.
    - Alternating `revolute` joints: `axis: i % 2 === 0 ? [0, 0, 1] : [0, Math.SQRT1_2, Math.SQRT1_2]`, `parentAnchor: i === 0 ? [0, rootY, 0] : [hx, 0, 0]`, `childAnchor: [-hx, 0, 0]`, `linearStiffness: 1e5`, `angularStiffness: 1e5`.
    - *(Optional: give joint 0 a gentle periodic drive or interactive "Impulse" button via `links[5].applyForce(...)` / `setVelocity(...)` to re-excite the pendulum on demand.)*
  - **Attached Silk Ribbons (Two-Way `addAttachment`):**
    - Attach 1–2 slender silk ribbons (`ClothPresets.silk`, e.g., `createClothGrid({ width: 0.14, height: 0.28, segmentsX: 4, segmentsY: 8, center: [linkX, rootY - hy - 0.006 - 0.14, 0], orientation: 'xy' })`) to the bottom face of links (e.g., link 2 and link 5).
    - Attach top-row vertices (`vertexIndex: 0` through `4`) with `localPoint: [localX, -(hy + 0.006), 0]` (**strictly outside** the box `hy = 0.025` + `bodyContactRadius = 0.005`!), `stiffness: 1e4`, `damping: 5`.
  - **Expected Physics Outcome:** Links whip in 3D chaotic double-pendulum arcs with measured joint anchor gap `< 5 mm` (typically `~0.06 mm`), silk ribbons stream smoothly behind the swinging brass arms with attachment error `< 15 mm`, and the ribbons exert real aerodynamic/inertial drag back onto the rigid links.

### Study 3: Articulated Capsule Chain & Soft Cushion Drop (`cushion`)
**Showcases:** Dynamic `ball`-jointed capsule chain landing on the studio tabletop (`nedo_chain_on_ground`) **paired side-by-side** (spatially separated so no rigid–rigid contact is needed!) with a weighted sculpted rigid block/sphere landing onto a soft volumetric cushion (`nedo_box_on_soft`) or perimeter-pinned denim trampoline!

- **Verified Physics Configuration:**
  - `fixedDt: 1 / 300`, `solverIterations: 8`, `rigid.iterations: 10`, `rigid.contactStiffness: 2e4`
  - Ground plane at `y = 0`, `friction: 0.6`.
  - **Left Side (`x ≈ -0.35 m`): Soft Elastomer Cushion + Weighted Rigid Artifact (`nedo_box_on_soft`):**
    - Cushion: `createTetBox({ size: [0.22, 0.08, 0.22], cells: [6, 3, 6], center: [-0.35, 0.044, 0] })` (embedded into a pillowy high-res visual cushion mesh!), `material: { density: 400, youngModulus: 5e4, poissonRatio: 0.3, friction: 0.6, lameShift: false, strainDamping: 0.002 }`.
    - Weighted artifact: `position: [-0.34, 0.22, -0.01]`, `mass: 0.8`, `shapes: [{ type: 'box', halfExtents: [0.05, 0.04, 0.05], friction: 0.6 }]`.
    - **Expected:** Artifact indents the cushion smoothly, rebounds gently, and settles at `y ∈ [0.085, 0.145]` with 0 inverted tets.
  - **Right Side (`x ≈ +0.35 m`): 6-Capsule Ball-Joint Chain (`nedo_chain_on_ground`):**
    - `radius = 0.03`, `halfHeight = 0.07`, `reach = 0.10`, `capLocalRot = [0, 0, -Math.SQRT1_2, Math.SQRT1_2]` (rotates Y-capsule to X-axis).
    - 6 alternating-pitch (`±0.45 rad`) capsules linked end-to-end by `ball` joints (`parentAnchor: [reach, 0, 0]`, `childAnchor: [-reach, 0, 0]`) starting at `y = 0.34 m`, offset horizontally around `x = +0.35 m` (at least `0.35 m` clear of the cushion!).
    - **Expected:** Chain cascades onto the tabletop plane, folds organically across its 5 ball joints, and settles cleanly at `y ∈ [0.025, 0.12]` with `< 5 mm` joint anchor gap.

---

## 5. Visual Craft, Studio Integration & UX Requirements

Match the polish of `examples/atelier/` and `examples/gelee/`:

1. **All procedural, zero external asset dependencies:**
   - Synthesize procedural canvas textures (brushed anodized aluminum / satin brass / honed travertine or slate plinth / micro-woven silk / frosted elastomer roughness & bump maps) and a procedural studio environment PMREM lightroom (`RoomEnvironment` or custom studio lightboxes like `atelier/studio.ts` and `gelee`).
   - Author compound visual Three.js `Group` meshes per rigid body (machined clevis brackets, hinge pins, beveled chamfered arms, rubberized textured jaw inserts, gantry rails/columns fixed to the studio plinth) whose origins and orientations match each `RigidBody`'s local frame and shape dimensions exactly so contact surfaces line up visually to the millimeter!
2. **Shared HUD (`../shared/hud.css`):**
   - Collapsible `<details id="panel" open>` with `← Gallery` link (`href="/"`), Study switcher (`Grasp`, `Mobile`, `Cushion`), interactive controls per study (e.g., Auto/Manual choreography toggle, Lift & Grip sliders, Impulse/Drop button, Firmness slider, Reset, Pause), and `<div id="stats">— fps</div>`.
3. **Gallery Integration (when Example 3 is implemented):**
   - Place files in `examples/<slug>/index.html`, `examples/<slug>/main.ts`, and modular helpers.
   - Add Showcase `03` card to root `index.html` (update `.features` grid to 3 columns on wide viewports and `Showcases <span>03</span>`).
   - Expose a clean debug hook on `window.__<slug>` (mirroring `__atelier` and `__gelee`) returning:
     - `ready: boolean`
     - `study: string`, `setStudy(name: string): Promise<void>`
     - `simTime(): number`
     - `rigidStats(): { rigidBodyCount: number; jointCount: number }`
     - `diagnostics(): Promise<WorldDiagnostics>`
     - `bindingModes(): string[]`
   - Add Showcase 03 smoke test assertions to `tests/browser/demos.spec.ts` checking all 3 studies load and run cleanly with zero console/page/WebGPU errors, `nanDetected === false`, and `invertedTetCount === 0`.

---

## 6. Verification Checklist for the Downstream Agent

Before marking Example 3 complete, the downstream agent MUST verify:

1. `npm run typecheck` — **0 TypeScript errors**.
2. `npm run test:browser` — all existing specs + new Showcase 03 check in `tests/browser/demos.spec.ts` **pass** with zero console/page/WebGPU `uncapturederror` messages.
3. Visual inspection of live rendered frames across all 3 studies (e.g., via Playwright screenshots):
   - No visual penetration between rigid jaws and soft object, or between capsules and tabletop plane (`y = 0`).
   - Visual rigid geometry matches physics `shapes` dimensions accurately (no floating or buried contact gaps).
   - Attached silk ribbons connect cleanly to link undersides without SDF fighting.
   - Smooth real-time frame rate (`>= 50–60 FPS` on Apple Silicon WebGPU) with zero per-frame stalls.

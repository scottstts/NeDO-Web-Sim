# `nedo-web-sim` Downstream Integration Guide

> **Who this guide is for:** Application developers and AI coding agents integrating `nedo-web-sim` into real Three.js (`WebGPURenderer` / `WebGLRenderer`) or bare WebGPU applications.
> This guide is bundled directly inside the npm package (`node_modules/nedo-web-sim/GUIDE.md`) alongside a compact agent index (`llms.txt`) and full TypeScript declarations (`dist/**/*.d.ts`).

---

## 1. Pick Your Recipe (Task → Configuration)

Start from the row that matches your scene — avoid mixing settings across rows (especially `refreshMode: 'substep'` on cloth!).

| Your Scene | `fixedDt` | `solverIterations` | Key `createWorld()` / Body Settings | Renderer Sync |
| --- | :---: | :---: | --- | --- |
| **Static cloth drape / curtains / flags** | `1 / 300` | `5` | `precision: 'auto'`, `contact: { refreshMode: 'dat-exact' }`, `weldSurfaceMesh()` + `renderToSim` | `createThreeBinding` |
| **Animated character / avatar clothing** | `1 / 180` | `4–5` | `kinematicInterpolation: true`, `contact: { refreshMode: 'dat-exact', analyticSurfaceContact: true, bodyContactRadius: 0.008–0.01, queryRadius: 0.014, restExclusionRadius: 0.016 }`, `~2,000–2,500` sim verts, `preloadPipelines: ['cloth', 'selfContact', 'skinning', 'analyticSurface']` | `createThreeSyncGroup` (1 submit/frame) |
| **Volumetric soft body + high-res visual mesh** | `1 / 300` | `5` | `contact: { refreshMode: 'substep', tetInversionGuard: true }`, `selfContact: false` on convex solids, `computeBarycentricEmbedding()` | `createThreeBinding({ embedding, normalMode: 'recompute' \| 'cofactor' })` |
| **Articulated rigid bodies + two-way cloth/soft coupling** | `1 / 240` | `6` (`rigid.iterations: 10`) | `rigid: { iterations: 10, contactStiffness: 2e4 }`, `preloadPipelines: ['rigid', 'cloth', 'selfContact', 'skinning']` | `createThreeRigidBinding` + `createThreeBinding` |
| **Many pooled bodies (10–40+)** | `1 / 240` | `5` | **One** shared `World`, pre-allocate with `enabled: false`, live `body.setEnabled(true)` + `body.reset()`, `sleeping: { enabled: true }` | `createThreeSyncGroup({ autoUpdateBounds: true })` |
| **Three.js `WebGLRenderer`** | `1 / 300` | `5` | Omit `device` in `createWorld()` (creates internal headless WebGPU device); automatic `'webgl-async-ring'` mode (1-frame async latency) | `createThreeBinding` |

---

## 2. Exact API Contracts That Commonly Trip Downstream Users

### 2.1 `collider.setTransform(position, rotation, options?)` — Per-Type Semantics

Every analytic collider tracks its previous and current pose (`T_prev → T_next`) for swept DAT anti-tunneling and sliding friction. Pass `{ teleport: true }` (`KinematicTransformOptions`) on resets, scene cuts, or spawn jumps so the collider snaps cleanly without generating a giant swept velocity or interpolating across the jump! **Pass the exact frame expected for each primitive type:**

| Collider `type` | `position` argument | `rotation` argument (`[x, y, z, w]`) | Common Mistake |
| --- | --- | --- | --- |
| **`capsule`** | **World midpoint** `0.5 * (aNow + bNow)` | **Delta quaternion from bind pose:** `qDelta = qNow * qBindInv` (or shortest-arc `setFromUnitVectors(restDir, curDir)`) | Passing endpoint `a` or raw `bone.getWorldQuaternion()` — tilts the capsule into the wrong orientation! |
| **`sphere`** | **World center** | Omit (`undefined`) | — |
| **`box`** | **World center** | **World orientation quaternion** | — |
| **`cylinder`** | **World center** | **World orientation quaternion** (local axis is `+Y`) | — |
| **`plane`** | Any point on the plane (world) | Delta quaternion rotating the initial `normal` (supports smooth slerp under `kinematicInterpolation`) | — |
| **`trimesh`** | World translation | World orientation quaternion (or call `updateMeshPositions(pos)` for deforming meshes) | — |

#### Copy-Pasteable Three.js Bone-to-Capsule Helper

Create capsules in bind pose from `(aBind, bBind, radius)`, record the bind direction, and compute `midpoint` + shortest-arc `deltaQuat` every frame:

```ts
import * as THREE from 'three';
import type { Collider, World } from 'nedo-web-sim';

interface BoneCapsuleHandle {
  collider: Collider;
  update(): void;
}

const _a = new THREE.Vector3();
const _b = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _qDelta = new THREE.Quaternion();

export function bindBoneCapsule(
  world: World,
  parentBone: THREE.Bone,
  childBone: THREE.Bone,
  radius: number,
  options?: { friction?: number; collisionGroup?: number; collisionMask?: number; label?: string },
): BoneCapsuleHandle {
  parentBone.updateWorldMatrix(true, false);
  childBone.updateWorldMatrix(true, false);
  const aBind = new THREE.Vector3().setFromMatrixPosition(parentBone.matrixWorld);
  const bBind = new THREE.Vector3().setFromMatrixPosition(childBone.matrixWorld);
  const restDir = bBind.clone().sub(aBind).normalize();

  const collider = world.addCollider({
    type: 'capsule',
    a: [aBind.x, aBind.y, aBind.z],
    b: [bBind.x, bBind.y, bBind.z],
    radius,
    friction: options?.friction ?? 0.25,
    collisionGroup: options?.collisionGroup,
    collisionMask: options?.collisionMask,
    label: options?.label,
  });

  return {
    collider,
    update() {
      _a.setFromMatrixPosition(parentBone.matrixWorld);
      _b.setFromMatrixPosition(childBone.matrixWorld);
      _mid.addVectors(_a, _b).multiplyScalar(0.5);
      _dir.subVectors(_b, _a);
      if (_dir.lengthSq() > 1e-10) {
        _dir.normalize();
        _qDelta.setFromUnitVectors(restDir, _dir);
      } else {
        _qDelta.identity();
      }
      collider.setTransform([_mid.x, _mid.y, _mid.z], [_qDelta.x, _qDelta.y, _qDelta.z, _qDelta.w]);
    },
  };
}
```

> **Note on fixed capsule length:** A capsule's `halfLength` is fixed to `0.5 * |bBind - aBind|` at creation time. If you drive a capsule from two non-rigidly-connected bones whose separation changes, anchor `a` and `b` to a single bone's local offset (or keep them on a parent→child bone pair).

---

### 2.2 `kinematicInterpolation: true` + `createThreeSyncGroup` (1 GPU Submit per Frame)

When an animated character or moving rig updates at render rate (`60 Hz`) while physics runs at `240–300 Hz` (`4–5` substeps/frame):

- **DO:** Pass `kinematicInterpolation: true` to `createWorld()`, pose your colliders, `body.setPinTargets()`, and `world.setSpringTargets()` **once per render frame**, and call `syncGroup.advanceAndSync(dt)` (or `syncGroup.stepAndSync(substeps)`). `nedo-web-sim` linearly interpolates collider positions, pin targets, and spring/grab targets, hemisphere-slerps collider rotations across all substeps, and encodes physics + GPU skinning + Three.js vertex/normal copies into **1 `GPUCommandEncoder` and 1 `queue.submit()`**.
- **DO (on resets & teleports):** Pass `{ teleport: true }` (`KinematicTransformOptions`) to `collider.setTransform()`, `body.pinVertex()` / `body.setPinTargets()`, `spring.setTarget()` / `grab.setTarget()`, and `world.setSpringTargets()` whenever snapping a rig back to rest/T-pose or cutting between poses — and note that `body.reset()` atomically resets `pinTargets` and `prevPinTargets` to the new positions so pinned rings never snap back to stale pre-reset coordinates.
- **DON'T:** Write a manual `for (let s = 0; s < 4; s++) { world.step(1); }` loop — that submits 4 separate GPU command buffers per frame and recomputes smooth normals 4× unnecessarily. (If you genuinely need sub-frame skeletal sampling per substep, pass `{ exportRender: false }` to `world.encodeStep(encoder, 1, { exportRender: false })` inside a single caller-owned `GPUCommandEncoder`.)

---

### 2.3 `refreshMode: 'dat-exact'` vs `'substep'`

- **`'dat-exact'` (default — ALWAYS use for cloth and multi-layer fabrics):** Keeps DAT's displacement-sphere budget active and triggers GPU-indirect mid-substep spatial-hash refreshes whenever vertices move far enough to cross into new triangles/edges. Required for penetration-free multi-layer clothing and fast character motion.
- **`'substep'` (explicit optimization — soft bodies only):** Rebuilds the spatial hash once per substep and sets `budgetR = 0`. Great for compact convex soft bodies (`selfContact: false`) and slow scenes, where it reduces dispatch overhead; **do not** enable it on fast multi-layer cloth.

---

### 2.4 `analyticSurfaceContact: true` for Thin Limbs, Bars, Rods, and Pegs

By default (`analyticSurfaceContact: false`), analytic SDF colliders (`sphere`, `capsule`, `box`, `cylinder`) test contact only at mesh vertices (matching the upstream CPU parity oracle). On coarse cloth or tetrahedral meshes (edge length `1.5–4 cm`), thin limbs, fingers, railings, or pegs can poke between vertices.

Set:
```ts
contact: {
  analyticSurfaceContact: true,
},
preloadPipelines: ['cloth', 'selfContact', 'skinning', 'analyticSurface'],
```
- `capsule` and `sphere` evaluate **exact analytic triangle–segment and triangle–point closest-point contact & swept DAT truncation** backed by a 1×/substep GPU indirect `(face, collider)` broadphase pair list (`analyticSurfaceCull.wgsl`, with lossless overflow fallback), conservative AABB + bounding-sphere + plane-slab early-outs, and register-unrolled `closest_tri_segment`.
- `box` and `cylinder` add 4-point face sampling (3 edge midpoints + centroid).
- `plane` is skipped automatically (convexity guarantees vertex optimality).
- Per-body broadphase culling supports up to **126 overlapping analytic colliders per body** on the GPU fast path (falling back safely to a full scan and incrementing `WorldDiagnostics.colliderCullOverflow` if exceeded).

---

### 2.5 Welding UV Seams (`weldSurfaceMesh` + `renderToSim`)

Three.js built-in geometries (`SphereGeometry`, `CylinderGeometry`, `PlaneGeometry` with split seams) and exported GLTF garments duplicate vertices along UV/material seams. Passing unwelded meshes directly to `world.addCloth()` causes the cloth to rip open along UV seams!

Always weld cloth meshes before `addCloth()`:

```ts
import { weldSurfaceMesh, validateClothMesh } from 'nedo-web-sim';

const rawPos = new Float32Array(geom.attributes.position.array);
const rawIdx = new Uint32Array(geom.index!.array);
const welded = weldSurfaceMesh(rawPos, rawIdx, 1e-4);

const report = validateClothMesh(welded.simPositions, welded.simTriangles);
if (!report.valid) throw new Error(report.issues.map((i) => i.message).join('; '));

const cloth = world.addCloth({
  positions: welded.simPositions,
  triangles: welded.simTriangles,
  material: ClothPresets.silk,
});

// Original UV seams & hard normals are preserved on the GPU via renderToSim!
const binding = createThreeBinding({
  renderer,
  world,
  body: cloth,
  mesh,
  renderToSim: welded.renderToSim,
});
```

---

### 2.6 Three.js `WebGPURenderer` Startup Order (Zero First-Frame Stalls)

Three.js `WebGPURenderer` allocates vertex `GPUBuffer`s lazily when a mesh is first compiled/rendered. Follow this exact 5-step sequence:

1. `await renderer.init();`
2. `const world = await createWorld({ device: getWebGPUDevice(renderer), ..., preloadPipelines: [...] });`
3. Build bodies, colliders, Three.js meshes, `createThreeBinding()`, and `createThreeSyncGroup()`. Add meshes to `scene` (for pooled meshes that start hidden, keep `mesh.visible = true` during step 4, then hide them right after!).
4. **Compile pipelines & trigger initial vertex GPUBuffer allocation BEFORE preroll:**
   ```ts
   await renderer.compileAsync(scene, camera);
   renderer.render(scene, camera);
   ```
5. Run any initial drape/preroll (`syncGroup.stepAndSync(...)`), hide pooled meshes if needed, and start `renderer.setAnimationLoop(...)`.

> **Ownership rule:** When you pass `device: getWebGPUDevice(renderer)` to `createWorld()`, Three.js retains device ownership — `world.dispose()` will **never** destroy the shared `GPUDevice`.

---

### 2.7 `solverGroup` Isolation & `collisionGroup` / `collisionMask`

- **`solverGroup`** controls which bodies share NeDO's gradient RMS normalization and `log_scale` step controller:
  - **Default (omit `solverGroup`):** Each deformable body gets its own independent `solverGroup`. This is **recommended** for heterogeneous scenes (cloth + soft bodies) AND multi-layer character garments (e.g., satin skirt in group `0`, sheer cape in group `1`) so a contact impulse on one layer never scales steps on another.
  - **Shared `solverGroup`:** Only set the same integer ID on tightly coupled identical-material sheets (e.g. a 3-layer stack of identical cotton squares).
- **`collisionGroup` / `collisionMask`** (16-bit bitmasks, default `0xffff`): Two bodies, or a body and a collider, collide iff `(a.collisionGroup & b.collisionMask) !== 0 && (b.collisionGroup & a.collisionMask) !== 0`. Use this to keep inner-garment helper colliders from snagging an outer cape, or dispenser funnels from touching a cloth hammock.

---

## 3. Safe SI Parameter Envelopes

All quantities are **SI units** (meters `m`, seconds `s`, kilograms `kg`, Newtons `N`, Pascals `Pa`). The #1 parameter bug in downstream apps is passing Pascals for cloth `triKe` or g/m² for cloth `density`.

### Cloth (`ClothMaterial`)

| Parameter | Units | Safe Real-Time Range | Presets Reference | Watch Out For |
| --- | :---: | :---: | --- | --- |
| `density` | `kg/m²` | `0.08 – 0.55` | silk `0.12`, cotton `0.20`, denim `0.40` | **NOT g/m²** (`120 g/m² = 0.12 kg/m²`) |
| `triKe` | `N/m` | `5 – 50` | silk `8`, cotton `10`, canvas `40` | Thickness-integrated membrane stiffness, **NOT Pa** |
| `triKa` | `N/m` | `10 – 100` | typically `2 × triKe` | Area-preservation stiffness |
| `edgeKe` | `N·m` | `1e-4 – 3e-3` | silk `1e-4`, cotton `3e-4`, canvas `3e-3` | `edgeKe >= 0.1` is 100× too rigid and causes jitter |
| `dampingRate` | `1/s` | `0.1 – 1.0` | silk `0.2`, sheer chiffon `0.6–0.8` | Global viscous air drag (`v *= exp(-r·dt)`) |
| `strainDamping` | `s` | `0.0005 – 0.005` | `0.001 – 0.0025` for character silk | Rotation-invariant Rayleigh damping; calms flutter without slowing swings |
| `friction` / `clothFriction` | — | `0.15 – 0.85` | silk `0.20–0.35`, cotton `0.60` | Lower (`0.18–0.25`) helps skirts glide smoothly over legs |
| `contactRadius` | `m` | `0.002 – 0.012` | `0.002` tabletop, `0.008–0.010` characters | Per-body override for collider barrier thickness |

### Soft Body (`SoftBodyMaterial`)

| Parameter | Units | Safe Real-Time Range | Presets Reference | Watch Out For |
| --- | :---: | :---: | --- | --- |
| `density` | `kg/m³` | `200 – 2000` | foam `250`, jelly `1000`, rubber `1100` | Volumetric mass density |
| `youngModulus` | `Pa` | `10_000 – 500_000` | jelly `30e3`, rubber `100e3`, firmGel `300e3` | Very stiff (`> 1e6 Pa`) may need `solverIterations: 8–10` |
| `poissonRatio` | — | `0.20 – 0.46` | foam `0.25`, rubber `0.40`, jelly `0.44` | Must be strictly in `(-1, 0.499)`; keep `tetInversionGuard: true` |
| `strainDamping` | `s` | `0.0005 – 0.004` | `0.0015` | Damps elastic ringing without air drag |

### Contact & Timestep (`WorldOptions` & `ContactOptions`)

| Parameter | Default | Recommended Envelope | Notes |
| --- | :---: | :---: | --- |
| `fixedDt` | `1 / 300` | `1 / 240 – 1 / 300` | `1 / 240` + `maxSubsteps: 4` hits exact `60 Hz` cadence |
| `solverIterations` | `5` | `5 – 8` | Use `6` for fast character cloth; `8–10` for stiff soft bodies |
| `queryRadius` | `0.01` | `0.01 – 0.02` | Must exceed `clothContactRadius` + expected per-substep displacement |
| `bodyContactRadius` | `0.002` | `0.002` tabletop / `0.008–0.010` avatar | Gives smooth visual clearance over bone capsules |
| `bodyContactStiffness` | `1000` | `500 – 2000` | Deep penetrations (`> 2r`) smoothly saturate to prevent force blowups |
| `restExclusionRadius` | `0` | `0` or `> queryRadius` (`0.016`) | Excludes cloth vertices that already start closer than this in rest pose (e.g., slit corners or tucked collars); keep `restExclusionRadius > queryRadius` to prevent adjacent 2-ring mesh neighbors from inflating VT/EE pair counts |

---

## 4. Animated Character Cloth Checklist

When simulating clothing on a skinned `AnimationMixer` character (as verified in `examples/dancer/`):

1. **Simulate continuous garments as one unified `ClothBody` with graded AnimDrive springs:** Pin only the true structural anchor (e.g. a mock-neck collar) via LBS `setPinTargets()`, and attach per-vertex `world.addSpring({ body, vertexIndex, target, stiffness, maxForce, damping })` across the fitted bodice (`~140 N/m` interior, `~260 N/m` along open halter/armhole borders, `maxForce: 3.5 N`, `damping: 0.25`) whose stiffness smoothly cubic-feathers to `0 N/m` across the waist into the 100% loose skirt. Update all bodice springs in one zero-alloc call via `world.setSpringTargets(bodiceSprings, targets, { teleport })` so they participate in `kinematicInterpolation: true`. When sampling torso skin weights for LBS weight transfer, restrict vertex membership to genuine axial torso vertices (`Hips`/`Spine*`/`Neck` weight `>= 0.5`) while preserving those torso vertices' `Shoulder`/`Arm` pectoral-lat blend (excluding `UpLeg`/`Head`/`ForeArm`/`Hand`) so overhead arm raises track the lateral chest skin cleanly without hip stretching. Keep upper-torso/arm/hand colliders on `LAYER_CAPE` so they protect outer cape layers without pinching hip cloth or prying the shrink-wrapped bodice off the armholes.
2. **Clear colliders away from pinned rings:** Ensure no waist/collar/chest collider overlaps pinned vertices at rest or during bends (maintain at least `bodyContactRadius + 5 mm` clearance). Overlapping pins fight the contact barrier every substep.
3. **Avoid deeply overlapping sibling colliders:** Size thigh/shin/hip capsules anatomically without `> 20 mm` overlap at joints so scissor-closing limbs do not trap cloth inside an inescapable overlap pocket.
4. **Enforce quaternion hemisphere continuity on looping `AnimationClip`s and capsule deltas:** Before playing a looping clip or cross-fading between animations, check `qPrev.dot(qCurr) < 0` across every quaternion track and negate `qCurr` when negative — and hemisphere-align per-frame capsule delta quaternions against their previous frame's quaternion (`dot < 0` negate) so slerp never takes a 350° long-way-around whip!
5. **Run a short smooth preroll from bind T-pose to animation frame 0 (and pass `{ teleport: true }` on reset):** On startup or interactive Reset, pose the rig at T-pose, call `body.reset(restPos)`, snap colliders/pins/springs with `{ teleport: true }`, then blend skeleton bones from bind pose to start pose over `~80–120` substeps (batched via `syncGroup.stepAndSync(4)` with `kinematicInterpolation: true`) so the garment settles naturally before frame 1.
6. **Never ignore high-speed loop transitions:** If your clip has a jump between `t = duration` and `t = 0`, smoothly blend the last `0.5–0.6 s` of each track against its own `trackEnd` back to frame `0` (both positions and hemisphere-aligned quaternions).

---

## 5. Runtime Diagnostics, Events & Troubleshooting

Always wire diagnostics in development so you catch issues by exact numbers rather than guessing from visuals:

```ts
world.on('nanDetected', ({ stepCount, simTime }) => {
  console.error(`NaN detected at step ${stepCount} (t=${simTime.toFixed(2)}s)`);
});
world.on('contactOverflow', (ev) => {
  console.warn('Contact pair buffer overflow (auto-growing):', ev);
});

// Call periodically or on-demand (async GPU readback — do NOT call inside every 60 Hz frame!)
const diag = await world.readDiagnostics();
console.log({
  nan: diag.nanDetected,
  vtPairs: `${diag.activeVtPairs}/${diag.vtCapacity} (ov=${diag.vtOverflow})`,
  eePairs: `${diag.activeEePairs}/${diag.eeCapacity} (ov=${diag.eeOverflow})`,
  cullOverflow: diag.colliderCullOverflow,
  invertedTets: diag.invertedTetCount,
  maxSpeed: diag.maxSpeed,
  groupLogScale: diag.groupLogScale,
});
```

### Symptom → Root Cause → Exact Fix

| Symptom | Check in `readDiagnostics()` | Root Cause | Fix |
| --- | --- | --- | --- |
| **Cloth tears along straight lines** | — | UV seam vertices are duplicated in Three.js geometry | Run `weldSurfaceMesh()` and pass `renderToSim` to `createThreeBinding()` |
| **Cloth glitches or explodes during fast character motion** | `maxSpeed` spikes, `groupLogScale` climbs | Missing `kinematicInterpolation: true`, `refreshMode: 'substep'` used on cloth, or raw bone quat passed to `capsule.setTransform()` | Enable `kinematicInterpolation: true`, use `refreshMode: 'dat-exact'`, pass `(midpoint, deltaQuat)` to capsule colliders, check clip quaternion hemisphere continuity |
| **Thin limbs, pegs, or bars poke through cloth/soft body** | `colliderCullOverflow === 0`, mesh looks fine at vertices | Default `analyticSurfaceContact: false` only tests vertices | Set `contact: { analyticSurfaceContact: true }` and preload `'analyticSurface'` |
| **Cloth gets sucked/jittered around waist or collar** | High `groupGradRms`, `maxSpeed` elevated near pins | Body collider overlaps pinned vertices | Shrink/offset torso/waist collider clear of pinned ring by `>= bodyContactRadius + 5 mm` |
| **Mesh disappears when moving off-origin** | — | `mesh.frustumCulled = true` with stale rest `boundingSphere` | Leave `disableFrustumCulling: true` (default) OR use `createThreeSyncGroup({ autoUpdateBounds: true })` |
| **First frame freezes for 50–200 ms** | — | Lazy WGSL & Three.js pipeline compilation on frame 1 | Pass `preloadPipelines` for your active groups and call `await renderer.compileAsync(scene, camera); renderer.render(scene, camera);` before revealing the canvas |
| **`contactOverflow` warning fires** | `vtOverflow > 0` or `eeOverflow > 0` | Dense multi-layer cloth exceeded default 65K/131K capacities | Engine auto-grows `2×` automatically; call `world.growContactCapacities(vt, ee)` upfront to avoid even 1 overflowing frame |
| **`colliderCullOverflow > 0`** | `colliderCullOverflow > 0` | More than 126 analytic colliders overlap one body's swept AABB | Safe (falls back to full scan automatically), but tighten `collisionGroup`/`collisionMask` or prune unused colliders to keep the fast path |
| **Soft body turns inside-out under hard grabs** | `invertedTetCount > 0` | `tetInversionGuard: false` or uncapped grab force | Keep `tetInversionGuard: true` (default) and pass `maxForce` + `radius` to `body.grab()` |
| **Mixed soft body + cloth makes cloth freeze in air** | `groupLogScale` tiny on cloth | Both bodies assigned to the same `solverGroup` | Omit `solverGroup` (or assign distinct IDs) so each material normalizes its own gradients |

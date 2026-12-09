/**
 * Mécanique — shared study plumbing: the per-study `World` factory, the soft-skin binder and the
 * `Study` contract the app shell drives.
 */

import * as THREE from 'three/webgpu';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  computeBarycentricEmbedding,
  createWorld,
  type ClothBody,
  type SoftBody,
  type SoftBodyMaterial,
  type TetMeshData,
  type World,
} from '../../src/index.ts';
import {
  createThreeBinding,
  createThreeRigidBinding,
  type ThreeBinding,
  type ThreeBindingMode,
  type ThreeRigidBinding,
} from '../../src/three/index.ts';
import { disposeGroup, type V3 } from './geom.ts';
import type { MaterialLibrary } from './materials.ts';
import type { Studio } from './studio.ts';

export type StudyId = 'grasp' | 'mobile' | 'cushion';
export const STUDY_IDS: readonly StudyId[] = ['grasp', 'mobile', 'cushion'];

export interface StudyContext {
  readonly renderer: THREE.WebGPURenderer;
  readonly device: GPUDevice;
  readonly scene: THREE.Scene;
  readonly mats: MaterialLibrary;
  readonly studio: Studio;
  /**
   * A study calls this right after teleporting rigid bodies (`setTransform` / `setVelocity`), so the
   * shell can hold their visuals until a pose snapshot taken after the teleport arrives.
   */
  notifyTeleport(): void;
}

export interface StudyView {
  readonly position: V3;
  readonly target: V3;
  readonly minDistance: number;
  readonly maxDistance: number;
}

export interface GraspControls {
  auto: boolean;
  /** Manual lift-carriage target in metres (prismatic DOF, 0 = rest height). */
  liftGoal: number;
  /** Manual jaw closure per finger in metres (0 = open). */
  gripGoal: number;
  /** Commanded (rate-limited) values actually sent to the joint drives. */
  readonly lift: number;
  readonly grip: number;
  readonly liftRange: readonly [number, number];
  readonly gripRange: readonly [number, number];
  readonly firmnessRange: readonly [number, number];
  readonly firmnessDefault: number;
  /** Times the ball was put back in its cradle after leaving the gripper's reach. */
  readonly reseats: number;
  setFirmness(youngModulus: number): void;
}

/** Number of GPU-side history slots kept per deformable skin (see `SoftVisual`). */
export const HISTORY = 8;

/**
 * A deformable's render mesh, kept as a short ring of GPU-resident snapshots.
 *
 * Deformable skins sync GPU-to-GPU in the frame they are solved, but rigid poses reach the CPU
 * through the non-blocking readback ring a few frames later. Showing "now" for one and "a few
 * frames ago" for the other would tear attached cloth off its link, so each frame's skin is
 * captured into its own slot (one binding and vertex buffer per slot, no CPU copies) and the app
 * shell displays the slot whose simulation time matches the rigid snapshot in hand.
 */
export class SoftVisual {
  readonly meshes: THREE.Mesh[] = [];
  readonly bindings: ThreeBinding[] = [];
  private shown = 0;

  add(mesh: THREE.Mesh, binding: ThreeBinding): void {
    mesh.visible = this.meshes.length === 0;
    this.meshes.push(mesh);
    this.bindings.push(binding);
  }
  get mode(): ThreeBindingMode {
    return this.bindings[0].mode;
  }
  /** Encodes a GPU copy / skin pass of the body's current state into history slot `slot`. */
  capture(slot: number, encoder: GPUCommandEncoder): void {
    this.bindings[slot].update(encoder);
  }
  show(slot: number): void {
    if (slot === this.shown) return;
    this.meshes[this.shown].visible = false;
    this.meshes[slot].visible = true;
    this.shown = slot;
  }
  dispose(): void {
    for (const b of this.bindings) b.dispose();
  }
}

/** A rigid body (or articulated chain) the pointer can take hold of (see `main.ts` pointer handling). */
export interface StudyGrab {
  /** Visual roots to ray-pick against. */
  readonly targets: readonly THREE.Object3D[];
  /** World position of the hold point as currently shown (for the picked hit, or default target when omitted). */
  anchor(out: THREE.Vector3, hit?: THREE.Intersection): THREE.Vector3;
  begin(hit?: THREE.Intersection): void;
  /** Desired world position of the hold point; must not allocate. */
  move(target: THREE.Vector3): void;
  end(): void;
}

export interface Study {
  readonly id: StudyId;
  readonly world: World;
  readonly view: StudyView;
  /** Dynamic bodies bound to visuals. */
  readonly rigidBindings: readonly ThreeRigidBinding[];
  readonly softVisuals: readonly SoftVisual[];
  /** Optional cloth meshes exposed for geometric intersection checks. */
  readonly clothMeshes?: readonly { readonly body: ClothBody; readonly triangles: Uint32Array }[];
  /** Called once per rendered frame before `world.advance()`; must not allocate. */
  preStep(simTime: number, frameDt: number): void;
  readonly grasp?: GraspControls;
  /** Mobile: re-excite the pendulum. */
  impulse?(): void;
  /** Cushion: lift everything back to its drop pose. */
  drop?(): void;
  /** Cushion: pointer pick-up of the weight. */
  readonly grab?: StudyGrab;
  dispose(): void;
}

export interface StudyWorldOptions {
  fixedDt: number;
  bodyContactRadius: number;
  bodyContactStiffness: number;
  rigidContactStiffness: number;
  selfContact?: boolean;
  queryRadius?: number;
  clothContactRadius?: number;
  clothContactStiffness?: number;
}

export const MAX_SUBSTEPS = 5;

/** One `World` per study on the renderer's device (the studies differ in world-level contact settings). */
export function createStudyWorld(ctx: StudyContext, o: StudyWorldOptions): Promise<World> {
  const preloadPipelines: ('rigid' | 'tet' | 'cloth' | 'skinning' | 'selfContact')[] = [
    'rigid',
    'tet',
    'cloth',
    'skinning',
  ];
  if (o.selfContact) preloadPipelines.push('selfContact');
  return createWorld({
    device: ctx.device,
    precision: 'auto',
    gravity: [0, -9.81, 0],
    fixedDt: o.fixedDt,
    maxSubsteps: MAX_SUBSTEPS,
    overloadPolicy: 'drop',
    solverIterations: 8,
    initialization: 'adaptive',
    preloadPipelines,
    contact: {
      dat: true,
      selfContact: o.selfContact ?? false,
      ...(o.queryRadius !== undefined ? { queryRadius: o.queryRadius } : {}),
      ...(o.clothContactRadius !== undefined ? { clothContactRadius: o.clothContactRadius } : {}),
      ...(o.clothContactStiffness !== undefined ? { clothContactStiffness: o.clothContactStiffness } : {}),
      bodyContactRadius: o.bodyContactRadius,
      bodyContactStiffness: o.bodyContactStiffness,
    },
    rigid: {
      iterations: 10,
      scaleBy: 'world',
      historyAtStepStart: 'carry',
      contactStiffness: o.rigidContactStiffness,
      contactDamping: 0,
      contactMargin: 0.0025,
    },
  });
}

/** Collects everything a study creates so it can be torn down in one call. */
export class StudyKit {
  readonly root = new THREE.Group();
  readonly rigidBindings: ThreeRigidBinding[] = [];
  readonly softVisuals: SoftVisual[] = [];
  readonly ctx: StudyContext;
  readonly world: World;

  constructor(ctx: StudyContext, world: World, name: string) {
    this.ctx = ctx;
    this.world = world;
    this.root.name = name;
    ctx.scene.add(this.root);
  }

  /** Binds a visual group (authored in the body's local frame) to a rigid body. */
  bindRigid(body: Parameters<typeof createThreeRigidBinding>[0], visual: THREE.Object3D): ThreeRigidBinding {
    this.root.add(visual);
    const b = createThreeRigidBinding(body, visual);
    this.rigidBindings.push(b);
    return b;
  }

  /** Static (un-simulated) set dressing owned by the study. */
  addStatic(visual: THREE.Object3D): void {
    this.root.add(visual);
  }

  /**
   * Tet cage + high-resolution skin: the skin is embedded barycentrically in the cage and updated
   * (positions and smooth normals) on the GPU. `restPos` keeps procedural detail stuck to the material.
   */
  addSoftSkin(spec: {
    cage: TetMeshData;
    physics: SoftBodyMaterial;
    skin: THREE.BufferGeometry;
    material: THREE.Material;
    label: string;
    /** Further skins embedded in the same cage (trim, piping) with their own materials. */
    extras?: readonly { skin: THREE.BufferGeometry; material: THREE.Material; label: string }[];
  }): { body: SoftBody; exterior: number } {
    const body = this.world.addSoftBody({
      positions: spec.cage.positions,
      tetrahedra: spec.cage.tetrahedra,
      material: spec.physics,
      selfContact: false,
      label: spec.label,
    });
    let exterior = 0;
    for (const part of [{ skin: spec.skin, material: spec.material, label: spec.label }, ...(spec.extras ?? [])]) {
      // Weld to one vertex per position: the GPU normal pass averages over shared vertices, so an
      // unwelded seam would shade as a crease once the skin deforms.
      for (const name of Object.keys(part.skin.attributes)) if (name !== 'position') part.skin.deleteAttribute(name);
      const skin = mergeVertices(part.skin, 1e-6);
      part.skin.dispose();
      skin.computeVertexNormals();
      const pos = skin.getAttribute('position') as THREE.BufferAttribute;
      const rest = new Float32Array(pos.array as Float32Array);
      skin.setAttribute('restPos', new THREE.BufferAttribute(new Float32Array(rest), 3));
      const embedding = computeBarycentricEmbedding(rest, spec.cage.positions, spec.cage.tetrahedra);
      exterior += embedding.exteriorCount;
      skin.computeBoundingSphere();
      this.addSoftVisual(skin, part.material, part.label, (mesh) =>
        createThreeBinding({ renderer: this.ctx.renderer, world: this.world, body, mesh, embedding, syncNormals: true, normalMode: 'recompute' }),
      );
    }
    return { body, exterior };
  }

  /** Builds the `HISTORY` render slots for one deformable; `geometry` becomes slot 0 and is cloned for the rest. */
  addSoftVisual(geometry: THREE.BufferGeometry, material: THREE.Material, label: string, bind: (mesh: THREE.Mesh) => ThreeBinding): SoftVisual {
    const visual = new SoftVisual();
    for (let i = 0; i < HISTORY; i++) {
      const mesh = new THREE.Mesh(i === 0 ? geometry : geometry.clone(), material);
      mesh.name = `${label}#${i}`;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.root.add(mesh);
      visual.add(mesh, bind(mesh));
    }
    this.softVisuals.push(visual);
    return visual;
  }

  dispose(): void {
    for (const b of this.rigidBindings) b.dispose();
    for (const v of this.softVisuals) v.dispose();
    if (!this.world.isDisposed) this.world.dispose();
    disposeGroup(this.root);
  }
}

/** Cosine ease 0→1 over s ∈ [0, 1] (clamped). */
export function ease(s: number): number {
  const c = s < 0 ? 0 : s > 1 ? 1 : s;
  return 0.5 - 0.5 * Math.cos(Math.PI * c);
}

/** Moves `current` towards `goal` by at most `maxDelta`. */
export function approach(current: number, goal: number, maxDelta: number): number {
  const d = goal - current;
  return Math.abs(d) <= maxDelta ? goal : current + Math.sign(d) * maxDelta;
}

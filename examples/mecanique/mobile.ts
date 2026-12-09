/**
 * Study 2 — articulated kinetic pendulum with silk pennants.
 *
 * Six brass links hang from an overhead beam on alternating-axis revolute hinges
 * (`nedo_rigid_chain`). Two charmeuse pennants are clamped under links 2 and 5 with two-way
 * `addAttachment` springs, so the silk is dragged by the links and drags them back.
 * Any link on the chain can be grabbed with the pointer, dragged or swung, and released to drop.
 */

import * as THREE from 'three/webgpu';
import {
  ClothPresets,
  createClothGrid,
  type ClothBody,
  type GrabHandle,
  type QuatTuple,
  type RigidBody,
  type Vec3Tuple,
} from '../../src/index.ts';
import { createGeometryFromCloth, createThreeBinding } from '../../src/three/index.ts';
import { Assembly, arcPts, ball, block, capScrew, revolve, turned, type V3 } from './geom.ts';
import { VIS_LIFT } from './studio.ts';
import { StudyKit, createStudyWorld, type Study, type StudyContext, type StudyGrab } from './study.ts';

// ── shared datums (metres) ─────────────────────────────────────────────────────
const HX = 0.1; // link half-length: hinge pins sit exactly on ±HX
const HY = 0.025; // collision half-height / half-depth
const ROOT_Y = 1.45;
const LINKS = 6;
const CONTACT_R = 0.005;
/** Pennant clamp line: 1 mm outside the link's collision box plus the cloth contact barrier. */
const CLAMP_Y = -(HY + CONTACT_R + 0.001);
const RIBBON_W = 0.14;
const RIBBON_H = 0.36;
const RIBBON_SX = 8;
const RIBBON_SY = 20;
const RIBBON_LINKS = [2, 5] as const;
/**
 * Hinge travel. Joint-connected parent/child links are excluded from rigid-rigid contact by default,
 * so each hinge stop prevents the next link from folding back into its parent's body.
 */
const HINGE_LIMIT = 1.75;
const BODY_HALF_X = 0.064; // bar body between the two hinge collars
const BEAM_Y = 1.75;
const IMPULSE_BUDGET = 6; // J, upper bound on the work one impulse can do (see `preStep`)
/** Initial link orientation: −90° around +Z so local +X hangs straight down (−Y) without a drop. */
const HANG_QUAT: QuatTuple = [0, 0, -Math.SQRT1_2, Math.SQRT1_2];
/** Portal posts stand outside the chain's 1.2 m reach (plus finial). */
const POST_X = 1.42;
/** Pointer-hold tether centroid: 2 mm outside the link's +Y collision box plus contact barrier. */
const TETHER_Y = HY + CONTACT_R + 0.002;
const TETHER_R = 0.014;
const GRAB_MIN_Y = 0.12;
const GRAB_MAX_Y = BEAM_Y - 0.14;
const GRAB_MAX_X = POST_X - 0.14;

/** Hinge axis of joint `j`, expressed in the joint frame shared by parent and child at rest. */
function hingeAxis(j: number): Vec3Tuple {
  return j % 2 === 0 ? [0, 0, 1] : [0, Math.SQRT1_2, Math.SQRT1_2];
}
/** Frame whose local Z is the hinge axis of joint `j` (local X stays along the link). */
function hingeFrame(j: number): V3 {
  return j % 2 === 0 ? [0, 0, 0] : [-Math.PI / 4, 0, 0];
}

const PIN: V3 = [Math.PI / 2, 0, 0]; // turned part (+Y) laid along the hinge frame's +Z
const X_AXIS: V3 = [0, 0, -Math.PI / 2];
const KNUCKLE_R = 0.0165;

/** Fork half of a hinge (two knuckles, cheeks, pin). `dir` = −1 when the fork's body lies towards −X. */
function addFork(a: Assembly, at: V3, j: number, dir: 1 | -1): void {
  a.push({ at, rot: hingeFrame(j) });
  for (const s of [-1, 1]) {
    a.add('steel', turned(KNUCKLE_R, 0.0055, 0.0012, 32), { at: [0, 0, s * 0.0155], rot: PIN });
    a.add('steel', block(0.019, 0.0125, 0.0055, 0.002, 3), { at: [dir * 0.019, 0, s * 0.0155] });
    a.add('brass', ball(0.0072, 20, 12), { at: [0, 0, s * 0.0215], scale: [1, 1, 0.5] });
  }
  a.add('steel', turned(0.0052, 0.0225, 0.0008, 20), { rot: PIN });
  a.pop();
}

/** Tongue half of a hinge (single centre knuckle). */
function addTongue(a: Assembly, at: V3, j: number, dir: 1 | -1): void {
  a.push({ at, rot: hingeFrame(j) });
  a.add('steel', turned(KNUCKLE_R, 0.0085, 0.0012, 32), { rot: PIN });
  a.add('steel', block(0.019, 0.0125, 0.0085, 0.002, 3), { at: [dir * 0.019, 0, 0] });
  a.pop();
}

function buildLink(a: Assembly, i: number, hasClamp: boolean): void {
  // bar: satin brass, square section inside the collision box, 5 mm arrises
  a.add('brass', block(BODY_HALF_X, 0.021, 0.021, 0.005, 5));
  // inlaid graphite flats on the two broad faces
  for (const s of [-1, 1]) a.add('graphite', block(0.04, 0.0075, 0.0008, 0.0006, 2), { at: [0, 0, s * 0.0208] });
  // hinge collars: the designed transition between the bar and the hinge hardware
  for (const s of [-1, 1]) a.add('graphite', block(0.0045, 0.0245, 0.0245, 0.0035, 4), { at: [s * (BODY_HALF_X + 0.0015), 0, 0] });
  addTongue(a, [-HX, 0, 0], i, 1);
  if (i < LINKS - 1) {
    addFork(a, [HX, 0, 0], i + 1, -1);
  } else {
    // free end: turned brass finial (visual only, beyond the collision box)
    const prof: [number, number][] = [[0, 0], [0.011, 0], [0.011, 0.004], [0.0065, 0.008], [0.0065, 0.014], ...arcPts(0, 0.031, 0.0175, -Math.PI / 2 + 0.38, Math.PI / 2, 14)];
    a.add('brassPolished', revolve(prof, 40, 30), { at: [BODY_HALF_X + 0.0055, 0, 0], rot: X_AXIS });
  }
  if (hasClamp) {
    // pennant clamp: a brass rod on two standoffs, centred on the attachment line
    a.add('brassPolished', turned(0.0034, RIBBON_W / 2 + 0.006, 0.001, 18), { at: [0, CLAMP_Y, 0], rot: X_AXIS });
    for (const s of [-1, 1]) {
      a.add('steel', turned(0.0024, (-CLAMP_Y - 0.021) / 2 + 0.001, 0.0004, 14), { at: [s * (RIBBON_W / 2 + 0.002), (CLAMP_Y - 0.021) / 2, 0] });
      a.add('brassPolished', ball(0.0046, 16, 10), { at: [s * (RIBBON_W / 2 + 0.006), CLAMP_Y, 0] });
    }
  }
}

/** Static portal frame on the bench: two posts, a cross-beam, the drop rod, yoke and root hinge fork. */
function buildMount(a: Assembly): void {
  const beamHalf = 0.03;
  const postTop = BEAM_Y - beamHalf;
  const footTop = VIS_LIFT + 0.014;
  // cross-beam with brass end caps
  a.add('graphite', block(POST_X + 0.06, beamHalf, 0.036, 0.007, 4), { at: [0, BEAM_Y, 0] });
  for (const s of [-1, 1]) {
    a.add('brass', block(0.004, beamHalf + 0.003, 0.039, 0.0025, 3), { at: [s * (POST_X + 0.064), BEAM_Y, 0] });
    // post, foot plate, collar under the beam and a pair of anchor screws
    const half = (postTop - footTop) / 2;
    a.add('graphite', block(0.026, half, 0.026, 0.006, 4), { at: [s * POST_X, footTop + half, 0] });
    a.add('alu', block(0.07, 0.007, 0.085, 0.003, 3), { at: [s * POST_X, VIS_LIFT + 0.007, 0] });
    a.add('brass', block(0.031, 0.008, 0.031, 0.003, 3), { at: [s * POST_X, footTop + 0.008, 0] });
    a.add('brass', block(0.031, 0.006, 0.031, 0.003, 3), { at: [s * POST_X, postTop - 0.006, 0] });
    for (const z of [-0.062, 0.062]) a.add('steel', capScrew(0.0045, 0.004), { at: [s * POST_X, footTop, z] });
  }
  // drop rod and yoke
  const yokeY = ROOT_Y + 0.05;
  a.add('brass', turned(0.024, 0.005, 0.0018, 40), { at: [0, postTop - 0.005, 0] });
  const rodHalf = (postTop - yokeY) / 2;
  a.add('steel', turned(0.008, rodHalf, 0.001, 28), { at: [0, yokeY + rodHalf, 0] });
  a.add('graphite', block(0.016, 0.012, 0.024, 0.004), { at: [0, yokeY, 0] });
  a.add('brass', turned(0.0125, 0.004, 0.001, 28), { at: [0, yokeY + 0.016, 0] });
  // fork cheeks hang straight down from the yoke to the root pin
  for (const s of [-1, 1]) {
    a.add('steel', turned(KNUCKLE_R, 0.0055, 0.0012, 32), { at: [0, ROOT_Y, s * 0.0155], rot: PIN });
    a.add('steel', block(0.0125, 0.021, 0.0055, 0.002, 3), { at: [0, ROOT_Y + 0.021, s * 0.0155] });
    a.add('brass', ball(0.0072, 20, 12), { at: [0, ROOT_Y, s * 0.0215], scale: [1, 1, 0.5] });
  }
  a.add('steel', turned(0.0052, 0.0225, 0.0008, 20), { at: [0, ROOT_Y, 0], rot: PIN });
}

export async function buildMobile(ctx: StudyContext): Promise<Study> {
  const world = await createStudyWorld(ctx, {
    fixedDt: 1 / 300,
    bodyContactRadius: CONTACT_R,
    bodyContactStiffness: 4000,
    rigidContactStiffness: 2e4,
    selfContact: true,
    queryRadius: 0.025,
    clothContactRadius: 0.0025,
    clothContactStiffness: 1500,
  });
  const kit = new StudyKit(ctx, world, 'mobile');
  const m = ctx.mats;
  const slots = { graphite: m.graphite, alu: m.alu, brass: m.brass, brassPolished: m.brassPolished, steel: m.steel };

  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6, label: 'bench' });

  // ── six-link alternating-axis revolute chain, hanging naturally down ──────
  const links: RigidBody[] = [];
  const linkVisuals: THREE.Group[] = [];
  for (let i = 0; i < LINKS; i++) {
    const link = world.addRigidBody({
      position: [0, ROOT_Y - (2 * i + 1) * HX, 0],
      rotation: HANG_QUAT,
      density: 1000,
      angularDamping: 0.16,
      shapes: [{ type: 'box', halfExtents: [HX, HY, HY] }],
      label: `link-${i}`,
    });
    world.addJoint({
      type: 'revolute',
      parent: i === 0 ? null : links[i - 1],
      child: link,
      axis: hingeAxis(i),
      parentAnchor: i === 0 ? [0, ROOT_Y, 0] : [HX, 0, 0],
      childAnchor: [-HX, 0, 0],
      linearStiffness: 1e5,
      angularStiffness: 1e5,
      driveDamping: i === 0 ? 0.24 : 0.1,
      ...(i > 0 ? { limitLower: -HINGE_LIMIT, limitUpper: HINGE_LIMIT, limitDamping: 0.6 } : {}),
      label: `hinge-${i}`,
    });
    links.push(link);
    const a = new Assembly();
    buildLink(a, i, (RIBBON_LINKS as readonly number[]).includes(i));
    const visual = a.build(slots, `link-${i}`);
    linkVisuals.push(visual);
    kit.bindRigid(link, visual);
  }
  const mount = new Assembly();
  buildMount(mount);
  kit.addStatic(mount.build(slots, 'mount'));

  // ── silk pennants: top row clamped to the hanging link, naturally draping down ──
  // Under HANG_QUAT (−90° around Z), local (lx, ly, lz) maps to world (ly, −lx, lz).
  // Rotating the flat cloth grid by HANG_QUAT aligns row 0 exactly with the vertical clamp rod at
  // x = CLAMP_Y (−0.031 m) with zero initial stretch so the silk drapes smoothly down under gravity.
  const clothMeshes: { body: ClothBody; triangles: Uint32Array }[] = [];
  RIBBON_LINKS.forEach((li, k) => {
    const linkY = ROOT_Y - (2 * li + 1) * HX;
    const grid = createClothGrid({
      width: RIBBON_W,
      height: RIBBON_H,
      segmentsX: RIBBON_SX,
      segmentsY: RIBBON_SY,
      center: [0, 0, 0],
      orientation: 'xy',
    });
    // Map local cloth (u along clamp, v downward from clamp) into HANG_QUAT world coordinates:
    // row 0 has gridY = +RIBBON_H / 2 → sits at x = CLAMP_Y, y = linkY - gridX
    for (let vi = 0; vi < grid.vertexCount; vi++) {
      const gx = grid.positions[vi * 3];
      const gy = grid.positions[vi * 3 + 1];
      const gz = grid.positions[vi * 3 + 2];
      const distFromClamp = RIBBON_H / 2 - gy; // 0 at clamped row 0 → RIBBON_H at free hem
      grid.positions[vi * 3] = CLAMP_Y - distFromClamp;
      grid.positions[vi * 3 + 1] = linkY - gx;
      grid.positions[vi * 3 + 2] = gz;
    }
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: ClothPresets.silk,
      selfContact: true,
      label: `pennant-${li}`,
    });
    clothMeshes.push({ body: cloth, triangles: grid.triangles });
    // row 0 of an 'xy' grid is its top edge; every top vertex gets a two-way attachment
    // matched to silk vertex inertia so the clamp stays tight without over-stiffening the cloth GNN
    for (let v = 0; v <= RIBBON_SX; v++) {
      world.addAttachment({
        body: links[li],
        deformable: cloth,
        vertexIndex: v,
        localPoint: [(v / RIBBON_SX - 0.5) * RIBBON_W, CLAMP_Y, 0],
        stiffness: 500,
        damping: 0.5,
      });
    }
    kit.addSoftVisual(
      createGeometryFromCloth(grid.positions, grid.triangles, grid.uvs),
      k === 0 ? m.silkVermilion : m.silkIvory,
      `pennant-${li}`,
      (mesh) => createThreeBinding({ renderer: ctx.renderer, world, body: cloth, mesh, syncNormals: true }),
    );
  });

  // ── impulse: a short horizontal push on the free link, then cleared ───────
  const tip = links[LINKS - 1];
  const vel: [number, number, number] = [0, 0, 0];
  const push: [number, number, number] = [0, 0, 0];
  let pushUntil = -1;
  let pushing = false;
  let pushSign = 1;
  let pendingUntil = -1; // a requested impulse waits (briefly) for the energy gate to open
  const pos: [number, number, number] = [0, 0, 0];
  const linkMass = links[0].mass;

  /**
   * Translational mechanical energy relative to the release pose (all links level with the pivot,
   * at rest), in joules; ≤ 0 right after release. Rigid links do not collide with the portal frame,
   * so the chain is never driven above the energy it was released with: at that level its measured
   * top-out stays ~0.2 m under the cross-beam.
   */
  function energyAboveRelease(): number {
    let e = 0;
    for (let i = 0; i < links.length; i++) {
      links[i].getPosition(pos);
      links[i].getLinearVelocity(vel);
      e += linkMass * (9.81 * (pos[1] - ROOT_Y) + 0.5 * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]));
    }
    return e;
  }

  function preStep(simTime: number): void {
    if (pushing && simTime >= pushUntil) {
      tip.clearForces();
      pushing = false;
    }
    // Only apply an impulse when explicitly requested via the Impulse button / hook;
    // otherwise let bearing and air damping bring the pendulum naturally to rest.
    const wanted = simTime < pendingUntil;
    // one push adds at most ~IMPULSE_BUDGET joules (12.7 N over the distance the tip covers in 0.12 s)
    if (wanted && !pushing && energyAboveRelease() + IMPULSE_BUDGET <= 0) {
      pendingUntil = -1;
      pushSign = -pushSign;
      // 0.5 kg link × ~3 m/s: 12 N for 0.12 s, mostly in the swing plane with a little out-of-plane
      push[0] = 12 * pushSign;
      push[1] = 2;
      push[2] = 3.5 * pushSign;
      tip.applyForce(push);
      pushing = true;
      pushUntil = simTime + 0.12;
    }
  }

  // ── pointer hold: one invisible GPU tether triangle per link ──────────────
  // Same GPU-resident grab pattern as `cushion.ts`, using a single shared cloth body (6 tiny
  // disconnected triangles, 18 vertices) so each link can be picked and swung live with zero
  // topology rebuilds and zero readback latency. Grabbing the barycentric centroid of a link's
  // triangle pulls without locking its orientation, so the link pivots freely in the user's hand.
  const holdOffsets: readonly Vec3Tuple[] = [
    [TETHER_R, TETHER_Y, 0],
    [-TETHER_R / 2, TETHER_Y, TETHER_R * 0.866],
    [-TETHER_R / 2, TETHER_Y, -TETHER_R * 0.866],
  ];
  const tetherRest = new Float32Array(LINKS * 3 * 3);
  const tetherTris = new Uint32Array(LINKS * 3);
  for (let i = 0; i < LINKS; i++) {
    const linkY = ROOT_Y - (2 * i + 1) * HX;
    for (let c = 0; c < 3; c++) {
      const vi = i * 3 + c;
      tetherTris[vi] = vi;
      // Under HANG_QUAT (−90° around Z), local (lx, ly, lz) maps to world (ly, −lx, lz)
      tetherRest[vi * 3] = holdOffsets[c][1];
      tetherRest[vi * 3 + 1] = linkY - holdOffsets[c][0];
      tetherRest[vi * 3 + 2] = holdOffsets[c][2];
    }
  }
  const tether = world.addCloth({
    positions: tetherRest,
    triangles: tetherTris,
    material: { ...ClothPresets.canvas, density: 2.0, friction: 0, clothFriction: 0 },
    selfContact: false,
    label: 'chain-hold-tether',
  });
  for (let i = 0; i < LINKS; i++) {
    for (let c = 0; c < 3; c++) {
      world.addAttachment({
        body: links[i],
        deformable: tether,
        vertexIndex: i * 3 + c,
        localPoint: holdOffsets[c],
        stiffness: 1e4,
        damping: 5,
      });
    }
  }

  let grabHandle: GrabHandle | null = null;
  let grabbedLink = LINKS - 1;
  const grabTarget: [number, number, number] = [0, 0, 0];
  const grabAnchorWorld = new THREE.Vector3();
  const TRI_WEIGHTS: readonly number[] = [1 / 3, 1 / 3, 1 / 3];

  function resolveLinkIndex(hit?: THREE.Intersection): number {
    if (!hit) return grabbedLink;
    let obj: THREE.Object3D | null = hit.object;
    while (obj) {
      const idx = linkVisuals.indexOf(obj as THREE.Group);
      if (idx >= 0) return idx;
      obj = obj.parent;
    }
    return LINKS - 1;
  }

  const grab: StudyGrab = {
    targets: linkVisuals,
    anchor(out: THREE.Vector3, hit?: THREE.Intersection): THREE.Vector3 {
      const idx = hit ? resolveLinkIndex(hit) : (grabHandle ? grabbedLink : LINKS - 1);
      // With a ray hit, return the exact tether centroid so dragOffset matches the GPU spring anchor;
      // without a hit (used by debug `grabPoint()`), return the link bar centre so a synthetic click lands cleanly.
      return linkVisuals[idx].localToWorld(out.set(0, hit ? TETHER_Y : 0, 0));
    },
    begin(hit?: THREE.Intersection): void {
      if (grabHandle) return;
      grabbedLink = resolveLinkIndex(hit);
      // Cancel any queued or active Impulse push so the pointer owns the chain cleanly
      pendingUntil = -1;
      if (pushing) {
        tip.clearForces();
        pushing = false;
      }
      linkVisuals[grabbedLink].localToWorld(grabAnchorWorld.set(0, TETHER_Y, 0));
      grabTarget[0] = grabAnchorWorld.x;
      grabTarget[1] = grabAnchorWorld.y;
      grabTarget[2] = grabAnchorWorld.z;
      const base = grabbedLink * 3;
      grabHandle = tether.grab(
        { vertices: [base, base + 1, base + 2], weights: TRI_WEIGHTS as number[] },
        grabTarget,
        { stiffness: 300, maxForce: 45, damping: 6 },
      );
    },
    move(p: THREE.Vector3): void {
      if (!grabHandle) return;
      // Clamp within the grabbed link's kinematic reach around the root pivot (+ small spring slack)
      // and keep clear of the static overhead beam, portal posts, and bench plane.
      let dx = p.x;
      let dy = p.y - ROOT_Y;
      let dz = p.z;
      const maxReach = (2 * grabbedLink + 1) * HX + 0.1;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > maxReach) {
        const s = maxReach / dist;
        dx *= s;
        dy *= s;
        dz *= s;
      }
      grabTarget[0] = Math.min(GRAB_MAX_X, Math.max(-GRAB_MAX_X, dx));
      grabTarget[1] = Math.min(GRAB_MAX_Y, Math.max(GRAB_MIN_Y, ROOT_Y + dy));
      grabTarget[2] = dz;
      grabHandle.setTarget(grabTarget);
    },
    end(): void {
      if (!grabHandle) return;
      grabHandle.release();
      grabHandle = null;
    },
  };

  ctx.studio.setBench(0, 0, POST_X + 0.16, 0.34);
  ctx.studio.focus([0, 0.9, 0], 1.85);

  return {
    id: 'mobile',
    world,
    view: { position: [0.95, 0.92, 3.85], target: [0, 0.82, 0], minDistance: 1.6, maxDistance: 7 },
    rigidBindings: kit.rigidBindings,
    softVisuals: kit.softVisuals,
    clothMeshes,
    preStep,
    impulse() {
      if (!grabHandle) pendingUntil = world.simTime + 4;
    },
    grab,
    dispose: () => {
      grab.end();
      kit.dispose();
    },
  };
}

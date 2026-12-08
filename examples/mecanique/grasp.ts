/**
 * Study 1 — precision soft-grasp manipulator.
 *
 * A 3-DOF gantry gripper (prismatic lift + two prismatic jaws, all PD-driven) squeezes a soft
 * rubber ball, lifts it by friction, holds it, and sets it back in its cradle. The gripper follows
 * the verified `nedo_grasp` configuration; the specimen is deliberately much softer than that
 * scene's cube so the two-way rigid↔soft contact reads at a glance. Every visual part is authored
 * in its rigid body's local frame against the same dimensions the collision shapes use.
 */

import * as THREE from 'three/webgpu';
import { createTetSphere, type JointHandle, type SoftBodyMaterial, type Vec3Tuple } from '../../src/index.ts';
import { Assembly, ball, block, capScrew, tube, turned, type V3 } from './geom.ts';
import { BALL_CENTER_Y } from './materials.ts';
import { VIS_LIFT } from './studio.ts';
import { StudyKit, approach, createStudyWorld, ease, type GraspControls, type Study, type StudyContext } from './study.ts';

// ── shared datums (metres) ─────────────────────────────────────────────────────
const PALM_Y = 0.3;
const PALM_HALF: Vec3Tuple = [0.13, 0.015, 0.03];
const FINGER_HALF: Vec3Tuple = [0.012, 0.085, 0.03];
const FINGER_X = 0.1;
const FINGER_DROP = 0.1; // finger origin below palm origin
const BALL_R = 0.055;
const BALL_CENTER: Vec3Tuple = [0, BALL_CENTER_Y, 0];
/** Cradle rails (see `buildGrasp`): depth offset, rod radius, half-length along X, end rise. */
const CRADLE_Z = 0.046; // clear of the jaws' ±0.03 m depth
const RAIL_TUBE = 0.01;
const RAIL_HALF = 0.09;
const RAIL_RISE = 0.034;
const RAIL_SEGS = 10;
/** Horizontal distance from the cradle beyond which the gripper can no longer reach the ball. */
const OUT_OF_REACH = 0.14;
/** Soft skins are authored this far outside their cage: it closes the contact-barrier stand-off. */
const SKIN_INFLATE = 0.002;
/** Jaw pads stand this proud of the finger's collision face for the same reason. */
const PAD_PROUD = 0.001;
const RAIL_Z = -0.14; // lift column plane behind the jaws
const ROD_X = 0.045;
const COLUMN_TOP = 0.5;

// ── choreography (period 6.5 s): descend · squeeze · lift · hold · set down · release · rise ──
// Descent, lift height and timings up to the hold are the verified `nedo_grasp` schedule. A ball
// that is simply dropped bounces and rolls out of reach, so the cycle ends by lowering it back into
// its cradle before the jaws open.
const PERIOD = 6.5;
const LIFT_DOWN = -0.135;
const LIFT_UP = 0.22;
const LIFT_SET = LIFT_DOWN + 0.004; // set-down height: the ball just meets its cradle
/** Jaw closure per side. Measured with the 20 kPa ball: ~24 % squash across the jaws, 19 cm lift. */
const GRIP = 0.058;

const BALL_PHYSICS: SoftBodyMaterial = {
  density: 300,
  youngModulus: 2e4,
  poissonRatio: 0.4,
  friction: 1.0,
  lameShift: false,
  strainDamping: 0.002,
};

function liftAt(t: number): number {
  if (t < 1.8) return LIFT_DOWN * ease(t / 0.8);
  if (t < 3.9) return LIFT_DOWN + LIFT_UP * ease((t - 1.8) / 1.3);
  if (t < 5.6) return LIFT_DOWN + LIFT_UP + (LIFT_SET - LIFT_DOWN - LIFT_UP) * ease((t - 3.9) / 1.0);
  return LIFT_SET * (1 - ease((t - 5.6) / 0.9));
}
function gripAt(t: number): number {
  if (t < 5.0) return GRIP * ease((t - 0.9) / 0.7);
  return GRIP * (1 - ease((t - 5.0) / 0.5));
}

const X_AXIS: V3 = [0, 0, -Math.PI / 2]; // turned part (+Y) laid along +X

function buildPalm(a: Assembly): void {
  const [hx, hy, hz] = PALM_HALF;
  // cross-beam: exactly the collision box, 3 mm arrises
  a.add('alu', block(hx, hy, hz, 0.003));
  // hardened guide strips the finger shoes ride on
  for (const s of [-1, 1]) a.add('steel', block(hx - 0.008, 0.0035, 0.0008, 0.0006, 2), { at: [0, -0.003, s * (hz + 0.0002)] });
  // brass end plates with cap screws
  for (const s of [-1, 1]) {
    a.add('brass', block(0.003, hy + 0.002, hz + 0.002, 0.0018, 3), { at: [s * (hx + 0.003), 0, 0] });
    for (const z of [-0.018, 0.018]) a.add('steel', capScrew(0.003, 0.003), { at: [s * (hx + 0.006), 0.004, z], rot: [0, 0, -s * Math.PI / 2] });
  }
  // jaw drive on the beam's back: gearbox, twin lead-screw, pillow blocks, knurled hand wheels
  const deckY = hy;
  a.add('graphite', block(0.03, 0.013, 0.02, 0.005), { at: [0, deckY + 0.013, 0] });
  a.add('brass', turned(0.011, 0.0022, 0.0008), { at: [0, deckY + 0.026 + 0.0022, 0] });
  a.add('steel', capScrew(0.0026, 0.0026), { at: [0, deckY + 0.0304, 0] });
  a.add('steel', turned(0.0038, 0.125, 0.0006, 20), { at: [0, deckY + 0.011, 0], rot: X_AXIS });
  for (const s of [-1, 1]) {
    a.add('alu', block(0.007, 0.0095, 0.012, 0.0025), { at: [s * 0.112, deckY + 0.0095, 0] });
    a.add('brass', turned(0.0085, 0.0045, 0.0012, 28), { at: [s * 0.1285, deckY + 0.011, 0], rot: X_AXIS });
    a.add('steel', ball(0.0032, 14, 10), { at: [s * 0.134, deckY + 0.011, 0] });
  }
  // cantilever neck back to the lift carriage
  a.add('alu', block(0.026, 0.012, 0.047, 0.003), { at: [0, 0, -hz - 0.045] });
  for (const x of [-0.015, 0.015]) for (const z of [-0.05, -0.085]) a.add('steel', capScrew(0.003, 0.003), { at: [x, 0.012, z] });
  // carriage: one block around both guide rods and the lift screw, bronze bushings top and bottom
  a.add('graphite', block(0.07, 0.034, 0.026, 0.004), { at: [0, 0, RAIL_Z] });
  for (const s of [-1, 1]) {
    for (const x of [-ROD_X, ROD_X]) a.add('brass', turned(0.0128, 0.0035, 0.001, 28), { at: [x, s * 0.0375, RAIL_Z] });
    a.add('brass', turned(0.0105, 0.0045, 0.001, 6), { at: [0, s * 0.0385, RAIL_Z] }); // hex lift nut
  }
  for (const x of [-0.026, 0.026]) for (const y of [-0.02, 0.02]) a.add('steel', capScrew(0.003, 0.003), { at: [x, y, RAIL_Z + 0.026], rot: [Math.PI / 2, 0, 0] });
}

/** `inner` = +1 when the gripping face looks along +X (left finger), −1 for the right finger. */
function buildFinger(a: Assembly, inner: 1 | -1): void {
  const [hx, hy, hz] = FINGER_HALF;
  const padT = 0.002;
  const bodyHalfX = (2 * hx + PAD_PROUD - 2 * padT) / 2; // outer face on the collision face, pad on the inner
  const bodyX = inner * (-hx + bodyHalfX);
  // jaw body: stops 1 mm short of the collision tip, which the bench contact holds ~1 mm above the plane
  a.add('alu', block(bodyHalfX, hy - 0.0008, hz - 0.002, 0.0025), { at: [bodyX, 0.0008, 0] });
  // moulded rubber pad on the lower gripping face
  const padHalfY = 0.05;
  a.add('rubber', block(padT, padHalfY, hz - 0.004, 0.0012, 3), { at: [inner * (hx + PAD_PROUD - padT), -hy + 0.003 + padHalfY, 0] });
  // brass retaining strip over the pad's top edge
  a.add('brass', block(0.0016, 0.004, hz - 0.004, 0.001, 2), { at: [inner * (hx + PAD_PROUD - 0.0016), -hy + 0.003 + 2 * padHalfY + 0.006, 0] });
  for (const y of [-0.045, 0.0, 0.045]) a.add('steel', capScrew(0.0032, 0.003), { at: [-inner * hx, y, 0], rot: [0, 0, inner * Math.PI / 2] });
  // linear shoe: saddle under the beam with two cheeks riding the guide strips
  const beamH = PALM_HALF[1];
  a.add('graphite', block(0.02, 0.006, hz + 0.0075, 0.002), { at: [0, hy - 0.006, 0] });
  for (const s of [-1, 1]) {
    a.add('graphite', block(0.02, beamH + 0.001, 0.003, 0.0014, 3), { at: [0, hy + beamH - 0.001, s * (hz + 0.0045)] });
    a.add('steel', capScrew(0.003, 0.0028), { at: [0, hy + beamH, s * (hz + 0.0075)], rot: [s * Math.PI / 2, 0, 0] });
  }
}

/** Static lift column behind the jaws: base plate, two ground guide rods, lift screw, top bridge and motor. */
function buildColumn(a: Assembly): void {
  const baseTop = VIS_LIFT + 0.016;
  a.add('graphite', block(0.088, 0.008, 0.046, 0.003), { at: [0, VIS_LIFT + 0.008, RAIL_Z] });
  for (const x of [-0.07, 0.07]) for (const z of [-0.03, 0.03]) a.add('steel', capScrew(0.0036, 0.0034), { at: [x, baseTop, RAIL_Z + z] });
  const rodHalf = (COLUMN_TOP - baseTop) / 2;
  for (const x of [-ROD_X, ROD_X]) {
    a.add('steel', turned(0.008, rodHalf, 0.001, 28), { at: [x, baseTop + rodHalf, RAIL_Z] });
    a.add('brass', turned(0.013, 0.005, 0.0012, 28), { at: [x, baseTop + 0.005, RAIL_Z] });
    a.add('brass', turned(0.013, 0.004, 0.0012, 28), { at: [x, COLUMN_TOP - 0.004, RAIL_Z] });
  }
  a.add('steel', turned(0.0052, rodHalf, 0.0006, 20), { at: [0, baseTop + rodHalf, RAIL_Z] });
  a.add('brass', turned(0.0095, 0.004, 0.001, 24), { at: [0, baseTop + 0.004, RAIL_Z] });
  // top bridge and lift motor
  a.add('alu', block(0.07, 0.011, 0.028, 0.0035), { at: [0, COLUMN_TOP + 0.011, RAIL_Z] });
  a.add('graphite', turned(0.021, 0.024, 0.003, 36), { at: [0, COLUMN_TOP + 0.022 + 0.024, RAIL_Z] });
  a.add('brass', turned(0.0225, 0.0025, 0.001, 36), { at: [0, COLUMN_TOP + 0.022 + 0.008, RAIL_Z] });
  a.add('brass', turned(0.012, 0.003, 0.001, 28), { at: [0, COLUMN_TOP + 0.07 + 0.003, RAIL_Z] });
  for (const x of [-0.055, 0.055]) a.add('steel', capScrew(0.0032, 0.003), { at: [x, COLUMN_TOP + 0.022, RAIL_Z] });
}

export async function buildGrasp(ctx: StudyContext): Promise<Study> {
  const world = await createStudyWorld(ctx, {
    fixedDt: 1 / 300,
    bodyContactRadius: 0.004,
    bodyContactStiffness: 1e4,
    rigidContactStiffness: 1e4,
  });
  const kit = new StudyKit(ctx, world, 'grasp');
  const m = ctx.mats;
  const slots = { graphite: m.graphite, alu: m.alu, brass: m.brass, steel: m.steel, rubber: m.rubber };

  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6, label: 'bench' });

  // ── cradle: two upswept brass rails the ball nests between ────────────────
  // The rails run along the jaw axis just outside the jaws' depth, so the gripper closes between
  // them. They hold the ball against rolling fore and aft (an ~18 mm climb to get over a rail) and
  // sweep upward towards both ends, so a ball that lands off-centre rolls back to the middle.
  const cradle = new Assembly();
  for (const side of [-1, 1]) {
    const pts: V3[] = [];
    for (let i = 0; i <= RAIL_SEGS; i++) {
      const x = -RAIL_HALF + (2 * RAIL_HALF * i) / RAIL_SEGS;
      pts.push([x, RAIL_TUBE + RAIL_RISE * Math.pow(Math.abs(x) / RAIL_HALF, 2.2), side * CRADLE_Z]);
    }
    for (let i = 0; i < RAIL_SEGS; i++) {
      world.addCollider({ type: 'capsule', a: pts[i], b: pts[i + 1], radius: RAIL_TUBE, friction: 0.9, label: 'cradle' });
    }
    // drawn on the visible bench top, with ball finials and two short posts
    cradle.add('brass', tube(pts.map(([x, y, z]): V3 => [x, y + VIS_LIFT, z]), RAIL_TUBE, 16));
    for (const end of [pts[0], pts[RAIL_SEGS]]) {
      cradle.add('brass', ball(RAIL_TUBE * 1.25, 20, 14), { at: [end[0], end[1] + VIS_LIFT, end[2]] });
      const postHalf = (end[1] - RAIL_TUBE) / 2 + 0.001;
      cradle.add('steel', turned(0.0035, postHalf, 0.0006, 16), { at: [end[0] * 0.86, VIS_LIFT + postHalf, end[2]] });
      cradle.add('brass', turned(0.007, 0.0015, 0.0006, 24), { at: [end[0] * 0.86, VIS_LIFT + 0.0015, end[2]] });
    }
  }
  kit.addStatic(cradle.build({ brass: m.brassPolished, steel: m.steel }, 'cradle'));

  // ── soft specimen: tet ball driving a smooth sphere skin ───────────────────
  const cage = createTetSphere({ radius: BALL_R, resolution: 5, center: BALL_CENTER });
  const skin = new THREE.SphereGeometry(BALL_R + SKIN_INFLATE, 64, 40);
  skin.translate(...BALL_CENTER);
  const specimen = kit.addSoftSkin({ cage, physics: BALL_PHYSICS, skin, material: m.rubberBall, label: 'rubber ball' });

  // ── articulated gripper ──────────────────────────────────────────────────
  const palm = world.addRigidBody({
    position: [0, PALM_Y, 0],
    shapes: [{ type: 'box', halfExtents: PALM_HALF, friction: 0.6 }],
    label: 'palm',
  });
  const lift = world.addJoint({
    type: 'prismatic', parent: null, child: palm, axis: [0, 1, 0],
    parentAnchor: [0, PALM_Y, 0], childAnchor: [0, 0, 0],
    driveStiffness: 4000, driveDamping: 40, limitLower: -0.3, limitUpper: 0.5, label: 'lift',
  });
  const jaws: JointHandle[] = [];
  for (const side of [-1, 1] as const) {
    const finger = world.addRigidBody({
      position: [side * FINGER_X, PALM_Y - FINGER_DROP, 0],
      shapes: [{ type: 'box', halfExtents: FINGER_HALF, friction: 1.0 }],
      label: side < 0 ? 'jaw-left' : 'jaw-right',
    });
    jaws.push(world.addJoint({
      type: 'prismatic', parent: palm, child: finger, axis: [1, 0, 0],
      parentAnchor: [side * FINGER_X, -FINGER_DROP, 0], childAnchor: [0, 0, 0],
      driveStiffness: 3000, driveDamping: 30, limitLower: -0.09, limitUpper: 0.09,
      label: side < 0 ? 'grip-left' : 'grip-right',
    }));
    const fa = new Assembly();
    buildFinger(fa, side < 0 ? 1 : -1);
    kit.bindRigid(finger, fa.build(slots, side < 0 ? 'jaw-left' : 'jaw-right'));
  }
  const pa = new Assembly();
  buildPalm(pa);
  kit.bindRigid(palm, pa.build(slots, 'palm'));
  const ca = new Assembly();
  buildColumn(ca);
  kit.addStatic(ca.build(slots, 'lift-column'));

  // ── actuation ────────────────────────────────────────────────────────────
  let liftCmd = 0;
  let gripCmd = 0;
  let cycleStart = 0;
  let wasAuto = true;
  let lastT = 0;
  const controls: GraspControls & { lift: number; grip: number; reseats: number } = {
    auto: true,
    reseats: 0,
    liftGoal: 0,
    gripGoal: 0,
    lift: 0,
    grip: 0,
    liftRange: [LIFT_DOWN, 0.1],
    gripRange: [0, GRIP],
    firmnessRange: [1.2e4, 8e4],
    firmnessDefault: BALL_PHYSICS.youngModulus,
    setFirmness(youngModulus: number) {
      const [lo, hi] = controls.firmnessRange;
      specimen.body.setMaterial({ youngModulus: Math.min(hi, Math.max(lo, youngModulus)) });
    },
  };

  // Safety net: a ball knocked or thrown out of the gripper's reach (manual release from height,
  // a hard shove with the jaws) is put back in its cradle. Checked on a slow telemetry poll, never
  // per frame.
  let nextCheck = 1;
  let checking = false;
  let strayedAt = -1;
  function checkReach(simTime: number): void {
    if (checking || simTime < nextCheck) return;
    nextCheck = simTime + 0.5;
    checking = true;
    world.readTelemetry()
      .then((tel) => {
        if (world.isDisposed || tel.length === 0) return;
        const c = tel[0].centerOfMass;
        const away = Math.hypot(c[0], c[2]) > OUT_OF_REACH || c[1] < 0;
        if (!away) strayedAt = -1;
        else if (strayedAt < 0) strayedAt = world.simTime;
        else if (world.simTime - strayedAt > 1.2) {
          strayedAt = -1;
          specimen.body.reset();
          controls.reseats++;
        }
      })
      .catch(() => { /* world was torn down mid-read */ })
      .finally(() => { checking = false; });
  }

  function preStep(simTime: number): void {
    checkReach(simTime);
    const dt = Math.max(0, simTime - lastT);
    lastT = simTime;
    if (controls.auto && !wasAuto) cycleStart = simTime; // resume from the top of a cycle
    wasAuto = controls.auto;
    let liftGoal: number;
    let gripGoal: number;
    if (controls.auto) {
      const t = (simTime - cycleStart) % PERIOD;
      liftGoal = liftAt(t);
      gripGoal = gripAt(t);
    } else {
      liftGoal = Math.min(controls.liftRange[1], Math.max(controls.liftRange[0], controls.liftGoal));
      gripGoal = Math.min(controls.gripRange[1], Math.max(controls.gripRange[0], controls.gripGoal));
    }
    // Rate limits sit above the choreography's peak speeds (0.34 m/s lift, 0.18 m/s grip), so they
    // only shape slider jumps and the hand-back to Auto.
    liftCmd = approach(liftCmd, liftGoal, 0.45 * dt);
    gripCmd = approach(gripCmd, gripGoal, 0.25 * dt);
    controls.lift = liftCmd;
    controls.grip = gripCmd;
    lift.setTargetPosition(liftCmd);
    jaws[0].setTargetPosition(gripCmd);
    jaws[1].setTargetPosition(-gripCmd);
  }

  ctx.studio.setBench(0, -0.03, 0.36, 0.27);
  ctx.studio.focus([0, 0.24, -0.04], 0.5);

  return {
    id: 'grasp',
    world,
    view: { position: [0.56, 0.42, 1.12], target: [0, 0.255, -0.04], minDistance: 0.45, maxDistance: 2.6 },
    rigidBindings: kit.rigidBindings,
    softVisuals: kit.softVisuals,
    clock: kit.clock,
    preStep,
    grasp: controls,
    dispose: () => kit.dispose(),
  };
}

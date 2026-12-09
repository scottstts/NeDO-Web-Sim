/**
 * Study 3 — a proof weight and a deep, soft cushion.
 *
 * A blackened-steel weight drops onto a large felted foam cushion and sinks into it (two-way
 * rigid↔soft contact, `nedo_box_on_soft` scaled up and softened). The weight can be picked up
 * with the pointer, carried, and dropped again — onto the cushion or the bench beside it.
 */

import * as THREE from 'three/webgpu';
import {
  ClothPresets,
  createTetBox,
  type GrabHandle,
  type QuatTuple,
  type SoftBodyMaterial,
  type Vec3Tuple,
} from '../../src/index.ts';
import { Assembly, arcPts, block, creased, revolve, roundedBox, tube, turned, type V3 } from './geom.ts';
import { StudyKit, createStudyWorld, type Study, type StudyContext, type StudyGrab } from './study.ts';

// ── datums (metres) ────────────────────────────────────────────────────────────
const PAD_SIZE: Vec3Tuple = [0.44, 0.12, 0.44];
const PAD_CENTER: Vec3Tuple = [0, 0.064, 0];
const PAD_CELLS = [16, 4, 16] as const;
const PAD_CORNER_R = 0.045;
const SKIN_INFLATE = 0.003; // closes the 5 mm contact-barrier stand-off (see grasp.ts)
const PIPING_Y = -0.014; // piping line, relative to the cushion centre
const WEIGHT_HALF: Vec3Tuple = [0.05, 0.04, 0.05];
const WEIGHT_MASS = 1.2; // kg
const WEIGHT_START: Vec3Tuple = [0, 0.3, 0];
const WEIGHT_DRAW = 0.3; // how far the block draws in from shoulder to crown
/** Centre of the lifting knob in the weight's frame: where the pointer takes hold. */
const KNOB_Y = 0.075;
/** Half-extent of the play area: invisible planes keep the weight and cushion on the bench. */
const BOUNDS = 0.52;
const CARRY_MIN_Y = 0.135;
const CARRY_MAX_Y = 0.75;

/** Measured: a 1.2 kg weight sinks ~2 cm into this foam and stays put; 0 inverted tets under misuse. */
const PAD_PHYSICS: SoftBodyMaterial = {
  density: 300,
  youngModulus: 6.5e3,
  poissonRatio: 0.3,
  friction: 0.55,
  lameShift: false,
  strainDamping: 0.003,
};

/**
 * Proof weight: the lower half is exactly the collision box (it is what meets the cushion); above
 * the datum band the block draws in to a smaller crown carrying a brass dial and lifting knob.
 */
function buildWeight(a: Assembly): void {
  const [hx, hy, hz] = WEIGHT_HALF;
  const body = roundedBox(hx, hy, hz, 0.005, 5, 10);
  const p = body.getAttribute('position') as THREE.BufferAttribute;
  const shoulder = -0.004;
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i);
    if (y <= shoulder) continue;
    const t = (y - shoulder) / (hy - shoulder);
    const draw = 1 - WEIGHT_DRAW * Math.pow(t, 1.5);
    p.setXYZ(i, p.getX(i) * draw, y, p.getZ(i) * draw);
  }
  a.add('iron', creased(body, 34));
  // brass datum band let into the four sides, below the shoulder
  a.add('brass', block(hx + 0.0004, 0.0035, hz + 0.0004, 0.003, 4), { at: [0, -0.015, 0] });
  // brass dial on the crown with a turned lifting knob
  const crown = hx * (1 - WEIGHT_DRAW);
  a.add('brass', turned(crown - 0.009, 0.0012, 0.0008, 48), { at: [0, hy + 0.0006, 0] });
  const knob: [number, number][] = [
    [0, 0], [0.012, 0], [0.012, 0.002], [0.0068, 0.0055], [0.0068, 0.0113],
    ...arcPts(0, 0.0215, 0.0125, -0.95, Math.PI / 2, 14),
  ];
  a.add('brassPolished', revolve(knob, 40, 34), { at: [0, hy + 0.0018, 0] });
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
    a.add('steel', turned(0.0024, 0.0008, 0.0005, 14), { at: [x * (crown - 0.006), hy + 0.0008, z * (crown - 0.006)] });
  }
}

/** Plan-view easing of the cushion's corners, shared by the cover and its piping. */
function pillowPlan(x: number, z: number, hx: number, hz: number): [number, number] {
  const u = x / hx, w = z / hz;
  const corner = u * u * w * w; // 0 on the axes → 1 at the corners
  return [x * (1 - 0.09 * corner), z * (1 - 0.09 * corner)];
}

/**
 * Cushion cover: a flat-bottomed pillow whose top is crowned — full height across the middle,
 * drawn down towards the rim — built inside the tet cage so the whole skin has an interior
 * embedding except for the deliberate 2 mm stand-off allowance.
 */
function pillowGeometry(): THREE.BufferGeometry {
  const hx = PAD_SIZE[0] / 2 + SKIN_INFLATE, hy = PAD_SIZE[1] / 2 + SKIN_INFLATE, hz = PAD_SIZE[2] / 2 + SKIN_INFLATE;
  const g = roundedBox(hx, hy, hz, PAD_CORNER_R, 8, 30);
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const [x, z] = pillowPlan(p.getX(i), p.getZ(i), hx, hz);
    let y = p.getY(i);
    const d = Math.pow(Math.pow(Math.abs(x / hx), 4) + Math.pow(Math.abs(z / hz), 4), 0.25);
    // the crown stays full height where the weight can sit and only falls away near the rim
    const rim = Math.min(1, Math.max(0, (d - 0.62) / 0.38));
    const fall = rim * rim * (3 - 2 * rim);
    if (y > PIPING_Y) y = PIPING_Y + (y - PIPING_Y) * (1 - 0.34 * fall);
    p.setXYZ(i, x + PAD_CENTER[0], y + PAD_CENTER[1], z + PAD_CENTER[2]);
  }
  return g;
}

/** Piping cord sewn round the cushion's widest line; it is skinned by the same cage as the cover. */
function pipingGeometry(): THREE.BufferGeometry {
  const hx = PAD_SIZE[0] / 2 + SKIN_INFLATE, hz = PAD_SIZE[2] / 2 + SKIN_INFLATE;
  const r = PAD_CORNER_R;
  const pts: V3[] = [];
  const corners: [number, number, number][] = [[hx - r, -hz + r, -Math.PI / 2], [hx - r, hz - r, 0], [-hx + r, hz - r, Math.PI / 2], [-hx + r, -hz + r, Math.PI]];
  const put = (x0: number, z0: number) => {
    const [x, z] = pillowPlan(x0, z0, hx, hz);
    pts.push([x + PAD_CENTER[0], PIPING_Y + PAD_CENTER[1], z + PAD_CENTER[2]]);
  };
  for (let c = 0; c < 4; c++) {
    const [cx, cz, a0] = corners[c];
    for (let i = 0; i <= 6; i++) {
      const ang = a0 + (i / 6) * (Math.PI / 2);
      put(cx + Math.cos(ang) * r, cz + Math.sin(ang) * r);
    }
    // intermediate points along each straight run keep the spline on the wall
    const next = corners[(c + 1) % 4];
    const a1 = a0 + Math.PI / 2;
    const sx = cx + Math.cos(a1) * r, sz = cz + Math.sin(a1) * r;
    const ex = next[0] + Math.cos(next[2]) * r, ez = next[1] + Math.sin(next[2]) * r;
    for (const t of [0.2, 0.4, 0.6, 0.8]) put(sx + (ex - sx) * t, sz + (ez - sz) * t);
  }
  return tube(pts, 0.0045, 10, true);
}

export async function buildCushion(ctx: StudyContext): Promise<Study> {
  const world = await createStudyWorld(ctx, {
    fixedDt: 1 / 300,
    bodyContactRadius: 0.005,
    bodyContactStiffness: 1e4,
    rigidContactStiffness: 2e4,
  });
  const kit = new StudyKit(ctx, world, 'cushion');
  const m = ctx.mats;
  const slots = { iron: m.iron, brass: m.brass, brassPolished: m.brassPolished, steel: m.steel };

  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6, label: 'bench' });
  // invisible edges of the play area (rigid shapes collide with planes only)
  for (const [nx, nz] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
    world.addCollider({ type: 'plane', normal: [nx, 0, nz], offset: -BOUNDS, friction: 0.3, label: 'bound' });
  }

  // ── cushion: 16×4×16 tet cage under a pillowed, piped cover ───────────────
  const cage = createTetBox({ size: PAD_SIZE, cells: PAD_CELLS, center: PAD_CENTER });
  const pad = kit.addSoftSkin({
    cage,
    physics: PAD_PHYSICS,
    skin: pillowGeometry(),
    material: m.cushion,
    label: 'felt cushion',
    extras: [{ skin: pipingGeometry(), material: m.cord, label: 'cushion piping' }],
  });

  // ── proof weight ─────────────────────────────────────────────────────────
  const weight = world.addRigidBody({
    position: WEIGHT_START,
    mass: WEIGHT_MASS,
    angularDamping: 0.25,
    shapes: [{ type: 'box', halfExtents: WEIGHT_HALF, friction: 0.22 }],
    label: 'proof-weight',
  });
  const wa = new Assembly();
  buildWeight(wa);
  const weightVisual = wa.build(slots, 'proof-weight');
  kit.bindRigid(weight, weightVisual);

  // ── pointer hold ─────────────────────────────────────────────────────────
  // Enabling or adding a joint at run time rebuilds the rigid topology, so the hold is made through
  // the deformable side instead, which can be grabbed live: a tiny, never-rendered cloth triangle is
  // permanently attached (two-way) to three points around the knob, and picking the weight up simply
  // grabs that triangle's vertices. The pull reaches the weight through the attachments, entirely on
  // the GPU, with no readback in the loop.
  const TR = 0.018;
  const hold: Vec3Tuple[] = [[TR, KNOB_Y, 0], [-TR / 2, KNOB_Y, TR * 0.866], [-TR / 2, KNOB_Y, -TR * 0.866]];
  const tetherRest = new Float32Array(9);
  hold.forEach((l, i) => {
    tetherRest[i * 3] = WEIGHT_START[0] + l[0];
    tetherRest[i * 3 + 1] = WEIGHT_START[1] + l[1];
    tetherRest[i * 3 + 2] = WEIGHT_START[2] + l[2];
  });
  const tether = world.addCloth({
    positions: tetherRest,
    triangles: new Uint32Array([0, 1, 2]),
    material: { ...ClothPresets.canvas, density: 2.0 },
    selfContact: false,
    label: 'hold tether',
  });
  hold.forEach((l, i) => world.addAttachment({ body: weight, deformable: tether, vertexIndex: i, localPoint: l, stiffness: 1e4, damping: 5 }));

  let handles: GrabHandle[] = [];
  const target: [number, number, number] = [0, 0, 0];
  const knobWorld = new THREE.Vector3();
  const grab: StudyGrab = {
    targets: [weightVisual],
    anchor(out: THREE.Vector3): THREE.Vector3 {
      return weightVisual.localToWorld(out.set(0, KNOB_Y, 0));
    },
    begin(): void {
      if (handles.length > 0) return;
      grab.anchor(knobWorld);
      // three springs share the load: together ≈ 450 N/m, each capped a little above the weight
      handles = hold.map((l, i) =>
        tether.grab(i, [knobWorld.x + l[0], knobWorld.y, knobWorld.z + l[2]], { stiffness: 150, maxForce: WEIGHT_MASS * 9.81 + 4, damping: 2 }),
      );
    },
    move(p: THREE.Vector3): void {
      const x = Math.min(BOUNDS - 0.08, Math.max(-BOUNDS + 0.08, p.x));
      const y = Math.min(CARRY_MAX_Y, Math.max(CARRY_MIN_Y, p.y));
      const z = Math.min(BOUNDS - 0.08, Math.max(-BOUNDS + 0.08, p.z));
      for (let i = 0; i < handles.length; i++) {
        target[0] = x + hold[i][0];
        target[1] = y;
        target[2] = z + hold[i][2];
        handles[i].setTarget(target);
      }
    },
    end(): void {
      for (const h of handles) h.release();
      handles = [];
    },
  };

  const ZERO: Vec3Tuple = [0, 0, 0];
  const IDENTITY: QuatTuple = [0, 0, 0, 1];
  function drop(): void {
    grab.end();
    pad.body.reset();
    tether.reset();
    weight.setTransform(WEIGHT_START, IDENTITY);
    weight.setVelocity(ZERO, ZERO);
    ctx.notifyTeleport();
  }

  ctx.studio.setBench(0, 0, BOUNDS + 0.04, BOUNDS + 0.04);
  ctx.studio.focus([0, 0.2, 0], 0.85);

  return {
    id: 'cushion',
    world,
    view: { position: [0.82, 0.62, 1.3], target: [0, 0.13, 0], minDistance: 0.6, maxDistance: 4 },
    rigidBindings: kit.rigidBindings,
    softVisuals: kit.softVisuals,
    preStep() {},
    drop,
    grab,
    dispose: () => {
      grab.end();
      kit.dispose();
    },
  };
}

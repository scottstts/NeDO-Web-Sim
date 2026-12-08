import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  ConfigValidationError,
  SoftBodyPresets,
  createClothGrid,
  createTetBox,
  createWorld,
} from '../../src/index.ts';
import { quatRotate } from '../../src/core/cpu/rigidRef.ts';

describe('World CPU-ref NeDORigid + Articulations + Two-Way Coupling', () => {
  it('throws actionable ConfigValidationError when calling addRigidBody without rigid enabled', async () => {
    const world = await createWorld({ backend: 'cpu-ref' });
    expect(() => world.addRigidBody({})).toThrow(ConfigValidationError);
    world.dispose();
  });

  it('simulates a 3-link revolute articulated chain with tight joint anchors (<5 mm)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 240,
      rigid: { iterations: 10 },
    });

    const hx = 0.1;
    const hy = 0.025;
    const links = [];
    let prev = null;
    for (let i = 0; i < 3; i++) {
      const link = world.addRigidBody({
        position: [hx + 2 * hx * i, 1.5, 0],
        shapes: [{ type: 'box', halfExtents: [hx, hy, hy] }],
        density: 1000,
      });
      world.addJoint({
        type: 'revolute',
        parent: prev,
        child: link,
        axis: i % 2 === 0 ? [0, 0, 1] : [0, 0.7071, 0.7071],
        parentAnchor: prev === null ? [0, 1.5, 0] : [hx, 0, 0],
        childAnchor: [-hx, 0, 0],
      });
      links.push(link);
      prev = link;
    }

    world.step(80); // 1/3 s swing
    expect(world.getStats().rigidBodyCount).toBe(3);
    expect(world.getStats().jointCount).toBe(3);

    // Last link must swing down below pivot height 1.5 m
    const tipPos = links[2].getPosition();
    expect(Number.isFinite(tipPos[1])).toBe(true);
    expect(tipPos[1]).toBeLessThan(1.42);

    // Check joint anchor gap between link 0 and link 1, and link 1 and link 2
    for (let i = 0; i < 2; i++) {
      const pPos = links[i].getPosition();
      const pRot = links[i].getRotation();
      const cPos = links[i + 1].getPosition();
      const cRot = links[i + 1].getRotation();
      const aP = quatRotate(pRot, [hx, 0, 0]);
      const aC = quatRotate(cRot, [-hx, 0, 0]);
      const gap = Math.hypot(
        pPos[0] + aP[0] - (cPos[0] + aC[0]),
        pPos[1] + aP[1] - (cPos[1] + aC[1]),
        pPos[2] + aP[2] - (cPos[2] + aC[2]),
      );
      expect(gap).toBeLessThan(5e-3);
    }

    world.dispose();
  });

  it('lands a dynamic rigid box onto a static ground plane without tunneling', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 240,
      rigid: { iterations: 10, contactStiffness: 3e4 },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
    const box = world.addRigidBody({
      position: [0, 0.25, 0],
      shapes: [{ type: 'box', halfExtents: [0.06, 0.05, 0.06], friction: 0.6 }],
      density: 800,
    });

    world.step(120); // 0.5 s
    const p = box.getPosition();
    expect(Number.isFinite(p[1])).toBe(true);
    // Box half-height is 0.05 + margin 0.0025 => resting COM near 0.05 m
    expect(p[1]).toBeGreaterThan(0.035);
    expect(p[1]).toBeLessThan(0.08);
    world.dispose();
  });

  it('couples a driven prismatic rigid body and cloth attachment with a deformable body', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 300,
      solverIterations: 5,
      contact: { dat: false, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 5000 },
      rigid: { iterations: 10 },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

    // Soft tet cube on ground + dynamic rigid box above it
    const tetMesh = createTetBox({ size: [0.1, 0.08, 0.1], cells: [2, 2, 2], center: [0, 0.044, 0] });
    const soft = world.addSoftBody({
      positions: tetMesh.positions,
      tetrahedra: tetMesh.tetrahedra,
      material: SoftBodyPresets.rubber,
    });
    const heavyBox = world.addRigidBody({
      position: [0, 0.13, 0],
      mass: 0.4,
      shapes: [{ type: 'box', halfExtents: [0.045, 0.035, 0.045], friction: 0.6 }],
    });

    // Small cloth attached to a prismatic slider lifted by drive
    const clothMesh = createClothGrid({ width: 0.15, height: 0.15, segmentsX: 2, segmentsY: 2, center: [0.5, 0.5, 0] });
    const cloth = world.addCloth({
      positions: clothMesh.positions,
      triangles: clothMesh.triangles,
      material: ClothPresets.cotton,
    });
    const slider = world.addRigidBody({
      position: [0.5, 0.5, 0],
      mass: 0.5,
      shapes: [{ type: 'sphere', radius: 0.02 }],
    });
    const liftJoint = world.addJoint({
      type: 'prismatic',
      parent: null,
      child: slider,
      axis: [0, 1, 0],
      parentAnchor: [0.5, 0.5, 0],
      childAnchor: [0, 0, 0],
      driveStiffness: 3000,
      driveDamping: 30,
      targetPosition: 0.12,
    });
    world.addAttachment({ body: slider, deformable: cloth, vertexIndex: 0, stiffness: 5000 });
    world.addAttachment({ body: slider, deformable: cloth, vertexIndex: 2, stiffness: 5000 });

    world.step(60); // 0.2 s
    const boxPos = heavyBox.getPosition();
    expect(Number.isFinite(boxPos[1])).toBe(true);
    // Box should be supported by soft block above ground
    expect(boxPos[1]).toBeGreaterThan(0.06);

    const sliderPos = slider.getPosition();
    // Prismatic drive lifts slider upward toward y = 0.62
    expect(sliderPos[1]).toBeGreaterThan(0.55);
    const clothPos = await cloth.readPositions();
    // Attached corner 0 should follow slider upward!
    expect(clothPos[1]).toBeGreaterThan(0.54);
    const softPos = await soft.readPositions();
    expect(Number.isFinite(softPos[0])).toBe(true);

    liftJoint.setTargetPosition(0.0);
    world.step(10);
    world.dispose();
  });

  it('applies exponential angularDamping and rejects negative angularDamping', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 240,
      rigid: { iterations: 10 },
    });

    expect(() => world.addRigidBody({ angularDamping: -0.1 })).toThrow(ConfigValidationError);

    const w0 = 6.0;
    const damp = 2.0;
    const undamped = world.addRigidBody({
      position: [-0.5, 0, 0],
      angularVelocity: [0, w0, 0],
      angularDamping: 0,
      shapes: [{ type: 'box', halfExtents: [0.05, 0.05, 0.05] }],
    });
    const damped = world.addRigidBody({
      position: [0.5, 0, 0],
      angularVelocity: [0, w0, 0],
      angularDamping: damp,
      shapes: [{ type: 'box', halfExtents: [0.05, 0.05, 0.05] }],
    });

    world.step(120); // t = 0.5 s
    const wUndamped = undamped.getAngularVelocity()[1];
    const wDamped = damped.getAngularVelocity()[1];
    const expected = w0 * Math.exp(-damp * 0.5);
    expect(Math.abs(wUndamped - w0)).toBeLessThan(0.05);
    expect(Math.abs(wDamped - expected)).toBeLessThan(0.15);
    expect(wDamped).toBeLessThan(wUndamped * 0.5);

    const diag = await world.readDiagnostics();
    expect(diag.nanDetected).toBe(false);
    expect(diag.rigidReadbackStepCount).toBe(120);
    expect(diag.rigidReadbackSimTime).toBeCloseTo(0.5, 6);
    world.dispose();
  });

  it('preserves kinematic RigidBody velocity across setTransform() and reports rigid diagnostics', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 200,
      rigid: { iterations: 8 },
    });

    const pusher = world.addRigidBody({
      position: [0, 0.5, 0],
      kinematic: true,
      shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.2], friction: 0.8 }],
    });
    const speedX = 1.2;
    const dt = 1 / 200;
    for (let s = 1; s <= 10; s++) {
      pusher.setTransform([speedX * s * dt, 0.5, 0]);
      world.step(1);
    }
    const v = pusher.getLinearVelocity();
    expect(Math.abs(v[0] - speedX)).toBeLessThan(1e-3);
    expect(Math.abs(v[1])).toBeLessThan(1e-4);

    // Holding pose still on next step must drop velocity back to 0
    world.step(1);
    expect(Math.hypot(...pusher.getLinearVelocity())).toBeLessThan(1e-4);

    const diag = await world.readDiagnostics();
    expect(diag.nanDetected).toBe(false);
    expect(diag.rigidReadbackStepCount).toBe(11);
    world.dispose();
  });
});

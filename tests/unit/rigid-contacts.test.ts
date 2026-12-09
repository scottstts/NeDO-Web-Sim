import { describe, expect, it } from 'vitest';
import { ConfigValidationError, createWorld } from '../../src/index.ts';
import {
  accumulateRigidContactsCpu,
  detectRigidContactsCpu,
  evalRigidContactNormalEnergyCpu,
  narrowPrimitivePair,
  type CpuRigidContact,
} from '../../src/core/cpu/rigidContacts.ts';
import {
  quatFromAxisAngle,
  quatMul,
  quatNormalize,
  quatRotate,
  SHAPE_TYPE_BOX,
  SHAPE_TYPE_CAPSULE,
  SHAPE_TYPE_SPHERE,
  type CpuRigidScene,
} from '../../src/core/cpu/rigidRef.ts';
import { createRigidHistory } from '../../src/core/cpu/rigidRef.ts';
import { buildMeshGraphCSR } from '../../src/core/mesh/topology.ts';

function makeTwoBodyScene(): CpuRigidScene {
  const B = 2;
  return {
    numBodies: B,
    numObjects: B,
    numGroups: 1,
    bodyPos: new Float32Array([0, 0, 0, 0.35, 0.25, -0.1]),
    bodyRot: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
    bodyPosPrev: new Float32Array([0, 0, 0, 0.35, 0.25, -0.1]),
    bodyRotPrev: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
    bodyPosRest: new Float32Array([0, 0, 0, 0.35, 0.25, -0.1]),
    bodyRotRest: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
    bodyLinVel: new Float32Array(B * 3),
    bodyAngVel: new Float32Array(B * 3),
    bodyExtForce: new Float32Array(B * 3),
    bodyExtTorque: new Float32Array(B * 3),
    bodyCom: new Float32Array([0.05, -0.02, 0.03, -0.04, 0.01, 0.02]),
    bodyMass: new Float32Array([1, 1]),
    bodyInvMass: new Float32Array([1, 1]),
    bodyInertia: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
    bodyInvInertia: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
    bodyAngDamping: new Float32Array([0, 0]),
    bodyKinematic: new Uint8Array([0, 0]),
    bodyCollisionGroup: new Uint16Array([0xffff, 0xffff]),
    bodyCollisionMask: new Uint16Array([0xffff, 0xffff]),
    bodyObject: new Int32Array([0, 1]),
    bodyGroup: new Int32Array([0, 0]),
    adaptiveScale: new Float32Array([1, 1]),
    graph: buildMeshGraphCSR(new Uint32Array(0), B),
    excludedBodyPairs: buildMeshGraphCSR(new Uint32Array(0), B),
    rigidContactEnabled: true,
    contactDetectionMargin: 0.01,
    activeContacts: [],
    joints: [],
    shapes: [],
    attachments: [],
    history: createRigidHistory(B, 1, {
      version: 2,
      modelKind: 'rigid',
      hiddenDim: 64,
      inputDim: 78,
      outputDim: 6,
      scaleDim: 2,
      historyWindow: 5,
      scaleCarryRatio: 0.25,
      initialLogScale: new Float32Array([-3, -3]),
      tensors: {},
    } as never),
    historyAtStepStart: 'carry',
    scaleCarryRatio: 0.25,
    bodyInertiaPos: new Float32Array(B * 3),
    bodyInertiaRot: new Float32Array(B * 4),
    bodyForces: new Float32Array(B * 3),
    bodyTorques: new Float32Array(B * 3),
    gradBodyFrame: new Float32Array(B * 6),
  };
}

describe('Rigid-rigid contact narrowphase & Newton body_body_contact math', () => {
  it('matches central finite differences of normal penalty energy for force & torque (<1e-4)', () => {
    const scene = makeTwoBodyScene();
    const q0 = quatNormalize([0.2, -0.35, 0.15, 0.9]);
    const q1 = quatNormalize([-0.15, 0.25, 0.3, 0.91]);
    scene.bodyRot.set(q0, 0);
    scene.bodyRot.set(q1, 4);
    scene.bodyRotPrev.set(scene.bodyRot);

    const nLen = Math.hypot(0.6, 0.7, -0.38729833);
    const contact: CpuRigidContact = {
      body0: 0,
      body1: 1,
      colliderIndex: 0,
      point0: [0.18, 0.12, -0.07],
      point1: [-0.14, -0.09, 0.11],
      offset0: [0, 0, 0],
      offset1: [0, 0, 0],
      margin0: 0.12,
      margin1: 0.14,
      normal: [0.6 / nLen, 0.7 / nLen, -0.38729833 / nLen],
      friction: 0.0, // isolate pure conservative normal penalty
      ke: 25_000,
      kd: 0.0,
    };

    const baseU = evalRigidContactNormalEnergyCpu(scene, contact);
    expect(baseU).toBeGreaterThan(0);

    scene.bodyForces.fill(0);
    scene.bodyTorques.fill(0);
    accumulateRigidContactsCpu(scene, [contact], [], 1 / 240, 0.01);

    // Newton's 3rd law: F0 + F1 == 0
    for (let c = 0; c < 3; c++) {
      expect(scene.bodyForces[c] + scene.bodyForces[3 + c]).toBeCloseTo(0, 6);
    }

    // Central FD w.r.t. COM translation and world rotation about COM in f64
    const eps = 1e-6;
    const basePos: [[number, number, number], [number, number, number]] = [
      [scene.bodyPos[0], scene.bodyPos[1], scene.bodyPos[2]],
      [scene.bodyPos[3], scene.bodyPos[4], scene.bodyPos[5]],
    ];
    const baseRot: [[number, number, number, number], [number, number, number, number]] = [
      [scene.bodyRot[0], scene.bodyRot[1], scene.bodyRot[2], scene.bodyRot[3]],
      [scene.bodyRot[4], scene.bodyRot[5], scene.bodyRot[6], scene.bodyRot[7]],
    ];
    for (let b = 0; b < 2; b++) {
      const com: [number, number, number] = [
        scene.bodyCom[b * 3],
        scene.bodyCom[b * 3 + 1],
        scene.bodyCom[b * 3 + 2],
      ];

      // Translational FD: force = -dU/dp
      for (let c = 0; c < 3; c++) {
        const pPlus: [[number, number, number], [number, number, number]] = [
          [...basePos[0]],
          [...basePos[1]],
        ];
        const pMinus: [[number, number, number], [number, number, number]] = [
          [...basePos[0]],
          [...basePos[1]],
        ];
        pPlus[b][c] += eps;
        pMinus[b][c] -= eps;
        const uPlus = evalRigidContactNormalEnergyCpu(scene, contact, pPlus, baseRot);
        const uMinus = evalRigidContactNormalEnergyCpu(scene, contact, pMinus, baseRot);

        const fdForce = -(uPlus - uMinus) / (2 * eps);
        const anaForce = scene.bodyForces[b * 3 + c];
        const relErr = Math.abs(fdForce - anaForce) / Math.max(1, Math.abs(fdForce));
        expect(relErr).toBeLessThan(1e-5);
      }

      // Rotational FD about COM: torque = -dU/dtheta
      // Rotating body about COM by dq keeps COM fixed in world: p' = comW - R(dq*q)*comLocal
      const evalRot = (axisIdx: number, angle: number) => {
        const ax: [number, number, number] = [0, 0, 0];
        ax[axisIdx] = 1;
        const dq = quatFromAxisAngle(ax, angle);
        const qOrig = baseRot[b];
        const qNew = quatNormalize(quatMul(dq, qOrig));
        const rOld = quatRotate(qOrig, com);
        const comW: [number, number, number] = [basePos[b][0] + rOld[0], basePos[b][1] + rOld[1], basePos[b][2] + rOld[2]];
        const rNew = quatRotate(qNew, com);
        const pMut: [[number, number, number], [number, number, number]] = [[...basePos[0]], [...basePos[1]]];
        const qMut: [[number, number, number, number], [number, number, number, number]] = [[...baseRot[0]], [...baseRot[1]]];
        pMut[b] = [comW[0] - rNew[0], comW[1] - rNew[1], comW[2] - rNew[2]];
        qMut[b] = qNew;
        return evalRigidContactNormalEnergyCpu(scene, contact, pMut, qMut);
      };

      for (let c = 0; c < 3; c++) {
        const uPlus = evalRot(c, eps);
        const uMinus = evalRot(c, -eps);
        const fdTorque = -(uPlus - uMinus) / (2 * eps);
        const anaTorque = scene.bodyTorques[b * 3 + c];
        const relErr = Math.abs(fdTorque - anaTorque) / Math.max(1, Math.abs(fdTorque));
        expect(relErr).toBeLessThan(1e-5);
      }
    }
  });

  it('produces exact contact manifolds for all 6 primitive pairs (sphere, capsule, box)', () => {
    const idQ: [number, number, number, number] = [0, 0, 0, 1];
    const q90Z = quatFromAxisAngle([0, 0, 1], Math.PI / 2);

    // 1. Sphere-Sphere
    const ss: Array<{ p0W: [number, number, number]; p1W: [number, number, number]; normal: [number, number, number] }> = [];
    narrowPrimitivePair(SHAPE_TYPE_SPHERE, [0, 0, 0], idQ, [0.5, 0, 0], SHAPE_TYPE_SPHERE, [0, 0.9, 0], idQ, [0.5, 0, 0], 0.01, ss);
    expect(ss).toHaveLength(1);
    expect(ss[0].normal[1]).toBeCloseTo(1, 5);

    // 2. Sphere-Capsule (and reverse order)
    const sc: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_SPHERE, [0.35, 0.1, 0], idQ, [0.2, 0, 0], SHAPE_TYPE_CAPSULE, [0, 0, 0], idQ, [0.2, 0.4, 0], 0.01, sc);
    expect(sc).toHaveLength(1);
    expect(sc[0].normal[0]).toBeCloseTo(-1, 5); // points Sphere (x=0.35) -> Capsule (x=0)
    const cs: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_CAPSULE, [0, 0, 0], idQ, [0.2, 0.4, 0], SHAPE_TYPE_SPHERE, [0.35, 0.1, 0], idQ, [0.2, 0, 0], 0.01, cs);
    expect(cs).toHaveLength(1);
    expect(cs[0].normal[0]).toBeCloseTo(1, 5);

    // 3. Sphere-Box (outside & deeply inside)
    const sbOut: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_SPHERE, [0, 0.65, 0], idQ, [0.2, 0, 0], SHAPE_TYPE_BOX, [0, 0, 0], idQ, [0.5, 0.5, 0.5], 0.01, sbOut);
    expect(sbOut).toHaveLength(1);
    expect(sbOut[0].normal[1]).toBeCloseTo(-1, 5); // Sphere -> Box
    expect(sbOut[0].p1W[1]).toBeCloseTo(0.5, 5);

    const sbIn: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_SPHERE, [0, 0.42, 0], idQ, [0.2, 0, 0], SHAPE_TYPE_BOX, [0, 0, 0], idQ, [0.5, 0.5, 0.5], 0.01, sbIn);
    expect(sbIn).toHaveLength(1);
    expect(sbIn[0].normal[1]).toBeCloseTo(-1, 5); // Still Sphere -> Box so force pushes sphere UP!
    expect(sbIn[0].p1W[1]).toBeCloseTo(0.5, 5);

    // 4. Capsule-Capsule (parallel -> 2 contacts, crossed -> 1 contact)
    const ccPar: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_CAPSULE, [0, 0, 0], q90Z, [0.15, 0.5, 0], SHAPE_TYPE_CAPSULE, [0, 0.28, 0], q90Z, [0.15, 0.5, 0], 0.01, ccPar);
    expect(ccPar).toHaveLength(2);
    expect(ccPar[0].normal[1]).toBeCloseTo(1, 5);
    expect(Math.abs(ccPar[0].p0W[0] - ccPar[1].p0W[0])).toBeGreaterThan(0.8);

    const ccCross: typeof ss = [];
    const q90X = quatFromAxisAngle([1, 0, 0], Math.PI / 2);
    narrowPrimitivePair(SHAPE_TYPE_CAPSULE, [0, 0, 0], q90Z, [0.15, 0.5, 0], SHAPE_TYPE_CAPSULE, [0, 0.28, 0], q90X, [0.15, 0.5, 0], 0.01, ccCross);
    expect(ccCross).toHaveLength(1);
    expect(ccCross[0].normal[1]).toBeCloseTo(1, 5);

    // 5. Capsule-Box (flat on top face -> 2 contacts)
    const cbFlat: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_CAPSULE, [0, 0.68, 0], q90Z, [0.2, 0.3, 0], SHAPE_TYPE_BOX, [0, 0, 0], idQ, [0.5, 0.5, 0.5], 0.01, cbFlat);
    expect(cbFlat).toHaveLength(2);
    expect(cbFlat[0].normal[1]).toBeCloseTo(-1, 5);
    expect(Math.abs(cbFlat[0].p0W[0] - cbFlat[1].p0W[0])).toBeGreaterThan(0.5);

    // 6. Box-Box: axis-aligned stack -> 4 face contacts
    const bbFace: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_BOX, [0, 0, 0], idQ, [0.5, 0.5, 0.5], SHAPE_TYPE_BOX, [0, 0.99, 0], idQ, [0.5, 0.5, 0.5], 0.01, bbFace);
    expect(bbFace).toHaveLength(4);
    for (const c of bbFace) {
      expect(c.normal[1]).toBeCloseTo(1, 5);
      expect(c.p0W[1]).toBeCloseTo(0.5, 5);
      expect(c.p1W[1]).toBeCloseTo(0.49, 5);
    }

    // 6b. Box-Box: 45-deg yaw rotated stack -> 4 reduced face contacts
    const q45Y = quatFromAxisAngle([0, 1, 0], Math.PI / 4);
    const bbRot: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_BOX, [0, 0, 0], idQ, [0.5, 0.5, 0.5], SHAPE_TYPE_BOX, [0, 0.99, 0], q45Y, [0.5, 0.5, 0.5], 0.01, bbRot);
    expect(bbRot).toHaveLength(4);
    for (const c of bbRot) {
      expect(c.normal[1]).toBeCloseTo(1, 5);
    }

    // 6c. Box-Box: edge-edge contact (two diamond-tilted boxes meeting at crossed edges)
    const qTiltX = quatFromAxisAngle([1, 0, 0], Math.PI / 4);
    const qTiltZ = quatFromAxisAngle([0, 0, 1], Math.PI / 4);
    const edgeH = Math.SQRT2 * 0.5; // ~0.7071
    const bbEdge: typeof ss = [];
    narrowPrimitivePair(SHAPE_TYPE_BOX, [0, 0, 0], qTiltX, [0.5, 0.5, 0.5], SHAPE_TYPE_BOX, [0, 2 * edgeH - 0.02, 0], qTiltZ, [0.5, 0.5, 0.5], 0.01, bbEdge);
    expect(bbEdge).toHaveLength(1);
    expect(bbEdge[0].normal[1]).toBeCloseTo(1, 4);
  });

  it('respects collideConnected, collisionGroup/collisionMask, and detects rigid vs analytic colliders', () => {
    const scene = makeTwoBodyScene();
    scene.bodyPos.set([0, 0.5, 0], 0);
    scene.bodyPos.set([0, 0.95, 0], 3);
    scene.shapes = [
      { bodyIndex: 0, type: SHAPE_TYPE_BOX, localPos: [0, 0, 0], localRot: [0, 0, 0, 1], extents: [0.25, 0.25, 0.25], friction: 0.5, ke: 30000, kd: 0, margin: 0.0025 },
      { bodyIndex: 1, type: SHAPE_TYPE_BOX, localPos: [0, 0, 0], localRot: [0, 0, 0, 1], extents: [0.25, 0.25, 0.25], friction: 0.5, ke: 30000, kd: 0, margin: 0.0025 },
    ];

    // Unfiltered -> 4 box-box contacts
    expect(detectRigidContactsCpu(scene, [], 0.01).length).toBe(4);

    // Joint exclusion (collideConnected = false) -> 0 contacts
    scene.excludedBodyPairs = buildMeshGraphCSR(new Uint32Array([0, 1]), 2);
    expect(detectRigidContactsCpu(scene, [], 0.01).length).toBe(0);

    // Re-enable pair, test collisionGroup/collisionMask mismatch
    scene.excludedBodyPairs = buildMeshGraphCSR(new Uint32Array(0), 2);
    scene.bodyCollisionGroup[0] = 0x0001;
    scene.bodyCollisionMask[0] = 0x0001;
    scene.bodyCollisionGroup[1] = 0x0002;
    scene.bodyCollisionMask[1] = 0x0002;
    expect(detectRigidContactsCpu(scene, [], 0.01).length).toBe(0);

    // Matching mask -> 4 contacts again
    scene.bodyCollisionMask[0] = 0x0003;
    scene.bodyCollisionMask[1] = 0x0003;
    expect(detectRigidContactsCpu(scene, [], 0.01).length).toBe(4);

    // Non-plane analytic cylinder collider underneath body 0
    const cylContacts = detectRigidContactsCpu(
      scene,
      [
        {
          type: 'cylinder',
          enabled: true,
          friction: 0.6,
          p0: [0, 0.1, 0],
          p1: [0.16, 0, 0], // halfHeight = 0.16 -> top at y=0.26, body 0 bottom at y=0.25
          prevP0: [0, 0.1, 0],
          prevP1: [0.16, 0, 0],
          quat: [0, 0, 0, 1],
          prevQuat: [0, 0, 0, 1],
          radius: 0.3,
        },
      ],
      0.01,
    );
    const fromCyl = cylContacts.filter((c) => c.body0 === -1);
    expect(fromCyl.length).toBeGreaterThanOrEqual(1);
    expect(fromCyl[0].normal[1]).toBeCloseTo(1, 4);
  });

  it('simulates a stable 5-box stack (upstream nedo_box_stack) and RigidBody.reset() on CPU reference', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      gravity: [0, -9.81, 0],
      rigid: {
        iterations: 10,
        contactStiffness: 50_000,
        contactDamping: 50,
        contactMargin: 0.0025,
      },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

    const hx = 0.15, hy = 0.10, hz = 0.15;
    const boxes = [];
    for (let i = 0; i < 5; i++) {
      boxes.push(
        world.addRigidBody({
          position: [i * 0.005, hy + 0.0025 + i * (2 * hy + 0.006), 0],
          density: 500,
          angularDamping: 0.2,
          shapes: [{ type: 'box', halfExtents: [hx, hy, hz], friction: 0.8 }],
        }),
      );
    }

    world.step(180); // 0.75 s

    const diag = await world.readDiagnostics();
    expect(diag.nanDetected).toBe(false);
    expect(diag.activeRigidContacts).toBeGreaterThanOrEqual(8);

    // Check monotonic vertical stack order and no floor tunneling
    const ys = boxes.map((b) => b.getPosition()[1]);
    expect(ys[0]).toBeGreaterThan(hy * 0.75);
    expect(ys[0]).toBeLessThan(hy * 1.3);
    for (let i = 1; i < 5; i++) {
      expect(ys[i] - ys[i - 1]).toBeGreaterThan(2 * hy * 0.85);
      expect(ys[i] - ys[i - 1]).toBeLessThan(2 * hy * 1.25);
    }
    // Stack should be well-settled
    for (const b of boxes) {
      const v = b.getLinearVelocity();
      expect(Math.hypot(v[0], v[1], v[2])).toBeLessThan(0.5);
    }

    // Verify RigidBody.reset() restores initial pose & zero velocity
    boxes[4].reset([1.5, 2.0, -0.5], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0]);
    expect(boxes[4].getPosition()).toEqual([1.5, 2.0, -0.5]);
    expect(boxes[4].getLinearVelocity()).toEqual([0, 0, 0]);

    // Validation checks on invalid collisionGroup / contactCapacity
    expect(() =>
      world.addRigidBody({ collisionGroup: -1 }),
    ).toThrow(ConfigValidationError);
    expect(() =>
      world.addRigidBody({ collisionMask: 0x10000 }),
    ).toThrow(ConfigValidationError);

    world.dispose();
  });
});

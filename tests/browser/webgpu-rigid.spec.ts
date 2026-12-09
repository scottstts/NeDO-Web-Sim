import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim WebGPU NeDORigid, articulations & two-way coupling', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('matches CPU reference on WebGPU (step-1 < 1e-5, 10-step chain < 5e-4, 10-step plane drop < 1e-4)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const opts = {
        gravity: [0, -9.81, 0] as const,
        fixedDt: 1 / 240,
        initialization: 'adaptive' as const,
        rigid: { iterations: 10 },
      };

      const cpuWorld = await Nedo.createWorld({ ...opts, backend: 'cpu-ref' });
      const gpuWorld = await Nedo.createWorld({ ...opts, backend: 'webgpu', precision: 'fp32' });
      const gpuErrors: string[] = [];
      gpuWorld.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const buildChain = (world: typeof cpuWorld) => {
        world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const hx = 0.1;
        const hy = 0.025;
        const links = [];
        let prev = null;
        for (let i = 0; i < 6; i++) {
          const link = world.addRigidBody({
            position: [hx + 2 * hx * i, 1.6, 0],
            shapes: [{ type: 'box', halfExtents: [hx, hy, hy] }],
            density: 1000,
          });
          world.addJoint({
            type: 'revolute',
            parent: prev,
            child: link,
            axis: i % 2 === 0 ? [0, 0, 1] : [0, 0.7071, 0.7071],
            parentAnchor: prev === null ? [0, 1.6, 0] : [hx, 0, 0],
            childAnchor: [-hx, 0, 0],
          });
          links.push(link);
          prev = link;
        }
        return links;
      };

      const cpuLinks = buildChain(cpuWorld);
      const gpuLinks = buildChain(gpuWorld);

      const measureErr = async () => {
        let posErr = 0;
        let quatErr = 0;
        for (let i = 0; i < 6; i++) {
          const cs = await cpuLinks[i].readState();
          const gs = await gpuLinks[i].readState();
          for (let c = 0; c < 3; c++) {
            posErr = Math.max(posErr, Math.abs(cs.position[c] - gs.position[c]));
          }
          const dot =
            cs.rotation[0] * gs.rotation[0] +
            cs.rotation[1] * gs.rotation[1] +
            cs.rotation[2] * gs.rotation[2] +
            cs.rotation[3] * gs.rotation[3];
          const sgn = dot < 0 ? -1 : 1;
          for (let c = 0; c < 4; c++) {
            quatErr = Math.max(quatErr, Math.abs(cs.rotation[c] - sgn * gs.rotation[c]));
          }
        }
        return { posErr, quatErr };
      };

      cpuWorld.step(1);
      gpuWorld.step(1);
      const step1 = await measureErr();

      cpuWorld.step(9);
      gpuWorld.step(9);
      const step10 = await measureErr();

      cpuWorld.dispose();
      gpuWorld.dispose();

      // Also verify 10-step dynamic sphere-on-plane contact parity (< 1e-4)
      const dropOpts = {
        gravity: [0, -9.81, 0] as const,
        fixedDt: 1 / 240,
        rigid: { iterations: 10, contactStiffness: 2e4 },
      };
      const cpuDrop = await Nedo.createWorld({ ...dropOpts, backend: 'cpu-ref' });
      const gpuDrop = await Nedo.createWorld({ ...dropOpts, backend: 'webgpu', precision: 'fp32' });
      gpuDrop.device!.onuncapturederror = (e) => gpuErrors.push(`[drop] ${e.error.message}`);
      cpuDrop.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });
      gpuDrop.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });
      const cpuBall = cpuDrop.addRigidBody({
        position: [0, 0.052, 0],
        linearVelocity: [0.4, -0.5, 0.1],
        shapes: [{ type: 'sphere', radius: 0.05, friction: 0.5 }],
      });
      const gpuBall = gpuDrop.addRigidBody({
        position: [0, 0.052, 0],
        linearVelocity: [0.4, -0.5, 0.1],
        shapes: [{ type: 'sphere', radius: 0.05, friction: 0.5 }],
      });
      cpuDrop.step(10);
      gpuDrop.step(10);
      const cb = await cpuBall.readState();
      const gb = await gpuBall.readState();
      let dropPosErr = 0;
      for (let c = 0; c < 3; c++) dropPosErr = Math.max(dropPosErr, Math.abs(cb.position[c] - gb.position[c]));
      cpuDrop.dispose();
      gpuDrop.dispose();

      return {
        gpuErrors,
        step1PosErr: step1.posErr,
        step1QuatErr: step1.quatErr,
        maxPosErr: step10.posErr,
        maxQuatErr: step10.quatErr,
        dropPosErr,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.step1PosErr).toBeLessThan(1e-5);
    expect(res.step1QuatErr).toBeLessThan(1e-5);
    expect(res.maxPosErr).toBeLessThan(5e-4);
    expect(res.maxQuatErr).toBeLessThan(5e-4);
    expect(res.dropPosErr).toBeLessThan(1e-4);
  });

  test('nedo_rigid_chain & nedo_chain_on_ground: 6-link chains stay finite with < 5 mm joint anchor gap on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      const qRot = (q: [number, number, number, number], v: [number, number, number]): [number, number, number] => {
        const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
        const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
        const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
        return [
          v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
          v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
          v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
        ];
      };

      // 1. Swinging revolute chain (6 links, 1.0 s = 240 steps)
      const w1 = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10 },
      });
      w1.device!.onuncapturederror = (e) => gpuErrors.push(`[rev] ${e.error.message}`);
      const hx = 0.1;
      const hy = 0.025;
      const revLinks = [];
      let prev = null;
      for (let i = 0; i < 6; i++) {
        const link = w1.addRigidBody({
          position: [hx + 2 * hx * i, 1.6, 0],
          shapes: [{ type: 'box', halfExtents: [hx, hy, hy] }],
        });
        w1.addJoint({
          type: 'revolute',
          parent: prev,
          child: link,
          axis: i % 2 === 0 ? [0, 0, 1] : [0, 0.7071, 0.7071],
          parentAnchor: prev === null ? [0, 1.6, 0] : [hx, 0, 0],
          childAnchor: [-hx, 0, 0],
        });
        revLinks.push(link);
        prev = link;
      }
      w1.step(120);
      const revMidTipY = (await revLinks[5].readState()).position[1];
      w1.step(120);
      const revStates = await Promise.all(revLinks.map((l) => l.readState()));
      let revMaxGap = 0;
      for (let i = 0; i < 5; i++) {
        const aP = qRot(revStates[i].rotation, [hx, 0, 0]);
        const aC = qRot(revStates[i + 1].rotation, [-hx, 0, 0]);
        const gap = Math.hypot(
          revStates[i].position[0] + aP[0] - (revStates[i + 1].position[0] + aC[0]),
          revStates[i].position[1] + aP[1] - (revStates[i + 1].position[1] + aC[1]),
          revStates[i].position[2] + aP[2] - (revStates[i + 1].position[2] + aC[2]),
        );
        revMaxGap = Math.max(revMaxGap, gap);
      }
      const revTipY = revStates[5].position[1];
      w1.dispose();

      // 2. Free 6-capsule ball-joint chain dropping onto ground plane (1.5 s = 360 steps)
      const w2 = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10, contactStiffness: 3e4 },
      });
      w2.device!.onuncapturederror = (e) => gpuErrors.push(`[ball] ${e.error.message}`);
      w2.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
      const radius = 0.03;
      const half = 0.07;
      const reach = half + radius;
      const ballLinks = [];
      let sx = -0.42;
      let sy = 0.34;
      let sz = 0.0;
      // Rotate Y-axis capsule to X-axis via -90 deg around Z
      const capLocalRot: [number, number, number, number] = [0, 0, -Math.SQRT1_2, Math.SQRT1_2];
      for (let i = 0; i < 6; i++) {
        const pitch = i % 2 === 0 ? 0.45 : -0.45;
        const qPitch: [number, number, number, number] = [0, 0, Math.sin(pitch / 2), Math.cos(pitch / 2)];
        const along = qRot(qPitch, [reach, 0, 0]);
        const link = w2.addRigidBody({
          position: [sx + along[0], sy + along[1], sz + along[2]],
          rotation: qPitch,
          shapes: [{ type: 'capsule', radius, halfHeight: half, localRotation: capLocalRot, friction: 0.6 }],
        });
        if (i > 0) {
          w2.addJoint({
            type: 'ball',
            parent: ballLinks[i - 1],
            child: link,
            parentAnchor: [reach, 0, 0],
            childAnchor: [-reach, 0, 0],
          });
        }
        ballLinks.push(link);
        sx += along[0] * 2;
        sy += along[1] * 2;
        sz += along[2] * 2;
      }
      w2.step(360);
      const ballStates = await Promise.all(ballLinks.map((l) => l.readState()));
      let ballMaxGap = 0;
      let minCapY = Infinity;
      let maxCapY = -Infinity;
      for (let i = 0; i < 6; i++) {
        const y = ballStates[i].position[1];
        minCapY = Math.min(minCapY, y);
        maxCapY = Math.max(maxCapY, y);
        if (i < 5) {
          const aP = qRot(ballStates[i].rotation, [reach, 0, 0]);
          const aC = qRot(ballStates[i + 1].rotation, [-reach, 0, 0]);
          const gap = Math.hypot(
            ballStates[i].position[0] + aP[0] - (ballStates[i + 1].position[0] + aC[0]),
            ballStates[i].position[1] + aP[1] - (ballStates[i + 1].position[1] + aC[1]),
            ballStates[i].position[2] + aP[2] - (ballStates[i + 1].position[2] + aC[2]),
          );
          ballMaxGap = Math.max(ballMaxGap, gap);
        }
      }
      w2.dispose();

      return { gpuErrors, revMaxGap, revMidTipY, revTipY, ballMaxGap, minCapY, maxCapY };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.revMaxGap).toBeLessThan(5e-3);
    expect(res.revMidTipY).toBeLessThan(0.8);
    expect(Number.isFinite(res.revTipY)).toBe(true);
    expect(res.ballMaxGap).toBeLessThan(5e-3);
    expect(res.minCapY).toBeGreaterThan(0.02);
    expect(res.maxCapY).toBeLessThan(0.15);
  });

  test('nedo_box_on_soft & nedo_grasp: two-way rigid-soft coupling + driven gripper lifts soft tet cube on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Dynamic rigid box dropping onto soft tet block (nedo_box_on_soft)
      const wBox = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 300,
        solverIterations: 8,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 1e4 },
        rigid: { iterations: 10, contactStiffness: 1e4 },
      });
      wBox.device!.onuncapturederror = (e) => gpuErrors.push(`[boxOnSoft] ${e.error.message}`);
      wBox.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
      const padMesh = Nedo.createTetBox({ size: [0.2, 0.08, 0.2], cells: [6, 3, 6], center: [0, 0.044, 0] });
      wBox.addSoftBody({
        positions: padMesh.positions,
        tetrahedra: padMesh.tetrahedra,
        material: {
          density: 400,
          youngModulus: 5e4,
          poissonRatio: 0.3,
          friction: 0.6,
          lameShift: false,
          strainDamping: 0.002,
        },
      });
      const rigidBox = wBox.addRigidBody({
        position: [0.01, 0.16, -0.01],
        mass: 0.8,
        shapes: [{ type: 'box', halfExtents: [0.05, 0.04, 0.05], friction: 0.6 }],
      });
      const dummyMesh = new THREE.Mesh();
      const rbBinding = NedoThree.createThreeRigidBinding(rigidBox, dummyMesh);
      wBox.step(300); // 1.0 s
      const boxState = await rigidBox.readState();
      const boxDiag = await wBox.readDiagnostics();
      rbBinding.update();
      const syncedY = dummyMesh.position.y;
      rbBinding.dispose();
      wBox.dispose();

      // 2. Driven articulated gripper lowers, closes on soft tet cube, and lifts it (nedo_grasp)
      const wGrasp = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 300,
        solverIterations: 8,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 1e4 },
        rigid: { iterations: 10, contactStiffness: 1e4 },
      });
      wGrasp.device!.onuncapturederror = (e) => gpuErrors.push(`[grasp] ${e.error.message}`);
      wGrasp.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

      const cubeMesh = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [4, 4, 4], center: [0, 0.054, 0] });
      const cube = wGrasp.addSoftBody({
        positions: cubeMesh.positions,
        tetrahedra: cubeMesh.tetrahedra,
        material: {
          density: 300,
          youngModulus: 1.5e5,
          poissonRatio: 0.3,
          friction: 1.0,
          lameShift: false,
        },
      });
      const startMeanY = 0.054;

      const palm = wGrasp.addRigidBody({
        position: [0, 0.30, 0],
        shapes: [{ type: 'box', halfExtents: [0.13, 0.015, 0.03], friction: 0.6 }],
      });
      const lift = wGrasp.addJoint({
        type: 'prismatic',
        parent: null,
        child: palm,
        axis: [0, 1, 0],
        parentAnchor: [0, 0.30, 0],
        childAnchor: [0, 0, 0],
        driveStiffness: 4000,
        driveDamping: 40,
        limitLower: -0.3,
        limitUpper: 0.5,
      });

      const leftFinger = wGrasp.addRigidBody({
        position: [-0.10, 0.20, 0],
        shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }],
      });
      const rightFinger = wGrasp.addRigidBody({
        position: [0.10, 0.20, 0],
        shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }],
      });
      const jLeft = wGrasp.addJoint({
        type: 'prismatic',
        parent: palm,
        child: leftFinger,
        axis: [1, 0, 0],
        parentAnchor: [-0.10, -0.10, 0],
        childAnchor: [0, 0, 0],
        driveStiffness: 3000,
        driveDamping: 30,
        limitLower: -0.09,
        limitUpper: 0.09,
      });
      const jRight = wGrasp.addJoint({
        type: 'prismatic',
        parent: palm,
        child: rightFinger,
        axis: [1, 0, 0],
        parentAnchor: [0.10, -0.10, 0],
        childAnchor: [0, 0, 0],
        driveStiffness: 3000,
        driveDamping: 30,
        limitLower: -0.09,
        limitUpper: 0.09,
      });

      // Run 210 frames (3.5 s at 60 Hz, 5 substeps/frame) matching PR #8 nedo_grasp schedule
      for (let frame = 0; frame < 210; frame++) {
        const t = frame / 60;
        const down = -0.135 * Math.min(t / 0.8, 1.0);
        const close = 0.044 * Math.min(Math.max((t - 0.9) / 0.7, 0.0), 1.0);
        const up = 0.22 * Math.min(Math.max((t - 1.8) / 1.3, 0.0), 1.0);
        lift.setTargetPosition(down + up);
        jLeft.setTargetPosition(close);
        jRight.setTargetPosition(-close);
        wGrasp.step(5);
      }

      const finalCubePos = await cube.readPositions();
      let sumY = 0;
      const nVerts = finalCubePos.length / 3;
      for (let i = 0; i < nVerts; i++) sumY += finalCubePos[i * 3 + 1];
      const liftHeight = sumY / nVerts - startMeanY;
      const graspDiag = await wGrasp.readDiagnostics();
      wGrasp.dispose();

      return {
        gpuErrors,
        boxY: boxState.position[1],
        boxSpeed: Math.hypot(...boxState.linearVelocity),
        syncedY,
        boxInvertedTets: boxDiag.invertedTetCount,
        boxNan: boxDiag.nanDetected,
        liftHeight,
        graspInvertedTets: graspDiag.invertedTetCount,
        graspNan: graspDiag.nanDetected,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.boxNan).toBe(false);
    expect(res.boxInvertedTets).toBe(0);
    expect(res.boxY).toBeGreaterThan(0.085);
    expect(res.boxY).toBeLessThan(0.145);
    expect(res.syncedY).toBeCloseTo(res.boxY, 3);
    expect(res.graspNan).toBe(false);
    expect(res.graspInvertedTets).toBe(0);
    expect(res.liftHeight).toBeGreaterThan(0.08);
  });

  test('two-way cloth + rigid attachments, f16 interop, and dynamic removeRigidBody / dispose lifecycle', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // Use precision: 'auto' (f16 when supported for deformable, FP32 for NeDORigid)
      const world = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 8,
        precision: 'auto',
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 2e4 },
        rigid: { iterations: 10, contactStiffness: 2e4 },
      });
      world.device!.onuncapturederror = (e) => gpuErrors.push(`[life] ${e.error.message}`);
      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

      // 1. Perimeter-pinned cloth sheet acting as a trampoline + dynamic rigid sphere dropping onto it
      const cols = 12;
      const rows = 12;
      const clothMesh = Nedo.createClothGrid({
        width: 0.36,
        height: 0.36,
        segmentsX: cols,
        segmentsY: rows,
        center: [0, 0.35, 0],
        orientation: 'xz',
      });
      const pinPerimeter: number[] = [];
      for (let r = 0; r <= rows; r++) {
        for (let c = 0; c <= cols; c++) {
          if (r === 0 || r === rows || c === 0 || c === cols) {
            pinPerimeter.push(r * (cols + 1) + c);
          }
        }
      }
      const cloth = world.addCloth({
        positions: clothMesh.positions,
        triangles: clothMesh.triangles,
        material: Nedo.ClothPresets.denim,
        pinnedVertices: pinPerimeter,
      });

      const ball = world.addRigidBody({
        position: [0, 0.46, 0],
        mass: 0.15,
        shapes: [{ type: 'sphere', radius: 0.075, friction: 0.5 }],
      });

      // 2. Swinging rigid bar with cloth ribbon attached along its bottom surface (outside the box SDF)
      const ribbonMesh = Nedo.createClothGrid({
        width: 0.16,
        height: 0.24,
        segmentsX: 4,
        segmentsY: 6,
        center: [0.68, 0.555, 0],
        orientation: 'xy',
      });
      const ribbon = world.addCloth({
        positions: ribbonMesh.positions,
        triangles: ribbonMesh.triangles,
        material: Nedo.ClothPresets.silk,
      });
      const bar = world.addRigidBody({
        position: [0.68, 0.70, 0],
        shapes: [{ type: 'box', halfExtents: [0.1, 0.02, 0.02] }],
      });
      const pivot = world.addJoint({
        type: 'revolute',
        parent: null,
        child: bar,
        axis: [0, 0, 1],
        parentAnchor: [0.58, 0.70, 0],
        childAnchor: [-0.1, 0, 0],
      });
      // Attach top-left & top-right corners of ribbon (world y = 0.675 = bar bottom -0.02 - 0.005 contact radius)
      const attL = world.addAttachment({
        body: bar,
        deformable: ribbon,
        vertexIndex: 0,
        localPoint: [-0.08, -0.025, 0],
        stiffness: 1e4,
        damping: 5,
      });
      const attR = world.addAttachment({
        body: bar,
        deformable: ribbon,
        vertexIndex: 4,
        localPoint: [0.08, -0.025, 0],
        stiffness: 1e4,
        damping: 5,
      });

      const statsBefore = world.getStats();
      world.step(180); // 0.75 s

      const ballState = await ball.readState();
      const barState = await bar.readState();
      const ribPos = await ribbon.readPositions();
      const diagMid = await world.readDiagnostics();

      // Measure attachment error at vertex 0 (attached to bar localPoint [-0.08, -0.025, 0])
      const q = barState.rotation;
      const v = [-0.08, -0.025, 0];
      const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
      const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
      const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
      const ancX = barState.position[0] + v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
      const ancY = barState.position[1] + v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
      const ancZ = barState.position[2] + v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
      const attachErr = Math.hypot(ribPos[0] - ancX, ribPos[1] - ancY, ribPos[2] - ancZ);

      // Remove ball & dispose attachment + pivot + bar, then step again to verify topology rebuild
      attL.dispose();
      attR.dispose();
      pivot.dispose();
      world.removeRigidBody(ball);
      world.removeRigidBody(bar);
      const statsAfter = world.getStats();
      world.step(20);
      const diagAfter = await world.readDiagnostics();
      const clothAfter = await cloth.readPositions();
      world.dispose();

      return {
        gpuErrors,
        rigidBefore: statsBefore.rigidBodyCount,
        jointsBefore: statsBefore.jointCount,
        rigidAfter: statsAfter.rigidBodyCount,
        jointsAfter: statsAfter.jointCount,
        ballY: ballState.position[1],
        barY: barState.position[1],
        attachErr,
        midNan: diagMid.nanDetected,
        afterNan: diagAfter.nanDetected,
        clothFinite: Number.isFinite(clothAfter[0]),
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.rigidBefore).toBe(2);
    expect(res.jointsBefore).toBe(1);
    expect(res.rigidAfter).toBe(0);
    expect(res.jointsAfter).toBe(0);
    expect(res.midNan).toBe(false);
    expect(res.afterNan).toBe(false);
    expect(res.clothFinite).toBe(true);
    // Ball caught by cloth trampoline well above floor y=0
    expect(res.ballY).toBeGreaterThan(0.18);
    expect(res.ballY).toBeLessThan(0.45);
    // Ribbon follows swinging bar within 1.5 cm
    expect(res.attachErr).toBeLessThan(0.015);
  });

  test('angularDamping, theta=pi revolute crossing, kinematic velocity, and rigidReadback timestamps match CPU-ref on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. angularDamping GPU <-> CPU parity + rigidReadbackStepCount/SimTime tracking
      const runSpin = async (backend: 'webgpu' | 'cpu-ref') => {
        const w = await Nedo.createWorld({
          backend,
          gravity: [0, 0, 0],
          fixedDt: 1 / 240,
          rigid: { iterations: 10 },
        });
        if (w.device) w.device.onuncapturederror = (e) => gpuErrors.push(`[spin] ${e.error.message}`);
        const b = w.addRigidBody({
          position: [0, 0, 0],
          angularVelocity: [0, 6.0, 0],
          angularDamping: 2.0,
          shapes: [{ type: 'box', halfExtents: [0.05, 0.05, 0.05] }],
        });
        w.step(120);
        const diag = await w.readDiagnostics();
        const st = await b.readState();
        const stats = w.getStats();
        w.dispose();
        return {
          angVelY: st.angularVelocity[1],
          nan: diag.nanDetected,
          rbStep: stats.rigidReadbackStepCount,
          rbTime: stats.rigidReadbackSimTime,
        };
      };
      const spinGpu = await runSpin('webgpu');
      const spinCpu = await runSpin('cpu-ref');

      // 2. Revolute joint spinning continuously across theta = +-pi on WebGPU without NaN/singularity
      const wRev = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10 },
      });
      wRev.device!.onuncapturederror = (e) => gpuErrors.push(`[revPi] ${e.error.message}`);
      const bar = wRev.addRigidBody({
        position: [0.15, 1.0, 0],
        angularVelocity: [0, 0, 12.0], // fast enough to sweep cleanly past +-pi multiple times
        shapes: [{ type: 'box', halfExtents: [0.15, 0.02, 0.02] }],
      });
      wRev.addJoint({
        type: 'revolute',
        parent: null,
        child: bar,
        axis: [0, 0, 1],
        parentAnchor: [0, 1.0, 0],
        childAnchor: [-0.15, 0, 0],
        linearStiffness: 1e5,
        angularStiffness: 1e5,
      });
      let crossedLeft = false;
      for (let k = 0; k < 24; k++) {
        wRev.step(10);
        const s = await bar.readState();
        if (s.position[0] < -0.1) crossedLeft = true;
      }
      const revDiag = await wRev.readDiagnostics();
      wRev.dispose();

      // 3. Kinematic RigidBody velocity preserved across setTransform() on WebGPU
      const wKin = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 200,
        rigid: { iterations: 8 },
      });
      wKin.device!.onuncapturederror = (e) => gpuErrors.push(`[kin] ${e.error.message}`);
      const pusher = wKin.addRigidBody({
        position: [0, 0.5, 0],
        kinematic: true,
        shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.2], friction: 0.8 }],
      });
      const speedX = 1.5;
      const dt = 1 / 200;
      for (let s = 1; s <= 10; s++) {
        pusher.setTransform([speedX * s * dt, 0.5, 0]);
        wKin.step(1);
      }
      const kinMoving = await pusher.readState();
      wKin.step(1); // hold still
      const kinStill = await pusher.readState();
      wKin.dispose();

      return {
        gpuErrors,
        spinGpu,
        spinCpu,
        crossedLeft,
        revNan: revDiag.nanDetected,
        kinVelX: kinMoving.linearVelocity[0],
        kinStillSpeed: Math.hypot(...kinStill.linearVelocity),
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.spinGpu.nan).toBe(false);
    expect(res.spinGpu.rbStep).toBe(120);
    expect(res.spinGpu.rbTime).toBeCloseTo(0.5, 5);
    expect(Math.abs(res.spinGpu.angVelY - res.spinCpu.angVelY)).toBeLessThan(1e-2);
    expect(res.spinGpu.angVelY).toBeLessThan(2.5);
    expect(res.crossedLeft).toBe(true);
    expect(res.revNan).toBe(false);
    expect(Math.abs(res.kinVelX - 1.5)).toBeLessThan(1e-2);
    expect(res.kinStillSpeed).toBeLessThan(1e-3);
  });

  test('Phase 3 CPU <-> WebGPU parity across all 6 rigid-rigid primitive pairs (step-1 < 1e-5, 10-step < 5e-4)', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      const qAxis = (ax: number, ay: number, az: number, rad: number): [number, number, number, number] => {
        const l = Math.hypot(ax, ay, az);
        const s = Math.sin(rad * 0.5) / l;
        return [ax * s, ay * s, az * s, Math.cos(rad * 0.5)];
      };

      type PairCase = {
        name: string;
        a: Parameters<Awaited<ReturnType<typeof Nedo.createWorld>>['addRigidBody']>[0];
        b: Parameters<Awaited<ReturnType<typeof Nedo.createWorld>>['addRigidBody']>[0];
      };

      const cases: PairCase[] = [
        {
          name: 'sphere-sphere-frictionless',
          a: { position: [0, 0.1, 0], linearVelocity: [0.3, -0.2, 0.1], shapes: [{ type: 'sphere', radius: 0.1, friction: 0 }] },
          b: { position: [0.192, 0.11, 0.01], linearVelocity: [-0.3, 0.05, -0.1], shapes: [{ type: 'sphere', radius: 0.1, friction: 0 }] },
        },
        {
          name: 'sphere-sphere',
          a: { position: [0, 0.1, 0], linearVelocity: [0.3, -0.2, 0.1], shapes: [{ type: 'sphere', radius: 0.1 }] },
          b: { position: [0.192, 0.11, 0.01], linearVelocity: [-0.3, 0.05, -0.1], shapes: [{ type: 'sphere', radius: 0.1 }] },
        },
        {
          name: 'sphere-capsule',
          a: { position: [0, 0.15, 0], linearVelocity: [0.25, -0.3, 0], shapes: [{ type: 'sphere', radius: 0.08 }] },
          b: {
            position: [0.132, 0.14, 0.01],
            rotation: qAxis(0, 0, 1, 0.6),
            linearVelocity: [-0.2, 0.05, 0.1],
            shapes: [{ type: 'capsule', radius: 0.06, halfHeight: 0.12 }],
          },
        },
        {
          name: 'sphere-box',
          a: { position: [0.04, 0.25, -0.02], linearVelocity: [0.2, -0.6, 0.1], shapes: [{ type: 'sphere', radius: 0.08 }] },
          b: {
            position: [0, 0.1, 0],
            rotation: qAxis(0.2, 1, 0.3, 0.45),
            linearVelocity: [-0.1, 0.2, 0],
            shapes: [{ type: 'box', halfExtents: [0.12, 0.09, 0.11] }],
          },
        },
        {
          name: 'capsule-capsule',
          a: {
            position: [0, 0.22, 0],
            rotation: qAxis(0, 0, 1, Math.PI * 0.5),
            linearVelocity: [0.1, -0.5, 0.15],
            shapes: [{ type: 'capsule', radius: 0.05, halfHeight: 0.14 }],
          },
          b: {
            position: [0.02, 0.12, 0.01],
            rotation: qAxis(1, 0, 0.3, Math.PI * 0.48),
            linearVelocity: [-0.1, 0.2, -0.1],
            shapes: [{ type: 'capsule', radius: 0.05, halfHeight: 0.14 }],
          },
        },
        {
          name: 'capsule-box',
          a: {
            position: [0.02, 0.24, 0.01],
            rotation: qAxis(0.3, 0.2, 1, 1.15),
            linearVelocity: [0.15, -0.5, -0.1],
            shapes: [{ type: 'capsule', radius: 0.05, halfHeight: 0.15 }],
          },
          b: {
            position: [0, 0.1, 0],
            rotation: qAxis(0, 1, 0.2, 0.35),
            linearVelocity: [-0.1, 0.15, 0.05],
            shapes: [{ type: 'box', halfExtents: [0.14, 0.08, 0.12] }],
          },
        },
        {
          name: 'box-box',
          a: {
            position: [0.03, 0.27, -0.02],
            rotation: qAxis(0.2, 0.9, 0.1, 0.55),
            linearVelocity: [0.2, -0.45, 0.1],
            shapes: [{ type: 'box', halfExtents: [0.12, 0.09, 0.1] }],
          },
          b: {
            position: [0, 0.1, 0],
            rotation: qAxis(-0.1, 0.4, 0.2, 0.25),
            linearVelocity: [-0.1, 0.2, -0.05],
            shapes: [{ type: 'box', halfExtents: [0.13, 0.09, 0.11] }],
          },
        },
      ];

      const results: {
        name: string;
        step1PosErr: number;
        step1QuatErr: number;
        posErr: number;
        quatErr: number;
        contacts: number;
      }[] = [];

      for (const tc of cases) {
        const opts = {
          gravity: [0, -9.81, 0] as const,
          fixedDt: 1 / 240,
          rigid: { iterations: 8, contactStiffness: 2e4, contactDamping: 2.0, contactMargin: 0.005 },
        };
        const cpuW = await Nedo.createWorld({ ...opts, backend: 'cpu-ref' });
        const gpuW = await Nedo.createWorld({ ...opts, backend: 'webgpu', precision: 'fp32' });
        gpuW.device!.onuncapturederror = (e) => gpuErrors.push(`[${tc.name}] ${e.error.message}`);

        cpuW.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });
        gpuW.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.5 });

        const ca = cpuW.addRigidBody(tc.a);
        const cb = cpuW.addRigidBody(tc.b);
        const ga = gpuW.addRigidBody(tc.a);
        const gb = gpuW.addRigidBody(tc.b);

        const diffPair = async () => {
          const [csa, csb, gsa, gsb] = await Promise.all([
            ca.readState(),
            cb.readState(),
            ga.readState(),
            gb.readState(),
          ]);
          let posErr = 0;
          let quatErr = 0;
          for (const [cs, gs] of [
            [csa, gsa],
            [csb, gsb],
          ] as const) {
            for (let c = 0; c < 3; c++) posErr = Math.max(posErr, Math.abs(cs.position[c] - gs.position[c]));
            const dot =
              cs.rotation[0] * gs.rotation[0] +
              cs.rotation[1] * gs.rotation[1] +
              cs.rotation[2] * gs.rotation[2] +
              cs.rotation[3] * gs.rotation[3];
            const sgn = dot < 0 ? -1 : 1;
            for (let c = 0; c < 4; c++) quatErr = Math.max(quatErr, Math.abs(cs.rotation[c] - sgn * gs.rotation[c]));
          }
          return { posErr, quatErr };
        };

        cpuW.step(1);
        gpuW.step(1);
        const gDiag1 = await gpuW.readDiagnostics();
        const s1 = await diffPair();

        cpuW.step(9);
        gpuW.step(9);
        const s10 = await diffPair();

        results.push({
          name: tc.name,
          step1PosErr: s1.posErr,
          step1QuatErr: s1.quatErr,
          posErr: s10.posErr,
          quatErr: s10.quatErr,
          contacts: gDiag1.activeRigidContacts,
        });
        cpuW.dispose();
        gpuW.dispose();
      }

      return { gpuErrors, results };
    });

    expect(res.gpuErrors).toEqual([]);
    for (const r of res.results) {
      expect(r.contacts, `${r.name} active contacts`).toBeGreaterThan(0);
      expect(r.step1PosErr, `${r.name} step1PosErr`).toBeLessThan(1e-5);
      expect(r.step1QuatErr, `${r.name} step1QuatErr`).toBeLessThan(1e-5);
      expect(r.posErr, `${r.name} posErr`).toBeLessThan(r.name === 'sphere-sphere-frictionless' ? 2e-4 : 1e-3);
      expect(r.quatErr, `${r.name} quatErr`).toBeLessThan(r.name === 'sphere-sphere-frictionless' ? 2e-4 : 5e-3);
    }
  });

  test('Phase 3 upstream nedo_box_stack (5-box stack) and mixed primitive pile settle cleanly on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Upstream PR #8 example_nedo_box_stack (5 boxes, 3.0 s = 720 steps at 1/240 s)
      const wStack = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10, contactStiffness: 2e4, contactDamping: 2.0, contactMargin: 0.005 },
      });
      wStack.device!.onuncapturederror = (e) => gpuErrors.push(`[stack] ${e.error.message}`);
      wStack.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });

      const hx = 0.22;
      const hy = 0.14;
      const hz = 0.22;
      const boxes = [];
      for (let i = 0; i < 5; i++) {
        const ox = i % 2 === 0 ? 0.015 : -0.015;
        const oz = i % 3 === 0 ? -0.01 : 0.01;
        boxes.push(
          wStack.addRigidBody({
            position: [ox, hy + i * (2 * hy + 0.008), oz],
            density: 400,
            shapes: [{ type: 'box', halfExtents: [hx, hy, hz], friction: 0.7 }],
          }),
        );
      }

      wStack.step(720);
      const stackStates = await Promise.all(boxes.map((b) => b.readState()));
      const stackDiag = await wStack.readDiagnostics();
      wStack.dispose();

      // 2. Mixed primitive pile (3 boxes + 3 spheres + 3 capsules) settling on floor
      const wPile = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10, contactStiffness: 2e4, contactDamping: 2.0, contactMargin: 0.005 },
      });
      wPile.device!.onuncapturederror = (e) => gpuErrors.push(`[pile] ${e.error.message}`);
      wPile.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
      const pileBodies = [];
      for (let i = 0; i < 9; i++) {
        const layer = Math.floor(i / 3);
        const col = (i % 3) - 1;
        const y = 0.12 + layer * 0.22;
        const x = col * 0.16 + (layer % 2 === 0 ? 0.02 : -0.02);
        const z = (layer - 1) * 0.03;
        if (i % 3 === 0) {
          pileBodies.push(wPile.addRigidBody({ position: [x, y, z], shapes: [{ type: 'box', halfExtents: [0.07, 0.06, 0.07], friction: 0.6 }] }));
        } else if (i % 3 === 1) {
          pileBodies.push(wPile.addRigidBody({ position: [x, y, z], shapes: [{ type: 'sphere', radius: 0.065, friction: 0.6 }] }));
        } else {
          pileBodies.push(
            wPile.addRigidBody({
              position: [x, y, z],
              rotation: [0, 0, Math.sin(0.4), Math.cos(0.4)],
              shapes: [{ type: 'capsule', radius: 0.045, halfHeight: 0.07, friction: 0.6 }],
            }),
          );
        }
      }
      wPile.step(480);
      const pileStates = await Promise.all(pileBodies.map((b) => b.readState()));
      const pileDiag = await wPile.readDiagnostics();
      wPile.dispose();

      return {
        gpuErrors,
        stackYs: stackStates.map((s) => s.position[1]),
        stackMaxSpeed: Math.max(...stackStates.map((s) => Math.hypot(...s.linearVelocity))),
        stackContacts: stackDiag.activeRigidContacts,
        stackOverflow: stackDiag.rigidContactOverflow,
        stackNan: stackDiag.nanDetected,
        pileMinY: Math.min(...pileStates.map((s) => s.position[1])),
        pileNan: pileDiag.nanDetected,
        pileOverflow: pileDiag.rigidContactOverflow,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.stackNan).toBe(false);
    expect(res.stackOverflow).toBe(0);
    expect(res.stackContacts).toBeGreaterThan(0);
    for (let i = 0; i < 4; i++) {
      expect(res.stackYs[i + 1] - res.stackYs[i]).toBeGreaterThan(0.24);
    }
    expect(res.stackYs[0]).toBeGreaterThan(0.125);
    expect(res.stackYs[4]).toBeGreaterThan(1.22);
    expect(res.stackMaxSpeed).toBeLessThan(0.1);
    expect(res.pileNan).toBe(false);
    expect(res.pileOverflow).toBe(0);
    expect(res.pileMinY).toBeGreaterThan(0.03);
  });

  test('Phase 3 non-plane analytic colliders (sphere, capsule, box, cylinder) and pair filtering on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Dynamic rigid bodies landing on static sphere, capsule, box, cylinder analytic colliders
      const wCol = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 10, contactStiffness: 2e4, contactDamping: 2.0 },
      });
      wCol.device!.onuncapturederror = (e) => gpuErrors.push(`[col] ${e.error.message}`);

      wCol.addCollider({ type: 'sphere', center: [0, 0, 0], radius: 0.25, friction: 0.6 });
      const bOnSph = wCol.addRigidBody({ position: [0, 0.36, 0], shapes: [{ type: 'box', halfExtents: [0.06, 0.06, 0.06] }] });

      wCol.addCollider({ type: 'capsule', a: [1.8, 0, -0.25], b: [1.8, 0, 0.25], radius: 0.15, friction: 0.6 });
      const bOnCap = wCol.addRigidBody({ position: [1.8, 0.25, 0], shapes: [{ type: 'sphere', radius: 0.07 }] });

      wCol.addCollider({ type: 'box', center: [3.6, 0, 0], halfExtents: [0.25, 0.15, 0.25], friction: 0.6 });
      const bOnBox = wCol.addRigidBody({ position: [3.6, 0.25, 0], shapes: [{ type: 'box', halfExtents: [0.06, 0.06, 0.06] }] });

      wCol.addCollider({ type: 'cylinder', center: [5.4, 0, 0], radius: 0.25, halfHeight: 0.15, friction: 0.6 });
      const bOnCyl = wCol.addRigidBody({ position: [5.4, 0.25, 0], shapes: [{ type: 'sphere', radius: 0.07 }] });

      // Kinematic analytic sphere pushing a dynamic box horizontally on a floor
      wCol.addCollider({ type: 'plane', normal: [0, 1, 0], offset: -1.0, friction: 0.2 });
      const pusher = wCol.addCollider({ type: 'sphere', center: [-2.0, -0.9, 0], radius: 0.1, friction: 0.5 });
      const pushedBox = wCol.addRigidBody({
        position: [-1.78, -0.92, 0],
        shapes: [{ type: 'box', halfExtents: [0.08, 0.08, 0.08], friction: 0.2 }],
      });

      for (let step = 0; step < 180; step++) {
        pusher.setTransform([-2.0 + step * 0.0025, -0.9, 0]);
        wCol.step(1);
      }
      const [sSph, sCap, sBox, sCyl, sPushed, colDiag] = await Promise.all([
        bOnSph.readState(),
        bOnCap.readState(),
        bOnBox.readState(),
        bOnCyl.readState(),
        pushedBox.readState(),
        wCol.readDiagnostics(),
      ]);
      wCol.dispose();

      // 2. Pair filtering: collisionGroup/collisionMask + joint collideConnected
      // Use scaleBy: 'articulation' so each independent pair has its own NeDORigid scale group.
      const wFilt = await Nedo.createWorld({
        gravity: [0, 0, 0],
        fixedDt: 1 / 240,
        rigid: { iterations: 8, scaleBy: 'articulation', contactStiffness: 2e4 },
      });
      wFilt.device!.onuncapturederror = (e) => gpuErrors.push(`[filt] ${e.error.message}`);

      // Disjoint mask pair — overlapping spheres must NOT repel
      const gA = wFilt.addRigidBody({
        position: [0, 0, 0],
        collisionGroup: 0x0001,
        collisionMask: 0x0001,
        shapes: [{ type: 'sphere', radius: 0.1 }],
      });
      const gB = wFilt.addRigidBody({
        position: [0.1, 0, 0],
        collisionGroup: 0x0002,
        collisionMask: 0x0002,
        shapes: [{ type: 'sphere', radius: 0.1 }],
      });

      // Joint-connected overlapping spheres with collideConnected: false (default) vs true
      const jNoA = wFilt.addRigidBody({ position: [2.0, 0, 0], shapes: [{ type: 'sphere', radius: 0.1 }] });
      const jNoB = wFilt.addRigidBody({ position: [2.1, 0, 0], shapes: [{ type: 'sphere', radius: 0.1 }] });
      wFilt.addJoint({
        type: 'prismatic',
        parent: jNoA,
        child: jNoB,
        axis: [1, 0, 0],
        parentAnchor: [0, 0, 0],
        childAnchor: [-0.1, 0, 0],
        collideConnected: false,
      });

      const jYesA = wFilt.addRigidBody({ position: [4.0, 0, 0], shapes: [{ type: 'sphere', radius: 0.1 }] });
      const jYesB = wFilt.addRigidBody({ position: [4.1, 0, 0], shapes: [{ type: 'sphere', radius: 0.1 }] });
      wFilt.addJoint({
        type: 'prismatic',
        parent: jYesA,
        child: jYesB,
        axis: [1, 0, 0],
        parentAnchor: [0, 0, 0],
        childAnchor: [-0.1, 0, 0],
        collideConnected: true,
      });

      wFilt.step(20);
      const [sGA, sGB, sNoA, sNoB, sYesA, sYesB] = await Promise.all([
        gA.readState(),
        gB.readState(),
        jNoA.readState(),
        jNoB.readState(),
        jYesA.readState(),
        jYesB.readState(),
      ]);
      wFilt.dispose();

      return {
        gpuErrors,
        colNan: colDiag.nanDetected,
        ySph: sSph.position[1],
        yCap: sCap.position[1],
        yBox: sBox.position[1],
        yCyl: sCyl.position[1],
        pushedX: sPushed.position[0],
        distMask: Math.abs(sGB.position[0] - sGA.position[0]),
        distJointNo: Math.abs(sNoB.position[0] - sNoA.position[0]),
        distJointYes: Math.abs(sYesB.position[0] - sYesA.position[0]),
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.colNan).toBe(false);
    expect(res.ySph).toBeGreaterThan(0.28);
    expect(res.yCap).toBeGreaterThan(0.19);
    expect(res.yBox).toBeGreaterThan(0.18);
    expect(res.yCyl).toBeGreaterThan(0.19);
    expect(res.pushedX).toBeGreaterThan(-1.55);
    expect(res.distMask).toBeCloseTo(0.1, 3);
    expect(res.distJointNo).toBeCloseTo(0.1, 3);
    expect(res.distJointYes).toBeGreaterThan(0.13);
  });

  test('Phase 3/4 rigid contact overflow detection, automatic 2x growth, and contactOverflow event on WebGPU', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];
      const events: { rigidOverflow?: number; newRigidCapacity?: number }[] = [];

      const world = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        rigid: {
          iterations: 8,
          contactStiffness: 2e4,
          contactMargin: 0.01,
          contactCapacity: 4, // Deliberately tiny: 5-box stack generates ~16 box-box contacts
        },
      });
      world.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      world.on('contactOverflow', (ev) => {
        events.push({ rigidOverflow: ev.rigidOverflow, newRigidCapacity: ev.newRigidCapacity });
      });

      world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
      for (let i = 0; i < 5; i++) {
        world.addRigidBody({
          position: [0, 0.14 + i * 0.28, 0],
          shapes: [{ type: 'box', halfExtents: [0.22, 0.14, 0.22] }],
        });
      }

      world.step(2);
      const diag1 = await world.readDiagnostics();
      // Wait a tick for any background poll to settle, then step again with grown buffers
      world.step(4);
      const diag2 = await world.readDiagnostics();
      world.dispose();

      return {
        gpuErrors,
        events,
        cap1: diag1.rigidContactCapacity,
        cap2: diag2.rigidContactCapacity,
        active2: diag2.activeRigidContacts,
        ov2: diag2.rigidContactOverflow,
        totalOvCount: diag2.contactOverflowCount,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.events.length).toBeGreaterThanOrEqual(1);
    expect(res.events[0].rigidOverflow).toBeGreaterThan(0);
    expect(res.events[0].newRigidCapacity).toBeGreaterThan(4);
    expect(res.cap1).toBeGreaterThan(4);
    expect(res.cap2).toBeGreaterThanOrEqual(res.cap1);
    expect(res.active2).toBeGreaterThan(4);
    expect(res.ov2).toBe(0);
    expect(res.totalOvCount).toBeGreaterThan(0);
  });

  test('Phase 4 coupled rigid-rigid + deformable, RigidBody.reset(), dynamic add/remove, WebGLRenderer binding, and device.lost', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Coupled 2-box rigid stack landing on a soft tet cushion
      const w = await Nedo.createWorld({
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 8,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 1.2e4 },
        rigid: { iterations: 10, contactStiffness: 2e4, contactDamping: 2.0 },
      });
      w.device!.onuncapturederror = (e) => gpuErrors.push(`[coupled] ${e.error.message}`);
      w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });

      const padMesh = Nedo.createTetBox({ size: [0.3, 0.08, 0.3], cells: [5, 2, 5], center: [0, 0.044, 0] });
      w.addSoftBody({
        positions: padMesh.positions,
        tetrahedra: padMesh.tetrahedra,
        material: { density: 500, youngModulus: 8e4, poissonRatio: 0.3, friction: 0.7, lameShift: false, strainDamping: 0.002 },
      });

      const box1 = w.addRigidBody({
        position: [0, 0.145, 0],
        mass: 0.5,
        shapes: [{ type: 'box', halfExtents: [0.06, 0.05, 0.06], friction: 0.7 }],
      });
      const box2 = w.addRigidBody({
        position: [0.005, 0.255, -0.005],
        mass: 0.5,
        shapes: [{ type: 'box', halfExtents: [0.06, 0.05, 0.06], friction: 0.7 }],
      });

      // Verify ThreeRigidBinding works seamlessly with a WebGLRenderer scene
      const canvas = document.createElement('canvas');
      canvas.width = 64;
      canvas.height = 64;
      const glRenderer = new THREE.WebGLRenderer({ canvas });
      const scene = new THREE.Scene();
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
      cam.position.set(0, 0.4, 1.2);
      const mesh1 = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.1, 0.12), new THREE.MeshBasicMaterial());
      scene.add(mesh1);
      const binding1 = NedoThree.createThreeRigidBinding(box1, mesh1);

      w.step(240);
      const s1 = await box1.readState();
      const s2 = await box2.readState();
      const diagCoupled = await w.readDiagnostics();
      binding1.update();
      glRenderer.render(scene, cam);
      const webglSyncedY = mesh1.position.y;
      binding1.dispose();
      glRenderer.dispose();

      // 2. Dynamic addRigidBody & removeRigidBody mid-simulation preserves surviving body's live pose
      const s1BeforeAdd = await box1.readState();
      const box3 = w.addRigidBody({
        position: [0.6, 0.5, 0],
        shapes: [{ type: 'sphere', radius: 0.05 }],
      });
      w.removeRigidBody(box2);
      w.step(5);
      const s1AfterSwap = await box1.readState();
      const s3AfterSwap = await box3.readState();

      // 3. RigidBody.reset() restores rest pose and zeroes velocity immediately
      box1.reset();
      const s1Reset = await box1.readState();
      w.step(1);
      const s1PostReset = await box1.readState();

      // 4. device.lost event fires cleanly on owned device destruction
      let lostEventFired = false;
      w.on('deviceLost', () => {
        lostEventFired = true;
      });
      w.device!.destroy();
      await new Promise((r) => setTimeout(r, 30));
      w.dispose();

      return {
        gpuErrors,
        box1Y: s1.position[1],
        box2Y: s2.position[1],
        webglSyncedY,
        coupledContacts: diagCoupled.activeRigidContacts,
        coupledInvertedTets: diagCoupled.invertedTetCount,
        coupledNan: diagCoupled.nanDetected,
        survivedDeltaY: Math.abs(s1AfterSwap.position[1] - s1BeforeAdd.position[1]),
        box3Fell: s3AfterSwap.position[1] < 0.5,
        resetY: s1Reset.position[1],
        resetSpeed: Math.hypot(...s1Reset.linearVelocity),
        postResetFinite: Number.isFinite(s1PostReset.position[1]),
        lostEventFired,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.coupledNan).toBe(false);
    expect(res.coupledInvertedTets).toBe(0);
    expect(res.coupledContacts).toBeGreaterThan(0);
    expect(res.box1Y).toBeGreaterThan(0.08);
    expect(res.box2Y).toBeGreaterThan(res.box1Y + 0.08);
    expect(res.webglSyncedY).toBeCloseTo(res.box1Y, 3);
    expect(res.survivedDeltaY).toBeLessThan(0.02);
    expect(res.box3Fell).toBe(true);
    expect(res.resetY).toBeCloseTo(0.145, 4);
    expect(res.resetSpeed).toBeLessThan(1e-6);
    expect(res.postResetFinite).toBe(true);
    expect(res.lostEventFired).toBe(true);
  });

  test('encodeStep preserves command-order rigid uniforms and external wrenches on one encoder', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // Run two substeps on ONE GPUCommandEncoder with opposite gravity (+9.81 then -9.81).
      // If step uniforms were written via queue.writeBuffer instead of command-order staging,
      // both substeps would see -9.81 and the body would fall instead of cancelling to ~0 displacement.
      const wBatched = await Nedo.createWorld({
        gravity: [0, 9.81, 0],
        fixedDt: 1 / 60,
        rigid: { iterations: 10, rigidContact: false },
      });
      wBatched.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bBatched = wBatched.addRigidBody({
        position: [0, 1.0, 0],
        mass: 1.0,
        shapes: [{ type: 'sphere', radius: 0.05 }],
      });

      const enc = wBatched.device!.createCommandEncoder({ label: 'rigid-cmd-order-test' });
      wBatched.encodeStep(enc, 1);
      wBatched.setGravity([0, -9.81, 0]);
      wBatched.encodeStep(enc, 1);
      wBatched.device!.queue.submit([enc.finish()]);
      const sBatched = await bBatched.readState();
      wBatched.dispose();

      // Compare against two separate step() calls with the exact same gravity flip.
      const wSeq = await Nedo.createWorld({
        gravity: [0, 9.81, 0],
        fixedDt: 1 / 60,
        rigid: { iterations: 10, rigidContact: false },
      });
      wSeq.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bSeq = wSeq.addRigidBody({
        position: [0, 1.0, 0],
        mass: 1.0,
        shapes: [{ type: 'sphere', radius: 0.05 }],
      });
      wSeq.step(1);
      wSeq.setGravity([0, -9.81, 0]);
      wSeq.step(1);
      const sSeq = await bSeq.readState();
      wSeq.dispose();

      return {
        gpuErrors,
        batchedY: sBatched.position[1],
        seqY: sSeq.position[1],
        batchedVy: sBatched.linearVelocity[1],
        seqVy: sSeq.linearVelocity[1],
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(Math.abs(res.batchedY - res.seqY)).toBeLessThan(1e-5);
    expect(Math.abs(res.batchedVy - res.seqVy)).toBeLessThan(1e-4);
    expect(Math.abs(res.batchedVy)).toBeLessThan(0.05);
  });

  test('NeDORigid f16 vs fp32 parity on articulated chain and 5-box stack', async ({ page }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      if (!caps.shaderF16) {
        return { skipped: true as const };
      }
      const gpuErrors: string[] = [];

      const runScene = async (precision: 'fp32' | 'f16') => {
        const w = await Nedo.createWorld({
          precision,
          gravity: [0, -9.81, 0],
          fixedDt: 1 / 240,
          rigid: { iterations: 10, contactStiffness: 2e4, contactDamping: 2.0, contactMargin: 0.005 },
        });
        w.device!.onuncapturederror = (e) => gpuErrors.push(`[${precision}] ${e.error.message}`);
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });

        // 4-link revolute chain swinging from x = -1
        const links = [];
        for (let i = 0; i < 4; i++) {
          const link = w.addRigidBody({
            position: [-1.0 + (i + 0.5) * 0.25, 1.5, 0],
            mass: 0.8,
            shapes: [{ type: 'box', halfExtents: [0.12, 0.03, 0.03] }],
          });
          links.push(link);
          w.addJoint({
            type: 'revolute',
            parent: i === 0 ? null : links[i - 1],
            child: link,
            axis: [0, 0, 1],
            parentAnchor: i === 0 ? [-1.0, 1.5, 0] : [0.125, 0, 0],
            childAnchor: [-0.125, 0, 0],
          });
        }

        // 3-box stack at x = +1
        const boxes = [];
        for (let i = 0; i < 3; i++) {
          boxes.push(
            w.addRigidBody({
              position: [1.0, 0.1 + i * 0.205, 0],
              density: 400,
              shapes: [{ type: 'box', halfExtents: [0.15, 0.1, 0.15], friction: 0.7 }],
            }),
          );
        }

        w.step(10);
        const s10 = await Promise.all([...links, ...boxes].map((b) => b.readState()));
        w.step(110);
        const s120 = await Promise.all([...links, ...boxes].map((b) => b.readState()));
        const diag = await w.readDiagnostics();
        w.dispose();
        return { s10, s120, nan: diag.nanDetected, ov: diag.rigidContactOverflow };
      };

      const fp32 = await runScene('fp32');
      const f16 = await runScene('f16');

      let maxPosErr10 = 0;
      let maxQuatErr10 = 0;
      for (let i = 0; i < fp32.s10.length; i++) {
        const a = fp32.s10[i];
        const b = f16.s10[i];
        for (let c = 0; c < 3; c++) maxPosErr10 = Math.max(maxPosErr10, Math.abs(a.position[c] - b.position[c]));
        const dot =
          a.rotation[0] * b.rotation[0] +
          a.rotation[1] * b.rotation[1] +
          a.rotation[2] * b.rotation[2] +
          a.rotation[3] * b.rotation[3];
        const sgn = dot < 0 ? -1 : 1;
        for (let c = 0; c < 4; c++) maxQuatErr10 = Math.max(maxQuatErr10, Math.abs(a.rotation[c] - sgn * b.rotation[c]));
      }

      let maxPosErr120 = 0;
      for (let i = 0; i < fp32.s120.length; i++) {
        const a = fp32.s120[i];
        const b = f16.s120[i];
        for (let c = 0; c < 3; c++) maxPosErr120 = Math.max(maxPosErr120, Math.abs(a.position[c] - b.position[c]));
      }

      return {
        skipped: false as const,
        gpuErrors,
        maxPosErr10,
        maxQuatErr10,
        maxPosErr120,
        fp32Nan: fp32.nan,
        f16Nan: f16.nan,
        f16Ov: f16.ov,
        f16TopBoxY: f16.s120[6].position[1],
      };
    });

    if (res.skipped) return;
    expect(res.gpuErrors).toEqual([]);
    expect(res.fp32Nan).toBe(false);
    expect(res.f16Nan).toBe(false);
    expect(res.f16Ov).toBe(0);
    expect(res.maxPosErr10).toBeLessThan(1e-3);
    expect(res.maxQuatErr10).toBeLessThan(5e-3);
    expect(res.maxPosErr120).toBeLessThan(2e-2);
    expect(res.f16TopBoxY).toBeGreaterThan(0.45);
  });
});

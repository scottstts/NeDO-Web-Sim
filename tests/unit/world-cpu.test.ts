import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  ClothPresets,
  ConfigValidationError,
  SoftBodyPresets,
  computeBarycentricEmbedding,
  createClothGrid,
  createTetBox,
  createWorld,
} from '../../src/index.ts';
import { createThreeBinding } from '../../src/three/index.ts';
import { countTriangleIntersections } from '../../src/testing/index.ts';

describe('World public API lifecycle & CPU reference simulation', () => {
  it('simulates pinned cloth + jelly soft body + plane collider with fixed-step accumulator', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 300,
      solverIterations: 5,
      maxSubsteps: 5,
    });

    const clothMesh = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0] });
    const cloth = world.addCloth({
      positions: clothMesh.positions,
      triangles: clothMesh.triangles,
      material: ClothPresets.cotton,
      pinnedVertices: [0, 2],
      label: 'test-cloth',
    });

    const boxMesh = createTetBox({ size: [0.15, 0.15, 0.15], cells: [1, 1, 1], center: [0.6, 0.3, 0] });
    const jelly = world.addSoftBody({
      positions: boxMesh.positions,
      tetrahedra: boxMesh.tetrahedra,
      material: SoftBodyPresets.jelly,
      label: 'test-jelly',
    });

    const floor = world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
    expect(world.getStats().bodyCount).toBe(2);
    expect(world.getStats().colliderCount).toBe(1);

    // Advance 1/60s => 5 substeps at 1/300s
    const ran = world.advance(1 / 60);
    expect(ran).toBe(5);
    expect(world.stepCount).toBe(5);
    expect(world.simTime).toBeCloseTo(5 / 300, 6);

    const clothPos = await cloth.readPositions();
    // Pinned corners must remain exact
    expect(clothPos[0]).toBeCloseTo(clothMesh.positions[0], 6);
    expect(clothPos[1]).toBeCloseTo(clothMesh.positions[1], 6);
    // Free center vertex (index 4) must drop under gravity
    expect(clothPos[4 * 3 + 1]).toBeLessThan(clothMesh.positions[4 * 3 + 1]);

    const jellyPos = await jelly.readPositions();
    expect(jellyPos[1]).toBeLessThan(boxMesh.positions[1]);

    const diag = await world.readDiagnostics();
    expect(diag.nanDetected).toBe(false);
    expect(diag.invertedTetCount).toBe(0);
    expect(diag.groupGradRms.length).toBe(2);

    // Test grab handle & impulse & removal & disposal
    const grab = cloth.grab(4, [0, 0.8, 0], 500);
    world.step(2);
    grab.release();

    jelly.applyImpulse([0, 0.5, 0]);
    world.step(1);

    world.removeCollider(floor);
    world.removeBody(cloth);
    expect(world.getStats().bodyCount).toBe(1);
    world.dispose();
    expect(world.isDisposed).toBe(true);
  });

  it('rejects malformed deformable reset snapshots without changing live state', async () => {
    const world = await createWorld({ backend: 'cpu-ref', gravity: [0, 0, 0] });
    try {
      const grid = createClothGrid({ segmentsX: 1, segmentsY: 1 });
      const cage = createTetBox({ cells: [1, 1, 1], center: [2, 0.5, 0] });
      const bodies = [
        world.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0] }),
        world.addSoftBody({ positions: cage.positions, tetrahedra: cage.tetrahedra }),
      ];
      world.step();
      for (const body of bodies) {
        const beforePos = await body.readPositions();
        const beforeVel = await body.readVelocities();
        const nextPos = beforePos.map((value, i) => value + (i % 3 === 0 ? 1 : 0));
        const nextVel = new Float32Array(beforeVel.length).fill(0.25);

        expect(() => body.reset(nextPos.subarray(0, 3))).toThrow(ConfigValidationError);
        expect(() => body.reset(nextPos, new Float32Array(nextVel.length + 3))).toThrow(ConfigValidationError);
        const invalidVel = nextVel.slice();
        invalidVel[3] = NaN;
        expect(() => body.reset(nextPos, invalidVel)).toThrow(ConfigValidationError);
        const invalidPos = nextPos.slice();
        invalidPos[2] = Infinity;
        expect(() => body.reset(invalidPos, nextVel)).toThrow(ConfigValidationError);
        expect(await body.readPositions()).toEqual(beforePos);
        expect(await body.readVelocities()).toEqual(beforeVel);

        body.reset(nextPos, nextVel);
        expect(await body.readPositions()).toEqual(nextPos);
        expect(await body.readVelocities()).toEqual(nextVel);
      }
    } finally {
      world.dispose();
    }
  });

  it('detects strict triangle-triangle intersection correctly in testing helper', () => {
    const pos = new Float32Array([
      // Triangle 0 in XZ plane at y = 0
      -1, 0, -1,  1, 0, -1,  0, 0, 1,
      // Triangle 1 piercing through Triangle 0 vertically
      0, -1, 0,   0, 1, 0,   0.5, 0, 0,
    ]);
    const tris = new Uint32Array([0, 1, 2, 3, 4, 5]);
    expect(countTriangleIntersections(pos, tris)).toBe(1);
  });

  it('keeps body.material live, syncs non-density CPU material updates, and guards disposed handles', async () => {
    const world = await createWorld({ backend: 'cpu-ref', solverIterations: 3 });
    const g0 = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0] });
    const g1 = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [1, 0.5, 0] });
    const c0 = world.addCloth({ positions: g0.positions, triangles: g0.triangles, material: ClothPresets.cotton, pinnedVertices: [0, 2] });
    const c1 = world.addCloth({ positions: g1.positions, triangles: g1.triangles, material: ClothPresets.cotton, pinnedVertices: [0, 2] });

    // 1. Live material getter + CPU material sync
    expect(c0.material.triKe).toBe(ClothPresets.cotton.triKe);
    c0.setMaterial({ triKe: 43, dampingRate: 8.0 });
    expect(c0.material.triKe).toBe(43);
    expect(c0.material.dampingRate).toBe(8.0);

    world.step(5);
    const p0 = await c0.readPositions();
    const p1 = await c1.readPositions();
    // Higher damping & stiffness on c0 must visibly diverge from c1
    expect(Math.abs(p0[4 * 3 + 1] - p1[4 * 3 + 1])).toBeGreaterThan(1e-5);

    // 2. Removed body handle throws instead of returning surviving body's data
    world.removeBody(c0);
    expect(c0.isDisposed).toBe(true);
    await expect(c0.readPositions()).rejects.toThrow(ConfigValidationError);
    await expect(c0.readVelocities()).rejects.toThrow(ConfigValidationError);
    expect(() => c0.grab(0, [0, 0, 0])).toThrow(ConfigValidationError);

    // Surviving body remains readable and unaffected
    const p1After = await c1.readPositions();
    expect(p1After[4 * 3 + 1]).toBeCloseTo(p1[4 * 3 + 1], 6);
    world.dispose();
  });

  it('preserves live CPU state on spawn/remove, zero/targeted impulses, targetless pins, and CPU barycentric skinning', async () => {
    // Compare uninterrupted control vs world that spawns/removes an unrelated body
    const makeControl = async () => {
      const w = await createWorld({ backend: 'cpu-ref', solverIterations: 3 });
      const g = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0] });
      const b = w.addCloth({ positions: g.positions, triangles: g.triangles, pinnedVertices: [0, 2] });
      w.step(8);
      return { w, b, g };
    };

    const ctrl = await makeControl();
    ctrl.w.step(6);
    const ctrlPos = await ctrl.b.readPositions();
    ctrl.w.dispose();

    const dyn = await makeControl();
    const extra = dyn.w.addCloth({
      positions: dyn.g.positions,
      triangles: dyn.g.triangles,
      initialPositions: new Float32Array(dyn.g.positions.map((v, i) => (i % 3 === 0 ? v + 2.0 : v))),
    });
    dyn.w.step(3);
    dyn.w.removeBody(extra);
    dyn.w.step(3);
    const dynPos = await dyn.b.readPositions();
    for (let i = 0; i < ctrlPos.length; i++) {
      expect(Math.abs(dynPos[i] - ctrlPos[i])).toBeLessThan(1e-5);
    }

    // Zero impulse leaves velocity unchanged; targetless pin captures moving position
    const vBefore = await dyn.b.readVelocities();
    dyn.b.applyImpulse([0, 0, 0], 4);
    const vAfterZero = await dyn.b.readVelocities();
    expect(vAfterZero[4 * 3 + 1]).toBeCloseTo(vBefore[4 * 3 + 1], 7);

    const pPin = await dyn.b.readPositions();
    const pinnedY = pPin[4 * 3 + 1];
    expect(pinnedY).toBeLessThan(0.99); // has fallen from y=1.0
    dyn.b.pinVertex(4);
    dyn.w.step(5);
    const pAfterPin = await dyn.b.readPositions();
    expect(pAfterPin[4 * 3 + 1]).toBeCloseTo(pinnedY, 5);
    dyn.w.dispose();

    // CPU ThreeBinding barycentric skinning with different visual vertex count & deformed normals
    const wSkin = await createWorld({ backend: 'cpu-ref', solverIterations: 3 });
    const cage = createTetBox({ size: [0.4, 0.4, 0.4], cells: [1, 1, 1], center: [0, 0.5, 0] });
    const soft = wSkin.addSoftBody({
      positions: cage.positions,
      tetrahedra: cage.tetrahedra,
      material: SoftBodyPresets.jelly,
      pinnedVertices: [0, 1, 2, 3],
    });
    const visGeom = new THREE.SphereGeometry(0.15, 8, 6);
    visGeom.translate(0, 0.5, 0);
    const visPosInit = new Float32Array(visGeom.getAttribute('position').array);
    const embedding = computeBarycentricEmbedding(visPosInit, cage.positions, cage.tetrahedra);
    const mesh = new THREE.Mesh(visGeom, new THREE.MeshStandardMaterial());
    const dummyRenderer = { domElement: {} as HTMLCanvasElement };
    const binding = createThreeBinding({ renderer: dummyRenderer, world: wSkin, body: soft, mesh, embedding });

    wSkin.step(6);
    binding.update(); // synchronous in CPU mode!
    const skinnedPos = visGeom.getAttribute('position').array as Float32Array;
    const cagePos = await soft.readPositions();
    // Verify every visual vertex matches exact barycentric interpolation of deformed cage
    let maxBaryErr = 0;
    for (let rv = 0; rv < visGeom.getAttribute('position').count; rv++) {
      const t = embedding.tetIds[rv];
      const w0 = embedding.weights[rv * 4];
      const w1 = embedding.weights[rv * 4 + 1];
      const w2 = embedding.weights[rv * 4 + 2];
      const w3 = embedding.weights[rv * 4 + 3];
      for (let c = 0; c < 3; c++) {
        const expected =
          w0 * cagePos[cage.tetrahedra[t * 4] * 3 + c] +
          w1 * cagePos[cage.tetrahedra[t * 4 + 1] * 3 + c] +
          w2 * cagePos[cage.tetrahedra[t * 4 + 2] * 3 + c] +
          w3 * cagePos[cage.tetrahedra[t * 4 + 3] * 3 + c];
        maxBaryErr = Math.max(maxBaryErr, Math.abs(skinnedPos[rv * 3 + c] - expected));
      }
    }
    expect(maxBaryErr).toBeLessThan(1e-5);
    binding.dispose();
    wSkin.dispose();
  });

  it('supports analytic cylinder collider, per-body contactRadius, bulk forces, telemetry, and sleeping/wake', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 200,
      solverIterations: 4,
      sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.02 },
    });

    const boxA = createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [0, 0.155, 0] });
    const soft = world.addSoftBody({
      positions: boxA.positions,
      tetrahedra: boxA.tetrahedra,
      material: { ...SoftBodyPresets.firmGel, contactRadius: 0.004, dampingRate: 8.0, strainDamping: 0.003 },
    });

    // Analytic cylinder centered at y=0.05, halfHeight=0.05 -> top cap at y=0.10
    world.addCollider({ type: 'cylinder', center: [0, 0.05, 0], radius: 0.25, halfHeight: 0.05 });

    // Drop & settle onto cylinder top cap
    world.step(40);
    const tel = await world.readTelemetry();
    expect(tel.length).toBe(1);
    expect(tel[0].bodyId).toBe(soft.id);
    expect(tel[0].totalMass).toBeGreaterThan(0.5);
    // Box bottom must be supported near cylinder top (y=0.10), not falling to y < 0.05
    expect(tel[0].aabbMin[1]).toBeGreaterThan(0.09);
    expect(tel[0].contactVertexCount).toBeGreaterThan(0);
    expect(tel[0].groundedMassFraction).toBeGreaterThan(0);
    expect(tel[0].totalContactLoad).toBeGreaterThan(0);

    // Wait until it enters sleep
    for (let i = 0; i < 60 && !soft.isSleeping; i++) {
      world.step(4);
    }
    expect(soft.isSleeping).toBe(true);
    const posSleepBefore = await soft.readPositions();
    world.step(10); // skipped while sleeping!
    expect(world.getStats().lastSubstepCount).toBe(0);
    const posSleepAfter = await soft.readPositions();
    expect(posSleepAfter[1]).toBeCloseTo(posSleepBefore[1], 7);

    // Bulk external forces wake the body immediately
    const bulkF = new Float32Array(soft.vertexCount * 3);
    for (let i = 0; i < soft.vertexCount; i++) bulkF[i * 3 + 1] = 20.0;
    soft.setExternalForces(bulkF);
    expect(soft.isSleeping).toBe(false);
    world.step(4);
    expect(world.getStats().lastSubstepCount).toBe(4);
    const posWoken = await soft.readPositions();
    expect(posWoken[1]).toBeGreaterThan(posSleepBefore[1]);

    // Non-blocking readback stream works in CPU-ref mode too
    const stream = soft.createReadbackStream({ includeVelocities: true });
    expect(stream.scheduleReadback()).toBe(true);
    const sp = new Float32Array(soft.vertexCount * 3);
    const sv = new Float32Array(soft.vertexCount * 3);
    expect(stream.consumeLatest(sp, sv)).toBe(true);
    expect(sp[1]).toBeCloseTo(posWoken[1], 6);
    stream.dispose();

    world.dispose();
  });
});

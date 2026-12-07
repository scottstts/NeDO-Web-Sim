import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  SoftBodyPresets,
  createClothGrid,
  createTetBox,
  createWorld,
} from '../../src/index.ts';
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
});

import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  SoftBodyPresets,
  createClothGrid,
  createTetBox,
  createWorld,
} from '../../src/index.ts';

describe('Multi-instance scaling, rebuild-free enable/disable, and per-group sleep (CPU ref)', () => {
  it('supports descriptor enabled: false and rebuild-free body.setEnabled(false/true) without colliding while disabled', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 300,
      solverIterations: 4,
      contact: {
        dat: true,
        selfContact: true,
        queryRadius: 0.03,
        clothContactRadius: 0.01,
      },
    });

    let rebuildCount = 0;
    world.on('topologyRebuilt', () => {
      rebuildCount++;
    });

    const boxA = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [0, 0.15, 0] });
    const boxB = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [0, 0.32, 0] });
    const clothMesh = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [1.0, 0.4, 0] });

    // Start boxA disabled directly via descriptor
    const bodyA = world.addSoftBody({
      positions: boxA.positions,
      tetrahedra: boxA.tetrahedra,
      material: SoftBodyPresets.rubber,
      enabled: false,
      label: 'disabled-blocker',
    });
    // Active bodyB positioned directly above bodyA
    const bodyB = world.addSoftBody({
      positions: boxB.positions,
      tetrahedra: boxB.tetrahedra,
      material: SoftBodyPresets.rubber,
      label: 'falling-box',
    });
    const cloth = world.addCloth({
      positions: clothMesh.positions,
      triangles: clothMesh.triangles,
      material: ClothPresets.cotton,
      pinnedVertices: [0, 2],
      label: 'toggle-cloth',
    });

    expect(bodyA.isEnabled).toBe(false);
    expect(bodyB.isEnabled).toBe(true);
    expect(cloth.isEnabled).toBe(true);

    // Step once to trigger initial topology build
    world.step(1);
    expect(rebuildCount).toBe(1);

    const posA0 = await bodyA.readPositions();
    // Simulate 30 substeps: bodyA must remain completely frozen, and bodyB must fall straight through bodyA's Y-band
    world.step(30);
    const posA1 = await bodyA.readPositions();
    const posB1 = await bodyB.readPositions();

    for (let i = 0; i < posA0.length; i++) {
      expect(posA1[i]).toBe(posA0[i]);
    }
    // Check bodyB fell freely under gravity (~0.5 * 9.81 * (31/300)^2 ≈ 0.052m)
    const meanYB0 = boxB.positions.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxB.vertexCount;
    const meanYB1 = posB1.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxB.vertexCount;
    expect(meanYB0 - meanYB1).toBeGreaterThan(0.035);

    // Disable cloth without rebuilding topology
    cloth.setEnabled(false);
    expect(cloth.isEnabled).toBe(false);
    const clothPosFrozen = await cloth.readPositions();
    world.step(15);
    const clothPosAfter = await cloth.readPositions();
    for (let i = 0; i < clothPosFrozen.length; i++) {
      expect(clothPosAfter[i]).toBe(clothPosFrozen[i]);
    }
    expect(rebuildCount).toBe(1);

    // Re-enable bodyA and cloth without rebuilding topology
    bodyA.setEnabled(true);
    cloth.setEnabled(true);
    expect(bodyA.isEnabled).toBe(true);
    expect(cloth.isEnabled).toBe(true);
    world.step(15);
    expect(rebuildCount).toBe(1);

    const posA2 = await bodyA.readPositions();
    const meanYA0 = posA0.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxA.vertexCount;
    const meanYA2 = posA2.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxA.vertexCount;
    expect(meanYA2).toBeLessThan(meanYA0 - 0.005);

    const clothPosResumed = await cloth.readPositions();
    expect(clothPosResumed[4 * 3 + 1]).toBeLessThan(clothPosFrozen[4 * 3 + 1] - 1e-4);

    world.dispose();
  });

  it('sleeps settled bodies independently while keeping awake bodies simulating, and wakes cleanly on interaction', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 200,
      solverIterations: 4,
      sleeping: {
        enabled: true,
        speedThreshold: 0.08,
        quietTime: 0.04, // 8 substeps at 1/200s
      },
      contact: {
        dat: false,
        selfContact: false,
      },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

    // Body A starts resting directly on the floor with strong damping so it sleeps quickly
    const boxA = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [0, 0.062, 0] });
    const bodyA = world.addSoftBody({
      positions: boxA.positions,
      tetrahedra: boxA.tetrahedra,
      material: { ...SoftBodyPresets.rubber, dampingRate: 30.0 },
      label: 'sleeper',
    });

    // Body B starts high up and keeps falling/moving well past body A's sleep time
    const boxB = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [1.5, 2.5, 0] });
    const bodyB = world.addSoftBody({
      positions: boxB.positions,
      tetrahedra: boxB.tetrahedra,
      material: { ...SoftBodyPresets.rubber, dampingRate: 0.1 },
      label: 'awake-faller',
    });

    // Step until bodyA sleeps while bodyB is still falling
    for (let s = 0; s < 40; s++) {
      world.step(1);
      if (bodyA.isSleeping) break;
    }

    expect(bodyA.isSleeping).toBe(true);
    expect(bodyB.isSleeping).toBe(false);

    // Record bodyA & bodyB positions, then step 15 more substeps
    const posASleep0 = await bodyA.readPositions();
    const posBAwake0 = await bodyB.readPositions();
    world.step(15);
    const posASleep1 = await bodyA.readPositions();
    const posBAwake1 = await bodyB.readPositions();

    // Sleeping bodyA must stay strictly frozen while awake bodyB continues falling
    for (let i = 0; i < posASleep0.length; i++) {
      expect(posASleep1[i]).toBe(posASleep0[i]);
    }
    const meanYB0 = posBAwake0.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxB.vertexCount;
    const meanYB1 = posBAwake1.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxB.vertexCount;
    expect(meanYB0 - meanYB1).toBeGreaterThan(0.05);

    // Waking bodyA via impulse must immediately clear isSleeping and move it upward
    bodyA.applyImpulse([0, 3.0, 0]);
    expect(bodyA.isSleeping).toBe(false);
    world.step(10);
    const posAWoke = await bodyA.readPositions();
    const meanYASleep = posASleep1.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxA.vertexCount;
    const meanYAWoke = posAWoke.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / boxA.vertexCount;
    expect(meanYAWoke).toBeGreaterThan(meanYASleep + 0.01);

    world.dispose();
  });

  it('matches isolated single-body trajectory when simulated alongside > 8 independent solver groups', async () => {
    const heroMesh = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 0.8, 0] });

    // Isolated baseline world (1 body, 1 group)
    const soloWorld = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 300,
      solverIterations: 4,
      contact: { dat: false, selfContact: false },
    });
    const soloHero = soloWorld.addCloth({
      positions: heroMesh.positions,
      triangles: heroMesh.triangles,
      material: ClothPresets.cotton,
      pinnedVertices: [0, 2],
    });
    soloWorld.step(10);
    const soloPos = await soloHero.readPositions();
    soloWorld.dispose();

    // Crowded world: 12 independent bodies (> 8 groups) with mixed cloth & soft bodies
    const crowdedWorld = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 300,
      solverIterations: 4,
      contact: { dat: false, selfContact: false },
    });

    const handles = [];
    for (let i = 0; i < 12; i++) {
      const cx = i * 2.0;
      if (i === 7) {
        handles.push(
          crowdedWorld.addCloth({
            positions: heroMesh.positions,
            triangles: heroMesh.triangles,
            material: ClothPresets.cotton,
            pinnedVertices: [0, 2],
          }),
        );
      } else if (i % 2 === 0) {
        const g = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [cx, 0.7, 0] });
        handles.push(
          crowdedWorld.addCloth({
            positions: g.positions,
            triangles: g.triangles,
            material: ClothPresets.silk,
            pinnedVertices: [0],
          }),
        );
      } else {
        const b = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [cx, 0.6, 0] });
        handles.push(
          crowdedWorld.addSoftBody({
            positions: b.positions,
            tetrahedra: b.tetrahedra,
            material: SoftBodyPresets.jelly,
          }),
        );
      }
    }

    crowdedWorld.step(10);
    const crowdedHeroPos = await handles[7]!.readPositions();
    const diag = await crowdedWorld.readDiagnostics();

    expect(diag.nanDetected).toBe(false);
    expect(diag.invertedTetCount).toBe(0);
    expect(diag.groupGradRms.length).toBe(12);

    let maxErr = 0;
    for (let i = 0; i < soloPos.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(crowdedHeroPos[i] - soloPos[i]));
    }
    expect(maxErr).toBeLessThan(1e-6);

    crowdedWorld.dispose();
  });
});

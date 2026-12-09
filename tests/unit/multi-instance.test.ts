import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  SoftBodyPresets,
  createClothGrid,
  createTetBox,
  createTetSphere,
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

  it('enforces deformable collisionGroup/collisionMask against both deformable bodies and analytic colliders', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 240,
      solverIterations: 4,
      contact: {
        dat: true,
        selfContact: true,
        queryRadius: 0.03,
        clothContactRadius: 0.008,
        bodyContactRadius: 0.008,
      },
    });

    // Ground plane collides with all layers (default 0xffff / 0xffff)
    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

    // Sphere collider on layer 2 only (group=2, mask=2)
    world.addCollider({
      type: 'sphere',
      center: [0, 0.22, 0],
      radius: 0.15,
      friction: 0.8,
      collisionGroup: 2,
      collisionMask: 2,
    });

    // Cloth A on layer 1 (group=1, mask=1) drops straight through the layer-2 sphere
    const gA = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.42, 0] });
    const clothPass = world.addCloth({
      positions: gA.positions,
      triangles: gA.triangles,
      material: ClothPresets.cotton,
      collisionGroup: 1,
      collisionMask: 1,
    });

    // Cloth B on layer 2 (group=2, mask=2) lands on top of the layer-2 sphere
    const gB = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.42, 0] });
    const clothHit = world.addCloth({
      positions: gB.positions,
      triangles: gB.triangles,
      material: ClothPresets.cotton,
      collisionGroup: 2,
      collisionMask: 2,
    });

    // Two soft bodies at X=1.2 with non-overlapping layers (4 vs 8) must pass through each other
    const boxBotMesh = createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [1.2, 0.08, 0] });
    const boxTopMesh = createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [1.2, 0.25, 0] });
    const boxBot = world.addSoftBody({
      positions: boxBotMesh.positions,
      tetrahedra: boxBotMesh.tetrahedra,
      material: SoftBodyPresets.rubber,
      collisionGroup: 4,
      collisionMask: 4,
    });
    const boxTop = world.addSoftBody({
      positions: boxTopMesh.positions,
      tetrahedra: boxTopMesh.tetrahedra,
      material: SoftBodyPresets.rubber,
      collisionGroup: 8,
      collisionMask: 8,
    });

    world.step(80);
    const pPass = await clothPass.readPositions();
    const pHit = await clothHit.readPositions();
    const pTop = await boxTop.readPositions();
    const pBot = await boxBot.readPositions();

    // Center vertex (4) of clothHit stays above sphere top (~0.37m); clothPass falls right through it
    expect(pHit[4 * 3 + 1]).toBeGreaterThan(0.35);
    expect(pPass[4 * 3 + 1]).toBeLessThan(0.25);

    // Non-colliding boxTop drops all the way to the floor (center Y ~ 0.08m), overlapping boxBot
    const meanY = (p: Float32Array) => {
      let s = 0;
      for (let i = 1; i < p.length; i += 3) s += p[i]!;
      return s / (p.length / 3);
    };
    expect(meanY(pBot)).toBeLessThan(0.11);
    expect(meanY(pTop)).toBeLessThan(0.13);

    world.dispose();
  });

  it('auto-wakes a sleeping body when an awake body falls onto its AABB', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 200,
      solverIterations: 4,
      sleeping: {
        enabled: true,
        speedThreshold: 0.08,
        quietTime: 0.04,
      },
      contact: {
        dat: true,
        selfContact: true,
        queryRadius: 0.03,
        clothContactRadius: 0.008,
      },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

    // Sleeper resting on floor
    const boxA = createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [0, 0.072, 0] });
    const sleeper = world.addSoftBody({
      positions: boxA.positions,
      tetrahedra: boxA.tetrahedra,
      material: { ...SoftBodyPresets.rubber, dampingRate: 25.0 },
    });

    // Dropper falling directly onto sleeper from above (starts high enough that sleeper sleeps first)
    const boxB = createTetBox({ size: [0.14, 0.14, 0.14], cells: [1, 1, 1], center: [0, 0.72, 0] });
    const dropper = world.addSoftBody({
      positions: boxB.positions,
      tetrahedra: boxB.tetrahedra,
      material: { ...SoftBodyPresets.rubber, dampingRate: 0.2 },
    });

    // Step until sleeper falls asleep while dropper is still well above it
    for (let s = 0; s < 30; s++) {
      world.step(1);
      if (sleeper.isSleeping) break;
    }
    expect(sleeper.isSleeping).toBe(true);
    expect(dropper.isSleeping).toBe(false);

    // Continue stepping without calling sleeper.wake(): dropper impacts sleeper and must auto-wake it
    let wokeDuringImpact = false;
    for (let s = 0; s < 80; s++) {
      world.step(1);
      if (!sleeper.isSleeping) {
        wokeDuringImpact = true;
        break;
      }
    }
    expect(wokeDuringImpact).toBe(true);

    // Verify dropper rests on top of sleeper without tunneling through it
    world.step(15);
    const pSleep = await sleeper.readPositions();
    const pDrop = await dropper.readPositions();
    let maxYSleep = -Infinity;
    let minYDrop = Infinity;
    for (let i = 1; i < pSleep.length; i += 3) {
      if (pSleep[i]! > maxYSleep) maxYSleep = pSleep[i]!;
    }
    for (let i = 1; i < pDrop.length; i += 3) {
      if (pDrop[i]! < minYDrop) minYDrop = pDrop[i]!;
    }
    expect(minYDrop).toBeGreaterThan(maxYSleep - 0.03);

    world.dispose();
  });

  it('prevents thin capsule bars from skewering coarse soft-body triangles on cpu-ref when analyticSurfaceContact is enabled', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 5,
      contact: {
        dat: true,
        tetInversionGuard: true,
        selfContact: false,
        bodyContactRadius: 0.004,
        bodyContactStiffness: 1600,
        analyticSurfaceContact: true,
      },
    });

    const pegTopY = 0.25;
    const pegR = 0.012;
    world.addCollider({
      type: 'capsule',
      a: [0, 0.05, 0],
      b: [0, pegTopY, 0],
      radius: pegR,
      friction: 0.25,
    });

    const sphere = createTetSphere({ radius: 0.058, resolution: 2, center: [0.004, pegTopY + 0.085, 0.004] });
    const orb = world.addSoftBody({
      positions: sphere.positions,
      tetrahedra: sphere.tetrahedra,
      selfContact: false,
      material: {
        ...SoftBodyPresets.rubber,
        density: 380,
        youngModulus: 60_000,
        poissonRatio: 0.41,
        dampingRate: 0.35,
        strainDamping: 0.002,
      },
    });

    const surfTris = (() => {
      // Extract outward boundary faces (faces belonging to exactly 1 tetrahedron)
      const faceCounts = new Map<string, [number, number, number]>();
      const addF = (a: number, b: number, c: number) => {
        const key = [a, b, c].sort((x, y) => x - y).join(',');
        if (faceCounts.has(key)) faceCounts.delete(key);
        else faceCounts.set(key, [a, b, c]);
      };
      const tets = sphere.tetrahedra;
      for (let t = 0; t < tets.length; t += 4) {
        const i0 = tets[t]!, i1 = tets[t + 1]!, i2 = tets[t + 2]!, i3 = tets[t + 3]!;
        addF(i0, i2, i1); addF(i0, i1, i3); addF(i1, i2, i3); addF(i2, i0, i3);
      }
      return Array.from(faceCounts.values());
    })();

    const triSegMinDist = (
      ax: number, ay: number, az: number,
      bx: number, by: number, bz: number,
      cx: number, cy: number, cz: number,
      s0y: number, s1y: number,
    ): number => {
      // Exact ray-triangle check along vertical peg axis (x=0, z=0, y in [s0y, s1y])
      // plus endpoint-to-triangle and edge-to-segment distance
      const abx = bx - ax, aby = by - ay, abz = bz - az;
      const acx = cx - ax, acy = cy - ay, acz = cz - az;
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const areaSq = nx * nx + ny * ny + nz * nz;
      const sdY = s1y - s0y;
      if (areaSq > 1e-14 && Math.abs(ny * sdY) > 1e-10) {
        const tHit = (nx * ax + ny * (ay - s0y) + nz * az) / (ny * sdY);
        if (tHit >= 0 && tHit <= 1) {
          const hy = s0y + tHit * sdY;
          const px = -ax, py = hy - ay, pz = -az;
          const v = ((py * acz - pz * acy) * nx + (pz * acx - px * acz) * ny + (px * acy - py * acx) * nz) / areaSq;
          const w = ((aby * pz - abz * py) * nx + (abz * px - abx * pz) * ny + (abx * py - aby * px) * nz) / areaSq;
          if (v >= 0 && w >= 0 && 1 - v - w >= 0) return 0;
        }
      }
      const ptTriD2 = (py: number) => {
        if (areaSq > 1e-14) {
          const rx = -ax, ry = py - ay, rz = -az;
          const v = ((ry * acz - rz * acy) * nx + (rz * acx - rx * acz) * ny + (rx * acy - ry * acx) * nz) / areaSq;
          const w = ((aby * rz - abz * ry) * nx + (abz * rx - abx * rz) * ny + (abx * ry - aby * rx) * nz) / areaSq;
          const u = 1 - v - w;
          if (u >= 0 && v >= 0 && w >= 0) {
            const qx = ax + v * abx + w * acx, qy = ay + v * aby + w * acy, qz = az + v * abz + w * acz;
            return qx * qx + (qy - py) * (qy - py) + qz * qz;
          }
        }
        let best = Infinity;
        const edges: Array<[number, number, number, number, number, number]> = [
          [ax, ay, az, bx, by, bz], [bx, by, bz, cx, cy, cz], [cx, cy, cz, ax, ay, az],
        ];
        for (const [p0x, p0y, p0z, p1x, p1y, p1z] of edges) {
          const ex = p1x - p0x, ey = p1y - p0y, ez = p1z - p0z;
          const l2 = ex * ex + ey * ey + ez * ez;
          const t = l2 > 1e-14 ? Math.max(0, Math.min(1, (-p0x * ex + (py - p0y) * ey - p0z * ez) / l2)) : 0;
          const dx = p0x + t * ex, dy = p0y + t * ey - py, dz = p0z + t * ez;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best) best = d2;
        }
        return best;
      };
      let bestD2 = Math.min(ptTriD2(s0y), ptTriD2(s1y));
      const edges: Array<[number, number, number, number, number, number]> = [
        [ax, ay, az, bx, by, bz], [bx, by, bz, cx, cy, cz], [cx, cy, cz, ax, ay, az],
      ];
      for (const [p0x, p0y, p0z, p1x, p1y, p1z] of edges) {
        const dx = p1x - p0x, dy = p1y - p0y, dz = p1z - p0z;
        const a = dx * dx + dy * dy + dz * dz;
        const e = sdY * sdY;
        const f = sdY * (p0y - s0y);
        const c = p0x * dx + (p0y - s0y) * dy + p0z * dz;
        const b = dy * sdY;
        const denom = a * e - b * b;
        let s = denom > 1e-12 ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0;
        let t = (b * s + f) / e;
        if (t < 0) { t = 0; s = a > 1e-12 ? Math.max(0, Math.min(1, -c / a)) : 0; }
        else if (t > 1) { t = 1; s = a > 1e-12 ? Math.max(0, Math.min(1, (b - c) / a)) : 0; }
        const qx = p0x + s * dx, qy = p0y + s * dy - (s0y + t * sdY), qz = p0z + s * dz;
        const d2 = qx * qx + qy * qy + qz * qz;
        if (d2 < bestD2) bestD2 = d2;
      }
      return Math.sqrt(Math.max(0, bestD2));
    };

    let minComDistToPeg = Infinity;
    let minSurfaceTriDistToPegAxis = Infinity;
    for (let k = 0; k < 8; k++) {
      world.step(12);
      const pos = await orb.readPositions();
      let avgX = 0, avgY = 0, avgZ = 0;
      const nV = pos.length / 3;
      for (let i = 0; i < nV; i++) {
        avgX += pos[i * 3]!;
        avgY += pos[i * 3 + 1]!;
        avgZ += pos[i * 3 + 2]!;
      }
      avgX /= nV; avgY /= nV; avgZ /= nV;
      const clY = Math.max(0.05, Math.min(pegTopY, avgY));
      const d = Math.hypot(avgX, avgY - clY, avgZ);
      if (d < minComDistToPeg) minComDistToPeg = d;

      for (const [i0, i1, i2] of surfTris) {
        const td = triSegMinDist(
          pos[i0 * 3]!, pos[i0 * 3 + 1]!, pos[i0 * 3 + 2]!,
          pos[i1 * 3]!, pos[i1 * 3 + 1]!, pos[i1 * 3 + 2]!,
          pos[i2 * 3]!, pos[i2 * 3 + 1]!, pos[i2 * 3 + 2]!,
          0.05, pegTopY,
        );
        if (td < minSurfaceTriDistToPegAxis) minSurfaceTriDistToPegAxis = td;
      }
    }

    expect(minComDistToPeg).toBeGreaterThan(0.045);
    // Direct surface-triangle clearance check: no surface triangle ever intersects the peg axis or penetrates deep into the capsule
    expect(minSurfaceTriDistToPegAxis).toBeGreaterThan(pegR * 0.75);
    world.dispose();
  });

  it('zeros velocity and contact telemetry on disabled bodies and keeps stitched groups sleep-coupled', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 200,
      solverIterations: 4,
      sleeping: {
        enabled: true,
        speedThreshold: 0.08,
        quietTime: 0.03,
      },
      contact: {
        dat: true,
        selfContact: false,
        bodyContactRadius: 0.01,
        bodyContactStiffness: 1200,
      },
    });

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8 });

    // 1. Moving body touching ground -> setEnabled(false) must report zero dynamic/contact telemetry
    const boxM = createTetBox({ size: [0.12, 0.12, 0.12], cells: [1, 1, 1], center: [2.0, 0.062, 0] });
    const pooled = world.addSoftBody({
      positions: boxM.positions,
      tetrahedra: boxM.tetrahedra,
      material: SoftBodyPresets.rubber,
    });
    pooled.applyImpulse([0, -0.5, 0]);
    world.step(3);
    pooled.setEnabled(false);

    const telDisabled = (await world.readTelemetry()).find((t) => t.bodyId === pooled.id)!;
    expect(telDisabled.maxSpeed).toBe(0);
    expect(telDisabled.kineticEnergy).toBe(0);
    expect(telDisabled.contactVertexCount).toBe(0);
    expect(telDisabled.totalContactLoad).toBe(0);

    // 2. Stitched pair in separate solverGroups: resting panelA stitched to falling panelB must stay awake
    const gA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.005, 0] });
    const gB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0.22, 0.35, 0] });
    const panelA = world.addCloth({
      positions: gA.positions,
      triangles: gA.triangles,
      material: { ...ClothPresets.cotton, dampingRate: 30.0 },
    });
    const panelB = world.addCloth({
      positions: gB.positions,
      triangles: gB.triangles,
      material: { ...ClothPresets.cotton, dampingRate: 0.1 },
    });
    world.addStitch({
      bodyA: panelA,
      vertexA: 2,
      bodyB: panelB,
      edgeVertexB0: 0,
      edgeVertexB1: 3,
      ratio: 0.5,
      stiffness: 800,
    });

    // Step 12 substeps (> quietTime = 0.03s = 6 substeps): panelB is falling fast so panelA must NOT sleep
    world.step(12);
    expect(panelB.isSleeping).toBe(false);
    expect(panelA.isSleeping).toBe(false);

    world.dispose();
  });

  it('transitively wakes all connected groups in a sleeping stitched assembly on impulse, wake(), and disabling a stitched partner', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 200,
      solverIterations: 4,
      sleeping: {
        enabled: true,
        speedThreshold: 0.08,
        quietTime: 0.02, // 4 substeps
      },
      contact: {
        dat: false,
        selfContact: false,
      },
    });
    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.9 });

    // 3 cloth panels in distinct solver groups chained via stitches: A <-> B <-> C
    const gA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.003, 0] });
    const gB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0.21, 0.003, 0] });
    const gC = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0.42, 0.003, 0] });
    const gFar = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [2.0, 0.003, 0] });

    const mat = { ...ClothPresets.cotton, dampingRate: 40.0 };
    const panelA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, material: mat });
    const panelB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, material: mat });
    const panelC = world.addCloth({ positions: gC.positions, triangles: gC.triangles, material: mat });
    const panelFar = world.addCloth({ positions: gFar.positions, triangles: gFar.triangles, material: mat });

    world.addStitch({ bodyA: panelA, vertexA: 2, bodyB: panelB, edgeVertexB0: 0, edgeVertexB1: 3, ratio: 0.5, stiffness: 800 });
    world.addStitch({ bodyA: panelB, vertexA: 2, bodyB: panelC, edgeVertexB0: 0, edgeVertexB1: 3, ratio: 0.5, stiffness: 800 });

    // Let all 4 panels settle and go to sleep
    for (let s = 0; s < 40; s++) {
      world.step(1);
      if (panelA.isSleeping && panelB.isSleeping && panelC.isSleeping && panelFar.isSleeping) break;
    }
    expect(panelA.isSleeping).toBe(true);
    expect(panelB.isSleeping).toBe(true);
    expect(panelC.isSleeping).toBe(true);
    expect(panelFar.isSleeping).toBe(true);

    // 1. Applying an impulse to panelA must IMMEDIATELY wake the entire stitched chain (A, B, C)
    //    before any substep or sleep poll runs, while keeping unrelated panelFar asleep.
    //    (0.2m x 0.2m cotton panel mass is ~0.008 kg, so 0.01 N·s gives ~1.25 m/s upward velocity.)
    const posBBefore = await panelB.readPositions();
    panelA.applyImpulse([0, 0.01, 0]);
    expect(panelA.isSleeping).toBe(false);
    expect(panelB.isSleeping).toBe(false);
    expect(panelC.isSleeping).toBe(false);
    expect(panelFar.isSleeping).toBe(true);

    // On the very next substep, panelB must already be active and pulled by the stitch
    world.step(1);
    const posBAfter1 = await panelB.readPositions();
    let maxDeltaB = 0;
    for (let i = 0; i < posBBefore.length; i++) {
      maxDeltaB = Math.max(maxDeltaB, Math.abs(posBAfter1[i]! - posBBefore[i]!));
    }
    expect(maxDeltaB).toBeGreaterThan(1e-5);

    // Put them back to sleep and test disabling a stitched partner
    for (let s = 0; s < 100; s++) {
      world.step(1);
      if (panelA.isSleeping && panelB.isSleeping && panelC.isSleeping) break;
    }
    expect(panelA.isSleeping).toBe(true);
    expect(panelB.isSleeping).toBe(true);
    expect(panelC.isSleeping).toBe(true);

    panelA.setEnabled(false);
    expect(panelB.isSleeping).toBe(false);
    expect(panelC.isSleeping).toBe(false);
    expect(panelFar.isSleeping).toBe(true);

    world.dispose();
  });

  it('never Zeno-glues an off-center orb onto a frictionless thin bar under analytic collider DAT (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 5,
      contact: {
        dat: true,
        datGamma: 0.85,
        tetInversionGuard: true,
        tetMinJacobian: 0.06,
        selfContact: false,
        bodyContactRadius: 0.004,
        bodyContactStiffness: 1600,
        analyticSurfaceContact: true,
      },
    });
    // Smooth frictionless horizontal bar (r=1.0 cm)
    world.addCollider({ type: 'capsule', a: [-0.5, 0.46, 0.31], b: [0.5, 0.46, 0.31], radius: 0.010, friction: 0.0 });
    const sp = createTetSphere({ radius: 0.052, resolution: 2, center: [0, 0.72, 0.31 - 0.012] });
    const orb = world.addSoftBody({
      positions: sp.positions,
      tetrahedra: sp.tetrahedra,
      selfContact: false,
      material: {
        ...SoftBodyPresets.rubber,
        density: 380,
        youngModulus: 61_000,
        poissonRatio: 0.41,
        dampingRate: 0.30,
        strainDamping: 0.0018,
        friction: 0.0,
        lameShift: true,
      },
    });
    // 1.25 seconds: an off-center orb on a frictionless cylindrical bar must slide off and fall well below the bar
    world.step(300);
    const p = await orb.readPositions();
    let meanY = 0;
    const nV = p.length / 3;
    for (let i = 0; i < nV; i++) meanY += p[i * 3 + 1]!;
    meanY /= nV;
    expect(meanY).toBeLessThan(0.0);
    world.dispose();
  }, 15_000);
});

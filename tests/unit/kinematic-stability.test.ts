import { describe, expect, it } from 'vitest';
import {
  ClothPresets,
  createClothGrid,
  createWorld,
} from '../../src/index.ts';
import {
  computeStretchingCoefficients,
  evalContactPotential,
  evalTriangleStretching,
} from '../../src/core/cpu/energyRef.ts';
import { detectSelfContactPairsCpu } from '../../src/core/cpu/datRef.ts';
import { createInitialHistory, nedoForwardRef } from '../../src/core/cpu/nnRef.ts';
import { buildClothTopology, buildMeshGraphCSR } from '../../src/core/mesh/topology.ts';
import { loadDefaultWeights } from '../../src/weights/index.ts';

describe('Kinematic stability, bounded deep contact, NaN containment & substep interpolation (TDD)', () => {
  it('preserves exact upstream C^2 barrier for pen <= r and transitions C^1-smoothly to a bounded tail for pen > r', () => {
    const r = 0.008;
    const k = 1200;

    // 1. Exact upstream parity in normal contact range 0 < pen <= 2*r
    for (const d of [0.006, 0.004, 0.001, 0.0, -0.004, -0.008]) {
      const pen = r - d;
      const expectedLoad = k * (pen / r) * pen;
      const expectedEnergy = (expectedLoad * pen) / 3.0;
      const res = evalContactPotential(d, r, k);
      expect(res.load).toBeCloseTo(expectedLoad, 10);
      expect(res.energy).toBeCloseTo(expectedEnergy, 10);
    }

    // 2. Deep penetration (pen = 6*r = 48 mm): bounded load (NOT 36*k*r!)
    const deepD = -0.04; // pen = 0.048 = 6r
    const deepRes = evalContactPotential(deepD, r, k);
    const uncappedQuadratic = k * (0.048 / r) * 0.048; // 36 * k * r = 345.6
    expect(deepRes.load).toBeGreaterThan(4 * k * r);
    expect(deepRes.load).toBeLessThan(12.5 * k * r);
    expect(deepRes.load).toBeLessThan(uncappedQuadratic * 0.35);

    // 3. Exact C^1 continuity across d = -r (pen = 2*r) and central finite-difference gradient check
    const eps = 1e-6;
    for (const d of [-0.04, -0.015, -0.008, -0.002, 0.0, 0.003]) {
      const { load } = evalContactPotential(d, r, k);
      const ePlus = evalContactPotential(d + eps, r, k).energy;
      const eMinus = evalContactPotential(d - eps, r, k).energy;
      const fd = (ePlus - eMinus) / (2 * eps);
      const relErr = Math.abs(-load - fd) / Math.max(1.0, Math.abs(load));
      expect(relErr).toBeLessThan(1e-4);
    }
  });

  it('sweeps a fast 6 m/s kinematic capsule cleanly across cloth without centerline impalement (CPU ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 240,
      solverIterations: 6,
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: false,
        analyticSurfaceContact: true,
        bodyContactRadius: 0.008,
        bodyContactStiffness: 1000,
      },
    });

    // Vertical cloth hanging in the XY plane at z = 0, top row pinned
    const segs = 4;
    const grid = createClothGrid({
      width: 0.36,
      height: 0.36,
      segmentsX: segs,
      segmentsY: segs,
      center: [0, 0.5, 0],
      orientation: 'xy',
    });
    const pinned: number[] = [];
    for (let x = 0; x <= segs; x++) pinned.push(x);

    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: pinned,
      material: { ...ClothPresets.silk, strainDamping: 0.002, dampingRate: 0.4 },
    });

    // Thin horizontal capsule of radius 0.018m (like a hand/ankle/rod) starts on the -Z side
    // (surface at z = -0.004m) and sweeps +25 mm/substep (6.0 m/s) straight across z = 0!
    // Its centerline crosses z = 0 on substep 1 (-0.022 -> +0.003), which flips a static SDF 180 deg.
    const radius = 0.018;
    let cz = -0.022;
    const capsule = world.addCollider({
      type: 'capsule',
      a: [-0.30, 0.44, cz],
      b: [0.30, 0.44, cz],
      radius,
      friction: 0.2,
    });

    const stepDz = 0.025; // 6.0 m/s at dt = 1/240 (> capsule radius per substep!)
    for (let s = 0; s < 5; s++) {
      cz += stepDz;
      capsule.setTransform([0, 0.44, cz]);
      world.step(1);
    }

    const pos = await cloth.readPositions();
    const diag = await world.readDiagnostics();
    expect(diag.nanDetected).toBe(false);

    // Every free vertex near the capsule's vertical sweep band (y in [0.38, 0.50])
    // must have been carried forward onto the +Z front side — NEVER impaled behind the centerline (z < cz)!
    let behindCenterline = 0;
    let maxCenterZ = -Infinity;
    for (let i = 0; i < grid.vertexCount; i++) {
      if (i <= segs) continue; // pinned top row
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      expect(Number.isFinite(z)).toBe(true);
      if (z > maxCenterZ) maxCenterZ = z;
      if (y >= 0.40 && y <= 0.48 && z < cz) {
        behindCenterline++;
      }
    }
    expect(behindCenterline).toBe(0);
    expect(maxCenterZ).toBeGreaterThan(cz + radius * 0.5);
    world.dispose();
  });

  it('keeps Rayleigh strain-rate damping bit-exact at normal strains while preventing cubic f32 overflow on extreme snags', () => {
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
    const topo = buildClothTopology(grid.positions, grid.triangles);
    const { mu, bulk, slope } = computeStretchingCoefficients(20, 40);

    // Extreme 100x stretch snag in a single substep
    const prev = new Float32Array(grid.positions);
    const extreme = new Float32Array(grid.positions);
    extreme[0] += 20.0; // 100x stretch on a 0.2m triangle

    const grad = new Float32Array(extreme.length);
    const energy = evalTriangleStretching(
      extreme,
      topo.faces[0],
      topo.faces[1],
      topo.faces[2],
      topo.dmInv[0],
      topo.dmInv[1],
      topo.dmInv[2],
      topo.dmInv[3],
      topo.faceArea[0],
      mu,
      bulk,
      slope,
      grad,
      prev,
      0.005,
      240,
    );
    expect(Number.isFinite(energy)).toBe(true);
    let maxG = 0;
    for (let i = 0; i < grad.length; i++) {
      expect(Number.isFinite(grad[i])).toBe(true);
      maxG = Math.max(maxG, Math.abs(grad[i]));
    }
    // Without saturation, O(||F||^3 / dt) produces ~2.4e8 N/m gradient on a single triangle!
    expect(maxG).toBeLessThan(1e6);
  });

  it('clamps logScale upper bound and resists non-finite gradients in NeDO GNN history', async () => {
    const weights = await loadDefaultWeights();
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1 });
    const topo = buildClothTopology(grid.positions, grid.triangles);
    const graph = buildMeshGraphCSR(topo.edges, grid.vertexCount);
    const history = createInitialHistory(grid.vertexCount, 1e-4, 1);
    const groupIds = new Uint32Array(grid.vertexCount);
    const pinned = new Uint8Array(grid.vertexCount);
    const grad = new Float32Array(grid.vertexCount * 3);
    grad.fill(1.0);

    // Start near extreme positive logScale
    history.logScale[0] = 5.0;
    history.logScale[1] = 5.0;
    history.logScale[2] = 5.0;
    const out1 = nedoForwardRef(weights.fp32, grad, history, pinned, graph, groupIds, 1);
    expect(out1.nextLogScale[0]).toBeLessThanOrEqual(2.0);
    expect(out1.nextLogScale[1]).toBeLessThanOrEqual(2.0);
    expect(out1.nextLogScale[2]).toBeLessThanOrEqual(2.0);
    for (let i = 0; i < out1.update.length; i++) {
      expect(Number.isFinite(out1.update[i])).toBe(true);
    }

    // Non-finite gradient must not poison logScale into NaN or unbounded growth
    history.logScale.set(out1.nextLogScale);
    grad[0] = Number.NaN;
    const out2 = nedoForwardRef(weights.fp32, grad, history, pinned, graph, groupIds, 1);
    expect(Number.isFinite(out2.nextLogScale[0])).toBe(true);
    expect(out2.nextLogScale[0]).toBeLessThanOrEqual(2.0);
  });

  it('rejects NaN primitives cleanly in CPU self-contact detection without emitting phantom pairs', () => {
    const gA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.5, 0] });
    const gB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [1, 0.5, 0] });
    const nA = gA.vertexCount;
    const nB = gB.vertexCount;
    const N = nA + nB;
    const pos = new Float32Array(N * 3);
    pos.set(gA.positions, 0);
    pos.set(gB.positions, nA * 3);
    // Inject NaN into vertex 0 of Body A
    pos[0] = Number.NaN;

    const surfMask = new Uint8Array(N).fill(1);
    const bodyIds = new Uint32Array(N);
    bodyIds.fill(0, 0, nA);
    bodyIds.fill(1, nA, N);
    const allowSelf = new Uint8Array(N).fill(1);

    const facesA = gA.triangles;
    const facesB = gB.triangles;
    const nFA = facesA.length / 3;
    const nFB = facesB.length / 3;
    const surfFaces = new Uint32Array((nFA + nFB) * 4);
    for (let f = 0; f < nFA; f++) {
      surfFaces[f * 4] = facesA[f * 3];
      surfFaces[f * 4 + 1] = facesA[f * 3 + 1];
      surfFaces[f * 4 + 2] = facesA[f * 3 + 2];
      surfFaces[f * 4 + 3] = 0;
    }
    for (let f = 0; f < nFB; f++) {
      const o = (nFA + f) * 4;
      surfFaces[o] = facesB[f * 3] + nA;
      surfFaces[o + 1] = facesB[f * 3 + 1] + nA;
      surfFaces[o + 2] = facesB[f * 3 + 2] + nA;
      surfFaces[o + 3] = 1;
    }

    const topoA = buildClothTopology(gA.positions, gA.triangles);
    const topoB = buildClothTopology(gB.positions, gB.triangles);
    const surfEdges = new Uint32Array(topoA.edges.length + topoB.edges.length);
    surfEdges.set(topoA.edges, 0);
    for (let i = 0; i < topoB.edges.length; i++) surfEdges[topoA.edges.length + i] = topoB.edges[i] + nA;

    const emptyVt = { rowPtr: new Uint32Array(N + 1), colIndices: new Uint32Array(0) };
    const emptyEe = { rowPtr: new Uint32Array(surfEdges.length / 2 + 1), colIndices: new Uint32Array(0) };

    const snap = detectSelfContactPairsCpu(
      pos, N, surfMask, bodyIds, allowSelf, surfFaces, surfEdges, emptyVt, emptyEe, 0.05, 1e-5,
    );
    // Body A and Body B are 1.0m apart; NaN vertex must NOT pair with Body B or emit NaN contacts!
    expect(snap.vtCount).toBe(0);
    expect(snap.eeCount).toBe(0);
  });

  it('interpolates kinematic collider and pin targets smoothly across substeps when kinematicInterpolation is true', async () => {
    const run = async (useInterp: boolean) => {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        kinematicInterpolation: useInterp,
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 1000 },
      });
      const grid = createClothGrid({
        width: 0.24,
        height: 0.24,
        segmentsX: 2,
        segmentsY: 2,
        center: [0, 0.5, 0],
        orientation: 'xy',
      });
      const cloth = world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        pinnedVertices: [0, 1, 2],
        material: ClothPresets.cotton,
      });
      const sphere = world.addCollider({
        type: 'sphere',
        center: [0, 0.45, -0.06],
        radius: 0.04,
      });

      const pinIdx = new Uint32Array([0, 1, 2]);
      const pinStart = new Float32Array(9);
      for (let k = 0; k < 3; k++) {
        pinStart[k * 3] = grid.positions[k * 3];
        pinStart[k * 3 + 1] = grid.positions[k * 3 + 1];
        pinStart[k * 3 + 2] = grid.positions[k * 3 + 2];
      }
      const pinTarget = new Float32Array(9);

      if (useInterp) {
        // Single multi-substep call: pose once at frame end, let World interpolate across 4 substeps
        for (let k = 0; k < 3; k++) {
          pinTarget[k * 3] = pinStart[k * 3] + 0.04;
          pinTarget[k * 3 + 1] = pinStart[k * 3 + 1];
          pinTarget[k * 3 + 2] = pinStart[k * 3 + 2];
        }
        cloth.setPinTargets(pinIdx, pinTarget);
        sphere.setTransform([0, 0.45, -0.02]);
        world.step(4);
      } else {
        // Manual substep-by-substep interpolation oracle
        for (let s = 1; s <= 4; s++) {
          const u = s / 4;
          for (let k = 0; k < 3; k++) {
            pinTarget[k * 3] = pinStart[k * 3] + 0.04 * u;
            pinTarget[k * 3 + 1] = pinStart[k * 3 + 1];
            pinTarget[k * 3 + 2] = pinStart[k * 3 + 2];
          }
          cloth.setPinTargets(pinIdx, pinTarget);
          sphere.setTransform([0, 0.45, -0.06 + 0.04 * u]);
          world.step(1);
        }
      }
      const pos = await cloth.readPositions();
      world.dispose();
      return pos;
    };

    const manual = await run(false);
    const autoInterp = await run(true);
    let maxDiff = 0;
    for (let i = 0; i < manual.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(manual[i] - autoInterp[i]));
    }
    expect(maxDiff).toBeLessThan(1e-5);
  });

  it('resets pinTargets/prevPinTargets cleanly and supports { teleport: true } so mid-motion reset matches a fresh world', async () => {
    const createScenario = async () => {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        kinematicInterpolation: true,
        contact: {
          dat: true,
          selfContact: true,
          refreshMode: 'dat-exact',
          bodyContactRadius: 0.008,
          bodyContactStiffness: 1000,
        },
      });
      const grid = createClothGrid({
        width: 0.24,
        height: 0.24,
        segmentsX: 2,
        segmentsY: 2,
        center: [0, 0.5, 0],
        orientation: 'xy',
      });
      const cloth = world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        pinnedVertices: [0, 1, 2],
        material: ClothPresets.cotton,
      });
      const cap = world.addCollider({
        type: 'capsule',
        a: [-0.2, 0.45, -0.05],
        b: [0.2, 0.45, -0.05],
        radius: 0.03,
      });
      return { world, grid, cloth, cap };
    };

    // Fresh baseline world: 4 substeps from rest
    const fresh = await createScenario();
    fresh.world.step(4);
    const freshPos = await fresh.cloth.readPositions();
    fresh.world.dispose();

    // Reset world: move pins & capsule 0.4m away for 8 substeps, then reset + teleport back to rest
    const s = await createScenario();
    const pinIdx = new Uint32Array([0, 1, 2]);
    const restPins = new Float32Array(9);
    const movedPins = new Float32Array(9);
    for (let k = 0; k < 3; k++) {
      restPins[k * 3] = s.grid.positions[k * 3];
      restPins[k * 3 + 1] = s.grid.positions[k * 3 + 1];
      restPins[k * 3 + 2] = s.grid.positions[k * 3 + 2];
      movedPins[k * 3] = restPins[k * 3] + 0.4;
      movedPins[k * 3 + 1] = restPins[k * 3 + 1];
      movedPins[k * 3 + 2] = restPins[k * 3 + 2] + 0.3;
    }
    s.cloth.setPinTargets(pinIdx, movedPins);
    s.cap.setTransform([0, 0.45, 0.35]);
    s.world.step(8);

    // 1. Reset without calling setPinTargets: pins must stay at rest, NOT snap back to movedPins!
    s.cloth.reset();
    s.cap.setTransform([0, 0.45, -0.05], undefined, { teleport: true });
    s.world.step(4);
    const afterResetNoSet = await s.cloth.readPositions();
    let maxDiff1 = 0;
    for (let i = 0; i < freshPos.length; i++) {
      maxDiff1 = Math.max(maxDiff1, Math.abs(freshPos[i] - afterResetNoSet[i]));
    }
    expect(maxDiff1).toBeLessThan(1e-5);

    // 2. Move again, then reset + explicit setPinTargets(restPins, { teleport: true }): must also match fresh!
    s.cloth.setPinTargets(pinIdx, movedPins);
    s.cap.setTransform([0, 0.45, 0.35]);
    s.world.step(8);
    s.cloth.reset(s.grid.positions);
    s.cloth.setPinTargets(pinIdx, restPins, { teleport: true });
    s.cap.setTransform([0, 0.45, -0.05], undefined, { teleport: true });
    s.world.step(4);
    const afterResetTeleport = await s.cloth.readPositions();
    let maxDiff2 = 0;
    for (let i = 0; i < freshPos.length; i++) {
      maxDiff2 = Math.max(maxDiff2, Math.abs(freshPos[i] - afterResetTeleport[i]));
    }
    expect(maxDiff2).toBeLessThan(1e-5);
    s.world.dispose();
  });

  it('interpolates spring targets smoothly under kinematicInterpolation and supports bulk setSpringTargets', async () => {
    const run = async (useInterp: boolean) => {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        kinematicInterpolation: useInterp,
        contact: { dat: true, selfContact: false },
      });
      const grid = createClothGrid({
        width: 0.24,
        height: 0.24,
        segmentsX: 2,
        segmentsY: 2,
        center: [0, 0.5, 0],
        orientation: 'xy',
      });
      const cloth = world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        pinnedVertices: [0],
        material: ClothPresets.cotton,
      });
      const sp1 = world.addSpring({
        body: cloth,
        vertexIndex: 2,
        target: [grid.positions[6], grid.positions[7], grid.positions[8]],
        stiffness: 600,
        damping: 2,
      });
      const sp2 = world.addSpring({
        body: cloth,
        vertexIndex: 8,
        target: [grid.positions[24], grid.positions[25], grid.positions[26]],
        stiffness: 600,
        damping: 2,
      });

      if (useInterp) {
        const bulk = new Float32Array([
          grid.positions[6] + 0.06, grid.positions[7], grid.positions[8] + 0.04,
          grid.positions[24] + 0.06, grid.positions[25] + 0.02, grid.positions[26] + 0.04,
        ]);
        world.setSpringTargets([sp1, sp2], bulk);
        world.step(4);
      } else {
        for (let s = 1; s <= 4; s++) {
          const u = s / 4;
          sp1.setTarget([grid.positions[6] + 0.06 * u, grid.positions[7], grid.positions[8] + 0.04 * u]);
          sp2.setTarget([grid.positions[24] + 0.06 * u, grid.positions[25] + 0.02 * u, grid.positions[26] + 0.04 * u]);
          world.step(1);
        }
      }
      const pos = await cloth.readPositions();
      world.dispose();
      return pos;
    };

    const manual = await run(false);
    const autoInterp = await run(true);
    let maxDiff = 0;
    for (let i = 0; i < manual.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(manual[i] - autoInterp[i]));
    }
    expect(maxDiff).toBeLessThan(1e-5);
  });

  it('rotates plane collider normal when plane.setTransform(position, rotation) is called', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 240,
      solverIterations: 4,
      contact: { dat: true, selfContact: false, bodyContactRadius: 0.02, bodyContactStiffness: 1000 },
    });
    const grid = createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0.0, 0.5, 0], orientation: 'xy' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: ClothPresets.cotton,
    });
    // Start horizontal plane at y = 0, normal = (0, 1, 0)
    const plane = world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
    // Rotate +90 deg around Z: (0, 1, 0) -> (-1, 0, 0), passing through x = -0.02 (so x = 0 is behind plane, pushed toward -X!)
    const s = Math.SQRT1_2;
    plane.setTransform([-0.02, 0.5, 0], [0, 0, s, s], { teleport: true });
    world.step(6);
    const pos = await cloth.readPositions();
    // Every vertex should be pushed toward -X (away from x = 0 into x <= -0.02)
    let meanX = 0;
    for (let i = 0; i < grid.vertexCount; i++) meanX += pos[i * 3];
    meanX /= grid.vertexCount;
    expect(meanX).toBeLessThan(-0.015);
    world.dispose();
  });

  it('preserves swept kinematic capsule push across multi-sweep predict DAT with selfContact dat-exact enabled', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 240,
      solverIterations: 6,
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.015, // budgetRadius = 0.006375 < 0.025m sweep, forcing sw=1,2!
        analyticSurfaceContact: true,
        bodyContactRadius: 0.008,
        bodyContactStiffness: 1000,
      },
    });
    const segs = 4;
    const grid = createClothGrid({
      width: 0.36,
      height: 0.36,
      segmentsX: segs,
      segmentsY: segs,
      center: [0, 0.5, 0],
      orientation: 'xy',
    });
    const pinned: number[] = [];
    for (let x = 0; x <= segs; x++) pinned.push(x);
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: pinned,
      material: { ...ClothPresets.silk, strainDamping: 0.002, dampingRate: 0.4 },
    });
    const radius = 0.018;
    let cz = -0.022;
    const capsule = world.addCollider({
      type: 'capsule',
      a: [-0.30, 0.44, cz],
      b: [0.30, 0.44, cz],
      radius,
      friction: 0.2,
    });
    for (let s = 0; s < 5; s++) {
      cz += 0.025;
      capsule.setTransform([0, 0.44, cz]);
      world.step(1);
    }
    const pos = await cloth.readPositions();
    let behindCenterline = 0;
    let maxCenterZ = -Infinity;
    for (let i = segs + 1; i < grid.vertexCount; i++) {
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      if (z > maxCenterZ) maxCenterZ = z;
      if (y >= 0.40 && y <= 0.48 && z < cz) behindCenterline++;
    }
    expect(behindCenterline).toBe(0);
    expect(maxCenterZ).toBeGreaterThan(cz + radius * 0.5);
    world.dispose();
  });

  it('does not phantom-push grazing vertices or axially slingshot vertices sliding off a capsule endcap', async () => {
    // Part A: Grazing sphere pass-by (vertex starts outside, ends cleanly outside T_next on same side)
    {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, 0, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: false, analyticSurfaceContact: false, bodyContactRadius: 0.001, bodyContactStiffness: 0 },
      });
      // Single triangle near x = 0.048, y = 0.02 (|rVec| = 0.052 > 0.05 outside T_prev,
      // grazes |q| = 0.048 < 0.05 at tau=0.17, ends cleanly outside T_next at dist=0.111m!)
      const positions = new Float32Array([
        0.048, 0.02, 0.0,
        0.12, 0.02, 0.0,
        0.08, 0.02, 0.06,
      ]);
      const cloth = world.addCloth({
        positions,
        triangles: new Uint32Array([0, 1, 2]),
        pinnedVertices: [1, 2],
        material: ClothPresets.silk,
      });
      const sphere = world.addCollider({ type: 'sphere', center: [0, 0, 0], radius: 0.05, friction: 0 });
      sphere.setTransform([0, 0.12, 0]);
      world.step(1);
      const pos = await cloth.readPositions();
      const disp = Math.hypot(pos[0] - 0.048, pos[1] - 0.02, pos[2]);
      expect(disp).toBeLessThan(0.004);
      world.dispose();
    }

    // Part B: Capsule axial slide past bottom endcap (pushes radially +X, NOT axially -Y!)
    {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, 0, 0],
        fixedDt: 1 / 240,
        solverIterations: 4,
        contact: { dat: true, selfContact: false, analyticSurfaceContact: false, bodyContactRadius: 0.001, bodyContactStiffness: 0 },
      });
      const positions = new Float32Array([
        0.04, -0.04, 0.0,
        0.12, -0.04, 0.0,
        0.08, -0.04, 0.06,
      ]);
      const cloth = world.addCloth({
        positions,
        triangles: new Uint32Array([0, 1, 2]),
        pinnedVertices: [1, 2],
        material: ClothPresets.silk,
      });
      const cap = world.addCollider({ type: 'capsule', a: [0, 0, 0], b: [0, 0.2, 0], radius: 0.05, friction: 0 });
      // Slide capsule axially downward by 5 cm: center (0, 0.1, 0) -> (0, 0.05, 0)
      cap.setTransform([0, 0.05, 0]);
      world.step(1);
      const pos = await cloth.readPositions();
      // Vertex must be pushed radially outward to x >= 0.048 without being slung downward in -Y
      expect(pos[0]).toBeGreaterThan(0.047);
      expect(Math.abs(pos[1] - (-0.04))).toBeLessThan(0.006);
      world.dispose();
    }
  });

  it('prevents a single NaN vertex gradient from poisoning healthy vertices in the same solverGroup', async () => {
    const weights = await loadDefaultWeights();
    const gA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 0.5, 0] });
    const gB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [1, 0.5, 0] });
    const nA = gA.vertexCount;
    const N = nA + gB.vertexCount;
    const pos = new Float32Array(N * 3);
    pos.set(gA.positions, 0);
    pos.set(gB.positions, nA * 3);
    const tris = new Uint32Array(gA.triangles.length + gB.triangles.length);
    tris.set(gA.triangles, 0);
    for (let i = 0; i < gB.triangles.length; i++) tris[gA.triangles.length + i] = gB.triangles[i] + nA;
    const topo = buildClothTopology(pos, tris);
    const graph = buildMeshGraphCSR(topo.edges, N);
    const history = createInitialHistory(N, 1e-4, 1);
    const groupIds = new Uint32Array(N); // BOTH disconnected bodies share solverGroup 0!
    const pinned = new Uint8Array(N);
    const grad = new Float32Array(N * 3);
    grad.fill(0.5);
    grad[0] = Number.NaN; // poison vertex 0 only

    const out = nedoForwardRef(weights.fp32, grad, history, pinned, graph, groupIds, 1);
    expect(Number.isFinite(out.groupGradRms[0])).toBe(true);
    expect(out.groupGradRms[0]).toBeGreaterThan(0);
    // Healthy body B vertices must receive finite updates
    for (let i = nA * 3; i < N * 3; i++) {
      expect(Number.isFinite(out.update[i])).toBe(true);
    }
  });

  it('removing the last deformable body tears down deformable state cleanly while keeping hybrid rigid bodies + floor collider intact', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: true, selfContact: false, bodyContactRadius: 0.005, bodyContactStiffness: 1000 },
    });

    const floor = world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
    expect(floor.type).toBe('plane');

    const grid = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0] });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0],
      material: ClothPresets.cotton,
    });

    const box = world.addRigidBody({
      position: [0, 0.35, 0],
      mass: 1.0,
      shapes: [{ type: 'box', halfExtents: [0.1, 0.1, 0.1] }],
    });

    world.step(4);
    const beforeDiag = await world.readDiagnostics();
    expect(beforeDiag.groupGradRms.length).toBeGreaterThan(0);

    // Remove the ONLY deformable body — deformable state must be completely torn down
    world.removeBody(cloth);
    world.step(30);

    const afterDiag = await world.readDiagnostics();
    expect(afterDiag.bodyCount).toBe(0);
    expect(afterDiag.vertexCount).toBe(0);
    expect(afterDiag.groupGradRms).toEqual([]);
    expect(afterDiag.groupLogScale).toEqual([]);
    expect(afterDiag.nanDetected).toBe(false);

    // Surviving rigid box must continue simulating and rest on the floor plane (y >= 0.05)
    const state = await box.readState();
    expect(Number.isFinite(state.position[1])).toBe(true);
    expect(state.position[1]).toBeGreaterThan(0.05);
    expect(state.position[1]).toBeLessThan(0.35);

    world.dispose();
  });

  it('repeated pin move -> teleport/unpin -> move cycles before step() never overflow movedPins or drop pin interpolation', async () => {
    // 2x2 grid = 4 vertices total; perform 10 cycles (> vertexCount!) before stepping!
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 4,
      kinematicInterpolation: true,
      contact: { dat: false, selfContact: false },
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0, 1],
      material: ClothPresets.cotton,
    });
    world.step(1);

    const p0x = grid.positions[0];
    const p0y = grid.positions[1];
    const p0z = grid.positions[2];
    const p1x = grid.positions[3];
    const p1y = grid.positions[4];
    const p1z = grid.positions[5];

    // Exceed vertexCount (4) with repeated move -> teleport -> move cycles BEFORE stepping
    for (let k = 0; k < 10; k++) {
      cloth.pinVertex(0, [p0x + 0.05 * (k + 1), p0y, p0z]);
      cloth.pinVertex(0, [p0x, p0y, p0z], { teleport: true });
      cloth.unpinVertex(1);
      cloth.pinVertex(1, [p1x, p1y, p1z], { teleport: true });
    }
    // Now perform the actual final interpolated moves for vertices 0 and 1
    const finalTarget0: [number, number, number] = [p0x + 0.12, p0y, p0z];
    const finalTarget1: [number, number, number] = [p1x + 0.12, p1y, p1z];
    cloth.pinVertex(0, finalTarget0);
    cloth.pinVertex(1, finalTarget1);

    world.step(4);
    const pos = await cloth.readPositions();
    expect(pos[0]).toBeCloseTo(finalTarget0[0], 5);
    expect(pos[1]).toBeCloseTo(finalTarget0[1], 5);
    expect(pos[2]).toBeCloseTo(finalTarget0[2], 5);
    expect(pos[3]).toBeCloseTo(finalTarget1[0], 5);
    expect(pos[4]).toBeCloseTo(finalTarget1[1], 5);
    expect(pos[5]).toBeCloseTo(finalTarget1[2], 5);

    world.dispose();
  });

  it('removeBody() disables associated springs/stitches, cleans movedSpringCount, and makes stale handle mutations safe no-ops', async () => {
    const gridA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const gridB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [1.0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 4,
      kinematicInterpolation: true,
      contact: { dat: false, selfContact: false },
    });
    const clothA = world.addCloth({ positions: gridA.positions, triangles: gridA.triangles, material: ClothPresets.cotton });
    const clothB = world.addCloth({ positions: gridB.positions, triangles: gridB.triangles, pinnedVertices: [0, 1], material: ClothPresets.cotton });

    const springA = world.addSpring({ body: clothA, vertexIndex: 0, target: [0, 1.0, 0], stiffness: 500 });
    const stitchAB = world.addStitch({ bodyA: clothA, vertexA: 1, bodyB: clothB, edgeVertexB0: 0, edgeVertexB1: 1, stiffness: 500 });

    // Move springA so movedSpringCount becomes 1, then remove clothA BEFORE stepping
    springA.setTarget([0.2, 1.0, 0]);
    world.removeBody(clothA);

    // Mutating stale handles after removeBody (WITHOUT disposing them) must be safe no-ops
    springA.setTarget([0.5, 1.0, 0]);
    springA.setStiffness(1000);
    springA.setMaxForce(10);
    springA.setDamping(1);
    stitchAB.setStiffness(800);

    // Internal movedSpringCount must already be 0 BEFORE any handle.dispose()!
    expect((world as unknown as { movedSpringCount: number }).movedSpringCount).toBe(0);

    world.step(4);
    const diag = await world.readDiagnostics();
    expect(diag.bodyCount).toBe(1);
    expect(diag.nanDetected).toBe(false);
    expect((world as unknown as { movedSpringCount: number }).movedSpringCount).toBe(0);

    springA.dispose();
    stitchAB.dispose();
    world.dispose();
  });

  it('createWorld() validates contact options and throws ConfigValidationError on invalid radii/epsilons/capacities', async () => {
    const invalidContacts = [
      { bodyContactRadius: 0 },
      { bodyContactRadius: -0.01 },
      { bodyContactRadius: Number.NaN },
      { clothContactRadius: 0 },
      { clothContactRadius: -0.005 },
      { frictionEps: 0 },
      { edgeEps: 0 },
      { datGamma: 0 },
      { datGamma: 1.2 },
      { tetMinJacobian: 0 },
      { tetMinJacobian: 1.0 },
      { bodyContactStiffness: -10 },
      { clothContactStiffness: -1 },
      { queryRadius: -0.01 },
      { restExclusionRadius: -0.01 },
      { filterRings: -1 },
      { vtPairCapacity: 0 },
      { eePairCapacity: 0 },
    ];
    for (const contact of invalidContacts) {
      await expect(
        createWorld({ backend: 'cpu-ref', contact }),
        `expected ConfigValidationError for ${JSON.stringify(contact)}`,
      ).rejects.toThrow(/ConfigValidationError|must be/i);
    }
  });

  it('CPU readDiagnostics() detects non-finite Y/Z/velocity components and deduplicates nanDetected events per step', async () => {
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 2,
      contact: { dat: false, selfContact: false },
    });
    world.addCloth({ positions: grid.positions, triangles: grid.triangles, material: ClothPresets.cotton });
    world.step(1);

    let nanEvents = 0;
    world.on('nanDetected', () => { nanEvents++; });

    // Poison ONLY the Y coordinate of vertex 0 (leave X finite)
    const cpuState = (world as unknown as { cpuState: { positions: Float32Array } }).cpuState;
    cpuState.positions[1] = Number.NaN;

    const d1 = await world.readDiagnostics();
    const d2 = await world.readDiagnostics();
    expect(d1.nanDetected).toBe(true);
    expect(d2.nanDetected).toBe(true);
    expect(nanEvents).toBe(1); // deduplicated for the same stepCount

    world.dispose();
  });

  it('preserves live rigid body poses and velocities on runtime joint, attachment, and coupled cloth topology rebuilds (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: false, selfContact: false },
    });
    const rbA = world.addRigidBody({
      position: [0, 2.0, 0],
      mass: 1.0,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    const rbB = world.addRigidBody({
      position: [1.0, 2.0, 0],
      mass: 1.0,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [2.0, 2.0, 0] });
    const cloth = world.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 1], material: ClothPresets.cotton });

    // Let rigid bodies fall well below y = 2.0
    world.step(40);
    const before = await rbA.readState();
    expect(before.position[1]).toBeLessThan(1.55);
    expect(before.linearVelocity[1]).toBeLessThan(-2.5);

    // Trigger rigidTopologyDirty via addJoint + joint.setEnabled + addAttachment + attachment.setStiffness + addCloth
    const joint = world.addJoint({ type: 'distance', parent: rbA, child: rbB, limitLower: 0, limitUpper: 5, linearStiffness: 100 });
    joint.setEnabled(false);
    const att = world.addAttachment({ body: rbB, deformable: cloth, vertexIndex: 2, stiffness: 10, enabled: false });
    att.setStiffness(20);
    const cloth2 = world.addCloth({
      positions: createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [3.0, 2.0, 0] }).positions,
      triangles: grid.triangles,
      pinnedVertices: [0],
      material: ClothPresets.cotton,
    });
    expect(cloth2.vertexCount).toBe(4);

    world.step(1);
    const after = await rbA.readState();
    // Must continue falling from `before.position[1]`, NEVER teleport back to y = 2.0!
    expect(after.position[1]).toBeLessThan(before.position[1]);
    expect(after.linearVelocity[1]).toBeLessThan(before.linearVelocity[1]);

    world.dispose();
  });

  it('body.setMaterial({ clothFriction }) updates cpuState.clothFrictionCoefs on cpu-ref', async () => {
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 2,
      contact: { dat: false, selfContact: false },
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: { ...ClothPresets.cotton, friction: 0.7, clothFriction: 0.6 },
    });
    world.step(1);
    cloth.setMaterial({ clothFriction: 0.12 });
    world.step(1);

    const cpuState = (world as unknown as { cpuState: { clothFrictionCoefs: Float32Array } }).cpuState;
    for (let i = 0; i < cloth.vertexCount; i++) {
      expect(cpuState.clothFrictionCoefs[i]).toBeCloseTo(0.12, 5);
    }
    world.dispose();
  });

  it('disabled deformable body does not collide with rigid shapes or pull rigid attachments on cpu-ref', async () => {
    const run = async (withDisabledCloth: boolean) => {
      const world = await createWorld({
        backend: 'cpu-ref',
        fixedDt: 1 / 120,
        solverIterations: 4,
        rigid: { iterations: 8 },
        contact: { dat: false, selfContact: false, bodyContactRadius: 0.02, bodyContactStiffness: 5000 },
      });
      const sphere = world.addRigidBody({
        position: [0, 0.5, 0],
        mass: 1.0,
        shapes: [{ type: 'sphere', radius: 0.15 }],
      });
      if (withDisabledCloth) {
        // Place a pinned cloth right inside/below the sphere and attach it, then disable the cloth
        const grid = createClothGrid({ width: 0.6, height: 0.6, segmentsX: 2, segmentsY: 2, center: [0, 0.42, 0] });
        const cloth = world.addCloth({
          positions: grid.positions,
          triangles: grid.triangles,
          pinnedVertices: [0, 1, 2, 3, 4, 5, 6, 7, 8],
          material: ClothPresets.cotton,
        });
        world.addAttachment({ body: sphere, deformable: cloth, vertexIndex: 4, localPoint: [0, 0, 0], stiffness: 5000 });
        cloth.setEnabled(false);
      }
      world.step(20);
      const st = await sphere.readState();
      world.dispose();
      return st.position[1];
    };

    const yFree = await run(false);
    const yWithDisabled = await run(true);
    expect(Math.abs(yWithDisabled - yFree)).toBeLessThan(1e-5);
  });

  it('body.setPinTargets() ignores negative vertex indices instead of corrupting preceding bodies', async () => {
    const gridA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const gridB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [1.0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 240,
      solverIterations: 2,
      contact: { dat: false, selfContact: false },
    });
    const clothA = world.addCloth({ positions: gridA.positions, triangles: gridA.triangles, material: ClothPresets.cotton });
    const clothB = world.addCloth({ positions: gridB.positions, triangles: gridB.triangles, material: ClothPresets.cotton });
    world.step(1);

    // Negative index on clothB must NEVER pin or teleport clothA's last vertex!
    clothB.setPinTargets([-1], new Float32Array([0, 99, 0]));
    world.step(1);
    const posA = await clothA.readPositions();
    const lastY = posA[(clothA.vertexCount - 1) * 3 + 1];
    expect(lastY).toBeLessThan(2.0);
    world.dispose();
  });

  it('migrates revolute joint unwrapped anglePrev (> pi) across rigid topology rebuilds without a 2pi phase jump (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 240,
      rigid: { iterations: 10 },
      contact: { dat: false, selfContact: false },
    });
    const link = world.addRigidBody({
      position: [0, 0, 0],
      mass: 1.0,
      shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.05] }],
    });
    const joint = world.addJoint({
      type: 'revolute',
      parent: null,
      child: link,
      axis: [0, 0, 1],
      linearStiffness: 1e5,
      angularStiffness: 1e5,
      driveStiffness: 500,
      driveDamping: 40,
      targetPosition: 0,
    });
    // Drive smoothly past +pi to +4.2 rad
    for (let s = 0; s < 200; s++) {
      joint.setTargetPosition((4.2 * (s + 1)) / 200);
      world.step(1);
    }
    const angleBefore = (world as unknown as { cpuRigidScene: { joints: Array<{ anglePrev: number }> } }).cpuRigidScene.joints[0].anglePrev;
    expect(angleBefore).toBeGreaterThan(3.4);

    // Spawn an unrelated rigid body -> triggers rigidTopologyDirty rebuild
    world.addRigidBody({ position: [5, 0, 0], mass: 1.0, shapes: [{ type: 'sphere', radius: 0.1 }] });
    world.step(1);

    const angleAfter = (world as unknown as { cpuRigidScene: { joints: Array<{ anglePrev: number }> } }).cpuRigidScene.joints[0].anglePrev;
    expect(Math.abs(angleAfter - angleBefore)).toBeLessThan(0.2);
    expect(angleAfter).toBeGreaterThan(3.4);
    world.dispose();
  });

  it('addStitch() validates vertex indices and throws ConfigValidationError on out-of-bounds indices', async () => {
    const gridA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const gridB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0.3, 1.0, 0] });
    const world = await createWorld({ backend: 'cpu-ref', contact: { dat: false, selfContact: false } });
    const clothA = world.addCloth({ positions: gridA.positions, triangles: gridA.triangles, material: ClothPresets.cotton });
    const clothB = world.addCloth({ positions: gridB.positions, triangles: gridB.triangles, material: ClothPresets.cotton });

    expect(() =>
      world.addStitch({ bodyA: clothA, vertexA: 999, bodyB: clothB, edgeVertexB0: 0, edgeVertexB1: 1 }),
    ).toThrow(/vertexA|out of bounds/i);
    expect(() =>
      world.addStitch({ bodyA: clothA, vertexA: -1, bodyB: clothB, edgeVertexB0: 0, edgeVertexB1: 1 }),
    ).toThrow(/vertexA|out of bounds/i);
    expect(() =>
      world.addStitch({ bodyA: clothA, vertexA: 0, bodyB: clothB, edgeVertexB0: 99, edgeVertexB1: 1 }),
    ).toThrow(/edgeVertexB0|out of bounds/i);
    expect(() =>
      world.addStitch({ bodyA: clothA, vertexA: 0, bodyB: clothB, edgeVertexB0: 0, edgeVertexB1: -2 }),
    ).toThrow(/edgeVertexB1|out of bounds/i);
    world.dispose();
  });

  it('RigidBody.reset() resets unwrapped anglePrev on attached revolute joints without phantom torque (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 240,
      rigid: { iterations: 10 },
      contact: { dat: false, selfContact: false },
    });
    const rotor = world.addRigidBody({
      position: [0, 0, 0],
      mass: 1.0,
      shapes: [{ type: 'box', halfExtents: [0.2, 0.05, 0.05] }],
    });
    const joint = world.addJoint({
      type: 'revolute',
      parent: null,
      child: rotor,
      axis: [0, 0, 1],
      linearStiffness: 1e5,
      angularStiffness: 1e5,
      driveStiffness: 500,
      driveDamping: 40,
      targetPosition: 0,
    });
    // Spin past 2*pi (~6.28 rad)
    for (let s = 0; s < 300; s++) {
      joint.setTargetPosition((6.8 * (s + 1)) / 300);
      world.step(1);
    }
    const angleBefore = (world as unknown as { cpuRigidScene: { joints: Array<{ anglePrev: number }> } }).cpuRigidScene.joints[0].anglePrev;
    expect(angleBefore).toBeGreaterThan(5.5);

    // Reset target to 0 and reset rotor to rest pose -> must stay at rest (zero phantom 2pi torque!)
    joint.setTargetPosition(0);
    rotor.reset();
    world.step(10);
    const st = await rotor.readState();
    expect(Math.abs(st.angularVelocity[2])).toBeLessThan(0.1);
    world.dispose();
  });

  it('SoftBodyDescriptor.restExclusionRadius validates input and populates rest-proximity VT/EE exclusion filters', async () => {
    const { createTetBox, SoftBodyPresets } = await import('../../src/index.ts');
    const box = createTetBox({ size: [0.06, 0.06, 0.06], cells: [2, 2, 2], center: [0, 0.5, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      contact: { dat: false, selfContact: true, filterRings: 1, restExclusionRadius: 0 },
    });

    // Invalid negative / NaN values must throw ConfigValidationError
    expect(() =>
      world.addSoftBody({
        positions: box.positions,
        tetrahedra: box.tetrahedra,
        material: SoftBodyPresets.rubber,
        restExclusionRadius: -0.01,
      }),
    ).toThrow(/restExclusionRadius/i);
    expect(() =>
      world.addSoftBody({
        positions: box.positions,
        tetrahedra: box.tetrahedra,
        material: SoftBodyPresets.rubber,
        restExclusionRadius: Number.NaN,
      }),
    ).toThrow(/restExclusionRadius/i);

    // Valid per-body restExclusionRadius must populate vtExcluded/eeExcluded even when world contact.restExclusionRadius === 0
    world.addSoftBody({
      positions: box.positions,
      tetrahedra: box.tetrahedra,
      material: SoftBodyPresets.rubber,
      restExclusionRadius: 0.04,
    });
    world.step(1);

    const cpuState = (world as unknown as {
      cpuState: {
        vtExcluded: { colIndices: Uint32Array };
        eeExcluded: { colIndices: Uint32Array };
      };
    }).cpuState;
    expect(cpuState.vtExcluded.colIndices.length).toBeGreaterThan(0);
    expect(cpuState.eeExcluded.colIndices.length).toBeGreaterThan(0);
    world.dispose();
  });

  it('ensureTopologyBuilt() uses immutable initialPositions (not live deformed positions) for rest-proximity contact exclusions', async () => {
    const gridA = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 0.0, 0], orientation: 'xz' });
    const gridB = createClothGrid({ width: 0.3, height: 0.3, segmentsX: 2, segmentsY: 2, center: [0, 0.08, 0], orientation: 'xz' });
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 120,
      solverIterations: 4,
      contact: { dat: true, selfContact: true, filterRings: 1, restExclusionRadius: 0.05 },
    });
    const clothA = world.addCloth({
      positions: gridA.positions,
      triangles: gridA.triangles,
      pinnedVertices: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      material: ClothPresets.cotton,
    });
    const clothB = world.addCloth({
      positions: gridB.positions,
      triangles: gridB.triangles,
      material: ClothPresets.cotton,
    });

    // Step until clothB falls within 0.05m of clothA (rest gap was 0.08m > 0.05m)
    world.step(20);
    const posB = await clothB.readPositions();
    expect(posB[1]).toBeLessThan(0.04);

    // Add unrelated clothC far away -> triggers ensureTopologyBuilt()
    const gridC = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [5, 5, 0] });
    world.addCloth({ positions: gridC.positions, triangles: gridC.triangles, pinnedVertices: [0], material: ClothPresets.cotton });
    world.step(1);

    // ClothB vertices must have ZERO exclusions against ClothA faces!
    const cpuState = (world as unknown as {
      cpuState: { vtExcluded: { rowPtr: Uint32Array; colIndices: Uint32Array } };
    }).cpuState;
    const clothAFaceCount = gridA.triangles.length / 3;
    const vStartB = clothA.vertexCount;
    const vEndB = vStartB + clothB.vertexCount;
    let leakedExclusions = 0;
    for (let v = vStartB; v < vEndB; v++) {
      const s = cpuState.vtExcluded.rowPtr[v];
      const e = cpuState.vtExcluded.rowPtr[v + 1];
      for (let k = s; k < e; k++) {
        if (cpuState.vtExcluded.colIndices[k] < clothAFaceCount) leakedExclusions++;
      }
    }
    expect(leakedExclusions).toBe(0);
    world.dispose();
  });

  it('per-body SoftBodyDescriptor.restExclusionRadius excludes only intra-body self-contact, never inter-body contacts', async () => {
    const { createTetBox, SoftBodyPresets } = await import('../../src/index.ts');
    const box = createTetBox({ size: [0.08, 0.08, 0.08], cells: [2, 2, 2], center: [0, 0.04, 0] });
    // Cloth starts 0.015m above SoftBody top face (y = 0.08 -> cloth at y = 0.095), well within softBody's 0.06m restExclusionRadius!
    const clothGrid = createClothGrid({ width: 0.12, height: 0.12, segmentsX: 2, segmentsY: 2, center: [0, 0.095, 0], orientation: 'xz' });

    const world = await createWorld({
      backend: 'cpu-ref',
      contact: { dat: false, selfContact: true, filterRings: 1, restExclusionRadius: 0 },
    });
    const soft = world.addSoftBody({
      positions: box.positions,
      tetrahedra: box.tetrahedra,
      material: SoftBodyPresets.rubber,
      restExclusionRadius: 0.06,
    });
    const cloth = world.addCloth({
      positions: clothGrid.positions,
      triangles: clothGrid.triangles,
      material: ClothPresets.cotton,
    });
    world.step(1);

    const cpuState = (world as unknown as {
      cpuState: { vtExcluded: { rowPtr: Uint32Array; colIndices: Uint32Array } };
    }).cpuState;

    // SoftBody itself must have intra-body exclusions
    let softExcl = 0;
    for (let v = 0; v < soft.vertexCount; v++) {
      softExcl += cpuState.vtExcluded.rowPtr[v + 1] - cpuState.vtExcluded.rowPtr[v];
    }
    expect(softExcl).toBeGreaterThan(0);

    // Cloth vertices must have ZERO exclusions (world restExclusionRadius === 0 and cloth has 0)
    let clothExcl = 0;
    for (let v = soft.vertexCount; v < soft.vertexCount + cloth.vertexCount; v++) {
      clothExcl += cpuState.vtExcluded.rowPtr[v + 1] - cpuState.vtExcluded.rowPtr[v];
    }
    expect(clothExcl).toBe(0);
    world.dispose();
  });

  it('enforces collisionGroup/collisionMask between dynamic rigid bodies and analytic plane & sphere colliders (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 120,
      rigid: { iterations: 8 },
      contact: { dat: false, selfContact: false },
    });

    // Plane & sphere belong to layer 0x0002 (cloth-only), rigid bodies belong to layer 0x0001 -> must pass right through!
    world.addCollider({
      type: 'plane',
      normal: [0, 1, 0],
      offset: 0,
      collisionGroup: 0x0002,
      collisionMask: 0x0002,
    });
    world.addCollider({
      type: 'sphere',
      center: [2.0, 0.0, 0],
      radius: 0.25,
      collisionGroup: 0x0002,
      collisionMask: 0x0002,
    });
    // Matching plane at x=-2 (layer 0x0001) to confirm compatible filter still collides
    world.addCollider({
      type: 'sphere',
      center: [-2.0, 0.0, 0],
      radius: 0.25,
      collisionGroup: 0x0001,
      collisionMask: 0x0001,
    });

    const rbOverPlane = world.addRigidBody({
      position: [0, 0.2, 0],
      mass: 1.0,
      collisionGroup: 0x0001,
      collisionMask: 0x0001,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    const rbOverMaskedSphere = world.addRigidBody({
      position: [2.0, 0.35, 0],
      mass: 1.0,
      collisionGroup: 0x0001,
      collisionMask: 0x0001,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    const rbOverMatchingSphere = world.addRigidBody({
      position: [-2.0, 0.35, 0],
      mass: 1.0,
      collisionGroup: 0x0001,
      collisionMask: 0x0001,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });

    world.step(40);
    const stPlane = await rbOverPlane.readState();
    const stMasked = await rbOverMaskedSphere.readState();
    const stMatch = await rbOverMatchingSphere.readState();

    // Free fall for 40/120 = 0.333s drops ~0.545m -> y ~ -0.345 (plane) and ~ -0.195 (masked sphere)
    expect(stPlane.position[1]).toBeLessThan(-0.15);
    expect(stMasked.position[1]).toBeLessThan(0.0);
    // Compatible sphere rests around y >= 0.30 (radius 0.25 + 0.10 = 0.35)
    expect(stMatch.position[1]).toBeGreaterThan(0.28);
    world.dispose();
  });

  it('setVertexForces() clears hasActiveExtForce when zeroed so sleeping bodies can go back to sleep (cpu-ref)', async () => {
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0] });
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 120,
      solverIterations: 2,
      contact: { dat: false, selfContact: false },
      sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.05 },
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0, 1, 2, 3],
      material: { ...ClothPresets.cotton, dampingRate: 5.0 },
    });
    world.step(1);

    // Apply non-zero vertex force, then clear it via setVertexForces(..., [0,0,0])
    cloth.setVertexForces([0], new Float32Array([0, 1.0, 0]));
    world.step(1);
    cloth.setVertexForces([0], new Float32Array([0, 0, 0]));

    // Advance well past sleeping.timeThreshold (0.05s = 6 steps; run 30 steps)
    world.step(30);
    expect(cloth.isSleeping).toBe(true);
    world.dispose();
  });

  it('ThreeBinding on cpu-ref recomputes normals for renderToSim meshes when syncNormals is true', async () => {
    const { BufferAttribute, BufferGeometry, Mesh, MeshBasicMaterial } = await import('three');
    const { createThreeBinding } = await import('../../src/three/index.ts');
    const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 1.0, 0], orientation: 'xz' });
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 120,
      solverIterations: 4,
      contact: { dat: false, selfContact: false },
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0, 1, 2],
      material: ClothPresets.cotton,
    });

    const geom = new BufferGeometry();
    geom.setAttribute('position', new BufferAttribute(new Float32Array(grid.positions), 3));
    geom.setIndex(Array.from(grid.triangles));
    geom.computeVertexNormals();
    const restNorms = new Float32Array((geom.getAttribute('normal') as InstanceType<typeof BufferAttribute>).array as Float32Array);

    const mesh = new Mesh(geom, new MeshBasicMaterial());
    const renderToSim = new Uint32Array(grid.vertexCount);
    for (let i = 0; i < grid.vertexCount; i++) renderToSim[i] = i;

    const fakeRenderer = { domElement: {} as HTMLCanvasElement, isWebGLRenderer: true };
    const binding = createThreeBinding({
      renderer: fakeRenderer,
      world,
      body: cloth,
      mesh,
      renderToSim,
      syncNormals: true,
    });

    world.step(30);
    binding.update();

    const curNorms = (geom.getAttribute('normal') as InstanceType<typeof BufferAttribute>).array as Float32Array;
    let maxNormDiff = 0;
    for (let i = 0; i < restNorms.length; i++) {
      maxNormDiff = Math.max(maxNormDiff, Math.abs(curNorms[i]! - restNorms[i]!));
    }
    expect(maxNormDiff).toBeGreaterThan(0.1);
    binding.dispose();
    world.dispose();
  });

  it('createWorld({ weights }) rejects non-deformable-v1 checkpoints (e.g. local-deformable or rigid) with ConfigValidationError', async () => {
    const {
      LOCAL_DEFORMABLE_WEIGHTS_FP16_URL,
      RIGID_WEIGHTS_FP16_URL,
      loadLocalDeformableWeights,
      loadRigidWeights,
    } = await import('../../src/weights/index.ts');
    const fs = await import('node:fs');
    const localBytes = new Uint8Array(fs.readFileSync(LOCAL_DEFORMABLE_WEIGHTS_FP16_URL));
    const rigidBytes = new Uint8Array(fs.readFileSync(RIGID_WEIGHTS_FP16_URL));
    const localW = await loadLocalDeformableWeights('fp16');
    const rigidW = await loadRigidWeights('fp16');
    expect(localW.modelKind).toBe('deformable-local');
    expect(rigidW.modelKind).toBe('rigid');

    await expect(
      createWorld({ backend: 'cpu-ref', weights: localBytes }),
    ).rejects.toThrow(/deformable-v1|modelKind|ConfigValidationError/i);

    await expect(
      createWorld({ backend: 'cpu-ref', weights: rigidBytes }),
    ).rejects.toThrow(/deformable-v1|modelKind|ConfigValidationError/i);
  });

  it('enforces collisionGroup/collisionMask between deformable bodies and rigid bodies on cpu-ref', async () => {
    const run = async (rigidLayer: number) => {
      const world = await createWorld({
        backend: 'cpu-ref',
        gravity: [0, -9.81, 0],
        fixedDt: 1 / 120,
        solverIterations: 4,
        rigid: { iterations: 8 },
        contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
      });
      const grid = createClothGrid({ width: 0.6, height: 0.6, segmentsX: 2, segmentsY: 2, center: [0, 0.3, 0], orientation: 'xz' });
      const allPinned = Array.from({ length: grid.vertexCount }, (_, i) => i);
      world.addCloth({
        positions: grid.positions,
        triangles: grid.triangles,
        pinnedVertices: allPinned,
        collisionGroup: 0x0001,
        collisionMask: 0x0001,
        material: ClothPresets.cotton,
      });
      const sphere = world.addRigidBody({
        position: [0, 0.43, 0],
        mass: 1.0,
        collisionGroup: rigidLayer,
        collisionMask: rigidLayer,
        shapes: [{ type: 'sphere', radius: 0.1 }],
      });
      world.step(35);
      const st = await sphere.readState();
      world.dispose();
      return st.position[1];
    };

    const yDisjoint = await run(0x0002);
    const yMatching = await run(0x0001);
    // Disjoint layer falls freely through pinned cloth at y=0.3 -> y < 0.10
    expect(yDisjoint).toBeLessThan(0.10);
    // Matching layer bounces/rests on cloth around y >= 0.35
    expect(yMatching).toBeGreaterThan(0.32);
  });

  it('wakes a sleeping deformable body when struck by a dynamic RigidBody and allows sleep with disabled attachments (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: false, selfContact: false, bodyContactRadius: 0.02, bodyContactStiffness: 4000 },
      sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.05 },
    });
    const grid = createClothGrid({ width: 0.4, height: 0.4, segmentsX: 2, segmentsY: 2, center: [0, 0.0, 0], orientation: 'xz' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0, 2, 6, 8],
      material: { ...ClothPresets.cotton, dampingRate: 5.0 },
    });
    const ball = world.addRigidBody({
      position: [0, 0.45, 0],
      mass: 1.0,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    // A disabled attachment must NOT prevent cloth from sleeping
    const att = world.addAttachment({ body: ball, deformable: cloth, vertexIndex: 4, stiffness: 500, enabled: false });
    world.step(30);
    expect(cloth.isSleeping).toBe(true);

    // Launch the rigid ball straight downward into the sleeping cloth
    ball.setVelocity([0, -2.5, 0]);
    world.step(30);
    expect(cloth.isSleeping).toBe(false);
    const pos = await cloth.readPositions();
    // Center vertex 4 must have been pushed downward by the impact (not frozen at y=0!)
    expect(pos[4 * 3 + 1]).toBeLessThan(-0.02);

    att.dispose();
    world.dispose();
  });

  it('truncates fast deformable vertices against thin RigidBody shapes via DAT on cpu-ref (matching rigidDatTruncate.wgsl)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 60,
      solverIterations: 1,
      initialization: 'inertial',
      rigid: { iterations: 2 },
      contact: { dat: true, datGamma: 0.9, selfContact: false, bodyContactRadius: 0.002, bodyContactStiffness: 1000 },
    });
    // Thin kinematic rigid slab at y = 0 (halfThickness = 0.004 -> top at y = +0.004, bottom at y = -0.004)
    world.addRigidBody({
      position: [0, 0, 0],
      mass: 0,
      shapes: [{ type: 'box', halfExtents: [0.5, 0.004, 0.5] }],
    });
    // Free cloth starting at y = +0.015 moving down at -6 m/s (displacement per step = -0.10m >> slab thickness 0.008m!)
    const grid = createClothGrid({ width: 0.1, height: 0.1, segmentsX: 1, segmentsY: 1, center: [0, 0.015, 0], orientation: 'xz' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: ClothPresets.cotton,
    });
    // Give initial downward velocity -6 m/s using impulse (J = m * dv)
    world.step(0);
    cloth.applyImpulse([0, -6.0 * (0.1 * 0.1 * ClothPresets.cotton.density), 0]);
    world.step(1);

    const pos = await cloth.readPositions();
    for (let i = 0; i < cloth.vertexCount; i++) {
      // With rigid DAT truncation, vertices stay strictly on the +Y side of the slab (never tunnel to y < 0!)
      expect(pos[i * 3 + 1]).toBeGreaterThan(0.004);
    }
    world.dispose();
  });

  it('removeRigidBody() wakes sleeping deformables and tears down rigid state cleanly (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
      sleeping: { enabled: true, speedThreshold: 0.2, quietTime: 0.05 },
    });
    const platform = world.addRigidBody({
      position: [0, 0.0, 0],
      mass: 0,
      shapes: [{ type: 'box', halfExtents: [0.5, 0.05, 0.5] }],
    });
    const grid = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.06, 0], orientation: 'xz' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: { ...ClothPresets.cotton, dampingRate: 12.0 },
    });
    world.step(40);
    expect(cloth.isSleeping).toBe(true);

    // Remove the supporting rigid platform -> sleeper MUST wake and fall under gravity!
    world.removeRigidBody(platform);
    world.step(30);
    expect(cloth.isSleeping).toBe(false);
    const pos = await cloth.readPositions();
    expect(pos[1]).toBeLessThan(-0.05);
    world.dispose();
  });

  it('addRigidBody() snapshots live rigid poses before marking rigidTopologyDirty so getPosition() never flashes back to spawn', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 120,
      rigid: { iterations: 8 },
      contact: { dat: false, selfContact: false },
    });
    const rb1 = world.addRigidBody({
      position: [0, 5.0, 0],
      mass: 1.0,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    world.step(40);
    const liveY = rb1.getPosition()[1];
    expect(liveY).toBeLessThan(4.6);

    // Dynamically add a second rigid body -> rb1.getPosition() BEFORE next step must still report liveY, not spawn 5.0!
    world.addRigidBody({
      position: [2, 5.0, 0],
      mass: 1.0,
      shapes: [{ type: 'sphere', radius: 0.1 }],
    });
    expect(rb1.getPosition()[1]).toBeCloseTo(liveY, 5);
    world.dispose();
  });

  it('RigidBody.setTransform()/reset() and World.addCollider() wake sleeping deformables (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, -9.81, 0],
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: true, selfContact: false, bodyContactRadius: 0.015, bodyContactStiffness: 4000 },
      sleeping: { enabled: true, speedThreshold: 0.2, quietTime: 0.05 },
    });
    const platform = world.addRigidBody({
      position: [0, 0.0, 0],
      mass: 0,
      shapes: [{ type: 'box', halfExtents: [0.5, 0.05, 0.5] }],
    });
    const grid = createClothGrid({ width: 0.25, height: 0.25, segmentsX: 2, segmentsY: 2, center: [0, 0.06, 0], orientation: 'xz' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: { ...ClothPresets.cotton, dampingRate: 12.0 },
    });
    world.step(40);
    expect(cloth.isSleeping).toBe(true);

    // 1. Identical setTransform + continued stepping must NOT spuriously wake the sleeper on ANY step
    platform.setTransform([0, 0.0, 0]);
    for (let k = 0; k < 5; k++) {
      world.step(1);
      expect(cloth.isSleeping).toBe(true);
    }

    // 2. Moving the supporting rigid body away MUST wake the sleeper so it falls
    platform.setTransform([0, -5.0, 0]);
    expect(cloth.isSleeping).toBe(false);
    world.step(20);
    expect((await cloth.readPositions())[1]).toBeLessThan(0.0);

    // 3. Re-seat on a static floor plane, let it sleep, then spawn a collider overlapping it -> must wake
    const floor = world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: -1.0 });
    cloth.reset();
    platform.reset([0, 0.0, 0]);
    world.step(40);
    expect(cloth.isSleeping).toBe(true);

    const bump = world.addCollider({ type: 'sphere', center: [0, 0.06, 0], radius: 0.25 });
    expect(cloth.isSleeping).toBe(false);

    // 4. Re-settle cleanly on platform, verify asleep, then spawning a new static rigid body via addRigidBody() wakes sleepers
    world.removeCollider(bump);
    world.removeCollider(floor);
    cloth.reset();
    world.step(40);
    expect(cloth.isSleeping).toBe(true);
    world.addRigidBody({ position: [5, 0, 0], mass: 0, shapes: [{ type: 'sphere', radius: 0.1 }] });
    expect(cloth.isSleeping).toBe(false);
    world.dispose();
  });

  it('allows an attached deformable to sleep when its RigidBody is stationary and wakes it immediately when the RigidBody moves dynamically (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 120,
      solverIterations: 4,
      rigid: { iterations: 8 },
      contact: { dat: false, selfContact: false },
      sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.05 },
    });
    const anchor = world.addRigidBody({
      position: [0, 1.0, 0],
      mass: 1.0,
      shapes: [],
    });
    const grid = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 1, segmentsY: 1, center: [0, 1.0, 0], orientation: 'xz' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: { ...ClothPresets.cotton, dampingRate: 8.0 },
    });
    world.addAttachment({ body: anchor, deformable: cloth, vertexIndex: 0, stiffness: 2000 });

    // Settle while anchor is stationary -> cloth should enter sleep cleanly
    world.step(30);
    expect(cloth.isSleeping).toBe(true);

    // Move anchor dynamically via applyForce / setVelocity (NOT setTransform!) -> attached cloth MUST wake & follow!
    anchor.setVelocity([2.0, 0, 0]);
    world.step(20);
    expect(cloth.isSleeping).toBe(false);
    const pos = await cloth.readPositions();
    expect(pos[0]).toBeGreaterThan(0.05);
    world.dispose();
  });

  it('keeps animated pinned vertices locked to pinTargets under DAT self-contact instead of detaching behind adjacent cloth layers (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 180,
      solverIterations: 4,
      contact: {
        dat: true,
        selfContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.02,
        clothContactRadius: 0.0025,
        clothContactStiffness: 400,
      },
    });
    // Sheet A's pinned collar moves +Z while an adjacent pinned/draped sheet B sits 2 mm in front of it
    // (models a moving gown collar brushing a cape fold or overlapping pinned collar layer).
    const gA = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0], orientation: 'xy' });
    const gB = createClothGrid({ width: 0.2, height: 0.2, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.002], orientation: 'xy' });
    const pinIdx = [0, 1, 2];
    const clothA = world.addCloth({
      positions: gA.positions,
      triangles: gA.triangles,
      pinnedVertices: pinIdx,
      material: ClothPresets.silk,
    });
    const clothB = world.addCloth({
      positions: gB.positions,
      triangles: gB.triangles,
      pinnedVertices: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      material: ClothPresets.silk,
    });

    const tgtA = new Float32Array(pinIdx.length * 3);
    for (let s = 1; s <= 12; s++) {
      const dz = s * 0.006; // Moves +Z right past stationary sheet B
      for (let k = 0; k < pinIdx.length; k++) {
        const vi = pinIdx[k];
        tgtA[k * 3] = gA.positions[vi * 3];
        tgtA[k * 3 + 1] = gA.positions[vi * 3 + 1];
        tgtA[k * 3 + 2] = gA.positions[vi * 3 + 2] + dz;
      }
      clothA.setPinTargets(pinIdx, tgtA);
      world.step(1);
    }

    const posA = await clothA.readPositions();
    let maxPinLag = 0;
    for (let k = 0; k < pinIdx.length; k++) {
      const vi = pinIdx[k];
      maxPinLag = Math.max(
        maxPinLag,
        Math.hypot(posA[vi * 3] - tgtA[k * 3], posA[vi * 3 + 1] - tgtA[k * 3 + 1], posA[vi * 3 + 2] - tgtA[k * 3 + 2]),
      );
    }
    expect(maxPinLag).toBeLessThan(1e-5);
    void clothB;
    world.dispose();
  });

  it('prevents a fast sweeping capsule from snowballing a shallowly grazing (-3 mm) cloth vertex through its centerline (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      gravity: [0, 0, 0],
      fixedDt: 1 / 180,
      solverIterations: 4,
      contact: {
        dat: true,
        selfContact: false,
        analyticSurfaceContact: true,
        bodyContactRadius: 0.008,
        bodyContactStiffness: 1200,
      },
    });
    const grid = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0], orientation: 'xy' });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: [0, 1, 2],
      material: ClothPresets.silk,
    });
    // Capsule of radius 35 mm (ankle/foot scale) aligned directly with bottom-row vertices (y = 0.38)
    // starting at z = -0.032 so vertices 6,7,8 start at gapPrev = -3 mm (shallowly inside +Z side),
    // then sweeps +Z at 24 mm/step (< r) for 5 steps.
    const r = 0.035;
    let cz = -0.032;
    const cap = world.addCollider({
      type: 'capsule',
      a: [-0.25, 0.38, cz],
      b: [0.25, 0.38, cz],
      radius: r,
    });
    for (let s = 0; s < 5; s++) {
      cz += 0.024;
      cap.setTransform([0, 0.38, cz]);
      world.step(1);
    }
    const pos = await cloth.readPositions();
    // Bottom-row free vertices (6, 7, 8) must stay pushed ahead of the capsule (+Z side), never behind centerline!
    for (const vi of [6, 7, 8]) {
      expect(pos[vi * 3 + 2]).toBeGreaterThan(cz + r * 0.5);
    }
    world.dispose();
  });

  it('moving pinned cloth carries adjacent free cloth under DAT without piercing or detaching (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 180,
      solverIterations: 5,
      gravity: [0, -9.81, 0],
      contact: {
        dat: true,
        selfContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.014,
        bodyContactRadius: 0.004,
      },
    });

    // Free cloth resting 4 mm above a moving all-pinned collar/paddle sheet
    const freeGrid = createClothGrid({
      width: 0.20,
      height: 0.20,
      segmentsX: 4,
      segmentsY: 4,
      center: [0.007, 0.004, 0.009],
      orientation: 'xz',
    });
    const freeCloth = world.addCloth({
      positions: freeGrid.positions,
      triangles: freeGrid.triangles,
      material: ClothPresets.silk,
      solverGroup: 0,
    });

    const pinGrid = createClothGrid({
      width: 0.36,
      height: 0.36,
      segmentsX: 2,
      segmentsY: 2,
      center: [0, 0.0, 0],
      orientation: 'xz',
    });
    const allPinIndices = Array.from({ length: pinGrid.positions.length / 3 }, (_, i) => i);
    const pinCloth = world.addCloth({
      positions: pinGrid.positions,
      triangles: pinGrid.triangles,
      pinnedVertices: allPinIndices,
      material: ClothPresets.denim,
      solverGroup: 1,
    });

    const targets = new Float32Array(pinGrid.positions);
    let pinY = 0.0;
    // Sweep upward at 12 mm/substep (2.16 m/s > 2x budgetRadius = 5.95 mm) for 6 substeps!
    for (let s = 0; s < 6; s++) {
      pinY += 0.012;
      for (let i = 0; i < allPinIndices.length; i++) {
        targets[i * 3 + 1] = pinY;
      }
      pinCloth.setPinTargets(allPinIndices, targets);
      world.step(1);
    }

    const freePos = await freeCloth.readPositions();
    const pinPos = await pinCloth.readPositions();

    // 1. Pinned cloth must reach exact pinTarget with zero detachment
    let maxPinErr = 0;
    for (let i = 0; i < allPinIndices.length; i++) {
      maxPinErr = Math.max(maxPinErr, Math.abs(pinPos[i * 3 + 1] - pinY));
    }
    expect(maxPinErr).toBeLessThan(1e-5);

    // 2. EVERY free vertex must stay strictly above the moving pinned sheet (zero tunneling/piercing!)
    let minFreeY = Infinity;
    for (let i = 0; i < freePos.length / 3; i++) {
      if (freePos[i * 3 + 1] < minFreeY) minFreeY = freePos[i * 3 + 1];
    }
    expect(minFreeY).toBeGreaterThan(pinY);

    world.dispose();
  });

  it('slides cloth laterally out from under a stepping capsule pinching against a static floor without trapping (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 180,
      solverIterations: 5,
      gravity: [0, -9.81, 0],
      contact: {
        dat: true,
        selfContact: true,
        analyticSurfaceContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.014,
        bodyContactRadius: 0.008,
        bodyContactStiffness: 1200,
      },
    });

    // Static floor at y = 0
    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

    // Cloth hem resting on the floor (y = 0.004 m)
    const grid = createClothGrid({
      width: 0.24,
      height: 0.24,
      segmentsX: 4,
      segmentsY: 4,
      center: [0.06, 0.004, 0],
      orientation: 'xz',
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: ClothPresets.silk,
    });

    // Foot/toe capsule (r = 0.025 m) stepping straight down from above onto the cloth edge on the floor
    // (normal at cloth edge (-0.060, 0.004) points ~(-0.24, -0.97, 0), pushing down into the static floor!)
    const r = 0.025;
    let cx = -0.054;
    let cy = 0.033;
    const cap = world.addCollider({
      type: 'capsule',
      a: [cx, cy, -0.06],
      b: [cx, cy, 0.06],
      radius: r,
    });

    // Descend down to touch the floor (cy = r + 0.0005 -> bottom = +0.5 mm) while nudging slightly -X
    for (let s = 0; s < 4; s++) {
      cx -= 0.002;
      cy = Math.max(r + 0.0005, cy - 0.006);
      cap.setTransform([cx, cy, 0]);
      world.step(1);
    }

    const pos = await cloth.readPositions();
    let minY = Infinity;
    let minCapGap = Infinity;
    for (let i = 0; i < pos.length / 3; i++) {
      const vx = pos[i * 3], vy = pos[i * 3 + 1], vz = pos[i * 3 + 2];
      if (vy < minY) minY = vy;
      const cz = Math.max(-0.06, Math.min(0.06, vz));
      const gap = Math.hypot(vx - cx, vy - cy, vz - cz) - r;
      if (gap < minCapGap) minCapGap = gap;
    }

    expect(minY).toBeGreaterThan(-0.002);
    expect(minCapGap).toBeGreaterThan(-0.004);
    world.dispose();
  });

  it('prevents a diagonally sweeping small capsule from skewering a coarse triangle interior when barycentric contact shifts across the face (cpu-ref)', async () => {
    // Coarse vertical cloth sheet (10 cm triangles) hit by a short small-radius capsule (r = 0.025 m, len = 0.04 m)
    // sweeping diagonally (+4.5 cm tangentially along X while moving +3.0 cm through Z in 1 substep):
    // at t_prev the closest point sBary_prev is near x = -0.025 (left edge), which is OUTSIDE the shifted capsule
    // at t_next (x = +0.020), while the new closest point bary_next on the same triangle is deep inside the capsule!
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 180,
      solverIterations: 1,
      gravity: [0, 0, 0],
      contact: {
        dat: true,
        selfContact: false,
        analyticSurfaceContact: true,
        refreshMode: 'dat-exact',
        bodyContactRadius: 0.004,
        bodyContactStiffness: 0, // Pure DAT test (zero penalty force) so DAT alone must prevent skewering!
      },
    });

    const grid = createClothGrid({
      width: 0.20,
      height: 0.20,
      segmentsX: 1,
      segmentsY: 1,
      center: [0, 0.5, 0],
      orientation: 'xy',
    });
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: ClothPresets.silk,
    });

    const r = 0.025;
    const cap = world.addCollider({
      type: 'capsule',
      a: [-0.045, 0.48, -0.032],
      b: [-0.045, 0.52, -0.032],
      radius: r,
    });

    // Single diagonal sweep: +0.085 m along X (tangent to triangle) and +0.028 m along Z (past z = 0 surface into -0.004 m)
    // Old sBary_prev at x=-0.045 is 0.085 m away from new capsule at x=+0.040 -> outside!
    // New bary_next at x=+0.040 is at z=0 while capsule surface reaches z=+0.021 -> 21 mm penetration if missed!
    cap.setTransform([0.040, 0.50, -0.004]);
    world.step(1);

    const pos = await cloth.readPositions();
    // Measure minimum Z of the triangle interior at the capsule's X=+0.040, Y=0.50 center
    // Every triangle overlapping (0.040, 0.50) must have been pushed forward to z >= -0.004 + r - 0.003 = +0.018 m!
    let maxZ = -Infinity;
    for (let i = 0; i < pos.length / 3; i++) {
      if (pos[i * 3 + 2] > maxZ) maxZ = pos[i * 3 + 2];
    }
    // Check signed gap of triangle plane around (0.040, 0.50) to capsule center (0.040, 0.50, -0.004):
    // Since vertices on right half must move to z >= +0.021, maxZ must be > 0.015 (before fix: ~0.000!)
    expect(maxZ).toBeGreaterThan(0.015);
    world.dispose();
  });

  it('carries tightly stacked 2-layer cloth folds (1.5 mm apart) ahead of a fast kinematic capsule without self-contact vetoing layer 1 into the capsule (cpu-ref)', async () => {
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 180,
      solverIterations: 5,
      gravity: [0, 0, 0],
      contact: {
        dat: true,
        selfContact: true,
        analyticSurfaceContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.014,
        clothContactRadius: 0.002,
        clothContactStiffness: 400,
        bodyContactRadius: 0.004,
        bodyContactStiffness: 0, // Pure DAT test: self-contact must NOT veto Layer 1 into the sweeping capsule!
      },
    });

    // Two free cloth sheets separated by only 1.5 mm (tightly folded skirt hem):
    // Layer 1 at z = 0.000, Layer 2 at z = +0.0015 (smaller than budgetRadius = 5.95 mm!)
    const gA = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0], orientation: 'xy' });
    const gB = createClothGrid({ width: 0.24, height: 0.24, segmentsX: 2, segmentsY: 2, center: [0, 0.5, 0.0015], orientation: 'xy' });
    const sheetA = world.addCloth({ positions: gA.positions, triangles: gA.triangles, solverGroup: 0, material: ClothPresets.silk });
    const sheetB = world.addCloth({ positions: gB.positions, triangles: gB.triangles, solverGroup: 1, material: ClothPresets.silk });

    const r = 0.03;
    const cap = world.addCollider({
      type: 'capsule',
      a: [-0.20, 0.5, -0.032],
      b: [0.20, 0.5, -0.032],
      radius: r,
    });

    // Single fast substep (+10 mm in +Z -> capsule front reaches z = +0.008 m):
    // Without collider-driven carry in datPinSweep, Layer 1 gets truncated to ~1.2 mm by Layer 2
    // (leaving Layer 1 at z ~ +0.0012 m, 6.8 mm INSIDE the capsule!) and didRefresh stays 0!
    cap.setTransform([0, 0.5, -0.022]);
    world.step(1);

    const posA = await sheetA.readPositions();
    const posB = await sheetB.readPositions();
    // Center vertex (idx 4) of Layer 1 must be carried outside the capsule front (z >= +0.005 m),
    // and Layer 2 must remain strictly in front of Layer 1 (zero layer piercing!)
    const zA = posA[4 * 3 + 2]!;
    const zB = posB[4 * 3 + 2]!;
    expect(zA).toBeGreaterThan(0.005);
    expect(zB).toBeGreaterThan(zA);
    world.dispose();
  });

  it('prevents NeDO log_scale runaway and unpinched-cloth launch when a local patch is pinched under dat-exact budget', async () => {
    const queryRadius = 0.014;
    const datGamma = 0.85;
    const budgetR = 0.5 * datGamma * queryRadius;
    const maxExpectedLogScale = Math.log(2.5 * budgetR) + 1e-4;

    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: 1 / 180,
      solverIterations: 5,
      gravity: [0, -9.81, 0],
      contact: {
        dat: true,
        datGamma,
        selfContact: true,
        analyticSurfaceContact: true,
        refreshMode: 'dat-exact',
        queryRadius,
        clothContactRadius: 0.0025,
        clothContactStiffness: 400,
        bodyContactRadius: 0.009,
        bodyContactStiffness: 1600,
      },
    });

    // Hanging cloth sheet (6x10 grid = 77 verts, top edge pinned at y = 1.4m, bottom hem at y = 0.2m)
    const sx = 6;
    const sy = 10;
    const grid = createClothGrid({
      width: 0.45,
      height: 1.2,
      segmentsX: sx,
      segmentsY: sy,
      center: [0, 0.8, 0.0],
      orientation: 'xy',
    });
    const pinned: number[] = [];
    for (let c = 0; c <= sx; c++) pinned.push(c);
    const restPos = new Float32Array(grid.positions);
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      pinnedVertices: pinned,
      material: {
        density: 0.11,
        triKe: 12,
        triKa: 24,
        edgeKe: 0.00014,
        dampingRate: 0.75,
        strainDamping: 0.0022,
        contactRadius: 0.009,
      },
    });

    // Backing rigid torso capsule behind the cloth at z = -0.065, radius 0.060 (surface at z = -0.005)
    world.addCollider({
      type: 'capsule',
      a: [-0.25, 0.85, -0.065],
      b: [0.25, 0.85, -0.065],
      radius: 0.060,
    });
    // Advancing arm capsule from the front that pinches the middle cloth row against the backing capsule
    const arm = world.addCollider({
      type: 'capsule',
      a: [-0.08, 0.85, +0.055],
      b: [0.08, 0.85, +0.055],
      radius: 0.036,
    });

    let peakLogScale = -Infinity;
    let peakLowerY = -Infinity;
    let peakLowerSpeed = 0;

    // 18 substeps pressing arm inward to z = +0.015 (overlapping backing capsule by 16mm), then 18 substeps releasing
    for (let s = 0; s < 36; s++) {
      let z = 0.055;
      if (s < 18) z = 0.055 - (0.040 * (s + 1)) / 18;
      else z = 0.015 + (0.055 * (s - 17)) / 18;
      arm.setTransform([0, 0.85, z]);
      world.step(1);

      const diag = await world.readDiagnostics();
      for (const ls of diag.groupLogScale) {
        for (const v of ls) peakLogScale = Math.max(peakLogScale, v);
      }
      const [pos, vel] = await Promise.all([cloth.readPositions(), cloth.readVelocities()]);
      for (let v = 0; v < grid.vertexCount; v++) {
        if (restPos[v * 3 + 1] < 0.35) {
          peakLowerY = Math.max(peakLowerY, pos[v * 3 + 1]!);
          peakLowerSpeed = Math.max(peakLowerSpeed, Math.hypot(vel[v * 3]!, vel[v * 3 + 1]!, vel[v * 3 + 2]!));
        }
      }
    }

    expect(peakLogScale).toBeLessThanOrEqual(maxExpectedLogScale);
    expect(peakLowerY).toBeLessThan(0.65);
    expect(peakLowerSpeed).toBeLessThan(7.0);
    world.dispose();
  });

  it('decelerates fast (> 3*budgetR/dt) free cloth cleanly under gravity without dat-exact predict-shortfall energy injection', async () => {
    const dt = 1 / 180;
    const queryRadius = 0.014;
    const datGamma = 0.85;
    // 3 * budgetR / dt = 3.213 m/s; launch at 5.5 m/s upward so 3 predict sweeps would fall short of x_inert
    const world = await createWorld({
      backend: 'cpu-ref',
      fixedDt: dt,
      solverIterations: 5,
      gravity: [0, -9.81, 0],
      contact: {
        dat: true,
        datGamma,
        selfContact: true,
        refreshMode: 'dat-exact',
        queryRadius,
        clothContactRadius: 0.0025,
        clothContactStiffness: 400,
      },
    });

    const grid = createClothGrid({
      width: 0.24,
      height: 0.24,
      segmentsX: 3,
      segmentsY: 3,
      center: [0, 1.0, 0],
      orientation: 'xz',
    });
    const initVel = new Float32Array(grid.vertexCount * 3);
    for (let i = 0; i < grid.vertexCount; i++) initVel[i * 3 + 1] = 5.5;
    const cloth = world.addCloth({
      positions: grid.positions,
      triangles: grid.triangles,
      material: { ...ClothPresets.silk, dampingRate: 0.0 },
    });
    cloth.reset(grid.positions, initVel);

    // Step 30 substeps (1/6 s): exact ballistic vy(t) = 5.5 - 9.81/6 = 3.865 m/s
    let maxVy = 0;
    for (let s = 0; s < 30; s++) {
      world.step(1);
      const vel = await cloth.readVelocities();
      let meanVy = 0;
      for (let i = 0; i < grid.vertexCount; i++) meanVy += vel[i * 3 + 1]!;
      meanVy /= grid.vertexCount;
      maxVy = Math.max(maxVy, meanVy);
    }
    const finalVel = await cloth.readVelocities();
    let finalMeanVy = 0;
    for (let i = 0; i < grid.vertexCount; i++) finalMeanVy += finalVel[i * 3 + 1]!;
    finalMeanVy /= grid.vertexCount;

    // Must never inject upward energy above initial 5.5 m/s, and must decelerate close to 3.865 m/s
    expect(maxVy).toBeLessThan(5.55);
    expect(finalMeanVy).toBeGreaterThan(3.4);
    expect(finalMeanVy).toBeLessThan(4.2);
    world.dispose();
  });
});

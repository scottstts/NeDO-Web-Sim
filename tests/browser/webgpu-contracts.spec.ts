import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim WebGPU engine & API contracts', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('preserves live GPU state across body spawn, removal, and density change without CPU readback', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;

      async function readRawSlice(device: GPUDevice, slice: { buffer: GPUBuffer; byteOffset: number; byteLength: number }) {
        const stg = device.createBuffer({
          size: slice.byteLength,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(slice.buffer, slice.byteOffset, stg, 0, slice.byteLength);
        device.queue.submit([enc.finish()]);
        await stg.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(stg.getMappedRange()).slice();
        stg.unmap();
        stg.destroy();
        return out;
      }

      const grid = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [0, 1.0, 0] });

      // Control trajectory (uninterrupted)
      const ctrl = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const ctrlBody = ctrl.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 4] });
      ctrl.step(15);
      const yAt15Ctrl = (await readRawSlice(ctrl.device!, ctrlBody.getPositionBufferView()))[12 * 3 + 1];
      ctrl.step(12);
      const ctrlFinal = await readRawSlice(ctrl.device!, ctrlBody.getPositionBufferView());
      ctrl.dispose();

      // Dynamic trajectory: NEVER call readPositions() before spawning/removing/changing density!
      const dyn = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const gpuErrors: string[] = [];
      dyn.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const dynBody = dyn.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 4] });
      dyn.step(15);

      // Spawn second unrelated body well away from dynBody, inspect dynBody GPU buffer BEFORE stepping
      const grid2 = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [3.0, 1.0, 0] });
      const extra = dyn.addCloth({ positions: grid2.positions, triangles: grid2.triangles });
      const yRightAfterSpawn = (await readRawSlice(dyn.device!, dynBody.getPositionBufferView()))[12 * 3 + 1];

      dyn.step(6);
      dyn.removeBody(extra);
      const yRightAfterRemove = (await readRawSlice(dyn.device!, dynBody.getPositionBufferView()))[12 * 3 + 1];
      dyn.step(6);
      const dynFinal = await readRawSlice(dyn.device!, dynBody.getPositionBufferView());

      let maxDiff = 0;
      for (let i = 0; i < ctrlFinal.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(dynFinal[i] - ctrlFinal[i]));
      }

      // Density change must preserve live GPU positions without rewinding
      const yBeforeDensity = dynFinal[12 * 3 + 1];
      dynBody.setMaterial({ density: 0.45 });
      const matDensityAfter = dynBody.material.density;
      dyn.step(1);
      const yAfterDensity = (await readRawSlice(dyn.device!, dynBody.getPositionBufferView()))[12 * 3 + 1];

      // Removed handle must report disposed and throw on reads/views
      let removedReadThrew = false;
      try {
        await extra.readPositions();
      } catch {
        removedReadThrew = true;
      }
      let removedViewThrew = false;
      try {
        extra.getPositionBufferView();
      } catch {
        removedViewThrew = true;
      }

      await dyn.device!.queue.onSubmittedWorkDone();
      dyn.dispose();

      return {
        gpuErrors,
        yAt15Ctrl,
        yRightAfterSpawn,
        yRightAfterRemove,
        maxDiff,
        yBeforeDensity,
        yAfterDensity,
        matDensityAfter,
        extraDisposed: extra.isDisposed,
        removedReadThrew,
        removedViewThrew,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.yAt15Ctrl).toBeLessThan(0.99);
    // Spawning must NOT rewind surviving body back to y = 1.0
    expect(Math.abs(res.yRightAfterSpawn - res.yAt15Ctrl)).toBeLessThan(1e-6);
    expect(res.yRightAfterRemove).toBeLessThan(res.yRightAfterSpawn);
    // Trajectory with spawn + remove must match uninterrupted control closely
    expect(res.maxDiff).toBeLessThan(1e-4);
    // Density change must NOT rewind body to y = 1.0 and must update live material getter
    expect(res.matDensityAfter).toBe(0.45);
    expect(Math.abs(res.yAfterDensity - res.yBeforeDensity)).toBeLessThan(0.02);
    expect(res.yAfterDensity).toBeLessThan(0.98);
    expect(res.extraDisposed).toBe(true);
    expect(res.removedReadThrew).toBe(true);
    expect(res.removedViewThrew).toBe(true);
  });

  test('applies zero impulse as no-op, targeted impulse to single vertex, and targetless pin to live GPU position', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const grid = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [0, 1.0, 0] });
      const topo = Nedo.buildClothTopology(grid.positions, grid.triangles);

      // Control: let cloth fall 15 steps and inspect velocity
      const wCtrl = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const bCtrl = wCtrl.addCloth({ positions: grid.positions, triangles: grid.triangles, material: Nedo.ClothPresets.cotton });
      wCtrl.step(15);
      const ctrlVel = await bCtrl.readVelocities();
      const ctrlPos = await bCtrl.readPositions();
      wCtrl.dispose();

      // Test world: NEVER call readPositions/readVelocities before zero impulse, nonzero impulse, and targetless pin!
      const w = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const gpuErrors: string[] = [];
      w.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const b = w.addCloth({ positions: grid.positions, triangles: grid.triangles, material: Nedo.ClothPresets.cotton });
      w.step(15);

      const targetV = 12;
      const neighborV = 13;

      // 1. Zero impulse must leave ALL velocities unchanged
      b.applyImpulse([0, 0, 0], targetV);
      const velAfterZero = await b.readVelocities();

      // 2. Nonzero impulse on targetV must change ONLY targetV by J / m
      const J = 0.005;
      const expectedDv = J / (topo.vertexArea[targetV] * Nedo.ClothPresets.cotton.density);
      b.applyImpulse([0, J, 0], targetV);
      const velAfterImpulse = await b.readVelocities();

      // 3. Targetless pin on a falling vertex (separate fresh run with NO prior readback)
      const wPin = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const bPin = wPin.addCloth({ positions: grid.positions, triangles: grid.triangles, material: Nedo.ClothPresets.cotton });
      wPin.step(15);
      // Pin vertex 12 at its CURRENT live moving GPU position (no readback called!)
      bPin.pinVertex(targetV);
      wPin.step(15);
      const posAfterPin = await bPin.readPositions();

      await w.device!.queue.onSubmittedWorkDone();
      await wPin.device!.queue.onSubmittedWorkDone();
      w.dispose();
      wPin.dispose();

      return {
        gpuErrors,
        ctrlVyTarget: ctrlVel[targetV * 3 + 1],
        ctrlVyNeighbor: ctrlVel[neighborV * 3 + 1],
        zeroVyTarget: velAfterZero[targetV * 3 + 1],
        zeroVyNeighbor: velAfterZero[neighborV * 3 + 1],
        impVyTarget: velAfterImpulse[targetV * 3 + 1],
        impVyNeighbor: velAfterImpulse[neighborV * 3 + 1],
        expectedDv,
        ctrlYAt15: ctrlPos[targetV * 3 + 1],
        pinnedYAfter30: posAfterPin[targetV * 3 + 1],
        neighborYAfter30: posAfterPin[neighborV * 3 + 1],
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.ctrlVyTarget).toBeLessThan(-0.3);
    // Zero impulse preserves exact velocities of both target and neighbor
    expect(Math.abs(res.zeroVyTarget - res.ctrlVyTarget)).toBeLessThan(1e-5);
    expect(Math.abs(res.zeroVyNeighbor - res.ctrlVyNeighbor)).toBeLessThan(1e-5);
    // Nonzero impulse modifies ONLY target by exact J / m
    expect(Math.abs((res.impVyTarget - res.ctrlVyTarget) - res.expectedDv)).toBeLessThan(1e-4);
    expect(Math.abs(res.impVyNeighbor - res.ctrlVyNeighbor)).toBeLessThan(1e-5);
    // Targetless pin holds vertex at live y (at step 15), NOT rest y=1.0, while neighbor continues falling
    expect(res.ctrlYAt15).toBeLessThan(0.99);
    expect(Math.abs(res.pinnedYAfter30 - res.ctrlYAt15)).toBeLessThan(1e-4);
    expect(res.neighborYAfter30).toBeLessThan(res.pinnedYAfter30 - 0.01);
  });

  test('detects mixed-scale VT and EE contacts conservatively on 4m elements near corners and center', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;

      async function probeMixedScale(smallX: number, smallZ: number) {
        const w = await Nedo.createWorld({
          solverIterations: 1,
          contact: { dat: true, selfContact: true, queryRadius: 0.02, filterRings: 1 },
        });
        // Large 4m x 4m right triangle in y = 0 plane: (0,0,0), (4,0,0), (0,0,4)
        const bigPos = new Float32Array([
          0, 0, 0,
          4, 0, 0,
          0, 0, 4,
        ]);
        const bigTri = new Uint32Array([0, 1, 2]);
        w.addCloth({ positions: bigPos, triangles: bigTri, pinnedVertices: [0, 1, 2] });

        // Small 4cm triangle placed 1mm above the large triangle at (smallX, 0.001, smallZ)
        const smallPos = new Float32Array([
          smallX, 0.001, smallZ,
          smallX + 0.04, 0.001, smallZ,
          smallX, 0.001, smallZ + 0.04,
        ]);
        const smallTri = new Uint32Array([0, 1, 2]);
        w.addCloth({ positions: smallPos, triangles: smallTri, pinnedVertices: [0, 1, 2] });

        w.step(1);
        const diag = await w.readDiagnostics();
        w.dispose();
        return { activeVt: diag.activeVtPairs, activeEe: diag.activeEePairs };
      }

      // 1. Small triangle near the (0,0,0) corner of the 4m triangle (previously reported 0!)
      const nearCorner = await probeMixedScale(0.05, 0.05);
      // 2. Small triangle deep inside the 4m triangle
      const interior = await probeMixedScale(1.0, 1.0);
      // 3. Small triangle crossing the 4m hypotenuse edge (tests mixed-scale normal-vs-oversized EE detection!)
      const acrossEdge = await probeMixedScale(1.98, 1.98);

      return { nearCorner, interior, acrossEdge };
    });

    // All 3 vertices of the small triangle are 1mm above the 4m triangle face => exact brute-force VT count = 3
    expect(res.nearCorner.activeVt).toBe(3);
    expect(res.interior.activeVt).toBe(3);
    // Near the (0,0) corner (0.05m), edges are > 0.02m away from the 4m legs; across hypotenuse (1.98,1.98)
    // the small triangle's edges cross within 1mm of the 4m hypotenuse => must detect EE pairs!
    expect(res.acrossEdge.activeEe).toBeGreaterThanOrEqual(2);
  });

  test('recovers from contact overflow once with idempotent diagnostics, background polling, and growContactCapacities()', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;

      function addStackedPair(w: ReturnType<typeof Nedo.createWorld> extends Promise<infer W> ? W : never) {
        const g0 = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [0, 0.5, 0] });
        const g1 = Nedo.createClothGrid({ width: 0.4, height: 0.4, segmentsX: 4, segmentsY: 4, center: [0, 0.504, 0] });
        w.addCloth({ positions: g0.positions, triangles: g0.triangles, pinnedVertices: [0, 4, 20, 24] });
        w.addCloth({ positions: g1.positions, triangles: g1.triangles, pinnedVertices: [0, 4, 20, 24] });
      }

      // A. With diagnostics polling: 3 reads without stepping must consume overflow ONCE and be idempotent
      const wA = await Nedo.createWorld({
        solverIterations: 2,
        contact: { dat: true, selfContact: true, queryRadius: 0.02, vtPairCapacity: 1, eePairCapacity: 1 },
      });
      addStackedPair(wA);
      let eventsA = 0;
      wA.on('contactOverflow', () => { eventsA++; });
      wA.step(1);

      const d1 = await wA.readDiagnostics();
      const d2 = await wA.readDiagnostics();
      const d3 = await wA.readDiagnostics();

      // Next step at grown capacity must have 0 overflows!
      wA.step(1);
      const dAfterGrow = await wA.readDiagnostics();

      // Explicit growContactCapacities() with bounded clamping against device limits
      const grownManual = wA.growContactCapacities(1e12, 1e12);
      wA.dispose();

      // B. WITHOUT ever calling readDiagnostics(): background non-blocking watchdog must emit & grow automatically
      const wB = await Nedo.createWorld({
        solverIterations: 2,
        contact: { dat: true, selfContact: true, queryRadius: 0.02, vtPairCapacity: 1, eePairCapacity: 1 },
      });
      addStackedPair(wB);
      let eventsB = 0;
      let autoNewVt = 0;
      wB.on('contactOverflow', (ev) => {
        eventsB++;
        autoNewVt = ev.newVtCapacity;
      });
      wB.step(1);
      // Wait for async non-blocking 16-byte poll to complete
      await new Promise((r) => setTimeout(r, 100));
      wB.step(1);
      await new Promise((r) => setTimeout(r, 100));
      wB.dispose();

      return {
        eventsA,
        d1Cap: d1.vtCapacity,
        d2Cap: d2.vtCapacity,
        d3Cap: d3.vtCapacity,
        d2Ov: d2.vtOverflow + d2.eeOverflow,
        d3Ov: d3.vtOverflow + d3.eeOverflow,
        dAfterGrowOv: dAfterGrow.vtOverflow + dAfterGrow.eeOverflow,
        dAfterGrowPairs: dAfterGrow.activeVtPairs + dAfterGrow.activeEePairs,
        grownManual,
        eventsB,
        autoNewVt,
      };
    });

    expect(res.eventsA).toBe(1);
    expect(res.d1Cap).toBeGreaterThan(1);
    expect(res.d2Cap).toBe(res.d1Cap);
    expect(res.d3Cap).toBe(res.d1Cap);
    expect(res.d2Ov).toBe(0);
    expect(res.d3Ov).toBe(0);
    expect(res.dAfterGrowOv).toBe(0);
    expect(res.dAfterGrowPairs).toBeGreaterThan(10);
    expect(res.grownManual.vtCapacity).toBeLessThanOrEqual(4_194_304);
    expect(res.eventsB).toBe(1);
    expect(res.autoNewVt).toBeGreaterThan(1);
  });

  test('preserves per-step gravity, forces, impulses, and collider moves inside deferred encodeStep()', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const grid = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [0, 0.5, 0] });

      // Immediate submission baseline
      const wImm = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const bImm = wImm.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 3] });
      const cImm = wImm.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0.1 });
      wImm.setGravity([0, -9.81, 0]);
      bImm.applyForce([0.2, 0, 0], 8);
      wImm.step(1);
      wImm.setGravity([0, +9.81, 0]);
      bImm.applyImpulse([0, 0.002, 0], 8);
      cImm.setTransform([0, 0.2, 0]);
      wImm.step(1);
      const immPos = await bImm.readPositions();
      const immVel = await bImm.readVelocities();
      wImm.dispose();

      // Deferred single-encoder submission
      const wDef = await Nedo.createWorld({ solverIterations: 4, contact: { dat: false, selfContact: false } });
      const gpuErrors: string[] = [];
      wDef.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bDef = wDef.addCloth({ positions: grid.positions, triangles: grid.triangles, pinnedVertices: [0, 3] });
      const cDef = wDef.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0.1 });

      const enc = wDef.device!.createCommandEncoder();
      wDef.setGravity([0, -9.81, 0]);
      bDef.applyForce([0.2, 0, 0], 8);
      wDef.encodeStep(enc, 1);

      wDef.setGravity([0, +9.81, 0]);
      bDef.applyImpulse([0, 0.002, 0], 8);
      cDef.setTransform([0, 0.2, 0]);
      wDef.encodeStep(enc, 1);

      wDef.device!.queue.submit([enc.finish()]);
      const defPos = await bDef.readPositions();
      const defVel = await bDef.readVelocities();
      wDef.dispose();

      let maxPosDiff = 0;
      let maxVelDiff = 0;
      for (let i = 0; i < immPos.length; i++) {
        maxPosDiff = Math.max(maxPosDiff, Math.abs(immPos[i] - defPos[i]));
        maxVelDiff = Math.max(maxVelDiff, Math.abs(immVel[i] - defVel[i]));
      }
      return { gpuErrors, maxPosDiff, maxVelDiff, immVy: immVel[8 * 3 + 1], defVy: defVel[8 * 3 + 1] };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.maxPosDiff).toBeLessThan(1e-6);
    expect(res.maxVelDiff).toBeLessThan(1e-5);
  });

  test('produces matching barycentric visual positions and deformed normals across webgpu-direct, webgl-async-ring, and cpu', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const cage = Nedo.createTetBox({ size: [0.3, 0.3, 0.3], cells: [2, 2, 2], center: [0, 0.4, 0] });

      function makeVisualMesh() {
        const g = new THREE.SphereGeometry(0.12, 10, 8);
        g.translate(0, 0.4, 0);
        g.computeVertexNormals();
        const pos = new Float32Array(g.getAttribute('position').array);
        const normInit = new Float32Array(g.getAttribute('normal').array);
        const embedding = Nedo.computeBarycentricEmbedding(pos, cage.positions, cage.tetrahedra);
        const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x33aa88 }));
        return { g, mesh, embedding, normInit };
      }

      // 1. WebGPU Direct
      const gpuCanvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const gpuRenderer = new THREE_GPU.WebGPURenderer({ canvas: gpuCanvas, antialias: false });
      await gpuRenderer.init();
      const dev = NedoThree.getWebGPUDevice(gpuRenderer)!;
      const gpuErrors: string[] = [];
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const wGpu = await Nedo.createWorld({
        device: dev,
        solverIterations: 4,
        contact: { dat: false, selfContact: false },
      });
      // Pin top-left corner vertices only so the cube shears/tilts strongly under gravity, changing visual normals!
      const pinned = [0, 1, 2];
      const softGpu = wGpu.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
        pinnedVertices: pinned,
      });
      const vGpu = makeVisualMesh();
      const sceneGpu = new THREE.Scene();
      sceneGpu.add(vGpu.mesh);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
      cam.position.set(0, 0.4, 2);

      const bGpu = NedoThree.createThreeBinding({
        renderer: gpuRenderer,
        world: wGpu,
        body: softGpu,
        mesh: vGpu.mesh,
        embedding: vGpu.embedding,
        syncNormals: true,
      });
      gpuRenderer.render(sceneGpu, cam);
      wGpu.step(12);
      bGpu.update();
      await dev.queue.onSubmittedWorkDone();

      // Read back Three.js GPU vertex buffers directly to verify real GPU-written positions AND normals!
      const backend = (gpuRenderer as unknown as { backend: { get(attr: object): { buffer: GPUBuffer } } }).backend;
      const threePosGpu = backend.get(vGpu.g.getAttribute('position')).buffer;
      const threeNormGpu = backend.get(vGpu.g.getAttribute('normal')).buffer;
      const visBytes = vGpu.g.getAttribute('position').count * 12;

      const readGpuBuf = async (buf: GPUBuffer) => {
        const stg = dev.createBuffer({ size: visBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(buf, 0, stg, 0, visBytes);
        dev.queue.submit([enc.finish()]);
        await stg.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(stg.getMappedRange()).slice();
        stg.unmap();
        stg.destroy();
        return out;
      };

      const gpuVisPos = await readGpuBuf(threePosGpu);
      const gpuVisNorm = await readGpuBuf(threeNormGpu);
      const cagePosGpu = await softGpu.readPositions();

      // Compute exact analytical barycentric positions & Three.js deformed normals from cagePosGpu
      const refGeom = vGpu.g.clone();
      const refPos = refGeom.getAttribute('position').array as Float32Array;
      for (let rv = 0; rv < refGeom.getAttribute('position').count; rv++) {
        const t = vGpu.embedding.tetIds[rv];
        const w0 = vGpu.embedding.weights[rv * 4];
        const w1 = vGpu.embedding.weights[rv * 4 + 1];
        const w2 = vGpu.embedding.weights[rv * 4 + 2];
        const w3 = vGpu.embedding.weights[rv * 4 + 3];
        for (let c = 0; c < 3; c++) {
          refPos[rv * 3 + c] =
            w0 * cagePosGpu[cage.tetrahedra[t * 4] * 3 + c] +
            w1 * cagePosGpu[cage.tetrahedra[t * 4 + 1] * 3 + c] +
            w2 * cagePosGpu[cage.tetrahedra[t * 4 + 2] * 3 + c] +
            w3 * cagePosGpu[cage.tetrahedra[t * 4 + 3] * 3 + c];
        }
      }
      refGeom.computeVertexNormals();
      const refNorm = refGeom.getAttribute('normal').array as Float32Array;

      const referenced = new Uint8Array(refGeom.getAttribute('position').count);
      const idxArr = refGeom.getIndex()!.array;
      for (let k = 0; k < idxArr.length; k++) referenced[idxArr[k]] = 1;

      let gpuPosErr = 0;
      let gpuNormErr = 0;
      let maxNormDeltaFromRest = 0;
      for (let rv = 0; rv < referenced.length; rv++) {
        for (let c = 0; c < 3; c++) {
          const i = rv * 3 + c;
          gpuPosErr = Math.max(gpuPosErr, Math.abs(gpuVisPos[i] - refPos[i]));
          if (referenced[rv]) {
            gpuNormErr = Math.max(gpuNormErr, Math.abs(gpuVisNorm[i] - refNorm[i]));
            maxNormDeltaFromRest = Math.max(maxNormDeltaFromRest, Math.abs(gpuVisNorm[i] - vGpu.normInit[i]));
          }
        }
      }

      bGpu.dispose();
      wGpu.dispose();
      gpuRenderer.dispose();

      // 2. WebGL Async Ring
      const glCanvas = document.getElementById('canvas-webgl') as HTMLCanvasElement;
      const glRenderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: false });
      const wGl = await Nedo.createWorld({
        solverIterations: 4,
        contact: { dat: false, selfContact: false },
      });
      const softGl = wGl.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
        pinnedVertices: pinned,
      });
      const vGl = makeVisualMesh();
      const bGl = NedoThree.createThreeBinding({
        renderer: glRenderer,
        world: wGl,
        body: softGl,
        mesh: vGl.mesh,
        embedding: vGl.embedding,
        syncNormals: true,
      });

      wGl.step(12);
      // Kick readback and let mapAsync resolve
      for (let k = 0; k < 6; k++) {
        bGl.update();
        await new Promise((r) => setTimeout(r, 15));
      }
      bGl.update();

      const glVisPos = vGl.g.getAttribute('position').array as Float32Array;
      const glVisNorm = vGl.g.getAttribute('normal').array as Float32Array;
      let glPosErr = 0;
      let glNormErr = 0;
      for (let i = 0; i < refPos.length; i++) {
        glPosErr = Math.max(glPosErr, Math.abs(glVisPos[i] - refPos[i]));
        glNormErr = Math.max(glNormErr, Math.abs(glVisNorm[i] - refNorm[i]));
      }

      bGl.dispose();
      wGl.dispose();
      glRenderer.dispose();

      return {
        gpuErrors,
        visVerts: vGpu.g.getAttribute('position').count,
        cageVerts: cage.vertexCount,
        gpuPosErr,
        gpuNormErr,
        maxNormDeltaFromRest,
        glPosErr,
        glNormErr,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.visVerts).not.toBe(res.cageVerts);
    expect(res.gpuPosErr).toBeLessThan(1e-4);
    expect(res.gpuNormErr).toBeLessThan(1e-3);
    expect(res.maxNormDeltaFromRest).toBeGreaterThan(0.01); // normals actually deformed from rest pose!
    expect(res.glPosErr).toBeLessThan(1e-4);
    expect(res.glNormErr).toBeLessThan(1e-3);
  });

  test('verifies per-body contactRadius, Rayleigh free-fall invariance, GPU telemetry, readback stream, cofactor skinning, multi-mesh binding, sleeping, and cached pipeline init', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Shared GPUDevice pipeline cache & async init speed
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;
      dev.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      const tW1 = performance.now();
      const w1 = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: { dat: true, selfContact: false },
      });
      const firstInitMs = performance.now() - tW1;
      await w1.warmPipelines(['tet', 'skinning', 'telemetry']);
      w1.dispose();

      const tW2 = performance.now();
      const w2 = await Nedo.createWorld({
        device: dev,
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: { dat: true, selfContact: false },
        sleeping: { enabled: true, speedThreshold: 0.04, quietTime: 0.04 },
      });
      const cachedInitMs = performance.now() - tW2;

      // 2. Per-body contactRadius: two cubes side-by-side with r=0.0005 vs r=0.008 on y=0 plane
      const boxA = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [-0.2, 0.06, 0] });
      const boxB = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [0.2, 0.06, 0] });
      const bodySmallR = w2.addSoftBody({
        positions: boxA.positions,
        tetrahedra: boxA.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.firmGel, contactRadius: 0.0005, dampingRate: 6.0, strainDamping: 0.003 },
      });
      const bodyLargeR = w2.addSoftBody({
        positions: boxB.positions,
        tetrahedra: boxB.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.firmGel, contactRadius: 0.008, dampingRate: 6.0, strainDamping: 0.003 },
      });
      w2.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

      // 3. Multi-mesh binding (2 visual meshes bound to same SoftBody: one cofactor, one recompute!) + getGpuBuffers()
      const gCof = new THREE.IcosahedronGeometry(0.04, 1);
      gCof.translate(-0.2, 0.06, 0);
      const embCof = Nedo.computeBarycentricEmbedding(new Float32Array(gCof.getAttribute('position').array), boxA.positions, boxA.tetrahedra);
      const meshCof = new THREE.Mesh(gCof, new THREE.MeshStandardMaterial());
      const bindCof = NedoThree.createThreeBinding({
        renderer, world: w2, body: bodySmallR, mesh: meshCof, embedding: embCof, normalMode: 'cofactor',
      });

      const gProxy = new THREE.BoxGeometry(0.08, 0.08, 0.08);
      gProxy.translate(-0.2, 0.06, 0);
      const embProxy = Nedo.computeBarycentricEmbedding(new Float32Array(gProxy.getAttribute('position').array), boxA.positions, boxA.tetrahedra);
      const meshProxy = new THREE.Mesh(gProxy, new THREE.MeshStandardMaterial());
      const bindProxy = NedoThree.createThreeBinding({
        renderer, world: w2, body: bodySmallR, mesh: meshProxy, embedding: embProxy, normalMode: 'recompute',
      });

      const scene = new THREE.Scene();
      scene.add(meshCof);
      scene.add(meshProxy);
      const cam = new THREE.PerspectiveCamera(45, 1, 0.01, 20);
      cam.position.set(0, 0.2, 0.8);
      renderer.render(scene, cam);

      // Step to settle
      for (let f = 0; f < 30; f++) {
        w2.step(4);
        bindCof.update();
        bindProxy.update();
      }
      renderer.render(scene, cam);

      // Concurrent readPositions (tests persistent staging + concurrency fallback!) & GPU telemetry
      const [posA, posB, tel] = await Promise.all([
        bodySmallR.readPositions(),
        bodyLargeR.readPositions(),
        w2.readTelemetry(),
      ]);
      const telA = tel.find((t) => t.bodyId === bodySmallR.id)!;
      const telB = tel.find((t) => t.bodyId === bodyLargeR.id)!;

      // Readback stream (positions + velocities + normals)
      const stream = bodySmallR.createReadbackStream({ includeVelocities: true, includeNormals: true });
      const sPos = new Float32Array(bodySmallR.vertexCount * 3);
      const sVel = new Float32Array(bodySmallR.vertexCount * 3);
      const sNorm = new Float32Array(bodySmallR.vertexCount * 3);
      let gotStream = false;
      for (let k = 0; k < 6 && !gotStream; k++) {
        stream.scheduleReadback();
        await new Promise((r) => setTimeout(r, 12));
        gotStream = stream.consumeLatest(sPos, sVel, sNorm);
      }
      let streamPosDiff = 0;
      for (let i = 0; i < posA.length; i++) streamPosDiff = Math.max(streamPosDiff, Math.abs(sPos[i] - posA[i]));

      // Check cofactor GPU normals are unit length and finite
      const gpuBufs = bindCof.getGpuBuffers();
      let cofNormalValid = false;
      if (gpuBufs && gpuBufs.normal) {
        const nBytes = gCof.getAttribute('position').count * 12;
        const st = dev.createBuffer({ size: nBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(gpuBufs.normal, 0, st, 0, nBytes);
        dev.queue.submit([enc.finish()]);
        await st.mapAsync(GPUMapMode.READ);
        const nf = new Float32Array(st.getMappedRange());
        let ok = true;
        for (let i = 0; i < nf.length; i += 3) {
          const l = Math.hypot(nf[i], nf[i + 1], nf[i + 2]);
          if (!Number.isFinite(l) || Math.abs(l - 1) > 1e-3) { ok = false; break; }
        }
        cofNormalValid = ok;
        st.unmap();
        st.destroy();
      }

      // Sleeping lifecycle on WebGPU: settle -> sleeps -> step skips -> applyImpulse wakes!
      for (let k = 0; k < 25 && !(bodySmallR.isSleeping && bodyLargeR.isSleeping); k++) {
        w2.step(10);
        await new Promise((r) => setTimeout(r, 10));
      }
      const sleptBoth = bodySmallR.isSleeping && bodyLargeR.isSleeping;
      w2.step(5);
      const substepsWhileSleeping = w2.getStats().lastSubstepCount;
      bodySmallR.applyImpulse([0, 0.5, 0]);
      const wokeOnImpulse = !bodySmallR.isSleeping;
      w2.step(4);
      const substepsAfterWake = w2.getStats().lastSubstepCount;

      stream.dispose();
      bindCof.dispose();
      bindProxy.dispose();
      w2.dispose();
      renderer.dispose();

      // 4. Rayleigh strainDamping free-fall invariance check (falls at ~0.5*g*t^2 vs global dampingRate)
      const wFree = await Nedo.createWorld({
        fixedDt: 1 / 240,
        solverIterations: 5,
        contact: { dat: false, selfContact: false },
      });
      const boxFree = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [1, 1, 1], center: [0, 2.0, 0] });
      wFree.addSoftBody({
        positions: boxFree.positions,
        tetrahedra: boxFree.tetrahedra,
        material: { ...Nedo.SoftBodyPresets.jelly, dampingRate: 0, strainDamping: 0.01 },
      });
      wFree.step(48); // 0.2 s free fall -> expected drop = 0.5 * 9.81 * 0.04 = 0.1962 m
      const telFree = await wFree.readTelemetry();
      const dropRayleigh = 2.0 - telFree[0].centerOfMass[1];
      wFree.dispose();

      return {
        gpuErrors,
        firstInitMs,
        cachedInitMs,
        minYA: telA.aabbMin[1],
        minYB: telB.aabbMin[1],
        contactVertsA: telA.contactVertexCount,
        gotStream,
        streamPosDiff,
        cofNormalValid,
        hasGpuBufs: Boolean(gpuBufs?.position && gpuBufs?.normal),
        sleptBoth,
        substepsWhileSleeping,
        wokeOnImpulse,
        substepsAfterWake,
        dropRayleigh,
        posBCount: posB.length,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.cachedInitMs).toBeLessThan(80);
    // Larger contactRadius (8mm) settles visibly higher than smaller contactRadius (0.5mm)
    expect(res.minYB - res.minYA).toBeGreaterThan(0.004);
    expect(res.contactVertsA).toBeGreaterThan(0);
    expect(res.gotStream).toBe(true);
    expect(res.streamPosDiff).toBeLessThan(1e-5);
    expect(res.hasGpuBufs).toBe(true);
    expect(res.cofNormalValid).toBe(true);
    expect(res.sleptBoth).toBe(true);
    expect(res.substepsWhileSleeping).toBe(0);
    expect(res.wokeOnImpulse).toBe(true);
    expect(res.substepsAfterWake).toBe(4);
    // Rayleigh strainDamping must NOT slow down gravity free-fall (expected ~0.196 m)
    expect(res.dropRayleigh).toBeGreaterThan(0.18);
    expect(res.dropRayleigh).toBeLessThan(0.21);
  });

  test('verifies stitch contact-filter closure, trimesh contactRadius & sleep wake, and race-free NaN diagnostics', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const gpuErrors: string[] = [];

      // 1. Two cloth panels joined by addStitch() with active self-contact + DAT must close tightly without barrier fighting
      const gA = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 3, segmentsY: 3, center: [-0.1005, 0.5, 0] });
      const gB = Nedo.createClothGrid({ width: 0.2, height: 0.2, segmentsX: 3, segmentsY: 3, center: [0.1005, 0.5, 0] });
      const wSt = await Nedo.createWorld({
        precision: 'fp32',
        fixedDt: 1 / 300,
        solverIterations: 10,
        contact: { dat: true, selfContact: true, clothContactRadius: 0.002, clothContactStiffness: 1000 },
      });
      wSt.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bA = wSt.addCloth({ positions: gA.positions, triangles: gA.triangles, pinnedVertices: [0, 12], material: { ...Nedo.ClothPresets.cotton, dampingRate: 1.5 } });
      const bB = wSt.addCloth({ positions: gB.positions, triangles: gB.triangles, pinnedVertices: [3, 15], material: { ...Nedo.ClothPresets.cotton, dampingRate: 1.5 } });
      for (let r = 0; r < 4; r++) {
        wSt.addStitch({
          bodyA: bA,
          vertexA: r * 4 + 3,
          bodyB: bB,
          edgeVertexB0: r * 4,
          edgeVertexB1: Math.min(r + 1, 3) * 4,
          ratio: 0,
          stiffness: 1000,
        });
      }
      wSt.step(900);
      const [pA, vA, pB, vB, dSt] = await Promise.all([
        bA.readPositions(),
        bA.readVelocities(),
        bB.readPositions(),
        bB.readVelocities(),
        wSt.readDiagnostics(),
      ]);
      wSt.dispose();
      const stitchContactPairs = dSt.activeVtPairs + dSt.activeEePairs;
      let sq = 0;
      for (let i = 0; i < vA.length; i++) sq += vA[i] * vA[i] + vB[i] * vB[i];
      const stitchRmsMmS = Math.sqrt(sq / (vA.length + vB.length)) * 1000;
      let stitchMaxGapMm = 0;
      for (let r = 0; r < 4; r++) {
        const ia = (r * 4 + 3) * 3;
        const ib = (r * 4) * 3;
        stitchMaxGapMm = Math.max(
          stitchMaxGapMm,
          Math.hypot(pA[ia] - pB[ib], pA[ia + 1] - pB[ib + 1], pA[ia + 2] - pB[ib + 2]) * 1000,
        );
      }

      // 2. TriMesh collider honors per-body contactRadius > default maxQueryDist (0.05) AND wakes sleeping bodies
      const triPos = new Float32Array([-1, 0, -1, -1, 0, 1, 1, 0, 1, 1, 0, -1]);
      const triIdx = new Uint32Array([0, 1, 2, 0, 2, 3]);
      const small = Nedo.createClothGrid({ width: 0.1, height: 0.1, segmentsX: 2, segmentsY: 2, center: [0, 0.055, 0] });
      const wTm = await Nedo.createWorld({
        precision: 'fp32',
        gravity: [0, 0, 0],
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: { dat: false, selfContact: false, bodyContactRadius: 0.002, bodyContactStiffness: 1000 },
        sleeping: { enabled: true, speedThreshold: 0.01, quietTime: 0.05 },
      });
      wTm.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bTm = wTm.addCloth({
        positions: small.positions,
        triangles: small.triangles,
        material: { ...Nedo.ClothPresets.cotton, contactRadius: 0.06 },
      });
      const tmCol = wTm.addCollider({ type: 'trimesh', positions: triPos, indices: triIdx, friction: 0.5 });
      wTm.step(10);
      const tmPos = await bTm.readPositions();
      const tmPushUpMm = (tmPos[1] - 0.055) * 1000;
      tmCol.setTransform([0, -2, 0]);
      bTm.reset(small.positions);
      for (let k = 0; k < 5; k++) {
        wTm.step(10);
        await new Promise((r) => setTimeout(r, 15));
      }
      const slept = bTm.isSleeping;
      tmCol.setTransform([0, -1.5, 0]);
      const wokeOnTrimesh = !bTm.isSleeping;
      for (let k = 0; k < 5; k++) {
        wTm.step(10);
        await new Promise((r) => setTimeout(r, 15));
      }
      const slept2 = bTm.isSleeping;
      const stHandle = wTm.addStitch({ bodyA: bTm, vertexA: 0, bodyB: bTm, edgeVertexB0: 8, edgeVertexB1: 7, ratio: 0.5, stiffness: 500 });
      const wokeOnStitch = !bTm.isSleeping;
      stHandle.dispose();
      wTm.dispose();

      // 3. Race-free renderExport NaN detection on the very last vertex of a multi-workgroup mesh
      const big = Nedo.createClothGrid({ width: 1.0, height: 1.0, segmentsX: 48, segmentsY: 48, center: [0, 0.5, 0] });
      const wNan = await Nedo.createWorld({ precision: 'fp32', solverIterations: 1, contact: { dat: false, selfContact: false } });
      wNan.device!.onuncapturederror = (e) => gpuErrors.push(e.error.message);
      const bNan = wNan.addCloth({ positions: big.positions, triangles: big.triangles });
      const bad = new Float32Array(big.positions);
      bad[bad.length - 1] = Number.NaN;
      bNan.reset(bad);
      let missedNan = 0;
      for (let k = 0; k < 10; k++) {
        wNan.step(1);
        const d = await wNan.readDiagnostics();
        if (!d.nanDetected) missedNan++;
      }
      wNan.dispose();

      return { gpuErrors, stitchRmsMmS, stitchMaxGapMm, stitchContactPairs, tmPushUpMm, slept, wokeOnTrimesh, slept2, wokeOnStitch, missedNan };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.stitchContactPairs).toBe(0);
    expect(res.stitchMaxGapMm).toBeLessThan(0.25);
    expect(res.stitchRmsMmS).toBeLessThan(6.0);
    expect(res.tmPushUpMm).toBeGreaterThan(5.0);
    expect(res.slept).toBe(true);
    expect(res.wokeOnTrimesh).toBe(true);
    expect(res.slept2).toBe(true);
    expect(res.wokeOnStitch).toBe(true);
    expect(res.missedNan).toBe(0);
  });
});

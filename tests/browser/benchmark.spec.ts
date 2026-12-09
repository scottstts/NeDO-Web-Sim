import { expect, test } from '@playwright/test';

interface BenchRow {
  scene: string;
  precision: string;
  verts: number;
  elements: string;
  dt: string;
  iters: number;
  dat: boolean;
  substepsRun: number;
  totalMs: number;
  msPerSubstep: number;
  effectiveFps60Hz: number;
  realTimeFactor: number;
  activeVt: number;
  activeEe: number;
  invertedTets: number;
}

test.describe('nedo-web-sim Apple Silicon WebGPU benchmarks', () => {
  test('measures simulation throughput and WebGL readback latency across workloads', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const report = await page.evaluate(async () => {
      const { Nedo, NedoWebGL } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      const rows: BenchRow[] = [];

      async function benchWorkload(
        scene: string,
        precision: 'fp32' | 'f16',
        iters: number,
        setup: (w: ReturnType<typeof Nedo.createWorld> extends Promise<infer W> ? W : never) => string,
        contactOpts: { dat?: boolean; selfContact?: boolean; queryRadius?: number; refreshMode?: 'dat-exact' | 'substep' } = {
          dat: true,
          selfContact: true,
          queryRadius: 0.015,
        },
        warmupSteps = 10,
        benchSteps = 60,
      ) {
        const w = await Nedo.createWorld({
          precision,
          fixedDt: 1 / 300,
          solverIterations: iters,
          contact: contactOpts,
        });
        const elements = setup(w);
        w.step(warmupSteps);
        await w.device!.queue.onSubmittedWorkDone();

        const t0 = performance.now();
        // Submit in 60Hz batches of 5 substeps (matching real 60 FPS game loop at 300 Hz physics)
        for (let f = 0; f < benchSteps / 5; f++) {
          w.step(5);
        }
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;

        const diag = await w.readDiagnostics();
        const msPerSubstep = totalMs / benchSteps;
        const simSec = benchSteps / 300;
        const realTimeFactor = simSec / (totalMs / 1000);
        // Effective FPS = 60 * realTimeFactor (frames per second at 5 substeps/frame)
        const effectiveFps60Hz = 1000 / (msPerSubstep * 5);

        rows.push({
          scene,
          precision,
          verts: diag.vertexCount,
          elements,
          dt: '1/300 s',
          iters,
          dat: true,
          substepsRun: benchSteps,
          totalMs: Number(totalMs.toFixed(2)),
          msPerSubstep: Number(msPerSubstep.toFixed(3)),
          effectiveFps60Hz: Number(effectiveFps60Hz.toFixed(1)),
          realTimeFactor: Number(realTimeFactor.toFixed(2)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
        });
        w.dispose();
      }

      const precs: ('fp32' | 'f16')[] = caps.shaderF16 ? ['fp32', 'f16'] : ['fp32'];

      for (const prec of precs) {
        // 1a. Squishy ball (~1,331 verts, 6,000 tets — dat-exact + selfContact, adaptive 2048-cell scan)
        await benchWorkload('Squishy Ball (tets, dat-exact)', prec, 5, (w) => {
          const s = Nedo.createTetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] });
          w.addSoftBody({ positions: s.positions, tetrahedra: s.tetrahedra, material: Nedo.SoftBodyPresets.rubber });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${s.tetCount} tets`;
        });

        // 1b. Squishy ball (substep refresh mode + selfContact)
        await benchWorkload(
          'Squishy Ball (tets, substep)',
          prec,
          5,
          (w) => {
            const s = Nedo.createTetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] });
            w.addSoftBody({ positions: s.positions, tetrahedra: s.tetrahedra, material: Nedo.SoftBodyPresets.rubber });
            w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
            return `${s.tetCount} tets`;
          },
          { dat: true, selfContact: true, queryRadius: 0.015, refreshMode: 'substep' },
        );

        // 1c. Squishy ball (no self-contact, analytic collider + Tet-DAT)
        await benchWorkload(
          'Squishy Ball (tets, no-self)',
          prec,
          5,
          (w) => {
            const s = Nedo.createTetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] });
            w.addSoftBody({
              positions: s.positions,
              tetrahedra: s.tetrahedra,
              material: Nedo.SoftBodyPresets.rubber,
              selfContact: false,
            });
            w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
            return `${s.tetCount} tets`;
          },
          { dat: true, selfContact: true, queryRadius: 0.015 },
        );

        // 2. 3-Layer Cloth Sphere (3 x 31x31 = 2,883 verts, 5,400 tris — exact official demo resolution!)
        await benchWorkload('3-Layer Cloth Sphere', prec, 5, (w) => {
          let totalTris = 0;
          for (let l = 0; l < 3; l++) {
            const g = Nedo.createClothGrid({
              width: 1.1,
              height: 1.1,
              segmentsX: 30,
              segmentsY: 30,
              center: [0, 0.5 + l * 0.008, 0],
            });
            w.addCloth({ positions: g.positions, triangles: g.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 0 });
            totalTris += g.triangleCount;
          }
          w.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.2 });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${totalTris} tris`;
        });

        // 3. High-res Cloth (10,201 verts, 20,000 tris)
        await benchWorkload('High-Res Cloth (10K)', prec, 5, (w) => {
          const g = Nedo.createClothGrid({ width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] });
          w.addCloth({
            positions: g.positions,
            triangles: g.triangles,
            material: Nedo.ClothPresets.cotton,
            pinnedVertices: [0, 100],
          });
          w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          return `${g.triangleCount} tris`;
        });
      }

      // 4. WebGL Async Readback ring latency benchmark (2,883 verts)
      const wGl = await Nedo.createWorld({ precision: 'fp32', solverIterations: 5 });
      const gGl = Nedo.createClothGrid({ width: 1.0, height: 1.0, segmentsX: 52, segmentsY: 52, center: [0, 0.5, 0] });
      const bGl = wGl.addCloth({ positions: gGl.positions, triangles: gGl.triangles, pinnedVertices: [0, 52] });
      const ring = NedoWebGL.createWebGLReadbackBridge({ world: wGl, body: bGl, includeNormals: true });
      const dstPos = new Float32Array(gGl.vertexCount * 3);
      const dstNorm = new Float32Array(gGl.vertexCount * 3);

      let completedSnapshots = 0;
      const tGl0 = performance.now();
      for (let f = 0; f < 30; f++) {
        wGl.step(5);
        ring.scheduleReadback();
        if (ring.consumeLatest(dstPos, dstNorm)) completedSnapshots++;
        await new Promise((r) => setTimeout(r, 8));
      }
      const glTotalMs = performance.now() - tGl0;
      const ringStats = ring.getStats();
      ring.dispose();
      wGl.dispose();

      // 5. Interactive Edit Overhead Benchmark (10,201 verts: move 1 pin + apply force to 1 vertex every frame)
      const wEdit = await Nedo.createWorld({ precision: 'fp32', solverIterations: 5, contact: { dat: true, selfContact: false } });
      const gEdit = Nedo.createClothGrid({ width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] });
      const bEdit = wEdit.addCloth({
        positions: gEdit.positions,
        triangles: gEdit.triangles,
        material: Nedo.ClothPresets.cotton,
        pinnedVertices: [0, 100],
      });
      wEdit.step(5);
      await wEdit.device!.queue.onSubmittedWorkDone();

      const editEncodeTimes: number[] = [];
      const editT0 = performance.now();
      for (let f = 0; f < 30; f++) {
        const te0 = performance.now();
        bEdit.pinVertex(0, [-0.6 + 0.002 * Math.sin(f * 0.2), 0.7, -0.6]);
        bEdit.applyForce([0.05, 0, 0], 5050);
        wEdit.step(5);
        editEncodeTimes.push(performance.now() - te0);
      }
      await wEdit.device!.queue.onSubmittedWorkDone();
      const editTotalMs = performance.now() - editT0;
      editEncodeTimes.sort((a, b) => a - b);
      const editEncodeP50 = editEncodeTimes[Math.floor(editEncodeTimes.length * 0.5)];
      const editEncodeP95 = editEncodeTimes[Math.floor(editEncodeTimes.length * 0.95)];
      wEdit.dispose();

      // 5b. Cold vs Cached createWorld() init benchmark + 72K-vertex cofactor vs recompute GPU skinning benchmark
      const { THREE, THREE_GPU, NedoThree } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const sharedDev = NedoThree.getWebGPUDevice(renderer)!;

      const tInitCold0 = performance.now();
      const wCold = await Nedo.createWorld({ device: sharedDev, precision: precs[precs.length - 1] });
      const coldInitMs = performance.now() - tInitCold0;
      const tWarm0 = performance.now();
      await wCold.warmPipelines(['tet', 'skinning', 'telemetry']);
      const warmExtraMs = performance.now() - tWarm0;
      wCold.dispose();

      const tInitCached0 = performance.now();
      const wCached = await Nedo.createWorld({
        device: sharedDev,
        precision: precs[precs.length - 1],
        contact: { dat: true, selfContact: false },
      });
      const cachedInitMs = performance.now() - tInitCached0;

      // 72K visual vertex barycentric skinning benchmark (recompute vs cofactor)
      const cage = Nedo.createTetSphere({ radius: 0.15, resolution: 8, center: [0, 0.25, 0] });
      const skinBody = wCached.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        material: Nedo.SoftBodyPresets.jelly,
      });
      wCached.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
      // IcosahedronGeometry(0.14, 34) => ~23,122 indexed verts or SphereGeometry(0.14, 268, 268) => ~72,361 verts
      const hiGeomRecomp = new THREE.SphereGeometry(0.14, 268, 268);
      hiGeomRecomp.translate(0, 0.25, 0);
      const hiPos = new Float32Array(hiGeomRecomp.getAttribute('position').array);
      const hiEmb = Nedo.computeBarycentricEmbedding(hiPos, cage.positions, cage.tetrahedra);
      const hiMeshRecomp = new THREE.Mesh(hiGeomRecomp, new THREE.MeshStandardMaterial());
      const hiGeomCof = hiGeomRecomp.clone();
      const hiMeshCof = new THREE.Mesh(hiGeomCof, new THREE.MeshStandardMaterial());
      const sceneSkin = new THREE.Scene();
      sceneSkin.add(hiMeshRecomp, hiMeshCof);
      const camSkin = new THREE.PerspectiveCamera(45, 1, 0.01, 20);
      camSkin.position.set(0, 0.25, 1);
      renderer.render(sceneSkin, camSkin);

      const bRecomp = NedoThree.createThreeBinding({
        renderer, world: wCached, body: skinBody, mesh: hiMeshRecomp, embedding: hiEmb, normalMode: 'recompute',
      });
      const bCof = NedoThree.createThreeBinding({
        renderer, world: wCached, body: skinBody, mesh: hiMeshCof, embedding: hiEmb, normalMode: 'cofactor',
      });
      // Prime & step once
      wCached.step(2);
      bRecomp.update();
      bCof.update();
      await sharedDev.queue.onSubmittedWorkDone();

      const SKIN_FRAMES = 60;
      const tSkinR0 = performance.now();
      for (let f = 0; f < SKIN_FRAMES; f++) bRecomp.update();
      await sharedDev.queue.onSubmittedWorkDone();
      const skinRecompMs = (performance.now() - tSkinR0) / SKIN_FRAMES;

      const tSkinC0 = performance.now();
      for (let f = 0; f < SKIN_FRAMES; f++) bCof.update();
      await sharedDev.queue.onSubmittedWorkDone();
      const skinCofactorMs = (performance.now() - tSkinC0) / SKIN_FRAMES;

      bRecomp.dispose();
      bCof.dispose();
      wCached.dispose();
      renderer.dispose();

      // 6. Optional GPU Stage Breakdown (uses timestamp-query in an isolated pass; never perturbs uninstrumented rows)
      const stageBreakdown: Array<{
        scene: string;
        precision: string;
        sumGpuMsPerSubstep: number;
        stagesMs: {
          nnUpdate: number;
          nnEncode: number;
          nnOther: number;
          elasticity: number;
          collisionAndDat: number;
          other: number;
        };
      }> = [];

      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter?.features.has('timestamp-query')) {
        const reqFeatures: GPUFeatureName[] = ['timestamp-query'];
        if (adapter.features.has('shader-f16')) reqFeatures.push('shader-f16');
        const tsDevice = await adapter.requestDevice({ requiredFeatures: reqFeatures });
        const MAX_Q = 2048;
        const querySet = tsDevice.createQuerySet({ type: 'timestamp', count: MAX_Q });
        const resolveBuf = tsDevice.createBuffer({
          size: MAX_Q * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        const readBuf = tsDevice.createBuffer({
          size: MAX_Q * 8,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });

        const classifyStage = (label: string): keyof (typeof stageBreakdown)[number]['stagesMs'] => {
          if (label.startsWith('nnUpdate')) return 'nnUpdate';
          if (label.startsWith('nnEncode')) return 'nnEncode';
          if (label.startsWith('nn')) return 'nnOther';
          if (label.startsWith('energyCloth') || label.startsWith('energyTet') || label.startsWith('energyVertex') || label.startsWith('gather_')) {
            return 'elasticity';
          }
          if (
            label.startsWith('spatialHash') ||
            label.startsWith('hash_') ||
            label.startsWith('scan_') ||
            label.startsWith('dat') ||
            label.startsWith('energyContact') ||
            label.startsWith('cond_') ||
            label.startsWith('indirect')
          ) {
            return 'collisionAndDat';
          }
          return 'other';
        };

        async function profileStages(
          scene: string,
          precision: 'fp32' | 'f16',
          setup: (w: ReturnType<typeof Nedo.createWorld> extends Promise<infer W> ? W : never) => void,
        ) {
          const wTs = await Nedo.createWorld({
            device: tsDevice,
            precision,
            fixedDt: 1 / 300,
            solverIterations: 5,
            contact: { dat: true, selfContact: true, queryRadius: 0.015 },
          });
          setup(wTs);
          // Warm into active contact/motion regime (steps 50..60)
          wTs.step(50);
          await tsDevice.queue.onSubmittedWorkDone();

          const origBegin = GPUCommandEncoder.prototype.beginComputePass;
          let qCursor = 0;
          const recorded: Array<{ bucket: keyof (typeof stageBreakdown)[number]['stagesMs']; q0: number; q1: number }> = [];
          const totalsNs = { nnUpdate: 0, nnEncode: 0, nnOther: 0, elasticity: 0, collisionAndDat: 0, other: 0 };

          GPUCommandEncoder.prototype.beginComputePass = function (this: GPUCommandEncoder) {
            const encoder = this;
            let curPipe: GPUComputePipeline | null = null;
            const curBgs: Array<GPUBindGroup | undefined> = [];
            return {
              setPipeline(p: GPUComputePipeline) {
                curPipe = p;
              },
              setBindGroup(idx: number, bg: GPUBindGroup | null) {
                curBgs[idx] = bg ?? undefined;
              },
              dispatchWorkgroups(x: number, y?: number, z?: number) {
                const label = curPipe?.label ?? 'unknown';
                let tw: GPUComputePassTimestampWrites | undefined;
                if (qCursor + 1 < MAX_Q) {
                  const q0 = qCursor;
                  const q1 = qCursor + 1;
                  qCursor += 2;
                  tw = { querySet, beginningOfPassWriteIndex: q0, endOfPassWriteIndex: q1 };
                  recorded.push({ bucket: classifyStage(label), q0, q1 });
                }
                const p = origBegin.call(encoder, { label, timestampWrites: tw });
                if (curPipe) p.setPipeline(curPipe);
                for (let i = 0; i < curBgs.length; i++) if (curBgs[i]) p.setBindGroup(i, curBgs[i]!);
                p.dispatchWorkgroups(x, y, z);
                p.end();
              },
              dispatchWorkgroupsIndirect(buf: GPUBuffer, off: number) {
                const label = curPipe?.label ?? 'unknown';
                let tw: GPUComputePassTimestampWrites | undefined;
                if (qCursor + 1 < MAX_Q) {
                  const q0 = qCursor;
                  const q1 = qCursor + 1;
                  qCursor += 2;
                  tw = { querySet, beginningOfPassWriteIndex: q0, endOfPassWriteIndex: q1 };
                  recorded.push({ bucket: classifyStage(label), q0, q1 });
                }
                const p = origBegin.call(encoder, { label, timestampWrites: tw });
                if (curPipe) p.setPipeline(curPipe);
                for (let i = 0; i < curBgs.length; i++) if (curBgs[i]) p.setBindGroup(i, curBgs[i]!);
                p.dispatchWorkgroupsIndirect(buf, off);
                p.end();
              },
              end() {},
            } as unknown as GPUComputePassEncoder;
          };

          const PROFILE_SUBSTEPS = 10;
          try {
            for (let s = 0; s < PROFILE_SUBSTEPS; s++) {
              qCursor = 0;
              recorded.length = 0;
              const enc = tsDevice.createCommandEncoder();
              wTs.encodeStep(enc, 1);
              if (qCursor > 0) {
                enc.resolveQuerySet(querySet, 0, qCursor, resolveBuf, 0);
                enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, qCursor * 8);
              }
              tsDevice.queue.submit([enc.finish()]);
              await tsDevice.queue.onSubmittedWorkDone();
              if (qCursor > 0) {
                await readBuf.mapAsync(GPUMapMode.READ, 0, qCursor * 8);
                const ts = new BigInt64Array(readBuf.getMappedRange(0, qCursor * 8));
                for (const rec of recorded) {
                  const dt = Number(ts[rec.q1] - ts[rec.q0]);
                  if (dt >= 0) totalsNs[rec.bucket] += dt;
                }
                readBuf.unmap();
              }
            }
          } finally {
            GPUCommandEncoder.prototype.beginComputePass = origBegin;
            wTs.dispose();
          }

          const toMs = (ns: number) => Number((ns / 1e6 / PROFILE_SUBSTEPS).toFixed(3));
          const stagesMs = {
            nnUpdate: toMs(totalsNs.nnUpdate),
            nnEncode: toMs(totalsNs.nnEncode),
            nnOther: toMs(totalsNs.nnOther),
            elasticity: toMs(totalsNs.elasticity),
            collisionAndDat: toMs(totalsNs.collisionAndDat),
            other: toMs(totalsNs.other),
          };
          const sumGpuMsPerSubstep = Number(
            (
              stagesMs.nnUpdate +
              stagesMs.nnEncode +
              stagesMs.nnOther +
              stagesMs.elasticity +
              stagesMs.collisionAndDat +
              stagesMs.other
            ).toFixed(3),
          );
          stageBreakdown.push({ scene, precision, sumGpuMsPerSubstep, stagesMs });
        }

        for (const prec of precs) {
          await profileStages('3-Layer Cloth Sphere (step 50..60)', prec, (w) => {
            for (let l = 0; l < 3; l++) {
              const g = Nedo.createClothGrid({
                width: 1.1,
                height: 1.1,
                segmentsX: 30,
                segmentsY: 30,
                center: [0, 0.5 + l * 0.008, 0],
              });
              w.addCloth({ positions: g.positions, triangles: g.triangles, material: Nedo.ClothPresets.cotton, solverGroup: 0 });
            }
            w.addCollider({ type: 'sphere', center: [0, 0.2, 0], radius: 0.2 });
            w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          });

          await profileStages('High-Res Cloth 10K (step 50..60)', prec, (w) => {
            const g = Nedo.createClothGrid({ width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] });
            w.addCloth({
              positions: g.positions,
              triangles: g.triangles,
              material: Nedo.ClothPresets.cotton,
              pinnedVertices: [0, 100],
            });
            w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
          });
        }

        querySet.destroy();
        resolveBuf.destroy();
        readBuf.destroy();
        tsDevice.destroy();
      }

      return {
        userAgent: navigator.userAgent,
        adapter: caps.adapterInfo ?? {},
        shaderF16: caps.shaderF16,
        rows,
        stageBreakdown,
        webglRing: {
          verts: gGl.vertexCount,
          frames: 30,
          completedSnapshots,
          submittedSeqId: ringStats.submittedSeqId,
          completedSeqId: ringStats.completedSeqId,
          avgLoopMs: Number((glTotalMs / 30).toFixed(2)),
        },
        interactiveEdit10k: {
          verts: gEdit.vertexCount,
          frames: 30,
          substepsPerFrame: 5,
          cpuEncodeP50Ms: Number(editEncodeP50.toFixed(3)),
          cpuEncodeP95Ms: Number(editEncodeP95.toFixed(3)),
          avgFrameGpuMs: Number((editTotalMs / 30).toFixed(2)),
        },
        initAndSkinning: {
          coldInitCoreMs: Number(coldInitMs.toFixed(2)),
          warmExtraGroupsMs: Number(warmExtraMs.toFixed(2)),
          cachedInitMs: Number(cachedInitMs.toFixed(2)),
          visualVerts: hiGeomRecomp.getAttribute('position').count,
          skinRecomputeMsPerFrame: Number(skinRecompMs.toFixed(3)),
          skinCofactorMsPerFrame: Number(skinCofactorMs.toFixed(3)),
        },
      };
    });

    console.log('\n=== NEDO-WEB-SIM REAL HARDWARE BENCHMARKS ===');
    console.log(JSON.stringify(report, null, 2));
    expect(report.rows.length).toBeGreaterThan(0);
    for (const r of report.rows) {
      expect(r.invertedTets).toBe(0);
      expect(r.msPerSubstep).toBeGreaterThan(0);
    }
    expect(report.webglRing.completedSeqId).toBeGreaterThan(0);
  });

  test('benchmarks full rendered showcases (Atelier Nocturne & Gelée) end-to-end on real WebGPU', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });

    // ── 1. Atelier Nocturne (cloth + 41 kinematic colliders + wind + PBR Three.js WebGPURenderer) ──
    const atelierErrors: string[] = [];
    const onErrA = (e: Error) => atelierErrors.push(e.message);
    page.on('pageerror', onErrA);
    await page.goto('/examples/atelier/?wind=50&turn=50');
    await page.waitForFunction(() => Boolean((window as unknown as { __atelier?: unknown }).__atelier));
    await page.waitForTimeout(1800);

    const atelier = await page.evaluate(async () => {
      const a = (window as unknown as {
        __atelier: {
          world: {
            device: GPUDevice | null;
            step: (n: number) => void;
            getStats: () => { vertexCount: number; triangleCount: number; precision: string };
            readDiagnostics: () => Promise<{ activeVtPairs: number; activeEePairs: number; nanDetected: boolean }>;
            _gpuBackend?: { uploadArenaSize?: number };
          };
        };
      }).__atelier;
      const w = a.world;
      const dev = w.device!;

      // Live rendered rAF frame pacing over 2 seconds
      const dts: number[] = [];
      let prev = performance.now();
      const tEnd = prev + 2000;
      await new Promise<void>((resolve) => {
        const tick = (now: number) => {
          dts.push(now - prev);
          prev = now;
          if (now < tEnd) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
      dts.sort((x, y) => x - y);
      const sum = dts.reduce((acc, x) => acc + x, 0);

      // Pause showcase physics and measure pure physics throughput on the real Atelier rig (60 substeps)
      (document.getElementById('pause') as HTMLButtonElement).click();
      await dev.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let f = 0; f < 12; f++) w.step(5);
      await dev.queue.onSubmittedWorkDone();
      const totalMs = performance.now() - t0;
      const msPerSubstep = totalMs / 60;

      const diag = await w.readDiagnostics();
      const st = w.getStats();
      return {
        showcase: 'Atelier Nocturne (wind=50, turn=50)',
        precision: st.precision,
        verts: st.vertexCount,
        tris: st.triangleCount,
        renderedAvgFps: Number((1000 / (sum / dts.length)).toFixed(1)),
        renderedP50Ms: Number(dts[Math.floor(dts.length * 0.5)].toFixed(2)),
        renderedP95Ms: Number(dts[Math.floor(dts.length * 0.95)].toFixed(2)),
        physicsMsPerSubstep: Number(msPerSubstep.toFixed(3)),
        physicsEffFps60Hz: Number((1000 / (msPerSubstep * 5)).toFixed(1)),
        physicsRealTimeFactor: Number(((60 / 300) / (totalMs / 1000)).toFixed(2)),
        activeVt: diag.activeVtPairs,
        activeEe: diag.activeEePairs,
        nanDetected: diag.nanDetected,
        uploadArenaKB: Math.round(((w._gpuBackend?.uploadArenaSize ?? 0)) / 1024),
      };
    });
    page.off('pageerror', onErrA);

    // ── 2. Gelée (4 volumetric tet desserts + ~60K skinned visual verts + PBR transmission/clearcoat) ──
    const geleeErrors: string[] = [];
    const onErrG = (e: Error) => geleeErrors.push(e.message);
    page.on('pageerror', onErrG);
    await page.goto('/examples/gelee/');
    await page.waitForFunction(() => Boolean((window as unknown as { __gelee?: { ready?: boolean } }).__gelee?.ready));
    await page.waitForTimeout(1500);

    const gelee = await page.evaluate(async () => {
      const g = (window as unknown as {
        __gelee: {
          world: {
            device: GPUDevice | null;
            step: (n: number) => void;
            wakeAll: () => void;
            getStats: () => { vertexCount: number; tetCount: number; precision: string };
            _gpuBackend?: { uploadArenaSize?: number };
          };
          bindingModes: string[];
          jolt: () => void;
          setPaused: (p: boolean) => void;
          telemetry: () => { skinVerts: number };
          diagnostics: () => Promise<{ activeVtPairs: number; activeEePairs: number; invertedTetCount: number; nanDetected: boolean }>;
        };
      }).__gelee;
      const w = g.world;
      const dev = w.device!;

      // Trigger jolt so all 4 desserts are actively wobbling during the 2-second rendered sample
      g.jolt();
      const dts: number[] = [];
      let prev = performance.now();
      const tEnd = prev + 2000;
      await new Promise<void>((resolve) => {
        const tick = (now: number) => {
          dts.push(now - prev);
          prev = now;
          if (now < tEnd) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
      dts.sort((x, y) => x - y);
      const sum = dts.reduce((acc, x) => acc + x, 0);

      // Pause showcase physics, wake all bodies, and measure pure physics throughput on the 4-dessert rig (60 substeps)
      g.setPaused(true);
      w.wakeAll();
      await dev.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let f = 0; f < 12; f++) w.step(5);
      await dev.queue.onSubmittedWorkDone();
      const totalMs = performance.now() - t0;
      const msPerSubstep = totalMs / 60;

      const diag = await g.diagnostics();
      const st = w.getStats();
      return {
        showcase: 'Gelée (4 desserts, active jolt)',
        precision: st.precision,
        simVerts: st.vertexCount,
        tets: st.tetCount,
        visualSkinVerts: g.telemetry().skinVerts,
        bindings: g.bindingModes.length,
        renderedAvgFps: Number((1000 / (sum / dts.length)).toFixed(1)),
        renderedP50Ms: Number(dts[Math.floor(dts.length * 0.5)].toFixed(2)),
        renderedP95Ms: Number(dts[Math.floor(dts.length * 0.95)].toFixed(2)),
        physicsMsPerSubstep: Number(msPerSubstep.toFixed(3)),
        physicsEffFps60Hz: Number((1000 / (msPerSubstep * 5)).toFixed(1)),
        physicsRealTimeFactor: Number(((60 / 300) / (totalMs / 1000)).toFixed(2)),
        activeVt: diag.activeVtPairs,
        activeEe: diag.activeEePairs,
        invertedTets: diag.invertedTetCount,
        nanDetected: diag.nanDetected,
        uploadArenaKB: Math.round(((w._gpuBackend?.uploadArenaSize ?? 0)) / 1024),
      };
    });
    page.off('pageerror', onErrG);

    console.log('\n=== NEDO-WEB-SIM FULL RENDERED SHOWCASE BENCHMARKS ===');
    console.log(JSON.stringify({ atelier, gelee }, null, 2));

    expect(atelierErrors).toEqual([]);
    expect(geleeErrors).toEqual([]);
    expect(atelier.nanDetected).toBe(false);
    expect(atelier.uploadArenaKB).toBeLessThanOrEqual(1024);
    expect(gelee.nanDetected).toBe(false);
    expect(gelee.invertedTets).toBe(0);
    expect(gelee.bindings).toBe(4);
    expect(gelee.uploadArenaKB).toBeLessThanOrEqual(1024);
  });

  test('measures NeDORigid, articulation, rigid-rigid contact, and coupled rigid-soft throughput', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const rigidReport = await page.evaluate(async () => {
      const { Nedo } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      const rows: {
        scene: string;
        bodies: number;
        joints: number;
        verts: number;
        dt: string;
        iters: string;
        substepsRun: number;
        totalMs: number;
        msPerSubstep: number;
        effectiveFps60Hz: number;
        realTimeFactor: number;
        activeRigidContacts: number;
        rigidContactOverflow: number;
        invertedTets: number;
        nanDetected: boolean;
      }[] = [];

      const runRigidBench = async (
        scene: string,
        fixedDt: number,
        batchSize: number,
        defIters: number,
        rigIters: number,
        setup: (w: Awaited<ReturnType<typeof Nedo.createWorld>>) => void,
        warmupSteps = 20,
        benchSteps = 120,
      ) => {
        const w = await Nedo.createWorld({
          gravity: [0, -9.81, 0],
          fixedDt,
          solverIterations: defIters,
          contact: { dat: true, selfContact: false, bodyContactRadius: 0.004, bodyContactStiffness: 1e4 },
          rigid: { iterations: rigIters, contactStiffness: 2e4, contactDamping: 2.0, contactMargin: 0.005 },
        });
        setup(w);
        w.step(warmupSteps);
        await w.device!.queue.onSubmittedWorkDone();

        const t0 = performance.now();
        for (let s = 0; s < benchSteps; s += batchSize) {
          w.step(Math.min(batchSize, benchSteps - s));
        }
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;

        const diag = await w.readDiagnostics();
        const msPerSubstep = totalMs / benchSteps;
        const simSec = benchSteps * fixedDt;
        const realTimeFactor = simSec / (totalMs / 1000);
        const effectiveFps60Hz = 1000 / (msPerSubstep * batchSize);

        rows.push({
          scene,
          bodies: diag.rigidBodyCount,
          joints: diag.jointCount,
          verts: diag.vertexCount,
          dt: `1/${Math.round(1 / fixedDt)} s`,
          iters: diag.vertexCount > 0 ? `${defIters}d / ${rigIters}r` : `${rigIters}r`,
          substepsRun: benchSteps,
          totalMs: Number(totalMs.toFixed(2)),
          msPerSubstep: Number(msPerSubstep.toFixed(3)),
          effectiveFps60Hz: Number(effectiveFps60Hz.toFixed(1)),
          realTimeFactor: Number(realTimeFactor.toFixed(2)),
          activeRigidContacts: diag.activeRigidContacts,
          rigidContactOverflow: diag.rigidContactOverflow,
          invertedTets: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
        });
        w.dispose();
      };

      // 1. 6-Link Revolute Articulated Chain (240 Hz, 4 substeps/frame)
      await runRigidBench('6-Link Revolute Chain', 1 / 240, 4, 5, 10, (w) => {
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const hx = 0.1;
        const hy = 0.025;
        let prev = null;
        for (let i = 0; i < 6; i++) {
          const link = w.addRigidBody({
            position: [hx + 2 * hx * i, 1.6, 0],
            shapes: [{ type: 'box', halfExtents: [hx, hy, hy] }],
          });
          w.addJoint({
            type: 'revolute',
            parent: prev,
            child: link,
            axis: i % 2 === 0 ? [0, 0, 1] : [0, 0.7071, 0.7071],
            parentAnchor: prev === null ? [0, 1.6, 0] : [hx, 0, 0],
            childAnchor: [-hx, 0, 0],
          });
          prev = link;
        }
      });

      // 2. Upstream 5-Box Stack (nedo_box_stack, 240 Hz, 4 substeps/frame)
      await runRigidBench('5-Box Stack (NeDORigid)', 1 / 240, 4, 5, 10, (w) => {
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7 });
        const hy = 0.14;
        for (let i = 0; i < 5; i++) {
          const ox = i % 2 === 0 ? 0.015 : -0.015;
          const oz = i % 3 === 0 ? -0.01 : 0.01;
          w.addRigidBody({
            position: [ox, hy + i * (2 * hy + 0.008), oz],
            density: 400,
            shapes: [{ type: 'box', halfExtents: [0.22, hy, 0.22], friction: 0.7 }],
          });
        }
      });

      // 3. 20-Box Dense Pile (4 x 5 grid, 240 Hz, 4 substeps/frame)
      await runRigidBench('20-Box Pile (NeDORigid)', 1 / 240, 4, 5, 10, (w) => {
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.65 });
        for (let layer = 0; layer < 5; layer++) {
          for (let col = 0; col < 4; col++) {
            const x = (col - 1.5) * 0.23 + (layer % 2 === 0 ? 0.01 : -0.01);
            const y = 0.09 + layer * 0.185;
            const z = ((col + layer) % 2 === 0 ? 1 : -1) * 0.02;
            w.addRigidBody({
              position: [x, y, z],
              density: 500,
              shapes: [{ type: 'box', halfExtents: [0.1, 0.09, 0.1], friction: 0.65 }],
            });
          }
        }
      });

      // 4. Coupled Articulated Gripper + Soft Tet Cube (300 Hz, 5 substeps/frame)
      await runRigidBench('Coupled Gripper + Soft Cube', 1 / 300, 5, 8, 10, (w) => {
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
        const cubeMesh = Nedo.createTetBox({ size: [0.1, 0.1, 0.1], cells: [4, 4, 4], center: [0, 0.054, 0] });
        w.addSoftBody({
          positions: cubeMesh.positions,
          tetrahedra: cubeMesh.tetrahedra,
          material: { density: 300, youngModulus: 1.5e5, poissonRatio: 0.3, friction: 1.0, lameShift: false },
        });
        const palm = w.addRigidBody({
          position: [0, 0.18, 0],
          shapes: [{ type: 'box', halfExtents: [0.13, 0.015, 0.03], friction: 0.6 }],
        });
        w.addJoint({
          type: 'prismatic',
          parent: null,
          child: palm,
          axis: [0, 1, 0],
          parentAnchor: [0, 0.18, 0],
          childAnchor: [0, 0, 0],
          driveStiffness: 4000,
          driveDamping: 40,
        });
        const lF = w.addRigidBody({
          position: [-0.062, 0.08, 0],
          shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }],
        });
        const rF = w.addRigidBody({
          position: [0.062, 0.08, 0],
          shapes: [{ type: 'box', halfExtents: [0.012, 0.085, 0.03], friction: 1.0 }],
        });
        w.addJoint({
          type: 'prismatic',
          parent: palm,
          child: lF,
          axis: [1, 0, 0],
          parentAnchor: [-0.062, -0.1, 0],
          childAnchor: [0, 0, 0],
          driveStiffness: 3000,
          driveDamping: 30,
        });
        w.addJoint({
          type: 'prismatic',
          parent: palm,
          child: rF,
          axis: [1, 0, 0],
          parentAnchor: [0.062, -0.1, 0],
          childAnchor: [0, 0, 0],
          driveStiffness: 3000,
          driveDamping: 30,
        });
      });

      return { adapter: caps.adapterInfo, rows };
    });

    console.log('\n=== NEDO-WEB-SIM NEDORIGID & COUPLED BENCHMARKS ===');
    console.log(JSON.stringify(rigidReport, null, 2));

    for (const r of rigidReport.rows) {
      expect(r.nanDetected, `${r.scene} nanDetected`).toBe(false);
      expect(r.rigidContactOverflow, `${r.scene} rigidContactOverflow`).toBe(0);
      expect(r.invertedTets, `${r.scene} invertedTets`).toBe(0);
      expect(r.msPerSubstep, `${r.scene} msPerSubstep`).toBeGreaterThan(0);
    }
  });

  test('measures realistic downstream multi-instance and render-contention workloads', async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));

    const report = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE, THREE_GPU } = window.__nedoHarness;
      const caps = await Nedo.probeCapabilities();
      const prec: 'fp32' | 'f16' = caps.shaderF16 ? 'f16' : 'fp32';

      interface DownstreamRow {
        scene: string;
        precision: string;
        bodies: number;
        colliders: number;
        verts: number;
        msPerSubstep: number;
        effectiveFps60Hz: number;
        activeVt: number;
        activeEe: number;
        invertedTets: number;
        nanDetected: boolean;
      }
      const rows: DownstreamRow[] = [];

      // 1. Crowded Level: 24 independent deformable bodies (12 soft bodies + 12 cloths, 24 solver groups)
      //    spread across a 24m x 24m level — all awake
      {
        const w = await Nedo.createWorld({
          precision: prec,
          fixedDt: 1 / 300,
          solverIterations: 5,
          contact: { dat: true, selfContact: true, refreshMode: 'substep', queryRadius: 0.015 },
        });
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        for (let i = 0; i < 12; i++) {
          const cx = ((i % 4) - 1.5) * 4.0;
          const cz = (Math.floor(i / 4) - 1) * 4.0;
          const box = Nedo.createTetBox({ size: [0.18, 0.18, 0.18], cells: [3, 3, 3], center: [cx, 0.25, cz] });
          w.addSoftBody({
            positions: box.positions,
            tetrahedra: box.tetrahedra,
            selfContact: false,
            material: Nedo.SoftBodyPresets.jelly,
          });
        }
        for (let i = 0; i < 12; i++) {
          const cx = ((i % 4) - 1.5) * 4.0 + 2.0;
          const cz = (Math.floor(i / 4) - 1) * 4.0 + 2.0;
          const g = Nedo.createClothGrid({ width: 0.5, height: 0.5, segmentsX: 12, segmentsY: 12, center: [cx, 0.8, cz] });
          w.addCloth({
            positions: g.positions,
            triangles: g.triangles,
            pinnedVertices: [0, 12],
            selfContact: false,
            material: Nedo.ClothPresets.cotton,
          });
        }
        w.step(10);
        await w.device!.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        for (let f = 0; f < 10; f++) w.step(5);
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;
        const diag = await w.readDiagnostics();
        rows.push({
          scene: 'Crowded Level (24 bodies, 24 groups, all awake)',
          precision: prec,
          bodies: diag.bodyCount,
          colliders: diag.colliderCount,
          verts: diag.vertexCount,
          msPerSubstep: Number((totalMs / 50).toFixed(3)),
          effectiveFps60Hz: Number((1000 / ((totalMs / 50) * 5)).toFixed(1)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
        });
        w.dispose();
      }

      // 2. Crowded Level with Mixed Sleep: 24 bodies where 20 are settled/idle & 4 are actively disturbed
      {
        const w = await Nedo.createWorld({
          precision: prec,
          fixedDt: 1 / 300,
          solverIterations: 5,
          contact: { dat: true, selfContact: true, refreshMode: 'substep', queryRadius: 0.015 },
          sleeping: { enabled: true, speedThreshold: 0.05, quietTime: 0.08 },
        });
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const bodies = [];
        for (let i = 0; i < 12; i++) {
          const cx = ((i % 4) - 1.5) * 4.0;
          const cz = (Math.floor(i / 4) - 1) * 4.0;
          // Rest on floor so idle bodies quickly sleep
          const box = Nedo.createTetBox({ size: [0.18, 0.18, 0.18], cells: [3, 3, 3], center: [cx, 0.092, cz] });
          bodies.push(
            w.addSoftBody({
              positions: box.positions,
              tetrahedra: box.tetrahedra,
              selfContact: false,
              material: { ...Nedo.SoftBodyPresets.firmGel, dampingRate: 3.0, strainDamping: 0.005 },
            }),
          );
        }
        for (let i = 0; i < 12; i++) {
          const cx = ((i % 4) - 1.5) * 4.0 + 2.0;
          const cz = (Math.floor(i / 4) - 1) * 4.0 + 2.0;
          const g = Nedo.createClothGrid({ width: 0.5, height: 0.5, segmentsX: 12, segmentsY: 12, center: [cx, 0.005, cz] });
          bodies.push(
            w.addCloth({
              positions: g.positions,
              triangles: g.triangles,
              selfContact: false,
              material: { ...Nedo.ClothPresets.cotton, dampingRate: 3.0 },
            }),
          );
        }
        // Let the 20 settled bodies fall asleep while keeping 4 awake via impulse
        for (let k = 0; k < 15; k++) {
          bodies[0].applyImpulse([0.05, 0.08, 0]);
          bodies[1].applyImpulse([-0.05, 0.08, 0]);
          bodies[12].applyImpulse([0.02, 0.04, 0]);
          bodies[13].applyImpulse([-0.02, 0.04, 0]);
          w.step(10);
          await w.device!.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 5));
        }

        const t0 = performance.now();
        for (let f = 0; f < 10; f++) {
          bodies[0].applyImpulse([0.02, 0.03, 0]);
          bodies[1].applyImpulse([-0.02, 0.03, 0]);
          bodies[12].applyImpulse([0.01, 0.02, 0]);
          bodies[13].applyImpulse([-0.01, 0.02, 0]);
          w.step(5);
        }
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;
        const diag = await w.readDiagnostics();
        rows.push({
          scene: 'Crowded Level (24 bodies: 4 active + 20 sleeping)',
          precision: prec,
          bodies: diag.bodyCount,
          colliders: diag.colliderCount,
          verts: diag.vertexCount,
          msPerSubstep: Number((totalMs / 50).toFixed(3)),
          effectiveFps60Hz: Number((1000 / ((totalMs / 50) * 5)).toFixed(1)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
        });
        w.dispose();
      }

      // 3. Multi-Character Cloth: 8 characters x 12 limb capsule colliders (96 capsules + floor) + 8 capes
      {
        const w = await Nedo.createWorld({
          precision: prec,
          fixedDt: 1 / 300,
          solverIterations: 5,
          contact: { dat: true, selfContact: true, refreshMode: 'substep', queryRadius: 0.015 },
        });
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        for (let c = 0; c < 8; c++) {
          const cx = ((c % 4) - 1.5) * 3.5;
          const cz = (Math.floor(c / 4) - 0.5) * 3.5;
          // 12 character body/limb capsules around (cx, cz)
          for (let l = 0; l < 12; l++) {
            const ox = ((l % 3) - 1) * 0.14;
            const oy = 0.25 + Math.floor(l / 3) * 0.32;
            const oz = (l % 2) * 0.06;
            w.addCollider({
              type: 'capsule',
              a: [cx + ox, oy, cz + oz],
              b: [cx + ox, oy + 0.22, cz + oz],
              radius: 0.07,
            });
          }
          // Cape behind character (~441 verts each => 3,528 total verts)
          const cape = Nedo.createClothGrid({
            width: 0.6,
            height: 0.8,
            segmentsX: 20,
            segmentsY: 20,
            center: [cx, 1.1, cz - 0.22],
          });
          const pinned: number[] = [];
          for (let ix = 0; ix <= 20; ix++) pinned.push(ix);
          w.addCloth({
            positions: cape.positions,
            triangles: cape.triangles,
            pinnedVertices: pinned,
            material: Nedo.ClothPresets.cotton,
          });
        }
        w.step(10);
        await w.device!.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        for (let f = 0; f < 10; f++) w.step(5);
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;
        const diag = await w.readDiagnostics();
        rows.push({
          scene: 'Multi-Character Cloth (8 capes, 97 colliders)',
          precision: prec,
          bodies: diag.bodyCount,
          colliders: diag.colliderCount,
          verts: diag.vertexCount,
          msPerSubstep: Number((totalMs / 50).toFixed(3)),
          effectiveFps60Hz: Number((1000 / ((totalMs / 50) * 5)).toFixed(1)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
        });
        w.dispose();
      }

      // 4. Mixed-Scale World: 1 large coarse curtain (0.25m tris) + 8 fine soft bodies (0.04m tets)
      {
        const w = await Nedo.createWorld({
          precision: prec,
          fixedDt: 1 / 300,
          solverIterations: 5,
          contact: { dat: true, selfContact: true, refreshMode: 'substep', queryRadius: 0.015 },
        });
        w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
        const curtain = Nedo.createClothGrid({
          width: 3.0,
          height: 2.5,
          segmentsX: 10,
          segmentsY: 10,
          center: [-4.0, 2.0, 0],
        });
        const topPins: number[] = [];
        for (let ix = 0; ix <= 10; ix++) topPins.push(ix);
        w.addCloth({
          positions: curtain.positions,
          triangles: curtain.triangles,
          pinnedVertices: topPins,
          material: Nedo.ClothPresets.canvas,
        });
        for (let i = 0; i < 8; i++) {
          const sx = (i % 4) * 0.6;
          const sz = Math.floor(i / 4) * 0.6;
          const s = Nedo.createTetBox({ size: [0.16, 0.16, 0.16], cells: [4, 4, 4], center: [sx, 0.25, sz] });
          w.addSoftBody({
            positions: s.positions,
            tetrahedra: s.tetrahedra,
            material: Nedo.SoftBodyPresets.jelly,
          });
        }
        w.step(10);
        await w.device!.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        for (let f = 0; f < 10; f++) w.step(5);
        await w.device!.queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;
        const diag = await w.readDiagnostics();
        rows.push({
          scene: 'Mixed-Scale World (1 coarse curtain + 8 fine soft bodies)',
          precision: prec,
          bodies: diag.bodyCount,
          colliders: diag.colliderCount,
          verts: diag.vertexCount,
          msPerSubstep: Number((totalMs / 50).toFixed(3)),
          effectiveFps60Hz: Number((1000 / ((totalMs / 50) * 5)).toFixed(1)),
          activeVt: diag.activeVtPairs,
          activeEe: diag.activeEePairs,
          invertedTets: diag.invertedTetCount,
          nanDetected: diag.nanDetected,
        });
        w.dispose();
      }

      // 5. Render + Sim Contention: 12 embedded soft bodies + 4 cloths on Three.js WebGPURenderer (PBR + shadows)
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      canvas.width = 1280;
      canvas.height = 800;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      renderer.setSize(1280, 800, false);
      renderer.shadowMap.enabled = true;
      await renderer.init();
      const dev = NedoThree.getWebGPUDevice(renderer)!;

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, 1280 / 800, 0.1, 100);
      camera.position.set(0, 2.5, 5.5);
      camera.lookAt(0, 0.5, 0);
      const dirLight = new THREE.DirectionalLight(0xffffff, 2.5);
      dirLight.position.set(4, 8, 4);
      dirLight.castShadow = true;
      scene.add(dirLight, new THREE.AmbientLight(0xffffff, 0.4));

      const wRen = await Nedo.createWorld({
        device: dev,
        precision: prec,
        fixedDt: 1 / 300,
        solverIterations: 5,
        contact: { dat: true, selfContact: true, refreshMode: 'substep', queryRadius: 0.015 },
      });
      await wRen.warmPipelines(['tet', 'cloth', 'selfContact', 'skinning']);
      wRen.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });

      const bindings: ReturnType<typeof NedoThree.createThreeBinding>[] = [];
      const softMat = new THREE.MeshStandardMaterial({ color: 0x34d399, roughness: 0.25 });
      const clothMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.6, side: THREE.DoubleSide });

      for (let i = 0; i < 12; i++) {
        const cx = ((i % 4) - 1.5) * 1.1;
        const cz = (Math.floor(i / 4) - 1) * 1.1;
        const cage = Nedo.createTetSphere({ radius: 0.14, resolution: 4, center: [cx, 0.35, cz] });
        const body = wRen.addSoftBody({
          positions: cage.positions,
          tetrahedra: cage.tetrahedra,
          selfContact: false,
          material: Nedo.SoftBodyPresets.jelly,
        });
        const visGeom = new THREE.SphereGeometry(0.135, 32, 24);
        visGeom.translate(cx, 0.35, cz);
        const emb = Nedo.computeBarycentricEmbedding(
          new Float32Array(visGeom.getAttribute('position').array),
          cage.positions,
          cage.tetrahedra,
        );
        const mesh = new THREE.Mesh(visGeom, softMat);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        scene.add(mesh);
        bindings.push(NedoThree.createThreeBinding({ renderer, world: wRen, body, mesh, embedding: emb, normalMode: 'cofactor' }));
      }
      for (let i = 0; i < 4; i++) {
        const cx = (i - 1.5) * 1.2;
        const g = Nedo.createClothGrid({ width: 0.55, height: 0.55, segmentsX: 16, segmentsY: 16, center: [cx, 0.9, -1.8] });
        const body = wRen.addCloth({
          positions: g.positions,
          triangles: g.triangles,
          pinnedVertices: [0, 16],
          material: Nedo.ClothPresets.cotton,
        });
        const mesh = new THREE.Mesh(NedoThree.createGeometryFromCloth(g.positions, g.triangles, g.uvs), clothMat);
        mesh.castShadow = true;
        scene.add(mesh);
        bindings.push(NedoThree.createThreeBinding({ renderer, world: wRen, body, mesh }));
      }

      const syncGroup = NedoThree.createThreeSyncGroup({
        renderer,
        world: wRen,
        bindings,
        autoUpdateBounds: true,
      });

      // Warmup 5 rendered frames
      for (let f = 0; f < 5; f++) {
        syncGroup.stepAndSync(5);
        renderer.render(scene, camera);
      }
      await dev.queue.onSubmittedWorkDone();

      const frameTimesUnbatched: number[] = [];
      for (let f = 0; f < 20; f++) {
        const tf0 = performance.now();
        wRen.step(5);
        for (const b of bindings) b.update();
        renderer.render(scene, camera);
        await dev.queue.onSubmittedWorkDone();
        frameTimesUnbatched.push(performance.now() - tf0);
      }
      frameTimesUnbatched.sort((a, b) => a - b);
      const unbatchedP50 = frameTimesUnbatched[Math.floor(frameTimesUnbatched.length * 0.5)];
      const unbatchedP95 = frameTimesUnbatched[Math.floor(frameTimesUnbatched.length * 0.95)];

      const frameTimes: number[] = [];
      for (let f = 0; f < 20; f++) {
        const tf0 = performance.now();
        syncGroup.stepAndSync(5);
        renderer.render(scene, camera);
        await dev.queue.onSubmittedWorkDone();
        frameTimes.push(performance.now() - tf0);
      }
      frameTimes.sort((a, b) => a - b);
      const renderP50 = frameTimes[Math.floor(frameTimes.length * 0.5)];
      const renderP95 = frameTimes[Math.floor(frameTimes.length * 0.95)];
      const renStats = wRen.getStats();

      syncGroup.dispose();
      for (const b of bindings) b.dispose();
      wRen.dispose();
      renderer.dispose();

      return {
        adapter: caps.adapterInfo,
        precision: prec,
        rows,
        renderContention: {
          bodies: renStats.bodyCount,
          simVerts: renStats.vertexCount,
          bindings: bindings.length,
          unbatchedP50Ms: Number(unbatchedP50.toFixed(2)),
          unbatchedP95Ms: Number(unbatchedP95.toFixed(2)),
          frameP50Ms: Number(renderP50.toFixed(2)),
          frameP95Ms: Number(renderP95.toFixed(2)),
        },
      };
    });

    console.log('\n=== NEDO-WEB-SIM REALISTIC DOWNSTREAM BENCHMARKS ===');
    console.log(JSON.stringify(report, null, 2));

    for (const r of report.rows) {
      expect(r.nanDetected, `${r.scene} nanDetected`).toBe(false);
      expect(r.invertedTets, `${r.scene} invertedTets`).toBe(0);
      expect(r.msPerSubstep, `${r.scene} msPerSubstep`).toBeGreaterThan(0);
    }
    expect(report.renderContention.frameP50Ms).toBeGreaterThan(0);
  });
});

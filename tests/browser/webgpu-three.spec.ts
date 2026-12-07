import { expect, test } from '@playwright/test';

test.describe('nedo-web-sim Three.js, WebGL & dynamic lifecycle integration', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/tests/browser/harness.html');
    await page.waitForFunction(() => Boolean(window.__nedoHarness?.ready));
  });

  test('verifies Three.js WebGPURenderer (webgpu-direct), Three.js WebGLRenderer (webgl-async-ring), and lifecycle', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { THREE, THREE_GPU, Nedo, NedoThree } = window.__nedoHarness;

      // 1. Three.js WebGPURenderer shared-device GPU-to-GPU binding
      const gpuCanvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const gpuRenderer = new THREE_GPU.WebGPURenderer({ canvas: gpuCanvas, antialias: false });
      await gpuRenderer.init();
      const sharedDev = NedoThree.getWebGPUDevice(gpuRenderer);

      const worldGpu = await Nedo.createWorld({ device: sharedDev, solverIterations: 3 });
      const clothData = Nedo.createClothGrid({ width: 0.6, height: 0.6, segmentsX: 6, segmentsY: 6, center: [0, 0.3, 0] });
      const clothBody = worldGpu.addCloth({
        positions: clothData.positions,
        triangles: clothData.triangles,
        pinnedVertices: [0, 6],
      });

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, 400 / 300, 0.1, 20);
      camera.position.set(0, 0.6, 1.5);
      camera.lookAt(0, 0.2, 0);
      scene.add(new THREE.DirectionalLight(0xffffff, 2));
      scene.add(new THREE.AmbientLight(0x8888aa, 1));

      const geom = NedoThree.createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
      const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ color: 0x44aaff, side: THREE.DoubleSide }));
      scene.add(mesh);

      const bindingGpu = NedoThree.createThreeBinding({
        renderer: gpuRenderer,
        world: worldGpu,
        body: clothBody,
        mesh,
      });

      // Render once to allocate Three.js attributes, then step + direct GPU sync
      gpuRenderer.render(scene, camera);
      worldGpu.advance(1 / 60);
      bindingGpu.update();
      gpuRenderer.render(scene, camera);
      await sharedDev!.queue.onSubmittedWorkDone();

      const gpuMode = bindingGpu.mode;
      bindingGpu.dispose();
      worldGpu.dispose();
      // Caller-owned device must remain alive after worldGpu.dispose()!
      const callerDeviceStillAlive = (() => {
        try {
          const b = sharedDev!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
          b.destroy();
          return true;
        } catch {
          return false;
        }
      })();
      gpuRenderer.dispose();

      // 2. Three.js WebGLRenderer with headless WebGPU + async staging ring
      const glCanvas = document.getElementById('canvas-webgl') as HTMLCanvasElement;
      const glRenderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: false });
      const worldGl = await Nedo.createWorld({ solverIterations: 3 });
      const glBody = worldGl.addCloth({
        positions: clothData.positions,
        triangles: clothData.triangles,
        pinnedVertices: [0, 6],
      });
      const glGeom = NedoThree.createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs);
      const glMesh = new THREE.Mesh(glGeom, new THREE.MeshStandardMaterial({ color: 0xff6644 }));
      const glScene = new THREE.Scene();
      glScene.add(glMesh);
      glScene.add(new THREE.DirectionalLight(0xffffff, 2));

      const bindingGl = NedoThree.createThreeBinding({
        renderer: glRenderer,
        world: worldGl,
        body: glBody,
        mesh: glMesh,
      });
      const glMode = bindingGl.mode;

      const initialY = (glGeom.getAttribute('position').array as Float32Array)[24 * 3 + 1];
      for (let f = 0; f < 8; f++) {
        worldGl.advance(1 / 60);
        bindingGl.update();
        glRenderer.render(glScene, camera);
        await new Promise((r) => setTimeout(r, 15));
      }
      bindingGl.update();
      const updatedY = (glGeom.getAttribute('position').array as Float32Array)[24 * 3 + 1];

      bindingGl.dispose();
      worldGl.dispose();
      glRenderer.dispose();

      return { gpuMode, callerDeviceStillAlive, glMode, glDropped: updatedY < initialY - 0.005 };
    });

    expect(res.gpuMode).toBe('webgpu-direct');
    expect(res.callerDeviceStillAlive).toBe(true);
    expect(res.glMode).toBe('webgl-async-ring');
    expect(res.glDropped).toBe(true);
  });

  test('verifies dynamic mutations, grab/stitch, kinematic box/capsule, encodeStep, and GPU barycentric skinning', async ({
    page,
  }) => {
    const res = await page.evaluate(async () => {
      const { Nedo, NedoThree, THREE, THREE_GPU } = window.__nedoHarness;
      const canvas = document.getElementById('canvas-webgpu') as HTMLCanvasElement;
      const renderer = new THREE_GPU.WebGPURenderer({ canvas, antialias: false });
      await renderer.init();
      const device = NedoThree.getWebGPUDevice(renderer)!;

      const world = await Nedo.createWorld({
        device,
        solverIterations: 4,
        contact: { dat: true, selfContact: false },
      });
      const gpuErrors: string[] = [];
      device.onuncapturederror = (e) => gpuErrors.push(e.error.message);

      // 1. Add cloth + grab + stitch + kinematic box & capsule colliders
      const cA = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [-0.2, 0.5, 0] });
      const cB = Nedo.createClothGrid({ width: 0.3, height: 0.3, segmentsX: 3, segmentsY: 3, center: [0.2, 0.5, 0] });
      const bodyA = world.addCloth({ positions: cA.positions, triangles: cA.triangles, pinnedVertices: [0] });
      const bodyB = world.addCloth({ positions: cB.positions, triangles: cB.triangles, pinnedVertices: [3] });

      const grab = bodyA.grab(15, [-0.2, 0.7, 0], 400);
      const stitch = world.addStitch({ bodyA, vertexA: 3, bodyB, edgeVertexB0: 0, edgeVertexB1: 4, ratio: 0.5, stiffness: 600 });
      const boxCol = world.addCollider({ type: 'box', center: [0, 0.1, 0], halfExtents: [0.4, 0.05, 0.4] });
      const capCol = world.addCollider({ type: 'capsule', a: [-0.3, 0.25, 0], b: [0.3, 0.25, 0], radius: 0.04 });

      // Explicit bare-WebGPU encodeStep()
      const enc = device.createCommandEncoder();
      world.encodeStep(enc, 5);
      device.queue.submit([enc.finish()]);

      // Kinematic collider updates + dynamic grab target move
      grab.setTarget([-0.15, 0.72, 0]);
      boxCol.setTransform([0, 0.12, 0], [0, 0.05, 0, 0.9987]);
      capCol.setTransform([0, 0.27, 0]);
      world.step(5);

      // Dynamic removeBody + addSoftBody with GPU barycentric skinning of a higher-res visual sphere
      grab.release();
      stitch.dispose();
      world.removeBody(bodyB);

      const tetSphere = Nedo.createTetSphere({ radius: 0.12, resolution: 3, center: [0.4, 0.4, 0] });
      const soft = world.addSoftBody({ positions: tetSphere.positions, tetrahedra: tetSphere.tetrahedra, material: Nedo.SoftBodyPresets.jelly });
      const visGeom = new THREE.SphereGeometry(0.115, 16, 12);
      visGeom.translate(0.4, 0.4, 0);
      const visPos = new Float32Array(visGeom.getAttribute('position').array);
      const embedding = Nedo.computeBarycentricEmbedding(visPos, tetSphere.positions, tetSphere.tetrahedra);
      const visMesh = new THREE.Mesh(visGeom, new THREE.MeshStandardMaterial({ color: 0x44ccaa }));

      const scene = new THREE.Scene();
      scene.add(visMesh);
      const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
      camera.position.set(0, 0.5, 2);

      const skinBinding = NedoThree.createThreeBinding({
        renderer,
        world,
        body: soft,
        mesh: visMesh,
        embedding,
      });

      world.step(8);
      skinBinding.update();
      renderer.render(scene, camera);
      await device.queue.onSubmittedWorkDone();

      // Verify reset restores initial state cleanly
      bodyA.reset();
      const posAfterReset = await bodyA.readPositions();
      let resetErr = 0;
      for (let i = 0; i < cA.positions.length; i++) {
        resetErr = Math.max(resetErr, Math.abs(posAfterReset[i] - cA.positions[i]));
      }

      const diag = await world.readDiagnostics();
      skinBinding.dispose();
      world.dispose();
      renderer.dispose();

      return {
        gpuErrors,
        skinMode: skinBinding.mode,
        resetErr,
        nanDetected: diag.nanDetected,
        invertedTets: diag.invertedTetCount,
        bodyCount: diag.bodyCount,
      };
    });

    expect(res.gpuErrors).toEqual([]);
    expect(res.skinMode).toBe('webgpu-direct');
    expect(res.nanDetected).toBe(false);
    expect(res.invertedTets).toBe(0);
    expect(res.resetErr).toBeLessThan(1e-5);
    expect(res.bodyCount).toBe(2);
  });
});

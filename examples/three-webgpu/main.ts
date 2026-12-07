/**
 * Independent Three.js WebGPURenderer integration example.
 * Demonstrates:
 * - Shared GPUDevice via getWebGPUDevice(renderer)
 * - Zero-CPU-readback GPU-to-GPU sync ('webgpu-direct') into Three.js MeshStandardMaterial & MeshPhysicalMaterial
 * - Real Three.js shadow maps, layered cloth over a rotating sphere, translucent jelly soft body, and live tuning
 */

import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import {
  ClothPresets,
  SoftBodyPresets,
  createClothGrid,
  createTetSphere,
  createWorld,
} from '../../src/index.ts';
import {
  createGeometryFromCloth,
  createGeometryFromTetMesh,
  createThreeBinding,
  getWebGPUDevice,
} from '../../src/three/index.ts';

async function main() {
  const statsEl = document.getElementById('stats')!;
  const renderer = new WebGPURenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const device = getWebGPUDevice(renderer);
  const world = await createWorld({
    device,
    precision: 'auto',
    solverIterations: 5,
    fixedDt: 1 / 300,
    contact: { dat: true, selfContact: true, queryRadius: 0.015 },
  });

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x10141d);

  const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.05, 40);
  camera.position.set(0.3, 0.95, 2.1);
  camera.lookAt(0, 0.25, 0);

  const keyLight = new THREE.DirectionalLight(0xfff5e8, 2.4);
  keyLight.position.set(2.2, 3.5, 2.0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  scene.add(keyLight);
  scene.add(new THREE.HemisphereLight(0x9ec5ff, 0x202530, 0.85));

  // Floor visual + plane collider
  const floorMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(6, 6),
    new THREE.MeshStandardMaterial({ color: 0x1b2230, roughness: 0.85 }),
  );
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);
  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.65 });

  // Rotating sphere visual + kinematic collider
  const sphereRadius = 0.17;
  const sphereCenter: [number, number, number] = [-0.38, sphereRadius, 0];
  const sphereVisual = new THREE.Mesh(
    new THREE.SphereGeometry(sphereRadius, 32, 24),
    new THREE.MeshStandardMaterial({ color: 0x3b4860, roughness: 0.45, metalness: 0.2 }),
  );
  sphereVisual.position.set(...sphereCenter);
  sphereVisual.castShadow = true;
  sphereVisual.receiveShadow = true;
  scene.add(sphereVisual);
  const sphereCol = world.addCollider({ type: 'sphere', center: sphereCenter, radius: sphereRadius, friction: 0.7 });

  // 2-Layer Cloth draping over rotating sphere
  const layer0Data = createClothGrid({ width: 0.72, height: 0.72, segmentsX: 24, segmentsY: 24, center: [-0.38, 0.45, 0] });
  const layer1Data = createClothGrid({ width: 0.72, height: 0.72, segmentsX: 24, segmentsY: 24, center: [-0.38, 0.47, 0], rotationY: 0.25 });
  const cloth0 = world.addCloth({ positions: layer0Data.positions, triangles: layer0Data.triangles, material: ClothPresets.cotton, solverGroup: 0 });
  const cloth1 = world.addCloth({ positions: layer1Data.positions, triangles: layer1Data.triangles, material: ClothPresets.silk, solverGroup: 0 });

  const clothMesh0 = new THREE.Mesh(
    createGeometryFromCloth(layer0Data.positions, layer0Data.triangles, layer0Data.uvs),
    new THREE.MeshStandardMaterial({ color: 0x4ea1f3, roughness: 0.75, side: THREE.DoubleSide }),
  );
  clothMesh0.castShadow = true; clothMesh0.receiveShadow = true;
  scene.add(clothMesh0);

  const clothMesh1 = new THREE.Mesh(
    createGeometryFromCloth(layer1Data.positions, layer1Data.triangles, layer1Data.uvs),
    new THREE.MeshStandardMaterial({ color: 0xf6b95c, roughness: 0.65, side: THREE.DoubleSide }),
  );
  clothMesh1.castShadow = true; clothMesh1.receiveShadow = true;
  scene.add(clothMesh1);

  // Translucent Jelly Soft Body
  const jellyData = createTetSphere({ radius: 0.15, resolution: 7, center: [0.45, 0.55, 0] });
  const jelly = world.addSoftBody({
    positions: jellyData.positions,
    tetrahedra: jellyData.tetrahedra,
    material: { ...SoftBodyPresets.jelly, youngModulus: 40_000 },
  });
  const jellyMesh = new THREE.Mesh(
    createGeometryFromTetMesh(jellyData.positions, jellyData.tetrahedra),
    new THREE.MeshPhysicalMaterial({
      color: 0xff4f7b,
      roughness: 0.15,
      transmission: 0.45,
      thickness: 0.3,
      clearcoat: 0.8,
    }),
  );
  jellyMesh.castShadow = true; jellyMesh.receiveShadow = true;
  scene.add(jellyMesh);

  // Bind all 3 bodies via zero-CPU-readback GPU-to-GPU sync!
  const b0 = createThreeBinding({ renderer, world, body: cloth0, mesh: clothMesh0 });
  const b1 = createThreeBinding({ renderer, world, body: cloth1, mesh: clothMesh1 });
  const bJelly = createThreeBinding({ renderer, world, body: jelly, mesh: jellyMesh });

  // UI controls
  const itersEl = document.getElementById('iters') as HTMLInputElement;
  const itersVal = document.getElementById('iters-val')!;
  itersEl.addEventListener('input', () => {
    const v = Number(itersEl.value);
    itersVal.textContent = String(v);
    world.setSolverIterations(v);
  });

  const stiffEl = document.getElementById('stiff') as HTMLInputElement;
  const stiffVal = document.getElementById('stiff-val')!;
  stiffEl.addEventListener('input', () => {
    const kPa = Number(stiffEl.value);
    stiffVal.textContent = String(kPa);
    jelly.setMaterial({ youngModulus: kPa * 1000 });
  });

  document.getElementById('reset-btn')!.addEventListener('click', () => {
    cloth0.reset();
    cloth1.reset();
    jelly.reset();
  });
  document.getElementById('impulse-btn')!.addEventListener('click', () => {
    jelly.applyImpulse([0, 32, 0]);
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  let prevTime = performance.now();
  let frames = 0;

  function animate(now: number) {
    const dt = Math.min(0.05, (now - prevTime) / 1000);
    prevTime = now;

    // Smoothly turn the sphere collider after settling
    const t = world.simTime;
    const angle = t > 1.0 ? Math.sin((t - 1.0) * 1.1) * 1.4 : 0;
    sphereVisual.rotation.y = angle;
    sphereCol.setTransform(sphereCenter, [0, Math.sin(angle * 0.5), 0, Math.cos(angle * 0.5)]);

    world.advance(dt);
    b0.update();
    b1.update();
    bJelly.update();
    renderer.render(scene, camera);

    frames++;
    if (frames % 15 === 0) {
      const s = world.getStats();
      statsEl.textContent =
        `Mode: ${bJelly.mode} · ${s.precision.toUpperCase()} · t=${s.simTime.toFixed(2)}s · ` +
        `${s.vertexCount} verts · ${s.tetCount} tets`;
    }
    requestAnimationFrame(animate);
  }

  requestAnimationFrame(animate);
}

void main();

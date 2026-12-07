/**
 * Independent Three.js WebGLRenderer integration example.
 * Demonstrates:
 * - Standard Three.js WebGLRenderer (no WebGPURenderer required in the host app)
 * - Headless internal WebGPU simulation created automatically by createWorld()
 * - Non-blocking triple-buffered async staging ring ('webgl-async-ring') updating BufferGeometry
 */

import * as THREE from 'three';
import {
  ClothPresets,
  SoftBodyPresets,
  createClothGrid,
  createTetBox,
  createWorld,
} from '../../src/index.ts';
import {
  createGeometryFromCloth,
  createGeometryFromTetMesh,
  createThreeBinding,
} from '../../src/three/index.ts';

async function main() {
  const statsEl = document.getElementById('stats')!;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.appendChild(renderer.domElement);

  // Headless WebGPU device managed internally by nedo-web-sim
  const world = await createWorld({
    precision: 'auto',
    solverIterations: 5,
    fixedDt: 1 / 300,
    contact: { dat: true, selfContact: true, queryRadius: 0.015 },
  });

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14121a);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 40);
  camera.position.set(0.2, 0.9, 1.9);
  camera.lookAt(0, 0.25, 0);

  const dirLight = new THREE.DirectionalLight(0xffffff, 2.2);
  dirLight.position.set(2, 3.5, 2);
  dirLight.castShadow = true;
  scene.add(dirLight);
  scene.add(new THREE.HemisphereLight(0xb2a8ff, 0x22202e, 0.9));

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(6, 6),
    new THREE.MeshStandardMaterial({ color: 0x211e2b, roughness: 0.9 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);
  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });

  const clothData = createClothGrid({ width: 0.7, height: 0.7, segmentsX: 20, segmentsY: 20, center: [-0.35, 0.55, 0] });
  const cloth = world.addCloth({
    positions: clothData.positions,
    triangles: clothData.triangles,
    material: ClothPresets.cotton,
    pinnedVertices: [0, 20],
  });
  const clothMesh = new THREE.Mesh(
    createGeometryFromCloth(clothData.positions, clothData.triangles, clothData.uvs),
    new THREE.MeshStandardMaterial({ color: 0x72d5ff, roughness: 0.7, side: THREE.DoubleSide }),
  );
  clothMesh.castShadow = true;
  scene.add(clothMesh);

  const cubeData = createTetBox({ size: [0.22, 0.22, 0.22], cells: [4, 4, 4], center: [0.35, 0.45, 0] });
  const cube = world.addSoftBody({
    positions: cubeData.positions,
    tetrahedra: cubeData.tetrahedra,
    material: SoftBodyPresets.jelly,
  });
  const cubeMesh = new THREE.Mesh(
    createGeometryFromTetMesh(cubeData.positions, cubeData.tetrahedra),
    new THREE.MeshStandardMaterial({ color: 0xff6e97, roughness: 0.35 }),
  );
  cubeMesh.castShadow = true;
  scene.add(cubeMesh);

  // Automatically selects 'webgl-async-ring' mode for WebGLRenderer!
  const bCloth = createThreeBinding({ renderer, world, body: cloth, mesh: clothMesh });
  const bCube = createThreeBinding({ renderer, world, body: cube, mesh: cubeMesh });

  document.getElementById('reset-btn')!.addEventListener('click', () => {
    cloth.reset();
    cube.reset();
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  let prev = performance.now();
  let frames = 0;

  function animate(now: number) {
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;

    world.advance(dt);
    bCloth.update();
    bCube.update();
    renderer.render(scene, camera);

    frames++;
    if (frames % 15 === 0) {
      const s = world.getStats();
      statsEl.textContent = `Mode: ${bCube.mode} · ${s.precision.toUpperCase()} · t=${s.simTime.toFixed(2)}s · ${s.vertexCount} verts`;
    }
    requestAnimationFrame(animate);
  }

  requestAnimationFrame(animate);
}

void main();

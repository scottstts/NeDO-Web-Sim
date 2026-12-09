/**
 * Atelier Nocturne — a tailor's dress form on a slowly turning turntable.
 *
 * Simulated (one World, DAT + self-contact):
 * - a short-sleeved shirt cut as a front and a back piece with grown-on sleeves. The render mesh
 *   keeps the two pieces as separate UV islands; `weldSurfaceMesh()` welds the side, sleeve and
 *   shoulder seams into one simulation mesh and `renderToSim` drives the islands on the GPU;
 * Colliders: analytic dress form (spheres + capsules + exact turntable cylinder) rotated kinematically per substep.
 *
 * Seams are welded, not held by `addStitch()`: measured in this solver, cloth joined by live
 * stitches never comes to rest (5–17 stitches at the default 1000 N/m keep two panels churning
 * at 150–250 mm/s rms, against under 1 mm/s for the same cloth welded or unstitched).
 */

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  ClothPresets,
  createWorld,
  type BodyReadbackStream,
  type ClothBody,
  type Collider,
  type GrabHandle,
  type World,
} from '../../src/index.ts';
import { createGeometryFromCloth, createThreeBinding, getWebGPUDevice, type ThreeBinding } from '../../src/three/index.ts';
import {
  FABRICS,
  FABRIC_ORDER,
  createGarmentMaterial,
  generateFabricTextures,
  swatchDataUrl,
  type FabricId,
} from './fabrics.ts';
import { buildShirt } from './garment.ts';
import { FORM_PARTS, buildEnvironment, buildStudio, partDescriptor, partPose } from './studio.ts';

const FIXED_DT = 1 / 300;
const MAX_SUBSTEPS = 5;
const DEFAULT_FABRIC: FabricId = 'cotton';
const TURN_MAX = 0.6; // rad/s at 100 %

/** Subtle rotation-invariant Rayleigh strain-rate damping (seconds) tuned per weave. */
const FABRIC_STRAIN_DAMPING: Record<FabricId, number> = {
  silk: 0.0004,
  cotton: 0.001,
  denim: 0.0018,
  canvas: 0.0022,
};

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function showPanelMessage(text: string): void {
  const el = document.getElementById('panel-msg');
  if (!el) return;
  el.textContent = text;
  el.hidden = false;
}

function freezeAtGlobal(): number {
  const f = (window as unknown as { __freezeAt?: number }).__freezeAt;
  return f !== undefined && Number.isFinite(f) ? f : Infinity;
}

async function main(): Promise<void> {
  const statsEl = $('stats');
  if (!('gpu' in navigator)) {
    showPanelMessage('This fitting needs WebGPU — open it in a current Chrome, Edge or Safari.');
    return;
  }

  // ── Renderer & scene ──
  const renderer = new THREE.WebGPURenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#0c0907');
  scene.fog = new THREE.Fog('#0c0907', 4.2, 9.5);
  const envTex = buildEnvironment(renderer);
  scene.environment = envTex;
  scene.environmentIntensity = 0.55;

  const camera = new THREE.PerspectiveCamera(30, window.innerWidth / window.innerHeight, 0.05, 30);


  const textures = generateFabricTextures();
  const studio = buildStudio(scene, [textures.silk.print, textures.denim.print, textures.cotton.print]);

  // ── Physics world ──
  const device = getWebGPUDevice(renderer);
  const world: World = await createWorld({
    device: device ?? undefined,
    precision: 'auto',
    fixedDt: FIXED_DT,
    solverIterations: 5,
    maxSubsteps: MAX_SUBSTEPS,
    contact: {
      dat: true,
      selfContact: true,
      queryRadius: 0.015,
      clothContactRadius: 0.002,
      clothContactStiffness: 1000,
      bodyContactRadius: 0.004,
      bodyContactStiffness: 3000,
    },
  });
  await world.warmPipelines(['cloth', 'selfContact', 'skinning', 'telemetry']);

  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.8, label: 'floor' });
  const formColliders: Collider[] = FORM_PARTS.map((p) => world.addCollider(partDescriptor(p)));

  const shirtMesh = buildShirt();
  const shirt: ClothBody = world.addCloth({
    positions: shirtMesh.simPositions,
    triangles: shirtMesh.simTriangles,
    material: {
      ...ClothPresets[DEFAULT_FABRIC],
      strainDamping: FABRIC_STRAIN_DAMPING[DEFAULT_FABRIC],
      contactRadius: 0.004,
    },
    solverGroup: 0,
    label: 'shirt',
  });
  // ── Visual meshes & bindings ──
  const shirtMat = createGarmentMaterial(textures, DEFAULT_FABRIC);

  const shirtGeo = createGeometryFromCloth(shirtMesh.renderPositions, shirtMesh.renderTriangles, shirtMesh.uvs);
  shirtGeo.setAttribute('cut', new THREE.BufferAttribute(shirtMesh.cut, 4));
  const shirtVis = new THREE.Mesh(shirtGeo, shirtMat.material);
  shirtVis.castShadow = true;
  shirtVis.receiveShadow = true;
  scene.add(shirtVis);
  const bindings: ThreeBinding[] = [
    createThreeBinding({ renderer, world, body: shirt, mesh: shirtVis, renderToSim: shirtMesh.renderToSim }),
  ];
  const bindingMode = bindings.every((b) => b.mode === 'webgpu-direct') ? 'webgpu-direct' : bindings.map((b) => b.mode).join('/');

  // ── Controls ──
  const canvas = renderer.domElement;
  canvas.style.touchAction = 'none';
  // Registered before OrbitControls so a fabric hit can stop the orbit gesture from starting.
  canvas.addEventListener('pointerdown', onPointerDown);
  const controls = new OrbitControls(camera, canvas);

  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 1.1;
  controls.maxDistance = 4.6;
  controls.minPolarAngle = 0.2;
  controls.maxPolarAngle = 1.62;
  controls.rotateSpeed = 0.6;
  controls.zoomSpeed = 0.7;

  // Opening camera move: close on the collar while the shirt drops onto the shoulders, then a
  // slow crane down and out to the lookbook framing as it settles. Any user input (drag, wheel) cancels it and hands over to OrbitControls.
  const TGT_START = new THREE.Vector3(0, 1.3, 0.04);
  const TGT_END = new THREE.Vector3(0, 1.06, 0);
  const sphStart = new THREE.Spherical().setFromVector3(new THREE.Vector3(0.32, 1.05, 1.75));
  const sphEnd = new THREE.Spherical().setFromVector3(new THREE.Vector3(0.72, 0.5, 2.3));
  const sph = new THREE.Spherical();
  let introCam = true;
  const cancelIntroCam = (): void => {
    introCam = false;
  };
  canvas.addEventListener('wheel', cancelIntroCam, { passive: true });
  canvas.addEventListener('pointerdown', cancelIntroCam);
  function updateIntroCam(): void {
    if (!introCam) return;
    const k = smoothstep(1.1, 5.2, sceneTime);
    sph.radius = sphStart.radius + (sphEnd.radius - sphStart.radius) * k;
    sph.phi = sphStart.phi + (sphEnd.phi - sphStart.phi) * k;
    sph.theta = sphStart.theta + (sphEnd.theta - sphStart.theta) * k;
    controls.target.lerpVectors(TGT_START, TGT_END, k);
    camera.position.setFromSpherical(sph).add(controls.target);
    if (k >= 1) introCam = false;
  }
  controls.target.copy(TGT_START);
  camera.position.setFromSpherical(sphStart).add(TGT_START);
  controls.update();

  // ── Simulation state ──
  const bodies: ClothBody[] = [shirt];
  const areas = [shirtMesh.vertexArea];
  const restPos = [shirtMesh.simPositions];
  const windBuffers = bodies.map((b) => new Float32Array(b.vertexCount * 3));
  const readbackStreams: BodyReadbackStream[] = bodies.map((b) => b.createReadbackStream());
  const snapshots = bodies.map((b) => new Float32Array(b.vertexCount * 3));
  snapshots.forEach((s, i) => s.set(restPos[i]));
  const pickBuffers = bodies.map((b) => new Float32Array(b.vertexCount * 3));

  let sceneTime = 0;
  let turnAngle = 0;
  let turnSpeed = 0.25 * TURN_MAX;
  let windAmount = 0;
  let paused = false;
  let busy = false; // async material swap in flight: hold stepping
  let fabric: FabricId = DEFAULT_FABRIC;
  let gustStart = -10;
  let gustStrength = 0;
  const gustDir = new THREE.Vector3(1, 0, 0);
  let forcesActive = false;

  // Kinematic colliders, posed per substep.
  const posScratch: [number, number, number] = [0, 0, 0];
  const rotScratch: [number, number, number, number] = [0, 0, 0, 1];
  function poseColliders(angle: number): void {
    for (let i = 0; i < FORM_PARTS.length; i++) {
      partPose(FORM_PARTS[i], angle, posScratch, rotScratch);
      formColliders[i].setTransform(posScratch, rotScratch);
    }
  }

  // Wind: area-weighted pressure (N/m²) uploaded in one bulk setExternalForces() call per body.
  function updateWind(t: number): void {
    const gustT = t - gustStart;
    const gust = gustT >= 0 && gustT < 1.6 ? gustStrength * (gustT / 0.22) * Math.exp(1 - gustT / 0.22) : 0;
    // The breeze fades in only after the shirt has settled, so it never biases the opening drape.
    const base = windAmount * 1.4 * smoothstep(3.0, 6.0, t);
    if (base <= 0 && gust <= 1e-4) {
      if (forcesActive) {
        for (const b of bodies) b.clearForces();
        forcesActive = false;
      }
      return;
    }
    forcesActive = true;
    // Breeze from the camera side, swinging ±50° so it never biases the garment to one shoulder.
    const psi = 0.75 * Math.sin(0.11 * (t - 3)) + 0.25 * Math.sin(0.037 * (t - 3));
    const wx = Math.sin(psi);
    const wz = -Math.cos(psi);
    for (let bi = 0; bi < bodies.length; bi++) {
      const b = bodies[bi];
      const area = areas[bi];
      const rp = restPos[bi];
      const wf = windBuffers[bi];
      for (let i = 0; i < b.vertexCount; i++) {
        const x = rp[i * 3], z = rp[i * 3 + 2];
        const turb = 0.5 + 0.5 * Math.sin(1.9 * t + 11 * x + 6 * z) * Math.sin(0.83 * t - 7 * z + 3 * x);
        const pBase = base * (0.35 + 0.9 * turb);
        const pG = gust * (0.7 + 0.3 * Math.sin(14 * x + 9 * z + 6 * t));
        const a = area[i];
        wf[i * 3] = a * (pBase * wx + pG * gustDir.x);
        wf[i * 3 + 1] = a * (pBase * 0.12 + pG * 0.25);
        wf[i * 3 + 2] = a * (pBase * wz + pG * gustDir.z);
      }
      b.setExternalForces(wf);
    }
  }

  // ── Reset (deterministic opening state) ──
  const initialPositions = [new Float32Array(shirtMesh.simPositions)];
  function resetScene(): void {
    releaseGrab();
    // Snap colliders back to angle 0 while disabled so the jump imparts no friction drag,
    // advance one substep to latch prev == current pose, then restore the bodies.
    for (const c of formColliders) c.setEnabled(false);
    poseColliders(0);
    world.step(1);
    for (const c of formColliders) c.setEnabled(true);
    sceneTime = 0;
    turnAngle = 0;
    gustStart = -10;
    bodies.forEach((b, i) => {
      b.clearForces();
      b.reset(initialPositions[i]);
      snapshots[i].set(initialPositions[i]);
    });
    forcesActive = false;
    studio.turntable.rotation.y = 0;
    needsVisualSync = true;
  }

  // ── Grab picking ──
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const tmpV = new THREE.Vector3();
  const dragPlane = new THREE.Plane();
  const hitPoint = new THREE.Vector3();
  interface GrabState {
    pointerId: number;
    pending: boolean;
    released: boolean;
    body: number;
    handle: GrabHandle | null;
    target: [number, number, number];
  }
  let grab: GrabState | null = null;
  let clickCandidate: { id: number; x: number; y: number; t: number } | null = null;

  function setRay(clientX: number, clientY: number): void {
    const r = canvas.getBoundingClientRect();
    ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
  }

  /** Nearest vertex to the current ray (front-most within tolerance). */
  function pick(sets: Float32Array[]): { body: number; vertex: number; depth: number } | null {
    const o = raycaster.ray.origin;
    const d = raycaster.ray.direction;
    let best: { body: number; vertex: number; depth: number } | null = null;
    let bestScore = Infinity;
    for (let bi = 0; bi < sets.length; bi++) {
      const p = sets[bi];
      const n = bodies[bi].vertexCount;
      for (let i = 0; i < n; i++) {
        const vx = p[i * 3] - o.x, vy = p[i * 3 + 1] - o.y, vz = p[i * 3 + 2] - o.z;
        const t = vx * d.x + vy * d.y + vz * d.z;
        if (t <= 0) continue;
        const dist = Math.sqrt(Math.max(0, vx * vx + vy * vy + vz * vz - t * t));
        const tol = 0.012 + 0.011 * t;
        if (dist > tol) continue;
        const score = t + dist * 2.5; // prefer the front-most layer, then the closest to the ray
        if (score < bestScore) {
          bestScore = score;
          best = { body: bi, vertex: i, depth: t };
        }
      }
    }
    return best;
  }

  function onPointerDown(e: PointerEvent): void {
    if (e.button !== 0 || grab) return;
    lastPointer.x = e.clientX;
    lastPointer.y = e.clientY;
    setRay(e.clientX, e.clientY);
    const quick = pick(snapshots);
    if (!quick) {
      clickCandidate = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() };
      return;
    }
    // Fabric under the pointer: claim the gesture before OrbitControls sees it.
    e.stopImmediatePropagation();
    controls.enabled = false;
    canvas.setPointerCapture(e.pointerId);
    const state: GrabState = {
      pointerId: e.pointerId,
      pending: true,
      released: false,
      body: -1,
      handle: null,
      target: [0, 0, 0],
    };
    grab = state;
    // Fresh GPU readback for exact picking (the cached snapshot only gates the gesture).
    void Promise.all(bodies.map((b, i) => b.readPositions(pickBuffers[i]))).then(
      (sets) => {
        sets.forEach((s, i) => snapshots[i].set(s.subarray(0, bodies[i].vertexCount * 3)));
        if (state.released || grab !== state) return;
        setRay(lastPointer.x, lastPointer.y);
        const hit = pick(sets) ?? quick;
        const p = sets[hit.body];
        const body = bodies[hit.body];
        const cx = p[hit.vertex * 3], cy = p[hit.vertex * 3 + 1], cz = p[hit.vertex * 3 + 2];
        state.target = [cx, cy, cz];
        // Single weighted, force-capped, damped patch grab scaled to fabric stiffness so woven cloth
        // lifts and tugs responsively without rubber-band over-stretching across the shoulder form.
        const maxPullForce = Math.max(1.2, body.material.triKe * 0.18);
        state.handle = body.grab(hit.vertex, state.target, {
          stiffness: 140,
          radius: 0.045,
          maxForce: maxPullForce,
          damping: 0.4,
        });
        camera.getWorldDirection(tmpV);
        dragPlane.setFromNormalAndCoplanarPoint(tmpV, hitPoint.set(cx, cy, cz));
        state.body = hit.body;
        state.pending = false;
        document.body.classList.add('grabbing');
      },
      (err: unknown) => {
        console.error('Grab readback failed', err);
        releaseGrab();
      },
    );
  }

  const lastPointer = { x: 0, y: 0 };
  const targetTuple: [number, number, number] = [0, 0, 0];
  function onPointerMove(e: PointerEvent): void {
    lastPointer.x = e.clientX;
    lastPointer.y = e.clientY;
    if (!grab || grab.pending || !grab.handle || e.pointerId !== grab.pointerId) return;
    setRay(e.clientX, e.clientY);
    if (!raycaster.ray.intersectPlane(dragPlane, hitPoint)) return;
    // Keep the dragged patch above the floor.
    targetTuple[0] = hitPoint.x;
    targetTuple[1] = Math.max(0.02, hitPoint.y);
    targetTuple[2] = hitPoint.z;
    grab.handle.setTarget(targetTuple);
  }

  function releaseGrab(): void {
    if (!grab) return;
    grab.released = true;
    grab.handle?.release();
    if (canvas.hasPointerCapture(grab.pointerId)) canvas.releasePointerCapture(grab.pointerId);
    grab = null;
    controls.enabled = true;
    document.body.classList.remove('grabbing');
  }

  function onPointerUp(e: PointerEvent): void {
    if (grab && e.pointerId === grab.pointerId) releaseGrab();
    if (clickCandidate && e.pointerId === clickCandidate.id) {
      const moved = Math.hypot(e.clientX - clickCandidate.x, e.clientY - clickCandidate.y);
      if (moved < 6 && performance.now() - clickCandidate.t < 350) {
        setRay(e.clientX, e.clientY);
        triggerGust(raycaster.ray.direction);
      }
      clickCandidate = null;
    }
  }
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerUp);

  function triggerGust(dir: THREE.Vector3): void {
    gustDir.set(dir.x, 0, dir.z);
    if (gustDir.lengthSq() < 1e-6) gustDir.set(0, 0, -1);
    gustDir.normalize();
    gustStart = sceneTime;
    gustStrength = 2.6;
    flash('Gust');
  }

  // ── HUD wiring ──
  const statusEl = $('status');
  let statusTimer = 0;
  /** Quiet one-line status inside the settings panel (no free-floating overlays). */
  function flash(text: string): void {
    statusEl.textContent = text;
    statusEl.classList.add('show');
    window.clearTimeout(statusTimer);
    statusTimer = window.setTimeout(() => statusEl.classList.remove('show'), 1400);
  }

  const swatchRow = $('swatches');
  const swatchButtons = new Map<FabricId, HTMLButtonElement>();
  for (const id of FABRIC_ORDER) {
    const b = document.createElement('button');
    b.className = 'swatch';
    b.type = 'button';
    b.title = FABRICS[id].note;
    b.innerHTML = `<span class="chip" style="background-image:url(${swatchDataUrl(id, textures)})"></span><span>${FABRICS[id].label}</span>`;
    b.addEventListener('click', () => void setFabric(id));
    swatchRow.appendChild(b);
    swatchButtons.set(id, b);
  }
  function refreshSwatches(): void {
    for (const [id, b] of swatchButtons) b.classList.toggle('active', id === fabric);
  }
  refreshSwatches();

  async function setFabric(id: FabricId): Promise<void> {
    if (busy || id === fabric) return;
    busy = true;
    try {
      shirt.setMaterial({
        ...ClothPresets[id],
        strainDamping: FABRIC_STRAIN_DAMPING[id],
        contactRadius: 0.004,
      });
      shirtMat.apply(id);
      fabric = id;
      refreshSwatches();
      flash(FABRICS[id].label);
    } finally {
      busy = false;
    }
  }

  const windInput = $<HTMLInputElement>('wind');
  windInput.value = String(Math.round(windAmount * 100));
  windInput.addEventListener('input', () => {
    windAmount = Number(windInput.value) / 100;
  });
  const turnInput = $<HTMLInputElement>('turn');
  turnInput.value = String(Math.round((turnSpeed / TURN_MAX) * 100));
  turnInput.addEventListener('input', () => {
    turnSpeed = (Number(turnInput.value) / 100) * TURN_MAX;
  });

  $('gust').addEventListener('click', () => {
    camera.getWorldDirection(tmpV);
    triggerGust(tmpV.applyAxisAngle(THREE.Object3D.DEFAULT_UP, 0.5));
  });
  const pauseBtn = $<HTMLButtonElement>('pause');
  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    pauseBtn.classList.toggle('on', paused);
  });
  $('reset').addEventListener('click', () => {
    if (busy) return;
    resetScene();
    flash('Reset');
  });

  // ── NaN / overflow watchdog ──
  let diagInFlight = false;
  let lastDiag = 0;
  let nanResets = 0;
  world.on('nanDetected', (ev) => {
    nanResets++;
    console.warn(`[atelier] NaN detected at t=${ev.simTime.toFixed(2)}s; resetting scene.`);
    resetScene();
    flash('Solver diverged — reset');
  });

  // ── Lifecycle ──
  function onResize(): void {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  window.addEventListener('resize', onResize);

  let disposed = false;
  window.addEventListener('pagehide', () => {
    if (disposed) return;
    disposed = true;
    renderer.setAnimationLoop(null);
    releaseGrab();
    for (const s of readbackStreams) s.dispose();
    for (const b of bindings) b.dispose();
    world.dispose();
    controls.dispose();
    studio.dispose();
    envTex.dispose();
    renderer.dispose();
  });

  // ── Opening state ──
  poseColliders(0);

  // ── Frame loop ──
  let prev = performance.now();
  let acc = 0;
  let fpsFrames = 0;
  let fpsT0 = prev;
  let fps = 0;
  let lastSnapshot = 0;
  let breathPrevX = 0;
  let breathPrevY = 0;
  let needsVisualSync = true;
  const wallT0 = prev;
  const stats0 = world.getStats();

  function frame(now: number): void {
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;

    if (sceneTime >= freezeAtGlobal()) paused = true;
    let stepsToRun = 0;
    if (!paused && !busy) {
      acc += dt;
      let n = Math.floor(acc / FIXED_DT);
      if (n > MAX_SUBSTEPS) {
        n = MAX_SUBSTEPS;
        acc = 0;
      } else {
        acc -= n * FIXED_DT;
      }
      stepsToRun = n;
    }

    if (stepsToRun > 0 || needsVisualSync) {
      needsVisualSync = false;
      if (device) {
        const enc = device.createCommandEncoder({ label: 'atelier-frame' });
        if (stepsToRun > 0) {
          const tEnd = sceneTime + stepsToRun * FIXED_DT;
          updateWind(tEnd);
          if (Math.abs(turnSpeed) < 1e-6) {
            sceneTime = tEnd;
            world.encodeStep(enc, stepsToRun);
          } else {
            for (let s = 0; s < stepsToRun; s++) {
              sceneTime += FIXED_DT;
              turnAngle += turnSpeed * FIXED_DT;
              poseColliders(turnAngle);
              world.encodeStep(enc, 1, { exportRender: s === stepsToRun - 1 });
            }
          }
        }
        for (const b of bindings) b.update(enc);
        device.queue.submit([enc.finish()]);
      } else {
        if (stepsToRun > 0) {
          const tEnd = sceneTime + stepsToRun * FIXED_DT;
          updateWind(tEnd);
          if (Math.abs(turnSpeed) < 1e-6) {
            sceneTime = tEnd;
            world.step(stepsToRun);
          } else {
            for (let s = 0; s < stepsToRun; s++) {
              sceneTime += FIXED_DT;
              turnAngle += turnSpeed * FIXED_DT;
              poseColliders(turnAngle);
              world.step(1);
            }
          }
        }
        for (const b of bindings) b.update();
      }
    }
    studio.turntable.rotation.y = turnAngle;

    updateIntroCam();
    // Idle camera breathing (applied as deltas so OrbitControls keeps ownership).
    const wt = (now - wallT0) / 1000;
    const bx = 0.018 * Math.sin(wt * 0.17);
    const by = 0.01 * Math.sin(wt * 0.29 + 0.7);
    camera.position.x += bx - breathPrevX;
    camera.position.y += by - breathPrevY;
    controls.target.y += (by - breathPrevY) * 0.5;
    breathPrevX = bx;
    breathPrevY = by;
    controls.update();

    renderer.render(scene, camera);

    // Non-blocking triple-buffered pick snapshots via body.createReadbackStream() (~3x/s).
    for (let i = 0; i < readbackStreams.length; i++) {
      readbackStreams[i].consumeLatest(snapshots[i]);
    }
    if (!busy && now - lastSnapshot > 330) {
      lastSnapshot = now;
      for (let i = 0; i < readbackStreams.length; i++) {
        readbackStreams[i].scheduleReadback();
      }
    }
    if (!diagInFlight && now - lastDiag > 2000) {
      diagInFlight = true;
      lastDiag = now;
      void world
        .readDiagnostics()
        .catch((err: unknown) => {
          if (!disposed) console.error('Diagnostics readback failed', err);
        })
        .finally(() => {
          diagInFlight = false;
        });
    }

    fpsFrames++;
    if (now - fpsT0 > 500) {
      fps = (fpsFrames * 1000) / (now - fpsT0);
      fpsFrames = 0;
      fpsT0 = now;
      statsEl.textContent = `${fps.toFixed(0)} fps`;
    }
  }

  statsEl.textContent = '— fps';
  // Telemetry stays out of the frame; it is logged once and exposed on window.__atelier.
  console.info(
    `[atelier] ${stats0.vertexCount} verts · ${stats0.triangleCount} tris · ${stats0.precision === 'f16' ? 'FP16' : 'FP32'} · ` +
      `${bindingMode} · weld removed ${shirtMesh.removedDuplicates} seam duplicates`,
  );
  document.body.classList.add('ready');
  // ── Validation views (query params; not part of the UI) ──
  // ?view=clay   single-sided grey clay on every prop/hero mesh (cloth stays double-sided)
  // ?cam=front|left|back|close|props   fixed camera, intro move skipped
  // ?freeze=6    stop the simulation clock at t = 6 s for repeatable stills
  const params = new URLSearchParams(location.search);
  if (params.get('view') === 'clay') {
    const clay = new THREE.MeshStandardMaterial({ color: 0x9a9a9a, roughness: 0.85, side: THREE.FrontSide });
    const clayCloth = new THREE.MeshStandardMaterial({ color: 0xb4b4b4, roughness: 0.9, side: THREE.DoubleSide });
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      if (o === shirtVis) o.material = clayCloth;
      else if (o.material !== studio.lampBulb) o.material = clay;
    });
    scene.environmentIntensity = 0.25;
  }
  const camViews: Record<string, [number[], number[]]> = {
    front: [[0, 1.25, 2.9], [0, 1.0, 0]],
    left: [[-2.6, 1.3, 0.9], [0, 0.95, 0]],
    back: [[0.4, 1.6, -2.4], [0, 1.0, 0]],
    close: [[0.35, 1.45, 1.25], [0, 1.2, 0]],
    props: [[0.1, 1.5, 3.4], [0, 0.55, -0.8]],
  };
  const cv = camViews[params.get('cam') ?? ''];
  if (cv) {
    introCam = false;
    camera.position.fromArray(cv[0]);
    controls.target.fromArray(cv[1]);
    controls.update();
  }
  // ?wind=0..100&turn=0..100 override the sliders (isolates wind / turntable effects).
  for (const [key, el] of [['wind', windInput], ['turn', turnInput]] as const) {
    const v = params.get(key);
    if (v !== null) {
      el.value = v;
      el.dispatchEvent(new Event('input'));
    }
  }
  const freezeAt = Number(params.get('freeze') ?? NaN);
  (window as unknown as { __freezeAt: number }).__freezeAt = freezeAt;

  renderer.setAnimationLoop(frame);

  // Expose a tiny debug surface for headless verification.
  (window as unknown as { __atelier: unknown }).__atelier = {
    scene,
    world,
    bodies,
    weld: { renderVerts: shirtMesh.renderPositions.length / 3, simVerts: shirt.vertexCount, removed: shirtMesh.removedDuplicates },
    get sceneTime() {
      return sceneTime;
    },
    get turnAngle() {
      return turnAngle;
    },
    setFabric,
    resetScene,
    telemetry: () => world.readTelemetry(),
  };
}

main().catch((err: unknown) => {
  const msg = err instanceof Error ? err.message : String(err);
  showPanelMessage(`The fitting could not start: ${msg}`);
  console.error(err);
});

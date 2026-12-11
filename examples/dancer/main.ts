/**
 * Dancer — Two-layer haute-couture silk satin evening gown & semi-sheer silk chiffon cape
 * simulated on a 46-collider animated dancer mannequin using `nedo-web-sim` + Three.js WebGPU.
 */
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createStudioEnvironment, PLATFORM_TOP_Y } from './studio.ts';
import { DANCE_CLIPS, loadDancer } from './dancer.ts';
import { createCoutureDress } from './dressGeometry.ts';
import { createDressClothSimulation } from './clothSim.ts';

const HERO_FOV = 34;
const MAX_PIXEL_BUDGET = 3_800_000;

function computeSafeDPR(width: number, height: number): number {
  const baseDpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const pixels = width * height * baseDpr * baseDpr;
  if (pixels <= MAX_PIXEL_BUDGET || width <= 0 || height <= 0) return baseDpr;
  return Math.max(1.0, Math.sqrt(MAX_PIXEL_BUDGET / (width * height)));
}

async function init(): Promise<void> {
  const veil = document.getElementById('veil') as HTMLDivElement;
  const panelMsg = document.getElementById('panel-msg') as HTMLParagraphElement;
  const statusEl = document.getElementById('status') as HTMLSpanElement;
  const statsEl = document.getElementById('stats') as HTMLDivElement;
  const resetBtn = document.getElementById('reset') as HTMLButtonElement;
  const pauseBtn = document.getElementById('pause') as HTMLButtonElement;
  const danceButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.dance-btn'));

  const setStatus = (text: string) => {
    statusEl.textContent = text;
    statusEl.classList.toggle('show', text.length > 0);
  };

  if (!navigator.gpu) {
    veil.classList.add('gone');
    panelMsg.hidden = false;
    panelMsg.textContent = 'WebGPU is unavailable in this browser (try Chrome, Edge, or Safari 26+).';
    return;
  }

  const renderer = new THREE.WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const initW = window.innerWidth;
  const initH = window.innerHeight;
  renderer.setPixelRatio(computeSafeDPR(initW, initH));
  renderer.setSize(initW, initH);
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(HERO_FOV, initW / Math.max(1, initH), 0.1, 45);
  camera.position.set(0, PLATFORM_TOP_Y + 1.24, 5.75);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, PLATFORM_TOP_Y + 0.84, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = true;
  controls.minDistance = 1.4;
  controls.maxDistance = 7.2;
  controls.minPolarAngle = 0.12;
  controls.maxPolarAngle = Math.PI * 0.492;
  controls.update();

  setStatus('Loading mannequin & studio…');
  const studio = createStudioEnvironment(scene, renderer);
  const dancer = await loadDancer(scene);
  const dress = createCoutureDress(dancer);
  const clothSim = await createDressClothSimulation(renderer, scene, dancer, dress, setStatus);

  // Compile render & shadow pipelines BEFORE preroll so Three.js creates GPUBuffers on cloth meshes
  setStatus('Compiling WebGPU pipelines…');
  await renderer.compileAsync(scene, camera);
  renderer.render(scene, camera);

  // Optional query param ?dance=dance_03 starts directly on that choreography
  const params = new URLSearchParams(window.location.search);
  const reqDance = params.get('dance');
  if (reqDance && DANCE_CLIPS.some((c) => c.id === reqDance) && reqDance !== dancer.activeDanceId) {
    dancer.setStaticPose(false);
    dancer.switchDance(reqDance, 0.0);
    for (const btn of danceButtons) {
      btn.classList.toggle('on', btn.dataset.dance === reqDance);
    }
  }

  await clothSim.runPreroll();
  renderer.render(scene, camera);
  setStatus('');
  veil.classList.add('gone');

  let paused = false;
  let resetting = false;

  const setActiveButton = (danceId: string) => {
    for (const btn of danceButtons) {
      btn.classList.toggle('on', btn.dataset.dance === danceId);
    }
  };

  const selectDance = (id: string, fadeSec = 0.85) => {
    if (resetting) return;
    dancer.switchDance(id, fadeSec);
    setActiveButton(id);
  };

  for (const btn of danceButtons) {
    btn.addEventListener('click', () => {
      const id = btn.dataset.dance;
      if (id) selectDance(id, 0.85);
    });
  }

  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.classList.toggle('on', paused);
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
  });

  const performReset = async (): Promise<void> => {
    if (resetting || disposed) return;
    resetting = true;
    setStatus('Resetting drape…');
    try {
      await clothSim.resetAndPreroll();
      if (!disposed) renderer.render(scene, camera);
    } finally {
      resetting = false;
      if (!disposed) setStatus('');
    }
  };

  resetBtn.addEventListener('click', () => {
    void performReset();
  });

  const onResize = () => {
    if (disposed) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (w <= 0 || h <= 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(computeSafeDPR(w, h));
    renderer.setSize(w, h);
  };
  window.addEventListener('resize', onResize);

  let disposed = false;
  const disposeAll = () => {
    if (disposed) return;
    disposed = true;
    window.removeEventListener('resize', onResize);
    window.removeEventListener('pagehide', disposeAll);
    renderer.setAnimationLoop(null);
    clothSim.dispose();
    dress.dispose();
    dancer.dispose();
    controls.dispose();
    studio.dispose();
    renderer.dispose();
  };

  // Expose structured test & inspection hook (matching atelier/gelee/mecanique/cascade conventions)
  (window as unknown as { __dancer: unknown }).__dancer = {
    ready: true,
    get activeDanceId() { return dancer.activeDanceId; },
    get clipTime() { return dancer.clipTime; },
    get clipDuration() { return dancer.clipDuration; },
    get loopCount() { return dancer.loopCount; },
    get simTime() { return clothSim.world.simTime; },
    get fixedDt() { return clothSim.world.fixedDt; },
    get stepCount() { return clothSim.world.stepCount; },
    get colliderCount() { return clothSim.colliderRig.count; },
    get gpuErrors() { return clothSim.gpuErrors.slice(); },
    get nanEvents() { return clothSim.nanEvents; },
    bindingModes: () => [clothSim.gownBinding.mode, clothSim.capeBinding.mode],
    switchDance: (id: string, fadeSec = 0.85) => selectDance(id, fadeSec),
    setPaused: (p: boolean) => {
      paused = p;
      pauseBtn.classList.toggle('on', paused);
      pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    },
    stepFixed: (substeps: number) => clothSim.stepFixed(substeps),
    renderNow: () => {
      renderer.render(scene, camera);
    },
    cleanup: () => {
      disposeAll();
    },
    reset: () => performReset(),
    diagnostics: () => clothSim.world.readDiagnostics(),
    checkLegPenetration: async () => {
      const pos = await clothSim.gownBody.readPositions();
      return clothSim.colliderRig.measureLegPenetration(pos);
    },
    checkBodyPenetration: () => clothSim.measureBodyPenetration(),
    checkSkinPokeThrough: () => clothSim.measureSkinPokeThrough(),
    measureSubstepMs: (batches?: number, substepsPerBatch?: number) =>
      clothSim.measureSubstepMs(batches, substepsPerBatch),
    checkGownStretch: () => clothSim.measureGownStretch(),
    checkCapeStretch: () => clothSim.measureCapeStretch(),
  };

  // Rolling 500 ms FPS counter via renderer.setAnimationLoop (clean WebGPU frame lifecycle)
  const frameTimestamps: number[] = [];
  let lastFpsPaint = 0;
  let lastNow = performance.now();

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const frameDt = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
    lastNow = now;

    if (!paused && !resetting && frameDt > 0) {
      clothSim.stepFrame(frameDt);
    }

    controls.update();
    renderer.render(scene, camera);

    frameTimestamps.push(now);
    const cutoff = now - 500;
    while (frameTimestamps.length > 0 && frameTimestamps[0] < cutoff) frameTimestamps.shift();
    if (now - lastFpsPaint >= 250 && frameTimestamps.length >= 2) {
      lastFpsPaint = now;
      const spanMs = frameTimestamps[frameTimestamps.length - 1] - frameTimestamps[0];
      const fps = spanMs > 0 ? Math.round(((frameTimestamps.length - 1) * 1000) / spanMs) : 0;
      const verts = clothSim.gownBody.vertexCount + clothSim.capeBody.vertexCount;
      statsEl.textContent = `${fps} fps · ${verts.toLocaleString()} verts · ${clothSim.colliderRig.count} colliders`;
    }
  });

  window.addEventListener('pagehide', disposeAll);
}

init().catch((err) => {
  const veil = document.getElementById('veil');
  veil?.classList.add('gone');
  const msg = document.getElementById('panel-msg');
  if (msg) {
    msg.hidden = false;
    msg.textContent = err instanceof Error ? err.message : String(err);
  }
  console.error(err);
});

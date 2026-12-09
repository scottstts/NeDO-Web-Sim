/**
 * Mécanique — rigid bodies, articulations and two-way rigid↔deformable coupling (`NeDORigid`).
 *
 * Three studies share one studio: a PD-driven soft-grasp gantry, a six-link pendulum trailing
 * silk pennants, and a proof weight dropped onto a deep, soft cushion. Each study owns
 * a `World` on the renderer's `GPUDevice`; rigid, cloth and tet solves run in the same compute pass.
 *
 * Frame order (no awaits, no blocking readbacks on the hot path):
 *   visual sync → actuators → `world.advance()` → deformable skin capture → render.
 * Deformable skins are GPU-to-GPU while rigid poses arrive through the non-blocking readback ring
 * a few frames later, so the shell shows both at the same, slightly delayed, simulated instant
 * (see "rigid ↔ deformable visual coherence" below). The picture runs ≈ 2–3 frames behind the solver.
 */

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { BodyTelemetry, WorldDiagnostics } from '../../src/index.ts';
import { getWebGPUDevice } from '../../src/three/index.ts';
import { buildCushion } from './cushion.ts';
import { triangleCount } from './geom.ts';
import { buildGrasp } from './grasp.ts';
import { createMaterials } from './materials.ts';
import { buildMobile } from './mobile.ts';
import { buildStudio } from './studio.ts';
import { HISTORY, MAX_SUBSTEPS, STUDY_IDS, type Study, type StudyContext, type StudyId } from './study.ts';

declare global {
  interface Window {
    __mecanique?: Record<string, unknown>;
  }
}

const BUILDERS: Record<StudyId, (ctx: StudyContext) => Promise<Study>> = {
  grasp: buildGrasp,
  mobile: buildMobile,
  cushion: buildCushion,
};

const statsEl = document.getElementById('stats')!;
const veil = document.getElementById('veil');
const noteEl = document.getElementById('panel-msg');
const panelEl = document.getElementById('panel') as HTMLDetailsElement | null;
if (panelEl && window.innerWidth < 560) panelEl.open = false;

function showMessage(text: string): void {
  if (!noteEl) return;
  noteEl.textContent = text;
  noteEl.hidden = false;
  if (panelEl) panelEl.open = true;
}

async function main(): Promise<void> {
  if (!('gpu' in navigator)) {
    showMessage('WebGPU is not available in this browser — try a recent Chrome, Edge or Safari.');
    veil?.classList.add('gone');
    return;
  }

  // ── renderer ──────────────────────────────────────────────────────────────
  const renderer = new THREE.WebGPURenderer({ antialias: true });
  // 1.5× with MSAA: the coupled solve already takes most of a frame's GPU budget (see the substep governor)
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.92;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const maybeDevice = getWebGPUDevice(renderer);
  if (!maybeDevice) {
    showMessage('This renderer did not start on WebGPU — Mécanique needs a WebGPU-capable browser.');
    veil?.classList.add('gone');
    return;
  }
  const device: GPUDevice = maybeDevice;
  // Validation errors are never swallowed: they are logged (the smoke test fails on console errors)
  // and kept for the debug hook. A listener is added rather than replacing Three.js's own handler.
  const gpuErrors: string[] = [];
  device.addEventListener('uncapturederror', (ev) => {
    const msg = (ev as GPUUncapturedErrorEvent).error.message;
    gpuErrors.push(msg);
    console.error(`[mecanique] WebGPU validation: ${msg}`);
  });

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, window.innerWidth / window.innerHeight, 0.05, 60);
  const mats = createMaterials();
  const studio = buildStudio(renderer, scene, mats);
  const ctx: StudyContext = { renderer, device, scene, mats, studio, notifyTeleport };

  const canvas = renderer.domElement;
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minPolarAngle = 0.25;
  controls.maxPolarAngle = 1.5;
  controls.enablePan = false;
  controls.rotateSpeed = 0.6;
  controls.zoomSpeed = 0.7;

  const viewMode = new URLSearchParams(location.search).get('view');
  const clay = viewMode === 'clay' ? new THREE.MeshStandardNodeMaterial({ color: 0xb8b8b8, roughness: 0.65, side: THREE.FrontSide }) : null;
  function applyClay(): void {
    if (!clay) return;
    scene.traverse((o) => {
      if (o instanceof THREE.Mesh) o.material = clay;
    });
  }

  // ── study lifecycle ───────────────────────────────────────────────────────
  let study: Study | null = null;
  let studyId: StudyId = 'grasp';
  let ready = false;
  let running = true;
  let paused = false;
  let nanResets = 0;
  let queue: Promise<void> = Promise.resolve();
  let unsubscribe: (() => void)[] = [];
  let prev = performance.now();
  let lastInteraction = prev;

  async function load(id: StudyId, keepCamera: boolean): Promise<void> {
    ready = false;
    endDrag();
    const old = study;
    study = null;
    for (const off of unsubscribe) off();
    unsubscribe = [];
    old?.dispose();

    const next = await BUILDERS[id](ctx);
    studyId = id;
    unsubscribe.push(
      next.world.on('nanDetected', (e) => {
        nanResets++;
        console.warn(`[mecanique] solver produced non-finite values at t=${e.simTime.toFixed(3)} s — rebuilding the study.`);
        void setStudy(studyId);
      }),
      next.world.on('deviceLost', (e) => {
        running = false;
        showMessage(`GPU device was lost (${e.reason}). Reload the page to restart the bench.`);
      }),
    );
    if (!keepCamera) {
      camera.position.set(...next.view.position);
      controls.target.set(...next.view.target);
      controls.minDistance = next.view.minDistance;
      controls.maxDistance = next.view.maxDistance;
      controls.update();
    }
    applyClay();
    syncHud(next);
    // first skin pass + pipeline compilation happen before the study becomes live: no first-frame hitch
    const enc = device.createCommandEncoder({ label: 'mecanique-init-skin' });
    for (const v of next.softVisuals) for (let slot = 0; slot < HISTORY; slot++) v.capture(slot, enc);
    device.queue.submit([enc.finish()]);
    await renderer.compileAsync(scene, camera);
    frameStamp = 0;
    snapStamp = 0;
    holdStamp = 0;
    holdStep = 0;
    lagAvg = 2;
    stampStep.fill(-1);
    stampTime.fill(-1);
    resetGovernor();
    prev = performance.now();
    lastInteraction = prev;
    study = next;
    ready = true;
  }

  /** Serialised: overlapping calls queue up, and the loop never touches a world that is being torn down. */
  function setStudy(id: string): Promise<void> {
    if (!(STUDY_IDS as readonly string[]).includes(id)) return Promise.reject(new Error(`Unknown study "${id}"`));
    const keepCamera = id === studyId && study !== null;
    queue = queue.then(() => load(id as StudyId, keepCamera)).catch((err: unknown) => {
      console.warn('[mecanique] study failed to load', err);
      showMessage(`Could not build the ${id} study: ${err instanceof Error ? err.message.replace(/error/gi, 'problem') : String(err)}`);
    });
    return queue;
  }

  // ── HUD ───────────────────────────────────────────────────────────────────
  const studyButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('#studies button'));
  const scoped = Array.from(document.querySelectorAll<HTMLElement>('[data-for]'));
  const liftEl = document.getElementById('lift') as HTMLInputElement;
  const gripEl = document.getElementById('grip') as HTMLInputElement;
  const firmEl = document.getElementById('firmness') as HTMLInputElement;
  const liftVal = document.getElementById('lift-val')!;
  const gripVal = document.getElementById('grip-val')!;
  const firmVal = document.getElementById('firmness-val')!;
  const autoBtn = document.getElementById('auto-btn') as HTMLButtonElement;
  const pauseBtn = document.getElementById('pause-btn') as HTMLButtonElement;

  const fromSlider = (el: HTMLInputElement, range: readonly [number, number]) => range[0] + (Number(el.value) / 1000) * (range[1] - range[0]);
  const toSlider = (v: number, range: readonly [number, number]) => String(Math.round(((v - range[0]) / (range[1] - range[0])) * 1000));

  function syncHud(s: Study): void {
    for (const b of studyButtons) b.classList.toggle('on', b.dataset.study === s.id);
    for (const el of scoped) el.hidden = el.dataset.for !== s.id;
    if (s.grasp) {
      s.grasp.setFirmness(Number(firmEl.value) * 1000);
      autoBtn.classList.toggle('on', s.grasp.auto);
    }
  }
  function setAuto(on: boolean): void {
    const g = study?.grasp;
    if (!g) return;
    g.auto = on;
    autoBtn.classList.toggle('on', on);
  }
  function manual(): void {
    const g = study?.grasp;
    if (!g) return;
    g.liftGoal = fromSlider(liftEl, g.liftRange);
    g.gripGoal = fromSlider(gripEl, g.gripRange);
    setAuto(false);
  }
  function refreshReadouts(): void {
    const g = study?.grasp;
    if (!g) return;
    if (g.auto) {
      liftEl.value = toSlider(g.lift, g.liftRange);
      gripEl.value = toSlider(g.grip, g.gripRange);
    }
    liftVal.textContent = `${g.lift >= 0 ? '+' : '−'}${Math.abs(g.lift * 1000).toFixed(0)} mm`;
    gripVal.textContent = `${(g.grip * 1000).toFixed(0)} mm`;
  }
  liftEl.addEventListener('input', manual);
  gripEl.addEventListener('input', manual);
  firmEl.addEventListener('input', () => {
    firmVal.textContent = `${firmEl.value} kPa`;
    study?.grasp?.setFirmness(Number(firmEl.value) * 1000);
  });
  autoBtn.addEventListener('click', () => { lastInteraction = performance.now(); setAuto(!(study?.grasp?.auto ?? false)); });
  document.getElementById('impulse-btn')!.addEventListener('click', () => { lastInteraction = performance.now(); study?.impulse?.(); });
  document.getElementById('drop-btn')!.addEventListener('click', () => { lastInteraction = performance.now(); study?.drop?.(); });
  document.getElementById('reset-btn')!.addEventListener('click', () => { lastInteraction = performance.now(); void setStudy(studyId); });
  pauseBtn.addEventListener('click', () => setPaused(!paused));
  for (const b of studyButtons) b.addEventListener('click', () => void setStudy(b.dataset.study ?? 'grasp'));
  function setPaused(p: boolean): void {
    paused = p;
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    pauseBtn.classList.toggle('on', paused);
  }
  window.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement) return;
    if (ev.key === 'p' || ev.key === 'P') setPaused(!paused);
    else if (ev.key === 'r' || ev.key === 'R') void setStudy(studyId);
    else if (ev.key >= '1' && ev.key <= '3') void setStudy(STUDY_IDS[Number(ev.key) - 1]);
  });

  // ── pointer pick-up (studies that expose `grab`) ──────────────────────────
  // Registered in the capture phase so a successful pick can switch OrbitControls off before it
  // sees the event. The hold point follows the pointer on a camera-facing plane through the point
  // where the object was picked.
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const dragPlane = new THREE.Plane();
  const dragPoint = new THREE.Vector3();
  const dragOffset = new THREE.Vector3();
  const camDir = new THREE.Vector3();
  const pickTmpWorld = new THREE.Vector3();
  const pickTmpNdc = new THREE.Vector3();
  let dragPointer = -1;
  function aim(ev: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
  }
  function pickGrabTarget(ev: PointerEvent, targets: readonly THREE.Object3D[]): THREE.Intersection | null {
    aim(ev);
    const hits = raycaster.intersectObjects(targets as THREE.Object3D[], true);
    if (hits.length > 0) return hits[0];
    // Thin swinging links (e.g. 42 mm brass rods) can move several pixels during click press;
    // allow a tight 22 CSS-pixel screen-space pick tolerance while keeping open background free for OrbitControls.
    const rect = canvas.getBoundingClientRect();
    let bestD2 = 22 * 22;
    let bestObj: THREE.Object3D | null = null;
    const bestPt = new THREE.Vector3();
    for (let i = 0; i < targets.length; i++) {
      const t = targets[i];
      t.getWorldPosition(pickTmpWorld);
      pickTmpNdc.copy(pickTmpWorld).project(camera);
      if (pickTmpNdc.z < -1 || pickTmpNdc.z > 1) continue;
      const sx = rect.left + ((pickTmpNdc.x + 1) / 2) * rect.width;
      const sy = rect.top + ((1 - pickTmpNdc.y) / 2) * rect.height;
      const dx = ev.clientX - sx;
      const dy = ev.clientY - sy;
      const d2 = dx * dx + dy * dy;
      if (d2 <= bestD2) {
        bestD2 = d2;
        bestObj = t;
        bestPt.copy(pickTmpWorld);
      }
    }
    if (!bestObj) return null;
    return { object: bestObj, point: bestPt, distance: camera.position.distanceTo(bestPt) } as THREE.Intersection;
  }
  function endDrag(): void {
    if (dragPointer < 0) return;
    study?.grab?.end();
    if (canvas.hasPointerCapture(dragPointer)) canvas.releasePointerCapture(dragPointer);
    dragPointer = -1;
    controls.enabled = true;
    canvas.style.cursor = '';
  }
  canvas.addEventListener('pointerdown', (ev) => {
    const g = study?.grab;
    if (!g || ev.button !== 0 || dragPointer >= 0 || paused) return;
    const hit = pickGrabTarget(ev, g.targets);
    if (!hit) return;
    controls.enabled = false;
    dragPointer = ev.pointerId;
    canvas.setPointerCapture(ev.pointerId);
    canvas.style.cursor = 'grabbing';
    camera.getWorldDirection(camDir);
    dragPlane.setFromNormalAndCoplanarPoint(camDir, hit.point);
    g.anchor(dragOffset, hit).sub(hit.point); // keeps the hold point where it is at the moment of the pick
    g.begin(hit);
  }, { capture: true });
  canvas.addEventListener('pointermove', (ev) => {
    const g = study?.grab;
    if (!g) return;
    if (dragPointer === ev.pointerId) {
      aim(ev);
      if (raycaster.ray.intersectPlane(dragPlane, dragPoint)) g.move(dragPoint.add(dragOffset));
    } else if (dragPointer < 0 && ev.buttons === 0) {
      canvas.style.cursor = pickGrabTarget(ev, g.targets) !== null ? 'grab' : '';
    }
  });
  canvas.addEventListener('pointerup', (ev) => { if (ev.pointerId === dragPointer) endDrag(); });
  canvas.addEventListener('pointercancel', (ev) => { if (ev.pointerId === dragPointer) endDrag(); });
  canvas.addEventListener('lostpointercapture', (ev) => { if (ev.pointerId === dragPointer) endDrag(); });

  // ── resize ────────────────────────────────────────────────────────────────
  function onResize(): void {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.fov = camera.aspect < 1 ? 30 / Math.max(0.55, camera.aspect) : 30;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  window.addEventListener('resize', onResize);
  onResize();

  // ── rigid ↔ deformable visual coherence ───────────────────────────────────
  // Rigid poses arrive through the non-blocking readback ring a few frames after they are solved;
  // deformable skins are available on the GPU immediately. To show both at the same simulated
  // instant:
  //  • `world.getStats()` reports `rigidReadbackStepCount` and `rigidReadbackSimTime`, the exact
  //    simulation step and time of the rigid snapshot currently in hand (no dummy body needed);
  //  • each advance's deformable skin is captured into its own GPU history slot (`SoftVisual`);
  //  • each frame shows the history slot `delay` advances back — `delay` tracks the measured ring
  //    latency — and nudges the rigid poses across the small remaining gap (≈ ±1 frame) with the
  //    snapshot's own velocities.
  const STAMPS = 64;
  const stampStep = new Float64Array(STAMPS).fill(-1);
  const stampTime = new Float64Array(STAMPS).fill(-1);
  let frameStamp = 0; // number of the last completed advance
  let snapStamp = 0; // advance number corresponding to `rigidReadbackStepCount`
  let lagAvg = 2; // running mean of (frameStamp − snapStamp), in advances
  const v3: [number, number, number] = [0, 0, 0];
  const w3: [number, number, number] = [0, 0, 0];
  const syncStats = { frames: 0, synced: 0, unknown: 0, held: 0, delay: 0, lagAvg: 0, sumAbsGap: 0, maxAbsGap: 0 };
  // A teleport (`setTransform`) rewrites the CPU pose cache at once, but snapshots taken before it
  // are still in flight and would overwrite it again. `holdStep` is the first solver step that runs
  // after the teleport: until a snapshot at least that new arrives, rigid visuals keep their last
  // pose and the skins stay on pre-teleport slots, then both switch over together.
  let holdStamp = 0;
  let holdStep = 0;

  function syncVisuals(s: Study): void {
    const st = s.world.getStats();
    const snapStep = st.rigidReadbackStepCount;
    const snapTime = st.rigidReadbackSimTime;
    if (snapStep > 0 && frameStamp >= 1) {
      const oldest = Math.max(1, frameStamp - STAMPS + 1);
      for (let k = frameStamp; k >= oldest; k--) {
        const recStep = stampStep[k % STAMPS];
        if (recStep > 0 && recStep <= snapStep) {
          snapStamp = k;
          break;
        }
      }
    }
    syncStats.frames++;
    if (snapStamp >= 1) lagAvg += (frameStamp - snapStamp - lagAvg) * 0.04;
    const delay = Math.min(HISTORY - 2, Math.max(0, Math.round(lagAvg)));
    let shown = Math.max(1, frameStamp - delay);
    const held = holdStep > 0 && snapStep < holdStep;
    if (holdStep > 0) {
      if (held) shown = Math.max(1, frameStamp - (HISTORY - 2), Math.min(shown, holdStamp - 1));
      else if (shown >= holdStamp) { holdStamp = 0; holdStep = 0; }
      else shown = holdStamp;
    }
    if (!held) for (let i = 0; i < s.rigidBindings.length; i++) s.rigidBindings[i].update();
    if (frameStamp >= 1) {
      const slot = shown % HISTORY;
      for (let i = 0; i < s.softVisuals.length; i++) s.softVisuals[i].show(slot);
    }
    syncStats.delay = delay;
    syncStats.lagAvg = lagAvg;
    if (held) {
      syncStats.held++;
      return;
    }
    if (snapStep <= 0 || frameStamp < 1 || stampTime[shown % STAMPS] < 0) {
      syncStats.unknown++;
      return;
    }
    // gap > 0: the snapshot is older than the skin being shown; gap < 0: it is newer
    const gap = Math.min(0.1, Math.max(-0.1, stampTime[shown % STAMPS] - snapTime));
    syncStats.synced++;
    const absGap = Math.abs(gap);
    syncStats.sumAbsGap += absGap;
    if (absGap > syncStats.maxAbsGap) syncStats.maxAbsGap = absGap;
    if (absGap < 1e-6) return;
    for (let i = 0; i < s.rigidBindings.length; i++) {
      const b = s.rigidBindings[i];
      const t = b.target;
      b.body.getLinearVelocity(v3);
      b.body.getAngularVelocity(w3);
      t.position.x += v3[0] * gap; t.position.y += v3[1] * gap; t.position.z += v3[2] * gap;
      // q ← normalise(q + ½·gap·(ω ⊗ q)), ω in the world frame
      const q = t.quaternion;
      const h = 0.5 * gap;
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      q.set(
        qx + h * (w3[0] * qw + w3[1] * qz - w3[2] * qy),
        qy + h * (w3[1] * qw + w3[2] * qx - w3[0] * qz),
        qz + h * (w3[2] * qw + w3[0] * qy - w3[1] * qx),
        qw - h * (w3[0] * qx + w3[1] * qy + w3[2] * qz),
      ).normalize();
    }
  }

  function notifyTeleport(): void {
    holdStamp = frameStamp + 1;
    holdStep = (study?.world.stepCount ?? 0) + 1;
  }

  // ── substep governor ──────────────────────────────────────────────────────
  // The verified solver settings (fixed dt, 8 deformable + 10 rigid iterations) are never altered.
  // What adapts is how much simulated time each frame asks for: if the GPU cannot finish
  // `MAX_SUBSTEPS` substeps inside a display refresh, frames would queue up, so the per-frame
  // request is trimmed until the frame rate recovers. The picture stays smooth and the simulation
  // runs in slow motion by the reported real-time factor instead of stuttering.
  const governor = {
    cap: MAX_SUBSTEPS,
    refresh: 1 / 60, // best windowed frame interval seen so far (≈ display refresh)
    winFrames: 0,
    winTime: 0,
    good: 0,
    hold: 4, // good windows required before trying one more substep
    frozen: 0, // windows to leave the cap alone (render-bound machine)
    settle: 0, // windows to wait after a change while queued frames drain
    before: 0, // frame interval just before the last trim, to check the trim actually helped
    simAdvanced: 0,
    wall: 0,
    realTimeFactor: 1,
  };
  function resetGovernor(): void {
    governor.cap = MAX_SUBSTEPS;
    governor.winFrames = 0;
    governor.winTime = 0;
    governor.good = 0;
    governor.hold = 4;
    governor.frozen = 0;
    governor.settle = 1;
    governor.before = 0;
    governor.simAdvanced = 0;
    governor.wall = 0;
    governor.realTimeFactor = 1;
  }
  function govern(rawDt: number): void {
    const g = governor;
    g.winFrames++;
    g.winTime += rawDt;
    if (g.winFrames < 30) return;
    const avg = g.winTime / g.winFrames;
    g.realTimeFactor = g.wall > 0 ? g.simAdvanced / g.wall : 1;
    g.winFrames = 0; g.winTime = 0; g.simAdvanced = 0; g.wall = 0;
    if (avg < g.refresh) g.refresh = avg;
    if (g.frozen > 0) { g.frozen--; return; }
    if (g.settle > 0) { g.settle--; return; }
    if (g.before > 0) {
      // a trim that did not shorten the frame means rendering, not the solver, is the limit: undo it
      const helped = avg < g.before * 0.95;
      g.before = 0;
      if (!helped) { g.cap = Math.min(MAX_SUBSTEPS, g.cap + 1); g.frozen = 20; return; }
    }
    if (avg > g.refresh * 1.2) {
      if (g.cap > 2) {
        // frames snap to whole refresh intervals, so trim in proportion to the overrun, not one at a time
        g.before = avg;
        g.cap = Math.max(2, Math.min(g.cap - 1, Math.floor((g.cap * g.refresh) / avg)));
        g.hold = Math.min(256, g.hold * 2);
        g.settle = 3;
      }
      g.good = 0;
    } else if (avg <= g.refresh * 1.05 && g.cap < MAX_SUBSTEPS && ++g.good >= g.hold) {
      g.cap++;
      g.good = 0;
      g.settle = 1;
    }
  }

  // ── first study, then the loop ────────────────────────────────────────────
  const requested = new URLSearchParams(location.search).get('study');
  await setStudy(requested && (STUDY_IDS as readonly string[]).includes(requested) ? requested : 'grasp');
  renderer.render(scene, camera);
  veil?.classList.add('gone');

  prev = performance.now();
  let frame = 0;
  let fpsFrames = 0;
  let fpsTime = prev;
  let fps = 0;
  lastInteraction = prev;
  canvas.addEventListener('pointerdown', () => { lastInteraction = performance.now(); });
  canvas.addEventListener('wheel', () => { lastInteraction = performance.now(); }, { passive: true });

  function loop(now: number): void {
    if (!running) return;
    const rawDt = (now - prev) / 1000;
    const dt = Math.min(0.05, rawDt);
    prev = now;
    const s = study;
    if (s && !paused) {
      const world = s.world;
      syncVisuals(s);
      s.preStep(world.simTime, dt);
      frameStamp++;
      const before = world.simTime;
      world.advance(Math.min(dt, (governor.cap + 0.25) * world.fixedDt));
      governor.simAdvanced += world.simTime - before;
      governor.wall += rawDt;
      govern(rawDt);
      stampStep[frameStamp % STAMPS] = world.stepCount;
      stampTime[frameStamp % STAMPS] = world.simTime;
      // capture this advance's deformable state into its history slot (GPU-to-GPU, no readback)
      const enc = device.createCommandEncoder({ label: 'mecanique-skin' });
      const slot = frameStamp % HISTORY;
      for (let i = 0; i < s.softVisuals.length; i++) s.softVisuals[i].capture(slot, enc);
      device.queue.submit([enc.finish()]);
    }

    const idle = dragPointer < 0 && (now - lastInteraction) / 1000 > 6;
    controls.autoRotate = idle;
    controls.autoRotateSpeed = 0.35 * Math.sin(now * 0.00008);
    controls.update(dt);
    renderer.render(scene, camera);

    frame++;
    if (frame % 6 === 0) refreshReadouts();
    fpsFrames++;
    if (now - fpsTime > 500) {
      fps = (fpsFrames * 1000) / (now - fpsTime);
      fpsFrames = 0;
      fpsTime = now;
      statsEl.textContent = `${fps.toFixed(0)} fps`;
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  // ── debug hook for automated checks ───────────────────────────────────────
  window.__mecanique = {
    get ready() { return ready; },
    get study() { return studyId; },
    setStudy,
    simTime: () => study?.world.simTime ?? 0,
    /** Simulated rigid bodies and joints. */
    rigidStats: () => {
      const st = study?.world.getStats();
      return { rigidBodyCount: st?.rigidBodyCount ?? 0, jointCount: st?.jointCount ?? 0 };
    },
    diagnostics: (): Promise<WorldDiagnostics> => {
      if (!study) return Promise.reject(new Error('no study loaded'));
      return study.world.readDiagnostics();
    },
    bindingModes: () => study?.softVisuals.map((v) => v.mode) ?? [],
    bodyTelemetry: (): Promise<BodyTelemetry[]> => study?.world.readTelemetry() ?? Promise.resolve([]),
    clothMeshes: () =>
      Promise.all(
        (study?.clothMeshes ?? []).map(async ({ body, triangles }) => ({
          label: body.label,
          positions: Array.from(await body.readPositions()),
          triangles: Array.from(triangles),
        })),
      ),
    rigidStates: () => Promise.all((study?.rigidBindings ?? []).map(async (b) => ({ label: b.body.label, ...(await b.body.readState()) }))),
    /** World-space visual pose currently shown for each bound rigid body. */
    rigidVisuals: () => (study?.rigidBindings ?? []).map((b) => ({ label: b.body.label, position: b.target.position.toArray(), quaternion: b.target.quaternion.toArray() })),
    telemetry: () => ({ fps, pixelRatio: renderer.getPixelRatio(), triangles: triangleCount(scene), substepCap: governor.cap, realTimeFactor: governor.realTimeFactor, governor: { ...governor }, ...study?.world.getStats() }),
    syncStats: () => ({ ...syncStats }),
    gpuErrors,
    nanResets: () => nanResets,
    world: () => study?.world,
    grasp: () => study?.grasp,
    /** Client-pixel position of the pick-up hold point (for pointer-driven tests). */
    grabPoint: () => {
      const g = study?.grab;
      if (!g) return null;
      scene.updateMatrixWorld();
      camera.updateMatrixWorld();
      const p = g.anchor(new THREE.Vector3()).project(camera);
      const rect = canvas.getBoundingClientRect();
      return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height };
    },
    grabbing: () => dragPointer >= 0,
    setAuto,
    impulse: () => { lastInteraction = performance.now(); study?.impulse?.(); },
    drop: () => { lastInteraction = performance.now(); study?.drop?.(); },
    setPaused,
    camera,
    controls,
    scene,
  };

  window.addEventListener('pagehide', () => {
    running = false;
    study?.dispose();
    controls.dispose();
    studio.dispose();
    mats.dispose();
    renderer.dispose();
  });
}

main().catch((err: unknown) => {
  console.warn('[mecanique] initialisation failed', err);
  const msg = err instanceof Error ? err.message : String(err);
  showMessage(`Could not start the simulation: ${msg.replace(/error/gi, 'problem')}`);
  veil?.classList.add('gone');
});

/**
 * Gelée — a soft-matter patisserie counter.
 *
 * Four volumetric desserts (Stable Neo-Hookean tet cages with Tet-DAT inversion guard and
 * rotation-invariant Rayleigh strain damping, NeDO solver on the shared WebGPU device) sit on a
 * brass-gallery cake stand. Each cage drives a dense watertight render skin through barycentric
 * embedding (`syncNormals: true`), updating deformed positions and smooth normals directly on GPU.
 */

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  SoftBodyPresets,
  buildTetTopology,
  createWorld,
  type BodyReadbackStream,
  type Collider,
  type GrabHandle,
  type QuatTuple,
  type SoftBody,
  type SoftBodyMaterial,
  type Vec3Tuple,
  type World,
  type WorldDiagnostics,
} from '../../src/index.ts';
import { createThreeBinding, getWebGPUDevice, type ThreeBinding } from '../../src/three/index.ts';
import {
  buildCubeCage,
  buildCubeVisual,
  buildSkin,
  cageMass,
  finalizeCage,
  perTet,
  type Cage,
  type CageReport,
  type DomeParams,
  type EntremetParams,
  type GumdropParams,
  ENTREMET_BISCUIT_V,
  buildDomeVisual,
  buildEntremetVisual,
  buildGumdropVisual,
  buildLatheCage,
  domeSolid,
  entremetSolid,
  gumdropSolid,
  type CubeParams,
} from './desserts.ts';
import {
  createLayeredJellyMaterial,
  createMarshmallowMaterial,
  createMirrorGlazeMaterial,
  createSugaredGumdropMaterial,
} from './materials.ts';
import { STAND, buildStage, type Stage } from './stage.ts';

// ── constants ─────────────────────────────────────────────────────────────────

const FIXED_DT = 1 / 300;
const MAX_SUBSTEPS = 5;
const REST_GAP = 0.0024; // contact barrier: bodies settle this far above a collider
const DROP_LIFT = 0.014; // "re-plate" drop height
const JOLT_DURATION = 0.22;
const JOLT_HEIGHT = 0.02;

interface Dessert {
  readonly label: string;
  readonly body: SoftBody;
  readonly baseMaterial: SoftBodyMaterial;
  readonly mesh: THREE.Mesh;
  readonly binding: ThreeBinding;
  readonly stream: BodyReadbackStream;
  readonly cage: Cage;
  readonly cageReport: CageReport;
  readonly surfaceVerts: Uint32Array;
  readonly mass: number;
  readonly cache: Float32Array; // non-blocking streamed CPU snapshot for synchronous picking
  readonly fresh: Float32Array; // exact snapshot taken at grab time
  readonly visualVerts: number;
  readonly exterior: number;
}

declare global {
  interface Window {
    __gelee?: Record<string, unknown>;
  }
}

const statsEl = document.getElementById('stats')!;
const veil = document.getElementById('veil');
const noteEl = document.getElementById('panel-msg');
const panelEl = document.getElementById('panel') as HTMLDetailsElement | null;
// start with the settings panel folded on phone-sized screens
if (panelEl && window.innerWidth < 560) panelEl.open = false;

/** Status / failure messages live inside the settings panel (the FPS badge only ever shows a rate). */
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

  // ── renderer / scene ──────────────────────────────────────────────────────
  const renderer = new THREE.WebGPURenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.92;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.transmitted = true;
  document.body.appendChild(renderer.domElement);
  await renderer.init();

  const maybeDevice = getWebGPUDevice(renderer);
  if (!maybeDevice) {
    showMessage('This renderer did not start on WebGPU — Gelée needs a WebGPU-capable browser.');
    veil?.classList.add('gone');
    return;
  }
  const device: GPUDevice = maybeDevice;

  const world: World = await createWorld({
    device,
    precision: 'auto',
    fixedDt: FIXED_DT,
    solverIterations: 5,
    maxSubsteps: MAX_SUBSTEPS,
    contact: {
      dat: true,
      selfContact: true,
      queryRadius: 0.012,
      refreshMode: 'dat-exact',
      tetInversionGuard: true,
    },
    sleeping: {
      enabled: true,
      speedThreshold: 0.002,
      quietTime: 1.5,
    },
  });
  await world.warmPipelines(['tet', 'selfContact', 'skinning', 'telemetry']);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, window.innerWidth / window.innerHeight, 0.02, 12);
  const stage: Stage = buildStage(renderer, scene);

  // ── colliders ─────────────────────────────────────────────────────────────
  const [hx, hy, hz] = STAND.trayHalf;
  const lipT = STAND.lipThick;
  const lipHalfY = 0.056;
  const lipCenterY = STAND.trayTop + 0.034;
  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.7, label: 'counter' });
  // static outer bounds so nothing can leave the frame, even in low gravity
  world.addCollider({ type: 'plane', normal: [1, 0, 0], offset: -0.62, friction: 0.3, label: 'bound-x-' });
  world.addCollider({ type: 'plane', normal: [-1, 0, 0], offset: -0.62, friction: 0.3, label: 'bound-x+' });
  world.addCollider({ type: 'plane', normal: [0, 0, 1], offset: -0.5, friction: 0.3, label: 'bound-z-' });
  world.addCollider({ type: 'plane', normal: [0, 0, -1], offset: -0.5, friction: 0.3, label: 'bound-z+' });
  world.addCollider({ type: 'plane', normal: [0, -1, 0], offset: -0.55, friction: 0.3, label: 'ceiling' });

  const trayLocal = new THREE.Vector3(0, STAND.trayTop - hy, 0);
  const trayCol = world.addCollider({
    type: 'box', center: [0, trayLocal.y, 0], halfExtents: [hx + 0.002, hy, hz + 0.002], friction: 0.75, label: 'tray',
  });
  // Invisible containment walls whose inner faces line up with the visible brass rim; they rise
  // well above it so low-gravity floats and jolts stay on the stand.
  const lipDefs: { local: THREE.Vector3; half: Vec3Tuple }[] = [
    { local: new THREE.Vector3(hx + STAND.wallOffset - 0.003 + lipT, lipCenterY, 0), half: [lipT, lipHalfY, hz + 0.03] },
    { local: new THREE.Vector3(-(hx + STAND.wallOffset - 0.003 + lipT), lipCenterY, 0), half: [lipT, lipHalfY, hz + 0.03] },
    { local: new THREE.Vector3(0, lipCenterY, hz + STAND.wallOffset - 0.003 + lipT), half: [hx + 0.03, lipHalfY, lipT] },
    { local: new THREE.Vector3(0, lipCenterY, -(hz + STAND.wallOffset - 0.003 + lipT)), half: [hx + 0.03, lipHalfY, lipT] },
  ];
  const lipCols: Collider[] = lipDefs.map((d, i) =>
    world.addCollider({
      type: 'box', center: [d.local.x, d.local.y, d.local.z], halfExtents: d.half, friction: 0.4, label: `lip-${i}`,
    }),
  );
  // ── desserts ─────────────────────────────────────────────────────────────
  const floorY = STAND.trayTop + REST_GAP + DROP_LIFT;
  const desserts: Dessert[] = [];
  let solverGroup = 0;

  function addDessert(spec: {
    label: string;
    cage: Cage;
    visual: THREE.BufferGeometry;
    material: THREE.Material;
    physics: SoftBodyMaterial;
    tetStiffnessScale?: Float32Array;
    tetDensity?: Float32Array;
  }): Dessert {
    const cageReport = finalizeCage(spec.cage);
    if (!cageReport.valid) throw new Error(`${spec.label}: tet cage failed validation`);
    const physics: SoftBodyMaterial = {
      ...spec.physics,
      contactRadius: spec.physics.contactRadius ?? REST_GAP,
    };
    // Keep selfContact enabled so deep fingertip dimples on soft jelly crowns cannot self-penetrate.
    const body = world.addSoftBody({
      positions: spec.cage.positions,
      tetrahedra: spec.cage.tetrahedra,
      material: physics,
      tetStiffnessScale: spec.tetStiffnessScale,
      tetDensity: spec.tetDensity,
      selfContact: true,
      solverGroup: solverGroup++,
      label: spec.label,
    });
    const skin = buildSkin(spec.visual, spec.cage);
    const mesh = new THREE.Mesh(skin.geometry, spec.material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.name = spec.label;
    scene.add(mesh);
    // Single GPU binding skins both deformed positions and smooth deformed normals directly into geometry!
    const binding = createThreeBinding({
      renderer,
      world,
      body,
      mesh,
      embedding: skin.embedding,
      syncNormals: true,
      normalMode: 'recompute',
    });
    const stream = body.createReadbackStream();
    const topo = buildTetTopology(spec.cage.positions, spec.cage.tetrahedra);
    const cache = new Float32Array(spec.cage.positions);
    const d: Dessert = {
      label: spec.label,
      body,
      baseMaterial: { ...physics },
      mesh,
      binding,
      stream,
      cage: spec.cage,
      cageReport,
      surfaceVerts: topo.surfaceVertexIds,
      mass: cageMass(spec.cage, spec.tetDensity ?? physics.density),
      cache,
      fresh: new Float32Array(body.vertexCount * 3),
      visualVerts: (skin.geometry.getAttribute('position') as THREE.BufferAttribute).count,
      exterior: skin.embedding.exteriorCount,
    };
    desserts.push(d);
    return d;
  }

  // Hero: a two-tier jelly mould — scalloped panna cotta under a twisted rose crown — graded
  // from a firm base to a wobbly top.
  const dome: DomeParams = { R0: 0.062, H: 0.118, base: [-0.06, floorY, -0.035], cells: [7, 9], layerV: 0.46 };
  const domeCage = buildLatheCage(domeSolid(dome));
  const smooth01 = (a: number, b: number, x: number) => {
    const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  addDessert({
    label: 'rose panna cotta',
    cage: domeCage,
    visual: buildDomeVisual(dome, domeCage),
    material: createLayeredJellyMaterial({
      center: new THREE.Vector3(dome.base[0], 0, dome.base[2]),
      layerY: dome.base[1] + dome.H * (dome.layerV + 0.012),
    }),
    physics: {
      ...SoftBodyPresets.jelly,
      youngModulus: 46_000,
      poissonRatio: 0.44,
      friction: 0.75,
      dampingRate: 0.12,
      strainDamping: 0.0012,
    },
    tetStiffnessScale: perTet(domeCage, (_x, y) => 1 - 0.64 * smooth01(0.22, 0.95, (y - dome.base[1]) / dome.H)),
  });

  // Apricot pâte-de-fruit gumdrop: stiff, dense core inside a soft sugared shell.
  const gum: GumdropParams = { R0: 0.035, H: 0.042, base: [0.108, floorY, 0.062] };
  const gumCage = buildLatheCage(gumdropSolid(gum));
  const coreW = (x: number, y: number, z: number) => {
    const r = Math.hypot(x - gum.base[0], (y - gum.base[1] - gum.H * 0.38) / 0.75, z - gum.base[2]) / gum.R0;
    return 1 - smooth01(0.42, 0.72, r);
  };
  addDessert({
    label: 'apricot gumdrop',
    cage: gumCage,
    visual: buildGumdropVisual(gum, gumCage),
    material: createSugaredGumdropMaterial(),
    physics: {
      density: 1150,
      youngModulus: 50_000,
      poissonRatio: 0.45,
      friction: 0.85,
      clothFriction: 0.8,
      lameShift: true,
      dampingRate: 0.15,
      strainDamping: 0.0016,
    },
    tetStiffnessScale: perTet(gumCage, (x, y, z) => 1 + 5 * coreW(x, y, z)),
    tetDensity: perTet(gumCage, (x, y, z) => 1100 + 450 * coreW(x, y, z)),
  });

  // Mirror-glaze berry entremet on a sablé disc: firm gel, glossy, bounces back quickly.
  const ent: EntremetParams = { R0: 0.046, H: 0.037, base: [0.095, floorY, -0.052] };
  const entCage = buildLatheCage(entremetSolid(ent));
  addDessert({
    label: 'berry mirror glaze',
    cage: entCage,
    visual: buildEntremetVisual(ent, entCage),
    material: createMirrorGlazeMaterial({
      center: new THREE.Vector3(ent.base[0], ent.base[1], ent.base[2]),
      biscuitTop: ent.base[1] + ent.H * ENTREMET_BISCUIT_V,
      wellY: ent.base[1] + ent.H * 0.7,
    }),
    physics: {
      ...SoftBodyPresets.firmGel,
      dampingRate: 0.12,
      strainDamping: 0.0008,
    },
  });

  // Guimauve: a hand-cut marshmallow square — foam, matte, slow to recover.
  const cube: CubeParams = { half: [0.026, 0.022, 0.026], center: [-0.042, floorY + 0.022, 0.076], cells: 5, exponent: 3.4, yaw: 0.38 };
  addDessert({
    label: 'vanilla guimauve',
    cage: buildCubeCage(cube),
    visual: buildCubeVisual(cube, 0.96),
    material: createMarshmallowMaterial(),
    physics: {
      ...SoftBodyPresets.foam,
      dampingRate: 0.3,
      strainDamping: 0.0045,
    },
  });

  // ── validation views (?view=clay): single-sided neutral clay (uses GPU-updated smooth normals) ──
  const viewMode = new URLSearchParams(location.search).get('view');
  if (viewMode === 'clay') {
    const clay = new THREE.MeshStandardNodeMaterial({ color: 0xb8b8b8, roughness: 0.65, side: THREE.FrontSide });
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      const mat = o.material as THREE.Material | THREE.Material[];
      if (!Array.isArray(mat) && mat.visible === false) return;
      o.material = clay;
    });
  }

  // ── controls & camera ─────────────────────────────────────────────────────
  const canvas = renderer.domElement;
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  // NOTE: registered before OrbitControls so a dessert grab can disable orbiting synchronously.
  canvas.addEventListener('pointerdown', onPointerDown);
  const controls = new OrbitControls(camera, canvas);
  camera.position.set(0.27, 0.36, 0.6);
  controls.target.set(-0.005, 0.185, 0.0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minDistance = 0.32;
  controls.maxDistance = 1.5;
  controls.minPolarAngle = 0.28;
  controls.maxPolarAngle = 1.36;
  controls.enablePan = false;
  controls.rotateSpeed = 0.6;
  controls.zoomSpeed = 0.7;
  controls.update();

  // ── kinematic choreography ────────────────────────────────────────────────
  let simClock = 0; // seconds of simulated time since (re)plating
  let joltStart = -10;
  let joltDir = 1;
  let autoJoltDone = false;
  const standPos = new THREE.Vector3();
  const standQuat = new THREE.Quaternion();
  const standEuler = new THREE.Euler();
  const tmpV = new THREE.Vector3();
  const posTuple: [number, number, number] = [0, 0, 0];
  const quatTuple: [number, number, number, number] = [0, 0, 0, 1];
  function computeStandPose(t: number): void {
    // The stand is still unless jolted, so the desserts can come fully to rest.
    let rx = 0;
    let rz = 0;
    let y = 0;
    const s = (t - joltStart) / JOLT_DURATION;
    if (s > 0 && s < 1) {
      const pulse = Math.sin(Math.PI * s) ** 2;
      y += JOLT_HEIGHT * pulse;
      rz += joltDir * 0.02 * pulse;
      rx += 0.012 * pulse;
    }
    standEuler.set(rx, 0, rz);
    standQuat.setFromEuler(standEuler);
    standPos.set(0, y, 0);
  }

  function applyKinematics(t: number): void {
    computeStandPose(t);
    tmpV.copy(trayLocal).applyQuaternion(standQuat).add(standPos);
    posTuple[0] = tmpV.x; posTuple[1] = tmpV.y; posTuple[2] = tmpV.z;
    quatTuple[0] = standQuat.x; quatTuple[1] = standQuat.y; quatTuple[2] = standQuat.z; quatTuple[3] = standQuat.w;
    trayCol.setTransform(posTuple, quatTuple as QuatTuple);
    for (let i = 0; i < lipCols.length; i++) {
      tmpV.copy(lipDefs[i].local).applyQuaternion(standQuat).add(standPos);
      posTuple[0] = tmpV.x; posTuple[1] = tmpV.y; posTuple[2] = tmpV.z;
      lipCols[i].setTransform(posTuple, quatTuple);
    }
  }

  function syncVisualKinematics(): void {
    stage.standGroup.position.copy(standPos);
    stage.standGroup.quaternion.copy(standQuat);
  }

  function jolt(): void {
    const s = (simClock - joltStart) / JOLT_DURATION;
    if (s > 0 && s < 1.4) return; // let the previous bump finish
    joltStart = simClock + FIXED_DT;
    joltDir = -joltDir;
    world.wakeAll();
    pulseButton('jolt-btn');
  }

  // ── grab interaction ──────────────────────────────────────────────────────
  interface ActiveGrab {
    pointerId: number;
    dessert: Dessert;
    vertex: number;
    handles: GrabHandle[];
    offsets: Float32Array;
    anchor: THREE.Vector3;
    plane: THREE.Plane;
    cancelled: boolean;
    ready: boolean;
  }
  let grab: ActiveGrab | null = null;
  let cacheValid = true;
  let downInfo: { x: number; y: number; t: number; id: number } | null = null;
  const targetTuple: [number, number, number] = [0, 0, 0];
  const dragPoint = new THREE.Vector3();
  const camDir = new THREE.Vector3();

  function refreshCache(schedule: boolean): void {
    if (world.isDisposed) return;
    for (const d of desserts) {
      if (d.stream.consumeLatest(d.cache)) cacheValid = true;
      if (schedule) d.stream.scheduleReadback();
    }
  }

  function setRayFromEvent(ev: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
  }

  /** Front-most surface vertex within `radius` of the current ray, using the given snapshots. */
  function pickVertex(source: 'cache' | 'fresh', only?: Dessert): { dessert: Dessert; vertex: number } | null {
    const o = raycaster.ray.origin;
    const dvec = raycaster.ray.direction;
    let best: Dessert | null = null;
    let bestV = -1;
    let bestScore = Infinity;
    for (const d of desserts) {
      if (only && d !== only) continue;
      const P = source === 'cache' ? d.cache : d.fresh;
      for (let k = 0; k < d.surfaceVerts.length; k++) {
        const v = d.surfaceVerts[k];
        const wx = P[v * 3] - o.x, wy = P[v * 3 + 1] - o.y, wz = P[v * 3 + 2] - o.z;
        const t = wx * dvec.x + wy * dvec.y + wz * dvec.z;
        if (t <= 0) continue;
        const d2 = wx * wx + wy * wy + wz * wz - t * t;
        const radius = 0.012 + t * 0.012;
        if (d2 > radius * radius) continue;
        const score = t + Math.sqrt(Math.max(0, d2)) * 2.5;
        if (score < bestScore) { bestScore = score; best = d; bestV = v; }
      }
    }
    return best ? { dessert: best, vertex: bestV } : null;
  }

  function onPointerDown(ev: PointerEvent): void {
    if (ev.button !== 0) return;
    downInfo = { x: ev.clientX, y: ev.clientY, t: performance.now(), id: ev.pointerId };
    if (!cacheValid || grab) return;
    setRayFromEvent(ev);
    const hit = pickVertex('cache');
    if (!hit) return;
    controls.enabled = false;
    canvas.setPointerCapture(ev.pointerId);
    canvas.style.cursor = 'grabbing';
    const g: ActiveGrab = {
      pointerId: ev.pointerId,
      dessert: hit.dessert,
      vertex: hit.vertex,
      handles: [],
      offsets: new Float32Array(0),
      anchor: new THREE.Vector3(),
      plane: new THREE.Plane(),
      cancelled: false,
      ready: false,
    };
    grab = g;
    // Exact positions for the chosen body, then attach a blunt force-capped, damped offset patch
    // so pressing inward depresses a smooth fingertip dimple without stabbing a pinpoint hole.
    void hit.dessert.body.readPositions(hit.dessert.fresh).then(() => {
      if (g.cancelled || world.isDisposed) return;
      const d = g.dessert;
      const P = d.fresh;
      const refined = pickVertex('fresh', d);
      if (refined) g.vertex = refined.vertex;
      const v0 = g.vertex;
      g.anchor.set(P[v0 * 3], P[v0 * 3 + 1], P[v0 * 3 + 2]);
      const patch: number[] = [];
      const R = 0.022;
      for (let k = 0; k < d.surfaceVerts.length; k++) {
        const v = d.surfaceVerts[k];
        const dx = P[v * 3] - g.anchor.x, dy = P[v * 3 + 1] - g.anchor.y, dz = P[v * 3 + 2] - g.anchor.z;
        if (dx * dx + dy * dy + dz * dz <= R * R) patch.push(v);
      }
      if (patch.length === 0) patch.push(v0);
      const kTotal = Math.min(420, Math.max(16, d.mass * 360));
      const fTotal = Math.max(6, d.mass * 48);
      const cTotal = Math.max(0.25, d.mass * 2.5);
      const invN = 1 / patch.length;
      g.offsets = new Float32Array(patch.length * 3);
      for (let i = 0; i < patch.length; i++) {
        const v = patch[i];
        g.offsets[i * 3] = P[v * 3] - g.anchor.x;
        g.offsets[i * 3 + 1] = P[v * 3 + 1] - g.anchor.y;
        g.offsets[i * 3 + 2] = P[v * 3 + 2] - g.anchor.z;
        g.handles.push(d.body.grab(v, [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], {
          stiffness: kTotal * invN,
          maxForce: fTotal * invN,
          damping: cTotal * invN,
        }));
      }
      camera.getWorldDirection(camDir);
      g.plane.setFromNormalAndCoplanarPoint(camDir, g.anchor);
      g.ready = true;
    }).catch((err: unknown) => {
      console.warn('[gelee] grab readback failed', err);
      endGrab();
    });
  }

  function updateGrabTarget(ev: PointerEvent): void {
    if (!grab || !grab.ready) return;
    setRayFromEvent(ev);
    if (!raycaster.ray.intersectPlane(grab.plane, dragPoint)) return;
    // keep the pull within a sensible radius, and allow pressing a little into the tray
    tmpV.subVectors(dragPoint, grab.anchor);
    const maxPull = 0.17;
    if (tmpV.length() > maxPull) tmpV.setLength(maxPull);
    dragPoint.copy(grab.anchor).add(tmpV);
    dragPoint.y = Math.max(dragPoint.y, STAND.trayTop + 0.45 * Math.max(0, grab.anchor.y - STAND.trayTop));
    for (let i = 0; i < grab.handles.length; i++) {
      targetTuple[0] = dragPoint.x + grab.offsets[i * 3];
      targetTuple[1] = dragPoint.y + grab.offsets[i * 3 + 1];
      targetTuple[2] = dragPoint.z + grab.offsets[i * 3 + 2];
      grab.handles[i].setTarget(targetTuple);
    }
  }

  function endGrab(): void {
    if (!grab) return;
    grab.cancelled = true;
    for (const h of grab.handles) h.release();
    if (canvas.hasPointerCapture(grab.pointerId)) canvas.releasePointerCapture(grab.pointerId);
    grab = null;
    controls.enabled = true;
    canvas.style.cursor = '';
  }

  canvas.addEventListener('pointermove', (ev) => {
    if (grab) {
      if (ev.pointerId === grab.pointerId) updateGrabTarget(ev);
      return;
    }
    if (ev.buttons === 0 && cacheValid) {
      setRayFromEvent(ev);
      canvas.style.cursor = pickVertex('cache') ? 'grab' : '';
    }
  });
  const onPointerEnd = (ev: PointerEvent) => {
    if (grab && ev.pointerId === grab.pointerId) {
      endGrab();
    } else if (downInfo && ev.pointerId === downInfo.id && ev.type === 'pointerup') {
      const moved = Math.hypot(ev.clientX - downInfo.x, ev.clientY - downInfo.y);
      if (moved < 5 && performance.now() - downInfo.t < 350) {
        setRayFromEvent(ev);
        if (raycaster.intersectObject(stage.trayPickMesh, false).length > 0) jolt();
      }
    }
    downInfo = null;
  };
  canvas.addEventListener('pointerup', onPointerEnd);
  canvas.addEventListener('pointercancel', onPointerEnd);
  canvas.addEventListener('lostpointercapture', (ev) => { if (grab && ev.pointerId === grab.pointerId) endGrab(); });

  // ── HUD controls ──────────────────────────────────────────────────────────
  let paused = false;
  let firmness = 1;
  let wobble = 1;
  let gravityScale = 1;
  const firmEl = document.getElementById('firmness') as HTMLInputElement;
  const gravEl = document.getElementById('gravity') as HTMLInputElement;
  const wobbleEl = document.getElementById('wobble') as HTMLInputElement;
  const firmVal = document.getElementById('firmness-val')!;
  const gravVal = document.getElementById('gravity-val')!;
  const wobbleVal = document.getElementById('wobble-val')!;
  const pauseBtn = document.getElementById('pause-btn') as HTMLButtonElement;

  function applyMaterials(): void {
    for (const d of desserts) {
      d.body.setMaterial({
        youngModulus: d.baseMaterial.youngModulus * firmness,
        dampingRate: (d.baseMaterial.dampingRate ?? 0.12) * wobble,
        strainDamping: (d.baseMaterial.strainDamping ?? 0.0012) * wobble,
      });
    }
  }
  function readFirmness(): void {
    // -100..100 → 0.33×..1.5×. The top is capped where the stiffest desserts (gumdrop core, mirror
    // glaze) still come to rest: measured, they chatter at 25–90 mm/s from about 2× upward.
    const f = Number(firmEl.value) / 100;
    firmness = Math.pow(f < 0 ? 3 : 1.5, f);
    firmVal.textContent = `${firmness.toFixed(2)}×`;
    applyMaterials();
  }
  function readWobble(): void {
    const w = Number(wobbleEl.value) / 100; // 0..1, more wobble = less damping
    wobble = Math.pow(4, 1 - 2 * w);
    wobbleVal.textContent = w < 0.34 ? 'set' : w < 0.67 ? 'supple' : 'trembling';
    applyMaterials();
  }
  function readGravity(): void {
    gravityScale = Number(gravEl.value) / 100;
    gravVal.textContent = `${gravityScale.toFixed(2)} g`;
    world.setGravity([0, -9.81 * gravityScale, 0]);
  }
  firmEl.addEventListener('input', readFirmness);
  wobbleEl.addEventListener('input', readWobble);
  gravEl.addEventListener('input', readGravity);
  document.getElementById('jolt-btn')!.addEventListener('click', jolt);
  document.getElementById('replate-btn')!.addEventListener('click', () => replate());
  pauseBtn.addEventListener('click', () => setPaused(!paused));
  window.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement) return;
    if (ev.code === 'Space') { ev.preventDefault(); jolt(); }
    else if (ev.key === 'r' || ev.key === 'R') replate();
    else if (ev.key === 'p' || ev.key === 'P') setPaused(!paused);
  });
  function setPaused(p: boolean): void {
    paused = p;
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    pauseBtn.classList.toggle('on', paused);
  }
  function pulseButton(id: string): void {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('pulse');
    void el.offsetWidth;
    el.classList.add('pulse');
  }
  readWobble();

  function replate(): void {
    endGrab();
    simClock = 0;
    joltStart = -10;
    joltDir = 1;
    autoJoltDone = false;
    accumulator = 0;
    applyKinematics(0);
    syncVisualKinematics();
    for (const d of desserts) {
      d.body.reset();
      d.cache.set(d.cage.positions);
    }
    cacheValid = true;
    needsVisualSync = true;
    pulseButton('replate-btn');
  }

  // ── health monitoring ─────────────────────────────────────────────────────
  let lastDiag: WorldDiagnostics | null = null;
  let diagInFlight = false;
  let nanResets = 0;
  world.on('nanDetected', (e) => {
    nanResets++;
    console.warn(`[gelee] solver produced non-finite values at t=${e.simTime.toFixed(3)} s — re-plating.`);
    replate();
  });
  world.on('deviceLost', (e) => {
    running = false;
    showMessage(`GPU device was lost (${e.reason}). Reload the page to set the table again.`);
  });
  function pollDiagnostics(): void {
    if (diagInFlight || world.isDisposed) return;
    diagInFlight = true;
    world.readDiagnostics()
      .then((d) => { lastDiag = d; })
      .catch((err: unknown) => console.warn('[gelee] diagnostics readback failed', err))
      .finally(() => { diagInFlight = false; });
  }

  // ── resize ────────────────────────────────────────────────────────────────
  function onResize(): void {
    camera.aspect = window.innerWidth / window.innerHeight;
    // keep the stand framed on tall/narrow screens
    camera.fov = camera.aspect < 1 ? 30 / Math.max(0.55, camera.aspect) : 30;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  window.addEventListener('resize', onResize);
  onResize();

  // ── first frame: compile, then start the clock so the drop is seen ────────
  applyKinematics(0);
  syncVisualKinematics();
  {
    const initEnc = device.createCommandEncoder({ label: 'gelee-init-skin' });
    for (const d of desserts) d.binding.update(initEnc);
    device.queue.submit([initEnc.finish()]);
  }
  await renderer.compileAsync(scene, camera);
  renderer.render(scene, camera);
  veil?.classList.add('gone');

  let running = true;
  let needsVisualSync = false;
  let accumulator = 0;
  let prev = performance.now();
  let frame = 0;
  let fpsFrames = 0;
  let fpsTime = prev;
  let fps = 0;
  let lastInteraction = performance.now();
  const pixelRatio = renderer.getPixelRatio();
  canvas.addEventListener('pointerdown', () => { lastInteraction = performance.now(); });
  canvas.addEventListener('wheel', () => { lastInteraction = performance.now(); }, { passive: true });


  function loop(now: number): void {
    if (!running) return;
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;

    let stepsToRun = 0;
    if (!paused) {
      accumulator += dt;
      let n = Math.floor(accumulator / FIXED_DT);
      if (n > MAX_SUBSTEPS) { n = MAX_SUBSTEPS; accumulator = 0; } else accumulator -= n * FIXED_DT;
      stepsToRun = n;
    }

    let didAdvance = false;
    if (stepsToRun > 0) {
      const tEnd = simClock + stepsToRun * FIXED_DT;
      const triggersAutoJolt = !autoJoltDone && tEnd > 1.25;
      const joltEnd = joltStart + JOLT_DURATION + FIXED_DT * 2;
      const joltActive = triggersAutoJolt || (tEnd >= joltStart && simClock <= joltEnd);
      if (!joltActive) {
        // Stand is stationary: world.step(n) batches all substeps into 1 compute pass AND runs the
        // built-in non-blocking sleep & overflow watchdogs (0 GPU work once all desserts sleep!).
        simClock = tEnd;
        world.step(stepsToRun);
        didAdvance = world.getStats().lastSubstepCount > 0;
      } else {
        const enc = device.createCommandEncoder({ label: 'gelee-jolt-frame' });
        for (let i = 0; i < stepsToRun; i++) {
          simClock += FIXED_DT;
          if (!autoJoltDone && simClock > 1.25) { autoJoltDone = true; jolt(); }
          applyKinematics(simClock);
          world.encodeStep(enc, 1, { exportRender: i === stepsToRun - 1 });
        }
        syncVisualKinematics();
        for (const d of desserts) d.binding.update(enc);
        device.queue.submit([enc.finish()]);
        needsVisualSync = false;
        didAdvance = false; // already synced in enc above
      }
    }
    if (didAdvance || needsVisualSync) {
      needsVisualSync = false;
      const enc = device.createCommandEncoder({ label: 'gelee-skin' });
      for (const d of desserts) d.binding.update(enc);
      device.queue.submit([enc.finish()]);
    }

    // gentle idle camera drift
    const idle = (now - lastInteraction) / 1000 > 5 && !grab;
    controls.autoRotate = idle;
    controls.autoRotateSpeed = 0.45 * Math.sin(now * 0.00009);
    controls.update(dt);
    renderer.render(scene, camera);

    frame++;
    refreshCache(frame % 20 === 0);
    if (frame % 120 === 0) pollDiagnostics();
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
  window.__gelee = {
    ready: true,
    world,
    camera,
    scene,
    desserts: desserts.map((d) => ({
      label: d.label,
      body: d.body,
      simVerts: d.body.vertexCount,
      tets: d.body.tetCount,
      visualVerts: d.visualVerts,
      exterior: d.exterior,
      cage: d.cageReport,
      mass: d.mass,
      surfaceVerts: d.surfaceVerts,
      tetrahedra: d.cage.tetrahedra,
      restPositions: d.cage.positions,
    })),
    bindingModes: desserts.map((d) => d.binding.mode),
    telemetry: () => ({
      fps,
      pixelRatio,
      ...world.getStats(),
      sleepingCount: desserts.filter((d) => d.body.isSleeping).length,
      skinVerts: desserts.reduce((s, d) => s + d.visualVerts, 0),
    }),
    bodyTelemetry: () => world.readTelemetry(),
    jolt,
    replate,
    setPaused,
    simClock: () => simClock,
    lastDiag: () => lastDiag,
    nanResets: () => nanResets,
    diagnostics: () => world.readDiagnostics(),
    grabbing: () => Boolean(grab?.ready),
    /** Projects a body vertex (fresh readback) to client pixel coordinates. */
    async projectVertex(bodyIndex: number, vertex: number) {
      const d = desserts[bodyIndex];
      const P = await d.body.readPositions();
      const v = new THREE.Vector3(P[vertex * 3], P[vertex * 3 + 1], P[vertex * 3 + 2]).project(camera);
      const rect = canvas.getBoundingClientRect();
      return { x: rect.left + ((v.x + 1) / 2) * rect.width, y: rect.top + ((1 - v.y) / 2) * rect.height, world: [P[vertex * 3], P[vertex * 3 + 1], P[vertex * 3 + 2]] };
    },
  };

  // ── lifecycle ─────────────────────────────────────────────────────────────
  window.addEventListener('pagehide', () => {
    running = false;
    endGrab();
    for (const d of desserts) {
      d.stream.dispose();
      d.binding.dispose();
    }
    controls.dispose();
    stage.dispose();
    world.dispose();
    renderer.dispose();
  });
}

main().catch((err: unknown) => {
  console.warn('[gelee] initialisation failed', err);
  const msg = err instanceof Error ? err.message : String(err);
  showMessage(`Could not start the simulation: ${msg.replace(/error/gi, 'problem')}`);
  veil?.classList.add('gone');
});

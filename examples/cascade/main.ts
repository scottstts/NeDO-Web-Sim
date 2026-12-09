/**
 * Cascade — Multi-instance translucent silicone orb waterfall over a woven cloth hammock
 * and brass pin baffle into a travertine catch basin.
 *
 * Empirically exercises:
 * - 40 pre-allocated pooled soft-body orbs (64 verts / 162 tets each = exact 64-lane GPU fit)
 *   + 1 woven cloth hammock = 41 simultaneous independent solver groups in one World
 * - Rebuild-free pooling via `enabled: false` + live `body.setEnabled(false / true)` + `reset()`
 * - Per-body GPU active-mask sleeping in the lower basin + immediate GPU AABB-overlap auto-wake
 * - GPU per-body swept collider culling across 38 analytic stage & peg-rack colliders
 * - 16-bit deformable/collider collision masks (dispenser funnel guides orbs without touching hammock)
 * - Mixed-scale spatial hash safety (cloth hammock vs. finer orb surfaces)
 * - Batched `createThreeSyncGroup` (1 GPUCommandEncoder & 1 queue.submit per frame),
 *   automatic `renderExport` skipping on all 40 embedded cofactor-skinned orbs, and
 *   non-blocking GPU-AABB `boundingSphere` updates keeping `frustumCulled = true`
 */

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  builtinAOContext,
  float,
  mix,
  mrt,
  normalView,
  pass,
  positionView,
  screenUV,
  smoothstep,
} from 'three/tsl';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import {
  ClothPresets,
  SoftBodyPresets,
  computeBarycentricEmbedding,
  createClothGrid,
  createTetSphere,
  createWorld,
  type ClothBody,
  type GrabHandle,
  type SoftBody,
  type SoftBodyMaterial,
  type World,
} from '../../src/index.ts';
import {
  createGeometryFromCloth,
  createThreeBinding,
  createThreeSyncGroup,
  getWebGPUDevice,
  type ThreeBinding,
} from '../../src/three/index.ts';
import {
  ORB_PALETTES,
  createHammockClothMaterial,
  createSharedSiliconeOrbMaterial,
} from './materials.ts';
import {
  BASIN_SPEC,
  DISPENSER_SPEC,
  HAMMOCK_SPEC,
  LAYER_FUNNEL,
  LAYER_HAMMOCK,
  LAYER_ORBS,
  LAYER_STAGE,
  buildStage,
} from './stage.ts';

const POOL_SIZE = 40;
const FIXED_DT = 1 / 240;
const MAX_SUBSTEPS = 5;

interface PooledOrb {
  readonly index: number;
  readonly radius: number;
  readonly body: SoftBody;
  readonly mesh: THREE.Mesh;
  readonly binding: ThreeBinding;
  readonly restLocalPos: Float32Array;
  readonly spawnScratch: Float32Array;
  readonly velScratch: Float32Array;
  readonly centerVertex: number;
  active: boolean;
  spawnTime: number;
}

interface CascadeHook {
  ready: boolean;
  initTiming?: Record<string, number>;
  simTime: () => number;
  topologyRebuilds: () => number;
  activeOrbs: () => number;
  sleepingOrbs: () => number;
  orbStates: () => Promise<Array<{ i: number; sleeping: boolean; y: number; z: number; bsY: number; age: number }>>;
  poolSize: number;
  colliderCount: number;
  bindingModes: () => string[];
  gpuErrors: string[];
  diagnostics: () => Promise<{
    invertedTetCount: number;
    nanDetected: boolean;
    contactOverflowCount: number;
    activeVtPairs: number;
    activeEePairs: number;
    bodyCount: number;
    vertexCount: number;
  }>;
  triggerDump: () => void;
  triggerBurst: (n?: number) => void;
  setTargetOrbs: (n: number) => void;
  setPaused: (p: boolean) => void;
  reset: () => void;
}

declare global {
  interface Window {
    __cascade?: CascadeHook;
  }
}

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

/** Deterministic pseudo-random generator for reproducible orb sizing and spawn jitter. */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function buildHammockMesh() {
  const { width, depth, segmentsX, segmentsY, centerZ, rearY, frontYRest } = HAMMOCK_SPEC;
  const grid = createClothGrid({
    width,
    height: depth,
    segmentsX,
    segmentsY,
    center: [0, 0.5 * (rearY + frontYRest), centerZ],
  });

  // Tilt gently forward (row 0 = back/higher at rearY, row segmentsY = front/lower at frontYRest)
  // with a subtle natural initial catenary dip so the first falling orbs settle cleanly in the center.
  const cols = segmentsX + 1;
  const rows = segmentsY + 1;
  for (let iy = 0; iy < rows; iy++) {
    const v = iy / segmentsY; // 0 = rear (-Z), 1 = front (+Z)
    const baseY = rearY + (frontYRest - rearY) * v;
    for (let ix = 0; ix < cols; ix++) {
      const u = ix / segmentsX;
      const idx = (iy * cols + ix) * 3;
      const sag = -0.045 * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
      grid.positions[idx + 1] = baseY + sag;
    }
  }

  // Pin 2-vertex corner tabs at each of the 4 grommets so load distributes cleanly without point spikes
  const rearPinIds = [0, 1, cols, segmentsX - 1, segmentsX, cols + segmentsX];
  const frontRow0 = segmentsY * cols;
  const frontRow1 = (segmentsY - 1) * cols;
  const frontPinIds = [
    frontRow0,
    frontRow0 + 1,
    frontRow1,
    frontRow0 + segmentsX - 1,
    frontRow0 + segmentsX,
    frontRow1 + segmentsX,
  ];
  const allPinIds = [...rearPinIds, ...frontPinIds];

  // Store rest anchor coordinates of front pins so Tilt & Dump animates them smoothly
  const frontPinBase = new Float32Array(frontPinIds.length * 3);
  for (let k = 0; k < frontPinIds.length; k++) {
    const vid = frontPinIds[k]!;
    frontPinBase[k * 3] = grid.positions[vid * 3]!;
    frontPinBase[k * 3 + 1] = grid.positions[vid * 3 + 1]!;
    frontPinBase[k * 3 + 2] = grid.positions[vid * 3 + 2]!;
  }

  return { grid, allPinIds, frontPinIds, frontPinBase };
}

function bounceSliderToMaterial(t: number): { mat: SoftBodyMaterial; label: string } {
  // t in [0, 1]: 0 = soft jelly, 0.5 = supple silicone, 1 = bouncy rubber
  const youngModulus = 24_000 * Math.pow(6.5, t); // 24 kPa -> 156 kPa
  const poissonRatio = 0.43 - 0.04 * t;
  const dampingRate = 0.42 - 0.24 * t;
  const strainDamping = 0.0028 - 0.0020 * t;
  const friction = 0.48 - 0.14 * t;
  const label = t < 0.28 ? 'jelly' : t < 0.72 ? 'silicone' : 'rubber';
  return {
    label,
    mat: {
      ...SoftBodyPresets.rubber,
      density: 380,
      youngModulus,
      poissonRatio,
      dampingRate,
      strainDamping,
      friction,
      clothFriction: 0.22,
      lameShift: true,
    },
  };
}

function tensionSliderToCloth(t: number): { triKe: number; triKa: number; edgeKe: number; label: string } {
  // t in [0, 1]: 0 = deep sling, 0.55 = supple hammock, 1 = taut trampoline
  const triKe = 45 + 115 * t;
  const triKa = 90 + 210 * t;
  const edgeKe = 0.0012 + 0.0032 * t;
  const label = t < 0.3 ? 'deep sling' : t < 0.72 ? 'supple' : 'taut';
  return { triKe, triKa, edgeKe, label };
}

async function main(): Promise<void> {
  if (!('gpu' in navigator)) {
    showMessage('WebGPU is not available in this browser — try a recent Chrome, Edge, or Safari.');
    veil?.classList.add('gone');
    return;
  }

  const initT0 = performance.now();
  const renderer = new THREE.WebGPURenderer({ antialias: true, reversedDepthBuffer: true });
  // Cap pixel ratio at 1.5 with 4x MSAA + half-res GTAO/transmission for crisp 60 fps on Retina displays
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  document.body.appendChild(renderer.domElement);

  try {
    await renderer.init();
  } catch (err) {
    showMessage(`WebGPU initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    veil?.classList.add('gone');
    return;
  }

  const tAfterRenderer = performance.now();
  const device = getWebGPUDevice(renderer);
  const gpuErrors: string[] = [];
  if (device) {
    device.onuncapturederror = (e) => {
      gpuErrors.push(e.error.message);
    };
  }

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.05, 30);
  camera.position.set(1.88, 1.56, 2.32);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(-0.08, 0.72, 0.08);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 0.95;
  controls.maxDistance = 5.2;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.update();

  // ── WebGPU RenderPipeline: Half-Res Indirect-Only GTAO (builtinAOContext) + Subtle HDR Bloom + AgX ──
  // 1. Half-res opaque depth + view-normal pre-pass matching GTAO resolution (4x fewer fragments!)
  const prePass = pass(scene, camera);
  prePass.setMRT(mrt({ output: normalView }));
  prePass.setResolutionScale(0.5);
  prePass.transparent = false;

  // 2. Half-resolution GTAO sized to real architectural contact features (stone joints, plinth, posts)
  const aoPass = ao(prePass.getTextureNode('depth'), prePass.getTextureNode(), camera);
  aoPass.resolutionScale = 0.5;
  aoPass.radius.value = 0.34;
  aoPass.thickness.value = 0.24;
  aoPass.samples.value = 8;

  // 3. Main HDR MSAA pass with indirect-only AO + far distance fade
  const scenePass = pass(scene, camera, { samples: 4 });
  const farFade = smoothstep(5.5, 9.5, positionView.z.negate());
  const contactAO = mix(aoPass.getTextureNode().sample(screenUV).r, float(1.0), farFade);
  scenePass.contextNode = builtinAOContext(contactAO);

  // 4. Subtle HDR veiling bloom on bright sunlit brass/silicone specular glints before AgX tone map
  const sceneColor = scenePass.getTextureNode('output');
  const glareBloom = bloom(sceneColor, 0.14, 0.42, 1.18);
  const renderPipeline = new THREE.RenderPipeline(renderer, sceneColor.add(glareBloom));
  renderPipeline.outputColorTransform = true;

  // ── Create shared NeDO World ─────────────────────────────────────────────
  const world: World = await createWorld({
    device: device ?? undefined,
    precision: 'auto',
    fixedDt: FIXED_DT,
    maxSubsteps: MAX_SUBSTEPS,
    solverIterations: 5,
    overloadPolicy: 'drop',
    contact: {
      dat: true,
      datGamma: 0.85,
      tetInversionGuard: true,
      tetMinJacobian: 0.06,
      selfContact: true,
      refreshMode: 'substep',
      queryRadius: 0.018,
      clothContactRadius: 0.004,
      bodyContactRadius: 0.004,
      clothContactStiffness: 1_200,
      bodyContactStiffness: 1_600,
      analyticSurfaceContact: true,
      vtPairCapacity: 131_072,
      eePairCapacity: 262_144,
    },
    sleeping: {
      enabled: true,
      speedThreshold: 0.045,
      quietTime: 0.55,
    },
    preloadPipelines: ['cloth', 'tet', 'selfContact', 'skinning', 'telemetry', 'analyticSurface'],
  });

  let topologyRebuildCount = 0;
  world.on('topologyRebuilt', () => {
    topologyRebuildCount++;
  });

  const tAfterWorld = performance.now();
  const stage = buildStage(renderer, scene, world);
  const tAfterStage = performance.now();

  // ── 1. Woven Linen Hammock ───────────────────────────────────────────────
  const { grid: hGrid, allPinIds, frontPinIds, frontPinBase } = buildHammockMesh();
  const initTension = tensionSliderToCloth(0.55);
  const hammock: ClothBody = world.addCloth({
    positions: hGrid.positions,
    triangles: hGrid.triangles,
    pinnedVertices: allPinIds,
    selfContact: true,
    collisionGroup: LAYER_HAMMOCK,
    collisionMask: LAYER_ORBS | LAYER_STAGE,
    material: {
      ...ClothPresets.canvas,
      density: 0.45,
      triKe: initTension.triKe,
      triKa: initTension.triKa,
      edgeKe: initTension.edgeKe,
      friction: 0.32,
      clothFriction: 0.22,
      dampingRate: 0.32,
      strainDamping: 0.0022,
    },
    label: 'hammock',
  });

  const hammockGeom = createGeometryFromCloth(hGrid.positions, hGrid.triangles, hGrid.uvs);
  const hammockMat = createHammockClothMaterial();
  const hammockMesh = new THREE.Mesh(hammockGeom, hammockMat);
  hammockMesh.castShadow = true;
  hammockMesh.receiveShadow = true;
  scene.add(hammockMesh);

  const hammockBinding = createThreeBinding({
    renderer,
    world,
    body: hammock,
    mesh: hammockMesh,
    syncNormals: true,
    disableFrustumCulling: false,
  });

  // ── 2. Pre-Allocated Pool of 40 Translucent Silicone Orbs ────────────────
  // Each orb uses createTetSphere({ resolution: 3 }) = EXACTLY 64 vertices & 162 tets,
  // driving a smooth 475-vertex barycentric-embedded translucent MeshPhysicalNodeMaterial sphere.
  const rng = makeRng(20261209);
  // ONE shared MeshPhysicalNodeMaterial across all 5 orb palettes (per-geometry palette attributes -> 1 shader compile!)
  const sharedOrbMaterial = createSharedSiliconeOrbMaterial();
  const initOrbMat = bounceSliderToMaterial(0.5).mat;
  const tmpColor = new THREE.Color();

  // Shared unit tet cage template + unit visual sphere embedding (scaled per orb radius)
  const unitCage = createTetSphere({ radius: 1.0, resolution: 3, center: [0, 0, 0] });
  let centerVertIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < unitCage.vertexCount; i++) {
    const d = Math.hypot(unitCage.positions[i * 3]!, unitCage.positions[i * 3 + 1]!, unitCage.positions[i * 3 + 2]!);
    if (d < bestDist) {
      bestDist = d;
      centerVertIdx = i;
    }
  }

  const unitVisGeom = new THREE.SphereGeometry(0.985, 22, 16);
  const unitVisPos = new Float32Array((unitVisGeom.getAttribute('position') as THREE.BufferAttribute).array);
  const unitEmbedding = computeBarycentricEmbedding(unitVisPos, unitCage.positions, unitCage.tetrahedra);

  const pool: PooledOrb[] = [];
  const allBindings: ThreeBinding[] = [hammockBinding];

  for (let i = 0; i < POOL_SIZE; i++) {
    const radius = 0.048 + rng() * 0.013; // 4.8..6.1 cm organic size variation
    const restLocalPos = new Float32Array(unitCage.positions.length);
    for (let k = 0; k < restLocalPos.length; k++) {
      restLocalPos[k] = unitCage.positions[k]! * radius;
    }

    // Stagger initial parking spots safely above/offstage while disabled
    const initPos = new Float32Array(restLocalPos.length);
    const parkX = ((i % 8) - 3.5) * 0.16;
    const parkY = 2.4 + Math.floor(i / 8) * 0.16;
    for (let v = 0; v < unitCage.vertexCount; v++) {
      initPos[v * 3] = restLocalPos[v * 3]! + parkX;
      initPos[v * 3 + 1] = restLocalPos[v * 3 + 1]! + parkY;
      initPos[v * 3 + 2] = restLocalPos[v * 3 + 2]! - 0.15;
    }

    const body = world.addSoftBody({
      positions: initPos,
      tetrahedra: unitCage.tetrahedra,
      selfContact: false, // convex solid: skip intra-orb self-contact while keeping orb<->orb & orb<->hammock active
      collisionGroup: LAYER_ORBS,
      collisionMask: LAYER_ORBS | LAYER_HAMMOCK | LAYER_STAGE | LAYER_FUNNEL,
      enabled: false, // pre-allocated in pool; toggled live with zero topology rebuild!
      material: initOrbMat,
      label: `orb-${i}`,
    });

    const visGeom = unitVisGeom.clone();
    const posArr = (visGeom.getAttribute('position') as THREE.BufferAttribute).array as Float32Array;
    const vertCount = posArr.length / 3;
    const restAttrArr = new Float32Array(posArr.length);
    const orbBaseArr = new Float32Array(posArr.length);
    const orbDeepArr = new Float32Array(posArr.length);
    const orbRimArr = new Float32Array(posArr.length);
    const pal = ORB_PALETTES[i % ORB_PALETTES.length]!;
    tmpColor.setHex(pal.baseHex);
    const br = tmpColor.r, bg = tmpColor.g, bb = tmpColor.b;
    tmpColor.setHex(pal.attenuationHex);
    const dr = tmpColor.r, dg = tmpColor.g, db = tmpColor.b;
    tmpColor.setHex(pal.rimHex);
    const rr = tmpColor.r, rg = tmpColor.g, rb = tmpColor.b;
    for (let v = 0; v < vertCount; v++) {
      const lx = posArr[v * 3]! * radius;
      const ly = posArr[v * 3 + 1]! * radius;
      const lz = posArr[v * 3 + 2]! * radius;
      restAttrArr[v * 3] = lx;
      restAttrArr[v * 3 + 1] = ly;
      restAttrArr[v * 3 + 2] = lz;
      orbBaseArr[v * 3] = br; orbBaseArr[v * 3 + 1] = bg; orbBaseArr[v * 3 + 2] = bb;
      orbDeepArr[v * 3] = dr; orbDeepArr[v * 3 + 1] = dg; orbDeepArr[v * 3 + 2] = db;
      orbRimArr[v * 3] = rr; orbRimArr[v * 3 + 1] = rg; orbRimArr[v * 3 + 2] = rb;
      posArr[v * 3] = lx + parkX;
      posArr[v * 3 + 1] = ly + parkY;
      posArr[v * 3 + 2] = lz - 0.15;
    }
    visGeom.setAttribute('restPos', new THREE.BufferAttribute(restAttrArr, 3));
    visGeom.setAttribute('orbBase', new THREE.BufferAttribute(orbBaseArr, 3));
    visGeom.setAttribute('orbDeep', new THREE.BufferAttribute(orbDeepArr, 3));
    visGeom.setAttribute('orbRim', new THREE.BufferAttribute(orbRimArr, 3));
    visGeom.computeVertexNormals();
    visGeom.computeBoundingSphere();

    const mesh = new THREE.Mesh(visGeom, sharedOrbMaterial);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.visible = false;
    scene.add(mesh);

    const binding = createThreeBinding({
      renderer,
      world,
      body,
      mesh,
      embedding: unitEmbedding,
      normalMode: 'cofactor',
      syncNormals: true,
      disableFrustumCulling: false,
    });
    allBindings.push(binding);

    pool.push({
      index: i,
      radius,
      body,
      mesh,
      binding,
      restLocalPos,
      spawnScratch: new Float32Array(restLocalPos.length),
      velScratch: new Float32Array(restLocalPos.length),
      centerVertex: centerVertIdx,
      active: false,
      spawnTime: -1,
    });
  }

  // Batched ThreeSyncGroup: 1 GPUCommandEncoder + 1 queue.submit() for physics + 41 bindings + GPU-AABB bounds!
  const syncGroup = createThreeSyncGroup({
    renderer,
    world,
    bindings: allBindings,
    autoUpdateBounds: true,
    boundsUpdateInterval: 2,
    boundsPadding: 0.04,
  });

  // Pre-warm ALL render pipelines (including the shared translucent orb shader) AND allocate all 40
  // orb GPU vertex buffers BEFORE lifting the loading veil -> zero mid-frame shader compile stutters!
  for (let i = 0; i < pool.length; i++) {
    pool[i]!.mesh.visible = true;
    pool[i]!.mesh.frustumCulled = false;
  }
  const tBeforeWarm = performance.now();
  // Two pre-veil warmup renders compile all RenderPipeline passes (prePass, GTAO, transmission,
  // bloom, shadow map, and the single shared orb shader) and allocate all 40 orb GPU buffers
  // before the scene appears -> zero mid-animation stutter!
  renderPipeline.render();
  renderPipeline.render();
  const tAfterRender1 = performance.now();
  for (let i = 0; i < pool.length; i++) {
    pool[i]!.mesh.visible = false;
    pool[i]!.mesh.frustumCulled = true;
  }
  syncGroup.stepAndSync(1);
  const tAfterSync1 = performance.now();
  if (device) await device.queue.onSubmittedWorkDone();
  const tAfterGpuDone = performance.now();
  // Reset counter AFTER initial topology build so we can verify ZERO rebuilds during live play
  topologyRebuildCount = 0;

  // ── Orb Spawning, Recycling & Tilt/Dump Choreography ─────────────────────
  let targetOrbs = 28;
  let rainLevel = 0.55; // 0 = paused rain, 1 = fast downpour
  let paused = false;
  let simTime = 0;
  let dropAccumulator = 0;
  let burstQueue = 0;
  let burstCooldown = 0;
  let spawnCounter = 0;

  // Tilt & Dump animation state
  let dumpPhase = -1; // -1 = idle, >= 0 elapsed seconds in dump sequence
  const DUMP_DOWN = 0.42;
  const DUMP_HOLD = 1.05;
  const DUMP_UP = 0.48;
  const DUMP_TOTAL = DUMP_DOWN + DUMP_HOLD + DUMP_UP;
  const frontPinTargetScratch = new Float32Array(frontPinIds.length * 3);

  function setHammockFrontDrop(dropAmount: number): void {
    for (let k = 0; k < frontPinIds.length; k++) {
      frontPinTargetScratch[k * 3] = frontPinBase[k * 3]!;
      frontPinTargetScratch[k * 3 + 1] = frontPinBase[k * 3 + 1]! - dropAmount;
      frontPinTargetScratch[k * 3 + 2] = frontPinBase[k * 3 + 2]!;
    }
    hammock.setPinTargets(frontPinIds, frontPinTargetScratch);
    stage.updateFrontRings(HAMMOCK_SPEC.frontYRest - dropAmount);
  }

  function countActiveOrbs(): number {
    let n = 0;
    for (let i = 0; i < pool.length; i++) if (pool[i]!.active) n++;
    return n;
  }

  /**
   * Finds a guaranteed non-overlapping spawn position at the mouth of the brass hopper
   * (at least 3.5 cm air gap from every active orb) so two soft bodies are never teleported
   * into initial interpenetration. Returns null if the hopper mouth is briefly occupied.
   */
  function findClearSpawnPoint(radius: number): [number, number, number] | null {
    const sy = DISPENSER_SPEC.y - 0.04;
    for (let attempt = 0; attempt < 8; attempt++) {
      const lane = ((spawnCounter + attempt) % 5) - 2;
      const sx = lane * 0.065 + (rng() - 0.5) * 0.022;
      const sz = DISPENSER_SPEC.z + (rng() - 0.5) * 0.09;
      let clear = true;
      for (let i = 0; i < pool.length; i++) {
        const other = pool[i]!;
        if (!other.active) continue;
        const bs = other.mesh.geometry.boundingSphere;
        if (!bs) continue;
        const dx = sx - bs.center.x;
        const dy = sy - bs.center.y;
        const dz = sz - bs.center.z;
        const minSep = radius + other.radius + 0.04;
        if (dx * dx + dy * dy + dz * dz < minSep * minSep) {
          clear = false;
          break;
        }
      }
      if (clear) {
        spawnCounter = (spawnCounter + attempt + 1) % 10000;
        return [sx, sy, sz];
      }
    }
    return null;
  }

  function spawnOrb(orb: PooledOrb): boolean {
    const pt = findClearSpawnPoint(orb.radius);
    if (!pt) return false;
    const [sx, sy, sz] = pt;

    const vx = (rng() - 0.5) * 0.34;
    const vy = -0.72 - rng() * 0.22;
    const vz = 0.04 + (rng() - 0.5) * 0.20;

    const nVerts = orb.restLocalPos.length / 3;
    for (let v = 0; v < nVerts; v++) {
      orb.spawnScratch[v * 3] = orb.restLocalPos[v * 3]! + sx;
      orb.spawnScratch[v * 3 + 1] = orb.restLocalPos[v * 3 + 1]! + sy;
      orb.spawnScratch[v * 3 + 2] = orb.restLocalPos[v * 3 + 2]! + sz;
      orb.velScratch[v * 3] = vx;
      orb.velScratch[v * 3 + 1] = vy;
      orb.velScratch[v * 3 + 2] = vz;
    }

    orb.active = true;
    orb.spawnTime = simTime;
    orb.body.setEnabled(true);
    orb.body.reset(orb.spawnScratch, orb.velScratch);
    orb.mesh.visible = true;
    const bs = orb.mesh.geometry.boundingSphere;
    if (bs) {
      bs.center.set(sx, sy, sz);
      bs.radius = orb.radius + 0.05;
    }
    return true;
  }

  function retireOrb(orb: PooledOrb): void {
    if (!orb.active) return;
    orb.active = false;
    orb.body.setEnabled(false);
    orb.mesh.visible = false;
  }

  function findOldestRecyclableOrb(preferBasinOnly: boolean): PooledOrb | null {
    let best: PooledOrb | null = null;
    for (let i = 0; i < pool.length; i++) {
      const orb = pool[i]!;
      if (!orb.active) continue;
      if (preferBasinOnly) {
        const bs = orb.mesh.geometry.boundingSphere;
        if (!bs || bs.center.y > BASIN_SPEC.floorTopY + 0.26) continue;
        if (simTime - orb.spawnTime < 2.2) continue;
      }
      if (!best || orb.spawnTime < best.spawnTime) {
        best = orb;
      }
    }
    return best;
  }

  function trimExcessOrbs(): void {
    let active = countActiveOrbs();
    while (active > targetOrbs) {
      const victim = findOldestRecyclableOrb(true) ?? findOldestRecyclableOrb(false);
      if (!victim) break;
      retireOrb(victim);
      active--;
    }
  }

  function dropNextOrb(allowRecycle = true): boolean {
    const active = countActiveOrbs();
    if (active < targetOrbs) {
      for (let i = 0; i < pool.length; i++) {
        if (!pool[i]!.active) {
          return spawnOrb(pool[i]!);
        }
      }
    } else if (allowRecycle) {
      const victim = findOldestRecyclableOrb(true);
      if (victim) {
        return spawnOrb(victim);
      }
    }
    return false;
  }

  function triggerBurst(count = 6): void {
    // Queue rapid-fire drops with guaranteed throat clearance (never teleport-overlapping two orbs)
    if (count <= 0) return;
    let remaining = count;
    if (dropNextOrb(true)) {
      remaining--;
    } else {
      const oldest = findOldestRecyclableOrb(false);
      if (oldest && spawnOrb(oldest)) remaining--;
    }
    burstQueue = Math.min(POOL_SIZE, burstQueue + remaining);
    burstCooldown = 0.125;
  }

  function triggerDump(): void {
    if (dumpPhase < 0) {
      dumpPhase = 0;
      // Wake any resting multi-tier orb stacks on the hammock immediately as the tilt begins
      world.wakeAll();
    }
  }

  function resetScene(): void {
    dumpPhase = -1;
    setHammockFrontDrop(0);
    hammock.reset(hGrid.positions);
    for (let i = 0; i < pool.length; i++) {
      retireOrb(pool[i]!);
    }
    dropAccumulator = 0;
    burstQueue = 0;
    burstCooldown = 0;
    // Start immediately with a brisk initial wave of 10 orbs pouring into the hammock
    triggerBurst(10);
  }

  // Launch initial wave so the hammock fills immediately with a vivid jewel-orb pile
  triggerBurst(10);

  // ── Pointer Grab (Hammock Fabric OR Individual Orbs) ─────────────────────
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const dragPlane = new THREE.Plane();
  const dragTarget = new THREE.Vector3();
  const camDir = new THREE.Vector3();
  let activeGrab: GrabHandle | null = null;
  let grabPointerId: number | null = null;

  function setNdcFromEvent(e: PointerEvent): void {
    const rect = renderer.domElement.getBoundingClientRect();
    ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  function releaseGrab(): void {
    if (activeGrab) {
      activeGrab.release();
      activeGrab = null;
    }
    grabPointerId = null;
    controls.enabled = true;
    document.body.classList.remove('grabbing');
  }

  renderer.domElement.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || activeGrab) return;
    setNdcFromEvent(e);
    raycaster.setFromCamera(ndc, camera);

    // 1. Check active orbs via live GPU-AABB boundingSpheres (fast, zero CPU readback!)
    let hitOrb: PooledOrb | null = null;
    let bestT = Infinity;
    const hitPt = new THREE.Vector3();
    for (let i = 0; i < pool.length; i++) {
      const orb = pool[i]!;
      if (!orb.active) continue;
      const bs = orb.mesh.geometry.boundingSphere;
      if (!bs) continue;
      const pt = raycaster.ray.intersectSphere(bs, hitPt);
      if (pt) {
        const t = raycaster.ray.origin.distanceTo(pt);
        if (t < bestT) {
          bestT = t;
          hitOrb = orb;
        }
      }
    }

    if (hitOrb && hitOrb.mesh.geometry.boundingSphere) {
      const c = hitOrb.mesh.geometry.boundingSphere.center;
      camera.getWorldDirection(camDir);
      dragPlane.setFromNormalAndCoplanarPoint(camDir, c);
      activeGrab = hitOrb.body.grab(hitOrb.centerVertex, [c.x, c.y, c.z], {
        stiffness: 95,
        radius: hitOrb.radius * 1.15,
        maxForce: 32,
        damping: 1.6,
      });
      grabPointerId = e.pointerId;
      controls.enabled = false;
      document.body.classList.add('grabbing');
      renderer.domElement.setPointerCapture(e.pointerId);
      return;
    }

    // 2. Otherwise check the hammock bounding volume / plane so user can pull & trampoline-launch orbs!
    const hammockBs = hammockMesh.geometry.boundingSphere;
    if (hammockBs) {
      const pt = raycaster.ray.intersectSphere(hammockBs, hitPt);
      if (pt) {
        // Find nearest rest hammock vertex in XZ for a responsive radius-weighted fabric pinch
        let bestV = 0;
        let bestD2 = Infinity;
        for (let v = 0; v < hGrid.vertexCount; v++) {
          const dx = hGrid.positions[v * 3]! - pt.x;
          const dz = hGrid.positions[v * 3 + 2]! - pt.z;
          const d2 = dx * dx + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestV = v;
          }
        }
        camera.getWorldDirection(camDir);
        dragPlane.setFromNormalAndCoplanarPoint(camDir, pt);
        activeGrab = hammock.grab(bestV, [pt.x, pt.y, pt.z], {
          stiffness: 180,
          radius: 0.14,
          maxForce: 65,
          damping: 2.2,
        });
        grabPointerId = e.pointerId;
        controls.enabled = false;
        document.body.classList.add('grabbing');
        renderer.domElement.setPointerCapture(e.pointerId);
      }
    }
  });

  renderer.domElement.addEventListener('pointermove', (e) => {
    if (!activeGrab || e.pointerId !== grabPointerId) return;
    setNdcFromEvent(e);
    raycaster.setFromCamera(ndc, camera);
    if (raycaster.ray.intersectPlane(dragPlane, dragTarget)) {
      dragTarget.y = Math.max(0.08, Math.min(1.85, dragTarget.y));
      activeGrab.setTarget([dragTarget.x, dragTarget.y, dragTarget.z]);
    }
  });

  renderer.domElement.addEventListener('pointerup', (e) => {
    if (e.pointerId === grabPointerId) releaseGrab();
  });
  renderer.domElement.addEventListener('pointercancel', releaseGrab);

  // ── Playful HUD Controls (no debug/analytics toggles) ────────────────────
  const orbsEl = document.getElementById('orbs') as HTMLInputElement;
  const orbsVal = document.getElementById('orbs-val')!;
  const rainEl = document.getElementById('rain') as HTMLInputElement;
  const rainVal = document.getElementById('rain-val')!;
  const bounceEl = document.getElementById('bounce') as HTMLInputElement;
  const bounceVal = document.getElementById('bounce-val')!;
  const tensionEl = document.getElementById('tension') as HTMLInputElement;
  const tensionVal = document.getElementById('tension-val')!;
  const dumpBtn = document.getElementById('dump-btn') as HTMLButtonElement;
  const burstBtn = document.getElementById('burst-btn') as HTMLButtonElement;
  const resetBtn = document.getElementById('reset-btn') as HTMLButtonElement;
  const pauseBtn = document.getElementById('pause-btn') as HTMLButtonElement;

  orbsEl.addEventListener('input', () => {
    targetOrbs = Math.max(12, Math.min(POOL_SIZE, parseInt(orbsEl.value, 10) || 28));
    orbsVal.textContent = String(targetOrbs);
    trimExcessOrbs();
  });

  rainEl.addEventListener('input', () => {
    rainLevel = (parseInt(rainEl.value, 10) || 0) / 100;
    rainVal.textContent =
      rainLevel === 0 ? 'off' : rainLevel < 0.35 ? 'calm' : rainLevel < 0.72 ? 'steady' : 'downpour';
  });

  bounceEl.addEventListener('input', () => {
    const t = (parseInt(bounceEl.value, 10) || 0) / 100;
    const { mat, label } = bounceSliderToMaterial(t);
    bounceVal.textContent = label;
    for (let i = 0; i < pool.length; i++) {
      pool[i]!.body.setMaterial(mat);
    }
  });

  tensionEl.addEventListener('input', () => {
    const t = (parseInt(tensionEl.value, 10) || 0) / 100;
    const { triKe, triKa, edgeKe, label } = tensionSliderToCloth(t);
    tensionVal.textContent = label;
    hammock.setMaterial({ triKe, triKa, edgeKe });
  });

  dumpBtn.addEventListener('click', () => {
    triggerDump();
    dumpBtn.classList.remove('pulse');
    void dumpBtn.offsetWidth;
    dumpBtn.classList.add('pulse');
  });

  burstBtn.addEventListener('click', () => {
    triggerBurst(6);
  });

  resetBtn.addEventListener('click', () => {
    resetScene();
  });

  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    pauseBtn.classList.toggle('on', paused);
  });

  // ── Headless Testing & Diagnostics Hook (never shown in UI) ──────────────
  window.__cascade = {
    ready: true,
    initTiming: {
      renderer: Math.round(tAfterRenderer - initT0),
      world: Math.round(tAfterWorld - tAfterRenderer),
      stage: Math.round(tAfterStage - tAfterWorld),
      pool: Math.round(tBeforeWarm - tAfterStage),
      render1: Math.round(tAfterRender1 - tBeforeWarm),
      sync1: Math.round(tAfterSync1 - tAfterRender1),
      gpuDone: Math.round(tAfterGpuDone - tAfterSync1),
    },
    simTime: () => simTime,
    topologyRebuilds: () => topologyRebuildCount,
    activeOrbs: () => countActiveOrbs(),
    sleepingOrbs: () => {
      let s = 0;
      for (let i = 0; i < pool.length; i++) {
        if (pool[i]!.active && pool[i]!.body.isSleeping) s++;
      }
      return s;
    },
    orbStates: async () => {
      const out = [];
      for (const o of pool) {
        if (!o.active) continue;
        const pos = await o.body.readPositions();
        let mx = 0, my = 0, mz = 0;
        const n = pos.length / 3;
        for (let k = 0; k < n; k++) { mx += pos[k * 3]!; my += pos[k * 3 + 1]!; mz += pos[k * 3 + 2]!; }
        out.push({
          i: o.index,
          sleeping: o.body.isSleeping,
          y: my / n,
          z: mz / n,
          bsY: o.mesh.geometry.boundingSphere?.center.y ?? -99,
          age: simTime - o.spawnTime,
        });
      }
      return out;
    },
    poolSize: POOL_SIZE,
    colliderCount: stage.colliders.length,
    bindingModes: () => allBindings.map((b) => b.mode),
    gpuErrors,
    diagnostics: async () => {
      const d = await world.readDiagnostics();
      return {
        invertedTetCount: d.invertedTetCount,
        nanDetected: d.nanDetected,
        contactOverflowCount: d.contactOverflowCount,
        activeVtPairs: d.activeVtPairs,
        activeEePairs: d.activeEePairs,
        bodyCount: d.bodyCount,
        vertexCount: d.vertexCount,
      };
    },
    triggerDump,
    triggerBurst,
    setTargetOrbs: (n: number) => {
      targetOrbs = Math.max(1, Math.min(POOL_SIZE, Math.floor(n)));
      orbsEl.value = String(targetOrbs);
      orbsVal.textContent = String(targetOrbs);
      trimExcessOrbs();
    },
    setPaused: (p: boolean) => {
      paused = p;
      pauseBtn.textContent = paused ? 'Resume' : 'Pause';
      pauseBtn.classList.toggle('on', paused);
    },
    reset: resetScene,
  };

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Reveal scene
  veil?.classList.add('gone');

  // ── Main Animation Loop ──────────────────────────────────────────────────
  let prevNow = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let fpsLastReport = prevNow;

  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.05, Math.max(0, (now - prevNow) / 1000));
    prevNow = now;

    if (!paused) {
      // 1. Update Tilt & Dump hammock animation
      if (dumpPhase >= 0) {
        dumpPhase += dt;
        const maxDrop = HAMMOCK_SPEC.frontYRest - HAMMOCK_SPEC.frontYDump;
        let drop = 0;
        if (dumpPhase < DUMP_DOWN) {
          const u = dumpPhase / DUMP_DOWN;
          drop = maxDrop * (0.5 - 0.5 * Math.cos(Math.PI * u));
        } else if (dumpPhase < DUMP_DOWN + DUMP_HOLD) {
          drop = maxDrop;
        } else if (dumpPhase < DUMP_TOTAL) {
          const u = (dumpPhase - DUMP_DOWN - DUMP_HOLD) / DUMP_UP;
          drop = maxDrop * (0.5 + 0.5 * Math.cos(Math.PI * u));
        } else {
          dumpPhase = -1;
          drop = 0;
        }
        setHammockFrontDrop(drop);
      }

      // 2. Rapid-fire burst queue + continuous orb rain & recycling (rebuild-free pool!)
      if (burstQueue > 0) {
        burstCooldown -= dt;
        if (burstCooldown <= 0) {
          let spawned = dropNextOrb(true);
          if (!spawned) {
            const oldest = findOldestRecyclableOrb(false);
            if (oldest) spawned = spawnOrb(oldest);
          }
          if (spawned) {
            burstQueue--;
            burstCooldown = 0.125;
          } else {
            // Throat briefly occupied — retry next frame without consuming queue
            burstCooldown = 0.02;
          }
        }
      } else if (rainLevel > 0) {
        const dropInterval = 0.85 - 0.67 * rainLevel; // 0.85 s (calm) -> 0.18 s (downpour)
        dropAccumulator += dt;
        if (dropAccumulator >= dropInterval) {
          if (dropNextOrb(true)) {
            dropAccumulator %= dropInterval;
          } else {
            dropAccumulator = dropInterval;
          }
        }
      }

      // Safety recycle if any flung orb leaves the stage bounds
      for (let i = 0; i < pool.length; i++) {
        const orb = pool[i]!;
        if (!orb.active) continue;
        const bs = orb.mesh.geometry.boundingSphere;
        if (bs && (bs.center.y < -0.35 || Math.abs(bs.center.x) > 2.2 || Math.abs(bs.center.z) > 2.2)) {
          retireOrb(orb);
        }
      }

      // 3. Step + skin + copy + GPU-AABB frustum bounds in ONE single GPUCommandEncoder & queue.submit()!
      const substeps = syncGroup.advanceAndSync(dt);
      simTime += substeps * FIXED_DT;
    }

    controls.update();
    renderPipeline.render();

    fpsAccum += dt;
    fpsFrames++;
    if (now - fpsLastReport >= 400) {
      const fps = fpsAccum > 0 ? Math.round(fpsFrames / fpsAccum) : 0;
      statsEl.textContent = `${fps} fps`;
      fpsAccum = 0;
      fpsFrames = 0;
      fpsLastReport = now;
    }
  });
}

main().catch((err) => {
  showMessage(`Cascade failed to start: ${err instanceof Error ? err.message : String(err)}`);
  veil?.classList.add('gone');
});

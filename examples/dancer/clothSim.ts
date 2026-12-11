/**
 * Coupled 100%-WebGPU `nedo-web-sim` cloth simulation on the haute-couture evening dress:
 *   - Full-length continuous silk satin halter gown (collar to floor hem, `solverGroup: 0`),
 *     pinned only at the standing mock-neck collar so fabric tension, wrinkles, and drape flow
 *     seamlessly across the bust, waist, hips, and thigh slit with zero split seam.
 *   - Semi-sheer silk chiffon cape (`solverGroup: 1`), colliding cloth-to-cloth with the entire
 *     simulated gown via VT/EE self-contact + DAT.
 *
 * Showcases `nedo-web-sim`'s kinematic character-cloth workflow:
 *   - `kinematicInterpolation: true` (smooth substep collider slerp/lerp + pin interpolation in 1 encoder)
 *   - `refreshMode: 'dat-exact'` + `analyticSurfaceContact: true` with per-substep GPU pair culling (penetration-safe fast sweeps at locked 60 FPS)
 *   - `createThreeSyncGroup` (all substeps + GPU-to-GPU buffer copies in ONE `queue.submit()` per frame)
 */
import * as THREE from 'three/webgpu';
import {
  createWorld,
  validateClothMesh,
  weldSurfaceMesh,
  type ClothBody,
  type SpringHandle,
  type World,
} from '../../src/index.ts';
import {
  createThreeBinding,
  createThreeSyncGroup,
  getWebGPUDevice,
  type ThreeBinding,
  type ThreeSyncGroup,
} from '../../src/three/index.ts';
import type { DancerRig } from './dancer.ts';
import type { CoutureDress } from './dressGeometry.ts';
import {
  createBodyColliderRig,
  LAYER_CAPE,
  LAYER_GOWN,
  type BodyColliderRig,
  type BodyPenetrationMetrics,
} from './bodyColliders.ts';
import { PLATFORM_TOP_Y } from './studio.ts';

export const FIXED_DT = 1 / 180;
const MAX_SUBSTEPS_PER_FRAME = 6;

interface TrunkVertSample {
  x: number;
  y: number;
  z: number;
  bi: [number, number, number, number];
  bw: [number, number, number, number];
}

const AXIAL_TRUNK_BONES = new Set(['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck']);
const BODICE_KEEP_BONES = new Set([
  'Hips',
  'Spine',
  'Spine1',
  'Spine2',
  'Neck',
  'LeftShoulder',
  'RightShoulder',
  'LeftArm',
  'RightArm',
]);
const UPPER_TRUNK_BONES = new Set(['Spine1', 'Spine2', 'Neck']);

/**
 * Samples the mannequin's bind-pose torso surface cloud for LBS weight transfer:
 * - Only mannequin vertices genuinely on the axial torso (`sum(axialBones) >= 0.50`) enter the
 *   sample cloud, so pure arm/shoulder/thigh mesh vertices are never matched.
 * - On those torso vertices, weights in `keptBoneNames` are preserved verbatim (for the bodice,
 *   including any `Left/RightShoulder` and `Left/RightArm` pectoral/lat blend that deforms the
 *   mannequin's lateral chest skin during overhead arm raises, while excluding `UpLeg`/`Head` so
 *   waist/hips stay completely uncoupled from leg lifts).
 */
function sampleBindTrunkSkinField(
  dancer: DancerRig,
  membershipBoneNames: ReadonlySet<string>,
  keptBoneNames: ReadonlySet<string> = membershipBoneNames,
): TrunkVertSample[] {
  const mesh = dancer.skinnedMesh;
  const bones = mesh.skeleton.bones;
  dancer.root.updateMatrixWorld(true);
  mesh.skeleton.update();

  const memberSet = new Set<number>();
  const keptSet = new Set<number>();
  bones.forEach((b, bi) => {
    const cname = b.name.replace(/^mixamorig[:_]?/i, '');
    if (membershipBoneNames.has(cname)) memberSet.add(bi);
    if (keptBoneNames.has(cname)) keptSet.add(bi);
  });

  const posAttr = mesh.geometry.attributes.position as THREE.BufferAttribute;
  const idxAttr = mesh.geometry.attributes.skinIndex as THREE.BufferAttribute;
  const wgtAttr = mesh.geometry.attributes.skinWeight as THREE.BufferAttribute;
  const tv = new THREE.Vector3();
  const trunkVerts: TrunkVertSample[] = [];

  for (let i = 0; i < posAttr.count; i++) {
    const bi: [number, number, number, number] = [idxAttr.getX(i), idxAttr.getY(i), idxAttr.getZ(i), idxAttr.getW(i)];
    const bw: [number, number, number, number] = [wgtAttr.getX(i), wgtAttr.getY(i), wgtAttr.getZ(i), wgtAttr.getW(i)];
    let memberW = 0;
    let keptW = 0;
    for (let k = 0; k < 4; k++) {
      if (memberSet.has(bi[k])) memberW += bw[k];
      if (keptSet.has(bi[k])) keptW += bw[k];
      else bw[k] = 0;
    }
    // Only sample vertices genuinely belonging to the torso (never pure arm/thigh vertices).
    // Above the lower ribcage (y >= 1.18), allow posterior-axillary lat vertices with Spine2
    // weight >= 0.45 so the back armhole tracks lat skin deformation cleanly without picking up
    // high-weight shoulder-joint vertices that over-stretch the halter edge on arm swings.
    if (keptW < 0.50 || memberW < 0.45) continue;

    tv.fromBufferAttribute(posAttr, i);
    mesh.applyBoneTransform(i, tv);
    tv.applyMatrix4(mesh.matrixWorld);
    if (tv.y < PLATFORM_TOP_Y + 0.92) continue;
    if (tv.y < PLATFORM_TOP_Y + 1.18 && memberW < 0.50) continue;

    for (let k = 0; k < 4; k++) bw[k] /= keptW;
    trunkVerts.push({ x: tv.x, y: tv.y, z: tv.z, bi, bw });
  }
  return trunkVerts;
}

function transferSmoothSkinWeights(
  trunkVerts: TrunkVertSample[],
  rx: number,
  ry: number,
  rz: number,
): { ids: [number, number, number, number]; weights: [number, number, number, number] } {
  const K = 6;
  const topD2 = new Float64Array(K).fill(Infinity);
  const topIdx = new Int32Array(K).fill(-1);

  for (let j = 0; j < trunkVerts.length; j++) {
    const cand = trunkVerts[j];
    const dx = rx - cand.x, dy = ry - cand.y, dz = rz - cand.z;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= topD2[K - 1]) continue;
    let pos = K - 1;
    while (pos > 0 && d2 < topD2[pos - 1]) {
      topD2[pos] = topD2[pos - 1];
      topIdx[pos] = topIdx[pos - 1];
      pos--;
    }
    topD2[pos] = d2;
    topIdx[pos] = j;
  }

  const accum = new Map<number, number>();
  const epsD2 = 1e-6;
  for (let m = 0; m < K; m++) {
    const j = topIdx[m];
    if (j < 0) continue;
    const cand = trunkVerts[j];
    const kernelW = 1.0 / (topD2[m] + epsD2);
    for (let k = 0; k < 4; k++) {
      const bw = cand.bw[k];
      if (bw <= 0) continue;
      accum.set(cand.bi[k], (accum.get(cand.bi[k]) || 0) + kernelW * bw);
    }
  }

  const sorted = Array.from(accum.entries()).sort((a, b) => b[1] - a[1]).slice(0, 4);
  let wTotal = 0;
  for (let k = 0; k < sorted.length; k++) wTotal += sorted[k][1];

  const ids: [number, number, number, number] = [0, 0, 0, 0];
  const weights: [number, number, number, number] = [0, 0, 0, 0];
  for (let k = 0; k < sorted.length; k++) {
    ids[k] = sorted[k][0];
    weights[k] = wTotal > 0 ? sorted[k][1] / wTotal : 0;
  }
  return { ids, weights };
}

function buildLbsPinDriver(
  dancer: DancerRig,
  trunkVerts: TrunkVertSample[],
  simPositions: Float32Array,
  pinnedIndices: number[],
) {
  const bones = dancer.skinnedMesh.skeleton.bones;
  const numBones = bones.length;
  const bindWorldInv = bones.map((b) => new THREE.Matrix4().copy(b.matrixWorld).invert());

  const count = pinnedIndices.length;
  const indicesU32 = new Uint32Array(pinnedIndices);
  const restWorld = new Float32Array(count * 3);
  const boneIds = new Uint16Array(count * 4);
  const boneWeights = new Float32Array(count * 4);
  const targetsOut = new Float32Array(count * 3);
  const usedBoneSet = new Set<number>();

  for (let p = 0; p < count; p++) {
    const vi = indicesU32[p];
    const rx = simPositions[vi * 3 + 0];
    const ry = simPositions[vi * 3 + 1];
    const rz = simPositions[vi * 3 + 2];
    restWorld[p * 3 + 0] = rx;
    restWorld[p * 3 + 1] = ry;
    restWorld[p * 3 + 2] = rz;
    targetsOut[p * 3 + 0] = rx;
    targetsOut[p * 3 + 1] = ry;
    targetsOut[p * 3 + 2] = rz;

    const { ids, weights } = transferSmoothSkinWeights(trunkVerts, rx, ry, rz);
    for (let k = 0; k < 4; k++) {
      boneIds[p * 4 + k] = ids[k];
      boneWeights[p * 4 + k] = weights[k];
      if (weights[k] > 0) usedBoneSet.add(ids[k]);
    }
  }

  const usedBones = Array.from(usedBoneSet);
  const skinDeltas = Array.from({ length: numBones }, () => new THREE.Matrix4());

  function evaluate(): Float32Array {
    for (let i = 0; i < usedBones.length; i++) {
      const bi = usedBones[i];
      skinDeltas[bi].multiplyMatrices(bones[bi].matrixWorld, bindWorldInv[bi]);
    }
    for (let p = 0; p < count; p++) {
      const rx = restWorld[p * 3 + 0], ry = restWorld[p * 3 + 1], rz = restWorld[p * 3 + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let k = 0; k < 4; k++) {
        const w = boneWeights[p * 4 + k];
        if (w <= 0) continue;
        const m = skinDeltas[boneIds[p * 4 + k]].elements;
        ox += (m[0] * rx + m[4] * ry + m[8] * rz + m[12]) * w;
        oy += (m[1] * rx + m[5] * ry + m[9] * rz + m[13]) * w;
        oz += (m[2] * rx + m[6] * ry + m[10] * rz + m[14]) * w;
      }
      targetsOut[p * 3 + 0] = ox;
      targetsOut[p * 3 + 1] = oy;
      targetsOut[p * 3 + 2] = oz;
    }
    return targetsOut;
  }

  return { indices: indicesU32, targets: targetsOut, evaluate };
}

function shiftGeometryY(geom: THREE.BufferGeometry, dy: number): void {
  const pos = geom.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) pos.setY(i, pos.getY(i) + dy);
  pos.needsUpdate = true;
  geom.computeBoundingSphere();
}

interface BonePose {
  pos: THREE.Vector3;
  quat: THREE.Quaternion;
}

function snapshotSkeletonPose(bones: THREE.Bone[]): BonePose[] {
  return bones.map((b) => ({ pos: b.position.clone(), quat: b.quaternion.clone() }));
}

function applyBlendedPose(bones: THREE.Bone[], poseA: BonePose[], poseB: BonePose[], t: number, dancer: DancerRig): void {
  const s = t * t * (3 - 2 * t);
  for (let i = 0; i < bones.length; i++) {
    bones[i].position.lerpVectors(poseA[i].pos, poseB[i].pos, s);
    bones[i].quaternion.slerpQuaternions(poseA[i].quat, poseB[i].quat, s);
  }
  dancer.root.updateMatrixWorld(true);
  dancer.skeleton.update();
}

export interface GownStretchMetrics {
  readonly maxStretchRatio: number;
  readonly p99StretchRatio: number;
  readonly minY: number;
  readonly maxY: number;
  readonly freeMaxY?: number;
  readonly lowerMaxY?: number;
  readonly maxUpLift?: number;
  readonly maxUpLiftRestY?: number;
  readonly edgeCount: number;
  readonly worstRestY: number;
  readonly worstPinned: [boolean, boolean];
}

export interface SkinPokeThroughMetrics {
  /** Distinct posed mannequin body skin vertices visibly poking > 2 mm in front of the gown. */
  readonly pokeCount: number;
  /** Poking torso/pelvis/waist/bust/back skin vertices (bindY >= 0.82 m above dais). */
  readonly torsoPokeCount: number;
  /** Poking thigh/knee/shin/ankle skin vertices (bindY < 0.82 m above dais). */
  readonly legPokeCount: number;
  /** Maximum outward poke-through depth in meters. */
  readonly maxPokeDepth: number;
  /** Bind-pose height above dais (m) of the worst poking skin vertex. */
  readonly worstBindY: number;
  /** Bind-pose X and Z of the worst poking skin vertex (positive Z = front, negative Z = back). */
  readonly worstBindXZ: [number, number];
}

export interface DressClothSimulation {
  readonly world: World;
  readonly gownBody: ClothBody;
  readonly capeBody: ClothBody;
  readonly gownBinding: ThreeBinding;
  readonly capeBinding: ThreeBinding;
  readonly syncGroup: ThreeSyncGroup;
  readonly colliderRig: BodyColliderRig;
  readonly gpuErrors: string[];
  readonly nanEvents: number;
  runPreroll(): Promise<void>;
  resetAndPreroll(): Promise<void>;
  stepFrame(frameDt: number): number;
  stepFixed(substeps: number): Promise<void>;
  measureGownStretch(): Promise<GownStretchMetrics>;
  measureCapeStretch(): Promise<GownStretchMetrics>;
  measureBodyPenetration(): Promise<BodyPenetrationMetrics>;
  measureSkinPokeThrough(): Promise<SkinPokeThroughMetrics>;
  measureSubstepMs(batches?: number, substepsPerBatch?: number): Promise<number>;
  dispose(): void;
}

export async function createDressClothSimulation(
  renderer: THREE.WebGPURenderer,
  scene: THREE.Scene,
  dancer: DancerRig,
  dress: CoutureDress,
  onStatus?: (msg: string) => void,
): Promise<DressClothSimulation> {
  const rawDevice = getWebGPUDevice(renderer);
  if (!rawDevice) {
    throw new Error('Could not extract WebGPU GPUDevice from Three.js WebGPURenderer.');
  }
  const device: GPUDevice = rawDevice;

  const gpuErrors: string[] = [];
  const onUncapturedError = (e: Event) => {
    gpuErrors.push((e as GPUUncapturedErrorEvent).error.message);
  };
  device.addEventListener('uncapturederror', onUncapturedError);

  // 1. Clean bind T-pose for axial-trunk-only LBS weight transfer (zero clavicle/arm/thigh/head bleed)
  dancer.setStaticPose(true);
  dancer.skeleton.pose();
  dancer.root.updateMatrixWorld(true);
  dancer.skeleton.update();

  const bodiceTrunkVerts = sampleBindTrunkSkinField(dancer, AXIAL_TRUNK_BONES, BODICE_KEEP_BONES);
  const collarTrunkVerts = sampleBindTrunkSkinField(dancer, UPPER_TRUNK_BONES);
  const collarPinWorldY = PLATFORM_TOP_Y + 1.436;

  if (dress.group.parent !== scene) scene.add(dress.group);
  dress.group.position.set(0, 0, 0);
  dress.group.rotation.set(0, 0, 0);
  dress.group.scale.set(1, 1, 1);
  dress.group.updateMatrixWorld(true);

  shiftGeometryY(dress.gownMesh.geometry, PLATFORM_TOP_Y);
  shiftGeometryY(dress.capeMesh.geometry, PLATFORM_TOP_Y);

  // 2. Weld UV-seam duplicates for watertight cloth physics while keeping UV seams via renderToSim
  const gownWelded = weldSurfaceMesh(
    new Float32Array((dress.gownMesh.geometry.attributes.position as THREE.BufferAttribute).array),
    new Uint32Array(dress.gownMesh.geometry.index!.array),
    1e-4,
  );
  const capeWelded = weldSurfaceMesh(
    new Float32Array((dress.capeMesh.geometry.attributes.position as THREE.BufferAttribute).array),
    new Uint32Array(dress.capeMesh.geometry.index!.array),
    1e-4,
  );

  const gownCheck = validateClothMesh(gownWelded.simPositions, gownWelded.simTriangles);
  if (!gownCheck.valid) {
    throw new Error(`Invalid gown cloth mesh: ${gownCheck.issues.map((x) => x.message).join('; ')}`);
  }
  const capeCheck = validateClothMesh(capeWelded.simPositions, capeWelded.simTriangles);
  if (!capeCheck.valid) {
    throw new Error(`Invalid cape cloth mesh: ${capeCheck.issues.map((x) => x.message).join('; ')}`);
  }

  // 3. Create shared-GPUDevice NeDO World with kinematicInterpolation + dat-exact
  onStatus?.('Initializing Cloth Solver…');
  const world = await createWorld({
    device,
    gravity: [0, -9.81, 0],
    fixedDt: FIXED_DT,
    maxSubsteps: MAX_SUBSTEPS_PER_FRAME,
    solverIterations: 5,
    precision: 'auto',
    kinematicInterpolation: true,
    contact: {
      dat: true,
      datGamma: 0.85,
      selfContact: true,
      refreshMode: 'dat-exact',
      analyticSurfaceContact: true,
      queryRadius: 0.014,
      clothContactRadius: 0.0025,
      clothContactStiffness: 400,
      bodyContactRadius: 0.009,
      bodyContactStiffness: 1600,
      frictionEps: 0.015,
      filterRings: 1,
      restExclusionRadius: 0.016,
      vtPairCapacity: 65536,
      eePairCapacity: 131072,
    },
    preloadPipelines: ['cloth', 'selfContact', 'skinning', 'analyticSurface'],
  });

  let nanEvents = 0;
  world.on('nanDetected', () => {
    nanEvents++;
  });

  // 4. Full anatomical collider rig (trunk, bust, shoulders, arms, legs + dais floor plane)
  const colliderRig = createBodyColliderRig(world, dancer);

  // 5. Pin standing mock-neck collar on the gown & top 2 collar rows on the cape,
  //    plus graded soft AnimDrive springs (`world.addSpring`) across the fitted bodice
  //    (tight on bust/halter/armholes, smoothly feathering to 0 N/m at y = 1.05 m for a loose skirt!)
  const gownPinnedArr: number[] = [];
  const gownPinnedSet = new Set<number>();
  for (let i = 0; i < gownWelded.simVertexCount; i++) {
    if (gownWelded.simPositions[i * 3 + 1] >= collarPinWorldY) {
      gownPinnedArr.push(i);
      gownPinnedSet.add(i);
    }
  }

  // Detect open halter / armhole boundary edges so the side neckline hugs snugly with zero gaping
  const edgeCounts = new Map<string, number>();
  const tris = gownWelded.simTriangles;
  const countEdge = (a: number, b: number) => {
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    edgeCounts.set(k, (edgeCounts.get(k) ?? 0) + 1);
  };
  for (let t = 0; t < tris.length; t += 3) {
    countEdge(tris[t], tris[t + 1]);
    countEdge(tris[t + 1], tris[t + 2]);
    countEdge(tris[t + 2], tris[t]);
  }
  const openBorderVerts = new Set<number>();
  for (const [k, cnt] of edgeCounts.entries()) {
    if (cnt === 1) {
      const [a, b] = k.split(',').map(Number);
      openBorderVerts.add(a);
      openBorderVerts.add(b);
    }
  }

  const BODICE_FEATHER_LO = PLATFORM_TOP_Y + 1.05;
  const BODICE_FEATHER_HI = PLATFORM_TOP_Y + 1.16;
  const bodiceSpringVerts: number[] = [];
  const bodiceSpringStiffness: number[] = [];
  for (let i = 0; i < gownWelded.simVertexCount; i++) {
    if (gownPinnedSet.has(i)) continue;
    const wy = gownWelded.simPositions[i * 3 + 1];
    if (wy <= BODICE_FEATHER_LO) continue;
    const u = Math.min(1, Math.max(0, (wy - BODICE_FEATHER_LO) / (BODICE_FEATHER_HI - BODICE_FEATHER_LO)));
    const w = u * u * (3 - 2 * u); // smooth cubic feather: 0 at loose skirt -> 1 on shrink-wrapped bodice
    const isHalterEdge = openBorderVerts.has(i) && wy >= PLATFORM_TOP_Y + 1.16;
    const upperNeckBoost = Math.min(1, Math.max(0, (wy - (PLATFORM_TOP_Y + 1.28)) / 0.14));
    // Calibrated for smooth substep-interpolated AnimDrive: holds <0.3mm shrink-wrap clearance
    // and resists exterior cape shoulder wrap without blowing up solverGroup 0's global gradient RMS.
    const k = ((isHalterEdge ? 260 : 140) + 220 * upperNeckBoost) * w;
    if (k >= 2.0) {
      bodiceSpringVerts.push(i);
      bodiceSpringStiffness.push(k);
    }
  }

  const capePinnedSet = new Set<number>();
  const capeRowStride = dress.capeStride;
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < capeRowStride; c++) {
      const renderIdx = r * capeRowStride + c;
      if (renderIdx < capeWelded.renderToSim.length) {
        capePinnedSet.add(capeWelded.renderToSim[renderIdx]);
      }
    }
  }
  const capePinnedArr = Array.from(capePinnedSet);

  const gownLbs = buildLbsPinDriver(dancer, collarTrunkVerts, gownWelded.simPositions, gownPinnedArr);
  const bodiceLbs = buildLbsPinDriver(dancer, bodiceTrunkVerts, gownWelded.simPositions, bodiceSpringVerts);
  const capeLbs = buildLbsPinDriver(dancer, collarTrunkVerts, capeWelded.simPositions, capePinnedArr);

  const gownRestPos = new Float32Array(gownWelded.simPositions);
  const capeRestPos = new Float32Array(capeWelded.simPositions);

  // Precompute unique welded sim-mesh rest edges for exact edge-stretch diagnostics
  const gownEdgeA: number[] = [];
  const gownEdgeB: number[] = [];
  const gownEdgeRestLen: number[] = [];
  for (const k of edgeCounts.keys()) {
    const comma = k.indexOf(',');
    const a = Number(k.slice(0, comma));
    const b = Number(k.slice(comma + 1));
    const dx = gownRestPos[a * 3] - gownRestPos[b * 3];
    const dy = gownRestPos[a * 3 + 1] - gownRestPos[b * 3 + 1];
    const dz = gownRestPos[a * 3 + 2] - gownRestPos[b * 3 + 2];
    const len = Math.hypot(dx, dy, dz);
    if (len > 1e-4) {
      gownEdgeA.push(a);
      gownEdgeB.push(b);
      gownEdgeRestLen.push(len);
    }
  }
  const gownEdgeAU32 = new Uint32Array(gownEdgeA);
  const gownEdgeBU32 = new Uint32Array(gownEdgeB);
  const gownEdgeRestF32 = new Float32Array(gownEdgeRestLen);

  // Precompute unique cape edges & rest lengths for regression stretch verification
  const capeEdgeSeen = new Set<string>();
  const capeEdgeA: number[] = [];
  const capeEdgeB: number[] = [];
  const capeEdgeRestLen: number[] = [];
  for (let t = 0; t < capeWelded.simTriangles.length; t += 3) {
    const tri = [capeWelded.simTriangles[t], capeWelded.simTriangles[t + 1], capeWelded.simTriangles[t + 2]];
    for (let e = 0; e < 3; e++) {
      const a = Math.min(tri[e], tri[(e + 1) % 3]);
      const b = Math.max(tri[e], tri[(e + 1) % 3]);
      const key = `${a},${b}`;
      if (capeEdgeSeen.has(key)) continue;
      capeEdgeSeen.add(key);
      const len = Math.hypot(
        capeRestPos[a * 3] - capeRestPos[b * 3],
        capeRestPos[a * 3 + 1] - capeRestPos[b * 3 + 1],
        capeRestPos[a * 3 + 2] - capeRestPos[b * 3 + 2],
      );
      if (len > 1e-4) {
        capeEdgeA.push(a);
        capeEdgeB.push(b);
        capeEdgeRestLen.push(len);
      }
    }
  }
  const capeEdgeAU32 = new Uint32Array(capeEdgeA);
  const capeEdgeBU32 = new Uint32Array(capeEdgeB);
  const capeEdgeRestF32 = new Float32Array(capeEdgeRestLen);

  // 6. Coupled Full-Length Satin Gown + Sheer Chiffon Cape ClothBodies
  const gownBody = world.addCloth({
    positions: gownWelded.simPositions,
    triangles: gownWelded.simTriangles,
    pinnedVertices: gownLbs.indices,
    solverGroup: 0,
    collisionGroup: LAYER_GOWN,
    collisionMask: 0xffff,
    label: 'satin_gown',
    material: {
      density: 0.17,
      triKe: 28,
      triKa: 56,
      edgeKe: 0.00028,
      friction: 0.24,
      clothFriction: 0.20,
      dampingRate: 0.38,
      strainDamping: 0.0025,
      contactRadius: 0.009,
    },
  });

  // Attach graded AnimDrive springs to keep the bodice shrink-wrapped & couture-fitted
  // while smoothly releasing into the 100% loose flowing skirt below the waist.
  const bodiceSprings: SpringHandle[] = [];
  for (let s = 0; s < bodiceSpringVerts.length; s++) {
    const vi = bodiceSpringVerts[s];
    bodiceSprings.push(
      world.addSpring({
        body: gownBody,
        vertexIndex: vi,
        target: [
          gownWelded.simPositions[vi * 3],
          gownWelded.simPositions[vi * 3 + 1],
          gownWelded.simPositions[vi * 3 + 2],
        ],
        stiffness: bodiceSpringStiffness[s],
        maxForce: 14.0,
        damping: 0.28,
      }),
    );
  }

  const capeBody = world.addCloth({
    positions: capeWelded.simPositions,
    triangles: capeWelded.simTriangles,
    pinnedVertices: capeLbs.indices,
    solverGroup: 1,
    collisionGroup: LAYER_CAPE,
    collisionMask: 0xffff,
    label: 'chiffon_cape',
    material: {
      density: 0.11,
      triKe: 12,
      triKa: 24,
      edgeKe: 0.00014,
      friction: 0.20,
      clothFriction: 0.16,
      dampingRate: 0.75,
      strainDamping: 0.0022,
      contactRadius: 0.009,
    },
  });

  // 7. Zero-readback WebGPU ThreeBindings + single-submit ThreeSyncGroup
  const gownBinding = createThreeBinding({
    renderer,
    world,
    body: gownBody,
    mesh: dress.gownMesh,
    renderToSim: gownWelded.renderToSim,
    syncNormals: true,
    disableFrustumCulling: true,
  });

  const capeBinding = createThreeBinding({
    renderer,
    world,
    body: capeBody,
    mesh: dress.capeMesh,
    renderToSim: capeWelded.renderToSim,
    syncNormals: true,
    disableFrustumCulling: true,
  });

  const syncGroup = createThreeSyncGroup({
    renderer,
    world,
    bindings: [gownBinding, capeBinding],
    autoUpdateBounds: false,
  });

  let disposed = false;

  const _kinOpts = { teleport: false };
  function syncKinematicPins(teleport = false): void {
    if (disposed) return;
    _kinOpts.teleport = teleport;
    gownBody.setPinTargets(gownLbs.indices, gownLbs.evaluate(), _kinOpts);
    capeBody.setPinTargets(capeLbs.indices, capeLbs.evaluate(), _kinOpts);
    world.setSpringTargets(bodiceSprings, bodiceLbs.evaluate(), _kinOpts);
  }

  // Snapshot clean bind T-pose for preroll & reset
  const tPoseSnap = snapshotSkeletonPose(dancer.skeleton.bones);

  async function runPreroll(): Promise<void> {
    if (disposed) return;
    onStatus?.('Draping Silk Dress…');
    const bones = dancer.skeleton.bones;
    dancer.setStaticPose(true);
    dancer.resetActiveDanceToStart();
    const danceStartSnap = snapshotSkeletonPose(bones);

    applyBlendedPose(bones, tPoseSnap, tPoseSnap, 0, dancer);
    colliderRig.update(true);
    syncKinematicPins(true);

    // Smooth 90-substep preroll (0.50 s at 180 Hz, batched 3 substeps per submit using kinematicInterpolation)
    const totalSubsteps = 90;
    const chunk = 3;
    for (let s = chunk; s <= totalSubsteps; s += chunk) {
      if (disposed) return;
      applyBlendedPose(bones, tPoseSnap, danceStartSnap, s / totalSubsteps, dancer);
      colliderRig.update(false);
      syncKinematicPins(false);
      syncGroup.stepAndSync(chunk);
      if (s % 15 === 0) {
        await device.queue.onSubmittedWorkDone();
        if (disposed) return;
      }
    }
    await device.queue.onSubmittedWorkDone();
    if (disposed) return;

    dancer.resetActiveDanceToStart();
    dancer.setStaticPose(false);
  }

  async function resetAndPreroll(): Promise<void> {
    if (disposed) return;
    accumulator = 0;
    dancer.setStaticPose(true);
    applyBlendedPose(dancer.skeleton.bones, tPoseSnap, tPoseSnap, 0, dancer);
    colliderRig.update(true);
    gownBody.reset(gownRestPos);
    capeBody.reset(capeRestPos);
    syncKinematicPins(true);
    syncGroup.sync();
    await device.queue.onSubmittedWorkDone();
    if (disposed) return;
    await runPreroll();
  }

  // 8. Single-submit per-frame driver using kinematicInterpolation + ThreeSyncGroup
  let accumulator = 0;

  async function stepFixed(substeps: number): Promise<void> {
    if (disposed || substeps <= 0) return;
    let remaining = substeps;
    let submitted = 0;
    const frameBatch = Math.max(1, Math.round(1 / (60 * FIXED_DT)));
    while (remaining > 0) {
      if (disposed) return;
      const batch = Math.min(remaining, frameBatch);
      dancer.stepAnimation(batch * FIXED_DT);
      colliderRig.update();
      syncKinematicPins();
      syncGroup.stepAndSync(batch);
      remaining -= batch;
      submitted++;
      if (submitted % 8 === 0) {
        await device.queue.onSubmittedWorkDone();
        if (disposed) return;
      }
    }
    await device.queue.onSubmittedWorkDone();
  }

  function stepFrame(frameDt: number): number {
    if (disposed) return 0;
    const clampedDt = Math.min(frameDt, FIXED_DT * MAX_SUBSTEPS_PER_FRAME);
    accumulator += clampedDt;
    let substeps = Math.floor(accumulator / FIXED_DT);
    if (substeps > MAX_SUBSTEPS_PER_FRAME) {
      substeps = MAX_SUBSTEPS_PER_FRAME;
      accumulator = 0;
    } else {
      accumulator -= substeps * FIXED_DT;
    }
    if (substeps <= 0) return 0;

    // Advance animation once for the frame, update end-of-frame targets, and let
    // kinematicInterpolation + ThreeSyncGroup encode all substeps + GPU copies in 1 submit!
    dancer.stepAnimation(substeps * FIXED_DT);
    colliderRig.update();
    syncKinematicPins();
    syncGroup.stepAndSync(substeps);
    return substeps;
  }

  async function measureGownStretch(): Promise<GownStretchMetrics> {
    const pos = await gownBody.readPositions();
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      const y = pos[i + 1];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const nEdges = gownEdgeAU32.length;
    const ratios = new Float32Array(nEdges);
    let maxStretchRatio = 0;
    let worstEdgeIdx = 0;
    for (let e = 0; e < nEdges; e++) {
      const a = gownEdgeAU32[e] * 3;
      const b = gownEdgeBU32[e] * 3;
      const len = Math.hypot(pos[a] - pos[b], pos[a + 1] - pos[b + 1], pos[a + 2] - pos[b + 2]);
      const r = len / gownEdgeRestF32[e];
      ratios[e] = r;
      if (r > maxStretchRatio) {
        maxStretchRatio = r;
        worstEdgeIdx = e;
      }
    }
    ratios.sort();
    const p99Idx = Math.min(nEdges - 1, Math.floor(nEdges * 0.99));
    const wa = gownEdgeAU32[worstEdgeIdx] ?? 0;
    const wb = gownEdgeBU32[worstEdgeIdx] ?? 0;
    return {
      maxStretchRatio,
      p99StretchRatio: nEdges > 0 ? ratios[p99Idx] : 1,
      minY,
      maxY,
      edgeCount: nEdges,
      worstRestY: 0.5 * (gownRestPos[wa * 3 + 1] + gownRestPos[wb * 3 + 1]) - PLATFORM_TOP_Y,
      worstPinned: [gownPinnedSet.has(wa), gownPinnedSet.has(wb)],
    };
  }

  async function measureCapeStretch(): Promise<GownStretchMetrics> {
    const pos = await capeBody.readPositions();
    let minY = Infinity;
    let maxY = -Infinity;
    let freeMaxY = -Infinity;
    let lowerMaxY = -Infinity;
    let maxUpLift = -Infinity;
    let maxUpLiftRestY = 0;
    const nVerts = pos.length / 3;
    for (let v = 0; v < nVerts; v++) {
      const y = pos[v * 3 + 1];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (!capePinnedSet.has(v)) {
        if (y > freeMaxY) freeMaxY = y;
        const ry = capeRestPos[v * 3 + 1];
        if (ry < PLATFORM_TOP_Y + 1.0 && y > lowerMaxY) lowerMaxY = y;
        const lift = y - ry;
        if (lift > maxUpLift) {
          maxUpLift = lift;
          maxUpLiftRestY = ry - PLATFORM_TOP_Y;
        }
      }
    }
    const nEdges = capeEdgeAU32.length;
    const ratios = new Float32Array(nEdges);
    let maxStretchRatio = 0;
    let worstEdgeIdx = 0;
    for (let e = 0; e < nEdges; e++) {
      const a = capeEdgeAU32[e] * 3;
      const b = capeEdgeBU32[e] * 3;
      const len = Math.hypot(pos[a] - pos[b], pos[a + 1] - pos[b + 1], pos[a + 2] - pos[b + 2]);
      const r = len / capeEdgeRestF32[e];
      ratios[e] = r;
      if (r > maxStretchRatio) {
        maxStretchRatio = r;
        worstEdgeIdx = e;
      }
    }
    ratios.sort();
    const p99Idx = Math.min(nEdges - 1, Math.floor(nEdges * 0.99));
    const wa = capeEdgeAU32[worstEdgeIdx] ?? 0;
    const wb = capeEdgeBU32[worstEdgeIdx] ?? 0;
    return {
      maxStretchRatio,
      p99StretchRatio: nEdges > 0 ? ratios[p99Idx] : 1,
      minY,
      maxY,
      freeMaxY,
      lowerMaxY,
      maxUpLift,
      maxUpLiftRestY,
      edgeCount: nEdges,
      worstRestY: 0.5 * (capeRestPos[wa * 3 + 1] + capeRestPos[wb * 3 + 1]) - PLATFORM_TOP_Y,
      worstPinned: [capePinnedSet.has(wa), capePinnedSet.has(wb)],
    };
  }

  // Precompute outward triangle normal sign and open boundary edges for skin poke-through verification
  const gownTriangles = gownWelded.simTriangles;
  const openBorderEdgeA: number[] = [];
  const openBorderEdgeB: number[] = [];
  for (const [k, cnt] of edgeCounts.entries()) {
    if (cnt === 1) {
      const comma = k.indexOf(',');
      openBorderEdgeA.push(Number(k.slice(0, comma)));
      openBorderEdgeB.push(Number(k.slice(comma + 1)));
    }
  }
  const openBorderAU32 = new Uint32Array(openBorderEdgeA);
  const openBorderBU32 = new Uint32Array(openBorderEdgeB);

  let outwardDotSum = 0;
  for (let t = 0; t < gownTriangles.length; t += 3) {
    const i0 = gownTriangles[t] * 3, i1 = gownTriangles[t + 1] * 3, i2 = gownTriangles[t + 2] * 3;
    const ax = gownRestPos[i0], ay = gownRestPos[i0 + 1], az = gownRestPos[i0 + 2];
    const bx = gownRestPos[i1], by = gownRestPos[i1 + 1], bz = gownRestPos[i1 + 2];
    const cx = gownRestPos[i2], cy = gownRestPos[i2 + 1], cz = gownRestPos[i2 + 2];
    const nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
    const nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const mx = (ax + bx + cx) / 3;
    const mz = (az + bz + cz) / 3 + 0.04;
    outwardDotSum += nx * mx + nz * mz;
  }
  const gownOutwardSign = outwardDotSum >= 0 ? 1 : -1;

  // Precompute mannequin body-skin vertex list (trunk, pelvis, waist, bust, back, legs; excluding arms/hands/head)
  const skinMesh = dancer.skinnedMesh;
  const skinPosAttr = skinMesh.geometry.attributes.position as THREE.BufferAttribute;
  const skinIdxAttr = skinMesh.geometry.attributes.skinIndex as THREE.BufferAttribute;
  const skinWgtAttr = skinMesh.geometry.attributes.skinWeight as THREE.BufferAttribute;
  const excludeSkinBones = new Set<number>();
  skinMesh.skeleton.bones.forEach((b, bi) => {
    const cname = b.name.replace(/^mixamorig[:_]?/i, '');
    if (/^(Left|Right)(Arm|ForeArm|Hand)|^Head|^Neck/.test(cname)) {
      excludeSkinBones.add(bi);
    }
  });
  const bodySkinIdxList: number[] = [];
  const bodySkinBindYList: number[] = [];
  const bodySkinBindXList: number[] = [];
  const bodySkinBindZList: number[] = [];
  const _bindV = new THREE.Vector3();
  for (let i = 0; i < skinPosAttr.count; i++) {
    let exclW = 0;
    if (excludeSkinBones.has(skinIdxAttr.getX(i))) exclW += skinWgtAttr.getX(i);
    if (excludeSkinBones.has(skinIdxAttr.getY(i))) exclW += skinWgtAttr.getY(i);
    if (excludeSkinBones.has(skinIdxAttr.getZ(i))) exclW += skinWgtAttr.getZ(i);
    if (excludeSkinBones.has(skinIdxAttr.getW(i))) exclW += skinWgtAttr.getW(i);
    if (exclW > 0.30) continue;
    _bindV.fromBufferAttribute(skinPosAttr, i);
    skinMesh.applyBoneTransform(i, _bindV);
    _bindV.applyMatrix4(skinMesh.matrixWorld);
    const relY = _bindV.y - PLATFORM_TOP_Y;
    if (relY < 0.08 || relY > 1.40) continue;
    bodySkinIdxList.push(i);
    bodySkinBindYList.push(relY);
    bodySkinBindXList.push(_bindV.x);
    bodySkinBindZList.push(_bindV.z);
  }
  const bodySkinIndices = new Uint32Array(bodySkinIdxList);
  const bodySkinBindY = new Float32Array(bodySkinBindYList);
  const bodySkinBindX = new Float32Array(bodySkinBindXList);
  const bodySkinBindZ = new Float32Array(bodySkinBindZList);

  async function measureBodyPenetration(): Promise<BodyPenetrationMetrics> {
    const pos = await gownBody.readPositions();
    return colliderRig.measureBodyPenetration(pos, gownTriangles);
  }

  async function measureSkinPokeThrough(): Promise<SkinPokeThroughMetrics> {
    const gPos = await gownBody.readPositions();
    dancer.root.updateMatrixWorld(true);
    skinMesh.skeleton.update();

    // Pose full mannequin vertices & compute exact smooth posed outward vertex normals
    const nSkin = skinPosAttr.count;
    const posedPos = new Float32Array(nSkin * 3);
    const posedNorm = new Float32Array(nSkin * 3);
    const v = new THREE.Vector3();
    for (let i = 0; i < nSkin; i++) {
      v.fromBufferAttribute(skinPosAttr, i);
      skinMesh.applyBoneTransform(i, v);
      v.applyMatrix4(skinMesh.matrixWorld);
      posedPos[i * 3] = v.x;
      posedPos[i * 3 + 1] = v.y;
      posedPos[i * 3 + 2] = v.z;
    }
    const skinTriIdx = skinMesh.geometry.index?.array;
    if (skinTriIdx) {
      for (let t = 0; t < skinTriIdx.length; t += 3) {
        const i0 = skinTriIdx[t] * 3, i1 = skinTriIdx[t + 1] * 3, i2 = skinTriIdx[t + 2] * 3;
        const ax = posedPos[i0], ay = posedPos[i0 + 1], az = posedPos[i0 + 2];
        const bx = posedPos[i1], by = posedPos[i1 + 1], bz = posedPos[i1 + 2];
        const cx = posedPos[i2], cy = posedPos[i2 + 1], cz = posedPos[i2 + 2];
        const nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        const nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        posedNorm[i0] += nx; posedNorm[i0 + 1] += ny; posedNorm[i0 + 2] += nz;
        posedNorm[i1] += nx; posedNorm[i1 + 1] += ny; posedNorm[i1 + 2] += nz;
        posedNorm[i2] += nx; posedNorm[i2 + 1] += ny; posedNorm[i2 + 2] += nz;
      }
      for (let i = 0; i < nSkin; i++) {
        const o = i * 3;
        const l = Math.hypot(posedNorm[o], posedNorm[o + 1], posedNorm[o + 2]);
        if (l > 1e-8) {
          posedNorm[o] /= l; posedNorm[o + 1] /= l; posedNorm[o + 2] /= l;
        }
      }
    }

    // Build simple Y-binned index of gown triangles for fast skin-vertex lookup
    const NUM_BINS = 40;
    const binMinY = PLATFORM_TOP_Y - 0.1;
    const binMaxY = PLATFORM_TOP_Y + 1.8;
    const binScale = NUM_BINS / (binMaxY - binMinY);
    const bins: number[][] = Array.from({ length: NUM_BINS }, () => []);
    const nGownTris = gownTriangles.length / 3;
    const triAx = new Float32Array(nGownTris), triAy = new Float32Array(nGownTris), triAz = new Float32Array(nGownTris);
    const triAbx = new Float32Array(nGownTris), triAby = new Float32Array(nGownTris), triAbz = new Float32Array(nGownTris);
    const triAcx = new Float32Array(nGownTris), triAcy = new Float32Array(nGownTris), triAcz = new Float32Array(nGownTris);
    const triNx = new Float32Array(nGownTris), triNy = new Float32Array(nGownTris), triNz = new Float32Array(nGownTris);
    const triAreaSq = new Float32Array(nGownTris);
    const triLoX = new Float32Array(nGownTris), triHiX = new Float32Array(nGownTris);
    const triLoY = new Float32Array(nGownTris), triHiY = new Float32Array(nGownTris);
    const triLoZ = new Float32Array(nGownTris), triHiZ = new Float32Array(nGownTris);

    for (let t = 0; t < nGownTris; t++) {
      const i0 = gownTriangles[t * 3] * 3, i1 = gownTriangles[t * 3 + 1] * 3, i2 = gownTriangles[t * 3 + 2] * 3;
      const ax = gPos[i0], ay = gPos[i0 + 1], az = gPos[i0 + 2];
      const bx = gPos[i1], by = gPos[i1 + 1], bz = gPos[i1 + 2];
      const cx = gPos[i2], cy = gPos[i2 + 1], cz = gPos[i2 + 2];
      const abx = bx - ax, aby = by - ay, abz = bz - az;
      const acx = cx - ax, acy = cy - ay, acz = cz - az;
      const nx = (aby * acz - abz * acy) * gownOutwardSign;
      const ny = (abz * acx - abx * acz) * gownOutwardSign;
      const nz = (abx * acy - aby * acx) * gownOutwardSign;
      const areaSq = nx * nx + ny * ny + nz * nz;
      if (areaSq <= 1e-12) continue;
      const invLen = 1 / Math.sqrt(areaSq);
      triAx[t] = ax; triAy[t] = ay; triAz[t] = az;
      triAbx[t] = abx; triAby[t] = aby; triAbz[t] = abz;
      triAcx[t] = acx; triAcy[t] = acy; triAcz[t] = acz;
      triNx[t] = nx * invLen; triNy[t] = ny * invLen; triNz[t] = nz * invLen;
      triAreaSq[t] = areaSq;
      const loY = Math.min(ay, by, cy) - 0.025;
      const hiY = Math.max(ay, by, cy) + 0.025;
      triLoX[t] = Math.min(ax, bx, cx) - 0.025; triHiX[t] = Math.max(ax, bx, cx) + 0.025;
      triLoY[t] = loY; triHiY[t] = hiY;
      triLoZ[t] = Math.min(az, bz, cz) - 0.025; triHiZ[t] = Math.max(az, bz, cz) + 0.025;
      const b0 = Math.max(0, Math.min(NUM_BINS - 1, Math.floor((loY - binMinY) * binScale)));
      const b1 = Math.max(0, Math.min(NUM_BINS - 1, Math.floor((hiY - binMinY) * binScale)));
      for (let b = b0; b <= b1; b++) bins[b].push(t);
    }

    const isNearOpenBorder = (px: number, py: number, pz: number): boolean => {
      const threshSq = 0.014 * 0.014;
      for (let e = 0; e < openBorderAU32.length; e++) {
        const a = openBorderAU32[e] * 3, b = openBorderBU32[e] * 3;
        const ax = gPos[a], ay = gPos[a + 1], az = gPos[a + 2];
        const dx = gPos[b] - ax, dy = gPos[b + 1] - ay, dz = gPos[b + 2] - az;
        const l2 = dx * dx + dy * dy + dz * dz;
        const t = l2 > 1e-12 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / l2)) : 0;
        const ex = px - (ax + t * dx), ey = py - (ay + t * dy), ez = pz - (az + t * dz);
        if (ex * ex + ey * ey + ez * ez < threshSq) return true;
      }
      return false;
    };

    let pokeCount = 0;
    let torsoPokeCount = 0;
    let legPokeCount = 0;
    let maxPokeDepth = 0;
    let worstBindY = 0;
    let worstBindX = 0;
    let worstBindZ = 0;

    for (let si = 0; si < bodySkinIndices.length; si++) {
      const idx = bodySkinIndices[si];
      const o = idx * 3;
      const sx = posedPos[o], sy = posedPos[o + 1], sz = posedPos[o + 2];
      const snx = posedNorm[o], sny = posedNorm[o + 1], snz = posedNorm[o + 2];
      const binIdx = Math.floor((sy - binMinY) * binScale);
      if (binIdx < 0 || binIdx >= NUM_BINS) continue;
      const candTris = bins[binIdx];
      let bestPoke = 0;
      for (let ci = 0; ci < candTris.length; ci++) {
        const t = candTris[ci];
        if (sx < triLoX[t] || sx > triHiX[t] || sy < triLoY[t] || sy > triHiY[t] || sz < triLoZ[t] || sz > triHiZ[t]) {
          continue;
        }
        const ntx = triNx[t], nty = triNy[t], ntz = triNz[t];
        // Same-facing outward normal check (ignores opposite side of body or back of leg behind slit)
        if (snx * ntx + sny * nty + snz * ntz <= 0.30) continue;
        const pax = sx - triAx[t], pay = sy - triAy[t], paz = sz - triAz[t];
        const depth = pax * ntx + pay * nty + paz * ntz;
        if (depth <= 0.0025 || depth >= 0.024) continue;
        // Project onto triangle plane and check interior barycentrics
        const px = pax - depth * ntx;
        const py = pay - depth * nty;
        const pz = paz - depth * ntz;
        const abx = triAbx[t], aby = triAby[t], abz = triAbz[t];
        const acx = triAcx[t], acy = triAcy[t], acz = triAcz[t];
        const rawNx = (aby * acz - abz * acy);
        const rawNy = (abz * acx - abx * acz);
        const rawNz = (abx * acy - aby * acx);
        const invA2 = 1 / triAreaSq[t];
        const c1x = py * acz - pz * acy, c1y = pz * acx - px * acz, c1z = px * acy - py * acx;
        const vCoord = (c1x * rawNx + c1y * rawNy + c1z * rawNz) * invA2;
        const c2x = aby * pz - abz * py, c2y = abz * px - abx * pz, c2z = abx * py - aby * px;
        const wCoord = (c2x * rawNx + c2y * rawNy + c2z * rawNz) * invA2;
        const uCoord = 1 - vCoord - wCoord;
        if (uCoord >= 0.01 && vCoord >= 0.01 && wCoord >= 0.01) {
          if (depth > bestPoke) bestPoke = depth;
        }
      }
      if (bestPoke > 0 && !isNearOpenBorder(sx, sy, sz)) {
        pokeCount++;
        const bindY = bodySkinBindY[si];
        if (bindY >= 0.82) torsoPokeCount++;
        else legPokeCount++;
        if (bestPoke > maxPokeDepth) {
          maxPokeDepth = bestPoke;
          worstBindY = bindY;
          worstBindX = bodySkinBindX[si];
          worstBindZ = bodySkinBindZ[si];
        }
      }
    }

    return { pokeCount, torsoPokeCount, legPokeCount, maxPokeDepth, worstBindY, worstBindXZ: [worstBindX, worstBindZ] };
  }

  async function measureSubstepMs(batches = 18, substepsPerBatch = 3): Promise<number> {
    if (disposed) return 0;
    // Warm up 2 batches
    for (let w = 0; w < 2; w++) {
      dancer.stepAnimation(substepsPerBatch * FIXED_DT);
      colliderRig.update();
      syncKinematicPins();
      syncGroup.stepAndSync(substepsPerBatch);
    }
    await device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let b = 0; b < batches; b++) {
      dancer.stepAnimation(substepsPerBatch * FIXED_DT);
      colliderRig.update();
      syncKinematicPins();
      syncGroup.stepAndSync(substepsPerBatch);
    }
    await device.queue.onSubmittedWorkDone();
    const elapsed = performance.now() - t0;
    return elapsed / (batches * substepsPerBatch);
  }

  return {
    world,
    gownBody,
    capeBody,
    gownBinding,
    capeBinding,
    syncGroup,
    colliderRig,
    gpuErrors,
    get nanEvents() {
      return nanEvents;
    },
    runPreroll,
    resetAndPreroll,
    stepFrame,
    stepFixed,
    measureGownStretch,
    measureCapeStretch,
    measureBodyPenetration,
    measureSkinPokeThrough,
    measureSubstepMs,
    dispose() {
      if (disposed) return;
      disposed = true;
      device.removeEventListener('uncapturederror', onUncapturedError);
      for (let s = 0; s < bodiceSprings.length; s++) bodiceSprings[s].dispose();
      syncGroup.dispose();
      gownBinding.dispose();
      capeBinding.dispose();
      colliderRig.dispose();
      world.dispose();
    },
  };
}

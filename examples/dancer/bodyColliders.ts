/**
 * Full-coverage anatomical body collider rig fitted directly to `dancer-model.glb`'s
 * bind-pose skin cloud. All trunk, bust, shoulder, arm, and leg colliders share `LAYER_BOTH`
 * so the unified full-length satin gown and sheer chiffon cape drape seamlessly across the
 * entire body with `nedo-web-sim`'s 126-collider per-body GPU culling capacity.
 */
import * as THREE from 'three/webgpu';
import type { Collider, World } from '../../src/index.ts';
import type { DancerRig } from './dancer.ts';
import { PLATFORM_TOP_Y } from './studio.ts';

const _mid = new THREE.Vector3();
const _qNow = new THREE.Quaternion();
const _qDelta = new THREE.Quaternion();
const _sTmp = new THREE.Vector3();
const _pTmp = new THREE.Vector3();
const _rotA = new THREE.Vector3();

function fitSliceCapsule(
  allVerts: Float32Array,
  boneIdx4: Uint16Array,
  boneWgt4: Float32Array,
  boneIndexSet: Set<number>,
  pA: THREE.Vector3,
  pB: THREE.Vector3,
  tStart: number,
  tEnd: number,
  pad = 0.006,
  minR = 0.025,
  maxR = 0.14,
): { a: THREE.Vector3; b: THREE.Vector3; radius: number } {
  const abx = pB.x - pA.x;
  const aby = pB.y - pA.y;
  const abz = pB.z - pA.z;
  const abLen2 = abx * abx + aby * aby + abz * abz;
  const n = allVerts.length / 3;

  const tMid = 0.5 * (tStart + tEnd);
  let sx0 = 0, sy0 = 0, sz0 = 0, c0 = 0;
  let sx1 = 0, sy1 = 0, sz1 = 0, c1 = 0;
  const sliceVerts: number[] = [];

  for (let i = 0; i < n; i++) {
    let wMatch = 0;
    const o4 = i * 4;
    if (boneIndexSet.has(boneIdx4[o4])) wMatch += boneWgt4[o4];
    if (boneIndexSet.has(boneIdx4[o4 + 1])) wMatch += boneWgt4[o4 + 1];
    if (boneIndexSet.has(boneIdx4[o4 + 2])) wMatch += boneWgt4[o4 + 2];
    if (boneIndexSet.has(boneIdx4[o4 + 3])) wMatch += boneWgt4[o4 + 3];
    if (wMatch < 0.25) continue;
    const vx = allVerts[i * 3 + 0];
    const vy = allVerts[i * 3 + 1];
    const vz = allVerts[i * 3 + 2];
    const t = abLen2 > 1e-8 ? ((vx - pA.x) * abx + (vy - pA.y) * aby + (vz - pA.z) * abz) / abLen2 : 0.5;
    if (t < tStart - 0.06 || t > tEnd + 0.06) continue;
    sliceVerts.push(vx, vy, vz);
    if (t <= tMid) {
      sx0 += vx; sy0 += vy; sz0 += vz; c0++;
    } else {
      sx1 += vx; sy1 += vy; sz1 += vz; c1++;
    }
  }

  const endA = new THREE.Vector3().lerpVectors(pA, pB, tStart);
  const endB = new THREE.Vector3().lerpVectors(pA, pB, tEnd);

  if (c0 >= 6) {
    const cx = sx0 / c0, cy = sy0 / c0, cz = sz0 / c0;
    const proj = abLen2 > 1e-8 ? ((cx - pA.x) * abx + (cy - pA.y) * aby + (cz - pA.z) * abz) / abLen2 : tStart;
    endA.x += (cx - (pA.x + abx * proj)) * 0.85;
    endA.y += (cy - (pA.y + aby * proj)) * 0.85;
    endA.z += (cz - (pA.z + abz * proj)) * 0.85;
  }
  if (c1 >= 6) {
    const cx = sx1 / c1, cy = sy1 / c1, cz = sz1 / c1;
    const proj = abLen2 > 1e-8 ? ((cx - pA.x) * abx + (cy - pA.y) * aby + (cz - pA.z) * abz) / abLen2 : tEnd;
    endB.x += (cx - (pA.x + abx * proj)) * 0.85;
    endB.y += (cy - (pA.y + aby * proj)) * 0.85;
    endB.z += (cz - (pA.z + abz * proj)) * 0.85;
  }

  const sdx = endB.x - endA.x, sdy = endB.y - endA.y, sdz = endB.z - endA.z;
  const sLen2 = sdx * sdx + sdy * sdy + sdz * sdz;
  const dists: number[] = [];
  for (let i = 0; i < sliceVerts.length; i += 3) {
    const vx = sliceVerts[i], vy = sliceVerts[i + 1], vz = sliceVerts[i + 2];
    const u = sLen2 > 1e-8 ? Math.max(0, Math.min(1, ((vx - endA.x) * sdx + (vy - endA.y) * sdy + (vz - endA.z) * sdz) / sLen2)) : 0;
    const d = Math.hypot(vx - (endA.x + sdx * u), vy - (endA.y + sdy * u), vz - (endA.z + sdz * u));
    if (d <= maxR * 1.45) dists.push(d);
  }

  if (dists.length < 4) return { a: endA, b: endB, radius: minR };
  dists.sort((u, v) => u - v);
  const pMax = dists[dists.length - 1];
  return { a: endA, b: endB, radius: Math.max(minR, Math.min(maxR, pMax + pad)) };
}

function sampleWorldBindBody(dancer: DancerRig) {
  const mesh = dancer.skinnedMesh;
  const posAttr = mesh.geometry.attributes.position as THREE.BufferAttribute;
  const idxAttr = mesh.geometry.attributes.skinIndex as THREE.BufferAttribute;
  const wgtAttr = mesh.geometry.attributes.skinWeight as THREE.BufferAttribute;
  const count = posAttr.count;

  dancer.root.updateMatrixWorld(true);
  mesh.skeleton.update();

  const worldVerts = new Float32Array(count * 3);
  const boneIdx4 = new Uint16Array(count * 4);
  const boneWgt4 = new Float32Array(count * 4);
  const tv = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    tv.fromBufferAttribute(posAttr, i);
    mesh.applyBoneTransform(i, tv);
    tv.applyMatrix4(mesh.matrixWorld);
    worldVerts[i * 3 + 0] = tv.x;
    worldVerts[i * 3 + 1] = tv.y;
    worldVerts[i * 3 + 2] = tv.z;

    const o4 = i * 4;
    boneIdx4[o4 + 0] = idxAttr.getX(i);
    boneIdx4[o4 + 1] = idxAttr.getY(i);
    boneIdx4[o4 + 2] = idxAttr.getZ(i);
    boneIdx4[o4 + 3] = idxAttr.getW(i);
    boneWgt4[o4 + 0] = wgtAttr.getX(i);
    boneWgt4[o4 + 1] = wgtAttr.getY(i);
    boneWgt4[o4 + 2] = wgtAttr.getZ(i);
    boneWgt4[o4 + 3] = wgtAttr.getW(i);
  }

  const canonicalToIndex = new Map<string, number>();
  mesh.skeleton.bones.forEach((b, bi) => {
    canonicalToIndex.set(b.name.replace(/^mixamorig[:_]?/i, ''), bi);
  });

  return { worldVerts, boneIdx4, boneWgt4, canonicalToIndex };
}

export const LAYER_GOWN = 0x0001;
export const LAYER_CAPE = 0x0002;
const LAYER_BOTH = LAYER_GOWN | LAYER_CAPE;

type RigEntry =
  | {
      kind: 'capsule';
      bone: THREE.Bone;
      localMid: THREE.Vector3;
      baseCapA: THREE.Vector3;
      initQuatInv: THREE.Quaternion;
      prevQuat: THREE.Quaternion;
      radius: number;
      collider: Collider;
      label: string;
      isLeg: boolean;
      affectsGown: boolean;
      curA: [number, number, number];
      curB: [number, number, number];
    }
  | {
      kind: 'sphere';
      bone: THREE.Bone;
      localCenter: THREE.Vector3;
      radius: number;
      collider: Collider;
      label: string;
      isLeg: boolean;
      affectsGown: boolean;
      curA: [number, number, number];
    };

export interface BodyPenetrationMetrics {
  /** Minimum exact triangle-to-collider gap (negative = inside) across all leg/knee/calf/foot colliders. */
  minLegTriGap: number;
  /** Triangles whose interior/edge penetrates > 8 mm into any leg/knee/calf/foot capsule or sphere. */
  piercedLegTris: number;
  /** Triangles whose interior/edge penetrates > 15 mm into any leg/knee/calf/foot capsule or sphere (impalement). */
  deepPiercedLegTris: number;
  worstLegLabel: string;
  /** Minimum exact triangle-to-collider gap across pelvis/glute/waist/hip colliders affecting the gown. */
  minTorsoTriGap: number;
  /** Triangles whose interior/edge penetrates > 8 mm into pelvis/glute/waist/hip colliders. */
  penetratedTorsoTris: number;
  worstTorsoLabel: string;
}

export interface BodyColliderRig {
  readonly count: number;
  readonly floorCollider: Collider;
  update(teleport?: boolean): void;
  /** Diagnostic helper: returns worst vertex penetration depth (negative = inside) against leg/calf/foot capsules. */
  measureLegPenetration(positions: Float32Array): { minGap: number; deepCount: number; worstLabel: string };
  /** Exact triangle-interior vs collider penetration check across all gown-colliding leg and pelvis/waist colliders. */
  measureBodyPenetration(positions: Float32Array, triangles: Uint32Array): BodyPenetrationMetrics;
  dispose(): void;
}

export function createBodyColliderRig(world: World, dancer: DancerRig): BodyColliderRig {
  const { bonesByName } = dancer;
  const { worldVerts, boneIdx4, boneWgt4, canonicalToIndex } = sampleWorldBindBody(dancer);

  const boneSet = (...names: string[]): Set<number> => {
    const s = new Set<number>();
    for (const nm of names) {
      const idx = canonicalToIndex.get(nm);
      if (idx !== undefined) s.add(idx);
    }
    return s;
  };

  const wp = (name: string): THREE.Vector3 => {
    const b = bonesByName.get(name);
    if (!b) throw new Error(`Missing Mixamo bone "${name}" for body collider rig`);
    return b.getWorldPosition(new THREE.Vector3());
  };

  const lerpV = (a: THREE.Vector3, b: THREE.Vector3, t: number) => new THREE.Vector3().lerpVectors(a, b, t);
  const addV = (v: THREE.Vector3, dx: number, dy: number, dz: number) => new THREE.Vector3(v.x + dx, v.y + dy, v.z + dz);

  const pHips = wp('Hips');
  const pSpine = wp('Spine');
  const pSpine1 = wp('Spine1');
  const pSpine2 = wp('Spine2');
  const pNeck = wp('Neck');
  const pHead = wp('Head');
  const pLSh = wp('LeftShoulder'), pRSh = wp('RightShoulder');
  const pLArm = wp('LeftArm'), pRArm = wp('RightArm');
  const pLFore = wp('LeftForeArm'), pRFore = wp('RightForeArm');
  const pLHand = wp('LeftHand'), pRHand = wp('RightHand');
  const pLUpLeg = wp('LeftUpLeg'), pRUpLeg = wp('RightUpLeg');
  const pLLeg = wp('LeftLeg'), pRLeg = wp('RightLeg');
  const pLFoot = wp('LeftFoot'), pRFoot = wp('RightFoot');
  const pLToe = wp('LeftToeBase'), pRToe = wp('RightToeBase');

  const entries: RigEntry[] = [];

  function addBoneCapsule(
    boneName: string,
    worldA: THREE.Vector3,
    worldB: THREE.Vector3,
    radius: number,
    friction = 0.32,
    label = '',
    collisionMask = LAYER_BOTH,
    isLeg = false,
  ): void {
    const bone = bonesByName.get(boneName);
    if (!bone) return;
    const invM = new THREE.Matrix4().copy(bone.matrixWorld).invert();
    const midWorld = lerpV(worldA, worldB, 0.5);
    const localMid = midWorld.clone().applyMatrix4(invM);
    const baseCapA = new THREE.Vector3().subVectors(worldA, midWorld);
    const initQuat = new THREE.Quaternion();
    bone.matrixWorld.decompose(_pTmp, initQuat, _sTmp);
    const initQuatInv = initQuat.clone().invert();

    const collider = world.addCollider({
      type: 'capsule',
      a: [worldA.x, worldA.y, worldA.z],
      b: [worldB.x, worldB.y, worldB.z],
      radius,
      friction,
      collisionMask,
      label: label || `cap_${boneName}`,
    });

    entries.push({
      kind: 'capsule',
      bone,
      localMid,
      baseCapA,
      initQuatInv,
      prevQuat: new THREE.Quaternion(0, 0, 0, 1),
      radius,
      collider,
      label: label || `cap_${boneName}`,
      isLeg,
      affectsGown: (collisionMask & LAYER_GOWN) !== 0,
      curA: [worldA.x, worldA.y, worldA.z],
      curB: [worldB.x, worldB.y, worldB.z],
    });
  }

  function addBoneSphere(
    boneName: string,
    worldCenter: THREE.Vector3,
    radius: number,
    friction = 0.32,
    label = '',
    collisionMask = LAYER_BOTH,
    isLeg = false,
  ): void {
    const bone = bonesByName.get(boneName);
    if (!bone) return;
    const invM = new THREE.Matrix4().copy(bone.matrixWorld).invert();
    const localCenter = worldCenter.clone().applyMatrix4(invM);

    const collider = world.addCollider({
      type: 'sphere',
      center: [worldCenter.x, worldCenter.y, worldCenter.z],
      radius,
      friction,
      collisionMask,
      label: label || `sph_${boneName}`,
    });

    entries.push({
      kind: 'sphere',
      bone,
      localCenter,
      radius,
      collider,
      label: label || `sph_${boneName}`,
      isLeg,
      affectsGown: (collisionMask & LAYER_GOWN) !== 0,
      curA: [worldCenter.x, worldCenter.y, worldCenter.z],
    });
  }

  // 1. Pelvis & Glutes (fitted directly to bind-pose skin cloud: y = 0.85..0.97, z ∈ [-0.156, +0.065])
  addBoneCapsule('Hips', addV(pHips, -0.076, -0.015, -0.020), addV(pHips, 0.076, -0.015, -0.020), 0.092, 0.30, 'pelvis_core', LAYER_BOTH);
  addBoneCapsule('Hips', addV(pHips, -0.068,  0.026,  0.028), addV(pHips, 0.068,  0.026,  0.028), 0.071, 0.30, 'pelvis_front', LAYER_BOTH);
  addBoneCapsule('Hips', addV(pHips, -0.070, -0.005, -0.042), addV(pHips, 0.070, -0.005, -0.042), 0.089, 0.30, 'glute_core', LAYER_BOTH);
  addBoneCapsule('Hips', addV(pHips, -0.072, -0.068, -0.040), addV(pHips, 0.072, -0.068, -0.040), 0.094, 0.28, 'pelvis_lower', LAYER_BOTH);

  // 2. Waist (LAYER_BOTH, preventing belly/navel & lower-back poke-through during spine arches)
  //    + Upper Torso (LAYER_CAPE ONLY so coarse ribcage/chest capsules never pry the bodice off armholes!)
  addBoneCapsule('Spine', addV(pSpine, -0.056,  0.006,  0.008), addV(pSpine, 0.056,  0.006,  0.008), 0.084, 0.28, 'waist_low', LAYER_BOTH);
  addBoneCapsule('Spine', addV(pSpine, -0.036,  0.078,  0.012), addV(pSpine, 0.036,  0.078,  0.012), 0.072, 0.28, 'waist_high', LAYER_BOTH);

  // Upper-torso & neck colliders are LAYER_CAPE-only and include gown bodice thickness (+10 mm)
  // so the exterior chiffon cape can never collapse underneath the fitted gown collar/back bodice.
  addBoneCapsule('Spine1', addV(pSpine1, -0.044, 0.045, -0.006), addV(pSpine1, 0.044, 0.045, -0.006), 0.100, 0.28, 'ribcage_core', LAYER_CAPE);
  addBoneCapsule('Spine1', addV(pSpine1, -0.042, 0.040,  0.026), addV(pSpine1, 0.042, 0.040,  0.026), 0.076, 0.28, 'ribcage_front', LAYER_CAPE);

  addBoneCapsule('Spine2', addV(pSpine2, -0.064, 0.006, -0.026), addV(pSpine2, 0.064, 0.006, -0.026), 0.102, 0.28, 'chest_core', LAYER_CAPE);
  addBoneCapsule('Spine2', addV(pSpine2, -0.068, 0.086, -0.042), addV(pSpine2, 0.068, 0.086, -0.042), 0.086, 0.26, 'chest_upper', LAYER_CAPE);
  // Narrow recessed inner-thorax backing capsules (LAYER_GOWN): zero contact with armholes or
  // rest bodice, while acting as a hard physical stop if the exterior cape presses the back halter inward.
  addBoneCapsule('Spine2', addV(pSpine2, -0.042, 0.015, -0.044), addV(pSpine2, 0.042, 0.015, -0.044), 0.068, 0.24, 'spine_back_mid', LAYER_GOWN);
  addBoneCapsule('Spine2', addV(pSpine2, -0.044, 0.082, -0.052), addV(pSpine2, 0.044, 0.082, -0.052), 0.060, 0.24, 'spine_back_upper', LAYER_GOWN);
  addBoneCapsule('Spine2', addV(pSpine2, -0.048,  0.065,  0.014), addV(pSpine2,  0.048,  0.065,  0.014), 0.056, 0.26, 'sternum_upper', LAYER_CAPE);
  addBoneCapsule('Spine2', addV(pSpine2,  0.062, -0.050,  0.046), addV(pSpine2,  0.066, -0.004,  0.057), 0.068, 0.28, 'bust_L', LAYER_CAPE);
  addBoneCapsule('Spine2', addV(pSpine2, -0.062, -0.050,  0.046), addV(pSpine2, -0.066, -0.004,  0.057), 0.068, 0.28, 'bust_R', LAYER_CAPE);

  // 3. Neck, Head & Shoulders (LAYER_CAPE so shoulder capsules never snag the open halter armhole edges)
  addBoneCapsule('Neck', addV(pNeck, 0, -0.015, -0.006), addV(pHead, 0, 0.01, -0.012), 0.058, 0.28, 'neck', LAYER_CAPE);
  addBoneSphere('Head', addV(pHead, 0, 0.095, 0.015), 0.094, 0.30, 'head', LAYER_CAPE);
  addBoneCapsule('LeftShoulder', addV(pLSh, 0.015, 0.008, -0.016), addV(pLArm, 0.015, -0.004, -0.006), 0.058, 0.28, 'shoulder_L', LAYER_CAPE);
  addBoneCapsule('RightShoulder', addV(pRSh, -0.015, 0.008, -0.016), addV(pRArm, -0.015, -0.004, -0.006), 0.058, 0.28, 'shoulder_R', LAYER_CAPE);

  // 4. Arms, Forearms & Hands (LAYER_CAPE so hands resting against hips during dances never pinch
  //    into hip_upper/pelvis_core and hook the hip skirt upward when the dancer raises her arms)
  const armSpecs: ReadonlyArray<[string, string, string, string, THREE.Vector3, THREE.Vector3, THREE.Vector3]> = [
    ['L', 'LeftArm', 'LeftForeArm', 'LeftHand', pLArm, pLFore, pLHand],
    ['R', 'RightArm', 'RightForeArm', 'RightHand', pRArm, pRFore, pRHand],
  ];
  for (const [side, armN, foreN, handN, pA, pF, pH] of armSpecs) {
    const armFull = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, boneSet(armN), pA, pF, 0.04, 0.98, 0.004, 0.042, 0.056);
    const foreU = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, boneSet(foreN), pF, pH, 0.00, 0.55, 0.004, 0.036, 0.048);
    const foreL = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, boneSet(foreN), pF, pH, 0.50, 1.00, 0.004, 0.028, 0.040);
    const handDir = new THREE.Vector3().subVectors(pH, pF).normalize();
    const pHandTip = pH.clone().addScaledVector(handDir, 0.100);

    addBoneCapsule(armN, armFull.a, armFull.b, armFull.radius, 0.16, `upper_arm_${side}`, LAYER_CAPE);
    addBoneCapsule(foreN, foreU.a, foreU.b, foreU.radius, 0.12, `forearm_u_${side}`, LAYER_CAPE);
    addBoneCapsule(foreN, foreL.a, foreL.b, foreL.radius, 0.08, `forearm_l_${side}`, LAYER_CAPE);
    addBoneCapsule(handN, pH, pHandTip, 0.026, 0.06, `hand_${side}`, LAYER_CAPE);
  }

  // 5. Full-Coverage Legs, Trochanters, Knees, Calves, Feet & Toes (ALL on LAYER_BOTH — zero 30-collider cap!)
  const legSpecs: ReadonlyArray<[string, number, string, string, string, string, THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3]> = [
    ['L', +1, 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', pLUpLeg, pLLeg, pLFoot, pLToe],
    ['R', -1, 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', pRUpLeg, pRLeg, pRFoot, pRToe],
  ];
  for (const [side, sgn, upN, legN, footN, toeN, pU, pK, pFt] of legSpecs) {
    const upSet = boneSet(upN);
    const legSet = boneSet(legN);

    addBoneCapsule(
      upN,
      addV(pU, sgn * -0.003,  0.062,  0.003),
      addV(pU, sgn *  0.004, -0.074,  0.008),
      0.086,
      0.24,
      `hip_upper_${side}`,
      LAYER_BOTH,
    );

    const thighU = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, upSet, pU, pK, 0.16, 0.48, 0.003, 0.070, 0.092);
    const thighM = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, upSet, pU, pK, 0.40, 0.74, 0.003, 0.064, 0.086);
    const thighL = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, upSet, pU, pK, 0.66, 1.00, 0.003, 0.056, 0.078);
    const calfU = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, legSet, pK, pFt, 0.00, 0.52, 0.003, 0.052, 0.076);
    const calfL = fitSliceCapsule(worldVerts, boneIdx4, boneWgt4, legSet, pK, pFt, 0.48, 1.00, 0.003, 0.040, 0.060);

    addBoneCapsule(upN, thighU.a, thighU.b, thighU.radius, 0.24, `thigh_u_${side}`, LAYER_BOTH, true);
    addBoneCapsule(upN, thighM.a, thighM.b, thighM.radius, 0.24, `thigh_m_${side}`, LAYER_BOTH, true);
    addBoneCapsule(upN, thighL.a, thighL.b, thighL.radius, 0.22, `thigh_l_${side}`, LAYER_BOTH, true);
    addBoneSphere(legN, addV(pK, 0, -0.002, 0.011), Math.max(thighL.radius, calfU.radius) * 1.03, 0.22, `knee_${side}`, LAYER_BOTH, true);
    addBoneCapsule(legN, calfU.a, calfU.b, calfU.radius, 0.22, `calf_u_${side}`, LAYER_BOTH, true);
    addBoneCapsule(legN, calfL.a, calfL.b, calfL.radius, 0.20, `calf_l_${side}`, LAYER_BOTH, true);

    const footCx = sgn > 0 ? 0.096 : -0.096;
    const heelY = PLATFORM_TOP_Y + 0.048;
    const ballY = PLATFORM_TOP_Y + 0.036;
    const toeY = PLATFORM_TOP_Y + 0.033;

    addBoneCapsule(footN, new THREE.Vector3(footCx - sgn * 0.006, heelY, -0.064), new THREE.Vector3(footCx + sgn * 0.006, heelY, 0.042), 0.046, 0.14, `foot_heel_${side}`, LAYER_BOTH, true);
    addBoneCapsule(footN, new THREE.Vector3(sgn * 0.068, ballY, 0.076), new THREE.Vector3(sgn * 0.128, ballY, 0.076), 0.034, 0.10, `foot_ball_${side}`, LAYER_BOTH, true);
    addBoneCapsule(toeN, new THREE.Vector3(sgn * 0.072, toeY, 0.129), new THREE.Vector3(sgn * 0.126, toeY, 0.129), 0.031, 0.08, `foot_toes_${side}`, LAYER_BOTH, true);
  }

  // 6. Runway Dais Floor Plane
  const floorCollider = world.addCollider({
    type: 'plane',
    normal: [0, 1, 0],
    offset: PLATFORM_TOP_Y,
    friction: 0.42,
    label: 'runway_dais_deck',
  });

  // Keep planted foot capsules >= 2 * bodyContactRadius + clothContactRadius above the floor
  // plane so a stepping foot never crushes folded hem triangles between two opposing hard barriers.
  const FLOOR_PINCH_GUARD_Y = PLATFORM_TOP_Y + 0.020;
  const _tOpts = { teleport: false };

  function update(teleport = false): void {
    _tOpts.teleport = teleport;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (e.kind === 'capsule') {
        _mid.copy(e.localMid).applyMatrix4(e.bone.matrixWorld);
        e.bone.matrixWorld.decompose(_pTmp, _qNow, _sTmp);
        _qDelta.multiplyQuaternions(_qNow, e.initQuatInv);
        if (!teleport && e.prevQuat.dot(_qDelta) < 0) {
          _qDelta.set(-_qDelta.x, -_qDelta.y, -_qDelta.z, -_qDelta.w);
        }
        e.prevQuat.copy(_qDelta);
        _rotA.copy(e.baseCapA).applyQuaternion(_qDelta);
        const halfSpanY = Math.abs(_rotA.y);
        const minMidY = FLOOR_PINCH_GUARD_Y + e.radius + halfSpanY;
        if (_mid.y < minMidY) _mid.y = minMidY;
        e.curA[0] = _mid.x + _rotA.x; e.curA[1] = _mid.y + _rotA.y; e.curA[2] = _mid.z + _rotA.z;
        e.curB[0] = _mid.x - _rotA.x; e.curB[1] = _mid.y - _rotA.y; e.curB[2] = _mid.z - _rotA.z;
        e.collider.setTransform(
          [_mid.x, _mid.y, _mid.z],
          [_qDelta.x, _qDelta.y, _qDelta.z, _qDelta.w],
          _tOpts,
        );
      } else {
        _mid.copy(e.localCenter).applyMatrix4(e.bone.matrixWorld);
        const minCenterY = FLOOR_PINCH_GUARD_Y + e.radius;
        if (_mid.y < minCenterY) _mid.y = minCenterY;
        e.curA[0] = _mid.x; e.curA[1] = _mid.y; e.curA[2] = _mid.z;
        e.collider.setTransform([_mid.x, _mid.y, _mid.z], undefined, _tOpts);
      }
    }
  }

  function measureLegPenetration(positions: Float32Array): { minGap: number; deepCount: number; worstLabel: string } {
    let minGap = Infinity;
    let deepCount = 0;
    let worstLabel = '';
    const nV = positions.length / 3;
    for (let i = 0; i < nV; i++) {
      const px = positions[i * 3], py = positions[i * 3 + 1], pz = positions[i * 3 + 2];
      let vMin = Infinity;
      let vLabel = '';
      for (let c = 0; c < entries.length; c++) {
        const e = entries[c];
        if (!e.isLeg) continue;
        let gap: number;
        if (e.kind === 'capsule') {
          const abx = e.curB[0] - e.curA[0], aby = e.curB[1] - e.curA[1], abz = e.curB[2] - e.curA[2];
          const ab2 = abx * abx + aby * aby + abz * abz;
          const t = ab2 > 1e-12
            ? Math.max(0, Math.min(1, ((px - e.curA[0]) * abx + (py - e.curA[1]) * aby + (pz - e.curA[2]) * abz) / ab2))
            : 0;
          gap = Math.hypot(px - (e.curA[0] + t * abx), py - (e.curA[1] + t * aby), pz - (e.curA[2] + t * abz)) - e.radius;
        } else {
          gap = Math.hypot(px - e.curA[0], py - e.curA[1], pz - e.curA[2]) - e.radius;
        }
        if (gap < vMin) { vMin = gap; vLabel = e.label; }
      }
      if (vMin < minGap) { minGap = vMin; worstLabel = vLabel; }
      if (vMin < -0.025) deepCount++;
    }
    return { minGap, deepCount, worstLabel };
  }

  function pointTriDistSq(
    px: number, py: number, pz: number,
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
  ): number {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const areaSq = nx * nx + ny * ny + nz * nz;
    if (areaSq > 1e-14) {
      const pax = px - ax, pay = py - ay, paz = pz - az;
      const c1x = pay * acz - paz * acy, c1y = paz * acx - pax * acz, c1z = pax * acy - pay * acx;
      const v = (c1x * nx + c1y * ny + c1z * nz) / areaSq;
      const c2x = aby * paz - abz * pay, c2y = abz * pax - abx * paz, c2z = abx * pay - aby * pax;
      const w = (c2x * nx + c2y * ny + c2z * nz) / areaSq;
      const u = 1 - v - w;
      if (u >= 0 && v >= 0 && w >= 0) {
        const dx = px - (ax + v * abx + w * acx);
        const dy = py - (ay + v * aby + w * acy);
        const dz = pz - (az + v * abz + w * acz);
        return dx * dx + dy * dy + dz * dz;
      }
    }
    let best = (px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2;
    const edges: ReadonlyArray<[number, number, number, number, number, number]> = [
      [ax, ay, az, bx, by, bz],
      [bx, by, bz, cx, cy, cz],
      [cx, cy, cz, ax, ay, az],
    ];
    for (let e = 0; e < 3; e++) {
      const [e0x, e0y, e0z, e1x, e1y, e1z] = edges[e];
      const dx = e1x - e0x, dy = e1y - e0y, dz = e1z - e0z;
      const l2 = dx * dx + dy * dy + dz * dz;
      const t = l2 > 1e-14 ? Math.max(0, Math.min(1, ((px - e0x) * dx + (py - e0y) * dy + (pz - e0z) * dz) / l2)) : 0;
      const qx = px - (e0x + t * dx), qy = py - (e0y + t * dy), qz = pz - (e0z + t * dz);
      const d2 = qx * qx + qy * qy + qz * qz;
      if (d2 < best) best = d2;
    }
    return best;
  }

  function segSegDistSq(
    p1x: number, p1y: number, p1z: number,
    q1x: number, q1y: number, q1z: number,
    p2x: number, p2y: number, p2z: number,
    q2x: number, q2y: number, q2z: number,
  ): number {
    const d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
    const d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
    const rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
    const a = d1x * d1x + d1y * d1y + d1z * d1z;
    const e = d2x * d2x + d2y * d2y + d2z * d2z;
    const f = d2x * rx + d2y * ry + d2z * rz;
    let s = 0, t = 0;
    if (a <= 1e-12 && e <= 1e-12) {
      return rx * rx + ry * ry + rz * rz;
    } else if (a <= 1e-12) {
      t = Math.max(0, Math.min(1, f / e));
    } else {
      const c = d1x * rx + d1y * ry + d1z * rz;
      if (e <= 1e-12) {
        s = Math.max(0, Math.min(1, -c / a));
      } else {
        const b = d1x * d2x + d1y * d2y + d1z * d2z;
        const denom = a * e - b * b;
        if (denom > 1e-10 * a * e) {
          s = Math.max(0, Math.min(1, (b * f - c * e) / denom));
        }
        t = (b * s + f) / e;
        if (t < 0) {
          t = 0;
          s = Math.max(0, Math.min(1, -c / a));
        } else if (t > 1) {
          t = 1;
          s = Math.max(0, Math.min(1, (b - c) / a));
        }
      }
    }
    const dx = (p1x + s * d1x) - (p2x + t * d2x);
    const dy = (p1y + s * d1y) - (p2y + t * d2y);
    const dz = (p1z + s * d1z) - (p2z + t * d2z);
    return dx * dx + dy * dy + dz * dz;
  }

  function triSegmentDistSq(
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    s0x: number, s0y: number, s0z: number,
    s1x: number, s1y: number, s1z: number,
  ): number {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const areaSq = nx * nx + ny * ny + nz * nz;
    const sdx = s1x - s0x, sdy = s1y - s0y, sdz = s1z - s0z;
    if (areaSq > 1e-14) {
      const denom = nx * sdx + ny * sdy + nz * sdz;
      if (Math.abs(denom) > 1e-10) {
        const tHit = (nx * (ax - s0x) + ny * (ay - s0y) + nz * (az - s0z)) / denom;
        if (tHit >= 0 && tHit <= 1) {
          const hx = s0x + tHit * sdx - ax;
          const hy = s0y + tHit * sdy - ay;
          const hz = s0z + tHit * sdz - az;
          const c1x = hy * acz - hz * acy, c1y = hz * acx - hx * acz, c1z = hx * acy - hy * acx;
          const v = (c1x * nx + c1y * ny + c1z * nz) / areaSq;
          const c2x = aby * hz - abz * hy, c2y = abz * hx - abx * hz, c2z = abx * hy - aby * hx;
          const w = (c2x * nx + c2y * ny + c2z * nz) / areaSq;
          const u = 1 - v - w;
          if (u >= 0 && v >= 0 && w >= 0) return 0;
        }
      }
    }
    let best = pointTriDistSq(s0x, s0y, s0z, ax, ay, az, bx, by, bz, cx, cy, cz);
    const d1 = pointTriDistSq(s1x, s1y, s1z, ax, ay, az, bx, by, bz, cx, cy, cz);
    if (d1 < best) best = d1;
    const e0 = segSegDistSq(ax, ay, az, bx, by, bz, s0x, s0y, s0z, s1x, s1y, s1z);
    if (e0 < best) best = e0;
    const e1 = segSegDistSq(bx, by, bz, cx, cy, cz, s0x, s0y, s0z, s1x, s1y, s1z);
    if (e1 < best) best = e1;
    const e2 = segSegDistSq(cx, cy, cz, ax, ay, az, s0x, s0y, s0z, s1x, s1y, s1z);
    if (e2 < best) best = e2;
    return best;
  }

  function measureBodyPenetration(positions: Float32Array, triangles: Uint32Array): BodyPenetrationMetrics {
    let minLegTriGap = Infinity;
    let piercedLegTris = 0;
    let deepPiercedLegTris = 0;
    let worstLegLabel = '';
    let minTorsoTriGap = Infinity;
    let penetratedTorsoTris = 0;
    let worstTorsoLabel = '';

    // Precompute collider AABBs for fast rejection
    const nC = entries.length;
    const cLoX = new Float32Array(nC), cLoY = new Float32Array(nC), cLoZ = new Float32Array(nC);
    const cHiX = new Float32Array(nC), cHiY = new Float32Array(nC), cHiZ = new Float32Array(nC);
    for (let c = 0; c < nC; c++) {
      const e = entries[c];
      if (!e.affectsGown) continue;
      if (e.kind === 'capsule') {
        cLoX[c] = Math.min(e.curA[0], e.curB[0]) - e.radius;
        cLoY[c] = Math.min(e.curA[1], e.curB[1]) - e.radius;
        cLoZ[c] = Math.min(e.curA[2], e.curB[2]) - e.radius;
        cHiX[c] = Math.max(e.curA[0], e.curB[0]) + e.radius;
        cHiY[c] = Math.max(e.curA[1], e.curB[1]) + e.radius;
        cHiZ[c] = Math.max(e.curA[2], e.curB[2]) + e.radius;
      } else {
        cLoX[c] = e.curA[0] - e.radius; cLoY[c] = e.curA[1] - e.radius; cLoZ[c] = e.curA[2] - e.radius;
        cHiX[c] = e.curA[0] + e.radius; cHiY[c] = e.curA[1] + e.radius; cHiZ[c] = e.curA[2] + e.radius;
      }
    }

    for (let t = 0; t < triangles.length; t += 3) {
      const i0 = triangles[t] * 3, i1 = triangles[t + 1] * 3, i2 = triangles[t + 2] * 3;
      const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
      const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
      const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
      const tLoX = Math.min(ax, bx, cx), tLoY = Math.min(ay, by, cy), tLoZ = Math.min(az, bz, cz);
      const tHiX = Math.max(ax, bx, cx), tHiY = Math.max(ay, by, cy), tHiZ = Math.max(az, bz, cz);

      let triLegMin = Infinity;
      let triLegLabel = '';
      let triTorsoMin = Infinity;
      let triTorsoLabel = '';

      for (let c = 0; c < nC; c++) {
        const e = entries[c];
        if (!e.affectsGown) continue;
        if (tHiX < cLoX[c] || tLoX > cHiX[c] || tHiY < cLoY[c] || tLoY > cHiY[c] || tHiZ < cLoZ[c] || tLoZ > cHiZ[c]) {
          continue;
        }
        const d2 = e.kind === 'capsule'
          ? triSegmentDistSq(ax, ay, az, bx, by, bz, cx, cy, cz, e.curA[0], e.curA[1], e.curA[2], e.curB[0], e.curB[1], e.curB[2])
          : pointTriDistSq(e.curA[0], e.curA[1], e.curA[2], ax, ay, az, bx, by, bz, cx, cy, cz);
        const gap = Math.sqrt(d2) - e.radius;
        if (e.isLeg) {
          if (gap < triLegMin) { triLegMin = gap; triLegLabel = e.label; }
        } else {
          if (gap < triTorsoMin) { triTorsoMin = gap; triTorsoLabel = e.label; }
        }
      }
      if (triLegMin < minLegTriGap) { minLegTriGap = triLegMin; worstLegLabel = triLegLabel; }
      if (triLegMin < -0.008) piercedLegTris++;
      if (triLegMin < -0.015) deepPiercedLegTris++;
      if (triTorsoMin < minTorsoTriGap) { minTorsoTriGap = triTorsoMin; worstTorsoLabel = triTorsoLabel; }
      if (triTorsoMin < -0.008) penetratedTorsoTris++;
    }

    return {
      minLegTriGap: Number.isFinite(minLegTriGap) ? minLegTriGap : 1,
      piercedLegTris,
      deepPiercedLegTris,
      worstLegLabel,
      minTorsoTriGap: Number.isFinite(minTorsoTriGap) ? minTorsoTriGap : 1,
      penetratedTorsoTris,
      worstTorsoLabel,
    };
  }

  return {
    count: entries.length + 1,
    floorCollider,
    update,
    measureLegPenetration,
    measureBodyPenetration,
    dispose() {
      for (const e of entries) world.removeCollider(e.collider);
      world.removeCollider(floorCollider);
    },
  };
}

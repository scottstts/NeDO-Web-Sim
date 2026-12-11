/**
 * Rigged dancer mannequin loader (`dancer-model.glb`) with hemisphere-consistent
 * seamless clip looping and continuous bone-slerp dance switching.
 */
import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PLATFORM_TOP_Y } from './studio.ts';

export const DANCER_SCALE = 1.70;

export interface DanceClipMeta {
  readonly id: string;
  readonly label: string;
}

export const DANCE_CLIPS: readonly DanceClipMeta[] = [
  { id: 'dance_01', label: 'Dance 1' },
  { id: 'dance_03', label: 'Dance 2' },
  { id: 'dance_04', label: 'Dance 3' },
];

const _vStart = new THREE.Vector3();
const _vCurr = new THREE.Vector3();
const _qStart = new THREE.Quaternion();
const _qCurr = new THREE.Quaternion();
const _qPrev = new THREE.Quaternion();

/**
 * Eliminates hard root-motion / joint teleport jumps when a repeating dance clip loops back
 * from `t = duration` to `t = 0`, using hemisphere-consistent quaternion slerp across the
 * final `blendSec` so looping never introduces 180-degree antipodal wrist/hip flips.
 */
function makeClipLoopSeamless(clip: THREE.AnimationClip, blendSec = 0.60): void {
  const dur = clip.duration;
  if (!(dur > blendSec * 2.5)) return;

  for (const track of clip.tracks) {
    const times = track.times;
    const values = track.values;
    const stride = track.getValueSize();
    if (!times || times.length < 4) continue;
    const trackEnd = times[times.length - 1];
    const effBlend = Math.min(blendSec, trackEnd * 0.35);
    const tBlendStart = trackEnd - effBlend;

    if (stride === 3) {
      _vStart.set(values[0], values[1], values[2]);
      for (let i = 0; i < times.length; i++) {
        if (times[i] <= tBlendStart) continue;
        const u = effBlend > 1e-6 ? Math.min(1, Math.max(0, (times[i] - tBlendStart) / effBlend)) : 1;
        const s = u * u * (3 - 2 * u);
        const off = i * 3;
        _vCurr.set(values[off], values[off + 1], values[off + 2]);
        _vCurr.lerp(_vStart, s);
        values[off] = _vCurr.x;
        values[off + 1] = _vCurr.y;
        values[off + 2] = _vCurr.z;
      }
    } else if (stride === 4) {
      // First enforce frame-to-frame hemisphere continuity across the full track
      _qPrev.set(values[0], values[1], values[2], values[3]).normalize();
      for (let i = 1; i < times.length; i++) {
        const off = i * 4;
        _qCurr.set(values[off], values[off + 1], values[off + 2], values[off + 3]).normalize();
        if (_qPrev.dot(_qCurr) < 0) {
          _qCurr.set(-_qCurr.x, -_qCurr.y, -_qCurr.z, -_qCurr.w);
        }
        values[off] = _qCurr.x;
        values[off + 1] = _qCurr.y;
        values[off + 2] = _qCurr.z;
        values[off + 3] = _qCurr.w;
        _qPrev.copy(_qCurr);
      }

      // Now blend the tail smoothly into the start quaternion using shortest-arc continuity
      _qStart.set(values[0], values[1], values[2], values[3]).normalize();
      let started = false;
      for (let i = 0; i < times.length; i++) {
        if (times[i] <= tBlendStart) {
          const off = i * 4;
          _qPrev.set(values[off], values[off + 1], values[off + 2], values[off + 3]);
          continue;
        }
        if (!started) {
          started = true;
          if (_qPrev.dot(_qStart) < 0) {
            _qStart.set(-_qStart.x, -_qStart.y, -_qStart.z, -_qStart.w);
          }
        }
        const u = effBlend > 1e-6 ? Math.min(1, Math.max(0, (times[i] - tBlendStart) / effBlend)) : 1;
        const s = u * u * (3 - 2 * u);
        const off = i * 4;
        _qCurr.set(values[off], values[off + 1], values[off + 2], values[off + 3]).normalize();
        if (_qPrev.dot(_qCurr) < 0) {
          _qCurr.set(-_qCurr.x, -_qCurr.y, -_qCurr.z, -_qCurr.w);
        }
        _qCurr.slerp(_qStart, s);
        if (_qPrev.dot(_qCurr) < 0) {
          _qCurr.set(-_qCurr.x, -_qCurr.y, -_qCurr.z, -_qCurr.w);
        }
        values[off] = _qCurr.x;
        values[off + 1] = _qCurr.y;
        values[off + 2] = _qCurr.z;
        values[off + 3] = _qCurr.w;
        _qPrev.copy(_qCurr);
      }
    }
  }
}

export interface DancerRig {
  readonly root: THREE.Group;
  readonly model: THREE.Group;
  readonly skinnedMesh: THREE.SkinnedMesh;
  readonly skeleton: THREE.Skeleton;
  readonly bonesByName: Map<string, THREE.Bone>;
  readonly mixer: THREE.AnimationMixer;
  readonly actionsById: Map<string, THREE.AnimationAction>;
  readonly clips: readonly DanceClipMeta[];
  readonly activeDanceId: string;
  readonly clipTime: number;
  readonly clipDuration: number;
  readonly loopCount: number;
  setStaticPose(enabled: boolean): void;
  resetActiveDanceToStart(): void;
  stepAnimation(dt: number): void;
  switchDance(nextId: string, fadeDuration?: number): void;
  dispose(): void;
}

export async function loadDancer(scene: THREE.Scene): Promise<DancerRig> {
  const loader = new GLTFLoader();
  const glbUrl = new URL('./dancer-model.glb', import.meta.url).href;
  const gltf = await loader.loadAsync(glbUrl);

  const root = new THREE.Group();
  root.name = 'DancerRoot';
  root.position.set(0, PLATFORM_TOP_Y, 0);

  const model = gltf.scene;
  model.name = 'DancerArmature';
  model.scale.setScalar(DANCER_SCALE);
  // Measured from GLB: bind pose & all 3 clips face +X -> rotate -90 deg around Y to face +Z (camera)
  model.rotation.y = -Math.PI * 0.5;
  model.position.set(0, 0, 0);
  root.add(model);

  let skinnedMesh: THREE.SkinnedMesh | null = null;
  model.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;

      if (obj instanceof THREE.SkinnedMesh) {
        skinnedMesh = obj;
      }

      // Procedural satin-stone graphite mannequin material (contrasts cleanly with champagne ivory silk)
      const srcMat = obj.material;
      const refinedMat = new THREE.MeshPhysicalNodeMaterial({
        color: new THREE.Color(0x6d727c),
        metalness: 0.06,
        roughness: 0.42,
        clearcoat: 0.12,
        clearcoatRoughness: 0.50,
        sheen: 0.20,
        sheenRoughness: 0.58,
        sheenColor: new THREE.Color(0xc8d0dc),
        side: THREE.FrontSide,
      });
      if (srcMat && !Array.isArray(srcMat)) {
        srcMat.dispose();
      }
      obj.material = refinedMat;
    }
  });

  if (!skinnedMesh) {
    throw new Error('Expected a SkinnedMesh inside dancer-model.glb');
  }
  const mesh: THREE.SkinnedMesh = skinnedMesh;
  const skeleton = mesh.skeleton;

  scene.add(root);
  root.updateMatrixWorld(true);

  const mixer = new THREE.AnimationMixer(model);
  const actionsById = new Map<string, THREE.AnimationAction>();
  const clipByName = new Map<string, THREE.AnimationClip>();
  for (const clip of gltf.animations) {
    clipByName.set(clip.name, clip);
  }

  for (const entry of DANCE_CLIPS) {
    const clip = clipByName.get(entry.id);
    if (!clip) {
      throw new Error(`Expected animation clip "${entry.id}" not found in dancer-model.glb`);
    }
    makeClipLoopSeamless(clip, 0.60);
    const action = mixer.clipAction(clip);
    action.setLoop(THREE.LoopRepeat, Infinity);
    action.clampWhenFinished = false;
    actionsById.set(entry.id, action);
  }

  const bonesByName = new Map<string, THREE.Bone>();
  for (const bone of skeleton.bones) {
    bonesByName.set(bone.name, bone);
    const canonical = bone.name.replace(/^mixamorig[:_]?/i, '');
    bonesByName.set(canonical, bone);
  }

  let activeId = DANCE_CLIPS[0].id;
  let staticPose = false;
  let elapsedInActiveClip = 0;

  const firstAction = actionsById.get(activeId)!;
  firstAction.reset().play();
  mixer.update(0);
  root.updateMatrixWorld(true);
  skeleton.update();

  // Hemisphere-consistent continuous bone-slerp dance transition state
  const bones = skeleton.bones;
  const transFromPos = bones.map(() => new THREE.Vector3());
  const transFromQuat = bones.map(() => new THREE.Quaternion());
  const transPrevQuat = bones.map(() => new THREE.Quaternion());
  const transToPos = new THREE.Vector3();
  const transToQuat = new THREE.Quaternion();
  let transActive = false;
  let transElapsed = 0;
  let transDuration = 0.85;

  function setStaticPose(enabled: boolean): void {
    staticPose = Boolean(enabled);
  }

  function switchDance(nextId: string, fadeDuration = 0.85): void {
    if (staticPose) return;
    if (nextId === activeId) return;
    const nextAction = actionsById.get(nextId);
    if (!nextAction) return;

    for (let i = 0; i < bones.length; i++) {
      transFromPos[i].copy(bones[i].position);
      transFromQuat[i].copy(bones[i].quaternion);
      transPrevQuat[i].copy(bones[i].quaternion);
    }

    mixer.stopAllAction();
    nextAction.reset();
    nextAction.enabled = true;
    nextAction.setEffectiveTimeScale(1);
    nextAction.setEffectiveWeight(1);
    nextAction.play();
    activeId = nextId;
    elapsedInActiveClip = 0;

    transActive = fadeDuration > 1e-3;
    transElapsed = 0;
    transDuration = Math.max(0.15, fadeDuration);
  }

  function resetActiveDanceToStart(): void {
    transActive = false;
    elapsedInActiveClip = 0;
    mixer.stopAllAction();
    const act = actionsById.get(activeId);
    if (act) {
      act.reset();
      act.enabled = true;
      act.setEffectiveTimeScale(1);
      act.setEffectiveWeight(1);
      act.play();
    }
    mixer.update(0);
    root.updateMatrixWorld(true);
    skeleton.update();
  }

  function stepAnimation(dt: number): void {
    if (dt <= 0) return;
    mixer.update(dt);
    elapsedInActiveClip += dt;

    if (transActive) {
      transElapsed += dt;
      const u = Math.min(1, transElapsed / transDuration);
      const s = u * u * (3 - 2 * u);

      for (let i = 0; i < bones.length; i++) {
        const b = bones[i];
        transToPos.copy(b.position);
        transToQuat.copy(b.quaternion);

        if (transPrevQuat[i].dot(transToQuat) < 0) {
          transToQuat.set(-transToQuat.x, -transToQuat.y, -transToQuat.z, -transToQuat.w);
        }
        if (transPrevQuat[i].dot(transFromQuat[i]) < 0) {
          transFromQuat[i].set(-transFromQuat[i].x, -transFromQuat[i].y, -transFromQuat[i].z, -transFromQuat[i].w);
        }

        b.position.lerpVectors(transFromPos[i], transToPos, s);
        b.quaternion.slerpQuaternions(transFromQuat[i], transToQuat, s);
        transPrevQuat[i].copy(b.quaternion);
      }

      if (u >= 1) {
        transActive = false;
      }
    }

    root.updateMatrixWorld(true);
    skeleton.update();
  }

  return {
    root,
    model,
    skinnedMesh: mesh,
    skeleton,
    bonesByName,
    mixer,
    actionsById,
    clips: DANCE_CLIPS,
    get activeDanceId() {
      return activeId;
    },
    get clipTime() {
      return actionsById.get(activeId)?.time ?? 0;
    },
    get clipDuration() {
      return actionsById.get(activeId)?.getClip().duration ?? 1;
    },
    get loopCount() {
      const dur = actionsById.get(activeId)?.getClip().duration ?? 1;
      return dur > 0 ? Math.floor(elapsedInActiveClip / dur) : 0;
    },
    setStaticPose,
    resetActiveDanceToStart,
    stepAnimation,
    switchDance,
    dispose() {
      mixer.stopAllAction();
      mixer.uncacheRoot(model);
      model.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry?.dispose();
          if (Array.isArray(obj.material)) {
            for (const m of obj.material) m.dispose();
          } else {
            obj.material?.dispose();
          }
        }
      });
      root.removeFromParent();
    },
  };
}

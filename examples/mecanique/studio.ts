/**
 * Mécanique — the set: a plaster cyclorama, a honed limestone bench whose top is the physics
 * tabletop plane (y = 0), one key light with a per-study fitted shadow, and a generated lightroom
 * for image-based fill and metal reflections.
 */

import * as THREE from 'three/webgpu';
import { Assembly, block, disposeGroup, type V3 } from './geom.ts';
import type { MaterialLibrary } from './materials.ts';

/**
 * Rigid shapes rest ~2 mm above a plane collider (contact margin) and soft skins are authored to
 * the same stand-off, so the visible bench top sits this far above the physics plane.
 */
export const VIS_LIFT = 0.002;
const BENCH_THICK = 0.075;
const BENCH_GAP = 0.018; // recessed shadow-gap base between bench and floor
export const FLOOR_Y = VIS_LIFT - BENCH_THICK - BENCH_GAP;

/** One authoritative key direction (towards the light): front-left, high. */
const KEY_DIR = new THREE.Vector3(-0.52, 0.74, 0.43).normalize();

export interface Studio {
  /** Rebuilds the bench slab for a study footprint (centre x/z, half extents). */
  setBench(cx: number, cz: number, hx: number, hz: number): void;
  /** Fits the key light's shadow frustum around a subject sphere. */
  focus(center: V3, radius: number): void;
  dispose(): void;
}

/** Dark lightroom with large soft sources: an overhead-left key box, a long rim strip and a warm floor bounce. */
function buildLightroom(): THREE.Scene {
  const s = new THREE.Scene();
  const emit = (hex: number, k: number, side: THREE.Side = THREE.DoubleSide) => {
    const m = new THREE.MeshBasicMaterial({ side });
    m.color.setHex(hex).multiplyScalar(k);
    return m;
  };
  const roomGeom = new THREE.BoxGeometry(14, 8, 14, 1, 10, 1);
  const rp = roomGeom.getAttribute('position') as THREE.BufferAttribute;
  const cols = new Float32Array(rp.count * 3);
  const low = new THREE.Color(0xc9bea8).multiplyScalar(0.62); // limestone bounce
  const high = new THREE.Color(0x2a4640).multiplyScalar(0.7);
  const c = new THREE.Color();
  for (let i = 0; i < rp.count; i++) {
    const t = Math.min(1, Math.max(0, (rp.getY(i) + 4) / 8));
    c.copy(low).lerp(high, Math.pow(t, 0.45));
    cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
  }
  roomGeom.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  const room = new THREE.Mesh(roomGeom, new THREE.MeshBasicMaterial({ side: THREE.BackSide, vertexColors: true }));
  room.position.y = 3;
  s.add(room);
  const panel = (w: number, h: number, hex: number, k: number, pos: V3) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), emit(hex, k));
    p.position.set(...pos);
    p.lookAt(0, 0.6, 0);
    s.add(p);
  };
  panel(4.2, 3.2, 0xfff4e4, 9.0, [KEY_DIR.x * 6.5, KEY_DIR.y * 6.5, KEY_DIR.z * 6.5]); // key softbox
  panel(0.7, 5.0, 0xe8f4ff, 5.0, [5.6, 2.4, -2.6]); // cool rim strip, back right
  panel(0.6, 4.0, 0xfff0dc, 3.2, [-5.8, 1.8, -3.4]); // warm kicker, back left
  panel(6.5, 2.6, 0xf6efe2, 2.2, [1.5, 1.4, 6.2]); // broad front fill card
  panel(7.0, 7.0, 0xe6eeea, 1.3, [0.5, 6.6, 0.5]); // overhead scrim
  return s;
}

/** Floor → cove → wall strip (profile in z/y, extruded along x) with smooth normals. */
function cycloramaGeometry(width: number, front: number, wallZ: number, coveR: number, height: number, floorY: number): THREE.BufferGeometry {
  const prof: [number, number][] = [[front, floorY]];
  const n = 24;
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * (Math.PI / 2);
    prof.push([wallZ + coveR - Math.sin(a) * coveR, floorY + coveR - Math.cos(a) * coveR]);
  }
  prof.push([wallZ, floorY + height]);
  const pos: number[] = [];
  const idx: number[] = [];
  const xs = 8;
  for (let j = 0; j < prof.length; j++) {
    for (let i = 0; i <= xs; i++) pos.push(-width / 2 + (width * i) / xs, prof[j][1], prof[j][0]);
  }
  for (let j = 0; j < prof.length - 1; j++) {
    for (let i = 0; i < xs; i++) {
      const a = j * (xs + 1) + i, b = a + 1, c2 = a + xs + 1, d = c2 + 1;
      idx.push(a, b, d, a, d, c2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

export function buildStudio(renderer: THREE.WebGPURenderer, scene: THREE.Scene, mats: MaterialLibrary): Studio {
  // ── image-based fill ──────────────────────────────────────────────────────
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = buildLightroom();
  const envRT = pmrem.fromScene(room, 0.03);
  scene.environment = envRT.texture;
  scene.environmentIntensity = 0.85;
  scene.background = new THREE.Color(0x0f1b19);
  scene.fog = new THREE.Fog(0x0f1b19, 9, 22);
  room.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
  });

  // ── direct light: one shadow-casting key, shadowless fill and rim ─────────
  const key = new THREE.DirectionalLight(0xfff1df, 3.2);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 4;
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight(0xdcebff, 1.1);
  rim.position.set(2.2, 1.6, -2.4);
  scene.add(rim);
  const fill = new THREE.DirectionalLight(0xfff3e6, 0.35);
  fill.position.set(1.4, 0.7, 2.6);
  scene.add(fill);
  const hemi = new THREE.HemisphereLight(0xcfe0da, 0x6b6453, 0.12);
  scene.add(hemi);

  // ── cyclorama ─────────────────────────────────────────────────────────────
  const cyc = new THREE.Mesh(cycloramaGeometry(26, 9, -3.4, 1.5, 9, FLOOR_Y), mats.backdrop);
  cyc.receiveShadow = true;
  cyc.name = 'cyclorama';
  scene.add(cyc);

  // ── bench (rebuilt per study footprint) ───────────────────────────────────
  let bench: THREE.Group | null = null;
  function setBench(cx: number, cz: number, hx: number, hz: number): void {
    if (bench) disposeGroup(bench);
    const a = new Assembly();
    // slab: top face on y = VIS_LIFT, 6 mm eased arrises
    a.add('limestone', block(hx, BENCH_THICK / 2, hz, 0.006, 5), { at: [cx, VIS_LIFT - BENCH_THICK / 2, cz] });
    // recessed blackened base: a deliberate shadow gap that floats the slab off the floor
    a.add('iron', block(hx - 0.045, BENCH_GAP / 2 + 0.001, hz - 0.045, 0.002, 2), { at: [cx, FLOOR_Y + BENCH_GAP / 2, cz] });
    bench = a.build({ limestone: mats.limestone, iron: mats.iron }, 'bench');
    scene.add(bench);
  }

  function focus(center: V3, radius: number): void {
    const dist = radius * 3 + 2;
    key.target.position.set(center[0], center[1], center[2]);
    key.position.set(center[0] + KEY_DIR.x * dist, center[1] + KEY_DIR.y * dist, center[2] + KEY_DIR.z * dist);
    const sc = key.shadow.camera;
    sc.left = -radius; sc.right = radius; sc.top = radius; sc.bottom = -radius;
    // tight depth range around the casters keeps the bias sub-millimetre
    sc.near = dist - radius * 1.6;
    sc.far = dist + radius * 2.2;
    sc.updateProjectionMatrix();
    const texel = (2 * radius) / key.shadow.mapSize.x;
    key.shadow.bias = -0.00012;
    key.shadow.normalBias = texel * 1.6;
    key.target.updateMatrixWorld();
  }

  return {
    setBench,
    focus,
    dispose() {
      if (bench) disposeGroup(bench);
      cyc.geometry.dispose();
      cyc.removeFromParent();
      scene.remove(key, key.target, rim, fill, hemi);
      key.dispose();
      envRT.dispose();
      pmrem.dispose();
    },
  };
}

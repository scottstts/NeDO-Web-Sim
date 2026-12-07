/**
 * Gelée — the set: marble counter, plaster backdrop, a footed brass-gallery cake stand,
 * scattered fruit, daylight rig and a generated environment map.
 */

import * as THREE from 'three/webgpu';
import {
  createBackdropMaterial,
  createBrassMaterial,
  createFruitMaterial,
  createGlazeMaterial,
  createMarbleMaterial,
} from './materials.ts';
import { Path2, easedSlab, roundedRectLoop, sweepAroundLoop } from './props.ts';

/** Cake-stand dimensions (metres). The stand pivots about its foot centre at the origin. */
export const STAND = {
  trayTop: 0.14, // collider top surface at rest
  trayHalf: [0.185, 0.012, 0.135] as const, // collider half extents
  lipHeight: 0.017, // visible porcelain wall height above the tray floor (gilded rolled rim)
  lipThick: 0.008,
  visualLift: 0.0022, // visual tray floor sits on the contact barrier so desserts touch it
  wallOffset: 0.004, // tray sweep path offset beyond the collider half extents (inner wall face = +0.001)
};

export interface Stage {
  readonly standGroup: THREE.Group; // driven by the kinematic stand pose
  readonly trayPickMesh: THREE.Mesh; // click target for the jolt gesture
  readonly keyLight: THREE.DirectionalLight;
  dispose(): void;
}

/**
 * A pale daylight studio for image-based lighting: blush-cream walls, a large window softbox
 * behind-left (matching the key light), a warm bounce card front-right and a soft overhead panel.
 * No dark props, so mirror-glazed surfaces only ever reflect luminous pastel shapes.
 */
function buildStudioEnvironment(): THREE.Scene {
  const s = new THREE.Scene();
  const basic = (hex: number, intensity: number, side: THREE.Side = THREE.FrontSide) => {
    const m = new THREE.MeshBasicMaterial({ side });
    m.color.setHex(hex).multiplyScalar(intensity);
    return m;
  };
  // walls graded from a warm, dimmer skirting to a luminous blush ceiling line, so glossy
  // surfaces at grazing angles reflect a soft room instead of a flat grey card
  const roomGeom = new THREE.BoxGeometry(12, 7, 12, 1, 12, 1);
  const rp = roomGeom.getAttribute('position') as THREE.BufferAttribute;
  const cols = new Float32Array(rp.count * 3);
  const low = new THREE.Color(0xe9ddc9).multiplyScalar(0.85); // matches the floor: no hard horizon
  const high = new THREE.Color(0xfcefe9).multiplyScalar(1.05);
  const c = new THREE.Color();
  for (let i = 0; i < rp.count; i++) {
    const t = Math.min(1, Math.max(0, (rp.getY(i) + 3.5) / 7));
    c.copy(low).lerp(high, Math.pow(t, 0.8));
    cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
  }
  roomGeom.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  const room = new THREE.Mesh(roomGeom, new THREE.MeshBasicMaterial({ side: THREE.BackSide, vertexColors: true }));
  room.position.y = 2.5;
  s.add(room);
  // the lower hemisphere stands in for the pale tray / marble the desserts actually sit over
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), basic(0xe9ddc9, 0.85));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.95;
  s.add(floor);
  const panel = (w: number, h: number, hex: number, k: number, pos: [number, number, number]) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), basic(hex, k, THREE.DoubleSide));
    p.position.set(...pos);
    p.lookAt(0, 0.5, 0);
    s.add(p);
  };
  // tall paned window on the left (behind-left), the key light's source: four panes with mullions
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 2; j++) {
      panel(1.5, 1.7, 0xfff7ee, 7.5, [-5.2, 2.3 + j * 1.85, -3.7 + i * 1.65]);
    }
  }
  panel(2.4, 2.8, 0xfff2e6, 3.2, [-3.0, 2.2, -5.4]); // second window, back wall
  panel(2.2, 2.6, 0xffeadf, 2.0, [4.6, 1.6, 3.2]); // warm bounce card front-right
  panel(4.0, 4.0, 0xfffaf5, 1.8, [0, 5.4, 0.5]); // overhead diffusion
  panel(2.0, 1.4, 0xf6c3ca, 1.6, [4.0, 1.3, -4.4]); // blush card for rim reflections
  panel(3.0, 1.0, 0xeef0e2, 1.4, [0.5, 0.9, 5.6]); // soft card behind the camera
  return s;
}

const WALL_Z = -0.95;
const TRAY_WALL_OFFSET = STAND.wallOffset;

export function buildStage(renderer: THREE.WebGPURenderer, scene: THREE.Scene): Stage {
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T): T => {
    disposables.push(x);
    return x;
  };

  // ── environment & daylight ──────────────────────────────────────────────
  const pmrem = new THREE.PMREMGenerator(renderer);
  const studio = buildStudioEnvironment();
  const envRT = pmrem.fromScene(studio, 0.03);
  scene.environment = envRT.texture;
  scene.environmentIntensity = 0.5;
  scene.background = new THREE.Color(0xeed6cf);
  scene.fog = new THREE.Fog(0xefd9d2, 2.2, 5.0);
  studio.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
  });
  disposables.push(envRT, pmrem);

  // window daylight from behind-left: back-lights the gels, throws soft shadows towards the viewer
  const key = new THREE.DirectionalLight(0xfff1e2, 4.6);
  key.position.set(-1.0, 1.45, -0.75);
  key.target.position.set(0.0, 0.1, 0.02);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  const sc = key.shadow.camera;
  sc.left = -0.42; sc.right = 0.42; sc.top = 0.42; sc.bottom = -0.42;
  // tight depth range around the casters (key sits ~1.85 m from the stand) so bias stays sub-mm
  sc.near = 1.3; sc.far = 2.5;
  key.shadow.bias = -0.0002;
  key.shadow.normalBias = 0.0008; // ≈ 2 texels (0.84 m / 2048)
  key.shadow.radius = 5;
  scene.add(key, key.target);

  const fill = new THREE.DirectionalLight(0xf0f3ff, 0.6);
  fill.position.set(1.3, 0.6, 1.5);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffe2ea, 0.7);
  rim.position.set(1.1, 0.9, -1.1);
  scene.add(rim);
  scene.add(new THREE.HemisphereLight(0xfff5ee, 0xe6d6cc, 0.35));

  // ── counter & backdrop ──────────────────────────────────────────────────
  // a 4 cm marble slab with eased (6 mm) edges, a marble upstand where it meets the plaster wall
  const marble = track(createMarbleMaterial());
  const counter = new THREE.Mesh(track(easedSlab(1.7, 0.85, 0.04, 0.02, 0.006, 0)), marble);
  counter.position.set(0, 0, -0.1);
  counter.receiveShadow = true;
  scene.add(counter);
  const upstand = new THREE.Mesh(track(easedSlab(1.7, 0.011, 0.085, 0.004, 0.004, 0.085)), marble);
  upstand.position.set(0, 0, WALL_Z + 0.011);
  upstand.receiveShadow = true;
  upstand.castShadow = true;
  scene.add(upstand);
  const wall = new THREE.Mesh(track(new THREE.PlaneGeometry(6, 3)), track(createBackdropMaterial()));
  wall.position.set(0, 1.5, WALL_Z);
  scene.add(wall);

  // ── cake stand ──────────────────────────────────────────────────────────
  const standGroup = new THREE.Group();
  scene.add(standGroup);
  const glaze = track(createGlazeMaterial());
  const gilt = track(createBrassMaterial(true));
  const brass = track(createBrassMaterial());
  const pedestalGlaze = track(createGlazeMaterial(0xc4d4a6));
  const [hx, , hz] = STAND.trayHalf;
  const T = STAND.trayTop + STAND.visualLift; // visual floor of the tray
  const L = STAND.lipHeight;

  // One continuous glazed-porcelain shell swept around the tray outline: floor cove, inner wall,
  // gilded rolled rim (material slot 1), drafted outer wall, filleted base and recessed underside.
  const trayProfile = new Path2()
    .moveTo(-0.016, 0)
    .lineTo(-0.009, 0, 2)
    .arc(-0.009, 0.005, 0.006, 0.005, -Math.PI / 2, 0, 8) // floor cove (5–6 mm fillet)
    .lineTo(-0.003, L - 0.0032, 4)
    .material(1)
    .arc(0, L - 0.0032, 0.003, 0.0032, Math.PI, 0, 12) // gilded rolled rim
    .lineTo(0.0034, L - 0.006, 1)
    .material(0)
    .lineTo(0.0062, -0.0095, 6) // drafted outer wall
    .arc(0.0022, -0.0095, 0.004, 0.0045, 0, -Math.PI / 2, 8) // base fillet
    .lineTo(-0.012, -0.014, 2)
    .arc(-0.012, -0.012, 0.004, 0.002, -Math.PI / 2, -Math.PI, 4) // recessed underside step
    .lineTo(-0.02, -0.012, 1);
  const trayGeom = track(sweepAroundLoop(roundedRectLoop(hx + TRAY_WALL_OFFSET, hz + TRAY_WALL_OFFSET, 0.036), trayProfile, { capStart: 'up', capEnd: 'down' }));
  trayGeom.translate(0, T, 0);
  const tray = new THREE.Mesh(trayGeom, [glaze, gilt]);
  tray.castShadow = true;
  tray.receiveShadow = true;
  tray.name = 'tray';
  standGroup.add(tray);

  // brass wire loop handles on the short ends, seated in turned rosettes on the outer wall
  const rosetteProfile = [
    new THREE.Vector2(0, 0), new THREE.Vector2(0.0058, 0), new THREE.Vector2(0.0062, 0.0004),
    new THREE.Vector2(0.006, 0.0011), new THREE.Vector2(0.0045, 0.0017), new THREE.Vector2(0.0022, 0.0021), new THREE.Vector2(0, 0.0022),
  ];
  const rosetteGeom = track(new THREE.LatheGeometry(rosetteProfile, 32));
  const handleY = T + L * 0.3;
  const wallX = hx + TRAY_WALL_OFFSET + 0.0045; // outer wall face at the handle height (drafted wall)
  for (const side of [-1, 1]) {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i++) {
      const a = (i / 24) * Math.PI;
      pts.push(new THREE.Vector3(side * (wallX - 0.0015 + Math.sin(a) * 0.022), handleY + Math.sin(a) * 0.003, -Math.cos(a) * 0.02));
    }
    const wire = new THREE.Mesh(track(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 48, 0.0026, 12, false)), brass);
    wire.castShadow = true;
    standGroup.add(wire);
    for (const zs of [-0.02, 0.02]) {
      const ros = new THREE.Mesh(rosetteGeom, brass);
      ros.rotation.z = side > 0 ? -Math.PI / 2 : Math.PI / 2; // lathe axis (+Y) → ±X
      ros.position.set(side * (wallX - 0.0004), handleY, zs);
      ros.castShadow = true;
      standGroup.add(ros);
    }
  }

  // turned porcelain pedestal; its top face meets the tray's recessed underside exactly (shared datum)
  const pedTop = T - 0.012;
  const pedProfile: [number, number][] = [
    [0.0, 0.0], [0.098, 0.0], [0.103, 0.0025], [0.1035, 0.007], [0.099, 0.0115], [0.085, 0.0165], [0.06, 0.026],
    [0.04, 0.039], [0.028, 0.055], [0.0225, 0.07], [0.0225, 0.082], [0.026, 0.093], [0.036, 0.103],
    [0.055, 0.11], [0.068, pedTop - 0.006], [0.072, pedTop - 0.0015], [0.07, pedTop], [0.0, pedTop],
  ];
  const pedCurve = new THREE.SplineCurve(pedProfile.map(([r, y]) => new THREE.Vector2(r, y)));
  const pedPts = pedCurve.getPoints(110);
  pedPts[0].set(0, 0);
  pedPts[pedPts.length - 1].set(0, pedTop);
  const pedestal = new THREE.Mesh(track(new THREE.LatheGeometry(pedPts, 96)), pedestalGlaze);
  pedestal.castShadow = true;
  pedestal.receiveShadow = true;
  standGroup.add(pedestal);
  // brass collar seated 1.5 mm into the neck at its narrowest point
  let neckR = Infinity, neckY = 0;
  for (const p of pedPts) if (p.y > 0.05 && p.y < 0.095 && p.x < neckR) { neckR = p.x; neckY = p.y; }
  const collar = new THREE.Mesh(track(new THREE.TorusGeometry(neckR + 0.0013, 0.0028, 12, 72)), brass);
  collar.rotation.x = Math.PI / 2;
  collar.position.y = neckY;
  collar.castShadow = true;
  standGroup.add(collar);

  // invisible pick slab for "click the tray to jolt"
  const trayPickMesh = new THREE.Mesh(
    track(new THREE.BoxGeometry(hx * 2 + 0.03, 0.06, hz * 2 + 0.03)),
    track(new THREE.MeshBasicNodeMaterial({ visible: false })),
  );
  trayPickMesh.position.y = T;
  standGroup.add(trayPickMesh);


  // ── scattered fruit on the marble (static set dressing) ──────────────────
  const fruit = new THREE.Group();
  scene.add(fruit);
  const drupeGeom = track(new THREE.SphereGeometry(1, 12, 8));
  const raspMat = track(createFruitMaterial(0xc2234a, 0.38));
  const berries: [number, number, number, number][] = [
    [-0.36, 0.0, -0.1, 0.3], [-0.322, 0.0, -0.055, 1.7], [-0.398, 0.0, -0.04, 2.6],
  ];
  const drupesPer = 70;
  const drupes = new THREE.InstancedMesh(drupeGeom, raspMat, berries.length * drupesPer);
  // each raspberry also gets a receptacle core so no light leaks between drupelets
  const cores = new THREE.InstancedMesh(drupeGeom, raspMat, berries.length);
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const sVec = new THREE.Vector3();
  const pVec = new THREE.Vector3();
  let k = 0;
  berries.forEach(([bx, , bz, rot], bi) => {
    const tilt = new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2 - 0.15, rot, 0.2));
    // lying on its side: its lowest drupelets touch the marble (y = 0)
    const cy = 0.0085 + 0.0029 - 0.0004;
    m4.compose(pVec.set(bx, cy, bz), tilt, sVec.set(0.0079, 0.0098, 0.0079));
    cores.setMatrixAt(bi, m4);
    for (let i = 0; i < drupesPer; i++) {
      const f = (i + 0.5) / drupesPer;
      const yy = 1 - 2 * f;
      const rr = Math.sqrt(1 - yy * yy);
      const a = i * 2.399963;
      const taper = 1 - 0.25 * Math.max(0, yy);
      pVec.set(Math.cos(a) * rr * 0.0085 * taper, yy * 0.0105, Math.sin(a) * rr * 0.0085 * taper).applyQuaternion(tilt);
      pVec.x += bx; pVec.y += cy; pVec.z += bz;
      sVec.setScalar(0.0029 + 0.0005 * Math.sin(i * 7.1));
      m4.compose(pVec, q.identity(), sVec);
      drupes.setMatrixAt(k++, m4);
    }
  });
  drupes.castShadow = true;
  drupes.receiveShadow = true;
  cores.receiveShadow = true;
  fruit.add(drupes, cores);
  // chopped pistachio: irregular faceted chunks (genuinely faceted, so flat-shaded on purpose)
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const crumbGeom = track(new THREE.IcosahedronGeometry(1, 0));
  const cp = crumbGeom.getAttribute('position') as THREE.BufferAttribute;
  const jitter = new Map<string, number>();
  for (let i = 0; i < cp.count; i++) {
    const key = `${cp.getX(i).toFixed(3)},${cp.getY(i).toFixed(3)},${cp.getZ(i).toFixed(3)}`;
    if (!jitter.has(key)) jitter.set(key, 0.7 + rnd() * 0.5);
    const s = jitter.get(key)!;
    cp.setXYZ(i, cp.getX(i) * s, cp.getY(i) * s * 0.7, cp.getZ(i) * s);
  }
  crumbGeom.computeVertexNormals();
  crumbGeom.userData.faceted = true;
  const crumbMat = track(createFruitMaterial(0x9cb86a, 0.7));
  crumbMat.flatShading = true;
  const crumbs = new THREE.InstancedMesh(crumbGeom, crumbMat, 14);
  for (let i = 0; i < 14; i++) {
    const ang = rnd() * Math.PI * 2;
    const rad = 0.012 + rnd() * 0.05;
    sVec.set(0.0018 + rnd() * 0.0016, 0.0016 + rnd() * 0.001, 0.0016 + rnd() * 0.0014);
    q.setFromEuler(new THREE.Euler((rnd() - 0.5) * 0.6, rnd() * 6.28, (rnd() - 0.5) * 0.6));
    pVec.set(-0.33 + Math.cos(ang) * rad, sVec.y * 0.55, 0.01 + Math.sin(ang) * rad * 0.6);
    m4.compose(pVec, q, sVec);
    crumbs.setMatrixAt(i, m4);
  }
  crumbs.castShadow = true;
  fruit.add(crumbs);

  return {
    standGroup,
    trayPickMesh,
    keyLight: key,
    dispose() {
      for (const d of disposables) d.dispose();
      drupes.dispose();
      cores.dispose();
      crumbs.dispose();
    },
  };
}

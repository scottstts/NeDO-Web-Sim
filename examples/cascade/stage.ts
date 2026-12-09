/**
 * Cascade — Sunlit Architectural Atrium & Machined Sculpture Stage.
 *
 * Built to production Three.js visual standards:
 * - One authoritative raking late-afternoon sun vector (`SUN_DIR`) streaming through
 *   two full-thickness recessed arched clerestory windows in the left limestone wall,
 *   throwing architectural mullion shadows & warm sunlit patches across the floor.
 * - Sun-stripped cool-sky + warm-limestone studio PMREM environment calibrated to a physical
 *   clear-sky diffuse-to-direct ratio (~0.14) so shadows retain rich depth and warm/cool split.
 * - Zero razor-edged primitives: chamfered mitered travertine basin with recessed plinth reveal,
 *   turned lathe brass finials/collars/pegs (instanced), sculpted walnut Galton cheek plates,
 *   and a double-wall spun-brass overhead bell hopper — all dimension-matched 1:1 with 38 NeDO
 *   analytic colliders.
 */

import * as THREE from 'three/webgpu';
import type { Collider, World } from '../../src/index.ts';
import {
  createArchedWindowWall,
  createBeveledBox,
  createGaltonCheekPlate,
  createMiteredBasinCurb,
  createPostBaseFlange,
  createSlidingCollar,
  createSpunBrassHopper,
  createTurnedBrassPeg,
  createTurnedFinial,
} from './geometry.ts';
import {
  createBrassMaterial,
  createLimePlasterMaterial,
  createSteelMaterial,
  createTravertineFloorMaterial,
  createTravertineMaterial,
  createWalnutMaterial,
} from './materials.ts';

// 16-bit deformable/collider layers:
export const LAYER_ORBS = 1;
export const LAYER_FUNNEL = 2;
export const LAYER_HAMMOCK = 4;
export const LAYER_STAGE = 8;

export const HAMMOCK_SPEC = {
  width: 0.96,
  depth: 0.74,
  segmentsX: 18,
  segmentsY: 14,
  centerZ: -0.10,
  rearY: 0.98,
  frontYRest: 0.87,
  frontYDump: 0.56,
};

export const BASIN_SPEC = {
  centerZ: 0.28,
  plinthH: 0.032,
  floorTopY: 0.068,
  innerHalfX: 0.68,
  innerHalfZ: 0.62,
  wallHeight: 0.165,
  wallThick: 0.064,
};

export const DISPENSER_SPEC = {
  y: 1.46,
  z: -0.15,
  spreadX: 0.22,
  spreadZ: 0.12,
};

// Single authoritative sun direction: raking late-afternoon sun streaming directly through the
// rear arched clerestory window onto the hammock, translucent orbs, and travertine basin.
const SUN_ELEV = (30 * Math.PI) / 180;
const SUN_AZIM = (-102 * Math.PI) / 180; // shining from (-X, +Y, -Z) toward (+X, -Y, +Z)
export const SUN_DIR = new THREE.Vector3(
  Math.cos(SUN_ELEV) * Math.sin(SUN_AZIM),
  Math.sin(SUN_ELEV),
  Math.cos(SUN_ELEV) * Math.cos(SUN_AZIM),
).normalize();

export interface CascadeStage {
  readonly colliders: Collider[];
  readonly frontRingMeshes: [THREE.Mesh, THREE.Mesh];
  readonly keyLight: THREE.DirectionalLight;
  updateFrontRings(frontY: number): void;
  dispose(): void;
}

/**
 * Sun-stripped architectural atrium IBL fill:
 * - Warm sunlit left clerestory glow (without an extreme competing sun disc!)
 * - Cool sky-blue upper reflection cards for crisp warm-lit / cool-shade modeling on brass & silicone
 * - Warm travertine lower hemisphere matching the real stone floor
 */
function buildAtriumFillEnvironment(): THREE.Scene {
  const s = new THREE.Scene();
  const basic = (hex: number, intensity: number, side: THREE.Side = THREE.FrontSide) => {
    const m = new THREE.MeshBasicMaterial({ side });
    m.color.setHex(hex).multiplyScalar(intensity);
    return m;
  };
  const roomGeom = new THREE.BoxGeometry(14, 8, 14, 1, 10, 1);
  const rp = roomGeom.getAttribute('position') as THREE.BufferAttribute;
  const cols = new Float32Array(rp.count * 3);
  const low = new THREE.Color(0x9d9385).multiplyScalar(0.55); // travertine floor bounce
  const mid = new THREE.Color(0xc7c2b8).multiplyScalar(0.72); // lime plaster walls
  const high = new THREE.Color(0xcde0f5).multiplyScalar(0.95); // cool sky skylight
  const c = new THREE.Color();
  for (let i = 0; i < rp.count; i++) {
    const t = Math.min(1, Math.max(0, (rp.getY(i) + 4) / 8));
    if (t < 0.45) c.copy(low).lerp(mid, t / 0.45);
    else c.copy(mid).lerp(high, (t - 0.45) / 0.55);
    cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
  }
  roomGeom.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  const room = new THREE.Mesh(roomGeom, new THREE.MeshBasicMaterial({ side: THREE.BackSide, vertexColors: true }));
  room.position.y = 2.6;
  s.add(room);

  const panel = (w: number, h: number, hex: number, k: number, pos: [number, number, number]) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), basic(hex, k, THREE.DoubleSide));
    p.position.set(...pos);
    p.lookAt(0, 0.7, 0.1);
    s.add(p);
  };
  // Controlled specular reflection cards aligned with the real left arched windows (no sun-disc blow-out!)
  panel(2.2, 2.8, 0xfff0d8, 2.4, [-5.6, 2.6, -1.6]);
  panel(2.2, 2.8, 0xffe8c6, 2.0, [-5.6, 2.6, 1.4]);
  // Cool sky skylight & subtle warm bounce opposite the windows
  panel(4.6, 3.6, 0xd8e8fa, 1.5, [0.2, 6.2, 0.2]);
  panel(3.0, 2.0, 0xf2dfc6, 0.9, [5.4, 1.8, 2.4]);
  panel(2.6, 1.6, 0xdce7f5, 0.8, [4.0, 1.6, -4.4]);
  return s;
}

export function buildStage(
  renderer: THREE.WebGPURenderer,
  scene: THREE.Scene,
  world: World,
): CascadeStage {
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T): T => {
    disposables.push(x);
    return x;
  };
  const colliders: Collider[] = [];

  // ── Environment & Physically Coherent Daylight Rig ───────────────────────
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = buildAtriumFillEnvironment();
  const envRT = pmrem.fromScene(envScene, 0.03);
  scene.environment = envRT.texture;
  // Physical clear-sky diffuse-to-direct ratio: low environmentIntensity keeps shadows crisp & deep!
  scene.environmentIntensity = 0.34;
  scene.background = new THREE.Color(0xc9c2b6);
  scene.fog = new THREE.Fog(0xd4cdc1, 6.5, 16.0);
  envScene.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
  });
  disposables.push(envRT, pmrem);

  // Single authoritative directional sun casting sharp architectural window + colored orb shadows
  const key = new THREE.DirectionalLight(0xffe9ce, 4.8);
  key.position.copy(SUN_DIR).multiplyScalar(5.2).add(new THREE.Vector3(0, 0.45, 0.15));
  key.target.position.set(0.0, 0.48, 0.15);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  const sc = key.shadow.camera;
  sc.left = -2.4; sc.right = 2.4; sc.top = 2.4; sc.bottom = -1.6;
  sc.near = 1.0; sc.far = 10.5;
  key.shadow.bias = -0.00025;
  key.shadow.normalBias = 0.0022;
  key.shadow.radius = 2.6;
  scene.add(key, key.target);

  // Cool sky skylight fill vs warm travertine bounce (strictly subordinate to key light!)
  scene.add(new THREE.HemisphereLight(0xcbe0fa, 0xa89278, 0.24));

  // Subtle practical warm bounce from the sunlit stone floor back up into the linen hammock belly
  const floorBounce = new THREE.PointLight(0xffdfb8, 0.55, 2.8, 2.0);
  floorBounce.position.set(0.15, 0.34, 0.35);
  scene.add(floorBounce);

  // Share compiled TSL NodeMaterials across matching architectural surfaces to cut cold shader compile time >2x
  const floorMat = track(createTravertineFloorMaterial());
  const basinStoneMat = track(createTravertineMaterial(0xcfc3b0));
  const plinthStoneMat = track(new THREE.MeshStandardMaterial({ color: 0x8e8578, roughness: 0.78, metalness: 0.02 }));
  const archStoneMat = basinStoneMat;
  const plasterMat = track(createLimePlasterMaterial(0xdad2c4));
  const nichePlasterMat = plasterMat;
  const walnutMat = track(createWalnutMaterial());
  const brassMat = track(createBrassMaterial());
  const steelMat = track(createSteelMaterial());

  // ── 1. Architectural Atrium Shell (Real Full-Thickness Walls & Cut Arched Windows) ─
  const floorMesh = new THREE.Mesh(track(new THREE.PlaneGeometry(16, 16)), floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);

  // Left sunlit limestone wall with TWO real full-thickness cut semicircular arched windows.
  // Rear window (cx=+0.72 -> world z=-0.52) is ray-aligned with SUN_DIR onto the hammock & basin;
  // arch apex at y=2.24m keeps both graceful semicircular arches visible in the main camera view.
  const leftWallX = -2.15;
  const leftWallDepth = 0.24;
  const leftWinSpecs = [
    { cx: -0.82, sillY: 0.48, w: 1.16, rectH: 1.18 },
    { cx: 0.72, sillY: 0.48, w: 1.16, rectH: 1.18 },
  ] as const;
  const leftWallGeom = track(
    createArchedWindowWall({
      width: 6.4,
      height: 3.9,
      depth: leftWallDepth,
      windows: leftWinSpecs,
    }),
  );
  const leftWall = new THREE.Mesh(leftWallGeom, plasterMat);
  leftWall.rotation.y = Math.PI * 0.5;
  leftWall.position.set(leftWallX, 0, 0.2);
  leftWall.castShadow = true;
  leftWall.receiveShadow = true;
  scene.add(leftWall);

  // Chamfered limestone window sills + crisp dark-steel perimeter frames & mullions recessed inside each arch
  const winW = leftWinSpecs[0].w;
  const winR = winW * 0.5;
  const winRectH = leftWinSpecs[0].rectH;
  const frameInset = 0.028;
  const frameX = leftWallX - 0.02;
  const mullionBarH = track(createBeveledBox(winW - frameInset * 2, 0.020, 0.024, 0.003));
  const mullionBarV = track(createBeveledBox(0.020, winRectH + winR - frameInset * 1.5, 0.024, 0.003));
  const jambRailGeom = track(createBeveledBox(0.028, winRectH, 0.036, 0.003));
  const bottomRailGeom = track(createBeveledBox(winW - 0.02, 0.028, 0.036, 0.003));
  const archFrameGeom = track(new THREE.TorusGeometry(winR - 0.018, 0.015, 10, 32, Math.PI));
  const sillGeom = track(createBeveledBox(winW + 0.14, 0.055, leftWallDepth + 0.08, 0.008));

  for (const win of leftWinSpecs) {
    const wz = 0.2 - win.cx;
    const sill = new THREE.Mesh(sillGeom, archStoneMat);
    sill.rotation.y = Math.PI * 0.5;
    sill.position.set(leftWallX + 0.015, win.sillY - 0.022, wz);
    sill.castShadow = true;
    sill.receiveShadow = true;
    scene.add(sill);

    // Outer steel perimeter frame (left/right jamb rails + bottom rail + semicircular arch frame)
    for (const side of [-1, 1] as const) {
      const jamb = new THREE.Mesh(jambRailGeom, steelMat);
      jamb.rotation.y = Math.PI * 0.5;
      jamb.position.set(frameX, win.sillY + winRectH * 0.5, wz + side * (winR - 0.022));
      jamb.castShadow = true;
      scene.add(jamb);
    }
    const botRail = new THREE.Mesh(bottomRailGeom, steelMat);
    botRail.rotation.y = Math.PI * 0.5;
    botRail.position.set(frameX, win.sillY + 0.018, wz);
    botRail.castShadow = true;
    scene.add(botRail);

    const archFrame = new THREE.Mesh(archFrameGeom, steelMat);
    archFrame.rotation.y = Math.PI * 0.5;
    archFrame.position.set(frameX, win.sillY + winRectH, wz);
    archFrame.castShadow = true;
    scene.add(archFrame);

    // Inner steel glazing muntins casting crisp architectural light patterns onto floor & hammock
    const vBar = new THREE.Mesh(mullionBarV, steelMat);
    vBar.rotation.y = Math.PI * 0.5;
    vBar.position.set(frameX, win.sillY + (winRectH + winR - frameInset) * 0.5, wz);
    vBar.castShadow = true;
    scene.add(vBar);

    for (const hOff of [0.42, 0.82, winRectH]) {
      const hBar = new THREE.Mesh(mullionBarH, steelMat);
      hBar.rotation.y = Math.PI * 0.5;
      hBar.position.set(frameX, win.sillY + hOff, wz);
      hBar.castShadow = true;
      scene.add(hBar);
    }
  }

  // Luminous sunlit afternoon sky plane outside the arched windows (unlit backdrop visible through apertures)
  const skyPanelMat = track(new THREE.MeshBasicMaterial({ color: 0xfff5e4 }));
  skyPanelMat.color.multiplyScalar(1.35);
  const outsideSky = new THREE.Mesh(track(new THREE.PlaneGeometry(8, 5)), skyPanelMat);
  outsideSky.rotation.y = Math.PI * 0.5;
  outsideSky.position.set(leftWallX - 1.4, 2.2, 0.2);
  scene.add(outsideSky);

  // Back gallery wall with recessed architectural plaster alcove & stepped limestone pilasters
  const backWallZ = -1.78;
  const backWall = new THREE.Mesh(track(createBeveledBox(9.0, 3.8, 0.22, 0.01)), plasterMat);
  backWall.position.set(1.2, 1.9, backWallZ - 0.11);
  backWall.receiveShadow = true;
  scene.add(backWall);

  // Subtle recessed architectural alcove bay behind the sculpture (framed by two stone pilasters & entablature)
  const alcoveW = 2.18;
  const alcoveH = 2.55;
  const alcoveBack = new THREE.Mesh(track(createBeveledBox(alcoveW, alcoveH, 0.03, 0.004)), nichePlasterMat);
  alcoveBack.position.set(0.0, alcoveH * 0.5 + 0.14, backWallZ + 0.005);
  alcoveBack.receiveShadow = true;
  scene.add(alcoveBack);

  const pilasterGeom = track(createBeveledBox(0.18, alcoveH + 0.14, 0.11, 0.01));
  for (const px of [-alcoveW * 0.5 - 0.09, alcoveW * 0.5 + 0.09]) {
    const pil = new THREE.Mesh(pilasterGeom, archStoneMat);
    pil.position.set(px, (alcoveH + 0.14) * 0.5, backWallZ + 0.055);
    pil.castShadow = true;
    pil.receiveShadow = true;
    scene.add(pil);
  }
  const lintel = new THREE.Mesh(track(createBeveledBox(alcoveW + 0.42, 0.14, 0.15, 0.01)), archStoneMat);
  lintel.position.set(0, alcoveH + 0.21, backWallZ + 0.075);
  lintel.castShadow = true;
  lintel.receiveShadow = true;
  scene.add(lintel);

  // Continuous stepped limestone baseboards along back & left walls (grounded flush on y=0)
  const backBaseboard = new THREE.Mesh(track(createBeveledBox(9.0, 0.14, 0.045, 0.008)), archStoneMat);
  backBaseboard.position.set(1.2, 0.07, backWallZ + 0.022);
  backBaseboard.receiveShadow = true;
  scene.add(backBaseboard);

  const leftBaseboard = new THREE.Mesh(track(createBeveledBox(6.4, 0.14, 0.045, 0.008)), archStoneMat);
  leftBaseboard.rotation.y = Math.PI * 0.5;
  leftBaseboard.position.set(leftWallX + leftWallDepth * 0.5 + 0.02, 0.07, 0.2);
  leftBaseboard.receiveShadow = true;
  scene.add(leftBaseboard);

  // World safety floor collider
  colliders.push(
    world.addCollider({
      type: 'plane',
      normal: [0, 1, 0],
      offset: 0,
      friction: 0.65,
      collisionGroup: LAYER_STAGE,
      collisionMask: LAYER_ORBS | LAYER_HAMMOCK,
      label: 'floor',
    }),
  );

  // ── 2. Stepped, Chamfered Travertine Catch Basin with Recessed Plinth Reveal ─
  const {
    centerZ: bZ,
    plinthH,
    floorTopY: bFloorY,
    innerHalfX: bHX,
    innerHalfZ: bHZ,
    wallHeight: bWH,
    wallThick: bWT,
  } = BASIN_SPEC;

  // Recessed darker shadow-gap plinth beneath the basin (gives floating monumental architectural grounding!)
  const plinth = new THREE.Mesh(
    track(createBeveledBox((bHX + bWT - 0.032) * 2, plinthH, (bHZ + bWT - 0.032) * 2, 0.006)),
    plinthStoneMat,
  );
  plinth.position.set(0, plinthH * 0.5, bZ);
  plinth.castShadow = true;
  plinth.receiveShadow = true;
  scene.add(plinth);

  // Chamfered travertine basin slab resting cleanly atop the recessed plinth
  const slabH = bFloorY - plinthH;
  const basinFloorMesh = new THREE.Mesh(
    track(createBeveledBox((bHX + bWT) * 2, slabH, (bHZ + bWT) * 2, 0.008)),
    basinStoneMat,
  );
  basinFloorMesh.position.set(0, plinthH + slabH * 0.5, bZ);
  basinFloorMesh.receiveShadow = true;
  basinFloorMesh.castShadow = true;
  scene.add(basinFloorMesh);

  // Continuous mitered stone curb ring (true solid wall thickness, beveled inner & outer rims, zero z-fighting!)
  const curbGeom = track(createMiteredBasinCurb(bHX, bHZ, bWT, bWH, 0.010));
  const curbMesh = new THREE.Mesh(curbGeom, basinStoneMat);
  curbMesh.position.set(0, bFloorY - 0.002, bZ);
  curbMesh.castShadow = true;
  curbMesh.receiveShadow = true;
  scene.add(curbMesh);

  // Inset brushed-brass coping strip along the beveled top of the stone curb
  const copingGeom = track(createMiteredBasinCurb(bHX + bWT * 0.36, bHZ + bWT * 0.36, bWT * 0.28, 0.008, 0.002));
  const copingMesh = new THREE.Mesh(copingGeom, brassMat);
  copingMesh.position.set(0, bFloorY + bWH - 0.003, bZ);
  copingMesh.castShadow = true;
  copingMesh.receiveShadow = true;
  scene.add(copingMesh);

  // Flush-mounted brass floor medallion rosette centered in the front open stone basin pool
  const medallion = new THREE.Mesh(track(new THREE.CylinderGeometry(0.068, 0.072, 0.003, 32)), brassMat);
  medallion.position.set(0, bFloorY + 0.001, bZ + 0.36);
  medallion.receiveShadow = true;
  scene.add(medallion);

  // Exact physics colliders matching basin floor & 4 walls 1:1
  colliders.push(
    world.addCollider({
      type: 'box',
      center: [0, bFloorY * 0.5, bZ],
      halfExtents: [bHX + bWT, bFloorY * 0.5, bHZ + bWT],
      friction: 0.68,
      collisionGroup: LAYER_STAGE,
      collisionMask: LAYER_ORBS | LAYER_HAMMOCK,
      label: 'basin-floor',
    }),
  );
  const wallMidY = bFloorY + bWH * 0.5;
  const addBoxCol = (
    cx: number, cy: number, cz: number,
    hx: number, hy: number, hz: number,
    friction: number, group: number, mask: number, label: string,
    rot?: [number, number, number, number],
  ) => {
    colliders.push(
      world.addCollider({
        type: 'box',
        center: [cx, cy, cz],
        halfExtents: [hx, hy, hz],
        rotation: rot,
        friction,
        collisionGroup: group,
        collisionMask: mask,
        label,
      }),
    );
  };
  addBoxCol(-(bHX + bWT * 0.5), wallMidY, bZ, bWT * 0.5, bWH * 0.5, bHZ + bWT, 0.55, LAYER_STAGE, LAYER_ORBS, 'basin-left');
  addBoxCol(+(bHX + bWT * 0.5), wallMidY, bZ, bWT * 0.5, bWH * 0.5, bHZ + bWT, 0.55, LAYER_STAGE, LAYER_ORBS, 'basin-right');
  addBoxCol(0, wallMidY, bZ + bHZ + bWT * 0.5, bHX, bWH * 0.5, bWT * 0.5, 0.55, LAYER_STAGE, LAYER_ORBS, 'basin-front');
  addBoxCol(0, wallMidY, bZ - bHZ - bWT * 0.5, bHX, bWH * 0.5, bWT * 0.5, 0.55, LAYER_STAGE, LAYER_ORBS, 'basin-back');

  // ── 3. Machined Tension Posts, Revolved Brass Finials, Base Flanges & Grommets ─
  const halfW = HAMMOCK_SPEC.width * 0.5;
  const halfD = HAMMOCK_SPEC.depth * 0.5;
  const postRadius = 0.019;
  const postOutX = halfW + 0.062;
  const rearZ = HAMMOCK_SPEC.centerZ - halfD;
  const frontZ = HAMMOCK_SPEC.centerZ + halfD;

  const postSpecs: Array<{ x: number; z: number; h: number; ringY: number; isFront: boolean; baseY: number }> = [
    { x: -postOutX, z: rearZ, h: 1.58, ringY: HAMMOCK_SPEC.rearY, isFront: false, baseY: 0 },
    { x: +postOutX, z: rearZ, h: 1.58, ringY: HAMMOCK_SPEC.rearY, isFront: false, baseY: 0 },
    { x: -postOutX, z: frontZ, h: 1.06, ringY: HAMMOCK_SPEC.frontYRest, isFront: true, baseY: bFloorY },
    { x: +postOutX, z: frontZ, h: 1.06, ringY: HAMMOCK_SPEC.frontYRest, isFront: true, baseY: bFloorY },
  ];

  const frontRingMeshes: THREE.Mesh[] = [];
  const finialGeom = track(createTurnedFinial(postRadius));
  const flangeGeom = track(createPostBaseFlange(postRadius));
  const collarGeom = track(createSlidingCollar(postRadius));
  const ringGeom = track(new THREE.TorusGeometry(0.022, 0.0055, 14, 28));
  const linkPinGeom = track(new THREE.CylinderGeometry(0.005, 0.005, 0.048, 14));

  for (let i = 0; i < postSpecs.length; i++) {
    const ps = postSpecs[i]!;
    const shaftLen = ps.h - ps.baseY;
    const post = new THREE.Mesh(track(new THREE.CylinderGeometry(postRadius, postRadius * 1.06, shaftLen, 24)), steelMat);
    post.position.set(ps.x, ps.baseY + shaftLen * 0.5, ps.z);
    post.castShadow = true;
    post.receiveShadow = true;
    scene.add(post);

    // Machined stepped base flange seated flush on the floor / basin floor
    const flange = new THREE.Mesh(flangeGeom, brassMat);
    flange.position.set(ps.x, ps.baseY, ps.z);
    flange.castShadow = true;
    flange.receiveShadow = true;
    scene.add(flange);

    // Lathe-revolved turned brass crown finial atop each tension post
    const finial = new THREE.Mesh(finialGeom, brassMat);
    finial.position.set(ps.x, ps.h, ps.z);
    finial.castShadow = true;
    scene.add(finial);

    // Sliding knurled brass collar + eye-bolt + corner grommet ring flush against the cloth corner
    const collar = new THREE.Mesh(collarGeom, brassMat);
    collar.position.set(ps.x, ps.ringY, ps.z);
    collar.castShadow = true;
    scene.add(collar);

    const inwardSign = ps.x > 0 ? -1 : 1;
    const linkPin = new THREE.Mesh(linkPinGeom, brassMat);
    linkPin.rotation.z = Math.PI * 0.5;
    linkPin.position.set(inwardSign * 0.032, 0, 0);
    linkPin.castShadow = true;
    collar.add(linkPin);

    const ring = new THREE.Mesh(ringGeom, brassMat);
    ring.position.set(inwardSign * 0.058, 0, 0);
    ring.rotation.x = Math.PI * 0.5;
    ring.castShadow = true;
    collar.add(ring);

    if (ps.isFront) {
      frontRingMeshes.push(collar);
    }

    colliders.push(
      world.addCollider({
        type: 'cylinder',
        center: [ps.x, ps.baseY + shaftLen * 0.5, ps.z],
        radius: postRadius,
        halfHeight: shaftLen * 0.5,
        friction: 0.4,
        collisionGroup: LAYER_STAGE,
        collisionMask: LAYER_ORBS,
        label: `post-${i}`,
      }),
    );
  }

  // ── 4. Overhead Twin-Beam Steel Gantry & Revolved Spun-Brass Bell Hopper ─
  const gantryY = 1.56;
  const crossbar = new THREE.Mesh(
    track(createBeveledBox(postOutX * 2 + 0.06, 0.026, 0.026, 0.004)),
    steelMat,
  );
  crossbar.position.set(0, gantryY, rearZ);
  crossbar.castShadow = true;
  scene.add(crossbar);

  const hopperCenterY = DISPENSER_SPEC.y + 0.07;
  const hopperZ = DISPENSER_SPEC.z;
  const ringY = hopperCenterY + 0.022; // matches outer brass flare r_outer ≈ 0.246 m
  const ringR = 0.252;
  const armX = 0.292; // strictly outside the flared brass bowl so steel arms never pierce the interior
  const armLen = Math.abs(hopperZ - rearZ);
  for (const sx of [-1, 1] as const) {
    const arm = new THREE.Mesh(track(createBeveledBox(0.020, 0.024, armLen, 0.004)), steelMat);
    arm.position.set(sx * armX, gantryY, (rearZ + hopperZ) * 0.5);
    arm.castShadow = true;
    scene.add(arm);

    // Machined brass drop-bracket & horizontal trunnion pin bolting arm cleanly onto the outer waist ring
    const dropLug = new THREE.Mesh(track(new THREE.CylinderGeometry(0.013, 0.013, gantryY - ringY + 0.016, 16)), brassMat);
    dropLug.position.set(sx * armX, 0.5 * (gantryY + ringY), hopperZ);
    dropLug.castShadow = true;
    scene.add(dropLug);

    const trunnionLen = armX - ringR + 0.008;
    const trunnion = new THREE.Mesh(track(new THREE.CylinderGeometry(0.010, 0.010, trunnionLen, 16)), brassMat);
    trunnion.rotation.z = Math.PI * 0.5;
    trunnion.position.set(sx * (ringR + trunnionLen * 0.5 - 0.004), ringY, hopperZ);
    trunnion.castShadow = true;
    scene.add(trunnion);
  }

  // Double-wall spun-brass bell hopper (wide 35 cm throat so orbs pour freely without bridging!)
  const hopperMesh = new THREE.Mesh(track(createSpunBrassHopper(0.29, 0.175, 0.20, 0.011)), brassMat);
  hopperMesh.position.set(0, hopperCenterY, hopperZ);
  hopperMesh.castShadow = true;
  hopperMesh.receiveShadow = true;
  scene.add(hopperMesh);

  // Machined brass mounting collar ring hugging the exterior of the hopper belly
  const waistRing = new THREE.Mesh(track(new THREE.TorusGeometry(ringR, 0.010, 14, 48)), brassMat);
  waistRing.rotation.x = Math.PI * 0.5;
  waistRing.position.set(0, ringY, hopperZ);
  waistRing.castShadow = true;
  scene.add(waistRing);

  // 4 outer brass-hopper rim colliders on LAYER_FUNNEL (wide 52 cm vertical sleeve around the upper bell
  // so flung/grabbed orbs bounce off the hopper while falling orbs pour freely with zero granular bridging!)
  addBoxCol(0, hopperCenterY + 0.02, hopperZ + 0.27, 0.28, 0.085, 0.012, 0.04, LAYER_FUNNEL, LAYER_ORBS, 'funnel-front');
  addBoxCol(0, hopperCenterY + 0.02, hopperZ - 0.27, 0.28, 0.085, 0.012, 0.04, LAYER_FUNNEL, LAYER_ORBS, 'funnel-back');
  addBoxCol(-0.27, hopperCenterY + 0.02, hopperZ, 0.012, 0.085, 0.28, 0.04, LAYER_FUNNEL, LAYER_ORBS, 'funnel-left');
  addBoxCol(+0.27, hopperCenterY + 0.02, hopperZ, 0.012, 0.085, 0.28, 0.04, LAYER_FUNNEL, LAYER_ORBS, 'funnel-right');

  // ── 5. Sculpted Walnut Cheek Plates, Steel Cross-Bars & 19 Instanced Turned Brass Galton Pegs ─
  // Positioned cleanly in front of & below the tilted hammock hem (frontZ=0.27, frontYDump=0.56)
  // so the sagging linen hammock never snags on the top bar and orbs tumble smoothly onto the pegs!
  const pegRadius = 0.014;
  const pegLength = 0.145;
  const pegRows: Array<{ y: number; barZ: number; count: number; spanX: number }> = [
    { y: 0.46, barZ: 0.31, count: 6, spanX: 0.84 },
    { y: 0.34, barZ: 0.39, count: 7, spanX: 0.94 },
    { y: 0.22, barZ: 0.47, count: 6, spanX: 0.84 },
  ];

  // Two sculpted oiled-walnut side cheek plates bolting cleanly into the front posts & stone basin floor
  const cheekGeom = track(createGaltonCheekPlate(frontZ, 0.50, 0.54, bFloorY, 0.026));
  const cheekX = postOutX;
  for (const sx of [-1, 1] as const) {
    const cheek = new THREE.Mesh(cheekGeom, walnutMat);
    cheek.position.set(sx * cheekX, 0, 0);
    cheek.castShadow = true;
    cheek.receiveShadow = true;
    scene.add(cheek);

    // Matching sloped side capsule collider so orbs stay channeled cleanly inside the walnut cheeks
    colliders.push(
      world.addCollider({
        type: 'capsule',
        a: [sx * (cheekX - 0.01), 0.52, frontZ + 0.02],
        b: [sx * (cheekX - 0.01), bFloorY + 0.02, 0.56],
        radius: 0.018,
        friction: 0.25,
        collisionGroup: LAYER_STAGE,
        collisionMask: LAYER_ORBS,
        label: sx < 0 ? 'cheek-left' : 'cheek-right',
      }),
    );
  }

  // Instanced Lathe-revolved turned brass pegs (all 19 detailed pegs rendered in 1 draw call!)
  const totalPegs = pegRows.reduce((s, r) => s + r.count, 0);
  const pegGeom = track(createTurnedBrassPeg(pegRadius, pegLength));
  const pegInstanced = new THREE.InstancedMesh(pegGeom, brassMat, totalPegs);
  pegInstanced.castShadow = true;
  pegInstanced.receiveShadow = true;
  scene.add(pegInstanced);

  const bushingGeom = track(new THREE.CylinderGeometry(0.015, 0.015, 0.032, 16));
  const dummy = new THREE.Object3D();
  const upVec = new THREE.Vector3(0, 1, 0);
  const dirVec = new THREE.Vector3();
  let pegIdx = 0;

  for (let r = 0; r < pegRows.length; r++) {
    const row = pegRows[r]!;
    const barZ = row.barZ;

    // Cross-rod spanning cleanly between the two walnut cheek plates with inset brass bushings + REAL collider!
    const bar = new THREE.Mesh(
      track(new THREE.CylinderGeometry(0.0085, 0.0085, cheekX * 2, 14)),
      steelMat,
    );
    bar.rotation.z = Math.PI * 0.5;
    bar.position.set(0, row.y, barZ);
    bar.castShadow = true;
    scene.add(bar);

    colliders.push(
      world.addCollider({
        type: 'capsule',
        a: [-cheekX, row.y, barZ],
        b: [+cheekX, row.y, barZ],
        radius: 0.010,
        friction: 0.20,
        collisionGroup: LAYER_STAGE,
        collisionMask: LAYER_ORBS,
        label: `galton-bar-${r}`,
      }),
    );

    for (const sx of [-1, 1] as const) {
      const bush = new THREE.Mesh(bushingGeom, brassMat);
      bush.rotation.z = Math.PI * 0.5;
      bush.position.set(sx * cheekX, row.y, barZ);
      bush.castShadow = true;
      scene.add(bush);
    }

    for (let k = 0; k < row.count; k++) {
      const px = row.count === 1 ? 0 : (k / (row.count - 1) - 0.5) * row.spanX;
      const a: [number, number, number] = [px, row.y + 0.012, barZ];
      const b: [number, number, number] = [px, row.y - 0.018, barZ + pegLength];

      dirVec.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize();
      dummy.position.set(a[0], a[1], a[2]);
      dummy.quaternion.setFromUnitVectors(upVec, dirVec);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      pegInstanced.setMatrixAt(pegIdx++, dummy.matrix);

      colliders.push(
        world.addCollider({
          type: 'capsule',
          a,
          b,
          radius: pegRadius,
          friction: 0.18,
          collisionGroup: LAYER_STAGE,
          collisionMask: LAYER_ORBS,
          label: `peg-r${r}-${k}`,
        }),
      );
    }
  }
  pegInstanced.instanceMatrix.needsUpdate = true;

  return {
    colliders,
    frontRingMeshes: [frontRingMeshes[0]!, frontRingMeshes[1]!],
    keyLight: key,
    updateFrontRings(frontY: number) {
      frontRingMeshes[0]!.position.y = frontY;
      frontRingMeshes[1]!.position.y = frontY;
    },
    dispose() {
      for (const d of disposables) d.dispose();
    },
  };
}

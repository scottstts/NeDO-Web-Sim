/**
 * Procedural architectural studio stage, two-tier dark basalt runway dais,
 * procedural PMREM lightformer environment, and directional/oculus lighting rig.
 * Zero external image or HDRI files — all geometry, textures, and IBL are generated in code.
 */
import * as THREE from 'three/webgpu';
import {
  abs,
  atan,
  color,
  float,
  floor,
  fract,
  mix,
  positionWorld,
  sin,
  smoothstep,
  vec2,
} from 'three/tsl';

export const PLATFORM_TOP_Y = 0.24;
export const PLATFORM_TOP_RADIUS = 2.15;

const HALL_RADIUS = 8.4;
const HALL_HEIGHT = 7.2;

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function valueNoise(x: number, y: number, period: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const x0 = ((ix % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y0 = ((iy % period) + period) % period;
  const y1 = (y0 + 1) % period;
  const a = hash2(x0, y0);
  const b = hash2(x1, y0);
  const c = hash2(x0, y1);
  const d = hash2(x1, y1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function createProceduralStoneNormalMap(size = 256): THREE.CanvasTexture {
  const h = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n1 = valueNoise((x / size) * 8, (y / size) * 8, 8) * 0.5;
      const n2 = valueNoise((x / size) * 24, (y / size) * 24, 24) * 0.3;
      const n3 = valueNoise((x / size) * 64, (y / size) * 64, 64) * 0.2;
      h[y * size + x] = n1 + n2 + n3;
    }
  }
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (h[y * size + xp] - h[y * size + xm]) * 1.6;
      const dy = (h[yp * size + x] - h[ym * size + x]) * 1.6;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const o = (y * size + x) * 4;
      img.data[o] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
      img.data[o + 1] = Math.round((-dy * inv * 0.5 + 0.5) * 255);
      img.data[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

function createProceduralBrushedMetalNormalMap(size = 256): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    const streak = hash2(3.7, y) * 0.65 + Math.sin(y * 1.3) * 0.35;
    for (let x = 0; x < size; x++) {
      const fine = (hash2(x * 0.15, y) - 0.5) * 0.18;
      const dy = (streak - 0.5 + fine) * 0.45;
      const inv = 1 / Math.hypot(0, dy, 1);
      const o = (y * size + x) * 4;
      img.data[o] = 128;
      img.data[o + 1] = Math.round((-dy * inv * 0.5 + 0.5) * 255);
      img.data[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

/**
 * Generates a neutral studio PMREM environment from procedural lightformer panels
 * (overhead softbox, warm front-right key card, cool front-left fill card, subtle rear rim strip).
 */
function createProceduralStudioEnvironment(renderer: THREE.WebGPURenderer): THREE.RenderTarget {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x111318);

  const addPanel = (
    w: number,
    h: number,
    hex: number,
    intensity: number,
    pos: [number, number, number],
    look: [number, number, number] = [0, 1.0, 0],
  ) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(hex).multiplyScalar(intensity) });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(look[0], look[1], look[2]);
    envScene.add(mesh);
  };

  // Overhead skylight softbox
  addPanel(6.5, 6.5, 0xfff8ee, 2.4, [0, 7.5, 0], [0, 0, 0]);
  // Front-right key softbox card
  addPanel(4.2, 5.2, 0xfff3e0, 2.1, [5.8, 3.6, 5.2]);
  // Front-left cool architectural fill window
  addPanel(4.5, 5.6, 0xc7d6ec, 1.0, [-6.4, 3.0, 2.4]);
  // Rear-left sculpting rim strip
  addPanel(2.4, 5.2, 0xe8f0ff, 1.9, [-4.2, 3.4, -5.0]);
  // Warm low bounce floor disc
  addPanel(10.0, 10.0, 0x262830, 0.5, [0, -1.5, 0], [0, 2, 0]);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envRT = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  envScene.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      (obj.material as THREE.Material).dispose();
    }
  });
  return envRT;
}

export interface StudioEnvironment {
  readonly studioGroup: THREE.Group;
  readonly platformTopY: number;
  readonly platformTopRadius: number;
  dispose(): void;
}

export function createStudioEnvironment(
  scene: THREE.Scene,
  renderer: THREE.WebGPURenderer,
): StudioEnvironment {
  const envRT = createProceduralStudioEnvironment(renderer);
  scene.environment = envRT.texture;
  scene.environmentIntensity = 0.42;
  scene.background = new THREE.Color(0x0d0f13);
  scene.fog = new THREE.FogExp2(0x0d0f13, 0.032);

  const stoneNormal = createProceduralStoneNormalMap(256);
  const metalNormal = createProceduralBrushedMetalNormalMap(256);

  const studioGroup = new THREE.Group();
  studioGroup.name = 'StudioEnvironment';
  scene.add(studioGroup);

  const disposables: Array<{ dispose(): void }> = [envRT, stoneNormal, metalNormal];

  // 1. Poured dark micro-cement floor with subtle slab joints (100% procedural TSL)
  const floorMat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    normalMap: stoneNormal,
    normalScale: new THREE.Vector2(0.22, 0.22),
  });
  {
    const wPos = positionWorld;
    const slabCoord = vec2(wPos.x, wPos.z).mul(0.5);
    const slabId = floor(slabCoord);
    const slabRand = fract(sin(slabId.x.mul(12.9898).add(slabId.y.mul(78.233))).mul(43758.5453));
    const slabTone = mix(float(0.94), float(1.06), slabRand);
    const f = fract(slabCoord);
    const edgeDist = abs(f.sub(0.5)).mul(2.0);
    const jointMask = smoothstep(0.992, 0.998, edgeDist.x).max(smoothstep(0.992, 0.998, edgeDist.y));
    const baseCol = color(0x1f2228).mul(slabTone);
    floorMat.colorNode = mix(baseCol, baseCol.mul(0.42), jointMask);
    floorMat.roughnessNode = mix(float(0.62), float(0.92), jointMask);
  }
  disposables.push(floorMat);

  const floorGeo = new THREE.CircleGeometry(HALL_RADIUS + 4, 64);
  floorGeo.rotateX(-Math.PI / 2);
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.receiveShadow = true;
  studioGroup.add(floorMesh);
  disposables.push(floorGeo);

  // 2. Hero Two-Tier Circular Honed Basalt Runway Dais (y = 0 -> PLATFORM_TOP_Y = 0.24 m)
  const daisTopMat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    normalMap: stoneNormal,
    normalScale: new THREE.Vector2(0.24, 0.24),
  });
  {
    const wPos = positionWorld;
    const r = vec2(wPos.x, wPos.z).length();
    const ang = atan(wPos.z, wPos.x);
    const sector = ang.add(Math.PI).div(Math.PI * 0.25);
    const sectorId = floor(sector);
    const sectorTone = mix(float(0.97), float(1.03), fract(sin(sectorId.mul(23.14)).mul(43758.5)));
    const angDist = abs(fract(sector).sub(0.5)).mul(2.0);
    const seamWidth = float(0.004).div(r.max(0.35));
    const radialMask = smoothstep(0.40, 0.46, r).mul(smoothstep(PLATFORM_TOP_RADIUS + 0.1, PLATFORM_TOP_RADIUS - 0.03, r));
    const grooveMask = smoothstep(float(1.0).sub(seamWidth.mul(1.8)), float(1.0).sub(seamWidth.mul(0.4)), angDist).mul(radialMask);
    const edgeShade = mix(float(1.08), float(0.86), r.div(PLATFORM_TOP_RADIUS).clamp(0.0, 1.0).pow(1.4));
    const stoneBase = color(0x30343c).mul(sectorTone).mul(edgeShade);
    daisTopMat.colorNode = mix(stoneBase, stoneBase.mul(0.45), grooveMask);
    daisTopMat.roughnessNode = mix(float(0.44), float(0.86), grooveMask);
  }
  const riserMat = new THREE.MeshStandardNodeMaterial({
    color: 0x22252c,
    roughness: 0.56,
    metalness: 0.02,
    normalMap: stoneNormal,
    normalScale: new THREE.Vector2(0.2, 0.2),
  });
  const revealMat = new THREE.MeshStandardNodeMaterial({
    color: 0x121418,
    roughness: 0.92,
    metalness: 0.06,
  });
  const brushedBronzeMat = new THREE.MeshStandardNodeMaterial({
    color: 0xb0a18a,
    metalness: 0.88,
    roughness: 0.34,
    normalMap: metalNormal,
    normalScale: new THREE.Vector2(0.18, 0.18),
  });
  const coveLightMat = new THREE.MeshStandardNodeMaterial({
    color: 0xfff5e4,
    emissive: new THREE.Color(0xffe9c7),
    emissiveIntensity: 1.65,
    roughness: 0.35,
    metalness: 0.0,
  });
  disposables.push(daisTopMat, riserMat, revealMat, brushedBronzeMat, coveLightMat);

  const addCyl = (
    rTop: number,
    rBot: number,
    h: number,
    yBase: number,
    mat: THREE.Material,
    castShadow = true,
  ) => {
    const geo = new THREE.CylinderGeometry(rTop, rBot, h, 96);
    const m = new THREE.Mesh(geo, mat);
    m.position.y = yBase + h * 0.5;
    m.castShadow = castShadow;
    m.receiveShadow = true;
    studioGroup.add(m);
    disposables.push(geo);
    return m;
  };

  // Toe-kick, lower stepped basalt riser, shadow reveal, glowing cove ring, upper honed basalt deck
  addCyl(2.46, 2.46, 0.024, 0.0, revealMat, false);
  addCyl(2.51, 2.52, 0.082, 0.024, riserMat, true);
  addCyl(2.085, 2.085, 0.030, 0.106, revealMat, false);
  addCyl(2.142, 2.15, PLATFORM_TOP_Y - 0.136, 0.136, daisTopMat, true);

  // Recessed warm LED cove ring & flush brushed titanium-bronze inlay rings
  const addFlatRing = (rInner: number, rOuter: number, y: number, mat: THREE.Material) => {
    const geo = new THREE.RingGeometry(rInner, rOuter, 96);
    geo.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(geo, mat);
    m.position.y = y;
    m.receiveShadow = true;
    studioGroup.add(m);
    disposables.push(geo);
  };
  addCyl(2.10, 2.10, 0.013, 0.1065, coveLightMat, false);
  addFlatRing(2.472, 2.506, 0.1065, brushedBronzeMat);
  addFlatRing(1.418, 1.434, PLATFORM_TOP_Y + 0.0006, brushedBronzeMat);
  addFlatRing(2.104, 2.138, PLATFORM_TOP_Y + 0.0006, brushedBronzeMat);

  // 3. Sculpted Octagonal Atelier Enclosure with 8 Fluted Corner Piers & Daylight Alcoves
  const wallMat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    normalMap: stoneNormal,
    normalScale: new THREE.Vector2(0.18, 0.18),
  });
  {
    const hGrad = positionWorld.y.div(HALL_HEIGHT).clamp(0.0, 1.0);
    wallMat.colorNode = mix(color(0x15181e), color(0x21252e), hGrad);
    wallMat.roughnessNode = float(0.86);
  }
  const pierMat = new THREE.MeshStandardNodeMaterial({
    color: 0x242832,
    roughness: 0.78,
    metalness: 0.02,
    normalMap: stoneNormal,
    normalScale: new THREE.Vector2(0.2, 0.2),
  });
  const glassMat = new THREE.MeshStandardNodeMaterial({
    color: 0x9aa8bd,
    emissive: new THREE.Color(0x90a0b8),
    emissiveIntensity: 0.42,
    roughness: 0.9,
    metalness: 0.0,
  });
  const slatMat = new THREE.MeshStandardNodeMaterial({
    color: 0x1c2028,
    roughness: 0.68,
    metalness: 0.04,
  });
  disposables.push(wallMat, pierMat, glassMat, slatMat);

  const shellGeo = new THREE.CylinderGeometry(HALL_RADIUS, HALL_RADIUS, HALL_HEIGHT, 8, 1, true);
  shellGeo.rotateY(Math.PI / 8);
  const shellMat = wallMat.clone();
  shellMat.side = THREE.BackSide;
  const shellMesh = new THREE.Mesh(shellGeo, shellMat);
  shellMesh.position.y = HALL_HEIGHT * 0.5;
  shellMesh.receiveShadow = true;
  studioGroup.add(shellMesh);
  disposables.push(shellGeo, shellMat);

  // 8 corner fluted piers + alternating acoustic slat apses / frosted daylight bays
  const pierGeo = new THREE.BoxGeometry(0.92, HALL_HEIGHT, 0.64);
  const fluteGeo = new THREE.BoxGeometry(0.085, HALL_HEIGHT - 0.6, 0.06);
  const slatGeo = new THREE.BoxGeometry(0.06, HALL_HEIGHT - 1.0, 0.08);
  const windowGeo = new THREE.PlaneGeometry(2.6, HALL_HEIGHT - 1.4);
  disposables.push(pierGeo, fluteGeo, slatGeo, windowGeo);

  const apothem = HALL_RADIUS * Math.cos(Math.PI / 8);
  const daylightBays = new Set([0, 4, 5, 7]);
  for (let i = 0; i < 8; i++) {
    const cornerAng = Math.PI / 8 + (i * Math.PI) / 4;
    const pier = new THREE.Group();
    pier.position.set(Math.cos(cornerAng) * (HALL_RADIUS - 0.45), 0, Math.sin(cornerAng) * (HALL_RADIUS - 0.45));
    pier.rotation.y = -cornerAng + Math.PI * 0.5;
    const core = new THREE.Mesh(pierGeo, pierMat);
    core.position.y = HALL_HEIGHT * 0.5;
    core.receiveShadow = true;
    pier.add(core);
    for (let r = 0; r < 5; r++) {
      const flute = new THREE.Mesh(fluteGeo, pierMat);
      flute.position.set(-0.34 + r * 0.17, HALL_HEIGHT * 0.5, 0.34);
      pier.add(flute);
    }
    studioGroup.add(pier);

    const bayAng = (i * Math.PI) / 4;
    const bay = new THREE.Group();
    bay.position.set(Math.cos(bayAng) * (apothem - 0.08), 0, Math.sin(bayAng) * (apothem - 0.08));
    bay.rotation.y = -bayAng - Math.PI * 0.5;
    if (daylightBays.has(i)) {
      const pane = new THREE.Mesh(windowGeo, glassMat);
      pane.position.set(0, HALL_HEIGHT * 0.52, 0.02);
      bay.add(pane);
    } else {
      for (let s = 0; s < 11; s++) {
        const slat = new THREE.Mesh(slatGeo, slatMat);
        slat.position.set(-1.5 + s * 0.3, HALL_HEIGHT * 0.52, 0.05);
        bay.add(slat);
      }
    }
    studioGroup.add(bay);
  }

  // 4. Architectural Studio Lighting Rig (Key + Overhead Oculus Pool + Cool Fill + Rim + Cove Bounce)
  const lightsGroup = new THREE.Group();
  lightsGroup.name = 'StudioLights';
  scene.add(lightsGroup);

  const keyLight = new THREE.DirectionalLight(0xfffaf2, 2.75);
  keyLight.position.set(5.1, 6.1, 5.1);
  keyLight.target.position.set(0, PLATFORM_TOP_Y + 0.85, 0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 20.0;
  keyLight.shadow.camera.left = -2.6;
  keyLight.shadow.camera.right = 2.6;
  keyLight.shadow.camera.top = 2.6;
  keyLight.shadow.camera.bottom = -2.6;
  keyLight.shadow.bias = -0.0002;
  keyLight.shadow.normalBias = 0.006;
  keyLight.shadow.radius = 2.2;
  lightsGroup.add(keyLight, keyLight.target);

  const oculusSpot = new THREE.SpotLight(0xfffbf4, 34, 15, Math.PI * 0.34, 0.78, 2.0);
  oculusSpot.position.set(0.25, 6.5, 0.35);
  oculusSpot.target.position.set(0, PLATFORM_TOP_Y, 0);
  oculusSpot.castShadow = false;
  lightsGroup.add(oculusSpot, oculusSpot.target);

  const fillLight = new THREE.DirectionalLight(0xcfd9ea, 0.65);
  fillLight.position.set(-5.8, 3.4, 2.2);
  fillLight.target.position.set(0, PLATFORM_TOP_Y + 0.9, 0);
  lightsGroup.add(fillLight, fillLight.target);

  const rimLight = new THREE.DirectionalLight(0xf2f6ff, 1.65);
  rimLight.position.set(-3.85, 3.6, -3.95);
  rimLight.target.position.set(0, PLATFORM_TOP_Y + 1.05, 0);
  lightsGroup.add(rimLight, rimLight.target);

  const hemiLight = new THREE.HemisphereLight(0xb6c0ce, 0x23262e, 0.24);
  lightsGroup.add(hemiLight);

  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
    const coveBounce = new THREE.PointLight(0xffeed6, 0.14, 3.0, 2.0);
    coveBounce.position.set(Math.cos(a) * 2.34, 0.18, Math.sin(a) * 2.34);
    lightsGroup.add(coveBounce);
  }

  return {
    studioGroup,
    platformTopY: PLATFORM_TOP_Y,
    platformTopRadius: PLATFORM_TOP_RADIUS,
    dispose() {
      for (const d of disposables) d.dispose();
    },
  };
}

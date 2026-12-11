/**
 * Procedural haute-couture champagne-ivory silk satin & semi-sheer silk chiffon materials
 * authored with CanvasTexture micro-weave maps + Three.js TSL `MeshPhysicalNodeMaterial`.
 */
import * as THREE from 'three/webgpu';
import {
  abs,
  color,
  dot,
  exp,
  float,
  mix,
  normalView,
  positionViewDirection,
  pow,
  smoothstep,
  texture,
  uv,
  vec2,
} from 'three/tsl';

function createSatinWeaveMaps(size = 512): { normalMap: THREE.CanvasTexture; roughMap: THREE.CanvasTexture } {
  const normCanvas = document.createElement('canvas');
  normCanvas.width = size;
  normCanvas.height = size;
  const nCtx = normCanvas.getContext('2d')!;
  const nImg = nCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  const rImg = rCtx.createImageData(size, size);

  const height = new Float32Array(size * size);
  const TAU = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const ny = (y / size) * TAU;
    for (let x = 0; x < size; x++) {
      const nx = (x / size) * TAU;
      const warp = Math.sin(nx * 64.0) * 0.55 + Math.sin(nx * 128.0 + 0.7) * 0.20;
      const weft = Math.sin(ny * 32.0 + Math.sin(nx * 8.0) * 0.6) * 0.25;
      const twill = Math.sin(nx * 32.0 + ny * 64.0) * 0.18;
      const slub =
        Math.sin(nx * 3.0 + Math.cos(ny * 2.0) * 1.4) * 0.12 +
        Math.sin(ny * 5.0 - Math.sin(nx * 4.0) * 0.9) * 0.10;
      height[y * size + x] = warp + weft + twill + slub;
    }
  }

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const idx = (y * size + x) * 4;

      const dhdx = (height[y * size + xp] - height[y * size + xm]) * 0.42;
      const dhdy = (height[yp * size + x] - height[ym * size + x]) * 0.42;
      const len = Math.hypot(dhdx, dhdy, 1.0);
      nImg.data[idx + 0] = Math.round(((-dhdx / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 1] = Math.round(((-dhdy / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 2] = Math.round(((1.0 / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 3] = 255;

      const h = height[y * size + x];
      const rVal = Math.max(0, Math.min(255, Math.round((0.5 + h * 0.16) * 255)));
      rImg.data[idx + 0] = rVal;
      rImg.data[idx + 1] = rVal;
      rImg.data[idx + 2] = rVal;
      rImg.data[idx + 3] = 255;
    }
  }

  nCtx.putImageData(nImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(18, 22);
  normalMap.anisotropy = 8;
  normalMap.colorSpace = THREE.NoColorSpace;

  const roughMap = new THREE.CanvasTexture(roughCanvas);
  roughMap.wrapS = THREE.RepeatWrapping;
  roughMap.wrapT = THREE.RepeatWrapping;
  roughMap.anisotropy = 8;
  roughMap.colorSpace = THREE.NoColorSpace;

  return { normalMap, roughMap };
}

function createChiffonWeaveMaps(size = 512): { normalMap: THREE.CanvasTexture; densityMap: THREE.CanvasTexture } {
  const normCanvas = document.createElement('canvas');
  normCanvas.width = size;
  normCanvas.height = size;
  const nCtx = normCanvas.getContext('2d')!;
  const nImg = nCtx.createImageData(size, size);

  const densCanvas = document.createElement('canvas');
  densCanvas.width = size;
  densCanvas.height = size;
  const dCtx = densCanvas.getContext('2d')!;
  const dImg = dCtx.createImageData(size, size);

  const height = new Float32Array(size * size);
  const TAU = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const ny = (y / size) * TAU;
    for (let x = 0; x < size; x++) {
      const nx = (x / size) * TAU;
      const warp = Math.cos(nx * 56.0);
      const weft = Math.cos(ny * 56.0);
      const crepe = Math.sin(nx * 19.0 + ny * 13.0) * 0.25 + Math.cos(nx * 11.0 - ny * 23.0) * 0.22;
      height[y * size + x] = (warp + weft) * 0.45 + crepe;
    }
  }

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const idx = (y * size + x) * 4;

      const dhdx = (height[y * size + xp] - height[y * size + xm]) * 0.36;
      const dhdy = (height[yp * size + x] - height[ym * size + x]) * 0.36;
      const len = Math.hypot(dhdx, dhdy, 1.0);
      nImg.data[idx + 0] = Math.round(((-dhdx / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 1] = Math.round(((-dhdy / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 2] = Math.round(((1.0 / len) * 0.5 + 0.5) * 255);
      nImg.data[idx + 3] = 255;

      const dens = Math.max(0, Math.min(255, Math.round((0.55 + height[y * size + x] * 0.14) * 255)));
      dImg.data[idx + 0] = dens;
      dImg.data[idx + 1] = dens;
      dImg.data[idx + 2] = dens;
      dImg.data[idx + 3] = 255;
    }
  }

  nCtx.putImageData(nImg, 0, 0);
  dCtx.putImageData(dImg, 0, 0);

  const normalMap = new THREE.CanvasTexture(normCanvas);
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(22, 26);
  normalMap.anisotropy = 8;
  normalMap.colorSpace = THREE.NoColorSpace;

  const densityMap = new THREE.CanvasTexture(densCanvas);
  densityMap.wrapS = THREE.RepeatWrapping;
  densityMap.wrapT = THREE.RepeatWrapping;
  densityMap.anisotropy = 8;
  densityMap.colorSpace = THREE.NoColorSpace;

  return { normalMap, densityMap };
}

export interface DressMaterials {
  readonly satinMaterial: THREE.MeshPhysicalNodeMaterial;
  readonly chiffonMaterial: THREE.MeshPhysicalNodeMaterial;
  dispose(): void;
}

export function createDressMaterials(): DressMaterials {
  const satinMaps = createSatinWeaveMaps(512);
  const chiffonMaps = createChiffonWeaveMaps(512);

  const satinMaterial = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.0,
    sheen: 0.72,
    sheenRoughness: 0.34,
    sheenColor: new THREE.Color(0xfff9ee),
    normalMap: satinMaps.normalMap,
    normalScale: new THREE.Vector2(0.08, 0.08),
    side: THREE.DoubleSide,
  });

  {
    const gUv = uv();
    const weaveUv = vec2(gUv.x.mul(18.0), gUv.y.mul(22.0));
    const microR = texture(satinMaps.roughMap, weaveUv).g;

    const collarSeam = exp(abs(gUv.y.sub(0.92)).mul(-420.0));
    const distSlitSeam = gUv.x.min(float(1.0).sub(gUv.x));
    const slitSeamBand = smoothstep(0.44, 0.47, gUv.y).mul(float(1.0).sub(smoothstep(0.655, 0.665, gUv.y)));
    const princessSeam = exp(distSlitSeam.mul(-280.0)).mul(slitSeamBand);

    const seamMask = collarSeam.mul(0.26).max(princessSeam.mul(0.35));

    const baseIvory = color(0xf2eadb);
    const seamTint = color(0xc9b99e);
    const hemSoft = mix(float(0.955), float(1.0), smoothstep(0.0, 0.08, gUv.y));
    const weaveVar = mix(float(0.985), float(1.015), microR);

    satinMaterial.colorNode = mix(baseIvory.mul(weaveVar).mul(hemSoft), seamTint, seamMask.mul(0.55));
    satinMaterial.roughnessNode = mix(
      mix(float(0.24), float(0.34), microR),
      float(0.54),
      seamMask,
    );
  }

  const chiffonMaterial = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.0,
    sheen: 0.82,
    sheenRoughness: 0.44,
    sheenColor: new THREE.Color(0xfffaf2),
    normalMap: chiffonMaps.normalMap,
    normalScale: new THREE.Vector2(0.11, 0.11),
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  {
    const cUv = uv();
    const weaveUv = vec2(cUv.x.mul(22.0), cUv.y.mul(26.0));
    const microD = texture(chiffonMaps.densityMap, weaveUv).g;

    const ndotv = abs(dot(normalView, positionViewDirection)).clamp(0.0, 1.0);
    const fresnel = pow(float(1.0).sub(ndotv), float(2.05));

    const collarBoost = smoothstep(0.84, 0.99, cUv.y).mul(0.16);
    const hemRolled = float(1.0).sub(smoothstep(0.0, 0.014, cUv.y)).mul(0.12);
    const edgeDist = cUv.x.min(float(1.0).sub(cUv.x));
    const edgeHem = float(1.0).sub(smoothstep(0.0, 0.012, edgeDist)).mul(0.12);

    const baseAlpha = mix(float(0.42), float(0.86), fresnel)
      .add(collarBoost)
      .add(hemRolled)
      .add(edgeHem)
      .mul(mix(float(0.92), float(1.06), microD))
      .clamp(0.36, 0.94);

    const sheerIvory = mix(color(0xf8f3e9), color(0xf0e7d6), fresnel.mul(0.45));
    chiffonMaterial.colorNode = sheerIvory;
    chiffonMaterial.roughnessNode = mix(float(0.48), float(0.60), microD);
    chiffonMaterial.opacityNode = baseAlpha;
  }

  return {
    satinMaterial,
    chiffonMaterial,
    dispose() {
      satinMaterial.dispose();
      chiffonMaterial.dispose();
      satinMaps.normalMap.dispose();
      satinMaps.roughMap.dispose();
      chiffonMaps.normalMap.dispose();
      chiffonMaps.densityMap.dispose();
    },
  };
}

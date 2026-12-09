/**
 * Cascade — Causally coupled procedural TSL PBR materials with derivative specular AA.
 *
 * Every material derives albedo, roughness, metalness, micro-bump, and transmission from
 * shared structural fields (yarn height, sedimentary strata + pores, cathedral wood grain,
 * brushed metal grain, internal silicone bubble density) rather than unrelated noise layers.
 */

import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  color,
  dFdx,
  dFdy,
  dot,
  float,
  fract,
  fwidth,
  max,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  mx_worley_noise_float,
  normalView,
  normalize,
  positionWorld,
  sin,
  smoothstep,
  sqrt,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

/** Toksvig-style screen-space normal-derivative specular AA preventing micro-highlight shimmer. */
function specularAaRoughness(baseRoughness: Parameters<typeof float>[0], normalNode = normalView) {
  const r = float(baseRoughness);
  const dx = dFdx(normalNode);
  const dy = dFdy(normalNode);
  const variance = max(dot(dx, dx), dot(dy, dy)).mul(0.5);
  return clamp(sqrt(r.mul(r).add(variance)), 0.04, 1.0);
}

export interface OrbPalette {
  readonly name: string;
  readonly baseHex: number;
  readonly attenuationHex: number;
  readonly shadowHex: number;
  readonly rimHex: number;
}

export const ORB_PALETTES: readonly OrbPalette[] = [
  {
    name: 'amber',
    baseHex: 0xf4a234,
    attenuationHex: 0xc95b0c,
    shadowHex: 0xb86b1e,
    rimHex: 0xffd584,
  },
  {
    name: 'emerald',
    baseHex: 0x32b886,
    attenuationHex: 0x0e7350,
    shadowHex: 0x258462,
    rimHex: 0x8ef2cb,
  },
  {
    name: 'cobalt',
    baseHex: 0x3e83e0,
    attenuationHex: 0x1644a3,
    shadowHex: 0x2f60b0,
    rimHex: 0x98c4ff,
  },
  {
    name: 'coral',
    baseHex: 0xe4586a,
    attenuationHex: 0xb01c36,
    shadowHex: 0xb04252,
    rimHex: 0xffa6b3,
  },
  {
    name: 'amethyst',
    baseHex: 0x9360dc,
    attenuationHex: 0x4f2396,
    shadowHex: 0x6b45a8,
    rimHex: 0xcfaeff,
  },
];

/**
 * Shared translucent jewel-toned silicone orb material driven by per-geometry palette attributes
 * (`orbBase`, `orbDeep`, `orbRim`) so all 5 jewel palettes share ONE single compiled WebGPU
 * physical-transmission shader program (eliminating 4× redundant cold compiles & spawn stutters!).
 * Internal micro-bubbles are anchored in `restPos` so they squash and shear with the tet cage.
 */
export function createSharedSiliconeOrbMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const rp = attribute('restPos', 'vec3');
  const base = attribute('orbBase', 'vec3');
  const deep = attribute('orbDeep', 'vec3');
  const rimCol = attribute('orbRim', 'vec3');

  // Shared internal suspended micro-bubble + density field
  const bField = mx_worley_noise_float(rp.mul(64));
  const bGate = smoothstep(0.40, 0.78, mx_noise_float(rp.mul(15).add(2.3)));
  const bubbles = smoothstep(0.14, 0.04, bField).mul(bGate);
  const densityVar = mx_fractal_noise_float(rp.mul(18), 2, 2.0, 0.5).mul(0.5).add(0.5);

  const bodyColor = mix(deep, base, densityVar.mul(0.35).add(0.65));
  const tint = mix(bodyColor, rimCol, bubbles.mul(0.55));
  m.colorNode = vec4(tint, 1);

  m.transmissionNode = clamp(float(0.82).sub(bubbles.mul(0.28)), 0.20, 0.90);
  m.thickness = 0.085;
  m.ior = 1.46;
  m.attenuationColor = new THREE.Color(0xe8dfd4);
  m.attenuationDistance = 0.14;
  m.roughnessNode = specularAaRoughness(mix(float(0.045), float(0.18), bubbles));
  m.clearcoat = 1.0;
  m.clearcoatRoughness = 0.04;
  m.specularIntensity = 1.0;

  // Grazing Fresnel rim translucency & suspended bubble glints (standard PCF depth shadows — no flat colored floor blobs)
  const rim = float(1).sub(abs(normalView.z)).pow(2.4);
  m.emissiveNode = rimCol
    .mul(rim.mul(0.11).add(0.025))
    .add(vec3(1, 0.98, 0.94).mul(bubbles.mul(0.16)));
  return m;
}

/**
 * Plain-weave heavyweight natural Belgian linen hammock cloth.
 * A single footprint-filtered warp/weft yarn height field drives albedo, roughness,
 * woven hem stripes, reinforced corner grommet tabs, and screen-derivative micro-bump.
 */
export function createHammockClothMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide });
  const u = uv();

  // Footprint filtering prevents aliasing when viewing the weave at grazing angles or distance
  const uvFootprint = max(fwidth(u.x), fwidth(u.y));
  const weaveFade = smoothstep(0.018, 0.002, uvFootprint);

  const freqX = float(210.0);
  const freqY = float(165.0);
  const warpWave = sin(u.x.mul(freqX)).mul(0.5).add(0.5);
  const weftWave = sin(u.y.mul(freqY)).mul(0.5).add(0.5);
  const alt = sin(u.x.mul(freqX.mul(0.5))).mul(sin(u.y.mul(freqY.mul(0.5)))).mul(0.5).add(0.5);
  const yarnHeight = mix(float(0.5), mix(warpWave, weftWave, alt), weaveFade);

  // Subtle hand-loomed slub variation along warp & weft directions
  const slub = mx_fractal_noise_float(vec3(u.x.mul(16), u.y.mul(12), float(0.4)), 3, 2.0, 0.5)
    .mul(0.5)
    .add(0.5);

  // Woven terracotta architectural border stripes near front & back hems
  const nearFrontBack = max(
    smoothstep(0.018, 0.028, u.y).mul(smoothstep(0.072, 0.062, u.y)),
    smoothstep(0.018, 0.028, float(1.0).sub(u.y)).mul(smoothstep(0.072, 0.062, float(1.0).sub(u.y))),
  );
  // Subtle darker reinforced saddle-leather/canvas corner patches around the 4 grommets
  const cornerX = max(smoothstep(0.14, 0.04, u.x), smoothstep(0.86, 0.96, u.x));
  const cornerY = max(smoothstep(0.16, 0.05, u.y), smoothstep(0.84, 0.95, u.y));
  const cornerPatch = cornerX.mul(cornerY);

  const linenLight = color(0xd9ccb6);
  const linenShadow = color(0xb7a488);
  const stripe = color(0xa65024);
  const leather = color(0x6e472b);

  const weaveColor = mix(linenShadow, linenLight, clamp(yarnHeight.mul(0.62).add(slub.mul(0.38)), 0, 1));
  const withStripe = mix(weaveColor, stripe, nearFrontBack.mul(0.82));
  const finalColor = mix(withStripe, leather, cornerPatch.mul(0.75));
  m.colorNode = vec4(finalColor, 1);

  // Coupled roughness: recessed weave crevices are rougher; corner tabs slightly burnished
  const baseRough = mix(float(0.95), float(0.76), yarnHeight);
  m.roughnessNode = specularAaRoughness(mix(baseRough, float(0.52), cornerPatch));
  m.sheen = 0.58;
  m.sheenColor = new THREE.Color(0xf6ede0);
  m.sheenRoughness = 0.72;
  m.specularIntensity = 0.24;

  // Derivative micro-normal from yarnHeight (filtered smoothly to zero at distance)
  const bumpScale = float(0.14).mul(weaveFade);
  const dHx = dFdx(yarnHeight);
  const dHy = dFdy(yarnHeight);
  m.normalNode = normalize(normalView.add(vec3(dHx.negate(), dHy.negate(), float(0)).mul(bumpScale)));
  return m;
}

/**
 * Honed warm Roman travertine limestone for the catch basin and architectural trim.
 * Shared sedimentary veining + Worley pit field drives color, roughness, and subtle relief.
 */
export function createTravertineMaterial(tintHex = 0xd2c7b6): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const wp = positionWorld;
  const strata = mx_fractal_noise_float(vec3(wp.x.mul(2.2), wp.y.mul(13.0), wp.z.mul(2.2)), 4, 2.15, 0.52)
    .mul(0.5)
    .add(0.5);
  const fineGrain = mx_noise_float(wp.mul(34)).mul(0.5).add(0.5);
  const pores = smoothstep(0.20, 0.06, mx_worley_noise_float(wp.mul(vec3(28, 52, 28))));

  const cLight = color(tintHex);
  const cVein = color(tintHex).mul(0.79);
  const cPit = color(tintHex).mul(0.64);
  const veined = mix(cVein, cLight, smoothstep(0.24, 0.78, strata.mul(0.8).add(fineGrain.mul(0.2))));
  const stone = mix(veined, cPit, pores.mul(0.38));
  m.colorNode = vec4(stone, 1);

  const rough = clamp(float(0.50).add(pores.mul(0.34)).sub(strata.mul(0.10)), 0.36, 0.90);
  m.roughnessNode = specularAaRoughness(rough);
  m.metalness = 0.02;

  const h = strata.mul(0.35).sub(pores.mul(0.65));
  m.normalNode = normalize(normalView.add(vec3(dFdx(h).negate(), dFdy(h).negate(), float(0)).mul(0.08)));
  return m;
}

/**
 * Large-format honed limestone gallery floor tiles (0.88 m modules) with recessed grout joints,
 * subtle per-tile tonal variation, and specular AA.
 */
export function createTravertineFloorMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const wp = positionWorld;
  const tileSize = float(0.88);
  const tileCoord = vec2(wp.x, wp.z).div(tileSize);
  const tileId = tileCoord.floor();
  const local = fract(tileCoord);

  // Clean recessed grout joint along tile borders
  const edgeDist = max(abs(local.x.sub(0.5)), abs(local.y.sub(0.5)));
  const grout = smoothstep(0.489, 0.495, edgeDist);

  // Per-tile deterministic tonal & vein offset so tiles never look tiled identically
  const tileSeed = mx_noise_float(vec3(tileId.x.mul(13.7), float(1.3), tileId.y.mul(19.3)));
  const tileTone = tileSeed.mul(0.08).add(0.96);

  const strata = mx_fractal_noise_float(
    vec3(wp.x.mul(1.9).add(tileSeed.mul(4.0)), wp.z.mul(3.6), float(0.7)),
    2,
    2.1,
    0.5,
  )
    .mul(0.5)
    .add(0.5);

  const slabLight = color(0xd2c9ba).mul(tileTone);
  const slabVein = color(0xb7ab98).mul(tileTone);
  const groutCol = color(0x887f72);
  const slab = mix(slabVein, slabLight, smoothstep(0.25, 0.78, strata));
  m.colorNode = vec4(mix(slab, groutCol, grout), 1);

  const rough = mix(clamp(float(0.46).sub(strata.mul(0.08)), 0.34, 0.72), float(0.92), grout);
  m.roughnessNode = specularAaRoughness(rough);
  m.metalness = 0.02;

  const h = float(1.0).sub(grout).mul(0.5);
  m.normalNode = normalize(normalView.add(vec3(dFdx(h).negate(), dFdy(h).negate(), float(0)).mul(0.09)));
  return m;
}

/**
 * Satin oiled American walnut for the CNC-milled Galton side cheek plates.
 * Follows the procedural walnut PBR bundle (roughness ~0.42, clearcoat ~0.55, cathedral grain).
 */
export function createWalnutMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const wp = positionWorld;
  const warp = mx_fractal_noise_float(wp.mul(vec3(8, 3, 8)), 3, 2.0, 0.5).mul(0.35);
  const rings = sin(wp.y.mul(46).add(wp.z.mul(16)).add(warp.mul(14))).mul(0.5).add(0.5);
  const pores = mx_noise_float(wp.mul(vec3(110, 22, 110))).mul(0.5).add(0.5);

  const heartwood = color(0x4b2e1e);
  const sapGrain = color(0x734a31);
  const wood = mix(heartwood, sapGrain, smoothstep(0.22, 0.82, rings.mul(0.75).add(pores.mul(0.25))));
  m.colorNode = vec4(wood, 1);

  const rough = mix(float(0.52), float(0.34), rings);
  m.roughnessNode = specularAaRoughness(rough);
  m.metalness = 0.03;
  m.clearcoat = 0.55;
  m.clearcoatRoughness = 0.26;

  const h = rings.mul(0.5).add(pores.mul(0.5));
  m.normalNode = normalize(normalView.add(vec3(dFdx(h).negate(), dFdy(h).negate(), float(0)).mul(0.07)));
  return m;
}

/**
 * Turned brushed architectural brass (warm antique-gold range: metalness 0.90, roughness 0.20–0.32).
 */
export function createBrassMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const wp = positionWorld;
  const brushed = mx_noise_float(wp.mul(vec3(75, 18, 75))).mul(0.5).add(0.5);
  const patina = mx_fractal_noise_float(wp.mul(9), 3, 2.0, 0.5).mul(0.5).add(0.5);

  const warmBrass = color(0xc99a4a);
  const brightBrass = color(0xe4c279);
  const aged = color(0x9a7132);
  const col = mix(aged, mix(warmBrass, brightBrass, brushed.mul(0.55)), patina.mul(0.45).add(0.55));
  m.colorNode = vec4(col, 1);
  m.metalness = 0.90;
  m.roughnessNode = specularAaRoughness(mix(float(0.18), float(0.34), float(1).sub(brushed).mul(0.6).add(float(1).sub(patina).mul(0.4))));
  return m;
}

/**
 * Matte blued/anodized architectural steel with subtle satin bead-blast grain.
 */
export function createSteelMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const wp = positionWorld;
  const grain = mx_noise_float(wp.mul(58)).mul(0.5).add(0.5);
  const sheenVar = mx_fractal_noise_float(wp.mul(7), 2, 2.0, 0.5).mul(0.5).add(0.5);
  m.colorNode = vec4(mix(color(0x21242a), color(0x323740), grain.mul(0.5).add(sheenVar.mul(0.5))), 1);
  m.metalness = 0.80;
  m.roughnessNode = specularAaRoughness(mix(float(0.30), float(0.46), grain));
  return m;
}

/**
 * Warm Venetian lime plaster for the sunlit gallery atrium walls (roughness 0.88–0.95).
 */
export function createLimePlasterMaterial(tintHex = 0xdad2c4): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const wp = positionWorld;
  const trowel = mx_fractal_noise_float(wp.mul(vec3(1.4, 2.2, 1.4)), 4, 2.0, 0.52).mul(0.5).add(0.5);
  const micro = mx_noise_float(wp.mul(24)).mul(0.5).add(0.5);
  const cA = color(tintHex).mul(0.90);
  const cB = color(tintHex);
  m.colorNode = vec4(mix(cA, cB, trowel.mul(0.75).add(micro.mul(0.25))), 1);
  m.roughnessNode = mix(float(0.86), float(0.95), trowel);
  m.metalness = 0.0;
  return m;
}

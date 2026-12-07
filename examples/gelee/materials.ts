/**
 * Gelée — TSL node materials for the desserts and the stage.
 *
 * Desserts are skinned on the GPU from coarse tet cages; their `normal` attribute stays at the rest
 * pose, so every dessert material rebuilds a smooth deformed normal from three embedded stencil
 * points (`skinS0..2`) in the vertex stage. Procedural detail reads the rest-pose `restPos`
 * attribute so it sticks to the material while the body squashes.
 */

import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  color,
  cross,
  float,
  length,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  mx_noise_vec3,
  mx_worley_noise_float,
  normalView,
  normalize,
  positionWorld,
  sin,
  smoothstep,
  transformNormalToView,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

/** Smooth, deformed view-space normal reconstructed from the skinned stencil points. */
export function skinnedNormalView() {
  const s0 = attribute('skinS0', 'vec3');
  const s1 = attribute('skinS1', 'vec3');
  const s2 = attribute('skinS2', 'vec3');
  const nLocal = normalize(cross(s1.sub(s0), s2.sub(s0)));
  return normalize(transformNormalToView(nLocal).toVarying('vGeleeSkinNormal'));
}

export const restPos = () => attribute('restPos', 'vec3');

// ── Hero: panna-cotta base + rose jelly crown ─────────────────────────────────

export function createLayeredJellyMaterial(opts: { center: THREE.Vector3; layerY: number }): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const rp = restPos();
  const local = rp.sub(vec3(opts.center.x, 0, opts.center.z));
  const ang = local.z.atan(local.x);
  const wave = sin(ang.mul(3)).mul(0.0022).add(mx_noise_float(rp.mul(55)).mul(0.0012));
  const jelly = smoothstep(opts.layerY - 0.0015, opts.layerY + 0.0015, rp.y.add(wave));

  // vanilla-bean specks in the panna cotta, suspended micro-bubbles in the jelly
  const speckField = mx_worley_noise_float(rp.mul(240));
  const speckGate = smoothstep(0.35, 0.65, mx_noise_float(rp.mul(30)));
  const specks = smoothstep(0.16, 0.05, speckField).mul(speckGate).mul(float(1).sub(jelly));
  const bubbleField = mx_worley_noise_float(rp.mul(70));
  const bubbleGate = smoothstep(0.55, 0.8, mx_noise_float(rp.mul(9).add(3.1)));
  const bubbles = smoothstep(0.11, 0.035, bubbleField).mul(bubbleGate).mul(jelly);

  const cream = color(0xf7e8d2);
  const rose = color(0xf58a9c);
  const base = mix(cream, rose, jelly);
  m.colorNode = vec4(mix(base, color(0x5a3a26), specks.mul(0.8)), 1);
  // Partly transmissive only: at full transmission the jelly has no body colour of its own and
  // simply shows the grey wall and marble refracted through it.
  m.transmissionNode = mix(float(0.0), float(0.55), jelly).sub(bubbles.mul(0.2));
  m.thickness = 0.07;
  m.ior = 1.36;
  m.attenuationColor = new THREE.Color(0xf0607c);
  m.attenuationDistance = 0.05;
  m.roughnessNode = mix(float(0.5), float(0.05), jelly);
  m.clearcoatNode = jelly.mul(0.9).add(float(1).sub(jelly).mul(0.12));
  m.clearcoatRoughness = 0.06;
  m.sheenNode = vec3(1, 0.97, 0.92).mul(float(1).sub(jelly).mul(0.3));
  m.sheenRoughness = 0.6;
  // warm wrap-light fakes subsurface scattering in the dense panna cotta (strongest at grazing angles)
  const wrap = float(1).sub(abs(normalView.z)).pow(2);
  m.emissiveNode = mix(color(0xffd9b4).mul(wrap.mul(0.1).add(0.03)), color(0xff6480).mul(0.1), jelly)
    .add(vec3(1, 0.96, 0.95).mul(bubbles.mul(0.22)));
  m.normalNode = skinnedNormalView();
  m.castShadowNode = vec4(mix(color(0x000000), color(0xd98c98), jelly.mul(0.55)), 1);
  return m;
}

// ── Apricot pâte de fruit gumdrop, rolled in sugar ────────────────────────────

export function createSugaredGumdropMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const rp = restPos();
  // jittered (Worley) sugar grains: no grid pattern, two octaves of crystal size
  const g1 = smoothstep(0.42, 0.16, mx_worley_noise_float(rp.mul(780)));
  const g2 = smoothstep(0.38, 0.12, mx_worley_noise_float(rp.mul(430).add(11.3)));
  const coverage = smoothstep(0.15, 0.55, mx_fractal_noise_float(rp.mul(60), 3, 2.0, 0.5).add(0.5));
  const sugar = clamp(g1.add(g2.mul(0.8)), 0, 1).mul(coverage);
  const facet = mx_noise_vec3(rp.mul(1300));
  const apricot = color(0xf6a565);
  m.colorNode = vec4(mix(apricot, color(0xfff4e6), sugar.mul(0.62)), 1);
  m.transmissionNode = float(0.5).sub(sugar.mul(0.35));
  m.thickness = 0.045;
  m.ior = 1.42;
  m.attenuationColor = new THREE.Color(0xec8a3e);
  m.attenuationDistance = 0.04;
  m.roughnessNode = mix(float(0.34), float(0.08), sugar);
  const n = skinnedNormalView();
  m.normalNode = normalize(n.add(facet.mul(sugar).mul(1.6)));
  m.specularIntensity = 1.0;
  m.emissiveNode = color(0xff9142).mul(0.035);
  m.castShadowNode = vec4(color(0x6a3010), 1);
  return m;
}

// ── Guimauve: matte, powdery marshmallow ──────────────────────────────────────

export function createMarshmallowMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const rp = restPos();
  const powder = mx_fractal_noise_float(rp.mul(160), 3, 2.0, 0.55).mul(0.5).add(0.5);
  const dust = smoothstep(0.08, 0.02, mx_worley_noise_float(rp.mul(520)));
  const base = mix(color(0xefdfd2), color(0xfffaf5), clamp(powder.add(dust.mul(0.6)), 0, 1));
  m.colorNode = vec4(base, 1);
  m.roughnessNode = float(0.9).add(dust.mul(0.08));
  m.sheen = 0.7;
  m.sheenColor = new THREE.Color(0xfff3ec);
  m.sheenRoughness = 0.7;
  m.specularIntensity = 0.35;
  m.emissiveNode = color(0xffdcd0).mul(0.025);
  m.normalNode = skinnedNormalView();
  return m;
}

// ── Mirror-glaze berry dome with a fleck of gold leaf ─────────────────────────

export function createMirrorGlazeMaterial(opts: { center: THREE.Vector3; biscuitTop: number; wellY: number }): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const rp = restPos();
  const d = length(vec2(rp.x.sub(opts.center.x), rp.z.sub(opts.center.z)));
  const ragged = mx_noise_float(rp.mul(260)).mul(0.0022);
  // a crumpled gold-leaf fleck laid in the crown's well
  const leaf = smoothstep(0.0105, 0.0085, d.add(ragged)).mul(smoothstep(opts.wellY - 0.002, opts.wellY + 0.002, rp.y));
  // a golden sablé disc under the glaze, with a slightly irregular drip line
  const biscuit = smoothstep(opts.biscuitTop + 0.0005, opts.biscuitTop - 0.0005, rp.y.add(mx_noise_float(rp.mul(140)).mul(0.0009)));
  const crumb = mx_fractal_noise_float(rp.mul(500), 3, 2.0, 0.6).mul(0.5).add(0.5);
  const sable = mix(color(0xc98e4e), color(0xe8bf84), crumb);
  const glazeVar = mx_noise_float(rp.mul(18)).mul(0.5).add(0.5);
  const berry = mix(color(0x5e0c2a), color(0x8d1a45), glazeVar);
  m.colorNode = vec4(mix(mix(berry, color(0xe8c06a), leaf), sable, biscuit), 1);
  m.metalnessNode = leaf.mul(float(1).sub(biscuit));
  // the sharp mirror comes from the clearcoat alone; the glaze body underneath is a softer, dimmer lobe
  m.roughnessNode = mix(mix(float(0.22), float(0.28), leaf), float(0.85), biscuit);
  m.clearcoatNode = float(1).sub(leaf).mul(float(1).sub(biscuit));
  m.clearcoatRoughness = 0.02;
  m.ior = 1.5;
  m.specularIntensityNode = float(0.5).mul(float(1).sub(leaf)).add(leaf);
  const n = skinnedNormalView();
  const crinkle = mx_noise_float(rp.mul(900)).mul(leaf).mul(0.35);
  m.normalNode = normalize(n.add(vec3(crinkle, crinkle.mul(0.5), crinkle.negate())));
  return m;
}

// ── Stage ─────────────────────────────────────────────────────────────────────

/** Polished Carrara-style marble with domain-warped veins, in world XZ. */
export function createMarbleMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const p = positionWorld;
  // Veins are the zero set of a domain-warped fractal field (a branching network rather than
  // evenly spaced iso-lines), each wrapped in a soft grey halo, plus sparse hairline veins.
  const q = p.mul(vec3(1.6, 1.6, 2.4));
  const warp = mx_noise_vec3(q.mul(0.7)).mul(0.55);
  const f1 = mx_fractal_noise_float(q.add(warp), 5, 2.05, 0.52);
  const f2 = mx_fractal_noise_float(q.mul(3.1).add(warp.mul(2.0)).add(17.0), 4, 2.0, 0.5);
  const vein = smoothstep(0.035, 0.0, abs(f1));
  const halo = smoothstep(0.22, 0.0, abs(f1));
  const hair = smoothstep(0.018, 0.0, abs(f2)).mul(smoothstep(0.0, 0.3, mx_noise_float(q.mul(1.3).add(4.0))));
  const cloud = mx_fractal_noise_float(p.mul(2.6).add(3.3), 4, 2.0, 0.55).mul(0.5).add(0.5);
  const base = mix(color(0xf0e9e3), color(0xfcf9f6), cloud);
  const c1 = mix(base, color(0xdcd0ca), halo.mul(0.45));
  const c2 = mix(c1, color(0xa99894), vein.mul(0.7));
  m.colorNode = vec4(mix(c2, color(0xbcaaa6), hair.mul(0.5)), 1);
  m.roughnessNode = float(0.13).add(cloud.mul(0.08)).add(vein.mul(0.08));
  m.clearcoat = 0.5;
  m.clearcoatRoughness = 0.08;
  m.specularIntensity = 0.75;
  return m;
}

/** Soft daylight backdrop: plaster wall with a warm window spill from the upper left. */
export function createBackdropMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const p = positionWorld;
  const spill = smoothstep(1.6, 0.0, length(vec2(p.x.add(0.55), p.y.sub(0.95)).mul(vec2(0.8, 1.15))));
  const plaster = mx_fractal_noise_float(p.mul(7), 4, 2.0, 0.5).mul(0.025);
  const base = mix(color(0xe9c3bb), color(0xf9ece3), spill);
  m.colorNode = vec4(base.add(plaster), 1);
  m.roughness = 0.95;
  m.emissiveNode = mix(color(0xe8c0b8).mul(0.12), color(0xfff4ea).mul(0.42), spill);
  return m;
}

/**
 * Brass (linear F0 ≈ 0.91, 0.78, 0.42) with brushed hairlines kept above pixel scale, or — with
 * `gilt` — burnished gold leaf (F0 ≈ 1.0, 0.77, 0.34) for the porcelain rim.
 */
export function createBrassMaterial(gilt = false): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const p = positionWorld;
  const tarnish = mx_fractal_noise_float(p.mul(22), 3, 2.0, 0.5).mul(0.5).add(0.5);
  m.metalness = 1;
  if (gilt) {
    m.colorNode = vec4(mix(color(0xf4d58c), color(0xffe6a4), tarnish), 1);
    m.roughnessNode = float(0.12).add(tarnish.mul(0.06));
    return m;
  }
  // fine horizontal hairlines (high frequency across height, slow along the run)
  const brush = mx_noise_float(vec3(p.x.mul(14), p.y.mul(900), p.z.mul(14))).mul(0.5).add(0.5);
  m.colorNode = vec4(mix(color(0xe6cc94), color(0xf3dca8), brush.mul(0.6).add(tarnish.mul(0.4))), 1);
  m.roughnessNode = float(0.22).add(brush.mul(0.06)).add(tarnish.mul(0.05));
  m.clearcoat = 0.2;
  m.clearcoatRoughness = 0.25;
  return m;
}

/** Glossy cream glaze (ceramic tray top) with faint crazing. */
export function createGlazeMaterial(tint = 0xcfdcb4): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const p = positionWorld;
  // pooled glaze: slightly deeper colour where the glaze is thicker, faint crackle
  const pool = mx_fractal_noise_float(p.mul(9), 3, 2.0, 0.5).mul(0.5).add(0.5);
  const craze = smoothstep(0.018, 0.0, mx_worley_noise_float(p.mul(46)).sub(0.05).abs()).mul(0.035);
  const base = color(tint);
  m.colorNode = vec4(mix(base.mul(1.04), base.mul(0.9), pool).sub(craze), 1);
  m.roughness = 0.24;
  m.clearcoat = 1;
  m.clearcoatRoughness = 0.05;
  return m;
}

export function createFruitMaterial(hex: number, roughness: number): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial();
  const p = positionWorld;
  const v = mx_noise_float(p.mul(220)).mul(0.5).add(0.5);
  m.colorNode = vec4(color(hex).mul(float(0.85).add(v.mul(0.25))), 1);
  m.roughness = roughness;
  m.clearcoat = 0.6;
  m.clearcoatRoughness = 0.15;
  m.sheen = 0.4;
  m.sheenColor = new THREE.Color(0xffffff);
  return m;
}

export const globalTime = uniform(0);

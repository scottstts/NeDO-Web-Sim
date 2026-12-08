/**
 * Mécanique — TSL node materials. All surface detail is procedural and evaluated in the owning
 * part's local frame (or the soft body's rest pose), so it travels with the rigid body / deforming
 * skin. High-frequency detail fades with the pixel footprint so nothing shimmers at a distance.
 */

import * as THREE from 'three/webgpu';
import * as TSL from 'three/tsl';

// TSL's operator/swizzle typings differ per node kind and reject several valid graphs, so the node
// builders are used through one loose alias here; the graphs are verified by rendering them.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Node = any;
const {
  abs, attribute, clamp, color, float, fwidth, length, mix, mx_fractal_noise_float, mx_noise_float, mx_noise_vec3,
  mx_worley_noise_float, normalView, normalize, positionLocal, positionWorld, sin, smoothstep, uv, vec3, vec4,
} = TSL as unknown as Record<string, Node>;

/** 1 while a feature of spatial frequency `freq` (cycles/m) is resolved, fading to 0 below ~2 px/cycle. */
function resolved(p: Node, freq: number): Node {
  const footprint = length(fwidth(p)).mul(freq);
  return smoothstep(0.7, 0.25, footprint) as unknown as Node;
}

/** Directional brushing: long streaks along `axis` (0 = x, 1 = y, 2 = z) in the local frame. */
function brushed(axis: 0 | 1 | 2, fine = 1400, long = 14): { streak: Node; fade: Node } {
  const p = positionLocal as unknown as Node;
  const s: [number, number, number] = [fine, fine, fine];
  s[axis] = long;
  const streak = mx_noise_float(p.mul(vec3(...s))) as unknown as Node;
  return { streak, fade: resolved(p, fine * 0.5) };
}

/** Rest-pose height of the Grasp study's ball centre: the band winding is laid out around this point. */
export const BALL_CENTER_Y = 0.066;

export interface MaterialLibrary {
  readonly brass: THREE.Material;
  readonly brassPolished: THREE.Material;
  readonly graphite: THREE.Material;
  readonly alu: THREE.Material;
  readonly steel: THREE.Material;
  readonly rubber: THREE.Material;
  readonly porcelain: THREE.Material;
  readonly iron: THREE.Material;
  readonly limestone: THREE.Material;
  readonly backdrop: THREE.Material;
  readonly rubberBall: THREE.Material;
  readonly cushion: THREE.Material;
  readonly cord: THREE.Material;
  readonly silkVermilion: THREE.Material;
  readonly silkIvory: THREE.Material;
  dispose(): void;
}

function metal(opts: { hex: number; rough: number; roughVar: number; axis: 0 | 1 | 2; bump: number; mottle?: number; metalness?: number }): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const { streak, fade } = brushed(opts.axis);
  const p = positionLocal as unknown as Node;
  const cloud = mx_fractal_noise_float(p.mul(22), 3, 2.0, 0.5) as unknown as Node;
  const base = color(opts.hex);
  m.colorNode = vec4(base.mul(float(1).add(cloud.mul(opts.mottle ?? 0.04))), 1);
  m.metalness = opts.metalness ?? 1;
  m.roughnessNode = clamp(float(opts.rough).add(streak.mul(opts.roughVar).mul(fade)).add(cloud.mul(0.03)), 0.04, 1);
  const grain = mx_noise_vec3(p.mul(900)) as unknown as Node;
  m.normalNode = normalize(normalView.add(grain.mul(streak.mul(0.5).add(0.5)).mul(opts.bump).mul(fade)));
  return m;
}

function silk(hex: number, hemHex: number): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide });
  const st = uv();
  // charmeuse: long warp floats give a soft directional lustre; a woven selvedge runs down both edges
  const edge = abs(st.x.sub(0.5)).mul(2);
  const selvedge = smoothstep(0.86, 0.9, edge).mul(smoothstep(0.985, 0.95, edge));
  const hem = smoothstep(0.045, 0.03, st.y).add(smoothstep(0.075, 0.07, st.y).mul(smoothstep(0.055, 0.06, st.y)));
  const trim = clamp(selvedge.add(hem), 0, 1);
  const warp = sin(st.x.mul(900)).mul(0.5).add(0.5);
  const fade = smoothstep(0.7, 0.25, length(fwidth(st)).mul(450));
  const slub = mx_noise_float(vec3(st.x.mul(260), st.y.mul(9), 0));
  m.colorNode = vec4(mix(color(hex), color(hemHex), trim).mul(float(0.94).add(slub.mul(0.06))), 1);
  m.roughnessNode = clamp(mix(float(0.34), float(0.5), trim).add(warp.mul(0.12).mul(fade)), 0.05, 1);
  m.sheen = 1;
  m.sheenColor = new THREE.Color(hex).lerp(new THREE.Color(0xffffff), 0.55);
  m.sheenRoughness = 0.3;
  m.normalNode = normalize(normalView.add(vec3(warp.sub(0.5).mul(0.22).mul(fade), 0, 0)));
  m.shadowSide = THREE.DoubleSide;
  return m;
}

export function createMaterials(): MaterialLibrary {
  // ── metals ────────────────────────────────────────────────────────────────
  const brass = metal({ hex: 0xc39a4e, rough: 0.3, roughVar: 0.14, axis: 0, bump: 0.05 });
  const brassPolished = metal({ hex: 0xd0a85a, rough: 0.14, roughVar: 0.05, axis: 1, bump: 0.012 });
  // dyed anodised aluminium: a dark oxide layer over metal, so it keeps a little diffuse body
  const graphite = metal({ hex: 0x4b5058, rough: 0.44, roughVar: 0.08, axis: 0, bump: 0.06, mottle: 0.05, metalness: 0.82 });
  const alu = metal({ hex: 0xc2c5c9, rough: 0.36, roughVar: 0.12, axis: 0, bump: 0.05 });
  const steel = metal({ hex: 0xcfd2d6, rough: 0.16, roughVar: 0.08, axis: 1, bump: 0.02 });
  const iron = metal({ hex: 0x4a4744, rough: 0.5, roughVar: 0.14, axis: 2, bump: 0.1, mottle: 0.14, metalness: 0.85 });

  // ── moulded rubber jaw pads: fine diamond knurl ───────────────────────────
  const rubber = new THREE.MeshStandardNodeMaterial();
  {
    const p = positionLocal as unknown as Node;
    const f = 2 * Math.PI * 520; // 1.9 mm pitch
    const a = sin(p.y.add(p.z).mul(f));
    const b = sin(p.y.sub(p.z).mul(f));
    const fade = resolved(p, 520);
    rubber.colorNode = vec4(color(0x1b1c1d).mul(float(1).add(a.mul(b).mul(0.25).mul(fade))), 1);
    rubber.roughnessNode = float(0.78).add(a.mul(b).mul(0.1).mul(fade));
    rubber.metalness = 0;
    rubber.normalNode = normalize(normalView.add(vec3(0, a.mul(0.22), b.mul(0.22)).mul(fade)));
  }

  // ── glazed porcelain ──────────────────────────────────────────────────────
  const porcelain = new THREE.MeshPhysicalNodeMaterial();
  {
    const p = positionLocal as unknown as Node;
    const pool = mx_fractal_noise_float(p.mul(38), 3, 2.0, 0.5) as unknown as Node;
    porcelain.colorNode = vec4(mix(color(0xefe9dc), color(0xf7f3ea), pool.mul(0.5).add(0.5)), 1);
    porcelain.roughness = 0.3;
    porcelain.metalness = 0;
    porcelain.clearcoat = 1;
    porcelain.clearcoatRoughness = 0.06;
    porcelain.ior = 1.5;
  }

  // ── honed limestone bench ─────────────────────────────────────────────────
  const limestone = new THREE.MeshStandardNodeMaterial();
  {
    const p = positionWorld as unknown as Node;
    const bed = mx_fractal_noise_float(p.mul(vec3(1.3, 60, 1.3)), 4, 2.1, 0.5); // sedimentary bedding, read on the slab's edges
    const cloud = mx_fractal_noise_float(p.mul(vec3(9, 9, 16)), 5, 2.0, 0.6);
    const grain = mx_fractal_noise_float(p.mul(260), 2, 2.0, 0.5).mul(resolved(p, 260));
    const pores = smoothstep(0.07, 0.015, mx_worley_noise_float(p.mul(310))).mul(smoothstep(0.25, 0.6, mx_noise_float(p.mul(23)))).mul(resolved(p, 310));
    const fossil = smoothstep(0.12, 0.04, mx_worley_noise_float(p.mul(vec3(60, 60, 95)).add(9.3))).mul(smoothstep(0.1, 0.5, mx_noise_float(p.mul(6).add(4.2))));
    const tone = clamp(cloud.mul(0.32).add(bed.mul(0.3)).add(grain.mul(0.12)).add(0.5), 0, 1);
    const base = mix(color(0xa69a83), color(0xc1b59d), tone);
    limestone.colorNode = vec4(mix(mix(base, color(0xcfc5b1), fossil.mul(0.35)), color(0x7b715f), pores.mul(0.7)), 1);
    limestone.roughnessNode = clamp(float(0.58).add(cloud.mul(0.06)).add(pores.mul(0.25)), 0, 1);
    limestone.metalness = 0;
    limestone.normalNode = normalize(normalView.add(vec3(pores.mul(0.25), 0, pores.mul(-0.2))));
  }

  // ── painted plaster cyclorama: deep verdigris, slightly lifted behind the subject ──
  const backdrop = new THREE.MeshStandardNodeMaterial();
  {
    const p = positionWorld as unknown as Node;
    const trowel = mx_fractal_noise_float(p.mul(vec3(1.6, 1.1, 1.6)), 4, 2.0, 0.5) as unknown as Node;
    const lift = smoothstep(4.2, 0.0, length(vec3(p.x.mul(0.8), p.y.sub(0.9), float(0))));
    backdrop.colorNode = vec4(mix(color(0x050908), color(0x15302a), lift.mul(lift)).mul(float(1).add(trowel.mul(0.06))), 1);
    backdrop.roughness = 1;
    backdrop.metalness = 0;
  }

  // ── rubber-band ball: dozens of coloured bands wound over one another on great circles ──
  // Appearance only: the simulated body is a plain soft ball. Each band is a strip |dir·nᵢ| < wᵢ
  // around a pseudo-random axis nᵢ, evaluated on the rest-pose direction from the ball's centre so
  // the winding stays glued to the rubber as it squashes. Bands are composited in order, each
  // casting a soft contact shadow onto whatever lies beneath its edges.
  const rubberBall = new THREE.MeshPhysicalNodeMaterial();
  {
    const rp = attribute('restPos', 'vec3') as unknown as Node;
    const dir = normalize(rp.sub(vec3(0, BALL_CENTER_Y, 0)));
    const palette = [0xc8402a, 0xe0a52e, 0x2f8f83, 0x2f5fa8, 0xd9d2bd, 0x6aa84f, 0xd9702b, 0x8a4f9e, 0xb5303f, 0x3aa0c4];
    let seed = 20261208;
    const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    let col: Node = color(0x7a2a1c); // the tightly wound core glimpsed between bands
    let rough: Node = float(0.7);
    let lift: Node = float(0); // how many layers up the visible band sits (drives a little sheen)
    const BANDS = 44;
    for (let i = 0; i < BANDS; i++) {
      // uniform random axis on the sphere
      const z = rnd() * 2 - 1, phi = rnd() * Math.PI * 2, r = Math.sqrt(1 - z * z);
      const axis = vec3(r * Math.cos(phi), z, r * Math.sin(phi));
      const half = 0.034 + rnd() * 0.03; // 4–7 mm wide bands on a 57 mm ball
      const d = abs(dir.dot(axis));
      const aa = fwidth(d).mul(1.2).add(0.0015);
      const inside = smoothstep(float(half).add(aa), float(half).sub(aa), d);
      const shadow = smoothstep(half + 0.03, half, d).mul(float(1).sub(inside)); // just outside the band
      const t = clamp(d.div(half), 0, 1); // 0 on the band's centre line → 1 at its edge
      const rounded = float(1).sub(smoothstep(0.55, 1.0, t).mul(0.32)); // edges roll away from the light
      const hue = color(palette[Math.floor(rnd() * palette.length)]).mul(0.86 + rnd() * 0.22);
      col = mix(col.mul(float(1).sub(shadow.mul(0.42))), hue.mul(rounded), inside);
      rough = mix(rough, float(0.5 + rnd() * 0.16), inside);
      lift = mix(lift, float((i + 1) / BANDS), inside);
    }
    const grainFade = resolved(rp, 500);
    const grain = mx_noise_float(rp.mul(1000)).mul(grainFade);
    rubberBall.colorNode = vec4(col.mul(float(1).add(grain.mul(0.05))), 1);
    rubberBall.roughnessNode = clamp(rough.add(grain.mul(0.05)), 0.05, 1);
    rubberBall.metalness = 0;
    rubberBall.sheen = 0.3;
    rubberBall.sheenColor = new THREE.Color(0xfff1e6);
    rubberBall.sheenRoughness = 0.55;
    rubberBall.clearcoatNode = lift.mul(0.12);
    rubberBall.clearcoatRoughness = 0.45;
  }

  // ── cushion: dense wool felt over foam ────────────────────────────────────
  const cushion = new THREE.MeshPhysicalNodeMaterial();
  {
    const rp = attribute('restPos', 'vec3') as unknown as Node;
    const fibre = mx_fractal_noise_float(rp.mul(vec3(420, 420, 420)), 3, 2.0, 0.6) as unknown as Node;
    const nap = mx_fractal_noise_float(rp.mul(26), 3, 2.0, 0.5) as unknown as Node;
    const fade = resolved(rp, 300);
    cushion.colorNode = vec4(mix(color(0x1d4f55), color(0x2c6d72), clamp(nap.mul(0.5).add(0.5).add(fibre.mul(0.25).mul(fade)), 0, 1)), 1);
    cushion.roughness = 0.95;
    cushion.metalness = 0;
    cushion.sheen = 0.9;
    cushion.sheenColor = new THREE.Color(0x9fd6d2);
    cushion.sheenRoughness = 0.55;
    cushion.normalNode = normalize(normalView.add((mx_noise_vec3(rp.mul(520)) as unknown as Node).mul(0.16).mul(fade)));
  }

  // twisted piping cord sewn round the cushion
  const cord = new THREE.MeshPhysicalNodeMaterial();
  {
    const rp = attribute('restPos', 'vec3') as unknown as Node;
    const twist = sin(rp.x.add(rp.z).mul(1700).add(rp.y.mul(2600)));
    const fade = resolved(rp, 420);
    cord.colorNode = vec4(mix(color(0xc9a55e), color(0xe3c98a), twist.mul(0.5).add(0.5).mul(fade)), 1);
    cord.roughness = 0.72;
    cord.metalness = 0;
    cord.sheen = 0.6;
    cord.sheenColor = new THREE.Color(0xfff0c8);
    cord.sheenRoughness = 0.5;
  }

  const silkVermilion = silk(0xc23a22, 0xf1e6d2);
  const silkIvory = silk(0xefe6d4, 0xb8893a);

  const all = [brass, brassPolished, graphite, alu, steel, iron, rubber, porcelain, limestone, backdrop, rubberBall, cushion, cord, silkVermilion, silkIvory];
  return {
    brass, brassPolished, graphite, alu, steel, rubber, porcelain, iron, limestone, backdrop, rubberBall, cushion, cord, silkVermilion, silkIvory,
    dispose() {
      for (const m of all) m.dispose();
    },
  };
}

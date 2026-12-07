/**
 * Modelled props for the atelier: turned/swept/bevelled construction only (see shapes.ts).
 * Every assembly is built from shared datums so parts sit on, in, or around each other:
 * no floating parts, no bare primitives, no coplanar faces left visible.
 */

import * as THREE from 'three/webgpu';
import { fillet, hash, roundedRect, slab, sweep, turned, type P2 } from './shapes.ts';

export interface PropMaterials {
  readonly brass: THREE.Material;
  readonly brassWorn: THREE.Material;
  readonly walnut: THREE.Material;
  readonly ebony: THREE.Material;
  readonly enamel: THREE.Material;
  readonly cardboard: THREE.Material;
  readonly steel: THREE.Material;
}

type Track = <T extends { dispose(): void }>(x: T) => T;

export function shadowed<T extends THREE.Object3D>(o: T, cast = true, receive = true): T {
  o.traverse((c) => {
    c.castShadow = cast;
    c.receiveShadow = receive;
  });
  return o;
}

// ── Materials ──────────────────────────────────────────────────────────────

/** Tileable brass wear field: polish streaks (low roughness) + tarnish mottling (higher). */
function brassRoughnessMap(): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(S, S);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const streak = 0.5 + 0.5 * Math.sin((y / S) * Math.PI * 2 * 9 + Math.sin((x / S) * Math.PI * 2 * 2) * 1.5);
      const mottle = 0.5 + 0.25 * Math.sin((x / S) * Math.PI * 2 * 3 + 1.7) * Math.sin((y / S) * Math.PI * 2 * 4) + 0.25 * hash(Math.floor(x / 8) * 31 + Math.floor(y / 8));
      const r = 0.55 + 0.3 * mottle - 0.2 * streak; // multiplied by material.roughness
      const o = (y * S + x) * 4;
      const v = Math.round(Math.min(1, Math.max(0, r)) * 255);
      img.data[o] = v;
      img.data[o + 1] = v; // green channel drives roughness
      img.data[o + 2] = v;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.NoColorSpace;
  t.anisotropy = 8;
  return t;
}

export function createPropMaterials(track: Track, walnut: THREE.Material): PropMaterials {
  const rough = track(brassRoughnessMap());
  // Brass F0 ≈ (0.91, 0.78, 0.42) linear; roughness modulated by the wear field.
  const brassColor = new THREE.Color().setRGB(0.91, 0.76, 0.42);
  const brass = track(new THREE.MeshPhysicalMaterial({ color: brassColor, metalness: 1, roughness: 0.42, roughnessMap: rough }));
  const brassWorn = track(
    new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(0.72, 0.56, 0.3), metalness: 1, roughness: 0.62, roughnessMap: rough }),
  );
  const ebony = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(0.018, 0.014, 0.012), roughness: 0.35, clearcoat: 0.6, clearcoatRoughness: 0.25 }));
  const enamel = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(0.78, 0.72, 0.6), roughness: 0.28, clearcoat: 0.5, side: THREE.DoubleSide }));
  const cardboard = track(new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.32, 0.22, 0.13), roughness: 0.9 }));
  const steel = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(0.62, 0.62, 0.64), metalness: 1, roughness: 0.22 }));
  return { brass, brassWorn, walnut, ebony, enamel, cardboard, steel };
}

// ── Turntable, stand and dress-form hardware ───────────────────────────────

export interface RigDatums {
  readonly turntableTop: number;
  readonly turntableRadius: number;
  readonly footRadius: number;
  readonly footCenterY: number;
  readonly poleTop: number;
  readonly torsoBottom: number;
  readonly neckBottom: number;
  readonly neckTop: number;
  readonly neckRadius: number;
  readonly neckZ: number;
}

export function buildPlinth(m: PropMaterials, track: Track, d: RigDatums): THREE.Mesh {
  const r = d.turntableRadius;
  const g = track(turned([[0, 0], [r + 0.05, 0], [r + 0.05, 0.006], [r + 0.03, 0.014], [0, 0.014]], [0, 0.003, 0.004, 0.003], 128));
  return shadowed(new THREE.Mesh(g, m.ebony), false, true);
}

/** Everything that turns: walnut platter, brass bands, turned stand, base plate, collar, neck cap. */
export function buildTurntableRig(m: PropMaterials, track: Track, d: RigDatums, linen: THREE.Material): { group: THREE.Group } {
  const group = new THREE.Group();
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, pos?: [number, number, number]): THREE.Mesh => {
    const mesh = new THREE.Mesh(track(geo), mat);
    if (pos) mesh.position.set(...pos);
    group.add(mesh);
    return mesh;
  };
  const R = d.turntableRadius;
  const top = d.turntableTop;

  // Platter: chamfered underside, softened top arris, shallow groove holding a brass inlay ring.
  add(turned([[0, 0.014], [R - 0.012, 0.014], [R, 0.024], [R, top - 0.004], [R - 0.004, top], [0.312, top], [0.31, top - 0.003], [0.29, top - 0.003], [0.288, top], [0, top]], [0, 0.004, 0.003, 0.003, 0.003, 0.0006, 0.0006, 0.0006, 0.0006], 128), m.walnut);
  add(turned([[0.2905, top - 0.004], [0.3095, top - 0.004], [0.3095, top - 0.0012], [0.2905, top - 0.0012]], 0.0005, 128), m.brass);
  // Brass band wrapped round the platter edge (inner face buried 1 mm into the walnut).
  add(turned([[R - 0.001, 0.028], [R + 0.003, 0.029], [R + 0.004, 0.035], [R + 0.004, 0.047], [R + 0.003, 0.053], [R - 0.001, 0.054]], 0.0012, 160), m.brass);

  // Turned stand. The foot dome follows the 'stand-foot' sphere collider exactly.
  const foot: P2[] = [];
  for (let i = 0; i <= 10; i++) {
    const y = top + (i / 10) * (d.footCenterY + d.footRadius - 0.016 - top);
    foot.push([Math.sqrt(Math.max(0, d.footRadius ** 2 - (y - d.footCenterY) ** 2)) - 0.002, y]);
  }
  add(
    turned(
      [
        [0, top],
        ...foot,
        [0.034, 0.128],
        [0.038, 0.14],
        [0.026, 0.152],
        [0.019, 0.2],
        [0.0205, 0.4],
        [0.019, 0.6],
        [0.0215, 0.74],
        [0.026, 0.755],
        [0.02, 0.77],
        [0.02, d.poleTop],
        [0, d.poleTop],
      ],
      [0, ...foot.map(() => 0.002), 0.006, 0.005, 0.006, 0.012, 0.03, 0.03, 0.01, 0.003, 0.003, 0.001, 0],
      64,
    ),
    m.walnut,
  );
  // Height-adjust collar with a thumbscrew (brass), clamped round the pole.
  add(turned([[0.019, 0.4], [0.031, 0.4], [0.033, 0.405], [0.033, 0.437], [0.031, 0.442], [0.019, 0.442]], 0.0025, 48), m.brass);
  const screwStem = new THREE.CatmullRomCurve3([new THREE.Vector3(0.03, 0.421, 0), new THREE.Vector3(0.058, 0.421, 0)]);
  add(sweep(screwStem, () => 0.0035, 4, 12, 3), m.brass);
  const knob = add(turned([[0, -0.012], [0.008, -0.012], [0.014, -0.006], [0.014, 0.004], [0.006, 0.012], [0, 0.012]], 0.003, 24), m.brass, [0.066, 0.421, 0]);
  knob.rotation.z = Math.PI / 2;

  // Torso base: walnut oval plate + brass socket sleeve where the pole enters.
  const plate = add(turned([[0, 0], [0.064, 0], [0.07, 0.004], [0.07, 0.01], [0.066, 0.014], [0, 0.014]], 0.002, 64), m.walnut, [0, d.torsoBottom - 0.012, -0.012]);
  plate.scale.set(1.22, 1, 0.86);
  add(turned([[0.02, d.torsoBottom - 0.05], [0.029, d.torsoBottom - 0.05], [0.031, d.torsoBottom - 0.044], [0.027, d.torsoBottom - 0.012], [0.02, d.torsoBottom - 0.012]], 0.002, 48), m.brass);

  // Linen-covered neck (closed turned solid, base buried in the torso) and turned brass cap.
  const nb = d.neckBottom, nt = d.neckTop, nr = d.neckRadius;
  add(turned([[0, nb], [nr - 0.0035, nb], [nr - 0.0025, nt - 0.004], [nr - 0.0035, nt], [0, nt]], 0.002, 64), linen, [0, 0, d.neckZ]);
  add(
    turned(
      [[0, nt - 0.003], [nr + 0.004, nt - 0.003], [nr + 0.007, nt + 0.003], [nr + 0.007, nt + 0.011], [nr, nt + 0.017], [0.019, nt + 0.024], [0.011, nt + 0.033], [0.015, nt + 0.044], [0.011, nt + 0.056], [0.005, nt + 0.062], [0, nt + 0.064]],
      [0, 0.002, 0.002, 0.003, 0.006, 0.004, 0.003, 0.004, 0.003, 0.002, 0],
      64,
    ),
    m.brass,
    [0, 0, d.neckZ],
  );

  shadowed(group);
  return { group };
}

// ── Pharmacy floor lamp (practical) ────────────────────────────────────────

export interface FloorLamp {
  readonly group: THREE.Group;
  readonly bulb: THREE.MeshStandardMaterial;
  readonly light: THREE.SpotLight;
}

export function buildFloorLamp(m: PropMaterials, track: Track): FloorLamp {
  const g = new THREE.Group();
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, parent: THREE.Object3D = g): THREE.Mesh => {
    const mesh = new THREE.Mesh(track(geo), mat);
    parent.add(mesh);
    return mesh;
  };
  // Weighted base: stepped dome with a rolled edge; felt-free, rests on the floor at y = 0.
  add(turned([[0, 0], [0.148, 0], [0.152, 0.005], [0.15, 0.013], [0.128, 0.02], [0.07, 0.036], [0.03, 0.046], [0.016, 0.052], [0.016, 0.07], [0, 0.07]], [0, 0.002, 0.003, 0.004, 0.02, 0.02, 0.008, 0.004, 0], 96), m.brass);
  // Pole with a mid adjustment collar and top knuckle housing.
  const poleTop = 1.36;
  add(turned([[0, 0.05], [0.0085, 0.05], [0.0085, poleTop], [0, poleTop]], 0, 24), m.brass);
  add(turned([[0.0085, 0.7], [0.0135, 0.702], [0.0145, 0.71], [0.0145, 0.738], [0.0135, 0.746], [0.0085, 0.748]], 0.002, 32), m.brassWorn);
  add(turned([[0, poleTop - 0.03], [0.0125, poleTop - 0.03], [0.0135, poleTop - 0.012], [0.0165, poleTop], [0.0165, poleTop + 0.012], [0.0125, poleTop + 0.026], [0, poleTop + 0.028]], 0.003, 32), m.brassWorn);
  // Knuckle disc (horizontal hinge) + swing arm sweeping out and slightly down.
  const knuckle = add(turned([[0, -0.012], [0.014, -0.012], [0.016, -0.008], [0.016, 0.008], [0.014, 0.012], [0, 0.012]], 0.003, 32), m.brass);
  knuckle.rotation.x = Math.PI / 2;
  knuckle.position.set(0, poleTop + 0.04, 0);
  const armStart = new THREE.Vector3(0, poleTop + 0.04, 0);
  const armEnd = new THREE.Vector3(0.36, poleTop + 0.005, 0);
  const arm = new THREE.CatmullRomCurve3([armStart, new THREE.Vector3(0.12, poleTop + 0.06, 0), new THREE.Vector3(0.27, poleTop + 0.04, 0), armEnd]);
  add(sweep(arm, (t) => 0.0062 - 0.0015 * t, 48, 14, 3), m.brass);

  // Shade on a pivot at the arm end: double-walled bell (brass outside, cream enamel inside),
  // rolled bead at the rim, socket and a visible bulb.
  const head = new THREE.Group();
  head.position.copy(armEnd);
  head.rotation.z = 0.55; // aim down and outward
  g.add(head);
  add(turned([[0, 0.014], [0.012, 0.014], [0.014, 0.006], [0.014, -0.004], [0, -0.004]], 0.003, 24), m.brass, head);
  const outer: P2[] = [[0.028, 0], [0.034, -0.03], [0.05, -0.075], [0.08, -0.12], [0.112, -0.156], [0.12, -0.165]];
  const inner: P2[] = outer.slice().reverse().map(([r, y]) => [r - 0.0022, y + 0.0015] as P2);
  // One closed profile: outer skin → rolled rim bead → inner skin, so the rim shows thickness.
  const bead: P2[] = [[0.1232, -0.1675], [0.1205, -0.17], [0.1175, -0.1665]];
  const shellProfile: P2[] = [[0.0, 0.0], ...outer, ...bead, ...inner, [0.0, -0.0015]];
  add(turned(shellProfile, 0.0012, 96, 3), m.brass, head);
  // Enamel lining: open surface of revolution 0.4 mm inside the inner skin (double-sided).
  add(turned([[0.0, -0.004], ...inner.slice().reverse().map(([r, y]) => [r - 0.0004, y - 0.0025] as P2)], 0.001, 96, 2), m.enamel, head);
  add(turned([[0, -0.002], [0.016, -0.002], [0.017, -0.01], [0.016, -0.04], [0.012, -0.045], [0, -0.045]], 0.002, 24), m.ebony, head);
  const bulbMat = track(new THREE.MeshStandardMaterial({ color: new THREE.Color(0, 0, 0), emissive: new THREE.Color('#ffc58f'), emissiveIntensity: 9 }));
  const bulbPts: P2[] = [[0, -0.045], [0.011, -0.046], [0.012, -0.056], [0.024, -0.075], [0.027, -0.092], [0.02, -0.108], [0, -0.113]];
  const bulb = add(turned(bulbPts, 0.004, 32), bulbMat, head);
  bulb.castShadow = false;
  // Practical light: real inverse-square spot from the bulb along the shade axis.
  const light = new THREE.SpotLight('#ffc58f', 7, 5, 0.75, 0.6, 2);
  light.position.set(0, -0.08, 0);
  light.target.position.set(0, -1, 0);
  head.add(light, light.target);
  light.castShadow = true;
  light.shadow.mapSize.set(512, 512);
  light.shadow.camera.near = 0.05;
  light.shadow.camera.far = 3;
  light.shadow.bias = 0;
  light.shadow.normalBias = 0.01;
  light.shadow.radius = 4;
  shadowed(g);
  bulb.castShadow = false;
  return { group: g, bulb: bulbMat, light };
}

// ── Bolts of cloth (spiral-wound rolls on cardboard cores) ─────────────────

function spiralRollGeometry(rCore: number, wraps: number, pitch: number, length: number): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  const perWrap = 56;
  const n = wraps * perWrap;
  const thick = pitch * 0.78;
  const outerPts: THREE.Vector2[] = [];
  const innerPts: THREE.Vector2[] = [];
  for (let i = 0; i <= n; i++) {
    const a = (i / perWrap) * Math.PI * 2;
    const r = rCore + (pitch * i) / perWrap;
    innerPts.push(new THREE.Vector2(Math.cos(a) * r, Math.sin(a) * r));
    outerPts.push(new THREE.Vector2(Math.cos(a) * (r + thick), Math.sin(a) * (r + thick)));
  }
  shape.setFromPoints([...outerPts, ...innerPts.reverse()]);
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: length,
    bevelEnabled: true,
    bevelThickness: 0.0012,
    bevelSize: 0.0006,
    bevelSegments: 2,
    curveSegments: 1,
  });
  g.translate(0, 0, -length / 2);
  g.computeVertexNormals();
  return g;
}

export function buildFabricBolts(m: PropMaterials, track: Track, prints: readonly { map: THREE.Texture | null; color: THREE.Color; repeat: number }[]): THREE.Group {
  const g = new THREE.Group();
  const defs = [
    { wraps: 10, pitch: 0.0044, len: 1.0 },
    { wraps: 9, pitch: 0.0048, len: 0.96 },
    { wraps: 9, pitch: 0.0042, len: 0.92 },
  ];
  const rCore = 0.021;
  const outerR = defs.map((d) => rCore + d.wraps * d.pitch + d.pitch);
  // Two rolls side by side on the floor, the third nested on top (centres from tangency).
  const y0 = outerR[0];
  const y1 = outerR[1];
  const sep = outerR[0] + outerR[1];
  const half = sep / 2;
  const rT = outerR[2];
  const topY = Math.max(y0, y1) + Math.sqrt((Math.min(outerR[0], outerR[1]) + rT) ** 2 - half ** 2);
  const placements: [number, number, number][] = [
    [0, y0, -half],
    [0, y1, half],
    [0.04, topY, 0],
  ];
  defs.forEach((d, i) => {
    const p = prints[i];
    const map = p.map ? track(p.map.clone()) : null;
    if (map) {
      map.repeat.set(p.repeat, p.repeat);
      map.needsUpdate = true;
    }
    const side = track(new THREE.MeshPhysicalMaterial({ color: p.color, map, roughness: 0.78, sheen: 0.6, sheenColor: new THREE.Color('#fff1dc'), sheenRoughness: 0.55 }));
    const ends = track(new THREE.MeshPhysicalMaterial({ color: p.color.clone().multiplyScalar(0.75), roughness: 0.9, sheen: 0.4, sheenColor: new THREE.Color('#ffffff') }));
    const roll = new THREE.Mesh(track(spiralRollGeometry(rCore + 0.0015, d.wraps, d.pitch, d.len)), [ends, side]);
    const core = new THREE.Mesh(
      track(turned([[0.0165, -d.len / 2 - 0.018], [rCore, -d.len / 2 - 0.018], [rCore, d.len / 2 + 0.018], [0.0165, d.len / 2 + 0.018]], 0.0012, 32)),
      m.cardboard,
    );
    core.rotation.x = Math.PI / 2;
    const bolt = new THREE.Group();
    bolt.add(roll, core);
    bolt.rotation.y = Math.PI / 2; // lie along world X
    bolt.rotation.order = 'YXZ';
    bolt.position.set(...placements[i]);
    bolt.rotateZ(hash(i + 3) * Math.PI * 2); // spin each roll so the cloth tails differ
    g.add(bolt);
  });
  return shadowed(g);
}

// ── Pedestal side table with sewing notions ────────────────────────────────

export function buildSideTable(m: PropMaterials, track: Track): THREE.Group {
  const g = new THREE.Group();
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, pos?: [number, number, number]): THREE.Mesh => {
    const mesh = new THREE.Mesh(track(geo), mat);
    if (pos) mesh.position.set(...pos);
    g.add(mesh);
    return mesh;
  };
  const topY = 0.585;
  // Top: thumbnail-moulded edge, 28 mm thick, with an underside boss over the column.
  add(
    turned(
      [[0, topY - 0.05], [0.05, topY - 0.05], [0.06, topY - 0.036], [0.19, topY - 0.03], [0.205, topY - 0.022], [0.212, topY - 0.012], [0.21, topY - 0.003], [0.204, topY], [0, topY]],
      [0, 0.004, 0.01, 0.004, 0.005, 0.005, 0.004, 0.002, 0],
      96,
    ),
    m.walnut,
  );
  // Turned vase column with collars.
  const colTop = topY - 0.05;
  add(
    turned(
      [[0, 0.1], [0.04, 0.1], [0.046, 0.118], [0.03, 0.14], [0.034, 0.2], [0.042, 0.27], [0.03, 0.36], [0.022, 0.43], [0.03, 0.455], [0.022, 0.475], [0.026, colTop - 0.01], [0.038, colTop], [0, colTop]],
      [0, 0.006, 0.006, 0.01, 0.03, 0.03, 0.03, 0.01, 0.005, 0.005, 0.004, 0],
      48,
    ),
    m.walnut,
  );
  // Three tapered cabriole legs swept from inside the column base to brass-capped pad feet.
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI * 2 + 0.3;
    const dir = new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
    const pt = (r: number, y: number) => dir.clone().multiplyScalar(r).setY(y);
    const leg = new THREE.CatmullRomCurve3([pt(0.0, 0.17), pt(0.05, 0.155), pt(0.11, 0.1), pt(0.16, 0.05), pt(0.19, 0.03)]);
    add(sweep(leg, (t) => 0.016 - 0.008 * t, 40, 14, 3), m.walnut);
    const foot = add(turned([[0, 0], [0.013, 0], [0.0145, 0.004], [0.012, 0.012], [0.008, 0.02], [0, 0.021]], 0.002, 24), m.brass);
    foot.position.copy(pt(0.19, 0));
  }

  // Thread spools: turned beech flanges with filleted rims, wound thread with groove relief.
  const grooves = threadNormalMap(track);
  const spoolColors = ['#8c1d2b', '#d9a441', '#1f3a5f', '#e8e0cf', '#2f6b52'];
  const beech = track(new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.55, 0.38, 0.2), roughness: 0.6 }));
  spoolColors.forEach((col, k) => {
    const sp = new THREE.Group();
    sp.add(new THREE.Mesh(track(turned([[0.004, 0], [0.019, 0], [0.0205, 0.003], [0.0195, 0.0055], [0.012, 0.0065], [0.012, 0.0395], [0.0195, 0.0405], [0.0205, 0.043], [0.019, 0.046], [0.004, 0.046]], [0, 0.0008, 0.001, 0.0012, 0.001, 0.001, 0.0012, 0.001, 0.0008, 0], 32)), beech));
    const threadMat = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color(col), roughness: 0.55, normalMap: grooves, normalScale: new THREE.Vector2(0.8, 0.8), sheen: 1, sheenColor: new THREE.Color('#ffffff'), sheenRoughness: 0.35 }));
    sp.add(new THREE.Mesh(track(turned([[0.0119, 0.0066], [0.0168, 0.0075], [0.0172, 0.023], [0.0168, 0.0385], [0.0119, 0.0394]], 0.0015, 40)), threadMat));
    const ang = k * 1.25;
    sp.position.set(-0.11 + Math.cos(ang) * 0.025 + k * 0.035, topY, 0.06 - (k % 2) * 0.05);
    if (k === 4) {
      sp.rotation.z = Math.PI / 2; // one spool lying on its side
      sp.position.set(-0.02, topY + 0.0205, 0.115);
      sp.rotation.y = 0.7;
    }
    g.add(sp);
  });

  // Tomato pincushion: lobed turned body in a brass cup, glass-headed pins.
  const cushionGeo = track(turned([[0, 0.012], [0.036, 0.014], [0.048, 0.03], [0.046, 0.05], [0.03, 0.064], [0, 0.067]], 0.012, 64, 6));
  const pos = cushionGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    const lobe = 1 - 0.07 * Math.pow(Math.abs(Math.cos(4 * ang)), 6);
    pos.setX(i, x * lobe);
    pos.setZ(i, z * lobe);
  }
  cushionGeo.computeVertexNormals();
  const velvet = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#8f1f24'), roughness: 0.85, sheen: 1, sheenColor: new THREE.Color('#ff8a7a'), sheenRoughness: 0.5 }));
  const cushion = new THREE.Group();
  cushion.add(new THREE.Mesh(cushionGeo, velvet));
  cushion.add(new THREE.Mesh(track(turned([[0, 0], [0.03, 0], [0.034, 0.004], [0.04, 0.02], [0.037, 0.022], [0, 0.022]], 0.002, 48)), m.brass));
  const glassHead = track(new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#e8e0cf'), roughness: 0.1, clearcoat: 1 }));
  const pinGeo = track(sweep(new THREE.LineCurve3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0.03, 0)), () => 0.0004, 2, 6, 2));
  const headGeo = track(turned([[0, -0.003], [0.0028, -0.0022], [0.0032, 0], [0.0028, 0.0022], [0, 0.003]], 0.001, 12));
  for (let k = 0; k < 11; k++) {
    const ang = k * 2.39996;
    const tilt = 0.5 + 0.35 * hash(k);
    const pin = new THREE.Group();
    pin.add(new THREE.Mesh(pinGeo, m.steel));
    const h = new THREE.Mesh(headGeo, k % 3 === 0 ? m.brass : glassHead);
    h.position.y = 0.031;
    pin.add(h);
    pin.position.set(Math.cos(ang) * 0.022, 0.05, Math.sin(ang) * 0.022);
    pin.rotation.set(Math.sin(ang) * tilt, 0, -Math.cos(ang) * tilt);
    cushion.add(pin);
  }
  cushion.position.set(0.09, topY, -0.07);
  g.add(cushion);

  // Tailor's shears lying open on the top: bevelled blades + ring handles with real holes.
  g.add(buildShears(m, track, topY));
  return shadowed(g);
}

function threadNormalMap(track: Track): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 4;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(4, 64);
  for (let y = 0; y < 64; y++) {
    const s = Math.sin((y / 64) * Math.PI * 2 * 16);
    for (let x = 0; x < 4; x++) {
      const o = (y * 4 + x) * 4;
      img.data[o] = 128;
      img.data[o + 1] = 128 + s * 90;
      img.data[o + 2] = 230;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = track(new THREE.CanvasTexture(c));
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.NoColorSpace;
  t.repeat.set(1, 3);
  return t;
}

function buildShears(m: PropMaterials, track: Track, topY: number): THREE.Group {
  const g = new THREE.Group();
  const blade = new THREE.Shape();
  blade.moveTo(0, 0.006);
  blade.quadraticCurveTo(0.09, 0.008, 0.17, 0.0015);
  blade.lineTo(0.171, 0);
  blade.quadraticCurveTo(0.09, -0.002, 0, -0.006);
  blade.lineTo(0, 0.006);
  const handle = new THREE.Shape();
  handle.absellipse(-0.045, -0.004, 0.026, 0.017, 0, Math.PI * 2, false, 0);
  const hole = new THREE.Path();
  hole.absellipse(-0.045, -0.004, 0.018, 0.0105, 0, Math.PI * 2, true, 0);
  handle.holes.push(hole);
  const neck = roundedRect(0.03, 0.011, 0.004);
  const bladeGeo = track(slab(blade, 0.0026, 0.0006, 24));
  const handleGeo = track(slab(handle, 0.005, 0.0012, 32));
  const neckGeo = track(slab(neck, 0.0042, 0.001, 8));
  for (const s of [-1, 1]) {
    const half = new THREE.Group();
    const b = new THREE.Mesh(bladeGeo, m.steel);
    const h = new THREE.Mesh(handleGeo, m.ebony);
    const n = new THREE.Mesh(neckGeo, m.ebony);
    n.position.set(-0.014, 0, 0);
    half.add(b, h, n);
    half.rotation.z = s * 0.16; // scissors slightly open
    half.position.z = s * 0.0016;
    g.add(half);
  }
  const screw = new THREE.Mesh(track(turned([[0, -0.0045], [0.0042, -0.0045], [0.0048, -0.0035], [0.0048, 0.0035], [0.0042, 0.0045], [0, 0.0045]], 0.0008, 24)), m.brass);
  screw.rotation.x = Math.PI / 2;
  g.add(screw);
  // Lay flat: shear plane horizontal, resting on the table top.
  g.rotation.x = -Math.PI / 2;
  g.rotation.z = 0.9;
  g.position.set(-0.04, topY + 0.0045, -0.09);
  return g;
}

export { fillet };

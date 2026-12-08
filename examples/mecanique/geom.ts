/**
 * Mécanique — modelling helpers (threejs-procedural-geometry craft rules).
 *
 * Every visible manufactured part is built from an owned operation — filleted block, revolved
 * profile, bevelled profile extrusion or swept tube — and compiled with smooth-by-angle normals so
 * chamfers stay crisp while curved runs stay smooth. Parts are collected per material slot in an
 * `Assembly` and merged into one draw mesh per slot.
 *
 * Units are metres, Y is up, and every builder authors directly in the owning rigid body's local frame.
 */

import * as THREE from 'three/webgpu';
import { mergeGeometries, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

export type V3 = [number, number, number];

const DEG = Math.PI / 180;

/** Strips everything but position/normal and un-indexes, so heterogeneous parts merge cleanly. */
function normalise(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const out = g.index ? g.toNonIndexed() : g;
  if (out !== g) g.dispose();
  for (const name of Object.keys(out.attributes)) {
    if (name !== 'position' && name !== 'normal') out.deleteAttribute(name);
  }
  out.clearGroups();
  return out;
}

/** Smooth-by-angle normals: faces meeting at more than `creaseDeg` keep a hard edge. */
export function creased(g: THREE.BufferGeometry, creaseDeg = 32): THREE.BufferGeometry {
  const out = toCreasedNormals(g, creaseDeg * DEG);
  if (out !== g) g.dispose();
  return normalise(out);
}

/**
 * Filleted block: half extents (hx, hy, hz) measured to the flat faces, edge radius `r`.
 * Faces, edge fillets and corner patches are one continuous surface with analytic normals.
 * `faceSeg` subdivides the flat regions (needed for skins that deform).
 */
export function roundedBox(hx: number, hy: number, hz: number, r: number, cornerSeg = 4, faceSeg = 1): THREE.BufferGeometry {
  const h = [hx, hy, hz];
  r = Math.min(r, hx, hy, hz);
  const axisCoords = (half: number): number[] => {
    const inner = half - r;
    const c: number[] = [];
    // tan-spaced so the fillet is sampled at uniform angles (0..45° on this face)
    for (let i = cornerSeg; i >= 1; i--) c.push(-inner - r * Math.tan(((i / cornerSeg) * Math.PI) / 4));
    if (inner > 1e-9) {
      for (let i = 0; i <= faceSeg; i++) c.push(-inner + (2 * inner * i) / faceSeg);
    } else c.push(0);
    for (let i = 1; i <= cornerSeg; i++) c.push(inner + r * Math.tan(((i / cornerSeg) * Math.PI) / 4));
    return c;
  };
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const q = [0, 0, 0];
  for (let axis = 0; axis < 3; axis++) {
    const u = (axis + 1) % 3;
    const v = (axis + 2) % 3;
    const cu = axisCoords(h[u]);
    const cv = axisCoords(h[v]);
    for (const sign of [-1, 1]) {
      const base = pos.length / 3;
      for (let j = 0; j < cv.length; j++) {
        for (let i = 0; i < cu.length; i++) {
          q[axis] = sign * h[axis];
          q[u] = cu[i];
          q[v] = cv[j];
          let nx = 0, ny = 0, nz = 0;
          const inner = [0, 0, 0];
          for (let k = 0; k < 3; k++) inner[k] = Math.min(h[k] - r, Math.max(-(h[k] - r), q[k]));
          nx = q[0] - inner[0]; ny = q[1] - inner[1]; nz = q[2] - inner[2];
          const len = Math.hypot(nx, ny, nz) || 1;
          nx /= len; ny /= len; nz /= len;
          pos.push(inner[0] + nx * r, inner[1] + ny * r, inner[2] + nz * r);
          nrm.push(nx, ny, nz);
        }
      }
      for (let j = 0; j < cv.length - 1; j++) {
        for (let i = 0; i < cu.length - 1; i++) {
          const a = base + j * cu.length + i, b = a + 1, c = a + cu.length, d = c + 1;
          if (sign > 0) idx.push(a, b, d, a, d, c);
          else idx.push(a, d, b, a, c, d);
        }
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  g.setIndex(idx);
  return g;
}

/** Non-indexed, merge-ready filleted block. */
export function block(hx: number, hy: number, hz: number, r: number, cornerSeg = 4): THREE.BufferGeometry {
  return normalise(roundedBox(hx, hy, hz, r, cornerSeg));
}

/**
 * Revolves an (radius, y) profile about +Y. Profile corners sharper than `creaseDeg` stay crisp.
 * The profile is re-oriented if needed so the surface always faces away from the solid it bounds
 * (open profiles are closed through the axis for that test).
 */
export function revolve(profile: readonly (readonly [number, number])[], segments = 48, creaseDeg = 32): THREE.BufferGeometry {
  const pts = profile.map(([r, y]) => new THREE.Vector2(Math.max(0, r), y));
  const loop = pts.slice();
  const first = pts[0], last = pts[pts.length - 1];
  if (first.distanceTo(last) > 1e-7) loop.push(new THREE.Vector2(0, last.y), new THREE.Vector2(0, first.y));
  let area = 0;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length];
    area += a.x * b.y - b.x * a.y;
  }
  if (area < 0) pts.reverse();
  return creased(new THREE.LatheGeometry(pts, segments), creaseDeg);
}

/** Appends a quarter-round between two profile directions (used for turned fillets and chamfers). */
export function arcPts(cr: number, cy: number, rad: number, a0: number, a1: number, n = 6): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const a = a0 + ((a1 - a0) * i) / n;
    out.push([cr + Math.cos(a) * rad, cy + Math.sin(a) * rad]);
  }
  return out;
}

/** Turned cylinder along +Y with chamfered rims (radius `r`, half-length `h`, chamfer `c`). */
export function turned(r: number, h: number, c = 0.0008, segments = 32): THREE.BufferGeometry {
  return revolve([[0, -h], [r - c, -h], [r, -h + c], [r, h - c], [r - c, h], [0, h]], segments, 25);
}

/** Bevelled extrusion of a closed 2D outline in the XY plane, centred on Z (total depth `depth`). */
export function extrude(shape: THREE.Shape, depth: number, bevel = 0.0012, curveSegments = 14): THREE.BufferGeometry {
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(1e-5, depth - 2 * bevel),
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelOffset: -bevel,
    bevelSegments: 2,
    curveSegments,
  });
  g.translate(0, 0, -(depth - 2 * bevel) / 2);
  return creased(g, 30);
}

/** Rounded-rectangle outline (half extents, corner radius) for `extrude`. */
export function roundRectShape(hx: number, hy: number, r: number): THREE.Shape {
  const s = new THREE.Shape();
  r = Math.min(r, hx, hy);
  s.moveTo(-hx + r, -hy);
  s.lineTo(hx - r, -hy);
  s.absarc(hx - r, -hy + r, r, -Math.PI / 2, 0, false);
  s.lineTo(hx, hy - r);
  s.absarc(hx - r, hy - r, r, 0, Math.PI / 2, false);
  s.lineTo(-hx + r, hy);
  s.absarc(-hx + r, hy - r, r, Math.PI / 2, Math.PI, false);
  s.lineTo(-hx, -hy + r);
  s.absarc(-hx + r, -hy + r, r, Math.PI, Math.PI * 1.5, false);
  return s;
}

/** Round tube along a polyline / curve. */
export function tube(points: readonly V3[], radius: number, radial = 14, closed = false): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)), closed, 'centripetal');
  return normalise(new THREE.TubeGeometry(curve, Math.max(8, points.length * 6), radius, radial, closed));
}

/** UV sphere (genuinely spherical parts: ball studs, finials). */
export function ball(radius: number, w = 28, h = 18): THREE.BufferGeometry {
  return normalise(new THREE.SphereGeometry(radius, w, h));
}

/** Socket-head cap screw, head up (+Y), seated on y = 0. */
export function capScrew(headR = 0.0038, headH = 0.004): THREE.BufferGeometry {
  const c = headR * 0.14;
  return revolve(
    [
      [headR, 0],
      [headR, headH - c],
      [headR - c, headH],
      [headR * 0.56, headH],
      [headR * 0.5, headH * 0.42],
      [0, headH * 0.42], // bottom of the hex recess
    ],
    20,
    28,
  );
}

const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _e = new THREE.Euler();
const _s = new THREE.Vector3(1, 1, 1);
const _p = new THREE.Vector3();

/** Rotation (XYZ Euler, radians) that takes +Y to the given unit axis — for turned parts. */
export function yTo(axis: V3): THREE.Quaternion {
  return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...axis).normalize());
}

export interface Placement {
  at?: V3;
  /** XYZ Euler angles in radians, or a quaternion. */
  rot?: V3 | THREE.Quaternion;
  scale?: V3;
}

/**
 * Collects named parts per material slot and compiles one merged mesh per slot.
 * `add` takes ownership of the geometry it is given.
 */
export class Assembly {
  private readonly slots = new Map<string, THREE.BufferGeometry[]>();
  private readonly frame = new THREE.Matrix4();
  private readonly frameStack: THREE.Matrix4[] = [];

  /** Pushes a local frame applied to every subsequent `add` (for mirrored / repeated sub-assemblies). */
  push(p: Placement): this {
    this.frameStack.push(this.frame.clone());
    this.frame.multiply(Assembly.matrix(p));
    return this;
  }
  pop(): this {
    const m = this.frameStack.pop();
    if (m) this.frame.copy(m);
    return this;
  }

  static matrix(p: Placement): THREE.Matrix4 {
    if (p.rot instanceof THREE.Quaternion) _q.copy(p.rot);
    else if (p.rot) _q.setFromEuler(_e.set(p.rot[0], p.rot[1], p.rot[2]));
    else _q.identity();
    if (p.at) _p.set(...p.at); else _p.set(0, 0, 0);
    if (p.scale) _s.set(...p.scale); else _s.set(1, 1, 1);
    return new THREE.Matrix4().compose(_p, _q, _s);
  }

  add(slot: string, geometry: THREE.BufferGeometry, p: Placement = {}): this {
    const g = normalise(geometry);
    _m.copy(this.frame).multiply(Assembly.matrix(p));
    g.applyMatrix4(_m);
    if (_m.determinant() < 0) {
      // mirrored placement: restore outward winding
      const a = g.getAttribute('position').array as Float32Array;
      const n = g.getAttribute('normal').array as Float32Array;
      for (let i = 0; i < a.length; i += 9) {
        for (let k = 0; k < 3; k++) {
          let t = a[i + 3 + k]; a[i + 3 + k] = a[i + 6 + k]; a[i + 6 + k] = t;
          t = n[i + 3 + k]; n[i + 3 + k] = n[i + 6 + k]; n[i + 6 + k] = t;
        }
      }
    }
    let list = this.slots.get(slot);
    if (!list) this.slots.set(slot, (list = []));
    list.push(g);
    return this;
  }

  /** One merged mesh per material slot. Geometry is owned by the returned group (see `disposeGroup`). */
  build(materials: Record<string, THREE.Material>, name: string, shadows: { cast?: boolean; receive?: boolean } = {}): THREE.Group {
    const group = new THREE.Group();
    group.name = name;
    for (const [slot, list] of this.slots) {
      const material = materials[slot];
      if (!material) throw new Error(`Assembly "${name}": no material for slot "${slot}"`);
      const merged = mergeGeometries(list, false);
      for (const g of list) g.dispose();
      if (!merged) throw new Error(`Assembly "${name}": could not merge slot "${slot}"`);
      merged.computeBoundingSphere();
      const mesh = new THREE.Mesh(merged, material);
      mesh.name = `${name}:${slot}`;
      mesh.castShadow = shadows.cast ?? true;
      mesh.receiveShadow = shadows.receive ?? true;
      group.add(mesh);
    }
    this.slots.clear();
    return group;
  }
}

/** Disposes every geometry under `root` (materials are shared and owned by the material library). */
export function disposeGroup(root: THREE.Object3D): void {
  root.traverse((o) => {
    if (o instanceof THREE.Mesh) (o.geometry as THREE.BufferGeometry).dispose();
  });
  root.removeFromParent();
}

/** Triangle count under `root` (for the debug hook). */
export function triangleCount(root: THREE.Object3D): number {
  let n = 0;
  root.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      const g = o.geometry as THREE.BufferGeometry;
      n += (g.index ? g.index.count : g.getAttribute('position').count) / 3;
    }
  });
  return n;
}

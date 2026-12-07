/**
 * Small polygon-first modelling kit for the atelier props (metres, +Y up).
 *
 * - `fillet` rounds every interior corner of a 2D profile with a true circular arc, so lathed
 *   parts get scale-appropriate bevels instead of razor edges.
 * - `turned` revolves a filleted (radius, height) profile into a closed solid of revolution.
 * - `sweep` lofts a circular section with a varying radius along any curve, with rounded
 *   (hemispherical) end caps so swept rods/legs never show open tube ends.
 * - `slab` extrudes a 2D outline with a rounded bevel (rounded plates, jaws, blades).
 */

import * as THREE from 'three/webgpu';

export type P2 = readonly [number, number];

/**
 * Replace each interior vertex of an open polyline with a circular fillet of `radius`
 * (clamped to 45 % of the adjacent edge lengths so neighbouring fillets never overlap).
 */
export function fillet(points: readonly P2[], radius: number | readonly number[], segments = 6): P2[] {
  const out: P2[] = [points[0]];
  for (let i = 1; i < points.length - 1; i++) {
    const r0 = typeof radius === 'number' ? radius : radius[i] ?? 0;
    const [px, py] = points[i - 1];
    const [cx, cy] = points[i];
    const [nx, ny] = points[i + 1];
    const ax = px - cx, ay = py - cy;
    const bx = nx - cx, by = ny - cy;
    const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by);
    if (r0 <= 0 || la < 1e-9 || lb < 1e-9) {
      out.push(points[i]);
      continue;
    }
    const ux = ax / la, uy = ay / la, vx = bx / lb, vy = by / lb;
    const cosT = Math.max(-1, Math.min(1, ux * vx + uy * vy));
    const theta = Math.acos(cosT); // interior angle
    if (theta > Math.PI - 1e-3) {
      out.push(points[i]);
      continue;
    }
    const tanHalf = Math.tan(theta / 2);
    let t = r0 / tanHalf; // distance from corner to tangent points
    t = Math.min(t, la * 0.45, lb * 0.45);
    const r = t * tanHalf;
    const t0x = cx + ux * t, t0y = cy + uy * t;
    const t1x = cx + vx * t, t1y = cy + vy * t;
    // Arc centre lies along the bisector.
    const bxn = ux + vx, byn = uy + vy;
    const bl = Math.hypot(bxn, byn);
    const d = r / Math.sin(theta / 2);
    const ox = cx + (bxn / bl) * d, oy = cy + (byn / bl) * d;
    const a0 = Math.atan2(t0y - oy, t0x - ox);
    let a1 = Math.atan2(t1y - oy, t1x - ox);
    let da = a1 - a0;
    while (da > Math.PI) da -= 2 * Math.PI;
    while (da < -Math.PI) da += 2 * Math.PI;
    a1 = a0 + da;
    for (let k = 0; k <= segments; k++) {
      const a = a0 + ((a1 - a0) * k) / segments;
      out.push([ox + Math.cos(a) * r, oy + Math.sin(a) * r]);
    }
  }
  out.push(points[points.length - 1]);
  return out;
}

/** Revolve a (radius, height) profile (first and last points on the axis close the solid). */
export function turned(profile: readonly P2[], filletRadius: number | readonly number[], segments = 64, filletSegs = 5): THREE.BufferGeometry {
  const pts = fillet(profile, filletRadius, filletSegs).map(([r, y]) => new THREE.Vector2(Math.max(0, r), y));
  const g = new THREE.LatheGeometry(pts, segments);
  g.computeVertexNormals();
  return g;
}

/**
 * Sweep a circular section of radius `radiusAt(t)` along `curve`, closing both ends with
 * hemispherical caps. Uses parallel-transport frames (no Frenet flips on straight runs).
 */
export function sweep(
  curve: THREE.Curve<THREE.Vector3>,
  radiusAt: (t: number) => number,
  tubular = 48,
  radial = 16,
  capRings = 5,
): THREE.BufferGeometry {
  const frames = curve.computeFrenetFrames(tubular, false);
  const rings: { c: THREE.Vector3; n: THREE.Vector3; b: THREE.Vector3; r: number }[] = [];
  const startT = frames.tangents[0].clone();
  const endT = frames.tangents[tubular].clone();
  const p0 = curve.getPointAt(0);
  const p1 = curve.getPointAt(1);
  const r0 = radiusAt(0);
  const r1 = radiusAt(1);
  for (let k = capRings; k >= 1; k--) {
    const a = (k / capRings) * (Math.PI / 2);
    rings.push({ c: p0.clone().addScaledVector(startT, -Math.sin(a) * r0), n: frames.normals[0], b: frames.binormals[0], r: Math.cos(a) * r0 });
  }
  for (let i = 0; i <= tubular; i++) {
    const t = i / tubular;
    rings.push({ c: curve.getPointAt(t), n: frames.normals[i], b: frames.binormals[i], r: radiusAt(t) });
  }
  for (let k = 1; k <= capRings; k++) {
    const a = (k / capRings) * (Math.PI / 2);
    rings.push({ c: p1.clone().addScaledVector(endT, Math.sin(a) * r1), n: frames.normals[tubular], b: frames.binormals[tubular], r: Math.cos(a) * r1 });
  }
  const pos: number[] = [];
  const uv: number[] = [];
  let len = 0;
  for (let i = 0; i < rings.length; i++) {
    if (i > 0) len += rings[i].c.distanceTo(rings[i - 1].c);
    const { c, n, b, r } = rings[i];
    for (let j = 0; j <= radial; j++) {
      const a = (j / radial) * Math.PI * 2;
      const cs = Math.cos(a), sn = Math.sin(a);
      pos.push(c.x + r * (cs * n.x + sn * b.x), c.y + r * (cs * n.y + sn * b.y), c.z + r * (cs * n.z + sn * b.z));
      uv.push(j / radial, len);
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < rings.length - 1; i++) {
    for (let j = 0; j < radial; j++) {
      const a = i * (radial + 1) + j;
      const bb = a + radial + 1;
      idx.push(a, bb, a + 1, a + 1, bb, bb + 1);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Extrude a closed 2D outline (XY) by `depth` along +Z with a rounded bevel, centred on Z. */
export function slab(shape: THREE.Shape, depth: number, bevel: number, curveSegments = 24): THREE.BufferGeometry {
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(1e-4, depth - 2 * bevel),
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 4,
    curveSegments,
  });
  g.translate(0, 0, -(depth - 2 * bevel) / 2);
  g.computeVertexNormals();
  return g;
}

/** Rounded rectangle outline centred on the origin. */
export function roundedRect(w: number, h: number, r: number): THREE.Shape {
  const s = new THREE.Shape();
  const x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

/** Deterministic 0..1 hash. */
export function hash(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

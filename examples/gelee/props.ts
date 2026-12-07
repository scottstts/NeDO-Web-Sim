/**
 * Gelée — authored prop geometry (threejs-procedural-geometry craft rules):
 * profile sweeps around rounded-rectangle paths, revolved profiles, variable-section sweeps and
 * filleted slabs. Every visible manufactured edge is rounded, shells have real thickness, and
 * mating parts are driven from shared datums instead of being nudged into place.
 */

import * as THREE from 'three/webgpu';

export type Pt = [number, number];

/** Dense 2D polyline helper (u, v) with straight runs and elliptical fillets. */
export class Path2 {
  readonly pts: Pt[] = [];
  /** Index ranges (in segments) tagged with a material slot. */
  readonly slots: { from: number; to: number; slot: number }[] = [];
  private slot = 0;
  private slotStart = 0;
  moveTo(u: number, v: number): this { this.pts.push([u, v]); return this; }
  lineTo(u: number, v: number, n = 2): this {
    const [u0, v0] = this.pts[this.pts.length - 1];
    for (let i = 1; i <= n; i++) this.pts.push([u0 + (u - u0) * (i / n), v0 + (v - v0) * (i / n)]);
    return this;
  }
  arc(cu: number, cv: number, ru: number, rv: number, a0: number, a1: number, n = 10): this {
    for (let i = 1; i <= n; i++) {
      const a = a0 + (a1 - a0) * (i / n);
      this.pts.push([cu + Math.cos(a) * ru, cv + Math.sin(a) * rv]);
    }
    return this;
  }
  /** Starts a new material slot at the current point (segments from here on use `slot`). */
  material(slot: number): this {
    const seg = Math.max(0, this.pts.length - 1);
    if (seg > this.slotStart) this.slots.push({ from: this.slotStart, to: seg, slot: this.slot });
    this.slot = slot;
    this.slotStart = seg;
    return this;
  }
  finishSlots(): { from: number; to: number; slot: number }[] {
    const seg = this.pts.length - 1;
    if (seg > this.slotStart) this.slots.push({ from: this.slotStart, to: seg, slot: this.slot });
    this.slotStart = seg;
    return this.slots;
  }
}

/** Samples a rounded rectangle (half extents hx, hz, corner radius r) with outward normals. */
export function roundedRectLoop(hx: number, hz: number, r: number, straightStep = 0.012, cornerSegs = 14): { p: Pt; n: Pt }[] {
  const out: { p: Pt; n: Pt }[] = [];
  const corners: [number, number, number][] = [
    [hx - r, -hz + r, -Math.PI / 2],
    [hx - r, hz - r, 0],
    [-hx + r, hz - r, Math.PI / 2],
    [-hx + r, -hz + r, Math.PI],
  ];
  for (let c = 0; c < 4; c++) {
    const [cx, cz, a0] = corners[c];
    for (let i = 0; i < cornerSegs; i++) {
      const a = a0 + (i / cornerSegs) * (Math.PI / 2);
      out.push({ p: [cx + Math.cos(a) * r, cz + Math.sin(a) * r], n: [Math.cos(a), Math.sin(a)] });
    }
    // straight run to the next corner
    const a1 = a0 + Math.PI / 2;
    const [nx, nz] = [Math.cos(a1), Math.sin(a1)];
    const sx = cx + nx * r, sz = cz + nz * r;
    const next = corners[(c + 1) % 4];
    const ex = next[0] + Math.cos(next[2]) * r, ez = next[1] + Math.sin(next[2]) * r;
    const len = Math.hypot(ex - sx, ez - sz);
    const n = Math.max(1, Math.round(len / straightStep));
    for (let i = 0; i < n; i++) out.push({ p: [sx + (ex - sx) * (i / n), sz + (ez - sz) * (i / n)], n: [nx, nz] });
  }
  return out;
}

/**
 * Sweeps an open (u = outward offset, v = height) profile around a closed loop and caps both
 * ends with fans to the loop centre. Indices are ordered profile-segment-major, so each material
 * slot is one contiguous geometry group.
 */
export function sweepAroundLoop(
  loop: { p: Pt; n: Pt }[],
  profile: Path2,
  opts: { capStart?: 'up' | 'down'; capEnd?: 'up' | 'down' } = {},
): THREE.BufferGeometry {
  const prof = profile.pts;
  const slots = profile.finishSlots();
  const L = loop.length;
  const P = prof.length;
  const pos: number[] = [];
  for (let j = 0; j < P; j++) {
    const [u, v] = prof[j];
    for (let i = 0; i < L; i++) {
      const { p, n } = loop[i];
      pos.push(p[0] + n[0] * u, v, p[1] + n[1] * u);
    }
  }
  const vid = (j: number, i: number) => j * L + (i % L);
  const g = new THREE.BufferGeometry();
  const idx: number[] = [];
  for (const s of slots) {
    const start = idx.length;
    for (let j = s.from; j < s.to; j++) {
      for (let i = 0; i < L; i++) {
        const a = vid(j, i), b = vid(j, i + 1), c = vid(j + 1, i), d = vid(j + 1, i + 1);
        idx.push(a, b, c, b, d, c);
      }
    }
    g.addGroup(start, idx.length - start, s.slot);
  }
  // Side winding: the outermost profile segment must face along the loop's outward normal.
  {
    let jStar = 0, best = -Infinity;
    for (let j = 0; j < P - 1; j++) { const u = prof[j][0] + prof[j + 1][0]; if (u > best) { best = u; jStar = j; } }
    const a = vid(jStar, 0), b = vid(jStar, 1), c = vid(jStar + 1, 0);
    const e1 = [pos[b * 3] - pos[a * 3], pos[b * 3 + 1] - pos[a * 3 + 1], pos[b * 3 + 2] - pos[a * 3 + 2]];
    const e2 = [pos[c * 3] - pos[a * 3], pos[c * 3 + 1] - pos[a * 3 + 1], pos[c * 3 + 2] - pos[a * 3 + 2]];
    const nx = e1[1] * e2[2] - e1[2] * e2[1], nz = e1[0] * e2[1] - e1[1] * e2[0];
    if (nx * loop[0].n[0] + nz * loop[0].n[1] < 0) {
      for (let f = 0; f < idx.length; f += 3) { const t = idx[f + 1]; idx[f + 1] = idx[f + 2]; idx[f + 2] = t; }
    }
  }
  const cap = (j: number, dir: 'up' | 'down', slot: number) => {
    const c = pos.length / 3;
    pos.push(0, prof[j][1], 0);
    const start = idx.length;
    // choose the fan winding whose normal points `dir`
    const p0 = loop[0].p, p1 = loop[1].p;
    const ny = p0[1] * p1[0] - p0[0] * p1[1]; // y of (p0 - c) x (p1 - c) with c at the origin
    const flip = (ny > 0) !== (dir === 'up');
    for (let i = 0; i < L; i++) {
      if (!flip) idx.push(c, vid(j, i), vid(j, i + 1));
      else idx.push(c, vid(j, i + 1), vid(j, i));
    }
    g.addGroup(start, idx.length - start, slot);
  };
  if (opts.capStart) cap(0, opts.capStart, slots[0]?.slot ?? 0);
  if (opts.capEnd) cap(P - 1, opts.capEnd, slots[slots.length - 1]?.slot ?? 0);
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();

  return g;
}

/** A plan-view rounded rectangle extruded vertically with eased (bevelled) edges; top at `top`. */
export function easedSlab(hx: number, hz: number, height: number, cornerR: number, ease: number, top: number): THREE.BufferGeometry {
  const s = new THREE.Shape();
  const ix = hx - ease, iz = hz - ease, r = Math.max(0.001, cornerR - ease);
  s.moveTo(-ix + r, -iz);
  s.lineTo(ix - r, -iz);
  s.absarc(ix - r, -iz + r, r, -Math.PI / 2, 0, false);
  s.lineTo(ix, iz - r);
  s.absarc(ix - r, iz - r, r, 0, Math.PI / 2, false);
  s.lineTo(-ix + r, iz);
  s.absarc(-ix + r, iz - r, r, Math.PI / 2, Math.PI, false);
  s.lineTo(-ix, -iz + r);
  s.absarc(-ix + r, -iz + r, r, Math.PI, Math.PI * 1.5, false);
  const depth = height - 2 * ease;
  const g = new THREE.ExtrudeGeometry(s, {
    depth,
    bevelEnabled: true,
    bevelThickness: ease,
    bevelSize: ease,
    bevelSegments: 5,
    curveSegments: 12,
  });
  g.rotateX(-Math.PI / 2); // extrusion +Z → +Y
  g.translate(0, top - depth - ease, 0);
  g.computeVertexNormals();
  return g;
}

/** For a closed indexed mesh: flips every triangle if the signed volume is negative (inward winding). */
export function orientOutward(g: THREE.BufferGeometry): number {
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  const index = g.getIndex()!;
  const a = index.array as Uint32Array | Uint16Array;
  let vol = 0;
  for (let f = 0; f < a.length; f += 3) {
    const i = a[f], j = a[f + 1], k = a[f + 2];
    const ax = p.getX(i), ay = p.getY(i), az = p.getZ(i);
    const bx = p.getX(j), by = p.getY(j), bz = p.getZ(j);
    const cx = p.getX(k), cy = p.getY(k), cz = p.getZ(k);
    vol += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6;
  }
  if (vol < 0) {
    for (let f = 0; f < a.length; f += 3) { const t = a[f + 1]; a[f + 1] = a[f + 2]; a[f + 2] = t; }
    index.needsUpdate = true;
    g.computeVertexNormals();
  }
  return Math.abs(vol);
}

/**
 * The garment: a short-sleeved shirt.
 *
 * The shirt is cut as a front and a back piece (body + grown-on sleeves) that share their side,
 * under-sleeve, over-sleeve and shoulder seam lines. The render mesh keeps the two pieces as
 * separate UV islands with duplicated seam vertices; `weldSurfaceMesh()` welds those into one
 * watertight simulation mesh and returns the `renderToSim` table that keeps the islands intact
 * on the GPU. (Seams are welded rather than held by `addStitch()`: live stitches never come to
 * rest in the solver, see the note in main.ts.)
 *
 * The opening pose is the garment already "on the hanger": each piece is a shallow shell whose
 * cross-section is a stadium (flat front, quarter-circle roll into every seam), sized to clear
 * the dress form everywhere, so it only has to drop a centimetre or two onto the shoulders.
 * Vertices are placed by arc length along that shell, so the rest mesh has near-uniform edges.
 */

import { weldSurfaceMesh } from '../../src/index.ts';

/** Shirt centre plane (the dress form's torso sits slightly behind the turntable axis). */
export const SHIRT_Z = -0.012;

const SHOULDER_Y0 = 1.399; // shoulder line height at the centre (extended), m
const SHOULDER_SLOPE = 0.22; // drop per metre outward across the dress-form shoulder
const SLEEVE_OVER_SLOPE = 0.68; // natural ~34° T-shirt sleeve slope past the shoulder cap
const ARMPIT_Y = 1.2;
const HEM_Y = 0.845;
const HEM_RISE = 0.028; // shirt-tail: side seams sit this much higher than the centre hem
const SHOULDER_X = 0.205; // armhole line (body half-width above the armpit)
const SLEEVE_END_X = 0.355; // ~17.5 cm sleeve along its sloped axis
const SLEEVE_UNDER_END_Y = 1.125; // sloped under-sleeve seam (~27°), tapered cuff (~12.7 cm tall)
const ROLL_FRONT = 0.13; // shell depth = seam roll radius, front / back
const ROLL_BACK = 0.134;
const NECK_DEPTH_FRONT = 0.052;
const NECK_DEPTH_BACK = 0.02;

const NX = 28; // columns across the body (even)
const NB = 18; // rows hem → armpit
const NM = 11; // rows armpit → shoulder (also rows around each sleeve half)
const NS = 10; // columns along each sleeve (fine enough for closed tubular sleeve buckling)
const NECK_COLS = 5; // neckline half-width in columns

export interface ShirtMesh {
  /** Render mesh: front and back islands with duplicated seam vertices. */
  readonly renderPositions: Float32Array;
  readonly renderTriangles: Uint32Array;
  /** Metric UVs (m): u across the piece from its centre line, v up from the hem. */
  readonly uvs: Float32Array;
  /** Per render vertex: [distance to nearest seam, to nearest hem, to the neckline (m), 1 = front piece]. */
  readonly cut: Float32Array;
  /** Welded simulation mesh. */
  readonly simPositions: Float32Array;
  readonly simTriangles: Uint32Array;
  readonly renderToSim: Uint32Array;
  readonly removedDuplicates: number;
  /** Per sim-vertex lumped area in m² (for wind pressure). */
  readonly vertexArea: Float32Array;
  /** Longest / mean rest edge of the simulation mesh (m), for sanity checks. */
  readonly maxEdge: number;
  readonly meanEdge: number;
}

const smooth = (a: number, b: number, x: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Body half-width at height y (below the armpit): eased waist, slight flare to the hem. */
function bodyHalfWidth(y: number): number {
  const waistY = 1.03;
  if (y < waistY) {
    const t = (waistY - y) / (waistY - HEM_Y);
    return 0.188 + 0.012 * t * t;
  }
  return 0.188 + (SHOULDER_X - 0.188) * smooth(waistY, ARMPIT_Y, y);
}

const shoulderLine = (ax: number): number => {
  if (ax <= SHOULDER_X) return SHOULDER_Y0 - SHOULDER_SLOPE * ax;
  const dx = ax - SHOULDER_X;
  const base = SHOULDER_Y0 - SHOULDER_SLOPE * SHOULDER_X;
  // Smooth C1 bend over the shoulder cap (radius ~4 cm) into the sloped T-shirt sleeve.
  const blend = 0.04;
  const extraSlope = SLEEVE_OVER_SLOPE - SHOULDER_SLOPE;
  const bend = dx < blend ? (dx * dx) / (2 * blend) : dx - blend * 0.5;
  return base - SHOULDER_SLOPE * dx - extraSlope * bend;
};
const sleeveUnderY = (ax: number): number => {
  const t = Math.max(0, Math.min(1, (ax - SHOULDER_X) / (SLEEVE_END_X - SHOULDER_X)));
  // Gentle underarm gusset curve so the sleeve drops smoothly without a sharp 90° T-corner.
  return ARMPIT_Y + (SLEEVE_UNDER_END_Y - ARMPIT_Y) * (t * (0.35 + 0.65 * t));
};
const COS_SHOULDER = 1 / Math.hypot(1, SHOULDER_SLOPE);

function distToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const vx = bx - ax, vy = by - ay;
  const t = Math.min(1, Math.max(0, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)));
  return Math.hypot(px - ax - vx * t, py - ay - vy * t);
}

const SHOULDER_PITCH = 2; // the pieces leave the shoulder / over-sleeve seam like a roof, rise over run

/**
 * Signed shell depth (before SHIRT_Z) of the opening pose at a pattern point: a quarter-circle
 * roll of radius `roll` into the side and under-sleeve seams, and a straight roof pitch down from
 * the shoulder and over-sleeve seam (which clears the shoulder line of the form).
 */
function shellDepth(ax: number, y: number, roll: number): number {
  const cosTop = ax <= SHOULDER_X ? COS_SHOULDER : 1 / Math.hypot(1, SLEEVE_OVER_SLOPE);
  const dTop = Math.max(0, (shoulderLine(ax) - y) * cosTop);
  // Distance to the curved under-sleeve seam (piecewise linear approximation via 2 segments)
  const midX = 0.5 * (SHOULDER_X + SLEEVE_END_X);
  const midY = sleeveUnderY(midX);
  let dUnder = Math.min(
    distToSegment(ax, y, SHOULDER_X, ARMPIT_Y, midX, midY),
    distToSegment(ax, y, midX, midY, SLEEVE_END_X, SLEEVE_UNDER_END_Y),
  );
  if (y <= ARMPIT_Y && ax <= SHOULDER_X) dUnder = Math.min(dUnder, bodyHalfWidth(y) - ax);
  dUnder = Math.max(0, dUnder);
  const under = dUnder >= roll ? 1 : Math.sqrt(Math.max(0, 1 - (1 - dUnder / roll) ** 2));
  const top = Math.min(1, (SHOULDER_PITCH * dTop) / roll);
  // Taper the sleeve shell to a slim oval past the shoulder cap (~3.6 cm half-depth at the cuff).
  const sleeveTaper = 1 - 0.72 * smooth(SHOULDER_X - 0.005, 0.31, ax);
  return roll * Math.min(under, top) * sleeveTaper;
}

/** Half arc length of a stadium cross-section of half-width w and roll radius r. */
const halfArc = (w: number, r: number): number => w - r + (Math.PI / 2) * r;
/** Planar |x| at arc coordinate s (from the centre) on that cross-section. */
function arcToX(s: number, w: number, r: number): number {
  const flat = w - r;
  return s <= flat ? s : flat + r * Math.sin((s - flat) / r);
}

/**
 * Resamples the pattern curve t ∈ [0,1] → (|x|, y) into n+1 points spaced uniformly by arc length
 * along the shell. Writes |x|, y and the cumulative arc length of each point.
 */
function curveByArc(
  at: (t: number, out: [number, number]) => void,
  roll: number,
  n: number,
  outX: number[],
  outY: number[],
  outArc: number[],
): void {
  const M = 96;
  const q: [number, number] = [0, 0];
  const xs: number[] = [], ys: number[] = [], cum = [0];
  let px = 0, py = 0, pz = 0;
  for (let k = 0; k <= M; k++) {
    at(k / M, q);
    const z = shellDepth(q[0], q[1], roll);
    if (k > 0) cum.push(cum[k - 1] + Math.hypot(q[0] - px, q[1] - py, z - pz));
    xs.push(q[0]); ys.push(q[1]);
    px = q[0]; py = q[1]; pz = z;
  }
  const total = cum[M];
  let seg = 0;
  for (let j = 0; j <= n; j++) {
    const target = (total * j) / n;
    while (seg < M - 1 && cum[seg + 1] < target) seg++;
    const f = j === n ? 1 : cum[seg + 1] > cum[seg] ? (target - cum[seg]) / (cum[seg + 1] - cum[seg]) : 0;
    const k0 = j === n ? M - 1 : seg;
    outX[j] = xs[k0] + (xs[k0 + 1] - xs[k0]) * f;
    outY[j] = ys[k0] + (ys[k0 + 1] - ys[k0]) * f;
    outArc[j] = target;
  }
}

export function buildShirt(): ShirtMesh {
  const positions: number[] = [];
  const uvs: number[] = [];
  const cut: number[] = [];
  const tris: number[] = [];
  const colX: number[] = [];
  const colY: number[] = [];
  const colArc: number[] = [];

  // Neckline half-width lands exactly on a column of the top row.
  // Above the armpit the piece runs on into the sleeve (no side roll), so its columns fan out
  // to an even spacing along the shoulder line.
  const neckHalf = (NECK_COLS * 2 * SHOULDER_X) / NX;
  const neckTopY = shoulderLine(neckHalf);

  // Split each quad along its shorter diagonal (alternating when they are equal) so the steep
  // rolls into the seams never produce long, thin triangles.
  const dist = (p: number, q: number): number =>
    Math.hypot(positions[p * 3] - positions[q * 3], positions[p * 3 + 1] - positions[q * 3 + 1], positions[p * 3 + 2] - positions[q * 3 + 2]);
  const quad = (a: number, b: number, c: number, d: number, even: boolean): void => {
    const ac = dist(a, c), bd = dist(b, d);
    const useAc = Math.abs(ac - bd) < 1e-4 ? even : ac < bd;
    if (useAc) tris.push(a, b, c, a, c, d);
    else tris.push(a, b, d, b, c, d);
  };

  const addPiece = (side: 1 | -1): void => {
    const roll = side === 1 ? ROLL_FRONT : ROLL_BACK;
    const neckDepth = side === 1 ? NECK_DEPTH_FRONT : NECK_DEPTH_BACK;
    const base = positions.length / 3;
    const rows = NB + NM + 1;
    const bodyIndex = (i: number, j: number): number => base + i * rows + j;
    // The seam lines use the FRONT roll for their planar x so both pieces share them exactly.
    const put = (x: number, y: number, u: number, v: number, seam: number, hem: number, neck: number): void => {
      const ax = Math.abs(x);
      positions.push(x, y, SHIRT_Z + side * shellDepth(ax, y, roll));
      uvs.push(u, v);
      cut.push(seam, hem, neck, side === 1 ? 1 : 0);
    };
    const topOfColumn = (ax: number): number =>
      ax >= neckHalf - 1e-9 ? shoulderLine(ax) : neckTopY - neckDepth * (1 - (ax / neckHalf) ** 2) ** 2;

    // ── body: NX+1 columns, NB rows below the armpit + NM rows above ──
    for (let i = 0; i <= NX; i++) {
      const sgn = i < NX / 2 ? -1 : 1;
      const frac = Math.abs((2 * i) / NX - 1); // 0 centre → 1 side seam
      const onSeam = i === 0 || i === NX;
      // lower body: straight up the piece; planar x follows the eased half-width
      for (let j = 0; j <= NB; j++) {
        const t = j / NB;
        const yBot = HEM_Y + HEM_RISE * frac * frac;
        const y = yBot + (ARMPIT_Y - yBot) * t;
        const w = bodyHalfWidth(y);
        const L = halfArc(w, ROLL_FRONT);
        const ax = onSeam ? w : arcToX(frac * L, w, ROLL_FRONT);
        put(sgn * ax, y, sgn * frac * L, y - HEM_Y, (1 - frac) * L, y - yBot, 1);
      }
      // upper body: arc-length rows from the armpit to the shoulder line / neckline
      const Ltop = halfArc(SHOULDER_X, ROLL_FRONT);
      const axLow = onSeam ? SHOULDER_X : arcToX(frac * Ltop, SHOULDER_X, ROLL_FRONT);
      const axTop = frac * SHOULDER_X;
      const yTop = topOfColumn(axTop);
      curveByArc((t, q) => {
        q[0] = axLow + (axTop - axLow) * smooth(0, 1, t);
        q[1] = ARMPIT_Y + (yTop - ARMPIT_Y) * t;
      }, roll, NM, colX, colY, colArc);
      const total = colArc[NM];
      const inNeck = axTop < neckHalf - 1e-9;
      for (let m = 1; m <= NM; m++) {
        const toTop = total - colArc[m];
        const seam = inNeck ? 1 : toTop;
        const neck = inNeck ? toTop : Math.hypot(axTop - neckHalf, toTop);
        const ax = m === NM ? axTop : colX[m];
        put(sgn * ax, m === NM ? yTop : colY[m], sgn * frac * Ltop, ARMPIT_Y - HEM_Y + colArc[m], seam, 1, neck);
      }
    }
    for (let i = 0; i < NX; i++) {
      for (let j = 0; j < rows - 1; j++) {
        const a = bodyIndex(i, j), b = bodyIndex(i + 1, j), c = bodyIndex(i + 1, j + 1), d = bodyIndex(i, j + 1);
        quad(a, b, c, d, (i + j) % 2 === 0);
      }
    }

    // ── sleeves: NS columns outward from the armhole column, NM rows under-seam → over-seam ──
    const Ltop = halfArc(SHOULDER_X, ROLL_FRONT);
    for (const sgn of [-1, 1] as const) {
      const armholeCol = sgn < 0 ? 0 : NX;
      const sleeveBase = positions.length / 3;
      const sleeveIndex = (k: number, m: number): number => (k === 0 ? bodyIndex(armholeCol, NB + m) : sleeveBase + (k - 1) * (NM + 1) + m);
      for (let k = 1; k <= NS; k++) {
        const ax = SHOULDER_X + ((SLEEVE_END_X - SHOULDER_X) * k) / NS;
        const y0 = sleeveUnderY(ax), y1 = shoulderLine(ax);
        curveByArc((t, q) => {
          q[0] = ax;
          q[1] = y0 + (y1 - y0) * t;
        }, roll, NM, colX, colY, colArc);
        const total = colArc[NM];
        for (let m = 0; m <= NM; m++) {
          put(sgn * ax, m === 0 ? y0 : m === NM ? y1 : colY[m], sgn * (Ltop + ax - SHOULDER_X), ARMPIT_Y - HEM_Y + colArc[m],
            Math.min(colArc[m], total - colArc[m]), SLEEVE_END_X - ax, 1);
        }
      }
      for (let k = 0; k < NS; k++) {
        for (let m = 0; m < NM; m++) {
          const a = sleeveIndex(k, m), b = sleeveIndex(k + 1, m), c = sleeveIndex(k + 1, m + 1), d = sleeveIndex(k, m + 1);
          quad(a, b, c, d, (k + m) % 2 === 0);
        }
      }
    }

    // Wind every triangle of this piece so its normal faces outward (front +z, back −z):
    // `frontFacing` is then the right side of the cloth and the back face its lining.
    for (let f = 0; f < tris.length; f += 3) {
      if (tris[f] < base) continue;
      const ia = tris[f] * 3, ib = tris[f + 1] * 3, ic = tris[f + 2] * 3;
      const nz = (positions[ib] - positions[ia]) * (positions[ic + 1] - positions[ia + 1]) -
        (positions[ib + 1] - positions[ia + 1]) * (positions[ic] - positions[ia]);
      if (nz * side < 0) {
        const tmp = tris[f + 1];
        tris[f + 1] = tris[f + 2];
        tris[f + 2] = tmp;
      }
    }
  };

  addPiece(1);
  addPiece(-1);

  const renderPositions = new Float32Array(positions);
  const renderTriangles = new Uint32Array(tris);
  const welded = weldSurfaceMesh(renderPositions, renderTriangles, 1e-5);
  const simPositions = welded.simPositions;
  const simTriangles = welded.simTriangles;

  const nSim = simPositions.length / 3;
  const vertexArea = new Float32Array(nSim);
  let maxEdge = 0, sumEdge = 0, nEdge = 0;
  for (let f = 0; f < simTriangles.length; f += 3) {
    const ids = [simTriangles[f], simTriangles[f + 1], simTriangles[f + 2]];
    const [a, b, c] = ids.map((v) => v * 3);
    const e1 = [simPositions[b] - simPositions[a], simPositions[b + 1] - simPositions[a + 1], simPositions[b + 2] - simPositions[a + 2]];
    const e2 = [simPositions[c] - simPositions[a], simPositions[c + 1] - simPositions[a + 1], simPositions[c + 2] - simPositions[a + 2]];
    const area = 0.5 * Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]);
    for (const v of ids) vertexArea[v] += area / 3;
    for (let k = 0; k < 3; k++) {
      const p = ids[k] * 3, q = ids[(k + 1) % 3] * 3;
      const len = Math.hypot(simPositions[q] - simPositions[p], simPositions[q + 1] - simPositions[p + 1], simPositions[q + 2] - simPositions[p + 2]);
      maxEdge = Math.max(maxEdge, len);
      sumEdge += len;
      nEdge++;
    }
  }

  return {
    renderPositions,
    renderTriangles,
    uvs: new Float32Array(uvs),
    cut: new Float32Array(cut),
    simPositions,
    simTriangles,
    renderToSim: welded.renderToSim,
    removedDuplicates: welded.removedDuplicates,
    vertexArea,
    maxEdge,
    meanEdge: sumEdge / nEdge,
  };
}

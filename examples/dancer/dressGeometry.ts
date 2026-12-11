/**
 * Procedural haute-couture dress geometry generator:
 *   1. `gown`: champagne-ivory silk satin floor-length evening gown with standing mock-neck
 *      collar, cut-in bare-shoulder halter bodice, natural waist seam, and fluid column-A-line
 *      skirt with a true topological high front-left thigh slit.
 *   2. `cape`: semi-sheer silk chiffon straight-edged floor-length cape tucked beneath the collar.
 */
import * as THREE from 'three/webgpu';
import type { DancerRig } from './dancer.ts';
import { createDressMaterials, type DressMaterials } from './dressMaterials.ts';

const TAU = Math.PI * 2;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function normalizeAngle(a: number): number {
  let r = a % TAU;
  if (r > Math.PI) r -= TAU;
  if (r < -Math.PI) r += TAU;
  return r;
}

export function applyReferenceAPose(dancer: DancerRig): void {
  dancer.skeleton.pose();
  dancer.root.updateMatrixWorld(true);
  dancer.skeleton.update();
  dancer.skinnedMesh.updateMatrixWorld(true);
}

function convexifyPolarSlice(radii: Float32Array, blend = 1.0): void {
  const NT = radii.length;
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < NT; i++) {
    const th = (i / NT) * TAU - Math.PI;
    const r = radii[i];
    if (r > 1e-4) pts.push([r * Math.sin(th), r * Math.cos(th)]);
  }
  if (pts.length < 4) return;

  pts.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Array<[number, number]> = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  const hull = lower.concat(upper);
  const H = hull.length;
  if (H < 3) return;

  for (let i = 0; i < NT; i++) {
    const th = (i / NT) * TAU - Math.PI;
    const dx = Math.sin(th);
    const dz = Math.cos(th);
    let hullR = radii[i];
    for (let e = 0; e < H; e++) {
      const a = hull[e];
      const b = hull[(e + 1) % H];
      const ex = b[0] - a[0];
      const ez = b[1] - a[1];
      const denom = dx * ez - dz * ex;
      if (Math.abs(denom) < 1e-9) continue;
      const t = (a[0] * ez - a[1] * ex) / denom;
      const u = (a[0] * dz - a[1] * dx) / denom;
      if (t > 0 && u >= -1e-4 && u <= 1 + 1e-4 && t > hullR) {
        hullR = t;
      }
    }
    radii[i] = lerp(radii[i], hullR, blend);
  }
}

interface ShrinkWrapResult {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
  signedDist: number;
  dist: number;
  hit: boolean;
}

interface BodyField {
  sampleCenter(y: number): [number, number];
  sampleTrunkRadius(y: number, theta: number): number;
  shrinkWrapUpperBody(
    px: number,
    py: number,
    pz: number,
    offset?: number,
    opts?: { excludeArms?: boolean; excludeChin?: boolean; maxSearchCells?: number },
  ): ShrinkWrapResult;
}

export function buildPosedBodyField(dancer: DancerRig): BodyField {
  const mesh = dancer.skinnedMesh;
  const geom = mesh.geometry;
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const idxAttr = geom.attributes.skinIndex as THREE.BufferAttribute;
  const wgtAttr = geom.attributes.skinWeight as THREE.BufferAttribute;
  const count = posAttr.count;

  dancer.root.updateMatrixWorld(true);
  mesh.skeleton.update();

  const rootInv = new THREE.Matrix4().copy(dancer.root.matrixWorld).invert();
  const toRoot = new THREE.Matrix4().multiplyMatrices(rootInv, mesh.matrixWorld);

  const armBoneSet = new Set<number>();
  mesh.skeleton.bones.forEach((b, bi) => {
    const cname = b.name.replace(/^mixamorig[:_]?/i, '');
    if (/^(Left|Right)(Arm|ForeArm|Hand)/.test(cname)) {
      armBoneSet.add(bi);
    }
  });

  const allVerts = new Float32Array(count * 3);
  const isArm = new Uint8Array(count);
  const tv = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    tv.fromBufferAttribute(posAttr, i);
    mesh.applyBoneTransform(i, tv);
    tv.applyMatrix4(toRoot);
    allVerts[i * 3 + 0] = tv.x;
    allVerts[i * 3 + 1] = tv.y;
    allVerts[i * 3 + 2] = tv.z;

    let armW = 0;
    if (armBoneSet.has(idxAttr.getX(i))) armW += wgtAttr.getX(i);
    if (armBoneSet.has(idxAttr.getY(i))) armW += wgtAttr.getY(i);
    if (armBoneSet.has(idxAttr.getZ(i))) armW += wgtAttr.getZ(i);
    if (armBoneSet.has(idxAttr.getW(i))) armW += wgtAttr.getW(i);
    isArm[i] = armW > 0.42 ? 1 : 0;
  }

  const NY = 84;
  const Y_MIN = 0.0;
  const Y_MAX = 1.56;
  const dy = (Y_MAX - Y_MIN) / (NY - 1);

  const rawCz = new Float32Array(NY);
  const rawCx = new Float32Array(NY);
  for (let iy = 0; iy < NY; iy++) {
    const y = Y_MIN + iy * dy;
    let zMin = Infinity, zMax = -Infinity, xMin = Infinity, xMax = -Infinity, cnt = 0;
    for (let i = 0; i < count; i++) {
      if (isArm[i]) continue;
      const vx = allVerts[i * 3], vy = allVerts[i * 3 + 1], vz = allVerts[i * 3 + 2];
      if (Math.abs(vy - y) > 0.024) continue;
      if (y > 1.44 && (vz > -0.008 || Math.abs(vx) > 0.07)) continue;
      if (vz < zMin) zMin = vz;
      if (vz > zMax) zMax = vz;
      if (vx < xMin) xMin = vx;
      if (vx > xMax) xMax = vx;
      cnt++;
    }
    rawCz[iy] = cnt > 0 ? (zMin + zMax) * 0.5 : -0.04;
    rawCx[iy] = cnt > 0 ? (xMin + xMax) * 0.5 : 0.0;
  }

  const czTable = new Float32Array(NY);
  const cxTable = new Float32Array(NY);
  for (let iy = 0; iy < NY; iy++) {
    let sz = 0, sx = 0, sw = 0;
    for (let k = -4; k <= 4; k++) {
      const j = clamp(iy + k, 0, NY - 1);
      const w = 5 - Math.abs(k);
      sz += rawCz[j] * w;
      sx += rawCx[j] * w;
      sw += w;
    }
    czTable[iy] = sz / sw;
    cxTable[iy] = sx / sw;
  }

  function sampleCenter(y: number): [number, number] {
    const fy = clamp((y - Y_MIN) / dy, 0, NY - 1);
    const i0 = Math.floor(fy);
    const i1 = Math.min(NY - 1, i0 + 1);
    const t = fy - i0;
    return [lerp(cxTable[i0], cxTable[i1], t), lerp(czTable[i0], czTable[i1], t)];
  }

  const NT = 72;
  const rGrid = new Float32Array(NY * NT);
  for (let iy = 0; iy < NY; iy++) {
    const y = Y_MIN + iy * dy;
    const cx = cxTable[iy];
    const cz = czTable[iy];
    const rowOff = iy * NT;
    for (let i = 0; i < count; i++) {
      if (isArm[i]) continue;
      const vx = allVerts[i * 3], vy = allVerts[i * 3 + 1], vz = allVerts[i * 3 + 2];
      if (Math.abs(vy - y) > 0.022) continue;
      if (y >= 1.44 && (vz > -0.008 || Math.abs(vx) > 0.068)) continue;
      const dx = vx - cx;
      const dz = vz - cz;
      const r = Math.hypot(dx, dz);
      const th = Math.atan2(dx, dz);
      const bin = ((Math.round(((th + Math.PI) / TAU) * NT) % NT) + NT) % NT;
      for (let db = -1; db <= 1; db++) {
        const b = (bin + db + NT) % NT;
        const factor = db === 0 ? 1.0 : 0.988;
        if (r * factor > rGrid[rowOff + b]) rGrid[rowOff + b] = r * factor;
      }
    }
    for (let it = 0; it < NT; it++) {
      if (rGrid[rowOff + it] > 1e-4) continue;
      let prev = it, next = it;
      for (let s = 1; s < NT; s++) {
        if (rGrid[rowOff + ((it - s + NT) % NT)] > 1e-4) { prev = (it - s + NT) % NT; break; }
      }
      for (let s = 1; s < NT; s++) {
        if (rGrid[rowOff + ((it + s) % NT)] > 1e-4) { next = (it + s) % NT; break; }
      }
      rGrid[rowOff + it] = 0.5 * (rGrid[rowOff + prev] + rGrid[rowOff + next]);
    }

    const slice = rGrid.subarray(rowOff, rowOff + NT);
    if (y < 1.06) {
      convexifyPolarSlice(slice, 1.0);
    } else if (y < 1.42) {
      convexifyPolarSlice(slice, 0.92);
    }
  }

  const rSmooth = new Float32Array(rGrid);
  for (let pass = 0; pass < 3; pass++) {
    const dst = new Float32Array(NY * NT);
    for (let iy = 0; iy < NY; iy++) {
      for (let it = 0; it < NT; it++) {
        let acc = 0, wsum = 0;
        for (let ky = -2; ky <= 2; ky++) {
          const jy = clamp(iy + ky, 0, NY - 1);
          const wy = 3 - Math.abs(ky);
          for (let kt = -2; kt <= 2; kt++) {
            const jt = (it + kt + NT) % NT;
            const wt = 3 - Math.abs(kt);
            acc += rSmooth[jy * NT + jt] * wy * wt;
            wsum += wy * wt;
          }
        }
        const avg = acc / wsum;
        dst[iy * NT + it] = Math.max(avg, rGrid[iy * NT + it] * 0.994);
      }
    }
    rSmooth.set(dst);
  }

  function sampleTrunkRadius(y: number, theta: number): number {
    const fy = clamp((y - Y_MIN) / dy, 0, NY - 1);
    const iy0 = Math.floor(fy);
    const iy1 = Math.min(NY - 1, iy0 + 1);
    const ty = fy - iy0;

    const normT = ((normalizeAngle(theta) + Math.PI) / TAU) * NT;
    const it0 = ((Math.floor(normT) % NT) + NT) % NT;
    const it1 = (it0 + 1) % NT;
    const tt = normT - Math.floor(normT);

    const r00 = rSmooth[iy0 * NT + it0];
    const r01 = rSmooth[iy0 * NT + it1];
    const r10 = rSmooth[iy1 * NT + it0];
    const r11 = rSmooth[iy1 * NT + it1];
    return lerp(lerp(r00, r01, tt), lerp(r10, r11, tt), ty);
  }

  const bodyVertNormals = new Float32Array(count * 3);
  const idxBuf = geom.index;
  const triCount = idxBuf ? idxBuf.count / 3 : count / 3;

  for (let t = 0; t < triCount; t++) {
    const i0 = idxBuf ? idxBuf.getX(t * 3) : t * 3;
    const i1 = idxBuf ? idxBuf.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idxBuf ? idxBuf.getX(t * 3 + 2) : t * 3 + 2;
    const ax = allVerts[i0 * 3], ay = allVerts[i0 * 3 + 1], az = allVerts[i0 * 3 + 2];
    const bx = allVerts[i1 * 3], by = allVerts[i1 * 3 + 1], bz = allVerts[i1 * 3 + 2];
    const cx0 = allVerts[i2 * 3], cy0 = allVerts[i2 * 3 + 1], cz0 = allVerts[i2 * 3 + 2];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx0 - ax, e2y = cy0 - ay, e2z = cz0 - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const vi of [i0, i1, i2]) {
      bodyVertNormals[vi * 3 + 0] += nx;
      bodyVertNormals[vi * 3 + 1] += ny;
      bodyVertNormals[vi * 3 + 2] += nz;
    }
  }
  for (let i = 0; i < count; i++) {
    const nx = bodyVertNormals[i * 3], ny = bodyVertNormals[i * 3 + 1], nz = bodyVertNormals[i * 3 + 2];
    const l = Math.hypot(nx, ny, nz) || 1;
    bodyVertNormals[i * 3] = nx / l;
    bodyVertNormals[i * 3 + 1] = ny / l;
    bodyVertNormals[i * 3 + 2] = nz / l;
  }

  const CELL = 0.045;
  const upperTris: Array<{ i0: number; i1: number; i2: number; armTri: number; headTri: number }> = [];
  const gridMap = new Map<string, number[]>();
  const cellKey = (ix: number, iy: number, iz: number) => `${ix},${iy},${iz}`;

  for (let t = 0; t < triCount; t++) {
    const i0 = idxBuf ? idxBuf.getX(t * 3) : t * 3;
    const i1 = idxBuf ? idxBuf.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idxBuf ? idxBuf.getX(t * 3 + 2) : t * 3 + 2;
    const y0 = allVerts[i0 * 3 + 1], y1 = allVerts[i1 * 3 + 1], y2 = allVerts[i2 * 3 + 1];
    const triMaxY = Math.max(y0, y1, y2);
    const triMinY = Math.min(y0, y1, y2);
    if (triMaxY < 1.02 || triMinY > 1.53) continue;

    const x0 = allVerts[i0 * 3], x1 = allVerts[i1 * 3], x2 = allVerts[i2 * 3];
    const z0 = allVerts[i0 * 3 + 2], z1 = allVerts[i1 * 3 + 2], z2 = allVerts[i2 * 3 + 2];
    const armTri = (isArm[i0] + isArm[i1] + isArm[i2]) >= 2 ? 1 : 0;
    const headTri = (y0 > 1.488 && z0 > -0.012) || (y1 > 1.488 && z1 > -0.012) || (y2 > 1.488 && z2 > -0.012) ? 1 : 0;

    const tid = upperTris.length;
    upperTris.push({ i0, i1, i2, armTri, headTri });

    const minIx = Math.floor(Math.min(x0, x1, x2) / CELL);
    const maxIx = Math.floor(Math.max(x0, x1, x2) / CELL);
    const minIy = Math.floor(triMinY / CELL);
    const maxIy = Math.floor(triMaxY / CELL);
    const minIz = Math.floor(Math.min(z0, z1, z2) / CELL);
    const maxIz = Math.floor(Math.max(z0, z1, z2) / CELL);
    for (let ix = minIx; ix <= maxIx; ix++) {
      for (let iy = minIy; iy <= maxIy; iy++) {
        for (let iz = minIz; iz <= maxIz; iz++) {
          const k = cellKey(ix, iy, iz);
          let arr = gridMap.get(k);
          if (!arr) { arr = []; gridMap.set(k, arr); }
          arr.push(tid);
        }
      }
    }
  }

  function closestPointOnTri(
    px: number, py: number, pz: number,
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx0: number, cy0: number, cz0: number,
  ): [number, number, number, number, number, number] {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx0 - ax, acy = cy0 - ay, acz = cz0 - az;
    const apx = px - ax, apy = py - ay, apz = pz - az;
    const d1 = abx * apx + aby * apy + abz * apz;
    const d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0 && d2 <= 0) return [ax, ay, az, 1, 0, 0];

    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz;
    const d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) return [bx, by, bz, 0, 1, 0];

    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
      const v = d1 / (d1 - d3);
      return [ax + abx * v, ay + aby * v, az + abz * v, 1 - v, v, 0];
    }

    const cpx = px - cx0, cpy = py - cy0, cpz = pz - cz0;
    const d5 = abx * cpx + aby * cpy + abz * cpz;
    const d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0 && d5 <= d6) return [cx0, cy0, cz0, 0, 0, 1];

    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
      const w = d2 / (d2 - d6);
      return [ax + acx * w, ay + acy * w, az + acz * w, 1 - w, 0, w];
    }

    const va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
      const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
      return [bx + (cx0 - bx) * w, by + (cy0 - by) * w, bz + (cz0 - bz) * w, 0, 1 - w, w];
    }

    const denom = 1 / (va + vb + vc);
    const v = vb * denom;
    const w = vc * denom;
    const u = 1 - v - w;
    return [ax * u + bx * v + cx0 * w, ay * u + by * v + cy0 * w, az * u + bz * v + cz0 * w, u, v, w];
  }

  function shrinkWrapUpperBody(
    px: number,
    py: number,
    pz: number,
    offset = 0.003,
    { excludeArms = false, excludeChin = true, maxSearchCells = 2 } = {},
  ): ShrinkWrapResult {
    const cxI = Math.floor(px / CELL);
    const cyI = Math.floor(py / CELL);
    const czI = Math.floor(pz / CELL);
    let bestD2 = Infinity;
    let bestQ: [number, number, number, number, number, number] | null = null;
    let bestTri: { i0: number; i1: number; i2: number; armTri: number; headTri: number } | null = null;

    for (let ring = 1; ring <= maxSearchCells; ring++) {
      for (let dx = -ring; dx <= ring; dx++) {
        for (let dy = -ring; dy <= ring; dy++) {
          for (let dz = -ring; dz <= ring; dz++) {
            if (ring > 1 && Math.abs(dx) < ring && Math.abs(dy) < ring && Math.abs(dz) < ring) continue;
            const bucket = gridMap.get(cellKey(cxI + dx, cyI + dy, czI + dz));
            if (!bucket) continue;
            for (let bi = 0; bi < bucket.length; bi++) {
              const tr = upperTris[bucket[bi]];
              if (excludeArms && tr.armTri) continue;
              if (excludeChin && tr.headTri) continue;
              const i0 = tr.i0 * 3, i1 = tr.i1 * 3, i2 = tr.i2 * 3;
              const q = closestPointOnTri(
                px, py, pz,
                allVerts[i0], allVerts[i0 + 1], allVerts[i0 + 2],
                allVerts[i1], allVerts[i1 + 1], allVerts[i1 + 2],
                allVerts[i2], allVerts[i2 + 1], allVerts[i2 + 2],
              );
              const d2 = (px - q[0]) ** 2 + (py - q[1]) ** 2 + (pz - q[2]) ** 2;
              if (d2 < bestD2) {
                bestD2 = d2;
                bestQ = q;
                bestTri = tr;
              }
            }
          }
        }
      }
      if (bestQ && bestD2 < (ring * CELL) ** 2) break;
    }

    if (!bestQ || !bestTri) {
      return { x: px, y: py, z: pz, nx: 0, ny: 1, nz: 0, signedDist: Infinity, dist: Infinity, hit: false };
    }

    const i0 = bestTri.i0 * 3, i1 = bestTri.i1 * 3, i2 = bestTri.i2 * 3;
    const u = bestQ[3], v = bestQ[4], w = bestQ[5];
    let nx = bodyVertNormals[i0] * u + bodyVertNormals[i1] * v + bodyVertNormals[i2] * w;
    let ny = bodyVertNormals[i0 + 1] * u + bodyVertNormals[i1 + 1] * v + bodyVertNormals[i2 + 1] * w;
    let nz = bodyVertNormals[i0 + 2] * u + bodyVertNormals[i1 + 2] * v + bodyVertNormals[i2 + 2] * w;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    const signedDist = (px - bestQ[0]) * nx + (py - bestQ[1]) * ny + (pz - bestQ[2]) * nz;
    return {
      x: bestQ[0] + nx * offset,
      y: bestQ[1] + ny * offset,
      z: bestQ[2] + nz * offset,
      nx, ny, nz,
      signedDist,
      dist: Math.sqrt(bestD2),
      hit: true,
    };
  }

  return { sampleCenter, sampleTrunkRadius, shrinkWrapUpperBody };
}

function pushQuad(indices: number[], a: number, b: number, c: number, d: number): void {
  // Consistent valence-6 diagonal orientation eliminates alternating valence-4/8 checkerboard
  // normal oscillation and diagonal-stiffness dimpling across curved ridges and folds.
  indices.push(a, b, c, b, d, c);
}

const N_FRONT = 12;
const N_SIDE = 6;
const N_BACK = 12;
const N_RING = N_FRONT + N_SIDE + N_BACK + N_SIDE; // 36 columns

function ringAngle(col: number, frontHalf: number, backHalf: number): number {
  const c = ((col % N_RING) + N_RING) % N_RING;
  if (c <= N_FRONT) return lerp(-frontHalf, frontHalf, c / N_FRONT);
  if (c <= N_FRONT + N_SIDE) return lerp(frontHalf, Math.PI - backHalf, (c - N_FRONT) / N_SIDE);
  if (c <= N_FRONT + N_SIDE + N_BACK) return lerp(Math.PI - backHalf, Math.PI + backHalf, (c - N_FRONT - N_SIDE) / N_BACK);
  return lerp(Math.PI + backHalf, TAU - frontHalf, (c - N_FRONT - N_SIDE - N_BACK) / N_SIDE);
}

function weldSeamNormals(geometry: THREE.BufferGeometry): void {
  const pos = geometry.attributes.position as THREE.BufferAttribute;
  const nrm = geometry.attributes.normal as THREE.BufferAttribute;
  const buckets = new Map<string, number[]>();
  for (let i = 0; i < pos.count; i++) {
    const key = `${Math.round(pos.getX(i) * 20000)},${Math.round(pos.getY(i) * 20000)},${Math.round(pos.getZ(i) * 20000)}`;
    let list = buckets.get(key);
    if (!list) { list = []; buckets.set(key, list); }
    list.push(i);
  }
  for (const list of buckets.values()) {
    if (list.length < 2) continue;
    let nx = 0, ny = 0, nz = 0;
    for (const i of list) {
      nx += nrm.getX(i);
      ny += nrm.getY(i);
      nz += nrm.getZ(i);
    }
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    for (const i of list) nrm.setXYZ(i, nx, ny, nz);
  }
  nrm.needsUpdate = true;
}

type CollarSampler = (th: number) => { x: number; y: number; z: number; nx: number; ny: number; nz: number };

export function buildSatinGownGeometry(bodyField: BodyField): {
  geometry: THREE.BufferGeometry;
  meta: { restPositions: Float32Array; evalCollarBase: CollarSampler };
} {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  function addVert(x: number, y: number, z: number, u: number, v: number): number {
    const idx = positions.length / 3;
    positions.push(x, y, z);
    uvs.push(u, v);
    return idx;
  }

  const Y_WAIST = 1.132;
  const Y_ARMPIT = 1.278;
  const Y_COLLAR_BASE = 1.440;
  const Y_COLLAR_TOP = 1.478;
  const Y_SLIT_APEX = 0.775;

  const FRONT_HALF_ARMPIT = 1.04;
  const BACK_HALF_ARMPIT = 1.04;
  const FRONT_HALF_COLLAR = 0.90;
  const BACK_HALF_COLLAR = 1.02;
  const SLIT_COL = Math.round(N_FRONT * 0.75);

  // Part 1: Lower Bodice (tight 3.8–4.5 mm shrink-wrapped couture fit; unified with skirt in one ClothBody)
  const N_LBOD = 8;
  const lowerBodiceGrid: Int32Array[] = [];

  for (let r = 0; r <= N_LBOD; r++) {
    const t = r / N_LBOD;
    const row = new Int32Array(N_RING + 1);
    const ringPts: Array<[number, number, number]> = new Array(N_RING);

    for (let c = 0; c < N_RING; c++) {
      const th = ringAngle(c, FRONT_HALF_ARMPIT, BACK_HALF_ARMPIT);
      const sideSin = Math.abs(Math.sin(th));
      const armScoop = Math.pow(smoothstep(0.62, 1.0, sideSin), 1.6) * smoothstep(0.30, 1.0, t);
      const y = lerp(Y_WAIST, Y_ARMPIT, t) - 0.022 * armScoop;

      const [cx, cz] = bodyField.sampleCenter(y);
      const rBody = bodyField.sampleTrunkRadius(y, th);
      const seedR = rBody + lerp(0.0072, 0.0078, t);
      let x = cx + Math.sin(th) * seedR;
      let z = cz + Math.cos(th) * seedR;

      const isSternumCenter = Math.abs(normalizeAngle(th)) < 0.36 && t > 0.38;
      const sternumKeep = isSternumCenter
        ? (1.0 - smoothstep(0.0, 0.36, Math.abs(normalizeAngle(th)))) * smoothstep(0.38, 0.80, t) * 0.55
        : 0.0;
      const targetOff = lerp(0.0068, 0.0078, t) + 0.0028 * armScoop;
      const hit = bodyField.shrinkWrapUpperBody(x, y, z, targetOff, { excludeArms: true, excludeChin: true });
      if (hit.hit) {
        const wWrap = 1.0 - sternumKeep;
        x = lerp(x, hit.x, wWrap);
        z = lerp(z, hit.z, wWrap);
        if (hit.signedDist < targetOff) {
          x = hit.x;
          z = hit.z;
        }
      }
      ringPts[c] = [x, y, z];
    }

    for (let pass = 0; pass < 2; pass++) {
      const prev = ringPts.map((p): [number, number, number] => [p[0], p[1], p[2]]);
      for (let c = 0; c < N_RING; c++) {
        const cm = (c - 1 + N_RING) % N_RING;
        const cp = (c + 1) % N_RING;
        const th = ringAngle(c, FRONT_HALF_ARMPIT, BACK_HALF_ARMPIT);
        const sideSin = Math.abs(Math.sin(th));
        const armScoop = Math.pow(smoothstep(0.62, 1.0, sideSin), 1.6) * smoothstep(0.30, 1.0, t);
        const minSmoothOff = 0.0072 + 0.0025 * armScoop;
        let nx = 0.25 * prev[cm][0] + 0.5 * prev[c][0] + 0.25 * prev[cp][0];
        const ny = prev[c][1];
        let nz = 0.25 * prev[cm][2] + 0.5 * prev[c][2] + 0.25 * prev[cp][2];
        const chk = bodyField.shrinkWrapUpperBody(nx, ny, nz, minSmoothOff, { excludeArms: true, excludeChin: true });
        if (chk.hit && chk.signedDist < minSmoothOff) {
          nx = chk.x;
          nz = chk.z;
        }
        ringPts[c] = [nx, ny, nz];
      }
    }

    for (let c = 0; c <= N_RING; c++) {
      const pt = ringPts[c % N_RING];
      row[c] = addVert(pt[0], pt[1], pt[2], c / N_RING, lerp(0.66, 0.78, t));
    }
    lowerBodiceGrid.push(row);
  }

  {
    const bustRow = N_LBOD - 1;
    for (let c = 0; c <= N_RING; c++) {
      const th = ringAngle(c % N_RING, FRONT_HALF_ARMPIT, BACK_HALF_ARMPIT);
      const frontMask = 1.0 - smoothstep(0.42, 0.88, Math.abs(normalizeAngle(th)));
      if (frontMask <= 1e-3) continue;
      const zW = positions[lowerBodiceGrid[0][c] * 3 + 2];
      const zB = positions[lowerBodiceGrid[bustRow][c] * 3 + 2];
      for (let r = 1; r < bustRow; r++) {
        const t = r / bustRow;
        const vi = lowerBodiceGrid[r][c] * 3;
        const zStraight = lerp(zW, zB, Math.pow(t, 0.85));
        if (zStraight > positions[vi + 2]) {
          positions[vi + 2] = lerp(positions[vi + 2], zStraight, frontMask * 0.92);
        }
      }
    }
  }

  for (let r = 0; r < N_LBOD; r++) {
    for (let c = 0; c < N_RING; c++) {
      pushQuad(indices, lowerBodiceGrid[r][c], lowerBodiceGrid[r][c + 1], lowerBodiceGrid[r + 1][c], lowerBodiceGrid[r + 1][c + 1]);
    }
  }

  // Part 2: Mock-Neck Collar
  const N_COLLAR = 4;
  const collarGrid: Int32Array[] = [];

  function evalCollarBase(th: number) {
    const ySeed = Y_COLLAR_BASE + 0.012 * (0.5 - 0.5 * Math.cos(th));
    const sx = Math.sin(th) * 0.064;
    const sz = -0.079 + Math.cos(th) * 0.064;
    const hit = bodyField.shrinkWrapUpperBody(sx, ySeed, sz, 0.0044, { excludeArms: true, excludeChin: true });
    if (hit.hit) {
      return { x: hit.x, y: lerp(ySeed, hit.y, 0.35), z: hit.z, nx: hit.nx, ny: hit.ny, nz: hit.nz };
    }
    return { x: sx, y: ySeed, z: sz, nx: Math.sin(th), ny: 0, nz: Math.cos(th) };
  }

  for (let r = 0; r <= N_COLLAR; r++) {
    const t = r / N_COLLAR;
    const offset = r === N_COLLAR ? 0.0020 : r === N_COLLAR - 1 ? 0.0028 : lerp(0.0044, 0.0032, t);
    const czSeed = lerp(-0.079, -0.068, t);
    const rSeed = lerp(0.064, 0.056, t);
    const row = new Int32Array(N_RING + 1);
    const ringPts: Array<[number, number, number]> = new Array(N_RING);

    for (let c = 0; c < N_RING; c++) {
      const th = ringAngle(c, FRONT_HALF_COLLAR, BACK_HALF_COLLAR);
      const ySeed = lerp(Y_COLLAR_BASE, Y_COLLAR_TOP, t) + 0.012 * (0.5 - 0.5 * Math.cos(th)) * (1.0 - 0.55 * t);
      if (r === 0) {
        const cb = evalCollarBase(th);
        ringPts[c] = [cb.x, cb.y, cb.z];
      } else {
        const sx = Math.sin(th) * rSeed;
        const sz = czSeed + Math.cos(th) * rSeed;
        const hit = bodyField.shrinkWrapUpperBody(sx, ySeed, sz, offset, { excludeArms: true, excludeChin: true });
        ringPts[c] = hit.hit ? [hit.x, lerp(ySeed, hit.y, 0.20), hit.z] : [sx, ySeed, sz];
      }
    }

    for (let pass = 0; pass < 2; pass++) {
      const prevPts = ringPts.map((p): [number, number, number] => [p[0], p[1], p[2]]);
      for (let c = 0; c < N_RING; c++) {
        const cm = (c - 1 + N_RING) % N_RING;
        const cp = (c + 1) % N_RING;
        for (let k = 0; k < 3; k++) {
          ringPts[c][k] = 0.25 * prevPts[cm][k] + 0.5 * prevPts[c][k] + 0.25 * prevPts[cp][k];
        }
        const check = bodyField.shrinkWrapUpperBody(ringPts[c][0], ringPts[c][1], ringPts[c][2], offset, { excludeArms: true, excludeChin: true });
        if (check.hit && check.signedDist < offset) {
          ringPts[c][0] = check.x;
          ringPts[c][2] = check.z;
        }
      }
    }

    for (let c = 0; c <= N_RING; c++) {
      const pt = ringPts[c % N_RING];
      row[c] = addVert(pt[0], pt[1], pt[2], c / N_RING, lerp(0.92, 0.995, t));
    }
    collarGrid.push(row);
  }

  for (let r = 0; r < N_COLLAR; r++) {
    for (let c = 0; c < N_RING; c++) {
      pushQuad(indices, collarGrid[r][c], collarGrid[r][c + 1], collarGrid[r + 1][c], collarGrid[r + 1][c + 1]);
    }
  }

  function sampleWeldedCollarBase(th: number) {
    let bestC = 0, bestDiff = Infinity;
    for (let c = 0; c < N_RING; c++) {
      const cTh = ringAngle(c, FRONT_HALF_COLLAR, BACK_HALF_COLLAR);
      const d = Math.abs(normalizeAngle(cTh - th));
      if (d < bestDiff) { bestDiff = d; bestC = c; }
    }
    const cNext = (bestC + 1) % N_RING;
    const cPrev = (bestC - 1 + N_RING) % N_RING;
    const th0 = ringAngle(bestC, FRONT_HALF_COLLAR, BACK_HALF_COLLAR);
    const dNext = Math.abs(normalizeAngle(ringAngle(cNext, FRONT_HALF_COLLAR, BACK_HALF_COLLAR) - th));
    const dPrev = Math.abs(normalizeAngle(ringAngle(cPrev, FRONT_HALF_COLLAR, BACK_HALF_COLLAR) - th));
    const c1 = dNext < dPrev ? cNext : cPrev;
    const th1 = ringAngle(c1, FRONT_HALF_COLLAR, BACK_HALF_COLLAR);
    const span = Math.max(1e-5, Math.abs(normalizeAngle(th1 - th0)));
    const alpha = clamp(Math.abs(normalizeAngle(th - th0)) / span, 0, 1);
    const i0 = collarGrid[1][bestC] * 3;
    const i1 = collarGrid[1][c1] * 3;
    const x = lerp(positions[i0], positions[i1], alpha);
    const y = lerp(positions[i0 + 1], positions[i1 + 1], alpha);
    const z = lerp(positions[i0 + 2], positions[i1 + 2], alpha);
    // Attach cape cleanly on the EXTERIOR of the mock-neck collar base (+7-8 mm outside gown collar)
    const hit = bodyField.shrinkWrapUpperBody(x, y, z, 0.0165, { excludeArms: true, excludeChin: true });
    return {
      x: hit.hit ? hit.x : x,
      y: hit.hit ? lerp(y, hit.y, 0.25) : y,
      z: hit.hit ? hit.z : z,
      nx: hit.hit ? hit.nx : Math.sin(th),
      ny: hit.hit ? hit.ny : 0,
      nz: hit.hit ? hit.nz : Math.cos(th),
    };
  }

  // Part 3: Front & Back Diagonal Halter Panels
  const N_UBOD = 10;
  const frontHalterGrid: Int32Array[] = [];
  for (let r = 0; r <= N_UBOD; r++) {
    if (r === 0) {
      const row = new Int32Array(N_FRONT + 1);
      for (let i = 0; i <= N_FRONT; i++) row[i] = lowerBodiceGrid[N_LBOD][i];
      frontHalterGrid.push(row);
      continue;
    }
    if (r === N_UBOD) {
      const row = new Int32Array(N_FRONT + 1);
      for (let i = 0; i <= N_FRONT; i++) row[i] = collarGrid[0][i];
      frontHalterGrid.push(row);
      continue;
    }
    const t = r / N_UBOD;
    const row = new Int32Array(N_FRONT + 1);
    for (let i = 0; i <= N_FRONT; i++) {
      const vBotIdx = lowerBodiceGrid[N_LBOD][i];
      const vTopIdx = collarGrid[0][i];
      const bx = positions[vBotIdx * 3], by = positions[vBotIdx * 3 + 1], bz = positions[vBotIdx * 3 + 2];
      const tx = positions[vTopIdx * 3], ty = positions[vTopIdx * 3 + 1], tz = positions[vTopIdx * 3 + 2];
      const y = lerp(by, ty, t);
      const edgeNorm = Math.abs((i / N_FRONT) * 2 - 1);
      let x = lerp(bx, tx, Math.pow(t, 0.90));
      let z = lerp(bz, tz, t);

      const [cx, cz] = bodyField.sampleCenter(y);
      const th = Math.atan2(x - cx, Math.max(0.01, z - cz));
      const rBody = bodyField.sampleTrunkRadius(y, th);
      const rMin = rBody + lerp(0.0076, 0.0056, t);
      const curR = Math.hypot(x - cx, z - cz);
      if (curR < rMin && curR > 1e-4) {
        const push = rMin / curR;
        z = cz + (z - cz) * push;
        x = lerp(x, cx + (x - cx) * push, 0.30 * (1 - 0.5 * edgeNorm));
      }

      const wrapStrength = smoothstep(0.04, 0.55, t) * lerp(0.80, 1.0, edgeNorm) + smoothstep(0.45, 0.90, t) * 0.25;
      const targetClear = lerp(0.0072, 0.0054, t);
      const hit = bodyField.shrinkWrapUpperBody(x, y, z, targetClear, { excludeArms: true, excludeChin: true });
      if (hit.hit) {
        const w = clamp(wrapStrength, 0, 1);
        if (hit.z < z || t > 0.25) z = lerp(z, hit.z, w);
        if (hit.signedDist < targetClear * 0.90) { x = hit.x; z = hit.z; }
      }
      row[i] = addVert(x, y, z, i / N_RING, lerp(0.78, 0.92, t));
    }
    frontHalterGrid.push(row);
  }
  // Smooth vertical seam across lowerBodiceGrid[N_LBOD-1..N_LBOD] -> frontHalterGrid[1..3]
  // so there is zero concave horizontal step across the bust line.
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i <= N_FRONT; i++) {
      const chain: number[] = [
        lowerBodiceGrid[N_LBOD - 2][i],
        lowerBodiceGrid[N_LBOD - 1][i],
        lowerBodiceGrid[N_LBOD][i],
        frontHalterGrid[1][i],
        frontHalterGrid[2][i],
        frontHalterGrid[3][i],
      ];
      const zCopy = chain.map((idx) => positions[idx * 3 + 2]);
      for (let k = 1; k < chain.length - 1; k++) {
        const idx = chain[k];
        const zAvg = 0.25 * zCopy[k - 1] + 0.5 * zCopy[k] + 0.25 * zCopy[k + 1];
        const chk = bodyField.shrinkWrapUpperBody(
          positions[idx * 3],
          positions[idx * 3 + 1],
          zAvg,
          0.0066,
          { excludeArms: true, excludeChin: true },
        );
        positions[idx * 3 + 2] = chk.hit && chk.signedDist < 0.0066 ? Math.max(zAvg, chk.z) : zAvg;
      }
    }
  }
  for (let r = 0; r < N_UBOD; r++) {
    for (let i = 0; i < N_FRONT; i++) {
      pushQuad(indices, frontHalterGrid[r][i], frontHalterGrid[r][i + 1], frontHalterGrid[r + 1][i], frontHalterGrid[r + 1][i + 1]);
    }
  }

  const BACK_START = N_FRONT + N_SIDE;
  const backHalterGrid: Int32Array[] = [];
  for (let r = 0; r <= N_UBOD; r++) {
    if (r === 0) {
      const row = new Int32Array(N_BACK + 1);
      for (let i = 0; i <= N_BACK; i++) row[i] = lowerBodiceGrid[N_LBOD][BACK_START + i];
      backHalterGrid.push(row);
      continue;
    }
    if (r === N_UBOD) {
      const row = new Int32Array(N_BACK + 1);
      for (let i = 0; i <= N_BACK; i++) row[i] = collarGrid[0][BACK_START + i];
      backHalterGrid.push(row);
      continue;
    }
    const t = r / N_UBOD;
    const row = new Int32Array(N_BACK + 1);
    for (let i = 0; i <= N_BACK; i++) {
      const vBotIdx = lowerBodiceGrid[N_LBOD][BACK_START + i];
      const vTopIdx = collarGrid[0][BACK_START + i];
      const bx = positions[vBotIdx * 3], by = positions[vBotIdx * 3 + 1], bz = positions[vBotIdx * 3 + 2];
      const tx = positions[vTopIdx * 3], ty = positions[vTopIdx * 3 + 1], tz = positions[vTopIdx * 3 + 2];
      const y = lerp(by, ty, t);
      let x = lerp(bx, tx, Math.pow(t, 0.92));
      let z = lerp(bz, tz, t);

      const [cx, cz] = bodyField.sampleCenter(y);
      const th = Math.atan2(x - cx, z - cz);
      const rBody = bodyField.sampleTrunkRadius(y, th);
      const rMin = rBody + lerp(0.0078, 0.0058, t);
      const curR = Math.hypot(x - cx, z - cz);
      if (curR < rMin && curR > 1e-4) {
        const push = rMin / curR;
        z = cz + (z - cz) * push;
        x = lerp(x, cx + (x - cx) * push, 0.30);
      }

      const wrapBack = smoothstep(0.08, 0.65, t);
      const backClear = lerp(0.0074, 0.0056, t);
      const hit = bodyField.shrinkWrapUpperBody(x, y, z, backClear, { excludeArms: true, excludeChin: true });
      if (hit.hit) {
        z = lerp(z, hit.z, wrapBack * 0.96);
        if (hit.signedDist < backClear * 0.95) { x = hit.x; z = hit.z; }
      }
      row[i] = addVert(x, y, z, (BACK_START + i) / N_RING, lerp(0.78, 0.92, t));
    }
    backHalterGrid.push(row);
  }
  for (let r = 0; r < N_UBOD; r++) {
    for (let i = 0; i < N_BACK; i++) {
      pushQuad(indices, backHalterGrid[r][i], backHalterGrid[r][i + 1], backHalterGrid[r + 1][i], backHalterGrid[r + 1][i + 1]);
    }
  }

  // Part 4: Bias-Cut A-Line Satin Skirt with High Front-Left Thigh Slit
  const N_HIP_ROWS = 10;
  const N_LOWER_ROWS = 18;
  const N_SKIRT = N_HIP_ROWS + N_LOWER_ROWS;
  const skirtRows: Int32Array[] = [];

  for (let r = 0; r <= N_SKIRT; r++) {
    if (r === 0) {
      const row = new Int32Array(N_RING + 1);
      for (let k = 0; k <= N_RING; k++) {
        const srcIdx = lowerBodiceGrid[0][(SLIT_COL + k) % N_RING];
        row[k] = addVert(positions[srcIdx * 3], positions[srcIdx * 3 + 1], positions[srcIdx * 3 + 2], k / N_RING, 0.66);
      }
      skirtRows.push(row);
      continue;
    }

    const isSlitOpen = r > N_HIP_ROWS;
    const tTotal = r / N_SKIRT;
    const tHip = clamp(r / N_HIP_ROWS, 0, 1);
    const tSlit = isSlitOpen ? (r - N_HIP_ROWS) / N_LOWER_ROWS : 0;
    const y = r <= N_HIP_ROWS
      ? lerp(Y_WAIST, Y_SLIT_APEX, tHip)
      : lerp(Y_SLIT_APEX, 0.022, Math.pow(tSlit, 0.96));

    const [cxBody, czBody] = bodyField.sampleCenter(Math.max(y, 0.12));
    const cx = lerp(cxBody, 0.0, smoothstep(0.95, 0.35, y));
    const cz = lerp(czBody, -0.036, smoothstep(0.95, 0.25, y));
    const slitOpenBase = isSlitOpen ? 0.135 * Math.pow(smoothstep(0.0, 0.55, tSlit), 0.76) : 0.0;

    const row = new Int32Array(N_RING + 1);
    const kMax = isSlitOpen ? N_RING : N_RING - 1;

    for (let k = 0; k <= kMax; k++) {
      const col = (SLIT_COL + k) % N_RING;
      const baseTh = ringAngle(col, FRONT_HALF_ARMPIT, BACK_HALF_ARMPIT);
      const slitAlign = -0.065 * smoothstep(Y_SLIT_APEX, 0.05, y);
      let th = baseTh + slitAlign * smoothstep(0.75, 0.0, Math.abs(normalizeAngle(baseTh - 0.62)));

      if (isSlitOpen) {
        const distLat = k / N_RING;
        const distMed = (N_RING - k) / N_RING;
        th += Math.exp(-distLat * 10.5) * slitOpenBase * 1.28 - Math.exp(-distMed * 10.5) * slitOpenBase * 0.56;
      }

      const rBody = bodyField.sampleTrunkRadius(Math.max(y, 0.04), th);
      const hipY = 0.94;
      const rHipCurve = bodyField.sampleTrunkRadius(hipY, th) + 0.015;
      const belowHipT = smoothstep(hipY, 0.0, y);

      const bellRx = lerp(0.194, 0.370, Math.pow(belowHipT, 1.04));
      const bellRzFront = lerp(0.126, 0.272, Math.pow(belowHipT, 1.04));
      const bellRzBack = lerp(0.152, 0.355, Math.pow(belowHipT, 1.06));
      const bellRz = Math.cos(th) >= 0 ? bellRzFront : bellRzBack;
      const rBell = (bellRx * bellRz) / Math.hypot(bellRz * Math.sin(th), bellRx * Math.cos(th));

      const foldGrow = Math.pow(smoothstep(0.92, 0.02, y), 1.28);
      const frontUpperCalm =
        1.0 - 0.68 * Math.exp(-Math.pow(normalizeAngle(th - 0.05) / 0.48, 2)) * (1 - smoothstep(0.58, 0.05, y));
      const foldWave =
        0.028 * Math.sin(th * 6.0 + 0.55) +
        0.020 * Math.sin(th * 9.0 - 1.15) +
        0.012 * Math.cos(th * 13.0 + 0.25);
      const foldAmp = foldWave * foldGrow * frontUpperCalm;

      const poolT = smoothstep(0.085, 0.022, y);
      const crestPositive = Math.max(0.0, foldWave / 0.048);
      const poolOut = (0.006 + 0.022 * crestPositive) * poolT * poolT;
      const hemRippleY = 0.010 * poolT * (0.45 + 0.55 * Math.sin(th * 7.0 + 0.25));

      // Smooth radial transition from tight shrink-wrapped waist (+7.2 mm) into loose A-line skirt (+24 mm)
      const waistEase = smoothstep(0.0, 0.50, tHip);
      const fittedR = rBody + lerp(0.0072, 0.024, waistEase);
      const yokeToALine = smoothstep(1.02, 0.85, y);
      const aLineBase = Math.max(rHipCurve * lerp(1.01, 1.03, belowHipT), rBell);
      let rad = lerp(fittedR, aLineBase, yokeToALine) + foldAmp + poolOut;

      const minClear = lerp(0.0072, 0.024, smoothstep(0.0, 0.45, tHip));
      rad = Math.max(rad, rBody + minClear);
      if (isSlitOpen && (k === 0 || k === N_RING)) rad += 0.004 * smoothstep(0.0, 0.6, tSlit);

      row[k] = addVert(cx + Math.sin(th) * rad, Math.max(0.018, y + hemRippleY), cz + Math.cos(th) * rad, k / N_RING, lerp(0.66, 0.0, tTotal));
    }

    if (!isSlitOpen) {
      const v0 = row[0] * 3;
      row[N_RING] = addVert(positions[v0], positions[v0 + 1], positions[v0 + 2], 1.0, lerp(0.66, 0.0, tTotal));
    }
    skirtRows.push(row);
  }

  for (let r = 0; r < N_SKIRT; r++) {
    for (let k = 0; k < N_RING; k++) {
      pushQuad(indices, skirtRows[r + 1][k], skirtRows[r + 1][k + 1], skirtRows[r][k], skirtRows[r][k + 1]);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  weldSeamNormals(geometry);

  return {
    geometry,
    meta: {
      restPositions: new Float32Array(positions),
      evalCollarBase: sampleWeldedCollarBase,
    },
  };
}

function buildGownRadialEnvelope(bodyField: BodyField, gownPositions: Float32Array): (y: number, theta: number) => number {
  const NY = 64, NT = 64;
  const Y_MIN = 0.0, Y_MAX = 1.50;
  const dy = (Y_MAX - Y_MIN) / (NY - 1);
  const grid = new Float32Array(NY * NT);
  const gCount = gownPositions.length / 3;

  for (let i = 0; i < gCount; i++) {
    const gx = gownPositions[i * 3 + 0];
    const gy = gownPositions[i * 3 + 1];
    const gz = gownPositions[i * 3 + 2];
    const iy = clamp(Math.round((gy - Y_MIN) / dy), 0, NY - 1);
    const [cx, cz] = bodyField.sampleCenter(clamp(gy, 0.04, 1.48));
    const r = Math.hypot(gx - cx, gz - cz);
    const th = Math.atan2(gx - cx, gz - cz);
    const it = ((Math.round(((th + Math.PI) / TAU) * NT) % NT) + NT) % NT;
    for (let ky = -1; ky <= 1; ky++) {
      const jy = clamp(iy + ky, 0, NY - 1);
      for (let kt = -1; kt <= 1; kt++) {
        const jt = (it + kt + NT) % NT;
        if (r > grid[jy * NT + jt]) grid[jy * NT + jt] = r;
      }
    }
  }

  const smooth = new Float32Array(grid);
  for (let p = 0; p < 3; p++) {
    const dst = new Float32Array(NY * NT);
    for (let iy = 0; iy < NY; iy++) {
      for (let it = 0; it < NT; it++) {
        let acc = 0, w = 0;
        for (let ky = -1; ky <= 1; ky++) {
          const jy = clamp(iy + ky, 0, NY - 1);
          for (let kt = -2; kt <= 2; kt++) {
            const jt = (it + kt + NT) % NT;
            const wt = (2 - Math.abs(ky)) * (3 - Math.abs(kt));
            acc += smooth[jy * NT + jt] * wt;
            w += wt;
          }
        }
        dst[iy * NT + it] = Math.max(acc / w, grid[iy * NT + it]);
      }
    }
    smooth.set(dst);
  }

  return function sampleGownEnvelope(y: number, theta: number): number {
    const fy = clamp((y - Y_MIN) / dy, 0, NY - 1);
    const iy0 = Math.floor(fy), iy1 = Math.min(NY - 1, iy0 + 1), ty = fy - iy0;
    const nt = ((normalizeAngle(theta) + Math.PI) / TAU) * NT;
    const it0 = ((Math.floor(nt) % NT) + NT) % NT, it1 = (it0 + 1) % NT, tt = nt - Math.floor(nt);
    return lerp(
      lerp(smooth[iy0 * NT + it0], smooth[iy0 * NT + it1], tt),
      lerp(smooth[iy1 * NT + it0], smooth[iy1 * NT + it1], tt),
      ty,
    );
  };
}

export function buildChiffonCapeGeometry(
  bodyField: BodyField,
  gownPositions: Float32Array,
  evalCollarBase: CollarSampler,
): { geometry: THREE.BufferGeometry; meta: { stride: number } } {
  const N_U = 20;
  const N_V = 26;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const FRONT_GAP_COLLAR = 1.54;
  const sampleGownEnv = buildGownRadialEnvelope(bodyField, gownPositions);

  const collarPts: Array<[number, number, number]> = new Array(N_U + 1);
  for (let iu = 0; iu <= N_U; iu++) {
    const u = iu / N_U;
    const s = (u - 0.5) * 2.0;
    const thCollar = Math.PI - s * (Math.PI - FRONT_GAP_COLLAR);
    const cb = evalCollarBase(thCollar);
    collarPts[iu] = [cb.x, cb.y, cb.z];
  }

  const HEM_HALF_W = 0.64;
  const HEM_EDGE_Z = -0.180;
  const HEM_BACK_Z = -0.500;
  const HEM_Y = 0.006;

  const [rcx, rcy] = collarPts[0];
  const [lcx, lcy] = collarPts[N_U];

  for (let iv = 0; iv <= N_V; iv++) {
    const vLin = iv / N_V;
    const v = 0.45 * vLin + 0.55 * vLin * vLin;
    const xRightEdge = lerp(rcx, -HEM_HALF_W, v);
    const xLeftEdge = lerp(lcx, HEM_HALF_W, v);

    for (let iu = 0; iu <= N_U; iu++) {
      const u = iu / N_U;
      const s = (u - 0.5) * 2.0;
      const absS = Math.abs(s);
      const signS = s < 0 ? -1 : 1;

      const [x0, y0, z0] = collarPts[iu];
      const backW = Math.cos(absS * Math.PI * 0.5);
      const sideW = Math.sin(absS * Math.PI * 0.5);

      let x = iv === 0 ? x0 : lerp(xRightEdge, xLeftEdge, u);
      const z1 = lerp(HEM_EDGE_Z, HEM_BACK_Z, backW);
      let y = lerp(y0, HEM_Y, v);

      const rearArcZ = lerp(-0.145, -0.195, backW);
      const zTransition = smoothstep(0.0, 0.14, v);
      const zLine = lerp(z0, z1, v);
      let z = lerp(zLine, Math.min(zLine, lerp(rearArcZ, z1, v)), zTransition);

      if (iu === 0) {
        x = lerp(rcx, -HEM_HALF_W, v);
        y = lerp(rcy, HEM_Y, v);
      } else if (iu === N_U) {
        x = lerp(lcx, HEM_HALF_W, v);
        y = lerp(lcy, HEM_Y, v);
      } else {
        const pleatGrow = Math.pow(smoothstep(0.14, 0.94, v), 1.25);
        const edgeStraighten = 1.0 - smoothstep(0.75, 1.0, absS);
        const pleat =
          (0.008 * Math.sin(s * Math.PI * 6.0) +
            0.004 * Math.cos(s * Math.PI * 11.0 + 0.5) +
            0.003 * Math.sin(s * Math.PI * 4.0 - 0.3)) *
          edgeStraighten;

        const nxA = signS * sideW;
        const nzA = -backW;
        const nLen = Math.hypot(nxA, nzA) || 1;
        x += (nxA / nLen) * pleat * pleatGrow;
        z += (nzA / nLen) * pleat * pleatGrow;

        const hemT = smoothstep(0.90, 1.0, v);
        y = Math.max(0.005, y + 0.010 * hemT * (0.5 + 0.5 * Math.sin(s * Math.PI * 9.0 + 0.3)) * edgeStraighten);

        if (iv >= 1) {
          const [cx, cz] = bodyField.sampleCenter(clamp(y, 0.04, 1.48));
          const curTh = Math.atan2(x - cx, z - cz);
          const rTrunk = bodyField.sampleTrunkRadius(clamp(y, 0.04, 1.48), curTh);
          const rGown = sampleGownEnv(y, curTh);
          const minR = Math.max(rTrunk, rGown) + lerp(0.014, 0.022, smoothstep(0.0, 0.14, v));
          const curR = Math.hypot(x - cx, z - cz);
          if (curR < minR && curR > 1e-4) {
            const dx = x - cx;
            const needDz = Math.sqrt(Math.max(0, minR * minR - dx * dx));
            const targetZ = cz - needDz;
            if (targetZ < z) {
              z = lerp(z, targetZ, smoothstep(0.0, 0.045, v));
            }
          }
        }
      }

      if (iv >= 1 && y > 1.15 && y < 1.50) {
        const minOff = iv === 1 ? 0.016 : lerp(0.018, 0.022, smoothstep(0.01, 0.08, v));
        const chk = bodyField.shrinkWrapUpperBody(x, y, z, minOff, { excludeArms: false, excludeChin: true });
        if (chk.hit && chk.signedDist < minOff) {
          z -= (minOff - chk.signedDist) * 1.15;
        }
      }

      positions.push(x, y, z);
      uvs.push(u, 1.0 - v);
    }
  }

  const stride = N_U + 1;
  const totalCapeVerts = (N_V + 1) * stride;
  const vertPush = new Float32Array(totalCapeVerts);
  const samples: ReadonlyArray<[number, number, number, number]> = [
    [0.25, 0.25, 0.25, 0.25],
    [0.5, 0.0, 0.5, 0.0],
    [0.0, 0.5, 0.0, 0.5],
  ];
  for (let iter = 0; iter < 3; iter++) {
    vertPush.fill(0);
    for (let iv = 0; iv <= 16; iv++) {
      const targetClear = iv === 0 ? 0.015 : 0.018;
      for (let iu = 0; iu < N_U; iu++) {
        const a = iv * stride + iu;
        const b = a + 1;
        const c = (iv + 1) * stride + iu;
        const d = c + 1;
        for (const [wa, wb, wc, wd] of samples) {
          const mx = wa * positions[a * 3] + wb * positions[b * 3] + wc * positions[c * 3] + wd * positions[d * 3];
          const my = wa * positions[a * 3 + 1] + wb * positions[b * 3 + 1] + wc * positions[c * 3 + 1] + wd * positions[d * 3 + 1];
          const mz = wa * positions[a * 3 + 2] + wb * positions[b * 3 + 2] + wc * positions[c * 3 + 2] + wd * positions[d * 3 + 2];
          const chk = bodyField.shrinkWrapUpperBody(mx, my, mz, targetClear, { excludeArms: false, excludeChin: true });
          if (chk.hit && chk.signedDist < targetClear) {
            const push = Math.min(0.015, (targetClear - chk.signedDist) * 1.05);
            const moveVerts = iv === 0 ? [c, d] : [a, b, c, d];
            for (const vi of moveVerts) {
              if (push > vertPush[vi]) vertPush[vi] = push;
            }
          }
        }
      }
    }
    for (let vi = stride; vi < totalCapeVerts; vi++) {
      if (vertPush[vi] > 0) positions[vi * 3 + 2] -= vertPush[vi];
    }
  }

  for (let pass = 0; pass < 3; pass++) {
    const src = new Float32Array(positions);
    for (let iv = 1; iv <= 14; iv++) {
      for (let iu = 0; iu <= N_U; iu++) {
        const vi = iv * stride + iu;
        const up = (iv - 1) * stride + iu;
        const dn = (iv + 1) * stride + iu;
        let nz: number;
        if (iu === 0 || iu === N_U) {
          nz = lerp(src[vi * 3 + 2], 0.5 * (src[up * 3 + 2] + src[dn * 3 + 2]), 0.5);
        } else {
          const lt = iv * stride + (iu - 1);
          const rt = iv * stride + (iu + 1);
          nz = lerp(src[vi * 3 + 2], 0.25 * (src[up * 3 + 2] + src[dn * 3 + 2] + src[lt * 3 + 2] + src[rt * 3 + 2]), 0.45);
        }
        const chk = bodyField.shrinkWrapUpperBody(positions[vi * 3], positions[vi * 3 + 1], nz, 0.015, { excludeArms: false, excludeChin: true });
        if (!chk.hit || chk.signedDist >= 0.015) positions[vi * 3 + 2] = nz;
      }
    }
  }

  for (let iv = 0; iv < N_V; iv++) {
    for (let iu = 0; iu < N_U; iu++) {
      const a = iv * stride + iu;
      const b = a + 1;
      const c = (iv + 1) * stride + iu;
      const d = c + 1;
      pushQuad(indices, a, b, c, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  return { geometry, meta: { stride } };
}

export interface CoutureDress {
  readonly group: THREE.Group;
  readonly gownMesh: THREE.Mesh;
  readonly capeMesh: THREE.Mesh;
  readonly capeStride: number;
  readonly materials: DressMaterials;
  dispose(): void;
}

export function createCoutureDress(dancer: DancerRig): CoutureDress {
  dancer.setStaticPose(true);
  applyReferenceAPose(dancer);

  const bodyField = buildPosedBodyField(dancer);
  const gown = buildSatinGownGeometry(bodyField);
  const cape = buildChiffonCapeGeometry(bodyField, gown.meta.restPositions, gown.meta.evalCollarBase);
  const materials = createDressMaterials();

  const group = new THREE.Group();
  group.name = 'CoutureDress';

  const gownMesh = new THREE.Mesh(gown.geometry, materials.satinMaterial);
  gownMesh.name = 'SatinGown';
  gownMesh.castShadow = true;
  gownMesh.receiveShadow = true;
  gownMesh.renderOrder = 1;
  gownMesh.frustumCulled = false;
  group.add(gownMesh);

  const capeMesh = new THREE.Mesh(cape.geometry, materials.chiffonMaterial);
  capeMesh.name = 'ChiffonCape';
  capeMesh.castShadow = false;
  capeMesh.receiveShadow = true;
  capeMesh.renderOrder = 2;
  capeMesh.frustumCulled = false;
  group.add(capeMesh);

  dancer.root.add(group);

  return {
    group,
    gownMesh,
    capeMesh,
    capeStride: cape.meta.stride,
    materials,
    dispose() {
      gown.geometry.dispose();
      cape.geometry.dispose();
      materials.dispose();
    },
  };
}

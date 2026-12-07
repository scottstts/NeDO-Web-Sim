/**
 * Procedural mesh generators for cloth grids, layered cloth sheets,
 * Kuhn-split tetrahedral boxes, and tetrahedral spheres (strictly positive volumes).
 */

import type { Vec3Tuple } from '../types.ts';

export interface ClothGridMesh {
  readonly positions: Float32Array;
  readonly triangles: Uint32Array;
  readonly uvs: Float32Array;
  readonly vertexCount: number;
  readonly triangleCount: number;
}

export interface TetMeshData {
  readonly positions: Float32Array;
  readonly tetrahedra: Uint32Array;
  readonly vertexCount: number;
  readonly tetCount: number;
}

/**
 * Create a subdivided horizontal (XZ) or vertical (XY) rectangular cloth grid with UVs.
 */
export function createClothGrid(options?: {
  width?: number;
  height?: number;
  segmentsX?: number;
  segmentsY?: number;
  center?: Vec3Tuple;
  orientation?: 'xz' | 'xy';
  rotationY?: number;
}): ClothGridMesh {
  const width = options?.width ?? 1.0;
  const height = options?.height ?? 1.0;
  const segX = Math.max(1, Math.floor(options?.segmentsX ?? 20));
  const segY = Math.max(1, Math.floor(options?.segmentsY ?? 20));
  const [cx, cy, cz] = options?.center ?? [0, 0.5, 0];
  const orient = options?.orientation ?? 'xz';
  const rotY = options?.rotationY ?? 0;
  const cosY = Math.cos(rotY);
  const sinY = Math.sin(rotY);

  const nx = segX + 1;
  const ny = segY + 1;
  const vertexCount = nx * ny;
  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);

  for (let j = 0; j < ny; j++) {
    const v = j / segY;
    for (let i = 0; i < nx; i++) {
      const u = i / segX;
      const idx = j * nx + i;
      const lx = (u - 0.5) * width;
      const ly = orient === 'xy' ? (0.5 - v) * height : 0;
      const lz = orient === 'xz' ? (v - 0.5) * height : 0;

      const rx = lx * cosY + lz * sinY;
      const rz = -lx * sinY + lz * cosY;

      positions[idx * 3] = cx + rx;
      positions[idx * 3 + 1] = cy + ly;
      positions[idx * 3 + 2] = cz + rz;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = 1 - v;
    }
  }

  const triangleCount = segX * segY * 2;
  const triangles = new Uint32Array(triangleCount * 3);
  let t = 0;
  for (let j = 0; j < segY; j++) {
    for (let i = 0; i < segX; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      // Alternating diagonal improves isotropy
      if ((i + j) % 2 === 0) {
        triangles[t++] = a; triangles[t++] = c; triangles[t++] = d;
        triangles[t++] = a; triangles[t++] = d; triangles[t++] = b;
      } else {
        triangles[t++] = a; triangles[t++] = c; triangles[t++] = b;
        triangles[t++] = b; triangles[t++] = c; triangles[t++] = d;
      }
    }
  }

  return { positions, triangles, uvs, vertexCount, triangleCount };
}

/**
 * Create a Kuhn-split tetrahedral cuboid (6 tetrahedra per cell) with guaranteed positive volumes.
 */
export function createTetBox(options?: {
  size?: Vec3Tuple;
  cells?: readonly [number, number, number];
  center?: Vec3Tuple;
}): TetMeshData {
  const [sx, sy, sz] = options?.size ?? [0.3, 0.3, 0.3];
  const [nx, ny, nz] = options?.cells ?? [4, 4, 4];
  const [cx, cy, cz] = options?.center ?? [0, 0.5, 0];

  const vx = nx + 1;
  const vy = ny + 1;
  const vz = nz + 1;
  const vertexCount = vx * vy * vz;
  const positions = new Float32Array(vertexCount * 3);

  const vid = (ix: number, iy: number, iz: number) => (ix * vy + iy) * vz + iz;

  for (let ix = 0; ix < vx; ix++) {
    const px = cx + (ix / nx - 0.5) * sx;
    for (let iy = 0; iy < vy; iy++) {
      const py = cy + (iy / ny - 0.5) * sy;
      for (let iz = 0; iz < vz; iz++) {
        const pz = cz + (iz / nz - 0.5) * sz;
        const id = vid(ix, iy, iz);
        positions[id * 3] = px;
        positions[id * 3 + 1] = py;
        positions[id * 3 + 2] = pz;
      }
    }
  }

  const orders: [number, number, number][] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ];

  const tetCount = nx * ny * nz * 6;
  const tetrahedra = new Uint32Array(tetCount * 4);
  let out = 0;

  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        for (const order of orders) {
          const c = [ix, iy, iz];
          const p0 = vid(c[0], c[1], c[2]);
          c[order[0]]++;
          const p1 = vid(c[0], c[1], c[2]);
          c[order[1]]++;
          const p2 = vid(c[0], c[1], c[2]);
          c[order[2]]++;
          const p3 = vid(c[0], c[1], c[2]);

          // Check orientation and ensure strictly positive signed volume
          const e1x = positions[p1 * 3] - positions[p0 * 3];
          const e1y = positions[p1 * 3 + 1] - positions[p0 * 3 + 1];
          const e1z = positions[p1 * 3 + 2] - positions[p0 * 3 + 2];
          const e2x = positions[p2 * 3] - positions[p0 * 3];
          const e2y = positions[p2 * 3 + 1] - positions[p0 * 3 + 1];
          const e2z = positions[p2 * 3 + 2] - positions[p0 * 3 + 2];
          const e3x = positions[p3 * 3] - positions[p0 * 3];
          const e3y = positions[p3 * 3 + 1] - positions[p0 * 3 + 1];
          const e3z = positions[p3 * 3 + 2] - positions[p0 * 3 + 2];
          const det =
            e1x * (e2y * e3z - e2z * e3y) +
            e1y * (e2z * e3x - e2x * e3z) +
            e1z * (e2x * e3y - e2y * e3x);

          if (det >= 0) {
            tetrahedra[out++] = p0;
            tetrahedra[out++] = p1;
            tetrahedra[out++] = p2;
            tetrahedra[out++] = p3;
          } else {
            tetrahedra[out++] = p0;
            tetrahedra[out++] = p2;
            tetrahedra[out++] = p1;
            tetrahedra[out++] = p3;
          }
        }
      }
    }
  }

  return { positions, tetrahedra, vertexCount, tetCount };
}

/**
 * Create a well-conditioned, strictly positive-volume tetrahedral sphere by mapping a
 * Kuhn-split cube via concentric cube-to-sphere projection (elliptical grid mapping).
 * Produces smooth isotropic boundary triangles and well-shaped interior tetrahedra.
 */
export function createTetSphere(options?: {
  radius?: number;
  resolution?: number;
  center?: Vec3Tuple;
}): TetMeshData {
  const radius = options?.radius ?? 0.15;
  const res = Math.max(2, Math.floor(options?.resolution ?? 6));
  const [cx, cy, cz] = options?.center ?? [0, 0.5, 0];

  const box = createTetBox({
    size: [2, 2, 2],
    cells: [res, res, res],
    center: [0, 0, 0],
  });

  const positions = new Float32Array(box.vertexCount * 3);
  for (let i = 0; i < box.vertexCount; i++) {
    const x = box.positions[i * 3];
    const y = box.positions[i * 3 + 1];
    const z = box.positions[i * 3 + 2];
    const x2 = x * x;
    const y2 = y * y;
    const z2 = z * z;
    // Nowell's smooth cube-to-ball mapping: maps [-1,1]^3 bijectively onto unit ball
    const sx = x * Math.sqrt(Math.max(0, 1 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3));
    const sy = y * Math.sqrt(Math.max(0, 1 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3));
    const sz = z * Math.sqrt(Math.max(0, 1 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3));
    positions[i * 3] = cx + sx * radius;
    positions[i * 3 + 1] = cy + sy * radius;
    positions[i * 3 + 2] = cz + sz * radius;
  }

  // Ensure positive orientation after smooth bijection
  const tetrahedra = new Uint32Array(box.tetrahedra);
  for (let t = 0; t < box.tetCount; t++) {
    const p0 = tetrahedra[t * 4];
    const p1 = tetrahedra[t * 4 + 1];
    const p2 = tetrahedra[t * 4 + 2];
    const p3 = tetrahedra[t * 4 + 3];
    const e1x = positions[p1 * 3] - positions[p0 * 3];
    const e1y = positions[p1 * 3 + 1] - positions[p0 * 3 + 1];
    const e1z = positions[p1 * 3 + 2] - positions[p0 * 3 + 2];
    const e2x = positions[p2 * 3] - positions[p0 * 3];
    const e2y = positions[p2 * 3 + 1] - positions[p0 * 3 + 1];
    const e2z = positions[p2 * 3 + 2] - positions[p0 * 3 + 2];
    const e3x = positions[p3 * 3] - positions[p0 * 3];
    const e3y = positions[p3 * 3 + 1] - positions[p0 * 3 + 1];
    const e3z = positions[p3 * 3 + 2] - positions[p0 * 3 + 2];
    const det =
      e1x * (e2y * e3z - e2z * e3y) +
      e1y * (e2z * e3x - e2x * e3z) +
      e1z * (e2x * e3y - e2y * e3x);
    if (det < 0) {
      tetrahedra[t * 4 + 1] = p2;
      tetrahedra[t * 4 + 2] = p1;
    }
  }

  return { positions, tetrahedra, vertexCount: box.vertexCount, tetCount: box.tetCount };
}

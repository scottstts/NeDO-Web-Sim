/**
 * Mesh topology preprocessing for cloth shells and tetrahedral soft bodies.
 * Matches upstream `zhojyu/nedo/nedo/model.py` and `nedo/collision/topology.py`.
 */

import { assertValidMesh, validateClothMesh, validateTetMesh } from './validate.ts';

export interface CSRGraph {
  /** Length = numNodes + 1. Row `i` spans `colIndices[rowPtr[i] .. rowPtr[i+1])`. */
  readonly rowPtr: Uint32Array;
  readonly colIndices: Uint32Array;
}

export interface ClothTopologyData {
  readonly numVertices: number;
  readonly numFaces: number;
  readonly numEdges: number;
  readonly numHinges: number;
  readonly faces: Uint32Array; // [numFaces * 3]
  readonly edges: Uint32Array; // [numEdges * 2], canonical (a < b) sorted
  readonly restEdgeLength: Float32Array; // [numEdges]
  readonly hinges: Uint32Array; // [numHinges * 4]: (opp0, opp1, shared0, shared1)
  readonly hingeRestLength: Float32Array; // [numHinges]
  readonly hingeRestAngle: Float32Array; // [numHinges] (0 unless preserveRestCurvature)
  readonly dmInv: Float32Array; // [numFaces * 4]: [dm00, dm01, dm10, dm11] row-major
  readonly faceArea: Float32Array; // [numFaces]
  readonly vertexArea: Float32Array; // [numVertices]
  /** Undirected mesh edges for NeDO GNN graph (equals `edges` for cloth). */
  readonly graphEdges: Uint32Array; // [numEdges * 2]
}

export interface TetTopologyData {
  readonly numVertices: number;
  readonly numTets: number;
  readonly numSurfaceFaces: number;
  readonly numSurfaceEdges: number;
  readonly tets: Uint32Array; // [numTets * 4]
  readonly tetDmInv: Float32Array; // [numTets * 9] row-major 3x3
  readonly tetVolume: Float32Array; // [numTets]
  readonly vertexVolume: Float32Array; // [numVertices]
  /** Boundary triangles with outward winding [numSurfaceFaces * 3]. */
  readonly surfaceFaces: Uint32Array;
  /** Unique boundary edges [numSurfaceEdges * 2]. */
  readonly surfaceEdges: Uint32Array;
  /** Unique surface vertex indices (subset of 0..numVertices-1). */
  readonly surfaceVertexIds: Uint32Array;
  /** Unique edges across all tetrahedra (6 per tet deduplicated) for NeDO GNN graph. */
  readonly graphEdges: Uint32Array; // [numGraphEdges * 2]
}

/**
 * Build CSR graph with undirected edges + self-loops (exact match to upstream `MeshGraph.build`).
 */
export function buildMeshGraphCSR(undirectedEdges: Uint32Array, numVertices: number): CSRGraph {
  const numEdges = undirectedEdges.length / 2;
  const counts = new Uint32Array(numVertices);
  // Self-loop for every vertex
  counts.fill(1);
  for (let e = 0; e < numEdges; e++) {
    const u = undirectedEdges[e * 2];
    const v = undirectedEdges[e * 2 + 1];
    counts[u]++;
    counts[v]++;
  }

  const rowPtr = new Uint32Array(numVertices + 1);
  for (let i = 0; i < numVertices; i++) {
    rowPtr[i + 1] = rowPtr[i] + counts[i];
  }

  const colIndices = new Uint32Array(rowPtr[numVertices]);
  const cursor = rowPtr.slice(0, numVertices);

  // Add undirected edges (u -> v and v -> u)
  for (let e = 0; e < numEdges; e++) {
    const u = undirectedEdges[e * 2];
    const v = undirectedEdges[e * 2 + 1];
    colIndices[cursor[v]++] = u;
    colIndices[cursor[u]++] = v;
  }
  // Add self-loops
  for (let i = 0; i < numVertices; i++) {
    colIndices[cursor[i]++] = i;
  }

  // Sort neighbors per row for cache coherence and determinism
  for (let i = 0; i < numVertices; i++) {
    colIndices.subarray(rowPtr[i], rowPtr[i + 1]).sort();
  }

  return { rowPtr, colIndices };
}

/**
 * Build static vertex-to-element-corner CSR for deterministic scatter-free gradient gathering.
 * Each entry in `colIndices` is a flat corner index `elemIndex * cornersPerElem + localCorner`.
 */
export function buildVertexToCornerCSR(
  elements: Uint32Array,
  cornersPerElem: number,
  numVertices: number,
): CSRGraph {
  const numElems = elements.length / cornersPerElem;
  const counts = new Uint32Array(numVertices);
  for (let i = 0; i < elements.length; i++) {
    counts[elements[i]]++;
  }
  const rowPtr = new Uint32Array(numVertices + 1);
  for (let v = 0; v < numVertices; v++) {
    rowPtr[v + 1] = rowPtr[v] + counts[v];
  }
  const colIndices = new Uint32Array(rowPtr[numVertices]);
  const cursor = rowPtr.slice(0, numVertices);
  for (let e = 0; e < numElems; e++) {
    const base = e * cornersPerElem;
    for (let c = 0; c < cornersPerElem; c++) {
      const v = elements[base + c];
      colIndices[cursor[v]++] = base + c;
    }
  }
  return { rowPtr, colIndices };
}

function computeDihedralAngle(
  pos: Float32Array,
  i0: number,
  i1: number,
  i2: number,
  i3: number,
): number {
  const x0x = pos[i0 * 3], x0y = pos[i0 * 3 + 1], x0z = pos[i0 * 3 + 2];
  const x1x = pos[i1 * 3], x1y = pos[i1 * 3 + 1], x1z = pos[i1 * 3 + 2];
  const x2x = pos[i2 * 3], x2y = pos[i2 * 3 + 1], x2z = pos[i2 * 3 + 2];
  const x3x = pos[i3 * 3], x3y = pos[i3 * 3 + 1], x3z = pos[i3 * 3 + 2];

  const ax = x2x - x0x, ay = x2y - x0y, az = x2z - x0z;
  const bx = x3x - x0x, by = x3y - x0y, bz = x3z - x0z;
  const cx = x3x - x1x, cy = x3y - x1y, cz = x3z - x1z;
  const dx = x2x - x1x, dy = x2y - x1y, dz = x2z - x1z;

  const f1x = ay * bz - az * by;
  const f1y = az * bx - ax * bz;
  const f1z = ax * by - ay * bx;
  const f2x = cy * dz - cz * dy;
  const f2y = cz * dx - cx * dz;
  const f2z = cx * dy - cy * dx;
  const ex = x3x - x2x, ey = x3y - x2y, ez = x3z - x2z;

  const al = Math.hypot(f1x, f1y, f1z);
  const bl = Math.hypot(f2x, f2y, f2z);
  const el = Math.hypot(ex, ey, ez);
  if (al < 1e-6 || bl < 1e-6 || el < 1e-6) return 0;

  const n1x = f1x / al, n1y = f1y / al, n1z = f1z / al;
  const n2x = f2x / bl, n2y = f2y / bl, n2z = f2z / bl;
  const tx = ex / el, ty = ey / el, tz = ez / el;

  const crx = n1y * n2z - n1z * n2y;
  const cry = n1z * n2x - n1x * n2z;
  const crz = n1x * n2y - n1y * n2x;
  const cosA = n1x * n2x + n1y * n2y + n1z * n2z;
  const sinA = tx * crx + ty * cry + tz * crz;
  return Math.atan2(sinA, cosA);
}

/**
 * Precompute rest geometry, 2D Dm_inverse, face areas, vertex areas, edges, and hinges for cloth.
 */
export function buildClothTopology(
  rest: Float32Array,
  rawTriangles: Uint32Array | Uint16Array,
  preserveRestCurvature = false,
): ClothTopologyData {
  const report = validateClothMesh(rest, rawTriangles);
  assertValidMesh(report, 'cloth mesh');

  const numVertices = report.vertexCount;
  const numFaces = report.elementCount;
  const faces = new Uint32Array(rawTriangles);
  const dmInv = new Float32Array(numFaces * 4);
  const faceArea = new Float32Array(numFaces);
  const vertexArea = new Float32Array(numVertices);

  // Map edge key -> [face0, face1]
  const edgeMap = new Map<number, [number, number, number, number]>(); // key -> [u, v, f0, f1 (-1 if boundary)]

  for (let f = 0; f < numFaces; f++) {
    const i0 = faces[f * 3];
    const i1 = faces[f * 3 + 1];
    const i2 = faces[f * 3 + 2];

    const e1x = rest[i1 * 3] - rest[i0 * 3];
    const e1y = rest[i1 * 3 + 1] - rest[i0 * 3 + 1];
    const e1z = rest[i1 * 3 + 2] - rest[i0 * 3 + 2];
    const e2x = rest[i2 * 3] - rest[i0 * 3];
    const e2y = rest[i2 * 3 + 1] - rest[i0 * 3 + 1];
    const e2z = rest[i2 * 3 + 2] - rest[i0 * 3 + 2];

    const crx = e1y * e2z - e1z * e2y;
    const cry = e1z * e2x - e1x * e2z;
    const crz = e1x * e2y - e1y * e2x;
    const crossLen = Math.hypot(crx, cry, crz);
    const area = 0.5 * crossLen;
    faceArea[f] = area;
    const a3 = area / 3.0;
    vertexArea[i0] += a3;
    vertexArea[i1] += a3;
    vertexArea[i2] += a3;

    // Local orthonormal basis matching upstream model.py lines 85-87:
    // basis0 = normalize(first), basis1 = normalize(cross(normalize(cross), basis0))
    const e1Len = Math.hypot(e1x, e1y, e1z);
    const b0x = e1x / e1Len, b0y = e1y / e1Len, b0z = e1z / e1Len;
    const nx = crx / crossLen, ny = cry / crossLen, nz = crz / crossLen;
    let b1x = ny * b0z - nz * b0y;
    let b1y = nz * b0x - nx * b0z;
    let b1z = nx * b0y - ny * b0x;
    const b1Len = Math.hypot(b1x, b1y, b1z);
    b1x /= b1Len; b1y /= b1Len; b1z /= b1Len;

    // Dm = [[b0·e1, b0·e2], [b1·e1, b1·e2]] (note b1·e1 = 0)
    const dm00 = b0x * e1x + b0y * e1y + b0z * e1z;
    const dm01 = b0x * e2x + b0y * e2y + b0z * e2z;
    const dm10 = b1x * e1x + b1y * e1y + b1z * e1z;
    const dm11 = b1x * e2x + b1y * e2y + b1z * e2z;
    const det = dm00 * dm11 - dm01 * dm10;
    const invDet = 1.0 / det;
    dmInv[f * 4] = dm11 * invDet;
    dmInv[f * 4 + 1] = -dm01 * invDet;
    dmInv[f * 4 + 2] = -dm10 * invDet;
    dmInv[f * 4 + 3] = dm00 * invDet;

    const triEdges: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [a, b] of triEdges) {
      const u = a < b ? a : b;
      const v = a < b ? b : a;
      const key = u * numVertices + v;
      const existing = edgeMap.get(key);
      if (existing === undefined) {
        edgeMap.set(key, [u, v, f, -1]);
      } else {
        existing[3] = f;
      }
    }
  }

  // Sort edges deterministically by (u, v)
  const edgeEntries = Array.from(edgeMap.values()).sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const numEdges = edgeEntries.length;
  const edges = new Uint32Array(numEdges * 2);
  const restEdgeLength = new Float32Array(numEdges);

  const hingeList: [number, number, number, number, number][] = [];

  for (let e = 0; e < numEdges; e++) {
    const [u, v, f0, f1] = edgeEntries[e];
    edges[e * 2] = u;
    edges[e * 2 + 1] = v;
    const len = Math.hypot(
      rest[v * 3] - rest[u * 3],
      rest[v * 3 + 1] - rest[u * 3 + 1],
      rest[v * 3 + 2] - rest[u * 3 + 2],
    );
    restEdgeLength[e] = len;

    if (f1 >= 0) {
      const findOpp = (faceIdx: number): number => {
        const a = faces[faceIdx * 3];
        const b = faces[faceIdx * 3 + 1];
        const c = faces[faceIdx * 3 + 2];
        if (a !== u && a !== v) return a;
        if (b !== u && b !== v) return b;
        return c;
      };
      const opp0 = findOpp(f0);
      const opp1 = findOpp(f1);
      hingeList.push([opp0, opp1, u, v, len]);
    }
  }

  const numHinges = hingeList.length;
  const hinges = new Uint32Array(numHinges * 4);
  const hingeRestLength = new Float32Array(numHinges);
  const hingeRestAngle = new Float32Array(numHinges);
  for (let h = 0; h < numHinges; h++) {
    const [o0, o1, s0, s1, len] = hingeList[h];
    hinges[h * 4] = o0;
    hinges[h * 4 + 1] = o1;
    hinges[h * 4 + 2] = s0;
    hinges[h * 4 + 3] = s1;
    hingeRestLength[h] = len;
    hingeRestAngle[h] = preserveRestCurvature ? computeDihedralAngle(rest, o0, o1, s0, s1) : 0;
  }

  return {
    numVertices,
    numFaces,
    numEdges,
    numHinges,
    faces,
    edges,
    restEdgeLength,
    hinges,
    hingeRestLength,
    hingeRestAngle,
    dmInv,
    faceArea,
    vertexArea,
    graphEdges: edges,
  };
}

function invert3x3Double(
  m00: number, m01: number, m02: number,
  m10: number, m11: number, m12: number,
  m20: number, m21: number, m22: number,
): [number, number, number, number, number, number, number, number, number, number] {
  const c00 = m11 * m22 - m12 * m21;
  const c01 = -(m10 * m22 - m12 * m20);
  const c02 = m10 * m21 - m11 * m20;
  const det = m00 * c00 + m01 * c01 + m02 * c02;
  const inv = 1.0 / det;
  const c10 = -(m01 * m22 - m02 * m21);
  const c11 = m00 * m22 - m02 * m20;
  const c12 = -(m00 * m21 - m01 * m20);
  const c20 = m01 * m12 - m02 * m11;
  const c21 = -(m00 * m12 - m02 * m10);
  const c22 = m00 * m11 - m01 * m10;
  return [
    det,
    c00 * inv, c10 * inv, c20 * inv,
    c01 * inv, c11 * inv, c21 * inv,
    c02 * inv, c12 * inv, c22 * inv,
  ];
}

/**
 * Precompute tetrahedral rest geometry, 3x3 Dm_inverse, outward boundary faces,
 * boundary edges, and full tetrahedral GNN graph edges.
 */
export function buildTetTopology(
  rest: Float32Array,
  rawTets: Uint32Array,
  fixInvertedRestTets = false,
): TetTopologyData {
  const tets = new Uint32Array(rawTets);
  const numTets = Math.floor(tets.length / 4);
  const numVertices = Math.floor(rest.length / 3);

  if (fixInvertedRestTets) {
    for (let t = 0; t < numTets; t++) {
      const i0 = tets[t * 4], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
      if (i0 >= numVertices || i1 >= numVertices || i2 >= numVertices || i3 >= numVertices) continue;
      const e1x = rest[i1 * 3] - rest[i0 * 3], e1y = rest[i1 * 3 + 1] - rest[i0 * 3 + 1], e1z = rest[i1 * 3 + 2] - rest[i0 * 3 + 2];
      const e2x = rest[i2 * 3] - rest[i0 * 3], e2y = rest[i2 * 3 + 1] - rest[i0 * 3 + 1], e2z = rest[i2 * 3 + 2] - rest[i0 * 3 + 2];
      const e3x = rest[i3 * 3] - rest[i0 * 3], e3y = rest[i3 * 3 + 1] - rest[i0 * 3 + 1], e3z = rest[i3 * 3 + 2] - rest[i0 * 3 + 2];
      const det = e1x * (e2y * e3z - e2z * e3y) + e1y * (e2z * e3x - e2x * e3z) + e1z * (e2x * e3y - e2y * e3x);
      if (det < 0) {
        tets[t * 4 + 1] = i2;
        tets[t * 4 + 2] = i1;
      }
    }
  }

  const report = validateTetMesh(rest, tets);
  assertValidMesh(report, 'tetrahedral mesh');

  const tetDmInv = new Float32Array(numTets * 9);
  const tetVolume = new Float32Array(numTets);
  const vertexVolume = new Float32Array(numVertices);

  // Extract boundary faces (winding matching upstream model.py line 189: [0,2,1], [0,3,2], [0,1,3], [1,2,3])
  const faceCounts = new Map<string, { tri: [number, number, number]; count: number }>();
  const graphEdgeSet = new Map<number, [number, number]>();

  const localFaceOrders: [number, number, number][] = [
    [0, 2, 1],
    [0, 3, 2],
    [0, 1, 3],
    [1, 2, 3],
  ];
  const localEdgePairs: [number, number][] = [
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
  ];

  for (let t = 0; t < numTets; t++) {
    const idx = [tets[t * 4], tets[t * 4 + 1], tets[t * 4 + 2], tets[t * 4 + 3]];
    const i0 = idx[0], i1 = idx[1], i2 = idx[2], i3 = idx[3];

    // Columns of Dm are (x1-x0, x2-x0, x3-x0)
    const m00 = rest[i1 * 3] - rest[i0 * 3];
    const m10 = rest[i1 * 3 + 1] - rest[i0 * 3 + 1];
    const m20 = rest[i1 * 3 + 2] - rest[i0 * 3 + 2];
    const m01 = rest[i2 * 3] - rest[i0 * 3];
    const m11 = rest[i2 * 3 + 1] - rest[i0 * 3 + 1];
    const m21 = rest[i2 * 3 + 2] - rest[i0 * 3 + 2];
    const m02 = rest[i3 * 3] - rest[i0 * 3];
    const m12 = rest[i3 * 3 + 1] - rest[i0 * 3 + 1];
    const m22 = rest[i3 * 3 + 2] - rest[i0 * 3 + 2];

    const [det, inv00, inv01, inv02, inv10, inv11, inv12, inv20, inv21, inv22] =
      invert3x3Double(m00, m01, m02, m10, m11, m12, m20, m21, m22);

    const vol = det / 6.0;
    tetVolume[t] = vol;
    const v4 = vol * 0.25;
    vertexVolume[i0] += v4;
    vertexVolume[i1] += v4;
    vertexVolume[i2] += v4;
    vertexVolume[i3] += v4;

    const base = t * 9;
    tetDmInv[base] = inv00; tetDmInv[base + 1] = inv01; tetDmInv[base + 2] = inv02;
    tetDmInv[base + 3] = inv10; tetDmInv[base + 4] = inv11; tetDmInv[base + 5] = inv12;
    tetDmInv[base + 6] = inv20; tetDmInv[base + 7] = inv21; tetDmInv[base + 8] = inv22;

    for (const [a, b, c] of localFaceOrders) {
      const va = idx[a], vb = idx[b], vc = idx[c];
      const s = [va, vb, vc].sort((x, y) => x - y);
      const key = `${s[0]}_${s[1]}_${s[2]}`;
      const cur = faceCounts.get(key);
      if (cur === undefined) {
        faceCounts.set(key, { tri: [va, vb, vc], count: 1 });
      } else {
        cur.count++;
      }
    }

    for (const [a, b] of localEdgePairs) {
      const va = idx[a], vb = idx[b];
      const u = va < vb ? va : vb;
      const v = va < vb ? vb : va;
      const key = u * numVertices + v;
      if (!graphEdgeSet.has(key)) {
        graphEdgeSet.set(key, [u, v]);
      }
    }
  }

  const boundaryTris: [number, number, number][] = [];
  const surfaceVertFlags = new Uint8Array(numVertices);
  const surfaceEdgeSet = new Map<number, [number, number]>();

  for (const entry of faceCounts.values()) {
    if (entry.count === 1) {
      const [a, b, c] = entry.tri;
      boundaryTris.push(entry.tri);
      surfaceVertFlags[a] = 1;
      surfaceVertFlags[b] = 1;
      surfaceVertFlags[c] = 1;
      const triEdges: [number, number][] = [
        [a, b],
        [b, c],
        [c, a],
      ];
      for (const [ea, eb] of triEdges) {
        const u = ea < eb ? ea : eb;
        const v = ea < eb ? eb : ea;
        const key = u * numVertices + v;
        if (!surfaceEdgeSet.has(key)) {
          surfaceEdgeSet.set(key, [u, v]);
        }
      }
    }
  }

  const surfaceFaces = new Uint32Array(boundaryTris.length * 3);
  for (let i = 0; i < boundaryTris.length; i++) {
    surfaceFaces[i * 3] = boundaryTris[i][0];
    surfaceFaces[i * 3 + 1] = boundaryTris[i][1];
    surfaceFaces[i * 3 + 2] = boundaryTris[i][2];
  }

  const surfEdgeArr = Array.from(surfaceEdgeSet.values()).sort((a, b) =>
    a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1],
  );
  const surfaceEdges = new Uint32Array(surfEdgeArr.length * 2);
  for (let i = 0; i < surfEdgeArr.length; i++) {
    surfaceEdges[i * 2] = surfEdgeArr[i][0];
    surfaceEdges[i * 2 + 1] = surfEdgeArr[i][1];
  }

  const surfVerts: number[] = [];
  for (let v = 0; v < numVertices; v++) {
    if (surfaceVertFlags[v]) surfVerts.push(v);
  }

  const graphEdgeArr = Array.from(graphEdgeSet.values()).sort((a, b) =>
    a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1],
  );
  const graphEdges = new Uint32Array(graphEdgeArr.length * 2);
  for (let i = 0; i < graphEdgeArr.length; i++) {
    graphEdges[i * 2] = graphEdgeArr[i][0];
    graphEdges[i * 2 + 1] = graphEdgeArr[i][1];
  }

  return {
    numVertices,
    numTets,
    numSurfaceFaces: boundaryTris.length,
    numSurfaceEdges: surfEdgeArr.length,
    tets,
    tetDmInv,
    tetVolume,
    vertexVolume,
    surfaceFaces,
    surfaceEdges,
    surfaceVertexIds: new Uint32Array(surfVerts),
    graphEdges,
  };
}

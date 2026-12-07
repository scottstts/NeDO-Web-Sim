/**
 * Mesh utilities for decoupling visual render meshes from physics simulation meshes:
 * 1. `weldSurfaceMesh`: welds coincident UV-seam / hard-edge vertices for cloth simulation
 *    while preserving a `renderToSim` lookup table for visual rendering.
 * 2. `computeBarycentricEmbedding`: embeds an arbitrary high-resolution surface mesh
 *    inside a coarser tetrahedral cage using exact barycentric coordinates.
 */

export interface WeldedMeshResult {
  readonly simPositions: Float32Array;
  readonly simTriangles: Uint32Array;
  /** Length = original render vertex count. Maps each render vertex -> simulation vertex index. */
  readonly renderToSim: Uint32Array;
  readonly simVertexCount: number;
  readonly removedDuplicates: number;
}

export interface BarycentricEmbedding {
  /** Length = renderVertexCount. Tetrahedron index each visual vertex is bound to. */
  readonly tetIds: Uint32Array;
  /** Length = renderVertexCount * 4. Barycentric weights [w0, w1, w2, w3] summing to 1. */
  readonly weights: Float32Array;
  /** Number of render vertices that lay strictly outside all tets (bound to nearest tet). */
  readonly exteriorCount: number;
}

/**
 * Weld coincident vertices within `tolerance` meters (default 1e-5 m).
 * Preserves triangle winding and removes degenerate zero-index triangles created by welding.
 */
export function weldSurfaceMesh(
  positions: Float32Array,
  triangles: Uint32Array | Uint16Array,
  tolerance = 1e-5,
): WeldedMeshResult {
  const numRenderVerts = positions.length / 3;
  const invTol = tolerance > 0 ? 1.0 / tolerance : 1e6;
  const bucketMap = new Map<string, number>();
  const simPosList: number[] = [];
  const renderToSim = new Uint32Array(numRenderVerts);

  for (let i = 0; i < numRenderVerts; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    const qx = Math.round(x * invTol);
    const qy = Math.round(y * invTol);
    const qz = Math.round(z * invTol);
    const key = `${qx},${qy},${qz}`;
    let simId = bucketMap.get(key);
    if (simId === undefined) {
      simId = simPosList.length / 3;
      bucketMap.set(key, simId);
      simPosList.push(x, y, z);
    }
    renderToSim[i] = simId;
  }

  const triList: number[] = [];
  for (let f = 0; f < triangles.length; f += 3) {
    const a = renderToSim[triangles[f]];
    const b = renderToSim[triangles[f + 1]];
    const c = renderToSim[triangles[f + 2]];
    if (a !== b && b !== c && c !== a) {
      triList.push(a, b, c);
    }
  }

  const simVertexCount = simPosList.length / 3;
  return {
    simPositions: new Float32Array(simPosList),
    simTriangles: new Uint32Array(triList),
    renderToSim,
    simVertexCount,
    removedDuplicates: numRenderVerts - simVertexCount,
  };
}

/**
 * Compute barycentric embedding of `surfacePositions` inside a tetrahedral mesh `(tetPositions, tetrahedra)`.
 * Every visual vertex is matched to the enclosing tetrahedron (or nearest tetrahedron if slightly outside).
 */
export function computeBarycentricEmbedding(
  surfacePositions: Float32Array,
  tetPositions: Float32Array,
  tetrahedra: Uint32Array,
): BarycentricEmbedding {
  const numRenderVerts = surfacePositions.length / 3;
  const numTets = tetrahedra.length / 4;

  // Precompute tet bounding boxes and inverse matrices
  const tetMin = new Float32Array(numTets * 3);
  const tetMax = new Float32Array(numTets * 3);
  const tetInv = new Float64Array(numTets * 9);
  const tetP0 = new Float64Array(numTets * 3);

  for (let t = 0; t < numTets; t++) {
    const i0 = tetrahedra[t * 4];
    const i1 = tetrahedra[t * 4 + 1];
    const i2 = tetrahedra[t * 4 + 2];
    const i3 = tetrahedra[t * 4 + 3];

    const x0 = tetPositions[i0 * 3], y0 = tetPositions[i0 * 3 + 1], z0 = tetPositions[i0 * 3 + 2];
    const x1 = tetPositions[i1 * 3], y1 = tetPositions[i1 * 3 + 1], z1 = tetPositions[i1 * 3 + 2];
    const x2 = tetPositions[i2 * 3], y2 = tetPositions[i2 * 3 + 1], z2 = tetPositions[i2 * 3 + 2];
    const x3 = tetPositions[i3 * 3], y3 = tetPositions[i3 * 3 + 1], z3 = tetPositions[i3 * 3 + 2];

    tetMin[t * 3] = Math.min(x0, x1, x2, x3);
    tetMin[t * 3 + 1] = Math.min(y0, y1, y2, y3);
    tetMin[t * 3 + 2] = Math.min(z0, z1, z2, z3);
    tetMax[t * 3] = Math.max(x0, x1, x2, x3);
    tetMax[t * 3 + 1] = Math.max(y0, y1, y2, y3);
    tetMax[t * 3 + 2] = Math.max(z0, z1, z2, z3);

    tetP0[t * 3] = x0;
    tetP0[t * 3 + 1] = y0;
    tetP0[t * 3 + 2] = z0;

    // Columns: e1 = p1-p0, e2 = p2-p0, e3 = p3-p0
    const m00 = x1 - x0, m01 = x2 - x0, m02 = x3 - x0;
    const m10 = y1 - y0, m11 = y2 - y0, m12 = y3 - y0;
    const m20 = z1 - z0, m21 = z2 - z0, m22 = z3 - z0;

    const c00 = m11 * m22 - m12 * m21;
    const c01 = -(m10 * m22 - m12 * m20);
    const c02 = m10 * m21 - m11 * m20;
    const det = m00 * c00 + m01 * c01 + m02 * c02;
    const inv = det !== 0 ? 1.0 / det : 0;

    const c10 = -(m01 * m22 - m02 * m21);
    const c11 = m00 * m22 - m02 * m20;
    const c12 = -(m00 * m21 - m01 * m20);
    const c20 = m01 * m12 - m02 * m11;
    const c21 = -(m00 * m12 - m02 * m10);
    const c22 = m00 * m11 - m01 * m10;

    const b = t * 9;
    tetInv[b] = c00 * inv; tetInv[b + 1] = c10 * inv; tetInv[b + 2] = c20 * inv;
    tetInv[b + 3] = c01 * inv; tetInv[b + 4] = c11 * inv; tetInv[b + 5] = c21 * inv;
    tetInv[b + 6] = c02 * inv; tetInv[b + 7] = c12 * inv; tetInv[b + 8] = c22 * inv;
  }

  const tetIds = new Uint32Array(numRenderVerts);
  const weights = new Float32Array(numRenderVerts * 4);
  let exteriorCount = 0;

  for (let v = 0; v < numRenderVerts; v++) {
    const px = surfacePositions[v * 3];
    const py = surfacePositions[v * 3 + 1];
    const pz = surfacePositions[v * 3 + 2];

    let bestTet = 0;
    let bestScore = Infinity;
    let bestW0 = 1, bestW1 = 0, bestW2 = 0, bestW3 = 0;

    // Fast pass: check AABB-overlapping tets first
    for (let t = 0; t < numTets; t++) {
      const eps = 1e-4;
      if (
        px < tetMin[t * 3] - eps || px > tetMax[t * 3] + eps ||
        py < tetMin[t * 3 + 1] - eps || py > tetMax[t * 3 + 1] + eps ||
        pz < tetMin[t * 3 + 2] - eps || pz > tetMax[t * 3 + 2] + eps
      ) {
        continue;
      }
      const dx = px - tetP0[t * 3];
      const dy = py - tetP0[t * 3 + 1];
      const dz = pz - tetP0[t * 3 + 2];
      const b = t * 9;
      const w1 = tetInv[b] * dx + tetInv[b + 1] * dy + tetInv[b + 2] * dz;
      const w2 = tetInv[b + 3] * dx + tetInv[b + 4] * dy + tetInv[b + 5] * dz;
      const w3 = tetInv[b + 6] * dx + tetInv[b + 7] * dy + tetInv[b + 8] * dz;
      const w0 = 1.0 - w1 - w2 - w3;

      const minW = Math.min(w0, w1, w2, w3);
      if (minW >= -1e-6) {
        bestTet = t;
        bestScore = 0;
        bestW0 = w0; bestW1 = w1; bestW2 = w2; bestW3 = w3;
        break;
      }
      const penalty = -minW;
      if (penalty < bestScore) {
        bestScore = penalty;
        bestTet = t;
        bestW0 = w0; bestW1 = w1; bestW2 = w2; bestW3 = w3;
      }
    }

    // Fallback for vertices completely outside all tet AABBs: pick closest tet by AABB distance
    if (bestScore === Infinity) {
      let bestDistSq = Infinity;
      for (let t = 0; t < numTets; t++) {
        const gx = Math.max(0, tetMin[t * 3] - px, px - tetMax[t * 3]);
        const gy = Math.max(0, tetMin[t * 3 + 1] - py, py - tetMax[t * 3 + 1]);
        const gz = Math.max(0, tetMin[t * 3 + 2] - pz, pz - tetMax[t * 3 + 2]);
        const d2 = gx * gx + gy * gy + gz * gz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestTet = t;
        }
      }
      const dx = px - tetP0[bestTet * 3];
      const dy = py - tetP0[bestTet * 3 + 1];
      const dz = pz - tetP0[bestTet * 3 + 2];
      const b = bestTet * 9;
      bestW1 = tetInv[b] * dx + tetInv[b + 1] * dy + tetInv[b + 2] * dz;
      bestW2 = tetInv[b + 3] * dx + tetInv[b + 4] * dy + tetInv[b + 5] * dz;
      bestW3 = tetInv[b + 6] * dx + tetInv[b + 7] * dy + tetInv[b + 8] * dz;
      bestW0 = 1.0 - bestW1 - bestW2 - bestW3;
      exteriorCount++;
    } else if (bestScore > 0) {
      exteriorCount++;
    }

    tetIds[v] = bestTet;
    weights[v * 4] = bestW0;
    weights[v * 4 + 1] = bestW1;
    weights[v * 4 + 2] = bestW2;
    weights[v * 4 + 3] = bestW3;
  }

  return { tetIds, weights, exteriorCount };
}

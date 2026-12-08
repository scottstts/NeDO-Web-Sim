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

// ── Barycentric Surface Attachment Sockets ──────────────────────────────────

export interface SurfaceSocket {
  readonly kind: 'triangle' | 'tet';
  /** Local vertex indices of the enclosing triangle (3) or tetrahedron (4). */
  readonly vertices: readonly number[];
  /** Barycentric weights matching `vertices`. */
  readonly weights: readonly number[];
  /** Rest-frame local normal (unit vector) used to orient attached props/features. */
  readonly restNormal: readonly [number, number, number];
  /** Rest-frame local tangent (unit vector orthogonal to `restNormal`). */
  readonly restTangent: readonly [number, number, number];
  /** Inverse rest edge matrix Dm_inv (9 floats for tet, 0 for triangle). */
  readonly restDmInv?: Float32Array;
}

export interface SocketSample {
  position: [number, number, number];
  normal: [number, number, number];
  tangent: [number, number, number];
  bitangent: [number, number, number];
}

function normalize3(x: number, y: number, z: number, fallback: [number, number, number]): [number, number, number] {
  const l = Math.hypot(x, y, z);
  return l > 1e-12 ? [x / l, y / l, z / l] : [fallback[0], fallback[1], fallback[2]];
}

/**
 * Create a surface attachment socket embedded in a tetrahedral cage at `restPoint`.
 * Use `sampleSurfaceSocket(socket, deformedPositions)` to track position + orthonormal frame
 * for rigid accessories (eyes, hats, cameras, particles) pinned to a deforming soft body.
 */
export function createTetSurfaceSocket(
  restPoint: readonly [number, number, number],
  restNormal: readonly [number, number, number],
  tetPositions: Float32Array,
  tetrahedra: Uint32Array,
  restTangent?: readonly [number, number, number],
): SurfaceSocket {
  const pt = new Float32Array([restPoint[0], restPoint[1], restPoint[2]]);
  const emb = computeBarycentricEmbedding(pt, tetPositions, tetrahedra);
  const t = emb.tetIds[0];
  const i0 = tetrahedra[t * 4];
  const i1 = tetrahedra[t * 4 + 1];
  const i2 = tetrahedra[t * 4 + 2];
  const i3 = tetrahedra[t * 4 + 3];

  const x0 = tetPositions[i0 * 3], y0 = tetPositions[i0 * 3 + 1], z0 = tetPositions[i0 * 3 + 2];
  const e0x = tetPositions[i1 * 3] - x0, e0y = tetPositions[i1 * 3 + 1] - y0, e0z = tetPositions[i1 * 3 + 2] - z0;
  const e1x = tetPositions[i2 * 3] - x0, e1y = tetPositions[i2 * 3 + 1] - y0, e1z = tetPositions[i2 * 3 + 2] - z0;
  const e2x = tetPositions[i3 * 3] - x0, e2y = tetPositions[i3 * 3 + 1] - y0, e2z = tetPositions[i3 * 3 + 2] - z0;

  const c00 = e1y * e2z - e1z * e2y, c01 = e1z * e2x - e1x * e2z, c02 = e1x * e2y - e1y * e2x;
  const c10 = e2y * e0z - e2z * e0y, c11 = e2z * e0x - e2x * e0z, c12 = e2x * e0y - e2y * e0x;
  const c20 = e0y * e1z - e0z * e1y, c21 = e0z * e1x - e0x * e1z, c22 = e0x * e1y - e0y * e1x;
  const det = e0x * c00 + e0y * c01 + e0z * c02;
  const invDet = Math.abs(det) > 1e-20 ? 1.0 / det : 0.0;
  const restDmInv = new Float32Array([
    c00 * invDet, c01 * invDet, c02 * invDet,
    c10 * invDet, c11 * invDet, c12 * invDet,
    c20 * invDet, c21 * invDet, c22 * invDet,
  ]);

  const n = normalize3(restNormal[0], restNormal[1], restNormal[2], [0, 1, 0]);
  let tVec: [number, number, number];
  if (restTangent) {
    const d = restTangent[0] * n[0] + restTangent[1] * n[1] + restTangent[2] * n[2];
    tVec = normalize3(restTangent[0] - d * n[0], restTangent[1] - d * n[1], restTangent[2] - d * n[2], [1, 0, 0]);
  } else {
    const ax = Math.abs(n[0]) < 0.9 ? 1 : 0;
    const ay = Math.abs(n[0]) < 0.9 ? 0 : 1;
    tVec = normalize3(n[1] * 0 - n[2] * ay, n[2] * ax - n[0] * 0, n[0] * ay - n[1] * ax, [1, 0, 0]);
  }

  return {
    kind: 'tet',
    vertices: [i0, i1, i2, i3],
    weights: [emb.weights[0], emb.weights[1], emb.weights[2], emb.weights[3]],
    restNormal: n,
    restTangent: tVec,
    restDmInv,
  };
}

/**
 * Create a surface attachment socket on a cloth triangle `(v0, v1, v2)` with barycentric weights `(w0, w1, w2)`.
 */
export function createClothSurfaceSocket(
  v0: number,
  v1: number,
  v2: number,
  w0: number,
  w1: number,
  w2: number,
): SurfaceSocket {
  const sum = w0 + w1 + w2;
  const inv = sum > 1e-12 ? 1 / sum : 1 / 3;
  return {
    kind: 'triangle',
    vertices: [v0, v1, v2],
    weights: [w0 * inv, w1 * inv, w2 * inv],
    restNormal: [0, 1, 0],
    restTangent: [1, 0, 0],
  };
}

/**
 * Evaluate a `SurfaceSocket` on any deformed vertex position array (`Float32Array`, length = 3 * vertexCount).
 * Pass `out` to avoid allocations in per-frame loops.
 */
export function sampleSurfaceSocket(
  socket: SurfaceSocket,
  positions: Float32Array,
  out?: SocketSample,
): SocketSample {
  const res: SocketSample = out ?? {
    position: [0, 0, 0],
    normal: [0, 1, 0],
    tangent: [1, 0, 0],
    bitangent: [0, 0, 1],
  };

  if (socket.kind === 'triangle') {
    const i0 = socket.vertices[0] * 3;
    const i1 = socket.vertices[1] * 3;
    const i2 = socket.vertices[2] * 3;
    const w0 = socket.weights[0], w1 = socket.weights[1], w2 = socket.weights[2];
    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
    const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
    res.position[0] = w0 * ax + w1 * bx + w2 * cx;
    res.position[1] = w0 * ay + w1 * by + w2 * cy;
    res.position[2] = w0 * az + w1 * bz + w2 * cz;

    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const n = normalize3(aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx, [0, 1, 0]);
    const t = normalize3(abx, aby, abz, [1, 0, 0]);
    const b = normalize3(n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0], [0, 0, 1]);
    res.normal[0] = n[0]; res.normal[1] = n[1]; res.normal[2] = n[2];
    res.tangent[0] = t[0]; res.tangent[1] = t[1]; res.tangent[2] = t[2];
    res.bitangent[0] = b[0]; res.bitangent[1] = b[1]; res.bitangent[2] = b[2];
    return res;
  }

  const i0 = socket.vertices[0] * 3;
  const i1 = socket.vertices[1] * 3;
  const i2 = socket.vertices[2] * 3;
  const i3 = socket.vertices[3] * 3;
  const w0 = socket.weights[0], w1 = socket.weights[1], w2 = socket.weights[2], w3 = socket.weights[3];
  const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2];
  const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2];
  const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2];
  const x3 = positions[i3], y3 = positions[i3 + 1], z3 = positions[i3 + 2];

  res.position[0] = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
  res.position[1] = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
  res.position[2] = w0 * z0 + w1 * z1 + w2 * z2 + w3 * z3;

  const dm = socket.restDmInv!;
  const e0x = x1 - x0, e0y = y1 - y0, e0z = z1 - z0;
  const e1x = x2 - x0, e1y = y2 - y0, e1z = z2 - z0;
  const e2x = x3 - x0, e2y = y3 - y0, e2z = z3 - z0;

  const f0x = e0x * dm[0] + e1x * dm[3] + e2x * dm[6];
  const f0y = e0y * dm[0] + e1y * dm[3] + e2y * dm[6];
  const f0z = e0z * dm[0] + e1z * dm[3] + e2z * dm[6];
  const f1x = e0x * dm[1] + e1x * dm[4] + e2x * dm[7];
  const f1y = e0y * dm[1] + e1y * dm[4] + e2y * dm[7];
  const f1z = e0z * dm[1] + e1z * dm[4] + e2z * dm[7];
  const f2x = e0x * dm[2] + e1x * dm[5] + e2x * dm[8];
  const f2y = e0y * dm[2] + e1y * dm[5] + e2y * dm[8];
  const f2z = e0z * dm[2] + e1z * dm[5] + e2z * dm[8];

  // Cofactor columns transform normals accurately under arbitrary deformation
  const c0x = f1y * f2z - f1z * f2y, c0y = f1z * f2x - f1x * f2z, c0z = f1x * f2y - f1y * f2x;
  const c1x = f2y * f0z - f2z * f0y, c1y = f2z * f0x - f2x * f0z, c1z = f2x * f0y - f2y * f0x;
  const c2x = f0y * f1z - f0z * f1y, c2y = f0z * f1x - f0x * f1z, c2z = f0x * f1y - f0y * f1x;

  const rn = socket.restNormal;
  const n = normalize3(
    c0x * rn[0] + c1x * rn[1] + c2x * rn[2],
    c0y * rn[0] + c1y * rn[1] + c2y * rn[2],
    c0z * rn[0] + c1z * rn[1] + c2z * rn[2],
    [rn[0], rn[1], rn[2]],
  );
  const rt = socket.restTangent;
  const rawTx = f0x * rt[0] + f1x * rt[1] + f2x * rt[2];
  const rawTy = f0y * rt[0] + f1y * rt[1] + f2y * rt[2];
  const rawTz = f0z * rt[0] + f1z * rt[1] + f2z * rt[2];
  const tn = rawTx * n[0] + rawTy * n[1] + rawTz * n[2];
  const t = normalize3(rawTx - tn * n[0], rawTy - tn * n[1], rawTz - tn * n[2], [rt[0], rt[1], rt[2]]);
  const b = normalize3(n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0], [0, 0, 1]);

  res.normal[0] = n[0]; res.normal[1] = n[1]; res.normal[2] = n[2];
  res.tangent[0] = t[0]; res.tangent[1] = t[1]; res.tangent[2] = t[2];
  res.bitangent[0] = b[0]; res.bitangent[1] = b[1]; res.bitangent[2] = b[2];
  return res;
}

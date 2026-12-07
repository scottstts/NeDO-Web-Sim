/**
 * CPU Flat-BVH builder and angle-weighted vertex pseudo-normal generator
 * for GPU triangle-mesh colliders (`type: 'trimesh'`).
 *
 * Node layout (32 bytes = 2 vec4<f32>):
 *   [node*2 + 0] = (aabbMin.x, aabbMin.y, aabbMin.z, bitcast<f32>(leftChildOrFirstTri))
 *   [node*2 + 1] = (aabbMax.x, aabbMax.y, aabbMax.z, bitcast<f32>(triCountOrRightChild))
 * If triCount > 0 (top bit 0, count > 0): leaf node spanning `orderedTris[firstTri .. firstTri + triCount)`.
 * Actually to distinguish cleanly:
 *   - Internal node: `rightOrNegCount = rightChildIdx` (with bit 31 = 0, i.e. < 0x80000000)
 *   - Leaf node:     `rightOrNegCount = 0x80000000 | triCount` (bit 31 = 1)
 */

export interface FlatBvhData {
  /** Interleaved node array: 8 floats per node (2 vec4s). */
  readonly nodes: Float32Array;
  readonly nodeCount: number;
  /** Reordered triangle indices [numTris * 4] (i0, i1, i2, 0). */
  readonly orderedTris: Uint32Array;
  /** Interleaved vertex position + angle-weighted outward normal: 8 floats per vertex (2 vec4s). */
  readonly vertPosNorm: Float32Array;
  readonly triCount: number;
  readonly vertCount: number;
}

const MAX_LEAF_TRIS = 4;

export function buildFlatBvh(
  positions: Float32Array,
  indices: Uint32Array | Uint16Array,
): FlatBvhData {
  const vertCount = positions.length / 3;
  const triCount = indices.length / 3;

  // Compute angle-weighted vertex pseudo-normals (Bærentzen & Aanæs 2005)
  const vNorms = new Float32Array(vertCount * 3);
  const centroids = new Float32Array(triCount * 3);
  const triMin = new Float32Array(triCount * 3);
  const triMax = new Float32Array(triCount * 3);

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];

    const x0 = positions[i0 * 3], y0 = positions[i0 * 3 + 1], z0 = positions[i0 * 3 + 2];
    const x1 = positions[i1 * 3], y1 = positions[i1 * 3 + 1], z1 = positions[i1 * 3 + 2];
    const x2 = positions[i2 * 3], y2 = positions[i2 * 3 + 1], z2 = positions[i2 * 3 + 2];

    triMin[t * 3] = Math.min(x0, x1, x2);
    triMin[t * 3 + 1] = Math.min(y0, y1, y2);
    triMin[t * 3 + 2] = Math.min(z0, z1, z2);
    triMax[t * 3] = Math.max(x0, x1, x2);
    triMax[t * 3 + 1] = Math.max(y0, y1, y2);
    triMax[t * 3 + 2] = Math.max(z0, z1, z2);

    centroids[t * 3] = (x0 + x1 + x2) / 3;
    centroids[t * 3 + 1] = (y0 + y1 + y2) / 3;
    centroids[t * 3 + 2] = (z0 + z1 + z2) / 3;

    const e01x = x1 - x0, e01y = y1 - y0, e01z = z1 - z0;
    const e02x = x2 - x0, e02y = y2 - y0, e02z = z2 - z0;
    const e12x = x2 - x1, e12y = y2 - y1, e12z = z2 - z1;
    const nx = e01y * e02z - e01z * e02y;
    const ny = e01z * e02x - e01x * e02z;
    const nz = e01x * e02y - e01y * e02x;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-12) {
      const ux = nx / nLen, uy = ny / nLen, uz = nz / nLen;
      const l01 = Math.hypot(e01x, e01y, e01z) || 1;
      const l02 = Math.hypot(e02x, e02y, e02z) || 1;
      const l12 = Math.hypot(e12x, e12y, e12z) || 1;
      const a0 = Math.acos(Math.max(-1, Math.min(1, (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02))));
      const a1 = Math.acos(Math.max(-1, Math.min(1, (-e01x * e12x - e01y * e12y - e01z * e12z) / (l01 * l12))));
      const a2 = Math.max(0, Math.PI - a0 - a1);
      vNorms[i0 * 3] += ux * a0; vNorms[i0 * 3 + 1] += uy * a0; vNorms[i0 * 3 + 2] += uz * a0;
      vNorms[i1 * 3] += ux * a1; vNorms[i1 * 3 + 1] += uy * a1; vNorms[i1 * 3 + 2] += uz * a1;
      vNorms[i2 * 3] += ux * a2; vNorms[i2 * 3 + 1] += uy * a2; vNorms[i2 * 3 + 2] += uz * a2;
    }
  }

  const vertPosNorm = new Float32Array(vertCount * 8);
  for (let v = 0; v < vertCount; v++) {
    vertPosNorm[v * 8] = positions[v * 3];
    vertPosNorm[v * 8 + 1] = positions[v * 3 + 1];
    vertPosNorm[v * 8 + 2] = positions[v * 3 + 2];
    vertPosNorm[v * 8 + 3] = 0;
    const nx = vNorms[v * 3], ny = vNorms[v * 3 + 1], nz = vNorms[v * 3 + 2];
    const nl = Math.hypot(nx, ny, nz);
    if (nl > 1e-12) {
      vertPosNorm[v * 8 + 4] = nx / nl;
      vertPosNorm[v * 8 + 5] = ny / nl;
      vertPosNorm[v * 8 + 6] = nz / nl;
    } else {
      vertPosNorm[v * 8 + 5] = 1;
    }
    vertPosNorm[v * 8 + 7] = 0;
  }

  // Recursive median-split BVH construction
  const triOrder = new Uint32Array(triCount);
  for (let t = 0; t < triCount; t++) triOrder[t] = t;

  const maxNodes = Math.max(1, triCount * 2);
  const nodesBuf = new ArrayBuffer(maxNodes * 32);
  const nodesF32 = new Float32Array(nodesBuf);
  const nodesU32 = new Uint32Array(nodesBuf);
  let nodeCount = 0;

  function buildNode(start: number, end: number): number {
    const id = nodeCount++;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;

    for (let i = start; i < end; i++) {
      const t = triOrder[i];
      if (triMin[t * 3] < minX) minX = triMin[t * 3];
      if (triMin[t * 3 + 1] < minY) minY = triMin[t * 3 + 1];
      if (triMin[t * 3 + 2] < minZ) minZ = triMin[t * 3 + 2];
      if (triMax[t * 3] > maxX) maxX = triMax[t * 3];
      if (triMax[t * 3 + 1] > maxY) maxY = triMax[t * 3 + 1];
      if (triMax[t * 3 + 2] > maxZ) maxZ = triMax[t * 3 + 2];

      const cx = centroids[t * 3], cy = centroids[t * 3 + 1], cz = centroids[t * 3 + 2];
      if (cx < cMinX) cMinX = cx; if (cx > cMaxX) cMaxX = cx;
      if (cy < cMinY) cMinY = cy; if (cy > cMaxY) cMaxY = cy;
      if (cz < cMinZ) cMinZ = cz; if (cz > cMaxZ) cMaxZ = cz;
    }

    nodesF32[id * 8] = minX;
    nodesF32[id * 8 + 1] = minY;
    nodesF32[id * 8 + 2] = minZ;
    nodesF32[id * 8 + 4] = maxX;
    nodesF32[id * 8 + 5] = maxY;
    nodesF32[id * 8 + 6] = maxZ;

    const count = end - start;
    if (count <= MAX_LEAF_TRIS) {
      nodesU32[id * 8 + 3] = start;
      nodesU32[id * 8 + 7] = (0x80000000 | count) >>> 0;
      return id;
    }

    const ex = cMaxX - cMinX;
    const ey = cMaxY - cMinY;
    const ez = cMaxZ - cMinZ;
    let axis = 0;
    if (ey > ex && ey >= ez) axis = 1;
    else if (ez > ex && ez > ey) axis = 2;

    const midVal =
      axis === 0 ? 0.5 * (cMinX + cMaxX) : axis === 1 ? 0.5 * (cMinY + cMaxY) : 0.5 * (cMinZ + cMaxZ);

    // Partition in-place around midpoint
    let left = start;
    let right = end - 1;
    while (left <= right) {
      if (centroids[triOrder[left] * 3 + axis] < midVal) {
        left++;
      } else {
        const tmp = triOrder[left];
        triOrder[left] = triOrder[right];
        triOrder[right] = tmp;
        right--;
      }
    }
    let mid = left;
    if (mid <= start || mid >= end) {
      mid = (start + end) >>> 1;
    }

    const leftChild = buildNode(start, mid);
    const rightChild = buildNode(mid, end);
    nodesU32[id * 8 + 3] = leftChild;
    nodesU32[id * 8 + 7] = rightChild;
    return id;
  }

  if (triCount > 0) {
    buildNode(0, triCount);
  }

  const orderedTris = new Uint32Array(triCount * 4);
  for (let i = 0; i < triCount; i++) {
    const t = triOrder[i];
    orderedTris[i * 4] = indices[t * 3];
    orderedTris[i * 4 + 1] = indices[t * 3 + 1];
    orderedTris[i * 4 + 2] = indices[t * 3 + 2];
    orderedTris[i * 4 + 3] = 0;
  }

  return {
    nodes: new Float32Array(nodesBuf, 0, nodeCount * 8),
    nodeCount,
    orderedTris,
    vertPosNorm,
    triCount,
    vertCount,
  };
}

/**
 * Topological k-ring and optional rest-proximity contact exclusion filter tables.
 * Matches upstream `zhojyu/nedo/nedo/collision/topology.py::contact_filter_keys`.
 *
 * Stored as CSR tables (rowPtr + sorted target primitive IDs) so WGSL shaders can
 * binary-search exclusions in pure 32-bit u32 arithmetic (no 64-bit integer keys needed!).
 */

import type { CSRGraph } from './topology.ts';
import { closestEdgeEdge, triangleClosestPoint } from '../cpu/datRef.ts';

export interface ContactExclusionFilters {
  /** For each vertex v (0..numVertices-1), sorted list of excluded face IDs. */
  readonly vtExcluded: CSRGraph;
  /** For each edge e (0..numEdges-1), sorted list of excluded edge IDs. */
  readonly eeExcluded: CSRGraph;
}

/**
 * Compute k-ring vertex-triangle and edge-edge topological exclusion filters,
 * plus optional rest-proximity exclusions matching upstream `zhojyu/nedo/nedo/collision/hash.py`.
 * Note: shared-vertex pairs are already excluded directly in narrowphase,
 * while k-ring >= 2 excludes nearby faces/edges within `rings - 1` hops, and
 * `restExclusionRadius > 0` excludes non-shared pairs that already start closer than
 * `restExclusionRadius` in the rest mesh.
 */
export function buildContactExclusionFilters(
  faces: Uint32Array,
  edges: Uint32Array,
  numVertices: number,
  rings = 2,
  restPositions?: Float32Array,
  restExclusionRadius = 0,
  edgeEps = 1e-5,
): ContactExclusionFilters {
  const numFaces = faces.length / 3;
  const numEdges = edges.length / 2;

  const vtSets: Set<number>[] = Array.from({ length: numVertices }, () => new Set<number>());
  const eeSets: Set<number>[] = Array.from({ length: numEdges }, () => new Set<number>());

  if (rings >= 2 && (numFaces > 0 || numEdges > 0)) {
    // 1-ring adjacency list from edges
    const adj: number[][] = Array.from({ length: numVertices }, () => []);
    for (let e = 0; e < numEdges; e++) {
      const u = edges[e * 2];
      const v = edges[e * 2 + 1];
      adj[u].push(v);
      adj[v].push(u);
    }

    // Vertex -> incident faces and edges
    const vertFaces: number[][] = Array.from({ length: numVertices }, () => []);
    for (let f = 0; f < numFaces; f++) {
      vertFaces[faces[f * 3]].push(f);
      vertFaces[faces[f * 3 + 1]].push(f);
      vertFaces[faces[f * 3 + 2]].push(f);
    }

    const vertEdges: number[][] = Array.from({ length: numVertices }, () => []);
    for (let e = 0; e < numEdges; e++) {
      vertEdges[edges[e * 2]].push(e);
      vertEdges[edges[e * 2 + 1]].push(e);
    }

    const hops = Math.max(0, rings - 1);

    // BFS up to `hops` from each vertex to build k-ring neighborhood
    const nearVerts: number[][] = new Array(numVertices);
    const visited = new Int32Array(numVertices).fill(-1);
    const queue = new Int32Array(numVertices);
    const dist = new Int32Array(numVertices);

    for (let v = 0; v < numVertices; v++) {
      let head = 0;
      let tail = 0;
      visited[v] = v;
      queue[tail++] = v;
      dist[v] = 0;

      while (head < tail) {
        const cur = queue[head++];
        const d = dist[cur];
        if (d < hops) {
          const nbrs = adj[cur];
          for (let k = 0; k < nbrs.length; k++) {
            const nxt = nbrs[k];
            if (visited[nxt] !== v) {
              visited[nxt] = v;
              dist[nxt] = d + 1;
              queue[tail++] = nxt;
            }
          }
        }
      }

      const nv = Array.from(queue.subarray(0, tail));
      nearVerts[v] = nv;

      const fSet = vtSets[v];
      for (let i = 0; i < nv.length; i++) {
        const vf = vertFaces[nv[i]];
        for (let j = 0; j < vf.length; j++) {
          fSet.add(vf[j]);
        }
      }
    }

    // Build EE exclusions: edge e excludes all edges incident to k-ring of either endpoint (excluding e itself)
    for (let e = 0; e < numEdges; e++) {
      const u = edges[e * 2];
      const v = edges[e * 2 + 1];
      const eSet = eeSets[e];
      const nu = nearVerts[u];
      for (let i = 0; i < nu.length; i++) {
        const ve = vertEdges[nu[i]];
        for (let j = 0; j < ve.length; j++) eSet.add(ve[j]);
      }
      const nv = nearVerts[v];
      for (let i = 0; i < nv.length; i++) {
        const ve = vertEdges[nv[i]];
        for (let j = 0; j < ve.length; j++) eSet.add(ve[j]);
      }
      eSet.delete(e);
    }
  }

  // Optional rest-proximity exclusions (matches upstream SurfaceDetector._add_rest_exclusions)
  if (restPositions && restExclusionRadius > 0 && (numFaces > 0 || numEdges > 0)) {
    const r = restExclusionRadius;
    const rSq = r * r;
    const rPad = r + 1e-6;

    // Spatial hash helper for O(N) rest-proximity queries
    const hashKey = (ix: number, iy: number, iz: number): number =>
      (((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) >>> 0);

    // 1. VT rest-proximity exclusions
    if (numFaces > 0) {
      let maxFaceExt = 0;
      const fLo = new Float32Array(numFaces * 3);
      const fHi = new Float32Array(numFaces * 3);
      for (let f = 0; f < numFaces; f++) {
        const a = faces[f * 3] * 3, b = faces[f * 3 + 1] * 3, c = faces[f * 3 + 2] * 3;
        const lx = Math.min(restPositions[a], restPositions[b], restPositions[c]);
        const ly = Math.min(restPositions[a + 1], restPositions[b + 1], restPositions[c + 1]);
        const lz = Math.min(restPositions[a + 2], restPositions[b + 2], restPositions[c + 2]);
        const hx = Math.max(restPositions[a], restPositions[b], restPositions[c]);
        const hy = Math.max(restPositions[a + 1], restPositions[b + 1], restPositions[c + 1]);
        const hz = Math.max(restPositions[a + 2], restPositions[b + 2], restPositions[c + 2]);
        fLo[f * 3] = lx; fLo[f * 3 + 1] = ly; fLo[f * 3 + 2] = lz;
        fHi[f * 3] = hx; fHi[f * 3 + 1] = hy; fHi[f * 3 + 2] = hz;
        const ext = Math.max(hx - lx, hy - ly, hz - lz);
        if (ext > maxFaceExt) maxFaceExt = ext;
      }
      const cell = (r + 0.5 * maxFaceExt) * 1.001 + 1e-6;
      const invCell = 1 / cell;
      const fBuckets = new Map<number, number[]>();
      for (let f = 0; f < numFaces; f++) {
        const cx = Math.floor(0.5 * (fLo[f * 3] + fHi[f * 3]) * invCell);
        const cy = Math.floor(0.5 * (fLo[f * 3 + 1] + fHi[f * 3 + 1]) * invCell);
        const cz = Math.floor(0.5 * (fLo[f * 3 + 2] + fHi[f * 3 + 2]) * invCell);
        const k = hashKey(cx, cy, cz);
        let list = fBuckets.get(k);
        if (!list) { list = []; fBuckets.set(k, list); }
        list.push(f);
      }
      for (let v = 0; v < numVertices; v++) {
        const px = restPositions[v * 3], py = restPositions[v * 3 + 1], pz = restPositions[v * 3 + 2];
        const cx = Math.floor(px * invCell), cy = Math.floor(py * invCell), cz = Math.floor(pz * invCell);
        const loX = px - rPad, loY = py - rPad, loZ = pz - rPad;
        const hiX = px + rPad, hiY = py + rPad, hiZ = pz + rPad;
        const fSet = vtSets[v];
        for (let dz = -1; dz <= 1; dz++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const list = fBuckets.get(hashKey(cx + dx, cy + dy, cz + dz));
              if (!list) continue;
              for (let idx = 0; idx < list.length; idx++) {
                const f = list[idx];
                if (fSet.has(f)) continue;
                if (fHi[f * 3] < loX || fLo[f * 3] > hiX ||
                    fHi[f * 3 + 1] < loY || fLo[f * 3 + 1] > hiY ||
                    fHi[f * 3 + 2] < loZ || fLo[f * 3 + 2] > hiZ) continue;
                const t0 = faces[f * 3], t1 = faces[f * 3 + 1], t2 = faces[f * 3 + 2];
                if (v === t0 || v === t1 || v === t2) continue;
                const cl = triangleClosestPoint(
                  restPositions[t0 * 3], restPositions[t0 * 3 + 1], restPositions[t0 * 3 + 2],
                  restPositions[t1 * 3], restPositions[t1 * 3 + 1], restPositions[t1 * 3 + 2],
                  restPositions[t2 * 3], restPositions[t2 * 3 + 1], restPositions[t2 * 3 + 2],
                  px, py, pz,
                );
                if (cl.d2 < rSq) fSet.add(f);
              }
            }
          }
        }
      }
    }

    // 2. EE rest-proximity exclusions
    if (numEdges > 0) {
      let maxEdgeExt = 0;
      const eLo = new Float32Array(numEdges * 3);
      const eHi = new Float32Array(numEdges * 3);
      for (let e = 0; e < numEdges; e++) {
        const a = edges[e * 2] * 3, b = edges[e * 2 + 1] * 3;
        const lx = Math.min(restPositions[a], restPositions[b]);
        const ly = Math.min(restPositions[a + 1], restPositions[b + 1]);
        const lz = Math.min(restPositions[a + 2], restPositions[b + 2]);
        const hx = Math.max(restPositions[a], restPositions[b]);
        const hy = Math.max(restPositions[a + 1], restPositions[b + 1]);
        const hz = Math.max(restPositions[a + 2], restPositions[b + 2]);
        eLo[e * 3] = lx; eLo[e * 3 + 1] = ly; eLo[e * 3 + 2] = lz;
        eHi[e * 3] = hx; eHi[e * 3 + 1] = hy; eHi[e * 3 + 2] = hz;
        const ext = Math.max(hx - lx, hy - ly, hz - lz);
        if (ext > maxEdgeExt) maxEdgeExt = ext;
      }
      const cell = (r + maxEdgeExt) * 1.001 + 1e-6;
      const invCell = 1 / cell;
      const eBuckets = new Map<number, number[]>();
      for (let e = 0; e < numEdges; e++) {
        const cx = Math.floor(0.5 * (eLo[e * 3] + eHi[e * 3]) * invCell);
        const cy = Math.floor(0.5 * (eLo[e * 3 + 1] + eHi[e * 3 + 1]) * invCell);
        const cz = Math.floor(0.5 * (eLo[e * 3 + 2] + eHi[e * 3 + 2]) * invCell);
        const k = hashKey(cx, cy, cz);
        let list = eBuckets.get(k);
        if (!list) { list = []; eBuckets.set(k, list); }
        list.push(e);
      }
      for (let e0 = 0; e0 < numEdges; e0++) {
        const a0 = edges[e0 * 2], a1 = edges[e0 * 2 + 1];
        const cx = Math.floor(0.5 * (eLo[e0 * 3] + eHi[e0 * 3]) * invCell);
        const cy = Math.floor(0.5 * (eLo[e0 * 3 + 1] + eHi[e0 * 3 + 1]) * invCell);
        const cz = Math.floor(0.5 * (eLo[e0 * 3 + 2] + eHi[e0 * 3 + 2]) * invCell);
        const loX = eLo[e0 * 3] - rPad, loY = eLo[e0 * 3 + 1] - rPad, loZ = eLo[e0 * 3 + 2] - rPad;
        const hiX = eHi[e0 * 3] + rPad, hiY = eHi[e0 * 3 + 1] + rPad, hiZ = eHi[e0 * 3 + 2] + rPad;
        for (let dz = -1; dz <= 1; dz++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const list = eBuckets.get(hashKey(cx + dx, cy + dy, cz + dz));
              if (!list) continue;
              for (let idx = 0; idx < list.length; idx++) {
                const e1 = list[idx];
                if (e1 <= e0) continue;
                if (eeSets[e0].has(e1)) continue;
                if (eHi[e1 * 3] < loX || eLo[e1 * 3] > hiX ||
                    eHi[e1 * 3 + 1] < loY || eLo[e1 * 3 + 1] > hiY ||
                    eHi[e1 * 3 + 2] < loZ || eLo[e1 * 3 + 2] > hiZ) continue;
                const b0 = edges[e1 * 2], b1 = edges[e1 * 2 + 1];
                if (a0 === b0 || a0 === b1 || a1 === b0 || a1 === b1) continue;
                const cl = closestEdgeEdge(
                  restPositions[a0 * 3], restPositions[a0 * 3 + 1], restPositions[a0 * 3 + 2],
                  restPositions[a1 * 3], restPositions[a1 * 3 + 1], restPositions[a1 * 3 + 2],
                  restPositions[b0 * 3], restPositions[b0 * 3 + 1], restPositions[b0 * 3 + 2],
                  restPositions[b1 * 3], restPositions[b1 * 3 + 1], restPositions[b1 * 3 + 2],
                  edgeEps,
                );
                if (cl.d2 < rSq) {
                  eeSets[e0].add(e1);
                  eeSets[e1].add(e0);
                }
              }
            }
          }
        }
      }
    }
  }

  const packCSR = (sets: Set<number>[]): CSRGraph => {
    const rowPtr = new Uint32Array(sets.length + 1);
    let total = 0;
    for (let i = 0; i < sets.length; i++) {
      total += sets[i].size;
      rowPtr[i + 1] = total;
    }
    const colIndices = new Uint32Array(total);
    let off = 0;
    for (let i = 0; i < sets.length; i++) {
      const arr = Array.from(sets[i]);
      arr.sort((a, b) => a - b);
      for (let j = 0; j < arr.length; j++) {
        colIndices[off++] = arr[j];
      }
    }
    return { rowPtr, colIndices };
  };

  return {
    vtExcluded: packCSR(vtSets),
    eeExcluded: packCSR(eeSets),
  };
}

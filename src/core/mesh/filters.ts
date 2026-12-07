/**
 * Topological k-ring and optional rest-proximity contact exclusion filter tables.
 * Matches upstream `zhojyu/nedo/nedo/collision/topology.py::contact_filter_keys`.
 *
 * Stored as CSR tables (rowPtr + sorted target primitive IDs) so WGSL shaders can
 * binary-search exclusions in pure 32-bit u32 arithmetic (no 64-bit integer keys needed!).
 */

import type { CSRGraph } from './topology.ts';

export interface ContactExclusionFilters {
  /** For each vertex v (0..numVertices-1), sorted list of excluded face IDs. */
  readonly vtExcluded: CSRGraph;
  /** For each edge e (0..numEdges-1), sorted list of excluded edge IDs. */
  readonly eeExcluded: CSRGraph;
}

/**
 * Compute k-ring vertex-triangle and edge-edge topological exclusion filters.
 * Note: shared-vertex pairs are already excluded directly in narrowphase,
 * while k-ring >= 2 excludes nearby faces/edges within `rings - 1` hops.
 */
export function buildContactExclusionFilters(
  faces: Uint32Array,
  edges: Uint32Array,
  numVertices: number,
  rings = 2,
): ContactExclusionFilters {
  const numFaces = faces.length / 3;
  const numEdges = edges.length / 2;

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
  const vtLists: number[][] = new Array(numVertices);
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

    // Collect unique faces incident to any vertex in `nv` (excluding faces already containing `v`?
    // Keep all faces in k-ring just like upstream `near @ face_vertices.T`, sorted for binary search)
    const fSet = new Set<number>();
    for (let i = 0; i < nv.length; i++) {
      const vf = vertFaces[nv[i]];
      for (let j = 0; j < vf.length; j++) {
        fSet.add(vf[j]);
      }
    }
    const fArr = Array.from(fSet);
    fArr.sort((a, b) => a - b);
    vtLists[v] = fArr;
  }

  // Build EE exclusions: edge e excludes all edges incident to k-ring of either endpoint (excluding e itself)
  const eeLists: number[][] = new Array(numEdges);
  for (let e = 0; e < numEdges; e++) {
    const u = edges[e * 2];
    const v = edges[e * 2 + 1];
    const eSet = new Set<number>();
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
    const eArr = Array.from(eSet);
    eArr.sort((a, b) => a - b);
    eeLists[e] = eArr;
  }

  const packCSR = (lists: number[][]): CSRGraph => {
    const rowPtr = new Uint32Array(lists.length + 1);
    let total = 0;
    for (let i = 0; i < lists.length; i++) {
      total += lists[i].length;
      rowPtr[i + 1] = total;
    }
    const colIndices = new Uint32Array(total);
    let off = 0;
    for (let i = 0; i < lists.length; i++) {
      const list = lists[i];
      for (let j = 0; j < list.length; j++) {
        colIndices[off++] = list[j];
      }
    }
    return { rowPtr, colIndices };
  };

  return {
    vtExcluded: packCSR(vtLists),
    eeExcluded: packCSR(eeLists),
  };
}

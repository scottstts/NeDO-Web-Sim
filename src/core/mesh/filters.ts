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

export interface StitchFilterEntry {
  readonly i: number;
  readonly j: number;
  readonly k: number;
  readonly r: number;
}

/**
 * Compute k-ring vertex-triangle and edge-edge topological exclusion filters,
 * plus optional stitch equivalence exclusions (matching upstream
 * `zhojyu/nedo/nedo/collision/topology.py::stitch_contact_filter_keys`) and
 * optional rest-proximity exclusions (`nedo/collision/hash.py::_add_rest_exclusions`).
 * Note: raw shared-vertex pairs are already excluded directly in narrowphase,
 * while stitch exclusions merge stitched seam vertices into topological equivalence classes,
 * k-ring >= 2 excludes nearby faces/edges within `rings - 1` hops, and
 * `restExclusionRadius > 0` excludes non-shared pairs closer than `restExclusionRadius` at rest.
 */
export function buildContactExclusionFilters(
  faces: Uint32Array,
  edges: Uint32Array,
  numVertices: number,
  rings = 2,
  restPositions?: Float32Array,
  restExclusionRadius = 0,
  edgeEps = 1e-5,
  stitches?: ReadonlyArray<StitchFilterEntry>,
  vertexRestExclusionRadius?: Float32Array,
  vertBodyIds?: Uint32Array,
): ContactExclusionFilters {
  const numFaces = faces.length / 3;
  const numEdges = edges.length / 2;
  const hasStitches = Boolean(stitches && stitches.length > 0);

  const vtSets: Set<number>[] = Array.from({ length: numVertices }, () => new Set<number>());
  const eeSets: Set<number>[] = Array.from({ length: numEdges }, () => new Set<number>());

  if ((rings >= 2 || hasStitches) && (numFaces > 0 || numEdges > 0)) {
    // Union-find equivalence classes for stitched vertices (exact match to upstream stitch_contact_filter_keys)
    const parent = new Int32Array(numVertices);
    for (let v = 0; v < numVertices; v++) parent[v] = v;
    const find = (x: number): number => {
      let r = x;
      while (parent[r] !== r) r = parent[r];
      while (parent[x] !== r) {
        const nxt = parent[x];
        parent[x] = r;
        x = nxt;
      }
      return r;
    };
    const union = (a: number, b: number): void => {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) parent[rb] = ra;
    };

    const inserted = new Map<number, number[]>();
    if (stitches && stitches.length > 0) {
      for (let s = 0; s < stitches.length; s++) {
        const st = stitches[s];
        if (st.r <= 0.0) {
          union(st.i, st.j);
        } else if (st.r >= 1.0) {
          union(st.i, st.k);
        }
      }
      for (let s = 0; s < stitches.length; s++) {
        const st = stitches[s];
        if (st.r > 0.0 && st.r < 1.0) {
          const gj = find(st.j);
          const gk = find(st.k);
          const u = gj < gk ? gj : gk;
          const v = gj < gk ? gk : gj;
          const key = u * numVertices + v;
          let list = inserted.get(key);
          if (!list) {
            list = [];
            inserted.set(key, list);
          }
          const gi = find(st.i);
          if (!list.includes(gi)) list.push(gi);
        }
      }
    }

    const groups = new Int32Array(numVertices);
    for (let v = 0; v < numVertices; v++) groups[v] = find(v);

    // Group -> incident faces/edges and 1-ring group adjacency
    const adj: Set<number>[] = Array.from({ length: numVertices }, () => new Set<number>());
    const groupFaces: number[][] = Array.from({ length: numVertices }, () => []);
    const groupEdges: number[][] = Array.from({ length: numVertices }, () => []);
    const edgeGroupLists: number[][] = new Array(numEdges);

    for (let e = 0; e < numEdges; e++) {
      const gu = groups[edges[e * 2]];
      const gv = groups[edges[e * 2 + 1]];
      const u = gu < gv ? gu : gv;
      const v = gu < gv ? gv : gu;
      const ins = inserted.get(u * numVertices + v);
      const gList: number[] = gu === gv ? [gu] : [gu, gv];
      if (ins) {
        for (let k = 0; k < ins.length; k++) {
          if (!gList.includes(ins[k])) gList.push(ins[k]);
        }
      }
      edgeGroupLists[e] = gList;
      for (let a = 0; a < gList.length; a++) {
        const ga = gList[a];
        groupEdges[ga].push(e);
        if (rings >= 2) {
          for (let b = 0; b < gList.length; b++) {
            if (a !== b) adj[ga].add(gList[b]);
          }
        }
      }
    }

    for (let f = 0; f < numFaces; f++) {
      const ga = groups[faces[f * 3]];
      const gb = groups[faces[f * 3 + 1]];
      const gc = groups[faces[f * 3 + 2]];
      const fGroups: number[] = [ga];
      if (!fGroups.includes(gb)) fGroups.push(gb);
      if (!fGroups.includes(gc)) fGroups.push(gc);
      if (inserted.size > 0) {
        const pairs: [number, number][] = [[ga, gb], [gb, gc], [gc, ga]];
        for (let p = 0; p < 3; p++) {
          const [p0, p1] = pairs[p];
          const u = p0 < p1 ? p0 : p1;
          const v = p0 < p1 ? p1 : p0;
          const ins = inserted.get(u * numVertices + v);
          if (ins) {
            for (let k = 0; k < ins.length; k++) {
              if (!fGroups.includes(ins[k])) fGroups.push(ins[k]);
            }
          }
        }
      }
      for (let k = 0; k < fGroups.length; k++) {
        groupFaces[fGroups[k]].push(f);
      }
    }

    const hops = Math.max(0, rings - 1);
    const nearGroups = new Map<number, number[]>();
    const visited = new Int32Array(numVertices).fill(-1);
    const queue = new Int32Array(numVertices);
    const dist = new Int32Array(numVertices);

    const getNearGroups = (gRoot: number): number[] => {
      let ng = nearGroups.get(gRoot);
      if (ng) return ng;
      if (hops === 0) {
        ng = [gRoot];
        nearGroups.set(gRoot, ng);
        return ng;
      }
      let head = 0;
      let tail = 0;
      visited[gRoot] = gRoot;
      queue[tail++] = gRoot;
      dist[gRoot] = 0;
      while (head < tail) {
        const cur = queue[head++];
        const d = dist[cur];
        if (d < hops) {
          for (const nxt of adj[cur]) {
            if (visited[nxt] !== gRoot) {
              visited[nxt] = gRoot;
              dist[nxt] = d + 1;
              queue[tail++] = nxt;
            }
          }
        }
      }
      ng = Array.from(queue.subarray(0, tail));
      nearGroups.set(gRoot, ng);
      return ng;
    };

    for (let v = 0; v < numVertices; v++) {
      const ng = getNearGroups(groups[v]);
      const fSet = vtSets[v];
      for (let i = 0; i < ng.length; i++) {
        const gf = groupFaces[ng[i]];
        for (let j = 0; j < gf.length; j++) {
          const f = gf[j];
          // Skip raw shared-vertex faces (already excluded directly in narrowphase registers)
          if (faces[f * 3] === v || faces[f * 3 + 1] === v || faces[f * 3 + 2] === v) continue;
          fSet.add(f);
        }
      }
    }

    for (let e = 0; e < numEdges; e++) {
      const a0 = edges[e * 2];
      const a1 = edges[e * 2 + 1];
      const eSet = eeSets[e];
      const gList = edgeGroupLists[e];
      for (let gIdx = 0; gIdx < gList.length; gIdx++) {
        const ng = getNearGroups(gList[gIdx]);
        for (let i = 0; i < ng.length; i++) {
          const ge = groupEdges[ng[i]];
          for (let j = 0; j < ge.length; j++) {
            const e1 = ge[j];
            if (e1 === e) continue;
            const b0 = edges[e1 * 2];
            const b1 = edges[e1 * 2 + 1];
            if (a0 === b0 || a0 === b1 || a1 === b0 || a1 === b1) continue;
            eSet.add(e1);
          }
        }
      }
    }
  }

  // Optional rest-proximity exclusions (matches upstream SurfaceDetector._add_rest_exclusions)
  let maxRestR = restExclusionRadius;
  if (vertexRestExclusionRadius && vertexRestExclusionRadius.length >= numVertices) {
    for (let v = 0; v < numVertices; v++) {
      if (vertexRestExclusionRadius[v] > maxRestR) maxRestR = vertexRestExclusionRadius[v];
    }
  }
  if (restPositions && maxRestR > 0 && (numFaces > 0 || numEdges > 0)) {
    const r = maxRestR;
    const rPad = r + 1e-6;
    const vR = vertexRestExclusionRadius && vertexRestExclusionRadius.length >= numVertices ? vertexRestExclusionRadius : null;
    const vB = vertBodyIds && vertBodyIds.length >= numVertices ? vertBodyIds : null;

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
                const sameBody = !vB || vB[v] === vB[t0];
                const pairR =
                  vR && sameBody
                    ? Math.max(restExclusionRadius, vR[v], vR[t0], vR[t1], vR[t2])
                    : restExclusionRadius;
                if (pairR <= 0) continue;
                const cl = triangleClosestPoint(
                  restPositions[t0 * 3], restPositions[t0 * 3 + 1], restPositions[t0 * 3 + 2],
                  restPositions[t1 * 3], restPositions[t1 * 3 + 1], restPositions[t1 * 3 + 2],
                  restPositions[t2 * 3], restPositions[t2 * 3 + 1], restPositions[t2 * 3 + 2],
                  px, py, pz,
                );
                if (cl.d2 < pairR * pairR) fSet.add(f);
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
                const sameBody = !vB || vB[a0] === vB[b0];
                const pairR =
                  vR && sameBody
                    ? Math.max(restExclusionRadius, vR[a0], vR[a1], vR[b0], vR[b1])
                    : restExclusionRadius;
                if (pairR <= 0) continue;
                const cl = closestEdgeEdge(
                  restPositions[a0 * 3], restPositions[a0 * 3 + 1], restPositions[a0 * 3 + 2],
                  restPositions[a1 * 3], restPositions[a1 * 3 + 1], restPositions[a1 * 3 + 2],
                  restPositions[b0 * 3], restPositions[b0 * 3 + 1], restPositions[b0 * 3 + 2],
                  restPositions[b1 * 3], restPositions[b1 * 3 + 1], restPositions[b1 * 3 + 2],
                  edgeEps,
                );
                if (cl.d2 < pairR * pairR) {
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

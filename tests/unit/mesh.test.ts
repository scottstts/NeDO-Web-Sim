import { describe, expect, it } from 'vitest';
import {
  createClothGrid,
  createTetBox,
  createTetSphere,
} from '../../src/core/mesh/primitives.ts';
import {
  buildClothTopology,
  buildMeshGraphCSR,
  buildTetTopology,
  buildVertexToCornerCSR,
} from '../../src/core/mesh/topology.ts';
import { buildContactExclusionFilters } from '../../src/core/mesh/filters.ts';
import {
  computeBarycentricEmbedding,
  createClothSurfaceSocket,
  createTetSurfaceSocket,
  sampleSurfaceSocket,
  weldSurfaceMesh,
} from '../../src/core/mesh/embedding.ts';
import { validateClothMesh, validateTetMesh } from '../../src/core/mesh/validate.ts';
import { MeshValidationError } from '../../src/core/types.ts';

describe('Mesh primitives, validation, topology, filters, welding, and embedding', () => {
  it('generates valid cloth grids, tet boxes, and tet spheres', () => {
    const cloth = createClothGrid({ width: 1.0, height: 1.0, segmentsX: 6, segmentsY: 6 });
    expect(validateClothMesh(cloth.positions, cloth.triangles).valid).toBe(true);
    const cTopo = buildClothTopology(cloth.positions, cloth.triangles);
    expect(cTopo.numVertices).toBe(49);
    expect(cTopo.numFaces).toBe(72);
    expect(cTopo.numHinges).toBeGreaterThan(0);

    const box = createTetBox({ size: [0.3, 0.3, 0.3], cells: [2, 2, 2] });
    expect(validateTetMesh(box.positions, box.tetrahedra).valid).toBe(true);
    const bTopo = buildTetTopology(box.positions, box.tetrahedra);
    expect(bTopo.numTets).toBe(48);
    expect(bTopo.numSurfaceFaces).toBe(48); // 6 cube faces * 2x2 cells * 2 tris
    let totalVol = 0;
    for (let t = 0; t < bTopo.numTets; t++) totalVol += bTopo.tetVolume[t];
    expect(totalVol).toBeCloseTo(0.027, 5);

    const sphere = createTetSphere({ radius: 0.15, resolution: 4 });
    expect(validateTetMesh(sphere.positions, sphere.tetrahedra).valid).toBe(true);
    const sTopo = buildTetTopology(sphere.positions, sphere.tetrahedra);
    expect(sTopo.numSurfaceFaces).toBe(6 * 4 * 4 * 2);
  });

  it('catches invalid cloth and tet meshes with structured MeshValidationError', () => {
    // Degenerate zero-area triangle
    const badPos = new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]);
    const badTri = new Uint32Array([0, 1, 2]);
    expect(() => buildClothTopology(badPos, badTri)).toThrow(MeshValidationError);

    // Inverted tetrahedron
    const tetPos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1]);
    const tetIdx = new Uint32Array([0, 1, 2, 3]);
    expect(() => buildTetTopology(tetPos, tetIdx, false)).toThrow(MeshValidationError);
    // fixInvertedRestTets repairs winding automatically
    const fixed = buildTetTopology(tetPos, tetIdx, true);
    expect(fixed.tetVolume[0]).toBeGreaterThan(0);
  });

  it('builds consistent CSR graphs and k-ring exclusion filters', () => {
    const cloth = createClothGrid({ segmentsX: 3, segmentsY: 3 });
    const topo = buildClothTopology(cloth.positions, cloth.triangles);
    const csr = buildMeshGraphCSR(topo.graphEdges, topo.numVertices);
    // Every vertex includes itself (self-loop) + neighbors
    for (let v = 0; v < topo.numVertices; v++) {
      const nbrs = csr.colIndices.subarray(csr.rowPtr[v], csr.rowPtr[v + 1]);
      expect(nbrs.includes(v)).toBe(true);
    }

    const v2f = buildVertexToCornerCSR(topo.faces, 3, topo.numVertices);
    expect(v2f.colIndices.length).toBe(topo.numFaces * 3);

    const filters = buildContactExclusionFilters(topo.faces, topo.edges, topo.numVertices, 2);
    expect(filters.vtExcluded.rowPtr.length).toBe(topo.numVertices + 1);
    expect(filters.eeExcluded.rowPtr.length).toBe(topo.numEdges + 1);
    // Corner vertex 0 should exclude incident faces
    expect(filters.vtExcluded.rowPtr[1] - filters.vtExcluded.rowPtr[0]).toBeGreaterThanOrEqual(2);
  });

  it('welds UV-seam duplicate vertices and embeds surface vertices in a tet cage accurately', () => {
    // Two triangles sharing an edge with duplicated seam vertices
    const dupPos = new Float32Array([
      0, 0, 0,  1, 0, 0,  0, 1, 0, // tri 0
      1, 0, 0,  1, 1, 0,  0, 1, 0, // tri 1 (verts 3 and 5 duplicate 1 and 2)
    ]);
    const dupTri = new Uint32Array([0, 1, 2, 3, 4, 5]);
    const welded = weldSurfaceMesh(dupPos, dupTri);
    expect(welded.simVertexCount).toBe(4);
    expect(welded.removedDuplicates).toBe(2);
    expect(welded.renderToSim[3]).toBe(welded.renderToSim[1]);
    expect(welded.renderToSim[5]).toBe(welded.renderToSim[2]);

    // Barycentric embedding: recover exact interior/surface points from tet coordinates
    const box = createTetBox({ size: [0.4, 0.4, 0.4], cells: [2, 2, 2], center: [0, 0, 0] });
    const probes = new Float32Array([0, 0, 0, 0.15, -0.1, 0.05, -0.19, 0.19, 0.19]);
    const embed = computeBarycentricEmbedding(probes, box.positions, box.tetrahedra);
    expect(embed.exteriorCount).toBe(0);
    for (let v = 0; v < 3; v++) {
      const t = embed.tetIds[v];
      let rx = 0, ry = 0, rz = 0;
      for (let c = 0; c < 4; c++) {
        const w = embed.weights[v * 4 + c];
        const idx = box.tetrahedra[t * 4 + c];
        rx += w * box.positions[idx * 3];
        ry += w * box.positions[idx * 3 + 1];
        rz += w * box.positions[idx * 3 + 2];
      }
      expect(rx).toBeCloseTo(probes[v * 3], 5);
      expect(ry).toBeCloseTo(probes[v * 3 + 1], 5);
      expect(rz).toBeCloseTo(probes[v * 3 + 2], 5);
    }
  });

  it('evaluates tet and cloth surface sockets accurately under rigid rotation and deformation', () => {
    const box = createTetBox({ size: [0.4, 0.4, 0.4], cells: [2, 2, 2], center: [0, 0, 0] });
    const socket = createTetSurfaceSocket([0.1, 0.2, 0.05], [0, 1, 0], box.positions, box.tetrahedra);

    // 90-deg rotation around Z + translation [1, 2, 3]
    const rotated = new Float32Array(box.positions.length);
    for (let i = 0; i < box.vertexCount; i++) {
      const x = box.positions[i * 3], y = box.positions[i * 3 + 1], z = box.positions[i * 3 + 2];
      rotated[i * 3] = -y + 1.0;
      rotated[i * 3 + 1] = x + 2.0;
      rotated[i * 3 + 2] = z + 3.0;
    }
    const sample = sampleSurfaceSocket(socket, rotated);
    expect(sample.position[0]).toBeCloseTo(-0.2 + 1.0, 4);
    expect(sample.position[1]).toBeCloseTo(0.1 + 2.0, 4);
    expect(sample.position[2]).toBeCloseTo(0.05 + 3.0, 4);
    // Rest normal [0, 1, 0] rotates to [-1, 0, 0]
    expect(sample.normal[0]).toBeCloseTo(-1.0, 4);
    expect(sample.normal[1]).toBeCloseTo(0.0, 4);
    expect(sample.normal[2]).toBeCloseTo(0.0, 4);
    // Orthonormal frame check
    const dotNT = sample.normal[0] * sample.tangent[0] + sample.normal[1] * sample.tangent[1] + sample.normal[2] * sample.tangent[2];
    expect(Math.abs(dotNT)).toBeLessThan(1e-5);

    // Cloth triangle socket
    const triPos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const cSocket = createClothSurfaceSocket(0, 1, 2, 0.25, 0.5, 0.25);
    const cSample = sampleSurfaceSocket(cSocket, triPos);
    expect(cSample.position[0]).toBeCloseTo(0.5, 5);
    expect(cSample.position[1]).toBeCloseTo(0.0, 5);
    expect(cSample.position[2]).toBeCloseTo(0.25, 5);
    expect(Math.abs(cSample.normal[1])).toBeCloseTo(1.0, 5);
  });
});

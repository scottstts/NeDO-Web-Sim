import {
  ConfigValidationError,
  MeshValidationError,
  type ClothMaterial,
  type MeshValidationIssue,
  type SoftBodyMaterial,
} from '../types.ts';

export interface MeshValidationReport {
  readonly valid: boolean;
  readonly vertexCount: number;
  readonly elementCount: number;
  readonly issues: readonly MeshValidationIssue[];
}

export function validateClothMaterial(mat: ClothMaterial): void {
  if (!Number.isFinite(mat.density) || mat.density <= 0) {
    throw new ConfigValidationError(`Cloth material density must be finite and > 0 (got ${mat.density}).`);
  }
  if (!Number.isFinite(mat.triKe) || mat.triKe < 0) {
    throw new ConfigValidationError(`Cloth material triKe must be finite and >= 0 (got ${mat.triKe}).`);
  }
  if (!Number.isFinite(mat.triKa) || mat.triKa < 0) {
    throw new ConfigValidationError(`Cloth material triKa must be finite and >= 0 (got ${mat.triKa}).`);
  }
  if (!Number.isFinite(mat.edgeKe) || mat.edgeKe < 0) {
    throw new ConfigValidationError(`Cloth material edgeKe must be finite and >= 0 (got ${mat.edgeKe}).`);
  }
  if (!Number.isFinite(mat.friction) || mat.friction < 0) {
    throw new ConfigValidationError(`Cloth material friction must be finite and >= 0 (got ${mat.friction}).`);
  }
  if (mat.clothFriction !== undefined && (!Number.isFinite(mat.clothFriction) || mat.clothFriction < 0)) {
    throw new ConfigValidationError(`Cloth material clothFriction must be >= 0 (got ${mat.clothFriction}).`);
  }
  if (mat.dampingRate !== undefined && (!Number.isFinite(mat.dampingRate) || mat.dampingRate < 0)) {
    throw new ConfigValidationError(`Cloth material dampingRate must be >= 0 (got ${mat.dampingRate}).`);
  }
  if (mat.strainDamping !== undefined && (!Number.isFinite(mat.strainDamping) || mat.strainDamping < 0)) {
    throw new ConfigValidationError(`Cloth material strainDamping must be >= 0 (got ${mat.strainDamping}).`);
  }
  if (mat.contactRadius !== undefined && (!Number.isFinite(mat.contactRadius) || mat.contactRadius < 0)) {
    throw new ConfigValidationError(`Cloth material contactRadius must be >= 0 (got ${mat.contactRadius}).`);
  }
}

export function validateSoftBodyMaterial(mat: SoftBodyMaterial): void {
  if (!Number.isFinite(mat.density) || mat.density <= 0) {
    throw new ConfigValidationError(`SoftBody density must be finite and > 0 (got ${mat.density}).`);
  }
  if (!Number.isFinite(mat.youngModulus) || mat.youngModulus <= 0) {
    throw new ConfigValidationError(`SoftBody youngModulus must be finite and > 0 (got ${mat.youngModulus}).`);
  }
  if (!Number.isFinite(mat.poissonRatio) || mat.poissonRatio <= -1.0 || mat.poissonRatio >= 0.4999) {
    throw new ConfigValidationError(
      `SoftBody poissonRatio must lie in (-1, 0.4999) (got ${mat.poissonRatio}).`,
    );
  }
  if (!Number.isFinite(mat.friction) || mat.friction < 0) {
    throw new ConfigValidationError(`SoftBody friction must be finite and >= 0 (got ${mat.friction}).`);
  }
  if (mat.clothFriction !== undefined && (!Number.isFinite(mat.clothFriction) || mat.clothFriction < 0)) {
    throw new ConfigValidationError(`SoftBody clothFriction must be >= 0 (got ${mat.clothFriction}).`);
  }
  if (mat.dampingRate !== undefined && (!Number.isFinite(mat.dampingRate) || mat.dampingRate < 0)) {
    throw new ConfigValidationError(`SoftBody dampingRate must be >= 0 (got ${mat.dampingRate}).`);
  }
  if (mat.strainDamping !== undefined && (!Number.isFinite(mat.strainDamping) || mat.strainDamping < 0)) {
    throw new ConfigValidationError(`SoftBody strainDamping must be >= 0 (got ${mat.strainDamping}).`);
  }
  if (mat.contactRadius !== undefined && (!Number.isFinite(mat.contactRadius) || mat.contactRadius < 0)) {
    throw new ConfigValidationError(`SoftBody contactRadius must be >= 0 (got ${mat.contactRadius}).`);
  }
}

/**
 * Validate a cloth triangle mesh (finite positions, valid indices, positive rest areas, manifold edges <= 2 faces).
 */
export function validateClothMesh(
  positions: Float32Array,
  triangles: Uint32Array | Uint16Array,
): MeshValidationReport {
  const issues: MeshValidationIssue[] = [];
  if (positions.length % 3 !== 0 || positions.length === 0) {
    issues.push({
      kind: 'non_finite',
      elementIndex: 0,
      message: `positions length (${positions.length}) must be a positive multiple of 3.`,
    });
  }
  if (triangles.length % 3 !== 0 || triangles.length === 0) {
    issues.push({
      kind: 'degenerate_triangle',
      elementIndex: 0,
      message: `triangles length (${triangles.length}) must be a positive multiple of 3.`,
    });
  }

  const numVerts = Math.floor(positions.length / 3);
  const numTris = Math.floor(triangles.length / 3);

  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) {
      issues.push({
        kind: 'non_finite',
        elementIndex: Math.floor(i / 3),
        message: `Vertex ${Math.floor(i / 3)} has non-finite coordinate at component ${i % 3}.`,
      });
      if (issues.length >= 32) break;
    }
  }

  const edgeCounts = new Map<number, number>();
  const used = new Uint8Array(numVerts);

  for (let f = 0; f < numTris; f++) {
    const i0 = triangles[f * 3];
    const i1 = triangles[f * 3 + 1];
    const i2 = triangles[f * 3 + 2];

    if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts) {
      issues.push({
        kind: 'index_out_of_bounds',
        elementIndex: f,
        message: `Triangle ${f} references vertex index >= ${numVerts} (${i0}, ${i1}, ${i2}).`,
      });
      continue;
    }
    if (i0 === i1 || i1 === i2 || i2 === i0) {
      issues.push({
        kind: 'duplicate_vertex_index',
        elementIndex: f,
        message: `Triangle ${f} has duplicate vertex indices (${i0}, ${i1}, ${i2}).`,
      });
      continue;
    }

    used[i0] = 1;
    used[i1] = 1;
    used[i2] = 1;

    const ax = positions[i1 * 3] - positions[i0 * 3];
    const ay = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const az = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];
    const bx = positions[i2 * 3] - positions[i0 * 3];
    const by = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const bz = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];
    const cx = ay * bz - az * by;
    const cy = az * bx - ax * bz;
    const cz = ax * by - ay * bx;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    if (!(area > 1e-12)) {
      issues.push({
        kind: 'degenerate_triangle',
        elementIndex: f,
        message: `Triangle ${f} has degenerate rest area (${area}). Remove zero-area faces or weld duplicate vertices.`,
      });
    }

    const pairs: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [u, v] of pairs) {
      const lo = u < v ? u : v;
      const hi = u < v ? v : u;
      const key = lo * numVerts + hi;
      const count = (edgeCounts.get(key) ?? 0) + 1;
      edgeCounts.set(key, count);
      if (count === 3) {
        issues.push({
          kind: 'non_manifold_edge',
          elementIndex: f,
          message: `Edge (${lo}, ${hi}) belongs to > 2 triangles (non-manifold cloth topology).`,
        });
      }
    }
    if (issues.length >= 64) break;
  }

  if (issues.length < 64) {
    for (let v = 0; v < numVerts; v++) {
      if (used[v] === 0) {
        issues.push({
          kind: 'unreferenced_vertex',
          elementIndex: v,
          message: `Vertex ${v} is not referenced by any triangle (zero mass).`,
        });
        if (issues.length >= 64) break;
      }
    }
  }

  return {
    valid: issues.length === 0,
    vertexCount: numVerts,
    elementCount: numTris,
    issues,
  };
}

/**
 * Validate a tetrahedral volumetric mesh (finite coords, valid indices, strictly positive rest volumes, no orphan verts).
 */
export function validateTetMesh(
  positions: Float32Array,
  tetrahedra: Uint32Array,
): MeshValidationReport {
  const issues: MeshValidationIssue[] = [];
  if (positions.length % 3 !== 0 || positions.length === 0) {
    issues.push({
      kind: 'non_finite',
      elementIndex: 0,
      message: `positions length (${positions.length}) must be a positive multiple of 3.`,
    });
  }
  if (tetrahedra.length % 4 !== 0 || tetrahedra.length === 0) {
    issues.push({
      kind: 'degenerate_tetrahedron',
      elementIndex: 0,
      message: `tetrahedra length (${tetrahedra.length}) must be a positive multiple of 4.`,
    });
  }

  const numVerts = Math.floor(positions.length / 3);
  const numTets = Math.floor(tetrahedra.length / 4);

  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) {
      issues.push({
        kind: 'non_finite',
        elementIndex: Math.floor(i / 3),
        message: `Vertex ${Math.floor(i / 3)} has non-finite coordinate at component ${i % 3}.`,
      });
      if (issues.length >= 32) break;
    }
  }

  const used = new Uint8Array(numVerts);
  for (let t = 0; t < numTets; t++) {
    const i0 = tetrahedra[t * 4];
    const i1 = tetrahedra[t * 4 + 1];
    const i2 = tetrahedra[t * 4 + 2];
    const i3 = tetrahedra[t * 4 + 3];

    if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts || i3 >= numVerts) {
      issues.push({
        kind: 'index_out_of_bounds',
        elementIndex: t,
        message: `Tetrahedron ${t} references vertex index >= ${numVerts} (${i0}, ${i1}, ${i2}, ${i3}).`,
      });
      continue;
    }
    if (i0 === i1 || i0 === i2 || i0 === i3 || i1 === i2 || i1 === i3 || i2 === i3) {
      issues.push({
        kind: 'duplicate_vertex_index',
        elementIndex: t,
        message: `Tetrahedron ${t} has duplicate vertex indices (${i0}, ${i1}, ${i2}, ${i3}).`,
      });
      continue;
    }

    used[i0] = 1;
    used[i1] = 1;
    used[i2] = 1;
    used[i3] = 1;

    const e1x = positions[i1 * 3] - positions[i0 * 3];
    const e1y = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const e1z = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];
    const e2x = positions[i2 * 3] - positions[i0 * 3];
    const e2y = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const e2z = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];
    const e3x = positions[i3 * 3] - positions[i0 * 3];
    const e3y = positions[i3 * 3 + 1] - positions[i0 * 3 + 1];
    const e3z = positions[i3 * 3 + 2] - positions[i0 * 3 + 2];

    const cx = e2y * e3z - e2z * e3y;
    const cy = e2z * e3x - e2x * e3z;
    const cz = e2x * e3y - e2y * e3x;
    const vol = (e1x * cx + e1y * cy + e1z * cz) / 6.0;

    if (vol < -1e-14) {
      issues.push({
        kind: 'inverted_tetrahedron',
        elementIndex: t,
        message: `Tetrahedron ${t} has negative signed rest volume (${vol.toExponential(3)}). Fix winding or set fixInvertedRestTets: true.`,
      });
    } else if (!(vol > 1e-14)) {
      issues.push({
        kind: 'degenerate_tetrahedron',
        elementIndex: t,
        message: `Tetrahedron ${t} has near-zero rest volume (${vol.toExponential(3)}).`,
      });
    }
    if (issues.length >= 64) break;
  }

  if (issues.length < 64) {
    for (let v = 0; v < numVerts; v++) {
      if (used[v] === 0) {
        issues.push({
          kind: 'unreferenced_vertex',
          elementIndex: v,
          message: `Vertex ${v} does not belong to any tetrahedron (zero mass).`,
        });
        if (issues.length >= 64) break;
      }
    }
  }

  return {
    valid: issues.length === 0,
    vertexCount: numVerts,
    elementCount: numTets,
    issues,
  };
}

export function assertValidMesh(report: MeshValidationReport, label = 'mesh'): void {
  if (!report.valid) {
    const summary = report.issues
      .slice(0, 5)
      .map((i) => `  - [${i.kind}] elem ${i.elementIndex}: ${i.message}`)
      .join('\n');
    throw new MeshValidationError(
      `Invalid ${label} (${report.issues.length} issue${report.issues.length === 1 ? '' : 's'}):\n${summary}`,
      report.issues,
    );
  }
}

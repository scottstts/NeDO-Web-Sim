#!/usr/bin/env node
/**
 * End-to-end npm package integrity verification:
 * 1. Runs `npm run build`
 * 2. Runs `npm pack` to produce the real distributable .tgz tarball
 * 3. Installs the packed tarball into an isolated temporary consumer directory
 * 4. Verifies all subpath ESM imports + bundled weight loading + TypeScript declarations
 */

import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = resolve('.');
const run = (cmd, args, cwd = root) =>
  execFileSync(cmd, args, { cwd, stdio: 'pipe', encoding: 'utf8' });

console.log('1. Building library + declarations...');
run('npm', ['run', 'build']);

console.log('2. Packing npm tarball...');
const packOut = run('npm', ['pack', '--json']);
const packInfo = JSON.parse(packOut);
const tarballName = packInfo[0].filename;
const tarballPath = join(root, tarballName);
console.log(`   Packed ${tarballName} (${packInfo[0].size} bytes, ${packInfo[0].entryCount} files)`);

const consumerDir = mkdtempSync(join(tmpdir(), 'nedo-web-sim-consumer-'));
try {
  console.log(`3. Installing tarball into isolated consumer: ${consumerDir}`);
  writeFileSync(
    join(consumerDir, 'package.json'),
    JSON.stringify({ name: 'consumer-check', private: true, type: 'module' }, null, 2),
  );
  run('npm', ['install', '--no-audit', '--no-fund', tarballPath], consumerDir);

  for (const docFile of ['README.md', 'GUIDE.md', 'llms.txt', 'LICENSE', 'NOTICE']) {
    const p = join(consumerDir, 'node_modules/nedo-web-sim', docFile);
    if (!existsSync(p)) {
      throw new Error(`Expected packaged file missing from tarball: ${docFile}`);
    }
  }

  console.log('4. Verifying runtime subpath exports, documented APIs & CPU reference simulation...');
  const smokeScript = `
    import {
      createWorld,
      createClothGrid,
      createTetBox,
      weldSurfaceMesh,
      computeBarycentricEmbedding,
      createTetSurfaceSocket,
      createClothSurfaceSocket,
      sampleSurfaceSocket,
      ClothPresets,
      SoftBodyPresets,
    } from 'nedo-web-sim';
    import { loadDefaultWeights, loadRigidWeights, loadLocalDeformableWeights } from 'nedo-web-sim/weights';
    import { createWebGLReadbackBridge } from 'nedo-web-sim/webgl';
    import { countTriangleIntersections } from 'nedo-web-sim/testing';

    const w = await loadDefaultWeights('fp32');
    if (w.paramCount !== 113574) throw new Error('Unexpected paramCount: ' + w.paramCount);
    const wr = await loadRigidWeights('fp32');
    if (wr.paramCount !== 455048 || wr.modelKind !== 'rigid') throw new Error('Unexpected rigid weights: ' + wr.paramCount);
    const wl = await loadLocalDeformableWeights('fp32');
    if (wl.paramCount !== 113380 || wl.modelKind !== 'deformable-local') throw new Error('Unexpected local deformable weights: ' + wl.paramCount);

    const world = await createWorld({ backend: 'cpu-ref', solverIterations: 3, rigid: { iterations: 4 } });
    const g = createClothGrid({ segmentsX: 2, segmentsY: 2 });
    const welded = weldSurfaceMesh(g.positions, g.triangles);
    if (!welded.simPositions || !welded.simTriangles || !welded.renderToSim) {
      throw new Error('Unexpected weldSurfaceMesh result shape');
    }
    const cloth = world.addCloth({ positions: welded.simPositions, triangles: welded.simTriangles, material: ClothPresets.cotton, pinnedVertices: [0, 2], collisionGroup: 1, collisionMask: 1, enabled: true, renderExport: true });
    cloth.setEnabled(false);
    cloth.setEnabled(true);
    cloth.setRenderExportEnabled(false);
    cloth.setRenderExportEnabled(true);
    cloth.setMaterial({ triKe: 42 });
    if (cloth.material.triKe !== 42) throw new Error('Live body.material getter did not update');

    const b = createTetBox({ cells: [1, 1, 1] });
    const soft = world.addSoftBody({ positions: b.positions, tetrahedra: b.tetrahedra, material: SoftBodyPresets.firmGel });
    const emb = computeBarycentricEmbedding(b.positions, b.positions, b.tetrahedra);
    if (emb.tetIds.length !== b.vertexCount) throw new Error('Unexpected embedding size');
    const sock = createTetSurfaceSocket([0, 0.05, 0], [0, 1, 0], b.positions, b.tetrahedra);
    const frame = sampleSurfaceSocket(sock, b.positions);
    if (!Number.isFinite(frame.position[0])) throw new Error('Invalid socket frame');

    const rb = world.addRigidBody({ position: [0.5, 0.5, 0], shapes: [{ type: 'box', halfExtents: [0.05, 0.05, 0.05] }] });
    const jt = world.addJoint({ type: 'revolute', parent: null, child: rb, axis: [0, 0, 1], parentAnchor: [0.45, 0.5, 0], childAnchor: [-0.05, 0, 0] });
    const att = world.addAttachment({ body: rb, deformable: cloth, vertexIndex: 4, localPoint: [0, -0.06, 0], stiffness: 5000 });

    const cap = world.growContactCapacities(1024, 2048);
    if (cap.vtCapacity < 1024 || cap.eeCapacity < 2048) throw new Error('growContactCapacities failed');

    world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
    world.addCollider({ type: 'cylinder', center: [1, 0, 0], radius: 0.1, halfHeight: 0.2 });
    world.step(2);
    const rbState = await rb.readState();
    if (!Number.isFinite(rbState.position[1])) throw new Error('Non-finite rigid body position in consumer smoke test');
    const tel = await world.readTelemetry();
    if (tel.length !== 2) throw new Error('Unexpected telemetry count');
    const pos = await cloth.readPositions();
    if (!Number.isFinite(pos[12])) throw new Error('Non-finite position in consumer smoke test');
    if (typeof createWebGLReadbackBridge !== 'function') throw new Error('Missing webgl export');
    if (typeof countTriangleIntersections !== 'function') throw new Error('Missing testing export');
    att.dispose();
    jt.dispose();
    world.removeRigidBody(rb);
    world.dispose();
    console.log('Consumer smoke check PASSED:', { params: w.paramCount, rigidParams: wr.paramCount, clothVerts: cloth.vertexCount, softTets: soft.tetCount });
  `;
  writeFileSync(join(consumerDir, 'smoke.mjs'), smokeScript);
  const smokeOut = run('node', ['smoke.mjs'], consumerDir);
  console.log('  ', smokeOut.trim());

  console.log('5. Verifying TypeScript .d.ts declarations (including /three)...');
  const tsCheck = `
    import {
      createWorld,
      weldSurfaceMesh,
      createTetSurfaceSocket,
      createClothSurfaceSocket,
      sampleSurfaceSocket,
      ClothPresets,
      SoftBodyPresets,
      type World,
      type BodyTelemetry,
      type GrabOptions,
      type PipelineGroupName,
      type SurfaceSocket,
      type RigidOptions,
      type RigidBody,
      type RigidBodyDescriptor,
      type RigidShapeDescriptor,
      type JointDescriptor,
      type JointHandle,
      type AttachmentDescriptor,
      type AttachmentHandle,
    } from 'nedo-web-sim';
    import {
      createThreeBinding,
      createThreeRigidBinding,
      createThreeSyncGroup,
      createGeometryFromCloth,
      createGeometryFromTetMesh,
      getWebGPUDevice,
      type ThreeBindingOptions,
      type ThreeRigidBinding,
      type ThreeSyncGroup,
      type ThreeSyncGroupOptions,
    } from 'nedo-web-sim/three';
    import { loadDefaultWeights, loadRigidWeights, loadLocalDeformableWeights } from 'nedo-web-sim/weights';
    import { createWebGLReadbackBridge } from 'nedo-web-sim/webgl';
    import { countTriangleIntersections } from 'nedo-web-sim/testing';
    export type Check = [
      World,
      BodyTelemetry,
      GrabOptions,
      PipelineGroupName,
      SurfaceSocket,
      RigidOptions,
      RigidBody,
      RigidBodyDescriptor,
      RigidShapeDescriptor,
      JointDescriptor,
      JointHandle,
      AttachmentDescriptor,
      AttachmentHandle,
      ThreeBindingOptions,
      ThreeRigidBinding,
      ThreeSyncGroup,
      ThreeSyncGroupOptions,
      typeof createWorld,
      typeof weldSurfaceMesh,
      typeof createTetSurfaceSocket,
      typeof createClothSurfaceSocket,
      typeof sampleSurfaceSocket,
      typeof ClothPresets.cotton,
      typeof SoftBodyPresets.firmGel,
      typeof createThreeBinding,
      typeof createThreeRigidBinding,
      typeof createThreeSyncGroup,
      typeof createGeometryFromCloth,
      typeof createGeometryFromTetMesh,
      typeof getWebGPUDevice,
      typeof loadDefaultWeights,
      typeof loadRigidWeights,
      typeof loadLocalDeformableWeights,
      typeof createWebGLReadbackBridge,
      typeof countTriangleIntersections,
    ];
  `;
  writeFileSync(join(consumerDir, 'check.ts'), tsCheck);
  run(
    join(root, 'node_modules/.bin/tsc'),
    ['--noEmit', '--target', 'es2023', '--module', 'esnext', '--moduleResolution', 'bundler', '--skipLibCheck', 'check.ts'],
    consumerDir,
  );
  console.log('   TypeScript consumer declaration check PASSED!');
} finally {
  rmSync(consumerDir, { recursive: true, force: true });
  rmSync(tarballPath, { force: true });
}

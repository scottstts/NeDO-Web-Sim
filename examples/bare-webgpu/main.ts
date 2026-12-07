/**
 * Independent Bare WebGPU integration example (ZERO Three.js dependency).
 * Demonstrates:
 * - Caller-owned GPUDevice injected into createWorld({ device })
 * - Zero-copy direct vertex buffer rendering via body.getPositionBufferView() & getNormalBufferView()
 * - Single-encoder world.encodeStep(encoder) + renderPass submission
 */

import {
  ClothPresets,
  SoftBodyPresets,
  buildTetTopology,
  createClothGrid,
  createTetSphere,
  createWorld,
} from '../../src/index.ts';

const RENDER_WGSL = /* wgsl */ `
struct Camera {
  viewProj: mat4x4<f32>,
  color: vec4<f32>,
}
@group(0) @binding(0) var<uniform> cam: Camera;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) worldPos: vec3<f32>,
}

@vertex
fn vs_main(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> VOut {
  var out: VOut;
  out.pos = cam.viewProj * vec4<f32>(p, 1.0);
  out.normal = n;
  out.worldPos = p;
  return out;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
  let n = normalize(in.normal);
  let lightDir = normalize(vec3<f32>(0.5, 1.0, 0.7));
  let diff = abs(dot(n, lightDir)) * 0.75 + 0.25;
  let rim = pow(1.0 - clamp(abs(dot(n, normalize(vec3<f32>(0.0, 0.4, 1.0)))), 0.0, 1.0), 2.5) * 0.25;
  return vec4<f32>(cam.color.rgb * diff + vec3<f32>(rim), 1.0);
}
`;

function perspectiveMat4(fovY: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovY * 0.5);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function lookAtMat4(eye: [number, number, number], target: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz); zx /= zl; zy /= zl; zz /= zl;
  let xx = 1 * zz - 0 * zy, xy = 0 * zx - 0 * zz, xz = 0 * zy - 1 * zx;
  // up = [0,1,0]: cross(up, z) = [zz, 0, -zx]
  xx = zz; xy = 0; xz = -zx;
  const xl = Math.hypot(xx, xy, xz); xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + row] * b[col * 4 + k];
      out[col * 4 + row] = s;
    }
  }
  return out;
}

async function main() {
  const statsEl = document.getElementById('stats')!;
  const canvas = document.getElementById('canvas') as HTMLCanvasElement;
  if (!navigator.gpu) {
    statsEl.textContent = 'WebGPU is not supported in this browser.';
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    statsEl.textContent = 'Failed to acquire WebGPU adapter.';
    return;
  }
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('shader-f16') ? ['shader-f16'] : [],
  });

  const ctx = canvas.getContext('webgpu')!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const resize = () => {
    canvas.width = Math.max(1, Math.floor(window.innerWidth * devicePixelRatio));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * devicePixelRatio));
    ctx.configure({ device, format, alphaMode: 'opaque' });
  };
  resize();
  window.addEventListener('resize', resize);

  // Create NeDO world using our caller-owned GPUDevice
  const world = await createWorld({
    device,
    precision: 'auto',
    solverIterations: 5,
    fixedDt: 1 / 300,
    contact: { dat: true, selfContact: true, queryRadius: 0.015 },
  });

  const clothMesh = createClothGrid({ width: 0.7, height: 0.7, segmentsX: 24, segmentsY: 24, center: [-0.35, 0.55, 0] });
  const cloth = world.addCloth({
    positions: clothMesh.positions,
    triangles: clothMesh.triangles,
    material: ClothPresets.cotton,
    pinnedVertices: [0, 24],
    label: 'flag-cloth',
  });

  const ballMesh = createTetSphere({ radius: 0.14, resolution: 6, center: [0.35, 0.55, 0] });
  const ballTopo = buildTetTopology(ballMesh.positions, ballMesh.tetrahedra);
  const ball = world.addSoftBody({
    positions: ballMesh.positions,
    tetrahedra: ballMesh.tetrahedra,
    material: SoftBodyPresets.jelly,
    label: 'jelly-ball',
  });

  world.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0, friction: 0.6 });
  world.addCollider({ type: 'sphere', center: [-0.35, 0.22, 0.08], radius: 0.12, friction: 0.5 });

  // Index buffers for rendering directly from NeDO's GPU position & normal buffers
  const mkIndex = (arr: Uint32Array) => {
    const b = device.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
    new Uint32Array(b.getMappedRange()).set(arr);
    b.unmap();
    return b;
  };
  const clothIdxBuf = mkIndex(clothMesh.triangles);
  const ballIdxBuf = mkIndex(ballTopo.surfaceFaces);

  const shader = device.createShaderModule({ code: RENDER_WGSL });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: {
      module: shader,
      entryPoint: 'vs_main',
      buffers: [
        { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
        { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }] },
      ],
    },
    fragment: { module: shader, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const camBufCloth = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const camBufBall = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bgCloth = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: camBufCloth } }] });
  const bgBall = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: camBufBall } }] });

  let depthTex: GPUTexture | null = null;
  let lastDepthW = 0, lastDepthH = 0;

  document.getElementById('reset-btn')!.addEventListener('click', () => {
    cloth.reset();
    ball.reset();
  });

  let lastTime = performance.now();
  let frameCounter = 0;

  function frame(now: number) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    if (!depthTex || lastDepthW !== canvas.width || lastDepthH !== canvas.height) {
      depthTex?.destroy();
      depthTex = device.createTexture({
        size: [canvas.width, canvas.height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      lastDepthW = canvas.width;
      lastDepthH = canvas.height;
    }

    const vp = mulMat4(
      perspectiveMat4(Math.PI / 4, canvas.width / canvas.height, 0.05, 50),
      lookAtMat4([0, 0.75, 1.85], [0, 0.25, 0]),
    );
    const uCloth = new Float32Array(20);
    uCloth.set(vp, 0); uCloth.set([0.32, 0.68, 0.96, 1.0], 16);
    device.queue.writeBuffer(camBufCloth, 0, uCloth);

    const uBall = new Float32Array(20);
    uBall.set(vp, 0); uBall.set([0.96, 0.42, 0.56, 1.0], 16);
    device.queue.writeBuffer(camBufBall, 0, uBall);

    // Encode physics AND rendering into ONE GPUCommandEncoder (zero CPU copies!)
    const encoder = device.createCommandEncoder({ label: 'bare-webgpu-frame' });
    const substeps = Math.min(5, Math.max(1, Math.round(dt / world.fixedDt)));
    world.encodeStep(encoder, substeps);

    const clothPos = cloth.getPositionBufferView();
    const clothNorm = cloth.getNormalBufferView();
    const ballPos = ball.getPositionBufferView();
    const ballNorm = ball.getNormalBufferView();

    const rpass = encoder.beginRenderPass({
      colorAttachments: [{
        view: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.07, g: 0.09, b: 0.13, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    rpass.setPipeline(pipeline);
    // Draw cloth directly from NeDO GPU buffers
    rpass.setBindGroup(0, bgCloth);
    rpass.setVertexBuffer(0, clothPos.buffer, clothPos.byteOffset, clothPos.byteLength);
    rpass.setVertexBuffer(1, clothNorm.buffer, clothNorm.byteOffset, clothNorm.byteLength);
    rpass.setIndexBuffer(clothIdxBuf, 'uint32');
    rpass.drawIndexed(clothMesh.triangles.length);

    // Draw volumetric squishy ball directly from NeDO GPU buffers
    rpass.setBindGroup(0, bgBall);
    rpass.setVertexBuffer(0, ballPos.buffer, ballPos.byteOffset, ballPos.byteLength);
    rpass.setVertexBuffer(1, ballNorm.buffer, ballNorm.byteOffset, ballNorm.byteLength);
    rpass.setIndexBuffer(ballIdxBuf, 'uint32');
    rpass.drawIndexed(ballTopo.surfaceFaces.length);

    rpass.end();
    device.queue.submit([encoder.finish()]);

    frameCounter++;
    if (frameCounter % 15 === 0) {
      const s = world.getStats();
      statsEl.textContent =
        `t = ${s.simTime.toFixed(2)}s · ${s.vertexCount} verts · ${s.precision.toUpperCase()} · ` +
        `${s.solverIterations} iters · encode ${s.lastEncodeMs.toFixed(2)} ms`;
    }
    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

void main();

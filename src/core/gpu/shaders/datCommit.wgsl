// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Applies DAT truncation fractions + snapshot displacement-sphere budget, commits candPin
// and optimizer history (post-DAT accepted displacement), and flags GPU-resident refresh.
// Storage buffers: 8 (<= 8 WebGPU baseline limit).

struct DatCommitParams {
  numVerts: u32,
  budgetRadius: f32,    // 0.5 * gamma * queryRadius
  refreshRadius: f32,   // budgetRadius * (1 - 1e-6)
  writeHistory: u32,    // 1 = solver iter (write history), 0 = predict final sweep, 2 = predict retry sweep (clamp pinned to 0.75 * budgetRadius)
}

@group(0) @binding(0) var<uniform> params: DatCommitParams;
@group(0) @binding(1) var<storage, read> refPos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> candPin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dispBuf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> fractionsU32: array<u32>;
@group(0) @binding(5) var<storage, read> rawGrad: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> histGrad: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> histUpd: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> refreshFlag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn dat_apply_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let cur = candPin[i];
  let flags = bitcast<u32>(cur.w);
  if ((flags & 0x8000u) != 0u) { return; }
  let isPinned = (flags & 1u) != 0u;
  let point = cur.xyz;
  // Pinned vertices are kinematic Dirichlet boundary conditions: never let cloth/rigid DAT
  // truncation detach a pinned collar/cuff/anchor from its pinTarget.
  let frac = select(bitcast<f32>(fractionsU32[i]), 1.0, isPinned);
  let direction = dispBuf[i].xyz * frac;

  let refP = refPos[i].xyz;
  let offset = point - refP;
  let hashActive = atomicLoad(&refreshFlag[1]) != 0u;
  let radius = select(0.0, params.budgetRadius, hashActive);
  let clampPinBudget = (params.writeHistory == 2u);
  let effRadius = select(radius, radius * 0.75, isPinned);
  let a = dot(direction, direction);
  let b = 2.0 * dot(offset, direction);
  let c = dot(offset, offset) - effRadius * effRadius;

  var budget = 1.0;
  if ((!isPinned || clampPinBudget) && effRadius > 0.0 && length(offset + direction) > effRadius && a > 0.0) {
    let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    var root = 0.0;
    if (b >= 0.0) {
      root = (-2.0 * c) / max(b + disc, 1e-30);
    } else {
      root = (-b + disc) / max(2.0 * a, 1e-30);
    }
    budget = clamp(root, 0.0, 1.0);
  }

  let nextPos = point + direction * budget;
  candPin[i] = vec4<f32>(nextPos, cur.w);

  if (params.writeHistory == 1u) {
    histGrad[i] = vec4<f32>(rawGrad[i].xyz, 0.0);
    histUpd[i] = vec4<f32>(nextPos - point, 0.0);
  }

  if (radius > 0.0 && (budget < 1.0 || length(nextPos - refP) >= params.refreshRadius)) {
    atomicMax(&refreshFlag[0], 1u);
  }
}

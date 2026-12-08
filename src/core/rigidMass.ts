/**
 * Analytical mass, center-of-mass, and inertia tensor computation for compound primitive
 * rigid bodies (sphere, box, Y-axis capsule) using the parallel-axis theorem, plus
 * articulation object/group assignment.
 */

import type { QuatTuple, RigidShapeDescriptor, Vec3Tuple } from './types.ts';
import { mat3Invert, mat3Mul, mat3Transpose, quatToMat3, type Mat3, type Quat } from './cpu/rigidRef.ts';

export interface ComputedMassProps {
  mass: number;
  invMass: number;
  com: [number, number, number];
  inertia: Mat3;
  invInertia: Mat3;
}

function normQuat(q?: QuatTuple): Quat {
  if (!q) return [0, 0, 0, 1];
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(l > 1e-12)) return [0, 0, 0, 1];
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

function shapeVolumeAndLocalInertia(sh: RigidShapeDescriptor): { vol: number; diagOverMass: [number, number, number] } {
  if (sh.type === 'sphere') {
    const r = sh.radius;
    const vol = (4.0 / 3.0) * Math.PI * r * r * r;
    const k = 0.4 * r * r;
    return { vol, diagOverMass: [k, k, k] };
  }
  if (sh.type === 'box') {
    const [hx, hy, hz] = sh.halfExtents;
    const wx = 2 * hx;
    const wy = 2 * hy;
    const wz = 2 * hz;
    const vol = wx * wy * wz;
    return {
      vol,
      diagOverMass: [
        (wy * wy + wz * wz) / 12.0,
        (wx * wx + wz * wz) / 12.0,
        (wx * wx + wy * wy) / 12.0,
      ],
    };
  }
  // Capsule along local Y axis: cylinder (height h = 2 * halfHeight, radius r) + 2 hemispheres (sphere radius r)
  const r = sh.radius;
  const h = 2.0 * sh.halfHeight;
  const volCyl = Math.PI * r * r * h;
  const volSph = (4.0 / 3.0) * Math.PI * r * r * r;
  const vol = volCyl + volSph;
  if (!(vol > 1e-18)) return { vol: 1e-9, diagOverMass: [1e-4, 1e-4, 1e-4] };
  const fCyl = volCyl / vol;
  const fSph = volSph / vol;
  // About Y (symmetry axis): cyl 0.5*r^2, sph 0.4*r^2
  const iy = fCyl * 0.5 * r * r + fSph * 0.4 * r * r;
  // About X / Z: cyl (3*r^2 + h^2)/12, two hemispheres shifted by +-h/2 with centroid shift 3r/8
  const iCylXZ = (3.0 * r * r + h * h) / 12.0;
  const hh = sh.halfHeight;
  const iSphXZ = 0.4 * r * r + hh * hh + 0.75 * hh * r;
  const ixz = fCyl * iCylXZ + fSph * iSphXZ;
  return { vol, diagOverMass: [ixz, iy, ixz] };
}

/**
 * Compute body mass, COM, inertia tensor, and inverse inertia tensor from optional user overrides
 * and attached compound primitive shapes.
 */
export function computeRigidMassProperties(opts: {
  kinematic: boolean;
  mass?: number;
  density: number;
  com?: Vec3Tuple;
  inertia?: Vec3Tuple | readonly [number, number, number, number, number, number, number, number, number];
  shapes: readonly RigidShapeDescriptor[];
}): ComputedMassProps {
  if (opts.kinematic || (opts.mass !== undefined && opts.mass === 0)) {
    const com: [number, number, number] = opts.com ? [opts.com[0], opts.com[1], opts.com[2]] : [0, 0, 0];
    return {
      mass: 0,
      invMass: 0,
      com,
      inertia: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      invInertia: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    };
  }

  let totalVol = 0;
  const shapeInfo = opts.shapes.map((sh) => {
    const v = shapeVolumeAndLocalInertia(sh);
    totalVol += v.vol;
    return {
      sh,
      vol: v.vol,
      diagOverMass: v.diagOverMass,
      pos: sh.localPosition ? ([sh.localPosition[0], sh.localPosition[1], sh.localPosition[2]] as [number, number, number]) : ([0, 0, 0] as [number, number, number]),
      rot: normQuat(sh.localRotation),
    };
  });

  const mass =
    opts.mass !== undefined
      ? opts.mass
      : totalVol > 1e-12
        ? totalVol * opts.density
        : 1.0;

  let com: [number, number, number];
  if (opts.com) {
    com = [opts.com[0], opts.com[1], opts.com[2]];
  } else if (totalVol > 1e-12) {
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const s of shapeInfo) {
      const w = s.vol / totalVol;
      cx += s.pos[0] * w;
      cy += s.pos[1] * w;
      cz += s.pos[2] * w;
    }
    com = [cx, cy, cz];
  } else {
    com = [0, 0, 0];
  }

  let inertia: Mat3;
  if (opts.inertia) {
    if (opts.inertia.length === 3) {
      inertia = [opts.inertia[0], 0, 0, 0, opts.inertia[1], 0, 0, 0, opts.inertia[2]];
    } else {
      inertia = [
        opts.inertia[0], opts.inertia[1], opts.inertia[2],
        opts.inertia[3], opts.inertia[4], opts.inertia[5],
        opts.inertia[6], opts.inertia[7], opts.inertia[8],
      ];
    }
  } else if (totalVol > 1e-12) {
    inertia = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const s of shapeInfo) {
      const m = mass * (s.vol / totalVol);
      const R = quatToMat3(s.rot);
      const d = s.diagOverMass;
      const Iloc: Mat3 = [m * d[0], 0, 0, 0, m * d[1], 0, 0, 0, m * d[2]];
      const Irot = mat3Mul(mat3Mul(R, Iloc), mat3Transpose(R));
      const dx = s.pos[0] - com[0];
      const dy = s.pos[1] - com[1];
      const dz = s.pos[2] - com[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      // Parallel axis theorem: I += m * (d^2 I - d d^T)
      inertia[0] += Irot[0] + m * (d2 - dx * dx);
      inertia[1] += Irot[1] + m * (-dx * dy);
      inertia[2] += Irot[2] + m * (-dx * dz);
      inertia[3] += Irot[3] + m * (-dy * dx);
      inertia[4] += Irot[4] + m * (d2 - dy * dy);
      inertia[5] += Irot[5] + m * (-dy * dz);
      inertia[6] += Irot[6] + m * (-dz * dx);
      inertia[7] += Irot[7] + m * (-dz * dy);
      inertia[8] += Irot[8] + m * (d2 - dz * dz);
    }
  } else {
    // Fallback unit sphere inertia (radius 0.1 m)
    const k = 0.4 * mass * 0.01;
    inertia = [k, 0, 0, 0, k, 0, 0, 0, k];
  }

  return {
    mass,
    invMass: 1.0 / mass,
    com,
    inertia,
    invInertia: mat3Invert(inertia),
  };
}

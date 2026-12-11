/**
 * Exact TypeScript reference implementation of all NeDO physical energy potentials and
 * analytical gradients:
 * - Inertia + arbitrary 3D gravity + external forces
 * - Cloth 2D membrane stretching (with C^1 linear extension at det < 1e-20)
 * - Cloth dihedral bending (supports optional rest angle)
 * - Stable Neo-Hookean tetrahedral elasticity (Smith et al. 2018)
 * - C^2 cubic contact barrier & IPC-style C^1 smoothed Coulomb friction
 * - Analytic SDF colliders (plane, sphere, capsule, oriented box)
 * - Point springs (grab/attachment) & garment edge stitches
 *
 * Mirrors `zhojyu/nedo/nedo/energy/{kernels,tet,contact,stitch}.py`.
 */

export interface StretchingCoefficients {
  readonly mu: number;
  readonly bulk: number;
  readonly slope: number;
}

export function computeStretchingCoefficients(triKe: number, triKa: number): StretchingCoefficients {
  const bulk = triKa + triKe;
  const slope = (bulk * (1e-10 - 1.0) - triKe) / 2e-10;
  return { mu: triKe, bulk, slope };
}

export function computeLameParameters(
  youngModulus: number,
  poissonRatio: number,
  lameShift = true,
): { mu: number; lam: number } {
  const mu = youngModulus / (2.0 * (1.0 + poissonRatio));
  const lamRaw = (youngModulus * poissonRatio) / ((1.0 + poissonRatio) * (1.0 - 2.0 * poissonRatio));
  return { mu, lam: lameShift ? lamRaw + mu : lamRaw };
}

/**
 * Evaluate membrane stretching energy and add nodal gradients for triangle (i, j, k).
 */
export function evalTriangleStretching(
  pos: Float32Array,
  i: number,
  j: number,
  k: number,
  dm00: number,
  dm01: number,
  dm10: number,
  dm11: number,
  area: number,
  mu: number,
  bulk: number,
  slope: number,
  gradOut?: Float32Array,
  prevPos?: Float32Array | null,
  strainDamping = 0,
  invDt = 0,
): number {
  const ax = pos[j * 3] - pos[i * 3];
  const ay = pos[j * 3 + 1] - pos[i * 3 + 1];
  const az = pos[j * 3 + 2] - pos[i * 3 + 2];
  const bx = pos[k * 3] - pos[i * 3];
  const by = pos[k * 3 + 1] - pos[i * 3 + 1];
  const bz = pos[k * 3 + 2] - pos[i * 3 + 2];

  const f0x = ax * dm00 + bx * dm10;
  const f0y = ay * dm00 + by * dm10;
  const f0z = az * dm00 + bz * dm10;
  const f1x = ax * dm01 + bx * dm11;
  const f1y = ay * dm01 + by * dm11;
  const f1z = az * dm01 + bz * dm11;

  const crx = f0y * f1z - f0z * f1y;
  const cry = f0z * f1x - f0x * f1z;
  const crz = f0x * f1y - f0y * f1x;
  const det = crx * crx + cry * cry + crz * crz;
  const ratio = Math.sqrt(Math.max(det, 1e-20));

  const inv = f0x * f0x + f0y * f0y + f0z * f0z + f1x * f1x + f1y * f1y + f1z * f1z;
  let density = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0);
  if (det < 1e-20) {
    density += slope * (det - 1e-20);
  }
  let energy = area * density;

  let s00 = 0, s11 = 0, s01 = 0;
  let fViscScale = 1.0;
  if (prevPos && strainDamping > 0 && invDt > 0) {
    const pax = prevPos[j * 3] - prevPos[i * 3];
    const pay = prevPos[j * 3 + 1] - prevPos[i * 3 + 1];
    const paz = prevPos[j * 3 + 2] - prevPos[i * 3 + 2];
    const pbx = prevPos[k * 3] - prevPos[i * 3];
    const pby = prevPos[k * 3 + 1] - prevPos[i * 3 + 1];
    const pbz = prevPos[k * 3 + 2] - prevPos[i * 3 + 2];
    const fp0x = pax * dm00 + pbx * dm10, fp0y = pay * dm00 + pby * dm10, fp0z = paz * dm00 + pbz * dm10;
    const fp1x = pax * dm01 + pbx * dm11, fp1y = pay * dm01 + pby * dm11, fp1z = paz * dm01 + pbz * dm11;
    let d00 = 0.5 * ((f0x * f0x + f0y * f0y + f0z * f0z) - (fp0x * fp0x + fp0y * fp0y + fp0z * fp0z));
    let d11 = 0.5 * ((f1x * f1x + f1y * f1y + f1z * f1z) - (fp1x * fp1x + fp1y * fp1y + fp1z * fp1z));
    let d01 = 0.5 * ((f0x * f1x + f0y * f1y + f0z * f1z) - (fp0x * fp1x + fp0y * fp1y + fp0z * fp1z));
    // Bit-exact for normal strains (<= ~280% stretch); saturate extreme snags to prevent O(||F||^3 / dt) FP32 overflow
    const dNorm = Math.sqrt(d00 * d00 + d11 * d11 + 2.0 * d01 * d01);
    if (dNorm > 6.0) {
      const sc = 6.0 / dNorm;
      d00 *= sc; d11 *= sc; d01 *= sc;
    }
    const fNorm = Math.sqrt(inv);
    if (fNorm > 4.0) fViscScale = 4.0 / fNorm;
    const tr = d00 + d11;
    const rate = area * strainDamping * invDt;
    energy += rate * (mu * (d00 * d00 + d11 * d11 + 2.0 * d01 * d01) + 0.5 * bulk * tr * tr);
    s00 = rate * (2.0 * mu * d00 + bulk * tr) * fViscScale;
    s11 = rate * (2.0 * mu * d11 + bulk * tr) * fViscScale;
    s01 = rate * (2.0 * mu * d01) * fViscScale;
  }

  if (gradOut) {
    const deriv = det < 1e-20 ? slope : (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
    // cross(f1, cross)
    const c1x = f1y * crz - f1z * cry;
    const c1y = f1z * crx - f1x * crz;
    const c1z = f1x * cry - f1y * crx;
    // cross(cross, f0)
    const c0x = cry * f0z - crz * f0y;
    const c0y = crz * f0x - crx * f0z;
    const c0z = crx * f0y - cry * f0x;

    const p0x = area * (mu * f0x + 2.0 * deriv * c1x) + f0x * s00 + f1x * s01;
    const p0y = area * (mu * f0y + 2.0 * deriv * c1y) + f0y * s00 + f1y * s01;
    const p0z = area * (mu * f0z + 2.0 * deriv * c1z) + f0z * s00 + f1z * s01;
    const p1x = area * (mu * f1x + 2.0 * deriv * c0x) + f0x * s01 + f1x * s11;
    const p1y = area * (mu * f1y + 2.0 * deriv * c0y) + f0y * s01 + f1y * s11;
    const p1z = area * (mu * f1z + 2.0 * deriv * c0z) + f0z * s01 + f1z * s11;

    const g1x = p0x * dm00 + p1x * dm01;
    const g1y = p0y * dm00 + p1y * dm01;
    const g1z = p0z * dm00 + p1z * dm01;
    const g2x = p0x * dm10 + p1x * dm11;
    const g2y = p0y * dm10 + p1y * dm11;
    const g2z = p0z * dm10 + p1z * dm11;

    gradOut[i * 3] += -g1x - g2x;
    gradOut[i * 3 + 1] += -g1y - g2y;
    gradOut[i * 3 + 2] += -g1z - g2z;
    gradOut[j * 3] += g1x;
    gradOut[j * 3 + 1] += g1y;
    gradOut[j * 3 + 2] += g1z;
    gradOut[k * 3] += g2x;
    gradOut[k * 3 + 1] += g2y;
    gradOut[k * 3 + 2] += g2z;
  }

  return energy;
}

/**
 * Evaluate dihedral hinge bending energy and add nodal gradients for hinge (i0, i1, i2, i3).
 * Shared edge is (i2, i3); opposite vertices are i0, i1.
 */
export function evalHingeBending(
  pos: Float32Array,
  i0: number,
  i1: number,
  i2: number,
  i3: number,
  weight: number,
  restAngle = 0,
  gradOut?: Float32Array,
): number {
  const x0x = pos[i0 * 3], x0y = pos[i0 * 3 + 1], x0z = pos[i0 * 3 + 2];
  const x1x = pos[i1 * 3], x1y = pos[i1 * 3 + 1], x1z = pos[i1 * 3 + 2];
  const x2x = pos[i2 * 3], x2y = pos[i2 * 3 + 1], x2z = pos[i2 * 3 + 2];
  const x3x = pos[i3 * 3], x3y = pos[i3 * 3 + 1], x3z = pos[i3 * 3 + 2];

  const ax = x2x - x0x, ay = x2y - x0y, az = x2z - x0z;
  const bx = x3x - x0x, by = x3y - x0y, bz = x3z - x0z;
  const cx = x3x - x1x, cy = x3y - x1y, cz = x3z - x1z;
  const dx = x2x - x1x, dy = x2y - x1y, dz = x2z - x1z;

  const f1x = ay * bz - az * by;
  const f1y = az * bx - ax * bz;
  const f1z = ax * by - ay * bx;
  const f2x = cy * dz - cz * dy;
  const f2y = cz * dx - cx * dz;
  const f2z = cx * dy - cy * dx;
  const ex = x3x - x2x, ey = x3y - x2y, ez = x3z - x2z;

  const al = Math.hypot(f1x, f1y, f1z);
  const bl = Math.hypot(f2x, f2y, f2z);
  const el = Math.hypot(ex, ey, ez);
  if (al < 1e-6 || bl < 1e-6 || el < 1e-6) return 0;

  const n1x = f1x / al, n1y = f1y / al, n1z = f1z / al;
  const n2x = f2x / bl, n2y = f2y / bl, n2z = f2z / bl;
  const tx = ex / el, ty = ey / el, tz = ez / el;

  const crx = n1y * n2z - n1z * n2y;
  const cry = n1z * n2x - n1x * n2z;
  const crz = n1x * n2y - n1y * n2x;
  const cosA = n1x * n2x + n1y * n2y + n1z * n2z;
  const sinA = tx * crx + ty * cry + tz * crz;
  let angle = Math.atan2(sinA, cosA) - restAngle;
  if (restAngle !== 0) {
    angle -= 2 * Math.PI * Math.round(angle / (2 * Math.PI));
  }
  const energy = 0.5 * weight * angle * angle;

  if (gradOut) {
    const scale = (weight * angle) / (cosA * cosA + sinA * sinA);
    const dc = -sinA * scale;
    const ds = cosA * scale;

    // g1 = normal_derivative(n1, al, dc*n2 + ds*cross(n2, t))
    const raw1x = dc * n2x + ds * (n2y * tz - n2z * ty);
    const raw1y = dc * n2y + ds * (n2z * tx - n2x * tz);
    const raw1z = dc * n2z + ds * (n2x * ty - n2y * tx);
    const d1 = n1x * raw1x + n1y * raw1y + n1z * raw1z;
    const g1x = (raw1x - n1x * d1) / al;
    const g1y = (raw1y - n1y * d1) / al;
    const g1z = (raw1z - n1z * d1) / al;

    // g2 = normal_derivative(n2, bl, dc*n1 + ds*cross(t, n1))
    const raw2x = dc * n1x + ds * (ty * n1z - tz * n1y);
    const raw2y = dc * n1y + ds * (tz * n1x - tx * n1z);
    const raw2z = dc * n1z + ds * (tx * n1y - ty * n1x);
    const d2 = n2x * raw2x + n2y * raw2y + n2z * raw2z;
    const g2x = (raw2x - n2x * d2) / bl;
    const g2y = (raw2y - n2y * d2) / bl;
    const g2z = (raw2z - n2z * d2) / bl;

    // ge = normal_derivative(t, el, ds * cross)
    const rawEx = ds * crx, rawEy = ds * cry, rawEz = ds * crz;
    const de = tx * rawEx + ty * rawEy + tz * rawEz;
    const gex = (rawEx - tx * de) / el;
    const gey = (rawEy - ty * de) / el;
    const gez = (rawEz - tz * de) / el;

    // ga = cross(b, g1), gb = cross(g1, a), gc = cross(d, g2), gd = cross(g2, c)
    const gax = by * g1z - bz * g1y, gay = bz * g1x - bx * g1z, gaz = bx * g1y - by * g1x;
    const gbx = g1y * az - g1z * ay, gby = g1z * ax - g1x * az, gbz = g1x * ay - g1y * ax;
    const gcx = dy * g2z - dz * g2y, gcy = dz * g2x - dx * g2z, gcz = dx * g2y - dy * g2x;
    const gdx = g2y * cz - g2z * cy, gdy = g2z * cx - g2x * cz, gdz = g2x * cy - g2y * cx;

    gradOut[i0 * 3] += -gax - gbx;
    gradOut[i0 * 3 + 1] += -gay - gby;
    gradOut[i0 * 3 + 2] += -gaz - gbz;

    gradOut[i1 * 3] += -gcx - gdx;
    gradOut[i1 * 3 + 1] += -gcy - gdy;
    gradOut[i1 * 3 + 2] += -gcz - gdz;

    gradOut[i2 * 3] += gax + gdx - gex;
    gradOut[i2 * 3 + 1] += gay + gdy - gey;
    gradOut[i2 * 3 + 2] += gaz + gdz - gez;

    gradOut[i3 * 3] += gbx + gcx + gex;
    gradOut[i3 * 3 + 1] += gby + gcy + gey;
    gradOut[i3 * 3 + 2] += gbz + gcz + gez;
  }

  return energy;
}

/**
 * Evaluate Stable Neo-Hookean tetrahedral elasticity energy and add nodal gradients.
 */
export function evalTetStableNeoHookean(
  pos: Float32Array,
  i0: number,
  i1: number,
  i2: number,
  i3: number,
  dmInv: Float32Array,
  dmOff: number,
  volume: number,
  mu: number,
  lam: number,
  gradOut?: Float32Array,
  prevPos?: Float32Array | null,
  strainDamping = 0,
  invDt = 0,
  barrierJ = 0,
): number {
  const e0x = pos[i1 * 3] - pos[i0 * 3], e0y = pos[i1 * 3 + 1] - pos[i0 * 3 + 1], e0z = pos[i1 * 3 + 2] - pos[i0 * 3 + 2];
  const e1x = pos[i2 * 3] - pos[i0 * 3], e1y = pos[i2 * 3 + 1] - pos[i0 * 3 + 1], e1z = pos[i2 * 3 + 2] - pos[i0 * 3 + 2];
  const e2x = pos[i3 * 3] - pos[i0 * 3], e2y = pos[i3 * 3 + 1] - pos[i0 * 3 + 1], e2z = pos[i3 * 3 + 2] - pos[i0 * 3 + 2];

  const d00 = dmInv[dmOff], d01 = dmInv[dmOff + 1], d02 = dmInv[dmOff + 2];
  const d10 = dmInv[dmOff + 3], d11 = dmInv[dmOff + 4], d12 = dmInv[dmOff + 5];
  const d20 = dmInv[dmOff + 6], d21 = dmInv[dmOff + 7], d22 = dmInv[dmOff + 8];

  // F = [e0, e1, e2] * Dm_inv -> columns f0, f1, f2
  const f0x = e0x * d00 + e1x * d10 + e2x * d20;
  const f0y = e0y * d00 + e1y * d10 + e2y * d20;
  const f0z = e0z * d00 + e1z * d10 + e2z * d20;

  const f1x = e0x * d01 + e1x * d11 + e2x * d21;
  const f1y = e0y * d01 + e1y * d11 + e2y * d21;
  const f1z = e0z * d01 + e1z * d11 + e2z * d21;

  const f2x = e0x * d02 + e1x * d12 + e2x * d22;
  const f2y = e0y * d02 + e1y * d12 + e2y * d22;
  const f2z = e0z * d02 + e1z * d12 + e2z * d22;

  // Cofactor columns c0 = f1 x f2, c1 = f2 x f0, c2 = f0 x f1
  const c0x = f1y * f2z - f1z * f2y, c0y = f1z * f2x - f1x * f2z, c0z = f1x * f2y - f1y * f2x;
  const c1x = f2y * f0z - f2z * f0y, c1y = f2z * f0x - f2x * f0z, c1z = f2x * f0y - f2y * f0x;
  const c2x = f0y * f1z - f0z * f1y, c2y = f0z * f1x - f0x * f1z, c2z = f0x * f1y - f0y * f1x;

  const J = f0x * c0x + f0y * c0y + f0z * c0z;
  const stretch = J - 1.0 - mu / lam;
  const iC =
    f0x * f0x + f0y * f0y + f0z * f0z +
    f1x * f1x + f1y * f1y + f1z * f1z +
    f2x * f2x + f2y * f2y + f2z * f2z;
  let density = 0.5 * mu * (iC - 3.0) + 0.5 * lam * stretch * stretch - (0.5 * mu * mu) / lam;
  let pressure = lam * stretch;
  if (barrierJ > 0 && J < barrierJ) {
    const kBar = 4.0 * Math.max(lam, mu);
    const diffJ = J - barrierJ;
    density += 0.5 * kBar * diffJ * diffJ;
    pressure += kBar * diffJ;
  }

  let s00 = 0, s11 = 0, s22 = 0, s01 = 0, s02 = 0, s12 = 0;
  if (prevPos && strainDamping > 0 && invDt > 0) {
    const pe0x = prevPos[i1 * 3] - prevPos[i0 * 3], pe0y = prevPos[i1 * 3 + 1] - prevPos[i0 * 3 + 1], pe0z = prevPos[i1 * 3 + 2] - prevPos[i0 * 3 + 2];
    const pe1x = prevPos[i2 * 3] - prevPos[i0 * 3], pe1y = prevPos[i2 * 3 + 1] - prevPos[i0 * 3 + 1], pe1z = prevPos[i2 * 3 + 2] - prevPos[i0 * 3 + 2];
    const pe2x = prevPos[i3 * 3] - prevPos[i0 * 3], pe2y = prevPos[i3 * 3 + 1] - prevPos[i0 * 3 + 1], pe2z = prevPos[i3 * 3 + 2] - prevPos[i0 * 3 + 2];
    const fp0x = pe0x * d00 + pe1x * d10 + pe2x * d20, fp0y = pe0y * d00 + pe1y * d10 + pe2y * d20, fp0z = pe0z * d00 + pe1z * d10 + pe2z * d20;
    const fp1x = pe0x * d01 + pe1x * d11 + pe2x * d21, fp1y = pe0y * d01 + pe1y * d11 + pe2y * d21, fp1z = pe0z * d01 + pe1z * d11 + pe2z * d21;
    const fp2x = pe0x * d02 + pe1x * d12 + pe2x * d22, fp2y = pe0y * d02 + pe1y * d12 + pe2y * d22, fp2z = pe0z * d02 + pe1z * d12 + pe2z * d22;

    let e00 = 0.5 * ((f0x * f0x + f0y * f0y + f0z * f0z) - (fp0x * fp0x + fp0y * fp0y + fp0z * fp0z));
    let e11 = 0.5 * ((f1x * f1x + f1y * f1y + f1z * f1z) - (fp1x * fp1x + fp1y * fp1y + fp1z * fp1z));
    let e22 = 0.5 * ((f2x * f2x + f2y * f2y + f2z * f2z) - (fp2x * fp2x + fp2y * fp2y + fp2z * fp2z));
    let e01 = 0.5 * ((f0x * f1x + f0y * f1y + f0z * f1z) - (fp0x * fp1x + fp0y * fp1y + fp0z * fp1z));
    let e02 = 0.5 * ((f0x * f2x + f0y * f2y + f0z * f2z) - (fp0x * fp2x + fp0y * fp2y + fp0z * fp2z));
    let e12 = 0.5 * ((f1x * f2x + f1y * f2y + f1z * f2z) - (fp1x * fp2x + fp1y * fp2y + fp1z * fp2z));
    let frobSq = e00 * e00 + e11 * e11 + e22 * e22 + 2.0 * (e01 * e01 + e02 * e02 + e12 * e12);
    const dNorm = Math.sqrt(frobSq);
    if (dNorm > 6.0) {
      const sc = 6.0 / dNorm;
      e00 *= sc; e11 *= sc; e22 *= sc; e01 *= sc; e02 *= sc; e12 *= sc;
      frobSq = 36.0;
    }
    const fNorm = Math.sqrt(
      f0x * f0x + f0y * f0y + f0z * f0z +
      f1x * f1x + f1y * f1y + f1z * f1z +
      f2x * f2x + f2y * f2y + f2z * f2z,
    );
    const fScale = fNorm > 5.0 ? 5.0 / fNorm : 1.0;
    const tr = e00 + e11 + e22;
    const rate = strainDamping * invDt;
    density += rate * (mu * frobSq + 0.5 * lam * tr * tr);
    const twoMu = 2.0 * mu;
    const rateS = rate * fScale;
    s00 = rateS * (twoMu * e00 + lam * tr);
    s11 = rateS * (twoMu * e11 + lam * tr);
    s22 = rateS * (twoMu * e22 + lam * tr);
    s01 = rateS * (twoMu * e01);
    s02 = rateS * (twoMu * e02);
    s12 = rateS * (twoMu * e12);
  }
  const energy = volume * density;

  if (gradOut) {
    // P columns p0, p1, p2
    const p0x = mu * f0x + pressure * c0x + f0x * s00 + f1x * s01 + f2x * s02;
    const p0y = mu * f0y + pressure * c0y + f0y * s00 + f1y * s01 + f2y * s02;
    const p0z = mu * f0z + pressure * c0z + f0z * s00 + f1z * s01 + f2z * s02;
    const p1x = mu * f1x + pressure * c1x + f0x * s01 + f1x * s11 + f2x * s12;
    const p1y = mu * f1y + pressure * c1y + f0y * s01 + f1y * s11 + f2y * s12;
    const p1z = mu * f1z + pressure * c1z + f0z * s01 + f1z * s11 + f2z * s12;
    const p2x = mu * f2x + pressure * c2x + f0x * s02 + f1x * s12 + f2x * s22;
    const p2y = mu * f2y + pressure * c2y + f0y * s02 + f1y * s12 + f2y * s22;
    const p2z = mu * f2z + pressure * c2z + f0z * s02 + f1z * s12 + f2z * s22;

    // H = volume * P * Dm_inv^T -> column c of H is volume * (P * row c of Dm_inv)
    const gjx = volume * (p0x * d00 + p1x * d01 + p2x * d02);
    const gjy = volume * (p0y * d00 + p1y * d01 + p2y * d02);
    const gjz = volume * (p0z * d00 + p1z * d01 + p2z * d02);

    const gkx = volume * (p0x * d10 + p1x * d11 + p2x * d12);
    const gky = volume * (p0y * d10 + p1y * d11 + p2y * d12);
    const gkz = volume * (p0z * d10 + p1z * d11 + p2z * d12);

    const glx = volume * (p0x * d20 + p1x * d21 + p2x * d22);
    const gly = volume * (p0y * d20 + p1y * d21 + p2y * d22);
    const glz = volume * (p0z * d20 + p1z * d21 + p2z * d22);

    gradOut[i0 * 3] += -gjx - gkx - glx;
    gradOut[i0 * 3 + 1] += -gjy - gky - gly;
    gradOut[i0 * 3 + 2] += -gjz - gkz - glz;
    gradOut[i1 * 3] += gjx;
    gradOut[i1 * 3 + 1] += gjy;
    gradOut[i1 * 3 + 2] += gjz;
    gradOut[i2 * 3] += gkx;
    gradOut[i2 * 3 + 1] += gky;
    gradOut[i2 * 3 + 2] += gkz;
    gradOut[i3 * 3] += glx;
    gradOut[i3 * 3 + 1] += gly;
    gradOut[i3 * 3 + 2] += glz;
  }

  return energy;
}

/**
 * C^2 cubic contact barrier potential & normal load for normal penetration `0 < pen <= 2*r`
 * (bit-identical to upstream `contact.py`, covering both light cloth and heavy soft-body static equilibria),
 * transitioning C^1-continuously to a bounded hyperbolic-tangent tail for deep kinematic penetration
 * (`pen > 2*r`, asymptotic max load `12*k*r`) so fast sweeps or pinches never spike NeDO's global group RMS.
 */
export function evalContactPotential(
  distance: number,
  radius: number,
  stiffness: number,
): { energy: number; load: number } {
  const pen = radius - distance;
  if (!(pen > 0.0)) return { energy: 0, load: 0 };
  const pen0 = 2.0 * radius;
  if (pen <= pen0) {
    const load = stiffness * (pen / radius) * pen;
    return { energy: (load * pen) / 3.0, load };
  }
  const extra = pen - pen0;
  const cap = 2.0 * radius;
  const u = extra / cap;
  const th = Math.tanh(u);
  const logCosh = u + Math.log(0.5 * (1.0 + Math.exp(-2.0 * u)));
  const load0 = 4.0 * stiffness * radius;
  const energy0 = (8.0 * stiffness * radius * radius) / 3.0;
  const load = load0 + 4.0 * stiffness * cap * th;
  const energy = energy0 + load0 * extra + 4.0 * stiffness * cap * cap * logCosh;
  return { energy, load };
}

/** IPC-style C^1 smoothed Coulomb friction work & tangent gradient. */
export function evalFrictionWork(
  rx: number,
  ry: number,
  rz: number,
  nx: number,
  ny: number,
  nz: number,
  muLoad: number,
  epsilon: number,
): { energy: number; gx: number; gy: number; gz: number } {
  const rn = rx * nx + ry * ny + rz * nz;
  const tx = rx - rn * nx;
  const ty = ry - rn * ny;
  const tz = rz - rn * nz;
  const dist = Math.hypot(tx, ty, tz);
  if (dist <= 0 || muLoad <= 0) return { energy: 0, gx: 0, gy: 0, gz: 0 };

  let energy: number;
  let deriv: number;
  if (dist < epsilon) {
    const ratio = dist / epsilon;
    energy = muLoad * dist * ratio * (1.0 - ratio / 3.0);
    deriv = muLoad * ratio * (2.0 - ratio);
  } else {
    energy = muLoad * (dist - epsilon / 3.0);
    deriv = muLoad;
  }

  const invD = deriv / dist;
  let gx = tx * invD;
  let gy = ty * invD;
  let gz = tz * invD;
  const gn = gx * nx + gy * ny + gz * nz;
  gx -= gn * nx;
  gy -= gn * ny;
  gz -= gn * nz;
  return { energy, gx, gy, gz };
}

/** Evaluate point spring E = 0.5 * k * ||x - target||^2 and accumulate gradient. */
export function evalPointSpring(
  pos: Float32Array,
  vIdx: number,
  tx: number,
  ty: number,
  tz: number,
  stiffness: number,
  gradOut?: Float32Array,
): number {
  const dx = pos[vIdx * 3] - tx;
  const dy = pos[vIdx * 3 + 1] - ty;
  const dz = pos[vIdx * 3 + 2] - tz;
  if (gradOut) {
    gradOut[vIdx * 3] += stiffness * dx;
    gradOut[vIdx * 3 + 1] += stiffness * dy;
    gradOut[vIdx * 3 + 2] += stiffness * dz;
  }
  return 0.5 * stiffness * (dx * dx + dy * dy + dz * dz);
}

/**
 * Evaluate a 1-to-4 vertex weighted spring (barycentric / patch grab) with optional
 * force magnitude cap (`maxForce` in N) and velocity damping (`damping` in N·s/m).
 */
export function evalWeightedSpring(
  pos: Float32Array,
  prevPos: Float32Array | null,
  verts: readonly [number, number, number, number],
  weights: readonly [number, number, number, number],
  tx: number,
  ty: number,
  tz: number,
  stiffness: number,
  maxForce = 0,
  damping = 0,
  invDt = 0,
  gradOut?: Float32Array,
): number {
  let px = 0, py = 0, pz = 0;
  let ppx = 0, ppy = 0, ppz = 0;
  for (let c = 0; c < 4; c++) {
    const w = weights[c];
    if (w <= 0) continue;
    const o = verts[c] * 3;
    px += w * pos[o];
    py += w * pos[o + 1];
    pz += w * pos[o + 2];
    if (prevPos && damping > 0) {
      ppx += w * prevPos[o];
      ppy += w * prevPos[o + 1];
      ppz += w * prevPos[o + 2];
    }
  }
  const dx = px - tx;
  const dy = py - ty;
  const dz = pz - tz;
  let fx = stiffness * dx;
  let fy = stiffness * dy;
  let fz = stiffness * dz;
  if (prevPos && damping > 0 && invDt > 0) {
    const scale = damping * invDt;
    fx += scale * (px - ppx);
    fy += scale * (py - ppy);
    fz += scale * (pz - ppz);
  }
  if (maxForce > 0) {
    const fLen = Math.hypot(fx, fy, fz);
    if (fLen > maxForce) {
      const s = maxForce / fLen;
      fx *= s;
      fy *= s;
      fz *= s;
    }
  }
  if (gradOut) {
    for (let c = 0; c < 4; c++) {
      const w = weights[c];
      if (w <= 0) continue;
      const o = verts[c] * 3;
      gradOut[o] += w * fx;
      gradOut[o + 1] += w * fy;
      gradOut[o + 2] += w * fz;
    }
  }
  return 0.5 * stiffness * (dx * dx + dy * dy + dz * dz);
}

/** Evaluate stitch constraint E = 0.5 * k * ||(x_i - x_j) - r * (x_k - x_j)||^2 and accumulate gradient. */
export function evalStitchConstraint(
  pos: Float32Array,
  i: number,
  j: number,
  k: number,
  ratio: number,
  stiffness: number,
  gradOut?: Float32Array,
): number {
  const gx = pos[i * 3] - pos[j * 3] - ratio * (pos[k * 3] - pos[j * 3]);
  const gy = pos[i * 3 + 1] - pos[j * 3 + 1] - ratio * (pos[k * 3 + 1] - pos[j * 3 + 1]);
  const gz = pos[i * 3 + 2] - pos[j * 3 + 2] - ratio * (pos[k * 3 + 2] - pos[j * 3 + 2]);
  if (gradOut) {
    const fx = stiffness * gx, fy = stiffness * gy, fz = stiffness * gz;
    gradOut[i * 3] += fx;
    gradOut[i * 3 + 1] += fy;
    gradOut[i * 3 + 2] += fz;
    const wj = -(1.0 - ratio);
    gradOut[j * 3] += wj * fx;
    gradOut[j * 3 + 1] += wj * fy;
    gradOut[j * 3 + 2] += wj * fz;
    const wk = -ratio;
    gradOut[k * 3] += wk * fx;
    gradOut[k * 3 + 1] += wk * fy;
    gradOut[k * 3 + 2] += wk * fz;
  }
  return 0.5 * stiffness * (gx * gx + gy * gy + gz * gz);
}

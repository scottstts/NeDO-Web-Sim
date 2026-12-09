/**
 * Cascade — Reusable procedural hard-surface & architectural geometry builders.
 *
 * Every visible manufactured and stone form is modeled with real bevels, revolved profiles,
 * full wall thickness, and true cut openings — avoiding razor-edged bare primitives.
 */

import * as THREE from 'three/webgpu';

/**
 * Chamfered/beveled rectangular block centered at origin `(w × h × d)` along X, Y, Z.
 * Built by extruding a rounded-corner 2D profile with smooth 3-segment bevels so grazing
 * light catches every architectural edge cleanly.
 */
export function createBeveledBox(
  w: number,
  h: number,
  d: number,
  bevel = 0.008,
  cornerRadius = bevel,
): THREE.BufferGeometry {
  const b = Math.min(bevel, w * 0.22, h * 0.22, d * 0.22);
  const r = Math.max(0.0005, Math.min(cornerRadius, (w - 2 * b) * 0.45, (h - 2 * b) * 0.45));
  const hw = Math.max(0.001, w * 0.5 - b);
  const hh = Math.max(0.001, h * 0.5 - b);
  const depth = Math.max(0.001, d - 2 * b);

  const shape = new THREE.Shape();
  shape.moveTo(-hw + r, -hh);
  shape.lineTo(hw - r, -hh);
  shape.quadraticCurveTo(hw, -hh, hw, -hh + r);
  shape.lineTo(hw, hh - r);
  shape.quadraticCurveTo(hw, hh, hw - r, hh);
  shape.lineTo(-hw + r, hh);
  shape.quadraticCurveTo(-hw, hh, -hw, hh - r);
  shape.lineTo(-hw, -hh + r);
  shape.quadraticCurveTo(-hw, -hh, -hw + r, -hh);

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelSegments: 3,
    curveSegments: 6,
  });
  geom.translate(0, 0, -depth * 0.5);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Revolved lathe solid from a 2D `[radius, y]` profile list (in local Y-up space),
 * with seam-averaged vertex normals along `phi = 0 / 2π` so spun metal never shows a vertical seam.
 */
export function createRevolvedProfile(
  profile: ReadonlyArray<readonly [number, number]>,
  segments = 32,
): THREE.BufferGeometry {
  const pts = profile.map(([r, y]) => new THREE.Vector2(Math.max(0, r), y));
  const geom = new THREE.LatheGeometry(pts, segments);
  geom.computeVertexNormals();

  // LatheGeometry duplicates the first and last column at phi=0 and phi=2π; average their normals
  const nAttr = geom.getAttribute('normal') as THREE.BufferAttribute;
  const ringLen = pts.length;
  for (let r = 0; r < ringLen; r++) {
    const i0 = r;
    const i1 = segments * ringLen + r;
    const nx = nAttr.getX(i0) + nAttr.getX(i1);
    const ny = nAttr.getY(i0) + nAttr.getY(i1);
    const nz = nAttr.getZ(i0) + nAttr.getZ(i1);
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-6) {
      nAttr.setXYZ(i0, nx / len, ny / len, nz / len);
      nAttr.setXYZ(i1, nx / len, ny / len, nz / len);
    }
  }
  nAttr.needsUpdate = true;
  return geom;
}

/**
 * Machined turned brass Galton peg with rear mounting flange, recessed neck groove,
 * gentle conical taper, and hemispherical domed tip (oriented along +Y from y=0 to y=length).
 */
export function createTurnedBrassPeg(radius: number, length: number): THREE.BufferGeometry {
  const rFlange = radius * 1.38;
  const rNeck = radius * 0.86;
  const rTip = radius * 0.92;
  const profile: Array<[number, number]> = [
    [0.0, 0.0],
    [rFlange, 0.0],
    [rFlange, 0.008],
    [rFlange * 0.94, 0.011],
    [rNeck, 0.013],
    [rNeck, 0.018],
    [radius * 1.04, 0.022],
    [radius * 1.02, length * 0.45],
    [rTip, length - rTip],
  ];
  // Smooth hemispherical cap at the tip
  const capSteps = 7;
  for (let i = 1; i <= capSteps; i++) {
    const a = (i / capSteps) * Math.PI * 0.5;
    profile.push([Math.cos(a) * rTip, length - rTip + Math.sin(a) * rTip]);
  }
  return createRevolvedProfile(profile, 24);
}

/**
 * Turned brass finial & stepped post crown (base at y=0).
 */
export function createTurnedFinial(postRadius: number): THREE.BufferGeometry {
  const r = postRadius;
  return createRevolvedProfile(
    [
      [0, 0],
      [r * 1.24, 0],
      [r * 1.24, 0.010],
      [r * 1.05, 0.014],
      [r * 0.78, 0.018],
      [r * 0.78, 0.024],
      [r * 1.15, 0.032],
      [r * 1.22, 0.042],
      [r * 1.05, 0.052],
      [r * 0.52, 0.060],
      [0, 0.064],
    ],
    28,
  );
}

/**
 * Stepped architectural post base flange (bolted to the stone plinth).
 */
export function createPostBaseFlange(postRadius: number): THREE.BufferGeometry {
  const r = postRadius;
  return createRevolvedProfile(
    [
      [0, 0],
      [r * 2.4, 0],
      [r * 2.4, 0.010],
      [r * 2.25, 0.014],
      [r * 1.85, 0.016],
      [r * 1.85, 0.028],
      [r * 1.65, 0.033],
      [r * 1.28, 0.036],
      [r * 1.15, 0.056],
      [r * 1.0, 0.062],
      [0, 0.062],
    ],
    28,
  );
}

/**
 * Turned knurled-groove brass sliding collar for the hammock tension posts (centered at y=0).
 */
export function createSlidingCollar(postRadius: number): THREE.BufferGeometry {
  const r = postRadius;
  return createRevolvedProfile(
    [
      [r * 1.02, -0.026],
      [r * 1.38, -0.026],
      [r * 1.48, -0.021],
      [r * 1.48, -0.012],
      [r * 1.32, -0.010],
      [r * 1.46, -0.007],
      [r * 1.46, 0.007],
      [r * 1.32, 0.010],
      [r * 1.48, 0.012],
      [r * 1.48, 0.021],
      [r * 1.38, 0.026],
      [r * 1.02, 0.026],
    ],
    28,
  );
}

/**
 * Spun-brass double-wall overhead bell hopper with real shell thickness (`~10 mm`),
 * rolled top lip, and flared funnel throat (centered at origin, y from -h/2 to +h/2).
 */
export function createSpunBrassHopper(
  topRadius = 0.25,
  bottomRadius = 0.145,
  height = 0.19,
  wallThick = 0.010,
): THREE.BufferGeometry {
  const yBot = -height * 0.5;
  const yTop = height * 0.5;
  const profile: Array<[number, number]> = [
    // Inner surface from bottom throat up to rolled lip
    [bottomRadius, yBot + 0.004],
    [bottomRadius + 0.008, yBot + height * 0.25],
    [bottomRadius + (topRadius - bottomRadius) * 0.45, yBot + height * 0.62],
    [topRadius - wallThick, yTop - 0.012],
    // Rolled top rim
    [topRadius - wallThick * 0.4, yTop],
    [topRadius + 0.010, yTop + 0.004],
    [topRadius + 0.018, yTop - 0.004],
    [topRadius + 0.012, yTop - 0.016],
    // Outer sculptural flared wall back down to stepped throat ring
    [topRadius + 0.002, yTop - 0.026],
    [bottomRadius + (topRadius - bottomRadius) * 0.5 + wallThick, yBot + height * 0.60],
    [bottomRadius + wallThick + 0.010, yBot + height * 0.22],
    [bottomRadius + wallThick + 0.014, yBot + 0.018],
    [bottomRadius + wallThick + 0.014, yBot + 0.004],
    [bottomRadius + wallThick * 0.5, yBot],
    [bottomRadius, yBot + 0.004],
  ];
  // LatheGeometry generates outward (+R) normals when traversing upward (+Y):
  // reverse so outer wall goes bottom->top (+R outward) and inner bowl goes top->bottom (-R inward)!
  profile.reverse();
  return createRevolvedProfile(profile, 48);
}

/**
 * Sculpted CNC-milled walnut cheek plate connecting the front tension post cleanly to the
 * recessed stone basin floor while framing all three rows of brass Galton pegs.
 * Extruded along X (thickness `thick`), centered at X=0 in local coordinates, with Y & Z in world space.
 */
export function createGaltonCheekPlate(
  zFrontPost: number,
  yTopPost: number,
  zBottomFoot: number,
  yBasinFloor: number,
  thick = 0.026,
): THREE.BufferGeometry {
  const bevel = 0.0045;
  const shape = new THREE.Shape();
  // 2D shape uses (x = world Z, y = world Y); we rotate around Y after extruding
  shape.moveTo(zFrontPost - 0.028, yTopPost + 0.032);
  shape.lineTo(zFrontPost + 0.032, yTopPost + 0.032);
  shape.quadraticCurveTo(zFrontPost + 0.14, yTopPost - 0.04, zBottomFoot + 0.045, yBasinFloor + 0.14);
  shape.lineTo(zBottomFoot + 0.045, yBasinFloor + 0.004);
  shape.lineTo(zBottomFoot - 0.055, yBasinFloor + 0.004);
  shape.quadraticCurveTo(zFrontPost + 0.03, yBasinFloor + 0.20, zFrontPost - 0.028, yTopPost - 0.06);
  shape.closePath();

  const d = Math.max(0.004, thick - 2 * bevel);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: d,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    curveSegments: 14,
  });
  // ExtrudeGeometry puts 2D (x=Z, y=Y) in XY and extrudes along +Z -> map Z_2d -> +Z_world, extrude -> X_world
  geom.translate(0, 0, -d * 0.5);
  geom.rotateY(-Math.PI * 0.5);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Full-thickness architectural wall with true cut semicircular-arched clerestory window openings.
 * Built via 2D `Shape` + `Path` holes extruded to full masonry thickness `wallDepth` with chamfered reveals.
 * Wall lies in the XY plane (width along X, height along Y, extruded centered along Z).
 */
export function createArchedWindowWall(opts: {
  width: number;
  height: number;
  depth: number;
  windows: ReadonlyArray<{ cx: number; sillY: number; w: number; rectH: number }>;
}): THREE.BufferGeometry {
  const { width, height, depth, windows } = opts;
  const hw = width * 0.5;
  const shape = new THREE.Shape();
  shape.moveTo(-hw, 0);
  shape.lineTo(hw, 0);
  shape.lineTo(hw, height);
  shape.lineTo(-hw, height);
  shape.closePath();

  for (const win of windows) {
    const r = win.w * 0.5;
    const archCy = win.sillY + win.rectH;
    const hole = new THREE.Path();
    hole.moveTo(win.cx - r, win.sillY);
    hole.lineTo(win.cx + r, win.sillY);
    hole.lineTo(win.cx + r, archCy);
    hole.absarc(win.cx, archCy, r, 0, Math.PI, false);
    hole.lineTo(win.cx - r, win.sillY);
    shape.holes.push(hole);
  }

  const bevel = 0.012;
  const d = Math.max(0.02, depth - 2 * bevel);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: d,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
    curveSegments: 20,
  });
  geom.translate(0, 0, -d * 0.5);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Continuous mitered stone basin curb built as a hollow extruded rectangular ring with chamfered
 * outer & inner rims (true solid wall thickness, zero z-fighting corner overlaps).
 */
export function createMiteredBasinCurb(
  innerHalfX: number,
  innerHalfZ: number,
  wallThick: number,
  height: number,
  bevel = 0.008,
): THREE.BufferGeometry {
  const ox = innerHalfX + wallThick;
  const oz = innerHalfZ + wallThick;
  const rOut = 0.018;
  const rIn = 0.010;

  const shape = new THREE.Shape();
  shape.moveTo(-ox + rOut, -oz);
  shape.lineTo(ox - rOut, -oz);
  shape.quadraticCurveTo(ox, -oz, ox, -oz + rOut);
  shape.lineTo(ox, oz - rOut);
  shape.quadraticCurveTo(ox, oz, ox - rOut, oz);
  shape.lineTo(-ox + rOut, oz);
  shape.quadraticCurveTo(-ox, oz, -ox, oz - rOut);
  shape.lineTo(-ox, -oz + rOut);
  shape.quadraticCurveTo(-ox, -oz, -ox + rOut, -oz);

  const hole = new THREE.Path();
  hole.moveTo(-innerHalfX + rIn, -innerHalfZ);
  hole.lineTo(innerHalfX - rIn, -innerHalfZ);
  hole.quadraticCurveTo(innerHalfX, -innerHalfZ, innerHalfX, -innerHalfZ + rIn);
  hole.lineTo(innerHalfX, innerHalfZ - rIn);
  hole.quadraticCurveTo(innerHalfX, innerHalfZ, innerHalfX - rIn, innerHalfZ);
  hole.lineTo(-innerHalfX + rIn, innerHalfZ);
  hole.quadraticCurveTo(-innerHalfX, innerHalfZ, -innerHalfX, innerHalfZ - rIn);
  hole.lineTo(-innerHalfX, -innerHalfZ + rIn);
  hole.quadraticCurveTo(-innerHalfX, -innerHalfZ, -innerHalfX + rIn, -innerHalfZ);
  shape.holes.push(hole);

  const b = Math.min(bevel, wallThick * 0.22, height * 0.22);
  const d = Math.max(0.01, height - 2 * b);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: d,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelSegments: 3,
    curveSegments: 8,
  });
  // ExtrudeGeometry extrudes in +Z -> rotateX(-PI/2) so ring lies horizontally in XZ and rises +Y
  geom.rotateX(-Math.PI * 0.5);
  geom.translate(0, b, 0);
  geom.computeVertexNormals();
  return geom;
}

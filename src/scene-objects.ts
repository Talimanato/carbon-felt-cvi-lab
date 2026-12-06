import * as THREE from 'three';
import type { ArrangementObject } from './arrangement.ts';

export interface FieldPiece {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  sample: [number, number, number];
  vertexCoordsMm: Float32Array; // xyz in mm for smooth trilinear field coloring
  objectId: string;
}

const SCALE = 1 / 600;

function arcAnnulusGeometry(
  innerMm: number,
  outerMm: number,
  thicknessMm: number,
  startAngle: number,
  endAngle: number,
  angularSegs = 12,
  radialSegs = 6,
  verticalSegs = 4,
): THREE.BufferGeometry {
  // Build clean 3D volumetric annular sector mesh with top, bottom, inner, outer, and end caps (if < 2pi)
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const innerM = innerMm * SCALE;
  const outerM = outerMm * SCALE;
  const halfT = (thicknessMm * 0.5) * SCALE;

  const pushQuad = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    p3: [number, number, number],
    n: [number, number, number],
    uv0: [number, number],
    uv1: [number, number],
    uv2: [number, number],
    uv3: [number, number],
  ) => {
    const base = positions.length / 3;
    positions.push(...p0, ...p1, ...p2, ...p3);
    normals.push(...n, ...n, ...n, ...n);
    uvs.push(...uv0, ...uv1, ...uv2, ...uv3);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };

  // Top (+Y) and Bottom (-Y) radial-angular grids for smooth vertex field interpolation
  for (const signY of [1, -1] as const) {
    const y = signY * halfT;
    const ny = signY;
    const gridStart = positions.length / 3;
    for (let ir = 0; ir <= radialSegs; ir++) {
      const fr = ir / radialSegs;
      const r = innerM + (outerM - innerM) * fr;
      for (let ia = 0; ia <= angularSegs; ia++) {
        const fa = ia / angularSegs;
        const ang = startAngle + (endAngle - startAngle) * fa;
        const x = Math.cos(ang) * r;
        const z = Math.sin(ang) * r;
        positions.push(x, y, z);
        normals.push(0, ny, 0);
        uvs.push(x * 3.0 + 0.5, z * 3.0 + 0.5);
      }
    }
    const stride = angularSegs + 1;
    for (let ir = 0; ir < radialSegs; ir++) {
      for (let ia = 0; ia < angularSegs; ia++) {
        const a = gridStart + ir * stride + ia;
        const b = a + 1;
        const c = a + stride + 1;
        const d = a + stride;
        if (signY > 0) {
          indices.push(a, d, c, a, c, b);
        } else {
          indices.push(a, b, c, a, c, d);
        }
      }
    }
  }

  // Outer wall (r = outerM) and Inner wall (r = innerM, if > 0)
  for (const isOuter of [true, false]) {
    const r = isOuter ? outerM : innerM;
    if (r <= 1e-6) continue;
    const wallStart = positions.length / 3;
    for (let iy = 0; iy <= verticalSegs; iy++) {
      const fy = iy / verticalSegs;
      const y = -halfT + 2 * halfT * fy;
      for (let ia = 0; ia <= angularSegs; ia++) {
        const fa = ia / angularSegs;
        const ang = startAngle + (endAngle - startAngle) * fa;
        const cx = Math.cos(ang);
        const cz = Math.sin(ang);
        positions.push(cx * r, y, cz * r);
        normals.push(isOuter ? cx : -cx, 0, isOuter ? cz : -cz);
        uvs.push(fa * 2.0, fy);
      }
    }
    const stride = angularSegs + 1;
    for (let iy = 0; iy < verticalSegs; iy++) {
      for (let ia = 0; ia < angularSegs; ia++) {
        const a = wallStart + iy * stride + ia;
        const b = a + 1;
        const c = a + stride + 1;
        const d = a + stride;
        if (isOuter) {
          indices.push(a, d, c, a, c, b);
        } else {
          indices.push(a, b, c, a, c, d);
        }
      }
    }
  }

  // End caps only if arc < 2*PI (keep flush internal seams invisible or closed for clipping)
  if (Math.abs(endAngle - startAngle) < Math.PI * 1.999) {
    for (const [ang, dir] of [[startAngle, -1], [endAngle, 1]] as const) {
      const nx = -Math.sin(ang) * dir;
      const nz = Math.cos(ang) * dir;
      const cx = Math.cos(ang);
      const cz = Math.sin(ang);
      const p0: [number, number, number] = [cx * innerM, -halfT, cz * innerM];
      const p1: [number, number, number] = [cx * outerM, -halfT, cz * outerM];
      const p2: [number, number, number] = [cx * outerM, halfT, cz * outerM];
      const p3: [number, number, number] = [cx * innerM, halfT, cz * innerM];
      if (dir > 0) {
        pushQuad(p0, p3, p2, p1, [nx, 0, nz], [0, 0], [0, 1], [1, 1], [1, 0]);
      } else {
        pushQuad(p0, p1, p2, p3, [nx, 0, nz], [0, 0], [1, 0], [1, 1], [0, 1]);
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  return geom;
}

function rotated(x: number, z: number, degrees: number): [number, number] {
  const angle = degrees * Math.PI / 180;
  return [x * Math.cos(angle) - z * Math.sin(angle), x * Math.sin(angle) + z * Math.cos(angle)];
}

function buildVertexCoordsMm(
  geom: THREE.BufferGeometry,
  offsetMm: [number, number, number],
  rotationYDeg: number,
): Float32Array {
  const pos = geom.getAttribute('position');
  const out = new Float32Array(pos.count * 3);
  const rad = rotationYDeg * Math.PI / 180;
  const ca = Math.cos(rad);
  const sa = Math.sin(rad);
  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i) * 600;
    const ly = pos.getY(i) * 600;
    const lz = pos.getZ(i) * 600;
    // Mesh rotation.y = -rad matches rotated(x, z, rotationYDeg)
    const wx = lx * ca - lz * sa + offsetMm[0];
    const wz = lx * sa + lz * ca + offsetMm[2];
    const wy = ly + offsetMm[1];
    out[i * 3] = wx;
    out[i * 3 + 1] = wy;
    out[i * 3 + 2] = wz;
  }
  return out;
}

/**
 * Builds high-tessellation smooth continuous felt meshes with vertex color buffers
 * for seamless trilinear field interpolation and PBR carbon-felt surface shading.
 */
export function createFeltPieces(objects: ArrangementObject[], material: THREE.MeshStandardMaterial): FieldPiece[] {
  const pieces: FieldPiece[] = [];
  for (const item of objects.filter(object => object.role === 'porous')) {
    const thickness = item.thickness ?? item.height ?? 0;
    if (item.shape === 'box') {
      const width = (item.width ?? 0) / 2;
      const depth = (item.depth ?? 0) / 2;
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const localX = sx * width / 2;
          const localZ = sz * depth / 2;
          const [rx, rz] = rotated(localX, localZ, item.rotationY);
          const geom = new THREE.BoxGeometry(width * SCALE, thickness * SCALE, depth * SCALE, 4, 3, 4);
          const vCount = geom.getAttribute('position').count;
          geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vCount * 3).fill(1), 3));
          const mat = material.clone();
          mat.vertexColors = true;
          const mesh = new THREE.Mesh(geom, mat);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          mesh.position.set((item.x + rx) * SCALE, item.y * SCALE, (item.z + rz) * SCALE);
          mesh.rotation.y = -item.rotationY * Math.PI / 180;
          const vertexCoordsMm = buildVertexCoordsMm(geom, [item.x + rx, item.y, item.z + rz], item.rotationY);
          pieces.push({
            mesh,
            sample: [item.x + rx, item.y, item.z + rz],
            vertexCoordsMm,
            objectId: item.id,
          });
        }
      }
      continue;
    }

    if (item.shape !== 'cylinder' && item.shape !== 'annulus') continue;
    const outer = (item.diameter ?? 0) / 2;
    const inner = item.shape === 'annulus' ? (item.innerDiameter ?? 0) / 2 : 0;

    // 4 flush quadrants per ring/disc: zero visual seams + >= 4 FieldPieces per object + smooth radial-vertical vertex grid
    const quadrants = 4;
    for (let q = 0; q < quadrants; q++) {
      const start = q * (Math.PI / 2);
      const end = (q + 1) * (Math.PI / 2);
      const geom = arcAnnulusGeometry(inner, outer, thickness, start, end, 14, 7, 4);
      const vCount = geom.getAttribute('position').count;
      geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vCount * 3).fill(1), 3));
      const mat = material.clone();
      mat.vertexColors = true;
      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.position.set(item.x * SCALE, item.y * SCALE, item.z * SCALE);
      const midAngle = (start + end) * 0.5;
      const midR = (inner + outer) * 0.5;
      const vertexCoordsMm = buildVertexCoordsMm(geom, [item.x, item.y, item.z], 0);
      pieces.push({
        mesh,
        sample: [item.x + midR * Math.cos(midAngle), item.y, item.z + midR * Math.sin(midAngle)],
        vertexCoordsMm,
        objectId: item.id,
      });
    }
  }
  return pieces;
}

export function createImportedFelt(vertices: number[], material: THREE.MeshStandardMaterial): FieldPiece {
  const vertexCoordsMm = new Float32Array(vertices);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(vertexCoordsMm.map(coordinate => coordinate * SCALE), 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vertices.length).fill(1), 3));
  geometry.computeVertexNormals();
  const surface = material.clone();
  surface.side = THREE.DoubleSide;
  surface.vertexColors = true;
  surface.normalMap = null;
  surface.roughnessMap = null;
  surface.map = null;
  const mesh = new THREE.Mesh(geometry, surface);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return { mesh, sample: [0, 0, 0], vertexCoordsMm, objectId: 'imported-felt' };
}

import * as THREE from 'three';
import type { SimulationDiagnostics, VoxelFields } from './model';

export function meshSection(stats: NonNullable<SimulationDiagnostics['meshStats']>, diameter: number, height: number): THREE.LineSegments {
  const [dx, dy] = stats.spacingMm;
  const radial = stats.spacingMm.length === 2;
  const radius = diameter / 2;
  const n = Math.round((radial ? radius : diameter) / dx);
  const m = Math.round(height / dy);
  const left = radial ? 0 : -radius;
  const positions: number[] = [];
  for (let i = 0; i <= n; i++) {
    const x = left + i * dx;
    positions.push(x, -height / 2, 0, x, height / 2, 0);
  }
  for (let j = 0; j <= m; j++) {
    const y = -height / 2 + j * dy;
    positions.push(left, y, 0, radius, y, 0);
  }
  return lineSegments(positions, '#0369a1');
}

function lineSegments(positions: number[], color: string): THREE.LineSegments {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.65 }));
}

const faces = [
  { direction: [-1, 0, 0], corners: [[0,0,0], [0,0,1], [0,1,1], [0,1,0]] },
  { direction: [1, 0, 0], corners: [[1,0,0], [1,1,0], [1,1,1], [1,0,1]] },
  { direction: [0, -1, 0], corners: [[0,0,0], [1,0,0], [1,0,1], [0,0,1]] },
  { direction: [0, 1, 0], corners: [[0,1,0], [0,1,1], [1,1,1], [1,1,0]] },
  { direction: [0, 0, -1], corners: [[0,0,0], [0,1,0], [1,1,0], [1,0,0]] },
  { direction: [0, 0, 1], corners: [[0,0,1], [1,0,1], [1,1,1], [0,1,1]] },
];

export function closedPoreSurface(grid: VoxelFields, mask: Float32Array): THREE.Mesh | null {
  const { nx, ny, nz, dx, dy, dz } = grid;
  const closed = (x: number, y: number, z: number) =>
    x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz && mask[(z * ny + y) * nx + x] >= 0.5;
  const positions: number[] = [];
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        if (!closed(x, y, z)) continue;
        for (const { direction: [ix, iy, iz], corners } of faces) {
          if (closed(x + ix, y + iy, z + iz)) continue;
          for (const corner of [0, 1, 2, 0, 2, 3]) {
            const [a, b, c] = corners[corner];
            positions.push((x + a - nx / 2) * dx, (y + b - ny / 2) * dy, (z + c - nz / 2) * dz);
          }
        }
      }
    }
  }
  if (!positions.length) return null;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  return new THREE.Mesh(geometry, new THREE.MeshNormalMaterial({ depthTest: false, transparent: true, opacity: 0.62 }));
}

export function velocityArrows(grid: VoxelFields, velocity: Float32Array, referenceSpeed: number): THREE.LineSegments {
  const { nx, ny, nz, dx, dy, dz } = grid;
  const positions: number[] = [];
  const stride = Math.max(1, Math.ceil(Math.max(nx, ny, nz) / 9));
  const maxLength = 0.8 * stride * Math.min(dx, dy, dz);
  const origin = new THREE.Vector3();
  const direction = new THREE.Vector3();
  const end = new THREE.Vector3();
  const side = new THREE.Vector3();
  const axis = new THREE.Vector3();
  for (let z = 0; z < nz; z += stride) {
    for (let y = 0; y < ny; y += stride) {
      for (let x = 0; x < nx; x += stride) {
        const i = 3 * ((z * ny + y) * nx + x);
        direction.set(velocity[i], velocity[i + 1], velocity[i + 2]);
        const speed = direction.length();
        if (speed < 1e-6) continue;
        direction.divideScalar(speed);
        const length = maxLength * Math.min(1, speed / Math.max(referenceSpeed, 1e-6));
        origin.set((x + 0.5 - nx / 2) * dx, (y + 0.5 - ny / 2) * dy, (z + 0.5 - nz / 2) * dz);
        end.copy(origin).addScaledVector(direction, length);
        axis.set(Math.abs(direction.y) > 0.8 ? 1 : 0, Math.abs(direction.y) > 0.8 ? 0 : 1, 0);
        side.crossVectors(direction, axis).normalize().multiplyScalar(length * 0.16);
        origin.toArray(positions, positions.length);
        end.toArray(positions, positions.length);
        origin.copy(end).addScaledVector(direction, -length * 0.27);
        for (const sign of [-1, 1]) {
          end.toArray(positions, positions.length);
          origin.addScaledVector(side, sign).toArray(positions, positions.length);
          origin.addScaledVector(side, -sign);
        }
      }
    }
  }
  return lineSegments(positions, '#0d9488');
}

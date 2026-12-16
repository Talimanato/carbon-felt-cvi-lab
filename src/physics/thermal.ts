import { generateHeaterObjects, type ArrangementObject } from '../arrangement.ts';
import type { Config } from '../model.ts';
import type { VoxelGrid } from './voxelize.ts';
import { t } from '../i18n.ts';

export interface ThermalResult {
  temperature: Float32Array;
  iterations: number;
  mean: number;
  min: number;
  max: number;
}

function index(nx: number, ny: number, x: number, y: number, z: number): number {
  return (z * ny + y) * nx + x;
}

// Steady pseudo-transient heat diffusion in Celsius. Heater tubes are Dirichlet sources at the
// control temperature; the furnace wall is held cooler. This reduced model is for spatial heating
// sensitivity, not calibrated radiation-capable furnace design.
export function solveThermalField(
  config: Config,
  grid: VoxelGrid,
  steps = 420,
  arrangement?: ArrangementObject[],
  heatingPower?: Float32Array,
  onIteration?: (iteration: number, total: number) => void,
): ThermalResult {
  const count = grid.nx * grid.ny * grid.nz;
  const temperature = new Float32Array(count).fill(config.temperature - 45);
  const next = new Float32Array(count);
  const fixed = new Uint8Array(count);
  if (heatingPower && heatingPower.length !== count) throw new Error(t('physics.emPowerSize'));
  const wallTemperature = config.temperature - 45;
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = index(grid.nx, grid.ny, x, y, z);
    const px = -radius + (x + 0.5) * grid.dx;
    const pz = -radius + (z + 0.5) * grid.dz;
    const py = -halfHeight + (y + 0.5) * grid.dy;
    if (grid.solid[id] || Math.abs(Math.abs(py) - halfHeight) < grid.dy * 0.75) {
      fixed[id] = 1;
      temperature[id] = wallTemperature;
    }
  }
  const resistanceHeaters = config.heatingMode === 'resistance' ? arrangement?.filter(item => item.role === 'heater') ?? generateHeaterObjects(config) : [];
  for (const heater of resistanceHeaters) {
    const heaterRadius = (heater.diameter ?? 18) / 2 + Math.max(grid.dx, grid.dz) * 0.35;
    const heaterHalfHeight = (heater.height ?? config.height * 0.78) / 2;
    for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
      const id = index(grid.nx, grid.ny, x, y, z);
      if (grid.solid[id]) continue;
      const px = -radius + (x + 0.5) * grid.dx;
      const pz = -radius + (z + 0.5) * grid.dz;
      const py = -halfHeight + (y + 0.5) * grid.dy;
      const distance = Math.hypot(px - heater.x, pz - heater.z);
      if (!fixed[id] && Math.abs(py - heater.y) <= heaterHalfHeight && distance <= heaterRadius && !grid.porous[id]) {
        fixed[id] = 1;
        temperature[id] = config.temperature;
      }
    }
    // Coarse grids can straddle a thin tube without any centre falling inside it. Pin the nearest
    // horizontal voxel as well so a physically present heater never disappears from the solve.
    const centerX = Math.max(0, Math.min(grid.nx - 1, Math.floor((heater.x + radius) / grid.dx)));
    const centerZ = Math.max(0, Math.min(grid.nz - 1, Math.floor((heater.z + radius) / grid.dz)));
    let bestX = -1;
    let bestZ = -1;
    let bestDistance = Infinity;
    for (let oz = -2; oz <= 2; oz++) for (let ox = -2; ox <= 2; ox++) {
      const xi = centerX + ox;
      const zi = centerZ + oz;
      if (xi < 0 || xi >= grid.nx || zi < 0 || zi >= grid.nz) continue;
      const sample = index(grid.nx, grid.ny, xi, 0, zi);
      if (grid.solid[sample] || grid.porous[sample]) continue;
      const px = -radius + (xi + 0.5) * grid.dx;
      const pz = -radius + (zi + 0.5) * grid.dz;
      const distance = Math.hypot(px - heater.x, pz - heater.z);
      if (distance < bestDistance) { bestDistance = distance; bestX = xi; bestZ = zi; }
    }
    if (bestX >= 0) for (let y = 0; y < grid.ny; y++) {
      const py = -halfHeight + (y + 0.5) * grid.dy;
      if (Math.abs(py - heater.y) > heaterHalfHeight) continue;
      const id = index(grid.nx, grid.ny, bestX, y, bestZ);
      if (!fixed[id] && !grid.solid[id] && !grid.porous[id]) {
        fixed[id] = 1;
        temperature[id] = config.temperature;
      }
    }
    // A very short tube can fall between vertical voxel centres. Pin the nearest centreline
    // voxel once so the reduced solve cannot omit a physically present heat source.
    if (bestX >= 0) {
      const nearestY = Math.max(0, Math.min(grid.ny - 1, Math.floor((heater.y + halfHeight) / grid.dy)));
      const id = index(grid.nx, grid.ny, bestX, nearestY, bestZ);
      if (!fixed[id] && !grid.solid[id] && !grid.porous[id]) {
        fixed[id] = 1;
        temperature[id] = config.temperature;
      }
    }
  }
  const value = (field: Float32Array, x: number, y: number, z: number, fallback: number): number => {
    if (x < 0 || x >= grid.nx || y < 0 || y >= grid.ny || z < 0 || z >= grid.nz) return fallback;
    return field[index(grid.nx, grid.ny, x, y, z)];
  };
  const dt = 0.16;
  const diffusivity = 0.22;
  for (let iteration = 0; iteration < steps; iteration++) {
    for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
      const id = index(grid.nx, grid.ny, x, y, z);
      if (fixed[id]) { next[id] = temperature[id]; continue; }
      const c = temperature[id];
      const laplacian = value(temperature,x-1,y,z,c)+value(temperature,x+1,y,z,c)
        +value(temperature,x,y-1,z,c)+value(temperature,x,y+1,z,c)
        +value(temperature,x,y,z-1,c)+value(temperature,x,y,z+1,c)-6*c;
      const porousCorrection = 1 + grid.porous[id] / 255 * 0.35;
      next[id] = c + dt * (diffusivity * porousCorrection * laplacian + (heatingPower?.[id] ?? 0) * 2.2);
    }
    temperature.set(next);
    if (onIteration && (iteration % 20 === 19 || iteration === steps - 1)) onIteration(iteration + 1, steps);
  }
  let min=Infinity,max=-Infinity,total=0,counted=0;
  for(let id=0;id<count;id++) if(!grid.solid[id]) {min=Math.min(min,temperature[id]);max=Math.max(max,temperature[id]);total+=temperature[id];counted++}
  return { temperature, iterations: steps, mean: counted?total/counted:0, min, max };
}

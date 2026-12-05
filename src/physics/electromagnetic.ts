import type { ArrangementObject } from '../arrangement.ts';
import type { Config } from '../model.ts';
import type { VoxelGrid } from './voxelize.ts';

export interface ElectromagneticResult {
  magnetic: Float32Array;
  power: Float32Array;
  maxMagnetic: number;
  maxPower: number;
}

function index(nx: number, ny: number, x: number, y: number, z: number): number {
  return (z * ny + y) * nx + x;
}

// Reduced-order magnetostatic/eddy heating proxy. Units are engineering estimates, not a full
// frequency-domain Maxwell solve: induction is represented by radially attenuated coil coupling,
// E-CVI by load-current self-field, and resistance heaters by line-current magnetic leakage.
export function solveElectromagneticField(config: Config, grid: VoxelGrid, arrangement: ArrangementObject[]): ElectromagneticResult {
  const count = grid.nx * grid.ny * grid.nz;
  const magnetic = new Float32Array(count);
  const power = new Float32Array(count);
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const mu0 = 4 * Math.PI * 1e-7;
  const loadingRadius = Math.max(1, radius * config.loadingDiameter / 100);
  const frequency = Math.max(1, config.coilFrequency);
  const skinDepth = 90 / Math.sqrt(frequency);
  const heaters = arrangement.filter(item => item.role === 'heater');
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = index(grid.nx, grid.ny, x, y, z);
    if (grid.solid[id] && !grid.solidFraction[id]) continue;
    const px = -radius + (x + 0.5) * grid.dx;
    const py = -halfHeight + (y + 0.5) * grid.dy;
    const pz = -radius + (z + 0.5) * grid.dz;
    const radial = Math.max(1, Math.hypot(px, pz));
    let field = 0;
    if (config.heatingMode === 'resistance') {
      for (const heater of heaters) {
        const distance = Math.max(8, Math.hypot(px - heater.x, pz - heater.z));
        const half = (heater.height ?? config.height * 0.78) / 2;
        if (Math.abs(py - heater.y) <= half) field += mu0 * 120 / (2 * Math.PI * distance / 1000);
      }
    } else if (config.heatingMode === 'induction') {
      const inward = Math.max(0, radius - radial);
      const attenuation = Math.exp(-inward / Math.max(10, skinDepth));
      const endEffect = 0.78 + 0.22 * Math.cos(Math.PI * py / Math.max(config.height, 1));
      field = config.coilCurrent * 850 / Math.max(config.height, 1) * attenuation * endEffect;
    } else {
      const inside = radial <= loadingRadius;
      const enclosed = inside ? config.electrodeCurrent * (radial / loadingRadius) ** 2 : config.electrodeCurrent;
      field = mu0 * enclosed / (2 * Math.PI * radial / 1000);
    }
    magnetic[id] = field;
    const conductiveFraction = Math.max(grid.porous[id], grid.solidFraction[id]) / 255;
    if (config.heatingMode === 'induction') {
      power[id] = Math.min(1, conductiveFraction * Math.min(1, field / 900) ** 2 * frequency / 20);
    } else if (config.heatingMode === 'ecvi') {
      power[id] = Math.min(1, grid.porous[id] / 255 * Math.min(1, config.electrodeCurrent / 160) ** 2);
    }
  }
  let maxMagnetic = 0;
  let maxPower = 0;
  for (let id = 0; id < count; id++) {
    maxMagnetic = Math.max(maxMagnetic, magnetic[id]);
    maxPower = Math.max(maxPower, power[id]);
  }
  return { magnetic, power, maxMagnetic, maxPower };
}

// Applies the volumetric eddy/direct-current heating proxy as a bounded temperature correction.
// This is intentionally explicit rather than fed back into the diffusion matrix: it exposes the
// coupling direction and spatial pattern without pretending that the coarse grid solves radiation.
export function applyElectromagneticHeating(config: Config, grid: VoxelGrid, temperature: Float32Array, electromagnetic: ElectromagneticResult): void {
  if (electromagnetic.maxPower <= 0) return;
  for (let id = 0; id < temperature.length; id++) {
    if (grid.solid[id] && !grid.porous[id]) continue;
    const normalized = electromagnetic.power[id] / electromagnetic.maxPower;
    temperature[id] = Math.min(config.temperature + 18, temperature[id] + normalized * 24);
  }
}

export function applyThermalBuoyancy(config: Config, grid: VoxelGrid, velocity: Float32Array, temperature: Float32Array): void {
  if (config.gravity <= 0) return;
  let meanTemperature = 0;
  let meanSpeed = 0;
  let count = 0;
  for (let id = 0; id < grid.solid.length; id++) {
    if (grid.solid[id]) continue;
    const ux = velocity[id * 3];
    const uy = velocity[id * 3 + 1];
    const uz = velocity[id * 3 + 2];
    meanSpeed += Math.hypot(ux, uy, uz);
    meanTemperature += temperature[id];
    count++;
  }
  if (!count || meanSpeed <= 0) return;
  meanTemperature /= count;
  meanSpeed /= count;
  for (let id = 0; id < grid.solid.length; id++) {
    if (grid.solid[id]) continue;
    const anomaly = (temperature[id] - meanTemperature) / Math.max(meanTemperature + 273.15, 1);
    velocity[id * 3 + 1] += meanSpeed * (config.gravity / 9.81) * 2 * anomaly;
  }
}

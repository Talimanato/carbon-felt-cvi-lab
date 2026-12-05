import type { Config } from '../model.ts';
import type { FlowBoundary } from './lbm.ts';

export interface TransportGrid {
  nx: number;
  ny: number;
  nz: number;
  solid: Uint8Array;
  porous: Uint8Array;
  velocity: ArrayLike<number>;
}

export function normalizeVelocityForTransport(grid: TransportGrid, targetMeanSpeed = 0.035): Float32Array {
  let mean = 0;
  let count = 0;
  for (let id = 0; id < grid.nx * grid.ny * grid.nz; id++) {
    if (grid.solid[id]) continue;
    mean += Math.hypot(grid.velocity[id * 3], grid.velocity[id * 3 + 1], grid.velocity[id * 3 + 2]);
    count++;
  }
  const scale = count && mean > 0 ? targetMeanSpeed / (mean / count) : 1;
  const scaled = new Float32Array(grid.velocity.length);
  for (let index = 0; index < grid.velocity.length; index++) scaled[index] = grid.velocity[index] * scale;
  return scaled;
}

export function precursorInletValue(config: Pick<Config, 'gas' | 'fraction'>): number {
  return config.gas === 'argon' || config.fraction <= 0 ? 0 : 1;
}

export interface TransportResult {
  concentration: Float32Array;
  iterations: number;
  mean: number;
  porousMean: number;
}

function index(nx: number, ny: number, x: number, y: number, z: number): number {
  return (z * ny + y) * nx + x;
}

function boundaryCoordinates(grid: TransportGrid, boundary: FlowBoundary, plane: number, inlet = true): [number, number, number][] {
  const result: [number, number, number][] = [];
  const aMax = boundary.axis === 'x' ? grid.ny : grid.nx;
  const bMax = boundary.axis === 'z' ? grid.ny : grid.nz;
  const centerA = inlet ? boundary.inletA : boundary.outletA;
  const centerB = inlet ? boundary.inletB : boundary.outletB;
  const radiusA = inlet ? boundary.inletRadiusA : boundary.outletRadiusA;
  const radiusB = inlet ? boundary.inletRadiusB : boundary.outletRadiusB;
  for (let a = 0; a < aMax; a++) for (let b = 0; b < bMax; b++) {
    if (centerA != null && centerB != null) {
      const fa = aMax > 1 ? a / (aMax - 1) : 0.5;
      const fb = bMax > 1 ? b / (bMax - 1) : 0.5;
      const ra = Math.max(radiusA ?? 0.18, 1 / Math.max(aMax - 1, 1));
      const rb = Math.max(radiusB ?? 0.18, 1 / Math.max(bMax - 1, 1));
      if (((fa - centerA) / ra) ** 2 + ((fb - centerB) / rb) ** 2 > 1) continue;
    }
    let x = boundary.axis === 'x' ? plane : a;
    const y = boundary.axis === 'y' ? plane : (boundary.axis === 'x' ? a : b);
    const z = boundary.axis === 'z' ? plane : b;
    if (boundary.axis === 'x') {
      const inward = plane === 0 ? 1 : -1;
      while (x >= 0 && x < grid.nx && grid.solid[index(grid.nx, grid.ny, x, y, z)]) x += inward;
      if (x < 0 || x >= grid.nx) continue;
    }
    result.push([x, y, z]);
  }
  return result;
}

// Pseudo-transient advection-diffusion-reaction solve in lattice units.
// This is deliberately an engineering reduced-order solver: absolute diffusivity/reaction constants
// must be calibrated before using the field quantitatively.
export function solveSpeciesTransport(
  grid: TransportGrid,
  boundary: FlowBoundary,
  options: {
    diffusivity?: number;
    reaction?: number;
    steps?: number;
    inletValue?: number;
    onIteration?: (iteration: number, total: number) => void;
  } = {},
): TransportResult {
  const diffusivity = options.diffusivity ?? 0.025;
  const reaction = options.reaction ?? 0.015;
  const steps = options.steps ?? 520;
  const inletValue = options.inletValue ?? 1;
  const count = grid.nx * grid.ny * grid.nz;
  const concentration = new Float32Array(count);
  const next = new Float32Array(count);
  const dt = 0.18;
  const axisSize = { x: grid.nx, y: grid.ny, z: grid.nz }[boundary.axis];
  const inletPlane = boundary.inletAt === 'min' ? 0 : axisSize - 1;
  const outletPlane = boundary.inletAt === 'min' ? axisSize - 1 : 0;

  const applyBoundary = (field: Float32Array): void => {
    for (const [x, y, z] of boundaryCoordinates(grid, boundary, inletPlane, true)) {
      const id = index(grid.nx, grid.ny, x, y, z);
      if (!grid.solid[id]) field[id] = inletValue;
    }
    const offset = boundary.inletAt === 'min' ? -1 : 1;
    for (const [x, y, z] of boundaryCoordinates(grid, boundary, outletPlane, false)) {
      const id = index(grid.nx, grid.ny, x, y, z);
      const nx = boundary.axis === 'x' ? x + offset : x;
      const ny = boundary.axis === 'y' ? y + offset : y;
      const nz = boundary.axis === 'z' ? z + offset : z;
      if (!grid.solid[id] && nx >= 0 && nx < grid.nx && ny >= 0 && ny < grid.ny && nz >= 0 && nz < grid.nz) {
        field[id] = field[index(grid.nx, grid.ny, nx, ny, nz)];
      }
    }
  };

  const value = (field: Float32Array, x: number, y: number, z: number, fallback: number): number => {
    if (x < 0 || x >= grid.nx || y < 0 || y >= grid.ny || z < 0 || z >= grid.nz) return fallback;
    const id = index(grid.nx, grid.ny, x, y, z);
    return grid.solid[id] ? fallback : field[id];
  };

  for (let iteration = 0; iteration < steps; iteration++) {
    applyBoundary(concentration);
    for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
      const id = index(grid.nx, grid.ny, x, y, z);
      if (grid.solid[id]) { next[id] = 0; continue; }
      const c = concentration[id];
      const ux = grid.velocity[id * 3];
      const uy = grid.velocity[id * 3 + 1];
      const uz = grid.velocity[id * 3 + 2];
      const west = value(concentration, x - 1, y, z, c);
      const east = value(concentration, x + 1, y, z, c);
      const south = value(concentration, x, y - 1, z, c);
      const north = value(concentration, x, y + 1, z, c);
      const back = value(concentration, x, y, z - 1, c);
      const front = value(concentration, x, y, z + 1, c);
      const dcx = ux >= 0 ? c - west : east - c;
      const dcy = uy >= 0 ? c - south : north - c;
      const dcz = uz >= 0 ? c - back : front - c;
      const laplacian = west + east + south + north + back + front - 6 * c;
      const sink = reaction * grid.porous[id] / 255 * c;
      next[id] = Math.max(0, Math.min(1.5, c + dt * (diffusivity * laplacian - ux * dcx - uy * dcy - uz * dcz - sink)));
    }
    concentration.set(next);
    if (options.onIteration && (iteration % 24 === 23 || iteration === steps - 1)) options.onIteration(iteration + 1, steps);
  }
  applyBoundary(concentration);
  let total = 0; let countFluid = 0; let porousTotal = 0; let porousCount = 0;
  for (let id = 0; id < count; id++) {
    if (grid.solid[id]) continue;
    total += concentration[id];
    countFluid++;
    if (grid.porous[id]) { porousTotal += concentration[id]; porousCount++; }
  }
  return { concentration, iterations: steps, mean: countFluid ? total / countFluid : 0,
    porousMean: porousCount ? porousTotal / porousCount : 0 };
}

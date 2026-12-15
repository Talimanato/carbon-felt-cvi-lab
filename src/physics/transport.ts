import type { Config } from '../model.ts';
import { boundaryPorts, type FlowBoundary } from './lbm.ts';

export interface TransportGrid {
  nx: number;
  ny: number;
  nz: number;
  solid: Uint8Array;
  solidFraction?: Uint8Array;
  porous: Uint8Array;
  velocity: ArrayLike<number>;
}

export interface WorkerTransportScaling {
  targetMeanSpeed: number;
  diffusivity: number;
  reaction: number;
}

export function workerTransportScaling(
  config: Pick<
    Config,
    'flow' | 'pressure' | 'temperature' | 'diameter' | 'gas' | 'carrier' | 'fiberRadiusUm' | 'kineticScale'
  >,
): WorkerTransportScaling {
  const tempK = Math.max(800, config.temperature) + 273.15;
  const refTempK = 1050 + 273.15;
  const pressure = Math.max(1, config.pressure);
  const diameterScale = Math.max(0.25, config.diameter / 600);
  const volumetricFlowScale = (Math.max(0.1, config.flow ?? 15) / 15) * (10 / pressure) * (tempK / refTempK) / (diameterScale * diameterScale);
  const targetMeanSpeed = Math.max(0.035, Math.min(0.28, 0.12 * volumetricFlowScale));
  const diffusivity = Math.max(0.008, Math.min(0.085, 0.024 * (10 / pressure) * Math.pow(tempK / refTempK, 1.5)));
  const gasFactor = config.gas === 'argon' ? 0 : config.gas === 'propane' ? 1.55 : 1.0;
  const h2Factor = config.carrier === 'hydrogen' ? 0.65 : 1.0;
  const arrhenius = Math.max(0.15, Math.min(5.0, Math.exp(18000 * (1 / refTempK - 1 / tempK))));
  const surfaceFactor = Math.max(0.35, Math.min(2.5, 4.5 / Math.max(2, config.fiberRadiusUm || 4.5)));
  const pressureFactor = Math.pow(pressure / 10, 0.6);
  const kineticScale = Math.max(0.05, Math.min(10, config.kineticScale || 1));
  const reaction = Math.max(
    0,
    Math.min(0.08, 0.0045 * gasFactor * h2Factor * arrhenius * surfaceFactor * pressureFactor * kineticScale),
  );
  return { targetMeanSpeed, diffusivity, reaction };
}

export function normalizeVelocityForTransport(grid: TransportGrid, targetMeanSpeed = 0.12): Float32Array {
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

// Steady-state upwind advection-diffusion-reaction solve using flow-aligned Gauss-Seidel / SOR.
// This avoids explicit Euler front-truncation in long reactors while staying fast in a WebWorker.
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
  const reaction = options.reaction ?? 0.0045;
  const steps = Math.max(1, options.steps ?? 260);
  const inletValue = Math.max(0, options.inletValue ?? 1);
  const count = grid.nx * grid.ny * grid.nz;
  const concentration = new Float32Array(count);
  const isInlet = new Uint8Array(count);
  const { inlet, outlet } = boundaryPorts(grid, boundary);
  const omega = 1.35;
  const minSweeps = Math.min(steps, 16);

  for (const [x, y, z] of inlet) {
    const id = index(grid.nx, grid.ny, x, y, z);
    isInlet[id] = 1;
    concentration[id] = inletValue;
  }

  const applyOutletBoundary = (): void => {
    const offset = boundary.inletAt === 'min' ? -1 : 1;
    for (const [x, y, z] of outlet) {
      const id = index(grid.nx, grid.ny, x, y, z);
      const ox = boundary.axis === 'x' ? x + offset : x;
      const oy = boundary.axis === 'y' ? y + offset : y;
      const oz = boundary.axis === 'z' ? z + offset : z;
      if (!grid.solid[id] && ox >= 0 && ox < grid.nx && oy >= 0 && oy < grid.ny && oz >= 0 && oz < grid.nz) {
        concentration[id] = concentration[index(grid.nx, grid.ny, ox, oy, oz)];
      }
    }
  };

  const xForward = !(boundary.axis === 'x' && boundary.inletAt === 'max');
  const yForward = !(boundary.axis === 'y' && boundary.inletAt === 'max');
  const zForward = !(boundary.axis === 'z' && boundary.inletAt === 'max');
  const xStart = xForward ? 0 : grid.nx - 1;
  const xEnd = xForward ? grid.nx : -1;
  const xStep = xForward ? 1 : -1;
  const yStart = yForward ? 0 : grid.ny - 1;
  const yEnd = yForward ? grid.ny : -1;
  const yStep = yForward ? 1 : -1;
  const zStart = zForward ? 0 : grid.nz - 1;
  const zEnd = zForward ? grid.nz : -1;
  const zStep = zForward ? 1 : -1;

  let iterations = 0;
  for (let iteration = 0; iteration < steps; iteration++) {
    iterations = iteration + 1;
    let maxDelta = 0;
    for (let z = zStart; z !== zEnd; z += zStep) {
      for (let y = yStart; y !== yEnd; y += yStep) {
        for (let x = xStart; x !== xEnd; x += xStep) {
          const id = index(grid.nx, grid.ny, x, y, z);
          if (grid.solid[id]) {
            concentration[id] = 0;
            continue;
          }
          if (isInlet[id]) {
            concentration[id] = inletValue;
            continue;
          }
          const ux = grid.velocity[id * 3];
          const uy = grid.velocity[id * 3 + 1];
          const uz = grid.velocity[id * 3 + 2];
          let diag = reaction * (grid.porous[id] / 255);
          let rhs = 0;

          if (x > 0) {
            const nid = id - 1;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (ux > 0 ? ux : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }
          if (x + 1 < grid.nx) {
            const nid = id + 1;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (ux < 0 ? -ux : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }
          if (y > 0) {
            const nid = id - grid.nx;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (uy > 0 ? uy : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }
          if (y + 1 < grid.ny) {
            const nid = id + grid.nx;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (uy < 0 ? -uy : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }
          if (z > 0) {
            const nid = id - grid.nx * grid.ny;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (uz > 0 ? uz : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }
          if (z + 1 < grid.nz) {
            const nid = id + grid.nx * grid.ny;
            if (!grid.solid[nid]) {
              const coeff = diffusivity + (uz < 0 ? -uz : 0);
              diag += coeff;
              rhs += coeff * concentration[nid];
            }
          }

          const prev = concentration[id];
          const target = diag > 1e-12 ? rhs / diag : prev;
          const updated = Math.max(0, Math.min(inletValue, prev + omega * (target - prev)));
          const delta = Math.abs(updated - prev);
          if (delta > maxDelta) maxDelta = delta;
          concentration[id] = updated;
        }
      }
    }
    applyOutletBoundary();
    if (options.onIteration && (iteration % 16 === 15 || iteration === steps - 1 || (iterations >= minSweeps && maxDelta < 1e-4))) {
      options.onIteration(iterations, steps);
    }
    if (iterations >= minSweeps && maxDelta < 1e-4) break;
  }

  applyOutletBoundary();
  let total = 0; let countFluid = 0; let porousTotal = 0; let porousCount = 0;
  for (let id = 0; id < count; id++) {
    if (grid.solid[id]) continue;
    total += concentration[id];
    countFluid++;
    if (grid.porous[id]) { porousTotal += concentration[id]; porousCount++; }
  }
  return {
    concentration,
    iterations,
    mean: countFluid ? total / countFluid : 0,
    porousMean: porousCount ? porousTotal / porousCount : 0,
  };
}

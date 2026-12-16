import { simulate, type Config, type WorkerPhaseKey } from './model';
import { generateArrangement } from './arrangement';
import type { ArrangementObject } from './arrangement';
import { applyVoxelDensification } from './physics/couple';
import { densifyVoxels } from './physics/densification';
import { applyThermalBuoyancy, solveElectromagneticField } from './physics/electromagnetic';
import { boundaryPorts, LatticeBoltzmannFlow } from './physics/lbm';
import { solveThermalField } from './physics/thermal';
import { createSensorReadings } from './physics/sensors';
import { normalizeVelocityForTransport, precursorInletValue, solveSpeciesTransport, workerTransportScaling } from './physics/transport';
import { boundaryForRoute, voxelizeFurnace } from './physics/voxelize';

type ProgressEmitter = (step: number, phaseKey: WorkerPhaseKey) => void;

class PortBlockedError extends Error {
  readonly port: 'inlet' | 'outlet';
  constructor(port: 'inlet' | 'outlet') {
    super(`portBlocked:${port}`);
    this.port = port;
  }
}

// Quasi-steady multiphysics sequence from the literature architecture:
// reactor flow -> precursor advection/diffusion/reaction -> slow densification integration.
function solveMultiphysics(config: Config, arrangement: ArrangementObject[] | undefined, emitProgress: ProgressEmitter) {
  emitProgress(4, 'voxelize');
  const objects = arrangement ?? generateArrangement(config);
  const grid = voxelizeFurnace(config, 24, 36, 24, objects);
  const boundary = boundaryForRoute(config.route, config);
  const ports = boundaryPorts(grid, boundary);
  for (const key of ['inlet', 'outlet'] as const) {
    if (!ports[key].length) throw new PortBlockedError(key);
  }
  const electromagnetic = solveElectromagneticField(config, grid, objects);
  emitProgress(8, 'thermalEm');
  const thermal = solveThermalField(
    config,
    grid,
    420,
    objects,
    electromagnetic.power,
    (iteration, total) => emitProgress(8 + (iteration / total) * 22, 'thermalEm'),
  );
  const solver = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous, grid.solidFraction);
  emitProgress(32, 'flow');
  for (let i = 0; i < 360; i++) {
    solver.step();
    solver.applyBoundary(boundary, ports);
    if (i % 24 === 23 || i === 359) emitProgress(32 + ((i + 1) / 360) * 18, 'flow');
  }
  applyThermalBuoyancy(config, grid, solver.velocity, thermal.temperature);
  solver.applyBoundary(boundary, ports);
  const flow = solver.result(boundary, ports);
  const transportParams = workerTransportScaling(config);
  const transportVelocity = normalizeVelocityForTransport(
    { ...grid, velocity: flow.velocity },
    transportParams.targetMeanSpeed,
  );
  emitProgress(52, 'transport');
  const transport = solveSpeciesTransport({ ...grid, velocity: transportVelocity }, boundary, {
    steps: 260,
    diffusivity: transportParams.diffusivity,
    reaction: transportParams.reaction,
    inletValue: precursorInletValue(config),
    onIteration: (iteration, total) => emitProgress(52 + (iteration / total) * 18, 'transport'),
  });
  emitProgress(72, 'densify');
  const voxel = densifyVoxels(
    config,
    grid,
    transport.concentration,
    thermal.temperature,
    (iteration, total) => emitProgress(72 + (iteration / total) * 24, 'densify'),
  );
  const sensors = createSensorReadings(config, grid, flow.velocity, transport.concentration, thermal.temperature);
  emitProgress(97, 'assemble');
  return { grid, flow, voxel, thermal, electromagnetic, sensors };
}

self.onmessage = (event: MessageEvent<{ id: number; config: Config; arrangement?: ArrangementObject[] }>) => {
  const startedAt = performance.now();
  try {
    const config = event.data.config;
    const result = simulate(config);
    const emitProgress: ProgressEmitter = (step, phaseKey) => {
      const bounded = Math.max(1, Math.min(99, step));
      const frame = result.frames[Math.min(
        result.frames.length - 1,
        Math.floor((bounded / 100) * Math.max(result.frames.length - 1, 0)),
      )];
      self.postMessage({
        id: event.data.id,
        progress: {
          step: Math.round(bounded),
          totalSteps: 100,
          timeHours: frame?.time ?? config.hours * bounded / 100,
          meanDensity: frame?.mean ?? config.initialDensity,
          uniformity: frame?.uniformity ?? 100,
          crustingRatio: result.diagnostics?.crustingRatio ?? 0,
          pressureDropPa: frame?.diagnostics?.pressureDropPa ?? 0,
          feltMeanTempC: frame?.diagnostics?.feltMeanTempC ?? config.temperature,
          phaseKey,
        },
      });
    };
    const multiphysics = solveMultiphysics(config, event.data.arrangement, emitProgress);
    applyVoxelDensification(result, result.config, multiphysics.grid, multiphysics.voxel, event.data.arrangement);
    result.flow = { nx: multiphysics.grid.nx, ny: multiphysics.grid.ny, nz: multiphysics.grid.nz,
      velocity: Array.from(multiphysics.flow.velocity), iterations: multiphysics.flow.iterations,
      massImbalance: multiphysics.flow.massImbalance };
    result.voxel = { nx: multiphysics.grid.nx, ny: multiphysics.grid.ny, nz: multiphysics.grid.nz,
      dx: multiphysics.grid.dx, dy: multiphysics.grid.dy, dz: multiphysics.grid.dz,
      densityFrames: multiphysics.voxel.densityFrames, concentration: multiphysics.voxel.concentration,
      temperature: multiphysics.thermal.temperature, magnetic: multiphysics.electromagnetic.magnetic,
      maxMagnetic: multiphysics.electromagnetic.maxMagnetic };
    result.sensors = multiphysics.sensors;
    result.elapsedMs = performance.now() - startedAt;
    emitProgress(100, 'done');
    self.postMessage({ id: event.data.id, result });
  } catch (error) {
    if (error instanceof PortBlockedError) {
      self.postMessage({ id: event.data.id, errorCode: 'portBlocked', port: error.port });
    } else if (error instanceof Error && error.message) {
      self.postMessage({ id: event.data.id, error: error.message });
    } else {
      self.postMessage({ id: event.data.id, errorCode: 'failed' });
    }
  }
};

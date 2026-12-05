import { simulate, type Config } from './model';
import { generateArrangement } from './arrangement';
import type { ArrangementObject } from './arrangement';
import { applyVoxelDensification } from './physics/couple';
import { densifyVoxels } from './physics/densification';
import { applyThermalBuoyancy, solveElectromagneticField } from './physics/electromagnetic';
import { LatticeBoltzmannFlow } from './physics/lbm';
import { solveThermalField } from './physics/thermal';
import { createSensorReadings } from './physics/sensors';
import { normalizeVelocityForTransport, precursorInletValue, solveSpeciesTransport } from './physics/transport';
import { boundaryForRoute, voxelizeFurnace } from './physics/voxelize';

// Quasi-steady multiphysics sequence from the literature architecture:
// reactor flow -> precursor advection/diffusion/reaction -> slow densification integration.
function solveMultiphysics(config: Config, arrangement?: ArrangementObject[]) {
  const objects = arrangement ?? generateArrangement(config);
  const grid = voxelizeFurnace(config, 24, 36, 24, objects);
  const boundary = boundaryForRoute(config.route, config);
  const electromagnetic = solveElectromagneticField(config, grid, objects);
  const thermal = solveThermalField(config, grid, 420, objects, electromagnetic.power);
  const solver = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous, grid.solidFraction);
  for (let i = 0; i < 360; i++) {
    solver.step();
    solver.applyBoundary(boundary);
  }
  const flow = solver.result(boundary);
  applyThermalBuoyancy(config, grid, flow.velocity, thermal.temperature);
  const transportVelocity = normalizeVelocityForTransport({ ...grid, velocity: flow.velocity });
  const transport = solveSpeciesTransport({ ...grid, velocity: transportVelocity }, boundary, {
    steps: 760,
    reaction: 0.012,
    inletValue: precursorInletValue(config),
  });
  const voxel = densifyVoxels(config, grid, transport.concentration, thermal.temperature);
  const sensors = createSensorReadings(config, grid, flow.velocity, transport.concentration, thermal.temperature);
  return { grid, flow, voxel, thermal, electromagnetic, sensors };
}

self.onmessage = (event: MessageEvent<{ id: number; config: Config; arrangement?: ArrangementObject[] }>) => {
  try {
    const config = event.data.config;
    const result = simulate(config);
    const multiphysics = solveMultiphysics(config, event.data.arrangement);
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
    self.postMessage({ id: event.data.id, result });
  } catch (error) {
    self.postMessage({ id: event.data.id, error: error instanceof Error ? error.message : '计算失败' });
  }
};

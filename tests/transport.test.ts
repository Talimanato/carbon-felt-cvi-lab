import test from 'node:test';
import assert from 'node:assert/strict';
import { LatticeBoltzmannFlow, type FlowBoundary } from '../src/physics/lbm.ts';
import { normalizeVelocityForTransport, precursorInletValue, solveSpeciesTransport } from '../src/physics/transport.ts';
import { boundaryForRoute, voxelizeFurnace } from '../src/physics/voxelize.ts';
import { DEFAULT } from '../src/model.ts';

function flowField(steps = 80) {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const boundary = boundaryForRoute('bottom');
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous);
  for (let i = 0; i < steps; i++) { flow.step(); flow.applyBoundary(boundary); }
  const result = flow.result(boundary);
  const velocity = normalizeVelocityForTransport({ ...grid, velocity: result.velocity });
  return { grid, boundary, velocity };
}

test('species transport reaches porous felt from the inlet', () => {
  const { grid, boundary, velocity } = flowField();
  const result = solveSpeciesTransport({ ...grid, velocity }, boundary, { steps: 800, reaction: 0.01 });
  assert.ok(result.mean > 0.05);
  assert.ok(result.porousMean > 0.01);
  assert.ok(result.porousMean < result.mean);
});

test('stronger porous reaction lowers concentration inside the felt', () => {
  const { grid, boundary, velocity } = flowField();
  const weak = solveSpeciesTransport({ ...grid, velocity }, boundary, { steps: 120, reaction: 0.002 });
  const strong = solveSpeciesTransport({ ...grid, velocity }, boundary, { steps: 120, reaction: 0.05 });
  assert.ok(strong.porousMean < weak.porousMean);
});

test('inert solid voxels carry no species concentration', () => {
  const { grid, boundary, velocity } = flowField(30);
  const result = solveSpeciesTransport({ ...grid, velocity }, boundary as FlowBoundary, { steps: 40 });
  for (let id = 0; id < grid.solid.length; id++) if (grid.solid[id]) assert.equal(result.concentration[id], 0);
});

test('zero-precursor atmospheres produce a zero species field', () => {
  const grid = voxelizeFurnace(DEFAULT, 12, 18, 12);
  const empty = { ...grid, velocity: new Float32Array(grid.solid.length * 3) };
  const result = solveSpeciesTransport(empty, boundaryForRoute(DEFAULT.route), {
    steps: 40,
    inletValue: precursorInletValue({ ...DEFAULT, gas: 'argon' }),
  });
  assert.equal(result.mean, 0);
  assert.equal(result.porousMean, 0);
});

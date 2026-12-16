import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import { setLocale } from '../src/i18n.ts';
import { boundaryCoordinates, boundaryPorts, LatticeBoltzmannFlow, type FlowBoundary } from '../src/physics/lbm.ts';
import { createSensorReadings } from '../src/physics/sensors.ts';
import { normalizeVelocityForTransport, precursorInletValue, solveSpeciesTransport, workerTransportScaling } from '../src/physics/transport.ts';
import { boundaryForRoute, voxelizeFurnace } from '../src/physics/voxelize.ts';
import { DEFAULT, portGeometry, sensorPositions, validateConfig } from '../src/model.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));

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

test('end-face inlet and outlet use independent circular openings on opposite planes', () => {
  const config = validateConfig({ ...DEFAULT, route: 'top', inletX: 290, inletOpeningMm: 100,
    outletZ: -75, outletOpeningMm: 40 });
  const grid = voxelizeFurnace(config, 30, 30, 30, []);
  const boundary = boundaryForRoute(config.route, config);
  const inlet = boundaryCoordinates(grid, boundary, true);
  const outlet = boundaryCoordinates(grid, boundary, false);
  assert.equal(portGeometry(config, 'inlet').x, 200);
  assert.ok(inlet.length > outlet.length && outlet.length > 0);
  assert.ok(inlet.every(([x, y, z]) => y === 29 && Math.hypot(x * 20 + 10 - 500, z * 20 + 10 - 300) <= 100));
  assert.ok(outlet.every(([x, y, z]) => y === 0 && Math.hypot(x * 20 + 10 - 300, z * 20 + 10 - 225) <= 40));
});

test('side ports use a rectangular projected window at the cylinder wall', () => {
  const config = validateConfig({ ...DEFAULT, route: 'side', inletY: 440, inletZ: 290, inletOpeningMm: 80 });
  const grid = voxelizeFurnace(config, 30, 45, 30, []);
  const points = boundaryCoordinates(grid, boundaryForRoute(config.route, config), true);
  assert.equal(portGeometry(config, 'inlet').y, 370);
  assert.equal(portGeometry(config, 'inlet').z, 220);
  assert.equal(points.length, 64);
  for (const [x, y, z] of points) {
    assert.ok(y >= 37 && z >= 22);
    const offset = (z * grid.ny + y) * grid.nx;
    assert.ok(grid.solid.slice(offset, offset + x).every(Boolean));
    assert.equal(grid.solid[offset + x], 0);
  }
});

test('unequal offline ports carry the same nonzero mass flux in the flow direction', () => {
  const config = validateConfig({ ...DEFAULT, route: 'top', inletOpeningMm: 100, outletOpeningMm: 40 });
  const grid = voxelizeFurnace(config, 24, 36, 24, []);
  const boundary = boundaryForRoute(config.route, config);
  const ports = boundaryPorts(grid, boundary);
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous, grid.solidFraction);
  for (let i = 0; i < 10; i++) {
    flow.step();
    flow.applyBoundary(boundary, ports);
  }
  const { velocity, density, massImbalance } = flow.result(boundary, ports);
  const flux = (points: typeof ports.inlet) => points.reduce((sum, [x, y, z]) => {
    const cell = flow.cellIndex(x, y, z);
    return sum + velocity[cell * 3 + 1] * density[cell];
  }, 0);
  assert.ok(ports.inlet.length > ports.outlet.length && ports.outlet.length > 0);
  assert.ok(flux(ports.inlet) < 0 && flux(ports.outlet) < 0);
  assert.ok(massImbalance < 1e-6);
});

test('fully occupied offline wall cells seal the side inlet for both flow and species', () => {
  const config = validateConfig({ ...DEFAULT, route: 'side', inletOpeningMm: 60, inletY: 120 });
  const boundary = boundaryForRoute(config.route, config);
  const open = voxelizeFurnace(config, 30, 45, 30, []);
  const grid = voxelizeFurnace(config, 30, 45, 30, [{
    id: 'side-baffle', kind: 'baffle', shape: 'box', role: 'solid', material: 'graphite',
    x: -280, y: 120, z: 0, rotationY: 0, width: 42, height: 160, depth: 150,
  }]);
  assert.ok(boundaryCoordinates(open, boundary, true).length > 0);
  assert.deepEqual(boundaryCoordinates(grid, boundary, true), []);
  assert.deepEqual(boundaryCoordinates(grid, boundary, false), boundaryCoordinates(open, boundary, false));
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous, grid.solidFraction);
  flow.applyBoundary(boundary);
  assert.ok(flow.velocity.every(value => value === 0));
  const species = solveSpeciesTransport({ ...grid, velocity: flow.velocity }, boundary, { steps: 2 });
  assert.equal(species.mean, 0);
});

test('named points round-trip and sample their edited voxel offline', () => {
  const point = { label: '芯部', x: -70, y: 40, z: 25 };
  const source = { ...DEFAULT, sensorLayout: 'points', sensorPoints: [point] };
  const config = validateConfig(JSON.parse(JSON.stringify(source)));
  const grid = voxelizeFurnace(config, 12, 18, 12, []);
  const cells = grid.solid.length;
  const temperature = Float32Array.from({ length: cells }, (_, i) => i);
  const [reading] = createSensorReadings(config, grid, new Float32Array(cells * 3), new Float32Array(cells), temperature);
  assert.deepEqual(sensorPositions(config), [point]);
  assert.equal(reading.label, point.label);
  assert.equal(reading.truth, (6 * 18 + 9) * 12 + 4);
  assert.throws(() => validateConfig({ ...source, sensorPoints: [point, { ...point, label: ' 芯部 ' }] }), /名称须唯一/);
  assert.throws(() => validateConfig({ ...source, sensorPoints: [{ ...point, x: 300 }] }), /超出炉膛/);
});

test('workerTransportScaling responds to flow, temperature, and inert atmosphere', () => {
  const base = workerTransportScaling(DEFAULT);
  const highFlow = workerTransportScaling({ ...DEFAULT, flow: DEFAULT.flow * 2 });
  const hot = workerTransportScaling({ ...DEFAULT, temperature: DEFAULT.temperature + 80 });
  const inert = workerTransportScaling({ ...DEFAULT, gas: 'argon' });
  assert.ok(highFlow.targetMeanSpeed > base.targetMeanSpeed);
  assert.ok(hot.reaction > base.reaction);
  assert.equal(inert.reaction, 0);
});

test('steady-state transport on default 5-layer channel reaches upper porous layers', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const boundary = boundaryForRoute(DEFAULT.route, DEFAULT);
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous, grid.solidFraction);
  for (let i = 0; i < 100; i++) {
    flow.step();
    flow.applyBoundary(boundary);
  }
  const params = workerTransportScaling(DEFAULT);
  const velocity = normalizeVelocityForTransport({ ...grid, velocity: flow.result(boundary).velocity }, params.targetMeanSpeed);
  const transport = solveSpeciesTransport({ ...grid, velocity }, boundary, {
    steps: 260,
    diffusivity: params.diffusivity,
    reaction: params.reaction,
    inletValue: precursorInletValue(DEFAULT),
  });
  let upperSum = 0;
  let upperCount = 0;
  for (let z = 0; z < grid.nz; z++) {
    for (let y = Math.floor(grid.ny * 0.6); y < grid.ny; y++) {
      for (let x = 0; x < grid.nx; x++) {
        const id = (z * grid.ny + y) * grid.nx + x;
        if (!grid.solid[id] && grid.porous[id]) {
          upperSum += transport.concentration[id];
          upperCount++;
        }
      }
    }
  }
  assert.ok(upperCount > 0);
  assert.ok(upperSum / upperCount > 0.15, `expected upper porous concentration > 0.15, got ${upperSum / upperCount}`);
});

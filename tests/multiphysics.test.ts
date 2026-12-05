import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT } from '../src/model.ts';
import { generateArrangement } from '../src/arrangement.ts';
import { densifyVoxels } from '../src/physics/densification.ts';
import { applyThermalBuoyancy, solveElectromagneticField } from '../src/physics/electromagnetic.ts';
import { createSensorReadings } from '../src/physics/sensors.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';

test('humidity inhibits deposition without changing precursor supply', () => {
  const grid = voxelizeFurnace(DEFAULT, 10, 12, 10);
  const concentration = new Float32Array(grid.porous.length).fill(0.5);
  const dry = densifyVoxels({ ...DEFAULT, humidityPpm: 0, flow: 20, fraction: 100 }, grid, concentration);
  const wet = densifyVoxels({ ...DEFAULT, humidityPpm: 1000, flow: 20, fraction: 100 }, grid, concentration);
  assert.ok(wet.gain.at(-1)! < dry.gain.at(-1)!);
  assert.equal(wet.suppliedCarbon.at(-1), dry.suppliedCarbon.at(-1));
});

test('induction and E-CVI modes produce distinct electromagnetic power patterns', () => {
  const objects = generateArrangement(DEFAULT);
  const grid = voxelizeFurnace(DEFAULT, 10, 12, 10, objects);
  const resistance = solveElectromagneticField({ ...DEFAULT, heatingMode: 'resistance' }, grid, objects);
  const induction = solveElectromagneticField({ ...DEFAULT, heatingMode: 'induction' }, grid, objects);
  const ecvi = solveElectromagneticField({ ...DEFAULT, heatingMode: 'ecvi' }, grid, objects);
  assert.ok(induction.maxMagnetic > 0);
  assert.ok(induction.maxPower > 0);
  assert.ok(ecvi.maxPower > 0);
  assert.equal(resistance.maxPower, 0);
});

test('thermal buoyancy changes vertical velocity only when gravity is active', () => {
  const grid = voxelizeFurnace(DEFAULT, 8, 10, 8);
  const velocity = new Float32Array(grid.porous.length * 3).fill(0.01);
  const temperature = new Float32Array(grid.porous.length).fill(1000);
  temperature[grid.solid.findIndex(value => !value)] = 1060;
  const still = new Float32Array(velocity);
  applyThermalBuoyancy({ ...DEFAULT, gravity: 0 }, grid, velocity, temperature);
  assert.deepEqual([...velocity], [...still]);
  applyThermalBuoyancy({ ...DEFAULT, gravity: 9.81 }, grid, velocity, temperature);
  assert.notDeepEqual([...velocity], [...still]);
});

test('sensor layout changes sample count and accuracy scales uncertainty', () => {
  const grid = voxelizeFurnace(DEFAULT, 8, 10, 8);
  const velocity = new Float32Array(grid.porous.length * 3);
  const concentration = new Float32Array(grid.porous.length).fill(0.3);
  const temperature = new Float32Array(grid.porous.length).fill(1000);
  const wall = createSensorReadings({ ...DEFAULT, sensorLayout: 'wall', sensorAccuracy: 2 }, grid, velocity, concentration, temperature);
  const distributed = createSensorReadings({ ...DEFAULT, sensorLayout: 'distributed', sensorAccuracy: 2 }, grid, velocity, concentration, temperature);
  const coarse = createSensorReadings({ ...DEFAULT, sensorLayout: 'wall', sensorAccuracy: 4 }, grid, velocity, concentration, temperature);
  assert.equal(wall.length, 9);
  assert.equal(distributed.length, 18);
  assert.ok(coarse[0].uncertainty > wall[0].uncertainty);
});

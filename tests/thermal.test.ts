import test from 'node:test';
import assert from 'node:assert/strict';
import { solveThermalField } from '../src/physics/thermal.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';
import { DEFAULT } from '../src/model.ts';
import { densifyVoxels } from '../src/physics/densification.ts';

test('thermal field is hottest at heaters and cooler at the furnace wall', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const result = solveThermalField(DEFAULT, grid, 260);
  assert.ok(result.max > result.mean);
  assert.ok(result.mean > result.min);
  assert.ok(result.max <= DEFAULT.temperature + 1e-4);
  assert.ok(result.min >= DEFAULT.temperature - 46);
});


test('thin heaters remain represented on coarse large-furnace grids', () => {
  const config = { ...DEFAULT, diameter: 1200, height: 1400 };
  const grid = voxelizeFurnace(config, 18, 28, 18);
  const result = solveThermalField(config, grid, 80);
  assert.equal(result.max, config.temperature);
});

test('local temperature field changes the spatial densification rate', () => {
  const grid = voxelizeFurnace({ ...DEFAULT, hours: 10, flow: 20 }, 14, 20, 14);
  const concentration = new Float32Array(grid.solid.length).fill(0.8);
  const temperature = new Float32Array(grid.solid.length);
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    temperature[(z * grid.ny + y) * grid.nx + x] = DEFAULT.temperature + (y < grid.ny / 2 ? 0 : -120);
  }
  const result = densifyVoxels({ ...DEFAULT, hours: 10, flow: 20 }, grid, concentration, temperature);
  const final = result.densityFrames.at(-1)!;
  let hot = 0, hotCount = 0, cold = 0, coldCount = 0;
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = (z * grid.ny + y) * grid.nx + x;
    if (!grid.porous[id]) continue;
    if (y < grid.ny / 2) { hot += final[id]; hotCount++; } else { cold += final[id]; coldCount++; }
  }
  assert.ok(hotCount > 0 && coldCount > 0);
  assert.ok(hot / hotCount > cold / coldCount);
});

test('coarse heater compensation does not pin carbon felt directly to tube temperature', () => {
  const config = { ...DEFAULT, loadingDiameter: 95 };
  const grid = voxelizeFurnace(config, 18, 28, 18);
  const result = solveThermalField(config, grid, 30);
  for (let id = 0; id < grid.porous.length; id++) {
    if (grid.porous[id]) assert.ok(result.temperature[id] < config.temperature - 1e-3);
  }
});

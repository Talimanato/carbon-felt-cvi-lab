import test from 'node:test';
import assert from 'node:assert/strict';
import { densifyVoxels } from '../src/physics/densification.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';
import { DEFAULT } from '../src/model.ts';

function fixture(config = DEFAULT) {
  const grid = voxelizeFurnace(config, 18, 28, 18);
  const concentration = new Float32Array(grid.solid.length);
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = (z * grid.ny + y) * grid.nx + x;
    concentration[id] = grid.solid[id] ? 0 : 0.35 + 0.65 * (1 - y / (grid.ny - 1));
  }
  return { grid, concentration };
}

test('voxel densification has 61 frames and conserves supplied carbon', () => {
  const { grid, concentration } = fixture();
  const result = densifyVoxels(DEFAULT, grid, concentration);
  assert.equal(result.densityFrames.length, 61);
  assert.equal(result.times.at(-1), DEFAULT.hours);
  assert.ok(result.gain.at(-1)! > 0);
  assert.ok(result.gain.at(-1)! <= result.suppliedCarbon.at(-1)! + 0.01);
  assert.ok(result.mean.at(-1)! > result.mean[0]);
  assert.ok(result.porosity.at(-1)! < result.porosity[0]);
});

test('voxel densification preserves initial density for inert gas or zero dwell', () => {
  for (const config of [{ ...DEFAULT, gas: 'argon' as const }, { ...DEFAULT, hours: 0 }]) {
    const { grid, concentration } = fixture(config);
    const result = densifyVoxels(config, grid, concentration);
    assert.equal(result.gain.at(-1), 0);
    assert.ok(Math.abs(result.mean.at(-1)! - config.initialDensity) < 1e-5);
  }
});

test('bottom-weighted concentration produces bottom-weighted densification', () => {
  const { grid, concentration } = fixture();
  const result = densifyVoxels(DEFAULT, grid, concentration);
  const final = result.densityFrames.at(-1)!;
  let bottom = 0; let bottomVolume = 0; let top = 0; let topVolume = 0;
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = (z * grid.ny + y) * grid.nx + x;
    const volume = grid.porous[id] / 255 * result.voxelVolume;
    if (!volume) continue;
    if (y < grid.ny * 0.45) { bottom += final[id] * volume; bottomVolume += volume; }
    if (y > grid.ny * 0.55) { top += final[id] * volume; topVolume += volume; }
  }
  assert.ok(bottomVolume > 0 && topVolume > 0);
  assert.ok(bottom / bottomVolume > top / topVolume);
});

test('smaller fiber radius increases offline surface densification', () => {
  const coarseCfg = { ...DEFAULT, fiberRadiusUm: 9, hours: 30, kineticScale: 0.1 };
  const fineCfg = { ...DEFAULT, fiberRadiusUm: 3, hours: 30, kineticScale: 0.1 };
  const coarseFixture = fixture(coarseCfg);
  const fineFixture = fixture(fineCfg);
  const coarse = densifyVoxels(coarseCfg, coarseFixture.grid, coarseFixture.concentration);
  const fine = densifyVoxels(fineCfg, fineFixture.grid, fineFixture.concentration);
  assert.ok(fine.gain.at(-1)! > coarse.gain.at(-1)!);
});



test('pyrocarbon density controls offline pore filling', () => {
  const denseCfg = { ...DEFAULT, hours: 30, kineticScale: 0.1, pyrocarbonDensity: 2.1 };
  const lightCfg = { ...DEFAULT, hours: 30, kineticScale: 0.1, pyrocarbonDensity: 1.7 };
  const denseFixture = fixture(denseCfg);
  const lightFixture = fixture(lightCfg);
  const dense = densifyVoxels(denseCfg, denseFixture.grid, denseFixture.concentration);
  const light = densifyVoxels(lightCfg, lightFixture.grid, lightFixture.concentration);
  assert.ok(light.porosity.at(-1)! < dense.porosity.at(-1)!);
});

test('offline densification retains closed residual porosity', () => {
  const config = { ...DEFAULT, kineticScale: 50, hours: 100 };
  const { grid, concentration } = fixture(config);
  const result = densifyVoxels(config, grid, concentration);
  const finalPorosity = result.porosity[result.porosity.length - 1];
  assert.ok(finalPorosity >= 5.9, `expected residual closed porosity, got ${finalPorosity}`);
});

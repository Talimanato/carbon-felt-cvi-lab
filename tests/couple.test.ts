import test from 'node:test';
import assert from 'node:assert/strict';
import { applyVoxelDensification, voxelIndexAt } from '../src/physics/couple.ts';
import { densifyVoxels } from '../src/physics/densification.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';
import { DEFAULT, simulate } from '../src/model.ts';

test('voxel coupling replaces legacy frame scalars and cell distributions', () => {
  const config = DEFAULT;
  const grid = voxelizeFurnace(config, 18, 28, 18);
  const concentration = new Float32Array(grid.solid.length).fill(0.8);
  const voxel = densifyVoxels(config, grid, concentration);
  const result = applyVoxelDensification(simulate(config), config, grid, voxel);
  const final = result.frames.at(-1)!;
  assert.equal(final.mean, voxel.mean.at(-1));
  assert.equal(final.gain, voxel.gain.at(-1));
  assert.equal(final.suppliedCarbon, voxel.suppliedCarbon.at(-1));
  const layerMass = final.layerStats!.reduce((sum, layer) => sum + layer.mass, 0);
  assert.ok(Math.abs(layerMass - final.gain) < 0.01);
  const firstVoxel = voxelIndexAt(config, grid, result.cells[0].x, result.cells[0].y, result.cells[0].z);
  assert.equal(final.densities[0], voxel.densityFrames.at(-1)![firstVoxel]);
  assert.ok(final.concentrations[0] > 0);
});

test('voxel index maps centered coordinates into grid bounds', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const center = voxelIndexAt(DEFAULT, grid, 0, 0, 0);
  assert.ok(center >= 0 && center < grid.solid.length);
  const edge = voxelIndexAt(DEFAULT, grid, DEFAULT.diameter, DEFAULT.height, DEFAULT.diameter);
  assert.ok(edge >= 0 && edge < grid.solid.length);
});

test('coarse vertical voxels split deposited mass across overlapping felt layers', () => {
  const config = { ...DEFAULT, layers: 2, thickness: 10, gap: 8, hours: 6 };
  const grid = voxelizeFurnace(config, 12, 8, 12);
  const concentration = new Float32Array(grid.solid.length).fill(0.8);
  const voxel = densifyVoxels(config, grid, concentration);
  const result = applyVoxelDensification(simulate(config), config, grid, voxel);
  const stats = result.frames.at(-1)!.layerStats!;
  assert.equal(stats.length, 2);
  assert.ok(stats[0].mass > 0);
  assert.ok(stats[1].mass > 0);
  assert.ok(Math.abs(stats.reduce((sum, layer) => sum + layer.mass, 0) - result.frames.at(-1)!.gain) < 0.01);
});

test('object ownership keeps spatially separate thick and thin felt masses in their own layers', () => {
  const config = { ...DEFAULT, layout: 'rack' as const, layers: 2, hours: 1, flow: 20 };
  const objects = [
    { id: 'bottom', kind: 'felt' as const, shape: 'box' as const, role: 'porous' as const, x: -100, y: -100, z: 0,
      rotationY: 0, width: 80, depth: 80, thickness: 60, material: 'carbon-felt' as const },
    { id: 'upper', kind: 'felt' as const, shape: 'box' as const, role: 'porous' as const, x: 100, y: 0, z: 0,
      rotationY: 0, width: 80, depth: 80, thickness: 20, material: 'carbon-felt' as const },
  ];
  const grid = voxelizeFurnace(config, 12, 12, 12, objects);
  const concentration = new Float32Array(grid.solid.length).fill(0.8);
  const voxel = densifyVoxels(config, grid, concentration);
  const result = applyVoxelDensification(simulate(config), config, grid, voxel, objects);
  const stats = result.frames.at(-1)!.layerStats!;
  assert.equal(stats.length, 2);
  assert.ok(stats[0].volume > 0 && stats[1].volume > 0);
  const bottomRate = stats[0].mass / stats[0].volume;
  const upperRate = stats[1].mass / stats[1].volume;
  assert.ok(Math.abs(bottomRate - upperRate) < 0.01);
});

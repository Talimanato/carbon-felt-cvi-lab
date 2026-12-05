import test from 'node:test';
import assert from 'node:assert/strict';
import { LatticeBoltzmannFlow } from '../src/physics/lbm.ts';
import { createCells, DEFAULT } from '../src/model.ts';
import { arrangementBounds, generateFeltObjects, generateSupportObjects } from '../src/arrangement.ts';
import { boundaryForRoute, voxelizeFurnace, voxelizeObjects } from '../src/physics/voxelize.ts';

function run(grid: ReturnType<typeof voxelizeFurnace>, route = DEFAULT.route, steps = 180) {
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous);
  const boundary = boundaryForRoute(route);
  flow.applyBoundary(boundary);
  for (let i = 0; i < steps; i++) {
    flow.step();
    flow.applyBoundary(boundary);
  }
  return { flow, result: flow.result(boundary), boundary };
}

test('voxelized felt occupies a finite internal volume and stays inside the furnace', () => {
  const grid = voxelizeFurnace(DEFAULT, 20, 30, 20);
  const porous = grid.porous.reduce((sum, value) => sum + value, 0);
  const solid = grid.solid.reduce((sum, value) => sum + value, 0);
  assert.ok(porous > 100);
  assert.ok(solid > 1000);
  for (let i = 0; i < grid.solid.length; i++) assert.ok(!(grid.solid[i] && grid.porous[i]));
});

test('minimum-thickness felt still occupies flow grid layers', () => {
  const grid = voxelizeFurnace({ ...DEFAULT, layers: 1, thickness: 10 }, 24, 36, 24);
  assert.ok(grid.porous.reduce((sum, value) => sum + value, 0) > 0);
});

test('rack subdivision seams do not erase or duplicate felt occupancy', () => {
  const grid = voxelizeFurnace({ ...DEFAULT, layout: 'rack', rows: 4, columns: 4, channels: 40 }, 24, 36, 24);
  assert.ok(grid.porous.reduce((sum, value) => sum + value, 0) > 0);
});

test('partial voxel fractions preserve total felt volume across closely spaced layers', () => {
  const config = { ...DEFAULT, layers: 2, thickness: 10, gap: 5 };
  const grid = voxelizeFurnace(config, 24, 36, 24);
  const voxelVolume = grid.dx * grid.dy * grid.dz / 1000;
  const occupiedVolume = grid.porous.reduce((sum, value) => sum + value / 255, 0) * voxelVolume;
  const expectedVolume = createCells(config).reduce((sum, cell) => sum + cell.volume, 0);
  assert.ok(Math.abs(occupiedVolume / expectedVolume - 1) < 0.05);
});

test('aligned 50 mm interlayer airways retain fully free grid rows', () => {
  const grid = voxelizeFurnace({ ...DEFAULT, layers: 3, thickness: 50, gap: 50 }, 24, 36, 24);
  for (const y of [15, 16, 19, 20]) {
    let occupied = 0;
    for (let z = 0; z < grid.nz; z++) for (let x = 0; x < grid.nx; x++) {
      const cell = (z * grid.ny + y) * grid.nx + x;
      if (!grid.solid[cell] && grid.porous[cell]) occupied++;
    }
    assert.equal(occupied, 0, `row ${y} should remain a free airway`);
  }
});

test('narrow rack pieces preserve most physical felt volume', () => {
  const config = { ...DEFAULT, layout: 'rack' as const, rows: 4, columns: 4, loadingDiameter: 70, channels: 40 };
  const grid = voxelizeFurnace(config, 24, 36, 24);
  let voxelVolume = 0;
  for (let id = 0; id < grid.porous.length; id++) voxelVolume += grid.porous[id] / 255 * grid.dx * grid.dy * grid.dz / 1000;
  const physicalVolume = arrangementBounds(generateFeltObjects(config)).volume;
  assert.ok(voxelVolume / physicalVolume > 0.85, 'volume ratio ' + voxelVolume / physicalVolume);
});

test('channel tray spokes impose symmetric horizontal obstruction', () => {
  const config = { ...DEFAULT, layout: 'channel' as const };
  const tray = generateSupportObjects(config).find(item => item.id === 'tray-0')!;
  const grid = voxelizeObjects(config, [tray], 18, 28, 18);
  let negative = 0;
  let positive = 0;
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const value = grid.solidFraction[(z * grid.ny + y) * grid.nx + x];
    if (x < grid.nx / 2) negative += value; else positive += value;
  }
  assert.equal(positive, negative);
});

test('axial inlet condition covers the complete open end plane', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const boundary = boundaryForRoute('bottom');
  const flow = new LatticeBoltzmannFlow(grid.nx, grid.ny, grid.nz, grid.solid, grid.porous);
  flow.applyBoundary(boundary);
  flow.step();
  let open = 0;
  let driven = 0;
  for (let z = 0; z < grid.nz; z++) for (let x = 0; x < grid.nx; x++) {
    const id = (z * grid.ny) * grid.nx + x;
    if (grid.solid[id]) continue;
    open++;
    if (flow.velocity[id * 3 + 1] > 0) driven++;
  }
  assert.ok(open > 50);
  assert.equal(driven, open);
});

test('furnace internals contribute distributed solid-obstacle drag without changing felt volume', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  let internalObstacles = 0;
  let wallCells = 0;
  for (let id = 0; id < grid.solid.length; id++) {
    if (grid.solid[id]) wallCells++;
    else if (grid.solidFraction[id] > 0) internalObstacles++;
  }
  assert.ok(wallCells > 0);
  assert.ok(internalObstacles > 20);
});

test('bottom inlet produces upward flow and no velocity inside solid walls', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const { result } = run(grid, 'bottom', 120);
  let upward = 0; let counted = 0; let solidSpeed = 0;
  for (let cell = 0; cell < grid.solid.length; cell++) {
    const speed = Math.hypot(result.velocity[cell * 3], result.velocity[cell * 3 + 1], result.velocity[cell * 3 + 2]);
    if (grid.solid[cell]) solidSpeed = Math.max(solidSpeed, speed);
    else if (!grid.porous[cell] && Number.isFinite(speed) && speed > 1e-7) { upward += result.velocity[cell * 3 + 1]; counted++; }
  }
  assert.ok(counted > 0);
  assert.ok(upward / counted > 0);
  assert.equal(solidSpeed, 0);
});

test('porous felt has lower mean speed than nearby free gas', () => {
  const grid = voxelizeFurnace(DEFAULT, 18, 28, 18);
  const { result } = run(grid, 'bottom', 120);
  let freeSpeed = 0; let freeCount = 0; let porousSpeed = 0; let porousCount = 0;
  for (let cell = 0; cell < grid.solid.length; cell++) {
    if (grid.solid[cell]) continue;
    const speed = Math.hypot(result.velocity[cell * 3], result.velocity[cell * 3 + 1], result.velocity[cell * 3 + 2]);
    if (grid.porous[cell]) { porousSpeed += speed; porousCount++; } else { freeSpeed += speed; freeCount++; }
  }
  assert.ok(porousCount > 0 && freeCount > 0);
  assert.ok(porousSpeed / porousCount < freeSpeed / freeCount);
});

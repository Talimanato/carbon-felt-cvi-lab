import test from 'node:test';
import assert from 'node:assert/strict';
import { arrangementBounds, generateArrangement, generateFeltObjects, generateHeaterObjects, generateSupportObjects } from '../src/arrangement.ts';
import { voxelizeObjects } from '../src/physics/voxelize.ts';
import { createCells, DEFAULT, validateConfig } from '../src/model.ts';

test('generated physical pieces preserve legacy preset felt volume', () => {
  for (const layout of ['stack', 'channel', 'annular', 'rack', 'staggered', 'single'] as const) {
    const config = { ...DEFAULT, layout };
    const objectVolume = arrangementBounds(generateFeltObjects(config)).volume;
    const legacyVolume = createCells(config).reduce((sum, cell) => sum + cell.volume, 0);
    assert.ok(Math.abs(objectVolume / legacyVolume - 1) < 1e-9, layout);
  }
});

test('support generation creates a tray under every layer and three load-bearing posts', () => {
  const felt = generateFeltObjects(DEFAULT);
  const supports = generateSupportObjects(DEFAULT, felt);
  const layers = new Set(felt.map(item => item.y)).size;
  assert.equal(supports.filter(item => item.kind === 'tray').length, layers);
  assert.equal(supports.filter(item => item.kind === 'post').length, 3);
  for (const tray of supports.filter(item => item.kind === 'tray')) {
    assert.ok(felt.some(item => item.y - DEFAULT.thickness / 2 > tray.y));
  }
});

test('full arrangement includes porous felt, supports and heater tubes', () => {
  const objects = generateArrangement(DEFAULT);
  assert.ok(objects.some(item => item.role === 'porous'));
  assert.ok(objects.some(item => item.kind === 'tray'));
  assert.ok(objects.some(item => item.role === 'heater'));
});


test('single-layer arrangements ignore disabled gap when sizing trays', () => {
  const narrow = generateSupportObjects({ ...DEFAULT, layout: 'single', gap: 5 });
  const wide = generateSupportObjects({ ...DEFAULT, layout: 'single', gap: 100 });
  assert.equal(narrow.find(item => item.id === 'tray-0')?.thickness, wide.find(item => item.id === 'tray-0')?.thickness);
});


test('heater tubes stay inside the wall-to-charge annulus across furnace sizes', () => {
  for (const diameter of [200, 600, 1400]) for (const loadingDiameter of [55, 78, 92]) {
    const config = { ...DEFAULT, diameter, loadingDiameter };
    const loadingRadius = diameter * loadingDiameter / 200;
    for (const heater of generateHeaterObjects(config)) {
      const centre = Math.hypot(heater.x, heater.z);
      assert.ok(centre - (heater.diameter ?? 0) / 2 >= loadingRadius - 1e-9);
      assert.ok(centre + (heater.diameter ?? 0) / 2 <= diameter / 2 + 1e-9);
    }
  }
});

test('a three-spoke tray without a bore has no extra spoke opposite the first', () => {
  const tray = {
    id: 'test-tray', kind: 'tray' as const, shape: 'grate-disc' as const, role: 'solid' as const,
    x: 0, y: 0, z: 0, rotationY: 0, diameter: 100, thickness: 5, spokes: 3, barWidth: 9, material: 'graphite' as const,
  };
  const grid = voxelizeObjects(DEFAULT, [tray], 40, 20, 40);
  const at = (xmm: number, zmm: number) => {
    const x = Math.floor((xmm + DEFAULT.diameter / 2) / grid.dx);
    const y = Math.floor((0 + DEFAULT.height / 2) / grid.dy);
    const z = Math.floor((zmm + DEFAULT.diameter / 2) / grid.dz);
    return grid.solidFraction[(z * grid.ny + y) * grid.nx + x];
  };
  assert.ok(at(25, 0) > 0);
  assert.equal(at(-25, 0), 0);
});

test('vertical tube layout creates a tall annular porous shell', () => {
  const config = validateConfig({
    ...DEFAULT,
    layout: 'tube',
    diameter: 1300,
    loadingDiameter: 91,
    thickness: 30,
    tubeHeight: 560,
  });
  const arrangement = generateArrangement(config);
  const felt = arrangement.find(item => item.role === 'porous');
  assert.equal(felt?.shape, 'annulus');
  assert.equal(felt?.height, 560);
  assert.equal(felt?.diameter, 1183);
  assert.equal(felt?.innerDiameter, 1123);
});

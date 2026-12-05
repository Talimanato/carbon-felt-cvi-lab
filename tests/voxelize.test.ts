import test from 'node:test';
import assert from 'node:assert/strict';
import { generateArrangement } from '../src/arrangement.ts';
import { DEFAULT } from '../src/model.ts';
import { moveArrangementObject } from '../src/physics/arrangement-edit.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';

test('custom arrangement edits move porous material in the voxel grid', () => {
  const baseObjects = generateArrangement(DEFAULT);
  let moved = baseObjects;
  for (const item of baseObjects.filter(object => object.role === 'porous')) {
    moved = moveArrangementObject(moved, item.id, { x: item.x + 25 });
  }
  const base = voxelizeFurnace(DEFAULT, 20, 28, 20, baseObjects);
  const edited = voxelizeFurnace(DEFAULT, 20, 28, 20, moved);
  const centroidX = (grid: typeof base) => {
    let sum = 0;
    let count = 0;
    for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
      if (!grid.porous[(z * grid.ny + y) * grid.nx + x]) continue;
      sum += x;
      count++;
    }
    return sum / count;
  };
  assert.ok(centroidX(edited) > centroidX(base) + 0.2);
});

test('owner labels retain more than four vertically overlapping porous objects', () => {
  const objects = Array.from({ length: 6 }, (_, index) => ({
    id: 'felt-' + index, kind: 'felt' as const, shape: 'box' as const, role: 'porous' as const,
    x: 0, y: 12 + index * 6, z: 0, rotationY: 0, width: 80, depth: 80, thickness: 18,
    material: 'carbon-felt' as const,
  }));
  const grid = voxelizeFurnace(DEFAULT, 12, 12, 12, objects);
  let maxOwners = 0;
  for (let id = 0; id < grid.porous.length; id++) {
    let count = 0;
    for (let slot = 0; slot < 16; slot++) if (grid.owners[id * 16 + slot]) count++;
    maxOwners = Math.max(maxOwners, count);
  }
  assert.ok(maxOwners >= 5);
});

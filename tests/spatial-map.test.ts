import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT } from '../src/model.ts';
import { generateArrangement } from '../src/arrangement.ts';
import {
  blueprintLayout,
  blueprintToWorld,
  clampBlueprintTarget,
  clampPortPoint,
  clampSensorPoint,
  snapValue,
  worldToBlueprint,
} from '../src/ui/spatial-map.ts';

test('worldToBlueprint and blueprintToWorld round-trip accurately in XY and XZ views', () => {
  const xyLayout = blueprintLayout('xy', DEFAULT.diameter, DEFAULT.height);
  const pt = { x: 120, y: 185, z: -65 };
  const xyScreen = worldToBlueprint('xy', pt, xyLayout);
  // +Y must map upward (smaller SVG y than center)
  assert.ok(xyScreen.sy < xyLayout.cy);
  const xyBack = blueprintToWorld('xy', xyScreen.sx, xyScreen.sy, pt, xyLayout);
  assert.ok(Math.abs(xyBack.x - pt.x) < 1e-6);
  assert.ok(Math.abs(xyBack.y - pt.y) < 1e-6);
  assert.equal(xyBack.z, pt.z);

  const xzLayout = blueprintLayout('xz', DEFAULT.diameter, DEFAULT.height);
  const ptZ = { x: -80, y: 40, z: 110 };
  const xzScreen = worldToBlueprint('xz', ptZ, xzLayout);
  // +Z must map downward (larger SVG y than center)
  assert.ok(xzScreen.sy > xzLayout.cy);
  const xzBack = blueprintToWorld('xz', xzScreen.sx, xzScreen.sy, ptZ, xzLayout);
  assert.ok(Math.abs(xzBack.x - ptZ.x) < 1e-6);
  assert.equal(xzBack.y, ptZ.y);
  assert.ok(Math.abs(xzBack.z - ptZ.z) < 1e-6);
});

test('snapValue snaps coordinates to 5 mm and 1 mm increments', () => {
  assert.equal(snapValue(12.4, 5), 10);
  assert.equal(snapValue(12.6, 5), 15);
  assert.equal(snapValue(-17.3, 5), -15);
  assert.equal(snapValue(12.6, 1), 13);
});

test('clampSensorPoint constrains coordinates within cylindrical chamber', () => {
  const clamped = clampSensorPoint({ x: 500, y: 900, z: 500 }, DEFAULT);
  assert.ok(Math.hypot(clamped.x, clamped.z) <= DEFAULT.diameter / 2 - 2 + 0.2);
  assert.ok(Math.abs(clamped.y) <= DEFAULT.height / 2 - 2 + 0.2);
});

test('clampPortPoint constrains end-face and side-wall ports to valid surfaces', () => {
  const bottomInlet = clampPortPoint('inlet', { x: 400, y: 120, z: 300 }, { ...DEFAULT, route: 'bottom' });
  assert.equal(bottomInlet.y, -DEFAULT.height / 2);
  assert.ok(Math.hypot(bottomInlet.x, bottomInlet.z) <= DEFAULT.diameter / 2);

  const topInlet = clampPortPoint('inlet', { x: 0, y: -200, z: 0 }, { ...DEFAULT, route: 'top' });
  assert.equal(topInlet.y, DEFAULT.height / 2);

  const sideInlet = clampPortPoint('inlet', { x: 100, y: 900, z: 900 }, { ...DEFAULT, route: 'side' });
  assert.ok(sideInlet.x <= 0);
  assert.ok(Math.abs(Math.hypot(sideInlet.x, sideInlet.z) - DEFAULT.diameter / 2) < 0.5);
  assert.ok(Math.abs(sideInlet.y) <= DEFAULT.height / 2);
});

test('clampBlueprintTarget keeps dragged porous objects inside furnace walls', () => {
  const objects = generateArrangement(DEFAULT);
  const felt = objects.find(o => o.role === 'porous')!;
  const clamped = clampBlueprintTarget(
    { kind: 'object', id: felt.id },
    { x: 500, y: 800, z: felt.z },
    'xy',
    DEFAULT,
    objects,
  );
  assert.ok(Math.hypot(clamped.x, clamped.z) + (felt.diameter ?? 0) / 2 <= DEFAULT.diameter / 2 + 0.5);
  assert.ok(Math.abs(clamped.y) + (felt.thickness ?? 0) / 2 <= DEFAULT.height / 2 + 0.5);
});

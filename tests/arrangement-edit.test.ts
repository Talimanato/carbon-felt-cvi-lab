import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import { setLocale } from '../src/i18n.ts';
import { generateArrangement } from '../src/arrangement.ts';
import { constrainArrangement, copyArrangementHeight, fitArrangementPosition, moveArrangementObject, sanitizeArrangement, updateArrangementForPreset } from '../src/physics/arrangement-edit.ts';
import { DEFAULT } from '../src/model.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));

test('free arrangement edits are clamped inside the furnace', () => {
  const objects = generateArrangement(DEFAULT);
  const moved = moveArrangementObject(objects, 'felt-0', { x: 9999, y: -9999 });
  const result = constrainArrangement(moved, DEFAULT);
  const felt = result.objects.find(item => item.id === 'felt-0')!;
  assert.ok(Math.hypot(felt.x, felt.z) < DEFAULT.diameter / 2);
  assert.ok(Math.abs(felt.y) <= DEFAULT.height / 2);
  assert.ok(result.issues.length >= 2);
});
test('oversized custom pieces are resized instead of being silently clipped by the solver', () => {
  const objects = generateArrangement(DEFAULT);
  const felt = objects.find(item => item.role === 'porous')!;
  const moved = moveArrangementObject(objects, felt.id, { diameter: 420, x: 80 });
  const small = { ...DEFAULT, diameter: 300, height: 240 };
  const result = constrainArrangement(moved, small);
  const resized = result.objects.find(item => item.id === felt.id)!;
  assert.ok((resized.diameter ?? 0) <= small.diameter);
  assert.ok(Math.hypot(resized.x, resized.z) + (resized.diameter ?? 0) / 2 <= small.diameter / 2);
  assert.ok(result.issues.some(issue => issue.message.includes('缩放')));
  const restored = constrainArrangement(moved, DEFAULT).objects.find(item => item.id === felt.id)!;
  assert.equal(restored.diameter, 420);
  assert.equal(restored.x, 80);
});


test('overlapping porous pieces are reported instead of silently accepted', () => {
  const objects = generateArrangement(DEFAULT);
  const moved = moveArrangementObject(objects, 'felt-1', { y: objects.find(item => item.id === 'felt-0')!.y });
  const result = constrainArrangement(moved, DEFAULT);
  assert.ok(result.issues.some(issue => issue.message.includes('重叠')));
});
test('pieces already inside the furnace are not pushed inward by an artificial wall margin', () => {
  const objects = generateArrangement(DEFAULT);
  const felt = objects.find(item => item.role === 'porous')!;
  const radius = DEFAULT.diameter / 2;
  const horizontal = (felt.diameter ?? 0) / 2;
  const moved = moveArrangementObject(objects, felt.id, { x: radius - horizontal, z: 0 });
  const result = constrainArrangement(moved, DEFAULT);
  const constrained = result.objects.find(item => item.id === felt.id)!;
  assert.ok(Math.abs(constrained.x - (radius - horizontal)) < 2e-6);
});

test('axis-aligned rectangular pieces are constrained by actual corners rather than centre circumradius', () => {
  const objects = generateArrangement(DEFAULT);
  const felt = objects.find(item => item.role === 'porous')!;
  felt.shape = 'box';
  felt.width = 20;
  felt.depth = 20;
  delete felt.diameter;
  const radius = DEFAULT.diameter / 2;
  const x = radius - Math.SQRT1_2 * 20;
  const moved = moveArrangementObject(objects, felt.id, { x, z: 0 });
  const result = constrainArrangement(moved, DEFAULT);
  const constrained = result.objects.find(item => item.id === felt.id)!;
  assert.ok(Math.abs(constrained.x - x) < 1e-6);
  assert.ok(!result.issues.some(issue => issue.objectId === felt.id && issue.message.includes('水平位置')));
});

test('rotated rectangular pieces are constrained using rotated corners', () => {
  const objects = generateArrangement(DEFAULT);
  const felt = objects.find(item => item.role === 'porous')!;
  felt.shape = 'box';
  felt.width = 8;
  felt.depth = 40;
  delete felt.diameter;
  const moved = moveArrangementObject(objects, felt.id, { x: 283, z: 0, rotationY: 45 });
  const result = constrainArrangement(moved, DEFAULT);
  const constrained = result.objects.find(item => item.id === felt.id)!;
  assert.ok(Math.abs(constrained.x) < Math.abs(moved.find(item => item.id === felt.id)!.x));
  assert.ok(result.issues.some(issue => issue.objectId === felt.id && issue.message.includes('水平位置')));
});


test('serialized arrangements are validated before use', () => {
  const valid = sanitizeArrangement(generateArrangement(DEFAULT));
  assert.equal(valid?.length, generateArrangement(DEFAULT).length);
  assert.equal(sanitizeArrangement([{ id: 'bad' }]), null);
  assert.equal(sanitizeArrangement('not-an-array'), null);
});

test('serialized fixtures retain names and reject ambiguous object IDs', () => {
  const fixture = { ...generateArrangement(DEFAULT).find(item => item.kind === 'tray')!, label: '进气支撑盘' };
  assert.equal(sanitizeArrangement(JSON.parse(JSON.stringify([fixture])))?.[0].label, fixture.label);
  assert.equal(sanitizeArrangement([fixture, { ...fixture, label: '另一个支撑盘' }]), null);
});

test('renamed preset fixtures retain their names while the loading geometry follows the preset', () => {
  const next = { ...DEFAULT, layers: 1 };
  const renamed = moveArrangementObject(generateArrangement(DEFAULT), 'tray-0', { label: '进气支撑盘' });
  const restored = sanitizeArrangement(JSON.parse(JSON.stringify(renamed)))!;
  const updated = updateArrangementForPreset(restored, DEFAULT, next);
  assert.equal(updated.filter(item => item.kind === 'felt').length, 1);
  assert.equal(updated.find(item => item.id === 'tray-0')?.label, '进气支撑盘');

  const moved = moveArrangementObject(restored, 'tray-0', { y: 10 });
  assert.equal(updateArrangementForPreset(moved, DEFAULT, next), moved);
});

test('placement can retain the fitted X of a fixture previously clipped at the side wall', () => {
  const original = { ...generateArrangement(DEFAULT)[0], diameter: 200, x: 400, z: 80 };
  const [fitted] = constrainArrangement([original], DEFAULT).objects;
  const pick = { x: fitted.x, y: fitted.y, z: 0 };
  assert.deepEqual(fitArrangementPosition(fitted, pick, 'x', DEFAULT), pick);
  const nearWall = fitArrangementPosition(fitted, { ...pick, y: 25, z: 100 }, 'x', DEFAULT);
  assert.equal(nearWall.x, fitted.x);
  assert.equal(nearWall.y, 25);
  assert.ok(Math.abs(nearWall.z) < 50);
  const [moved] = constrainArrangement([{ ...original, ...nearWall }], DEFAULT).objects;
  assert.equal(moved.x, fitted.x);
  assert.equal(moved.z, nearWall.z);
});

test('fixture copy starts below the fitted top position after the chamber shrinks', () => {
  const config = { ...DEFAULT, height: 240 };
  const tray = { ...generateArrangement(DEFAULT).find(item => item.kind === 'tray')!, thickness: 40, y: 380 };
  const [fitted] = constrainArrangement([tray], config).objects;
  assert.equal(fitted.y, 100);
  const y = copyArrangementHeight(fitted, config);
  assert.equal(y, 55);
  assert.equal(constrainArrangement([{ ...tray, y: y! }], config).objects[0].y, 55);
  assert.equal(copyArrangementHeight({ ...tray, thickness: 240, y: 0 }, config), undefined);
  const touching = copyArrangementHeight({ ...tray, thickness: 100.3, y: 0 }, { ...config, height: 300.9 });
  assert.ok(touching !== undefined && Math.abs(touching - 100.3) < 1e-12);
});

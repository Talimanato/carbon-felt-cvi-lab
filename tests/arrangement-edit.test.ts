import test from 'node:test';
import assert from 'node:assert/strict';
import { generateArrangement } from '../src/arrangement.ts';
import { constrainArrangement, moveArrangementObject, sanitizeArrangement } from '../src/physics/arrangement-edit.ts';
import { DEFAULT } from '../src/model.ts';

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
  const moved = moveArrangementObject(objects, felt.id, { diameter: 1200, x: 500 });
  const small = { ...DEFAULT, diameter: 300, height: 240 };
  const result = constrainArrangement(moved, small);
  const resized = result.objects.find(item => item.id === felt.id)!;
  assert.ok((resized.diameter ?? 0) <= small.diameter);
  assert.ok(Math.hypot(resized.x, resized.z) + (resized.diameter ?? 0) / 2 <= small.diameter / 2);
  assert.ok(result.issues.some(issue => issue.message.includes('缩放')));
  const restored = constrainArrangement(moved, { ...DEFAULT, diameter: 1300 }).objects.find(item => item.id === felt.id)!;
  assert.equal(restored.diameter, 1200);
  assert.equal(moved.find(item => item.id === felt.id)!.x, 500);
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

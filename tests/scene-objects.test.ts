import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { generateFeltObjects } from '../src/arrangement.ts';
import { DEFAULT } from '../src/model.ts';
import { createFeltPieces } from '../src/scene-objects.ts';

test('felt pieces expose physical sample positions for every preset object', () => {
  const material = new THREE.MeshStandardMaterial();
  for (const layout of ['stack', 'channel', 'annular', 'rack', 'staggered', 'single'] as const) {
    const objects = generateFeltObjects({ ...DEFAULT, layout });
    const pieces = createFeltPieces(objects, material);
    assert.ok(pieces.length >= objects.length * 4);
    assert.ok(pieces.every(piece => piece.sample.every(Number.isFinite)));
  }
});

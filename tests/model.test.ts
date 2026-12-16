import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { setLocale } from '../src/i18n.ts';
import { CURRENT_KINETIC_MODEL_VERSION, DEFAULT, LAYOUT_NAMES, createCells, simulate, validateConfig, SECTORS, type Config, type Layout } from '../src/model.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));

test('deposited mass matches volume-weighted density gain and never exceeds supplied carbon', () => {
  for (const route of ['bottom', 'top', 'side'] as const) {
    for (const layout of Object.keys(LAYOUT_NAMES) as Layout[]) {
      const result = simulate({ ...DEFAULT, route, layout });
      for (const frame of result.frames) {
        const gain = result.cells.reduce((sum, cell, index) =>
          sum + (frame.densities[index] - result.config.initialDensity) * cell.volume, 0);
        assert.ok(Math.abs(gain - frame.gain) < 1e-7);
        assert.ok(frame.gain <= frame.suppliedCarbon + 1e-7);
        assert.ok(frame.densities.every(density => density >= DEFAULT.initialDensity && density <= DEFAULT.pyrocarbonDensity + 1e-9));
        assert.ok(frame.concentrations.every(value => value >= 0 && value <= DEFAULT.fraction / 100));
      }
    }
  }
});

test('zero dwell time, zero carbon fraction and inert gas preserve initial density', () => {
  const inputs: Config[] = [
    { ...DEFAULT, hours: 0 }, { ...DEFAULT, fraction: 0 }, { ...DEFAULT, gas: 'argon' },
  ];
  for (const config of inputs) {
    const result = simulate(config);
    for (const frame of result.frames) {
      assert.equal(frame.gain, 0);
      assert.ok(Math.abs(frame.mean - config.initialDensity) < 1e-10);
      assert.equal(frame.uniformity, 100);
      if (config.gas === 'argon' || config.fraction === 0) assert.ok(frame.concentrations.every(value => value === 0));
    }
  }
});

test('reversing inlet direction reverses the axial density distribution', () => {
  const bottom = simulate({ ...DEFAULT, route: 'bottom' });
  const top = simulate({ ...DEFAULT, route: 'top' });
  const lastBottom = bottom.frames.at(-1)!;
  const lastTop = top.frames.at(-1)!;
  assert.ok(lastBottom.densities[0] > lastBottom.densities.at(-36)!);
  for (let index = 0; index < bottom.cells.length; index++) {
    const cell = bottom.cells[index];
    const reverse = (DEFAULT.layers - 1 - cell.layer) * 36 + cell.ring * 12 + cell.sector;
    assert.ok(Math.abs(lastBottom.densities[index] - lastTop.densities[reverse]) < 1e-9);
  }
});

test('cell volumes reproduce a physical cylindrical loading and channel void', () => {
  const radius = DEFAULT.diameter * (DEFAULT.loadingDiameter / 200);
  const solid = simulate({ ...DEFAULT, layout: 'stack' });
  const channel = simulate({ ...DEFAULT, layout: 'channel' });
  const expected = Math.PI * radius ** 2 * DEFAULT.thickness * DEFAULT.layers / 1000;
  assert.ok(Math.abs(solid.volume - expected) < 1e-7);
  assert.ok(Math.abs(channel.volume / solid.volume - (1 - (DEFAULT.bore / 100) ** 2)) < 1e-10);
});

test('rejects overfilled, nonfinite, empty and unsupported configurations', () => {
  for (const config of [
    { ...DEFAULT, layers: 12, gap: 100 }, { ...DEFAULT, flow: NaN },
    { ...DEFAULT, hours: -1 }, { ...DEFAULT, route: 'invalid' },
    { ...DEFAULT, initialDensity: '' }, { ...DEFAULT, layers: 2.5 },
    { ...DEFAULT, layout: ['single'] }, { ...DEFAULT, layout: 'constructor' },
  ]) assert.throws(() => validateConfig(config));
  assert.throws(() => validateConfig(null));
  assert.throws(() => validateConfig([]));
  assert.equal('unknownField' in validateConfig({ ...DEFAULT, unknownField: 'ignored' }), false);
});

test('long, hot, rich runs remain finite and pore-limited', () => {
  const result = simulate({ ...DEFAULT, gas: 'propane', temperature: 1300, hours: 200, fraction: 100, flow: 20, pressure: 100 });
  let previousGain = 0;
  for (const frame of result.frames) {
    assert.ok(Number.isFinite(frame.mean));
    assert.ok(frame.gain >= previousGain);
    assert.ok(frame.densities.every(density => density <= DEFAULT.pyrocarbonDensity + 1e-9));
    assert.ok(frame.gain <= frame.suppliedCarbon + 1e-7);
    previousGain = frame.gain;
  }
});

test('carrier identity affects diluted methane but cannot affect pure methane', () => {
  const pure = { ...DEFAULT, fraction: 100 };
  assert.deepEqual(
    simulate({ ...pure, carrier: 'nitrogen' }).frames,
    simulate({ ...pure, carrier: 'hydrogen' }).frames,
  );
  assert.ok(simulate(DEFAULT).frames.at(-1)!.gain > simulate({ ...DEFAULT, carrier: 'hydrogen' }).frames.at(-1)!.gain);
});

test('spacing does not change any one-layer loading', () => {
  for (const layout of ['stack', 'channel', 'single'] as const) {
    const config = { ...DEFAULT, layout, layers: 1 };
    assert.deepEqual(simulate({ ...config, gap: 5 }).frames, simulate({ ...config, gap: 100 }).frames);
  }
});

test('side inlet preserves mirror symmetry across the left-to-right flow axis', () => {
  const result = simulate({ ...DEFAULT, layout: 'channel', route: 'side' });
  const last = result.frames.at(-1)!;
  result.cells.forEach((cell, index) => {
    const mirror = index - cell.sector + SECTORS - 1 - cell.sector;
    assert.ok(Math.abs(last.densities[index] - last.densities[mirror]) < 1e-10);
    assert.ok(Math.abs(last.concentrations[index] - last.concentrations[mirror]) < 1e-10);
  });
  assert.ok(Math.max(...last.densities) > Math.min(...last.densities));
});

test('loading exactly 82% of furnace height is valid', () => {
  const boundary = { ...DEFAULT, height: 600, layers: 12, thickness: 30, gap: 12 };
  assert.doesNotThrow(() => validateConfig(boundary));
  assert.throws(() => validateConfig({ ...boundary, thickness: 31 }));
});

test('annular racks keep physical passages and follow the configured ring count', () => {
  const config = { ...DEFAULT, layout: 'annular' as const, rings: 4 };
  const narrow = createCells({ ...config, channels: 5 });
  const wide = createCells({ ...config, channels: 40 });
  assert.equal(wide.length, config.layers * config.rings * SECTORS);
  const first = wide[0].shape;
  const second = wide[SECTORS].shape;
  assert.ok(first.kind === 'wedge' && second.kind === 'wedge' && second.inner > first.outer);
  assert.ok(wide.reduce((sum, cell) => sum + cell.volume, 0) < narrow.reduce((sum, cell) => sum + cell.volume, 0));
});

test('rectangular racks respect the loading envelope and alternate only when offset is requested', () => {
  const config = { ...DEFAULT, layout: 'staggered' as const, rows: 4, columns: 3, stagger: 50, loadingDiameter: 92 };
  const cells = createCells(config);
  const perLayer = config.rows * config.columns * 4;
  assert.equal(cells.length, config.layers * perLayer);
  assert.notEqual(cells[0].x, cells[perLayer].x);
  assert.equal(cells[0].x, cells[2 * perLayer].x);
  const radius = config.diameter * config.loadingDiameter / 200;
  for (const cell of cells) {
    assert.ok(cell.shape.kind === 'block');
    assert.ok(Math.hypot(Math.abs(cell.x) + cell.shape.width / 2, Math.abs(cell.z) + cell.shape.depth / 2) <= radius);
    assert.equal(cell.volume, cell.shape.width * cell.shape.depth * config.thickness / 1000);
  }
  const aligned = createCells({ ...config, stagger: 0 });
  assert.equal(aligned[0].x, aligned[perLayer].x);
  assert.deepEqual(aligned, createCells({ ...config, layout: 'rack' }));
});

test('kinetic calibration factor scales offline densification without breaking conservation', () => {
  const low = simulate({ ...DEFAULT, hours: 30, kineticScale: 0.5 }).frames.at(-1)!;
  const high = simulate({ ...DEFAULT, hours: 30, kineticScale: 1.5 }).frames.at(-1)!;
  assert.ok(high.gain > low.gain);
  assert.ok(high.gain <= high.suppliedCarbon + 1e-7);
});

test('kinetic scale provenance is validated and legacy methane calibration is downgraded', () => {
  assert.equal(validateConfig({ ...DEFAULT, kineticScaleSource: 'calibrated' }).kineticScaleSource, 'manual');
  assert.equal(validateConfig({
    ...DEFAULT,
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  }).kineticScaleSource, 'calibrated');
  assert.throws(() => validateConfig({ ...DEFAULT, kineticScaleSource: 'invented' }), /不支持的选项/);
});

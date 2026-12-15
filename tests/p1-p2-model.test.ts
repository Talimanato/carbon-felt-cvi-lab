import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT, validateConfig } from '../src/model.ts';

test('experimental site saturation is opt-in, exclusive and needs the coupled methane solver', () => {
  const cfg = { ...DEFAULT, hydrogenSiteSaturation: true };
  assert.equal(validateConfig({}).hydrogenSiteSaturation, false);
  assert.equal(validateConfig(cfg).hydrogenSiteSaturation, true);
  assert.equal(validateConfig({ ...cfg, hydrogenSiteSaturation: 'local' }).hydrogenSiteSaturation, 'local');
  assert.throws(() => validateConfig({ ...cfg, hydrogenSiteSaturation: 'unsupported' }));
  assert.throws(() => validateConfig({ ...cfg, hydrogenSiteSaturation: 'local', gas: 'propane' }), /甲烷/);
  assert.throws(() => validateConfig({ ...cfg, textureDensityCoupling: true }), /不能叠加/);
  assert.throws(() => validateConfig({ ...cfg, gas: 'propane' }), /甲烷/);
  assert.throws(() => validateConfig({ ...cfg, couplingMode: 'two-scale' }), /双向耦合/);
});

test('P1 dual-engine, fiber orientation, fvDOM radiation, and assembly parts validate cleanly', () => {
  const cfg = validateConfig({
    ...DEFAULT,
    solverEngine: 'openfoam-cantera',
    radiationModel: 'fvDOM',
    fiberOrientation: 'cylindrical-radial',
    openfoamParallelProcs: 8,
    openfoamMeshTargetCells: 500_000,
    openfoamTurbulence: 'kOmegaSST',
    forchheimerBeta: 25.5,
    em3dEnabled: true,
    computeMechanics: true,
    assemblyParts: [
      {
        id: 'shroud-0',
        label: '石墨导流筒',
        role: 'shroud',
        material: 'graphite',
        emissivity: 0.9,
        fiberOrientation: 'isotropic',
        triangles: [0, 0, 0, 10, 0, 0, 0, 10, 0],
      },
    ],
  });
  assert.equal(cfg.solverEngine, 'openfoam-cantera');
  assert.equal(cfg.radiationModel, 'fvDOM');
  assert.equal(cfg.fiberOrientation, 'cylindrical-radial');
  assert.equal(cfg.openfoamParallelProcs, 8);
  assert.equal(cfg.assemblyParts.length, 1);
});

test('P2 pulse P-CVI and true geometric de-crusting schedule segments validate cleanly', () => {
  const cfg = validateConfig({
    ...DEFAULT,
    schedule: [
      {
        hours: 40,
        temperature: 1050,
        pressure: 15,
        flow: 15,
        ramp: false,
        flip: false,
        stripDepthMm: 0,
        mode: 'pulse',
        pulseCycles: 120,
        pulseLowPressureKpa: 0.5,
        pulseHoldSeconds: 20,
        gasFraction: 50,
        targetMeanDensity: 1.5,
      },
      {
        hours: 40,
        temperature: 1050,
        pressure: 15,
        flow: 15,
        ramp: false,
        flip: true,
        stripDepthMm: 2,
        regeometryStrip: true,
      },
    ],
  });
  assert.equal(cfg.schedule.length, 2);
  assert.equal(cfg.schedule[0].mode, 'pulse');
  assert.equal(cfg.schedule[0].pulseCycles, 120);
  assert.equal(cfg.schedule[1].regeometryStrip, true);
  assert.equal(cfg.hours, 80);
});

test('P0 wide-window thermal, enthalpy, texture-density, and adaptive-step fields validate cleanly', () => {
  const cfg = validateConfig({
    ...DEFAULT,
    zoneTemperatures: [1030, 1070, 1050],
    wallInsulationU: 3.2,
    includeReactionEnthalpy: true,
    textureDensityCoupling: true,
    adaptiveTimeStepping: true,
  });
  assert.deepEqual(cfg.zoneTemperatures, [1030, 1070, 1050]);
  assert.equal(cfg.wallInsulationU, 3.2);
  assert.equal(cfg.includeReactionEnthalpy, true);
  assert.equal(cfg.textureDensityCoupling, true);
  assert.equal(cfg.adaptiveTimeStepping, true);

  // Invalid 2-element zoneTemperatures should throw a clear validation error
  assert.throws(() => {
    validateConfig({
      ...DEFAULT,
      zoneTemperatures: [1000, 1050] as unknown as [number, number, number],
    });
  }, /多温区温度/);
});

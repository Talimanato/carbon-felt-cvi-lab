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

test('M1 species convergence defaults, legacy JSON import, and opt-in adaptive config validate cleanly', () => {
  assert.equal(DEFAULT.speciesConvergenceMode, 'fixed');
  assert.equal(DEFAULT.speciesRtol, 1e-3);
  assert.equal(DEFAULT.speciesMaxIterations, 40);
  assert.equal(DEFAULT.speciesRelaxation, 1);

  // Legacy saved JSON lacking M1 fields populates fixed defaults without breaking import
  const legacy = validateConfig({ temperature: 1080, pressure: 15, flow: 10, hours: 80 });
  assert.equal(legacy.speciesConvergenceMode, 'fixed');
  assert.equal(legacy.speciesRtol, 1e-3);
  assert.equal(legacy.speciesMaxIterations, 40);
  assert.equal(legacy.speciesRelaxation, 1);

  const adaptive = validateConfig({
    ...DEFAULT,
    speciesConvergenceMode: 'adaptive',
    speciesRtol: 5e-4,
    speciesMaxIterations: 64,
    speciesRelaxation: 0.7,
  });
  assert.equal(adaptive.speciesConvergenceMode, 'adaptive');
  assert.equal(adaptive.speciesRtol, 5e-4);
  assert.equal(adaptive.speciesMaxIterations, 64);
  assert.equal(adaptive.speciesRelaxation, 0.7);

  // Explicit saved adaptive config with speciesRelaxation: 1.0 preserves 1.0 (no hidden damping)
  const adaptiveUnrelaxed = validateConfig({
    ...DEFAULT,
    speciesConvergenceMode: 'adaptive',
    speciesRelaxation: 1.0,
  });
  assert.equal(adaptiveUnrelaxed.speciesConvergenceMode, 'adaptive');
  assert.equal(adaptiveUnrelaxed.speciesRelaxation, 1);

  // Built-in propane and two-scale stack remain valid in adaptive mode
  const propaneAdaptive = validateConfig({
    ...DEFAULT,
    gas: 'propane',
    speciesConvergenceMode: 'adaptive',
  });
  assert.equal(propaneAdaptive.speciesConvergenceMode, 'adaptive');

  const twoScaleAdaptive = validateConfig({
    ...DEFAULT,
    layout: 'stack',
    couplingMode: 'two-scale',
    speciesConvergenceMode: 'adaptive',
  });
  assert.equal(twoScaleAdaptive.speciesConvergenceMode, 'adaptive');
});

test('M1 species convergence enforces parameter bounds and cross-field refusals without silent fallback', () => {
  assert.throws(
    () => validateConfig({ ...DEFAULT, speciesConvergenceMode: 'auto' as unknown as 'fixed' }),
    /不支持的选项/,
  );
  assert.throws(() => validateConfig({ ...DEFAULT, speciesRtol: 1e-7 }), /speciesRtol/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesRtol: 0.2 }), /speciesRtol/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesRtol: Number.NaN }), /speciesRtol/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesMaxIterations: 1 }), /speciesMaxIterations/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesMaxIterations: 129 }), /speciesMaxIterations/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesMaxIterations: 12.5 }), /整数/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesRelaxation: 0.1 }), /speciesRelaxation/);
  assert.throws(() => validateConfig({ ...DEFAULT, speciesRelaxation: 1.1 }), /speciesRelaxation/);

  // Explicit cross-field refusals mirroring Python backend
  assert.throws(
    () => validateConfig({ ...DEFAULT, solverEngine: 'openfoam-cantera', speciesConvergenceMode: 'adaptive' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, mechanismYaml: 'description: custom', speciesConvergenceMode: 'adaptive' }),
    /Cantera/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, speciesConvergenceMode: 'fixed', speciesRelaxation: 0.6 }),
    /欠松弛/,
  );
});

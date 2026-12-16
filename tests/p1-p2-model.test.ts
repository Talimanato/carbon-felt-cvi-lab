import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { resolve } from 'node:path';
import { setLocale, withLocale } from '../src/i18n.ts';
import {
  CURRENT_KINETIC_MODEL_VERSION,
  DEFAULT,
  R_GAS,
  STP_MOLAR_VOLUME_L,
  STP_P_KPA,
  STP_P_PA,
  STP_T_K,
  resolveOfflineFlowSlm,
  simulate,
  validateConfig,
  velocityToSlm,
  type KineticsModel,
  type MicrostructureModel,
  type SubstepConservationMode,
  type TextureDensityModel,
  type ThermalBoundaryMode,
} from '../src/model.ts';
import { voxelizeFurnace } from '../src/physics/voxelize.ts';
import { densifyVoxels } from '../src/physics/densification.ts';
import { workerTransportScaling } from '../src/physics/transport.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));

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

test('M2 unified STP constants match exact 273.15 K / 101.325 kPa / R=8.314462618 basis', () => {
  assert.equal(STP_T_K, 273.15);
  assert.equal(STP_P_KPA, 101.325);
  assert.equal(STP_P_PA, 101325.0);
  assert.equal(R_GAS, 8.314462618);
  assert.ok(Math.abs(STP_MOLAR_VOLUME_L - (8.314462618 * 273.15) / 101.325) < 1e-12);
  assert.ok(Math.abs(STP_MOLAR_VOLUME_L - 22.413969545014137) < 1e-9);

  // Verify sealed-2mm (263.8938 mm²) and sealed-5mm (706.8583 mm²) exact velocity-to-SLM anchors at 1368 K, 22.5 kPa
  const sealed2mmAreaM2 = Math.PI * (22 ** 2 - 20 ** 2) * 1e-6;
  const sealed5mmAreaM2 = Math.PI * (25 ** 2 - 20 ** 2) * 1e-6;
  assert.ok(Math.abs(velocityToSlm(0.45, sealed2mmAreaM2, 22.5, 1368.0) - 0.3159176834) < 1e-8);
  assert.ok(Math.abs(velocityToSlm(0.45, sealed5mmAreaM2, 22.5, 1368.0) - 0.8462080805) < 1e-8);

  // Ensure hardcoded approximate 22.414 and 8.314 literals are eliminated from model, densification, and main
  const root = resolve(import.meta.dirname, '..');
  for (const rel of ['src/model.ts', 'src/physics/densification.ts', 'src/main.ts']) {
    const src = readFileSync(resolve(root, rel), 'utf8');
    assert.equal(/\b22\.414\b/.test(src), false, `${rel} should not hardcode 22.414`);
    assert.equal(/\b8\.314\b/.test(src), false, `${rel} should not hardcode approximate 8.314`);
  }
});

test('M2 inletControlMode enforces strict flow-vs-velocity mutual exclusivity and preserves legacy JSONs', () => {
  assert.equal(DEFAULT.inletControlMode, 'flow');
  assert.equal(DEFAULT.flow, 15);
  assert.equal(DEFAULT.inletVelocityMs, null);
  assert.equal(DEFAULT.inletVelocityTemperatureBasis, 'hot-setpoint');
  assert.equal(DEFAULT.inletAreaBasis, 'open-grid');

  // Legacy JSON lacking M2 fields defaults cleanly to flow mode
  const legacy = validateConfig({ temperature: 1080, pressure: 15, flow: 10, hours: 80 });
  assert.equal(legacy.inletControlMode, 'flow');
  assert.equal(legacy.flow, 10);
  assert.equal(legacy.inletVelocityMs, null);
  assert.equal(legacy.inletVelocityTemperatureBasis, 'hot-setpoint');
  assert.equal(legacy.inletAreaBasis, 'open-grid');

  // Velocity mode with omitted flow resolves flow to null (never injects DEFAULT.flow = 15)
  const velOmittedFlow = validateConfig({
    inletControlMode: 'velocity',
    inletVelocityMs: 0.45,
  });
  assert.equal(velOmittedFlow.inletControlMode, 'velocity');
  assert.equal(velOmittedFlow.flow, null);
  assert.equal(velOmittedFlow.inletVelocityMs, 0.45);
  assert.equal(velOmittedFlow.inletVelocityTemperatureBasis, 'hot-setpoint');
  assert.equal(velOmittedFlow.inletAreaBasis, 'open-grid');

  // Lossless JSON round-trip in velocity mode with explicit bases
  const velCustom = validateConfig({
    ...DEFAULT,
    inletControlMode: 'velocity',
    flow: null,
    inletVelocityMs: 0.65,
    inletVelocityTemperatureBasis: 'inlet',
    inletAreaBasis: 'nominal',
  });
  const roundTrip = validateConfig(JSON.parse(JSON.stringify(velCustom)));
  assert.equal(roundTrip.inletControlMode, 'velocity');
  assert.equal(roundTrip.flow, null);
  assert.equal(roundTrip.inletVelocityMs, 0.65);
  assert.equal(roundTrip.inletVelocityTemperatureBasis, 'inlet');
  assert.equal(roundTrip.inletAreaBasis, 'nominal');

  // Simultaneous over-specification MUST be rejected in both modes
  assert.throws(
    () => validateConfig({ ...DEFAULT, inletControlMode: 'velocity', inletVelocityMs: 0.45 }),
    /不得同时强制指定/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, inletControlMode: 'flow', inletVelocityMs: 0.45 }),
    /不得同时强制指定/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, inletVelocityMs: 0 }),
    /不得同时强制指定/,
  );

  // Missing or out-of-range values rejected
  assert.throws(() => validateConfig({ ...DEFAULT, flow: null }), /标准流量/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity' }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 0 }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: -1 }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 50.1 }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: Number.NaN }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: Number.POSITIVE_INFINITY }), /入口速度/);
  assert.throws(() => validateConfig({ inletControlMode: 'pressure' as unknown as 'flow' }), /不支持的选项/);
  assert.throws(
    () => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 0.45, inletVelocityTemperatureBasis: 'cold' as unknown as 'inlet' }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 0.45, inletAreaBasis: 'gross' as unknown as 'nominal' }),
    /不支持的选项/,
  );

  // Scope refusals in velocity mode (mirroring Python backend §4.2)
  assert.throws(
    () => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 0.45, solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ inletControlMode: 'velocity', inletVelocityMs: 0.45, couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({
      inletControlMode: 'velocity',
      inletVelocityMs: 0.45,
      schedule: [{ hours: 20, temperature: 1050, pressure: 10, flow: 15, ramp: false, flip: false, stripDepthMm: 0 }],
    }),
    /工艺时间表/,
  );
});

test('M2 model and offline helpers handle flow === null safely in velocity mode', () => {
  const velCfg = validateConfig({
    inletControlMode: 'velocity',
    inletVelocityMs: 0.45,
    hours: 10,
  });
  assert.equal(velCfg.flow, null);
  assert.ok(resolveOfflineFlowSlm(velCfg) >= 0.1);

  const sim = simulate(velCfg);
  assert.equal(sim.frames.length, 61);
  for (const frame of sim.frames) {
    assert.ok(Number.isFinite(frame.mean));
    assert.ok(Number.isFinite(frame.gain));
    assert.ok(Number.isFinite(frame.suppliedCarbon));
    assert.ok(frame.gain <= frame.suppliedCarbon + 1e-7);
  }

  const grid = voxelizeFurnace(velCfg, 10, 14, 10);
  const conc = new Float32Array(grid.nx * grid.ny * grid.nz).fill(0.45);
  const dens = densifyVoxels(velCfg, grid, conc);
  assert.ok(dens.mean.every(Number.isFinite));
  assert.ok(dens.gain.every(Number.isFinite));

  const scaling = workerTransportScaling(velCfg);
  assert.ok(Number.isFinite(scaling.targetMeanSpeed) && scaling.targetMeanSpeed > 0);
  assert.ok(Number.isFinite(scaling.diffusivity) && scaling.diffusivity > 0);
  assert.ok(Number.isFinite(scaling.reaction) && scaling.reaction >= 0);
});

test('M3 opt-in defaults, frozen pruned enums, V1–V5 validation parity, and kineticScaleSource downgrade', () => {
  assert.equal(DEFAULT.microstructureModel, 'legacy');
  assert.equal(DEFAULT.kineticsModel, 'legacy');
  assert.equal(CURRENT_KINETIC_MODEL_VERSION, 'methane-li2008-split-v3');

  // Legacy saved JSON lacking M3 fields defaults cleanly to legacy without breaking import
  const legacy = validateConfig({ temperature: 1080, pressure: 15, flow: 10, hours: 80 });
  assert.equal(legacy.microstructureModel, 'legacy');
  assert.equal(legacy.kineticsModel, 'legacy');

  // All frozen pruned enum literals validate cleanly
  for (const micro of ['legacy', 'ts-bosanquet', 'rikvold-stell-ts'] as const) {
    assert.equal(validateConfig({ ...DEFAULT, microstructureModel: micro }).microstructureModel, micro);
  }
  for (const kin of ['legacy', 'm3-lh-saturated', 'm3-lh-pathway'] as const) {
    assert.equal(validateConfig({ ...DEFAULT, kineticsModel: kin }).kineticsModel, kin);
  }

  // Joint opt-in + V6 explicit textureDensityCoupling + V7 poreDiameterLogStd validate cleanly
  const joint = validateConfig({
    ...DEFAULT,
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm3-lh-pathway',
    fiberOrientation: 'cylindrical-radial',
    textureDensityCoupling: true,
    poreDiameterLogStd: 0.35,
  });
  assert.equal(joint.microstructureModel, 'ts-bosanquet');
  assert.equal(joint.kineticsModel, 'm3-lh-pathway');
  assert.equal(joint.fiberOrientation, 'cylindrical-radial');
  assert.equal(joint.textureDensityCoupling, true);
  assert.equal(joint.poreDiameterLogStd, 0.35);

  // Pruned / unknown enum values are strictly rejected
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'unknown' as unknown as MicrostructureModel }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-autocatalytic' as unknown as KineticsModel }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-surface' as unknown as KineticsModel }),
    /不支持的选项/,
  );

  // V1: microstructureModel !== 'legacy' requires python-fvm + coupled
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'ts-bosanquet', solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'rikvold-stell-ts', couplingMode: 'two-scale' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'ts-bosanquet', couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );

  // V2: kineticsModel !== 'legacy' requires python-fvm + coupled + methane + no mechanismYaml
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-saturated', solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-pathway', couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-saturated', gas: 'propane' }),
    /甲烷/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-pathway', gas: 'argon' }),
    /甲烷/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-saturated', mechanismYaml: 'description: custom' }),
    /甲烷/,
  );

  // V3: kineticsModel !== 'legacy' is mutually exclusive with hydrogenSiteSaturation
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-saturated', hydrogenSiteSaturation: true }),
    /互斥/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-pathway', hydrogenSiteSaturation: 'local' }),
    /互斥/,
  );

  // V4: legacy microstructureModel preserves existing fiberOrientation compatibility across engines
  assert.equal(
    validateConfig({ ...DEFAULT, microstructureModel: 'legacy', fiberOrientation: 'planar-xy' }).fiberOrientation,
    'planar-xy',
  );
  assert.equal(
    validateConfig({
      ...DEFAULT,
      microstructureModel: 'legacy',
      solverEngine: 'openfoam-cantera',
      fiberOrientation: 'axial-y',
    }).fiberOrientation,
    'axial-y',
  );

  // V5: non-legacy microstructureModel or kineticsModel downgrades calibrated/multi-calibrated to manual
  const calibratedBase = {
    ...DEFAULT,
    kineticScale: 1.25,
    kineticScaleSource: 'calibrated' as const,
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  };
  assert.equal(validateConfig(calibratedBase).kineticScaleSource, 'calibrated');
  assert.equal(
    validateConfig({ ...calibratedBase, microstructureModel: 'ts-bosanquet' }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({ ...calibratedBase, microstructureModel: 'rikvold-stell-ts' }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({ ...calibratedBase, kineticsModel: 'm3-lh-saturated' }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({ ...calibratedBase, kineticsModel: 'm3-lh-pathway' }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({
      ...calibratedBase,
      kineticScaleSource: 'multi-calibrated',
      microstructureModel: 'ts-bosanquet',
    }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({
      ...calibratedBase,
      kineticScaleSource: 'multi-calibrated',
      kineticsModel: 'm3-lh-pathway',
    }).kineticScaleSource,
    'manual',
  );
  assert.equal(
    validateConfig({ ...DEFAULT, kineticScaleSource: 'nominal', microstructureModel: 'ts-bosanquet' }).kineticScaleSource,
    'nominal',
  );
});

test('M3 offline worker refusal rejects non-legacy microstructure and kinetics in both calculateWorker and calculate', async () => {
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker { postMessage(msg) { this.onmessage?.({ data: { id: msg.id, error: "MOCK_WORKER_REACHED" } }); } }',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const client = await import('../src/simulation-client.ts');
    const cases = [
      validateConfig({ ...DEFAULT, microstructureModel: 'ts-bosanquet' }),
      validateConfig({ ...DEFAULT, microstructureModel: 'rikvold-stell-ts' }),
      validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-saturated' }),
      validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-pathway' }),
    ];
    for (const cfg of cases) {
      await assert.rejects(
        () => client.calculateWorker(cfg),
        /M3 微结构或动力学试算模型需要连接 Python FVM 后端，不支持离线浏览器精简核/,
      );
      await assert.rejects(
        () => client.calculate(cfg),
        /M3 微结构或动力学试算模型需要连接 Python FVM 后端，不支持离线浏览器精简核/,
      );
    }

    // Un-normalized pre-M3 Config omitting microstructureModel/kineticsModel must NOT be falsely rejected
    const preM3 = { ...DEFAULT } as Record<string, unknown>;
    delete preM3.microstructureModel;
    delete preM3.kineticsModel;
    await assert.rejects(
      () => client.calculateWorker(preM3 as unknown as typeof DEFAULT),
      /MOCK_WORKER_REACHED/,
    );
    await assert.rejects(
      () => client.calculate(preM3 as unknown as typeof DEFAULT),
      /MOCK_WORKER_REACHED/,
    );
  } finally {
    hooks.deregister();
  }
});

test('M4 opt-in defaults, pre-M4 config hydration, enum/cross-field validators, and kineticScaleSource downgrade', () => {
  assert.equal(DEFAULT.thermalBoundaryMode, 'legacy');
  assert.equal(DEFAULT.substepConservationMode, 'legacy-frozen');
  assert.equal(DEFAULT.textureDensityModel, 'legacy');
  assert.equal(DEFAULT.molarExpansionFlow, false);

  // Pre-M4 saved JSON omitting all 4 M4 keys hydrates cleanly to legacy defaults
  const preM4Raw = { ...DEFAULT } as Record<string, unknown>;
  delete preM4Raw.thermalBoundaryMode;
  delete preM4Raw.substepConservationMode;
  delete preM4Raw.textureDensityModel;
  delete preM4Raw.molarExpansionFlow;
  const hydrated = validateConfig(preM4Raw);
  assert.equal(hydrated.thermalBoundaryMode, 'legacy');
  assert.equal(hydrated.substepConservationMode, 'legacy-frozen');
  assert.equal(hydrated.textureDensityModel, 'legacy');
  assert.equal(hydrated.molarExpansionFlow, false);

  // All frozen M4 enum literals and valid combinations validate cleanly
  for (const tb of ['legacy', 'danckwerts-pid'] as const) {
    assert.equal(validateConfig({ ...DEFAULT, thermalBoundaryMode: tb }).thermalBoundaryMode, tb);
  }
  for (const ss of ['legacy-frozen', 'reconcile-outlet', 'pfr-damped'] as const) {
    assert.equal(validateConfig({ ...DEFAULT, substepConservationMode: ss }).substepConservationMode, ss);
  }
  const texCfg = validateConfig({
    ...DEFAULT,
    textureDensityCoupling: true,
    textureDensityModel: 'zhang2002-h2-ch4',
  });
  assert.equal(texCfg.textureDensityCoupling, true);
  assert.equal(texCfg.textureDensityModel, 'zhang2002-h2-ch4');

  const stefanMethane = validateConfig({ ...DEFAULT, molarExpansionFlow: true });
  assert.equal(stefanMethane.molarExpansionFlow, true);
  const stefanPropane = validateConfig({ ...DEFAULT, gas: 'propane', molarExpansionFlow: true });
  assert.equal(stefanPropane.molarExpansionFlow, true);

  // Invalid enums and non-boolean molarExpansionFlow are rejected
  assert.throws(
    () => validateConfig({ ...DEFAULT, thermalBoundaryMode: 'dirichlet' as unknown as ThermalBoundaryMode }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, substepConservationMode: 'exact' as unknown as SubstepConservationMode }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, textureDensityModel: 'zhang2002-legacy' as unknown as TextureDensityModel }),
    /不支持的选项/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, molarExpansionFlow: 'yes' as unknown as boolean }),
    /布尔值/,
  );

  // Cross-field validators (1:1 parity with backend/cvi_sim/config.py)
  assert.throws(
    () => validateConfig({ ...DEFAULT, thermalBoundaryMode: 'danckwerts-pid', solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, thermalBoundaryMode: 'danckwerts-pid', couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, substepConservationMode: 'reconcile-outlet', solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, substepConservationMode: 'pfr-damped', couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, textureDensityModel: 'zhang2002-h2-ch4', textureDensityCoupling: false }),
    /textureDensityCoupling/,
  );
  assert.throws(
    () => validateConfig({
      ...DEFAULT,
      textureDensityModel: 'zhang2002-h2-ch4',
      textureDensityCoupling: true,
      solverEngine: 'openfoam-cantera',
    }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({
      ...DEFAULT,
      textureDensityModel: 'zhang2002-h2-ch4',
      textureDensityCoupling: true,
      couplingMode: 'two-scale',
      layout: 'stack',
    }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({
      ...DEFAULT,
      textureDensityModel: 'zhang2002-h2-ch4',
      textureDensityCoupling: true,
      gas: 'propane',
    }),
    /甲烷/,
  );
  assert.throws(
    () => validateConfig({
      ...DEFAULT,
      textureDensityModel: 'zhang2002-h2-ch4',
      textureDensityCoupling: true,
      hydrogenSiteSaturation: true,
    }),
    /不能叠加/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, molarExpansionFlow: true, solverEngine: 'openfoam-cantera' }),
    /Python FVM/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, molarExpansionFlow: true, couplingMode: 'two-scale', layout: 'stack' }),
    /双向耦合/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, molarExpansionFlow: true, mechanismYaml: 'description: custom' }),
    /Cantera/,
  );

  // English error localization check (zero CJK)
  withLocale('en', () => {
    const checkEnThrows = (input: Record<string, unknown>, pattern: RegExp) => {
      assert.throws(
        () => validateConfig(input),
        err => {
          assert.ok(err instanceof Error);
          assert.equal(/[\u4e00-\u9fff]/.test(err.message), false, `Unexpected CJK in en error: ${err.message}`);
          return pattern.test(err.message);
        },
      );
    };
    checkEnThrows({ ...DEFAULT, thermalBoundaryMode: 'danckwerts-pid', solverEngine: 'openfoam-cantera' }, /thermal boundary.*Python FVM/i);
    checkEnThrows({ ...DEFAULT, substepConservationMode: 'pfr-damped', couplingMode: 'two-scale', layout: 'stack' }, /sub-step.*Python FVM/i);
    checkEnThrows({ ...DEFAULT, textureDensityModel: 'zhang2002-h2-ch4' }, /textureDensityCoupling/i);
    checkEnThrows({ ...DEFAULT, textureDensityModel: 'zhang2002-h2-ch4', textureDensityCoupling: true, gas: 'propane' }, /methane/i);
    checkEnThrows({ ...DEFAULT, molarExpansionFlow: true, mechanismYaml: 'description: custom' }, /Cantera/i);
  });

  // Any non-default M4 option downgrades calibrated/multi-calibrated -> manual while preserving nominal
  const calibratedBase = {
    ...DEFAULT,
    kineticScale: 1.25,
    kineticScaleSource: 'calibrated' as const,
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  };
  assert.equal(validateConfig(calibratedBase).kineticScaleSource, 'calibrated');
  for (const source of ['calibrated', 'multi-calibrated'] as const) {
    assert.equal(
      validateConfig({ ...calibratedBase, kineticScaleSource: source, thermalBoundaryMode: 'danckwerts-pid' }).kineticScaleSource,
      'manual',
    );
    assert.equal(
      validateConfig({ ...calibratedBase, kineticScaleSource: source, substepConservationMode: 'reconcile-outlet' }).kineticScaleSource,
      'manual',
    );
    assert.equal(
      validateConfig({ ...calibratedBase, kineticScaleSource: source, substepConservationMode: 'pfr-damped' }).kineticScaleSource,
      'manual',
    );
    assert.equal(
      validateConfig({
        ...calibratedBase,
        kineticScaleSource: source,
        textureDensityCoupling: true,
        textureDensityModel: 'zhang2002-h2-ch4',
      }).kineticScaleSource,
      'manual',
    );
    assert.equal(
      validateConfig({ ...calibratedBase, kineticScaleSource: source, molarExpansionFlow: true }).kineticScaleSource,
      'manual',
    );
  }
  assert.equal(
    validateConfig({ ...DEFAULT, kineticScaleSource: 'nominal', thermalBoundaryMode: 'danckwerts-pid' }).kineticScaleSource,
    'nominal',
  );
  assert.equal(
    validateConfig({ ...DEFAULT, kineticScaleSource: 'nominal', molarExpansionFlow: true }).kineticScaleSource,
    'nominal',
  );
});

test('M4 offline refusal rejects all non-default M4 options in calculateWorker and calculate while allowing pre-M4 configs', async () => {
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker { postMessage(msg) { this.onmessage?.({ data: { id: msg.id, error: "MOCK_WORKER_REACHED" } }); } }',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const client = await import('../src/simulation-client.ts');
    const m4Cases = [
      validateConfig({ ...DEFAULT, thermalBoundaryMode: 'danckwerts-pid' }),
      validateConfig({ ...DEFAULT, substepConservationMode: 'reconcile-outlet' }),
      validateConfig({ ...DEFAULT, substepConservationMode: 'pfr-damped' }),
      validateConfig({ ...DEFAULT, textureDensityCoupling: true, textureDensityModel: 'zhang2002-h2-ch4' }),
      validateConfig({ ...DEFAULT, molarExpansionFlow: true }),
    ];

    setLocale('zh-CN');
    for (const cfg of m4Cases) {
      await assert.rejects(
        () => client.calculateWorker(cfg),
        /M4 可选物理试算选项.*需要连接 Python FVM 后端，不支持离线浏览器精简核/,
      );
      await assert.rejects(
        () => client.calculate(cfg),
        /M4 可选物理试算选项.*需要连接 Python FVM 后端，不支持离线浏览器精简核/,
      );
    }

    setLocale('en');
    for (const cfg of m4Cases) {
      await assert.rejects(
        () => client.calculateWorker(cfg),
        err => {
          assert.ok(err instanceof Error);
          assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
          return /M4 opt-in physics.*Python FVM/i.test(err.message);
        },
      );
      await assert.rejects(
        () => client.calculate(cfg),
        err => {
          assert.ok(err instanceof Error);
          assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
          return /M4 opt-in physics.*Python FVM/i.test(err.message);
        },
      );
    }

    // Un-normalized pre-M4 Config omitting all 4 M4 keys must NOT be falsely rejected
    const preM4 = { ...DEFAULT } as Record<string, unknown>;
    delete preM4.thermalBoundaryMode;
    delete preM4.substepConservationMode;
    delete preM4.textureDensityModel;
    delete preM4.molarExpansionFlow;
    await assert.rejects(
      () => client.calculateWorker(preM4 as unknown as typeof DEFAULT),
      /MOCK_WORKER_REACHED/,
    );
    await assert.rejects(
      () => client.calculate(preM4 as unknown as typeof DEFAULT),
      /MOCK_WORKER_REACHED/,
    );
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }
});

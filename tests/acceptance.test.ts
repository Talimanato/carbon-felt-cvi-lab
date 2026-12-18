import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { resolve } from 'node:path';
import { after, before, test } from 'node:test';
import { setLocale, withLocale } from '../src/i18n.ts';
import { en } from '../src/locales/en.ts';
import { zhCN } from '../src/locales/zh-CN.ts';
import {
  CURRENT_KINETIC_MODEL_VERSION,
  DEFAULT,
  EXTENDED_TP_KINETICS_MODELS,
  HIGH_T_METHANE_KINETICS_MODELS,
  METHANE_KINETICS_MODELS,
  PROPANE_KINETICS_MODELS,
  hasNonDefaultM10Options,
  isExtendedTpKinetics,
  isHighTempMethaneKinetics,
  isKineticsModelCompatibleWithGas,
  pressureBoundsForKinetics,
  simulate,
  temperatureBoundsForKinetics,
  validateConfig,
  type AxialWallProfileDiagnostics,
  type AxialWallProfileMode,
  type BlindDatasetRunResult,
  type BlindPresetRunRow,
  type BoundaryAudit,
  type BuoyancyDiagnostics,
  type BuoyancyMode,
  type DualScaleDiagnostics,
  type KineticsModel,
  type MicrostructureModel,
  type OvercoatDiagnostics,
  type OvercoatModel,
  type SpeciesConvergenceStep,
  type SpeciesConvergenceSummary,
  type WallReactionMode,
} from '../src/model.ts';
import {
  RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION,
  RECOMMENDED_INLET_VELOCITY_MS,
  auditSummary,
  axialWallProfileModeOptions,
  blindCatalogSummary,
  blindGapLedgerHtml,
  blindPresetLabel,
  blindValidationResultsHtml,
  boundaryAuditSummary,
  buoyancyModeOptions,
  datasetHasDomainBoundary,
  datasetIsPilotLargeTube,
  datasetIsSameLabExtension,
  datasetPrecursorGas,
  fiberOrientationOptions,
  formatAxialWallProfilePts,
  formatBenchmarkInterpretation,
  formatBoundaryWarnings,
  formatSolverWarnings,
  formatValidationAccuracy,
  formatValidationIssues,
  inletVelocityOnModeSwitch,
  isM7KineticsModel,
  isM7MicrostructureModel,
  isM8KineticsModel,
  isM8MicrostructureModel,
  isM9KineticsModel,
  isPresetMethaneCompatible,
  isPresetPropaneCompatible,
  kineticsModelOptions,
  microstructureModelOptions,
  normalizeBlindCatalog,
  normalizeBlindCatalogResponse,
  overcoatModelOptions,
  parseAxialWallProfileMode,
  parseAxialWallProfilePtsText,
  parseBuoyancyMode,
  parseFiberOrientation,
  parseKineticsModel,
  parseMicrostructureModel,
  parseOvercoatModel,
  parseSiteModel,
  parseSubstepConservationMode,
  parseTextureDensityModel,
  parseThermalBoundaryMode,
  parseWallReactionMode,
  siteModelOptions,
  speciesConvergenceStepTable,
  speciesMetricLabel,
  speciesRelaxationOnModeSwitch,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  validationTable,
  wallReactionModeOptions,
  type BlindCatalogDataset,
  type Matrix,
} from '../src/ui/acceptance.ts';
import { sweepBoundsForParameter, sweepPanel } from '../src/ui/results.ts';
import { generateEngineeringReportHtml } from '../src/ui/report.ts';
import {
  auditCampaignDraft,
  renderCampaignFitSummary,
  renderCampaignPreflightHtml,
} from '../src/ui/campaign-audit.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));
import { meshStudyTable, type MeshStudy } from '../src/ui/mesh-study.ts';

test('journal transfer shows errors independently of the fixed scorecard', () => {
  const source = { paper: 'Li <2008>', doi: '10.1016/j.compscitech.2007.07.007', knownGap: '单件切片' };
  const catalog = { quantitativeCases: [], li2008Source: source };
  const stats = { rmseGcm3: 0.1971, maxAbsErrorGcm3: 0.2984 };
  const point = { targetDensityGcm3: 0.987, predictedDensityGcm3: 0.689 };
  const html = validationTable(catalog, { ...catalog, li2008Transfer: {
    source, macroSteps: 8, boundary: 'sealed-2mm', cases: [{
      fiberVolumeFractionPct: 7.1,
      flowSLM: 0.315918, inletAreaMm2: 263.89, hotEquivalentVelocityMS: 0.45, speciesIterations: 16,
      audit: { carbonImbalancePct: 1.177, carbonLimitPct: 1 },
      curve: { ...stats, points: [{ ...point, timeHours: 30 }] },
      profiles: [{ ...stats, timeHours: 30, topMinusBottom: { targetGcm3: 0.0835, predictedGcm3: -0.1329 },
        points: [{ ...point, layer: 4, depthMm: 5 }] }],
    }],
  } });
  assert.match(html, /跨工况复核，不计分/);
  assert.match(html, /8 宏步 · 组分迭代 16 次/);
  assert.match(html, /等温封端 · 2 mm[\s\S]*0\.3159 SLM[\s\S]*263\.9 mm²[\s\S]*0\.450 m\/s/);
  assert.match(html, /顶段 − 底段[\s\S]*\+0\.0835[\s\S]*-0\.1329/);
  assert.match(html, /累计碳差 1\.177% 超过 1% 限值/);
  assert.match(html, /30 h 剖面[\s\S]*0\.197[\s\S]*第 4 段 · 5 mm/);
  assert.doesNotMatch(html, /<2008>|score-cell|达标/);
  assert.doesNotMatch(validationTable(catalog), /0\.197/);
});

test('coverage separates repeated sources and radial points from unscored observations', () => {
  const row = { id: 'a', paper: 'Li', knownGap: '', target: { finalTotalPorosityPct: 20, radialDensityGcm3: [{}, {}] } };
  const html = validationTable({
    quantitativeCases: [row, { ...row, id: 'b' }],
    contextualPapers: [{ paper: '<other>', sourceLocation: 'Fig. 1', observations: [{}], use: '混合气' }],
  });
  assert.match(html, /1 篇来源 · 2 个单件代理案例 · 4 个径向测点/);
  assert.match(html, /不计分[\s\S]*1 条记录[\s\S]*Fig. 1 混合气/);
  assert.doesNotMatch(html, /<other>|score-cell/);
});

test('surface model selector preserves both boolean modes and labels local runs as development', () => {
  for (const model of [false, true, 'local'] as const) {
    const selected = siteModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseSiteModel(String(model)), model);
  }
  assert.throws(() => parseSiteModel('unsupported'));
  const html = validationTable({ quantitativeCases: [] }, { quantitativeCases: [], hydrogenSiteSaturation: 'local' });
  assert.match(html, /局部温氢饱和.*不计入固定验收/);
  assert.doesNotMatch(html, /CVI-7/);
});

test('experimental profiles compare measured radii and contrast without claiming acceptance', () => {
  const metric = { value: 0.08, limit: 0.1, stretch: 0.05, passed: true };
  const run: Matrix = {
    hydrogenSiteSaturation: true,
    developmentMetrics: {
      meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric,
    },
    quantitativeCases: [{
      id: 'Li', knownGap: '', target: { finalTotalPorosityPct: 30, radialDensityGcm3: [{}, {}] },
      prediction: { finalPorosityPct: 14, radialDensityProfile: [
        { radiusMm: 5, targetDensityGcm3: 1.55, predictedDensityGcm3: 1.56, densityErrorGcm3: 0.01 },
        { radiusMm: 15, targetDensityGcm3: 1.35, predictedDensityGcm3: 1.46, densityErrorGcm3: 0.11 },
      ] },
    }],
  };
  const html = validationTable(run, run, 'standard');
  assert.match(html, /样本内试算/);
  assert.match(html, /不计入固定验收/);
  assert.doesNotMatch(html, /CVI-7/);
  assert.match(html, /15\.0 mm/);
  assert.match(html, /\+0\.110/);
  assert.match(html, /内 − 外[\s\S]*\+0\.200[\s\S]*\+0\.100[\s\S]*-0\.100/);
});

test('unavailable carbon balance is not displayed as passing', () => {
  const audit = { carbonLimitPct: 1, carbonImbalancePct: null, carbonImbalanceG: 0,
    maxFlowImbalancePct: 0, solidInventoryDefectG: 0, maxAbsEnergyEquationDefectW: 0 };
  assert.doesNotMatch(auditSummary(audit), /达标/);
  assert.match(auditSummary({...audit, carbonImbalancePct: 1.01}), /超限/);
  assert.match(auditSummary({...audit, carbonImbalancePct: 1}), /达标/);
});

test('only the fixed run shows targets; radial failure is distinct from endpoint error', () => {
  const catalog: Matrix = { quantitativeCases: [{
    id: 'Li', knownGap: '<image>', target: { finalTotalPorosityPct: 30, radialDensityGcm3: [{}] },
    prediction: { finalPorosityPct: 31, audit: { carbonImbalancePct: 0.00335, carbonImbalanceG: 0.01,
      maxFlowImbalancePct: 0.1, solidInventoryDefectG: 0, maxAbsEnergyEquationDefectW: 0 } },
    error: { densityGainRelativePct: -3.71, radialRmsDensityErrorGcm3: 0.285, transientMeanAbsDensityGainRelativePct: null },
  }] };
  const metric = { value: 4, limit: 10, stretch: 5, passed: true };
  const run = { ...catalog, scorecard: {protocol: 'CVI-7/1', metrics: {
    meanGainPct: metric, worstEndpointPct: metric,
    worstCarbonPct: { value: null, limit: 1, stretch: 0.1, passed: null },
    worstRadialRMSE: { value: 0.285, limit: 0.1, stretch: 0.05, passed: false },
  }} };
  const html = validationTable(catalog, run, 'standard');
  assert.match(html, /2 \/ 4 达标/);
  assert.match(html, /径向超限/);
  assert.match(html, /0\.0034%/);
  assert.match(html, /缺数据/);
  assert.doesNotMatch(html, /端点超限|<image>/);
  assert.doesNotMatch(validationTable(catalog, catalog, 'fast'), /达标|score-cell/);
});

test('auditSummary handles isothermal null energy defect, instantaneous carbon, and species convergence pass', () => {
  const convergedSummary: SpeciesConvergenceSummary = {
    mode: 'adaptive',
    rtol: 1e-3,
    maxIterationsLimit: 40,
    relaxation: 0.8,
    speciesConverged: true,
    evaluatedSteps: 8,
    convergedSteps: 8,
    failedSteps: 0,
    noReactionSteps: 0,
    skippedSteps: 0,
    firstFailureTimeHours: null,
    firstFailureReason: null,
    maxIterations: 14,
    minIterations: 8,
    totalIterations: 88,
    maxUpdateNorm: 0.412,
    maxDepositionChange: 0.295,
    worstSpecies: 'ethylene',
    stopReasons: ['converged'],
  };
  const html = auditSummary({
    carbonLimitPct: 1,
    carbonImbalancePct: 0.32,
    maxInstantaneousCarbonImbalancePct: 0.0045,
    carbonImbalanceG: 0.012,
    maxFlowImbalancePct: 0.02,
    solidInventoryDefectG: 1e-12,
    maxAbsEnergyEquationDefectW: null,
    speciesConvergence: convergedSummary,
  });
  assert.match(html, /—（等温）/);
  assert.match(html, /最大瞬时气相碳差[\s\S]*0\.00450%/);
  assert.match(html, /组分自适应收敛（最大 14 \/ 总 88 次）/);
  assert.match(html, /自适应 \(rtol 0\.001, ω=0\.8\)/);
  assert.match(html, /乙烯 C₂H₄/);
  assert.match(html, /0\.412/);
  assert.doesNotMatch(html, /audit-warn/);
});

test('auditSummary surfaces species convergence failures prominently and never shows passing state', () => {
  const failedSummary: SpeciesConvergenceSummary = {
    mode: 'adaptive',
    rtol: 1e-3,
    maxIterationsLimit: 20,
    relaxation: 1,
    speciesConverged: false,
    evaluatedSteps: 8,
    convergedSteps: 6,
    failedSteps: 2,
    noReactionSteps: 0,
    skippedSteps: 0,
    firstFailureTimeHours: 15,
    firstFailureReason: 'max_iterations',
    maxIterations: 20,
    minIterations: 9,
    totalIterations: 112,
    maxUpdateNorm: 4.82,
    maxDepositionChange: 3.15,
    worstSpecies: 'hydrogen',
    stopReasons: ['converged', 'max_iterations'],
  };
  const html = auditSummary({
    carbonLimitPct: 1,
    carbonImbalancePct: 0.2,
    maxInstantaneousCarbonImbalancePct: 0.01,
    carbonImbalanceG: 0.008,
    maxFlowImbalancePct: 0.01,
    solidInventoryDefectG: 0,
    maxAbsEnergyEquationDefectW: 0.01,
    speciesConvergence: failedSummary,
  });
  assert.match(html, /class="audit-warn"[\s\S]*组分未收敛 · 失败 2 \/ 8 步 · 首个 15 h · 达到迭代上限 \(max_iterations\)/);
  assert.match(html, /20 \/ 112 次/);
  assert.match(html, /氢气 H₂/);
  assert.doesNotMatch(html, /达标/);

  // Fixed-mode non-finite failure is also strictly flagged
  const fixedNonFinite = auditSummary({
    carbonLimitPct: 1,
    carbonImbalancePct: 0.1,
    carbonImbalanceG: 0.001,
    maxFlowImbalancePct: 0.01,
    solidInventoryDefectG: 0,
    maxAbsEnergyEquationDefectW: null,
    speciesConvergence: {
      ...failedSummary,
      mode: 'fixed',
      failedSteps: 1,
      firstFailureTimeHours: 0,
      firstFailureReason: 'non_finite',
      maxUpdateNorm: null,
      stopReasons: ['non_finite'],
    },
  });
  assert.match(fixedNonFinite, /audit-warn[\s\S]*非有限值 \(non_finite\)/);
  assert.doesNotMatch(fixedNonFinite, /达标/);
});

test('validationTable excludes adaptive trials from CVI-7/1 and surfaces per-case numerical failures', () => {
  const metric = { value: 2.5, limit: 10, stretch: 5, passed: true };
  const failedSpecies: SpeciesConvergenceSummary = {
    mode: 'adaptive',
    rtol: 1e-3,
    maxIterationsLimit: 40,
    relaxation: 1,
    speciesConverged: false,
    evaluatedSteps: 4,
    convergedSteps: 3,
    failedSteps: 1,
    noReactionSteps: 0,
    skippedSteps: 0,
    firstFailureTimeHours: 30,
    firstFailureReason: 'oscillating',
    maxIterations: 40,
    minIterations: 12,
    totalIterations: 84,
    maxUpdateNorm: 6.4,
    maxDepositionChange: 2.9,
    worstSpecies: 'ethylene',
    stopReasons: ['converged', 'oscillating'],
  };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Benzinger-I',
      knownGap: '单件代理',
      target: { finalTotalPorosityPct: 20 },
      prediction: {
        finalPorosityPct: 20.1,
        audit: {
          carbonLimitPct: 1,
          carbonImbalancePct: 0.08,
          maxInstantaneousCarbonImbalancePct: 0.002,
          carbonImbalanceG: 0.002,
          maxFlowImbalancePct: 0.01,
          solidInventoryDefectG: 0,
          maxAbsEnergyEquationDefectW: null,
          speciesConvergence: failedSpecies,
        },
      },
      error: { densityGainRelativePct: 0.5, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
  };
  const adaptiveRun: Matrix = {
    ...catalog,
    speciesConvergenceMode: 'adaptive',
    speciesRtol: 1e-3,
    speciesMaxIterations: 40,
    speciesRelaxation: 0.7,
    // Even if a scorecard were present, UI must never render CVI-7/1 on an adaptive run
    scorecard: {
      protocol: 'CVI-7/1',
      metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
    },
    developmentMetrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
  };
  const html = validationTable(catalog, adaptiveRun, 'standard');
  assert.match(html, /class="audit-warn"[\s\S]*非线性自适应组分收敛试算[\s\S]*ω=0\.7[\s\S]*不计入固定验收/);
  assert.match(html, /自适应试算/);
  assert.doesNotMatch(html, /CVI-7/);
  assert.match(html, /存在 1 个基准案例组分未收敛/);
  assert.match(html, /存在组分未收敛 · 不可采信/);
  assert.doesNotMatch(html, /data-state="pass"/);
  assert.match(html, /<summary>[\s\S]*Benzinger-I[\s\S]*class="audit-warn">组分未收敛<\/span>/);
  assert.match(html, /失败 1 \/ 4 步 · 首个 30 h · 持续振荡 \(oscillating\)/);
  assert.match(html, /40 \/ 84 次/);

  // Combined site-saturation + adaptive trial label
  const combined = validationTable(catalog, { ...adaptiveRun, hydrogenSiteSaturation: 'local' }, 'standard');
  assert.match(combined, /样本内 \+ 自适应试算/);
  assert.doesNotMatch(combined, /CVI-7/);

  // Fast grid without scorecard still surfaces per-case numerical failure
  const fastHtml = validationTable(catalog, { ...adaptiveRun, developmentMetrics: null, scorecard: null }, 'fast');
  assert.match(fastHtml, /class="audit-warn">组分未收敛<\/span>/);
});

test('transferTable displays adaptive summary and flags numerical failures without hiding behind RMSE', () => {
  const source = { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: '单件切片' };
  const catalog: Matrix = { quantitativeCases: [], li2008Source: source };
  const stats = { rmseGcm3: 0.012, maxAbsErrorGcm3: 0.025 };
  const point = { targetDensityGcm3: 1.0, predictedDensityGcm3: 1.01 };
  const okSummary: SpeciesConvergenceSummary = {
    mode: 'adaptive',
    rtol: 1e-3,
    maxIterationsLimit: 40,
    relaxation: 1,
    speciesConverged: true,
    evaluatedSteps: 8,
    convergedSteps: 8,
    failedSteps: 0,
    noReactionSteps: 0,
    skippedSteps: 0,
    firstFailureTimeHours: null,
    firstFailureReason: null,
    maxIterations: 18,
    minIterations: 10,
    totalIterations: 96,
    maxUpdateNorm: 0.52,
    maxDepositionChange: 0.31,
    worstSpecies: 'ethylene',
    stopReasons: ['converged'],
  };
  const failedSummary: SpeciesConvergenceSummary = {
    ...okSummary,
    speciesConverged: false,
    convergedSteps: 5,
    failedSteps: 3,
    firstFailureTimeHours: 45,
    firstFailureReason: 'diverging',
    maxIterations: 40,
    totalIterations: 164,
    maxUpdateNorm: 142.5,
    stopReasons: ['converged', 'diverging'],
  };
  const html = validationTable(catalog, {
    ...catalog,
    speciesConvergenceMode: 'adaptive',
    li2008Transfer: {
      source,
      macroSteps: 8,
      boundary: 'sealed-2mm',
      speciesConvergenceMode: 'adaptive',
      speciesRtol: 1e-3,
      speciesMaxIterations: 40,
      speciesRelaxation: 0.7,
      cases: [
        {
          fiberVolumeFractionPct: 7.1,
          speciesIterations: 18,
          speciesConvergence: okSummary,
          audit: { carbonImbalancePct: 0.52, carbonLimitPct: 1 },
          curve: { ...stats, points: [{ ...point, timeHours: 30 }] },
          profiles: [],
        },
        {
          fiberVolumeFractionPct: 14.2,
          speciesIterations: 40,
          speciesConvergence: failedSummary,
          audit: { carbonImbalancePct: 0.85, carbonLimitPct: 1 },
          curve: { ...stats, points: [{ ...point, timeHours: 30 }] },
          profiles: [{ ...stats, timeHours: 90, points: [{ ...point, layer: 1, depthMm: 5 }] }],
        },
      ],
    },
  });
  assert.match(html, /8 宏步 · 自适应（最大 40 \/ 总 260 次）/);
  assert.match(html, /ω=0\.7/);
  assert.match(html, /14\.2% 组分未收敛 · 失败 3 \/ 8 步 · 首个 45 h · 发散 \(diverging\)/);
  assert.match(html, /RMSE 不可采信/);
  assert.match(html, /纤维 14\.2% · 均密度[\s\S]*class="audit-warn">组分未收敛<\/span><b>0\.012<\/b>/);
  assert.doesNotMatch(html, /达标/);
});

test('speciesConvergenceStepTable highlights failed steps and engineering report reflects adaptive mode', () => {
  const steps: SpeciesConvergenceStep[] = [
    {
      stepIndex: 0,
      timeHours: 0,
      mode: 'adaptive',
      iterations: 11,
      converged: true,
      stopReason: 'converged',
      worstSpecies: 'ethylene',
      worstMetric: 'ethylene',
      updateNorm: 0.45,
      speciesUpdateNorm: 0.45,
      depositionChange: 0.22,
      depositionIntegralChange: 0.08,
      linearResidualMax: 1e-15,
      instantaneousCarbonImbalancePct: 0.0002,
    },
    {
      stepIndex: 1,
      timeHours: 15,
      mode: 'adaptive',
      iterations: 40,
      converged: false,
      stopReason: 'oscillating',
      worstSpecies: 'pah',
      worstMetric: 'depositionField',
      updateNorm: 3.12,
      speciesUpdateNorm: 2.1,
      depositionChange: 3.12,
      depositionIntegralChange: 0.4,
      linearResidualMax: 1e-15,
      instantaneousCarbonImbalancePct: 0.001,
    },
    {
      stepIndex: 2,
      timeHours: 30,
      mode: 'adaptive',
      iterations: 0,
      converged: null,
      stopReason: 'skipped',
      worstSpecies: null,
      worstMetric: null,
      updateNorm: null,
      speciesUpdateNorm: null,
      depositionChange: null,
      depositionIntegralChange: null,
      linearResidualMax: null,
      instantaneousCarbonImbalancePct: null,
    },
  ];
  const tableHtml = speciesConvergenceStepTable(steps);
  assert.match(tableHtml, /class="table-wrap"/);
  assert.match(tableHtml, /<tr class="audit-warn">[\s\S]*持续振荡 \(oscillating\)/);
  assert.equal((tableHtml.match(/class="audit-warn"/g) ?? []).length, 1);
  assert.match(tableHtml, /跳过求解 \(skipped\)/);

  const sim = simulate({ ...DEFAULT, speciesConvergenceMode: 'adaptive', speciesRtol: 5e-4, speciesMaxIterations: 32, speciesRelaxation: 0.8 });
  sim.diagnostics = {
    pressureDropPa: 0.02,
    massImbalancePct: 0.01,
    reynolds: 1.5,
    carbonEfficiencyPct: 50,
    meanThiele: 0.3,
    maxThiele: 0.5,
    crustingRatio: 1.1,
    feltMeanTempC: 1050,
    feltDeltaTempC: 5,
    thermalPowerKw: 2.5,
    emPowerKw: 0,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    finalMeanDensity: 0.4,
    finalUniformity: 90,
    finalGainG: 100,
    finalPorosityPct: 80,
    converged: false,
    numericalAudit: {
      carbonLimitPct: 1,
      carbonImbalancePct: 0.25,
      maxInstantaneousCarbonImbalancePct: 0.001,
      carbonImbalanceG: 0.02,
      maxFlowImbalancePct: 0.01,
      solidInventoryDefectG: 0,
      maxAbsEnergyEquationDefectW: null,
      speciesConvergence: {
        mode: 'adaptive',
        rtol: 5e-4,
        maxIterationsLimit: 32,
        relaxation: 0.8,
        speciesConverged: false,
        evaluatedSteps: 4,
        convergedSteps: 3,
        failedSteps: 1,
        noReactionSteps: 0,
        skippedSteps: 0,
        firstFailureTimeHours: 25,
        firstFailureReason: 'max_iterations',
        maxIterations: 32,
        minIterations: 8,
        totalIterations: 66,
        maxUpdateNorm: 2.4,
        maxDepositionChange: 1.7,
        worstSpecies: 'ethylene',
        stopReasons: ['converged', 'max_iterations'],
      },
    },
  };
  const reportHtml = generateEngineeringReportHtml(sim, 0);
  assert.match(reportHtml, /非线性自适应组分收敛试算：相对容差 rtol = 0\.0005，单宏步上限 32 次，滞后欠松弛系数 ω = 0\.8/);
  assert.match(reportHtml, /组分未收敛（数值检查未通过）/);
  assert.match(reportHtml, /—（等温）/);
});

test('meshStudyTable surfaces species-convergence-failed status with audit-warn instead of undefined', () => {
  const grids: MeshStudy['grids'] = [
    { resolution: 'fast', shape: [16, 12], cellCount: 192, flowBalancePassed: true, meanDensity: 0.72, uniformity: 88.1, crustingRatio: 1.12 },
    { resolution: 'standard', shape: [24, 18], cellCount: 432, flowBalancePassed: true, meanDensity: 0.74, uniformity: 87.5, crustingRatio: 1.15 },
    { resolution: 'fine', shape: [36, 26], cellCount: 936, flowBalancePassed: true, meanDensity: 0.75, uniformity: 87.2, crustingRatio: 1.16 },
  ];
  const failedHtml = meshStudyTable({
    grids,
    metrics: {
      meanDensity: { status: 'species-convergence-failed' },
      uniformity: { status: 'species-convergence-failed' },
      crustingRatio: { status: 'species-convergence-failed' },
    },
  });
  assert.match(failedHtml, /class="audit-warn"[\s\S]*Richardson GCI 不可用/);
  assert.match(failedHtml, /<td class="audit-warn">组分未收敛，无法估计<\/td>/);
  assert.doesNotMatch(failedHtml, /undefined/);
});

test('UI mode-switch relaxation prefill recommends 0.7 on fixed->adaptive while preserving explicit 1.0 and resetting on adaptive->fixed', () => {
  assert.equal(DEFAULT.speciesRelaxation, 1);
  assert.equal(RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION, 0.7);

  // Interactive fixed -> adaptive prefills 0.7 when relaxation is at the fixed-mode value 1
  assert.equal(speciesRelaxationOnModeSwitch('fixed', 'adaptive', 1), 0.7);
  assert.equal(speciesRelaxationOnModeSwitch('fixed', 'adaptive', 1.0), 0.7);
  // Does not overwrite an already customized non-1 relaxation or an adaptive->adaptive event (e.g. loaded JSON with 1.0)
  assert.equal(speciesRelaxationOnModeSwitch('fixed', 'adaptive', 0.85), null);
  assert.equal(speciesRelaxationOnModeSwitch('adaptive', 'adaptive', 1), null);
  // Switching back to fixed always resets relaxation cleanly to 1 so validation never traps the user
  assert.equal(speciesRelaxationOnModeSwitch('adaptive', 'fixed', 0.7), 1);
  assert.equal(speciesRelaxationOnModeSwitch('adaptive', 'fixed', 0.1), 1);
  assert.equal(speciesRelaxationOnModeSwitch('adaptive', 'fixed', Number.NaN), 1);

  // Verify both solver panel and credibility benchmark panel expose the recommended label and mode-switch wiring
  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');

  assert.ok(workbench.includes("'solver.speciesRelax'"));
  assert.ok(workbench.includes("'species-convergence-mode'"));
  assert.ok(studies.includes("t('solver.speciesRelax')"));
  assert.ok(zhCN['solver.speciesRelax'].includes('滞后欠松弛 ω（推荐 0.7）'));
  assert.ok(en['solver.speciesRelax'].includes('0.7'));
  assert.ok(studies.includes('id="matrix-species-mode"'));
  assert.ok(studies.includes('speciesRelaxationOnModeSwitch('));
  assert.ok(main.includes('speciesRelaxationOnModeSwitch('));
  // Loading saved config JSON goes through applyConfigState/setForm, never triggering the mode-switch prefill
  const applyStart = main.indexOf('function applyConfigState(');
  const onFormStart = main.indexOf('function onFormChanged(');
  assert.ok(applyStart > 0 && onFormStart > applyStart);
  assert.equal(main.slice(applyStart, onFormStart).includes('speciesRelaxationOnModeSwitch'), false);
});

function sampleBoundaryAudit(overrides?: Partial<BoundaryAudit>): BoundaryAudit {
  return {
    slmStandard: {
      temperatureK: 273.15,
      pressureKpa: 101.325,
      gasConstantJMolK: 8.314462618,
      molarVolumeLPerMol: 22.41397,
    },
    controlMode: 'flow',
    inletVelocityTemperatureBasis: 'hot-setpoint',
    inletAreaBasis: 'open-grid',
    route: 'bottom',
    solverModeUsed: 'axisymmetric',
    isothermal: false,
    geometry: {
      nominalApertureBasis: 'annular-band r=21.0±1.0mm',
      nominalApertureAreaMm2: 263.8938,
      unoccludedGridAreaMm2: 246.664,
      openGridAreaMm2: 246.664,
      outletOpenGridAreaMm2: 246.664,
      inletCellCount: 3,
      outletCellCount: 3,
      inletRegionCounts: { GAS: 3 },
      openVsNominalAreaPct: -6.529,
      occludedAreaFraction: 0.0,
      blockageStatus: 'open',
      inletFallbackRelocated: false,
    },
    thermalState: {
      setpointTempK: 1368.0,
      inletTempMeanK: 300.0,
      inletTempMinK: 300.0,
      inletTempMaxK: 300.0,
      inletTempHarmonicK: 300.0,
      outletTempMeanK: 1365.4,
      inletTempUniform: true,
    },
    flowAndVelocity: {
      specifiedFlowSlm: 0.846,
      specifiedVelocityMs: null,
      effectiveFlowSlm: 0.846,
      actualInletVelocityMs: 0.2827,
      hotEquivalentVelocityOpenGridMs: 1.2892,
      hotEquivalentVelocityNominalMs: 1.205,
      hotToActualVelocityRatio: 4.56,
    },
    fluxConservation: {
      analyticalMolarFlowMolS: 0.00062907,
      analyticalCarbonMolarFlowMolS: 0.00062907,
      analyticalMassFlowKgS: 1.0092e-5,
      discreteFlowMassInflowKgS: 1.0092e-5,
      discreteFlowMassRelErrPct: 0.0,
      discreteFlowVolumetricInflowM3S: 6.974e-5,
      discreteSpeciesVolumetricInflowM3S: 6.974e-5,
      flowVsSpeciesInletVolRelDiffPct: 0.083,
      discreteSpeciesCarbonInflowMolS: 0.00062907,
      discreteSpeciesCarbonRelErrPct: 0.0,
      outletNormalVolumetricOutflowM3S: 2.59e-4,
      outletNetDivergenceOutflowM3S: 3.18e-4,
      outletTangentialFlowFractionPct: 18.51,
    },
    warnings: ['出口切向流占比 18.51% 超过 10% <warn>'],
    ...overrides,
  };
}

test('boundaryAuditSummary renders STP basis, areas, T_in vs T_set, u_in vs u_hot, flux errors, and audit-warn callouts', () => {
  assert.equal(boundaryAuditSummary(null), '');
  assert.equal(boundaryAuditSummary(undefined), '');

  const audit = sampleBoundaryAudit({
    geometry: {
      ...sampleBoundaryAudit().geometry,
      occludedAreaFraction: 0.36,
      blockageStatus: 'partially-occluded',
    },
  });
  const html = boundaryAuditSummary(audit);
  assert.match(html, /标准总流量 SLM（273\.15 K \/ 101\.325 kPa/);
  assert.match(html, /8\.314462618/);
  assert.match(html, /263\.89 \/ 246\.66 mm² \(-6\.53%\)/);
  assert.match(html, /36\.0% · 部分遮挡 \(partially-occluded\)/);
  assert.match(html, /3 \/ 3（GAS:3）/);
  assert.match(html, /300\.0 K \/ 1368\.0 K/);
  assert.match(html, /0\.2827 \/ 1\.2892 m\/s（名义 1\.2050 m\/s） · 4\.56×/);
  assert.match(html, /0\.8460 SLM（指定 0\.8460 SLM）/);
  assert.match(html, /解析 \/ 离散质量入流误差/);
  assert.match(html, /解析 \/ 离散碳摩尔入流误差/);
  assert.match(html, /流场 vs 组分入口体积通量差[\s\S]*class="audit-warn">\+0\.083%/);
  assert.match(html, /出口切向流占比[\s\S]*class="audit-warn">18\.51%/);
  assert.match(html, /<p class="audit-warn">出口切向流占比 18\.51% 超过 10% &lt;warn&gt;<\/p>/);
  assert.doesNotMatch(html, /<warn>|达标/);

  // Clean unoccluded velocity-controlled audit produces zero warnings and displays both bases
  const cleanVelocity = sampleBoundaryAudit({
    controlMode: 'velocity',
    inletVelocityTemperatureBasis: 'hot-setpoint',
    inletAreaBasis: 'open-grid',
    isothermal: true,
    geometry: {
      ...sampleBoundaryAudit().geometry,
      nominalApertureAreaMm2: 263.8938,
      openGridAreaMm2: 263.8938,
      openVsNominalAreaPct: 0,
      occludedAreaFraction: 0,
      blockageStatus: 'open',
    },
    thermalState: {
      ...sampleBoundaryAudit().thermalState,
      inletTempMeanK: 1368.0,
      inletTempMinK: 1368.0,
      inletTempMaxK: 1368.0,
      inletTempHarmonicK: 1368.0,
    },
    flowAndVelocity: {
      specifiedFlowSlm: null,
      specifiedVelocityMs: 0.45,
      effectiveFlowSlm: 0.3159,
      actualInletVelocityMs: 0.45,
      hotEquivalentVelocityOpenGridMs: 0.45,
      hotEquivalentVelocityNominalMs: 0.45,
      hotToActualVelocityRatio: 1.0,
    },
    fluxConservation: {
      ...sampleBoundaryAudit().fluxConservation,
      flowVsSpeciesInletVolRelDiffPct: 0.0,
      outletTangentialFlowFractionPct: 0.0,
    },
    warnings: [],
  });
  const cleanHtml = boundaryAuditSummary(cleanVelocity);
  assert.match(cleanHtml, /给定入口速度 m\/s · 热态设定温度 · 网格自由开口面积/);
  assert.match(cleanHtml, /1368\.0 K \/ 1368\.0 K（等温）/);
  assert.match(cleanHtml, /0\.3159 SLM（指定 0\.450 m\/s）/);
  assert.doesNotMatch(cleanHtml, /audit-warn/);
});

test('validationTable embeds boundaryAudit in Li 2008 transfer and quantitative cases cleanly', () => {
  const source = { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: '单件切片' };
  const audit = sampleBoundaryAudit();
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: '单件代理',
      target: { finalTotalPorosityPct: 25 },
      prediction: {
        finalPorosityPct: 24.8,
        boundaryAudit: audit,
      },
      error: { densityGainRelativePct: 1.2, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
    li2008Source: source,
  };
  const stats = { rmseGcm3: 0.082, maxAbsErrorGcm3: 0.14 };
  const point = { targetDensityGcm3: 1.0, predictedDensityGcm3: 1.02 };
  const html = validationTable(catalog, {
    ...catalog,
    li2008Transfer: {
      source,
      macroSteps: 8,
      boundary: 'proxy',
      cases: [{
        fiberVolumeFractionPct: 7.1,
        flowSLM: 0.846,
        inletAreaMm2: 246.664,
        hotEquivalentVelocityMS: 1.289,
        speciesIterations: 8,
        boundaryAudit: audit,
        curve: { ...stats, points: [{ ...point, timeHours: 30 }] },
        profiles: [],
      }],
    },
  });
  assert.match(html, /0\.8460 SLM（273\.15 K \/ 101\.325 kPa）/);
  assert.match(html, /纤维 7\.1% · 入口边界核对[\s\S]*class="audit-warn">1 项提示<\/span>/);
  assert.match(html, /出口切向流占比[\s\S]*18\.51%/);
  assert.doesNotMatch(html, /达标|score-cell/);
});

test('engineering report handles velocity mode (flow === null) null-safely and includes boundaryAuditSummary', () => {
  const velCfg = validateConfig({
    inletControlMode: 'velocity',
    inletVelocityMs: 0.45,
    inletVelocityTemperatureBasis: 'inlet',
    inletAreaBasis: 'nominal',
    hours: 12,
  });
  const sim = simulate(velCfg);
  const audit = sampleBoundaryAudit({
    controlMode: 'velocity',
    inletVelocityTemperatureBasis: 'inlet',
    inletAreaBasis: 'nominal',
    flowAndVelocity: {
      specifiedFlowSlm: null,
      specifiedVelocityMs: 0.45,
      effectiveFlowSlm: 1.4412,
      actualInletVelocityMs: 0.45,
      hotEquivalentVelocityOpenGridMs: 2.052,
      hotEquivalentVelocityNominalMs: 2.052,
      hotToActualVelocityRatio: 4.56,
    },
  });
  sim.diagnostics = {
    pressureDropPa: 0.05,
    massImbalancePct: 0.01,
    reynolds: 2.1,
    carbonEfficiencyPct: 40,
    meanThiele: 0.25,
    maxThiele: 0.42,
    crustingRatio: 1.08,
    feltMeanTempC: 1050,
    feltDeltaTempC: 4,
    thermalPowerKw: 2.1,
    emPowerKw: 0,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    finalMeanDensity: 0.35,
    finalUniformity: 92,
    finalGainG: 80,
    finalPorosityPct: 82,
    converged: true,
    boundaryAudit: audit,
  };
  const reportHtml = generateEngineeringReportHtml(sim, 0);
  assert.doesNotMatch(reportHtml, /null SLM|undefined|NaN/);
  assert.match(reportHtml, /入口速度控制 \/ 压力[\s\S]*0\.45 m\/s（实际入口温度 · 名义几何面积 · 折算 1\.4412 SLM）/);
  assert.match(reportHtml, /入口边界与通量核对/);
  assert.match(reportHtml, /标准总流量 SLM（273\.15 K \/ 101\.325 kPa/);
  assert.match(reportHtml, /出口切向流占比 18\.51%/);
});

test('M2 UI inlet control mode wiring, STP labels, diagnosticCurves integration, and offline worker refusal', () => {
  assert.equal(RECOMMENDED_INLET_VELOCITY_MS, 0.45);
  assert.equal(inletVelocityOnModeSwitch('velocity', Number.NaN), 0.45);
  assert.equal(inletVelocityOnModeSwitch('velocity', 0), 0.45);
  assert.equal(inletVelocityOnModeSwitch('velocity', 0.8), null);
  assert.equal(inletVelocityOnModeSwitch('flow', Number.NaN), null);

  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const client = readFileSync(resolve(root, 'src/simulation-client.ts'), 'utf8');

  assert.ok(workbench.includes("'process.flowTitle'"));
  assert.ok(workbench.includes("'inlet-control-mode'"));
  assert.ok(workbench.includes("'process.inletControl.flow'"));
  assert.ok(workbench.includes("'process.inletControl.velocity'"));
  assert.ok(workbench.includes("'acceptance.inletTempBasis.hot-setpoint'"));
  assert.ok(workbench.includes("'acceptance.inletTempBasis.inlet'"));
  assert.ok(workbench.includes("'acceptance.inletAreaBasis.open-grid'"));
  assert.ok(workbench.includes("'acceptance.inletAreaBasis.nominal'"));
  assert.ok(zhCN['process.flowTitle'].includes('标准总流量 SLM（273.15 K / 101.325 kPa）'));
  assert.ok(en['process.flowTitle'].includes('273.15 K / 101.325 kPa'));
  assert.ok(zhCN['process.inletControl.flow'].includes('给定标准流量 SLM（默认）'));
  assert.ok(zhCN['process.inletControl.velocity'].includes('给定入口速度 m/s（互斥）'));
  assert.ok(en['process.inletControl.flow'].includes('SLM'));
  assert.ok(en['process.inletControl.velocity'].includes('m/s'));
  assert.ok(zhCN['acceptance.inletTempBasis.hot-setpoint'].includes('热态设定温度'));
  assert.ok(zhCN['acceptance.inletTempBasis.inlet'].includes('实际入口温度'));
  assert.ok(zhCN['acceptance.inletAreaBasis.open-grid'].includes('网格自由开口面积'));
  assert.ok(zhCN['acceptance.inletAreaBasis.nominal'].includes('名义几何面积'));
  assert.ok(en['acceptance.inletTempBasis.hot-setpoint'].length > 0 && en['acceptance.inletTempBasis.inlet'].length > 0);
  assert.ok(en['acceptance.inletAreaBasis.open-grid'].length > 0 && en['acceptance.inletAreaBasis.nominal'].length > 0);

  assert.ok(main.includes('STP_MOLAR_VOLUME_L'));
  assert.ok(main.includes('inletVelocityOnModeSwitch('));
  assert.ok(main.includes('config.flow = null;'));
  assert.ok(main.includes('config.inletVelocityMs = null;'));
  const applyStart = main.indexOf('function applyConfigState(');
  const onFormStart = main.indexOf('function onFormChanged(');
  assert.ok(applyStart > 0 && onFormStart > applyStart);
  assert.equal(main.slice(applyStart, onFormStart).includes('inletVelocityOnModeSwitch'), false);

  assert.ok(studies.includes('boundaryAuditSummary(boundaryAudit)'));
  assert.ok(client.includes("config.inletControlMode === 'velocity'"));
  assert.ok(client.includes("t('client.offline.velocity')"));
  assert.match(zhCN['client.offline.velocity'], /给定入口速度模式 \(velocity\) 需要连接 Python FVM 后端/);
  assert.match(en['client.offline.velocity'], /velocity.*Python FVM/i);
});

test('validationTable treats inletControlMode=velocity runs as trials using developmentMetrics and never CVI-7/1', () => {
  const metric = { value: 3.2, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: '单件代理',
      target: { finalTotalPorosityPct: 25 },
      prediction: { finalPorosityPct: 24.5, boundaryAudit: sampleBoundaryAudit({ controlMode: 'velocity' }) },
      error: { densityGainRelativePct: 2.1, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
  };
  const velocityRun: Matrix = {
    ...catalog,
    inletControlMode: 'velocity',
    scorecard: {
      protocol: 'CVI-7/1',
      metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
    },
    developmentMetrics: {
      meanGainPct: metric,
      worstEndpointPct: metric,
      worstRadialRMSE: { value: 0.04, limit: 0.1, stretch: 0.05, passed: true },
      worstCarbonPct: { value: 0.12, limit: 1, stretch: 0.1, passed: true },
    },
  };
  const html = validationTable(catalog, velocityRun, 'standard');
  assert.match(html, /class="audit-warn"[\s\S]*给定入口速度控制试算（inletControlMode=velocity），不计入固定验收/);
  assert.match(html, /定速入口试算 · 标准网格/);
  assert.match(html, /score-cell/);
  assert.doesNotMatch(html, /CVI-7/);
  assert.doesNotMatch(html, /本次为standard网格试算/);

  const combined = validationTable(catalog, {
    ...velocityRun,
    hydrogenSiteSaturation: 'local',
    speciesConvergenceMode: 'adaptive',
  }, 'standard');
  assert.match(combined, /样本内 \+ 自适应 \+ 定速入口试算/);
  assert.doesNotMatch(combined, /CVI-7/);
});

test('M3 option builders and parsers round-trip frozen pruned literals and reject unknown values', () => {
  for (const model of ['legacy', 'ts-bosanquet', 'rikvold-stell-ts'] as const) {
    const selected = microstructureModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseMicrostructureModel(model), model);
  }
  assert.throws(() => parseMicrostructureModel('unknown'));

  for (const model of ['legacy', 'm3-lh-saturated', 'm3-lh-pathway'] as const) {
    const selected = kineticsModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseKineticsModel(model), model);
  }
  assert.throws(() => parseKineticsModel('m3-lh-autocatalytic'));
  assert.throws(() => parseKineticsModel('m3-lh-surface'));

  for (const orient of ['isotropic', 'planar-xy', 'axial-y', 'cylindrical-radial'] as const) {
    const selected = fiberOrientationOptions(orient).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${orient}" selected`]);
    assert.equal(parseFiberOrientation(orient), orient);
  }
  assert.throws(() => parseFiberOrientation('diagonal'));
});

test('validationTable renders trial banners and never shows CVI-7/1 fixed pass badge for M3 trials', () => {
  const metric = { value: 3.1, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: '单件代理',
      target: { finalTotalPorosityPct: 25 },
      prediction: { finalPorosityPct: 24.5 },
      error: { densityGainRelativePct: 1.5, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
  };
  const fakeFixedScorecard = {
    protocol: 'CVI-7/1',
    metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
  };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.05, limit: 0.1, stretch: 0.05, passed: true },
    worstCarbonPct: { value: 0.15, limit: 1, stretch: 0.1, passed: true },
  };

  // Explicit legacy + isotropic baseline still renders CVI-7/1 fixed acceptance normally
  const legacyHtml = validationTable(catalog, {
    ...catalog,
    microstructureModel: 'legacy',
    kineticsModel: 'legacy',
    fiberOrientation: 'isotropic',
    scorecard: fakeFixedScorecard,
    developmentMetrics: null,
  }, 'standard');
  assert.match(legacyHtml, /CVI-7\/1 · 标准网格/);
  assert.match(legacyHtml, /4 \/ 4 达标/);
  assert.doesNotMatch(legacyHtml, /class="audit-warn"/);

  // M3 microstructure trials (ts-bosanquet and rikvold-stell-ts)
  for (const micro of ['ts-bosanquet', 'rikvold-stell-ts'] as const) {
    const html = validationTable(catalog, {
      ...catalog,
      microstructureModel: micro,
      scorecard: fakeFixedScorecard,
      developmentMetrics: devMetrics,
    }, 'standard');
    assert.match(html, /class="audit-warn"[\s\S]*M3 微结构试算[\s\S]*不计入固定验收，不生成固定协议通过标记/);
    assert.ok(html.includes(micro));
    assert.ok(html.includes(`M3 微结构(${micro})试算 · 标准网格`));
    assert.doesNotMatch(html, /CVI-7/);
  }

  // M3 kinetics trials (m3-lh-saturated and m3-lh-pathway)
  for (const kin of ['m3-lh-saturated', 'm3-lh-pathway'] as const) {
    const html = validationTable(catalog, {
      ...catalog,
      kineticsModel: kin,
      scorecard: fakeFixedScorecard,
      developmentMetrics: devMetrics,
    }, 'standard');
    assert.match(html, /class="audit-warn"[\s\S]*M3 动力学试算[\s\S]*不计入固定验收，不生成固定协议通过标记/);
    assert.ok(html.includes(kin));
    assert.ok(html.includes(`M3 动力学(${kin})试算 · 标准网格`));
    assert.doesNotMatch(html, /CVI-7/);
  }

  // Non-isotropic fiberOrientation trial
  const orientHtml = validationTable(catalog, {
    ...catalog,
    fiberOrientation: 'cylindrical-radial',
    scorecard: fakeFixedScorecard,
    developmentMetrics: devMetrics,
  }, 'standard');
  assert.match(orientHtml, /class="audit-warn"[\s\S]*非各向同性纤维取向试算[\s\S]*cylindrical-radial[\s\S]*不计入固定验收，不生成固定协议通过标记/);
  assert.match(orientHtml, /纤维取向\(cylindrical-radial\)试算 · 标准网格/);
  assert.doesNotMatch(orientHtml, /CVI-7/);

  // Combined M3 + adaptive trial
  const combinedHtml = validationTable(catalog, {
    ...catalog,
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm3-lh-pathway',
    fiberOrientation: 'planar-xy',
    speciesConvergenceMode: 'adaptive',
    speciesRelaxation: 0.7,
    scorecard: fakeFixedScorecard,
    developmentMetrics: devMetrics,
  }, 'standard');
  assert.match(combinedHtml, /自适应 \+ M3 微结构\(ts-bosanquet\) \+ M3 动力学\(m3-lh-pathway\) \+ 纤维取向\(planar-xy\)试算/);
  assert.doesNotMatch(combinedHtml, /CVI-7/);
});

test('transferTable displays active M3 microstructure, kinetics, and fiberOrientation header hint when non-legacy', () => {
  const source = { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: '单件切片' };
  const catalog: Matrix = { quantitativeCases: [], li2008Source: source };
  const stats = { rmseGcm3: 0.045, maxAbsErrorGcm3: 0.088 };
  const point = { targetDensityGcm3: 1.0, predictedDensityGcm3: 1.02 };
  const baseTransfer: NonNullable<Matrix['li2008Transfer']> = {
    source,
    macroSteps: 8,
    boundary: 'proxy',
    cases: [{
      fiberVolumeFractionPct: 14.2,
      speciesIterations: 12,
      audit: { carbonImbalancePct: 0.21, carbonLimitPct: 1 },
      curve: { ...stats, points: [{ ...point, timeHours: 30 }] },
      profiles: [],
    }],
  };

  // Legacy/isotropic transfer omits M3 header hint
  const legacyHtml = validationTable(catalog, {
    ...catalog,
    microstructureModel: 'legacy',
    kineticsModel: 'legacy',
    fiberOrientation: 'isotropic',
    li2008Transfer: {
      ...baseTransfer,
      microstructureModel: 'legacy',
      kineticsModel: 'legacy',
      fiberOrientation: 'isotropic',
    },
  });
  assert.doesNotMatch(legacyHtml, /M3 试算配置/);

  // Active M3 fields on li2008Transfer render in header hint
  const m3TransferHtml = validationTable(catalog, {
    ...catalog,
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm3-lh-pathway',
    fiberOrientation: 'cylindrical-radial',
    li2008Transfer: {
      ...baseTransfer,
      microstructureModel: 'ts-bosanquet',
      kineticsModel: 'm3-lh-pathway',
      fiberOrientation: 'cylindrical-radial',
    },
  });
  assert.match(m3TransferHtml, /M3 试算配置：/);
  assert.match(m3TransferHtml, /微结构 ts-bosanquet/);
  assert.match(m3TransferHtml, /动力学 m3-lh-pathway/);
  assert.match(m3TransferHtml, /纤维取向 缠绕圆筒 \(R\/θ\/Y\) \(cylindrical-radial\)/);

  // Fallback to top-level run fields when li2008Transfer omits them
  const fallbackHtml = validationTable(catalog, {
    ...catalog,
    microstructureModel: 'rikvold-stell-ts',
    kineticsModel: 'm3-lh-saturated',
    fiberOrientation: 'axial-y',
    li2008Transfer: baseTransfer,
  });
  assert.match(fallbackHtml, /M3 试算配置：[\s\S]*rikvold-stell-ts[\s\S]*m3-lh-saturated[\s\S]*axial-y/);
});

test('engineering report renders M3 config rows and explicit trial provenance bullets', () => {
  const legacySim = simulate(validateConfig({ ...DEFAULT, hours: 10 }));
  const legacyHtml = generateEngineeringReportHtml(legacySim, 0);
  assert.match(legacyHtml, /<span>微结构模型<\/span><strong>legacy（默认 \/ CVI-7\/1 固定基线）<\/strong>/);
  assert.match(legacyHtml, /<span>动力学模型<\/span><strong>legacy（默认 \/ CVI-7\/1 固定基线）<\/strong>/);
  assert.match(legacyHtml, /<span>纤维取向张量<\/span><strong>各向同性 \(isotropic\)<\/strong>/);
  assert.doesNotMatch(legacyHtml, /M3 微结构传输试算|M3 反应动力学试算/);

  const m3Sim = simulate(validateConfig({
    ...DEFAULT,
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm3-lh-pathway',
    fiberOrientation: 'planar-xy',
    textureDensityCoupling: true,
    hours: 10,
  }));
  const m3Html = generateEngineeringReportHtml(m3Sim, 0);
  assert.match(m3Html, /<span>微结构模型<\/span><strong>ts-bosanquet（M3-A1 试算：TS 双扭曲度 \+ 纤维取向张量）<\/strong>/);
  assert.match(m3Html, /<span>动力学模型<\/span><strong>m3-lh-pathway（M3 试算：竞争 LH \+ GRI 1% C₂H₄ 全路径）<\/strong>/);
  assert.match(m3Html, /<span>纤维取向张量<\/span><strong>平面铺层 \(XZ\/针刺\) \(planar-xy\)<\/strong>/);
  assert.match(m3Html, /M3 微结构传输试算：ts-bosanquet[\s\S]*不计入固定验收/);
  assert.match(m3Html, /M3 反应动力学试算：m3-lh-pathway[\s\S]*不计入固定验收/);
  assert.match(m3Html, /已显式在 M3 动力学试算基础上叠加织构-密度耦合/);
});

test('M3 UI controls, mutual exclusivity, benchmark API wiring, and offline refusal guards are wired cleanly', () => {
  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const client = readFileSync(resolve(root, 'src/simulation-client.ts'), 'utf8');

  assert.ok(workbench.includes('id="microstructure-model"'));
  assert.ok(workbench.includes('id="kinetics-model"'));
  assert.ok(workbench.includes('id="fiber-orientation-hint"'));
  assert.ok(workbench.includes('id="m3-physics-hint"'));

  assert.ok(main.includes("config.microstructureModel !== 'legacy' || config.kineticsModel !== 'legacy'"));
  assert.ok(main.includes("'microstructureModel', 'kineticsModel', 'fiberOrientation'"));
  assert.ok(main.includes("setFieldEnabled(form, 'hydrogenSiteSaturation', !hasM3Kinetics)"));

  assert.ok(studies.includes('id="matrix-microstructure"'));
  assert.ok(studies.includes('id="matrix-kinetics"'));
  assert.ok(studies.includes('id="matrix-fiber-orientation"'));
  assert.ok(studies.includes('microstructureModel,'));
  assert.ok(studies.includes('kineticsModel,'));
  assert.ok(studies.includes('fiberOrientation,'));
  assert.ok(studies.includes("t('studies.err.mismatchMicro'"));
  assert.ok(studies.includes("t('studies.err.mismatchKinetics'"));
  assert.ok(studies.includes("t('studies.err.mismatchFiber'"));
  assert.ok(zhCN['studies.err.mismatchMicro'].includes('后端微结构模型不匹配'));
  assert.ok(zhCN['studies.err.mismatchKinetics'].includes('后端动力学模型不匹配'));
  assert.ok(zhCN['studies.err.mismatchFiber'].includes('后端纤维取向不匹配'));
  assert.ok(en['studies.err.mismatchMicro'].toLowerCase().includes('microstructure'));
  assert.ok(en['studies.err.mismatchKinetics'].toLowerCase().includes('kinetics'));
  assert.ok(en['studies.err.mismatchFiber'].toLowerCase().includes('fiber'));

  assert.ok(client.includes("(config.microstructureModel ?? 'legacy') !== 'legacy' || (config.kineticsModel ?? 'legacy') !== 'legacy'"));
});

test('M4 option builders and parsers round-trip frozen literals and reject unknown values', () => {
  for (const mode of ['legacy', 'danckwerts-pid'] as const) {
    const selected = thermalBoundaryModeOptions(mode).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${mode}" selected`]);
    assert.equal(parseThermalBoundaryMode(mode), mode);
  }
  assert.throws(() => parseThermalBoundaryMode('dirichlet'));

  for (const mode of ['legacy-frozen', 'reconcile-outlet', 'pfr-damped'] as const) {
    const selected = substepConservationModeOptions(mode).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${mode}" selected`]);
    assert.equal(parseSubstepConservationMode(mode), mode);
  }
  assert.throws(() => parseSubstepConservationMode('exact'));

  for (const model of ['legacy', 'zhang2002-h2-ch4'] as const) {
    const selected = textureDensityModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseTextureDensityModel(model), model);
  }
  assert.throws(() => parseTextureDensityModel('zhang2002-legacy'));
});

test('validationTable renders trial banners and never emits CVI-7/1 pass badge for all 5 M4 options in both zh-CN and en', () => {
  const metric = { value: 3.1, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: 'Single-preform proxy',
      target: { finalTotalPorosityPct: 25 },
      prediction: { finalPorosityPct: 24.5 },
      error: { densityGainRelativePct: 1.5, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
  };
  const fakeFixedScorecard = {
    protocol: 'CVI-7/1',
    metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
  };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.05, limit: 0.1, stretch: 0.05, passed: true },
    worstCarbonPct: { value: 0.15, limit: 1, stretch: 0.1, passed: true },
  };

  // Explicit legacy M4 defaults still emit CVI-7/1 normally
  const legacyHtml = validationTable(catalog, {
    ...catalog,
    thermalBoundaryMode: 'legacy',
    substepConservationMode: 'legacy-frozen',
    textureDensityModel: 'legacy',
    textureDensityCoupling: false,
    molarExpansionFlow: false,
    scorecard: fakeFixedScorecard,
    developmentMetrics: null,
  }, 'standard');
  assert.match(legacyHtml, /CVI-7\/1/);
  assert.doesNotMatch(legacyHtml, /class="audit-warn"/);

  const m4Cases: Array<{ label: string; patch: Partial<Matrix>; zhPattern: RegExp; enPattern: RegExp }> = [
    {
      label: 'thermalBoundaryMode=danckwerts-pid',
      patch: { thermalBoundaryMode: 'danckwerts-pid' },
      zhPattern: /M4 热边界试算[\s\S]*danckwerts-pid[\s\S]*M4 热边界\(danckwerts-pid\)试算/,
      enPattern: /M4 thermal boundary trial[\s\S]*danckwerts-pid[\s\S]*M4 Thermal\(danckwerts-pid\) Trial/,
    },
    {
      label: 'substepConservationMode=reconcile-outlet',
      patch: { substepConservationMode: 'reconcile-outlet' },
      zhPattern: /M4 子步碳守恒试算[\s\S]*reconcile-outlet[\s\S]*M4 子步守恒\(reconcile-outlet\)试算/,
      enPattern: /M4 sub-step carbon conservation trial[\s\S]*reconcile-outlet[\s\S]*M4 Substep\(reconcile-outlet\) Trial/,
    },
    {
      label: 'substepConservationMode=pfr-damped',
      patch: { substepConservationMode: 'pfr-damped' },
      zhPattern: /M4 子步碳守恒试算[\s\S]*pfr-damped[\s\S]*M4 子步守恒\(pfr-damped\)试算/,
      enPattern: /M4 sub-step carbon conservation trial[\s\S]*pfr-damped[\s\S]*M4 Substep\(pfr-damped\) Trial/,
    },
    {
      label: 'textureDensityCoupling=true',
      patch: { textureDensityCoupling: true },
      zhPattern: /热解碳织构-密度耦合试算[\s\S]*织构耦合试算/,
      enPattern: /PyC texture–density coupling trial[\s\S]*Texture-Coupling Trial/,
    },
    {
      label: 'textureDensityModel=zhang2002-h2-ch4',
      patch: { textureDensityCoupling: true, textureDensityModel: 'zhang2002-h2-ch4' },
      zhPattern: /M4 织构-密度模型试算[\s\S]*zhang2002-h2-ch4[\s\S]*1050–1120 °C, 15–35 kPa[\s\S]*M4 织构\(zhang2002-h2-ch4\)试算/,
      enPattern: /M4 texture–density model trial[\s\S]*zhang2002-h2-ch4[\s\S]*1050–1120 °C, 15–35 kPa[\s\S]*M4 Texture\(zhang2002-h2-ch4\) Trial/,
    },
    {
      label: 'molarExpansionFlow=true',
      patch: { molarExpansionFlow: true },
      zhPattern: /M4 实验性化学摩尔膨胀 \/ Stefan 流试算[\s\S]*M4 摩尔膨胀流试算/,
      enPattern: /M4 experimental chemical molar-expansion \/ Stefan flow trial[\s\S]*M4 Stefan-Flow Trial/,
    },
  ];

  for (const item of m4Cases) {
    const run: Matrix = {
      ...catalog,
      ...item.patch,
      scorecard: fakeFixedScorecard,
      developmentMetrics: devMetrics,
    };

    const zhHtml = withLocale('zh-CN', () => validationTable(catalog, run, 'standard'));
    assert.match(zhHtml, /class="audit-warn"/, `${item.label} (zh-CN) must render .audit-warn`);
    assert.match(zhHtml, item.zhPattern, `${item.label} (zh-CN) banner/protocol mismatch`);
    assert.doesNotMatch(zhHtml, /CVI-7/, `${item.label} (zh-CN) must never render CVI-7`);

    const enHtml = withLocale('en', () => validationTable(catalog, run, 'standard'));
    assert.match(enHtml, /class="audit-warn"/, `${item.label} (en) must render .audit-warn`);
    assert.match(enHtml, item.enPattern, `${item.label} (en) banner/protocol mismatch`);
    assert.doesNotMatch(enHtml, /CVI-7/, `${item.label} (en) must never render CVI-7`);
    assert.equal(/[\u4e00-\u9fff]/.test(enHtml), false, `${item.label} (en) must have zero CJK`);
  }

  // Combined M3 + M4 trial
  const combined: Matrix = {
    ...catalog,
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm3-lh-pathway',
    thermalBoundaryMode: 'danckwerts-pid',
    substepConservationMode: 'pfr-damped',
    textureDensityCoupling: true,
    textureDensityModel: 'zhang2002-h2-ch4',
    molarExpansionFlow: true,
    scorecard: fakeFixedScorecard,
    developmentMetrics: devMetrics,
  };
  const enCombined = withLocale('en', () => validationTable(catalog, combined, 'standard'));
  assert.match(enCombined, /M4 Thermal\(danckwerts-pid\) \+ M4 Substep\(pfr-damped\) \+ M4 Texture\(zhang2002-h2-ch4\) \+ M4 Stefan-Flow Trial/);
  assert.doesNotMatch(enCombined, /CVI-7/);
  assert.equal(/[\u4e00-\u9fff]/.test(enCombined), false);
});

test('transferTable M4 header and blindCatalogSummary localize cleanly in en and zh-CN', () => {
  const source = { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: 'Single preform' };
  const catalog: Matrix = { quantitativeCases: [], li2008Source: source };
  const transferHtmlEn = withLocale('en', () => validationTable(catalog, {
    ...catalog,
    thermalBoundaryMode: 'danckwerts-pid',
    substepConservationMode: 'reconcile-outlet',
    textureDensityCoupling: true,
    textureDensityModel: 'zhang2002-h2-ch4',
    molarExpansionFlow: true,
    li2008Transfer: {
      source,
      macroSteps: 4,
      boundary: 'sealed-2mm',
      cases: [{
        fiberVolumeFractionPct: 7.1,
        speciesIterations: 8,
        curve: { rmseGcm3: 0.05, maxAbsErrorGcm3: 0.09, points: [{ timeHours: 30, targetDensityGcm3: 1.0, predictedDensityGcm3: 1.03 }] },
        profiles: [],
      }],
    },
  }));
  assert.match(transferHtmlEn, /M4 trial setup:[\s\S]*danckwerts-pid[\s\S]*reconcile-outlet[\s\S]*zhang2002-h2-ch4[\s\S]*Stefan flow/);
  assert.equal(/[\u4e00-\u9fff]/.test(transferHtmlEn), false);

  const sampleDatasets: BlindCatalogDataset[] = [
    {
      sourceId: 'jeong2019-kicet',
      doi: '10.4191/kcers.2019.56.3.09',
      lab: 'KICET, South Korea',
      furnace: 'Vertical hot-wall tubular ICVI',
      material: '2.5D PAN carbon felt',
      specimens: 'P5, P100',
      gasBasis: '300 sccm CH4/H2',
      tpHistory: '1200 C, 1.333 kPa',
      measurementMethod: 'FE-SEM PyC thickness growth rate (nm/h)',
      digitizedFlag: false,
      duplicateCheck: 'zero repo overlap',
      split: 'blind',
      caseCount: 2,
    },
    {
      sourceId: 'nam2020-vast',
      doi: '10.3303/CET2078036',
      lab: 'VAST Hanoi, Vietnam',
      material: 'Pre-carbonized C/C preform',
      digitizedFlag: false,
      split: 'blind',
      caseCount: 9,
    },
  ];
  assert.equal(normalizeBlindCatalog(sampleDatasets).length, 2);
  assert.equal(normalizeBlindCatalog({ datasets: sampleDatasets }).length, 2);
  assert.equal(normalizeBlindCatalog({ catalog: sampleDatasets }).length, 2);

  const blindEn = withLocale('en', () => blindCatalogSummary(sampleDatasets, 'loaded'));
  assert.match(blindEn, /2 verified blind dataset\(s\)/);
  assert.match(blindEn, /jeong2019-kicet[\s\S]*10\.4191\/kcers\.2019\.56\.3\.09[\s\S]*Direct tabular/);
  assert.equal(/[\u4e00-\u9fff]/.test(blindEn), false);

  const blindOfflineEn = withLocale('en', () => blindCatalogSummary(undefined, 'offline'));
  assert.match(blindOfflineEn, /offline|unavailable/i);
  assert.equal(/[\u4e00-\u9fff]/.test(blindOfflineEn), false);

  const blindZh = withLocale('zh-CN', () => blindCatalogSummary(sampleDatasets, 'loaded'));
  assert.match(blindZh, /已验证 2 套独立盲测数据集/);
  assert.match(blindZh, /原始表格直读/);
});

test('engineering report renders M4 config rows and trial provenance disclosures in both zh-CN and en (zero CJK in en)', () => {
  const legacySim = simulate(validateConfig({ ...DEFAULT, hours: 10 }));
  const legacyEn = withLocale('en', () => generateEngineeringReportHtml(legacySim, 0));
  assert.equal(/[\u4e00-\u9fff]/.test(legacyEn), false);
  assert.match(legacyEn, /<span>Thermal Boundary Mode<\/span><strong>legacy/);
  assert.match(legacyEn, /<span>Sub-Step Conservation<\/span><strong>legacy-frozen/);
  assert.match(legacyEn, /<span>Texture–Density Model<\/span><strong>legacy/);
  assert.match(legacyEn, /<span>Molar-Expansion Flow<\/span><strong>Disabled/);
  assert.doesNotMatch(legacyEn, /M4 thermal boundary trial|M4 sub-step conservation trial|M4 texture–density model trial|M4 experimental molar-expansion/);

  const m4Sim = simulate(validateConfig({
    ...DEFAULT,
    thermalBoundaryMode: 'danckwerts-pid',
    substepConservationMode: 'pfr-damped',
    textureDensityCoupling: true,
    textureDensityModel: 'zhang2002-h2-ch4',
    molarExpansionFlow: true,
    hours: 10,
  }));

  const m4En = withLocale('en', () => generateEngineeringReportHtml(m4Sim, 0));
  assert.equal(/[\u4e00-\u9fff]/.test(m4En), false, 'English M4 report must contain zero CJK characters');
  assert.match(m4En, /<span>Thermal Boundary Mode<\/span><strong>danckwerts-pid/);
  assert.match(m4En, /<span>Sub-Step Conservation<\/span><strong>pfr-damped/);
  assert.match(m4En, /<span>Texture–Density Model<\/span><strong>zhang2002-h2-ch4/);
  assert.match(m4En, /<span>Molar-Expansion Flow<\/span><strong>Enabled/);
  assert.match(m4En, /M4 thermal boundary trial[\s\S]*Danckwerts/);
  assert.match(m4En, /M4 sub-step conservation trial[\s\S]*pfr-damped/);
  assert.match(m4En, /M4 texture–density model trial[\s\S]*~1050–1120 °C, 15–35 kPa/);
  assert.match(m4En, /M4 experimental molar-expansion \/ Stefan flow trial[\s\S]*Darcy-percolation gate/);

  const m4Zh = withLocale('zh-CN', () => generateEngineeringReportHtml(m4Sim, 0));
  assert.match(m4Zh, /<span>热边界模式<\/span><strong>danckwerts-pid/);
  assert.match(m4Zh, /<span>子步碳守恒模式<\/span><strong>pfr-damped/);
  assert.match(m4Zh, /<span>织构-密度模型<\/span><strong>zhang2002-h2-ch4/);
  assert.match(m4Zh, /<span>摩尔膨胀 \/ Stefan 流<\/span><strong>已启用/);
  assert.match(m4Zh, /M4 热边界试算[\s\S]*Danckwerts/);
  assert.match(m4Zh, /M4 子步碳守恒试算[\s\S]*pfr-damped/);
  assert.match(m4Zh, /M4 织构-密度模型试算[\s\S]*~1050–1120 °C, 15–35 kPa/);
  assert.match(m4Zh, /M4 实验性化学摩尔膨胀 \/ Stefan 流试算/);
});

test('M4 UI controls, deadlock-free texture coupling, studies API wiring, blind catalog, and offline guards are wired cleanly', () => {
  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const client = readFileSync(resolve(root, 'src/simulation-client.ts'), 'utf8');

  assert.ok(workbench.includes('id="thermal-boundary-mode"'));
  assert.ok(workbench.includes('id="substep-conservation-mode"'));
  assert.ok(workbench.includes('id="texture-density-model"'));
  assert.ok(workbench.includes('id="molar-expansion-flow"'));
  assert.ok(workbench.includes('data-i18n="solver.textureModelHint"'));
  assert.ok(workbench.includes('data-i18n="solver.m4Hint"'));

  assert.ok(main.includes("ev.target.name === 'textureDensityModel'"));
  assert.ok(main.includes("ev.target.name === 'textureDensityCoupling'"));
  assert.ok(main.includes("config.thermalBoundaryMode !== 'legacy' || config.substepConservationMode !== 'legacy-frozen'"));
  assert.ok(main.includes("config.textureDensityModel !== 'legacy' || config.molarExpansionFlow"));
  assert.ok(main.includes("'thermalBoundaryMode', 'substepConservationMode', 'textureDensityModel', 'molarExpansionFlow'"));
  assert.ok(main.includes("querySelector<HTMLSelectElement>('#thermal-boundary-mode')"));
  assert.ok(main.includes("querySelector<HTMLSelectElement>('#substep-conservation-mode')"));
  assert.ok(main.includes("querySelector<HTMLSelectElement>('#texture-density-model')"));

  assert.ok(studies.includes('id="matrix-texture-model"'));
  assert.ok(studies.includes('id="matrix-thermal-boundary"'));
  assert.ok(studies.includes('id="matrix-substep-conservation"'));
  assert.ok(studies.includes('id="matrix-molar-expansion"'));
  assert.ok(studies.includes('const textureDensityCoupling = textureDensityModel !== \'legacy\';'));
  assert.ok(studies.includes('/api/validation/blind-catalog'));
  assert.ok(studies.includes("t('studies.err.mismatchThermal')"));
  assert.ok(studies.includes("t('studies.err.mismatchSubstep')"));
  assert.ok(studies.includes("t('studies.err.mismatchTextureModel')"));
  assert.ok(studies.includes("t('studies.err.mismatchTextureCoupling')"));
  assert.ok(studies.includes("t('studies.err.mismatchMolarExpansion')"));

  assert.ok(client.includes("hasNonDefaultM4Options(config)"));
  assert.ok(client.includes("t('client.offline.m4')"));
});

test('M5 blindValidationResultsHtml handles M4 legacy shapes, M5 displaySummary/displayCases, propane skipped rows, and zero score-cell/Pass', () => {
  const catalog = normalizeBlindCatalogResponse({
    split: 'blind',
    scored: false,
    frozenParameters: true,
    zeroFitting: true,
    frozenModelPresets: [
      { id: 'legacy', label: 'Legacy', microstructureModel: 'legacy', kineticsModel: 'legacy', supportedGases: ['methane', 'propane'] },
      { id: 'm3-lh-pathway', label: 'M3 Pathway', microstructureModel: 'ts-bosanquet', kineticsModel: 'm3-lh-pathway', supportedGases: ['methane'] },
    ],
    datasets: [
      { sourceId: 'jeong2019-kicet', precursorGas: 'methane', substrate: '2.5D PAN felt', caseCount: 2, split: 'blind' },
      { sourceId: 'park1994-krict-propane', precursorGas: 'propane', substrate: 'Carbon felt', caseCount: 8, split: 'blind', missingItems: ['reactor wall profile'] },
      { sourceId: 'benzinger1998-1999-part23', precursorGas: 'methane', substrate: 'Al2O3 ceramic foam (domain-boundary)', caseCount: 10, split: 'blind' },
    ],
    gapLedger: {
      cumulativeCases: 45,
      independentLabCases: 35,
      fibrousIndependentCases: 33,
      cumulativeSpatialReadings: 125,
      fibrousSpatialReadings: 80,
      propaneCases: 15,
      targets: [
        { id: 'cases', required: 30, achieved: 45, status: 'met', detail: '45 >= 30' },
        { id: 'multi_layer_furnace', required: 3, achieved: 0, status: 'open', detail: 'Needs multi-layer industrial data' },
        { id: 'large_tube', required: 3, achieved: 0, status: 'open', detail: 'Needs large-tube data' },
        { id: 'industrial_blind', required: 10, achieved: 0, status: 'open', detail: 'Needs 10 industrial blind runs' },
      ],
    },
  });

  assert.equal(datasetPrecursorGas(catalog.datasets[0]), 'methane');
  assert.equal(datasetPrecursorGas(catalog.datasets[1]), 'propane');
  assert.equal(isPresetPropaneCompatible(catalog.frozenModelPresets![0]), true);
  assert.equal(isPresetPropaneCompatible(catalog.frozenModelPresets![1]), false);
  assert.equal(datasetHasDomainBoundary(catalog.datasets[0]), false);
  assert.equal(datasetHasDomainBoundary(catalog.datasets[2]), true);

  const ledgerZh = withLocale('zh-CN', () => blindGapLedgerHtml(catalog.gapLedger));
  assert.match(ledgerZh, /45\/30 案例/);
  assert.match(ledgerZh, /125\/100 空间读数/);
  assert.match(ledgerZh, /15 丙烷案例/);
  assert.match(ledgerZh, /multi_layer_furnace: 0\/3 · 仍空缺/);
  assert.match(ledgerZh, /industrial_blind: 0\/10 · 仍空缺/);
  assert.doesNotMatch(ledgerZh, /score-cell|达标|\bPass\b/);

  const mixedRunHtml = withLocale('zh-CN', () => blindValidationResultsHtml({
    protocol: 'Phase-M5-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'fast',
    elapsedSec: 3.21,
    results: {
      'jeong2019-kicet': {
        sourceId: 'jeong2019-kicet',
        split: 'blind',
        presets: [{
          modelPreset: 'legacy',
          P5: { meanGrowthNmH: 20.4, inletSideNmH: 21, centerNmH: 20, outletSideNmH: 19, targetMeanNmH: 18.0, relErrorPct: 13.3, failedSteps: 0, elapsedSec: 0.4 },
          P100: { meanGrowthNmH: 162.1, inletSideNmH: 165, centerNmH: 162, outletSideNmH: 160, targetMeanNmH: 179.7, relErrorPct: -9.8, failedSteps: 1, elapsedSec: 0.5 },
          predictedRatioP100OverP5: 7.95,
          targetRatioP100OverP5: 9.98,
        }],
      },
      'park1994-krict-propane': {
        sourceId: 'park1994-krict-propane',
        split: 'blind',
        metadata: {
          ...catalog.datasets[1],
          referenceSummary: { frozenAuditHighlights: { honestGap: 'Propane H-stoichiometry sensitivity remains open' } },
        },
        presets: [
          {
            modelPreset: 'legacy',
            displaySummary: {
              primaryMetrics: [
                { key: 'rhoRmse', label: 'ρ RMSE', value: 0.145, unit: 'g/cm³' },
                { key: 'mape', label: 'MAPE', value: 18.2, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.02,
              elapsedSec: 1.25,
            },
            displayCases: [{
              caseId: 'PK-1',
              condition: '1050 °C · 10 kPa · C₃H₈',
              metricLabel: 'ρ',
              observed: '1.42 g/cm³',
              predicted: '1.58 g/cm³',
              error: '+11.3%',
              failedSteps: 0,
              carbonImbalancePct: 0.02,
              outOfWindow: true,
            }],
          },
          {
            modelPreset: 'm3-lh-pathway',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
            skipReason: 'Methane only',
          },
        ],
      },
    },
  }, catalog.datasets));

  assert.match(mixedRunHtml, /split=blind/);
  assert.match(mixedRunHtml, /scorecard=null/);
  assert.match(mixedRunHtml, /jeong2019-kicet/);
  assert.match(mixedRunHtml, /20\.4 \/ 18\.0/);
  assert.match(mixedRunHtml, /class="audit-warn"[\s\S]*legacy/);
  assert.match(mixedRunHtml, /park1994-krict-propane/);
  assert.match(mixedRunHtml, /已跳过 — M3 动力学预设仅支持甲烷（丙烷数据集）/);
  assert.match(mixedRunHtml, /Propane H-stoichiometry sensitivity remains open/);
  assert.match(mixedRunHtml, /reactor wall profile/);
  assert.match(mixedRunHtml, /窗口外/);
  assert.doesNotMatch(mixedRunHtml, /score-cell|达标|\bPass\b/);

  const mixedRunEn = withLocale('en', () => blindValidationResultsHtml({
    protocol: 'Phase-M5-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'fast',
    elapsedSec: 2.0,
    datasets: [{
      sourceId: 'nam2020-vast',
      split: 'blind',
      results: [{
        modelPreset: 'ts-bosanquet',
        allCasesRhoRmseGcm3: 0.0312,
        allCasesDeltaRhoMapePct: 24.5,
        openPoreRhoRmseGcm3: 0.0185,
        openPoreDeltaRhoMapePct: 14.2,
        cases: [{
          caseId: 'C1-P6.6-T1100', T_C: 1100, P_kPa: 6.6,
          rhoExp: 1.642, rhoPred: 1.638, deltaRhoExp: 0.038, deltaRhoPred: 0.034,
          deltaRhoRelErrPct: -10.5, failedSteps: 0, elapsedSec: 0.2,
        }],
      }],
    }],
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(mixedRunEn), false, 'English blind results must have zero CJK');
  assert.match(mixedRunEn, /0\.0312/);
  assert.match(mixedRunEn, /C1-P6\.6-T1100/);
  assert.doesNotMatch(mixedRunEn, /score-cell|\bPass\b|达标/);
});

test('M5 FurnaceCampaign pre-flight catches case-insensitive runId duplicates, cross-split specimen/batch leakage, warnings, and renders CI95', () => {
  // 1. Clean strict-ready campaign
  const clean = auditCampaignDraft({
    schemaVersion: 'cvi-campaign-v1',
    campaignId: 'plant-01',
    isSynthetic: false,
    provenance: { gasFlowBasis: 'STP-273.15K-101.325kPa' },
    runId: 'F01-Train-1',
    specimenIds: ['SPEC-A1'],
    batchId: 'BATCH-1',
    config: { diameter: 600, height: 900, thickness: 25, pressure: 10, gas: 'methane', fraction: 45, flow: 15 },
    points: [{ timeHours: 40, meanDensity: 0.9 }],
    holdoutRuns: [{
      runId: 'F01-Holdout-1',
      specimenIds: ['SPEC-B1'],
      batchId: 'BATCH-2',
      config: { diameter: 600, height: 900, thickness: 25, pressure: 10, gas: 'methane', fraction: 45, flow: 15 },
      points: [{ timeHours: 40, meanDensity: 0.92 }],
    }],
  });
  assert.equal(clean.valid, true);
  assert.equal(clean.blockingErrors.length, 0);
  assert.equal(clean.warnings.length, 0);
  assert.equal(clean.trainRunCount, 1);
  assert.equal(clean.holdoutRunCount, 1);

  // 2. Duplicate runId (case/whitespace), cross-split specimenIds & batchId leakage, non-STP basis, missing geometry
  const bad = auditCampaignDraft({
    runId: 'Furnace-01',
    isSynthetic: true,
    specimenIds: ['Specimen-X'],
    batchId: 'Lot-9',
    provenance: { gasFlowBasis: 'NTP-20C' },
    config: { hours: 10, temperature: 1050 },
    points: [{ timeHours: 10, meanDensity: 0.5 }],
    holdoutRuns: [{
      runId: '  furnace-01 ',
      specimenIds: ['specimen-x'],
      batchId: ' lot-9 ',
      config: { hours: 10, temperature: 1060 },
      points: [{ timeHours: 10, meanDensity: 0.52 }],
    }],
  });
  assert.equal(bad.valid, false);
  const errKeys = bad.blockingErrors.map(e => e.key);
  assert.ok(errKeys.includes('campaign.preflight.dupRunId'));
  assert.ok(errKeys.includes('campaign.preflight.specimenLeakage'));
  assert.ok(errKeys.includes('campaign.preflight.batchLeakage'));
  const warnKeys = bad.warnings.map(w => w.key);
  assert.ok(warnKeys.includes('campaign.preflight.nonStpBasis'));
  assert.ok(warnKeys.includes('campaign.preflight.missingConfigKeys'));

  // 3. Empty holdoutRuns warns without blocking Pydantic submission
  const noHoldout = auditCampaignDraft({
    runId: 'Train-Only',
    config: { diameter: 600, height: 900, thickness: 25, pressure: 10, gas: 'methane', fraction: 45, flow: 15 },
    points: [{ timeHours: 20, meanDensity: 0.6 }],
    holdoutRuns: [],
  });
  assert.equal(noHoldout.valid, true);
  assert.ok(noHoldout.warnings.some(w => w.key === 'campaign.preflight.noHoldout'));
  assert.ok(noHoldout.warnings.some(w => w.key === 'campaign.preflight.missingProvenance'));

  const preflightZh = withLocale('zh-CN', () => renderCampaignPreflightHtml(bad));
  assert.match(preflightZh, /合成演示数据集/);
  assert.match(preflightZh, /重复 runId/);
  assert.match(preflightZh, /specimenIds 试样泄漏/);
  assert.match(preflightZh, /batchId 炉批泄漏/);

  const fitZh = withLocale('zh-CN', () => renderCampaignFitSummary({
    converged: true,
    identifiable: true,
    parameters: { kineticScale: 1.05, surfaceActivationScale: 0.98 },
    ci95: { kineticScale: [0.95, 1.15], surfaceActivationScale: null },
    intakeAudit: {
      valid: true, strictReady: true, isSynthetic: false, trainRunCount: 2, holdoutRunCount: 1,
      errorCodes: [], errors: [], warningCodes: [], warnings: [],
    },
    training: [{ runId: 'T1', meanAbsGainErrorPct: 1.8, flowBalancePassed: true, speciesOk: true, carbonOk: true, carbonImbalancePct: 0.08 }],
    holdout: [{ runId: 'H1', meanAbsGainErrorPct: 4.2, flowBalancePassed: true, speciesOk: false, speciesFailedSteps: 1, carbonOk: false, carbonImbalancePct: 1.75 }],
  }));
  assert.match(fitZh, /95% 置信区间/);
  assert.match(fitZh, /\[0\.9500, 1\.150\]/);
  assert.match(fitZh, /不可用/);
  assert.match(fitZh, /满足严格工业入库要求/);
  assert.match(fitZh, /组分已收敛/);
  assert.match(fitZh, /组分未收敛（失败 1 步）/);
  assert.match(fitZh, /碳差 1\.75%/);

  // Verify interactive blind runner DOM & CSS hooks are present
  const root = resolve(import.meta.dirname, '..');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const css = readFileSync(resolve(root, 'src/ui/studies.css'), 'utf8');
  assert.ok(studies.includes('id="blind-dataset-list"'));
  assert.ok(studies.includes('id="blind-preset-list"'));
  assert.ok(studies.includes('id="blind-grid"'));
  assert.ok(studies.includes('id="blind-run"'));
  assert.ok(studies.includes('id="blind-cancel"'));
  assert.ok(studies.includes('id="blind-export"'));
  assert.ok(studies.includes('id="blind-status"'));
  assert.ok(studies.includes('refreshLocaleCatalogs('));
  assert.ok(css.includes('.blind-governance-banner'));
  assert.ok(css.includes('.blind-check-grid'));
  assert.ok(css.includes('overflow-x: auto'));

  // Sanity-check structured formatters work cleanly in zh-CN too
  assert.equal(withLocale('zh-CN', () => formatBoundaryWarnings(null)).length, 0);
  assert.equal(withLocale('zh-CN', () => formatValidationAccuracy(null)), '');
  assert.equal(withLocale('zh-CN', () => formatValidationIssues(null)).length, 0);
  assert.equal(withLocale('zh-CN', () => formatSolverWarnings(null)).length, 0);
});

test('BOUNDARY_B6A_VOL_RELAX preserves step 0 prefix and omits prefix for null/undefined summary; blindCatalogSummary prefers full material/gasBasis', () => {
  const b6aAudit = sampleBoundaryAudit({
    warnings: ['stale zh 0', 'stale zh summary', 'stale zh absent'],
    warningCodes: ['BOUNDARY_B6A_VOL_RELAX', 'BOUNDARY_B6A_VOL_RELAX', 'BOUNDARY_B6A_VOL_RELAX'],
    warningEntries: [
      { code: 'BOUNDARY_B6A_VOL_RELAX', params: { stepIndex: 0, diffPct: 0.125 } },
      { code: 'BOUNDARY_B6A_VOL_RELAX', params: { stepIndex: null, diffPct: -0.064 } },
      { code: 'BOUNDARY_B6A_VOL_RELAX', params: { diffPct: 0.091 } },
    ],
  });

  const enLines = withLocale('en', () => formatBoundaryWarnings(b6aAudit));
  assert.ok(enLines[0].startsWith('Step 0: ') && enLines[0].includes('+0.125%'));
  assert.ok(!enLines[1].startsWith('Step ') && enLines[1].includes('-0.064%'));
  assert.ok(!enLines[2].startsWith('Step ') && enLines[2].includes('+0.091%'));
  for (const line of enLines) assert.equal(/[\u4e00-\u9fff]/.test(line), false);

  const zhLines = withLocale('zh-CN', () => formatBoundaryWarnings(b6aAudit));
  assert.ok(zhLines[0].startsWith('第 0 步') && zhLines[0].includes('+0.125%'));
  assert.ok(!zhLines[1].startsWith('第 ') && zhLines[1].includes('-0.064%'));
  assert.ok(!zhLines[2].startsWith('第 ') && zhLines[2].includes('+0.091%'));

  // M4 provenance preservation: material/gasBasis preferred over short substrate/precursor slugs
  const html = withLocale('en', () => blindCatalogSummary([{
    sourceId: 'jeong2019-kicet',
    substrate: '2.5d-pan-carbon-felt',
    material: '2.5D PAN carbon felt (50 mm dia x 10 mm, rho0=0.45 g/cm3)',
    precursor: 'methane',
    gasBasis: '300 sccm CH4/H2 (STP)',
    split: 'blind',
  }], 'loaded'));
  assert.ok(html.includes('2.5D PAN carbon felt (50 mm dia x 10 mm, rho0=0.45 g/cm3)'));
  assert.ok(html.includes('300 sccm CH4/H2 (STP)'));
});

test('M6 option builders, parsers, gas compatibility, conditional 1450C/0.25kPa validation, and kineticScaleSource demotion', () => {
  assert.equal(DEFAULT.wallReactionMode, 'off');

  // Round-trip all kineticsModel literals including M6 options
  for (const model of ['legacy', 'm3-lh-saturated', 'm3-lh-pathway', 'm6-propane-pathway', 'm6-high-t-soot'] as const) {
    const selected = kineticsModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseKineticsModel(model), model);
  }
  assert.throws(() => parseKineticsModel('m6-unknown'));

  // Gas-aware option filtering & methaneOnly CVI-7/1 exclusion
  const propaneOpts = kineticsModelOptions('m6-propane-pathway', { gas: 'propane' });
  assert.match(propaneOpts, /value="m6-propane-pathway" selected>/);
  assert.match(propaneOpts, /value="m6-high-t-soot"  disabled>/);
  assert.match(propaneOpts, /value="m3-lh-pathway"  disabled>/);
  const methaneOpts = kineticsModelOptions('m6-high-t-soot', { gas: 'methane' });
  assert.match(methaneOpts, /value="m6-high-t-soot" selected>/);
  assert.match(methaneOpts, /value="m6-propane-pathway"  disabled>/);
  const cviMethaneOnlyOpts = kineticsModelOptions('legacy', { methaneOnly: true });
  assert.equal(cviMethaneOnlyOpts.includes('m6-propane-pathway'), false);
  assert.equal(cviMethaneOnlyOpts.includes('m6-high-t-soot'), true);

  assert.equal(isKineticsModelCompatibleWithGas('m6-propane-pathway', 'propane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m6-propane-pathway', 'methane'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m6-high-t-soot', 'methane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m6-high-t-soot', 'propane'), false);
  assert.deepEqual(temperatureBoundsForKinetics('m6-high-t-soot'), [800, 1450]);
  assert.deepEqual(temperatureBoundsForKinetics('legacy'), [800, 1300]);
  assert.deepEqual(pressureBoundsForKinetics('m6-high-t-soot'), [0.25, 100]);
  assert.deepEqual(pressureBoundsForKinetics('m6-propane-pathway'), [1, 100]);

  // Round-trip wallReactionMode
  for (const mode of ['off', 'graphite-wall'] as const) {
    const selected = wallReactionModeOptions(mode).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${mode}" selected`]);
    assert.equal(parseWallReactionMode(mode), mode);
  }
  assert.throws(() => parseWallReactionMode('quartz-wall'));

  // Pre-M6 JSON omitting wallReactionMode defaults cleanly to 'off'
  const preM6 = { ...DEFAULT } as Record<string, unknown>;
  delete preM6.wallReactionMode;
  assert.equal(validateConfig(preM6).wallReactionMode, 'off');

  // M6-A propane kinetics validation
  const m6Propane = validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway' });
  assert.equal(m6Propane.kineticsModel, 'm6-propane-pathway');
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-propane-pathway' }), /丙烷/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', solverEngine: 'openfoam-cantera' }), /Python FVM/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', couplingMode: 'two-scale', layout: 'stack' }), /双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', mechanismYaml: 'description: custom' }), /Cantera/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', hydrogenSiteSaturation: true }), /互斥|甲烷/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', temperature: 1350 }), /1300/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway', pressure: 0.5 }), /1–100/);

  // M6-B high-T soot kinetics unlocks 1450 C and 0.25 kPa (including schedule & zoneTemperatures)
  const m6HighT = validateConfig({
    ...DEFAULT,
    gas: 'methane',
    kineticsModel: 'm6-high-t-soot',
    wallReactionMode: 'graphite-wall',
    temperature: 1450,
    pressure: 0.25,
    zoneTemperatures: [1350, 1400, 1450],
    schedule: [{ hours: 10, temperature: 1400, pressure: 0.27, flow: 1, ramp: false, flip: false, stripDepthMm: 0 }],
  });
  assert.equal(m6HighT.temperature, 1450);
  assert.equal(m6HighT.pressure, 0.25);
  assert.equal(m6HighT.wallReactionMode, 'graphite-wall');
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-high-t-soot', temperature: 1451 }), /1450/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-high-t-soot', pressure: 0.2 }), /0\.25/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-high-t-soot' }), /甲烷/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-high-t-soot', hydrogenSiteSaturation: 'local' }), /互斥/);
  // Legacy / M3 still strictly rejects > 1300 C or < 1 kPa
  assert.throws(() => validateConfig({ ...DEFAULT, temperature: 1350 }), /1300/);
  assert.throws(() => validateConfig({ ...DEFAULT, pressure: 0.5 }), /1–100/);
  assert.throws(() => validateConfig({ ...DEFAULT, kineticsModel: 'm3-lh-pathway', temperature: 1350 }), /1300/);

  // wallReactionMode validation
  assert.equal(validateConfig({ ...DEFAULT, gas: 'propane', wallReactionMode: 'graphite-wall' }).wallReactionMode, 'graphite-wall');
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'argon', wallReactionMode: 'graphite-wall' }), /壁面/);
  assert.throws(() => validateConfig({ ...DEFAULT, solverEngine: 'openfoam-cantera', wallReactionMode: 'graphite-wall' }), /Python FVM/);
  assert.throws(() => validateConfig({ ...DEFAULT, couplingMode: 'two-scale', layout: 'stack', wallReactionMode: 'graphite-wall' }), /双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, mechanismYaml: 'description: custom', wallReactionMode: 'graphite-wall' }), /Cantera/);
  assert.throws(() => validateConfig({ ...DEFAULT, wallReactionMode: 'invalid' as unknown as WallReactionMode }), /不支持的选项/);

  // Calibrated provenance demotes to manual on any M6 option
  const calBase = {
    ...DEFAULT,
    kineticScale: 1.2,
    kineticScaleSource: 'calibrated' as const,
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  };
  assert.equal(validateConfig({ ...calBase, kineticsModel: 'm6-high-t-soot' }).kineticScaleSource, 'manual');
  assert.equal(validateConfig({ ...calBase, gas: 'propane', kineticsModel: 'm6-propane-pathway' }).kineticScaleSource, 'manual');
  assert.equal(validateConfig({ ...calBase, wallReactionMode: 'graphite-wall' }).kineticScaleSource, 'manual');
});

test('M6 validationTable trial banners, transferTable header, and 4 new WINDOW_* codes in zh-CN and en (0 CJK)', () => {
  const metric = { value: 3.0, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: 'Single-preform proxy',
      target: { finalTotalPorosityPct: 25 },
      prediction: { finalPorosityPct: 24.5 },
      error: { densityGainRelativePct: 1.5, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
    li2008Source: { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: 'Single slice' },
  };
  const fakeScorecard = {
    protocol: 'CVI-7/1',
    metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
  };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.05, limit: 0.1, stretch: 0.05, passed: true },
    worstCarbonPct: { value: 0.15, limit: 1, stretch: 0.1, passed: true },
  };

  for (const patch of [
    { kineticsModel: 'm6-high-t-soot' as KineticsModel },
    { kineticsModel: 'm6-propane-pathway' as KineticsModel },
    { wallReactionMode: 'graphite-wall' as WallReactionMode },
    { kineticsModel: 'm6-high-t-soot' as KineticsModel, wallReactionMode: 'graphite-wall' as WallReactionMode },
  ]) {
    const run: Matrix = { ...catalog, ...patch, scorecard: fakeScorecard, developmentMetrics: devMetrics };
    const zhHtml = withLocale('zh-CN', () => validationTable(catalog, run, 'standard'));
    assert.match(zhHtml, /class="audit-warn"/);
    assert.doesNotMatch(zhHtml, /CVI-7/);
    const enHtml = withLocale('en', () => validationTable(catalog, run, 'standard'));
    assert.match(enHtml, /class="audit-warn"/);
    assert.doesNotMatch(enHtml, /CVI-7/);
    assert.equal(/[\u4e00-\u9fff]/.test(enHtml), false, 'English M6 validationTable must have zero CJK');
  }

  // transferTable displays M6 header cleanly
  const m6TransferEn = withLocale('en', () => validationTable(catalog, {
    ...catalog,
    kineticsModel: 'm6-high-t-soot',
    wallReactionMode: 'graphite-wall',
    li2008Transfer: {
      source: catalog.li2008Source!,
      macroSteps: 4,
      boundary: 'proxy',
      kineticsModel: 'm6-high-t-soot',
      wallReactionMode: 'graphite-wall',
      cases: [{
        fiberVolumeFractionPct: 7.1,
        speciesIterations: 8,
        curve: { rmseGcm3: 0.04, maxAbsErrorGcm3: 0.08, points: [{ timeHours: 30, targetDensityGcm3: 1.0, predictedDensityGcm3: 1.02 }] },
        profiles: [],
      }],
    },
  }));
  assert.match(m6TransferEn, /M6 trial setup:[\s\S]*m6-high-t-soot[\s\S]*graphite-wall/);
  assert.equal(/[\u4e00-\u9fff]/.test(m6TransferEn), false);

  // 4 new M6 WINDOW_* codes format cleanly in both en (0 CJK) and zh-CN
  const m6Codes = [
    'WINDOW_M6_PROPANE_PATHWAY',
    'WINDOW_M6_HIGH_T_SOOT',
    'WINDOW_M6_GRAPHITE_WALL',
    'WINDOW_HIGH_T_ABOVE_1300C',
  ];
  const m6Validation = {
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: 'stale',
    windowIssues: m6Codes.map(() => '旧中文'),
    windowIssueCodes: m6Codes,
    windowIssueEntries: m6Codes.map(code => ({ code, params: {} })),
    requiredForPaperReproduction: [],
  };
  const enIssues = withLocale('en', () => formatValidationIssues(m6Validation));
  assert.equal(enIssues.length, 4);
  for (const line of enIssues) assert.equal(/[\u4e00-\u9fff]/.test(line), false, `CJK in en window issue: ${line}`);
  assert.match(enIssues[0], /m6-propane-pathway/i);
  assert.match(enIssues[1], /m6-high-t-soot/i);
  assert.match(enIssues[2], /graphite-wall/i);
  assert.match(enIssues[3], /1300 °C/);

  const zhIssues = withLocale('zh-CN', () => formatValidationIssues(m6Validation));
  assert.equal(zhIssues.length, 4);
  assert.match(zhIssues[0], /m6-propane-pathway/);
  assert.match(zhIssues[1], /m6-high-t-soot/);
  assert.match(zhIssues[2], /graphite-wall/);
  assert.match(zhIssues[3], /1300 °C/);
});

test('M6 quantitative sootCarbonLossPct, sootYieldPct, and wallDepositionPct render in auditSummary, report.ts, and ProductionPanels', async () => {
  const audit = {
    carbonLimitPct: 1,
    carbonImbalancePct: 0.0004,
    maxInstantaneousCarbonImbalancePct: 0.00001,
    carbonImbalanceG: 1e-6,
    maxFlowImbalancePct: 0.01,
    solidInventoryDefectG: 0,
    maxAbsEnergyEquationDefectW: null,
    sootCarbonLossPct: 37.4,
    sootYieldPct: 51.06,
    sootFluxMolS: 0.0012,
    sootAerosolG: 1.42,
    peakSootAreaMInv: 18.5,
    wallDepositionPct: 2.94,
    wallFluxMolS: 0.00009,
    wallDepositedG: 0.112,
  };

  const auditZh = withLocale('zh-CN', () => auditSummary(audit));
  assert.match(auditZh, /炭黑气溶胶碳损失[\s\S]*37\.40% \(1\.42 g\)/);
  assert.match(auditZh, /炭黑转化收率[\s\S]*51\.06%/);
  assert.match(auditZh, /峰值炭黑比表面积 A_s[\s\S]*18\.5 m⁻¹/);
  assert.match(auditZh, /高温石墨壁面沉积[\s\S]*2\.94% \(0\.112 g\)/);

  const auditEn = withLocale('en', () => auditSummary(audit));
  assert.match(auditEn, /Soot Aerosol Carbon Loss[\s\S]*37\.40% \(1\.42 g\)/);
  assert.match(auditEn, /Soot Carbon Yield[\s\S]*51\.06%/);
  assert.match(auditEn, /Hot Wall Carbon Deposition[\s\S]*2\.94% \(0\.112 g\)/);
  assert.equal(/[\u4e00-\u9fff]/.test(auditEn), false);

  const sim = simulate(validateConfig({
    ...DEFAULT,
    kineticsModel: 'm6-high-t-soot',
    wallReactionMode: 'graphite-wall',
    temperature: 1400,
    pressure: 2.67,
    hours: 15,
  }));
  sim.sootRisk = {
    riskIndex: 0.92,
    level: 'high',
    peakLocationMm: [0, 80, 0],
    recommendation: 'High soot risk',
    sootCarbonLossPct: 72.74,
    sootYieldPct: 81.2,
    peakSootAreaMInv: 42.3,
    wallDepositionPct: 6.8,
  };
  sim.diagnostics = {
    pressureDropPa: 0.12,
    massImbalancePct: 0.01,
    reynolds: 3.1,
    carbonEfficiencyPct: 12.4,
    meanThiele: 0.85,
    maxThiele: 1.42,
    crustingRatio: 1.25,
    feltMeanTempC: 1400,
    feltDeltaTempC: 12,
    thermalPowerKw: 5.5,
    emPowerKw: 0,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    finalMeanDensity: 0.79,
    finalUniformity: 88,
    finalGainG: 14.2,
    finalPorosityPct: 55,
    converged: true,
    numericalAudit: audit,
    sootCarbonLossPct: 72.74,
    sootYieldPct: 81.2,
    wallDepositionPct: 6.8,
  };

  const reportEn = withLocale('en', () => generateEngineeringReportHtml(sim, 0));
  assert.equal(/[\u4e00-\u9fff]/.test(reportEn), false);
  assert.match(reportEn, /M6 high-T \/ low-P methane kinetics trial/);
  assert.match(reportEn, /M6 hot graphite wall reactions trial/);
  assert.match(reportEn, /Hot Graphite Wall Reactions[\s\S]*graphite-wall/);
  assert.match(reportEn, /Soot Aerosol Carbon Loss[\s\S]*37\.40%/);
  assert.match(reportEn, /Hot Wall Carbon Deposition[\s\S]*2\.94%/);

  const reportZh = withLocale('zh-CN', () => generateEngineeringReportHtml(sim, 0));
  assert.match(reportZh, /M6 高温低压甲烷动力学试算/);
  assert.match(reportZh, /M6 高温石墨壁面反应试算/);
  assert.match(reportZh, /高温石墨壁面反应[\s\S]*graphite-wall/);
  assert.match(reportZh, /高温壁面碳沉积[\s\S]*2\.94%/);

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker {}',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const { ProductionPanels } = await import('../src/ui/production-panels.ts');
    const prodPanel = new ProductionPanels();
    const prodEn = withLocale('en', () => prodPanel.renderMarkup(sim));
    assert.equal(/[\u4e00-\u9fff]/.test(prodEn), false);
    assert.match(prodEn, /Soot C loss 72\.74%/);
    assert.match(prodEn, /Soot yield 81\.20%/);
    assert.match(prodEn, /Wall dep\. 6\.80%/);

    const prodZh = withLocale('zh-CN', () => prodPanel.renderMarkup(sim));
    assert.match(prodZh, /炭黑碳损失 72\.74%/);
    assert.match(prodZh, /炭黑收率 81\.20%/);
    assert.match(prodZh, /壁面沉积 6\.80%/);
  } finally {
    hooks.deregister();
  }
});

test('M6 symmetric blindValidationResultsHtml renders PRESET_PROPANE_ONLY, PRESET_METHANE_ONLY, M6 presets, zero score-cell, and zero CJK in en', () => {
  const m6Presets = [
    { id: 'legacy', label: 'Legacy', microstructureModel: 'legacy' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'm6-propane-pathway', label: 'M6 Propane Pathway', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm6-high-t-soot', label: 'M6 High-T Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm6-high-t-soot-wall', label: 'M6 High-T Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
  ];
  assert.equal(isPresetPropaneCompatible(m6Presets[0]), true);
  assert.equal(isPresetMethaneCompatible(m6Presets[0]), true);
  assert.equal(isPresetPropaneCompatible(m6Presets[1]), true);
  assert.equal(isPresetMethaneCompatible(m6Presets[1]), false);
  assert.equal(isPresetPropaneCompatible(m6Presets[2]), false);
  assert.equal(isPresetMethaneCompatible(m6Presets[2]), true);
  assert.equal(isPresetPropaneCompatible(m6Presets[3]), false);
  assert.equal(isPresetMethaneCompatible(m6Presets[3]), true);

  const runPayload = {
    protocol: 'Phase-M6-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'fast',
    elapsedSec: 4.56,
    results: {
      'sohda1997-tanso-methane': {
        sourceId: 'sohda1997-tanso-methane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm6-high-t-soot-wall',
            wallReactionMode: 'graphite-wall',
            displaySummary: {
              primaryMetrics: [
                { key: 'rmse3a', label: '3A RMSE', value: 2.449, unit: 'µm/h' },
                { key: 'sootLoss', label: 'Soot Loss', value: 78.95, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0001,
              elapsedSec: 2.1,
            },
            displayCases: [{
              caseId: 'T1400-P20Torr',
              condition: '1400 °C · 2.67 kPa · CH₄',
              metricLabel: 'Wall Rate',
              observed: '6.38 µm/h',
              predicted: '5.13 µm/h',
              error: '0.997 µm/h',
              failedSteps: 0,
              carbonImbalancePct: 0.0001,
            }],
          },
          {
            modelPreset: 'm6-propane-pathway',
            skipped: true,
            skipCode: 'PRESET_PROPANE_ONLY',
            skipReason: 'Propane only',
          },
        ],
      },
      'vignoles2012-lcts-propane': {
        sourceId: 'vignoles2012-lcts-propane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm6-propane-pathway',
            displaySummary: {
              primaryMetrics: [
                { key: 'borderMape', label: 'Border MAPE', value: 39.45, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0001,
              elapsedSec: 1.8,
            },
          },
          {
            modelPreset: 'm6-high-t-soot',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
            skipReason: 'Methane only',
          },
          {
            modelPreset: 'm3-lh-pathway',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
            skipReason: 'Methane only',
          },
        ],
      },
    },
  };

  const enHtml = withLocale('en', () => blindValidationResultsHtml(runPayload));
  assert.equal(/[\u4e00-\u9fff]/.test(enHtml), false, 'English M6 blind results must contain zero CJK');
  assert.doesNotMatch(enHtml, /score-cell|\bPass\b|达标/);
  assert.match(enHtml, /m6-high-t-soot-wall[\s\S]*2\.449[\s\S]*78\.95/);
  assert.match(enHtml, /Skipped — Propane-only M6 kinetics preset \(methane dataset\)/);
  assert.match(enHtml, /Skipped — Methane-only M6 kinetics preset \(propane dataset\)/);
  assert.match(enHtml, /Skipped — Methane-only M3 kinetics preset \(propane dataset\)/);

  const zhHtml = withLocale('zh-CN', () => blindValidationResultsHtml(runPayload));
  assert.doesNotMatch(zhHtml, /score-cell|\bPass\b|达标/);
  assert.match(zhHtml, /已跳过 — M6 动力学预设仅支持丙烷（甲烷数据集）/);
  assert.match(zhHtml, /已跳过 — M6 动力学预设仅支持甲烷（丙烷数据集）/);
  assert.match(zhHtml, /已跳过 — M3 动力学预设仅支持甲烷（丙烷数据集）/);

  // Mixed M3-first + M6-second on Sohda must union all 6 primaryMetrics columns in order,
  // rendering '—' for absent M6 columns on the M3 row and numeric values on the M6 row.
  const mixedSohdaPayload = {
    protocol: 'Phase-M6-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'fast',
    elapsedSec: 5.2,
    results: {
      'sohda1997-tanso-methane': {
        sourceId: 'sohda1997-tanso-methane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm3-lh-pathway',
            displaySummary: {
              primaryMetrics: [
                { key: 'felt1300C', label: 'Felt 1300 °C', value: 0.912, unit: 'g/cm³' },
                { key: 'feltInScopeRmse', label: 'Felt In-Scope RMSE', value: 0.585, unit: 'g/cm³' },
                { key: 'axial45Rmse', label: 'Axial 45-pt RMSE', value: 3.86, unit: 'µm/h' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.001,
              elapsedSec: 1.9,
            },
          },
          {
            modelPreset: 'm6-high-t-soot-wall',
            wallReactionMode: 'graphite-wall',
            displaySummary: {
              primaryMetrics: [
                { key: 'felt1300C', label: 'Felt 1300 °C', value: 0.8795, unit: 'g/cm³' },
                { key: 'feltInScopeRmse', label: 'Felt In-Scope RMSE', value: 0.5623, unit: 'g/cm³' },
                { key: 'axial45Rmse', label: 'Axial 45-pt RMSE', value: 2.431, unit: 'µm/h' },
                { key: 'felt1400C', label: 'Felt 1400 °C', value: 0.7898, unit: 'g/cm³' },
                { key: 'maxSootLoss', label: 'Max Soot Loss', value: 78.95, unit: '%' },
                { key: 'maxWallDep', label: 'Max Wall Dep', value: 10.91, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0001,
              elapsedSec: 2.4,
            },
          },
          {
            modelPreset: 'm6-propane-pathway',
            skipped: true,
            skipCode: 'PRESET_PROPANE_ONLY',
            skipReason: 'Propane only',
          },
        ],
      },
    },
  };
  const mixedEn = withLocale('en', () => blindValidationResultsHtml(mixedSohdaPayload));
  assert.equal(/[\u4e00-\u9fff]/.test(mixedEn), false);
  assert.doesNotMatch(mixedEn, /score-cell|\bPass\b/);
  // All 6 primaryMetric headers must be rendered in union order
  assert.match(
    mixedEn,
    /<th>Felt 1300 °C \(g\/cm³\)<\/th><th>Felt In-Scope RMSE \(g\/cm³\)<\/th><th>Axial 45-pt RMSE \(µm\/h\)<\/th><th>Felt 1400 °C \(g\/cm³\)<\/th><th>Max Soot Loss \(%\)<\/th><th>Max Wall Dep \(%\)<\/th>/,
  );
  // M3 row: 3 numeric cells followed by 3 '—' cells for absent M6 metrics
  assert.match(
    mixedEn,
    /<th scope="row">m3-lh-pathway<\/th>\s*<td>0\.912<\/td><td>0\.585<\/td><td>3\.86<\/td><td>—<\/td><td>—<\/td><td>—<\/td>/,
  );
  // M6 row: all 6 numeric values present in exact column alignment
  assert.match(
    mixedEn,
    /<th scope="row">m6-high-t-soot-wall<\/th>\s*<td>0\.8795<\/td><td>0\.5623<\/td><td>2\.431<\/td><td>0\.7898<\/td><td>78\.95<\/td><td>10\.91<\/td>/,
  );
  // Skipped row spans all non-preset columns (6 metrics + carbon + failed + elapsed = 9)
  assert.match(mixedEn, /<th scope="row">m6-propane-pathway<\/th><td colspan="9" class="blind-skipped-cell">/);
});

test('M6 offline refusal guards, hydrateBackendSimulation soot/wall passthrough, and mobile CSS polish are wired cleanly', async () => {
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
    const m6Cases = [
      validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-propane-pathway' }),
      validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-high-t-soot', temperature: 1400, pressure: 0.5 }),
      validateConfig({ ...DEFAULT, wallReactionMode: 'graphite-wall' }),
    ];
    for (const cfg of m6Cases) {
      setLocale('en');
      await assert.rejects(() => client.calculateWorker(cfg), err => {
        assert.ok(err instanceof Error);
        assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
        return /M6.*Python FVM/i.test(err.message);
      });
      await assert.rejects(() => client.calculate(cfg), /M6.*Python FVM/i);

      setLocale('zh-CN');
      await assert.rejects(() => client.calculateWorker(cfg), /M6 可选物理试算选项.*Python FVM/);
      await assert.rejects(() => client.calculate(cfg), /M6 可选物理试算选项.*Python FVM/);
    }

    // Verify hydrateBackendSimulation preserves additive M6 soot/wall carbon fields
    const hydrated = client.hydrateBackendSimulation({
      config: m6Cases[1],
      cells: [],
      frames: [],
      volume: 10,
      initialMass: 2,
      sootRisk: {
        riskIndex: 0.9,
        level: 'high',
        peakLocationMm: [0, 50, 0],
        recommendation: 'High soot',
        sootCarbonLossPct: 46.76,
        sootYieldPct: 51.13,
        sootFluxMolS: 0.0005,
        sootAerosolG: 0.88,
        peakSootAreaMInv: 24.5,
      },
      diagnostics: {
        pressureDropPa: 0.1,
        massImbalancePct: 0.01,
        reynolds: 2,
        carbonEfficiencyPct: 18,
        meanThiele: 0.5,
        maxThiele: 0.9,
        crustingRatio: 1.1,
        feltMeanTempC: 1315,
        feltDeltaTempC: 10,
        thermalPowerKw: 4,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 0.9,
        finalUniformity: 90,
        finalGainG: 12,
        finalPorosityPct: 60,
        sootCarbonLossPct: 46.76,
        wallDepositionPct: 2.2,
        numericalAudit: {
          carbonImbalancePct: 0.0001,
          carbonImbalanceG: 1e-6,
          maxFlowImbalancePct: 0.01,
          solidInventoryDefectG: 0,
          maxAbsEnergyEquationDefectW: null,
          sootCarbonLossPct: 46.76,
          sootYieldPct: 51.13,
          sootFluxMolS: 0.0005,
          sootAerosolG: 0.88,
          peakSootAreaMInv: 24.5,
          wallDepositionPct: 2.2,
          wallFluxMolS: 0.00002,
          wallDepositedG: 0.041,
        },
      },
      provenance: {
        parameterHash: 'abc',
        hashFormat: 'sha256',
        solverVersion: '2.0.0',
        gridResolution: 'fast',
        kineticScaleSource: 'nominal',
        kineticScaleModelVersion: 'legacy',
        kineticsModel: 'm6-high-t-soot',
        wallReactionMode: 'graphite-wall',
      },
    });
    assert.equal(hydrated.sootRisk?.sootCarbonLossPct, 46.76);
    assert.equal(hydrated.sootRisk?.peakSootAreaMInv, 24.5);
    assert.equal(hydrated.diagnostics?.numericalAudit?.sootYieldPct, 51.13);
    assert.equal(hydrated.diagnostics?.numericalAudit?.wallDepositionPct, 2.2);
    assert.equal(hydrated.diagnostics?.numericalAudit?.wallDepositedG, 0.041);
    assert.equal(hydrated.provenance?.wallReactionMode, 'graphite-wall');
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }

  // Verify M6 UI controls, symmetric blind runner, and mobile CSS polish
  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const css = readFileSync(resolve(root, 'src/ui/studies.css'), 'utf8');

  assert.ok(workbench.includes('id="wall-reaction-mode"'));
  assert.ok(workbench.includes('id="m6-physics-hint"'));
  assert.ok(main.includes('syncBoundsForKinetics('));
  assert.ok(main.includes('isKineticsModelCompatibleWithGas('));
  assert.ok(studies.includes('id="matrix-wall-reaction"'));
  assert.ok(studies.includes('methaneOnly: true'));
  assert.ok(studies.includes('isPresetMethaneCompatible('));
  assert.ok(studies.includes('blind-gas-c3h8-only'));
  assert.match(css, /\.blind-result-card th:first-child[\s\S]*white-space:\s*nowrap/);
  assert.match(css, /\.blind-result-card td:first-child[\s\S]*min-width:\s*112px/);
});

test('M7 option builders, parsers, two-scale/OpenFOAM rejection, conditional 1450C/0.25kPa bounds (Setup/Schedule/Zones/Sweep), and provenance demotion', () => {
  // Round-trip all 4 microstructureModel literals including m7-dual-scale-tow
  for (const model of ['legacy', 'ts-bosanquet', 'rikvold-stell-ts', 'm7-dual-scale-tow'] as const) {
    const selected = microstructureModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseMicrostructureModel(model), model);
  }
  assert.throws(() => parseMicrostructureModel('m7-unknown'));
  assert.equal(isM7MicrostructureModel('m7-dual-scale-tow'), true);
  assert.equal(isM7MicrostructureModel('ts-bosanquet'), false);

  // Round-trip all 6 kineticsModel literals including m7-high-t-pah-soot
  for (const model of ['legacy', 'm3-lh-saturated', 'm3-lh-pathway', 'm6-propane-pathway', 'm6-high-t-soot', 'm7-high-t-pah-soot'] as const) {
    const selected = kineticsModelOptions(model).match(/value="([^"]+)" selected/g);
    assert.deepEqual(selected, [`value="${model}" selected`]);
    assert.equal(parseKineticsModel(model), model);
  }
  assert.throws(() => parseKineticsModel('m7-unknown'));
  assert.equal(isM7KineticsModel('m7-high-t-pah-soot'), true);
  assert.equal(isM7KineticsModel('m6-high-t-soot'), false);

  // HIGH_T_METHANE_KINETICS_MODELS & conditional 1450 C / 0.25 kPa bounds
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.has('m6-high-t-soot'), true);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.has('m7-high-t-pah-soot'), true);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.has('m9-methane-creck-pah'), true);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.size, 3);
  assert.equal(isHighTempMethaneKinetics('m6-high-t-soot'), true);
  assert.equal(isHighTempMethaneKinetics('m7-high-t-pah-soot'), true);
  assert.equal(isHighTempMethaneKinetics('m3-lh-pathway'), false);
  assert.equal(isHighTempMethaneKinetics('m6-propane-pathway'), false);

  assert.equal(isKineticsModelCompatibleWithGas('m7-high-t-pah-soot', 'methane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m7-high-t-pah-soot', 'propane'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m7-high-t-pah-soot', 'argon'), false);
  assert.deepEqual(temperatureBoundsForKinetics('m7-high-t-pah-soot'), [800, 1450]);
  assert.deepEqual(pressureBoundsForKinetics('m7-high-t-pah-soot'), [0.25, 100]);
  assert.deepEqual(sweepBoundsForParameter('temperature', 'm7-high-t-pah-soot'), [800, 1450]);
  assert.deepEqual(sweepBoundsForParameter('pressure', 'm7-high-t-pah-soot'), [0.25, 100]);
  assert.deepEqual(sweepBoundsForParameter('temperature', 'legacy'), [800, 1300]);
  assert.deepEqual(sweepBoundsForParameter('pressure', 'legacy'), [1, 100]);

  // Gas auto-guard disables m7-high-t-pah-soot for propane and includes it for methaneOnly CVI-7/1 trials
  const propaneOpts = kineticsModelOptions('m6-propane-pathway', { gas: 'propane' });
  assert.match(propaneOpts, /value="m7-high-t-pah-soot"  disabled>/);
  const methaneOpts = kineticsModelOptions('m7-high-t-pah-soot', { gas: 'methane' });
  assert.match(methaneOpts, /value="m7-high-t-pah-soot" selected>/);
  const cviMethaneOpts = kineticsModelOptions('legacy', { methaneOnly: true });
  assert.equal(cviMethaneOpts.includes('m7-high-t-pah-soot'), true);
  assert.equal(cviMethaneOpts.includes('m6-propane-pathway'), false);

  // Sweep panel emits 1450 C and 0.25 kPa min/max attributes for m7-high-t-pah-soot
  const sweepTempHtml = withLocale('en', () => sweepPanel(null, {
    parameter: 'temperature', minValue: 1100, maxValue: 1400, steps: 6, running: false,
  }, 'm7-high-t-pah-soot'));
  assert.match(sweepTempHtml, /id="sweep-max"[^>]*min="800" max="1450"/);
  const sweepPressHtml = withLocale('en', () => sweepPanel(null, {
    parameter: 'pressure', minValue: 0.5, maxValue: 10, steps: 6, running: false,
  }, 'm7-high-t-pah-soot'));
  assert.match(sweepPressHtml, /id="sweep-min"[^>]*min="0\.25" max="100"/);

  // M7-A m7-dual-scale-tow validation: compatible with methane/propane and all kinetics; rejects two-scale & OpenFOAM
  for (const [gas, kin] of [
    ['methane', 'legacy'],
    ['methane', 'm3-lh-pathway'],
    ['methane', 'm6-high-t-soot'],
    ['methane', 'm7-high-t-pah-soot'],
    ['propane', 'legacy'],
    ['propane', 'm6-propane-pathway'],
  ] as const) {
    const cfg = validateConfig({ ...DEFAULT, gas, microstructureModel: 'm7-dual-scale-tow', kineticsModel: kin });
    assert.equal(cfg.microstructureModel, 'm7-dual-scale-tow');
    assert.equal(cfg.kineticsModel, kin);
  }
  assert.throws(() => validateConfig({ ...DEFAULT, microstructureModel: 'm7-dual-scale-tow', couplingMode: 'two-scale', layout: 'stack' }), /two-scale|双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, microstructureModel: 'm7-dual-scale-tow', solverEngine: 'openfoam-cantera' }), /Python FVM/);

  // M7-B m7-high-t-pah-soot validation: unlocks 1450 C & 0.25 kPa across root, zones, and schedule
  const m7HighT = validateConfig({
    ...DEFAULT,
    gas: 'methane',
    microstructureModel: 'm7-dual-scale-tow',
    kineticsModel: 'm7-high-t-pah-soot',
    wallReactionMode: 'graphite-wall',
    temperature: 1450,
    pressure: 0.25,
    zoneTemperatures: [1350, 1400, 1450],
    schedule: [{ hours: 12, temperature: 1420, pressure: 0.27, flow: 2, ramp: false, flip: false, stripDepthMm: 0 }],
  });
  assert.equal(m7HighT.temperature, 1450);
  assert.equal(m7HighT.pressure, 0.25);
  assert.equal(m7HighT.microstructureModel, 'm7-dual-scale-tow');
  assert.equal(m7HighT.kineticsModel, 'm7-high-t-pah-soot');
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', temperature: 1451 }), /1450/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', pressure: 0.2 }), /0\.25/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm7-high-t-pah-soot' }), /甲烷/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'argon', kineticsModel: 'm7-high-t-pah-soot' }), /甲烷/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', solverEngine: 'openfoam-cantera' }), /Python FVM/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', couplingMode: 'two-scale', layout: 'stack' }), /双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', mechanismYaml: 'description: custom' }), /Cantera/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', hydrogenSiteSaturation: true }), /互斥/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', hydrogenSiteSaturation: 'local' }), /互斥/);

  // Calibrated provenance demotes to manual on M7 microstructure or kinetics
  const calBase = {
    ...DEFAULT,
    kineticScale: 1.15,
    kineticScaleSource: 'calibrated' as const,
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  };
  assert.equal(validateConfig({ ...calBase, microstructureModel: 'm7-dual-scale-tow' }).kineticScaleSource, 'manual');
  assert.equal(validateConfig({ ...calBase, kineticsModel: 'm7-high-t-pah-soot' }).kineticScaleSource, 'manual');
  assert.equal(validateConfig({ ...calBase, kineticScaleSource: 'multi-calibrated', microstructureModel: 'm7-dual-scale-tow' }).kineticScaleSource, 'manual');
});

test('M7 validationTable trial banners (zero CVI-7/1), transferTable M7 header, heavyPah species label, and WINDOW_M7_* codes in en (0 CJK) and zh-CN', () => {
  const metric = { value: 2.8, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      knownGap: 'Single-preform proxy',
      target: { finalTotalPorosityPct: 25 },
      prediction: { finalPorosityPct: 24.4 },
      error: { densityGainRelativePct: 1.4, transientMeanAbsDensityGainRelativePct: null, radialRmsDensityErrorGcm3: null },
    }],
    li2008Source: { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: 'Single slice' },
  };
  const fakeScorecard = {
    protocol: 'CVI-7/1',
    metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
  };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.04, limit: 0.1, stretch: 0.05, passed: true },
    worstCarbonPct: { value: 0.1, limit: 1, stretch: 0.1, passed: true },
  };

  for (const patch of [
    { microstructureModel: 'm7-dual-scale-tow' as MicrostructureModel },
    { kineticsModel: 'm7-high-t-pah-soot' as KineticsModel },
    { microstructureModel: 'm7-dual-scale-tow' as MicrostructureModel, kineticsModel: 'm7-high-t-pah-soot' as KineticsModel },
  ]) {
    const run: Matrix = { ...catalog, ...patch, scorecard: fakeScorecard, developmentMetrics: devMetrics };
    const zhHtml = withLocale('zh-CN', () => validationTable(catalog, run, 'standard'));
    assert.match(zhHtml, /class="audit-warn"/);
    assert.doesNotMatch(zhHtml, /CVI-7/);
    const enHtml = withLocale('en', () => validationTable(catalog, run, 'standard'));
    assert.match(enHtml, /class="audit-warn"/);
    assert.doesNotMatch(enHtml, /CVI-7/);
    assert.equal(/[\u4e00-\u9fff]/.test(enHtml), false, 'English M7 validationTable must contain zero CJK');
  }

  // transferTable displays M7 trial setup cleanly
  const m7TransferRun: Matrix = {
    ...catalog,
    microstructureModel: 'm7-dual-scale-tow',
    kineticsModel: 'm7-high-t-pah-soot',
    li2008Transfer: {
      source: catalog.li2008Source!,
      macroSteps: 4,
      boundary: 'proxy',
      microstructureModel: 'm7-dual-scale-tow',
      kineticsModel: 'm7-high-t-pah-soot',
      cases: [{
        fiberVolumeFractionPct: 7.1,
        speciesIterations: 12,
        curve: { rmseGcm3: 0.035, maxAbsErrorGcm3: 0.06, points: [{ timeHours: 30, targetDensityGcm3: 1.0, predictedDensityGcm3: 1.01 }] },
        profiles: [],
      }],
    },
  };
  const m7TransferEn = withLocale('en', () => validationTable(catalog, m7TransferRun));
  assert.match(m7TransferEn, /M7 trial setup:[\s\S]*m7-dual-scale-tow[\s\S]*m7-high-t-pah-soot/);
  assert.equal(/[\u4e00-\u9fff]/.test(m7TransferEn), false);
  const m7TransferZh = withLocale('zh-CN', () => validationTable(catalog, m7TransferRun));
  assert.match(m7TransferZh, /M7 试算配置：[\s\S]*m7-dual-scale-tow[\s\S]*m7-high-t-pah-soot/);

  // Species metric label for 6th species heavyPah
  const enPahSpecies = withLocale('en', () => speciesMetricLabel('heavyPah'));
  assert.equal(/[\u4e00-\u9fff]/.test(enPahSpecies), false);
  assert.match(enPahSpecies, /Heavy PAH/i);
  assert.match(withLocale('zh-CN', () => speciesMetricLabel('heavyPah')), /重质芳烃/);

  // Both new M7 WINDOW_* codes localize cleanly in en (0 CJK) and zh-CN
  const m7Codes = ['WINDOW_M7_DUAL_SCALE_TOW', 'WINDOW_M7_HIGH_T_PAH_SOOT'];
  const m7Validation = {
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: 'stale',
    windowIssues: ['旧中文1', '旧中文2'],
    windowIssueCodes: m7Codes,
    windowIssueEntries: m7Codes.map(code => ({ code, params: {} })),
    requiredForPaperReproduction: [],
  };
  const enIssues = withLocale('en', () => formatValidationIssues(m7Validation));
  assert.equal(enIssues.length, 2);
  for (const line of enIssues) assert.equal(/[\u4e00-\u9fff]/.test(line), false, `CJK in en window issue: ${line}`);
  assert.match(enIssues[0], /m7-dual-scale-tow/i);
  assert.match(enIssues[1], /m7-high-t-pah-soot/i);

  const zhIssues = withLocale('zh-CN', () => formatValidationIssues(m7Validation));
  assert.equal(zhIssues.length, 2);
  assert.match(zhIssues[0], /m7-dual-scale-tow/);
  assert.match(zhIssues[1], /m7-high-t-pah-soot/);
});

test('M7 diagnostics.dualScale and heavy-PAH outletPahPpm / peakPahMolM3 render cleanly in auditSummary, report.ts, and ProductionPanels', async () => {
  const dualScale: DualScaleDiagnostics = {
    meanEpsMicro: 0.013,
    meanEpsMacro: 0.133,
    meanMacroCoatingUm: 20.13,
    meanMicroCoatingUm: 1.82,
    meanTowEffectiveness: 0.561,
    closedMicroFraction: 1.0,
    closedMacroFraction: 0.0,
    initialPartition: { vTow: 0.3103, epsMicro0: 0.1303, epsMacro0: 0.6897 },
  };
  const audit = {
    carbonLimitPct: 1,
    carbonImbalancePct: 0.00003,
    maxInstantaneousCarbonImbalancePct: 0.000004,
    carbonImbalanceG: 2e-7,
    maxFlowImbalancePct: 0.008,
    solidInventoryDefectG: 8.88e-15,
    maxAbsEnergyEquationDefectW: null,
    sootCarbonLossPct: 36.72,
    sootYieldPct: 48.2,
    sootFluxMolS: 0.0011,
    sootAerosolG: 1.28,
    peakSootAreaMInv: 21.4,
    wallDepositionPct: 5.34,
    wallFluxMolS: 0.00016,
    wallDepositedG: 0.186,
    outletPahPpm: 42.93,
    peakPahMolM3: 1.85e-4,
    pahFluxMolS: 3.1e-7,
    pahCarbonFluxMolS: 4.96e-6,
  };

  const auditEn = withLocale('en', () => auditSummary(audit, {
    m6Active: true,
    m7PahActive: true,
    wallActive: true,
    dualScale,
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(auditEn), false);
  assert.match(auditEn, /Outlet Heavy PAH \(C₁₆H₁₀\)[\s\S]*42\.93 ppm/);
  assert.match(auditEn, /Peak Heavy PAH Conc\.[\s\S]*1\.85e-4 mol\/m³/);
  assert.match(auditEn, /Mean ε_micro \/ ε_macro[\s\S]*0\.013 \/ 0\.133/);
  assert.match(auditEn, /Inter-Tow Coating δ_macro \(µm\)[\s\S]*20\.13 µm/);
  assert.match(auditEn, /Intra-Tow η_tow[\s\S]*0\.561/);
  assert.match(auditEn, /Micro-Sealed %[\s\S]*100\.0%/);

  const auditZh = withLocale('zh-CN', () => auditSummary(audit, {
    m6Active: true,
    m7PahActive: true,
    wallActive: true,
    dualScale,
  }));
  assert.match(auditZh, /出口重质芳烃 \(C₁₆H₁₀\)[\s\S]*42\.93 ppm/);
  assert.match(auditZh, /峰值重质芳烃浓度[\s\S]*1\.85e-4 mol\/m³/);
  assert.match(auditZh, /平均微孔 \/ 大孔孔隙率 ε_micro \/ ε_macro[\s\S]*0\.013 \/ 0\.133/);
  assert.match(auditZh, /束间涂层厚度 δ_macro \(µm\)[\s\S]*20\.13 µm/);
  assert.match(auditZh, /束内有效因子 η_tow[\s\S]*0\.561/);
  assert.match(auditZh, /微孔封闭比例[\s\S]*100\.0%/);

  const sim = simulate(validateConfig({
    ...DEFAULT,
    microstructureModel: 'm7-dual-scale-tow',
    kineticsModel: 'm7-high-t-pah-soot',
    wallReactionMode: 'graphite-wall',
    temperature: 1300,
    pressure: 2.67,
    hours: 18,
  }));
  sim.sootRisk = {
    riskIndex: 0.86,
    level: 'high',
    peakLocationMm: [0, 70, 0],
    recommendation: 'High soot risk',
    sootCarbonLossPct: 36.72,
    sootYieldPct: 48.2,
    peakSootAreaMInv: 21.4,
    wallDepositionPct: 5.34,
    outletPahPpm: 42.93,
    peakPahMolM3: 1.85e-4,
    pahFluxMolS: 3.1e-7,
    pahCarbonFluxMolS: 4.96e-6,
  };
  sim.diagnostics = {
    pressureDropPa: 0.14,
    massImbalancePct: 0.008,
    reynolds: 3.0,
    carbonEfficiencyPct: 16.2,
    meanThiele: 0.72,
    maxThiele: 1.28,
    crustingRatio: 1.18,
    feltMeanTempC: 1300,
    feltDeltaTempC: 9,
    thermalPowerKw: 4.8,
    emPowerKw: 0,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    finalMeanDensity: 0.871,
    finalUniformity: 91,
    finalGainG: 16.5,
    finalPorosityPct: 42,
    converged: true,
    numericalAudit: audit,
    dualScale,
    sootCarbonLossPct: 36.72,
    sootYieldPct: 48.2,
    wallDepositionPct: 5.34,
    outletPahPpm: 42.93,
    peakPahMolM3: 1.85e-4,
    pahFluxMolS: 3.1e-7,
    pahCarbonFluxMolS: 4.96e-6,
  };

  const reportEn = withLocale('en', () => generateEngineeringReportHtml(sim, 0));
  assert.equal(/[\u4e00-\u9fff]/.test(reportEn), false);
  assert.match(reportEn, /M7 dual-scale tow microstructure trial/);
  assert.match(reportEn, /M7 heavy-PAH high-T \/ low-P methane kinetics trial/);
  assert.match(reportEn, /Outlet Heavy PAH \(C₁₆H₁₀\)[\s\S]*42\.93 ppm/);
  assert.match(reportEn, /peak 1\.85e-4 mol\/m³/);
  assert.match(reportEn, /0\.013 \/ 0\.133[\s\S]*micro-sealed 100\.0%/);
  assert.match(reportEn, /20\.13 µm · η=0\.561/);

  const reportZh = withLocale('zh-CN', () => generateEngineeringReportHtml(sim, 0));
  assert.match(reportZh, /M7 双尺度纤维束微结构试算/);
  assert.match(reportZh, /M7 重质芳烃高温低压甲烷动力学试算/);
  assert.match(reportZh, /出口重质芳烃 \(C₁₆H₁₀\)[\s\S]*42\.93 ppm/);
  assert.match(reportZh, /峰值 1\.85e-4 mol\/m³/);
  assert.match(reportZh, /0\.013 \/ 0\.133[\s\S]*微孔封闭 100\.0%/);
  assert.match(reportZh, /20\.13 µm · η=0\.561/);

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker {}',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const { ProductionPanels } = await import('../src/ui/production-panels.ts');
    const prodPanel = new ProductionPanels();
    const prodEn = withLocale('en', () => prodPanel.renderMarkup(sim));
    assert.equal(/[\u4e00-\u9fff]/.test(prodEn), false);
    assert.match(prodEn, /Outlet PAH 42\.93 ppm/);
    assert.match(prodEn, /Peak PAH 1\.85e-4 mol\/m³/);
    assert.match(prodEn, /Dual-Scale Tow: Mean ε_micro \/ ε_macro 0\.013 \/ 0\.133 · Inter-Tow Coating δ_macro 20\.13 µm · Intra-Tow η_tow 0\.561 · Micro-Sealed 100\.0%/);

    const prodZh = withLocale('zh-CN', () => prodPanel.renderMarkup(sim));
    assert.match(prodZh, /出口重质 PAH 42\.93 ppm/);
    assert.match(prodZh, /峰值 PAH 1\.85e-4 mol\/m³/);
    assert.match(prodZh, /双尺度纤维束：平均微孔\/大孔 ε 0\.013 \/ 0\.133 · 束间涂层 δ_macro 20\.13 µm · 束内有效因子 η_tow 0\.561 · 微孔封闭 100\.0%/);
  } finally {
    hooks.deregister();
  }
});

test('M7 12-preset blind union table renders maxPahPpm, borderMapeMacro, symmetric CH4/C3H8 compatibility & skip rows, and zero score-cell', () => {
  const all12Presets = [
    { id: 'legacy', label: 'Legacy', microstructureModel: 'legacy' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'ts-bosanquet', label: 'M3 TS', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'rikvold-stell-ts', label: 'M3 RS-TS', microstructureModel: 'rikvold-stell-ts' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'm3-lh-saturated', label: 'M3 LH Sat', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-saturated' as const, supportedGases: ['methane' as const] },
    { id: 'm3-lh-pathway', label: 'M3 LH Path', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm6-propane-pathway', label: 'M6 Propane', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm6-high-t-soot', label: 'M6 High-T Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm6-high-t-soot-wall', label: 'M6 High-T Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm7-dual-scale-propane', label: 'M7 Dual-Scale Propane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm7-dual-scale-methane', label: 'M7 Dual-Scale Methane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot', label: 'M7 Heavy-PAH Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot-wall', label: 'M7 Heavy-PAH Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
  ];
  assert.equal(all12Presets.length, 12);

  // Verify gas compatibility both with supportedGases and fallback via kineticsModel
  const byId = Object.fromEntries(all12Presets.map(p => [p.id, p]));
  assert.equal(isPresetPropaneCompatible(byId['m7-dual-scale-propane']), true);
  assert.equal(isPresetMethaneCompatible(byId['m7-dual-scale-propane']), false);
  assert.equal(isPresetPropaneCompatible({ kineticsModel: 'm6-propane-pathway' }), true);
  assert.equal(isPresetMethaneCompatible({ kineticsModel: 'm6-propane-pathway' }), false);

  for (const id of ['m7-dual-scale-methane', 'm7-high-t-pah-soot', 'm7-high-t-pah-soot-wall']) {
    assert.equal(isPresetPropaneCompatible(byId[id]), false, `${id} must be CH4-only`);
    assert.equal(isPresetMethaneCompatible(byId[id]), true, `${id} must support CH4`);
    assert.equal(isPresetPropaneCompatible({ kineticsModel: byId[id].kineticsModel }), false);
    assert.equal(isPresetMethaneCompatible({ kineticsModel: byId[id].kineticsModel }), true);
  }

  const m7BlindPayload = {
    protocol: 'Phase-M7-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'standard',
    elapsedSec: 12.4,
    results: {
      'sohda1997-tanso-methane': {
        sourceId: 'sohda1997-tanso-methane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm6-high-t-soot-wall',
            wallReactionMode: 'graphite-wall',
            displaySummary: {
              primaryMetrics: [
                { key: 'axial45Rmse', label: 'Axial 45-pt RMSE', value: 2.431, unit: 'µm/h' },
                { key: 'maxSootLoss', label: 'Max Soot Loss', value: 78.95, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0001,
              elapsedSec: 2.3,
            },
          },
          {
            modelPreset: 'm7-high-t-pah-soot-wall',
            wallReactionMode: 'graphite-wall',
            displaySummary: {
              primaryMetrics: [
                { key: 'axial45Rmse', label: 'Axial 45-pt RMSE', value: 2.013, unit: 'µm/h' },
                { key: 'maxSootLoss', label: 'Max Soot Loss', value: 77.63, unit: '%' },
                { key: 'maxPahPpm', label: 'Max Heavy PAH', value: 59.77, unit: 'ppm' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.00001,
              elapsedSec: 2.8,
            },
          },
          {
            modelPreset: 'm7-dual-scale-propane',
            skipped: true,
            skipCode: 'PRESET_PROPANE_ONLY',
            skipReason: 'Propane only',
          },
        ],
      },
      'vignoles2012-lcts-propane': {
        sourceId: 'vignoles2012-lcts-propane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm6-propane-pathway',
            displaySummary: {
              primaryMetrics: [
                { key: 'borderMape', label: 'Border MAPE', value: 39.45, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0002,
              elapsedSec: 1.9,
            },
          },
          {
            modelPreset: 'm7-dual-scale-propane',
            microstructureModel: 'm7-dual-scale-tow',
            kineticsModel: 'm6-propane-pathway',
            displaySummary: {
              primaryMetrics: [
                { key: 'borderMape', label: 'Border MAPE', value: 45.67, unit: '%' },
                { key: 'borderMapeMacro', label: 'Border Macro MAPE', value: 130.08, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 0.0001,
              elapsedSec: 2.1,
            },
          },
          {
            modelPreset: 'm7-dual-scale-methane',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
            skipReason: 'Methane only',
          },
          {
            modelPreset: 'm7-high-t-pah-soot',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
            skipReason: 'Methane only',
          },
        ],
      },
    },
  };

  const enHtml = withLocale('en', () => blindValidationResultsHtml(m7BlindPayload));
  assert.equal(/[\u4e00-\u9fff]/.test(enHtml), false, 'English M7 blind union table must contain zero CJK');
  assert.doesNotMatch(enHtml, /score-cell|\bPass\b|达标/);
  // Sohda union table includes maxPahPpm column with '—' for M6 and 59.77 for M7, plus colspan=6 for skipped M7 propane preset
  assert.match(enHtml, /<th>Axial 45-pt RMSE \(µm\/h\)<\/th><th>Max Soot Loss \(%\)<\/th><th>Max Heavy PAH \(ppm\)<\/th>/);
  assert.match(enHtml, /<th scope="row">m6-high-t-soot-wall<\/th>\s*<td>2\.431<\/td><td>78\.95<\/td><td>—<\/td>/);
  assert.match(enHtml, /<th scope="row">m7-high-t-pah-soot-wall<\/th>\s*<td>2\.013<\/td><td>77\.63<\/td><td>59\.77<\/td>/);
  assert.match(enHtml, /<th scope="row">m7-dual-scale-propane<\/th><td colspan="6" class="blind-skipped-cell">Skipped — Propane-only M7 dual-scale propane preset \(methane dataset\)<\/td>/);
  // Vignoles union table includes borderMapeMacro column with '—' for M6 and 130.1 for M7 (abs>=100 -> 1 decimal), plus colspan=5 for skipped M7 CH4 presets
  assert.match(enHtml, /<th>Border MAPE \(%\)<\/th><th>Border Macro MAPE \(%\)<\/th>/);
  assert.match(enHtml, /<th scope="row">m6-propane-pathway<\/th>\s*<td>39\.45<\/td><td>—<\/td>/);
  assert.match(enHtml, /<th scope="row">m7-dual-scale-propane<\/th>\s*<td>45\.67<\/td><td>130\.1<\/td>/);
  assert.match(enHtml, /<th scope="row">m7-dual-scale-methane<\/th><td colspan="5" class="blind-skipped-cell">Skipped — Methane-only M7 kinetics preset \(propane dataset\)<\/td>/);
  assert.match(enHtml, /<th scope="row">m7-high-t-pah-soot<\/th><td colspan="5" class="blind-skipped-cell">Skipped — Methane-only M7 kinetics preset \(propane dataset\)<\/td>/);

  const zhHtml = withLocale('zh-CN', () => blindValidationResultsHtml(m7BlindPayload));
  assert.doesNotMatch(zhHtml, /score-cell|\bPass\b|达标/);
  assert.match(zhHtml, /已跳过 — M7 双尺度丙烷预设仅支持丙烷（甲烷数据集）/);
  assert.match(zhHtml, /已跳过 — M7 动力学预设仅支持甲烷（丙烷数据集）/);
});

test('M7 offline refusal guards, hydrateBackendSimulation dualScale & heavy-PAH passthrough, and UI wiring', async () => {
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
    const m7Cases = [
      validateConfig({ ...DEFAULT, microstructureModel: 'm7-dual-scale-tow' }),
      validateConfig({ ...DEFAULT, gas: 'propane', microstructureModel: 'm7-dual-scale-tow', kineticsModel: 'm6-propane-pathway' }),
      validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm7-high-t-pah-soot', temperature: 1400, pressure: 0.5 }),
      validateConfig({ ...DEFAULT, gas: 'methane', microstructureModel: 'm7-dual-scale-tow', kineticsModel: 'm7-high-t-pah-soot' }),
    ];
    for (const cfg of m7Cases) {
      setLocale('en');
      await assert.rejects(() => client.calculateWorker(cfg), err => {
        assert.ok(err instanceof Error);
        assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
        return /M7.*Python FVM/i.test(err.message);
      });
      await assert.rejects(() => client.calculate(cfg), /M7.*Python FVM/i);

      setLocale('zh-CN');
      await assert.rejects(() => client.calculateWorker(cfg), /M7 可选物理试算选项.*Python FVM/);
      await assert.rejects(() => client.calculate(cfg), /M7 可选物理试算选项.*Python FVM/);
    }

    // Verify hydrateBackendSimulation preserves additive M7 dualScale & heavy-PAH fields
    const hydrated = client.hydrateBackendSimulation({
      config: m7Cases[3],
      cells: [],
      frames: [],
      volume: 10,
      initialMass: 2,
      sootRisk: {
        riskIndex: 0.88,
        level: 'high',
        peakLocationMm: [0, 60, 0],
        recommendation: 'High soot',
        sootCarbonLossPct: 38.37,
        sootYieldPct: 49.1,
        outletPahPpm: 40.06,
        peakPahMolM3: 1.42e-4,
        pahFluxMolS: 2.8e-7,
        pahCarbonFluxMolS: 4.48e-6,
      },
      diagnostics: {
        pressureDropPa: 0.12,
        massImbalancePct: 0.005,
        reynolds: 2.5,
        carbonEfficiencyPct: 19,
        meanThiele: 0.55,
        maxThiele: 1.02,
        crustingRatio: 1.12,
        feltMeanTempC: 1300,
        feltDeltaTempC: 8,
        thermalPowerKw: 4.1,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 0.87,
        finalUniformity: 91,
        finalGainG: 14,
        finalPorosityPct: 48,
        dualScale: {
          meanEpsMicro: 0.013,
          meanEpsMacro: 0.284,
          meanMacroCoatingUm: 12.76,
          meanMicroCoatingUm: 1.45,
          meanTowEffectiveness: 0.368,
          closedMicroFraction: 1.0,
          closedMacroFraction: 0.0,
          initialPartition: { vTow: 0.3103, epsMicro0: 0.1303, epsMacro0: 0.6897 },
        },
        outletPahPpm: 40.06,
        peakPahMolM3: 1.42e-4,
        pahFluxMolS: 2.8e-7,
        pahCarbonFluxMolS: 4.48e-6,
        numericalAudit: {
          carbonImbalancePct: 0.00001,
          carbonImbalanceG: 1e-7,
          maxFlowImbalancePct: 0.005,
          solidInventoryDefectG: 7.1e-15,
          maxAbsEnergyEquationDefectW: null,
          outletPahPpm: 40.06,
          peakPahMolM3: 1.42e-4,
          pahFluxMolS: 2.8e-7,
          pahCarbonFluxMolS: 4.48e-6,
        },
      },
      provenance: {
        parameterHash: 'm7hash',
        hashFormat: 'sha256',
        solverVersion: '2.0.0',
        gridResolution: 'standard',
        kineticScaleSource: 'nominal',
        kineticScaleModelVersion: 'legacy',
        microstructureModel: 'm7-dual-scale-tow',
        kineticsModel: 'm7-high-t-pah-soot',
      },
    });
    assert.equal(hydrated.diagnostics?.dualScale?.meanEpsMicro, 0.013);
    assert.equal(hydrated.diagnostics?.dualScale?.meanEpsMacro, 0.284);
    assert.equal(hydrated.diagnostics?.dualScale?.meanMacroCoatingUm, 12.76);
    assert.equal(hydrated.diagnostics?.dualScale?.meanTowEffectiveness, 0.368);
    assert.equal(hydrated.diagnostics?.dualScale?.closedMicroFraction, 1.0);
    assert.equal(hydrated.diagnostics?.dualScale?.initialPartition?.epsMacro0, 0.6897);
    assert.equal(hydrated.diagnostics?.outletPahPpm, 40.06);
    assert.equal(hydrated.diagnostics?.numericalAudit?.outletPahPpm, 40.06);
    assert.equal(hydrated.diagnostics?.numericalAudit?.peakPahMolM3, 1.42e-4);
    assert.equal(hydrated.diagnostics?.numericalAudit?.pahCarbonFluxMolS, 4.48e-6);
    assert.equal(hydrated.sootRisk?.outletPahPpm, 40.06);
    assert.equal(hydrated.provenance?.microstructureModel, 'm7-dual-scale-tow');
    assert.equal(hydrated.provenance?.kineticsModel, 'm7-high-t-pah-soot');
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }

  // Verify M7 UI controls, hints, and bounds helpers are wired across workbench, main, studies, and results
  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const results = readFileSync(resolve(root, 'src/ui/results.ts'), 'utf8');

  assert.ok(workbench.includes('id="m7-physics-hint"'));
  assert.ok(main.includes('isExtendedTpKinetics(') || main.includes('isHighTempMethaneKinetics('));
  assert.ok(main.includes('sweepBoundsForParameter('));
  assert.ok(main.includes("form.elements.namedItem('microstructureModel')"));
  assert.ok(studies.includes('isM7MicrostructureModel('));
  assert.ok(studies.includes('isM7KineticsModel('));
  assert.ok(studies.includes('dualScale: sim?.diagnostics?.dualScale'));
  assert.ok(results.includes('sweepBoundsForParameter('));
});

test('M8 option builders, parsers, gas compatibility, strict guards, 1450C/0.25kPa propane bounds, and provenance demotion', () => {
  assert.equal(parseMicrostructureModel('m8-laminate-crack'), 'm8-laminate-crack');
  assert.equal(parseKineticsModel('m8-propane-pah'), 'm8-propane-pah');
  assert.equal(isM8MicrostructureModel('m8-laminate-crack'), true);
  assert.equal(isM8MicrostructureModel('m7-dual-scale-tow'), false);
  assert.equal(isM8KineticsModel('m8-propane-pah'), true);
  assert.equal(isM8KineticsModel('m7-high-t-pah-soot'), false);

  assert.equal(PROPANE_KINETICS_MODELS.has('m8-propane-pah'), true);
  assert.equal(EXTENDED_TP_KINETICS_MODELS.has('m8-propane-pah'), true);
  assert.equal(isExtendedTpKinetics('m8-propane-pah'), true);
  assert.equal(isExtendedTpKinetics('m7-high-t-pah-soot'), true);
  assert.equal(isExtendedTpKinetics('m6-high-t-soot'), true);
  assert.equal(isExtendedTpKinetics('m6-propane-pathway'), false);
  assert.equal(isHighTempMethaneKinetics('m8-propane-pah'), false);

  assert.equal(isKineticsModelCompatibleWithGas('m8-propane-pah', 'propane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m8-propane-pah', 'methane'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m8-propane-pah', 'argon'), false);

  // Extended T/P bounds unlock 800-1450 C and 0.25-100 kPa for m8-propane-pah
  assert.deepEqual(temperatureBoundsForKinetics('m8-propane-pah'), [800, 1450]);
  assert.deepEqual(pressureBoundsForKinetics('m8-propane-pah'), [0.25, 100]);
  assert.deepEqual(sweepBoundsForParameter('temperature', 'm8-propane-pah'), [800, 1450]);
  assert.deepEqual(sweepBoundsForParameter('pressure', 'm8-propane-pah'), [0.25, 100]);

  const microOptsEn = withLocale('en', () => microstructureModelOptions('m8-laminate-crack'));
  assert.match(microOptsEn, /value="m8-laminate-crack" selected>m8-laminate-crack .*1st-Carbonized Cloth Laminate Crack.*12–35%/);
  assert.equal(/[\u4e00-\u9fff]/.test(microOptsEn), false);

  const kinPropaneEn = withLocale('en', () => kineticsModelOptions('m8-propane-pah', { gas: 'propane' }));
  assert.match(kinPropaneEn, /value="m8-propane-pah" selected>m8-propane-pah .*Propane Heavy-PAH C₁₆H₁₀ \+ CH₄ Bypass \+ Soot/);
  assert.equal(/[\u4e00-\u9fff]/.test(kinPropaneEn), false);

  // Methane-only CVI-7/1 dropdown omits BOTH m6-propane-pathway AND m8-propane-pah
  const cviMethaneOpts = withLocale('en', () => kineticsModelOptions('legacy', { methaneOnly: true }));
  assert.equal(cviMethaneOpts.includes('m6-propane-pathway'), false);
  assert.equal(cviMethaneOpts.includes('m8-propane-pah'), false);
  assert.equal(cviMethaneOpts.includes('m7-high-t-pah-soot'), true);

  // Methane gas disables m8-propane-pah option
  const kinMethaneEn = withLocale('en', () => kineticsModelOptions('legacy', { gas: 'methane' }));
  assert.match(kinMethaneEn, /<option value="m8-propane-pah"  disabled>/);

  // Valid M8 configs: laminate-crack (CH4 & C3H8), m8-propane-pah at 1450 C / 0.25 kPa + schedule + zoneTemperatures + composition
  const validM8LaminateCh4 = validateConfig({
    ...DEFAULT,
    gas: 'methane',
    microstructureModel: 'm8-laminate-crack',
    kineticsModel: 'm3-lh-pathway',
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  });
  assert.equal(validM8LaminateCh4.microstructureModel, 'm8-laminate-crack');
  assert.equal(validM8LaminateCh4.kineticScaleSource, 'manual');

  const validM8PropaneHighT = validateConfig({
    ...DEFAULT,
    gas: 'propane',
    microstructureModel: 'm8-laminate-crack',
    kineticsModel: 'm8-propane-pah',
    wallReactionMode: 'graphite-wall',
    temperature: 1450,
    pressure: 0.25,
    zoneTemperatures: [1420, 1450, 1410],
    schedule: [
      { hours: 6, temperature: 1400, pressure: 0.5, flow: 5, ramp: false, flip: false, stripDepthMm: 0 },
      { hours: 6, temperature: 1450, pressure: 0.25, flow: 5, ramp: true, flip: false, stripDepthMm: 0 },
    ],
    kineticScaleSource: 'multi-calibrated',
  });
  assert.equal(validM8PropaneHighT.kineticsModel, 'm8-propane-pah');
  assert.equal(validM8PropaneHighT.temperature, 1450);
  assert.equal(validM8PropaneHighT.pressure, 0.25);
  assert.equal(validM8PropaneHighT.kineticScaleSource, 'manual');

  // Strict opt-in guards for m8-laminate-crack (coupled python-fvm only; reject two-scale & OpenFOAM)
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'm8-laminate-crack', couplingMode: 'two-scale', layout: 'stack' }),
    /m8-laminate-crack|Python FVM/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, microstructureModel: 'm8-laminate-crack', solverEngine: 'openfoam-cantera' }),
    /m8-laminate-crack|Python FVM/i,
  );

  // Strict opt-in guards for m8-propane-pah (propane only, coupled python-fvm, no YAML, no hydrogenSiteSaturation)
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm8-propane-pah' }),
    /m8-propane-pah|丙烷|propane/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'argon', kineticsModel: 'm8-propane-pah' }),
    /m8-propane-pah|丙烷|propane/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', couplingMode: 'two-scale', layout: 'stack' }),
    /m8-propane-pah|Python FVM/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', solverEngine: 'openfoam-cantera' }),
    /m8-propane-pah|Python FVM/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', mechanismYaml: 'species: [C3H8]' }),
    /m8-propane-pah|YAML/i,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', hydrogenSiteSaturation: true }),
    /甲烷|methane|互斥|exclusive/i,
  );
  // Out-of-bounds T/P still rejected even on m8-propane-pah
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', temperature: 1460 }),
    /temperature/,
  );
  assert.throws(
    () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', pressure: 0.2 }),
    /pressure/,
  );

  const sweepHtml = withLocale('en', () => sweepPanel(
    null,
    { parameter: 'temperature', minValue: 950, maxValue: 1400, steps: 5, running: false },
    'm8-propane-pah',
  ));
  assert.match(sweepHtml, /id="sweep-min"[^>]*min="800" max="1450"/);
  assert.match(sweepHtml, /id="sweep-max"[^>]*min="800" max="1450"/);
});

test('M8 validationTable trial banners (zero CVI-7/1), transferTable M8 header, methane species label, and WINDOW_M8_* codes in en (0 CJK) and zh-CN', () => {
  assert.equal(withLocale('en', () => speciesMetricLabel('methane')), 'Methane CH₄');
  assert.equal(withLocale('zh-CN', () => speciesMetricLabel('methane')), '甲烷 CH₄');

  const steps: SpeciesConvergenceStep[] = [
    {
      stepIndex: 0,
      timeHours: 10,
      mode: 'adaptive',
      iterations: 14,
      converged: true,
      stopReason: 'converged',
      worstSpecies: 'methane',
      worstMetric: 'methane',
      updateNorm: 3.1e-4,
      speciesUpdateNorm: 3.1e-4,
      depositionChange: 8.5e-5,
      depositionIntegralChange: 4.1e-5,
      linearResidualMax: 1e-11,
      instantaneousCarbonImbalancePct: 1.8e-10,
    },
  ];
  const stepTableEn = withLocale('en', () => speciesConvergenceStepTable(steps));
  assert.match(stepTableEn, /Methane CH₄/);
  assert.equal(/[\u4e00-\u9fff]/.test(stepTableEn), false);
  const stepTableZh = withLocale('zh-CN', () => speciesConvergenceStepTable(steps));
  assert.match(stepTableZh, /甲烷 CH₄/);

  const m8WindowCodes = [
    'WINDOW_M8_PROPANE_PAH',
    'WINDOW_M8_LAMINATE_CRACK',
    'WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW',
  ];
  const winEn = withLocale('en', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: m8WindowCodes,
    windowIssueEntries: m8WindowCodes.map(code => ({ code })),
    requiredForPaperReproduction: [],
  }));
  assert.equal(winEn.length, 3);
  for (const msg of winEn) {
    assert.equal(/[\u4e00-\u9fff]/.test(msg), false, `EN M8 window issue must have 0 CJK: ${msg}`);
  }
  assert.match(winEn[0], /m8-propane-pah.*800–1450 °C/);
  assert.match(winEn[1], /m8-laminate-crack.*11\.46 µm/);
  assert.match(winEn[2], /ε₀ > 45%.*m8-laminate-crack/);

  const winZh = withLocale('zh-CN', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: m8WindowCodes,
    windowIssueEntries: m8WindowCodes.map(code => ({ code })),
    requiredForPaperReproduction: [],
  }));
  assert.match(winZh[0], /m8-propane-pah/);
  assert.match(winZh[1], /m8-laminate-crack/);
  assert.match(winZh[2], /ε₀ > 45%/);

  // validationTable excludes M8 trials from CVI-7/1 fixed pass badges
  const baseCatalog: Matrix = {
    quantitativeCases: [],
    li2008Source: { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: 'Proxy' },
  };
  const metric = { value: 9.1, limit: 15, stretch: 10, passed: true };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.25, limit: 0.35, stretch: 0.25, passed: true },
    worstCarbonPct: { value: 0.01, limit: 1.0, stretch: 0.5, passed: true },
  };
  const m8Run: Matrix = {
    ...baseCatalog,
    microstructureModel: 'm8-laminate-crack',
    kineticsModel: 'm8-propane-pah',
    scorecard: { protocol: 'CVI-7/1', metrics: devMetrics },
    developmentMetrics: devMetrics,
    li2008Transfer: {
      source: baseCatalog.li2008Source!,
      macroSteps: 4,
      boundary: 'sealed-2mm',
      microstructureModel: 'm8-laminate-crack',
      kineticsModel: 'm8-propane-pah',
      cases: [],
    },
  };
  const valEn = withLocale('en', () => validationTable(baseCatalog, m8Run, 'standard'));
  assert.equal(/[\u4e00-\u9fff]/.test(valEn), false);
  assert.equal(valEn.includes('CVI-7/1 · Standard Grid'), false, 'M8 trial must never emit fixed CVI-7/1 header');
  assert.match(valEn, /M8 Micro\(m8-laminate-crack\) \+ M8 Kinetics\(m8-propane-pah\) Trial/);
  assert.match(valEn, /M8 pre-carbonized cloth laminate crack microstructure trial/);
  assert.match(valEn, /M8 propane heavy-PAH \+ CH₄ bypass \+ soot kinetics trial/);
  assert.match(valEn, /M8 trial setup: M8 laminate crack/);

  const valZh = withLocale('zh-CN', () => validationTable(baseCatalog, m8Run, 'standard'));
  assert.equal(valZh.includes('CVI-7/1 · 标准网格'), false);
  assert.match(valZh, /M8 微结构\(m8-laminate-crack\) \+ M8 动力学\(m8-propane-pah\)试算/);
  assert.match(valZh, /M8 试算配置：M8 层压裂纹/);
});

test('M8 diagnostics outletCh4MolPct, maxHydrogenImbalancePct, outletPahPpm, soot & wall render in auditSummary, report.ts, and ProductionPanels', async () => {
  const audit = {
    carbonLimitPct: 1,
    carbonImbalancePct: 1.2e-10,
    maxInstantaneousCarbonImbalancePct: 1.8e-10,
    carbonImbalanceG: 1.1e-12,
    maxFlowImbalancePct: 0.004,
    solidInventoryDefectG: 5.33e-15,
    maxAbsEnergyEquationDefectW: null,
    sootCarbonLossPct: 47.59,
    sootYieldPct: 55.1,
    sootFluxMolS: 0.0014,
    sootAerosolG: 0.92,
    peakSootAreaMInv: 18.2,
    wallDepositionPct: 2.44,
    wallFluxMolS: 0.00012,
    wallDepositedG: 0.084,
    outletCh4MolPct: 19.4,
    ch4CarbonFluxMolS: 4.12e-5,
    outletPahPpm: 46.42,
    peakPahMolM3: 2.15e-4,
    pahFluxMolS: 3.4e-7,
    pahCarbonFluxMolS: 5.44e-6,
    maxHydrogenImbalancePct: 1.12e-8,
  };

  const auditEn = withLocale('en', () => auditSummary(audit, {
    m6Active: true,
    m8PropaneActive: true,
    wallActive: true,
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(auditEn), false);
  assert.match(auditEn, /Outlet CH₄ Bypass \(%\)[\s\S]*19\.40%/);
  assert.match(auditEn, /Outlet Heavy PAH \(C₁₆H₁₀\)[\s\S]*46\.42 ppm/);
  assert.match(auditEn, /Max Hydrogen Imbalance[\s\S]*1\.12e-8%/);
  assert.match(auditEn, /Soot Aerosol Carbon Loss[\s\S]*47\.59%/);
  assert.match(auditEn, /Hot Wall Carbon Deposition[\s\S]*2\.44%/);

  const auditZh = withLocale('zh-CN', () => auditSummary(audit, {
    m6Active: true,
    m8PropaneActive: true,
    wallActive: true,
  }));
  assert.match(auditZh, /出口 CH₄ 旁路 \(%\)[\s\S]*19\.40%/);
  assert.match(auditZh, /出口重质芳烃 \(C₁₆H₁₀\)[\s\S]*46\.42 ppm/);
  assert.match(auditZh, /最大氢守恒偏差[\s\S]*1\.12e-8%/);

  const sim = simulate(validateConfig({
    ...DEFAULT,
    gas: 'propane',
    microstructureModel: 'm8-laminate-crack',
    kineticsModel: 'm8-propane-pah',
    wallReactionMode: 'graphite-wall',
    temperature: 1300,
    pressure: 2.67,
    hours: 10,
  }));
  sim.sootRisk = {
    riskIndex: 0.91,
    level: 'high',
    peakLocationMm: [0, 80, 0],
    recommendation: 'High soot risk',
    sootCarbonLossPct: 47.59,
    sootYieldPct: 55.1,
    peakSootAreaMInv: 18.2,
    wallDepositionPct: 2.44,
    outletCh4MolPct: 19.4,
    ch4CarbonFluxMolS: 4.12e-5,
    outletPahPpm: 46.42,
    peakPahMolM3: 2.15e-4,
    pahFluxMolS: 3.4e-7,
    pahCarbonFluxMolS: 5.44e-6,
  };
  sim.diagnostics = {
    pressureDropPa: 0.16,
    massImbalancePct: 0.004,
    reynolds: 2.8,
    carbonEfficiencyPct: 18.4,
    meanThiele: 0.88,
    maxThiele: 1.45,
    crustingRatio: 1.21,
    feltMeanTempC: 1300,
    feltDeltaTempC: 7,
    thermalPowerKw: 4.2,
    emPowerKw: 0,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    finalMeanDensity: 1.456,
    finalUniformity: 88,
    finalGainG: 14.2,
    finalPorosityPct: 16,
    converged: true,
    numericalAudit: audit,
    sootCarbonLossPct: 47.59,
    sootYieldPct: 55.1,
    wallDepositionPct: 2.44,
    outletCh4MolPct: 19.4,
    ch4CarbonFluxMolS: 4.12e-5,
    outletPahPpm: 46.42,
    peakPahMolM3: 2.15e-4,
    maxHydrogenImbalancePct: 1.12e-8,
  };

  const reportEn = withLocale('en', () => generateEngineeringReportHtml(sim, 0));
  assert.equal(/[\u4e00-\u9fff]/.test(reportEn), false);
  assert.match(reportEn, /M8 cloth-laminate crack microstructure trial/);
  assert.match(reportEn, /M8 propane heavy-PAH \+ CH₄ bypass kinetics trial/);
  assert.match(reportEn, /Outlet CH₄ Bypass \(%\)[\s\S]*19\.40% · H imbal\. 1\.12e-8%/);
  assert.match(reportEn, /Outlet Heavy PAH \(C₁₆H₁₀\)[\s\S]*46\.42 ppm/);

  const reportZh = withLocale('zh-CN', () => generateEngineeringReportHtml(sim, 0));
  assert.match(reportZh, /M8 一次炭化碳布层压裂纹微结构试算/);
  assert.match(reportZh, /M8 丙烷重质芳烃与 CH₄ 旁路动力学试算/);
  assert.match(reportZh, /出口 CH₄ 旁路 \(%\)[\s\S]*19\.40% · H 偏差 1\.12e-8%/);

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker {}',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const { ProductionPanels } = await import('../src/ui/production-panels.ts');
    const prodPanel = new ProductionPanels();
    const prodEn = withLocale('en', () => prodPanel.renderMarkup(sim));
    assert.equal(/[\u4e00-\u9fff]/.test(prodEn), false);
    assert.match(prodEn, /Outlet CH₄ 19\.40%/);
    assert.match(prodEn, /Outlet PAH 46\.42 ppm/);
    assert.match(prodEn, /H imbal\. 1\.12e-8%/);

    const prodZh = withLocale('zh-CN', () => prodPanel.renderMarkup(sim));
    assert.match(prodZh, /出口 CH₄ 19\.40%/);
    assert.match(prodZh, /出口重质 PAH 46\.42 ppm/);
    assert.match(prodZh, /氢守恒偏差 1\.12e-8%/);
  } finally {
    hooks.deregister();
  }
});

test('M8 8-dataset / 17-preset blind UI renders burgio2014 & sohda1998, 5 M8 presets, symmetric skips, pilot-met ledger, and zero score-cell/Pass', () => {
  const m8Presets = [
    { id: 'm8-propane-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah-wall', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['propane' as const] },
    { id: 'm8-laminate-methane', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm8-laminate-propane-pah', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
  ];
  for (const p of m8Presets) {
    const labelEn = withLocale('en', () => blindPresetLabel(p));
    assert.equal(/[\u4e00-\u9fff]/.test(labelEn), false, `EN preset label ${p.id} must have 0 CJK`);
    assert.ok(labelEn.length > p.id.length);
    const labelZh = withLocale('zh-CN', () => blindPresetLabel(p));
    assert.ok(labelZh.includes('M8'));
  }
  assert.equal(isPresetPropaneCompatible({ kineticsModel: 'm8-propane-pah' }), true);
  assert.equal(isPresetMethaneCompatible({ kineticsModel: 'm8-propane-pah' }), false);

  const m8CatalogDatasets: BlindCatalogDataset[] = [
    {
      sourceId: 'burgio2014-enea-pilot-methane',
      citation: 'Burgio et al., Frattura ed Integrita Strutturale 30 (2014) 68–74',
      doi: '10.3221/IGF-ESIS.30.10',
      lab: 'ENEA Faenza & Univ. Bologna (Italy)',
      labLineage: 'independent-lab',
      furnace: 'Vertical graphite hot-wall tube ID=300 mm, H=700 mm',
      precursorGas: 'methane',
      gasBasis: '25% CH4 / 75% H2, 3.20 SLM, 1.80 kPa',
      digitizedFlag: false,
      caseCount: 3,
      spatialReadingCount: 6,
      split: 'blind',
    },
    {
      sourceId: 'sohda1998-tanso-part2-gap-flow',
      citation: 'Sohda & Diefendorf, TANSO 1998, No. 182, pp. 109–114',
      doi: '10.7209/tanso.1998.109',
      lab: 'Nippon Oil / Clemson',
      labLineage: 'same-lab-extension',
      furnace: '1300 C annular tube (9 mm vs 15 mm gap)',
      precursorGas: 'methane',
      digitizedFlag: true,
      caseCount: 7,
      spatialReadingCount: 7,
      split: 'blind',
    },
  ];
  assert.equal(datasetIsPilotLargeTube(m8CatalogDatasets[0]), true);
  assert.equal(datasetIsSameLabExtension(m8CatalogDatasets[0]), false);
  assert.equal(datasetIsSameLabExtension(m8CatalogDatasets[1]), true);

  const catalogEn = withLocale('en', () => blindCatalogSummary(m8CatalogDatasets, 'loaded'));
  assert.equal(/[\u4e00-\u9fff]/.test(catalogEn), false);
  assert.match(catalogEn, /Pilot ID=300 mm/);
  assert.match(catalogEn, /same-lab-extension/);
  assert.match(catalogEn, /Ref \[10\][\s\S]*He-pycnometer skeletal density/);
  assert.doesNotMatch(catalogEn, /score-cell|\bPass\b|达标/);

  const catalogZh = withLocale('zh-CN', () => blindCatalogSummary(m8CatalogDatasets, 'loaded'));
  assert.match(catalogZh, /中试 ID=300 mm/);
  assert.match(catalogZh, /同课题组扩展/);
  assert.match(catalogZh, /文献 \[10\][\s\S]*骨架密度/);
  assert.doesNotMatch(catalogZh, /score-cell|\bPass\b|达标/);

  const ledgerHtmlEn = withLocale('en', () => blindGapLedgerHtml({
    cumulativeCases: 55,
    independentLabCases: 38,
    fibrousIndependentCases: 36,
    cumulativeSpatialReadings: 138,
    fibrousSpatialReadings: 86,
    propaneCases: 15,
    targets: [
      { id: 'large_tube_experimental', required: 3, achieved: 3, status: 'pilot-met', detail: 'ENEA ID=300 mm with Ref [10] caveat' },
      { id: 'multilayer_furnace', required: 3, achieved: 0, status: 'open', detail: 'Open gap' },
      { id: 'industrial_blind', required: 10, achieved: 0, status: 'open', detail: 'Open gap' },
    ],
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(ledgerHtmlEn), false);
  assert.match(ledgerHtmlEn, /55\/30 cases/);
  assert.match(ledgerHtmlEn, /138\/100 spatial/);
  assert.match(ledgerHtmlEn, /large_tube_experimental: 3\/3 · Pilot-met \(caveat\)/);
  assert.match(ledgerHtmlEn, /industrial_blind: 0\/10 · Open/);
  assert.doesNotMatch(ledgerHtmlEn, /score-cell|\bPass\b|达标/);

  const ledgerHtmlZh = withLocale('zh-CN', () => blindGapLedgerHtml({
    cumulativeCases: 55,
    independentLabCases: 38,
    fibrousIndependentCases: 36,
    cumulativeSpatialReadings: 138,
    fibrousSpatialReadings: 86,
    propaneCases: 15,
    targets: [
      { id: 'large_tube_experimental', required: 3, achieved: 3, status: 'pilot-met', detail: 'ENEA ID=300 mm' },
    ],
  }));
  assert.match(ledgerHtmlZh, /large_tube_experimental: 3\/3 · 中试已达成（附注）/);
  assert.doesNotMatch(ledgerHtmlZh, /score-cell|\bPass\b|达标/);

  const m8BlindRun = {
    protocol: 'Phase-M8-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'standard',
    elapsedSec: 18.2,
    results: {
      'burgio2014-enea-pilot-methane': {
        sourceId: 'burgio2014-enea-pilot-methane',
        split: 'blind',
        metadata: m8CatalogDatasets[0],
        presets: [
          {
            modelPreset: 'm3-lh-pathway',
            allRatesRmseUmH: 0.241,
            allRatesMapePct: 82.4,
            outerOverInnerRatio: 1.28,
            failedSteps: 0,
            elapsedSec: 2.1,
            cases: [
              { caseId: 'CVI3', T_C: 1300, hours: 50, expInnerUmH: 0.02, expOuterUmH: 0.70, expOuterOverInner: 35.0, predInnerUmH: 0.104, predOuterUmH: 0.133, predOuterOverInner: 1.28, failedSteps: 0, carbonImbalancePct: 0.0001 },
            ],
          },
          {
            modelPreset: 'm8-dual-scale-propane-pah-wall',
            skipped: true,
            skipCode: 'PRESET_PROPANE_ONLY',
          },
        ],
      },
      'sohda1998-tanso-part2-gap-flow': {
        sourceId: 'sohda1998-tanso-part2-gap-flow',
        split: 'blind',
        metadata: m8CatalogDatasets[1],
        presets: [
          {
            modelPreset: 'm7-high-t-pah-soot-wall',
            gap9mmPeakUmH: 4.73,
            gap15mmPeakUmH: 3.43,
            gapRatio15Over9: 0.73,
            turnoverCaptured: false,
            failedSteps: 0,
            elapsedSec: 3.5,
            cases: [
              { caseId: 'G15-10Torr', gapMm: 15, pTorr: 10, flowSccm: 450, expRateUmH: 7.25, predRateUmH: 0.67, sootCarbonLossPct: 7.3, failedSteps: 0, carbonImbalancePct: 0.0001 },
            ],
          },
          {
            modelPreset: 'm8-propane-pah',
            skipped: true,
            skipCode: 'PRESET_PROPANE_ONLY',
          },
        ],
      },
      'park1994-krict-propane': {
        sourceId: 'park1994-krict-propane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm8-laminate-propane-pah',
            displaySummary: {
              primaryMetrics: [
                { key: 'rhoRmse', label: 'All-8 ρ RMSE', value: 0.1435, unit: 'g/cm³' },
                { key: 'dSc64Rmse', label: '64-Slice Δρ RMSE', value: 0.073, unit: 'g/cm³' },
                { key: 'maxCh4Pct', label: 'Max Outlet CH₄', value: 24.11, unit: '%' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 1e-10,
              elapsedSec: 4.1,
            },
          },
          {
            modelPreset: 'm8-laminate-methane',
            skipped: true,
            skipCode: 'PRESET_METHANE_ONLY',
          },
        ],
      },
    },
  };

  const blindEn = withLocale('en', () => blindValidationResultsHtml(m8BlindRun, m8CatalogDatasets));
  assert.equal(/[\u4e00-\u9fff]/.test(blindEn), false, 'EN M8 blind results must have 0 CJK');
  assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  assert.match(blindEn, /burgio2014-enea-pilot-methane[\s\S]*Pilot ID=300 mm/);
  assert.match(blindEn, /0\.241[\s\S]*82\.4[\s\S]*1\.28×/);
  assert.match(blindEn, /CVI3[\s\S]*0\.02 \/ 0\.70 µm\/h \(35\.00×\)/);
  assert.match(blindEn, /Ref \[10\][\s\S]*He-pycnometer skeletal density/);
  assert.match(blindEn, /sohda1998-tanso-part2-gap-flow[\s\S]*same-lab-extension/);
  assert.match(blindEn, /4\.73[\s\S]*3\.43[\s\S]*0\.73×[\s\S]*Missed/);
  assert.match(blindEn, /G15-10Torr[\s\S]*15 mm · 10 Torr · 450 sccm/);
  assert.match(blindEn, /m8-dual-scale-propane-pah-wall[\s\S]*Skipped — Propane-only M8 heavy-PAH preset \(methane dataset\)/);
  assert.match(blindEn, /m8-laminate-methane[\s\S]*Skipped — Methane-only M8 laminate preset \(propane dataset\)/);

  const blindZh = withLocale('zh-CN', () => blindValidationResultsHtml(m8BlindRun, m8CatalogDatasets));
  assert.doesNotMatch(blindZh, /score-cell|\bPass\b|达标/);
  assert.match(blindZh, /已跳过 — M8 重质芳烃丙烷预设仅支持丙烷（甲烷数据集）/);
  assert.match(blindZh, /已跳过 — M8 层压甲烷预设仅支持甲烷（丙烷数据集）/);
  assert.match(blindZh, /同课题组扩展/);
  assert.match(blindZh, /中试 ID=300 mm/);
});

test('M8 offline refusal guards, hydrateBackendSimulation additive M8 diagnostics passthrough, and UI/CSS wiring', async () => {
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
    const m8Cases = [
      validateConfig({ ...DEFAULT, microstructureModel: 'm8-laminate-crack' }),
      validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm8-propane-pah', temperature: 1400, pressure: 0.5 }),
      validateConfig({ ...DEFAULT, gas: 'propane', microstructureModel: 'm8-laminate-crack', kineticsModel: 'm8-propane-pah' }),
      validateConfig({ ...DEFAULT, gas: 'propane', microstructureModel: 'm7-dual-scale-tow', kineticsModel: 'm8-propane-pah' }),
    ];
    for (const cfg of m8Cases) {
      setLocale('en');
      await assert.rejects(() => client.calculateWorker(cfg), err => {
        assert.ok(err instanceof Error);
        assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
        return /M8.*Python FVM/i.test(err.message);
      });
      await assert.rejects(() => client.calculate(cfg), /M8.*Python FVM/i);

      setLocale('zh-CN');
      await assert.rejects(() => client.calculateWorker(cfg), /M8 可选物理试算选项.*Python FVM/);
      await assert.rejects(() => client.calculate(cfg), /M8 可选物理试算选项.*Python FVM/);
    }

    const hydrated = client.hydrateBackendSimulation({
      config: m8Cases[2],
      cells: [],
      frames: [],
      volume: 10,
      initialMass: 2,
      diagnostics: {
        pressureDropPa: 0.14,
        massImbalancePct: 0.002,
        reynolds: 2.1,
        carbonEfficiencyPct: 17.5,
        meanThiele: 0.81,
        maxThiele: 1.32,
        crustingRatio: 1.19,
        feltMeanTempC: 1300,
        feltDeltaTempC: 6,
        thermalPowerKw: 3.9,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 1.45,
        finalUniformity: 89,
        finalGainG: 12,
        finalPorosityPct: 16,
        outletCh4MolPct: 19.4,
        ch4CarbonFluxMolS: 4.12e-5,
        maxHydrogenImbalancePct: 1.12e-8,
        outletPahPpm: 46.42,
        peakPahMolM3: 2.15e-4,
        pahCarbonFluxMolS: 5.44e-6,
        sootCarbonLossPct: 47.59,
        wallDepositionPct: 2.44,
        kineticsProvenance: { modelId: 'm8-propane-pah', zeroFitting: true },
        microstructureProvenance: { modelId: 'm8-laminate-crack', H_c0_m: 11.46e-6 },
        numericalAudit: {
          carbonImbalancePct: 1.2e-10,
          carbonImbalanceG: 1e-12,
          maxFlowImbalancePct: 0.002,
          solidInventoryDefectG: 5.33e-15,
          maxAbsEnergyEquationDefectW: null,
          outletCh4MolPct: 19.4,
          ch4CarbonFluxMolS: 4.12e-5,
          maxHydrogenImbalancePct: 1.12e-8,
          outletPahPpm: 46.42,
          peakPahMolM3: 2.15e-4,
          pahCarbonFluxMolS: 5.44e-6,
          sootCarbonLossPct: 47.59,
          wallDepositionPct: 2.44,
        },
      },
      provenance: {
        parameterHash: 'm8hash',
        hashFormat: 'sha256',
        solverVersion: '2.0.0',
        gridResolution: 'standard',
        kineticScaleSource: 'nominal',
        kineticScaleModelVersion: 'legacy',
        microstructureModel: 'm8-laminate-crack',
        kineticsModel: 'm8-propane-pah',
        kineticsProvenance: { modelId: 'm8-propane-pah' },
        microstructureProvenance: { modelId: 'm8-laminate-crack' },
      },
    });
    assert.equal(hydrated.diagnostics?.outletCh4MolPct, 19.4);
    assert.equal(hydrated.diagnostics?.ch4CarbonFluxMolS, 4.12e-5);
    assert.equal(hydrated.diagnostics?.maxHydrogenImbalancePct, 1.12e-8);
    assert.equal(hydrated.diagnostics?.outletPahPpm, 46.42);
    assert.equal(hydrated.diagnostics?.peakPahMolM3, 2.15e-4);
    assert.equal(hydrated.diagnostics?.pahCarbonFluxMolS, 5.44e-6);
    assert.equal(hydrated.diagnostics?.sootCarbonLossPct, 47.59);
    assert.equal(hydrated.diagnostics?.wallDepositionPct, 2.44);
    assert.deepEqual(hydrated.diagnostics?.kineticsProvenance, { modelId: 'm8-propane-pah', zeroFitting: true });
    assert.deepEqual(hydrated.diagnostics?.microstructureProvenance, { modelId: 'm8-laminate-crack', H_c0_m: 11.46e-6 });
    assert.equal(hydrated.provenance?.microstructureModel, 'm8-laminate-crack');
    assert.equal(hydrated.provenance?.kineticsModel, 'm8-propane-pah');
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }

  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const css = readFileSync(resolve(root, 'src/ui/studies.css'), 'utf8');

  assert.ok(workbench.includes('id="m8-physics-hint"'));
  assert.ok(main.includes('isExtendedTpKinetics('));
  assert.ok(studies.includes('isM8MicrostructureModel('));
  assert.ok(studies.includes('isM8KineticsModel('));
  assert.ok(studies.includes('datasetIsSameLabExtension('));
  assert.ok(studies.includes('datasetIsPilotLargeTube('));
  assert.ok(css.includes('.blind-lineage-pill'));
  assert.ok(css.includes('.blind-pilot-pill'));
  assert.ok(css.includes('.blind-caveat-note'));
  assert.ok(css.includes('white-space: nowrap'));
});

test('M9 option builders, parsers, gas compatibility, strict guards, 1450C/0.25kPa bounds, and provenance demotion', () => {
  assert.equal(parseKineticsModel('m9-methane-creck-pah'), 'm9-methane-creck-pah');
  assert.equal(parseKineticsModel('m9-propane-2tier-pah'), 'm9-propane-2tier-pah');
  assert.throws(() => parseKineticsModel('m9-unknown'));
  assert.equal(isM9KineticsModel('m9-methane-creck-pah'), true);
  assert.equal(isM9KineticsModel('m9-propane-2tier-pah'), true);
  assert.equal(isM9KineticsModel('m8-propane-pah'), false);
  assert.equal(isM9KineticsModel('m7-high-t-pah-soot'), false);
  assert.equal(isM9KineticsModel('legacy'), false);

  // Set membership & extended T/P predicates
  assert.equal(METHANE_KINETICS_MODELS.has('m9-methane-creck-pah'), true);
  assert.equal(METHANE_KINETICS_MODELS.has('m9-propane-2tier-pah'), false);
  assert.equal(PROPANE_KINETICS_MODELS.has('m9-propane-2tier-pah'), true);
  assert.equal(PROPANE_KINETICS_MODELS.has('m9-methane-creck-pah'), false);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.has('m9-methane-creck-pah'), true);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.has('m9-propane-2tier-pah'), false);
  assert.equal(HIGH_T_METHANE_KINETICS_MODELS.size, 3);
  assert.equal(EXTENDED_TP_KINETICS_MODELS.has('m9-methane-creck-pah'), true);
  assert.equal(EXTENDED_TP_KINETICS_MODELS.has('m9-propane-2tier-pah'), true);
  assert.equal(EXTENDED_TP_KINETICS_MODELS.size, 5);

  assert.equal(isHighTempMethaneKinetics('m9-methane-creck-pah'), true);
  assert.equal(isHighTempMethaneKinetics('m9-propane-2tier-pah'), false);
  assert.equal(isExtendedTpKinetics('m9-methane-creck-pah'), true);
  assert.equal(isExtendedTpKinetics('m9-propane-2tier-pah'), true);

  // Strict gas compatibility
  assert.equal(isKineticsModelCompatibleWithGas('m9-methane-creck-pah', 'methane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m9-methane-creck-pah', 'propane'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m9-methane-creck-pah', 'argon'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m9-propane-2tier-pah', 'propane'), true);
  assert.equal(isKineticsModelCompatibleWithGas('m9-propane-2tier-pah', 'methane'), false);
  assert.equal(isKineticsModelCompatibleWithGas('m9-propane-2tier-pah', 'argon'), false);

  // Dynamic 800-1450 C and 0.25-100 kPa bounds for both M9 kinetics models
  for (const model of ['m9-methane-creck-pah', 'm9-propane-2tier-pah'] as const) {
    assert.deepEqual(temperatureBoundsForKinetics(model), [800, 1450]);
    assert.deepEqual(pressureBoundsForKinetics(model), [0.25, 100]);
    assert.deepEqual(sweepBoundsForParameter('temperature', model), [800, 1450]);
    assert.deepEqual(sweepBoundsForParameter('pressure', model), [0.25, 100]);

    const sweepTempHtml = withLocale('en', () => sweepPanel(
      null,
      { parameter: 'temperature', minValue: 1000, maxValue: 1450, steps: 5, running: false },
      model,
    ));
    assert.match(sweepTempHtml, /id="sweep-max"[^>]*min="800" max="1450"/);
    const sweepPressHtml = withLocale('en', () => sweepPanel(
      null,
      { parameter: 'pressure', minValue: 0.25, maxValue: 20, steps: 5, running: false },
      model,
    ));
    assert.match(sweepPressHtml, /id="sweep-min"[^>]*min="0\.25" max="100"/);
  }

  // Gas-aware option rendering & methaneOnly CVI-7/1 filtering
  const kinMethaneEn = withLocale('en', () => kineticsModelOptions('m9-methane-creck-pah', { gas: 'methane' }));
  assert.match(kinMethaneEn, /value="m9-methane-creck-pah" selected>/);
  assert.match(kinMethaneEn, /<option value="m9-propane-2tier-pah"  disabled>/);
  assert.equal(/[\u4e00-\u9fff]/.test(kinMethaneEn), false);

  const kinPropaneEn = withLocale('en', () => kineticsModelOptions('m9-propane-2tier-pah', { gas: 'propane' }));
  assert.match(kinPropaneEn, /value="m9-propane-2tier-pah" selected>/);
  assert.match(kinPropaneEn, /<option value="m9-methane-creck-pah"  disabled>/);
  assert.equal(/[\u4e00-\u9fff]/.test(kinPropaneEn), false);

  const cviMethaneOpts = withLocale('en', () => kineticsModelOptions('legacy', { methaneOnly: true }));
  assert.equal(cviMethaneOpts.includes('m9-methane-creck-pah'), true);
  assert.equal(cviMethaneOpts.includes('m9-propane-2tier-pah'), false);

  // Valid M9-A methane config at 1450 C / 0.25 kPa across root, zones, schedule, and all 5 microstructures
  const validM9Methane = validateConfig({
    ...DEFAULT,
    gas: 'methane',
    microstructureModel: 'ts-bosanquet',
    kineticsModel: 'm9-methane-creck-pah',
    wallReactionMode: 'graphite-wall',
    temperature: 1450,
    pressure: 0.25,
    zoneTemperatures: [1380, 1420, 1450],
    schedule: [
      { hours: 6, temperature: 1300, pressure: 0.5, flow: 4, ramp: false, flip: false, stripDepthMm: 0 },
      { hours: 6, temperature: 1450, pressure: 0.25, flow: 4, ramp: true, flip: false, stripDepthMm: 0 },
    ],
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  });
  assert.equal(validM9Methane.kineticsModel, 'm9-methane-creck-pah');
  assert.equal(validM9Methane.temperature, 1450);
  assert.equal(validM9Methane.pressure, 0.25);
  assert.equal(validM9Methane.kineticScaleSource, 'manual');

  // Valid M9-B propane config at 1450 C / 0.25 kPa across root, zones, schedule, and laminate crack
  const validM9Propane = validateConfig({
    ...DEFAULT,
    gas: 'propane',
    microstructureModel: 'm8-laminate-crack',
    kineticsModel: 'm9-propane-2tier-pah',
    wallReactionMode: 'graphite-wall',
    temperature: 1450,
    pressure: 0.25,
    zoneTemperatures: [1390, 1430, 1450],
    schedule: [
      { hours: 8, temperature: 1400, pressure: 0.5, flow: 5, ramp: false, flip: false, stripDepthMm: 0 },
      { hours: 8, temperature: 1450, pressure: 0.25, flow: 5, ramp: true, flip: false, stripDepthMm: 0 },
    ],
    kineticScaleSource: 'multi-calibrated',
  });
  assert.equal(validM9Propane.kineticsModel, 'm9-propane-2tier-pah');
  assert.equal(validM9Propane.temperature, 1450);
  assert.equal(validM9Propane.pressure, 0.25);
  assert.equal(validM9Propane.kineticScaleSource, 'manual');

  // All 5 microstructures compose cleanly with both M9 kinetics models
  for (const micro of ['legacy', 'ts-bosanquet', 'rikvold-stell-ts', 'm7-dual-scale-tow', 'm8-laminate-crack'] as const) {
    assert.equal(validateConfig({ ...DEFAULT, gas: 'methane', microstructureModel: micro, kineticsModel: 'm9-methane-creck-pah' }).kineticsModel, 'm9-methane-creck-pah');
    assert.equal(validateConfig({ ...DEFAULT, gas: 'propane', microstructureModel: micro, kineticsModel: 'm9-propane-2tier-pah' }).kineticsModel, 'm9-propane-2tier-pah');
  }

  // Strict opt-in guards for m9-methane-creck-pah
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-methane-creck-pah' }), /m9-methane-creck-pah|甲烷|methane/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'argon', kineticsModel: 'm9-methane-creck-pah' }), /m9-methane-creck-pah|甲烷|methane/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', solverEngine: 'openfoam-cantera' }), /Python FVM/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', couplingMode: 'two-scale', layout: 'stack' }), /Python FVM|双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', mechanismYaml: 'species: [CH4]' }), /Cantera|YAML/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', hydrogenSiteSaturation: true }), /互斥|exclusive/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', hydrogenSiteSaturation: 'local' }), /互斥|exclusive/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', temperature: 1451 }), /1450/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', pressure: 0.2 }), /0\.25/);

  // Strict opt-in guards for m9-propane-2tier-pah
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-propane-2tier-pah' }), /m9-propane-2tier-pah|丙烷|propane/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'argon', kineticsModel: 'm9-propane-2tier-pah' }), /m9-propane-2tier-pah|丙烷|propane/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', solverEngine: 'openfoam-cantera' }), /Python FVM/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', couplingMode: 'two-scale', layout: 'stack' }), /Python FVM|双向耦合/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', mechanismYaml: 'species: [C3H8]' }), /Cantera|YAML/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', hydrogenSiteSaturation: true }), /甲烷|methane|互斥|exclusive/i);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', temperature: 1451 }), /1450/);
  assert.throws(() => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', pressure: 0.2 }), /0\.25/);
});

test('M9 validationTable trial banners (zero CVI-7/1), transferTable M9 header, lightPah species label, and WINDOW_M9_* codes in en (0 CJK) and zh-CN', () => {
  assert.equal(withLocale('en', () => speciesMetricLabel('lightPah')), 'Light PAH (C₁₀H₈)');
  assert.equal(withLocale('zh-CN', () => speciesMetricLabel('lightPah')), '轻质芳烃萘 C₁₀H₈');

  const steps: SpeciesConvergenceStep[] = [
    {
      stepIndex: 0,
      timeHours: 12,
      mode: 'adaptive',
      iterations: 16,
      converged: true,
      stopReason: 'converged',
      worstSpecies: 'lightPah',
      worstMetric: 'lightPah',
      updateNorm: 2.2e-4,
      speciesUpdateNorm: 2.2e-4,
      depositionChange: 5.4e-5,
      depositionIntegralChange: 3.1e-5,
      linearResidualMax: 1e-11,
      instantaneousCarbonImbalancePct: 1.4e-10,
    },
  ];
  const stepTableEn = withLocale('en', () => speciesConvergenceStepTable(steps));
  assert.match(stepTableEn, /Light PAH \(C₁₀H₈\)/);
  assert.equal(/[\u4e00-\u9fff]/.test(stepTableEn), false);
  const stepTableZh = withLocale('zh-CN', () => speciesConvergenceStepTable(steps));
  assert.match(stepTableZh, /轻质芳烃萘 C₁₀H₈/);

  const m9WindowCodes = ['WINDOW_M9_METHANE_CRECK_PAH', 'WINDOW_M9_PROPANE_2TIER_PAH'];
  const winEn = withLocale('en', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: m9WindowCodes,
    windowIssueEntries: m9WindowCodes.map(code => ({ code })),
    requiredForPaperReproduction: [],
  }));
  assert.equal(winEn.length, 2);
  for (const msg of winEn) {
    assert.equal(/[\u4e00-\u9fff]/.test(msg), false, `EN M9 window issue must have 0 CJK: ${msg}`);
  }
  assert.match(winEn[0], /m9-methane-creck-pah.*C₁₀H₈.*C₁₆H₁₀/);
  assert.match(winEn[1], /m9-propane-2tier-pah.*C₁₀H₈\/C₁₆H₁₀/);

  const winZh = withLocale('zh-CN', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: m9WindowCodes,
    windowIssueEntries: m9WindowCodes.map(code => ({ code })),
    requiredForPaperReproduction: [],
  }));
  assert.match(winZh[0], /m9-methane-creck-pah/);
  assert.match(winZh[1], /m9-propane-2tier-pah/);

  // validationTable excludes M9 trials from CVI-7/1 fixed pass badges
  const baseCatalog: Matrix = {
    quantitativeCases: [],
    li2008Source: { paper: 'Li 2008', doi: '10.1016/j.compscitech.2007.07.007', knownGap: 'Proxy' },
  };
  const metric = { value: 7.4, limit: 15, stretch: 10, passed: true };
  const devMetrics = {
    meanGainPct: metric,
    worstEndpointPct: metric,
    worstRadialRMSE: { value: 0.21, limit: 0.35, stretch: 0.25, passed: true },
    worstCarbonPct: { value: 0.01, limit: 1.0, stretch: 0.5, passed: true },
  };
  for (const model of ['m9-methane-creck-pah', 'm9-propane-2tier-pah'] as const) {
    const m9Run: Matrix = {
      ...baseCatalog,
      kineticsModel: model,
      scorecard: { protocol: 'CVI-7/1', metrics: devMetrics },
      developmentMetrics: devMetrics,
      li2008Transfer: {
        source: baseCatalog.li2008Source!,
        macroSteps: 4,
        boundary: 'sealed-2mm',
        kineticsModel: model,
        cases: [],
      },
    };
    const valEn = withLocale('en', () => validationTable(baseCatalog, m9Run, 'standard'));
    assert.equal(/[\u4e00-\u9fff]/.test(valEn), false);
    assert.equal(valEn.includes('CVI-7/1 · Standard Grid'), false, `${model} trial must never emit fixed CVI-7/1 header`);
    assert.match(valEn, new RegExp(`M9 Kinetics\\(${model}\\) Trial`));
    assert.match(valEn, /M9 two-tier PAH \(C₁₀H₈ \+ C₁₆H₁₀\) \+ soot kinetics trial/);
    assert.match(valEn, /M9 trial setup: M9 2-tier PAH kinetics/);

    const valZh = withLocale('zh-CN', () => validationTable(baseCatalog, m9Run, 'standard'));
    assert.equal(valZh.includes('CVI-7/1 · 标准网格'), false);
    assert.match(valZh, new RegExp(`M9 动力学\\(${model}\\)试算`));
    assert.match(valZh, /M9 试算配置：M9 两级 PAH 动力学/);
  }
});

test('M9 two-tier PAH telemetry (outletLightPahPpm & peakLightPahMolM3) renders cleanly in auditSummary, report.ts, and ProductionPanels', async () => {
  const audit = {
    carbonLimitPct: 1,
    carbonImbalancePct: 8.5e-11,
    maxInstantaneousCarbonImbalancePct: 1.1e-10,
    carbonImbalanceG: 9.2e-13,
    maxFlowImbalancePct: 0.003,
    solidInventoryDefectG: 4.1e-15,
    maxAbsEnergyEquationDefectW: null,
    sootCarbonLossPct: 6.52,
    sootYieldPct: 14.8,
    sootFluxMolS: 0.00041,
    sootAerosolG: 0.18,
    peakSootAreaMInv: 5.4,
    wallDepositionPct: 3.12,
    wallFluxMolS: 0.00015,
    wallDepositedG: 0.095,
    outletCh4MolPct: 18.75,
    ch4CarbonFluxMolS: 3.8e-5,
    outletLightPahPpm: 128.45,
    peakLightPahMolM3: 6.42e-4,
    lightPahCarbonFluxMolS: 1.12e-5,
    outletPahPpm: 39.18,
    peakPahMolM3: 1.74e-4,
    pahFluxMolS: 2.9e-7,
    pahCarbonFluxMolS: 4.64e-6,
    maxHydrogenImbalancePct: 9.4e-9,
  };

  const auditEn = withLocale('en', () => auditSummary(audit, {
    m6Active: true,
    m9Active: true,
    m9PropaneActive: true,
    wallActive: true,
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(auditEn), false);
  assert.match(auditEn, /Outlet CH₄ Bypass \(%\)[\s\S]*18\.75%/);
  assert.match(auditEn, /Outlet Light PAH \(C₁₀H₈\)[\s\S]*128\.45 ppm/);
  assert.match(auditEn, /Peak Light PAH Conc\.[\s\S]*6\.42e-4 mol\/m³/);
  assert.match(auditEn, /Outlet Heavy PAH \(C₁₆H₁₀\)[\s\S]*39\.18 ppm/);
  assert.match(auditEn, /Max Hydrogen Imbalance[\s\S]*9\.40e-9%/);

  const auditZh = withLocale('zh-CN', () => auditSummary(audit, {
    m6Active: true,
    m9Active: true,
    m9PropaneActive: true,
    wallActive: true,
  }));
  assert.match(auditZh, /出口轻质芳烃 \(C₁₀H₈\)[\s\S]*128\.45 ppm/);
  assert.match(auditZh, /峰值轻质芳烃浓度[\s\S]*6\.42e-4 mol\/m³/);
  assert.match(auditZh, /出口重质芳烃 \(C₁₆H₁₀\)[\s\S]*39\.18 ppm/);

  // Verify both M9-A (methane) and M9-B (propane) in report.ts & ProductionPanels
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker {}',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const { ProductionPanels } = await import('../src/ui/production-panels.ts');
    const prodPanel = new ProductionPanels();

    for (const [gas, kineticsModel, bulletEnRe, bulletZhRe] of [
      ['methane', 'm9-methane-creck-pah', /M9 methane CRECK 2-tier PAH kinetics trial/, /M9 甲烷 CRECK 两级芳烃动力学试算/],
      ['propane', 'm9-propane-2tier-pah', /M9 propane 2-tier PAH kinetics trial/, /M9 丙烷两级芳烃动力学试算/],
    ] as const) {
      const sim = simulate(validateConfig({
        ...DEFAULT,
        gas,
        microstructureModel: 'ts-bosanquet',
        kineticsModel,
        wallReactionMode: 'graphite-wall',
        temperature: 1300,
        pressure: 2.0,
        hours: 10,
      }));
      sim.sootRisk = {
        riskIndex: 0.72,
        level: 'moderate',
        peakLocationMm: [0, 70, 0],
        recommendation: 'Moderate soot risk',
        sootCarbonLossPct: 6.52,
        sootYieldPct: 14.8,
        wallDepositionPct: 3.12,
        outletCh4MolPct: gas === 'propane' ? 18.75 : undefined,
        outletLightPahPpm: 128.45,
        peakLightPahMolM3: 6.42e-4,
        lightPahCarbonFluxMolS: 1.12e-5,
        outletPahPpm: 39.18,
        peakPahMolM3: 1.74e-4,
      };
      sim.diagnostics = {
        pressureDropPa: 0.14,
        massImbalancePct: 0.003,
        reynolds: 2.6,
        carbonEfficiencyPct: 21.5,
        meanThiele: 0.76,
        maxThiele: 1.24,
        crustingRatio: 1.16,
        feltMeanTempC: 1300,
        feltDeltaTempC: 6,
        thermalPowerKw: 4.0,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 1.12,
        finalUniformity: 90,
        finalGainG: 11.4,
        finalPorosityPct: 34,
        converged: true,
        numericalAudit: { ...audit, outletCh4MolPct: gas === 'propane' ? 18.75 : undefined },
        sootCarbonLossPct: 6.52,
        sootYieldPct: 14.8,
        wallDepositionPct: 3.12,
        outletCh4MolPct: gas === 'propane' ? 18.75 : undefined,
        outletLightPahPpm: 128.45,
        peakLightPahMolM3: 6.42e-4,
        lightPahCarbonFluxMolS: 1.12e-5,
        outletPahPpm: 39.18,
        peakPahMolM3: 1.74e-4,
        maxHydrogenImbalancePct: 9.4e-9,
      };

      const reportEn = withLocale('en', () => generateEngineeringReportHtml(sim, 0));
      assert.equal(/[\u4e00-\u9fff]/.test(reportEn), false, `EN report for ${kineticsModel} must have 0 CJK`);
      assert.match(reportEn, bulletEnRe);
      assert.match(reportEn, /<div class="kpi"><span>Outlet Light PAH \(C₁₀H₈\)<\/span><strong>128\.45 ppm · peak 6\.42e-4 mol\/m³<\/strong><\/div>/);
      assert.match(reportEn, /<div class="kpi"><span>Outlet Heavy PAH \(C₁₆H₁₀\)<\/span><strong>39\.18 ppm · peak 1\.74e-4 mol\/m³<\/strong><\/div>/);

      const reportZh = withLocale('zh-CN', () => generateEngineeringReportHtml(sim, 0));
      assert.match(reportZh, bulletZhRe);
      assert.match(reportZh, /<div class="kpi"><span>出口轻质芳烃 \(C₁₀H₈\)<\/span><strong>128\.45 ppm · 峰值 6\.42e-4 mol\/m³<\/strong><\/div>/);
      assert.match(reportZh, /<div class="kpi"><span>出口重质芳烃 \(C₁₆H₁₀\)<\/span><strong>39\.18 ppm · 峰值 1\.74e-4 mol\/m³<\/strong><\/div>/);

      const prodEn = withLocale('en', () => prodPanel.renderMarkup(sim));
      assert.equal(/[\u4e00-\u9fff]/.test(prodEn), false, `EN ProductionPanels for ${kineticsModel} must have 0 CJK`);
      assert.match(prodEn, /Outlet Light PAH \(C₁₀H₈\) 128\.45 ppm/);
      assert.match(prodEn, /Peak Light PAH 6\.42e-4 mol\/m³/);
      assert.match(prodEn, /Outlet PAH 39\.18 ppm/);
      assert.match(prodEn, /H imbal\. 9\.40e-9%/);

      const prodZh = withLocale('zh-CN', () => prodPanel.renderMarkup(sim));
      assert.match(prodZh, /出口轻质 PAH \(C₁₀H₈\) 128\.45 ppm/);
      assert.match(prodZh, /峰值轻质 PAH 6\.42e-4 mol\/m³/);
      assert.match(prodZh, /出口重质 PAH 39\.18 ppm/);
      assert.match(prodZh, /氢守恒偏差 9\.40e-9%/);
    }

    // Legacy / pre-M9 runs omitting outletLightPahPpm must NOT emit Light PAH labels
    const legacySim = simulate(validateConfig({ ...DEFAULT, kineticsModel: 'm7-high-t-pah-soot', temperature: 1300, hours: 10 }));
    legacySim.diagnostics = {
      pressureDropPa: 0.1,
      massImbalancePct: 0.002,
      reynolds: 2.0,
      carbonEfficiencyPct: 18,
      meanThiele: 0.5,
      maxThiele: 1.0,
      crustingRatio: 1.1,
      feltMeanTempC: 1300,
      feltDeltaTempC: 5,
      thermalPowerKw: 3.5,
      emPowerKw: 0,
      ecviVoltageV: 0,
      ecviResistanceOhm: 0,
      emApplicable: false,
      finalMeanDensity: 0.85,
      finalUniformity: 90,
      finalGainG: 10,
      finalPorosityPct: 48,
      outletPahPpm: 40.0,
      outletLightPahPpm: null,
    };
    const legacyProdEn = withLocale('en', () => prodPanel.renderMarkup(legacySim));
    assert.equal(legacyProdEn.includes('Light PAH'), false);
    const legacyRepEn = withLocale('en', () => generateEngineeringReportHtml(legacySim, 0));
    assert.equal(legacyRepEn.includes('Outlet Light PAH'), false);
  } finally {
    hooks.deregister();
  }
});

test('M9 8-dataset / 23-preset blind UI registers all 23 presets (6 new M9), compact single-line Preset cells, symmetric skips, and zero score-cell/Pass', () => {
  const all23Presets = [
    // 17 existing (M4/M6/M7/M8)
    { id: 'legacy', label: 'Legacy', microstructureModel: 'legacy' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'ts-bosanquet', label: 'M3 TS', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'rikvold-stell-ts', label: 'M3 RS-TS', microstructureModel: 'rikvold-stell-ts' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'm3-lh-saturated', label: 'M3 LH Sat', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-saturated' as const, supportedGases: ['methane' as const] },
    { id: 'm3-lh-pathway', label: 'M3 LH Path', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm6-propane-pathway', label: 'M6 Propane', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm6-high-t-soot', label: 'M6 High-T Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm6-high-t-soot-wall', label: 'M6 High-T Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm7-dual-scale-propane', label: 'M7 Dual-Scale Propane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm7-dual-scale-methane', label: 'M7 Dual-Scale Methane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot', label: 'M7 Heavy-PAH Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot-wall', label: 'M7 Heavy-PAH Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm8-propane-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah-wall', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['propane' as const] },
    { id: 'm8-laminate-methane', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm8-laminate-propane-pah', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    // 6 new M9 presets (2 methane + 4 propane)
    { id: 'm9-methane-creck-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-methane-creck-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm9-methane-creck-pah-wall', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-methane-creck-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm9-propane-2tier-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
    { id: 'm9-dual-scale-propane-2tier-pah', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
    { id: 'm9-dual-scale-propane-2tier-pah-wall', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['propane' as const] },
    { id: 'm9-laminate-propane-2tier-pah', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
  ];
  assert.equal(all23Presets.length, 23);

  const m9Presets = all23Presets.slice(17);
  assert.equal(m9Presets.length, 6);
  for (const p of m9Presets) {
    const labelEn = withLocale('en', () => blindPresetLabel(p));
    assert.equal(/[\u4e00-\u9fff]/.test(labelEn), false, `EN M9 preset label ${p.id} must have 0 CJK`);
    assert.ok(labelEn.includes('M9') && labelEn.length > p.id.length);
    const labelZh = withLocale('zh-CN', () => blindPresetLabel(p));
    assert.ok(labelZh.includes('M9'));
    // Verify fallback gas compatibility without supportedGases
    const expectPropane = p.kineticsModel === 'm9-propane-2tier-pah';
    assert.equal(isPresetPropaneCompatible({ kineticsModel: p.kineticsModel }), expectPropane);
    assert.equal(isPresetMethaneCompatible({ kineticsModel: p.kineticsModel }), !expectPropane);
  }

  // Render across all 8 blind datasets with all 6 M9 presets + symmetric auto-skips
  const all8Datasets: Array<{ sourceId: string; precursorGas: 'methane' | 'propane' }> = [
    { sourceId: 'jeong2019-ceramint-methane', precursorGas: 'methane' },
    { sourceId: 'nam2020-jecs-methane', precursorGas: 'methane' },
    { sourceId: 'benzinger1998-1999-part23-methane', precursorGas: 'methane' },
    { sourceId: 'vignoles2012-lcts-propane', precursorGas: 'propane' },
    { sourceId: 'sohda1997-tanso-methane', precursorGas: 'methane' },
    { sourceId: 'park1994-krict-propane', precursorGas: 'propane' },
    { sourceId: 'burgio2014-enea-pilot-methane', precursorGas: 'methane' },
    { sourceId: 'sohda1998-tanso-part2-gap-flow', precursorGas: 'methane' },
  ];
  const resultsRecord: Record<string, BlindDatasetRunResult> = {};
  for (const ds of all8Datasets) {
    resultsRecord[ds.sourceId] = {
      sourceId: ds.sourceId,
      split: 'blind',
      presets: m9Presets.map((p): BlindPresetRunRow => {
        const compatible = ds.precursorGas === 'propane'
          ? isPresetPropaneCompatible(p)
          : isPresetMethaneCompatible(p);
        if (!compatible) {
          return {
            modelPreset: p.id,
            skipped: true,
            skipCode: ds.precursorGas === 'propane' ? 'PRESET_METHANE_ONLY' : 'PRESET_PROPANE_ONLY',
          };
        }
        return {
          modelPreset: p.id,
          displaySummary: {
            primaryMetrics: [
              { key: 'primaryErr', label: 'Primary Err', value: 13.6, unit: '%' },
              { key: 'maxLightPahPpm', label: 'Max Light PAH', value: 128.45, unit: 'ppm' },
              { key: 'maxPahPpm', label: 'Max Heavy PAH', value: 39.18, unit: 'ppm' },
            ],
            failedSteps: 0,
            maxCarbonImbalancePct: 1.0e-10,
            elapsedSec: 2.4,
          },
        };
      }),
    };
  }

  const blindPayload = {
    protocol: 'Phase-M9-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'standard',
    elapsedSec: 22.5,
    datasetIds: all8Datasets.map(d => d.sourceId),
    modelPresets: m9Presets.map(p => p.id),
    results: resultsRecord,
  };

  const blindEn = withLocale('en', () => blindValidationResultsHtml(blindPayload));
  assert.equal(/[\u4e00-\u9fff]/.test(blindEn), false, 'EN M9 8-dataset blind UI must have 0 CJK');
  assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  for (const ds of all8Datasets) {
    assert.ok(blindEn.includes(ds.sourceId), `Missing dataset ${ds.sourceId}`);
  }
  // Compact single-line Preset IDs rendered in <th scope="row">
  for (const p of m9Presets) {
    assert.ok(blindEn.includes(`<th scope="row">${p.id}</th>`), `Compact preset cell missing for ${p.id}`);
  }
  assert.match(blindEn, /Skipped — Methane-only M9 CRECK 2-tier PAH preset \(propane dataset\)/);
  assert.match(blindEn, /Skipped — Propane-only M9 2-tier PAH preset \(methane dataset\)/);
  assert.match(blindEn, /Max Light PAH \(ppm\)/);

  const blindZh = withLocale('zh-CN', () => blindValidationResultsHtml(blindPayload));
  assert.doesNotMatch(blindZh, /score-cell|\bPass\b|达标/);
  assert.match(blindZh, /已跳过 — M9 甲烷 CRECK 两级 PAH 预设仅支持甲烷（丙烷数据集）/);
  assert.match(blindZh, /已跳过 — M9 丙烷两级 PAH 预设仅支持丙烷（甲烷数据集）/);
});

test('M9 offline refusal guards (client.offline.m9), hydrateBackendSimulation light-PAH passthrough, gas-change auto-reset & UI wiring', async () => {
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
    const m9Cases = [
      validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-methane-creck-pah', temperature: 1400, pressure: 0.5 }),
      validateConfig({ ...DEFAULT, gas: 'methane', microstructureModel: 'm7-dual-scale-tow', kineticsModel: 'm9-methane-creck-pah' }),
      validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-propane-2tier-pah', temperature: 1400, pressure: 0.5 }),
      validateConfig({ ...DEFAULT, gas: 'propane', microstructureModel: 'm8-laminate-crack', kineticsModel: 'm9-propane-2tier-pah' }),
    ];
    for (const cfg of m9Cases) {
      setLocale('en');
      await assert.rejects(() => client.calculateWorker(cfg), err => {
        assert.ok(err instanceof Error);
        assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
        return /M9.*Python FVM/i.test(err.message);
      });
      await assert.rejects(() => client.calculate(cfg), /M9.*Python FVM/i);

      setLocale('zh-CN');
      await assert.rejects(() => client.calculateWorker(cfg), /M9 两级芳烃动力学试算选项.*Python FVM/);
      await assert.rejects(() => client.calculate(cfg), /M9 两级芳烃动力学试算选项.*Python FVM/);
    }

    const hydrated = client.hydrateBackendSimulation({
      config: m9Cases[3],
      cells: [],
      frames: [],
      volume: 10,
      initialMass: 2,
      sootRisk: {
        riskIndex: 0.65,
        level: 'moderate',
        peakLocationMm: [0, 75, 0],
        recommendation: 'Moderate',
        outletLightPahPpm: 112.5,
        peakLightPahMolM3: 5.1e-4,
        lightPahCarbonFluxMolS: 9.8e-6,
        outletPahPpm: 34.2,
      },
      diagnostics: {
        pressureDropPa: 0.12,
        massImbalancePct: 0.002,
        reynolds: 2.2,
        carbonEfficiencyPct: 19.8,
        meanThiele: 0.72,
        maxThiele: 1.15,
        crustingRatio: 1.14,
        feltMeanTempC: 1300,
        feltDeltaTempC: 5,
        thermalPowerKw: 3.8,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 1.48,
        finalUniformity: 90,
        finalGainG: 13,
        finalPorosityPct: 15,
        outletLightPahPpm: 112.5,
        peakLightPahMolM3: 5.1e-4,
        lightPahCarbonFluxMolS: 9.8e-6,
        outletPahPpm: 34.2,
        peakPahMolM3: 1.6e-4,
        outletCh4MolPct: 17.8,
        maxHydrogenImbalancePct: 8.1e-9,
        numericalAudit: {
          carbonImbalancePct: 9.1e-11,
          carbonImbalanceG: 1e-12,
          maxFlowImbalancePct: 0.002,
          solidInventoryDefectG: 4.0e-15,
          maxAbsEnergyEquationDefectW: null,
          outletLightPahPpm: 112.5,
          peakLightPahMolM3: 5.1e-4,
          lightPahCarbonFluxMolS: 9.8e-6,
          outletPahPpm: 34.2,
          peakPahMolM3: 1.6e-4,
          outletCh4MolPct: 17.8,
          maxHydrogenImbalancePct: 8.1e-9,
        },
      },
      provenance: {
        parameterHash: 'm9hash',
        hashFormat: 'sha256',
        solverVersion: '2.0.0',
        gridResolution: 'standard',
        kineticScaleSource: 'nominal',
        kineticScaleModelVersion: 'legacy',
        microstructureModel: 'm8-laminate-crack',
        kineticsModel: 'm9-propane-2tier-pah',
      },
    });
    assert.equal(hydrated.diagnostics?.outletLightPahPpm, 112.5);
    assert.equal(hydrated.diagnostics?.peakLightPahMolM3, 5.1e-4);
    assert.equal(hydrated.diagnostics?.lightPahCarbonFluxMolS, 9.8e-6);
    assert.equal(hydrated.diagnostics?.numericalAudit?.outletLightPahPpm, 112.5);
    assert.equal(hydrated.sootRisk?.outletLightPahPpm, 112.5);
    assert.equal(hydrated.provenance?.kineticsModel, 'm9-propane-2tier-pah');
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }

  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const reportWord = readFileSync(resolve(root, 'src/ui/report-word.ts'), 'utf8');
  const css = readFileSync(resolve(root, 'src/ui/studies.css'), 'utf8');

  assert.ok(workbench.includes('id="m9-physics-hint"'));
  assert.ok(main.includes('isKineticsModelCompatibleWithGas(activeKin, nextGas)'));
  assert.ok(main.includes("kineticsSel.value = 'legacy'"));
  assert.ok(studies.includes('isM9KineticsModel('));
  assert.ok(studies.includes("lightPah: 'studies.eq.lightPah'"));
  assert.ok(studies.includes('outletLightPahPpm'));
  assert.ok(reportWord.includes("element.matches('.cfg-row, .kpi')"));
  assert.ok(css.includes('overflow-x: auto; max-width: 100%'));
  assert.ok(css.includes('white-space: nowrap'));
});

test('M10 option builders, parsers, pre-M10 defaults, strict validators, and provenance demotion', () => {
  // Bit-exact pre-M10 defaults
  assert.equal(DEFAULT.buoyancyMode, 'legacy');
  assert.equal(DEFAULT.axialWallProfileMode, 'off');
  assert.equal(DEFAULT.inletGasTempC, 26.85);
  assert.equal(DEFAULT.inletPreheatLengthMm, 0);
  assert.equal(DEFAULT.outletCooldownLengthMm, 0);
  assert.equal(DEFAULT.wallInletTempC, null);
  assert.equal(DEFAULT.wallOutletTempC, null);
  assert.deepEqual(DEFAULT.axialWallProfilePts, []);
  assert.equal(DEFAULT.overcoatModel, 'off');
  assert.equal(hasNonDefaultM10Options(DEFAULT), false);

  const buoyModes: BuoyancyMode[] = ['legacy', 'off', 'boussinesq', 'variable-density'];
  for (const mode of buoyModes) {
    assert.equal(parseBuoyancyMode(mode), mode);
    const optEn = withLocale('en', () => buoyancyModeOptions(mode));
    assert.equal(/[\u4e00-\u9fff]/.test(optEn), false);
    assert.ok(optEn.includes(`value="${mode}" selected`));
  }
  assert.throws(() => parseBuoyancyMode('boussinesq-v2'));

  const axialModes: AxialWallProfileMode[] = ['off', 'preheat-ramp', 'trapezoid', 'tabulated'];
  for (const mode of axialModes) {
    assert.equal(parseAxialWallProfileMode(mode), mode);
    const optEn = withLocale('en', () => axialWallProfileModeOptions(mode));
    assert.equal(/[\u4e00-\u9fff]/.test(optEn), false);
    assert.ok(optEn.includes(`value="${mode}" selected`));
  }
  assert.throws(() => parseAxialWallProfileMode('gaussian'));

  const overcoatModes: OvercoatModel[] = ['off', 'external-crust'];
  for (const mode of overcoatModes) {
    assert.equal(parseOvercoatModel(mode), mode);
    const optEn = withLocale('en', () => overcoatModelOptions(mode));
    assert.equal(/[\u4e00-\u9fff]/.test(optEn), false);
    assert.ok(optEn.includes(`value="${mode}" selected`));
  }
  assert.throws(() => parseOvercoatModel('delesse-w2'));

  // Tabulated profile parser/formatter round-trip
  const ptsText = formatAxialWallProfilePts([[0, 1233], [150, 1300], [300, 1257]]);
  assert.deepEqual(parseAxialWallProfilePtsText(ptsText), [[0, 1233], [150, 1300], [300, 1257]]);
  assert.deepEqual(parseAxialWallProfilePtsText('# comment\n\n0 1200\n450, 1300\n'), [[0, 1200], [450, 1300]]);
  assert.throws(() => parseAxialWallProfilePtsText('0, 1200, 999'));
  assert.throws(() => parseAxialWallProfilePtsText('abc, 1200'));

  // Valid M10 configs + kineticScaleSource demotion ('calibrated' -> 'manual')
  const validBuoy = validateConfig({
    ...DEFAULT,
    buoyancyMode: 'variable-density',
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  });
  assert.equal(validBuoy.buoyancyMode, 'variable-density');
  assert.equal(validBuoy.kineticScaleSource, 'manual');
  assert.equal(hasNonDefaultM10Options(validBuoy), true);

  const validRamp = validateConfig({
    ...DEFAULT,
    axialWallProfileMode: 'preheat-ramp',
    inletGasTempC: 120,
    inletPreheatLengthMm: 180,
    wallInletTempC: 600,
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  });
  assert.equal(validRamp.axialWallProfileMode, 'preheat-ramp');
  assert.equal(validRamp.wallInletTempC, 600);
  assert.equal(validRamp.wallOutletTempC, null);
  assert.equal(validRamp.kineticScaleSource, 'manual');

  const validTrap = validateConfig({
    ...DEFAULT,
    axialWallProfileMode: 'trapezoid',
    inletPreheatLengthMm: 150,
    outletCooldownLengthMm: 120,
    wallInletTempC: 500,
    wallOutletTempC: 700,
  });
  assert.equal(validTrap.axialWallProfileMode, 'trapezoid');

  const validTab = validateConfig({
    ...DEFAULT,
    axialWallProfileMode: 'tabulated',
    axialWallProfilePts: [[0, 1233], [450, 1300], [900, 1257]],
  });
  assert.equal(validTab.axialWallProfilePts.length, 3);

  const validOc = validateConfig({
    ...DEFAULT,
    gas: 'propane',
    kineticsModel: 'm9-propane-2tier-pah',
    overcoatModel: 'external-crust',
    kineticScaleSource: 'calibrated',
    kineticScaleModelVersion: CURRENT_KINETIC_MODEL_VERSION,
  });
  assert.equal(validOc.overcoatModel, 'external-crust');
  assert.equal(validOc.kineticScaleSource, 'manual');

  // Engine / coupling rejections
  assert.throws(() => validateConfig({ ...DEFAULT, buoyancyMode: 'variable-density', solverEngine: 'openfoam-cantera' }));
  assert.throws(() => validateConfig({ ...DEFAULT, buoyancyMode: 'boussinesq', couplingMode: 'two-scale', layout: 'single' }));
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'preheat-ramp', inletPreheatLengthMm: 120, solverEngine: 'openfoam-cantera' }));
  assert.throws(() => validateConfig({ ...DEFAULT, inletGasTempC: 200, solverEngine: 'openfoam-cantera' }));
  assert.throws(() => validateConfig({ ...DEFAULT, overcoatModel: 'external-crust', solverEngine: 'openfoam-cantera' }));
  assert.throws(() => validateConfig({ ...DEFAULT, overcoatModel: 'external-crust', couplingMode: 'two-scale', layout: 'single' }));
  assert.throws(() => validateConfig({ ...DEFAULT, overcoatModel: 'external-crust', gas: 'argon' }));
  assert.throws(() => validateConfig({ ...DEFAULT, overcoatModel: 'external-crust', mechanismYaml: 'description: custom' }));

  // Axial wall profile geometry & point constraints
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'preheat-ramp', inletPreheatLengthMm: 0 }));
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'preheat-ramp', inletPreheatLengthMm: 750 })); // > 0.8 * 900
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'trapezoid', inletPreheatLengthMm: 0, outletCooldownLengthMm: 0 }));
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'trapezoid', inletPreheatLengthMm: 500, outletCooldownLengthMm: 400 })); // > 0.9 * 900
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'tabulated', axialWallProfilePts: [[0, 1000]] })); // < 2 pts
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'tabulated', axialWallProfilePts: [[100, 1000], [100, 1100]] })); // non-increasing y
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'tabulated', axialWallProfilePts: [[0, 1000], [950, 1100]] })); // y > height
  assert.throws(() => validateConfig({ ...DEFAULT, axialWallProfileMode: 'tabulated', axialWallProfilePts: [[0, 15], [500, 1100]] })); // T < 20
  assert.throws(() => validateConfig({ ...DEFAULT, wallInletTempC: 1500 }));
  assert.throws(() => validateConfig({ ...DEFAULT, inletGasTempC: 10 }));
});

test('M10 validationTable trial exclusion (BENCHMARK_INTERP_M10_TRIAL), transferTable header, WINDOW_M10_* and SOLVER_BUOYANCY_HIGH_RA_UNSTEADY in EN (0 CJK) and zh-CN', () => {
  const windowCodes = [
    'WINDOW_M10_BUOYANCY',
    'WINDOW_M10_AXIAL_WALL_PROFILE',
    'WINDOW_M10_OVERCOAT_CRUST',
  ];
  const winEn = withLocale('en', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: windowCodes,
    requiredForPaperReproduction: [],
  }));
  assert.equal(winEn.length, 3);
  for (const msg of winEn) {
    assert.equal(/[\u4e00-\u9fff]/.test(msg), false, `EN M10 window warning must have 0 CJK: ${msg}`);
    assert.ok(msg.includes('M10'));
  }
  const winZh = withLocale('zh-CN', () => formatValidationIssues({
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueCodes: windowCodes,
    requiredForPaperReproduction: [],
  }));
  assert.ok(winZh[0].includes('热浮力'));
  assert.ok(winZh[1].includes('轴向'));
  assert.ok(winZh[2].includes('外表面结壳'));

  // Parameterized client re-localization of WINDOW_M10_BUOYANCY & WINDOW_M10_AXIAL_WALL_PROFILE
  const winEntriesPayload = {
    quantitativeStatus: 'uncalibrated-nominal-model' as const,
    kineticScale: 1,
    accuracyStatement: '',
    windowIssueEntries: [
      { code: 'WINDOW_M10_BUOYANCY', params: { mode: 'variable-density' } },
      { code: 'WINDOW_M10_AXIAL_WALL_PROFILE', params: { mode: 'trapezoid', inletGasTempC: 120 } },
    ],
    requiredForPaperReproduction: [],
  };
  const winEntriesEn = withLocale('en', () => formatValidationIssues(winEntriesPayload));
  assert.equal(winEntriesEn.length, 2);
  for (const msg of winEntriesEn) {
    assert.equal(/[\u4e00-\u9fff]/.test(msg), false, `EN parameterized M10 warning must have 0 CJK: ${msg}`);
  }
  assert.ok(winEntriesEn[0].includes('variable-density'));
  assert.ok(winEntriesEn[1].includes('trapezoid') && winEntriesEn[1].includes('120 °C'));

  const winEntriesZh = withLocale('zh-CN', () => formatValidationIssues(winEntriesPayload));
  assert.ok(winEntriesZh[0].includes('热浮力') && winEntriesZh[0].includes('variable-density'));
  assert.ok(winEntriesZh[1].includes('trapezoid') && winEntriesZh[1].includes('120 °C'));

  // SOLVER_BUOYANCY_HIGH_RA_UNSTEADY with and without params
  const warnEnStatic = withLocale('en', () => formatSolverWarnings({
    solverWarningCodes: ['SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'],
  }));
  assert.equal(warnEnStatic.length, 1);
  assert.equal(/[\u4e00-\u9fff]/.test(warnEnStatic[0]), false);
  assert.match(warnEnStatic[0], /Ra > 10⁶|High-Rayleigh/);

  const warnEnEntry = withLocale('en', () => formatSolverWarnings({
    solverWarningEntries: [{ code: 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY', params: { rayleighNumber: 1.51e7 } }],
  }));
  assert.equal(/[\u4e00-\u9fff]/.test(warnEnEntry[0]), false);
  assert.ok(warnEnEntry[0].includes('Ra=1.51e+7'));

  const warnZhEntry = withLocale('zh-CN', () => formatSolverWarnings({
    solverWarningEntries: [{ code: 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY', params: { rayleighNumber: 1.51e7 } }],
  }));
  assert.ok(warnZhEntry[0].includes('高瑞利数') && warnZhEntry[0].includes('Ra=1.51e+7'));

  // BENCHMARK_INTERP_M10_TRIAL mapping + CVI-7/1 exclusion
  const interpEn = withLocale('en', () => formatBenchmarkInterpretation({ interpretationCode: 'BENCHMARK_INTERP_M10_TRIAL' }));
  assert.equal(/[\u4e00-\u9fff]/.test(interpEn), false);
  assert.match(interpEn, /M10.*CVI-7\/1/);
  const interpZh = withLocale('zh-CN', () => formatBenchmarkInterpretation({ interpretationCode: 'BENCHMARK_INTERP_M10_TRIAL' }));
  assert.match(interpZh, /M10.*CVI-7\/1/);

  const catalog: Matrix = {
    quantitativeCases: [
      { id: 'li2006', paper: 'Li 2006', knownGap: 'gap', target: { finalTotalPorosityPct: 12 } },
    ],
    li2008Source: { paper: 'Li 2008', doi: '10.1016/j.carbon.2008.01.001', knownGap: 'transfer gap' },
  };
  const metric = { value: 2.0, limit: 10, stretch: 5, passed: true };
  const run: Matrix = {
    ...catalog,
    buoyancyMode: 'variable-density',
    overcoatModel: 'external-crust',
    interpretationCode: 'BENCHMARK_INTERP_M10_TRIAL',
    scorecard: { protocol: 'CVI-7/1', metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric } },
    developmentMetrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
    li2008Transfer: {
      source: catalog.li2008Source!,
      macroSteps: 4,
      buoyancyMode: 'variable-density',
      overcoatModel: 'external-crust',
      cases: [],
    },
  };
  const htmlEn = withLocale('en', () => validationTable(catalog, run, 'standard'));
  assert.equal(/[\u4e00-\u9fff]/.test(htmlEn), false);
  assert.equal(htmlEn.includes('CVI-7/1 · Standard Grid'), false);
  assert.ok(htmlEn.includes('M10 Buoyancy(variable-density)'));
  assert.ok(htmlEn.includes('M10 Overcoat(external-crust)'));
  assert.ok(htmlEn.includes('M10 trial setup:'));

  const htmlZh = withLocale('zh-CN', () => validationTable(catalog, run, 'standard'));
  assert.equal(htmlZh.includes('CVI-7/1 · 标准网格'), false);
  assert.ok(htmlZh.includes('M10-A 热浮力对流试算'));
  assert.ok(htmlZh.includes('M10-B 闭孔外表面结壳试算'));
  assert.ok(htmlZh.includes('M10 试算配置：'));

  // Interpretation-code-only trial run also excluded from CVI-7/1
  const interpOnlyHtml = withLocale('en', () => validationTable(catalog, {
    ...catalog,
    interpretationCode: 'BENCHMARK_INTERP_M10_TRIAL',
    scorecard: run.scorecard,
    developmentMetrics: run.developmentMetrics,
  }, 'standard'));
  assert.equal(interpOnlyHtml.includes('CVI-7/1 · Standard Grid'), false);
  assert.ok(interpOnlyHtml.includes('M10 Trial'));
});

test('M10 conditional buoyancy, axialWallProfile, and overcoat telemetry renders in auditSummary, ProductionPanels, and report.ts (HTML/Word) while keeping pre-M10 identical', async () => {
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === '#simulation-worker') {
        return {
          shortCircuit: true,
          url: 'data:text/javascript,export default class MockWorker { postMessage() {} }',
        };
      }
      return nextResolve(specifier, context);
    },
  });
  try {
    const { ProductionPanels } = await import('../src/ui/production-panels.ts');
    const prodPanel = new ProductionPanels();

    const buoyancy: BuoyancyDiagnostics = {
      mode: 'variable-density',
      grashofNumber: 5.25e7,
      reynoldsNumber: 12.61,
      richardsonNumber: 3.23e5,
      rayleighNumber: 4.06e7,
      pecletNumber: 9.78,
      stokesBuoyancyNumber: 4.16e6,
      maxBuoyancyVelocityMs: 0.967,
      recirculationFractionPct: 53.9,
      thermalStratificationC: 684.2,
      densityContrastRatio: 4.41,
      outerCouplingIterations: 16,
      converged: false,
    };
    const axialWallProfile: AxialWallProfileDiagnostics = {
      mode: 'trapezoid',
      inletGasTempC: 120.0,
      wallTempMinC: 600.0,
      wallTempMaxC: 1050.0,
      inletPreheatLengthMm: 150,
      outletCooldownLengthMm: 100,
    };
    const overcoat: OvercoatDiagnostics = {
      model: 'external-crust',
      overcoatDepositionPct: 4.25,
      overcoatMassG: 16.66,
      overcoatRemovedG: 0.066,
      meanThicknessUm: 25.48,
      maxThicknessUm: 160.4,
      bottomThicknessUm: 14.61,
      topThicknessUm: 13.60,
      sideThicknessUm: 84.05,
      sealedExternalAreaFractionPct: 76.0,
      externalAreaCm2: 4749.0,
      inventoryDefectG: 9.09e-13,
    };
    const audit = {
      carbonLimitPct: 1,
      carbonImbalancePct: 8.82e-5,
      carbonImbalanceG: 1.0e-6,
      maxFlowImbalancePct: 0.016,
      solidInventoryDefectG: 9.09e-13,
      maxAbsEnergyEquationDefectW: 0.12,
      overcoatDepositionPct: 4.25,
      overcoatMassG: 16.66,
      meanOvercoatThicknessUm: 25.48,
      maxOvercoatThicknessUm: 160.4,
    };

    const auditEn = withLocale('en', () => auditSummary(audit, { buoyancy, axialWallProfile, overcoat, overcoatActive: true }));
    assert.equal(/[\u4e00-\u9fff]/.test(auditEn), false, 'EN M10 auditSummary must have 0 CJK');
    assert.ok(auditEn.includes('Gr=5.25e+7') && auditEn.includes('Ri=3.23e+5') && auditEn.includes('Ra=4.06e+7'));
    assert.ok(auditEn.includes('53.9%') && auditEn.includes('684.2 °C'));
    assert.ok(auditEn.includes('Unsteady') && auditEn.includes('Ra &gt; 10⁶'));
    assert.ok(auditEn.includes('600.0–1050.0 °C') && auditEn.includes('T_in 120.0 °C'));
    assert.ok(auditEn.includes('25.48 / 160.40 µm') && auditEn.includes('Bot 14.61') && auditEn.includes('Top 13.60') && auditEn.includes('Side 84.05'));
    assert.ok(auditEn.includes('76.0%') && auditEn.includes('4.25%') && auditEn.includes('16.7 g'));

    const auditZh = withLocale('zh-CN', () => auditSummary(audit, { buoyancy, axialWallProfile, overcoat, overcoatActive: true }));
    assert.ok(auditZh.includes('热浮力耦合') && auditZh.includes('高瑞利数'));
    assert.ok(auditZh.includes('轴向壁温分布') && auditZh.includes('外表面结壳碳占比'));
    assert.ok(auditZh.includes('底 14.61') && auditZh.includes('顶 13.60') && auditZh.includes('侧 84.05'));

    const simM10 = simulate(validateConfig({
      ...DEFAULT,
      buoyancyMode: 'variable-density',
      axialWallProfileMode: 'trapezoid',
      inletGasTempC: 120,
      inletPreheatLengthMm: 150,
      outletCooldownLengthMm: 100,
      overcoatModel: 'external-crust',
      hours: 10,
    }));
    simM10.solverWarningCodes = ['SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'];
    simM10.diagnostics = {
      pressureDropPa: 1.2,
      massImbalancePct: 0.016,
      reynolds: 12.61,
      carbonEfficiencyPct: 24.5,
      meanThiele: 0.65,
      maxThiele: 1.4,
      crustingRatio: 1.35,
      feltMeanTempC: 1048,
      feltDeltaTempC: 12,
      thermalPowerKw: 18.2,
      emPowerKw: 0,
      ecviVoltageV: 0,
      ecviResistanceOhm: 0,
      emApplicable: false,
      finalMeanDensity: 0.72,
      finalUniformity: 84.3,
      finalGainG: 120,
      finalPorosityPct: 58,
      numericalAudit: audit,
      buoyancy,
      axialWallProfile,
      overcoat,
      overcoatDepositionPct: 4.25,
      overcoatMassG: 16.66,
      meanOvercoatThicknessUm: 25.48,
      maxOvercoatThicknessUm: 160.4,
    };

    const prodEn = withLocale('en', () => prodPanel.renderMarkup(simM10));
    assert.equal(/[\u4e00-\u9fff]/.test(prodEn), false, 'EN M10 ProductionPanels must have 0 CJK');
    assert.ok(prodEn.includes('prod-buoyancy-quant') && prodEn.includes('Gr=5.25e+7') && prodEn.includes('Recirc 53.9%'));
    assert.ok(prodEn.includes('prod-axial-wall-quant') && prodEn.includes('600.0–1050.0 °C'));
    assert.ok(prodEn.includes('prod-overcoat-quant') && prodEn.includes('25.48 / 160.40 µm') && prodEn.includes('Sealed Area 76.0%'));

    const prodZh = withLocale('zh-CN', () => prodPanel.renderMarkup(simM10));
    assert.ok(prodZh.includes('热浮力对流') && prodZh.includes('轴向壁温分布') && prodZh.includes('闭孔外表面结壳'));

    const repEn = withLocale('en', () => generateEngineeringReportHtml(simM10, 0));
    assert.equal(/[\u4e00-\u9fff]/.test(repEn), false, 'EN M10 report must have 0 CJK');
    assert.ok(repEn.includes('Thermal Buoyancy (M10-A)') && repEn.includes('Gr=5.25e+7'));
    assert.ok(repEn.includes('Axial Wall Profile (M10-A)') && repEn.includes('600.0–1050.0 °C'));
    assert.ok(repEn.includes('Overcoat Crust Mean / Max') && repEn.includes('25.48 / 160.40 µm'));
    assert.ok(repEn.includes('Overcoat C Share / Sealed Area') && repEn.includes('Sealed 76.0%'));
    assert.ok(repEn.includes('Thermal Buoyancy Mode') && repEn.includes('External Overcoat Crust'));

    const repZh = withLocale('zh-CN', () => generateEngineeringReportHtml(simM10, 0));
    assert.ok(repZh.includes('热浮力对流（M10-A）') && repZh.includes('轴向壁温分布（M10-A）'));
    assert.ok(repZh.includes('外表面结壳 均值 / 最大') && repZh.includes('结壳碳占比 / 封孔面积'));

    // Pre-M10 baseline run must NOT emit any M10 rows, badges, or KPIs
    const simPreM10 = simulate(validateConfig({ ...DEFAULT, hours: 10 }));
    simPreM10.diagnostics = {
      pressureDropPa: 0.5,
      massImbalancePct: 0.001,
      reynolds: 3.1,
      carbonEfficiencyPct: 18,
      meanThiele: 0.4,
      maxThiele: 0.8,
      crustingRatio: 1.05,
      feltMeanTempC: 1050,
      feltDeltaTempC: 4,
      thermalPowerKw: 12,
      emPowerKw: 0,
      ecviVoltageV: 0,
      ecviResistanceOhm: 0,
      emApplicable: false,
      finalMeanDensity: 0.45,
      finalUniformity: 95,
      finalGainG: 30,
      finalPorosityPct: 75,
      numericalAudit: {
        carbonLimitPct: 1,
        carbonImbalancePct: 0.01,
        carbonImbalanceG: 0.001,
        maxFlowImbalancePct: 0.001,
        solidInventoryDefectG: 0,
        maxAbsEnergyEquationDefectW: 0.05,
      },
    };
    const preAuditEn = withLocale('en', () => auditSummary(simPreM10.diagnostics?.numericalAudit));
    assert.equal(preAuditEn.includes('Buoyancy'), false);
    assert.equal(preAuditEn.includes('Axial Wall'), false);
    assert.equal(preAuditEn.includes('Overcoat'), false);
    const preProdEn = withLocale('en', () => prodPanel.renderMarkup(simPreM10));
    assert.equal(preProdEn.includes('prod-buoyancy-quant'), false);
    assert.equal(preProdEn.includes('prod-axial-wall-quant'), false);
    assert.equal(preProdEn.includes('prod-overcoat-quant'), false);
    const preRepEn = withLocale('en', () => generateEngineeringReportHtml(simPreM10, 0));
    assert.equal(preRepEn.includes('Thermal Buoyancy (M10-A)'), false);
    assert.equal(preRepEn.includes('Axial Wall Profile (M10-A)'), false);
    assert.equal(preRepEn.includes('Overcoat Crust Mean / Max'), false);
    assert.equal(preRepEn.includes('Thermal Buoyancy Mode'), false);
    assert.equal(preRepEn.includes('External Overcoat Crust'), false);
  } finally {
    hooks.deregister();
  }
});

test('M10 8-dataset / 26-preset blind UI registers all 26 presets (3 new M10 overcoat), single-line Preset cells, additive overcoat columns, symmetric skips, and zero score-cell/Pass', () => {
  const all26Presets = [
    // 17 existing (M4/M6/M7/M8)
    { id: 'legacy', label: 'Legacy', microstructureModel: 'legacy' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'ts-bosanquet', label: 'M3 TS', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'rikvold-stell-ts', label: 'M3 RS-TS', microstructureModel: 'rikvold-stell-ts' as const, kineticsModel: 'legacy' as const, supportedGases: ['methane' as const, 'propane' as const] },
    { id: 'm3-lh-saturated', label: 'M3 LH Sat', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-saturated' as const, supportedGases: ['methane' as const] },
    { id: 'm3-lh-pathway', label: 'M3 LH Path', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm6-propane-pathway', label: 'M6 Propane', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm6-high-t-soot', label: 'M6 High-T Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm6-high-t-soot-wall', label: 'M6 High-T Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm6-high-t-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm7-dual-scale-propane', label: 'M7 Dual-Scale Propane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm6-propane-pathway' as const, supportedGases: ['propane' as const] },
    { id: 'm7-dual-scale-methane', label: 'M7 Dual-Scale Methane', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot', label: 'M7 Heavy-PAH Soot', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm7-high-t-pah-soot-wall', label: 'M7 Heavy-PAH Soot + Wall', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm7-high-t-pah-soot' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm8-propane-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    { id: 'm8-dual-scale-propane-pah-wall', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm8-propane-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['propane' as const] },
    { id: 'm8-laminate-methane', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm3-lh-pathway' as const, supportedGases: ['methane' as const] },
    { id: 'm8-laminate-propane-pah', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm8-propane-pah' as const, supportedGases: ['propane' as const] },
    // 6 M9 presets
    { id: 'm9-methane-creck-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-methane-creck-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['methane' as const] },
    { id: 'm9-methane-creck-pah-wall', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-methane-creck-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['methane' as const] },
    { id: 'm9-propane-2tier-pah', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
    { id: 'm9-dual-scale-propane-2tier-pah', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
    { id: 'm9-dual-scale-propane-2tier-pah-wall', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'graphite-wall' as const, supportedGases: ['propane' as const] },
    { id: 'm9-laminate-propane-2tier-pah', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, supportedGases: ['propane' as const] },
    // 3 new M10 overcoat presets (1 methane + 2 propane)
    { id: 'm10-methane-creck-pah-wall-overcoat', label: '', microstructureModel: 'ts-bosanquet' as const, kineticsModel: 'm9-methane-creck-pah' as const, wallReactionMode: 'graphite-wall' as const, overcoatModel: 'external-crust' as const, supportedGases: ['methane' as const] },
    { id: 'm10-dual-scale-propane-2tier-pah-wall-overcoat', label: '', microstructureModel: 'm7-dual-scale-tow' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'graphite-wall' as const, overcoatModel: 'external-crust' as const, supportedGases: ['propane' as const] },
    { id: 'm10-laminate-propane-2tier-pah-overcoat', label: '', microstructureModel: 'm8-laminate-crack' as const, kineticsModel: 'm9-propane-2tier-pah' as const, wallReactionMode: 'off' as const, overcoatModel: 'external-crust' as const, supportedGases: ['propane' as const] },
  ];
  assert.equal(all26Presets.length, 26);

  const m10Presets = all26Presets.slice(23);
  assert.equal(m10Presets.length, 3);
  for (const p of m10Presets) {
    const labelEn = withLocale('en', () => blindPresetLabel(p));
    assert.equal(/[\u4e00-\u9fff]/.test(labelEn), false, `EN M10 preset label ${p.id} must have 0 CJK`);
    assert.ok(labelEn.includes('M10') && labelEn.includes('Overcoat'));
    const labelZh = withLocale('zh-CN', () => blindPresetLabel(p));
    assert.ok(labelZh.includes('M10') && labelZh.includes('外表面结壳'));
  }

  const blindPayload = {
    protocol: 'Phase-M10-Independent-Blind-Validation-Frozen-Models',
    split: 'blind',
    scored: false,
    scorecard: null as null,
    frozenParameters: true,
    zeroFitting: true,
    gridResolution: 'standard',
    elapsedSec: 16.4,
    datasetIds: ['burgio2014-enea-pilot-methane', 'park1994-krict-propane', 'sohda1997-tanso-methane'],
    modelPresets: m10Presets.map(p => p.id),
    results: {
      'burgio2014-enea-pilot-methane': {
        sourceId: 'burgio2014-enea-pilot-methane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm10-methane-creck-pah-wall-overcoat',
            overcoatModel: 'external-crust',
            innerRateMaeUmH: 0.015,
            outerRateMaeUmH: 0.254,
            cvi3OuterPredUmH: 0.179,
            cvi3OuterOverInnerPred: 2.67,
            cvi3OuterCombinedUmH: 0.569,
            cvi3OvercoatMeanUm: 19.53,
            cvi3OuterCombinedOverInner: 8.47,
            failedSteps: 0,
            elapsedSec: 3.1,
            cases: [
              {
                caseId: 'CVI3', T_C: 1300, hours: 50,
                expInnerUmH: 0.02, expOuterUmH: 0.70, expOuterOverInner: 35.0,
                predInnerUmH: 0.067, predOuterUmH: 0.179, predOuterOverInner: 2.67,
                outerCombinedUmH: 0.569, overcoatMeanUm: 19.53, predOuterCombinedOverInner: 8.47,
                failedSteps: 0, carbonImbalancePct: 1e-11,
              },
            ],
          },
          { modelPreset: 'm10-dual-scale-propane-2tier-pah-wall-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
          { modelPreset: 'm10-laminate-propane-2tier-pah-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
        ],
      },
      'park1994-krict-propane': {
        sourceId: 'park1994-krict-propane',
        split: 'blind',
        presets: [
          { modelPreset: 'm10-methane-creck-pah-wall-overcoat', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          {
            modelPreset: 'm10-dual-scale-propane-2tier-pah-wall-overcoat',
            overcoatModel: 'external-crust',
            displaySummary: {
              primaryMetrics: [
                { key: 'rhoRmse', label: 'All-8 ρ RMSE', value: 0.0999, unit: 'g/cm³' },
                { key: 'table4BotSpR', label: 'Table 4 Bot SpR', value: 0.9411, unit: '' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 1.2e-11,
              elapsedSec: 4.5,
            },
            cases: [
              { caseId: 'No.6', T_C: 1050, P_kPa: 6.67, rhoExp: 1.62, rhoPred: 1.60, deltaRhoExp: 0.28, deltaRhoPred: 0.26, deltaRhoRelErrPct: -7.1, bottomOvercoatUm: 2.35, topOvercoatUm: 0.88, failedSteps: 0, carbonImbalancePct: 1e-11 },
            ],
          },
          {
            modelPreset: 'm10-laminate-propane-2tier-pah-overcoat',
            overcoatModel: 'external-crust',
            displaySummary: {
              primaryMetrics: [
                { key: 'rhoRmse', label: 'All-8 ρ RMSE', value: 0.1083, unit: 'g/cm³' },
                { key: 'table4BotSpR', label: 'Table 4 Bot SpR', value: 0.9411, unit: '' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 1.1e-11,
              elapsedSec: 4.2,
            },
          },
        ],
      },
      'sohda1997-tanso-methane': {
        sourceId: 'sohda1997-tanso-methane',
        split: 'blind',
        presets: [
          {
            modelPreset: 'm10-methane-creck-pah-wall-overcoat',
            overcoatModel: 'external-crust',
            displaySummary: {
              primaryMetrics: [
                { key: 'felt1400Rho', label: '1400 °C Felt ρ', value: 0.9756, unit: 'g/cm³' },
                { key: 'felt1400OvercoatUm', label: '1400 °C Overcoat', value: 125.53, unit: 'µm' },
              ],
              failedSteps: 0,
              maxCarbonImbalancePct: 2.0e-12,
              elapsedSec: 4.6,
            },
          },
          { modelPreset: 'm10-dual-scale-propane-2tier-pah-wall-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
          { modelPreset: 'm10-laminate-propane-2tier-pah-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
        ],
      },
    },
  };

  const blindEn = withLocale('en', () => blindValidationResultsHtml(blindPayload));
  assert.equal(/[\u4e00-\u9fff]/.test(blindEn), false, 'EN M10 blind UI must have 0 CJK');
  assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  for (const p of m10Presets) {
    assert.ok(blindEn.includes(`<th scope="row">${p.id}</th>`), `Single-line preset cell missing for ${p.id}`);
  }
  assert.ok(blindEn.includes('Overcoat (µm)') && blindEn.includes('0.569') && blindEn.includes('19.53') && blindEn.includes('8.47×'));
  assert.ok(!blindEn.includes('2.67×'), 'Burgio combined overcoat rows must use combined O/I ratio rather than contradictory internal O/I');
  assert.ok(blindEn.includes('B/T 2.35/0.88 µm') && blindEn.includes('0.9411') && blindEn.includes('125.5'));
  assert.match(blindEn, /Skipped — Methane-only M10 overcoat preset \(propane dataset\)/);
  assert.match(blindEn, /Skipped — Propane-only M10 overcoat preset \(methane dataset\)/);

  const blindZh = withLocale('zh-CN', () => blindValidationResultsHtml(blindPayload));
  assert.doesNotMatch(blindZh, /score-cell|\bPass\b|达标/);
  assert.ok(blindZh.includes('外结壳 (µm)'));
  assert.match(blindZh, /已跳过 — M10 甲烷外表面结壳预设仅支持甲烷（丙烷数据集）/);
  assert.match(blindZh, /已跳过 — M10 丙烷外表面结壳预设仅支持丙烷（甲烷数据集）/);
});

test('M10 offline refusal guards (client.offline.m10), hydrateBackendSimulation M10 passthrough, and UI/CSS wiring', async () => {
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
    const m10Cases = [
      validateConfig({ ...DEFAULT, buoyancyMode: 'variable-density' }),
      validateConfig({ ...DEFAULT, buoyancyMode: 'off' }),
      validateConfig({ ...DEFAULT, axialWallProfileMode: 'preheat-ramp', inletPreheatLengthMm: 150 }),
      validateConfig({ ...DEFAULT, inletGasTempC: 150 }),
      validateConfig({ ...DEFAULT, overcoatModel: 'external-crust' }),
    ];
    for (const cfg of m10Cases) {
      setLocale('en');
      await assert.rejects(() => client.calculateWorker(cfg), err => {
        assert.ok(err instanceof Error);
        assert.equal(/[\u4e00-\u9fff]/.test(err.message), false);
        return /M10.*Python FVM/i.test(err.message);
      });
      await assert.rejects(() => client.calculate(cfg), /M10.*Python FVM/i);

      setLocale('zh-CN');
      await assert.rejects(() => client.calculateWorker(cfg), /M10 可选物理试算选项.*Python FVM/);
      await assert.rejects(() => client.calculate(cfg), /M10 可选物理试算选项.*Python FVM/);
    }

    const hydrated = client.hydrateBackendSimulation({
      config: m10Cases[4],
      cells: [],
      frames: [
        {
          time: 10,
          densities: [],
          concentrations: [],
          speeds: [],
          mean: 0.98,
          uniformity: 90,
          gain: 10,
          porosity: 45,
          consumedCarbon: 10,
          suppliedCarbon: 100,
          overcoatMeanUm: 12.5,
          overcoatMaxUm: 48.2,
          overcoatMassG: 3.4,
        },
      ],
      volume: 10,
      initialMass: 2,
      solverWarningCodes: ['SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'],
      diagnostics: {
        pressureDropPa: 0.4,
        massImbalancePct: 0.008,
        reynolds: 12.6,
        carbonEfficiencyPct: 21,
        meanThiele: 0.6,
        maxThiele: 1.1,
        crustingRatio: 1.2,
        feltMeanTempC: 1050,
        feltDeltaTempC: 8,
        thermalPowerKw: 15,
        emPowerKw: 0,
        ecviVoltageV: 0,
        ecviResistanceOhm: 0,
        emApplicable: false,
        finalMeanDensity: 0.98,
        finalUniformity: 90,
        finalGainG: 10,
        finalPorosityPct: 45,
        buoyancy: {
          mode: 'variable-density',
          grashofNumber: 1.39e6,
          reynoldsNumber: 12.61,
          richardsonNumber: 8590,
          rayleighNumber: 1.075e6,
          pecletNumber: 9.78,
          stokesBuoyancyNumber: 1.10e5,
          maxBuoyancyVelocityMs: 0.529,
          recirculationFractionPct: 20.7,
          thermalStratificationC: 735.0,
          densityContrastRatio: 2.41,
          outerCouplingIterations: 4,
          converged: true,
        },
        axialWallProfile: {
          mode: 'tabulated',
          inletGasTempC: 26.85,
          wallTempMinC: 1233,
          wallTempMaxC: 1300,
          inletPreheatLengthMm: 0,
          outletCooldownLengthMm: 0,
        },
        overcoat: {
          model: 'external-crust',
          overcoatDepositionPct: 3.2,
          overcoatMassG: 3.4,
          overcoatRemovedG: 0.0,
          meanThicknessUm: 12.5,
          maxThicknessUm: 48.2,
          bottomThicknessUm: 14.0,
          topThicknessUm: 6.2,
          sideThicknessUm: 22.1,
          sealedExternalAreaFractionPct: 64.3,
          externalAreaCm2: 62.83,
          inventoryDefectG: 1.2e-14,
        },
        overcoatDepositionPct: 3.2,
        overcoatMassG: 3.4,
        meanOvercoatThicknessUm: 12.5,
        maxOvercoatThicknessUm: 48.2,
        carbonBalance: [
          { timeHours: 10, inletRateGps: 0.1, outletRateGps: 0.08, depositionRateGps: 0.02, inletG: 100, outletG: 86.6, depositedG: 10.0, overcoatG: 3.4, overcoatRateGps: 0.001, overcoatDepositionPct: 3.2, overcoatRemovedG: 0.0, imbalanceG: 1e-12 },
        ],
      },
      provenance: {
        parameterHash: 'm10hash',
        hashFormat: 'sha256',
        solverVersion: '2.0.0',
        gridResolution: 'standard',
        kineticScaleSource: 'nominal',
        kineticScaleModelVersion: 'legacy',
        buoyancyMode: 'variable-density',
        axialWallProfileMode: 'tabulated',
        overcoatModel: 'external-crust',
      },
    });
    assert.equal(hydrated.diagnostics?.buoyancy?.grashofNumber, 1.39e6);
    assert.equal(hydrated.diagnostics?.axialWallProfile?.mode, 'tabulated');
    assert.equal(hydrated.diagnostics?.overcoat?.meanThicknessUm, 12.5);
    assert.equal(hydrated.diagnostics?.carbonBalance?.[0]?.overcoatG, 3.4);
    assert.equal(hydrated.diagnostics?.carbonBalance?.[0]?.overcoatRateGps, 0.001);
    assert.equal(hydrated.diagnostics?.carbonBalance?.[0]?.overcoatRemovedG, 0.0);
    assert.equal(hydrated.frames[0]?.overcoatMeanUm, 12.5);
    assert.equal(hydrated.frames[0]?.overcoatMaxUm, 48.2);
    assert.equal(hydrated.frames[0]?.overcoatMassG, 3.4);
    assert.equal(hydrated.provenance?.buoyancyMode, 'variable-density');
    assert.equal(hydrated.provenance?.overcoatModel, 'external-crust');
  } finally {
    setLocale('zh-CN');
    hooks.deregister();
  }

  const root = resolve(import.meta.dirname, '..');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const main = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  const studies = readFileSync(resolve(root, 'src/ui/studies.ts'), 'utf8');
  const reportWord = readFileSync(resolve(root, 'src/ui/report-word.ts'), 'utf8');
  const css = readFileSync(resolve(root, 'src/ui/studies.css'), 'utf8');

  assert.ok(workbench.includes('id="buoyancy-mode"'));
  assert.ok(workbench.includes('id="axial-wall-profile-mode"'));
  assert.ok(workbench.includes('id="axial-wall-profile-pts"'));
  assert.ok(workbench.includes('id="overcoat-model"'));
  assert.ok(workbench.includes('id="m10-physics-hint"'));
  assert.ok(main.includes('parseBuoyancyMode('));
  assert.ok(main.includes('parseAxialWallProfileMode('));
  assert.ok(main.includes('parseOvercoatModel('));
  assert.ok(main.includes('parseAxialWallProfilePtsText('));
  assert.ok(main.includes("config.axialWallProfileMode !== 'tabulated' || ptsArea.disabled"));
  assert.ok(main.includes('!wallTempModeActive[optKey] || inp.disabled'));
  assert.ok(studies.includes('id="matrix-buoyancy-mode"'));
  assert.ok(studies.includes('id="matrix-overcoat-model"'));
  assert.ok(studies.includes('hasOvercoatCarbon'));
  assert.ok(studies.includes('BENCHMARK_INTERP_M10_TRIAL'));
  assert.ok(reportWord.includes("element.matches('.cfg-row, .kpi')"));
  assert.ok(css.includes('overflow-x: auto; max-width: 100%'));
  assert.ok(css.includes('white-space: nowrap'));
});

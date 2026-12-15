import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { test } from 'node:test';
import { DEFAULT, simulate, type SpeciesConvergenceStep, type SpeciesConvergenceSummary } from '../src/model.ts';
import {
  RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION,
  auditSummary,
  parseSiteModel,
  siteModelOptions,
  speciesConvergenceStepTable,
  speciesRelaxationOnModeSwitch,
  validationTable,
  type Matrix,
} from '../src/ui/acceptance.ts';
import { generateEngineeringReportHtml } from '../src/ui/report.ts';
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

  assert.ok(workbench.includes('滞后欠松弛 ω（推荐 0.7）'));
  assert.ok(workbench.includes("'species-convergence-mode'"));
  assert.ok(studies.includes('滞后欠松弛 ω（推荐 0.7）'));
  assert.ok(studies.includes('id="matrix-species-mode"'));
  assert.ok(studies.includes('speciesRelaxationOnModeSwitch('));
  assert.ok(main.includes('speciesRelaxationOnModeSwitch('));
  // Loading saved config JSON goes through applyConfigState/setForm, never triggering the mode-switch prefill
  const applyStart = main.indexOf('function applyConfigState(');
  const onFormStart = main.indexOf('function onFormChanged(');
  assert.ok(applyStart > 0 && onFormStart > applyStart);
  assert.equal(main.slice(applyStart, onFormStart).includes('speciesRelaxationOnModeSwitch'), false);
});

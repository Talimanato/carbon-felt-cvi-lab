import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditSummary, parseSiteModel, siteModelOptions, validationTable, type Matrix } from '../src/ui/acceptance.ts';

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

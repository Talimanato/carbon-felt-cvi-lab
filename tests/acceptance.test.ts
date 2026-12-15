import assert from 'node:assert/strict';
import { test } from 'node:test';
import { auditSummary, validationTable, type Matrix } from '../src/ui/acceptance.ts';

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
  assert.match(html, /缺数据/);
  assert.doesNotMatch(html, /端点超限|<image>/);
  assert.doesNotMatch(validationTable(catalog, catalog, 'fast'), /达标|score-cell/);
});

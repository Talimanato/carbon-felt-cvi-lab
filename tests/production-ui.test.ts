import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PROCESS_RECIPES, simulate, validateConfig } from '../src/model.ts';
import { escapeHtml } from '../src/ui/dom.ts';
import { generateEngineeringReportHtml } from '../src/ui/report.ts';
import { stagePosition } from '../src/stage-time.ts';

test('process jumps use the left limit before the boundary and the right limit at the boundary', () => {
  const times = [0, 1, 1, 3];
  assert.equal(stagePosition(times, 0.75), 0.75);
  assert.equal(stagePosition(times, 1), 2);
  assert.equal(stagePosition(times, 2), 2.5);
  assert.equal(stagePosition([0, 0.1 + 0.2, 0.1 + 0.2, 0.6], 0.3), 2);
  assert.ok(stagePosition([0, 0.30004, 0.30004, 0.6], 0.3) < 1);
});

test('escapeHtml safely neutralizes HTML injection characters', () => {
  const dirty = `<script>alert("xss")</script>'&"`;
  const clean = escapeHtml(dirty);
  assert.equal(clean.includes('<script>'), false);
  assert.equal(clean.includes('>'), false);
  assert.equal(clean.includes('&lt;script&gt;'), true);
  assert.equal(clean.includes('&quot;'), true);
  assert.equal(clean.includes('&#39;'), true);
  assert.equal(clean.includes('&amp;'), true);
});

test('all built-in industrial process recipes pass config validation', () => {
  assert.ok(PROCESS_RECIPES.length >= 5);
  for (const recipe of PROCESS_RECIPES) {
    const validated = validateConfig(recipe.config);
    assert.equal(validated.heatingMode, recipe.config.heatingMode);
    assert.equal(validated.layout, recipe.config.layout);
  }
});

test('generateEngineeringReportHtml emits escaped metrics, layer summary, and snapshot image', () => {
  const ecviRecipe = PROCESS_RECIPES.find(r => r.id === 'ecvi-inverted');
  assert.ok(ecviRecipe);
  const base = simulate(ecviRecipe.config);
  base.solverModeUsed = 'axisymmetric';
  base.elapsedMs = 1234.5;
  base.diagnostics = {
    pressureDropPa: 0.015,
    massImbalancePct: 0.12,
    reynolds: 2.4,
    carbonEfficiencyPct: 82.5,
    meanThiele: 0.44,
    maxThiele: 0.61,
    crustingRatio: 1.24,
    feltMeanTempC: 965.2,
    feltDeltaTempC: 18.4,
    thermalPowerKw: 4.1,
    emPowerKw: 1.45,
    ecviVoltageV: 11.2,
    ecviResistanceOhm: 0.0933,
    emApplicable: true,
    finalMeanDensity: 0.275,
    finalUniformity: 84.3,
    finalGainG: 2150,
    finalPorosityPct: 86.9,
    gridShape: [42, 20],
    converged: true,
  };
  base.sensors = [
    {
      id: 'xss-probe',
      label: '<script>alert(1)</script>',
      quantity: 'temperature',
      x: 0,
      y: 0,
      z: 0,
      truth: 965.0,
      measured: 964.2,
      uncertainty: 2.0,
      unit: '°C',
    },
  ];

  const html = generateEngineeringReportHtml(base, 60, 'data:image/png;base64,iVBORw0KGgo=');
  assert.ok(html.includes('<!doctype html>'));
  assert.ok(html.includes('Python 2D-RZ 轴对称 FVM'));
  assert.ok(html.includes('全局流量平衡'));
  assert.ok(html.includes('data:image/png;base64,iVBORw0KGgo='));
  assert.ok(html.includes('11.20 V'));
  assert.equal(html.includes('<script>alert(1)</script>'), false);
  assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
});

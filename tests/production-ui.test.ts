import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setLocale } from '../src/i18n.ts';
import { PROCESS_RECIPES, simulate, validateConfig } from '../src/model.ts';
import { escapeHtml } from '../src/ui/dom.ts';
import { generateEngineeringReportHtml } from '../src/ui/report.ts';
import { stagePosition } from '../src/stage-time.ts';

before(() => setLocale('zh-CN'));
after(() => setLocale('en'));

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

test('light theme tokens and top quick-switch sidebar step tabs are configured cleanly', () => {
  const root = resolve(import.meta.dirname, '..');
  const html = readFileSync(resolve(root, 'index.html'), 'utf8');
  const css = readFileSync(resolve(root, 'src/style.css'), 'utf8');
  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const scene = readFileSync(resolve(root, 'src/scene.ts'), 'utf8');

  // Light theme declarations across HTML, CSS, and 3D studio scene
  assert.ok(html.includes('<meta name="color-scheme" content="light" />'));
  assert.ok(css.includes('color-scheme: light;'));
  assert.ok(css.includes('--backdrop: #edf2f8;'));
  assert.ok(css.includes('--surface: #ffffff;'));
  assert.ok(css.includes('[hidden]:not([hidden="until-found"])'));
  assert.equal(scene.includes("new THREE.Color('#09111b')"), false);
  assert.ok(scene.includes("new THREE.Color('#eaf0f6')"));

  // Top pinned 4-step switcher above scrollable config form, with recipe inside step 1
  const headerIdx = workbench.indexOf('<div class="config-header">');
  const tablistIdx = workbench.indexOf('<div class="config-tablist"');
  const formIdx = workbench.indexOf('<form id="config-form"');
  assert.ok(headerIdx > 0 && tablistIdx > headerIdx && formIdx > tablistIdx);
  assert.equal(workbench.includes('config-pinned'), false);
  assert.ok(workbench.includes('data-config-tab="process"'));
  assert.ok(workbench.includes('data-config-tab="loading"'));
  assert.ok(workbench.includes('data-config-tab="spatial"'));
  assert.ok(workbench.includes('data-config-tab="solver"'));
  assert.ok(workbench.includes('hidden="until-found"'));
  assert.ok(workbench.indexOf('id="process-recipe"') < headerIdx);
  // Google Auth slot and My Jobs modal dialog with scroll containment
  assert.ok(workbench.includes('id="auth-slot"'));
  assert.ok(workbench.includes('id="jobs-dialog"'));
  assert.ok(css.includes('dialog:modal { overscroll-behavior: contain; }'));

  // Toggleable copper coil hardware, click-to-drag 3D translation, and NaN-safe glowFactor guard
  assert.ok(workbench.includes('id="toggle-copper"'));
  assert.ok(scene.includes('setCopperVisible('));
  assert.ok(scene.includes('translateVisualObject('));
  assert.ok(scene.includes('Math.max(0, (meanTempC - 550) / 750) ** 1.8'));
});

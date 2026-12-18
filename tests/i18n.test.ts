import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { join, resolve } from 'node:path';
import { after, test } from 'node:test';
import {
  LOCALE_STORAGE_KEY,
  applyStaticLocale,
  detectInitialLocale,
  formatSensorLabel,
  getLocale,
  initLocale,
  normalizeLocale,
  onLocaleChange,
  setLocale,
  t,
  tFor,
  withLocale,
  type Locale,
} from '../src/i18n.ts';
import { en, type MessageKey } from '../src/locales/en.ts';
import { zhCN } from '../src/locales/zh-CN.ts';
import {
  DEFAULT,
  LAYOUT_NAMES,
  PROCESS_RECIPES,
  simulate,
  validateConfig,
  type BoundaryAudit,
  type SpeciesConvergenceStep,
  type WorkerPhaseKey,
} from '../src/model.ts';
import { generateArrangement } from '../src/arrangement.ts';
import { constrainArrangement, moveArrangementObject } from '../src/physics/arrangement-edit.ts';
import { FIELD_LABELS } from '../src/field-data.ts';
import { fieldBounds } from '../src/scene.ts';
import {
  AXIAL_WALL_PROFILE_MODE_LABELS,
  BUOYANCY_MODE_LABELS,
  FIBER_ORIENTATION_LABELS,
  INLET_AREA_BASIS_LABELS,
  INLET_VELOCITY_TEMP_BASIS_LABELS,
  KINETICS_MODEL_LABELS,
  MICROSTRUCTURE_MODEL_LABELS,
  OVERCOAT_MODEL_LABELS,
  SUBSTEP_CONSERVATION_MODE_LABELS,
  TEXTURE_DENSITY_MODEL_LABELS,
  THERMAL_BOUNDARY_MODE_LABELS,
  WALL_REACTION_MODE_LABELS,
  auditSummary,
  axialWallProfileModeOptions,
  blindCatalogSummary,
  blindGapLedgerHtml,
  blindPresetLabel,
  blindValidationResultsHtml,
  boundaryAuditSummary,
  buoyancyModeOptions,
  fiberOrientationOptions,
  formatBenchmarkInterpretation,
  formatBoundaryWarnings,
  formatSolverWarnings,
  formatValidationAccuracy,
  formatValidationIssues,
  kineticsModelOptions,
  liBoundaries,
  microstructureModelOptions,
  overcoatModelOptions,
  siteModelOptions,
  speciesConvergenceStepTable,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  validationTable,
  wallReactionModeOptions,
  type Matrix,
} from '../src/ui/acceptance.ts';
import { compareFieldsMarkup } from '../src/ui/compare-fields.ts';
import { meshStudyTable, type MeshStudy } from '../src/ui/mesh-study.ts';
import { generateEngineeringReportHtml } from '../src/ui/report.ts';
import {
  SWEEP_PARAMS,
  calibrationPanel,
  chart,
  comparison,
  formatCalibrationNotFitted,
  layerTable,
  profileChart,
  sensorTable,
  sweepPanel,
} from '../src/ui/results.ts';
import {
  auditCampaignDraft,
  renderCampaignFitSummary,
  renderCampaignPreflightHtml,
} from '../src/ui/campaign-audit.ts';

const CJK_RE = /[\u4e00-\u9fff]/;

function assertNoCjk(text: string, label: string): void {
  const match = CJK_RE.exec(text);
  assert.equal(
    match,
    null,
    `Unexpected CJK character in English output (${label}): ${match ? text.slice(Math.max(0, match.index - 24), match.index + 24) : ''}`,
  );
}

function withMockBrowser<T>(
  env: {
    href?: string;
    stored?: string | null;
    storageThrows?: boolean;
    replaceThrows?: boolean;
    languages?: string[];
    language?: string;
  },
  fn: (state: {
    lang: string;
    title: string;
    metaDesc: string;
    stored: Map<string, string>;
    replacedUrls: string[];
  }) => T,
): T {
  const savedWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  const savedDocument = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const savedLocalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const savedNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  const stored = new Map<string, string>();
  if (env.stored != null) stored.set(LOCALE_STORAGE_KEY, env.stored);
  const replacedUrls: string[] = [];
  const state = {
    lang: 'en',
    title: '',
    metaDesc: '',
    stored,
    replacedUrls,
  };

  const mockMeta = {
    get content() { return state.metaDesc; },
    set content(val: string) { state.metaDesc = val; },
    setAttribute(name: string, val: string) {
      if (name === 'content') state.metaDesc = val;
    },
  };
  const mockDoc = {
    documentElement: {
      get lang() { return state.lang; },
      set lang(v: string) { state.lang = v; },
    },
    get title() { return state.title; },
    set title(v: string) { state.title = v; },
    querySelector(sel: string) {
      return sel === 'meta[name="description"]' ? mockMeta : null;
    },
  };
  const mockStorage = {
    getItem(k: string) {
      if (env.storageThrows) throw new Error('SecurityError');
      return stored.get(k) ?? null;
    },
    setItem(k: string, v: string) {
      if (env.storageThrows) throw new Error('SecurityError');
      stored.set(k, v);
    },
  };
  const parsedUrl = new URL(env.href ?? 'https://cvi-lab.example/');
  const mockNav = {
    languages: env.languages ?? ['en-US'],
    language: env.language ?? (env.languages?.[0] ?? 'en-US'),
  };
  const mockWin = {
    location: { href: parsedUrl.href, search: parsedUrl.search, pathname: parsedUrl.pathname, hash: parsedUrl.hash },
    localStorage: mockStorage,
    navigator: mockNav,
    history: {
      replaceState(_s: unknown, _t: string, url: string) {
        if (env.replaceThrows) throw new Error('SecurityError');
        replacedUrls.push(url);
      },
    },
  };

  Object.defineProperty(globalThis, 'window', { value: mockWin, configurable: true, writable: true });
  Object.defineProperty(globalThis, 'document', { value: mockDoc, configurable: true, writable: true });
  Object.defineProperty(globalThis, 'localStorage', { value: mockStorage, configurable: true, writable: true });
  Object.defineProperty(globalThis, 'navigator', { value: mockNav, configurable: true, writable: true });

  try {
    return fn(state);
  } finally {
    const restore = (key: string, desc: PropertyDescriptor | undefined) => {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete (globalThis as Record<string, unknown>)[key];
    };
    restore('window', savedWindow);
    restore('document', savedDocument);
    restore('localStorage', savedLocalStorage);
    restore('navigator', savedNavigator);
  }
}

after(() => setLocale('en'));

test('Node default locale is English even when globalThis.navigator exists', () => {
  setLocale('en');
  assert.equal(detectInitialLocale(), 'en');
  assert.equal(getLocale(), 'en');
  assert.equal(t('app.brandTitle'), en['app.brandTitle']);
});

test('normalizeLocale handles BCP-47 tags and rejects unknown locales', () => {
  assert.equal(normalizeLocale('en'), 'en');
  assert.equal(normalizeLocale('en-US'), 'en');
  assert.equal(normalizeLocale('EN-gb'), 'en');
  assert.equal(normalizeLocale('zh'), 'zh-CN');
  assert.equal(normalizeLocale('zh-CN'), 'zh-CN');
  assert.equal(normalizeLocale('zh-Hans'), 'zh-CN');
  assert.equal(normalizeLocale('zh-TW'), 'zh-CN');
  assert.equal(normalizeLocale('zh_CN'), 'zh-CN');
  assert.equal(normalizeLocale('fr-FR'), null);
  assert.equal(normalizeLocale(''), null);
  assert.equal(normalizeLocale(null), null);
  assert.equal(normalizeLocale(undefined), null);
});

test('detectInitialLocale follows 4-tier precedence: ?lang > localStorage > navigator > en', () => {
  // Tier 1: ?lang overrides storage and navigator
  withMockBrowser(
    { href: 'https://example.com/?lang=en', stored: 'zh-CN', languages: ['zh-CN'] },
    () => assert.equal(detectInitialLocale(), 'en'),
  );
  withMockBrowser(
    { href: 'https://example.com/?lang=zh', stored: 'en', languages: ['en-US'] },
    () => assert.equal(detectInitialLocale(), 'zh-CN'),
  );

  // Tier 2: localStorage overrides navigator when ?lang is absent or invalid
  withMockBrowser(
    { href: 'https://example.com/?lang=invalid', stored: 'zh-CN', languages: ['en-US'] },
    () => assert.equal(detectInitialLocale(), 'zh-CN'),
  );
  withMockBrowser(
    { href: 'https://example.com/', stored: 'en', languages: ['zh-CN'] },
    () => assert.equal(detectInitialLocale(), 'en'),
  );

  // Tier 3: navigator.languages / navigator.language
  withMockBrowser(
    { href: 'https://example.com/', languages: ['zh-Hans-CN', 'en-US'] },
    () => assert.equal(detectInitialLocale(), 'zh-CN'),
  );
  withMockBrowser(
    { href: 'https://example.com/', languages: ['ja-JP', 'en-US'] },
    () => assert.equal(detectInitialLocale(), 'en'),
  );

  // Tier 4: fallback to 'en' even when localStorage throws (e.g. restricted file://)
  withMockBrowser(
    { href: 'file:///Users/test/dist-offline/index.html', storageThrows: true, languages: ['de-DE'] },
    () => assert.equal(detectInitialLocale(), 'en'),
  );
});

test('initLocale, setLocale, onLocaleChange, withLocale, and file:// safety work without throwing', () => {
  withMockBrowser(
    {
      href: 'file:///tmp/index.html',
      storageThrows: true,
      replaceThrows: true,
      languages: ['zh-CN'],
    },
    state => {
      const seen: Locale[] = [];
      const off = onLocaleChange(next => seen.push(next));
      try {
        assert.equal(initLocale(), 'zh-CN');
        assert.equal(state.lang, 'zh-CN');
        assert.equal(state.title, zhCN['app.title']);
        assert.equal(state.metaDesc, zhCN['app.description']);

        // Switching locale with persist + syncUrl must survive SecurityError from file://
        setLocale('en', { persist: true, syncUrl: true });
        assert.equal(getLocale(), 'en');
        assert.equal(state.lang, 'en');
        assert.equal(state.title, en['app.title']);
        assert.deepEqual(seen, ['en']);

        // No-op when setting the same locale
        setLocale('en');
        assert.deepEqual(seen, ['en']);

        // withLocale temporarily switches and restores cleanly even on throw
        const zhTitle = withLocale('zh-CN', () => t('app.brandTitle'));
        assert.equal(zhTitle, zhCN['app.brandTitle']);
        assert.equal(getLocale(), 'en');
        assert.throws(() => {
          withLocale('zh-CN', () => { throw new Error('boom'); });
        }, /boom/);
        assert.equal(getLocale(), 'en');
      } finally {
        off();
      }
    },
  );
});

test('withLocale and tFor inside onLocaleChange fire zero extra notifications and never recurse', () => {
  withMockBrowser({ href: 'https://cvi-lab.example/', languages: ['en-US'] }, state => {
    initLocale();
    assert.equal(getLocale(), 'en');
    const seen: Locale[] = [];
    let nestedEn = '';
    let nestedZh = '';
    let nestedWith = '';

    const off = onLocaleChange(next => {
      seen.push(next);
      // Must NOT re-trigger onLocaleChange or mutate document.documentElement.lang
      nestedEn = tFor('en', 'prod.twin.defaultRunName');
      nestedZh = tFor('zh-CN', 'prod.twin.defaultRunName');
      nestedWith = withLocale(next === 'en' ? 'zh-CN' : 'en', () => t('app.brandTitle'));
    });
    try {
      setLocale('zh-CN', { persist: true });
      assert.deepEqual(seen, ['zh-CN']);
      assert.equal(getLocale(), 'zh-CN');
      assert.equal(state.lang, 'zh-CN');
      assert.equal(nestedEn, en['prod.twin.defaultRunName']);
      assert.equal(nestedZh, zhCN['prod.twin.defaultRunName']);
      assert.equal(nestedWith, en['app.brandTitle']);

      // Direct calls outside listener must also have zero side effects
      assert.equal(tFor('en', 'spatial.sensorCount', { count: 3 }), '3 probe(s)');
      assert.equal(withLocale('en', () => t('topbar.settings')), en['topbar.settings']);
      assert.deepEqual(seen, ['zh-CN']);
      assert.equal(getLocale(), 'zh-CN');
      assert.equal(state.lang, 'zh-CN');

      setLocale('en', { persist: true });
      assert.deepEqual(seen, ['zh-CN', 'en']);
      assert.equal(getLocale(), 'en');
      assert.equal(state.lang, 'en');
      assert.equal(nestedWith, zhCN['app.brandTitle']);
    } finally {
      off();
    }
  });
});

test('applyStaticLocale updates text, title, placeholder, and aria-label attributes cleanly', () => {
  const makeEl = (attrs: Record<string, string>) => {
    const map = new Map(Object.entries(attrs));
    return {
      textContent: '',
      title: '',
      placeholder: '',
      getAttribute(name: string) { return map.get(name) ?? null; },
      setAttribute(name: string, value: string) { map.set(name, value); },
    };
  };
  const elText = makeEl({ 'data-i18n': 'topbar.settings' });
  const elTitle = makeEl({ 'data-i18n-title': 'topbar.langTitle' });
  const elPlaceholder = makeEl({ 'data-i18n-placeholder': 'schedule.targetDensityPlaceholder' });
  const elAria = makeEl({ 'data-i18n-aria': 'topbar.langAria' });

  const mockRoot = {
    querySelectorAll(selector: string) {
      if (selector === '[data-i18n]') return [elText];
      if (selector === '[data-i18n-title]') return [elTitle];
      if (selector === '[data-i18n-placeholder]') return [elPlaceholder];
      if (selector === '[data-i18n-aria]') return [elAria];
      return [];
    },
  } as unknown as ParentNode;

  withLocale('en', () => {
    applyStaticLocale(mockRoot);
    assert.equal(elText.textContent, en['topbar.settings']);
    assert.equal(elTitle.getAttribute('title'), en['topbar.langTitle']);
    assert.equal(elPlaceholder.getAttribute('placeholder'), en['schedule.targetDensityPlaceholder']);
    assert.equal(elAria.getAttribute('aria-label'), en['topbar.langAria']);
  });
  withLocale('zh-CN', () => {
    applyStaticLocale(mockRoot);
    assert.equal(elText.textContent, zhCN['topbar.settings']);
    assert.equal(elTitle.getAttribute('title'), zhCN['topbar.langTitle']);
    assert.equal(elPlaceholder.getAttribute('placeholder'), zhCN['schedule.targetDensityPlaceholder']);
    assert.equal(elAria.getAttribute('aria-label'), zhCN['topbar.langAria']);
  });
});

test('formatSensorLabel maps canonical preset sensor IDs for display without mutating custom labels', () => {
  withLocale('en', () => {
    assert.equal(formatSensorLabel('壁面1'), 'Wall 1');
    assert.equal(formatSensorLabel('装填2'), 'Load 2');
    assert.equal(formatSensorLabel('自定义3'), 'Custom 3');
    assert.equal(formatSensorLabel('TC-Core-A'), 'TC-Core-A');
  });
  withLocale('zh-CN', () => {
    assert.equal(formatSensorLabel('壁面1'), '壁面1');
    assert.equal(formatSensorLabel('装填2'), '装填2');
    assert.equal(formatSensorLabel('自定义3'), '自定义3');
    assert.equal(formatSensorLabel('TC-Core-A'), 'TC-Core-A');
  });
});

test('en and zh-CN dictionaries have 100% key parity, placeholder parity, and zero CJK in en', () => {
  const enKeys = Object.keys(en) as MessageKey[];
  const zhKeys = Object.keys(zhCN) as MessageKey[];
  const enSet = new Set<string>(enKeys);
  const zhSet = new Set<string>(zhKeys);

  assert.deepEqual(enKeys.filter(k => !zhSet.has(k)), []);
  assert.deepEqual(zhKeys.filter(k => !enSet.has(k)), []);

  for (const key of enKeys) {
    const enVal = en[key];
    const zhVal = zhCN[key];
    assert.ok(enVal.trim().length > 0, `Empty en value for ${key}`);
    assert.ok(zhVal.trim().length > 0, `Empty zh-CN value for ${key}`);
    assertNoCjk(enVal, `en['${key}']`);

    const enPlaceholders = [...new Set(enVal.match(/\{([a-zA-Z0-9_]+)\}/g) ?? [])].sort();
    const zhPlaceholders = [...new Set(zhVal.match(/\{([a-zA-Z0-9_]+)\}/g) ?? [])].sort();
    assert.deepEqual(enPlaceholders, zhPlaceholders, `Placeholder mismatch for key '${key}'`);
  }
});

test('index.html defaults to English and all data-i18n attributes reference valid MessageKeys', () => {
  const root = resolve(import.meta.dirname, '..');
  const html = readFileSync(resolve(root, 'index.html'), 'utf8');
  assert.ok(html.includes('<html lang="en">'));
  assert.ok(html.includes('<title>CVI Lab · Carbon Felt Densification Workbench</title>'));
  assertNoCjk(html, 'index.html');

  const workbench = readFileSync(resolve(root, 'src/workbench.ts'), 'utf8');
  const toggleIdx = workbench.indexOf('id="toggle-locale"');
  const modelInfoIdx = workbench.indexOf('id="model-info"');
  assert.ok(toggleIdx > 0 && modelInfoIdx > toggleIdx, '#toggle-locale must precede #model-info');

  const enSet = new Set<string>(Object.keys(en));
  const walk = (dir: string, out: string[] = []): string[] => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full, out);
      else if (entry.name.endsWith('.ts')) out.push(full);
    }
    return out;
  };
  for (const file of walk(resolve(root, 'src'))) {
    const content = readFileSync(file, 'utf8');
    for (const match of content.matchAll(/data-i18n(?:-(?:title|placeholder|aria))?="([^"]+)"/g)) {
      const key = match[1];
      if (key.includes('${')) continue;
      assert.ok(enSet.has(key), `Invalid data-i18n key "${key}" in ${file}`);
    }
  }
});

test('getter-backed exported label collections react dynamically to locale switches with zero CJK in en', () => {
  const checkDynamic = (label: string, readValues: () => string[]) => {
    const enVals = withLocale('en', readValues);
    const zhVals = withLocale('zh-CN', readValues);
    assert.ok(enVals.length > 0, `${label} must be non-empty`);
    assert.equal(enVals.length, zhVals.length);
    for (const v of enVals) assertNoCjk(v, `${label} (en)`);
    assert.ok(zhVals.some(v => CJK_RE.test(v)), `${label} (zh-CN) should localize to Chinese`);
  };

  checkDynamic('LAYOUT_NAMES', () => Object.values(LAYOUT_NAMES));
  checkDynamic('PROCESS_RECIPES', () => PROCESS_RECIPES.flatMap(r => [r.name, r.description]));
  checkDynamic('FIELD_LABELS', () => Object.values(FIELD_LABELS));
  checkDynamic('liBoundaries', () => Object.values(liBoundaries));
  checkDynamic('INLET_VELOCITY_TEMP_BASIS_LABELS', () => Object.values(INLET_VELOCITY_TEMP_BASIS_LABELS));
  checkDynamic('INLET_AREA_BASIS_LABELS', () => Object.values(INLET_AREA_BASIS_LABELS));
  checkDynamic('MICROSTRUCTURE_MODEL_LABELS', () => Object.values(MICROSTRUCTURE_MODEL_LABELS));
  checkDynamic('KINETICS_MODEL_LABELS', () => Object.values(KINETICS_MODEL_LABELS));
  checkDynamic('WALL_REACTION_MODE_LABELS', () => Object.values(WALL_REACTION_MODE_LABELS));
  checkDynamic('FIBER_ORIENTATION_LABELS', () => Object.values(FIBER_ORIENTATION_LABELS));
  checkDynamic('THERMAL_BOUNDARY_MODE_LABELS', () => Object.values(THERMAL_BOUNDARY_MODE_LABELS));
  checkDynamic('SUBSTEP_CONSERVATION_MODE_LABELS', () => Object.values(SUBSTEP_CONSERVATION_MODE_LABELS));
  checkDynamic('TEXTURE_DENSITY_MODEL_LABELS', () => Object.values(TEXTURE_DENSITY_MODEL_LABELS));
  checkDynamic('SWEEP_PARAMS', () => SWEEP_PARAMS.map(p => p.label));
});

test('rendered validation, audit, mesh study, results, scene bounds, and engineering report have zero CJK in en', () => {
  const sampleBoundaryAudit: BoundaryAudit = {
    slmStandard: {
      temperatureK: 273.15,
      pressureKpa: 101.325,
      gasConstantJMolK: 8.314462618,
      molarVolumeLPerMol: 22.41397,
    },
    controlMode: 'velocity',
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
      specifiedFlowSlm: null,
      specifiedVelocityMs: 0.45,
      effectiveFlowSlm: 1.19,
      actualInletVelocityMs: 0.2827,
      hotEquivalentVelocityOpenGridMs: 0.45,
      hotEquivalentVelocityNominalMs: 0.42,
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
    warnings: ['openGridArea differs slightly from nominal'],
  };

  const sampleStep: SpeciesConvergenceStep = {
    stepIndex: 1,
    timeHours: 12,
    mode: 'adaptive',
    iterations: 20,
    converged: false,
    stopReason: 'max_iterations',
    worstSpecies: 'c2h4',
    worstMetric: 'deposition',
    updateNorm: 0.015,
    speciesUpdateNorm: 0.012,
    depositionChange: 0.02,
    depositionIntegralChange: 0.018,
    linearResidualMax: 1e-6,
    instantaneousCarbonImbalancePct: 3.1,
  };

  const sim = simulate(validateConfig({ ...DEFAULT, sensorLayout: 'distributed' }));
  sim.sensors = [
    { id: 's-1', label: '壁面1', quantity: 'temperature', x: 230, y: -200, z: 0, truth: 1052, measured: 1051.5, uncertainty: 2.0, unit: '°C' },
    { id: 's-2', label: '装填1', quantity: 'temperature', x: 0, y: 0, z: 0, truth: 1046, measured: 1046.3, uncertainty: 2.0, unit: '°C' },
    { id: 's-3', label: '自定义1', quantity: 'pressure', x: 0, y: 120, z: 0, truth: 12.1, measured: 12.2, uncertainty: 0.4, unit: 'Pa' },
  ];
  const numericalAudit = {
    maxFlowImbalancePct: 0.3,
    meanFlowImbalancePct: 0.2,
    carbonImbalancePct: 0.8,
    carbonImbalanceG: 0.12,
    carbonLimitPct: 5,
    carbonMode: 'instantaneous' as const,
    solidInventoryDefectG: 0.01,
    maxAbsEnergyEquationDefectW: 0,
    energyDefectPct: null,
    speciesConvergence: {
      mode: 'adaptive' as const,
      rtol: 1e-3,
      maxIterationsLimit: 20,
      relaxation: 0.7,
      speciesConverged: false,
      evaluatedSteps: 1,
      convergedSteps: 0,
      failedSteps: 1,
      noReactionSteps: 0,
      skippedSteps: 0,
      firstFailureTimeHours: 12,
      firstFailureReason: 'max_iterations' as const,
      maxIterations: 20,
      minIterations: 20,
      totalIterations: 20,
      maxUpdateNorm: 0.015,
      maxDepositionChange: 0.02,
      worstSpecies: 'c2h4',
      stopReasons: ['max_iterations' as const],
    },
    boundaryAudit: sampleBoundaryAudit,
  };
  sim.diagnostics = {
    converged: true,
    pressureDropPa: 12.4,
    reynolds: 3.8,
    massImbalancePct: 0.2,
    carbonEfficiencyPct: 24.5,
    meanThiele: 0.48,
    maxThiele: 0.92,
    crustingRatio: 1.12,
    finalMeanDensity: 1.45,
    finalUniformity: 92.1,
    finalGainG: 310,
    finalPorosityPct: 26.5,
    feltMeanTempC: 1050,
    feltDeltaTempC: 6.5,
    emPowerKw: 0,
    thermalPowerKw: 4.2,
    ecviVoltageV: 0,
    ecviResistanceOhm: 0,
    emApplicable: false,
    meshStats: { cells: 288, domainCells: 288, porousCells: 96, spacingMm: [25, 37.5] },
    numericalAudit,
  };

  const meshStudy: MeshStudy = {
    grids: [
      { resolution: 'fast', shape: [8, 16], cellCount: 128, flowBalancePassed: true, meanDensity: 1.42, uniformity: 91, crustingRatio: 1.15 },
      { resolution: 'standard', shape: [12, 24], cellCount: 288, flowBalancePassed: true, meanDensity: 1.45, uniformity: 92, crustingRatio: 1.13 },
      { resolution: 'fine', shape: [18, 36], cellCount: 648, flowBalancePassed: true, meanDensity: 1.46, uniformity: 92.4, crustingRatio: 1.12 },
    ],
    metrics: {
      meanDensity: { status: 'estimated', relativePct: 0.85, interval: [1.45, 1.47], order: 1.7 },
      uniformity: { status: 'species-convergence-failed', relativePct: null },
      crustingRatio: { status: 'oscillatory', relativePct: 1.2 },
    },
  };

  const metric = { value: 3.2, limit: 10, stretch: 5, passed: true };
  const catalog: Matrix = {
    quantitativeCases: [{
      id: 'Li-2006',
      paper: 'Li 2006',
      knownGap: 'Single-preform proxy',
      target: {
        finalTotalPorosityPct: 25,
        radialDensityGcm3: [1.65, 1.53],
      },
      prediction: {
        finalPorosityPct: 24.5,
        audit: numericalAudit,
        boundaryAudit: sampleBoundaryAudit,
        radialDensityProfile: [
          { radiusMm: 5, targetDensityGcm3: 1.65, predictedDensityGcm3: 1.62, densityErrorGcm3: -0.03 },
          { radiusMm: 15, targetDensityGcm3: 1.53, predictedDensityGcm3: 1.54, densityErrorGcm3: 0.01 },
        ],
      },
      error: { densityGainRelativePct: 2.1, transientMeanAbsDensityGainRelativePct: 1.8, radialRmsDensityErrorGcm3: 0.03 },
    }],
    li2008Transfer: {
      source: {
        paper: 'Li 2008',
        doi: '10.1016/example',
        knownGap: 'Independent journal case',
      },
      macroSteps: 6,
      boundary: 'sealed-2mm',
      speciesConvergenceMode: 'adaptive',
      microstructureModel: 'ts-bosanquet',
      kineticsModel: 'm3-lh-pathway',
      fiberOrientation: 'planar-xy',
      cases: [{
        fiberVolumeFractionPct: 21,
        flowSLM: 1.19,
        inletAreaMm2: 246.7,
        hotEquivalentVelocityMS: 0.45,
        speciesConvergence: numericalAudit.speciesConvergence,
        speciesConvergenceSteps: [sampleStep],
        boundaryAudit: sampleBoundaryAudit,
        audit: numericalAudit,
        curve: {
          rmseGcm3: 0.025,
          maxAbsErrorGcm3: 0.04,
          points: [{ timeHours: 120, targetDensityGcm3: 1.62, predictedDensityGcm3: 1.60 }],
        },
        profiles: [{
          timeHours: 120,
          rmseGcm3: 0.03,
          maxAbsErrorGcm3: 0.05,
          topMinusBottom: { targetGcm3: -0.08, predictedGcm3: -0.07 },
          points: [{ depthMm: 5, targetDensityGcm3: 1.65, predictedDensityGcm3: 1.62 }],
        }],
      }],
    },
    contextualPapers: [{
      paper: 'Benzinger 1998',
      use: 'Contextual kinetics reference',
      observations: [{ label: '1095 C' }],
    }],
    scorecard: {
      protocol: 'CVI-7/1',
      metrics: { meanGainPct: metric, worstEndpointPct: metric, worstRadialRMSE: metric, worstCarbonPct: metric },
    },
  };

  withLocale('en', () => {
    const fixedHtml = validationTable(catalog, catalog, 'fast');
    assertNoCjk(fixedHtml, 'validationTable fixed');
    assert.ok(fixedHtml.includes('CVI-7/1'));

    const m3Run: Matrix = {
      ...catalog,
      microstructureModel: 'ts-bosanquet',
      kineticsModel: 'm3-lh-pathway',
      fiberOrientation: 'planar-xy',
      thermalBoundaryMode: 'danckwerts-pid',
      substepConservationMode: 'pfr-damped',
      textureDensityCoupling: true,
      textureDensityModel: 'zhang2002-h2-ch4',
      molarExpansionFlow: true,
      inletControlMode: 'velocity',
      speciesConvergenceMode: 'adaptive',
      developmentMetrics: catalog.scorecard!.metrics,
    };
    const trialHtml = validationTable(catalog, m3Run, 'standard');
    assertNoCjk(trialHtml, 'validationTable trial');

    assertNoCjk(auditSummary(sim.diagnostics!.numericalAudit), 'auditSummary');
    assertNoCjk(boundaryAuditSummary(sampleBoundaryAudit), 'boundaryAuditSummary');
    assertNoCjk(speciesConvergenceStepTable([sampleStep]), 'speciesConvergenceStepTable');
    assertNoCjk(meshStudyTable(meshStudy), 'meshStudyTable');
    assertNoCjk(microstructureModelOptions('ts-bosanquet'), 'microstructureModelOptions');
    assertNoCjk(kineticsModelOptions('m3-lh-pathway'), 'kineticsModelOptions');
    assertNoCjk(kineticsModelOptions('m6-high-t-soot'), 'kineticsModelOptions M6');
    assertNoCjk(wallReactionModeOptions('graphite-wall'), 'wallReactionModeOptions M6');
    assertNoCjk(fiberOrientationOptions('planar-xy'), 'fiberOrientationOptions');
    assertNoCjk(thermalBoundaryModeOptions('danckwerts-pid'), 'thermalBoundaryModeOptions');
    assertNoCjk(substepConservationModeOptions('pfr-damped'), 'substepConservationModeOptions');
    assertNoCjk(textureDensityModelOptions('zhang2002-h2-ch4'), 'textureDensityModelOptions');
    assertNoCjk(blindCatalogSummary([{ sourceId: 'jeong2019-kicet', doi: '10.4191/kcers.2019.56.3.09', digitizedFlag: false, split: 'blind' }], 'loaded'), 'blindCatalogSummary loaded');
    assertNoCjk(blindCatalogSummary(undefined, 'offline'), 'blindCatalogSummary offline');
    assertNoCjk(siteModelOptions('local'), 'siteModelOptions');
    assertNoCjk(compareFieldsMarkup(), 'compareFieldsMarkup');

    const reportEn = generateEngineeringReportHtml(sim, 60, undefined, meshStudy);
    assert.ok(reportEn.includes('<html lang="en">'));
    assert.ok(reportEn.includes('Wall 1'), 'Preset sensor labels should localize to Wall N in English reports');
    assertNoCjk(reportEn, 'generateEngineeringReportHtml (en)');

    assertNoCjk(chart(sim, 60, sim), 'chart');
    assertNoCjk(layerTable(sim, 60), 'layerTable');
    assertNoCjk(profileChart(sim, 60), 'profileChart');
    assertNoCjk(sensorTable(sim), 'sensorTable');
    assert.ok(sensorTable(sim).includes('Wall 1'));
    assertNoCjk(comparison(sim, 60, sim), 'comparison');
    assertNoCjk(sweepPanel(null, { parameter: 'temperature', minValue: 950, maxValue: 1150, steps: 5, running: false }), 'sweepPanel');
    assertNoCjk(calibrationPanel(null, { rawRows: '20, 0.72', metric: 'meanDensity', running: false }), 'calibrationPanel');

    for (const viewMode of ['density', 'porosity', 'temperature', 'pressure', 'species', 'magnetic', 'flow', 'deposition'] as const) {
      assertNoCjk(fieldBounds(sim, viewMode, 'c1', 60, 'b').label, `fieldBounds(${viewMode})`);
    }
  });

  withLocale('zh-CN', () => {
    const reportZh = generateEngineeringReportHtml(sim, 60, undefined, meshStudy);
    assert.ok(reportZh.includes('<html lang="zh-CN">'));
    assert.ok(reportZh.includes('壁面1'));
    assert.ok(CJK_RE.test(reportZh));
  });
});

test('validateConfig, constrainArrangement, and offline worker refusals localize cleanly without CJK in en', async () => {
  withLocale('en', () => {
    assert.throws(
      () => validateConfig({ ...DEFAULT, temperature: 500 }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig temperature');
        return /800/.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, inletControlMode: 'velocity', flow: 15, inletVelocityMs: 0.45 }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig velocity+flow');
        return /velocity/i.test(err.message);
      },
    );

    const objs = generateArrangement(DEFAULT);
    const felt = objs.find(item => item.role === 'porous')!;
    const moved = moveArrangementObject(objs, felt.id, { diameter: 900, x: 500 });
    const constrained = constrainArrangement(moved, DEFAULT);
    assert.ok(constrained.issues.length > 0);
    for (const issue of constrained.issues) {
      assertNoCjk(issue.message, 'constrainArrangement issue');
    }
  });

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
    const m3Cfg = validateConfig({ ...DEFAULT, microstructureModel: 'ts-bosanquet' });
    const m4Cfg = validateConfig({ ...DEFAULT, thermalBoundaryMode: 'danckwerts-pid' });
    const velCfg = validateConfig({ ...DEFAULT, inletControlMode: 'velocity', flow: null, inletVelocityMs: 0.45 });

    setLocale('en');
    await assert.rejects(
      () => client.calculateWorker(m3Cfg),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'calculateWorker M3 refusal');
        return /M3.*Python FVM/i.test(err.message);
      },
    );
    await assert.rejects(
      () => client.calculateWorker(m4Cfg),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'calculateWorker M4 refusal');
        return /M4.*Python FVM/i.test(err.message);
      },
    );
    await assert.rejects(
      () => client.calculateWorker(velCfg),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'calculateWorker velocity refusal');
        return /velocity.*Python FVM/i.test(err.message);
      },
    );
    for (const phase of ['voxelize', 'thermalEm', 'flow', 'transport', 'densify', 'assemble', 'done'] as WorkerPhaseKey[]) {
      const label = client.translateWorkerPhase(phase);
      assert.ok(label && label.length > 0, `translateWorkerPhase(${phase}) must return a non-empty string`);
      assertNoCjk(label, `translateWorkerPhase(${phase})`);
    }

    setLocale('zh-CN');
    await assert.rejects(
      () => client.calculateWorker(m3Cfg),
      /M3 微结构或动力学试算模型需要连接 Python FVM 后端/,
    );
    await assert.rejects(
      () => client.calculateWorker(m4Cfg),
      /M4 可选物理试算选项.*需要连接 Python FVM 后端/,
    );
    await assert.rejects(
      () => client.calculateWorker(velCfg),
      /给定入口速度模式 \(velocity\) 需要连接 Python FVM 后端/,
    );

    // Guest local trial compatibility helper + AbortSignal support
    assert.equal(client.getWorkerUnsupportedReason(DEFAULT), null);
    const ofCfg = validateConfig({ ...DEFAULT, solverEngine: 'openfoam-cantera' });
    const m10Cfg = validateConfig({ ...DEFAULT, buoyancyMode: 'variable-density' });
    const zhOfReason = client.getWorkerUnsupportedReason(ofCfg);
    assert.ok(zhOfReason && /OpenFOAM/.test(zhOfReason));
    assert.ok(client.getWorkerUnsupportedReason(m10Cfg));
    setLocale('en');
    const enOfReason = client.getWorkerUnsupportedReason(ofCfg);
    assert.ok(enOfReason && /OpenFOAM/i.test(enOfReason));
    assertNoCjk(enOfReason, 'getWorkerUnsupportedReason openfoam EN');
    await assert.rejects(
      () => client.calculateLocalTrial(m10Cfg),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'calculateLocalTrial M10 refusal EN');
        return /Python FVM/i.test(err.message);
      },
    );
    const aborted = new AbortController();
    aborted.abort();
    await assert.rejects(
      () => client.calculateLocalTrial(DEFAULT, undefined, undefined, aborted.signal),
      err => err instanceof Error && err.name === 'AbortError',
    );
  } finally {
    setLocale('en');
    hooks.deregister();
  }
});

test('M5 Accept-Language header injection on all client APIs and offline refusal for blind endpoints', async () => {
  const root = resolve(import.meta.dirname, '..');
  const clientSrc = readFileSync(resolve(root, 'src/simulation-client.ts'), 'utf8');
  const fetchMatches = [...clientSrc.matchAll(/\bfetch\(/g)];
  assert.ok(fetchMatches.length >= 16, `Expected >= 16 fetch() calls in simulation-client.ts, found ${fetchMatches.length}`);
  for (const m of fetchMatches) {
    const snippet = clientSrc.slice(m.index!, m.index! + 240);
    assert.ok(snippet.includes('apiHeaders('), `Every fetch() in simulation-client.ts must use apiHeaders(): ${snippet}`);
  }

  const mainSrc = readFileSync(resolve(root, 'src/main.ts'), 'utf8');
  assert.ok(mainSrc.includes('/api/auth/google/login?lang=${encodeURIComponent(getLocale())}'));
  assert.ok(mainSrc.includes('studies.refreshLocaleCatalogs('));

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

  const savedFetch = globalThis.fetch;
  const seenHeaders: Array<{ url: string; acceptLang: string | undefined }> = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const hdrs = init?.headers as Record<string, string> | undefined;
    seenHeaders.push({ url: String(input), acceptLang: hdrs?.['Accept-Language'] });
    return new Response(JSON.stringify({ status: 'ok', split: 'blind', scored: false, scorecard: null, frozenParameters: true, zeroFitting: true, datasets: [], results: {}, elapsedSec: 0.1, protocol: 'M5' }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  }) as typeof fetch;

  try {
    const client = await import('../src/simulation-client.ts');
    setLocale('en');
    assert.deepEqual(client.apiHeaders({ 'Content-Type': 'application/json' }), {
      'Accept-Language': 'en',
      'Content-Type': 'application/json',
    });
    await client.fetchBlindCatalog();
    await client.runBlindValidation({ datasetIds: ['jeong2019-kicet'], modelPresets: ['legacy'], grid: 'fast' });

    setLocale('zh-CN');
    assert.equal(client.apiHeaders()['Accept-Language'], 'zh-CN');
    await client.fetchBlindCatalog();
    await client.requestStudy('/api/validation/benchmarks');

    assert.deepEqual(seenHeaders, [
      { url: '/api/validation/blind-catalog', acceptLang: 'en' },
      { url: '/api/validation/blind', acceptLang: 'en' },
      { url: '/api/validation/blind-catalog', acceptLang: 'zh-CN' },
      { url: '/api/validation/benchmarks', acceptLang: 'zh-CN' },
    ]);

    // Explicit file:// offline refusal must reject without invoking fetch
    const callsBeforeOffline = seenHeaders.length;
    const savedWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
    Object.defineProperty(globalThis, 'window', {
      value: { location: { protocol: 'file:', href: 'file:///Users/test/dist-offline/index.html', search: '', pathname: '/Users/test/dist-offline/index.html', hash: '' } },
      configurable: true,
      writable: true,
    });
    try {
      setLocale('en');
      await assert.rejects(() => client.fetchBlindCatalog(), err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'fetchBlindCatalog offline en');
        return /offline|backend/i.test(err.message);
      });
      await assert.rejects(() => client.runBlindValidation({ datasetIds: ['jeong2019-kicet'], modelPresets: ['legacy'], grid: 'fast' }), err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'runBlindValidation offline en');
        return /offline|backend/i.test(err.message);
      });
      setLocale('zh-CN');
      await assert.rejects(() => client.fetchBlindCatalog(), /离线单文件模式不支持独立盲测/);
      await assert.rejects(() => client.runBlindValidation({ datasetIds: ['jeong2019-kicet'], modelPresets: ['legacy'], grid: 'fast' }), /离线单文件模式不支持独立盲测/);
    } finally {
      if (savedWindow) Object.defineProperty(globalThis, 'window', savedWindow);
      else delete (globalThis as Record<string, unknown>).window;
    }
    assert.equal(seenHeaders.length, callsBeforeOffline, 'file:// offline refusal must not invoke fetch()');
  } finally {
    globalThis.fetch = savedFetch;
    setLocale('en');
    hooks.deregister();
  }
});

test('M5 0ms structured-code re-localization translates all boundary, validation, solver warnings & calibration notFitted cleanly with zero CJK in en', () => {
  const allBoundaryEntries = [
    { code: 'BOUNDARY_INLET_BLOCKED', params: {} },
    { code: 'BOUNDARY_INLET_OCCLUDED', params: { occludedPct: 35.4, openAreaMm2: 180.25 } },
    { code: 'BOUNDARY_AREA_MISMATCH', params: { openAreaMm2: 240.1, nominalAreaMm2: 263.89, diffPct: -9.0 } },
    { code: 'BOUNDARY_OUTLET_TANGENTIAL', params: { tangentialPct: 18.5 } },
    { code: 'BOUNDARY_B6A_VOL_RELAX', params: { stepIndex: null, diffPct: 0.083 } },
    { code: 'BOUNDARY_B6A_VOL_RELAX', params: { stepIndex: 0, diffPct: 0.041 } },
    { code: 'BOUNDARY_B6A_VOL_RELAX', params: { stepIndex: 2, diffPct: -0.125 } },
    { code: 'BOUNDARY_INLET_TEMP_NONUNIFORM', params: { minK: 300.0, maxK: 412.5 } },
    { code: 'BOUNDARY_FLOW_MASS_FLUX_ERR', params: { errPct: 0.214 } },
    { code: 'BOUNDARY_SPECIES_CARBON_FLUX_ERR', params: { errPct: -0.189 } },
    { code: 'BOUNDARY_INLET_FALLBACK_RELOCATED', params: {} },
  ];
  const boundaryAudit: BoundaryAudit = {
    slmStandard: { temperatureK: 273.15, pressureKpa: 101.325, gasConstantJMolK: 8.314462618, molarVolumeLPerMol: 22.41397 },
    controlMode: 'flow',
    inletVelocityTemperatureBasis: 'hot-setpoint',
    inletAreaBasis: 'open-grid',
    route: 'bottom',
    solverModeUsed: 'axisymmetric',
    isothermal: false,
    geometry: {
      nominalApertureBasis: 'circle', nominalApertureAreaMm2: 263.89, unoccludedGridAreaMm2: 240.1,
      openGridAreaMm2: 240.1, outletOpenGridAreaMm2: 240.1, inletCellCount: 4, outletCellCount: 4,
      inletRegionCounts: { GAS: 4 }, openVsNominalAreaPct: -9.0, occludedAreaFraction: 0.354,
      blockageStatus: 'partially-occluded', inletFallbackRelocated: true,
    },
    thermalState: {
      setpointTempK: 1323, inletTempMeanK: 350, inletTempMinK: 300, inletTempMaxK: 412.5,
      inletTempHarmonicK: 345, outletTempMeanK: 1320, inletTempUniform: false,
    },
    flowAndVelocity: {
      specifiedFlowSlm: 15, specifiedVelocityMs: null, effectiveFlowSlm: 15,
      actualInletVelocityMs: 0.2, hotEquivalentVelocityOpenGridMs: 0.9, hotEquivalentVelocityNominalMs: 0.85,
      hotToActualVelocityRatio: 4.5,
    },
    fluxConservation: {
      analyticalMolarFlowMolS: 0.01, analyticalCarbonMolarFlowMolS: 0.005, analyticalMassFlowKgS: 0.0002,
      discreteFlowMassInflowKgS: 0.0002, discreteFlowMassRelErrPct: 0.214,
      discreteFlowVolumetricInflowM3S: 0.0001, discreteSpeciesVolumetricInflowM3S: 0.0001,
      flowVsSpeciesInletVolRelDiffPct: 0.083, discreteSpeciesCarbonInflowMolS: 0.005,
      discreteSpeciesCarbonRelErrPct: -0.189, outletNormalVolumetricOutflowM3S: 0.0004,
      outletNetDivergenceOutflowM3S: 0.0005, outletTangentialFlowFractionPct: 18.5,
    },
    // Intentionally raw Chinese warnings to prove 0ms structured-code re-localization overrides stale prose
    warnings: allBoundaryEntries.map(() => '陈旧中文提示'),
    warningCodes: allBoundaryEntries.map(e => e.code),
    warningEntries: allBoundaryEntries,
  };

  const allWindowCodes = [
    'WINDOW_SCHEDULE', 'WINDOW_IMPORTED_MESH', 'WINDOW_SURFACE_RADIATION', 'WINDOW_TWO_SCALE',
    'WINDOW_BIMODAL_PORE', 'WINDOW_SITE_SAT_LOCAL', 'WINDOW_SITE_SAT_FEED', 'WINDOW_TEXTURE_LEGACY',
    'WINDOW_M3_TS_BOSANQUET', 'WINDOW_M3_RIKVOLD_STELL', 'WINDOW_M3_FIBER_ORIENTATION',
    'WINDOW_M3_LH_SATURATED', 'WINDOW_M3_LH_PATHWAY', 'WINDOW_M6_PROPANE_PATHWAY', 'WINDOW_M6_HIGH_T_SOOT',
    'WINDOW_M6_GRAPHITE_WALL', 'WINDOW_M7_DUAL_SCALE_TOW', 'WINDOW_M7_HIGH_T_PAH_SOOT',
    'WINDOW_M8_PROPANE_PAH', 'WINDOW_M8_LAMINATE_CRACK', 'WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW',
    'WINDOW_M9_METHANE_CRECK_PAH', 'WINDOW_M9_PROPANE_2TIER_PAH',
    'WINDOW_M10_BUOYANCY', 'WINDOW_M10_AXIAL_WALL_PROFILE', 'WINDOW_M10_OVERCOAT_CRUST',
    'WINDOW_HIGH_T_ABOVE_1300C',
    'WINDOW_M4_THERMAL_DANCKWERTS',
    'WINDOW_M4_SUBSTEP_CONSERVATION', 'WINDOW_M4_TEXTURE_ZHANG2002', 'WINDOW_M4_MOLAR_EXPANSION',
    'WINDOW_M3_KINETICS_PLUS_M4_TEXTURE', 'WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE',
    'WINDOW_CUSTOM_MECHANISM', 'WINDOW_ANISOTROPIC_TRANSPORT', 'WINDOW_NON_METHANE_OR_NON_RESISTANCE',
    'WINDOW_TEMP_RANGE', 'WINDOW_PRESSURE_RANGE', 'WINDOW_POROSITY_RANGE', 'WINDOW_DURATION_RANGE',
    'WINDOW_3D_RESISTANCE_NO_HEATER',
  ];
  const windowEntries = allWindowCodes.map(code => ({
    code,
    params: code === 'WINDOW_M3_FIBER_ORIENTATION'
      ? { orientation: 'planar-xy' }
      : code === 'WINDOW_M4_SUBSTEP_CONSERVATION'
        ? { mode: 'pfr-damped' }
        : {},
  }));
  const validation = {
    quantitativeStatus: 'uncalibrated-nominal-model',
    kineticScale: 1,
    accuracyStatement: '旧中文说明',
    literatureConfidence: 'trend-only' as const,
    windowIssues: allWindowCodes.map(() => '旧中文窗口告警'),
    windowIssueCodes: allWindowCodes,
    windowIssueEntries: windowEntries,
    requiredForPaperReproduction: [],
  };
  const solverSim = {
    solverWarnings: ['旧中文求解器告警1', '旧中文求解器告警2', '旧中文求解器告警3', '旧中文求解器告警4', '旧中文求解器告警5'],
    solverWarningCodes: [
      'SOLVER_ISOTHERMAL_CONTROL',
      'SOLVER_AXISYMMETRIC_REDUCTION',
      'SOLVER_SUBCELL_STRIP',
      'SOLVER_3D_RESISTANCE_NO_HEATER',
      'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY',
    ],
    solverWarningEntries: [
      { code: 'SOLVER_ISOTHERMAL_CONTROL', params: {} },
      { code: 'SOLVER_AXISYMMETRIC_REDUCTION', params: { ids: ['h1', 'h2', 'h3', 'h4', 'h5'], totalCount: 5 } },
      { code: 'SOLVER_SUBCELL_STRIP', params: { depthMm: 2.0 } },
      { code: 'SOLVER_3D_RESISTANCE_NO_HEATER', params: {} },
      { code: 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY', params: { rayleighNumber: 2.5e7 } },
    ],
  };

  withLocale('en', () => {
    const bEn = formatBoundaryWarnings(boundaryAudit);
    assert.equal(bEn.length, allBoundaryEntries.length);
    for (const line of bEn) assertNoCjk(line, 'formatBoundaryWarnings en');
    assert.ok(!bEn[4].startsWith('Step ') && bEn[4].includes('+0.083%'));
    assert.ok(bEn[5].startsWith('Step 0: ') && bEn[5].includes('+0.041%'));
    assert.ok(bEn[6].startsWith('Step 2: ') && bEn[6].includes('-0.125%'));
    assertNoCjk(boundaryAuditSummary(boundaryAudit), 'boundaryAuditSummary en structured');

    const accEn = formatValidationAccuracy(validation);
    assertNoCjk(accEn, 'formatValidationAccuracy en');
    assert.ok(accEn.includes('nominal') && accEn.includes('trend analysis'));

    const wEn = formatValidationIssues(validation);
    assert.equal(wEn.length, 41);
    for (const line of wEn) assertNoCjk(line, 'formatValidationIssues en');
    assert.ok(wEn.some(s => s.includes('planar-xy')));
    assert.ok(wEn.some(s => s.includes('pfr-damped')));

    const sEn = formatSolverWarnings(solverSim);
    assert.equal(sEn.length, 5);
    for (const line of sEn) assertNoCjk(line, 'formatSolverWarnings en');
    assert.ok(sEn[1].includes('h1, h2, h3, h4') && sEn[1].includes('5 total'));
    assert.ok(sEn[2].includes('2 mm'));
    assert.ok(sEn[4].includes('Ra=2.50e+7'));

    const sim = simulate(validateConfig({ ...DEFAULT, hours: 10 }));
    sim.validation = validation;
    sim.diagnostics = { ...(sim.diagnostics as NonNullable<typeof sim.diagnostics>), boundaryAudit };
    assertNoCjk(generateEngineeringReportHtml(sim, 0), 'engineering report with stale zh strings + structured entries');

    const notFittedEn = formatCalibrationNotFitted(['活化能', '气相裂解速率', 'effective diffusivity correlations', '反应器入口几何']);
    for (const item of notFittedEn) assertNoCjk(item, 'formatCalibrationNotFitted en');
    assert.ok(notFittedEn.includes('activation energies'));
  });

  withLocale('zh-CN', () => {
    const bZh = formatBoundaryWarnings(boundaryAudit);
    assert.ok(!bZh[4].startsWith('第 ') && bZh[4].includes('+0.083%'));
    assert.ok(bZh[5].startsWith('第 0 步') && bZh[5].includes('+0.041%'));
    assert.ok(bZh[6].startsWith('第 2 步') && bZh[6].includes('-0.125%'));
    assert.ok(CJK_RE.test(formatValidationAccuracy(validation)));
    assert.equal(formatValidationIssues(validation).length, 41);
    assert.ok(formatSolverWarnings(solverSim)[1].includes('等 5 件'));
    const notFittedZh = formatCalibrationNotFitted(['activation energies', 'gas-phase cracking rates', 'effective diffusivity correlations', 'reactor inlet geometry']);
    assert.deepEqual(notFittedZh, ['活化能', '气相裂解速率', '有效扩散率关联式', '反应器入口几何']);
  });
});

test('M5 blind runner outputs and campaign audit/CI95 render with zero CJK in en and localize cleanly in zh-CN', () => {
  const blindHtmlEn = withLocale('en', () =>
    blindGapLedgerHtml({
      cumulativeCases: 45,
      independentLabCases: 35,
      fibrousIndependentCases: 33,
      cumulativeSpatialReadings: 125,
      fibrousSpatialReadings: 80,
      propaneCases: 15,
      targets: [
        { id: 'cases', required: 30, achieved: 45, status: 'met', detail: '45 verified cases' },
        { id: 'multi_layer', required: 3, achieved: 0, status: 'open', detail: 'Needs partner furnace data' },
      ],
    }) + blindValidationResultsHtml({
      protocol: 'Phase-M5-Independent-Blind-Validation',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'fast',
      elapsedSec: 1.42,
      results: {
        'park1994-krict-propane': {
          sourceId: 'park1994-krict-propane',
          split: 'blind',
          presets: [
            {
              modelPreset: 'legacy',
              displaySummary: {
                primaryMetrics: [{ key: 'rmse', label: 'Density RMSE', value: 0.142, unit: 'g/cm³' }],
                failedSteps: 0,
                maxCarbonImbalancePct: 0.45,
                elapsedSec: 0.91,
              },
              displayCases: [{
                caseId: 'P1',
                condition: '1050 °C, 10 kPa, C3H8',
                metricLabel: 'Bulk Density',
                observed: '1.42 g/cm³',
                predicted: '1.56 g/cm³',
                error: '+9.9%',
                failedSteps: 0,
                carbonImbalancePct: 0.45,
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
    }),
  );
  assertNoCjk(blindHtmlEn, 'blindValidationResultsHtml + blindGapLedgerHtml en');
  assert.doesNotMatch(blindHtmlEn, /score-cell|\bPass\b|达标/);

  const draft = auditCampaignDraft({
    runId: 'Run-01',
    isSynthetic: true,
    config: { hours: 2, temperature: 1050 },
    points: [{ timeHours: 2, meanDensity: 0.25 }],
    specimenIds: ['SP-1'],
    batchId: 'B-1',
    holdoutRuns: [{
      runId: ' run-01 ',
      config: { hours: 2, temperature: 1060 },
      points: [{ timeHours: 2, meanDensity: 0.26 }],
      specimenIds: ['sp-1'],
      batchId: 'b-1',
    }],
  });
  assert.equal(draft.valid, false);
  const preflightEn = withLocale('en', () => renderCampaignPreflightHtml(draft));
  assertNoCjk(preflightEn, 'renderCampaignPreflightHtml en');

  const fitEn = withLocale('en', () => renderCampaignFitSummary({
    converged: true,
    identifiable: true,
    parameters: { kineticScale: 1.1234 },
    ci95: { kineticScale: [1.02, 1.24] },
    intakeAudit: {
      valid: true, strictReady: false, isSynthetic: true, trainRunCount: 1, holdoutRunCount: 1,
      errorCodes: [], errors: [], warningCodes: ['INTAKE_SYNTHETIC_DATA'], warnings: ['Synthetic data'],
    },
    training: [{ runId: 'A', meanAbsGainErrorPct: 2.1, flowBalancePassed: true, speciesOk: true, carbonOk: true, carbonImbalancePct: 0.12 }],
    holdout: [{ runId: 'B', meanAbsGainErrorPct: 3.4, flowBalancePassed: true, speciesOk: false, speciesFailedSteps: 2, carbonOk: false, carbonImbalancePct: 2.34 }],
  }));
  assertNoCjk(fitEn, 'renderCampaignFitSummary en');
  assert.ok(fitEn.includes('[1.020, 1.240]'));
});

test('M6 i18n parity: new validation errors, offline refusals, soot/wall audit, and PRESET_PROPANE_ONLY have zero CJK in en', async () => {
  withLocale('en', () => {
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm6-propane-pathway' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m6-propane-pathway');
        return /propane/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm6-high-t-soot' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m6-high-t-soot');
        return /methane/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'argon', wallReactionMode: 'graphite-wall' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig graphite-wall');
        return /graphite-wall/i.test(err.message);
      },
    );

    const auditEn = auditSummary({
      carbonLimitPct: 1,
      carbonImbalancePct: 0.001,
      carbonImbalanceG: 1e-5,
      maxFlowImbalancePct: 0.01,
      solidInventoryDefectG: 0,
      maxAbsEnergyEquationDefectW: null,
      sootCarbonLossPct: 35.92,
      sootYieldPct: 48.1,
      sootAerosolG: 0.72,
      peakSootAreaMInv: 14.2,
      wallDepositionPct: 2.35,
      wallDepositedG: 0.047,
    });
    assertNoCjk(auditEn, 'auditSummary M6 soot/wall');
    assert.ok(auditEn.includes('35.92%') && auditEn.includes('2.35%'));

    const blindEn = blindValidationResultsHtml({
      protocol: 'Phase-M6-Blind',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'fast',
      elapsedSec: 1.5,
      results: {
        'sohda1997-tanso-methane': {
          sourceId: 'sohda1997-tanso-methane',
          split: 'blind',
          presets: [
            { modelPreset: 'm6-propane-pathway', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm6-high-t-soot', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          ],
        },
      },
    });
    assertNoCjk(blindEn, 'blindValidationResultsHtml M6 skips');
    assert.ok(blindEn.includes('Propane-only M6'));
    assert.ok(blindEn.includes('Methane-only M6'));
    assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  });
});

test('M7 i18n parity: options, validation errors, dualScale & heavy-PAH audit, and M7 blind skips have zero CJK in en', () => {
  withLocale('en', () => {
    assertNoCjk(microstructureModelOptions('m7-dual-scale-tow'), 'microstructureModelOptions M7');
    assertNoCjk(kineticsModelOptions('m7-high-t-pah-soot'), 'kineticsModelOptions M7');

    assert.throws(
      () => validateConfig({ ...DEFAULT, microstructureModel: 'm7-dual-scale-tow', couplingMode: 'two-scale', layout: 'stack' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m7-dual-scale-tow two-scale');
        return /two-scale|coupled/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm7-high-t-pah-soot' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m7-high-t-pah-soot propane');
        return /methane/i.test(err.message);
      },
    );

    const auditEn = auditSummary(
      {
        carbonLimitPct: 1,
        carbonImbalancePct: 0.0001,
        carbonImbalanceG: 1e-6,
        maxFlowImbalancePct: 0.01,
        solidInventoryDefectG: 0,
        maxAbsEnergyEquationDefectW: null,
        sootCarbonLossPct: 36.72,
        sootYieldPct: 48.2,
        outletPahPpm: 42.93,
        peakPahMolM3: 1.85e-4,
      },
      {
        m6Active: true,
        m7PahActive: true,
        dualScale: {
          meanEpsMicro: 0.013,
          meanEpsMacro: 0.133,
          meanMacroCoatingUm: 20.13,
          meanMicroCoatingUm: 1.82,
          meanTowEffectiveness: 0.561,
          closedMicroFraction: 1.0,
          closedMacroFraction: 0.0,
        },
      },
    );
    assertNoCjk(auditEn, 'auditSummary M7 dualScale + PAH');
    assert.ok(auditEn.includes('42.93 ppm') && auditEn.includes('20.13 µm') && auditEn.includes('100.0%'));

    const blindEn = blindValidationResultsHtml({
      protocol: 'Phase-M7-Blind',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'fast',
      elapsedSec: 1.8,
      results: {
        'sohda1997-tanso-methane': {
          sourceId: 'sohda1997-tanso-methane',
          split: 'blind',
          presets: [
            { modelPreset: 'm7-dual-scale-propane', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm7-high-t-pah-soot', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          ],
        },
      },
    });
    assertNoCjk(blindEn, 'blindValidationResultsHtml M7 skips');
    assert.ok(blindEn.includes('Propane-only M7'));
    assert.ok(blindEn.includes('Methane-only M7'));
    assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  });
});

test('Background jobs force-abort UI wiring and bilingual labels are complete with zero CJK in en', () => {
  assertNoCjk(tFor('en', 'jobs.forceCancel'), 'jobs.forceCancel');
  assertNoCjk(tFor('en', 'jobs.forceCancelDoneToast'), 'jobs.forceCancelDoneToast');
  assert.equal(tFor('zh-CN', 'jobs.forceCancel'), '强制中止');

  const mainSrc = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');
  assert.match(mainSrc, /const isCancelling = job\.state === 'cancelling'/);
  assert.match(mainSrc, /data-force-cancel-job=/);
  assert.match(mainSrc, /cancelBackgroundJob\(forceCancelId,\s*true\)/);

  const clientSrc = readFileSync(resolve(process.cwd(), 'src/simulation-client.ts'), 'utf8');
  assert.match(clientSrc, /export async function cancelBackgroundJob\(jobId: string,\s*force = false\)/);
  assert.match(clientSrc, /\?force=true/);
  assert.match(clientSrc, /method: 'DELETE',\s*headers: apiHeaders\(\),\s*credentials: 'same-origin',\s*keepalive: true/);
});

test('M8 i18n parity: options, validation errors, CH4/H-imbalance audit, Burgio/Sohda98 blind cards & M8 skips have zero CJK in en', () => {
  const enSrc = readFileSync(resolve(process.cwd(), 'src/locales/en.ts'), 'utf8');
  assert.equal(/[\u4e00-\u9fff]/.test(enSrc), false, 'src/locales/en.ts must contain zero CJK characters');

  withLocale('en', () => {
    assertNoCjk(microstructureModelOptions('m8-laminate-crack'), 'microstructureModelOptions M8');
    assertNoCjk(kineticsModelOptions('m8-propane-pah', { gas: 'propane' }), 'kineticsModelOptions M8');

    assert.throws(
      () => validateConfig({ ...DEFAULT, microstructureModel: 'm8-laminate-crack', couplingMode: 'two-scale', layout: 'stack' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m8-laminate-crack two-scale');
        return /two-scale|coupled/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm8-propane-pah' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m8-propane-pah methane');
        return /propane/i.test(err.message);
      },
    );

    const auditEn = auditSummary(
      {
        carbonLimitPct: 1,
        carbonImbalancePct: 1.2e-10,
        carbonImbalanceG: 1e-12,
        maxFlowImbalancePct: 0.004,
        solidInventoryDefectG: 5.33e-15,
        maxAbsEnergyEquationDefectW: null,
        sootCarbonLossPct: 47.59,
        sootYieldPct: 55.1,
        wallDepositionPct: 2.44,
        outletCh4MolPct: 19.4,
        outletPahPpm: 46.42,
        peakPahMolM3: 2.15e-4,
        maxHydrogenImbalancePct: 1.12e-8,
      },
      { m6Active: true, m8PropaneActive: true, wallActive: true },
    );
    assertNoCjk(auditEn, 'auditSummary M8 CH4 + PAH + H imbalance');
    assert.ok(auditEn.includes('19.40%') && auditEn.includes('46.42 ppm') && auditEn.includes('1.12e-8%'));

    const blindEn = blindValidationResultsHtml({
      protocol: 'Phase-M8-Blind',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'standard',
      elapsedSec: 3.2,
      results: {
        'burgio2014-enea-pilot-methane': {
          sourceId: 'burgio2014-enea-pilot-methane',
          split: 'blind',
          presets: [
            { modelPreset: 'm8-propane-pah', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm8-laminate-methane', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          ],
        },
        'sohda1998-tanso-part2-gap-flow': {
          sourceId: 'sohda1998-tanso-part2-gap-flow',
          split: 'blind',
          presets: [
            { modelPreset: 'm8-dual-scale-propane-pah-wall', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
          ],
        },
      },
    });
    assertNoCjk(blindEn, 'blindValidationResultsHtml M8 cards & skips');
    assert.ok(blindEn.includes('Propane-only M8'));
    assert.ok(blindEn.includes('Methane-only M8'));
    assert.ok(blindEn.includes('Pilot ID=300 mm'));
    assert.ok(blindEn.includes('same-lab-extension'));
    assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  });
});

test('M9 i18n parity: 1:1 EN/ZH keys, 0 CJK in en.ts, M9 kinetics options, validation, light-PAH audit, offline refusal & 6 blind presets', () => {
  const enSrc = readFileSync(resolve(process.cwd(), 'src/locales/en.ts'), 'utf8');
  assert.equal(/[\u4e00-\u9fff]/.test(enSrc), false, 'src/locales/en.ts must contain zero CJK characters');

  const enKeys = Object.keys(en).sort();
  const zhKeys = Object.keys(zhCN).sort();
  assert.deepEqual(enKeys, zhKeys, 'en.ts and zh-CN.ts must maintain strict 1:1 key parity');

  const requiredM9Keys: MessageKey[] = [
    'solver.m9Hint',
    'acceptance.speciesMetric.lightPah',
    'acceptance.kineticsModel.m9-methane-creck-pah',
    'acceptance.kineticsModel.m9-propane-2tier-pah',
    'acceptance.window.WINDOW_M9_METHANE_CRECK_PAH',
    'acceptance.window.WINDOW_M9_PROPANE_2TIER_PAH',
    'acceptance.audit.dtOutletLightPahPpm',
    'acceptance.audit.dtPeakLightPahMolM3',
    'acceptance.transfer.m9Kinetics',
    'acceptance.transfer.m9Config',
    'acceptance.val.trialPartM9Kinetics',
    'acceptance.val.bannerM9Kinetics',
    'acceptance.blind.preset.m9-methane-creck-pah',
    'acceptance.blind.preset.m9-methane-creck-pah-wall',
    'acceptance.blind.preset.m9-propane-2tier-pah',
    'acceptance.blind.preset.m9-dual-scale-propane-2tier-pah',
    'acceptance.blind.preset.m9-dual-scale-propane-2tier-pah-wall',
    'acceptance.blind.preset.m9-laminate-propane-2tier-pah',
    'acceptance.blind.skipM9MethaneOnly',
    'acceptance.blind.skipM9PropaneOnly',
    'studies.eq.lightPah',
    'studies.diag.colLightPahPpm',
    'studies.msg.runM9',
    'prod.sootQuantLightPah',
    'prod.sootQuantPeakLightPah',
    'report.bullet.m9MethaneCreckPahKinetics',
    'report.bullet.m9Propane2TierPahKinetics',
    'report.kpiOutletLightPah',
    'validate.m9MethaneCreckPahEngine',
    'validate.m9Propane2TierPahEngine',
    'client.offline.m9',
  ];
  for (const key of requiredM9Keys) {
    assertNoCjk(tFor('en', key), key);
    assert.ok(tFor('zh-CN', key).length > 0, `zh-CN missing non-empty copy for ${key}`);
  }

  withLocale('en', () => {
    assertNoCjk(kineticsModelOptions('m9-methane-creck-pah', { gas: 'methane' }), 'kineticsModelOptions M9 CH4');
    assertNoCjk(kineticsModelOptions('m9-propane-2tier-pah', { gas: 'propane' }), 'kineticsModelOptions M9 C3H8');

    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'propane', kineticsModel: 'm9-methane-creck-pah' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m9-methane-creck-pah propane');
        return /methane/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, gas: 'methane', kineticsModel: 'm9-propane-2tier-pah' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m9-propane-2tier-pah methane');
        return /propane/i.test(err.message);
      },
    );

    const auditEn = auditSummary(
      {
        carbonLimitPct: 1,
        carbonImbalancePct: 9.0e-11,
        carbonImbalanceG: 1e-12,
        maxFlowImbalancePct: 0.003,
        solidInventoryDefectG: 4.1e-15,
        maxAbsEnergyEquationDefectW: null,
        sootCarbonLossPct: 6.5,
        sootYieldPct: 14.2,
        wallDepositionPct: 2.8,
        outletCh4MolPct: 18.2,
        outletLightPahPpm: 124.6,
        peakLightPahMolM3: 5.9e-4,
        outletPahPpm: 38.4,
        peakPahMolM3: 1.6e-4,
        maxHydrogenImbalancePct: 8.5e-9,
      },
      { m6Active: true, m9Active: true, m9PropaneActive: true, wallActive: true },
    );
    assertNoCjk(auditEn, 'auditSummary M9 2-tier PAH');
    assert.ok(auditEn.includes('124.60 ppm') && auditEn.includes('38.40 ppm') && auditEn.includes('18.20%'));

    const blindEn = blindValidationResultsHtml({
      protocol: 'Phase-M9-Blind',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'standard',
      elapsedSec: 2.7,
      results: {
        'vignoles2012-lcts-propane': {
          sourceId: 'vignoles2012-lcts-propane',
          split: 'blind',
          presets: [
            { modelPreset: 'm9-methane-creck-pah', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
            { modelPreset: 'm9-methane-creck-pah-wall', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          ],
        },
        'burgio2014-enea-pilot-methane': {
          sourceId: 'burgio2014-enea-pilot-methane',
          split: 'blind',
          presets: [
            { modelPreset: 'm9-propane-2tier-pah', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm9-dual-scale-propane-2tier-pah', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm9-dual-scale-propane-2tier-pah-wall', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm9-laminate-propane-2tier-pah', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
          ],
        },
      },
    });
    assertNoCjk(blindEn, 'blindValidationResultsHtml M9 skips');
    assert.ok(blindEn.includes('Methane-only M9 CRECK 2-tier PAH'));
    assert.ok(blindEn.includes('Propane-only M9 2-tier PAH'));
    assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  });
});

test('M10 i18n parity: 1:1 EN/ZH keys, 0 CJK in en.ts, M10 buoyancy/preheat/overcoat controls, telemetry, warnings, and 3 blind presets', () => {
  const enSrc = readFileSync(resolve(process.cwd(), 'src/locales/en.ts'), 'utf8');
  assert.equal(/[\u4e00-\u9fff]/.test(enSrc), false, 'src/locales/en.ts must contain zero CJK characters');

  const enKeys = Object.keys(en).sort();
  const zhKeys = Object.keys(zhCN).sort();
  assert.deepEqual(enKeys, zhKeys, 'en.ts and zh-CN.ts must maintain strict 1:1 key parity');

  const requiredM10Keys: MessageKey[] = [
    'solver.buoyancyModeLabel',
    'solver.axialWallProfileLabel',
    'solver.inletGasTempLabel',
    'solver.inletPreheatLengthLabel',
    'solver.outletCooldownLengthLabel',
    'solver.wallInletTempLabel',
    'solver.wallOutletTempLabel',
    'solver.wallTempAutoPlaceholder',
    'solver.axialWallProfilePtsLabel',
    'solver.overcoatModelLabel',
    'solver.m10Hint',
    'acceptance.buoyancyMode.legacy',
    'acceptance.buoyancyMode.off',
    'acceptance.buoyancyMode.boussinesq',
    'acceptance.buoyancyMode.variable-density',
    'acceptance.axialWallProfile.off',
    'acceptance.axialWallProfile.preheat-ramp',
    'acceptance.axialWallProfile.trapezoid',
    'acceptance.axialWallProfile.tabulated',
    'acceptance.overcoatModel.off',
    'acceptance.overcoatModel.external-crust',
    'acceptance.parseErr.buoyancyMode',
    'acceptance.parseErr.axialWallProfile',
    'acceptance.parseErr.overcoatModel',
    'acceptance.window.WINDOW_M10_BUOYANCY',
    'acceptance.window.WINDOW_M10_AXIAL_WALL_PROFILE',
    'acceptance.window.WINDOW_M10_OVERCOAT_CRUST',
    'acceptance.solverWarn.SOLVER_BUOYANCY_HIGH_RA_UNSTEADY',
    'acceptance.benchInterp.BENCHMARK_INTERP_M10_TRIAL',
    'acceptance.audit.dtBuoyancyMode',
    'acceptance.audit.dtBuoyancyDimless',
    'acceptance.audit.dtBuoyancyPlume',
    'acceptance.audit.dtAxialWallProfile',
    'acceptance.audit.dtOvercoatShare',
    'acceptance.audit.dtOvercoatThickness',
    'acceptance.audit.dtOvercoatSealed',
    'acceptance.transfer.m10Buoyancy',
    'acceptance.transfer.m10Overcoat',
    'acceptance.transfer.m10Config',
    'acceptance.val.trialPartBuoyancy',
    'acceptance.val.trialPartOvercoat',
    'acceptance.val.bannerBuoyancy',
    'acceptance.val.bannerOvercoat',
    'acceptance.blind.preset.m10-methane-creck-pah-wall-overcoat',
    'acceptance.blind.preset.m10-dual-scale-propane-2tier-pah-wall-overcoat',
    'acceptance.blind.preset.m10-laminate-propane-2tier-pah-overcoat',
    'acceptance.blind.skipM10MethaneOnly',
    'acceptance.blind.skipM10PropaneOnly',
    'acceptance.blind.colOvercoatUm',
    'studies.diag.colOvercoat',
    'studies.panel.m10Summary',
    'studies.panel.buoyancyLabel',
    'studies.panel.overcoatLabel',
    'studies.msg.runM10',
    'studies.err.mismatchBuoyancy',
    'studies.err.mismatchOvercoat',
    'prod.buoyancyConvOk',
    'prod.buoyancyConvUnsteady',
    'prod.buoyancySummary',
    'prod.axialWallSummary',
    'prod.overcoatSummary',
    'report.bullet.m10Buoyancy',
    'report.bullet.m10AxialWall',
    'report.bullet.m10Overcoat',
    'report.rowBuoyancyMode',
    'report.rowAxialWallProfile',
    'report.rowOvercoatModel',
    'report.kpiBuoyancy',
    'report.kpiAxialWall',
    'report.kpiOvercoatCrust',
    'report.kpiOvercoatBalance',
    'validate.m10BuoyancyEngine',
    'validate.m10AxialWallEngine',
    'validate.m10OvercoatEngine',
    'validate.m10PreheatRamp',
    'validate.m10Trapezoid',
    'validate.m10Tabulated',
    'client.offline.m10',
  ];
  for (const key of requiredM10Keys) {
    assertNoCjk(tFor('en', key), key);
    assert.ok(tFor('zh-CN', key).length > 0, `zh-CN missing non-empty copy for ${key}`);
  }

  withLocale('en', () => {
    for (const label of Object.values(BUOYANCY_MODE_LABELS)) assertNoCjk(label, 'BUOYANCY_MODE_LABELS');
    for (const label of Object.values(AXIAL_WALL_PROFILE_MODE_LABELS)) assertNoCjk(label, 'AXIAL_WALL_PROFILE_MODE_LABELS');
    for (const label of Object.values(OVERCOAT_MODEL_LABELS)) assertNoCjk(label, 'OVERCOAT_MODEL_LABELS');
    assertNoCjk(buoyancyModeOptions('variable-density'), 'buoyancyModeOptions');
    assertNoCjk(axialWallProfileModeOptions('tabulated'), 'axialWallProfileModeOptions');
    assertNoCjk(overcoatModelOptions('external-crust'), 'overcoatModelOptions');
    assertNoCjk(formatBenchmarkInterpretation({ interpretationCode: 'BENCHMARK_INTERP_M10_TRIAL' }), 'BENCHMARK_INTERP_M10_TRIAL');
    assertNoCjk(blindPresetLabel({ id: 'm10-methane-creck-pah-wall-overcoat', label: '' }), 'm10 methane preset label');
    assertNoCjk(blindPresetLabel({ id: 'm10-dual-scale-propane-2tier-pah-wall-overcoat', label: '' }), 'm10 dual-scale preset label');
    assertNoCjk(blindPresetLabel({ id: 'm10-laminate-propane-2tier-pah-overcoat', label: '' }), 'm10 laminate preset label');

    assert.throws(
      () => validateConfig({ ...DEFAULT, overcoatModel: 'external-crust', gas: 'argon' }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m10 overcoat argon');
        return /external-crust/i.test(err.message);
      },
    );
    assert.throws(
      () => validateConfig({ ...DEFAULT, axialWallProfileMode: 'preheat-ramp', inletPreheatLengthMm: 0 }),
      err => {
        assert.ok(err instanceof Error);
        assertNoCjk(err.message, 'validateConfig m10 preheat-ramp');
        return /inletPreheatLengthMm/i.test(err.message);
      },
    );

    const auditEn = auditSummary(
      {
        carbonLimitPct: 1,
        carbonImbalancePct: 8.8e-5,
        carbonImbalanceG: 1e-6,
        maxFlowImbalancePct: 0.012,
        solidInventoryDefectG: 1e-12,
        maxAbsEnergyEquationDefectW: 0.1,
        overcoatDepositionPct: 3.1,
        overcoatMassG: 12.4,
      },
      {
        buoyancy: {
          mode: 'variable-density',
          grashofNumber: 1.44e6,
          reynoldsNumber: 12.6,
          richardsonNumber: 8900,
          rayleighNumber: 1.11e6,
          pecletNumber: 9.78,
          stokesBuoyancyNumber: 1.14e5,
          maxBuoyancyVelocityMs: 0.544,
          recirculationFractionPct: 31.1,
          thermalStratificationC: 746.6,
          densityContrastRatio: 4.41,
          outerCouplingIterations: 10,
          converged: false,
        },
        axialWallProfile: {
          mode: 'preheat-ramp',
          inletGasTempC: 100,
          wallTempMinC: 600,
          wallTempMaxC: 1050,
          inletPreheatLengthMm: 150,
          outletCooldownLengthMm: 0,
        },
        overcoat: {
          model: 'external-crust',
          overcoatDepositionPct: 3.1,
          overcoatMassG: 12.4,
          overcoatRemovedG: 0,
          meanThicknessUm: 18.2,
          maxThicknessUm: 95.4,
          bottomThicknessUm: 22.0,
          topThicknessUm: 8.5,
          sideThicknessUm: 31.4,
          sealedExternalAreaFractionPct: 72.5,
          externalAreaCm2: 16356,
          inventoryDefectG: 1e-12,
        },
        overcoatActive: true,
      },
    );
    assertNoCjk(auditEn, 'auditSummary M10 EN');
    assert.ok(auditEn.includes('Gr=1.44e+6') && auditEn.includes('31.1%') && auditEn.includes('18.20 / 95.40 µm'));

    const blindEn = blindValidationResultsHtml({
      protocol: 'Phase-M10-Blind',
      split: 'blind',
      scored: false,
      scorecard: null,
      frozenParameters: true,
      zeroFitting: true,
      gridResolution: 'standard',
      elapsedSec: 3.0,
      results: {
        'park1994-krict-propane': {
          sourceId: 'park1994-krict-propane',
          split: 'blind',
          presets: [
            { modelPreset: 'm10-methane-creck-pah-wall-overcoat', skipped: true, skipCode: 'PRESET_METHANE_ONLY' },
          ],
        },
        'burgio2014-enea-pilot-methane': {
          sourceId: 'burgio2014-enea-pilot-methane',
          split: 'blind',
          presets: [
            { modelPreset: 'm10-dual-scale-propane-2tier-pah-wall-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
            { modelPreset: 'm10-laminate-propane-2tier-pah-overcoat', skipped: true, skipCode: 'PRESET_PROPANE_ONLY' },
          ],
        },
      },
    });
    assertNoCjk(blindEn, 'blindValidationResultsHtml M10 skips');
    assert.ok(blindEn.includes('Methane-only M10 overcoat preset'));
    assert.ok(blindEn.includes('Propane-only M10 overcoat preset'));
    assert.doesNotMatch(blindEn, /score-cell|\bPass\b|达标/);
  });

  // User-facing Solver & Studies form labels/accordion subheaders must not expose internal M3..M10 dev milestone tags.
  const uiLabelKeys: MessageKey[] = [
    'solver.physicsBlockHint',
    'solver.textureModelLabel',
    'solver.microModelLabel',
    'solver.kineticsModelLabel',
    'solver.wallReactionLabel',
    'solver.thermalBoundaryLabel',
    'solver.substepConservationLabel',
    'solver.molarExpansionLabel',
    'solver.buoyancyModeLabel',
    'solver.axialWallProfileLabel',
    'solver.overcoatModelLabel',
    'studies.panel.microLabel',
    'studies.panel.kineticsLabel',
    'studies.panel.wallReactionLabel',
    'studies.panel.m4Summary',
    'studies.panel.textureModelLabel',
    'studies.panel.thermalLabel',
    'studies.panel.substepLabel',
    'studies.panel.molarExpansionCheck',
    'studies.panel.m10Summary',
    'studies.panel.buoyancyLabel',
    'studies.panel.overcoatLabel',
  ];
  const milestoneTagRe = /\bM(?:3|4|6|7|8|9|10)(?:-[AB]|-P\d)?\b/;
  for (const key of uiLabelKeys) {
    assert.doesNotMatch(en[key], milestoneTagRe, `EN UI label ${key} should not expose dev milestone tag`);
    assert.doesNotMatch(zhCN[key], milestoneTagRe, `ZH UI label ${key} should not expose dev milestone tag`);
  }

  // Blind validation and study runners must map HTTP 401 to reactive localized key main.authRequiredErr.
  const studiesSrc = readFileSync(resolve(process.cwd(), 'src/ui/studies.ts'), 'utf8');
  assert.ok(
    studiesSrc.includes("err instanceof ApiError && err.status === 401") && studiesSrc.includes("this.blindStatusKey = 'main.authRequiredErr'"),
    'studies.ts must map 401 ApiError to reactive main.authRequiredErr key',
  );
});

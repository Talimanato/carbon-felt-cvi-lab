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
  FIBER_ORIENTATION_LABELS,
  INLET_AREA_BASIS_LABELS,
  INLET_VELOCITY_TEMP_BASIS_LABELS,
  KINETICS_MODEL_LABELS,
  MICROSTRUCTURE_MODEL_LABELS,
  SUBSTEP_CONSERVATION_MODE_LABELS,
  TEXTURE_DENSITY_MODEL_LABELS,
  THERMAL_BOUNDARY_MODE_LABELS,
  auditSummary,
  blindCatalogSummary,
  boundaryAuditSummary,
  fiberOrientationOptions,
  kineticsModelOptions,
  liBoundaries,
  microstructureModelOptions,
  siteModelOptions,
  speciesConvergenceStepTable,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  validationTable,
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
  layerTable,
  profileChart,
  sensorTable,
  sweepPanel,
} from '../src/ui/results.ts';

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
  } finally {
    setLocale('en');
    hooks.deregister();
  }
});

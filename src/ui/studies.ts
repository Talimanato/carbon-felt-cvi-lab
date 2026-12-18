import type { ArrangementObject } from '../arrangement';
import { meshStudyTable, type MeshStudy } from './mesh-study.ts';
import {
  PROPANE_KINETICS_MODELS,
  isExtendedTpKinetics,
  temperatureBoundsForKinetics,
  type BlindCatalogResponse,
  type BlindPresetMetadata,
  type BlindValidationRunResponse,
  type BuoyancyMode,
  type FiberOrientation,
  type KineticsModel,
  type MicrostructureModel,
  type OvercoatModel,
  type Simulation,
  type SiteSaturation,
  type SpeciesConvergenceMode,
  type SpeciesConvergenceSummary,
  type SubstepConservationMode,
  type TextureDensityModel,
  type ThermalBoundaryMode,
  type WallReactionMode,
} from '../model';
import {
  ApiError,
  calculateBackgroundStudy,
  fetchBlindCatalog,
  requestStudy,
  runBlindValidation,
} from '../simulation-client';
import { downloadJson, escapeHtml } from './dom';
import { ProductionPanels } from './production-panels';
import { runHistory } from './run-history';
import { getLocale, t, type MessageKey } from '../i18n.ts';
import {
  auditSummary,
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
  formatBoundaryWarnings,
  isM6KineticsModel,
  isM7KineticsModel,
  isM7MicrostructureModel,
  isM8KineticsModel,
  isM8MicrostructureModel,
  isM9KineticsModel,
  isPresetMethaneCompatible,
  isPresetPropaneCompatible,
  isSpeciesConvergenceFailed,
  isSpeciesStepFailed,
  kineticsModelOptions,
  liBoundaries,
  microstructureModelOptions,
  normalizeBlindCatalogResponse,
  overcoatModelOptions,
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
  speciesRelaxationOnModeSwitch,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  validationTable,
  wallReactionModeOptions,
  type BlindCatalogDataset,
  type Matrix,
} from './acceptance.ts';

type Quantiles = { p2_5: number; p50: number; p97_5: number };
type Uncertainty = {
  finalDensity?: Quantiles;
  finalMassGainG?: Quantiles;
  finalLayerDensities?: Quantiles[];
  maxCarbonImbalancePct?: number | null;
  sampleCount: number;
  failedSamples: number[];
  band: Array<{ time: number; p5: number; p50: number; p95: number }>;
  sensitivity: Array<{ parameter: string; spearman: number | null }>;
};

const inputs = [
  { name: 'kineticScale', labelKey: 'studies.input.kineticScale', min: 0.02, max: 50 },
  { name: 'hydrogenInhibitionScale', labelKey: 'studies.input.hydrogenInhibitionScale', min: 0.1, max: 10 },
  { name: 'pyrocarbonDensity', labelKey: 'studies.input.pyrocarbonDensity', min: 1.4, max: 2.25 },
  { name: 'fiberRadiusUm', labelKey: 'studies.input.fiberRadiusUm', min: 2, max: 15 },
  { name: 'initialDensity', labelKey: 'studies.input.initialDensity', min: 0.1, max: 0.6 },
  { name: 'temperature', labelKey: 'studies.input.temperature', min: 800, max: 1300 },
  { name: 'diffusivityAxial', labelKey: 'studies.input.diffusivityAxial', min: 0.05, max: 3 },
  { name: 'surfaceActivationScale', labelKey: 'studies.input.surfaceActivationScale', min: 0.5, max: 1.5 },
  { name: 'poreDiameterLogStd', labelKey: 'studies.input.poreDiameterLogStd', min: 0, max: 1.5 },
] as const;

type TimeStudy = {
  changeLimitPct: number;
  runs: Array<{ macroSteps: number; meanDensity: number; massGainG: number;
    audit: {
      maxFlowImbalancePct: number;
      carbonImbalancePct: number | null;
      maxAbsEnergyEquationDefectW: number | null;
      speciesConvergence?: SpeciesConvergenceSummary | null;
    } }>;
  metrics: Record<string, { status?: string; lastChangePct: number | null }>;
};

function timeTable(study: TimeStudy): string {
  const speciesFailed = Object.values(study.metrics).some(m => m.status === 'species-convergence-failed')
    || study.runs.some(r => isSpeciesConvergenceFailed(r.audit.speciesConvergence));
  const metricNames = [t('studies.time.metricDensity'), t('studies.time.metricGain'), t('studies.time.metricCrust')];
  const changes = ['meanDensity', 'massGainG', 'crustingRatio'].map((key, i) => {
    const value = study.metrics[key].lastChangePct;
    const failed = speciesFailed || (value != null && value > study.changeLimitPct);
    const cellText = value == null
      ? t('studies.time.cannotCompare')
      : `${value.toPrecision(3)}%${failed ? (speciesFailed ? t('studies.time.speciesUnconv') : t('studies.time.exceeded')) : ''}`;
    return `<dt>${escapeHtml(metricNames[i])}</dt><dd class="${failed ? 'audit-warn' : ''}">${escapeHtml(cellText)}</dd>`;
  }).join('');
  return `${speciesFailed ? `<p class="audit-warn">${escapeHtml(t('studies.time.speciesBanner'))}</p>` : ''}
    <div class="table-wrap"><table><thead><tr><th>${escapeHtml(t('studies.time.colSteps'))}</th><th>${escapeHtml(t('studies.time.colDensity'))}</th><th>${escapeHtml(t('studies.time.colGain'))}</th><th>${escapeHtml(t('studies.time.colFlow'))}</th><th>${escapeHtml(t('studies.time.colCarbon'))}</th><th>${escapeHtml(t('studies.time.colEnergy'))}</th></tr></thead>
    <tbody>${study.runs.map(r => `<tr><th>${r.macroSteps}</th><td>${r.meanDensity.toFixed(5)}</td><td>${r.massGainG.toFixed(3)}</td>
      <td>${r.audit.maxFlowImbalancePct.toPrecision(3)}</td><td>${r.audit.carbonImbalancePct?.toFixed(2) ?? '—'}</td>
      <td>${escapeHtml(r.audit.maxAbsEnergyEquationDefectW == null ? t('acceptance.audit.isothermalDash') : r.audit.maxAbsEnergyEquationDefectW.toPrecision(3))}</td></tr>`).join('')}</tbody></table></div>
    <p>${escapeHtml(t('studies.time.deltaTarget', { limit: study.changeLimitPct }))}</p><dl class="audit-values">${changes}</dl>
    <p>${escapeHtml(t('studies.time.caveat'))}</p>`;
}

function uncertaintyChart(study: Uncertainty): string {
  if (study.failedSamples.length) {
    return `<p role="status">${escapeHtml(t('studies.unc.failedSamples', { samples: study.failedSamples.join(t('studies.unc.sampleSep')) }))}</p>`;
  }
  const { band } = study;
  const min = Math.min(...band.map(point => point.p5));
  const max = Math.max(...band.map(point => point.p95));
  const last = band.at(-1)!;
  const row = (label: string, q?: Quantiles) => q ? `<tr><th>${escapeHtml(label)}</th><td>${q.p2_5.toFixed(4)}</td><td>${q.p50.toFixed(4)}</td><td>${q.p97_5.toFixed(4)}</td></tr>` : '';
  const path = (percentile: 'p5' | 'p50' | 'p95', reverse = false) =>
    (reverse ? [...band].reverse() : band)
      .map(point => `${(30 + 257 * point.time / (last.time || 1)).toFixed(2)},${(104 - 89 * (point[percentile] - min) / Math.max(1e-8, max - min)).toFixed(2)}`).join(' ');
  return `<figure class="study-figure">
    <figcaption>${escapeHtml(t('studies.unc.figCaption', { count: study.sampleCount }))}</figcaption>
    <svg viewBox="0 0 298 128" class="trend-chart" role="img" aria-label="${escapeHtml(t('studies.unc.figAria'))}">
      <line x1="30" y1="104" x2="287" y2="104" class="chart-grid" />
      <polygon points="${path('p5')} ${path('p95', true)}" fill="currentColor" opacity=".22" />
      <polyline points="${path('p50')}" class="line-b" />
      <text x="28" y="20" text-anchor="end">${max.toFixed(3)}</text><text x="28" y="105" text-anchor="end">${min.toFixed(3)}</text>
      <text x="30" y="120">0 h</text><text x="290" y="120" text-anchor="end">${last.time} h</text>
    </svg>
  </figure>
  <p>${escapeHtml(t('studies.unc.finalBand', { p5: last.p5.toFixed(4), p95: last.p95.toFixed(4) }))}</p>
  <p>${escapeHtml(t('studies.unc.maxCarbon', { pct: study.maxCarbonImbalancePct?.toFixed(2) ?? '—' }))}</p>
  <table><thead><tr><th>${escapeHtml(t('studies.unc.colFinal'))}</th><th>P2.5</th><th>P50</th><th>P97.5</th></tr></thead><tbody>
    ${row(t('studies.unc.rowDensity'), study.finalDensity)}${row(t('studies.unc.rowGain'), study.finalMassGainG)}
    ${study.finalLayerDensities?.map((q, i) => row(t('studies.unc.rowLayer', { n: i + 1 }), q)).join('') ?? ''}</tbody></table>
  <table><caption>${escapeHtml(t('studies.unc.sensCaption'))}</caption>
  <thead><tr><th>${escapeHtml(t('studies.unc.colParam'))}</th><th>${escapeHtml(t('studies.unc.colCorr'))}</th></tr></thead>
  <tbody>${study.sensitivity.map(sRow => {
    const match = inputs.find(p => p.name === sRow.parameter);
    return `<tr><th scope="row">${escapeHtml(match ? t(match.labelKey) : sRow.parameter)}</th><td>${sRow.spearman?.toFixed(3) ?? '—'}</td></tr>`;
  }).join('')}</tbody></table>`;
}

const EQUATION_KEYS: Record<string, MessageKey> = {
  byproductCarbon: 'studies.eq.byproductCarbon',
  momentumR: 'studies.eq.momentumR',
  momentumX: 'studies.eq.momentumX',
  momentumY: 'studies.eq.momentumY',
  momentumZ: 'studies.eq.momentumZ',
  continuity: 'studies.eq.continuity',
  pressureCorrection: 'studies.eq.pressureCorrection',
  energy: 'studies.eq.energy',
  radiation: 'studies.eq.radiation',
  precursor: 'studies.eq.precursor',
  methane: 'studies.eq.methane',
  ethylene: 'studies.eq.ethylene',
  acetylene: 'studies.eq.acetylene',
  pah: 'studies.eq.pah',
  lightPah: 'studies.eq.lightPah',
  heavyPah: 'studies.eq.heavyPah',
  soot: 'studies.eq.soot',
  hydrogen: 'studies.eq.hydrogen',
};

function equationLabel(key: string): string {
  const msgKey = EQUATION_KEYS[key];
  return msgKey ? t(msgKey) : key;
}

function diagnosticCurves(sim: Simulation | null): string {
  const hasResiduals = Boolean(sim?.diagnostics?.residualHistory?.length);
  const speciesSteps = sim?.diagnostics?.speciesConvergence ?? [];
  const boundaryAudit = sim?.diagnostics?.boundaryAudit ?? null;
  if (!hasResiduals && !speciesSteps.length && !boundaryAudit) return '';
  const hasSpeciesFailure = speciesSteps.some(isSpeciesStepFailed);
  const hasBoundaryWarnings = formatBoundaryWarnings(boundaryAudit).length > 0;
  const carbonRows = sim?.diagnostics?.carbonBalance ?? [];
  const hasInstCarbon = carbonRows.some(row => row.instantaneousImbalancePct != null);
  const hasOvercoatCarbon = carbonRows.some(row => row.overcoatG != null && Number.isFinite(row.overcoatG));
  const hasSootCarbon = carbonRows.some(row => (row.sootAerosolG ?? 0) > 0);
  const hasWallCarbon = carbonRows.some(row => (row.wallDepositedG ?? 0) > 0);
  const hasCh4Pct = carbonRows.some(row => (row.outletCh4MolPct ?? 0) > 0);
  const hasLightPahPpm = carbonRows.some(row => (row.outletLightPahPpm ?? 0) > 0);
  const hasPahPpm = carbonRows.some(row => (row.outletPahPpm ?? 0) > 0);
  return `<details${hasSpeciesFailure || hasBoundaryWarnings ? ' open' : ''}><summary>${escapeHtml(t('studies.diag.summary'))}</summary>
    ${boundaryAuditSummary(boundaryAudit)}
    <p class="field-hint">${escapeHtml(t('studies.diag.hintBase'))}${escapeHtml(sim!.config.couplingMode === 'two-scale'
      ? t('studies.diag.hintTwoScale')
      : t('studies.diag.hintCoupled'))}</p>
    ${(sim!.diagnostics?.numericalAudit?.byproductFormedG ?? 0) > 0 ? `<p>${escapeHtml(t('studies.diag.byproduct', {
      formed: sim!.diagnostics?.numericalAudit?.byproductFormedG?.toPrecision(5) ?? '0',
      outlet: sim!.diagnostics?.numericalAudit?.byproductOutletG?.toPrecision(5) ?? '0',
    }))}</p>` : ''}
    ${speciesConvergenceStepTable(speciesSteps)}
    ${hasResiduals ? `<div class="study-actions"><label>${escapeHtml(t('studies.diag.coupledStep'))} <select id="residual-step">
      ${sim!.diagnostics!.residualHistory!.map((step, i, arr) => `<option value="${i}" ${i === arr.length - 1 ? 'selected' : ''}>${i} · ${step.timeHours.toFixed(2)} h</option>`).join('')}
    </select></label><label>${escapeHtml(t('studies.diag.equation'))} <select id="residual-equation"></select></label></div>
    <div id="residual-plot"></div>` : ''}
    ${carbonRows.length ? `<figure class="study-figure" id="carbon-plot"></figure>
    <div class="table-wrap" tabindex="0" aria-label="${escapeHtml(t('studies.diag.carbonTableAria'))}"><table><thead><tr><th>${escapeHtml(t('studies.diag.colTime'))}</th><th>${escapeHtml(t('studies.diag.colInlet'))}</th><th>${escapeHtml(t('studies.diag.colOutlet'))}</th><th>${escapeHtml(t('studies.diag.colDep'))}</th>${hasOvercoatCarbon ? `<th>${escapeHtml(t('studies.diag.colOvercoat'))}</th>` : ''}${hasWallCarbon ? `<th>${escapeHtml(t('studies.diag.colWall'))}</th>` : ''}${hasSootCarbon ? `<th>${escapeHtml(t('studies.diag.colSoot'))}</th>` : ''}${hasCh4Pct ? `<th>${escapeHtml(t('studies.diag.colCh4Pct'))}</th>` : ''}${hasLightPahPpm ? `<th>${escapeHtml(t('studies.diag.colLightPahPpm'))}</th>` : ''}${hasPahPpm ? `<th>${escapeHtml(t('studies.diag.colPahPpm'))}</th>` : ''}<th>${escapeHtml(t('studies.diag.colRemoved'))}</th><th>${escapeHtml(t('studies.diag.colImbal'))}</th>${hasInstCarbon ? `<th>${escapeHtml(t('studies.diag.colInst'))}</th>` : ''}</tr></thead>
    <tbody>${carbonRows.map(row => `<tr>${[row.timeHours, row.inletG, row.outletG, row.depositedG].map(value => `<td>${value.toPrecision(4)}</td>`).join('')}${hasOvercoatCarbon ? `<td>${(row.overcoatG ?? 0).toPrecision(4)}</td>` : ''}${hasWallCarbon ? `<td>${(row.wallDepositedG ?? 0).toPrecision(4)}</td>` : ''}${hasSootCarbon ? `<td>${(row.sootAerosolG ?? 0).toPrecision(4)}</td>` : ''}${hasCh4Pct ? `<td>${(row.outletCh4MolPct ?? 0).toFixed(2)}</td>` : ''}${hasLightPahPpm ? `<td>${(row.outletLightPahPpm ?? 0).toFixed(2)}</td>` : ''}${hasPahPpm ? `<td>${(row.outletPahPpm ?? 0).toFixed(2)}</td>` : ''}${[row.removedG ?? 0, row.imbalanceG].map(value => `<td>${value.toPrecision(4)}</td>`).join('')}${hasInstCarbon ? `<td>${row.instantaneousImbalancePct == null ? '—' : row.instantaneousImbalancePct.toPrecision(3)}</td>` : ''}</tr>`).join('')}</tbody></table></div>` : ''}
    ${sim!.diagnostics?.stageOperations?.map(row => `<p>${row.timeHours.toFixed(2)} h · ${escapeHtml(row.flipped ? t('studies.diag.opFlipped') : '')}${escapeHtml(row.stripDepthMm
      ? t('studies.diag.opStrip', { depth: row.stripDepthMm, removed: row.removedG.toPrecision(4) })
      : t('studies.diag.opContinue'))}</p>`).join('') ?? ''}
  </details>`;
}

export function scalarPlot(points: [number, number][], xLabel: string, yLabel: string, log = false): string {
  if (!points.length) return `<p class="field-hint">${escapeHtml(t('studies.plot.empty'))}</p>`;
  const xMax = Math.max(1e-12, ...points.map(([x]) => x));
  const yMin = Math.min(...points.map(([, y]) => y));
  const yMax = Math.max(...points.map(([, y]) => y));
  const project = (x: number, y: number) => [54 + 230 * x / xMax, 97 - 76 * (y - yMin) / (yMax - yMin || 1)];
  const fmt = (n: number) => log ? (10 ** n).toExponential(1) : n.toPrecision(3);
  return `<svg viewBox="0 0 300 130" class="trend-chart" role="img" aria-label="${escapeHtml(yLabel)}">
    <text x="55" y="12">${escapeHtml(yLabel)}</text><line x1="54" y1="97" x2="285" y2="97" class="chart-grid" />
    <text x="50" y="25" text-anchor="end">${fmt(yMax)}</text><text x="50" y="100" text-anchor="end">${fmt(yMin)}</text>
    <text x="284" y="120" text-anchor="end">${xMax.toPrecision(3)} ${escapeHtml(xLabel)}</text>
    <polyline points="${points.map(([x, y]) => project(x, y).join(',')).join(' ')}" class="line-b" />
    ${points.map(([x, y]) => { const [cx, cy] = project(x, y); return `<circle cx="${cx}" cy="${cy}" r="2" class="chart-point"><title>${x.toPrecision(3)} ${escapeHtml(xLabel)} · ${fmt(y)}</title></circle>`; }).join('')}
  </svg>`;
}

function bindDiagnosticCurves(host: HTMLElement, sim: Simulation | null): void {
  const carbon = host.querySelector<HTMLElement>('#carbon-plot');
  const balances = sim?.diagnostics?.carbonBalance ?? [];
  if (carbon && balances.length) carbon.innerHTML = scalarPlot(balances.map(row => [row.timeHours, row.imbalanceG]), 'h', t('studies.diag.carbonPlotTitle'));
  const step = host.querySelector<HTMLSelectElement>('#residual-step');
  const equation = host.querySelector<HTMLSelectElement>('#residual-equation');
  const plot = host.querySelector<HTMLElement>('#residual-plot');
  const history = sim?.diagnostics?.residualHistory;
  if (!step || !equation || !plot || !sim || !history?.length) return;
  const rows = () => {
    const selected = history[Number(step.value)];
    return { flow: selected.flow, thermal: selected.thermal, species: selected.species };
  };
  const updatePlot = () => {
    const [group, key] = equation.value.split('/') as ['flow' | 'thermal' | 'species', string];
    const points: [number, number][] = rows()[group].flatMap((row, i) => row[key] == null ? [] : [[i + 1, Math.log10(Math.max(row[key], 1e-16))]]);
    plot.innerHTML = scalarPlot(points, t('studies.diag.residualX'), t('studies.diag.residualY'), true);
  };
  const updateOptions = () => {
    const previous = equation.value;
    equation.replaceChildren(...Object.entries(rows()).flatMap(([group, runs]) =>
      [...new Set(runs.flatMap(Object.keys))].map(key => new Option(equationLabel(key), group + '/' + key)),
    ));
    if ([...equation.options].some(option => option.value === previous)) equation.value = previous;
    updatePlot();
  };
  step.addEventListener('change', updateOptions);
  equation.addEventListener('change', updatePlot);
  updateOptions();
}

export class StudiesPanel {
  private boundResult: Simulation | null = null;
  private controller?: AbortController;
  private catalog?: Matrix;
  private validation?: Matrix;
  private validationGrid?: string;
  private validationSites: SiteSaturation = false;
  private validationMicrostructure: MicrostructureModel = 'legacy';
  private validationKinetics: KineticsModel = 'legacy';
  private validationWallReaction: WallReactionMode = 'off';
  private validationFiberOrientation: FiberOrientation = 'isotropic';
  private validationThermalBoundary: ThermalBoundaryMode = 'legacy';
  private validationSubstepConservation: SubstepConservationMode = 'legacy-frozen';
  private validationTextureModel: TextureDensityModel = 'legacy';
  private validationMolarExpansion = false;
  private validationBuoyancyMode: BuoyancyMode = 'legacy';
  private validationOvercoatModel: OvercoatModel = 'off';
  private validationSpeciesMode: SpeciesConvergenceMode = 'fixed';
  private validationSpeciesRtol = 1e-3;
  private validationSpeciesMaxIter = 40;
  private validationSpeciesRelaxation = 1;
  private validationRunning = false;
  private blindCatalog?: BlindCatalogDataset[];
  private blindCatalogMeta?: BlindCatalogResponse;
  private blindPresets: BlindPresetMetadata[] = [];
  private blindCatalogState: 'idle' | 'loading' | 'loaded' | 'offline' = 'idle';
  private blindSelectedDatasets = new Set<string>();
  private blindSelectedPresets = new Set<string>();
  private blindSelectionInitialized = false;
  private blindGrid: 'fast' | 'standard' = 'fast';
  private blindRunning = false;
  private blindController?: AbortController;
  private blindResult?: BlindValidationRunResponse;
  private blindStatusKey?: MessageKey;
  private blindStatusParams?: Record<string, string | number>;
  private blindRawStatus = '';
  private localeRefreshGen = 0;
  private uncertainty?: Uncertainty;
  private timeStudy?: TimeStudy;
  private messageKey?: MessageKey;
  private messageParams?: Record<string, string | number>;
  private rawMessage = '';
  readonly production = new ProductionPanels();
  mesh?: MeshStudy;
  meshFor(sim: Simulation): MeshStudy | undefined {
    return this.boundResult === sim ? this.mesh : undefined;
  }

  private currentMessage(allowed: boolean): string {
    if (this.messageKey) return t(this.messageKey, this.messageParams);
    if (this.rawMessage) return this.rawMessage;
    return allowed ? '' : t('studies.panel.needOnline');
  }

  private currentBlindStatus(): string {
    if (this.blindStatusKey) {
      const params = this.blindStatusParams ? { ...this.blindStatusParams } : undefined;
      if (params && (params.grid === 'fast' || params.grid === 'standard')) {
        params.grid = params.grid === 'standard' ? t('studies.panel.gridStandard') : t('studies.panel.gridFast');
      }
      return t(this.blindStatusKey, params);
    }
    return this.blindRawStatus;
  }

  private isOfflineFile(): boolean {
    return typeof window !== 'undefined' && window.location.protocol === 'file:';
  }

  private computeBlindSelectionState() {
    const datasets = this.blindCatalog ?? [];
    const presets = this.blindPresets;
    const selectedDatasets = datasets.filter(ds => this.blindSelectedDatasets.has(ds.sourceId));
    const hasMethane = selectedDatasets.some(ds => datasetPrecursorGas(ds) === 'methane');
    const hasPropane = selectedDatasets.some(ds => datasetPrecursorGas(ds) === 'propane');
    const onlyPropaneSelected = hasPropane && !hasMethane;
    const onlyMethaneSelected = hasMethane && !hasPropane;
    const mixedGasSelected = hasPropane && hasMethane;
    const hasPropaneOnlyPreset = presets.some(p => !isPresetMethaneCompatible(p) && isPresetPropaneCompatible(p));
    const hasMethaneOnlyPreset = presets.some(p => !isPresetPropaneCompatible(p) && isPresetMethaneCompatible(p));
    const effectiveSelectedPresets = presets.filter(
      p => this.blindSelectedPresets.has(p.id)
        && (!onlyPropaneSelected || isPresetPropaneCompatible(p))
        && (!onlyMethaneSelected || isPresetMethaneCompatible(p)),
    );
    const offline = this.isOfflineFile() || this.blindCatalogState === 'offline';
    const canRun = !this.blindRunning
      && !offline
      && this.blindCatalogState === 'loaded'
      && selectedDatasets.length > 0
      && effectiveSelectedPresets.length > 0;
    return {
      datasets,
      presets,
      selectedDatasets,
      onlyPropaneSelected,
      onlyMethaneSelected,
      mixedGasSelected,
      hasPropaneOnlyPreset,
      hasMethaneOnlyPreset,
      effectiveSelectedPresets,
      offline,
      canRun,
    };
  }

  private renderBlindSectionInner(): string {
    const state = this.computeBlindSelectionState();
    const datasetListHtml = state.datasets.length
      ? `<div class="blind-group">
          <div class="blind-group-head">
            <span>${escapeHtml(t('acceptance.blind.datasetsHeading'))}</span>
            <span class="blind-group-actions">
              <button type="button" class="text-button" id="blind-select-all" ${this.blindRunning ? 'disabled' : ''}>${escapeHtml(t('acceptance.blind.selectAll'))}</button>
              <button type="button" class="text-button" id="blind-clear-all" ${this.blindRunning ? 'disabled' : ''}>${escapeHtml(t('acceptance.blind.clearAll'))}</button>
            </span>
          </div>
          <div id="blind-dataset-list" class="blind-check-grid">${state.datasets.map(ds => {
            const checked = this.blindSelectedDatasets.has(ds.sourceId);
            const gas = datasetPrecursorGas(ds);
            const gasLabel = gas === 'propane' ? 'C₃H₈' : 'CH₄';
            const caseCount = typeof ds.caseCount === 'number'
              ? ds.caseCount
              : Array.isArray(ds.cases)
                ? ds.cases.length
                : null;
            const hasBoundary = datasetHasDomainBoundary(ds);
            const sameLab = datasetIsSameLabExtension(ds);
            const pilotLarge = datasetIsPilotLargeTube(ds);
            return `<label class="blind-check-item">
              <input type="checkbox" name="blind-dataset" value="${escapeHtml(ds.sourceId)}" ${checked ? 'checked' : ''} ${this.blindRunning ? 'disabled' : ''}>
              <span class="blind-check-label">
                <strong>${escapeHtml(ds.sourceId)}</strong>
                <span class="blind-gas-pill blind-gas-${gas}">${gasLabel}</span>
                ${caseCount != null ? `<span class="blind-meta-pill">${escapeHtml(t('acceptance.blind.casePill', { count: caseCount }))}</span>` : ''}
                ${typeof ds.spatialReadingCount === 'number' && ds.spatialReadingCount > 0 ? `<span class="blind-meta-pill">${escapeHtml(t('acceptance.blind.spatialPill', { count: ds.spatialReadingCount }))}</span>` : ''}
                ${pilotLarge ? `<span class="blind-meta-pill blind-pilot-pill">${escapeHtml(t('acceptance.blind.pilotLargeTubePill'))}</span>` : ''}
                ${sameLab ? `<span class="blind-meta-pill blind-lineage-pill">${escapeHtml(t('acceptance.blind.sameLabExtensionPill'))}</span>` : ''}
                ${hasBoundary ? `<span class="blind-meta-pill blind-boundary-pill">${escapeHtml(t('acceptance.blind.domainBoundaryPill'))}</span>` : ''}
              </span>
            </label>`;
          }).join('')}</div>
        </div>`
      : '';

    const presetListHtml = state.presets.length
      ? `<div class="blind-group">
          <div class="blind-group-head"><span>${escapeHtml(t('acceptance.blind.presetsHeading'))}</span></div>
          <div id="blind-preset-list" class="blind-check-grid">${state.presets.map(preset => {
            const propaneCompat = isPresetPropaneCompatible(preset);
            const methaneCompat = isPresetMethaneCompatible(preset);
            const ch4Only = !propaneCompat && methaneCompat;
            const c3h8Only = !methaneCompat && propaneCompat;
            const disabledForGas = (state.onlyPropaneSelected && !propaneCompat)
              || (state.onlyMethaneSelected && !methaneCompat);
            const checked = !disabledForGas && this.blindSelectedPresets.has(preset.id);
            const titleAttr = ch4Only
              ? ` title="${escapeHtml(t('acceptance.blind.ch4OnlyTooltip'))}"`
              : c3h8Only
                ? ` title="${escapeHtml(t('acceptance.blind.c3h8OnlyTooltip'))}"`
                : '';
            const gasPill = ch4Only
              ? `<span class="blind-gas-pill blind-gas-ch4-only">${escapeHtml(t('acceptance.blind.ch4OnlyPill'))}</span>`
              : c3h8Only
                ? `<span class="blind-gas-pill blind-gas-c3h8-only">${escapeHtml(t('acceptance.blind.c3h8OnlyPill'))}</span>`
                : '';
            return `<label class="blind-check-item${disabledForGas ? ' is-disabled' : ''}"${titleAttr}>
              <input type="checkbox" name="blind-preset" value="${escapeHtml(preset.id)}" ${checked ? 'checked' : ''} ${this.blindRunning || disabledForGas ? 'disabled' : ''}>
              <span class="blind-check-label">
                <span>${escapeHtml(blindPresetLabel(preset))}</span>
                ${gasPill}
              </span>
            </label>`;
          }).join('')}</div>
        </div>`
      : '';

    const propaneHintHtml = state.onlyPropaneSelected && state.hasMethaneOnlyPreset
      ? `<p id="blind-propane-hint" class="field-hint">${escapeHtml(t('acceptance.blind.propaneOnlyHint'))}</p>`
      : state.onlyMethaneSelected && state.hasPropaneOnlyPreset
        ? `<p id="blind-propane-hint" class="field-hint">${escapeHtml(t('acceptance.blind.methaneOnlyHint'))}</p>`
        : state.mixedGasSelected && (state.hasMethaneOnlyPreset || state.hasPropaneOnlyPreset)
          ? `<p id="blind-propane-hint" class="field-hint">${escapeHtml(t('acceptance.blind.mixedGasHint'))}</p>`
          : '';

    const statusText = this.currentBlindStatus();

    return `<h3>${escapeHtml(t('acceptance.blind.title'))}</h3>
      <div class="blind-governance-banner" role="note">${escapeHtml(t('acceptance.blind.governanceBanner'))}</div>
      ${blindGapLedgerHtml(this.blindCatalogMeta?.gapLedger)}
      <p class="field-hint">${escapeHtml(this.blindCatalogMeta?.note || t('acceptance.blind.hint'))}</p>
      <div id="blind-runner-controls" class="blind-runner-controls">
        ${state.offline ? `<p class="audit-warn blind-offline-banner">${escapeHtml(t('acceptance.blind.offlineRunner'))}</p>` : ''}
        ${datasetListHtml}
        ${presetListHtml}
        ${propaneHintHtml}
        <label class="toolbar-select">${escapeHtml(t('acceptance.blind.gridLabel'))}
          <select id="blind-grid" ${this.blindRunning || state.offline ? 'disabled' : ''}>
            <option value="fast" ${this.blindGrid === 'fast' ? 'selected' : ''}>${escapeHtml(t('acceptance.blind.gridFastOpt'))}</option>
            <option value="standard" ${this.blindGrid === 'standard' ? 'selected' : ''}>${escapeHtml(t('acceptance.blind.gridStandardOpt'))}</option>
          </select>
        </label>
        <p class="field-hint">${escapeHtml(t('acceptance.blind.gridHint'))}</p>
        <div class="study-actions">
          <button type="button" class="button" id="blind-run" ${state.canRun ? '' : 'disabled'}>${escapeHtml(this.blindRunning ? t('acceptance.blind.runningBtn') : t('acceptance.blind.runBtn'))}</button>
          <button type="button" class="button cancel-action" id="blind-cancel" ${this.blindRunning ? '' : 'hidden'}>${escapeHtml(t('acceptance.blind.abortBtn'))}</button>
          <button type="button" class="text-button" id="blind-export" ${this.blindResult ? '' : 'hidden'}>${escapeHtml(t('acceptance.blind.exportBtn'))}</button>
          <button type="button" class="text-button" id="blind-catalog-load" ${this.blindCatalogState === 'loading' || this.blindRunning ? 'disabled' : ''}>${escapeHtml(t(this.blindCatalogState === 'loaded' ? 'acceptance.blind.refreshBtn' : 'acceptance.blind.loadBtn'))}</button>
        </div>
        <p id="blind-status" class="field-hint" role="status">${escapeHtml(statusText)}</p>
      </div>
      <div id="blind-results-output">${blindValidationResultsHtml(this.blindResult, this.blindCatalog)}</div>
      <div id="blind-catalog-output">${blindCatalogSummary(this.blindCatalog, this.blindCatalogState)}</div>`;
  }

  private syncBlindSectionDom(host: HTMLElement | null): void {
    const section = (host?.isConnected ? host.querySelector<HTMLElement>('#blind-catalog-section') : null)
      ?? (typeof document !== 'undefined' ? document.querySelector<HTMLElement>('#blind-catalog-section') : null);
    if (!section) return;
    const openStates = [...section.querySelectorAll<HTMLDetailsElement>('details')].map(d => d.open);
    section.innerHTML = this.renderBlindSectionInner();
    const nextDetails = [...section.querySelectorAll<HTMLDetailsElement>('details')];
    if (openStates.length === nextDetails.length) {
      openStates.forEach((isOpen, idx) => { nextDetails[idx].open = isOpen; });
    }
    this.bindBlindSection(section);
  }

  private bindBlindSection(section: HTMLElement): void {
    section.querySelector<HTMLButtonElement>('#blind-select-all')?.addEventListener('click', () => {
      if (this.blindRunning) return;
      for (const ds of this.blindCatalog ?? []) this.blindSelectedDatasets.add(ds.sourceId);
      if (this.blindSelectedPresets.size === 0) {
        for (const p of this.blindPresets) this.blindSelectedPresets.add(p.id);
      }
      this.syncBlindSectionDom(section.parentElement);
    });
    section.querySelector<HTMLButtonElement>('#blind-clear-all')?.addEventListener('click', () => {
      if (this.blindRunning) return;
      this.blindSelectedDatasets.clear();
      this.syncBlindSectionDom(section.parentElement);
    });
    section.querySelectorAll<HTMLInputElement>('input[name="blind-dataset"]').forEach(cb => {
      cb.addEventListener('change', () => {
        if (cb.checked) this.blindSelectedDatasets.add(cb.value);
        else this.blindSelectedDatasets.delete(cb.value);
        this.syncBlindSectionDom(section.parentElement);
      });
    });
    section.querySelectorAll<HTMLInputElement>('input[name="blind-preset"]').forEach(cb => {
      cb.addEventListener('change', () => {
        if (cb.checked) this.blindSelectedPresets.add(cb.value);
        else this.blindSelectedPresets.delete(cb.value);
        const runBtn = section.querySelector<HTMLButtonElement>('#blind-run');
        if (runBtn) runBtn.disabled = !this.computeBlindSelectionState().canRun;
      });
    });
    section.querySelector<HTMLSelectElement>('#blind-grid')?.addEventListener('change', event => {
      const val = (event.currentTarget as HTMLSelectElement).value;
      this.blindGrid = val === 'standard' ? 'standard' : 'fast';
    });
    section.querySelector<HTMLButtonElement>('#blind-catalog-load')?.addEventListener('click', () => {
      if (this.blindCatalogState === 'loading' || this.blindRunning) return;
      void (async () => {
        this.blindCatalogState = 'loading';
        this.syncBlindSectionDom(section.parentElement);
        await this.loadBlindCatalog();
        this.syncBlindSectionDom(section.parentElement);
      })();
    });
    section.querySelector<HTMLButtonElement>('#blind-cancel')?.addEventListener('click', () => {
      this.blindController?.abort();
    });
    section.querySelector<HTMLButtonElement>('#blind-export')?.addEventListener('click', () => {
      if (!this.blindResult) return;
      const gridTag = this.blindResult.gridResolution || this.blindGrid;
      downloadJson(`cvi-blind-validation-${gridTag}-${new Date().toISOString().slice(0, 10)}.json`, this.blindResult);
    });
    section.querySelector<HTMLButtonElement>('#blind-run')?.addEventListener('click', () => {
      if (this.blindRunning) return;
      const sel = this.computeBlindSelectionState();
      if (!sel.canRun) {
        this.blindStatusKey = 'acceptance.blind.statusSelectPrompt';
        this.blindStatusParams = undefined;
        this.blindRawStatus = '';
        this.syncBlindSectionDom(section.parentElement);
        return;
      }
      const datasetIds = sel.selectedDatasets.map(d => d.sourceId);
      const modelPresets = sel.effectiveSelectedPresets.map(p => p.id);
      const grid = this.blindGrid;
      const controller = new AbortController();
      this.blindController = controller;
      this.blindRunning = true;
      this.blindStatusKey = 'acceptance.blind.statusRunning';
      this.blindStatusParams = {
        datasets: datasetIds.length,
        presets: modelPresets.length,
        grid,
      };
      this.blindRawStatus = '';
      this.syncBlindSectionDom(section.parentElement);
      void (async () => {
        try {
          const res = await runBlindValidation({ datasetIds, modelPresets, grid }, controller.signal);
          this.blindResult = res;
          this.blindStatusKey = 'acceptance.blind.statusDone';
          this.blindStatusParams = { sec: Number(res.elapsedSec ?? 0).toFixed(2) };
          this.blindRawStatus = '';
        } catch (err) {
          if (controller.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
            this.blindStatusKey = 'acceptance.blind.statusAborted';
            this.blindStatusParams = undefined;
            this.blindRawStatus = '';
          } else if (err instanceof ApiError && err.status === 401) {
            this.blindStatusKey = 'main.authRequiredErr';
            this.blindStatusParams = undefined;
            this.blindRawStatus = '';
          } else {
            this.blindStatusKey = undefined;
            this.blindStatusParams = undefined;
            this.blindRawStatus = err instanceof Error ? err.message : String(err);
          }
        } finally {
          this.blindRunning = false;
          this.blindController = undefined;
          this.syncBlindSectionDom(section.parentElement);
        }
      })();
    });
  }

  async refreshLocaleCatalogs(host: HTMLElement | null): Promise<void> {
    if (this.isOfflineFile()) return;
    const gen = ++this.localeRefreshGen;
    const shouldRefreshBench = Boolean(this.catalog);
    const shouldRefreshBlind = this.blindCatalogState === 'loaded';
    if (!shouldRefreshBench && !shouldRefreshBlind) return;

    const [benchRes, blindRes] = await Promise.allSettled([
      shouldRefreshBench ? requestStudy<Matrix>('/api/validation/benchmarks') : Promise.resolve(undefined),
      shouldRefreshBlind ? fetchBlindCatalog() : Promise.resolve(undefined),
    ]);
    if (gen !== this.localeRefreshGen) return;

    if (benchRes.status === 'fulfilled' && benchRes.value) {
      const fresh = benchRes.value;
      this.catalog = fresh;
      if (this.validation) {
        const freshById = new Map(fresh.quantitativeCases.map(c => [c.id, c]));
        this.validation.quantitativeCases = this.validation.quantitativeCases.map(row => {
          const match = freshById.get(row.id);
          return match ? { ...row, knownGap: match.knownGap } : row;
        });
        if (fresh.li2008Source) {
          this.validation.li2008Source = fresh.li2008Source;
          if (this.validation.li2008Transfer?.source) {
            this.validation.li2008Transfer = {
              ...this.validation.li2008Transfer,
              source: { ...this.validation.li2008Transfer.source, knownGap: fresh.li2008Source.knownGap },
            };
          }
        }
        if (fresh.contextualPapers) {
          this.validation.contextualPapers = fresh.contextualPapers;
        }
      }
      const liveMatrix = (host?.isConnected ? host.querySelector<HTMLElement>('#matrix-output') : null)
        ?? (typeof document !== 'undefined' ? document.querySelector<HTMLElement>('#matrix-output') : null);
      if (liveMatrix && this.catalog) {
        const openStates = [...liveMatrix.querySelectorAll<HTMLDetailsElement>('details')].map(d => d.open);
        liveMatrix.innerHTML = validationTable(this.catalog, this.validation, this.validationGrid);
        const nextDetails = [...liveMatrix.querySelectorAll<HTMLDetailsElement>('details')];
        if (openStates.length === nextDetails.length) {
          openStates.forEach((isOpen, idx) => { nextDetails[idx].open = isOpen; });
        }
      }
    }

    if (blindRes.status === 'fulfilled' && blindRes.value) {
      const normalized = normalizeBlindCatalogResponse(blindRes.value);
      this.blindCatalogMeta = normalized;
      this.blindCatalog = normalized.datasets;
      this.blindPresets = normalized.frozenModelPresets ?? [];
      this.syncBlindSectionDom(host);
    }
  }

  render(host: HTMLElement, sim: Simulation | null, arrangement: ArrangementObject[] | null): void {
    if (this.boundResult !== sim) {
      this.boundResult = sim;
      this.mesh = undefined;
      this.uncertainty = undefined;
      this.timeStudy = undefined;
    }
    const allowed = sim?.engine === 'python-fvm-coupled';
    const eligible = inputs.filter(p =>
      !(p.name === 'temperature' && (sim?.config.schedule.length || sim?.config.zoneTemperatures.length)) &&
      !(p.name === 'poreDiameterLogStd' && sim?.config.couplingMode === 'two-scale'));
    const mesh = sim?.diagnostics?.meshStats;
    const speciesMode = this.validationSpeciesMode;
    const isAdaptive = speciesMode === 'adaptive';
    const speciesRtol = this.validationSpeciesRtol;
    const speciesMaxIter = this.validationSpeciesMaxIter;
    const speciesRelaxation = this.validationSpeciesRelaxation;
    const hasActiveM4 = this.validationThermalBoundary !== 'legacy'
      || this.validationSubstepConservation !== 'legacy-frozen'
      || this.validationTextureModel !== 'legacy'
      || this.validationMolarExpansion;
    const hasActiveM10 = this.validationBuoyancyMode !== 'legacy'
      || this.validationOvercoatModel !== 'off';
    const locale = getLocale();
    const gridChoices: Array<[string, MessageKey]> = [
      ['fast', 'studies.panel.gridFast'],
      ['standard', 'studies.panel.gridStandard'],
      ['fine', 'studies.panel.gridFine'],
    ];
    host.innerHTML = `<div class="study-stack">
      <div class="study-status">
        <p id="study-message" role="status">${escapeHtml(this.currentMessage(allowed))}</p>
        <button type="button" class="button cancel-action" id="study-cancel" ${this.controller ? '' : 'hidden'}>${escapeHtml(t('studies.panel.cancel'))}</button>
      </div>
      ${auditSummary(sim?.diagnostics?.numericalAudit, {
        m6Active: isExtendedTpKinetics(sim?.config.kineticsModel),
        m7PahActive: isM7KineticsModel(sim?.config.kineticsModel),
        m8PropaneActive: isM8KineticsModel(sim?.config.kineticsModel),
        m9Active: isM9KineticsModel(sim?.config.kineticsModel),
        m9PropaneActive: sim?.config.kineticsModel === 'm9-propane-2tier-pah',
        wallActive: sim?.config.wallReactionMode === 'graphite-wall',
        dualScale: sim?.diagnostics?.dualScale,
        buoyancy: sim?.diagnostics?.buoyancy,
        axialWallProfile: sim?.diagnostics?.axialWallProfile,
        overcoat: sim?.diagnostics?.overcoat,
        overcoatActive: sim?.config.overcoatModel === 'external-crust',
      })}
      <section class="benchmark-panel"><h3>${escapeHtml(t('studies.panel.benchTitle'))}</h3>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.sitesLabel'))}
          <select id="matrix-sites" ${this.validationRunning ? 'disabled' : ''}>
            ${siteModelOptions(this.validationSites)}
          </select>
        </label>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.microLabel'))}
          <select id="matrix-microstructure" ${this.validationRunning ? 'disabled' : ''}>
            ${microstructureModelOptions(this.validationMicrostructure)}
          </select>
        </label>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.kineticsLabel'))}
          <select id="matrix-kinetics" ${this.validationRunning ? 'disabled' : ''}>
            ${kineticsModelOptions(PROPANE_KINETICS_MODELS.has(this.validationKinetics) ? 'legacy' : this.validationKinetics, { methaneOnly: true })}
          </select>
        </label>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.wallReactionLabel'))}
          <select id="matrix-wall-reaction" ${this.validationRunning ? 'disabled' : ''}>
            ${wallReactionModeOptions(this.validationWallReaction)}
          </select>
        </label>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.fiberLabel'))}
          <select id="matrix-fiber-orientation" ${this.validationRunning ? 'disabled' : ''}>
            ${fiberOrientationOptions(this.validationFiberOrientation)}
          </select>
        </label>
        <details id="matrix-m4-options" class="matrix-m4-options" ${hasActiveM4 ? 'open' : ''}>
          <summary>${escapeHtml(t('studies.panel.m4Summary'))}</summary>
          <div class="matrix-m4-body">
            <label class="toolbar-select">${escapeHtml(t('studies.panel.textureModelLabel'))}
              <select id="matrix-texture-model" ${this.validationRunning ? 'disabled' : ''}>
                ${textureDensityModelOptions(this.validationTextureModel)}
              </select>
            </label>
            <p class="field-hint">${escapeHtml(t('studies.panel.textureModelHint'))}</p>
            <label class="toolbar-select">${escapeHtml(t('studies.panel.thermalLabel'))}
              <select id="matrix-thermal-boundary" ${this.validationRunning ? 'disabled' : ''}>
                ${thermalBoundaryModeOptions(this.validationThermalBoundary)}
              </select>
            </label>
            <label class="toolbar-select">${escapeHtml(t('studies.panel.substepLabel'))}
              <select id="matrix-substep-conservation" ${this.validationRunning ? 'disabled' : ''}>
                ${substepConservationModeOptions(this.validationSubstepConservation)}
              </select>
            </label>
            <label class="checkbox-inline"><input id="matrix-molar-expansion" type="checkbox" ${this.validationMolarExpansion ? 'checked' : ''} ${this.validationRunning ? 'disabled' : ''}> <span>${escapeHtml(t('studies.panel.molarExpansionCheck'))}</span></label>
          </div>
        </details>
        <details id="matrix-m10-options" class="matrix-m4-options" ${hasActiveM10 ? 'open' : ''}>
          <summary>${escapeHtml(t('studies.panel.m10Summary'))}</summary>
          <div class="matrix-m4-body">
            <label class="toolbar-select">${escapeHtml(t('studies.panel.buoyancyLabel'))}
              <select id="matrix-buoyancy-mode" ${this.validationRunning ? 'disabled' : ''}>
                ${buoyancyModeOptions(this.validationBuoyancyMode)}
              </select>
            </label>
            <label class="toolbar-select">${escapeHtml(t('studies.panel.overcoatLabel'))}
              <select id="matrix-overcoat-model" ${this.validationRunning ? 'disabled' : ''}>
                ${overcoatModelOptions(this.validationOvercoatModel)}
              </select>
            </label>
          </div>
        </details>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.speciesModeLabel'))}
          <select id="matrix-species-mode" ${this.validationRunning ? 'disabled' : ''}>
            <option value="fixed" ${!isAdaptive ? 'selected' : ''}>${escapeHtml(t('solver.speciesConv.fixed'))}</option>
            <option value="adaptive" ${isAdaptive ? 'selected' : ''}>${escapeHtml(t('solver.speciesConv.adaptive'))}</option>
          </select>
        </label>
        <div id="matrix-adaptive-settings" class="study-actions matrix-adaptive-settings" ${isAdaptive ? '' : 'hidden'}>
          <label class="toolbar-select">rtol
            <input id="matrix-species-rtol" type="number" min="1e-6" max="0.1" step="any" value="${speciesRtol}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
          <label class="toolbar-select">${escapeHtml(t('studies.panel.maxIterLabel'))}
            <input id="matrix-species-max-iter" type="number" min="2" max="128" step="1" value="${speciesMaxIter}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
          <label class="toolbar-select">${escapeHtml(t('solver.speciesRelax'))}
            <input id="matrix-species-relaxation" type="number" min="0.2" max="1" step="any" value="${speciesRelaxation}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
        </div>
        <p class="field-hint">${escapeHtml(t('studies.panel.benchHint'))}</p>
        <label><input id="matrix-transfer" type="checkbox" ${this.validation?.li2008Transfer ? 'checked' : ''}
          ${this.validationRunning ? 'disabled' : ''}> ${escapeHtml(t('studies.panel.transferCheck'))}</label>
        <div id="matrix-settings" ${this.validation?.li2008Transfer ? '' : 'hidden'}>
        <label class="toolbar-select">${escapeHtml(t('studies.panel.boundaryLabel'))}
          <select id="matrix-boundary" ${this.validationRunning ? 'disabled' : ''}>
            ${Object.entries(liBoundaries).map(([value, label]) => `<option value="${value}" ${value === (this.validation?.li2008Transfer?.boundary ?? 'proxy') ? 'selected' : ''}>${escapeHtml(label)}</option>`).join('')}
          </select>
        </label>
        <label id="matrix-iterations-wrap" class="toolbar-select" ${isAdaptive ? 'hidden' : ''}>${escapeHtml(t('studies.panel.iterLabel'))}
          <select id="matrix-iterations" ${this.validationRunning || isAdaptive ? 'disabled' : ''}>
            ${[3, 8, 16].map(n => `<option value="${n}" ${n === (this.validation?.li2008Transfer?.minIterations ?? 3) ? 'selected' : ''}>${escapeHtml(n === 3 ? t('studies.panel.iterDefault') : t('studies.panel.iterFixed', { n }))}</option>`).join('')}
          </select>
        </label>
        </div>
        <div class="study-actions">
          <label class="toolbar-select">${escapeHtml(t('studies.panel.gridLabel'))} <select id="validation-grid" ${this.validationRunning ? 'disabled' : ''}>
            ${gridChoices.map(([value, key]) => `<option value="${value}" ${value === (this.validationGrid ?? 'standard') ? 'selected' : ''}>${escapeHtml(t(key))}</option>`).join('')}
          </select></label>
          <button type="button" class="button" id="matrix-run" ${this.validationRunning ? 'disabled' : ''}>${escapeHtml(t('studies.panel.runBench'))}</button>
        </div><div id="matrix-output">${this.catalog ? validationTable(this.catalog, this.validation, this.validationGrid) : ''}</div>
        <button type="button" class="text-button" id="matrix-export" ${this.validation ? '' : 'hidden'}>${escapeHtml(t('studies.panel.exportBench'))}</button></section>
      <section class="blind-catalog-box" id="blind-catalog-section">
        ${this.renderBlindSectionInner()}
      </section>
      ${diagnosticCurves(sim)}
      ${sim?.diagnostics?.preformProfiles?.length ? `<details><summary>${escapeHtml(t('studies.panel.preformSummary'))}</summary>
        <p class="field-hint">${escapeHtml(t('studies.panel.preformHint'))}</p>
        ${sim.diagnostics.preformProfiles.map(profile =>
          scalarPlot(profile.depthMm.map((depth, index) => [depth, profile.density[index]]), 'mm', t('studies.panel.preformLayerY', { layer: profile.layer }))
        ).join('')}</details>` : ''}
      <section><h3>${escapeHtml(t('studies.panel.meshTitle'))}</h3><p class="field-hint">${escapeHtml(t('studies.panel.meshHint'))}</p>
      ${mesh ? `<p>${t('studies.panel.meshStats', {
        cells: mesh.cells.toLocaleString(locale),
        domain: mesh.domainCells.toLocaleString(locale),
        porous: mesh.porousCells.toLocaleString(locale),
        spacing: mesh.spacingMm.map(v => v.toFixed(1)).join(' × '),
      })}</p>` : ''}
      <button type="button" class="button" id="mesh-run" ${allowed ? '' : 'disabled'}>${escapeHtml(t('studies.panel.runMesh'))}</button>
      <div id="mesh-output">${this.mesh ? meshStudyTable(this.mesh) : ''}</div></section>
      <details><summary>${escapeHtml(t('studies.panel.timeSummary'))}</summary><p>${escapeHtml(t('studies.panel.timeHint'))}</p>
        <button class="button" id="time-run" type="button" ${allowed && sim.config.hours > 0 && !sim.config.schedule.length && !sim.config.adaptiveTimeStepping ? '' : 'disabled'}>${escapeHtml(t('studies.panel.runTime'))}</button>
        <div id="time-output">${this.timeStudy ? timeTable(this.timeStudy) : ''}</div></details>
      <details><summary>${escapeHtml(t('studies.panel.uncSummary'))}</summary><p class="field-hint">${escapeHtml(t('studies.panel.uncHint'))}</p>
      <form id="unc-form">
        ${eligible.map(p => {
          const current = (sim?.config as unknown as Record<string, number> | undefined)?.[p.name] ?? 1;
          const pMax = p.name === 'temperature' ? temperatureBoundsForKinetics(sim?.config.kineticsModel)[1] : p.max;
          const low = Math.min(pMax, Math.max(p.min, current * 0.9));
          const high = Math.max(p.min, Math.min(pMax, current === 0 ? 0.1 : current * 1.1));
          const selected = inputs.indexOf(p) < 4;
          return `<fieldset class="study-interval" ${selected ? '' : 'disabled'}><legend><label><input type="checkbox" name="${p.name}" ${selected ? 'checked' : ''}>${escapeHtml(t(p.labelKey))}</label></legend>
            <label>${escapeHtml(t('studies.panel.uncLow'))}<input name="${p.name}-low" type="number" step="any" min="${p.min}" max="${pMax}" value="${+low.toFixed(5)}" required></label>
            <label>${escapeHtml(t('studies.panel.uncHigh'))}<input name="${p.name}-high" type="number" step="any" min="${p.min}" max="${pMax}" value="${+high.toFixed(5)}" required></label></fieldset>`;
        }).join('')}
        <label class="field"><span>${escapeHtml(t('studies.panel.uncSamples'))}</span><input name="samples" type="number" min="6" max="24" value="8" required></label>
        <button type="submit" class="button" ${allowed && sim!.config.hours > 0 ? '' : 'disabled'}>${escapeHtml(t('studies.panel.runUnc'))}</button>
      </form><div id="unc-output">${this.uncertainty ? uncertaintyChart(this.uncertainty) : ''}</div></details>
      ${this.production.renderMarkup(sim)}
      <details><summary>${escapeHtml(t('studies.panel.historySummary'))}</summary>${runHistory()}</details>
    </div>`;
    bindDiagnosticCurves(host, sim);
    this.production.bind(host, sim, arrangement);
    const currentHost = (id: string) => host.querySelector<HTMLElement>(id);
    const syncMessageDom = () => {
      const status = currentHost('#study-message');
      if (status) status.textContent = this.currentMessage(allowed);
      const cancel = currentHost('#study-cancel');
      if (cancel) cancel.hidden = !this.controller;
    };
    const showMessageKey = (key: MessageKey, params?: Record<string, string | number>) => {
      this.messageKey = key;
      this.messageParams = params;
      this.rawMessage = '';
      syncMessageDom();
    };
    const showRawMessage = (message: string) => {
      this.messageKey = undefined;
      this.messageParams = undefined;
      this.rawMessage = message;
      syncMessageDom();
    };
    const runForResult = async <T,>(kind: 'mesh-study' | 'uncertainty' | 'time-study', data: object, accept: (study: T) => void) => {
      if (this.controller) return;
      const controller = new AbortController();
      this.controller = controller;
      showMessageKey('studies.msg.queued');
      try {
        const study = kind === 'time-study'
          ? await requestStudy<T>('/api/time-study', data, controller.signal)
          : await calculateBackgroundStudy<T>(kind, data, controller.signal);
        if (this.boundResult === sim) accept(study);
        showMessageKey('studies.msg.done');
      } catch (err) {
        if (controller.signal.aborted) showMessageKey('studies.msg.aborted');
        else if (err instanceof ApiError && err.status === 401) showMessageKey('main.authRequiredErr');
        else showRawMessage(String((err as Error).message));
      } finally {
        this.controller = undefined;
        syncMessageDom();
      }
    };
    currentHost('#study-cancel')?.addEventListener('click', () => this.controller?.abort());
    currentHost('#mesh-run')?.addEventListener('click', () => {
      if (!allowed) return;
      void runForResult<MeshStudy>('mesh-study', { config: sim.config, arrangement }, study => {
        this.mesh = study;
        const output = currentHost('#mesh-output');
        if (output) output.innerHTML = meshStudyTable(study);
      });
    });
    currentHost('#time-run')?.addEventListener('click', () => {
      if (!allowed) return;
      void runForResult<TimeStudy>('time-study', { config: sim.config, arrangement }, study => {
        this.timeStudy = study;
        const output = currentHost('#time-output');
        if (output) output.innerHTML = timeTable(study);
      });
    });
    host.querySelectorAll<HTMLInputElement>('.study-interval input[type=checkbox]').forEach(input => {
      input.addEventListener('change', () => { input.closest('fieldset')!.disabled = !input.checked; });
    });
    host.querySelector<HTMLFormElement>('#unc-form')?.addEventListener('submit', event => {
      event.preventDefault();
      if (!allowed) return;
      const form = new FormData(event.currentTarget as HTMLFormElement);
      const bounds = Object.fromEntries(eligible.filter(p => form.has(p.name)).map(p => [p.name, {
        low: Number(form.get(p.name + '-low')), high: Number(form.get(p.name + '-high')),
      }]));
      if (!Object.keys(bounds).length) return showMessageKey('studies.msg.selectOneUnc');
      const invalid = eligible.find(p => bounds[p.name] && bounds[p.name].low >= bounds[p.name].high);
      if (invalid) return showMessageKey('studies.msg.invalidBounds', { label: t(invalid.labelKey) });
      void runForResult<Uncertainty>('uncertainty', {
        config: sim.config, arrangement, bounds, sampleCount: Number(form.get('samples')),
      }, study => {
        this.uncertainty = study;
        const output = currentHost('#unc-output');
        if (output) output.innerHTML = uncertaintyChart(study);
      });
    });
    if (!this.catalog) void this.loadCatalog().then(catalog => {
      const output = currentHost('#matrix-output');
      if (output && catalog) output.innerHTML = validationTable(catalog, this.validation, this.validationGrid);
    });
    const blindSection = currentHost('#blind-catalog-section');
    if (blindSection) this.bindBlindSection(blindSection);
    if (this.blindCatalogState === 'idle') {
      void (async () => {
        this.blindCatalogState = 'loading';
        this.syncBlindSectionDom(host);
        await this.loadBlindCatalog();
        this.syncBlindSectionDom(host);
      })();
    }
    currentHost('#matrix-export')?.addEventListener('click', () => {
      if (!this.validation) return;
      const data = { gridResolution: this.validationGrid, macroSteps: 4, ...this.validation };
      const variant = data.hydrogenSiteSaturation === 'local' ? 'local-' : data.hydrogenSiteSaturation ? 'feed-' : '';
      const microTag = data.microstructureModel && data.microstructureModel !== 'legacy' ? `${data.microstructureModel}-` : '';
      const kineticsTag = data.kineticsModel && data.kineticsModel !== 'legacy' ? `${data.kineticsModel}-` : '';
      const wallTag = data.wallReactionMode && data.wallReactionMode !== 'off' ? `${data.wallReactionMode}-` : '';
      const orientTag = data.fiberOrientation && data.fiberOrientation !== 'isotropic' ? `${data.fiberOrientation}-` : '';
      const thermalTag = data.thermalBoundaryMode && data.thermalBoundaryMode !== 'legacy' ? `${data.thermalBoundaryMode}-` : '';
      const substepTag = data.substepConservationMode && data.substepConservationMode !== 'legacy-frozen' ? `${data.substepConservationMode}-` : '';
      const textureTag = data.textureDensityModel && data.textureDensityModel !== 'legacy'
        ? `${data.textureDensityModel}-`
        : data.textureDensityCoupling ? 'tex-' : '';
      const stefanTag = data.molarExpansionFlow ? 'stefan-' : '';
      const buoyancyTag = data.buoyancyMode && data.buoyancyMode !== 'legacy' ? `${data.buoyancyMode}-` : '';
      const overcoatTag = data.overcoatModel && data.overcoatModel !== 'off' ? `${data.overcoatModel}-` : '';
      const modeTag = data.speciesConvergenceMode === 'adaptive' ? 'adaptive-' : '';
      downloadJson(`cvi-benchmark-${variant}${microTag}${kineticsTag}${wallTag}${orientTag}${thermalTag}${substepTag}${textureTag}${stefanTag}${buoyancyTag}${overcoatTag}${modeTag}${this.validationGrid}-${new Date().toISOString().slice(0, 10)}.json`, data);
    });
    currentHost('#matrix-sites')?.addEventListener('change', event => {
      const value = parseSiteModel((event.currentTarget as HTMLSelectElement).value);
      this.validationSites = value;
      if (value) {
        this.validationKinetics = 'legacy';
        const kineticsEl = host.querySelector<HTMLSelectElement>('#matrix-kinetics');
        if (kineticsEl) kineticsEl.value = 'legacy';
        this.validationTextureModel = 'legacy';
        const texEl = host.querySelector<HTMLSelectElement>('#matrix-texture-model');
        if (texEl) texEl.value = 'legacy';
      }
    });
    currentHost('#matrix-microstructure')?.addEventListener('change', event => {
      this.validationMicrostructure = parseMicrostructureModel((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-kinetics')?.addEventListener('change', event => {
      const value = parseKineticsModel((event.currentTarget as HTMLSelectElement).value);
      this.validationKinetics = value;
      if (value !== 'legacy') {
        this.validationSites = false;
        const sitesEl = host.querySelector<HTMLSelectElement>('#matrix-sites');
        if (sitesEl) sitesEl.value = 'false';
      }
    });
    currentHost('#matrix-wall-reaction')?.addEventListener('change', event => {
      this.validationWallReaction = parseWallReactionMode((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-fiber-orientation')?.addEventListener('change', event => {
      this.validationFiberOrientation = parseFiberOrientation((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-texture-model')?.addEventListener('change', event => {
      const value = parseTextureDensityModel((event.currentTarget as HTMLSelectElement).value);
      this.validationTextureModel = value;
      if (value !== 'legacy') {
        this.validationSites = false;
        const sitesEl = host.querySelector<HTMLSelectElement>('#matrix-sites');
        if (sitesEl) sitesEl.value = 'false';
      }
    });
    currentHost('#matrix-thermal-boundary')?.addEventListener('change', event => {
      this.validationThermalBoundary = parseThermalBoundaryMode((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-substep-conservation')?.addEventListener('change', event => {
      this.validationSubstepConservation = parseSubstepConservationMode((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-molar-expansion')?.addEventListener('change', event => {
      this.validationMolarExpansion = (event.currentTarget as HTMLInputElement).checked;
    });
    currentHost('#matrix-buoyancy-mode')?.addEventListener('change', event => {
      this.validationBuoyancyMode = parseBuoyancyMode((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-overcoat-model')?.addEventListener('change', event => {
      this.validationOvercoatModel = parseOvercoatModel((event.currentTarget as HTMLSelectElement).value);
    });
    currentHost('#matrix-transfer')?.addEventListener('change', event => {
      currentHost('#matrix-settings')?.toggleAttribute('hidden', !(event.currentTarget as HTMLInputElement).checked);
    });
    const syncMatrixSpeciesControls = () => {
      const modeEl = host.querySelector<HTMLSelectElement>('#matrix-species-mode');
      const adaptive = modeEl?.value === 'adaptive';
      this.validationSpeciesMode = adaptive ? 'adaptive' : 'fixed';
      currentHost('#matrix-adaptive-settings')?.toggleAttribute('hidden', !adaptive);
      currentHost('#matrix-iterations-wrap')?.toggleAttribute('hidden', adaptive);
      const rtolEl = host.querySelector<HTMLInputElement>('#matrix-species-rtol');
      const maxIterEl = host.querySelector<HTMLInputElement>('#matrix-species-max-iter');
      const relaxEl = host.querySelector<HTMLInputElement>('#matrix-species-relaxation');
      const iterEl = host.querySelector<HTMLSelectElement>('#matrix-iterations');
      if (rtolEl) rtolEl.disabled = this.validationRunning || !adaptive;
      if (maxIterEl) maxIterEl.disabled = this.validationRunning || !adaptive;
      if (relaxEl) relaxEl.disabled = this.validationRunning || !adaptive;
      if (iterEl) iterEl.disabled = this.validationRunning || adaptive;
    };
    currentHost('#matrix-species-mode')?.addEventListener('change', () => {
      const modeEl = host.querySelector<HTMLSelectElement>('#matrix-species-mode');
      const nextMode: SpeciesConvergenceMode = modeEl?.value === 'adaptive' ? 'adaptive' : 'fixed';
      const relaxEl = host.querySelector<HTMLInputElement>('#matrix-species-relaxation');
      const nextRelaxation = speciesRelaxationOnModeSwitch(
        this.validationSpeciesMode,
        nextMode,
        relaxEl ? relaxEl.valueAsNumber : this.validationSpeciesRelaxation,
      );
      if (nextRelaxation != null) {
        this.validationSpeciesRelaxation = nextRelaxation;
        if (relaxEl) relaxEl.value = String(nextRelaxation);
      }
      syncMatrixSpeciesControls();
    });
    currentHost('#matrix-species-rtol')?.addEventListener('change', event => {
      const val = (event.currentTarget as HTMLInputElement).valueAsNumber;
      if (Number.isFinite(val)) this.validationSpeciesRtol = val;
    });
    currentHost('#matrix-species-max-iter')?.addEventListener('change', event => {
      const val = (event.currentTarget as HTMLInputElement).valueAsNumber;
      if (Number.isFinite(val)) this.validationSpeciesMaxIter = val;
    });
    currentHost('#matrix-species-relaxation')?.addEventListener('change', event => {
      const val = (event.currentTarget as HTMLInputElement).valueAsNumber;
      if (Number.isFinite(val)) this.validationSpeciesRelaxation = val;
    });
    currentHost('#matrix-run')?.addEventListener('click', async event => {
      if (this.validationRunning) return;
      const grid = host.querySelector<HTMLSelectElement>('#validation-grid')!.value;
      const hydrogenSiteSaturation = parseSiteModel(host.querySelector<HTMLSelectElement>('#matrix-sites')!.value);
      const microstructureModel = parseMicrostructureModel(host.querySelector<HTMLSelectElement>('#matrix-microstructure')!.value);
      const kineticsModel = parseKineticsModel(host.querySelector<HTMLSelectElement>('#matrix-kinetics')!.value);
      const wallReactionMode = parseWallReactionMode(host.querySelector<HTMLSelectElement>('#matrix-wall-reaction')!.value);
      const fiberOrientation = parseFiberOrientation(host.querySelector<HTMLSelectElement>('#matrix-fiber-orientation')!.value);
      const textureDensityModel = parseTextureDensityModel(host.querySelector<HTMLSelectElement>('#matrix-texture-model')!.value);
      const textureDensityCoupling = textureDensityModel !== 'legacy';
      const thermalBoundaryMode = parseThermalBoundaryMode(host.querySelector<HTMLSelectElement>('#matrix-thermal-boundary')!.value);
      const substepConservationMode = parseSubstepConservationMode(host.querySelector<HTMLSelectElement>('#matrix-substep-conservation')!.value);
      const molarExpansionFlow = host.querySelector<HTMLInputElement>('#matrix-molar-expansion')!.checked;
      const buoyancyMode = parseBuoyancyMode(host.querySelector<HTMLSelectElement>('#matrix-buoyancy-mode')!.value);
      const overcoatModel = parseOvercoatModel(host.querySelector<HTMLSelectElement>('#matrix-overcoat-model')!.value);
      if (kineticsModel !== 'legacy' && hydrogenSiteSaturation) {
        showMessageKey('studies.msg.m3Exclusive');
        return;
      }
      if (textureDensityCoupling && hydrogenSiteSaturation) {
        showMessageKey('studies.msg.m4TextureSiteExclusive');
        return;
      }
      this.validationSites = hydrogenSiteSaturation;
      this.validationMicrostructure = microstructureModel;
      this.validationKinetics = kineticsModel;
      this.validationWallReaction = wallReactionMode;
      this.validationFiberOrientation = fiberOrientation;
      this.validationTextureModel = textureDensityModel;
      this.validationThermalBoundary = thermalBoundaryMode;
      this.validationSubstepConservation = substepConservationMode;
      this.validationMolarExpansion = molarExpansionFlow;
      this.validationBuoyancyMode = buoyancyMode;
      this.validationOvercoatModel = overcoatModel;
      const speciesConvergenceMode: SpeciesConvergenceMode =
        host.querySelector<HTMLSelectElement>('#matrix-species-mode')!.value === 'adaptive' ? 'adaptive' : 'fixed';
      const speciesRtol = speciesConvergenceMode === 'adaptive'
        ? host.querySelector<HTMLInputElement>('#matrix-species-rtol')!.valueAsNumber
        : 1e-3;
      const speciesMaxIterations = speciesConvergenceMode === 'adaptive'
        ? host.querySelector<HTMLInputElement>('#matrix-species-max-iter')!.valueAsNumber
        : 40;
      const speciesRelaxation = speciesConvergenceMode === 'adaptive'
        ? host.querySelector<HTMLInputElement>('#matrix-species-relaxation')!.valueAsNumber
        : 1.0;
      if (speciesConvergenceMode === 'adaptive') {
        if (!Number.isFinite(speciesRtol) || speciesRtol < 1e-6 || speciesRtol > 1e-1) {
          showMessageKey('studies.msg.badRtol');
          return;
        }
        if (!Number.isInteger(speciesMaxIterations) || speciesMaxIterations < 2 || speciesMaxIterations > 128) {
          showMessageKey('studies.msg.badMaxIter');
          return;
        }
        if (!Number.isFinite(speciesRelaxation) || speciesRelaxation < 0.2 || speciesRelaxation > 1.0) {
          showMessageKey('studies.msg.badRelax');
          return;
        }
        this.validationSpeciesRtol = speciesRtol;
        this.validationSpeciesMaxIter = speciesMaxIterations;
        this.validationSpeciesRelaxation = speciesRelaxation;
      }
      this.validationSpeciesMode = speciesConvergenceMode;
      this.validationRunning = true;
      const button = event.currentTarget as HTMLButtonElement;
      button.disabled = true;
      const includeLi2008 = host.querySelector<HTMLInputElement>('#matrix-transfer')!.checked;
      const li2008Boundary = host.querySelector<HTMLSelectElement>('#matrix-boundary')!.value;
      const li2008MinIterations = Number(host.querySelector<HTMLSelectElement>('#matrix-iterations')!.value);
      currentHost('#matrix-boundary')?.setAttribute('disabled', '');
      currentHost('#matrix-iterations')?.setAttribute('disabled', '');
      currentHost('#matrix-transfer')?.setAttribute('disabled', '');
      currentHost('#matrix-sites')?.setAttribute('disabled', '');
      currentHost('#matrix-microstructure')?.setAttribute('disabled', '');
      currentHost('#matrix-kinetics')?.setAttribute('disabled', '');
      currentHost('#matrix-wall-reaction')?.setAttribute('disabled', '');
      currentHost('#matrix-fiber-orientation')?.setAttribute('disabled', '');
      currentHost('#matrix-texture-model')?.setAttribute('disabled', '');
      currentHost('#matrix-thermal-boundary')?.setAttribute('disabled', '');
      currentHost('#matrix-substep-conservation')?.setAttribute('disabled', '');
      currentHost('#matrix-molar-expansion')?.setAttribute('disabled', '');
      currentHost('#matrix-buoyancy-mode')?.setAttribute('disabled', '');
      currentHost('#matrix-overcoat-model')?.setAttribute('disabled', '');
      currentHost('#matrix-species-mode')?.setAttribute('disabled', '');
      currentHost('#matrix-species-rtol')?.setAttribute('disabled', '');
      currentHost('#matrix-species-max-iter')?.setAttribute('disabled', '');
      currentHost('#matrix-species-relaxation')?.setAttribute('disabled', '');
      currentHost('#validation-grid')?.setAttribute('disabled', '');
      const output = currentHost('#matrix-output');
      if (output) output.setAttribute('aria-busy', 'true');
      const isM10Trial = buoyancyMode !== 'legacy' || overcoatModel !== 'off';
      const isM9Trial = isM9KineticsModel(kineticsModel);
      const isM8Trial = isM8MicrostructureModel(microstructureModel) || isM8KineticsModel(kineticsModel);
      const isM7Trial = isM7MicrostructureModel(microstructureModel) || isM7KineticsModel(kineticsModel);
      const isM6Trial = isM6KineticsModel(kineticsModel) || wallReactionMode !== 'off';
      const isM3Trial = (microstructureModel !== 'legacy' && !isM7MicrostructureModel(microstructureModel) && !isM8MicrostructureModel(microstructureModel))
        || (kineticsModel !== 'legacy' && !isM6KineticsModel(kineticsModel) && !isM7KineticsModel(kineticsModel) && !isM8KineticsModel(kineticsModel) && !isM9KineticsModel(kineticsModel))
        || fiberOrientation !== 'isotropic';
      const isM4Trial = thermalBoundaryMode !== 'legacy'
        || substepConservationMode !== 'legacy-frozen'
        || textureDensityModel !== 'legacy'
        || textureDensityCoupling
        || molarExpansionFlow;
      showMessageKey(
        isM10Trial
          ? 'studies.msg.runM10'
          : isM9Trial
            ? 'studies.msg.runM9'
            : isM8Trial
              ? 'studies.msg.runM8'
              : isM7Trial
                ? 'studies.msg.runM7'
                : isM6Trial
                  ? 'studies.msg.runM6'
                  : isM4Trial
                    ? 'studies.msg.runM4'
                    : isM3Trial
                      ? 'studies.msg.runM3'
                      : speciesConvergenceMode === 'adaptive'
                        ? 'studies.msg.runAdaptive'
                        : hydrogenSiteSaturation
                          ? 'studies.msg.runSite'
                          : 'studies.msg.runFixed',
      );
      try {
        const catalog = this.catalog ?? await this.loadCatalog();
        if (!catalog) throw new Error(t('studies.err.needBackend'));
        const result = await requestStudy<Matrix>('/api/validation/run', {
          gridResolution: grid,
          macroSteps: 4,
          includeFlowSensitivity: false,
          hydrogenSiteSaturation,
          microstructureModel,
          kineticsModel,
          wallReactionMode,
          fiberOrientation,
          thermalBoundaryMode,
          substepConservationMode,
          textureDensityModel,
          textureDensityCoupling,
          molarExpansionFlow,
          buoyancyMode,
          overcoatModel,
          includeLi2008,
          li2008Boundary,
          li2008MinIterations,
          speciesConvergenceMode,
          speciesRtol,
          speciesMaxIterations,
          speciesRelaxation,
        });
        if (hydrogenSiteSaturation !== (result.hydrogenSiteSaturation ?? false)) throw new Error(t('studies.err.mismatchSite'));
        if (microstructureModel !== (result.microstructureModel ?? 'legacy')) throw new Error(t('studies.err.mismatchMicro'));
        if (kineticsModel !== (result.kineticsModel ?? 'legacy')) throw new Error(t('studies.err.mismatchKinetics'));
        if (wallReactionMode !== (result.wallReactionMode ?? 'off')) throw new Error(t('studies.err.mismatchWallReaction'));
        if (fiberOrientation !== (result.fiberOrientation ?? 'isotropic')) throw new Error(t('studies.err.mismatchFiber'));
        if (thermalBoundaryMode !== (result.thermalBoundaryMode ?? 'legacy')) throw new Error(t('studies.err.mismatchThermal'));
        if (substepConservationMode !== (result.substepConservationMode ?? 'legacy-frozen')) throw new Error(t('studies.err.mismatchSubstep'));
        if (textureDensityModel !== (result.textureDensityModel ?? 'legacy')) throw new Error(t('studies.err.mismatchTextureModel'));
        if (textureDensityCoupling !== Boolean(result.textureDensityCoupling ?? false)) throw new Error(t('studies.err.mismatchTextureCoupling'));
        if (molarExpansionFlow !== Boolean(result.molarExpansionFlow ?? false)) throw new Error(t('studies.err.mismatchMolarExpansion'));
        if (buoyancyMode !== (result.buoyancyMode ?? 'legacy')) throw new Error(t('studies.err.mismatchBuoyancy'));
        if (overcoatModel !== (result.overcoatModel ?? 'off')) throw new Error(t('studies.err.mismatchOvercoat'));
        if (speciesConvergenceMode !== (result.speciesConvergenceMode ?? 'fixed')) throw new Error(t('studies.err.mismatchSpeciesMode'));
        if (speciesConvergenceMode === 'adaptive' && result.speciesRelaxation != null
          && Math.abs(result.speciesRelaxation - speciesRelaxation) > 1e-9) {
          throw new Error(t('studies.err.mismatchRelax'));
        }
        if (includeLi2008 && !result.li2008Transfer) throw new Error(t('studies.err.missingLi2008'));
        if (includeLi2008 && result.li2008Transfer?.boundary !== li2008Boundary) throw new Error(t('studies.err.mismatchLiBoundary'));
        if (includeLi2008 && speciesConvergenceMode === 'fixed' && result.li2008Transfer?.minIterations !== li2008MinIterations) {
          throw new Error(t('studies.err.mismatchLiIter'));
        }
        if (includeLi2008 && (result.li2008Transfer?.speciesConvergenceMode ?? 'fixed') !== speciesConvergenceMode) {
          throw new Error(t('studies.err.mismatchLiSpeciesMode'));
        }
        if (includeLi2008 && (result.li2008Transfer?.microstructureModel ?? result.microstructureModel ?? 'legacy') !== microstructureModel) {
          throw new Error(t('studies.err.mismatchLiMicro'));
        }
        if (includeLi2008 && (result.li2008Transfer?.kineticsModel ?? result.kineticsModel ?? 'legacy') !== kineticsModel) {
          throw new Error(t('studies.err.mismatchLiKinetics'));
        }
        if (includeLi2008 && (result.li2008Transfer?.wallReactionMode ?? result.wallReactionMode ?? 'off') !== wallReactionMode) {
          throw new Error(t('studies.err.mismatchWallReaction'));
        }
        if (includeLi2008 && (result.li2008Transfer?.fiberOrientation ?? result.fiberOrientation ?? 'isotropic') !== fiberOrientation) {
          throw new Error(t('studies.err.mismatchLiFiber'));
        }
        if (includeLi2008 && (result.li2008Transfer?.thermalBoundaryMode ?? result.thermalBoundaryMode ?? 'legacy') !== thermalBoundaryMode) {
          throw new Error(t('studies.err.mismatchThermal'));
        }
        if (includeLi2008 && (result.li2008Transfer?.substepConservationMode ?? result.substepConservationMode ?? 'legacy-frozen') !== substepConservationMode) {
          throw new Error(t('studies.err.mismatchSubstep'));
        }
        if (includeLi2008 && (result.li2008Transfer?.textureDensityModel ?? result.textureDensityModel ?? 'legacy') !== textureDensityModel) {
          throw new Error(t('studies.err.mismatchTextureModel'));
        }
        if (includeLi2008 && Boolean(result.li2008Transfer?.textureDensityCoupling ?? result.textureDensityCoupling ?? false) !== textureDensityCoupling) {
          throw new Error(t('studies.err.mismatchTextureCoupling'));
        }
        if (includeLi2008 && Boolean(result.li2008Transfer?.molarExpansionFlow ?? result.molarExpansionFlow ?? false) !== molarExpansionFlow) {
          throw new Error(t('studies.err.mismatchMolarExpansion'));
        }
        if (includeLi2008 && (result.li2008Transfer?.buoyancyMode ?? result.buoyancyMode ?? 'legacy') !== buoyancyMode) {
          throw new Error(t('studies.err.mismatchBuoyancy'));
        }
        if (includeLi2008 && (result.li2008Transfer?.overcoatModel ?? result.overcoatModel ?? 'off') !== overcoatModel) {
          throw new Error(t('studies.err.mismatchOvercoat'));
        }
        this.validation = result;
        this.validationGrid = grid;
        const liveOutput = currentHost('#matrix-output');
        if (liveOutput) liveOutput.innerHTML = validationTable(catalog, this.validation, grid);
        currentHost('#matrix-export')?.removeAttribute('hidden');
        const isFixedRun = Boolean(result.scorecard) && !isM10Trial && !isM9Trial && !isM8Trial && !isM7Trial && !isM6Trial && !isM3Trial && !isM4Trial && !hydrogenSiteSaturation
          && speciesConvergenceMode !== 'adaptive' && result.inletControlMode !== 'velocity' && result.interpretationCode !== 'BENCHMARK_INTERP_M10_TRIAL';
        showMessageKey(isFixedRun ? 'studies.msg.doneFixed' : 'studies.msg.doneTrial');
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) showMessageKey('main.authRequiredErr');
        else showRawMessage((err as Error).message);
      } finally {
        this.validationRunning = false;
        button.disabled = false;
        currentHost('#matrix-run')?.removeAttribute('disabled');
        currentHost('#matrix-sites')?.removeAttribute('disabled');
        currentHost('#matrix-microstructure')?.removeAttribute('disabled');
        currentHost('#matrix-kinetics')?.removeAttribute('disabled');
        currentHost('#matrix-wall-reaction')?.removeAttribute('disabled');
        currentHost('#matrix-fiber-orientation')?.removeAttribute('disabled');
        currentHost('#matrix-texture-model')?.removeAttribute('disabled');
        currentHost('#matrix-thermal-boundary')?.removeAttribute('disabled');
        currentHost('#matrix-substep-conservation')?.removeAttribute('disabled');
        currentHost('#matrix-molar-expansion')?.removeAttribute('disabled');
        currentHost('#matrix-buoyancy-mode')?.removeAttribute('disabled');
        currentHost('#matrix-overcoat-model')?.removeAttribute('disabled');
        currentHost('#matrix-species-mode')?.removeAttribute('disabled');
        currentHost('#matrix-transfer')?.removeAttribute('disabled');
        currentHost('#matrix-boundary')?.removeAttribute('disabled');
        currentHost('#validation-grid')?.removeAttribute('disabled');
        syncMatrixSpeciesControls();
        output?.removeAttribute('aria-busy');
      }
    });
  }

  private async loadCatalog(): Promise<Matrix | undefined> {
    try {
      this.catalog = await requestStudy<Matrix>('/api/validation/benchmarks');
      return this.catalog;
    } catch {
      return undefined;
    }
  }

  private async loadBlindCatalog(): Promise<BlindCatalogDataset[] | undefined> {
    if (this.isOfflineFile()) {
      this.blindCatalog = undefined;
      this.blindCatalogMeta = undefined;
      this.blindPresets = [];
      this.blindCatalogState = 'offline';
      return undefined;
    }
    try {
      // GET /api/validation/blind-catalog via fetchBlindCatalog()
      const raw = await fetchBlindCatalog();
      const normalized = normalizeBlindCatalogResponse(raw);
      this.blindCatalogMeta = normalized;
      this.blindCatalog = normalized.datasets;
      this.blindPresets = normalized.frozenModelPresets ?? [];
      this.blindCatalogState = 'loaded';
      if (!this.blindSelectionInitialized) {
        this.blindSelectedDatasets = new Set(normalized.datasets.map(d => d.sourceId));
        this.blindSelectedPresets = new Set(this.blindPresets.map(p => p.id));
        this.blindSelectionInitialized = true;
      } else {
        const validDatasetIds = new Set(normalized.datasets.map(d => d.sourceId));
        const validPresetIds = new Set(this.blindPresets.map(p => p.id));
        for (const id of [...this.blindSelectedDatasets]) {
          if (!validDatasetIds.has(id)) this.blindSelectedDatasets.delete(id);
        }
        for (const id of [...this.blindSelectedPresets]) {
          if (!validPresetIds.has(id)) this.blindSelectedPresets.delete(id);
        }
      }
      return this.blindCatalog;
    } catch {
      this.blindCatalog = undefined;
      this.blindCatalogMeta = undefined;
      this.blindPresets = [];
      this.blindCatalogState = 'offline';
      return undefined;
    }
  }
}

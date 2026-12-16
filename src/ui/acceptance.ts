import type {
  BoundaryAudit,
  FiberOrientation,
  InletAreaBasis,
  InletControlMode,
  InletVelocityTemperatureBasis,
  KineticsModel,
  MicrostructureModel,
  NumericalAudit,
  SiteSaturation,
  SpeciesConvergenceMode,
  SpeciesConvergenceStep,
  SpeciesConvergenceSummary,
  SpeciesStopReason,
  SubstepConservationMode,
  TextureDensityModel,
  ThermalBoundaryMode,
} from '../model.ts';
import { escapeHtml } from './dom.ts';
import { t, type MessageKey } from '../i18n.ts';

type Metric = { value: number | null; limit: number; stretch: number; passed: boolean | null };
type Audit = NumericalAudit;
type TransferSource = { paper: string; doi: string; knownGap: string };
type Comparison = {
  rmseGcm3: number;
  maxAbsErrorGcm3: number;
  topMinusBottom?: { targetGcm3: number; predictedGcm3: number };
  points: { targetDensityGcm3: number; predictedDensityGcm3: number; timeHours?: number; layer?: number; depthMm?: number }[];
};

export const liBoundaries = {
  get proxy() { return t('acceptance.liBoundary.proxy'); },
  get isothermal() { return t('acceptance.liBoundary.isothermal'); },
  get 'sealed-5mm'() { return t('acceptance.liBoundary.sealed-5mm'); },
  get 'sealed-2mm-fixed-flow'() { return t('acceptance.liBoundary.sealed-2mm-fixed-flow'); },
  get 'sealed-2mm'() { return t('acceptance.liBoundary.sealed-2mm'); },
};

type RadialPoint = {
  radiusMm: number;
  targetDensityGcm3: number;
  predictedDensityGcm3: number;
  densityErrorGcm3: number;
};
type Benchmark = {
  id: string;
  paper?: string;
  knownGap: string;
  target: { finalTotalPorosityPct: number; transientDensityGcm3?: unknown[]; radialDensityGcm3?: unknown[] };
  prediction?: {
    finalPorosityPct: number;
    audit?: Audit;
    boundaryAudit?: BoundaryAudit;
    speciesConvergenceSteps?: SpeciesConvergenceStep[];
    radialDensityProfile?: RadialPoint[];
  };
  error?: { densityGainRelativePct: number; transientMeanAbsDensityGainRelativePct: number | null; radialRmsDensityErrorGcm3: number | null };
};

const LABEL_KEYS = {
  meanGainPct: 'acceptance.label.meanGainPct',
  worstEndpointPct: 'acceptance.label.worstEndpointPct',
  worstRadialRMSE: 'acceptance.label.worstRadialRMSE',
  worstCarbonPct: 'acceptance.label.worstCarbonPct',
} as const;
type ScorecardMetricKey = keyof typeof LABEL_KEYS;

const STOP_REASON_KEYS: Record<SpeciesStopReason, MessageKey> = {
  converged: 'acceptance.stopReason.converged',
  fixed_completed: 'acceptance.stopReason.fixed_completed',
  max_iterations: 'acceptance.stopReason.max_iterations',
  oscillating: 'acceptance.stopReason.oscillating',
  diverging: 'acceptance.stopReason.diverging',
  non_finite: 'acceptance.stopReason.non_finite',
  no_reaction: 'acceptance.stopReason.no_reaction',
  skipped: 'acceptance.stopReason.skipped',
  cancelled: 'acceptance.stopReason.cancelled',
};

const failedStopReasons = new Set<SpeciesStopReason>([
  'max_iterations',
  'oscillating',
  'diverging',
  'non_finite',
  'cancelled',
]);

const SPECIES_METRIC_KEYS: Record<string, MessageKey> = {
  precursor: 'acceptance.speciesMetric.precursor',
  ethylene: 'acceptance.speciesMetric.ethylene',
  acetylene: 'acceptance.speciesMetric.acetylene',
  pah: 'acceptance.speciesMetric.pah',
  hydrogen: 'acceptance.speciesMetric.hydrogen',
  depositionField: 'acceptance.speciesMetric.depositionField',
  depositionIntegral: 'acceptance.speciesMetric.depositionIntegral',
  depositionRate: 'acceptance.speciesMetric.depositionRate',
};

export const RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION = 0.7;
export const RECOMMENDED_INLET_VELOCITY_MS = 0.45;

export const INLET_VELOCITY_TEMP_BASIS_LABELS: Record<InletVelocityTemperatureBasis, string> = {
  get 'hot-setpoint'() { return t('acceptance.inletTempBasis.hot-setpoint'); },
  get inlet() { return t('acceptance.inletTempBasis.inlet'); },
};

export const INLET_AREA_BASIS_LABELS: Record<InletAreaBasis, string> = {
  get 'open-grid'() { return t('acceptance.inletAreaBasis.open-grid'); },
  get nominal() { return t('acceptance.inletAreaBasis.nominal'); },
};

export const MICROSTRUCTURE_MODEL_LABELS: Record<MicrostructureModel, string> = {
  get legacy() { return t('acceptance.microModel.legacy'); },
  get 'ts-bosanquet'() { return t('acceptance.microModel.ts-bosanquet'); },
  get 'rikvold-stell-ts'() { return t('acceptance.microModel.rikvold-stell-ts'); },
};

export const KINETICS_MODEL_LABELS: Record<KineticsModel, string> = {
  get legacy() { return t('acceptance.kineticsModel.legacy'); },
  get 'm3-lh-saturated'() { return t('acceptance.kineticsModel.m3-lh-saturated'); },
  get 'm3-lh-pathway'() { return t('acceptance.kineticsModel.m3-lh-pathway'); },
};

export const FIBER_ORIENTATION_LABELS: Record<FiberOrientation, string> = {
  get isotropic() { return t('acceptance.fiberOrientation.isotropic'); },
  get 'planar-xy'() { return t('acceptance.fiberOrientation.planar-xy'); },
  get 'axial-y'() { return t('acceptance.fiberOrientation.axial-y'); },
  get 'cylindrical-radial'() { return t('acceptance.fiberOrientation.cylindrical-radial'); },
};

export const THERMAL_BOUNDARY_MODE_LABELS: Record<ThermalBoundaryMode, string> = {
  get legacy() { return t('acceptance.thermalBoundary.legacy'); },
  get 'danckwerts-pid'() { return t('acceptance.thermalBoundary.danckwerts-pid'); },
};

export const SUBSTEP_CONSERVATION_MODE_LABELS: Record<SubstepConservationMode, string> = {
  get 'legacy-frozen'() { return t('acceptance.substepConservation.legacy-frozen'); },
  get 'reconcile-outlet'() { return t('acceptance.substepConservation.reconcile-outlet'); },
  get 'pfr-damped'() { return t('acceptance.substepConservation.pfr-damped'); },
};

export const TEXTURE_DENSITY_MODEL_LABELS: Record<TextureDensityModel, string> = {
  get legacy() { return t('acceptance.textureModel.legacy'); },
  get 'zhang2002-h2-ch4'() { return t('acceptance.textureModel.zhang2002-h2-ch4'); },
};

const BLOCKAGE_KEYS: Record<string, MessageKey> = {
  open: 'acceptance.blockage.open',
  'partially-occluded': 'acceptance.blockage.partially-occluded',
  blocked: 'acceptance.blockage.blocked',
};

export function inletVelocityOnModeSwitch(
  nextMode: InletControlMode,
  currentVelocity: number,
): number | null {
  if (nextMode !== 'velocity') return null;
  if (!Number.isFinite(currentVelocity) || currentVelocity <= 0 || currentVelocity > 50) {
    return RECOMMENDED_INLET_VELOCITY_MS;
  }
  return null;
}

export function speciesRelaxationOnModeSwitch(
  previousMode: SpeciesConvergenceMode,
  nextMode: SpeciesConvergenceMode,
  currentRelaxation: number,
  fixedRelaxation = 1,
): number | null {
  if (nextMode === 'fixed') return fixedRelaxation;
  if (
    previousMode === 'fixed'
    && nextMode === 'adaptive'
    && (!Number.isFinite(currentRelaxation) || Math.abs(currentRelaxation - fixedRelaxation) < 1e-12)
  ) {
    return RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION;
  }
  return null;
}

export function isSpeciesConvergenceFailed(summary?: SpeciesConvergenceSummary | null): boolean {
  return Boolean(summary && (summary.failedSteps > 0 || summary.speciesConverged === false));
}

export function isSpeciesStepFailed(step: SpeciesConvergenceStep): boolean {
  return step.converged === false || failedStopReasons.has(step.stopReason);
}

export function speciesStopReasonLabel(reason?: string | null): string {
  if (!reason) return '—';
  const key = STOP_REASON_KEYS[reason as SpeciesStopReason];
  return key ? t(key) : reason;
}

export function speciesMetricLabel(name?: string | null): string {
  if (!name) return '—';
  const key = SPECIES_METRIC_KEYS[name];
  return key ? t(key) : name;
}

function formatHours(value: number): string {
  return Number.isFinite(value) ? String(Number(value.toFixed(2))) : '—';
}

function formatCompact(value: number): string {
  return Number.isFinite(value) ? String(Number(value.toPrecision(3))) : '—';
}

function formatMetric(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3) return value.toExponential(2);
  return value.toPrecision(3);
}

function formatFixed(value: number | null | undefined, digits: number): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits);
}

function formatPct(value: number | null | undefined, digits = 2, signed = false): string {
  if (value == null || !Number.isFinite(value)) return '—';
  const sign = signed && value > 0 ? '+' : '';
  const body = value !== 0 && Math.abs(value) < 0.01 ? value.toPrecision(2) : value.toFixed(digits);
  return `${sign}${body}%`;
}

function formatFlux(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  return Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3 ? value.toExponential(3) : value.toPrecision(4);
}

export function boundaryAuditSummary(audit?: BoundaryAudit | null, title = t('acceptance.boundary.defaultTitle')): string {
  if (!audit) return '';
  const std = audit.slmStandard;
  const g = audit.geometry;
  const th = audit.thermalState;
  const fv = audit.flowAndVelocity;
  const fc = audit.fluxConservation;
  const tempBasisLabel = INLET_VELOCITY_TEMP_BASIS_LABELS[audit.inletVelocityTemperatureBasis] ?? audit.inletVelocityTemperatureBasis;
  const areaBasisLabel = INLET_AREA_BASIS_LABELS[audit.inletAreaBasis] ?? audit.inletAreaBasis;
  const controlLabel = audit.controlMode === 'velocity'
    ? t('acceptance.boundary.controlVelocity', { tempBasis: tempBasisLabel, areaBasis: areaBasisLabel })
    : t('acceptance.boundary.controlFlow');
  const regionEntries = Object.entries(g.inletRegionCounts ?? {});
  const regionText = regionEntries.length
    ? t('acceptance.boundary.regionWrap', { items: regionEntries.map(([k, v]) => `${k}:${v}`).join(', ') })
    : '';
  const areaWarn = g.openVsNominalAreaPct != null && Math.abs(g.openVsNominalAreaPct) > 15;
  const occlusionWarn = (g.occludedAreaFraction ?? 0) > 0 || g.blockageStatus !== 'open' || g.inletFallbackRelocated;
  const tempWarn = th.inletTempUniform === false;
  const massErrWarn = fc.discreteFlowMassRelErrPct != null && Math.abs(fc.discreteFlowMassRelErrPct) > 0.1;
  const carbonErrWarn = fc.discreteSpeciesCarbonRelErrPct != null && Math.abs(fc.discreteSpeciesCarbonRelErrPct) > 0.1;
  const volDiffWarn = fc.flowVsSpeciesInletVolRelDiffPct != null && Math.abs(fc.flowVsSpeciesInletVolRelDiffPct) > 0.05;
  const tangentialWarn = fc.outletTangentialFlowFractionPct != null && fc.outletTangentialFlowFractionPct > 10;
  const tRange = th.inletTempMinK != null && th.inletTempMaxK != null && Math.abs(th.inletTempMaxK - th.inletTempMinK) > 0.1
    ? ` [${formatFixed(th.inletTempMinK, 1)}–${formatFixed(th.inletTempMaxK, 1)} K]`
    : '';
  const velocityRatio = fv.hotToActualVelocityRatio != null ? ` · ${formatFixed(fv.hotToActualVelocityRatio, 2)}×` : '';
  const nominalHot = fv.hotEquivalentVelocityNominalMs != null
    ? t('acceptance.boundary.nominalHot', { val: formatFixed(fv.hotEquivalentVelocityNominalMs, 4) })
    : '';
  const specifiedNote = fv.specifiedVelocityMs != null
    ? t('acceptance.boundary.specVel', { val: formatFixed(fv.specifiedVelocityMs, 3) })
    : fv.specifiedFlowSlm != null
      ? t('acceptance.boundary.specFlow', { val: formatFixed(fv.specifiedFlowSlm, 4) })
      : '';
  const blockageKey = BLOCKAGE_KEYS[g.blockageStatus];
  const blockageLabel = blockageKey ? t(blockageKey) : g.blockageStatus;
  const warningsHtml = (audit.warnings ?? []).map(w => `<p class="audit-warn">${escapeHtml(w)}</p>`).join('');
  return `<section class="audit-summary boundary-audit">
    <h4>${escapeHtml(title)}</h4>
    <p class="field-hint">${t('acceptance.boundary.stpLine', {
      tempK: formatFixed(std.temperatureK, 2),
      pressKpa: formatFixed(std.pressureKpa, 3),
      rGas: std.gasConstantJMolK,
      vm: formatFixed(std.molarVolumeLPerMol, 5),
      control: escapeHtml(controlLabel),
    })}</p>
    ${warningsHtml}
    <dl class="audit-values">
      <dt>${escapeHtml(t('acceptance.boundary.nominalOpenArea'))}</dt><dd${areaWarn ? ' class="audit-warn"' : ''}>${formatFixed(g.nominalApertureAreaMm2, 2)} / ${formatFixed(g.openGridAreaMm2, 2)} mm²${g.openVsNominalAreaPct != null ? ` (${formatPct(g.openVsNominalAreaPct, 2, true)})` : ''}</dd>
      ${g.nominalApertureBasis ? `<dt>${escapeHtml(t('acceptance.boundary.nominalBasis'))}</dt><dd>${escapeHtml(g.nominalApertureBasis)}</dd>` : ''}
      <dt>${escapeHtml(t('acceptance.boundary.occlusion'))}</dt><dd${occlusionWarn ? ' class="audit-warn"' : ''}>${g.occludedAreaFraction == null ? '—' : `${(g.occludedAreaFraction * 100).toFixed(1)}%`} · ${escapeHtml(blockageLabel)}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.cells'))}</dt><dd>${g.inletCellCount} / ${g.outletCellCount}${escapeHtml(regionText)}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.temp'))}</dt><dd${tempWarn ? ' class="audit-warn"' : ''}>${formatFixed(th.inletTempMeanK, 1)} K / ${formatFixed(th.setpointTempK, 1)} K${audit.isothermal ? escapeHtml(t('acceptance.boundary.isothermalTag')) : ''}${tRange}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.velocity'))}</dt><dd>${formatFixed(fv.actualInletVelocityMs, 4)} / ${formatFixed(fv.hotEquivalentVelocityOpenGridMs, 4)} m/s${escapeHtml(nominalHot)}${velocityRatio}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.effSlm'))}</dt><dd>${formatFixed(fv.effectiveFlowSlm, 4)} SLM${escapeHtml(specifiedNote)}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.massFluxErr'))}</dt><dd${massErrWarn ? ' class="audit-warn"' : ''}>${formatFlux(fc.analyticalMassFlowKgS)} / ${formatFlux(fc.discreteFlowMassInflowKgS)} kg/s (${formatPct(fc.discreteFlowMassRelErrPct, 3, true)})</dd>
      <dt>${escapeHtml(t('acceptance.boundary.carbonFluxErr'))}</dt><dd${carbonErrWarn ? ' class="audit-warn"' : ''}>${formatFlux(fc.analyticalCarbonMolarFlowMolS)} / ${formatFlux(fc.discreteSpeciesCarbonInflowMolS)} mol/s (${formatPct(fc.discreteSpeciesCarbonRelErrPct, 3, true)})</dd>
      <dt>${escapeHtml(t('acceptance.boundary.volDiff'))}</dt><dd${volDiffWarn ? ' class="audit-warn"' : ''}>${formatPct(fc.flowVsSpeciesInletVolRelDiffPct, 3, true)}</dd>
      <dt>${escapeHtml(t('acceptance.boundary.tangential'))}</dt><dd${tangentialWarn ? ' class="audit-warn"' : ''}>${formatPct(fc.outletTangentialFlowFractionPct, 2)}</dd>
    </dl>
  </section>`;
}

export function speciesFailureCallout(summary: SpeciesConvergenceSummary): string {
  const firstHour = summary.firstFailureTimeHours != null
    ? t('acceptance.species.firstHour', { hour: formatHours(summary.firstFailureTimeHours) })
    : '';
  const reason = summary.firstFailureReason ? ` · ${speciesStopReasonLabel(summary.firstFailureReason)}` : '';
  return t('acceptance.species.failureCallout', {
    failed: summary.failedSteps,
    evaluated: summary.evaluatedSteps,
    firstHour,
    reason,
  });
}

export function speciesConvergenceShortStatus(summary?: SpeciesConvergenceSummary | null): string {
  if (!summary) return '';
  if (isSpeciesConvergenceFailed(summary)) return speciesFailureCallout(summary);
  if (summary.mode === 'adaptive') {
    if (summary.speciesConverged === true) {
      return t('acceptance.species.adaptiveOk', { max: summary.maxIterations, total: summary.totalIterations });
    }
    return t('acceptance.species.adaptiveNotEval');
  }
  return t('acceptance.species.fixedSummary', { max: summary.maxIterations, total: summary.totalIterations });
}

export function speciesConvergenceStepTable(steps?: SpeciesConvergenceStep[]): string {
  if (!steps?.length) return '';
  return `<div class="table-wrap" tabindex="0" aria-label="${escapeHtml(t('acceptance.species.tableAria'))}"><table>
    <caption>${escapeHtml(t('acceptance.species.tableCaption'))}</caption>
    <thead><tr><th>${escapeHtml(t('acceptance.species.colStep'))}</th><th>${escapeHtml(t('acceptance.species.colTime'))}</th><th>${escapeHtml(t('acceptance.species.colMode'))}</th><th>${escapeHtml(t('acceptance.species.colIter'))}</th><th>${escapeHtml(t('acceptance.species.colReason'))}</th><th>${escapeHtml(t('acceptance.species.colWorst'))}</th><th>${escapeHtml(t('acceptance.species.colNorm'))}</th><th>${escapeHtml(t('acceptance.species.colDep'))}</th><th>${escapeHtml(t('acceptance.species.colInstCarbon'))}</th></tr></thead>
    <tbody>${steps.map(step => {
      const failed = isSpeciesStepFailed(step);
      return `<tr${failed ? ' class="audit-warn"' : ''}>
        <td>${step.stepIndex}</td>
        <td>${formatHours(step.timeHours)}</td>
        <td>${escapeHtml(step.mode === 'adaptive' ? t('acceptance.species.modeAdaptive') : t('acceptance.species.modeFixed'))}</td>
        <td>${step.iterations}</td>
        <td>${escapeHtml(speciesStopReasonLabel(step.stopReason))}</td>
        <td>${escapeHtml(speciesMetricLabel(step.worstSpecies))}</td>
        <td>${formatMetric(step.updateNorm)}</td>
        <td>${formatMetric(step.depositionChange)}</td>
        <td>${step.instantaneousCarbonImbalancePct == null ? '—' : step.instantaneousCarbonImbalancePct.toPrecision(3)}</td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>`;
}

export type Matrix = {
  quantitativeCases: Benchmark[];
  li2008Source?: TransferSource;
  li2008Transfer?: {
    source: TransferSource;
    macroSteps: number;
    boundary?: keyof typeof liBoundaries;
    minIterations?: number;
    speciesConvergenceMode?: SpeciesConvergenceMode;
    speciesRtol?: number;
    speciesMaxIterations?: number;
    speciesRelaxation?: number;
    microstructureModel?: MicrostructureModel;
    kineticsModel?: KineticsModel;
    fiberOrientation?: FiberOrientation;
    thermalBoundaryMode?: ThermalBoundaryMode;
    substepConservationMode?: SubstepConservationMode;
    textureDensityModel?: TextureDensityModel;
    textureDensityCoupling?: boolean;
    molarExpansionFlow?: boolean;
    cases: {
      fiberVolumeFractionPct: number;
      flowSLM?: number;
      inletAreaMm2?: number;
      hotEquivalentVelocityMS?: number;
      speciesIterations?: number;
      speciesConvergence?: SpeciesConvergenceSummary | null;
      speciesConvergenceSteps?: SpeciesConvergenceStep[];
      boundaryAudit?: BoundaryAudit;
      audit?: Partial<Audit> & Pick<Audit, 'carbonImbalancePct' | 'carbonLimitPct'>;
      curve: Comparison;
      profiles: (Comparison & { timeHours: number })[];
    }[];
  } | null;
  contextualPapers?: {
    paper: string;
    doi?: string;
    use: string;
    sourceLocation?: string;
    observations?: unknown[];
  }[];
  hydrogenSiteSaturation?: SiteSaturation;
  inletControlMode?: InletControlMode;
  microstructureModel?: MicrostructureModel;
  kineticsModel?: KineticsModel;
  fiberOrientation?: FiberOrientation;
  thermalBoundaryMode?: ThermalBoundaryMode;
  substepConservationMode?: SubstepConservationMode;
  textureDensityModel?: TextureDensityModel;
  textureDensityCoupling?: boolean;
  molarExpansionFlow?: boolean;
  speciesConvergenceMode?: SpeciesConvergenceMode;
  speciesRtol?: number;
  speciesMaxIterations?: number;
  speciesRelaxation?: number;
  interpretation?: string;
  developmentMetrics?: Record<ScorecardMetricKey, Metric> | null;
  scorecard?: { protocol: string; metrics: Record<ScorecardMetricKey, Metric> } | null;
};

const SITE_MODEL_ENTRIES: [SiteSaturation, MessageKey][] = [
  [false, 'acceptance.siteModel.false'],
  [true, 'acceptance.siteModel.true'],
  ['local', 'acceptance.siteModel.local'],
];

export function siteModelOptions(selected: SiteSaturation = false): string {
  return SITE_MODEL_ENTRIES.map(([value, key]) =>
    `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(t(key))}</option>`).join('');
}

export function parseSiteModel(value: string): SiteSaturation {
  const model = SITE_MODEL_ENTRIES.find(([mode]) => String(mode) === value);
  if (!model) throw new Error(t('acceptance.parseErr.site'));
  return model[0];
}

export function microstructureModelOptions(selected: MicrostructureModel = 'legacy'): string {
  return (Object.entries(MICROSTRUCTURE_MODEL_LABELS) as [MicrostructureModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseMicrostructureModel(value: string): MicrostructureModel {
  if (Object.hasOwn(MICROSTRUCTURE_MODEL_LABELS, value)) return value as MicrostructureModel;
  throw new Error(t('acceptance.parseErr.micro'));
}

export function kineticsModelOptions(selected: KineticsModel = 'legacy'): string {
  return (Object.entries(KINETICS_MODEL_LABELS) as [KineticsModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseKineticsModel(value: string): KineticsModel {
  if (Object.hasOwn(KINETICS_MODEL_LABELS, value)) return value as KineticsModel;
  throw new Error(t('acceptance.parseErr.kinetics'));
}

export function fiberOrientationOptions(selected: FiberOrientation = 'isotropic'): string {
  return (Object.entries(FIBER_ORIENTATION_LABELS) as [FiberOrientation, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseFiberOrientation(value: string): FiberOrientation {
  if (Object.hasOwn(FIBER_ORIENTATION_LABELS, value)) return value as FiberOrientation;
  throw new Error(t('acceptance.parseErr.fiber'));
}

export function thermalBoundaryModeOptions(selected: ThermalBoundaryMode = 'legacy'): string {
  return (Object.entries(THERMAL_BOUNDARY_MODE_LABELS) as [ThermalBoundaryMode, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseThermalBoundaryMode(value: string): ThermalBoundaryMode {
  if (Object.hasOwn(THERMAL_BOUNDARY_MODE_LABELS, value)) return value as ThermalBoundaryMode;
  throw new Error(t('acceptance.parseErr.thermalBoundary'));
}

export function substepConservationModeOptions(selected: SubstepConservationMode = 'legacy-frozen'): string {
  return (Object.entries(SUBSTEP_CONSERVATION_MODE_LABELS) as [SubstepConservationMode, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseSubstepConservationMode(value: string): SubstepConservationMode {
  if (Object.hasOwn(SUBSTEP_CONSERVATION_MODE_LABELS, value)) return value as SubstepConservationMode;
  throw new Error(t('acceptance.parseErr.substepConservation'));
}

export function textureDensityModelOptions(selected: TextureDensityModel = 'legacy'): string {
  return (Object.entries(TEXTURE_DENSITY_MODEL_LABELS) as [TextureDensityModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseTextureDensityModel(value: string): TextureDensityModel {
  if (Object.hasOwn(TEXTURE_DENSITY_MODEL_LABELS, value)) return value as TextureDensityModel;
  throw new Error(t('acceptance.parseErr.textureModel'));
}

function radialTable(points?: RadialPoint[]): string {
  if (!points?.length) return '';
  const signed = (value: number) => `${value > 0 ? '+' : ''}${value.toFixed(3)}`;
  const inner = points[0], outer = points[points.length - 1];
  return `<table class="radial-table">
    <caption>${escapeHtml(t('acceptance.radial.caption'))}</caption>
    <thead><tr><th>${escapeHtml(t('acceptance.radial.colRadius'))}</th><th>${escapeHtml(t('acceptance.radial.colPaper'))}</th><th>${escapeHtml(t('acceptance.radial.colPred'))}</th><th>${escapeHtml(t('acceptance.radial.colErr'))}</th></tr></thead>
    <tbody>${points.map(p => `<tr><th scope="row">${p.radiusMm.toFixed(1)} mm</th>
      <td>${p.targetDensityGcm3.toFixed(3)}</td><td>${p.predictedDensityGcm3.toFixed(3)}</td>
      <td>${signed(p.densityErrorGcm3)}</td></tr>`).join('')}</tbody>
    ${points.length > 1 ? `<tfoot><tr><th scope="row">${escapeHtml(t('acceptance.radial.innerMinusOuter'))}</th>
      <td>${signed(inner.targetDensityGcm3 - outer.targetDensityGcm3)}</td>
      <td>${signed(inner.predictedDensityGcm3 - outer.predictedDensityGcm3)}</td>
      <td>${signed(inner.densityErrorGcm3 - outer.densityErrorGcm3)}</td></tr></tfoot>` : ''}
  </table>`;
}

export function carbonStatus(audit?: Audit): string {
  if (audit?.carbonImbalancePct == null) return t('acceptance.carbon.noData');
  const pct = audit.carbonImbalancePct;
  if (audit.carbonLimitPct == null) return t('acceptance.carbon.imbalance', { pct: pct.toPrecision(3) });
  return t('acceptance.carbon.statusWithLimit', {
    pct: pct.toPrecision(3),
    status: pct <= audit.carbonLimitPct ? t('acceptance.carbon.pass') : t('acceptance.carbon.fail'),
  });
}

export function auditSummary(audit?: Audit): string {
  if (!audit) return '';
  const carbonFailed = audit.carbonImbalancePct != null && audit.carbonLimitPct != null
    && audit.carbonImbalancePct > audit.carbonLimitPct;
  const instPct = audit.maxInstantaneousCarbonImbalancePct;
  const instFailed = instPct != null && audit.carbonLimitPct != null && instPct > audit.carbonLimitPct;
  const speciesConv = audit.speciesConvergence ?? null;
  const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
  const limitSuffix = audit.carbonLimitPct == null ? '' : t('acceptance.audit.limitSuffix', { limit: audit.carbonLimitPct });
  const carbonLine = speciesFailed
    ? audit.carbonImbalancePct == null
      ? t('acceptance.audit.noCumFail')
      : t('acceptance.audit.cumCarbonFail', {
        pct: audit.carbonImbalancePct.toPrecision(3),
        detail: carbonFailed ? t('acceptance.audit.cumFailExceeded') : t('acceptance.audit.cumFailUnconv'),
        limit: limitSuffix,
      })
    : `${carbonStatus(audit)}${limitSuffix}`;
  const energyDefect = audit.maxAbsEnergyEquationDefectW == null
    ? t('acceptance.audit.isothermalDash')
    : `${audit.maxAbsEnergyEquationDefectW.toPrecision(3)} W`;
  return `<section class="audit-summary">
    <h3>${escapeHtml(t('acceptance.audit.title'))}</h3>
    ${speciesFailed && speciesConv ? `<p class="audit-warn">${escapeHtml(speciesFailureCallout(speciesConv))}</p>` : ''}
    <p class="${carbonFailed || speciesFailed ? 'audit-warn' : ''}">${escapeHtml(carbonLine)}</p>
    ${!speciesFailed && speciesConv
      ? `<p>${escapeHtml(speciesConvergenceShortStatus(speciesConv))}${speciesConv.mode === 'adaptive'
        ? escapeHtml(t('acceptance.audit.adaptiveParams', { rtol: formatCompact(speciesConv.rtol), limit: speciesConv.maxIterationsLimit })) : ''}</p>` : ''}
    <dl class="audit-values">
      <dt>${escapeHtml(t('acceptance.audit.dtCumCarbon'))}</dt><dd>${audit.carbonImbalanceG.toPrecision(4)} g${audit.carbonImbalancePct != null ? ` (${audit.carbonImbalancePct.toPrecision(3)}%)` : ''}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtInstCarbon'))}</dt><dd${instFailed ? ' class="audit-warn"' : ''}>${instPct == null ? '—' : `${instPct.toPrecision(3)}%`}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtFlow'))}</dt><dd>${audit.maxFlowImbalancePct.toPrecision(3)}%</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtSolid'))}</dt><dd>${audit.solidInventoryDefectG.toPrecision(3)} g</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtEnergy'))}</dt><dd>${escapeHtml(energyDefect)}</dd>
      ${audit.molarExpansionRatio != null && Number.isFinite(audit.molarExpansionRatio)
        ? `<dt>${escapeHtml(t('acceptance.audit.dtMolarExpRatio'))}</dt><dd>${audit.molarExpansionRatio.toFixed(4)}×</dd>` : ''}
      ${audit.feltCSumOverCIdeal != null && Number.isFinite(audit.feltCSumOverCIdeal)
        ? `<dt>${escapeHtml(t('acceptance.audit.dtFeltCSum'))}</dt><dd>${audit.feltCSumOverCIdeal.toFixed(4)}</dd>` : ''}
      ${speciesConv ? `
      <dt>${escapeHtml(t('acceptance.audit.dtSpeciesMode'))}</dt><dd>${escapeHtml(speciesConv.mode === 'adaptive'
        ? t('acceptance.audit.adaptiveVal', { rtol: formatCompact(speciesConv.rtol), relax: formatCompact(speciesConv.relaxation) })
        : t('acceptance.audit.fixedVal'))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtSpeciesIter'))}</dt><dd>${escapeHtml(t('acceptance.audit.iterCount', { max: speciesConv.maxIterations, total: speciesConv.totalIterations }))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtWorstSpecies'))}</dt><dd>${escapeHtml(speciesMetricLabel(speciesConv.worstSpecies))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtMaxNorm'))}</dt><dd${speciesFailed ? ' class="audit-warn"' : ''}>${formatMetric(speciesConv.maxUpdateNorm)}</dd>
      ${speciesFailed ? `
      <dt>${escapeHtml(t('acceptance.audit.dtFailedSteps'))}</dt><dd class="audit-warn">${escapeHtml(t('acceptance.audit.stepsCount', { failed: speciesConv.failedSteps, evaluated: speciesConv.evaluatedSteps }))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtFirstFail'))}</dt><dd class="audit-warn">${speciesConv.firstFailureTimeHours == null ? '—' : `${formatHours(speciesConv.firstFailureTimeHours)} h`} · ${escapeHtml(speciesStopReasonLabel(speciesConv.firstFailureReason))}</dd>` : ''}` : ''}
    </dl>
    ${carbonFailed || instFailed ? `<p>${escapeHtml(t('acceptance.audit.carbonAdvice'))}</p>` : ''}
    ${speciesFailed ? `<p class="audit-warn">${escapeHtml(t('acceptance.audit.speciesAdvice'))}</p>` : ''}
  </section>`;
}

function scorecard(score: NonNullable<Matrix['scorecard']>, hasNumericalFailure = false): string {
  const keys = Object.keys(LABEL_KEYS) as ScorecardMetricKey[];
  const passed = keys.filter(k => score.metrics[k].passed === true).length;
  return `<div class="score-header"><strong>${escapeHtml(t('acceptance.score.header', { protocol: score.protocol }))}</strong>${hasNumericalFailure
    ? `<span class="audit-warn">${escapeHtml(t('acceptance.score.unconvWarn'))}</span>`
    : `<span>${escapeHtml(t('acceptance.score.passed', { passed, total: keys.length }))}</span>`}</div>
    <div class="score-grid">${keys.map(key => {
      const metric = score.metrics[key];
      const unit = key === 'worstRadialRMSE' ? ' g/cm³' : '%';
      const state = metric.passed == null ? 'unknown'
        : metric.passed ? (hasNumericalFailure ? 'unknown' : 'pass') : 'fail';
      const statusText = metric.passed == null
        ? t('acceptance.score.missing')
        : metric.passed
          ? (hasNumericalFailure ? t('acceptance.score.passBlocked') : t('acceptance.score.pass'))
          : t('acceptance.score.fail');
      return `<div class="score-cell" data-state="${state}">
        <span>${escapeHtml(t(LABEL_KEYS[key]))}</span>
        <strong>${metric.value == null ? '—' : metric.value.toFixed(key === 'worstRadialRMSE' ? 3 : 2) + unit}</strong>
        <span>${escapeHtml(statusText)} · ≤ ${metric.limit}${unit}</span>
        <small>${escapeHtml(t('acceptance.score.stretch', { stretch: metric.stretch, unit }))}</small>
      </div>`;
    }).join('')}</div>`;
}

function transferTable(catalog: Matrix, run?: Matrix): string {
  const result = run?.li2008Transfer;
  const source = result?.source ?? catalog.li2008Source;
  if (!source) return '';
  const port = result?.cases[0];
  const signed = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(4)}`;
  const transferAdaptive = result?.speciesConvergenceMode === 'adaptive'
    || Boolean(result?.cases.some(row => row.speciesConvergence?.mode === 'adaptive' || row.audit?.speciesConvergence?.mode === 'adaptive'));
  const transferMicro = result?.microstructureModel ?? run?.microstructureModel;
  const transferKinetics = result?.kineticsModel ?? run?.kineticsModel;
  const transferOrientation = result?.fiberOrientation ?? run?.fiberOrientation;
  const transferThermal = result?.thermalBoundaryMode ?? run?.thermalBoundaryMode;
  const transferSubstep = result?.substepConservationMode ?? run?.substepConservationMode;
  const transferTextureModel = result?.textureDensityModel ?? run?.textureDensityModel;
  const transferTextureCoupling = Boolean(result?.textureDensityCoupling ?? run?.textureDensityCoupling);
  const transferMolarExpansion = Boolean(result?.molarExpansionFlow ?? run?.molarExpansionFlow);
  const m3TransferParts = [
    transferMicro && transferMicro !== 'legacy'
      && t('acceptance.transfer.m3Micro', { label: MICROSTRUCTURE_MODEL_LABELS[transferMicro] ?? transferMicro }),
    transferKinetics && transferKinetics !== 'legacy'
      && t('acceptance.transfer.m3Kinetics', { label: KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics }),
    transferOrientation && transferOrientation !== 'isotropic'
      && t('acceptance.transfer.m3Fiber', { label: FIBER_ORIENTATION_LABELS[transferOrientation] ?? transferOrientation, code: transferOrientation }),
  ].filter(Boolean) as string[];
  const m4TransferParts = [
    transferThermal && transferThermal !== 'legacy'
      && t('acceptance.transfer.m4Thermal', { label: THERMAL_BOUNDARY_MODE_LABELS[transferThermal] ?? transferThermal }),
    transferSubstep && transferSubstep !== 'legacy-frozen'
      && t('acceptance.transfer.m4Substep', { label: SUBSTEP_CONSERVATION_MODE_LABELS[transferSubstep] ?? transferSubstep }),
    transferTextureModel && transferTextureModel !== 'legacy'
      && t('acceptance.transfer.m4TextureModel', { label: TEXTURE_DENSITY_MODEL_LABELS[transferTextureModel] ?? transferTextureModel }),
    (!transferTextureModel || transferTextureModel === 'legacy') && transferTextureCoupling
      && t('acceptance.transfer.m4TextureCoupling'),
    transferMolarExpansion && t('acceptance.transfer.m4MolarExpansion'),
  ].filter(Boolean) as string[];
  const iterSummary = (() => {
    if (!result) return '';
    if (!transferAdaptive) {
      return port?.speciesIterations ? t('acceptance.transfer.iterFixed', { iter: port.speciesIterations }) : '';
    }
    const maxIter = Math.max(0, ...result.cases.map(row =>
      row.speciesConvergence?.maxIterations ?? row.audit?.speciesConvergence?.maxIterations ?? row.speciesIterations ?? 0));
    const totalIter = result.cases.reduce((sum, row) =>
      sum + (row.speciesConvergence?.totalIterations ?? row.audit?.speciesConvergence?.totalIterations ?? 0), 0);
    if (totalIter > 0) return t('acceptance.transfer.iterAdaptiveBoth', { max: maxIter, total: totalIter });
    if (maxIter > 0) return t('acceptance.transfer.iterAdaptiveMax', { max: maxIter });
    return t('acceptance.transfer.iterAdaptiveTrial');
  })();
  const comparison = (label: string, group: Comparison, failed = false) => `<details class="case-row">
    <summary><span>${escapeHtml(t('acceptance.transfer.pointsLabel', { label, count: group.points.length }))}</span>${failed ? `<span class="audit-warn">${escapeHtml(t('acceptance.transfer.unconvBadge'))}</span>` : ''}<b>${group.rmseGcm3.toFixed(3)}</b></summary>
    ${group.topMinusBottom ? `<p class="field-hint">${escapeHtml(t('acceptance.transfer.topMinusBottom', {
      exp: signed(group.topMinusBottom.targetGcm3),
      pred: signed(group.topMinusBottom.predictedGcm3),
    }))}</p>` : ''}
    <table class="radial-table">
      <caption>${escapeHtml(t('acceptance.transfer.maxAbsErr', { val: group.maxAbsErrorGcm3.toFixed(3) }))}</caption>
      <thead><tr><th>${escapeHtml(t('acceptance.transfer.colTimePos'))}</th><th>${escapeHtml(t('acceptance.transfer.colExp'))}</th><th>${escapeHtml(t('acceptance.transfer.colPred'))}</th></tr></thead>
      <tbody>${group.points.map(p => `<tr><th scope="row">${escapeHtml(p.timeHours != null ? `${Number(p.timeHours)} h`
        : t('acceptance.transfer.slicePos', { layer: Number(p.layer), depth: Number(p.depthMm) }))}</th>
        <td>${p.targetDensityGcm3.toFixed(3)}</td><td>${p.predictedDensityGcm3.toFixed(3)}</td></tr>`).join('')}</tbody>
    </table></details>`;
  return `<section><h4>${escapeHtml(t('acceptance.transfer.title'))}</h4>
    <p class="field-hint">${escapeHtml(source.paper)} · DOI ${escapeHtml(source.doi)}<br>${escapeHtml(source.knownGap)}</p>
    ${result ? `<p class="field-hint">${escapeHtml(liBoundaries[result.boundary ?? 'proxy'])}
      ${port?.flowSLM != null && port.inletAreaMm2 != null && port.hotEquivalentVelocityMS != null
        ? `<br>${escapeHtml(t('acceptance.transfer.portLine', {
          slm: port.flowSLM.toFixed(4),
          area: port.inletAreaMm2.toFixed(1),
          vel: port.hotEquivalentVelocityMS.toFixed(3),
        }))}` : ''}
      ${transferAdaptive && (result.speciesRtol != null || result.speciesMaxIterations != null || result.speciesRelaxation != null)
        ? `<br>${escapeHtml(t('acceptance.transfer.adaptiveLine', {
          rtol: formatCompact(result.speciesRtol ?? 1e-3),
          limit: result.speciesMaxIterations ?? 40,
          relax: formatCompact(result.speciesRelaxation ?? 1),
        }))}` : ''}
      ${m3TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m3Config', { parts: m3TransferParts.join(' · ') }))}` : ''}
      ${m4TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m4Config', { parts: m4TransferParts.join(' · ') }))}` : ''}</p>
      <div class="score-header"><span>${escapeHtml(t('acceptance.transfer.scoreHeader', { steps: result.macroSteps, iter: iterSummary }))}</span><span>RMSE (g/cm³)</span></div>
      ${result.cases.map(row => {
        const pct = row.audit?.carbonImbalancePct, limit = row.audit?.carbonLimitPct;
        const instPct = row.audit?.maxInstantaneousCarbonImbalancePct;
        const label = `${row.fiberVolumeFractionPct.toFixed(1)}%`;
        const speciesConv = row.speciesConvergence ?? row.audit?.speciesConvergence ?? null;
        const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
        const carbonWarn = pct != null && limit != null && pct > limit
          ? `<p class="audit-warn">${escapeHtml(t('acceptance.transfer.carbonWarn', { label, pct: pct.toFixed(3), limit }))}</p>` : '';
        const instWarn = instPct != null && limit != null && instPct > limit
          ? `<p class="audit-warn">${escapeHtml(t('acceptance.transfer.instWarn', { label, pct: instPct.toFixed(3), limit }))}</p>` : '';
        const speciesBanner = speciesFailed && speciesConv
          ? `<p class="audit-warn">${escapeHtml(t('acceptance.transfer.speciesWarn', {
            label,
            callout: speciesFailureCallout(speciesConv),
            max: speciesConv.maxIterations,
            total: speciesConv.totalIterations,
          }))}</p>`
          : transferAdaptive && speciesConv
            ? `<p class="field-hint">${escapeHtml(label)} ${escapeHtml(speciesConvergenceShortStatus(speciesConv))}${speciesConv.maxUpdateNorm != null ? escapeHtml(t('acceptance.transfer.maxNorm', { val: formatMetric(speciesConv.maxUpdateNorm) })) : ''}</p>`
            : '';
        const boundaryDetails = row.boundaryAudit
          ? `<details class="case-row"><summary><span>${escapeHtml(t('acceptance.transfer.boundarySummary', { label }))}</span>${row.boundaryAudit.warnings?.length ? `<span class="audit-warn">${escapeHtml(t('acceptance.transfer.boundaryWarns', { count: row.boundaryAudit.warnings.length }))}</span>` : `<b>${escapeHtml(t('acceptance.transfer.boundaryOk'))}</b>`}</summary>${boundaryAuditSummary(row.boundaryAudit, t('acceptance.transfer.boundaryTitle', { label }))}</details>`
          : '';
        return speciesBanner + carbonWarn + instWarn + comparison(t('acceptance.transfer.meanDensity', { label }), row.curve, speciesFailed)
          + row.profiles.map(group => comparison(t('acceptance.transfer.profileLabel', { label, hours: Number(group.timeHours) }), group, speciesFailed)).join('')
          + boundaryDetails;
      }).join('')}`
      : `<p class="field-hint">${escapeHtml(t('acceptance.transfer.prompt'))}</p>`}
  </section>`;
}

export function validationTable(catalog: Matrix, run?: Matrix, grid?: string): string {
  const cases = catalog.quantitativeCases;
  const sources = new Set(cases.map(row => row.paper).filter(Boolean));
  const radialCount = cases.reduce((n, row) => n + (row.target.radialDensityGcm3?.length ?? 0), 0);
  const references = catalog.contextualPapers ?? [];
  const isSiteTrial = Boolean(run?.hydrogenSiteSaturation);
  const isAdaptive = run?.speciesConvergenceMode === 'adaptive';
  const isVelocityTrial = run?.inletControlMode === 'velocity';
  const isMicroTrial = Boolean(run?.microstructureModel && run.microstructureModel !== 'legacy');
  const isKineticsTrial = Boolean(run?.kineticsModel && run.kineticsModel !== 'legacy');
  const isOrientationTrial = Boolean(run?.fiberOrientation && run.fiberOrientation !== 'isotropic');
  const isThermalTrial = Boolean(run?.thermalBoundaryMode && run.thermalBoundaryMode !== 'legacy');
  const isSubstepTrial = Boolean(run?.substepConservationMode && run.substepConservationMode !== 'legacy-frozen');
  const isTextureModelTrial = Boolean(run?.textureDensityModel && run.textureDensityModel !== 'legacy');
  const isTextureCouplingTrial = Boolean(run?.textureDensityCoupling);
  const isMolarExpansionTrial = Boolean(run?.molarExpansionFlow);
  const isTrial = isSiteTrial || isAdaptive || isVelocityTrial || isMicroTrial || isKineticsTrial || isOrientationTrial
    || isThermalTrial || isSubstepTrial || isTextureModelTrial || isTextureCouplingTrial || isMolarExpansionTrial;
  const trialParts = [
    isSiteTrial && t('acceptance.val.trialPartSite'),
    isAdaptive && t('acceptance.val.trialPartAdaptive'),
    isVelocityTrial && t('acceptance.val.trialPartVelocity'),
    isMicroTrial && t('acceptance.val.trialPartMicro', { model: run!.microstructureModel! }),
    isKineticsTrial && t('acceptance.val.trialPartKinetics', { model: run!.kineticsModel! }),
    isOrientationTrial && t('acceptance.val.trialPartFiber', { orient: run!.fiberOrientation! }),
    isThermalTrial && t('acceptance.val.trialPartThermal', { mode: run!.thermalBoundaryMode! }),
    isSubstepTrial && t('acceptance.val.trialPartSubstep', { mode: run!.substepConservationMode! }),
    isTextureModelTrial && t('acceptance.val.trialPartTextureModel', { model: run!.textureDensityModel! }),
    !isTextureModelTrial && isTextureCouplingTrial && t('acceptance.val.trialPartTextureCoupling'),
    isMolarExpansionTrial && t('acceptance.val.trialPartMolarExpansion'),
  ].filter(Boolean) as string[];
  const trialProtocol = trialParts.length ? t('acceptance.val.trialProtocol', { parts: trialParts.join(' + ') }) : '';
  const score = isTrial
    ? run?.developmentMetrics && { protocol: trialProtocol, metrics: run.developmentMetrics }
    : run?.scorecard;
  const failedCaseCount = (run?.quantitativeCases ?? []).filter(row =>
    isSpeciesConvergenceFailed(row.prediction?.audit?.speciesConvergence)).length;
  const trial = run?.hydrogenSiteSaturation === 'local'
    ? t('acceptance.val.trialSiteLocal')
    : t('acceptance.val.trialSiteFeed');
  return `${isSiteTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerSite', { trial }))}</p>` : ''}
    ${isMicroTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerMicro', { label: MICROSTRUCTURE_MODEL_LABELS[run!.microstructureModel!] ?? run!.microstructureModel! }))}</p>` : ''}
    ${isKineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerKinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isOrientationTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerFiber', { label: FIBER_ORIENTATION_LABELS[run!.fiberOrientation!] ?? run!.fiberOrientation!, code: run!.fiberOrientation! }))}</p>` : ''}
    ${isThermalTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerThermal', { label: THERMAL_BOUNDARY_MODE_LABELS[run!.thermalBoundaryMode!] ?? run!.thermalBoundaryMode! }))}</p>` : ''}
    ${isSubstepTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerSubstep', { label: SUBSTEP_CONSERVATION_MODE_LABELS[run!.substepConservationMode!] ?? run!.substepConservationMode! }))}</p>` : ''}
    ${isTextureModelTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerTextureModel', { label: TEXTURE_DENSITY_MODEL_LABELS[run!.textureDensityModel!] ?? run!.textureDensityModel! }))}</p>` : ''}
    ${!isTextureModelTrial && isTextureCouplingTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerTextureCoupling'))}</p>` : ''}
    ${isMolarExpansionTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerMolarExpansion'))}</p>` : ''}
    ${isAdaptive ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerAdaptive', { rtol: formatCompact(run?.speciesRtol ?? 1e-3), max: run?.speciesMaxIterations ?? 40, relax: formatCompact(run?.speciesRelaxation ?? 1) }))}</p>` : ''}
    ${isVelocityTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerVelocity'))}</p>` : ''}
    ${failedCaseCount > 0 ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerFailedCases', { count: failedCaseCount }))}</p>` : ''}
    ${score ? scorecard(score, failedCaseCount > 0) : `<p class="field-hint">${escapeHtml(run ? t('acceptance.val.nonStdGrid', { grid: grid ?? '' }) : t('acceptance.val.runStdPrompt'))}</p>`}
    <p class="field-hint">${escapeHtml(t('acceptance.val.coverage', {
      sources: sources.size ? t('acceptance.val.coverageSources', { count: sources.size }) : '',
      cases: cases.length,
      radials: radialCount,
    }))}</p>
    <p class="field-hint">${escapeHtml(t('acceptance.val.methodNote'))}</p>
    <div class="score-header"><span>${escapeHtml(t('acceptance.val.listHeaderLeft'))}</span><span>${escapeHtml(t('acceptance.val.listHeaderRight'))}</span></div>
    <div class="case-list">${cases.map(row => {
      const measured = run?.quantitativeCases.find(r => r.id === row.id);
      const error = measured?.error;
      const audit = measured?.prediction?.audit;
      const speciesConv = audit?.speciesConvergence ?? null;
      const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
      const radial = error?.radialRmsDensityErrorGcm3;
      const transient = error?.transientMeanAbsDensityGainRelativePct;
      const gain = error?.densityGainRelativePct;
      const format = (value?: number | null) => {
        if (value == null) return '—';
        return `${value !== 0 && Math.abs(value) < 0.01 ? value.toPrecision(2) : value.toFixed(2)}%`;
      };
      const values = score?.metrics;
      const failures = values ? [
        gain != null && Math.abs(gain) > values.worstEndpointPct.limit && t('acceptance.val.failEndpoint'),
        radial != null && radial > values.worstRadialRMSE.limit && t('acceptance.val.failRadial'),
        (audit?.carbonImbalancePct ?? 0) > values.worstCarbonPct.limit && t('acceptance.val.failCarbon'),
      ].filter(Boolean) as string[] : [];
      return `<details class="case-row"><summary><span>${escapeHtml(row.id)}</span>
        ${speciesFailed ? `<span class="audit-warn">${escapeHtml(t('acceptance.transfer.unconvBadge'))}</span>` : ''}
        ${failures.length ? `<span class="audit-warn">${escapeHtml(t('acceptance.val.exceededBadge', { items: failures.join(' / ') }))}</span>` : ''}
        <b>${format(gain)}</b></summary>
        ${speciesFailed && speciesConv ? `<p class="audit-warn">${escapeHtml(speciesFailureCallout(speciesConv))}</p>` : ''}
        <dl class="audit-values">
          <dt>${escapeHtml(t('acceptance.val.dtEndpoint'))}</dt><dd>${format(gain)}</dd>
          ${row.target.transientDensityGcm3?.length ? `<dt>${escapeHtml(t('acceptance.val.dtCurve'))}</dt><dd>${format(transient)}</dd>` : ''}
          ${row.target.radialDensityGcm3?.length ? `<dt>${escapeHtml(t('acceptance.val.dtRadial'))}</dt><dd>${radial == null ? '—' : `${radial.toFixed(3)} g/cm³`}</dd>` : ''}
          <dt>${escapeHtml(t('acceptance.val.dtPorosity'))}</dt><dd>${format(row.target.finalTotalPorosityPct)} / ${format(measured?.prediction?.finalPorosityPct)}</dd>
          <dt>${escapeHtml(t('acceptance.val.dtCarbon'))}</dt><dd>${format(audit?.carbonImbalancePct)}</dd>
          ${audit?.maxInstantaneousCarbonImbalancePct !== undefined ? `<dt>${escapeHtml(t('acceptance.val.dtInstCarbon'))}</dt><dd>${format(audit.maxInstantaneousCarbonImbalancePct)}</dd>` : ''}
          ${speciesConv ? `
          <dt>${escapeHtml(t('acceptance.val.dtSpeciesConv'))}</dt><dd${speciesFailed ? ' class="audit-warn"' : ''}>${escapeHtml(speciesConvergenceShortStatus(speciesConv))}</dd>
          <dt>${escapeHtml(t('acceptance.audit.dtSpeciesIter'))}</dt><dd>${escapeHtml(t('acceptance.audit.iterCount', { max: speciesConv.maxIterations, total: speciesConv.totalIterations }))}</dd>
          ${speciesConv.maxUpdateNorm != null ? `<dt>${escapeHtml(t('acceptance.audit.dtMaxNorm'))}</dt><dd>${formatMetric(speciesConv.maxUpdateNorm)}</dd>` : ''}` : ''}
        </dl>${boundaryAuditSummary(measured?.prediction?.boundaryAudit)}${radialTable(measured?.prediction?.radialDensityProfile)}<p>${escapeHtml(row.knownGap)}</p></details>`;
    }).join('')}</div>
    ${transferTable(catalog, run)}
    ${references.length ? `<details><summary>${escapeHtml(t('acceptance.val.suppSummary', { count: references.length }))}</summary>
      ${references.map(ref => `<p><b>${escapeHtml(ref.paper)}</b>
        ${ref.observations?.length ? escapeHtml(t('acceptance.val.obsCount', { count: ref.observations.length })) : ''}
        ${ref.doi ? `<br>DOI ${escapeHtml(ref.doi)}` : ''}
        <br>${escapeHtml(ref.sourceLocation ?? '')} ${escapeHtml(ref.use)}</p>`).join('')}
      <p class="field-hint">${escapeHtml(t('acceptance.val.suppHint'))}</p>
    </details>` : ''}`;
}

export interface BlindCatalogDataset {
  sourceId: string;
  paper?: string;
  title?: string;
  doi?: string;
  lab?: string;
  furnace?: string;
  specimens?: string | string[] | number;
  material?: string;
  fixture?: string;
  gasBasis?: string;
  tpHistory?: string;
  measurementMethod?: string;
  uncertainty?: string;
  digitizedFlag?: boolean;
  missingItems?: string | string[];
  duplicateCheck?: string;
  split?: string;
  caseCount?: number;
  cases?: unknown[];
}

export function normalizeBlindCatalog(raw: unknown): BlindCatalogDataset[] {
  if (Array.isArray(raw)) return raw as BlindCatalogDataset[];
  if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj.datasets)) return obj.datasets as BlindCatalogDataset[];
    if (Array.isArray(obj.catalog)) return obj.catalog as BlindCatalogDataset[];
    if (Array.isArray(obj.items)) return obj.items as BlindCatalogDataset[];
  }
  return [];
}

function formatBlindField(value: unknown): string {
  if (value == null) return '';
  if (typeof value === 'string') return value.trim();
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (Array.isArray(value)) return value.map(formatBlindField).filter(Boolean).join(', ');
  if (typeof value === 'object') {
    return Object.entries(value as Record<string, unknown>)
      .map(([k, v]) => `${k}: ${formatBlindField(v)}`)
      .filter(Boolean)
      .join('; ');
  }
  return '';
}

export function blindCatalogSummary(
  datasets: BlindCatalogDataset[] | null | undefined,
  state: 'idle' | 'loading' | 'loaded' | 'offline',
): string {
  if (state === 'loading') return `<p class="field-hint">${escapeHtml(t('acceptance.blind.loading'))}</p>`;
  if (state === 'offline') return `<p class="field-hint">${escapeHtml(t('acceptance.blind.offline'))}</p>`;
  if (state === 'idle') return '';
  if (!datasets?.length) return `<p class="field-hint">${escapeHtml(t('acceptance.blind.empty'))}</p>`;
  return `<p class="field-hint">${escapeHtml(t('acceptance.blind.count', { count: datasets.length }))}</p>
    <div class="case-list">${datasets.map(ds => {
      const id = formatBlindField(ds.sourceId) || '—';
      const title = formatBlindField(ds.paper) || formatBlindField(ds.title);
      const doi = formatBlindField(ds.doi);
      const labFurnace = [formatBlindField(ds.lab), formatBlindField(ds.furnace)].filter(Boolean).join(' · ');
      const matSpec = [formatBlindField(ds.material), formatBlindField(ds.specimens)].filter(Boolean).join(' · ');
      const gasTp = [formatBlindField(ds.gasBasis), formatBlindField(ds.tpHistory)].filter(Boolean).join(' · ');
      const methodParts = [
        formatBlindField(ds.measurementMethod),
        ds.digitizedFlag === true
          ? t('acceptance.blind.digitizedYes')
          : ds.digitizedFlag === false
            ? t('acceptance.blind.digitizedNo')
            : '',
      ].filter(Boolean).join(' · ');
      const dupSplit = [formatBlindField(ds.duplicateCheck), formatBlindField(ds.split) || 'blind'].filter(Boolean).join(' · ');
      const caseCount = typeof ds.caseCount === 'number'
        ? ds.caseCount
        : Array.isArray(ds.cases)
          ? ds.cases.length
          : null;
      return `<details class="case-row">
        <summary><span>${escapeHtml(id)}${title ? ` · ${escapeHtml(title)}` : ''}</span><b>${escapeHtml(caseCount != null ? `${caseCount} · ${ds.split ?? 'blind'}` : (ds.split ?? 'blind'))}</b></summary>
        ${doi ? `<p class="field-hint">DOI ${escapeHtml(doi)}</p>` : ''}
        <dl class="audit-values">
          ${labFurnace ? `<dt>${escapeHtml(t('acceptance.blind.dtLab'))}</dt><dd>${escapeHtml(labFurnace)}</dd>` : ''}
          ${matSpec ? `<dt>${escapeHtml(t('acceptance.blind.dtMaterial'))}</dt><dd>${escapeHtml(matSpec)}</dd>` : ''}
          ${gasTp ? `<dt>${escapeHtml(t('acceptance.blind.dtGasTp'))}</dt><dd>${escapeHtml(gasTp)}</dd>` : ''}
          ${methodParts ? `<dt>${escapeHtml(t('acceptance.blind.dtMethod'))}</dt><dd>${escapeHtml(methodParts)}</dd>` : ''}
          ${dupSplit ? `<dt>${escapeHtml(t('acceptance.blind.dtOverlap'))}</dt><dd>${escapeHtml(dupSplit)}</dd>` : ''}
        </dl>
      </details>`;
    }).join('')}</div>`;
}

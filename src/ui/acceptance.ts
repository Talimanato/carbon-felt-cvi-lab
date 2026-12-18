import {
  PROPANE_KINETICS_MODELS,
  isKineticsModelCompatibleWithGas,
  type AxialWallProfileDiagnostics,
  type AxialWallProfileMode,
  type BlindCatalogDataset,
  type BlindCatalogResponse,
  type BlindDisplayCase,
  type BlindGapLedger,
  type BlindPrecursorGas,
  type BlindPresetMetadata,
  type BlindPresetRunRow,
  type BlindDatasetRunResult,
  type BlindValidationRunResponse,
  type BoundaryAudit,
  type BuoyancyDiagnostics,
  type BuoyancyMode,
  type DualScaleDiagnostics,
  type FiberOrientation,
  type Gas,
  type InletAreaBasis,
  type InletControlMode,
  type InletVelocityTemperatureBasis,
  type KineticsModel,
  type MicrostructureModel,
  type NumericalAudit,
  type OvercoatDiagnostics,
  type OvercoatModel,
  type Simulation,
  type SiteSaturation,
  type SpeciesConvergenceMode,
  type SpeciesConvergenceStep,
  type SpeciesConvergenceSummary,
  type SpeciesStopReason,
  type StructuredWarningEntry,
  type SubstepConservationMode,
  type TextureDensityModel,
  type ThermalBoundaryMode,
  type ValidationMetadata,
  type WallReactionMode,
} from '../model.ts';
import { escapeHtml } from './dom.ts';
import { t, type MessageKey } from '../i18n.ts';

export type { BlindCatalogDataset };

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
  methane: 'acceptance.speciesMetric.methane',
  ethylene: 'acceptance.speciesMetric.ethylene',
  acetylene: 'acceptance.speciesMetric.acetylene',
  pah: 'acceptance.speciesMetric.pah',
  lightPah: 'acceptance.speciesMetric.lightPah',
  heavyPah: 'acceptance.speciesMetric.heavyPah',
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
  get 'm7-dual-scale-tow'() { return t('acceptance.microModel.m7-dual-scale-tow'); },
  get 'm8-laminate-crack'() { return t('acceptance.microModel.m8-laminate-crack'); },
};

export const KINETICS_MODEL_LABELS: Record<KineticsModel, string> = {
  get legacy() { return t('acceptance.kineticsModel.legacy'); },
  get 'm3-lh-saturated'() { return t('acceptance.kineticsModel.m3-lh-saturated'); },
  get 'm3-lh-pathway'() { return t('acceptance.kineticsModel.m3-lh-pathway'); },
  get 'm6-propane-pathway'() { return t('acceptance.kineticsModel.m6-propane-pathway'); },
  get 'm6-high-t-soot'() { return t('acceptance.kineticsModel.m6-high-t-soot'); },
  get 'm7-high-t-pah-soot'() { return t('acceptance.kineticsModel.m7-high-t-pah-soot'); },
  get 'm8-propane-pah'() { return t('acceptance.kineticsModel.m8-propane-pah'); },
  get 'm9-methane-creck-pah'() { return t('acceptance.kineticsModel.m9-methane-creck-pah'); },
  get 'm9-propane-2tier-pah'() { return t('acceptance.kineticsModel.m9-propane-2tier-pah'); },
};

export const WALL_REACTION_MODE_LABELS: Record<WallReactionMode, string> = {
  get off() { return t('acceptance.wallReaction.off'); },
  get 'graphite-wall'() { return t('acceptance.wallReaction.graphite-wall'); },
};

export function isM6KineticsModel(model?: KineticsModel): boolean {
  return model === 'm6-propane-pathway' || model === 'm6-high-t-soot';
}

export function isM7MicrostructureModel(model?: MicrostructureModel): boolean {
  return model === 'm7-dual-scale-tow';
}

export function isM7KineticsModel(model?: KineticsModel): boolean {
  return model === 'm7-high-t-pah-soot';
}

export function isM8MicrostructureModel(model?: MicrostructureModel): boolean {
  return model === 'm8-laminate-crack';
}

export function isM8KineticsModel(model?: KineticsModel): boolean {
  return model === 'm8-propane-pah';
}

export function isM9KineticsModel(model?: KineticsModel): boolean {
  return model === 'm9-methane-creck-pah' || model === 'm9-propane-2tier-pah';
}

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

export const BUOYANCY_MODE_LABELS: Record<BuoyancyMode, string> = {
  get legacy() { return t('acceptance.buoyancyMode.legacy'); },
  get off() { return t('acceptance.buoyancyMode.off'); },
  get boussinesq() { return t('acceptance.buoyancyMode.boussinesq'); },
  get 'variable-density'() { return t('acceptance.buoyancyMode.variable-density'); },
};

export const AXIAL_WALL_PROFILE_MODE_LABELS: Record<AxialWallProfileMode, string> = {
  get off() { return t('acceptance.axialWallProfile.off'); },
  get 'preheat-ramp'() { return t('acceptance.axialWallProfile.preheat-ramp'); },
  get trapezoid() { return t('acceptance.axialWallProfile.trapezoid'); },
  get tabulated() { return t('acceptance.axialWallProfile.tabulated'); },
};

export const OVERCOAT_MODEL_LABELS: Record<OvercoatModel, string> = {
  get off() { return t('acceptance.overcoatModel.off'); },
  get 'external-crust'() { return t('acceptance.overcoatModel.external-crust'); },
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

function formatUnsignedFixed(value: unknown, digits: number): string {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : String(value ?? '');
}

function formatSignedFixed(value: unknown, digits: number): string {
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value ?? '');
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

const STATIC_BOUNDARY_WARN_KEYS: Record<string, MessageKey> = {
  BOUNDARY_INLET_BLOCKED: 'acceptance.boundary.warn.BOUNDARY_INLET_BLOCKED',
  BOUNDARY_INLET_FALLBACK_RELOCATED: 'acceptance.boundary.warn.BOUNDARY_INLET_FALLBACK_RELOCATED',
};

function formatBoundaryWarningEntry(entry: StructuredWarningEntry, fallback?: string): string {
  const p = entry.params ?? {};
  switch (entry.code) {
    case 'BOUNDARY_INLET_BLOCKED':
      return t('acceptance.boundary.warn.BOUNDARY_INLET_BLOCKED');
    case 'BOUNDARY_INLET_OCCLUDED':
      return t('acceptance.boundary.warn.BOUNDARY_INLET_OCCLUDED', {
        occludedPct: formatUnsignedFixed(p.occludedPct, 1),
        openAreaMm2: formatUnsignedFixed(p.openAreaMm2, 2),
      });
    case 'BOUNDARY_AREA_MISMATCH':
      return t('acceptance.boundary.warn.BOUNDARY_AREA_MISMATCH', {
        openAreaMm2: formatUnsignedFixed(p.openAreaMm2, 2),
        nominalAreaMm2: formatUnsignedFixed(p.nominalAreaMm2, 2),
        diffPct: formatSignedFixed(p.diffPct, 1),
      });
    case 'BOUNDARY_OUTLET_TANGENTIAL':
      return t('acceptance.boundary.warn.BOUNDARY_OUTLET_TANGENTIAL', {
        tangentialPct: formatUnsignedFixed(p.tangentialPct, 1),
      });
    case 'BOUNDARY_B6A_VOL_RELAX': {
      const hasStep = p.stepIndex !== undefined && p.stepIndex !== null && p.stepIndex !== ''
        && Number.isFinite(Number(p.stepIndex)) && Number(p.stepIndex) >= 0;
      const prefix = hasStep
        ? t('acceptance.boundary.warn.stepPrefix', { stepIndex: Math.trunc(Number(p.stepIndex)) })
        : '';
      return t('acceptance.boundary.warn.BOUNDARY_B6A_VOL_RELAX', {
        prefix,
        diffPct: formatSignedFixed(p.diffPct, 3),
      });
    }
    case 'BOUNDARY_INLET_TEMP_NONUNIFORM':
      return t('acceptance.boundary.warn.BOUNDARY_INLET_TEMP_NONUNIFORM', {
        minK: formatUnsignedFixed(p.minK, 1),
        maxK: formatUnsignedFixed(p.maxK, 1),
      });
    case 'BOUNDARY_FLOW_MASS_FLUX_ERR':
      return t('acceptance.boundary.warn.BOUNDARY_FLOW_MASS_FLUX_ERR', {
        errPct: formatSignedFixed(p.errPct, 3),
      });
    case 'BOUNDARY_SPECIES_CARBON_FLUX_ERR':
      return t('acceptance.boundary.warn.BOUNDARY_SPECIES_CARBON_FLUX_ERR', {
        errPct: formatSignedFixed(p.errPct, 3),
      });
    case 'BOUNDARY_INLET_FALLBACK_RELOCATED':
      return t('acceptance.boundary.warn.BOUNDARY_INLET_FALLBACK_RELOCATED');
    default:
      return fallback ?? entry.code;
  }
}

export function formatBoundaryWarnings(audit?: BoundaryAudit | null): string[] {
  if (!audit) return [];
  if (audit.warningEntries?.length) {
    return audit.warningEntries.map((entry, idx) => formatBoundaryWarningEntry(entry, audit.warnings?.[idx]));
  }
  if (audit.warningCodes?.length) {
    return audit.warningCodes.map((code, idx) => {
      const staticKey = STATIC_BOUNDARY_WARN_KEYS[code];
      return staticKey ? t(staticKey) : (audit.warnings?.[idx] ?? code);
    });
  }
  return audit.warnings ?? [];
}

const VALIDATION_ACCURACY_KEYS: Record<string, MessageKey> = {
  'multi-factor-calibrated': 'acceptance.validation.accuracy.multi',
  'single-factor-calibrated': 'acceptance.validation.accuracy.single',
  'manual-adjusted-unvalidated': 'acceptance.validation.accuracy.manual',
  'uncalibrated-nominal-model': 'acceptance.validation.accuracy.nominal',
};

export function formatValidationAccuracy(validation?: ValidationMetadata | null): string {
  if (!validation) return '';
  const baseKey = VALIDATION_ACCURACY_KEYS[validation.quantitativeStatus];
  if (!baseKey) return validation.accuracyStatement ?? '';
  const base = t(baseKey);
  const hasWindowIssues = Boolean(validation.windowIssueEntries?.length || validation.windowIssueCodes?.length || validation.windowIssues?.length);
  const isTrendOnly = validation.literatureConfidence === 'trend-only'
    || (validation.literatureConfidence !== 'within-case-envelope' && hasWindowIssues);
  return isTrendOnly ? `${base}${t('acceptance.validation.accuracy.trendSuffix')}` : base;
}

const STATIC_WINDOW_ISSUE_KEYS: Record<string, MessageKey> = {
  WINDOW_SCHEDULE: 'acceptance.window.WINDOW_SCHEDULE',
  WINDOW_IMPORTED_MESH: 'acceptance.window.WINDOW_IMPORTED_MESH',
  WINDOW_SURFACE_RADIATION: 'acceptance.window.WINDOW_SURFACE_RADIATION',
  WINDOW_TWO_SCALE: 'acceptance.window.WINDOW_TWO_SCALE',
  WINDOW_BIMODAL_PORE: 'acceptance.window.WINDOW_BIMODAL_PORE',
  WINDOW_SITE_SAT_LOCAL: 'acceptance.window.WINDOW_SITE_SAT_LOCAL',
  WINDOW_SITE_SAT_FEED: 'acceptance.window.WINDOW_SITE_SAT_FEED',
  WINDOW_TEXTURE_LEGACY: 'acceptance.window.WINDOW_TEXTURE_LEGACY',
  WINDOW_M3_TS_BOSANQUET: 'acceptance.window.WINDOW_M3_TS_BOSANQUET',
  WINDOW_M3_RIKVOLD_STELL: 'acceptance.window.WINDOW_M3_RIKVOLD_STELL',
  WINDOW_M3_LH_SATURATED: 'acceptance.window.WINDOW_M3_LH_SATURATED',
  WINDOW_M3_LH_PATHWAY: 'acceptance.window.WINDOW_M3_LH_PATHWAY',
  WINDOW_M6_PROPANE_PATHWAY: 'acceptance.window.WINDOW_M6_PROPANE_PATHWAY',
  WINDOW_M6_HIGH_T_SOOT: 'acceptance.window.WINDOW_M6_HIGH_T_SOOT',
  WINDOW_M6_GRAPHITE_WALL: 'acceptance.window.WINDOW_M6_GRAPHITE_WALL',
  WINDOW_M7_DUAL_SCALE_TOW: 'acceptance.window.WINDOW_M7_DUAL_SCALE_TOW',
  WINDOW_M7_HIGH_T_PAH_SOOT: 'acceptance.window.WINDOW_M7_HIGH_T_PAH_SOOT',
  WINDOW_M8_PROPANE_PAH: 'acceptance.window.WINDOW_M8_PROPANE_PAH',
  WINDOW_M8_LAMINATE_CRACK: 'acceptance.window.WINDOW_M8_LAMINATE_CRACK',
  WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW: 'acceptance.window.WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW',
  WINDOW_M9_METHANE_CRECK_PAH: 'acceptance.window.WINDOW_M9_METHANE_CRECK_PAH',
  WINDOW_M9_PROPANE_2TIER_PAH: 'acceptance.window.WINDOW_M9_PROPANE_2TIER_PAH',
  WINDOW_M10_BUOYANCY: 'acceptance.window.WINDOW_M10_BUOYANCY',
  WINDOW_M10_AXIAL_WALL_PROFILE: 'acceptance.window.WINDOW_M10_AXIAL_WALL_PROFILE',
  WINDOW_M10_OVERCOAT_CRUST: 'acceptance.window.WINDOW_M10_OVERCOAT_CRUST',
  WINDOW_HIGH_T_ABOVE_1300C: 'acceptance.window.WINDOW_HIGH_T_ABOVE_1300C',
  WINDOW_M4_THERMAL_DANCKWERTS: 'acceptance.window.WINDOW_M4_THERMAL_DANCKWERTS',
  WINDOW_M4_TEXTURE_ZHANG2002: 'acceptance.window.WINDOW_M4_TEXTURE_ZHANG2002',
  WINDOW_M4_MOLAR_EXPANSION: 'acceptance.window.WINDOW_M4_MOLAR_EXPANSION',
  WINDOW_M3_KINETICS_PLUS_M4_TEXTURE: 'acceptance.window.WINDOW_M3_KINETICS_PLUS_M4_TEXTURE',
  WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE: 'acceptance.window.WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE',
  WINDOW_CUSTOM_MECHANISM: 'acceptance.window.WINDOW_CUSTOM_MECHANISM',
  WINDOW_ANISOTROPIC_TRANSPORT: 'acceptance.window.WINDOW_ANISOTROPIC_TRANSPORT',
  WINDOW_NON_METHANE_OR_NON_RESISTANCE: 'acceptance.window.WINDOW_NON_METHANE_OR_NON_RESISTANCE',
  WINDOW_TEMP_RANGE: 'acceptance.window.WINDOW_TEMP_RANGE',
  WINDOW_PRESSURE_RANGE: 'acceptance.window.WINDOW_PRESSURE_RANGE',
  WINDOW_POROSITY_RANGE: 'acceptance.window.WINDOW_POROSITY_RANGE',
  WINDOW_DURATION_RANGE: 'acceptance.window.WINDOW_DURATION_RANGE',
  WINDOW_3D_RESISTANCE_NO_HEATER: 'acceptance.window.WINDOW_3D_RESISTANCE_NO_HEATER',
};

function formatWindowIssueEntry(entry: StructuredWarningEntry, fallback?: string): string {
  const p = entry.params ?? {};
  if (entry.code === 'WINDOW_M10_BUOYANCY') {
    const mode = typeof p.mode === 'string' && p.mode.trim() ? p.mode.trim() : '';
    return mode
      ? t('acceptance.window.WINDOW_M10_BUOYANCY_PARAM', { mode })
      : t('acceptance.window.WINDOW_M10_BUOYANCY');
  }
  if (entry.code === 'WINDOW_M10_AXIAL_WALL_PROFILE') {
    const mode = typeof p.mode === 'string' && p.mode.trim() ? p.mode.trim() : '';
    const tinNum = p.inletGasTempC == null || p.inletGasTempC === '' ? NaN : Number(p.inletGasTempC);
    if (mode && Number.isFinite(tinNum)) {
      return t('acceptance.window.WINDOW_M10_AXIAL_WALL_PROFILE_PARAM', {
        mode,
        inletGasTempC: String(Number(tinNum.toPrecision(6))),
      });
    }
    return t('acceptance.window.WINDOW_M10_AXIAL_WALL_PROFILE');
  }
  const staticKey = STATIC_WINDOW_ISSUE_KEYS[entry.code];
  if (staticKey) return t(staticKey);
  if (entry.code === 'WINDOW_M3_FIBER_ORIENTATION') {
    return t('acceptance.window.WINDOW_M3_FIBER_ORIENTATION', { orientation: String(p.orientation ?? '') });
  }
  if (entry.code === 'WINDOW_M4_SUBSTEP_CONSERVATION') {
    return t('acceptance.window.WINDOW_M4_SUBSTEP_CONSERVATION', { mode: String(p.mode ?? '') });
  }
  return fallback ?? entry.code;
}

export function formatValidationIssues(validation?: ValidationMetadata | null): string[] {
  if (!validation) return [];
  if (validation.windowIssueEntries?.length) {
    return validation.windowIssueEntries.map((entry, idx) => formatWindowIssueEntry(entry, validation.windowIssues?.[idx]));
  }
  if (validation.windowIssueCodes?.length) {
    return validation.windowIssueCodes.map((code, idx) => {
      const staticKey = STATIC_WINDOW_ISSUE_KEYS[code];
      return staticKey ? t(staticKey) : (validation.windowIssues?.[idx] ?? code);
    });
  }
  return validation.windowIssues ?? [];
}

const STATIC_SOLVER_WARN_KEYS: Record<string, MessageKey> = {
  SOLVER_ISOTHERMAL_CONTROL: 'acceptance.solverWarn.SOLVER_ISOTHERMAL_CONTROL',
  SOLVER_3D_RESISTANCE_NO_HEATER: 'acceptance.solverWarn.SOLVER_3D_RESISTANCE_NO_HEATER',
  SOLVER_BUOYANCY_HIGH_RA_UNSTEADY: 'acceptance.solverWarn.SOLVER_BUOYANCY_HIGH_RA_UNSTEADY',
};

const STATIC_BENCHMARK_INTERP_KEYS: Record<string, MessageKey> = {
  BENCHMARK_INTERP_M10_TRIAL: 'acceptance.benchInterp.BENCHMARK_INTERP_M10_TRIAL',
};

export function formatBenchmarkInterpretation(
  run?: Pick<Matrix, 'interpretation' | 'interpretationCode'> | null,
): string {
  if (!run) return '';
  if (run.interpretationCode) {
    const key = STATIC_BENCHMARK_INTERP_KEYS[run.interpretationCode];
    if (key) return t(key);
  }
  return run.interpretation ?? '';
}

function formatSolverWarningEntry(entry: StructuredWarningEntry, fallback?: string): string {
  const p = entry.params ?? {};
  if (entry.code === 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY') {
    const base = t('acceptance.solverWarn.SOLVER_BUOYANCY_HIGH_RA_UNSTEADY');
    const raRaw = p.rayleighNumber ?? p.ra;
    const raNum = raRaw == null || raRaw === '' ? NaN : Number(raRaw);
    return Number.isFinite(raNum) ? `${base} (Ra=${formatMetric(raNum)})` : base;
  }
  const staticKey = STATIC_SOLVER_WARN_KEYS[entry.code];
  if (staticKey) return t(staticKey);
  if (entry.code === 'SOLVER_AXISYMMETRIC_REDUCTION') {
    const rawIds = Array.isArray(p.ids)
      ? p.ids.map(String)
      : typeof p.ids === 'string' && p.ids
        ? [p.ids]
        : [];
    const totalCount = Number(p.totalCount ?? rawIds.length);
    let names = rawIds.slice(0, 4).join(', ');
    if (Number.isFinite(totalCount) && totalCount > 4) {
      names += t('acceptance.solverWarn.moreItems', { count: Math.trunc(totalCount) });
    }
    return t('acceptance.solverWarn.SOLVER_AXISYMMETRIC_REDUCTION', { names });
  }
  if (entry.code === 'SOLVER_SUBCELL_STRIP') {
    const depthNum = Number(p.depthMm);
    const depthMm = Number.isFinite(depthNum) ? String(Number(depthNum.toPrecision(6))) : String(p.depthMm ?? '');
    return t('acceptance.solverWarn.SOLVER_SUBCELL_STRIP', { depthMm });
  }
  return fallback ?? entry.code;
}

export function formatSolverWarnings(sim?: Pick<Simulation, 'solverWarnings' | 'solverWarningCodes' | 'solverWarningEntries'> | null): string[] {
  if (!sim) return [];
  if (sim.solverWarningEntries?.length) {
    return sim.solverWarningEntries.map((entry, idx) => formatSolverWarningEntry(entry, sim.solverWarnings?.[idx]));
  }
  if (sim.solverWarningCodes?.length) {
    return sim.solverWarningCodes.map((code, idx) => {
      const staticKey = STATIC_SOLVER_WARN_KEYS[code];
      return staticKey ? t(staticKey) : (sim.solverWarnings?.[idx] ?? code);
    });
  }
  return sim.solverWarnings ?? [];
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
  const warningsHtml = formatBoundaryWarnings(audit).map(w => `<p class="audit-warn">${escapeHtml(w)}</p>`).join('');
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
    wallReactionMode?: WallReactionMode;
    fiberOrientation?: FiberOrientation;
    thermalBoundaryMode?: ThermalBoundaryMode;
    substepConservationMode?: SubstepConservationMode;
    textureDensityModel?: TextureDensityModel;
    textureDensityCoupling?: boolean;
    molarExpansionFlow?: boolean;
    buoyancyMode?: BuoyancyMode;
    overcoatModel?: OvercoatModel;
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
  wallReactionMode?: WallReactionMode;
  fiberOrientation?: FiberOrientation;
  thermalBoundaryMode?: ThermalBoundaryMode;
  substepConservationMode?: SubstepConservationMode;
  textureDensityModel?: TextureDensityModel;
  textureDensityCoupling?: boolean;
  molarExpansionFlow?: boolean;
  buoyancyMode?: BuoyancyMode;
  overcoatModel?: OvercoatModel;
  speciesConvergenceMode?: SpeciesConvergenceMode;
  speciesRtol?: number;
  speciesMaxIterations?: number;
  speciesRelaxation?: number;
  interpretation?: string;
  interpretationCode?: string;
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

export function kineticsModelOptions(
  selected: KineticsModel = 'legacy',
  opts?: { gas?: Gas; methaneOnly?: boolean },
): string {
  return (Object.entries(KINETICS_MODEL_LABELS) as [KineticsModel, string][])
    .filter(([value]) => !(opts?.methaneOnly && PROPANE_KINETICS_MODELS.has(value)))
    .map(([value, label]) => {
      const disabled = opts?.gas ? !isKineticsModelCompatibleWithGas(value, opts.gas) : false;
      return `<option value="${value}" ${selected === value ? 'selected' : ''}${disabled ? ' disabled' : ''}>${escapeHtml(label)}</option>`;
    })
    .join('');
}

export function parseKineticsModel(value: string): KineticsModel {
  if (Object.hasOwn(KINETICS_MODEL_LABELS, value)) return value as KineticsModel;
  throw new Error(t('acceptance.parseErr.kinetics'));
}

export function wallReactionModeOptions(selected: WallReactionMode = 'off'): string {
  return (Object.entries(WALL_REACTION_MODE_LABELS) as [WallReactionMode, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseWallReactionMode(value: string): WallReactionMode {
  if (Object.hasOwn(WALL_REACTION_MODE_LABELS, value)) return value as WallReactionMode;
  throw new Error(t('acceptance.parseErr.wallReaction'));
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

export function buoyancyModeOptions(selected: BuoyancyMode = 'legacy'): string {
  return (Object.entries(BUOYANCY_MODE_LABELS) as [BuoyancyMode, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseBuoyancyMode(value: string): BuoyancyMode {
  if (Object.hasOwn(BUOYANCY_MODE_LABELS, value)) return value as BuoyancyMode;
  throw new Error(t('acceptance.parseErr.buoyancyMode'));
}

export function axialWallProfileModeOptions(selected: AxialWallProfileMode = 'off'): string {
  return (Object.entries(AXIAL_WALL_PROFILE_MODE_LABELS) as [AxialWallProfileMode, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseAxialWallProfileMode(value: string): AxialWallProfileMode {
  if (Object.hasOwn(AXIAL_WALL_PROFILE_MODE_LABELS, value)) return value as AxialWallProfileMode;
  throw new Error(t('acceptance.parseErr.axialWallProfile'));
}

export function overcoatModelOptions(selected: OvercoatModel = 'off'): string {
  return (Object.entries(OVERCOAT_MODEL_LABELS) as [OvercoatModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseOvercoatModel(value: string): OvercoatModel {
  if (Object.hasOwn(OVERCOAT_MODEL_LABELS, value)) return value as OvercoatModel;
  throw new Error(t('acceptance.parseErr.overcoatModel'));
}

export function formatAxialWallProfilePts(pts?: [number, number][] | null): string {
  if (!Array.isArray(pts) || !pts.length) return '';
  return pts.map(([yMm, tempC]) => `${yMm}, ${tempC}`).join('\n');
}

export function parseAxialWallProfilePtsText(text: string): [number, number][] {
  const lines = text
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(line => line.length > 0 && !line.startsWith('#'));
  if (!lines.length) return [];
  if (lines.length > 64) {
    throw new Error(t('validate.m10Tabulated'));
  }
  return lines.map(line => {
    const parts = line.split(/[,\t; ]+/).filter(Boolean);
    if (parts.length !== 2) {
      throw new Error(t('validate.m10Tabulated'));
    }
    const yMm = Number(parts[0]);
    const tempC = Number(parts[1]);
    if (!Number.isFinite(yMm) || !Number.isFinite(tempC)) {
      throw new Error(t('validate.m10Tabulated'));
    }
    return [yMm, tempC] as [number, number];
  });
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

export function auditSummary(
  audit?: Audit,
  opts?: {
    m6Active?: boolean;
    m7PahActive?: boolean;
    m8PropaneActive?: boolean;
    m9Active?: boolean;
    m9PropaneActive?: boolean;
    wallActive?: boolean;
    dualScale?: DualScaleDiagnostics | null;
    buoyancy?: BuoyancyDiagnostics | null;
    axialWallProfile?: AxialWallProfileDiagnostics | null;
    overcoat?: OvercoatDiagnostics | null;
    overcoatActive?: boolean;
  },
): string {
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
  const highTActive = Boolean(opts?.m6Active || opts?.m7PahActive || opts?.m8PropaneActive || opts?.m9Active || opts?.m9PropaneActive);
  const pahActive = Boolean(opts?.m7PahActive || opts?.m8PropaneActive || opts?.m9Active || opts?.m9PropaneActive);
  const lightPahActive = Boolean(opts?.m9Active || opts?.m9PropaneActive);
  const propaneCh4Active = Boolean(opts?.m8PropaneActive || opts?.m9PropaneActive);
  const showSootLoss = audit.sootCarbonLossPct != null && Number.isFinite(audit.sootCarbonLossPct)
    && (audit.sootCarbonLossPct > 0 || highTActive);
  const showSootYield = audit.sootYieldPct != null && Number.isFinite(audit.sootYieldPct)
    && (audit.sootYieldPct > 0 || highTActive);
  const showPeakSootArea = audit.peakSootAreaMInv != null && Number.isFinite(audit.peakSootAreaMInv)
    && audit.peakSootAreaMInv > 0;
  const showWallDep = audit.wallDepositionPct != null && Number.isFinite(audit.wallDepositionPct)
    && (audit.wallDepositionPct > 0 || Boolean(opts?.wallActive));
  const showOutletCh4 = audit.outletCh4MolPct != null && Number.isFinite(audit.outletCh4MolPct)
    && (audit.outletCh4MolPct > 0 || propaneCh4Active);
  const showMaxHImbal = audit.maxHydrogenImbalancePct != null && Number.isFinite(audit.maxHydrogenImbalancePct);
  const showOutletLightPah = audit.outletLightPahPpm != null && Number.isFinite(audit.outletLightPahPpm)
    && (audit.outletLightPahPpm > 0 || lightPahActive);
  const showPeakLightPah = audit.peakLightPahMolM3 != null && Number.isFinite(audit.peakLightPahMolM3)
    && (audit.peakLightPahMolM3 > 0 || lightPahActive);
  const showOutletPah = audit.outletPahPpm != null && Number.isFinite(audit.outletPahPpm)
    && (audit.outletPahPpm > 0 || pahActive);
  const showPeakPah = audit.peakPahMolM3 != null && Number.isFinite(audit.peakPahMolM3)
    && (audit.peakPahMolM3 > 0 || pahActive);
  const sootMassSuffix = audit.sootAerosolG != null && Number.isFinite(audit.sootAerosolG) && audit.sootAerosolG > 0
    ? ` (${audit.sootAerosolG.toPrecision(3)} g)`
    : '';
  const wallMassSuffix = audit.wallDepositedG != null && Number.isFinite(audit.wallDepositedG) && audit.wallDepositedG > 0
    ? ` (${audit.wallDepositedG.toPrecision(3)} g)`
    : '';
  const lightPahPpmText = showOutletLightPah
    ? `${audit.outletLightPahPpm !== 0 && Math.abs(audit.outletLightPahPpm!) < 0.01 ? audit.outletLightPahPpm!.toPrecision(2) : audit.outletLightPahPpm!.toFixed(2)} ppm`
    : '';
  const pahPpmText = showOutletPah
    ? `${audit.outletPahPpm !== 0 && Math.abs(audit.outletPahPpm!) < 0.01 ? audit.outletPahPpm!.toPrecision(2) : audit.outletPahPpm!.toFixed(2)} ppm`
    : '';
  const ds = opts?.dualScale ?? null;
  const dualScaleRows = ds
    ? `
      <dt>${escapeHtml(t('acceptance.audit.dtDualScaleEps'))}</dt><dd>${formatFixed(ds.meanEpsMicro, 3)} / ${formatFixed(ds.meanEpsMacro, 3)}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtDualScaleMacroCoat'))}</dt><dd>${formatFixed(ds.meanMacroCoatingUm, 2)} µm</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtDualScaleEtaTow'))}</dt><dd>${formatFixed(ds.meanTowEffectiveness, 3)}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtDualScaleMicroSealed'))}</dt><dd>${formatFixed(ds.closedMicroFraction * 100, 1)}%${ds.closedMacroFraction > 0 ? ` (${escapeHtml(t('acceptance.audit.macroSealedInline', { pct: formatFixed(ds.closedMacroFraction * 100, 1) }))})` : ''}</dd>`
    : '';
  const buoy = opts?.buoyancy ?? null;
  const buoyancyUnsteadyHighRa = Boolean(buoy && !buoy.converged && buoy.rayleighNumber > 1e6);
  const buoyancyRows = buoy
    ? `
      <dt>${escapeHtml(t('acceptance.audit.dtBuoyancyMode'))}</dt><dd${!buoy.converged ? ' class="audit-warn"' : ''}>${escapeHtml(BUOYANCY_MODE_LABELS[buoy.mode as BuoyancyMode] ?? buoy.mode)} · ${escapeHtml(buoy.converged ? t('acceptance.audit.buoyancyConverged', { iters: buoy.outerCouplingIterations }) : t('acceptance.audit.buoyancyUnsteady', { iters: buoy.outerCouplingIterations }))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtBuoyancyDimless'))}</dt><dd>Gr=${formatMetric(buoy.grashofNumber)} · Ri=${formatMetric(buoy.richardsonNumber)} · Ra=${formatMetric(buoy.rayleighNumber)}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtBuoyancyPlume'))}</dt><dd>${escapeHtml(t('acceptance.audit.buoyancyPlumeVal', { recirc: formatPct(buoy.recirculationFractionPct, 1), dT: formatFixed(buoy.thermalStratificationC, 1), uMax: formatMetric(buoy.maxBuoyancyVelocityMs), rhoRatio: formatFixed(buoy.densityContrastRatio, 2) }))}</dd>`
    : '';
  const awp = opts?.axialWallProfile ?? null;
  const axialWallRows = awp
    ? `
      <dt>${escapeHtml(t('acceptance.audit.dtAxialWallProfile'))}</dt><dd>${escapeHtml(AXIAL_WALL_PROFILE_MODE_LABELS[awp.mode as AxialWallProfileMode] ?? awp.mode)} · T_wall ${formatFixed(awp.wallTempMinC, 1)}–${formatFixed(awp.wallTempMaxC, 1)} °C · T_in ${formatFixed(awp.inletGasTempC, 1)} °C</dd>`
    : '';
  const oc = opts?.overcoat ?? null;
  const ocDepPct = oc?.overcoatDepositionPct ?? audit.overcoatDepositionPct;
  const ocMassG = oc?.overcoatMassG ?? audit.overcoatMassG;
  const ocMeanUm = oc?.meanThicknessUm ?? audit.meanOvercoatThicknessUm;
  const ocMaxUm = oc?.maxThicknessUm ?? audit.maxOvercoatThicknessUm;
  const ocBotUm = oc?.bottomThicknessUm ?? audit.bottomOvercoatThicknessUm;
  const ocTopUm = oc?.topThicknessUm ?? audit.topOvercoatThicknessUm;
  const ocSideUm = oc?.sideThicknessUm ?? audit.sideOvercoatThicknessUm;
  const ocSealedPct = oc?.sealedExternalAreaFractionPct ?? audit.sealedExternalAreaFractionPct;
  const showOvercoat = Boolean(
    oc
    || opts?.overcoatActive
    || (ocDepPct != null && Number.isFinite(ocDepPct) && ocDepPct > 0)
    || (ocMeanUm != null && Number.isFinite(ocMeanUm) && ocMeanUm > 0),
  );
  const ocMassSuffix = ocMassG != null && Number.isFinite(ocMassG) ? ` (${ocMassG.toPrecision(3)} g)` : '';
  const overcoatRows = showOvercoat
    ? `
      <dt>${escapeHtml(t('acceptance.audit.dtOvercoatShare'))}</dt><dd>${formatPct(ocDepPct, 2)}${ocMassSuffix}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtOvercoatThickness'))}</dt><dd>${escapeHtml(t('acceptance.audit.overcoatThicknessVal', { mean: formatFixed(ocMeanUm, 2), max: formatFixed(ocMaxUm, 2), bot: formatFixed(ocBotUm, 2), top: formatFixed(ocTopUm, 2), side: formatFixed(ocSideUm, 2) }))}</dd>
      <dt>${escapeHtml(t('acceptance.audit.dtOvercoatSealed'))}</dt><dd>${formatPct(ocSealedPct, 1)}${oc?.externalAreaCm2 != null && Number.isFinite(oc.externalAreaCm2) ? ` · ${formatFixed(oc.externalAreaCm2, 1)} cm²` : ''}</dd>`
    : '';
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
      ${showSootLoss
        ? `<dt>${escapeHtml(t('acceptance.audit.dtSootLoss'))}</dt><dd>${formatPct(audit.sootCarbonLossPct, 2)}${sootMassSuffix}</dd>` : ''}
      ${showSootYield
        ? `<dt>${escapeHtml(t('acceptance.audit.dtSootYield'))}</dt><dd>${formatPct(audit.sootYieldPct, 2)}</dd>` : ''}
      ${showPeakSootArea
        ? `<dt>${escapeHtml(t('acceptance.audit.dtPeakSootArea'))}</dt><dd>${formatCompact(audit.peakSootAreaMInv!)} m⁻¹</dd>` : ''}
      ${showWallDep
        ? `<dt>${escapeHtml(t('acceptance.audit.dtWallDep'))}</dt><dd>${formatPct(audit.wallDepositionPct, 2)}${wallMassSuffix}</dd>` : ''}
      ${showOutletCh4
        ? `<dt>${escapeHtml(t('acceptance.audit.dtOutletCh4Pct'))}</dt><dd>${formatPct(audit.outletCh4MolPct, 2)}</dd>` : ''}
      ${showOutletLightPah
        ? `<dt>${escapeHtml(t('acceptance.audit.dtOutletLightPahPpm'))}</dt><dd>${escapeHtml(lightPahPpmText)}</dd>` : ''}
      ${showPeakLightPah
        ? `<dt>${escapeHtml(t('acceptance.audit.dtPeakLightPahMolM3'))}</dt><dd>${formatMetric(audit.peakLightPahMolM3)} mol/m³</dd>` : ''}
      ${showOutletPah
        ? `<dt>${escapeHtml(t('acceptance.audit.dtOutletPahPpm'))}</dt><dd>${escapeHtml(pahPpmText)}</dd>` : ''}
      ${showPeakPah
        ? `<dt>${escapeHtml(t('acceptance.audit.dtPeakPahMolM3'))}</dt><dd>${formatMetric(audit.peakPahMolM3)} mol/m³</dd>` : ''}
      ${showMaxHImbal
        ? `<dt>${escapeHtml(t('acceptance.audit.dtMaxHImbal'))}</dt><dd>${audit.maxHydrogenImbalancePct === 0 ? '0%' : `${audit.maxHydrogenImbalancePct!.toPrecision(3)}%`}</dd>` : ''}
      ${dualScaleRows}
      ${buoyancyRows}
      ${axialWallRows}
      ${overcoatRows}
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
    ${buoyancyUnsteadyHighRa ? `<p class="audit-warn">${escapeHtml(t('acceptance.solverWarn.SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'))}</p>` : ''}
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
  const transferWall = result?.wallReactionMode ?? run?.wallReactionMode;
  const transferOrientation = result?.fiberOrientation ?? run?.fiberOrientation;
  const transferThermal = result?.thermalBoundaryMode ?? run?.thermalBoundaryMode;
  const transferSubstep = result?.substepConservationMode ?? run?.substepConservationMode;
  const transferTextureModel = result?.textureDensityModel ?? run?.textureDensityModel;
  const transferTextureCoupling = Boolean(result?.textureDensityCoupling ?? run?.textureDensityCoupling);
  const transferMolarExpansion = Boolean(result?.molarExpansionFlow ?? run?.molarExpansionFlow);
  const transferBuoyancy = result?.buoyancyMode ?? run?.buoyancyMode;
  const transferOvercoat = result?.overcoatModel ?? run?.overcoatModel;
  const m3TransferParts = [
    transferMicro && transferMicro !== 'legacy' && !isM7MicrostructureModel(transferMicro) && !isM8MicrostructureModel(transferMicro)
      && t('acceptance.transfer.m3Micro', { label: MICROSTRUCTURE_MODEL_LABELS[transferMicro] ?? transferMicro }),
    transferKinetics && transferKinetics !== 'legacy' && !isM6KineticsModel(transferKinetics) && !isM7KineticsModel(transferKinetics) && !isM8KineticsModel(transferKinetics) && !isM9KineticsModel(transferKinetics)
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
  const m6TransferParts = [
    transferKinetics && isM6KineticsModel(transferKinetics)
      && t('acceptance.transfer.m6Kinetics', { label: KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics }),
    transferWall && transferWall !== 'off'
      && t('acceptance.transfer.m6Wall', { label: WALL_REACTION_MODE_LABELS[transferWall] ?? transferWall }),
  ].filter(Boolean) as string[];
  const m7TransferParts = [
    transferMicro && isM7MicrostructureModel(transferMicro)
      && t('acceptance.transfer.m7Micro', { label: MICROSTRUCTURE_MODEL_LABELS[transferMicro] ?? transferMicro }),
    transferKinetics && isM7KineticsModel(transferKinetics)
      && t('acceptance.transfer.m7Kinetics', { label: KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics }),
  ].filter(Boolean) as string[];
  const m8TransferParts = [
    transferMicro && isM8MicrostructureModel(transferMicro)
      && t('acceptance.transfer.m8Micro', { label: MICROSTRUCTURE_MODEL_LABELS[transferMicro] ?? transferMicro }),
    transferKinetics && isM8KineticsModel(transferKinetics)
      && t('acceptance.transfer.m8Kinetics', { label: KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics }),
  ].filter(Boolean) as string[];
  const m9TransferParts = [
    transferKinetics && isM9KineticsModel(transferKinetics)
      && t('acceptance.transfer.m9Kinetics', { label: KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics }),
  ].filter(Boolean) as string[];
  const m10TransferParts = [
    transferBuoyancy && transferBuoyancy !== 'legacy'
      && t('acceptance.transfer.m10Buoyancy', { label: BUOYANCY_MODE_LABELS[transferBuoyancy] ?? transferBuoyancy }),
    transferOvercoat && transferOvercoat !== 'off'
      && t('acceptance.transfer.m10Overcoat', { label: OVERCOAT_MODEL_LABELS[transferOvercoat] ?? transferOvercoat }),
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
      ${m4TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m4Config', { parts: m4TransferParts.join(' · ') }))}` : ''}
      ${m6TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m6Config', { parts: m6TransferParts.join(' · ') }))}` : ''}
      ${m7TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m7Config', { parts: m7TransferParts.join(' · ') }))}` : ''}
      ${m8TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m8Config', { parts: m8TransferParts.join(' · ') }))}` : ''}
      ${m9TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m9Config', { parts: m9TransferParts.join(' · ') }))}` : ''}
      ${m10TransferParts.length ? `<br>${escapeHtml(t('acceptance.transfer.m10Config', { parts: m10TransferParts.join(' · ') }))}` : ''}</p>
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
        const boundaryWarnCount = formatBoundaryWarnings(row.boundaryAudit).length;
        const boundaryDetails = row.boundaryAudit
          ? `<details class="case-row"><summary><span>${escapeHtml(t('acceptance.transfer.boundarySummary', { label }))}</span>${boundaryWarnCount ? `<span class="audit-warn">${escapeHtml(t('acceptance.transfer.boundaryWarns', { count: boundaryWarnCount }))}</span>` : `<b>${escapeHtml(t('acceptance.transfer.boundaryOk'))}</b>`}</summary>${boundaryAuditSummary(row.boundaryAudit, t('acceptance.transfer.boundaryTitle', { label }))}</details>`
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
  const isMicroTrial = Boolean(run?.microstructureModel && run.microstructureModel !== 'legacy' && !isM7MicrostructureModel(run.microstructureModel) && !isM8MicrostructureModel(run.microstructureModel));
  const isM7MicroTrial = Boolean(run?.microstructureModel && isM7MicrostructureModel(run.microstructureModel));
  const isM8MicroTrial = Boolean(run?.microstructureModel && isM8MicrostructureModel(run.microstructureModel));
  const isM3KineticsTrial = Boolean(run?.kineticsModel && run.kineticsModel !== 'legacy' && !isM6KineticsModel(run.kineticsModel) && !isM7KineticsModel(run.kineticsModel) && !isM8KineticsModel(run.kineticsModel) && !isM9KineticsModel(run.kineticsModel));
  const isM6KineticsTrial = Boolean(run?.kineticsModel && isM6KineticsModel(run.kineticsModel));
  const isM7KineticsTrial = Boolean(run?.kineticsModel && isM7KineticsModel(run.kineticsModel));
  const isM8KineticsTrial = Boolean(run?.kineticsModel && isM8KineticsModel(run.kineticsModel));
  const isM9KineticsTrial = Boolean(run?.kineticsModel && isM9KineticsModel(run.kineticsModel));
  const isWallReactionTrial = Boolean(run?.wallReactionMode && run.wallReactionMode !== 'off');
  const isOrientationTrial = Boolean(run?.fiberOrientation && run.fiberOrientation !== 'isotropic');
  const isThermalTrial = Boolean(run?.thermalBoundaryMode && run.thermalBoundaryMode !== 'legacy');
  const isSubstepTrial = Boolean(run?.substepConservationMode && run.substepConservationMode !== 'legacy-frozen');
  const isTextureModelTrial = Boolean(run?.textureDensityModel && run.textureDensityModel !== 'legacy');
  const isTextureCouplingTrial = Boolean(run?.textureDensityCoupling);
  const isMolarExpansionTrial = Boolean(run?.molarExpansionFlow);
  const isBuoyancyTrial = Boolean(run?.buoyancyMode && run.buoyancyMode !== 'legacy');
  const isOvercoatTrial = Boolean(run?.overcoatModel && run.overcoatModel !== 'off');
  const isM10InterpTrial = run?.interpretationCode === 'BENCHMARK_INTERP_M10_TRIAL';
  const isTrial = isSiteTrial || isAdaptive || isVelocityTrial || isMicroTrial || isM7MicroTrial || isM8MicroTrial
    || isM3KineticsTrial || isM6KineticsTrial || isM7KineticsTrial || isM8KineticsTrial || isM9KineticsTrial
    || isWallReactionTrial || isOrientationTrial || isThermalTrial || isSubstepTrial
    || isTextureModelTrial || isTextureCouplingTrial || isMolarExpansionTrial
    || isBuoyancyTrial || isOvercoatTrial || isM10InterpTrial;
  const trialParts = [
    isSiteTrial && t('acceptance.val.trialPartSite'),
    isAdaptive && t('acceptance.val.trialPartAdaptive'),
    isVelocityTrial && t('acceptance.val.trialPartVelocity'),
    isMicroTrial && t('acceptance.val.trialPartMicro', { model: run!.microstructureModel! }),
    isM7MicroTrial && t('acceptance.val.trialPartM7Micro', { model: run!.microstructureModel! }),
    isM8MicroTrial && t('acceptance.val.trialPartM8Micro', { model: run!.microstructureModel! }),
    isM3KineticsTrial && t('acceptance.val.trialPartKinetics', { model: run!.kineticsModel! }),
    isM6KineticsTrial && t('acceptance.val.trialPartM6Kinetics', { model: run!.kineticsModel! }),
    isM7KineticsTrial && t('acceptance.val.trialPartM7Kinetics', { model: run!.kineticsModel! }),
    isM8KineticsTrial && t('acceptance.val.trialPartM8Kinetics', { model: run!.kineticsModel! }),
    isM9KineticsTrial && t('acceptance.val.trialPartM9Kinetics', { model: run!.kineticsModel! }),
    isWallReactionTrial && t('acceptance.val.trialPartWallReaction', { mode: run!.wallReactionMode! }),
    isOrientationTrial && t('acceptance.val.trialPartFiber', { orient: run!.fiberOrientation! }),
    isThermalTrial && t('acceptance.val.trialPartThermal', { mode: run!.thermalBoundaryMode! }),
    isSubstepTrial && t('acceptance.val.trialPartSubstep', { mode: run!.substepConservationMode! }),
    isTextureModelTrial && t('acceptance.val.trialPartTextureModel', { model: run!.textureDensityModel! }),
    !isTextureModelTrial && isTextureCouplingTrial && t('acceptance.val.trialPartTextureCoupling'),
    isMolarExpansionTrial && t('acceptance.val.trialPartMolarExpansion'),
    isBuoyancyTrial && t('acceptance.val.trialPartBuoyancy', { mode: run!.buoyancyMode! }),
    isOvercoatTrial && t('acceptance.val.trialPartOvercoat', { mode: run!.overcoatModel! }),
    isM10InterpTrial && !isBuoyancyTrial && !isOvercoatTrial && t('acceptance.val.trialPartM10'),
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
    ${isM7MicroTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM7Micro', { label: MICROSTRUCTURE_MODEL_LABELS[run!.microstructureModel!] ?? run!.microstructureModel! }))}</p>` : ''}
    ${isM8MicroTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM8Micro', { label: MICROSTRUCTURE_MODEL_LABELS[run!.microstructureModel!] ?? run!.microstructureModel! }))}</p>` : ''}
    ${isM3KineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerKinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isM6KineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM6Kinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isM7KineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM7Kinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isM8KineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM8Kinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isM9KineticsTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerM9Kinetics', { label: KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel! }))}</p>` : ''}
    ${isWallReactionTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerWallReaction', { label: WALL_REACTION_MODE_LABELS[run!.wallReactionMode!] ?? run!.wallReactionMode! }))}</p>` : ''}
    ${isOrientationTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerFiber', { label: FIBER_ORIENTATION_LABELS[run!.fiberOrientation!] ?? run!.fiberOrientation!, code: run!.fiberOrientation! }))}</p>` : ''}
    ${isThermalTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerThermal', { label: THERMAL_BOUNDARY_MODE_LABELS[run!.thermalBoundaryMode!] ?? run!.thermalBoundaryMode! }))}</p>` : ''}
    ${isSubstepTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerSubstep', { label: SUBSTEP_CONSERVATION_MODE_LABELS[run!.substepConservationMode!] ?? run!.substepConservationMode! }))}</p>` : ''}
    ${isTextureModelTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerTextureModel', { label: TEXTURE_DENSITY_MODEL_LABELS[run!.textureDensityModel!] ?? run!.textureDensityModel! }))}</p>` : ''}
    ${!isTextureModelTrial && isTextureCouplingTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerTextureCoupling'))}</p>` : ''}
    ${isMolarExpansionTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerMolarExpansion'))}</p>` : ''}
    ${isBuoyancyTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerBuoyancy', { label: BUOYANCY_MODE_LABELS[run!.buoyancyMode!] ?? run!.buoyancyMode! }))}</p>` : ''}
    ${isOvercoatTrial ? `<p class="audit-warn">${escapeHtml(t('acceptance.val.bannerOvercoat', { label: OVERCOAT_MODEL_LABELS[run!.overcoatModel!] ?? run!.overcoatModel! }))}</p>` : ''}
    ${isM10InterpTrial && !isBuoyancyTrial && !isOvercoatTrial ? `<p class="audit-warn">${escapeHtml(formatBenchmarkInterpretation(run))}</p>` : ''}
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

export function normalizeBlindCatalogResponse(raw: unknown): BlindCatalogResponse {
  const datasets = normalizeBlindCatalog(raw);
  const obj = raw && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {};
  return {
    status: typeof obj.status === 'string' ? obj.status : 'ok',
    protocol: typeof obj.protocol === 'string' ? obj.protocol : undefined,
    catalogVersion: typeof obj.catalogVersion === 'string' ? obj.catalogVersion : undefined,
    split: typeof obj.split === 'string' ? obj.split : 'blind',
    scored: false,
    scorecard: null,
    frozenParameters: true,
    zeroFitting: true,
    datasetCount: typeof obj.datasetCount === 'number' ? obj.datasetCount : datasets.length,
    note: typeof obj.note === 'string' ? obj.note : undefined,
    frozenModelPresets: Array.isArray(obj.frozenModelPresets) ? (obj.frozenModelPresets as BlindPresetMetadata[]) : [],
    datasets,
    excludedCandidates: Array.isArray(obj.excludedCandidates)
      ? (obj.excludedCandidates as Array<{ paper: string; doi?: string; reason: string }>)
      : undefined,
    gapLedger: obj.gapLedger && typeof obj.gapLedger === 'object' ? (obj.gapLedger as BlindGapLedger) : undefined,
  };
}

export function datasetPrecursorGas(ds: Pick<BlindCatalogDataset, 'precursorGas' | 'precursor' | 'gasBasis' | 'sourceId'>): BlindPrecursorGas {
  if (ds.precursorGas === 'propane' || ds.precursorGas === 'methane') return ds.precursorGas;
  const probe = `${ds.precursor ?? ''} ${ds.gasBasis ?? ''} ${ds.sourceId ?? ''}`;
  return /propane|c3h8|c₃h₈/i.test(probe) ? 'propane' : 'methane';
}

export function isPresetPropaneCompatible(preset: Pick<BlindPresetMetadata, 'kineticsModel' | 'supportedGases'>): boolean {
  if (Array.isArray(preset.supportedGases)) {
    return preset.supportedGases.includes('propane');
  }
  return preset.kineticsModel === 'legacy' || PROPANE_KINETICS_MODELS.has(preset.kineticsModel);
}

export function isPresetMethaneCompatible(preset: Pick<BlindPresetMetadata, 'kineticsModel' | 'supportedGases'>): boolean {
  if (Array.isArray(preset.supportedGases)) {
    return preset.supportedGases.includes('methane');
  }
  return !PROPANE_KINETICS_MODELS.has(preset.kineticsModel);
}

const BLIND_PRESET_LABEL_KEYS: Record<string, MessageKey> = {
  'm8-propane-pah': 'acceptance.blind.preset.m8-propane-pah',
  'm8-dual-scale-propane-pah': 'acceptance.blind.preset.m8-dual-scale-propane-pah',
  'm8-dual-scale-propane-pah-wall': 'acceptance.blind.preset.m8-dual-scale-propane-pah-wall',
  'm8-laminate-methane': 'acceptance.blind.preset.m8-laminate-methane',
  'm8-laminate-propane-pah': 'acceptance.blind.preset.m8-laminate-propane-pah',
  'm9-methane-creck-pah': 'acceptance.blind.preset.m9-methane-creck-pah',
  'm9-methane-creck-pah-wall': 'acceptance.blind.preset.m9-methane-creck-pah-wall',
  'm9-propane-2tier-pah': 'acceptance.blind.preset.m9-propane-2tier-pah',
  'm9-dual-scale-propane-2tier-pah': 'acceptance.blind.preset.m9-dual-scale-propane-2tier-pah',
  'm9-dual-scale-propane-2tier-pah-wall': 'acceptance.blind.preset.m9-dual-scale-propane-2tier-pah-wall',
  'm9-laminate-propane-2tier-pah': 'acceptance.blind.preset.m9-laminate-propane-2tier-pah',
  'm10-methane-creck-pah-wall-overcoat': 'acceptance.blind.preset.m10-methane-creck-pah-wall-overcoat',
  'm10-dual-scale-propane-2tier-pah-wall-overcoat': 'acceptance.blind.preset.m10-dual-scale-propane-2tier-pah-wall-overcoat',
  'm10-laminate-propane-2tier-pah-overcoat': 'acceptance.blind.preset.m10-laminate-propane-2tier-pah-overcoat',
};

export function blindPresetLabel(preset: Pick<BlindPresetMetadata, 'id' | 'label'>): string {
  if (preset.label && preset.label.trim() && preset.label.trim() !== preset.id) {
    return preset.label;
  }
  const key = BLIND_PRESET_LABEL_KEYS[preset.id];
  return key ? t(key) : preset.id;
}

export function datasetHasDomainBoundary(ds: Pick<BlindCatalogDataset, 'substrate' | 'material'>): boolean {
  const probe = `${ds.substrate ?? ''} ${ds.material ?? ''}`;
  return /domain[- ]boundary|al2o3|al₂o₃|alumina|ceramic foam|empty[- ]wall|annular wall/i.test(probe);
}

export function datasetIsSameLabExtension(ds: Pick<BlindCatalogDataset, 'sourceId' | 'labLineage'>): boolean {
  return ds.labLineage === 'same-lab-extension' || ds.sourceId === 'sohda1998-tanso-part2-gap-flow';
}

export function datasetIsPilotLargeTube(ds: Pick<BlindCatalogDataset, 'sourceId' | 'furnace'>): boolean {
  return ds.sourceId === 'burgio2014-enea-pilot-methane' || /ID\s*=\s*300\s*mm|pilot/i.test(ds.furnace ?? '');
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

function formatDatasetCaveats(meta?: BlindCatalogDataset | null, sourceId?: string): string {
  const id = meta?.sourceId || sourceId || '';
  const refSummary = meta?.referenceSummary as Record<string, unknown> | undefined;
  const rawCaveats = [
    formatBlindField(meta?.caveats),
    formatBlindField(meta?.explicitCaveats),
    formatBlindField(refSummary?.caveats ?? refSummary?.caveat),
  ].filter(Boolean).join(' · ');
  if (rawCaveats) return rawCaveats;
  if (id === 'burgio2014-enea-pilot-methane') {
    const missing = formatBlindField(meta?.missingItems);
    if (!/skeletal|ref\s*\[?10\]?|骨架|预制体尺寸/i.test(missing)) {
      return t('acceptance.blind.burgioCaveatNote');
    }
  }
  return '';
}

export function blindGapLedgerHtml(ledger?: BlindGapLedger | null): string {
  if (!ledger) return '';
  const targetPills = (ledger.targets ?? [])
    .filter(item => item.status === 'open' || item.status === 'pilot-met' || !/case|spatial|propane/i.test(item.id))
    .map(item => {
      const statusText = item.status === 'met'
        ? t('acceptance.blind.gapStatusMet')
        : item.status === 'pilot-met'
          ? t('acceptance.blind.gapStatusPilotMet')
          : t('acceptance.blind.gapStatusOpen');
      return `<span class="blind-gap-pill" data-status="${escapeHtml(item.status)}" title="${escapeHtml(item.detail)}">${escapeHtml(item.id)}: ${escapeHtml(String(item.achieved))}/${escapeHtml(String(item.required))} · ${escapeHtml(statusText)}</span>`;
    }).join('');
  return `<div class="blind-gap-ledger">
    <strong>${escapeHtml(t('acceptance.blind.gapTitle'))}</strong>
    <div class="blind-gap-pills">
      <span class="blind-gap-pill" data-status="${ledger.cumulativeCases >= 30 ? 'met' : 'open'}">${escapeHtml(t('acceptance.blind.gapCases', { achieved: ledger.cumulativeCases, required: 30 }))}</span>
      <span class="blind-gap-pill" data-status="${ledger.cumulativeSpatialReadings >= 100 ? 'met' : 'open'}">${escapeHtml(t('acceptance.blind.gapSpatial', { achieved: ledger.cumulativeSpatialReadings, required: 100 }))}</span>
      <span class="blind-gap-pill" data-status="${ledger.propaneCases > 0 ? 'met' : 'open'}">${escapeHtml(t('acceptance.blind.gapPropane', { achieved: ledger.propaneCases }))}</span>
      ${targetPills}
    </div>
  </div>`;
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
      const title = formatBlindField(ds.citation) || formatBlindField(ds.paper) || formatBlindField(ds.title);
      const doi = formatBlindField(ds.doi);
      const labFurnace = [formatBlindField(ds.lab), formatBlindField(ds.furnace)].filter(Boolean).join(' · ');
      const matSpec = [formatBlindField(ds.material) || formatBlindField(ds.substrate), formatBlindField(ds.specimens)].filter(Boolean).join(' · ');
      const gasTp = [formatBlindField(ds.gasBasis) || formatBlindField(ds.precursor), formatBlindField(ds.tpHistory)].filter(Boolean).join(' · ');
      const methodParts = [
        formatBlindField(ds.measurementMethod),
        ds.digitizedFlag === true
          ? t('acceptance.blind.digitizedYes')
          : ds.digitizedFlag === false
            ? t('acceptance.blind.digitizedNo')
            : '',
      ].filter(Boolean).join(' · ');
      const dupSplit = [formatBlindField(ds.duplicateCheck), formatBlindField(ds.split) || 'blind'].filter(Boolean).join(' · ');
      const caveats = formatDatasetCaveats(ds, id);
      const missingItems = formatBlindField(ds.missingItems);
      const sameLab = datasetIsSameLabExtension(ds);
      const pilotLarge = datasetIsPilotLargeTube(ds);
      const caseCount = typeof ds.caseCount === 'number'
        ? ds.caseCount
        : Array.isArray(ds.cases)
          ? ds.cases.length
          : null;
      return `<details class="case-row">
        <summary><span>${escapeHtml(id)}${title ? ` · ${escapeHtml(title)}` : ''}${pilotLarge ? ` <span class="blind-meta-pill blind-pilot-pill">${escapeHtml(t('acceptance.blind.pilotLargeTubePill'))}</span>` : ''}${sameLab ? ` <span class="blind-meta-pill blind-lineage-pill">${escapeHtml(t('acceptance.blind.sameLabExtensionPill'))}</span>` : ''}</span><b>${escapeHtml(caseCount != null ? `${caseCount} · ${ds.split ?? 'blind'}` : (ds.split ?? 'blind'))}</b></summary>
        ${doi ? `<p class="field-hint">DOI ${escapeHtml(doi)}</p>` : ''}
        <dl class="audit-values">
          ${labFurnace ? `<dt>${escapeHtml(t('acceptance.blind.dtLab'))}</dt><dd>${escapeHtml(labFurnace)}</dd>` : ''}
          ${matSpec ? `<dt>${escapeHtml(t('acceptance.blind.dtMaterial'))}</dt><dd>${escapeHtml(matSpec)}</dd>` : ''}
          ${gasTp ? `<dt>${escapeHtml(t('acceptance.blind.dtGasTp'))}</dt><dd>${escapeHtml(gasTp)}</dd>` : ''}
          ${methodParts ? `<dt>${escapeHtml(t('acceptance.blind.dtMethod'))}</dt><dd>${escapeHtml(methodParts)}</dd>` : ''}
          ${typeof ds.spatialReadingCount === 'number' ? `<dt>${escapeHtml(t('acceptance.blind.dtSpatial'))}</dt><dd>${ds.spatialReadingCount}</dd>` : ''}
          ${dupSplit ? `<dt>${escapeHtml(t('acceptance.blind.dtOverlap'))}</dt><dd>${escapeHtml(dupSplit)}</dd>` : ''}
        </dl>
        ${caveats ? `<p class="field-hint blind-caveat-note"><strong>${escapeHtml(t('acceptance.blind.caveatsLabel'))}</strong>${escapeHtml(caveats)}</p>` : ''}
        ${missingItems ? `<p class="field-hint"><strong>${escapeHtml(t('acceptance.blind.missingItemsLabel'))}</strong>${escapeHtml(missingItems)}</p>` : ''}
      </details>`;
    }).join('')}</div>`;
}

function normalizeBlindRunDatasets(result: BlindValidationRunResponse): BlindDatasetRunResult[] {
  if (Array.isArray(result.datasets) && result.datasets.length) {
    return result.datasets;
  }
  if (Array.isArray(result.results)) {
    return result.results;
  }
  if (result.results && typeof result.results === 'object') {
    const record = result.results as Record<string, BlindDatasetRunResult>;
    const orderedKeys = [
      ...(result.datasetIds ?? []).filter(id => Object.hasOwn(record, id)),
      ...Object.keys(record).filter(id => !(result.datasetIds ?? []).includes(id)),
    ];
    return orderedKeys.map(key => ({ ...record[key], sourceId: record[key].sourceId || key }));
  }
  return [];
}

function blindRowFailedSteps(row: BlindPresetRunRow): number {
  if (row.displaySummary?.failedSteps != null) return row.displaySummary.failedSteps;
  if (typeof row.failedSteps === 'number') return row.failedSteps;
  if (row.P5 || row.P100) {
    return Number(row.P5?.failedSteps ?? 0) + Number(row.P100?.failedSteps ?? 0);
  }
  if (Array.isArray(row.cases)) {
    return row.cases.reduce((sum, item) => sum + Number(item?.failedSteps ?? 0), 0);
  }
  return 0;
}

function blindRowElapsedSec(row: BlindPresetRunRow): number | null {
  if (row.displaySummary?.elapsedSec != null) return row.displaySummary.elapsedSec;
  if (typeof row.elapsedSec === 'number') return row.elapsedSec;
  if (row.P5 || row.P100) {
    const a = Number(row.P5?.elapsedSec);
    const b = Number(row.P100?.elapsedSec);
    if (Number.isFinite(a) || Number.isFinite(b)) return (Number.isFinite(a) ? a : 0) + (Number.isFinite(b) ? b : 0);
  }
  if (Array.isArray(row.cases) && row.cases.length) {
    const vals = row.cases.map(item => Number(item?.elapsedSec)).filter(Number.isFinite);
    if (vals.length) return vals.reduce((s, v) => s + v, 0);
  }
  return null;
}

function formatBlindSkipReason(row: BlindPresetRunRow): string {
  if (row.skipCode === 'PRESET_METHANE_ONLY') {
    if (row.modelPreset.startsWith('m10-')) return t('acceptance.blind.skipM10MethaneOnly');
    if (row.modelPreset.startsWith('m9-')) return t('acceptance.blind.skipM9MethaneOnly');
    if (row.modelPreset.startsWith('m8-')) return t('acceptance.blind.skipM8MethaneOnly');
    if (row.modelPreset.startsWith('m7-')) return t('acceptance.blind.skipM7MethaneOnly');
    if (row.modelPreset.startsWith('m6-')) return t('acceptance.blind.skipM6MethaneOnly');
    return t('acceptance.blind.skipMethaneOnly');
  }
  if (row.skipCode === 'PRESET_PROPANE_ONLY') {
    if (row.modelPreset.startsWith('m10-')) return t('acceptance.blind.skipM10PropaneOnly');
    if (row.modelPreset.startsWith('m9-')) return t('acceptance.blind.skipM9PropaneOnly');
    if (row.modelPreset.startsWith('m8-')) return t('acceptance.blind.skipM8PropaneOnly');
    if (row.modelPreset.startsWith('m7-')) return t('acceptance.blind.skipM7PropaneOnly');
    return t('acceptance.blind.skipPropaneOnly');
  }
  return row.skipReason || t('acceptance.blind.skippedGeneric');
}

function formatBlindSummaryValue(val: unknown): string {
  if (val == null) return '—';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '—';
    return Math.abs(val) >= 100 ? val.toFixed(1) : Math.abs(val) >= 10 ? val.toFixed(2) : Number(val.toFixed(4)).toString();
  }
  return String(val);
}

function blindPresetAggregateTable(presetRows: BlindPresetRunRow[]): string {
  const activeRows = presetRows.filter(r => !r.skipped);
  if (!activeRows.length) {
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr><th>${escapeHtml(t('acceptance.blind.colPreset'))}</th><th>${escapeHtml(t('acceptance.blind.colStatus'))}</th></tr></thead>
      <tbody>${presetRows.map(row => `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`).join('')}</tbody>
    </table></div>`;
  }

  const firstActive = activeRows[0];
  const hasDisplaySummary = activeRows.some(r => r.displaySummary?.primaryMetrics?.length);
  if (hasDisplaySummary) {
    const metricSchemaMap = new Map<string, { key: string; label: string; unit?: string | null }>();
    for (const row of activeRows) {
      for (const metric of row.displaySummary?.primaryMetrics ?? []) {
        if (!metricSchemaMap.has(metric.key)) {
          metricSchemaMap.set(metric.key, { key: metric.key, label: metric.label, unit: metric.unit });
        }
      }
    }
    const metricSchema = [...metricSchemaMap.values()];
    const showCarbon = activeRows.some(r => r.displaySummary?.maxCarbonImbalancePct != null);
    const totalCols = 1 + metricSchema.length + (showCarbon ? 1 : 0) + 2;
    const headers = [
      t('acceptance.blind.colPreset'),
      ...metricSchema.map(m => (m.unit ? `${m.label} (${m.unit})` : m.label)),
      ...(showCarbon ? [t('acceptance.blind.colMaxCarbon')] : []),
      t('acceptance.blind.colFailedSteps'),
      t('acceptance.blind.colElapsed'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${totalCols - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        const elapsed = blindRowElapsedSec(row);
        const metrics = row.displaySummary?.primaryMetrics ?? [];
        const metricCells = metricSchema.map(col => {
          const found = metrics.find(m => m.key === col.key);
          return `<td>${escapeHtml(found ? formatBlindSummaryValue(found.value) : '—')}</td>`;
        }).join('');
        const carbonCell = showCarbon
          ? `<td>${row.displaySummary?.maxCarbonImbalancePct == null ? '—' : formatPct(row.displaySummary.maxCarbonImbalancePct, 2)}</td>`
          : '';
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          ${metricCells}${carbonCell}
          <td>${failed}</td>
          <td>${elapsed == null ? '—' : elapsed.toFixed(2)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // Legacy M4 jeong2019 shape
  if (firstActive.P5 || firstActive.P100) {
    const headers = [
      t('acceptance.blind.colPreset'),
      t('acceptance.blind.colP5Rate'),
      t('acceptance.blind.colP100Rate'),
      t('acceptance.blind.colP100P5Ratio'),
      t('acceptance.blind.colFailedSteps'),
      t('acceptance.blind.colElapsed'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        const elapsed = blindRowElapsedSec(row);
        const p5 = row.P5 ? `${formatFixed(row.P5.meanGrowthNmH, 1)} / ${formatFixed(row.P5.targetMeanNmH, 1)}` : '—';
        const p100 = row.P100 ? `${formatFixed(row.P100.meanGrowthNmH, 1)} / ${formatFixed(row.P100.targetMeanNmH, 1)}` : '—';
        const ratio = row.predictedRatioP100OverP5 != null ? `${formatFixed(row.predictedRatioP100OverP5, 2)}×` : '—';
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          <td>${escapeHtml(p5)}</td><td>${escapeHtml(p100)}</td><td>${escapeHtml(ratio)}</td>
          <td>${failed}</td><td>${elapsed == null ? '—' : elapsed.toFixed(2)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // Legacy M4 nam2020 shape
  if (firstActive.allCasesRhoRmseGcm3 !== undefined) {
    const headers = [
      t('acceptance.blind.colPreset'),
      t('acceptance.blind.colAllRhoRmse'),
      t('acceptance.blind.colAllDeltaMape'),
      t('acceptance.blind.colOpenRhoRmse'),
      t('acceptance.blind.colOpenDeltaMape'),
      t('acceptance.blind.colFailedSteps'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          <td>${formatFixed(row.allCasesRhoRmseGcm3, 4)}</td>
          <td>${formatFixed(row.allCasesDeltaRhoMapePct, 2)}</td>
          <td>${formatFixed(row.openPoreRhoRmseGcm3, 4)}</td>
          <td>${formatFixed(row.openPoreDeltaRhoMapePct, 2)}</td>
          <td>${failed}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // Legacy M4 benzinger1998-1999-part23 shape
  if (firstActive.part2MeanAbsEndErrPct !== undefined || firstActive.part3PureMeanAbsEndErrPct !== undefined) {
    const headers = [
      t('acceptance.blind.colPreset'),
      t('acceptance.blind.colPart2EndErr'),
      t('acceptance.blind.colPart2TrRmse'),
      t('acceptance.blind.colPart3EndErr'),
      t('acceptance.blind.colPart3TrRmse'),
      t('acceptance.blind.colFailedSteps'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          <td>${formatFixed(row.part2MeanAbsEndErrPct, 2)}</td>
          <td>${formatFixed(row.part2MeanTransientDmRmse, 4)}</td>
          <td>${formatFixed(row.part3PureMeanAbsEndErrPct, 2)}</td>
          <td>${formatFixed(row.part3PureMeanTransientDmRmse, 4)}</td>
          <td>${failed}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // M8 Burgio 2014 (ENEA ID=300 mm pilot large-tube) fallback shape
  if (
    firstActive.innerRateMaeUmH !== undefined
    || firstActive.outerRateMaeUmH !== undefined
    || firstActive.cvi3OuterOverInnerPred !== undefined
    || firstActive.innerRateRmseUmH !== undefined
    || firstActive.outerRateRmseUmH !== undefined
    || firstActive.allRatesRmseUmH !== undefined
  ) {
    const showBurgioOvercoat = activeRows.some(
      r => r.cvi3OuterCombinedUmH != null || r.outerCombinedUmH != null || r.cvi3OvercoatMeanUm != null || r.overcoatMeanUm != null,
    );
    const headers = [
      t('acceptance.blind.colPreset'),
      t('acceptance.blind.colBurgioRmse'),
      t('acceptance.blind.colBurgioMape'),
      t('acceptance.blind.colBurgioRatio'),
      ...(showBurgioOvercoat ? [t('acceptance.blind.colOvercoatUm')] : []),
      t('acceptance.blind.colFailedSteps'),
      t('acceptance.blind.colElapsed'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        const elapsed = blindRowElapsedSec(row);
        const errMetric = row.allRatesRmseUmH != null
          ? formatFixed(row.allRatesRmseUmH, 3)
          : `${formatFixed(row.innerRateMaeUmH ?? row.innerRateRmseUmH, 3)} / ${formatFixed(row.outerRateMaeUmH ?? row.outerRateRmseUmH, 3)}`;
        const secondMetric = row.allRatesMapePct != null
          ? formatFixed(row.allRatesMapePct, 1)
          : formatFixed(row.cvi3OuterCombinedUmH ?? row.outerCombinedUmH ?? row.cvi3OuterPredUmH, 3);
        const ratioVal = row.cvi3OuterCombinedOverInner ?? row.cvi3OuterOverInnerPred ?? row.outerOverInnerRatio;
        const ocVal = row.cvi3OvercoatMeanUm ?? row.overcoatMeanUm;
        const ocCell = showBurgioOvercoat
          ? `<td>${ocVal != null ? formatFixed(ocVal, 2) : '—'}</td>`
          : '';
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          <td>${escapeHtml(errMetric)}</td>
          <td>${secondMetric}</td>
          <td>${ratioVal != null ? `${formatFixed(ratioVal, 2)}×` : '—'}</td>
          ${ocCell}
          <td>${failed}</td>
          <td>${elapsed == null ? '—' : elapsed.toFixed(2)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // M8 Sohda 1998 (9 mm vs 15 mm gap scaling @ 1300 C) fallback shape
  if (
    firstActive.gap9mmRmseUmH !== undefined
    || firstActive.gap15mmRmseUmH !== undefined
    || firstActive.pred10TorrRatio15Over9 !== undefined
    || firstActive.gap9mmPeakUmH !== undefined
    || firstActive.gap15mmPeakUmH !== undefined
  ) {
    const headers = [
      t('acceptance.blind.colPreset'),
      t('acceptance.blind.colGap9Peak'),
      t('acceptance.blind.colGap15Peak'),
      t('acceptance.blind.colGapRatio'),
      t('acceptance.blind.colGapTurnover'),
      t('acceptance.blind.colFailedSteps'),
      t('acceptance.blind.colElapsed'),
    ];
    return `<div class="table-wrap" tabindex="0"><table>
      <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
      <tbody>${presetRows.map(row => {
        if (row.skipped) {
          return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
        }
        const failed = blindRowFailedSteps(row);
        const elapsed = blindRowElapsedSec(row);
        const ratioVal = row.pred10TorrRatio15Over9 ?? row.gapRatio15Over9;
        const turnoverText = row.turnoverCaptured != null
          ? (row.turnoverCaptured ? t('acceptance.blind.turnoverYes') : t('acceptance.blind.turnoverNo'))
          : (row.all7RmseUmH != null ? formatFixed(row.all7RmseUmH, 3) : '—');
        return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
          <th scope="row">${escapeHtml(row.modelPreset)}</th>
          <td>${formatFixed(row.gap9mmPeakUmH ?? row.gap9mmRmseUmH, 2)}</td>
          <td>${formatFixed(row.gap15mmPeakUmH ?? row.gap15mmRmseUmH, 2)}</td>
          <td>${ratioVal != null ? `${formatFixed(ratioVal, 2)}×` : '—'}</td>
          <td>${escapeHtml(turnoverText)}</td>
          <td>${failed}</td>
          <td>${elapsed == null ? '—' : elapsed.toFixed(2)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>`;
  }

  // Generic numeric summary introspection fallback
  const ignoredKeys = new Set([
    'modelPreset', 'microstructureModel', 'kineticsModel', 'wallReactionMode', 'overcoatModel', 'skipped', 'skipCode', 'skipReason',
    'failedSteps', 'elapsedSec', 'cases', 'displayCases', 'displaySummary',
  ]);
  const numericKeys = Object.keys(firstActive)
    .filter(k => !ignoredKeys.has(k) && typeof firstActive[k] === 'number')
    .slice(0, 4);
  const headers = [
    t('acceptance.blind.colPreset'),
    ...numericKeys,
    t('acceptance.blind.colFailedSteps'),
    t('acceptance.blind.colElapsed'),
  ];
  return `<div class="table-wrap" tabindex="0"><table>
    <thead><tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
    <tbody>${presetRows.map(row => {
      if (row.skipped) {
        return `<tr><th scope="row">${escapeHtml(row.modelPreset)}</th><td colspan="${headers.length - 1}" class="blind-skipped-cell">${escapeHtml(formatBlindSkipReason(row))}</td></tr>`;
      }
      const failed = blindRowFailedSteps(row);
      const elapsed = blindRowElapsedSec(row);
      return `<tr${failed > 0 ? ' class="audit-warn"' : ''}>
        <th scope="row">${escapeHtml(row.modelPreset)}</th>
        ${numericKeys.map(k => `<td>${escapeHtml(formatBlindSummaryValue(row[k]))}</td>`).join('')}
        <td>${failed}</td>
        <td>${elapsed == null ? '—' : elapsed.toFixed(2)}</td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>`;
}

type NormalizedBlindCaseRow = {
  preset: string;
  caseId: string;
  condition: string;
  observed: string;
  predicted: string;
  error: string;
  failedSteps: number;
  carbonImbalancePct?: number | null;
  outOfWindow?: boolean;
};

function collectBlindCaseRows(presetRows: BlindPresetRunRow[]): NormalizedBlindCaseRow[] {
  const out: NormalizedBlindCaseRow[] = [];
  for (const row of presetRows) {
    if (row.skipped) continue;
    if (row.displayCases?.length) {
      for (const dc of row.displayCases as BlindDisplayCase[]) {
        out.push({
          preset: row.modelPreset,
          caseId: dc.caseId,
          condition: dc.condition,
          observed: dc.observed,
          predicted: dc.predicted,
          error: dc.errorUnit ? `${dc.error} ${dc.errorUnit}` : dc.error,
          failedSteps: dc.failedSteps ?? 0,
          carbonImbalancePct: dc.carbonImbalancePct,
          outOfWindow: dc.outOfWindow,
        });
      }
      continue;
    }
    if (row.P5 || row.P100) {
      for (const [cid, cond, item] of [
        ['P5', '5% CH₄ / 95% H₂ · 1200 °C · 1.33 kPa', row.P5],
        ['P100', '100% CH₄ · 1200 °C · 1.33 kPa', row.P100],
      ] as const) {
        if (!item) continue;
        const profile = item.inletSideNmH != null || item.centerNmH != null || item.outletSideNmH != null
          ? ` (${formatFixed(item.inletSideNmH, 1)} / ${formatFixed(item.centerNmH, 1)} / ${formatFixed(item.outletSideNmH, 1)})`
          : '';
        out.push({
          preset: row.modelPreset,
          caseId: cid,
          condition: cond,
          observed: `${formatFixed(item.targetMeanNmH, 1)} nm/h`,
          predicted: `${formatFixed(item.meanGrowthNmH, 1)} nm/h${profile}`,
          error: formatPct(item.relErrorPct, 2, true),
          failedSteps: Number(item.failedSteps ?? 0),
          carbonImbalancePct: item.carbonImbalancePct ?? null,
        });
      }
      continue;
    }
    if (Array.isArray(row.cases)) {
      for (const c of row.cases) {
        if (!c || typeof c !== 'object') continue;
        const caseId = String(c.caseId ?? c.id ?? '—');
        if (c.rhoExp != null && c.rhoPred != null) {
          const ocSuffix = c.bottomOvercoatUm != null || c.topOvercoatUm != null
            ? ` · B/T ${formatFixed(c.bottomOvercoatUm, 2)}/${formatFixed(c.topOvercoatUm, 2)} µm`
            : c.overcoatMeanUm != null
              ? ` · oc ${formatFixed(c.overcoatMeanUm, 2)} µm`
              : '';
          out.push({
            preset: row.modelPreset,
            caseId,
            condition: `${formatFixed(c.T_C, 0)} °C · ${formatFixed(c.P_kPa, 1)} kPa`,
            observed: `ρ=${formatFixed(c.rhoExp, 3)} (Δ${formatFixed(c.deltaRhoExp, 3)})`,
            predicted: `ρ=${formatFixed(c.rhoPred, 3)} (Δ${formatFixed(c.deltaRhoPred, 3)})${ocSuffix}`,
            error: formatPct(c.deltaRhoRelErrPct, 2, true),
            failedSteps: Number(c.failedSteps ?? 0),
            carbonImbalancePct: c.carbonImbalancePct ?? null,
          });
        } else if (c.endDmExp != null && c.endDmPred != null) {
          out.push({
            preset: row.modelPreset,
            caseId,
            condition: `${c.series ?? ''} · ${formatFixed(c.pCh4Kpa, 1)}/${formatFixed(c.pTotKpa, 1)} kPa · ${c.hours ?? '—'} h`,
            observed: `Δm/m₀=${formatFixed(c.endDmExp, 4)}`,
            predicted: `Δm/m₀=${formatFixed(c.endDmPred, 4)}`,
            error: `${formatPct(c.endRelErrPct, 2, true)} (RMSE ${formatFixed(c.transientDmRmse, 4)})`,
            failedSteps: Number(c.failedSteps ?? 0),
            carbonImbalancePct: c.carbonImbalancePct ?? null,
          });
        } else if (c.expInnerUmH != null || c.innerRateUmH != null) {
          const expIn = c.expInnerUmH ?? c.innerRateUmH;
          const expOut = c.expOuterUmH ?? c.outerRateUmH;
          const expRatio = c.expOuterOverInner ?? c.outerOverInner;
          const predOut = c.outerCombinedUmH ?? c.predOuterUmH;
          const predRatio = c.predOuterCombinedOverInner ?? c.predOuterOverInner;
          const ocExtra = c.overcoatMeanUm != null ? ` [oc ${formatFixed(c.overcoatMeanUm, 2)} µm]` : '';
          out.push({
            preset: row.modelPreset,
            caseId,
            condition: `${formatFixed(c.T_C, 0)} °C · ${c.hours ?? '—'} h · ID=300 mm · 25% CH₄/75% H₂`,
            observed: `${formatFixed(expIn, 2)} / ${formatFixed(expOut, 2)} µm/h${expRatio != null ? ` (${formatFixed(expRatio, 2)}×)` : ''}`,
            predicted: `${formatFixed(c.predInnerUmH, 3)} / ${formatFixed(predOut, 3)} µm/h${predRatio != null ? ` (${formatFixed(predRatio, 2)}×)` : ''}${ocExtra}`,
            error: c.relErrorPct != null ? formatPct(c.relErrorPct, 2, true) : (c.outerRelErrPct != null ? formatPct(c.outerRelErrPct, 2, true) : '—'),
            failedSteps: Number(c.failedSteps ?? 0),
            carbonImbalancePct: c.carbonImbalancePct ?? null,
          });
        } else if (c.gapMm != null && (c.expCenterRateUmH != null || c.predCenterRateUmH != null || c.expRateUmH != null || c.predRateUmH != null)) {
          const pTorr = c.P_torr ?? c.pTorr;
          const pKpa = c.P_kPa ?? c.pKpa;
          const pressText = pTorr != null ? `${pTorr} Torr` : `${formatFixed(pKpa, 2)} kPa`;
          const flowText = c.flowSccm != null
            ? ` · ${c.flowSccm} sccm`
            : (c.flowSlm != null ? ` · ${Math.round(Number(c.flowSlm) * 1000)} sccm` : '');
          const expRate = c.expCenterRateUmH ?? c.expRateUmH;
          const predRate = c.predCenterRateUmH ?? c.predRateUmH;
          out.push({
            preset: row.modelPreset,
            caseId,
            condition: `1300 °C · ${c.gapMm} mm · ${pressText}${flowText}`,
            observed: `${formatFixed(expRate, 2)} µm/h`,
            predicted: `${formatFixed(predRate, 2)} µm/h${c.sootCarbonLossPct != null ? ` (soot ${formatFixed(c.sootCarbonLossPct, 1)}%)` : ''}`,
            error: c.relErrorPct != null ? formatPct(c.relErrorPct, 2, true) : (c.errUmH != null ? `${Number(c.errUmH) >= 0 ? '+' : ''}${formatFixed(c.errUmH, 2)} µm/h` : '—'),
            failedSteps: Number(c.failedSteps ?? 0),
            carbonImbalancePct: c.carbonImbalancePct ?? null,
          });
        } else {
          out.push({
            preset: row.modelPreset,
            caseId,
            condition: String(c.condition ?? c.sweep ?? '—'),
            observed: formatBlindSummaryValue(c.observed ?? c.target ?? c.exp),
            predicted: formatBlindSummaryValue(c.predicted ?? c.pred),
            error: c.relErrorPct != null ? formatPct(c.relErrorPct, 2, true) : formatBlindSummaryValue(c.error),
            failedSteps: Number(c.failedSteps ?? 0),
            carbonImbalancePct: c.carbonImbalancePct ?? null,
            outOfWindow: Boolean(c.outOfWindow),
          });
        }
      }
    }
  }
  return out;
}

export function blindValidationResultsHtml(
  result: BlindValidationRunResponse | null | undefined,
  catalog?: BlindCatalogDataset[] | null,
): string {
  if (!result) return '';
  const dsResults = normalizeBlindRunDatasets(result);
  if (!dsResults.length) return '';

  const provenanceHtml = `<div class="blind-provenance-strip">
    <span>${escapeHtml(t('acceptance.blind.provProtocol', { protocol: result.protocol || 'Independent-Blind-Frozen' }))}</span>
    <span>${escapeHtml(t('acceptance.blind.provFlags'))}</span>
    <span>${escapeHtml(t('acceptance.blind.provGridElapsed', { grid: result.gridResolution || 'fast', sec: formatFixed(result.elapsedSec, 2) }))}</span>
  </div>`;

  const cardsHtml = dsResults.map(dsRes => {
    const meta = dsRes.metadata ?? catalog?.find(c => c.sourceId === dsRes.sourceId);
    const gas = meta ? datasetPrecursorGas(meta) : datasetPrecursorGas({ sourceId: dsRes.sourceId });
    const gasTag = gas === 'propane' ? 'C₃H₈' : 'CH₄';
    const shortTitle = meta ? (formatBlindField(meta.citation) || formatBlindField(meta.paper) || formatBlindField(meta.title)) : '';
    const presetRows = dsRes.presets ?? dsRes.results ?? [];
    const evaluatedCount = presetRows.filter(r => !r.skipped).length;
    const skippedCount = presetRows.filter(r => r.skipped).length;
    const countBadge = skippedCount > 0
      ? t('acceptance.blind.cardPresetCounts', { evaluated: evaluatedCount, skipped: skippedCount })
      : t('acceptance.blind.cardPresetEvaluated', { evaluated: evaluatedCount });

    const caseRows = collectBlindCaseRows(presetRows);
    const casesHtml = caseRows.length
      ? `<details class="blind-cases-details">
          <summary>${escapeHtml(t('acceptance.blind.casesSummary', { count: caseRows.length }))}</summary>
          <div class="table-wrap" tabindex="0"><table>
            <thead><tr>
              <th>${escapeHtml(t('acceptance.blind.colPreset'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colCaseId'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colCondition'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colObserved'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colPredicted'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colError'))}</th>
              <th>${escapeHtml(t('acceptance.blind.colAudit'))}</th>
            </tr></thead>
            <tbody>${caseRows.map(cr => {
              const auditParts = [
                `fail:${cr.failedSteps}`,
                cr.carbonImbalancePct != null ? `C:${formatPct(cr.carbonImbalancePct, 2)}` : '',
                cr.outOfWindow ? t('acceptance.blind.outOfWindowTag') : '',
              ].filter(Boolean).join(' · ');
              return `<tr${cr.failedSteps > 0 ? ' class="audit-warn"' : ''}>
                <th scope="row">${escapeHtml(cr.preset)}</th>
                <td>${escapeHtml(cr.caseId)}</td>
                <td>${escapeHtml(cr.condition)}</td>
                <td>${escapeHtml(cr.observed)}</td>
                <td>${escapeHtml(cr.predicted)}</td>
                <td>${escapeHtml(cr.error)}</td>
                <td>${escapeHtml(auditParts)}</td>
              </tr>`;
            }).join('')}</tbody>
          </table></div>
        </details>`
      : '';

    const refSummary = meta?.referenceSummary as Record<string, unknown> | undefined;
    const highlights = refSummary?.frozenAuditHighlights as Record<string, unknown> | undefined;
    const honestGap = formatBlindField(highlights?.honestGap ?? refSummary?.honestGap);
    const caveats = formatDatasetCaveats(meta, dsRes.sourceId);
    const missingItems = formatBlindField(meta?.missingItems);
    const sameLab = datasetIsSameLabExtension({ sourceId: dsRes.sourceId, labLineage: meta?.labLineage });
    const pilotLarge = datasetIsPilotLargeTube({ sourceId: dsRes.sourceId, furnace: meta?.furnace });

    return `<details class="case-row blind-result-card" open>
      <summary>
        <span><strong>${escapeHtml(dsRes.sourceId)}</strong>${shortTitle ? ` · ${escapeHtml(shortTitle)}` : ''} <span class="blind-gas-pill blind-gas-${gas}">${gasTag}</span>${pilotLarge ? ` <span class="blind-meta-pill blind-pilot-pill">${escapeHtml(t('acceptance.blind.pilotLargeTubePill'))}</span>` : ''}${sameLab ? ` <span class="blind-meta-pill blind-lineage-pill">${escapeHtml(t('acceptance.blind.sameLabExtensionPill'))}</span>` : ''} <span class="blind-meta-pill">split=${escapeHtml(dsRes.split ?? 'blind')}</span></span>
        <b>${escapeHtml(countBadge)}</b>
      </summary>
      ${blindPresetAggregateTable(presetRows)}
      ${casesHtml}
      ${caveats ? `<p class="field-hint blind-caveat-note"><strong>${escapeHtml(t('acceptance.blind.caveatsLabel'))}</strong>${escapeHtml(caveats)}</p>` : ''}
      ${honestGap ? `<p class="field-hint blind-honest-gap"><strong>${escapeHtml(t('acceptance.blind.honestGapLabel'))}</strong>${escapeHtml(honestGap)}</p>` : ''}
      ${missingItems ? `<p class="field-hint"><strong>${escapeHtml(t('acceptance.blind.missingItemsLabel'))}</strong>${escapeHtml(missingItems)}</p>` : ''}
    </details>`;
  }).join('');

  return `${provenanceHtml}<div class="blind-results-list">${cardsHtml}</div>`;
}

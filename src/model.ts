import { t } from './i18n.ts';

export const CLOSED_POROSITY_FRACTION = 0.06;
export const STP_T_K = 273.15;
export const STP_P_KPA = 101.325;
export const STP_P_PA = 101325.0;
export const R_GAS = 8.314462618;
export const STP_MOLAR_VOLUME_L = (R_GAS * STP_T_K) / STP_P_KPA;

export const LAYOUT_NAMES = {
  get stack() { return t('layout.stack'); },
  get channel() { return t('layout.channel'); },
  get single() { return t('layout.single'); },
  get annular() { return t('layout.annular'); },
  get rack() { return t('layout.rack'); },
  get staggered() { return t('layout.staggered'); },
  get tube() { return t('layout.tube'); },
};
export type Layout = keyof typeof LAYOUT_NAMES;
export type Route = 'bottom' | 'top' | 'side';
export type Gas = 'methane' | 'propane' | 'argon';
export type HeatingMode = 'resistance' | 'induction' | 'ecvi';
export type SensorLayout = 'none' | 'wall' | 'load' | 'distributed' | 'custom' | 'points';
export const MAX_SENSOR_POINTS = 24;

export interface SensorPoint {
  label: string;
  x: number;
  y: number;
  z: number;
}
export type SolverMode = 'auto' | 'axisymmetric' | '3d';
export type SolverEngine = 'python-fvm' | 'openfoam-cantera';
export type FiberOrientation = 'isotropic' | 'planar-xy' | 'axial-y' | 'cylindrical-radial';
export type MicrostructureModel = 'legacy' | 'ts-bosanquet' | 'rikvold-stell-ts' | 'm7-dual-scale-tow' | 'm8-laminate-crack';
export type KineticsModel =
  | 'legacy'
  | 'm3-lh-saturated'
  | 'm3-lh-pathway'
  | 'm6-propane-pathway'
  | 'm6-high-t-soot'
  | 'm7-high-t-pah-soot'
  | 'm8-propane-pah'
  | 'm9-methane-creck-pah'
  | 'm9-propane-2tier-pah';
export type WallReactionMode = 'off' | 'graphite-wall';
export type BuoyancyMode = 'legacy' | 'off' | 'boussinesq' | 'variable-density';
export type AxialWallProfileMode = 'off' | 'preheat-ramp' | 'trapezoid' | 'tabulated';
export type OvercoatModel = 'off' | 'external-crust';

export const METHANE_KINETICS_MODELS: ReadonlySet<KineticsModel> = new Set([
  'm3-lh-saturated',
  'm3-lh-pathway',
  'm6-high-t-soot',
  'm7-high-t-pah-soot',
  'm9-methane-creck-pah',
]);
export const PROPANE_KINETICS_MODELS: ReadonlySet<KineticsModel> = new Set([
  'm6-propane-pathway',
  'm8-propane-pah',
  'm9-propane-2tier-pah',
]);
export const HIGH_T_METHANE_KINETICS_MODELS: ReadonlySet<KineticsModel> = new Set([
  'm6-high-t-soot',
  'm7-high-t-pah-soot',
  'm9-methane-creck-pah',
]);
export const EXTENDED_TP_KINETICS_MODELS: ReadonlySet<KineticsModel> = new Set([
  'm6-high-t-soot',
  'm7-high-t-pah-soot',
  'm8-propane-pah',
  'm9-methane-creck-pah',
  'm9-propane-2tier-pah',
]);

export function isHighTempMethaneKinetics(model?: KineticsModel): boolean {
  return model != null && HIGH_T_METHANE_KINETICS_MODELS.has(model);
}

export function isExtendedTpKinetics(model?: KineticsModel): boolean {
  return model != null && EXTENDED_TP_KINETICS_MODELS.has(model);
}

export function isKineticsModelCompatibleWithGas(model: KineticsModel, gas: Gas): boolean {
  if (model === 'legacy') return true;
  if (PROPANE_KINETICS_MODELS.has(model)) return gas === 'propane';
  return gas === 'methane';
}

export function temperatureBoundsForKinetics(model?: KineticsModel): [number, number] {
  return isExtendedTpKinetics(model) ? [800, 1450] : [800, 1300];
}

export function pressureBoundsForKinetics(model?: KineticsModel): [number, number] {
  return isExtendedTpKinetics(model) ? [0.25, 100] : [1, 100];
}

export function initialDensityBoundsForMicrostructure(model?: MicrostructureModel): [number, number] {
  return model === 'm8-laminate-crack' ? [0.1, 1.85] : [0.1, 0.6];
}

export function hasNonDefaultM10Buoyancy(config: Partial<Pick<Config, 'buoyancyMode'>>): boolean {
  return (config.buoyancyMode ?? 'legacy') !== 'legacy';
}

export function hasNonDefaultM10AxialProfile(
  config: Partial<Pick<Config, 'axialWallProfileMode' | 'inletGasTempC'>>,
): boolean {
  return (config.axialWallProfileMode ?? 'off') !== 'off'
    || (config.inletGasTempC != null && Number.isFinite(config.inletGasTempC)
      && Math.abs(config.inletGasTempC - 26.85) > 1e-6);
}

export function hasNonDefaultM10Overcoat(config: Partial<Pick<Config, 'overcoatModel'>>): boolean {
  return (config.overcoatModel ?? 'off') !== 'off';
}

export function hasNonDefaultM10Options(
  config: Partial<Pick<Config, 'buoyancyMode' | 'axialWallProfileMode' | 'inletGasTempC' | 'overcoatModel'>>,
): boolean {
  return hasNonDefaultM10Buoyancy(config)
    || hasNonDefaultM10AxialProfile(config)
    || hasNonDefaultM10Overcoat(config);
}
export type ThermalBoundaryMode = 'legacy' | 'danckwerts-pid';
export type SubstepConservationMode = 'legacy-frozen' | 'reconcile-outlet' | 'pfr-damped';
export type TextureDensityModel = 'legacy' | 'zhang2002-h2-ch4';
export type RadiationModel = 'auto' | 'p1' | 'surface' | 'fvDOM';
export type TurbulenceModel = 'laminar' | 'kOmegaSST';
export type GridResolution = 'fast' | 'standard' | 'fine';
// Preserve the saved boolean modes: false = nominal, true = feed hydrogen.
export type SiteSaturation = boolean | 'local';
export type SpeciesConvergenceMode = 'fixed' | 'adaptive';
export type SpeciesStopReason =
  | 'converged'
  | 'fixed_completed'
  | 'max_iterations'
  | 'oscillating'
  | 'diverging'
  | 'non_finite'
  | 'no_reaction'
  | 'skipped'
  | 'cancelled';
export type KineticScaleSource = 'nominal' | 'manual' | 'calibrated' | 'multi-calibrated';
export type SpeciesView = 'c1' | 'c2' | 'c3' | 'c4' | 'c5';
export type InletControlMode = 'flow' | 'velocity';
export type InletVelocityTemperatureBasis = 'inlet' | 'hot-setpoint';
export type InletAreaBasis = 'open-grid' | 'nominal';
export type InletBlockageStatus = 'open' | 'partially-occluded' | 'blocked';

export interface StructuredWarningEntry {
  code: string;
  params?: Record<string, string | number | string[] | null | undefined>;
}

export interface BoundaryAudit {
  slmStandard: {
    temperatureK: number;
    pressureKpa: number;
    gasConstantJMolK: number;
    molarVolumeLPerMol: number;
  };
  controlMode: InletControlMode;
  inletVelocityTemperatureBasis: InletVelocityTemperatureBasis;
  inletAreaBasis: InletAreaBasis;
  route: Route | string;
  solverModeUsed: 'axisymmetric' | '3d' | string;
  isothermal: boolean;
  geometry: {
    nominalApertureBasis: string;
    nominalApertureAreaMm2: number | null;
    unoccludedGridAreaMm2: number | null;
    openGridAreaMm2: number;
    outletOpenGridAreaMm2: number | null;
    inletCellCount: number;
    outletCellCount: number;
    inletRegionCounts: Record<string, number>;
    openVsNominalAreaPct: number | null;
    occludedAreaFraction: number | null;
    blockageStatus: InletBlockageStatus | string;
    inletFallbackRelocated: boolean;
  };
  thermalState: {
    setpointTempK: number;
    inletTempMeanK: number | null;
    inletTempMinK: number | null;
    inletTempMaxK: number | null;
    inletTempHarmonicK: number | null;
    outletTempMeanK: number | null;
    inletTempUniform: boolean | null;
  };
  flowAndVelocity: {
    specifiedFlowSlm: number | null;
    specifiedVelocityMs: number | null;
    effectiveFlowSlm: number | null;
    actualInletVelocityMs: number | null;
    hotEquivalentVelocityOpenGridMs: number | null;
    hotEquivalentVelocityNominalMs: number | null;
    hotToActualVelocityRatio: number | null;
  };
  fluxConservation: {
    analyticalMolarFlowMolS: number | null;
    analyticalCarbonMolarFlowMolS: number | null;
    analyticalMassFlowKgS: number | null;
    discreteFlowMassInflowKgS: number | null;
    discreteFlowMassRelErrPct: number | null;
    discreteFlowVolumetricInflowM3S: number | null;
    discreteSpeciesVolumetricInflowM3S: number | null;
    flowVsSpeciesInletVolRelDiffPct: number | null;
    discreteSpeciesCarbonInflowMolS: number | null;
    discreteSpeciesCarbonRelErrPct: number | null;
    outletNormalVolumetricOutflowM3S: number | null;
    outletNetDivergenceOutflowM3S: number | null;
    outletTangentialFlowFractionPct: number | null;
  };
  warnings: string[];
  warningCodes?: string[];
  warningEntries?: StructuredWarningEntry[];
}

export interface SpeciesConvergenceStep {
  stepIndex: number;
  timeHours: number;
  mode: SpeciesConvergenceMode;
  iterations: number;
  converged: boolean | null;
  stopReason: SpeciesStopReason;
  worstSpecies: string | null;
  worstMetric: string | null;
  updateNorm: number | null;
  speciesUpdateNorm: number | null;
  depositionChange: number | null;
  depositionIntegralChange: number | null;
  linearResidualMax: number | null;
  instantaneousCarbonImbalancePct: number | null;
}

export interface SpeciesConvergenceSummary {
  mode: SpeciesConvergenceMode;
  rtol: number;
  maxIterationsLimit: number;
  relaxation: number;
  atols?: Record<string, number>;
  speciesConverged: boolean | null;
  evaluatedSteps: number;
  convergedSteps: number;
  failedSteps: number;
  noReactionSteps: number;
  skippedSteps: number;
  firstFailureTimeHours: number | null;
  firstFailureReason: SpeciesStopReason | null;
  maxIterations: number;
  minIterations: number;
  totalIterations: number;
  maxUpdateNorm: number | null;
  maxDepositionChange: number | null;
  worstSpecies: string | null;
  stopReasons: SpeciesStopReason[];
}

export interface AssemblyPart {
  id: string;
  label: string;
  role: 'porous' | 'solid' | 'baffle' | 'shroud' | 'heater' | 'tray' | 'post';
  material: string;
  emissivity: number;
  fiberOrientation: FiberOrientation;
  triangles: number[];
}

export interface ProcessSegment {
  hours: number;
  temperature: number;
  pressure: number;
  flow: number;
  ramp: boolean;
  flip: boolean;
  stripDepthMm: number;
  mode?: 'continuous' | 'pulse';
  pulseCycles?: number;
  pulseLowPressureKpa?: number;
  pulseHoldSeconds?: number;
  gasFraction?: number | null;
  carrier?: 'nitrogen' | 'hydrogen' | 'argon' | null;
  targetMeanDensity?: number | null;
  regeometryStrip?: boolean;
}

export interface Config {
  diameter: number;
  height: number;
  layout: Layout;
  layers: number;
  thickness: number;
  tubeHeight: number;
  gap: number;
  loadingDiameter: number;
  channels: number;
  rings: number;
  bore: number;
  rows: number;
  columns: number;
  stagger: number;
  initialDensity: number;
  fiberDensity: number;
  pyrocarbonDensity: number;
  fiberRadiusUm: number;
  poreDiameterLogStd: number;
  route: Route;
  gas: Gas;
  mechanismYaml: string;
  carrier: 'nitrogen' | 'hydrogen' | 'argon';
  fraction: number;
  flow: number | null;
  inletControlMode: InletControlMode;
  inletVelocityMs: number | null;
  inletVelocityTemperatureBasis: InletVelocityTemperatureBasis;
  inletAreaBasis: InletAreaBasis;
  temperature: number;
  pressure: number;
  hours: number;
  schedule: ProcessSegment[];
  feltMesh: number[];
  gravity: number;
  humidityPpm: number;
  heatingMode: HeatingMode;
  radiationMode: 'default' | 'surface';
  couplingMode: 'coupled' | 'two-scale';
  coilCurrent: number;
  coilFrequency: number;
  electrodeCurrent: number;
  sensorLayout: SensorLayout;
  sensorPoints: SensorPoint[];
  inletOpeningMm: number;
  outletOpeningMm: number;
  inletRadiusMm: number;
  outletRadiusMm: number;
  inletX: number; inletY: number; inletZ: number;
  outletX: number; outletY: number; outletZ: number;
  sensor1X: number; sensor1Y: number; sensor1Z: number;
  sensor2X: number; sensor2Y: number; sensor2Z: number;
  sensor3X: number; sensor3Y: number; sensor3Z: number;
  sensorAccuracy: number;
  permeabilityRadial: number;
  permeabilityAxial: number;
  diffusivityRadial: number;
  diffusivityAxial: number;
  kineticScale: number;
  surfaceActivationScale: number;
  hydrogenInhibitionScale: number;
  kineticScaleSource: KineticScaleSource;
  kineticScaleModelVersion: string;
  solverMode: SolverMode;
  solverEngine: SolverEngine;
  radiationModel: RadiationModel;
  fiberOrientation: FiberOrientation;
  assemblyParts: AssemblyPart[];
  openfoamParallelProcs: number;
  openfoamMeshTargetCells: number;
  openfoamTurbulence: TurbulenceModel;
  forchheimerBeta: number;
  em3dEnabled: boolean;
  computeMechanics: boolean;
  zoneTemperatures: number[];
  wallInsulationU: number;
  includeReactionEnthalpy: boolean;
  textureDensityCoupling: boolean;
  hydrogenSiteSaturation: SiteSaturation;
  microstructureModel: MicrostructureModel;
  kineticsModel: KineticsModel;
  wallReactionMode: WallReactionMode;
  thermalBoundaryMode: ThermalBoundaryMode;
  substepConservationMode: SubstepConservationMode;
  textureDensityModel: TextureDensityModel;
  molarExpansionFlow: boolean;
  buoyancyMode: BuoyancyMode;
  axialWallProfileMode: AxialWallProfileMode;
  inletGasTempC: number;
  inletPreheatLengthMm: number;
  outletCooldownLengthMm: number;
  wallInletTempC?: number | null;
  wallOutletTempC?: number | null;
  axialWallProfilePts: [number, number][];
  overcoatModel: OvercoatModel;
  adaptiveTimeStepping: boolean;
  macroSteps: number;
  gridResolution: GridResolution;
  speciesConvergenceMode: SpeciesConvergenceMode;
  speciesRtol: number;
  speciesMaxIterations: number;
  speciesRelaxation: number;
}

export type SimulationConfig = Config;

export interface Cell {
  layer: number;
  ring: number;
  sector: number;
  x: number;
  y: number;
  z: number;
  shape: { kind: 'wedge'; inner: number; outer: number } | { kind: 'block'; width: number; depth: number };
  volume: number;
}

export interface LayerStats {
  volume: number;
  mass: number;
  mean: number;
  min: number;
  max: number;
  tempMean?: number;
  kappaRetention?: number;
  thieleMean?: number;
}

export interface FrameDiagnostics {
  pressureDropPa: number;
  massImbalance: number;
  reynolds: number;
  carbonEfficiency: number;
  meanThiele: number;
  maxThiele: number;
  feltMeanTempC: number;
  feltDeltaTempC: number;
  thermalPowerKw: number;
  emPowerKw: number;
}

export interface Frame {
  time: number;
  densities: number[];
  concentrations: number[];
  speeds: number[];
  mean: number;
  uniformity: number;
  gain: number;
  porosity: number;
  consumedCarbon: number;
  suppliedCarbon: number;
  layerStats?: LayerStats[];
  diagnostics?: FrameDiagnostics;
  overcoatMeanUm?: number;
  overcoatMaxUm?: number;
  overcoatMassG?: number;
}

export interface FlowField {
  nx: number;
  ny: number;
  nz: number;
  velocity: number[] | Float32Array;
  iterations: number;
  massImbalance: number;
  pressureDropPa?: number;
  reynolds?: number;
}

export interface VoxelFields {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dy: number;
  dz: number;
  densityFrames: Float32Array[];
  concentration: Float32Array;
  temperature: Float32Array;
  magnetic?: Float32Array;
  maxMagnetic?: number;
  maxEmPower?: number;
  stageTimes?: number[];
  porosityStages?: Float32Array[];
  temperatureStages?: Float32Array[];
  c1Stages?: Float32Array[];
  c2Stages?: Float32Array[];
  c3Stages?: Float32Array[];
  c4Stages?: Float32Array[];
  c5Stages?: Float32Array[];
  thieleStages?: Float32Array[];
  speedStages?: Float32Array[];
  depositionStages?: Float32Array[];
  poreClosedStages?: Float32Array[];
  pressureStages?: Float32Array[];
  emPowerStages?: Float32Array[];
  jMagStages?: Float32Array[];
  bMagStages?: Float32Array[];
  velocityStages?: Float32Array[];
}

export interface Slice2DFieldSet {
  density: Float32Array;
  porosity: Float32Array;
  temperature: Float32Array;
  c1: Float32Array;
  c2: Float32Array;
  c3: Float32Array;
  c4: Float32Array;
  c5?: Float32Array;
  thiele: Float32Array;
  speed: Float32Array;
  pressure: Float32Array;
  magnetic: Float32Array;
  emPower: Float32Array;
  currentDensity: Float32Array;
}

export interface Slice2DData {
  nx: number;
  ny: number;
  widthMm: number;
  heightMm: number;
  stageTimes: number[];
  stages: Slice2DFieldSet[];
}

export interface ThicknessProfile {
  positions: number[];
  densities: number[];
  thiele: number[];
  crustingRatio: number;
}

export interface DualScaleDiagnostics {
  meanEpsMicro: number;
  meanEpsMacro: number;
  meanMacroCoatingUm: number;
  meanMicroCoatingUm: number;
  meanTowEffectiveness: number;
  closedMicroFraction: number;
  closedMacroFraction: number;
  initialPartition?: Record<string, number>;
}

export interface BuoyancyDiagnostics {
  mode: BuoyancyMode | string;
  grashofNumber: number;
  reynoldsNumber: number;
  richardsonNumber: number;
  rayleighNumber: number;
  pecletNumber: number;
  stokesBuoyancyNumber: number;
  maxBuoyancyVelocityMs: number;
  recirculationFractionPct: number;
  thermalStratificationC: number;
  densityContrastRatio: number;
  outerCouplingIterations: number;
  converged: boolean;
}

export interface AxialWallProfileDiagnostics {
  mode: AxialWallProfileMode | string;
  inletGasTempC: number;
  wallTempMinC: number;
  wallTempMaxC: number;
  inletPreheatLengthMm: number;
  outletCooldownLengthMm: number;
}

export interface OvercoatDiagnostics {
  model: OvercoatModel | string;
  overcoatDepositionPct: number;
  overcoatMassG: number;
  overcoatRemovedG: number;
  meanThicknessUm: number;
  maxThicknessUm: number;
  bottomThicknessUm: number;
  topThicknessUm: number;
  sideThicknessUm: number;
  sealedExternalAreaFractionPct: number;
  externalAreaCm2: number;
  inventoryDefectG: number;
}

export interface NumericalAudit {
  carbonLimitPct?: number;
  carbonImbalancePct: number | null;
  maxInstantaneousCarbonImbalancePct?: number | null;
  carbonImbalanceG: number;
  byproductOutletG?: number;
  byproductFormedG?: number;
  maxFlowImbalancePct: number;
  solidInventoryDefectG: number;
  maxAbsEnergyEquationDefectW: number | null;
  maxFinalResiduals?: Record<string, number | null>;
  speciesConvergence?: SpeciesConvergenceSummary | null;
  molarExpansionRatio?: number | null;
  feltCSumOverCIdeal?: number | null;
  sootCarbonLossPct?: number;
  sootYieldPct?: number;
  sootFluxMolS?: number;
  sootAerosolG?: number;
  peakSootAreaMInv?: number;
  wallDepositionPct?: number;
  wallFluxMolS?: number;
  wallDepositedG?: number;
  outletLightPahPpm?: number | null;
  peakLightPahMolM3?: number | null;
  lightPahCarbonFluxMolS?: number | null;
  outletPahPpm?: number;
  peakPahMolM3?: number;
  pahFluxMolS?: number;
  pahCarbonFluxMolS?: number;
  outletCh4MolPct?: number;
  ch4CarbonFluxMolS?: number;
  maxHydrogenImbalancePct?: number | null;
  overcoatDepositionPct?: number;
  overcoatMassG?: number;
  overcoatRemovedG?: number;
  meanOvercoatThicknessUm?: number;
  maxOvercoatThicknessUm?: number;
  bottomOvercoatThicknessUm?: number;
  topOvercoatThicknessUm?: number;
  sideOvercoatThicknessUm?: number;
  sealedExternalAreaFractionPct?: number;
  overcoatInventoryDefectG?: number;
}

export interface CarbonBalance {
  timeHours: number;
  inletRateGps: number;
  outletRateGps: number;
  depositionRateGps: number;
  inletG: number;
  outletG: number;
  byproductOutletG?: number;
  depositedG: number;
  removedG?: number;
  imbalanceG: number;
  instantaneousImbalancePct?: number | null;
  sootCarbonLossPct?: number;
  sootYieldPct?: number;
  sootFluxMolS?: number;
  sootAerosolG?: number;
  peakSootAreaMInv?: number;
  wallDepositionPct?: number;
  wallFluxMolS?: number;
  wallDepositedG?: number;
  outletLightPahPpm?: number | null;
  peakLightPahMolM3?: number | null;
  lightPahCarbonFluxMolS?: number | null;
  outletPahPpm?: number;
  peakPahMolM3?: number;
  pahFluxMolS?: number;
  pahCarbonFluxMolS?: number;
  outletCh4MolPct?: number;
  ch4CarbonFluxMolS?: number;
  hydrogenImbalancePct?: number | null;
  overcoatG?: number;
  overcoatRateGps?: number;
  overcoatDepositionPct?: number;
  overcoatRemovedG?: number;
}

export interface SimulationDiagnostics {
  pressureDropPa: number;
  massImbalancePct: number;
  reynolds: number;
  carbonEfficiencyPct: number;
  meanThiele: number;
  maxThiele: number;
  crustingRatio: number;
  feltMeanTempC: number;
  feltDeltaTempC: number;
  thermalPowerKw: number;
  emPowerKw: number;
  ecviVoltageV: number;
  ecviResistanceOhm: number;
  emApplicable: boolean;
  finalMeanDensity: number;
  finalUniformity: number;
  finalGainG: number;
  finalPorosityPct: number;
  gridShape?: number[];
  meshStats?: { cells: number; domainCells: number; porousCells: number; spacingMm: number[] };
  stageOperations?: Array<{ timeHours: number; flipped: boolean; stripDepthMm: number; removedG: number }>;
  preformProfiles?: Array<{ layer: number; depthMm: number[]; density: number[] }>;
  converged?: boolean;
  speciesIterations?: number;
  speciesConvergence?: SpeciesConvergenceStep[];
  numericalAudit?: NumericalAudit;
  boundaryAudit?: BoundaryAudit;
  flowIterations?: number;
  thermalIterations?: number;
  cacheHit?: boolean;
  residualHistory?: Array<{
    timeHours: number;
    flow: Array<Record<string, number>>;
    thermal: Array<Record<string, number>>;
    species: Array<Record<string, number>>;
  }>;
  carbonBalance?: CarbonBalance[];
  dualScale?: DualScaleDiagnostics;
  buoyancy?: BuoyancyDiagnostics | null;
  axialWallProfile?: AxialWallProfileDiagnostics | null;
  overcoat?: OvercoatDiagnostics | null;
  overcoatDepositionPct?: number;
  overcoatMassG?: number;
  meanOvercoatThicknessUm?: number;
  maxOvercoatThicknessUm?: number;
  sootCarbonLossPct?: number;
  sootYieldPct?: number;
  sootFluxMolS?: number;
  sootAerosolG?: number;
  peakSootAreaMInv?: number;
  wallDepositionPct?: number;
  wallFluxMolS?: number;
  wallDepositedG?: number;
  outletLightPahPpm?: number | null;
  peakLightPahMolM3?: number | null;
  lightPahCarbonFluxMolS?: number | null;
  outletPahPpm?: number;
  peakPahMolM3?: number;
  pahFluxMolS?: number;
  pahCarbonFluxMolS?: number;
  outletCh4MolPct?: number;
  ch4CarbonFluxMolS?: number;
  maxHydrogenImbalancePct?: number | null;
  kineticsProvenance?: Record<string, unknown>;
  microstructureProvenance?: Record<string, unknown>;
  provenance?: {
    kinetics?: Record<string, unknown>;
    microstructure?: Record<string, unknown>;
    [key: string]: unknown;
  };
}

export interface SensorReading {
  id: string;
  label: string;
  quantity: 'temperature' | 'concentration' | 'speed' | 'pressure';
  x: number;
  y: number;
  z: number;
  truth: number;
  measured: number;
  uncertainty: number;
  unit: string;
}

export interface ValidationMetadata {
  quantitativeStatus: 'single-factor-calibrated' | 'uncalibrated-nominal-model' | 'manual-adjusted-unvalidated' | string;
  kineticScale: number;
  kineticScaleSource?: KineticScaleSource;
  accuracyStatement: string;
  windowIssues?: string[];
  windowIssueCodes?: string[];
  windowIssueEntries?: StructuredWarningEntry[];
  literatureConfidence?: 'trend-only' | 'within-case-envelope';
  literatureChecks?: Array<{
    benchmarkId: string;
    status: 'within-envelope' | 'below-envelope' | 'above-envelope' | string;
    finalPorosityPct: number;
    expectedRangePct: [number, number];
    caveat: string;
  }>;
  requiredForPaperReproduction: string[];
}

export interface SootRiskSummary {
  riskIndex: number;
  level: 'low' | 'moderate' | 'high';
  peakLocationMm: [number, number, number];
  recommendation: string;
  sootCarbonLossPct?: number;
  sootYieldPct?: number;
  sootFluxMolS?: number;
  sootAerosolG?: number;
  peakSootAreaMInv?: number;
  wallDepositionPct?: number;
  wallFluxMolS?: number;
  wallDepositedG?: number;
  outletLightPahPpm?: number | null;
  peakLightPahMolM3?: number | null;
  lightPahCarbonFluxMolS?: number | null;
  outletPahPpm?: number;
  peakPahMolM3?: number;
  pahFluxMolS?: number;
  pahCarbonFluxMolS?: number;
  outletCh4MolPct?: number;
  ch4CarbonFluxMolS?: number;
}

export interface LayerMechanicsStats {
  layer: number;
  meanDensity: number;
  crustDeltaDensity: number;
  maxStressMPa: number;
  warpageMm: number;
  riskLevel: 'low' | 'moderate' | 'high';
}

export interface MechanicsReport {
  maxVonMisesMPa: number;
  maxTensileMPa: number;
  delaminationRiskIndex: number;
  delaminationLevel: 'low' | 'moderate' | 'high';
  maxWarpageMm: number;
  coolingDeltaTC: number;
  layers: LayerMechanicsStats[];
}

export interface ArtifactMeta {
  artifactId: string;
  shape: number[];
  fields: string[];
  stageTimes: number[];
  diameterMm: number;
  heightMm: number;
}

export interface OptimizationPoint {
  index: number;
  params: Record<string, number>;
  meanDensity: number;
  uniformity: number;
  crustingRatio: number;
  carbonEfficiencyPct: number;
  sootRiskIndex: number;
  score: number;
  isPareto: boolean;
  config: Config;
}

export interface OptimizationResult {
  evaluatedCount: number;
  paretoIndices: number[];
  recommendedIndex: number;
  surrogateR2: number;
  variables: string[];
  points: OptimizationPoint[];
}

export interface TwinReplayRow {
  label: string;
  predicted: number;
  observed: number;
  error: number;
}

export interface TwinReplayResult {
  runId?: string;
  plcSummary: {
    rowCount: number;
    totalHours: number;
    peakTempC: number;
    meanFlowSlm: number;
    zoneDeltaMaxC: number;
    segmentCount: number;
  };
  metrics: {
    mae: number;
    rmse: number;
    biasPct: number;
  };
  rows: TwinReplayRow[];
  suggestedCalibration?: {
    kineticScale: number;
    pyrocarbonDensity: number;
    improvedRmse: number;
  };
}

export interface Simulation {
  engine?: 'python-fvm-coupled' | 'worker-reduced' | 'openfoam-cantera';
  artifactId?: string;
  sootRisk?: SootRiskSummary;
  mechanics?: MechanicsReport;
  solverModeUsed?: 'axisymmetric' | '3d';
  solverWarnings?: string[];
  solverWarningCodes?: string[];
  solverWarningEntries?: StructuredWarningEntry[];
  solverReductions?: Array<{ id: string; kind: string; role: string; shape: string }>;
  elapsedMs?: number;
  config: Config;
  cells: Cell[];
  frames: Frame[];
  volume: number;
  initialMass: number;
  flow?: FlowField;
  voxel?: VoxelFields;
  slice2d?: Slice2DData;
  streamlinesStages?: number[][][][];
  thicknessProfiles?: ThicknessProfile[];
  sensors?: SensorReading[];
  validation?: ValidationMetadata;
  diagnostics?: SimulationDiagnostics;
  provenance?: {
    parameterHash: string;
    hashFormat: string;
    solverVersion: string;
    gitCommit?: string | null;
    gridResolution: GridResolution;
    kineticScaleSource: KineticScaleSource;
    kineticScaleModelVersion: string;
    speciesConvergenceMode?: SpeciesConvergenceMode;
    inletControlMode?: InletControlMode;
    microstructureModel?: MicrostructureModel;
    kineticsModel?: KineticsModel;
    wallReactionMode?: WallReactionMode;
    fiberOrientation?: FiberOrientation;
    thermalBoundaryMode?: ThermalBoundaryMode;
    substepConservationMode?: SubstepConservationMode;
    textureDensityModel?: TextureDensityModel;
    molarExpansionFlow?: boolean;
    buoyancyMode?: BuoyancyMode;
    axialWallProfileMode?: AxialWallProfileMode;
    overcoatModel?: OvercoatModel;
    kineticsProvenance?: Record<string, unknown>;
    microstructureProvenance?: Record<string, unknown>;
  };
}

export interface SweepPoint {
  value: number;
  meanDensity: number;
  uniformity: number;
  gainG: number;
  porosityPct: number;
  crustingRatio: number;
  meanThiele: number;
  maxThiele: number;
  carbonEfficiencyPct: number;
  feltMeanTempC: number;
  feltDeltaTempC: number;
  pressureDropPa: number;
  thermalPowerKw: number;
  emPowerKw: number;
  config: Config;
}

export interface SweepProgress {
  completed: number;
  total: number;
  value: number;
  point: SweepPoint;
}

export interface SweepResult {
  parameter: string;
  minValue: number;
  maxValue: number;
  steps: number;
  recommendedIndex: number;
  points: SweepPoint[];
}

export type CalibrationMetric = 'massGainG' | 'relativeMassGainPct' | 'meanDensity';

export interface CalibrationPointResult {
  timeHours: number;
  metric: CalibrationMetric;
  observedMassGainG: number;
  predictedMassGainG: number;
  massGainErrorG: number;
  relativeErrorPct: number;
  observedMeanDensity?: number | null;
  predictedMeanDensity: number;
  weight: number;
}

export interface CalibrationResult {
  status: string;
  kineticScale: number;
  kineticScaleModelVersion?: string;
  quality: 'narrow-window-calibrated' | 'approximate-calibrated' | 'poor-fit-do-not-use-quantitatively' | string;
  objective: number;
  rmseG: number;
  maeG: number;
  meanRelativeErrorPct: number;
  maxRelativeErrorPct: number;
  evaluations: Array<{ scale: number; cost: number; elapsedMs: number }>;
  inverseGridResolution?: GridResolution;
  points: CalibrationPointResult[];
  calibratedConfig: Config;
  modelMeaning: {
    fittedParameter: string;
    notFitted: string[];
    validity: string;
  };
  warnings: string[];
}

export type BlindPrecursorGas = 'methane' | 'propane';
export type BlindGridResolution = 'fast' | 'standard' | 'fine';

export interface BlindPresetMetadata {
  id: string;
  label: string;
  microstructureModel: MicrostructureModel;
  kineticsModel: KineticsModel;
  wallReactionMode?: WallReactionMode;
  overcoatModel?: OvercoatModel;
  supportedGases?: BlindPrecursorGas[];
}

export interface BlindGapTarget {
  id: string;
  required: number | string;
  achieved: number | string;
  status: 'met' | 'pilot-met' | 'open' | string;
  detail: string;
}

export interface BlindGapLedger {
  cumulativeCases: number;
  independentLabCases: number;
  fibrousIndependentCases: number;
  cumulativeSpatialReadings: number;
  fibrousSpatialReadings: number;
  propaneCases: number;
  targets: BlindGapTarget[];
}

export interface BlindCatalogDataset {
  sourceId: string;
  citation?: string;
  paper?: string;
  title?: string;
  doi?: string;
  lab?: string;
  labLineage?: string;
  furnace?: string;
  substrate?: string;
  precursor?: string;
  precursorGas?: BlindPrecursorGas;
  supportedPresets?: string[];
  specimens?: string | string[] | number;
  material?: string;
  fixture?: string;
  gasBasis?: string;
  tpHistory?: string;
  measurementMethod?: string;
  uncertainty?: string;
  digitizedFlag?: boolean;
  missingItems?: string | string[];
  caveats?: string | string[];
  explicitCaveats?: string | string[];
  reactorBoundaries?: Record<string, unknown>;
  duplicateCheck?: string;
  split?: string;
  caseCount?: number;
  spatialReadingCount?: number;
  cases?: unknown[];
  referenceSummary?: Record<string, unknown>;
}

export type BlindDatasetSummary = BlindCatalogDataset;

export interface BlindCatalogResponse {
  status?: string;
  protocol?: string;
  catalogVersion?: string;
  split: string;
  scored: boolean;
  scorecard?: null;
  frozenParameters: boolean;
  zeroFitting: boolean;
  datasetCount?: number;
  note?: string;
  frozenModelPresets?: BlindPresetMetadata[];
  datasets: BlindCatalogDataset[];
  excludedCandidates?: Array<{ paper: string; doi?: string; reason: string }>;
  gapLedger?: BlindGapLedger;
}

export interface BlindValidationRunRequest {
  datasetIds: string[];
  modelPresets: string[];
  grid: 'fast' | 'standard';
  locale?: string;
}

export interface BlindDisplayMetric {
  key: string;
  label: string;
  value: number | string;
  unit: string;
}

export interface BlindDisplaySummary {
  primaryMetrics: BlindDisplayMetric[];
  failedSteps: number;
  maxCarbonImbalancePct?: number | null;
  elapsedSec: number;
}

export interface BlindDisplayCase {
  caseId: string;
  condition: string;
  metricLabel: string;
  observed: string;
  predicted: string;
  error: string;
  errorUnit?: string;
  failedSteps: number;
  carbonImbalancePct?: number | null;
  elapsedSec?: number;
  outOfWindow?: boolean;
}

export interface BlindPresetRunRow {
  modelPreset: string;
  microstructureModel?: string;
  kineticsModel?: string;
  wallReactionMode?: string;
  overcoatModel?: string;
  skipped?: boolean;
  skipCode?: string;
  skipReason?: string;
  failedSteps?: number;
  elapsedSec?: number;
  displaySummary?: BlindDisplaySummary | null;
  displayCases?: BlindDisplayCase[];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  cases?: any[];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  P5?: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  P100?: any;
  predictedRatioP100OverP5?: number;
  targetRatioP100OverP5?: number;
  allCasesRhoRmseGcm3?: number;
  allCasesRhoMaeGcm3?: number;
  allCasesDeltaRhoMapePct?: number;
  openPoreRhoRmseGcm3?: number;
  openPoreDeltaRhoMapePct?: number;
  part2MeanAbsEndErrPct?: number | null;
  part2MeanTransientDmRmse?: number | null;
  part3PureMeanAbsEndErrPct?: number | null;
  part3PureMeanTransientDmRmse?: number | null;
  innerRateRmseUmH?: number | null;
  outerRateRmseUmH?: number | null;
  innerRateMaeUmH?: number | null;
  outerRateMaeUmH?: number | null;
  allRatesRmseUmH?: number | null;
  allRatesMapePct?: number | null;
  cvi3OuterPredUmH?: number | null;
  cvi3OuterOverInnerPred?: number | null;
  outerOverInnerRatio?: number | null;
  all7RmseUmH?: number | null;
  gap9mmRmseUmH?: number | null;
  gap15mmRmseUmH?: number | null;
  gap9mmPeakUmH?: number | null;
  gap15mmPeakUmH?: number | null;
  pred10TorrRatio15Over9?: number | null;
  gapRatio15Over9?: number | null;
  turnoverCaptured?: boolean | null;
  maxOutletCh4MolPct?: number | null;
  maxOutletLightPahPpm?: number | null;
  maxOutletPahPpm?: number | null;
  maxHydrogenImbalancePct?: number | null;
  cvi3OuterCombinedUmH?: number | null;
  cvi3OvercoatMeanUm?: number | null;
  cvi3OuterCombinedOverInner?: number | null;
  outerCombinedUmH?: number | null;
  overcoatMeanUm?: number | null;
  sealedExternalAreaFractionPct?: number | null;
  bottomOvercoatUm?: number | null;
  topOvercoatUm?: number | null;
  table4BottomSpearmanR?: number | null;
  felt1400OvercoatUm?: number | null;
  [key: string]: unknown;
}

export interface BlindDatasetRunResult {
  sourceId: string;
  split?: string;
  metadata?: BlindCatalogDataset;
  groundTruth?: Record<string, unknown>;
  presets?: BlindPresetRunRow[];
  results?: BlindPresetRunRow[];
}

export interface BlindValidationRunResponse {
  status?: string;
  protocol: string;
  split: string;
  scored: boolean;
  scorecard: null;
  frozenParameters: boolean;
  zeroFitting: boolean;
  gridResolution: string;
  datasetIds?: string[];
  modelPresets?: string[];
  elapsedSec: number;
  results?: Record<string, BlindDatasetRunResult> | BlindDatasetRunResult[];
  datasets?: BlindDatasetRunResult[];
}

export interface CampaignIntakeAudit {
  valid: boolean;
  strictReady: boolean;
  isSynthetic: boolean;
  trainRunCount: number;
  holdoutRunCount: number;
  errorCodes: string[];
  errors: string[];
  warningCodes: string[];
  warnings: string[];
}

export type WorkerPhaseKey = 'voxelize' | 'thermalEm' | 'flow' | 'transport' | 'densify' | 'assemble' | 'done';

export interface SimulationProgress {
  step: number;
  totalSteps: number;
  timeHours: number;
  meanDensity: number;
  uniformity: number;
  crustingRatio: number;
  pressureDropPa: number;
  feltMeanTempC: number;
  phase?: string;
  phaseKey?: WorkerPhaseKey;
}

export const DEFAULT: Config & { flow: number; inletControlMode: 'flow'; inletVelocityMs: null } = {
  diameter: 600, height: 900, layout: 'channel', layers: 5,
  loadingDiameter: 74, channels: 18, rings: 3, bore: 30, rows: 3, columns: 3, stagger: 40,
  thickness: 25, tubeHeight: 560, gap: 45, initialDensity: 0.2, fiberDensity: 1.8, pyrocarbonDensity: 2.1, fiberRadiusUm: 4.5, route: 'bottom',
  gas: 'methane', mechanismYaml: '', carrier: 'nitrogen', fraction: 45, flow: 15,
  inletControlMode: 'flow', inletVelocityMs: null, inletVelocityTemperatureBasis: 'hot-setpoint', inletAreaBasis: 'open-grid',
  temperature: 1050, pressure: 10, hours: 100, schedule: [], feltMesh: [],
  gravity: 9.81, humidityPpm: 20, heatingMode: 'resistance', radiationMode: 'default',
  coilCurrent: 350, coilFrequency: 20, electrodeCurrent: 80,
  sensorLayout: 'wall', sensorPoints: [], sensorAccuracy: 2,
  inletOpeningMm: 0, outletOpeningMm: 0, inletRadiusMm: 0, outletRadiusMm: 0,
  inletX: 0, inletY: 0, inletZ: 0, outletX: 0, outletY: 0, outletZ: 0,
  sensor1X: 234, sensor1Y: 0, sensor1Z: 0,
  sensor2X: 0, sensor2Y: 0, sensor2Z: 0,
  sensor3X: 0, sensor3Y: 130, sensor3Z: 0, kineticScale: 1, kineticScaleSource: 'nominal', kineticScaleModelVersion: 'legacy',
  surfaceActivationScale: 1, hydrogenInhibitionScale: 1,
  solverMode: 'auto', solverEngine: 'python-fvm', radiationModel: 'auto', fiberOrientation: 'isotropic',
  assemblyParts: [], openfoamParallelProcs: 4, openfoamMeshTargetCells: 250000,
  openfoamTurbulence: 'laminar', forchheimerBeta: 0, em3dEnabled: false, computeMechanics: false,
  zoneTemperatures: [], wallInsulationU: 5.5, includeReactionEnthalpy: true,
  textureDensityCoupling: false, hydrogenSiteSaturation: false, adaptiveTimeStepping: false,
  microstructureModel: 'legacy', kineticsModel: 'legacy', wallReactionMode: 'off',
  thermalBoundaryMode: 'legacy', substepConservationMode: 'legacy-frozen',
  textureDensityModel: 'legacy', molarExpansionFlow: false,
  buoyancyMode: 'legacy', axialWallProfileMode: 'off',
  inletGasTempC: 26.85, inletPreheatLengthMm: 0, outletCooldownLengthMm: 0,
  wallInletTempC: null, wallOutletTempC: null, axialWallProfilePts: [],
  overcoatModel: 'off',
  couplingMode: 'coupled', macroSteps: 8, gridResolution: 'standard',
  speciesConvergenceMode: 'fixed', speciesRtol: 1e-3, speciesMaxIterations: 40, speciesRelaxation: 1,
  permeabilityRadial: 1, permeabilityAxial: 1, diffusivityRadial: 1, diffusivityAxial: 1, poreDiameterLogStd: 0,
};

export interface ProcessRecipe {
  id: string;
  name: string;
  description: string;
  config: Config;
}

export const PROCESS_RECIPES: ProcessRecipe[] = [
  {
    id: 'standard-ch4',
    get name() { return t('recipe.standard-ch4.name'); },
    get description() { return t('recipe.standard-ch4.description'); },
    config: { ...DEFAULT },
  },
  {
    id: 'two-cycle-flip',
    get name() { return t('recipe.two-cycle-flip.name'); },
    get description() { return t('recipe.two-cycle-flip.description'); },
    config: {
      ...DEFAULT,
      hours: 120,
      schedule: [
        { hours: 60, temperature: 1050, pressure: 10, flow: 15, ramp: false, flip: false, stripDepthMm: 0 },
        { hours: 60, temperature: 1050, pressure: 10, flow: 15, ramp: false, flip: true, stripDepthMm: 2 },
      ],
    },
  },
  {
    id: 'induction-hotwall',
    get name() { return t('recipe.induction-hotwall.name'); },
    get description() { return t('recipe.induction-hotwall.description'); },
    config: {
      ...DEFAULT,
      heatingMode: 'induction',
      coilCurrent: 350,
      coilFrequency: 20,
      temperature: 1080,
      flow: 8,
    },
  },
  {
    id: 'ecvi-inverted',
    get name() { return t('recipe.ecvi-inverted.name'); },
    get description() { return t('recipe.ecvi-inverted.description'); },
    config: {
      ...DEFAULT,
      heatingMode: 'ecvi',
      electrodeCurrent: 120,
      temperature: 950,
      pressure: 10,
      flow: 5,
    },
  },
  {
    id: 'propane-channel',
    get name() { return t('recipe.propane-channel.name'); },
    get description() { return t('recipe.propane-channel.description'); },
    config: {
      ...DEFAULT,
      layout: 'channel',
      bore: 30,
      gas: 'propane',
      carrier: 'hydrogen',
      fraction: 22,
      temperature: 980,
      pressure: 5,
      flow: 15,
    },
  },
  {
    id: 'rack-3d-side',
    get name() { return t('recipe.rack-3d-side.name'); },
    get description() { return t('recipe.rack-3d-side.description'); },
    config: {
      ...DEFAULT,
      layout: 'rack',
      rows: 2,
      columns: 2,
      layers: 4,
      route: 'side',
      solverMode: '3d',
      gridResolution: 'fast',
      macroSteps: 4,
      flow: 10,
      hours: 40,
    },
  },
  {
    id: 'industrial-vertical-tube',
    get name() { return t('recipe.industrial-vertical-tube.name'); },
    get description() { return t('recipe.industrial-vertical-tube.description'); },
    config: {
      ...DEFAULT,
      diameter: 1300,
      height: 900,
      layout: 'tube',
      loadingDiameter: 91,
      thickness: 30,
      tubeHeight: 560,
      layers: 1,
      route: 'bottom',
      solverMode: '3d',
      gridResolution: 'fast',
      macroSteps: 4,
      flow: 25,
    },
  },
];

export const RINGS = 3;
export const SECTORS = 12;
export const MAX_FRAMES = 61;

const ranges: Partial<Record<keyof Config, [number, number]>> = {
  diameter: [30, 1400], height: [80, 2000], layers: [1, 12],
  thickness: [10, 80], tubeHeight: [100, 1600], gap: [5, 100], initialDensity: [0.1, 0.6], fiberDensity: [1.5, 2.3], pyrocarbonDensity: [1.4, 2.25], fiberRadiusUm: [2, 15],
  loadingDiameter: [55, 92], rings: [2, 5], bore: [10, 60],
  channels: [5, 40], rows: [2, 4], columns: [2, 4], stagger: [0, 50],
  fraction: [0, 100], temperature: [800, 1300],
  pressure: [1, 100], hours: [0, 500], gravity: [0, 20], humidityPpm: [0, 5000],
  coilCurrent: [0, 1200], coilFrequency: [1, 100], electrodeCurrent: [0, 500], sensorAccuracy: [0.1, 10],
  kineticScale: [0.02, 50], macroSteps: [2, 16],
  speciesRtol: [1e-6, 1e-1], speciesMaxIterations: [2, 128], speciesRelaxation: [0.2, 1.0],
  surfaceActivationScale: [0.5, 1.5], hydrogenInhibitionScale: [0.1, 10],
  openfoamParallelProcs: [1, 64], openfoamMeshTargetCells: [10000, 5000000], forchheimerBeta: [0, 10000],
  wallInsulationU: [0.5, 80],
  inletGasTempC: [20, 1450], inletPreheatLengthMm: [0, 1600], outletCooldownLengthMm: [0, 1600],
  permeabilityRadial: [0.05, 10], permeabilityAxial: [0.05, 10],
  diffusivityRadial: [0.05, 3], diffusivityAxial: [0.05, 3], poreDiameterLogStd: [0, 1.5],
  inletX: [-700, 700], inletY: [-1000, 1000], inletZ: [-700, 700],
  outletX: [-700, 700], outletY: [-1000, 1000], outletZ: [-700, 700],
  inletOpeningMm: [0, 700], outletOpeningMm: [0, 700], inletRadiusMm: [0, 700], outletRadiusMm: [0, 700],
  sensor1X: [-700, 700], sensor1Y: [-1000, 1000], sensor1Z: [-700, 700],
  sensor2X: [-700, 700], sensor2Y: [-1000, 1000], sensor2Z: [-700, 700],
  sensor3X: [-700, 700], sensor3Y: [-1000, 1000], sensor3Z: [-700, 700],
};

export const CURRENT_KINETIC_MODEL_VERSION = 'methane-li2008-split-v3';

export function validateConfig(value: unknown): Config {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(t('validate.invalidObject'));
  const supplied = value as Record<string, unknown>;
  const config = Object.fromEntries(Object.entries(DEFAULT).map(([key, fallback]) =>
    [key, Object.hasOwn(supplied, key) ? supplied[key] : fallback])) as unknown as Config;
  if (!Array.isArray(config.schedule) || config.schedule.length > 8) throw new Error(t('validate.scheduleMax'));
  if (typeof config.mechanismYaml !== 'string' || config.mechanismYaml.length > 65536) throw new Error(t('validate.mechanismSize'));
  if (config.mechanismYaml && config.gas === 'argon') throw new Error(t('validate.mechanismGas'));
  const validKinetics: KineticsModel[] = [
    'legacy', 'm3-lh-saturated', 'm3-lh-pathway', 'm6-propane-pathway', 'm6-high-t-soot', 'm7-high-t-pah-soot', 'm8-propane-pah', 'm9-methane-creck-pah', 'm9-propane-2tier-pah',
  ];
  const isExtendedTp = isExtendedTpKinetics(config.kineticsModel);
  const [minTempC, maxTempC] = temperatureBoundsForKinetics(isExtendedTp ? config.kineticsModel : 'legacy');
  const [minPressKpa, maxPressKpa] = pressureBoundsForKinetics(isExtendedTp ? config.kineticsModel : 'legacy');
  config.schedule = config.schedule.map((segment, i) => {
    if (!segment || typeof segment.ramp !== 'boolean') throw new Error(t('validate.scheduleFormat'));
    for (const [name, lo, hi] of [['hours', 0.01, 500], ['temperature', minTempC, maxTempC], ['pressure', minPressKpa, maxPressKpa], ['flow', 0.1, 100]] as const) {
      if (!Number.isFinite(segment[name]) || segment[name] < lo || segment[name] > hi) throw new Error(t('validate.segmentRange', { name, lo, hi }));
    }
    const {
      hours, temperature, pressure, flow, ramp, flip = false, stripDepthMm = 0,
      mode = 'continuous', pulseCycles = 0, pulseLowPressureKpa = 0.5, pulseHoldSeconds = 15,
      gasFraction = null, carrier = null, targetMeanDensity = null, regeometryStrip = false,
    } = segment;
    if (typeof flip !== 'boolean' || !Number.isFinite(stripDepthMm) || stripDepthMm < 0 || stripDepthMm > 25) {
      throw new Error(t('validate.cycleOps'));
    }
    if (mode !== 'continuous' && mode !== 'pulse') throw new Error(t('validate.segmentMode'));
    if (!Number.isInteger(pulseCycles) || pulseCycles < 0 || pulseCycles > 5000) throw new Error(t('validate.pulseCycles'));
    if (!Number.isFinite(pulseLowPressureKpa) || pulseLowPressureKpa < 0.05 || pulseLowPressureKpa > 50) throw new Error(t('validate.pulseLowPressure'));
    if (!Number.isFinite(pulseHoldSeconds) || pulseHoldSeconds < 1 || pulseHoldSeconds > 600) throw new Error(t('validate.pulseHold'));
    if (gasFraction !== null && (!Number.isFinite(gasFraction) || gasFraction < 0 || gasFraction > 100)) throw new Error(t('validate.segmentGasFraction'));
    if (carrier !== null && !['nitrogen', 'hydrogen', 'argon'].includes(carrier)) throw new Error(t('validate.segmentCarrier'));
    if (targetMeanDensity !== null && (!Number.isFinite(targetMeanDensity) || targetMeanDensity < 0.2 || targetMeanDensity > 2.1)) throw new Error(t('validate.targetDensity'));
    if (typeof regeometryStrip !== 'boolean') throw new Error(t('validate.regeometryStrip'));
    if (i === 0 && (flip || stripDepthMm > 0)) throw new Error(t('validate.cycleOpsFirstSeg'));
    return {
      hours, temperature, pressure, flow, ramp, flip, stripDepthMm,
      mode, pulseCycles, pulseLowPressureKpa, pulseHoldSeconds,
      gasFraction, carrier, targetMeanDensity, regeometryStrip,
    };
  });
  if (config.schedule.length) config.hours = Number(config.schedule.reduce((hours, segment) => hours + segment.hours, 0).toPrecision(13));
  if (!Array.isArray(config.feltMesh) || config.feltMesh.length > 45000 || config.feltMesh.length % 9
    || (config.feltMesh.length > 0 && config.feltMesh.length < 36)) throw new Error(t('validate.stlInvalid'));
  if (config.feltMesh.length && config.solverMode === 'axisymmetric') throw new Error(t('validate.stlAxisymmetric'));
  if (config.radiationMode === 'surface' && config.solverMode === 'axisymmetric') throw new Error(t('validate.surfaceRadAxisymmetric'));
  if (config.poreDiameterLogStd && (config.couplingMode === 'two-scale' || config.solverEngine !== 'python-fvm')) {
    throw new Error(t('validate.poreStdEngine'));
  }
  if ((config.textureDensityCoupling || config.hydrogenSiteSaturation)
      && (config.couplingMode === 'two-scale' || config.solverEngine !== 'python-fvm')) {
    throw new Error(t('validate.textureSiteEngine'));
  }
  if (config.hydrogenSiteSaturation && (config.textureDensityCoupling || config.gas !== 'methane' || config.mechanismYaml)) {
    throw new Error(t('validate.siteMethaneOnly'));
  }
  if (!['legacy', 'ts-bosanquet', 'rikvold-stell-ts', 'm7-dual-scale-tow', 'm8-laminate-crack'].includes(config.microstructureModel)
    || !validKinetics.includes(config.kineticsModel)
    || !['off', 'graphite-wall'].includes(config.wallReactionMode)
    || !['legacy', 'danckwerts-pid'].includes(config.thermalBoundaryMode)
    || !['legacy-frozen', 'reconcile-outlet', 'pfr-damped'].includes(config.substepConservationMode)
    || !['legacy', 'zhang2002-h2-ch4'].includes(config.textureDensityModel)
    || !['legacy', 'off', 'boussinesq', 'variable-density'].includes(config.buoyancyMode)
    || !['off', 'preheat-ramp', 'trapezoid', 'tabulated'].includes(config.axialWallProfileMode)
    || !['off', 'external-crust'].includes(config.overcoatModel)) {
    throw new Error(t('validate.unsupportedOption'));
  }
  if (typeof config.molarExpansionFlow !== 'boolean') {
    throw new Error(t('validate.boolFlags'));
  }
  if (config.microstructureModel !== 'legacy'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled')) {
    throw new Error(t(
      config.microstructureModel === 'm8-laminate-crack'
        ? 'validate.m8LaminateEngine'
        : config.microstructureModel === 'm7-dual-scale-tow'
          ? 'validate.m7DualScaleEngine'
          : 'validate.m3MicroEngine',
    ));
  }
  if (METHANE_KINETICS_MODELS.has(config.kineticsModel)
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled'
      || config.gas !== 'methane' || Boolean(config.mechanismYaml))) {
    throw new Error(t(
      config.kineticsModel === 'm9-methane-creck-pah'
        ? 'validate.m9MethaneCreckPahEngine'
        : config.kineticsModel === 'm7-high-t-pah-soot'
          ? 'validate.m7HighTPahSootEngine'
          : config.kineticsModel === 'm6-high-t-soot'
            ? 'validate.m6HighTSootEngine'
            : 'validate.m3KineticsEngine',
    ));
  }
  if (PROPANE_KINETICS_MODELS.has(config.kineticsModel)
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled'
      || config.gas !== 'propane' || Boolean(config.mechanismYaml))) {
    throw new Error(t(
      config.kineticsModel === 'm9-propane-2tier-pah'
        ? 'validate.m9Propane2TierPahEngine'
        : config.kineticsModel === 'm8-propane-pah'
          ? 'validate.m8PropanePahEngine'
          : 'validate.m6PropaneKineticsEngine',
    ));
  }
  if (config.kineticsModel !== 'legacy' && Boolean(config.hydrogenSiteSaturation)) {
    throw new Error(t('validate.m3KineticsSiteExclusive'));
  }
  if (config.wallReactionMode !== 'off'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled'
      || config.gas === 'argon' || Boolean(config.mechanismYaml))) {
    throw new Error(t('validate.m6WallReactionEngine'));
  }
  if (config.thermalBoundaryMode !== 'legacy'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled')) {
    throw new Error(t('validate.m4ThermalEngine'));
  }
  if (config.substepConservationMode !== 'legacy-frozen'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled')) {
    throw new Error(t('validate.m4SubstepEngine'));
  }
  if (config.textureDensityModel !== 'legacy') {
    if (config.textureDensityCoupling !== true) {
      throw new Error(t('validate.m4TextureCoupling'));
    }
    if (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled' || config.gas !== 'methane') {
      throw new Error(t('validate.m4TextureEngine'));
    }
  }
  if (config.molarExpansionFlow
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled' || Boolean(config.mechanismYaml))) {
    throw new Error(t('validate.m4MolarExpansionEngine'));
  }
  if (config.buoyancyMode !== 'legacy'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled')) {
    throw new Error(t('validate.m10BuoyancyEngine'));
  }
  if (config.overcoatModel !== 'off'
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled'
      || Boolean(config.mechanismYaml) || config.gas === 'argon')) {
    throw new Error(t('validate.m10OvercoatEngine'));
  }
  if (config.wallInletTempC === undefined) config.wallInletTempC = null;
  if (config.wallOutletTempC === undefined) config.wallOutletTempC = null;
  if (config.wallInletTempC !== null
    && (typeof config.wallInletTempC !== 'number' || !Number.isFinite(config.wallInletTempC)
      || config.wallInletTempC < 20 || config.wallInletTempC > 1450)) {
    throw new Error(t('validate.paramRange', { key: 'wallInletTempC', lo: 20, hi: 1450 }));
  }
  if (config.wallOutletTempC !== null
    && (typeof config.wallOutletTempC !== 'number' || !Number.isFinite(config.wallOutletTempC)
      || config.wallOutletTempC < 20 || config.wallOutletTempC > 1450)) {
    throw new Error(t('validate.paramRange', { key: 'wallOutletTempC', lo: 20, hi: 1450 }));
  }
  if (!Array.isArray(config.axialWallProfilePts) || config.axialWallProfilePts.length > 64) {
    throw new Error(t('validate.m10Tabulated'));
  }
  config.axialWallProfilePts = config.axialWallProfilePts.map(pt => {
    if (!Array.isArray(pt) || pt.length !== 2
      || typeof pt[0] !== 'number' || typeof pt[1] !== 'number'
      || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error(t('validate.m10Tabulated'));
    }
    return [pt[0], pt[1]] as [number, number];
  });
  if (config.couplingMode === 'two-scale' && (!['stack', 'single'].includes(config.layout) || config.schedule.length || config.feltMesh.length)) {
    throw new Error(t('validate.twoScaleRestrictions'));
  }
  for (let i = 0; i < config.feltMesh.length; i += 3) {
    const [x, y, z] = [config.feltMesh[i], config.feltMesh[i + 1], config.feltMesh[i + 2]];
    if (![x, y, z].every(Number.isFinite) || Math.hypot(x, z) >= config.diameter / 2 || Math.abs(y) >= config.height * 0.41) {
      throw new Error(t('validate.stlBounds'));
    }
  }
  for (const [key, defaultBounds] of Object.entries(ranges)) {
    const bounds = key === 'temperature'
      ? [minTempC, maxTempC]
      : key === 'pressure'
        ? [minPressKpa, maxPressKpa]
        : key === 'initialDensity'
          ? initialDensityBoundsForMicrostructure(config.microstructureModel)
          : defaultBounds;
    const number = config[key as keyof Config];
    if (typeof number !== 'number' || !Number.isFinite(number) || number < bounds[0] || number > bounds[1]) {
      throw new Error(t('validate.paramRange', { key, lo: bounds[0], hi: bounds[1] }));
    }
  }
  if (hasNonDefaultM10AxialProfile(config)
    && (config.solverEngine !== 'python-fvm' || config.couplingMode !== 'coupled')) {
    throw new Error(t('validate.m10AxialWallEngine'));
  }
  if (config.axialWallProfileMode === 'preheat-ramp') {
    if (!(config.inletPreheatLengthMm > 0 && config.inletPreheatLengthMm <= 0.8 * config.height)) {
      throw new Error(t('validate.m10PreheatRamp'));
    }
  } else if (config.axialWallProfileMode === 'trapezoid') {
    const hasLeg = config.inletPreheatLengthMm > 0 || config.outletCooldownLengthMm > 0;
    if (!hasLeg || config.inletPreheatLengthMm + config.outletCooldownLengthMm > 0.9 * config.height) {
      throw new Error(t('validate.m10Trapezoid'));
    }
  } else if (config.axialWallProfileMode === 'tabulated') {
    if (config.axialWallProfilePts.length < 2) {
      throw new Error(t('validate.m10Tabulated'));
    }
    let prevY = -Infinity;
    for (const [yMm, tempC] of config.axialWallProfilePts) {
      if (yMm < 0 || yMm > config.height || yMm <= prevY || tempC < 20 || tempC > 1450) {
        throw new Error(t('validate.m10Tabulated'));
      }
      prevY = yMm;
    }
  }
  if (![config.layers, config.rings, config.rows, config.columns, config.macroSteps, config.openfoamParallelProcs, config.openfoamMeshTargetCells].every(Number.isInteger)) {
    throw new Error(t('validate.integers'));
  }
  if (!Number.isInteger(config.speciesMaxIterations)) {
    throw new Error(t('validate.speciesMaxIterInt'));
  }
  if (!Array.isArray(config.assemblyParts) || config.assemblyParts.length > 32) {
    throw new Error(t('validate.assemblyMax'));
  }
  if (typeof config.em3dEnabled !== 'boolean' || typeof config.computeMechanics !== 'boolean'
    || typeof config.includeReactionEnthalpy !== 'boolean' || typeof config.textureDensityCoupling !== 'boolean'
    || (typeof config.hydrogenSiteSaturation !== 'boolean' && config.hydrogenSiteSaturation !== 'local')
    || typeof config.adaptiveTimeStepping !== 'boolean'
    || typeof config.molarExpansionFlow !== 'boolean') {
    throw new Error(t('validate.boolFlags'));
  }
  if (!Array.isArray(config.zoneTemperatures) || (config.zoneTemperatures.length !== 0 && config.zoneTemperatures.length !== 3)
    || config.zoneTemperatures.some(val => typeof val !== 'number' || !Number.isFinite(val) || val < minTempC || val > maxTempC)) {
    throw new Error(t(isExtendedTp ? 'validate.zoneTempsHighT' : 'validate.zoneTemps'));
  }
  if (typeof config.layout !== 'string' || !Object.hasOwn(LAYOUT_NAMES, config.layout)
    || !['bottom', 'top', 'side'].includes(config.route)
    || !['methane', 'propane', 'argon'].includes(config.gas)
    || !['nitrogen', 'hydrogen', 'argon'].includes(config.carrier)
    || !['resistance', 'induction', 'ecvi'].includes(config.heatingMode)
    || !['default', 'surface'].includes(config.radiationMode)
    || !['auto', 'p1', 'surface', 'fvDOM'].includes(config.radiationModel)
    || !['isotropic', 'planar-xy', 'axial-y', 'cylindrical-radial'].includes(config.fiberOrientation)
    || !['coupled', 'two-scale'].includes(config.couplingMode)
    || !['none', 'wall', 'load', 'distributed', 'custom', 'points'].includes(config.sensorLayout)
    || !['auto', 'axisymmetric', '3d'].includes(config.solverMode)
    || !['python-fvm', 'openfoam-cantera'].includes(config.solverEngine)
    || !['laminar', 'kOmegaSST'].includes(config.openfoamTurbulence)
    || !['fast', 'standard', 'fine'].includes(config.gridResolution)
    || !['fixed', 'adaptive'].includes(config.speciesConvergenceMode)
    || !['flow', 'velocity'].includes(config.inletControlMode)
    || !['inlet', 'hot-setpoint'].includes(config.inletVelocityTemperatureBasis)
    || !['open-grid', 'nominal'].includes(config.inletAreaBasis)
    || !['nominal', 'manual', 'calibrated', 'multi-calibrated'].includes(config.kineticScaleSource)) {
    throw new Error(t('validate.unsupportedOption'));
  }
  const hasSuppliedFlow = Object.hasOwn(supplied, 'flow') && supplied.flow !== undefined;
  const hasSuppliedVelocity = Object.hasOwn(supplied, 'inletVelocityMs') && supplied.inletVelocityMs !== undefined;
  if (config.inletControlMode === 'velocity') {
    if (hasSuppliedFlow && supplied.flow !== null) {
      throw new Error(t('validate.velFlowExclusive'));
    }
    config.flow = null;
    if (typeof config.inletVelocityMs !== 'number' || !Number.isFinite(config.inletVelocityMs)
      || config.inletVelocityMs <= 0 || config.inletVelocityMs > 50) {
      throw new Error(t('validate.velRange'));
    }
    if (config.solverEngine !== 'python-fvm') {
      throw new Error(t('validate.velEngine'));
    }
    if (config.couplingMode !== 'coupled') {
      throw new Error(t('validate.velCoupling'));
    }
    if (config.schedule.length > 0) {
      throw new Error(t('validate.velSchedule'));
    }
  } else {
    if (hasSuppliedVelocity && supplied.inletVelocityMs !== null) {
      throw new Error(t('validate.flowVelExclusive'));
    }
    config.inletVelocityMs = null;
    if (config.flow === null || config.flow === undefined) {
      throw new Error(t('validate.flowRequired'));
    }
    if (typeof config.flow !== 'number' || !Number.isFinite(config.flow) || config.flow < 0.1 || config.flow > 100) {
      throw new Error(t('validate.flowRange'));
    }
  }
  if (config.speciesConvergenceMode === 'adaptive') {
    if (config.solverEngine !== 'python-fvm') {
      throw new Error(t('validate.adaptiveEngine'));
    }
    if (config.mechanismYaml) {
      throw new Error(t('validate.adaptiveMechanism'));
    }
  } else if (config.speciesRelaxation !== 1) {
    throw new Error(t('validate.fixedRelaxation'));
  }
  const fitted = ['calibrated', 'multi-calibrated'].includes(config.kineticScaleSource);
  if (config.gas === 'methane' && fitted && config.kineticScaleModelVersion !== CURRENT_KINETIC_MODEL_VERSION) {
    config.kineticScaleSource = 'manual';
  }
  if ((config.mechanismYaml || config.hydrogenSiteSaturation
    || config.microstructureModel !== 'legacy' || config.kineticsModel !== 'legacy'
    || config.wallReactionMode !== 'off'
    || config.thermalBoundaryMode !== 'legacy'
    || config.substepConservationMode !== 'legacy-frozen'
    || config.textureDensityModel !== 'legacy'
    || config.molarExpansionFlow
    || hasNonDefaultM10Options(config)) && fitted) {
    config.kineticScaleSource = 'manual';
  }
  if (!config.feltMesh.length && loadingHeight(config) * 100 > config.height * 82) {
    throw new Error(t('validate.loadHeight'));
  }
  if (config.layout === 'tube' && !config.feltMesh.length) {
    const outer = config.diameter * config.loadingDiameter / 100;
    if (outer - 2 * config.thickness < 20) throw new Error(t('validate.tubeWall'));
  }
  if (config.solverMode === 'axisymmetric' && (config.route === 'side'
    || [config.inletX, config.inletZ, config.outletX, config.outletZ].some(val => Math.abs(val) > 1e-9))) {
    throw new Error(t('validate.eccentricAxisymmetric'));
  }
  const maxOpening = config.route === 'side' ? Math.min(config.diameter, config.height) / 2 : config.diameter / 2;
  for (const port of ['inlet', 'outlet'] as const) {
    if (config[`${port}OpeningMm`] > maxOpening) {
      throw new Error(t('validate.portOpeningMax', { port: t(port === 'inlet' ? 'spatial.inlet' : 'spatial.outlet'), max: maxOpening }));
    }
  }
  if (!Array.isArray(config.sensorPoints) || config.sensorPoints.length > MAX_SENSOR_POINTS) {
    throw new Error(t('validate.sensorMax', { max: MAX_SENSOR_POINTS }));
  }
  const labels = new Set<string>();
  config.sensorPoints = config.sensorPoints.map(point => {
    const label = typeof point?.label === 'string' ? point.label.trim() : '';
    if (!label || [...label].length > 24 || /[\u0000-\u001f\u007f]/.test(label) || labels.has(label)) {
      throw new Error(t('validate.sensorName'));
    }
    const { x, y, z } = point;
    if (![x, y, z].every(Number.isFinite)) throw new Error(t('validate.sensorCoordsMissing'));
    if (Math.abs(x) > 700 || Math.abs(y) > 1000 || Math.abs(z) > 700) throw new Error(t('validate.sensorCoordsRange'));
    if (config.sensorLayout === 'points' && (Math.hypot(x, z) > config.diameter / 2 || Math.abs(y) > config.height / 2)) {
      throw new Error(t('validate.sensorOutOfFurnace', { label }));
    }
    labels.add(label);
    return { label, x, y, z };
  });
  return config;
}

export function layerCount(config: Config): number {
  return config.layout === 'single' || config.layout === 'tube' ? 1 : config.layers;
}

export function loadingHeight(config: Config): number {
  if (config.layout === 'tube') return config.tubeHeight;
  const count = layerCount(config);
  return count * config.thickness + (count - 1) * config.gap;
}

export function sensorPositions(config: Config): SensorPoint[] {
  const { sensorLayout: layout } = config;
  if (layout === 'points') return config.sensorPoints;
  if (layout === 'custom') {
    return [
      { label: '自定义1', x: config.sensor1X, y: config.sensor1Y, z: config.sensor1Z },
      { label: '自定义2', x: config.sensor2X, y: config.sensor2Y, z: config.sensor2Z },
      { label: '自定义3', x: config.sensor3X, y: config.sensor3Y, z: config.sensor3Z },
    ];
  }
  const points: SensorPoint[] = [];
  const offsets = [-0.34, 0, 0.34];
  if (layout === 'wall' || layout === 'distributed') {
    offsets.forEach((offset, index) =>
      points.push({ label: `壁面${index + 1}`, x: config.diameter * 0.39, y: offset * config.height, z: 0 }));
  }
  if (layout === 'load' || layout === 'distributed') {
    offsets.forEach((offset, index) =>
      points.push({ label: `装填${index + 1}`, x: 0, y: offset * loadingHeight(config), z: 0 }));
  }
  return points;
}

export function portGeometry(config: Config, port: 'inlet' | 'outlet') {
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const opening = config[`${port}OpeningMm`];
  const clamp = (value: number, limit: number) => Math.max(-limit, Math.min(limit, value));
  if (config.route === 'side') {
    const halfY = opening || 0.30 * config.height;
    const halfZ = opening || 0.26 * radius;
    const y = clamp(config[`${port}Y`], halfHeight - halfY);
    const z = clamp(config[`${port}Z`], radius - halfZ);
    const sign = port === 'inlet' ? -1 : 1;
    return { x: sign * Math.sqrt(Math.max(0, radius ** 2 - z ** 2)), y, z, halfY, halfZ, sign, ring: 0 };
  }
  const halfZ = opening || 0.24 * radius;
  const x = config[`${port}X`];
  const z = config[`${port}Z`];
  const distance = Math.hypot(x, z);
  const scale = distance ? Math.min(1, (radius - halfZ) / distance) : 1;
  const sign = (config.route === 'bottom') === (port === 'inlet') ? -1 : 1;
  const ring = !opening && !distance && config.solverMode === 'axisymmetric' ? config[`${port}RadiusMm`] : 0;
  return { x: x * scale, y: sign * halfHeight, z: z * scale, halfY: 0, halfZ, sign, ring };
}

export function isRack(config: Config): boolean {
  return config.layout === 'rack' || config.layout === 'staggered';
}

function radialBands(config: Config): number {
  return config.layout === 'annular' ? config.rings : RINGS;
}

export function createCells(config: Config): Cell[] {
  if (isRack(config)) return createRackCells(config);
  const cells: Cell[] = [];
  if (config.layout === 'tube') {
    const outer = config.diameter * config.loadingDiameter / 200;
    const inner = outer - config.thickness;
    for (let sector = 0; sector < SECTORS; sector++) {
      const angle = (sector + 0.5) * Math.PI * 2 / SECTORS;
      const mid = (inner + outer) / 2;
      cells.push({
        layer: 0, ring: 0, sector, shape: { kind: 'wedge', inner, outer },
        x: mid * Math.cos(angle), y: 0, z: mid * Math.sin(angle),
        volume: Math.PI * (outer ** 2 - inner ** 2) / SECTORS * config.tubeHeight / 1000,
      });
    }
    return cells;
  }
  const count = layerCount(config);
  const radius = config.diameter * config.loadingDiameter / 200;
  const hole = config.layout === 'channel' ? radius * config.bore / 100 : 0;
  const bands = radialBands(config);
  const pitch = (radius - hole) / bands;
  const channel = config.layout === 'annular' ? pitch * config.channels / 100 : 0;
  for (let layer = 0; layer < count; layer++) {
    for (let ring = 0; ring < bands; ring++) {
      const inner = hole + pitch * ring + channel / 2;
      const outer = hole + pitch * (ring + 1) - (ring < bands - 1 ? channel / 2 : 0);
      for (let sector = 0; sector < SECTORS; sector++) {
        const angle = (sector + 0.5) * Math.PI * 2 / SECTORS;
        cells.push({
          layer, ring, sector, shape: { kind: 'wedge', inner, outer },
          x: (inner + outer) / 2 * Math.cos(angle),
          y: layerCenter(config, layer),
          z: (inner + outer) / 2 * Math.sin(angle),
          volume: Math.PI * (outer ** 2 - inner ** 2) / SECTORS * config.thickness / 1000,
        });
      }
    }
  }
  return cells;
}

export function layerCenter(config: Config, layer: number): number {
  return (-loadingHeight(config) + config.thickness) / 2 + layer * (config.thickness + config.gap);
}

function createRackCells(config: Config): Cell[] {
  const cells: Cell[] = [];
  const span = config.diameter * config.loadingDiameter / (100 * Math.SQRT2);
  const offset = config.layout === 'staggered' && layerCount(config) > 1 ? config.stagger / 100 : 0;
  const xPitch = span / (config.columns + offset);
  const zPitch = span / config.rows;
  const width = xPitch * (1 - config.channels / 100) / 2;
  const depth = zPitch * (1 - config.channels / 100) / 2;
  for (let layer = 0; layer < layerCount(config); layer++) {
    const xShift = (layer % 2 === 0 ? -1 : 1) * offset * xPitch / 2;
    for (let row = 0; row < config.rows * 2; row++) {
      for (let column = 0; column < config.columns * 2; column++) {
        const x = (Math.floor(column / 2) + 0.5 - config.columns / 2) * xPitch
          + (column % 2 ? width : -width) / 2 + xShift;
        const z = (Math.floor(row / 2) + 0.5 - config.rows / 2) * zPitch
          + (row % 2 ? depth : -depth) / 2;
        cells.push({
          layer, ring: row, sector: column, x, y: layerCenter(config, layer), z,
          shape: { kind: 'block', width, depth }, volume: width * depth * config.thickness / 1000,
        });
      }
    }
  }
  return cells;
}

// Each path receives a disjoint part of the inlet carbon budget.
// Axial flow traverses layers. Side flow traverses cells ordered along x.
function makePaths(cells: Cell[], config: Config): number[][] {
  if (config.route === 'side') {
    // The two halves of each ring receive independent, mirrored flow paths.
    const rack = isRack(config);
    const perLayer = rack ? config.rows * 2 : radialBands(config) * 2;
    const paths: number[][] = Array.from({ length: layerCount(config) * perLayer }, () => []);
    cells.forEach((cell, index) => {
      const side = cell.sector >= SECTORS / 2 ? 1 : 0;
      const slot = rack ? cell.ring : cell.ring * 2 + side;
      paths[cell.layer * perLayer + slot].push(index);
    });
    return paths.map(path => path.sort((a, b) => cells[a].x - cells[b].x));
  }
  const perLayer = cells.length / layerCount(config);
  const paths: number[][] = Array.from({ length: perLayer }, () => []);
  cells.forEach((_, index) => paths[index % perLayer].push(index));
  return config.route === 'top' ? paths.map(path => path.reverse()) : paths;
}

export function velocityToSlm(velocityMs: number, areaM2: number, pressureKpa: number, temperatureK: number): number {
  if (!Number.isFinite(velocityMs) || !Number.isFinite(areaM2) || !Number.isFinite(pressureKpa) || !Number.isFinite(temperatureK)
    || velocityMs <= 0 || areaM2 <= 0 || pressureKpa <= 0 || temperatureK <= 0) {
    return 0;
  }
  return velocityMs * areaM2 * 60000 * (pressureKpa / STP_P_KPA) * (STP_T_K / temperatureK);
}

export function resolveOfflineFlowSlm(config: Config): number {
  if (config.flow != null && Number.isFinite(config.flow)) return config.flow;
  if (config.inletControlMode === 'velocity' && config.inletVelocityMs != null && Number.isFinite(config.inletVelocityMs)) {
    const geom = portGeometry(config, 'inlet');
    const areaMm2 = config.route === 'side'
      ? 4 * geom.halfY * geom.halfZ
      : geom.ring > 0
        ? 2 * Math.PI * geom.ring * 2
        : Math.PI * geom.halfZ * geom.halfZ;
    const tempK = config.inletVelocityTemperatureBasis === 'inlet' ? 300.0 : config.temperature + STP_T_K;
    return Math.max(0.1, velocityToSlm(config.inletVelocityMs, areaMm2 * 1e-6, config.pressure, tempK));
  }
  return DEFAULT.flow;
}

export function simulate(input: Config): Simulation {
  const config = validateConfig(input);
  const cells = createCells(config);
  const volume = cells.reduce((sum, cell) => sum + cell.volume, 0);
  const initialMass = volume * config.initialDensity;
  const paths = makePaths(cells, config);
  const masses = cells.map(() => 0);
  const initialPorosity = Math.max(0.04, 1 - config.initialDensity / config.fiberDensity);
  const maxDensity = config.initialDensity + config.pyrocarbonDensity * Math.max(0, initialPorosity - CLOSED_POROSITY_FRACTION);
  const inletFraction = config.gas === 'argon' ? 0 : config.fraction / 100;
  const concentrations = cells.map(() => inletFraction);
  const speeds = cells.map(() => 0);
  const frames: Frame[] = [];
  const temperatureK = config.temperature + STP_T_K;
  const effectiveFlow = resolveOfflineFlowSlm(config);
  // Illustrative coefficients, deliberately exposed here for future calibration.
  const gasActivity = { methane: 1, propane: 1.6, argon: 0 }[config.gas];
  const carbonAtoms = config.gas === 'propane' ? 3 : 1;
  const carbonPerHour = effectiveFlow * 60 * config.fraction / 100 * carbonAtoms * 12.011 / STP_MOLAR_VOLUME_L
    * (config.gas === 'argon' ? 0 : 1);
  const activation = Math.exp(-125000 / R_GAS * (1 / temperatureK - 1 / 1323.15));
  const carrierActivity = { nitrogen: 1, hydrogen: 0.76, argon: 0.94 }[config.carrier];
  const carrierFactor = 1 + (carrierActivity - 1) * (1 - inletFraction);
  const residenceFactor = (config.diameter / 600) ** 2 * (config.height / 900)
    * (5 / effectiveFlow) * (config.pressure / 10) * (1323.15 / temperatureK);
  const actualFlow = effectiveFlow / 60000 * temperatureK / STP_T_K * STP_P_KPA / config.pressure;
  const openArea = Math.PI * (config.diameter / 2000) ** 2;
  const spacing = layerCount(config) === 1 ? 1 : 0.7 + 0.3 * config.gap / (config.gap + config.thickness);
  const radius = config.diameter * config.loadingDiameter / 200;
  const bands = radialBands(config);
  const access = config.layout === 'channel' ? 1 + 0.2 * config.bore / DEFAULT.bore
    : config.layout === 'annular' || isRack(config) ? 1 + config.channels / 100 : 1;
  const dt = config.hours / 600;
  const pathVolumes = paths.map(path => path.reduce((sum, index) => sum + cells[index].volume, 0));
  const pathWeights = pathVolumes.map(value => value / volume);
  let suppliedCarbon = 0;
  const snapshot = (time: number): void => {
    const densities = cells.map((cell, index) => config.initialDensity + masses[index] / cell.volume);
    cells.forEach((cell, index) => {
      const relativePores = Math.max(0.02, (maxDensity - densities[index]) / (maxDensity - config.initialDensity));
      const radialFraction = Math.hypot(cell.x, cell.z) / (config.diameter / 2);
      speeds[index] = actualFlow / openArea * (1 + 0.4 * radialFraction) / Math.max(0.12, relativePores);
    });
    const gain = masses.reduce((sum, mass) => sum + mass, 0);
    const mean = config.initialDensity + gain / volume;
    const variance = cells.reduce((sum, cell, index) => sum + (densities[index] - mean) ** 2 * cell.volume, 0) / volume;
    frames.push({ time, densities, concentrations: [...concentrations], speeds: [...speeds], mean,
      uniformity: Math.max(0, 100 * (1 - Math.sqrt(variance) / mean)), gain,
      porosity: 100 * (initialPorosity - (mean - config.initialDensity) / config.pyrocarbonDensity), consumedCarbon: gain, suppliedCarbon });
  };
  snapshot(0);
  for (let step = 1; step <= 600; step++) {
    suppliedCarbon += carbonPerHour * dt;
    paths.forEach((path, pathIndex) => {
      let available = carbonPerHour * dt * pathWeights[pathIndex];
      const inlet = available;
      path.forEach(index => {
        const cell = cells[index];
        const density = config.initialDensity + masses[index] / cell.volume;
        const relativePores = Math.max(0, (maxDensity - density) / (maxDensity - config.initialDensity));
        const edgeAccess = cell.shape.kind === 'block' ? 0.82 + 0.18 * Math.hypot(cell.x, cell.z) / radius
          : 0.62 + 0.38 * (cell.ring + 1) / bands;
        const exposure = cell.volume / pathVolumes[pathIndex];
        const reaction = config.kineticScale * 0.48 * activation * gasActivity * carrierFactor * residenceFactor
          * edgeAccess * access * spacing * relativePores ** 2 * exposure;
        concentrations[index] = inlet > 0 ? Math.min(inletFraction, inletFraction * (available / inlet)) : inletFraction;
        const capacity = Math.max(0, (maxDensity - density) * cell.volume);
        const deposited = Math.min(available * (1 - Math.exp(-reaction)), capacity);
        masses[index] += deposited;
        available -= deposited;
      });
    });
    if (step % 10 === 0) snapshot(step * dt);
  }
  return { config, cells, frames, volume, initialMass };
}

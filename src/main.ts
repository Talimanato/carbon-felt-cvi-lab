import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import './style.css';
import './ui/studies.css';
import {
  CURRENT_KINETIC_MODEL_VERSION,
  DEFAULT,
  LAYOUT_NAMES,
  PROCESS_RECIPES,
  STP_MOLAR_VOLUME_L,
  STP_P_KPA,
  hasNonDefaultM10Options,
  initialDensityBoundsForMicrostructure,
  isExtendedTpKinetics,
  isKineticsModelCompatibleWithGas,
  pressureBoundsForKinetics,
  temperatureBoundsForKinetics,
  validateConfig,
  layerCount,
  loadingHeight,
  MAX_SENSOR_POINTS,
  portGeometry,
  sensorPositions,
  createCells,
  isRack,
  type CalibrationMetric,
  type CalibrationResult,
  type Config,
  type GridResolution,
  type InletAreaBasis,
  type InletControlMode,
  type InletVelocityTemperatureBasis,
  type KineticsModel,
  type MicrostructureModel,
  type SensorPoint,
  type Simulation,
  type SimulationProgress,
  type SpeciesConvergenceMode,
  type SweepResult,
} from './model';
import {
  FurnaceScene,
  fieldBounds,
  type CameraPreset,
  type DiagnosticOverlay,
  type EmView,
  type ProbeReadout,
  type PlacementSurface,
  type SpatialPoint,
  type RenderStyle,
  type SliceAxis,
  type SpeciesView,
  type ViewMode,
} from './scene';
import { colormapCssGradient, type ColormapName } from './scene-textures';
import { generateArrangement, type ArrangementObject } from './arrangement';
import {
  constrainArrangement,
  copyArrangementHeight,
  fitArrangementPosition,
  MAX_ARRANGEMENT_VALUE,
  moveArrangementObject,
  sanitizeArrangement,
  updateArrangementForPreset,
  verticalSizeOf,
} from './physics/arrangement-edit';
import {
  ApiError,
  calculate,
  calculateBackground,
  calculateLocalTrial,
  cancelBackgroundJob,
  checkBackendHealth,
  exportOpenFoamCase,
  fetchAuthStatus,
  fetchBackgroundJobResult,
  getWorkerUnsupportedReason,
  listBackgroundJobs,
  logoutUser,
  requestStudy,
  runCalibration,
  runLiteratureValidation,
  runSweep,
  translateWorkerPhase,
  type AuthStatus,
  type BackendHealthStatus,
  type PersistedJobSummary,
} from './simulation-client';
import { icon, element, escapeHtml } from './ui/dom';
import { renderApp } from './workbench';
import { generateEngineeringReportHtml } from './ui/report';
import { StudiesPanel } from './ui/studies';
import {
  axialWallProfileModeOptions,
  buoyancyModeOptions,
  carbonStatus,
  formatAxialWallProfilePts,
  formatBoundaryWarnings,
  formatSolverWarnings,
  formatValidationAccuracy,
  inletVelocityOnModeSwitch,
  isSpeciesConvergenceFailed,
  kineticsModelOptions,
  microstructureModelOptions,
  overcoatModelOptions,
  parseAxialWallProfileMode,
  parseAxialWallProfilePtsText,
  parseBuoyancyMode,
  parseKineticsModel,
  parseMicrostructureModel,
  parseOvercoatModel,
  parseSiteModel,
  parseSubstepConservationMode,
  parseTextureDensityModel,
  parseThermalBoundaryMode,
  parseWallReactionMode,
  siteModelOptions,
  speciesConvergenceShortStatus,
  speciesRelaxationOnModeSwitch,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  wallReactionModeOptions,
} from './ui/acceptance';
import { FurnaceCampaign } from './ui/furnace-campaign';
import { FieldProbe } from './ui/field-probe';
import { createVtu } from './field-data';
import { recordRun } from './ui/run-history';
import { readSchedule, renderSchedule } from './ui/process-editor';
import { compareFieldsMarkup, updateComparisonFields } from './ui/compare-fields';
import {
  applyStaticLocale,
  formatSensorLabel,
  getLocale,
  initLocale,
  onLocaleChange,
  setLocale,
  t,
  tFor,
  type MessageKey,
} from './i18n.ts';
import {
  SpatialBlueprint,
  clampPortPoint,
  clampSensorPoint,
  type BlueprintPoint,
  type BlueprintTarget,
} from './ui/spatial-map';
import {
  SWEEP_PARAMS,
  chart,
  calibrationPanel,
  comparison,
  layerTable,
  profileChart,
  sensorTable,
  sweepBoundsForParameter,
  sweepPanel,
  type CalibrationFormState,
  type SweepFormState,
} from './ui/results';

function restoredHoldHours(value: unknown, config: Config): number {
  return config.schedule.length && typeof value === 'number' && value >= 0 && value <= 500
    ? value
    : config.hours;
}

function isLegacyDefaultConfig(cfg: Config): boolean {
  return cfg.layout === 'stack'
    && cfg.layers === 6
    && cfg.thickness === 35
    && cfg.gap === 35
    && cfg.loadingDiameter === 78
    && cfg.flow === 5
    && cfg.fraction === 35
    && cfg.hours === 60
    && cfg.schedule.length === 0
    && cfg.feltMesh.length === 0;
}

let storedConfig: Config = { ...DEFAULT };
let manualHoldHours = DEFAULT.hours;
let baselineConfig: Config | null = null;
let arrangement: ArrangementObject[] = generateArrangement(DEFAULT);
let baselineArrangement: ArrangementObject[] | null = null;
let resultArrangement: ArrangementObject[] | null = null;
try {
  const saved = localStorage.getItem('cvi-lab-v1');
  if (saved) {
    const parsed = JSON.parse(saved);
    const loaded = validateConfig(parsed.config);
    if (isLegacyDefaultConfig(loaded) && !parsed.migratedDefaultV2) {
      storedConfig = { ...DEFAULT };
      manualHoldHours = DEFAULT.hours;
      arrangement = generateArrangement(storedConfig);
    } else {
      storedConfig = loaded;
      manualHoldHours = restoredHoldHours(parsed.manualHoldHours, storedConfig);
      arrangement = sanitizeArrangement(parsed.arrangement) ?? generateArrangement(storedConfig);
    }
    baselineConfig = parsed.baseline ? validateConfig(parsed.baseline) : null;
    baselineArrangement = sanitizeArrangement(parsed.baselineArrangement);
  }
} catch {
  /* Unavailable storage or outdated format falls back to default config. */
}

let result: Simulation | null = null;
let needsSceneReset = false;
let baseline: Simulation | null = null;
let baselineGeneration = 0;
let sweepSnapshot: { result: SweepResult; manualHoldHours: number; arrangement: ArrangementObject[] } | null = null;
const sweepState: SweepFormState = {
  parameter: 'temperature',
  minValue: 950,
  maxValue: 1180,
  steps: 6,
  running: false,
};
let calibrationResult: CalibrationResult | null = null;
let literatureValidation: any = null;
const calibrationState: CalibrationFormState = {
  metric: 'massGainG',
  rawRows: '',
  running: false,
};
let activeCalibrationAbort: AbortController | null = null;

let frameIndex = 0;
let mode: ViewMode = 'density';
let speciesView: SpeciesView = 'c1';
let emView: EmView = storedConfig.heatingMode === 'ecvi' ? 'j' : 'b';
let renderStyle: RenderStyle = 'scientific';
let colormap: ColormapName = 'viridis';
let sliceAxis: SliceAxis = 'none';
let sliceOffset = 0;
let manualSlice = false;
let manualColormap = false;
let streamlinesVisible = true;
let sensorsVisible = true;
let copperVisible = true;
let cutaway = false;

let playing = false;
let playTimer: number | undefined;
let view: 'trend' | 'layers' | 'profile' | 'sensors' | 'sweep' | 'calibration' | 'compare' | 'studies' = 'trend';
const studies = new StudiesPanel();
const campaign = new FurnaceCampaign();
const fieldProbe = new FieldProbe();
let dirty = false;
let currentGeometry = '';
let formRevision = 0;
let simRunCounter = 0;
let activeSimAbort: AbortController | null = null;
let activeSweepAbort: AbortController | null = null;
let selectedObjectId = arrangement.find(item => item.role === 'porous')?.id ?? arrangement[0]?.id ?? '';
let selectedSensorIndex = 0;
type ConfigTab = 'process' | 'loading' | 'spatial' | 'solver';
type SpatialPane = 'objects' | 'ports' | 'sensors';
let activeConfigTab: ConfigTab = 'process';
let activeSpatialPane: SpatialPane = 'objects';
let activePort: 'inlet' | 'outlet' = 'inlet';
let gizmoEnabled = true;
let activeViewportSelection: BlueprintTarget | null = null;
let lastDragPreviewPoint: BlueprintPoint | null = null;
let syncSpatialVisuals: (() => void) | null = null;
let syncActivePortSlider: ((config: Config) => void) | null = null;

type CalcStatusState =
  | { kind: 'ready' | 'dirty' | 'updated' | 'starting' | 'submitting-bg' | 'resuming-bg' | 'prev-done-dirty' | 'done-dirty' | 'aborted' | 'auth-required' | 'failed' | 'loaded-cloud' }
  | { kind: 'done'; cacheHit: boolean; elapsedMs: number; guestLocal?: boolean }
  | { kind: 'live'; progress: SimulationProgress };
let calcStatusState: CalcStatusState = { kind: 'ready' };
let hasRunCleared = false;
let activePlacementText: (() => string) | null = null;
let activePlacementOutOfBounds = false;

initLocale();
renderApp(storedConfig);
renderSchedule(element('#process-segments'), storedConfig);

const panelMedia = matchMedia('(max-width: 1200px)');
type Panel = 'settings' | 'results';
const workbenchEl = document.querySelector<HTMLElement>('.workbench');
function togglePanel(panel: Panel, open: boolean): void {
  element(`#${panel}-panel`).hidden = !open;
  element(`#toggle-${panel}`).setAttribute('aria-expanded', String(open));
  workbenchEl?.classList.toggle(`${panel}-collapsed`, !open);
  if (panel === 'settings') syncSpatialVisuals?.();
}
for (const panel of ['settings', 'results'] as const) {
  element(`#toggle-${panel}`).addEventListener('click', () => {
    const open = element(`#${panel}-panel`).hidden;
    if (open && panelMedia.matches) togglePanel(panel === 'settings' ? 'results' : 'settings', false);
    togglePanel(panel, open);
  });
  element(`#close-${panel}`).addEventListener('click', () => {
    togglePanel(panel, false);
    element(`#toggle-${panel}`).focus();
  });
}
if (panelMedia.matches) {
  togglePanel('settings', false);
  togglePanel('results', false);
}
panelMedia.addEventListener('change', ({ matches }) => {
  if (matches) togglePanel('results', false);
});

function renderProbeHud(readout: ProbeReadout | null): void {
  const hud = document.querySelector<HTMLElement>('#probe-hud');
  if (!hud) return;
  if (!readout) {
    hud.hidden = true;
    return;
  }
  const coords = t('probe.hudCoords', {
    x: readout.xMm.toFixed(0),
    y: readout.yMm.toFixed(0),
    z: readout.zMm.toFixed(0),
  });
  const parts: string[] = [];
  if (readout.density != null) parts.push(`ρ=${readout.density.toFixed(2)}`);
  if (readout.temperature != null) parts.push(`T=${readout.temperature.toFixed(0)}°C`);
  if (readout.pressure != null) parts.push(`ΔP=${readout.pressure.toFixed(3)}Pa`);
  if (readout.speed != null) parts.push(`|u|=${readout.speed.toFixed(3)}m/s`);
  if (readout.bMag != null && storedConfig.heatingMode === 'induction') parts.push(`|B|=${readout.bMag.toFixed(2)}mT`);
  if (readout.jMag != null && storedConfig.heatingMode === 'ecvi') parts.push(`|J|=${readout.jMag.toFixed(0)}A/m²`);
  hud.innerHTML = `<div class="probe-head">${escapeHtml(coords)}</div><div class="probe-val">${escapeHtml(readout.activeLabel)}: ${escapeHtml(readout.activeValue)}</div><div class="probe-sub">${escapeHtml(parts.join(' · '))}</div>`;
  const maxLeft = Math.max(16, window.innerWidth - 286);
  const maxTop = Math.max(76, window.innerHeight - 110);
  const left = Math.max(16, Math.min(maxLeft, readout.clientX + 18));
  const top = Math.max(76, Math.min(maxTop, readout.clientY - 14));
  hud.style.left = `${left}px`;
  hud.style.top = `${top}px`;
  hud.hidden = false;
}

let scene: FurnaceScene | null = null;
try {
  scene = new FurnaceScene(element('#viewport'));
  scene.setProbeHandler(renderProbeHud);
  scene.setContextHandlers(
    () => toast(t('main.webglLost')),
    () => toast(t('main.webglRestored')),
  );
} catch {
  element('#viewport').innerHTML =
    `<div class="webgl-error"><strong data-i18n="main.webglErrorTitle">${escapeHtml(t('main.webglErrorTitle'))}</strong><p data-i18n="main.webglErrorP1">${escapeHtml(t('main.webglErrorP1'))}</p><p data-i18n="main.webglErrorP2">${escapeHtml(t('main.webglErrorP2'))}</p></div>`;
}

function toast(message: string): void {
  const box = element('#toast');
  box.textContent = message;
  box.hidden = false;
  window.clearTimeout(Number(box.dataset.timeout));
  box.dataset.timeout = String(window.setTimeout(() => { box.hidden = true; }, 3500));
}

function persist(): void {
  try {
    localStorage.setItem(
      'cvi-lab-v1',
      JSON.stringify({
        config: storedConfig,
        baseline: baselineConfig,
        arrangement,
        baselineArrangement,
        manualHoldHours,
        migratedDefaultV2: true,
      }),
    );
  } catch {
    toast(t('main.storageBlocked'));
  }
}

function arrangementKey(config: Config): string {
  return JSON.stringify([
    config.diameter,
    config.height,
    config.loadingDiameter,
    config.layout,
    config.layers,
    config.thickness,
    config.layout === 'tube' ? config.tubeHeight : 0,
    config.gap,
    config.bore,
    config.rings,
    config.channels,
    config.rows,
    config.columns,
    config.stagger,
  ]);
}

function effectiveArrangementFor(config: Config): ArrangementObject[] {
  return constrainArrangement(arrangement, config).objects;
}

function geometryKey(config: Config, arr: ArrangementObject[]): string {
  return JSON.stringify([config.diameter, config.height, config.route, config.heatingMode, config.layout,
    portGeometry(config, 'inlet'), portGeometry(config, 'outlet'),
    sensorPositions(config), config.feltMesh, arr]);
}

const gasUnitFactors: Record<string, number> = { kPa: 1, Pa: 1000, Torr: 760 / STP_P_KPA, SLM: 1, sccm: 1000 };

function gasUnitFactor(key: string): number {
  const select = document.querySelector<HTMLSelectElement>('#' + key + '-unit');
  return gasUnitFactors[select?.value ?? ''] ?? 1;
}

function readConfig(mechanismYaml = storedConfig.mechanismYaml, sensorPoints = storedConfig.sensorPoints): Config {
  const form = element<HTMLFormElement>('#config-form');
  const data = new FormData(form);
  const config = { ...storedConfig, ...Object.fromEntries(data) } as Config;
  const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
  if (siteSel?.value) {
    config.hydrogenSiteSaturation = parseSiteModel(siteSel.value);
  } else if (data.has('hydrogenSiteSaturation')) {
    config.hydrogenSiteSaturation = parseSiteModel(String(data.get('hydrogenSiteSaturation')));
  }
  const microSel = form.elements.namedItem('microstructureModel') as HTMLSelectElement | null;
  if (microSel?.value) {
    config.microstructureModel = parseMicrostructureModel(microSel.value);
  }
  const kineticsSel = form.elements.namedItem('kineticsModel') as HTMLSelectElement | null;
  if (kineticsSel?.value) {
    config.kineticsModel = parseKineticsModel(kineticsSel.value);
  }
  const wallSel = form.elements.namedItem('wallReactionMode') as HTMLSelectElement | null;
  if (wallSel?.value) {
    config.wallReactionMode = parseWallReactionMode(wallSel.value);
  }
  const thermalSel = form.elements.namedItem('thermalBoundaryMode') as HTMLSelectElement | null;
  if (thermalSel?.value) {
    config.thermalBoundaryMode = parseThermalBoundaryMode(thermalSel.value);
  }
  const substepSel = form.elements.namedItem('substepConservationMode') as HTMLSelectElement | null;
  if (substepSel?.value) {
    config.substepConservationMode = parseSubstepConservationMode(substepSel.value);
  }
  const texModelSel = form.elements.namedItem('textureDensityModel') as HTMLSelectElement | null;
  if (texModelSel?.value) {
    config.textureDensityModel = parseTextureDensityModel(texModelSel.value);
  }
  const buoyancySel = form.elements.namedItem('buoyancyMode') as HTMLSelectElement | null;
  if (buoyancySel?.value) {
    config.buoyancyMode = parseBuoyancyMode(buoyancySel.value);
  }
  const axialSel = form.elements.namedItem('axialWallProfileMode') as HTMLSelectElement | null;
  if (axialSel?.value) {
    config.axialWallProfileMode = parseAxialWallProfileMode(axialSel.value);
  }
  const overcoatSel = form.elements.namedItem('overcoatModel') as HTMLSelectElement | null;
  if (overcoatSel?.value) {
    config.overcoatModel = parseOvercoatModel(overcoatSel.value);
  }
  const wallTempModeActive = {
    wallInletTempC: config.axialWallProfileMode === 'preheat-ramp' || config.axialWallProfileMode === 'trapezoid',
    wallOutletTempC: config.axialWallProfileMode === 'trapezoid',
  };
  for (const optKey of ['wallInletTempC', 'wallOutletTempC'] as const) {
    const inp = form.elements.namedItem(optKey) as HTMLInputElement | null;
    if (!inp) continue;
    if (!wallTempModeActive[optKey] || inp.disabled) {
      config[optKey] = null;
      continue;
    }
    const rawStr = inp.value.trim();
    if (!rawStr) {
      config[optKey] = null;
    } else {
      const val = inp.valueAsNumber;
      if (!Number.isFinite(val)) throw new Error(t('main.fillAllNumbers'));
      config[optKey] = Number(val.toPrecision(13));
    }
  }
  const ptsArea = form.elements.namedItem('axialWallProfilePtsText') as HTMLTextAreaElement | null;
  if (ptsArea) {
    if (config.axialWallProfileMode !== 'tabulated' || ptsArea.disabled) {
      config.axialWallProfilePts = [];
    } else {
      config.axialWallProfilePts = parseAxialWallProfilePtsText(ptsArea.value.trim());
    }
  }
  config.schedule = readSchedule(element('#process-segments'));
  if (isExtendedTpKinetics(storedConfig.kineticsModel) && !isExtendedTpKinetics(config.kineticsModel) && config.zoneTemperatures.length) {
    const [minTemp, maxTemp] = temperatureBoundsForKinetics(config.kineticsModel);
    config.zoneTemperatures = config.zoneTemperatures.map(val => Math.min(maxTemp, Math.max(minTemp, val)));
  }
  config.feltMesh = storedConfig.feltMesh;
  config.sensorPoints = sensorPoints;
  config.mechanismYaml = mechanismYaml;
  for (const key of Object.keys(DEFAULT) as (keyof Config)[]) {
    if (key === 'flow' || key === 'inletVelocityMs') continue;
    if (typeof DEFAULT[key] === 'boolean') {
      const input = form.elements.namedItem(key) as HTMLInputElement | null;
      if (input && input.type === 'checkbox') {
        (config as unknown as Record<string, unknown>)[key] = input.checked;
      }
      continue;
    }
    if (typeof DEFAULT[key] === 'number') {
      const input = form.elements.namedItem(key) as HTMLInputElement | null;
      if (!input) continue;
      // The inactive port coordinate displays the derived wall/end-face position.
      if (input.disabled && /^(inlet|outlet)[XY]$/.test(key)) continue;
      const value = input.valueAsNumber;
      if (input.disabled && !Number.isFinite(value)) continue;
      if (!Number.isFinite(value)) throw new Error(t('main.fillAllNumbers'));
      if (
        input.disabled &&
        (value < Number(input.min) || value > Number(input.max) || (input.step === '1' && !Number.isInteger(value)))
      ) {
        continue;
      }
      (config as unknown as Record<string, unknown>)[key] = Number((value / gasUnitFactor(key)).toPrecision(13));
    }
  }
  const controlModeSel = form.elements.namedItem('inletControlMode') as HTMLSelectElement | null;
  const controlMode: InletControlMode = (controlModeSel?.value ?? config.inletControlMode) === 'velocity' ? 'velocity' : 'flow';
  config.inletControlMode = controlMode;
  const tempBasisSel = form.elements.namedItem('inletVelocityTemperatureBasis') as HTMLSelectElement | null;
  if (tempBasisSel?.value) {
    config.inletVelocityTemperatureBasis = tempBasisSel.value as InletVelocityTemperatureBasis;
  }
  const areaBasisSel = form.elements.namedItem('inletAreaBasis') as HTMLSelectElement | null;
  if (areaBasisSel?.value) {
    config.inletAreaBasis = areaBasisSel.value as InletAreaBasis;
  }
  if (controlMode === 'velocity') {
    config.flow = null;
    const velInput = form.elements.namedItem('inletVelocityMs') as HTMLInputElement | null;
    const velValue = velInput ? velInput.valueAsNumber : config.inletVelocityMs;
    if (velValue == null || !Number.isFinite(velValue)) {
      throw new Error(t('validate.velRange'));
    }
    config.inletVelocityMs = Number(velValue.toPrecision(13));
  } else {
    config.inletVelocityMs = null;
    const flowInput = form.elements.namedItem('flow') as HTMLInputElement | null;
    const flowValue = flowInput ? flowInput.valueAsNumber : config.flow;
    if (flowValue == null || !Number.isFinite(flowValue)) {
      throw new Error(t('validate.flowRequired'));
    }
    config.flow = Number((flowValue / gasUnitFactor('flow')).toPrecision(13));
  }
  return validateConfig(config);
}

function updatePresetButtons(config: Config): void {
  const sizeKey = `${Math.round(config.diameter)},${Math.round(config.height)}`;
  document.querySelectorAll<HTMLButtonElement>('[data-size]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.size === sizeKey);
  });
}

function syncBoundsForKinetics(form: HTMLFormElement, kineticsModel: KineticsModel, clampToRange = false): void {
  const [minTemp, maxTemp] = temperatureBoundsForKinetics(kineticsModel);
  const [minPress, maxPress] = pressureBoundsForKinetics(kineticsModel);
  const tempInput = form.elements.namedItem('temperature') as HTMLInputElement | null;
  if (tempInput) {
    tempInput.min = String(minTemp);
    tempInput.max = String(maxTemp);
    if (clampToRange && Number.isFinite(tempInput.valueAsNumber)) {
      if (tempInput.valueAsNumber > maxTemp) tempInput.value = String(maxTemp);
      else if (tempInput.valueAsNumber < minTemp) tempInput.value = String(minTemp);
    }
  }
  const pressInput = form.elements.namedItem('pressure') as HTMLInputElement | null;
  if (pressInput) {
    const pFactor = gasUnitFactor('pressure');
    const minDisplay = Number((minPress * pFactor).toPrecision(13));
    const maxDisplay = Number((maxPress * pFactor).toPrecision(13));
    pressInput.min = String(minDisplay);
    pressInput.max = String(maxDisplay);
    if (clampToRange && Number.isFinite(pressInput.valueAsNumber)) {
      if (pressInput.valueAsNumber < minDisplay) pressInput.value = String(minDisplay);
      else if (pressInput.valueAsNumber > maxDisplay) pressInput.value = String(maxDisplay);
    }
  }
  const segHost = document.querySelector<HTMLElement>('#process-segments');
  if (segHost) {
    segHost.querySelectorAll<HTMLInputElement>('input[data-segment-key="temperature"]').forEach(inp => {
      inp.min = String(minTemp);
      inp.max = String(maxTemp);
      if (clampToRange && Number.isFinite(inp.valueAsNumber)) {
        if (inp.valueAsNumber > maxTemp) inp.value = String(maxTemp);
        else if (inp.valueAsNumber < minTemp) inp.value = String(minTemp);
      }
    });
    segHost.querySelectorAll<HTMLInputElement>('input[data-segment-key="pressure"]').forEach(inp => {
      inp.min = String(minPress);
      inp.max = String(maxPress);
      if (clampToRange && Number.isFinite(inp.valueAsNumber)) {
        if (inp.valueAsNumber < minPress) inp.value = String(minPress);
        else if (inp.valueAsNumber > maxPress) inp.value = String(maxPress);
      }
    });
  }
  const sweepBounds = sweepBoundsForParameter(sweepState.parameter, kineticsModel);
  if (sweepBounds) {
    const sweepMinEl = document.querySelector<HTMLInputElement>('#sweep-min');
    const sweepMaxEl = document.querySelector<HTMLInputElement>('#sweep-max');
    if (sweepMinEl) {
      sweepMinEl.min = String(sweepBounds[0]);
      sweepMinEl.max = String(sweepBounds[1]);
    }
    if (sweepMaxEl) {
      sweepMaxEl.min = String(sweepBounds[0]);
      sweepMaxEl.max = String(sweepBounds[1]);
    }
  }
}

function syncBoundsForMicrostructure(
  form: HTMLFormElement,
  microModel: MicrostructureModel,
  clampToRange = false,
): void {
  const [minDens, maxDens] = initialDensityBoundsForMicrostructure(microModel);
  const densInput = form.elements.namedItem('initialDensity') as HTMLInputElement | null;
  if (densInput) {
    densInput.min = String(minDens);
    densInput.max = String(maxDens);
    if (clampToRange && Number.isFinite(densInput.valueAsNumber)) {
      if (densInput.valueAsNumber > maxDens) densInput.value = String(maxDens);
      else if (densInput.valueAsNumber < minDens) densInput.value = String(minDens);
    }
  }
}

function setForm(config: Config): void {
  const form = element<HTMLFormElement>('#config-form');
  syncBoundsForKinetics(form, config.kineticsModel, false);
  syncBoundsForMicrostructure(form, config.microstructureModel, false);
  for (const [key, value] of Object.entries(config)) {
    const input = form.elements.namedItem(key) as HTMLInputElement | HTMLSelectElement | null;
    if (!input) continue;
    if (input instanceof HTMLInputElement && input.type === 'checkbox') {
      input.checked = Boolean(value);
    } else {
      input.value = value == null
        ? ''
        : typeof value === 'number'
          ? String(Number((value * gasUnitFactor(key)).toPrecision(13)))
          : String(value);
    }
  }
  const ptsArea = form.elements.namedItem('axialWallProfilePtsText') as HTMLTextAreaElement | null;
  if (ptsArea) {
    ptsArea.value = formatAxialWallProfilePts(config.axialWallProfilePts);
  }
  document.querySelectorAll<HTMLButtonElement>('[data-layout]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.layout === config.layout);
  });
  renderSchedule(element('#process-segments'), config);
  updatePresetButtons(config);
}

function setFieldEnabled(form: HTMLFormElement, name: keyof Config, enabled: boolean, hide = false): void {
  const input = form.elements.namedItem(name) as HTMLInputElement | HTMLSelectElement | null;
  if (!input) return;
  input.disabled = !enabled;
  const field = input.closest<HTMLElement>('.field');
  if (field) {
    field.classList.toggle('inactive', !enabled);
    if (hide) field.hidden = !enabled;
  }
}

function syncInletControlFields(form: HTMLFormElement, controlMode: InletControlMode): void {
  const isVelocity = controlMode === 'velocity';
  setFieldEnabled(form, 'flow', !isVelocity, true);
  setFieldEnabled(form, 'inletVelocityMs', isVelocity, true);
  setFieldEnabled(form, 'inletVelocityTemperatureBasis', isVelocity, true);
  setFieldEnabled(form, 'inletAreaBasis', isVelocity, true);
  const basisFields = document.querySelector<HTMLElement>('#inlet-velocity-basis-fields');
  if (basisFields) basisFields.hidden = !isVelocity;
  const flowUnit = document.querySelector<HTMLSelectElement>('#flow-unit');
  if (flowUnit) flowUnit.disabled = isVelocity;
  const flowUnitWrap = document.querySelector<HTMLElement>('#flow-unit-wrap');
  if (flowUnitWrap) flowUnitWrap.classList.toggle('inactive', isVelocity);
  const hint = document.querySelector<HTMLElement>('#inlet-control-hint');
  if (hint) {
    hint.textContent = isVelocity ? t('process.inletHintVelocity') : t('process.inletHintFlow');
  }
}

function updateFieldAvailability(config: Config): void {
  const form = element<HTMLFormElement>('#config-form');
  syncInletControlFields(form, config.inletControlMode);
  const isInd = config.heatingMode === 'induction';
  const isEcvi = config.heatingMode === 'ecvi';
  setFieldEnabled(form, 'coilFrequency', isInd, true);
  setFieldEnabled(form, 'coilCurrent', isInd, true);
  setFieldEnabled(form, 'electrodeCurrent', isEcvi, true);

  const rack = isRack(config);
  const isTube = config.layout === 'tube';
  setFieldEnabled(form, 'layers', config.layout !== 'single' && !isTube, true);
  setFieldEnabled(form, 'gap', layerCount(config) > 1, true);
  setFieldEnabled(form, 'tubeHeight', isTube, true);
  setFieldEnabled(form, 'bore', config.layout === 'channel', true);
  setFieldEnabled(form, 'rings', config.layout === 'annular', true);
  setFieldEnabled(form, 'channels', config.layout === 'annular' || rack, true);
  setFieldEnabled(form, 'rows', rack, true);
  setFieldEnabled(form, 'columns', rack, true);
  setFieldEnabled(form, 'stagger', config.layout === 'staggered' && layerCount(config) > 1, true);

  setFieldEnabled(form, 'fraction', config.gas !== 'argon', true);
  const isAdaptiveSpecies = config.speciesConvergenceMode === 'adaptive';
  setFieldEnabled(form, 'speciesRtol', isAdaptiveSpecies, true);
  setFieldEnabled(form, 'speciesMaxIterations', isAdaptiveSpecies, true);
  setFieldEnabled(form, 'speciesRelaxation', isAdaptiveSpecies, true);
  syncBoundsForKinetics(form, config.kineticsModel, false);
  syncBoundsForMicrostructure(form, config.microstructureModel, false);
  const coupledFvm = config.solverEngine === 'python-fvm' && config.couplingMode === 'coupled';
  const coupledFvmBuiltin = coupledFvm && !config.mechanismYaml;
  const microSel = form.elements.namedItem('microstructureModel') as HTMLSelectElement | null;
  if (microSel) {
    for (const opt of Array.from(microSel.options)) {
      opt.disabled = opt.value !== 'legacy' && !coupledFvm;
    }
  }
  const kineticsSel = form.elements.namedItem('kineticsModel') as HTMLSelectElement | null;
  if (kineticsSel) {
    for (const opt of Array.from(kineticsSel.options)) {
      const val = opt.value as KineticsModel;
      opt.disabled = val !== 'legacy' && (!coupledFvmBuiltin || !isKineticsModelCompatibleWithGas(val, config.gas));
    }
  }
  const wallSupported = coupledFvmBuiltin && config.gas !== 'argon';
  const wallSel = form.elements.namedItem('wallReactionMode') as HTMLSelectElement | null;
  if (!wallSupported && wallSel && wallSel.value !== 'off') {
    wallSel.value = 'off';
  }
  setFieldEnabled(form, 'wallReactionMode', wallSupported);
  const buoyancySel = form.elements.namedItem('buoyancyMode') as HTMLSelectElement | null;
  if (!coupledFvm && buoyancySel && buoyancySel.value !== 'legacy') {
    buoyancySel.value = 'legacy';
  }
  setFieldEnabled(form, 'buoyancyMode', coupledFvm);
  const axialSel = form.elements.namedItem('axialWallProfileMode') as HTMLSelectElement | null;
  if (!coupledFvm && axialSel && axialSel.value !== 'off') {
    axialSel.value = 'off';
  }
  setFieldEnabled(form, 'axialWallProfileMode', coupledFvm);
  const axialMode = coupledFvm ? config.axialWallProfileMode : 'off';
  const showInletGasTemp = coupledFvm && (
    axialMode !== 'off'
    || config.thermalBoundaryMode === 'danckwerts-pid'
    || Math.abs(config.inletGasTempC - 26.85) > 1e-6
  );
  const showPreheat = coupledFvm && (axialMode === 'preheat-ramp' || axialMode === 'trapezoid');
  const showCooldown = coupledFvm && axialMode === 'trapezoid';
  const showTabulated = coupledFvm && axialMode === 'tabulated';
  setFieldEnabled(form, 'inletGasTempC', showInletGasTemp, true);
  setFieldEnabled(form, 'inletPreheatLengthMm', showPreheat, true);
  setFieldEnabled(form, 'outletCooldownLengthMm', showCooldown, true);
  setFieldEnabled(form, 'wallInletTempC', showPreheat, true);
  setFieldEnabled(form, 'wallOutletTempC', showCooldown, true);
  const axialFieldsWrap = document.querySelector<HTMLElement>('#axial-wall-profile-fields');
  if (axialFieldsWrap) axialFieldsWrap.hidden = !(showInletGasTemp || showPreheat || showCooldown);
  const ptsWrap = document.querySelector<HTMLElement>('#axial-wall-profile-pts-wrap');
  const ptsArea = document.querySelector<HTMLTextAreaElement>('#axial-wall-profile-pts');
  if (ptsWrap) ptsWrap.hidden = !showTabulated;
  if (ptsArea) ptsArea.disabled = !showTabulated;
  const overcoatSupported = coupledFvmBuiltin && config.gas !== 'argon';
  const overcoatSel = form.elements.namedItem('overcoatModel') as HTMLSelectElement | null;
  if (!overcoatSupported && overcoatSel && overcoatSel.value !== 'off') {
    overcoatSel.value = 'off';
  }
  setFieldEnabled(form, 'overcoatModel', overcoatSupported);
  const hasM3Kinetics = config.kineticsModel !== 'legacy';
  if (hasM3Kinetics) {
    const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
    if (siteSel && siteSel.value !== 'false') siteSel.value = 'false';
  }
  setFieldEnabled(form, 'hydrogenSiteSaturation', !hasM3Kinetics);
  if (!config.textureDensityCoupling) {
    const texModelSel = form.elements.namedItem('textureDensityModel') as HTMLSelectElement | null;
    if (texModelSel && texModelSel.value !== 'legacy') texModelSel.value = 'legacy';
  }
  const fiberHint = document.querySelector<HTMLElement>('#fiber-orientation-hint');
  if (fiberHint) {
    fiberHint.textContent = config.microstructureModel !== 'legacy'
      ? t('solver.fiberHintActive')
      : t('solver.fiberHintInactive');
  }
  document.querySelectorAll<HTMLButtonElement>('[data-route-choice]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.routeChoice === config.route);
  });
  const side = config.route === 'side';
  const number = (mm: number) => Number(mm.toFixed(2));
  const ports = (['inlet', 'outlet'] as const).map(port => {
    const { x, y, z, halfY, halfZ, ring } = portGeometry(config, port);
    const xName = `${port}X` as const, yName = `${port}Y` as const;
    setFieldEnabled(form, xName, !side);
    setFieldEnabled(form, yName, side);
    element<HTMLInputElement>(`[name="${xName}"]`).value = String(side ? number(x) : config[xName]);
    element<HTMLInputElement>(`[name="${yName}"]`).value = String(side ? config[yName] : number(y));
    element<HTMLInputElement>(`[name="${port}OpeningMm"]`).max = String(side
      ? Math.min(config.diameter, config.height) / 2 : config.diameter / 2);
    const opening = ring ? t('spatial.ringOpening', { r: number(ring) })
      : side ? `${number(2 * halfY)}×${number(2 * halfZ)}` : `R${number(halfZ)}`;
    return t('spatial.portHintItem', {
      port: port === 'inlet' ? t('spatial.inletShort') : t('spatial.outletShort'),
      x: number(x),
      y: number(y),
      z: number(z),
      opening,
    });
  });
  element('#port-placement-hint').textContent = ports.join(' · ');
  syncActivePortSlider?.(config);
}

function kindName(kind: ArrangementObject['kind']): string {
  return t(`spatial.kind.${kind}`);
}

function editableObjects(config: Config): ArrangementObject[] {
  return arrangement.filter(item => item.kind !== 'coil' && item.kind !== 'electrode'
    && (item.kind !== 'heater-tube' || config.heatingMode === 'resistance')
    && (!config.feltMesh.length || (item.role !== 'porous' && item.kind !== 'tray' && item.kind !== 'post')));
}

function syncArrangementEditor(config: Config): void {
  const sel = element<HTMLSelectElement>('#arrangement-object');
  const objects = editableObjects(config);
  sel.innerHTML = objects
    .map(
      (item, idx) =>
        `<option value="${escapeHtml(item.id)}">${idx + 1}. ${escapeHtml(item.label || kindName(item.kind))}</option>`,
    )
    .join('');

  if (!objects.some(o => o.id === selectedObjectId)) {
    selectedObjectId = objects.find(o => o.role === 'porous')?.id ?? objects[0]?.id ?? '';
  }
  if (selectedObjectId) sel.value = selectedObjectId;

  const selected = objects.find(o => o.id === selectedObjectId);
  const label = element<HTMLInputElement>('#arrangement-label');
  label.value = selected?.label ?? '';
  label.placeholder = selected ? kindName(selected.kind) : '';
  label.disabled = !selected;
  element<HTMLButtonElement>('#arrangement-copy').disabled = !selected || arrangement.length >= 128;
  element<HTMLButtonElement>('#arrangement-add').disabled = arrangement.length >= 128;
  element<HTMLButtonElement>('#arrangement-remove').disabled = !selected
    || (selected.role === 'porous' && objects.filter(item => item.role === 'porous').length <= 1);
  element<HTMLButtonElement>('[data-place="object"]').disabled = !scene || !selected;
  const types = element<HTMLSelectElement>('#arrangement-type');
  for (const option of types.options) option.disabled = config.feltMesh.length > 0 && option.value !== 'baffle';
  if (types.selectedOptions[0]?.disabled) types.value = 'baffle';
  const arrFields = [
    'x',
    'y',
    'z',
    'rotationY',
    'diameter',
    'innerDiameter',
    'width',
    'depth',
    'thickness',
    'height',
    'spokes',
    'barWidth',
  ] as const;

  for (const field of arrFields) {
    const input = document.querySelector<HTMLInputElement>(`[data-arr-field="${field}"]`);
    if (!input) continue;
    const rawVal = selected ? selected[field] : undefined;
    const applicable = Boolean(selected && typeof rawVal === 'number' && Number.isFinite(rawVal));
    input.disabled = !applicable;
    input.closest<HTMLElement>('.field')!.hidden = !applicable;
    input.value = applicable && typeof rawVal === 'number' ? String(Number(rawVal.toFixed(3))) : '';
  }

  const { issues } = constrainArrangement(arrangement, config);
  element('#arrangement-issues').textContent = [...new Set(issues.map(i => i.message))].join(t('main.issueSep'));
  scene?.setSelectedObject(selectedObjectId);
  syncSpatialVisuals?.();
}

function syncSensorEditor(config: Config): void {
  const points = sensorPositions(config);
  selectedSensorIndex = Math.max(0, Math.min(selectedSensorIndex, points.length - 1));
  const point = points[selectedSensorIndex];
  const custom = config.sensorLayout === 'points';
  const select = element<HTMLSelectElement>('#sensor-point');
  select.replaceChildren(...points.map((item, index) => new Option(formatSensorLabel(item.label), String(index))));
  select.disabled = !points.length;
  select.value = String(selectedSensorIndex);
  element('#sensor-position').hidden = !point;
  const label = element<HTMLInputElement>('#sensor-label');
  label.value = point ? (custom ? point.label : formatSensorLabel(point.label)) : '';
  label.readOnly = !custom;
  for (const axis of ['x', 'y', 'z'] as const) {
    const input = element<HTMLInputElement>(`#sensor-${axis}`);
    input.value = point ? String(Number(point[axis].toFixed(3))) : '';
    input.readOnly = !custom;
  }
  element<HTMLButtonElement>('#sensor-customize').hidden = custom || !point;
  element<HTMLButtonElement>('#sensor-add').disabled = points.length >= MAX_SENSOR_POINTS;
  element<HTMLButtonElement>('#sensor-remove').disabled = !point || !custom;
  element<HTMLButtonElement>('[data-place="sensor"]').disabled = !scene || !custom;
  element('#sensor-placement-hint').textContent = t('spatial.sensorCount', { count: points.length });
  syncSpatialVisuals?.();
}

function updateLabels(config: Config): void {
  element('#stl-status').textContent = config.feltMesh.length ? t('loading.stlLoaded', { count: config.feltMesh.length / 9 }) : t('loading.stlPreset');
  element('#remove-stl').hidden = !config.feltMesh.length;
  element('#mechanism-status').textContent = config.mechanismYaml ? t('process.mechanismLoaded') : t('process.mechanismBuiltin');
  element('#remove-mechanism').hidden = !config.mechanismYaml;
  const layers = layerCount(config);
  const loadH = loadingHeight(config);
  const heatTag =
    config.heatingMode === 'resistance'
      ? t('loading.heatResistance')
      : config.heatingMode === 'induction'
        ? t('loading.heatInduction', { current: config.coilCurrent })
        : t('loading.heatEcvi', { current: config.electrodeCurrent });
  element('#furnace-dimensions').textContent = `Ø ${config.diameter} × ${config.height} mm · ${heatTag}`;
  element('#scene-loading').textContent = t('loading.sceneLoading', { layers, layout: LAYOUT_NAMES[config.layout], height: loadH });
  const feltVolumeCm3 = createCells(config).reduce((sum, cell) => sum + cell.volume, 0);
  const feltVolumeL = feltVolumeCm3 / 1000;
  const feltMassKg = (feltVolumeCm3 * config.initialDensity) / 1000;
  const carbonAtoms = config.gas === 'propane' ? 3 : config.gas === 'methane' ? 1 : 0;
  const supplyNote = (() => {
    if (config.inletControlMode === 'velocity' || config.flow == null) {
      return config.inletVelocityMs != null
        ? t('loading.supplyVelocity', { vel: config.inletVelocityMs })
        : '';
    }
    if (carbonAtoms <= 0 || config.fraction <= 0 || config.hours <= 0) return '';
    const suppliedCarbonKg = (config.flow * (config.fraction / 100) * 60 * config.hours / STP_MOLAR_VOLUME_L) * carbonAtoms * 12.011 / 1000;
    const poreCapacityKg = Math.max(0.01, feltVolumeCm3 * Math.max(0.05, 1 - config.initialDensity / config.fiberDensity) * config.pyrocarbonDensity / 1000);
    const supplyRatio = suppliedCarbonKg / poreCapacityKg;
    return supplyRatio < 0.25
      ? t('loading.supplyLow', { kg: suppliedCarbonKg.toFixed(1) })
      : t('loading.supplyNormal', { kg: suppliedCarbonKg.toFixed(1) });
  })();
  element('#loading-summary').textContent = t('loading.summary', {
    height: loadH,
    pct: ((loadH / config.height) * 100).toFixed(0),
    vol: feltVolumeL.toFixed(1),
    mass: feltMassKg.toFixed(2),
    supply: supplyNote,
  });

  const summaryStrip = document.querySelector<HTMLElement>('#config-summary-strip');
  if (summaryStrip) {
    const inletTag = config.inletControlMode === 'velocity' || config.flow == null
      ? `${config.inletVelocityMs ?? '—'} m/s`
      : `${config.flow} SLM`;
    summaryStrip.innerHTML = `<span>${escapeHtml(t('config.summaryLayers', { layout: LAYOUT_NAMES[config.layout], layers }))}</span><span>${config.temperature}°C · ${config.pressure}kPa</span><span>${escapeHtml(inletTag)} · ${config.hours}h</span>`;
  }

  element('#timeline-end').textContent = `${config.hours} h`;
  const porosity = 100 * (1 - config.initialDensity / config.fiberDensity);
  const customPhysics = config.feltMesh.length || config.mechanismYaml || config.radiationMode === 'surface'
    || config.couplingMode === 'two-scale' || config.poreDiameterLogStd > 0
    || config.hydrogenSiteSaturation || config.textureDensityCoupling
    || config.inletControlMode === 'velocity'
    || config.microstructureModel !== 'legacy' || config.kineticsModel !== 'legacy'
    || config.wallReactionMode !== 'off'
    || config.thermalBoundaryMode !== 'legacy' || config.substepConservationMode !== 'legacy-frozen'
    || config.textureDensityModel !== 'legacy' || config.molarExpansionFlow
    || hasNonDefaultM10Options(config)
    || [config.diffusivityAxial, config.diffusivityRadial, config.permeabilityRadial, config.permeabilityAxial].some(factor => factor !== 1);
  const inWindow = config.schedule.length === 0 && !customPhysics && config.gas === 'methane' && config.heatingMode === 'resistance'
    && config.temperature >= 1070 && config.temperature <= 1100 && config.pressure >= 20 && config.pressure <= 30
    && porosity >= 88 && porosity <= 93 && config.hours <= 144;
  const litEl = document.querySelector<HTMLElement>('#literature-window');
  if (litEl) {
    litEl.hidden = inWindow;
    litEl.textContent = customPhysics ? t('process.litWindowCustom') : t('process.litWindowOut');
  }
  updatePresetButtons(config);
  const hoursInput = element<HTMLInputElement>('input[name="hours"]');
  hoursInput.disabled = config.schedule.length > 0;
  if (hoursInput.disabled) hoursInput.value = String(config.hours);
  else manualHoldHours = config.hours;
  const addSegmentBtn = element<HTMLButtonElement>('#add-process-segment');
  addSegmentBtn.disabled = config.schedule.length >= 8 || config.inletControlMode === 'velocity';
  addSegmentBtn.title = config.inletControlMode === 'velocity' ? t('process.addSegmentVelDisabled') : '';
}

function updateLegend(): void {
  const scale = element('#legend-scale');
  if (renderStyle === 'realistic') {
    element('#legend-title').textContent = t('viewport.legendRealistic');
    scale.style.background = 'linear-gradient(to right, #1f232b, #5a2210, #d85a12, #ffb452, #fff1c9)';
    element('#legend-min').textContent = t('viewport.legendCold');
    element('#legend-mid').textContent = '850°C';
    element('#legend-max').textContent = t('viewport.legendIncandescent');
    return;
  }

  const bounds = fieldBounds(result, mode, speciesView, frameIndex, emView);
  element('#legend-title').textContent = bounds.label;
  scale.style.background = colormapCssGradient(colormap);
  const fmt = (v: number) => {
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    if (Math.abs(v) >= 0.5) return v.toFixed(2);
    if (Math.abs(v) >= 0.01) return v.toFixed(3);
    return v === 0 ? '0' : v.toFixed(4);
  };
  element('#legend-min').textContent = fmt(bounds.min);
  element('#legend-mid').textContent = fmt((bounds.min + bounds.max) * 0.5);
  element('#legend-max').textContent = fmt(bounds.max);
}

function updateDiagnosticsStrip(): void {
  const d = result?.diagnostics;
  const f = result?.frames?.[Math.min(frameIndex, (result?.frames?.length ?? 1) - 1)];
  const fd = f?.diagnostics;

  const dp = fd?.pressureDropPa ?? d?.pressureDropPa;
  const eff = fd?.carbonEfficiency ?? d?.carbonEfficiencyPct;
  const crust = d?.crustingRatio;
  const thiele = fd?.meanThiele ?? d?.meanThiele;
  const dt = fd?.feltDeltaTempC ?? d?.feltDeltaTempC;
  const emPw = fd?.emPowerKw ?? d?.emPowerKw ?? 0;
  const thPw = fd?.thermalPowerKw ?? d?.thermalPowerKw;
  const pw = emPw > 0.001 ? emPw : thPw;

  element('#diag-dp').textContent = dp != null ? (Math.abs(dp) < 1 ? `${dp.toFixed(3)} Pa` : `${dp.toFixed(1)} Pa`) : '--';
  element('#diag-eff').textContent = eff != null ? `${eff.toFixed(1)}%` : '--';
  element('#diag-crust').textContent = crust != null ? `${crust.toFixed(2)}×` : '--';
  element('#diag-thiele').textContent = thiele != null ? `${thiele.toFixed(2)}` : '--';
  element('#diag-dt').textContent = dt != null ? `${dt.toFixed(1)} °C` : '--';
  element('#diag-power').textContent = pw != null ? `${pw.toFixed(2)} kW` : '--';

  const convEl = document.querySelector<HTMLElement>('#diag-convergence');
  if (convEl) {
    if (d) {
      const audit = d.numericalAudit;
      const speciesConv = audit?.speciesConvergence ?? null;
      const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
      const flowFailed = audit ? audit.maxFlowImbalancePct >= 5 : d.converged === false;
      const carbonFailed = audit?.carbonImbalancePct != null && audit.carbonLimitPct != null
        && audit.carbonImbalancePct > audit.carbonLimitPct;
      const anyFailed = flowFailed || carbonFailed || speciesFailed || d.converged === false;
      const statusTag = flowFailed ? t('results.diagFlowFail') : t('results.diagFlowOk');
      const speciesTag = speciesConv ? ` · ${speciesConvergenceShortStatus(speciesConv)}` : '';
      const base = `${statusTag} · ${audit ? carbonStatus(audit) : t('results.diagMassResidual', { pct: d.massImbalancePct.toFixed(2) })}${speciesTag} · Re ${d.reynolds.toFixed(1)}`;
      const ecviSuffix =
        storedConfig.heatingMode === 'ecvi' && d.emApplicable
          ? ` · U=${d.ecviVoltageV.toFixed(1)}V · R=${d.ecviResistanceOhm.toFixed(3)}Ω`
          : '';
      const qStatus = result?.validation?.quantitativeStatus;
      const validationTag = result?.validation?.literatureConfidence === 'trend-only'
        ? t('results.diagTrendOnly')
        : qStatus === 'multi-factor-calibrated' ? t('results.diagMultiCal')
        : qStatus === 'single-factor-calibrated'
        ? t('results.diagSingleCal', { scale: result!.validation!.kineticScale.toFixed(2) })
        : qStatus === 'manual-adjusted-unvalidated'
          ? t('results.diagManual')
          : result?.validation
            ? t('results.diagUncal')
            : '';
      const boundaryWarnings = formatBoundaryWarnings(d.boundaryAudit);
      const boundaryTag = boundaryWarnings.length ? t('results.diagBoundaryWarns', { count: boundaryWarnings.length }) : '';
      convEl.textContent = `${base}${ecviSuffix}${boundaryTag}${validationTag}`;
      const titleParts = [formatValidationAccuracy(result?.validation), ...boundaryWarnings].filter(Boolean);
      convEl.title = titleParts.join('\n');
      convEl.classList.toggle('is-ok', !anyFailed);
      convEl.classList.toggle('is-warn', anyFailed);
    } else {
      convEl.textContent = result?.engine === 'worker-reduced'
        ? t('results.diagOffline')
        : t('results.diagWaiting');
      convEl.classList.remove('is-ok', 'is-warn');
    }
  }
}

function captureStudiesUiState(host: HTMLElement) {
  const detailsOpen = [...host.querySelectorAll<HTMLDetailsElement>('details')].map(d => d.open);
  const transferChecked = host.querySelector<HTMLInputElement>('#matrix-transfer')?.checked;
  const matrixBoundary = host.querySelector<HTMLSelectElement>('#matrix-boundary')?.value;
  const matrixIterations = host.querySelector<HTMLSelectElement>('#matrix-iterations')?.value;
  const validationGrid = host.querySelector<HTMLSelectElement>('#validation-grid')?.value;
  const twinRunName = host.querySelector<HTMLInputElement>('#twin-run-name')?.value;
  const twinFurnaceId = host.querySelector<HTMLInputElement>('#twin-furnace-id')?.value;
  const twinPlcCsv = host.querySelector<HTMLTextAreaElement>('#twin-plc-csv')?.value;
  const twinQcCsv = host.querySelector<HTMLTextAreaElement>('#twin-qc-csv')?.value;
  const twinCalibrate = host.querySelector<HTMLInputElement>('#twin-calibrate')?.checked;
  const optTargetDensity = host.querySelector<HTMLInputElement>('#opt-target-density')?.value;
  const optBudget = host.querySelector<HTMLInputElement>('#opt-budget')?.value;
  const optVars = [...host.querySelectorAll<HTMLInputElement>('[data-opt-var]')].map(cb => {
    const name = cb.dataset.optVar!;
    return {
      name,
      checked: cb.checked,
      min: host.querySelector<HTMLInputElement>(`[data-opt-min="${name}"]`)?.value,
      max: host.querySelector<HTMLInputElement>(`[data-opt-max="${name}"]`)?.value,
    };
  });
  return {
    detailsOpen,
    transferChecked,
    matrixBoundary,
    matrixIterations,
    validationGrid,
    twinRunName,
    twinFurnaceId,
    twinPlcCsv,
    twinQcCsv,
    twinCalibrate,
    optTargetDensity,
    optBudget,
    optVars,
  };
}

function restoreStudiesUiState(host: HTMLElement, state: ReturnType<typeof captureStudiesUiState>): void {
  const details = [...host.querySelectorAll<HTMLDetailsElement>('details')];
  state.detailsOpen.forEach((isOpen, idx) => {
    if (details[idx]) details[idx].open = isOpen;
  });
  if (state.transferChecked !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#matrix-transfer');
    if (el) {
      el.checked = state.transferChecked;
      host.querySelector<HTMLElement>('#matrix-settings')?.toggleAttribute('hidden', !state.transferChecked);
    }
  }
  if (state.matrixBoundary !== undefined) {
    const el = host.querySelector<HTMLSelectElement>('#matrix-boundary');
    if (el) el.value = state.matrixBoundary;
  }
  if (state.matrixIterations !== undefined) {
    const el = host.querySelector<HTMLSelectElement>('#matrix-iterations');
    if (el) el.value = state.matrixIterations;
  }
  if (state.validationGrid !== undefined) {
    const el = host.querySelector<HTMLSelectElement>('#validation-grid');
    if (el) el.value = state.validationGrid;
  }
  if (state.twinRunName !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#twin-run-name');
    const isDefault = state.twinRunName === tFor('en', 'prod.twin.defaultRunName')
      || state.twinRunName === tFor('zh-CN', 'prod.twin.defaultRunName');
    if (el && !isDefault) el.value = state.twinRunName;
  }
  if (state.twinFurnaceId !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#twin-furnace-id');
    if (el) el.value = state.twinFurnaceId;
  }
  if (state.twinPlcCsv !== undefined) {
    const el = host.querySelector<HTMLTextAreaElement>('#twin-plc-csv');
    if (el) el.value = state.twinPlcCsv;
  }
  if (state.twinQcCsv !== undefined) {
    const el = host.querySelector<HTMLTextAreaElement>('#twin-qc-csv');
    if (el) el.value = state.twinQcCsv;
  }
  if (state.twinCalibrate !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#twin-calibrate');
    if (el) el.checked = state.twinCalibrate;
  }
  if (state.optTargetDensity !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#opt-target-density');
    if (el) el.value = state.optTargetDensity;
  }
  if (state.optBudget !== undefined) {
    const el = host.querySelector<HTMLInputElement>('#opt-budget');
    if (el) el.value = state.optBudget;
  }
  for (const item of state.optVars) {
    const cb = host.querySelector<HTMLInputElement>(`[data-opt-var="${item.name}"]`);
    if (cb) cb.checked = item.checked;
    if (item.min !== undefined) {
      const minEl = host.querySelector<HTMLInputElement>(`[data-opt-min="${item.name}"]`);
      if (minEl) minEl.value = item.min;
    }
    if (item.max !== undefined) {
      const maxEl = host.querySelector<HTMLInputElement>(`[data-opt-max="${item.name}"]`);
      if (maxEl) maxEl.value = item.max;
    }
  }
}

function renderResults(opts?: { rebuildCompareFields?: boolean; preserveStudiesInputs?: boolean }): void {
  const host = element('#results-content');
  if (view === 'studies') {
    const saved = opts?.preserveStudiesInputs && host.querySelector('.study-stack')
      ? captureStudiesUiState(host)
      : null;
    studies.render(host, result, resultArrangement);
    if (saved) restoreStudiesUiState(host, saved);
    return;
  }
  if (view === 'sweep') {
    host.innerHTML = sweepPanel(sweepSnapshot?.result ?? null, sweepState, storedConfig.kineticsModel);
    bindSweepEvents();
    return;
  }
  if (view === 'calibration') {
    host.innerHTML = '<div id="furnace-campaign"></div>' + calibrationPanel(calibrationResult, calibrationState, literatureValidation);
    campaign.render(element('#furnace-campaign'));
    bindCalibrationEvents();
    return;
  }
  if (!result) {
    host.innerHTML = `<div class="compare-empty empty-state">
      <strong>${escapeHtml(t('results.emptyTitle'))}</strong>
      <button type="button" class="button primary-action" id="empty-run">${icon('play')}<span>${escapeHtml(t('results.emptyRun'))}</span></button>
    </div>`;
    host.querySelector<HTMLButtonElement>('#empty-run')?.addEventListener('click', () => startSimulation());
    return;
  }
  if (view === 'trend') host.innerHTML = chart(result, frameIndex, baseline);
  else if (view === 'layers') host.innerHTML = layerTable(result, frameIndex);
  else if (view === 'profile') host.innerHTML = profileChart(result, frameIndex);
  else if (view === 'sensors') {
    host.innerHTML = sensorTable(result) + (result.voxel ? '<div id="coordinate-probe"></div>' : '');
    const probeHost = host.querySelector<HTMLElement>('#coordinate-probe');
    if (probeHost) fieldProbe.render(probeHost, result, result.frames[frameIndex]?.time ?? 0);
  }
  else {
    // Keep the field and plane selectors mounted while the time slider is in motion.
    const previous = host.querySelector<HTMLDetailsElement>('.compare-fields');
    const prevOpen = previous?.open ?? false;
    const prevField = previous?.querySelector<HTMLSelectElement>('[data-field]')?.value;
    const prevPlane = previous?.querySelector<HTMLSelectElement>('[data-plane]')?.value;
    host.innerHTML = comparison(result, frameIndex, baseline);
    if (result.voxel && baseline?.voxel) {
      const rebuild = Boolean(opts?.rebuildCompareFields) || !previous;
      if (!rebuild && previous) {
        host.append(previous);
      } else {
        host.insertAdjacentHTML('beforeend', compareFieldsMarkup());
      }
      const panel = host.querySelector<HTMLDetailsElement>('.compare-fields')!;
      if (rebuild && previous) {
        panel.open = prevOpen;
        const fieldSel = panel.querySelector<HTMLSelectElement>('[data-field]');
        const planeSel = panel.querySelector<HTMLSelectElement>('[data-plane]');
        if (fieldSel && prevField) fieldSel.value = prevField;
        if (planeSel && prevPlane) planeSel.value = prevPlane;
      }
      const update = () => {
        if (panel.open && result && baseline) updateComparisonFields(panel, baseline, result, result.frames[frameIndex]?.time ?? 0);
      };
      if (rebuild) {
        panel.addEventListener('toggle', update);
        panel.addEventListener('change', update);
      }
      update();
    }
  }

  if (view === 'compare') {
    host.querySelector<HTMLButtonElement>('#pin-baseline')?.addEventListener('click', () => {
      const currentResult = result;
      if (!currentResult) return;
      baselineConfig = { ...currentResult.config };
      baselineArrangement = (resultArrangement ?? effectiveArrangementFor(currentResult.config)).map(o => ({ ...o }));
      baseline = currentResult;
      persist();
      updateBaselineCount();
      renderResults();
      toast(t('compare.pinnedToast'));
    });
    host.querySelector<HTMLButtonElement>('#clear-baseline')?.addEventListener('click', () => {
      baselineConfig = null;
      baselineArrangement = null;
      baseline = null;
      persist();
      updateBaselineCount();
      renderResults();
    });
  }
}

function parseCalibrationRows(raw: string): Array<{ timeHours: number; value: number; weight?: number }> {
  const rows = raw
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
    .map((line, idx) => {
      const parts = line.split(/[,\s]+/).map(Number);
      if (parts.length < 2 || parts.length > 3 || parts.some(v => !Number.isFinite(v))) {
        throw new Error(t('cal.parseFormat', { line: idx + 1 }));
      }
      const [timeHours, value, weight] = parts;
      if (timeHours < 0 || timeHours > 500) throw new Error(t('cal.parseTime', { line: idx + 1 }));
      if (value < 0) throw new Error(t('cal.parseNeg', { line: idx + 1 }));
      if (weight != null && weight <= 0) throw new Error(t('cal.parseWeight', { line: idx + 1 }));
      return { timeHours, value, weight };
    });
  if (!rows.length) throw new Error(t('cal.parseEmpty'));
  if (rows.length > 12) throw new Error(t('cal.parseMax'));
  if (!rows.some(r => r.timeHours > 0)) throw new Error(t('cal.parsePosTime'));
  if (new Set(rows.map(r => r.timeHours)).size !== rows.length) throw new Error(t('cal.parseDupTime'));
  return rows;
}

function bindCalibrationEvents(): void {
  const metricSel = document.querySelector<HTMLSelectElement>('#calibration-metric');
  const dataInput = document.querySelector<HTMLTextAreaElement>('#calibration-data');
  const runBtn = document.querySelector<HTMLButtonElement>('#run-calibration-btn');

  metricSel?.addEventListener('change', () => {
    calibrationState.metric = metricSel.value as CalibrationMetric;
    calibrationResult = null;
  });
  dataInput?.addEventListener('input', () => {
    calibrationState.rawRows = dataInput.value;
  });

  document.querySelector<HTMLButtonElement>('#apply-calibration')?.addEventListener('click', () => {
    if (!calibrationResult) return;
    try {
      const current = readConfig();
      const maxPointHours = Math.max(...calibrationResult.points.map(p => p.timeHours), 0);
      const usableFit = calibrationResult.quality !== 'poor-fit-do-not-use-quantitatively';
      const resolutionRank: Record<GridResolution, number> = { fast: 0, standard: 1, fine: 2 };
      const inverseGrid = calibrationResult.inverseGridResolution;
      const validationGrid = inverseGrid && resolutionRank[inverseGrid] > resolutionRank[current.gridResolution]
        ? inverseGrid
        : current.gridResolution;
      const cfg = validateConfig({
        ...current,
        hours: Math.max(current.hours, maxPointHours),
        gridResolution: validationGrid,
        kineticScale: calibrationResult.kineticScale,
        kineticScaleSource: usableFit ? 'calibrated' : 'manual',
        kineticScaleModelVersion: usableFit ? CURRENT_KINETIC_MODEL_VERSION : 'legacy',
      });
      applyConfigState(cfg, arrangement.map(o => ({ ...o })));
      const extensionNote = cfg.hours > current.hours ? t('cal.extNote', { hours: cfg.hours.toFixed(1) }) : '';
      const gridNote = validationGrid !== current.gridResolution ? t('cal.gridNote', { grid: validationGrid }) : '';
      toast(usableFit
        ? t('cal.appliedGood', { scale: calibrationResult.kineticScale.toFixed(3), ext: extensionNote, grid: gridNote })
        : t('cal.appliedPoor', { ext: extensionNote, grid: gridNote }));
      startSimulation();
    } catch (err) {
      toast(err instanceof Error ? err.message : t('cal.applyInvalid'));
    }
  });

  document.querySelector<HTMLButtonElement>('#run-literature-validation')?.addEventListener('click', async () => {
    if (calibrationState.literatureRunning) return;
    calibrationState.literatureRunning = true;
    calibrationState.literatureError = undefined;
    renderResults();
    try {
      literatureValidation = await runLiteratureValidation(true);
      toast(t('cal.litDoneToast', { scale: literatureValidation.kineticScale.toFixed(2), err: literatureValidation.meanAbsDensityGainRelativeErrorPct.toFixed(1) }));
    } catch (err) {
      calibrationState.literatureError = err instanceof Error ? err.message : t('cal.litFail');
    } finally {
      calibrationState.literatureRunning = false;
      renderResults();
    }
  });

  runBtn?.addEventListener('click', async () => {
    if (calibrationState.running) return;
    activeCalibrationAbort?.abort();
    const controller = new AbortController();
    activeCalibrationAbort = controller;
    calibrationState.metric = (metricSel?.value as CalibrationMetric | undefined) ?? calibrationState.metric;
    calibrationState.rawRows = dataInput?.value ?? calibrationState.rawRows;
    try {
      const rows = parseCalibrationRows(calibrationState.rawRows);
      calibrationState.running = true;
      calibrationState.error = undefined;
      renderResults();
      const cfg = readConfig();
      calibrationResult = await runCalibration(
        cfg,
        calibrationState.metric,
        rows,
        effectiveArrangementFor(cfg),
        controller.signal,
      );
      toast(t('cal.doneToast', { scale: calibrationResult.kineticScale.toFixed(3) }));
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        calibrationState.error = undefined;
      } else {
        calibrationState.error = err instanceof Error ? err.message : t('cal.failError');
      }
    } finally {
      if (activeCalibrationAbort === controller) activeCalibrationAbort = null;
      calibrationState.running = false;
      renderResults();
    }
  });
}

function bindSweepEvents(): void {
  const paramSel = document.querySelector<HTMLSelectElement>('#sweep-param');
  const minInput = document.querySelector<HTMLInputElement>('#sweep-min');
  const maxInput = document.querySelector<HTMLInputElement>('#sweep-max');
  const stepsInput = document.querySelector<HTMLInputElement>('#sweep-steps');
  const runBtn = document.querySelector<HTMLButtonElement>('#run-sweep-btn');
  const cancelBtn = document.querySelector<HTMLButtonElement>('#cancel-sweep-btn');

  paramSel?.addEventListener('change', () => {
    sweepState.parameter = paramSel.value;
    const def = SWEEP_PARAMS.find(p => p.value === sweepState.parameter);
    const bounds = sweepBoundsForParameter(sweepState.parameter, storedConfig.kineticsModel);
    if (def) {
      sweepState.minValue = def.defMin;
      sweepState.maxValue = def.defMax;
      if (minInput) minInput.value = String(def.defMin);
      if (maxInput) maxInput.value = String(def.defMax);
    }
    if (bounds) {
      if (minInput) { minInput.min = String(bounds[0]); minInput.max = String(bounds[1]); }
      if (maxInput) { maxInput.min = String(bounds[0]); maxInput.max = String(bounds[1]); }
    } else {
      minInput?.removeAttribute('min'); minInput?.removeAttribute('max');
      maxInput?.removeAttribute('min'); maxInput?.removeAttribute('max');
    }
  });
  minInput?.addEventListener('change', () => { sweepState.minValue = Number(minInput.value); });
  maxInput?.addEventListener('change', () => { sweepState.maxValue = Number(maxInput.value); });
  stepsInput?.addEventListener('change', () => {
    sweepState.steps = Math.max(3, Math.min(11, Math.round(Number(stepsInput.value) || 6)));
  });

  cancelBtn?.addEventListener('click', () => {
    activeSweepAbort?.abort();
  });

  document.querySelector<HTMLButtonElement>('#run-literature-validation')?.addEventListener('click', async () => {
    if (calibrationState.literatureRunning) return;
    calibrationState.literatureRunning = true;
    calibrationState.literatureError = undefined;
    renderResults();
    try {
      literatureValidation = await runLiteratureValidation(true);
      toast(t('cal.litDoneToast', { scale: literatureValidation.kineticScale.toFixed(2), err: literatureValidation.meanAbsDensityGainRelativeErrorPct.toFixed(1) }));
    } catch (err) {
      calibrationState.literatureError = err instanceof Error ? err.message : t('cal.litFail');
    } finally {
      calibrationState.literatureRunning = false;
      renderResults();
    }
  });

  runBtn?.addEventListener('click', async () => {
    if (sweepState.running) return;
    activeSweepAbort?.abort();
    const sweepAbort = new AbortController();
    activeSweepAbort = sweepAbort;

    sweepState.parameter = paramSel?.value ?? sweepState.parameter;
    sweepState.minValue = Number(minInput?.value ?? sweepState.minValue);
    sweepState.maxValue = Number(maxInput?.value ?? sweepState.maxValue);
    sweepState.steps = Math.max(3, Math.min(11, Math.round(Number(stepsInput?.value ?? sweepState.steps))));
    sweepState.running = true;
    sweepState.error = undefined;
    sweepState.progressPct = 5;
    sweepState.progressText = t('sweep.initProgress');
    renderResults();
    try {
      const cfg = readConfig();
      const sweepHoldHours = manualHoldHours;
      const sweepArrangement = effectiveArrangementFor(cfg);
      const sweepResult = await runSweep(
        cfg,
        sweepState.parameter,
        sweepState.minValue,
        sweepState.maxValue,
        sweepState.steps,
        sweepArrangement,
        p => {
          if (activeSweepAbort !== sweepAbort) return;
          sweepState.progressPct = Math.round((p.completed / Math.max(p.total, 1)) * 100);
          sweepState.progressText = t('sweep.stepProgress', { completed: p.completed, total: p.total, value: p.value });
          const bar = document.querySelector<HTMLElement>('#sweep-progress-fill');
          const msg = document.querySelector<HTMLElement>('#results-content .field-hint');
          if (bar && msg) {
            bar.style.width = `${sweepState.progressPct}%`;
            msg.textContent = sweepState.progressText;
          } else {
            renderResults();
          }
        },
        sweepAbort.signal,
      );
      sweepSnapshot = { result: sweepResult, manualHoldHours: sweepHoldHours, arrangement: sweepArrangement };
      const label = SWEEP_PARAMS.find(p => p.value === sweepResult.parameter)?.label ?? sweepResult.parameter;
      toast(t('sweep.doneToast', { label, value: sweepResult.points[sweepResult.recommendedIndex]?.value ?? '' }));
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        sweepState.error = undefined;
        toast(t('sweep.abortToast'));
      } else {
        sweepState.error = err instanceof Error ? err.message : t('sweep.failError');
      }
    } finally {
      if (activeSweepAbort === sweepAbort) {
        activeSweepAbort = null;
      }
      sweepState.running = false;
      sweepState.progressPct = undefined;
      sweepState.progressText = undefined;
      renderResults();
    }
  });

  document.querySelectorAll<HTMLElement>('[data-sweep-index]').forEach(row => {
    row.addEventListener('click', () => {
      const idx = Number(row.dataset.sweepIndex);
      if (!sweepSnapshot) return;
      const { result: sweepResult, manualHoldHours: sweepHoldHours, arrangement: sweepArrangement } = sweepSnapshot;
      const pt = sweepResult.points[idx];
      if (!pt) return;
      applyConfigState(validateConfig(pt.config), sweepArrangement, { manualHoldHours: sweepHoldHours });
      const label = SWEEP_PARAMS.find(p => p.value === sweepResult.parameter)?.label ?? sweepResult.parameter;
      toast(t('sweep.loadedToast', { label, value: pt.value }));
      startSimulation();
    });
  });
}

function updateBaselineCount(): void {
  element('#comparison-count').textContent = baseline ? ' · 1' : '';
}

function updateFrame(): void {
  const pressure = element<HTMLButtonElement>('[data-view="pressure"]');
  pressure.disabled = !result?.voxel?.pressureStages?.length;
  pressure.title = pressure.disabled ? t('viewport.view.pressureDisabled') : t('viewport.view.pressureTitle');
  if (pressure.disabled && mode === 'pressure') {
    mode = 'density';
    selectViewTab(mode);
    applyAutoSliceAndColormap();
  }
  element<HTMLInputElement>('#timeline').value = String(frameIndex);
  if (!result || result.frames.length === 0) {
    element('#current-time').textContent = '0.0';
    element('#playback-stage').textContent = t('viewport.stageUnrun');
    element('#metric-density').textContent = '—';
    element('#density-change').textContent = '';
    element('#metric-uniformity').textContent = '—';
    element('#metric-gain').textContent = '—';
    element('#mass-description').textContent = '';
    element('#metric-porosity').textContent = '—';
    if (needsSceneReset) {
      needsSceneReset = false;
      scene?.setLoading(storedConfig, createCells(storedConfig), effectiveArrangementFor(storedConfig));
      scene?.setEmView(emView);
    }
    updateDiagnosticsStrip();
    updateLegend();
    renderResults();
    return;
  }

  const frame = result.frames[Math.min(frameIndex, result.frames.length - 1)] ?? result.frames[0];
  element('#current-time').textContent = frame.time.toFixed(1);
  element('#playback-stage').textContent = dirty
    ? t('viewport.stageDirty')
    : frameIndex === 60
      ? t('viewport.stageFinal')
      : `h / ${(frameIndex / 60 * 100).toFixed(0)}%`;

  element('#metric-density').textContent = frame.mean.toFixed(3);
  const deltaD = frame.mean - result.config.initialDensity;
  element('#density-change').textContent = t('results.densityDelta', { delta: deltaD.toFixed(3) });
  element('#metric-uniformity').textContent = frame.uniformity.toFixed(1);
  element('#metric-gain').textContent = frame.gain.toFixed(0);
  element('#mass-description').textContent = t('results.initialMass', { mass: result.initialMass.toFixed(0) });
  element('#metric-porosity').textContent = frame.porosity.toFixed(1);

  updateDiagnosticsStrip();
  updateLegend();
  scene?.setFrame(frame, mode, frameIndex);
  if (view === 'sensors' && document.querySelector('#coordinate-probe')) fieldProbe.update(frame.time);
  else if (view !== 'sweep' && view !== 'studies') {
    renderResults();
  }
}

function syncPreviewGeometry(config: Config, effectiveArrangement = effectiveArrangementFor(config)): void {
  const nextGeom = geometryKey(config, effectiveArrangement);
  if (nextGeom === currentGeometry) return;
  currentGeometry = nextGeom;
  const cells = createCells(config);
  scene?.setLoading(config, cells, effectiveArrangement);
}

function formatElapsedLabel(elapsedMs: number): string {
  return elapsedMs >= 1000
    ? `${(elapsedMs / 1000).toFixed(1)} s`
    : elapsedMs >= 1 ? `${elapsedMs.toFixed(0)} ms` : t('main.quickDone');
}

function renderCalcStatus(): void {
  const statusEl = element('#calculation-status');
  const s = calcStatusState;
  switch (s.kind) {
    case 'ready': statusEl.textContent = t('main.statusReady'); break;
    case 'dirty': statusEl.textContent = t('main.statusDirty'); break;
    case 'updated': statusEl.textContent = t('main.statusUpdated'); break;
    case 'starting': statusEl.textContent = t('main.statusStarting'); break;
    case 'submitting-bg': statusEl.textContent = t('main.statusSubmittingBg'); break;
    case 'resuming-bg': statusEl.textContent = t('main.statusResumingBg'); break;
    case 'prev-done-dirty': statusEl.textContent = t('main.statusPrevDoneDirty'); break;
    case 'done':
      statusEl.textContent = s.guestLocal
        ? t('main.statusDoneGuest', { elapsed: formatElapsedLabel(s.elapsedMs) })
        : s.cacheHit
          ? t('main.statusDoneCache')
          : t('main.statusDoneElapsed', { elapsed: formatElapsedLabel(s.elapsedMs) });
      break;
    case 'done-dirty': statusEl.textContent = t('main.statusDoneDirty'); break;
    case 'aborted': statusEl.textContent = t('main.statusAborted'); break;
    case 'auth-required': statusEl.textContent = t('main.statusNeedAuth'); break;
    case 'failed': statusEl.textContent = t('main.statusFailed'); break;
    case 'loaded-cloud': statusEl.textContent = t('main.statusLoadedCloud'); break;
    case 'live': {
      const prog = s.progress;
      const phaseLabel = prog.phaseKey ? translateWorkerPhase(prog.phaseKey) : prog.phase;
      statusEl.textContent = phaseLabel
        ? `${phaseLabel} · ${prog.step}% · ${prog.timeHours.toFixed(1)} h · ρ=${prog.meanDensity.toFixed(3)}`
        : t('main.progressCoupledStep', {
          step: prog.step,
          total: prog.totalSteps,
          hours: prog.timeHours.toFixed(1),
          density: prog.meanDensity.toFixed(3),
        });
      break;
    }
  }
}

function setCalcStatus(next: CalcStatusState, pending?: boolean): void {
  calcStatusState = next;
  renderCalcStatus();
  if (pending !== undefined) {
    element('#calculation-status').classList.toggle('pending', pending);
  }
}

function updateResultMeta(): void {
  const resultMeta = element('#result-meta');
  if (!result) {
    resultMeta.textContent = hasRunCleared ? t('results.metaUnrun') : t('results.metaWaiting');
    resultMeta.title = '';
    return;
  }
  const sim = result;
  const engineTag =
    sim.solverModeUsed === '3d' ? t('main.engineTag3d')
      : sim.solverModeUsed === 'axisymmetric' ? t('main.engineTag2d')
        : sim.engine === 'worker-reduced' && isGuestAuthRequired()
          ? t('main.engineTagGuestWorker')
          : t('main.engineTagWorker');
  const isHit = Boolean(sim.diagnostics?.cacheHit);
  const elapsedLabel = formatElapsedLabel(sim.elapsedMs ?? 0);
  const reductionIds = sim.solverReductions?.map(item => item.id) ?? [];
  const reductionLabel = reductionIds.length
    ? t('main.reductionOmitted', {
      ids: reductionIds.slice(0, 3).join(', '),
      more: reductionIds.length > 3 ? t('main.reductionMore', { count: reductionIds.length }) : '',
    })
    : '';
  resultMeta.textContent = (isHit
    ? `${engineTag} · ${t('main.cacheHit')}`
    : `${engineTag} · ${elapsedLabel}`) + reductionLabel;
  resultMeta.title = formatSolverWarnings(sim).join('\n');
}

function clearCurrentResultForConfigChange(): void {
  if (!result) return;
  result = null;
  resultArrangement = null;
  hasRunCleared = true;
  scene?.setSimulation(null);
  syncSubbars();
  needsSceneReset = true;
  frameIndex = 0;
  playing = false;
  element<HTMLButtonElement>('#play').innerHTML = icon('play');
  updateResultMeta();
  if (!activeSimAbort) {
    setCalcStatus({ kind: 'updated' }, false);
  }
}

function applyConfigState(
  cfg: Config,
  arr?: ArrangementObject[],
  opts?: { resetViewOverrides?: boolean; recipeId?: string; manualHoldHours?: number },
): void {
  cancelPlacement();
  formRevision++;
  clearCurrentResultForConfigChange();
  storedConfig = cfg;
  manualHoldHours = restoredHoldHours(opts?.manualHoldHours ?? manualHoldHours, cfg);
  arrangement = arr ? arr : generateArrangement(cfg);
  dirty = true;
  element('#form-error').hidden = true;
  setForm(cfg);

  const recipeSel = document.querySelector<HTMLSelectElement>('#process-recipe');
  if (recipeSel) recipeSel.value = opts?.recipeId ?? '';

  updateFieldAvailability(cfg);
  emView = cfg.heatingMode === 'ecvi' ? 'j' : 'b';
  scene?.setEmView(emView);
  if (opts?.resetViewOverrides) {
    manualSlice = false;
    manualColormap = false;
  }
  syncSubbars();
  applyAutoSliceAndColormap();
  syncArrangementEditor(cfg);
  syncSensorEditor(cfg);
  updateLabels(cfg);
  syncPreviewGeometry(cfg);
  updateFrame();
  persist();
}

function onFormChanged(ev?: Event): void {
  if (ev?.target instanceof HTMLElement && ev.target.id === 'process-recipe') return;
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'inletControlMode') {
    const form = element<HTMLFormElement>('#config-form');
    const nextMode: InletControlMode = ev.target.value === 'velocity' ? 'velocity' : 'flow';
    syncInletControlFields(form, nextMode);
    if (nextMode === 'velocity') {
      const velInput = form.elements.namedItem('inletVelocityMs') as HTMLInputElement | null;
      if (velInput) {
        const prefill = inletVelocityOnModeSwitch(nextMode, velInput.valueAsNumber);
        if (prefill != null) velInput.value = String(prefill);
      }
    } else {
      const flowInput = form.elements.namedItem('flow') as HTMLInputElement | null;
      if (flowInput && !Number.isFinite(flowInput.valueAsNumber)) {
        flowInput.value = String(Number((DEFAULT.flow * gasUnitFactor('flow')).toPrecision(13)));
      }
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'speciesConvergenceMode') {
    const form = element<HTMLFormElement>('#config-form');
    const nextMode: SpeciesConvergenceMode = ev.target.value === 'adaptive' ? 'adaptive' : 'fixed';
    const relaxInput = form.elements.namedItem('speciesRelaxation') as HTMLInputElement | null;
    if (relaxInput) {
      const nextRelaxation = speciesRelaxationOnModeSwitch(
        storedConfig.speciesConvergenceMode,
        nextMode,
        relaxInput.valueAsNumber,
        DEFAULT.speciesRelaxation,
      );
      if (nextRelaxation != null) relaxInput.value = String(nextRelaxation);
    }
    if (nextMode === 'fixed') {
      const rtolInput = form.elements.namedItem('speciesRtol') as HTMLInputElement | null;
      if (rtolInput && (!Number.isFinite(rtolInput.valueAsNumber) || rtolInput.valueAsNumber < 1e-6 || rtolInput.valueAsNumber > 1e-1)) {
        rtolInput.value = String(DEFAULT.speciesRtol);
      }
      const maxIterInput = form.elements.namedItem('speciesMaxIterations') as HTMLInputElement | null;
      if (maxIterInput && (!Number.isInteger(maxIterInput.valueAsNumber) || maxIterInput.valueAsNumber < 2 || maxIterInput.valueAsNumber > 128)) {
        maxIterInput.value = String(DEFAULT.speciesMaxIterations);
      }
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ['gas', 'solverEngine', 'couplingMode'].includes(ev.target.name)) {
    const form = element<HTMLFormElement>('#config-form');
    const nextGas = ((form.elements.namedItem('gas') as HTMLSelectElement | null)?.value ?? storedConfig.gas) as Config['gas'];
    const nextEngine = (form.elements.namedItem('solverEngine') as HTMLSelectElement | null)?.value ?? storedConfig.solverEngine;
    const nextCoupling = (form.elements.namedItem('couplingMode') as HTMLSelectElement | null)?.value ?? storedConfig.couplingMode;
    const coupledFvm = nextEngine === 'python-fvm' && nextCoupling === 'coupled';
    const coupledFvmBuiltin = coupledFvm && !storedConfig.mechanismYaml;
    const microSel = form.elements.namedItem('microstructureModel') as HTMLSelectElement | null;
    if (microSel && microSel.value !== 'legacy' && !coupledFvm) {
      microSel.value = 'legacy';
      syncBoundsForMicrostructure(form, 'legacy', true);
    }
    const kineticsSel = form.elements.namedItem('kineticsModel') as HTMLSelectElement | null;
    if (kineticsSel) {
      const activeKin = parseKineticsModel(kineticsSel.value);
      if (activeKin !== 'legacy' && (!coupledFvmBuiltin || !isKineticsModelCompatibleWithGas(activeKin, nextGas))) {
        kineticsSel.value = 'legacy';
        syncBoundsForKinetics(form, 'legacy', true);
      }
    }
    const wallSel = form.elements.namedItem('wallReactionMode') as HTMLSelectElement | null;
    if (wallSel && wallSel.value !== 'off' && (!coupledFvmBuiltin || nextGas === 'argon')) {
      wallSel.value = 'off';
    }
    const buoyancySel = form.elements.namedItem('buoyancyMode') as HTMLSelectElement | null;
    if (buoyancySel && buoyancySel.value !== 'legacy' && !coupledFvm) {
      buoyancySel.value = 'legacy';
    }
    const axialSel = form.elements.namedItem('axialWallProfileMode') as HTMLSelectElement | null;
    if (axialSel && axialSel.value !== 'off' && !coupledFvm) {
      axialSel.value = 'off';
    }
    const inletGasTempEl = form.elements.namedItem('inletGasTempC') as HTMLInputElement | null;
    if (inletGasTempEl && !coupledFvm) {
      inletGasTempEl.value = String(DEFAULT.inletGasTempC);
    }
    const overcoatSel = form.elements.namedItem('overcoatModel') as HTMLSelectElement | null;
    if (overcoatSel && overcoatSel.value !== 'off' && (!coupledFvmBuiltin || nextGas === 'argon')) {
      overcoatSel.value = 'off';
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'axialWallProfileMode') {
    const form = element<HTMLFormElement>('#config-form');
    const nextAxial = parseAxialWallProfileMode(ev.target.value);
    const heightInput = form.elements.namedItem('height') as HTMLInputElement | null;
    const heightMm = heightInput && Number.isFinite(heightInput.valueAsNumber) && heightInput.valueAsNumber > 0
      ? heightInput.valueAsNumber
      : storedConfig.height;
    const preheatInput = form.elements.namedItem('inletPreheatLengthMm') as HTMLInputElement | null;
    const cooldownInput = form.elements.namedItem('outletCooldownLengthMm') as HTMLInputElement | null;
    if (nextAxial === 'preheat-ramp' && preheatInput && (!Number.isFinite(preheatInput.valueAsNumber) || preheatInput.valueAsNumber <= 0)) {
      preheatInput.value = String(Math.round(Math.min(150, 0.2 * heightMm)));
    } else if (nextAxial === 'trapezoid') {
      const preVal = preheatInput?.valueAsNumber ?? 0;
      const coolVal = cooldownInput?.valueAsNumber ?? 0;
      if ((!Number.isFinite(preVal) || preVal <= 0) && (!Number.isFinite(coolVal) || coolVal <= 0)) {
        const defaultLen = String(Math.round(Math.min(150, 0.2 * heightMm)));
        if (preheatInput) preheatInput.value = defaultLen;
        if (cooldownInput) cooldownInput.value = defaultLen;
      }
    } else if (nextAxial === 'tabulated') {
      const ptsArea = form.elements.namedItem('axialWallProfilePtsText') as HTMLTextAreaElement | null;
      if (ptsArea) {
        ptsArea.disabled = false;
        if (!ptsArea.value.trim()) {
          const tempInput = form.elements.namedItem('temperature') as HTMLInputElement | null;
          const setTemp = tempInput && Number.isFinite(tempInput.valueAsNumber) ? tempInput.valueAsNumber : storedConfig.temperature;
          const loTemp = Math.max(20, Math.round(setTemp - 80));
          ptsArea.value = `0, ${loTemp}\n${Math.round(heightMm / 2)}, ${Math.round(setTemp)}\n${Math.round(heightMm)}, ${loTemp}`;
        }
      }
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'microstructureModel') {
    const form = element<HTMLFormElement>('#config-form');
    const nextMicro = parseMicrostructureModel(ev.target.value);
    syncBoundsForMicrostructure(form, nextMicro, nextMicro !== 'm8-laminate-crack');
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'kineticsModel') {
    const form = element<HTMLFormElement>('#config-form');
    const nextKin = parseKineticsModel(ev.target.value);
    if (nextKin !== 'legacy') {
      const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
      if (siteSel) siteSel.value = 'false';
    }
    syncBoundsForKinetics(form, nextKin, !isExtendedTpKinetics(nextKin));
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'hydrogenSiteSaturation') {
    if (ev.target.value !== 'false') {
      const form = element<HTMLFormElement>('#config-form');
      const kineticsSel = form.elements.namedItem('kineticsModel') as HTMLSelectElement | null;
      if (kineticsSel) {
        kineticsSel.value = 'legacy';
        syncBoundsForKinetics(form, 'legacy', true);
      }
      const texModelSel = form.elements.namedItem('textureDensityModel') as HTMLSelectElement | null;
      if (texModelSel && texModelSel.value !== 'legacy') texModelSel.value = 'legacy';
      const texCb = form.elements.namedItem('textureDensityCoupling') as HTMLInputElement | null;
      if (texCb && texCb.checked) texCb.checked = false;
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'textureDensityModel') {
    if (ev.target.value !== 'legacy') {
      const form = element<HTMLFormElement>('#config-form');
      const texCb = form.elements.namedItem('textureDensityCoupling') as HTMLInputElement | null;
      if (texCb) texCb.checked = true;
      const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
      if (siteSel && siteSel.value !== 'false') siteSel.value = 'false';
    }
  }
  if (ev?.target instanceof HTMLInputElement && ev.target.name === 'textureDensityCoupling') {
    const form = element<HTMLFormElement>('#config-form');
    if (!ev.target.checked) {
      const texModelSel = form.elements.namedItem('textureDensityModel') as HTMLSelectElement | null;
      if (texModelSel && texModelSel.value !== 'legacy') texModelSel.value = 'legacy';
    } else {
      const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
      if (siteSel && siteSel.value !== 'false') siteSel.value = 'false';
    }
  }
  if ((ev?.target instanceof HTMLInputElement || ev?.target instanceof HTMLSelectElement || ev?.target instanceof HTMLTextAreaElement) && ['kineticScale', 'surfaceActivationScale',
    'hydrogenInhibitionScale', 'diffusivityAxial', 'poreDiameterLogStd', 'pyrocarbonDensity',
    'textureDensityCoupling', 'hydrogenSiteSaturation', 'microstructureModel', 'kineticsModel', 'fiberOrientation',
    'thermalBoundaryMode', 'substepConservationMode', 'textureDensityModel', 'molarExpansionFlow', 'wallReactionMode',
    'buoyancyMode', 'axialWallProfileMode', 'inletGasTempC', 'inletPreheatLengthMm', 'outletCooldownLengthMm',
    'wallInletTempC', 'wallOutletTempC', 'axialWallProfilePtsText', 'overcoatModel'].includes(ev.target.name)) {
    const provenance = element<HTMLFormElement>('#config-form').elements.namedItem('kineticScaleSource') as HTMLInputElement | null;
    if (provenance) {
      provenance.value = 'manual';
      const version = element<HTMLFormElement>('#config-form').elements.namedItem('kineticScaleModelVersion') as HTMLInputElement | null;
      if (version) version.value = 'legacy';
    }
  }
  formRevision++;
  const recipeSel = document.querySelector<HTMLSelectElement>('#process-recipe');
  if (recipeSel) recipeSel.value = '';
  try {
    const cfg = readConfig();
    if (arrangementKey(cfg) !== arrangementKey(storedConfig)) {
      arrangement = updateArrangementForPreset(arrangement, storedConfig, cfg);
    }
    if (JSON.stringify(cfg) !== JSON.stringify(storedConfig)) clearCurrentResultForConfigChange();
    const prevHeating = storedConfig.heatingMode;
    storedConfig = cfg;
    syncArrangementEditor(cfg);
    syncSensorEditor(cfg);
    if (cfg.heatingMode !== prevHeating) {
      emView = cfg.heatingMode === 'ecvi' ? 'j' : 'b';
      scene?.setEmView(emView);
      syncSubbars();
      if (mode === 'magnetic' && !manualColormap) {
        colormap = defaultColormapForView(mode, cfg.heatingMode);
        element<HTMLSelectElement>('#colormap-select').value = colormap;
        scene?.setColormap(colormap);
      }
    }
    dirty = true;
    element('#form-error').hidden = true;
    updateFieldAvailability(cfg);
    updateLabels(cfg);
    syncPreviewGeometry(cfg);
    updateFrame();
    persist();
    setCalcStatus({ kind: 'dirty' }, true);
  } catch (err) {
    element('#form-error').textContent = err instanceof Error ? err.message : t('main.invalidParam');
    element('#form-error').hidden = false;
  }
}

function flushPendingFormChange(): void {
  if (formInputTimer === undefined) return;
  window.clearTimeout(formInputTimer);
  formInputTimer = undefined;
  onFormChanged();
}

const backgroundJobKey = 'cvi-background-job';

async function startSimulation(savedJob?: string): Promise<void> {
  flushPendingFormChange();
  let cfg: Config;
  try {
    cfg = readConfig();
  } catch (err) {
    element('#form-error').textContent = err instanceof Error ? err.message : t('main.validationFailed');
    element('#form-error').hidden = false;
    return;
  }

  activeSimAbort?.abort();
  const controller = new AbortController();
  activeSimAbort = controller;

  const effectiveArrangement = effectiveArrangementFor(cfg);
  const background = Boolean(savedJob) || element<HTMLSelectElement>('#run-location').value === 'background';
  const guestAuthRequired = isGuestAuthRequired();

  if (guestAuthRequired && background && !savedJob) {
    element('#form-error').textContent = t('main.authRequiredErr');
    element('#form-error').hidden = false;
    setCalcStatus({ kind: 'auth-required' });
    toast(t('main.authRequiredToast'));
    return;
  }

  let usedGuestLocalTrial = !savedJob && !background && guestAuthRequired;
  if (usedGuestLocalTrial) {
    const unsupported = getWorkerUnsupportedReason(cfg);
    if (unsupported) {
      element('#form-error').textContent = t('main.guestLocalUnsupported', { reason: unsupported });
      element('#form-error').hidden = false;
      setCalcStatus({ kind: 'auth-required' });
      toast(t('main.authRequiredToast'));
      return;
    }
  }

  storedConfig = cfg;
  dirty = false;
  const runId = ++simRunCounter;
  const revAtStart = formRevision;
  let activeJobId = savedJob;
  const rememberJob = (id: string | null) => {
    try {
      if (id && runId === simRunCounter && !controller.signal.aborted) {
        localStorage.setItem(backgroundJobKey, id);
        activeJobId = id;
      } else if (!id && activeJobId && localStorage.getItem(backgroundJobKey) === activeJobId) {
        localStorage.removeItem(backgroundJobKey);
      }
    } catch { /* Polling also works without local storage. */ }
  };

  element('#form-error').hidden = true;
  element('#progress-wrap').hidden = false;
  element('#progress-fill').style.width = '5%';
  setCalcStatus({ kind: savedJob ? 'resuming-bg' : background ? 'submitting-bg' : 'starting' }, true);
  const runBtn = element<HTMLButtonElement>('#run-simulation');
  const cancelBtn = element<HTMLButtonElement>('#cancel-simulation');
  runBtn.disabled = true;
  cancelBtn.hidden = false;

  syncPreviewGeometry(cfg);

  try {
    if (background) persist();
    const onProgress: Parameters<typeof calculate>[2] = prog => {
      if (runId !== simRunCounter) return;
      const pct = Math.max(5, Math.min(100, Math.round((prog.step / Math.max(prog.totalSteps, 1)) * 100)));
      element('#progress-fill').style.width = `${pct}%`;
      setCalcStatus({ kind: 'live', progress: prog });
    };
    const job = background
      ? await calculateBackground(cfg, effectiveArrangement, controller.signal, onProgress, rememberJob, savedJob)
      : null;
    let sim: Simulation;
    if (job?.simulation) {
      sim = job.simulation;
    } else if (usedGuestLocalTrial) {
      sim = await calculateLocalTrial(cfg, effectiveArrangement, onProgress, controller.signal);
    } else {
      try {
        sim = await calculate(cfg, effectiveArrangement, onProgress, controller.signal);
      } catch (err) {
        if (!background && err instanceof ApiError && err.status === 401) {
          const freshAuth = await fetchAuthStatus().catch(() => currentAuth);
          renderAuthSlot(freshAuth);
          updateRunLocationLabels();
          const unsupported = getWorkerUnsupportedReason(cfg);
          if (!unsupported) {
            usedGuestLocalTrial = true;
            sim = await calculateLocalTrial(cfg, effectiveArrangement, onProgress, controller.signal);
          } else {
            throw err;
          }
        } else {
          throw err;
        }
      }
    }
    if (runId !== simRunCounter) return;

    const runArrangement = job ? (job.arrangement ?? generateArrangement(sim.config)) : effectiveArrangement;
    void recordRun(sim, runArrangement).catch(error => console.warn(t('main.runSummaryWarn'), error));
    if (formRevision !== revAtStart) {
      setCalcStatus({ kind: 'prev-done-dirty' });
      return;
    }
    result = sim;
    resultArrangement = runArrangement;
    syncPreviewGeometry(sim.config, resultArrangement);
    if (savedJob && (Object.keys(DEFAULT) as (keyof Config)[]).some(key => JSON.stringify(sim.config[key]) !== JSON.stringify(cfg[key]))) {
      dirty = true;
    }
    if (!panelMedia.matches) togglePanel('results', true);
    updateEngineBadge(latestHealth.online || sim.engine === 'python-fvm-coupled', sim.engine);
    updateResultMeta();
    scene?.setSimulation(sim);
    syncSubbars();
    scene?.setSensors(sim.sensors, sensorsVisible);
    scene?.setStreamlinesVisible(streamlinesVisible);

    frameIndex = 60;
    updateFrame();
    if (view === 'studies') renderResults();

    element('#progress-fill').style.width = '100%';
    const isHit = Boolean(sim.diagnostics?.cacheHit);
    const elapsedMs = sim.elapsedMs ?? 0;
    const hasPendingEdits = formRevision !== revAtStart || dirty;
    setCalcStatus(
      hasPendingEdits ? { kind: 'done-dirty' } : { kind: 'done', cacheHit: isHit, elapsedMs, guestLocal: usedGuestLocalTrial },
      hasPendingEdits,
    );
    if (background) toast(t('main.bgDoneToast'));
    else if (usedGuestLocalTrial) toast(t('main.guestLocalDoneToast'));
    persist();
  } catch (err) {
    if (runId !== simRunCounter) return;
    if (err instanceof Error && err.name === 'AbortError') {
      element('#form-error').hidden = true;
      setCalcStatus({ kind: 'aborted' }, false);
    } else {
      if (err instanceof ApiError && err.status === 401) {
        const unsupported = !background ? getWorkerUnsupportedReason(cfg) : null;
        element('#form-error').textContent = unsupported
          ? t('main.guestLocalUnsupported', { reason: unsupported })
          : t('main.authRequiredErr');
        element('#form-error').hidden = false;
        setCalcStatus({ kind: 'auth-required' });
        toast(t('main.authRequiredToast'));
      } else {
        element('#form-error').textContent = err instanceof Error ? err.message : t('main.simExecFailed');
        element('#form-error').hidden = false;
        setCalcStatus({ kind: 'failed' });
      }
    }
  } finally {
    if (activeSimAbort === controller) {
      activeSimAbort = null;
    }
    if (runId === simRunCounter) {
      runBtn.disabled = false;
      cancelBtn.hidden = true;
      window.setTimeout(() => {
        if (runId === simRunCounter) element('#progress-wrap').hidden = true;
      }, 650);
    }
  }
}

let engineBadgeState: { checked: boolean; online: boolean; engineName?: string } = { checked: false, online: false };

function isGuestAuthRequired(): boolean {
  return currentAuth.authRequired && !currentAuth.authenticated;
}

function updateEngineBadge(online: boolean, engineName?: string): void {
  engineBadgeState = { checked: true, online, engineName };
  const badge = element('#engine-badge');
  badge.textContent = online
    ? (isGuestAuthRequired() ? t('app.engineGuestLocal') : t('app.engineOnline'))
    : engineName === 'worker-reduced'
      ? t('app.engineWorker')
      : t('app.engineOffline');
  badge.classList.toggle('online', online);
  badge.classList.toggle('offline', !online);
}

// Furnace size presets
document.querySelectorAll<HTMLButtonElement>('[data-size]').forEach(btn => {
  btn.addEventListener('click', () => {
    const [dStr, hStr] = (btn.dataset.size ?? '').split(',');
    const d = Number(dStr);
    const h = Number(hStr);
    if (!d || !h) return;
    const form = element<HTMLFormElement>('#config-form');
    (form.elements.namedItem('diameter') as HTMLInputElement).value = String(d);
    (form.elements.namedItem('height') as HTMLInputElement).value = String(h);
    onFormChanged();
  });
});

// Layout segmented buttons
document.querySelectorAll<HTMLButtonElement>('[data-layout]').forEach(btn => {
  btn.addEventListener('click', () => {
    const form = element<HTMLFormElement>('#config-form');
    (form.elements.namedItem('layout') as HTMLInputElement).value = btn.dataset.layout!;
    document.querySelectorAll('[data-layout]').forEach(b => b.classList.toggle('active', b === btn));
    onFormChanged();
  });
});

function applyArrangementEdit(next: ArrangementObject[]): void {
  cancelPlacement();
  formRevision++;
  clearCurrentResultForConfigChange();
  arrangement = next;
  syncArrangementEditor(storedConfig);
  dirty = true;
  syncPreviewGeometry(storedConfig);
  updateFrame();
  persist();
}

element('#arrangement-object').addEventListener('change', e => {
  e.stopPropagation();
  selectedObjectId = (e.target as HTMLSelectElement).value;
  syncArrangementEditor(storedConfig);
});
element('#arrangement-label').addEventListener('change', event => {
  event.stopPropagation();
  const label = (event.target as HTMLInputElement).value.trim() || undefined;
  applyArrangementEdit(moveArrangementObject(arrangement, selectedObjectId, { label }));
});
document.querySelectorAll<HTMLInputElement>('[data-arr-field]').forEach(input => {
  input.addEventListener('change', event => {
    event.stopPropagation();
    if (!selectedObjectId) return;
    const field = input.dataset.arrField as keyof ArrangementObject;
    const val = input.valueAsNumber;
    if (!Number.isFinite(val) || Math.abs(val) > MAX_ARRANGEMENT_VALUE
      || (input.min && val < Number(input.min)) || (input.max && val > Number(input.max))
      || (field === 'spokes' && !Number.isInteger(val))) {
      syncArrangementEditor(storedConfig);
      toast(t('main.invalidObjValues'));
      return;
    }
    applyArrangementEdit(moveArrangementObject(arrangement, selectedObjectId, { [field]: val }));
  });
});
element('#arrangement-reset').addEventListener('click', () => {
  applyArrangementEdit(generateArrangement(storedConfig));
  toast(t('main.arrangementReset'));
});
element('#arrangement-add').addEventListener('click', () => {
  const kind = element<HTMLSelectElement>('#arrangement-type').value as 'tray' | 'post' | 'baffle';
  const { diameter, height } = storedConfig;
  const id = nextArrangementId(kind);
  const base = { id, kind, role: 'solid', material: 'graphite', x: 0, y: -0.36 * height, z: 0, rotationY: 0 } as const;
  const item: ArrangementObject = kind === 'post'
    ? { ...base, shape: 'cylinder', x: 0.28 * diameter, diameter: Math.max(8, 0.08 * diameter), height: 0.2 * height }
    : kind === 'tray'
      ? { ...base, shape: 'grate-disc', diameter: 0.72 * diameter, thickness: Math.max(4, 0.025 * height), spokes: 6, barWidth: Math.max(4, 0.035 * diameter) }
      : { ...base, shape: 'annulus', diameter: 0.86 * diameter, innerDiameter: 0.44 * diameter, thickness: Math.max(4, 0.025 * height) };
  selectedObjectId = id;
  applyArrangementEdit([...arrangement, item]);
});
element('#arrangement-copy').addEventListener('click', () => {
  const item = arrangement.find(object => object.id === selectedObjectId);
  if (!item) return;
  const effective = effectiveArrangementFor(storedConfig).find(object => object.id === item.id);
  if (!effective) return;
  const y = copyArrangementHeight(effective, storedConfig);
  if (y === undefined) {
    toast(t('main.copyNoRoom'));
    return;
  }
  const id = nextArrangementId(item.kind);
  selectedObjectId = id;
  const label = t('spatial.copySuffix', { name: (item.label || kindName(item.kind)).slice(0, 32) });
  applyArrangementEdit([...arrangement, { ...item, id, label, y }]);
});
element('#arrangement-remove').addEventListener('click', () => {
  applyArrangementEdit(arrangement.filter(object => object.id !== selectedObjectId));
});

function nextArrangementId(kind: ArrangementObject['kind']): string {
  let number = 1;
  const ids = new Set(arrangement.map(item => item.id));
  while (ids.has(`custom-${kind}-${number}`)) number++;
  return `custom-${kind}-${number}`;
}

function applySensorEdit(points: SensorPoint[], index: number): void {
  const select = element<HTMLSelectElement>('select[name="sensorLayout"]');
  const previousLayout = select.value;
  select.value = 'points';
  try {
    const cfg = readConfig(storedConfig.mechanismYaml, points);
    selectedSensorIndex = index;
    window.clearTimeout(formInputTimer);
    formInputTimer = undefined;
    applyConfigState(cfg, arrangement);
  } catch (error) {
    select.value = previousLayout;
    syncSensorEditor(storedConfig);
    toast((error as Error).message);
  }
}

element('#sensor-point').addEventListener('change', event => {
  event.stopPropagation();
  selectedSensorIndex = Number((event.target as HTMLSelectElement).value);
  syncSensorEditor(storedConfig);
});
element('#sensor-customize').addEventListener('click', () => {
  applySensorEdit(sensorPositions(storedConfig), selectedSensorIndex);
});
element('#sensor-add').addEventListener('click', () => {
  const points = sensorPositions(storedConfig);
  let number = points.length + 1;
  while (points.some(point => point.label === t('spatial.sensorNewLabel', { n: number }))) number++;
  const source = points[selectedSensorIndex] ?? { x: 0, y: 0, z: 0 };
  const y = source.y > 0 ? source.y - storedConfig.height * 0.08 : source.y + storedConfig.height * 0.08;
  applySensorEdit([...points, { ...source, label: t('spatial.sensorNewLabel', { n: number }), y }], points.length);
});
element('#sensor-remove').addEventListener('click', () => {
  applySensorEdit(storedConfig.sensorPoints.filter((_, index) => index !== selectedSensorIndex), selectedSensorIndex);
});
for (const field of ['label', 'x', 'y', 'z'] as const) {
  const input = element<HTMLInputElement>(`#sensor-${field}`);
  input.addEventListener('change', event => {
    event.stopPropagation();
    editSelectedSensor({ [field]: field === 'label' ? input.value : input.valueAsNumber });
  });
}

function editSelectedSensor(patch: Partial<SensorPoint>): void {
  applySensorEdit(storedConfig.sensorPoints.map((item, index) =>
    index === selectedSensorIndex ? { ...item, ...patch } : item), selectedSensorIndex);
}

const CONFIG_TABS: ConfigTab[] = ['process', 'loading', 'spatial', 'solver'];
function configTabSubtitle(tab: ConfigTab): string {
  return t(`config.subtitle.${tab}` as MessageKey);
}

function showConfigTab(tab: ConfigTab, focusTab = false, resetScroll = true): void {
  activeConfigTab = tab;
  document.querySelectorAll<HTMLButtonElement>('[data-config-tab]').forEach(button => {
    const selected = button.dataset.configTab === tab;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (selected && focusTab) button.focus();
  });
  const subtitle = document.querySelector<HTMLElement>('#config-step-subtitle');
  if (subtitle) subtitle.textContent = configTabSubtitle(tab);
  for (const key of CONFIG_TABS) {
    const panel = element(`#config-panel-${key}`);
    if (key === tab) panel.removeAttribute('hidden');
    else panel.setAttribute('hidden', 'until-found');
  }
  if (resetScroll) {
    const form = document.querySelector<HTMLElement>('#config-form');
    if (form) form.scrollTop = 0;
  }
  activeViewportSelection = tab === 'spatial' ? currentBlueprintTarget() : null;
  syncSpatialVisuals?.();
}

for (const key of CONFIG_TABS) {
  element(`#config-panel-${key}`).addEventListener('beforematch', () => {
    showConfigTab(key, false, false);
  });
}

const configTablist = element('.config-tablist');
configTablist.addEventListener('click', event => {
  const button = (event.target as Element | null)?.closest<HTMLButtonElement>('[data-config-tab]');
  if (!button) return;
  showConfigTab(button.dataset.configTab as ConfigTab);
});
configTablist.addEventListener('keydown', event => {
  const idx = CONFIG_TABS.indexOf(activeConfigTab);
  if (idx < 0) return;
  let nextIdx = -1;
  if (event.key === 'ArrowRight') nextIdx = (idx + 1) % CONFIG_TABS.length;
  else if (event.key === 'ArrowLeft') nextIdx = (idx - 1 + CONFIG_TABS.length) % CONFIG_TABS.length;
  else if (event.key === 'Home') nextIdx = 0;
  else if (event.key === 'End') nextIdx = CONFIG_TABS.length - 1;
  if (nextIdx >= 0) {
    event.preventDefault();
    showConfigTab(CONFIG_TABS[nextIdx], true);
  }
});

function setActivePort(port: 'inlet' | 'outlet'): void {
  activePort = port;
  document.querySelectorAll<HTMLButtonElement>('[data-active-port]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.activePort === port);
  });
  syncActivePortSlider?.(storedConfig);
  syncSpatialVisuals?.();
}

syncActivePortSlider = (config: Config) => {
  const slider = document.querySelector<HTMLInputElement>('#active-port-opening-slider');
  const valEl = document.querySelector<HTMLElement>('#active-port-opening-val');
  if (!slider || !valEl) return;
  const maxOpen = Math.floor(config.route === 'side'
    ? Math.min(config.diameter, config.height) / 2
    : config.diameter / 2);
  slider.max = String(Math.max(20, maxOpen));
  const current = config[`${activePort}OpeningMm`];
  slider.value = String(Math.min(maxOpen, Math.max(0, current)));
  valEl.textContent = current > 0 ? `${current.toFixed(0)} mm` : t('spatial.auto');
};

for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-route-choice]')) {
  btn.addEventListener('click', () => {
    const route = btn.dataset.routeChoice as Config['route'];
    const sel = element<HTMLSelectElement>('select[name="route"]');
    if (sel.value === route) return;
    sel.value = route;
    onFormChanged();
  });
}

for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-active-port]')) {
  btn.addEventListener('click', () => setActivePort(btn.dataset.activePort as 'inlet' | 'outlet'));
}

element('#center-active-port').addEventListener('click', () => {
  setPortPosition(activePort, { x: 0, y: 0, z: 0 });
});

element<HTMLInputElement>('#active-port-opening-slider').addEventListener('input', event => {
  event.stopPropagation();
  const value = (event.currentTarget as HTMLInputElement).valueAsNumber;
  element<HTMLInputElement>(`[name="${activePort}OpeningMm"]`).value = String(value);
  const valEl = document.querySelector<HTMLElement>('#active-port-opening-val');
  if (valEl) valEl.textContent = value > 0 ? `${value.toFixed(0)} mm` : t('spatial.auto');
  onFormChanged();
});

element<HTMLButtonElement>('#toggle-3d-gizmo').addEventListener('click', event => {
  gizmoEnabled = !gizmoEnabled;
  (event.currentTarget as HTMLButtonElement).setAttribute('aria-pressed', String(gizmoEnabled));
  syncSpatialVisuals?.();
});

function currentBlueprintTarget(): BlueprintTarget | null {
  if (activeSpatialPane === 'objects') {
    return selectedObjectId ? { kind: 'object', id: selectedObjectId } : null;
  }
  if (activeSpatialPane === 'ports') {
    return activePort === 'inlet' ? { kind: 'inlet', id: 'inlet' } : { kind: 'outlet', id: 'outlet' };
  }
  const sensor = sensorPositions(storedConfig)[selectedSensorIndex];
  return sensor ? { kind: 'sensor', id: sensor.label } : null;
}

function showSpatialPane(pane: SpatialPane, openPanel = false): void {
  activeSpatialPane = pane;
  document.querySelectorAll<HTMLButtonElement>('[data-spatial-tab]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.spatialTab === pane));
  });
  document.querySelectorAll<HTMLElement>('[data-spatial-pane]').forEach(section => {
    section.hidden = section.dataset.spatialPane !== pane;
  });
  if (openPanel) {
    if (panelMedia.matches) togglePanel('results', false);
    togglePanel('settings', true);
    showConfigTab('spatial');
    return;
  }
  syncSpatialVisuals?.();
}

function previewSpatialTargetMove(target: BlueprintTarget, point: BlueprintPoint): void {
  if (target.kind === 'object') {
    const obj = arrangement.find(item => item.id === target.id);
    if (!obj) return;
    arrangement = moveArrangementObject(arrangement, obj.id, point);
    for (const axis of ['x', 'y', 'z'] as const) {
      const input = document.querySelector<HTMLInputElement>(`[data-arr-field="${axis}"]`);
      if (input) input.value = String(Number(point[axis].toFixed(1)));
    }
    syncPreviewGeometry(storedConfig);
    spatialBlueprint.render(storedConfig, effectiveArrangementFor(storedConfig), target);
    scene?.setGizmoPosition(point);
    return;
  }
  if (target.kind === 'sensor') {
    const points = sensorPositions(storedConfig);
    const idx = points.findIndex(p => p.label === target.id);
    if (idx < 0) return;
    const updatedPoints = points.map((p, i) => (i === idx ? { ...p, ...point } : p));
    const previewConfig: Config = { ...storedConfig, sensorLayout: 'points', sensorPoints: updatedPoints };
    for (const axis of ['x', 'y', 'z'] as const) {
      const input = document.querySelector<HTMLInputElement>(`#sensor-${axis}`);
      if (input) input.value = String(Number(point[axis].toFixed(1)));
    }
    syncPreviewGeometry(previewConfig);
    spatialBlueprint.render(previewConfig, effectiveArrangementFor(previewConfig), target);
    scene?.setGizmoPosition(point);
    return;
  }
  const previewConfig: Config = {
    ...storedConfig,
    [`${target.kind}X`]: point.x,
    [`${target.kind}Y`]: point.y,
    [`${target.kind}Z`]: point.z,
  };
  syncPreviewGeometry(previewConfig);
  spatialBlueprint.render(previewConfig, effectiveArrangementFor(previewConfig), target);
  scene?.setGizmoPosition(point);
}

function commitSpatialTargetMove(target: BlueprintTarget, point: BlueprintPoint): void {
  if (target.kind === 'object') {
    applyArrangementEdit(moveArrangementObject(arrangement, target.id, point));
    return;
  }
  if (target.kind === 'sensor') {
    const points = sensorPositions(storedConfig);
    const idx = points.findIndex(p => p.label === target.id);
    if (idx < 0) return;
    const updatedPoints = points.map((p, i) => (i === idx ? { ...p, ...point } : p));
    applySensorEdit(updatedPoints, idx);
    return;
  }
  setPortPosition(target.kind, point);
}

const spatialBlueprint = new SpatialBlueprint(element('#spatial-blueprint'), {
  onSelect: target => {
    if (target.kind === 'object') {
      selectedObjectId = target.id;
      showSpatialPane('objects');
      syncArrangementEditor(storedConfig);
    } else if (target.kind === 'sensor') {
      const idx = sensorPositions(storedConfig).findIndex(p => p.label === target.id);
      if (idx >= 0) {
        selectedSensorIndex = idx;
        showSpatialPane('sensors');
        syncSensorEditor(storedConfig);
      }
    } else {
      activePort = target.kind;
      setActivePort(target.kind);
      showSpatialPane('ports');
    }
  },
  onDrag: ({ target, point }) => {
    previewSpatialTargetMove(target, point);
  },
  onCommit: ({ target, point, moved }) => {
    if (moved) commitSpatialTargetMove(target, point);
  },
});

let gizmoDragMoved = false;
let gizmoDragStart: BlueprintPoint | null = null;

function activeGizmoTarget(): BlueprintTarget | null {
  const settingsVisible = !element('#settings-panel').hidden;
  if (activeConfigTab === 'spatial' && settingsVisible) {
    return currentBlueprintTarget();
  }
  return activeViewportSelection;
}

function showDragHud(target: BlueprintTarget, point: BlueprintPoint): void {
  const hud = document.querySelector<HTMLElement>('#probe-hud');
  if (!hud) return;
  const objItem = target.kind === 'object' ? arrangement.find(item => item.id === target.id) : undefined;
  const label = target.kind === 'inlet'
    ? t('spatial.inlet')
    : target.kind === 'outlet'
      ? t('spatial.outlet')
      : target.kind === 'sensor'
        ? formatSensorLabel(target.id)
        : (objItem?.label || kindName(objItem?.kind ?? 'felt'));
  hud.innerHTML = `<div class="probe-head">${escapeHtml(label)}</div><div class="probe-val">X ${point.x.toFixed(1)} · Y ${point.y.toFixed(1)} · Z ${point.z.toFixed(1)} mm</div>`;
  const screen = scene?.getGizmoScreenPoint();
  const maxLeft = Math.max(16, window.innerWidth - 260);
  const maxTop = Math.max(76, window.innerHeight - 90);
  const left = Math.max(16, Math.min(maxLeft, (screen?.x ?? window.innerWidth * 0.5) + 22));
  const top = Math.max(76, Math.min(maxTop, (screen?.y ?? window.innerHeight * 0.5) - 20));
  hud.style.left = `${left}px`;
  hud.style.top = `${top}px`;
  hud.hidden = false;
}

function hideDragHud(): void {
  const hud = document.querySelector<HTMLElement>('#probe-hud');
  if (hud) hud.hidden = true;
}

function currentTargetWorldPoint(target: BlueprintTarget): BlueprintPoint | null {
  if (target.kind === 'object') {
    const obj = effectiveArrangementFor(storedConfig).find(o => o.id === target.id);
    return obj ? { x: obj.x, y: obj.y, z: obj.z } : null;
  }
  if (target.kind === 'sensor') {
    const sensor = sensorPositions(storedConfig).find(s => s.label === target.id);
    return sensor ? { x: sensor.x, y: sensor.y, z: sensor.z } : null;
  }
  const g = portGeometry(storedConfig, target.kind);
  return { x: g.x, y: g.y, z: g.z };
}

function clampGizmoPoint(target: BlueprintTarget, raw: BlueprintPoint): BlueprintPoint {
  if (target.kind === 'object') {
    const obj = effectiveArrangementFor(storedConfig).find(o => o.id === target.id);
    if (!obj) return raw;
    const maxY = Math.max(0, (storedConfig.height - verticalSizeOf(obj)) / 2);
    const clampedY = Math.max(-maxY, Math.min(maxY, raw.y));
    const fitted = fitArrangementPosition(
      { ...obj, y: clampedY },
      { ...raw, y: clampedY },
      'y',
      storedConfig,
    );
    return {
      x: Math.round(fitted.x * 10) / 10,
      y: Math.round(clampedY * 10) / 10,
      z: Math.round(fitted.z * 10) / 10,
    };
  }
  if (target.kind === 'sensor') {
    return clampSensorPoint(raw, storedConfig);
  }
  return clampPortPoint(target.kind, raw, storedConfig);
}

scene?.setGizmoHandlers(
  raw => {
    const target = activeGizmoTarget();
    if (!target) return;
    if (!gizmoDragStart) {
      gizmoDragStart = currentTargetWorldPoint(target) ?? raw;
      lastDragPreviewPoint = { ...gizmoDragStart };
      gizmoDragMoved = false;
    }
    const clamped = clampGizmoPoint(target, raw);
    if (Math.hypot(clamped.x - gizmoDragStart.x, clamped.y - gizmoDragStart.y, clamped.z - gizmoDragStart.z) >= 0.01) {
      gizmoDragMoved = true;
    }
    if (target.kind === 'object') {
      const prev = lastDragPreviewPoint ?? gizmoDragStart;
      const delta = { x: clamped.x - prev.x, y: clamped.y - prev.y, z: clamped.z - prev.z };
      lastDragPreviewPoint = clamped;
      arrangement = moveArrangementObject(arrangement, target.id, clamped);
      for (const axis of ['x', 'y', 'z'] as const) {
        const input = document.querySelector<HTMLInputElement>(`[data-arr-field="${axis}"]`);
        if (input) input.value = String(Number(clamped[axis].toFixed(1)));
      }
      scene?.translateVisualObject(target.id, delta);
      scene?.setGizmoPosition(clamped);
      spatialBlueprint.render(storedConfig, effectiveArrangementFor(storedConfig), target);
    } else {
      lastDragPreviewPoint = clamped;
      previewSpatialTargetMove(target, clamped);
    }
    showDragHud(target, clamped);
  },
  raw => {
    const target = activeGizmoTarget();
    const moved = gizmoDragMoved;
    gizmoDragStart = null;
    lastDragPreviewPoint = null;
    gizmoDragMoved = false;
    hideDragHud();
    if (!target || !moved) return;
    const clamped = clampGizmoPoint(target, raw);
    currentGeometry = '';
    commitSpatialTargetMove(target, clamped);
  },
);

syncSpatialVisuals = () => {
  const effective = effectiveArrangementFor(storedConfig);
  const target = activeGizmoTarget();
  spatialBlueprint.render(storedConfig, effective, target ?? currentBlueprintTarget());

  const selectedSensorLabel = target?.kind === 'sensor' ? target.id : '';
  scene?.setSelectedSensor(selectedSensorLabel);

  if (!gizmoEnabled || !target) {
    scene?.setGizmoTarget(null);
    return;
  }
  if (target.kind === 'object') {
    const obj = effective.find(o => o.id === target.id);
    scene?.setGizmoTarget(obj ? { x: obj.x, y: obj.y, z: obj.z } : null, { x: true, y: true, z: true });
  } else if (target.kind === 'sensor') {
    const sensor = sensorPositions(storedConfig).find(s => s.label === target.id);
    scene?.setGizmoTarget(sensor ? { x: sensor.x, y: sensor.y, z: sensor.z } : null, { x: true, y: true, z: true });
  } else {
    const g = portGeometry(storedConfig, target.kind);
    const axes = storedConfig.route === 'side'
      ? { x: false, y: true, z: true }
      : { x: true, y: false, z: true };
    scene?.setGizmoTarget({ x: g.x, y: g.y, z: g.z }, axes);
  }
};

element('#open-spatial-editor').addEventListener('click', () =>
  showSpatialPane(activeSpatialPane, true));
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-spatial-tab]')) {
  button.addEventListener('click', () => showSpatialPane(button.dataset.spatialTab as SpatialPane));
}
scene?.setSpatialSelectionHandler(selection => {
  if (!selection) {
    activeViewportSelection = null;
    scene?.setSelectedObject('');
    syncSpatialVisuals?.();
    return;
  }
  const onSpatialTab = activeConfigTab === 'spatial' && !element('#settings-panel').hidden;
  if (selection.target === 'object') {
    if (!editableObjects(storedConfig).some(item => item.id === selection.id)) return;
    selectedObjectId = selection.id;
    activeViewportSelection = { kind: 'object', id: selection.id };
    if (onSpatialTab) showSpatialPane('objects', false);
    syncArrangementEditor(storedConfig);
  } else if (selection.target === 'sensor') {
    const index = sensorPositions(storedConfig).findIndex(point => point.label === selection.id);
    if (index < 0) return;
    selectedSensorIndex = index;
    activeViewportSelection = { kind: 'sensor', id: selection.id };
    if (onSpatialTab) showSpatialPane('sensors', false);
    syncSensorEditor(storedConfig);
  } else {
    activeViewportSelection = selection.target === 'inlet'
      ? { kind: 'inlet', id: 'inlet' }
      : { kind: 'outlet', id: 'outlet' };
    setActivePort(selection.target);
    if (onSpatialTab) showSpatialPane('ports', false);
    syncSpatialVisuals?.();
  }
});

let placementReturn: HTMLButtonElement | null = null;
function cancelPlacement(): void {
  if (!placementReturn) return;
  scene?.setPlacement(null, () => {});
  element('#placement-banner').hidden = true;
  activePlacementText = null;
  activePlacementOutOfBounds = false;
  if (panelMedia.matches) {
    togglePanel('results', false);
    togglePanel('settings', true);
  }
  placementReturn.focus({ preventScroll: true });
  placementReturn = null;
}
element('#cancel-placement').addEventListener('click', cancelPlacement);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    if (placementReturn) {
      event.preventDefault();
      cancelPlacement();
    } else if (activeViewportSelection) {
      activeViewportSelection = null;
      scene?.setSelectedObject('');
      syncSpatialVisuals?.();
    }
  }
});

function setPortPosition(port: 'inlet' | 'outlet', point: SpatialPoint): void {
  const candidate = portGeometry({
    ...storedConfig, [`${port}X`]: point.x, [`${port}Y`]: point.y, [`${port}Z`]: point.z,
  }, port);
  for (const axis of ['X', 'Y', 'Z'] as const) {
    if (axis === 'X' && storedConfig.route === 'side' || axis === 'Y' && storedConfig.route !== 'side') continue;
    const key = axis.toLowerCase() as keyof SpatialPoint;
    element<HTMLInputElement>(`[name="${port}${axis}"]`).value = String(Number(candidate[key].toFixed(3)));
  }
  onFormChanged();
}

for (const button of document.querySelectorAll<HTMLButtonElement>('[data-center-port]')) {
  button.addEventListener('click', () => setPortPosition(button.dataset.centerPort as 'inlet' | 'outlet', { x: 0, y: 0, z: 0 }));
}
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-place]')) {
  button.disabled = !scene;
  button.addEventListener('click', () => {
    if (!scene) return;
    flushPendingFormChange();
    const target = button.dataset.place as 'object' | 'sensor' | 'inlet' | 'outlet';
    let surface: PlacementSurface;
    let apply: (point: SpatialPoint) => void;
    let camera: CameraPreset;
    let instructionFn: () => string;
    if (target === 'object' || target === 'sensor') {
      const object = target === 'object'
        ? effectiveArrangementFor(storedConfig).find(item => item.id === selectedObjectId) : undefined;
      const item = target === 'object' ? object : storedConfig.sensorPoints[selectedSensorIndex];
      if (!item) return;
      const axis = element<HTMLSelectElement>(`#${target}-placement-plane`).value as keyof SpatialPoint;
      surface = { axis, mm: item[axis] };
      camera = axis === 'y' ? 'top' : axis === 'z' ? 'front' : 'side';
      const lockedVal = Number(item[axis].toFixed(2));
      instructionFn = () => t('spatial.placeKeepAxis', { axis: axis.toUpperCase(), val: lockedVal });
      apply = object
        ? point => {
          const fitted = fitArrangementPosition(object, point, axis, storedConfig);
          // A fitted click below the viewport's coordinate resolution does not change the case.
          if (Math.hypot(fitted.x - object.x, fitted.y - object.y, fitted.z - object.z) < 0.005) {
            toast(t('spatial.placeAlreadyClosest'));
            return;
          }
          applyArrangementEdit(moveArrangementObject(arrangement, object.id, fitted));
        }
        : editSelectedSensor;
    } else {
      const inlet = target === 'inlet';
      if (storedConfig.route === 'side') {
        surface = { wall: inlet ? -1 : 1 };
        camera = 'side';
        instructionFn = () => t(inlet ? 'spatial.placeSideInlet' : 'spatial.placeSideOutlet');
      } else {
        const bottom = (storedConfig.route === 'bottom') === inlet;
        surface = { axis: 'y', mm: storedConfig.height / 2 * (bottom ? -1 : 1) };
        camera = 'top';
        instructionFn = () => t('spatial.placeEndFace', {
          face: t(bottom ? 'spatial.faceBottom' : 'spatial.faceTop'),
          port: t(inlet ? 'spatial.inlet' : 'spatial.outlet'),
        });
      }
      apply = point => setPortPosition(target, point);
    }
    placementReturn = button;
    activePlacementText = instructionFn;
    activePlacementOutOfBounds = false;
    element('#placement-instruction').textContent = instructionFn();
    element('#placement-banner').hidden = false;
    if (panelMedia.matches) togglePanel('settings', false);
    element<HTMLSelectElement>('#camera-preset').value = camera;
    scene.setCameraPreset(camera, 'wall' in surface ? surface.wall : 1);
    scene.setPlacement(surface, point => {
      if (!point) {
        activePlacementOutOfBounds = true;
        element('#placement-instruction').textContent = t('spatial.placeOutOfBounds', { instruction: instructionFn() });
        return;
      }
      const round = (mm: number) => Number(mm.toFixed(2));
      const position = { x: round(point.x), y: round(point.y), z: round(point.z) };
      if ('axis' in surface) position[surface.axis] = surface.mm;
      cancelPlacement();
      apply(position);
    });
  });
}

// Form events, recipe selection & config import/export
let formInputTimer: number | undefined;
element('#config-form').addEventListener('input', ev => {
  if (!(ev.target instanceof HTMLInputElement) || ev.target.type !== 'number'
    || (!ev.target.name && !ev.target.dataset.segmentKey)) return;
  window.clearTimeout(formInputTimer);
  formInputTimer = window.setTimeout(() => {
    formInputTimer = undefined;
    onFormChanged(ev);
  }, 240);
});
element('#config-form').addEventListener('change', event => {
  if ((event.target as HTMLInputElement).closest('#spatial-editor') && !(event.target as HTMLInputElement).name) return;
  window.clearTimeout(formInputTimer);
  formInputTimer = undefined;
  onFormChanged(event);
});
element('#run-location').addEventListener('change', event => event.stopPropagation());
element('#import-mechanism').addEventListener('click', () => element<HTMLInputElement>('#mechanism-file').click());
element<HTMLInputElement>('#mechanism-file').addEventListener('change', async event => {
  event.stopPropagation();
  const input = event.currentTarget as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  const button = element<HTMLButtonElement>('#import-mechanism');
  button.disabled = true;
  const status = element('#mechanism-status');
  const previous = status.textContent;
  status.textContent = t('process.mechanismValidating');
  try {
    if (file.size > 65536) throw new Error(t('main.mechanismSize'));
    const yaml = await file.text();
    const { gas, carrier } = readConfig();
    const solved = await requestStudy<{ reactionCount: number }>('/api/mechanism/check', { gas, carrier, yaml });
    const config = readConfig();
    if (config.gas !== gas || config.carrier !== carrier) throw new Error(t('main.mechanismChanged'));
    applyConfigState(validateConfig({
      ...config,
      mechanismYaml: yaml,
      kineticsModel: 'legacy',
      wallReactionMode: 'off',
      overcoatModel: 'off',
      temperature: Math.min(1300, Math.max(800, config.temperature)),
      pressure: Math.max(1, config.pressure),
      zoneTemperatures: config.zoneTemperatures.map(val => Math.min(1300, Math.max(800, val))),
      schedule: config.schedule.map(seg => ({
        ...seg,
        temperature: Math.min(1300, Math.max(800, seg.temperature)),
        pressure: Math.max(1, seg.pressure),
      })),
    }), arrangement);
    status.textContent = t('process.mechanismReactions', { count: solved.reactionCount });
  } catch (error) {
    status.textContent = previous;
    toast((error as Error).message || t('main.mechanismFail'));
  } finally {
    button.disabled = false;
  }
});
element('#remove-mechanism').addEventListener('click', () => {
  try {
    applyConfigState(readConfig(''), arrangement);
  } catch (error) {
    toast((error as Error).message);
  }
});
element('#import-stl').addEventListener('click', () => element<HTMLInputElement>('#stl-file').click());
element<HTMLInputElement>('#stl-file').addEventListener('change', async event => {
  event.stopPropagation();
  const input = event.currentTarget as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  const importButton = element<HTMLButtonElement>('#import-stl');
  importButton.disabled = true;
  const previousStatus = element('#stl-status').textContent;
  element('#stl-status').textContent = t('loading.stlReading');
  try {
    const up = element<HTMLSelectElement>('#stl-up').value;
    const step = /\.(step|stp)$/i.test(file.name);
    let feltMesh: number[];
    if (import.meta.env.MODE !== 'offline' && step) {
      const { readCenteredStep } = await import('./ui/step-import');
      feltMesh = await readCenteredStep(file, up);
    } else {
      if (step) throw new Error(t('main.stepOnlineOnly'));
      const { readCenteredStl } = await import('./ui/stl-import');
      feltMesh = await readCenteredStl(file, Number(element<HTMLSelectElement>('#stl-unit').value), up);
    }
    const cfg = readConfig();
    applyConfigState(validateConfig({ ...cfg, feltMesh, solverMode: '3d' }), arrangement);
  } catch (error) {
    element('#stl-status').textContent = previousStatus;
    toast((error as Error).message || t('main.preformFail'));
  } finally {
    importButton.disabled = false;
  }
});
element('#remove-stl').addEventListener('click', () => {
  try {
    applyConfigState(validateConfig({ ...readConfig(), feltMesh: [] }), arrangement);
  } catch (error) {
    toast((error as Error).message);
  }
});
element('#add-process-segment').addEventListener('click', () => {
  try {
    const config = readConfig();
    if (config.inletControlMode === 'velocity' || config.flow == null) {
      return toast(t('main.scheduleVelUnsupported'));
    }
    const previous = config.schedule.at(-1);
    const hours = config.schedule.length ? Math.min(10, 500 - config.hours) : config.hours || 10;
    if (hours < 0.01) return toast(t('main.scheduleMaxHours'));
    const { pressure, flow, temperature } = previous ?? { pressure: config.pressure, flow: config.flow, temperature: config.temperature };
    config.schedule.push({ hours, pressure, flow, temperature, ramp: false, flip: false, stripDepthMm: 0 });
    const scheduled = validateConfig(config);
    window.clearTimeout(formInputTimer);
    applyConfigState(scheduled, arrangement, { manualHoldHours: previous ? manualHoldHours : config.hours });
    element('#process-segments').querySelector<HTMLInputElement>('fieldset:last-child input')?.focus();
  } catch (err) {
    toast((err as Error).message);
  }
});
element('#process-segments').addEventListener('click', event => {
  const target = (event.target as HTMLElement).closest<HTMLButtonElement>('button[data-remove-segment]');
  if (!target) return;
  target.closest('fieldset')?.remove();
  window.clearTimeout(formInputTimer);
  const host = element('#process-segments');
  const schedule = readSchedule(host);
  if (schedule.length) {
    schedule[0].flip = false;
    schedule[0].stripDepthMm = 0;
  } else {
    element<HTMLInputElement>('input[name="hours"]').value = String(manualHoldHours);
  }
  renderSchedule(host, { ...storedConfig, schedule });
  onFormChanged();
});
for (const [key, low, high] of [['flow', 0.1, 100], ['pressure', 1, 100]] as const) {
  const select = element<HTMLSelectElement>('#' + key + '-unit');
  let previousFactor = gasUnitFactor(key);
  select.addEventListener('change', event => {
    event.stopPropagation();
    const input = element<HTMLInputElement>(`input[name="${key}"]`);
    const canonical = input.valueAsNumber / previousFactor;
    const factor = gasUnitFactor(key);
    previousFactor = factor;
    const convert = (n: number) => String(Number((n * factor).toPrecision(13)));
    const effLow = key === 'pressure' ? pressureBoundsForKinetics(storedConfig.kineticsModel)[0] : low;
    input.min = convert(effLow);
    input.max = convert(high);
    input.value = Number.isFinite(canonical) ? convert(canonical) : '';
    const unit = input.closest('label')?.querySelector('small');
    if (unit) unit.textContent = select.value;
    updateLabels(storedConfig);
  });
}
element('#run-simulation').addEventListener('click', () => startSimulation());
element('#cancel-simulation').addEventListener('click', () => {
  activeSimAbort?.abort();
});

element<HTMLSelectElement>('#process-recipe').addEventListener('change', e => {
  e.stopPropagation();
  const sel = e.target as HTMLSelectElement;
  const recipe = PROCESS_RECIPES.find(r => r.id === sel.value);
  if (!recipe) return;
  applyConfigState(validateConfig(recipe.config), undefined, {
    resetViewOverrides: true,
    recipeId: recipe.id,
  });
  toast(t('main.recipeLoaded', { name: recipe.name }));
});

element('#defaults').addEventListener('click', () => {
  applyConfigState({ ...DEFAULT }, undefined, {
    resetViewOverrides: true,
    recipeId: 'standard-ch4',
  });
  toast(t('main.defaultsRestored'));
});

element('#export-openfoam-case').addEventListener('click', async () => {
  flushPendingFormChange();
  try {
    const blob = await exportOpenFoamCase(storedConfig, effectiveArrangementFor(storedConfig));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `cvi-openfoam-${storedConfig.layout}-${Math.round(storedConfig.temperature)}C.tar.gz`;
    a.click();
    URL.revokeObjectURL(a.href);
    toast(t('main.openfoamExported'));
  } catch (err) {
    toast((err as Error).message || t('main.openfoamExportFail'));
  }
});

studies.production.setApplyConfigHandler(cfg => {
  try {
    applyConfigState(validateConfig(cfg), undefined, { resetViewOverrides: false });
    toast(t('main.optApplied'));
  } catch (err) {
    toast((err as Error).message);
  }
});

element('#export-config').addEventListener('click', () => {
  flushPendingFormChange();
  if (!element('#form-error').hidden) {
    toast(t('main.fixBeforeSave'));
    return;
  }
  const blob = new Blob([JSON.stringify({ config: storedConfig, arrangement, manualHoldHours }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-case-${storedConfig.gas}-${storedConfig.temperature}C.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});

element('#import').addEventListener('click', () => element<HTMLInputElement>('#file-input').click());
element<HTMLInputElement>('#file-input').addEventListener('change', async e => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    const cfg = validateConfig(parsed.config ?? parsed);
    const customArr = sanitizeArrangement(parsed.arrangement) ?? undefined;
    if (parsed.arrangement != null && !customArr) throw new Error(t('main.invalidArrangement'));
    applyConfigState(cfg, customArr, { resetViewOverrides: true, manualHoldHours: restoredHoldHours(parsed.manualHoldHours, cfg) });
    toast(t('main.configImported'));
  } catch (error) {
    toast(t('main.importFailed', { msg: (error as Error).message }));
  } finally {
    (e.target as HTMLInputElement).value = '';
  }
});

function defaultColormapForView(viewMode: ViewMode, heating: Config['heatingMode']): ColormapName {
  if (viewMode === 'temperature') return 'inferno';
  if (viewMode === 'pressure' || viewMode === 'flow') return 'turbo';
  if (viewMode === 'porosity') return 'plasma';
  if (viewMode === 'magnetic') return heating === 'ecvi' ? 'turbo' : 'plasma';
  return 'viridis';
}

function syncSubbars(): void {
  const showSpecies = mode === 'species';
  const showEm = mode === 'magnetic' && storedConfig.heatingMode !== 'resistance';
  element('#species-subbar').hidden = !showSpecies;
  element('#em-subbar').hidden = !showEm;
  const options = document.querySelector<HTMLDetailsElement>('#scene-options');
  if (options && (showSpecies || showEm)) options.open = true;
  const voxel = result?.voxel;
  const available = { b: true, j: Boolean(voxel?.jMagStages?.length), q: Boolean(voxel?.emPowerStages?.length) };
  if (result && !available[emView]) {
    emView = 'b';
    scene?.setEmView(emView);
  }
  const speciesAvailable: Record<SpeciesView, boolean> = {
    c1: true,
    c2: Boolean(voxel?.c2Stages?.length),
    c3: Boolean(voxel?.c3Stages?.length),
    c4: Boolean(voxel?.c4Stages?.length),
    c5: Boolean(voxel?.c5Stages?.length),
    thiele: Boolean(voxel?.thieleStages?.length),
  };
  if (!speciesAvailable[speciesView]) {
    speciesView = 'c1';
    scene?.setSpeciesView(speciesView);
  }
  document.querySelectorAll<HTMLButtonElement>('[data-species]').forEach(b => {
    b.disabled = !speciesAvailable[b.dataset.species as SpeciesView];
    b.title = b.disabled ? t('viewport.speciesDisabled') : '';
    b.classList.toggle('active', b.dataset.species === speciesView);
  });
  document.querySelectorAll<HTMLButtonElement>('[data-em]').forEach(b => {
    b.disabled = !available[b.dataset.em as EmView];
    b.title = b.disabled ? t('viewport.emDisabled') : '';
    b.classList.toggle('active', b.dataset.em === emView);
  });
}

function selectViewTab(viewMode: ViewMode): void {
  document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach(button => {
    const selected = button.dataset.view === viewMode;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-selected', String(selected));
  });
}

function applyAutoSliceAndColormap(): void {
  if (!manualColormap) {
    colormap = defaultColormapForView(mode, storedConfig.heatingMode);
    element<HTMLSelectElement>('#colormap-select').value = colormap;
    scene?.setColormap(colormap);
  }
  const isChamberField =
    mode === 'temperature' || mode === 'pressure' || mode === 'species' || mode === 'magnetic' || mode === 'flow';
  if (!manualSlice && !cutaway) {
    const nextAxis: SliceAxis = isChamberField ? 'xy' : 'none';
    if (nextAxis !== sliceAxis) {
      sliceAxis = nextAxis;
      sliceOffset = 0;
      const sel = element<HTMLSelectElement>('#slice-axis');
      const slider = element<HTMLInputElement>('#slice-offset');
      sel.value = sliceAxis;
      slider.value = '0';
      slider.hidden = sliceAxis === 'none';
      scene?.setSlice(sliceAxis, sliceOffset);
    }
  }
}

// View Tabs, Species/EM Bars & Scene Controls
document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach(btn => {
  btn.addEventListener('click', () => {
    if (btn.dataset.view === 'deposition' && !result?.voxel?.depositionStages?.length) {
      return toast(t('main.depositionNeedFvm'));
    }
    mode = btn.dataset.view as ViewMode;
    selectViewTab(mode);
    if (mode === 'magnetic') {
      emView = storedConfig.heatingMode === 'ecvi' ? 'j' : 'b';
      scene?.setEmView(emView);
    }
    syncSubbars();
    if (mode !== 'density' && mode !== 'porosity' && renderStyle === 'realistic') {
      renderStyle = 'scientific';
      document.querySelectorAll('[data-render-style]').forEach(b =>
        b.classList.toggle('active', (b as HTMLButtonElement).dataset.renderStyle === 'scientific'),
      );
      scene?.setRenderStyle('scientific');
    }
    applyAutoSliceAndColormap();
    updateLegend();
    if (result) updateFrame();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-species]').forEach(btn => {
  btn.addEventListener('click', () => {
    speciesView = btn.dataset.species as SpeciesView;
    syncSubbars();
    scene?.setSpeciesView(speciesView);
    updateLegend();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-em]').forEach(btn => {
  btn.addEventListener('click', () => {
    emView = btn.dataset.em as EmView;
    document.querySelectorAll('[data-em]').forEach(b => b.classList.toggle('active', b === btn));
    scene?.setEmView(emView);
    updateLegend();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-render-style]').forEach(btn => {
  btn.addEventListener('click', () => {
    renderStyle = btn.dataset.renderStyle as RenderStyle;
    document.querySelectorAll('[data-render-style]').forEach(b => b.classList.toggle('active', b === btn));
    scene?.setRenderStyle(renderStyle);
    updateLegend();
  });
});

element<HTMLSelectElement>('#colormap-select').addEventListener('change', e => {
  manualColormap = true;
  colormap = (e.target as HTMLSelectElement).value as ColormapName;
  scene?.setColormap(colormap);
  updateLegend();
});

const sliceAxisSelect = element<HTMLSelectElement>('#slice-axis');
const sliceOffsetSlider = element<HTMLInputElement>('#slice-offset');
sliceAxisSelect.addEventListener('change', () => {
  manualSlice = true;
  sliceAxis = sliceAxisSelect.value as SliceAxis;
  sliceOffsetSlider.hidden = sliceAxis === 'none';
  scene?.setSlice(sliceAxis, sliceOffset);
});
sliceOffsetSlider.addEventListener('input', () => {
  manualSlice = true;
  sliceOffset = Number(sliceOffsetSlider.value);
  scene?.setSlice(sliceAxis, sliceOffset);
});

element<HTMLSelectElement>('#diagnostic-overlay').addEventListener('change', event => {
  const select = event.currentTarget as HTMLSelectElement;
  const overlay = select.value as DiagnosticOverlay;
  if ((overlay === 'mesh' && !result?.diagnostics?.meshStats)
    || (overlay === 'pore' && !result?.voxel?.poreClosedStages?.length)
    || (overlay === 'vectors' && !result?.voxel?.velocityStages?.length)) {
    select.value = 'none';
    scene?.setDiagnosticOverlay('none');
    return toast(t('main.overlayNeedField'));
  }
  scene?.setDiagnosticOverlay(overlay);
});
element('#toggle-copper').addEventListener('click', () => {
  copperVisible = !copperVisible;
  const btn = element('#toggle-copper');
  btn.classList.toggle('is-active', copperVisible);
  btn.setAttribute('aria-pressed', String(copperVisible));
  scene?.setCopperVisible(copperVisible);
});

element('#toggle-streamlines').addEventListener('click', () => {
  streamlinesVisible = !streamlinesVisible;
  const btn = element('#toggle-streamlines');
  btn.classList.toggle('is-active', streamlinesVisible);
  btn.setAttribute('aria-pressed', String(streamlinesVisible));
  scene?.setStreamlinesVisible(streamlinesVisible);
});

element('#toggle-sensors').addEventListener('click', () => {
  sensorsVisible = !sensorsVisible;
  const btn = element('#toggle-sensors');
  btn.classList.toggle('is-active', sensorsVisible);
  btn.setAttribute('aria-pressed', String(sensorsVisible));
  scene?.setSensors(result?.sensors, sensorsVisible);
});

element('#cutaway').addEventListener('click', () => {
  cutaway = !cutaway;
  const btn = element('#cutaway');
  btn.classList.toggle('is-active', cutaway);
  btn.setAttribute('aria-pressed', String(cutaway));
  if (cutaway && sliceAxis === 'none') {
    sliceAxis = 'xy';
    sliceOffset = 0;
    sliceAxisSelect.value = 'xy';
    sliceOffsetSlider.value = '0';
    sliceOffsetSlider.hidden = false;
  } else if (!cutaway && sliceAxis === 'xy' && Math.abs(sliceOffset) < 1e-4 && !manualSlice) {
    const isChamberField =
      mode === 'temperature' || mode === 'pressure' || mode === 'species' || mode === 'magnetic' || mode === 'flow';
    if (!isChamberField) {
      sliceAxis = 'none';
      sliceAxisSelect.value = 'none';
      sliceOffsetSlider.hidden = true;
    }
  }
  scene?.setCutaway(cutaway);
  scene?.setSlice(sliceAxis, sliceOffset);
});

const cameraPresetSelect = element<HTMLSelectElement>('#camera-preset');
cameraPresetSelect.addEventListener('change', () => {
  scene?.setCameraPreset(cameraPresetSelect.value as CameraPreset);
});

element('#reset-camera').addEventListener('click', () => {
  cameraPresetSelect.value = 'iso';
  scene?.reset();
});

element('#snapshot').addEventListener('click', () => {
  if (!scene) return;
  const a = document.createElement('a');
  a.href = scene.capture();
  a.download = `cvi-furnace-${mode}-${storedConfig.temperature}C.png`;
  a.click();
});

// Result Tabs & CSV / Report Export
document.querySelectorAll<HTMLButtonElement>('[data-result]').forEach(btn => {
  btn.addEventListener('click', () => {
    view = btn.dataset.result as typeof view;
    document.querySelectorAll('[data-result]').forEach(b => {
      const act = b === btn;
      b.classList.toggle('active', act);
      b.setAttribute('aria-selected', String(act));
    });
    renderResults();
  });
});

element('#export-csv').addEventListener('click', () => {
  if (!result) return;
  const lines = [
    'Time(h),MeanDensity(g/cm3),Uniformity(%),Gain(g),Porosity(%),SuppliedC(g),ConsumedC(g),PressureDrop(Pa),MeanThiele,FeltTemp(C),EMPower(kW)',
  ];
  for (const f of result.frames) {
    const fd = f.diagnostics;
    lines.push(
      [
        f.time,
        f.mean.toFixed(4),
        f.uniformity.toFixed(2),
        f.gain.toFixed(2),
        f.porosity.toFixed(2),
        f.suppliedCarbon.toFixed(2),
        f.consumedCarbon.toFixed(2),
        fd ? fd.pressureDropPa.toFixed(3) : '',
        fd ? fd.meanThiele.toFixed(3) : '',
        fd ? fd.feltMeanTempC.toFixed(1) : '',
        fd ? fd.emPowerKw.toFixed(3) : '',
      ].join(','),
    );
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-diagnostics-${storedConfig.gas}-${storedConfig.temperature}C.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
});

element('#export-vtu').addEventListener('click', () => {
  const hour = result?.frames[frameIndex]?.time;
  const blob = result && hour != null ? createVtu(result, hour) : undefined;
  if (!blob) return toast(t('main.vtuNeedField'));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-field-${hour}h.vtu`;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

element('#export-report').addEventListener('click', () => {
  if (!result) {
    toast(t('main.reportNeedSim'));
    return;
  }
  const html = generateEngineeringReportHtml(result, frameIndex, scene?.capture(), studies.meshFor(result));
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-report-${storedConfig.heatingMode}-${storedConfig.temperature}C.html`;
  a.click();
  URL.revokeObjectURL(a.href);
  toast(t('main.reportExported'));
});

element('#word-report').addEventListener('click', async () => {
  if (!result) return toast(t('main.wordNeedSim'));
  const html = generateEngineeringReportHtml(result, frameIndex, undefined, studies.meshFor(result));
  try {
    const { generateWordReport } = await import('./ui/report-word');
    const url = URL.createObjectURL(generateWordReport(html));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'cvi-engineering-report.docx';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch {
    toast(t('main.wordFail'));
  }
});

element('#print-report').addEventListener('click', () => {
  if (!result) return toast(t('main.pdfNeedSim'));
  const report = window.open('', '_blank');
  if (!report) return toast(t('main.pdfPopupBlocked'));
  report.opener = null;
  report.document.open();
  report.document.write(generateEngineeringReportHtml(result, frameIndex, scene?.capture(), studies.meshFor(result)));
  report.document.close();
  const print = () => { report.focus(); report.print(); };
  if (report.document.readyState === 'complete') print();
  else report.addEventListener('load', print, { once: true });
});

// Playback & Timeline
const playBtn = element<HTMLButtonElement>('#play');
function stopPlayback(): void {
  playing = false;
  window.clearInterval(playTimer);
  playBtn.innerHTML = icon('play');
  playBtn.setAttribute('aria-label', t('viewport.playAria'));
}
playBtn.addEventListener('click', () => {
  if (!result) {
    toast(t('main.playNeedSim'));
    return;
  }
  if (playing) {
    stopPlayback();
    return;
  }
  if (frameIndex >= 60) frameIndex = 0;
  playing = true;
  playBtn.innerHTML = icon('pause');
  playBtn.setAttribute('aria-label', t('viewport.pauseAria'));
  playTimer = window.setInterval(() => {
    frameIndex++;
    if (frameIndex > 60) {
      frameIndex = 60;
      stopPlayback();
      return;
    }
    updateFrame();
  }, 110);
});

element<HTMLInputElement>('#timeline').addEventListener('input', e => {
  if (playing) stopPlayback();
  frameIndex = Number((e.target as HTMLInputElement).value);
  updateFrame();
});

// Info Dialog
const dialog = element<HTMLDialogElement>('#info-dialog');
element('#model-info').addEventListener('click', () => dialog.showModal());
element('#model-info-footer').addEventListener('click', () => dialog.showModal());
element('#close-dialog').addEventListener('click', () => dialog.close());

// Keyboard Shortcuts (ignored inside inputs/selects/modals or when modifiers held)
const SHORTCUT_VIEWS: ViewMode[] = ['density', 'porosity', 'temperature', 'pressure', 'species', 'magnetic', 'flow'];
window.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    startSimulation();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey || dialog.open || jobsDialog.open) return;
  const tag = (e.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

  if (e.code === 'Space') {
    e.preventDefault();
    playBtn.click();
  } else if (e.key === 'r' || e.key === 'R') {
    element<HTMLButtonElement>('#reset-camera').click();
  } else if (e.key === 'c' || e.key === 'C') {
    element<HTMLButtonElement>('#cutaway').click();
  } else if (e.key >= '1' && e.key <= '7') {
    const targetMode = SHORTCUT_VIEWS[Number(e.key) - 1];
    document.querySelector<HTMLButtonElement>(`[data-view="${targetMode}"]`)?.click();
  }
});

// Initial Setup & First Calculation
const initialRecipe = PROCESS_RECIPES.find(r => JSON.stringify(r.config) === JSON.stringify(storedConfig));
const recipeSelect = document.querySelector<HTMLSelectElement>('#process-recipe');
if (recipeSelect) recipeSelect.value = initialRecipe?.id ?? '';

updateFieldAvailability(storedConfig);
syncSubbars();
syncArrangementEditor(storedConfig);
syncSensorEditor(storedConfig);
updateLabels(storedConfig);
updateBaselineCount();
syncPreviewGeometry(storedConfig);
syncSpatialVisuals?.();
updateLegend();

const jobsDialog = element<HTMLDialogElement>('#jobs-dialog');
let currentAuth: AuthStatus = { authRequired: false, googleConfigured: false, authenticated: false, user: null };
let latestHealth: BackendHealthStatus = { online: false };
let healthChecked = false;
let jobsPollTimer: number | undefined;

// Light-dismiss fallback for browsers without native dialog.closedBy (e.g. Safari)
if (!('closedBy' in HTMLDialogElement.prototype)) {
  const isOutside = (e: PointerEvent, dlg: HTMLDialogElement) => {
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dlg of [jobsDialog, dialog]) {
    let pressedOutside = false;
    dlg.addEventListener('pointerdown', (e) => { pressedOutside = isOutside(e, dlg); });
    dlg.addEventListener('pointerup', (e) => { if (pressedOutside && isOutside(e, dlg)) dlg.close(); });
  }
}

function renderAuthSlot(auth: AuthStatus): void {
  currentAuth = auth;
  const slot = document.querySelector<HTMLElement>('#auth-slot');
  if (!slot) return;
  if (!auth.googleConfigured && !auth.authenticated) {
    slot.innerHTML = '';
    return;
  }
  if (auth.authenticated && auth.user) {
    const initial = escapeHtml((auth.user.name || auth.user.email || 'U').slice(0, 1).toUpperCase());
    const avatar = auth.user.picture
      ? `<img class="auth-avatar" src="${escapeHtml(auth.user.picture)}" alt="" referrerpolicy="no-referrer" />`
      : `<span class="auth-avatar" aria-hidden="true">${initial}</span>`;
    slot.innerHTML = `<div class="auth-user-pill" title="${escapeHtml(auth.user.email)}">${avatar}<span class="auth-name">${escapeHtml(auth.user.name || auth.user.email)}</span><button id="auth-logout-btn" class="text-button" type="button">${escapeHtml(t('auth.logout'))}</button></div>`;
    slot.querySelector<HTMLButtonElement>('#auth-logout-btn')?.addEventListener('click', async () => {
      await logoutUser();
      renderAuthSlot(await fetchAuthStatus());
      updateRunLocationLabels();
      if (engineBadgeState.checked) updateEngineBadge(latestHealth.online, result?.engine ?? latestHealth.engine);
      toast(t('auth.loggedOutToast'));
    });
    return;
  }
  const googleSvg = '<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path fill="#4285F4" d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.4h6.5a5.6 5.6 0 0 1-2.4 3.6v3h3.9c2.3-2.1 3.5-5.2 3.5-8.7Z"/><path fill="#34A853" d="M12 24c3.2 0 6-1.1 8-3l-3.9-3c-1.1.7-2.5 1.2-4.1 1.2-3.2 0-5.8-2.1-6.8-5H1.2v3.1A12 12 0 0 0 12 24Z"/><path fill="#FBBC05" d="M5.2 14.2a7.2 7.2 0 0 1 0-4.4V6.7H1.2a12 12 0 0 0 0 10.6l4-3.1Z"/><path fill="#EA4335" d="M12 4.8c1.8 0 3.4.6 4.6 1.8l3.5-3.5C18 1.2 15.2 0 12 0 7.3 0 3.2 2.7 1.2 6.7l4 3.1c1-2.9 3.6-5 6.8-5Z"/></svg>';
  slot.innerHTML = `<a class="button auth-google-btn" href="/api/auth/google/login?lang=${encodeURIComponent(getLocale())}">${googleSvg}<span>${escapeHtml(t('auth.googleLogin'))}</span></a>`;
}

function updateJobsBadge(jobs: PersistedJobSummary[]): void {
  const badge = document.querySelector<HTMLElement>('#jobs-badge');
  if (!badge) return;
  const activeCount = jobs.filter(j => j.state === 'queued' || j.state === 'running' || j.state === 'cancelling').length;
  badge.textContent = String(activeCount);
  badge.hidden = activeCount === 0;
}

function formatJobTime(ts: number): string {
  try {
    return new Date(ts * 1000).toLocaleString(getLocale(), { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

function jobStateLabel(state: PersistedJobSummary['state']): string {
  return t(`jobs.state.${state}` as MessageKey);
}

async function refreshJobsList(): Promise<void> {
  const listEl = element('#jobs-list');
  const modeBadge = document.querySelector<HTMLElement>('#jobs-mode-badge');
  if (modeBadge) {
    const isCloud = latestHealth.queueMode === 'vercel-queue';
    modeBadge.textContent = isCloud ? t('jobs.modeCloud') : latestHealth.online ? t('jobs.modeLocal') : t('jobs.modeOffline');
    modeBadge.classList.toggle('online', isCloud || latestHealth.online);
  }
  if (!latestHealth.online) {
    listEl.innerHTML = `<p class="field-hint">${escapeHtml(t('jobs.offlineHint'))}</p>`;
    return;
  }
  if (currentAuth.authRequired && !currentAuth.authenticated) {
    listEl.innerHTML = `<p class="field-hint">${escapeHtml(t('jobs.authHint'))}</p>`;
    return;
  }
  try {
    const jobs = await listBackgroundJobs(30);
    updateJobsBadge(jobs);
    if (!jobs.length) {
      listEl.innerHTML = `<p class="field-hint">${escapeHtml(t('jobs.emptyHint'))}</p>`;
      return;
    }
    listEl.innerHTML = jobs.map(job => {
      const stateLabel = jobStateLabel(job.state);
      const progText = job.progress
        ? ` · ${job.progress.phase ?? t('jobs.stepProgress', { step: job.progress.step, total: job.progress.totalSteps })}`
        : '';
      const errHtml = job.error ? `<div class="form-error">${escapeHtml(job.error)}</div>` : '';
      const canLoad = job.state === 'complete' && job.kind === 'simulate' && job.hasResult;
      const isActive = job.state === 'queued' || job.state === 'running';
      const isCancelling = job.state === 'cancelling';
      return `<article class="job-card">
        <div class="job-card-head">
          <span class="job-card-title">${escapeHtml(job.title || job.kind)}</span>
          <span class="job-state-pill job-state-${escapeHtml(job.state)}">${escapeHtml(stateLabel)}</span>
        </div>
        <div class="job-card-meta">${escapeHtml(formatJobTime(job.updatedAt))}${escapeHtml(progText)} · #${escapeHtml(job.id.slice(0, 8))}</div>
        ${errHtml}
        <div class="job-card-actions">
          ${canLoad ? `<button type="button" class="button" data-load-job="${escapeHtml(job.id)}">${escapeHtml(t('jobs.loadResult'))}</button>` : ''}
          ${isActive && job.kind === 'simulate' ? `<button type="button" class="button" data-resume-job="${escapeHtml(job.id)}">${escapeHtml(t('jobs.resumeProgress'))}</button>` : ''}
          ${isActive ? `<button type="button" class="text-button" data-cancel-job="${escapeHtml(job.id)}">${escapeHtml(t('jobs.cancel'))}</button>` : ''}
          ${isCancelling ? `<button type="button" class="text-button" data-force-cancel-job="${escapeHtml(job.id)}">${escapeHtml(t('jobs.forceCancel'))}</button>` : ''}
        </div>
      </article>`;
    }).join('');
  } catch (err) {
    listEl.innerHTML = `<p class="form-error">${escapeHtml(err instanceof Error ? err.message : t('jobs.loadFailed'))}</p>`;
  }
}

function stopJobsPolling(): void {
  if (jobsPollTimer !== undefined) {
    window.clearInterval(jobsPollTimer);
    jobsPollTimer = undefined;
  }
}

element('#open-jobs').addEventListener('click', () => {
  jobsDialog.showModal();
  void refreshJobsList();
  stopJobsPolling();
  jobsPollTimer = window.setInterval(() => {
    if (!jobsDialog.open) { stopJobsPolling(); return; }
    void refreshJobsList();
  }, 4000);
});
element('#close-jobs-dialog').addEventListener('click', () => jobsDialog.close());
jobsDialog.addEventListener('close', () => stopJobsPolling());
element('#refresh-jobs').addEventListener('click', () => { void refreshJobsList(); });

element('#jobs-list').addEventListener('click', async (event) => {
  const target = (event.target as Element | null)?.closest<HTMLButtonElement>('button');
  if (!target) return;
  const loadId = target.dataset.loadJob;
  if (loadId) {
    target.disabled = true;
    try {
      const loaded = await fetchBackgroundJobResult(loadId);
      const sim = loaded.simulation;
      const runArr = loaded.arrangement ?? generateArrangement(sim.config);
      applyConfigState(sim.config, runArr, { resetViewOverrides: true });
      result = sim;
      resultArrangement = runArr;
      dirty = false;
      updateResultMeta();
      scene?.setSimulation(sim);
      syncSubbars();
      scene?.setSensors(sim.sensors, sensorsVisible);
      scene?.setStreamlinesVisible(streamlinesVisible);
      frameIndex = 60;
      updateFrame();
      if (!panelMedia.matches) togglePanel('results', true);
      setCalcStatus({ kind: 'loaded-cloud' }, false);
      jobsDialog.close();
      toast(t('jobs.loadedToast'));
    } catch (err) {
      toast(err instanceof Error ? err.message : t('jobs.loadErrToast'));
    } finally {
      target.disabled = false;
    }
    return;
  }
  const resumeId = target.dataset.resumeJob;
  if (resumeId) {
    jobsDialog.close();
    element<HTMLSelectElement>('#run-location').value = 'background';
    void startSimulation(resumeId);
    return;
  }
  const cancelId = target.dataset.cancelJob;
  if (cancelId) {
    target.disabled = true;
    try {
      await cancelBackgroundJob(cancelId);
      toast(t('jobs.cancelSentToast'));
      await refreshJobsList();
    } catch (err) {
      toast(err instanceof Error ? err.message : t('jobs.cancelErrToast'));
    } finally {
      target.disabled = false;
    }
    return;
  }
  const forceCancelId = target.dataset.forceCancelJob;
  if (forceCancelId) {
    target.disabled = true;
    try {
      await cancelBackgroundJob(forceCancelId, true);
      toast(t('jobs.forceCancelDoneToast'));
      await refreshJobsList();
    } catch (err) {
      toast(err instanceof Error ? err.message : t('jobs.cancelErrToast'));
    } finally {
      target.disabled = false;
    }
  }
});

function updateRunLocationLabels(): void {
  const connectedOption = document.querySelector<HTMLOptionElement>('#run-location option[value="connected"]');
  if (connectedOption) {
    connectedOption.textContent = latestHealth.online && isGuestAuthRequired()
      ? t('solver.runGuestLocal')
      : t('solver.runConnected');
  }
  const backgroundOption = document.querySelector<HTMLOptionElement>('#run-location option[value="background"]');
  if (!backgroundOption) return;
  backgroundOption.textContent = latestHealth.online && isGuestAuthRequired()
    ? t('solver.runCloudBackgroundAuth')
    : latestHealth.queueMode === 'vercel-queue'
      ? t('solver.runCloudBackground')
      : t('solver.runBackground');
}

function updateOpenFoamStatus(): void {
  const importMechanism = element<HTMLButtonElement>('#import-mechanism');
  importMechanism.title = healthChecked && !latestHealth.online ? t('main.importMechanismOffline') : '';
  const ofStatus = document.querySelector<HTMLElement>('#openfoam-status');
  if (!ofStatus) return;
  if (!healthChecked) {
    ofStatus.textContent = t('solver.openfoamChecking');
    return;
  }
  if (!latestHealth.online) {
    ofStatus.textContent = t('solver.openfoamOffline');
    return;
  }
  const ofInfo = latestHealth.openfoam;
  if (ofInfo?.mode === 'remote') {
    ofStatus.textContent = t('solver.openfoamRemote', { url: ofInfo.workerUrl || 'remote' });
  } else if (ofInfo?.mode === 'native') {
    ofStatus.textContent = t('solver.openfoamNative', { binary: ofInfo.binary || 'foamRun' });
  } else if (ofInfo?.mode === 'docker') {
    ofStatus.textContent = t('solver.openfoamDocker', { image: ofInfo.image || 'openfoam' });
  } else if (ofInfo?.mode === 'unavailable') {
    ofStatus.textContent = t('solver.openfoamUnavailable');
  } else {
    ofStatus.textContent = t('solver.openfoamUnknown');
  }
}

function refreshLocaleUi(): void {
  // 1. Update static DOM bindings, language toggle pill & parameterized buttons
  applyStaticLocale(document);
  const currentLoc = getLocale();
  document.querySelectorAll<HTMLElement>('[data-lang-opt]').forEach(span => {
    span.classList.toggle('is-current', span.dataset.langOpt === currentLoc);
  });
  const importStlBtn = document.querySelector<HTMLButtonElement>('#import-stl');
  if (importStlBtn) {
    const formats = importStlBtn.dataset.stlFormats || 'STL';
    importStlBtn.textContent = t('loading.importStl', { formats });
  }

  // 2. Refresh dynamic <select> option labels while preserving selected values
  const recipeSel = document.querySelector<HTMLSelectElement>('#process-recipe');
  if (recipeSel) {
    const prevRecipe = recipeSel.value;
    for (const r of PROCESS_RECIPES) {
      const opt = recipeSel.querySelector<HTMLOptionElement>(`option[value="${CSS.escape(r.id)}"]`);
      if (opt) {
        opt.textContent = r.name;
        opt.title = r.description;
      }
    }
    recipeSel.value = prevRecipe;
  }
  const microSel = document.querySelector<HTMLSelectElement>('#microstructure-model');
  if (microSel) {
    const val = parseMicrostructureModel(microSel.value);
    microSel.innerHTML = microstructureModelOptions(val);
    microSel.value = val;
  }
  const kineticsSel = document.querySelector<HTMLSelectElement>('#kinetics-model');
  if (kineticsSel) {
    const val = parseKineticsModel(kineticsSel.value);
    kineticsSel.innerHTML = kineticsModelOptions(val, { gas: storedConfig.gas });
    kineticsSel.value = val;
  }
  const wallSel = document.querySelector<HTMLSelectElement>('#wall-reaction-mode');
  if (wallSel) {
    const val = parseWallReactionMode(wallSel.value);
    wallSel.innerHTML = wallReactionModeOptions(val);
    wallSel.value = val;
  }
  const siteSel = document.querySelector<HTMLSelectElement>('select[name="hydrogenSiteSaturation"]');
  if (siteSel) {
    const val = parseSiteModel(siteSel.value);
    siteSel.innerHTML = siteModelOptions(val);
    siteSel.value = String(val);
  }
  const thermalSel = document.querySelector<HTMLSelectElement>('#thermal-boundary-mode');
  if (thermalSel) {
    const val = parseThermalBoundaryMode(thermalSel.value);
    thermalSel.innerHTML = thermalBoundaryModeOptions(val);
    thermalSel.value = val;
  }
  const substepSel = document.querySelector<HTMLSelectElement>('#substep-conservation-mode');
  if (substepSel) {
    const val = parseSubstepConservationMode(substepSel.value);
    substepSel.innerHTML = substepConservationModeOptions(val);
    substepSel.value = val;
  }
  const texModelSel = document.querySelector<HTMLSelectElement>('#texture-density-model');
  if (texModelSel) {
    const val = parseTextureDensityModel(texModelSel.value);
    texModelSel.innerHTML = textureDensityModelOptions(val);
    texModelSel.value = val;
  }
  const buoyancySel = document.querySelector<HTMLSelectElement>('#buoyancy-mode');
  if (buoyancySel) {
    const val = parseBuoyancyMode(buoyancySel.value);
    buoyancySel.innerHTML = buoyancyModeOptions(val);
    buoyancySel.value = val;
  }
  const axialSel = document.querySelector<HTMLSelectElement>('#axial-wall-profile-mode');
  if (axialSel) {
    const val = parseAxialWallProfileMode(axialSel.value);
    axialSel.innerHTML = axialWallProfileModeOptions(val);
    axialSel.value = val;
  }
  const overcoatSel = document.querySelector<HTMLSelectElement>('#overcoat-model');
  if (overcoatSel) {
    const val = parseOvercoatModel(overcoatSel.value);
    overcoatSel.innerHTML = overcoatModelOptions(val);
    overcoatSel.value = val;
  }
  const autoPlaceholder = t('solver.wallTempAutoPlaceholder');
  const wallInEl = document.querySelector<HTMLInputElement>('#wall-inlet-temp-c');
  if (wallInEl) wallInEl.placeholder = autoPlaceholder;
  const wallOutEl = document.querySelector<HTMLInputElement>('#wall-outlet-temp-c');
  if (wallOutEl) wallOutEl.placeholder = autoPlaceholder;
  updateRunLocationLabels();

  // 3. Refresh process schedule (preserving open <details>), config editors, labels & subbars
  const segHost = element('#process-segments');
  if (segHost.children.length > 0) {
    const openOps = [...segHost.querySelectorAll<HTMLDetailsElement>('.process-operations')].map(d => d.open);
    const liveSchedule = readSchedule(segHost).map((seg, i) => {
      const prev = storedConfig.schedule[i];
      return {
        ...seg,
        hours: Number.isFinite(seg.hours) ? seg.hours : (prev?.hours ?? 10),
        temperature: Number.isFinite(seg.temperature) ? seg.temperature : (prev?.temperature ?? storedConfig.temperature),
        pressure: Number.isFinite(seg.pressure) ? seg.pressure : (prev?.pressure ?? storedConfig.pressure),
        flow: Number.isFinite(seg.flow) ? seg.flow : (prev?.flow ?? 15),
      };
    });
    renderSchedule(segHost, { ...storedConfig, schedule: liveSchedule });
    segHost.querySelectorAll<HTMLDetailsElement>('.process-operations').forEach((d, idx) => {
      if (openOps[idx]) d.open = true;
    });
  }
  updateFieldAvailability(storedConfig);
  syncArrangementEditor(storedConfig);
  syncSensorEditor(storedConfig);
  updateLabels(storedConfig);
  syncSubbars();
  syncActivePortSlider?.(storedConfig);
  const subtitle = document.querySelector<HTMLElement>('#config-step-subtitle');
  if (subtitle) subtitle.textContent = configTabSubtitle(activeConfigTab);

  // 4. Refresh topbar/footer status & playback controls
  if (engineBadgeState.checked) updateEngineBadge(engineBadgeState.online, engineBadgeState.engineName);
  updateOpenFoamStatus();
  renderAuthSlot(currentAuth);
  updateRunLocationLabels();
  updateResultMeta();
  renderCalcStatus();
  playBtn.setAttribute('aria-label', playing ? t('viewport.pauseAria') : t('viewport.playAria'));

  // 5. Update 3D scene labels in place (zero geometry rebuild, zero camera reset) & legend
  scene?.refreshLocale();
  updateLegend();
  if (!gizmoDragStart) hideDragHud();

  // 6. Refresh diagnostics, active frame & results (preserving compare/studies state)
  updateDiagnosticsStrip();
  updateFrame();
  renderResults({ rebuildCompareFields: true, preserveStudiesInputs: true });
  if (latestHealth.online) {
    void studies.refreshLocaleCatalogs(view === 'studies' ? element('#results-content') : null);
  }
  if (jobsDialog.open) void refreshJobsList();
  if (activePlacementText) {
    const baseText = activePlacementText();
    element('#placement-instruction').textContent = activePlacementOutOfBounds
      ? t('spatial.placeOutOfBounds', { instruction: baseText })
      : baseText;
  }
}

element('#toggle-locale').addEventListener('click', () => {
  setLocale(getLocale() === 'en' ? 'zh-CN' : 'en', { persist: true, syncUrl: true });
});
onLocaleChange(() => refreshLocaleUi());

// Check OAuth error notice from redirect query
try {
  const url = new URL(window.location.href);
  const authErr = url.searchParams.get('auth_error');
  if (authErr) {
    toast(authErr);
    url.searchParams.delete('auth_error');
    window.history.replaceState({}, '', url.pathname + url.search + url.hash);
  }
} catch { /* ignore */ }

(async () => {
  const [health, auth] = await Promise.all([checkBackendHealth(), fetchAuthStatus()]);
  latestHealth = health;
  healthChecked = true;
  renderAuthSlot(auth);
  const backgroundOption = document.querySelector<HTMLOptionElement>('#run-location option[value="background"]');
  if (backgroundOption) {
    backgroundOption.disabled = !health.online;
  }
  updateRunLocationLabels();
  if (health.queueMode === 'vercel-queue' && auth.authenticated) {
    element<HTMLSelectElement>('#run-location').value = 'background';
  }
  if (health.online && (!auth.authRequired || auth.authenticated)) {
    void listBackgroundJobs(20).then(updateJobsBadge).catch(() => {});
  }
  const importMechanism = element<HTMLButtonElement>('#import-mechanism');
  importMechanism.disabled = !health.online;
  updateOpenFoamStatus();
  updateEngineBadge(health.online, health.engine);
  if (baselineConfig) {
    baselineGeneration++;
    const bgGen = baselineGeneration;
    const baselineRunner = isGuestAuthRequired()
      ? (getWorkerUnsupportedReason(baselineConfig) ? null : calculateLocalTrial(baselineConfig, baselineArrangement ?? undefined))
      : calculate(baselineConfig, baselineArrangement ?? undefined);
    baselineRunner
      ?.then(b => {
        if (bgGen === baselineGeneration) {
          baseline = b;
          updateBaselineCount();
          renderResults();
        }
      })
      .catch(() => {});
  }
  setCalcStatus({ kind: 'ready' });
  updateFrame();
  let savedJob: string | null = null;
  try { savedJob = localStorage.getItem(backgroundJobKey); } catch { /* Storage is optional. */ }
  if (health.online && savedJob && !activeSimAbort) {
    element<HTMLSelectElement>('#run-location').value = 'background';
    void startSimulation(savedJob);
  }
})();

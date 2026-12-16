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
  type SensorPoint,
  type Simulation,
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
  cancelBackgroundJob,
  checkBackendHealth,
  exportOpenFoamCase,
  fetchAuthStatus,
  fetchBackgroundJobResult,
  listBackgroundJobs,
  logoutUser,
  requestStudy,
  runCalibration,
  runLiteratureValidation,
  runSweep,
  type AuthStatus,
  type BackendHealthStatus,
  type PersistedJobSummary,
} from './simulation-client';
import { icon, element, escapeHtml } from './ui/dom';
import { renderApp } from './workbench';
import { generateEngineeringReportHtml } from './ui/report';
import { StudiesPanel } from './ui/studies';
import {
  carbonStatus,
  inletVelocityOnModeSwitch,
  isSpeciesConvergenceFailed,
  parseKineticsModel,
  parseMicrostructureModel,
  parseSiteModel,
  speciesConvergenceShortStatus,
  speciesRelaxationOnModeSwitch,
} from './ui/acceptance';
import { FurnaceCampaign } from './ui/furnace-campaign';
import { FieldProbe } from './ui/field-probe';
import { createVtu } from './field-data';
import { recordRun } from './ui/run-history';
import { readSchedule, renderSchedule } from './ui/process-editor';
import { compareFields, updateComparisonFields } from './ui/compare-fields';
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
  const coords = `坐标 (${readout.xMm.toFixed(0)}, ${readout.yMm.toFixed(0)}, ${readout.zMm.toFixed(0)}) mm`;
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
    () => toast('三维渲染上下文暂时丢失，正在等待 GPU 恢复...'),
    () => toast('三维 WebGL 上下文已恢复'),
  );
} catch {
  element('#viewport').innerHTML =
    '<div class="webgl-error"><strong>三维视图需要 WebGL 支持</strong><p>请开启浏览器硬件加速，或使用支持 WebGL 的浏览器。</p><p>参数配置、二维物理场曲线与参数扫描仍可使用。</p></div>';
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
    toast('浏览器未允许本地保存，可使用「保存」下载 JSON 备份');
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
  config.schedule = readSchedule(element('#process-segments'));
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
      if (!Number.isFinite(value)) throw new Error('请填写所有数值参数');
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
      throw new Error('速度控制模式 (velocity) 必须提供 (0, 50] m/s 范围内的入口速度 inletVelocityMs');
    }
    config.inletVelocityMs = Number(velValue.toPrecision(13));
  } else {
    config.inletVelocityMs = null;
    const flowInput = form.elements.namedItem('flow') as HTMLInputElement | null;
    const flowValue = flowInput ? flowInput.valueAsNumber : config.flow;
    if (flowValue == null || !Number.isFinite(flowValue)) {
      throw new Error('流量控制模式 (flow) 必须提供 0.1–100 SLM 的标准流量');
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

function setForm(config: Config): void {
  const form = element<HTMLFormElement>('#config-form');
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
    hint.textContent = isVelocity
      ? '给定入口速度模式（与标准总流量 SLM 互斥，仅支持 Python FVM 双向耦合且不含工艺时间表）；基准 SLM 仍按 273.15 K / 101.325 kPa 折算。'
      : '标准总流量 SLM（273.15 K / 101.325 kPa）；流量与入口速度互斥，不可同时强制指定。';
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
  const hasM3Kinetics = config.kineticsModel !== 'legacy';
  if (hasM3Kinetics) {
    const siteSel = form.elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
    if (siteSel && siteSel.value !== 'false') siteSel.value = 'false';
  }
  setFieldEnabled(form, 'hydrogenSiteSaturation', !hasM3Kinetics);
  const fiberHint = document.querySelector<HTMLElement>('#fiber-orientation-hint');
  if (fiberHint) {
    fiberHint.textContent = config.microstructureModel !== 'legacy'
      ? '当前 M3 微结构试算已激活：纤维取向张量在 Python FVM 中实时驱动方向性扩散/渗透张量（亦用于 OpenFOAM 导出）。'
      : '纤维取向张量在 OpenFOAM 导出中生效；在 Python FVM 中当微结构模型选择非 legacy（M3 试算）时驱动方向性扩散/渗透张量（legacy 模式下保持各向同性）。';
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
    const opening = ring ? `环口 R${number(ring)}`
      : side ? `${number(2 * halfY)}×${number(2 * halfZ)}` : `R${number(halfZ)}`;
    return `${port === 'inlet' ? '进' : '出'} (${number(x)}, ${number(y)}, ${number(z)}) · ${opening} mm`;
  });
  element('#port-placement-hint').textContent = ports.join(' · ');
  syncActivePortSlider?.(config);
}

const KIND_NAMES: Record<ArrangementObject['kind'], string> = {
  felt: '碳毡',
  tray: '支撑盘',
  post: '立柱',
  baffle: '均流板',
  'heater-tube': '加热棒',
  coil: '感应线圈',
  electrode: '电极板',
};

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
        `<option value="${escapeHtml(item.id)}">${idx + 1}. ${escapeHtml(item.label || KIND_NAMES[item.kind])}</option>`,
    )
    .join('');

  if (!objects.some(o => o.id === selectedObjectId)) {
    selectedObjectId = objects.find(o => o.role === 'porous')?.id ?? objects[0]?.id ?? '';
  }
  if (selectedObjectId) sel.value = selectedObjectId;

  const selected = objects.find(o => o.id === selectedObjectId);
  const label = element<HTMLInputElement>('#arrangement-label');
  label.value = selected?.label ?? '';
  label.placeholder = selected ? KIND_NAMES[selected.kind] : '';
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
  element('#arrangement-issues').textContent = [...new Set(issues.map(i => i.message))].join('；');
  scene?.setSelectedObject(selectedObjectId);
  syncSpatialVisuals?.();
}

function syncSensorEditor(config: Config): void {
  const points = sensorPositions(config);
  selectedSensorIndex = Math.max(0, Math.min(selectedSensorIndex, points.length - 1));
  const point = points[selectedSensorIndex];
  const custom = config.sensorLayout === 'points';
  const select = element<HTMLSelectElement>('#sensor-point');
  select.replaceChildren(...points.map((item, index) => new Option(item.label, String(index))));
  select.disabled = !points.length;
  select.value = String(selectedSensorIndex);
  element('#sensor-position').hidden = !point;
  const label = element<HTMLInputElement>('#sensor-label');
  label.value = point?.label ?? '';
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
  element('#sensor-placement-hint').textContent = `${points.length} 个测点`;
  syncSpatialVisuals?.();
}

function updateLabels(config: Config): void {
  element('#stl-status').textContent = config.feltMesh.length ? `已载入 ${config.feltMesh.length / 9} 个三角面` : '当前使用预设排布';
  element('#remove-stl').hidden = !config.feltMesh.length;
  element('#mechanism-status').textContent = config.mechanismYaml ? '正在使用导入的 Cantera 气相机理' : '当前使用内置气相机理';
  element('#remove-mechanism').hidden = !config.mechanismYaml;
  const layers = layerCount(config);
  const loadH = loadingHeight(config);
  const heatTag =
    config.heatingMode === 'resistance'
      ? '电阻加热'
      : config.heatingMode === 'induction'
        ? `感应 ${config.coilCurrent} A`
        : `E-CVI ${config.electrodeCurrent} A`;
  element('#furnace-dimensions').textContent = `Ø ${config.diameter} × ${config.height} mm · ${heatTag}`;
  element('#scene-loading').textContent = `${layers} 组 · ${LAYOUT_NAMES[config.layout]} (装填高度 ${loadH} mm)`;
  const feltVolumeCm3 = createCells(config).reduce((sum, cell) => sum + cell.volume, 0);
  const feltVolumeL = feltVolumeCm3 / 1000;
  const feltMassKg = (feltVolumeCm3 * config.initialDensity) / 1000;
  const carbonAtoms = config.gas === 'propane' ? 3 : config.gas === 'methane' ? 1 : 0;
  const supplyNote = (() => {
    if (config.inletControlMode === 'velocity' || config.flow == null) {
      return config.inletVelocityMs != null
        ? ` · 定速 ${config.inletVelocityMs} m/s（供碳按网格入口折算）`
        : '';
    }
    if (carbonAtoms <= 0 || config.fraction <= 0 || config.hours <= 0) return '';
    const suppliedCarbonKg = (config.flow * (config.fraction / 100) * 60 * config.hours / STP_MOLAR_VOLUME_L) * carbonAtoms * 12.011 / 1000;
    const poreCapacityKg = Math.max(0.01, feltVolumeCm3 * Math.max(0.05, 1 - config.initialDensity / config.fiberDensity) * config.pyrocarbonDensity / 1000);
    const supplyRatio = suppliedCarbonKg / poreCapacityKg;
    return supplyRatio < 0.25
      ? ` · 供碳 ${suppliedCarbonKg.toFixed(1)} kg（偏低，易仅局部增密）`
      : ` · 供碳 ${suppliedCarbonKg.toFixed(1)} kg`;
  })();
  element('#loading-summary').textContent = `装填高 ${loadH} mm (${((loadH / config.height) * 100).toFixed(0)}%) · 体积 ${feltVolumeL.toFixed(1)} L · 初重 ${feltMassKg.toFixed(2)} kg${supplyNote}`;

  const summaryStrip = document.querySelector<HTMLElement>('#config-summary-strip');
  if (summaryStrip) {
    const inletTag = config.inletControlMode === 'velocity' || config.flow == null
      ? `${config.inletVelocityMs ?? '—'} m/s`
      : `${config.flow} SLM`;
    summaryStrip.innerHTML = `<span>${escapeHtml(LAYOUT_NAMES[config.layout])} · ${layers}层</span><span>${config.temperature}°C · ${config.pressure}kPa</span><span>${escapeHtml(inletTag)} · ${config.hours}h</span>`;
  }

  element('#timeline-end').textContent = `${config.hours} h`;
  const porosity = 100 * (1 - config.initialDensity / config.fiberDensity);
  const customPhysics = config.feltMesh.length || config.mechanismYaml || config.radiationMode === 'surface'
    || config.couplingMode === 'two-scale' || config.poreDiameterLogStd > 0
    || config.hydrogenSiteSaturation || config.textureDensityCoupling
    || config.inletControlMode === 'velocity'
    || config.microstructureModel !== 'legacy' || config.kineticsModel !== 'legacy'
    || [config.diffusivityAxial, config.diffusivityRadial, config.permeabilityRadial, config.permeabilityAxial].some(factor => factor !== 1);
  const inWindow = config.schedule.length === 0 && !customPhysics && config.gas === 'methane' && config.heatingMode === 'resistance'
    && config.temperature >= 1070 && config.temperature <= 1100 && config.pressure >= 20 && config.pressure <= 30
    && porosity >= 88 && porosity <= 93 && config.hours <= 144;
  const litEl = document.querySelector<HTMLElement>('#literature-window');
  if (litEl) {
    litEl.hidden = inWindow;
    litEl.textContent = customPhysics ? '自定义几何/模型，结果仅供趋势参考' : '超出文献验证包络（仅趋势参考）';
  }
  updatePresetButtons(config);
  const hoursInput = element<HTMLInputElement>('input[name="hours"]');
  hoursInput.disabled = config.schedule.length > 0;
  if (hoursInput.disabled) hoursInput.value = String(config.hours);
  else manualHoldHours = config.hours;
  const addSegmentBtn = element<HTMLButtonElement>('#add-process-segment');
  addSegmentBtn.disabled = config.schedule.length >= 8 || config.inletControlMode === 'velocity';
  addSegmentBtn.title = config.inletControlMode === 'velocity' ? '给定入口速度模式暂不支持工艺时间表' : '';
}

function updateLegend(): void {
  const scale = element('#legend-scale');
  if (renderStyle === 'realistic') {
    element('#legend-title').textContent = '物理黑体辐射与致密表观';
    scale.style.background = 'linear-gradient(to right, #1f232b, #5a2210, #d85a12, #ffb452, #fff1c9)';
    element('#legend-min').textContent = '冷态';
    element('#legend-mid').textContent = '850°C';
    element('#legend-max').textContent = '白炽';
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
      const statusTag = flowFailed ? '流量平衡未达标' : '流量平衡达标';
      const speciesTag = speciesConv ? ` · ${speciesConvergenceShortStatus(speciesConv)}` : '';
      const base = `${statusTag} · ${audit ? carbonStatus(audit) : `质量残差 ${d.massImbalancePct.toFixed(2)}%`}${speciesTag} · Re ${d.reynolds.toFixed(1)}`;
      const ecviSuffix =
        storedConfig.heatingMode === 'ecvi' && d.emApplicable
          ? ` · U=${d.ecviVoltageV.toFixed(1)}V · R=${d.ecviResistanceOhm.toFixed(3)}Ω`
          : '';
      const qStatus = result?.validation?.quantitativeStatus;
      const validationTag = result?.validation?.literatureConfidence === 'trend-only'
        ? ' · 超出文献窗口，定量仅趋势'
        : qStatus === 'multi-factor-calibrated' ? ' · 多参数联合标定'
        : qStatus === 'single-factor-calibrated'
        ? ` · 标定系数 ${result!.validation!.kineticScale.toFixed(2)}×`
        : qStatus === 'manual-adjusted-unvalidated'
          ? ' · 手动调参，未验证'
          : result?.validation
            ? ' · 未标定，定量仅趋势'
            : '';
      const boundaryWarnings = d.boundaryAudit?.warnings ?? [];
      const boundaryTag = boundaryWarnings.length ? ` · 边界提示 ${boundaryWarnings.length} 项` : '';
      convEl.textContent = `${base}${ecviSuffix}${boundaryTag}${validationTag}`;
      const titleParts = [result?.validation?.accuracyStatement, ...boundaryWarnings].filter(Boolean);
      if (titleParts.length) convEl.title = titleParts.join('\n');
      convEl.classList.toggle('is-ok', !anyFailed);
      convEl.classList.toggle('is-warn', anyFailed);
    } else {
      convEl.textContent = result?.engine === 'worker-reduced'
        ? '离线精简核不输出收敛/传输诊断；连接 Python FVM 后端后显示完整量。'
        : '等待收敛诊断...';
      convEl.classList.remove('is-ok', 'is-warn');
    }
  }
}

function renderResults(): void {
  const host = element('#results-content');
  if (view === 'studies') {
    studies.render(host, result, resultArrangement);
    return;
  }
  if (view === 'sweep') {
    host.innerHTML = sweepPanel(sweepSnapshot?.result ?? null, sweepState);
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
      <strong>尚未运行仿真</strong>
      <button type="button" class="button primary-action" id="empty-run">${icon('play')}<span>运行默认工况</span></button>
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
    host.innerHTML = comparison(result, frameIndex, baseline);
    if (result.voxel && baseline?.voxel) {
      if (previous) host.append(previous);
      else host.insertAdjacentHTML('beforeend', compareFields);
      const panel = host.querySelector<HTMLDetailsElement>('.compare-fields')!;
      const update = () => {
        if (panel.open && result && baseline) updateComparisonFields(panel, baseline, result, result.frames[frameIndex]?.time ?? 0);
      };
      if (!previous) {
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
      toast('已将当前耦合求解工况设为对照基准 A');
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
        throw new Error(`第 ${idx + 1} 行格式应为：时间h,数值[,权重]`);
      }
      const [timeHours, value, weight] = parts;
      if (timeHours < 0 || timeHours > 500) throw new Error(`第 ${idx + 1} 行时间必须在 0–500 h 内`);
      if (value < 0) throw new Error(`第 ${idx + 1} 行实验数值不能为负`);
      if (weight != null && weight <= 0) throw new Error(`第 ${idx + 1} 行权重必须为正数`);
      return { timeHours, value, weight };
    });
  if (!rows.length) throw new Error('请至少输入一行论文/实验数据');
  if (rows.length > 12) throw new Error('一次最多输入 12 个标定点');
  if (!rows.some(r => r.timeHours > 0)) throw new Error('至少需要一个时间大于 0 的数据点');
  if (new Set(rows.map(r => r.timeHours)).size !== rows.length) throw new Error('标定点时间不能重复');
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
      const extensionNote = cfg.hours > current.hours ? `；保温已延长至 ${cfg.hours.toFixed(1)}h 以覆盖最晚实验点` : '';
      const gridNote = validationGrid !== current.gridResolution ? `；网格已升至 ${validationGrid} 以解析碳毡` : '';
      toast(usableFit
        ? `已应用标定系数 ${calibrationResult.kineticScale.toFixed(3)}×，正在执行正向验证${extensionNote}${gridNote}`
        : `拟合残差过大，系数仅按手动调参应用，不能作为定量标定${extensionNote}${gridNote}`);
      startSimulation();
    } catch (err) {
      toast(err instanceof Error ? err.message : '当前工况无效，无法应用标定系数');
    }
  });

  document.querySelector<HTMLButtonElement>('#run-literature-validation')?.addEventListener('click', async () => {
    if (calibrationState.literatureRunning) return;
    calibrationState.literatureRunning = true;
    calibrationState.literatureError = undefined;
    renderResults();
    try {
      literatureValidation = await runLiteratureValidation(true);
      toast(`文献交叉验证完成：共享系数 ${literatureValidation.kineticScale.toFixed(2)}×，平均误差 ${literatureValidation.meanAbsDensityGainRelativeErrorPct.toFixed(1)}%`);
    } catch (err) {
      calibrationState.literatureError = err instanceof Error ? err.message : '文献交叉验证失败';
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
      toast(`标定完成：kineticScale = ${calibrationResult.kineticScale.toFixed(3)}×`);
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        calibrationState.error = undefined;
      } else {
        calibrationState.error = err instanceof Error ? err.message : '标定请求失败';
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
    if (def) {
      sweepState.minValue = def.defMin;
      sweepState.maxValue = def.defMax;
      if (minInput) minInput.value = String(def.defMin);
      if (maxInput) maxInput.value = String(def.defMax);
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
      toast(`文献交叉验证完成：共享系数 ${literatureValidation.kineticScale.toFixed(2)}×，平均误差 ${literatureValidation.meanAbsDensityGainRelativeErrorPct.toFixed(1)}%`);
    } catch (err) {
      calibrationState.literatureError = err instanceof Error ? err.message : '文献交叉验证失败';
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
    sweepState.progressText = '正在初始化参数扫描...';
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
          sweepState.progressText = `已完成 ${p.completed}/${p.total} 点 · 值=${p.value}`;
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
      toast(`参数扫描完成：推荐 ${label} = ${sweepResult.points[sweepResult.recommendedIndex]?.value}`);
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        sweepState.error = undefined;
        toast('已中止参数扫描');
      } else {
        sweepState.error = err instanceof Error ? err.message : '参数扫描请求失败';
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
      toast(`已载入 ${label} = ${pt.value}，正在执行完整耦合求解`);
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
  pressure.title = pressure.disabled ? '压强云图需要 Python FVM 仿真结果' : '';
  if (pressure.disabled && mode === 'pressure') {
    mode = 'density';
    selectViewTab(mode);
    applyAutoSliceAndColormap();
  }
  element<HTMLInputElement>('#timeline').value = String(frameIndex);
  if (!result || result.frames.length === 0) {
    element('#current-time').textContent = '0.0';
    element('#playback-stage').textContent = 'h / 未运行';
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
    ? 'h / 参数待重算'
    : frameIndex === 60
      ? 'h / 终态'
      : `h / ${(frameIndex / 60 * 100).toFixed(0)}%`;

  element('#metric-density').textContent = frame.mean.toFixed(3);
  const deltaD = frame.mean - result.config.initialDensity;
  element('#density-change').textContent = `较初始 +${deltaD.toFixed(3)} g/cm³`;
  element('#metric-uniformity').textContent = frame.uniformity.toFixed(1);
  element('#metric-gain').textContent = frame.gain.toFixed(0);
  element('#mass-description').textContent = `初重 ${result.initialMass.toFixed(0)} g`;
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

function clearCurrentResultForConfigChange(): void {
  if (!result) return;
  result = null;
  resultArrangement = null;
  scene?.setSimulation(null);
  syncSubbars();
  needsSceneReset = true;
  frameIndex = 0;
  playing = false;
  element<HTMLButtonElement>('#play').innerHTML = icon('play');
  element('#result-meta').textContent = '未运行';
  if (!activeSimAbort) {
    const status = element('#calculation-status');
    status.textContent = '参数已更新 · 准备求解';
    status.classList.remove('pending');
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
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'kineticsModel') {
    if (ev.target.value !== 'legacy') {
      const siteSel = element<HTMLFormElement>('#config-form').elements.namedItem('hydrogenSiteSaturation') as HTMLSelectElement | null;
      if (siteSel) siteSel.value = 'false';
    }
  }
  if (ev?.target instanceof HTMLSelectElement && ev.target.name === 'hydrogenSiteSaturation') {
    if (ev.target.value !== 'false') {
      const kineticsSel = element<HTMLFormElement>('#config-form').elements.namedItem('kineticsModel') as HTMLSelectElement | null;
      if (kineticsSel) kineticsSel.value = 'legacy';
    }
  }
  if ((ev?.target instanceof HTMLInputElement || ev?.target instanceof HTMLSelectElement) && ['kineticScale', 'surfaceActivationScale',
    'hydrogenInhibitionScale', 'diffusivityAxial', 'poreDiameterLogStd', 'pyrocarbonDensity',
    'textureDensityCoupling', 'hydrogenSiteSaturation', 'microstructureModel', 'kineticsModel', 'fiberOrientation'].includes(ev.target.name)) {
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
    element('#calculation-status').textContent = '参数已修改';
    element('#calculation-status').classList.add('pending');
  } catch (err) {
    element('#form-error').textContent = err instanceof Error ? err.message : '参数无效';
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
    element('#form-error').textContent = err instanceof Error ? err.message : '参数校验失败';
    element('#form-error').hidden = false;
    return;
  }

  activeSimAbort?.abort();
  const controller = new AbortController();
  activeSimAbort = controller;

  const effectiveArrangement = effectiveArrangementFor(cfg);
  const background = Boolean(savedJob) || element<HTMLSelectElement>('#run-location').value === 'background';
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
  const statusEl = element('#calculation-status');
  statusEl.textContent = savedJob ? '正在续接后台作业…' : background ? '正在提交后台作业…' : '正在启动多物理场双向耦合求解...';
  statusEl.classList.add('pending');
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
      statusEl.textContent = prog.phase
        ? `${prog.phase} · ${prog.step}% · ${prog.timeHours.toFixed(1)} h · ρ=${prog.meanDensity.toFixed(3)}`
        : `耦合步 ${prog.step}/${prog.totalSteps} · ${prog.timeHours.toFixed(1)} h · ρ=${prog.meanDensity.toFixed(3)}`;
    };
    const job = background
      ? await calculateBackground(cfg, effectiveArrangement, controller.signal, onProgress, rememberJob, savedJob)
      : null;
    const sim = job?.simulation ?? await calculate(cfg, effectiveArrangement, onProgress, controller.signal);
    if (runId !== simRunCounter) return;

    const runArrangement = job ? (job.arrangement ?? generateArrangement(sim.config)) : effectiveArrangement;
    void recordRun(sim, runArrangement).catch(error => console.warn('无法记录运行摘要', error));
    if (formRevision !== revAtStart) {
      statusEl.textContent = '上一工况已完成并记入运行历史 · 当前工况待运行';
      return;
    }
    result = sim;
    resultArrangement = runArrangement;
    syncPreviewGeometry(sim.config, resultArrangement);
    if (savedJob && (Object.keys(DEFAULT) as (keyof Config)[]).some(key => JSON.stringify(sim.config[key]) !== JSON.stringify(cfg[key]))) {
      dirty = true;
    }
    if (!panelMedia.matches) togglePanel('results', true);
    updateEngineBadge(sim.engine === 'python-fvm-coupled', sim.engine);
    const engineTag =
      sim.solverModeUsed === '3d' ? '全 3D FVM' : sim.solverModeUsed === 'axisymmetric' ? '2D-RZ FVM' : 'Worker';
    const isHit = Boolean(sim.diagnostics?.cacheHit);
    const elapsedMs = sim.elapsedMs ?? 0;
    const elapsedLabel = elapsedMs >= 1000
      ? `${(elapsedMs / 1000).toFixed(1)} s`
      : elapsedMs >= 1 ? `${elapsedMs.toFixed(0)} ms` : '快速完成';
    const reductionIds = sim.solverReductions?.map(item => item.id) ?? [];
    const reductionLabel = reductionIds.length
      ? ` · 降阶省略 ${reductionIds.slice(0, 3).join(', ')}${reductionIds.length > 3 ? ` 等${reductionIds.length}件` : ''}`
      : '';
    const resultMeta = element('#result-meta');
    resultMeta.textContent = (isHit
      ? `${engineTag} · 缓存命中`
      : `${engineTag} · ${elapsedLabel}`) + reductionLabel;
    resultMeta.title = sim.solverWarnings?.join('\n') ?? '';
    scene?.setSimulation(sim);
    syncSubbars();
    scene?.setSensors(sim.sensors, sensorsVisible);
    scene?.setStreamlinesVisible(streamlinesVisible);

    frameIndex = 60;
    updateFrame();
    if (view === 'studies') renderResults();

    element('#progress-fill').style.width = '100%';
    statusEl.textContent =
      formRevision === revAtStart && !dirty
        ? isHit
          ? '耦合求解完成 (缓存命中)'
          : `耦合求解完成 (${elapsedLabel})`
        : '求解完成（表单有未运行改动）';
    statusEl.classList.toggle('pending', formRevision !== revAtStart || dirty);
    if (background) toast('后台仿真已完成，可以查看结果。');
    persist();
  } catch (err) {
    if (runId !== simRunCounter) return;
    if (err instanceof Error && err.name === 'AbortError') {
      element('#form-error').hidden = true;
      statusEl.textContent = '求解已中止';
      statusEl.classList.remove('pending');
    } else {
      if (err instanceof ApiError && err.status === 401) {
        element('#form-error').textContent = '请先点击右上角「Google 登录」后再提交云端仿真任务';
        element('#form-error').hidden = false;
        statusEl.textContent = '需要登录';
        toast('请先使用 Google 账号登录，登录后任务支持云端后台持久运行');
      } else {
        element('#form-error').textContent = err instanceof Error ? err.message : '耦合仿真执行失败';
        element('#form-error').hidden = false;
        statusEl.textContent = '求解中断';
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

function updateEngineBadge(online: boolean, engineName?: string): void {
  const badge = element('#engine-badge');
  badge.textContent = online ? 'Python FVM 在线' : engineName === 'worker-reduced' ? '离线 Worker 核' : '离线模式';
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
      toast('请输入在允许范围内的构件数值');
      return;
    }
    applyArrangementEdit(moveArrangementObject(arrangement, selectedObjectId, { [field]: val }));
  });
});
element('#arrangement-reset').addEventListener('click', () => {
  applyArrangementEdit(generateArrangement(storedConfig));
  toast('已按当前预设重建内部碳毡与工装排布');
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
    toast('炉膛高度不足，无法在选中构件上方或下方放入副本');
    return;
  }
  const id = nextArrangementId(item.kind);
  selectedObjectId = id;
  const label = `${(item.label || KIND_NAMES[item.kind]).slice(0, 36)} 副本`;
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
  while (points.some(point => point.label === `测点 ${number}`)) number++;
  const source = points[selectedSensorIndex] ?? { x: 0, y: 0, z: 0 };
  const y = source.y > 0 ? source.y - storedConfig.height * 0.08 : source.y + storedConfig.height * 0.08;
  applySensorEdit([...points, { ...source, label: `测点 ${number}`, y }], points.length);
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
const CONFIG_TAB_SUBTITLES: Record<ConfigTab, string> = {
  process: '1/4 · 配方、炉温与气氛工艺',
  loading: '2/4 · 炉体尺寸、碳毡装填与微结构',
  spatial: '3/4 · 炉内构件、进出口与测点布置',
  solver: '4/4 · 求解引擎、网格与高级物理',
};

function showConfigTab(tab: ConfigTab, focusTab = false, resetScroll = true): void {
  activeConfigTab = tab;
  document.querySelectorAll<HTMLButtonElement>('[data-config-tab]').forEach(button => {
    const selected = button.dataset.configTab === tab;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (selected && focusTab) button.focus();
  });
  const subtitle = document.querySelector<HTMLElement>('#config-step-subtitle');
  if (subtitle) subtitle.textContent = CONFIG_TAB_SUBTITLES[tab];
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
  valEl.textContent = current > 0 ? `${current.toFixed(0)} mm` : '自动';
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
  if (valEl) valEl.textContent = value > 0 ? `${value.toFixed(0)} mm` : '自动';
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
  const label = target.kind === 'inlet'
    ? '进气口'
    : target.kind === 'outlet'
      ? '出气口'
      : target.kind === 'sensor'
        ? target.id
        : (arrangement.find(item => item.id === target.id)?.label || KIND_NAMES[arrangement.find(item => item.id === target.id)?.kind ?? 'felt']);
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
    let instruction: string;
    if (target === 'object' || target === 'sensor') {
      const object = target === 'object'
        ? effectiveArrangementFor(storedConfig).find(item => item.id === selectedObjectId) : undefined;
      const item = target === 'object' ? object : storedConfig.sensorPoints[selectedSensorIndex];
      if (!item) return;
      const axis = element<HTMLSelectElement>(`#${target}-placement-plane`).value as keyof SpatialPoint;
      surface = { axis, mm: item[axis] };
      camera = axis === 'y' ? 'top' : axis === 'z' ? 'front' : 'side';
      instruction = `在炉膛内点选新位置 · 保持 ${axis.toUpperCase()} = ${Number(item[axis].toFixed(2))} mm`;
      apply = object
        ? point => {
          const fitted = fitArrangementPosition(object, point, axis, storedConfig);
          // A fitted click below the viewport's coordinate resolution does not change the case.
          if (Math.hypot(fitted.x - object.x, fitted.y - object.y, fitted.z - object.z) < 0.005) {
            toast('构件已在最接近选点的可用位置');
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
        instruction = `点选${inlet ? '左侧进气口' : '右侧出气口'}的新位置`;
      } else {
        const bottom = (storedConfig.route === 'bottom') === inlet;
        surface = { axis: 'y', mm: storedConfig.height / 2 * (bottom ? -1 : 1) };
        camera = 'top';
        instruction = `点选${bottom ? '底面' : '顶面'}上的${inlet ? '进气口' : '出气口'}位置`;
      }
      apply = point => setPortPosition(target, point);
    }
    placementReturn = button;
    element('#placement-instruction').textContent = instruction;
    element('#placement-banner').hidden = false;
    if (panelMedia.matches) togglePanel('settings', false);
    element<HTMLSelectElement>('#camera-preset').value = camera;
    scene.setCameraPreset(camera, 'wall' in surface ? surface.wall : 1);
    scene.setPlacement(surface, point => {
      if (!point) {
        element('#placement-instruction').textContent = `${instruction} · 请选择炉体范围内的位置`;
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
  status.textContent = '正在验证 Cantera 气相机理…';
  try {
    if (file.size > 65536) throw new Error('Cantera YAML 文件最大为 64 KB。');
    const yaml = await file.text();
    const { gas, carrier } = readConfig();
    const solved = await requestStudy<{ reactionCount: number }>('/api/mechanism/check', { gas, carrier, yaml });
    const config = readConfig();
    if (config.gas !== gas || config.carrier !== carrier) throw new Error('进料或载气已变更，请重新导入以验证兼容性。');
    applyConfigState(validateConfig({ ...config, mechanismYaml: yaml }), arrangement);
    status.textContent = `已载入 ${solved.reactionCount} 条气相反应`;
  } catch (error) {
    status.textContent = previous;
    toast((error as Error).message || '无法验证气相机理。');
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
  element('#stl-status').textContent = '正在读取预制体…';
  try {
    const up = element<HTMLSelectElement>('#stl-up').value;
    const step = /\.(step|stp)$/i.test(file.name);
    let feltMesh: number[];
    if (import.meta.env.MODE !== 'offline' && step) {
      const { readCenteredStep } = await import('./ui/step-import');
      feltMesh = await readCenteredStep(file, up);
    } else {
      if (step) throw new Error('请在在线工作台导入 STEP。');
      const { readCenteredStl } = await import('./ui/stl-import');
      feltMesh = await readCenteredStl(file, Number(element<HTMLSelectElement>('#stl-unit').value), up);
    }
    const cfg = readConfig();
    applyConfigState(validateConfig({ ...cfg, feltMesh, solverMode: '3d' }), arrangement);
  } catch (error) {
    element('#stl-status').textContent = previousStatus;
    toast((error as Error).message || '无法读取预制体几何。');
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
      return toast('给定入口速度模式暂不支持多段工艺时间表，请先切换为标准流量模式。');
    }
    const previous = config.schedule.at(-1);
    const hours = config.schedule.length ? Math.min(10, 500 - config.hours) : config.hours || 10;
    if (hours < 0.01) return toast('工艺时间表总时长已达到 500 h。');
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
    input.min = convert(low);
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
  toast(`已载入配方：${recipe.name}；点击「运行耦合仿真」开始计算`);
});

element('#defaults').addEventListener('click', () => {
  applyConfigState({ ...DEFAULT }, undefined, {
    resetViewOverrides: true,
    recipeId: 'standard-ch4',
  });
  toast('已恢复默认标准甲烷 CVI 工况；点击「运行耦合仿真」开始计算');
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
    toast('已导出 OpenFOAM + Cantera 生产算例包 (.tar.gz)');
  } catch (err) {
    toast((err as Error).message || '导出 OpenFOAM 算例包失败（请确认已连接 Python 后端）');
  }
});

studies.production.setApplyConfigHandler(cfg => {
  try {
    applyConfigState(validateConfig(cfg), undefined, { resetViewOverrides: false });
    toast('已应用 Pareto 优化推荐配方；点击「运行耦合仿真」验证结果');
  } catch (err) {
    toast((err as Error).message);
  }
});

element('#export-config').addEventListener('click', () => {
  flushPendingFormChange();
  if (!element('#form-error').hidden) {
    toast('请先修正工况参数，再保存 JSON');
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
    if (parsed.arrangement != null && !customArr) throw new Error('炉内构件数据无效');
    applyConfigState(cfg, customArr, { resetViewOverrides: true, manualHoldHours: restoredHoldHours(parsed.manualHoldHours, cfg) });
    toast('已导入外部工况配置；点击「运行耦合仿真」开始计算');
  } catch (error) {
    toast(`导入失败 · ${(error as Error).message}`);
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
    b.title = b.disabled ? '此组分或诊断需要 Python FVM 仿真结果' : '';
    b.classList.toggle('active', b.dataset.species === speciesView);
  });
  document.querySelectorAll<HTMLButtonElement>('[data-em]').forEach(b => {
    b.disabled = !available[b.dataset.em as EmView];
    b.title = b.disabled ? '此电磁量需要 Python FVM 仿真结果' : '';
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
      return toast('沉积速率云图需要先完成 Python FVM 仿真。');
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
    return toast('此叠加层需要先完成带场数据的耦合仿真。');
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
  if (!blob) return toast('完成带三维场数据的仿真后可导出 VTU。');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-field-${hour}h.vtu`;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

element('#export-report').addEventListener('click', () => {
  if (!result) {
    toast('请先完成仿真求解再导出工程报告');
    return;
  }
  const html = generateEngineeringReportHtml(result, frameIndex, scene?.capture(), studies.meshFor(result));
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cvi-report-${storedConfig.heatingMode}-${storedConfig.temperature}C.html`;
  a.click();
  URL.revokeObjectURL(a.href);
  toast('已导出独立工程仿真报告 (HTML)');
});

element('#word-report').addEventListener('click', async () => {
  if (!result) return toast('请先完成仿真求解。');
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
    toast('无法生成 Word 工程报告。');
  }
});

element('#print-report').addEventListener('click', () => {
  if (!result) return toast('请先完成仿真求解。');
  const report = window.open('', '_blank');
  if (!report) return toast('请允许弹出窗口后重试 PDF 导出。');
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
  playBtn.setAttribute('aria-label', '播放时间演化');
}
playBtn.addEventListener('click', () => {
  if (!result) {
    toast('请先运行耦合仿真，再播放时间演化');
    return;
  }
  if (playing) {
    stopPlayback();
    return;
  }
  if (frameIndex >= 60) frameIndex = 0;
  playing = true;
  playBtn.innerHTML = icon('pause');
  playBtn.setAttribute('aria-label', '暂停演化播放');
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
    slot.innerHTML = `<div class="auth-user-pill" title="${escapeHtml(auth.user.email)}">${avatar}<span class="auth-name">${escapeHtml(auth.user.name || auth.user.email)}</span><button id="auth-logout-btn" class="text-button" type="button">退出</button></div>`;
    slot.querySelector<HTMLButtonElement>('#auth-logout-btn')?.addEventListener('click', async () => {
      await logoutUser();
      renderAuthSlot(await fetchAuthStatus());
      toast('已退出登录');
    });
    return;
  }
  const googleSvg = '<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path fill="#4285F4" d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.4h6.5a5.6 5.6 0 0 1-2.4 3.6v3h3.9c2.3-2.1 3.5-5.2 3.5-8.7Z"/><path fill="#34A853" d="M12 24c3.2 0 6-1.1 8-3l-3.9-3c-1.1.7-2.5 1.2-4.1 1.2-3.2 0-5.8-2.1-6.8-5H1.2v3.1A12 12 0 0 0 12 24Z"/><path fill="#FBBC05" d="M5.2 14.2a7.2 7.2 0 0 1 0-4.4V6.7H1.2a12 12 0 0 0 0 10.6l4-3.1Z"/><path fill="#EA4335" d="M12 4.8c1.8 0 3.4.6 4.6 1.8l3.5-3.5C18 1.2 15.2 0 12 0 7.3 0 3.2 2.7 1.2 6.7l4 3.1c1-2.9 3.6-5 6.8-5Z"/></svg>';
  slot.innerHTML = `<a class="button auth-google-btn" href="/api/auth/google/login">${googleSvg}<span>Google 登录</span></a>`;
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
    return new Date(ts * 1000).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

const JOB_STATE_LABELS: Record<PersistedJobSummary['state'], string> = {
  queued: '排队中',
  running: '计算中',
  cancelling: '中止中',
  cancelled: '已中止',
  failed: '失败',
  complete: '已完成',
};

async function refreshJobsList(): Promise<void> {
  const listEl = element('#jobs-list');
  const modeBadge = document.querySelector<HTMLElement>('#jobs-mode-badge');
  if (modeBadge) {
    const isCloud = latestHealth.queueMode === 'vercel-queue';
    modeBadge.textContent = isCloud ? '云端持久化 · Neon + Blob + Queue' : latestHealth.online ? '单机后台作业' : '后端离线';
    modeBadge.classList.toggle('online', isCloud || latestHealth.online);
  }
  if (!latestHealth.online) {
    listEl.innerHTML = '<p class="field-hint">当前未连接在线后端，后台任务列表不可用。</p>';
    return;
  }
  if (currentAuth.authRequired && !currentAuth.authenticated) {
    listEl.innerHTML = '<p class="field-hint">请先使用右上角「Google 登录」查看并管理您的云端后台任务。</p>';
    return;
  }
  try {
    const jobs = await listBackgroundJobs(30);
    updateJobsBadge(jobs);
    if (!jobs.length) {
      listEl.innerHTML = '<p class="field-hint">暂无后台仿真任务。在“求解”步骤选择「后台作业」后点击运行，即可离线持续计算。</p>';
      return;
    }
    listEl.innerHTML = jobs.map(job => {
      const stateLabel = JOB_STATE_LABELS[job.state] ?? job.state;
      const progText = job.progress
        ? ` · ${job.progress.phase ?? `步 ${job.progress.step}/${job.progress.totalSteps}`}`
        : '';
      const errHtml = job.error ? `<div class="form-error">${escapeHtml(job.error)}</div>` : '';
      const canLoad = job.state === 'complete' && job.kind === 'simulate' && job.hasResult;
      const isActive = job.state === 'queued' || job.state === 'running';
      return `<article class="job-card">
        <div class="job-card-head">
          <span class="job-card-title">${escapeHtml(job.title || job.kind)}</span>
          <span class="job-state-pill job-state-${escapeHtml(job.state)}">${escapeHtml(stateLabel)}</span>
        </div>
        <div class="job-card-meta">${escapeHtml(formatJobTime(job.updatedAt))}${escapeHtml(progText)} · #${escapeHtml(job.id.slice(0, 8))}</div>
        ${errHtml}
        <div class="job-card-actions">
          ${canLoad ? `<button type="button" class="button" data-load-job="${escapeHtml(job.id)}">载入结果</button>` : ''}
          ${isActive && job.kind === 'simulate' ? `<button type="button" class="button" data-resume-job="${escapeHtml(job.id)}">续接进度</button>` : ''}
          ${isActive ? `<button type="button" class="text-button" data-cancel-job="${escapeHtml(job.id)}">中止</button>` : ''}
        </div>
      </article>`;
    }).join('');
  } catch (err) {
    listEl.innerHTML = `<p class="form-error">${escapeHtml(err instanceof Error ? err.message : '加载任务列表失败')}</p>`;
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
      scene?.setSimulation(sim);
      syncSubbars();
      scene?.setSensors(sim.sensors, sensorsVisible);
      scene?.setStreamlinesVisible(streamlinesVisible);
      frameIndex = 60;
      updateFrame();
      if (!panelMedia.matches) togglePanel('results', true);
      element('#calculation-status').textContent = '已载入云端后台仿真结果';
      jobsDialog.close();
      toast('已载入云端任务结果');
    } catch (err) {
      toast(err instanceof Error ? err.message : '载入结果失败');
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
      toast('已发送任务中止请求');
      await refreshJobsList();
    } catch (err) {
      toast(err instanceof Error ? err.message : '中止任务失败');
    } finally {
      target.disabled = false;
    }
  }
});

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
  renderAuthSlot(auth);
  const backgroundOption = document.querySelector<HTMLOptionElement>('#run-location option[value="background"]');
  if (backgroundOption) {
    backgroundOption.disabled = !health.online;
    if (health.queueMode === 'vercel-queue') {
      backgroundOption.textContent = '云端后台作业 (关页续算)';
    }
  }
  if (health.queueMode === 'vercel-queue' && auth.authenticated) {
    element<HTMLSelectElement>('#run-location').value = 'background';
  }
  if (health.online && (!auth.authRequired || auth.authenticated)) {
    void listBackgroundJobs(20).then(updateJobsBadge).catch(() => {});
  }
  const importMechanism = element<HTMLButtonElement>('#import-mechanism');
  importMechanism.disabled = !health.online;
  if (!health.online) importMechanism.title = '导入机理需要连接 Python FVM 后端';
  const ofStatus = document.querySelector<HTMLElement>('#openfoam-status');
  if (ofStatus) {
    ofStatus.textContent = !health.online
      ? '离线模式：连接后端后可启用 OpenFOAM 生产核或导出算例包'
      : health.openfoam?.message ?? 'OpenFOAM 状态未知';
  }
  updateEngineBadge(health.online, health.engine);
  if (baselineConfig) {
    baselineGeneration++;
    const bgGen = baselineGeneration;
    calculate(baselineConfig, baselineArrangement ?? undefined)
      .then(b => {
        if (bgGen === baselineGeneration) {
          baseline = b;
          updateBaselineCount();
          renderResults();
        }
      })
      .catch(() => {});
  }
  element('#calculation-status').textContent = '就绪';
  updateFrame();
  let savedJob: string | null = null;
  try { savedJob = localStorage.getItem(backgroundJobKey); } catch { /* Storage is optional. */ }
  if (health.online && savedJob && !activeSimAbort) {
    element<HTMLSelectElement>('#run-location').value = 'background';
    void startSimulation(savedJob);
  }
})();

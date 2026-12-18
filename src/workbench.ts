import {
  LAYOUT_NAMES,
  PROCESS_RECIPES,
  pressureBoundsForKinetics,
  temperatureBoundsForKinetics,
  type Config,
  type Layout,
} from './model';
import { element, escapeHtml, icon } from './ui/dom';
import {
  axialWallProfileModeOptions,
  buoyancyModeOptions,
  formatAxialWallProfilePts,
  kineticsModelOptions,
  microstructureModelOptions,
  overcoatModelOptions,
  siteModelOptions,
  substepConservationModeOptions,
  textureDensityModelOptions,
  thermalBoundaryModeOptions,
  wallReactionModeOptions,
} from './ui/acceptance';
import { getLocale, t, type MessageKey } from './i18n.ts';

function numeric(
  config: Config,
  labelKey: MessageKey,
  name: keyof Config,
  unit: string,
  min: number,
  max: number,
  step: number | 'any' = 1,
  titleKey?: MessageKey,
  unitKey?: MessageKey,
): string {
  const raw = config[name];
  const valueAttr = raw == null ? '' : String(raw);
  const titleAttr = titleKey ? ` data-i18n-title="${titleKey}" title="${escapeHtml(t(titleKey))}"` : '';
  const unitHtml = unitKey
    ? `<small data-i18n="${unitKey}">${escapeHtml(t(unitKey))}</small>`
    : `<small>${escapeHtml(unit)}</small>`;
  return `<label class="field"${titleAttr}><span><span data-i18n="${labelKey}">${escapeHtml(t(labelKey))}</span>${unitHtml}</span><input name="${name}" type="number" min="${min}" max="${max}" step="${step}" value="${valueAttr}" required /></label>`;
}

function select(config: Config, labelKey: MessageKey, name: keyof Config, options: [string, MessageKey][], id = ''): string {
  return `<label class="field"><span data-i18n="${labelKey}">${escapeHtml(t(labelKey))}</span><select${id ? ` id="${id}"` : ''} name="${name}">${options
    .map(([value, textKey]) => `<option value="${value}" data-i18n="${textKey}" ${config[name] === value ? 'selected' : ''}>${escapeHtml(t(textKey))}</option>`)
    .join('')}</select></label>`;
}

function advancedBlock(
  titleKey: MessageKey,
  body: string,
  hint?: MessageKey | { raw: string },
  id = '',
  open = false,
): string {
  const hintHtml = !hint
    ? ''
    : typeof hint === 'string'
      ? `<small data-i18n="${hint}">${escapeHtml(t(hint))}</small>`
      : `<small>${escapeHtml(hint.raw)}</small>`;
  return `<details class="advanced-block"${id ? ` id="${id}"` : ''}${open ? ' open' : ''}>
    <summary><span data-i18n="${titleKey}">${escapeHtml(t(titleKey))}</span>${hintHtml}</summary>
    <div class="advanced-body">${body}</div>
  </details>`;
}

const layoutDrawings: Record<Layout, string> = {
  stack: 'stacked',
  channel: 'channeled',
  single: 'single',
  annular: 'annular',
  rack: 'rack',
  staggered: 'staggered',
  tube: 'tube',
};

function loadingControls(config: Config): string {
  const choices = Object.entries(LAYOUT_NAMES)
    .map(([layout, name]) => {
      const drawing = layoutDrawings[layout as Layout];
      const marks =
        layout === 'stack' || layout === 'channel' || layout === 'staggered' ? '<i></i><i></i><i></i>' : '<i></i>';
      return `<button type="button" data-layout="${layout}" class="${
        config.layout === layout ? 'active' : ''
      }"><span class="layout-drawing ${drawing}" aria-hidden="true">${marks}</span><span class="layout-name" data-i18n="layout.${layout}">${escapeHtml(name)}</span></button>`;
    })
    .join('');

  const furnace = `<div class="subsection-title" data-i18n="loading.furnaceSection">${escapeHtml(t('loading.furnaceSection'))}</div>
    <div class="segmented furnace-presets" role="group" data-i18n-aria="loading.furnacePresetsAria" aria-label="${escapeHtml(t('loading.furnacePresetsAria'))}">
      <button type="button" data-size="400,600" data-i18n="loading.sizeSmall">${escapeHtml(t('loading.sizeSmall'))}</button>
      <button type="button" class="active" data-size="600,900" data-i18n="loading.sizeMedium">${escapeHtml(t('loading.sizeMedium'))}</button>
      <button type="button" data-size="900,1400" data-i18n="loading.sizeLarge">${escapeHtml(t('loading.sizeLarge'))}</button>
    </div>
    <div class="field-grid">
      ${numeric(config, 'loading.diameter', 'diameter', 'mm', 200, 1400)}
      ${numeric(config, 'loading.height', 'height', 'mm', 300, 2000)}
    </div>`;

  const basic = `<div class="subsection-title" data-i18n="loading.layoutSection">${escapeHtml(t('loading.layoutSection'))}</div>
    <div class="layout-options" role="group" data-i18n-aria="loading.layoutAria" aria-label="${escapeHtml(t('loading.layoutAria'))}">${choices}</div>
    <input type="hidden" name="layout" value="${config.layout}"/>
    <div class="field-grid">
      ${numeric(config, 'loading.layers', 'layers', '', 1, 12, 1, undefined, 'loading.unitLayers')}
      ${numeric(config, 'loading.gap', 'gap', 'mm', 5, 100)}
      ${numeric(config, 'loading.thickness', 'thickness', 'mm', 10, 80)}
      ${numeric(config, 'loading.loadingDiameter', 'loadingDiameter', '%', 55, 92)}
      ${numeric(config, 'loading.tubeHeight', 'tubeHeight', 'mm', 100, 1600)}
      ${numeric(config, 'loading.bore', 'bore', '%', 10, 60)}
      ${numeric(config, 'loading.rings', 'rings', '', 2, 5, 1, undefined, 'loading.unitRings')}
      ${numeric(config, 'loading.channels', 'channels', '%', 5, 40)}
      ${numeric(config, 'loading.rows', 'rows', '', 2, 4, 1, undefined, 'loading.unitRows')}
      ${numeric(config, 'loading.columns', 'columns', '', 2, 4, 1, undefined, 'loading.unitCols')}
      ${numeric(config, 'loading.stagger', 'stagger', '%', 0, 50)}
    </div>
    <p class="field-hint loading-summary" id="loading-summary"></p>`;

  const material = `<div class="field-grid">
    ${numeric(config, 'loading.initialDensity', 'initialDensity', 'g/cm³', 0.1, 0.6, 0.01)}
    ${numeric(config, 'loading.fiberDensity', 'fiberDensity', 'g/cm³', 1.5, 2.3, 0.01)}
    ${numeric(config, 'loading.pyrocarbonDensity', 'pyrocarbonDensity', 'g/cm³', 1.4, 2.25, 0.01)}
    ${numeric(config, 'loading.fiberRadius', 'fiberRadiusUm', 'μm', 2, 15, 0.1)}
    ${numeric(config, 'loading.poreStd', 'poreDiameterLogStd', 'ln', 0, 1.5, 'any')}
    ${numeric(config, 'loading.permRadial', 'permeabilityRadial', '', 0.05, 10, 'any', undefined, 'loading.unitMult')}
    ${numeric(config, 'loading.permAxial', 'permeabilityAxial', '', 0.05, 10, 'any', undefined, 'loading.unitMult')}
    ${numeric(config, 'loading.diffRadial', 'diffusivityRadial', '', 0.05, 3, 'any', undefined, 'loading.unitMult')}
    ${numeric(config, 'loading.diffAxial', 'diffusivityAxial', '', 0.05, 3, 'any', undefined, 'loading.unitMult')}
  </div>`;

  return `${furnace}${basic}${advancedBlock('loading.microBlock', material, 'loading.microBlockHint')}${advancedBlock('loading.stlBlock', stlControls(), { raw: 'STL / STEP' })}`;
}

function arrangementControls(): string {
  const detailsBody = `<label class="field"><span data-i18n="spatial.label">${escapeHtml(t('spatial.label'))}</span><input id="arrangement-label" maxlength="40" /></label>
    <div class="field-grid arrangement-fields">
      <label class="field"><span><span data-i18n="spatial.posX">${escapeHtml(t('spatial.posX'))}</span><small>mm</small></span><input data-arr-field="x" type="number" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.posY">${escapeHtml(t('spatial.posY'))}</span><small>mm</small></span><input data-arr-field="y" type="number" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.posZ">${escapeHtml(t('spatial.posZ'))}</span><small>mm</small></span><input data-arr-field="z" type="number" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.rotY">${escapeHtml(t('spatial.rotY'))}</span><small>°</small></span><input data-arr-field="rotationY" type="number" step="15" /></label>
      <label class="field"><span><span data-i18n="spatial.outerDia">${escapeHtml(t('spatial.outerDia'))}</span><small>mm</small></span><input data-arr-field="diameter" type="number" min="1" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.innerDia">${escapeHtml(t('spatial.innerDia'))}</span><small>mm</small></span><input data-arr-field="innerDiameter" type="number" min="0" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.width">${escapeHtml(t('spatial.width'))}</span><small>mm</small></span><input data-arr-field="width" type="number" min="1" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.depth">${escapeHtml(t('spatial.depth'))}</span><small>mm</small></span><input data-arr-field="depth" type="number" min="1" step="5" /></label>
      <label class="field"><span><span data-i18n="spatial.thickness">${escapeHtml(t('spatial.thickness'))}</span><small>mm</small></span><input data-arr-field="thickness" type="number" min="1" step="2" /></label>
      <label class="field"><span><span data-i18n="spatial.height">${escapeHtml(t('spatial.height'))}</span><small>mm</small></span><input data-arr-field="height" type="number" min="1" step="5" /></label>
      <label class="field"><span data-i18n="spatial.spokes">${escapeHtml(t('spatial.spokes'))}</span><input data-arr-field="spokes" type="number" min="1" max="64" step="1" /></label>
      <label class="field"><span><span data-i18n="spatial.barWidth">${escapeHtml(t('spatial.barWidth'))}</span><small>mm</small></span><input data-arr-field="barWidth" type="number" min="1" step="1" /></label>
    </div>
    ${placementControls('object')}`;

  return `<div id="arrangement-editor" class="arrangement-editor">
    <div class="spatial-quick-row">
      <label class="field"><span data-i18n="spatial.currentObject">${escapeHtml(t('spatial.currentObject'))}</span><select id="arrangement-object"></select></label>
    </div>
    <div class="spatial-controls">
      <label class="field"><span data-i18n="spatial.addObject">${escapeHtml(t('spatial.addObject'))}</span><select id="arrangement-type">
        <option value="tray" data-i18n="spatial.optTray">${escapeHtml(t('spatial.optTray'))}</option>
        <option value="baffle" data-i18n="spatial.optBaffle">${escapeHtml(t('spatial.optBaffle'))}</option>
        <option value="post" data-i18n="spatial.optPost">${escapeHtml(t('spatial.optPost'))}</option>
      </select></label>
      <div class="study-actions">
        <button class="text-button" id="arrangement-add" type="button" data-i18n="spatial.add">${escapeHtml(t('spatial.add'))}</button>
        <button class="text-button" id="arrangement-copy" type="button" data-i18n="spatial.copy">${escapeHtml(t('spatial.copy'))}</button>
        <button class="text-button" id="arrangement-remove" type="button" data-i18n="spatial.remove">${escapeHtml(t('spatial.remove'))}</button>
        <button class="text-button" id="arrangement-reset" type="button" data-i18n="spatial.reset">${escapeHtml(t('spatial.reset'))}</button>
      </div>
    </div>
    <p class="field-hint" id="arrangement-issues"></p>
    ${advancedBlock('spatial.objDetails', detailsBody, 'spatial.objDetailsHint', 'spatial-object-details')}
  </div>`;
}

function placementControls(target: 'object' | 'sensor'): string {
  return `<div class="spatial-placement-controls">
    <label class="field"><span data-i18n="spatial.placementPlane">${escapeHtml(t('spatial.placementPlane'))}</span><select id="${target}-placement-plane">
      <option value="y" data-i18n="spatial.planeXZ">${escapeHtml(t('spatial.planeXZ'))}</option>
      <option value="z" data-i18n="spatial.planeXY">${escapeHtml(t('spatial.planeXY'))}</option>
      <option value="x" data-i18n="spatial.planeZY">${escapeHtml(t('spatial.planeZY'))}</option>
    </select></label>
    <button class="text-button" type="button" data-place="${target}" data-i18n="spatial.placeInViewport">${escapeHtml(t('spatial.placeInViewport'))}</button>
  </div>`;
}

function stlControls(): string {
  const formats = import.meta.env.MODE === 'offline' ? 'STL' : 'STL / STEP';
  return `<div class="field-grid"><label class="field"><span data-i18n="loading.stlUnit">${escapeHtml(t('loading.stlUnit'))}</span><select id="stl-unit"><option value="1" data-i18n="loading.unitMm">${escapeHtml(t('loading.unitMm'))}</option><option value="10" data-i18n="loading.unitCm">${escapeHtml(t('loading.unitCm'))}</option><option value="1000" data-i18n="loading.unitM">${escapeHtml(t('loading.unitM'))}</option></select></label>
    <label class="field"><span data-i18n="loading.stlUp">${escapeHtml(t('loading.stlUp'))}</span><select id="stl-up"><option value="z" data-i18n="loading.axisZ">${escapeHtml(t('loading.axisZ'))}</option><option value="y" data-i18n="loading.axisY">${escapeHtml(t('loading.axisY'))}</option></select></label></div>
    <div class="study-actions"><button type="button" class="text-button" id="import-stl" data-stl-formats="${formats}">${escapeHtml(t('loading.importStl', { formats }))}</button>
    <button type="button" class="text-button" id="remove-stl" hidden data-i18n="loading.removeStl">${escapeHtml(t('loading.removeStl'))}</button>
    <input type="file" id="stl-file" accept="${formats === 'STL' ? '.stl' : '.stl,.step,.stp'}" hidden></div>
    <p class="field-hint" id="stl-status" aria-live="polite"></p>`;
}

function processControls(config: Config): string {
  const recipe = `<label class="field prominent-field">
      <span data-i18n="process.recipe">${escapeHtml(t('process.recipe'))}</span>
      <select id="process-recipe">
        <option value="" data-i18n="recipe.custom">${escapeHtml(t('recipe.custom'))}</option>
        ${PROCESS_RECIPES.map(r => `<option value="${escapeHtml(r.id)}" title="${escapeHtml(r.description)}">${escapeHtml(r.name)}</option>`).join('')}
      </select>
    </label>`;

  const [minTemp, maxTemp] = temperatureBoundsForKinetics(config.kineticsModel);
  const [minPress, maxPress] = pressureBoundsForKinetics(config.kineticsModel);
  const core = `<div class="subsection-title" data-i18n="process.coreSection">${escapeHtml(t('process.coreSection'))}</div>
    <div class="field-grid two-emphasis">
      ${numeric(config, 'process.temperature', 'temperature', '°C', minTemp, maxTemp, 'any')}
      ${numeric(config, 'process.hours', 'hours', 'h', 0, 500, 'any')}
      ${numeric(config, 'process.pressure', 'pressure', 'kPa', minPress, maxPress, 'any')}
      ${numeric(config, 'process.flow', 'flow', 'SLM', 0.1, 100, 'any', 'process.flowTitle')}
      ${numeric(config, 'process.inletVelocity', 'inletVelocityMs', 'm/s', 0.0001, 50, 'any', 'process.inletVelocityTitle')}
    </div>
    ${select(config, 'process.inletControlMode', 'inletControlMode', [
      ['flow', 'process.inletControl.flow'],
      ['velocity', 'process.inletControl.velocity'],
    ], 'inlet-control-mode')}
    <div class="field-grid" id="inlet-velocity-basis-fields"${config.inletControlMode === 'velocity' ? '' : ' hidden'}>
      ${select(config, 'process.inletTempBasis', 'inletVelocityTemperatureBasis', [
        ['hot-setpoint', 'acceptance.inletTempBasis.hot-setpoint'],
        ['inlet', 'acceptance.inletTempBasis.inlet'],
      ], 'inlet-velocity-temp-basis')}
      ${select(config, 'process.inletAreaBasis', 'inletAreaBasis', [
        ['open-grid', 'acceptance.inletAreaBasis.open-grid'],
        ['nominal', 'acceptance.inletAreaBasis.nominal'],
      ], 'inlet-area-basis')}
    </div>
    <p class="field-hint" id="inlet-control-hint">${escapeHtml(t('process.inletHintFlow'))}</p>
    <div class="field-grid unit-controls">
      <label class="toolbar-select"><span data-i18n="process.pressureUnit">${escapeHtml(t('process.pressureUnit'))}</span> <select id="pressure-unit"><option>kPa</option><option>Pa</option><option>Torr</option></select></label>
      <label class="toolbar-select" id="flow-unit-wrap"><span data-i18n="process.flowUnit">${escapeHtml(t('process.flowUnit'))}</span> <select id="flow-unit"><option>SLM</option><option>sccm</option></select></label>
    </div>`;

  const gas = `<div class="subsection-title" data-i18n="process.gasSection">${escapeHtml(t('process.gasSection'))}</div>
    <div class="field-grid">
      ${select(config, 'process.gas', 'gas', [['methane', 'process.gas.methane'], ['propane', 'process.gas.propane'], ['argon', 'process.gas.argon']])}
      ${select(config, 'process.carrier', 'carrier', [['nitrogen', 'process.carrier.nitrogen'], ['hydrogen', 'process.carrier.hydrogen'], ['argon', 'process.carrier.argon']])}
      ${numeric(config, 'process.fraction', 'fraction', '%', 0, 100)}
      ${numeric(config, 'process.humidity', 'humidityPpm', 'ppm', 0, 5000)}
    </div>
    <p class="field-hint" id="literature-window" aria-live="polite"></p>`;

  const heating = `<div class="subsection-title" data-i18n="process.heatingSection">${escapeHtml(t('process.heatingSection'))}</div>
    ${select(config, 'process.heatingMode', 'heatingMode', [['resistance', 'process.heating.resistance'], ['induction', 'process.heating.induction'], ['ecvi', 'process.heating.ecvi']])}
    <div class="field-grid">
      ${numeric(config, 'process.coilCurrent', 'coilCurrent', 'A', 0, 1200)}
      ${numeric(config, 'process.coilFrequency', 'coilFrequency', 'kHz', 1, 100)}
      ${numeric(config, 'process.electrodeCurrent', 'electrodeCurrent', 'A', 0, 500)}
    </div>`;

  const schedule = `<div id="process-segments"></div>
    <button class="text-button" type="button" id="add-process-segment" data-i18n="process.addSegment">${escapeHtml(t('process.addSegment'))}</button>`;

  const mechanism = `<div class="study-actions"><button type="button" class="text-button" id="import-mechanism" data-i18n="process.importYaml">${escapeHtml(t('process.importYaml'))}</button>
      <button type="button" class="text-button" id="remove-mechanism" hidden data-i18n="process.removeMechanism">${escapeHtml(t('process.removeMechanism'))}</button>
      <input type="file" id="mechanism-file" accept=".yaml,.yml" hidden></div>
    <p class="field-hint" id="mechanism-status" role="status"></p>`;

  return `${recipe}${core}${gas}${heating}${advancedBlock('process.scheduleBlock', schedule, 'process.scheduleHint')}${advancedBlock('process.mechanismBlock', mechanism, { raw: 'Cantera YAML' })}`;
}

function spatialControls(config: Config): string {
  const coords = (port: 'inlet' | 'outlet') => `
    <div class="field-grid">
      ${numeric(config, 'spatial.coordX', `${port}X`, 'mm', -700, 700, 'any')}
      ${numeric(config, 'spatial.coordY', `${port}Y`, 'mm', -1000, 1000, 'any')}
      ${numeric(config, 'spatial.coordZ', `${port}Z`, 'mm', -700, 700, 'any')}
      ${numeric(config, 'spatial.openingSize', `${port}OpeningMm`, 'mm', 0, 700, 'any')}
    </div>
    <div class="study-actions">
      <button class="text-button" type="button" data-place="${port}" data-i18n="spatial.placeOnFace">${escapeHtml(t('spatial.placeOnFace'))}</button>
      <button class="text-button" type="button" data-center-port="${port}" data-i18n="spatial.centerPort">${escapeHtml(t('spatial.centerPort'))}</button>
    </div>`;

  const routeCards: Array<[string, MessageKey, string]> = [
    ['bottom', 'spatial.routeBottom', '↑'],
    ['top', 'spatial.routeTop', '↓'],
    ['side', 'spatial.routeSide', '→'],
  ];
  const routeCardsHtml = routeCards.map(([val, labelKey, arrow]) =>
    `<button type="button" class="route-card${config.route === val ? ' active' : ''}" data-route-choice="${val}"><strong>${arrow}</strong><span data-i18n="${labelKey}">${escapeHtml(t(labelKey))}</span></button>`,
  ).join('');

  const portCoordsBlock = `<fieldset class="spatial-port"><legend data-i18n="spatial.inlet">${escapeHtml(t('spatial.inlet'))}</legend>${coords('inlet')}</fieldset>
    <fieldset class="spatial-port"><legend data-i18n="spatial.outlet">${escapeHtml(t('spatial.outlet'))}</legend>${coords('outlet')}</fieldset>`;

  const sensorCoordsBlock = `<div id="sensor-position">
      <label class="field"><span data-i18n="spatial.label">${escapeHtml(t('spatial.label'))}</span><input id="sensor-label" maxlength="24" /></label>
      <div class="field-grid">
        ${(['x', 'y', 'z'] as const).map(axis => {
          const key = `spatial.coord${axis.toUpperCase()}` as MessageKey;
          return `<label class="field"><span><span data-i18n="${key}">${escapeHtml(t(key))}</span><small>mm</small></span><input id="sensor-${axis}" type="number" step="any" /></label>`;
        }).join('')}
      </div>
      ${placementControls('sensor')}
    </div>`;

  return `<div id="spatial-editor">
    <div class="spatial-toolbar">
      <div class="spatial-tabs" role="group" data-i18n-aria="spatial.tabsAria" aria-label="${escapeHtml(t('spatial.tabsAria'))}">
        <button type="button" data-spatial-tab="objects" aria-pressed="true" data-i18n="spatial.tabObjects">${escapeHtml(t('spatial.tabObjects'))}</button>
        <button type="button" data-spatial-tab="ports" aria-pressed="false" data-i18n="spatial.tabPorts">${escapeHtml(t('spatial.tabPorts'))}</button>
        <button type="button" data-spatial-tab="sensors" aria-pressed="false" data-i18n="spatial.tabSensors">${escapeHtml(t('spatial.tabSensors'))}</button>
      </div>
      <button type="button" id="toggle-3d-gizmo" class="text-button gizmo-toggle" aria-pressed="true" data-i18n="spatial.gizmo" data-i18n-title="spatial.gizmoTitle" title="${escapeHtml(t('spatial.gizmoTitle'))}">${escapeHtml(t('spatial.gizmo'))}</button>
    </div>
    <div id="spatial-blueprint" class="spatial-blueprint"></div>
    <div data-spatial-pane="objects">${arrangementControls()}</div>
    <div data-spatial-pane="ports" hidden>
      <div class="route-cards" role="group" data-i18n-aria="spatial.routeAria" aria-label="${escapeHtml(t('spatial.routeAria'))}">${routeCardsHtml}</div>
      <div class="field-visually-hidden">${select(config, 'spatial.routeSelectLabel', 'route', [['bottom', 'spatial.routeFullBottom'], ['top', 'spatial.routeFullTop'], ['side', 'spatial.routeFullSide']])}</div>
      <div class="port-quick-bar">
        <div class="segmented" role="group" data-i18n-aria="spatial.activePortAria" aria-label="${escapeHtml(t('spatial.activePortAria'))}">
          <button type="button" data-active-port="inlet" class="active" data-i18n="spatial.inlet">${escapeHtml(t('spatial.inlet'))}</button>
          <button type="button" data-active-port="outlet" data-i18n="spatial.outlet">${escapeHtml(t('spatial.outlet'))}</button>
        </div>
        <button class="text-button" type="button" id="center-active-port" data-i18n="spatial.center">${escapeHtml(t('spatial.center'))}</button>
      </div>
      <label class="field port-opening-slider">
        <span><span data-i18n="spatial.portOpening">${escapeHtml(t('spatial.portOpening'))}</span> <small id="active-port-opening-val">${escapeHtml(t('spatial.auto'))}</small></span>
        <input type="range" id="active-port-opening-slider" min="0" max="240" step="5" value="0" />
      </label>
      <p id="port-placement-hint" class="field-hint" role="status"></p>
      ${advancedBlock('spatial.portDetails', portCoordsBlock, 'spatial.portDetailsHint', 'spatial-port-details')}
    </div>
    <div data-spatial-pane="sensors" hidden>
      <div class="field-grid">
        ${select(config, 'spatial.sensorLayout', 'sensorLayout', [
          ['none', 'spatial.sensorLayout.none'],
          ['wall', 'spatial.sensorLayout.wall'],
          ['load', 'spatial.sensorLayout.load'],
          ['distributed', 'spatial.sensorLayout.distributed'],
          ['custom', 'spatial.sensorLayout.custom'],
          ['points', 'spatial.sensorLayout.points'],
        ])}
        ${numeric(config, 'spatial.sensorAccuracy', 'sensorAccuracy', '%', 0.1, 10, 0.1)}
      </div>
      <div class="study-actions">
        <button class="text-button" id="sensor-customize" type="button" data-i18n="spatial.sensorCustomize">${escapeHtml(t('spatial.sensorCustomize'))}</button>
        <button class="text-button" id="sensor-add" type="button" data-i18n="spatial.sensorAdd">${escapeHtml(t('spatial.sensorAdd'))}</button>
        <button class="text-button" id="sensor-remove" type="button" data-i18n="spatial.sensorRemove">${escapeHtml(t('spatial.sensorRemove'))}</button>
      </div>
      <label class="field"><span data-i18n="spatial.currentSensor">${escapeHtml(t('spatial.currentSensor'))}</span><select id="sensor-point"></select></label>
      <p id="sensor-placement-hint" class="field-hint" role="status"></p>
      ${advancedBlock('spatial.sensorDetails', sensorCoordsBlock, 'spatial.sensorDetailsHint', 'spatial-sensor-details')}
    </div>
  </div>`;
}

function solverControls(config: Config): string {
  const core = `<div class="subsection-title" data-i18n="solver.archSection">${escapeHtml(t('solver.archSection'))}</div>
    <div class="field-grid">
      ${select(config, 'solver.engine', 'solverEngine', [['python-fvm', 'solver.engine.python'], ['openfoam-cantera', 'solver.engine.openfoam']])}
      ${select(config, 'solver.mode', 'solverMode', [['auto', 'solver.mode.auto'], ['axisymmetric', 'solver.mode.axisymmetric'], ['3d', 'solver.mode.3d']])}
      ${select(config, 'solver.grid', 'gridResolution', [['fast', 'solver.grid.fast'], ['standard', 'solver.grid.standard'], ['fine', 'solver.grid.fine']])}
      ${select(config, 'solver.coupling', 'couplingMode', [['coupled', 'solver.coupling.coupled'], ['two-scale', 'solver.coupling.twoScale']])}
      <label class="field"><span data-i18n="solver.runLocation">${escapeHtml(t('solver.runLocation'))}</span><select id="run-location"><option value="connected" data-i18n="solver.runConnected">${escapeHtml(t('solver.runConnected'))}</option><option value="background">${escapeHtml(t('solver.runBackground'))}</option></select></label>
      ${numeric(config, 'solver.macroSteps', 'macroSteps', '', 2, 16, 1, undefined, 'solver.unitSteps')}
    </div>
    <p class="field-hint" id="openfoam-status" aria-live="polite">${escapeHtml(t('solver.openfoamChecking'))}</p>
    <div class="study-actions">
      <button type="button" class="text-button" id="export-openfoam-case" data-i18n="solver.exportOpenfoam">${escapeHtml(t('solver.exportOpenfoam'))}</button>
    </div>`;

  const speciesConvergence = `<div class="subsection-title" data-i18n="solver.speciesConvSection">${escapeHtml(t('solver.speciesConvSection'))}</div>
    <div class="field-grid">
      ${select(config, 'solver.speciesConvMode', 'speciesConvergenceMode', [
        ['fixed', 'solver.speciesConv.fixed'],
        ['adaptive', 'solver.speciesConv.adaptive'],
      ], 'species-convergence-mode')}
      ${numeric(config, 'solver.speciesRtol', 'speciesRtol', '—', 1e-6, 0.1, 'any')}
      ${numeric(config, 'solver.speciesMaxIter', 'speciesMaxIterations', '', 2, 128, 1, undefined, 'solver.unitIters')}
      ${numeric(config, 'solver.speciesRelax', 'speciesRelaxation', '—', 0.2, 1, 'any')}
    </div>
    <p class="field-hint" id="species-convergence-hint" data-i18n="solver.speciesConvHint">${escapeHtml(t('solver.speciesConvHint'))}</p>`;

  const production = `<div class="field-grid">
      ${numeric(config, 'solver.mpiProcs', 'openfoamParallelProcs', '', 1, 64, 1, undefined, 'solver.unitCores')}
      ${numeric(config, 'solver.targetCells', 'openfoamMeshTargetCells', '', 10000, 5000000, 10000, undefined, 'solver.unitCells')}
      ${select(config, 'solver.turbulence', 'openfoamTurbulence', [['laminar', 'solver.turbulence.laminar'], ['kOmegaSST', 'solver.turbulence.kOmegaSST']])}
      ${select(config, 'solver.fiberOrientation', 'fiberOrientation', [
        ['isotropic', 'acceptance.fiberOrientation.isotropic'],
        ['planar-xy', 'acceptance.fiberOrientation.planar-xy'],
        ['axial-y', 'acceptance.fiberOrientation.axial-y'],
        ['cylindrical-radial', 'acceptance.fiberOrientation.cylindrical-radial'],
      ])}
      ${select(config, 'solver.radiationModel', 'radiationModel', [
        ['auto', 'solver.radiation.auto'],
        ['p1', 'solver.radiation.p1'],
        ['surface', 'solver.radiation.surface'],
        ['fvDOM', 'solver.radiation.fvDOM'],
      ])}
      ${numeric(config, 'solver.forchheimer', 'forchheimerBeta', '1/m', 0, 10000, 'any')}
    </div>
    <p class="field-hint" id="fiber-orientation-hint">${escapeHtml(t('solver.fiberHintInactive'))}</p>
    <div class="study-actions">
      <label class="checkbox-inline"><input type="checkbox" name="em3dEnabled" ${config.em3dEnabled ? 'checked' : ''} /> <span data-i18n="solver.em3d">${escapeHtml(t('solver.em3d'))}</span></label>
      <label class="checkbox-inline"><input type="checkbox" name="computeMechanics" ${config.computeMechanics ? 'checked' : ''} /> <span data-i18n="solver.computeMechanics">${escapeHtml(t('solver.computeMechanics'))}</span></label>
      <label class="checkbox-inline"><input type="checkbox" name="adaptiveTimeStepping" ${config.adaptiveTimeStepping ? 'checked' : ''} /> <span data-i18n="solver.adaptiveTime">${escapeHtml(t('solver.adaptiveTime'))}</span></label>
      <label class="checkbox-inline"><input type="checkbox" name="includeReactionEnthalpy" ${config.includeReactionEnthalpy ? 'checked' : ''} /> <span data-i18n="solver.reactionEnthalpy">${escapeHtml(t('solver.reactionEnthalpy'))}</span></label>
    </div>`;

  const physics = `<div class="field-grid">
      ${numeric(config, 'solver.kineticScale', 'kineticScale', '×', 0.02, 50, 'any')}
      ${numeric(config, 'solver.surfaceActivation', 'surfaceActivationScale', '×', 0.5, 1.5, 'any')}
      ${numeric(config, 'solver.hydrogenInhibition', 'hydrogenInhibitionScale', '×', 0.1, 10, 'any')}
      ${numeric(config, 'solver.gravity', 'gravity', 'm/s²', 0, 20, 0.01)}
      ${numeric(config, 'solver.wallU', 'wallInsulationU', 'W/m²K', 0.5, 80, 0.5)}
    </div>
    <div class="study-actions">
      <label class="checkbox-inline"><input type="checkbox" name="textureDensityCoupling" ${config.textureDensityCoupling ? 'checked' : ''} /> <span data-i18n="solver.textureCoupling">${escapeHtml(t('solver.textureCoupling'))}</span></label>
    </div>
    <label class="field"><span data-i18n="solver.textureModelLabel">${escapeHtml(t('solver.textureModelLabel'))}</span>
      <select id="texture-density-model" name="textureDensityModel">${textureDensityModelOptions(config.textureDensityModel)}</select>
    </label>
    <p class="field-hint" id="texture-density-model-hint" data-i18n="solver.textureModelHint">${escapeHtml(t('solver.textureModelHint'))}</p>
    <label class="field"><span data-i18n="solver.microModelLabel">${escapeHtml(t('solver.microModelLabel'))}</span>
      <select id="microstructure-model" name="microstructureModel">${microstructureModelOptions(config.microstructureModel)}</select>
    </label>
    <label class="field"><span data-i18n="solver.kineticsModelLabel">${escapeHtml(t('solver.kineticsModelLabel'))}</span>
      <select id="kinetics-model" name="kineticsModel">${kineticsModelOptions(config.kineticsModel, { gas: config.gas })}</select>
    </label>
    <p class="field-hint" id="m3-physics-hint" data-i18n="solver.m3Hint">${escapeHtml(t('solver.m3Hint'))}</p>
    <label class="field"><span data-i18n="solver.wallReactionLabel">${escapeHtml(t('solver.wallReactionLabel'))}</span>
      <select id="wall-reaction-mode" name="wallReactionMode">${wallReactionModeOptions(config.wallReactionMode)}</select>
    </label>
    <p class="field-hint" id="m6-physics-hint" data-i18n="solver.m6Hint">${escapeHtml(t('solver.m6Hint'))}</p>
    <p class="field-hint" id="m7-physics-hint" data-i18n="solver.m7Hint">${escapeHtml(t('solver.m7Hint'))}</p>
    <p class="field-hint" id="m8-physics-hint" data-i18n="solver.m8Hint">${escapeHtml(t('solver.m8Hint'))}</p>
    <p class="field-hint" id="m9-physics-hint" data-i18n="solver.m9Hint">${escapeHtml(t('solver.m9Hint'))}</p>
    <label class="field"><span data-i18n="solver.thermalBoundaryLabel">${escapeHtml(t('solver.thermalBoundaryLabel'))}</span>
      <select id="thermal-boundary-mode" name="thermalBoundaryMode">${thermalBoundaryModeOptions(config.thermalBoundaryMode)}</select>
    </label>
    <label class="field"><span data-i18n="solver.substepConservationLabel">${escapeHtml(t('solver.substepConservationLabel'))}</span>
      <select id="substep-conservation-mode" name="substepConservationMode">${substepConservationModeOptions(config.substepConservationMode)}</select>
    </label>
    <div class="study-actions">
      <label class="checkbox-inline"><input id="molar-expansion-flow" type="checkbox" name="molarExpansionFlow" ${config.molarExpansionFlow ? 'checked' : ''} /> <span data-i18n="solver.molarExpansionLabel">${escapeHtml(t('solver.molarExpansionLabel'))}</span></label>
    </div>
    <p class="field-hint" id="m4-physics-hint" data-i18n="solver.m4Hint">${escapeHtml(t('solver.m4Hint'))}</p>
    <label class="field"><span data-i18n="solver.buoyancyModeLabel">${escapeHtml(t('solver.buoyancyModeLabel'))}</span>
      <select id="buoyancy-mode" name="buoyancyMode">${buoyancyModeOptions(config.buoyancyMode)}</select>
    </label>
    <label class="field"><span data-i18n="solver.axialWallProfileLabel">${escapeHtml(t('solver.axialWallProfileLabel'))}</span>
      <select id="axial-wall-profile-mode" name="axialWallProfileMode">${axialWallProfileModeOptions(config.axialWallProfileMode)}</select>
    </label>
    <div class="field-grid" id="axial-wall-profile-fields"${config.axialWallProfileMode === 'off' && config.thermalBoundaryMode === 'legacy' && Math.abs(config.inletGasTempC - 26.85) <= 1e-6 ? ' hidden' : ''}>
      ${numeric(config, 'solver.inletGasTempLabel', 'inletGasTempC', '°C', 20, 1450, 'any')}
      ${numeric(config, 'solver.inletPreheatLengthLabel', 'inletPreheatLengthMm', 'mm', 0, 1600, 'any')}
      ${numeric(config, 'solver.outletCooldownLengthLabel', 'outletCooldownLengthMm', 'mm', 0, 1600, 'any')}
      <label class="field"><span><span data-i18n="solver.wallInletTempLabel">${escapeHtml(t('solver.wallInletTempLabel'))}</span><small>°C</small></span><input id="wall-inlet-temp-c" name="wallInletTempC" type="number" min="20" max="1450" step="any" placeholder="${escapeHtml(t('solver.wallTempAutoPlaceholder'))}" value="${config.wallInletTempC == null ? '' : String(config.wallInletTempC)}" /></label>
      <label class="field"><span><span data-i18n="solver.wallOutletTempLabel">${escapeHtml(t('solver.wallOutletTempLabel'))}</span><small>°C</small></span><input id="wall-outlet-temp-c" name="wallOutletTempC" type="number" min="20" max="1450" step="any" placeholder="${escapeHtml(t('solver.wallTempAutoPlaceholder'))}" value="${config.wallOutletTempC == null ? '' : String(config.wallOutletTempC)}" /></label>
    </div>
    <label class="field" id="axial-wall-profile-pts-wrap"${config.axialWallProfileMode === 'tabulated' ? '' : ' hidden'}>
      <span data-i18n="solver.axialWallProfilePtsLabel">${escapeHtml(t('solver.axialWallProfilePtsLabel'))}</span>
      <textarea id="axial-wall-profile-pts" name="axialWallProfilePtsText" rows="4" placeholder="0, 1233&#10;150, 1300&#10;300, 1257">${escapeHtml(formatAxialWallProfilePts(config.axialWallProfilePts))}</textarea>
    </label>
    <label class="field"><span data-i18n="solver.overcoatModelLabel">${escapeHtml(t('solver.overcoatModelLabel'))}</span>
      <select id="overcoat-model" name="overcoatModel">${overcoatModelOptions(config.overcoatModel)}</select>
    </label>
    <p class="field-hint" id="m10-physics-hint" data-i18n="solver.m10Hint">${escapeHtml(t('solver.m10Hint'))}</p>
    <label class="field"><span data-i18n="solver.ethyleneSurfaceLabel">${escapeHtml(t('solver.ethyleneSurfaceLabel'))}</span>
      <select name="hydrogenSiteSaturation">${siteModelOptions(config.hydrogenSiteSaturation)}</select>
    </label>
    <p class="field-hint" data-i18n="solver.siteModelHint">${escapeHtml(t('solver.siteModelHint'))}</p>
    ${select(config, 'solver.fvmRadiation', 'radiationMode', [['default', 'solver.fvmRadiation.default'], ['surface', 'solver.fvmRadiation.surface']])}
    <input type="hidden" name="kineticScaleSource" value="${config.kineticScaleSource}"/><input type="hidden" name="kineticScaleModelVersion" value="${config.kineticScaleModelVersion}"/>`;

  return `${core}${speciesConvergence}${advancedBlock('solver.prodBlock', production, 'solver.prodBlockHint')}${advancedBlock('solver.physicsBlock', physics, 'solver.physicsBlockHint')}`;
}

// Follow main.ts's selection even when a shortcut or a change in field
// availability selects a different tab programmatically.
function bindTabs(list: HTMLElement, panel: HTMLElement): void {
  const tabs = [...list.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  for (const tab of tabs) {
    tab.id = `${list.id}-${tab.dataset.view ?? tab.dataset.result}`;
    tab.setAttribute('aria-controls', panel.id);
  }
  const sync = () => {
    for (const tab of tabs) {
      const selected = tab.getAttribute('aria-selected') === 'true';
      tab.tabIndex = selected ? 0 : -1;
      if (selected) panel.setAttribute('aria-labelledby', tab.id);
    }
  };
  sync();
  new MutationObserver(sync).observe(list, { subtree: true, attributeFilter: ['aria-selected'] });
  list.addEventListener('keydown', event => {
    const enabled = tabs.filter(tab => !tab.disabled);
    const current = enabled.indexOf(event.target as HTMLButtonElement);
    if (current < 0) return;
    let next: number;
    switch (event.key) {
      case 'ArrowLeft': next = (current + enabled.length - 1) % enabled.length; break;
      case 'ArrowRight': next = (current + 1) % enabled.length; break;
      case 'Home': next = 0; break;
      case 'End': next = enabled.length - 1; break;
      default: return;
    }
    event.preventDefault();
    // Manual activation: selecting a field can open options or require FVM data.
    enabled[next].focus();
  });
}

function bindWorkbenchControls(): void {
  const workbench = element('.workbench');
  const options = element<HTMLDetailsElement>('#scene-options');
  bindTabs(element('#view-tabs'), element('#field-panel'));
  bindTabs(element('#result-tabs'), element('#results-content'));
  workbench.addEventListener('click', event => {
    if (event.detail !== 0) return;
    // Keyboard access to the panels shouldn't require tabbing through the entire viewport.
    const button = (event.target as Element).closest('button[aria-controls]:not([role="tab"])');
    const panel = button?.getAttribute('aria-controls');
    if (panel) document.getElementById(panel)?.querySelector<HTMLElement>('[aria-selected="true"]')?.focus();
  });
  workbench.addEventListener('keydown', event => {
    // Preserve native Space activation instead of invoking the playback shortcut.
    if (event.code === 'Space' && (event.target as Element).closest('button, summary')) {
      event.stopPropagation();
    }
    if (event.key !== 'Escape' || !element('#placement-banner').hidden) return;
    if (options.open) {
      event.stopPropagation();
      options.open = false;
      options.querySelector('summary')?.focus();
    } else if (matchMedia('(max-width: 1200px)').matches) {
      workbench.querySelector<HTMLButtonElement>('.sidebar-panel:not([hidden]) [id^="close-"]')?.click();
    }
  });
  workbench.addEventListener('pointerdown', event => {
    if (options.open && !options.contains(event.target as Node)) options.open = false;
  });
}

export function renderApp(config: Config): void {
  const locale = getLocale();
  element('#app').innerHTML = `
    <main class="workbench results-collapsed" data-i18n-aria="app.workbenchAria" aria-label="${escapeHtml(t('app.workbenchAria'))}">
      <header class="topbar">
        <div class="brand">
          <span class="brand-mark">${icon('cube')}</span>
          <strong>CVI Lab <span class="brand-title" data-i18n="app.brandTitle">${escapeHtml(t('app.brandTitle'))}</span></strong>
          <span id="engine-badge" class="engine-badge" role="status">${escapeHtml(t('app.engineChecking'))}</span>
        </div>
        <div class="top-actions">
          <button class="button" id="toggle-settings" type="button" aria-controls="settings-panel" aria-expanded="true">${icon('settings')}<span data-i18n="topbar.settings">${escapeHtml(t('topbar.settings'))}</span></button>
          <button class="button" id="toggle-results" type="button" aria-controls="results-panel" aria-expanded="false">${icon('chart')}<span data-i18n="topbar.results">${escapeHtml(t('topbar.results'))}</span></button>
          <button class="button" id="open-jobs" type="button" data-i18n-title="topbar.jobsTitle" title="${escapeHtml(t('topbar.jobsTitle'))}">${icon('jobs')}<span data-i18n="topbar.jobs">${escapeHtml(t('topbar.jobs'))}</span><span id="jobs-badge" class="jobs-badge" hidden>0</span></button>
          <div id="auth-slot" class="auth-slot"></div>
          <button class="button lang-toggle" id="toggle-locale" type="button" data-i18n-aria="topbar.langAria" data-i18n-title="topbar.langTitle" aria-label="${escapeHtml(t('topbar.langAria'))}" title="${escapeHtml(t('topbar.langTitle'))}">
            <span class="lang-opt${locale === 'en' ? ' is-current' : ''}" data-lang-opt="en">EN</span>
            <span class="lang-sep" aria-hidden="true">/</span>
            <span class="lang-opt${locale === 'zh-CN' ? ' is-current' : ''}" data-lang-opt="zh-CN">中文</span>
          </button>
          <button class="icon-button" id="model-info" type="button" data-i18n-aria="topbar.infoAria" data-i18n-title="topbar.infoTitle" aria-label="${escapeHtml(t('topbar.infoAria'))}" title="${escapeHtml(t('topbar.infoTitle'))}">${icon('info')}</button>
        </div>
      </header>

      <aside id="settings-panel" class="config-panel sidebar-panel" aria-labelledby="settings-heading">
        <div class="config-header">
          <div class="panel-heading">
            <div><h2 id="settings-heading" data-i18n="config.heading">${escapeHtml(t('config.heading'))}</h2></div>
            <div class="panel-actions">
              <button id="import" class="icon-button" type="button" data-i18n-title="config.import" data-i18n-aria="config.import" title="${escapeHtml(t('config.import'))}" aria-label="${escapeHtml(t('config.import'))}">${icon('upload')}</button>
              <button id="export-config" class="icon-button" type="button" data-i18n-title="config.export" data-i18n-aria="config.export" title="${escapeHtml(t('config.export'))}" aria-label="${escapeHtml(t('config.export'))}">${icon('download')}</button>
              <button id="defaults" class="icon-button" type="button" data-i18n-title="config.defaults" data-i18n-aria="config.defaults" title="${escapeHtml(t('config.defaults'))}" aria-label="${escapeHtml(t('config.defaults'))}">${icon('reset')}</button>
              <button id="close-settings" class="icon-button" type="button" data-i18n-title="config.close" data-i18n-aria="config.close" title="${escapeHtml(t('config.close'))}" aria-label="${escapeHtml(t('config.close'))}">${icon('close')}</button>
            </div>
          </div>
          <div class="config-tablist" role="tablist" data-i18n-aria="config.tablistAria" aria-label="${escapeHtml(t('config.tablistAria'))}">
            <button type="button" role="tab" id="config-tab-process" aria-controls="config-panel-process" aria-selected="true" tabindex="0" data-config-tab="process"><span class="tab-step-num" aria-hidden="true">1</span><span class="tab-step-label" data-i18n="config.tab.process">${escapeHtml(t('config.tab.process'))}</span></button>
            <button type="button" role="tab" id="config-tab-loading" aria-controls="config-panel-loading" aria-selected="false" tabindex="-1" data-config-tab="loading"><span class="tab-step-num" aria-hidden="true">2</span><span class="tab-step-label" data-i18n="config.tab.loading">${escapeHtml(t('config.tab.loading'))}</span></button>
            <button type="button" role="tab" id="config-tab-spatial" aria-controls="config-panel-spatial" aria-selected="false" tabindex="-1" data-config-tab="spatial"><span class="tab-step-num" aria-hidden="true">3</span><span class="tab-step-label" data-i18n="config.tab.spatial">${escapeHtml(t('config.tab.spatial'))}</span></button>
            <button type="button" role="tab" id="config-tab-solver" aria-controls="config-panel-solver" aria-selected="false" tabindex="-1" data-config-tab="solver"><span class="tab-step-num" aria-hidden="true">4</span><span class="tab-step-label" data-i18n="config.tab.solver">${escapeHtml(t('config.tab.solver'))}</span></button>
          </div>
        </div>
        <form id="config-form" class="config-form">
          <div class="config-tab-panels">
            <section id="config-panel-process" role="tabpanel" aria-labelledby="config-tab-process">
              <div class="config-tab-body">${processControls(config)}</div>
            </section>
            <section id="config-panel-loading" role="tabpanel" aria-labelledby="config-tab-loading" hidden="until-found">
              <div class="config-tab-body">${loadingControls(config)}</div>
            </section>
            <section id="config-panel-spatial" role="tabpanel" aria-labelledby="config-tab-spatial" hidden="until-found">
              <div class="config-tab-body">${spatialControls(config)}</div>
            </section>
            <section id="config-panel-solver" role="tabpanel" aria-labelledby="config-tab-solver" hidden="until-found">
              <div class="config-tab-body">${solverControls(config)}</div>
            </section>
          </div>
        </form>
        <div class="panel-footer-note">
          <div id="config-summary-strip" class="config-summary-strip" aria-live="polite"></div>
        </div>
      </aside>

      <section class="viewport-stage" data-i18n-aria="viewport.stageAria" aria-label="${escapeHtml(t('viewport.stageAria'))}">
        <div class="viewer-toolbar glass">
          <div class="view-tabs" role="tablist" data-i18n-aria="viewport.viewTabsAria" aria-label="${escapeHtml(t('viewport.viewTabsAria'))}" id="view-tabs">
            <button type="button" role="tab" data-view="density" class="active" aria-selected="true" data-i18n="viewport.view.density" data-i18n-title="viewport.view.densityTitle" title="${escapeHtml(t('viewport.view.densityTitle'))}">${escapeHtml(t('viewport.view.density'))}</button>
            <button type="button" role="tab" data-view="porosity" aria-selected="false" data-i18n="viewport.view.porosity" data-i18n-title="viewport.view.porosityTitle" title="${escapeHtml(t('viewport.view.porosityTitle'))}">${escapeHtml(t('viewport.view.porosity'))}</button>
            <button type="button" role="tab" data-view="temperature" aria-selected="false" data-i18n="viewport.view.temperature" data-i18n-title="viewport.view.temperatureTitle" title="${escapeHtml(t('viewport.view.temperatureTitle'))}">${escapeHtml(t('viewport.view.temperature'))}</button>
            <button type="button" role="tab" data-view="pressure" aria-selected="false" data-i18n="viewport.view.pressure" title="${escapeHtml(t('viewport.view.pressureTitle'))}">${escapeHtml(t('viewport.view.pressure'))}</button>
            <button type="button" role="tab" data-view="species" aria-selected="false" data-i18n="viewport.view.species" data-i18n-title="viewport.view.speciesTitle" title="${escapeHtml(t('viewport.view.speciesTitle'))}">${escapeHtml(t('viewport.view.species'))}</button>
            <button type="button" role="tab" data-view="magnetic" aria-selected="false" data-i18n="viewport.view.magnetic" data-i18n-title="viewport.view.magneticTitle" title="${escapeHtml(t('viewport.view.magneticTitle'))}">${escapeHtml(t('viewport.view.magnetic'))}</button>
            <button type="button" role="tab" data-view="flow" aria-selected="false" data-i18n="viewport.view.flow" data-i18n-title="viewport.view.flowTitle" title="${escapeHtml(t('viewport.view.flowTitle'))}">${escapeHtml(t('viewport.view.flow'))}</button>
            <button type="button" role="tab" data-view="deposition" aria-selected="false" data-i18n="viewport.view.deposition" data-i18n-title="viewport.view.depositionTitle" title="${escapeHtml(t('viewport.view.depositionTitle'))}">${escapeHtml(t('viewport.view.deposition'))}</button>
          </div>
          <div class="viewer-actions" role="group" data-i18n-aria="viewport.actionsAria" aria-label="${escapeHtml(t('viewport.actionsAria'))}">
            <button id="open-spatial-editor" class="button spatial-shortcut" type="button" aria-controls="settings-panel">${icon('layers')}<span data-i18n="viewport.spatialShortcut">${escapeHtml(t('viewport.spatialShortcut'))}</span></button>
            <select id="camera-preset" data-i18n-aria="viewport.cameraAria" data-i18n-title="viewport.cameraTitle" aria-label="${escapeHtml(t('viewport.cameraAria'))}" title="${escapeHtml(t('viewport.cameraTitle'))}">
              <option value="iso" selected data-i18n="viewport.camera.iso">${escapeHtml(t('viewport.camera.iso'))}</option>
              <option value="front" data-i18n="viewport.camera.front">${escapeHtml(t('viewport.camera.front'))}</option>
              <option value="top" data-i18n="viewport.camera.top">${escapeHtml(t('viewport.camera.top'))}</option>
              <option value="side" data-i18n="viewport.camera.side">${escapeHtml(t('viewport.camera.side'))}</option>
            </select>
            <button id="toggle-copper" class="button compact-toggle is-active" type="button" aria-pressed="true" data-i18n-title="viewport.copperTitle" title="${escapeHtml(t('viewport.copperTitle'))}">${icon('coil')}<span data-i18n="viewport.copper">${escapeHtml(t('viewport.copper'))}</span></button>
            <button id="cutaway" class="icon-button" type="button" data-i18n-aria="viewport.cutawayAria" data-i18n-title="viewport.cutawayTitle" aria-label="${escapeHtml(t('viewport.cutawayAria'))}" title="${escapeHtml(t('viewport.cutawayTitle'))}" aria-keyshortcuts="C" aria-pressed="false">${icon('cut')}</button>
            <button id="reset-camera" class="icon-button" type="button" data-i18n-aria="viewport.resetCameraAria" data-i18n-title="viewport.resetCameraTitle" aria-label="${escapeHtml(t('viewport.resetCameraAria'))}" title="${escapeHtml(t('viewport.resetCameraTitle'))}" aria-keyshortcuts="R">${icon('reset')}</button>
            <button id="snapshot" class="icon-button" type="button" data-i18n-aria="viewport.snapshotAria" data-i18n-title="viewport.snapshotTitle" aria-label="${escapeHtml(t('viewport.snapshotAria'))}" title="${escapeHtml(t('viewport.snapshotTitle'))}">${icon('download')}</button>
          </div>
          <details class="scene-options" id="scene-options">
          <summary>${icon('settings')}<span data-i18n="viewport.sceneOptions">${escapeHtml(t('viewport.sceneOptions'))}</span></summary>
          <div class="scene-options-content glass" id="scene-subbar">
            <div class="option-group">
              <span class="option-label" data-i18n="viewport.renderLabel">${escapeHtml(t('viewport.renderLabel'))}</span>
              <div class="segmented mini-seg" id="style-tabs" data-i18n-title="viewport.renderTitle" title="${escapeHtml(t('viewport.renderTitle'))}">
                <button type="button" data-render-style="scientific" class="active" data-i18n="viewport.renderScientific">${escapeHtml(t('viewport.renderScientific'))}</button>
                <button type="button" data-render-style="realistic" data-i18n="viewport.renderRealistic">${escapeHtml(t('viewport.renderRealistic'))}</button>
              </div>
            </div>
            <label class="toolbar-select"><span data-i18n="viewport.colormap">${escapeHtml(t('viewport.colormap'))}</span><select id="colormap-select">
              <option value="viridis" selected>Viridis</option>
              <option value="turbo">Turbo</option>
              <option value="inferno">Inferno</option>
              <option value="plasma">Plasma</option>
              <option value="magma">Magma</option>
            </select></label>
            <label class="toolbar-select"><span data-i18n="viewport.slice">${escapeHtml(t('viewport.slice'))}</span><select id="slice-axis">
              <option value="none" selected data-i18n="viewport.sliceNone">${escapeHtml(t('viewport.sliceNone'))}</option>
              <option value="xy" data-i18n="viewport.sliceXY">${escapeHtml(t('viewport.sliceXY'))}</option>
              <option value="zy" data-i18n="viewport.sliceZY">${escapeHtml(t('viewport.sliceZY'))}</option>
              <option value="xz" data-i18n="viewport.sliceXZ">${escapeHtml(t('viewport.sliceXZ'))}</option>
            </select></label>
            <label class="toolbar-range"><span data-i18n="viewport.sliceOffset">${escapeHtml(t('viewport.sliceOffset'))}</span><input id="slice-offset" type="range" min="-0.9" max="0.9" step="0.05" value="0" hidden data-i18n-title="viewport.sliceOffsetTitle" title="${escapeHtml(t('viewport.sliceOffsetTitle'))}" /></label>
            <label class="toolbar-select"><span data-i18n="viewport.overlay">${escapeHtml(t('viewport.overlay'))}</span><select id="diagnostic-overlay">
              <option value="none" data-i18n="viewport.overlayNone">${escapeHtml(t('viewport.overlayNone'))}</option>
              <option value="mesh" data-i18n="viewport.overlayMesh">${escapeHtml(t('viewport.overlayMesh'))}</option>
              <option value="pore" data-i18n="viewport.overlayPore">${escapeHtml(t('viewport.overlayPore'))}</option>
              <option value="vectors" data-i18n="viewport.overlayVectors">${escapeHtml(t('viewport.overlayVectors'))}</option>
            </select></label>
            <div class="option-group">
              <span class="option-label" data-i18n="viewport.guidesLabel">${escapeHtml(t('viewport.guidesLabel'))}</span>
              <button id="toggle-streamlines" class="button compact-toggle is-active" type="button" data-i18n-title="viewport.streamlinesTitle" title="${escapeHtml(t('viewport.streamlinesTitle'))}" aria-pressed="true">${icon('wind')}<span data-i18n="viewport.streamlines">${escapeHtml(t('viewport.streamlines'))}</span></button>
              <button id="toggle-sensors" class="button compact-toggle is-active" type="button" data-i18n-title="viewport.sensorsTitle" title="${escapeHtml(t('viewport.sensorsTitle'))}" aria-pressed="true">${icon('thermometer')}<span data-i18n="viewport.sensors">${escapeHtml(t('viewport.sensors'))}</span></button>
            </div>
            <div class="sub-tabs" id="species-subbar" hidden>
              <button type="button" data-species="c1" class="active" data-i18n="viewport.species.c1">${escapeHtml(t('viewport.species.c1'))}</button>
              <button type="button" data-species="c2">C₂H₄</button>
              <button type="button" data-species="c3">PAH</button>
              <button type="button" data-species="c4">H₂</button>
              <button type="button" data-species="c5">C₂H₂</button>
              <button type="button" data-species="thiele">Thiele Φ</button>
            </div>
            <div class="sub-tabs" id="em-subbar" hidden>
              <button type="button" data-em="b" class="active" data-i18n="viewport.em.b">${escapeHtml(t('viewport.em.b'))}</button>
              <button type="button" data-em="j" data-i18n="viewport.em.j">${escapeHtml(t('viewport.em.j'))}</button>
              <button type="button" data-em="q" data-i18n="viewport.em.q">${escapeHtml(t('viewport.em.q'))}</button>
            </div>
          </div>
          </details>
        </div>

        <div class="viewport-wrap" id="field-panel" role="tabpanel">
          <div id="viewport" role="group" data-i18n-aria="viewport.canvasAria" aria-label="${escapeHtml(t('viewport.canvasAria'))}" aria-describedby="furnace-dimensions scene-loading legend"></div>
          <div id="placement-banner" class="placement-banner glass" hidden>
            <span id="placement-instruction" role="status"></span>
            <button id="cancel-placement" type="button" class="text-button" data-i18n="viewport.cancelPlacement">${escapeHtml(t('viewport.cancelPlacement'))}</button>
          </div>
          <div class="furnace-label">
            <span id="furnace-dimensions">Ø ${config.diameter} × ${config.height} mm</span>
            <small id="scene-loading"></small>
          </div>
          <div id="probe-hud" class="probe-hud glass" hidden></div>
        </div>

        <div class="bottom-dock glass">
          <div class="legend" id="legend">
            <span id="legend-title">${escapeHtml(t('viewport.legendDefault'))}</span>
            <div class="color-scale" id="legend-scale"></div>
            <div class="legend-ticks"><span id="legend-min">0.20</span><span id="legend-mid">1.05</span><span id="legend-max">1.90</span></div>
          </div>
          <div class="run-command">
            <div class="run-copy">
              <span id="calculation-status" role="status">${escapeHtml(t('main.statusReady'))}</span>
              <small class="viewer-hint" data-i18n="viewport.hintControls">${escapeHtml(t('viewport.hintControls'))}</small>
            </div>
            <div class="progress-wrap" id="progress-wrap" hidden><div class="progress-fill" id="progress-fill"></div></div>
            <div class="run-actions">
              <button class="button primary-action" id="run-simulation" type="button" data-i18n-title="viewport.runSimTitle" title="${escapeHtml(t('viewport.runSimTitle'))}" aria-keyshortcuts="Control+Enter Meta+Enter">${icon('play')}<span data-i18n="viewport.runSim">${escapeHtml(t('viewport.runSim'))}</span></button>
              <button class="button cancel-action" id="cancel-simulation" type="button" hidden>${icon('stop')}<span data-i18n="viewport.cancel">${escapeHtml(t('viewport.cancel'))}</span></button>
            </div>
          </div>
          <p id="form-error" class="form-error" role="alert" hidden></p>
          <div class="playback">
            <button id="play" class="play-button" type="button" aria-label="${escapeHtml(t('viewport.playAria'))}">${icon('play')}</button>
            <div class="time-slider">
              <input id="timeline" data-i18n-aria="viewport.timelineAria" aria-label="${escapeHtml(t('viewport.timelineAria'))}" aria-describedby="current-time playback-stage" type="range" min="0" max="60" value="0" step="1" />
              <div><span>0 h</span><span id="timeline-end">${config.hours} h</span></div>
            </div>
            <div class="time-readout"><strong id="current-time">0.0</strong><span id="playback-stage">${escapeHtml(t('viewport.stageUnrun'))}</span></div>
          </div>
        </div>
      </section>

      <aside id="results-panel" class="results-dock sidebar-panel" aria-labelledby="results-heading" hidden>
        <div class="panel-heading">
          <div><h2 id="results-heading" data-i18n="results.heading">${escapeHtml(t('results.heading'))}</h2><small id="result-meta">${escapeHtml(t('results.metaWaiting'))}</small></div>
          <button id="close-results" class="icon-button" type="button" data-i18n-title="results.close" data-i18n-aria="results.close" title="${escapeHtml(t('results.close'))}" aria-label="${escapeHtml(t('results.close'))}">${icon('close')}</button>
        </div>

        <section class="metrics" data-i18n-aria="results.metricsAria" aria-label="${escapeHtml(t('results.metricsAria'))}">
          <article class="metric"><span data-i18n="results.metricDensity">${escapeHtml(t('results.metricDensity'))}</span><div><strong id="metric-density">—</strong><small>g/cm³</small></div><p id="density-change"></p></article>
          <article class="metric"><span data-i18n="results.metricUniformity">${escapeHtml(t('results.metricUniformity'))}</span><div><strong id="metric-uniformity">—</strong><small>%</small></div></article>
          <article class="metric"><span data-i18n="results.metricGain">${escapeHtml(t('results.metricGain'))}</span><div><strong id="metric-gain">—</strong><small>g</small></div><p id="mass-description"></p></article>
          <article class="metric"><span data-i18n="results.metricPorosity">${escapeHtml(t('results.metricPorosity'))}</span><div><strong id="metric-porosity">—</strong><small>%</small></div></article>
        </section>

        <details class="diagnostics-details" open>
          <summary data-i18n="results.diagSummary">${escapeHtml(t('results.diagSummary'))}</summary>
          <div class="diag-strip" id="diag-strip">
            <div><span data-i18n="results.diagDp">${escapeHtml(t('results.diagDp'))}</span><strong id="diag-dp">--</strong></div>
            <div><span data-i18n="results.diagEff">${escapeHtml(t('results.diagEff'))}</span><strong id="diag-eff">--</strong></div>
            <div><span data-i18n="results.diagCrust">${escapeHtml(t('results.diagCrust'))}</span><strong id="diag-crust">--</strong></div>
            <div><span data-i18n="results.diagThiele">${escapeHtml(t('results.diagThiele'))}</span><strong id="diag-thiele">--</strong></div>
            <div><span data-i18n="results.diagDt">${escapeHtml(t('results.diagDt'))}</span><strong id="diag-dt">--</strong></div>
            <div><span data-i18n="results.diagPower">${escapeHtml(t('results.diagPower'))}</span><strong id="diag-power">--</strong></div>
          </div>
          <div id="diag-convergence" class="diag-convergence">${escapeHtml(t('results.diagWaiting'))}</div>
        </details>

        <div class="results-heading">
          <div class="result-tabs" role="tablist" data-i18n-aria="results.tabsAria" aria-label="${escapeHtml(t('results.tabsAria'))}" id="result-tabs">
            <button type="button" role="tab" data-result="trend" class="active" aria-selected="true" data-i18n="results.tab.trend">${escapeHtml(t('results.tab.trend'))}</button>
            <button type="button" role="tab" data-result="layers" aria-selected="false" data-i18n="results.tab.layers">${escapeHtml(t('results.tab.layers'))}</button>
            <button type="button" role="tab" data-result="profile" aria-selected="false" data-i18n="results.tab.profile">${escapeHtml(t('results.tab.profile'))}</button>
            <button type="button" role="tab" data-result="sensors" aria-selected="false" data-i18n="results.tab.sensors">${escapeHtml(t('results.tab.sensors'))}</button>
            <button type="button" role="tab" data-result="sweep" aria-selected="false" data-i18n="results.tab.sweep">${escapeHtml(t('results.tab.sweep'))}</button>
            <button type="button" role="tab" data-result="calibration" aria-selected="false" data-i18n="results.tab.calibration" data-i18n-title="results.tab.calibrationTitle" title="${escapeHtml(t('results.tab.calibrationTitle'))}">${escapeHtml(t('results.tab.calibration'))}</button>
            <button type="button" role="tab" data-result="compare" aria-selected="false"><span data-i18n="results.tab.compare">${escapeHtml(t('results.tab.compare'))}</span><span id="comparison-count"></span></button>
            <button type="button" role="tab" data-result="studies" aria-selected="false" data-i18n="results.tab.studies" data-i18n-title="results.tab.studiesTitle" title="${escapeHtml(t('results.tab.studiesTitle'))}">${escapeHtml(t('results.tab.studies'))}</button>
          </div>
        </div>
        <div id="results-content" role="tabpanel" tabindex="0"></div>
        <div class="export-actions" role="group" data-i18n-aria="results.exportAria" aria-label="${escapeHtml(t('results.exportAria'))}">
          <button id="export-csv" class="text-button" type="button" data-i18n-title="results.exportCsvTitle" title="${escapeHtml(t('results.exportCsvTitle'))}">${icon('download')} CSV</button>
          <button id="export-vtu" class="text-button" type="button" data-i18n-title="results.exportVtuTitle" title="${escapeHtml(t('results.exportVtuTitle'))}">VTU</button>
          <button id="print-report" class="text-button" type="button" data-i18n-title="results.exportPdfTitle" title="${escapeHtml(t('results.exportPdfTitle'))}">PDF</button>
          <button id="word-report" class="text-button" type="button" data-i18n-title="results.exportWordTitle" title="${escapeHtml(t('results.exportWordTitle'))}">Word</button>
          <button id="export-report" class="text-button" type="button" data-i18n-title="results.exportReportTitle" title="${escapeHtml(t('results.exportReportTitle'))}">${icon('file')} <span data-i18n="results.exportReport">${escapeHtml(t('results.exportReport'))}</span></button>
        </div>
        <button id="model-info-footer" class="model-note text-button" type="button">${icon('info')} <span data-i18n="results.modelNote">${escapeHtml(t('results.modelNote'))}</span></button>
      </aside>
    </main>

    <input type="file" id="file-input" accept=".json,application/json" hidden />
    <div id="toast" class="toast" role="status" hidden></div>

    <dialog id="jobs-dialog" closedby="any" aria-labelledby="jobs-heading">
      <div class="dialog-heading">
        <div class="jobs-dialog-title">
          <h1 id="jobs-heading" data-i18n="jobs.heading">${escapeHtml(t('jobs.heading'))}</h1>
          <span id="jobs-mode-badge" class="engine-badge">${escapeHtml(t('jobs.checking'))}</span>
        </div>
        <div class="panel-actions">
          <button id="refresh-jobs" class="text-button" type="button" data-i18n="jobs.refresh">${escapeHtml(t('jobs.refresh'))}</button>
          <button id="close-jobs-dialog" class="icon-button" type="button" data-i18n-aria="jobs.closeAria" aria-label="${escapeHtml(t('jobs.closeAria'))}">${icon('close')}</button>
        </div>
      </div>
      <div class="dialog-body jobs-dialog-body">
        <div id="jobs-list" class="jobs-list" aria-live="polite"></div>
      </div>
    </dialog>

    <dialog id="info-dialog" closedby="any" aria-labelledby="model-heading">
      <div class="dialog-heading">
        <h2 id="model-heading" data-i18n="info.heading">${escapeHtml(t('info.heading'))}</h2>
        <button id="close-dialog" class="icon-button" type="button" data-i18n-aria="info.closeAria" aria-label="${escapeHtml(t('info.closeAria'))}">${icon('close')}</button>
      </div>
      <div class="dialog-body">
        <p data-i18n-html="info.introHtml">${t('info.introHtml')}</p>
        <h3 data-i18n="info.s1Title">${escapeHtml(t('info.s1Title'))}</h3>
        <p data-i18n="info.s1Body">${escapeHtml(t('info.s1Body'))}</p>
        <h3 data-i18n="info.s2Title">${escapeHtml(t('info.s2Title'))}</h3>
        <p data-i18n="info.s2Body">${escapeHtml(t('info.s2Body'))}</p>
        <h3 data-i18n="info.s3Title">${escapeHtml(t('info.s3Title'))}</h3>
        <p data-i18n="info.s3Body">${escapeHtml(t('info.s3Body'))}</p>
        <h3 data-i18n="info.s4Title">${escapeHtml(t('info.s4Title'))}</h3>
        <p data-i18n="info.s4Body">${escapeHtml(t('info.s4Body'))}</p>
        <h3 data-i18n="info.s5Title">${escapeHtml(t('info.s5Title'))}</h3>
        <p data-i18n="info.s5Body">${escapeHtml(t('info.s5Body'))}</p>
      </div>
    </dialog>`;
  bindWorkbenchControls();
}

import { LAYOUT_NAMES, PROCESS_RECIPES, type Config, type Layout } from './model';
import { element, escapeHtml, icon } from './ui/dom';
import {
  kineticsModelOptions,
  microstructureModelOptions,
  siteModelOptions,
} from './ui/acceptance';

function numeric(
  config: Config,
  label: string,
  name: keyof Config,
  unit: string,
  min: number,
  max: number,
  step: number | 'any' = 1,
  title = '',
): string {
  const raw = config[name];
  const valueAttr = raw == null ? '' : String(raw);
  return `<label class="field"${title ? ` title="${escapeHtml(title)}"` : ''}><span>${label}<small>${unit}</small></span><input name="${name}" type="number" min="${min}" max="${max}" step="${step}" value="${valueAttr}" required /></label>`;
}

function select(config: Config, label: string, name: keyof Config, options: [string, string][], id = ''): string {
  return `<label class="field"><span>${label}</span><select${id ? ` id="${id}"` : ''} name="${name}">${options
    .map(([value, text]) => `<option value="${value}" ${config[name] === value ? 'selected' : ''}>${text}</option>`)
    .join('')}</select></label>`;
}

function advancedBlock(title: string, body: string, hint = '', id = '', open = false): string {
  return `<details class="advanced-block"${id ? ` id="${id}"` : ''}${open ? ' open' : ''}>
    <summary><span>${title}</span>${hint ? `<small>${hint}</small>` : ''}</summary>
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
      }"><span class="layout-drawing ${drawing}" aria-hidden="true">${marks}</span>${name}</button>`;
    })
    .join('');

  const furnace = `<div class="subsection-title">炉体尺寸</div>
    <div class="segmented furnace-presets" role="group" aria-label="炉体尺寸预设">
      <button type="button" data-size="400,600">小型</button>
      <button type="button" class="active" data-size="600,900">中型</button>
      <button type="button" data-size="900,1400">大型</button>
    </div>
    <div class="field-grid">
      ${numeric(config, '内径', 'diameter', 'mm', 200, 1400)}
      ${numeric(config, '有效高度', 'height', 'mm', 300, 2000)}
    </div>`;

  const basic = `<div class="subsection-title">碳毡排布构型</div>
    <div class="layout-options" role="group" aria-label="碳毡排布">${choices}</div>
    <input type="hidden" name="layout" value="${config.layout}"/>
    <div class="field-grid">
      ${numeric(config, '层数', 'layers', '层', 1, 12)}
      ${numeric(config, '层间距', 'gap', 'mm', 5, 100)}
      ${numeric(config, '碳毡/筒壁厚度', 'thickness', 'mm', 10, 80)}
      ${numeric(config, '装填外径占比', 'loadingDiameter', '%', 55, 92)}
      ${numeric(config, '竖直圆筒高度', 'tubeHeight', 'mm', 100, 1600)}
      ${numeric(config, '中心气道直径比', 'bore', '%', 10, 60)}
      ${numeric(config, '同心分环数', 'rings', '环', 2, 5)}
      ${numeric(config, '通道宽度比例', 'channels', '%', 5, 40)}
      ${numeric(config, '料架行数', 'rows', '行', 2, 4)}
      ${numeric(config, '料架列数', 'columns', '列', 2, 4)}
      ${numeric(config, '隔层横向错位', 'stagger', '%', 0, 50)}
    </div>
    <p class="field-hint loading-summary" id="loading-summary"></p>`;

  const material = `<div class="field-grid">
    ${numeric(config, '初始密度', 'initialDensity', 'g/cm³', 0.1, 0.6, 0.01)}
    ${numeric(config, '纤维骨架密度', 'fiberDensity', 'g/cm³', 1.5, 2.3, 0.01)}
    ${numeric(config, '热解碳表观密度', 'pyrocarbonDensity', 'g/cm³', 1.4, 2.25, 0.01)}
    ${numeric(config, '纤维半径', 'fiberRadiusUm', 'μm', 2, 15, 0.1)}
    ${numeric(config, '孔径对数标准差（0 为单孔径）', 'poreDiameterLogStd', 'ln', 0, 1.5, 'any')}
    ${numeric(config, '横向渗透率', 'permeabilityRadial', '倍', 0.05, 10, 'any')}
    ${numeric(config, '炉轴向渗透率', 'permeabilityAxial', '倍', 0.05, 10, 'any')}
    ${numeric(config, '横向扩散率', 'diffusivityRadial', '倍', 0.05, 3, 'any')}
    ${numeric(config, '炉轴向扩散率', 'diffusivityAxial', '倍', 0.05, 3, 'any')}
  </div>`;

  return `${furnace}${basic}${advancedBlock('碳毡微结构与各向异性', material, '孔隙率 / 渗透率')}${advancedBlock('导入预制体几何', stlControls(), 'STL / STEP')}`;
}

function arrangementControls(): string {
  const detailsBody = `<label class="field"><span>名称</span><input id="arrangement-label" maxlength="40" /></label>
    <div class="field-grid arrangement-fields">
      <label class="field"><span>X 位置<small>mm</small></span><input data-arr-field="x" type="number" step="5" /></label>
      <label class="field"><span>Y 位置<small>mm</small></span><input data-arr-field="y" type="number" step="5" /></label>
      <label class="field"><span>Z 位置<small>mm</small></span><input data-arr-field="z" type="number" step="5" /></label>
      <label class="field"><span>绕 Y 旋转<small>°</small></span><input data-arr-field="rotationY" type="number" step="15" /></label>
      <label class="field"><span>外径<small>mm</small></span><input data-arr-field="diameter" type="number" min="1" step="5" /></label>
      <label class="field"><span>内径<small>mm</small></span><input data-arr-field="innerDiameter" type="number" min="0" step="5" /></label>
      <label class="field"><span>宽度<small>mm</small></span><input data-arr-field="width" type="number" min="1" step="5" /></label>
      <label class="field"><span>深度<small>mm</small></span><input data-arr-field="depth" type="number" min="1" step="5" /></label>
      <label class="field"><span>厚度<small>mm</small></span><input data-arr-field="thickness" type="number" min="1" step="2" /></label>
      <label class="field"><span>高度<small>mm</small></span><input data-arr-field="height" type="number" min="1" step="5" /></label>
      <label class="field"><span>辐条数</span><input data-arr-field="spokes" type="number" min="1" max="64" step="1" /></label>
      <label class="field"><span>格栅条宽<small>mm</small></span><input data-arr-field="barWidth" type="number" min="1" step="1" /></label>
    </div>
    ${placementControls('object')}`;

  return `<div id="arrangement-editor" class="arrangement-editor">
    <div class="spatial-quick-row">
      <label class="field"><span>当前选中构件</span><select id="arrangement-object"></select></label>
    </div>
    <div class="spatial-controls">
      <label class="field"><span>新增构件</span><select id="arrangement-type">
        <option value="tray">圆形格栅</option>
        <option value="baffle">中心开口挡板</option>
        <option value="post">石墨立柱</option>
      </select></label>
      <div class="study-actions">
        <button class="text-button" id="arrangement-add" type="button">添加</button>
        <button class="text-button" id="arrangement-copy" type="button">复制</button>
        <button class="text-button" id="arrangement-remove" type="button">移除</button>
        <button class="text-button" id="arrangement-reset" type="button">重建</button>
      </div>
    </div>
    <p class="field-hint" id="arrangement-issues"></p>
    ${advancedBlock('精确坐标与尺寸', detailsBody, 'X/Y/Z · 旋转 · 尺寸', 'spatial-object-details')}
  </div>`;
}

function placementControls(target: 'object' | 'sensor'): string {
  return `<div class="spatial-placement-controls">
    <label class="field"><span>选点平面</span><select id="${target}-placement-plane">
      <option value="y">XZ · 保持高度 Y</option>
      <option value="z">XY · 保持深度 Z</option>
      <option value="x">ZY · 保持横向 X</option>
    </select></label>
    <button class="text-button" type="button" data-place="${target}">在视口选点</button>
  </div>`;
}

function stlControls(): string {
  const formats = import.meta.env.MODE === 'offline' ? 'STL' : 'STL / STEP';
  return `<div class="field-grid"><label class="field"><span>STL 长度单位</span><select id="stl-unit"><option value="1">毫米</option><option value="10">厘米</option><option value="1000">米</option></select></label>
    <label class="field"><span>文件竖直方向</span><select id="stl-up"><option value="z">Z 轴</option><option value="y">Y 轴</option></select></label></div>
    <div class="study-actions"><button type="button" class="text-button" id="import-stl">导入 ${formats}</button>
    <button type="button" class="text-button" id="remove-stl" hidden>恢复预设装填</button>
    <input type="file" id="stl-file" accept="${formats === 'STL' ? '.stl' : '.stl,.step,.stp'}" hidden></div>
    <p class="field-hint" id="stl-status" aria-live="polite"></p>`;
}

function processControls(config: Config): string {
  const recipe = `<label class="field prominent-field">
      <span>快速预设工况</span>
      <select id="process-recipe">
        <option value="">自定义工况</option>
        ${PROCESS_RECIPES.map(r => `<option value="${escapeHtml(r.id)}" title="${escapeHtml(r.description)}">${escapeHtml(r.name)}</option>`).join('')}
      </select>
    </label>`;

  const core = `<div class="subsection-title">核心工艺窗口</div>
    <div class="field-grid two-emphasis">
      ${numeric(config, '炉控温度', 'temperature', '°C', 800, 1300, 'any')}
      ${numeric(config, '保温时长', 'hours', 'h', 0, 500, 'any')}
      ${numeric(config, '绝对压力', 'pressure', 'kPa', 1, 100, 'any')}
      ${numeric(config, '标准总流量', 'flow', 'SLM', 0.1, 100, 'any', '标准总流量 SLM（273.15 K / 101.325 kPa）')}
      ${numeric(config, '入口速度', 'inletVelocityMs', 'm/s', 0.0001, 50, 'any', '给定入口速度（与标准总流量 SLM 互斥）')}
    </div>
    ${select(config, '入口边界控制', 'inletControlMode', [
      ['flow', '给定标准流量 SLM（默认）'],
      ['velocity', '给定入口速度 m/s（互斥）'],
    ], 'inlet-control-mode')}
    <div class="field-grid" id="inlet-velocity-basis-fields"${config.inletControlMode === 'velocity' ? '' : ' hidden'}>
      ${select(config, '速度温度基准', 'inletVelocityTemperatureBasis', [
        ['hot-setpoint', '热态设定温度'],
        ['inlet', '实际入口温度'],
      ], 'inlet-velocity-temp-basis')}
      ${select(config, '速度面积基准', 'inletAreaBasis', [
        ['open-grid', '网格自由开口面积'],
        ['nominal', '名义几何面积'],
      ], 'inlet-area-basis')}
    </div>
    <p class="field-hint" id="inlet-control-hint">标准总流量 SLM（273.15 K / 101.325 kPa）；流量与入口速度互斥，不可同时强制指定。</p>
    <div class="field-grid unit-controls">
      <label class="toolbar-select">压力单位 <select id="pressure-unit"><option>kPa</option><option>Pa</option><option>Torr</option></select></label>
      <label class="toolbar-select" id="flow-unit-wrap">流量单位 <select id="flow-unit"><option>SLM</option><option>sccm</option></select></label>
    </div>`;

  const gas = `<div class="subsection-title">前驱体与气氛</div>
    <div class="field-grid">
      ${select(config, '碳源气体', 'gas', [['methane', '甲烷 CH₄'], ['propane', '丙烷 C₃H₈'], ['argon', '氩气 Ar（惰性）']])}
      ${select(config, '载气 / 稀释气', 'carrier', [['nitrogen', '氮气 N₂'], ['hydrogen', '氢气 H₂'], ['argon', '氩气 Ar']])}
      ${numeric(config, '碳源体积分数', 'fraction', '%', 0, 100)}
      ${numeric(config, '气氛水分', 'humidityPpm', 'ppm', 0, 5000)}
    </div>
    <p class="field-hint" id="literature-window" aria-live="polite"></p>`;

  const heating = `<div class="subsection-title">加热方式</div>
    ${select(config, '加热模式', 'heatingMode', [['resistance', '电阻加热管'], ['induction', '感应加热'], ['ecvi', '直接通电 E-CVI']])}
    <div class="field-grid">
      ${numeric(config, '线圈电流', 'coilCurrent', 'A', 0, 1200)}
      ${numeric(config, '线圈频率', 'coilFrequency', 'kHz', 1, 100)}
      ${numeric(config, '电极电流', 'electrodeCurrent', 'A', 0, 500)}
    </div>`;

  const schedule = `<div id="process-segments"></div>
    <button class="text-button" type="button" id="add-process-segment">添加工艺段</button>`;

  const mechanism = `<div class="study-actions"><button type="button" class="text-button" id="import-mechanism">导入 YAML</button>
      <button type="button" class="text-button" id="remove-mechanism" hidden>恢复内置机理</button>
      <input type="file" id="mechanism-file" accept=".yaml,.yml" hidden></div>
    <p class="field-hint" id="mechanism-status" role="status"></p>`;

  return `${recipe}${core}${gas}${heating}${advancedBlock('多周期 / 工艺时间表', schedule, '升温 / 翻转 / 去积碳')}${advancedBlock('自定义气相反应机理', mechanism, 'Cantera YAML')}`;
}

function spatialControls(config: Config): string {
  const coords = (port: 'inlet' | 'outlet') => `
    <div class="field-grid">
      ${numeric(config, 'X 坐标', `${port}X`, 'mm', -700, 700, 'any')}
      ${numeric(config, 'Y 坐标', `${port}Y`, 'mm', -1000, 1000, 'any')}
      ${numeric(config, 'Z 坐标', `${port}Z`, 'mm', -700, 700, 'any')}
      ${numeric(config, '开口尺寸', `${port}OpeningMm`, 'mm', 0, 700, 'any')}
    </div>
    <div class="study-actions">
      <button class="text-button" type="button" data-place="${port}">在对应炉面选点</button>
      <button class="text-button" type="button" data-center-port="${port}">回到中央</button>
    </div>`;

  const routeCards = [
    ['bottom', '底进顶出', '↑'],
    ['top', '顶进底出', '↓'],
    ['side', '左进右出', '→'],
  ].map(([val, label, arrow]) =>
    `<button type="button" class="route-card${config.route === val ? ' active' : ''}" data-route-choice="${val}"><strong>${arrow}</strong><span>${label}</span></button>`,
  ).join('');

  const portCoordsBlock = `<fieldset class="spatial-port"><legend>进气口</legend>${coords('inlet')}</fieldset>
    <fieldset class="spatial-port"><legend>出气口</legend>${coords('outlet')}</fieldset>`;

  const sensorCoordsBlock = `<div id="sensor-position">
      <label class="field"><span>名称</span><input id="sensor-label" maxlength="24" /></label>
      <div class="field-grid">
        ${(['x', 'y', 'z'] as const).map(axis => `<label class="field"><span>${axis.toUpperCase()} 坐标 <small>mm</small></span><input id="sensor-${axis}" type="number" step="any" /></label>`).join('')}
      </div>
      ${placementControls('sensor')}
    </div>`;

  return `<div id="spatial-editor">
    <div class="spatial-toolbar">
      <div class="spatial-tabs" role="group" aria-label="布置对象类型">
        <button type="button" data-spatial-tab="objects" aria-pressed="true">炉内构件</button>
        <button type="button" data-spatial-tab="ports" aria-pressed="false">进出气口</button>
        <button type="button" data-spatial-tab="sensors" aria-pressed="false">传感器</button>
      </div>
      <button type="button" id="toggle-3d-gizmo" class="text-button gizmo-toggle" aria-pressed="true" title="在三维视口中直接拖拽当前选中对象">3D 手柄</button>
    </div>
    <div id="spatial-blueprint" class="spatial-blueprint"></div>
    <div data-spatial-pane="objects">${arrangementControls()}</div>
    <div data-spatial-pane="ports" hidden>
      <div class="route-cards" role="group" aria-label="进出气流向">${routeCards}</div>
      <div class="field-visually-hidden">${select(config, '炉面组合', 'route', [['bottom', '底部进气 → 顶部出气'], ['top', '顶部进气 → 底部出气'], ['side', '左侧进气 → 右侧出气']])}</div>
      <div class="port-quick-bar">
        <div class="segmented" role="group" aria-label="当前编辑端口">
          <button type="button" data-active-port="inlet" class="active">进气口</button>
          <button type="button" data-active-port="outlet">出气口</button>
        </div>
        <button class="text-button" type="button" id="center-active-port">居中</button>
      </div>
      <label class="field port-opening-slider">
        <span>当前端口开口 <small id="active-port-opening-val">自动</small></span>
        <input type="range" id="active-port-opening-slider" min="0" max="240" step="5" value="0" />
      </label>
      <p id="port-placement-hint" class="field-hint" role="status"></p>
      ${advancedBlock('精确端口坐标', portCoordsBlock, 'X/Y/Z · 开口尺寸', 'spatial-port-details')}
    </div>
    <div data-spatial-pane="sensors" hidden>
      <div class="field-grid">
        ${select(config, '布点方案', 'sensorLayout', [['none', '不启用'], ['wall', '炉壁三点'], ['load', '装填芯部'], ['distributed', '壁面 + 芯部六点'], ['custom', '旧工况三点'], ['points', '自定义测点']])}
        ${numeric(config, '测量不确定度', 'sensorAccuracy', '%', 0.1, 10, 0.1)}
      </div>
      <div class="study-actions">
        <button class="text-button" id="sensor-customize" type="button">编辑当前布点</button>
        <button class="text-button" id="sensor-add" type="button">新增测点</button>
        <button class="text-button" id="sensor-remove" type="button">移除选中点</button>
      </div>
      <label class="field"><span>当前选中测点</span><select id="sensor-point"></select></label>
      <p id="sensor-placement-hint" class="field-hint" role="status"></p>
      ${advancedBlock('精确测点坐标', sensorCoordsBlock, 'X/Y/Z · 名称', 'spatial-sensor-details')}
    </div>
  </div>`;
}

function solverControls(config: Config): string {
  const core = `<div class="subsection-title">双引擎求解架构</div>
    <div class="field-grid">
      ${select(config, '求解引擎', 'solverEngine', [['python-fvm', 'Python FVM (秒级快算)'], ['openfoam-cantera', 'OpenFOAM + Cantera (生产3D)']])}
      ${select(config, '求解维度', 'solverMode', [['auto', '自动 (2D-RZ / 3D)'], ['axisymmetric', '2D 轴对称 FVM'], ['3d', '全三维 FVM']])}
      ${select(config, '网格密度', 'gridResolution', [['fast', '快速 (粗网)'], ['standard', '均衡 (推荐)'], ['fine', '精细 (高分辨)']])}
      ${select(config, '增密耦合', 'couplingMode', [['coupled', '双向耦合'], ['two-scale', '两尺度 · 恒定工况平板']])}
      <label class="field"><span>任务执行</span><select id="run-location"><option value="connected">实时求解</option><option value="background">后台作业</option></select></label>
      ${numeric(config, '双向耦合步数', 'macroSteps', '步', 2, 16, 1)}
    </div>
    <p class="field-hint" id="openfoam-status" aria-live="polite">检测 OpenFOAM 生产引擎状态...</p>
    <div class="study-actions">
      <button type="button" class="text-button" id="export-openfoam-case">导出 OpenFOAM + Cantera 算例包</button>
    </div>`;

  const speciesConvergence = `<div class="subsection-title">组分非线性收敛（Python FVM）</div>
    <div class="field-grid">
      ${select(config, '组分收敛策略', 'speciesConvergenceMode', [
        ['fixed', '固定迭代（默认）'],
        ['adaptive', '非线性自适应（试算）'],
      ], 'species-convergence-mode')}
      ${numeric(config, '相对容差 rtol', 'speciesRtol', '—', 1e-6, 0.1, 'any')}
      ${numeric(config, '最大迭代上限', 'speciesMaxIterations', '次', 2, 128, 1)}
      ${numeric(config, '滞后欠松弛 ω（推荐 0.7）', 'speciesRelaxation', '—', 0.2, 1, 'any')}
    </div>
    <p class="field-hint" id="species-convergence-hint">默认固定迭代保持既有基线一致；自适应模式仅支持 Python FVM 内置机理，不计入固定验收。</p>`;

  const production = `<div class="field-grid">
      ${numeric(config, 'MPI 并行核数', 'openfoamParallelProcs', '核', 1, 64, 1)}
      ${numeric(config, '目标网格单元数', 'openfoamMeshTargetCells', '格', 10000, 5000000, 10000)}
      ${select(config, '流动湍流模型', 'openfoamTurbulence', [['laminar', '层流 (Laminar)'], ['kOmegaSST', 'k-ω SST 湍流']])}
      ${select(config, '纤维取向张量', 'fiberOrientation', [['isotropic', '各向同性'], ['planar-xy', '平面铺层 (XZ/针刺)'], ['axial-y', '轴向纤维 (Y)'], ['cylindrical-radial', '缠绕圆筒 (R/θ/Y)']])}
      ${select(config, '辐射模型', 'radiationModel', [['auto', '随引擎自动'], ['p1', 'P1 扩散辐射'], ['surface', '3D 漫灰面辐射'], ['fvDOM', 'fvDOM 离散坐标 (OpenFOAM)']])}
      ${numeric(config, 'Forchheimer 阻力', 'forchheimerBeta', '1/m', 0, 10000, 'any')}
    </div>
    <p class="field-hint" id="fiber-orientation-hint">纤维取向张量在 OpenFOAM 导出中生效；在 Python FVM 中当微结构模型选择非 legacy（M3 试算）时驱动方向性扩散/渗透张量（legacy 模式下保持各向同性）。</p>
    <div class="study-actions">
      <label class="checkbox-inline"><input type="checkbox" name="em3dEnabled" ${config.em3dEnabled ? 'checked' : ''} /> 启用 3D 电磁/Elmer 耦合</label>
      <label class="checkbox-inline"><input type="checkbox" name="computeMechanics" ${config.computeMechanics ? 'checked' : ''} /> 附带残余应力与翘曲分析</label>
      <label class="checkbox-inline"><input type="checkbox" name="adaptiveTimeStepping" ${config.adaptiveTimeStepping ? 'checked' : ''} /> 自适应宏观步长</label>
      <label class="checkbox-inline"><input type="checkbox" name="includeReactionEnthalpy" ${config.includeReactionEnthalpy ? 'checked' : ''} /> 计入裂解反应焓</label>
    </div>`;

  const physics = `<div class="field-grid">
      ${numeric(config, '沉积动力学系数', 'kineticScale', '×', 0.02, 50, 'any')}
      ${numeric(config, '表面活化能倍率', 'surfaceActivationScale', '×', 0.5, 1.5, 'any')}
      ${numeric(config, '氢抑制系数', 'hydrogenInhibitionScale', '×', 0.1, 10, 'any')}
      ${numeric(config, '重力加速度', 'gravity', 'm/s²', 0, 20, 0.01)}
      ${numeric(config, '炉壁保温传热系数', 'wallInsulationU', 'W/m²K', 0.5, 80, 0.5)}
    </div>
    <div class="study-actions">
      <label class="checkbox-inline"><input type="checkbox" name="textureDensityCoupling" ${config.textureDensityCoupling ? 'checked' : ''} /> 热解碳织构-密度耦合</label>
    </div>
    <label class="field"><span>微结构传输模型（M3 试算）</span>
      <select id="microstructure-model" name="microstructureModel">${microstructureModelOptions(config.microstructureModel)}</select>
    </label>
    <label class="field"><span>反应动力学模型（M3 试算）</span>
      <select id="kinetics-model" name="kineticsModel">${kineticsModelOptions(config.kineticsModel)}</select>
    </label>
    <p class="field-hint" id="m3-physics-hint">M3 微结构与动力学试算仅支持 Python FVM 双向耦合，不计入 CVI-7/1 固定验收；其中动力学试算仅支持内置甲烷机理，并与下方旧版「乙烯表面反应（氢气双位点）」互斥（切换时自动复位）。微结构非 legacy 时，「纤维取向张量」在 Python FVM 中驱动方向性扩散与渗透张量。</p>
    <label class="field"><span>乙烯表面反应</span>
      <select name="hydrogenSiteSaturation">${siteModelOptions(config.hydrogenSiteSaturation)}</select>
    </label>
    <p class="field-hint">两种试算仅支持内置甲烷机理，不叠加织构耦合，且与 M3 动力学试算互斥。局部模型也计入反应生成的氢气。文献数据参与开发，未经独立验证。</p>
    ${select(config, 'FVM 辐射模式', 'radiationMode', [['default', '随求解维度自动'], ['surface', '面对面辐射 (3D)']])}
    <input type="hidden" name="kineticScaleSource" value="${config.kineticScaleSource}"/><input type="hidden" name="kineticScaleModelVersion" value="${config.kineticScaleModelVersion}"/>`;

  return `${core}${speciesConvergence}${advancedBlock('生产级 3D / OpenFOAM 参数', production, 'MPI / DOM / 张量 / 力学')}${advancedBlock('动力学标定、浮力与辐射', physics, '标定系数 / M3 试算 / 3D 辐射')}`;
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
  element('#app').innerHTML = `
    <main class="workbench results-collapsed" aria-label="碳毡增密多物理场实验室">
      <header class="topbar">
        <div class="brand">
          <span class="brand-mark">${icon('cube')}</span>
          <strong>CVI Lab <span class="brand-title">碳毡增密实验室</span></strong>
          <span id="engine-badge" class="engine-badge" role="status">检测后端...</span>
        </div>
        <div class="top-actions">
          <button class="button" id="toggle-settings" type="button" aria-controls="settings-panel" aria-expanded="true">${icon('settings')}<span>工况</span></button>
          <button class="button" id="toggle-results" type="button" aria-controls="results-panel" aria-expanded="false">${icon('chart')}<span>结果</span></button>
          <button class="button" id="open-jobs" type="button" title="查看后台仿真任务与历史结果">${icon('jobs')}<span>任务</span><span id="jobs-badge" class="jobs-badge" hidden>0</span></button>
          <div id="auth-slot" class="auth-slot"></div>
          <button class="icon-button" id="model-info" type="button" aria-label="机理说明" title="多物理场耦合方程说明">${icon('info')}</button>
        </div>
      </header>

      <aside id="settings-panel" class="config-panel sidebar-panel" aria-labelledby="settings-heading">
        <div class="config-header">
          <div class="panel-heading">
            <div><h2 id="settings-heading">工况配置</h2></div>
            <div class="panel-actions">
              <button id="import" class="icon-button" type="button" title="导入工况" aria-label="导入工况">${icon('upload')}</button>
              <button id="export-config" class="icon-button" type="button" title="保存工况" aria-label="保存工况">${icon('download')}</button>
              <button id="defaults" class="icon-button" type="button" title="恢复默认" aria-label="恢复默认">${icon('reset')}</button>
              <button id="close-settings" class="icon-button" type="button" title="收起工况" aria-label="收起工况">${icon('close')}</button>
            </div>
          </div>
          <div class="config-tablist" role="tablist" aria-label="工况配置主步骤">
            <button type="button" role="tab" id="config-tab-process" aria-controls="config-panel-process" aria-selected="true" tabindex="0" data-config-tab="process"><span class="tab-step-num" aria-hidden="true">1</span><span class="tab-step-label">工艺</span></button>
            <button type="button" role="tab" id="config-tab-loading" aria-controls="config-panel-loading" aria-selected="false" tabindex="-1" data-config-tab="loading"><span class="tab-step-num" aria-hidden="true">2</span><span class="tab-step-label">装填</span></button>
            <button type="button" role="tab" id="config-tab-spatial" aria-controls="config-panel-spatial" aria-selected="false" tabindex="-1" data-config-tab="spatial"><span class="tab-step-num" aria-hidden="true">3</span><span class="tab-step-label">布置</span></button>
            <button type="button" role="tab" id="config-tab-solver" aria-controls="config-panel-solver" aria-selected="false" tabindex="-1" data-config-tab="solver"><span class="tab-step-num" aria-hidden="true">4</span><span class="tab-step-label">求解</span></button>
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

      <section class="viewport-stage" aria-label="三维炉膛工作区">
        <div class="viewer-toolbar glass">
          <div class="view-tabs" role="tablist" aria-label="物理场视图" id="view-tabs">
            <button type="button" role="tab" data-view="density" class="active" aria-selected="true">密度</button>
            <button type="button" role="tab" data-view="porosity" aria-selected="false">孔隙</button>
            <button type="button" role="tab" data-view="temperature" aria-selected="false">热场</button>
            <button type="button" role="tab" data-view="pressure" aria-selected="false">压强</button>
            <button type="button" role="tab" data-view="species" aria-selected="false">组分/Φ</button>
            <button type="button" role="tab" data-view="magnetic" aria-selected="false">电磁</button>
            <button type="button" role="tab" data-view="flow" aria-selected="false">流场</button>
            <button type="button" role="tab" data-view="deposition" aria-selected="false" title="Python FVM · 单位毡体积沉积质量速率">沉积</button>
          </div>
          <div class="viewer-actions" role="group" aria-label="三维视口操作">
            <button id="open-spatial-editor" class="button spatial-shortcut" type="button" aria-controls="settings-panel">${icon('layers')}<span>炉内布置</span></button>
            <select id="camera-preset" aria-label="预设工程视角" title="切换工程视角">
              <option value="iso" selected>等轴</option>
              <option value="front">正视</option>
              <option value="top">俯视</option>
              <option value="side">侧视</option>
            </select>
            <button id="toggle-copper" class="button compact-toggle is-active" type="button" aria-pressed="true" title="显示/隐藏铜管">${icon('coil')}<span>铜管</span></button>
            <button id="cutaway" class="icon-button" type="button" aria-label="切换炉膛剖切截面" title="切换炉膛剖切截面 (C)" aria-keyshortcuts="C" aria-pressed="false">${icon('cut')}</button>
            <button id="reset-camera" class="icon-button" type="button" aria-label="重置视角" title="重置视角 (R)" aria-keyshortcuts="R">${icon('reset')}</button>
            <button id="snapshot" class="icon-button" type="button" aria-label="导出高清 PNG" title="导出高清 PNG">${icon('download')}</button>
          </div>
          <details class="scene-options" id="scene-options">
          <summary>${icon('settings')}<span>显示选项</span></summary>
          <div class="scene-options-content glass" id="scene-subbar">
            <div class="option-group">
              <span class="option-label">渲染</span>
              <div class="segmented mini-seg" id="style-tabs" title="切换科学定量云图或炉膛物理写实渲染">
                <button type="button" data-render-style="scientific" class="active">科学云图</button>
                <button type="button" data-render-style="realistic">真实炉膛</button>
              </div>
            </div>
            <label class="toolbar-select"><span>色带</span><select id="colormap-select">
              <option value="viridis" selected>Viridis</option>
              <option value="turbo">Turbo</option>
              <option value="inferno">Inferno</option>
              <option value="plasma">Plasma</option>
              <option value="magma">Magma</option>
            </select></label>
            <label class="toolbar-select"><span>切片</span><select id="slice-axis">
              <option value="none" selected>无切片</option>
              <option value="xy">XY 纵剖</option>
              <option value="zy">ZY 侧剖</option>
              <option value="xz">XZ 横剖</option>
            </select></label>
            <label class="toolbar-range"><span>位置</span><input id="slice-offset" type="range" min="-0.9" max="0.9" step="0.05" value="0" hidden title="拖动切片平面位置" /></label>
            <label class="toolbar-select"><span>叠加显示</span><select id="diagnostic-overlay">
              <option value="none">无</option>
              <option value="mesh">求解网格中剖</option>
              <option value="pore">封孔边界 (ε ≤ 6%)</option>
              <option value="vectors">速度矢量</option>
            </select></label>
            <div class="option-group">
              <span class="option-label">辅助线</span>
              <button id="toggle-streamlines" class="button compact-toggle is-active" type="button" title="显示/隐藏气流吹扫轨迹与粒子" aria-pressed="true">${icon('wind')}<span>流线</span></button>
              <button id="toggle-sensors" class="button compact-toggle is-active" type="button" title="显示/隐藏三维热电偶探针" aria-pressed="true">${icon('thermometer')}<span>探针</span></button>
            </div>
            <div class="sub-tabs" id="species-subbar" hidden>
              <button type="button" data-species="c1" class="active">前驱体</button>
              <button type="button" data-species="c2">C₂H₄</button>
              <button type="button" data-species="c3">PAH</button>
              <button type="button" data-species="c4">H₂</button>
              <button type="button" data-species="c5">C₂H₂</button>
              <button type="button" data-species="thiele">Thiele Φ</button>
            </div>
            <div class="sub-tabs" id="em-subbar" hidden>
              <button type="button" data-em="b" class="active">磁场 |B|</button>
              <button type="button" data-em="j">电流 |J|</button>
              <button type="button" data-em="q">焦耳热 Q</button>
            </div>
          </div>
          </details>
        </div>

        <div class="viewport-wrap" id="field-panel" role="tabpanel">
          <div id="viewport" role="group" aria-label="碳毡化学气相渗透多物理场三维视口" aria-describedby="furnace-dimensions scene-loading legend"></div>
          <div id="placement-banner" class="placement-banner glass" hidden>
            <span id="placement-instruction" role="status"></span>
            <button id="cancel-placement" type="button" class="text-button">取消选点</button>
          </div>
          <div class="furnace-label">
            <span id="furnace-dimensions">Ø ${config.diameter} × ${config.height} mm</span>
            <small id="scene-loading"></small>
          </div>
          <div id="probe-hud" class="probe-hud glass" hidden></div>
        </div>

        <div class="bottom-dock glass">
          <div class="legend" id="legend">
            <span id="legend-title">体积密度 / g·cm⁻³</span>
            <div class="color-scale" id="legend-scale"></div>
            <div class="legend-ticks"><span id="legend-min">0.20</span><span id="legend-mid">1.05</span><span id="legend-max">1.90</span></div>
          </div>
          <div class="run-command">
            <div class="run-copy">
              <span id="calculation-status" role="status">就绪</span>
              <small class="viewer-hint">拖动旋转 · 滚轮缩放 · R 重置视角</small>
            </div>
            <div class="progress-wrap" id="progress-wrap" hidden><div class="progress-fill" id="progress-fill"></div></div>
            <div class="run-actions">
              <button class="button primary-action" id="run-simulation" type="button" title="运行仿真 (Ctrl / ⌘ + Enter)" aria-keyshortcuts="Control+Enter Meta+Enter">${icon('play')}<span>运行仿真</span></button>
              <button class="button cancel-action" id="cancel-simulation" type="button" hidden>${icon('stop')}<span>中止</span></button>
            </div>
          </div>
          <p id="form-error" class="form-error" role="alert" hidden></p>
          <div class="playback">
            <button id="play" class="play-button" type="button" aria-label="播放时间演化">${icon('play')}</button>
            <div class="time-slider">
              <input id="timeline" aria-label="保温时间轴" aria-describedby="current-time playback-stage" type="range" min="0" max="60" value="0" step="1" />
              <div><span>0 h</span><span id="timeline-end">${config.hours} h</span></div>
            </div>
            <div class="time-readout"><strong id="current-time">0.0</strong><span id="playback-stage">h / 未运行</span></div>
          </div>
        </div>
      </section>

      <aside id="results-panel" class="results-dock sidebar-panel" aria-labelledby="results-heading" hidden>
        <div class="panel-heading">
          <div><h2 id="results-heading">结果与诊断</h2><small id="result-meta">等待求解</small></div>
          <button id="close-results" class="icon-button" type="button" title="收起结果" aria-label="收起结果">${icon('close')}</button>
        </div>

        <section class="metrics" aria-label="当前时刻关键指标">
          <article class="metric"><span>平均体积密度</span><div><strong id="metric-density">—</strong><small>g/cm³</small></div><p id="density-change"></p></article>
          <article class="metric"><span>致密均匀性</span><div><strong id="metric-uniformity">—</strong><small>%</small></div></article>
          <article class="metric"><span>累计沉积碳</span><div><strong id="metric-gain">—</strong><small>g</small></div><p id="mass-description"></p></article>
          <article class="metric"><span>剩余开孔率</span><div><strong id="metric-porosity">—</strong><small>%</small></div></article>
        </section>

        <details class="diagnostics-details" open>
          <summary>收敛与传输诊断</summary>
          <div class="diag-strip" id="diag-strip">
            <div><span>压降 ΔP</span><strong id="diag-dp">--</strong></div>
            <div><span>碳利用率</span><strong id="diag-eff">--</strong></div>
            <div><span>结壳比</span><strong id="diag-crust">--</strong></div>
            <div><span>均值 Φ</span><strong id="diag-thiele">--</strong></div>
            <div><span>热场 ΔT</span><strong id="diag-dt">--</strong></div>
            <div><span>功率</span><strong id="diag-power">--</strong></div>
          </div>
          <div id="diag-convergence" class="diag-convergence">等待收敛诊断...</div>
        </details>

        <div class="results-heading">
          <div class="result-tabs" role="tablist" aria-label="结果视图" id="result-tabs">
            <button type="button" role="tab" data-result="trend" class="active" aria-selected="true">演化</button>
            <button type="button" role="tab" data-result="layers" aria-selected="false">分层</button>
            <button type="button" role="tab" data-result="profile" aria-selected="false">结壳</button>
            <button type="button" role="tab" data-result="sensors" aria-selected="false">探针</button>
            <button type="button" role="tab" data-result="sweep" aria-selected="false">扫描</button>
            <button type="button" role="tab" data-result="calibration" aria-selected="false">标定</button>
            <button type="button" role="tab" data-result="compare" aria-selected="false">对比<span id="comparison-count"></span></button>
            <button type="button" role="tab" data-result="studies" aria-selected="false">可信度</button>
          </div>
        </div>
        <div id="results-content" role="tabpanel" tabindex="0"></div>
        <div class="export-actions" role="group" aria-label="导出结果">
          <button id="export-csv" class="text-button" type="button" title="导出 CSV 时间序列">${icon('download')} CSV</button>
          <button id="export-vtu" class="text-button" type="button" title="导出当前时间的三维场，用于 ParaView">VTU</button>
          <button id="print-report" class="text-button" type="button" title="通过浏览器打印保存为 PDF">PDF</button>
          <button id="word-report" class="text-button" type="button" title="导出可编辑的 Word 工程仿真报告">Word</button>
          <button id="export-report" class="text-button" type="button" title="导出独立 HTML 工程仿真报告">${icon('file')} 报告</button>
        </div>
        <button id="model-info-footer" class="model-note text-button" type="button">${icon('info')} SI 多物理场双向耦合求解器说明</button>
      </aside>
    </main>

    <input type="file" id="file-input" accept=".json,application/json" hidden />
    <div id="toast" class="toast" role="status" hidden></div>

    <dialog id="jobs-dialog" closedby="any" aria-labelledby="jobs-heading">
      <div class="dialog-heading">
        <div class="jobs-dialog-title">
          <h1 id="jobs-heading">我的后台任务</h1>
          <span id="jobs-mode-badge" class="engine-badge">检测中...</span>
        </div>
        <div class="panel-actions">
          <button id="refresh-jobs" class="text-button" type="button">刷新</button>
          <button id="close-jobs-dialog" class="icon-button" type="button" aria-label="关闭任务列表">${icon('close')}</button>
        </div>
      </div>
      <div class="dialog-body jobs-dialog-body">
        <div id="jobs-list" class="jobs-list" aria-live="polite"></div>
      </div>
    </dialog>

    <dialog id="info-dialog" closedby="any" aria-labelledby="model-heading">
      <div class="dialog-heading">
        <h2 id="model-heading">多物理场双向耦合机理与单位体系</h2>
        <button id="close-dialog" class="icon-button" type="button" aria-label="关闭说明">${icon('close')}</button>
      </div>
      <div class="dialog-body">
        <p><strong>CVI Lab</strong> 采用 Python SciPy 有限体积（FVM）后端运行 SI 制双向强耦合仿真，在后端离线时自动回退至本地 WebWorker 精简核。</p>
        <h3>1. 交错网格流场 (MAC FVM Navier–Stokes–Brinkman)</h3>
        <p>在 2D-RZ 或 3D 交错网格上求解包含变物性、Kozeny–Carman 渗透率阻尼（横跨 6 个数量级）与 Boussinesq 自然对流的稳态动量与连续性方程，质量守恒残差低于 1%。</p>
        <h3>2. 传热与 P1 热辐射全隐式耦合</h3>
        <p>采用 2N×2N 联立牛顿求解能量方程与 P1 辐射传输方程（入射辐射 G），准确刻画高温炭黑气体/碳毡辐射导热与外壁热损。</p>
        <h3>3. 感应涡流 (Helmholtz) 与直流 E-CVI 焦耳加热</h3>
        <p>感应模式在外延空气域求解复数矢量磁位方程 ∇ × (μ⁻¹ ∇ × A_θ) + jωσ A_θ = J_coil 得到石墨坩埚与碳毡的趋肤涡流；E-CVI 模式求解 ∇·(σ_eff ∇φ) = 0，呈现典型的“内热外冷”反向温度梯度。</p>
        <h3>4. 4 组分裂解沉积与微结构演化</h3>
        <p>求解前驱体（CH₄/C₃H₈）、C₂ 中间体、PAH 芳烃及抑制产物 H₂ 的对流–Bosanquet 有效扩散–反应传输，结合随机重叠圆柱比表面积 S_v(ε) 与闭孔阈值 ε_c=0.06，实时反馈孔隙率与渗透率，输出表面-芯部结壳剖面及 Thiele 模数 Φ。</p>
        <h3>5. 定量标定边界</h3>
        <p>表面沉积 Arrhenius 系数是文献启发的名义值，不是普适实验常数。结果面板“标定”页可输入论文/实验增重或密度曲线反演 kineticScale；该单参数只在相近工况窗口内有效，不能替代完整动力学辨识或独立验证。</p>
      </div>
    </dialog>`;
  bindWorkbenchControls();
}

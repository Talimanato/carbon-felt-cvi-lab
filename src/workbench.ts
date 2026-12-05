import { LAYOUT_NAMES, PROCESS_RECIPES, type Config, type Layout } from './model';
import { element, escapeHtml, icon } from './ui/dom';

function numeric(
  config: Config,
  label: string,
  name: keyof Config,
  unit: string,
  min: number,
  max: number,
  step: number | 'any' = 1,
): string {
  return `<label class="field"><span>${label}<small>${unit}</small></span><input name="${name}" type="number" min="${min}" max="${max}" step="${step}" value="${config[name]}" required /></label>`;
}

function select(config: Config, label: string, name: keyof Config, options: [string, string][]): string {
  return `<label class="field"><span>${label}</span><select name="${name}">${options
    .map(([value, text]) => `<option value="${value}" ${config[name] === value ? 'selected' : ''}>${text}</option>`)
    .join('')}</select></label>`;
}

const layoutDrawings: Record<Layout, string> = {
  stack: 'stacked',
  channel: 'channeled',
  single: 'single',
  annular: 'annular',
  rack: 'rack',
  staggered: 'staggered',
  tube: 'annular',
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
  return `<div class="layout-options" role="group" aria-label="碳毡排布">${choices}</div>
    <input type="hidden" name="layout" value="${config.layout}"/>
    <div class="field-grid">
      ${numeric(config, '层数', 'layers', '层', 1, 12)}
      ${numeric(config, '层间距', 'gap', 'mm', 5, 100)}
      ${numeric(config, '碳毡/筒壁厚度', 'thickness', 'mm', 10, 80)}
      ${numeric(config, '竖直圆筒高度', 'tubeHeight', 'mm', 100, 1600)}
      ${numeric(config, '初始密度', 'initialDensity', 'g/cm³', 0.1, 0.6, 0.01)}
          ${numeric(config, '纤维骨架密度', 'fiberDensity', 'g/cm³', 1.5, 2.3, 0.01)}
      ${numeric(config, '纤维半径', 'fiberRadiusUm', 'μm', 2, 15, 0.1)}
      ${numeric(config, '装填外径占比', 'loadingDiameter', '%', 55, 92)}
      ${numeric(config, '中心气道直径比', 'bore', '%', 10, 60)}
      ${numeric(config, '同心分环数', 'rings', '环', 2, 5)}
      ${numeric(config, '通道宽度比例', 'channels', '%', 5, 40)}
      ${numeric(config, '料架行数', 'rows', '行', 2, 4)}
      ${numeric(config, '料架列数', 'columns', '列', 2, 4)}
      ${numeric(config, '隔层横向错位', 'stagger', '%', 0, 50)}
    </div><p class="field-hint" id="loading-summary"></p>`;
}

export function renderApp(config: Config): void {
  element('#app').innerHTML = `
    <main class="workbench" aria-label="碳毡增密多物理场实验室">
      <div class="viewport-wrap">
        <div id="viewport" aria-label="碳毡化学气相渗透多物理场三维视口"></div>
        <div class="furnace-label">
          <span id="furnace-dimensions">Ø ${config.diameter} × ${config.height} mm</span>
          <small id="scene-loading"></small>
        </div>
        <div id="probe-hud" class="probe-hud glass" hidden></div>
        <div class="legend" id="legend">
          <span id="legend-title">体积密度 / g·cm⁻³</span>
          <div class="color-scale" id="legend-scale"></div>
          <div class="legend-ticks"><span id="legend-min">0.20</span><span id="legend-mid">1.05</span><span id="legend-max">1.90</span></div>
        </div>
        <span id="flow-route" class="flow-route"></span>
      </div>

      <header class="topbar glass">
        <div class="brand">
          <span class="brand-mark">${icon('cube')}</span>
          <span>
            <strong>CVI Lab <span id="engine-badge" class="engine-badge">检测后端...</span></strong>
            <small>碳毡多物理场增密实验室</small>
          </span>
        </div>
        <div class="top-actions">
          <button class="button" id="toggle-settings" type="button" aria-controls="settings-panel" aria-expanded="true">${icon('settings')}<span>工况</span></button>
          <button class="button" id="toggle-results" type="button" aria-controls="results-panel" aria-expanded="true">${icon('chart')}<span>结果</span></button>
          <button class="icon-button" id="model-info" type="button" aria-label="机理说明" title="多物理场耦合方程说明">${icon('info')}</button>
        </div>
      </header>

      <div class="viewer-toolbar glass">
        <div class="view-tabs" role="tablist" aria-label="物理场视图" id="view-tabs">
          <button type="button" role="tab" data-view="density" class="active" aria-selected="true">密度</button>
          <button type="button" role="tab" data-view="porosity" aria-selected="false">孔隙</button>
          <button type="button" role="tab" data-view="temperature" aria-selected="false">热场</button>
          <button type="button" role="tab" data-view="pressure" aria-selected="false">压强</button>
          <button type="button" role="tab" data-view="species" aria-selected="false">组分/Φ</button>
          <button type="button" role="tab" data-view="magnetic" aria-selected="false">电磁</button>
          <button type="button" role="tab" data-view="flow" aria-selected="false">流场</button>
        </div>
        <div class="viewer-actions">
          <button id="cutaway" class="icon-button" type="button" aria-label="切换炉膛剖切截面" title="切换炉膛剖切截面 (C)" aria-pressed="false">${icon('cut')}</button>
          <button id="reset-camera" class="icon-button" type="button" aria-label="重置视角" title="重置视角 (R)">${icon('reset')}</button>
          <button id="snapshot" class="icon-button" type="button" aria-label="导出高清 PNG" title="导出高清 PNG">${icon('download')}</button>
        </div>
      </div>

      <div class="scene-subbar glass" id="scene-subbar">
        <div class="segmented mini-seg" id="style-tabs" title="切换科学定量云图或炉膛物理写实渲染">
          <button type="button" data-render-style="scientific" class="active">科学云图</button>
          <button type="button" data-render-style="realistic">真实炉膛</button>
        </div>
        <span class="toolbar-sep"></span>
        <label class="toolbar-select" title="科学云图色带">
          <select id="colormap-select">
            <option value="viridis" selected>Viridis</option>
            <option value="turbo">Turbo</option>
            <option value="inferno">Inferno</option>
            <option value="plasma">Plasma</option>
            <option value="magma">Magma</option>
          </select>
        </label>
        <label class="toolbar-select" title="二维物理场切片平面">
          <select id="slice-axis">
            <option value="none" selected>无切片</option>
            <option value="xy">XY 纵剖</option>
            <option value="zy">ZY 侧剖</option>
            <option value="xz">XZ 横剖</option>
          </select>
        </label>
        <input id="slice-offset" type="range" min="-0.9" max="0.9" step="0.05" value="0" hidden title="拖动切片平面位置" />
        <label class="toolbar-select" title="预设工程视角">
          <select id="camera-preset" aria-label="预设工程视角">
            <option value="iso" selected>等轴</option>
            <option value="front">正视</option>
            <option value="top">俯视</option>
            <option value="side">侧视</option>
          </select>
        </label>
        <span class="toolbar-sep"></span>
        <button id="toggle-streamlines" class="icon-button is-active" type="button" title="显示/隐藏气流吹扫轨迹与粒子" aria-pressed="true">${icon('wind')}</button>
        <button id="toggle-sensors" class="icon-button is-active" type="button" title="显示/隐藏三维热电偶探针" aria-pressed="true">${icon('thermometer')}</button>
        <div class="sub-tabs glass" id="species-subbar" hidden>
          <button type="button" data-species="c1" class="active">前驱体</button>
          <button type="button" data-species="c2">C₂H₄</button>
          <button type="button" data-species="c3">PAH</button>
          <button type="button" data-species="c4">H₂</button>
          <button type="button" data-species="c5">C₂H₂</button>
          <button type="button" data-species="thiele">Thiele Φ</button>
        </div>
        <div class="sub-tabs glass" id="em-subbar" hidden>
          <button type="button" data-em="b" class="active">磁场 |B|</button>
          <button type="button" data-em="j">电流 |J|</button>
          <button type="button" data-em="q">焦耳热 Q</button>
        </div>
      </div>

      <aside id="settings-panel" class="config-panel floating-panel glass" aria-labelledby="settings-heading">
        <div class="panel-heading">
          <h2 id="settings-heading">工况配置</h2>
          <div class="panel-actions">
            <button id="import" class="icon-button" type="button" title="导入工况" aria-label="导入工况">${icon('upload')}</button>
            <button id="export-config" class="icon-button" type="button" title="保存工况" aria-label="保存工况">${icon('download')}</button>
            <button id="defaults" class="icon-button" type="button" title="恢复默认" aria-label="恢复默认">${icon('reset')}</button>
            <button id="close-settings" class="icon-button" type="button" title="收起工况" aria-label="收起工况">${icon('close')}</button>
          </div>
        </div>
        <form id="config-form">
          <section class="config-section">
            <h3>${icon('layers')} 工程配方模板</h3>
            <label class="field">
              <span>快速预设工况</span>
              <select id="process-recipe">
                <option value="">自定义工况</option>
                ${PROCESS_RECIPES.map(r => `<option value="${escapeHtml(r.id)}" title="${escapeHtml(r.description)}">${escapeHtml(r.name)}</option>`).join('')}
              </select>
            </label>
          </section>

          <section class="config-section">
            <h3>${icon('cube')} 炉体尺寸 <span>mm</span></h3>
            <div class="segmented furnace-presets">
              <button type="button" data-size="400,600">小型</button>
              <button type="button" class="active" data-size="600,900">中型</button>
              <button type="button" data-size="900,1400">大型</button>
            </div>
            <div class="field-grid">
              ${numeric(config, '内径', 'diameter', 'mm', 200, 1400)}
              ${numeric(config, '有效高度', 'height', 'mm', 300, 2000)}
            </div>
          </section>

          <section class="config-section">
            <h3>${icon('layers')} 碳毡装填排布</h3>
            ${loadingControls(config)}
          </section>

          <section class="config-section">
            <h3>${icon('arrow')} 三维自由排布</h3>
            <div id="arrangement-editor" class="arrangement-editor">
              <label class="field"><span>编辑对象</span><select id="arrangement-object"></select></label>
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
              </div>
              <p class="field-hint" id="arrangement-issues"></p>
              <button class="text-button" id="arrangement-reset" type="button">按当前预设重建排布</button>
            </div>
          </section>

          <section class="config-section">
            <h3>${icon('wind')} 气氛与流路</h3>
            ${select(config, '进气方式', 'route', [['bottom', '底部进气 → 顶部出气'], ['top', '顶部进气 → 底部出气'], ['side', '左侧进气 → 右侧出气']])}
            <div class="field-grid">
              ${select(config, '碳源气体', 'gas', [['methane', '甲烷 CH₄'], ['propane', '丙烷 C₃H₈'], ['argon', '氩气 Ar（惰性）']])}
              ${select(config, '载气 / 稀释气', 'carrier', [['nitrogen', '氮气 N₂'], ['hydrogen', '氢气 H₂'], ['argon', '氩气 Ar']])}
              ${numeric(config, '碳源体积分数', 'fraction', '%', 0, 100)}
              ${numeric(config, '标准总流量', 'flow', 'SLM', 0.5, 20, 0.1)}
              ${numeric(config, '绝对压力', 'pressure', 'kPa', 1, 100)}
              ${numeric(config, '气氛水分', 'humidityPpm', 'ppm', 0, 5000)}
            </div>
            <div class="field-grid">
              ${numeric(config, '进气口 X', 'inletX', 'mm', -700, 700, 5)}
              ${numeric(config, '进气口 Y', 'inletY', 'mm', -1000, 1000, 5)}
              ${numeric(config, '进气口 Z', 'inletZ', 'mm', -700, 700, 5)}
              ${numeric(config, '出气口 X', 'outletX', 'mm', -700, 700, 5)}
              ${numeric(config, '出气口 Y', 'outletY', 'mm', -1000, 1000, 5)}
              ${numeric(config, '出气口 Z', 'outletZ', 'mm', -700, 700, 5)}
            </div>
            <p class="field-hint">底部/顶部流路使用 X/Z 偏心位置；侧向流路使用 Y/Z 位置，求解器自动约束在炉体边界。</p>
          </section>

          <section class="config-section">
            <h3>${icon('thermometer')} 热处理与电磁</h3>
            ${select(config, '加热方式', 'heatingMode', [['resistance', '电阻加热管'], ['induction', '感应加热'], ['ecvi', '直接通电 E-CVI']])}
            <div class="field-grid">
              ${numeric(config, '炉控温度', 'temperature', '°C', 800, 1300, 'any')}
              ${numeric(config, '保温时长', 'hours', 'h', 0, 500, 'any')}
              ${numeric(config, '重力加速度', 'gravity', 'm/s²', 0, 20, 0.01)}
              ${numeric(config, '线圈电流', 'coilCurrent', 'A', 0, 1200)}
              ${numeric(config, '线圈频率', 'coilFrequency', 'kHz', 1, 100)}
              ${numeric(config, '电极电流', 'electrodeCurrent', 'A', 0, 500)}
            </div>
          </section>

          <section class="config-section">
            <h3>${icon('settings')} 求解精度与传感器</h3>
            <div class="field-grid">
              ${select(config, '求解维度', 'solverMode', [['auto', '自动 (2D-RZ / 3D)'], ['axisymmetric', '2D 轴对称 FVM'], ['3d', '全三维 FVM']])}
              ${select(config, '网格密度', 'gridResolution', [['fast', '快速 (粗网)'], ['standard', '均衡 (推荐)'], ['fine', '精细 (高分辨)']])}
              ${numeric(config, '双向耦合步数', 'macroSteps', '步', 2, 16, 1)}
              ${select(config, '传感器布点', 'sensorLayout', [['none', '不启用'], ['wall', '炉壁三点'], ['load', '装填芯部'], ['distributed', '壁面 + 芯部六点'], ['custom', '自定义三点']])}
            </div>
            <div class="field-grid">
              ${numeric(config, '综合不确定度', 'sensorAccuracy', '%', 0.1, 10, 0.1)}
              ${numeric(config, '沉积动力学系数', 'kineticScale', '×', 0.02, 50, 0.01)}
              <input type="hidden" name="kineticScaleSource" value="${config.kineticScaleSource}"/>
            </div>
            <div class="field-grid">
              ${numeric(config, '传感器1 X', 'sensor1X', 'mm', -700, 700, 5)}
              ${numeric(config, '传感器1 Y', 'sensor1Y', 'mm', -1000, 1000, 5)}
              ${numeric(config, '传感器1 Z', 'sensor1Z', 'mm', -700, 700, 5)}
              ${numeric(config, '传感器2 X', 'sensor2X', 'mm', -700, 700, 5)}
              ${numeric(config, '传感器2 Y', 'sensor2Y', 'mm', -1000, 1000, 5)}
              ${numeric(config, '传感器2 Z', 'sensor2Z', 'mm', -700, 700, 5)}
              ${numeric(config, '传感器3 X', 'sensor3X', 'mm', -700, 700, 5)}
              ${numeric(config, '传感器3 Y', 'sensor3Y', 'mm', -1000, 1000, 5)}
              ${numeric(config, '传感器3 Z', 'sensor3Z', 'mm', -700, 700, 5)}
            </div>
          </section>

          <div class="run-area">
            <div class="progress-wrap" id="progress-wrap" hidden><div class="progress-fill" id="progress-fill"></div></div>
            <div class="run-actions">
              <button class="button primary-action" id="run-simulation" type="button">运行耦合仿真</button>
              <button class="button cancel-action" id="cancel-simulation" type="button" hidden>${icon('stop')}<span>中止</span></button>
            </div>
            <p id="form-error" class="form-error" role="alert" hidden></p>
            <p id="calculation-status" role="status">结构已就绪 · 准备求解</p>
          </div>
        </form>
      </aside>

      <aside id="results-panel" class="floating-panel results-dock glass" aria-labelledby="results-heading">
        <div class="panel-heading">
          <div><h2 id="results-heading">多物理场诊断</h2><small id="result-meta" style="color:var(--muted);font-size:10px">等待求解</small></div>
          <button id="close-results" class="icon-button" type="button" title="收起结果" aria-label="收起结果">${icon('close')}</button>
        </div>

        <section class="metrics" aria-label="当前时刻关键指标">
          <article class="metric"><span>平均体积密度</span><div><strong id="metric-density">—</strong><small>g/cm³</small></div><p id="density-change">相对初始密度</p></article>
          <article class="metric"><span>致密均匀性</span><div><strong id="metric-uniformity">—</strong><small>%</small></div><p>体积加权 · 1 − 变异系数</p></article>
          <article class="metric"><span>累计沉积碳</span><div><strong id="metric-gain">—</strong><small>g</small></div><p id="mass-description">碳源消耗质量守恒</p></article>
          <article class="metric"><span>剩余开孔率</span><div><strong id="metric-porosity">—</strong><small>%</small></div><p>纤维骨架密度按工况输入</p></article>
        </section>

        <div class="diag-strip" id="diag-strip">
          <div><span>压降 ΔP</span><strong id="diag-dp">--</strong></div>
          <div><span>碳利用率</span><strong id="diag-eff">--</strong></div>
          <div><span>结壳比</span><strong id="diag-crust">--</strong></div>
          <div><span>均值 Φ</span><strong id="diag-thiele">--</strong></div>
          <div><span>热场 ΔT</span><strong id="diag-dt">--</strong></div>
          <div><span>功率</span><strong id="diag-power">--</strong></div>
        </div>
        <div id="diag-convergence" class="diag-convergence">等待收敛诊断...</div>

        <div class="results-heading">
          <div class="result-tabs" role="tablist" aria-label="结果视图" id="result-tabs">
            <button type="button" role="tab" data-result="trend" class="active" aria-selected="true">演化</button>
            <button type="button" role="tab" data-result="layers" aria-selected="false">分层</button>
            <button type="button" role="tab" data-result="profile" aria-selected="false">结壳</button>
            <button type="button" role="tab" data-result="sensors" aria-selected="false">探针</button>
            <button type="button" role="tab" data-result="sweep" aria-selected="false">扫描</button>
            <button type="button" role="tab" data-result="calibration" aria-selected="false">标定</button>
            <button type="button" role="tab" data-result="compare" aria-selected="false">对比<span id="comparison-count"></span></button>
          </div>
          <div class="export-actions">
            <button id="export-csv" class="text-button" type="button" title="导出 CSV 时间序列">${icon('download')} CSV</button>
            <button id="export-report" class="text-button" type="button" title="导出独立 HTML 工程仿真报告">${icon('file')} 报告</button>
          </div>
        </div>
        <div id="results-content"></div>
        <button id="model-info-footer" class="model-note text-button" type="button">${icon('info')} SI 多物理场双向耦合求解器说明</button>
      </aside>

      <div class="bottom-dock">
        <div class="scene-caption">
          <span class="live-dot"></span>
          <span id="scene-title"></span>
          <span class="scene-caption-separator">·</span>
          <span id="scene-status">尚未模拟</span>
        </div>
        <div class="playback glass">
          <button id="play" class="play-button" type="button" aria-label="播放时间演化">${icon('play')}</button>
          <div class="time-slider">
            <input id="timeline" aria-label="保温时间轴" type="range" min="0" max="60" value="0" step="1" />
            <div><span>0 h</span><span id="timeline-end">${config.hours} h</span></div>
          </div>
          <div class="time-readout"><strong id="current-time">0.0</strong><span id="playback-stage">h / 未运行</span></div>
        </div>
      </div>
    </main>

    <input type="file" id="file-input" accept=".json,application/json" hidden />
    <div id="toast" class="toast" role="status" hidden></div>

    <dialog id="info-dialog" aria-labelledby="model-heading">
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
}

import type { ArrangementObject } from '../arrangement';
import { meshStudyTable, type MeshStudy } from "./mesh-study.ts";
import type {
  FiberOrientation,
  KineticsModel,
  MicrostructureModel,
  Simulation,
  SiteSaturation,
  SpeciesConvergenceMode,
  SpeciesConvergenceSummary,
} from '../model';
import { calculateBackgroundStudy, requestStudy } from '../simulation-client';
import { downloadJson, escapeHtml } from './dom';
import { ProductionPanels } from './production-panels';
import { runHistory } from './run-history';
import {
  auditSummary,
  boundaryAuditSummary,
  fiberOrientationOptions,
  isSpeciesConvergenceFailed,
  isSpeciesStepFailed,
  kineticsModelOptions,
  liBoundaries,
  microstructureModelOptions,
  parseFiberOrientation,
  parseKineticsModel,
  parseMicrostructureModel,
  parseSiteModel,
  siteModelOptions,
  speciesConvergenceStepTable,
  speciesRelaxationOnModeSwitch,
  validationTable,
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
  { name: 'kineticScale', label: '动力学系数', min: 0.02, max: 50 },
  { name: 'hydrogenInhibitionScale', label: '氢抑制系数', min: 0.1, max: 10 },
  { name: 'pyrocarbonDensity', label: '热解碳密度 (g/cm³)', min: 1.4, max: 2.25 },
  { name: 'fiberRadiusUm', label: '纤维半径 (μm)', min: 2, max: 15 },
  { name: 'initialDensity', label: '初始密度 (g/cm³)', min: 0.1, max: 0.6 },
  { name: 'temperature', label: '恒定炉温 (°C)', min: 800, max: 1300 },
  { name: 'diffusivityAxial', label: '炉轴向扩散倍率', min: 0.05, max: 3 },
  { name: 'surfaceActivationScale', label: '表面活化能倍率', min: 0.5, max: 1.5 },
  { name: 'poreDiameterLogStd', label: '孔径对数标准差', min: 0, max: 1.5 },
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
  const changes = ['meanDensity', 'massGainG', 'crustingRatio'].map((key, i) => {
    const value = study.metrics[key].lastChangePct;
    const failed = speciesFailed || (value != null && value > study.changeLimitPct);
    return `<dt>${['密度', '增重', '结壳比'][i]}</dt><dd class="${failed ? 'audit-warn' : ''}">${value == null ? '无法比较' : `${value.toPrecision(3)}%${failed ? (speciesFailed ? ' · 组分未收敛' : ' · 超限') : ''}`}</dd>`;
  }).join('');
  return `${speciesFailed ? '<p class="audit-warn">存在组分未收敛步，时间步收敛性评估不可用。</p>' : ''}
    <div class="table-wrap"><table><thead><tr><th>步数</th><th>密度 g/cm³</th><th>增重 g</th><th>最大流量差 %</th><th>碳差 %</th><th>最大能量方程差 W</th></tr></thead>
    <tbody>${study.runs.map(r => `<tr><th>${r.macroSteps}</th><td>${r.meanDensity.toFixed(5)}</td><td>${r.massGainG.toFixed(3)}</td>
      <td>${r.audit.maxFlowImbalancePct.toPrecision(3)}</td><td>${r.audit.carbonImbalancePct?.toFixed(2) ?? '—'}</td>
      <td>${r.audit.maxAbsEnergyEquationDefectW == null ? '—（等温）' : r.audit.maxAbsEnergyEquationDefectW.toPrecision(3)}</td></tr>`).join('')}</tbody></table></div>
    <p>8 → 16 步相对变化 · 目标 ≤ ${study.changeLimitPct}%</p><dl class="audit-values">${changes}</dl>
    <p>时间步稳定不代表守恒达标。</p>`;
}

function uncertaintyChart(study: Uncertainty): string {
  if (study.failedSamples.length) {
    return `<p role="status">样本 ${study.failedSamples.join('、')} 的流量平衡未达标，分位带与排序不可用。</p>`;
  }
  const { band } = study;
  const min = Math.min(...band.map(point => point.p5));
  const max = Math.max(...band.map(point => point.p95));
  const last = band.at(-1)!;
  const row = (label: string, q?: Quantiles) => q ? `<tr><th>${label}</th><td>${q.p2_5.toFixed(4)}</td><td>${q.p50.toFixed(4)}</td><td>${q.p97_5.toFixed(4)}</td></tr>` : '';
  const path = (percentile: 'p5' | 'p50' | 'p95', reverse = false) =>
    (reverse ? [...band].reverse() : band)
      .map(point => `${(30 + 257 * point.time / (last.time || 1)).toFixed(2)},${(104 - 89 * (point[percentile] - min) / Math.max(1e-8, max - min)).toFixed(2)}`).join(' ');
  return `<figure class="study-figure">
    <figcaption>平均密度 (g/cm³) · P5–P95 与中位线 · ${study.sampleCount} 个样本</figcaption>
    <svg viewBox="0 0 298 128" class="trend-chart" role="img" aria-label="平均密度时间序列及 P5–P95 分位带">
      <line x1="30" y1="104" x2="287" y2="104" class="chart-grid" />
      <polygon points="${path('p5')} ${path('p95', true)}" fill="currentColor" opacity=".22" />
      <polyline points="${path('p50')}" class="line-b" />
      <text x="28" y="20" text-anchor="end">${max.toFixed(3)}</text><text x="28" y="105" text-anchor="end">${min.toFixed(3)}</text>
      <text x="30" y="120">0 h</text><text x="290" y="120" text-anchor="end">${last.time} h</text>
    </svg>
  </figure>
  <p>终态 P5–P95：${last.p5.toFixed(4)}–${last.p95.toFixed(4)} g/cm³</p>
  <p>最大碳收支差：${study.maxCarbonImbalancePct?.toFixed(2) ?? '—'}%。以下是有限样本分位数，不代表实炉预测覆盖率。</p>
  <table><thead><tr><th>终态</th><th>P2.5</th><th>P50</th><th>P97.5</th></tr></thead><tbody>
    ${row('平均密度 g/cm³', study.finalDensity)}${row('增重 g', study.finalMassGainG)}
    ${study.finalLayerDensities?.map((q, i) => row(`层 ${i + 1} g/cm³`, q)).join('') ?? ''}</tbody></table>
  <table><caption>终态密度敏感性 · Spearman 秩相关</caption>
  <thead><tr><th>参数</th><th>相关系数</th></tr></thead>
  <tbody>${study.sensitivity.map(row => `<tr><th scope="row">${inputs.find(p => p.name === row.parameter)?.label ?? escapeHtml(row.parameter)}</th><td>${row.spearman?.toFixed(3) ?? '—'}</td></tr>`).join('')}</tbody></table>`;
}

const equationLabels: Record<string, string> = {
  byproductCarbon: '副产物碳',
  momentumR: '径向动量', momentumX: 'X 动量', momentumY: 'Y 动量', momentumZ: 'Z 动量',
  continuity: '连续性', pressureCorrection: '压力修正', energy: '能量', radiation: '辐射',
  precursor: '前驱体', ethylene: '乙烯', acetylene: '乙炔', pah: '芳烃', hydrogen: '氢气',
};

function diagnosticCurves(sim: Simulation | null): string {
  const hasResiduals = Boolean(sim?.diagnostics?.residualHistory?.length);
  const speciesSteps = sim?.diagnostics?.speciesConvergence ?? [];
  const boundaryAudit = sim?.diagnostics?.boundaryAudit ?? null;
  if (!hasResiduals && !speciesSteps.length && !boundaryAudit) return '';
  const hasSpeciesFailure = speciesSteps.some(isSpeciesStepFailed);
  const hasBoundaryWarnings = Boolean(boundaryAudit?.warnings?.length);
  const carbonRows = sim?.diagnostics?.carbonBalance ?? [];
  const hasInstCarbon = carbonRows.some(row => row.instantaneousImbalancePct != null);
  return `<details${hasSpeciesFailure || hasBoundaryWarnings ? ' open' : ''}><summary>边界核对、方程残差、组分收敛与碳平衡</summary>
    ${boundaryAuditSummary(boundaryAudit)}
    <p class="field-hint">残差为每个耦合步的线性化方程相对 L₂ 残差；组分收敛表记录外迭代非线性更新范数与退出原因。沉积量采用实际增密积分。${sim!.config.couplingMode === 'two-scale'
      ? '出口采用初始稳态通量与预制体摄碳变化的估计值，初始反应器碳收支差额仍会保留。'
      : '气相准稳态出口通量独立积分，不用入口减沉积反推。'}</p>
    ${(sim!.diagnostics?.numericalAudit?.byproductFormedG ?? 0) > 0 ? `<p>甲烷缩减机理 · 乙烯裂解副产物按被动碳输运。生成 ${sim!.diagnostics?.numericalAudit?.byproductFormedG?.toPrecision(5)} g，排出 ${sim!.diagnostics?.numericalAudit?.byproductOutletG?.toPrecision(5)} g（已计入出口）。</p>` : ''}
    ${speciesConvergenceStepTable(speciesSteps)}
    ${hasResiduals ? `<div class="study-actions"><label>耦合步 <select id="residual-step">
      ${sim!.diagnostics!.residualHistory!.map((step, i, arr) => `<option value="${i}" ${i === arr.length - 1 ? 'selected' : ''}>${i} · ${step.timeHours.toFixed(2)} h</option>`).join('')}
    </select></label><label>方程 <select id="residual-equation"></select></label></div>
    <div id="residual-plot"></div>` : ''}
    ${carbonRows.length ? `<figure class="study-figure" id="carbon-plot"></figure>
    <div class="table-wrap" tabindex="0" aria-label="碳平衡数据"><table><thead><tr><th>时间 (h)</th><th>入口 (g)</th><th>出口 (g)</th><th>累计沉积 (g)</th><th>去除 (g)</th><th>差额 (g)</th>${hasInstCarbon ? '<th>瞬时碳差 (%)</th>' : ''}</tr></thead>
    <tbody>${carbonRows.map(row => `<tr>${[row.timeHours, row.inletG, row.outletG, row.depositedG, row.removedG ?? 0, row.imbalanceG].map(value => `<td>${value.toPrecision(4)}</td>`).join('')}${hasInstCarbon ? `<td>${row.instantaneousImbalancePct == null ? '—' : row.instantaneousImbalancePct.toPrecision(3)}</td>` : ''}</tr>`).join('')}</tbody></table></div>` : ''}
    ${sim!.diagnostics?.stageOperations?.map(row => `<p>${row.timeHours.toFixed(2)} h · ${row.flipped ? '翻转 · ' : ''}${row.stripDepthMm ? `表层 ${row.stripDepthMm} mm 去除沉积碳 ${row.removedG.toPrecision(4)} g` : '原位增密续算'}</p>`).join('') ?? ''}
  </details>`;
}

export function scalarPlot(points: [number, number][], xLabel: string, yLabel: string, log = false): string {
  if (!points.length) return '<p class="field-hint">无可绘制数据。</p>';
  const xMax = Math.max(1e-12, ...points.map(([x]) => x));
  const yMin = Math.min(...points.map(([, y]) => y));
  const yMax = Math.max(...points.map(([, y]) => y));
  const project = (x: number, y: number) => [54 + 230 * x / xMax, 97 - 76 * (y - yMin) / (yMax - yMin || 1)];
  const fmt = (n: number) => log ? (10 ** n).toExponential(1) : n.toPrecision(3);
  return `<svg viewBox="0 0 300 130" class="trend-chart" role="img" aria-label="${yLabel}">
    <text x="55" y="12">${yLabel}</text><line x1="54" y1="97" x2="285" y2="97" class="chart-grid" />
    <text x="50" y="25" text-anchor="end">${fmt(yMax)}</text><text x="50" y="100" text-anchor="end">${fmt(yMin)}</text>
    <text x="284" y="120" text-anchor="end">${xMax.toPrecision(3)} ${xLabel}</text>
    <polyline points="${points.map(([x, y]) => project(x, y).join(',')).join(' ')}" class="line-b" />
    ${points.map(([x, y]) => { const [cx, cy] = project(x, y); return `<circle cx="${cx}" cy="${cy}" r="2" class="chart-point"><title>${x.toPrecision(3)} ${xLabel} · ${fmt(y)}</title></circle>`; }).join('')}
  </svg>`;
}

function bindDiagnosticCurves(host: HTMLElement, sim: Simulation | null): void {
  const carbon = host.querySelector<HTMLElement>('#carbon-plot');
  const balances = sim?.diagnostics?.carbonBalance ?? [];
  if (carbon && balances.length) carbon.innerHTML = scalarPlot(balances.map(row => [row.timeHours, row.imbalanceG]), 'h', '累计碳平衡差额 (g)');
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
    plot.innerHTML = scalarPlot(points, '次迭代', '相对残差 · 对数刻度', true);
  };
  const updateOptions = () => {
    const previous = equation.value;
    equation.replaceChildren(...Object.entries(rows()).flatMap(([group, runs]) =>
      [...new Set(runs.flatMap(Object.keys))].map(key => new Option(equationLabels[key] ?? key, group + '/' + key)),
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
  private validationFiberOrientation: FiberOrientation = 'isotropic';
  private validationSpeciesMode: SpeciesConvergenceMode = 'fixed';
  private validationSpeciesRtol = 1e-3;
  private validationSpeciesMaxIter = 40;
  private validationSpeciesRelaxation = 1;
  private validationRunning = false;
  private uncertainty?: Uncertainty;
  private timeStudy?: TimeStudy;
  private message = '';
  readonly production = new ProductionPanels();
  mesh?: MeshStudy;
  meshFor(sim: Simulation): MeshStudy | undefined {
    return this.boundResult === sim ? this.mesh : undefined;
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
    host.innerHTML = `<div class="study-stack">
      <div class="study-status">
        <p id="study-message" role="status">${escapeHtml(this.message || (allowed ? '' : '完成在线 FVM 求解后可研究当前工况。'))}</p>
        <button type="button" class="button cancel-action" id="study-cancel" ${this.controller ? '' : 'hidden'}>中止研究</button>
      </div>
      ${auditSummary(sim?.diagnostics?.numericalAudit)}
      <section class="benchmark-panel"><h3>文献基准 · 固定指标</h3>
        <label class="toolbar-select">表面反应
          <select id="matrix-sites" ${this.validationRunning ? 'disabled' : ''}>
            ${siteModelOptions(this.validationSites)}
          </select>
        </label>
        <label class="toolbar-select">微结构模型（M3）
          <select id="matrix-microstructure" ${this.validationRunning ? 'disabled' : ''}>
            ${microstructureModelOptions(this.validationMicrostructure)}
          </select>
        </label>
        <label class="toolbar-select">动力学模型（M3）
          <select id="matrix-kinetics" ${this.validationRunning ? 'disabled' : ''}>
            ${kineticsModelOptions(this.validationKinetics)}
          </select>
        </label>
        <label class="toolbar-select">纤维取向张量
          <select id="matrix-fiber-orientation" ${this.validationRunning ? 'disabled' : ''}>
            ${fiberOrientationOptions(this.validationFiberOrientation)}
          </select>
        </label>
        <label class="toolbar-select">组分收敛
          <select id="matrix-species-mode" ${this.validationRunning ? 'disabled' : ''}>
            <option value="fixed" ${!isAdaptive ? 'selected' : ''}>固定迭代（默认）</option>
            <option value="adaptive" ${isAdaptive ? 'selected' : ''}>非线性自适应（试算）</option>
          </select>
        </label>
        <div id="matrix-adaptive-settings" class="study-actions matrix-adaptive-settings" ${isAdaptive ? '' : 'hidden'}>
          <label class="toolbar-select">rtol
            <input id="matrix-species-rtol" type="number" min="1e-6" max="0.1" step="any" value="${speciesRtol}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
          <label class="toolbar-select">迭代上限
            <input id="matrix-species-max-iter" type="number" min="2" max="128" step="1" value="${speciesMaxIter}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
          <label class="toolbar-select">滞后欠松弛 ω（推荐 0.7）
            <input id="matrix-species-relaxation" type="number" min="0.2" max="1" step="any" value="${speciesRelaxation}" ${this.validationRunning || !isAdaptive ? 'disabled' : ''}>
          </label>
        </div>
        <p class="field-hint">仅名义表面反应、legacy 微结构/动力学、各向同性取向与固定迭代的标准网格结果计入固定验收；M3 动力学与表面反应试算互斥。</p>
        <label><input id="matrix-transfer" type="checkbox" ${this.validation?.li2008Transfer ? 'checked' : ''}
          ${this.validationRunning ? 'disabled' : ''}> 加跑 Li 2008 跨工况复核（另算 2 组，不计分）</label>
        <div id="matrix-settings" ${this.validation?.li2008Transfer ? '' : 'hidden'}>
        <label class="toolbar-select">加跑边界
          <select id="matrix-boundary" ${this.validationRunning ? 'disabled' : ''}>
            ${Object.entries(liBoundaries).map(([value, label]) => `<option value="${value}" ${value === (this.validation?.li2008Transfer?.boundary ?? 'proxy') ? 'selected' : ''}>${label}</option>`).join('')}
          </select>
        </label>
        <label id="matrix-iterations-wrap" class="toolbar-select" ${isAdaptive ? 'hidden' : ''}>加跑组分迭代
          <select id="matrix-iterations" ${this.validationRunning || isAdaptive ? 'disabled' : ''}>
            ${[3, 8, 16].map(n => `<option value="${n}" ${n === (this.validation?.li2008Transfer?.minIterations ?? 3) ? 'selected' : ''}>${n === 3 ? '模型默认（3 或 8 次）' : `统一 ${n} 次`}</option>`).join('')}
          </select>
        </label>
        </div>
        <div class="study-actions">
          <label class="toolbar-select">网格 <select id="validation-grid" ${this.validationRunning ? 'disabled' : ''}>
            ${[['fast', '快速'], ['standard', '标准'], ['fine', '精细']].map(([value, label]) => `<option value="${value}" ${value === (this.validationGrid ?? 'standard') ? 'selected' : ''}>${label}</option>`).join('')}
          </select></label>
          <button type="button" class="button" id="matrix-run" ${this.validationRunning ? 'disabled' : ''}>运行文献基准</button>
        </div><div id="matrix-output">${this.catalog ? validationTable(this.catalog, this.validation, this.validationGrid) : ''}</div>
        <button type="button" class="text-button" id="matrix-export" ${this.validation ? '' : 'hidden'}>导出本次基准数据 JSON</button></section>
      ${diagnosticCurves(sim)}
      ${sim?.diagnostics?.preformProfiles?.length ? `<details><summary>平板预制体终态厚度剖面</summary>
        <p class="field-hint">初始稳态气相冻结后，每层平板沿厚度方向用 48 个控制体积分增密。</p>
        ${sim.diagnostics.preformProfiles.map(profile =>
          scalarPlot(profile.depthMm.map((depth, index) => [depth, profile.density[index]]), 'mm', `层 ${profile.layer} 密度 (g/cm³)`)
        ).join('')}</details>` : ''}
      <section><h3>网格独立性</h3><p class="field-hint">固定工况和时间步，对比三档网格。GCI 使用 1.25 安全系数，衡量空间离散误差。</p>
      ${mesh ? `<p>当前 ${mesh.cells.toLocaleString()} 单元 · 炉内 ${mesh.domainCells.toLocaleString()} · 多孔 ${mesh.porousCells.toLocaleString()}<br>间距 ${mesh.spacingMm.map(v => v.toFixed(1)).join(' × ')} mm</p>` : ''}
      <button type="button" class="button" id="mesh-run" ${allowed ? '' : 'disabled'}>运行三档网格研究</button>
      <div id="mesh-output">${this.mesh ? meshStudyTable(this.mesh) : ''}</div></section>
      <details><summary>时间步与守恒检查</summary><p>恒定工况、固定网格下比较 4、8、16 步。能量方程差不等同于实测热损失。</p>
        <button class="button" id="time-run" type="button" ${allowed && sim.config.hours > 0 && !sim.config.schedule.length && !sim.config.adaptiveTimeStepping ? '' : 'disabled'}>运行时间步研究</button>
        <div id="time-output">${this.timeStudy ? timeTable(this.timeStudy) : ''}</div></details>
      <details><summary>不确定度传播</summary><p class="field-hint">仅对勾选的参数独立均匀采样。小样本尾部分位数仅供探索。</p>
      <form id="unc-form">
        ${eligible.map(p => {
          const current = (sim?.config as unknown as Record<string, number> | undefined)?.[p.name] ?? 1;
          const low = Math.min(p.max, Math.max(p.min, current * 0.9));
          const high = Math.max(p.min, Math.min(p.max, current === 0 ? 0.1 : current * 1.1));
          const selected = inputs.indexOf(p) < 4;
          return `<fieldset class="study-interval" ${selected ? '' : 'disabled'}><legend><label><input type="checkbox" name="${p.name}" ${selected ? 'checked' : ''}>${p.label}</label></legend>
            <label>下限<input name="${p.name}-low" type="number" step="any" min="${p.min}" max="${p.max}" value="${+low.toFixed(5)}" required></label>
            <label>上限<input name="${p.name}-high" type="number" step="any" min="${p.min}" max="${p.max}" value="${+high.toFixed(5)}" required></label></fieldset>`;
        }).join('')}
        <label class="field"><span>样本数</span><input name="samples" type="number" min="6" max="24" value="8" required></label>
        <button type="submit" class="button" ${allowed && sim!.config.hours > 0 ? '' : 'disabled'}>运行不确定度分析</button>
      </form><div id="unc-output">${this.uncertainty ? uncertaintyChart(this.uncertainty) : ''}</div></details>
      ${this.production.renderMarkup(sim)}
      <details><summary>运行历史</summary>${runHistory()}</details>
    </div>`;
    bindDiagnosticCurves(host, sim);
    this.production.bind(host, sim, arrangement);
    const currentHost = (id: string) => host.querySelector<HTMLElement>(id);
    const showMessage = (message: string) => {
      this.message = message;
      const status = currentHost('#study-message');
      if (status) status.textContent = message;
      const cancel = currentHost('#study-cancel');
      if (cancel) cancel.hidden = !this.controller;
    };
    const runForResult = async <T,>(kind: 'mesh-study' | 'uncertainty' | 'time-study', data: object, accept: (study: T) => void) => {
      if (this.controller) return;
      const controller = new AbortController();
      this.controller = controller;
      showMessage('后台研究正在排队或计算，可切换视图或中止。');
      try {
        const study = kind === 'time-study'
          ? await requestStudy<T>('/api/time-study', data, controller.signal)
          : await calculateBackgroundStudy<T>(kind, data, controller.signal);
        if (this.boundResult === sim) accept(study);
        showMessage('研究已完成。');
      } catch (err) {
        showMessage(controller.signal.aborted ? '研究已中止。' : String((err as Error).message));
      } finally {
        this.controller = undefined;
        showMessage(this.message);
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
      if (!Object.keys(bounds).length) return showMessage('请至少选择一项不确定输入。');
      const invalid = eligible.find(p => bounds[p.name] && bounds[p.name].low >= bounds[p.name].high);
      if (invalid) return showMessage(`${invalid.label}：下限必须小于上限。`);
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
    currentHost('#matrix-export')?.addEventListener('click', () => {
      if (!this.validation) return;
      const data = { gridResolution: this.validationGrid, macroSteps: 4, ...this.validation };
      const variant = data.hydrogenSiteSaturation === 'local' ? 'local-' : data.hydrogenSiteSaturation ? 'feed-' : '';
      const microTag = data.microstructureModel && data.microstructureModel !== 'legacy' ? `${data.microstructureModel}-` : '';
      const kineticsTag = data.kineticsModel && data.kineticsModel !== 'legacy' ? `${data.kineticsModel}-` : '';
      const orientTag = data.fiberOrientation && data.fiberOrientation !== 'isotropic' ? `${data.fiberOrientation}-` : '';
      const modeTag = data.speciesConvergenceMode === 'adaptive' ? 'adaptive-' : '';
      downloadJson(`cvi-benchmark-${variant}${microTag}${kineticsTag}${orientTag}${modeTag}${this.validationGrid}-${new Date().toISOString().slice(0, 10)}.json`, data);
    });
    currentHost('#matrix-sites')?.addEventListener('change', event => {
      const value = parseSiteModel((event.currentTarget as HTMLSelectElement).value);
      this.validationSites = value;
      if (value) {
        this.validationKinetics = 'legacy';
        const kineticsEl = host.querySelector<HTMLSelectElement>('#matrix-kinetics');
        if (kineticsEl) kineticsEl.value = 'legacy';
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
    currentHost('#matrix-fiber-orientation')?.addEventListener('change', event => {
      this.validationFiberOrientation = parseFiberOrientation((event.currentTarget as HTMLSelectElement).value);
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
      const fiberOrientation = parseFiberOrientation(host.querySelector<HTMLSelectElement>('#matrix-fiber-orientation')!.value);
      if (kineticsModel !== 'legacy' && hydrogenSiteSaturation) {
        showMessage('M3 动力学试算与旧版表面反应（氢气双位点）试算互斥，请仅启用其中一项。');
        return;
      }
      this.validationSites = hydrogenSiteSaturation;
      this.validationMicrostructure = microstructureModel;
      this.validationKinetics = kineticsModel;
      this.validationFiberOrientation = fiberOrientation;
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
          showMessage('自适应组分相对容差 rtol 必须在 1e-6–0.1 范围内。');
          return;
        }
        if (!Number.isInteger(speciesMaxIterations) || speciesMaxIterations < 2 || speciesMaxIterations > 128) {
          showMessage('自适应组分最大迭代上限必须为 2–128 的整数。');
          return;
        }
        if (!Number.isFinite(speciesRelaxation) || speciesRelaxation < 0.2 || speciesRelaxation > 1.0) {
          showMessage('滞后欠松弛系数 ω 必须在 0.2–1.0 范围内。');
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
      currentHost('#matrix-fiber-orientation')?.setAttribute('disabled', '');
      currentHost('#matrix-species-mode')?.setAttribute('disabled', '');
      currentHost('#matrix-species-rtol')?.setAttribute('disabled', '');
      currentHost('#matrix-species-max-iter')?.setAttribute('disabled', '');
      currentHost('#matrix-species-relaxation')?.setAttribute('disabled', '');
      currentHost('#validation-grid')?.setAttribute('disabled', '');
      const output = currentHost('#matrix-output');
      if (output) output.setAttribute('aria-busy', 'true');
      const isM3Trial = microstructureModel !== 'legacy' || kineticsModel !== 'legacy' || fiberOrientation !== 'isotropic';
      showMessage(
        isM3Trial
          ? '正在试算 M3 微结构/动力学模型，不计入固定验收。'
          : speciesConvergenceMode === 'adaptive'
            ? '正在试算非线性自适应组分收敛，不计入固定验收。'
            : hydrogenSiteSaturation
              ? '正在试算表面反应模型，不计入固定验收。'
              : '正在计算文献基准，系数固定为名义值。',
      );
      try {
        const catalog = this.catalog ?? await this.loadCatalog();
        if (!catalog) throw new Error('文献验证需要 Python FVM 后端。');
        const result = await requestStudy<Matrix>('/api/validation/run', {
          gridResolution: grid,
          macroSteps: 4,
          includeFlowSensitivity: false,
          hydrogenSiteSaturation,
          microstructureModel,
          kineticsModel,
          fiberOrientation,
          includeLi2008,
          li2008Boundary,
          li2008MinIterations,
          speciesConvergenceMode,
          speciesRtol,
          speciesMaxIterations,
          speciesRelaxation,
        });
        if (hydrogenSiteSaturation !== (result.hydrogenSiteSaturation ?? false)) throw new Error('后端模型不匹配，请更新 Python FVM 服务。');
        if (microstructureModel !== (result.microstructureModel ?? 'legacy')) throw new Error('后端微结构模型不匹配，请更新 Python FVM 服务。');
        if (kineticsModel !== (result.kineticsModel ?? 'legacy')) throw new Error('后端动力学模型不匹配，请更新 Python FVM 服务。');
        if (fiberOrientation !== (result.fiberOrientation ?? 'isotropic')) throw new Error('后端纤维取向不匹配，请更新 Python FVM 服务。');
        if (speciesConvergenceMode !== (result.speciesConvergenceMode ?? 'fixed')) throw new Error('后端组分收敛模式不匹配，请更新 Python FVM 服务。');
        if (speciesConvergenceMode === 'adaptive' && result.speciesRelaxation != null
          && Math.abs(result.speciesRelaxation - speciesRelaxation) > 1e-9) {
          throw new Error('后端组分松弛系数不匹配，请更新 Python FVM 服务。');
        }
        if (includeLi2008 && !result.li2008Transfer) throw new Error('后端未返回 Li 2008 结果，请更新 Python FVM 服务。');
        if (includeLi2008 && result.li2008Transfer?.boundary !== li2008Boundary) throw new Error('Li 2008 边界设置不匹配，请更新 Python FVM 服务。');
        if (includeLi2008 && speciesConvergenceMode === 'fixed' && result.li2008Transfer?.minIterations !== li2008MinIterations) {
          throw new Error('Li 2008 对照迭代设置不匹配，请更新 Python FVM 服务。');
        }
        if (includeLi2008 && (result.li2008Transfer?.speciesConvergenceMode ?? 'fixed') !== speciesConvergenceMode) {
          throw new Error('Li 2008 组分收敛模式不匹配，请更新 Python FVM 服务。');
        }
        if (includeLi2008 && (result.li2008Transfer?.microstructureModel ?? result.microstructureModel ?? 'legacy') !== microstructureModel) {
          throw new Error('Li 2008 微结构模型不匹配，请更新 Python FVM 服务。');
        }
        if (includeLi2008 && (result.li2008Transfer?.kineticsModel ?? result.kineticsModel ?? 'legacy') !== kineticsModel) {
          throw new Error('Li 2008 动力学模型不匹配，请更新 Python FVM 服务。');
        }
        if (includeLi2008 && (result.li2008Transfer?.fiberOrientation ?? result.fiberOrientation ?? 'isotropic') !== fiberOrientation) {
          throw new Error('Li 2008 纤维取向不匹配，请更新 Python FVM 服务。');
        }
        this.validation = result;
        this.validationGrid = grid;
        const liveOutput = currentHost('#matrix-output');
        if (liveOutput) liveOutput.innerHTML = validationTable(catalog, this.validation, grid);
        currentHost('#matrix-export')?.removeAttribute('hidden');
        const isFixedRun = Boolean(result.scorecard) && !isM3Trial && !hydrogenSiteSaturation
          && speciesConvergenceMode !== 'adaptive' && result.inletControlMode !== 'velocity';
        showMessage(isFixedRun ? '固定基准已计算。' : '文献试算完成，不计入固定验收。');
      } catch (err) {
        showMessage((err as Error).message);
      } finally {
        this.validationRunning = false;
        button.disabled = false;
        currentHost('#matrix-run')?.removeAttribute('disabled');
        currentHost('#matrix-sites')?.removeAttribute('disabled');
        currentHost('#matrix-microstructure')?.removeAttribute('disabled');
        currentHost('#matrix-kinetics')?.removeAttribute('disabled');
        currentHost('#matrix-fiber-orientation')?.removeAttribute('disabled');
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
}

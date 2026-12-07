import type { ArrangementObject } from '../arrangement';
import { meshStudyTable, type MeshStudy } from "./mesh-study.ts";
import type { Simulation } from '../model';
import { calculateBackgroundStudy, requestStudy } from '../simulation-client';
import { escapeHtml } from './dom';
import { ProductionPanels } from './production-panels';
import { runHistory } from './run-history';

type Uncertainty = {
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
] as const;

function uncertaintyChart(study: Uncertainty): string {
  if (study.failedSamples.length) {
    return `<p role="status">样本 ${study.failedSamples.join('、')} 的流量平衡未达标，分位带与排序不可用。</p>`;
  }
  const { band } = study;
  const min = Math.min(...band.map(point => point.p5));
  const max = Math.max(...band.map(point => point.p95));
  const last = band.at(-1)!;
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
  <table><caption>终态密度敏感性 · Spearman 秩相关</caption>
  <thead><tr><th>参数</th><th>相关系数</th></tr></thead>
  <tbody>${study.sensitivity.map(row => `<tr><th scope="row">${inputs.find(p => p.name === row.parameter)?.label ?? escapeHtml(row.parameter)}</th><td>${row.spearman?.toFixed(3) ?? '—'}</td></tr>`).join('')}</tbody></table>`;
}

type Benchmark = {
  id: string;
  knownGap: string;
  target: { finalTotalPorosityPct: number; transientDensityGcm3?: unknown[]; radialDensityGcm3?: unknown[] };
  targetDerived?: { finalDensityGcm3: number };
  prediction?: { finalPorosityPct: number };
  error?: { transientMeanAbsDensityGainRelativePct: number | null; radialRmsDensityErrorGcm3: number | null };
};

type Matrix = { quantitativeCases: Benchmark[] };

const equationLabels: Record<string, string> = {
  momentumR: '径向动量', momentumX: 'X 动量', momentumY: 'Y 动量', momentumZ: 'Z 动量',
  continuity: '连续性', pressureCorrection: '压力修正', energy: '能量', radiation: '辐射',
  precursor: '前驱体', ethylene: '乙烯', acetylene: '乙炔', pah: '芳烃', hydrogen: '氢气',
};

function diagnosticCurves(sim: Simulation | null): string {
  if (!sim?.diagnostics?.residualHistory?.length) return '';
  return `<details><summary>方程残差与碳平衡</summary>
    <p class="field-hint">残差为每个耦合步的线性化方程相对 L₂ 残差。沉积量采用实际增密积分。${sim.config.couplingMode === 'two-scale'
      ? '出口采用初始稳态通量与预制体摄碳变化的估计值，初始反应器碳收支差额仍会保留。'
      : '气相准稳态出口通量独立积分。内置缩减机理未追踪部分气相产物，其碳也会计入差额。'}</p>
    <div class="study-actions"><label>耦合步 <select id="residual-step">
      ${sim.diagnostics.residualHistory.map((step, i, arr) => `<option value="${i}" ${i === arr.length - 1 ? 'selected' : ''}>${i} · ${step.timeHours.toFixed(2)} h</option>`).join('')}
    </select></label><label>方程 <select id="residual-equation"></select></label></div>
    <div id="residual-plot"></div>
    <figure class="study-figure" id="carbon-plot"></figure>
    <div class="table-wrap" tabindex="0" aria-label="碳平衡数据"><table><thead><tr><th>时间 (h)</th><th>入口 (g)</th><th>出口 (g)</th><th>累计沉积 (g)</th><th>去除 (g)</th><th>差额 (g)</th></tr></thead>
    <tbody>${(sim.diagnostics.carbonBalance ?? []).map(row => `<tr>${[row.timeHours, row.inletG, row.outletG, row.depositedG, row.removedG ?? 0, row.imbalanceG].map(value => `<td>${value.toPrecision(4)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
    ${sim.diagnostics.stageOperations?.map(row => `<p>${row.timeHours.toFixed(2)} h · ${row.flipped ? '翻转 · ' : ''}${row.stripDepthMm ? `表层 ${row.stripDepthMm} mm 去除沉积碳 ${row.removedG.toPrecision(4)} g` : '原位增密续算'}</p>`).join('') ?? ''}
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
  const step = host.querySelector<HTMLSelectElement>('#residual-step');
  const equation = host.querySelector<HTMLSelectElement>('#residual-equation');
  const plot = host.querySelector<HTMLElement>('#residual-plot');
  const carbon = host.querySelector<HTMLElement>('#carbon-plot');
  const history = sim?.diagnostics?.residualHistory;
  if (!step || !equation || !plot || !sim || !history) return;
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
  const balances = sim.diagnostics?.carbonBalance ?? [];
  if (carbon && balances.length) carbon.innerHTML = scalarPlot(balances.map(row => [row.timeHours, row.imbalanceG]), 'h', '累计碳平衡差额 (g)');
}

function validationTable(catalog: Matrix, run?: Matrix, grid?: string): string {
  return `<p class="field-hint">应用内回归容差。案例采用文献端点及数字化曲线，几何与流量含代理条件。</p>
    <div class="table-wrap" tabindex="0" aria-label="文献验证数据"><table>
      <thead><tr><th>案例</th><th>判据 / 文献目标</th><th>预测终态孔隙率</th><th>容差</th><th>误差</th><th>状态</th></tr></thead>
      <tbody>${catalog.quantitativeCases.map(row => {
        const measured = run?.quantitativeCases.find(candidate => candidate.id === row.id);
        const porosity = row.target.finalTotalPorosityPct;
        const radial = Boolean(row.target.radialDensityGcm3?.length);
        const transient = Boolean(row.target.transientDensityGcm3?.length);
        const target = radial ? '径向密度 RMSE' : transient ? '瞬态密度增益平均相对误差' : `终态孔隙率 ${porosity.toFixed(2)}%`;
        const tolerance = radial ? 0.15 : transient ? 15 : 5;
        const unit = radial ? 'g/cm³' : transient ? '%' : '百分点';
        const error = radial ? measured?.error?.radialRmsDensityErrorGcm3 : transient
          ? measured?.error?.transientMeanAbsDensityGainRelativePct
          : measured?.prediction ? measured.prediction.finalPorosityPct - porosity : undefined;
        return `<tr title="${escapeHtml(row.knownGap)}"><th scope="row">${escapeHtml(row.id)}</th><td>${target}</td>
          <td>${measured?.prediction ? measured.prediction.finalPorosityPct.toFixed(2) + '%' : '—'}</td>
          <td>${tolerance} ${unit}</td><td>${error == null ? '—' : error.toFixed(radial ? 3 : 1)}</td>
          <td>${error == null ? '待运行' : `${Math.abs(error) <= tolerance ? '通过' : '未通过'} · ${escapeHtml(grid ?? '')}`}</td></tr>`;
      }).join('')}</tbody></table></div>`;
}

export class StudiesPanel {
  private boundResult: Simulation | null = null;
  private controller?: AbortController;
  private catalog?: Matrix;
  private validation?: Matrix;
  private validationGrid?: string;
  private validationRunning = false;
  private uncertainty?: Uncertainty;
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
    }
    const allowed = sim?.engine === 'python-fvm-coupled';
    const mesh = sim?.diagnostics?.meshStats;
    host.innerHTML = `<div class="study-stack">
      ${diagnosticCurves(sim)}
      ${this.production.renderMarkup(sim)}
      ${sim?.diagnostics?.preformProfiles?.length ? `<details><summary>平板预制体终态厚度剖面</summary>
        <p class="field-hint">初始稳态气相冻结后，每层平板沿厚度方向用 48 个控制体积分增密。</p>
        ${sim.diagnostics.preformProfiles.map(profile =>
          scalarPlot(profile.depthMm.map((depth, index) => [depth, profile.density[index]]), 'mm', `层 ${profile.layer} 密度 (g/cm³)`)
        ).join('')}</details>` : ''}
      <section><h3>网格独立性</h3><p class="field-hint">固定工况和时间步，对比三档网格。GCI 使用 1.25 安全系数，衡量空间离散误差。</p>
      ${mesh ? `<p>当前 ${mesh.cells.toLocaleString()} 单元 · 炉内 ${mesh.domainCells.toLocaleString()} · 多孔 ${mesh.porousCells.toLocaleString()}<br>间距 ${mesh.spacingMm.map(v => v.toFixed(1)).join(' × ')} mm</p>` : ''}
      <button type="button" class="button" id="mesh-run" ${allowed ? '' : 'disabled'}>运行三档网格研究</button>
      <div id="mesh-output">${this.mesh ? meshStudyTable(this.mesh) : ''}</div></section>
      <details><summary>不确定度传播</summary><p class="field-hint">为四项参数指定均匀分布范围。分位带随输入范围和采样数量变化。</p>
      <form id="unc-form">
        ${inputs.map(p => {
          const current = (sim?.config as unknown as Record<string, number> | undefined)?.[p.name] ?? 1;
          const low = Math.min(p.max, Math.max(p.min, current * 0.9));
          const high = Math.max(p.min, Math.min(p.max, current * 1.1));
          return `<fieldset class="study-interval"><legend>${p.label}</legend>
            <label>下限<input name="${p.name}-low" type="number" step="any" min="${p.min}" max="${p.max}" value="${+low.toFixed(5)}" required></label>
            <label>上限<input name="${p.name}-high" type="number" step="any" min="${p.min}" max="${p.max}" value="${+high.toFixed(5)}" required></label></fieldset>`;
        }).join('')}
        <label class="field"><span>样本数</span><input name="samples" type="number" min="6" max="24" value="8" required></label>
        <button type="submit" class="button" ${allowed && sim!.config.hours > 0 ? '' : 'disabled'}>运行不确定度分析</button>
      </form><div id="unc-output">${this.uncertainty ? uncertaintyChart(this.uncertainty) : ''}</div></details>
      <section><h3>文献验证矩阵</h3><div class="study-actions">
        <label class="toolbar-select">网格 <select id="validation-grid">
          ${[['fast', '快速'], ['standard', '标准'], ['fine', '精细']].map(([value, label]) => `<option value="${value}" ${value === (this.validationGrid ?? sim?.config.gridResolution ?? 'standard') ? 'selected' : ''}>${label}</option>`).join('')}
        </select></label>
        <button type="button" class="button" id="matrix-run" ${this.validationRunning ? 'disabled' : ''}>运行固定基准</button>
      </div><div id="matrix-output">${this.catalog ? validationTable(this.catalog, this.validation, this.validationGrid) : ''}</div></section>
      <details><summary>运行历史</summary>${runHistory()}</details>
      <p id="study-message" role="status">${escapeHtml(this.message || (allowed ? '' : '完成在线 FVM 求解后可研究当前工况。'))}</p>
      <button type="button" class="button cancel-action" id="study-cancel" ${this.controller ? '' : 'hidden'}>中止网格或不确定度研究</button>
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
    const runForResult = async <T,>(kind: 'mesh-study' | 'uncertainty', data: object, accept: (study: T) => void) => {
      if (this.controller) return;
      const controller = new AbortController();
      this.controller = controller;
      showMessage('后台研究正在排队或计算，可切换视图或中止。');
      try {
        const study = await calculateBackgroundStudy<T>(kind, data, controller.signal);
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
    host.querySelector<HTMLFormElement>('#unc-form')?.addEventListener('submit', event => {
      event.preventDefault();
      if (!allowed) return;
      const form = new FormData(event.currentTarget as HTMLFormElement);
      const bounds = Object.fromEntries(inputs.map(p => [p.name, {
        low: Number(form.get(p.name + '-low')), high: Number(form.get(p.name + '-high')),
      }]));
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
    currentHost('#matrix-run')?.addEventListener('click', async event => {
      if (this.validationRunning) return;
      this.validationRunning = true;
      const button = event.currentTarget as HTMLButtonElement;
      button.disabled = true;
      const grid = host.querySelector<HTMLSelectElement>('#validation-grid')!.value;
      const output = currentHost('#matrix-output');
      if (output) output.setAttribute('aria-busy', 'true');
      showMessage('正在计算文献基准，系数固定为名义值。');
      try {
        const catalog = this.catalog ?? await this.loadCatalog();
        if (!catalog) throw new Error('文献验证需要 Python FVM 后端。');
        this.validation = await requestStudy<Matrix>('/api/validation/run', {
          gridResolution: grid, macroSteps: 4, includeFlowSensitivity: false,
        });
        this.validationGrid = grid;
        const liveOutput = currentHost('#matrix-output');
        if (liveOutput) liveOutput.innerHTML = validationTable(catalog, this.validation, grid);
        showMessage('固定基准已计算。');
      } catch (err) {
        showMessage((err as Error).message);
      } finally {
        this.validationRunning = false;
        button.disabled = false;
        currentHost('#matrix-run')?.removeAttribute('disabled');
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

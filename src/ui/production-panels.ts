import type { ArrangementObject } from '../arrangement';
import type { Config, MechanicsReport, OptimizationResult, Simulation, TwinReplayResult } from '../model';
import {
  deleteTwinRun,
  listTwinRuns,
  replayDigitalTwin,
  runMechanicsAnalysis,
  runOptimization,
} from '../simulation-client';
import { escapeHtml } from './dom';

const SAMPLE_PLC_CSV = `time_h,temp_zone1_C,temp_zone2_C,temp_zone3_C,pressure_kPa,flow_SLM,ch4_pct
0,920,930,925,10,12,40
10,1048,1055,1045,10,15,45
60,1050,1054,1048,10,15,45
100,1050,1052,1047,10,15,45`;

const SAMPLE_QC_CSV = `layer,density_gcm3
1,0.72
2,0.70
3,0.68
4,0.66
5,0.64`;

function riskLabel(level: 'low' | 'moderate' | 'high'): string {
  return level === 'high' ? '高风险' : level === 'moderate' ? '中等' : '安全';
}

function renderMechanicsReport(report: MechanicsReport | null): string {
  if (!report) return '<p class="field-hint">点击下方按钮基于当前密度与温度场评估冷却残余应力、层间剥离风险与翘曲量。</p>';
  return `
    <div class="prod-kpi-row">
      <span>最大等效 <strong>${report.maxVonMisesMPa.toFixed(1)} MPa</strong></span>
      <span>最大翘曲 <strong>${report.maxWarpageMm.toFixed(2)} mm</strong></span>
      <span class="risk-pill risk-${report.delaminationLevel}">剥离风险 ${riskLabel(report.delaminationLevel)} (${report.delaminationRiskIndex.toFixed(2)})</span>
    </div>
    <div class="table-wrap"><table>
      <thead><tr><th>层</th><th>均密</th><th>壳芯差</th><th>最大应力(MPa)</th><th>翘曲(mm)</th><th>等级</th></tr></thead>
      <tbody>${report.layers.map(l => `<tr>
        <td>层 ${l.layer}</td><td>${l.meanDensity.toFixed(3)}</td><td>${l.crustDeltaDensity.toFixed(3)}</td>
        <td>${l.maxStressMPa.toFixed(1)}</td><td>${l.warpageMm.toFixed(3)}</td>
        <td><span class="risk-pill risk-${l.riskLevel}">${riskLabel(l.riskLevel)}</span></td>
      </tr>`).join('')}</tbody>
    </table></div>`;
}

function renderParetoChart(res: OptimizationResult): string {
  const pts = res.points;
  const xs = pts.map(p => p.meanDensity);
  const ys = pts.map(p => p.uniformity);
  const minX = Math.min(...xs) - 0.02;
  const maxX = Math.max(...xs) + 0.02;
  const minY = Math.min(...ys) - 2;
  const maxY = Math.max(...ys) + 2;
  const px = (v: number) => 38 + 240 * (v - minX) / Math.max(maxX - minX, 1e-4);
  const py = (v: number) => 102 - 84 * (v - minY) / Math.max(maxY - minY, 1e-4);

  const dots = pts.map(p => {
    const cx = px(p.meanDensity).toFixed(1);
    const cy = py(p.uniformity).toFixed(1);
    const cls = p.index === res.recommendedIndex
      ? 'pareto-dot is-best'
      : p.isPareto
        ? 'pareto-dot is-pareto'
        : 'pareto-dot';
    return `<circle cx="${cx}" cy="${cy}" r="${p.index === res.recommendedIndex ? 5 : p.isPareto ? 3.8 : 2.5}" class="${cls}"><title>#${p.index + 1} ρ=${p.meanDensity} U=${p.uniformity}%</title></circle>`;
  }).join('');

  const topRows = [...pts]
    .filter(p => p.isPareto)
    .sort((a, b) => b.score - a.score)
    .slice(0, 5)
    .map(p => {
      const paramSummary = Object.entries(p.params).map(([k, v]) => `${k}=${v}`).join(', ');
      return `<tr>
        <td>#${p.index + 1}${p.index === res.recommendedIndex ? ' ★' : ''}</td>
        <td>${p.meanDensity.toFixed(3)}</td>
        <td>${p.uniformity.toFixed(1)}%</td>
        <td>${p.crustingRatio.toFixed(2)}</td>
        <td><button type="button" class="text-button" data-apply-opt="${p.index}" title="${escapeHtml(paramSummary)}">应用</button></td>
      </tr>`;
    }).join('');

  return `
    <p class="field-hint">已评估 ${res.evaluatedCount} 组 · Pareto 前沿 ${res.paretoIndices.length} 组 · GP 代理 R²=${res.surrogateR2.toFixed(2)}</p>
    <svg viewBox="0 0 296 124" class="trend-chart" role="img" aria-label="Pareto 密度-均匀度前沿图">
      <line x1="38" y1="102" x2="278" y2="102" class="chart-grid" />
      <text x="34" y="22" text-anchor="end">${maxY.toFixed(0)}%</text>
      <text x="34" y="104" text-anchor="end">${minY.toFixed(0)}%</text>
      <text x="38" y="118">${minX.toFixed(2)} g/cm³</text>
      <text x="278" y="118" text-anchor="end">${maxX.toFixed(2)} g/cm³</text>
      ${dots}
    </svg>
    <div class="table-wrap"><table>
      <thead><tr><th>方案</th><th>均密</th><th>均匀度</th><th>结壳</th><th>操作</th></tr></thead>
      <tbody>${topRows}</tbody>
    </table></div>`;
}

function renderTwinReplay(res: TwinReplayResult | null): string {
  if (!res) return '';
  const cal = res.suggestedCalibration
    ? `<p class="field-hint">建议炉次标定：<code>kineticScale=${res.suggestedCalibration.kineticScale}</code>，<code>pyrocarbonDensity=${res.suggestedCalibration.pyrocarbonDensity}</code>（RMSE 降至 ${res.suggestedCalibration.improvedRmse} g/cm³）</p>`
    : '';
  return `
    <div class="prod-kpi-row">
      <span>RMSE <strong>${res.metrics.rmse.toFixed(4)}</strong></span>
      <span>MAE <strong>${res.metrics.mae.toFixed(4)}</strong></span>
      <span>偏差 <strong>${res.metrics.biasPct >= 0 ? '+' : ''}${res.metrics.biasPct.toFixed(1)}%</strong></span>
    </div>
    ${cal}
    ${res.rows.length ? `<div class="table-wrap"><table>
      <thead><tr><th>位置</th><th>预测密度</th><th>实测密度</th><th>误差</th></tr></thead>
      <tbody>${res.rows.map(r => `<tr><td>${escapeHtml(r.label)}</td><td>${r.predicted.toFixed(3)}</td><td>${r.observed.toFixed(3)}</td><td>${r.error >= 0 ? '+' : ''}${r.error.toFixed(3)}</td></tr>`).join('')}</tbody>
    </table></div>` : ''}`;
}

export class ProductionPanels {
  private mechanics: MechanicsReport | null = null;
  private optimization: OptimizationResult | null = null;
  private twinReplay: TwinReplayResult | null = null;
  private archivedRuns: Array<{ id: string; name: string; furnaceId: string; calibratedScale?: number | null; metrics: { rmse: number; mae: number } }> = [];
  private onApplyConfig?: (cfg: Config) => void;

  setApplyConfigHandler(fn: (cfg: Config) => void): void {
    this.onApplyConfig = fn;
  }

  renderMarkup(sim: Simulation | null): string {
    const activeMech = this.mechanics ?? sim?.mechanics ?? null;
    const sootBadge = sim?.sootRisk
      ? `<p class="field-hint"><span class="risk-pill risk-${sim.sootRisk.level}">炭黑成核风险 ${riskLabel(sim.sootRisk.level)} (${sim.sootRisk.riskIndex.toFixed(2)})</span> ${escapeHtml(sim.sootRisk.recommendation)}</p>`
      : '';
    const vtuBtn = sim?.artifactId
      ? `<a class="text-button" href="/api/artifacts/${encodeURIComponent(sim.artifactId)}/vtu" download>下载全分辨率 VTK (.vti)</a>`
      : '';

    return `
      ${sootBadge}
      ${vtuBtn ? `<div class="study-actions">${vtuBtn}</div>` : ''}
      <details class="prod-panel">
        <summary>多目标工艺优化 (Pareto / 高斯过程)</summary>
        <p class="field-hint">勾选 2–5 个优化变量并设置上下限，在目标密度、均匀度、低结壳与低碳耗间自动搜索 Pareto 前沿。</p>
        <div class="field-grid">
          <label class="field"><span>目标密度 (g/cm³)</span><input id="opt-target-density" type="number" step="0.05" min="0.3" max="1.95" value="1.20" /></label>
          <label class="field"><span>评估预算 (次)</span><input id="opt-budget" type="number" step="1" min="6" max="32" value="10" /></label>
        </div>
        <div class="opt-var-grid">
          ${[
            ['temperature', '温度 °C', 960, 1140, true],
            ['pressure', '压力 kPa', 4, 25, true],
            ['flow', '流量 SLM', 5, 35, true],
            ['fraction', '碳源 %', 20, 70, false],
            ['gap', '层距 mm', 20, 70, false],
            ['bore', '气道 %', 20, 45, false],
            ['hours', '时长 h', 40, 160, false],
          ].map(([k, lbl, lo, hi, checked]) => `<div class="opt-var-row">
            <label class="checkbox-inline"><input type="checkbox" data-opt-var="${k}" ${checked ? 'checked' : ''} /> ${lbl}</label>
            <input type="number" step="any" data-opt-min="${k}" value="${lo}" aria-label="${lbl}下限" />
            <input type="number" step="any" data-opt-max="${k}" value="${hi}" aria-label="${lbl}上限" />
          </div>`).join('')}
        </div>
        <div class="study-actions">
          <button type="button" class="text-button" id="opt-run" ${sim ? '' : 'disabled'}>运行 Pareto 优化</button>
        </div>
        <div id="opt-output">${this.optimization ? renderParetoChart(this.optimization) : ''}</div>
      </details>

      <details class="prod-panel">
        <summary>热-力学残余应力与翘曲预警</summary>
        <div class="study-actions">
          <button type="button" class="text-button" id="mech-run" ${sim ? '' : 'disabled'}>评估冷却残余应力</button>
        </div>
        <div id="mech-output">${renderMechanicsReport(activeMech)}</div>
      </details>

      <details class="prod-panel">
        <summary>数字孪生 · 工厂 PLC 复盘与炉次库</summary>
        <div class="field-grid">
          <label class="field"><span>炉次名称</span><input id="twin-run-name" value="炉次-2026-01" /></label>
          <label class="field"><span>设备编号</span><input id="twin-furnace-id" value="CVI-01" /></label>
        </div>
        <div class="study-actions">
          <label class="text-button">导入 PLC CSV <input type="file" id="twin-plc-file" accept=".csv,.txt" hidden /></label>
          <label class="text-button">导入质检 CSV <input type="file" id="twin-qc-file" accept=".csv,.txt" hidden /></label>
        </div>
        <label class="field"><span>PLC 工艺日志 CSV</span><textarea id="twin-plc-csv" rows="4">${SAMPLE_PLC_CSV}</textarea></label>
        <label class="field"><span>分层质检密度 CSV</span><textarea id="twin-qc-csv" rows="3">${SAMPLE_QC_CSV}</textarea></label>
        <div class="study-actions">
          <label class="checkbox-inline"><input type="checkbox" id="twin-calibrate" checked /> 自动建议标定系数</label>
          <button type="button" class="text-button" id="twin-replay-btn" ${sim ? '' : 'disabled'}>执行炉次复盘并归档</button>
          <button type="button" class="text-button" id="twin-refresh-btn">刷新炉次库</button>
        </div>
        <div id="twin-output">${renderTwinReplay(this.twinReplay)}</div>
        <div id="twin-archive">${this.renderArchiveList()}</div>
      </details>`;
  }

  private renderArchiveList(): string {
    if (!this.archivedRuns.length) return '';
    return `<div class="table-wrap"><table>
      <thead><tr><th>归档炉次</th><th>设备</th><th>RMSE</th><th>标定</th><th></th></tr></thead>
      <tbody>${this.archivedRuns.map(r => `<tr>
        <td>${escapeHtml(r.name)}</td>
        <td>${escapeHtml(r.furnaceId)}</td>
        <td>${(r.metrics?.rmse ?? 0).toFixed(4)}</td>
        <td>${r.calibratedScale != null ? `${r.calibratedScale.toFixed(2)}×` : '—'}</td>
        <td><button type="button" class="text-button" data-del-twin="${escapeHtml(r.id)}">删</button></td>
      </tr>`).join('')}</tbody>
    </table></div>`;
  }

  bind(host: HTMLElement, sim: Simulation | null, arrangement: ArrangementObject[] | null): void {
    const optOut = host.querySelector<HTMLElement>('#opt-output');
    const bindApplyOpt = () => {
      optOut?.querySelectorAll<HTMLButtonElement>('[data-apply-opt]').forEach(btn => {
        btn.addEventListener('click', () => {
          const idx = Number(btn.dataset.applyOpt);
          const pt = this.optimization?.points.find(p => p.index === idx);
          if (pt && this.onApplyConfig) this.onApplyConfig(pt.config);
        });
      });
    };
    bindApplyOpt();

    host.querySelector<HTMLButtonElement>('#opt-run')?.addEventListener('click', async e => {
      if (!sim || !optOut) return;
      const btn = e.currentTarget as HTMLButtonElement;
      btn.disabled = true;
      optOut.innerHTML = '<p class="field-hint">正在运行高斯过程代理辅助 Pareto 优化...</p>';
      try {
        const targetDensity = Number(host.querySelector<HTMLInputElement>('#opt-target-density')?.value ?? 1.2);
        const budget = Number(host.querySelector<HTMLInputElement>('#opt-budget')?.value ?? 10);
        const vars = Array.from(host.querySelectorAll<HTMLInputElement>('[data-opt-var]:checked')).map(cb => {
          const name = cb.dataset.optVar!;
          const minValue = Number(host.querySelector<HTMLInputElement>(`[data-opt-min="${name}"]`)?.value ?? 0);
          const maxValue = Number(host.querySelector<HTMLInputElement>(`[data-opt-max="${name}"]`)?.value ?? 1);
          return { name, minValue, maxValue };
        });
        if (vars.length < 2 || vars.length > 5) {
          throw new Error('请勾选 2 至 5 个优化变量');
        }
        this.optimization = await runOptimization(sim.config, arrangement ?? undefined, vars, budget, targetDensity);
        optOut.innerHTML = renderParetoChart(this.optimization);
        bindApplyOpt();
      } catch (err) {
        optOut.innerHTML = `<p class="field-hint">${escapeHtml((err as Error).message)}</p>`;
      } finally {
        btn.disabled = false;
      }
    });

    host.querySelector<HTMLButtonElement>('#mech-run')?.addEventListener('click', async e => {
      if (!sim) return;
      const btn = e.currentTarget as HTMLButtonElement;
      const out = host.querySelector<HTMLElement>('#mech-output');
      if (!out) return;
      btn.disabled = true;
      out.innerHTML = '<p class="field-hint">正在计算热-力学冷却残余应力与翘曲...</p>';
      try {
        this.mechanics = await runMechanicsAnalysis(sim.config, arrangement ?? undefined);
        out.innerHTML = renderMechanicsReport(this.mechanics);
      } catch (err) {
        out.innerHTML = `<p class="field-hint">${escapeHtml((err as Error).message)}</p>`;
      } finally {
        btn.disabled = false;
      }
    });

    const refreshArchive = async () => {
      const archEl = host.querySelector<HTMLElement>('#twin-archive');
      if (!archEl) return;
      try {
        this.archivedRuns = await listTwinRuns();
        archEl.innerHTML = this.renderArchiveList();
        archEl.querySelectorAll<HTMLButtonElement>('[data-del-twin]').forEach(b => {
          b.addEventListener('click', async () => {
            await deleteTwinRun(b.dataset.delTwin!);
            await refreshArchive();
          });
        });
      } catch {
        /* backend offline */
      }
    };

    const bindCsvUpload = (inputId: string, textareaId: string) => {
      host.querySelector<HTMLInputElement>(inputId)?.addEventListener('change', async ev => {
        const file = (ev.currentTarget as HTMLInputElement).files?.[0];
        if (!file) return;
        const ta = host.querySelector<HTMLTextAreaElement>(textareaId);
        if (ta) ta.value = await file.text();
        (ev.currentTarget as HTMLInputElement).value = '';
      });
    };
    bindCsvUpload('#twin-plc-file', '#twin-plc-csv');
    bindCsvUpload('#twin-qc-file', '#twin-qc-csv');

    host.querySelector<HTMLButtonElement>('#twin-refresh-btn')?.addEventListener('click', () => {
      void refreshArchive();
    });

    host.querySelector<HTMLButtonElement>('#twin-replay-btn')?.addEventListener('click', async e => {
      if (!sim) return;
      const btn = e.currentTarget as HTMLButtonElement;
      const out = host.querySelector<HTMLElement>('#twin-output');
      if (!out) return;
      btn.disabled = true;
      out.innerHTML = '<p class="field-hint">正在按 PLC 工艺日志回放炉次并与质检数据比对...</p>';
      try {
        const name = host.querySelector<HTMLInputElement>('#twin-run-name')?.value ?? '工业炉次';
        const furnaceId = host.querySelector<HTMLInputElement>('#twin-furnace-id')?.value ?? 'CVI-01';
        const plcCsv = host.querySelector<HTMLTextAreaElement>('#twin-plc-csv')?.value ?? '';
        const qcCsv = host.querySelector<HTMLTextAreaElement>('#twin-qc-csv')?.value ?? '';
        const calibrate = Boolean(host.querySelector<HTMLInputElement>('#twin-calibrate')?.checked);
        this.twinReplay = await replayDigitalTwin({
          name,
          furnaceId,
          config: sim.config,
          arrangement: arrangement ?? undefined,
          plcCsv,
          qcCsv,
          calibrate,
          saveToArchive: true,
        });
        out.innerHTML = renderTwinReplay(this.twinReplay);
        await refreshArchive();
      } catch (err) {
        out.innerHTML = `<p class="field-hint">${escapeHtml((err as Error).message)}</p>`;
      } finally {
        btn.disabled = false;
      }
    });
  }
}

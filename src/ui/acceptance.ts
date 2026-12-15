import type { SimulationDiagnostics } from '../model.ts';
import { escapeHtml } from './dom.ts';

type Metric = { value: number | null; limit: number; stretch: number; passed: boolean | null };
type Audit = NonNullable<SimulationDiagnostics['numericalAudit']>;
type RadialPoint = {
  radiusMm: number;
  targetDensityGcm3: number;
  predictedDensityGcm3: number;
  densityErrorGcm3: number;
};
type Benchmark = {
  id: string;
  knownGap: string;
  target: { finalTotalPorosityPct: number; transientDensityGcm3?: unknown[]; radialDensityGcm3?: unknown[] };
  prediction?: { finalPorosityPct: number; audit?: Audit; radialDensityProfile?: RadialPoint[] };
  error?: { densityGainRelativePct: number; transientMeanAbsDensityGainRelativePct: number | null; radialRmsDensityErrorGcm3: number | null };
};

const labels = {
  meanGainPct: '平均增密误差',
  worstEndpointPct: '最大端点误差',
  worstRadialRMSE: '最大径向 RMSE',
  worstCarbonPct: '最大碳收支差',
} as const;

export type Matrix = {
  quantitativeCases: Benchmark[];
  hydrogenSiteSaturation?: boolean;
  developmentMetrics?: Record<keyof typeof labels, Metric> | null;
  scorecard?: { protocol: string; metrics: Record<keyof typeof labels, Metric> } | null;
};

function radialTable(points?: RadialPoint[]): string {
  if (!points?.length) return '';
  const signed = (value: number) => `${value > 0 ? '+' : ''}${value.toFixed(3)}`;
  const inner = points[0], outer = points[points.length - 1];
  return `<table class="radial-table">
    <caption>径向密度 · g/cm³</caption>
    <thead><tr><th>半径</th><th>文献</th><th>预测</th><th>预测偏差</th></tr></thead>
    <tbody>${points.map(p => `<tr><th scope="row">${p.radiusMm.toFixed(1)} mm</th>
      <td>${p.targetDensityGcm3.toFixed(3)}</td><td>${p.predictedDensityGcm3.toFixed(3)}</td>
      <td>${signed(p.densityErrorGcm3)}</td></tr>`).join('')}</tbody>
    ${points.length > 1 ? `<tfoot><tr><th scope="row">内 − 外</th>
      <td>${signed(inner.targetDensityGcm3 - outer.targetDensityGcm3)}</td>
      <td>${signed(inner.predictedDensityGcm3 - outer.predictedDensityGcm3)}</td>
      <td>${signed(inner.densityErrorGcm3 - outer.densityErrorGcm3)}</td></tr></tfoot>` : ''}
  </table>`;
}

export function carbonStatus(audit?: Audit): string {
  if (audit?.carbonImbalancePct == null) return '无碳收支数据';
  const pct = audit.carbonImbalancePct;
  if (audit.carbonLimitPct == null) return `碳差 ${pct.toPrecision(3)}%`;
  return `碳差 ${pct.toPrecision(3)}% · ${pct <= audit.carbonLimitPct ? '达标' : '超限'}`;
}

export function auditSummary(audit?: Audit): string {
  if (!audit) return '';
  const failed = audit.carbonImbalancePct != null && audit.carbonLimitPct != null
    && audit.carbonImbalancePct > audit.carbonLimitPct;
  return `<section class="audit-summary">
    <h3>当前工况 · 数值检查</h3>
    <p class="${failed ? 'audit-warn' : ''}">${carbonStatus(audit)}${audit.carbonLimitPct == null ? '' : `（限值 ${audit.carbonLimitPct}%）`}</p>
    <dl class="audit-values">
      <dt>累计碳差</dt><dd>${audit.carbonImbalanceG.toPrecision(4)} g</dd>
      <dt>最大流量不平衡</dt><dd>${audit.maxFlowImbalancePct.toPrecision(3)}%</dd>
      <dt>固体质量差</dt><dd>${audit.solidInventoryDefectG.toPrecision(3)} g</dd>
      <dt>最大能量方程差</dt><dd>${audit.maxAbsEnergyEquationDefectW.toPrecision(3)} W</dd>
    </dl>
    ${failed ? '<p>先核查出口和沉积积分，再加密时间步。不要用流量平衡代替碳守恒。</p>' : ''}
  </section>`;
}

function scorecard(score: NonNullable<Matrix['scorecard']>): string {
  const keys = Object.keys(labels) as (keyof typeof labels)[];
  const passed = keys.filter(k => score.metrics[k].passed === true).length;
  return `<div class="score-header"><strong>${escapeHtml(score.protocol)} · 标准网格</strong><span>${passed} / ${keys.length} 达标</span></div>
    <div class="score-grid">${keys.map(key => {
      const metric = score.metrics[key];
      const unit = key === 'worstRadialRMSE' ? ' g/cm³' : '%';
      const state = metric.passed == null ? 'unknown' : metric.passed ? 'pass' : 'fail';
      return `<div class="score-cell" data-state="${state}">
        <span>${labels[key]}</span>
        <strong>${metric.value == null ? '—' : metric.value.toFixed(key === 'worstRadialRMSE' ? 3 : 2) + unit}</strong>
        <span>${metric.passed == null ? '缺数据' : metric.passed ? '达标' : '未达标'} · ≤ ${metric.limit}${unit}</span>
        <small>进阶 ≤ ${metric.stretch}${unit}</small>
      </div>`;
    }).join('')}</div>`;
}

export function validationTable(catalog: Matrix, run?: Matrix, grid?: string): string {
  const score = run?.hydrogenSiteSaturation
    ? run.developmentMetrics && { protocol: '样本内试算', metrics: run.developmentMetrics }
    : run?.scorecard;
  return `${run?.hydrogenSiteSaturation ? '<p class="audit-warn">氢气双位点 · Li 数据参与模型开发，不计入固定验收，不是独立验证。</p>' : ''}
    ${score ? scorecard(score) : `<p class="field-hint">${run ? `本次为${escapeHtml(grid ?? '')}网格试算，不计入固定指标。` : '运行标准网格获得四项固定指标。'}</p>`}
    <p class="field-hint">文献代理案例，不代表当前工况。平均增密误差按案例等权，Tang 取曲线均值，其余取端点绝对值。展开案例查看假设。</p>
    <div class="score-header"><span>案例 / 超限项</span><span>端点增密误差</span></div>
    <div class="case-list">${catalog.quantitativeCases.map(row => {
      const measured = run?.quantitativeCases.find(r => r.id === row.id);
      const error = measured?.error;
      const radial = error?.radialRmsDensityErrorGcm3;
      const transient = error?.transientMeanAbsDensityGainRelativePct;
      const gain = error?.densityGainRelativePct;
      const format = (value?: number | null) => value == null ? '—' : `${value.toFixed(2)}%`;
      const values = score?.metrics;
      const failures = values ? [
        gain != null && Math.abs(gain) > values.worstEndpointPct.limit && '端点',
        radial != null && radial > values.worstRadialRMSE.limit && '径向',
        (measured?.prediction?.audit?.carbonImbalancePct ?? 0) > values.worstCarbonPct.limit && '碳差',
      ].filter(Boolean) : [];
      return `<details class="case-row"><summary><span>${escapeHtml(row.id)}</span>
        ${failures.length ? `<span class="audit-warn">${failures.join(' / ')}超限</span>` : ''}
        <b>${format(gain)}</b></summary>
        <dl class="audit-values">
          <dt>端点增密误差</dt><dd>${format(gain)}</dd>
          ${row.target.transientDensityGcm3?.length ? `<dt>曲线平均误差</dt><dd>${format(transient)}</dd>` : ''}
          ${row.target.radialDensityGcm3?.length ? `<dt>径向 RMSE</dt><dd>${radial == null ? '—' : `${radial.toFixed(3)} g/cm³`}</dd>` : ''}
          <dt>目标 / 预测孔隙率</dt><dd>${format(row.target.finalTotalPorosityPct)} / ${format(measured?.prediction?.finalPorosityPct)}</dd>
          <dt>碳收支差</dt><dd>${format(measured?.prediction?.audit?.carbonImbalancePct)}</dd>
        </dl>${radialTable(measured?.prediction?.radialDensityProfile)}<p>${escapeHtml(row.knownGap)}</p></details>`;
    }).join('')}</div>`;
}

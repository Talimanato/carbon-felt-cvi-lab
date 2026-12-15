import type { SimulationDiagnostics, SiteSaturation } from '../model.ts';
import { escapeHtml } from './dom.ts';

type Metric = { value: number | null; limit: number; stretch: number; passed: boolean | null };
type Audit = NonNullable<SimulationDiagnostics['numericalAudit']>;
type TransferSource = { paper: string; doi: string; knownGap: string };
type Comparison = {
  rmseGcm3: number;
  maxAbsErrorGcm3: number;
  topMinusBottom?: { targetGcm3: number; predictedGcm3: number };
  points: { targetDensityGcm3: number; predictedDensityGcm3: number; timeHours?: number; layer?: number; depthMm?: number }[];
};
export const liBoundaries = {
  proxy: '原炉膛 · 耦合温场',
  isothermal: '原炉膛 · 全域等温',
  'sealed-5mm': '等温封端 · 5 mm · 0.45 m/s',
  'sealed-2mm-fixed-flow': '等温封端 · 2 mm · 保持 0.846 SLM',
  'sealed-2mm': '等温封端 · 2 mm · 0.45 m/s',
};
type RadialPoint = {
  radiusMm: number;
  targetDensityGcm3: number;
  predictedDensityGcm3: number;
  densityErrorGcm3: number;
};
type Benchmark = {
  id: string;
  paper?: string;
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
  li2008Source?: TransferSource;
  li2008Transfer?: {
    source: TransferSource;
    macroSteps: number;
    boundary?: keyof typeof liBoundaries;
    minIterations?: number;
    cases: {
      fiberVolumeFractionPct: number;
      flowSLM?: number;
      inletAreaMm2?: number;
      hotEquivalentVelocityMS?: number;
      speciesIterations?: number;
      audit?: Pick<Audit, 'carbonImbalancePct' | 'carbonLimitPct'>;
      curve: Comparison;
      profiles: (Comparison & { timeHours: number })[];
    }[];
  } | null;
  contextualPapers?: {
    paper: string;
    doi?: string;
    use: string;
    sourceLocation?: string;
    observations?: unknown[];
  }[];
  hydrogenSiteSaturation?: SiteSaturation;
  developmentMetrics?: Record<keyof typeof labels, Metric> | null;
  scorecard?: { protocol: string; metrics: Record<keyof typeof labels, Metric> } | null;
};

const siteModels: [SiteSaturation, string][] = [
  [false, '名义模型'],
  [true, '入口氢双位点（试算）'],
  ['local', '局部温氢饱和（试算）'],
];

export function siteModelOptions(selected: SiteSaturation = false): string {
  return siteModels.map(([value, label]) =>
    `<option value="${value}" ${selected === value ? 'selected' : ''}>${label}</option>`).join('');
}

export function parseSiteModel(value: string): SiteSaturation {
  const model = siteModels.find(([mode]) => String(mode) === value);
  if (!model) throw new Error('未知表面反应模型');
  return model[0];
}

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

function transferTable(catalog: Matrix, run?: Matrix): string {
  const result = run?.li2008Transfer;
  const source = result?.source ?? catalog.li2008Source;
  if (!source) return '';
  const port = result?.cases[0];
  const signed = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(4)}`;
  const comparison = (label: string, group: Comparison) => `<details class="case-row">
    <summary><span>${label} · ${group.points.length} 点</span><b>${group.rmseGcm3.toFixed(3)}</b></summary>
    ${group.topMinusBottom ? `<p class="field-hint">顶段 − 底段（各四点均值）· 实验 ${signed(group.topMinusBottom.targetGcm3)}，
      预测 ${signed(group.topMinusBottom.predictedGcm3)} g/cm³</p>` : ''}
    <table class="radial-table">
      <caption>最大绝对偏差 ${group.maxAbsErrorGcm3.toFixed(3)} g/cm³</caption>
      <thead><tr><th>时刻 / 位置</th><th>实验</th><th>预测</th></tr></thead>
      <tbody>${group.points.map(p => `<tr><th scope="row">${p.timeHours != null ? `${Number(p.timeHours)} h`
        : `第 ${Number(p.layer)} 段 · ${Number(p.depthMm)} mm`}</th>
        <td>${p.targetDensityGcm3.toFixed(3)}</td><td>${p.predictedDensityGcm3.toFixed(3)}</td></tr>`).join('')}</tbody>
    </table></details>`;
  return `<section><h4>Li 2008 · 跨工况复核，不计分</h4>
    <p class="field-hint">${escapeHtml(source.paper)} · DOI ${escapeHtml(source.doi)}<br>${escapeHtml(source.knownGap)}</p>
    ${result ? `<p class="field-hint">${escapeHtml(liBoundaries[result.boundary ?? 'proxy'])}
      ${port?.flowSLM != null && port.inletAreaMm2 != null && port.hotEquivalentVelocityMS != null
        ? `<br>${port.flowSLM.toFixed(4)} SLM · 网格入口 ${port.inletAreaMm2.toFixed(1)} mm² · 折算至 1368 K 为 ${port.hotEquivalentVelocityMS.toFixed(3)} m/s` : ''}</p>
      <div class="score-header"><span>${result.macroSteps} 宏步${port?.speciesIterations ? ` · 组分迭代 ${port.speciesIterations} 次` : ''} · 实验符号读图</span><span>RMSE (g/cm³)</span></div>
      ${result.cases.map(row => {
        const pct = row.audit?.carbonImbalancePct, limit = row.audit?.carbonLimitPct;
        const label = `${row.fiberVolumeFractionPct.toFixed(1)}%`;
        const warning = pct != null && limit != null && pct > limit
          ? `<p class="audit-warn">${label} 累计碳差 ${pct.toFixed(3)}% 超过 ${limit}% 限值</p>` : '';
        return warning + comparison(`纤维 ${label} · 均密度`, row.curve)
          + row.profiles.map(group => comparison(`${label} · ${Number(group.timeHours)} h 剖面`, group)).join('');
      }).join('')}`
      : '<p class="field-hint">勾选加跑后查看均密度曲线和 30 / 90 h 切片误差。</p>'}
  </section>`;
}

export function validationTable(catalog: Matrix, run?: Matrix, grid?: string): string {
  const cases = catalog.quantitativeCases;
  const sources = new Set(cases.map(row => row.paper).filter(Boolean));
  const radialCount = cases.reduce((n, row) => n + (row.target.radialDensityGcm3?.length ?? 0), 0);
  const references = catalog.contextualPapers ?? [];
  const score = run?.hydrogenSiteSaturation
    ? run.developmentMetrics && { protocol: '样本内试算', metrics: run.developmentMetrics }
    : run?.scorecard;
  const trial = run?.hydrogenSiteSaturation === 'local'
    ? '局部温氢饱和 · Li、Tang 等数据参与模型开发' : '入口氢双位点 · Li 数据参与模型开发';
  return `${run?.hydrogenSiteSaturation ? `<p class="audit-warn">${trial}，不计入固定验收，不是独立验证。</p>` : ''}
    ${score ? scorecard(score) : `<p class="field-hint">${run ? `本次为${escapeHtml(grid ?? '')}网格试算，不计入固定指标。` : '运行标准网格获得四项固定指标。'}</p>`}
    <p class="field-hint">${sources.size ? `${sources.size} 篇来源 · ` : ''}${cases.length} 个单件代理案例 · ${radialCount} 个径向测点。未验证多层、料架或圆筒的实测精度。</p>
    <p class="field-hint">平均增密误差按案例等权，Tang 取曲线均值，其余取端点绝对值。展开案例查看假设。</p>
    <div class="score-header"><span>案例 / 超限项</span><span>端点增密误差</span></div>
    <div class="case-list">${cases.map(row => {
      const measured = run?.quantitativeCases.find(r => r.id === row.id);
      const error = measured?.error;
      const radial = error?.radialRmsDensityErrorGcm3;
      const transient = error?.transientMeanAbsDensityGainRelativePct;
      const gain = error?.densityGainRelativePct;
      const format = (value?: number | null) => {
        if (value == null) return '—';
        return `${value !== 0 && Math.abs(value) < 0.01 ? value.toPrecision(2) : value.toFixed(2)}%`;
      };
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
    }).join('')}</div>
    ${transferTable(catalog, run)}
    ${references.length ? `<details><summary>补充来源（${references.length}）· 不计分</summary>
      ${references.map(ref => `<p><b>${escapeHtml(ref.paper)}</b>
        ${ref.observations?.length ? ` · ${ref.observations.length} 条记录` : ''}
        ${ref.doi ? `<br>DOI ${escapeHtml(ref.doi)}` : ''}
        <br>${escapeHtml(ref.sourceLocation ?? '')} ${escapeHtml(ref.use)}</p>`).join('')}
      <p class="field-hint">导出基准 JSON 可查看原始摘录字段。记录数不是独立炉次数。</p>
    </details>` : ''}`;
}

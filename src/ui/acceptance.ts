import type {
  BoundaryAudit,
  FiberOrientation,
  InletAreaBasis,
  InletControlMode,
  InletVelocityTemperatureBasis,
  KineticsModel,
  MicrostructureModel,
  NumericalAudit,
  SiteSaturation,
  SpeciesConvergenceMode,
  SpeciesConvergenceStep,
  SpeciesConvergenceSummary,
  SpeciesStopReason,
} from '../model.ts';
import { escapeHtml } from './dom.ts';

type Metric = { value: number | null; limit: number; stretch: number; passed: boolean | null };
type Audit = NumericalAudit;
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
  prediction?: {
    finalPorosityPct: number;
    audit?: Audit;
    boundaryAudit?: BoundaryAudit;
    speciesConvergenceSteps?: SpeciesConvergenceStep[];
    radialDensityProfile?: RadialPoint[];
  };
  error?: { densityGainRelativePct: number; transientMeanAbsDensityGainRelativePct: number | null; radialRmsDensityErrorGcm3: number | null };
};

const labels = {
  meanGainPct: '平均增密误差',
  worstEndpointPct: '最大端点误差',
  worstRadialRMSE: '最大径向 RMSE',
  worstCarbonPct: '最大碳收支差',
} as const;

const stopReasonLabels: Record<SpeciesStopReason, string> = {
  converged: '已收敛',
  fixed_completed: '固定迭代完成',
  max_iterations: '达到迭代上限 (max_iterations)',
  oscillating: '持续振荡 (oscillating)',
  diverging: '发散 (diverging)',
  non_finite: '非有限值 (non_finite)',
  no_reaction: '无反应/惰性 (no_reaction)',
  skipped: '跳过求解 (skipped)',
  cancelled: '已中止 (cancelled)',
};

const failedStopReasons = new Set<SpeciesStopReason>([
  'max_iterations',
  'oscillating',
  'diverging',
  'non_finite',
  'cancelled',
]);

const speciesMetricLabels: Record<string, string> = {
  precursor: '前驱体',
  ethylene: '乙烯 C₂H₄',
  acetylene: '乙炔 C₂H₂',
  pah: '芳烃 PAH',
  hydrogen: '氢气 H₂',
  depositionField: '局部沉积率',
  depositionIntegral: '总沉积速率',
  depositionRate: '局部沉积率',
};

export const RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION = 0.7;
export const RECOMMENDED_INLET_VELOCITY_MS = 0.45;

export const INLET_VELOCITY_TEMP_BASIS_LABELS: Record<InletVelocityTemperatureBasis, string> = {
  'hot-setpoint': '热态设定温度',
  inlet: '实际入口温度',
};

export const INLET_AREA_BASIS_LABELS: Record<InletAreaBasis, string> = {
  'open-grid': '网格自由开口面积',
  nominal: '名义几何面积',
};

export const MICROSTRUCTURE_MODEL_LABELS: Record<MicrostructureModel, string> = {
  legacy: 'legacy（默认 / CVI-7/1 固定基线）',
  'ts-bosanquet': 'ts-bosanquet（M3-A1 试算：TS 双扭曲度 + 纤维取向张量）',
  'rikvold-stell-ts': 'rikvold-stell-ts（M3-A3 实验：Rikvold–Stell Sv + TS 传输）',
};

export const KINETICS_MODEL_LABELS: Record<KineticsModel, string> = {
  legacy: 'legacy（默认 / CVI-7/1 固定基线）',
  'm3-lh-saturated': 'm3-lh-saturated（M3 试算：单活性位 LH + 壁面自由基饱和）',
  'm3-lh-pathway': 'm3-lh-pathway（M3 试算：竞争 LH + GRI 1% C₂H₄ 全路径）',
};

export const FIBER_ORIENTATION_LABELS: Record<FiberOrientation, string> = {
  isotropic: '各向同性',
  'planar-xy': '平面铺层 (XZ/针刺)',
  'axial-y': '轴向纤维 (Y)',
  'cylindrical-radial': '缠绕圆筒 (R/θ/Y)',
};

const blockageStatusLabels: Record<string, string> = {
  open: '通畅 (open)',
  'partially-occluded': '部分遮挡 (partially-occluded)',
  blocked: '完全堵塞 (blocked)',
};

export function inletVelocityOnModeSwitch(
  nextMode: InletControlMode,
  currentVelocity: number,
): number | null {
  if (nextMode !== 'velocity') return null;
  if (!Number.isFinite(currentVelocity) || currentVelocity <= 0 || currentVelocity > 50) {
    return RECOMMENDED_INLET_VELOCITY_MS;
  }
  return null;
}

export function speciesRelaxationOnModeSwitch(
  previousMode: SpeciesConvergenceMode,
  nextMode: SpeciesConvergenceMode,
  currentRelaxation: number,
  fixedRelaxation = 1,
): number | null {
  if (nextMode === 'fixed') return fixedRelaxation;
  if (
    previousMode === 'fixed'
    && nextMode === 'adaptive'
    && (!Number.isFinite(currentRelaxation) || Math.abs(currentRelaxation - fixedRelaxation) < 1e-12)
  ) {
    return RECOMMENDED_ADAPTIVE_SPECIES_RELAXATION;
  }
  return null;
}

export function isSpeciesConvergenceFailed(summary?: SpeciesConvergenceSummary | null): boolean {
  return Boolean(summary && (summary.failedSteps > 0 || summary.speciesConverged === false));
}

export function isSpeciesStepFailed(step: SpeciesConvergenceStep): boolean {
  return step.converged === false || failedStopReasons.has(step.stopReason);
}

export function speciesStopReasonLabel(reason?: string | null): string {
  if (!reason) return '—';
  return stopReasonLabels[reason as SpeciesStopReason] ?? reason;
}

export function speciesMetricLabel(name?: string | null): string {
  if (!name) return '—';
  return speciesMetricLabels[name] ?? name;
}

function formatHours(value: number): string {
  return Number.isFinite(value) ? String(Number(value.toFixed(2))) : '—';
}

function formatCompact(value: number): string {
  return Number.isFinite(value) ? String(Number(value.toPrecision(3))) : '—';
}

function formatMetric(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3) return value.toExponential(2);
  return value.toPrecision(3);
}

function formatFixed(value: number | null | undefined, digits: number): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits);
}

function formatPct(value: number | null | undefined, digits = 2, signed = false): string {
  if (value == null || !Number.isFinite(value)) return '—';
  const sign = signed && value > 0 ? '+' : '';
  const body = value !== 0 && Math.abs(value) < 0.01 ? value.toPrecision(2) : value.toFixed(digits);
  return `${sign}${body}%`;
}

function formatFlux(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  return Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3 ? value.toExponential(3) : value.toPrecision(4);
}

export function boundaryAuditSummary(audit?: BoundaryAudit | null, title = '入口边界与通量核对'): string {
  if (!audit) return '';
  const std = audit.slmStandard;
  const g = audit.geometry;
  const t = audit.thermalState;
  const fv = audit.flowAndVelocity;
  const fc = audit.fluxConservation;
  const tempBasisLabel = INLET_VELOCITY_TEMP_BASIS_LABELS[audit.inletVelocityTemperatureBasis] ?? audit.inletVelocityTemperatureBasis;
  const areaBasisLabel = INLET_AREA_BASIS_LABELS[audit.inletAreaBasis] ?? audit.inletAreaBasis;
  const controlLabel = audit.controlMode === 'velocity'
    ? `给定入口速度 m/s · ${tempBasisLabel} · ${areaBasisLabel}`
    : '给定标准流量 SLM';
  const regionEntries = Object.entries(g.inletRegionCounts ?? {});
  const regionText = regionEntries.length ? `（${regionEntries.map(([k, v]) => `${k}:${v}`).join(', ')}）` : '';
  const areaWarn = g.openVsNominalAreaPct != null && Math.abs(g.openVsNominalAreaPct) > 15;
  const occlusionWarn = (g.occludedAreaFraction ?? 0) > 0 || g.blockageStatus !== 'open' || g.inletFallbackRelocated;
  const tempWarn = t.inletTempUniform === false;
  const massErrWarn = fc.discreteFlowMassRelErrPct != null && Math.abs(fc.discreteFlowMassRelErrPct) > 0.1;
  const carbonErrWarn = fc.discreteSpeciesCarbonRelErrPct != null && Math.abs(fc.discreteSpeciesCarbonRelErrPct) > 0.1;
  const volDiffWarn = fc.flowVsSpeciesInletVolRelDiffPct != null && Math.abs(fc.flowVsSpeciesInletVolRelDiffPct) > 0.05;
  const tangentialWarn = fc.outletTangentialFlowFractionPct != null && fc.outletTangentialFlowFractionPct > 10;
  const tRange = t.inletTempMinK != null && t.inletTempMaxK != null && Math.abs(t.inletTempMaxK - t.inletTempMinK) > 0.1
    ? ` [${formatFixed(t.inletTempMinK, 1)}–${formatFixed(t.inletTempMaxK, 1)} K]`
    : '';
  const velocityRatio = fv.hotToActualVelocityRatio != null ? ` · ${formatFixed(fv.hotToActualVelocityRatio, 2)}×` : '';
  const nominalHot = fv.hotEquivalentVelocityNominalMs != null
    ? `（名义 ${formatFixed(fv.hotEquivalentVelocityNominalMs, 4)} m/s）`
    : '';
  const specifiedNote = fv.specifiedVelocityMs != null
    ? `（指定 ${formatFixed(fv.specifiedVelocityMs, 3)} m/s）`
    : fv.specifiedFlowSlm != null
      ? `（指定 ${formatFixed(fv.specifiedFlowSlm, 4)} SLM）`
      : '';
  const warningsHtml = (audit.warnings ?? []).map(w => `<p class="audit-warn">${escapeHtml(w)}</p>`).join('');
  return `<section class="audit-summary boundary-audit">
    <h4>${escapeHtml(title)}</h4>
    <p class="field-hint">标准总流量 SLM（${formatFixed(std.temperatureK, 2)} K / ${formatFixed(std.pressureKpa, 3)} kPa，R=${std.gasConstantJMolK} J/(mol·K)，V<sub>m</sub>=${formatFixed(std.molarVolumeLPerMol, 5)} L/mol）· ${escapeHtml(controlLabel)}</p>
    ${warningsHtml}
    <dl class="audit-values">
      <dt>名义开口 / 网格自由面积</dt><dd${areaWarn ? ' class="audit-warn"' : ''}>${formatFixed(g.nominalApertureAreaMm2, 2)} / ${formatFixed(g.openGridAreaMm2, 2)} mm²${g.openVsNominalAreaPct != null ? ` (${formatPct(g.openVsNominalAreaPct, 2, true)})` : ''}</dd>
      ${g.nominalApertureBasis ? `<dt>名义口径依据</dt><dd>${escapeHtml(g.nominalApertureBasis)}</dd>` : ''}
      <dt>遮挡占比 / 堵塞状态</dt><dd${occlusionWarn ? ' class="audit-warn"' : ''}>${g.occludedAreaFraction == null ? '—' : `${(g.occludedAreaFraction * 100).toFixed(1)}%`} · ${escapeHtml(blockageStatusLabels[g.blockageStatus] ?? g.blockageStatus)}</dd>
      <dt>入口 / 出口有效单元</dt><dd>${g.inletCellCount} / ${g.outletCellCount}${escapeHtml(regionText)}</dd>
      <dt>实际入口 T_in / 设定 T_set</dt><dd${tempWarn ? ' class="audit-warn"' : ''}>${formatFixed(t.inletTempMeanK, 1)} K / ${formatFixed(t.setpointTempK, 1)} K${audit.isothermal ? '（等温）' : ''}${tRange}</dd>
      <dt>实际速度 u_in / 热态等效 u_hot</dt><dd>${formatFixed(fv.actualInletVelocityMs, 4)} / ${formatFixed(fv.hotEquivalentVelocityOpenGridMs, 4)} m/s${nominalHot}${velocityRatio}</dd>
      <dt>等效标准流量 (SLM)</dt><dd>${formatFixed(fv.effectiveFlowSlm, 4)} SLM${specifiedNote}</dd>
      <dt>解析 / 离散质量入流误差</dt><dd${massErrWarn ? ' class="audit-warn"' : ''}>${formatFlux(fc.analyticalMassFlowKgS)} / ${formatFlux(fc.discreteFlowMassInflowKgS)} kg/s (${formatPct(fc.discreteFlowMassRelErrPct, 3, true)})</dd>
      <dt>解析 / 离散碳摩尔入流误差</dt><dd${carbonErrWarn ? ' class="audit-warn"' : ''}>${formatFlux(fc.analyticalCarbonMolarFlowMolS)} / ${formatFlux(fc.discreteSpeciesCarbonInflowMolS)} mol/s (${formatPct(fc.discreteSpeciesCarbonRelErrPct, 3, true)})</dd>
      <dt>流场 vs 组分入口体积通量差</dt><dd${volDiffWarn ? ' class="audit-warn"' : ''}>${formatPct(fc.flowVsSpeciesInletVolRelDiffPct, 3, true)}</dd>
      <dt>出口切向流占比</dt><dd${tangentialWarn ? ' class="audit-warn"' : ''}>${formatPct(fc.outletTangentialFlowFractionPct, 2)}</dd>
    </dl>
  </section>`;
}

export function speciesFailureCallout(summary: SpeciesConvergenceSummary): string {
  const firstHour = summary.firstFailureTimeHours != null ? ` · 首个 ${formatHours(summary.firstFailureTimeHours)} h` : '';
  const reason = summary.firstFailureReason ? ` · ${speciesStopReasonLabel(summary.firstFailureReason)}` : '';
  return `组分未收敛 · 失败 ${summary.failedSteps} / ${summary.evaluatedSteps} 步${firstHour}${reason}`;
}

export function speciesConvergenceShortStatus(summary?: SpeciesConvergenceSummary | null): string {
  if (!summary) return '';
  if (isSpeciesConvergenceFailed(summary)) return speciesFailureCallout(summary);
  if (summary.mode === 'adaptive') {
    if (summary.speciesConverged === true) {
      return `组分自适应收敛（最大 ${summary.maxIterations} / 总 ${summary.totalIterations} 次）`;
    }
    return '组分自适应未评估（无反应或跳过）';
  }
  return `固定组分迭代（最大 ${summary.maxIterations} / 总 ${summary.totalIterations} 次）`;
}

export function speciesConvergenceStepTable(steps?: SpeciesConvergenceStep[]): string {
  if (!steps?.length) return '';
  return `<div class="table-wrap" tabindex="0" aria-label="每宏步组分收敛明细"><table>
    <caption>每宏步组分收敛记录</caption>
    <thead><tr><th>宏步</th><th>时间 (h)</th><th>模式</th><th>迭代</th><th>状态 / 退出原因</th><th>最差组分</th><th>更新范数</th><th>沉积变化</th><th>瞬时碳差 (%)</th></tr></thead>
    <tbody>${steps.map(step => {
      const failed = isSpeciesStepFailed(step);
      return `<tr${failed ? ' class="audit-warn"' : ''}>
        <td>${step.stepIndex}</td>
        <td>${formatHours(step.timeHours)}</td>
        <td>${step.mode === 'adaptive' ? '自适应' : '固定'}</td>
        <td>${step.iterations}</td>
        <td>${escapeHtml(speciesStopReasonLabel(step.stopReason))}</td>
        <td>${escapeHtml(speciesMetricLabel(step.worstSpecies))}</td>
        <td>${formatMetric(step.updateNorm)}</td>
        <td>${formatMetric(step.depositionChange)}</td>
        <td>${step.instantaneousCarbonImbalancePct == null ? '—' : step.instantaneousCarbonImbalancePct.toPrecision(3)}</td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>`;
}

export type Matrix = {
  quantitativeCases: Benchmark[];
  li2008Source?: TransferSource;
  li2008Transfer?: {
    source: TransferSource;
    macroSteps: number;
    boundary?: keyof typeof liBoundaries;
    minIterations?: number;
    speciesConvergenceMode?: SpeciesConvergenceMode;
    speciesRtol?: number;
    speciesMaxIterations?: number;
    speciesRelaxation?: number;
    microstructureModel?: MicrostructureModel;
    kineticsModel?: KineticsModel;
    fiberOrientation?: FiberOrientation;
    cases: {
      fiberVolumeFractionPct: number;
      flowSLM?: number;
      inletAreaMm2?: number;
      hotEquivalentVelocityMS?: number;
      speciesIterations?: number;
      speciesConvergence?: SpeciesConvergenceSummary | null;
      speciesConvergenceSteps?: SpeciesConvergenceStep[];
      boundaryAudit?: BoundaryAudit;
      audit?: Partial<Audit> & Pick<Audit, 'carbonImbalancePct' | 'carbonLimitPct'>;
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
  inletControlMode?: InletControlMode;
  microstructureModel?: MicrostructureModel;
  kineticsModel?: KineticsModel;
  fiberOrientation?: FiberOrientation;
  speciesConvergenceMode?: SpeciesConvergenceMode;
  speciesRtol?: number;
  speciesMaxIterations?: number;
  speciesRelaxation?: number;
  interpretation?: string;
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

export function microstructureModelOptions(selected: MicrostructureModel = 'legacy'): string {
  return (Object.entries(MICROSTRUCTURE_MODEL_LABELS) as [MicrostructureModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseMicrostructureModel(value: string): MicrostructureModel {
  if (Object.hasOwn(MICROSTRUCTURE_MODEL_LABELS, value)) return value as MicrostructureModel;
  throw new Error('未知微结构传输模型');
}

export function kineticsModelOptions(selected: KineticsModel = 'legacy'): string {
  return (Object.entries(KINETICS_MODEL_LABELS) as [KineticsModel, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseKineticsModel(value: string): KineticsModel {
  if (Object.hasOwn(KINETICS_MODEL_LABELS, value)) return value as KineticsModel;
  throw new Error('未知反应动力学模型');
}

export function fiberOrientationOptions(selected: FiberOrientation = 'isotropic'): string {
  return (Object.entries(FIBER_ORIENTATION_LABELS) as [FiberOrientation, string][])
    .map(([value, label]) => `<option value="${value}" ${selected === value ? 'selected' : ''}>${escapeHtml(label)}</option>`)
    .join('');
}

export function parseFiberOrientation(value: string): FiberOrientation {
  if (Object.hasOwn(FIBER_ORIENTATION_LABELS, value)) return value as FiberOrientation;
  throw new Error('未知纤维取向模型');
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
  const carbonFailed = audit.carbonImbalancePct != null && audit.carbonLimitPct != null
    && audit.carbonImbalancePct > audit.carbonLimitPct;
  const instPct = audit.maxInstantaneousCarbonImbalancePct;
  const instFailed = instPct != null && audit.carbonLimitPct != null && instPct > audit.carbonLimitPct;
  const speciesConv = audit.speciesConvergence ?? null;
  const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
  const limitSuffix = audit.carbonLimitPct == null ? '' : `（限值 ${audit.carbonLimitPct}%）`;
  const carbonLine = speciesFailed
    ? audit.carbonImbalancePct == null
      ? '无累计碳收支数据 · 组分未收敛，数值检查未通过'
      : `累计碳差 ${audit.carbonImbalancePct.toPrecision(3)}%${carbonFailed ? ' · 超限' : ' · 组分未收敛，数值检查未通过'}${limitSuffix}`
    : `${carbonStatus(audit)}${limitSuffix}`;
  const energyDefect = audit.maxAbsEnergyEquationDefectW == null
    ? '—（等温）'
    : `${audit.maxAbsEnergyEquationDefectW.toPrecision(3)} W`;
  return `<section class="audit-summary">
    <h3>当前工况 · 数值检查</h3>
    ${speciesFailed && speciesConv ? `<p class="audit-warn">${escapeHtml(speciesFailureCallout(speciesConv))}</p>` : ''}
    <p class="${carbonFailed || speciesFailed ? 'audit-warn' : ''}">${carbonLine}</p>
    ${!speciesFailed && speciesConv
      ? `<p>${escapeHtml(speciesConvergenceShortStatus(speciesConv))}${speciesConv.mode === 'adaptive'
        ? ` · rtol ${formatCompact(speciesConv.rtol)} · 上限 ${speciesConv.maxIterationsLimit} 次` : ''}</p>` : ''}
    <dl class="audit-values">
      <dt>累计碳差</dt><dd>${audit.carbonImbalanceG.toPrecision(4)} g${audit.carbonImbalancePct != null ? ` (${audit.carbonImbalancePct.toPrecision(3)}%)` : ''}</dd>
      <dt>最大瞬时气相碳差</dt><dd${instFailed ? ' class="audit-warn"' : ''}>${instPct == null ? '—' : `${instPct.toPrecision(3)}%`}</dd>
      <dt>最大流量不平衡</dt><dd>${audit.maxFlowImbalancePct.toPrecision(3)}%</dd>
      <dt>固体质量差</dt><dd>${audit.solidInventoryDefectG.toPrecision(3)} g</dd>
      <dt>最大能量方程差</dt><dd>${energyDefect}</dd>
      ${speciesConv ? `
      <dt>组分收敛模式</dt><dd>${speciesConv.mode === 'adaptive' ? `自适应 (rtol ${formatCompact(speciesConv.rtol)}, ω=${formatCompact(speciesConv.relaxation)})` : '固定迭代'}</dd>
      <dt>组分迭代（最大 / 总计）</dt><dd>${speciesConv.maxIterations} / ${speciesConv.totalIterations} 次</dd>
      <dt>最差组分</dt><dd>${escapeHtml(speciesMetricLabel(speciesConv.worstSpecies))}</dd>
      <dt>最大更新范数</dt><dd${speciesFailed ? ' class="audit-warn"' : ''}>${formatMetric(speciesConv.maxUpdateNorm)}</dd>
      ${speciesFailed ? `
      <dt>未收敛步数</dt><dd class="audit-warn">${speciesConv.failedSteps} / ${speciesConv.evaluatedSteps} 步</dd>
      <dt>首个失败时刻 / 原因</dt><dd class="audit-warn">${speciesConv.firstFailureTimeHours == null ? '—' : `${formatHours(speciesConv.firstFailureTimeHours)} h`} · ${escapeHtml(speciesStopReasonLabel(speciesConv.firstFailureReason))}</dd>` : ''}` : ''}
    </dl>
    ${carbonFailed || instFailed ? '<p>先核查出口和沉积积分，再加密时间步。不要用流量平衡代替碳守恒。</p>' : ''}
    ${speciesFailed ? '<p class="audit-warn">存在组分外迭代未收敛步，请检查每宏步收敛明细，勿将该结果视为稳定数值解。</p>' : ''}
  </section>`;
}

function scorecard(score: NonNullable<Matrix['scorecard']>, hasNumericalFailure = false): string {
  const keys = Object.keys(labels) as (keyof typeof labels)[];
  const passed = keys.filter(k => score.metrics[k].passed === true).length;
  return `<div class="score-header"><strong>${escapeHtml(score.protocol)} · 标准网格</strong>${hasNumericalFailure
    ? '<span class="audit-warn">存在组分未收敛 · 不可采信</span>'
    : `<span>${passed} / ${keys.length} 达标</span>`}</div>
    <div class="score-grid">${keys.map(key => {
      const metric = score.metrics[key];
      const unit = key === 'worstRadialRMSE' ? ' g/cm³' : '%';
      const state = metric.passed == null ? 'unknown'
        : metric.passed ? (hasNumericalFailure ? 'unknown' : 'pass') : 'fail';
      const statusText = metric.passed == null
        ? '缺数据'
        : metric.passed
          ? (hasNumericalFailure ? '组分未收敛（不计通过）' : '达标')
          : '未达标';
      return `<div class="score-cell" data-state="${state}">
        <span>${labels[key]}</span>
        <strong>${metric.value == null ? '—' : metric.value.toFixed(key === 'worstRadialRMSE' ? 3 : 2) + unit}</strong>
        <span>${statusText} · ≤ ${metric.limit}${unit}</span>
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
  const transferAdaptive = result?.speciesConvergenceMode === 'adaptive'
    || Boolean(result?.cases.some(row => row.speciesConvergence?.mode === 'adaptive' || row.audit?.speciesConvergence?.mode === 'adaptive'));
  const transferMicro = result?.microstructureModel ?? run?.microstructureModel;
  const transferKinetics = result?.kineticsModel ?? run?.kineticsModel;
  const transferOrientation = result?.fiberOrientation ?? run?.fiberOrientation;
  const m3TransferParts = [
    transferMicro && transferMicro !== 'legacy' && `微结构 ${MICROSTRUCTURE_MODEL_LABELS[transferMicro] ?? transferMicro}`,
    transferKinetics && transferKinetics !== 'legacy' && `动力学 ${KINETICS_MODEL_LABELS[transferKinetics] ?? transferKinetics}`,
    transferOrientation && transferOrientation !== 'isotropic'
      && `纤维取向 ${FIBER_ORIENTATION_LABELS[transferOrientation] ?? transferOrientation} (${transferOrientation})`,
  ].filter(Boolean) as string[];
  const iterSummary = (() => {
    if (!result) return '';
    if (!transferAdaptive) {
      return port?.speciesIterations ? ` · 组分迭代 ${port.speciesIterations} 次` : '';
    }
    const maxIter = Math.max(0, ...result.cases.map(row =>
      row.speciesConvergence?.maxIterations ?? row.audit?.speciesConvergence?.maxIterations ?? row.speciesIterations ?? 0));
    const totalIter = result.cases.reduce((sum, row) =>
      sum + (row.speciesConvergence?.totalIterations ?? row.audit?.speciesConvergence?.totalIterations ?? 0), 0);
    if (totalIter > 0) return ` · 自适应（最大 ${maxIter} / 总 ${totalIter} 次）`;
    if (maxIter > 0) return ` · 自适应（最大 ${maxIter} 次）`;
    return ' · 自适应试算';
  })();
  const comparison = (label: string, group: Comparison, failed = false) => `<details class="case-row">
    <summary><span>${label} · ${group.points.length} 点</span>${failed ? '<span class="audit-warn">组分未收敛</span>' : ''}<b>${group.rmseGcm3.toFixed(3)}</b></summary>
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
        ? `<br>${port.flowSLM.toFixed(4)} SLM（273.15 K / 101.325 kPa） · 网格入口 ${port.inletAreaMm2.toFixed(1)} mm² · 折算至 1368 K 为 ${port.hotEquivalentVelocityMS.toFixed(3)} m/s` : ''}
      ${transferAdaptive && (result.speciesRtol != null || result.speciesMaxIterations != null || result.speciesRelaxation != null)
        ? `<br>自适应组分收敛试算 · rtol ${formatCompact(result.speciesRtol ?? 1e-3)} · 上限 ${result.speciesMaxIterations ?? 40} 次 · ω=${formatCompact(result.speciesRelaxation ?? 1)}` : ''}
      ${m3TransferParts.length ? `<br>M3 试算配置：${escapeHtml(m3TransferParts.join(' · '))}` : ''}</p>
      <div class="score-header"><span>${result.macroSteps} 宏步${iterSummary} · 实验符号读图</span><span>RMSE (g/cm³)</span></div>
      ${result.cases.map(row => {
        const pct = row.audit?.carbonImbalancePct, limit = row.audit?.carbonLimitPct;
        const instPct = row.audit?.maxInstantaneousCarbonImbalancePct;
        const label = `${row.fiberVolumeFractionPct.toFixed(1)}%`;
        const speciesConv = row.speciesConvergence ?? row.audit?.speciesConvergence ?? null;
        const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
        const carbonWarn = pct != null && limit != null && pct > limit
          ? `<p class="audit-warn">${label} 累计碳差 ${pct.toFixed(3)}% 超过 ${limit}% 限值</p>` : '';
        const instWarn = instPct != null && limit != null && instPct > limit
          ? `<p class="audit-warn">${label} 最大瞬时气相碳差 ${instPct.toFixed(3)}% 超过 ${limit}% 限值</p>` : '';
        const speciesBanner = speciesFailed && speciesConv
          ? `<p class="audit-warn">${label} ${escapeHtml(speciesFailureCallout(speciesConv))}（最大 ${speciesConv.maxIterations} / 总 ${speciesConv.totalIterations} 次，RMSE 不可采信）</p>`
          : transferAdaptive && speciesConv
            ? `<p class="field-hint">${label} ${escapeHtml(speciesConvergenceShortStatus(speciesConv))}${speciesConv.maxUpdateNorm != null ? ` · 最大更新范数 ${formatMetric(speciesConv.maxUpdateNorm)}` : ''}</p>`
            : '';
        const boundaryDetails = row.boundaryAudit
          ? `<details class="case-row"><summary><span>纤维 ${label} · 入口边界核对</span>${row.boundaryAudit.warnings?.length ? `<span class="audit-warn">${row.boundaryAudit.warnings.length} 项提示</span>` : '<b>正常</b>'}</summary>${boundaryAuditSummary(row.boundaryAudit, `纤维 ${label} · 入口边界与通量核对`)}</details>`
          : '';
        return speciesBanner + carbonWarn + instWarn + comparison(`纤维 ${label} · 均密度`, row.curve, speciesFailed)
          + row.profiles.map(group => comparison(`${label} · ${Number(group.timeHours)} h 剖面`, group, speciesFailed)).join('')
          + boundaryDetails;
      }).join('')}`
      : '<p class="field-hint">勾选加跑后查看均密度曲线和 30 / 90 h 切片误差。</p>'}
  </section>`;
}

export function validationTable(catalog: Matrix, run?: Matrix, grid?: string): string {
  const cases = catalog.quantitativeCases;
  const sources = new Set(cases.map(row => row.paper).filter(Boolean));
  const radialCount = cases.reduce((n, row) => n + (row.target.radialDensityGcm3?.length ?? 0), 0);
  const references = catalog.contextualPapers ?? [];
  const isSiteTrial = Boolean(run?.hydrogenSiteSaturation);
  const isAdaptive = run?.speciesConvergenceMode === 'adaptive';
  const isVelocityTrial = run?.inletControlMode === 'velocity';
  const isMicroTrial = Boolean(run?.microstructureModel && run.microstructureModel !== 'legacy');
  const isKineticsTrial = Boolean(run?.kineticsModel && run.kineticsModel !== 'legacy');
  const isOrientationTrial = Boolean(run?.fiberOrientation && run.fiberOrientation !== 'isotropic');
  const isTrial = isSiteTrial || isAdaptive || isVelocityTrial || isMicroTrial || isKineticsTrial || isOrientationTrial;
  const trialParts = [
    isSiteTrial && '样本内',
    isAdaptive && '自适应',
    isVelocityTrial && '定速入口',
    isMicroTrial && `M3 微结构(${run!.microstructureModel})`,
    isKineticsTrial && `M3 动力学(${run!.kineticsModel})`,
    isOrientationTrial && `纤维取向(${run!.fiberOrientation})`,
  ].filter(Boolean) as string[];
  const trialProtocol = trialParts.length ? `${trialParts.join(' + ')}试算` : '';
  const score = isTrial
    ? run?.developmentMetrics && { protocol: trialProtocol, metrics: run.developmentMetrics }
    : run?.scorecard;
  const failedCaseCount = (run?.quantitativeCases ?? []).filter(row =>
    isSpeciesConvergenceFailed(row.prediction?.audit?.speciesConvergence)).length;
  const trial = run?.hydrogenSiteSaturation === 'local'
    ? '局部温氢饱和 · Li、Tang 等数据参与模型开发' : '入口氢双位点 · Li 数据参与模型开发';
  return `${isSiteTrial ? `<p class="audit-warn">${trial}，不计入固定验收，不是独立验证。</p>` : ''}
    ${isMicroTrial ? `<p class="audit-warn">M3 微结构试算（${escapeHtml(MICROSTRUCTURE_MODEL_LABELS[run!.microstructureModel!] ?? run!.microstructureModel!)}），不计入固定验收，不生成固定协议通过标记。</p>` : ''}
    ${isKineticsTrial ? `<p class="audit-warn">M3 动力学试算（${escapeHtml(KINETICS_MODEL_LABELS[run!.kineticsModel!] ?? run!.kineticsModel!)}），不计入固定验收，不生成固定协议通过标记。</p>` : ''}
    ${isOrientationTrial ? `<p class="audit-warn">非各向同性纤维取向试算（${escapeHtml(FIBER_ORIENTATION_LABELS[run!.fiberOrientation!] ?? run!.fiberOrientation!)} / ${escapeHtml(run!.fiberOrientation!)}），不计入固定验收，不生成固定协议通过标记。</p>` : ''}
    ${isAdaptive ? `<p class="audit-warn">非线性自适应组分收敛试算（rtol ${formatCompact(run?.speciesRtol ?? 1e-3)}，上限 ${run?.speciesMaxIterations ?? 40} 次，ω=${formatCompact(run?.speciesRelaxation ?? 1)}），不计入固定验收，不生成固定协议通过标记。</p>` : ''}
    ${isVelocityTrial ? '<p class="audit-warn">给定入口速度控制试算（inletControlMode=velocity），不计入固定验收，不生成固定协议通过标记。</p>' : ''}
    ${failedCaseCount > 0 ? `<p class="audit-warn">存在 ${failedCaseCount} 个基准案例组分未收敛，以下误差指标不可作为有效数值结果。</p>` : ''}
    ${score ? scorecard(score, failedCaseCount > 0) : `<p class="field-hint">${run ? `本次为${escapeHtml(grid ?? '')}网格试算，不计入固定指标。` : '运行标准网格获得四项固定指标。'}</p>`}
    <p class="field-hint">${sources.size ? `${sources.size} 篇来源 · ` : ''}${cases.length} 个单件代理案例 · ${radialCount} 个径向测点。未验证多层、料架或圆筒的实测精度。</p>
    <p class="field-hint">平均增密误差按案例等权，Tang 取曲线均值，其余取端点绝对值。展开案例查看假设。</p>
    <div class="score-header"><span>案例 / 超限项</span><span>端点增密误差</span></div>
    <div class="case-list">${cases.map(row => {
      const measured = run?.quantitativeCases.find(r => r.id === row.id);
      const error = measured?.error;
      const audit = measured?.prediction?.audit;
      const speciesConv = audit?.speciesConvergence ?? null;
      const speciesFailed = isSpeciesConvergenceFailed(speciesConv);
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
        (audit?.carbonImbalancePct ?? 0) > values.worstCarbonPct.limit && '碳差',
      ].filter(Boolean) : [];
      return `<details class="case-row"><summary><span>${escapeHtml(row.id)}</span>
        ${speciesFailed ? '<span class="audit-warn">组分未收敛</span>' : ''}
        ${failures.length ? `<span class="audit-warn">${failures.join(' / ')}超限</span>` : ''}
        <b>${format(gain)}</b></summary>
        ${speciesFailed && speciesConv ? `<p class="audit-warn">${escapeHtml(speciesFailureCallout(speciesConv))}</p>` : ''}
        <dl class="audit-values">
          <dt>端点增密误差</dt><dd>${format(gain)}</dd>
          ${row.target.transientDensityGcm3?.length ? `<dt>曲线平均误差</dt><dd>${format(transient)}</dd>` : ''}
          ${row.target.radialDensityGcm3?.length ? `<dt>径向 RMSE</dt><dd>${radial == null ? '—' : `${radial.toFixed(3)} g/cm³`}</dd>` : ''}
          <dt>目标 / 预测孔隙率</dt><dd>${format(row.target.finalTotalPorosityPct)} / ${format(measured?.prediction?.finalPorosityPct)}</dd>
          <dt>碳收支差</dt><dd>${format(audit?.carbonImbalancePct)}</dd>
          ${audit?.maxInstantaneousCarbonImbalancePct !== undefined ? `<dt>最大瞬时气相碳差</dt><dd>${format(audit.maxInstantaneousCarbonImbalancePct)}</dd>` : ''}
          ${speciesConv ? `
          <dt>组分收敛</dt><dd${speciesFailed ? ' class="audit-warn"' : ''}>${escapeHtml(speciesConvergenceShortStatus(speciesConv))}</dd>
          <dt>组分迭代（最大 / 总计）</dt><dd>${speciesConv.maxIterations} / ${speciesConv.totalIterations} 次</dd>
          ${speciesConv.maxUpdateNorm != null ? `<dt>最大更新范数</dt><dd>${formatMetric(speciesConv.maxUpdateNorm)}</dd>` : ''}` : ''}
        </dl>${boundaryAuditSummary(measured?.prediction?.boundaryAudit)}${radialTable(measured?.prediction?.radialDensityProfile)}<p>${escapeHtml(row.knownGap)}</p></details>`;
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

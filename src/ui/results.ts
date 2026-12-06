import {
  LAYOUT_NAMES,
  layerCount,
  type CalibrationMetric,
  type CalibrationResult,
  type Config,
  type Frame,
  type Simulation,
  type SweepResult,
} from '../model';
import { escapeHtml, icon } from './dom';
import { stagePosition } from '../stage-time';

export interface SweepFormState {
  parameter: string;
  minValue: number;
  maxValue: number;
  steps: number;
  running: boolean;
  progressText?: string;
  progressPct?: number;
  error?: string;
}

export const SWEEP_PARAMS: { value: string; label: string; unit: string; defMin: number; defMax: number }[] = [
  { value: 'temperature', label: '炉控温度', unit: '°C', defMin: 950, defMax: 1180 },
  { value: 'pressure', label: '绝对压力', unit: 'kPa', defMin: 2, defMax: 25 },
  { value: 'fraction', label: '碳源体积分数', unit: '%', defMin: 15, defMax: 65 },
  { value: 'flow', label: '总气体流量', unit: 'SLM', defMin: 2, defMax: 16 },
  { value: 'hours', label: '保温时长', unit: 'h', defMin: 20, defMax: 120 },
  { value: 'coilCurrent', label: '感应线圈电流', unit: 'A', defMin: 180, defMax: 480 },
  { value: 'electrodeCurrent', label: 'E-CVI 电极电流', unit: 'A', defMin: 40, defMax: 220 },
  { value: 'humidityPpm', label: '气氛水分', unit: 'ppm', defMin: 0, defMax: 500 },
];

function frameAt(result: Simulation, frameIndex: number): Frame {
  return result.frames[Math.min(frameIndex, result.frames.length - 1)] ?? result.frames[0];
}

export function chart(result: Simulation, frameIndex: number, baseline: Simulation | null): string {
  const frame = frameAt(result, frameIndex);
  const bFrames = baseline?.frames ?? [];
  const maxTime = Math.max(
    result.config.hours || 1,
    baseline?.config.hours ?? 0,
    ...result.frames.map(f => f.time),
    ...bFrames.map(f => f.time),
  );
  const w = 310;
  const h = 132;
  const densities = [...result.frames, ...bFrames].map(f => f.mean);
  const observedMin = Math.min(...densities);
  const observedMax = Math.max(...densities);
  const pad = Math.max(0.012, (observedMax - observedMin) * 0.18);
  const minD = Math.max(0, observedMin - pad);
  const maxD = observedMax + pad + 0.006;
  const x = (t: number) => 34 + (t / maxTime) * (w - 46);
  const y = (d: number) => h - 18 - ((d - minD) / Math.max(maxD - minD, 0.01)) * (h - 28);
  const line = (frames: Frame[]) => frames.map(f => `${x(f.time).toFixed(1)},${y(f.mean).toFixed(1)}`).join(' ');
  const tx = x(frame.time).toFixed(1);
  const ty = y(frame.mean).toFixed(1);
  const grid = [0, 1, 2, 3]
    .map(i => minD + ((maxD - minD) * i) / 3)
    .map(
      v =>
        `<line x1="34" y1="${y(v).toFixed(1)}" x2="${w - 10}" y2="${y(v).toFixed(1)}" class="chart-grid" />
         <text x="4" y="${(y(v) + 3).toFixed(1)}">${v.toFixed(2)}</text>`,
    )
    .join('');

  return `
    <div class="chart-caption">
      <span>平均密度演化 g/cm³</span>
      <span>供碳 ${frame.suppliedCarbon.toFixed(0)}g · 沉积 ${frame.consumedCarbon.toFixed(0)}g</span>
    </div>
    <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="平均密度随时间变化曲线">
      ${grid}
      ${baseline ? `<polyline points="${line(bFrames)}" class="line-a" />` : ''}
      <polyline points="${line(result.frames)}" class="line-b" />
      <line x1="${tx}" y1="10" x2="${tx}" y2="${h - 18}" class="time-marker" />
      <circle cx="${tx}" cy="${ty}" r="3.5" class="chart-point" />
      <text x="34" y="${h - 4}">0 h</text>
      <text x="${w - 10}" y="${h - 4}" text-anchor="end">${maxTime} h</text>
    </svg>
    ${baseline ? '<div class="chart-key"><span><i class="key-a"></i>方案 A · 对照</span><span><i class="key-b"></i>方案 B · 当前</span></div>' : ''}`;
}

export function layerTable(result: Simulation, frameIndex: number): string {
  const frame = frameAt(result, frameIndex);
  const isRackLayout = result.config.layout === 'rack' || result.config.layout === 'staggered';
  const imported = result.config.feltMesh.length > 0;
  const count = imported ? (frame.layerStats?.length ?? 0)
    : Math.max(layerCount(result.config), frame.layerStats?.length ?? 0);

  const rows = Array.from({ length: count }, (_, idx) => {
    const stat = frame.layerStats?.[idx];
    if (stat) {
      return `<tr>
        <td>${imported ? '导入预制体' : `${isRackLayout ? '工装层' : '碳毡'}${idx + 1}`}</td>
        <td>${stat.mean.toFixed(3)}</td>
        <td>${stat.min.toFixed(2)}–${stat.max.toFixed(2)}</td>
        <td>${stat.kappaRetention != null ? `${stat.kappaRetention.toFixed(0)}%` : '—'}</td>
        <td>${stat.thieleMean != null ? stat.thieleMean.toFixed(2) : '—'}</td>
        <td>${stat.tempMean != null ? stat.tempMean.toFixed(0) : result.config.temperature.toFixed(0)}</td>
      </tr>`;
    }
    // Fallback for offline reduced worker
    const indices = result.cells.flatMap((c, i) => (c.layer === idx ? [i] : []));
    const vol = indices.reduce((s, i) => s + result.cells[i].volume, 0) || 1;
    const mean = indices.reduce((s, i) => s + (frame.densities[i] ?? result.config.initialDensity) * result.cells[i].volume, 0) / vol;
    const vals = indices.map(i => frame.densities[i] ?? result.config.initialDensity);
    const minV = vals.length ? Math.min(...vals) : mean;
    const maxV = vals.length ? Math.max(...vals) : mean;
    return `<tr>
      <td>${isRackLayout ? '工装层' : '碳毡'}${idx + 1}</td>
      <td>${mean.toFixed(3)}</td>
      <td>${minV.toFixed(2)}–${maxV.toFixed(2)}</td>
      <td>—</td>
      <td>—</td>
      <td>${result.config.temperature.toFixed(0)}</td>
    </tr>`;
  }).join('');

  return `<div class="table-wrap"><table>
    <thead><tr><th>${isRackLayout ? '工装位' : '层位'}</th><th>均值</th><th>极差</th><th>渗透保留</th><th>Φ</th><th>T (°C)</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

export function profileChart(result: Simulation, frameIndex: number): string {
  const profiles = result.thicknessProfiles;
  if (!profiles || profiles.length === 0) {
    return `<div class="compare-empty"><p>当前计算核（${result.engine === 'worker-reduced' ? '离线精简核' : '无剖面输出'}）未返回单层厚向结壳剖面，请连接 Python FVM 后端运行。</p></div>`;
  }
  const times = result.voxel?.stageTimes;
  const hour = result.frames[frameIndex]?.time ?? result.config.hours;
  const position = times?.length === profiles.length
    ? stagePosition(times, hour)
    : Math.min(1, Math.max(0, frameIndex / 60)) * (profiles.length - 1);
  const idx = Math.round(position);
  const prof = profiles[idx];
  if (prof.positions.length < 2) {
    return `<div class="compare-empty"><p>网格分辨率偏粗，可将“网格密度”调至标准或精细以查看单层表面-芯部厚度梯度。</p></div>`;
  }

  const w = 310;
  const h = 136;
  const xAt = (pos: number) => 30 + ((pos + 1) * 0.5) * (w - 48);
  const minD = Math.max(0.05, Math.min(...prof.densities) * 0.92);
  const maxD = Math.max(minD + 0.06, Math.max(...prof.densities) * 1.08);
  const yD = (d: number) => h - 20 - ((d - minD) / Math.max(maxD - minD, 0.04)) * (h - 32);

  const maxPhi = Math.max(0.8, ...prof.thiele);
  const yPhi = (p: number) => h - 20 - (Math.min(maxPhi, p) / maxPhi) * (h - 32);

  const ptsD = prof.positions.map((pos, i) => `${xAt(pos).toFixed(1)},${yD(prof.densities[i]).toFixed(1)}`).join(' ');
  const ptsPhi = prof.positions.map((pos, i) => `${xAt(pos).toFixed(1)},${yPhi(prof.thiele[i] ?? 0).toFixed(1)}`).join(' ');

  const meanPhi = prof.thiele.reduce((s, v) => s + v, 0) / prof.thiele.length;
  const regime =
    meanPhi < 0.4
      ? '动力学控制区（渗透充分，无明显结壳）'
      : meanPhi <= 1.2
        ? '反应–扩散混合区（中等表面-芯部梯度）'
        : '强扩散受限区（表面优先致密，需防封孔结壳）';

  return `
    <div class="chart-caption">
      <span>中层厚向密度与 Thiele Φ 剖面</span>
      <strong>结壳比 ${prof.crustingRatio.toFixed(2)}×</strong>
    </div>
    <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="厚向密度与Thiele模数分布">
      <line x1="30" y1="${yD(minD).toFixed(1)}" x2="${w - 18}" y2="${yD(minD).toFixed(1)}" class="chart-grid" />
      <line x1="30" y1="${yD((minD + maxD) * 0.5).toFixed(1)}" x2="${w - 18}" y2="${yD((minD + maxD) * 0.5).toFixed(1)}" class="chart-grid" />
      <line x1="30" y1="12" x2="${w - 18}" y2="12" class="chart-grid" />
      <polyline points="${ptsPhi}" class="line-a" />
      <polyline points="${ptsD}" class="line-b" />
      <text x="4" y="15">${maxD.toFixed(2)}</text>
      <text x="4" y="${h - 20}">${minD.toFixed(2)}</text>
      <text x="30" y="${h - 4}">下表面</text>
      <text x="${w * 0.5}" y="${h - 4}" text-anchor="middle">芯部</text>
      <text x="${w - 18}" y="${h - 4}" text-anchor="end">上表面</text>
    </svg>
    <div class="chart-key">
      <span><i class="key-b"></i>密度 (g/cm³)</span>
      <span><i class="key-a"></i>Thiele Φ (均 ${meanPhi.toFixed(2)})</span>
    </div>
    <p class="field-hint">${regime}</p>`;
}

export function sensorTable(result: Simulation): string {
  const sensors = result.sensors ?? [];
  if (!sensors.length) {
    return `<div class="compare-empty"><p>当前未启用传感器探针或处于精简模式。在左侧“传感器布点”中选择壁面/装填/联合/自定义即可读取模拟测点。</p></div>`;
  }
  const qName: Record<string, string> = {
    temperature: '温度',
    concentration: '碳源',
    speed: '表观流速',
    pressure: '表压',
  };
  return `<div class="table-wrap"><table class="sensor-table">
    <thead><tr><th>探针</th><th>物理量</th><th>真值</th><th>测量值</th><th>±不确定度</th></tr></thead>
    <tbody>${sensors
      .map(
        s => `<tr>
      <td>${escapeHtml(s.label)}<small>(${s.x.toFixed(0)},${s.y.toFixed(0)},${s.z.toFixed(0)})</small></td>
      <td>${escapeHtml(qName[s.quantity] ?? s.quantity)}</td>
      <td>${s.quantity === 'speed' ? s.truth.toFixed(4) : s.truth.toFixed(1)}</td>
      <td>${s.quantity === 'speed' ? s.measured.toFixed(4) : s.measured.toFixed(1)} ${escapeHtml(s.unit)}</td>
      <td class="delta">±${s.quantity === 'speed' ? s.uncertainty.toFixed(4) : s.uncertainty.toFixed(1)}</td>
    </tr>`,
      )
      .join('')}</tbody>
  </table></div>`;
}

export function sweepPanel(sweep: SweepResult | null, state: SweepFormState): string {
  const options = SWEEP_PARAMS.map(
    p => `<option value="${escapeHtml(p.value)}" ${state.parameter === p.value ? 'selected' : ''}>${escapeHtml(p.label)} (${escapeHtml(p.unit)})</option>`,
  ).join('');

  let bodyHtml =
    '<p class="field-hint">配置参数范围并运行参数扫描，可生成密度–均匀性 Pareto 权衡前沿；点击结果行即可载入对应工况并在三维炉膛求解。</p>';

  if (state.error) {
    bodyHtml = `<p class="form-error" role="alert">${escapeHtml(state.error)}</p>`;
  } else if (state.running && state.progressText) {
    bodyHtml = `<p class="field-hint">${escapeHtml(state.progressText)}</p>`;
  } else if (sweep && sweep.points.length > 0) {
    const paramMeta = SWEEP_PARAMS.find(p => p.value === sweep.parameter);
    const paramLabel = paramMeta ? `${paramMeta.label}` : sweep.parameter;

    const w = 310;
    const h = 132;
    const unifs = sweep.points.map(p => p.uniformity);
    const dens = sweep.points.map(p => p.meanDensity);
    const uMin = Math.max(0, Math.min(...unifs) - 4);
    const uMax = Math.min(100, Math.max(...unifs) + 2);
    const dMin = Math.max(0.1, Math.min(...dens) * 0.9);
    const dMax = Math.max(dMin + 0.08, Math.max(...dens) * 1.06);

    const sx = (u: number) => 32 + ((u - uMin) / Math.max(uMax - uMin, 1)) * (w - 48);
    const sy = (d: number) => h - 20 - ((d - dMin) / Math.max(dMax - dMin, 0.04)) * (h - 32);

    const fmtVal = (v: number) => (Math.abs(v) >= 10 ? Number(v.toFixed(1)) : Number(v.toFixed(3)));
    const path = sweep.points.map(p => `${sx(p.uniformity).toFixed(1)},${sy(p.meanDensity).toFixed(1)}`).join(' ');
    const dots = sweep.points
      .map((p, idx) => {
        const cx = sx(p.uniformity).toFixed(1);
        const cy = sy(p.meanDensity).toFixed(1);
        const cls = idx === sweep.recommendedIndex ? 'chart-point sweep-best' : 'chart-point';
        return `<g class="sweep-node" data-sweep-index="${idx}">
          <circle cx="${cx}" cy="${cy}" r="${idx === sweep.recommendedIndex ? 5 : 3.5}" class="${cls}" />
          <text x="${cx}" y="${Number(cy) - 6}" text-anchor="middle">${fmtVal(p.value)}</text>
        </g>`;
      })
      .join('');

    const rows = sweep.points
      .map(
        (p, idx) => `<tr class="sweep-row ${idx === sweep.recommendedIndex ? 'is-best' : ''}" data-sweep-index="${idx}" title="点击载入并求解该工况">
          <td>${fmtVal(p.value)}${idx === sweep.recommendedIndex ? '<small>推荐</small>' : ''}</td>
          <td>${p.meanDensity.toFixed(3)}</td>
          <td>${p.uniformity.toFixed(1)}%</td>
          <td>${p.crustingRatio.toFixed(2)}×</td>
          <td>${p.carbonEfficiencyPct.toFixed(1)}%</td>
        </tr>`,
      )
      .join('');

    bodyHtml = `
      <div class="chart-caption">
        <span>Pareto 权衡: 均匀性 vs 密度</span>
        <span>${escapeHtml(paramLabel)}</span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="工艺参数扫描 Pareto 曲线">
        <line x1="32" y1="${h - 20}" x2="${w - 14}" y2="${h - 20}" class="chart-grid" />
        <line x1="32" y1="14" x2="${w - 14}" y2="14" class="chart-grid" />
        <polyline points="${path}" class="line-b" />
        ${dots}
        <text x="4" y="16">${dMax.toFixed(2)}</text>
        <text x="4" y="${h - 20}">${dMin.toFixed(2)}</text>
        <text x="32" y="${h - 4}">${uMin.toFixed(0)}%</text>
        <text x="${w - 14}" y="${h - 4}" text-anchor="end">${uMax.toFixed(0)}% 均匀</text>
      </svg>
      <div class="table-wrap"><table>
        <thead><tr><th>${escapeHtml(paramLabel)}</th><th>密度</th><th>均匀性</th><th>结壳比</th><th>碳效</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>`;
  }

  const pct = Math.max(0, Math.min(100, Math.round(state.progressPct ?? 0)));
  const progressBar = state.running
    ? `<div class="progress-wrap"><div class="progress-fill" id="sweep-progress-fill" style="width:${pct}%"></div></div>`
    : '';

  return `
    <div class="sweep-controls">
      <div class="field-grid">
        <label class="field"><span>扫描参数</span><select id="sweep-param">${options}</select></label>
        <label class="field"><span>采样点数</span><input id="sweep-steps" type="number" min="3" max="11" step="1" value="${state.steps}"></label>
      </div>
      <div class="field-grid">
        <label class="field"><span>最小值</span><input id="sweep-min" type="number" step="any" value="${state.minValue}"></label>
        <label class="field"><span>最大值</span><input id="sweep-max" type="number" step="any" value="${state.maxValue}"></label>
      </div>
      ${progressBar}
      <div class="run-actions">
        <button type="button" id="run-sweep-btn" class="button primary-action" ${state.running ? 'disabled' : ''}>
          ${icon('chart')}<span>${state.running ? '正在执行多参数求解...' : '运行参数扫描 (Pareto 寻优)'}</span>
        </button>
        ${state.running ? `<button type="button" id="cancel-sweep-btn" class="button cancel-action">${icon('stop')}<span>中止扫描</span></button>` : ''}
      </div>
    </div>
    ${bodyHtml}`;
}


export interface CalibrationFormState {
  metric: CalibrationMetric;
  rawRows: string;
  running: boolean;
  error?: string;
  literatureRunning?: boolean;
  literatureError?: string;
}

export function calibrationPanel(result: CalibrationResult | null, state: CalibrationFormState, literature?: any): string {
  const metricOptions: Array<[CalibrationMetric, string, string]> = [
    ['massGainG', '累计增重', 'g'],
    ['relativeMassGainPct', '相对初始质量增重', '%'],
    ['meanDensity', '平均体积密度', 'g/cm³'],
  ];
  const options = metricOptions.map(([value, label, unit]) =>
    `<option value="${value}" ${state.metric === value ? 'selected' : ''}>${label} (${unit})</option>`,
  ).join('');

  let body = `<p class="field-hint">粘贴论文或实验数据，每行 <code>时间h,数值[,权重]</code>。系统会反演单一沉积动力学系数并给出残差；它不是通用动力学常数。</p>`;
  if (state.error) {
    body = `<p class="form-error" role="alert">${escapeHtml(state.error)}</p>`;
  } else if (state.running) {
    body = '<p class="field-hint">正在执行多轮快速网格正向求解并反演动力学系数，通常需要几十秒...</p>';
  } else if (result) {
    const rows = result.points.map(p => `<tr>
      <td>${p.timeHours.toFixed(1)}</td>
      <td>${p.observedMassGainG.toFixed(2)}</td>
      <td>${p.predictedMassGainG.toFixed(2)}</td>
      <td class="delta">${p.massGainErrorG >= 0 ? '+' : ''}${p.massGainErrorG.toFixed(2)}</td>
      <td>${p.relativeErrorPct.toFixed(1)}%</td>
    </tr>`).join('');
    const qualityLabel = result.quality === 'narrow-window-calibrated'
      ? '窄工况窗口已标定'
      : result.quality === 'approximate-calibrated'
        ? '近似标定（谨慎定量）'
        : '拟合不足（不可定量使用）';
    body = `
      <div class="comparison-summary"><span>拟合系数 kineticScale = <strong>${result.kineticScale.toFixed(3)}×</strong></span><span>${qualityLabel}</span></div>
      <div class="diag-strip calibration-metrics">
        <div><span>RMSE</span><strong>${result.rmseG.toFixed(2)} g</strong></div>
        <div><span>平均相对误差</span><strong>${result.meanRelativeErrorPct.toFixed(1)}%</strong></div>
        <div><span>最大相对误差</span><strong>${result.maxRelativeErrorPct.toFixed(1)}%</strong></div>
      </div>
      <div class="table-wrap"><table>
        <thead><tr><th>t (h)</th><th>实验增重 g</th><th>预测增重 g</th><th>误差</th><th>相对</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      <details class="validation-details"><summary>标定边界与不可辨识参数</summary>
        <ul>${result.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}</ul>
        <p>未拟合：${result.modelMeaning.notFitted.map(escapeHtml).join('、')}</p>
      </details>
      <div class="compare-actions"><button type="button" id="apply-calibration" class="button primary-action">${icon('check')}<span>应用系数并运行正向验证</span></button></div>`;
  }

  return `
    <div class="sweep-controls calibration-controls">
      <div class="field-grid">
        <label class="field"><span>论文数据类型</span><select id="calibration-metric">${options}</select></label>
      </div>
      <label class="field calibration-data-field"><span>数据点（时间h,数值[,权重]）</span><textarea id="calibration-data" rows="5" spellcheck="false" placeholder="24,12.5\n48,22.0\n72,28.4,0.5">${escapeHtml(state.rawRows)}</textarea></label>
      <div class="run-actions">
        <button type="button" id="run-calibration-btn" class="button primary-action" ${state.running ? 'disabled' : ''}>${icon('chart')}<span>${state.running ? '正在标定...' : '反演动力学系数'}</span></button>
        <button type="button" id="run-literature-validation" class="button" ${state.literatureRunning ? 'disabled' : ''}>${icon('check')}<span>${state.literatureRunning ? '正在交叉验证...' : '运行文献交叉验证'}</span></button>
      </div>
    </div>
    ${body}
    ${literatureValidationPanel(literature, state)}`;
}

function literatureValidationPanel(result: any, state: CalibrationFormState): string {
  if (state.literatureError) return `<p class="form-error" role="alert">${escapeHtml(state.literatureError)}</p>`;
  if (!result) {
    return `<details class="validation-details"><summary>跨论文瞬态/端点验证</summary><p>使用 Benzinger 1999 三个端点和 Tang 2018 碳毡 0–120 h 瞬态密度曲线，并要求同一个 kineticScale 同时解释全部工况；Zhang 2002 与 Zhou 2024 作为几何/工况边界交叉检查，不伪造缺失数据。</p></details>`;
  }
  const rows = result.quantitativeCases.map((row: any) => `<tr>
    <td>${escapeHtml(row.id.replace('benzinger1999-', ''))}</td>
    <td>${row.target.timeHours.toFixed(0)}</td>
    <td>${row.target.finalTotalPorosityPct.toFixed(2)}%</td>
    <td>${row.prediction.finalPorosityPct.toFixed(2)}%</td>
    <td class="delta">${row.error.densityGainRelativePct >= 0 ? '+' : ''}${row.error.densityGainRelativePct.toFixed(1)}%${row.error.transientMeanAbsDensityGainRelativePct != null ? `<br><small>曲线平均 ${row.error.transientMeanAbsDensityGainRelativePct.toFixed(1)}%</small>` : ''}</td>
  </tr>`).join('');
  return `<details class="validation-details" open><summary>跨论文瞬态/端点验证</summary>
    <div class="comparison-summary"><span>共享系数 <strong>${result.kineticScale.toFixed(2)}×</strong></span><span>平均密度增益误差 ${result.meanAbsDensityGainRelativeErrorPct.toFixed(1)}%</span></div>
    <div class="table-wrap"><table><thead><tr><th>案例</th><th>t h</th><th>论文孔隙率</th><th>预测孔隙率</th><th>密度增益误差</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${Array.isArray(result.holdoutValidation) && result.holdoutValidation.length ? `<p class="field-hint">留一独立验证（平均 ${result.holdoutMeanAbsDensityGainRelativeErrorPct == null ? '—' : result.holdoutMeanAbsDensityGainRelativeErrorPct.toFixed(1) + '%'}）：${result.holdoutValidation.map((row: any) => `${escapeHtml(row.caseId.replace('benzinger1999-', ''))} ${row.densityGainRelativeErrorPct >= 0 ? '+' : ''}${row.densityGainRelativeErrorPct.toFixed(1)}%`).join('；')}</p>` : ''}
    ${result.flowSensitivity?.cases?.length ? `<p class="field-hint">流量 ±50% 敏感性：${result.flowSensitivity.cases.map((row: any) => `${escapeHtml(row.caseId.replace('benzinger1999-', ''))} 孔隙率 ${row.finalPorosityRangePct[0].toFixed(1)}–${row.finalPorosityRangePct[1].toFixed(1)}%`).join('；')}</p>` : ''}
    <p class="field-hint">${escapeHtml(result.interpretation)}</p>
  </details>`;
}

export function comparison(result: Simulation, frameIndex: number, baseline: Simulation | null): string {
  const frame = frameAt(result, frameIndex);
  if (!baseline) {
    return `<div class="compare-empty">
      <span class="compare-icon">${icon('layers')}</span>
      <div><strong>还没有对照方案 A</strong><p>先固定当前方案为对照，再修改工艺或装填参数重新求解，即可并排定量比较密度与均匀性变化。</p></div>
      <button type="button" id="pin-baseline" class="button primary-action">${icon('check')}<span>固定当前方案为对照</span></button>
    </div>`;
  }

  const baseFrame = baseline.frames[Math.min(frameIndex, baseline.frames.length - 1)];
  const rows: [string, string, string, string][] = [
    [
      '平均密度',
      `${baseFrame.mean.toFixed(3)}`,
      `${frame.mean.toFixed(3)}`,
      `${frame.mean - baseFrame.mean >= 0 ? '+' : ''}${(frame.mean - baseFrame.mean).toFixed(3)} g/cm³`,
    ],
    [
      '整体均匀性',
      `${baseFrame.uniformity.toFixed(1)}%`,
      `${frame.uniformity.toFixed(1)}%`,
      `${frame.uniformity - baseFrame.uniformity >= 0 ? '+' : ''}${(frame.uniformity - baseFrame.uniformity).toFixed(1)}%`,
    ],
    [
      '累计增重',
      `${baseFrame.gain.toFixed(0)} g`,
      `${frame.gain.toFixed(0)} g`,
      `${frame.gain - baseFrame.gain >= 0 ? '+' : ''}${(frame.gain - baseFrame.gain).toFixed(0)} g`,
    ],
    [
      '平均孔隙率',
      `${baseFrame.porosity.toFixed(1)}%`,
      `${frame.porosity.toFixed(1)}%`,
      `${frame.porosity - baseFrame.porosity >= 0 ? '+' : ''}${(frame.porosity - baseFrame.porosity).toFixed(1)}%`,
    ],
  ];
  const sameConfig = JSON.stringify(result.config) === JSON.stringify(baseline.config);
  const summary = (cfg: Config) =>
    `${cfg.temperature}°C · ${cfg.pressure} kPa · ${cfg.fraction}% ${cfg.gas} · ${cfg.feltMesh.length ? '导入预制体' : `${LAYOUT_NAMES[cfg.layout]}${layerCount(cfg)}组`}`;
  return `
    <div class="comparison-summary"><span>对照: ${escapeHtml(summary(baseline.config))}</span><span>当前: ${escapeHtml(summary(result.config))}</span></div>
    <div class="table-wrap"><table>
      <thead><tr><th>指标</th><th>对照 A</th><th>当前 B</th><th>差值</th></tr></thead>
      <tbody>${rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td><td class="delta">${r[3]}</td></tr>`).join('')}</tbody>
    </table></div>
    <div class="compare-actions">
      ${sameConfig ? '<span>当前参数与对照方案一致，调整参数重新运行后可查看变化。</span>' : ''}
      <button type="button" id="pin-baseline" class="text-button">更新当前为对照</button>
      <button type="button" id="clear-baseline" class="text-button">清除对照</button>
    </div>`;
}

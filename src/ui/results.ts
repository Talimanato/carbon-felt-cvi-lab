import {
  LAYOUT_NAMES,
  layerCount,
  pressureBoundsForKinetics,
  temperatureBoundsForKinetics,
  type CalibrationMetric,
  type CalibrationResult,
  type Config,
  type Frame,
  type KineticsModel,
  type Simulation,
  type SweepResult,
} from '../model.ts';
import { escapeHtml, icon } from './dom.ts';
import { stagePosition } from '../stage-time.ts';
import { formatSensorLabel, t, type MessageKey } from '../i18n.ts';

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
  { value: 'temperature', get label() { return t('sweep.param.temperature'); }, unit: '°C', defMin: 950, defMax: 1180 },
  { value: 'pressure', get label() { return t('sweep.param.pressure'); }, unit: 'kPa', defMin: 2, defMax: 25 },
  { value: 'fraction', get label() { return t('sweep.param.fraction'); }, unit: '%', defMin: 15, defMax: 65 },
  { value: 'flow', get label() { return t('sweep.param.flow'); }, unit: 'SLM', defMin: 2, defMax: 30 },
  { value: 'hours', get label() { return t('sweep.param.hours'); }, unit: 'h', defMin: 20, defMax: 120 },
  { value: 'coilCurrent', get label() { return t('sweep.param.coilCurrent'); }, unit: 'A', defMin: 180, defMax: 480 },
  { value: 'electrodeCurrent', get label() { return t('sweep.param.electrodeCurrent'); }, unit: 'A', defMin: 40, defMax: 220 },
  { value: 'humidityPpm', get label() { return t('sweep.param.humidityPpm'); }, unit: 'ppm', defMin: 0, defMax: 500 },
];

export function sweepBoundsForParameter(parameter: string, kineticsModel?: KineticsModel): [number, number] | null {
  switch (parameter) {
    case 'temperature': return temperatureBoundsForKinetics(kineticsModel);
    case 'pressure': return pressureBoundsForKinetics(kineticsModel);
    case 'fraction': return [0, 100];
    case 'flow': return [0.1, 20];
    case 'hours': return [0, 200];
    case 'coilCurrent': return [0, 1200];
    case 'electrodeCurrent': return [0, 500];
    case 'humidityPpm': return [0, 5000];
    default: return null;
  }
}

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
  const x = (timeVal: number) => 34 + (timeVal / maxTime) * (w - 46);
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
      <span>${escapeHtml(t('chart.densityCaption'))}</span>
      <span>${escapeHtml(t('chart.carbonSupply', { supplied: frame.suppliedCarbon.toFixed(0), consumed: frame.consumedCarbon.toFixed(0) }))}</span>
    </div>
    <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="${escapeHtml(t('chart.densityAria'))}">
      ${grid}
      ${baseline ? `<polyline points="${line(bFrames)}" class="line-a" />` : ''}
      <polyline points="${line(result.frames)}" class="line-b" />
      <line x1="${tx}" y1="10" x2="${tx}" y2="${h - 18}" class="time-marker" />
      <circle cx="${tx}" cy="${ty}" r="3.5" class="chart-point" />
      <text x="34" y="${h - 4}">0 h</text>
      <text x="${w - 10}" y="${h - 4}" text-anchor="end">${maxTime} h</text>
    </svg>
    ${baseline ? `<div class="chart-key"><span><i class="key-a"></i>${escapeHtml(t('chart.planA'))}</span><span><i class="key-b"></i>${escapeHtml(t('chart.planB'))}</span></div>` : ''}`;
}

export function layerTable(result: Simulation, frameIndex: number): string {
  const frame = frameAt(result, frameIndex);
  const isRackLayout = result.config.layout === 'rack' || result.config.layout === 'staggered';
  const imported = result.config.feltMesh.length > 0;
  const count = imported ? (frame.layerStats?.length ?? 0)
    : Math.max(layerCount(result.config), frame.layerStats?.length ?? 0);

  const rows = Array.from({ length: count }, (_, idx) => {
    const stat = frame.layerStats?.[idx];
    const rowName = imported
      ? t('chart.layerImported')
      : t(isRackLayout ? 'chart.layerRack' : 'chart.layerFelt', { n: idx + 1 });
    if (stat) {
      return `<tr>
        <td>${escapeHtml(rowName)}</td>
        <td>${stat.mean.toFixed(3)}</td>
        <td>${stat.min.toFixed(2)}–${stat.max.toFixed(2)}</td>
        <td>${stat.kappaRetention != null ? `${stat.kappaRetention.toFixed(0)}%` : '—'}</td>
        <td>${stat.thieleMean != null ? stat.thieleMean.toFixed(2) : '—'}</td>
        <td>${stat.tempMean != null ? stat.tempMean.toFixed(0) : result.config.temperature.toFixed(0)}</td>
      </tr>`;
    }
    const indices = result.cells.flatMap((c, i) => (c.layer === idx ? [i] : []));
    const vol = indices.reduce((s, i) => s + result.cells[i].volume, 0) || 1;
    const mean = indices.reduce((s, i) => s + (frame.densities[i] ?? result.config.initialDensity) * result.cells[i].volume, 0) / vol;
    const vals = indices.map(i => frame.densities[i] ?? result.config.initialDensity);
    const minV = vals.length ? Math.min(...vals) : mean;
    const maxV = vals.length ? Math.max(...vals) : mean;
    return `<tr>
      <td>${escapeHtml(rowName)}</td>
      <td>${mean.toFixed(3)}</td>
      <td>${minV.toFixed(2)}–${maxV.toFixed(2)}</td>
      <td>—</td>
      <td>—</td>
      <td>${result.config.temperature.toFixed(0)}</td>
    </tr>`;
  }).join('');

  return `<div class="table-wrap"><table>
    <thead><tr><th>${escapeHtml(t(isRackLayout ? 'chart.layerColRack' : 'chart.layerColFelt'))}</th><th>${escapeHtml(t('chart.colMean'))}</th><th>${escapeHtml(t('chart.colRange'))}</th><th>${escapeHtml(t('chart.colKappa'))}</th><th>Φ</th><th>T (°C)</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

export function profileChart(result: Simulation, frameIndex: number): string {
  const profiles = result.thicknessProfiles;
  if (!profiles || profiles.length === 0) {
    const reason = result.engine === 'worker-reduced' ? t('chart.profileWorker') : t('chart.profileNoOutput');
    return `<div class="compare-empty"><p>${escapeHtml(t('chart.profileUnavailable', { reason }))}</p></div>`;
  }
  const times = result.voxel?.stageTimes;
  const hour = result.frames[frameIndex]?.time ?? result.config.hours;
  const position = times?.length === profiles.length
    ? stagePosition(times, hour)
    : Math.min(1, Math.max(0, frameIndex / 60)) * (profiles.length - 1);
  const idx = Math.round(position);
  const prof = profiles[idx];
  if (prof.positions.length < 2) {
    return `<div class="compare-empty"><p>${escapeHtml(t('chart.profileCoarse'))}</p></div>`;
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
      ? t('chart.profileRegimeKinetic')
      : meanPhi <= 1.2
        ? t('chart.profileRegimeMixed')
        : t('chart.profileRegimeDiffusion');

  return `
    <div class="chart-caption">
      <span>${escapeHtml(t('chart.profileCaption'))}</span>
      <strong>${escapeHtml(t('chart.crustRatio', { ratio: prof.crustingRatio.toFixed(2) }))}</strong>
    </div>
    <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="${escapeHtml(t('chart.profileAria'))}">
      <line x1="30" y1="${yD(minD).toFixed(1)}" x2="${w - 18}" y2="${yD(minD).toFixed(1)}" class="chart-grid" />
      <line x1="30" y1="${yD((minD + maxD) * 0.5).toFixed(1)}" x2="${w - 18}" y2="${yD((minD + maxD) * 0.5).toFixed(1)}" class="chart-grid" />
      <line x1="30" y1="12" x2="${w - 18}" y2="12" class="chart-grid" />
      <polyline points="${ptsPhi}" class="line-a" />
      <polyline points="${ptsD}" class="line-b" />
      <text x="4" y="15">${maxD.toFixed(2)}</text>
      <text x="4" y="${h - 20}">${minD.toFixed(2)}</text>
      <text x="30" y="${h - 4}">${escapeHtml(t('chart.profileBottom'))}</text>
      <text x="${w * 0.5}" y="${h - 4}" text-anchor="middle">${escapeHtml(t('chart.profileCore'))}</text>
      <text x="${w - 18}" y="${h - 4}" text-anchor="end">${escapeHtml(t('chart.profileTop'))}</text>
    </svg>
    <div class="chart-key">
      <span><i class="key-b"></i>${escapeHtml(t('chart.profileLegendDensity'))}</span>
      <span><i class="key-a"></i>${escapeHtml(t('chart.profileLegendThiele', { val: meanPhi.toFixed(2) }))}</span>
    </div>
    <p class="field-hint">${escapeHtml(regime)}</p>`;
}

const SENSOR_QTY_KEYS: Record<string, MessageKey> = {
  temperature: 'chart.sensorQty.temperature',
  concentration: 'chart.sensorQty.concentration',
  speed: 'chart.sensorQty.speed',
  pressure: 'chart.sensorQty.pressure',
};

export function sensorTable(result: Simulation): string {
  const sensors = result.sensors ?? [];
  if (!sensors.length) {
    return `<div class="compare-empty"><p>${escapeHtml(t('chart.sensorEmpty'))}</p></div>`;
  }
  return `<div class="table-wrap"><table class="sensor-table">
    <thead><tr><th>${escapeHtml(t('chart.colProbe'))}</th><th>${escapeHtml(t('chart.colQuantity'))}</th><th>${escapeHtml(t('chart.colTruth'))}</th><th>${escapeHtml(t('chart.colMeasured'))}</th><th>${escapeHtml(t('chart.colUncertainty'))}</th></tr></thead>
    <tbody>${sensors
      .map(
        s => {
          const qKey = SENSOR_QTY_KEYS[s.quantity];
          return `<tr>
      <td>${escapeHtml(formatSensorLabel(s.label))}<small>(${s.x.toFixed(0)},${s.y.toFixed(0)},${s.z.toFixed(0)})</small></td>
      <td>${escapeHtml(qKey ? t(qKey) : s.quantity)}</td>
      <td>${s.quantity === 'speed' ? s.truth.toFixed(4) : s.truth.toFixed(1)}</td>
      <td>${s.quantity === 'speed' ? s.measured.toFixed(4) : s.measured.toFixed(1)} ${escapeHtml(s.unit)}</td>
      <td class="delta">±${s.quantity === 'speed' ? s.uncertainty.toFixed(4) : s.uncertainty.toFixed(1)}</td>
    </tr>`;
        },
      )
      .join('')}</tbody>
  </table></div>`;
}

export function sweepPanel(sweep: SweepResult | null, state: SweepFormState, kineticsModel?: KineticsModel): string {
  const options = SWEEP_PARAMS.map(
    p => `<option value="${escapeHtml(p.value)}" ${state.parameter === p.value ? 'selected' : ''}>${escapeHtml(p.label)} (${escapeHtml(p.unit)})</option>`,
  ).join('');
  const paramBounds = sweepBoundsForParameter(state.parameter, kineticsModel);
  const boundsAttr = paramBounds ? ` min="${paramBounds[0]}" max="${paramBounds[1]}"` : '';

  let bodyHtml = '';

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
        (p, idx) => `<tr class="sweep-row ${idx === sweep.recommendedIndex ? 'is-best' : ''}" data-sweep-index="${idx}" title="${escapeHtml(t('sweep.rowTitle'))}">
          <td>${fmtVal(p.value)}${idx === sweep.recommendedIndex ? `<small>${escapeHtml(t('sweep.recommended'))}</small>` : ''}</td>
          <td>${p.meanDensity.toFixed(3)}</td>
          <td>${p.uniformity.toFixed(1)}%</td>
          <td>${p.crustingRatio.toFixed(2)}×</td>
          <td>${p.carbonEfficiencyPct.toFixed(1)}%</td>
        </tr>`,
      )
      .join('');

    bodyHtml = `
      <div class="chart-caption">
        <span>${escapeHtml(t('sweep.paretoCaption'))}</span>
        <span>${escapeHtml(paramLabel)}</span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" class="trend-chart" role="img" aria-label="${escapeHtml(t('sweep.paretoAria'))}">
        <line x1="32" y1="${h - 20}" x2="${w - 14}" y2="${h - 20}" class="chart-grid" />
        <line x1="32" y1="14" x2="${w - 14}" y2="14" class="chart-grid" />
        <polyline points="${path}" class="line-b" />
        ${dots}
        <text x="4" y="16">${dMax.toFixed(2)}</text>
        <text x="4" y="${h - 20}">${dMin.toFixed(2)}</text>
        <text x="32" y="${h - 4}">${uMin.toFixed(0)}%</text>
        <text x="${w - 14}" y="${h - 4}" text-anchor="end">${escapeHtml(t('sweep.paretoUniformAxis', { pct: uMax.toFixed(0) }))}</text>
      </svg>
      <div class="table-wrap"><table>
        <thead><tr><th>${escapeHtml(paramLabel)}</th><th>${escapeHtml(t('sweep.colDensity'))}</th><th>${escapeHtml(t('sweep.colUniformity'))}</th><th>${escapeHtml(t('sweep.colCrust'))}</th><th>${escapeHtml(t('sweep.colCarbonEff'))}</th></tr></thead>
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
        <label class="field"><span>${escapeHtml(t('sweep.labelParam'))}</span><select id="sweep-param">${options}</select></label>
        <label class="field"><span>${escapeHtml(t('sweep.labelSteps'))}</span><input id="sweep-steps" type="number" min="3" max="11" step="1" value="${state.steps}"></label>
      </div>
      <div class="field-grid">
        <label class="field"><span>${escapeHtml(t('sweep.labelMin'))}</span><input id="sweep-min" type="number" step="any"${boundsAttr} value="${state.minValue}"></label>
        <label class="field"><span>${escapeHtml(t('sweep.labelMax'))}</span><input id="sweep-max" type="number" step="any"${boundsAttr} value="${state.maxValue}"></label>
      </div>
      ${progressBar}
      <div class="run-actions">
        <button type="button" id="run-sweep-btn" class="button primary-action" ${state.running ? 'disabled' : ''}>
          ${icon('chart')}<span>${escapeHtml(state.running ? t('sweep.running') : t('sweep.runBtn'))}</span>
        </button>
        ${state.running ? `<button type="button" id="cancel-sweep-btn" class="button cancel-action">${icon('stop')}<span>${escapeHtml(t('sweep.cancelBtn'))}</span></button>` : ''}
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

const NOT_FITTED_ITEM_KEYS: Record<string, MessageKey> = {
  'activation energies': 'cal.notFittedItem.activationEnergies',
  '活化能': 'cal.notFittedItem.activationEnergies',
  'gas-phase cracking rates': 'cal.notFittedItem.gasCrackingRates',
  '气相裂解速率': 'cal.notFittedItem.gasCrackingRates',
  'effective diffusivity correlations': 'cal.notFittedItem.effectiveDiffusivity',
  '有效扩散率关联式': 'cal.notFittedItem.effectiveDiffusivity',
  'reactor inlet geometry': 'cal.notFittedItem.reactorInletGeometry',
  '反应器入口几何': 'cal.notFittedItem.reactorInletGeometry',
};

export function formatCalibrationNotFitted(items: string[]): string[] {
  return items.map(item => {
    const key = NOT_FITTED_ITEM_KEYS[item.trim().toLowerCase()] ?? NOT_FITTED_ITEM_KEYS[item.trim()];
    return key ? t(key) : item;
  });
}

export function calibrationPanel(result: CalibrationResult | null, state: CalibrationFormState, literature?: any): string {
  const metricOptions: Array<[CalibrationMetric, MessageKey, string]> = [
    ['massGainG', 'cal.metric.massGainG', 'g'],
    ['relativeMassGainPct', 'cal.metric.relativeMassGainPct', '%'],
    ['meanDensity', 'cal.metric.meanDensity', 'g/cm³'],
  ];
  const options = metricOptions.map(([value, key, unit]) =>
    `<option value="${value}" ${state.metric === value ? 'selected' : ''}>${escapeHtml(t(key))} (${unit})</option>`,
  ).join('');

  let body = `<p class="field-hint">${t('cal.formatHint')}</p>`;
  if (state.error) {
    body = `<p class="form-error" role="alert">${escapeHtml(state.error)}</p>`;
  } else if (state.running) {
    body = `<p class="field-hint">${escapeHtml(t('cal.runningHint'))}</p>`;
  } else if (result) {
    const rows = result.points.map(p => `<tr>
      <td>${p.timeHours.toFixed(1)}</td>
      <td>${p.observedMassGainG.toFixed(2)}</td>
      <td>${p.predictedMassGainG.toFixed(2)}</td>
      <td class="delta">${p.massGainErrorG >= 0 ? '+' : ''}${p.massGainErrorG.toFixed(2)}</td>
      <td>${p.relativeErrorPct.toFixed(1)}%</td>
    </tr>`).join('');
    const qualityLabel = result.quality === 'narrow-window-calibrated'
      ? t('cal.qualityNarrow')
      : result.quality === 'approximate-calibrated'
        ? t('cal.qualityApprox')
        : t('cal.qualityPoor');
    body = `
      <div class="comparison-summary"><span>${t('cal.fitCoeff', { scale: result.kineticScale.toFixed(3) })}</span><span>${escapeHtml(qualityLabel)}</span></div>
      <div class="diag-strip calibration-metrics">
        <div><span>RMSE</span><strong>${result.rmseG.toFixed(2)} g</strong></div>
        <div><span>${escapeHtml(t('cal.meanRelErr'))}</span><strong>${result.meanRelativeErrorPct.toFixed(1)}%</strong></div>
        <div><span>${escapeHtml(t('cal.maxRelErr'))}</span><strong>${result.maxRelativeErrorPct.toFixed(1)}%</strong></div>
      </div>
      <div class="table-wrap"><table>
        <thead><tr><th>t (h)</th><th>${escapeHtml(t('cal.colObsGain'))}</th><th>${escapeHtml(t('cal.colPredGain'))}</th><th>${escapeHtml(t('cal.colErr'))}</th><th>${escapeHtml(t('cal.colRel'))}</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      <details class="validation-details"><summary>${escapeHtml(t('cal.detailsSummary'))}</summary>
        <ul>${result.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}</ul>
        <p>${escapeHtml(t('cal.notFitted', { items: formatCalibrationNotFitted(result.modelMeaning.notFitted).join(t('cal.listSep')) }))}</p>
      </details>
      <div class="compare-actions"><button type="button" id="apply-calibration" class="button primary-action">${icon('check')}<span>${escapeHtml(t('cal.applyBtn'))}</span></button></div>`;
  }

  return `
    <div class="sweep-controls calibration-controls">
      <div class="field-grid">
        <label class="field"><span>${escapeHtml(t('cal.labelType'))}</span><select id="calibration-metric">${options}</select></label>
      </div>
      <label class="field calibration-data-field"><span>${escapeHtml(t('cal.labelPoints'))}</span><textarea id="calibration-data" rows="5" spellcheck="false" placeholder="24,12.5\n48,22.0\n72,28.4,0.5">${escapeHtml(state.rawRows)}</textarea></label>
      <div class="run-actions">
        <button type="button" id="run-calibration-btn" class="button primary-action" ${state.running ? 'disabled' : ''}>${icon('chart')}<span>${escapeHtml(state.running ? t('cal.runningBtn') : t('cal.runBtn'))}</span></button>
        <button type="button" id="run-literature-validation" class="button" ${state.literatureRunning ? 'disabled' : ''}>${icon('check')}<span>${escapeHtml(state.literatureRunning ? t('cal.litRunningBtn') : t('cal.litRunBtn'))}</span></button>
      </div>
    </div>
    ${body}
    ${literatureValidationPanel(literature, state)}`;
}

function literatureValidationPanel(result: any, state: CalibrationFormState): string {
  if (state.literatureError) return `<p class="form-error" role="alert">${escapeHtml(state.literatureError)}</p>`;
  if (!result) {
    return `<details class="validation-details"><summary>${escapeHtml(t('cal.litSummary'))}</summary><p>${escapeHtml(t('cal.litIntro'))}</p></details>`;
  }
  const rows = result.quantitativeCases.map((row: any) => `<tr>
    <td>${escapeHtml(row.id.replace('benzinger1999-', ''))}</td>
    <td>${row.target.timeHours.toFixed(0)}</td>
    <td>${row.target.finalTotalPorosityPct.toFixed(2)}%</td>
    <td>${row.prediction.finalPorosityPct.toFixed(2)}%</td>
    <td class="delta">${row.error.densityGainRelativePct >= 0 ? '+' : ''}${row.error.densityGainRelativePct.toFixed(1)}%${row.error.transientMeanAbsDensityGainRelativePct != null ? `<br><small>${escapeHtml(t('cal.curveMean', { pct: row.error.transientMeanAbsDensityGainRelativePct.toFixed(1) }))}</small>` : ''}</td>
  </tr>`).join('');
  const sep = t('cal.itemSep');
  return `<details class="validation-details" open><summary>${escapeHtml(t('cal.litSummary'))}</summary>
    <div class="comparison-summary"><span>${t('cal.sharedCoeff', { scale: result.kineticScale.toFixed(2) })}</span><span>${escapeHtml(t('cal.meanGainErr', { pct: result.meanAbsDensityGainRelativeErrorPct.toFixed(1) }))}</span></div>
    <div class="table-wrap"><table><thead><tr><th>${escapeHtml(t('cal.colCase'))}</th><th>t h</th><th>${escapeHtml(t('cal.colPaperPorosity'))}</th><th>${escapeHtml(t('cal.colPredPorosity'))}</th><th>${escapeHtml(t('cal.colDensityGainErr'))}</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${Array.isArray(result.holdoutValidation) && result.holdoutValidation.length ? `<p class="field-hint">${escapeHtml(t('cal.holdoutPrefix', {
      mean: result.holdoutMeanAbsDensityGainRelativeErrorPct == null ? '—' : result.holdoutMeanAbsDensityGainRelativeErrorPct.toFixed(1) + '%',
      items: result.holdoutValidation.map((row: any) => `${row.caseId.replace('benzinger1999-', '')} ${row.densityGainRelativeErrorPct >= 0 ? '+' : ''}${row.densityGainRelativeErrorPct.toFixed(1)}%`).join(sep),
    }))}</p>` : ''}
    ${result.flowSensitivity?.cases?.length ? `<p class="field-hint">${escapeHtml(t('cal.flowSensPrefix', {
      items: result.flowSensitivity.cases.map((row: any) => `${row.caseId.replace('benzinger1999-', '')} ${t('cal.porosityWord')} ${row.finalPorosityRangePct[0].toFixed(1)}–${row.finalPorosityRangePct[1].toFixed(1)}%`).join(sep),
    }))}</p>` : ''}
    <p class="field-hint">${escapeHtml(result.interpretation)}</p>
  </details>`;
}

export function comparison(result: Simulation, frameIndex: number, baseline: Simulation | null): string {
  const frame = frameAt(result, frameIndex);
  if (!baseline) {
    return `<div class="compare-empty">
      <span class="compare-icon">${icon('layers')}</span>
      <div><strong>${escapeHtml(t('compare.emptyTitle'))}</strong><p>${escapeHtml(t('compare.emptyDesc'))}</p></div>
      <button type="button" id="pin-baseline" class="button primary-action">${icon('check')}<span>${escapeHtml(t('compare.pinBtn'))}</span></button>
    </div>`;
  }

  const baseFrame = baseline.frames[Math.min(frameIndex, baseline.frames.length - 1)];
  const rows: [string, string, string, string][] = [
    [
      t('compare.metricDensity'),
      `${baseFrame.mean.toFixed(3)}`,
      `${frame.mean.toFixed(3)}`,
      `${frame.mean - baseFrame.mean >= 0 ? '+' : ''}${(frame.mean - baseFrame.mean).toFixed(3)} g/cm³`,
    ],
    [
      t('compare.metricUniformity'),
      `${baseFrame.uniformity.toFixed(1)}%`,
      `${frame.uniformity.toFixed(1)}%`,
      `${frame.uniformity - baseFrame.uniformity >= 0 ? '+' : ''}${(frame.uniformity - baseFrame.uniformity).toFixed(1)}%`,
    ],
    [
      t('compare.metricGain'),
      `${baseFrame.gain.toFixed(0)} g`,
      `${frame.gain.toFixed(0)} g`,
      `${frame.gain - baseFrame.gain >= 0 ? '+' : ''}${(frame.gain - baseFrame.gain).toFixed(0)} g`,
    ],
    [
      t('compare.metricPorosity'),
      `${baseFrame.porosity.toFixed(1)}%`,
      `${frame.porosity.toFixed(1)}%`,
      `${frame.porosity - baseFrame.porosity >= 0 ? '+' : ''}${(frame.porosity - baseFrame.porosity).toFixed(1)}%`,
    ],
  ];
  const sameConfig = JSON.stringify(result.config) === JSON.stringify(baseline.config);
  const summary = (cfg: Config) =>
    `${cfg.temperature}°C · ${cfg.pressure} kPa · ${cfg.fraction}% ${cfg.gas} · ${cfg.feltMesh.length ? t('compare.summaryImported') : t('compare.summaryGroups', { layout: LAYOUT_NAMES[cfg.layout], layers: layerCount(cfg) })}`;
  return `
    <div class="comparison-summary"><span>${escapeHtml(t('compare.labelBaseline', { summary: summary(baseline.config) }))}</span><span>${escapeHtml(t('compare.labelCurrent', { summary: summary(result.config) }))}</span></div>
    <div class="table-wrap"><table>
      <thead><tr><th>${escapeHtml(t('compare.colMetric'))}</th><th>${escapeHtml(t('compare.colA'))}</th><th>${escapeHtml(t('compare.colB'))}</th><th>${escapeHtml(t('compare.colDelta'))}</th></tr></thead>
      <tbody>${rows.map(r => `<tr><td>${escapeHtml(r[0])}</td><td>${r[1]}</td><td>${r[2]}</td><td class="delta">${r[3]}</td></tr>`).join('')}</tbody>
    </table></div>
    <div class="compare-actions">
      ${sameConfig ? `<span>${escapeHtml(t('compare.sameConfig'))}</span>` : ''}
      <button type="button" id="pin-baseline" class="text-button">${escapeHtml(t('compare.updateBtn'))}</button>
      <button type="button" id="clear-baseline" class="text-button">${escapeHtml(t('compare.clearBtn'))}</button>
    </div>`;
}

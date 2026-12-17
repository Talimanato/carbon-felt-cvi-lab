import type { ArrangementObject } from '../arrangement.ts';
import {
  isExtendedTpKinetics,
  type Config,
  type MechanicsReport,
  type OptimizationResult,
  type Simulation,
  type TwinReplayResult,
} from '../model.ts';
import {
  deleteTwinRun,
  listTwinRuns,
  replayDigitalTwin,
  runMechanicsAnalysis,
  runOptimization,
} from '../simulation-client.ts';
import { escapeHtml } from './dom.ts';
import { t, type MessageKey } from '../i18n.ts';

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
  return t(`prod.risk.${level}`);
}

function renderMechanicsReport(report: MechanicsReport | null): string {
  if (!report) return '';
  return `
    <div class="prod-kpi-row">
      <span>${t('prod.mech.maxVm', { val: report.maxVonMisesMPa.toFixed(1) })}</span>
      <span>${t('prod.mech.maxWarp', { val: report.maxWarpageMm.toFixed(2) })}</span>
      <span class="risk-pill risk-${report.delaminationLevel}">${escapeHtml(t('prod.mech.delam', { level: riskLabel(report.delaminationLevel), index: report.delaminationRiskIndex.toFixed(2) }))}</span>
    </div>
    <div class="table-wrap"><table>
      <thead><tr><th>${escapeHtml(t('prod.mech.colLayer'))}</th><th>${escapeHtml(t('prod.mech.colDensity'))}</th><th>${escapeHtml(t('prod.mech.colDelta'))}</th><th>${escapeHtml(t('prod.mech.colStress'))}</th><th>${escapeHtml(t('prod.mech.colWarp'))}</th><th>${escapeHtml(t('prod.mech.colLevel'))}</th></tr></thead>
      <tbody>${report.layers.map(l => `<tr>
        <td>${escapeHtml(t('prod.mech.layerCell', { n: l.layer }))}</td><td>${l.meanDensity.toFixed(3)}</td><td>${l.crustDeltaDensity.toFixed(3)}</td>
        <td>${l.maxStressMPa.toFixed(1)}</td><td>${l.warpageMm.toFixed(3)}</td>
        <td><span class="risk-pill risk-${l.riskLevel}">${escapeHtml(riskLabel(l.riskLevel))}</span></td>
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
        <td><button type="button" class="text-button" data-apply-opt="${p.index}" title="${escapeHtml(paramSummary)}">${escapeHtml(t('prod.opt.apply'))}</button></td>
      </tr>`;
    }).join('');

  return `
    <p class="field-hint">${escapeHtml(t('prod.opt.stats', { evaluated: res.evaluatedCount, pareto: res.paretoIndices.length, r2: res.surrogateR2.toFixed(2) }))}</p>
    <svg viewBox="0 0 296 124" class="trend-chart" role="img" aria-label="${escapeHtml(t('prod.opt.chartAria'))}">
      <line x1="38" y1="102" x2="278" y2="102" class="chart-grid" />
      <text x="34" y="22" text-anchor="end">${maxY.toFixed(0)}%</text>
      <text x="34" y="104" text-anchor="end">${minY.toFixed(0)}%</text>
      <text x="38" y="118">${minX.toFixed(2)} g/cm³</text>
      <text x="278" y="118" text-anchor="end">${maxX.toFixed(2)} g/cm³</text>
      ${dots}
    </svg>
    <div class="table-wrap"><table>
      <thead><tr><th>${escapeHtml(t('prod.opt.colPlan'))}</th><th>${escapeHtml(t('prod.opt.colDensity'))}</th><th>${escapeHtml(t('prod.opt.colUniformity'))}</th><th>${escapeHtml(t('prod.opt.colCrust'))}</th><th>${escapeHtml(t('prod.opt.colAction'))}</th></tr></thead>
      <tbody>${topRows}</tbody>
    </table></div>`;
}

function formatTwinRowLabel(raw: string): string {
  const m = /^(?:碳毡第\s*(\d+)\s*层|Felt Layer\s+(\d+))$/.exec(raw.trim());
  if (m) return t('prod.twin.feltLayer', { n: m[1] || m[2] });
  return raw;
}

function renderTwinReplay(res: TwinReplayResult | null): string {
  if (!res) return '';
  const cal = res.suggestedCalibration
    ? `<p class="field-hint">${t('prod.twin.suggestedCal', {
      scale: res.suggestedCalibration.kineticScale,
      pyc: res.suggestedCalibration.pyrocarbonDensity,
      rmse: res.suggestedCalibration.improvedRmse,
    })}</p>`
    : '';
  return `
    <div class="prod-kpi-row">
      <span>RMSE <strong>${res.metrics.rmse.toFixed(4)}</strong></span>
      <span>MAE <strong>${res.metrics.mae.toFixed(4)}</strong></span>
      <span>${escapeHtml(t('prod.twin.bias'))} <strong>${res.metrics.biasPct >= 0 ? '+' : ''}${res.metrics.biasPct.toFixed(1)}%</strong></span>
    </div>
    ${cal}
    ${res.rows.length ? `<div class="table-wrap"><table>
      <thead><tr><th>${escapeHtml(t('prod.twin.colPos'))}</th><th>${escapeHtml(t('prod.twin.colPred'))}</th><th>${escapeHtml(t('prod.twin.colObs'))}</th><th>${escapeHtml(t('prod.twin.colErr'))}</th></tr></thead>
      <tbody>${res.rows.map(r => `<tr><td>${escapeHtml(formatTwinRowLabel(r.label))}</td><td>${r.predicted.toFixed(3)}</td><td>${r.observed.toFixed(3)}</td><td>${r.error >= 0 ? '+' : ''}${r.error.toFixed(3)}</td></tr>`).join('')}</tbody>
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
    const sootRec = sim?.sootRisk
      ? (['low', 'moderate', 'high'].includes(sim.sootRisk.level)
        ? t(`prod.sootRecommendation.${sim.sootRisk.level}`)
        : sim.sootRisk.recommendation)
      : '';
    const sootLossPct = sim?.sootRisk?.sootCarbonLossPct ?? sim?.diagnostics?.sootCarbonLossPct ?? sim?.diagnostics?.numericalAudit?.sootCarbonLossPct;
    const sootYieldPct = sim?.sootRisk?.sootYieldPct ?? sim?.diagnostics?.sootYieldPct ?? sim?.diagnostics?.numericalAudit?.sootYieldPct;
    const wallDepPct = sim?.sootRisk?.wallDepositionPct ?? sim?.diagnostics?.wallDepositionPct ?? sim?.diagnostics?.numericalAudit?.wallDepositionPct;
    const peakSootArea = sim?.sootRisk?.peakSootAreaMInv ?? sim?.diagnostics?.peakSootAreaMInv ?? sim?.diagnostics?.numericalAudit?.peakSootAreaMInv;
    const outletLightPahPpm = sim?.sootRisk?.outletLightPahPpm ?? sim?.diagnostics?.outletLightPahPpm ?? sim?.diagnostics?.numericalAudit?.outletLightPahPpm;
    const peakLightPahMolM3 = sim?.sootRisk?.peakLightPahMolM3 ?? sim?.diagnostics?.peakLightPahMolM3 ?? sim?.diagnostics?.numericalAudit?.peakLightPahMolM3;
    const outletPahPpm = sim?.sootRisk?.outletPahPpm ?? sim?.diagnostics?.outletPahPpm ?? sim?.diagnostics?.numericalAudit?.outletPahPpm;
    const peakPahMolM3 = sim?.sootRisk?.peakPahMolM3 ?? sim?.diagnostics?.peakPahMolM3 ?? sim?.diagnostics?.numericalAudit?.peakPahMolM3;
    const outletCh4MolPct = sim?.sootRisk?.outletCh4MolPct ?? sim?.diagnostics?.outletCh4MolPct ?? sim?.diagnostics?.numericalAudit?.outletCh4MolPct;
    const maxHImbalPct = sim?.diagnostics?.maxHydrogenImbalancePct ?? sim?.diagnostics?.numericalAudit?.maxHydrogenImbalancePct;
    const extendedTpActive = isExtendedTpKinetics(sim?.config.kineticsModel);
    const m7PahActive = sim?.config.kineticsModel === 'm7-high-t-pah-soot';
    const m8PropaneActive = sim?.config.kineticsModel === 'm8-propane-pah';
    const m9MethaneActive = sim?.config.kineticsModel === 'm9-methane-creck-pah';
    const m9PropaneActive = sim?.config.kineticsModel === 'm9-propane-2tier-pah';
    const m9Active = m9MethaneActive || m9PropaneActive;
    const propaneCh4Active = m8PropaneActive || m9PropaneActive;
    const pahActive = m7PahActive || m8PropaneActive || m9Active;
    const m6WallActive = sim?.config.wallReactionMode === 'graphite-wall';
    const quantParts: string[] = [];
    if (sootLossPct != null && Number.isFinite(sootLossPct) && (sootLossPct > 0 || extendedTpActive)) {
      quantParts.push(t('prod.sootQuantLoss', { pct: sootLossPct.toFixed(2) }));
    }
    if (sootYieldPct != null && Number.isFinite(sootYieldPct) && (sootYieldPct > 0 || extendedTpActive)) {
      quantParts.push(t('prod.sootQuantYield', { pct: sootYieldPct.toFixed(2) }));
    }
    if (peakSootArea != null && Number.isFinite(peakSootArea) && peakSootArea > 0) {
      quantParts.push(t('prod.sootQuantArea', { area: Number(peakSootArea.toPrecision(3)) }));
    }
    if (wallDepPct != null && Number.isFinite(wallDepPct) && (wallDepPct > 0 || m6WallActive)) {
      quantParts.push(t('prod.sootQuantWall', { pct: wallDepPct.toFixed(2) }));
    }
    if (outletCh4MolPct != null && Number.isFinite(outletCh4MolPct) && (outletCh4MolPct > 0 || propaneCh4Active)) {
      quantParts.push(t('prod.sootQuantCh4', { pct: outletCh4MolPct.toFixed(2) }));
    }
    if (outletLightPahPpm != null && Number.isFinite(outletLightPahPpm) && (outletLightPahPpm > 0 || m9Active)) {
      const lightPpmText = outletLightPahPpm !== 0 && Math.abs(outletLightPahPpm) < 0.01 ? outletLightPahPpm.toPrecision(2) : outletLightPahPpm.toFixed(2);
      quantParts.push(t('prod.sootQuantLightPah', { ppm: lightPpmText }));
    }
    if (peakLightPahMolM3 != null && Number.isFinite(peakLightPahMolM3) && (peakLightPahMolM3 > 0 || m9Active)) {
      const lightPeakVal = peakLightPahMolM3 === 0
        ? '0'
        : Math.abs(peakLightPahMolM3) < 1e-3 || Math.abs(peakLightPahMolM3) >= 1e4
          ? peakLightPahMolM3.toExponential(2)
          : peakLightPahMolM3.toPrecision(3);
      quantParts.push(t('prod.sootQuantPeakLightPah', { val: lightPeakVal }));
    }
    if (outletPahPpm != null && Number.isFinite(outletPahPpm) && (outletPahPpm > 0 || pahActive)) {
      const ppmText = outletPahPpm !== 0 && Math.abs(outletPahPpm) < 0.01 ? outletPahPpm.toPrecision(2) : outletPahPpm.toFixed(2);
      quantParts.push(t('prod.sootQuantPah', { ppm: ppmText }));
    }
    if (peakPahMolM3 != null && Number.isFinite(peakPahMolM3) && (peakPahMolM3 > 0 || pahActive)) {
      const peakVal = peakPahMolM3 === 0
        ? '0'
        : Math.abs(peakPahMolM3) < 1e-3 || Math.abs(peakPahMolM3) >= 1e4
          ? peakPahMolM3.toExponential(2)
          : peakPahMolM3.toPrecision(3);
      quantParts.push(t('prod.sootQuantPeakPah', { val: peakVal }));
    }
    if (maxHImbalPct != null && Number.isFinite(maxHImbalPct) && (propaneCh4Active || m9MethaneActive || maxHImbalPct > 0)) {
      quantParts.push(t('prod.sootQuantHImbal', { pct: maxHImbalPct === 0 ? '0' : maxHImbalPct.toPrecision(3) }));
    }
    const sootQuantHtml = quantParts.length
      ? `<span class="prod-soot-quant"> · ${escapeHtml(quantParts.join(' · '))}</span>`
      : '';
    const sootBadge = sim?.sootRisk
      ? `<p class="field-hint"><span class="risk-pill risk-${sim.sootRisk.level}">${escapeHtml(t('prod.sootRisk', { level: riskLabel(sim.sootRisk.level), index: sim.sootRisk.riskIndex.toFixed(2) }))}</span> ${escapeHtml(sootRec)}${sootQuantHtml}</p>`
      : quantParts.length
        ? `<p class="field-hint">${escapeHtml(quantParts.join(' · '))}</p>`
        : '';
    const ds = sim?.diagnostics?.dualScale;
    const dualScaleBadge = ds
      ? `<p class="field-hint prod-dual-scale-quant">${escapeHtml(t('prod.dualScaleSummary', {
        epsMicro: ds.meanEpsMicro.toFixed(3),
        epsMacro: ds.meanEpsMacro.toFixed(3),
        coatUm: ds.meanMacroCoatingUm.toFixed(2),
        etaTow: ds.meanTowEffectiveness.toFixed(3),
        sealedPct: (ds.closedMicroFraction * 100).toFixed(1),
      }))}</p>`
      : '';
    const fmtSci = (v: number) => (v === 0 ? '0' : (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toPrecision(3)));
    const buoy = sim?.diagnostics?.buoyancy;
    const buoyancyBadge = buoy
      ? `<p class="field-hint prod-buoyancy-quant${buoy.converged ? '' : ' audit-warn'}">${escapeHtml(t('prod.buoyancySummary', {
        mode: buoy.mode,
        gr: fmtSci(buoy.grashofNumber),
        ri: fmtSci(buoy.richardsonNumber),
        ra: fmtSci(buoy.rayleighNumber),
        recirc: buoy.recirculationFractionPct.toFixed(1),
        dT: buoy.thermalStratificationC.toFixed(1),
        status: buoy.converged ? t('prod.buoyancyConvOk') : t('prod.buoyancyConvUnsteady'),
      }))}</p>`
      : '';
    const awp = sim?.diagnostics?.axialWallProfile;
    const axialWallBadge = awp
      ? `<p class="field-hint prod-axial-wall-quant">${escapeHtml(t('prod.axialWallSummary', {
        mode: awp.mode,
        tMin: awp.wallTempMinC.toFixed(1),
        tMax: awp.wallTempMaxC.toFixed(1),
        tIn: awp.inletGasTempC.toFixed(1),
      }))}</p>`
      : '';
    const oc = sim?.diagnostics?.overcoat;
    const ocDepPct = oc?.overcoatDepositionPct ?? sim?.diagnostics?.overcoatDepositionPct ?? sim?.diagnostics?.numericalAudit?.overcoatDepositionPct;
    const ocMassG = oc?.overcoatMassG ?? sim?.diagnostics?.overcoatMassG ?? sim?.diagnostics?.numericalAudit?.overcoatMassG;
    const ocMeanUm = oc?.meanThicknessUm ?? sim?.diagnostics?.meanOvercoatThicknessUm ?? sim?.diagnostics?.numericalAudit?.meanOvercoatThicknessUm;
    const ocMaxUm = oc?.maxThicknessUm ?? sim?.diagnostics?.maxOvercoatThicknessUm ?? sim?.diagnostics?.numericalAudit?.maxOvercoatThicknessUm;
    const ocBotUm = oc?.bottomThicknessUm ?? sim?.diagnostics?.numericalAudit?.bottomOvercoatThicknessUm;
    const ocTopUm = oc?.topThicknessUm ?? sim?.diagnostics?.numericalAudit?.topOvercoatThicknessUm;
    const ocSideUm = oc?.sideThicknessUm ?? sim?.diagnostics?.numericalAudit?.sideOvercoatThicknessUm;
    const ocSealedPct = oc?.sealedExternalAreaFractionPct ?? sim?.diagnostics?.numericalAudit?.sealedExternalAreaFractionPct;
    const showOvercoatBadge = Boolean(
      oc
      || sim?.config.overcoatModel === 'external-crust'
      || (ocDepPct != null && Number.isFinite(ocDepPct) && ocDepPct > 0)
      || (ocMeanUm != null && Number.isFinite(ocMeanUm) && ocMeanUm > 0),
    );
    const fmtUm = (v?: number | null) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(2));
    const overcoatBadge = showOvercoatBadge
      ? `<p class="field-hint prod-overcoat-quant">${escapeHtml(t('prod.overcoatSummary', {
        mean: fmtUm(ocMeanUm),
        max: fmtUm(ocMaxUm),
        bot: fmtUm(ocBotUm),
        top: fmtUm(ocTopUm),
        side: fmtUm(ocSideUm),
        sealed: ocSealedPct != null && Number.isFinite(ocSealedPct) ? ocSealedPct.toFixed(1) : '—',
        pct: ocDepPct != null && Number.isFinite(ocDepPct) ? ocDepPct.toFixed(2) : '—',
        mass: ocMassG != null && Number.isFinite(ocMassG) ? ocMassG.toPrecision(3) : '0',
      }))}</p>`
      : '';
    const vtuBtn = sim?.artifactId
      ? `<a class="text-button" href="/api/artifacts/${encodeURIComponent(sim.artifactId)}/vtu" download>${escapeHtml(t('prod.vtuDownload'))}</a>`
      : '';

    const optVars: Array<[string, MessageKey, number, number, boolean]> = [
      ['temperature', 'prod.opt.var.temperature', 960, 1140, true],
      ['pressure', 'prod.opt.var.pressure', 4, 25, true],
      ['flow', 'prod.opt.var.flow', 5, 35, true],
      ['fraction', 'prod.opt.var.fraction', 20, 70, false],
      ['gap', 'prod.opt.var.gap', 20, 70, false],
      ['bore', 'prod.opt.var.bore', 20, 45, false],
      ['hours', 'prod.opt.var.hours', 40, 160, false],
    ];

    return `
      ${sootBadge}
      ${dualScaleBadge}
      ${buoyancyBadge}
      ${axialWallBadge}
      ${overcoatBadge}
      ${vtuBtn ? `<div class="study-actions">${vtuBtn}</div>` : ''}
      <details class="prod-panel">
        <summary>${escapeHtml(t('prod.opt.summary'))}</summary>
        <div class="field-grid">
          <label class="field"><span>${escapeHtml(t('prod.opt.targetDensity'))}</span><input id="opt-target-density" type="number" step="0.05" min="0.3" max="1.95" value="1.20" /></label>
          <label class="field"><span>${escapeHtml(t('prod.opt.budget'))}</span><input id="opt-budget" type="number" step="1" min="6" max="32" value="10" /></label>
        </div>
        <div class="opt-var-grid">
          ${optVars.map(([k, lblKey, lo, hi, checked]) => {
            const lbl = t(lblKey);
            return `<div class="opt-var-row">
            <label class="checkbox-inline"><input type="checkbox" data-opt-var="${k}" ${checked ? 'checked' : ''} /> ${escapeHtml(lbl)}</label>
            <input type="number" step="any" data-opt-min="${k}" value="${lo}" aria-label="${escapeHtml(t('prod.opt.minAria', { label: lbl }))}" />
            <input type="number" step="any" data-opt-max="${k}" value="${hi}" aria-label="${escapeHtml(t('prod.opt.maxAria', { label: lbl }))}" />
          </div>`;
          }).join('')}
        </div>
        <div class="study-actions">
          <button type="button" class="text-button" id="opt-run" ${sim ? '' : 'disabled'}>${escapeHtml(t('prod.opt.runBtn'))}</button>
        </div>
        <div id="opt-output">${this.optimization ? renderParetoChart(this.optimization) : ''}</div>
      </details>

      <details class="prod-panel">
        <summary>${escapeHtml(t('prod.mech.summary'))}</summary>
        <div class="study-actions">
          <button type="button" class="text-button" id="mech-run" ${sim ? '' : 'disabled'}>${escapeHtml(t('prod.mech.runBtn'))}</button>
        </div>
        <div id="mech-output">${renderMechanicsReport(activeMech)}</div>
      </details>

      <details class="prod-panel">
        <summary>${escapeHtml(t('prod.twin.summary'))}</summary>
        <div class="field-grid">
          <label class="field"><span>${escapeHtml(t('prod.twin.runName'))}</span><input id="twin-run-name" value="${escapeHtml(t('prod.twin.defaultRunName'))}" /></label>
          <label class="field"><span>${escapeHtml(t('prod.twin.furnaceId'))}</span><input id="twin-furnace-id" value="CVI-01" /></label>
        </div>
        <div class="study-actions">
          <label class="text-button">${escapeHtml(t('prod.twin.importPlc'))} <input type="file" id="twin-plc-file" accept=".csv,.txt" hidden /></label>
          <label class="text-button">${escapeHtml(t('prod.twin.importQc'))} <input type="file" id="twin-qc-file" accept=".csv,.txt" hidden /></label>
        </div>
        <label class="field"><span>${escapeHtml(t('prod.twin.plcCsv'))}</span><textarea id="twin-plc-csv" rows="4">${SAMPLE_PLC_CSV}</textarea></label>
        <label class="field"><span>${escapeHtml(t('prod.twin.qcCsv'))}</span><textarea id="twin-qc-csv" rows="3">${SAMPLE_QC_CSV}</textarea></label>
        <div class="study-actions">
          <label class="checkbox-inline"><input type="checkbox" id="twin-calibrate" checked /> ${escapeHtml(t('prod.twin.autoCal'))}</label>
          <button type="button" class="text-button" id="twin-replay-btn" ${sim ? '' : 'disabled'}>${escapeHtml(t('prod.twin.replayBtn'))}</button>
          <button type="button" class="text-button" id="twin-refresh-btn">${escapeHtml(t('prod.twin.refreshBtn'))}</button>
        </div>
        <div id="twin-output">${renderTwinReplay(this.twinReplay)}</div>
        <div id="twin-archive">${this.renderArchiveList()}</div>
      </details>`;
  }

  private renderArchiveList(): string {
    if (!this.archivedRuns.length) return '';
    return `<div class="table-wrap"><table>
      <thead><tr><th>${escapeHtml(t('prod.twin.colArchiveRun'))}</th><th>${escapeHtml(t('prod.twin.colFurnace'))}</th><th>RMSE</th><th>${escapeHtml(t('prod.twin.colCal'))}</th><th></th></tr></thead>
      <tbody>${this.archivedRuns.map(r => `<tr>
        <td>${escapeHtml(r.name)}</td>
        <td>${escapeHtml(r.furnaceId)}</td>
        <td>${(r.metrics?.rmse ?? 0).toFixed(4)}</td>
        <td>${r.calibratedScale != null ? `${r.calibratedScale.toFixed(2)}×` : '—'}</td>
        <td><button type="button" class="text-button" data-del-twin="${escapeHtml(r.id)}">${escapeHtml(t('prod.twin.deleteBtn'))}</button></td>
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
      optOut.innerHTML = `<p class="field-hint">${escapeHtml(t('prod.opt.running'))}</p>`;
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
          throw new Error(t('prod.opt.varCountErr'));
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
      out.innerHTML = `<p class="field-hint">${escapeHtml(t('prod.mech.running'))}</p>`;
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
      out.innerHTML = `<p class="field-hint">${escapeHtml(t('prod.twin.running'))}</p>`;
      try {
        const name = host.querySelector<HTMLInputElement>('#twin-run-name')?.value ?? t('prod.twin.fallbackRunName');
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

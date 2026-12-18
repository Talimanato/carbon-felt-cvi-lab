import { LAYOUT_NAMES, isExtendedTpKinetics, layerCount, type Simulation } from '../model.ts';
import { escapeHtml } from './dom.ts';
import { meshStudyTable, type MeshStudy } from './mesh-study.ts';
import { formatSensorLabel, getLocale, t, type MessageKey } from '../i18n.ts';
import {
  AXIAL_WALL_PROFILE_MODE_LABELS,
  BUOYANCY_MODE_LABELS,
  FIBER_ORIENTATION_LABELS,
  INLET_AREA_BASIS_LABELS,
  INLET_VELOCITY_TEMP_BASIS_LABELS,
  KINETICS_MODEL_LABELS,
  MICROSTRUCTURE_MODEL_LABELS,
  OVERCOAT_MODEL_LABELS,
  SUBSTEP_CONSERVATION_MODE_LABELS,
  TEXTURE_DENSITY_MODEL_LABELS,
  THERMAL_BOUNDARY_MODE_LABELS,
  WALL_REACTION_MODE_LABELS,
  auditSummary,
  boundaryAuditSummary,
  formatSolverWarnings,
  formatValidationAccuracy,
  formatValidationIssues,
  isM6KineticsModel,
  isM7KineticsModel,
  isM8KineticsModel,
  isM9KineticsModel,
  isSpeciesConvergenceFailed,
} from './acceptance.ts';

const ROUTE_KEYS: Record<string, MessageKey> = {
  bottom: 'report.route.bottom',
  top: 'report.route.top',
  side: 'report.route.side',
};

const HEATING_KEYS: Record<string, MessageKey> = {
  resistance: 'report.heating.resistance',
  induction: 'report.heating.induction',
  ecvi: 'report.heating.ecvi',
};

const GAS_KEYS: Record<string, MessageKey> = {
  methane: 'report.gas.methane',
  propane: 'report.gas.propane',
  argon: 'report.gas.argon',
};

const CARRIER_KEYS: Record<string, MessageKey> = {
  nitrogen: 'report.carrier.nitrogen',
  hydrogen: 'report.carrier.hydrogen',
  argon: 'report.carrier.argon',
};

const SENSOR_QTY_KEYS: Record<string, MessageKey> = {
  temperature: 'report.sensorQty.temperature',
  concentration: 'report.sensorQty.concentration',
  speed: 'report.sensorQty.speed',
  pressure: 'report.sensorQty.pressure',
};

function labelFrom(map: Record<string, MessageKey>, code: string): string {
  const key = map[code];
  return key ? t(key) : code;
}

export function generateEngineeringReportHtml(
  result: Simulation,
  frameIndex: number,
  snapshotDataUrl?: string,
  meshStudy?: MeshStudy,
): string {
  const cfg = result.config;
  const idx = Math.min(Math.max(0, frameIndex), Math.max(0, result.frames.length - 1));
  const frame = result.frames[idx] ?? result.frames[0];
  const diag = result.diagnostics;
  const fd = frame?.diagnostics;

  const engineLabel =
    result.solverModeUsed === '3d'
      ? t('report.engine.3d')
      : result.solverModeUsed === 'axisymmetric'
        ? t('report.engine.axisymmetric')
        : t('report.engine.worker');

  const speciesFailed = isSpeciesConvergenceFailed(diag?.numericalAudit?.speciesConvergence);
  const converged = diag?.converged;
  const convLabel = converged == null
    ? t('report.conv.none')
    : speciesFailed
      ? t('report.conv.speciesFailed')
      : converged
        ? t('report.conv.passed')
        : t('report.conv.failed');
  const gridStr = diag?.gridShape?.length ? diag.gridShape.join(' × ') : '—';
  const elapsedStr = result.elapsedMs != null ? `${result.elapsedMs.toFixed(1)} ms` : '—';

  const dp = fd?.pressureDropPa ?? diag?.pressureDropPa;
  const eff = fd?.carbonEfficiency ?? diag?.carbonEfficiencyPct;
  const crust = diag?.crustingRatio;
  const thiele = fd?.meanThiele ?? diag?.meanThiele;
  const dt = fd?.feltDeltaTempC ?? diag?.feltDeltaTempC;
  const emPw = fd?.emPowerKw ?? diag?.emPowerKw ?? 0;
  const thPw = fd?.thermalPowerKw ?? diag?.thermalPowerKw;
  const powerKw = emPw > 0.001 ? emPw : thPw;

  const safeSnapshot =
    snapshotDataUrl && snapshotDataUrl.startsWith('data:image/')
      ? `<section class="card">
          <h2>${escapeHtml(t('report.snapshotTitle'))}</h2>
          <div class="snapshot-wrap"><img src="${escapeHtml(snapshotDataUrl)}" alt="${escapeHtml(t('report.snapshotAlt'))}" /></div>
        </section>`
      : '';

  const ecviMetric =
    cfg.heatingMode === 'ecvi' && diag
      ? `<div class="kpi"><span>${escapeHtml(t('report.ecviMetric'))}</span><strong>${diag.ecviVoltageV.toFixed(2)} V · ${diag.ecviResistanceOhm.toFixed(4)} Ω</strong></div>`
      : '';

  const layers = cfg.feltMesh.length ? (frame?.layerStats?.length ?? 0)
    : Math.max(layerCount(cfg), frame?.layerStats?.length ?? 0);
  const layerRows = Array.from({ length: layers }, (_, layerIdx) => {
    const st = frame?.layerStats?.[layerIdx];
    if (st) {
      return `<tr>
        <td>${escapeHtml(cfg.feltMesh.length ? t('report.importedPreform') : t('report.layerName', { n: layerIdx + 1 }))}</td>
        <td>${st.mean.toFixed(4)}</td>
        <td>${st.min.toFixed(3)} – ${st.max.toFixed(3)}</td>
        <td>${st.kappaRetention != null ? `${st.kappaRetention.toFixed(1)}%` : '—'}</td>
        <td>${st.thieleMean != null ? st.thieleMean.toFixed(3) : '—'}</td>
        <td>${st.tempMean != null ? `${st.tempMean.toFixed(1)} °C` : `${cfg.temperature.toFixed(1)} °C`}</td>
      </tr>`;
    }
    const indices = result.cells.flatMap((c, ci) => (c.layer === layerIdx ? [ci] : []));
    const vals = indices.map(ci => frame?.densities[ci] ?? cfg.initialDensity);
    const meanV = vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : cfg.initialDensity;
    const minV = vals.length ? Math.min(...vals) : meanV;
    const maxV = vals.length ? Math.max(...vals) : meanV;
    return `<tr>
      <td>${escapeHtml(t('report.layerName', { n: layerIdx + 1 }))}</td>
      <td>${meanV.toFixed(4)}</td>
      <td>${minV.toFixed(3)} – ${maxV.toFixed(3)}</td>
      <td>—</td>
      <td>—</td>
      <td>${cfg.temperature.toFixed(1)} °C</td>
    </tr>`;
  }).join('');

  const sensors = result.sensors ?? [];
  const sensorSection = sensors.length
    ? `<section class="card">
        <h2>${escapeHtml(t('report.sensorsTitle', { acc: cfg.sensorAccuracy.toFixed(1) }))}</h2>
        <table>
          <thead><tr><th>${escapeHtml(t('report.colProbePos'))}</th><th>${escapeHtml(t('report.colQty'))}</th><th>${escapeHtml(t('report.colCoords'))}</th><th>${escapeHtml(t('report.colTruth'))}</th><th>${escapeHtml(t('report.colMeasured'))}</th><th>${escapeHtml(t('report.colUnc'))}</th></tr></thead>
          <tbody>
            ${sensors
              .map(s => {
                const decimals = s.quantity === 'speed' ? 4 : 2;
                return `<tr>
                  <td>${escapeHtml(formatSensorLabel(s.label))}</td>
                  <td>${escapeHtml(labelFrom(SENSOR_QTY_KEYS, s.quantity))}</td>
                  <td>(${s.x.toFixed(0)}, ${s.y.toFixed(0)}, ${s.z.toFixed(0)})</td>
                  <td>${s.truth.toFixed(decimals)} ${escapeHtml(s.unit)}</td>
                  <td>${s.measured.toFixed(decimals)} ${escapeHtml(s.unit)}</td>
                  <td>±${s.uncertainty.toFixed(decimals)} ${escapeHtml(s.unit)}</td>
                </tr>`;
              })
              .join('')}
          </tbody>
        </table>
      </section>`
    : '';

  const validationIssues = formatValidationIssues(result.validation);
  const validationSection = result.validation
    ? `<section class="card">
        <h2>${escapeHtml(t('report.valTitle'))}</h2>
        <div class="cfg-grid">
          <div class="cfg-row"><span>${escapeHtml(t('report.valStatus'))}</span><strong>${escapeHtml(
            result.validation.quantitativeStatus === 'multi-factor-calibrated' ? t('report.valMulti')
              : result.validation.quantitativeStatus === 'single-factor-calibrated' ? t('report.valSingle')
              : result.validation.quantitativeStatus === 'manual-adjusted-unvalidated' ? t('report.valManual')
                : t('report.valUncal'))}</strong></div>
          <div class="cfg-row"><span>${escapeHtml(t('report.valKineticScale'))}</span><strong>${result.validation.kineticScale.toFixed(3)}×</strong></div>
        </div>
        <p>${escapeHtml(formatValidationAccuracy(result.validation))}</p>
        ${validationIssues.length ? `<ul>${validationIssues.map(issue => `<li>${escapeHtml(issue)}</li>`).join('')}</ul>` : ''}
      </section>`
    : '';
  const provenance = result.provenance;
  const microModel = cfg.microstructureModel ?? provenance?.microstructureModel ?? 'legacy';
  const kineticsModel = cfg.kineticsModel ?? provenance?.kineticsModel ?? 'legacy';
  const wallReactionMode = cfg.wallReactionMode ?? provenance?.wallReactionMode ?? 'off';
  const fiberOrientation = cfg.fiberOrientation ?? provenance?.fiberOrientation ?? 'isotropic';
  const thermalBoundaryMode = cfg.thermalBoundaryMode ?? provenance?.thermalBoundaryMode ?? 'legacy';
  const substepConservationMode = cfg.substepConservationMode ?? provenance?.substepConservationMode ?? 'legacy-frozen';
  const textureDensityModel = cfg.textureDensityModel ?? provenance?.textureDensityModel ?? 'legacy';
  const molarExpansionFlow = cfg.molarExpansionFlow ?? provenance?.molarExpansionFlow ?? false;
  const buoyancyMode = cfg.buoyancyMode ?? provenance?.buoyancyMode ?? 'legacy';
  const axialWallProfileMode = cfg.axialWallProfileMode ?? provenance?.axialWallProfileMode ?? 'off';
  const overcoatModel = cfg.overcoatModel ?? provenance?.overcoatModel ?? 'off';
  const microLabel = MICROSTRUCTURE_MODEL_LABELS[microModel] ?? microModel;
  const kineticsLabel = KINETICS_MODEL_LABELS[kineticsModel] ?? kineticsModel;
  const wallReactionLabel = WALL_REACTION_MODE_LABELS[wallReactionMode] ?? wallReactionMode;
  const fiberLabel = FIBER_ORIENTATION_LABELS[fiberOrientation] ?? fiberOrientation;
  const thermalBoundaryLabel = THERMAL_BOUNDARY_MODE_LABELS[thermalBoundaryMode] ?? thermalBoundaryMode;
  const substepConservationLabel = SUBSTEP_CONSERVATION_MODE_LABELS[substepConservationMode] ?? substepConservationMode;
  const textureDensityLabel = TEXTURE_DENSITY_MODEL_LABELS[textureDensityModel] ?? textureDensityModel;
  const buoyancyLabel = BUOYANCY_MODE_LABELS[buoyancyMode] ?? buoyancyMode;
  const axialWallLabel = AXIAL_WALL_PROFILE_MODE_LABELS[axialWallProfileMode] ?? axialWallProfileMode;
  const overcoatLabel = OVERCOAT_MODEL_LABELS[overcoatModel] ?? overcoatModel;
  const isExtendedTp = isExtendedTpKinetics(kineticsModel);
  const isM7Pah = isM7KineticsModel(kineticsModel);
  const isM8PropanePah = isM8KineticsModel(kineticsModel);
  const isM9 = isM9KineticsModel(kineticsModel);
  const isM9Propane = kineticsModel === 'm9-propane-2tier-pah';
  const isPropaneCh4 = isM8PropanePah || isM9Propane;
  const isPahKinetics = isM7Pah || isM8PropanePah || isM9;
  const sootLossPct = diag?.numericalAudit?.sootCarbonLossPct ?? diag?.sootCarbonLossPct ?? result.sootRisk?.sootCarbonLossPct;
  const sootYieldPct = diag?.numericalAudit?.sootYieldPct ?? diag?.sootYieldPct ?? result.sootRisk?.sootYieldPct;
  const wallDepPct = diag?.numericalAudit?.wallDepositionPct ?? diag?.wallDepositionPct ?? result.sootRisk?.wallDepositionPct;
  const outletLightPahPpm = diag?.numericalAudit?.outletLightPahPpm ?? diag?.outletLightPahPpm ?? result.sootRisk?.outletLightPahPpm;
  const peakLightPahMolM3 = diag?.numericalAudit?.peakLightPahMolM3 ?? diag?.peakLightPahMolM3 ?? result.sootRisk?.peakLightPahMolM3;
  const outletPahPpm = diag?.numericalAudit?.outletPahPpm ?? diag?.outletPahPpm ?? result.sootRisk?.outletPahPpm;
  const peakPahMolM3 = diag?.numericalAudit?.peakPahMolM3 ?? diag?.peakPahMolM3 ?? result.sootRisk?.peakPahMolM3;
  const outletCh4MolPct = diag?.numericalAudit?.outletCh4MolPct ?? diag?.outletCh4MolPct ?? result.sootRisk?.outletCh4MolPct;
  const maxHImbalPct = diag?.numericalAudit?.maxHydrogenImbalancePct ?? diag?.maxHydrogenImbalancePct;
  const showSootKpi = sootLossPct != null && Number.isFinite(sootLossPct) && (sootLossPct > 0 || isExtendedTp);
  const showSootYieldKpi = sootYieldPct != null && Number.isFinite(sootYieldPct) && (sootYieldPct > 0 || isExtendedTp);
  const showWallKpi = wallDepPct != null && Number.isFinite(wallDepPct) && (wallDepPct > 0 || wallReactionMode === 'graphite-wall');
  const showLightPahKpi = outletLightPahPpm != null && Number.isFinite(outletLightPahPpm) && (outletLightPahPpm > 0 || isM9);
  const showPeakLightPahInline = peakLightPahMolM3 != null && Number.isFinite(peakLightPahMolM3) && (peakLightPahMolM3 > 0 || isM9);
  const showPahKpi = outletPahPpm != null && Number.isFinite(outletPahPpm) && (outletPahPpm > 0 || isPahKinetics);
  const showPeakPahInline = peakPahMolM3 != null && Number.isFinite(peakPahMolM3) && (peakPahMolM3 > 0 || isPahKinetics);
  const showCh4Kpi = outletCh4MolPct != null && Number.isFinite(outletCh4MolPct) && (outletCh4MolPct > 0 || isPropaneCh4);
  const fmtPeakPah = (v: number) => (v === 0 ? '0' : (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e4 ? v.toExponential(2) : v.toPrecision(3)));
  const sootKpi = showSootKpi
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiSootLoss'))}</span><strong>${sootLossPct!.toFixed(2)}%${showSootYieldKpi ? ` · ${escapeHtml(t('report.kpiSootYieldInline', { pct: sootYieldPct!.toFixed(2) }))}` : ''}</strong></div>`
    : '';
  const wallKpi = showWallKpi
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiWallDep'))}</span><strong>${wallDepPct!.toFixed(2)}%</strong></div>`
    : '';
  const hImbalInline = maxHImbalPct != null && Number.isFinite(maxHImbalPct)
    ? ` · ${escapeHtml(t('report.kpiHImbalInline', { pct: maxHImbalPct === 0 ? '0' : maxHImbalPct.toPrecision(3) }))}`
    : '';
  const ch4Kpi = showCh4Kpi
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiOutletCh4'))}</span><strong>${outletCh4MolPct!.toFixed(2)}%${hImbalInline}</strong></div>`
    : '';
  const hImbalKpi = !showCh4Kpi && maxHImbalPct != null && Number.isFinite(maxHImbalPct)
    ? `<div class="kpi"><span>${escapeHtml(t('acceptance.audit.dtMaxHImbal'))}</span><strong>${maxHImbalPct === 0 ? '0' : maxHImbalPct.toPrecision(3)}%</strong></div>`
    : '';
  const lightPahKpi = showLightPahKpi
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiOutletLightPah'))}</span><strong>${outletLightPahPpm !== 0 && Math.abs(outletLightPahPpm!) < 0.01 ? outletLightPahPpm!.toPrecision(2) : outletLightPahPpm!.toFixed(2)} ppm${showPeakLightPahInline ? ` · ${escapeHtml(t('report.kpiPeakPahInline', { val: fmtPeakPah(peakLightPahMolM3!) }))}` : ''}</strong></div>`
    : '';
  const pahKpi = showPahKpi
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiOutletPah'))}</span><strong>${outletPahPpm !== 0 && Math.abs(outletPahPpm!) < 0.01 ? outletPahPpm!.toPrecision(2) : outletPahPpm!.toFixed(2)} ppm${showPeakPahInline ? ` · ${escapeHtml(t('report.kpiPeakPahInline', { val: fmtPeakPah(peakPahMolM3!) }))}` : ''}</strong></div>`
    : '';
  const ds = diag?.dualScale;
  const dualScaleKpi = ds
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiDualScaleEps'))}</span><strong>${ds.meanEpsMicro.toFixed(3)} / ${ds.meanEpsMacro.toFixed(3)} · ${escapeHtml(t('report.kpiMicroSealedInline', { pct: (ds.closedMicroFraction * 100).toFixed(1) }))}</strong></div>
      <div class="kpi"><span>${escapeHtml(t('report.kpiDualScaleCoat'))}</span><strong>${ds.meanMacroCoatingUm.toFixed(2)} µm · η=${ds.meanTowEffectiveness.toFixed(3)}</strong></div>`
    : '';
  const buoyDiag = diag?.buoyancy ?? null;
  const awpDiag = diag?.axialWallProfile ?? null;
  const ocDiag = diag?.overcoat ?? null;
  const ocDepPct = ocDiag?.overcoatDepositionPct ?? diag?.overcoatDepositionPct ?? diag?.numericalAudit?.overcoatDepositionPct;
  const ocMassG = ocDiag?.overcoatMassG ?? diag?.overcoatMassG ?? diag?.numericalAudit?.overcoatMassG;
  const ocMeanUm = ocDiag?.meanThicknessUm ?? diag?.meanOvercoatThicknessUm ?? diag?.numericalAudit?.meanOvercoatThicknessUm;
  const ocMaxUm = ocDiag?.maxThicknessUm ?? diag?.maxOvercoatThicknessUm ?? diag?.numericalAudit?.maxOvercoatThicknessUm;
  const ocBotUm = ocDiag?.bottomThicknessUm ?? diag?.numericalAudit?.bottomOvercoatThicknessUm;
  const ocTopUm = ocDiag?.topThicknessUm ?? diag?.numericalAudit?.topOvercoatThicknessUm;
  const ocSideUm = ocDiag?.sideThicknessUm ?? diag?.numericalAudit?.sideOvercoatThicknessUm;
  const ocSealedPct = ocDiag?.sealedExternalAreaFractionPct ?? diag?.numericalAudit?.sealedExternalAreaFractionPct;
  const showOvercoat = Boolean(
    ocDiag
    || overcoatModel === 'external-crust'
    || (ocDepPct != null && Number.isFinite(ocDepPct) && ocDepPct > 0)
    || (ocMeanUm != null && Number.isFinite(ocMeanUm) && ocMeanUm > 0),
  );
  const fmtUm = (v?: number | null) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(2));
  const buoyancyKpi = buoyDiag
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiBuoyancy'))}</span><strong>Gr=${fmtPeakPah(buoyDiag.grashofNumber)} · Ri=${fmtPeakPah(buoyDiag.richardsonNumber)} · Ra=${fmtPeakPah(buoyDiag.rayleighNumber)} · ${escapeHtml(t('report.kpiBuoyancyRecircInline', { recirc: buoyDiag.recirculationFractionPct.toFixed(1), dT: buoyDiag.thermalStratificationC.toFixed(1) }))} · ${escapeHtml(buoyDiag.converged ? t('prod.buoyancyConvOk') : t('prod.buoyancyConvUnsteady'))}</strong></div>`
    : '';
  const axialWallKpi = awpDiag
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiAxialWall'))}</span><strong>${escapeHtml(AXIAL_WALL_PROFILE_MODE_LABELS[awpDiag.mode as keyof typeof AXIAL_WALL_PROFILE_MODE_LABELS] ?? awpDiag.mode)} · ${awpDiag.wallTempMinC.toFixed(1)}–${awpDiag.wallTempMaxC.toFixed(1)} °C · T_in=${awpDiag.inletGasTempC.toFixed(1)} °C</strong></div>`
    : '';
  const overcoatKpi = showOvercoat
    ? `<div class="kpi"><span>${escapeHtml(t('report.kpiOvercoatCrust'))}</span><strong>${fmtUm(ocMeanUm)} / ${fmtUm(ocMaxUm)} µm · ${escapeHtml(t('report.kpiOvercoatSidesInline', { bot: fmtUm(ocBotUm), top: fmtUm(ocTopUm), side: fmtUm(ocSideUm) }))}</strong></div>
      <div class="kpi"><span>${escapeHtml(t('report.kpiOvercoatBalance'))}</span><strong>${ocDepPct != null && Number.isFinite(ocDepPct) ? `${ocDepPct.toFixed(2)}%` : '—'}${ocMassG != null && Number.isFinite(ocMassG) ? ` (${ocMassG.toPrecision(3)} g)` : ''} · ${escapeHtml(t('report.kpiOvercoatSealedInline', { pct: ocSealedPct != null && Number.isFinite(ocSealedPct) ? ocSealedPct.toFixed(1) : '—' }))}</strong></div>`
    : '';
  const buoyancyUnsteadyInAudit = Boolean(
    diag?.numericalAudit && buoyDiag && !buoyDiag.converged && buoyDiag.rayleighNumber > 1e6,
  );
  const hasHighRaWarning = !buoyancyUnsteadyInAudit && Boolean(
    result.solverWarningCodes?.includes('SOLVER_BUOYANCY_HIGH_RA_UNSTEADY')
    || result.solverWarningEntries?.some(e => e.code === 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'),
  );
  const highRaWarningLines = hasHighRaWarning
    ? formatSolverWarnings({
      solverWarnings: result.solverWarnings,
      solverWarningCodes: result.solverWarningCodes?.filter(c => c === 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'),
      solverWarningEntries: result.solverWarningEntries?.filter(e => e.code === 'SOLVER_BUOYANCY_HIGH_RA_UNSTEADY'),
    })
    : [];
  const showAxialCfg = axialWallProfileMode !== 'off'
    || (cfg.inletGasTempC != null && Number.isFinite(cfg.inletGasTempC) && Math.abs(cfg.inletGasTempC - 26.85) > 1e-6)
    || Boolean(awpDiag);
  const tempBasisLabel = INLET_VELOCITY_TEMP_BASIS_LABELS[cfg.inletVelocityTemperatureBasis] ?? cfg.inletVelocityTemperatureBasis;
  const areaBasisLabel = INLET_AREA_BASIS_LABELS[cfg.inletAreaBasis] ?? cfg.inletAreaBasis;
  const isVelocityControl = cfg.inletControlMode === 'velocity' || cfg.flow == null;
  const effSlmFromAudit = diag?.boundaryAudit?.flowAndVelocity.effectiveFlowSlm;
  const velText = cfg.inletVelocityMs != null ? `${cfg.inletVelocityMs} m/s` : '—';
  const inletControlCfgRow = isVelocityControl
    ? `<div class="cfg-row"><span>${escapeHtml(t('report.inletVelRow'))}</span><strong>${escapeHtml(t('report.inletVelDetail', {
      vel: velText,
      tempBasis: tempBasisLabel,
      areaBasis: areaBasisLabel,
      equiv: effSlmFromAudit != null ? t('report.inletVelEquiv', { slm: effSlmFromAudit.toFixed(4) }) : '',
      press: cfg.pressure,
    }))}</strong></div>`
    : `<div class="cfg-row"><span>${escapeHtml(t('report.inletFlowRow'))}</span><strong>${cfg.flow} SLM · ${cfg.pressure} kPa</strong></div>`;
  const engineeringSection = `<section class="card">
    <h2>${escapeHtml(t('report.engTitle'))}</h2>
    ${auditSummary(diag?.numericalAudit, {
      m6Active: isExtendedTp,
      m7PahActive: isM7Pah,
      m8PropaneActive: isM8PropanePah,
      m9Active: isM9,
      m9PropaneActive: isM9Propane,
      wallActive: wallReactionMode === 'graphite-wall',
      dualScale: ds,
      buoyancy: buoyDiag,
      axialWallProfile: awpDiag,
      overcoat: ocDiag,
      overcoatActive: showOvercoat,
    })}
    ${highRaWarningLines.length ? highRaWarningLines.map(w => `<p class="audit-warn">${escapeHtml(w)}</p>`).join('') : ''}
    ${boundaryAuditSummary(diag?.boundaryAudit)}
    <ul><li>${escapeHtml(result.engine === 'python-fvm-coupled' ? t('report.bullet.fvm') : t('report.bullet.worker'))}</li>
    <li>${escapeHtml(t('report.bullet.closure'))}</li>
    ${cfg.hydrogenSiteSaturation === 'local'
      ? `<li>${escapeHtml(t('report.bullet.siteLocal'))}</li>`
      : cfg.hydrogenSiteSaturation ? `<li>${escapeHtml(t('report.bullet.siteFeed'))}</li>` : ''}
    ${microModel === 'm8-laminate-crack'
      ? `<li>${escapeHtml(t('report.bullet.m8LaminateMicro', { label: microLabel, fiber: fiberLabel, code: fiberOrientation }))}</li>`
      : microModel === 'm7-dual-scale-tow'
        ? `<li>${escapeHtml(t('report.bullet.m7DualScaleMicro', { label: microLabel, fiber: fiberLabel, code: fiberOrientation }))}</li>`
        : microModel !== 'legacy'
          ? `<li>${escapeHtml(t('report.bullet.m3Micro', { label: microLabel, fiber: fiberLabel, code: fiberOrientation }))}</li>`
          : ''}
    ${kineticsModel === 'm9-methane-creck-pah'
      ? `<li>${escapeHtml(t('report.bullet.m9MethaneCreckPahKinetics', { label: kineticsLabel }))}</li>`
      : kineticsModel === 'm9-propane-2tier-pah'
        ? `<li>${escapeHtml(t('report.bullet.m9Propane2TierPahKinetics', { label: kineticsLabel }))}</li>`
        : kineticsModel === 'm8-propane-pah'
          ? `<li>${escapeHtml(t('report.bullet.m8PropanePahKinetics', { label: kineticsLabel }))}</li>`
          : kineticsModel === 'm7-high-t-pah-soot'
            ? `<li>${escapeHtml(t('report.bullet.m7HighTPahSootKinetics', { label: kineticsLabel }))}</li>`
            : kineticsModel === 'm6-propane-pathway'
              ? `<li>${escapeHtml(t('report.bullet.m6PropaneKinetics', { label: kineticsLabel }))}</li>`
              : kineticsModel === 'm6-high-t-soot'
                ? `<li>${escapeHtml(t('report.bullet.m6HighTSootKinetics', { label: kineticsLabel }))}</li>`
                : kineticsModel !== 'legacy'
                  ? `<li>${escapeHtml(t('report.bullet.m3Kinetics', { label: kineticsLabel }))}</li>`
                  : ''}
    ${wallReactionMode !== 'off'
      ? `<li>${escapeHtml(t('report.bullet.m6GraphiteWall', { label: wallReactionLabel }))}</li>`
      : ''}
    ${microModel === 'legacy' && fiberOrientation !== 'isotropic'
      ? `<li>${escapeHtml(t('report.bullet.fiberLegacy', { fiber: fiberLabel, code: fiberOrientation }))}</li>`
      : ''}
    ${kineticsModel !== 'legacy' && !isM6KineticsModel(kineticsModel) && !isM7KineticsModel(kineticsModel) && !isM8KineticsModel(kineticsModel) && !isM9KineticsModel(kineticsModel) && cfg.textureDensityCoupling
      ? `<li>${escapeHtml(t('report.bullet.m3Texture'))}</li>`
      : ''}
    ${thermalBoundaryMode !== 'legacy'
      ? `<li>${escapeHtml(t('report.bullet.m4Thermal', { label: thermalBoundaryLabel }))}</li>`
      : ''}
    ${substepConservationMode !== 'legacy-frozen'
      ? `<li>${escapeHtml(t('report.bullet.m4Substep', { label: substepConservationLabel }))}</li>`
      : ''}
    ${textureDensityModel !== 'legacy'
      ? `<li>${escapeHtml(t('report.bullet.m4Texture', { label: textureDensityLabel }))}</li>`
      : ''}
    ${molarExpansionFlow
      ? `<li>${escapeHtml(t('report.bullet.m4MolarExpansion'))}</li>`
      : ''}
    ${buoyancyMode !== 'legacy'
      ? `<li>${escapeHtml(t('report.bullet.m10Buoyancy', { label: buoyancyLabel }))}</li>`
      : ''}
    ${showAxialCfg
      ? `<li>${escapeHtml(t('report.bullet.m10AxialWall', { label: axialWallLabel, tIn: (cfg.inletGasTempC ?? 26.85).toFixed(1) }))}</li>`
      : ''}
    ${overcoatModel !== 'off'
      ? `<li>${escapeHtml(t('report.bullet.m10Overcoat', { label: overcoatLabel }))}</li>`
      : ''}
    ${cfg.textureDensityCoupling ? `<li>${escapeHtml(t('report.bullet.texture'))}</li>` : ''}
    ${cfg.mechanismYaml ? `<li>${escapeHtml(t('report.bullet.mechanism'))}</li>` : ''}
    ${cfg.radiationMode === 'surface' ? `<li>${escapeHtml(t('report.bullet.surfaceRad'))}</li>` : ''}
    ${cfg.couplingMode === 'two-scale' ? `<li>${escapeHtml(t('report.bullet.twoScale'))}</li>` : ''}
    ${isVelocityControl ? `<li>${escapeHtml(t('report.bullet.velocity', { vel: velText, tempBasis: tempBasisLabel, areaBasis: areaBasisLabel }))}</li>` : ''}
    ${cfg.speciesConvergenceMode === 'adaptive' ? `<li>${escapeHtml(t('report.bullet.adaptive', { rtol: String(cfg.speciesRtol), maxIter: cfg.speciesMaxIterations, relax: cfg.speciesRelaxation }))}</li>` : ''}</ul>
    <div class="cfg-grid">
    <div class="cfg-row"><span>${escapeHtml(t('report.rowGridVersion'))}</span><strong>${escapeHtml(cfg.gridResolution)} / ${escapeHtml(provenance?.solverVersion ?? '—')}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowInletMode'))}</span><strong>${escapeHtml(isVelocityControl ? t('report.inletModeVel', { vel: cfg.inletVelocityMs ?? '—' }) : t('report.inletModeFlow'))}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowSpeciesMode'))}</span><strong>${escapeHtml(cfg.speciesConvergenceMode === 'adaptive'
      ? t('report.speciesModeAdaptive', { rtol: cfg.speciesRtol, max: cfg.speciesMaxIterations, relax: cfg.speciesRelaxation })
      : t('report.speciesModeFixed'))}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowMicro'))}</span><strong>${escapeHtml(microLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowKinetics'))}</span><strong>${escapeHtml(kineticsLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowWallReaction'))}</span><strong>${escapeHtml(wallReactionLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowFiber'))}</span><strong>${escapeHtml(fiberLabel)} (${escapeHtml(fiberOrientation)})</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowThermalBoundary'))}</span><strong>${escapeHtml(thermalBoundaryLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowSubstepConservation'))}</span><strong>${escapeHtml(substepConservationLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowTextureDensityModel'))}</span><strong>${escapeHtml(textureDensityLabel)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowMolarExpansion'))}</span><strong>${escapeHtml(molarExpansionFlow ? t('report.molarExpansionOn') : t('report.molarExpansionOff'))}</strong></div>
    ${buoyancyMode !== 'legacy' || buoyDiag ? `<div class="cfg-row"><span>${escapeHtml(t('report.rowBuoyancyMode'))}</span><strong>${escapeHtml(buoyancyLabel)}</strong></div>` : ''}
    ${showAxialCfg ? `<div class="cfg-row"><span>${escapeHtml(t('report.rowAxialWallProfile'))}</span><strong>${escapeHtml(axialWallLabel)} (T_in=${(cfg.inletGasTempC ?? 26.85).toFixed(1)} °C)</strong></div>` : ''}
    ${overcoatModel !== 'off' || ocDiag ? `<div class="cfg-row"><span>${escapeHtml(t('report.rowOvercoatModel'))}</span><strong>${escapeHtml(overcoatLabel)}</strong></div>` : ''}
    <div class="cfg-row"><span>${escapeHtml(t('report.rowKinVer'))}</span><strong>${escapeHtml(cfg.kineticScaleModelVersion)} / ${escapeHtml(cfg.kineticScaleSource)}</strong></div>
    <div class="cfg-row"><span>${escapeHtml(t('report.rowGitCommit'))}</span><strong>${escapeHtml(provenance?.gitCommit || '—')}</strong></div>
    </div>
    <p>${escapeHtml(t('report.paramHash', { format: provenance?.hashFormat ?? '—' }))}<br><code style="overflow-wrap:anywhere">${escapeHtml(provenance?.parameterHash ?? '—')}</code></p>
    </section>
    <section class="card"><h2>${escapeHtml(t('report.meshTitle'))}</h2>${meshStudy ? meshStudyTable(meshStudy) : `<p>${escapeHtml(t('report.meshEmpty'))}</p>`}</section>
    ${cfg.schedule?.length ? `<section class="card"><h2>${escapeHtml(t('report.scheduleTitle'))}</h2><table>
      <thead><tr><th>${escapeHtml(t('report.colSeg'))}</th><th>${escapeHtml(t('report.colHours'))}</th><th>${escapeHtml(t('report.colTemp'))}</th><th>${escapeHtml(t('report.colPress'))}</th><th>${escapeHtml(t('report.colFlow'))}</th><th>${escapeHtml(t('report.colTempMode'))}</th></tr></thead>
      <tbody>${cfg.schedule.map((step, i) => `<tr><td>${i + 1}</td><td>${step.hours}</td><td>${step.temperature}</td><td>${step.pressure}</td><td>${step.flow}</td><td>${escapeHtml(step.ramp ? t('report.tempRamp') : t('report.tempConst'))}</td></tr>`).join('')}</tbody>
      </table></section>` : ''}`;

  const timestamp = new Date().toISOString().replace('T', ' ').slice(0, 19);
  const titleText = t('report.title', { temp: cfg.temperature, gas: labelFrom(GAS_KEYS, cfg.gas) });
  const locale = getLocale();

  return `<!doctype html>
<html lang="${locale}">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(titleText)}</title>
  <style>
    :root { color-scheme: light; --ink: #0f172a; --muted: #475569; --line: #cbd5e1; --bg: #f8fafc; --card: #ffffff; --accent: #0284c7; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 28px 20px; font-family: "Inter", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif; color: var(--ink); background: var(--bg); line-height: 1.55; font-size: 13px; }
    .container { max-width: 980px; margin: 0 auto; display: grid; gap: 18px; }
    header.report-header { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 20px 24px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 12px; }
    header h1 { margin: 0 0 6px; font-size: 20px; color: var(--ink); }
    .meta { color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 12px; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; background: ${converged && !speciesFailed ? '#dcfce7' : '#fee2e2'}; color: ${converged && !speciesFailed ? '#166534' : '#991b1b'}; }
    .audit-warn { color: #b45309; font-weight: 600; }
    .audit-summary { margin: 10px 0 12px; padding: 10px 14px; border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 8px; background: #f8fafc; }
    .audit-summary h3, .audit-summary h4 { margin: 0 0 6px; font-size: 13px; }
    .audit-values { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 14px; margin: 8px 0; font-variant-numeric: tabular-nums; }
    .audit-values dt { color: var(--muted); }
    .audit-values dd { margin: 0; text-align: right; overflow-wrap: anywhere; }
    .field-hint { color: var(--muted); font-size: 12px; margin: 4px 0 6px; }
    .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 22px; }
    h2 { margin: 0 0 12px; font-size: 15px; border-bottom: 1px solid var(--line); padding-bottom: 8px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
    .kpi { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: #f8fafc; }
    .kpi span { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
    .kpi strong { font-size: 15px; font-variant-numeric: tabular-nums; color: var(--ink); }
    .cfg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px 18px; }
    .cfg-row { display: flex; justify-content: space-between; border-bottom: 1px dashed var(--line); padding: 5px 0; }
    .cfg-row span { color: var(--muted); }
    .snapshot-wrap img { display: block; max-width: 100%; border-radius: 8px; border: 1px solid var(--line); }
    table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: right; }
    th { background: #f1f5f9; font-weight: 600; color: var(--muted); }
    th:first-child, td:first-child { text-align: left; }
    footer { text-align: center; color: var(--muted); font-size: 11px; padding: 8px 0 16px; }
    @media print { body { background: #fff; padding: 0; } .card, header.report-header { break-inside: avoid; box-shadow: none; } }
  </style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div>
        <h1>${escapeHtml(titleText)}</h1>
        <div class="meta">
          <span>${escapeHtml(t('report.metaTime', { time: timestamp }))}</span>
          <span>${escapeHtml(t('report.metaSolver', { engine: engineLabel }))}</span>
          <span>${escapeHtml(t('report.metaGrid', { grid: gridStr }))}</span>
          <span>${escapeHtml(t('report.metaElapsed', { elapsed: elapsedStr }))}</span>
          <span>${escapeHtml(t('report.metaTimePos', { cur: frame ? frame.time.toFixed(1) : cfg.hours, total: cfg.hours }))}</span>
        </div>
      </div>
      <span class="badge">${escapeHtml(convLabel)}</span>
    </header>

    ${safeSnapshot}

    ${validationSection}
    ${engineeringSection}

    <section class="card">
      <h2>${escapeHtml(t('report.kpiTitle'))}</h2>
      <div class="kpi-grid">
        <div class="kpi"><span>${escapeHtml(t('report.kpiDensity'))}</span><strong>${frame ? frame.mean.toFixed(4) : cfg.initialDensity.toFixed(4)} g/cm³</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiUniformity'))}</span><strong>${frame ? frame.uniformity.toFixed(1) : '—'} %</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiGainInit'))}</span><strong>${frame ? frame.gain.toFixed(1) : '0'} g / ${result.initialMass.toFixed(1)} g</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiPorosity'))}</span><strong>${frame ? frame.porosity.toFixed(1) : '—'} %</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiDp'))}</span><strong>${dp != null ? `${dp.toFixed(3)} Pa` : '—'}</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiCarbonEff'))}</span><strong>${eff != null ? `${eff.toFixed(1)} %` : '—'}</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiCrustThiele'))}</span><strong>${crust != null ? `${crust.toFixed(2)}×` : '—'} · Φ=${thiele != null ? thiele.toFixed(2) : '—'}</strong></div>
        <div class="kpi"><span>${escapeHtml(t('report.kpiTempPower'))}</span><strong>${dt != null ? `${dt.toFixed(1)} °C` : '—'} · ${powerKw != null ? `${powerKw.toFixed(2)} kW` : '—'}</strong></div>
        ${sootKpi}
        ${wallKpi}
        ${ch4Kpi}
        ${lightPahKpi}
        ${pahKpi}
        ${hImbalKpi}
        ${dualScaleKpi}
        ${buoyancyKpi}
        ${axialWallKpi}
        ${overcoatKpi}
        ${ecviMetric}
      </div>
    </section>

    <section class="card">
      <h2>${escapeHtml(t('report.cfgTitle'))}</h2>
      <div class="cfg-grid">
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgSize'))}</span><strong>Ø ${cfg.diameter} × ${cfg.height} mm</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgLayout'))}</span><strong>${escapeHtml(t('report.cfgLayers', { layout: LAYOUT_NAMES[cfg.layout] ?? cfg.layout, layers }))}</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgThickGap'))}</span><strong>${cfg.thickness} mm / ${cfg.gap} mm</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgInitDensity'))}</span><strong>${cfg.initialDensity.toFixed(2)} g/cm³</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgRoute'))}</span><strong>${escapeHtml(labelFrom(ROUTE_KEYS, cfg.route))}</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgAtmos'))}</span><strong>${cfg.fraction}% ${escapeHtml(labelFrom(GAS_KEYS, cfg.gas))} / ${escapeHtml(labelFrom(CARRIER_KEYS, cfg.carrier))}</strong></div>
        ${inletControlCfgRow}
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgHumGrav'))}</span><strong>${cfg.humidityPpm} ppm · ${cfg.gravity} m/s²</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgHeating'))}</span><strong>${escapeHtml(labelFrom(HEATING_KEYS, cfg.heatingMode))}</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgTempHours'))}</span><strong>${cfg.temperature} °C · ${cfg.hours} h</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgCoil'))}</span><strong>${cfg.coilCurrent} A @ ${cfg.coilFrequency} kHz</strong></div>
        <div class="cfg-row"><span>${escapeHtml(t('report.cfgElectrode'))}</span><strong>${cfg.electrodeCurrent} A</strong></div>
      </div>
    </section>

    <section class="card">
      <h2>${escapeHtml(t('report.layerTitle'))}</h2>
      <table>
        <thead><tr><th>${escapeHtml(t('report.colLayer'))}</th><th>${escapeHtml(t('report.colMean'))}</th><th>${escapeHtml(t('report.colRange'))}</th><th>${escapeHtml(t('report.colKappa'))}</th><th>${escapeHtml(t('report.colThiele'))}</th><th>${escapeHtml(t('report.colMeanTemp'))}</th></tr></thead>
        <tbody>${layerRows}</tbody>
      </table>
    </section>

    ${sensorSection}

    <footer>Carbon Felt CVI Lab v2.0.0 · SI Multi-Physics Coupled Simulation Report</footer>
  </div>
</body>
</html>`;
}

import { LAYOUT_NAMES, layerCount, type Simulation } from '../model.ts';
import { escapeHtml } from './dom.ts';
import { meshStudyTable, type MeshStudy } from './mesh-study.ts';
import {
  FIBER_ORIENTATION_LABELS,
  INLET_AREA_BASIS_LABELS,
  INLET_VELOCITY_TEMP_BASIS_LABELS,
  KINETICS_MODEL_LABELS,
  MICROSTRUCTURE_MODEL_LABELS,
  auditSummary,
  boundaryAuditSummary,
  isSpeciesConvergenceFailed,
} from './acceptance.ts';

const ROUTE_LABELS: Record<string, string> = {
  bottom: '底部进气 → 顶部抽排',
  top: '顶部进气 → 底部抽排',
  side: '左侧法兰进气 → 右侧抽排',
};

const HEATING_LABELS: Record<string, string> = {
  resistance: '电阻加热管',
  induction: '感应耦合线圈',
  ecvi: '直接通电 E-CVI',
};

const GAS_LABELS: Record<string, string> = {
  methane: '甲烷 CH₄',
  propane: '丙烷 C₃H₈',
  argon: '氩气 Ar（惰性）',
};

const CARRIER_LABELS: Record<string, string> = {
  nitrogen: '氮气 N₂',
  hydrogen: '氢气 H₂',
  argon: '氩气 Ar',
};

const SENSOR_QTY_LABELS: Record<string, string> = {
  temperature: '温度',
  concentration: '碳源浓度',
  speed: '表观流速',
  pressure: '相对表压',
};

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
      ? 'Python 全三维 FVM'
      : result.solverModeUsed === 'axisymmetric'
        ? 'Python 2D-RZ 轴对称 FVM'
        : '离线 WebWorker 精简核';

  const speciesFailed = isSpeciesConvergenceFailed(diag?.numericalAudit?.speciesConvergence);
  const converged = diag?.converged;
  const convLabel = converged == null
    ? '未提供'
    : speciesFailed
      ? '组分未收敛（数值检查未通过）'
      : converged
        ? '全局流量平衡达标'
        : '全局流量平衡未达标';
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
          <h2>三维物理场视口快照</h2>
          <div class="snapshot-wrap"><img src="${escapeHtml(snapshotDataUrl)}" alt="CVI 三维物理场仿真截图" /></div>
        </section>`
      : '';

  const ecviMetric =
    cfg.heatingMode === 'ecvi' && diag
      ? `<div class="kpi"><span>E-CVI 端电压 / 等效内阻</span><strong>${diag.ecviVoltageV.toFixed(2)} V · ${diag.ecviResistanceOhm.toFixed(4)} Ω</strong></div>`
      : '';

  const layers = cfg.feltMesh.length ? (frame?.layerStats?.length ?? 0)
    : Math.max(layerCount(cfg), frame?.layerStats?.length ?? 0);
  const layerRows = Array.from({ length: layers }, (_, layerIdx) => {
    const st = frame?.layerStats?.[layerIdx];
    if (st) {
      return `<tr>
        <td>${cfg.feltMesh.length ? '导入预制体' : `层 ${layerIdx + 1}`}</td>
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
      <td>层 ${layerIdx + 1}</td>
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
        <h2>虚拟传感器探针测量结果 (不确定度 ±${cfg.sensorAccuracy.toFixed(1)}%)</h2>
        <table>
          <thead><tr><th>探针位置</th><th>物理量</th><th>坐标 (mm)</th><th>真值</th><th>测量值</th><th>±不确定度</th></tr></thead>
          <tbody>
            ${sensors
              .map(s => {
                const decimals = s.quantity === 'speed' ? 4 : 2;
                return `<tr>
                  <td>${escapeHtml(s.label)}</td>
                  <td>${escapeHtml(SENSOR_QTY_LABELS[s.quantity] ?? s.quantity)}</td>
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

  const validationSection = result.validation
    ? `<section class="card">
        <h2>定量可信度与标定状态</h2>
        <div class="cfg-grid">
          <div class="cfg-row"><span>定量状态</span><strong>${escapeHtml(
            result.validation.quantitativeStatus === 'multi-factor-calibrated' ? '多参数联合标定'
              : result.validation.quantitativeStatus === 'single-factor-calibrated' ? '单参数实验标定'
              : result.validation.quantitativeStatus === 'manual-adjusted-unvalidated' ? '手动调参，未验证'
                : '未标定名义模型')}</strong></div>
          <div class="cfg-row"><span>沉积动力学系数</span><strong>${result.validation.kineticScale.toFixed(3)}×</strong></div>
        </div>
        <p>${escapeHtml(result.validation.accuracyStatement)}</p>
        ${result.validation.windowIssues?.length ? `<ul>${result.validation.windowIssues.map(issue => `<li>${escapeHtml(issue)}</li>`).join('')}</ul>` : ''}
      </section>`
    : '';
  const provenance = result.provenance;
  const microModel = cfg.microstructureModel ?? provenance?.microstructureModel ?? 'legacy';
  const kineticsModel = cfg.kineticsModel ?? provenance?.kineticsModel ?? 'legacy';
  const fiberOrientation = cfg.fiberOrientation ?? provenance?.fiberOrientation ?? 'isotropic';
  const microLabel = MICROSTRUCTURE_MODEL_LABELS[microModel] ?? microModel;
  const kineticsLabel = KINETICS_MODEL_LABELS[kineticsModel] ?? kineticsModel;
  const fiberLabel = FIBER_ORIENTATION_LABELS[fiberOrientation] ?? fiberOrientation;
  const tempBasisLabel = INLET_VELOCITY_TEMP_BASIS_LABELS[cfg.inletVelocityTemperatureBasis] ?? cfg.inletVelocityTemperatureBasis;
  const areaBasisLabel = INLET_AREA_BASIS_LABELS[cfg.inletAreaBasis] ?? cfg.inletAreaBasis;
  const isVelocityControl = cfg.inletControlMode === 'velocity' || cfg.flow == null;
  const effSlmFromAudit = diag?.boundaryAudit?.flowAndVelocity.effectiveFlowSlm;
  const inletControlCfgRow = isVelocityControl
    ? `<div class="cfg-row"><span>入口速度控制 / 压力</span><strong>${cfg.inletVelocityMs != null ? `${cfg.inletVelocityMs} m/s` : '—'}（${escapeHtml(tempBasisLabel)} · ${escapeHtml(areaBasisLabel)}${effSlmFromAudit != null ? ` · 折算 ${effSlmFromAudit.toFixed(4)} SLM` : ''}）· ${cfg.pressure} kPa</strong></div>`
    : `<div class="cfg-row"><span>标准总流量 SLM（273.15 K / 101.325 kPa） / 压力</span><strong>${cfg.flow} SLM · ${cfg.pressure} kPa</strong></div>`;
  const engineeringSection = `<section class="card">
    <h2>模型假设与运行溯源</h2>
    ${auditSummary(diag?.numericalAudit)}
    ${boundaryAuditSummary(diag?.boundaryAudit)}
    <ul><li>${result.engine === 'python-fvm-coupled'
      ? '准稳态气相与热流场按耦合步更新，增密按子步积分。导出体素场从求解网格重采样。'
      : '离线核采用降阶模型，密度和流场用于工艺趋势分析。'}</li>
    <li>闭口阈值为体积分数 0.06。表观动力学以当前标定状态和文献覆盖范围解释。</li>
    ${cfg.hydrogenSiteSaturation === 'local'
      ? '<li>局部温氢饱和试算：含反应生成氢，使用 Li、Tang 等文献数据开发，未独立验证。</li>'
      : cfg.hydrogenSiteSaturation ? '<li>入口氢双位点试算：使用 Li 径向数据开发，未独立验证。入口 H₂/CH₄ 超过 0.5 时位点比例不再增加。</li>' : ''}
    ${microModel !== 'legacy'
      ? `<li>M3 微结构传输试算：${escapeHtml(microLabel)}（纤维取向张量：${escapeHtml(fiberLabel)} / ${escapeHtml(fiberOrientation)}），采用 Tomadakis–Sotirchos 双扭曲度与 Tomadakis–Robertson 渗透率；试算结果不计入固定验收。</li>`
      : ''}
    ${kineticsModel !== 'legacy'
      ? `<li>M3 反应动力学试算：${escapeHtml(kineticsLabel)}（与旧版氢气双位点模型互斥，标定来源自动降级为手动/名义）；试算结果不计入固定验收。</li>`
      : ''}
    ${microModel === 'legacy' && fiberOrientation !== 'isotropic'
      ? `<li>纤维取向设置为 ${escapeHtml(fiberLabel)}（${escapeHtml(fiberOrientation)}）；在 legacy 微结构模式下 Python FVM 保持既有各向同性传输，仅在 OpenFOAM 或非 legacy M3 微结构模式下驱动方向性张量。</li>`
      : ''}
    ${kineticsModel !== 'legacy' && cfg.textureDensityCoupling
      ? '<li>已显式在 M3 动力学试算基础上叠加织构-密度耦合（非默认组合），结果仅供织构敏感性探索参考。</li>'
      : ''}
    ${cfg.textureDensityCoupling ? '<li>局部织构决定新增热解碳的体积，历史沉积按各步织构累积。</li>' : ''}
    ${cfg.mechanismYaml ? '<li>气相反应由导入的 Cantera YAML 计算，表面沉积沿用内置模型。</li>' : ''}
    ${cfg.radiationMode === 'surface' ? '<li>面对面辐射采用透明气体、漫灰表面与恒温炉壁。</li>' : ''}
    ${cfg.couplingMode === 'two-scale' ? '<li>两尺度模式冻结初始反应器稳态场，在每层预制体的 48 个厚度单元中积分增密。出口碳通量按摄碳变化估计。</li>' : ''}
    ${isVelocityControl ? `<li>入口边界采用给定入口速度模式：${cfg.inletVelocityMs != null ? `${cfg.inletVelocityMs} m/s` : '—'}（${escapeHtml(tempBasisLabel)} · ${escapeHtml(areaBasisLabel)}），与标准流量互斥，不计入固定验收。</li>` : ''}
    ${cfg.speciesConvergenceMode === 'adaptive' ? `<li>非线性自适应组分收敛试算：相对容差 rtol = ${escapeHtml(String(cfg.speciesRtol))}，单宏步上限 ${cfg.speciesMaxIterations} 次，滞后欠松弛系数 ω = ${cfg.speciesRelaxation}。试算结果不计入固定验收。</li>` : ''}</ul>
    <div class="cfg-grid">
    <div class="cfg-row"><span>网格档位 / 求解器版本</span><strong>${escapeHtml(cfg.gridResolution)} / ${escapeHtml(provenance?.solverVersion ?? '—')}</strong></div>
    <div class="cfg-row"><span>入口控制模式</span><strong>${escapeHtml(isVelocityControl ? `给定入口速度 (${cfg.inletVelocityMs ?? '—'} m/s)` : '给定标准流量 SLM（273.15 K / 101.325 kPa）')}</strong></div>
    <div class="cfg-row"><span>组分收敛模式</span><strong>${escapeHtml(cfg.speciesConvergenceMode === 'adaptive' ? `自适应 (rtol=${cfg.speciesRtol}, max=${cfg.speciesMaxIterations}, ω=${cfg.speciesRelaxation})` : '固定迭代')}</strong></div>
    <div class="cfg-row"><span>微结构模型</span><strong>${escapeHtml(microLabel)}</strong></div>
    <div class="cfg-row"><span>动力学模型</span><strong>${escapeHtml(kineticsLabel)}</strong></div>
    <div class="cfg-row"><span>纤维取向张量</span><strong>${escapeHtml(fiberLabel)} (${escapeHtml(fiberOrientation)})</strong></div>
    <div class="cfg-row"><span>动力学版本 / 来源</span><strong>${escapeHtml(cfg.kineticScaleModelVersion)} / ${escapeHtml(cfg.kineticScaleSource)}</strong></div>
    <div class="cfg-row"><span>Git 提交</span><strong>${escapeHtml(provenance?.gitCommit || '—')}</strong></div>
    </div>
    <p>参数哈希 (${escapeHtml(provenance?.hashFormat ?? '—')})<br><code style="overflow-wrap:anywhere">${escapeHtml(provenance?.parameterHash ?? '—')}</code></p>
    </section>
    <section class="card"><h2>网格研究 · 终态</h2>${meshStudy ? meshStudyTable(meshStudy) : '<p>当前运行尚无三档网格对比。</p>'}</section>
    ${cfg.schedule?.length ? `<section class="card"><h2>工艺时间表</h2><table>
      <thead><tr><th>工艺段</th><th>时长 (h)</th><th>目标温度 (°C)</th><th>总压 (kPa)</th><th>标准流量 SLM（273.15 K / 101.325 kPa）</th><th>温度方式</th></tr></thead>
      <tbody>${cfg.schedule.map((step, i) => `<tr><td>${i + 1}</td><td>${step.hours}</td><td>${step.temperature}</td><td>${step.pressure}</td><td>${step.flow}</td><td>${step.ramp ? '渐变' : '恒温'}</td></tr>`).join('')}</tbody>
      </table></section>` : ''}`;

  const timestamp = new Date().toISOString().replace('T', ' ').slice(0, 19);
  const titleText = `CVI 多物理场仿真工程报告 · ${cfg.temperature}°C · ${GAS_LABELS[cfg.gas] ?? cfg.gas}`;

  return `<!doctype html>
<html lang="zh-CN">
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
          <span>生成时间: ${escapeHtml(timestamp)} UTC</span>
          <span>求解器: ${escapeHtml(engineLabel)}</span>
          <span>网格尺度: ${escapeHtml(gridStr)}</span>
          <span>计算耗时: ${escapeHtml(elapsedStr)}</span>
          <span>时刻: ${frame ? frame.time.toFixed(1) : cfg.hours} h / ${cfg.hours} h</span>
        </div>
      </div>
      <span class="badge">${escapeHtml(convLabel)}</span>
    </header>

    ${safeSnapshot}

    ${validationSection}
    ${engineeringSection}

    <section class="card">
      <h2>关键致密化与多物理场指标</h2>
      <div class="kpi-grid">
        <div class="kpi"><span>平均体积密度</span><strong>${frame ? frame.mean.toFixed(4) : cfg.initialDensity.toFixed(4)} g/cm³</strong></div>
        <div class="kpi"><span>致密均匀性</span><strong>${frame ? frame.uniformity.toFixed(1) : '—'} %</strong></div>
        <div class="kpi"><span>累计沉积碳 / 初始质量</span><strong>${frame ? frame.gain.toFixed(1) : '0'} g / ${result.initialMass.toFixed(1)} g</strong></div>
        <div class="kpi"><span>剩余开孔率</span><strong>${frame ? frame.porosity.toFixed(1) : '—'} %</strong></div>
        <div class="kpi"><span>床层总压降 ΔP</span><strong>${dp != null ? `${dp.toFixed(3)} Pa` : '—'}</strong></div>
        <div class="kpi"><span>碳源利用率</span><strong>${eff != null ? `${eff.toFixed(1)} %` : '—'}</strong></div>
        <div class="kpi"><span>结壳比 / 均值 Φ</span><strong>${crust != null ? `${crust.toFixed(2)}×` : '—'} · Φ=${thiele != null ? thiele.toFixed(2) : '—'}</strong></div>
        <div class="kpi"><span>碳毡温差 ΔT / 功率</span><strong>${dt != null ? `${dt.toFixed(1)} °C` : '—'} · ${powerKw != null ? `${powerKw.toFixed(2)} kW` : '—'}</strong></div>
        ${ecviMetric}
      </div>
    </section>

    <section class="card">
      <h2>炉体装填与工艺边界参数</h2>
      <div class="cfg-grid">
        <div class="cfg-row"><span>炉体尺寸</span><strong>Ø ${cfg.diameter} × ${cfg.height} mm</strong></div>
        <div class="cfg-row"><span>装填排布</span><strong>${escapeHtml(LAYOUT_NAMES[cfg.layout] ?? cfg.layout)} (${layers} 层)</strong></div>
        <div class="cfg-row"><span>厚度 / 层间距</span><strong>${cfg.thickness} mm / ${cfg.gap} mm</strong></div>
        <div class="cfg-row"><span>初始密度</span><strong>${cfg.initialDensity.toFixed(2)} g/cm³</strong></div>
        <div class="cfg-row"><span>进气方式</span><strong>${escapeHtml(ROUTE_LABELS[cfg.route] ?? cfg.route)}</strong></div>
        <div class="cfg-row"><span>气氛组成</span><strong>${cfg.fraction}% ${escapeHtml(GAS_LABELS[cfg.gas] ?? cfg.gas)} / ${escapeHtml(CARRIER_LABELS[cfg.carrier] ?? cfg.carrier)}</strong></div>
        ${inletControlCfgRow}
        <div class="cfg-row"><span>水分含量 / 重力</span><strong>${cfg.humidityPpm} ppm · ${cfg.gravity} m/s²</strong></div>
        <div class="cfg-row"><span>加热方式</span><strong>${escapeHtml(HEATING_LABELS[cfg.heatingMode] ?? cfg.heatingMode)}</strong></div>
        <div class="cfg-row"><span>炉温 / 时长</span><strong>${cfg.temperature} °C · ${cfg.hours} h</strong></div>
        <div class="cfg-row"><span>感应参数</span><strong>${cfg.coilCurrent} A @ ${cfg.coilFrequency} kHz</strong></div>
        <div class="cfg-row"><span>电极电流</span><strong>${cfg.electrodeCurrent} A</strong></div>
      </div>
    </section>

    <section class="card">
      <h2>分层致密化定量统计</h2>
      <table>
        <thead><tr><th>层位</th><th>均值 (g/cm³)</th><th>极差 (g/cm³)</th><th>渗透保留</th><th>平均 Thiele Φ</th><th>平均温度</th></tr></thead>
        <tbody>${layerRows}</tbody>
      </table>
    </section>

    ${sensorSection}

    <footer>Carbon Felt CVI Lab v2.0.0 · SI Multi-Physics Coupled Simulation Report</footer>
  </div>
</body>
</html>`;
}

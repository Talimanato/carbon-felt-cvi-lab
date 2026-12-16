import type { CampaignIntakeAudit } from '../model.ts';
import { escapeHtml } from './dom.ts';
import { t, type MessageKey } from '../i18n.ts';

export interface CampaignRunScore {
  runId: string;
  meanAbsGainErrorPct: number;
  layerDensityRMSE?: number | null;
  flowBalancePassed: boolean | null;
  speciesConverged?: boolean | null;
  speciesFailedSteps?: number | null;
  carbonImbalancePct?: number | null;
  speciesOk?: boolean | null;
  carbonOk?: boolean | null;
}

export interface CampaignFit {
  training: CampaignRunScore[];
  holdout: CampaignRunScore[];
  identifiable: boolean;
  converged: boolean;
  usable?: boolean;
  parameters: Record<string, number>;
  ci95?: Record<string, [number, number] | null> | null;
  intakeAudit?: CampaignIntakeAudit | null;
}

export interface CampaignPreflightNotice {
  key: MessageKey;
  params?: Record<string, string | number>;
}

export interface CampaignPreflightReport {
  valid: boolean;
  blockingErrors: CampaignPreflightNotice[];
  warnings: CampaignPreflightNotice[];
  isSynthetic: boolean;
  trainRunCount: number;
  holdoutRunCount: number;
  campaignId?: string;
  schemaVersion?: string;
  gasFlowBasis?: string;
}

const REQUIRED_EXPLICIT_CONFIG_KEYS = [
  'diameter',
  'height',
  'thickness',
  'pressure',
  'gas',
  'fraction',
] as const;

function normId(raw: unknown): string {
  return typeof raw === 'string' ? raw.trim().toLowerCase() : '';
}

function collectSpecimenMap(runs: Record<string, unknown>[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const run of runs) {
    if (!Array.isArray(run.specimenIds)) continue;
    for (const rawId of run.specimenIds) {
      if (typeof rawId !== 'string') continue;
      const trimmed = rawId.trim();
      const key = trimmed.toLowerCase();
      if (key && !map.has(key)) map.set(key, trimmed);
    }
  }
  return map;
}

function collectBatchMap(runs: Record<string, unknown>[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const run of runs) {
    if (typeof run.batchId !== 'string') continue;
    const trimmed = run.batchId.trim();
    const key = trimmed.toLowerCase();
    if (key && !map.has(key)) map.set(key, trimmed);
  }
  return map;
}

export function auditCampaignDraft(payload: unknown): CampaignPreflightReport {
  const blockingErrors: CampaignPreflightNotice[] = [];
  const warnings: CampaignPreflightNotice[] = [];

  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return {
      valid: false,
      blockingErrors: [{ key: 'campaign.errSchema' }],
      warnings: [],
      isSynthetic: false,
      trainRunCount: 0,
      holdoutRunCount: 0,
    };
  }

  const obj = payload as Record<string, unknown>;
  const hasPrimaryRun = typeof obj.runId === 'string'
    && obj.runId.trim().length > 0
    && Boolean(obj.config) && typeof obj.config === 'object' && !Array.isArray(obj.config)
    && Array.isArray(obj.points) && obj.points.length > 0;

  if (!hasPrimaryRun) {
    blockingErrors.push({ key: 'campaign.errSchema' });
  }

  const extraTrain = Array.isArray(obj.trainingRuns)
    ? obj.trainingRuns.filter((r): r is Record<string, unknown> => Boolean(r) && typeof r === 'object')
    : [];
  const holdoutRuns = Array.isArray(obj.holdoutRuns)
    ? obj.holdoutRuns.filter((r): r is Record<string, unknown> => Boolean(r) && typeof r === 'object')
    : [];
  const trainRuns = hasPrimaryRun ? [obj, ...extraTrain] : extraTrain;
  const allRuns = [...trainRuns, ...holdoutRuns];

  const isSynthetic = Boolean(obj.isSynthetic);
  const provenance = obj.provenance && typeof obj.provenance === 'object' && !Array.isArray(obj.provenance)
    ? (obj.provenance as Record<string, unknown>)
    : null;
  const gasFlowBasis = typeof provenance?.gasFlowBasis === 'string' ? provenance.gasFlowBasis.trim() : '';

  if (holdoutRuns.length === 0) {
    warnings.push({ key: 'campaign.preflight.noHoldout' });
  }

  // Case- and whitespace-insensitive runId uniqueness across primary + training + holdout
  const seenRunIds = new Map<string, string>();
  const dupRunIds = new Set<string>();
  for (const run of allRuns) {
    const rawId = typeof run.runId === 'string' ? run.runId.trim() : '';
    const key = normId(rawId);
    if (!key) continue;
    if (seenRunIds.has(key)) {
      dupRunIds.add(rawId);
    } else {
      seenRunIds.set(key, rawId);
    }
  }
  if (dupRunIds.size > 0) {
    blockingErrors.push({
      key: 'campaign.preflight.dupRunId',
      params: { ids: [...dupRunIds].join(', ') },
    });
  }

  // Cross-split specimenIds overlap detection
  const trainSpecimens = collectSpecimenMap(trainRuns);
  const holdoutSpecimens = collectSpecimenMap(holdoutRuns);
  const leakedSpecimens: string[] = [];
  for (const [key, display] of holdoutSpecimens) {
    if (trainSpecimens.has(key)) leakedSpecimens.push(display);
  }
  if (leakedSpecimens.length > 0) {
    blockingErrors.push({
      key: 'campaign.preflight.specimenLeakage',
      params: { ids: leakedSpecimens.join(', ') },
    });
  }

  // Cross-split batchId overlap detection
  const trainBatches = collectBatchMap(trainRuns);
  const holdoutBatches = collectBatchMap(holdoutRuns);
  const leakedBatches: string[] = [];
  for (const [key, display] of holdoutBatches) {
    if (trainBatches.has(key)) leakedBatches.push(display);
  }
  if (leakedBatches.length > 0) {
    blockingErrors.push({
      key: 'campaign.preflight.batchLeakage',
      params: { ids: leakedBatches.join(', ') },
    });
  }

  // Provenance & STP gasFlowBasis warnings
  if (!provenance || !gasFlowBasis) {
    warnings.push({ key: 'campaign.preflight.missingProvenance' });
  } else if (!/stp|273\.15|101\.325/i.test(gasFlowBasis)) {
    warnings.push({
      key: 'campaign.preflight.nonStpBasis',
      params: { basis: gasFlowBasis },
    });
  }

  // Missing explicit geometry / process keys warning
  const missingKeys = new Set<string>();
  for (const run of allRuns) {
    const cfg = run.config && typeof run.config === 'object' && !Array.isArray(run.config)
      ? (run.config as Record<string, unknown>)
      : null;
    if (!cfg) continue;
    for (const k of REQUIRED_EXPLICIT_CONFIG_KEYS) {
      if (cfg[k] == null) missingKeys.add(k);
    }
    if (cfg.flow == null && cfg.inletVelocityMs == null) {
      missingKeys.add('flow/inletVelocityMs');
    }
  }
  if (missingKeys.size > 0) {
    warnings.push({
      key: 'campaign.preflight.missingConfigKeys',
      params: { keys: [...missingKeys].join(', ') },
    });
  }

  return {
    valid: blockingErrors.length === 0,
    blockingErrors,
    warnings,
    isSynthetic,
    trainRunCount: trainRuns.length,
    holdoutRunCount: holdoutRuns.length,
    campaignId: typeof obj.campaignId === 'string' ? obj.campaignId : undefined,
    schemaVersion: typeof obj.schemaVersion === 'string' ? obj.schemaVersion : undefined,
    gasFlowBasis: gasFlowBasis || undefined,
  };
}

export function renderCampaignPreflightHtml(report: CampaignPreflightReport | null | undefined): string {
  if (!report) return '';
  const syntheticHtml = report.isSynthetic
    ? `<p class="blind-governance-banner">${escapeHtml(t('campaign.preflight.syntheticBanner'))}</p>`
    : '';
  const errorsHtml = report.blockingErrors.length
    ? `<ul class="form-error">${report.blockingErrors.map(e => `<li>${escapeHtml(t(e.key, e.params))}</li>`).join('')}</ul>
       <p class="form-error">${escapeHtml(t('campaign.preflight.blocked'))}</p>`
    : '';
  const warningsHtml = report.warnings.length
    ? `<ul class="audit-warn">${report.warnings.map(w => `<li>${escapeHtml(t(w.key, w.params))}</li>`).join('')}</ul>`
    : '';
  const okHtml = report.valid && report.warnings.length === 0
    ? `<p class="field-hint">${escapeHtml(t('campaign.preflight.ready'))}</p>`
    : '';

  return `<div class="campaign-preflight">
    <strong>${escapeHtml(t('campaign.preflight.title'))}</strong>
    ${syntheticHtml}
    <p class="field-hint">${escapeHtml(t('campaign.preflight.counts', {
      train: report.trainRunCount,
      holdout: report.holdoutRunCount,
    }))}</p>
    ${errorsHtml}
    ${warningsHtml}
    ${okHtml}
  </div>`;
}

function renderRunScores(label: string, runs: CampaignRunScore[]): string {
  return `<h4>${escapeHtml(t('campaign.groupHeading', { label, count: runs.length }))}</h4>${runs.map(run => {
    const speciesFailed = run.speciesOk === false
      || run.speciesConverged === false
      || (typeof run.speciesFailedSteps === 'number' && run.speciesFailedSteps > 0);
    const speciesHtml = speciesFailed
      ? `<span class="form-error">${escapeHtml(t('campaign.speciesFailed', { steps: run.speciesFailedSteps ?? 1 }))}</span>`
      : (run.speciesOk === true || run.speciesConverged === true)
        ? `<span>${escapeHtml(t('campaign.speciesOk'))}</span>`
        : '';
    const carbonHtml = run.carbonImbalancePct != null
      ? `<span${run.carbonOk === false ? ' class="form-error"' : ''}>${escapeHtml(t('campaign.carbonImbal', { pct: run.carbonImbalancePct.toFixed(2) }))}</span>`
      : '';
    return `<div class="campaign-run"><strong>${escapeHtml(run.runId)}</strong>
      <span>${escapeHtml(t('campaign.gainErr', { pct: run.meanAbsGainErrorPct.toFixed(2) }))}</span>
      ${run.layerDensityRMSE == null ? '' : `<span>${escapeHtml(t('campaign.layerRmse', { val: run.layerDensityRMSE.toFixed(4) }))}</span>`}
      ${run.flowBalancePassed ? '' : `<span class="form-error">${escapeHtml(t('campaign.flowUnconfirmed'))}</span>`}
      ${speciesHtml}
      ${carbonHtml}
    </div>`;
  }).join('')}`;
}

export function renderCampaignFitSummary(fit: CampaignFit): string {
  const audit = fit.intakeAudit ?? null;
  const auditErrors = audit?.errors ?? [];
  const auditWarnings = audit?.warnings ?? [];
  const auditHtml = audit
    ? `<div class="campaign-audit-box">
        <strong>${escapeHtml(t('campaign.audit.title'))}</strong>
        <p class="field-hint">${escapeHtml(audit.strictReady ? t('campaign.audit.strictReady') : t('campaign.audit.notStrictReady'))}${audit.isSynthetic ? ` · ${escapeHtml(t('campaign.audit.syntheticTag'))}` : ''}</p>
        ${auditErrors.length ? `<ul class="form-error">${auditErrors.map(e => `<li>${escapeHtml(e)}</li>`).join('')}</ul>` : ''}
        ${auditWarnings.length ? `<ul class="audit-warn">${auditWarnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}</ul>` : ''}
      </div>`
    : '';

  const paramEntries = Object.entries(fit.parameters);
  const paramRows = paramEntries.map(([k, v]) => {
    const ci = fit.ci95?.[k];
    const ciText = Array.isArray(ci) && ci.length === 2 && Number.isFinite(ci[0]) && Number.isFinite(ci[1])
      ? `[${ci[0].toPrecision(4)}, ${ci[1].toPrecision(4)}]`
      : t('campaign.ciUnavailable');
    return `<tr><th scope="row">${escapeHtml(k)}</th><td>${v.toPrecision(5)}</td><td>${escapeHtml(ciText)}</td></tr>`;
  }).join('');

  return `<p>${escapeHtml(fit.converged ? t('campaign.converged') : t('campaign.notConverged'))} · ${escapeHtml(fit.identifiable ? t('campaign.identifiable') : t('campaign.unidentifiable'))}</p>
    ${auditHtml}
    ${renderRunScores(t('campaign.holdout'), fit.holdout)}
    ${renderRunScores(t('campaign.training'), fit.training)}
    <details open>
      <summary>${escapeHtml(t('campaign.fittedParams'))}</summary>
      <div class="table-wrap"><table class="campaign-ci-table">
        <thead><tr><th>${escapeHtml(t('campaign.colParam'))}</th><th>${escapeHtml(t('campaign.colEstimate'))}</th><th>${escapeHtml(t('campaign.colCi95'))}</th></tr></thead>
        <tbody>${paramRows}</tbody>
      </table></div>
    </details>`;
}

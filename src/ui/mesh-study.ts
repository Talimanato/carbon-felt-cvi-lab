import type { GridResolution } from '../model.ts';
import { escapeHtml } from './dom.ts';
import { getLocale, t } from '../i18n.ts';

export interface MeshStudy {
  grids: Array<{
    resolution: GridResolution;
    shape: number[];
    cellCount: number;
    flowBalancePassed: boolean;
    meanDensity: number;
    uniformity: number;
    crustingRatio: number;
  }>;
  metrics: Record<string, {
    status: 'estimated' | 'oscillatory' | 'undetermined' | 'flow-balance-failed' | 'species-convergence-failed';
    relativePct?: number | null;
    interval?: [number, number];
    order?: number;
  }>;
}

const metrics = [
  ['meanDensity', 'mesh.meanDensity', 4],
  ['uniformity', 'mesh.uniformity', 2],
  ['crustingRatio', 'mesh.crustingRatio', 3],
] as const;

export function meshStudyTable(study: MeshStudy): string {
  const statusLabel: Record<string, string> = {
    oscillatory: t('mesh.status.oscillatory'),
    undetermined: t('mesh.status.undetermined'),
    'flow-balance-failed': t('mesh.status.flow-balance-failed'),
    'species-convergence-failed': t('mesh.status.species-convergence-failed'),
  };
  const locale = getLocale();
  const hasSpeciesFailure = metrics.some(([key]) => study.metrics[key]?.status === 'species-convergence-failed');
  return `${hasSpeciesFailure ? `<p class="audit-warn">${escapeHtml(t('mesh.speciesFailBanner'))}</p>` : ''}
    <div class="table-wrap" tabindex="0" role="region" aria-label="${escapeHtml(t('mesh.tableAria'))}"><table class="mesh-study-table">
    <thead><tr><th>${escapeHtml(t('mesh.colMetric'))}</th>${study.grids.map(grid => `<th>${grid.resolution}<br>${grid.shape.join(' × ')}</th>`).join('')}<th>${escapeHtml(t('mesh.colGci'))}</th></tr></thead>
    <tbody><tr><th scope="row">${escapeHtml(t('mesh.cellCount'))}</th>${study.grids.map(grid => `<td>${grid.cellCount.toLocaleString(locale)}</td>`).join('')}<td>—</td></tr>
    ${metrics.map(([key, labelKey, digits]) => {
      const estimate = study.metrics[key];
      const isFailure = estimate.status === 'species-convergence-failed' || estimate.status === 'flow-balance-failed';
      const cell = estimate.status === 'estimated'
        ? `${estimate.relativePct?.toPrecision(3) ?? '—'}%<br>[${estimate.interval!.map(v => v.toFixed(digits)).join(', ')}]`
        : escapeHtml(statusLabel[estimate.status] ?? estimate.status);
      return `<tr><th scope="row">${escapeHtml(t(labelKey))}</th>${study.grids.map(grid => `<td>${grid[key].toFixed(digits)}</td>`).join('')}
        <td${isFailure ? ' class="audit-warn"' : ''}>${cell}</td></tr>`;
    }).join('')}</tbody></table></div>`;
}

import type { GridResolution } from "../model.ts";
import { escapeHtml } from "./dom.ts";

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
  ['meanDensity', '平均密度 (g/cm³)', 4],
  ['uniformity', '均匀性 (%)', 2],
  ['crustingRatio', '结壳比 (×)', 3],
] as const;

export function meshStudyTable(study: MeshStudy): string {
  const statusLabel: Record<string, string> = {
    oscillatory: '振荡，无法估计',
    undetermined: '无法估计',
    'flow-balance-failed': '流量平衡未达标',
    'species-convergence-failed': '组分未收敛，无法估计',
  };
  const hasSpeciesFailure = metrics.some(([key]) => study.metrics[key]?.status === 'species-convergence-failed');
  return `${hasSpeciesFailure ? '<p class="audit-warn">存在网格档位组分未收敛，Richardson GCI 不可用。</p>' : ''}
    <div class="table-wrap" tabindex="0" role="region" aria-label="网格研究数据"><table class="mesh-study-table">
    <thead><tr><th>终态指标</th>${study.grids.map(grid => `<th>${grid.resolution}<br>${grid.shape.join(' × ')}</th>`).join('')}<th>细网格 GCI</th></tr></thead>
    <tbody><tr><th scope="row">计算单元数</th>${study.grids.map(grid => `<td>${grid.cellCount.toLocaleString()}</td>`).join('')}<td>—</td></tr>
    ${metrics.map(([key, label, digits]) => {
      const estimate = study.metrics[key];
      const isFailure = estimate.status === 'species-convergence-failed' || estimate.status === 'flow-balance-failed';
      const cell = estimate.status === 'estimated'
        ? `${estimate.relativePct?.toPrecision(3) ?? '—'}%<br>[${estimate.interval!.map(v => v.toFixed(digits)).join(', ')}]`
        : (statusLabel[estimate.status] ?? escapeHtml(estimate.status));
      return `<tr><th scope="row">${label}</th>${study.grids.map(grid => `<td>${grid[key].toFixed(digits)}</td>`).join('')}
        <td${isFailure ? ' class="audit-warn"' : ''}>${cell}</td></tr>`;
    }).join('')}</tbody></table></div>`;
}

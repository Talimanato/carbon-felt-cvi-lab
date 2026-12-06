import type { GridResolution } from "../model.ts";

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
    status: 'estimated' | 'oscillatory' | 'undetermined' | 'flow-balance-failed';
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
  const statusLabel = {
    oscillatory: '振荡，无法估计',
    undetermined: '无法估计',
    'flow-balance-failed': '流量平衡未达标',
  };
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="网格研究数据"><table class="mesh-study-table">
    <thead><tr><th>终态指标</th>${study.grids.map(grid => `<th>${grid.resolution}<br>${grid.shape.join(' × ')}</th>`).join('')}<th>细网格 GCI</th></tr></thead>
    <tbody><tr><th scope="row">计算单元数</th>${study.grids.map(grid => `<td>${grid.cellCount.toLocaleString()}</td>`).join('')}<td>—</td></tr>
    ${metrics.map(([key, label, digits]) => {
      const estimate = study.metrics[key];
      return `<tr><th scope="row">${label}</th>${study.grids.map(grid => `<td>${grid[key].toFixed(digits)}</td>`).join('')}
        <td>${estimate.status === 'estimated'
          ? `${estimate.relativePct?.toPrecision(3) ?? '—'}%<br>[${estimate.interval!.map(v => v.toFixed(digits)).join(', ')}]`
          : statusLabel[estimate.status]}</td></tr>`;
    }).join('')}</tbody></table></div>`;
}

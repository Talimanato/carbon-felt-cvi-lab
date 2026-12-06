import type { ArrangementObject } from '../arrangement';
import type { Simulation } from '../model';
import { escapeHtml } from './dom';

declare const __CVI_BUILD_COMMIT__: string;

const key = 'cvi-run-history-v1';
type Run = {
  finished: string;
  provenance: NonNullable<Simulation['provenance']>;
  engine: string;
  density: number;
};

function loadHistory(): Run[] {
  try {
    const rows = JSON.parse(localStorage.getItem(key) ?? '[]');
    return Array.isArray(rows) ? rows.filter(row => typeof row?.provenance?.parameterHash === 'string') : [];
  } catch { return []; }
}

export async function recordRun(sim: Simulation, arrangement: ArrangementObject[]): Promise<void> {
  const finished = new Date().toISOString();
  if (!sim.provenance && crypto.subtle) {
    const canonical = JSON.stringify({ config: sim.config, arrangement }, (_, value) =>
      value && value.constructor === Object
        ? Object.fromEntries(Object.keys(value).sort().map(name => [name, value[name]]))
        : value,
    );
    const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical));
    sim.provenance = {
      parameterHash: Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join(''),
      hashFormat: 'sha256/browser-canonical-json',
      solverVersion: sim.engine === 'worker-reduced' ? 'worker-0.1.0' : 'unknown',
      gitCommit: sim.engine === 'worker-reduced' ? __CVI_BUILD_COMMIT__ : null,
      gridResolution: sim.config.gridResolution,
      kineticScaleSource: sim.config.kineticScaleSource,
      kineticScaleModelVersion: sim.config.kineticScaleModelVersion,
    };
  }
  if (!sim.provenance || !sim.frames.length) return;
  const record: Run = { finished, provenance: sim.provenance, engine: sim.engine ?? 'unknown', density: sim.frames.at(-1)!.mean };
  try { localStorage.setItem(key, JSON.stringify([record, ...loadHistory()].slice(0, 30))); }
  catch { /* Solver results are still available when storage is disabled or full. */ }
}

export function runHistory(): string {
  const rows = loadHistory();
  if (!rows.length) return '<p class="field-hint">完成仿真后，本浏览器会保存最近的运行记录。</p>';
  return `<p class="field-hint">最近 30 次运行的摘要保存在当前浏览器。</p>
    <div class="table-wrap" tabindex="0" aria-label="运行历史"><table>
    <thead><tr><th>完成时间</th><th>求解器</th><th>网格</th><th>终态密度</th><th>系数来源</th><th>提交 / 参数哈希</th></tr></thead>
    <tbody>${rows.map(row => `<tr><th scope="row">${escapeHtml(new Date(row.finished).toLocaleString())}</th>
      <td>${escapeHtml(row.engine)}<br>${escapeHtml(row.provenance.solverVersion)}</td>
      <td>${escapeHtml(row.provenance.gridResolution)}</td><td>${Number(row.density).toFixed(4)}</td><td>${escapeHtml(row.provenance.kineticScaleSource)}</td>
      <td>${escapeHtml(row.provenance.gitCommit?.slice(0, 12) || '—')}<br><span title="${escapeHtml(row.provenance.parameterHash)}">${escapeHtml(row.provenance.parameterHash.slice(0, 12))}</span></td></tr>`).join('')}
    </tbody></table></div>`;
}

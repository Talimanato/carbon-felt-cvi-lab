import template from '../../examples/furnace-campaign.synthetic.json?raw';
import { requestStudy } from '../simulation-client';
import { downloadJson, escapeHtml } from './dom';

type Run = {
  runId: string;
  meanAbsGainErrorPct: number;
  layerDensityRMSE?: number;
  flowBalancePassed: boolean | null;
};
type Fit = {
  training: Run[];
  holdout: Run[];
  identifiable: boolean;
  converged: boolean;
  parameters: Record<string, number>;
};

function scores(label: string, runs: Run[]): string {
  return `<h4>${label} · ${runs.length} 炉</h4>${runs.map(run => `
    <div class="campaign-run"><strong>${escapeHtml(run.runId)}</strong>
      <span>增密误差 ${run.meanAbsGainErrorPct.toFixed(2)}%</span>
      ${run.layerDensityRMSE == null ? '' : `<span>分层 RMSE ${run.layerDensityRMSE.toFixed(4)} g/cm³</span>`}
      ${run.flowBalancePassed ? '' : '<span class="form-error">流量平衡未确认</span>'}
    </div>`).join('')}`;
}

/** File contents stay in memory until explicit submission to this workspace's backend. */
export class FurnaceCampaign {
  private file?: File;
  private active?: AbortController;
  private result?: Fit;
  private message = '';

  render(host: HTMLElement): void {
    const fit = this.result;
    host.innerHTML = `<details class="campaign" ${this.file ? 'open' : ''}>
      <summary>多炉次标定与独立盲测</summary>
      <p>使用文件中的工况，不覆盖当前装料。仅训练炉次参与反演。模板为合成数据，不代表实炉精度。</p>
      <a download="furnace-campaign.synthetic.json" href="data:application/json;charset=utf-8,${encodeURIComponent(template)}">下载 JSON 模板</a>
      <input hidden type="file" accept=".json,application/json">
      <button type="button" class="text-button" data-choose ${this.active ? 'disabled' : ''}>${this.file ? '更换炉次文件' : '选择炉次文件'}</button>
      ${this.file ? `<p>已载入：${escapeHtml(this.file.name)}</p>` : ''}
      <button class="button" data-submit type="button" ${this.file ? '' : 'disabled'}>${this.active ? '中止标定' : '提交到后端并标定'}</button>
      <p role="status">${escapeHtml(this.message)}</p>
      ${fit ? `<p>${fit.converged ? '迭代收敛' : '迭代未收敛'} · ${fit.identifiable ? '局部可辨识' : '参数辨识不足'}</p>
        ${scores('盲测', fit.holdout)}${scores('训练', fit.training)}
        <details><summary>拟合参数</summary>${Object.entries(fit.parameters).map(([k, v]) =>
          `<p>${escapeHtml(k)}：${v.toPrecision(5)}</p>`).join('')}</details>
        <button class="text-button" type="button" data-export>下载完整标定结果 JSON</button>` : ''}
    </details>`;
    const input = host.querySelector('input')!;
    host.querySelector<HTMLButtonElement>('[data-choose]')!.onclick = () => input.click();
    input.onchange = () => {
      const file = input.files?.[0];
      if (!file) return;
      this.file = file;
      this.result = undefined;
      this.message = '';
      this.render(host);
      host.querySelector<HTMLButtonElement>('[data-submit]')?.focus();
    };
    host.querySelector<HTMLButtonElement>('[data-submit]')!.onclick = () => {
      if (this.active) this.active.abort();
      else if (this.file) void this.submit(host, this.file);
    };
    host.querySelector('[data-export]')?.addEventListener('click', () => {
      downloadJson('cvi-furnace-fit.json', fit);
    });
  }

  private async submit(host: HTMLElement, file: File) {
    const controller = new AbortController();
    this.active = controller;
    this.result = undefined;
    this.message = '正在联合反演，请等待各炉次正向求解完成。';
    this.render(host);
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error('请使用 4 MB 以内的炉次 JSON。');
      const payload = JSON.parse(await file.text());
      if (!payload?.runId || !payload.config || !Array.isArray(payload.points) || !payload.holdoutRuns?.length) {
        throw new Error('请按模板提供主炉次、观测点和至少一个独立盲测炉次。');
      }
      this.result = await requestStudy<Fit>('/api/calibrate/multi', payload, controller.signal);
      this.message = '以下为平均绝对增益相对误差。收敛不等于盲测达标。';
    } catch (error) {
      this.message = controller.signal.aborted ? '标定已中止。'
        : error instanceof SyntaxError ? '文件不是有效的 JSON。' : String((error as Error).message);
    } finally {
      this.active = undefined;
      if (host.isConnected) this.render(host);
      else {
        const live = document.querySelector<HTMLElement>('#furnace-campaign');
        if (live) this.render(live);
      }
    }
  }
}

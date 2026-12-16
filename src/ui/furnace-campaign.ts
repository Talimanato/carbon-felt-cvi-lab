import template from '../../examples/furnace-campaign.synthetic.json?raw';
import { requestStudy } from '../simulation-client';
import { downloadJson, escapeHtml } from './dom';
import { t, type MessageKey } from '../i18n.ts';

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
  return `<h4>${escapeHtml(t('campaign.groupHeading', { label, count: runs.length }))}</h4>${runs.map(run => `
    <div class="campaign-run"><strong>${escapeHtml(run.runId)}</strong>
      <span>${escapeHtml(t('campaign.gainErr', { pct: run.meanAbsGainErrorPct.toFixed(2) }))}</span>
      ${run.layerDensityRMSE == null ? '' : `<span>${escapeHtml(t('campaign.layerRmse', { val: run.layerDensityRMSE.toFixed(4) }))}</span>`}
      ${run.flowBalancePassed ? '' : `<span class="form-error">${escapeHtml(t('campaign.flowUnconfirmed'))}</span>`}
    </div>`).join('')}`;
}

/** File contents stay in memory until explicit submission to this workspace's backend. */
export class FurnaceCampaign {
  private file?: File;
  private active?: AbortController;
  private result?: Fit;
  private messageKey?: MessageKey;
  private rawMessage = '';

  private currentMessage(): string {
    return this.messageKey ? t(this.messageKey) : this.rawMessage;
  }

  render(host: HTMLElement): void {
    const fit = this.result;
    const wasOpen = Boolean(this.file) || Boolean(host.querySelector<HTMLDetailsElement>('.campaign')?.open);
    host.innerHTML = `<details class="campaign" ${wasOpen ? 'open' : ''}>
      <summary>${escapeHtml(t('campaign.summary'))}</summary>
      <p>${escapeHtml(t('campaign.desc'))}</p>
      <a download="furnace-campaign.synthetic.json" href="data:application/json;charset=utf-8,${encodeURIComponent(template)}">${escapeHtml(t('campaign.downloadTemplate'))}</a>
      <input hidden type="file" accept=".json,application/json">
      <button type="button" class="text-button" data-choose ${this.active ? 'disabled' : ''}>${escapeHtml(this.file ? t('campaign.changeFile') : t('campaign.chooseFile'))}</button>
      ${this.file ? `<p>${escapeHtml(t('campaign.loaded', { name: this.file.name }))}</p>` : ''}
      <button class="button" data-submit type="button" ${this.file ? '' : 'disabled'}>${escapeHtml(this.active ? t('campaign.abort') : t('campaign.submit'))}</button>
      <p role="status">${escapeHtml(this.currentMessage())}</p>
      ${fit ? `<p>${escapeHtml(fit.converged ? t('campaign.converged') : t('campaign.notConverged'))} · ${escapeHtml(fit.identifiable ? t('campaign.identifiable') : t('campaign.unidentifiable'))}</p>
        ${scores(t('campaign.holdout'), fit.holdout)}${scores(t('campaign.training'), fit.training)}
        <details><summary>${escapeHtml(t('campaign.fittedParams'))}</summary>${Object.entries(fit.parameters).map(([k, v]) =>
          `<p>${escapeHtml(k)}: ${v.toPrecision(5)}</p>`).join('')}</details>
        <button class="text-button" type="button" data-export>${escapeHtml(t('campaign.exportJson'))}</button>` : ''}
    </details>`;
    const input = host.querySelector('input')!;
    host.querySelector<HTMLButtonElement>('[data-choose]')!.onclick = () => input.click();
    input.onchange = () => {
      const file = input.files?.[0];
      if (!file) return;
      this.file = file;
      this.result = undefined;
      this.messageKey = undefined;
      this.rawMessage = '';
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
    this.messageKey = 'campaign.running';
    this.rawMessage = '';
    this.render(host);
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error(t('campaign.errSize'));
      const payload = JSON.parse(await file.text());
      if (!payload?.runId || !payload.config || !Array.isArray(payload.points) || !payload.holdoutRuns?.length) {
        throw new Error(t('campaign.errSchema'));
      }
      this.result = await requestStudy<Fit>('/api/calibrate/multi', payload, controller.signal);
      this.messageKey = 'campaign.doneMsg';
      this.rawMessage = '';
    } catch (error) {
      if (controller.signal.aborted) {
        this.messageKey = 'campaign.abortedMsg';
        this.rawMessage = '';
      } else if (error instanceof SyntaxError) {
        this.messageKey = 'campaign.errJson';
        this.rawMessage = '';
      } else {
        this.messageKey = undefined;
        this.rawMessage = String((error as Error).message);
      }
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

import template from '../../examples/furnace-campaign.synthetic.json?raw';
import { requestStudy } from '../simulation-client';
import { downloadJson, escapeHtml } from './dom';
import { t, type MessageKey } from '../i18n.ts';
import {
  auditCampaignDraft,
  renderCampaignFitSummary,
  renderCampaignPreflightHtml,
  type CampaignFit,
  type CampaignPreflightReport,
} from './campaign-audit.ts';

export { auditCampaignDraft, renderCampaignFitSummary, renderCampaignPreflightHtml };
export type { CampaignFit, CampaignPreflightReport };

/** File contents stay in memory until explicit submission to this workspace's backend. */
export class FurnaceCampaign {
  private file?: File;
  private parsedPayload?: unknown;
  private preflight?: CampaignPreflightReport;
  private active?: AbortController;
  private result?: CampaignFit;
  private messageKey?: MessageKey;
  private rawMessage = '';

  private currentMessage(): string {
    return this.messageKey ? t(this.messageKey) : this.rawMessage;
  }

  render(host: HTMLElement): void {
    const fit = this.result;
    const wasOpen = Boolean(this.file) || Boolean(host.querySelector<HTMLDetailsElement>('.campaign')?.open);
    const submitDisabled = !this.active && (!this.file || (this.preflight != null && !this.preflight.valid));
    host.innerHTML = `<details class="campaign" ${wasOpen ? 'open' : ''}>
      <summary>${escapeHtml(t('campaign.summary'))}</summary>
      <p>${escapeHtml(t('campaign.desc'))}</p>
      <a download="furnace-campaign.synthetic.json" href="data:application/json;charset=utf-8,${encodeURIComponent(template)}">${escapeHtml(t('campaign.downloadTemplate'))}</a>
      <input hidden type="file" accept=".json,application/json">
      <button type="button" class="text-button" data-choose ${this.active ? 'disabled' : ''}>${escapeHtml(this.file ? t('campaign.changeFile') : t('campaign.chooseFile'))}</button>
      ${this.file ? `<p>${escapeHtml(t('campaign.loaded', { name: this.file.name }))}</p>` : ''}
      ${renderCampaignPreflightHtml(this.preflight)}
      <button class="button" data-submit type="button" ${submitDisabled ? 'disabled' : ''}>${escapeHtml(this.active ? t('campaign.abort') : t('campaign.submit'))}</button>
      <p role="status">${escapeHtml(this.currentMessage())}</p>
      ${fit ? `${renderCampaignFitSummary(fit)}
        <button class="text-button" type="button" data-export>${escapeHtml(t('campaign.exportJson'))}</button>` : ''}
    </details>`;
    const input = host.querySelector('input')!;
    host.querySelector<HTMLButtonElement>('[data-choose]')!.onclick = () => input.click();
    input.onchange = () => {
      const file = input.files?.[0];
      if (!file) return;
      void this.inspectSelectedFile(host, file);
    };
    host.querySelector<HTMLButtonElement>('[data-submit]')!.onclick = () => {
      if (this.active) this.active.abort();
      else if (this.file) void this.submit(host, this.file);
    };
    host.querySelector('[data-export]')?.addEventListener('click', () => {
      downloadJson('cvi-furnace-fit.json', fit);
    });
  }

  private async inspectSelectedFile(host: HTMLElement, file: File): Promise<void> {
    this.file = file;
    this.parsedPayload = undefined;
    this.preflight = undefined;
    this.result = undefined;
    this.messageKey = undefined;
    this.rawMessage = '';
    try {
      if (file.size > 4 * 1024 * 1024) {
        this.messageKey = 'campaign.errSize';
        this.preflight = {
          valid: false,
          blockingErrors: [{ key: 'campaign.errSize' }],
          warnings: [],
          isSynthetic: false,
          trainRunCount: 0,
          holdoutRunCount: 0,
        };
      } else {
        const parsed = JSON.parse(await file.text());
        this.parsedPayload = parsed;
        this.preflight = auditCampaignDraft(parsed);
      }
    } catch (error) {
      if (error instanceof SyntaxError) {
        this.messageKey = 'campaign.errJson';
        this.preflight = {
          valid: false,
          blockingErrors: [{ key: 'campaign.errJson' }],
          warnings: [],
          isSynthetic: false,
          trainRunCount: 0,
          holdoutRunCount: 0,
        };
      } else {
        this.rawMessage = String((error as Error).message);
      }
    }
    this.renderLive(host);
    const submitBtn = document.querySelector<HTMLButtonElement>('#furnace-campaign [data-submit]');
    if (submitBtn && !submitBtn.disabled) submitBtn.focus();
  }

  private renderLive(host: HTMLElement): void {
    if (host.isConnected) this.render(host);
    else {
      const live = document.querySelector<HTMLElement>('#furnace-campaign');
      if (live) this.render(live);
    }
  }

  private async submit(host: HTMLElement, file: File) {
    const controller = new AbortController();
    this.active = controller;
    this.result = undefined;
    this.messageKey = 'campaign.running';
    this.rawMessage = '';
    this.renderLive(host);
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error(t('campaign.errSize'));
      const payload = this.parsedPayload ?? JSON.parse(await file.text());
      const audit = auditCampaignDraft(payload);
      this.preflight = audit;
      if (!audit.valid) {
        const firstErr = audit.blockingErrors[0];
        throw new Error(firstErr ? t(firstErr.key, firstErr.params) : t('campaign.errSchema'));
      }
      this.result = await requestStudy<CampaignFit>('/api/calibrate/multi', payload as object, controller.signal);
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
      this.renderLive(host);
    }
  }
}

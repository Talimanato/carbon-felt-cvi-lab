import { pressureBoundsForKinetics, temperatureBoundsForKinetics, type Config, type ProcessSegment } from '../model';
import { t } from '../i18n.ts';
import { escapeHtml } from './dom';

function segmentFieldsFor(config: Config) {
  const [minTemp, maxTemp] = temperatureBoundsForKinetics(config.kineticsModel);
  const [minPress, maxPress] = pressureBoundsForKinetics(config.kineticsModel);
  return [
    ['hours', 'schedule.hours', 0.01, 500],
    ['temperature', 'schedule.temperature', minTemp, maxTemp],
    ['pressure', 'schedule.pressure', minPress, maxPress],
    ['flow', 'schedule.flow', 0.1, 100],
  ] as const;
}

export function readSchedule(host: HTMLElement): ProcessSegment[] {
  return Array.from(host.querySelectorAll<HTMLFieldSetElement>('fieldset'), row => {
    const entries: Record<string, unknown> = {};
    for (const el of row.querySelectorAll<HTMLInputElement | HTMLSelectElement>('[data-segment-key]')) {
      const key = el.dataset.segmentKey!;
      if (el instanceof HTMLInputElement && el.type === 'checkbox') {
        entries[key] = el.checked;
      } else if (el instanceof HTMLSelectElement) {
        entries[key] = el.value === '' ? null : el.value;
      } else if (el.value === '') {
        entries[key] = null;
      } else {
        entries[key] = el.valueAsNumber;
      }
    }
    return {
      flip: false,
      stripDepthMm: 0,
      mode: 'continuous',
      pulseCycles: 0,
      pulseLowPressureKpa: 0.5,
      pulseHoldSeconds: 15,
      gasFraction: null,
      carrier: null,
      targetMeanDensity: null,
      regeometryStrip: false,
      ...entries,
    } as unknown as ProcessSegment;
  });
}

export function renderSchedule(host: HTMLElement, config: Config): void {
  const fields = segmentFieldsFor(config);
  host.innerHTML = config.schedule.map((segment, i) => {
    const isPulse = segment.mode === 'pulse';
    return `<fieldset class="process-row">
    <legend>${escapeHtml(t('schedule.segmentTitle', { index: i + 1 }))}</legend>
    <div class="field-grid">${fields.map(([key, labelKey, low, high]) =>
      `<label class="field"><span>${escapeHtml(t(labelKey))}</span><input type="number" step="any" data-segment-key="${key}" min="${low}" max="${high}" value="${segment[key]}" required></label>`).join('')}</div>
    <details class="process-operations" ${isPulse || segment.gasFraction != null || segment.targetMeanDensity != null ? 'open' : ''}>
      <summary>${escapeHtml(t('schedule.pulseSummary'))}</summary>
      <div class="field-grid">
        <label class="field"><span>${escapeHtml(t('schedule.mode'))}</span><select data-segment-key="mode">
          <option value="continuous" ${!isPulse ? 'selected' : ''}>${escapeHtml(t('schedule.modeContinuous'))}</option>
          <option value="pulse" ${isPulse ? 'selected' : ''}>${escapeHtml(t('schedule.modePulse'))}</option>
        </select></label>
        <label class="field"><span>${escapeHtml(t('schedule.pulseCycles'))}</span><input type="number" step="1" data-segment-key="pulseCycles" min="0" max="5000" value="${segment.pulseCycles ?? 0}"></label>
        <label class="field"><span>${escapeHtml(t('schedule.pulseLowPressure'))}</span><input type="number" step="any" data-segment-key="pulseLowPressureKpa" min="0.05" max="50" value="${segment.pulseLowPressureKpa ?? 0.5}"></label>
        <label class="field"><span>${escapeHtml(t('schedule.pulseHold'))}</span><input type="number" step="any" data-segment-key="pulseHoldSeconds" min="1" max="600" value="${segment.pulseHoldSeconds ?? 15}"></label>
        <label class="field"><span>${escapeHtml(t('schedule.gasFraction'))}</span><input type="number" step="any" data-segment-key="gasFraction" min="0" max="100" placeholder="${escapeHtml(t('schedule.gasFractionPlaceholder'))}" value="${segment.gasFraction ?? ''}"></label>
        <label class="field"><span>${escapeHtml(t('schedule.targetDensity'))}</span><input type="number" step="0.01" data-segment-key="targetMeanDensity" min="0.2" max="2.1" placeholder="${escapeHtml(t('schedule.targetDensityPlaceholder'))}" value="${segment.targetMeanDensity ?? ''}"></label>
      </div>
    </details>
    ${i > 0 ? `<details class="process-operations" ${segment.flip || segment.stripDepthMm ? 'open' : ''}>
      <summary>${escapeHtml(t('schedule.cycleOpsSummary'))}</summary>
      <label class="field"><span>${escapeHtml(t('schedule.stripDepth'))}</span><input type="number" step="any" data-segment-key="stripDepthMm" min="0" max="25" value="${segment.stripDepthMm}"></label>
      <div class="study-actions">
        <label><input type="checkbox" data-segment-key="flip" ${segment.flip ? 'checked' : ''}> ${escapeHtml(t('schedule.flipFelt'))}</label>
        <label><input type="checkbox" data-segment-key="regeometryStrip" ${segment.regeometryStrip ? 'checked' : ''}> ${escapeHtml(t('schedule.regeometryStrip'))}</label>
      </div>
    </details>` : ''}
    <div class="study-actions"><label><input type="checkbox" data-segment-key="ramp" ${segment.ramp ? 'checked' : ''}> ${escapeHtml(t('schedule.rampTemp'))}</label>
    <button type="button" class="text-button" data-remove-segment="${i}" aria-label="${escapeHtml(t('schedule.removeAria', { index: i + 1 }))}">${escapeHtml(t('schedule.remove'))}</button></div></fieldset>`;
  }).join('');
}

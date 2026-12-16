import { FIELD_LABELS, fieldFrame, probeField, type Point, type Scalar } from '../field-data.ts';
import type { Simulation } from '../model.ts';
import { getLocale, t } from '../i18n.ts';
import { escapeHtml } from './dom.ts';

export function compareFieldsMarkup(): string {
  const panels = [t('compare.panelA'), t('compare.panelB'), t('compare.panelDiff')];
  return `<details class="compare-fields"><summary>${escapeHtml(t('compare.fieldsSummary'))}</summary>
  <div class="study-actions"><label>${escapeHtml(t('compare.fieldsQty'))} <select data-field>
    ${Object.entries(FIELD_LABELS).map(([key, label]) => `<option value="${key}">${escapeHtml(label)}</option>`).join('')}
  </select></label>
  <label>${escapeHtml(t('compare.fieldsPlane'))} <select data-plane><option value="xy">${escapeHtml(t('viewport.sliceXY'))}</option><option value="zy">${escapeHtml(t('viewport.sliceZY'))}</option><option value="xz">${escapeHtml(t('viewport.sliceXZ'))}</option></select></label></div>
  <p data-scale class="field-hint" role="status"></p>
  <div class="compare-field-panels">
    ${panels.map(label => `<figure><figcaption>${escapeHtml(label)}</figcaption><canvas width="72" height="72" aria-label="${escapeHtml(label)}"></canvas></figure>`).join('')}
  </div></details>`;
}

const size = 72;

function paint(canvas: HTMLCanvasElement, values: number[], min: number, max: number, difference = false): void {
  const context = canvas.getContext('2d');
  if (!context) return;
  const image = context.createImageData(size, size);
  const low = difference ? [29, 107, 223] : [18, 36, 75];
  const middle = difference ? [233, 234, 238] : [33, 159, 143];
  const high = difference ? [223, 65, 37] : [249, 223, 103];
  values.forEach((value, i) => {
    if (!Number.isFinite(value)) return;
    const fraction = (value - min) / (max - min || 1);
    const color = fraction < 0.5 ? low : middle;
    const next = fraction < 0.5 ? middle : high;
    const weight = fraction < 0.5 ? 2 * fraction : 2 * fraction - 1;
    for (let k = 0; k < 3; k++) image.data[4 * i + k] = Math.round(color[k] + weight * (next[k] - color[k]));
    image.data[4 * i + 3] = 255;
  });
  context.putImageData(image, 0, 0);
}

export function updateComparisonFields(host: HTMLElement, a: Simulation, b: Simulation, hour: number): void {
  const canvases = [...host.querySelectorAll('canvas')];
  const legend = host.querySelector<HTMLElement>('[data-scale]')!;
  const field = host.querySelector<HTMLSelectElement>('[data-field]')!.value as Scalar;
  const plane = host.querySelector<HTMLSelectElement>('[data-plane]')!.value;
  const sharedHour = Math.min(a.config.hours, b.config.hours, hour);
  const frameA = fieldFrame(a, sharedHour);
  const frameB = fieldFrame(b, sharedHour);
  if (!frameA || !frameB || !frameA.fields[field] || !frameB.fields[field]) {
    legend.textContent = t('compare.fieldsUnavailable');
    canvases.forEach(canvas => { canvas.hidden = true; });
    return;
  }
  const width = Math.max(a.config.diameter, b.config.diameter);
  const height = Math.max(a.config.height, b.config.height);
  const extent = plane === 'xz' ? width : height;
  const valuesA = [];
  const valuesB = [];
  const differences = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const horizontal = ((x + 0.5) / size - 0.5) * width;
      const vertical = (0.5 - (y + 0.5) / size) * extent;
      const point: Point = plane === 'xy' ? [horizontal, vertical, 0]
        : plane === 'zy' ? [0, vertical, horizontal] : [horizontal, 0, vertical];
      const valueA = probeField(frameA, field, point) ?? NaN;
      const valueB = probeField(frameB, field, point) ?? NaN;
      valuesA.push(valueA);
      valuesB.push(valueB);
      differences.push(valueB - valueA);
    }
  }
  const values = [...valuesA, ...valuesB].filter(Number.isFinite);
  const min = Math.min(...values), max = Math.max(...values);
  const delta = Math.max(1e-10, ...differences.filter(Number.isFinite).map(Math.abs));
  const time = sharedHour.toLocaleString(getLocale(), { maximumFractionDigits: 2 });
  legend.textContent = t('compare.fieldsLegend', {
    time,
    width,
    extent,
    field: FIELD_LABELS[field],
    min: min.toPrecision(3),
    max: max.toPrecision(3),
    delta: delta.toPrecision(3),
  });
  canvases.forEach(canvas => { canvas.hidden = false; });
  paint(canvases[0], valuesA, min, max);
  paint(canvases[1], valuesB, min, max);
  paint(canvases[2], differences, -delta, delta, true);
}

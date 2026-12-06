import type { Config, ProcessSegment } from '../model';

const fields = [
  ['hours', '时长 (h)', 0.01, 500],
  ['temperature', '目标温度 (°C)', 800, 1300],
  ['pressure', '绝对压力 (kPa)', 1, 100],
  ['flow', '标准流量 (SLM)', 0.1, 20],
] as const;

export function readSchedule(host: HTMLElement): ProcessSegment[] {
  return Array.from(host.querySelectorAll<HTMLFieldSetElement>('fieldset'), row => {
    const fields = Object.fromEntries([...row.querySelectorAll('input')].map(input => [
      input.dataset.segmentKey, input.type === 'checkbox' ? input.checked : input.valueAsNumber,
    ]));
    return { flip: false, stripDepthMm: 0, ...fields } as unknown as ProcessSegment;
  });
}

export function renderSchedule(host: HTMLElement, config: Config): void {
  host.innerHTML = config.schedule.map((segment, i) => `<fieldset class="process-row">
    <legend>工艺段 ${i + 1}</legend>
    <div class="field-grid">${fields.map(([key, label, low, high]) =>
      `<label class="field"><span>${label}</span><input type="number" step="any" data-segment-key="${key}" min="${low}" max="${high}" value="${segment[key]}" required></label>`).join('')}</div>
    ${i > 0 ? `<details class="process-operations" ${segment.flip || segment.stripDepthMm ? 'open' : ''}>
      <summary>段前循环操作</summary>
      <p class="field-hint">先去除指定深度内的沉积碳，再翻转对称装填。模型保留碳毡骨架与外形。</p>
      <label class="field"><span>表层去积碳深度 (mm)</span><input type="number" step="any" data-segment-key="stripDepthMm" min="0" max="25" value="${segment.stripDepthMm}"></label>
      <label><input type="checkbox" data-segment-key="flip" ${segment.flip ? 'checked' : ''}> 翻转碳毡</label>
    </details>` : ''}
    <div class="study-actions"><label><input type="checkbox" data-segment-key="ramp" ${segment.ramp ? 'checked' : ''}> 渐变到目标温度</label>
    <button type="button" class="text-button" data-remove-segment="${i}" aria-label="删除工艺段 ${i + 1}">删除</button></div></fieldset>`).join('');
}

import type { Config, ProcessSegment } from '../model';

const fields = [
  ['hours', '时长 (h)', 0.01, 500],
  ['temperature', '目标温度 (°C)', 800, 1300],
  ['pressure', '绝对压力 (kPa)', 1, 100],
  ['flow', '标准流量 (SLM)', 0.1, 100],
] as const;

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
  host.innerHTML = config.schedule.map((segment, i) => {
    const isPulse = segment.mode === 'pulse';
    return `<fieldset class="process-row">
    <legend>工艺段 ${i + 1}</legend>
    <div class="field-grid">${fields.map(([key, label, low, high]) =>
      `<label class="field"><span>${label}</span><input type="number" step="any" data-segment-key="${key}" min="${low}" max="${high}" value="${segment[key]}" required></label>`).join('')}</div>
    <details class="process-operations" ${isPulse || segment.gasFraction != null || segment.targetMeanDensity != null ? 'open' : ''}>
      <summary>脉冲 P-CVI / 变组分 / 目标停机</summary>
      <div class="field-grid">
        <label class="field"><span>工艺模式</span><select data-segment-key="mode">
          <option value="continuous" ${!isPulse ? 'selected' : ''}>连续等压 ICVI</option>
          <option value="pulse" ${isPulse ? 'selected' : ''}>脉冲变压 P-CVI</option>
        </select></label>
        <label class="field"><span>脉冲次数</span><input type="number" step="1" data-segment-key="pulseCycles" min="0" max="5000" value="${segment.pulseCycles ?? 0}"></label>
        <label class="field"><span>抽空低压 (kPa)</span><input type="number" step="any" data-segment-key="pulseLowPressureKpa" min="0.05" max="50" value="${segment.pulseLowPressureKpa ?? 0.5}"></label>
        <label class="field"><span>单次保压 (s)</span><input type="number" step="any" data-segment-key="pulseHoldSeconds" min="1" max="600" value="${segment.pulseHoldSeconds ?? 15}"></label>
        <label class="field"><span>分段碳源 (%)</span><input type="number" step="any" data-segment-key="gasFraction" min="0" max="100" placeholder="沿用主工况" value="${segment.gasFraction ?? ''}"></label>
        <label class="field"><span>目标停机密度</span><input type="number" step="0.01" data-segment-key="targetMeanDensity" min="0.2" max="2.1" placeholder="不限" value="${segment.targetMeanDensity ?? ''}"></label>
      </div>
    </details>
    ${i > 0 ? `<details class="process-operations" ${segment.flip || segment.stripDepthMm ? 'open' : ''}>
      <summary>段前循环操作</summary>
      <p class="field-hint">先去除指定深度内的沉积碳，再翻转对称装填。勾选「真实几何去壳」将同步削减外层边界。</p>
      <label class="field"><span>表层去积碳深度 (mm)</span><input type="number" step="any" data-segment-key="stripDepthMm" min="0" max="25" value="${segment.stripDepthMm}"></label>
      <div class="study-actions">
        <label><input type="checkbox" data-segment-key="flip" ${segment.flip ? 'checked' : ''}> 翻转碳毡</label>
        <label><input type="checkbox" data-segment-key="regeometryStrip" ${segment.regeometryStrip ? 'checked' : ''}> 真实几何去壳</label>
      </div>
    </details>` : ''}
    <div class="study-actions"><label><input type="checkbox" data-segment-key="ramp" ${segment.ramp ? 'checked' : ''}> 渐变到目标温度</label>
    <button type="button" class="text-button" data-remove-segment="${i}" aria-label="删除工艺段 ${i + 1}">删除</button></div></fieldset>`;
  }).join('');
}

import { FIELD_LABELS, fieldFrame, probeField, type Point, type Scalar } from '../field-data';
import type { Simulation } from '../model';
import { scalarPlot } from './studies';

export class FieldProbe {
  private sim?: Simulation;
  private hour = 0;
  private host?: HTMLElement;
  private values?: FormData;
  private applied?: FormData;

  render(host: HTMLElement, sim: Simulation, hour: number): void {
    if (this.sim !== sim) {
      this.sim = sim;
      this.values = undefined;
      this.applied = undefined;
    }
    this.host = host;
    this.hour = hour;
    const available = fieldFrame(sim, hour)?.fields;
    const wasOpen = this.values != null;
    const coordinates = (end: string, y: number, label: string) => `<fieldset class="probe-coordinates"><legend>${label}</legend>
      ${['X', 'Y', 'Z'].map((axis, i) => `<label>${axis} <input aria-label="${label} ${axis}" name="${end + axis}" type="number" step="any" required value="${Number(this.values?.get(end + axis) ?? [0, y, 0][i])}"></label>`).join('')}</fieldset>`;
    host.innerHTML = `<details class="field-probe" ${wasOpen ? 'open' : ''}><summary>坐标探针</summary>
      <p class="field-hint">以炉膛中心为原点，坐标单位为 mm。线探针跟随时间轴。</p>
      <form id="field-probe-form">
        <div class="study-actions"><label>方式 <select name="mode"><option value="line">沿线</option><option value="time">单点随时间</option></select></label>
        <label>物理场 <select name="field">${Object.entries(FIELD_LABELS).filter(([key]) => available?.[key as Scalar])
          .map(([key, label]) => `<option value="${key}">${label}</option>`).join('')}</select></label></div>
        ${coordinates('start', -sim.config.height / 4, '起点 / 单点')}
        ${coordinates('end', sim.config.height / 4, '终点')}
        <button class="button" type="submit">绘制探针</button>
      </form><div id="field-probe-output" aria-live="polite"></div></details>`;
    const form = host.querySelector<HTMLFormElement>('form')!;
    const mode = form.elements.namedItem('mode') as HTMLSelectElement;
    const field = form.elements.namedItem('field') as HTMLSelectElement;
    mode.value = String(this.values?.get('mode') ?? 'line');
    field.value = String(this.values?.get('field') ?? 'density');
    const end = form.querySelectorAll('fieldset')[1];
    const sync = () => {
      end.hidden = end.disabled = mode.value === 'time';
      this.values = new FormData(form);
    };
    form.addEventListener('input', sync);
    form.addEventListener('submit', event => {
      event.preventDefault();
      this.values = this.applied = new FormData(form);
      host.querySelector('#field-probe-output')?.replaceChildren();
      this.update(this.hour);
    });
    sync();
    if (this.applied) this.update(hour);
  }

  update(hour: number): void {
    this.hour = hour;
    const output = this.host?.querySelector('#field-probe-output');
    const sim = this.sim, form = this.applied;
    if (!output || !sim || !form) return;
    const point = (prefix: string): Point => ['X', 'Y', 'Z'].map(axis => Number(form.get(prefix + axis))) as Point;
    const start = point('start');
    const key = form.get('field') as Scalar;
    const valid = ([x, y, z]: Point) => Math.abs(y) <= sim.config.height / 2 && Math.hypot(x, z) <= sim.config.diameter / 2;
    const overTime = form.get('mode') === 'time';
    const end = overTime ? start : point('end');
    if (!valid(start) || !valid(end)) {
      output.textContent = '输入坐标超出炉膛范围。';
      return;
    }
    if (overTime && output.childElementCount) return;
    const distance = Math.hypot(...end.map((value, i) => value - start[i]));
    if (!overTime && !distance) {
      output.textContent = '请选择不同的起点和终点。';
      return;
    }
    const points: [number, number | null][] = [];
    if (overTime) {
      for (const { time } of sim.frames) {
        const frame = fieldFrame(sim, time);
        if (frame) points.push([time, probeField(frame, key, start)]);
      }
    } else {
      const frame = fieldFrame(sim, hour);
      if (frame) for (let i = 0; i <= 64; i++) {
        const ratio = i / 64;
        const sample = start.map((value, j) => value + ratio * (end[j] - value)) as Point;
        points.push([ratio * distance, probeField(frame, key, sample)]);
      }
    }
    output.innerHTML = scalarPlot(points.flatMap(([x, y]) => y != null ? [[x, y]] : []), overTime ? 'h' : 'mm', FIELD_LABELS[key]);
  }
}

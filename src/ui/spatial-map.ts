import type { ArrangementObject } from '../arrangement.ts';
import { portGeometry, sensorPositions, type Config, type SensorPoint } from '../model.ts';
import { fitArrangementPosition, verticalSizeOf } from '../physics/arrangement-edit.ts';
import { escapeHtml } from './dom.ts';
import { formatSensorLabel, t } from '../i18n.ts';

export type BlueprintView = 'xy' | 'xz';
export type BlueprintTarget =
  | { kind: 'object'; id: string }
  | { kind: 'sensor'; id: string }
  | { kind: 'inlet'; id: 'inlet' }
  | { kind: 'outlet'; id: 'outlet' };

export interface BlueprintPoint {
  x: number;
  y: number;
  z: number;
}

export interface BlueprintLayout {
  view: BlueprintView;
  width: number;
  height: number;
  cx: number;
  cy: number;
  scale: number;
  radiusPx: number;
  halfHeightPx: number;
}

export interface BlueprintDragEvent {
  target: BlueprintTarget;
  point: BlueprintPoint;
  moved: boolean;
}

export interface BlueprintCallbacks {
  onSelect: (target: BlueprintTarget) => void;
  onDrag: (event: BlueprintDragEvent) => void;
  onCommit: (event: BlueprintDragEvent) => void;
}

export function blueprintLayout(
  view: BlueprintView,
  diameter: number,
  furnaceHeight: number,
  width = 216,
  height = 236,
  pad = 22,
): BlueprintLayout {
  const radius = Math.max(1, diameter / 2);
  const halfHeight = Math.max(1, furnaceHeight / 2);
  const availW = Math.max(20, width - pad * 2);
  const availH = Math.max(20, height - pad * 2);
  const scale = view === 'xy'
    ? Math.min(availW / (radius * 2), availH / (halfHeight * 2))
    : Math.min(availW / (radius * 2), availH / (radius * 2));
  return {
    view,
    width,
    height,
    cx: width / 2,
    cy: height / 2,
    scale,
    radiusPx: radius * scale,
    halfHeightPx: halfHeight * scale,
  };
}

export function worldToBlueprint(
  view: BlueprintView,
  point: BlueprintPoint,
  layout: BlueprintLayout,
): { sx: number; sy: number } {
  const sx = layout.cx + point.x * layout.scale;
  const sy = view === 'xy'
    ? layout.cy - point.y * layout.scale
    : layout.cy + point.z * layout.scale;
  return { sx, sy };
}

export function blueprintToWorld(
  view: BlueprintView,
  sx: number,
  sy: number,
  base: BlueprintPoint,
  layout: BlueprintLayout,
): BlueprintPoint {
  const x = (sx - layout.cx) / layout.scale;
  if (view === 'xy') {
    const y = (layout.cy - sy) / layout.scale;
    return { x, y, z: base.z };
  }
  const z = (sy - layout.cy) / layout.scale;
  return { x, y: base.y, z };
}

export function snapValue(value: number, step: number): number {
  if (!Number.isFinite(step) || step <= 0) return Math.round(value * 10) / 10;
  return Math.round(Math.round(value / step) * step * 10) / 10;
}

export function clampSensorPoint(
  point: BlueprintPoint,
  config: Pick<Config, 'diameter' | 'height'>,
): BlueprintPoint {
  const maxR = Math.max(0, config.diameter / 2 - 2);
  const maxY = Math.max(0, config.height / 2 - 2);
  const r = Math.hypot(point.x, point.z);
  const scale = r > maxR && r > 1e-9 ? maxR / r : 1;
  return {
    x: Math.round(point.x * scale * 10) / 10,
    y: Math.round(Math.max(-maxY, Math.min(maxY, point.y)) * 10) / 10,
    z: Math.round(point.z * scale * 10) / 10,
  };
}

export function clampPortPoint(
  port: 'inlet' | 'outlet',
  point: BlueprintPoint,
  config: Config,
): BlueprintPoint {
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const opening = config[`${port}OpeningMm`];
  if (config.route === 'side') {
    const halfY = opening || 0.30 * config.height;
    const halfZ = opening || 0.26 * radius;
    const limY = Math.max(0, halfHeight - halfY);
    const limZ = Math.max(0, radius - halfZ);
    const y = Math.max(-limY, Math.min(limY, point.y));
    const z = Math.max(-limZ, Math.min(limZ, point.z));
    const sign = port === 'inlet' ? -1 : 1;
    const x = sign * Math.sqrt(Math.max(0, radius * radius - z * z));
    return {
      x: Math.round(x * 10) / 10,
      y: Math.round(y * 10) / 10,
      z: Math.round(z * 10) / 10,
    };
  }
  const halfZ = opening || 0.24 * radius;
  const maxR = Math.max(0, radius - halfZ);
  const r = Math.hypot(point.x, point.z);
  const scale = r > maxR && r > 1e-9 ? maxR / r : 1;
  const sign = (config.route === 'bottom') === (port === 'inlet') ? -1 : 1;
  return {
    x: Math.round(point.x * scale * 10) / 10,
    y: Math.round(sign * halfHeight * 10) / 10,
    z: Math.round(point.z * scale * 10) / 10,
  };
}

export function clampBlueprintTarget(
  target: BlueprintTarget,
  proposed: BlueprintPoint,
  view: BlueprintView,
  config: Config,
  objects: ArrangementObject[],
): BlueprintPoint {
  if (target.kind === 'object') {
    const item = objects.find(o => o.id === target.id);
    if (!item) return proposed;
    const lockedAxis: keyof BlueprintPoint = view === 'xy' ? 'z' : 'y';
    const fitted = fitArrangementPosition(item, proposed, lockedAxis, config);
    return {
      x: Math.round(fitted.x * 10) / 10,
      y: Math.round(fitted.y * 10) / 10,
      z: Math.round(fitted.z * 10) / 10,
    };
  }
  if (target.kind === 'sensor') {
    return clampSensorPoint(proposed, config);
  }
  return clampPortPoint(target.kind, proposed, config);
}

interface ActiveDrag {
  view: BlueprintView;
  svg: SVGSVGElement;
  pointerId: number;
  target: BlueprintTarget;
  startPoint: BlueprintPoint;
  lastPoint: BlueprintPoint;
  moved: boolean;
}

const SVG_W = 216;
const SVG_H = 228;

export class SpatialBlueprint {
  private readonly host: HTMLElement;
  private readonly callbacks: BlueprintCallbacks;
  private config: Config | null = null;
  private objects: ArrangementObject[] = [];
  private selected: BlueprintTarget | null = null;
  private drag: ActiveDrag | null = null;
  private readoutEl: HTMLElement | null = null;
  private xySvg: SVGSVGElement | null = null;
  private xzSvg: SVGSVGElement | null = null;

  constructor(host: HTMLElement, callbacks: BlueprintCallbacks) {
    this.host = host;
    this.callbacks = callbacks;
    this.host.innerHTML = `
      <div class="blueprint-grid">
        <div class="blueprint-card">
          <div class="blueprint-card-head">
            <span data-i18n="spatial.blueprint.xyTitle">${escapeHtml(t('spatial.blueprint.xyTitle'))}</span>
            <span class="blueprint-axis-hint">← X · Y ↑</span>
          </div>
          <div class="blueprint-svg-wrap" data-blueprint-view="xy">
            <svg viewBox="0 0 ${SVG_W} ${SVG_H}" class="bp-svg" data-bp-svg="xy" role="img" data-i18n-aria="spatial.blueprint.xyAria" aria-label="${escapeHtml(t('spatial.blueprint.xyAria'))}"></svg>
          </div>
        </div>
        <div class="blueprint-card">
          <div class="blueprint-card-head">
            <span data-i18n="spatial.blueprint.xzTitle">${escapeHtml(t('spatial.blueprint.xzTitle'))}</span>
            <span class="blueprint-axis-hint">← X · Z ↓</span>
          </div>
          <div class="blueprint-svg-wrap" data-blueprint-view="xz">
            <svg viewBox="0 0 ${SVG_W} ${SVG_H}" class="bp-svg" data-bp-svg="xz" role="img" data-i18n-aria="spatial.blueprint.xzAria" aria-label="${escapeHtml(t('spatial.blueprint.xzAria'))}"></svg>
          </div>
        </div>
      </div>
      <div class="blueprint-footer">
        <span class="blueprint-readout" data-blueprint-readout data-i18n-title="spatial.blueprint.readoutTitle" title="${escapeHtml(t('spatial.blueprint.readoutTitle'))}">${escapeHtml(t('spatial.blueprint.readoutIdle'))}</span>
      </div>`;
    this.xySvg = this.host.querySelector<SVGSVGElement>('svg[data-bp-svg="xy"]');
    this.xzSvg = this.host.querySelector<SVGSVGElement>('svg[data-bp-svg="xz"]');
    this.readoutEl = this.host.querySelector<HTMLElement>('[data-blueprint-readout]');

    this.host.addEventListener('pointerdown', this.handlePointerDown);
    this.host.addEventListener('pointermove', this.handlePointerMove);
    this.host.addEventListener('pointerup', this.handlePointerUp);
    this.host.addEventListener('pointercancel', this.handlePointerUp);
  }

  render(config: Config, objects: ArrangementObject[], selected: BlueprintTarget | null): void {
    this.config = config;
    this.objects = objects;
    this.selected = selected;
    if (this.xySvg) this.xySvg.innerHTML = this.buildSvgInner('xy', config, objects, selected);
    if (this.xzSvg) this.xzSvg.innerHTML = this.buildSvgInner('xz', config, objects, selected);
    this.updateReadout(selected, this.currentTargetPoint(selected));
  }

  private currentTargetPoint(target: BlueprintTarget | null): BlueprintPoint | null {
    if (!target || !this.config) return null;
    if (target.kind === 'object') {
      const obj = this.objects.find(o => o.id === target.id);
      return obj ? { x: obj.x, y: obj.y, z: obj.z } : null;
    }
    if (target.kind === 'sensor') {
      const sensor = sensorPositions(this.config).find(s => s.label === target.id);
      return sensor ? { x: sensor.x, y: sensor.y, z: sensor.z } : null;
    }
    const g = portGeometry(this.config, target.kind);
    return { x: g.x, y: g.y, z: g.z };
  }

  private targetLabel(target: BlueprintTarget | null): string {
    if (!target) return '';
    if (target.kind === 'inlet') return t('spatial.inlet');
    if (target.kind === 'outlet') return t('spatial.outlet');
    if (target.kind === 'sensor') return t('spatial.blueprint.probeLabel', { label: formatSensorLabel(target.id) });
    return this.objects.find(o => o.id === target.id)?.label ?? target.id;
  }

  private updateReadout(target: BlueprintTarget | null, point: BlueprintPoint | null): void {
    if (!this.readoutEl) return;
    if (!target || !point) {
      this.readoutEl.textContent = t('spatial.blueprint.readoutIdle');
      return;
    }
    this.readoutEl.textContent = `${this.targetLabel(target)}  X ${point.x.toFixed(0)} · Y ${point.y.toFixed(0)} · Z ${point.z.toFixed(0)} mm`;
  }

  private buildSvgInner(
    view: BlueprintView,
    config: Config,
    objects: ArrangementObject[],
    selected: BlueprintTarget | null,
  ): string {
    const layout = blueprintLayout(view, config.diameter, config.height, SVG_W, SVG_H);
    const { cx, cy, scale, radiusPx, halfHeightPx } = layout;

    const chamber = view === 'xy'
      ? `<rect x="${(cx - radiusPx).toFixed(1)}" y="${(cy - halfHeightPx).toFixed(1)}" width="${(radiusPx * 2).toFixed(1)}" height="${(halfHeightPx * 2).toFixed(1)}" rx="3" class="bp-chamber" />
         <line x1="${cx.toFixed(1)}" y1="${(cy - halfHeightPx).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${(cy + halfHeightPx).toFixed(1)}" class="bp-centerline" />
         <line x1="${(cx - radiusPx).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(cx + radiusPx).toFixed(1)}" y2="${cy.toFixed(1)}" class="bp-centerline" />`
      : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radiusPx.toFixed(1)}" class="bp-chamber" />
         <line x1="${(cx - radiusPx).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(cx + radiusPx).toFixed(1)}" y2="${cy.toFixed(1)}" class="bp-centerline" />
         <line x1="${cx.toFixed(1)}" y1="${(cy - radiusPx).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${(cy + radiusPx).toFixed(1)}" class="bp-centerline" />`;

    const isSelected = (kind: BlueprintTarget['kind'], id: string) =>
      selected?.kind === kind && selected.id === id;

    // Render solids first, porous felt on top, then ports and sensors on top for easy clicking.
    const orderedObjects = [...objects].sort((a, b) => (a.role === 'porous' ? 1 : 0) - (b.role === 'porous' ? 1 : 0));
    const objectShapes = orderedObjects.map(obj => this.renderObjectShape(view, obj, layout, isSelected('object', obj.id))).join('');

    const ports = (['inlet', 'outlet'] as const).map(port =>
      this.renderPortShape(view, port, config, layout, isSelected(port, port)),
    ).join('');

    const sensors = sensorPositions(config).map(sensor =>
      this.renderSensorShape(view, sensor, layout, isSelected('sensor', sensor.label)),
    ).join('');

    const scaleText = view === 'xy'
      ? `Ø${config.diameter} × ${config.height} mm`
      : `Ø${config.diameter} mm`;

    return `${chamber}
      ${objectShapes}
      ${ports}
      ${sensors}
      <text x="${SVG_W - 6}" y="${SVG_H - 5}" text-anchor="end" class="bp-dim-label">${scaleText}</text>`;
  }

  private renderObjectShape(
    view: BlueprintView,
    obj: ArrangementObject,
    layout: BlueprintLayout,
    selected: boolean,
  ): string {
    const { sx, sy } = worldToBlueprint(view, obj, layout);
    const { scale } = layout;
    const roleClass = obj.role === 'porous'
      ? 'bp-obj-porous'
      : obj.kind === 'heater-tube' || obj.kind === 'coil' || obj.kind === 'electrode'
        ? 'bp-obj-heater'
        : 'bp-obj-solid';
    const cls = `bp-item ${roleClass}${selected ? ' is-selected' : ''}`;
    const attrs = `data-bp-kind="object" data-bp-id="${escapeHtml(obj.id)}" class="${cls}"`;
    const title = `<title>${escapeHtml(obj.label ?? obj.id)} (${obj.x.toFixed(0)}, ${obj.y.toFixed(0)}, ${obj.z.toFixed(0)} mm)</title>`;

    if (view === 'xy') {
      const hPx = Math.max(4, verticalSizeOf(obj) * scale);
      const wMm = obj.shape === 'box' ? (obj.width ?? 40) : (obj.diameter ?? 40);
      const wPx = Math.max(4, wMm * scale);
      if (obj.shape === 'annulus' && obj.innerDiameter && obj.innerDiameter > 0) {
        const innerPx = obj.innerDiameter * scale;
        const wallPx = Math.max(2, (wPx - innerPx) / 2);
        return `<g ${attrs}>${title}
          <rect x="${(sx - wPx / 2).toFixed(1)}" y="${(sy - hPx / 2).toFixed(1)}" width="${wallPx.toFixed(1)}" height="${hPx.toFixed(1)}" rx="1.5" />
          <rect x="${(sx + innerPx / 2).toFixed(1)}" y="${(sy - hPx / 2).toFixed(1)}" width="${wallPx.toFixed(1)}" height="${hPx.toFixed(1)}" rx="1.5" />
          <line x1="${(sx - innerPx / 2).toFixed(1)}" y1="${sy.toFixed(1)}" x2="${(sx + innerPx / 2).toFixed(1)}" y2="${sy.toFixed(1)}" class="bp-annulus-bridge" />
        </g>`;
      }
      return `<g ${attrs}>${title}
        <rect x="${(sx - wPx / 2).toFixed(1)}" y="${(sy - hPx / 2).toFixed(1)}" width="${wPx.toFixed(1)}" height="${hPx.toFixed(1)}" rx="1.5" />
      </g>`;
    }

    // XZ top view
    if (obj.shape === 'box') {
      const wPx = Math.max(5, (obj.width ?? 40) * scale);
      const dPx = Math.max(5, (obj.depth ?? 40) * scale);
      const rot = obj.rotationY || 0;
      return `<g ${attrs} transform="translate(${sx.toFixed(1)}, ${sy.toFixed(1)}) rotate(${rot.toFixed(1)})">${title}
        <rect x="${(-wPx / 2).toFixed(1)}" y="${(-dPx / 2).toFixed(1)}" width="${wPx.toFixed(1)}" height="${dPx.toFixed(1)}" rx="1.5" />
      </g>`;
    }
    const rOut = Math.max(3, ((obj.diameter ?? 40) / 2) * scale);
    if (obj.shape === 'annulus' && obj.innerDiameter && obj.innerDiameter > 0) {
      const rIn = Math.max(1.5, (obj.innerDiameter / 2) * scale);
      const rMid = (rOut + rIn) / 2;
      const strokeW = Math.max(2, rOut - rIn);
      return `<g ${attrs}>${title}
        <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${rMid.toFixed(1)}" fill="none" stroke-width="${strokeW.toFixed(1)}" class="bp-annulus-ring" />
      </g>`;
    }
    return `<g ${attrs}>${title}
      <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${rOut.toFixed(1)}" />
    </g>`;
  }

  private renderPortShape(
    view: BlueprintView,
    port: 'inlet' | 'outlet',
    config: Config,
    layout: BlueprintLayout,
    selected: boolean,
  ): string {
    const geom = portGeometry(config, port);
    const { sx, sy } = worldToBlueprint(view, geom, layout);
    const cls = `bp-item bp-port bp-port-${port}${selected ? ' is-selected' : ''}`;
    const label = port === 'inlet' ? t('spatial.inletShort') : t('spatial.outletShort');
    const portFull = port === 'inlet' ? t('spatial.inlet') : t('spatial.outlet');
    const rPx = Math.max(6, Math.min(18, geom.halfZ * layout.scale));

    if (view === 'xy') {
      const isSide = config.route === 'side';
      const w = isSide ? 8 : Math.max(14, rPx * 2);
      const h = isSide ? Math.max(14, Math.min(34, geom.halfY * 2 * layout.scale)) : 8;
      return `<g data-bp-kind="${port}" data-bp-id="${port}" class="${cls}">
        <title>${escapeHtml(portFull)} (${geom.x.toFixed(0)}, ${geom.y.toFixed(0)}, ${geom.z.toFixed(0)} mm)</title>
        <rect x="${(sx - w / 2).toFixed(1)}" y="${(sy - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="3" />
        <text x="${sx.toFixed(1)}" y="${(sy + (port === 'inlet' ? 11 : -8)).toFixed(1)}" text-anchor="middle" class="bp-port-label">${escapeHtml(label)}</text>
      </g>`;
    }

    return `<g data-bp-kind="${port}" data-bp-id="${port}" class="${cls}">
      <title>${escapeHtml(portFull)} (${geom.x.toFixed(0)}, ${geom.y.toFixed(0)}, ${geom.z.toFixed(0)} mm)</title>
      <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${Math.max(5.5, rPx * 0.7).toFixed(1)}" />
      <text x="${sx.toFixed(1)}" y="${(sy + 3).toFixed(1)}" text-anchor="middle" class="bp-port-label">${escapeHtml(label)}</text>
    </g>`;
  }

  private renderSensorShape(
    view: BlueprintView,
    sensor: SensorPoint,
    layout: BlueprintLayout,
    selected: boolean,
  ): string {
    const { sx, sy } = worldToBlueprint(view, sensor, layout);
    const cls = `bp-item bp-sensor${selected ? ' is-selected' : ''}`;
    const displayLabel = t('spatial.blueprint.probeLabel', { label: formatSensorLabel(sensor.label) });
    return `<g data-bp-kind="sensor" data-bp-id="${escapeHtml(sensor.label)}" class="${cls}">
      <title>${escapeHtml(displayLabel)} (${sensor.x.toFixed(0)}, ${sensor.y.toFixed(0)}, ${sensor.z.toFixed(0)} mm)</title>
      <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="8" class="bp-hit" />
      <polygon points="${sx.toFixed(1)},${(sy - 5).toFixed(1)} ${(sx + 5).toFixed(1)},${sy.toFixed(1)} ${sx.toFixed(1)},${(sy + 5).toFixed(1)} ${(sx - 5).toFixed(1)},${sy.toFixed(1)}" />
    </g>`;
  }

  private clientToSvg(svg: SVGSVGElement, clientX: number, clientY: number): { sx: number; sy: number } {
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return { sx: SVG_W / 2, sy: SVG_H / 2 };
    return {
      sx: ((clientX - rect.left) / rect.width) * SVG_W,
      sy: ((clientY - rect.top) / rect.height) * SVG_H,
    };
  }

  private parseTarget(el: Element | null): BlueprintTarget | null {
    const item = el?.closest<SVGElement>('[data-bp-kind]');
    if (!item) return null;
    const kind = item.dataset.bpKind;
    const id = item.dataset.bpId ?? '';
    if (kind === 'object' && id) return { kind: 'object', id };
    if (kind === 'sensor' && id) return { kind: 'sensor', id };
    if (kind === 'inlet') return { kind: 'inlet', id: 'inlet' };
    if (kind === 'outlet') return { kind: 'outlet', id: 'outlet' };
    return null;
  }

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (!event.isPrimary || event.button !== 0 || !this.config) return;
    const svg = (event.target as Element | null)?.closest<SVGSVGElement>('svg[data-bp-svg]');
    if (!svg) return;
    const view = svg.dataset.bpSvg as BlueprintView;
    const target = this.parseTarget(event.target as Element | null);
    if (!target) return;

    event.preventDefault();
    this.selected = target;
    this.callbacks.onSelect(target);
    const startPoint = this.currentTargetPoint(target);
    if (!startPoint) return;

    try { svg.setPointerCapture(event.pointerId); } catch { /* ignore in synthetic tests */ }
    this.drag = {
      view,
      svg,
      pointerId: event.pointerId,
      target,
      startPoint,
      lastPoint: startPoint,
      moved: false,
    };
    this.updateReadout(target, startPoint);
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (!this.drag || !this.config || event.pointerId !== this.drag.pointerId) return;
    event.preventDefault();
    const { view, svg, target, startPoint } = this.drag;
    const layout = blueprintLayout(view, this.config.diameter, this.config.height, SVG_W, SVG_H);
    const { sx, sy } = this.clientToSvg(svg, event.clientX, event.clientY);
    const raw = blueprintToWorld(view, sx, sy, startPoint, layout);

    const step = event.altKey ? 1 : 5;
    let proposed: BlueprintPoint = {
      x: snapValue(raw.x, step),
      y: view === 'xy' ? snapValue(raw.y, step) : startPoint.y,
      z: view === 'xz' ? snapValue(raw.z, step) : startPoint.z,
    };

    if (event.shiftKey) {
      if (view === 'xy') {
        if (Math.abs(proposed.x - startPoint.x) >= Math.abs(proposed.y - startPoint.y)) {
          proposed.y = startPoint.y;
        } else {
          proposed.x = startPoint.x;
        }
      } else {
        if (Math.abs(proposed.x - startPoint.x) >= Math.abs(proposed.z - startPoint.z)) {
          proposed.z = startPoint.z;
        } else {
          proposed.x = startPoint.x;
        }
      }
    }

    const clamped = clampBlueprintTarget(target, proposed, view, this.config, this.objects);
    const dist = Math.hypot(
      clamped.x - startPoint.x,
      clamped.y - startPoint.y,
      clamped.z - startPoint.z,
    );
    if (dist >= 0.01) this.drag.moved = true;
    this.drag.lastPoint = clamped;
    this.updateReadout(target, clamped);
    if (this.drag.moved) {
      this.callbacks.onDrag({ target, point: clamped, moved: true });
    }
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (!this.drag || event.pointerId !== this.drag.pointerId) return;
    const { svg, target, lastPoint, moved, pointerId } = this.drag;
    this.drag = null;
    try {
      if (svg.hasPointerCapture(pointerId)) svg.releasePointerCapture(pointerId);
    } catch { /* ignore */ }
    if (moved) {
      this.callbacks.onCommit({ target, point: lastPoint, moved: true });
    }
  };

  dispose(): void {
    this.host.removeEventListener('pointerdown', this.handlePointerDown);
    this.host.removeEventListener('pointermove', this.handlePointerMove);
    this.host.removeEventListener('pointerup', this.handlePointerUp);
    this.host.removeEventListener('pointercancel', this.handlePointerUp);
  }
}

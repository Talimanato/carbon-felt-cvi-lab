import { generateArrangement, type ArrangementObject } from '../arrangement.ts';
import type { Config } from '../model.ts';
import { t } from '../i18n.ts';

export interface ArrangementEditIssue { objectId: string; message: string }
export interface ArrangementEditResult { objects: ArrangementObject[]; issues: ArrangementEditIssue[] }

export const MAX_ARRANGEMENT_VALUE = 10_000;

export function objectRadius(item: ArrangementObject): number {
  if (item.shape === 'cylinder' || item.shape === 'annulus' || item.shape === 'grate-disc') return (item.diameter ?? 0) / 2;
  return Math.hypot(item.width ?? 0, item.depth ?? 0) / 2;
}


function maxRadialExtent(item: ArrangementObject, x = item.x, z = item.z): number {
  if (item.shape === 'cylinder' || item.shape === 'annulus' || item.shape === 'grate-disc') {
    return Math.hypot(x, z) + (item.diameter ?? 0) / 2;
  }
  const hw = (item.width ?? 0) / 2;
  const hd = (item.depth ?? 0) / 2;
  const angle = item.rotationY * Math.PI / 180;
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);
  const cornerRadius = (lx: number, lz: number) => {
    const rx = lx * ca - lz * sa;
    const rz = lx * sa + lz * ca;
    return Math.hypot(x + rx, z + rz);
  };
  return Math.max(
    cornerRadius(-hw, -hd),
    cornerRadius(-hw, hd),
    cornerRadius(hw, -hd),
    cornerRadius(hw, hd),
  );
}

export function verticalSizeOf(item: ArrangementObject): number {
  return item.thickness ?? item.height ?? 0;
}

type Position = Pick<ArrangementObject, 'x' | 'y' | 'z'>;

export function fitArrangementPosition(
  item: ArrangementObject, point: Position, axis: keyof Position, config: Config,
): Position {
  const maxY = Math.max(0, (config.height - verticalSizeOf(item)) / 2);
  const fitted = { ...point, y: Math.max(-maxY, Math.min(maxY, point.y)), [axis]: item[axis] };
  const radius = config.diameter / 2 + 1e-6;
  if (maxRadialExtent(item, fitted.x, fitted.z) <= radius) return fitted;

  // Start at the current, feasible centre and approach the picked point along the locked plane.
  const dx = fitted.x - item.x;
  const dz = fitted.z - item.z;
  let low = 0;
  let high = 1;
  for (let i = 0; i < 40; i++) {
    const mid = (low + high) / 2;
    if (maxRadialExtent(item, item.x + dx * mid, item.z + dz * mid) <= radius) low = mid;
    else high = mid;
  }
  return { ...fitted, x: item.x + dx * low, z: item.z + dz * low };
}

export function copyArrangementHeight(item: ArrangementObject, config: Config): number | undefined {
  const size = verticalSizeOf(item);
  const limit = (config.height - size) / 2;
  const step = Math.max(5, size) + 5;
  const tolerance = 4 * Number.EPSILON * config.height;
  return [Math.min(limit, item.y + step), Math.max(-limit, item.y - step)]
    .find(y => Math.abs(y - item.y) >= Math.max(size, 1) - tolerance);
}

// Projects the authored geometry into the current furnace for preview and solving.
export function constrainArrangement(objects: ArrangementObject[], config: Config): ArrangementEditResult {
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const issues: ArrangementEditIssue[] = [];
  const constrained = objects.map(source => {
    const item = { ...source };
    let horizontal = objectRadius(item);
    const maxHorizontal = Math.max(1, radius);
    if (horizontal > maxHorizontal) {
      const scale = maxHorizontal / horizontal;
      if (item.shape === 'cylinder' || item.shape === 'annulus' || item.shape === 'grate-disc') {
        if (item.diameter !== undefined) item.diameter *= scale;
        if (item.innerDiameter !== undefined) item.innerDiameter *= scale;
      } else {
        if (item.width !== undefined) item.width *= scale;
        if (item.depth !== undefined) item.depth *= scale;
      }
      horizontal = objectRadius(item);
      issues.push({ objectId: item.id, message: t('arrangementEdit.scaleHorizontal') });
    }
    let vertical = verticalSizeOf(item);
    const maxVertical = Math.max(1, config.height);
    if (vertical > maxVertical) {
      const scale = maxVertical / vertical;
      if (item.thickness !== undefined) item.thickness *= scale;
      else if (item.height !== undefined) item.height *= scale;
      vertical = verticalSizeOf(item);
      issues.push({ objectId: item.id, message: t('arrangementEdit.scaleVertical') });
    }
    if (maxRadialExtent(item) > radius + 1e-6) {
      const centreRadius = Math.hypot(item.x, item.z);
      if (centreRadius <= 1e-9) {
        item.x = 0; item.z = 0;
      } else {
        let low = 0;
        let high = 1;
        for (let iter = 0; iter < 40; iter++) {
          const mid = (low + high) / 2;
          if (maxRadialExtent(item, item.x * mid, item.z * mid) <= radius - 1e-6) low = mid;
          else high = mid;
        }
        item.x *= low; item.z *= low;
      }
      issues.push({ objectId: item.id, message: t('arrangementEdit.clampHorizontal') });
    }
    const maxY = Math.max(0, halfHeight - vertical / 2);
    if (Math.abs(item.y) > maxY) {
      item.y = Math.sign(item.y) * maxY;
      issues.push({ objectId: item.id, message: t('arrangementEdit.clampVertical') });
    }
    return item;
  });
  for (let a = 0; a < constrained.length; a++) for (let b = a + 1; b < constrained.length; b++) {
    const first = constrained[a]; const second = constrained[b];
    if (first.role !== 'porous' || second.role !== 'porous') continue;
    const overlapY = Math.min(first.y + verticalSizeOf(first) / 2, second.y + verticalSizeOf(second) / 2)
      - Math.max(first.y - verticalSizeOf(first) / 2, second.y - verticalSizeOf(second) / 2);
    const distance = Math.hypot(first.x - second.x, first.z - second.z);
    if (overlapY > 0 && distance < objectRadius(first) + objectRadius(second)) {
      issues.push({ objectId: second.id, message: t('arrangementEdit.overlap') });
    }
  }
  return { objects: constrained, issues };
}

export function moveArrangementObject(objects: ArrangementObject[], id: string, patch: Partial<ArrangementObject>): ArrangementObject[] {
  return objects.map(item => item.id === id ? { ...item, ...patch, id: item.id, kind: item.kind, role: item.role, material: item.material } : item);
}

export function updateArrangementForPreset(
  objects: ArrangementObject[], previous: Config, next: Config,
): ArrangementObject[] {
  const signature = (items: ArrangementObject[]) => JSON.stringify(items.map(({ label, ...geometry }) =>
    Object.fromEntries(Object.entries(geometry).sort(([a], [b]) => a.localeCompare(b)))));
  if (signature(objects) !== signature(generateArrangement(previous))) return objects;

  const labels = new Map(objects.map(({ id, label }) => [id, label]));
  return generateArrangement(next).map(item => {
    const label = labels.get(item.id);
    return label ? { ...item, label } : item;
  });
}

export function sanitizeArrangement(value: unknown): ArrangementObject[] | null {
  if (!Array.isArray(value) || value.length === 0 || value.length > 240) return null;
  const kinds = new Set(['felt', 'tray', 'post', 'baffle', 'heater-tube', 'coil', 'electrode']);
  const shapes = new Set(['cylinder', 'annulus', 'box', 'grate-disc', 'grate-box']);
  const roles = new Set(['porous', 'solid', 'heater', 'electrode']);
  const materials = new Set(['carbon-felt', 'graphite', 'metal']);
  const objects: ArrangementObject[] = [];
  const ids = new Set<string>();
  for (const entry of value) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return null;
    const source = entry as Record<string, unknown>;
    if (typeof source.id !== 'string' || !source.id || source.id.length > 80 || ids.has(source.id) || !kinds.has(String(source.kind))
      || !shapes.has(String(source.shape)) || !roles.has(String(source.role)) || !materials.has(String(source.material))) return null;
    ids.add(source.id);
    const numeric = (key: string, fallback?: number): number | undefined => {
      const number = source[key];
      if (number === undefined) return fallback;
      if (typeof number !== 'number' || !Number.isFinite(number) || Math.abs(number) > MAX_ARRANGEMENT_VALUE) return undefined;
      return number;
    };
    const x = numeric('x'); const y = numeric('y'); const z = numeric('z');
    if (x === undefined || y === undefined || z === undefined) return null;
    objects.push({
      id: source.id, kind: source.kind as ArrangementObject['kind'], shape: source.shape as ArrangementObject['shape'],
      label: typeof source.label === 'string' ? source.label.trim().slice(0, 40) || undefined : undefined,
      role: source.role as ArrangementObject['role'], material: source.material as ArrangementObject['material'],
      x, y, z, rotationY: numeric('rotationY', 0) ?? 0,
      diameter: numeric('diameter'), innerDiameter: numeric('innerDiameter'), width: numeric('width'), depth: numeric('depth'),
      thickness: numeric('thickness'), height: numeric('height'), spokes: Math.min(64, numeric('spokes') ?? 0) || undefined, barWidth: numeric('barWidth'),
    });
  }
  return objects;
}

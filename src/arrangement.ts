import { isRack, layerCount, layerCenter, loadingHeight, type Config } from './model.ts';

export type ObjectRole = 'porous' | 'solid' | 'heater' | 'electrode';
export type ObjectShape = 'cylinder' | 'annulus' | 'box' | 'grate-disc' | 'grate-box';

export interface ArrangementObject {
  id: string;
  label?: string;
  kind: 'felt' | 'tray' | 'post' | 'baffle' | 'heater-tube' | 'coil' | 'electrode';
  shape: ObjectShape;
  role: ObjectRole;
  x: number;
  y: number;
  z: number;
  rotationY: number;
  diameter?: number;
  innerDiameter?: number;
  width?: number;
  depth?: number;
  thickness?: number;
  height?: number;
  spokes?: number;
  barWidth?: number;
  material: 'carbon-felt' | 'graphite' | 'metal';
}

const object = (partial: Omit<ArrangementObject, 'rotationY' | 'material' | 'role'> & Partial<ArrangementObject>): ArrangementObject => ({
  rotationY: 0,
  material: 'graphite',
  role: 'solid',
  ...partial,
});

function feltObject(partial: Omit<ArrangementObject, 'kind' | 'role' | 'material' | 'rotationY'> & Partial<ArrangementObject>): ArrangementObject {
  return object({ role: 'porous', material: 'carbon-felt', kind: 'felt', ...partial });
}

// Generates physical pieces rather than the small simulation sectors used by the legacy model.
export function generateFeltObjects(config: Config): ArrangementObject[] {
  const objects: ArrangementObject[] = [];
  const layers = layerCount(config);
  const loadingRadius = config.diameter * config.loadingDiameter / 200;
  for (let layer = 0; layer < layers; layer++) {
    const y = layerCenter(config, layer);
    if (isRack(config)) {
      const span = config.diameter * config.loadingDiameter / (100 * Math.SQRT2);
      const offset = config.layout === 'staggered' && layers > 1 ? config.stagger / 100 : 0;
      const xPitch = span / (config.columns + offset);
      const zPitch = span / config.rows;
      const width = xPitch * (1 - config.channels / 100);
      const depth = zPitch * (1 - config.channels / 100);
      for (let row = 0; row < config.rows; row++) for (let column = 0; column < config.columns; column++) {
        const xShift = (layer % 2 === 0 ? -1 : 1) * offset * xPitch / 2;
        objects.push(feltObject({
          id: 'felt-' + layer + '-' + row + '-' + column, shape: 'box',
          x: (column + 0.5 - config.columns / 2) * xPitch + xShift,
          y, z: (row + 0.5 - config.rows / 2) * zPitch,
          width, depth, thickness: config.thickness,
        }));
      }
    } else if (config.layout === 'tube') {
      const outer = loadingRadius * 2;
      const inner = outer - 2 * config.thickness;
      objects.push(feltObject({
        id: 'felt-vertical-tube', shape: 'annulus', x: 0, y: 0, z: 0,
        diameter: outer, innerDiameter: inner, height: config.tubeHeight,
      }));
    } else if (config.layout === 'annular') {
      const pitch = loadingRadius / config.rings;
      const channel = pitch * config.channels / 100;
      for (let ring = 0; ring < config.rings; ring++) {
        const inner = pitch * ring + channel / 2;
        const outer = pitch * (ring + 1) - (ring < config.rings - 1 ? channel / 2 : 0);
        objects.push(feltObject({
          id: 'felt-' + layer + '-' + ring, shape: 'annulus', x: 0, y, z: 0,
          diameter: outer * 2, innerDiameter: inner * 2, thickness: config.thickness,
        }));
      }
    } else {
      const innerDiameter = config.layout === 'channel' ? loadingRadius * config.bore / 50 : 0;
      objects.push(feltObject({
        id: 'felt-' + layer, shape: innerDiameter > 0 ? 'annulus' : 'cylinder', x: 0, y, z: 0,
        diameter: loadingRadius * 2, innerDiameter, thickness: config.thickness,
      }));
    }
  }
  return objects;
}

export function supportRadius(config: Config): number {
  const furnaceRadius = config.diameter / 2;
  const loadingRadius = config.diameter * config.loadingDiameter / 200;
  if (config.layout === 'tube') return Math.min(furnaceRadius * 0.93, loadingRadius + 12);
  return Math.min(furnaceRadius * 0.86, loadingRadius * 1.08 + 15);
}

export function trayThickness(config: Config): number {
  const effectiveGap = layerCount(config) > 1 ? config.gap : 35;
  return Math.min(7.2, Math.max(1.8, effectiveGap * 0.45));
}

export function generateSupportObjects(config: Config, feltObjects = generateFeltObjects(config)): ArrangementObject[] {
  const objects: ArrangementObject[] = [];
  const trayT = trayThickness(config);
  const radius = supportRadius(config);
  const layerYs = [...new Set(feltObjects.map(item => item.y))].sort((a, b) => a - b);
  const loadingRadius = config.diameter * config.loadingDiameter / 200;
  layerYs.forEach((y, layer) => {
    const trayY = y - (config.layout === 'tube' ? config.tubeHeight : config.thickness) / 2 - trayT / 2;
    if (isRack(config)) {
      const pieces = feltObjects.filter(item => item.y === y);
      const minX = Math.min(...pieces.map(item => item.x - (item.width ?? 0) / 2));
      const maxX = Math.max(...pieces.map(item => item.x + (item.width ?? 0) / 2));
      const minZ = Math.min(...pieces.map(item => item.z - (item.depth ?? 0) / 2));
      const maxZ = Math.max(...pieces.map(item => item.z + (item.depth ?? 0) / 2));
      objects.push(object({
        id: 'tray-' + layer, kind: 'tray', shape: 'grate-box', x: (minX + maxX) / 2, y: trayY, z: (minZ + maxZ) / 2,
        width: maxX - minX + 21, depth: maxZ - minZ + 21, thickness: trayT, barWidth: 10.8,
      }));
    } else {
      objects.push(object({
        id: 'tray-' + layer, kind: 'tray', shape: 'grate-disc', x: 0, y: trayY, z: 0,
        diameter: radius * 2, innerDiameter: config.layout === 'channel' ? loadingRadius * config.bore / 50 : 0,
        thickness: trayT, spokes: 6, barWidth: 9,
      }));
    }
  });
  const bottomY = -config.height / 2 + 16.8;
  const topTray = Math.max(...layerYs.map(y => y - (config.layout === 'tube' ? config.tubeHeight : config.thickness) / 2 - trayT / 2), bottomY + 24);
  for (let post = 0; post < 3; post++) {
    const angle = post * Math.PI * 2 / 3 + Math.PI / 6;
    objects.push(object({
      id: 'post-' + post, kind: 'post', shape: 'cylinder',
      x: Math.cos(angle) * radius, y: (bottomY + topTray) / 2, z: Math.sin(angle) * radius,
      diameter: 10.8, height: Math.max(24, topTray - bottomY),
    }));
  }
  return objects;
}

export function generateHeaterObjects(config: Config, count = 6): ArrangementObject[] {
  const furnaceRadius = config.diameter / 2;
  const loadingRadius = config.diameter * config.loadingDiameter / 200;
  const annularGap = Math.max(0, furnaceRadius - loadingRadius);
  // Heaters occupy the wall-to-load annulus rather than a fixed furnace fraction. Tube diameter is
  // reduced on very narrow furnaces so the admitted parameter range cannot intersect the charge.
  const diameter = Math.max(4, Math.min(18, annularGap * 0.75));
  const radius = loadingRadius + annularGap / 2;
  return Array.from({ length: count }, (_, index) => {
    const angle = index * Math.PI * 2 / count;
    return object({
      id: 'heater-' + index, kind: 'heater-tube', shape: 'cylinder', role: 'heater',
      x: Math.cos(angle) * radius, y: 0, z: Math.sin(angle) * radius,
      diameter, height: config.height * 0.78,
    });
  });
}

export function generateArrangement(config: Config): ArrangementObject[] {
  const felt = generateFeltObjects(config);
  return [...felt, ...generateSupportObjects(config, felt), ...generateHeaterObjects(config)];
}

export function arrangementBounds(objects: ArrangementObject[]): { minY: number; maxY: number; volume: number } {
  let minY = Infinity; let maxY = -Infinity; let volume = 0;
  for (const item of objects) {
    const vertical = item.shape === 'box' || item.shape === 'grate-box' || item.shape === 'grate-disc' ? item.thickness ?? 0 : item.height ?? item.thickness ?? 0;
    minY = Math.min(minY, item.y - vertical / 2);
    maxY = Math.max(maxY, item.y + vertical / 2);
    if (item.role === 'porous') {
      if (item.shape === 'box') volume += (item.width ?? 0) * (item.depth ?? 0) * (item.thickness ?? 0) / 1000;
      else volume += Math.PI / 4 * ((item.diameter ?? 0) ** 2 - (item.innerDiameter ?? 0) ** 2) * (item.thickness ?? item.height ?? 0) / 1000;
    }
  }
  return { minY, maxY, volume };
}

export { loadingHeight };

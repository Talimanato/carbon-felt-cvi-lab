import { generateArrangement, type ArrangementObject } from '../arrangement.ts';
import { portGeometry, type Config } from '../model.ts';

export const OWNER_SLOTS = 16;

export interface VoxelGrid {
  nx: number; ny: number; nz: number;
  solid: Uint8Array;
  porous: Uint8Array;
  solidFraction: Uint8Array;
  owners: Uint16Array;
  ownerFractions: Uint8Array;
  dx: number; dy: number; dz: number;
}

function verticalSize(item: ArrangementObject): number {
  return item.thickness ?? item.height ?? 0;
}

function localXZ(item: ArrangementObject, px: number, pz: number): [number, number, number] {
  const dx = px - item.x;
  const dz = pz - item.z;
  const angle = -item.rotationY * Math.PI / 180;
  return [dx * Math.cos(angle) - dz * Math.sin(angle), dx * Math.sin(angle) + dz * Math.cos(angle), Math.hypot(dx, dz)];
}

function fringe(value: number, halfSize: number, padding: number): number {
  if (value < halfSize) return 1;
  if (value < halfSize + padding) return 0.3;
  return 0;
}

// Returns a conservative horizontal area-coverage fraction. Thin internals are smeared over
// coarse voxels instead of disappearing when their centreline falls between grid centres.
function horizontalCoverage(item: ArrangementObject, px: number, pz: number, config: Config, cellX: number, cellZ: number, smear = true): number {
  const [localX, localZ, radial] = localXZ(item, px, pz);
  const padX = smear ? cellX * 0.45 : 0;
  const padZ = smear ? cellZ * 0.45 : 0;
  if (item.shape === 'cylinder' || item.shape === 'annulus') {
    const outer = (item.diameter ?? 0) / 2;
    const inner = item.shape === 'annulus' ? (item.innerDiameter ?? 0) / 2 : 0;
    if (radial >= inner && radial < outer) return 1;
    if (radial >= Math.max(0, inner - padX) && radial < outer + padX) return 0.3;
    return 0;
  }
  if (item.shape === 'box') {
    const xCover = fringe(Math.abs(localX), (item.width ?? 0) / 2, padX);
    const zCover = fringe(Math.abs(localZ), (item.depth ?? 0) / 2, padZ);
    return Math.min(xCover, zCover);
  }
  if (item.shape === 'grate-disc') {
    const outer = (item.diameter ?? 0) / 2;
    const inner = (item.innerDiameter ?? 0) / 2;
    if (radial > outer + padX) return 0;
    const bar = (item.barWidth ?? 9) / 2;
    const ringHit = Math.abs(radial - outer) < bar + padX || (inner > 0 && Math.abs(radial - inner) < bar + padX);
    if (ringHit) return 0.75;
    const spokes = item.spokes ?? 6;
    for (let spoke = 0; spoke < spokes; spoke++) {
      const angle = spoke * Math.PI * (inner > 0 ? 2 : 1) / spokes;
      const along = localX * Math.cos(angle) + localZ * Math.sin(angle);
      const across = Math.abs(-localX * Math.sin(angle) + localZ * Math.cos(angle));
      const start = inner > 0 ? inner - padX : -outer;
      if (across < bar + padX && along > start && radial < outer + padX) return inner > 0 ? 0.65 : 0.45;
    }
    return 0;
  }
  // grate-box: perimeter plus a regular orthogonal grid beneath the rack pieces.
  const width = item.width ?? 0;
  const depth = item.depth ?? 0;
  if (Math.abs(localX) > width / 2 + padX || Math.abs(localZ) > depth / 2 + padZ) return 0;
  const bar = (item.barWidth ?? 10) / 2;
  if (Math.abs(Math.abs(localX) - width / 2) < bar + padX || Math.abs(Math.abs(localZ) - depth / 2) < bar + padZ) return 0.7;
  const columns = Math.max(1, config.columns);
  const rows = Math.max(1, config.rows);
  for (let column = 1; column < columns; column++) {
    const xLine = -width / 2 + width * column / columns;
    if (Math.abs(localX - xLine) < bar + padX) return 0.55;
  }
  for (let row = 1; row < rows; row++) {
    const zLine = -depth / 2 + depth * row / rows;
    if (Math.abs(localZ - zLine) < bar + padZ) return 0.55;
  }
  return 0;
}


function porousHorizontalCoverage(item: ArrangementObject, x0: number, z0: number, config: Config, dx: number, dz: number): number {
  const samples = 4;
  let hits = 0;
  for (let sx = 0; sx < samples; sx++) for (let sz = 0; sz < samples; sz++) {
    const px = x0 + (sx + 0.5) * dx / samples;
    const pz = z0 + (sz + 0.5) * dz / samples;
    if (horizontalCoverage(item, px, pz, config, 0, 0, false) > 0) hits++;
  }
  return hits / (samples * samples);
}

// Coarse shared occupancy grid. Dimensions are millimetres; y remains centred like the scene/model.
// porous and solidFraction store 0–255 volumetric occupancy so thin layers/internals keep mass and drag.
export function voxelizeObjects(config: Config, objects: ArrangementObject[], nx = 28, ny = 40, nz = 28): VoxelGrid {
  const solid = new Uint8Array(nx * ny * nz);
  const porous = new Uint8Array(nx * ny * nz);
  const solidFraction = new Uint8Array(nx * ny * nz);
  const owners = new Uint16Array(nx * ny * nz * OWNER_SLOTS);
  const ownerFractions = new Uint8Array(nx * ny * nz * OWNER_SLOTS);
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const dx = config.diameter / nx;
  const dy = config.height / ny;
  const dz = config.diameter / nz;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const px = -radius + (x + 0.5) * dx;
    const pz = -radius + (z + 0.5) * dz;
    const id = (z * ny + y) * nx + x;
    const radial = Math.hypot(px, pz);
    if (radial > radius) { solid[id] = 1; solidFraction[id] = 255; continue; }
    const yMin = -halfHeight + y * dy;
    const yMax = yMin + dy;
    let porousFraction = 0;
    let obstacleFraction = 0;
    const porousContributions = new Map<number, number>();
    for (const [objectIndex, item] of objects.entries()) {
      const size = verticalSize(item);
      if (size <= 0) continue;
      const overlap = Math.min(yMax, item.y + size / 2) - Math.max(yMin, item.y - size / 2);
      if (overlap <= 0) continue;
      const coverage = item.role === 'porous'
        ? porousHorizontalCoverage(item, -radius + x * dx, -radius + z * dz, config, dx, dz)
        : horizontalCoverage(item, px, pz, config, dx, dz, true);
      if (coverage <= 0) continue;
      const verticalFraction = overlap / dy;
      if (item.role === 'porous') {
        const contribution = verticalFraction * coverage;
        porousFraction += contribution;
        porousContributions.set(objectIndex, (porousContributions.get(objectIndex) ?? 0) + contribution);
      } else obstacleFraction += verticalFraction * coverage;
    }
    if (porousFraction > 0) {
      porous[id] = Math.min(255, Math.round(porousFraction * 255));
      const entries = [...porousContributions.entries()].sort((a, b) => b[1] - a[1]).slice(0, OWNER_SLOTS);
      const total = entries.reduce((sum, entry) => sum + entry[1], 0);
      entries.forEach(([objectIndex, contribution], slot) => {
        owners[id * OWNER_SLOTS + slot] = objectIndex + 1;
        ownerFractions[id * OWNER_SLOTS + slot] = Math.max(1, Math.round(contribution / total * 255));
      });
    }
    if (obstacleFraction > 0) solidFraction[id] = Math.min(255, Math.round(obstacleFraction * 255));
  }
  return { nx, ny, nz, solid, porous, solidFraction, owners, ownerFractions, dx, dy, dz };
}

export function voxelizeFurnace(config: Config, nx = 28, ny = 40, nz = 28, arrangement = generateArrangement(config)): VoxelGrid {
  return voxelizeObjects(config, arrangement, nx, ny, nz);
}

function fraction(value: number, half: number, span: number): number {
  return Math.max(0, Math.min(1, (value + half) / span));
}

export function boundaryForRoute(route: Config['route'], config?: Config) {
  const base = route === 'bottom'
    ? { axis: 'y' as const, inletAt: 'min' as const, inletVelocity: 0.025 }
    : route === 'top'
      ? { axis: 'y' as const, inletAt: 'max' as const, inletVelocity: 0.025 }
      : { axis: 'x' as const, inletAt: 'min' as const, inletVelocity: 0.025 };
  if (!config) return base;
  const radius = config.diameter / 2;
  const halfHeight = config.height / 2;
  const inlet = portGeometry({ ...config, route }, 'inlet');
  const outlet = portGeometry({ ...config, route }, 'outlet');
  if (route === 'side') {
    return {
      ...base,
      inletA: fraction(inlet.y, halfHeight, config.height), inletB: fraction(inlet.z, radius, config.diameter),
      outletA: fraction(outlet.y, halfHeight, config.height), outletB: fraction(outlet.z, radius, config.diameter),
      inletRadiusA: inlet.halfY / config.height, inletRadiusB: inlet.halfZ / config.diameter,
      outletRadiusA: outlet.halfY / config.height, outletRadiusB: outlet.halfZ / config.diameter,
      rectangular: true,
    };
  }
  return {
    ...base,
    inletA: fraction(inlet.x, radius, config.diameter), inletB: fraction(inlet.z, radius, config.diameter),
    outletA: fraction(outlet.x, radius, config.diameter), outletB: fraction(outlet.z, radius, config.diameter),
    inletRadiusA: inlet.halfZ / config.diameter, inletRadiusB: inlet.halfZ / config.diameter,
    outletRadiusA: outlet.halfZ / config.diameter, outletRadiusB: outlet.halfZ / config.diameter,
  };
}

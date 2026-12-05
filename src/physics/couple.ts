import { layerCenter, layerCount, type Config, type LayerStats, type Simulation } from '../model.ts';
import type { ArrangementObject } from '../arrangement.ts';
import type { VoxelDensificationResult } from './densification.ts';
import { OWNER_SLOTS, type VoxelGrid } from './voxelize.ts';

function clampIndex(value: number, size: number): number {
  return Math.max(0, Math.min(size - 1, Math.floor(value)));
}

export function voxelIndexAt(config: Config, grid: VoxelGrid, x: number, y: number, z: number): number {
  const xi = clampIndex((x + config.diameter / 2) / grid.dx, grid.nx);
  const yi = clampIndex((y + config.height / 2) / grid.dy, grid.ny);
  const zi = clampIndex((z + config.diameter / 2) / grid.dz, grid.nz);
  return (zi * grid.ny + yi) * grid.nx + xi;
}


function layerStatsForFrame(config: Config, grid: VoxelGrid, densityFrame: Float32Array, arrangement?: ArrangementObject[]): LayerStats[] {
  const felt = arrangement?.map((item, objectIndex) => ({ item, objectIndex }))
    .filter(entry => entry.item.role === 'porous')
    .sort((a, b) => a.item.y - b.item.y) ?? [];
  const grouped: { y: number; thickness: number; members: number[] }[] = [];
  for (const { item, objectIndex } of felt) {
    const thickness = item.thickness ?? config.thickness;
    const existing = grouped.find(group => Math.abs(group.y - item.y) <= 1);
    if (existing) {
      existing.y = (existing.y * existing.members.length + item.y) / (existing.members.length + 1);
      existing.thickness = Math.max(existing.thickness, thickness);
      existing.members.push(objectIndex);
    } else grouped.push({ y: item.y, thickness, members: [objectIndex] });
  }
  const centers = grouped.length ? grouped.map(group => group.y) : Array.from({ length: layerCount(config) }, (_, layer) => layerCenter(config, layer));
  const thicknesses = grouped.length ? grouped.map(group => group.thickness) : centers.map(() => config.thickness);
  const objectLayer = new Map<number, number>();
  grouped.forEach((group, layer) => group.members.forEach(objectIndex => objectLayer.set(objectIndex, layer)));
  const stats = centers.map(() => ({ volume: 0, mass: 0, weighted: 0, mean: config.initialDensity, min: Infinity, max: -Infinity }));
  const voxelVolume = grid.dx * grid.dy * grid.dz / 1000;
  const storedInitialDensity = new Float32Array([config.initialDensity])[0];
  const accumulate = (layer: number, portion: number, density: number): void => {
    const stat = stats[layer];
    stat.volume += portion;
    stat.mass += (density - storedInitialDensity) * portion;
    stat.weighted += density * portion;
    stat.min = Math.min(stat.min, density);
    stat.max = Math.max(stat.max, density);
  };
  for (let z = 0; z < grid.nz; z++) for (let y = 0; y < grid.ny; y++) for (let x = 0; x < grid.nx; x++) {
    const id = (z * grid.ny + y) * grid.nx + x;
    const materialVolume = grid.porous[id] / 255 * voxelVolume;
    if (!materialVolume) continue;
    const density = densityFrame[id];
    const owned: [number, number][] = [];
    let ownedTotal = 0;
    for (let slot = 0; slot < OWNER_SLOTS; slot++) {
      const owner = grid.owners[id * OWNER_SLOTS + slot];
      const fraction = grid.ownerFractions[id * OWNER_SLOTS + slot] / 255;
      if (!owner || !fraction) continue;
      const layer = objectLayer.get(owner - 1);
      if (layer === undefined) continue;
      const existing = owned.find(entry => entry[0] === layer);
      if (existing) existing[1] += fraction;
      else owned.push([layer, fraction]);
      ownedTotal += fraction;
    }
    if (ownedTotal > 0) {
      owned.forEach(([layer, fraction]) => accumulate(layer, materialVolume * fraction / ownedTotal, density));
      continue;
    }
    const py = -config.height / 2 + (y + 0.5) * grid.dy;
    let nearest = 0;
    let distance = Infinity;
    centers.forEach((center, index) => {
      const next = Math.abs(py - center);
      if (next < distance) { distance = next; nearest = index; }
    });
    const yMin = -config.height / 2 + y * grid.dy;
    const yMax = yMin + grid.dy;
    const overlaps = centers.map((center, index) => Math.max(0,
      Math.min(yMax, center + thicknesses[index] / 2) - Math.max(yMin, center - thicknesses[index] / 2)));
    let overlapTotal = overlaps.reduce((sum, overlap) => sum + overlap, 0);
    if (overlapTotal <= 0) { overlaps[nearest] = 1; overlapTotal = 1; }
    overlaps.forEach((overlap, index) => {
      if (overlap > 0) accumulate(index, materialVolume * overlap / overlapTotal, density);
    });
  }
  return stats.map(stat => {
    if (stat.volume > 0) stat.mean = stat.weighted / stat.volume;
    else { stat.min = stat.mean; stat.max = stat.mean; }
    const { weighted, ...publicStat } = stat;
    return publicStat;
  });
}

// Project voxel-native fields back onto the existing display cells. This is an adapter layer:
// the authoritative deposition state is the voxel field; legacy cells remain only as scene geometry.
export function applyVoxelDensification(
  simulation: Simulation,
  config: Config,
  grid: VoxelGrid,
  voxel: VoxelDensificationResult,
  arrangement?: ArrangementObject[],
): Simulation {
  simulation.initialMass = voxel.initialMass;
  const inletFraction = config.gas === 'argon' ? 0 : config.fraction / 100;
  const indices = simulation.cells.map(cell => voxelIndexAt(config, grid, cell.x, cell.y, cell.z));
  simulation.frames.forEach((frame, frameIndex) => {
    const densityFrame = voxel.densityFrames[frameIndex];
    if (!densityFrame) return;
    indices.forEach((voxelIndex, cellIndex) => {
      frame.densities[cellIndex] = densityFrame[voxelIndex];
      frame.concentrations[cellIndex] = voxel.concentration[voxelIndex] * inletFraction;
    });
    frame.mean = voxel.mean[frameIndex];
    frame.uniformity = voxel.uniformity[frameIndex];
    frame.gain = voxel.gain[frameIndex];
    frame.porosity = voxel.porosity[frameIndex];
    frame.consumedCarbon = voxel.gain[frameIndex];
    frame.suppliedCarbon = voxel.suppliedCarbon[frameIndex];
    frame.layerStats = layerStatsForFrame(config, grid, densityFrame, arrangement);
  });
  return simulation;
}

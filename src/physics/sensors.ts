import { loadingHeight, type Config, type SensorReading } from '../model.ts';
import type { VoxelGrid } from './voxelize.ts';

function index(nx: number, ny: number, x: number, y: number, z: number): number {
  return (z * ny + y) * nx + x;
}

function deterministicNoise(seed: number): number {
  return Math.sin(seed * 12.9898) * 0.72 + Math.sin(seed * 78.233) * 0.28;
}

// Virtual measurements: position selects which voxel is sampled; accuracy creates a bounded,
// deterministic reading error. Sensor noise never alters the underlying physical fields.
export function createSensorReadings(config: Config, grid: VoxelGrid, velocity: Float32Array, concentration: Float32Array, temperature: Float32Array): SensorReading[] {
  if (config.sensorLayout === 'none') return [];
  const radius = config.diameter / 2;
  const positions: { label: string; x: number; y: number; z: number }[] = [];
  const loadHeight = loadingHeight(config);
  const wallYs = [-0.34, 0, 0.34].map(fraction => fraction * config.height);
  const loadYs = [-0.34, 0, 0.34].map(fraction => fraction * loadHeight);
  if (config.sensorLayout === 'wall' || config.sensorLayout === 'distributed') {
    wallYs.forEach((y, index) => positions.push({ label: '壁面' + (index + 1), x: radius * 0.78, y, z: 0 }));
  }
  if (config.sensorLayout === 'load' || config.sensorLayout === 'distributed') {
    loadYs.forEach((y, index) => positions.push({ label: '装填' + (index + 1), x: 0, y, z: 0 }));
  }
  if (config.sensorLayout === 'custom') {
    positions.push(
      { label: '自定义1', x: config.sensor1X, y: config.sensor1Y, z: config.sensor1Z },
      { label: '自定义2', x: config.sensor2X, y: config.sensor2Y, z: config.sensor2Z },
      { label: '自定义3', x: config.sensor3X, y: config.sensor3Y, z: config.sensor3Z },
    );
  }
  const readings: SensorReading[] = [];
  for (const [positionIndex, position] of positions.entries()) {
    const x = Math.max(0, Math.min(grid.nx - 1, Math.floor((position.x + radius) / grid.dx)));
    const y = Math.max(0, Math.min(grid.ny - 1, Math.floor((position.y + config.height / 2) / grid.dy)));
    const z = Math.max(0, Math.min(grid.nz - 1, Math.floor((position.z + radius) / grid.dz)));
    const id = index(grid.nx, grid.ny, x, y, z);
    const ux = velocity[id * 3];
    const uy = velocity[id * 3 + 1];
    const uz = velocity[id * 3 + 2];
    const values = [
      { quantity: 'temperature' as const, truth: temperature[id], unit: '°C', floor: 0.5 },
      { quantity: 'concentration' as const, truth: concentration[id] * config.fraction, unit: 'vol%', floor: 0.05 },
      { quantity: 'speed' as const, truth: Math.hypot(ux, uy, uz), unit: 'lattice', floor: 0.002 },
    ];
    values.forEach((value, quantityIndex) => {
      const uncertainty = Math.max(Math.abs(value.truth) * config.sensorAccuracy / 100, value.floor);
      const noise = deterministicNoise((positionIndex + 1) * 31 + quantityIndex * 7 + x + y * 3 + z * 5);
      readings.push({
        id: position.label + '-' + value.quantity,
        label: position.label,
        quantity: value.quantity,
        x: position.x,
        y: position.y,
        z: position.z,
        truth: value.truth,
        measured: Math.max(0, value.truth + noise * uncertainty),
        uncertainty,
        unit: value.unit,
      });
    });
  }
  return readings;
}

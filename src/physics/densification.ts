import { CLOSED_POROSITY_FRACTION, validateConfig, type Config } from '../model.ts';
import type { VoxelGrid } from './voxelize.ts';

export interface VoxelDensificationResult {
  densityFrames: Float32Array[];
  concentration: Float32Array;
  mean: number[];
  uniformity: number[];
  gain: number[];
  porosity: number[];
  suppliedCarbon: number[];
  times: number[];
  voxelVolume: number;
  initialMass: number;
}

// Reduced-order porous densification on the shared reactor grid. Density is the bulk density
// inside the felt material (g/cm³), while porous occupancy fractions determine the mass in each voxel.
// The kinetic scale is an uncalibrated engineering coefficient and must be fitted to experimental mass gain.
export function densifyVoxels(
  configInput: Config,
  grid: VoxelGrid,
  concentration: Float32Array,
  temperatureField?: Float32Array,
  onIteration?: (iteration: number, total: number) => void,
): VoxelDensificationResult {
  const config = validateConfig(configInput);
  const count = grid.nx * grid.ny * grid.nz;
  if (concentration.length !== count) throw new Error('组分场与网格尺寸不一致');
  const voxelVolume = grid.dx * grid.dy * grid.dz / 1000;
  const densities = new Float32Array(count);
  const materialVolumes = new Float32Array(count);
  const storedInitialDensity = new Float32Array([config.initialDensity])[0];
  let feltVolume = 0;
  for (let id = 0; id < count; id++) {
    const fraction = grid.porous[id] / 255;
    materialVolumes[id] = fraction * voxelVolume;
    feltVolume += materialVolumes[id];
    densities[id] = storedInitialDensity;
  }
  const initialMass = feltVolume * storedInitialDensity;
  const temperatureK = config.temperature + 273.15;
  const gasActivity = { methane: 1, propane: 1.6, argon: 0 }[config.gas];
  const carbonAtoms = config.gas === 'propane' ? 3 : 1;
  const carbonPerHour = config.flow * 60 * config.fraction / 100 * carbonAtoms * 12.011 / 22.414
    * (config.gas === 'argon' ? 0 : 1);
  const uniformActivation = Math.exp(-125000 / 8.314 * (1 / temperatureK - 1 / 1323.15));
  const carrierActivity = { nitrogen: 1, hydrogen: 0.76, argon: 0.94 }[config.carrier];
  const inletFraction = config.gas === 'argon' ? 0 : config.fraction / 100;
  const carrierFactor = 1 + (carrierActivity - 1) * (1 - inletFraction);
  // Reference point: 1050 °C, 35% methane, 10 kPa, 5 SLM. These factors are deliberate,
  // exposed reduced-order calibration knobs rather than fundamental kinetic constants.
  const humidityFactor = 1 / (1 + config.humidityPpm / 800);
  const kineticScale = config.kineticScale * 0.012 * uniformActivation * gasActivity * carrierFactor * humidityFactor
    * (config.fraction / 35) * (config.pressure / 10) * Math.sqrt(5 / config.flow);
  const densityFrames: Float32Array[] = [];
  const mean: number[] = [];
  const uniformity: number[] = [];
  const gainSeries: number[] = [];
  const porositySeries: number[] = [];
  const suppliedSeries: number[] = [];
  const times: number[] = [];
  const dt = config.hours / 600;
  let suppliedCarbon = 0;
  let depositedCarbon = 0;
  const initialPorosity = Math.max(0.02, 1 - config.initialDensity / config.fiberDensity);
  const pyrocarbonDensity = config.pyrocarbonDensity;

  const snapshot = (time: number): void => {
    densityFrames.push(new Float32Array(densities));
    let gain = 0;
    for (let id = 0; id < count; id++) gain += (densities[id] - storedInitialDensity) * materialVolumes[id];
    const meanDensity = feltVolume > 0 ? storedInitialDensity + gain / feltVolume : storedInitialDensity;
    let variance = 0;
    for (let id = 0; id < count; id++) {
      if (materialVolumes[id] > 0) variance += (densities[id] - meanDensity) ** 2 * materialVolumes[id];
    }
    variance /= Math.max(feltVolume, 1e-12);
    times.push(time);
    mean.push(meanDensity);
    uniformity.push(Math.max(0, 100 * (1 - Math.sqrt(variance) / Math.max(meanDensity, 1e-9))));
    gainSeries.push(gain);
    porositySeries.push(100 * Math.max(0, initialPorosity - (meanDensity - storedInitialDensity) / pyrocarbonDensity));
    suppliedSeries.push(suppliedCarbon);
  };

  snapshot(0);
  for (let step = 1; step <= 600; step++) {
    suppliedCarbon += carbonPerHour * dt;
    let potential = 0;
    const rates = new Float32Array(count);
    if (kineticScale > 0) {
      for (let id = 0; id < count; id++) {
        if (!materialVolumes[id] || grid.solid[id]) continue;
        const porosity = Math.max(0, initialPorosity - (densities[id] - storedInitialDensity) / pyrocarbonDensity);
        const surfaceFactor = (Math.max(0, porosity / initialPorosity) ** 0.67) * (4.5 / config.fiberRadiusUm);
        const localActivation = temperatureField
          ? Math.exp(-125000 / 8.314 * (1 / (temperatureField[id] + 273.15) - 1 / 1323.15)) / uniformActivation
          : 1;
        rates[id] = kineticScale * localActivation * Math.max(0, concentration[id]) * surfaceFactor;
        potential += rates[id] * materialVolumes[id] * dt;
      }
    }
    const carbonBudget = Math.max(0, suppliedCarbon - depositedCarbon);
    const scale = potential > carbonBudget && potential > 0 ? carbonBudget / potential : 1;
    for (let id = 0; id < count; id++) {
      if (!rates[id]) continue;
      const before = densities[id];
      densities[id] = Math.min(config.initialDensity + pyrocarbonDensity * Math.max(0, initialPorosity - CLOSED_POROSITY_FRACTION), densities[id] + rates[id] * scale * dt);
      depositedCarbon += (densities[id] - before) * materialVolumes[id];
    }
    if (step % 10 === 0) snapshot(step * dt);
    if (onIteration && (step % 20 === 0 || step === 600)) onIteration(step, 600);
  }
  return { densityFrames, concentration, mean, uniformity, gain: gainSeries, porosity: porositySeries,
    suppliedCarbon: suppliedSeries, times, voxelVolume, initialMass };
}

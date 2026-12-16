import type { Simulation, VoxelFields } from './model.ts';
import { sampleVoxelTrilinear } from './scene.ts';
import { stagePosition } from './stage-time.ts';
import { t } from './i18n.ts';

export const FIELD_LABELS = {
  get density() { return t('field.density'); },
  get porosity() { return t('field.porosity'); },
  get temperature() { return t('field.temperature'); },
  get pressure() { return t('field.pressure'); },
  get speed() { return t('field.speed'); },
  get deposition() { return t('field.deposition'); },
};
export type Scalar = keyof typeof FIELD_LABELS;
export type Point = [number, number, number];

function atTime(stages: Float32Array[] | undefined, times: number[] | undefined, hour: number, duration: number): Float32Array | undefined {
  if (!stages?.length) return undefined;
  if (stages.length === 1 || duration <= 0) return stages[0];
  const position = times?.length === stages.length
    ? stagePosition(times, hour)
    : Math.min(1, Math.max(0, hour / duration)) * (stages.length - 1);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const alpha = position - lower;
  if (alpha === 0) return stages[lower];
  return stages[lower].map((value, i) => value + alpha * (stages[upper][i] - value));
}

type ExportArray = { name: string; components?: number; values: Float32Array };
type FieldFrame = {
  grid: VoxelFields;
  fields: Partial<Record<Scalar, Float32Array>>;
  attributes: ExportArray[];
};

export function fieldFrame(sim: Simulation, hour: number): FieldFrame | undefined {
  const grid = sim.voxel;
  if (!grid) return undefined;
  const at = (stages: Float32Array[] | undefined) => atTime(stages, grid.stageTimes, hour, sim.config.hours);
  const attributes: ExportArray[] = [];
  const fields: FieldFrame['fields'] = {};
  const density = at(grid.densityFrames);
  const porosity = at(grid.porosityStages) ?? density?.map(rho => rho > 0
    ? 100 * Math.max(0.06, 1 - sim.config.initialDensity / sim.config.fiberDensity - (rho - sim.config.initialDensity) / sim.config.pyrocarbonDensity)
    : 100);
  const velocity = at(grid.velocityStages);
  const scalarArrays = [
    ['density', 'density_g_cm3', density],
    ['porosity', 'porosity_pct', porosity],
    ['temperature', 'temperature_C', at(grid.temperatureStages) ?? grid.temperature],
    ['pressure', 'gauge_pressure_Pa', at(grid.pressureStages)],
    ['speed', 'speed_m_s', at(grid.speedStages)],
    ['deposition', 'deposition_kg_m3_h', at(grid.depositionStages)],
  ] as const;
  for (const [key, name, values] of scalarArrays) {
    if (!values) continue;
    fields[key] = values;
    attributes.push({ name, values });
  }
  const extras = [
    ['precursor_pct', at(grid.c1Stages)], ['ethylene_pct', at(grid.c2Stages)], ['pah_pct', at(grid.c3Stages)],
    ['hydrogen_pct', at(grid.c4Stages)], ['acetylene_pct', at(grid.c5Stages)], ['Thiele', at(grid.thieleStages)],
    ['velocity_m_s', velocity, 3], ['heat_source_kW_m3', at(grid.emPowerStages)],
    ['magnetic_mT', at(grid.bMagStages)], ['current_density_A_m2', at(grid.jMagStages)],
    ['closed_pore_fraction', at(grid.poreClosedStages)],
  ] as const;
  for (const [name, values, components] of extras) {
    if (values) attributes.push({ name, values, components });
  }
  return { grid, fields, attributes };
}

export function probeField(frame: FieldFrame, key: Scalar, [x, y, z]: Point): number | null {
  const { nx, ny, nz, dx, dy } = frame.grid;
  const width = nx * dx;
  const height = ny * dy;
  const values = frame.fields[key];
  if (!values || Math.hypot(x, z) > width / 2 || Math.abs(y) > height / 2) return null;
  return sampleVoxelTrilinear(values, nx, ny, nz, width, height, x, y, z);
}

export function createVtu(sim: Simulation, hour: number): Blob | undefined {
  const frame = fieldFrame(sim, hour);
  if (!frame) return undefined;
  const { nx, ny, nz, dx, dy, dz } = frame.grid;
  const node = (x: number, y: number, z: number) => (z * (ny + 1) + y) * (nx + 1) + x;
  const points = [];
  for (let z = 0; z <= nz; z++) {
    for (let y = 0; y <= ny; y++) {
      for (let x = 0; x <= nx; x++) {
        points.push(`${(x - nx / 2) * dx / 1000} ${(y - ny / 2) * dy / 1000} ${(z - nz / 2) * dz / 1000}`);
      }
    }
  }
  const cells = [];
  const offsets = [];
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        cells.push([node(x,y,z), node(x+1,y,z), node(x+1,y+1,z), node(x,y+1,z),
          node(x,y,z+1), node(x+1,y,z+1), node(x+1,y+1,z+1), node(x,y+1,z+1)].join(' '));
        offsets.push(cells.length * 8);
      }
    }
  }
  const array = (type: string, name: string, components: number, content: string) =>
    `<DataArray type="${type}" Name="${name}" NumberOfComponents="${components}" format="ascii">${content}</DataArray>`;
  const data = frame.attributes.filter(item => item.values.length === cells.length * (item.components ?? 1));
  return new Blob([
    '<?xml version="1.0"?><VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid>',
    `<FieldData><DataArray type="Float64" Name="TimeValue" NumberOfTuples="1" format="ascii">${hour * 3600}</DataArray></FieldData>`,
    `<Piece NumberOfPoints="${points.length}" NumberOfCells="${cells.length}"><Points>`,
    array('Float64', 'points_m', 3, points.join('\n')), '</Points><Cells>',
    array('Int32', 'connectivity', 1, cells.join('\n')),
    array('Int32', 'offsets', 1, offsets.join(' ')),
    array('UInt8', 'types', 1, '12 '.repeat(cells.length)),
    '</Cells><CellData>',
    ...data.map(item => array('Float32', item.name, item.components ?? 1, item.values.join(' '))),
    '</CellData></Piece></UnstructuredGrid></VTKFile>',
  ], { type: 'application/xml' });
}

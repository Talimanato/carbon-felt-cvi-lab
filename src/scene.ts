import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import {
  DEFAULT,
  layerCenter,
  layerCount,
  loadingHeight,
  portGeometry,
  sensorPositions,
  type Cell,
  type Config,
  type FlowField,
  type Frame,
  type SensorReading,
  type Simulation,
  type Slice2DFieldSet,
  type VoxelFields,
} from './model.ts';
import type { ArrangementObject } from './arrangement.ts';
import { stagePosition } from './stage-time.ts';
import { closedPoreSurface, meshSection, velocityArrows } from './scene-diagnostics.ts';
import { createFeltPieces, createImportedFelt, type FieldPiece } from './scene-objects.ts';
import {
  createProceduralPbrTextures,
  sampleColormapColor,
  sampleColormapRgb,
  temperatureToBlackbodyColor,
  type ColormapName,
  type MaterialTextureSet,
} from './scene-textures.ts';
import { formatSensorLabel, t } from './i18n.ts';

export type ViewMode = 'density' | 'porosity' | 'temperature' | 'pressure' | 'species' | 'magnetic' | 'flow' | 'deposition';
export type DiagnosticOverlay = 'none' | 'mesh' | 'pore' | 'vectors';
export type SpeciesView = 'c1' | 'c2' | 'c3' | 'c4' | 'c5' | 'thiele';
export type EmView = 'b' | 'j' | 'q';
export type RenderStyle = 'scientific' | 'realistic';
export type SliceAxis = 'none' | 'xy' | 'zy' | 'xz';
export type CameraPreset = 'iso' | 'front' | 'top' | 'side';
export type SpatialPoint = { x: number; y: number; z: number };
export type PlacementSurface = { axis: keyof SpatialPoint; mm: number } | { wall: -1 | 1 };
type SpatialSelection = { target: 'object' | 'sensor' | 'inlet' | 'outlet'; id: string };

export interface ProbeReadout {
  clientX: number;
  clientY: number;
  xMm: number;
  yMm: number;
  zMm: number;
  activeLabel: string;
  activeValue: string;
  density?: number;
  porosity?: number;
  temperature?: number;
  pressure?: number;
  speed?: number;
  c1?: number;
  thiele?: number;
  bMag?: number;
  jMag?: number;
  emPower?: number;
}

export interface FieldRange {
  min: number;
  max: number;
  unit: string;
  label: string;
}

const SCALE = 1 / 600;

function drawLabelCanvas(canvas: HTMLCanvasElement, text: string, color: string): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = 'rgba(2, 132, 199, 0.48)';
  ctx.strokeRect(1, 1, canvas.width - 2, canvas.height - 2);
  ctx.fillStyle = color;
  ctx.font = '600 26px Inter, sans-serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
}

function makeLabelSprite(text: string, color = '#0f172a'): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256; canvas.height = 64;
  drawLabelCanvas(canvas, text, color);
  const texture = new THREE.CanvasTexture(canvas);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }));
  sprite.scale.set(0.13, 0.032, 1);
  sprite.renderOrder = 20;
  return sprite;
}

function updateLabelSprite(sprite: THREE.Sprite | null, text: string, color: string): void {
  if (!sprite) return;
  const texture = sprite.material.map;
  if (!(texture instanceof THREE.CanvasTexture)) return;
  const canvas = texture.image as HTMLCanvasElement | undefined;
  if (!canvas) return;
  drawLabelCanvas(canvas, text, color);
  texture.needsUpdate = true;
}

const WORKER_CELL_TEMP_BASE = 25;
const SLICE_TEX_W = 96;
const SLICE_TEX_H = 128;

function sampleQuantiles(
  arr: ArrayLike<number>,
  quantiles: number[],
  predicate?: (v: number) => boolean,
): number[] | null {
  const n = arr.length;
  if (n === 0) return null;
  const stride = Math.max(1, Math.floor(n / 4096));
  const buf: number[] = [];
  for (let i = 0; i < n; i += stride) {
    const v = arr[i];
    if (Number.isFinite(v) && (!predicate || predicate(v))) {
      buf.push(v);
    }
  }
  if (buf.length === 0) return null;
  buf.sort((a, b) => a - b);
  return quantiles.map(q => {
    const idx = Math.min(buf.length - 1, Math.max(0, Math.round(q * (buf.length - 1))));
    return buf[idx];
  });
}

export function temperatureBounds(voxel?: VoxelFields, frameIndex = 60): [number, number] {
  if (!voxel) return [25, 1300];
  const arr = voxel.temperatureStages?.length
    ? pickStageArray(voxel.temperatureStages, frameIndex)
    : voxel.temperature;
  if (!arr || arr.length === 0) return [25, 1300];

  // Focus range on heated reactor interior (>120 °C) so 27 °C inlet corner doesn't wash out gradients
  const hot = sampleQuantiles(arr, [0.04, 0.995], v => v > 120);
  if (hot) {
    const lo = Math.floor(hot[0] - 8);
    const hi = Math.ceil(Math.max(hot[1] + 2, lo + 25));
    return [lo, hi];
  }
  const all = sampleQuantiles(arr, [0.0, 1.0]);
  if (!all) return [25, 1300];
  if (all[1] - all[0] < 10) return [Math.max(20, Math.floor(all[0] - 20)), Math.ceil(all[1] + 20)];
  return [Math.floor(all[0]), Math.ceil(all[1])];
}

export function fieldBounds(
  simulation: Simulation | null,
  mode: ViewMode,
  speciesView: SpeciesView,
  frameIndex: number,
  emView: EmView = 'b',
): FieldRange {
  const cfg = simulation?.config ?? DEFAULT;
  const voxel = simulation?.voxel;
  if (voxel?.stageTimes?.length && cfg.schedule?.length) {
    const hour = Math.min(60, Math.max(0, frameIndex)) * cfg.hours / 60;
    frameIndex = 60 * stagePosition(voxel.stageTimes, hour) / Math.max(1, voxel.stageTimes.length - 1);
  }

  if (mode === 'density') {
    const arr = pickStageArray(voxel?.densityFrames, frameIndex);
    if (arr) {
      const q = sampleQuantiles(arr, [0.02, 0.97], v => v > 0.04);
      if (q) {
        const min = Math.max(0.08, Math.floor(q[0] * 100) / 100 - 0.01);
        const max = Math.max(min + 0.08, Math.ceil(q[1] * 100) / 100 + 0.02);
        return { min, max, unit: 'g/cm³', label: t('scene.bounds.density') };
      }
    }
    const start = Math.round(cfg.initialDensity * 100) / 100;
    return { min: Math.min(0.1, start), max: Math.max(start + 0.4, 1.2), unit: 'g/cm³', label: t('scene.bounds.density') };
  }

  if (mode === 'porosity') {
    const arr = pickStageArray(voxel?.porosityStages, frameIndex);
    if (arr) {
      const q = sampleQuantiles(arr, [0.03, 0.98], v => v > 1.0);
      if (q) {
        const min = Math.max(4, Math.floor(q[0]) - 1);
        const max = Math.min(95, Math.max(min + 6, Math.ceil(q[1]) + 1));
        return { min, max, unit: '%', label: t('scene.bounds.porosity') };
      }
    }
    return { min: 10, max: 92, unit: '%', label: t('scene.bounds.porosity') };
  }

  if (mode === 'temperature') {
    const [tMin, tMax] = temperatureBounds(voxel, frameIndex);
    return { min: tMin, max: tMax, unit: '°C', label: t('scene.bounds.temperature') };
  }

  if (mode === 'pressure') {
    const arr = pickStageArray(voxel?.pressureStages, frameIndex);
    if (arr) {
      const q = sampleQuantiles(arr, [0.0, 0.99]);
      if (q) {
        const minP = Math.min(0, q[0]);
        const maxP = Math.max(minP + 1e-4, q[1]);
        return { min: minP, max: maxP, unit: 'Pa', label: t('scene.bounds.pressure', { pressure: cfg.pressure }) };
      }
    }
    return { min: 0, max: 0.05, unit: 'Pa', label: t('scene.bounds.pressure', { pressure: cfg.pressure }) };
  }

  if (mode === 'species') {
    if (speciesView === 'thiele') {
      const thArr = pickStageArray(voxel?.thieleStages, frameIndex);
      let maxTh = 1.5;
      if (thArr) {
        const q = sampleQuantiles(thArr, [0.98], v => v > 0);
        if (q && q[0] > 0.05) maxTh = Math.min(8.0, Math.ceil(q[0] * 10) / 10);
      }
      return { min: 0, max: maxTh, unit: '', label: t('scene.bounds.thiele') };
    }
    const labels: Record<Exclude<SpeciesView, 'thiele'>, string> = {
      c1: t('scene.bounds.c1', { gas: cfg.gas }),
      c2: t('scene.bounds.c2'),
      c3: t('scene.bounds.c3'),
      c4: t('scene.bounds.c4'),
      c5: t('scene.bounds.c5'),
    };
    let maxV = speciesView === 'c1' ? Math.max(5, cfg.fraction) : 15;
    const stages =
      speciesView === 'c1'
        ? voxel?.c1Stages
        : speciesView === 'c2'
          ? voxel?.c2Stages
          : speciesView === 'c3'
            ? voxel?.c3Stages
            : speciesView === 'c4'
              ? voxel?.c4Stages
              : voxel?.c5Stages;
    const arr = pickStageArray(stages, frameIndex);
    if (arr) {
      const q = sampleQuantiles(arr, [0.98], v => v > 0);
      if (q && q[0] > 0.1) maxV = Math.max(0.5, Number((q[0] * 1.08).toFixed(2)));
    }
    return { min: 0, max: maxV, unit: '%', label: labels[speciesView] };
  }

  if (mode === 'magnetic') {
    if (cfg.heatingMode === 'resistance') {
      return { min: 0, max: 1, unit: 'mT', label: t('scene.bounds.emNone') };
    }
    if (emView === 'j') {
      const jArr = pickStageArray(voxel?.jMagStages, frameIndex);
      let maxJ = 2000;
      if (jArr) {
        const q = sampleQuantiles(jArr, [0.97], v => v > 0);
        if (q && q[0] > 1) maxJ = Math.ceil(q[0] * 1.05);
      }
      return { min: 0, max: maxJ, unit: 'A/m²', label: t('scene.bounds.emJ') };
    }
    if (emView === 'q') {
      const qArr = pickStageArray(voxel?.emPowerStages, frameIndex);
      let maxQ = 100;
      if (qArr) {
        const q = sampleQuantiles(qArr, [0.97], v => v > 0);
        if (q && q[0] > 0.1) maxQ = Math.ceil(q[0] * 1.05);
      }
      return { min: 0, max: maxQ, unit: 'kW/m³', label: t('scene.bounds.emQ') };
    }
    const bArr = pickStageArray(voxel?.bMagStages, frameIndex);
    let maxB = Math.max(0.1, voxel?.maxMagnetic ?? 4.0);
    if (bArr) {
      const q = sampleQuantiles(bArr, [0.98], v => v > 0);
      if (q && q[0] > 0.01) maxB = Number((q[0] * 1.05).toFixed(2));
    }
    return { min: 0, max: maxB, unit: 'mT', label: t('scene.bounds.emB') };
  }

  if (mode === 'deposition') {
    const values = pickStageArray(voxel?.depositionStages, frameIndex);
    const max = (values && sampleQuantiles(values, [0.98], v => v > 0)?.[0]) || 1;
    return { min: 0, max, unit: 'kg/m³/h', label: t('scene.bounds.deposition') };
  }

  // flow
  const spdArr = pickStageArray(voxel?.speedStages, frameIndex);
  let maxSpd = 0.15;
  if (spdArr) {
    const q = sampleQuantiles(spdArr, [0.97], v => v > 1e-6);
    if (q && q[0] > 1e-4) maxSpd = q[0];
  } else if (simulation?.flow?.velocity?.length) {
    const v = simulation.flow.velocity;
    let m = 0;
    for (let i = 0; i < v.length; i += 3) {
      const s = Math.hypot(v[i], v[i + 1], v[i + 2]);
      if (s > m) m = s;
    }
    if (m > 0.001) maxSpd = m;
  }
  return { min: 0, max: Number(maxSpd.toFixed(4)), unit: 'm/s', label: t('scene.bounds.flow') };
}

function pickStageArray(stages: Float32Array[] | undefined, frameIndex: number): Float32Array | undefined {
  if (!stages || stages.length === 0) return undefined;
  const idx = Math.min(stages.length - 1, Math.max(0, Math.round((frameIndex / 60) * (stages.length - 1))));
  return stages[idx];
}

function interpolateStageValue(
  stages: Float32Array[] | undefined,
  frameIndex: number,
  sampleFn: (arr: Float32Array) => number,
  fallback = 0,
): number {
  if (!stages || stages.length === 0) return fallback;
  if (stages.length === 1) return sampleFn(stages[0]);
  const pos = (Math.min(60, Math.max(0, frameIndex)) / 60) * (stages.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(stages.length - 1, lo + 1);
  const alpha = pos - lo;
  const vLo = sampleFn(stages[lo]);
  if (lo === hi || alpha <= 1e-4) return vLo;
  const vHi = sampleFn(stages[hi]);
  return vLo * (1 - alpha) + vHi * alpha;
}

export function sampleVoxelTrilinear(
  arr: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  widthMm: number,
  heightMm: number,
  xMm: number,
  yMm: number,
  zMm: number,
  positiveSupportOnly = false,
): number {
  if (arr.length < nx * ny * nz || nx <= 0 || ny <= 0 || nz <= 0 || widthMm <= 0 || heightMm <= 0) return 0;
  const dx = widthMm / nx;
  const dy = heightMm / ny;
  const dz = widthMm / nz;

  const fx = Math.max(0, Math.min(nx - 1, (xMm + widthMm * 0.5) / dx - 0.5));
  const fy = Math.max(0, Math.min(ny - 1, (yMm + heightMm * 0.5) / dy - 0.5));
  const fz = Math.max(0, Math.min(nz - 1, (zMm + widthMm * 0.5) / dz - 0.5));
  if (!Number.isFinite(fx) || !Number.isFinite(fy) || !Number.isFinite(fz)) return 0;

  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const iz0 = Math.floor(fz);
  const ix1 = Math.min(nx - 1, ix0 + 1);
  const iy1 = Math.min(ny - 1, iy0 + 1);
  const iz1 = Math.min(nz - 1, iz0 + 1);

  const tx = fx - ix0;
  const ty = fy - iy0;
  const tz = fz - iz0;

  const at = (ix: number, iy: number, iz: number) => {
    const v = arr[(iz * ny + iy) * nx + ix];
    return Number.isFinite(v) ? v : 0;
  };
  const blend = (read: typeof at) => {
    const c00 = read(ix0, iy0, iz0) * (1 - tx) + read(ix1, iy0, iz0) * tx;
    const c10 = read(ix0, iy1, iz0) * (1 - tx) + read(ix1, iy1, iz0) * tx;
    const c01 = read(ix0, iy0, iz1) * (1 - tx) + read(ix1, iy0, iz1) * tx;
    const c11 = read(ix0, iy1, iz1) * (1 - tx) + read(ix1, iy1, iz1) * tx;
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz;
  };
  const result = blend(at);
  if (!positiveSupportOnly || result === 0) return result;
  // Density and porosity are strictly positive in felt. Gas zeros on a
  // surface stencil must not dilute a point picked on the felt itself.
  const support = blend((x, y, z) => Number(at(x, y, z) > 0));
  return support > 1e-8 ? result / support : 0;
}

function sampleVelocityTrilinear(
  arr: Float32Array | number[],
  nx: number,
  ny: number,
  nz: number,
  widthM: number,
  heightM: number,
  xM: number,
  yM: number,
  zM: number,
): [number, number, number] {
  if (arr.length < nx * ny * nz * 3 || nx <= 0 || ny <= 0 || nz <= 0 || widthM <= 0 || heightM <= 0) return [0, 0, 0];
  const dx = widthM / nx;
  const dy = heightM / ny;
  const dz = widthM / nz;

  const fx = Math.max(0, Math.min(nx - 1.0001, (xM + widthM * 0.5) / dx - 0.5));
  const fy = Math.max(0, Math.min(ny - 1.0001, (yM + heightM * 0.5) / dy - 0.5));
  const fz = Math.max(0, Math.min(nz - 1.0001, (zM + widthM * 0.5) / dz - 0.5));
  if (!Number.isFinite(fx) || !Number.isFinite(fy) || !Number.isFinite(fz)) return [0, 0, 0];

  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const iz0 = Math.floor(fz);
  const ix1 = Math.min(nx - 1, ix0 + 1);
  const iy1 = Math.min(ny - 1, iy0 + 1);
  const iz1 = Math.min(nz - 1, iz0 + 1);

  const tx = fx - ix0;
  const ty = fy - iy0;
  const tz = fz - iz0;

  const sampleComp = (comp: number) => {
    const at = (ix: number, iy: number, iz: number) => {
      const v = arr[((iz * ny + iy) * nx + ix) * 3 + comp] ?? 0;
      return Number.isFinite(v) ? v : 0;
    };
    const c00 = at(ix0, iy0, iz0) * (1 - tx) + at(ix1, iy0, iz0) * tx;
    const c10 = at(ix0, iy1, iz0) * (1 - tx) + at(ix1, iy1, iz0) * tx;
    const c01 = at(ix0, iy0, iz1) * (1 - tx) + at(ix1, iy0, iz1) * tx;
    const c11 = at(ix0, iy1, iz1) * (1 - tx) + at(ix1, iy1, iz1) * tx;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    const result = c0 * (1 - tz) + c1 * tz;
    return Number.isFinite(result) ? result : 0;
  };

  return [sampleComp(0), sampleComp(1), sampleComp(2)];
}

function sampleSliceBilinear(
  arr: Float32Array,
  nx: number,
  ny: number,
  uNorm: number,
  vNorm: number,
): number {
  if (arr.length < nx * ny || nx <= 0 || ny <= 0) return 0;
  const fx = Math.max(0, Math.min(nx - 1.0001, uNorm * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1.0001, vNorm * (ny - 1)));
  if (!Number.isFinite(fx) || !Number.isFinite(fy)) return 0;
  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const ix1 = Math.min(nx - 1, ix0 + 1);
  const iy1 = Math.min(ny - 1, iy0 + 1);
  const tx = fx - ix0;
  const ty = fy - iy0;
  const safe = (v: number) => (Number.isFinite(v) ? v : 0);
  const a00 = safe(arr[iy0 * nx + ix0]);
  const a10 = safe(arr[iy0 * nx + ix1]);
  const a01 = safe(arr[iy1 * nx + ix0]);
  const a11 = safe(arr[iy1 * nx + ix1]);
  const result = (a00 * (1 - tx) + a10 * tx) * (1 - ty) + (a01 * (1 - tx) + a11 * tx) * ty;
  return Number.isFinite(result) ? result : 0;
}

function hash01(seed: number): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

export class FurnaceScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly composer: EffectComposer | null = null;
  private readonly bloomPass: UnrealBloomPass | null = null;
  private readonly pmrem: THREE.PMREMGenerator;
  private envTex: THREE.Texture;
  private readonly textures: MaterialTextureSet;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly observer: ResizeObserver;

  private readonly furnaceGroup = new THREE.Group();
  private readonly shellGroup = new THREE.Group();
  private readonly hardwareGroup = new THREE.Group();
  private readonly copperGroup = new THREE.Group();
  private readonly porousGroup = new THREE.Group();
  private readonly sliceGroup = new THREE.Group();
  private readonly flowGroup = new THREE.Group();
  private readonly emFieldGroup = new THREE.Group();
  private readonly sensorGroup = new THREE.Group();
  private readonly diagnosticGroup = new THREE.Group();
  private diagnosticOverlay: DiagnosticOverlay = 'none';
  private diagnosticKey: string | number | Float32Array | undefined;

  private readonly clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
  private readonly clipMaterials: THREE.Material[] = [];

  private readonly vesselWallMat: THREE.MeshStandardMaterial;
  private readonly insulationMat: THREE.MeshStandardMaterial;
  private readonly susceptorMat: THREE.MeshStandardMaterial;
  private readonly fixtureMat: THREE.MeshStandardMaterial;
  private readonly copperMat: THREE.MeshStandardMaterial;
  private readonly steelMat: THREE.MeshStandardMaterial;
  private readonly ceramicMat: THREE.MeshStandardMaterial;
  private readonly heaterMat: THREE.MeshStandardMaterial;
  private readonly feltBaseMat: THREE.MeshStandardMaterial;

  private pieces: FieldPiece[] = [];
  private solidMeshes: THREE.Mesh[] = [];
  private heaterMeshes: THREE.Mesh[] = [];
  private selectedId = '';
  private cutaway = false;
  private renderStyle: RenderStyle = 'scientific';
  private speciesView: SpeciesView = 'c1';
  private emView: EmView = 'b';
  private colormap: ColormapName = 'viridis';
  private sliceAxis: SliceAxis = 'none';
  private sliceOffset = 0; // -1..1
  private streamlinesVisible = true;
  private sensorsVisible = true;
  private copperVisible = true;

  private config: Config = { ...DEFAULT };
  private simulation: Simulation | null = null;
  private lastFrame: Frame | null = null;
  private lastMode: ViewMode = 'density';
  private lastFrameIndex = 60;
  private get stageFrameIndex(): number {
    const times = this.simulation?.voxel?.stageTimes;
    return times?.length && this.simulation?.config.schedule?.length && this.lastFrame
      ? 60 * stagePosition(times, this.lastFrame.time) / Math.max(1, times.length - 1)
      : this.lastFrameIndex;
  }

  // Dynamic slice plane
  private sliceMesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial> | null = null;
  private sliceBorder: THREE.LineLoop | null = null;
  private sliceDataTex: THREE.DataTexture | null = null;
  private readonly sliceBytes = new Uint8Array(SLICE_TEX_W * SLICE_TEX_H * 4);

  // Flow plumes, velocity cones & streamlines
  private flowField: FlowField | undefined;
  private tracerMesh: THREE.InstancedMesh<THREE.ConeGeometry, THREE.MeshBasicMaterial> | null = null;
  private tracerPositions = new Float32Array(0);
  private tracerAges = new Float32Array(0);
  private tracerMaxAges = new Float32Array(0);
  private tracerSeeds = new Float32Array(0);
  private tracerAdvectScale = 2.2;
  private tracerCharSpeed = 0.04;
  private streamlineLines: THREE.Line[] = [];
  private sensorList: SensorReading[] = [];
  private inletLabelSprite: THREE.Sprite | null = null;
  private outletLabelSprite: THREE.Sprite | null = null;
  private sensorLabelSprites: Array<{ sprite: THREE.Sprite; rawLabel: string }> = [];

  // Interactive 3D raycast point probe & context-loss handlers
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private probeHandler: ((r: ProbeReadout | null) => void) | null = null;
  private placement: { surface: PlacementSurface; apply: (point: SpatialPoint | null) => void } | null = null;
  private spatialSelectionHandler?: (selection: SpatialSelection | null) => void;
  private readonly transformControls: TransformControls;
  private readonly gizmoAnchor = new THREE.Object3D();
  private gizmoDragging = false;
  private suppressNextClick = false;
  private gizmoDragHandler?: (point: SpatialPoint) => void;
  private gizmoCommitHandler?: (point: SpatialPoint) => void;
  private selectedSensorId = '';
  private pointerStart: { x: number; y: number } | null = null;
  private pointerDown = false;
  private lastProbeTime = 0;
  private contextLostHandler?: () => void;
  private contextRestoredHandler?: () => void;
  private readonly onPointerDownDom = (event: PointerEvent) => {
    this.pointerDown = true;
    this.pointerStart = event.isPrimary && event.button === 0 ? { x: event.clientX, y: event.clientY } : null;
  };
  private readonly onPointerUpDom = (event: PointerEvent) => {
    this.pointerDown = false;
    const start = this.pointerStart;
    this.pointerStart = null;
    if (this.suppressNextClick) {
      this.suppressNextClick = false;
      return;
    }
    if (this.gizmoDragging || this.transformControls.axis !== null) return;
    if (!start || Math.hypot(start.x - event.clientX, start.y - event.clientY) > 6
      || !this.setPointerRay(event.clientX, event.clientY)) return;
    if (this.placement) {
      this.placement.apply(this.placementPoint(this.placement.surface));
      return;
    }
    if (!this.spatialSelectionHandler) return;
    const targets = [this.porousGroup, this.hardwareGroup, this.sensorGroup, this.shellGroup].filter(group => group.visible)
      .flatMap(group => group.children.filter(item => item.visible && item.userData.spatialSelection));
    const hits = this.raycaster.intersectObjects(targets, false);
    // Sensor labels render over geometry, so the visible label takes priority over mesh hits.
    const hit = hits.find(({ object }) => object instanceof THREE.Sprite)
      ?? hits.find(({ object, point }) => !this.cutaway || object.parent === this.shellGroup
        || this.clipPlane.distanceToPoint(point) >= 0);
    if (hit) this.spatialSelectionHandler(hit.object.userData.spatialSelection as SpatialSelection);
    else this.spatialSelectionHandler(null);
  };
  private readonly onPointerLeaveDom = () => {
    this.pointerDown = false;
    this.pointerStart = null;
    this.probeHandler?.(null);
  };
  private readonly onPointerMoveDom = (ev: PointerEvent) => {
    this.handlePointerMove(ev);
  };
  private readonly onContextLostDom = (ev: Event) => {
    ev.preventDefault();
    this.contextLostHandler?.();
  };
  private readonly onContextRestoredDom = () => {
    try {
      const prevEnv = this.envTex;
      const roomEnv = new RoomEnvironment();
      this.envTex = this.pmrem.fromScene(roomEnv, 0.035).texture;
      roomEnv.dispose();
      this.scene.environment = this.envTex;
      prevEnv.dispose();
      this.textures.feltRoughness.needsUpdate = true;
      this.textures.feltBump.needsUpdate = true;
      this.textures.brushedMetalRoughness.needsUpdate = true;
      this.textures.graphiteRoughness.needsUpdate = true;
      if (this.sliceDataTex) this.sliceDataTex.needsUpdate = true;
      this.resize();
    } catch {
      /* Fallback to standard WebGL recovery if PMREM rebuild fails */
    }
    this.renderer.shadowMap.needsUpdate = true;
    this.requestRender();
    this.contextRestoredHandler?.();
  };

  private animationId = 0;
  private timerId = 0;
  private lastTickTime = performance.now();
  private lastRenderTime = 0;
  private needsRender = true;
  private readonly isSoftwareGl: boolean;
  private disposed = false;
  private readonly container: HTMLElement;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    const gl = this.renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    this.isSoftwareGl =
      (typeof navigator !== 'undefined' && Boolean(navigator.webdriver)) ||
      /swiftshader|llvmpipe|software|mesa|basic render|subzero/i.test(String(rendererStr ?? ''));

    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.localClippingEnabled = true;

    container.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color('#eaf0f6');
    this.scene.fog = new THREE.FogExp2('#eaf0f6', 0.045);

    this.camera = new THREE.PerspectiveCamera(
      36,
      (container.clientWidth || 800) / Math.max(container.clientHeight || 600, 1),
      0.08,
      40,
    );
    const initialRadius = (this.config.diameter / 2) * SCALE;
    const initialSpan = Math.max(initialRadius * 2.4, this.config.height * SCALE * 1.45, 1.4);
    this.camera.position.set(initialSpan * 1.15, initialSpan * 0.58, initialSpan * 1.42);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 0.65;
    this.controls.maxDistance = 6.5;
    this.controls.target.set(0, 0, 0);
    this.controls.addEventListener('change', () => {
      this.requestRender();
    });

    this.scene.add(this.gizmoAnchor);
    this.transformControls = new TransformControls(this.camera, this.renderer.domElement);
    this.transformControls.setMode('translate');
    this.transformControls.setSize(0.9);
    this.transformControls.setTranslationSnap(1 * SCALE);
    this.transformControls.enabled = false;
    const gizmoHelper = this.transformControls.getHelper();
    gizmoHelper.visible = false;
    this.scene.add(gizmoHelper);
    this.transformControls.addEventListener('dragging-changed', (event) => {
      const dragging = Boolean((event as { value?: unknown }).value);
      this.gizmoDragging = dragging;
      this.controls.enabled = !dragging;
      if (!dragging) {
        this.suppressNextClick = true;
        this.gizmoCommitHandler?.(this.gizmoWorldMm());
      }
      this.requestRender();
    });
    this.transformControls.addEventListener('objectChange', () => {
      if (this.gizmoDragging) {
        this.gizmoDragHandler?.(this.gizmoWorldMm());
      }
      this.requestRender();
    });
    this.transformControls.addEventListener('change', () => {
      this.requestRender();
    });

    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.onPointerDownDom);
    dom.addEventListener('pointerup', this.onPointerUpDom);
    dom.addEventListener('pointerleave', this.onPointerLeaveDom);
    dom.addEventListener('pointermove', this.onPointerMoveDom);
    dom.addEventListener('webglcontextlost', this.onContextLostDom);
    dom.addEventListener('webglcontextrestored', this.onContextRestoredDom);

    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envTex = this.pmrem.fromScene(roomEnv, 0.035).texture;
    roomEnv.dispose();
    this.scene.environment = this.envTex;
    this.scene.environmentIntensity = 0.85;

    this.textures = createProceduralPbrTextures();

    const hemi = new THREE.HemisphereLight('#ffffff', '#cbd5e1', 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight('#ffffff', 1.45);
    key.position.set(2.4, 3.4, 2.6);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 10;
    key.shadow.camera.left = -1.6;
    key.shadow.camera.right = 1.6;
    key.shadow.camera.top = 1.6;
    key.shadow.camera.bottom = -1.6;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight('#38bdf8', 0.45);
    rim.position.set(-2.5, 1.2, -2.0);
    this.scene.add(rim);

    if (!this.isSoftwareGl) {
      try {
        const w = Math.max(container.clientWidth || 800, 1);
        const h = Math.max(container.clientHeight || 600, 1);
        const composer = new EffectComposer(this.renderer);
        composer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        composer.setSize(w, h);
        composer.addPass(new RenderPass(this.scene, this.camera));
        const bloom = new UnrealBloomPass(new THREE.Vector2(w, h), 0.12, 0.35, 0.94);
        composer.addPass(bloom);
        composer.addPass(new OutputPass());
        this.composer = composer;
        this.bloomPass = bloom;
      } catch {
        this.composer = null;
        this.bloomPass = null;
      }
    }

    this.vesselWallMat = new THREE.MeshStandardMaterial({
      color: '#64748b',
      metalness: 0.85,
      roughness: 0.30,
      roughnessMap: this.textures.brushedMetalRoughness,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.insulationMat = new THREE.MeshStandardMaterial({
      color: '#475569',
      metalness: 0.08,
      roughness: 0.88,
      roughnessMap: this.textures.graphiteRoughness,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.susceptorMat = new THREE.MeshStandardMaterial({
      color: '#343a44',
      metalness: 0.26,
      roughness: 0.62,
      roughnessMap: this.textures.graphiteRoughness,
      emissive: new THREE.Color('#000000'),
      emissiveIntensity: 0,
      side: THREE.DoubleSide,
    });

    this.fixtureMat = new THREE.MeshStandardMaterial({
      color: '#465060',
      metalness: 0.28,
      roughness: 0.56,
      roughnessMap: this.textures.graphiteRoughness,
      side: THREE.DoubleSide,
    });

    this.copperMat = new THREE.MeshStandardMaterial({
      color: '#cc7845',
      metalness: 0.94,
      roughness: 0.22,
      roughnessMap: this.textures.brushedMetalRoughness,
    });

    this.steelMat = new THREE.MeshStandardMaterial({
      color: '#8e9cad',
      metalness: 0.92,
      roughness: 0.26,
      roughnessMap: this.textures.brushedMetalRoughness,
    });

    this.ceramicMat = new THREE.MeshStandardMaterial({
      color: '#e8e4da',
      metalness: 0.02,
      roughness: 0.42,
    });

    this.heaterMat = new THREE.MeshStandardMaterial({
      color: '#323740',
      metalness: 0.28,
      roughness: 0.54,
      roughnessMap: this.textures.graphiteRoughness,
      emissive: new THREE.Color('#ff6a18'),
      emissiveIntensity: 0.35,
    });

    this.feltBaseMat = new THREE.MeshStandardMaterial({
      color: '#ffffff',
      roughness: 0.82,
      metalness: 0.08,
      roughnessMap: this.textures.feltRoughness,
      bumpMap: this.textures.feltBump,
      bumpScale: 0.004,
      side: THREE.DoubleSide,
    });

    this.clipMaterials.push(this.vesselWallMat, this.insulationMat, this.susceptorMat, this.fixtureMat);

    this.furnaceGroup.add(
      this.shellGroup,
      this.hardwareGroup,
      this.copperGroup,
      this.porousGroup,
      this.sliceGroup,
      this.flowGroup,
      this.emFieldGroup,
      this.sensorGroup,
      this.diagnosticGroup,
    );
    this.scene.add(this.furnaceGroup);

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(container);
    if (this.isSoftwareGl) {
      this.requestRender();
    } else {
      this.tick();
    }
  }

  private resize(): void {
    if (this.disposed) return;
    if (this.container.clientWidth <= 0 || this.container.clientHeight <= 0) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.composer?.setSize(width, height);
    this.bloomPass?.resolution.set(width, height);
    this.requestRender();
  }

  private renderSceneSafe(): void {
    if (this.composer) {
      try {
        this.composer.render();
        return;
      } catch {
        // Fallback to direct renderer if postprocessing target fails
      }
    }
    this.renderer.render(this.scene, this.camera);
  }

  private requestRender(): void {
    this.needsRender = true;
    if (this.disposed) return;
    if (this.isSoftwareGl && this.animationId === 0) {
      this.animationId = requestAnimationFrame(this.renderOnce);
    }
  }

  private renderOnce = (): void => {
    this.animationId = 0;
    if (this.disposed) return;
    try {
      this.controls.update();
      this.needsRender = false;
      this.lastRenderTime = performance.now();
      this.renderSceneSafe();
    } catch {
      /* Prevent single-frame render error from breaking UI */
    }
  };

  private tick = (): void => {
    if (this.disposed) return;
    try {
      const now = performance.now();
      const dt = Math.min(0.08, Math.max(0.008, (now - this.lastTickTime) / 1000));
      this.lastTickTime = now;

      if (this.controls.update()) {
        this.needsRender = true;
      }

      const hasTracers = Boolean(this.flowGroup.visible && this.tracerMesh && this.tracerMesh.count > 0);
      if (hasTracers && now - this.lastRenderTime >= 28) {
        this.stepTracers(dt);
        this.needsRender = true;
      }

      if (this.needsRender) {
        this.needsRender = false;
        this.lastRenderTime = now;
        this.renderSceneSafe();
      }
    } catch {
      /* Keep animation loop alive across transient WebGL errors */
    } finally {
      if (!this.disposed) {
        this.animationId = requestAnimationFrame(this.tick);
      }
    }
  };

  reset(): void {
    this.setCameraPreset('iso');
  }

  setCameraPreset(preset: CameraPreset, side: -1 | 1 = 1): void {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const span = Math.max(r * 2.4, h * 1.45, 1.4);
    if (preset === 'front') {
      this.camera.position.set(0, span * 0.08, span * 1.85);
    } else if (preset === 'top') {
      this.camera.position.set(0.001, span * 2.05, span * 0.22);
    } else if (preset === 'side') {
      this.camera.position.set(side * span * 1.85, span * 0.08, 0);
    } else {
      this.camera.position.set(span * 1.15, span * 0.58, span * 1.42);
    }
    this.controls.target.set(0, 0, 0);
    this.controls.update();
    this.requestRender();
  }

  setProbeHandler(cb: ((r: ProbeReadout | null) => void) | null): void {
    this.probeHandler = cb;
    if (!cb) return;
  }

  setSpatialSelectionHandler(handler: (selection: SpatialSelection | null) => void): void {
    this.spatialSelectionHandler = handler;
  }

  setPlacement(surface: PlacementSurface | null, apply: (point: SpatialPoint | null) => void): void {
    this.placement = surface ? { surface, apply } : null;
    this.renderer.domElement.classList.toggle('placing', Boolean(surface));
    this.probeHandler?.(null);
  }

  private placementPoint(surface: PlacementSurface): SpatialPoint | null {
    const ray = this.raycaster.ray;
    const point = new THREE.Vector3();
    const radius = this.config.diameter / 2 * SCALE;
    const halfHeight = this.config.height / 2 * SCALE;
    if ('axis' in surface) {
      const normal = new THREE.Vector3();
      normal[surface.axis] = 1;
      if (!ray.intersectPlane(new THREE.Plane(normal, -surface.mm * SCALE), point)) return null;
    } else {
      const { origin, direction } = ray;
      const a = direction.x ** 2 + direction.z ** 2;
      const b = origin.x * direction.x + origin.z * direction.z;
      const c = origin.x ** 2 + origin.z ** 2 - radius ** 2;
      const discriminant = b ** 2 - a * c;
      if (a < 1e-12 || discriminant < 0) return null;
      const root = Math.sqrt(discriminant);
      for (const distance of [(-b - root) / a, (-b + root) / a]) {
        ray.at(distance, point);
        if (distance >= 0 && point.x * surface.wall > 0 && Math.abs(point.y) <= halfHeight) {
          return { x: point.x / SCALE, y: point.y / SCALE, z: point.z / SCALE };
        }
      }
      return null;
    }
    if (Math.hypot(point.x, point.z) > radius + 1e-8 || Math.abs(point.y) > halfHeight + 1e-8) return null;
    return { x: point.x / SCALE, y: point.y / SCALE, z: point.z / SCALE };
  }

  private setPointerRay(x: number, y: number): boolean {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    this.pointerNdc.x = ((x - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((y - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    return true;
  }

  setContextHandlers(onLost?: () => void, onRestored?: () => void): void {
    this.contextLostHandler = onLost;
    this.contextRestoredHandler = onRestored;
  }

  private handlePointerMove(ev: PointerEvent): void {
    if (this.gizmoDragging || this.transformControls.axis !== null) {
      this.probeHandler?.(null);
      return;
    }
    if (this.disposed || this.pointerDown || this.placement || !this.probeHandler || !this.simulation?.voxel) return;
    const now = performance.now();
    if (now - this.lastProbeTime < 60) return;
    this.lastProbeTime = now;

    if (!this.setPointerRay(ev.clientX, ev.clientY)) return;

    const targets: THREE.Object3D[] = [];
    if (this.sliceMesh && this.sliceMesh.visible) targets.push(this.sliceMesh);
    for (const p of this.pieces) targets.push(p.mesh);
    if (targets.length === 0) {
      this.probeHandler(null);
      return;
    }

    const hits = this.raycaster.intersectObjects(targets, false);
    if (hits.length === 0) {
      this.probeHandler(null);
      return;
    }

    const pt = hits[0].point;
    const xMm = pt.x / SCALE;
    const yMm = pt.y / SCALE;
    const zMm = pt.z / SCALE;

    const sim = this.simulation;
    const voxel = sim?.voxel;
    if (!sim || !voxel) return;
    const range = fieldBounds(sim, this.lastMode, this.speciesView, this.lastFrameIndex, this.emView);
    const dummyPiece = this.pieces[0];
    const activeNum = dummyPiece
      ? this.sampleFieldAtPoint(this.lastMode, xMm, yMm, zMm, range)
      : range.min;

    const density = dummyPiece ? this.sampleFieldAtPoint('density', xMm, yMm, zMm, range) : undefined;
    const porosity = dummyPiece ? this.sampleFieldAtPoint('porosity', xMm, yMm, zMm, range) : undefined;
    const temperature = dummyPiece ? this.sampleFieldAtPoint('temperature', xMm, yMm, zMm, range) : undefined;
    const pressure = dummyPiece && voxel?.pressureStages?.length
      ? this.sampleFieldAtPoint('pressure', xMm, yMm, zMm, range) : undefined;
    const speed = dummyPiece ? this.sampleFieldAtPoint('flow', xMm, yMm, zMm, range) : undefined;
    const cfg = sim.config ?? this.config;
    const c1 = voxel.c1Stages?.length
      ? interpolateStageValue(
          voxel.c1Stages,
          this.stageFrameIndex,
          a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, cfg.diameter, cfg.height, xMm, yMm, zMm),
          0,
        )
      : undefined;
    const thiele = voxel.thieleStages?.length
      ? interpolateStageValue(
          voxel.thieleStages,
          this.stageFrameIndex,
          a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, cfg.diameter, cfg.height, xMm, yMm, zMm),
          0,
        )
      : undefined;

    let bMag: number | undefined;
    let jMag: number | undefined;
    let emPower: number | undefined;
    if (cfg.heatingMode !== 'resistance') {
      bMag = voxel.bMagStages?.length
        ? interpolateStageValue(voxel.bMagStages, this.stageFrameIndex, a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, cfg.diameter, cfg.height, xMm, yMm, zMm), 0)
        : undefined;
      jMag = voxel.jMagStages?.length
        ? interpolateStageValue(voxel.jMagStages, this.stageFrameIndex, a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, cfg.diameter, cfg.height, xMm, yMm, zMm), 0)
        : undefined;
      emPower = voxel.emPowerStages?.length
        ? interpolateStageValue(voxel.emPowerStages, this.stageFrameIndex, a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, cfg.diameter, cfg.height, xMm, yMm, zMm), 0)
        : undefined;
    }

    let activeLabel = t('scene.probe.density');
    let activeValue = `${activeNum.toFixed(3)} g/cm³`;
    if (this.lastMode === 'porosity') {
      activeLabel = t('scene.probe.porosity');
      activeValue = `${activeNum.toFixed(1)} %`;
    } else if (this.lastMode === 'temperature') {
      activeLabel = t('scene.probe.temperature');
      activeValue = `${activeNum.toFixed(1)} °C`;
    } else if (this.lastMode === 'pressure') {
      activeLabel = t('scene.probe.pressure');
      activeValue = `${Math.abs(activeNum) < 0.1 ? activeNum.toFixed(4) : activeNum.toFixed(2)} Pa`;
    } else if (this.lastMode === 'species') {
      if (this.speciesView === 'thiele') {
        activeLabel = t('scene.probe.thiele');
        activeValue = activeNum.toFixed(3);
      } else {
        const spNames: Record<string, string> = { c1: t('scene.probe.c1'), c2: 'C₂H₄', c3: 'PAH', c4: 'H₂', c5: 'C₂H₂' };
        activeLabel = spNames[this.speciesView] ?? t('scene.probe.species');
        activeValue = `${activeNum.toFixed(2)} %`;
      }
    } else if (this.lastMode === 'magnetic') {
      if (cfg.heatingMode === 'resistance') {
        activeLabel = t('scene.probe.em');
        activeValue = t('scene.probe.emNoneVal');
      } else if (this.emView === 'j') {
        activeLabel = t('scene.probe.emJ');
        activeValue = `${activeNum.toFixed(1)} A/m²`;
      } else if (this.emView === 'q') {
        activeLabel = t('scene.probe.emQ');
        activeValue = `${activeNum.toFixed(2)} kW/m³`;
      } else {
        activeLabel = t('scene.probe.emB');
        activeValue = `${activeNum.toFixed(3)} mT`;
      }
    } else if (this.lastMode === 'deposition') {
      activeLabel = t('scene.probe.deposition');
      activeValue = `${activeNum.toPrecision(4)} kg/m³/h`;
    } else if (this.lastMode === 'flow') {
      activeLabel = t('scene.probe.flow');
      activeValue = `${activeNum.toFixed(4)} m/s`;
    }

    this.probeHandler({
      clientX: ev.clientX,
      clientY: ev.clientY,
      xMm,
      yMm,
      zMm,
      activeLabel,
      activeValue,
      density,
      porosity,
      temperature,
      pressure,
      speed,
      c1,
      thiele,
      bMag,
      jMag,
      emPower,
    });
  }

  refreshLocale(): void {
    updateLabelSprite(this.inletLabelSprite, t('scene.inlet'), '#047857');
    updateLabelSprite(this.outletLabelSprite, t('scene.outlet'), '#b91c1c');
    for (const entry of this.sensorLabelSprites) {
      updateLabelSprite(entry.sprite, formatSensorLabel(entry.rawLabel), '#0369a1');
    }
    this.requestRender();
  }

  setLoading(config: Config, _cells: Cell[], arrangement: ArrangementObject[] = []): void {
    this.config = { ...config };
    this.inletLabelSprite = null;
    this.outletLabelSprite = null;
    this.clearGroup(this.shellGroup);
    this.clearGroup(this.hardwareGroup);
    this.clearGroup(this.copperGroup);
    this.clearGroup(this.porousGroup);
    this.clearGroup(this.sliceGroup);
    this.clearGroup(this.emFieldGroup);
    this.clearGroup(this.sensorGroup);
    this.pieces = [];
    this.solidMeshes = [];
    this.heaterMeshes = [];
    this.sliceMesh = null;
    this.sliceBorder = null;

    this.buildFurnaceShell();
    this.buildHeatingHardware(arrangement);
    this.copperGroup.visible = this.copperVisible;
    this.buildArrangement(arrangement);
    this.buildEmFieldOverlay();
    this.buildSensorProbes(this.sensorList);
    this.applyCutawayState();
    this.rebuildSlicePlane();
    this.refreshAppearance();
    this.renderer.shadowMap.needsUpdate = true;
    this.requestRender();
  }

  setSimulation(sim: Simulation | null): void {
    this.simulation = sim;
    if (!sim) {
      this.lastFrame = null;
      this.lastFrameIndex = 0;
    }
    this.sensorList = sim?.sensors ?? [];
    this.buildSensorProbes(this.sensorList);
    this.buildEmFieldOverlay();
    this.setFlow(sim?.flow, sim?.voxel, sim?.config);
    this.diagnosticKey = undefined;
    this.rebuildDiagnosticOverlay();
    this.updateSliceTexture();
    this.requestRender();
  }

  setFrame(frame: Frame, mode: ViewMode, frameIndex = this.lastFrameIndex): void {
    const modeChanged = this.lastMode !== mode;
    this.lastFrame = frame;
    this.lastMode = mode;
    this.lastFrameIndex = frameIndex;
    this.refreshAppearance();
    this.updateSliceTexture();
    this.rebuildStreamlines();
    this.rebuildDiagnosticOverlay();
    this.emFieldGroup.visible = this.lastMode === 'magnetic';
    if (modeChanged && this.flowGroup.visible && this.tracerMesh) {
      this.stepTracers(0.016);
    }
    this.requestRender();
  }

  setRenderStyle(style: RenderStyle): void {
    if (this.renderStyle === style) return;
    this.renderStyle = style;
    this.refreshAppearance();
    this.updateSliceTexture();
    if (this.tracerMesh) this.stepTracers(0.016);
    this.requestRender();
  }

  setSpeciesView(species: SpeciesView): void {
    if (this.speciesView === species) return;
    this.speciesView = species;
    this.refreshAppearance();
    this.updateSliceTexture();
    this.requestRender();
  }

  setEmView(em: EmView): void {
    if (this.emView === em) return;
    this.emView = em;
    this.refreshAppearance();
    this.updateSliceTexture();
    this.buildEmFieldOverlay();
    this.requestRender();
  }

  setColormap(colormap: ColormapName): void {
    if (this.colormap === colormap) return;
    this.colormap = colormap;
    this.refreshAppearance();
    this.updateSliceTexture();
    this.requestRender();
  }

  setSlice(axis: SliceAxis, offset = this.sliceOffset): void {
    this.sliceAxis = axis;
    this.sliceOffset = Math.max(-0.92, Math.min(0.92, offset));
    this.rebuildSlicePlane();
    this.updateSliceTexture();
    this.requestRender();
  }

  setStreamlinesVisible(visible: boolean): void {
    this.streamlinesVisible = visible;
    this.flowGroup.visible = visible;
    if (visible && this.tracerMesh) this.stepTracers(0.016);
    this.requestRender();
  }

  setCopperVisible(visible: boolean): void {
    this.copperVisible = visible;
    this.copperGroup.visible = visible;
    this.requestRender();
  }

  setDiagnosticOverlay(mode: DiagnosticOverlay): void {
    this.diagnosticOverlay = mode;
    this.diagnosticKey = undefined;
    this.rebuildDiagnosticOverlay();
    this.requestRender();
  }

  private rebuildDiagnosticOverlay(): void {
    const sim = this.simulation;
    const grid = sim?.voxel;
    const stats = sim?.diagnostics?.meshStats;
    const mode = this.diagnosticOverlay;
    const mask = mode === 'pore' ? pickStageArray(grid?.poreClosedStages, this.stageFrameIndex) : undefined;
    const velocity = mode === 'vectors' ? pickStageArray(grid?.velocityStages, this.stageFrameIndex) : undefined;
    const key = mask ?? velocity ?? (mode === 'mesh' && stats ? stats.cells : 'none');
    if (this.diagnosticKey === key) return;
    this.diagnosticKey = key;
    this.clearGroup(this.diagnosticGroup);
    if (!sim) return;
    const object = mode === 'mesh' && stats
      ? meshSection(stats, sim.config.diameter, sim.config.height)
      : grid && mask ? closedPoreSurface(grid, mask)
      : grid && velocity ? velocityArrows(grid, velocity, fieldBounds(sim, 'flow', 'c1', this.lastFrameIndex).max)
      : null;
    if (object) {
      object.scale.setScalar(SCALE);
      object.renderOrder = 12;
      this.diagnosticGroup.add(object);
    }
  }

  setSensors(sensors?: SensorReading[], visible = true): void {
    this.sensorList = sensors ?? [];
    this.sensorsVisible = visible;
    this.buildSensorProbes(this.sensorList);
    this.sensorGroup.visible = visible;
    this.requestRender();
  }

  setSelectedObject(id: string): void {
    this.selectedId = id;
    this.refreshAppearance();
    this.requestRender();
  }

  setSelectedSensor(label: string): void {
    if (this.selectedSensorId === label) return;
    this.selectedSensorId = label;
    this.buildSensorProbes(this.sensorList);
    this.requestRender();
  }

  private gizmoWorldMm(): SpatialPoint {
    return {
      x: Math.round((this.gizmoAnchor.position.x / SCALE) * 10) / 10,
      y: Math.round((this.gizmoAnchor.position.y / SCALE) * 10) / 10,
      z: Math.round((this.gizmoAnchor.position.z / SCALE) * 10) / 10,
    };
  }

  setGizmoHandlers(
    onDrag?: (point: SpatialPoint) => void,
    onCommit?: (point: SpatialPoint) => void,
  ): void {
    this.gizmoDragHandler = onDrag;
    this.gizmoCommitHandler = onCommit;
  }

  setGizmoTarget(
    point: SpatialPoint | null,
    axes: { x: boolean; y: boolean; z: boolean } = { x: true, y: true, z: true },
  ): void {
    const helper = this.transformControls.getHelper();
    if (!point) {
      this.transformControls.detach();
      this.transformControls.enabled = false;
      helper.visible = false;
      this.requestRender();
      return;
    }
    this.gizmoAnchor.position.set(point.x * SCALE, point.y * SCALE, point.z * SCALE);
    this.transformControls.showX = axes.x;
    this.transformControls.showY = axes.y;
    this.transformControls.showZ = axes.z;
    this.transformControls.attach(this.gizmoAnchor);
    this.transformControls.enabled = true;
    helper.visible = true;
    this.requestRender();
  }

  setGizmoPosition(point: SpatialPoint): void {
    this.gizmoAnchor.position.set(point.x * SCALE, point.y * SCALE, point.z * SCALE);
    this.requestRender();
  }

  translateVisualObject(objectId: string, deltaMm: SpatialPoint): void {
    const dx = deltaMm.x * SCALE;
    const dy = deltaMm.y * SCALE;
    const dz = deltaMm.z * SCALE;
    if (Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9 && Math.abs(dz) < 1e-9) return;
    for (const grp of [this.porousGroup, this.hardwareGroup]) {
      for (const child of grp.children) {
        const sel = child.userData.spatialSelection as SpatialSelection | undefined;
        if (sel?.target === 'object' && sel.id === objectId) {
          child.position.x += dx;
          child.position.y += dy;
          child.position.z += dz;
        }
      }
    }
    this.requestRender();
  }

  getGizmoScreenPoint(): { x: number; y: number } | null {
    if (!this.transformControls.enabled) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const projected = this.gizmoAnchor.position.clone().project(this.camera);
    if (!Number.isFinite(projected.x) || !Number.isFinite(projected.y)) return null;
    return {
      x: rect.left + (projected.x * 0.5 + 0.5) * rect.width,
      y: rect.top + (-projected.y * 0.5 + 0.5) * rect.height,
    };
  }

  setCutaway(cutaway: boolean): void {
    this.cutaway = cutaway;
    this.applyCutawayState();
    this.rebuildSlicePlane();
    this.updateSliceTexture();
    this.refreshAppearance();
    this.requestRender();
  }

  private applyCutawayState(): void {
    this.renderer.shadowMap.needsUpdate = true;
    this.requestRender();
    const activeClip = this.cutaway ? [this.clipPlane] : [];
    for (const mat of this.clipMaterials) {
      mat.clippingPlanes = activeClip;
      mat.needsUpdate = true;
    }

    this.vesselWallMat.opacity = this.cutaway ? 0.88 : 0.12;
    this.vesselWallMat.depthWrite = this.cutaway;
    this.vesselWallMat.needsUpdate = true;

    this.insulationMat.opacity = this.cutaway ? 0.92 : 0.12;
    this.insulationMat.depthWrite = this.cutaway;
    this.insulationMat.needsUpdate = true;

    const transSusc = this.config.heatingMode === 'induction' && !this.cutaway;
    this.susceptorMat.transparent = transSusc;
    this.susceptorMat.opacity = transSusc ? 0.22 : 0.94;
    this.susceptorMat.depthWrite = !transSusc;
    this.susceptorMat.needsUpdate = true;

    for (const grp of [this.hardwareGroup, this.copperGroup]) {
      for (const child of grp.children) {
        if (child instanceof THREE.Mesh) {
          const mats = Array.isArray(child.material) ? child.material : [child.material];
          for (const m of mats) {
            m.clippingPlanes = activeClip;
            m.needsUpdate = true;
          }
        }
      }
    }

    for (const piece of this.pieces) {
      piece.mesh.material.clippingPlanes = activeClip;
      piece.mesh.material.needsUpdate = true;
    }

    for (const solid of this.solidMeshes) {
      const mats = Array.isArray(solid.material) ? solid.material : [solid.material];
      for (const m of mats) {
        m.clippingPlanes = activeClip;
        m.needsUpdate = true;
      }
    }
  }

  private drawPortOutlines(shellRadius: number, lidOffset: number): void {
    for (const port of ['inlet', 'outlet'] as const) {
      const { x, y, z, sign, halfY, halfZ, ring } = portGeometry(this.config, port);
      const points: THREE.Vector3[] = [];
      if (this.config.route === 'side') {
        for (const edge of [-1, 1]) {
          for (let i = 0; i <= 24; i++) {
            const pz = (z + edge * (1 - 2 * i / 24) * halfZ) * SCALE;
            const px = sign * Math.sqrt(Math.max(0, shellRadius ** 2 - pz ** 2));
            points.push(new THREE.Vector3(px, (y + edge * halfY) * SCALE, pz));
          }
        }
      } else {
        const radius = ring || halfZ;
        for (let i = 0; i < 64; i++) {
          const angle = i / 64 * Math.PI * 2;
          points.push(new THREE.Vector3((x + radius * Math.cos(angle)) * SCALE,
            y * SCALE + sign * lidOffset, (z + radius * Math.sin(angle)) * SCALE));
        }
      }
      const material = new THREE.LineBasicMaterial({
        color: port === 'inlet' ? '#67e8f9' : '#fbbf24', transparent: true, opacity: 0.9, depthTest: false,
      });
      this.shellGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points), material));
    }
  }

  private buildFurnaceShell(): void {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const wallT = Math.max(0.022, r * 0.06);
    const insT = Math.max(0.032, r * 0.085);
    const outerR = r + insT + wallT;
    const flangeH = 0.042;
    const flangeR = outerR + 0.048;

    const wallGeo = new THREE.CylinderGeometry(outerR, outerR, h, 64, 1, true);
    const wallMesh = new THREE.Mesh(wallGeo, this.vesselWallMat);
    wallMesh.castShadow = true;
    this.shellGroup.add(wallMesh);

    const insGeo = new THREE.CylinderGeometry(r + insT, r + insT, h * 0.97, 64, 1, true);
    const insMesh = new THREE.Mesh(insGeo, this.insulationMat);
    this.shellGroup.add(insMesh);

    for (const sign of [1, -1] as const) {
      const y = sign * (h * 0.5 + flangeH * 0.5);
      if (sign === 1) {
        const innerR = r * 0.96;
        const collarPts = [
          new THREE.Vector2(innerR, -flangeH * 0.5),
          new THREE.Vector2(flangeR, -flangeH * 0.5),
          new THREE.Vector2(flangeR, flangeH * 0.5),
          new THREE.Vector2(innerR, flangeH * 0.5),
          new THREE.Vector2(innerR, -flangeH * 0.5),
        ];
        const collarMesh = new THREE.Mesh(new THREE.LatheGeometry(collarPts, 64), this.steelMat);
        collarMesh.castShadow = true;
        collarMesh.receiveShadow = true;
        collarMesh.position.y = y;
        this.shellGroup.add(collarMesh);

        const sightGlass = new THREE.Mesh(
          new THREE.CylinderGeometry(r * 0.97, r * 0.97, flangeH * 0.32, 64),
          this.vesselWallMat,
        );
        sightGlass.position.y = y;
        this.shellGroup.add(sightGlass);
      } else {
        const flangeGeo = new THREE.CylinderGeometry(flangeR, flangeR, flangeH, 64);
        const flangeMesh = new THREE.Mesh(flangeGeo, this.steelMat);
        flangeMesh.castShadow = true;
        flangeMesh.receiveShadow = true;
        flangeMesh.position.y = y;
        this.shellGroup.add(flangeMesh);
      }

      const nBolts = 24;
      const boltGeo = new THREE.CylinderGeometry(0.011, 0.011, 0.016, 6);
      const bolts = new THREE.InstancedMesh(boltGeo, this.steelMat, nBolts);
      const dummy = new THREE.Object3D();
      const boltR = (outerR + flangeR) * 0.52;
      for (let i = 0; i < nBolts; i++) {
        const ang = (i / nBolts) * Math.PI * 2;
        dummy.position.set(
          Math.cos(ang) * boltR,
          y + sign * (flangeH * 0.5 + 0.006),
          Math.sin(ang) * boltR,
        );
        dummy.rotation.y = ang;
        dummy.updateMatrix();
        bolts.setMatrixAt(i, dummy.matrix);
      }
      this.shellGroup.add(bolts);
    }

    const midBandGeo = new THREE.TorusGeometry(outerR + 0.006, 0.008, 10, 64, Math.PI * 1.15);
    const midBand = new THREE.Mesh(midBandGeo, this.steelMat);
    midBand.rotation.x = Math.PI / 2;
    midBand.rotation.z = Math.PI * 0.92;
    this.shellGroup.add(midBand);

    // Vacuum base plinth + legs (no wireframe GridHelper)
    const baseY = -(h * 0.5 + flangeH);
    const legR = flangeR * 0.84;
    for (let i = 0; i < 4; i++) {
      const ang = (i / 4) * Math.PI * 2 + Math.PI / 4;
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.028, 0.14, 16), this.steelMat);
      leg.position.set(Math.cos(ang) * legR, baseY - 0.07, Math.sin(ang) * legR);
      leg.castShadow = true;
      this.shellGroup.add(leg);
    }

    const floorY = baseY - 0.145;
    const plinth = new THREE.Mesh(
      new THREE.CylinderGeometry(flangeR * 1.35, flangeR * 1.42, 0.025, 64),
      new THREE.MeshStandardMaterial({ color: '#cbd5e1', metalness: 0.25, roughness: 0.65 }),
    );
    plinth.position.y = floorY;
    plinth.receiveShadow = true;
    this.shellGroup.add(plinth);

    const floorRing = new THREE.Mesh(
      new THREE.RingGeometry(flangeR * 1.46, flangeR * 1.49, 72),
      new THREE.MeshBasicMaterial({ color: '#0284c7', transparent: true, opacity: 0.28, side: THREE.DoubleSide }),
    );
    floorRing.rotation.x = -Math.PI / 2;
    floorRing.position.y = floorY + 0.015;
    this.shellGroup.add(floorRing);

    // Distinct Inlet (cyan ring + inner diffuser jet cone) & Exhaust (amber ring + vacuum collector cone)
    const inletCollarMat = new THREE.MeshStandardMaterial({
      color: '#38bdf8',
      emissive: '#0284c7',
      emissiveIntensity: 0.55,
      metalness: 0.6,
      roughness: 0.3,
    });
    const outletCollarMat = new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#b45309',
      emissiveIntensity: 0.45,
      metalness: 0.6,
      roughness: 0.3,
    });
    const jetPlumeMat = new THREE.MeshBasicMaterial({
      color: '#67e8f9',
      transparent: true,
      opacity: 0.20,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const exhaustPlumeMat = new THREE.MeshBasicMaterial({
      color: '#fbbf24',
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
      depthWrite: false,
    });

    const route = this.config.route;
    const inlet = portGeometry(this.config, 'inlet');
    const outlet = portGeometry(this.config, 'outlet');
    const markPort = (target: 'inlet' | 'outlet', ...objects: THREE.Object3D[]) => {
      for (const item of objects) item.userData.spatialSelection = { target, id: target };
    };
    const shellX = (port: ReturnType<typeof portGeometry>, offset: number) =>
      port.sign * Math.sqrt(Math.max(0, (outerR + offset) ** 2 - (port.z * SCALE) ** 2));
    this.drawPortOutlines(outerR + 0.01, flangeH + 0.006);
    if (route === 'side') {
      const sidePipeGeo = new THREE.CylinderGeometry(0.032, 0.032, 0.20, 20);
      sidePipeGeo.rotateZ(Math.PI / 2);

      const inletStub = new THREE.Mesh(sidePipeGeo, this.steelMat);
      inletStub.position.set(shellX(inlet, 0.09), inlet.y * SCALE, inlet.z * SCALE);
      const inCollar = new THREE.Mesh(new THREE.TorusGeometry(0.044, 0.008, 10, 24), inletCollarMat);
      inCollar.rotation.y = Math.PI / 2;
      inCollar.position.set(shellX(inlet, 0.02), inlet.y * SCALE, inlet.z * SCALE);
      const inCone = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.22, 24, 1, true), jetPlumeMat);
      inCone.rotation.z = Math.PI / 2;
      inCone.position.set(inlet.x * SCALE + 0.11, inlet.y * SCALE, inlet.z * SCALE);

      const outletStub = new THREE.Mesh(sidePipeGeo, this.steelMat);
      outletStub.position.set(shellX(outlet, 0.09), outlet.y * SCALE, outlet.z * SCALE);
      const outCollar = new THREE.Mesh(new THREE.TorusGeometry(0.044, 0.008, 10, 24), outletCollarMat);
      outCollar.rotation.y = Math.PI / 2;
      outCollar.position.set(shellX(outlet, 0.02), outlet.y * SCALE, outlet.z * SCALE);
      const outCone = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.20, 24, 1, true), exhaustPlumeMat);
      outCone.rotation.z = -Math.PI / 2;
      outCone.position.set(outlet.x * SCALE - 0.10, outlet.y * SCALE, outlet.z * SCALE);

      const inTag = makeLabelSprite(t('scene.inlet'), '#047857');
      inTag.position.set(shellX(inlet, 0.13), inlet.y * SCALE + 0.045, inlet.z * SCALE);
      const outTag = makeLabelSprite(t('scene.outlet'), '#b91c1c');
      outTag.position.set(shellX(outlet, 0.13), outlet.y * SCALE + 0.045, outlet.z * SCALE);
      this.inletLabelSprite = inTag;
      this.outletLabelSprite = outTag;
      markPort('inlet', inletStub, inCollar, inTag);
      markPort('outlet', outletStub, outCollar, outTag);
      this.shellGroup.add(inletStub, inCollar, inCone, outletStub, outCollar, outCone, inTag, outTag);
    } else {
      const topStub = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.034, 0.16, 20), this.steelMat);
      const bottomIsInlet = route === 'bottom';
      topStub.position.set((bottomIsInlet ? outlet.x : inlet.x) * SCALE, h * 0.5 + flangeH + 0.08, (bottomIsInlet ? outlet.z : inlet.z) * SCALE);
      const botStub = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.15, 20), this.steelMat);
      botStub.position.set((bottomIsInlet ? inlet.x : outlet.x) * SCALE, -(h * 0.5 + flangeH + 0.075), (bottomIsInlet ? inlet.z : outlet.z) * SCALE);
      this.shellGroup.add(topStub, botStub);

      const isBottomIn = route === 'bottom';
      const inY = isBottomIn ? -(h * 0.5 + flangeH + 0.015) : h * 0.5 + flangeH + 0.015;
      const outY = isBottomIn ? h * 0.5 + flangeH + 0.015 : -(h * 0.5 + flangeH + 0.015);

      const inCollar = new THREE.Mesh(new THREE.TorusGeometry(0.046, 0.008, 10, 28), inletCollarMat);
      inCollar.rotation.x = Math.PI / 2;
      inCollar.position.set(inlet.x * SCALE, inY, inlet.z * SCALE);

      const outCollar = new THREE.Mesh(new THREE.TorusGeometry(0.046, 0.008, 10, 28), outletCollarMat);
      outCollar.rotation.x = Math.PI / 2;
      outCollar.position.set(outlet.x * SCALE, outY, outlet.z * SCALE);

      // Flared blowing inlet jet cone inside inlet plenum + exhaust collector cone
      const jetLen = Math.min(0.24, h * 0.14);
      const inCone = new THREE.Mesh(new THREE.ConeGeometry(r * 0.34, jetLen, 28, 1, true), jetPlumeMat);
      inCone.position.set(inlet.x * SCALE, isBottomIn ? -h * 0.5 + jetLen * 0.5 : h * 0.5 - jetLen * 0.5, inlet.z * SCALE);
      if (isBottomIn) inCone.rotation.x = Math.PI; // Apex points into inlet throat, base flares upward into plenum

      const outCone = new THREE.Mesh(new THREE.ConeGeometry(r * 0.28, jetLen * 0.85, 28, 1, true), exhaustPlumeMat);
      outCone.position.set(outlet.x * SCALE, isBottomIn ? h * 0.5 - jetLen * 0.42 : -h * 0.5 + jetLen * 0.42, outlet.z * SCALE);
      if (!isBottomIn) outCone.rotation.x = Math.PI;

      const inTag = makeLabelSprite(t('scene.inlet'), '#047857');
      inTag.position.set(inlet.x * SCALE + 0.055, inY, inlet.z * SCALE);
      const outTag = makeLabelSprite(t('scene.outlet'), '#b91c1c');
      outTag.position.set(outlet.x * SCALE + 0.055, outY, outlet.z * SCALE);
      this.inletLabelSprite = inTag;
      this.outletLabelSprite = outTag;
      markPort('inlet', bottomIsInlet ? botStub : topStub, inCollar, inTag);
      markPort('outlet', bottomIsInlet ? topStub : botStub, outCollar, outTag);
      this.shellGroup.add(inCollar, outCollar, inCone, outCone, inTag, outTag);

      // Perforated gas distributor baffle plate inside inlet plenum (mounted on 3 short standoffs to floor/lid)
      const distY = isBottomIn ? -h * 0.44 : h * 0.44;
      const distR = r * 0.86;
      const distPlate = new THREE.Mesh(
        new THREE.CylinderGeometry(distR, distR, 0.014, 48),
        this.fixtureMat,
      );
      distPlate.position.y = distY;
      this.hardwareGroup.add(distPlate);

      // Distributor standoff legs to chamber endplate so even the distributor is structurally grounded
      const endFloorY = isBottomIn ? -h * 0.5 : h * 0.5;
      const legSpan = Math.abs(distY - endFloorY);
      for (let k = 0; k < 3; k++) {
        const ang = (k / 3) * Math.PI * 2;
        const dLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, legSpan, 10), this.fixtureMat);
        dLeg.position.set(Math.cos(ang) * distR * 0.72, (distY + endFloorY) * 0.5, Math.sin(ang) * distR * 0.72);
        this.hardwareGroup.add(dLeg);
      }
    }

    // Pyrometer sight window boss
    const sightBoss = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.09, 24), this.steelMat);
    sightBoss.rotation.z = Math.PI / 2;
    sightBoss.position.set(-(outerR + 0.035), h * 0.18, -r * 0.22);
    sightBoss.rotation.y = 0.22;
    this.shellGroup.add(sightBoss);
  }

  private buildHeatingHardware(arrangement: ArrangementObject[]): void {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const hType = this.config.heatingMode;

    if (hType === 'resistance') {
      const rodR = r * 0.83;
      for (const item of arrangement.filter(item => item.kind === 'heater-tube')) {
        const radius = (item.diameter ?? 12) / 2 * SCALE;
        const length = (item.height ?? item.thickness ?? this.config.height * 0.84) * SCALE;
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 16), this.heaterMat);
        rod.position.set(item.x * SCALE, item.y * SCALE, item.z * SCALE);
        rod.userData.spatialSelection = { target: 'object', id: item.id };
        rod.castShadow = true;
        this.heaterMeshes.push(rod);
        this.hardwareGroup.add(rod);
      }
      for (const sign of [1, -1] as const) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(rodR, 0.012, 12, 48), this.copperMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.y = sign * h * 0.42;
        this.copperGroup.add(ring);

        // Two vertical copper bus legs grounding lower ring to bottom flange
        if (sign === -1) {
          const dropSpan = Math.abs(h * 0.5 - h * 0.42);
          for (const k of [0, 1]) {
            const ang = k * Math.PI + Math.PI * 0.25;
            const post = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, dropSpan, 10), this.copperMat);
            post.position.set(Math.cos(ang) * rodR, -(h * 0.5 + h * 0.42) * 0.5, Math.sin(ang) * rodR);
            this.copperGroup.add(post);
          }
        }
      }
      return;
    }

    if (hType === 'induction') {
      const suscR = Math.min(r * 0.96, Math.max(r * 0.85, (this.config.loadingDiameter / 100) * r + 0.028));
      const susc = new THREE.Mesh(
        new THREE.CylinderGeometry(suscR, suscR, h * 0.88, 56, 1, true),
        this.susceptorMat,
      );
      this.heaterMeshes.push(susc);
      this.hardwareGroup.add(susc);

      // Multi-turn helical water-cooled copper induction coil
      const coilR = r + Math.max(0.055, r * 0.15);
      const turns = 8;
      const pts: THREE.Vector3[] = [];
      const steps = turns * 28;
      const spanH = h * 0.80;
      for (let i = 0; i <= steps; i++) {
        const f = i / steps;
        const ang = f * turns * Math.PI * 2;
        const py = -spanH * 0.5 + spanH * f;
        pts.push(new THREE.Vector3(Math.cos(ang) * coilR, py, Math.sin(ang) * coilR));
      }
      const curve = new THREE.CatmullRomCurve3(pts);
      const coilGeo = new THREE.TubeGeometry(curve, steps, 0.015, 12, false);
      const coilMesh = new THREE.Mesh(coilGeo, this.copperMat);
      coilMesh.castShadow = true;
      this.copperGroup.add(coilMesh);

      for (const sign of [1, -1] as const) {
        const lead = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.18, 12), this.copperMat);
        lead.rotation.x = Math.PI / 2;
        lead.position.set(coilR, sign * spanH * 0.5, -0.09);
        this.copperGroup.add(lead);

        const ins = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.06, 16), this.ceramicMat);
        ins.rotation.x = Math.PI / 2;
        ins.position.set(coilR, sign * spanH * 0.5, -0.05);
        this.copperGroup.add(ins);
      }
      return;
    }

    // E-CVI: top/bottom graphite electrode platens + copper busbars + ceramic collars + perforated inter-layer conductive spacers
    const nLayers = layerCount(this.config);
    const loadH = loadingHeight(this.config);
    const halfLoadM = (loadH * 0.5) * SCALE;
    const elecR = Math.max(0.02, Math.min(r * 0.72, ((this.config.diameter * this.config.loadingDiameter) / 200) * SCALE * 1.04));
    const platenT = 0.026;

    for (const sign of [1, -1] as const) {
      const yPlaten = sign * (halfLoadM + platenT * 0.5 + 0.002);
      const platen = new THREE.Mesh(new THREE.CylinderGeometry(elecR, elecR, platenT, 48), this.susceptorMat);
      platen.position.y = yPlaten;
      platen.castShadow = true;
      platen.receiveShadow = true;
      this.heaterMeshes.push(platen);
      this.hardwareGroup.add(platen);

      // Vertical copper power busbar rod reaching through chamber top/bottom flange
      const topY = sign * (h * 0.5 + 0.10);
      const span = Math.max(0.01, Math.abs(topY - yPlaten));
      const busRod = new THREE.Mesh(new THREE.CylinderGeometry(0.021, 0.021, span, 20), this.copperMat);
      busRod.position.y = (topY + yPlaten) * 0.5;
      this.copperGroup.add(busRod);

      // Alumina ceramic electrical isolation collar at chamber lid/base penetration
      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.040, 0.040, 0.056, 24), this.ceramicMat);
      collar.position.y = sign * (h * 0.5 + 0.024);
      this.copperGroup.add(collar);
    }

    // Perforated inter-layer graphite current spacer bridges filling gaps between felt discs
    if (nLayers > 1 && this.config.gap > 0) {
      const gapM = this.config.gap * SCALE;
      for (let l = 0; l < nLayers - 1; l++) {
        const y0 = layerCenter(this.config, l) * SCALE;
        const y1 = layerCenter(this.config, l + 1) * SCALE;
        const yMid = (y0 + y1) * 0.5;
        const spacerR = elecR * 0.90;
        const barGeo = new THREE.BoxGeometry(spacerR * 2, gapM * 0.94, 0.022);
        const barA = new THREE.Mesh(barGeo, this.fixtureMat);
        barA.position.y = yMid;
        const barB = new THREE.Mesh(barGeo, this.fixtureMat);
        barB.position.y = yMid;
        barB.rotation.y = Math.PI / 2;
        this.hardwareGroup.add(barA, barB);
      }
    }
  }

  private buildArrangement(objects: ArrangementObject[]): void {
    const imported = this.config.feltMesh.length > 0;
    if (imported) objects = objects.filter(item => item.role !== 'porous' && item.kind !== 'tray' && item.kind !== 'post');
    this.pieces = imported
      ? [createImportedFelt(this.config.feltMesh, this.feltBaseMat)]
      : createFeltPieces(objects, this.feltBaseMat);
    for (const piece of this.pieces) {
      piece.mesh.userData.spatialSelection = { target: 'object', id: piece.objectId };
      this.porousGroup.add(piece.mesh);
    }

    const chamberBotY = -(this.config.height * 0.5) * SCALE;
    const posts = objects.filter(o => o.kind === 'post');
    const postPositions = posts.map(p => [p.x * SCALE, p.z * SCALE] as const);

    // Build continuous machined graphite support pedestal ring directly on chamber bottom floor
    if (posts.length > 0) {
      const postR = Math.hypot(posts[0].x, posts[0].z) * SCALE;
      if (postR > 0.02) {
        const baseRingShape = new THREE.Shape();
        baseRingShape.absarc(0, 0, postR + 0.022, 0, Math.PI * 2, false);
        const hole = new THREE.Path();
        hole.absarc(0, 0, Math.max(0.01, postR - 0.022), 0, Math.PI * 2, true);
        baseRingShape.holes.push(hole);
        const baseGeo = new THREE.ExtrudeGeometry(baseRingShape, {
          depth: 0.020,
          bevelEnabled: false,
          curveSegments: 40,
        });
        baseGeo.rotateX(Math.PI / 2);
        const baseMesh = new THREE.Mesh(baseGeo, this.fixtureMat);
        baseMesh.position.y = chamberBotY + 0.020;
        baseMesh.castShadow = true;
        baseMesh.receiveShadow = true;
        this.solidMeshes.push(baseMesh);
        this.hardwareGroup.add(baseMesh);
      }
    }

    for (const obj of objects) {
      // Porous felt rendered by createFeltPieces; heaters rendered mode-specifically by buildHeatingHardware
      if (obj.role === 'porous' || obj.kind === 'heater-tube') continue;
      const add = (mesh: THREE.Mesh) => {
        mesh.userData.spatialSelection = { target: 'object', id: obj.id };
        this.solidMeshes.push(mesh);
        this.hardwareGroup.add(mesh);
      };

      if (obj.kind === 'post') {
        const rad = ((obj.diameter ?? 12) * 0.5) * SCALE;
        const fullH = (obj.height ?? obj.thickness ?? 12) * SCALE;
        const postGeo = new THREE.CylinderGeometry(rad, rad, fullH, 16);
        const postMesh = new THREE.Mesh(postGeo, this.fixtureMat);
        postMesh.position.set(obj.x * SCALE, obj.y * SCALE, obj.z * SCALE);
        postMesh.castShadow = true;
        postMesh.receiveShadow = true;
        add(postMesh);

        // Machined wider graphite pedestal foot resting directly on bottom flange/base ring
        if (Math.abs(obj.y * SCALE - fullH / 2 - chamberBotY) > 0.015) continue;
        const foot = new THREE.Mesh(
          new THREE.CylinderGeometry(rad * 1.9, rad * 2.1, 0.024, 18),
          this.fixtureMat,
        );
        foot.position.set(obj.x * SCALE, chamberBotY + 0.012, obj.z * SCALE);
        foot.castShadow = true;
        add(foot);
        continue;
      }

      if (obj.shape === 'grate-disc') {
        const outerR = ((obj.diameter ?? 200) * 0.5) * SCALE;
        const innerR = ((obj.innerDiameter ?? 0) * 0.5) * SCALE;
        const thick = Math.max(0.006, (obj.thickness ?? 5) * SCALE);
        const barW = Math.max(0.014, (obj.barWidth ?? 9) * SCALE);
        const rimInner = Math.max(innerR + 0.004, outerR - barW * 1.3);

        // Outer structural rim ring flush directly under the carbon felt layer
        const rimShape = new THREE.Shape();
        rimShape.absarc(0, 0, outerR, 0, Math.PI * 2, false);
        if (rimInner < outerR - 0.002) {
          const hole = new THREE.Path();
          hole.absarc(0, 0, rimInner, 0, Math.PI * 2, true);
          rimShape.holes.push(hole);
        }
        const rimGeo = new THREE.ExtrudeGeometry(rimShape, {
          depth: thick,
          bevelEnabled: false,
          curveSegments: 44,
        });
        rimGeo.rotateX(Math.PI / 2);
        const rimMesh = new THREE.Mesh(rimGeo, this.fixtureMat);
        rimMesh.position.set(obj.x * SCALE, obj.y * SCALE + thick * 0.5, obj.z * SCALE);
        rimMesh.castShadow = true;
        rimMesh.receiveShadow = true;
        add(rimMesh);

        // Inner hub or bore collar ring
        const hubOut = innerR > 1e-4 ? innerR + barW : Math.min(outerR * 0.22, 0.045);
        if (hubOut < rimInner) {
          const hubShape = new THREE.Shape();
          hubShape.absarc(0, 0, hubOut, 0, Math.PI * 2, false);
          if (innerR > 1e-4) {
            const cHole = new THREE.Path();
            cHole.absarc(0, 0, innerR, 0, Math.PI * 2, true);
            hubShape.holes.push(cHole);
          }
          const hubGeo = new THREE.ExtrudeGeometry(hubShape, {
            depth: thick,
            bevelEnabled: false,
            curveSegments: 28,
          });
          hubGeo.rotateX(Math.PI / 2);
          const hubMesh = new THREE.Mesh(hubGeo, this.fixtureMat);
          hubMesh.position.set(obj.x * SCALE, obj.y * SCALE + thick * 0.5, obj.z * SCALE);
          add(hubMesh);
        }

        // Radial graphite support spokes bridging hub to outer rim
        const nSpokes = obj.spokes ?? 6;
        const spokeStart = innerR > 1e-4 ? innerR : 0;
        const spokeLen = Math.max(0.01, rimInner - spokeStart + 0.006);
        const spokeGeo = new THREE.BoxGeometry(spokeLen, thick, barW);
        for (let k = 0; k < nSpokes; k++) {
          const ang = (k / nSpokes) * Math.PI * 2 + obj.rotationY * Math.PI / 180;
          const mid = spokeStart + spokeLen * 0.5;
          const spoke = new THREE.Mesh(spokeGeo, this.fixtureMat);
          spoke.position.set(
            obj.x * SCALE + Math.cos(ang) * mid,
            obj.y * SCALE,
            obj.z * SCALE + Math.sin(ang) * mid,
          );
          spoke.rotation.y = -ang;
          spoke.castShadow = true;
          spoke.receiveShadow = true;
          add(spoke);
        }

        // Post locking sleeves gripping each vertical support column
        for (const [px, pz] of postPositions) {
          const collar = new THREE.Mesh(
            new THREE.CylinderGeometry(0.020, 0.020, thick * 1.4, 16),
            this.fixtureMat,
          );
          collar.position.set(px, obj.y * SCALE, pz);
          add(collar);
        }
        continue;
      }

      if (obj.shape === 'grate-box') {
        const w = (obj.width ?? 150) * SCALE;
        const d = (obj.depth ?? 150) * SCALE;
        const thick = Math.max(0.006, (obj.thickness ?? 5) * SCALE);
        const barW = Math.max(0.014, (obj.barWidth ?? 10) * SCALE);

        const railXGeo = new THREE.BoxGeometry(w, thick, barW);
        const railZGeo = new THREE.BoxGeometry(barW, thick, d);
        for (const sz of [-1, 1] as const) {
          const rail = new THREE.Mesh(railXGeo, this.fixtureMat);
          rail.position.set(obj.x * SCALE, obj.y * SCALE, obj.z * SCALE + sz * (d * 0.5 - barW * 0.5));
          add(rail);
        }
        for (const sx of [-1, 1] as const) {
          const rail = new THREE.Mesh(railZGeo, this.fixtureMat);
          rail.position.set(obj.x * SCALE + sx * (w * 0.5 - barW * 0.5), obj.y * SCALE, obj.z * SCALE);
          add(rail);
        }
        // Cross slats under blocks + corner arms to support posts
        for (const frac of [-0.25, 0, 0.25]) {
          const slat = new THREE.Mesh(railXGeo, this.fixtureMat);
          slat.position.set(obj.x * SCALE, obj.y * SCALE, obj.z * SCALE + frac * d);
          add(slat);
        }
        for (const [px, pz] of postPositions) {
          const cornerVec = new THREE.Vector3(px - obj.x * SCALE, 0, pz - obj.z * SCALE);
          const armLen = cornerVec.length();
          if (armLen > 0.01) {
            const arm = new THREE.Mesh(new THREE.BoxGeometry(armLen, thick, barW * 0.9), this.fixtureMat);
            arm.position.set(obj.x * SCALE + cornerVec.x * 0.5, obj.y * SCALE, obj.z * SCALE + cornerVec.z * 0.5);
            arm.rotation.y = -Math.atan2(cornerVec.z, cornerVec.x);
            add(arm);
          }
        }
        continue;
      }

      // Generic cylinder/box/annulus solids
      let geom: THREE.BufferGeometry | null = null;
      const vertH = (obj.height ?? obj.thickness ?? 0) * SCALE;
      if (obj.shape === 'box' && obj.width && obj.depth && vertH > 0) {
        geom = new THREE.BoxGeometry(obj.width * SCALE, vertH, obj.depth * SCALE);
      } else if (obj.shape === 'cylinder' && obj.diameter && vertH > 0) {
        const rad = (obj.diameter * 0.5) * SCALE;
        geom = new THREE.CylinderGeometry(rad, rad, vertH, 32);
      } else if (obj.shape === 'annulus' && obj.diameter && vertH > 0) {
        const outer = (obj.diameter * 0.5) * SCALE;
        const inner = ((obj.innerDiameter ?? 0) * 0.5) * SCALE;
        const shape = new THREE.Shape();
        shape.absarc(0, 0, outer, 0, Math.PI * 2, false);
        if (inner > 1e-5 && inner < outer - 1e-4) {
          const hole = new THREE.Path();
          hole.absarc(0, 0, inner, 0, Math.PI * 2, true);
          shape.holes.push(hole);
        }
        geom = new THREE.ExtrudeGeometry(shape, { depth: vertH, bevelEnabled: false, curveSegments: 36 });
        geom.rotateX(Math.PI / 2);
        geom.translate(0, vertH * 0.5, 0);
      }
      if (!geom) continue;
      const mat = this.fixtureMat.clone();
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(obj.x * SCALE, obj.y * SCALE, obj.z * SCALE);
      mesh.rotation.y = (-obj.rotationY * Math.PI) / 180;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      add(mesh);
    }
  }

  private buildEmFieldOverlay(): void {
    this.clearGroup(this.emFieldGroup);
    const hType = this.config.heatingMode;
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;

    if (hType === 'induction') {
      // 10 glowing cyan 3D closed magnetic flux loops (interior upward through core, returning outside copper coil)
      const coilR = r + Math.max(0.055, r * 0.15);
      const rIn = r * 0.34;
      const rOut = coilR + 0.085;
      const ySpan = h * 0.44;
      const fluxMat = new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.78 });
      const arrowMat = new THREE.MeshBasicMaterial({ color: '#7dd3fc' });
      const coneGeo = new THREE.ConeGeometry(0.011, 0.032, 8);
      const nLoops = 8;

      for (let i = 0; i < nLoops; i++) {
        const ang = (i / nLoops) * Math.PI * 2 + Math.PI / 8;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const loopPts: THREE.Vector3[] = [];
        const segs = 40;
        for (let s = 0; s <= segs; s++) {
          const t = (s / segs) * Math.PI * 2;
          const rMid = (rIn + rOut) * 0.5 + (rOut - rIn) * 0.5 * Math.cos(t);
          const py = ySpan * Math.sin(t);
          loopPts.push(new THREE.Vector3(ca * rMid, py, sa * rMid));
        }
        const curve = new THREE.CatmullRomCurve3(loopPts, true);
        const geom = new THREE.BufferGeometry().setFromPoints(curve.getPoints(48));
        this.emFieldGroup.add(new THREE.Line(geom, fluxMat));

        // Upward magnetic flux arrow inside core
        const upCone = new THREE.Mesh(coneGeo, arrowMat);
        upCone.position.set(ca * rIn, 0, sa * rIn);
        this.emFieldGroup.add(upCone);

        // Downward return flux arrow outside coil
        const downCone = new THREE.Mesh(coneGeo, arrowMat);
        downCone.position.set(ca * rOut, 0, sa * rOut);
        downCone.rotation.x = Math.PI;
        this.emFieldGroup.add(downCone);
      }

      // Azimuthal induced eddy-current halos clinging to graphite susceptor skin
      const suscR = Math.min(r * 0.96, Math.max(r * 0.85, (this.config.loadingDiameter / 100) * r + 0.028));
      const eddyMat = new THREE.MeshBasicMaterial({ color: '#fb923c', transparent: true, opacity: 0.62 });
      for (const yFrac of [-0.28, -0.09, 0.09, 0.28]) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(suscR + 0.004, 0.0045, 8, 56), eddyMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.y = yFrac * h;
        this.emFieldGroup.add(ring);
      }
    } else if (hType === 'ecvi') {
      // 14 vertical DC Joule current conduction filaments from top electrode platen through stack to bottom electrode platen
      const loadH = loadingHeight(this.config);
      const halfLoad = (loadH * 0.5) * SCALE;
      const elecR = Math.min(r * 0.72, ((this.config.diameter * this.config.loadingDiameter) / 200) * SCALE * 0.85);
      const jMat = new THREE.LineBasicMaterial({ color: '#22d3ee', transparent: true, opacity: 0.82 });
      const arrowMat = new THREE.MeshBasicMaterial({ color: '#67e8f9' });
      const coneGeo = new THREE.ConeGeometry(0.010, 0.030, 8);

      const nRings = [
        { rad: 0.02, count: 1 },
        { rad: elecR * 0.45, count: 6 },
        { rad: elecR * 0.85, count: 8 },
      ];
      for (const grp of nRings) {
        for (let k = 0; k < grp.count; k++) {
          const ang = (k / grp.count) * Math.PI * 2;
          const px = Math.cos(ang) * grp.rad;
          const pz = Math.sin(ang) * grp.rad;
          const pts = [
            new THREE.Vector3(px, halfLoad + 0.015, pz),
            new THREE.Vector3(px, -halfLoad - 0.015, pz),
          ];
          this.emFieldGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), jMat));
          const arrow = new THREE.Mesh(coneGeo, arrowMat);
          arrow.position.set(px, 0, pz);
          arrow.rotation.x = Math.PI; // Downward + to -
          this.emFieldGroup.add(arrow);
        }
      }

      // Glowing anode (+) and cathode (-) potential rings on electrode platens
      const posRing = new THREE.Mesh(
        new THREE.TorusGeometry(elecR * 1.02, 0.006, 8, 48),
        new THREE.MeshBasicMaterial({ color: '#fb7185', transparent: true, opacity: 0.82 }),
      );
      posRing.rotation.x = Math.PI / 2;
      posRing.position.y = halfLoad + 0.015;

      const negRing = new THREE.Mesh(
        new THREE.TorusGeometry(elecR * 1.02, 0.006, 8, 48),
        new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.82 }),
      );
      negRing.rotation.x = Math.PI / 2;
      negRing.position.y = -(halfLoad + 0.015);
      this.emFieldGroup.add(posRing, negRing);
    }

    this.emFieldGroup.visible = this.lastMode === 'magnetic';
  }

  private sampleFieldAtPoint(
    mode: ViewMode,
    xMm: number,
    yMm: number,
    zMm: number,
    range: FieldRange,
  ): number {
    const sim = this.simulation;
    const voxel = sim?.voxel;
    const cfg = sim?.config ?? this.config;
    const frameIdx = this.stageFrameIndex;
    const widthMm = cfg.diameter;
    const heightMm = cfg.height;

    if (!voxel) {
      if (mode === 'density') return this.lastFrame?.mean ?? cfg.initialDensity;
      if (mode === 'porosity') return this.lastFrame?.porosity ?? (1 - cfg.initialDensity / cfg.fiberDensity) * 100;
      if (mode === 'temperature') return cfg.temperature;
      return (range.min + range.max) * 0.5;
    }

    const trilinear = (arr: Float32Array) =>
      sampleVoxelTrilinear(arr, voxel.nx, voxel.ny, voxel.nz, widthMm, heightMm, xMm, yMm, zMm,
        mode === 'density' || mode === 'porosity');

    if (mode === 'density') {
      return interpolateStageValue(voxel.densityFrames, frameIdx, trilinear, this.lastFrame?.mean ?? cfg.initialDensity);
    }
    if (mode === 'porosity') {
      if (voxel.porosityStages?.length) {
        return interpolateStageValue(voxel.porosityStages, frameIdx, trilinear, 80);
      }
      const rho = interpolateStageValue(voxel.densityFrames, frameIdx, trilinear, cfg.initialDensity);
      const eps0 = Math.max(0.02, 1 - cfg.initialDensity / cfg.fiberDensity);
      const depositedPorosity = Math.max(0, rho - cfg.initialDensity) / cfg.pyrocarbonDensity;
      return Math.max(0, Math.min(95, (eps0 - depositedPorosity) * 100));
    }
    if (mode === 'temperature') {
      if (voxel.temperatureStages?.length) {
        return interpolateStageValue(voxel.temperatureStages, frameIdx, trilinear, cfg.temperature);
      }
      if (voxel.temperature.length) {
        const v = trilinear(voxel.temperature);
        return v < 5 && cfg.temperature > 100 ? WORKER_CELL_TEMP_BASE + v * (cfg.temperature - WORKER_CELL_TEMP_BASE) : v;
      }
      return cfg.temperature;
    }
    if (mode === 'pressure') {
      if (voxel.pressureStages?.length) {
        return interpolateStageValue(voxel.pressureStages, frameIdx, trilinear, 0);
      }
      return 0;
    }
    if (mode === 'species') {
      if (this.speciesView === 'thiele') {
        return interpolateStageValue(voxel.thieleStages, frameIdx, trilinear, 0.4);
      }
      const stages =
        this.speciesView === 'c1'
          ? voxel.c1Stages
          : this.speciesView === 'c2'
            ? voxel.c2Stages
            : this.speciesView === 'c3'
              ? voxel.c3Stages
              : this.speciesView === 'c4'
                ? voxel.c4Stages
                : voxel.c5Stages;
      if (stages?.length) {
        return interpolateStageValue(stages, frameIdx, trilinear, 0);
      }
      return this.speciesView === 'c1' ? trilinear(voxel.concentration) * cfg.fraction : Number.NaN;
    }
    if (mode === 'magnetic') {
      if (cfg.heatingMode === 'resistance') return 0;
      if (this.emView === 'j') {
        return interpolateStageValue(voxel.jMagStages, frameIdx, trilinear, Number.NaN);
      }
      if (this.emView === 'q') {
        return interpolateStageValue(voxel.emPowerStages, frameIdx, trilinear, Number.NaN);
      }
      if (voxel.bMagStages?.length) {
        return interpolateStageValue(voxel.bMagStages, frameIdx, trilinear, 0);
      }
      if (voxel.magnetic?.length) {
        return trilinear(voxel.magnetic);
      }
      return 0;
    }
    // flow
    if (mode === 'deposition') return interpolateStageValue(voxel.depositionStages, frameIdx, trilinear, 0);
    if (voxel.speedStages?.length) {
      return interpolateStageValue(voxel.speedStages, frameIdx, trilinear, 0);
    }
    if (sim?.flow?.velocity?.length) {
      const f = sim.flow;
      const dx = widthMm / f.nx;
      const dy = heightMm / f.ny;
      const dz = widthMm / f.nz;
      const ix = Math.max(0, Math.min(f.nx - 1, Math.floor((xMm + widthMm * 0.5) / dx)));
      const iy = Math.max(0, Math.min(f.ny - 1, Math.floor((yMm + heightMm * 0.5) / dy)));
      const iz = Math.max(0, Math.min(f.nz - 1, Math.floor((zMm + widthMm * 0.5) / dz)));
      const base = ((iz * f.ny + iy) * f.nx + ix) * 3;
      return Math.hypot(f.velocity[base] ?? 0, f.velocity[base + 1] ?? 0, f.velocity[base + 2] ?? 0);
    }
    return 0;
  }

  private normalizePerceptual(val: number, range: FieldRange, mode: ViewMode): number {
    if (!Number.isFinite(val)) return 0;
    const span = Math.max(range.max - range.min, 1e-8);
    const raw = (val - range.min) / span;
    const linear = Math.max(0, Math.min(1, Number.isFinite(raw) ? raw : 0));
    if (mode === 'flow' || (mode === 'magnetic' && (this.emView === 'j' || this.emView === 'q'))) {
      return Math.sqrt(Math.max(0, linear));
    }
    return linear;
  }

  private refreshAppearance(): void {
    const mode = this.lastMode;
    const range = fieldBounds(this.simulation, mode, this.speciesView, this.lastFrameIndex, this.emView);
    const rawMeanTempC = this.simulation?.diagnostics?.feltMeanTempC ?? this.config.temperature;
    const meanTempC = Number.isFinite(rawMeanTempC) ? rawMeanTempC : this.config.temperature;

    const glowFactor = Math.min(1.5, Math.max(0, (meanTempC - 550) / 750) ** 1.8);
    const heaterGlowColor = temperatureToBlackbodyColor(Math.max(meanTempC + 60, 450));
    this.heaterMat.emissive.copy(heaterGlowColor);
    this.heaterMat.emissiveIntensity = this.renderStyle === 'realistic' ? glowFactor * 1.65 : glowFactor * 0.55;
    this.susceptorMat.emissive.copy(temperatureToBlackbodyColor(meanTempC));
    this.susceptorMat.emissiveIntensity =
      this.config.heatingMode === 'induction' && this.renderStyle === 'realistic' ? glowFactor * 1.1 : glowFactor * 0.2;

    const tmpColor = new THREE.Color();
    const bbColor = new THREE.Color();
    const feltBase = new THREE.Color('#21252d');
    const feltDensified = new THREE.Color('#343a46');
    const neutralSlate = new THREE.Color('#2b3340');

    const chamberFieldView =
      this.renderStyle === 'scientific' &&
      !this.cutaway &&
      (mode === 'pressure' || mode === 'temperature' || mode === 'flow' || mode === 'magnetic');

    for (const piece of this.pieces) {
      const coords = piece.vertexCoordsMm;
      const colorAttr = piece.mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
      const arr = colorAttr.array as Float32Array;
      const vCount = colorAttr.count;
      const isSelected = Boolean(this.selectedId && piece.objectId === this.selectedId);

      let meanDensPiece = this.config.initialDensity;
      let densAccum = 0;

      for (let i = 0; i < vCount; i++) {
        const vx = coords[i * 3];
        const vy = coords[i * 3 + 1];
        const vz = coords[i * 3 + 2];

        if (this.renderStyle === 'realistic') {
          const rawDens = this.sampleFieldAtPoint('density', vx, vy, vz, range);
          const dens = Number.isFinite(rawDens) ? rawDens : this.config.initialDensity;
          densAccum += dens;
          const dNorm = Math.max(0, Math.min(1, (dens - 0.15) / 1.7));
          tmpColor.copy(feltBase).lerp(feltDensified, dNorm);

          const rawTemp = this.simulation?.voxel?.temperatureStages?.length
            ? interpolateStageValue(
                this.simulation.voxel.temperatureStages,
                this.stageFrameIndex,
                a =>
                  sampleVoxelTrilinear(
                    a,
                    this.simulation!.voxel!.nx,
                    this.simulation!.voxel!.ny,
                    this.simulation!.voxel!.nz,
                    this.config.diameter,
                    this.config.height,
                    vx,
                    vy,
                    vz,
                  ),
                meanTempC,
              )
            : meanTempC;
          const vTemp = Number.isFinite(rawTemp) ? rawTemp : meanTempC;
          if (vTemp > 560) {
            temperatureToBlackbodyColor(vTemp, bbColor);
            const incand = Math.min(0.88, Math.max(0, (vTemp - 560) / 780) ** 1.7);
            tmpColor.lerp(bbColor, incand * 0.72);
          }
        } else if (mode === 'magnetic' && this.config.heatingMode === 'resistance') {
          tmpColor.copy(neutralSlate);
        } else {
          const val = this.sampleFieldAtPoint(mode, vx, vy, vz, range);
          const norm = this.normalizePerceptual(val, range, mode);
          sampleColormapColor(norm, this.colormap, tmpColor);
        }

        arr[i * 3] = Number.isFinite(tmpColor.r) ? tmpColor.r : 0.2;
        arr[i * 3 + 1] = Number.isFinite(tmpColor.g) ? tmpColor.g : 0.2;
        arr[i * 3 + 2] = Number.isFinite(tmpColor.b) ? tmpColor.b : 0.25;
      }

      if (this.renderStyle === 'realistic' && vCount > 0) {
        const candidateMean = densAccum / vCount;
        meanDensPiece = Number.isFinite(candidateMean) ? candidateMean : this.config.initialDensity;
      }

      colorAttr.needsUpdate = true;

      const mat = piece.mesh.material;
      if (this.renderStyle === 'realistic') {
        const dFrac = Math.max(0, Math.min(1, (meanDensPiece - 0.16) / 1.65));
        mat.transparent = false;
        mat.opacity = 1.0;
        mat.depthWrite = true;
        mat.roughness = 0.90 - 0.50 * dFrac;
        mat.metalness = 0.06 + 0.24 * dFrac;
        mat.emissive.copy(temperatureToBlackbodyColor(meanTempC));
        mat.emissiveIntensity = glowFactor * 0.52;
      } else {
        mat.transparent = chamberFieldView;
        mat.opacity = chamberFieldView ? 0.36 : 1.0;
        mat.depthWrite = !chamberFieldView;
        mat.roughness = 0.64;
        mat.metalness = 0.08;
        mat.emissive.setHex(isSelected ? 0x164e63 : 0x000000);
        mat.emissiveIntensity = isSelected ? 0.28 : 0.0;
      }
      mat.needsUpdate = true;
    }
  }

  private rebuildSlicePlane(): void {
    this.clearGroup(this.sliceGroup);
    this.sliceMesh = null;
    this.sliceBorder = null;

    if (this.sliceAxis === 'none') return;

    const widthM = this.config.diameter * SCALE;
    const heightM = this.config.height * SCALE;

    const w = widthM;
    const h = this.sliceAxis === 'xz' ? widthM : heightM;

    if (!this.sliceDataTex) {
      this.sliceDataTex = new THREE.DataTexture(this.sliceBytes, SLICE_TEX_W, SLICE_TEX_H, THREE.RGBAFormat);
      this.sliceDataTex.magFilter = THREE.LinearFilter;
      this.sliceDataTex.minFilter = THREE.LinearFilter;
      this.sliceDataTex.colorSpace = THREE.SRGBColorSpace;
    }

    const geom = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({
      map: this.sliceDataTex,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.renderOrder = 4;

    const hw = w * 0.5;
    const hh = h * 0.5;
    const borderPts = [
      new THREE.Vector3(-hw, -hh, 0),
      new THREE.Vector3(hw, -hh, 0),
      new THREE.Vector3(hw, hh, 0),
      new THREE.Vector3(-hw, hh, 0),
    ];
    const borderGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
    const borderMat = new THREE.LineBasicMaterial({ color: '#0284c7', transparent: true, opacity: 0.75 });
    const border = new THREE.LineLoop(borderGeo, borderMat);

    const offsetR = this.sliceOffset * (this.config.diameter * 0.48) * SCALE;
    const offsetY = this.sliceOffset * (this.config.height * 0.48) * SCALE;

    if (this.sliceAxis === 'xy') {
      const zShift = this.cutaway && Math.abs(offsetR) < 0.004 ? 0.0025 : 0;
      mesh.position.set(0, 0, offsetR + zShift);
      border.position.copy(mesh.position);
    } else if (this.sliceAxis === 'zy') {
      mesh.rotation.y = Math.PI / 2;
      mesh.position.set(offsetR, 0, 0);
      border.rotation.y = Math.PI / 2;
      border.position.copy(mesh.position);
    } else {
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set(0, offsetY, 0);
      border.rotation.x = -Math.PI / 2;
      border.position.copy(mesh.position);
    }

    this.sliceMesh = mesh;
    this.sliceBorder = border;
    this.sliceGroup.add(mesh, border);
  }

  private getSliceFieldKey(): keyof Slice2DFieldSet {
    if (this.lastMode === 'density') return 'density';
    if (this.lastMode === 'porosity') return 'porosity';
    if (this.lastMode === 'temperature') return 'temperature';
    if (this.lastMode === 'pressure') return 'pressure';
    if (this.lastMode === 'species') return this.speciesView;
    if (this.lastMode === 'magnetic') {
      if (this.emView === 'j') return 'currentDensity';
      if (this.emView === 'q') return 'emPower';
      return 'magnetic';
    }
    return 'speed';
  }

  private updateSliceTexture(): void {
    if (!this.sliceMesh || !this.sliceDataTex || this.sliceAxis === 'none') return;
    const sim = this.simulation;
    this.sliceMesh.visible = Boolean(sim?.voxel);
    if (!sim?.voxel) return;
    const range = fieldBounds(sim, this.lastMode, this.speciesView, this.lastFrameIndex, this.emView);
    const useNativeSlice2d =
      this.lastMode !== 'deposition' &&
      this.sliceAxis === 'xy' &&
      Math.abs(this.sliceOffset) < 0.08 &&
      Boolean(sim?.slice2d?.stages?.length);

    const fieldKey = this.getSliceFieldKey();
    const voxel = sim?.voxel;
    const cfg = sim?.config ?? this.config;
    const widthMm = cfg.diameter;
    const heightMm = cfg.height;

    const getVoxelStages = (): Float32Array[] | undefined => {
      if (!voxel) return undefined;
      if (this.lastMode === 'density') return voxel.densityFrames;
      if (this.lastMode === 'porosity') return voxel.porosityStages;
      if (this.lastMode === 'temperature') return voxel.temperatureStages;
      if (this.lastMode === 'pressure') return voxel.pressureStages;
      if (this.lastMode === 'deposition') return voxel.depositionStages;
      if (this.lastMode === 'species') {
        if (this.speciesView === 'c1') return voxel.c1Stages;
        if (this.speciesView === 'c2') return voxel.c2Stages;
        if (this.speciesView === 'c3') return voxel.c3Stages;
        if (this.speciesView === 'c4') return voxel.c4Stages;
        if (this.speciesView === 'c5') return voxel.c5Stages;
        return voxel.thieleStages;
      }
      if (this.lastMode === 'magnetic') {
        if (this.emView === 'j') return voxel.jMagStages;
        if (this.emView === 'q') return voxel.emPowerStages;
        return voxel.bMagStages;
      }
      return voxel.speedStages;
    };
    const vStages = getVoxelStages();

    const s2d = sim?.slice2d;
    const s2dStagePos = s2d?.stages?.length
      ? (Math.min(60, Math.max(0, this.stageFrameIndex)) / 60) * (s2d.stages.length - 1)
      : 0;
    const s2dLo = Math.floor(s2dStagePos);
    const s2dHi = s2d?.stages?.length ? Math.min(s2d.stages.length - 1, s2dLo + 1) : 0;
    const s2dAlpha = s2dStagePos - s2dLo;

    for (let py = 0; py < SLICE_TEX_H; py++) {
      const vNorm = py / (SLICE_TEX_H - 1);
      for (let px = 0; px < SLICE_TEX_W; px++) {
        const uNorm = px / (SLICE_TEX_W - 1);
        let val = range.min;

        if (useNativeSlice2d && s2d) {
          const arrLo = s2d.stages[s2dLo][fieldKey] ?? new Float32Array(s2d.nx * s2d.ny);
          const valLo = sampleSliceBilinear(arrLo, s2d.nx, s2d.ny, uNorm, vNorm);
          if (s2dLo !== s2dHi && s2dAlpha > 1e-4) {
            const arrHi = s2d.stages[s2dHi][fieldKey] ?? new Float32Array(s2d.nx * s2d.ny);
            const valHi = sampleSliceBilinear(arrHi, s2d.nx, s2d.ny, uNorm, vNorm);
            val = valLo * (1 - s2dAlpha) + valHi * s2dAlpha;
          } else {
            val = valLo;
          }
        } else if (voxel) {
          let xMm = 0;
          let yMm = 0;
          let zMm = 0;
          if (this.sliceAxis === 'xy') {
            xMm = (uNorm - 0.5) * widthMm;
            yMm = (vNorm - 0.5) * heightMm;
            zMm = this.sliceOffset * widthMm * 0.48;
          } else if (this.sliceAxis === 'zy') {
            xMm = this.sliceOffset * widthMm * 0.48;
            yMm = (vNorm - 0.5) * heightMm;
            zMm = (0.5 - uNorm) * widthMm;
          } else {
            xMm = (uNorm - 0.5) * widthMm;
            yMm = this.sliceOffset * heightMm * 0.48;
            zMm = (0.5 - vNorm) * widthMm;
          }
          if (vStages?.length) {
            val = interpolateStageValue(
              vStages,
              this.stageFrameIndex,
              a => sampleVoxelTrilinear(a, voxel.nx, voxel.ny, voxel.nz, widthMm, heightMm, xMm, yMm, zMm),
              range.min,
            );
          } else {
            val = this.sampleFieldAtPoint(this.lastMode, xMm, yMm, zMm, range);
          }
        }

        let inside = true;
        if (this.sliceAxis === 'xz') {
          const rx = uNorm - 0.5;
          const rz = vNorm - 0.5;
          inside = rx * rx + rz * rz <= 0.245;
        }

        const idx = (py * SLICE_TEX_W + px) * 4;
        if (!inside) {
          this.sliceBytes[idx] = 0;
          this.sliceBytes[idx + 1] = 0;
          this.sliceBytes[idx + 2] = 0;
          this.sliceBytes[idx + 3] = 0;
          continue;
        }

        if (this.lastMode === 'magnetic' && cfg.heatingMode === 'resistance') {
          this.sliceBytes[idx] = 26;
          this.sliceBytes[idx + 1] = 34;
          this.sliceBytes[idx + 2] = 48;
          this.sliceBytes[idx + 3] = 90;
          continue;
        }

        const norm = this.normalizePerceptual(val, range, this.lastMode);
        const [r, g, b] = sampleColormapRgb(norm, this.colormap);
        this.sliceBytes[idx] = r;
        this.sliceBytes[idx + 1] = g;
        this.sliceBytes[idx + 2] = b;

        const isFeltOnlyField = this.lastMode === 'density' || this.lastMode === 'porosity' || this.lastMode === 'deposition';
        const alpha = isFeltOnlyField && val < 0.02 ? 42 : 228;
        this.sliceBytes[idx + 3] = alpha;
      }
    }
    this.sliceDataTex.needsUpdate = true;
  }

  setFlow(flow?: FlowField, voxel?: VoxelFields, config: Config = this.config): void {
    this.flowField = flow;
    if (config) this.config = { ...config };
    void voxel;
    this.rebuildStreamlines();
    this.initTracers();
    this.requestRender();
  }

  private getCurrentStreamlines(): number[][][] | undefined {
    const stages = this.simulation?.streamlinesStages;
    if (!stages || stages.length === 0) return undefined;
    const idx = Math.min(stages.length - 1, Math.max(0, Math.round((this.stageFrameIndex / 60) * (stages.length - 1))));
    return stages[idx];
  }

  private rebuildStreamlines(): void {
    for (const line of this.streamlineLines) {
      line.geometry.dispose();
      (line.material as THREE.Material).dispose();
      this.flowGroup.remove(line);
    }
    this.streamlineLines = [];

    // Keep static wireframe guide curves subtle and visible ONLY in dedicated flow view
    if (this.lastMode !== 'flow') return;
    const streamlines = this.getCurrentStreamlines();
    if (!streamlines || streamlines.length === 0) return;

    let maxSpd = 0.01;
    for (const curve of streamlines) {
      for (const pt of curve) {
        if ((pt[3] ?? 0) > maxSpd) maxSpd = pt[3];
      }
    }

    const col = new THREE.Color();
    for (const curve of streamlines) {
      if (curve.length < 2) continue;
      const positions = new Float32Array(curve.length * 3);
      const colors = new Float32Array(curve.length * 3);
      for (let i = 0; i < curve.length; i++) {
        const [xm, ym, zm, spd = 0] = curve[i];
        positions[i * 3] = xm * SCALE;
        positions[i * 3 + 1] = ym * SCALE;
        positions[i * 3 + 2] = zm * SCALE;
        const norm = Math.sqrt(Math.max(0, Math.min(1, spd / maxSpd)));
        sampleColormapColor(norm, 'turbo', col);
        colors[i * 3] = col.r;
        colors[i * 3 + 1] = col.g;
        colors[i * 3 + 2] = col.b;
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.22,
      });
      const line = new THREE.Line(geom, mat);
      this.streamlineLines.push(line);
      this.flowGroup.add(line);
    }
  }

  private spawnParticleInInlet(i: number): void {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const route = this.config.route;
    const u1 = hash01(i * 3.17 + performance.now() * 0.00013);
    const u2 = hash01(i * 7.41 + 19.3);
    const u3 = hash01(i * 11.7 + 5.1);

    if (route === 'side') {
      const ang = u1 * Math.PI * 2;
      const radNoz = 0.026 * Math.sqrt(u2);
      this.tracerPositions[i * 3] = -(r + 0.09) + u3 * 0.09;
      this.tracerPositions[i * 3 + 1] = Math.cos(ang) * radNoz;
      this.tracerPositions[i * 3 + 2] = Math.sin(ang) * radNoz;
    } else {
      const ang = u1 * Math.PI * 2;
      const radNoz = Math.min(r * 0.22, 0.030) * Math.sqrt(u2);
      const ySign = route === 'bottom' ? -1 : 1;
      this.tracerPositions[i * 3] = Math.cos(ang) * radNoz;
      this.tracerPositions[i * 3 + 1] = ySign * (h * 0.5 + 0.08 - u3 * 0.09);
      this.tracerPositions[i * 3 + 2] = Math.sin(ang) * radNoz;
    }
    this.tracerAges[i] = 0;
  }

  private sampleBlowingVelocity(xW: number, yW: number, zW: number, seed: number): [number, number, number] {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const route = this.config.route;
    const widthM = this.config.diameter * 0.001;
    const heightM = this.config.height * 0.001;
    const xM = xW / SCALE * 0.001;
    const yM = yW / SCALE * 0.001;
    const zM = zW / SCALE * 0.001;
    const vChar = this.tracerCharSpeed;

    // 1) Inside Inlet Pipe Nozzle -> Scaled blowing jet spreading into inlet plenum
    if (route === 'bottom' && yW < -h * 0.45 && Math.hypot(xW, zW) < r * 0.35) {
      const progress = Math.max(0, (yW + h * 0.56) / (h * 0.11));
      const spread = vChar * 1.0 * progress;
      const rad = Math.max(Math.hypot(xW, zW), 1e-4);
      return [(xW / rad) * spread, vChar * 2.6, (zW / rad) * spread];
    }
    if (route === 'top' && yW > h * 0.45 && Math.hypot(xW, zW) < r * 0.35) {
      const progress = Math.max(0, (h * 0.56 - yW) / (h * 0.11));
      const spread = vChar * 1.0 * progress;
      const rad = Math.max(Math.hypot(xW, zW), 1e-4);
      return [(xW / rad) * spread, -vChar * 2.6, (zW / rad) * spread];
    }
    if (route === 'side' && xW < -r * 0.90) {
      const rad = Math.max(Math.hypot(yW, zW), 1e-4);
      return [vChar * 2.6, (yW / rad) * vChar * 0.4, (zW / rad) * vChar * 0.4];
    }

    // 2) Approaching Exhaust Port -> Smooth suction funnel exiting exhaust pipe
    if (route === 'bottom' && yW > h * 0.44) {
      const pullR = -(vChar * 2.2) * Math.min(1, Math.hypot(xW, zW) / (r * 0.5));
      const rad = Math.max(Math.hypot(xW, zW), 1e-4);
      return [(xW / rad) * pullR, vChar * 2.8, (zW / rad) * pullR];
    }
    if (route === 'top' && yW < -h * 0.44) {
      const pullR = -(vChar * 2.2) * Math.min(1, Math.hypot(xW, zW) / (r * 0.5));
      const rad = Math.max(Math.hypot(xW, zW), 1e-4);
      return [(xW / rad) * pullR, -vChar * 2.8, (zW / rad) * pullR];
    }
    if (route === 'side' && xW > r * 0.90) {
      const rad = Math.max(Math.hypot(yW, zW), 1e-4);
      return [vChar * 2.8, -(yW / rad) * vChar * 1.8, -(zW / rad) * vChar * 1.8];
    }

    // 3) Main chamber physical velocity field from FVM solver
    const velArr = this.simulation?.voxel?.velocityStages
      ? pickStageArray(this.simulation.voxel.velocityStages, this.stageFrameIndex)
      : this.flowField?.velocity;
    const voxel = this.simulation?.voxel;
    const nx = voxel?.nx ?? this.flowField?.nx ?? 24;
    const ny = voxel?.ny ?? this.flowField?.ny ?? 36;
    const nz = voxel?.nz ?? this.flowField?.nz ?? 24;

    let vx = 0;
    let vy = 0;
    let vz = 0;
    if (velArr && velArr.length >= nx * ny * nz * 3) {
      [vx, vy, vz] = sampleVelocityTrilinear(velArr, nx, ny, nz, widthM, heightM, xM, yM, zM);
    } else {
      vy = route === 'top' ? -vChar : route === 'bottom' ? vChar : 0;
      vx = route === 'side' ? vChar : 0;
    }

    const spd = Math.hypot(vx, vy, vz);
    // Natural organic swirl / convective plume dispersion proportional to chamber velocity
    const turb = Math.max(vChar * 0.16, spd * 0.24);
    const phi = seed * Math.PI * 2;
    vx += Math.sin(yW * 13.0 + zW * 9.0 + phi) * turb;
    vz += Math.cos(yW * 11.0 - xW * 9.0 + phi * 1.7) * turb;
    vy += Math.sin(xW * 10.0 + zW * 10.0 + phi * 0.5) * turb * 0.35;

    return [vx, vy, vz];
  }

  private initTracers(): void {
    if (this.tracerMesh) {
      this.tracerMesh.geometry.dispose();
      this.tracerMesh.material.dispose();
      this.flowGroup.remove(this.tracerMesh);
      this.tracerMesh = null;
    }

    const velStages = this.simulation?.voxel?.velocityStages;
    const velArr = velStages?.length ? velStages[velStages.length - 1] : this.flowField?.velocity;
    if (!velArr || velArr.length === 0) return;

    // Calibrate advection gain from 65th percentile active chamber speed so plumes transit inlet -> exhaust
    const activeSpeeds: number[] = [];
    const stride = Math.max(3, Math.floor(velArr.length / (3 * 2048)) * 3);
    for (let i = 0; i + 2 < velArr.length; i += stride) {
      const s = Math.hypot(velArr[i], velArr[i + 1], velArr[i + 2]);
      if (Number.isFinite(s) && s > 1e-4) activeSpeeds.push(s);
    }
    let vChar = 0.025;
    if (activeSpeeds.length > 0) {
      activeSpeeds.sort((a, b) => a - b);
      vChar = Math.max(0.002, activeSpeeds[Math.min(activeSpeeds.length - 1, Math.floor(activeSpeeds.length * 0.65))]);
    }
    this.tracerCharSpeed = vChar;
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const chamberSpanWorld = Math.max(h, r * 2);
    this.tracerAdvectScale = Math.max(1.8, Math.min(95.0, (chamberSpanWorld / 5.0) / vChar));

    const count = 340;
    // Slender aerodynamic streak cone (apex along +Y) aligned to local velocity
    const cone = new THREE.ConeGeometry(0.0044, 0.042, 6);
    const mat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.88 });
    const mesh = new THREE.InstancedMesh(cone, mat, count);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.tracerMesh = mesh;
    this.tracerPositions = new Float32Array(count * 3);
    this.tracerAges = new Float32Array(count);
    this.tracerMaxAges = new Float32Array(count);
    this.tracerSeeds = new Float32Array(count * 2);

    for (let i = 0; i < count; i++) {
      this.tracerSeeds[i * 2] = hash01(i * 1.37 + 0.1);
      this.tracerSeeds[i * 2 + 1] = hash01(i * 5.71 + 0.7);
      this.tracerMaxAges[i] = 6.2 + this.tracerSeeds[i * 2 + 1] * 5.8;
      this.spawnParticleInInlet(i);
    }

    this.flowGroup.add(mesh);
    this.flowGroup.visible = this.streamlinesVisible;

    // Warm up 96 staggered steps across full chamber height from inlet to exhaust
    const warmSteps = 96;
    for (let s = 0; s < warmSteps; s++) {
      for (let i = 0; i < count; i++) {
        if ((i % warmSteps) <= s) {
          this.advanceSingleParticle(i, 0.085);
        }
      }
    }
    this.updateTracerInstances();
  }

  private advanceSingleParticle(i: number, dt: number): void {
    const r = (this.config.diameter / 2) * SCALE;
    const h = this.config.height * SCALE;
    const route = this.config.route;

    let x = this.tracerPositions[i * 3];
    let y = this.tracerPositions[i * 3 + 1];
    let z = this.tracerPositions[i * 3 + 2];

    const [vx, vy, vz] = this.sampleBlowingVelocity(x, y, z, this.tracerSeeds[i * 2]);
    const spd = Math.hypot(vx, vy, vz);
    const advectGain = this.tracerAdvectScale;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(spd)) {
      this.spawnParticleInInlet(i);
      return;
    }

    x += vx * dt * advectGain;
    y += vy * dt * advectGain;
    z += vz * dt * advectGain;
    this.tracerAges[i] += dt;

    const exitedTop = route === 'bottom' && y > h * 0.5 + 0.11;
    const exitedBot = route === 'top' && y < -(h * 0.5 + 0.11);
    const exitedSide = route === 'side' && x > r + 0.11;
    const radialOut = route === 'side' ? Math.hypot(y, z) > h * 0.49 || x < -(r + 0.13) : Math.hypot(x, z) > r * 0.99 || Math.abs(y) > h * 0.5 + 0.13;

    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z) ||
      this.tracerAges[i] >= this.tracerMaxAges[i] ||
      exitedTop ||
      exitedBot ||
      exitedSide ||
      radialOut ||
      spd < 1e-6
    ) {
      this.spawnParticleInInlet(i);
    } else {
      this.tracerPositions[i * 3] = x;
      this.tracerPositions[i * 3 + 1] = y;
      this.tracerPositions[i * 3 + 2] = z;
    }
  }

  private updateTracerInstances(): void {
    const mesh = this.tracerMesh;
    if (!mesh) return;
    const count = mesh.count;
    const dummy = new THREE.Object3D();
    const dir = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);
    const col = new THREE.Color();
    const inletCol = new THREE.Color('#0284c7');
    const exhaustCol = new THREE.Color('#d97706');
    const spdRef = Math.max(this.tracerCharSpeed * 2.4, 0.005);

    for (let i = 0; i < count; i++) {
      const x = this.tracerPositions[i * 3];
      const y = this.tracerPositions[i * 3 + 1];
      const z = this.tracerPositions[i * 3 + 2];
      const [vx, vy, vz] = this.sampleBlowingVelocity(x, y, z, this.tracerSeeds[i * 2]);
      const spd = Math.hypot(vx, vy, vz);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(spd)) {
        dummy.position.set(0, 0, 0);
        dummy.quaternion.identity();
        dummy.scale.set(0, 0, 0);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        mesh.setColorAt(i, inletCol);
        continue;
      }

      if (spd > 1e-6) {
        dir.set(vx, vy, vz).normalize();
        dummy.quaternion.setFromUnitVectors(up, dir);
      } else {
        dummy.quaternion.identity();
      }
      dummy.position.set(x, y, z);

      // Elongate aerodynamic streak proportional to sqrt(speed); short wisps inside dense porous felt
      const spdNorm = Math.min(1, Math.sqrt(Math.max(0, spd / spdRef)));
      dummy.scale.set(0.75 + 0.25 * spdNorm, 0.35 + 1.35 * spdNorm, 0.75 + 0.25 * spdNorm);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      if (this.lastMode === 'flow') {
        sampleColormapColor(spdNorm, 'turbo', col);
      } else {
        const lifeNorm = Math.min(1, this.tracerAges[i] / Math.max(this.tracerMaxAges[i], 0.1));
        col.copy(inletCol).lerp(exhaustCol, lifeNorm * 0.72);
      }
      mesh.setColorAt(i, col);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }

  private stepTracers(dt: number): void {
    const mesh = this.tracerMesh;
    if (!mesh || !this.flowGroup.visible) return;
    for (let i = 0; i < mesh.count; i++) {
      this.advanceSingleParticle(i, dt);
    }
    this.updateTracerInstances();
  }

  private buildSensorProbes(sensors: SensorReading[]): void {
    this.sensorLabelSprites = [];
    this.clearGroup(this.sensorGroup);
    if (!this.sensorsVisible) return;

    const seen = new Map<string, { x: number; y: number; z: number; temp?: number }>();
    if (!sensors.length) {
      for (const { label, x, y, z } of sensorPositions(this.config)) seen.set(label, { x, y, z });
    }
    for (const s of sensors) {
      if (!seen.has(s.label)) {
        seen.set(s.label, { x: s.x, y: s.y, z: s.z });
      }
      if (s.quantity === 'temperature') {
        seen.get(s.label)!.temp = s.measured;
      }
    }

    const rEdge = (this.config.diameter * 0.5) * SCALE;
    let sensorTagIndex = 0;
    for (const [label, p] of seen) {
      const px = p.x * SCALE;
      const py = p.y * SCALE;
      const pz = p.z * SCALE;

      const isSelected = label === this.selectedSensorId;
      const beadColor = isSelected
        ? new THREE.Color('#38bdf8')
        : p.temp ? temperatureToBlackbodyColor(p.temp) : new THREE.Color('#38bdf8');
      const tip = new THREE.Mesh(
        new THREE.SphereGeometry(isSelected ? 0.017 : 0.013, 12, 12),
        new THREE.MeshBasicMaterial({ color: beadColor }),
      );
      tip.userData.spatialSelection = { target: 'sensor', id: label };
      tip.position.set(px, py, pz);

      const stemStart = new THREE.Vector3(px, py, pz);
      const radialDir = new THREE.Vector3(px, 0, pz);
      if (radialDir.lengthSq() < 1e-6) radialDir.set(1, 0, 0);
      radialDir.normalize();
      const stemEnd = new THREE.Vector3(radialDir.x * rEdge, py, radialDir.z * rEdge);
      const stemLen = stemStart.distanceTo(stemEnd);
      if (stemLen > 0.01) {
        const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.0045, 0.0045, stemLen, 8), this.ceramicMat);
        stem.position.copy(stemStart).lerp(stemEnd, 0.5);
        stem.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), stemEnd.clone().sub(stemStart).normalize());
        this.sensorGroup.add(stem);
      }
      const tag = makeLabelSprite(formatSensorLabel(label), '#0369a1');
      tag.userData.spatialSelection = tip.userData.spatialSelection;
      tag.position.copy(stemEnd).add(new THREE.Vector3(0, 0.025 + (sensorTagIndex % 3) * 0.024, (sensorTagIndex % 2 ? -1 : 1) * 0.018));
      this.sensorLabelSprites.push({ sprite: tag, rawLabel: label });
      sensorTagIndex++;
      this.sensorGroup.add(tip, tag);
    }
  }

  private clearGroup(group: THREE.Group): void {
    while (group.children.length > 0) {
      const obj = group.children[group.children.length - 1];
      group.remove(obj);
      obj.traverse(child => {
        if (child instanceof THREE.Sprite) {
          const material = child.material;
          material.map?.dispose();
          material.dispose();
        }
        if (child instanceof THREE.Mesh || child instanceof THREE.Line || child instanceof THREE.LineLoop) {
          child.geometry.dispose();
          const m = child.material;
          if (Array.isArray(m)) m.forEach(mm => mm.dispose());
          else if (
            m !== this.vesselWallMat &&
            m !== this.insulationMat &&
            m !== this.susceptorMat &&
            m !== this.fixtureMat &&
            m !== this.copperMat &&
            m !== this.steelMat &&
            m !== this.ceramicMat &&
            m !== this.heaterMat &&
            m !== this.feltBaseMat
          ) {
            m.dispose();
          }
        }
      });
    }
  }

  capture(): string {
    this.renderSceneSafe();
    return this.renderer.domElement.toDataURL('image/png');
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.animationId);
    window.clearTimeout(this.timerId);
    this.observer.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.onPointerDownDom);
    dom.removeEventListener('pointerup', this.onPointerUpDom);
    dom.removeEventListener('pointerleave', this.onPointerLeaveDom);
    dom.removeEventListener('pointermove', this.onPointerMoveDom);
    dom.removeEventListener('webglcontextlost', this.onContextLostDom);
    dom.removeEventListener('webglcontextrestored', this.onContextRestoredDom);
    this.transformControls.detach();
    this.transformControls.dispose();
    this.controls.dispose();
    this.clearGroup(this.shellGroup);
    this.clearGroup(this.hardwareGroup);
    this.clearGroup(this.copperGroup);
    this.clearGroup(this.porousGroup);
    this.clearGroup(this.sliceGroup);
    this.clearGroup(this.flowGroup);
    this.clearGroup(this.diagnosticGroup);
    this.clearGroup(this.emFieldGroup);
    this.clearGroup(this.sensorGroup);
    this.sliceDataTex?.dispose();
    this.textures.dispose();
    this.envTex.dispose();
    this.pmrem.dispose();
    this.composer?.dispose();
    this.renderer.dispose();
    dom.remove();
  }
}

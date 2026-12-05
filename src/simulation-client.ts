import SimulationWorker from '#simulation-worker';
import type { ArrangementObject } from './arrangement';
import type {
  CalibrationMetric,
  CalibrationResult,
  Config,
  Simulation,
  SimulationProgress,
  Slice2DFieldSet,
  SweepProgress,
  SweepResult,
} from './model';

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly requestId?: string;

  constructor(message: string, status: number, code?: string, requestId?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export interface BackendHealthStatus {
  online: boolean;
  engine?: string;
  version?: string;
  activeJobs?: number;
  cacheHits?: number;
}

let requestId = 0;
const pending = new Map<number, {
  resolve: (value: Simulation) => void;
  reject: (reason: Error) => void;
  onProgress?: (progress: SimulationProgress) => void;
}>();
let worker: Worker | null = null;

function getWorker(): Worker {
  if (!worker) {
    worker = new SimulationWorker();
    worker.onmessage = event => {
      const task = pending.get(event.data.id);
      if (!task) return;
      if (event.data.progress) {
        task.onProgress?.(event.data.progress);
        return;
      }
      pending.delete(event.data.id);
      if (event.data.error) task.reject(new Error(event.data.error));
      else task.resolve({ ...event.data.result, engine: 'worker-reduced' });
    };
    worker.onerror = () => {
      pending.forEach(task => task.reject(new Error('计算线程启动失败，请重新打开页面')));
      pending.clear();
    };
  }
  return worker;
}

export function decodeBase64Float32(b64: string): Float32Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function hydrateBackendSimulation(raw: any): Simulation {
  const decodeStageList = (list?: string[]): Float32Array[] | undefined =>
    Array.isArray(list) ? list.map(decodeBase64Float32) : undefined;

  const densityFrames = decodeStageList(raw.voxel?.densityStagesB64) ?? [];
  const temperatureStages = decodeStageList(raw.voxel?.temperatureStagesB64);
  const c1Stages = decodeStageList(raw.voxel?.c1StagesB64);
  const c2Stages = decodeStageList(raw.voxel?.c2StagesB64);
  const c3Stages = decodeStageList(raw.voxel?.c3StagesB64);
  const c4Stages = decodeStageList(raw.voxel?.c4StagesB64);
  const c5Stages = decodeStageList(raw.voxel?.c5StagesB64);
  const porosityStages = decodeStageList(raw.voxel?.porosityStagesB64);
  const thieleStages = decodeStageList(raw.voxel?.thieleStagesB64);
  const speedStages = decodeStageList(raw.voxel?.speedStagesB64);
  const pressureStages = decodeStageList(raw.voxel?.pressureStagesB64);
  const emPowerStages = decodeStageList(raw.voxel?.emPowerStagesB64);
  const jMagStages = decodeStageList(raw.voxel?.jMagStagesB64);
  const bMagStages = decodeStageList(raw.voxel?.bMagStagesB64);
  const velocityStages = decodeStageList(raw.voxel?.velocityStagesB64);

  const velocityArr = raw.flow?.velocityB64 ? decodeBase64Float32(raw.flow.velocityB64) : (raw.flow?.velocity ?? []);

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const hydratedSliceStages: Slice2DFieldSet[] = Array.isArray(raw.slice2d?.stages) ? raw.slice2d.stages.map((s: any) => ({
    density: decodeBase64Float32(s.density),
    porosity: decodeBase64Float32(s.porosity),
    temperature: decodeBase64Float32(s.temperature),
    c1: decodeBase64Float32(s.c1),
    c2: decodeBase64Float32(s.c2),
    c3: decodeBase64Float32(s.c3),
    c4: decodeBase64Float32(s.c4),
    c5: decodeBase64Float32(s.c5),
    thiele: decodeBase64Float32(s.thiele),
    speed: decodeBase64Float32(s.speed),
    pressure: decodeBase64Float32(s.pressure),
    magnetic: decodeBase64Float32(s.magnetic),
    emPower: decodeBase64Float32(s.emPower),
    currentDensity: decodeBase64Float32(s.currentDensity),
  })) : [];

  return {
    engine: 'python-fvm-coupled',
    solverModeUsed: raw.solverModeUsed,
    solverWarnings: Array.isArray(raw.solverWarnings) ? raw.solverWarnings : [],
    solverReductions: Array.isArray(raw.solverReductions) ? raw.solverReductions : [],
    elapsedMs: raw.elapsedMs,
    config: raw.config,
    cells: raw.cells ?? [],
    frames: raw.frames ?? [],
    volume: raw.volume,
    initialMass: raw.initialMass,
    flow: raw.flow ? {
      nx: raw.flow.nx,
      ny: raw.flow.ny,
      nz: raw.flow.nz,
      velocity: velocityArr,
      iterations: raw.flow.iterations,
      massImbalance: raw.flow.massImbalance,
      pressureDropPa: raw.flow.pressureDropPa,
      reynolds: raw.flow.reynolds,
    } : undefined,
    voxel: raw.voxel ? {
      nx: raw.voxel.nx,
      ny: raw.voxel.ny,
      nz: raw.voxel.nz,
      dx: raw.voxel.dx,
      dy: raw.voxel.dy,
      dz: raw.voxel.dz,
      densityFrames,
      concentration: c1Stages?.[c1Stages.length - 1] ?? new Float32Array(raw.voxel.nx * raw.voxel.ny * raw.voxel.nz),
      temperature: temperatureStages?.[temperatureStages.length - 1] ?? new Float32Array(raw.voxel.nx * raw.voxel.ny * raw.voxel.nz),
      magnetic: bMagStages?.[bMagStages.length - 1],
      maxMagnetic: raw.voxel.maxMagnetic,
      maxEmPower: raw.voxel.maxEmPower,
      stageTimes: raw.voxel.stageTimes,
      porosityStages,
      temperatureStages,
      c1Stages,
      c2Stages,
      c3Stages,
      c4Stages,
      c5Stages,
      thieleStages,
      speedStages,
      pressureStages,
      emPowerStages,
      jMagStages,
      bMagStages,
      velocityStages,
    } : undefined,
    slice2d: raw.slice2d ? {
      nx: raw.slice2d.nx,
      ny: raw.slice2d.ny,
      widthMm: raw.slice2d.widthMm,
      heightMm: raw.slice2d.heightMm,
      stageTimes: raw.slice2d.stageTimes,
      stages: hydratedSliceStages,
    } : undefined,
    streamlinesStages: raw.streamlinesStages,
    thicknessProfiles: raw.thicknessProfiles,
    sensors: raw.sensors,
    validation: raw.validation,
    diagnostics: raw.diagnostics,
  };
}

export async function checkBackendHealth(): Promise<BackendHealthStatus> {
  if (typeof window === 'undefined' || window.location.protocol === 'file:') {
    return { online: false };
  }
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 1600);
    const resp = await fetch('/api/health', { signal: controller.signal });
    window.clearTimeout(timer);
    if (!resp.ok) return { online: false };
    const data = await resp.json();
    return {
      online: data?.status === 'ok',
      engine: data?.engine,
      version: data?.version,
      activeJobs: typeof data?.activeJobs === 'number' ? data.activeJobs : undefined,
      cacheHits: typeof data?.cache?.hits === 'number' ? data.cache.hits : undefined,
    };
  } catch {
    return { online: false };
  }
}

export function calculateWorker(
  config: Config,
  arrangement?: ArrangementObject[],
  onProgress?: (progress: SimulationProgress) => void,
): Promise<Simulation> {
  return new Promise((resolve, reject) => {
    const id = ++requestId;
    pending.set(id, { resolve, reject, onProgress });
    getWorker().postMessage({ id, config, arrangement });
  });
}

function isUnreachableStatus(status: number): boolean {
  return status === 404 || status === 502 || status === 503 || status === 504;
}

function isDirectApiErrorStatus(status: number): boolean {
  return status === 400 || status === 422 || status === 429 || status === 500;
}

function isProxyTransportFailure(resp: Response): boolean {
  return resp.status === 500 && !(resp.headers.get('content-type') ?? '').includes('application/json');
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

async function parseApiError(resp: Response, fallbackMessage: string): Promise<ApiError> {
  const reqIdHeader = resp.headers.get('X-Request-ID') ?? undefined;
  const payload = await resp.json().catch(() => null) as {
    detail?: string;
    code?: string;
    requestId?: string;
  } | null;
  const msg = String(payload?.detail || fallbackMessage || `HTTP ${resp.status}`);
  return new ApiError(msg, resp.status, payload?.code, payload?.requestId ?? reqIdHeader);
}

async function readSseEvents<T>(
  body: ReadableStream<Uint8Array>,
  onProgress?: (payload: unknown) => void,
): Promise<T | null> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? '';
    for (const block of parts) {
      let dataLine = '';
      let eventName = 'message';
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith(':')) continue;
        if (line.startsWith('event:')) eventName = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;
      const payload = JSON.parse(dataLine);
      if (eventName === 'progress' && onProgress) {
        onProgress(payload);
      } else if (eventName === 'result') {
        return payload as T;
      } else if (eventName === 'cancelled') {
        const abortErr = new Error(payload?.message || '仿真任务已中止');
        abortErr.name = 'AbortError';
        throw abortErr;
      } else if (eventName === 'error') {
        throw new Error(payload?.message || '后端仿真出错');
      }
    }
  }
  return null;
}

export async function calculate(
  config: Config,
  arrangement?: ArrangementObject[],
  onProgress?: (progress: SimulationProgress) => void,
  signal?: AbortSignal,
): Promise<Simulation> {
  if (signal?.aborted) {
    const abortErr = new Error('仿真已取消');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  if (typeof window !== 'undefined' && window.location.protocol !== 'file:') {
    let fallbackToSyncEndpoint = false;
    let fallbackToWorker = false;

    try {
      const resp = await fetch('/api/simulate/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config, arrangement }),
        signal,
      });

      if (isProxyTransportFailure(resp)) {
        fallbackToWorker = true;
      } else if (isDirectApiErrorStatus(resp.status)) {
        throw await parseApiError(resp, `请求失败 (HTTP ${resp.status})`);
      } else if (resp.ok && resp.body) {
        const contentType = resp.headers.get('content-type') ?? '';
        if (contentType.includes('text/event-stream')) {
          const rawResult = await readSseEvents<unknown>(
            resp.body,
            payload => onProgress?.(payload as SimulationProgress),
          );
          if (rawResult) {
            return hydrateBackendSimulation(rawResult);
          }
          fallbackToSyncEndpoint = true;
        } else {
          fallbackToSyncEndpoint = true;
        }
      } else if (resp.status === 404) {
        fallbackToSyncEndpoint = true;
      } else if (isUnreachableStatus(resp.status)) {
        fallbackToWorker = true;
      } else {
        throw await parseApiError(resp, `后端响应异常 (HTTP ${resp.status})`);
      }
    } catch (err) {
      if (isAbortError(err) || err instanceof ApiError) {
        throw err;
      }
      if (err instanceof TypeError) {
        fallbackToWorker = true;
      } else {
        throw err;
      }
    }

    if (fallbackToSyncEndpoint && !fallbackToWorker) {
      try {
        const resp2 = await fetch('/api/simulate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ config, arrangement }),
          signal,
        });
        if (resp2.ok) {
          return hydrateBackendSimulation(await resp2.json());
        }
        if (isProxyTransportFailure(resp2)) {
          fallbackToWorker = true;
        } else if (isDirectApiErrorStatus(resp2.status)) {
          throw await parseApiError(resp2, `后端求解失败 (HTTP ${resp2.status})`);
        } else if (isUnreachableStatus(resp2.status)) {
          fallbackToWorker = true;
        } else {
          throw await parseApiError(resp2, `后端响应异常 (HTTP ${resp2.status})`);
        }
      } catch (err) {
        if (isAbortError(err) || err instanceof ApiError) {
          throw err;
        }
        if (err instanceof TypeError) {
          fallbackToWorker = true;
        } else {
          throw err;
        }
      }
    }
  }
  return calculateWorker(config, arrangement, onProgress);
}

export async function runCalibration(
  config: Config,
  metric: CalibrationMetric,
  rows: Array<{ timeHours: number; value: number; weight?: number }>,
  arrangement?: ArrangementObject[],
  signal?: AbortSignal,
): Promise<CalibrationResult> {
  if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
    throw new Error('离线单文件模式不支持论文数据标定，请启动 Python FVM 后端服务');
  }
  const points = rows.map(row => ({
    timeHours: row.timeHours,
    weight: row.weight ?? 1,
    [metric]: row.value,
  }));
  const resp = await fetch('/api/calibrate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ config, arrangement, points, useFastSurrogate: true }),
    signal,
  });
  if (!resp.ok) {
    throw await parseApiError(resp, '论文实验数据标定失败');
  }
  return (await resp.json()) as CalibrationResult;
}

export async function runSweep(
  config: Config,
  parameter: string,
  minValue: number,
  maxValue: number,
  steps = 6,
  arrangement?: ArrangementObject[],
  onProgress?: (progress: SweepProgress) => void,
  signal?: AbortSignal,
): Promise<SweepResult> {
  if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
    throw new Error('离线单文件模式不支持参数扫描，请启动 Python FVM 后端服务');
  }
  if (signal?.aborted) {
    const abortErr = new Error('参数扫描已取消');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  const body = JSON.stringify({ config, arrangement, parameter, minValue, maxValue, steps });
  const resp = await fetch('/api/sweep/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body,
    signal,
  });

  if (resp.status === 404) {
    const syncResp = await fetch('/api/sweep', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
      signal,
    });
    if (!syncResp.ok) {
      throw await parseApiError(syncResp, '参数扫描请求失败');
    }
    return (await syncResp.json()) as SweepResult;
  }

  if (!resp.ok) {
    throw await parseApiError(resp, '参数扫描请求失败');
  }

  if (resp.body && (resp.headers.get('content-type') ?? '').includes('text/event-stream')) {
    const streamed = await readSseEvents<SweepResult>(
      resp.body,
      payload => onProgress?.(payload as SweepProgress),
    );
    if (streamed) return streamed;
  }

  throw new Error('参数扫描响应不完整');
}

export async function runLiteratureValidation(fitSharedScale: boolean): Promise<any> {
  const response = await fetch(`/api/validation/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fitSharedScale, gridResolution: 'standard', macroSteps: 2 }),
  });
  if (!response.ok) throw await parseApiError(response, '文献交叉验证失败');
  return response.json();
}

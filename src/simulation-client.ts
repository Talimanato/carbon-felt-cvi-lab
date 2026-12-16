import SimulationWorker from '#simulation-worker';
import type { ArrangementObject } from './arrangement';
import type {
  CalibrationMetric,
  CalibrationResult,
  Config,
  MechanicsReport,
  OptimizationResult,
  Simulation,
  SimulationProgress,
  Slice2DFieldSet,
  SweepProgress,
  SweepResult,
  TwinReplayResult,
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
  authRequired?: boolean;
  googleConfigured?: boolean;
  storageMode?: string;
  blobEnabled?: boolean;
  queueMode?: string;
  openfoam?: {
    available: boolean;
    mode: 'native' | 'docker' | 'unavailable';
    image?: string | null;
    binary?: string | null;
    message?: string;
  };
}

export interface AuthUser {
  id: string;
  email: string;
  name: string;
  picture: string;
  role: string;
}

export interface AuthStatus {
  authRequired: boolean;
  googleConfigured: boolean;
  authenticated: boolean;
  user: AuthUser | null;
}

export interface PersistedJobSummary {
  id: string;
  userId?: string;
  kind: string;
  title: string;
  state: 'queued' | 'running' | 'cancelling' | 'cancelled' | 'failed' | 'complete';
  actor?: string;
  progress: SimulationProgress | null;
  hasResult?: boolean;
  error: string | null;
  createdAt: number;
  updatedAt: number;
  finishedAt?: number | null;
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

export async function requestStudy<T>(path: string, data?: object, signal?: AbortSignal): Promise<T> {
  const resp = await fetch(path, data
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data), signal }
    : { signal });
  if (!resp.ok) throw await parseApiError(resp, `研究请求失败 (HTTP ${resp.status})`);
  if (!resp.headers.get('content-type')?.includes('application/json')) throw new Error('此功能需要 Python FVM 后端。');
  return resp.json() as Promise<T>;
}

type JobStatus<T> = {
  state: 'queued' | 'running' | 'cancelling' | 'cancelled' | 'failed' | 'complete';
  progress: SimulationProgress | null;
  error: string | null;
  result?: T;
  arrangement?: ArrangementObject[] | null;
};

export async function calculateBackground(
  config: Config,
  arrangement: ArrangementObject[],
  signal: AbortSignal,
  onProgress: (progress: SimulationProgress) => void,
  remember: (jobId: string | null) => void,
  savedJob?: string,
): Promise<{ simulation: Simulation; arrangement: ArrangementObject[] | null }> {
  const jobId = savedJob ?? (await requestStudy<{ id: string }>('/api/jobs', { config, arrangement })).id;
  const job = await pollJob(jobId, signal, onProgress, remember);
  return { simulation: hydrateBackendSimulation(job.result), arrangement: job.arrangement ?? null };
}

export async function calculateBackgroundStudy<T>(kind: 'mesh-study' | 'uncertainty', data: object, signal: AbortSignal): Promise<T> {
  const { id } = await requestStudy<{ id: string }>('/api/jobs/' + kind, data);
  const job = await pollJob<T>(id, signal);
  return job.result!;
}

async function pollJob<T>(
  jobId: string, signal: AbortSignal,
  onProgress?: (progress: SimulationProgress) => void,
  remember?: (jobId: string | null) => void,
): Promise<JobStatus<T>> {
  if (!/^[\da-f]{32}$/.test(jobId)) throw new Error('后台作业编号无效。');
  const path = '/api/jobs/' + jobId;
  const cancel = () => { void fetch(path, { method: 'DELETE', keepalive: true }).catch(() => undefined); };
  remember?.(jobId);
  signal.addEventListener('abort', cancel, { once: true });
  if (signal.aborted) cancel();
  try {
    while (!signal.aborted) {
      const job = await requestStudy<JobStatus<T>>(path, undefined, signal);
      if (job.progress) onProgress?.(job.progress);
      if (job.state === 'complete') {
        const final = await requestStudy<JobStatus<T>>(path + '?result=true', undefined, signal);
        remember?.(null);
        if (final.result == null) throw new Error('后台作业没有返回结果。');
        return final;
      }
      if (job.state === 'failed') {
        remember?.(null);
        throw new Error(job.error ?? '后台作业失败。');
      }
      if (job.state === 'cancelled') break;
      await new Promise<void>(resolve => setTimeout(resolve, 1200));
    }
    remember?.(null);
    throw new DOMException('后台作业已取消', 'AbortError');
  } catch (error) {
    if (signal.aborted || (error instanceof ApiError && error.status === 404)) remember?.(null);
    throw error;
  } finally {
    signal.removeEventListener('abort', cancel);
  }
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
      depositionStages: decodeStageList(raw.voxel.depositionStagesB64),
      poreClosedStages: decodeStageList(raw.voxel.poreClosedStagesB64),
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
    provenance: raw.provenance,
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
      authRequired: Boolean(data?.authRequired),
      googleConfigured: Boolean(data?.googleConfigured),
      storageMode: typeof data?.storageMode === 'string' ? data.storageMode : undefined,
      blobEnabled: Boolean(data?.blobEnabled),
      queueMode: typeof data?.queueMode === 'string' ? data.queueMode : undefined,
    };
  } catch {
    return { online: false };
  }
}

export async function fetchAuthStatus(): Promise<AuthStatus> {
  if (typeof window === 'undefined' || window.location.protocol === 'file:') {
    return { authRequired: false, googleConfigured: false, authenticated: false, user: null };
  }
  try {
    const resp = await fetch('/api/auth/me', { credentials: 'same-origin' });
    if (!resp.ok) return { authRequired: false, googleConfigured: false, authenticated: false, user: null };
    const data = await resp.json();
    return {
      authRequired: Boolean(data?.authRequired),
      googleConfigured: Boolean(data?.googleConfigured),
      authenticated: Boolean(data?.authenticated),
      user: data?.user ?? null,
    };
  } catch {
    return { authRequired: false, googleConfigured: false, authenticated: false, user: null };
  }
}

export async function logoutUser(): Promise<void> {
  await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
}

export async function listBackgroundJobs(limit = 30): Promise<PersistedJobSummary[]> {
  const data = await requestStudy<{ jobs?: PersistedJobSummary[] }>(`/api/jobs?limit=${limit}`);
  return Array.isArray(data.jobs) ? data.jobs : [];
}

export async function fetchBackgroundJobResult(
  jobId: string,
): Promise<{ simulation: Simulation; arrangement: ArrangementObject[] | null }> {
  const data = await requestStudy<JobStatus<unknown>>(`/api/jobs/${encodeURIComponent(jobId)}?result=true`);
  if (data.result == null) throw new Error('该后台作业尚未生成可加载的仿真结果');
  return { simulation: hydrateBackendSimulation(data.result), arrangement: data.arrangement ?? null };
}

export async function cancelBackgroundJob(jobId: string): Promise<void> {
  const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
    credentials: 'same-origin',
  });
  if (!resp.ok) throw await parseApiError(resp, '中止后台任务失败');
}

export function calculateWorker(
  config: Config,
  arrangement?: ArrangementObject[],
  onProgress?: (progress: SimulationProgress) => void,
): Promise<Simulation> {
  if (config.inletControlMode === 'velocity') {
    return Promise.reject(new Error('给定入口速度模式 (velocity) 需要连接 Python FVM 后端，不支持离线浏览器精简核。'));
  }
  if (config.speciesConvergenceMode === 'adaptive') {
    return Promise.reject(new Error('自适应组分收敛需要连接 Python FVM 后端。'));
  }
  if ((config.microstructureModel ?? 'legacy') !== 'legacy' || (config.kineticsModel ?? 'legacy') !== 'legacy') {
    return Promise.reject(new Error('M3 微结构或动力学试算模型需要连接 Python FVM 后端，不支持离线浏览器精简核。'));
  }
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
  return status === 400 || status === 401 || status === 403 || status === 422 || status === 429 || status === 500;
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
  if (config.schedule.length) throw new Error('工艺时间表需要连接 Python FVM 后端。');
  if (config.feltMesh.length) throw new Error('STL 体素化求解需要连接 Python FVM 后端。');
  if (config.radiationMode === 'surface') throw new Error('面对面辐射需要连接 Python FVM 后端。');
  if (config.couplingMode === 'two-scale') throw new Error('两尺度求解需要连接 Python FVM 后端。');
  if (config.poreDiameterLogStd) throw new Error('双孔径扩散需要连接 Python FVM 后端。');
  if (config.hydrogenSiteSaturation || config.textureDensityCoupling) throw new Error('织构或双位点模型需要连接 Python FVM 后端。');
  if (config.surfaceActivationScale !== 1 || config.hydrogenInhibitionScale !== 1) {
    throw new Error('自定义活化能与氢抑制系数需要连接 Python FVM 后端。');
  }
  if (config.mechanismYaml) throw new Error('Cantera 气相机理需要连接 Python FVM 后端。');
  if (config.inletControlMode === 'velocity') {
    throw new Error('给定入口速度模式 (velocity) 需要连接 Python FVM 后端，不支持离线浏览器精简核。');
  }
  if (config.speciesConvergenceMode === 'adaptive') {
    throw new Error('自适应组分收敛需要连接 Python FVM 后端。');
  }
  if ((config.microstructureModel ?? 'legacy') !== 'legacy' || (config.kineticsModel ?? 'legacy') !== 'legacy') {
    throw new Error('M3 微结构或动力学试算模型需要连接 Python FVM 后端，不支持离线浏览器精简核。');
  }
  if ([config.permeabilityRadial, config.permeabilityAxial, config.diffusivityRadial, config.diffusivityAxial].some(value => value !== 1)) {
    throw new Error('定向渗透率和扩散需要连接 Python FVM 后端。');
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
  if (config.inletControlMode === 'velocity' && parameter === 'flow') {
    throw new Error('给定入口速度模式 (velocity) 不支持对标准流量 (flow) 执行参数扫描，请先切换为标准流量模式。');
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

export async function exportOpenFoamCase(config: Config, arrangement?: ArrangementObject[]): Promise<Blob> {
  const response = await fetch('/api/openfoam/export-case', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ config, arrangement }),
  });
  if (!response.ok) throw await parseApiError(response, '导出 OpenFOAM 算例包失败');
  return response.blob();
}

export async function runMechanicsAnalysis(
  config: Config,
  arrangement?: ArrangementObject[],
  signal?: AbortSignal,
): Promise<MechanicsReport> {
  return requestStudy<MechanicsReport>('/api/mechanics/analyze', { config, arrangement }, signal);
}

export async function runOptimization(
  config: Config,
  arrangement: ArrangementObject[] | undefined,
  variables: Array<{ name: string; minValue: number; maxValue: number }>,
  budget: number,
  targetDensity: number,
  signal?: AbortSignal,
): Promise<OptimizationResult> {
  const { id } = await requestStudy<{ id: string }>(
    '/api/jobs/optimize',
    { config, arrangement, variables, budget, targetDensity },
    signal,
  );
  const job = await pollJob<OptimizationResult>(id, signal ?? new AbortController().signal);
  return job.result!;
}

export async function replayDigitalTwin(
  payload: {
    name: string;
    furnaceId: string;
    config: Config;
    arrangement?: ArrangementObject[];
    plcCsv: string;
    qcCsv: string;
    calibrate: boolean;
    saveToArchive: boolean;
  },
  signal?: AbortSignal,
): Promise<TwinReplayResult> {
  return requestStudy<TwinReplayResult>('/api/twin/replay', payload, signal);
}

export async function listTwinRuns(): Promise<Array<{ id: string; name: string; furnaceId: string; calibratedScale?: number | null; metrics: { rmse: number; mae: number } }>> {
  const data = await requestStudy<{ runs: Array<{ id: string; name: string; furnaceId: string; calibratedScale?: number | null; metrics: { rmse: number; mae: number } }> }>('/api/twin/runs');
  return data.runs ?? [];
}

export async function deleteTwinRun(runId: string): Promise<void> {
  const resp = await fetch(`/api/twin/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' });
  if (!resp.ok) throw await parseApiError(resp, '删除炉次记录失败');
}

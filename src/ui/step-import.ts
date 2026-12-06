import StepWorker from '../step.worker?worker';

export async function readCenteredStep(file: File, up: string): Promise<number[]> {
  if (file.size > 2 * 1024 * 1024) throw new Error('STEP 文件最大为 2 MB。');
  const data = await file.arrayBuffer();
  const worker = new StepWorker();
  const timer = setTimeout(() => worker.dispatchEvent(new Event('timeout')), 30000);
  try {
    return await new Promise<number[]>((resolve, reject) => {
      worker.addEventListener('timeout', () => reject(new Error('STEP 三角化超时，可简化模型后重试。')), { once: true });
      worker.onerror = () => reject(new Error('无法启动 STEP 三角化。'));
      worker.onmessage = (event: MessageEvent<{ vertices?: number[]; error?: string }>) => {
        if (event.data.vertices) resolve(event.data.vertices);
        else reject(new Error(event.data.error ?? '无法读取 STEP 实体。'));
      };
      worker.postMessage({ data, up }, [data]);
    });
  } finally {
    clearTimeout(timer);
    worker.terminate();
  }
}

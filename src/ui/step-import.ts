import StepWorker from '../step.worker?worker';
import type { StepWorkerErrorCode } from '../step.worker';
import { t } from '../i18n.ts';

function stepWorkerError(code?: StepWorkerErrorCode, fallback?: string): string {
  if (code === 'noSolid') return t('import.stepNoSolid');
  if (code === 'triangleLimit') return t('import.stepSolid');
  return fallback || t('import.stepReadFail');
}

export async function readCenteredStep(file: File, up: string): Promise<number[]> {
  if (file.size > 2 * 1024 * 1024) throw new Error(t('import.stepSize'));
  const data = await file.arrayBuffer();
  const worker = new StepWorker();
  const timer = setTimeout(() => worker.dispatchEvent(new Event('timeout')), 30000);
  try {
    return await new Promise<number[]>((resolve, reject) => {
      worker.addEventListener('timeout', () => reject(new Error(t('import.stepTimeout'))), { once: true });
      worker.onerror = () => reject(new Error(t('import.stepStartFail')));
      worker.onmessage = (event: MessageEvent<{ vertices?: number[]; errorCode?: StepWorkerErrorCode; error?: string }>) => {
        if (event.data.vertices) resolve(event.data.vertices);
        else reject(new Error(stepWorkerError(event.data.errorCode, event.data.error)));
      };
      worker.postMessage({ data, up }, [data]);
    });
  } finally {
    clearTimeout(timer);
    worker.terminate();
  }
}

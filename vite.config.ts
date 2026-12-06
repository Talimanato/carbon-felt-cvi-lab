import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

export default defineConfig(({ mode }) => {
  const offline = mode === 'offline';
  const workerPath = fileURLToPath(new URL('./src/simulation.worker.ts', import.meta.url));
  let commit = process.env.VERCEL_GIT_COMMIT_SHA ?? '';
  if (!commit) {
    try {
      commit = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    } catch { /* Source archives may omit Git metadata. */ }
  }
  return {
    define: { __CVI_BUILD_COMMIT__: JSON.stringify(commit) },
    base: './',
    server: {
      proxy: {
        '/api': {
          target: 'http://127.0.0.1:8000',
          changeOrigin: true,
        },
      },
    },
    plugins: offline ? [viteSingleFile()] : [],
    resolve: { alias: { '#simulation-worker': workerPath + (offline ? '?worker&inline' : '?worker') } },
    build: {
      target: 'es2022',
      ...(offline ? { outDir: 'dist-offline', assetsInlineLimit: 1000000 } : {
        rollupOptions: {
          output: {
            manualChunks: id => id.includes('/three/build/three.core.js') ? 'three-core' : undefined,
          },
        },
      }),
    },
  };
});

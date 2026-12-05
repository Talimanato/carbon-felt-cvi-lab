import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { fileURLToPath } from 'node:url';

export default defineConfig(({ mode }) => {
  const offline = mode === 'offline';
  const workerPath = fileURLToPath(new URL('./src/simulation.worker.ts', import.meta.url));
  return {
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

<<<<<<< Updated upstream
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const httpTarget = (env.VITE_DEV_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
  const wsTarget = httpTarget.replace(/^http/, 'ws');

  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      proxy: {
        // The backend serves /api/health, /api/settings, /api/brain/test and
        // /api/metrics directly, so no path rewrite is needed.
        '/api': {
          target: httpTarget,
          changeOrigin: true,
        },
        '/ws/transcribe': {
          target: wsTarget,
          ws: true,
          changeOrigin: true,
        },
      },
    },
  };
});
=======
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const httpTarget = (env.VITE_DEV_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
  const wsTarget = httpTarget.replace(/^http/, 'ws');

  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      proxy: {
        // The backend serves /api/health, /api/settings, /api/brain/test and
        // /api/metrics directly, so no path rewrite is needed.
        '/api': {
          target: httpTarget,
          changeOrigin: true,
        },
        '/ws/transcribe': {
          target: wsTarget,
          ws: true,
          changeOrigin: true,
        },
      },
    },
  };
});
>>>>>>> Stashed changes

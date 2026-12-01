import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development the browser talks to this dev server, which forwards /api to the
// FastAPI backend, so no CORS setup is needed locally.
const BACKEND = process.env.BACKEND_URL || 'http://localhost:8000'

// https://vite.dev/config/
export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: BACKEND, changeOrigin: true },
    },
  },
})

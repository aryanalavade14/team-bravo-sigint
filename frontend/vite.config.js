import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // WebSocket stream from the Flask backend
      '/ws': { target: 'ws://localhost:5000', ws: true },
      // REST routes (/api/latest, /api/acoustic ...)
      '/api': { target: 'http://localhost:5000' },
    },
  },
})

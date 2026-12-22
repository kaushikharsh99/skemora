import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/three/') || id.includes('\\node_modules\\three\\')) {
            return 'vendor-three'
          }
          if (id.includes('/node_modules/framer-motion/') || id.includes('\\node_modules\\framer-motion\\')) {
            return 'vendor-motion'
          }
          if (id.includes('/node_modules/react/') || id.includes('/node_modules/react-dom/') || id.includes('\\node_modules\\react\\') || id.includes('\\node_modules\\react-dom\\')) {
            return 'vendor-react'
          }
          if (
            id.includes('/src/engine/semantic/') ||
            id.includes('/src/engine/spec.') ||
            id.includes('/src/engine/families/') ||
            id.includes('/src/engine/render/') ||
            id.includes('/src/engine/structural/') ||
            id.includes('/src/graph/') ||
            id.includes('\\src\\engine\\semantic\\') ||
            id.includes('\\src\\engine\\spec.') ||
            id.includes('\\src\\engine\\families\\') ||
            id.includes('\\src\\engine\\render\\') ||
            id.includes('\\src\\engine\\structural\\') ||
            id.includes('\\src\\graph\\')
          ) {
            return 'engine-core'
          }
          if (
            (id.includes('/src/modular/blocks/') || id.includes('\\src\\modular\\blocks\\')) &&
            !id.includes('atlas3d')
          ) {
            return 'modular-blocks'
          }
          if (
            (id.includes('/src/modular/compiler') ||
              id.includes('/src/modular/evidence/') ||
              id.includes('/src/modular/primitives/') ||
              id.includes('/src/modular/archetypes/') ||
              id.includes('/src/modular/custom/') ||
              id.includes('/src/engine/domains/') ||
              id.includes('\\src\\modular\\compiler') ||
              id.includes('\\src\\modular\\evidence\\') ||
              id.includes('\\src\\modular\\primitives\\') ||
              id.includes('\\src\\modular\\archetypes\\') ||
              id.includes('\\src\\modular\\custom\\') ||
              id.includes('\\src\\engine\\domains\\')) &&
            !id.includes('/custom/showcases/') &&
            !id.includes('\\custom\\showcases\\')
          ) {
            return 'modular-core'
          }
        },
      },
    },
  },
  server: {
    host: true,
    port: 5173,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test-setup.ts'],
  },
})

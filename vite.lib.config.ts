import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig({
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: true,
    assetsInlineLimit: 0,
    target: 'es2023',
    lib: {
      entry: {
        index: resolve(import.meta.dirname, 'src/index.ts'),
        'three/index': resolve(import.meta.dirname, 'src/three/index.ts'),
        'webgl/index': resolve(import.meta.dirname, 'src/webgl/index.ts'),
        'weights/index': resolve(import.meta.dirname, 'src/weights/index.ts'),
        'testing/index': resolve(import.meta.dirname, 'src/testing/index.ts'),
      },
      formats: ['es'],
    },
    rollupOptions: {
      external: ['three', 'three/webgpu', 'three/tsl', /^node:/],
      output: {
        entryFileNames: '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
      },
    },
  },
});

import { defineConfig } from 'vite';
import { crx } from '@crxjs/vite-plugin';
import { resolve } from 'path';
import manifest from './manifest.json';

export default defineConfig({
  plugins: [crx({ manifest })],
  build: {
    minify: false,
    sourcemap: true,
    target: 'es2022',
    rollupOptions: {
      input: {
        // CRXJS handles popup, background, content via manifest.
        // We explicitly add the offscreen document so its <script type="module"> is bundled.
        offscreen: resolve(__dirname, 'src/offscreen/index.html'),
      },
      output: {
        assetFileNames: 'assets/[name].[ext]',
        entryFileNames: 'assets/[name]-[hash].js',
        chunkFileNames: 'assets/[name]-[hash].js',
      },
    },
  },
  // Needed for ONNX Runtime WASM files — exclude from pre-bundling
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@xenova/transformers'],
  },
  worker: {
    format: 'es',
  },
  resolve: {
    alias: {
      // Ensure ONNX Runtime picks up the correct ESM build
      'onnxruntime-web': resolve(__dirname, 'node_modules/onnxruntime-web/dist/ort.all.min.mjs'),
    },
  },
});


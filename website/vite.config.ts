import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The page's design system is the taste-skill kit in public/assets/, loaded from index.html as plain
// files. Vite's own bundles go to _app/ so they never sit among the kit's files.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: 'dist',
    assetsDir: '_app',
    sourcemap: false,
  },
});

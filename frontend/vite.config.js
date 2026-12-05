import { defineConfig } from 'vite';

// IVI_PROTO=1 opens the variant comparison at the dev server root.
const protoRoot = {
  name: 'proto-root',
  configureServer(server) {
    if (!process.env.IVI_PROTO) return;
    server.middlewares.use((req, _res, next) => { if (req.url === '/') req.url = '/compare.html'; next(); });
  },
};

export default defineConfig({
  plugins: [protoRoot],
  server: { allowedHosts: ['.vercel.run', '.vusercontent.net', '.v0.build'], proxy: { '/api': process.env.IVI_API_ORIGIN || 'http://127.0.0.1:8765' } },
  build: { rollupOptions: { input: { main: 'index.html', prototype: 'prototype.html', compare: 'compare.html' } } },
});

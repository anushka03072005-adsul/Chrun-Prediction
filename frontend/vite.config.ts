/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs on :8000 (docker compose); /api/* is proxied to it, the same
// path the production nginx container proxies, so the app never hard-codes an API host.
// Read without @types/node (the config runs in Node, but the app's types are browser-only).
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env;
const API = env?.RETAINIQ_API ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    rollupOptions: {
      output: { manualChunks: { react: ["react", "react-dom", "react-router"], charts: ["recharts"] } },
    },
  },
  server: {
    port: 5173,
    proxy: { "/api": { target: API, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") } },
  },
  test: { environment: "jsdom", globals: true, setupFiles: ["src/test/setup.ts"] },
});

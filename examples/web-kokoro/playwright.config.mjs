import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './test',
  timeout: 180_000,
  use: { baseURL: 'http://127.0.0.1:5129' },
  webServer: {
    command: 'cargo run --locked --manifest-path ../../tools/vie-assets/Cargo.toml -- serve . --port 5129',
    url: 'http://127.0.0.1:5129',
  },
});

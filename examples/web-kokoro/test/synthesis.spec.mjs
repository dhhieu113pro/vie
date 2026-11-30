import { test, expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';

test('synthesizes non-silent Kokoro audio in WebAssembly', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Generate WAV' }).click();
  await expect(page.getByRole('status')).toHaveText('WAV ready.', { timeout: 170_000 });
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('link', { name: 'Download WAV' }).click(),
  ]);
  const wavPath = 'test-results/vie-web.wav';
  await download.saveAs(wavPath);
  const wav = await readFile(wavPath);
  expect(wav.toString('ascii', 0, 4)).toBe('RIFF');
  expect(wav.toString('ascii', 8, 12)).toBe('WAVE');
  expect(wav.readUInt16LE(20)).toBe(1);
  expect(wav.readUInt16LE(22)).toBe(1);
  expect(wav.readUInt32LE(24)).toBe(24_000);
  expect(wav.readUInt16LE(34)).toBe(16);
  expect(wav.readUInt32LE(40)).toBe(wav.length - 44);
  expect(wav.subarray(44).some((byte) => byte !== 0)).toBe(true);
});

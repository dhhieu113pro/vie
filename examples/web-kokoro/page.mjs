import { Kokoro } from './kokoro.mjs';

const button = document.querySelector('#generate');
const input = document.querySelector('#text');
const status = document.querySelector('[role=status]');
const audio = document.querySelector('audio');
const download = document.querySelector('#download');
let engine;
let url;

button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    if (!engine) {
      status.textContent = 'Loading Kokoro…';
      const root = new URL('./models/kokoro/', import.meta.url);
      const voice = await fetch(new URL('voices/af_heart.bin', root));
      if (!voice.ok) throw new Error(`Could not load af_heart (HTTP ${voice.status})`);
      engine = await Kokoro.load(new URL('onnx/model.onnx', root).href, new Uint8Array(await voice.arrayBuffer()));
    }
    status.textContent = 'Generating speech…';
    const wav = await engine.synthesize(input.value);
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
    audio.src = url;
    audio.hidden = false;
    download.href = url;
    download.hidden = false;
    status.textContent = 'WAV ready.';
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

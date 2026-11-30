import * as ort from './node_modules/onnxruntime-web/dist/ort.wasm.min.mjs';
import init, { KokoroVoice, kokoro_tokens } from './pkg/vie_web.js';

const sampleRate = 24_000;
const silenceLength = sampleRate / 10;

export class Kokoro {
  static async load(model, voiceBytes) {
    await init();
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(model, {
      executionProviders: ['wasm'],
    });
    const tokensInput = session.inputNames.find((name) => name === 'input_ids' || name === 'tokens');
    if (!tokensInput) {
      await session.release();
      throw new Error('Kokoro model is missing its token input');
    }
    try {
      return new Kokoro(session, tokensInput, new KokoroVoice(voiceBytes));
    } catch (error) {
      await session.release();
      throw error;
    }
  }

  constructor(session, tokensInput, voice) {
    this.session = session;
    this.tokensInput = tokensInput;
    this.voice = voice;
  }

  async synthesize(text, { language = 'en-us', speed = 1 } = {}) {
    if (!Number.isFinite(speed) || speed < 0.5 || speed > 2) {
      throw new RangeError('Speed must be between 0.5 and 2');
    }
    const chunks = [];
    for (const tokens of kokoro_tokens(text, language)) {
      const feeds = {
        [this.tokensInput]: new ort.Tensor('int64', tokens, [1, tokens.length]),
        style: new ort.Tensor('float32', this.voice.style(tokens.length - 2), [1, 256]),
        speed: new ort.Tensor('float32', Float32Array.of(speed), [1]),
      };
      const outputs = await this.session.run(feeds);
      const output = outputs[this.session.outputNames[0]];
      try {
        const pcm = output.data;
        const start = pcm.findIndex((sample) => Math.abs(sample) > 1e-3);
        const end = pcm.findLastIndex((sample) => Math.abs(sample) > 1e-3);
        if (chunks.length) chunks.push(new Float32Array(silenceLength));
        chunks.push(start < 0 ? pcm.slice(0, 1) : pcm.slice(start, end + 1));
      } finally {
        output.dispose();
      }
    }
    return wavBytes(chunks);
  }

  async close() {
    this.voice.free();
    await this.session.release();
  }
}

function wavBytes(chunks) {
  const frames = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  if (frames === 0) throw new Error('Kokoro returned no audio');
  const pcmBytes = frames * 2;
  const wav = new Uint8Array(44 + pcmBytes);
  const fields = new DataView(wav.buffer);
  const text = (offset, value) => wav.set(new TextEncoder().encode(value), offset);

  text(0, 'RIFF');
  fields.setUint32(4, 36 + pcmBytes, true);
  text(8, 'WAVEfmt ');
  fields.setUint32(16, 16, true);
  fields.setUint16(20, 1, true);
  fields.setUint16(22, 1, true);
  fields.setUint32(24, sampleRate, true);
  fields.setUint32(28, sampleRate * 2, true);
  fields.setUint16(32, 2, true);
  fields.setUint16(34, 16, true);
  text(36, 'data');
  fields.setUint32(40, pcmBytes, true);

  let offset = 44;
  for (const chunk of chunks) {
    for (const sample of chunk) {
      fields.setInt16(offset, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true);
      offset += 2;
    }
  }
  return wav;
}

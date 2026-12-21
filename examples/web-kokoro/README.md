# Kokoro in WebAssembly

Vie phonemizes text and prepares voice styles in Rust compiled to WebAssembly.
ONNX Runtime Web runs Kokoro inference with its WASM execution provider.
The page plays a generated WAV and offers it for download.

From the repository root, install Rust, Node.js, and curl. Build the
Rust module, install the browser runtime, and stage the hosted model pack.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --locked --version 0.2.126
cargo build --locked --release --target wasm32-unknown-unknown -p vie-web
wasm-bindgen --target web --out-dir examples/web-kokoro/pkg \
  target/wasm32-unknown-unknown/release/vie_web.wasm

cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack kokoro examples/web-kokoro/models
cd examples/web-kokoro
npm ci
cargo run --locked --manifest-path ../../tools/vie-assets/Cargo.toml -- serve . --port 5129
```

Open `http://127.0.0.1:5129` and select **Generate WAV**. The first run loads
the model, about 311 MB uncompressed. The example defaults to `af_heart`.
For a web project, pass your model URL and voice bytes to the example module.

```js
import { Kokoro } from './kokoro.mjs';

const voiceResponse = await fetch('./models/kokoro/voices/af_heart.bin');
if (!voiceResponse.ok) throw new Error('Could not fetch af_heart');
const voice = new Uint8Array(await voiceResponse.arrayBuffer());
const engine = await Kokoro.load('./models/kokoro/onnx/model.onnx', voice);
try {
  const wav = await engine.synthesize('Hello from Vie.');
  const audio = new Audio(URL.createObjectURL(new Blob([wav], { type: 'audio/wav' })));
  document.body.append(audio);
  audio.controls = true;
} finally {
  await engine.close();
}
```

The app can reuse the loaded engine for multiple utterances. The browser runs
inference locally. The example covers Kokoro with the native engine's
English and Spanish text front end. Select a voice and its matching language
when integrating the module.

To repeat the browser test, stop the example server and run these commands
from `examples/web-kokoro`.

```sh
npx playwright install --with-deps chromium
npm test
```

The test downloads and verifies `test-results/vie-web.wav`, a non-silent
mono PCM16 WAV at 24 kHz. The model, voices, and their notices are staged
from the hosted Kokoro pack.

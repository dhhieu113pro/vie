# Credits and third-party references

Thank you to hexgrad and ONNX Community, Phạm Nguyễn Ngọc Bảo and the
VieNeu contributors, and the Supertone team for the models, code, and
reference implementations that make Vie possible.

Vie-authored code uses [Apache-2.0](LICENSE). Component and model terms are
listed below. The registry source packages contain no ONNX weights or voice
packs. The smoke-test downloader records the exact model revisions.
[Model download manifest](scripts/fetch-smoke-models.py)

The Vie-hosted engine and voice ZIPs also include the upstream notices.
[Hosted pack manifest](https://termux.io.vn/tts-engine/v1.json)

## Kokoro

- **hexgrad** created Kokoro-82M. Vie uses its phoneme vocabulary and loads
  the ONNX graphs and voice styles published by **ONNX Community**. The
  original model and ONNX conversion declare Apache-2.0.
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
  · [Vocabulary provenance](crates/vie-kokoro/assets/README.md)
  · [Pinned ONNX conversion](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/1939ad2a8e416c0acfeecc08a694d14ef25f2231)
- Kokoro phonemization uses **MicheleYin's** Rust port `misaki-rs` 0.11.0
  under MIT. It builds on **hexgrad's** Misaki phonemizer, which uses
  Apache-2.0.
  [Misaki Rust port](https://github.com/MicheleYin/misaki-rs)
  · [Misaki](https://github.com/hexgrad/misaki)

## VieNeu Turbo and Nano

- **Phạm Nguyễn Ngọc Bảo** created VieNeu-TTS. The Turbo Rust inference
  path follows the `vieneu` 3.7.1 SDK and its `onnx_runtime_lite.py`
  reference. The SDK and official Turbo and Nano model cards declare
  Apache-2.0.
  [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS)
  · [SDK 3.7.1](https://pypi.org/project/vieneu/3.7.1/)
  · [Pinned Turbo voice source](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/tree/61b85e3d937fbbacb387714180e8182823512523)
  · [Pinned Nano models](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano/tree/aba295eb96a6fa6003ebe417cc1f2802a7adc1dc)
- CI fetches its Turbo inference graphs from the enhanced export maintained
  by **dhhieu114**. The pinned mirror has no license declaration in its
  model metadata or a license file. The official Turbo model card identifies
  the terms for its own files.
  [Pinned enhanced Turbo export](https://huggingface.co/dhhieu114/vieneu-v3-turbo-enhanced/tree/72c9a645ef18513ec5996f34ec0b3e03849da3e8)
- VieNeu phonemization uses **Phạm Nguyễn Ngọc Bảo and the sea-g2p
  contributors'** C ABI and model data. Turbo decoding uses the **OpenMOSS
  Team's** MOSS-Audio-Tokenizer-Nano ONNX codec. Both projects declare
  Apache-2.0.
  [Pinned sea-g2p source](https://github.com/pnnbao97/sea-g2p/tree/e825173f235d08ea19315b2b279fb11153b44cea)
  · [Pinned MOSS ONNX codec](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/tree/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae)

## Supertonic 3

- **Supertone Inc.** created Supertonic. Vie's Rust port follows the
  Supertone sample inference code. The upstream SDK uses MIT, and the
  Supertonic crate includes the original MIT notice.
  [SDK](https://github.com/supertone-oss-archive/supertonic-py/tree/df0f9686dac7fbbde391b759e2ee5286a3737622)
  · [MIT notice](crates/vie-supertonic/LICENSE-SUPERTONE-MIT)
- The downloaded ONNX weights and voice styles are published under the
  **BigScience Open RAIL-M License** in the pinned Supertonic 3 archive.
  [Pinned model license](https://huggingface.co/supertone-oss-archive/supertonic-3/blob/aafc6e32416a594460b32413efc49d7fe4ce6d46/LICENSE)

## Shared runtime and audio libraries

| Library | Used for | Upstream terms |
| --- | --- | --- |
| [ONNX Runtime](https://github.com/Microsoft/onnxruntime/blob/main/LICENSE) | ONNX inference for every engine. CI uses 1.31.1 on desktop and Android, 1.23.2 on Intel macOS, and the 1.24.3 framework for iOS. | MIT and [binary third-party notices](https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt) |
| [`ort`](https://github.com/pykeio/ort) | Rust bindings and session management | MIT OR Apache-2.0 |
| [`libloading`](https://github.com/nagisa/rust_libloading/) | Loading the reader and sea-g2p dynamic libraries | ISC |
| [SoX Resampler Library](https://sourceforge.net/projects/soxr/) by Rob Sykes and the SoXR contributors | VieNeu reference audio resampling with libsoxr 0.1.3 | LGPL-2.1-or-later, per the source archive's `LICENCE` |
| [`soxr`](https://github.com/haileys/soxr-rs) and [`libsoxr-sys`](https://github.com/lrbalt/libsoxr-sys) | Rust resampling wrapper and bindings. Vie's vendored binding adds Windows library discovery. | LGPL-2.1 and [LGPL-2.0](vendor/libsoxr-sys/LICENSE), respectively, as declared by the crates |
| [`knf-rs`](https://github.com/thewh1teagle/pyannote-rs) and [Kaldi native fbank](https://github.com/csukuangfj/kaldi-native-fbank) | Filterbanks for VieNeu speaker encoding | MIT for the Rust bindings and Apache-2.0 for Kaldi native fbank |
| [`tokenizers`](https://github.com/huggingface/tokenizers) and [`hound`](https://github.com/ruuda/hound) | Tokenization and WAV I/O | Apache-2.0 |
| [`realfft`](https://github.com/HEnquist/realfft) and [`num-complex`](https://github.com/rust-num/num-complex) | VieNeu denoising and FFT math | MIT and MIT OR Apache-2.0, respectively |
| [LLVM libc++](https://github.com/llvm/llvm-project/blob/main/libcxx/LICENSE.TXT) | Android NDK C++ runtime used by the native build | Apache-2.0 WITH LLVM-exception |

The [Cargo.lock](Cargo.lock) records all resolved Rust dependencies,
including JSON, regular expression, random number, Unicode, and archive
utilities and their transitive dependencies.


## Flutter and browser examples

| Library | Used for | Upstream terms |
| --- | --- | --- |
| [Flutter](https://github.com/flutter/flutter/blob/master/LICENSE) and [Material UI](https://pub.dev/packages/material_ui/license) | Flutter app and widgets | BSD-3-Clause |
| [Dart FFI](https://pub.dev/packages/ffi/license) | Dart bindings to the Vie reader | BSD-3-Clause |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | Kokoro inference in the browser with the WebAssembly execution provider | MIT |
| [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) | Rust and JavaScript bindings for the web example | MIT OR Apache-2.0 |
| [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) | Chromium speech synthesis test | Apache-2.0 |

# vieneu-supertonic

Native Rust engine for Supertonic 3 (31 languages, CPU, ONNX Runtime), used
as the foreign-language voice behind vineu-rs.

## Model files

`models/supertonic/` is **not committed** (`models/` is git-ignored). Populate
it from Hugging Face `supertone-oss-archive/supertonic-3` at pinned revision
`aafc6e32416a594460b32413efc49d7fe4ce6d46`:

- `onnx/duration_predictor.onnx`
- `onnx/text_encoder.onnx`
- `onnx/vector_estimator.onnx`
- `onnx/vocoder.onnx`
- `onnx/tts.json`
- `onnx/unicode_indexer.json`
- `voice_styles/F1.json` … `F5.json`, `M1.json` … `M5.json`

Weights are OpenRAIL-M licensed; check the model's LICENSE before
redistribution. Requires an ONNX Runtime dylib via `ORT_DYLIB_PATH`.

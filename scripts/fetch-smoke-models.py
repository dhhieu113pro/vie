"""Fetch pinned upstream files needed for one utterance per engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

HF = "https://huggingface.co"
MOSS = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/resolve/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"
TURBO = "dhhieu114/vieneu-v3-turbo-enhanced/resolve/72c9a645ef18513ec5996f34ec0b3e03849da3e8"
NANO = "pnnbao-ump/VieNeu-TTS-v3-Nano/resolve/aba295eb96a6fa6003ebe417cc1f2802a7adc1dc"
VOICES = "pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/61b85e3d937fbbacb387714180e8182823512523"
KOKORO = "onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231"
SUPERTONIC = "supertone-oss-archive/supertonic-3/resolve/aafc6e32416a594460b32413efc49d7fe4ce6d46"


def files(repo, dest, *names, prefix=""):
    return [(f"{HF}/{repo}/{prefix}{name}", f"{dest}/{name}") for name in names]


ASSETS = [
    ("https://raw.githubusercontent.com/pnnbao97/sea-g2p/e825173f235d08ea19315b2b279fb11153b44cea/python/sea_g2p/sea_g2p.bin",
     "sea_g2p.bin"),
    *files(MOSS, "moss_onnx", "moss_audio_tokenizer_decode_full.onnx",
           "moss_audio_tokenizer_decode_shared.data", "moss_audio_tokenizer_decode_step.onnx",
           "moss_audio_tokenizer_encode.onnx", "moss_audio_tokenizer_encode.data"),
    *files(TURBO, "vieneu_turbo", "config.json", "tokenizer.json",
           "vieneu_acoustic_cached.onnx", "vieneu_backbone_shared.data",
           "vieneu_decode_step.onnx", "vieneu_prefill.onnx", "vieneu_v3_heads.npz",
           prefix="onnx_update/"),
    *files(TURBO, "vieneu_turbo", "denoiser.onnx", "speaker_encoder.onnx"),
    *files(NANO, "vieneu_nano", "config.json", "constants.npz", "codec_decoder.onnx",
           "codec_encoder.onnx", "denoiser.onnx", "duration_predictor.onnx",
           "reference_encoder.onnx", "speaker_encoder.onnx", "text_encoder.onnx",
           "vector_estimator.onnx"),
    *files(VOICES, "voices/ngoc_huyen", "ref_codes.txt", "speaker.emb.txt",
           prefix="gguf/voices/ngoc_huyen/"),
    *files(KOKORO, "kokoro", "onnx/model.onnx", "voices/af_heart.bin"),
    *files(SUPERTONIC, "supertonic", "onnx/tts.json", "onnx/unicode_indexer.json",
           "onnx/duration_predictor.onnx", "onnx/text_encoder.onnx",
           "onnx/vector_estimator.onnx", "onnx/vocoder.onnx"),
    *files(SUPERTONIC, "supertonic",
           *(f"voice_styles/{voice}.json"
             for voice in ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"))),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    def fetch(asset):
        url, name = asset
        destination = args.output / name
        if destination.is_file() and destination.stat().st_size:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "20",
                        url, "-o", str(partial)], check=True)
        if not partial.stat().st_size:
            raise ValueError(f"empty model file: {name}")
        partial.replace(destination)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, ASSETS))


if __name__ == "__main__":
    main()

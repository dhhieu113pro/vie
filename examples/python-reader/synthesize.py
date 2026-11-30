"""Generate a WAV with Vie's shared reader library using only Python's stdlib."""

import argparse
import ctypes as c
import json
import wave
from pathlib import Path

DEFAULTS = {
    "vieneu-turbo": ("Xin chào các bạn.", "ngoc_huyen", 48_000),
    "vieneu-nano": ("Xin chào các bạn.", "ngoc_huyen", 24_000),
    "kokoro": ("Hello from Vie.", "af_heart", 24_000),
    "supertonic-3": ("Hello from Vie.", "F1", 44_100),
}


def load_reader(path):
    lib = c.CDLL(str(path.resolve(strict=True)))
    error_pointer = c.POINTER(c.c_void_p)
    lib.vieneu_reader_open.argtypes = [c.c_char_p, error_pointer]
    lib.vieneu_reader_open.restype = c.c_void_p
    lib.vieneu_reader_synthesize.argtypes = [
        c.c_void_p, c.c_char_p, c.c_char_p, c.c_char_p, c.c_char_p,
        c.c_float, c.c_char_p, c.POINTER(c.c_double), error_pointer,
    ]
    lib.vieneu_reader_synthesize.restype = c.c_int
    lib.vieneu_reader_voices.argtypes = [c.c_void_p, c.c_char_p, error_pointer]
    lib.vieneu_reader_voices.restype = c.c_void_p
    lib.vieneu_reader_close.argtypes = [c.c_void_p]
    lib.vieneu_reader_close.restype = None
    lib.vieneu_free.argtypes = [c.c_void_p]
    lib.vieneu_free.restype = None
    return lib


def raise_reader_error(lib, error, operation):
    if not error.value:
        raise RuntimeError(f"{operation} failed")
    try:
        detail = c.string_at(error.value).decode("utf-8", errors="replace")
        raise RuntimeError(f"{operation} failed: {detail}")
    finally:
        lib.vieneu_free(error)


def list_voices(lib, reader, engine, models, error):
    result = lib.vieneu_reader_voices(reader, engine.encode(), c.byref(error))
    if not result:
        raise_reader_error(lib, error, "list voices")
    try:
        supported = json.loads(c.string_at(result))
    finally:
        lib.vieneu_free(result)

    if engine == "kokoro":
        installed = {p.stem for p in (models / "kokoro/voices").glob("*.bin") if p.is_file()}
    elif engine == "supertonic-3":
        installed = {p.stem for p in (models / "supertonic/voice_styles").glob("*.json") if p.is_file()}
    else:
        installed = {
            p.parent.name for p in (models / "voices").glob("*/ref_codes.txt")
            if p.is_file() and (p.parent / "speaker.emb.txt").is_file()
        }
    rows = [row for row in supported if row["id"] in installed]
    if not rows:
        raise RuntimeError(f"No {engine} voices installed in {models}")
    for row in rows:
        print(f'{row["id"]}\t{row["name"]}')


def verify_wav(path, rate):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, rate):
            raise RuntimeError(f"Expected mono 16-bit PCM at {rate} Hz in {path}")
        for block in iter(lambda: wav.readframes(4096), b""):
            if any(block):
                return
    raise RuntimeError(f"No non-silent PCM in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("engine", choices=DEFAULTS)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--voice")
    args = parser.parse_args()

    if not args.list_voices and args.output is None:
        parser.error("pass an output WAV path or --list-voices")

    default_text, default_voice, rate = DEFAULTS[args.engine]
    text = default_text if args.text is None else args.text
    voice = default_voice if args.voice is None else args.voice
    lib = load_reader(args.library)
    error = c.c_void_p()
    reader = lib.vieneu_reader_open(str(args.models.resolve()).encode(), c.byref(error))
    if not reader:
        raise_reader_error(lib, error, "open reader")

    try:
        if args.list_voices:
            list_voices(lib, reader, args.engine, args.models, error)
            return
        duration = c.c_double()
        status = lib.vieneu_reader_synthesize(
            reader, args.engine.encode(), text.encode(), voice.encode(), None,
            1.0, str(args.output.resolve()).encode(), c.byref(duration), c.byref(error),
        )
        if status != 0:
            raise_reader_error(lib, error, "synthesis")
        verify_wav(args.output, rate)
        print(f"{args.output} ({duration.value:.2f}s, mono PCM16 at {rate} Hz)")
    finally:
        lib.vieneu_reader_close(reader)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, OSError, RuntimeError, wave.Error) as exc:
        raise SystemExit(str(exc)) from exc

"""Generate a WAV with Vie's shared reader library using only Python's stdlib."""

import argparse
import ctypes as c
from pathlib import Path

DEFAULTS = {
    "vieneu-turbo": ("Xin chào các bạn.", "ngoc_huyen"),
    "vieneu-nano": ("Xin chào các bạn.", "ngoc_huyen"),
    "kokoro": ("Hello from Vie.", "af_heart"),
    "supertonic-3": ("Hello from Vie.", "F1"),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("engine", choices=DEFAULTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--voice")
    args = parser.parse_args()

    default_text, default_voice = DEFAULTS[args.engine]
    text = default_text if args.text is None else args.text
    voice = default_voice if args.voice is None else args.voice
    lib = load_reader(args.library)
    error = c.c_void_p()
    reader = lib.vieneu_reader_open(str(args.models.resolve()).encode(), c.byref(error))
    if not reader:
        raise_reader_error(lib, error, "open reader")

    try:
        duration = c.c_double()
        status = lib.vieneu_reader_synthesize(
            reader, args.engine.encode(), text.encode(), voice.encode(), None,
            1.0, str(args.output.resolve()).encode(), c.byref(duration), c.byref(error),
        )
        if status != 0:
            raise_reader_error(lib, error, "synthesis")
        print(f"{args.output} ({duration.value:.2f}s)")
    finally:
        lib.vieneu_reader_close(reader)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc

#!/usr/bin/env python3
"""Headless Vie Turbo baseline. PCM timestamps are not device playback times."""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
import platform
import struct
import statistics
import tempfile
import time
import wave

RATE = 48_000
AUDIBLE = 10 ** (-45 / 20)  # Fixed non-silence proxy, not linguistic detection.
PCM = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_float), C.c_size_t)
ERR = C.POINTER(C.c_void_p)

# Synthetic input. Sentence releases are explicit, avoiding a text heuristic
# in this baseline and keeping the same text/arrival schedule in every mode.
TRACE = [
    (0, "Hôm nay,", False),
    (120, " mình thử tính năng đọc tiếng Việt", False),
    (280, " ngay khi câu trả lời đang xuất hiện.", True),
    (540, "Sau đó, Vie sẽ đọc tiếp nội dung mới", False),
    (780, " mà không cần đợi hết cả đoạn văn.", True),
    (1100, "Bạn vẫn có thể bấm dừng", False),
    (1420, " bất cứ lúc nào đang nghe.", True),
    (2800, "", False),  # Explicit upstream EOF follows a synthetic stall.
]


def jobs(mode):
    if mode != "sentence-pcm":
        yield TRACE[-1][0], "".join(t for _, t, _ in TRACE)
        return
    chunks = []
    for at, text, end_sentence in TRACE:
        chunks.append(text)
        if end_sentence:
            yield at, "".join(chunks)
            chunks.clear()
    assert not "".join(chunks).strip(), "fixture has an uncommitted suffix"


class Reader:
    def __init__(self, library, models, voice):
        self.lib = C.CDLL(str(library))
        api = self.lib
        api.vieneu_reader_open.argtypes = [C.c_char_p, ERR]
        api.vieneu_reader_open.restype = C.c_void_p
        api.vieneu_reader_close.argtypes = [C.c_void_p]
        api.vieneu_reader_close.restype = None
        api.vieneu_free.argtypes = [C.c_void_p]
        api.vieneu_free.restype = None
        api.vieneu_reader_stream_turbo.argtypes = [
            C.c_void_p, C.c_char_p, C.c_char_p, C.c_uint64, PCM, ERR
        ]
        api.vieneu_reader_stream_turbo.restype = C.c_int
        api.vieneu_reader_synthesize.argtypes = [
            C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_char_p,
            C.c_float, C.c_char_p, C.POINTER(C.c_double), ERR,
        ]
        api.vieneu_reader_synthesize.restype = C.c_int
        self.voice = voice.encode() if voice else None
        self.stream_id = 0
        err = C.c_void_p()
        self.handle = api.vieneu_reader_open(str(models).encode(), C.byref(err))
        if not self.handle:
            self.fail(err)

    def close(self):
        if self.handle:
            self.lib.vieneu_reader_close(self.handle)
            self.handle = None

    def fail(self, error):
        try:
            msg = C.string_at(error).decode(errors="replace") if error else "unknown error"
        finally:
            if error:
                self.lib.vieneu_free(error)
        raise RuntimeError(msg)

    def pcm(self, text, emit):
        self.stream_id += 1
        err, callback_errors = C.c_void_p(), []

        @PCM
        def sink(samples, length):
            try:
                emit(samples, length)
                return 0
            except Exception as exc:
                callback_errors.append(exc)
                return 1

        result = self.lib.vieneu_reader_stream_turbo(
            self.handle, text.encode(), self.voice, self.stream_id, sink, C.byref(err)
        )
        if result:
            try:
                self.fail(err)
            except RuntimeError:
                if callback_errors:
                    raise callback_errors[0]
                raise
        if callback_errors:
            raise callback_errors[0]

    def wav(self, text, output):
        err = C.c_void_p()
        result = self.lib.vieneu_reader_synthesize(
            self.handle, b"vieneu-turbo", text.encode(), self.voice, None,
            1.0, str(output).encode(), None, C.byref(err)
        )
        if result:
            self.fail(err)


def run(reader, mode, temporaries):
    start = time.perf_counter()
    elapsed = lambda: (time.perf_counter() - start) * 1_000
    def wait_until(at):
        remaining = at - elapsed()
        if remaining > 0:
            time.sleep(remaining / 1_000)

    first_pcm = first_non_silent = first_call = first_commit = None
    first_job_complete = None
    samples = calls = 0
    active_ms = 0.0

    def emit(audio, length):
        nonlocal samples, first_pcm, first_non_silent
        if not length:
            return
        now = elapsed()
        if first_pcm is None:
            first_pcm = now
        if first_non_silent is None and any(abs(audio[i]) >= AUDIBLE for i in range(length)):
            first_non_silent = now
        samples += length

    for at, text in jobs(mode):
        wait_until(at)
        call = elapsed()
        if first_call is None:
            first_call = call
            first_commit = at
        calls += 1
        if mode == "full-wav":
            output = temporaries / "baseline.wav"
            reader.wav(text, output)
            completed = elapsed()
            with wave.open(str(output), "rb") as file:
                if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (RATE, 1, 2):
                    raise RuntimeError("unexpected WAV format")
                samples = file.getnframes()
                first_pcm = completed if samples else None
                data = file.readframes(samples)
                if any(abs(x) / 32768 >= AUDIBLE for (x,) in struct.iter_unpack("<h", data)):
                    first_non_silent = completed
            active_ms += completed - call
        else:
            reader.pcm(text, emit)
            active_ms += elapsed() - call
        if first_job_complete is None:
            first_job_complete = elapsed()
    if first_non_silent is None or not samples:
        raise RuntimeError("no non-silent PCM above the benchmark threshold")
    finished_ms = elapsed()
    wait_until(TRACE[-1][0])
    seconds = samples / RATE
    return dict(
        mode=mode, first_commit_available_ms=first_commit, first_call_ms=first_call,
        first_pcm_available_ms=first_pcm, first_non_silent_available_ms=first_non_silent,
        first_job_complete_ms=first_job_complete,
        call_to_non_silent_ms=first_non_silent-first_call, input_eof_ms=TRACE[-1][0],
        pcm_before_input_eof=first_non_silent < TRACE[-1][0],
        final_pcm_or_wav_available_ms=finished_ms, audio_seconds=seconds,
        active_rtf=active_ms / (1_000 * seconds), calls=calls,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path, help="absolute libvieffi path")
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--voice", help="actual installed Turbo voice slug")
    parser.add_argument("--core-revision", required=True, help="revision used to build the library")
    parser.add_argument("--model-revision", required=True, help="installed model pack revision")
    parser.add_argument("--app-revision", help="optional app checkout revision; app is not run")
    parser.add_argument("--repeat", type=int, default=5, help="warm repetitions per mode")
    parser.add_argument("--modes", nargs="+", default=["full-wav", "full-pcm", "sentence-pcm"],
                        choices=["full-wav", "full-pcm", "sentence-pcm"])
    parser.add_argument("--ort-version", help="runtime version used to run the library")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if not args.lib.is_file() or not args.models.is_dir():
        parser.error("--lib must be a file and --models must be a directory")
    print(json.dumps(dict(event="environment", system=platform.platform(),
                          core=args.core_revision, model=args.model_revision,
                          app=args.app_revision, voice=args.voice, sample_rate=RATE,
                          ort=args.ort_version, provider="cpu",
                          threshold_dbfs=-45, playback_measured=False)), flush=True)
    with tempfile.TemporaryDirectory(prefix="vie-live-reader-") as path:
        path = Path(path)
        for mode in args.modes:
            reader = Reader(args.lib.resolve(), args.models.resolve(), args.voice)
            try:
                first = run(reader, mode, path)
                print(json.dumps(dict(event="trial", phase="first_on_handle", **first)), flush=True)
                results = []
                for _ in range(args.repeat):
                    result = run(reader, mode, path)
                    results.append(result)
                    print(json.dumps(dict(event="trial", phase="warm", **result)), flush=True)
                data = sorted(x["first_non_silent_available_ms"] for x in results)
                print(json.dumps(dict(
                    event="summary", mode=mode, warm_trials=len(data),
                    non_silent_p50_ms=statistics.median(data),
                    non_silent_p95_ms=data[math.ceil(0.95 * len(data)) - 1] if len(data) >= 20 else None,
                    early_pcm_count=sum(x["pcm_before_input_eof"] for x in results),
                    median_active_rtf=statistics.median(x["active_rtf"] for x in results),
                )), flush=True)
            finally:
                reader.close()


if __name__ == "__main__":
    main()

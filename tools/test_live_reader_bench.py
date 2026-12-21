import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import live_reader_bench as bench


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, duration):
        self.now += duration

    def perf_counter(self):
        return self.now


class Reader:
    def __init__(self, clock):
        self.clock = clock

    def pcm(self, _text, emit):
        self.clock.sleep(0.050)
        emit([0.0], 1)
        self.clock.sleep(0.100)
        emit([0.125], 1)
        self.clock.sleep(0.200)


class BenchmarkTest(unittest.TestCase):
    def test_modes_speak_the_same_fixture(self):
        full = list(bench.jobs("full-pcm"))
        sentence = list(bench.jobs("sentence-pcm"))
        self.assertEqual(full, list(bench.jobs("full-wav")))
        self.assertEqual(full[0][1], "".join(text for _, text in sentence))
        self.assertLess(sentence[0][0], full[0][0])

    def test_non_silent_and_eof_are_separate(self):
        with tempfile.TemporaryDirectory() as root:
            for mode, early, calls in (("sentence-pcm", True, 3), ("full-pcm", False, 1)):
                with self.subTest(mode=mode):
                    clock = Clock()
                    with patch.object(bench, "time", clock):
                        row = bench.run(Reader(clock), mode, Path(root))
                    self.assertAlmostEqual(row["call_to_non_silent_ms"], 150)
                    self.assertLess(row["first_pcm_available_ms"], row["first_non_silent_available_ms"])
                    self.assertEqual(row["pcm_before_input_eof"], early)
                    self.assertEqual(row["calls"], calls)
                    self.assertGreater(row["first_job_complete_ms"], row["first_non_silent_available_ms"])


if __name__ == "__main__":
    unittest.main()

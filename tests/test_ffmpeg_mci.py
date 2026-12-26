"""Error handling for the optional FFmpeg backend; no model weights needed."""
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from model.ffmpeg_mci import FFmpegMCI


class FFmpegMCIErrors(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((32, 32, 3), np.uint8)

    def backend(self):
        with patch("model.ffmpeg_mci.shutil.which", return_value="/fake/ffmpeg"):
            return FFmpegMCI()

    def test_missing_executable(self):
        with patch("model.ffmpeg_mci.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "requires ffmpeg"):
                FFmpegMCI()

    def test_timeout_is_explicit(self):
        with patch("model.ffmpeg_mci.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("ffmpeg", 60)):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.backend().interpolate(self.frames, self.frames, 2)

    def test_failed_process_keeps_diagnostic(self):
        result = subprocess.CompletedProcess([], 1, b"", b"missing minterpolate")
        with patch("model.ffmpeg_mci.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "missing minterpolate"):
                self.backend().interpolate(self.frames, self.frames, 2)

    def test_incomplete_output_is_rejected(self):
        result = subprocess.CompletedProcess([], 0, b"short", b"")
        with patch("model.ffmpeg_mci.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "expected"):
                self.backend().interpolate(self.frames, self.frames, 2)


if __name__ == "__main__":
    unittest.main()

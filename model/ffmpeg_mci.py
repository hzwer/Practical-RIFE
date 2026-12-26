"""Optional FFmpeg MCI search16 backend on decoded RGB frames."""
import shutil
import subprocess

import cv2
import numpy as np


class FFmpegMCI:
    def __init__(self):
        self.binary = shutil.which("ffmpeg")
        if self.binary is None:
            raise RuntimeError("--backend ffmpeg-mci requires ffmpeg on PATH")

    def interpolate(self, a, b, multi):
        if (a.dtype != np.uint8 or b.dtype != np.uint8 or a.shape != b.shape
                or a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 32):
            raise ValueError("FFmpeg MCI requires matching RGB uint8 frames at least 32x32")
        if multi < 2:
            raise ValueError("multi must be at least 2")
        h, w = a.shape[:2]
        # [A,A,B,B] at 2Hz: the genuine interval is [.5,1] seconds.
        # At 2*multi Hz its interior frames have indices multi+1 .. 2*multi-1.
        filters = (
            "format=yuv444p,"
            f"minterpolate=fps={2*multi}:mi_mode=mci:mc_mode=aobmc:"
            "me_mode=bilat:me=epzs:mb_size=16:search_param=16:vsbmc=0:scd=none,"
            f"trim=start_frame={multi+1}:end_frame={2*multi},"
            "setpts=PTS-STARTPTS"
        )
        command = [
            self.binary, "-hide_banner", "-loglevel", "error",
            "-filter_threads", "1", "-threads", "1",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{w}x{h}", "-framerate", "2", "-i", "pipe:0",
            "-vf", filters, "-an", "-fps_mode", "passthrough", "-frames:v", str(multi-1),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        try:
            result = subprocess.run(
                command, input=b"".join(frame.tobytes() for frame in (a, a, b, b)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("FFmpeg MCI timed out after 60 seconds") from error
        if result.returncode:
            raise RuntimeError("FFmpeg MCI failed: " + result.stderr.decode(errors="replace")[-2000:])
        expected = (multi-1)*h*w*3
        if len(result.stdout) != expected:
            raise RuntimeError(
                f"FFmpeg MCI returned {len(result.stdout)} bytes; expected {expected}"
            )
        frames = np.frombuffer(result.stdout, np.uint8).reshape(multi-1, h, w, 3)
        return [frame.copy() for frame in frames]


def read_rgb_video(path):
    """Decode the optional backend's input without requiring sk-video."""
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open input video: " + path)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()

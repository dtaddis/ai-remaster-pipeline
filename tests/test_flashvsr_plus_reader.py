"""The FlashVSR+ worker's FrameReader must start each chunk on exactly its first frame.

Its half-frame-early seek with rawvideo's default cfr timing repeated the first frame when the
source has AAC audio (whose priming shifts the seek), so the chunk ran one frame late and lost its
last frame (29 of 64 chunks of a feature, Dec 2026). Without audio the bug does not show."""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL_FFMPEG = ROOT / ".cache" / "tools" / "ffmpeg" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
FFMPEG = str(LOCAL_FFMPEG) if LOCAL_FFMPEG.exists() else shutil.which("ffmpeg")
FPS = Fraction(24000, 1001)
FRAMES = 120


def load_worker():
    spec = importlib.util.spec_from_file_location("flashvsr_plus_worker", ROOT / "scripts" / "flashvsr_plus_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(FFMPEG and importlib.util.find_spec("torch"), "needs ffmpeg and torch (the worker imports it)")
class FrameReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        # An H.264 MP4 with B-frames at 23.976 fps whose frame n is a flat grey of luma 16 + n, with AAC audio.
        cls.video = Path(cls.tmp.name) / "numbered.mp4"
        subprocess.run([
            FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s=64x32:r={FPS.numerator}/{FPS.denominator}",
            "-f", "lavfi", "-i", "sine=f=440:r=48000",
            "-vf", "geq=lum='16+N':cb=128:cr=128", "-frames:v", str(FRAMES),
            "-c:v", "libx264", "-bf", "3", "-g", "48", "-qp", "0", "-pix_fmt", "yuv420p", "-video_track_timescale", "24000",
            "-c:a", "aac", "-shortest", str(cls.video),
        ], check=True)
        cls.worker = load_worker()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def levels(self, start: int, count: int) -> list[float]:
        reader = self.worker.FrameReader(FFMPEG, str(self.video), start, count, FPS, 64, 32)
        try:
            return [round(float(np.mean(frame[..., 0])), 1) for frame in reader.read(count)]
        finally:
            reader.close()

    def test_every_chunk_start_reads_its_own_frames(self) -> None:
        every = self.levels(0, FRAMES)  # from frame 0 there is no seek: the reference
        self.assertEqual(len(set(every)), FRAMES)
        late = []
        for start in range(1, FRAMES - 4):
            got = self.levels(start, 4)
            if got != every[start:start + 4]:
                late.append((start, [every.index(level) for level in got]))
        self.assertFalse(late, f"chunk starts that did not begin on their own frame: {late[:5]}")


if __name__ == "__main__":
    unittest.main()

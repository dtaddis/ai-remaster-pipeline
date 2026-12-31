"""Joined FFV1 clips must decode to the frames they were made from (issue #76).

FFV1 keeps its slice layout and pixel format in the stream header, and a joined file has only the
first clip's. A bad join still has the right frame count, so these tests compare pixels.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import colorize_video  # noqa: E402
import intermediate_video  # noqa: E402
import outpaint_video  # noqa: E402
import stream_copy  # noqa: E402
from common import find_ffmpeg  # noqa: E402

W, H = 480, 352
# What VHS_VideoCombine writes for the lossless profile: 16 slices, unlike ARP's own encodes.
COMFY = ["-slices", "16", "-pix_fmt", "bgra"]


def frame(index: int) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    return np.stack([(x + 2 * index) % 256, (y + index) % 256, ((x + y) // 3 + index) % 256], -1).astype(np.uint8)


def write_clip(ffmpeg: str, path: Path, start: int, end: int, extra: list[str]) -> Path:
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
         *intermediate_video.codec_args("lossless"), *extra, "-f", "matroska", str(path)],
        input=b"".join(frame(index).tobytes() for index in range(start, end)), check=True,
    )
    return path


class LosslessJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ffmpeg = find_ffmpeg()

    def assert_frames(self, video: Path, expected: list[int], tolerance: int = 0) -> None:
        decoded = subprocess.run(
            [self.ffmpeg, "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True,
        )
        self.assertEqual(decoded.stderr, b"")
        frames = np.frombuffer(decoded.stdout, np.uint8).reshape(-1, H, W, 3)
        self.assertEqual(len(frames), len(expected))
        worst = [int(np.abs(got.astype(int) - frame(index)).max()) for got, index in zip(frames, expected)]
        self.assertLessEqual(max(worst), tolerance, worst)

    def test_outpaint_chunks_crossfaded_in_the_lossless_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            chunks = [write_clip(self.ffmpeg, root / "raw_0.mkv", 0, 24, COMFY), write_clip(self.ffmpeg, root / "raw_1.mkv", 16, 40, COMFY)]
            output = root / "stitched.mkv"
            outpaint_video.stitch_chunks(self.ffmpeg, chunks, [(0, 0, 24), (1, 16, 40)], output, 24.0, True, "lossless")
            # RGB renders stay RGB: a trip through YUV would not come back exact.
            self.assertEqual(stream_copy.stream_format(self.ffmpeg, output)[4], "bgra")
            self.assert_frames(output, list(range(40)), tolerance=1)

    def test_outpaint_gaps_are_filled_in_the_lossless_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            chunks = [write_clip(self.ffmpeg, root / "raw_0.mkv", 0, 8, COMFY), write_clip(self.ffmpeg, root / "raw_1.mkv", 10, 16, COMFY)]
            output = root / "stitched.mkv"
            outpaint_video.stitch_chunks(self.ffmpeg, chunks, [(0, 0, 8), (1, 10, 18)], output, 24.0, True, "lossless")
            self.assert_frames(output, [*range(8), 7, 7, *range(10, 16), 15, 15])

    def test_one_short_outpaint_chunk_is_held_to_length(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            chunk = write_clip(self.ffmpeg, root / "raw_0.mkv", 0, 8, COMFY)
            output = root / "stitched.mkv"
            outpaint_video.stitch_chunks(self.ffmpeg, [chunk], [(0, 0, 10)], output, 24.0, True, "lossless")
            self.assert_frames(output, [*range(8), 7, 7])

    def test_colourised_shots_with_different_headers(self) -> None:
        cases = {"slices": (COMFY, ["-pix_fmt", "bgra"]), "pixel format": (["-pix_fmt", "bgra"], ["-pix_fmt", "bgr0"]), "bit depth": (["-pix_fmt", "gbrp10le"], COMFY)}
        for name, (first, second) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                clips = [write_clip(self.ffmpeg, root / "a.mkv", 0, 6, first), write_clip(self.ffmpeg, root / "b.mkv", 6, 12, second)]
                output = root / "joined.mkv"
                colorize_video.stitch(self.ffmpeg, clips, output, 24.0)
                self.assert_frames(output, list(range(12)))
                self.assertEqual(sorted(path.name for path in root.iterdir()), ["a.mkv", "b.mkv", "joined.mkv"])

    def test_matching_clips_are_still_only_copied(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            clips = [write_clip(self.ffmpeg, root / "a.mkv", 0, 6, COMFY), write_clip(self.ffmpeg, root / "b.mkv", 6, 12, COMFY)]
            with mock.patch.object(stream_copy, "_match_ffv1_clips", side_effect=AssertionError("re-encoded")):
                self.assertTrue(stream_copy.copy_join(self.ffmpeg, clips, root / "joined.mkv", 12))
            self.assert_frames(root / "joined.mkv", list(range(12)))

    def test_only_lossless_joins_are_rebuilt(self) -> None:
        self.assertTrue(intermediate_video.joined_signature("lossless"))
        for profile in ("low", "medium", "high", None):
            self.assertEqual(intermediate_video.joined_signature(profile), {})


if __name__ == "__main__":
    unittest.main()

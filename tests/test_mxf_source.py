from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_remaster_gui import media  # noqa: E402
from ai_remaster_gui.config import VIDEO_EXTS  # noqa: E402
from ai_remaster_gui.project_io import source_signature  # noqa: E402

FFMPEG = media.local_tool("ffmpeg")


@unittest.skipUnless(FFMPEG, "local FFmpeg is not installed")
class MxfSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        # Broadcast-style OP1a: MPEG-2 422 video with one mono PCM track per audio channel.
        self.source = self.folder / "clip.mxf"
        subprocess.run(
            [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x176:rate=25:duration=3",
             "-f", "lavfi", "-i", "sine=f=440:d=3", "-f", "lavfi", "-i", "sine=f=660:d=3",
             "-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg2video", "-pix_fmt", "yuv422p",
             "-c:a", "pcm_s24le", "-ar", "48000", str(self.source)],
            check=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mxf_is_accepted_as_a_source(self) -> None:
        self.assertIn(".mxf", VIDEO_EXTS)
        self.assertIsNotNone(source_signature(str(self.source)))
        self.assertEqual(media.source_audio_channels(FFMPEG, self.source), [1, 1])

    def test_section_trim_keeps_mono_tracks(self) -> None:
        # 320k is above Opus's 256 kb/s mono ceiling, which used to fail the whole trim.
        output = self.folder / "section.mkv"
        settings = {"cloud": {"intermediate_format": "high"}}
        media.trim_source_section(settings, self.source, output, FFMPEG, 1.0, 1.0, None)

        self.assertTrue(output.is_file())
        self.assertEqual(media.source_audio_channels(FFMPEG, output), [1, 1])


if __name__ == "__main__":
    unittest.main()

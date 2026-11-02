from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import stabilize_video  # noqa: E402
from common import find_ffmpeg  # noqa: E402


class StabilizeVideoTests(unittest.TestCase):
    def test_encoder_follows_global_intermediate_profile(self) -> None:
        self.assertIn("libvpx-vp9", stabilize_video.encoder_args("high", "yuv420p"))
        self.assertIn("ffv1", stabilize_video.encoder_args("lossless", "yuv422p10le"))

    def test_scene_ranges_are_preserved_in_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_text:
            source = Path(tmp_text) / "source.mp4"
            source.write_bytes(b"fixture")
            args = stabilize_video.build_parser().parse_args(["--source", str(source)])
            signature = stabilize_video.output_signature(source, args, [(0, 12), (12, 24)])

        self.assertEqual(signature["shots"], [[0, 12], [12, 24]])
        self.assertEqual(signature["identity"]["kind"], "stabilize")

    def test_smoothing_is_capped_for_short_shots(self) -> None:
        args = stabilize_video.build_parser().parse_args(["--source", "source.mp4", "--smoothing", "30"])
        motions = [stabilize_video.STILL] * 9
        with (
            tempfile.TemporaryDirectory() as tmp_text,
            mock.patch.object(stabilize_video, "track_camera_motion", return_value=motions),
            mock.patch.object(stabilize_video, "smooth_corrections", wraps=stabilize_video.smooth_corrections) as smooth,
            mock.patch.object(stabilize_video, "run"),
        ):
            stabilize_video.stabilize_shot(
                "ffmpeg", Path("source.mp4"), Path(tmp_text), 0, 0, 9, 24.0, args, "yuv420p", (160, 96)
            )

        self.assertEqual(smooth.call_args.args[1:], (4, 48, 3.0))

    def test_warp_runs_in_444_and_applies_absolute_corrections(self) -> None:
        # libvidstab corrupts 4:2:2 frames, and ARP supplies final per-frame corrections itself.
        args = stabilize_video.build_parser().parse_args(["--source", "source.mp4"])
        commands = []
        with (
            tempfile.TemporaryDirectory() as tmp_text,
            mock.patch.object(stabilize_video, "track_camera_motion", return_value=[stabilize_video.STILL] * 24),
            mock.patch.object(stabilize_video, "run", side_effect=lambda command, **kwargs: commands.append(command)),
        ):
            stabilize_video.stabilize_shot(
                "ffmpeg", Path("source.mp4"), Path(tmp_text), 0, 0, 24, 24.0, args, "yuv422p10le", (160, 96)
            )
            transforms = (Path(tmp_text) / "shot_0000.trf").read_text(encoding="utf-8")

        filter_graph = commands[0][commands[0].index("-vf") + 1]
        self.assertIn("format=yuv444p,vidstabtransform=", filter_graph)
        self.assertIn("relative=0:smoothing=0", filter_graph)
        self.assertIn("format=yuv422p10le,", filter_graph)
        self.assertEqual(len([line for line in transforms.splitlines() if not line.startswith("#")]), 24)

    def test_untrackable_frames_are_bridged_from_neighbours(self) -> None:
        lost = stabilize_video.FrameMotion(0.0, 0.0, 0.0, False)
        step = stabilize_video.FrameMotion(2.0, -1.0, 0.0, True)
        repaired = stabilize_video.repair_unreliable([stabilize_video.STILL, step, lost, step, step])

        self.assertEqual((repaired[2].dx, repaired[2].dy), (2.0, -1.0))
        self.assertFalse(repaired[2].reliable)

    def test_smoothing_cancels_jitter_but_follows_a_steady_pan(self) -> None:
        pan = [stabilize_video.FrameMotion(3.0, 0.0, 0.0, True)] * 40
        corrections = stabilize_video.smooth_corrections([stabilize_video.STILL, *pan], 8, 48, 3.0)
        self.assertLess(abs(corrections[:, :2]).max(), 1e-6)

        jolt = [stabilize_video.STILL] * 20 + [stabilize_video.FrameMotion(0.0, 6.0, 0.0, True)] + [stabilize_video.STILL] * 20
        corrections = stabilize_video.smooth_corrections(jolt, 8, 48, 3.0)
        stabilized_steps = np.array([m.dy for m in jolt]) + np.diff(corrections[:, 1], prepend=0.0)
        self.assertLess(abs(stabilized_steps).max(), 1.0)

    def test_corrections_are_clamped_to_the_configured_limits(self) -> None:
        jolt = [stabilize_video.STILL] * 10 + [stabilize_video.FrameMotion(200.0, 0.0, 0.2, True)] + [stabilize_video.STILL] * 10
        corrections = stabilize_video.smooth_corrections(jolt, 6, 48, 3.0)

        self.assertLessEqual(abs(corrections[:, 0]).max(), 48.0)
        self.assertLessEqual(abs(corrections[:, 2]).max(), math.radians(3.0) + 1e-9)

    def test_mostly_untrackable_shot_is_reencoded_without_transform(self) -> None:
        args = stabilize_video.build_parser().parse_args(["--source", "source.mp4"])
        lost = stabilize_video.FrameMotion(0.0, 0.0, 0.0, False)
        commands = []
        with (
            tempfile.TemporaryDirectory() as tmp_text,
            mock.patch.object(stabilize_video, "track_camera_motion", return_value=[stabilize_video.STILL] + [lost] * 23),
            mock.patch.object(stabilize_video, "run", side_effect=lambda command, **kwargs: commands.append(command)),
        ):
            stabilize_video.stabilize_shot(
                "ffmpeg", Path("source.mp4"), Path(tmp_text), 0, 0, 24, 24.0, args, "yuv420p", (160, 96)
            )

        self.assertEqual(len(commands), 1)
        self.assertNotIn("vidstabtransform", commands[0][commands[0].index("-vf") + 1])

    def test_end_to_end_removes_known_shake_from_a_422_clip(self) -> None:
        ffmpeg = find_ffmpeg()
        width, height, frames = 320, 240, 36
        rng = np.random.default_rng(7)
        texture = cv2.GaussianBlur(rng.uniform(40, 220, (height + 80, width + 80)).astype(np.float32), (0, 0), 2.0)
        shake = rng.uniform(-5, 5, (frames, 2)).round().astype(int)
        with tempfile.TemporaryDirectory() as tmp_text:
            folder = Path(tmp_text)
            source = folder / "shaky.mkv"
            output = folder / "steady.mkv"
            clip = b"".join(
                np.clip(texture[40 + dy:40 + dy + height, 40 + dx:40 + dx + width], 0, 255).astype(np.uint8).tobytes()
                for dx, dy in shake
            )
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{width}x{height}", "-r", "24", "-i", "-", "-pix_fmt", "yuv422p", "-c:v", "ffv1", str(source),
                ],
                input=clip,
                check=True,
            )
            args = stabilize_video.build_parser().parse_args(
                ["--source", str(source), "--output", str(output), "--single-shot", "--smoothing", "8",
                 "--zoom", "0", "--intermediate-profile", "lossless"]
            )
            self.assertEqual(stabilize_video.main_with_args(args), 0)
            result = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                check=True,
                capture_output=True,
            )

        steady = np.frombuffer(result.stdout, np.uint8).reshape(-1, height, width).astype(np.float32)
        self.assertEqual(len(steady), frames)
        centre = (slice(40, height - 40), slice(40, width - 40))
        window = cv2.createHanningWindow((width - 80, height - 80), cv2.CV_32F)
        positions = np.array([cv2.phaseCorrelate(steady[0][centre], frame[centre], window)[0] for frame in steady])
        jitter = np.abs(np.diff(positions, axis=0)).max()
        self.assertLess(jitter, 2.0, f"residual frame-to-frame shake {jitter:.2f}px (input up to 10px)")

    def test_audio_mux_does_not_trim_the_authoritative_video_stream(self) -> None:
        commands = []
        with tempfile.TemporaryDirectory() as tmp_text:
            folder = Path(tmp_text)
            source = folder / "source.mp4"
            source.write_bytes(b"source")
            chunk = folder / "shot.mkv"
            chunk.write_bytes(b"chunk")
            output = folder / "output.mkv"

            def fake_run(command, **_kwargs):
                commands.append(command)
                Path(command[-1]).write_bytes(b"result")

            with mock.patch.object(stabilize_video, "run", side_effect=fake_run):
                stabilize_video.concat_chunks("ffmpeg", source, [chunk], output, folder, has_audio=True)

        self.assertNotIn("-shortest", commands[1])

    def test_user_reviewed_manifest_provides_exact_contiguous_shots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_text:
            manifest = Path(tmp_text) / "shots.csv"
            manifest.write_text(
                "# source_video=source.mkv\n"
                "enabled,start_frame,end_frame,selected_frame,end,source_reference,color_reference,prompt,fade_to_next,crossfade_seconds\n"
                "true,0,76,34,00:00:03.167,a.png,b.png,,,\n"
                "true,76,148,108,00:00:06.167,c.png,d.png,,,\n"
                "true,148,294,220,00:00:12.250,e.png,f.png,,,\n",
                encoding="utf-8",
            )
            self.assertEqual(stabilize_video.manifest_shot_ranges(manifest, 294), [(0, 76), (76, 148), (148, 294)])

    def test_stabilization_detector_disables_pan_sensitive_long_window_heuristics(self) -> None:
        info = SimpleNamespace(width=1280, height=704, fps=16.0, frame_count=294)
        with (
            mock.patch.object(stabilize_video, "probe_video", return_value=info),
            mock.patch.object(stabilize_video, "sample_video", return_value=[object()]),
            mock.patch.object(stabilize_video, "detect_shots", return_value=[]) as detect,
        ):
            _info, ranges = stabilize_video.detect_shot_ranges(Path("continuous-pan.mp4"), 0.075, 1.0)

        detector_args = detect.call_args.args[2]
        self.assertEqual(detector_args.anchor_threshold, 0.0)
        self.assertEqual(detector_args.dissolve_threshold, 0.0)
        self.assertEqual(ranges, [(0, 294)])

    def test_single_shot_mode_bypasses_cut_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_text:
            source = Path(tmp_text) / "continuous-pan.mp4"
            source.write_bytes(b"fixture")
            args = stabilize_video.build_parser().parse_args([
                "--source", str(source), "--single-shot", "--dry-run",
            ])
            info = SimpleNamespace(width=1280, height=704, fps=16.0, frame_count=294)
            with (
                mock.patch.object(stabilize_video, "probe_video", return_value=info),
                mock.patch.object(stabilize_video, "detect_shot_ranges") as detect,
            ):
                self.assertEqual(stabilize_video.main_with_args(args), 0)

            detect.assert_not_called()
            self.assertFalse(stabilize_video.stabilization_identity(source, args)["scene_aware"])

    def test_end_to_end_keeps_exact_frame_count_and_writes_lossless_output(self) -> None:
        ffmpeg = find_ffmpeg()
        ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe" if Path(ffmpeg).suffix.lower() == ".exe" else "ffprobe"))
        with tempfile.TemporaryDirectory() as tmp_text:
            folder = Path(tmp_text)
            source = folder / "source.mp4"
            output = folder / "stabilized.mkv"
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x96:rate=12:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
                ],
                check=True,
            )
            args = stabilize_video.build_parser().parse_args(
                [
                    "--source", str(source), "--output", str(output), "--smoothing", "3", "--zoom", "1",
                    "--intermediate-profile", "lossless",
                ]
            )
            info = SimpleNamespace(width=160, height=96, fps=12.0, frame_count=24)
            with mock.patch.object(stabilize_video, "detect_shot_ranges", return_value=(info, [(0, 12), (12, 24)])):
                self.assertEqual(stabilize_video.main_with_args(args), 0)

            result = subprocess.run(
                [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json", str(output)],
                check=True,
                capture_output=True,
                text=True,
            )
            stream = json.loads(result.stdout)["streams"][0]
            self.assertEqual(stream["codec_name"], "ffv1")
            self.assertEqual(int(stream["nb_read_frames"]), 24)
            self.assertTrue(output.with_suffix(output.suffix + ".sig.json").is_file())
            preview = stabilize_video.browser_preview_path(output)
            preview_result = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "json", str(preview)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(preview_result.stdout)["streams"][0]["codec_name"], "h264")


if __name__ == "__main__":
    unittest.main()

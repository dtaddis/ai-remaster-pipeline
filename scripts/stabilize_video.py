#!/usr/bin/env python3
"""Scene-aware two-pass video stabilization.

The source is divided at detected shot boundaries before motion analysis.  Each shot gets its own
camera path, preventing a cut or dissolve from being interpreted as camera movement.

Pass one tracks the camera with OpenCV.  Features are tracked across many frames and the global
motion is fitted to the long-lived ones, so rigid distant content (horizon, ships, buildings,
clouds) wins over short-lived texture such as waves, foliage or film grain.  libvidstab's own
detector fits each frame pair independently and flips between those motion layers on footage
like a ship at sea.  Pass two smooths the camera path here and hands libvidstab only the final
per-frame corrections to warp.  The intermediate codec follows ARP's global Intermediate Stage
Video setting.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import cv2
import numpy as np

import artifact_ids as aid
from common import ROOT, file_fingerprint, find_ffmpeg, resolve_path, resumable_output, root_relative, write_signature
from generate_references import build_parser as shot_parser
from generate_references import detect_shots, probe_video, sample_video
from intermediate_video import canonical_profile, codec_args as intermediate_codec_args, container_args


DEFAULT_OUTPUT_ROOT = ROOT / "intermediate" / "stabilized"

# Motion analysis runs on a downscaled greyscale copy; corrections are scaled back to source pixels.
ANALYSIS_WIDTH = 960
MAX_TRACKS = 800
# A track must have followed the camera model for this many frames before it steers the fit.
ESTABLISHED_TRACK_AGE = 6
# A shot whose camera cannot be followed on most frames is left untouched rather than guessed at.
MAX_UNRELIABLE_FRACTION = 0.5


class FrameMotion(NamedTuple):
    """How the picture content moved since the previous frame, measured at the frame centre."""

    dx: float
    dy: float
    angle: float  # radians, OpenCV image orientation
    reliable: bool


STILL = FrameMotion(0.0, 0.0, 0.0, True)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def stabilization_identity(source: Path, args: argparse.Namespace) -> dict[str, Any]:
    return aid.stabilize_identity(
        source.name,
        smoothing=int(args.smoothing),
        max_shift=int(args.max_shift),
        max_angle=float(args.max_angle),
        zoom=float(args.zoom),
        shot_threshold=float(args.shot_threshold),
        min_shot_seconds=float(args.min_shot_seconds),
        scene_aware=not bool(args.single_shot),
        intermediate_profile=canonical_profile(args.intermediate_profile),
    )


def default_output(source: Path, args: argparse.Namespace) -> Path:
    return DEFAULT_OUTPUT_ROOT / aid.artifact_name(
        aid.source_word(source.name), "stabilized", stabilization_identity(source, args), "mkv"
    )


def browser_preview_path(output: Path) -> Path:
    return output.with_name(output.stem + "_preview.mp4")


def output_signature(source: Path, args: argparse.Namespace, shots: list[tuple[int, int]]) -> dict[str, Any]:
    return {
        "tool": "stabilize_video.py",
        "version": 1,
        "source": root_relative(source),
        "source_fingerprint": file_fingerprint(source),
        "identity": stabilization_identity(source, args),
        "shots": [[int(start), int(end)] for start, end in shots],
    }


def detect_shot_ranges(source: Path, shot_threshold: float, min_shot_seconds: float) -> tuple[Any, list[tuple[int, int]]]:
    """Use the same detector as Reference Generation so both phases agree about cuts."""
    info = probe_video(source)
    detector_args = shot_parser().parse_args(["--source-video", str(source)])
    detector_args.shot_threshold = clamp(float(shot_threshold), 0.001, 2.0)
    detector_args.min_shot_seconds = max(0.1, float(min_shot_seconds))
    detector_args.sample_seconds = 0.0
    # Stabilization needs only genuine discontinuous cuts. The reference detector's
    # long-window dissolve and anchor heuristics deliberately react to accumulated scene
    # change, which misclassifies a sustained pan and resets the transform mid-move.
    detector_args.anchor_threshold = 0.0
    detector_args.dissolve_threshold = 0.0
    samples = sample_video(source, info, detector_args)
    detected = detect_shots(samples, info, detector_args)
    ranges = [(int(shot.start_frame), int(shot.end_frame)) for shot in detected if shot.end_frame > shot.start_frame]
    return info, ranges or [(0, int(info.frame_count))]


def manifest_shot_ranges(path: Path, frame_count: int) -> list[tuple[int, int]]:
    """Read user-reviewed shot spans when the project already has a reference manifest."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    ranges: list[tuple[int, int]] = []
    for row in rows:
        if str(row.get("enabled", "true")).strip().lower() not in {"1", "true", "yes", "on"}:
            continue
        try:
            start = max(0, int(float(row.get("start_frame", "0") or 0)))
            end = min(frame_count, int(float(row.get("end_frame", str(frame_count)) or frame_count)))
        except (TypeError, ValueError):
            continue
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    if not ranges or ranges[0][0] != 0 or ranges[-1][1] != frame_count:
        return []
    if any(left[1] != right[0] for left, right in zip(ranges, ranges[1:])):
        return []
    return ranges


def filter_path(filename: str) -> str:
    # Transform files live in the subprocess working directory, so only a safe basename is needed
    # in the FFmpeg filter expression (avoids Windows drive-letter/filter escaping problems).
    return filename.replace("\\", "/").replace("'", "\\'")


def run(command: list[str], *, cwd: Path, label: str) -> None:
    print(label, flush=True)
    result = subprocess.run(command, cwd=cwd, check=False)
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}.")


def encoder_args(profile: str, pix_fmt: str) -> list[str]:
    args = intermediate_codec_args(profile)
    if canonical_profile(profile) == "lossless" and pix_fmt:
        args.extend(["-pix_fmt", pix_fmt])
    return args


def analysis_size(width: int, height: int) -> tuple[int, int]:
    analysis_width = min(ANALYSIS_WIDTH, int(width))
    analysis_height = max(2, int(round(height * analysis_width / max(1, width) / 2.0)) * 2)
    return analysis_width, analysis_height


def analysis_frames(ffmpeg: str, source: Path, start: int, end: int, width: int, height: int) -> Iterator[np.ndarray]:
    """Yield the shot's frames as downscaled greyscale arrays."""
    analysis_width, analysis_height = analysis_size(width, height)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source), "-map", "0:v:0", "-an",
        "-vf", (
            f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,"
            f"scale={analysis_width}:{analysis_height}:flags=area,format=gray"
        ),
        "-f", "rawvideo", "-",
    ]
    frame_bytes = analysis_width * analysis_height
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        assert process.stdout is not None
        while True:
            data = process.stdout.read(frame_bytes)
            if len(data) < frame_bytes:
                break
            yield np.frombuffer(data, np.uint8).reshape(analysis_height, analysis_width)
    finally:
        if process.stdout is not None:
            process.stdout.close()
        process.wait()


def picture_mask(gray: np.ndarray, margin: int) -> np.ndarray:
    """Mask the live picture, excluding letterbox/pillarbox bars and the static edge where they meet it."""
    lit = gray > 18
    columns = np.flatnonzero(lit.mean(axis=0) >= 0.035)
    rows = np.flatnonzero(lit.mean(axis=1) >= 0.035)
    mask = np.zeros_like(gray)
    if len(columns) and len(rows):
        top, bottom = rows[0] + margin, rows[-1] + 1 - margin
        left, right = columns[0] + margin, columns[-1] + 1 - margin
        if bottom > top and right > left:
            mask[top:bottom, left:right] = 255
    return mask


def track_camera_motion(ffmpeg: str, source: Path, start: int, end: int, width: int, height: int) -> list[FrameMotion]:
    """Measure frame-to-frame camera motion for one shot; the first frame is always STILL."""
    equalize = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    motions = [STILL]
    previous: np.ndarray | None = None
    previous_raw: np.ndarray | None = None
    tracks = np.empty((0, 2), np.float32)
    ages = np.empty(0, np.int32)
    scale = 1.0
    centre = np.zeros(3)
    for raw in analysis_frames(ffmpeg, source, start, end, width, height):
        # Local contrast equalisation keeps tracking steady through archive flicker.
        current = equalize.apply(raw)
        if previous is None or previous_raw is None:
            previous, previous_raw = current, raw
            scale = width / raw.shape[1]
            centre = np.array([raw.shape[1] / 2.0, raw.shape[0] / 2.0, 1.0])
            continue
        mask = picture_mask(previous_raw, margin=12)
        if len(tracks) < MAX_TRACKS:
            for x, y in tracks.astype(int):
                cv2.circle(mask, (int(x), int(y)), 8, 0, -1)
            found = cv2.goodFeaturesToTrack(
                previous, maxCorners=MAX_TRACKS - len(tracks), qualityLevel=0.01, minDistance=8, mask=mask, blockSize=7
            )
            if found is not None:
                tracks = np.vstack([tracks, found.reshape(-1, 2)])
                ages = np.concatenate([ages, np.zeros(len(found), np.int32)])
        motion = FrameMotion(0.0, 0.0, 0.0, False)
        if len(tracks) >= 24:
            points = tracks.reshape(-1, 1, 2)
            moved, status, _err = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=4)
            returned, back_status, _err = cv2.calcOpticalFlowPyrLK(current, previous, moved, None, winSize=(21, 21), maxLevel=4)
            round_trip = np.linalg.norm((points - returned).reshape(-1, 2), axis=1)
            kept = (status.ravel() == 1) & (back_status.ravel() == 1) & (round_trip < 0.5)
            before, after, kept_ages = tracks[kept], moved.reshape(-1, 2)[kept], ages[kept]
            tracks, ages = after.astype(np.float32), kept_ages + 1
            # Fit to established tracks when there are enough of them, otherwise to everything.
            for chosen in (kept_ages >= ESTABLISHED_TRACK_AGE, np.ones(len(kept_ages), bool)):
                if chosen.sum() < 16:
                    continue
                model, inliers = cv2.estimateAffinePartial2D(
                    before[chosen], after[chosen], method=cv2.RANSAC, ransacReprojThreshold=1.0,
                    maxIters=4000, confidence=0.999, refineIters=20,
                )
                if model is None or inliers is None or int(inliers.sum()) < max(12, 0.3 * chosen.sum()):
                    continue
                moved_centre = model @ centre
                motion = FrameMotion(
                    float(moved_centre[0] - centre[0]) * scale,
                    float(moved_centre[1] - centre[1]) * scale,
                    math.atan2(model[1, 0], model[0, 0]),
                    True,
                )
                # Drop tracks that disagree with the camera (waves, moving people) so they never age in.
                predicted = np.hstack([before, np.ones((len(before), 1))]) @ model.T
                agrees = np.linalg.norm(predicted - after, axis=1) < 2.0
                tracks, ages = tracks[agrees], ages[agrees]
                break
        else:
            tracks, ages = np.empty((0, 2), np.float32), np.empty(0, np.int32)
        motions.append(motion)
        previous, previous_raw = current, raw
    return motions


def repair_unreliable(motions: list[FrameMotion]) -> list[FrameMotion]:
    """Replace each untrackable frame with the median of its reliable neighbours."""
    repaired = list(motions)
    for index, motion in enumerate(motions):
        if motion.reliable:
            continue
        neighbours = [m for m in motions[max(0, index - 3):index + 4] if m.reliable]
        if neighbours:
            repaired[index] = FrameMotion(
                float(np.median([m.dx for m in neighbours])),
                float(np.median([m.dy for m in neighbours])),
                float(np.median([m.angle for m in neighbours])),
                False,
            )
        else:
            repaired[index] = FrameMotion(0.0, 0.0, 0.0, False)
    return repaired


def smooth_corrections(
    motions: list[FrameMotion], radius: int, max_shift: int, max_angle_degrees: float
) -> np.ndarray:
    """Per-frame (x, y, angle) corrections that move each frame onto a Gaussian-smoothed camera path."""
    path = np.cumsum([(m.dx, m.dy, m.angle) for m in motions], axis=0)
    radius = max(1, min(int(radius), len(path) - 1)) if len(path) > 1 else 0
    if radius:
        offsets = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (offsets / (radius / 2.0)) ** 2)
        kernel /= kernel.sum()
        # Odd reflection extrapolates the motion at the shot ends, so a pan does not ease in or out.
        head = 2 * path[0] - path[radius:0:-1]
        tail = 2 * path[-1] - path[-2:-radius - 2:-1]
        padded = np.vstack([head, path, tail])
        smoothed = np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)], axis=1)
    else:
        smoothed = path
    corrections = smoothed - path
    if max_shift > 0:
        corrections[:, :2] = np.clip(corrections[:, :2], -max_shift, max_shift)
    if max_angle_degrees > 0:
        limit = math.radians(max_angle_degrees)
        corrections[:, 2] = np.clip(corrections[:, 2], -limit, limit)
    return corrections


def write_transforms(path: Path, corrections: np.ndarray) -> None:
    """Write absolute corrections in libvidstab's plain transform format (frame x y alpha zoom extra).

    vidstabtransform shifts a frame by +x/+y and rotates it by -alpha in OpenCV's orientation.
    """
    lines = ["# ARP camera-path corrections for vidstabtransform relative=0"]
    lines += [f"{index} {x:.6f} {y:.6f} {-angle:.9f} 0 0" for index, (x, y, angle) in enumerate(corrections)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def warp_pix_fmt(pix_fmt: str) -> str:
    # libvidstab is 8-bit only and its 4:2:2 path corrupts frames (rows of misplaced tiles), so it
    # always warps full-resolution 4:4:4 (or grey) and the encoder converts back afterwards.
    return "gray" if pix_fmt.startswith("gray") else "yuv444p"


def probe_streams(ffmpeg: str, source: Path) -> dict[str, Any]:
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe" if Path(ffmpeg).suffix.lower() == ".exe" else "ffprobe"))
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=index,codec_type,pix_fmt", "-of", "json", str(source)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout or "{}").get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    return {
        "pix_fmt": str(video.get("pix_fmt") or ""),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
    }


def stabilization_pix_fmt(pix_fmt: str) -> str:
    # FFV1 supports the common planar/RGB formats used by archive sources. Hardware and palette
    # formats do not describe a useful lossless delivery format, so fall back conservatively.
    if not pix_fmt or pix_fmt.startswith(("cuda", "d3d", "vaapi", "qsv", "pal")):
        return "yuv422p10le"
    if pix_fmt.startswith(("gbr", "rgb", "bgr", "gray")):
        if "16" in pix_fmt or "12" in pix_fmt:
            return "yuv444p12le"
        if "10" in pix_fmt:
            return "yuv444p10le"
        return "yuv444p"
    return pix_fmt


def stabilize_shot(
    ffmpeg: str,
    source: Path,
    work_dir: Path,
    index: int,
    start: int,
    end: int,
    fps: float,
    args: argparse.Namespace,
    pix_fmt: str,
    frame_size: tuple[int, int],
) -> Path:
    frames = max(1, end - start)
    smoothing = min(max(1, int(args.smoothing)), max(1, (frames - 1) // 2))
    transform_name = f"shot_{index:04d}.trf"
    chunk = work_dir / f"shot_{index:04d}.mkv"
    trim = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
    encode = [
        "-an", "-fps_mode", "cfr", "-r", f"{fps:.10f}",
        *encoder_args(args.intermediate_profile, pix_fmt), *container_args(str(chunk), args.intermediate_profile), str(chunk),
    ]

    print(f"Shot {index + 1}: tracking camera motion over frames {start}-{end - 1}", flush=True)
    motions = track_camera_motion(ffmpeg, source, start, end, *frame_size)
    unreliable = sum(1 for motion in motions[1:] if not motion.reliable)
    if len(motions) > 1 and unreliable > MAX_UNRELIABLE_FRACTION * (len(motions) - 1):
        print(
            f"Shot {index + 1}: camera motion could not be tracked on {unreliable} of {len(motions) - 1} frames; "
            "preserving the original shot instead of applying false camera movement.",
            flush=True,
        )
        run(
            [ffmpeg, "-hide_banner", "-y", "-i", str(source), "-map", "0:v:0", "-vf", f"{trim},format={pix_fmt},fps={fps:.10f},setsar=1", *encode],
            cwd=work_dir,
            label=f"Shot {index + 1}: writing safe unstabilized fallback",
        )
        return chunk
    if unreliable:
        print(f"Shot {index + 1}: {unreliable} untrackable frame(s) bridged from their neighbours.", flush=True)

    corrections = smooth_corrections(repair_unreliable(motions), smoothing, int(args.max_shift), float(args.max_angle))
    write_transforms(work_dir / transform_name, corrections)
    transform = (
        f"{trim},format={warp_pix_fmt(pix_fmt)},"
        f"vidstabtransform=input='{filter_path(transform_name)}':relative=0:smoothing=0:crop=black:"
        f"optzoom=0:zoom={float(args.zoom):.4f}:interpol=bicubic,"
        f"format={pix_fmt},fps={fps:.10f},setsar=1"
    )
    run(
        [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-i", str(source), "-map", "0:v:0", "-vf", transform, *encode],
        cwd=work_dir,
        label=f"Shot {index + 1}: stabilizing {frames} frames",
    )
    return chunk


def concat_chunks(ffmpeg: str, source: Path, chunks: list[Path], output: Path, work_dir: Path, has_audio: bool) -> None:
    concat_file = work_dir / "shots.txt"
    concat_file.write_text(
        "".join(f"file '{chunk.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for chunk in chunks),
        encoding="utf-8",
    )
    video_only = work_dir / ("stabilized.mov" if output.suffix.lower() == ".mov" else "stabilized.mkv")
    run(
        [ffmpeg, "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c:v", "copy", "-an", str(video_only)],
        cwd=work_dir,
        label="Joining stabilized shots",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial" + output.suffix)
    partial.unlink(missing_ok=True)
    if has_audio:
        run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(video_only), "-i", str(source),
                # The stabilized stream is authoritative. ``-shortest`` can discard its final
                # frame when the source audio and the per-shot MKV time bases round differently.
                "-map", "0:v:0", "-map", "1:a?", "-c", "copy", str(partial),
            ],
            cwd=work_dir,
            label="Restoring source audio",
        )
    else:
        shutil.copy2(video_only, partial)
    partial.replace(output)


def ensure_browser_preview(ffmpeg: str, output: Path) -> Path:
    preview = browser_preview_path(output)
    if preview.is_file() and preview.stat().st_mtime_ns >= output.stat().st_mtime_ns:
        print(f"Reuse stabilization browser preview: {preview}", flush=True)
        return preview
    preview.parent.mkdir(parents=True, exist_ok=True)
    partial = preview.with_name(preview.stem + ".partial" + preview.suffix)
    partial.unlink(missing_ok=True)
    run(
        [
            ffmpeg, "-hide_banner", "-y", "-i", str(output), "-map", "0:v:0", "-an",
            "-vf", "scale=w='min(1280,iw)':h=-2:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", str(partial),
        ],
        cwd=output.parent,
        label="Creating stabilization browser preview",
    )
    partial.replace(preview)
    return preview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scene-aware archive-film stabilization with FFmpeg/libvidstab.")
    parser.add_argument("--source", required=True, help="Input video. Relative paths resolve from the repository root.")
    parser.add_argument("--output", type=Path, help="Output path. Defaults to intermediate/stabilized.")
    parser.add_argument("--smoothing", type=int, default=12, help="Motion smoothing radius in frames (1-1000).")
    parser.add_argument("--max-shift", type=int, default=48, help="Maximum translation correction in pixels; 0 is unlimited.")
    parser.add_argument("--max-angle", type=float, default=3.0, help="Maximum rotation correction in degrees; 0 is unlimited.")
    parser.add_argument("--zoom", type=float, default=3.0, help="Fixed safety zoom percentage used to hide transformed edges.")
    parser.add_argument("--shot-threshold", type=float, default=0.075, help="Shot detector sensitivity threshold.")
    parser.add_argument("--min-shot-seconds", type=float, default=1.0, help="Minimum detected shot length.")
    parser.add_argument("--single-shot", action="store_true", help="Treat the entire clip as one continuous camera move and do not reset stabilization at detected cuts.")
    parser.add_argument("--intermediate-profile", choices=("low", "medium", "high", "lossless"), default="high")
    parser.add_argument("--shot-manifest", type=Path, help="Optional user-reviewed reference manifest whose frame spans override automatic detection.")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main_with_args(args: argparse.Namespace) -> int:
    source = resolve_path(args.source)
    if not source.is_file():
        raise FileNotFoundError(f"Stabilization source was not found: {source}")
    args.smoothing = int(clamp(int(args.smoothing), 1, 1000))
    args.max_shift = int(clamp(int(args.max_shift), 0, 500))
    args.max_angle = clamp(float(args.max_angle), 0.0, 180.0)
    args.zoom = clamp(float(args.zoom), 0.0, 20.0)
    output = resolve_path(args.output) if args.output else default_output(source, args)

    manifest = resolve_path(args.shot_manifest) if args.shot_manifest else None
    if args.single_shot:
        info = probe_video(source)
        shots = [(0, int(info.frame_count))]
        print(f"Continuous-shot mode: tracking all {info.frame_count} frames without transform resets.", flush=True)
    elif manifest and manifest.is_file():
        print(f"Analysing shot boundaries: {source}", flush=True)
        info = probe_video(source)
        shots = manifest_shot_ranges(manifest, int(info.frame_count))
        if shots:
            print(f"Using {len(shots)} user-reviewed shot span(s) from: {manifest}", flush=True)
        else:
            print(f"Shot manifest did not cover the source exactly; falling back to automatic detection: {manifest}", flush=True)
            info, shots = detect_shot_ranges(source, args.shot_threshold, args.min_shot_seconds)
    else:
        print(f"Analysing shot boundaries: {source}", flush=True)
        info, shots = detect_shot_ranges(source, args.shot_threshold, args.min_shot_seconds)
    signature = output_signature(source, args, shots)
    print(
        f"Video: {info.width}x{info.height}, {info.fps:.6g} fps, {info.frame_count} frames; "
        f"detected {len(shots)} shot(s).",
        flush=True,
    )
    if not args.force and resumable_output(output, signature, video_like=source):
        print(f"Reuse stabilized video: {output}", flush=True)
        ensure_browser_preview(find_ffmpeg(args.ffmpeg), output)
        return 0
    if args.dry_run:
        for index, (start, end) in enumerate(shots):
            print(f"Shot {index + 1}: frames {start}-{end - 1}", flush=True)
        print(f"Dry run; would write: {output}", flush=True)
        return 0

    ffmpeg = find_ffmpeg(args.ffmpeg)
    streams = probe_streams(ffmpeg, source)
    pix_fmt = stabilization_pix_fmt(streams["pix_fmt"])
    cache_root = ROOT / ".cache" / "stabilize"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{aid.source_word(source.name)}_", dir=cache_root) as temp_text:
        work_dir = Path(temp_text)
        chunks = [
            stabilize_shot(ffmpeg, source, work_dir, index, start, end, info.fps, args, pix_fmt, (int(info.width), int(info.height)))
            for index, (start, end) in enumerate(shots)
        ]
        concat_chunks(ffmpeg, source, chunks, output, work_dir, bool(streams["has_audio"]))

    write_signature(output, signature)
    ensure_browser_preview(ffmpeg, output)
    print(f"Wrote stabilized video: {output}", flush=True)
    return 0


def main() -> int:
    return main_with_args(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

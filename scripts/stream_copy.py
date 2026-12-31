"""Join or trim working-codec clips without re-encoding them.

ARP's intermediates are already in the working codec, so joining clips end to end, or keeping the
first frames of one, only needs the packets copied. A re-encode there costs a full encode pass and
another generation of loss for nothing. Every helper here verifies its result (same stream format
in, exact packet count out) and returns False when it cannot guarantee it; callers then fall back
to their frame-accurate re-encode.

FFV1 needs more care than the other codecs: its slice layout, pixel format and coder tables live
only in the stream header, and a joined file keeps just the first clip's. Clips whose headers differ
join without an error and with the right frame count, then decode to garbage from the second clip on
(issue #76). Reading them back through the concat demuxer has the same fault, so mismatched FFV1
clips are brought to one format here, each through its own decoder, before they are joined.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

from common import ffprobe_for
from intermediate_video import codec_args


def count_video_packets(ffmpeg: str, path: Path) -> int:
    """Exact frame count of a video, read from the container without decoding."""
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return -1


def stream_format(ffmpeg: str, path: Path) -> tuple:
    """What two clips must share for their packets to be concatenated."""
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,profile,width,height,pix_fmt,sample_aspect_ratio,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(result.stdout or "{}").get("streams") or [{}]
    stream = dict(streams[0])
    # An untagged pixel aspect is square: a clip piped through raw frames carries no tag, one
    # copied from a normalised render says 1:1, and both are the same square pixels.
    if str(stream.get("sample_aspect_ratio", "")) in {"", "N/A", "0:1"}:
        stream["sample_aspect_ratio"] = "1:1"
    return tuple(str(stream.get(key, "")) for key in ("codec_name", "profile", "width", "height", "pix_fmt", "sample_aspect_ratio", "r_frame_rate"))


_RGB_8_BIT = {"bgra", "bgr0", "rgba", "rgb0", "0rgb", "0bgr", "argb", "abgr", "rgb24", "bgr24", "gbrp", "gbrap"}


def is_rgb(pix_fmt: str) -> bool:
    return pix_fmt in _RGB_8_BIT or pix_fmt.startswith(("gbr", "rgb", "bgr"))


def _bit_depth(pix_fmt: str) -> int:
    match = re.search(r"(\d+)(?:le|be)$", pix_fmt)
    depth = int(match.group(1)) if match else 8
    return 16 if depth > 16 else depth  # rgb48le and rgba64le count every channel


def common_pix_fmt(pix_fmts: list[str]) -> str:
    """One FFV1 pixel format that holds every one of ``pix_fmts``.

    No deeper than the deepest of them: ffmpeg does not convert planar RGB between two high bit
    depths exactly, so the deepest clips must be able to stay as they are.
    """
    unique = set(pix_fmts)
    if len(unique) == 1:
        return pix_fmts[0]
    if unique <= _RGB_8_BIT:
        return "bgr0"
    base = "gbrp" if any(is_rgb(pix_fmt) for pix_fmt in unique) else "yuv444p"
    depth = max(_bit_depth(pix_fmt) for pix_fmt in unique)
    return base if depth == 8 else f"{base}{depth}le"


def _header_hash(ffmpeg: str, path: Path) -> str:
    """Fingerprint of the codec header a decoder is set up from."""
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_data_hash", "md5",
         "-show_entries", "stream=extradata_hash", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _match_ffv1_clips(ffmpeg: str, clips: list[Path], formats: list[tuple], folder: Path) -> list[Path]:
    """Losslessly re-encode each clip, on its own, to one shared FFV1 format."""
    pix_fmt = common_pix_fmt([clip_format[4] for clip_format in formats])
    rate = formats[0][6]
    print(f"Lossless clips differ in format; matching {len(clips)} clip(s) to {pix_fmt} before joining.", flush=True)
    matched = []
    for index, clip in enumerate(clips):
        target = folder / f"clip_{index:05d}.mkv"
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(clip), "-map", "0:v:0", "-an",
             "-vf", f"setpts=N/(({rate})*TB),setsar=1,format={pix_fmt}", "-r", rate, "-fps_mode", "cfr",
             *codec_args("lossless"), "-f", "matroska", str(target)],
            check=True,
        )
        matched.append(target)
    return matched


def require_frames(ffmpeg: str, path: Path, expected_frames: int, what: str) -> None:
    """Fail loudly rather than hand a short or long video to the next stage."""
    frames = count_video_packets(ffmpeg, path)
    if frames != expected_frames:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"{what} came out with {frames} frame(s) instead of {expected_frames}; it was not saved.")


def _verified(ffmpeg: str, output: Path, expected_frames: int, what: str) -> bool:
    frames = count_video_packets(ffmpeg, output)
    if frames == expected_frames:
        return True
    print(f"Stream-copied {what} has {frames} frame(s), expected {expected_frames}; re-encoding instead.", flush=True)
    output.unlink(missing_ok=True)
    return False


def copy_join(ffmpeg: str, clips: list[Path], output: Path, expected_frames: int, container: list[str] | None = None) -> bool:
    """Concatenate clips' video packets into output (no audio). False if they cannot be joined as-is."""
    if not clips:
        return False
    formats = [stream_format(ffmpeg, clip) for clip in clips]
    all_ffv1 = {clip_format[0] for clip_format in formats} == {"ffv1"}
    if all_ffv1 and len({clip_format[2:4] for clip_format in formats}) == 1:
        if len(set(formats)) != 1 or len({_header_hash(ffmpeg, clip) for clip in clips}) != 1:
            output.parent.mkdir(parents=True, exist_ok=True)
            # Beside the output, not in the system temp folder: these are as large as the film.
            with tempfile.TemporaryDirectory(prefix="arp_match_", dir=output.parent) as matched_text:
                matched = _match_ffv1_clips(ffmpeg, clips, formats, Path(matched_text))
                if len({_header_hash(ffmpeg, clip) for clip in matched}) != 1:
                    raise RuntimeError("The lossless clips could not be brought to one FFV1 format, so they were not joined.")
                return _join_packets(ffmpeg, matched, output, expected_frames, container)
    elif len(set(formats)) != 1:
        print("Clips differ in format; re-encoding the join.", flush=True)
        return False
    return _join_packets(ffmpeg, clips, output, expected_frames, container)


def _join_packets(ffmpeg: str, clips: list[Path], output: Path, expected_frames: int, container: list[str] | None) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arp_copy_join_") as tmp_text:
        listing = Path(tmp_text) / "clips.txt"
        listing.write_text("".join("file '" + clip.resolve().as_posix().replace("'", "'\\''") + "'\n" for clip in clips), encoding="utf-8")
        completed = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v:0", "-an", "-c", "copy", *(container or ["-f", "matroska"]), str(output)],
        )
    if completed.returncode != 0:
        output.unlink(missing_ok=True)
        return False
    return _verified(ffmpeg, output, expected_frames, f"join of {len(clips)} clip(s)")


def copy_head(ffmpeg: str, clip: Path, output: Path, frames: int, container: list[str] | None = None) -> bool:
    """The first frames of clip, copied (a clip starts on a keyframe, so only its end is cut)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(clip), "-map", "0:v:0", "-an", "-c", "copy", "-frames:v", str(frames), *(container or ["-f", "matroska"]), str(output)],
    )
    if completed.returncode != 0:
        output.unlink(missing_ok=True)
        return False
    return _verified(ffmpeg, output, frames, f"first {frames} frame(s) of {clip.name}")

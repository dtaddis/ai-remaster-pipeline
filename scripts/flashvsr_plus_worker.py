"""FlashVSR+ chunk worker for the upscale stage.

Runs in FlashVSR+'s own environment (tools/flashvsr_plus/.venv: it needs torch 2.7, ARP's venv is
newer), so it imports nothing from ARP. upscale_video.py writes a job file listing the chunks still
to render; this loads the model once and renders them in order.

Each chunk is read straight from the source with a frame-accurate seek, streamed through the model
one decode segment at a time and piped to ffmpeg. A chunk appears under its final name, with its
signature, only once it is complete, so stopping or crashing loses at most the chunk in progress.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def log(message: str) -> None:
    print(message, flush=True)


def format_duration(seconds: float) -> str:
    total = int(max(0, round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s"


_JOB = None


def end_children_with_worker() -> None:
    """Put this process in a job that ends its ffmpeg children when it ends, however it ends,
    so no encoder outlives a stopped worker and keeps writing a chunk file."""
    global _JOB
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_ulonglong * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (
        job
        and kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    ):
        log(f"FlashVSR+ worker: could not tie ffmpeg to the worker (error {ctypes.get_last_error()}); carrying on.")
        return
    _JOB = job  # held open for the life of the process; closing it ends the children


def exit_with_parent() -> None:
    """Stop if upscale_video.py goes away, so an orphaned worker never keeps the GPU busy."""
    parent = os.getppid()
    if os.name != "nt" or parent <= 1:
        return
    import ctypes

    SYNCHRONIZE = 0x00100000
    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, parent)
    if not handle:
        return

    def watch() -> None:
        ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        print("FlashVSR+ worker: upscale_video.py exited, stopping.", flush=True)
        os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


class FrameReader:
    """RGB24 frames [start, start + count) of the source, read through one ffmpeg process."""

    def __init__(self, ffmpeg: str, source: str, start: int, count: int, fps: Fraction, width: int, height: int):
        command = [ffmpeg, "-v", "error", "-nostdin"]
        if start > 0:
            # Half a frame early: the accurate seek then delivers frame `start` first.
            command += ["-ss", f"{float((start - Fraction(1, 2)) / fps):.6f}"]
        command += [
            "-i", source, "-map", "0:v:0", "-frames:v", str(count),
            # Passthrough, not the rawvideo default (cfr): with AAC audio in the source (its priming
            # shifts the seek) cfr repeated the first frame, so the chunk ran one frame late and lost
            # its last frame (29 of 64 chunks of a feature, Dec 2026). tests/test_flashvsr_plus_reader.py
            "-fps_mode", "passthrough",
            "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self.frame_bytes = width * height * 3
        self.shape = (height, width, 3)
        self.remaining = count

    def read(self, count: int) -> list[np.ndarray]:
        frames = []
        for _ in range(min(count, self.remaining)):
            data = self.process.stdout.read(self.frame_bytes)
            if len(data) != self.frame_bytes:
                raise RuntimeError("The source ended early while reading a FlashVSR+ chunk.")
            frames.append(np.frombuffer(data, dtype=np.uint8).reshape(self.shape))
            self.remaining -= 1
        return frames

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


class LowResWindows:
    """The model's input windows: frames scaled (bicubic, like FlashVSR+'s own video path) to the
    delivery size, then mirror-padded to the model's 128-pixel grid."""

    def __init__(self, reader: FrameReader, count: int, job: dict, pool: ThreadPoolExecutor):
        self.reader = reader
        self.count = count
        self.size = (int(job["scaled_width"]), int(job["scaled_height"]))
        pad = job["pad"]
        self.pad = ((int(pad["top"]), int(pad["bottom"])), (int(pad["left"]), int(pad["right"])), (0, 0))
        self.pool = pool

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame, mode="RGB").resize(self.size, resample=Image.Resampling.BICUBIC)
        array = np.asarray(image)
        if any(any(side) for side in self.pad[:2]):
            array = np.pad(array, self.pad, mode="reflect")
        return array

    def windows(self, first: int, size: int):
        window = first
        produced = 0
        while produced < self.count:
            frames = self.reader.read(min(window, self.count - produced))
            produced += len(frames)
            array = np.stack(list(self.pool.map(self.prepare, frames)))
            tensor = torch.from_numpy(array).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0).unsqueeze(0)
            del array, frames
            yield tensor
            window = size


class Encoder:
    """One ffmpeg encode fed 16-bit RGB frames from a background thread, so encoding overlaps inference."""

    def __init__(self, job: dict, path: Path):
        width, height = int(job["scaled_width"]), int(job["scaled_height"])
        command = [
            job["ffmpeg"], "-v", "error", "-y", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{width}x{height}", "-framerate", job["fps"], "-i", "-",
            "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            *job["codec_args"],
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            *job["container_args"], str(path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.frames: queue.Queue = queue.Queue(maxsize=24)
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        try:
            while True:
                data = self.frames.get()
                if data is None:
                    break
                self.process.stdin.write(data)
        except BaseException as error:  # surfaced on the next put/close
            self.error = error
            while self.frames.get() is not None:
                pass

    def failure(self) -> RuntimeError:
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            code = "still running"
        return RuntimeError(f"ffmpeg stopped while encoding the chunk: {self.error} (ffmpeg exit {code})")

    def put(self, data: bytes) -> None:
        if self.error:
            raise self.failure()
        self.frames.put(data)

    def close(self) -> None:
        self.frames.put(None)
        self.thread.join()
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if self.error:
            raise self.failure()
        code = self.process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed encoding the chunk (exit {code}).")

    def abort(self) -> None:
        try:
            self.process.kill()
        except OSError:
            pass
        self.process.wait()


class ChunkWriter:
    """FlashVSR+'s segment writer: drops the warm-up frames, crops the padding and sends the kept
    frames, in order, to the chunk's files: (path, frame count) pairs, e.g. head, main, tail."""

    def __init__(self, job: dict, chunk: dict, outputs: list[tuple[Path, int]], on_frames):
        width, height = int(job["scaled_width"]), int(job["scaled_height"])
        self.crop = (int(job["pad"]["top"]), int(job["pad"]["left"]), height, width)
        self.trim = int(chunk["trim"])
        self.keep = int(chunk["end"]) - int(chunk["start"]) - self.trim
        self.outputs = [(path, count) for path, count in outputs if count > 0]
        if sum(count for _path, count in self.outputs) != self.keep:
            raise ValueError("The chunk's output files do not add up to its kept frames.")
        self.seen = 0
        self.written = 0
        self.on_frames = on_frames
        self.encoders: list[Encoder] = []
        try:
            for path, _count in self.outputs:
                self.encoders.append(Encoder(job, path))
        except BaseException:
            self.abort()
            raise
        # Kept-frame index where each file ends.
        self.ends = list(itertools.accumulate(count for _path, count in self.outputs))

    def append(self, video: torch.Tensor, *, value_range: str = "neg_one_to_one") -> None:
        frames = video[0]
        count = frames.shape[1]
        low = max(0, self.trim - self.seen)
        high = min(count, self.trim + self.keep - self.seen)
        self.seen += count
        top, left, height, width = self.crop
        if high > low:
            # One conversion and one transfer per segment. 16-bit values are carried as int16
            # offset by 32768 (torch has no general uint16), restored on the CPU by flipping the
            # top bit: the same numbers as rounding (v + 1) * 32767.5.
            part = frames[:, low:high, top:top + height, left:left + width].float()
            part = part.clamp_(-1.0, 1.0).add_(1.0).mul_(32767.5).round_().sub_(32768.0).to(torch.int16)
            batch = part.permute(1, 2, 3, 0).contiguous().cpu().numpy().view(np.uint16)
            del part
            np.bitwise_xor(batch, 0x8000, out=batch)
            for frame in batch:
                target = bisect.bisect_right(self.ends, self.written)
                self.encoders[target].put(frame.astype("<u2", copy=False).tobytes())
                self.written += 1
        self.on_frames(self.seen)

    def close(self) -> None:
        for encoder in self.encoders:
            encoder.close()
        if self.written != self.keep:
            raise RuntimeError(f"FlashVSR+ produced {self.written} of the chunk's {self.keep} frames.")

    def abort(self) -> None:
        for encoder in self.encoders:
            encoder.abort()


def count_frames(ffmpeg: str, video: Path) -> int:
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe" if ffmpeg.lower().endswith(".exe") else "ffprobe"))
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=False,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return -1


class Progress:
    def __init__(self, job: dict):
        self.total = int(job["total_frames"])
        self.done = int(job["reused_frames"])
        self.status_path = Path(job["status_path"]) if job.get("status_path") else None
        self.chunk_count = int(job["chunk_count"])
        self.rendered = 0
        self.render_seconds = 0.0
        self.chunk_started = 0.0
        self.chunk_label = ""
        self.chunk_frames = 0
        self.chunk_trim = 0
        self.chunk_seen = 0

    def start_chunk(self, chunk: dict) -> None:
        self.chunk_started = time.monotonic()
        self.chunk_label = f"{int(chunk['index']) + 1}/{self.chunk_count}"
        self.chunk_frames = int(chunk["end"]) - int(chunk["start"])
        self.chunk_trim = int(chunk["trim"])
        self.chunk_seen = 0

    def live_kept(self) -> int:
        return max(0, self.chunk_seen - self.chunk_trim)

    def fps(self) -> float:
        """Delivered frames per second of rendering this session (warm-up frames cost time, not output)."""
        seconds = self.render_seconds + (time.monotonic() - self.chunk_started if self.chunk_started else 0.0)
        frames = self.rendered + (self.live_kept() if self.chunk_started else 0)
        return frames / seconds if seconds > 0 and frames > 0 else 0.0

    def report(self, seen: int) -> None:
        self.chunk_seen = min(seen, self.chunk_frames)
        done = self.done + self.live_kept()
        fps = self.fps()
        eta = format_duration((self.total - done) / fps) if fps > 0 else "calculating"
        percent = 100.0 * done / max(1, self.total)
        log(
            f"FlashVSR+ progress: chunk {self.chunk_label} frame {self.chunk_seen}/{self.chunk_frames}; "
            f"total {done}/{self.total} frames ({percent:.1f}%); {fps:.2f} fps; ETA {eta}"
        )
        self.write_status(done, fps, eta, "rendering")

    def finish_chunk(self) -> None:
        self.render_seconds += time.monotonic() - self.chunk_started
        kept = self.chunk_frames - self.chunk_trim
        self.rendered += kept
        self.done += kept
        self.chunk_started = 0.0

    def write_status(self, done: int, fps: float, eta: str, state: str) -> None:
        if not self.status_path:
            return
        status = {
            "state": state, "chunk": self.chunk_label, "frames_done": done, "frames_total": self.total,
            "percent": round(100.0 * done / max(1, self.total), 2), "fps": round(fps, 3), "eta": eta,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            temporary = self.status_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.status_path)
        except OSError:
            pass


def speed_patches(keep_dit_on_gpu: bool) -> None:
    """Runtime patches for FlashVSR+'s streaming path; they leave its pixels unchanged.

    - Its decoder hands frames back in system RAM, so the wavelet colour correction ran on the
      CPU: about 40% of the run at 1440p. Run it on the GPU (TF32 off, so the float32 maths
      matches the CPU's).
    - Before each decode segment it moves the whole DiT to RAM and back, to make room for the
      decoder at 4K. Below that there is room, so keep it on the GPU.
    """
    from inference.postprocessing import color_correction
    from inference.runners import stream

    original_call = color_correction.WaveletColorCorrector.__call__

    def correct_on_gpu(self, generated, reference):
        if torch.cuda.is_available() and generated.device.type != "cuda":
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                return original_call(self, generated.to("cuda"), reference.to("cuda"))
        return original_call(self, generated, reference)

    color_correction.WaveletColorCorrector.__call__ = correct_on_gpu
    if keep_dit_on_gpu:
        stream._offload_dit = lambda bundle, state, device: None
        stream._restore_dit = lambda bundle, state, device: None


def build_pipeline(job: dict):
    repo = Path(job["repo"]).resolve()
    sys.path.insert(0, str(repo))
    settings = job["model"]
    pixels = (int(job["scaled_width"]) + int(job["pad"]["left"]) + int(job["pad"]["right"])) * (
        int(job["scaled_height"]) + int(job["pad"]["top"]) + int(job["pad"]["bottom"])
    )
    keep = settings.get("keep_dit_on_gpu", "auto")
    speed_patches(pixels <= 2560 * 1536 if keep == "auto" else bool(keep))
    from inference import build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    config = stream_config_for_mode(
        settings["mode"],
        device="cuda:0",
        seed=int(settings["seed"]),
        decode_every=int(settings["decode_every"]),
        temporal_compression=int(settings["temporal_compression"]),
        attn_kernel=settings.get("attn_kernel", "auto"),
        color_correction=bool(settings["color_correction"]),
        cache_offload_mode=settings.get("cache_offload_mode", "auto"),
    )
    paths = model_paths_for_mode(repo, settings["mode"])
    started = time.monotonic()
    pipeline = build_inference_pipeline(config, paths)
    torch.cuda.synchronize()
    log(f"FlashVSR+ {settings['mode']} model loaded in {time.monotonic() - started:.1f}s (attention: {config.attn_kernel})")
    return pipeline, config


def runner_message(message: str) -> None:
    # Per-segment decode notes duplicate our own progress lines; keep the rest (KV cache policy).
    if not message.startswith("Decode segment"):
        log(f"FlashVSR+: {message}")


def part_path(final: Path, part: str) -> Path:
    return final.with_name(f"{final.stem}.{part}{final.suffix}")


def render_chunk(pipeline, config, job: dict, chunk: dict, progress: Progress, pool: ThreadPoolExecutor) -> None:
    from inference.config import TEMPORAL_DOWNSAMPLE
    from inference.preprocessing import TemporalVideoStream
    from inference.randomness import set_inference_seed

    final = Path(chunk["output"])
    fps = Fraction(job["fps"])
    start, end, trim = int(chunk["start"]), int(chunk["end"]), int(chunk["trim"])
    head, tail = int(chunk.get("head", 0)), int(chunk.get("tail", 0))
    count = end - start
    # (finished file, partial file, frames): head and tail frames are the overlap crossfaded with
    # the neighbouring chunk at a mid-shot join.
    files = [
        (part_path(final, "head"), head),
        (final, count - trim - head - tail),
        (part_path(final, "tail"), tail),
    ]
    # A partial file is named for this process: an earlier run's file that Windows has not let go
    # of yet (an encoder still closing it, a virus scan) cannot then block this one.
    files = [
        (path, path.with_name(f"{path.stem}.partial-{os.getpid()}{path.suffix}"), frames)
        for path, frames in files if frames > 0
    ]
    for path, _partial, _frames in files:
        for stale in path.parent.glob(f"{glob.escape(path.stem)}.partial*{path.suffix}"):
            try:
                stale.unlink()
            except OSError:
                pass
    log(f"Upscale chunk {int(chunk['index']) + 1}/{progress.chunk_count}: frames {start}-{end}, trim {trim}"
        + (f", head {head}" if head else "") + (f", tail {tail}" if tail else ""))
    progress.start_chunk(chunk)
    reader = FrameReader(job["ffmpeg"], job["source"], start, count, fps, int(job["source_width"]), int(job["source_height"]))
    writer = None
    stream = None
    try:
        writer = ChunkWriter(job, chunk, [(partial, frames) for _path, partial, frames in files], progress.report)
        window = int(config.decoder.decode_every) * int(config.temporal_compression)
        windows = LowResWindows(reader, count, job, pool).windows(window + 1, window)
        stream = TemporalVideoStream(windows, config.temporal_compression, TEMPORAL_DOWNSAMPLE)
        set_inference_seed(config.seed)
        pipeline.runner.run(stream, None, segment_writer=writer, progress=runner_message)
        writer.close()
    except BaseException:
        if writer is not None:
            writer.abort()
        for _path, partial, _frames in files:
            partial.unlink(missing_ok=True)
        raise
    finally:
        if stream is not None:
            stream.close()
        reader.close()
    for _path, partial, frames in files:
        encoded = count_frames(job["ffmpeg"], partial)
        if encoded != frames:
            for _p, other, _f in files:
                other.unlink(missing_ok=True)
            raise RuntimeError(f"The encoded chunk has {encoded} frames, expected {frames}: {partial.name}")
    # The main file last: with its signature it is what marks the chunk finished.
    for path, partial, _frames in sorted(files, key=lambda item: item[0] == final):
        os.replace(partial, path)
    signature = final.with_name(final.name + ".sig.json")
    signature.write_text(json.dumps(chunk["signature"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    progress.finish_chunk()
    log(f"Wrote upscaled chunk: {final}")


CHUNK_ATTEMPTS = 3


def main() -> int:
    parser = argparse.ArgumentParser(description="Render FlashVSR+ upscale chunks listed in a job file.")
    parser.add_argument("job")
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    end_children_with_worker()
    exit_with_parent()
    if not torch.cuda.is_available():
        log("FlashVSR+ needs a CUDA GPU; torch cannot see one.")
        return 2
    progress = Progress(job)
    progress.write_status(progress.done, 0.0, "calculating", "loading")
    pipeline, config = build_pipeline(job)
    try:
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=6) as pool:
            for chunk in job["chunks"]:
                for attempt in range(1, CHUNK_ATTEMPTS + 1):
                    try:
                        render_chunk(pipeline, config, job, chunk, progress, pool)
                        break
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as error:
                        # A transient failure (e.g. the encoder pipe dropping) costs this chunk only.
                        progress.chunk_started = 0.0
                        if attempt == CHUNK_ATTEMPTS:
                            raise
                        log(f"FlashVSR+ chunk {int(chunk['index']) + 1} failed ({error}); retrying ({attempt}/{CHUNK_ATTEMPTS - 1}).")
                        torch.cuda.empty_cache()
                        time.sleep(5)
    except torch.cuda.OutOfMemoryError:
        log(
            "FlashVSR+ ran out of GPU memory. Close other GPU programs (Resolve, games, ComfyUI jobs) "
            "or set FlashVSR+ KV cache offload to 'always', then run the stage again: finished chunks are kept."
        )
        progress.write_status(progress.done, 0.0, "", "out of memory")
        return 4
    progress.write_status(progress.done, progress.fps(), "0m 00s", "complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

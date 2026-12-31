from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
from collections.abc import Collection
from pathlib import Path
from typing import Any

import artifact_ids as aid
import ltx_colorize
import openai_generate_reference as openai_images
from reference_sets import EXTRA_REFERENCES_FIELD, REFERENCE_KEYS, additional_references, encode_additional_references, reference_items
from comfy_api import ensure_node_types, extract_output_files, queue_prompt, wait_for_comfy, wait_for_prompt
from common import (
    ROOT,
    copy_to_comfy_input,
    file_fingerprint,
    find_ffmpeg,
    load_local_config,
    newest_output as newest_comfy_output,
    replace_with_retry,
    resolve_path,
    root_relative,
    safe_stem,
    resumable_output,
    video_info,
    write_signature,
)
from dependency_manager import H3_COLOR_MODELS, H3_LICENSE_REQUIRED
from intermediate_video import codec_args as intermediate_codec_args, comfy_video_combine_inputs, container_args, joined_signature
from stream_copy import copy_join, count_video_packets, require_frames

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
REFERENCE_INPUT_COPY_STRATEGY = "content-keyed-v1"
# A shot can use a different colourisation method from the rest of the project, for the shots the
# project's method leaves grey or washed out. Empty follows the Colour tab's method.
COLOUR_METHOD_FIELD = "colour_method"
SHOT_METHODS = ("deepexemplar", "colormnet", "cmnet2", "ltx", "openai")


def read_manifest(path: Path) -> tuple[str | None, list[dict[str, str]]]:
    source_video = None
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        while True:
            pos = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith("#"):
                if line.startswith("# source_video="):
                    source_video = line.split("=", 1)[1].strip()
                continue
            handle.seek(pos)
            for row in csv.DictReader(handle):
                if row.get("enabled", "true").strip().lower() not in {"false", "0", "no", "off"}:
                    rows.append(row)
            break
    return source_video, rows


def parse_time(text: str) -> float:
    text = text.strip()
    if not text:
        return 0.0
    parts = text.split(":")
    if len(parts) == 1:
        return float(parts[0])
    seconds = float(parts[-1])
    minutes = int(parts[-2])
    hours = int(parts[-3]) if len(parts) > 2 else 0
    return hours * 3600 + minutes * 60 + seconds


def method_suffix(method: str) -> str:
    if method in {"colormnet", "cmnet2", "openai", "ltx", *H3_COLOR_MODELS}:
        return method
    return "deepexemplar"


def processing_dimensions(width: int, height: int, processing_height: str) -> tuple[int, int]:
    text = str(processing_height or "source").strip().lower()
    if text in {"", "source", "original", "0"}:
        return width, height
    try:
        target_h = int(float(text.rstrip("p")))
    except ValueError:
        return width, height
    if target_h <= 0 or height <= target_h:
        return width, height
    scale = target_h / height
    target_w = max(2, int(round(width * scale / 2) * 2))
    target_h = max(2, int(round(target_h / 2) * 2))
    return target_w, target_h


CURRENT_INTERMEDIATE_PROFILE = "high"


def working_codec_args(*, fast: bool = False) -> list[str]:
    return intermediate_codec_args(CURRENT_INTERMEDIATE_PROFILE, fast=fast)


def working_container_args(path: Path) -> list[str]:
    return container_args(str(path), CURRENT_INTERMEDIATE_PROFILE)


def downscaled_video_signature(source: Path, width: int, height: int) -> dict[str, Any]:
    return {
        "version": 2,
        "tool": "colorize_video.py",
        "kind": "grayscale processing input",
        "source": root_relative(source),
        "source_fingerprint": file_fingerprint(source),
        "width": width,
        "height": height,
        "grayscale": True,
        "intermediate_profile": CURRENT_INTERMEDIATE_PROFILE,
    }


def prepare_processing_video(ffmpeg: str, source: Path, width: int, height: int, original_width: int, original_height: int) -> Path:
    """Create the shared, always-grayscale video input used by both colourisation backends.

    Dearchive can introduce colour, so this intermediate is produced even when the requested
    processing dimensions match the source. Shot ranges are selected from this file in ComfyUI.
    """
    digest = file_fingerprint(source)["sha256"][:12]
    output = ROOT / ".cache" / "colorize_inputs" / f"{safe_stem(source.name)}_{digest}_{width}x{height}_gray.mkv"
    sig = downscaled_video_signature(source, width, height)
    if resumable_output(output, sig, width=width, height=height):
        print(f"Reuse grayscale colourisation input: {output}", flush=True)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-vf",
        f"scale={width}:{height}:flags=lanczos,hue=s=0,setsar=1",
        "-an",
        *working_codec_args(),
        *working_container_args(partial),
        str(partial),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    replace_with_retry(partial, output)
    write_signature(output, sig)
    print(f"Wrote grayscale colourisation input: {output}", flush=True)
    return output


def prepare_processing_reference(reference: Path, width: int, height: int) -> Path:
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return reference

    try:
        with Image.open(reference) as image:
            if image.width == width and image.height == height:
                return reference
            digest = file_fingerprint(reference)["sha256"][:12]
            output = ROOT / ".cache" / "colorize_refs" / f"{safe_stem(reference.stem)}_{digest}_{width}x{height}.png"
            sig = {
                "version": 1,
                "tool": "colorize_video.py",
                "kind": "processing reference",
                "source": root_relative(reference),
                "source_fingerprint": file_fingerprint(reference),
                "width": width,
                "height": height,
            }
            if resumable_output(output, sig, width=width, height=height):
                return output
            output.parent.mkdir(parents=True, exist_ok=True)
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
            fitted = ImageOps.contain(image.convert("RGB"), (width, height), resampling)
            canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
            canvas.save(output, format="PNG")
            write_signature(output, sig)
            return output
    except Exception:
        return reference


def copy_reference_to_comfy_input(reference: Path, comfy_dir: Path, width: int | None = None, height: int | None = None) -> str:
    if width and height:
        reference = prepare_processing_reference(reference, width, height)
    target_dir = comfy_dir / "input" / "arp_colorize_refs"
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = file_fingerprint(reference)["sha256"][:12]
    suffix = reference.suffix.lower() or ".png"
    target = target_dir / f"{safe_stem(reference.stem)}_{digest}{suffix}"
    if (
        not target.exists()
        or target.stat().st_size != reference.stat().st_size
        or file_fingerprint(target)["sha256"] != file_fingerprint(reference)["sha256"]
    ):
        shutil.copy2(reference, target)
    return str(Path("arp_colorize_refs") / target.name).replace("\\", "/")


def default_output(manifest: Path, manifest_source: str | None, method: str) -> Path:
    # Match the artifact name the GUI locates by (references.colorized_output_for_manifest), so the
    # method="both" path — the only path that reaches default_output, since single methods get an
    # explicit --output — writes files the UI can find. The old "<stem>_<method>_colorized.mp4" name
    # drifted from the artifact-id scheme and left "both" outputs invisible to the GUI.
    ident = aid.colorized_identity(manifest.stem, method)
    name_src = Path(manifest_source).name if manifest_source else manifest.name
    return ROOT / "intermediate" / "outpainted_colorized" / aid.artifact_name(aid.source_word(name_src), "color", ident, "mkv")


def reference_signature(row: dict[str, str], *, colour_only: bool = False) -> dict[str, Any]:
    refs = row_references(row, colour_only=colour_only)
    return {
        "start": row.get("start", ""),
        "end": row.get("end", ""),
        "start_frame": row.get("start_frame", ""),
        "end_frame": row.get("end_frame", ""),
        "references": [
            {"selected_frame": item["selected_frame"], "reference": root_relative(item["path"]), "reference_fingerprint": file_fingerprint(item["path"])}
            for item in refs
        ],
        "fade_to_next": row.get("fade_to_next", ""),
        "crossfade_seconds": row.get("crossfade_seconds", ""),
    }


def row_path_signature(row: dict[str, str], key: str) -> dict[str, Any]:
    text = row.get(key, "")
    if not text:
        return {"path": ""}
    path = resolve_path(text)
    sig: dict[str, Any] = {"path": root_relative(path)}
    if path.exists():
        sig["fingerprint"] = file_fingerprint(path)
    else:
        sig["missing"] = True
    return sig


def shot_input_signature(row: dict[str, str], *, colour_only: bool = False) -> dict[str, Any]:
    """Everything about a manifest row that can make a cached shot segment stale."""
    refs = row_references(row, colour_only=colour_only)
    # A shot's own colour method is signed by the run that uses it (shot_method_segments), so adding
    # the column leaves every cached segment of the project's own method valid.
    unsigned_row_keys = {"color_reference_previous", COLOUR_METHOD_FIELD, *LTX_ROW_KEYS}
    signed = {key: row.get(key, "") for key in sorted(row) if key not in unsigned_row_keys}
    if signed.get(EXTRA_REFERENCES_FIELD):
        # Extra references carry their own optional keys; only what they show is signed here.
        signed[EXTRA_REFERENCES_FIELD] = json.dumps(
            [{key: item.get(key, "") for key in REFERENCE_KEYS} for item in additional_references(row)], separators=(",", ":"),
        )
    return {
        "row": signed,
        "source_reference": row_path_signature(row, "source_reference"),
        "color_reference": row_path_signature(row, "color_reference"),
        "references": [
            {"selected_frame": item["selected_frame"], "reference": root_relative(item["path"]), "reference_fingerprint": file_fingerprint(item["path"])}
            for item in refs
        ],
    }


def method_settings_signature(args: argparse.Namespace) -> dict[str, Any]:
    settings = {
        "method": args.method,
        "use_torch_compile": args.use_torch_compile,
        # Retired ComfyUI encoder settings, frozen at their last defaults so existing
        # segments stay valid; ComfyUI renders now follow the intermediate profile.
        "video_format": "video/h264-mp4",
        "crf": 18,
        "processing_height": getattr(args, "processing_height", "source"),
        "intermediate_profile": getattr(args, "intermediate_profile", "high"),
    }
    if args.method == "openai":
        settings.update(
            {
                "openai_model": args.openai_model,
                "openai_previous_frames": args.openai_previous_frames,
                "openai_prompt": args.openai_prompt,
                "openai_size": args.openai_size,
                "openai_quality": args.openai_quality,
            }
        )
    elif args.method == "colormnet":
        settings.update(
            {
                "colormnet_memory_mode": args.colormnet_memory_mode,
                "colormnet_feature_encoder": args.colormnet_feature_encoder,
                "colormnet_text_guidance": args.colormnet_text_guidance,
                "colormnet_text_guidance_weight": args.colormnet_text_guidance_weight,
            }
        )
    elif args.method == "ltx":
        settings.update(ltx_colorize.settings_signature(args))
    elif args.method in H3_COLOR_MODELS:
        import minimax_h3_colorize

        settings.update(minimax_h3_colorize.settings_signature(args.method))
    elif args.method == "cmnet2":
        settings.update(
            {
                "cmnet2_top_k": args.cmnet2_top_k,
                "cmnet2_mem_every": args.cmnet2_mem_every,
                "cmnet2_runtime": root_relative(resolve_path(args.cmnet2_dir)),
                "cmnet2_model": root_relative(resolve_path(args.cmnet2_model)) if args.cmnet2_model else "auto",
            }
        )
    else:
        settings.update(
            {
                "frame_propagate": args.frame_propagate,
                "use_half_resolution": args.use_half_resolution,
                "use_sage_attention": args.use_sage_attention,
            }
        )
    return settings


def signature(
    args: argparse.Namespace, manifest: Path, source_video: Path, rows: list[dict[str, str]],
    *, override_indices: Collection[int] = (),
) -> dict[str, Any]:
    colour_only = [args.method in H3_COLOR_MODELS and index not in override_indices for index in range(len(rows))]
    return {
        "version": 11,
        "tool": "colorize_video.py",
        "reference_input_copy": REFERENCE_INPUT_COPY_STRATEGY,
        "manifest": root_relative(manifest),
        "manifest_fingerprint": file_fingerprint(manifest),
        "source_video": root_relative(source_video),
        "source_fingerprint": file_fingerprint(source_video),
        "grayscale_video_input": args.method != "openai",
        "references": [reference_signature(row, colour_only=only) for row, only in zip(rows, colour_only)],
        "shot_inputs": [shot_input_signature(row, colour_only=only) for row, only in zip(rows, colour_only)],
        "settings": method_settings_signature(args),
        **({"ltx_shots": [ltx_shot_signature(row) for row in rows]} if args.method == "ltx" else {}),
    }


def row_reference(row: dict[str, str]) -> Path:
    ref = row.get("color_reference") or row.get("reference") or row.get("source_reference") or ""
    if not ref:
        raise RuntimeError("Manifest row has no color_reference/reference/source_reference.")
    path = resolve_path(ref)
    if not path.exists() and row.get("source_reference"):
        path = resolve_path(row["source_reference"])
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    return path


def row_references(row: dict[str, str], *, colour_only: bool = False) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for item in reference_items(row):
        effective = dict(row)
        effective.update(item)
        if colour_only:
            reference = effective.get("color_reference") or effective.get("reference")
            if not reference or not (path := resolve_path(reference)).is_file():
                continue
        else:
            path = row_reference(effective)
        values.append({
            "path": path,
            "selected_frame": optional_int(item.get("selected_frame")),
            "guide_strength": optional_float(item.get("guide_strength")),
        })
    return values


def optional_float(value: str | None) -> float | None:
    try:
        text = str(value or "").strip()
        return float(text) if text else None
    except ValueError:
        return None


# LTX Colorizer per-shot and per-reference settings. Only the LTX method reads them, so they never
# make another method's cached segments stale.
LTX_ROW_KEYS = ("ltx_lora_strength", "guide_strength")


def ltx_shot_signature(row: dict[str, str]) -> dict[str, Any]:
    return {
        "ltx_lora_strength": row.get("ltx_lora_strength", ""),
        "guide_strengths": [item["guide_strength"] for item in row_references(row)],
    }


def build_prompt(
    video_name: str,
    ref_names: str | list[str],
    start_frame: int,
    frame_count: int,
    width: int,
    height: int,
    fps: float,
    args: argparse.Namespace,
    prefix: str,
) -> dict[str, Any]:
    if isinstance(ref_names, str):
        ref_names = [ref_names]
    if not ref_names:
        raise RuntimeError("At least one reference image is required.")
    prompt: dict[str, Any] = {
        "1": {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": video_name,
                "force_rate": 0.0,
                "custom_width": 0,
                "custom_height": 0,
                "frame_load_cap": frame_count,
                "skip_first_frames": start_frame,
                "select_every_nth": 1,
                "format": "None",
            },
        },
        "4": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["3", 0],
                "frame_rate": fps,
                "loop_count": 0,
                "filename_prefix": prefix,
                **comfy_video_combine_inputs(args.intermediate_profile),
                "save_metadata": True,
                "pingpong": False,
                "save_output": True,
            },
        },
    }
    if len(ref_names) != 1:
        raise RuntimeError("ColorMNet and Deep Exemplar accept exactly one reference image per shot.")
    prompt["2"] = {"class_type": "LoadImage", "inputs": {"image": ref_names[0]}}
    prompt["3"] = colorization_node(args, width, height, ["2", 0])
    return prompt


def colorization_node(args: argparse.Namespace, width: int, height: int, reference_input: list[Any] | None = None) -> dict[str, Any]:
    reference_input = reference_input or ["2", 0]
    if args.method == "colormnet":
        return {
            "class_type": "ColorMNetVideo",
            "inputs": {
                "video_frames": ["1", 0],
                "reference_image": reference_input,
                "target_width": width,
                "target_height": height,
                "memory_mode": args.colormnet_memory_mode,
                "feature_encoder": args.colormnet_feature_encoder,
                "use_fp16": True,
                "use_torch_compile": args.use_torch_compile,
                "text_guidance": args.colormnet_text_guidance,
                "text_guidance_weight": args.colormnet_text_guidance_weight,
            },
        }
    return {
        "class_type": "DeepExColorVideoNode",
        "inputs": {
            "video_frames": ["1", 0],
            "reference_image": reference_input,
            "frame_propagate": args.frame_propagate,
            "use_half_resolution": args.use_half_resolution,
            "target_width": width,
            "target_height": height,
            "use_torch_compile": args.use_torch_compile,
            "use_sage_attention": args.use_sage_attention,
        },
    }


def newest_output(files: list[Path]) -> Path:
    return newest_comfy_output(files, VIDEO_EXTS, "video output")


def segment_signature(
    args: argparse.Namespace,
    source_video: Path,
    row: dict[str, str],
    references: list[dict[str, Any]],
    start_frame: int,
    end_frame: int,
    base_start_frame: int,
    base_end_frame: int,
    width: int,
    height: int,
    fps: float,
) -> dict[str, Any]:
    if isinstance(references, Path):
        references = [{"path": references, "selected_frame": optional_int(row.get("selected_frame"))}]
    return {
        "version": 10,
        "tool": "colorize_video.py",
        "kind": f"{args.method} segment",
        "reference_input_copy": REFERENCE_INPUT_COPY_STRATEGY,
        "source_video": root_relative(source_video),
        "source_fingerprint": file_fingerprint(source_video),
        "grayscale_video_input": True,
        "references": [
            {"selected_frame": item["selected_frame"], "reference": root_relative(item["path"]), "reference_fingerprint": file_fingerprint(item["path"])}
            for item in references
        ],
        "shot_input": shot_input_signature(row),
        "row_start": row.get("start", ""),
        "row_end": row.get("end", ""),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "base_start_frame": base_start_frame,
        "base_end_frame": base_end_frame,
        "fade_to_next": row.get("fade_to_next", ""),
        "crossfade_seconds": row.get("crossfade_seconds", ""),
        "width": width,
        "height": height,
        "fps": fps,
        "settings": method_settings_signature(args),
    }


def segment_resumable(chunk: Path, chunk_sig: dict[str, Any], width: int, height: int, expected_frames: int) -> bool:
    if not resumable_output(chunk, chunk_sig, width=width, height=height):
        return False
    try:
        info = video_info(chunk)
    except Exception:
        return False
    return abs(int(info["frames"]) - expected_frames) <= 3


def normalize_clip(ffmpeg: str, source: Path, output: Path, fps: float, expected_frames: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    vf = f"setpts=N/({fps:.8f}*TB),fps={fps:.8f},trim=end_frame={expected_frames},setpts=N/({fps:.8f}*TB),setsar=1"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-vf",
        vf,
        "-an",
        "-r",
        f"{fps:.8f}",
        "-fps_mode",
        "cfr",
        *working_codec_args(),
        *working_container_args(partial),
        str(partial),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    replace_with_retry(partial, output)


def truthy(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "on"}


def transition_seconds(row: dict[str, str]) -> float:
    if not truthy(row.get("fade_to_next", "")):
        return 0.0
    try:
        return max(0.0, float(row.get("crossfade_seconds", "") or 0.0))
    except ValueError:
        return 0.0

def optional_int(value: str | None) -> int | None:
    try:
        text = str(value or "").strip()
        if not text:
            return None
        return int(float(text))
    except ValueError:
        return None


def shot_plan(rows: list[dict[str, str]], total_frames: int, fps: float) -> tuple[list[dict[str, int]], list[int]]:
    base: list[tuple[int, int]] = []
    start_frame = 0
    for index, row in enumerate(rows):
        row_start = optional_int(row.get("start_frame"))
        row_end = optional_int(row.get("end_frame"))
        if row_start is not None:
            start_frame = max(0, min(total_frames - 1, row_start))
        if row_end is not None:
            end_frame = min(total_frames, max(start_frame + 1, row_end))
        else:
            end_frame = min(total_frames, max(start_frame + 1, round(parse_time(row.get("end", "")) * fps)))
        if index == len(rows) - 1:
            end_frame = total_frames
        base.append((start_frame, end_frame))
        start_frame = end_frame

    transitions = [0 for _ in rows]
    for index, row in enumerate(rows[:-1]):
        frames = int(round(transition_seconds(row) * fps))
        if frames <= 0:
            continue
        left = max(1, base[index][1] - base[index][0])
        right = max(1, base[index + 1][1] - base[index + 1][0])
        transitions[index] = max(1, min(frames, left, right))

    plan: list[dict[str, int]] = []
    for index, (base_start, base_end) in enumerate(base):
        prev_frames = transitions[index - 1] if index > 0 else 0
        next_frames = transitions[index] if index < len(transitions) else 0
        pre = prev_frames // 2
        post = next_frames - (next_frames // 2)
        actual_start = max(0, base_start - pre)
        actual_end = min(total_frames, base_end + post)
        plan.append(
            {
                "base_start": base_start,
                "base_end": base_end,
                "start": actual_start,
                "end": max(actual_start + 1, actual_end),
            }
        )
    return plan, transitions


def stitch(ffmpeg: str, chunks: list[Path], output: Path, fps: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    # The segments are already in the working codec: join their packets rather than re-encoding
    # the whole film, falling back to the re-encode only if they cannot be joined as they are.
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    expected = sum(count_video_packets(ffmpeg, chunk) for chunk in chunks)
    print(f"Joining {len(chunks)} colourised segment(s) into {output.name} ({expected} frames)", flush=True)
    if copy_join(ffmpeg, chunks, partial, expected, working_container_args(partial)):
        replace_with_retry(partial, output)
        return
    concat = output.with_suffix(".concat.txt")
    concat.write_text("".join("file '" + str(chunk).replace("'", "'\\''") + "'\n" for chunk in chunks), encoding="utf-8")
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    cmd = [
        ffmpeg,
        "-y",
        # Segments can differ in colour tags; without -reinit_filter 0 each change rebuilds the
        # filter graph, restarting setpts' N, and the fps filter then drops thousands of frames.
        "-reinit_filter",
        "0",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat),
        "-vf",
        f"setpts=N/({fps:.8f}*TB),fps={fps:.8f},setsar=1",
        "-an",
        "-r",
        f"{fps:.8f}",
        "-fps_mode",
        "cfr",
        *working_codec_args(),
        *working_container_args(partial),
        str(partial),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    concat.unlink(missing_ok=True)
    require_frames(ffmpeg, partial, expected, "The colourised video")
    replace_with_retry(partial, output)


def transition_groups(transitions: list[int]) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    start = 0
    for index, frames in enumerate(transitions):
        if frames > 0:
            continue
        groups.append((start, index))
        start = index + 1
    if transitions:
        groups.append((start, len(transitions) - 1))
    elif not groups:
        groups.append((0, 0))
    return [(left, right) for left, right in groups if left <= right]


def xfade_group(ffmpeg: str, chunks: list[Path], transitions: list[int], output: Path, fps: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    cmd = [ffmpeg, "-y"]
    for chunk in chunks:
        cmd += ["-i", str(chunk)]

    filters: list[str] = []
    for index in range(len(chunks)):
        filters.append(f"[{index}:v]setpts=N/({fps:.8f}*TB),fps=fps={fps:.8f}[v{index}]")

    previous = "v0"
    accumulated = video_info(chunks[0])["frames"] / fps
    for index in range(1, len(chunks)):
        duration = max(1 / fps, transitions[index - 1] / fps)
        offset = max(0.0, accumulated - duration)
        current = f"x{index}"
        filters.append(f"[{previous}][v{index}]xfade=transition=fade:duration={duration:.8f}:offset={offset:.8f},setpts=PTS-STARTPTS[{current}]")
        previous = current
        accumulated += video_info(chunks[index])["frames"] / fps - duration
    pixel_format = "yuv444p10le" if CURRENT_INTERMEDIATE_PROFILE == "lossless" else "yuv420p"
    filters.append(f"[{previous}]format={pixel_format}[vout]")

    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-an",
        "-r",
        f"{fps:.8f}",
        "-fps_mode",
        "cfr",
        *working_codec_args(),
        *working_container_args(partial),
        str(partial),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    replace_with_retry(partial, output)


def stitch_colorized(ffmpeg: str, chunks: list[Path], transitions: list[int], output: Path, fps: float, source_stem: str) -> None:
    if not any(transitions):
        stitch(ffmpeg, chunks, output, fps)
        return

    group_outputs: list[Path] = []
    group_dir = ROOT / ".cache" / "colorized_chunks" / "crossfaded" / source_stem
    group_dir.mkdir(parents=True, exist_ok=True)
    for group_index, (left, right) in enumerate(transition_groups(transitions)):
        group_chunks = chunks[left : right + 1]
        if len(group_chunks) == 1:
            group_outputs.append(group_chunks[0])
            continue
        group_transitions = transitions[left:right]
        group_output = group_dir / f"group_{group_index:04d}_{left:04d}_{right:04d}.mkv"
        # Only a group whose shots or fades changed is crossfaded again.
        group_sig = {
            "kind": "colourised crossfade group",
            "chunks": [file_fingerprint(chunk) for chunk in group_chunks],
            "transitions": group_transitions,
            "fps": fps,
            "profile": CURRENT_INTERMEDIATE_PROFILE,
        }
        if resumable_output(group_output, group_sig):
            print(f"Reuse crossfaded shots {left + 1}-{right + 1}: {group_output.name}", flush=True)
        else:
            xfade_group(ffmpeg, group_chunks, group_transitions, group_output, fps)
            write_signature(group_output, group_sig)
        group_outputs.append(group_output)
    stitch(ffmpeg, group_outputs, output, fps)


def prepare_openai_source_frames(
    ffmpeg: str,
    source: Path,
    width: int,
    height: int,
    total_frames: int,
) -> Path:
    """Extract colour-preserving source frames for cloud image editing.

    The directory is content-addressed, so it remains safe to reuse across interrupted jobs and
    never shares frames with the compulsory grayscale inputs used by the local colourizers.
    """
    digest = file_fingerprint(source)["sha256"][:16]
    frame_dir = ROOT / ".cache" / "openai_colorize" / f"{safe_stem(source.name)}_{digest}_{width}x{height}" / "source"
    expected = [frame_dir / f"frame_{index:08d}.png" for index in range(total_frames)]
    if expected and all(path.is_file() for path in expected):
        print(f"Reuse {total_frames} colour source frames for OpenAI Cloud: {frame_dir}", flush=True)
        return frame_dir
    frame_dir.mkdir(parents=True, exist_ok=True)
    pattern = frame_dir / "frame_%08d.png"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-vf",
        f"scale={width}:{height}:flags=lanczos,setsar=1",
        "-an",
        "-vsync",
        "0",
        "-start_number",
        "0",
        str(pattern),
    ]
    print(f"Extracting {total_frames} colour-preserving frames for OpenAI Cloud...", flush=True)
    subprocess.run(cmd, check=True)
    missing = [path for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"FFmpeg extracted an incomplete frame sequence; first missing frame: {missing[0]}")
    print(f"Extracted {total_frames} source frames: {frame_dir}", flush=True)
    return frame_dir


def openai_frame_prompt(previous_count: int, reference_count: int) -> tuple[str, str]:
    parts = ["The first image is the current source frame and is the only image to edit."]
    if previous_count:
        if previous_count > 1:
            parts.append(
                f"Images 2-{previous_count + 1} are preceding generated frames in chronological order, oldest first; "
                "use them only for temporal continuity of colours, texture, grain, lighting and identity."
            )
        else:
            parts.append(
                "Image 2 is the immediately preceding generated frame; use it only for temporal continuity "
                "of colours, texture, grain, lighting and identity."
            )
    reference_start = previous_count + 2
    reference_end = previous_count + reference_count + 1
    if reference_count:
        if reference_count > 1:
            parts.append(
                f"Images {reference_start}-{reference_end} are the approved colour references for this shot; "
                "use all of them to infer stable object, clothing, skin, architecture and landscape colours throughout the pan."
            )
        else:
            parts.append(
                f"Image {reference_start} is the approved colour reference for this shot; use it to infer "
                "stable object, clothing, skin, architecture and landscape colours throughout the pan."
            )
    parts.append(
        "Never copy composition, people, poses or geometry from a preceding frame or reference into the current frame."
    )
    instructions = " ".join(parts)
    return "", instructions


def openai_frame_signature(
    args: argparse.Namespace,
    source_frame: Path,
    previous_frames: list[Path],
    references: list[Path],
    shot_index: int,
    frame_index: int,
) -> dict[str, Any]:
    return {
        "version": 1,
        "tool": "colorize_video.py",
        "kind": "OpenAI Cloud colourized frame",
        "frame": frame_index,
        "shot": shot_index,
        "source": file_fingerprint(source_frame),
        "previous_generated_frames": [file_fingerprint(path) for path in previous_frames],
        "references": [
            {"path": root_relative(path), "fingerprint": file_fingerprint(path)} for path in references
        ],
        "model": args.openai_model,
        "prompt": args.openai_prompt,
        "size": args.openai_size,
        "quality": args.openai_quality,
    }


def assemble_openai_frames(ffmpeg: str, frame_dir: Path, output: Path, fps: float, total_frames: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{fps:.12g}",
        "-start_number",
        "0",
        "-i",
        str(frame_dir / "frame_%08d.png"),
        "-frames:v",
        str(total_frames),
        "-an",
        *working_codec_args(),
        *working_container_args(partial),
        str(partial),
    ]
    print("Assembling OpenAI Cloud frames into the colorized video...", flush=True)
    subprocess.run(cmd, check=True)
    replace_with_retry(partial, output)


def run_openai_colorization(
    args: argparse.Namespace,
    manifest: Path,
    source_video: Path,
    rows: list[dict[str, str]],
    output: Path,
    output_sig: dict[str, Any],
    ffmpeg: str,
    width: int,
    height: int,
    fps: float,
    total_frames: int,
) -> int:
    token = str(args.api_key or "").strip()
    if not token:
        raise RuntimeError("Missing OpenAI API key. Add it in ARP Settings before running OpenAI Cloud colorization.")
    previous_limit = max(0, min(12, int(args.openai_previous_frames)))
    plan, _transitions = shot_plan(rows, total_frames, fps)
    source_dir = prepare_openai_source_frames(ffmpeg, source_video, width, height, total_frames)
    # Keep the cache location stable when a project save rewrites identical files with new mtimes.
    # Per-frame signatures below still invalidate precisely when source, prompt, model, history or
    # reference content changes.
    cache_identity = {
        "source_sha256": output_sig["source_fingerprint"]["sha256"],
        "manifest": root_relative(manifest),
        "width": width,
        "height": height,
        "model": args.openai_model,
    }
    digest = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    generated_dir = ROOT / ".cache" / "openai_colorize" / f"{safe_stem(source_video.name)}_{digest}_{width}x{height}" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)

    row_references_cache = [[item["path"] for item in row_references(row)] for row in rows]
    print(
        f"OpenAI Cloud colorization: {total_frames} frames, model {args.openai_model}, "
        f"up to {previous_limit} preceding frame(s), all shot references.",
        flush=True,
    )
    print("Each completed frame is cached; this job can be stopped and resumed.", flush=True)
    history: list[Path] = []
    active_shot = -1
    reused = 0
    for frame_index in range(total_frames):
        shot_index = next(
            (index for index, item in enumerate(plan) if item["base_start"] <= frame_index < item["base_end"]),
            len(rows) - 1,
        )
        if shot_index != active_shot:
            history = []
            active_shot = shot_index
        previous = history[-previous_limit:] if previous_limit else []
        references = row_references_cache[shot_index]
        source_frame = source_dir / f"frame_{frame_index:08d}.png"
        generated = generated_dir / f"frame_{frame_index:08d}.png"
        frame_sig = openai_frame_signature(args, source_frame, previous, references, shot_index, frame_index)
        if not args.force and resumable_output(generated, frame_sig, width=width, height=height):
            reused += 1
        else:
            role_prompt, reference_instructions = openai_frame_prompt(len(previous), len(references))
            child = argparse.Namespace(
                source_image=source_frame,
                output=generated,
                api_key=token,
                model=args.openai_model,
                prompt=args.openai_prompt,
                prompt_suffix="",
                add_prompt=role_prompt,
                reference_instructions=reference_instructions,
                size=args.openai_size,
                quality=args.openai_quality,
                timeout=args.openai_timeout,
                max_retries=args.openai_max_retries,
                force=True,
                no_normalize_to_source_size=False,
                dry_run=False,
                quiet=True,
            )
            # Input order is significant and is described explicitly in the prompt.
            openai_images.generate(child, [*previous, *references])
            write_signature(generated, frame_sig)
        history.append(generated)
        print(
            f"OpenAI Cloud frame {frame_index + 1}/{total_frames}; "
            f"shot {shot_index + 1}/{len(rows)}; cached {reused}",
            flush=True,
        )
    assemble_openai_frames(ffmpeg, generated_dir, output, fps, total_frames)
    write_signature(output, output_sig)
    print(f"Wrote OpenAI Cloud colorized video: {output}", flush=True)
    return 0


def run_cmnet2_colorization(
    args: argparse.Namespace,
    source_video: Path,
    rows: list[dict[str, str]],
    output: Path,
    output_sig: dict[str, Any],
    ffmpeg: str,
    width: int,
    height: int,
    fps: float,
    total_frames: int,
    shot_segments: dict[int, Path] | None = None,
) -> int:
    """Colorize each true shot with every one of its timed CMNET2 reference anchors."""
    from cmnet2_runtime import CMNet2Session, resolve_model

    runtime_dir = resolve_path(args.cmnet2_dir)
    model_path = resolve_model(runtime_dir, args.cmnet2_model, args.comfy_dir)
    plan, transitions = shot_plan(rows, total_frames, fps)
    cache_dir = ROOT / ".cache" / "colorized_chunks" / "cmnet2" / safe_stem(source_video.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    session: CMNet2Session | None = None
    chunks: list[Path] = []

    for index, row in enumerate(rows):
        if shot_segments and index in shot_segments:
            chunks.append(shot_segments[index])
            continue
        item = plan[index]
        start_frame, end_frame = item["start"], item["end"]
        frame_count = max(1, end_frame - start_frame)
        references = row_references(row)
        prepared_references = [
            {
                **reference,
                "path": prepare_processing_reference(reference["path"], width, height),
            }
            for reference in references
        ]
        chunk = cache_dir / f"segment_{index:04d}_{start_frame:06d}_{end_frame:06d}.mkv"
        chunk_sig = segment_signature(
            args,
            source_video,
            row,
            references,
            start_frame,
            end_frame,
            item["base_start"],
            item["base_end"],
            width,
            height,
            fps,
        )
        if not args.force and segment_resumable(chunk, chunk_sig, width, height, frame_count):
            print(f"Reuse CMNET2 segment {index + 1}/{len(rows)}: {chunk}", flush=True)
            chunks.append(chunk)
            continue
        if session is None:
            session = CMNet2Session(
                runtime_dir,
                model_path,
                top_k=args.cmnet2_top_k,
                mem_every=args.cmnet2_mem_every,
                max_frames=total_frames,
            )
        frame_labels = ", ".join(
            str(reference["selected_frame"]) if reference["selected_frame"] is not None else "unspecified"
            for reference in references
        )
        print(
            f"Colorize segment {index + 1}/{len(rows)} with CMNET2: frames {start_frame}-{end_frame}; "
            f"{len(references)} permanent reference(s) at source frames {frame_labels}",
            flush=True,
        )
        session.colorize_segment(
            source_video,
            chunk,
            prepared_references,
            start_frame=start_frame,
            end_frame=end_frame,
            width=width,
            height=height,
            fps=fps,
            ffmpeg=ffmpeg,
            intermediate_profile=args.intermediate_profile,
        )
        write_signature(chunk, chunk_sig)
        chunks.append(chunk)

    stitch_colorized(ffmpeg, chunks, transitions, output, fps, safe_stem(source_video.name))
    write_signature(output, output_sig)
    print(f"Wrote CMNET2 colorized video: {output}", flush=True)
    return 0


def shot_methods(rows: list[dict[str, str]], base_method: str) -> dict[int, str]:
    """Shot index -> its own colour method, for shots that don't follow the project's method."""
    methods: dict[int, str] = {}
    for index, row in enumerate(rows):
        method = str(row.get(COLOUR_METHOD_FIELD, "") or "").strip().lower()
        if not method or method == base_method:
            continue
        if method not in SHOT_METHODS:
            raise RuntimeError(f"Shot {index + 1} has an unknown colour method {method!r}: use one of {', '.join(SHOT_METHODS)}, or leave it empty.")
        methods[index] = method
    return methods


def shot_methods_signature(args: argparse.Namespace, methods: dict[int, str]) -> dict[str, Any]:
    """Each overridden shot's method and that method's settings, so changing either redoes the project's colour output."""
    return {str(index): method_settings_signature(argparse.Namespace(**{**vars(args), "method": method})) for index, method in methods.items()}


def shot_clip_row(row: dict[str, str], start: int, frames: int, fps: float) -> dict[str, str]:
    """The shot's manifest row for a clip that begins at the shot's first frame: reference frames move with it."""
    def shift(value: str | None) -> str:
        frame = optional_int(value)
        return "" if frame is None else str(max(0, min(frames - 1, frame - start)))

    local = dict(row)
    local.update({
        "start_frame": "0",
        "end_frame": str(frames),
        "start": "0",
        "end": f"{frames / fps:.6f}",
        "selected_frame": shift(row.get("selected_frame")),
        "fade_to_next": "false",
        "crossfade_seconds": "",
        COLOUR_METHOD_FIELD: "",
    })
    extras = additional_references(row)
    if extras:
        for item in extras:
            item["selected_frame"] = shift(item.get("selected_frame"))
        local[EXTRA_REFERENCES_FIELD] = encode_additional_references(extras)
    return local


def write_text_if_changed(path: Path, text: str) -> None:
    # Signatures fingerprint files with their mtime: rewriting the same text would redo the shot.
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def encode_video(ffmpeg: str, source: Path, output: Path, input_args: list[str], vf: str, fps: float, frames: int, what: str) -> None:
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    cmd = [
        ffmpeg, "-y", *input_args, "-i", str(source), "-vf", vf, "-an", "-r", f"{fps:.8f}", "-fps_mode", "cfr",
        *working_codec_args(), *working_container_args(partial), str(partial),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    require_frames(ffmpeg, partial, frames, what)
    replace_with_retry(partial, output)


def shot_method_segments(
    args: argparse.Namespace,
    rows: list[dict[str, str]],
    plan: list[dict[str, int]],
    methods: dict[int, str],
    source_video: Path,
    ffmpeg: str,
    width: int,
    height: int,
    fps: float,
) -> dict[int, Path]:
    """Colourise each overridden shot on its own with its own method; returns shot index -> a segment
    matching the project's segments (same frames, size and rate), to stitch in place of that shot's."""
    if not methods:
        return {}
    cache_dir = ROOT / ".cache" / "colorized_chunks" / "shot_methods" / safe_stem(source_video.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_sig = file_fingerprint(source_video)
    segments: dict[int, Path] = {}
    for index, method in methods.items():
        start, end = plan[index]["start"], plan[index]["end"]
        frames = max(1, end - start)
        stem = f"shot_{index:04d}_{start:06d}_{end:06d}"
        # The shot's own frames, as a clip of the project's source (each method prepares its own input from it).
        clip = cache_dir / f"{stem}_source.mkv"
        clip_sig = {"kind": "shot clip", "source": source_sig, "frames": [start, end], "fps": fps, "profile": CURRENT_INTERMEDIATE_PROFILE}
        if args.force or not resumable_output(clip, clip_sig):
            encode_video(ffmpeg, source_video, clip, ["-ss", f"{max(0.0, (start - 0.5) / fps):.6f}"],
                         f"trim=end_frame={frames},setpts=N/({fps:.8f}*TB),setsar=1", fps, frames, f"Shot {index + 1}'s clip")
            write_signature(clip, clip_sig)
        row = shot_clip_row(rows[index], start, frames, fps)
        buffer = io.StringIO(newline="")
        buffer.write(f"# source_video={root_relative(clip)}\n")
        writer = csv.DictWriter(buffer, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
        manifest = cache_dir / f"{stem}_{method}.csv"
        write_text_if_changed(manifest, buffer.getvalue())
        child = argparse.Namespace(**vars(args))
        child.method, child.manifest, child.source_video = method, str(manifest), str(clip)
        child.output, child.limit, child.dry_run = str(cache_dir / f"{stem}_{method}.mkv"), None, False
        print(f"Shot {index + 1} (frames {start}-{end}) uses its own colour method: {method} (the project uses {args.method})", flush=True)
        run(child)
        # Same size, rate and frame count as the project's own segments, so the stitch and its crossfades treat it as one of them.
        segment = cache_dir / f"{stem}_{method}_{width}x{height}.mkv"
        segment_sig = {"kind": "shot method segment", "colorized": file_fingerprint(Path(child.output)), "size": [width, height], "fps": fps, "frames": frames, "profile": CURRENT_INTERMEDIATE_PROFILE}
        if args.force or not resumable_output(segment, segment_sig, width=width, height=height):
            encode_video(ffmpeg, Path(child.output), segment, [],
                         f"setpts=N/({fps:.8f}*TB),fps={fps:.8f},scale={width}:{height}:flags=lanczos,tpad=stop_mode=clone:stop=3,"
                         f"trim=end_frame={frames},setpts=N/({fps:.8f}*TB),setsar=1", fps, frames, f"Shot {index + 1}'s {method} segment")
            write_signature(segment, segment_sig)
        segments[index] = segment
    return segments


def build_parser() -> argparse.ArgumentParser:
    config = load_local_config()
    parser = argparse.ArgumentParser(description="Colorize outpainted video shots with reference-guided ComfyUI colorization.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-video", help="Override the # source_video from the manifest.")
    parser.add_argument("--output")
    parser.add_argument("--method", choices=["deepexemplar", "colormnet", "cmnet2", "openai", "ltx", "both", *H3_COLOR_MODELS], default="deepexemplar")
    parser.add_argument("--h3-license-confirmed", action="store_true", help="Confirm you are licensed to use MiniMax H3.")
    parser.add_argument("--comfy-url", default=config.get("comfy_url", "http://127.0.0.1:8188"))
    parser.add_argument("--comfy-dir", default=config.get("comfy_dir", str(ROOT / "tools" / "comfyui")))
    parser.add_argument("--comfy-output-root", default="")
    parser.add_argument("--processing-height", default="source", help="Downscale input video before ComfyUI processing. Use source/original or a target height such as 1080.")
    parser.add_argument("--frame-propagate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-half-resolution", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-torch-compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-sage-attention", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--colormnet-memory-mode", choices=["balanced", "low_memory", "high_quality"], default="balanced")
    parser.add_argument("--colormnet-feature-encoder", choices=["resnet50", "vgg19", "dinov2_vits", "dinov2_vitb", "dinov2_vitl", "clip_vitb"], default="resnet50")
    parser.add_argument("--colormnet-text-guidance", default="")
    parser.add_argument("--colormnet-text-guidance-weight", type=float, default=0.3)
    parser.add_argument("--cmnet2-dir", default=str(ROOT / "vendor" / "cmnet2"))
    parser.add_argument("--cmnet2-model", default="")
    parser.add_argument("--cmnet2-top-k", type=int, default=30)
    parser.add_argument("--cmnet2-mem-every", type=int, default=5)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--openai-model", default=openai_images.DEFAULT_MODEL)
    parser.add_argument("--openai-previous-frames", type=int, default=3)
    parser.add_argument(
        "--openai-prompt",
        default=(
            "Enhance and colourise the first image while preserving its exact composition, camera framing, "
            "geometry, identities, faces, hands, poses, objects, fine texture, film grain and luminance. "
            "Use its existing colour as evidence rather than removing it. Make the colour vivid, natural, "
            "period-appropriate and consistent with the supplied shot references. Do not add, remove, move, "
            "redesign or sharpen objects. Output one edited version of the first image only."
        ),
    )
    parser.add_argument("--openai-size", default="auto")
    parser.add_argument("--openai-quality", default="auto")
    parser.add_argument("--openai-timeout", type=float, default=900.0)
    parser.add_argument("--openai-max-retries", type=int, default=5)
    ltx_colorize.add_arguments(parser)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--intermediate-profile", choices=["low", "medium", "high", "lossless"], default="high")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    global CURRENT_INTERMEDIATE_PROFILE
    args = build_parser().parse_args()
    CURRENT_INTERMEDIATE_PROFILE = args.intermediate_profile
    if args.method == "both":
        for method in ("deepexemplar", "colormnet"):
            child = argparse.Namespace(**vars(args))
            child.method = method
            child.output = ""
            run(child)
        return 0
    return run(args)


def run(args: argparse.Namespace) -> int:
    global CURRENT_INTERMEDIATE_PROFILE
    CURRENT_INTERMEDIATE_PROFILE = getattr(args, "intermediate_profile", "high")
    manifest = resolve_path(args.manifest)
    source_from_manifest, rows = read_manifest(manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError(f"No enabled rows in manifest: {manifest}")
    source_video = resolve_path(args.source_video or source_from_manifest or "")
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found for colourisation: {source_video}")
    output = resolve_path(args.output) if args.output else default_output(manifest, source_from_manifest, args.method)
    source_info = video_info(source_video)
    source_width, source_height = int(source_info["width"]), int(source_info["height"])
    is_h3 = args.method in H3_COLOR_MODELS
    if args.method == "ltx":
        target_width, target_height = ltx_colorize.ltx_dimensions(source_width, source_height, args.ltx_height)
    else:
        target_width, target_height = processing_dimensions(source_width, source_height, args.processing_height)
        if is_h3:
            import minimax_h3_colorize

            target_width, target_height = minimax_h3_colorize.dimensions(target_width, target_height)
            if not args.dry_run and not args.h3_license_confirmed:
                raise RuntimeError(H3_LICENSE_REQUIRED)
    methods = shot_methods(rows, args.method)
    if methods and args.method == "openai":
        raise RuntimeError("Choose a shot-based project colour method to apply individual shot overrides. "
                           "OpenAI Cloud processes the project frame by frame.")
    sig = signature(args, manifest, source_video, rows, override_indices=methods)
    if methods:
        sig["shot_methods"] = shot_methods_signature(args, methods)
    sig.update(joined_signature(args.intermediate_profile))
    if not args.force and resumable_output(output, sig, width=target_width, height=target_height):
        print(f"Reuse colorized video: {output}", flush=True)
        return 0
    if args.dry_run and methods:
        print("Shots with their own colour method: " + ", ".join(f"shot {index + 1} {method}" for index, method in methods.items()), flush=True)
    if args.dry_run:
        if args.method == "openai":
            counts = [len(row_references(row)) for row in rows]
            print(
                f"Would send {int(source_info['frames'])} frame edit request(s) to {args.openai_model}: "
                f"{source_video} -> {output}; references per shot: {counts}; "
                f"up to {max(0, int(args.openai_previous_frames))} preceding frame(s).",
                flush=True,
            )
        elif args.method == "ltx":
            plan, _transitions = shot_plan(rows, int(source_info["frames"]), float(source_info["fps"]))
            chunk_frames = ltx_colorize.chunk_frames_for(args.ltx_chunk_seconds, float(source_info["fps"]))
            chunks = sum(len(ltx_colorize.shot_chunks(item["start"], item["end"], chunk_frames, args.ltx_overlap_frames)) for item in plan)
            print(
                f"Would colorize {len(rows)} shot(s) in {chunks} LTX chunk(s) at {target_width}x{target_height}: "
                f"{source_video} -> {output}",
                flush=True,
            )
        elif args.method == "cmnet2":
            counts = [len(row_references(row)) for row in rows]
            print(
                f"Would colorize {len(rows)} shot segment(s) with CMNET2: {source_video} -> {output}; "
                f"permanent references per shot: {counts}.",
                flush=True,
            )
        else:
            print(f"Would colorize {len(rows)} shot segment(s): {source_video} -> {output}", flush=True)
        return 0

    ffmpeg = find_ffmpeg(args.ffmpeg)
    if args.method == "openai":
        return run_openai_colorization(
            args,
            manifest,
            source_video,
            rows,
            output,
            sig,
            ffmpeg,
            target_width,
            target_height,
            float(source_info["fps"]),
            int(source_info["frames"]),
        )

    processing_video = prepare_processing_video(ffmpeg, source_video, target_width, target_height, source_width, source_height)
    info = video_info(processing_video)
    width, height, fps, total_frames = int(info["width"]), int(info["height"]), float(info["fps"]), int(info["frames"])
    plan, transitions = shot_plan(rows, total_frames, fps)
    shot_segments = shot_method_segments(args, rows, plan, methods, source_video, ffmpeg, width, height, fps)
    if args.method == "ltx":
        segments = ltx_colorize.run_ltx_colorization(args, processing_video, rows, plan, row_references, ffmpeg, width, height, fps, shot_segments)
        stitch_colorized(ffmpeg, segments, transitions, output, fps, safe_stem(source_video.name))
        write_signature(output, sig)
        print(f"Wrote LTX Colorizer video: {output}", flush=True)
        return 0
    if is_h3:
        references = [
            [] if index in shot_segments else row_references(row, colour_only=True)
            for index, row in enumerate(rows)
        ]
        segments = minimax_h3_colorize.run_colorization(
            args, processing_video, plan, references, ffmpeg, width, height, fps, shot_segments,
        )
        stitch_colorized(ffmpeg, segments, transitions, output, fps, safe_stem(source_video.name))
        write_signature(output, sig)
        print(f"Wrote MiniMax H3 colorized video: {output}", flush=True)
        return 0
    if args.method == "cmnet2":
        return run_cmnet2_colorization(
            args,
            processing_video,
            rows,
            output,
            sig,
            ffmpeg,
            width,
            height,
            fps,
            total_frames,
            shot_segments,
        )

    comfy_dir = resolve_path(args.comfy_dir)
    comfy_output_root = resolve_path(args.comfy_output_root) if args.comfy_output_root else comfy_dir / "output"
    video_name = copy_to_comfy_input(processing_video, comfy_dir, "arp_colorize")
    wait_for_comfy(args.comfy_url, timeout_seconds=180, poll_seconds=args.poll_seconds)
    required_nodes = {
        "VHS_LoadVideo": "ComfyUI-VideoHelperSuite",
        "VHS_VideoCombine": "ComfyUI-VideoHelperSuite",
    }
    if args.method == "colormnet":
        required_nodes["ColorMNetVideo"] = "ComfyUI-Reference-Based-Video-Colorization"
    else:
        required_nodes["DeepExColorVideoNode"] = "ComfyUI-Reference-Based-Video-Colorization"
    ensure_node_types(args.comfy_url, required_nodes, f"{args.method} colourisation")

    chunks: list[Path] = []
    cache_dir = ROOT / ".cache" / "colorized_chunks" / method_suffix(args.method) / safe_stem(source_video.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        if index in shot_segments:
            chunks.append(shot_segments[index])
            continue
        item = plan[index]
        start_frame = item["start"]
        end_frame = item["end"]
        frame_count = max(1, end_frame - start_frame)
        references = row_references(row)
        active_references = references[:1]
        if len(references) > 1:
            display_method = "ColorMNet" if args.method == "colormnet" else "Deep Exemplar"
            print(
                f"{display_method} supports one reference per shot; using reference 1 of {len(references)} "
                f"for shot {index + 1}. Choose CMNET2 or OpenAI Cloud to use every reference.",
                flush=True,
            )
        source_reference_indices = [
            max(start_frame, min(end_frame - 1, int(reference["selected_frame"] or start_frame)))
            for reference in active_references
        ]
        ref_names = [copy_reference_to_comfy_input(item["path"], comfy_dir, width, height) for item in active_references]
        chunk = cache_dir / f"segment_{index:04d}_{start_frame:06d}_{end_frame:06d}.mkv"
        chunk_sig = segment_signature(args, source_video, row, active_references, start_frame, end_frame, item["base_start"], item["base_end"], width, height, fps)
        if not args.force and segment_resumable(chunk, chunk_sig, width, height, frame_count):
            print(f"Reuse colorized segment {index + 1}/{len(rows)}: {chunk}", flush=True)
            chunks.append(chunk)
            continue
        prefix = f"arp_colorize/{method_suffix(args.method)}_{safe_stem(source_video.name)}_segment_{index:04d}_{start_frame:06d}_{end_frame:06d}"
        keyframe_note = ", ".join(str(value) for value in source_reference_indices)
        print(f"Colorize segment {index + 1}/{len(rows)} with {args.method}: frames {start_frame}-{end_frame} using {len(active_references)} reference(s) at source frames {keyframe_note}", flush=True)
        prompt = build_prompt(video_name, ref_names, start_frame, frame_count, width, height, fps, args, prefix)
        prompt_id = queue_prompt(args.comfy_url, prompt)
        history = wait_for_prompt(args.comfy_url, prompt_id, args.poll_seconds)
        produced = newest_output(extract_output_files(history, comfy_output_root))
        normalize_clip(ffmpeg, produced, chunk, fps, frame_count)
        write_signature(chunk, chunk_sig)
        chunks.append(chunk)

    stitch_colorized(ffmpeg, chunks, transitions, output, fps, safe_stem(source_video.name))
    write_signature(output, sig)
    print(f"Wrote colorized video: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

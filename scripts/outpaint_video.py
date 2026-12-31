from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

from comfy_api import ensure_arp_ltx_compatible, extract_output_files, ensure_node_types, free_comfy_models, node_by_id, object_info, queue_prompt, set_widget, wait_for_comfy, wait_for_prompt, workflow_to_prompt
from common import (
    QWEN_IMAGE_EDIT_MODEL,
    ROOT,
    copy_to_comfy_input,
    file_fingerprint,
    find_ffmpeg,
    load_local_config,
    newest_output as newest_comfy_output,
    replace_unless_identical,
    replace_with_retry,
    resolve_path,
    root_relative,
    resumable_output,
    run_ffmpeg_with_progress,
    safe_stem,
    signature_path,
    split_sidecar_path,
    split_matches_source,
    write_signature,
    write_split_sidecar,
)
from dependency_manager import (
    DEFAULT_OUTPAINT_LORA,
    H3_DIFFUSION_GGUF,
    H3_LICENSE_REQUIRED,
    H3_PDD_ACC,
    H3_TEXT_ENCODER_GGUF,
    H3_VIDEO_VAE,
    LTX25_AUDIO_VAE,
    LTX25_GGUF_MODEL,
    LTX25_LATENT_UPSCALER,
    LTX25_TEXT_ENCODER,
    LTX25_VIDEO_VAE,
    OUMOUMAD_OUTPAINT_LORA,
    WAN_DISTILL_LORA,
    WAN_TEXT_ENCODER,
    WAN_VACE_GGUF_MODEL,
    WAN_VAE,
    HuggingFaceAccessError,
    ensure_h3_outpaint_models,
    ensure_ltx25_outpaint_models,
    ensure_outpaint_models,
    ensure_wan_vace_outpaint_models,
)
from prepare_outpaint_input import default_output as default_prepared_output
from prepare_outpaint_input import even, parse_aspect, probe_video
from stream_copy import common_pix_fmt, copy_head, copy_join, count_video_packets, is_rgb, stream_format
from intermediate_video import audio_codec_args as intermediate_audio_codec_args, canonical_profile, codec_args as intermediate_codec_args, comfy_video_combine_inputs, container_args, existing_comfy_render, joined_signature
from outpaint_geometry import source_placement
from ltx_outpaint_workflow_adapter import (
    ADAPTER_ID as LTX_WORKFLOW_ADAPTER,
    is_official_outpaint_template,
    validate_official_outpaint_workflow,
)
from qwen_seed_guides import DEFAULT_SEED_PROMPT, detect_shot_start_frames, seed_guides
import artifact_ids as aid
import chunk_plan
from chunk_plan import ltx_valid_frame_count, valid_final_chunk_start
import frame_masks
import minimax_h3_outpaint as h3
import wan_vace_outpaint as wan


def _crop_black(args: Any | None) -> tuple[list[int], bool]:
    if args is None:
        return [0, 0, 0, 0], False
    crop = [int(getattr(args, key, 0) or 0) for key in ("crop_left", "crop_right", "crop_top", "crop_bottom")]
    return crop, bool(getattr(args, "outpaint_all_black_regions", False))


DEFAULT_WORKFLOW = ROOT / "workflows" / "outpaint_ltx" / "outpaint_LTX-IC.json"
LTX25_WORKFLOW = ROOT / "workflows" / "outpaint_ltx" / "outpaint_LTX-2.5.json"
DEFAULT_COMFY_DIR = ROOT / "tools" / "comfyui"
DEFAULT_OUTPAINT_PROMPT = "outpaint"
MONOCHROME_PROMPT_SUFFIX = "neutral black-and-white monochrome archival film, grayscale only"
MONOCHROME_NEGATIVE_SUFFIX = "green tint, magenta tint, colour cast, colored image, colorized image"
OUTPAINT_ACCESS_URL = "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting"
RECOMMENDED_OVERLAP_FRAMES = 8
MODEL_SIZE_MULTIPLE = 32
LTX_SPATIAL_MASK_CELL = 32
LTX_TEMPORAL_COMPRESSION = 8      # the VAE packs frame 0 alone, then 8 frames per latent
# How frame patches reach LTX; renders made with an earlier mode must not be reused.
FRAME_MASK_MODE = "latent_group_union"
# Share of a patch hole left as flat sentinel black before it counts as unfilled.
UNFILLED_PATCH_FRACTION = 0.3

# ARP-owned ComfyUI link IDs.  The imported LTX templates never allocate above 15000,
# so every edge ARP injects lives above 19000.  patch_link() rewrites whichever edge
# already carries an ID, so two features that reuse one ID silently steal each other's
# wiring: keep these ranges disjoint and allocate from them, never ad hoc.
MASK_LINK_BASE = 19100            # 19100-19109  black-region / broadcast mask chain
DILATION_LINK_BASE = 19110        # 19110-19119  generation-mask dilation chain
GUIDE_IMAGE_LINK = 19120          # full-canvas guide frame into the i2v conditioner
CUSTOM_MASK_LINK_BASE = 19130     # 19130-19139  additive user-painted outpaint mask
EXTRA_GUIDE_LINK_BASE = 19500     # 19500 + 10*i, one block per extra guide frame
OUTPAINT_COMMON_NODES = {
    "ARPLTXVideoOnlyICLoRALoader": "ComfyUI-ARP",
    "ARPLTXEphemeralTextEncode": "ComfyUI-ARP",
    "LTXVImgToVideoConditionOnly": "ComfyUI-LTXVideo",
    "LTXVPreprocess": "ComfyUI-LTXVideo",
    "LoadVideo": "ComfyUI core",
    "SaveVideo": "ComfyUI core",
}
OFFICIAL_OUTPAINT_REQUIRED_NODES = {
    "LTXAddVideoICLoRAGuideAdvanced": "ComfyUI-LTXVideo",
    "LTXVInpaintPreprocess": "ComfyUI-LTXVideo",
    "LTXVDilateVideoMask": "ComfyUI-LTXVideo",
    "LTXVLaplacianPyramidBlend": "ComfyUI-LTXVideo",
    "ImageToMask": "ComfyUI core",
    "ThresholdMask": "ComfyUI core",
    "InvertMask": "ComfyUI core",
}
LEGACY_OUTPAINT_REQUIRED_NODES = {
    "LTXAddVideoICLoRAGuide": "ComfyUI-LTXVideo",
    "EmptyImage": "ComfyUI core",
    "ImageCompositeMasked": "ComfyUI core",
    "ImageToMask": "ComfyUI core",
}
LTX25_OUTPAINT_REQUIRED_NODES = {
    "CLIPLoaderGGUF": "ComfyUI-GGUF",
    "UnetLoaderGGUF": "ComfyUI-GGUF",
    "LTXAddVideoICLoRAGuideAdvanced": "ComfyUI-LTXVideo",
    "LTXVInpaintPreprocess": "ComfyUI-LTXVideo",
    "LTXVLaplacianPyramidBlend": "ComfyUI-LTXVideo",
    "LoadVideo": "ComfyUI core",
    "SaveVideo": "ComfyUI core",
}


# Oumoumad treats pure black as "outpaint here", so source frames are lifted off black
# before generation and restored afterwards.
LEGACY_BLACK_LIFT = 0.018
LEGACY_GAMMA = 1.06


def uses_wan_vace(args: Any | None) -> bool:
    return getattr(args, "outpaint_backend", "ltx") == "wan-vace"


def uses_h3(args: Any | None) -> bool:
    return getattr(args, "outpaint_backend", "ltx") == "h3"


def uses_masked_pass(args: Any | None) -> bool:
    """Wan VACE and MiniMax H3 both take a source video plus a regenerate mask, so they share
    ARP's masked-pass chunk renderer: masks, previous-chunk context, guides and shot cuts."""
    return uses_wan_vace(args) or uses_h3(args)


def uses_ltx_ic_lora(args: Any | None) -> bool:
    """LTX outpainting through the IC-LoRA reference graph (not Wan, H3 or Clean Up)."""
    return args is not None and not uses_wan_vace(args) and not uses_h3(args) and not hasattr(args, "cleanup_lora")


def reference_downscale_factor(args: Any | None) -> int:
    """2 when the IC reference video is encoded at half resolution, else 1."""
    return 2 if uses_ltx_ic_lora(args) and getattr(args, "reference_half_res", False) else 1


def uses_frozen_reference(args: Any | None) -> bool:
    return uses_ltx_ic_lora(args) and bool(getattr(args, "frozen_reference", False))


def uses_legacy_black_outpaint(outpaint_lora: str) -> bool:
    return Path(str(outpaint_lora).replace("\\", "/")).name == OUMOUMAD_OUTPAINT_LORA


def legacy_tone_lift_table() -> list[int]:
    return [
        round(255 * (LEGACY_BLACK_LIFT + (1 - LEGACY_BLACK_LIFT) * (value / 255) ** (1 / LEGACY_GAMMA)))
        for value in range(256)
    ]


def configure_ltx25_model_args(args: Any) -> None:
    """Use LTX 2.5 weights without changing ARP's full-resolution graph topology."""
    if getattr(args, "ltx_version", "2.3") != "2.5":
        return
    args.gguf_model = LTX25_GGUF_MODEL
    args.video_vae = LTX25_VIDEO_VAE
    args.text_encoder = LTX25_TEXT_ENCODER


def outpaint_access_error_message(exc: HuggingFaceAccessError) -> str:
    access_url = exc.model_url or OUTPAINT_ACCESS_URL
    try:
        opened = bool(webbrowser.open(access_url))
    except Exception:
        opened = False
    if opened:
        return f"{exc} ARP opened the required model repository in your browser."
    return str(exc)


def aspect_slug(value: str) -> str:
    return value.replace(":", "x").replace(".", "_")


def target_size(source: Path, aspect: str, target_height: int | None) -> tuple[int, int]:
    # Delivery resolution from the (already-resolved) target height. Centralised in artifact_ids
    # so the GUI's outpaint_size_for_source and this stay identical.
    height = int(target_height or 720)
    return aid.delivery_size(height, aspect, str(height))


def model_safe(value: int, multiple: int = MODEL_SIZE_MULTIPLE) -> int:
    return aid.model_safe(value, multiple)


def model_safe_size(source: Path, aspect: str, target_height: int | None) -> tuple[int, int]:
    height = int(target_height or 720)
    return aid.work_size(height, aspect, str(height))


def crop_slug(args: Any) -> str:
    values = [int(getattr(args, key, 0)) for key in ("crop_left", "crop_right", "crop_top", "crop_bottom")]
    crop = "" if not any(values) else f"_crop{values[0]}-{values[1]}-{values[2]}-{values[3]}"
    mode = "_allblack" if getattr(args, "outpaint_all_black_regions", False) else ""
    return crop + mode


def outpaint_artifact_tag(args: Any | None, base: str) -> str:
    if uses_wan_vace(args):
        return f"{base}wan"
    if uses_h3(args):
        return f"{base}h3"
    return f"{base}25" if getattr(args, "ltx_version", "2.3") == "2.5" else base


def default_output(source: Path, aspect: str, target_height: int | None, args: Any | None = None) -> Path:
    width, height = model_safe_size(source, aspect, target_height)
    crop, black = _crop_black(args)
    return ROOT / "intermediate" / "outpainted" / aid.outpaint_name(source.name, aspect, width, height, crop, black, outpaint_artifact_tag(args, "outpaint"), "mkv")


def default_raw_output(source: Path, aspect: str, target_height: int | None, args: Any | None = None) -> Path:
    width, height = model_safe_size(source, aspect, target_height)
    crop, black = _crop_black(args)
    return ROOT / "intermediate" / "outpainted" / aid.outpaint_name(source.name, aspect, width, height, crop, black, outpaint_artifact_tag(args, "rawcomfy"), "mkv")


def render_size(args: Any | None, work_w: int, work_h: int) -> tuple[int, int]:
    """Canvas the chosen model renders on. Artifact names keep the working size, so the chunk
    plan, guides and output names stay shared across models; H3 renders smaller."""
    return aid.h3_render_size(work_w, work_h) if uses_h3(args) else (work_w, work_h)


def prepared_for(source: Path, aspect: str, target_height: int | None, args: Any | None = None) -> Path:
    # Prepare at model-safe dimensions so the canvas fed to LTX exactly matches the latent node
    # dimensions.  LTXVPreprocess crops (not scales) to fit the latent, so any mismatch would
    # silently remove rows/columns of pixels.  Recomposition later upscales from model-safe
    # dimensions (e.g. 704) to delivery resolution (e.g. 720) when producing the final master.
    work_w, work_h = model_safe_size(source, aspect, target_height)
    crop, black = _crop_black(args)
    # A smaller H3 canvas gets its own file: the working-size one also feeds the GUI's guide editor.
    tag = outpaint_artifact_tag(args, "prepared") if render_size(args, work_w, work_h) != (work_w, work_h) else "prepared"
    return ROOT / "intermediate" / "outpaint_prepared" / aid.outpaint_name(source.name, aspect, work_w, work_h, crop, black, tag, "mkv")


def run_command(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def prepare_ltx25_frame_rate(ffmpeg: str, prepared: Path, mode: str, force: bool = False, intermediate_profile: str = "high") -> Path:
    """Prepare archival input at LTX 2.5's cadence with a valid silent audio stream."""

    info = probe_video(prepared)
    source_fps = float(info.get("fps") or 24.0)
    source_frames = int(info.get("frames") or 0)
    has_audio = video_has_audio(ffmpeg, prepared)
    output_fps = source_fps if mode == "source" else 24.0
    if not source_frames:
        expected_frames = 0
    elif mode in {"source", "24-fast"}:
        # Keep every source frame here. Each individual LTX chunk is padded to 8n+1
        # later, where the synthetic tail can be removed again during stitching.
        expected_frames = source_frames
    else:
        # Cadence conversion preserves the complete source duration. It deliberately
        # does not round down to an LTX temporal length; chunk preparation owns that.
        expected_frames = max(1, int(round((source_frames / source_fps) * output_fps)))
    if (mode == "source" or abs(source_fps - 24.0) < 0.01) and has_audio and source_frames == expected_frames:
        print(f"LTX 2.5 generation cadence: source {source_fps:g} fps", flush=True)
        return prepared
    fps_tag = f"{output_fps:g}".replace(".", "p") + ("_fast" if mode == "24-fast" else "")
    output = prepared.with_name(f"{prepared.stem}_ltx25_{fps_tag}fps.mkv")
    signature = {
        "version": 5,
        "tool": "outpaint_video.py/ltx25_fps",
        "source": root_relative(prepared),
        "source_fingerprint": file_fingerprint(prepared),
        "source_fps": source_fps,
        "generation_fps": output_fps,
        "generation_frames": expected_frames,
        "filter": (
            "retime-existing-frames"
            if mode == "24-fast"
            else "minterpolate-aobmc-bidir-vsbmc"
            if abs(output_fps - source_fps) >= 0.01
            else "copy-cadence"
        ),
        "audio": "preserve-or-silent-stereo-48khz",
        "intermediate_profile": intermediate_profile,
    }
    if not force and resumable_output(output, signature):
        print(f"Reuse LTX 2.5 {output_fps:g} fps prepared input: {output}", flush=True)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial.mkv")
    if mode == "24-fast":
        duration = expected_frames / output_fps if output_fps else 0.0
        print(
            f"LTX 2.5 fast cadence: using all {expected_frames} untouched source frames at 24 fps "
            f"({duration:.3f}s); no interpolation or duplicate frames.",
            flush=True,
        )
        video_args = ["-vf", f"trim=end_frame={expected_frames},setpts=N/(24*TB),fps=24"]
    elif abs(output_fps - source_fps) >= 0.01:
        print(
            f"LTX 2.5 is trained around 24 fps; motion-interpolating {source_fps:g} fps to 24 fps "
            "without changing duration.",
            flush=True,
        )
        video_args = ["-vf", "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,tpad=stop_mode=clone:stop_duration=1"]
    else:
        print(f"Preparing LTX 2.5 input at source cadence {source_fps:g} fps.", flush=True)
        video_args = ["-vf", "tpad=stop_mode=clone:stop_duration=1"]
    audio_args = ["-map", "0:v:0"]
    inputs = ["-i", str(prepared)]
    if has_audio:
        audio_args += ["-map", "0:a:0?", *intermediate_audio_codec_args(intermediate_profile, bitrate="128k")]
        if mode == "24-fast":
            speed = output_fps / source_fps
            audio_args += ["-filter:a", f"atempo={speed:.8f},atrim=duration={expected_frames / output_fps:.8f}"]
    else:
        # The official two-stage graph encodes audio even for archival silent film.
        # Supplying silence keeps that graph valid without fabricating audible content.
        inputs += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        audio_args += ["-map", "1:a:0", *intermediate_audio_codec_args(intermediate_profile, bitrate="128k"), "-shortest"]
    subprocess.run([
        ffmpeg, "-y", *inputs, *audio_args, *video_args,
        *(["-frames:v", str(expected_frames)] if expected_frames else []),
        "-r", f"{output_fps:.8f}", "-fps_mode", "cfr", *intermediate_codec_args(intermediate_profile),
        *container_args(str(partial), intermediate_profile), str(partial),
    ], check=True)
    replace_with_retry(partial, output, "LTX 2.5 frame-rate preparation")
    write_signature(output, signature)
    converted = probe_video(output)
    print(
        f"Wrote LTX 2.5 {output_fps:g} fps input: {output} "
        f"({int(converted.get('frames') or 0)} frames; every LTX chunk will be padded independently)",
        flush=True,
    )
    return output


def video_has_audio(ffmpeg: str, source: Path) -> bool:
    ffmpeg_path = Path(ffmpeg)
    ffprobe = str(ffmpeg_path.with_name("ffprobe.exe")) if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "json", str(source)],
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(json.loads(result.stdout or "{}").get("streams"))
    except Exception:
        return False


def video_is_monochrome(source: Path, sample_count: int = 8, threshold: float = 2.5) -> bool:
    """Return True when representative frames have effectively no RGB chroma."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        return False
    frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    indices = sorted({round(index * (frame_count - 1) / max(1, sample_count - 1)) for index in range(sample_count)})
    scores: list[float] = []
    try:
        for frame_index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            blue, green, red = cv2.split(frame)
            score = (
                cv2.mean(cv2.absdiff(red, green))[0]
                + cv2.mean(cv2.absdiff(red, blue))[0]
                + cv2.mean(cv2.absdiff(green, blue))[0]
            ) / 3.0
            scores.append(float(score))
    finally:
        cap.release()
    return bool(scores) and sum(scores) / len(scores) < threshold


def copy_reference_frame_to_comfy_input(source: Path, comfy_dir: Path) -> str:
    import cv2

    target_dir = comfy_dir / "input" / "arp_outpaint"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{source.stem}_reference.png"
    if not target.exists() or source.stat().st_mtime_ns > target.stat().st_mtime_ns:
        cap = cv2.VideoCapture(str(source))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not extract reference frame from: {source}")
        cv2.imwrite(str(target), frame)
    return f"arp_outpaint/{target.name}"


def _inpaint_black_corners(canvas_bgr: "np.ndarray", black_thresh: int = 4) -> "np.ndarray":
    """Fill any remaining near-black pixels in *canvas_bgr* using OpenCV inpainting.

    Uses a binary mask of pixels whose every channel is ≤ *black_thresh* (pure padding
    black), then applies cv2.INPAINT_TELEA which is fast and accurate for small regions.
    Returns the inpainted array (same shape/dtype as input).
    """
    import cv2
    import numpy as np

    mask = np.all(canvas_bgr <= black_thresh, axis=2).astype(np.uint8) * 255
    if not mask.any():
        return canvas_bgr
    inpainted = cv2.inpaint(canvas_bgr, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return inpainted


def copy_guide_image_to_comfy_input(
    guide: Path,
    comfy_dir: Path,
    canvas_width: int = 0,
    canvas_height: int = 0,
    tone_lift: bool = False,
) -> str:
    """Copy a guide image to ComfyUI's input folder, stretched to exactly the LTX canvas size.

    tone_lift applies the Oumoumad source lift so a display-tone guide matches the lifted
    prepared frames; guides taken from a raw chunk are already lifted and must not use it.

    Always stretches to (canvas_width × canvas_height) — no letterboxing, no cropping.
    This ensures the guide is pixel-aligned with the prepared canvas so LTXVImgToVideoConditionOnly
    receives a properly-sized image.

    A warning is printed when the aspect-ratio difference exceeds 10%, which typically
    indicates a mismatched source (e.g. a portrait image used as a landscape guide).
    The stretch still proceeds — the caller is responsible for supplying a sensible guide.
    """
    from PIL import Image as PILImage

    target_dir = comfy_dir / "input" / "arp_outpaint"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Content-keyed name: different guides can share a stem across chunk caches and projects
    # (e.g. guide_prev_raw_0000_000000_000480.png exists for every project with the same
    # chunking), so the digest is what stops a cached copy from feeding another guide's
    # frames to LTX.
    digest = file_fingerprint(guide)["sha256"][:12]
    lifted = "_lifted" if tone_lift else ""
    if canvas_width > 0 and canvas_height > 0:
        target = target_dir / f"guide_{guide.stem}_{digest}_{canvas_width}x{canvas_height}{lifted}.png"
    elif tone_lift:
        target = target_dir / f"guide_{guide.stem}_{digest}{lifted}.png"
    else:
        target = target_dir / f"guide_{guide.stem}_{digest}{guide.suffix.lower()}"

    try:
        if target.exists() and target.stat().st_size > 0:
            return f"arp_outpaint/{target.name}"
    except OSError:
        pass

    if tone_lift:
        with PILImage.open(guide) as img:
            image = img.convert("RGB")
        if canvas_width > 0 and canvas_height > 0 and image.size != (canvas_width, canvas_height):
            image = image.resize((canvas_width, canvas_height), getattr(PILImage, "Resampling", PILImage).LANCZOS)
        image.point(legacy_tone_lift_table() * 3).save(target, format="PNG")
    elif canvas_width > 0 and canvas_height > 0:
        with PILImage.open(guide) as img:
            img_w, img_h = img.size
            if img_w == canvas_width and img_h == canvas_height:
                shutil.copy2(guide, target)
            else:
                resampling = getattr(PILImage, "Resampling", PILImage).LANCZOS
                img_ar = img_w / img_h
                canvas_ar = canvas_width / canvas_height
                ar_diff = abs(img_ar - canvas_ar) / canvas_ar
                if ar_diff > 0.10:
                    print(
                        f"Warning: guide AR {img_ar:.3f} ({img_w}x{img_h}) differs from canvas AR "
                        f"{canvas_ar:.3f} ({canvas_width}x{canvas_height}) by {ar_diff * 100:.1f}%. "
                        f"Stretching anyway — check that the correct guide image is being used.",
                        flush=True,
                    )
                else:
                    print(
                        f"Guide stretched {img_w}x{img_h} -> {canvas_width}x{canvas_height}",
                        flush=True,
                    )
                resized = img.convert("RGB").resize((canvas_width, canvas_height), resampling)
                resized.save(target, format="PNG")
    else:
        shutil.copy2(guide, target)

    return f"arp_outpaint/{target.name}"


def extract_last_frame_as_guide(previous_raw: Path, chunk_dir: Path) -> Path:
    """Extract the last frame of a finished raw chunk as a PNG for i2v guide conditioning.

    Raw chunks are at model-safe dimensions (e.g. 1280×704), which matches the canvas
    used for the next chunk.  No resize is performed; copy_guide_image_to_comfy_input
    handles any final stretching to canvas size.
    """
    import cv2

    target = chunk_dir / f"guide_prev_{safe_stem(previous_raw.name)}.png"
    if target.exists() and target.stat().st_mtime_ns >= previous_raw.stat().st_mtime_ns:
        return target
    cap = cv2.VideoCapture(str(previous_raw))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not extract last frame from previous chunk: {previous_raw}")
    target.parent.mkdir(parents=True, exist_ok=True)

    # Keep the existing PNG byte-for-byte when the newly decoded handoff frame has the
    # same pixels.  Chunk resume signatures fingerprint this file, so preserving it is
    # what lets an unchanged boundary stop invalidation after an earlier chunk is rerun.
    # Comparing decoded pixels (rather than freshly encoded PNG bytes) also makes this
    # independent of encoder/compression differences.
    if target.exists():
        existing = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
        if (
            existing is not None
            and existing.shape == frame.shape
            and existing.dtype == frame.dtype
            and bool((existing == frame).all())
        ):
            return target

    if not cv2.imwrite(str(target), frame):
        raise RuntimeError(f"Could not write previous-chunk guide frame: {target}")
    return target


def extract_handoff_frame_as_guide(previous_raw: Path, chunk_dir: Path, frame_index: int) -> Path:
    """Extract the previous chunk's frame that shows the same source frame as this chunk's frame 0.

    Chunks overlap, so the previous chunk's LAST frame is several source frames after this
    chunk's first frame.  Used as the frame-0 start guide, that last frame gave LTX margins from
    one moment while the film band (the IC guide video) showed another, so frame 0 came out as a
    mix of two frames.  The overlap's first frame (index start - previous_start in the previous
    raw) is the frame that really lines up.  Frames are decoded in order up to the index so the
    pick is exact (container seeking can land a frame or two off).
    """
    import cv2

    target = chunk_dir / f"guide_handoff_{safe_stem(previous_raw.name)}_f{int(frame_index):05d}.png"
    if target.exists() and target.stat().st_mtime_ns >= previous_raw.stat().st_mtime_ns:
        return target
    cap = cv2.VideoCapture(str(previous_raw))
    frame = None
    ok = False
    for _ in range(int(frame_index) + 1):
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not extract frame {frame_index} from previous chunk: {previous_raw}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Same pixel-preserving rule as extract_last_frame_as_guide: the file is fingerprinted.
    if target.exists():
        existing = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
        if existing is not None and existing.shape == frame.shape and existing.dtype == frame.dtype and bool((existing == frame).all()):
            return target
    if not cv2.imwrite(str(target), frame):
        raise RuntimeError(f"Could not write previous-chunk hand-off guide frame: {target}")
    return target


def set_widget_if_node(workflow: dict[str, Any], node_id: str | None, widget: str | int, value: Any) -> None:
    if not node_id:
        return
    node = node_by_id(workflow, node_id)
    widgets = node.get("widgets_values")
    if isinstance(widgets, list) and isinstance(widget, str) and not widget.isdigit():
        named_indices = {
            "video": 0,
            "filename_prefix": 0,
            "image": 0,
        }
        widget = named_indices.get(widget, widget)
    set_widget(node, widget, value)


def add_or_replace_node(workflow: dict[str, Any], node: dict[str, Any]) -> None:
    nodes = workflow.setdefault("nodes", [])
    node_id = str(node["id"])
    for index, existing in enumerate(nodes):
        if str(existing.get("id")) == node_id:
            nodes[index] = node
            return
    nodes.append(node)


def patch_link(workflow: dict[str, Any], link_id: int, source_id: int, source_slot: int, target_id: int, target_slot: int, link_type: str) -> None:
    links = workflow.setdefault("links", [])
    for link in links:
        if int(link[0]) == link_id:
            link[1:6] = [source_id, source_slot, target_id, target_slot, link_type]
            return
    links.append([link_id, source_id, source_slot, target_id, target_slot, link_type])


def set_input_link(workflow: dict[str, Any], node_id: str, input_name: str, link_id: int) -> None:
    node = node_by_id(workflow, node_id)
    for item in node.get("inputs", []):
        if item.get("name") == input_name:
            item["link"] = link_id
            return
    node.setdefault("inputs", []).append({"name": input_name, "link": link_id})


def clear_input_link(workflow: dict[str, Any], node_id: str, input_name: str) -> None:
    node = node_by_id(workflow, node_id)
    for item in node.get("inputs", []):
        if item.get("name") == input_name:
            item["link"] = None
            return


def input_link(workflow: dict[str, Any], node_id: str, input_name: str) -> int | None:
    node = node_by_id(workflow, node_id)
    for item in node.get("inputs", []):
        if item.get("name") == input_name:
            link = item.get("link")
            return int(link) if link is not None else None
    return None


def ensure_widget_input(node: dict[str, Any], name: str, input_type: str = "COMBO") -> None:
    for item in node.setdefault("inputs", []):
        if item.get("name") == name:
            item.setdefault("widget", {"name": name})
            return
    node["inputs"].append({"name": name, "type": input_type, "widget": {"name": name}})


def bypass_optional_preview_nodes(workflow: dict[str, Any]) -> None:
    """Author workflows may include optional MTB color-correct nodes.

    They are behind Crystools switches, but Comfy validates every linked input in
    the API prompt. If MTB/Crystools are not installed, those unused linked
    branches still fail validation. Route downstream nodes through the plain
    image links so the LTX guide path still works on a minimal install.
    """
    try:
        plain_guide_link = input_link(workflow, "5087", "on_false")
        if plain_guide_link is not None:
            set_input_link(workflow, "5012", "image", plain_guide_link)
    except KeyError:
        pass

    try:
        plain_decode_link = input_link(workflow, "5089", "on_false")
        if plain_decode_link is not None:
            set_input_link(workflow, "5076", "images", plain_decode_link)
            set_input_link(workflow, "5067", "image1", plain_decode_link)
    except KeyError:
        pass

    # Dearchive's demo graph uses a Crystools latent switch to optionally let source audio drive
    # the video. Its default is the ordinary empty-audio latent, so route that branch directly
    # into the AV concat node and keep Clean Up runnable on ARP's minimal node installation.
    try:
        empty_audio_link = input_link(workflow, "5112", "on_false")
        if empty_audio_link is not None:
            links = {int(link[0]): link for link in workflow.get("links", [])}
            source_link = links.get(int(empty_audio_link))
            if source_link is not None:
                patch_link(workflow, 13649, int(source_link[1]), int(source_link[2]), 4528, 1, "LATENT")
                set_input_link(workflow, "4528", "audio_latent", 13649)
    except KeyError:
        pass


def bypass_optional_float_to_int(workflow: dict[str, Any], prepared_info: dict[str, Any]) -> None:
    """Inline Dearchive's FPS conversion from the optional ComfyMath pack.

    The author workflow converts ``VHS_VideoInfo.source_fps`` with ``CM_FloatToInt`` solely to
    satisfy ``LTXVEmptyLatentAudio.frame_rate``'s integer socket. ARP already probes the prepared
    clip, so keeping that frontend convenience node in the API prompt adds an unnecessary custom
    node dependency and makes otherwise complete installations fail prompt validation.
    """
    try:
        converter = node_by_id(workflow, "5024")
        audio_latent = node_by_id(workflow, "3980")
    except KeyError:
        return
    if converter.get("type") != "CM_FloatToInt" or audio_latent.get("type") != "LTXVEmptyLatentAudio":
        return

    fps = max(1, int(round(float(prepared_info.get("fps") or 24.0))))
    clear_input_link(workflow, "3980", "frame_rate")
    set_widget(audio_latent, "1", fps)


def bypass_optional_cleanup_audio(workflow: dict[str, Any]) -> None:
    """Keep Dearchive's temporary video-only chunks out of VHS audio extraction.

    Clean Up restores audio from the untouched source during final delivery. Its model chunks are
    intentionally written without audio, so evaluating the author workflow's VHS audio output is
    both redundant and an error on current VideoHelperSuite releases.
    """
    try:
        loader = node_by_id(workflow, "5060")
        save = node_by_id(workflow, "5076")
    except KeyError:
        return
    if loader.get("type") != "VHS_LoadVideo" or save.get("type") != "VHS_VideoCombine":
        return
    clear_input_link(workflow, "5076", "audio")


def bypass_demo_padding_node(workflow: dict[str, Any]) -> None:
    """Route around KJNodes' ImagePadKJ when ARP has already prepared the canvas."""
    try:
        source_link = input_link(workflow, "5086", "image")
        if source_link is not None:
            set_input_link(workflow, "5026", "input", source_link)
    except KeyError:
        pass


def bypass_conditioning_resize_nodes(workflow: dict[str, Any]) -> None:
    """Keep LTX conditioning on full-size model-safe images.

    ARP already copies guide images to the prepared canvas size. The workflow's
    demo resize branch halves the prepared source and rounds it back to a multiple of
    32, which can crop/zoom 864x480 or 1280x704 conditioning images. The i2v start
    guide should see the still guide image, while IC-LoRA must keep following the
    prepared video frames rather than the still guide.
    """
    try:
        patch_link(workflow, 13600, 2004, 0, 3336, 0, "IMAGE")
        set_input_link(workflow, "3336", "image", 13600)
    except KeyError:
        pass
    try:
        patch_link(workflow, 13589, 5060, 0, 5012, 4, "IMAGE")
        set_input_link(workflow, "5012", "image", 13589)
    except KeyError:
        pass


def finalize_source_shift(args, chunk_manifest: Path | None, raw_output: Path) -> tuple[int, int, list[list[int | None]]]:
    """Where finalize finds the source: one (x, y) shift for the whole clip, or, when the chunks
    have different offsets, no shift plus [last frame or None, x, y] moves for finalize to follow.

    Each offset takes over where the stitch hands over, at the end of the previous chunk.
    """
    spans = chunk_plan.read_offset_spans(chunk_manifest) if chunk_manifest else []
    if not spans:
        return int(args.offset_x), int(args.offset_y), []
    if len(spans) == 1:
        return spans[0]["x"], spans[0]["y"], []
    fps = float(probe_video(raw_output).get("fps") or 24.0)
    return 0, 0, [[None if span["end_seconds"] is None else round(span["end_seconds"] * fps), span["x"], span["y"]] for span in spans]


def prepared_source_rectangle(prepared: Path, width: int, height: int) -> tuple[int, int, int, int] | None:
    base_prepared = prepared
    offset_x = 0
    offset_y = 0
    split_sig = split_sidecar_path(prepared)
    if split_sig.exists():
        try:
            split_data = json.loads(split_sig.read_text(encoding="utf-8-sig"))
            base_prepared = resolve_path(split_data["source"])
            offset_x = int(split_data.get("offset_x", 0))
            offset_y = int(split_data.get("offset_y", 0))
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None
    if not (offset_x or offset_y):
        offset_match = re.search(r"_ox([+-]\d+)_oy([+-]\d+)$", prepared.stem)
        if offset_match:
            offset_x, offset_y = int(offset_match.group(1)), int(offset_match.group(2))

    # LTX 2.5 may insert a duration-preserving 16->24 fps intermediate before
    # chunking.  That file deliberately inherits the prepared canvas geometry;
    # follow its provenance back to the original prepare_outpaint_input signature.
    for _ in range(3):
        fps_sig_path = signature_path(base_prepared)
        if not fps_sig_path.exists():
            break
        try:
            fps_sig = json.loads(fps_sig_path.read_text(encoding="utf-8-sig"))
            if fps_sig.get("tool") != "outpaint_video.py/ltx25_fps":
                break
            base_prepared = resolve_path(fps_sig["source"])
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    sig_path = signature_path(base_prepared)
    if not sig_path.exists():
        return None
    try:
        sig = json.loads(sig_path.read_text(encoding="utf-8-sig"))
        if (
            sig.get("tool") != "prepare_outpaint_input.py"
            or sig.get("geometry") not in {"crop_then_fit_v1", "trim_extend_then_fit_v2"}
        ):
            return None
        target_width = int(sig["target_width"])
        target_height = int(sig["target_height"])
        if (target_width, target_height) != (width, height):
            return None
        crops = tuple(int(sig.get(key, 0)) for key in ("crop_left", "crop_right", "crop_top", "crop_bottom"))
        placement = source_placement(
            int(sig["source_width"]),
            int(sig["source_height"]),
            target_width,
            target_height,
            crops,
            int(sig.get("delivery_width") or target_width),
            int(sig.get("delivery_height") or target_height),
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None

    left = max(0, placement.x + offset_x)
    top = max(0, placement.y + offset_y)
    right = min(width, placement.x + offset_x + placement.width)
    bottom = min(height, placement.y + offset_y + placement.height)
    return (left, top, right, bottom) if left < right and top < bottom else None


def custom_mask_array(args, width: int, height: int):
    """Read the optional user-painted additive mask as a binary canvas, or None.

    White or opaque pixels mark regions the user wants regenerated on every frame:
    sprocket holes, torn perforations, edge damage. The result is always exactly the
    prepared canvas size so it can be combined with the geometric bands directly.
    """
    custom_mask_text = str(getattr(args, "custom_mask", "") or "").strip()
    if not custom_mask_text:
        return None

    import cv2
    import numpy as np

    custom = cv2.imread(custom_mask_text, cv2.IMREAD_UNCHANGED)
    if custom is None:
        raise RuntimeError(f"Could not read custom outpaint mask: {custom_mask_text}")
    if custom.ndim == 3 and custom.shape[2] == 4:
        custom = custom[:, :, 3]
    elif custom.ndim == 3:
        custom = cv2.cvtColor(custom, cv2.COLOR_BGR2GRAY)
    if custom.shape[:2] != (height, width):
        custom = cv2.resize(custom, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.where(custom >= 16, 255, 0).astype(np.uint8)


def outpaint_source_rectangle(prepared: Path, width: int, height: int) -> tuple[int, int, int, int]:
    rectangle = prepared_source_rectangle(prepared, width, height)
    if rectangle is None:
        raise RuntimeError(
            "Could not recover trim/expansion geometry from the prepared outpaint signature. "
            "Rebuild the prepared input; protected-blacks mode never infers masks from pixel values."
        )
    return rectangle


def official_mask_image(prepared: Path, args, width: int, height: int) -> Path:
    """Build one geometric mask frame; the LTX nodes broadcast it across the clip."""
    target = ROOT / ".cache" / "outpaint_masks" / f"{safe_stem(prepared.name)}_official_mask.png"
    sig = {
        "version": 6,
        "tool": "outpaint_video.py/official_mask",
        "prepared": root_relative(prepared),
        "prepared_fingerprint": file_fingerprint(prepared),
        "custom_mask": root_relative(Path(args.custom_mask)) if getattr(args, "custom_mask", None) else "",
        "custom_mask_fingerprint": file_fingerprint(Path(args.custom_mask)) if getattr(args, "custom_mask", None) and Path(args.custom_mask).is_file() else None,
    }
    if not args.force and resumable_output(target, sig, width=width, height=height):
        return target

    import cv2
    import numpy as np

    left, top, right, bottom = outpaint_source_rectangle(prepared, width, height)
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[top:bottom, left:right] = 0
    custom = custom_mask_array(args, width, height)
    if custom is not None:
        mask = np.maximum(mask, custom)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.png")
    print(f"Building broadcast LTX outpaint mask: {target} (source rectangle {left},{top}-{right},{bottom})", flush=True)
    if not cv2.imwrite(str(partial), mask):
        raise RuntimeError(f"Could not write the official LTX outpaint mask: {partial}")
    replace_with_retry(partial, target, "Official outpaint mask")
    write_signature(target, sig)
    return target


def generation_mask_image(exact_mask: Path, args, prepared: Path, width: int, height: int) -> Path:
    """Extend the geometric outpaint bands beneath protected source pixels.

    The exact delivery mask stays unchanged. The generation-only mask grows every
    geometric band by the configured context overlap while preserving at least one
    32px source cell per axis, and keeps the user's custom regions, dilated to survive
    the spatial VAE compression that would otherwise swallow a thin sprocket strip.

    The bands come from the prepared input's own trim/extend signature rather than from
    the exact mask's bounding box: a custom region touching the edge of the source
    rectangle is indistinguishable from a band once both are white, and reading it as
    one would protect the very pixels the user asked to regenerate.
    """
    target = exact_mask.with_name(f"{exact_mask.stem}_generation.png")
    overlap_limit = max(0, int(getattr(args, "generation_mask_overlap", 8)))
    sig = {
        "version": 4,
        "tool": "outpaint_video.py/generation_mask",
        "exact_mask": root_relative(exact_mask),
        "exact_mask_fingerprint": file_fingerprint(exact_mask),
        "prepared": root_relative(prepared),
        "spatial_cell": LTX_SPATIAL_MASK_CELL,
        "overlap_limit": overlap_limit,
    }
    if not getattr(args, "force", False) and resumable_output(target, sig, width=width, height=height):
        return target

    import cv2
    import numpy as np

    left, top, right, bottom = outpaint_source_rectangle(prepared, width, height)

    def generation_bounds(start: int, end: int, extent: int) -> tuple[int, int]:
        before = start > 0
        after = end < extent
        edge_count = int(before) + int(after)
        if not edge_count:
            return start, end
        available_per_edge = max(0, (end - start - LTX_SPATIAL_MASK_CELL) // edge_count)
        growth = min(overlap_limit, available_per_edge)
        return start + (growth if before else 0), end - (growth if after else 0)

    generation_left, generation_right = generation_bounds(left, right, width)
    generation_top, generation_bottom = generation_bounds(top, bottom, height)

    generation = np.full((height, width), 255, dtype=np.uint8)
    generation[generation_top:generation_bottom, generation_left:generation_right] = 0
    custom = custom_mask_array(args, width, height)
    custom_note = ""
    if custom is not None:
        # Latent safety only: the overlap that widens a band exists to give the sampler
        # context, but a custom region needs just enough growth to occupy a whole cell.
        radius = custom_region_growth(args)
        if radius:
            kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
            custom = cv2.dilate(custom, kernel)
        generation = np.maximum(generation, custom)
        custom_note = f"; custom regions dilated by {radius}px"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.png")
    print(
        "Building latent-safe LTX generation mask: "
        f"{target} (exact source rectangle {left},{top}-{right},{bottom}; "
        f"generation source rectangle {generation_left},{generation_top}-"
        f"{generation_right},{generation_bottom}{custom_note})",
        flush=True,
    )
    if not cv2.imwrite(str(partial), generation):
        raise RuntimeError(f"Could not write the LTX generation mask: {partial}")
    replace_with_retry(partial, target, "LTX generation mask")
    write_signature(target, sig)
    return target


def ltx_latent_group(index: int) -> int:
    """Latent frame holding chunk frame `index`: frame 0 alone, then 8 frames per latent."""
    return 0 if index <= 0 else (index - 1) // LTX_TEMPORAL_COMPRESSION + 1


def chunk_source_frames(start_frame: int, end_frame: int, generation_fps: float, source_fps: float) -> list[range]:
    """Source frames behind each generated frame of a chunk, padding included.

    split_chunk pads a chunk to LTX's 8n+1 length by repeating its last real frame, so the
    padding frames take that frame's patches too.
    """
    real_frames = max(1, end_frame - start_frame)
    generation_frames = ltx_padded_frame_count(real_frames)
    return [
        frame_masks.source_frames_for(start_frame + min(index, real_frames - 1), generation_fps, source_fps)
        for index in range(generation_frames)
    ]


def chunk_frame_mask_digest(args, start_frame: int, end_frame: int, generation_fps: float, source_fps: float) -> str | None:
    archive = getattr(args, "frame_masks", None)
    if not archive:
        return None
    covered = chunk_source_frames(start_frame, end_frame, generation_fps, source_fps)
    return frame_masks.digest(Path(archive), covered[0].start, covered[-1].stop)


def chunk_frame_mask_video(
    args, chunk_prepared: Path, start_frame: int, end_frame: int,
    generation_fps: float, source_fps: float, width: int, height: int,
    base=None, grow: int = 0, kind: str = "framemask",
) -> Path | None:
    """Build one of the chunk's per-frame masks, or None when no frame in it is patched.

    Each frame is the chunk's static mask (`base`; by default the global custom mask) OR'd
    with that frame's patches, grown by `grow` pixels, so this replaces the broadcast still
    for the chunk. It is lossless (FFV1) and one frame per generated frame, so the masks
    land on exactly the frames they were painted on.
    """
    import hashlib

    import numpy as np

    digest = chunk_frame_mask_digest(args, start_frame, end_frame, generation_fps, source_fps)
    if digest is None:
        return None
    if base is None:
        base = custom_mask_array(args, width, height)
    if base is None:
        base = np.zeros((height, width), dtype=np.uint8)
    covered = chunk_source_frames(start_frame, end_frame, generation_fps, source_fps)
    target = chunk_prepared.with_name(f"{chunk_prepared.stem}_{kind}.mkv")
    sig = {
        "version": 3,
        "tool": "outpaint_video.py/chunk_frame_mask",
        "kind": kind,
        "frame_masks_digest": digest,
        "base_digest": hashlib.sha1(np.ascontiguousarray(base).tobytes()).hexdigest(),
        "grow": int(grow),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "generation_fps": round(float(generation_fps), 6),
        "source_fps": round(float(source_fps), 6),
        "canvas": [width, height],
    }
    if not getattr(args, "force", False) and resumable_output(target, sig, width=width, height=height):
        return target

    import cv2

    needed = sorted({frame for frames in covered for frame in frames})
    stored = frame_masks.read_frames(Path(args.frame_masks), needed)
    decoded = {frame: frame_masks.decode_mask(png, width, height) for frame, png in stored.items()}
    if grow > 0:
        kernel = np.ones((grow * 2 + 1, grow * 2 + 1), np.uint8)
        decoded = {frame: cv2.dilate(mask, kernel) for frame, mask in decoded.items()}
    # LTX's VAE packs frame 0 alone and then every 8 frames into one latent frame, and the
    # IC-LoRA guide goes through it too. Holes that differ within a group are merged in the
    # latent, so LTX paints them a few frames off and leaves the rest of each patch showing.
    # Give every frame in a group the union of the group's patches: the hole is then the
    # same on all 8 frames and gets filled on all of them. Recomposition still reveals only
    # each frame's own patch, so the source is kept everywhere else.
    group_masks: dict[int, Any] = {}
    for index, frames in enumerate(covered):
        group = ltx_latent_group(index)
        for frame in frames:
            if frame in decoded:
                group_masks[group] = np.maximum(group_masks.get(group, base), decoded[frame])
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.partial{target.suffix}")
    command = [
        find_ffmpeg(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", f"{generation_fps:.8f}", "-i", "-",
        "-c:v", "ffv1", "-pix_fmt", "gray", str(partial),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index in range(len(covered)):
            process.stdin.write(group_masks.get(ltx_latent_group(index), base).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"Could not write the per-frame outpaint mask video: {partial}")
    replace_with_retry(partial, target, "Per-frame outpaint mask")
    write_signature(target, sig)
    patched = sum(1 for frames in covered if any(frame in decoded for frame in frames))
    masked = sum(1 for index in range(len(covered)) if ltx_latent_group(index) in group_masks)
    print(
        f"Per-frame outpaint {kind}: {patched} generated frame(s) carry patches; {masked}/{len(covered)} "
        f"inpaint them, as whole {LTX_TEMPORAL_COMPRESSION}-frame latent groups: {target}",
        flush=True,
    )
    return target


def custom_region_growth(args) -> int:
    """Pixels a user-painted region grows by in the generation mask (see generation_mask_image)."""
    return min(max(0, int(getattr(args, "generation_mask_overlap", 8))), LTX_SPATIAL_MASK_CELL)


def patch_fill_sentinel(args) -> str:
    """What an unpainted patch hole looks like: Oumoumad's black, or the official inpaint green."""
    return "black" if uses_legacy_black_outpaint(getattr(args, "outpaint_lora", "")) else "green"


def chunk_patch_masks(
    args, chunk_prepared: Path, start_frame: int, end_frame: int,
    generation_fps: float, source_fps: float, width: int, height: int,
) -> dict[str, tuple[Path, Any]]:
    """The per-frame mask videos this chunk's graph needs, as {role: (video, static base)}.

    - "sentinel": global custom mask + patches. Oumoumad blacks it out of the guide; the
      official all-black-regions graph adds it to the per-frame black-pixel mask.
    - "exact" and "generation": the official graph's two masks. The exact one (bands +
      custom mask + patches) decides what the final blend reveals; the generation one is
      grown so narrow regions survive LTX's 32px latent cells, patches included.

    The first of "sentinel"/"exact" is also what unfilled-patch detection measures.
    """
    import cv2
    import numpy as np

    if chunk_frame_mask_digest(args, start_frame, end_frame, generation_fps, source_fps) is None:
        return {}
    build = lambda **kind: chunk_frame_mask_video(  # noqa: E731
        args, chunk_prepared, start_frame, end_frame, generation_fps, source_fps, width, height, **kind,
    )
    if uses_legacy_black_outpaint(args.outpaint_lora) or getattr(args, "outpaint_all_black_regions", False):
        base = custom_mask_array(args, width, height)
        if base is None:
            base = np.zeros((height, width), dtype=np.uint8)
        return {"sentinel": (build(base=base), base)}
    exact_path = official_mask_image(chunk_prepared, args, width, height)
    generation_path = generation_mask_image(exact_path, args, chunk_prepared, width, height)
    exact = cv2.imread(str(exact_path), cv2.IMREAD_GRAYSCALE)
    generation = cv2.imread(str(generation_path), cv2.IMREAD_GRAYSCALE)
    return {
        "exact": (build(base=exact, kind="exactmask"), exact),
        "generation": (build(base=generation, grow=custom_region_growth(args), kind="generationmask"), generation),
    }


def patch_check_masks(masks: dict[str, tuple[Path, Any]]) -> tuple[Path, Any] | None:
    return masks.get("sentinel") or masks.get("exact")


def _decoded_frames(path: Path, width: int, height: int, pix_fmt: str = "gray"):
    """Yield a video's frames one at a time, exactly as stored (no frame-rate resampling)."""
    import numpy as np

    channels = 3 if pix_fmt == "rgb24" else 1
    shape = (height, width, channels) if channels > 1 else (height, width)
    size = width * height * channels
    process = subprocess.Popen(
        [find_ffmpeg(), "-v", "error", "-i", str(path), "-fps_mode", "passthrough",
         "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
        stdout=subprocess.PIPE,
    )
    try:
        while True:
            data = process.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, dtype=np.uint8).reshape(shape)
    finally:
        process.stdout.close()
        process.wait()


def unfilled_patch_frames(raw: Path, mask_video: Path, base, width: int, height: int, sentinel: str = "black") -> list[int]:
    """Chunk frames whose frame patch came back as the model's sentinel, unpainted.

    Oumoumad paints most holes, but now and then passes one straight through as a flat
    near-black blob. A hole counts as unfilled when a good share of it is far darker than
    the ring around it: legitimately dark fills (a shadow, a dark post) match their ring.
    The official graph marks holes with #66ff00 instead, which nothing in a film scan
    resembles, so there a share of that green is enough.
    """
    import cv2
    import numpy as np

    ring_kernel = np.ones((41, 41), np.uint8)
    keep = base <= 127
    failed = []
    pix_fmt = "rgb24" if sentinel == "green" else "gray"
    for index, (frame, mask) in enumerate(zip(_decoded_frames(raw, width, height, pix_fmt), _decoded_frames(mask_video, width, height))):
        hole = (mask > 127) & keep
        if hole.sum() < 64:
            continue
        if sentinel == "green":
            pixels = frame[hole].astype(np.int16)
            red, green, blue = pixels[:, 0], pixels[:, 1], pixels[:, 2]
            unfilled = (green >= 170) & (green - np.maximum(red, blue) >= 70)
            if float(np.mean(unfilled)) >= UNFILLED_PATCH_FRACTION:
                failed.append(index)
            continue
        ring = (cv2.dilate(hole.astype(np.uint8), ring_kernel) > 0) & ~hole & keep
        if not ring.any():
            continue
        threshold = min(20.0, 0.5 * float(np.percentile(frame[ring], 10)))
        if float(np.mean(frame[hole] < threshold)) >= UNFILLED_PATCH_FRACTION:
            failed.append(index)
    return failed


def splice_patch_retry(first: Path, retry: Path, mask_video: Path, base, groups: set[int], target: Path, width: int, height: int, profile: str) -> None:
    """Take the retry's pixels inside the holes of `groups`, and the first render everywhere else.

    Both renders reproduce the same source outside the holes, so a few pixels of feather
    hide the seam. The first render's audio is kept.
    """
    import cv2
    import numpy as np

    fps = float(probe_video(first).get("fps") or 24.0)
    partial = target.with_name(f"{target.stem}.partial{target.suffix}")
    command = [
        find_ffmpeg(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.8f}", "-i", "-",
        "-i", str(first), "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
        *intermediate_codec_args(profile, fast=True), *container_args(str(partial), profile), str(partial),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    keep = base <= 127
    try:
        for index, (a, b, mask) in enumerate(zip(
            _decoded_frames(first, width, height, "rgb24"),
            _decoded_frames(retry, width, height, "rgb24"),
            _decoded_frames(mask_video, width, height),
        )):
            if ltx_latent_group(index) in groups:
                hole = ((mask > 127) & keep).astype(np.uint8) * 255
                weight = cv2.GaussianBlur(cv2.dilate(hole, np.ones((9, 9), np.uint8)), (0, 0), 2.0).astype(np.float32)[..., None] / 255.0
                a = (a * (1.0 - weight) + b * weight).round().astype(np.uint8)
            process.stdin.write(np.ascontiguousarray(a).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"Could not splice the frame-patch retry into {target}")
    replace_with_retry(partial, target, "Frame-patch retry splice")


def frame_ranges_text(frames: list[int]) -> str:
    """Compact "3-7, 12, 20-22" form of a sorted frame list, for log lines."""
    spans: list[list[int]] = []
    for frame in frames:
        if spans and frame == spans[-1][1] + 1:
            spans[-1][1] = frame
        else:
            spans.append([frame, frame])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def retry_unfilled_patches(args, chunk_raw: Path, check: tuple[Path, Any], chunk_index: int, chunk_seed: int, width: int, height: int, render) -> Path:
    """Re-render with new seeds while frame patches come back unfilled, splicing in only their holes.

    Which holes the model leaves unpainted looks seed-dependent, so a fresh seed usually
    paints them. Everything outside the failed groups' holes stays as first rendered.
    `check` is the chunk's (mask video, static base) from patch_check_masks.
    """
    mask_video, base = check
    retries = max(0, int(getattr(args, "frame_patch_retries", 0)))
    for attempt in range(1, retries + 1):
        failed = unfilled_patch_frames(chunk_raw, mask_video, base, width, height, patch_fill_sentinel(args))
        if not failed:
            return chunk_raw
        groups = {ltx_latent_group(index) for index in failed}
        seed = chunk_seed + 7919 * attempt
        print(
            f"Chunk {chunk_index + 1}: frame patches came back unfilled on chunk frames {frame_ranges_text(failed)}; "
            f"re-rendering those with seed {seed} (retry {attempt}/{retries}).",
            flush=True,
        )
        produced = render(seed)
        target = chunk_raw.with_suffix(".mkv")
        splice_patch_retry(chunk_raw, produced, mask_video, base, groups, target, width, height, args.intermediate_profile)
        if target != chunk_raw:
            chunk_raw.unlink(missing_ok=True)
            chunk_raw = target
    return chunk_raw


def frame_patch_report_path(output: Path) -> Path:
    """Sidecar beside the outpainted video listing frames whose patch LTX left unfilled."""
    return output.with_name(f"{output.name}.framepatches.json")


def write_frame_patch_report(args, output: Path, checks: list[tuple[Path, tuple[Path, Any], list[range]]], width: int, height: int) -> None:
    """Record source frames whose patch is still unfilled, so Recomposition can skip them.

    Revealing an unfilled patch would put a black blob in the picture; skipping it leaves
    the original defect on that frame, which is the lesser evil. The report is keyed to
    the frame masks it was measured with, so edited patches are never skipped by mistake.
    """
    report = frame_patch_report_path(output)
    if not getattr(args, "frame_masks", None):
        report.unlink(missing_ok=True)
        return
    unfilled: set[int] = set()
    for raw, (mask_video, base), covered in checks:
        for index in unfilled_patch_frames(raw, mask_video, base, width, height, patch_fill_sentinel(args)):
            unfilled.update(covered[index])
    patched = set(frame_masks.frame_indices(Path(args.frame_masks)))
    frames = sorted(unfilled & patched)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "frame_masks": root_relative(Path(args.frame_masks)),
        "frame_masks_digest": frame_masks.digest(Path(args.frame_masks)),
        "unfilled_frames": frames,
    }, indent=2) + "\n", encoding="utf-8")
    if frames:
        print(
            f"Warning: {len(frames)} frame patch(es) are still unfilled after retries, on frames {frame_ranges_text(frames)}. "
            "Recomposition will leave the original picture on those frames. Re-run Outpainting with a different seed to try again.",
            flush=True,
        )


def patch_video_only_sampling(workflow: dict[str, Any]) -> None:
    """Remove LTX audio latents from ARP's outpaint diffusion dependency graph.

    Outpainting changes pixels only. The original audio track is already routed from
    GetVideoComponents directly into CreateVideo, so encoding, sampling, separating,
    and decoding an audio latent wastes VRAM and time without affecting the result.
    """
    sampler_latent_link = 14423
    crop_latent_link = 14425
    patch_link(workflow, sampler_latent_link, 5114, 2, 5093, 4, "LATENT")
    set_input_link(workflow, "5093", "latent_image", sampler_latent_link)
    patch_link(workflow, crop_latent_link, 5093, 1, 5013, 2, "LATENT")
    set_input_link(workflow, "5013", "latent", crop_latent_link)


def patch_dearchive_video_only_sampling(workflow: dict[str, Any]) -> None:
    """Remove Dearchive's audio latent path when using the video-only GGUF model."""
    try:
        concat_node = node_by_id(workflow, "4528")
        separate_node = node_by_id(workflow, "4845")
        guide_node = node_by_id(workflow, "5012")
        sampler_node = node_by_id(workflow, "4829")
        crop_node = node_by_id(workflow, "5013")
    except KeyError:
        return
    if (
        concat_node.get("type") != "LTXVConcatAVLatent"
        or separate_node.get("type") != "LTXVSeparateAVLatent"
        or guide_node.get("type") != "LTXAddVideoICLoRAGuide"
        or sampler_node.get("type") != "SamplerCustomAdvanced"
        or crop_node.get("type") != "LTXVCropGuides"
    ):
        return

    sampler_latent_link = input_link(workflow, "4829", "latent_image")
    crop_latent_link = input_link(workflow, "5013", "latent")
    if sampler_latent_link is None or crop_latent_link is None:
        raise ValueError("Dearchive workflow is missing its sampler or crop latent link.")

    patch_link(workflow, sampler_latent_link, 5012, 2, 4829, 4, "LATENT")
    set_input_link(workflow, "4829", "latent_image", sampler_latent_link)
    patch_link(workflow, crop_latent_link, 4829, 0, 5013, 2, "LATENT")
    set_input_link(workflow, "5013", "latent", crop_latent_link)


def patch_legacy_black_graph(
    workflow: dict[str, Any],
    args,
    prepared: Path,
    comfy_dir: Path,
    width: int,
    height: int,
) -> None:
    """Use oumoumad's original pure-black sentinel conditioning and direct decode."""
    legacy_guide = node_by_id(workflow, "5114")
    legacy_guide["type"] = "LTXAddVideoICLoRAGuide"
    legacy_guide["title"] = "ARP oumoumad pure-black IC-LoRA guide"
    legacy_guide["inputs"] = [
        item for item in legacy_guide.get("inputs", []) if item.get("name") != "attention_mask"
    ]
    legacy_guide["widgets_values"] = list(legacy_guide.get("widgets_values") or [])[:7]

    # Prepared frames have the legacy source tone lift while synthetic margins remain exact black.
    # Oumoumad has no explicit mask socket: custom inpaint regions must therefore be converted
    # to the same pure-black sentinel in the temporary guide image. The decoded source itself is
    # left untouched, and final recomposition still uses the exact user mask to reveal generation.
    guide_source_id = 5168
    guide_link = 14372
    custom_mask_text = str(getattr(args, "custom_mask", "") or "").strip()
    # A chunk with frame masks carries its own mask video: the global mask OR'd with each
    # frame's patches, one mask per generated frame. It replaces the broadcast still.
    frame_mask_video = (getattr(args, "chunk_frame_mask_videos", None) or {}).get("sentinel", (None, None))[0]
    if custom_mask_text or frame_mask_video:
        load_link = CUSTOM_MASK_LINK_BASE
        source_link = CUSTOM_MASK_LINK_BASE + 1
        sentinel_link = CUSTOM_MASK_LINK_BASE + 2
        mask_channel_link = CUSTOM_MASK_LINK_BASE + 3
        composite_link = CUSTOM_MASK_LINK_BASE + 4
        video_link = CUSTOM_MASK_LINK_BASE + 5
        threshold_link = CUSTOM_MASK_LINK_BASE + 6
        if frame_mask_video:
            mask_video_name = copy_to_comfy_input(Path(frame_mask_video), comfy_dir, "arp_outpaint_frame_mask")
            add_or_replace_node(workflow, {
                "id": 9120,
                "type": "LoadVideo",
                "title": "ARP Oumoumad per-frame outpaint mask",
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "VIDEO", "type": "VIDEO", "links": [video_link]}],
                "widgets_values": [mask_video_name, "image"],
            })
            add_or_replace_node(workflow, {
                "id": 9124,
                "type": "GetVideoComponents",
                "title": "ARP per-frame mask frames",
                "mode": 0,
                "inputs": [{"name": "video", "type": "VIDEO", "link": video_link}],
                "outputs": [
                    {"name": "images", "type": "IMAGE", "links": [load_link]},
                    {"name": "audio", "type": "AUDIO", "links": []},
                    {"name": "fps", "type": "FLOAT", "links": []},
                ],
                "widgets_values": [],
            })
            patch_link(workflow, video_link, 9120, 0, 9124, 0, "VIDEO")
            load_source_id = 9124
        else:
            custom_mask = Path(custom_mask_text)
            if not custom_mask.is_file():
                raise FileNotFoundError(f"Custom outpaint mask not found: {custom_mask}")
            custom_mask_name = copy_to_comfy_input(custom_mask, comfy_dir, "arp_outpaint_custom_mask")
            add_or_replace_node(workflow, {
                "id": 9120,
                "type": "LoadImage",
                "title": "ARP Oumoumad custom outpaint mask",
                "mode": 0,
                "inputs": [],
                "outputs": [
                    {"name": "IMAGE", "type": "IMAGE", "links": [load_link]},
                    {"name": "MASK", "type": "MASK", "links": []},
                ],
                "widgets_values": [custom_mask_name, "image"],
            })
            load_source_id = 9120
        add_or_replace_node(workflow, {
            "id": 9121,
            "type": "ImageToMask",
            "title": "ARP Oumoumad custom mask channel",
            "mode": 0,
            "inputs": [
                {"name": "image", "type": "IMAGE", "link": load_link},
                {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [threshold_link if frame_mask_video else mask_channel_link]}],
            "widgets_values": ["red"],
        })
        if frame_mask_video:
            # The sentinel must be pure black. A decoded mask video is not guaranteed to come
            # back as exact 0/1, and a 0.97 mask would leave 3% of the source in the sentinel.
            add_or_replace_node(workflow, {
                "id": 9125,
                "type": "ThresholdMask",
                "title": "ARP binarise per-frame mask",
                "mode": 0,
                "inputs": [
                    {"name": "mask", "type": "MASK", "link": threshold_link},
                    {"name": "value", "type": "FLOAT", "widget": {"name": "value"}},
                ],
                "outputs": [{"name": "MASK", "type": "MASK", "links": [mask_channel_link]}],
                "widgets_values": [0.5],
            })
            patch_link(workflow, threshold_link, 9121, 0, 9125, 0, "MASK")
        add_or_replace_node(workflow, {
            "id": 9122,
            "type": "EmptyImage",
            "title": "ARP Oumoumad pure-black sentinel",
            "mode": 0,
            "inputs": [
                {"name": "width", "type": "INT", "widget": {"name": "width"}},
                {"name": "height", "type": "INT", "widget": {"name": "height"}},
                {"name": "batch_size", "type": "INT", "widget": {"name": "batch_size"}},
                {"name": "color", "type": "INT", "widget": {"name": "color"}},
            ],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [sentinel_link]}],
            "widgets_values": [width, height, 1, 0],
        })
        add_or_replace_node(workflow, {
            "id": 9123,
            "type": "ImageCompositeMasked",
            "title": "ARP apply black-sentinel custom mask",
            "mode": 0,
            "inputs": [
                {"name": "destination", "type": "IMAGE", "link": source_link},
                {"name": "source", "type": "IMAGE", "link": sentinel_link},
                {"name": "x", "type": "INT", "widget": {"name": "x"}},
                {"name": "y", "type": "INT", "widget": {"name": "y"}},
                {"name": "resize_source", "type": "BOOLEAN", "widget": {"name": "resize_source"}},
                {"name": "mask", "type": "MASK", "link": mask_channel_link},
            ],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [composite_link]}],
            "widgets_values": [0, 0, False],
        })
        patch_link(workflow, load_link, load_source_id, 0, 9121, 0, "IMAGE")
        patch_link(workflow, source_link, 5168, 0, 9123, 0, "IMAGE")
        patch_link(workflow, sentinel_link, 9122, 0, 9123, 1, "IMAGE")
        patch_link(workflow, mask_channel_link, 9125 if frame_mask_video else 9121, 0, 9123, 5, "MASK")
        guide_source_id = 9123
        guide_link = composite_link
    patch_link(workflow, guide_link, guide_source_id, 0, 5114, 4, "IMAGE")
    set_input_link(workflow, "5114", "image", guide_link)
    size_link = input_link(workflow, "5054", "image")
    if size_link is None:
        raise ValueError("Official outpaint template has no Stage 1 image-size link.")
    patch_link(workflow, size_link, 5168, 0, 5054, 0, "IMAGE")
    set_input_link(workflow, "5054", "image", size_link)

    # Oumoumad's graph returns the diffusion result directly rather than restoring the official
    # inpaint sentinel through the mask compositor.
    patch_link(workflow, 13934, 4851, 0, 5227, 0, "IMAGE")
    set_input_link(workflow, "5227", "images", 13934)
    patch_link(workflow, 14433, 5168, 1, 5227, 1, "AUDIO")
    set_input_link(workflow, "5227", "audio", 14433)
    patch_link(workflow, GUIDE_IMAGE_LINK, 2004, 0, 3159, 1, "IMAGE")
    set_input_link(workflow, "3159", "image", GUIDE_IMAGE_LINK)


def add_mask_video_nodes(
    workflow: dict[str, Any], video: Path, comfy_dir: Path,
    ids: tuple[int, int, int, int], links: tuple[int, int, int], output_links: list[int], title: str,
) -> int:
    """Load a per-frame mask video as a binary MASK batch; returns the node that outputs it.

    LoadVideo -> GetVideoComponents -> ImageToMask -> ThresholdMask. The threshold matters:
    ComfyUI decodes the lossless mask's white as 0.996, and both LTX mask consumers blend by
    the mask value, so without it a trace of the picture survives inside every hole.
    `ids` are (load, components, channel, threshold) nodes; `links` are the (video, image,
    channel) edges between them.
    """
    load_id, components_id, channel_id, threshold_id = ids
    video_link, image_link, channel_link = links
    add_or_replace_node(workflow, {
        "id": load_id, "type": "LoadVideo", "title": title, "mode": 0, "inputs": [],
        "outputs": [{"name": "VIDEO", "type": "VIDEO", "links": [video_link]}],
        "widgets_values": [copy_to_comfy_input(Path(video), comfy_dir, "arp_outpaint_frame_mask"), "image"],
    })
    add_or_replace_node(workflow, {
        "id": components_id, "type": "GetVideoComponents", "title": f"{title} frames", "mode": 0,
        "inputs": [{"name": "video", "type": "VIDEO", "link": video_link}],
        "outputs": [
            {"name": "images", "type": "IMAGE", "links": [image_link]},
            {"name": "audio", "type": "AUDIO", "links": []},
            {"name": "fps", "type": "FLOAT", "links": []},
        ],
        "widgets_values": [],
    })
    add_or_replace_node(workflow, {
        "id": channel_id, "type": "ImageToMask", "title": f"{title} channel", "mode": 0,
        "inputs": [
            {"name": "image", "type": "IMAGE", "link": image_link},
            {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
        ],
        "outputs": [{"name": "MASK", "type": "MASK", "links": [channel_link]}],
        "widgets_values": ["red"],
    })
    add_or_replace_node(workflow, {
        "id": threshold_id, "type": "ThresholdMask", "title": f"{title} binarised", "mode": 0,
        "inputs": [
            {"name": "mask", "type": "MASK", "link": channel_link},
            {"name": "value", "type": "FLOAT", "widget": {"name": "value"}},
        ],
        "outputs": [{"name": "MASK", "type": "MASK", "links": list(output_links)}],
        "widgets_values": [0.5],
    })
    patch_link(workflow, video_link, load_id, 0, components_id, 0, "VIDEO")
    patch_link(workflow, image_link, components_id, 0, channel_id, 0, "IMAGE")
    patch_link(workflow, channel_link, channel_id, 0, threshold_id, 0, "MASK")
    return threshold_id


def patch_official_masked_graph(workflow: dict[str, Any], args, prepared: Path, comfy_dir: Path, width: int, height: int) -> None:
    """Use the official v0.9 mask conditioning in one full-resolution generation pass.

    Lightricks' example graph generates a half-resolution draft, enlarges it with Lanczos,
    and then performs a light second pass. ARP instead keeps its exact binary mask at the
    prepared canvas resolution, runs the eight-step sampler at that resolution, and sends
    the first Laplacian composite directly to the encoder. Generation receives a larger
    latent-safe mask than the final composite: very narrow requested bands can otherwise
    survive as the inpaint preprocessor's green sentinel after spatial VAE compression.
    """
    try:
        node_by_id(workflow, "5266")
        node_by_id(workflow, "5226")
        node_by_id(workflow, "5114")
    except KeyError:
        return

    source_link = 14364
    mask_link = 14369
    # Per-frame mask videos for a chunk with frame patches (see chunk_patch_masks).
    frame_videos = getattr(args, "chunk_frame_mask_videos", None) or {}
    # The prepared frames already have exact model-safe geometry. Feed them directly into
    # the mask compositor: no resize node and no interpolation of source pixels.
    patch_link(workflow, source_link, 5168, 0, 5358, 0, "IMAGE")
    set_input_link(workflow, "5358", "images", source_link)

    if getattr(args, "outpaint_all_black_regions", False):
        # Reuse the already-decoded source frames. This mode needs a time-varying mask, but it
        # does not need the former second 480-frame RGB video allocation.
        image_mask_link, threshold_link = MASK_LINK_BASE, MASK_LINK_BASE + 1
        invert_link = MASK_LINK_BASE + 2
        add_or_replace_node(workflow, {
            "id": 9100,
            "type": "ImageToMask",
            "title": "ARP source black level",
            "mode": 0,
            "inputs": [
                {"name": "image", "type": "IMAGE", "link": image_mask_link},
                {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [threshold_link]}],
            "widgets_values": ["red"],
        })
        add_or_replace_node(workflow, {
            "id": 9101,
            "type": "ThresholdMask",
            "title": "ARP protect non-black pixels",
            "mode": 0,
            "inputs": [
                {"name": "mask", "type": "MASK", "link": threshold_link},
                {"name": "value", "type": "FLOAT", "widget": {"name": "value"}},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [invert_link]}],
            "widgets_values": [int(getattr(args, "black_mask_threshold", 12)) / 255.0],
        })
        add_or_replace_node(workflow, {
            "id": 9102,
            "type": "InvertMask",
            "title": "ARP outpaint black pixels",
            "mode": 0,
            "inputs": [{"name": "mask", "type": "MASK", "link": invert_link}],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [mask_link]}],
            "widgets_values": [],
        })
        patch_link(workflow, image_mask_link, 5168, 0, 9100, 0, "IMAGE")
        patch_link(workflow, threshold_link, 9100, 0, 9101, 0, "MASK")
        patch_link(workflow, invert_link, 9101, 0, 9102, 0, "MASK")
        mask_source_id = 9102
        custom_mask_text = str(getattr(args, "custom_mask", "") or "").strip()
        # With frame patches, the custom mask arrives per frame (global mask + patches).
        sentinel_video = frame_videos.get("sentinel", (None, None))[0]
        if custom_mask_text or sentinel_video:
            load_link = CUSTOM_MASK_LINK_BASE
            dynamic_link = CUSTOM_MASK_LINK_BASE + 1
            custom_channel_link = CUSTOM_MASK_LINK_BASE + 2
            if sentinel_video:
                custom_source_id = add_mask_video_nodes(
                    workflow, sentinel_video, comfy_dir, (9120, 9124, 9121, 9125),
                    (CUSTOM_MASK_LINK_BASE + 5, load_link, CUSTOM_MASK_LINK_BASE + 6), [custom_channel_link],
                    "ARP per-frame custom outpaint mask",
                )
            else:
                custom_mask_name = copy_to_comfy_input(Path(custom_mask_text), comfy_dir, "arp_outpaint_custom_mask")
                add_or_replace_node(workflow, {
                    "id": 9120,
                    "type": "LoadImage",
                    "title": "ARP custom outpaint mask",
                    "mode": 0,
                    "inputs": [],
                    "outputs": [
                        {"name": "IMAGE", "type": "IMAGE", "links": [load_link]},
                        {"name": "MASK", "type": "MASK", "links": []},
                    ],
                    "widgets_values": [custom_mask_name, "image"],
                })
                add_or_replace_node(workflow, {
                    "id": 9121,
                    "type": "ImageToMask",
                    "title": "ARP custom mask channel",
                    "mode": 0,
                    "inputs": [
                        {"name": "image", "type": "IMAGE", "link": load_link},
                        {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
                    ],
                    "outputs": [{"name": "MASK", "type": "MASK", "links": [custom_channel_link]}],
                    "widgets_values": ["red"],
                })
                patch_link(workflow, load_link, 9120, 0, 9121, 0, "IMAGE")
                custom_source_id = 9121
            add_or_replace_node(workflow, {
                "id": 9122,
                "type": "MaskComposite",
                "title": "ARP combine dynamic and custom outpaint masks",
                "mode": 0,
                "inputs": [
                    {"name": "destination", "type": "MASK", "link": dynamic_link},
                    {"name": "source", "type": "MASK", "link": custom_channel_link},
                    {"name": "x", "type": "INT", "widget": {"name": "x"}},
                    {"name": "y", "type": "INT", "widget": {"name": "y"}},
                    {"name": "operation", "type": "COMBO", "widget": {"name": "operation"}},
                ],
                "outputs": [{"name": "MASK", "type": "MASK", "links": []}],
                "widgets_values": [0, 0, "add"],
            })
            patch_link(workflow, dynamic_link, 9102, 0, 9122, 0, "MASK")
            patch_link(workflow, custom_channel_link, custom_source_id, 0, 9122, 1, "MASK")
            # 9102 now feeds the compositor instead of the exact-mask consumer below.
            node_by_id(workflow, "9102")["outputs"][0]["links"] = [dynamic_link]
            mask_source_id = 9122
        generation_source_id = mask_source_id

        # Dynamic masks can contain arbitrary black regions, so there is no single source
        # rectangle from which to size individual edge bands. Retain bounded dilation here.
        generation_overlap = max(0, int(getattr(args, "generation_mask_overlap", 8)))
        remaining_overlap = generation_overlap
        dilation_index = 0
        first_dilation_link: int | None = None
        while remaining_overlap > 0:
            radius = min(30, remaining_overlap)
            node_id = 9103 + dilation_index
            input_link = DILATION_LINK_BASE + dilation_index
            if first_dilation_link is None:
                first_dilation_link = input_link
            add_or_replace_node(workflow, {
                "id": node_id,
                "type": "LTXVDilateVideoMask",
                "title": f"ARP dynamic generation mask overlap {dilation_index + 1}",
                "mode": 0,
                "inputs": [
                    {"name": "spatial_radius", "type": "INT", "widget": {"name": "spatial_radius"}},
                    {"name": "temporal_radius", "type": "INT", "widget": {"name": "temporal_radius"}},
                    {"name": "mask", "type": "MASK", "link": input_link},
                    {"name": "image_as_mask", "type": "IMAGE", "link": None},
                ],
                "outputs": [{"name": "mask", "type": "MASK", "links": []}],
                "widgets_values": [radius, 0],
            })
            patch_link(workflow, input_link, generation_source_id, 0, node_id, 2, "MASK")
            generation_source_id = node_id
            remaining_overlap -= radius
            dilation_index += 1

        source_mask_node = node_by_id(workflow, str(mask_source_id))
        source_mask_node["outputs"][0]["links"] = [14377] + (
            [first_dilation_link] if first_dilation_link is not None else [mask_link]
        )
        for index in range(dilation_index):
            output_link = mask_link if index == dilation_index - 1 else DILATION_LINK_BASE + index + 1
            node_by_id(workflow, str(9103 + index))["outputs"][0]["links"] = [output_link]
    elif frame_videos.get("exact") and frame_videos.get("generation"):
        # A chunk with frame patches: both masks change from frame to frame. The exact mask
        # decides what the final blend reveals; the generation mask is what LTX paints.
        mask_source_id = add_mask_video_nodes(
            workflow, frame_videos["exact"][0], comfy_dir, (9100, 9105, 9101, 9106),
            (MASK_LINK_BASE + 4, MASK_LINK_BASE, MASK_LINK_BASE + 5), [14377],
            "ARP per-frame outpaint mask",
        )
        generation_source_id = add_mask_video_nodes(
            workflow, frame_videos["generation"][0], comfy_dir, (9103, 9107, 9104, 9108),
            (MASK_LINK_BASE + 6, MASK_LINK_BASE + 3, MASK_LINK_BASE + 7), [mask_link],
            "ARP per-frame latent-safe generation mask",
        )
    else:
        mask = official_mask_image(prepared, args, width, height)
        generation_mask = generation_mask_image(mask, args, prepared, width, height)
        mask_name = copy_to_comfy_input(mask, comfy_dir, "arp_outpaint_mask")
        generation_mask_name = copy_to_comfy_input(generation_mask, comfy_dir, "arp_outpaint_generation_mask")
        load_link = MASK_LINK_BASE
        add_or_replace_node(workflow, {
            "id": 9100,
            "type": "LoadImage",
            "title": "ARP broadcast outpaint mask",
            "mode": 0,
            "inputs": [],
            "outputs": [
                {"name": "IMAGE", "type": "IMAGE", "links": [load_link]},
                {"name": "MASK", "type": "MASK", "links": []},
            ],
            "widgets_values": [mask_name, "image"],
        })
        add_or_replace_node(workflow, {
            "id": 9101,
            "type": "ImageToMask",
            "title": "ARP broadcast mask channel",
            "mode": 0,
            "inputs": [
                {"name": "image", "type": "IMAGE", "link": load_link},
                {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [mask_link]}],
            "widgets_values": ["red"],
        })
        patch_link(workflow, load_link, 9100, 0, 9101, 0, "IMAGE")
        mask_source_id = 9101
        generation_load_link = MASK_LINK_BASE + 3
        add_or_replace_node(workflow, {
            "id": 9103,
            "type": "LoadImage",
            "title": "ARP latent-safe generation mask",
            "mode": 0,
            "inputs": [],
            "outputs": [
                {"name": "IMAGE", "type": "IMAGE", "links": [generation_load_link]},
                {"name": "MASK", "type": "MASK", "links": []},
            ],
            "widgets_values": [generation_mask_name, "image"],
        })
        add_or_replace_node(workflow, {
            "id": 9104,
            "type": "ImageToMask",
            "title": "ARP generation mask channel",
            "mode": 0,
            "inputs": [
                {"name": "image", "type": "IMAGE", "link": generation_load_link},
                {"name": "channel", "type": "COMBO", "widget": {"name": "channel"}},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": [mask_link]}],
            "widgets_values": ["red"],
        })
        patch_link(workflow, generation_load_link, 9103, 0, 9104, 0, "IMAGE")
        generation_source_id = 9104
        node_by_id(workflow, str(mask_source_id))["outputs"][0]["links"] = [14377]

    exact_mask_link = 14377
    patch_link(workflow, mask_link, generation_source_id, 0, 5358, 1, "MASK")
    set_input_link(workflow, "5358", "mask", mask_link)
    patch_link(workflow, exact_mask_link, mask_source_id, 0, 5266, 2, "MASK")
    set_input_link(workflow, "5266", "mask", exact_mask_link)
    set_widget(node_by_id(workflow, "5266"), "1", int(getattr(args, "mask_blend_dilation", 2)))

    # Never use the green-sentinel conditioning image as the protected side of
    # the final blend. The official template does that safely only while its
    # generation and blend masks are identical. With ARP's larger hidden
    # generation overlap it would restore the expanded #66ff00 area instead of
    # the source. The untouched prepared frames are identical in every protected
    # pixel and cannot leak the sentinel through the Laplacian boundary.
    patch_link(workflow, 14439, 5168, 0, 5266, 1, "IMAGE")
    set_input_link(workflow, "5266", "image_b", 14439)

    # Bypass the Lanczos enlargement and the entire second sampler. The output dependency
    # walk now reaches only Stage 1, so ComfyUI does not load or execute the dead branch.
    patch_link(workflow, 13934, 5266, 0, 5227, 0, "IMAGE")
    set_input_link(workflow, "5227", "images", 13934)
    # Preserve the original track in the temporary Comfy render; the chunk stitcher handles
    # final audio separately. Audio never enters the diffusion graph.
    patch_link(workflow, 14433, 5168, 1, 5227, 1, "AUDIO")
    set_input_link(workflow, "5227", "audio", 14433)

    # Full-canvas ARP guides should not be resized to the official demo's 1024px guide size.
    patch_link(workflow, GUIDE_IMAGE_LINK, 2004, 0, 3159, 1, "IMAGE")
    set_input_link(workflow, "3159", "image", GUIDE_IMAGE_LINK)


# The LTX example workflow is a frontend graph with stable-but-opaque node IDs.
# Keep ARP's edits explicit here so model/backend assumptions remain auditable.
def patch_lightweight_gguf(workflow: dict[str, Any], args) -> None:
    model_node = node_by_id(workflow, "3940")
    model_node["type"] = "UnetLoaderGGUF"
    model_node["title"] = "Unet Loader (GGUF)"
    model_node["inputs"] = [{"name": "unet_name", "type": "COMBO", "widget": {"name": "unet_name"}}]
    model_node["widgets_values"] = [args.gguf_model]
    original_model_links = [int(link) for output in model_node.get("outputs", [])[:1] for link in (output.get("links") or [])]
    model_node["outputs"] = [{"name": "MODEL", "type": "MODEL", "links": original_model_links or [13217]}]

    add_or_replace_node(
        workflow,
        {
            "id": 9001,
            "type": "VAELoader",
            "title": "LTX Video VAE",
            "mode": 0,
            "inputs": [{"name": "vae_name", "type": "COMBO", "widget": {"name": "vae_name"}}],
            "outputs": [{"name": "VAE", "type": "VAE", "links": []}],
            "widgets_values": [args.video_vae],
        },
    )
    # Author workflows have used different link IDs for the checkpoint's video-VAE outputs
    # (notably Dearchive uses 13619 for decode, while the outpaint workflow used 13348). Route
    # every former checkpoint VAE edge through the standalone VAE instead of relying only on a
    # fixed list of historical IDs.
    vae_links: list[int] = []
    for link in workflow.get("links", []):
        if int(link[1]) == 3940 and int(link[2]) == 2:
            link[1], link[2] = 9001, 0
            vae_links.append(int(link[0]))
    node_by_id(workflow, "9001")["outputs"][0]["links"] = sorted(set(vae_links))
    # The legacy ARP workflow placed the IC-LoRA immediately after the base loader; the
    # official graph places the distilled LoRA first. Preserve whichever graph is bundled.
    try:
        node_by_id(workflow, "5114")
        node_by_id(workflow, "5266")
        official_outpaint_template = True
    except KeyError:
        official_outpaint_template = False
    if not official_outpaint_template:
        patch_link(workflow, 13217, 3940, 0, 5011, 0, "MODEL")
        set_input_link(workflow, "5011", "model", 13217)
    else:
        # The lightweight backend is already the distilled Q4 model. The official graph's
        # 7.6 GB distillation LoRA is only for the full dev checkpoint; applying it here would
        # distill the model twice. Feed the distilled GGUF directly into the IC-LoRA loader.
        ic_model_link = input_link(workflow, "5011", "model")
        if ic_model_link is None:
            raise ValueError("Official outpaint IC-LoRA loader has no model input link.")
        target_slot = next(
            index for index, item in enumerate(node_by_id(workflow, "5011").get("inputs", []))
            if item.get("name") == "model"
        )
        patch_link(workflow, ic_model_link, 3940, 0, 5011, target_slot, "MODEL")
        set_input_link(workflow, "5011", "model", ic_model_link)
        model_node["outputs"][0]["links"] = [ic_model_link]
    lora_node = node_by_id(workflow, "5011")
    # ARP owns the lifecycle-sensitive performance patch. The upstream
    # ComfyUI-LTXVideo loader remains untouched and updateable.
    lora_node["type"] = "ARPLTXVideoOnlyICLoRALoader"
    lora_node["title"] = "ARP video-only IC-LoRA loader"
    lora_node["inputs"] = [
        item for item in lora_node.get("inputs", []) if item.get("name") != "video_only"
    ]
    ensure_widget_input(lora_node, "lora_name")
    ensure_widget_input(lora_node, "strength_model", "FLOAT")
    set_widget(lora_node, "0", args.outpaint_lora)
    set_widget(lora_node, "1", float(getattr(args, "lora_strength", 1.0)))
    ensure_widget_input(lora_node, "attention_backend")
    ensure_widget_input(lora_node, "frozen_reference", "BOOLEAN")
    set_widget(lora_node, "2", getattr(args, "attention_backend", "default"))
    set_widget(lora_node, "3", uses_frozen_reference(args))
    text_node = node_by_id(workflow, "5023")
    ensure_widget_input(text_node, "text_encoder")
    ensure_widget_input(text_node, "ckpt_name")
    ensure_widget_input(text_node, "device")
    set_widget(text_node, "0", args.text_encoder)
    set_widget(text_node, "1", args.text_encoder_checkpoint)
    set_widget(text_node, "2", getattr(args, "text_encoder_device", "cpu"))
    audio_vae_checkpoint = getattr(args, "audio_vae_checkpoint", "")
    if audio_vae_checkpoint:
        try:
            audio_vae_node = node_by_id(workflow, "4010")
            ensure_widget_input(audio_vae_node, "ckpt_name")
            set_widget(audio_vae_node, "0", audio_vae_checkpoint)
        except KeyError:
            pass
    patch_dearchive_video_only_sampling(workflow)


def resolve_guide_coords(extra_guides: "list[dict]", num_pixel_frames: int) -> "list[dict]":
    """Resolve guide frame positions to explicit, collision-free pixel coordinates.

    LTXVAddGuide resolves a negative frame_idx by subtracting the number of keyframes
    already recorded in the conditioning, but it counts them by UNIQUE start coordinate
    (torch.unique), so any coordinate collision — two guides at the same position, or a
    guide landing on the IC-LoRA reference video's internal coordinates {0} ∪ {8m+1} —
    undercounts and shifts later negative guides past the end of the chunk, where they
    condition nothing, and makes LTXVCropGuides leave a stray guide latent in the output.
    Resolving negatives here from the chunk's true frame count, nudging 8m+1 coordinates
    down onto the free 8m grid, and dropping exact duplicates keeps the node's keyframe
    accounting exact.  Every skipped or moved guide is logged.
    """
    resolved: list[dict] = []
    seen: set[int] = set()
    for gf in extra_guides:
        fidx = int(gf.get("frame_idx", -1))
        if fidx < 0 and num_pixel_frames <= 0:
            # Chunk frame count unknown — let the Comfy node resolve the negative index.
            resolved.append(dict(gf))
            continue
        coord = fidx
        if fidx < 0:
            latent_count = (num_pixel_frames - 1) // 8 + 1
            coord = max((latent_count - 1) * 8 + 1 + fidx, 0)
        if coord > 0 and coord % 8 == 1:
            print(f"Guide frame_idx={fidx}: moved to frame {coord - 1} (coordinate {coord} collides with IC-LoRA reference conditioning)", flush=True)
            coord -= 1
        if coord == 0:
            print(f"Warning: guide frame_idx={fidx} resolves to frame 0; use the chunk's frame-0 start guide for that position. Skipping it.", flush=True)
            continue
        if coord in seen:
            print(f"Warning: guide frame_idx={fidx} duplicates another guide at frame {coord}; skipping the duplicate.", flush=True)
            continue
        seen.add(coord)
        resolved.append({**gf, "frame_idx": coord})
    return resolved


def _patch_extra_guides(
    workflow: dict[str, Any],
    args,
    extra_guides: "list[dict]",
    canvas_width: int,
    canvas_height: int,
    num_pixel_frames: int = 0,
) -> None:
    """Chain one LTXVAddGuideAdvanced node per extra guide frame.

    Nodes are assigned IDs starting at 9400 (LoadImage) and 9060 (LTXVAddGuideAdvanced),
    incrementing by 1 per guide.  The first guide node redirects the IC guide's downstream
    consumers; each subsequent guide node redirects the previous guide node's consumers.
    Link IDs come from EXTRA_GUIDE_LINK_BASE, which sits above every fixed ARP link ID:
    this routine deletes whatever already holds an ID it reserves, so an overlapping
    range would strip the mask wiring out of the graph.
    """
    from pathlib import Path as _Path
    comfy_dir = _Path(args.comfy_dir)

    extra_guides = resolve_guide_coords(extra_guides, num_pixel_frames)
    if not extra_guides:
        return

    # The official graph's IC guide is 5114; Dearchive's is 5012, and its 5114 is only a Note.
    base_guide_id = 5114
    try:
        if not str(node_by_id(workflow, str(base_guide_id)).get("type", "")).startswith("LTXAddVideoICLoRAGuide"):
            base_guide_id = 5012
    except KeyError:
        base_guide_id = 5012

    # Find the VAE source from the active IC guide's vae input.
    links_map = {lnk[0]: lnk for lnk in workflow.get("links", [])}
    vae_src_node: int = 3940
    vae_src_slot: int = 2
    try:
        ic_node = node_by_id(workflow, str(base_guide_id))
        for inp in ic_node.get("inputs", []):
            if inp.get("name") == "vae" and inp.get("link") is not None:
                lnk = links_map[inp["link"]]
                vae_src_node, vae_src_slot = int(lnk[1]), int(lnk[2])
                break
    except KeyError:
        pass

    current_src = base_guide_id

    new_links_all: list[list] = []
    reserved_ids = set()

    for i, gf in enumerate(extra_guides):
        load_id = 9400 + i
        guide_id = 9060 + i
        lb = EXTRA_GUIDE_LINK_BASE + i * 10
        img_link, vae_link, pos_link, neg_link, lat_link = lb, lb+1, lb+2, lb+3, lb+4
        reserved_ids.update({img_link, vae_link, pos_link, neg_link, lat_link})

        frame_idx = int(gf.get("frame_idx", -1))
        strength = float(gf.get("strength", 1.0))
        image_path = gf["image"]

        image_name = copy_guide_image_to_comfy_input(
            image_path, comfy_dir, canvas_width, canvas_height,
            tone_lift=uses_legacy_black_outpaint(getattr(args, "outpaint_lora", "")),
        )

        add_or_replace_node(workflow, {
            "id": load_id,
            "type": "LoadImage",
            "title": f"Guide Frame {i} (idx={frame_idx})",
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [img_link]}],
            "widgets_values": [image_name, "image"],
        })

        add_or_replace_node(workflow, {
            "id": guide_id,
            "type": "LTXVAddGuideAdvanced",
            "title": f"Guide Frame {i} (idx={frame_idx})",
            "mode": 0,
            "inputs": [
                {"name": "positive", "type": "CONDITIONING", "link": pos_link},
                {"name": "negative", "type": "CONDITIONING", "link": neg_link},
                {"name": "vae",      "type": "VAE",          "link": vae_link},
                {"name": "latent",   "type": "LATENT",        "link": lat_link},
                {"name": "image",    "type": "IMAGE",         "link": img_link},
            ],
            "outputs": [
                {"name": "positive", "type": "CONDITIONING", "links": []},
                {"name": "negative", "type": "CONDITIONING", "links": []},
                {"name": "latent",   "type": "LATENT",        "links": []},
            ],
            "widgets_values": {
                "frame_idx": frame_idx,
                "strength": strength,
                "crf": 18,
                "blur_radius": 0,
                "interpolation": "lanczos",
                "crop": "disabled",
            },
        })

        new_links_all.extend([
            [img_link, load_id, 0, guide_id, 4, "IMAGE"],
            [vae_link, vae_src_node, vae_src_slot, guide_id, 2, "VAE"],
            [pos_link, current_src, 0, guide_id, 0, "CONDITIONING"],
            [neg_link, current_src, 1, guide_id, 1, "CONDITIONING"],
            [lat_link, current_src, 2, guide_id, 3, "LATENT"],
        ])

        # Redirect the PREVIOUS source's downstream consumers to this new node.
        prev_src = current_src
        # Redirect every downstream consumer, leaving the newly-added guide inputs connected
        # to the previous source through the reserved link IDs.
        for lnk in workflow["links"]:
            if int(lnk[1]) == prev_src and lnk[0] not in reserved_ids and lnk[0] not in {l[0] for l in new_links_all}:
                lnk[1] = guide_id

        current_src = guide_id

    # Merge new links, removing any stale entries with the same IDs.
    workflow["links"] = [l for l in workflow.get("links", []) if l[0] not in reserved_ids] + new_links_all


def set_exposed_subgraph_widget(node: dict[str, Any], name: str, value: Any) -> None:
    values = node.get("widgets_values", [])
    if isinstance(values, dict):
        values[name] = value
        return
    values = values if isinstance(values, list) else [values]
    index = 0
    for item in node.get("inputs") or []:
        if not isinstance(item, dict) or "widget" not in item:
            continue
        if item.get("name") == name:
            while len(values) <= index:
                values.append(None)
            values[index] = value
            node["widgets_values"] = values
            return
        index += 1
    raise KeyError(f"Subgraph input widget not found: {name}")


def prune_api_prompt(prompt: dict[str, Any], output_node_id: str) -> dict[str, Any]:
    needed: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in needed or node_id not in prompt:
            return
        needed.add(node_id)
        for value in prompt[node_id].get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in prompt:
                visit(str(value[0]))

    visit(str(output_node_id))
    return {node_id: node for node_id, node in prompt.items() if node_id in needed}


def save_chunk_for_profile(
    prompt: dict[str, Any], output_node_id: str, profile: str, *, has_audio: bool = True,
) -> dict[str, Any]:
    """Save LTX's decoded frames in the intermediate profile instead of through core SaveVideo.

    SaveVideo always writes 8-bit 4:2:0 H.264 at libx264's default CRF 23, so every
    raw chunk lost detail and chroma before ARP's intermediate profile ever applied.
    """
    save = prompt.get(str(output_node_id))
    if not save:
        return prompt
    if save.get("class_type") == "VHS_VideoCombine":
        inputs = dict(save["inputs"])
        inputs.setdefault("trim_to_audio", False)
        if not has_audio:
            inputs.pop("audio", None)
        patched = {**prompt, str(output_node_id): {**save, "inputs": inputs}}
        return prune_api_prompt(patched, output_node_id)
    if save.get("class_type") != "SaveVideo":
        return prompt
    create_id = str(save["inputs"]["video"][0])
    create = prompt.get(create_id, {})
    if create.get("class_type") != "CreateVideo":
        raise ValueError(f"Outpaint SaveVideo node {output_node_id} is not fed by CreateVideo.")
    inputs = {
        "images": create["inputs"]["images"],
        "frame_rate": create["inputs"]["fps"],
        "loop_count": 0,
        "filename_prefix": save["inputs"]["filename_prefix"],
        **comfy_video_combine_inputs(profile),
        "save_metadata": False,
        "trim_to_audio": False,
        "pingpong": False,
        "save_output": True,
    }
    if has_audio and "audio" in create["inputs"]:
        inputs["audio"] = create["inputs"]["audio"]
    patched = dict(prompt)
    patched[str(output_node_id)] = {"class_type": "VHS_VideoCombine", "inputs": inputs}
    return prune_api_prompt(patched, output_node_id)



def patch_ltx25_workflow(
    args,
    workflow: dict[str, Any],
    prepared: Path,
    comfy_dir: Path,
    output_prefix: str,
    prompt_text: str,
    negative_text: str,
    seed: int | None,
    guide_image: Path | None,
    extra_guides: "list[dict] | None",
) -> dict[str, Any]:
    """Patch Lightricks' official two-stage 2.5 outpaint template for ARP."""

    info = probe_video(prepared)
    width, height = int(info["width"]), int(info["height"])
    video_name = copy_to_comfy_input(prepared, comfy_dir, "arp_outpaint_ltx25")
    image_name = (
        copy_guide_image_to_comfy_input(guide_image, comfy_dir, width, height)
        if guide_image and guide_image.exists()
        else copy_reference_frame_to_comfy_input(prepared, comfy_dir)
    )

    set_widget(node_by_id(workflow, "5368"), "0", video_name)
    set_widget(node_by_id(workflow, "2004"), "0", image_name)
    set_widget(node_by_id(workflow, "5404"), "0", prompt_text)
    set_widget(node_by_id(workflow, "9008"), "0", negative_text)
    set_widget(node_by_id(workflow, "9009"), "0", width)
    set_widget(node_by_id(workflow, "9010"), "0", height)
    set_widget(node_by_id(workflow, "5228"), "0", output_prefix)

    input_parameters = node_by_id(workflow, "5408")
    set_exposed_subgraph_widget(input_parameters, "use image input", bool(guide_image))
    set_exposed_subgraph_widget(input_parameters, "Enhance positive prompt", False)
    set_exposed_subgraph_widget(input_parameters, "Negative prompt", negative_text)
    set_exposed_subgraph_widget(input_parameters, "target_width", width)
    set_exposed_subgraph_widget(input_parameters, "target_height", height)
    set_exposed_subgraph_widget(input_parameters, "ckpt_name", LTX25_GGUF_MODEL)

    load_models = node_by_id(workflow, "5407")
    for name, value in {
        "audio_vae": LTX25_AUDIO_VAE,
        "video_vae": LTX25_VIDEO_VAE,
        "spacial_latent_upscaler_model": LTX25_LATENT_UPSCALER,
        "gemma4_e2b_enhancer": LTX25_TEXT_ENCODER,
        "gemma4_12b_encoder": LTX25_TEXT_ENCODER,
        "ic_lora": DEFAULT_OUTPAINT_LORA,
        "unet_name": LTX25_GGUF_MODEL,
    }.items():
        set_exposed_subgraph_widget(load_models, name, value)

    prompt = workflow_to_prompt(workflow, args.output_node_id)
    # ARP has already padded every frame to the requested canvas, so the official
    # KJNodes padding node must not pad or resize it again.  Its IMAGE output is the
    # *whole source video*, not the optional one-frame start guide.  Keep the latter
    # only on the i2v branch.  Supply our explicit geometric mask separately; a plain
    # LoadImage has an all-zero mask and would silently tell LTX to preserve the black
    # margins (and reduce GetImageSize's frame count to one).
    exact_mask = official_mask_image(prepared, args, width, height)
    generation_mask = generation_mask_image(exact_mask, args, prepared, width, height)
    generation_mask_name = copy_to_comfy_input(
        generation_mask, comfy_dir, "arp_outpaint_generation_mask_ltx25"
    )
    prompt["9190"] = {
        "class_type": "LoadImage",
        "inputs": {"image": generation_mask_name},
        "_meta": {"title": "ARP LTX 2.5 broadcast generation mask"},
    }
    prompt["9191"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["9190", 0], "channel": "red"},
        "_meta": {"title": "ARP LTX 2.5 generation mask channel"},
    }

    # Bypass ImagePadForOutpaintTargetSize so LTX 2.5 does not require the
    # otherwise unrelated KJNodes package.  Output slot 0 is the frame sequence;
    # output slot 1 is the single mask frame that LTXVInpaintPreprocess broadcasts.
    pad_ids = {node_id for node_id, node in prompt.items() if node.get("class_type") == "ImagePadForOutpaintTargetSize"}
    for node in prompt.values():
        for name, value in list(node.get("inputs", {}).items()):
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in pad_ids:
                node["inputs"][name] = ["9056", 0] if int(value[1]) == 0 else ["9191", 0]
    for node_id in pad_ids:
        prompt.pop(node_id, None)

    # Blend the generated frames against the clean source, never against the inpaint
    # preprocessor's own output. Inside the mask those pixels are the #66ff00 sentinel,
    # and LTXVLaplacianPyramidBlend mixes a Gaussian pyramid of image_b at every scale:
    # the coarsest level spreads that green as a low-frequency wash over the whole
    # picture, well outside the mask. The 2.3 graph already blends against the source
    # for the same reason; protected pixels are identical in both images either way.
    for node in prompt.values():
        if node.get("class_type") != "LTXVLaplacianPyramidBlend":
            continue
        protected = node["inputs"].get("image_b")
        if not (isinstance(protected, list) and len(protected) == 2):
            continue
        preprocess = prompt.get(str(protected[0]))
        if preprocess and preprocess.get("class_type") == "LTXVInpaintPreprocess":
            node["inputs"]["image_b"] = preprocess["inputs"]["images"]

    for node in prompt.values():
        class_type = node.get("class_type")
        title = str(node.get("_meta", {}).get("title", ""))
        inputs = node.setdefault("inputs", {})
        if class_type == "UNETLoader":
            node["class_type"] = "UnetLoaderGGUF"
            node["inputs"] = {"unet_name": LTX25_GGUF_MODEL}
        elif class_type == "CLIPLoader":
            node["class_type"] = "CLIPLoaderGGUF"
            node["inputs"] = {"clip_name": LTX25_TEXT_ENCODER, "type": "ltxv"}
        elif class_type == "VAELoader" and "Audio" in title:
            inputs["vae_name"] = LTX25_AUDIO_VAE
        elif class_type == "VAELoader":
            inputs["vae_name"] = LTX25_VIDEO_VAE
        elif class_type == "RandomNoise" and seed is not None:
            inputs["noise_seed"] = int(seed) + (1 if int(inputs.get("noise_seed", 42)) == 43 else 0)
            inputs["control_after_generate"] = "fixed"
        elif class_type == "LTXAddVideoICLoRAGuideAdvanced":
            inputs["strength"] = float(getattr(args, "guide_strength", 0.7)) if guide_image else 1.0
        elif class_type == "LTXVLaplacianPyramidBlend":
            inputs["mask_low_res_dilation"] = max(4, int(getattr(args, "mask_blend_dilation", 6)))

    # Keep prompt enhancement and the remote Gemma API out of the executable
    # dependency graph. The source video is already a strong semantic guide.
    for node in prompt.values():
        if node.get("class_type") != "ComfySwitchNode":
            continue
        title = str(node.get("_meta", {}).get("title", ""))
        inputs = node["inputs"]
        if "prompt source (enhanced or raw)" in title:
            inputs["switch"] = False
            inputs["on_true"] = inputs.get("on_false")
        elif "conditioning source" in title:
            inputs["switch"] = False
            inputs["on_true"] = inputs.get("on_false")

    if extra_guides:
        print("LTX 2.5 uses the reference video plus one optional start guide; additional legacy guide frames are ignored.", flush=True)
    return prune_api_prompt(prompt, args.output_node_id)


def patch_workflow(args, workflow: dict[str, Any], prepared: Path, comfy_dir: Path, output_prefix: str, prompt_text: str, negative_text: str, seed: int | None, guide_image: Path | None = None, extra_guides: "list[dict] | None" = None, auto_guide: bool = False) -> dict[str, Any]:
    # Keep support for explicitly supplied copies of Lightricks' legacy two-stage
    # 2.5 workflow. ARP's default 2.5 path now uses the same full-resolution graph
    # as 2.3 Official and changes only the model, VAE, and text encoder weights.
    if (
        getattr(args, "ltx_version", "2.3") == "2.5"
        and not is_official_outpaint_template(workflow)
    ):
        return patch_ltx25_workflow(
            args, workflow, prepared, comfy_dir, output_prefix,
            prompt_text, negative_text, seed, guide_image, extra_guides,
        )
    video_name = copy_to_comfy_input(prepared, comfy_dir, "arp_outpaint")
    prepared_info = probe_video(prepared)
    set_widget_if_node(workflow, args.load_video_node_id, args.video_widget, video_name)
    # The Dearchive author's graph caps the loader at 201 frames; ARP's prepared clip is exactly
    # one chunk, so load all of it (a longer chunk otherwise loses its tail from the IC guide).
    load_node = node_by_id(workflow, args.load_video_node_id) if args.load_video_node_id else None
    if load_node and isinstance(load_node.get("widgets_values"), dict) and "frame_load_cap" in load_node["widgets_values"]:
        load_node["widgets_values"]["frame_load_cap"] = 0

    # Guide image path: LoadImage (2004) -> ResizeImageMaskNode (5090) -> LTXVPreprocess (3336)
    # -> LTXVImgToVideoConditionOnly (3159) -> LTXAddVideoICLoRAGuide (5012) latent input.
    # When a guide image is provided, enable i2v conditioning so LTX targets the guide appearance
    # at the start of the chunk.  When there is no guide, leave the bypass True so i2v has no
    # effect and LTX generates freely.
    #
    # The prepared video is at model-safe dimensions (e.g. 1280×704), so canvas, latent node,
    # and guide images all use the same dimensions — no mismatch, no crop.
    canvas_width = int(prepared_info["width"])
    canvas_height = int(prepared_info["height"])
    if is_official_outpaint_template(workflow):
        validate_official_outpaint_workflow(workflow)
        if uses_legacy_black_outpaint(args.outpaint_lora):
            patch_legacy_black_graph(
                workflow, args, prepared, comfy_dir, canvas_width, canvas_height
            )
        else:
            patch_official_masked_graph(
                workflow,
                args,
                prepared,
                comfy_dir,
                canvas_width,
                canvas_height,
            )
        patch_video_only_sampling(workflow)
        downscale = reference_downscale_factor(args)
        if downscale > 1:
            # LTX dilates the smaller reference latent back onto the full token grid.
            unit = MODEL_SIZE_MULTIPLE * downscale
            if canvas_width % unit or canvas_height % unit:
                raise ValueError(
                    f"Half-resolution reference needs a canvas that is a multiple of {unit}px; "
                    f"this one is {canvas_width}x{canvas_height}. Turn off Half-res reference or change the target height."
                )
            set_widget(node_by_id(workflow, "5114"), "2", downscale)
    if guide_image and guide_image.exists():
        image_name = copy_guide_image_to_comfy_input(
            guide_image, comfy_dir, canvas_width, canvas_height,
            tone_lift=uses_legacy_black_outpaint(getattr(args, "outpaint_lora", "")) and not auto_guide,
        )
        # Official v0.9 uses node 5088; the legacy workflow used 5019.
        for bypass_id in ("5088", "5019"):
            try:
                bypass_node = node_by_id(workflow, bypass_id)
                bypass_node["widgets_values"] = [False]
                break
            except KeyError:
                continue
        # Apply start-guide strength to LTXVImgToVideoConditionOnly (node 3159) widget 0.
        guide_strength = getattr(args, "guide_strength", 0.7)
        try:
            i2v_node = node_by_id(workflow, "3159")
            if isinstance(i2v_node.get("widgets_values"), list) and i2v_node["widgets_values"]:
                i2v_node["widgets_values"][0] = float(guide_strength)
        except KeyError:
            pass
    else:
        image_name = copy_reference_frame_to_comfy_input(prepared, comfy_dir)
        # Keep bypass_i2v = True (default in workflow) so i2v has no effect.
        for bypass_id in ("5088", "5019"):
            try:
                bypass_node = node_by_id(workflow, bypass_id)
                bypass_node["widgets_values"] = [True]
                break
            except KeyError:
                continue

    try:
        image_node = node_by_id(workflow, "2004")
        ensure_widget_input(image_node, "image")
        set_widget(image_node, "0", image_name)
    except KeyError:
        pass

    set_widget_if_node(workflow, args.positive_node_id, args.prompt_widget, prompt_text)
    set_widget_if_node(workflow, args.negative_node_id, args.prompt_widget, negative_text)
    set_widget_if_node(workflow, args.save_node_id, args.save_prefix_widget, output_prefix)
    if seed is not None:
        set_widget_if_node(workflow, args.seed_node_id, args.seed_widget, int(seed))

    for node_id in args.extra_save_node_id:
        set_widget_if_node(workflow, node_id, args.save_prefix_widget, output_prefix)

    bypass_optional_preview_nodes(workflow)
    bypass_optional_float_to_int(workflow, prepared_info)
    bypass_optional_cleanup_audio(workflow)

    if not is_official_outpaint_template(workflow):
        try:
            latent_video_node = node_by_id(workflow, "3059")
            for input_name in ("width", "height", "length"):
                clear_input_link(workflow, "3059", input_name)
            set_widget(latent_video_node, "0", canvas_width)
            set_widget(latent_video_node, "1", canvas_height)
            set_widget(latent_video_node, "2", int(prepared_info["frames"]))
            set_widget(latent_video_node, "3", 1)
        except KeyError:
            pass

    try:
        save_node = node_by_id(workflow, args.save_node_id)
        if save_node.get("type") == "VHS_VideoCombine" and args.save_node_id != "5076":
            set_input_link(workflow, args.save_node_id, "images", 13594)
    except KeyError:
        pass

    text_node = node_by_id(workflow, "5023")
    ensure_widget_input(text_node, "text_encoder")
    ensure_widget_input(text_node, "ckpt_name")
    ensure_widget_input(text_node, "device")
    set_widget(text_node, "0", args.text_encoder)
    set_widget(text_node, "1", args.text_encoder_checkpoint)
    set_widget(text_node, "2", getattr(args, "text_encoder_device", "cpu"))

    if args.model_backend == "gguf":
        patch_lightweight_gguf(workflow, args)
    else:
        model_patches = {
            "3940": ("0", "ltx-2.3-22b-dev-fp8.safetensors"),
            "4010": ("0", "ltx-2.3-22b-dev-fp8.safetensors"),
            "5023": ("0", args.text_encoder),
            "5011": ("0", args.outpaint_lora),
            "4922": ("0", "ltxv/ltx2/ltx-2.3-22b-distilled-lora-384-1.1.safetensors"),
        }
        for node_id, (widget, value) in model_patches.items():
            try:
                set_widget(node_by_id(workflow, node_id), widget, value)
            except KeyError:
                pass

    # ARP prepares the black target canvas and guide images itself, so workflow demo resize/pad
    # nodes must not reinterpret guide geometry.
    bypass_demo_padding_node(workflow)
    bypass_conditioning_resize_nodes(workflow)

    # Clean Up uses the complete prepared clip as node 5012's video IC-LoRA guide. Keep this
    # separate from guide_strength, which controls the optional one-frame i2v guide at node 3159.
    # A value below 1 gives Dearchive room to repaint defects instead of copying them verbatim.
    source_fidelity = getattr(args, "source_fidelity", None)
    if source_fidelity is not None:
        fidelity = float(source_fidelity)
        if not 0.0 <= fidelity <= 1.0:
            raise ValueError("Source fidelity must be between 0 and 1.")
        try:
            set_widget(node_by_id(workflow, "5012"), "1", fidelity)
        except KeyError:
            pass
        # The Dearchive model card uses guidance 4.0. Keep the author's short distilled
        # sigma schedule, while restoring the guidance strength expected by the LoRA recipe.
        set_widget(node_by_id(workflow, "4828"), "0", 4.0)

    # Extra guide frames via LTXVAddGuideAdvanced — inserted after GGUF patching so the VAE
    # source is already resolved.  Each guide is chained off the previous one.
    if extra_guides:
        _patch_extra_guides(workflow, args, extra_guides, canvas_width, canvas_height, int(prepared_info.get("frames") or 0))

    prompt = workflow_to_prompt(workflow, args.output_node_id)
    # Clean Up reuses this graph patcher with its own shorter Dearchive workflow.
    # Keep this outpaint-specific memory policy out of that separate pipeline.
    if hasattr(args, "cleanup_lora"):
        return prompt
    if getattr(args, "ltx_version", "2.3") == "2.5":
        return patch_ltx25_gguf_text_encoder(prompt, args)
    return patch_ephemeral_ltx_text_encoder(prompt, args, prompt_text, negative_text)


def patch_ltx25_gguf_text_encoder(prompt: dict[str, Any], args) -> dict[str, Any]:
    """Load Gemma 4 GGUF in the full-resolution 2.3-style graph."""
    positive = prompt.get(str(args.positive_node_id))
    negative = prompt.get(str(args.negative_node_id))
    if not positive or not negative:
        return prompt
    positive_clip = positive.get("inputs", {}).get("clip")
    negative_clip = negative.get("inputs", {}).get("clip")
    if not (
        isinstance(positive_clip, list)
        and len(positive_clip) == 2
        and isinstance(negative_clip, list)
        and len(negative_clip) == 2
        and str(positive_clip[0]) == str(negative_clip[0])
    ):
        return prompt
    loader_id = str(positive_clip[0])
    if loader_id not in prompt:
        return prompt
    if not getattr(args, "cached_gguf_text_encode", False):
        # A ComfyUI started before ARP's cached GGUF encoder existed: plain loader.
        prompt[loader_id] = {
            "class_type": "CLIPLoaderGGUF",
            "inputs": {"clip_name": args.text_encoder, "type": "ltxv"},
            "_meta": {"title": "LTX 2.5 Gemma 4 text encoder (GGUF)"},
        }
        return prompt
    positive_id, negative_id = str(args.positive_node_id), str(args.negative_node_id)
    node_id = "9199"
    prompt[node_id] = {
        "class_type": "ARPLTXCachedGGUFTextEncode",
        "inputs": {
            "clip_name": args.text_encoder,
            "type": "ltxv",
            "positive": positive.get("inputs", {}).get("text", ""),
            "negative": negative.get("inputs", {}).get("text", ""),
        },
        "_meta": {"title": "LTX 2.5 Gemma 4 prompt encoding (cached)"},
    }
    for node in prompt.values():
        for input_name, value in list(node.get("inputs", {}).items()):
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in (positive_id, negative_id):
                node["inputs"][input_name] = [node_id, 0 if str(value[0]) == positive_id else 1]
    for stale in (positive_id, negative_id, loader_id):
        prompt.pop(stale, None)
    return prompt


def patch_ephemeral_ltx_text_encoder(
    prompt: dict[str, Any],
    args,
    prompt_text: str,
    negative_text: str,
) -> dict[str, Any]:
    """Replace the cached Gemma loader/encoders with one release-after-use node."""

    positive_id = str(args.positive_node_id)
    negative_id = str(args.negative_node_id)
    positive_node = prompt.get(positive_id)
    negative_node = prompt.get(negative_id)
    if not positive_node or not negative_node:
        return prompt
    if (
        positive_node.get("class_type") != "CLIPTextEncode"
        or negative_node.get("class_type") != "CLIPTextEncode"
    ):
        return prompt

    positive_clip = positive_node.get("inputs", {}).get("clip")
    negative_clip = negative_node.get("inputs", {}).get("clip")
    if not (
        isinstance(positive_clip, list)
        and len(positive_clip) == 2
        and isinstance(negative_clip, list)
        and len(negative_clip) == 2
        and str(positive_clip[0]) == str(negative_clip[0])
    ):
        return prompt
    loader_id = str(positive_clip[0])
    loader = prompt.get(loader_id)
    if not loader or loader.get("class_type") != "LTXAVTextEncoderLoader":
        return prompt

    node_id = "9199"
    prompt[node_id] = {
        "class_type": "ARPLTXEphemeralTextEncode",
        "inputs": {
            "text_encoder": args.text_encoder,
            "ckpt_name": args.text_encoder_checkpoint,
            "device": getattr(args, "text_encoder_device", "cpu"),
            "positive": prompt_text,
            "negative": negative_text,
        },
        "_meta": {"title": "ARP LTX ephemeral prompt encoding"},
    }

    for node in prompt.values():
        for input_name, value in list(node.get("inputs", {}).items()):
            if not (isinstance(value, list) and len(value) == 2):
                continue
            source_id = str(value[0])
            if source_id == positive_id:
                node["inputs"][input_name] = [node_id, 0]
            elif source_id == negative_id:
                node["inputs"][input_name] = [node_id, 1]

    prompt.pop(positive_id, None)
    prompt.pop(negative_id, None)
    prompt.pop(loader_id, None)
    return prompt


def chunk_manifest_guide_digests(chunk_manifest: Path) -> dict[str, str | None]:
    """Content digest of every guide image the chunk manifest names, keyed by its path."""
    with chunk_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    digests: dict[str, str | None] = {}
    for row in rows:
        for guide in _guide_frames_from_row(row):
            image = str(guide.get("image") or "").strip()
            if not image or image in digests:
                continue
            path = Path(image) if Path(image).is_absolute() else ROOT / image
            digests[image] = file_fingerprint(path)["sha256"] if path.is_file() else None
    return dict(sorted(digests.items()))


def raw_signature(args, workflow_path: Path, prepared: Path, seed: int | None = None, prompt_suffix: str = "", negative_suffix: str = "", guide_image: Path | None = None, extra_guides: "list[dict] | None" = None, auto_guide: bool = False, chunk_manifest: Path | None = None) -> dict[str, Any]:
    prompt_text = combine_prompt(args.prompt, prompt_suffix)
    negative_text = combine_prompt(args.negative_prompt, negative_suffix)
    signature = {
        "version": 45,
        "tool": "outpaint_video.py/raw_comfy",
        "prepared": root_relative(prepared),
        "prepared_fingerprint": file_fingerprint(prepared),
        "workflow": root_relative(workflow_path),
        "workflow_fingerprint": file_fingerprint(workflow_path),
        "target_aspect": args.target_aspect,
        "delivery_target_height": args.target_height,
        "model_size_multiple": MODEL_SIZE_MULTIPLE,
        "outpaint_all_black_regions": bool(getattr(args, "outpaint_all_black_regions", False)),
        "black_mask_threshold": int(getattr(args, "black_mask_threshold", 12)),
        "custom_mask": root_relative(Path(args.custom_mask)) if getattr(args, "custom_mask", None) else "",
        "custom_mask_fingerprint": file_fingerprint(Path(args.custom_mask)) if getattr(args, "custom_mask", None) and Path(args.custom_mask).is_file() else None,
        "prompt": prompt_text,
        "prompt_suffix": prompt_suffix,
        "negative_suffix": negative_suffix,
        "guide_image": root_relative(guide_image) if guide_image else "",
        "guide_fingerprint": file_fingerprint(guide_image) if guide_image and guide_image.exists() else None,
        "guide_strength": getattr(args, "guide_strength", 0.7),
        "extra_guides": [
            {
                "frame_idx": g["frame_idx"],
                "strength": g["strength"],
                "image": root_relative(g["image"]),
                # Guides regenerated at a stable path (qwen/seed guides) must invalidate the
                # chunk; the path alone does not change.
                "image_fingerprint": file_fingerprint(g["image"]),
            }
            for g in (extra_guides or [])
        ],
        "guide_via_i2v_conditioning": bool(guide_image),
        "auto_guide_from_previous_chunk": auto_guide,
        # Only chunks that fed a user guide to Oumoumad changed when guides started being lifted.
        **(
            {"legacy_guide_tone_lift": True}
            if uses_legacy_black_outpaint(args.outpaint_lora) and ((guide_image and not auto_guide) or extra_guides)
            else {}
        ),
        "seed": seed,
        "negative_prompt": negative_text,
        "load_video_node_id": args.load_video_node_id,
        "save_node_id": args.save_node_id,
        "extra_save_node_id": args.extra_save_node_id,
        "output_node_id": args.output_node_id,
        "model_backend": args.model_backend,
        "ltx_version": getattr(args, "ltx_version", "2.3"),
        "generation_fps": getattr(args, "generation_fps", "source"),
        "intermediate_profile": getattr(args, "intermediate_profile", "high"),
        "gguf_model": LTX25_GGUF_MODEL if getattr(args, "ltx_version", "2.3") == "2.5" else getattr(args, "gguf_model", ""),
        "video_vae": LTX25_VIDEO_VAE if getattr(args, "ltx_version", "2.3") == "2.5" else getattr(args, "video_vae", ""),
        "text_encoder": LTX25_TEXT_ENCODER if getattr(args, "ltx_version", "2.3") == "2.5" else getattr(args, "text_encoder", ""),
        "audio_vae": LTX25_AUDIO_VAE if getattr(args, "ltx_version", "2.3") == "2.5" else getattr(args, "audio_vae_checkpoint", ""),
        "latent_upscaler": LTX25_LATENT_UPSCALER if getattr(args, "ltx_version", "2.3") == "2.5" else "",
        "outpaint_lora": args.outpaint_lora,
        "text_encoder_device": getattr(args, "text_encoder_device", "cpu"),
        "outpaint_pipeline": (
            "ltx25_official_two_stage_24fps_v2"
            if getattr(args, "ltx25_two_stage", False)
            else (
                "ltx25_official_single_pass_fullres_v1"
                if getattr(args, "ltx_version", "2.3") == "2.5"
                else "crop_first_pillarbox_letterbox_video_only_v1"
            )
        ),
        "ltx_runtime_adapter": getattr(args, "ltx_runtime_adapter", "unchecked"),
        "ltx_workflow_adapter": (
            "official_ltx25_subgraph_v2"
            if getattr(args, "ltx25_two_stage", False)
            else (
                "official_ltx23_fullres_graph_ltx25_models_v1"
                if getattr(args, "ltx_version", "2.3") == "2.5"
                else LTX_WORKFLOW_ADAPTER
            )
        ),
        "generation_mask_overlap": int(getattr(args, "generation_mask_overlap", 8)),
        "mask_blend_dilation": int(getattr(args, "mask_blend_dilation", 2)),
        "chunk_seconds": args.chunk_seconds,
        "overlap_frames": args.overlap_frames,
        "default_offset_x": int(getattr(args, "offset_x", 0)),
        "default_offset_y": int(getattr(args, "offset_y", 0)),
        "chunk_manifest": root_relative(chunk_manifest) if chunk_manifest else "",
        "chunk_manifest_fingerprint": file_fingerprint(chunk_manifest) if chunk_manifest and chunk_manifest.exists() else None,
    }
    if chunk_manifest and chunk_manifest.exists():
        # A guide replaced by a new image at the same path leaves the manifest text unchanged,
        # so the whole-run signature must also cover what the guides contain.
        guide_digests = chunk_manifest_guide_digests(chunk_manifest)
        if guide_digests:
            signature["chunk_guide_digests"] = guide_digests
    # LTX speed options that change the render. Recorded only when on, so renders made
    # before they existed stay valid. The int8 attention kernel is deliberately absent:
    # it matches PyTorch attention to ~1e-4 and should not re-render finished chunks.
    if reference_downscale_factor(args) > 1:
        signature["reference_downscale_factor"] = reference_downscale_factor(args)
    if uses_frozen_reference(args):
        signature["frozen_reference"] = "one_way_cached_v1"
    if uses_wan_vace(args):
        # Wan builds its graph in code: no LTX template, node IDs or LTX weights take part.
        signature.update({
            "workflow": "",
            "workflow_fingerprint": None,
            "load_video_node_id": "",
            "save_node_id": "",
            "extra_save_node_id": [],
            "output_node_id": wan.WAN_OUTPUT_NODE_ID,
            "model_backend": "gguf",
            "ltx_version": "",
            "generation_fps": "source",
            "gguf_model": WAN_VACE_GGUF_MODEL,
            "video_vae": WAN_VAE,
            "text_encoder": WAN_TEXT_ENCODER,
            "audio_vae": "",
            "latent_upscaler": "",
            "outpaint_lora": WAN_DISTILL_LORA,
            "text_encoder_device": "default",
            "outpaint_pipeline": "wan21_vace14b_chunked_v2",
            "ltx_runtime_adapter": "",
            "ltx_workflow_adapter": "",
            "wan_vace": wan_settings(args).signature(),
            "wan_shot_detection": wan_shot_detection_settings(args),
        })
    if uses_h3(args):
        signature.update({
            "workflow": "",
            "workflow_fingerprint": None,
            "load_video_node_id": "",
            "save_node_id": "",
            "extra_save_node_id": [],
            "output_node_id": h3.H3_OUTPUT_NODE_ID,
            "model_backend": "gguf",
            "ltx_version": "",
            "generation_fps": "source",
            "gguf_model": H3_DIFFUSION_GGUF,
            "video_vae": H3_VIDEO_VAE,
            "text_encoder": H3_TEXT_ENCODER_GGUF,
            "audio_vae": "",
            "latent_upscaler": "",
            "outpaint_lora": H3_PDD_ACC if getattr(args, "h3_pdd", False) else "",
            "text_encoder_device": "default",
            "outpaint_pipeline": "minimax_h3_fun_inpaint_v1",
            "ltx_runtime_adapter": "",
            "ltx_workflow_adapter": "",
            "minimax_h3": h3_settings(args).signature(),
            "wan_shot_detection": wan_shot_detection_settings(args),
        })
    return signature


def newest_output(files: list[Path]) -> Path:
    videos = {".mp4", ".mov", ".mkv", ".webm"}
    return newest_comfy_output(files, videos if any(path.suffix.lower() in videos for path in files) else None, "output file")


def black_margin_warning(video: Path, sample_frame: int = 20, side_fraction: float = 0.125) -> str:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return ""
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(sample_frame, max(0, frame_count - 1))))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return ""

    height, width = frame.shape[:2]
    side_width = max(1, int(width * side_fraction))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    left_black = float((gray[:, :side_width] < 16).mean())
    right_black = float((gray[:, -side_width:] < 16).mean())
    if left_black > 0.9 and right_black > 0.9:
        return (
            f"Warning: {video.name} still has mostly black side margins after Comfy "
            f"(left {left_black:.0%}, right {right_black:.0%} below luma 16). "
            "The LTX outpaint job appears to have preserved the padding instead of filling it."
        )
    return ""


def chunk_ranges(prepared: Path, chunk_seconds: float, overlap_frames: int) -> list[tuple[int, int, int]]:
    info = probe_video(prepared)
    total_frames = int(info["frames"])
    if chunk_seconds <= 0 or total_frames <= 0:
        return [(0, 0, total_frames)]
    chunk_frames = ltx_valid_frame_count(chunk_seconds, float(info["fps"]))
    if chunk_frames >= total_frames:
        return [(0, 0, total_frames)]
    overlap = max(0, min(int(overlap_frames), chunk_frames - 1))
    step = max(1, chunk_frames - overlap)
    ranges: list[tuple[int, int, int]] = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + chunk_frames)
        if end == total_frames:
            start = valid_final_chunk_start(total_frames, start, ranges)
        ranges.append((len(ranges), start, end))
        if end >= total_frames:
            break
        start += step
    return ranges


def ltx_padded_frame_count(frame_count: int) -> int:
    """Round a real frame count upward to the next valid LTX length (8n + 1)."""
    requested = max(1, int(frame_count))
    return ((requested - 1 + 7) // 8) * 8 + 1


def combine_prompt(prompt: str, suffix: str) -> str:
    base = (prompt or "").strip()
    extra = (suffix or "").strip()
    if not base:
        return extra
    if not extra:
        return base
    separator = " " if base.endswith((".", "!", "?", ":")) else ". "
    return f"{base}{separator}{extra}"


def default_chunk_manifest(source: Path, aspect: str, width: int, height: int, args) -> Path:
    crop, black = _crop_black(args)
    # Chunk rows and guide-frame paths are authored project data, not a render cache. Keep one
    # plan across every LTX backend; raw/prepared chunk directories remain model-specific.
    return ROOT / "manifests" / "outpaint_chunks" / aid.outpaint_name(source.name, aspect, width, height, crop, black, "chunks", "csv")


def legacy_ltx25_chunk_manifest(source: Path, aspect: str, width: int, height: int, args) -> Path:
    crop, black = _crop_black(args)
    return ROOT / "manifests" / "outpaint_chunks" / aid.outpaint_name(
        source.name, aspect, width, height, crop, black, "chunks25", "csv"
    )


def migrate_legacy_chunk_manifest(path: Path, source: Path, aspect: str, width: int, height: int, args) -> None:
    """Promote a pre-v1.0 LTX 2.5-only plan without deleting the original."""
    if path.exists():
        return
    legacy = legacy_ltx25_chunk_manifest(source, aspect, width, height, args)
    if not legacy.exists() or legacy == path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy, path)
    print(
        f"Recovered chunk settings and guide frames from legacy LTX 2.5 manifest: {legacy}",
        flush=True,
    )


def read_chunk_manifest(path: Path) -> dict[int, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            if not row.get("chunk_index", "").isdigit():
                continue
            # Migrate old field names written before the anchor→guide rename.
            if "anchor_image" in row and "guide_image" not in row:
                row["guide_image"] = row.get("anchor_image", "")
            rows[int(row["chunk_index"])] = row
        return rows


def auto_start_guide_enabled(row: dict[str, str]) -> bool:
    value = str(row.get("auto_start_guide", "")).strip().lower()
    return value not in {"0", "false", "no", "off"}


def chunk_offset_mode(row: dict[str, str]) -> str:
    mode = str(row.get("offset_mode", "")).strip().lower()
    if mode in {"inherit", "custom"}:
        return mode
    try:
        has_legacy_offset = bool(int(float(row.get("offset_x", "0") or 0)) or int(float(row.get("offset_y", "0") or 0)))
    except ValueError:
        has_legacy_offset = False
    return "custom" if has_legacy_offset else "inherit"


def resolve_chunk_offsets(row: dict[str, str], default_x: int = 0, default_y: int = 0) -> tuple[str, int, int]:
    mode = chunk_offset_mode(row)
    if mode == "inherit":
        return mode, int(default_x), int(default_y)
    try:
        offset_x = int(float(row.get("offset_x", "0") or 0))
        offset_y = int(float(row.get("offset_y", "0") or 0))
    except ValueError:
        offset_x = offset_y = 0
    return mode, offset_x, offset_y


def write_chunk_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "chunk_index",
        "start_frame",
        "end_frame",
        "start_seconds",
        "end_seconds",
        "custom_seconds",
        "offset_mode",
        "offset_x",
        "offset_y",
        "seed",
        "prompt_suffix",
        "negative_suffix",
        "guide_image",
        "guide_strength",
        "guide_end_image",
        "guide_end_strength",
        "guide_frames",
        "auto_start_guide",
        "anchor_image",
        "anchor_position",
        "anchor_seconds",
        "prepared_path",
        "raw_path",
    ]
    import io as _io
    buf = _io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    text = buf.getvalue()
    if path.exists():
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                if handle.read() == text:
                    return
        except OSError:
            pass
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def chunk_ranges_from_manifest(total_frames: int, fps: float, default_seconds: float, overlap_frames: int, existing: dict[int, dict[str, str]], max_frames: int = 0) -> list[tuple[int, int, int]]:
    return chunk_plan.chunk_ranges(total_frames, fps, default_seconds, overlap_frames, existing, max_frames)


def masked_pass_settings(args) -> "wan.WanSettings | h3.H3Settings":
    return h3_settings(args) if uses_h3(args) else wan_settings(args)


def max_chunk_frames(args, width: int, height: int) -> int:
    """Longest chunk the chosen model renders in one pass (0 = no limit)."""
    return masked_pass_settings(args).pass_frames(width, height) if uses_masked_pass(args) else 0


def chunk_overlap_frames(args) -> int:
    """Wan and H3 continue each chunk from the previous chunk's overlap frames, so they must
    hold a full pass's worth of context however low the Overlap setting is."""
    overlap = int(args.overlap_frames)
    return max(overlap, int(masked_pass_settings(args).context_frames)) if uses_masked_pass(args) else overlap


def sync_chunk_manifest(path: Path, ranges: list[tuple[int, int, int]], fps: float, chunk_dir: Path, default_seed: int, default_offset_x: int = 0, default_offset_y: int = 0) -> dict[int, dict[str, str]]:
    stored = read_chunk_manifest(path)
    existing = chunk_plan.remap_chunk_rows(stored, ranges)
    if existing is not stored:
        print("Chunk layout changed; guide frames were moved to the chunks that now contain them.", flush=True)
    rows: list[dict[str, str]] = []
    for chunk_index, start_frame, end_frame in ranges:
        row = dict(existing.get(chunk_index, {}))
        offset_mode, offset_x, offset_y = resolve_chunk_offsets(row, default_offset_x, default_offset_y)
        offset_slug = "" if not (offset_x or offset_y) else f"_ox{offset_x:+d}_oy{offset_y:+d}"
        row.update(
            {
                "chunk_index": str(chunk_index),
                "start_frame": str(start_frame),
                "end_frame": str(end_frame),
                "start_seconds": f"{start_frame / fps:.6f}",
                "end_seconds": f"{end_frame / fps:.6f}",
                "prepared_path": root_relative(chunk_dir / f"prepared_{chunk_index:04d}_{start_frame:06d}_{end_frame:06d}{offset_slug}.mkv"),
                "raw_path": root_relative(chunk_dir / f"raw_{chunk_index:04d}_{start_frame:06d}_{end_frame:06d}{offset_slug}.mkv"),
            }
        )
        row["offset_mode"] = offset_mode
        row["offset_x"] = str(offset_x)
        row["offset_y"] = str(offset_y)
        if not row.get("seed"):
            row["seed"] = str(default_seed + chunk_index)
        row.setdefault("prompt_suffix", "")
        row.setdefault("negative_suffix", "")
        row.setdefault("guide_image", "")
        row.setdefault("custom_seconds", "")
        row.setdefault("auto_start_guide", "true")
        rows.append(row)
    write_chunk_manifest(path, rows)
    return {int(row["chunk_index"]): row for row in rows}


_guide_frames_from_row = chunk_plan.guide_frames_from_row


def select_chunk_guides(guide_frames_list: "list[dict]", chunk_index: int, chunk_frames: int) -> "tuple[Path | None, float | None, list[dict]]":
    """Split a chunk's guide_frames into the frame-0 i2v guide and extra guide frames.

    Returns (explicit_guide, explicit_strength, extra_guides); explicit_strength is None
    when there is no frame-0 guide.  Every skipped guide prints a warning so dropped
    guides are always visible in the render log: guides with no image set, a missing
    image file, a position outside the chunk, or a duplicate frame-0 entry.
    """
    explicit_guide: Path | None = None
    explicit_strength: float | None = None
    extra_guides: list[dict] = []
    for gf in guide_frames_list:
        fidx = int(gf.get("frame_idx", 0))
        if not gf.get("image"):
            print(f"Warning: chunk {chunk_index + 1} guide (frame_idx={fidx}) has no image set; skipping it.", flush=True)
            continue
        img_path = resolve_path(gf.get("image", ""))
        if not img_path.exists():
            print(f"Warning: chunk {chunk_index + 1} guide image (frame_idx={fidx}) not found, ignoring: {img_path}", flush=True)
            continue
        if chunk_frames > 0 and not (-chunk_frames <= fidx < chunk_frames):
            print(f"Warning: chunk {chunk_index + 1} guide frame_idx={fidx} is outside the chunk (frames 0-{chunk_frames - 1}); skipping it. Re-position it after changing chunk lengths.", flush=True)
            continue
        if fidx == 0:
            if explicit_guide is not None:
                print(f"Warning: chunk {chunk_index + 1} has more than one frame-0 guide; keeping the first and skipping the rest.", flush=True)
                continue
            explicit_guide = img_path
            explicit_strength = float(gf.get("strength", 0.7))
        else:
            extra_guides.append({"frame_idx": fidx, "strength": float(gf.get("strength", 1.0)), "image": img_path})
    return explicit_guide, explicit_strength, extra_guides


def _occupied_guide_frame_idxs(rows: dict[int, dict[str, str]]) -> dict[int, set[int]]:
    occupied: dict[int, set[int]] = {}
    for chunk_index, row in rows.items():
        for guide in _guide_frames_from_row(row):
            if not guide.get("image"):
                continue
            try:
                occupied.setdefault(chunk_index, set()).add(int(guide.get("frame_idx", 0)))
            except (TypeError, ValueError):
                continue
    return occupied


def apply_qwen_seed_guides(args, prepared: Path, ranges: list[tuple[int, int, int]], chunk_manifest: Path) -> dict[int, dict[str, str]]:
    """Generate Qwen guide frames at shot changes and merge them into the chunk manifest.

    Existing guide images are preserved, including previous seed guides and user edits.
    Seed generation only fills missing shot-boundary positions.
    """
    rows = read_chunk_manifest(chunk_manifest)
    occupied = _occupied_guide_frame_idxs(rows)
    comfy_output_root = resolve_path(args.comfy_output_root) if args.comfy_output_root else resolve_path(args.comfy_dir) / "output"
    qwen_args = {
        "workflow": args.qwen_workflow,
        "masked_workflow": args.qwen_masked_workflow,
        "comfy_url": args.comfy_url,
        "comfy_dir": str(resolve_path(args.comfy_dir)),
        "comfy_output_root": str(comfy_output_root),
        "model_backend": args.qwen_model_backend,
        "gguf_model": args.qwen_gguf_model,
        "prompt": args.qwen_prompt,
        "load_image_node_id": args.qwen_load_image_node_id,
        "save_node_id": args.qwen_save_node_id,
    }
    print(f"Seeding Qwen guide frames at shot changes (prompt: {json.dumps(args.qwen_prompt)})...", flush=True)
    seeded = seed_guides(
        prepared, ranges, safe_stem(chunk_manifest.stem), qwen_args,
        sample_seconds=args.seed_sample_seconds,
        shot_threshold=args.seed_shot_threshold,
        min_shot_seconds=args.seed_min_shot_seconds,
        start_strength=getattr(args, "guide_strength", 0.7),
        force=args.force,
        occupied_frame_idxs=occupied,
    )
    for chunk_index, guides in seeded.items():
        row = rows.get(chunk_index)
        if row is None:
            continue
        existing = _guide_frames_from_row(row)
        existing_frame_idxs = {int(g.get("frame_idx", 0)) for g in existing if isinstance(g, dict) and g.get("image")}
        merged = existing + [g for g in guides if int(g.get("frame_idx", 0)) not in existing_frame_idxs]
        merged.sort(key=lambda g: int(g.get("frame_idx", 0)))
        row["guide_frames"] = json.dumps(merged)
        rows[chunk_index] = row
    write_chunk_manifest(chunk_manifest, [rows[key] for key in sorted(rows)])
    return read_chunk_manifest(chunk_manifest)


def split_chunk(ffmpeg: str, prepared: Path, chunk_path: Path, start_frame: int, end_frame: int, fps: float, force: bool, offset_x: int = 0, offset_y: int = 0, prepared_fingerprint: dict[str, Any] | None = None, intermediate_profile: str = "high") -> None:
    real_frames = max(1, end_frame - start_frame)
    generation_frames = ltx_padded_frame_count(real_frames)
    padding_frames = generation_frames - real_frames
    has_audio = video_has_audio(ffmpeg, prepared)
    if chunk_path.exists() and not force and (prepared_fingerprint is None or split_matches_source(chunk_path, prepared_fingerprint)):
        cached_frames = int(probe_video(chunk_path).get("frames") or 0)
        if cached_frames == generation_frames and (not has_audio or video_has_audio(ffmpeg, chunk_path)):
            return
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    partial = chunk_path.with_suffix(chunk_path.suffix + ".partial" + chunk_path.suffix)
    trim = f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=N/({fps:.8f}*TB),fps={fps:.8f},setsar=1"
    if padding_frames:
        trim += f",tpad=stop_mode=clone:stop={padding_frames},trim=end_frame={generation_frames}"
        print(
            f"Pad outpaint chunk frames {start_frame}-{end_frame}: {real_frames} real + "
            f"{padding_frames} repeated final frame(s) = {generation_frames} (LTX 8n+1)",
            flush=True,
        )
    if offset_x or offset_y:
        info = probe_video(prepared)
        width = int(info["width"])
        height = int(info["height"])
        pad_width = width + abs(int(offset_x))
        pad_height = height + abs(int(offset_y))
        pad_x = max(0, int(offset_x))
        pad_y = max(0, int(offset_y))
        crop_x = max(0, -int(offset_x))
        crop_y = max(0, -int(offset_y))
        vf = (
            f"{trim},"
            f"pad={pad_width}:{pad_height}:{pad_x}:{pad_y}:black,"
            f"crop={width}:{height}:{crop_x}:{crop_y},setsar=1"
        )
    else:
        vf = trim
    command = [ffmpeg, "-y", "-i", str(prepared)]
    if has_audio:
        start_seconds = start_frame / fps
        end_seconds = end_frame / fps
        audio_filter = f"atrim=start={start_seconds:.8f}:end={end_seconds:.8f},asetpts=PTS-STARTPTS"
        if padding_frames:
            audio_filter += (
                f",apad=pad_dur={padding_frames / fps:.8f},"
                f"atrim=duration={generation_frames / fps:.8f}"
            )
        filters = f"[0:v]{vf}[v];[0:a:0]{audio_filter}[a]"
        command.extend(["-filter_complex", filters, "-map", "[v]", "-map", "[a]"])
    else:
        command.extend(["-vf", vf, "-an"])
    # AAC packet boundaries can end just before the last video timestamp.  Using
    # -shortest here used to turn a valid 49-frame LTX chunk into 48 frames, which
    # the temporal VAE then rounded down to 41.  Pin the video frame count and let
    # the already-trimmed audio stream carry its normal encoder padding instead.
    command.extend([
        "-frames:v", str(generation_frames),
        "-r", f"{fps:.8f}", "-fps_mode", "cfr",
        *intermediate_codec_args(intermediate_profile, fast=True),
    ])
    if has_audio:
        command.extend(intermediate_audio_codec_args(intermediate_profile, bitrate="192k"))
    command.extend(container_args(str(partial), intermediate_profile))
    command.append(str(partial))
    subprocess.run(command, check=True)
    replace_unless_identical(partial, chunk_path, f"Prepared chunk {chunk_path.name}")
    if prepared_fingerprint is not None:
        write_split_sidecar(chunk_path, prepared, prepared_fingerprint)
        sidecar = split_sidecar_path(chunk_path)
        split_data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        split_data["offset_x"] = int(offset_x)
        split_data["offset_y"] = int(offset_y)
        sidecar.write_text(json.dumps(split_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def overlap_context_before_anchor(overlap_frames: int, anchor_seconds: str, fps: float, total_frames: int) -> int:
    try:
        anchor_frame = int(float(anchor_seconds or 0.0) * fps)
    except ValueError:
        anchor_frame = overlap_frames
    return max(0, min(int(overlap_frames), int(total_frames), anchor_frame))


def inject_overlap_context(ffmpeg: str, chunk: Path, previous_raw: Path, context_frames: int, fps: float, force: bool) -> Path:
    if context_frames <= 0 or not previous_raw.exists():
        return chunk
    output = chunk.with_name(f"{chunk.stem}_with_context{chunk.suffix}")
    if output.exists() and not force:
        return output

    chunk_info = probe_video(chunk)
    previous_info = probe_video(previous_raw)
    chunk_size = (int(chunk_info["width"]), int(chunk_info["height"]))
    previous_size = (int(previous_info["width"]), int(previous_info["height"]))
    if chunk_size != previous_size:
        raise RuntimeError(
            f"Outpaint chunk overlap geometry changed from {previous_size[0]}x{previous_size[1]} "
            f"to {chunk_size[0]}x{chunk_size[1]}; the working canvas should stay constant."
        )

    previous_frames = int(previous_info["frames"])
    start = max(0, previous_frames - int(context_frames) - 1)
    partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
    vf = (
        f"[0:v]trim=start_frame={start}:end_frame={previous_frames},setpts=N/({fps:.8f}*TB)[ctx];"
        f"[1:v]trim=start_frame=1,setpts=N/({fps:.8f}*TB)[new];"
        f"[ctx][new]concat=n=2:v=1:a=0,fps={fps:.8f},setsar=1[v]"
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(previous_raw),
            "-i",
            str(chunk),
            "-filter_complex",
            vf,
            "-map",
            "[v]",
            "-an",
            "-r",
            f"{fps:.8f}",
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "veryfast",
            str(partial),
        ],
        check=True,
    )
    replace_with_retry(partial, output, f"Overlap context chunk {output.name}")
    return output




def _cut_in_overlap(ffmpeg: str, chunk: Path, overlap: int) -> int | None:
    """Index (1..overlap-1) of a hard cut in the first ``overlap`` frames of ``chunk``, else None."""
    import numpy as np

    w, h = 96, 54
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(chunk), "-frames:v", str(overlap), "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    count = len(proc.stdout) // (w * h)
    if count < 3:
        return None
    # Only the source rectangle matters for a cut, but the full frame is fine at this size.
    frames = np.frombuffer(proc.stdout[: count * w * h], np.uint8).reshape(count, h, w).astype(np.float32)
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    best = int(np.argmax(diffs))
    others = np.delete(diffs, best)
    baseline = float(np.median(others)) if others.size else 0.0
    # A cut is one change far above every other one in the overlap. Fast action right before a cut (someone lunging
    # at the camera, ~11 per frame, then a 33 cut) keeps the median high, so a jump 2.5x the largest other change counts too.
    runner_up = float(others.max()) if others.size else 0.0
    if diffs[best] >= 18.0 and (diffs[best] >= 6.0 * max(baseline, 1.0) or diffs[best] >= 2.5 * max(runner_up, 1.0)):
        return best + 1
    return None


def _cut_source(chunk: Path) -> Path:
    """Where to look for a cut in ``chunk``'s overlap: its prepared input (the original frames) when it sits beside the
    render. LTX can smear a render's first frames while it settles from the previous shot, which hides the cut there,
    and the stitch then dissolved those smeared frames in before the cut."""
    if chunk.name.startswith("raw_"):
        prepared = chunk.with_name("prepared_" + chunk.stem[len("raw_"):] + ".mkv")
        if prepared.exists():
            return prepared
    return chunk


def _same_codec_as_pieces(ffmpeg: str, source: Path, intermediate_profile: str) -> bool:
    """True when ``source`` is already in the codec that stitch pieces are encoded with."""
    args = intermediate_codec_args(intermediate_profile, fast=True)
    wanted = args[args.index("-c:v") + 1] if "-c:v" in args else ""
    wanted = {"libvpx-vp9": "vp9"}.get(wanted, wanted)
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(source)], capture_output=True, text=True, errors="replace")
    match = re.search(r"Video: (\w+)", probe.stderr)
    return bool(match) and match.group(1) == wanted


def _format_filter(pix_fmt: str) -> str:
    return f",format={pix_fmt}" if pix_fmt else ""


def make_piece(ffmpeg: str, source: Path, target: Path, start_frame: int, frame_count: int, fps: float, intermediate_profile: str = "high", pix_fmt: str = "") -> None:
    # A piece from the start of its chunk (the first chunk, or a whole one-chunk clip) only cuts
    # the end, so its packets are copied; a later start needs a keyframe there, hence an encode.
    # Copying is only safe when the chunk already uses the pieces' codec: ComfyUI renders are
    # H.264 for the lossy profiles while re-encoded pieces are VP9, and the concat join cannot
    # switch decoders mid-stream (it failed with "Invalid data" after the first piece).
    # ``pix_fmt`` asks for an encode in that format: FFV1 pieces that will be joined to others must
    # all come from the same encoder settings, and a ComfyUI render's differ from ours (issue #76).
    if not pix_fmt and start_frame == 0 and _same_codec_as_pieces(ffmpeg, source, intermediate_profile) and copy_head(ffmpeg, source, target, frame_count, container_args(str(target), intermediate_profile)):
        return
    vf = f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count},setpts=N/({fps:.8f}*TB),fps={fps:.8f},setsar=1{_format_filter(pix_fmt)}"
    subprocess.run([ffmpeg, "-y", "-i", str(source), "-vf", vf, "-an", "-r", f"{fps:.8f}", "-fps_mode", "cfr", *intermediate_codec_args(intermediate_profile, fast=True), *container_args(str(target), intermediate_profile), str(target)], check=True)


def make_gap_piece(ffmpeg: str, source: Path, target: Path, frame_count: int, fps: float, intermediate_profile: str = "high", pix_fmt: str = "") -> None:
    if frame_count <= 0:
        return
    info = probe_video(source)
    last = max(0, int(info["frames"]) - 1)
    duration = frame_count / fps
    vf = f"trim=start_frame={last}:end_frame={last + 1},setpts=N/({fps:.8f}*TB),tpad=stop_mode=clone:stop_duration={duration:.8f},trim=end_frame={frame_count},fps={fps:.8f},setsar=1{_format_filter(pix_fmt)}"
    subprocess.run([ffmpeg, "-y", "-i", str(source), "-vf", vf, "-an", "-r", f"{fps:.8f}", "-fps_mode", "cfr", *intermediate_codec_args(intermediate_profile, fast=True), *container_args(str(target), intermediate_profile), str(target)], check=True)


def make_crossfade_piece(ffmpeg: str, first: Path, first_start: int, second: Path, frame_count: int, target: Path, fps: float, intermediate_profile: str = "high", pix_fmt: str = "") -> None:
    """``frame_count`` frames dissolving linearly from ``first`` (from ``first_start``) into ``second`` (from 0)."""
    # RGB renders are blended as RGB, so a lossless dissolve never goes through YUV and back.
    blend_format = ("gbrp12le" if is_rgb(pix_fmt) else "yuv444p12le") if pix_fmt else "yuv444p10le"
    graph = (
        f"[0:v]trim=start_frame={first_start}:end_frame={first_start + frame_count},setpts=N/({fps:.8f}*TB),format={blend_format}[a];"
        f"[1:v]trim=start_frame=0:end_frame={frame_count},setpts=N/({fps:.8f}*TB),format={blend_format}[b];"
        f"[a][b]blend=all_expr='A*(1-(N+0.5)/{frame_count})+B*((N+0.5)/{frame_count})',fps={fps:.8f},setsar=1{_format_filter(pix_fmt)}[v]"
    )
    subprocess.run([ffmpeg, "-y", "-i", str(first), "-i", str(second), "-filter_complex", graph, "-map", "[v]", "-an", "-frames:v", str(frame_count), "-r", f"{fps:.8f}", "-fps_mode", "cfr", *intermediate_codec_args(intermediate_profile, fast=True), *container_args(str(target), intermediate_profile), str(target)], check=True)


def stitch_chunks(ffmpeg: str, chunks: list[Path], ranges: list[tuple[int, int, int]], output: Path, fps: float, force: bool, intermediate_profile: str = "high") -> None:
    if output.exists() and not force:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if not chunks:
        raise RuntimeError("No outpaint chunks were produced.")
    if len(chunks) != len(ranges):
        raise RuntimeError(f"Chunk/range mismatch: {len(chunks)} chunks for {len(ranges)} ranges.")
    total_frames = ranges[-1][2]
    lossless = canonical_profile(intermediate_profile) == "lossless"
    # Joined FFV1 pieces share the first one's header, so every piece is encoded in one format. A
    # single chunk that covers the whole clip is joined to nothing and keeps its packets as they are.
    piece_format = ""
    if lossless and (len(chunks) > 1 or int(probe_video(chunks[0])["frames"]) < total_frames):
        piece_format = common_pix_fmt([stream_format(ffmpeg, chunk)[4] for chunk in chunks])
    with tempfile.TemporaryDirectory(prefix="arp_stitch_") as tmp_text:
        tmp = Path(tmp_text)
        list_file = tmp / "chunks.txt"
        piece_paths: list[Path] = []
        cursor = 0
        previous_piece: Path | None = None
        for index, (chunk, (_chunk_index, start_frame, end_frame)) in enumerate(zip(chunks, ranges)):
            raw_frames = int(probe_video(chunk)["frames"])
            expected_frames = end_frame - start_frame
            print(f"Stitch chunk {index + 1}/{len(chunks)}: source frames {start_frame}-{end_frame}, expected {expected_frames}, got {raw_frames}", flush=True)
            if cursor < start_frame:
                gap = start_frame - cursor
                print(f"Outpaint chunk gap before chunk {index + 1}: filling {gap} frame(s) by holding the previous frame. Increase overlap to at least {gap + 1} to avoid this.", flush=True)
                if previous_piece is None:
                    raise RuntimeError(f"First outpaint chunk starts after frame 0: {start_frame}")
                gap_piece = tmp / f"gap_{index:04d}_{cursor:06d}_{start_frame:06d}.mkv"
                make_gap_piece(ffmpeg, previous_piece, gap_piece, gap, fps, intermediate_profile, piece_format)
                piece_paths.append(gap_piece)
                previous_piece = gap_piece
                cursor = start_frame
            trim_start = max(0, cursor - start_frame)
            needed = max(0, min(end_frame, total_frames) - cursor)
            crossfade: tuple[Path, int, int] | None = None
            if index + 1 < len(chunks):
                # A hard cut inside the overlap: hand over to the next chunk on the cut itself.
                # Otherwise the first frames of the new shot keep this chunk's margins, which were
                # painted for the old shot, and the margins visibly jump a few frames after the cut.
                next_start = ranges[index + 1][1]
                overlap = min(end_frame, total_frames) - next_start
                if overlap > 1 and next_start >= cursor:
                    cut = _cut_in_overlap(ffmpeg, _cut_source(chunks[index + 1]), overlap)
                    if cut is not None and next_start + cut > cursor:
                        print(f"Stitch chunk {index + 1}: source cut at frame {next_start + cut} inside the overlap; switching to chunk {index + 2} there", flush=True)
                        needed = min(needed, next_start + cut - cursor)
                    elif cut is None and overlap >= 4 and raw_frames >= (next_start - start_frame) + overlap:
                        # No cut: crossfade the two renders over the overlap instead of switching on
                        # one frame, so a background that the next chunk paints slightly differently
                        # dissolves over a third of a second rather than jumping.
                        needed = min(needed, next_start - cursor)
                        crossfade = (chunks[index + 1], overlap, next_start - start_frame)
            available = min(max(0, raw_frames - trim_start), needed)
            if available > 0:
                piece = tmp / f"piece_{index:04d}_{cursor:06d}.mkv"
                make_piece(ffmpeg, chunk, piece, trim_start, available, fps, intermediate_profile, piece_format)
                piece_paths.append(piece)
                previous_piece = piece
                cursor += available
            elif crossfade is None:
                print(f"Skipping exhausted outpaint chunk {index + 1}: trim_start={trim_start}, raw_frames={raw_frames}", flush=True)
                continue
            if crossfade is not None:
                next_chunk, count, local_start = crossfade
                piece = tmp / f"xfade_{index:04d}_{cursor:06d}.mkv"
                print(f"Stitch chunk {index + 1}: crossfading into chunk {index + 2} over frames {cursor}-{cursor + count}", flush=True)
                make_crossfade_piece(ffmpeg, chunk, local_start, next_chunk, count, piece, fps, intermediate_profile, piece_format)
                piece_paths.append(piece)
                previous_piece = piece
                cursor += count
        if cursor < total_frames:
            gap = total_frames - cursor
            print(f"Outpaint final gap: filling {gap} frame(s) by holding the last frame.", flush=True)
            if previous_piece is None:
                raise RuntimeError("No usable outpaint chunk frames were produced.")
            gap_piece = tmp / f"gap_final_{cursor:06d}_{total_frames:06d}.mkv"
            make_gap_piece(ffmpeg, previous_piece, gap_piece, gap, fps, intermediate_profile, piece_format)
            piece_paths.append(gap_piece)
            cursor = total_frames
        list_file.write_text("".join(f"file '{path.as_posix()}'\n" for path in piece_paths), encoding="utf-8")
        partial = output.with_suffix(output.suffix + ".partial" + output.suffix)
        # Every piece was just encoded with the same codec settings and starts on a keyframe, so
        # the concat demuxer can join them without a second whole-clip encode (which took as
        # long as all the pieces together and cost another generation). The exact packet count
        # guards the join; anything unexpected falls back to the frame-accurate re-encode.
        print(f"Joining {len(piece_paths)} piece(s) into {output.name} ({total_frames} frames)", flush=True)
        if lossless:
            # copy_join checks the FFV1 headers, which a frame count cannot. The re-encode below reads
            # through the concat demuxer, which has the same one-header fault, so it is no fallback.
            if not copy_join(ffmpeg, piece_paths, partial, total_frames, container_args(str(partial), intermediate_profile)):
                raise RuntimeError(f"The lossless outpaint pieces could not be joined into {output.name}.")
            replace_with_retry(partial, output, f"Stitched outpaint video {output.name}")
            return
        subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-map", "0:v:0", "-c", "copy", *container_args(str(partial), intermediate_profile), str(partial)], check=True)
        joined_frames = count_video_packets(ffmpeg, partial)
        if joined_frames != total_frames:
            print(f"Joined stitch has {joined_frames} frame(s), expected {total_frames}; re-encoding the stitch instead.", flush=True)
            run_ffmpeg_with_progress([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-vf", f"trim=end_frame={total_frames},setpts=N/({fps:.8f}*TB),fps={fps:.8f},setsar=1", "-frames:v", str(total_frames), "-an", "-r", f"{fps:.8f}", "-fps_mode", "cfr", *intermediate_codec_args(intermediate_profile, fast=True), *container_args(str(partial), intermediate_profile), str(partial)], total_frames, "Stitch progress")
        replace_with_retry(partial, output, f"Stitched outpaint video {output.name}")


def wan_settings(args: Any) -> "wan.WanSettings":
    return wan.WanSettings(
        steps=int(getattr(args, "wan_steps", 6)),
        cfg=float(getattr(args, "wan_cfg", 1.0)),
        shift=float(getattr(args, "wan_shift", 8.0)),
        sampler=str(getattr(args, "wan_sampler", "euler")),
        scheduler=str(getattr(args, "wan_scheduler", "simple")),
        lora_strength=float(getattr(args, "wan_lora_strength", 1.0)),
        control_strength=float(getattr(args, "wan_control_strength", 1.0)),

        context_frames=int(getattr(args, "wan_context_frames", wan.WAN_CONTEXT_FRAMES)),
        sampling=str(getattr(args, "wan_sampling", "sequential")),
        context_overlap=int(getattr(args, "wan_context_overlap", 30)),
        max_pass_frames=int(getattr(args, "wan_max_pass_frames", wan.WAN_MAX_PASS_FRAMES)),
    )


def h3_settings(args: Any) -> "h3.H3Settings":
    return h3.H3Settings(
        steps=int(getattr(args, "h3_steps", 20)),
        pdd=bool(getattr(args, "h3_pdd", False)),
    )


def wan_chunk_masks(args, chunk_prepared: Path, width: int, height: int) -> "wan.StaticMasks | wan.BlackRegionMasks":
    """The same exact/generation masks the official LTX graph uses, as per-frame arrays."""
    import cv2

    feather = wan.seam_feather_pixels(int(getattr(args, "mask_blend_dilation", 2)), width, height)
    if getattr(args, "outpaint_all_black_regions", False):
        return wan.BlackRegionMasks(
            int(getattr(args, "black_mask_threshold", 12)),
            custom_mask_array(args, width, height),
            int(getattr(args, "generation_mask_overlap", 8)),
            feather,
        )
    exact_path = official_mask_image(chunk_prepared, args, width, height)
    generation_path = generation_mask_image(exact_path, args, chunk_prepared, width, height)
    exact = cv2.imread(str(exact_path), cv2.IMREAD_GRAYSCALE)
    generation = cv2.imread(str(generation_path), cv2.IMREAD_GRAYSCALE)
    if exact is None or generation is None:
        raise RuntimeError(f"Could not read the Wan outpaint masks for {chunk_prepared}")
    return wan.StaticMasks(generation, exact, feather)


def wan_shot_detection_settings(args) -> dict[str, float]:
    # The same Shot Detection values that seed Qwen guides.
    return {
        "sample_seconds": float(getattr(args, "seed_sample_seconds", 0.0)),
        "shot_threshold": float(getattr(args, "seed_shot_threshold", 0.075)),
        "min_shot_seconds": float(getattr(args, "seed_min_shot_seconds", 1.0)),
    }


def wan_shot_cuts(prepared: Path, settings: dict[str, float]) -> list[int]:
    """Frames where a new shot starts in the whole prepared video (cached).

    Detection runs once over the full video rather than per chunk: the detector treats
    frame 0 as a shot start and enforces the minimum shot length from there, so it would
    miss a cut that falls just after a chunk's overlap frames.
    """
    target = ROOT / ".cache" / "outpaint_shots" / f"{safe_stem(prepared.name)}_cuts.json"
    signature = {"version": 1, "prepared_fingerprint": file_fingerprint(prepared), **settings}
    try:
        cached = json.loads(target.read_text(encoding="utf-8"))
        if cached.get("signature") == signature:
            return [int(cut) for cut in cached.get("cuts", [])]
    except (OSError, ValueError, TypeError):
        pass
    print("Detecting shot changes so no masked pass spans a cut...", flush=True)
    cuts = [frame for frame in detect_shot_start_frames(prepared, **settings) if frame > 0]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"signature": signature, "cuts": cuts}, indent=2) + "\n", encoding="utf-8")
    print(f"Wan VACE: {len(cuts)} shot change(s) detected.", flush=True)
    return cuts



def wan_previous_chunk_frames(ffmpeg: str, previous_raw: Path, first_frame: int, count: int, width: int, height: int) -> list:
    if count <= 0:
        return []
    frames = []
    with wan.FrameReader(ffmpeg, previous_raw, width, height, start_frame=first_frame) as reader:
        for frame in reader:
            frames.append(frame)
            if len(frames) >= count:
                break
    return frames


def render_masked_pass_chunk(
    args,
    comfy_dir: Path,
    comfy_output_root: Path,
    chunk_prepared: Path,
    chunk_raw: Path,
    output_prefix: str,
    prompt_text: str,
    negative_text: str,
    seed: int,
    start_guide: Path | None,
    start_guide_strength: float,
    extra_guides: "list[dict]",
    previous_context: "tuple[Path, int, int] | None",
    cuts: "list[int]" = (),
) -> None:
    """Outpaint one chunk with Wan VACE or MiniMax H3, continuing the previous chunk when it is supplied.

    previous_context is (previous raw chunk, index of this chunk's frame 0 in it, number of
    shared overlap frames). Those frames are finished, so they seed the first pass exactly
    instead of the single-frame start guide the LTX graphs use.
    """
    ffmpeg = find_ffmpeg()
    info = probe_video(chunk_prepared)
    width, height = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 24.0)
    total_frames = int(info.get("frames") or 0)
    settings = masked_pass_settings(args)

    known_prefix: list = []
    if previous_context is not None:
        previous_raw, first_frame, shared = previous_context
        known_prefix = wan_previous_chunk_frames(ffmpeg, previous_raw, first_frame, shared, width, height)

    guides: dict[int, tuple[Any, float]] = {}
    if start_guide is not None and not known_prefix and start_guide.exists():
        guides[0] = (wan.load_guide_rgb(start_guide, width, height), float(start_guide_strength))
    for guide in extra_guides:
        index = int(guide.get("frame_idx", -1))
        if index < 0:
            index += total_frames
        if not 0 <= index < total_frames:
            print(f"Warning: {settings.label} guide frame_idx={guide.get('frame_idx')} is outside the chunk; skipping it.", flush=True)
            continue
        if index in guides:
            print(f"Warning: {settings.label} guide at frame {index} duplicates another guide; skipping the duplicate.", flush=True)
            continue
        guides[index] = (wan.load_guide_rgb(Path(guide["image"]), width, height), float(guide.get("strength", 1.0)))

    input_subfolder = "arp_outpaint_h3" if uses_h3(args) else "arp_outpaint_wan"
    output_node_id = h3.H3_OUTPUT_NODE_ID if uses_h3(args) else wan.WAN_OUTPUT_NODE_ID
    work_dir = comfy_dir / "input" / input_subfolder

    def render_pass(control: Path, mask: Path, length: int, pass_index: int, context_frames: int) -> Path:
        control_name, mask_name = f"{input_subfolder}/{control.name}", f"{input_subfolder}/{mask.name}"
        pass_seed, pass_prefix = seed + pass_index, f"{output_prefix}_p{pass_index:02d}"
        if uses_h3(args):
            # Guidance 1 runs no negative branch, so H3 takes the positive prompt only.
            prompt = h3.build_h3_prompt(control_name, mask_name, width, height, length, fps, prompt_text, pass_seed, settings, pass_prefix, context_frames)
        else:
            prompt = wan.build_wan_vace_prompt(control_name, mask_name, width, height, length, fps, prompt_text, negative_text, pass_seed, settings, pass_prefix)
        prompt_id = queue_prompt(args.comfy_url, prompt)
        print(f"Queued ComfyUI prompt: {prompt_id}", flush=True)
        history = wait_for_prompt(args.comfy_url, prompt_id, args.poll_seconds)
        # LoadVideo reports its own input files in the history too; read only the save node.
        saved = {"outputs": {output_node_id: history.get("outputs", {}).get(output_node_id, {})}}
        return newest_output(extract_output_files(saved, comfy_output_root))

    wan.render_chunk(
        ffmpeg=ffmpeg,
        chunk_video=chunk_prepared,
        output=chunk_raw,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        masks=wan_chunk_masks(args, chunk_prepared, width, height),
        known_prefix=known_prefix,
        guides=guides,
        render_pass=render_pass,
        work_dir=work_dir,
        settings=settings,
        intermediate_profile=args.intermediate_profile,
        has_audio=video_has_audio(ffmpeg, chunk_prepared),
        cuts=cuts,
    )


def build_parser() -> argparse.ArgumentParser:
    config = load_local_config()
    parser = argparse.ArgumentParser(description="Run the LTX IC-LoRA outpainting stage end to end.")
    parser.add_argument("--outpaint-backend", choices=["ltx", "wan-vace", "h3"], default="ltx", help="Outpainting model family. wan-vace uses Wan 2.1 VACE 14B and h3 uses MiniMax H3 with its Fun ControlNet inpaint patch instead of an LTX IC-LoRA.")
    parser.add_argument("--ltx-version", choices=["2.3", "2.5"], default="2.3", help="LTX outpainting generation backend.")
    parser.add_argument(
        "--generation-fps",
        choices=["source", "24", "24-fast"],
        default="24",
        help=(
            "LTX 2.5 generation cadence. 24 motion-interpolates lower-rate input without changing duration; "
            "24-fast retimes every untouched source frame. Final LTX chunks are padded to 8n+1 and trimmed after generation."
        ),
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--target-aspect", default="16:9")
    parser.add_argument("--target-height", type=int, default=720)
    parser.add_argument("--crop-left", type=int, default=0)
    parser.add_argument("--crop-right", type=int, default=0)
    parser.add_argument("--crop-top", type=int, default=0)
    parser.add_argument("--crop-bottom", type=int, default=0)
    parser.add_argument("--offset-x", type=int, default=0, help="Default horizontal source offset inherited by outpaint chunks.")
    parser.add_argument("--offset-y", type=int, default=0, help="Default vertical source offset inherited by outpaint chunks.")
    parser.add_argument("--chunk-seconds", type=float, default=20.0, help="Outpaint in chunks of roughly this many seconds. Use 0 to send the full clip.")
    parser.add_argument("--overlap-frames", type=int, default=8, help="Frames repeated between neighbouring chunks before stitching.")
    parser.add_argument("--chunk-manifest", help="CSV storing per-chunk seed, prompt, and guide image overrides.")
    parser.add_argument("--only-chunk", type=int, help="Regenerate only one outpaint chunk, then restitch from existing chunks.")
    parser.add_argument("--model-backend", choices=["gguf", "checkpoint"], default="gguf")
    parser.add_argument("--gguf-model", default="LTX-2.3-distilled-Q4_K_M.gguf")
    parser.add_argument("--video-vae", default="LTX23_video_vae_bf16.safetensors")
    parser.add_argument("--text-encoder", default="gemma_3_12B_it_fp8_scaled.safetensors")
    parser.add_argument("--text-encoder-checkpoint", default="ltx-2.3-22b-dev-fp8.safetensors")
    parser.add_argument("--text-encoder-device", choices=["cpu", "default"], default="cpu", help="Keep the large prompt encoder off the GPU; CPU is slower only while encoding the prompt and leaves more VRAM for video sampling.")
    parser.add_argument("--generation-mask-overlap", type=int, choices=range(0, 97), default=8, metavar="0-96", help="Expand the generation mask beneath protected source pixels so narrow requested bands survive LTX's spatial compression. The final composite still uses the exact requested mask.")
    parser.add_argument("--mask-blend-dilation", type=int, choices=range(0, 16), default=2, metavar="0-15", help="Laplacian mask dilation at the generated/source seam. Higher values blend farther into the protected source without enlarging the generated region.")
    parser.add_argument("--black-mask-threshold", type=int, choices=range(0, 65), default=12, metavar="0-64", help="Maximum source level treated as black in dynamic all-black-region masks. Raise only when encoded bars are not truly zero.")
    parser.add_argument("--outpaint-lora", choices=[DEFAULT_OUTPAINT_LORA, OUMOUMAD_OUTPAINT_LORA], default=DEFAULT_OUTPAINT_LORA)
    parser.add_argument("--attention-backend", choices=["int8", "sage", "default"], default="int8", help="Attention kernel for the LTX outpaint model only. int8 is ComfyUI's bundled int8 kernel (~3.7x faster attention on an RTX 4090); default keeps ComfyUI's global attention.")
    parser.add_argument("--reference-half-res", action="store_true", help="Encode the LTX IC reference video at half resolution: about 2x faster sampling, but both outpaint LoRAs were trained on a full-resolution reference (Oumoumad ignored a half-resolution one in testing).")
    parser.add_argument("--frozen-reference", action="store_true", help="Experimental: the LTX IC reference attends only to itself, so its attention keys/values are computed once and reused on later steps. The outpaint LoRAs left the bars black in testing.")
    parser.add_argument("--output")
    parser.add_argument("--raw-output")
    parser.add_argument("--workflow")
    parser.add_argument("--comfy-dir", default=config.get("comfy_dir", str(DEFAULT_COMFY_DIR)))
    parser.add_argument("--comfy-url", default=config.get("comfy_url", "http://127.0.0.1:8188"))
    parser.add_argument("--comfy-output-root")
    parser.add_argument("--load-video-node-id", default="5368")
    parser.add_argument("--video-widget", default="video")
    parser.add_argument("--save-node-id", default="5228")
    parser.add_argument("--extra-save-node-id", action="append", default=[])
    parser.add_argument("--save-prefix-widget", default="filename_prefix")
    parser.add_argument("--output-node-id", default="5228")
    parser.add_argument("--positive-node-id", default="2483")
    parser.add_argument("--negative-node-id", default="2612")
    parser.add_argument("--prompt-widget", default="0")
    parser.add_argument("--prompt", default=DEFAULT_OUTPAINT_PROMPT)
    parser.add_argument("--seed-node-id", default="4832")
    parser.add_argument("--seed-widget", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-prompt", default="cartoon, game, 3d render, still image, static, warped geometry, flicker, smeared details, extra fingers, broken fingers, deformed hands")
    parser.add_argument("--guide-strength", type=float, default=0.7, help="Conditioning strength for the start-frame guide (LTX i2v, 0–1). Default: 0.7.")
    parser.add_argument("--guide-end-strength", type=float, default=1.0, help="Conditioning strength for the end-frame guide (IC-LoRA, 0–1). Default: 1.0.")
    parser.add_argument("--black-lift", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--gamma", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--outpaint-all-black-regions", action="store_true", help="Leave source blacks untouched so black regions inside the source can be outpainted.")
    parser.add_argument("--custom-mask", help="Optional additive PNG mask. White or opaque pixels are outpainted on every frame.")
    parser.add_argument("--frame-patch-retries", type=int, default=0, help="Re-render a chunk with a new seed up to this many times when frame patches come back unfilled, splicing in only those holes.")
    parser.add_argument("--frame-masks", help="Optional zip of per-frame patch masks (see frame_masks.py), added to the custom mask on the frames they were painted on. LTX models only.")
    parser.add_argument("--intermediate-profile", choices=["low", "medium", "high", "lossless"], default="high")
    parser.add_argument("--allow-color-outpaint", action="store_true", help="Allow colour generation even when the source is detected as monochrome.")
    # Qwen guide seeding: when LTX won't outpaint, auto-generate filled guide frames at every
    # shot change with Qwen Image Edit so each shot anchors from a frame whose bars are filled.
    parser.add_argument("--seed-qwen-guides", action="store_true", help="Before rendering, detect shot changes and auto-add a Qwen-outpainted guide frame at each one.")
    parser.add_argument("--qwen-workflow", default=str(ROOT / "workflows" / "qwen_image_edit" / "Image Edit (Qwen 2511).json"))
    parser.add_argument("--qwen-masked-workflow", default=str(ROOT / "workflows" / "qwen_image_edit" / "Image Edit Inpaint (Qwen 2511).json"))
    parser.add_argument("--qwen-model-backend", default="gguf")
    parser.add_argument("--qwen-gguf-model", default=QWEN_IMAGE_EDIT_MODEL)
    parser.add_argument("--qwen-prompt", default=DEFAULT_SEED_PROMPT, help="Prompt sent to Qwen Image Edit for each seed guide frame.")
    parser.add_argument("--qwen-load-image-node-id", default="auto")
    parser.add_argument("--qwen-save-node-id", default="auto")
    parser.add_argument("--seed-sample-seconds", type=float, default=0.0, help="Shot-detection sampling interval for seeding (0 = every frame).")
    parser.add_argument("--seed-shot-threshold", type=float, default=0.075)
    parser.add_argument("--seed-min-shot-seconds", type=float, default=1.0)
    # Wan VACE sampling. Defaults suit the lightx2v step-distill LoRA (CFG-free, few steps).
    parser.add_argument("--wan-steps", type=int, default=6)
    parser.add_argument("--wan-cfg", type=float, default=1.0)
    parser.add_argument("--wan-shift", type=float, default=8.0)
    parser.add_argument("--wan-sampler", default="euler")
    parser.add_argument("--wan-scheduler", default="simple")
    parser.add_argument("--wan-lora-strength", type=float, default=1.0)
    parser.add_argument("--wan-control-strength", type=float, default=1.0)
    parser.add_argument("--wan-context-frames", type=int, default=wan.WAN_CONTEXT_FRAMES, help="Finished frames each Wan VACE pass opens with; Wan chunks overlap by at least this many.")
    parser.add_argument("--wan-sampling", choices=["sequential", "context"], default="sequential", help="sequential renders each Wan chunk in one ComfyUI pass (chunks capped at 161 frames at 720p). context (experimental) lets chunks run to --wan-max-pass-frames and samples them with overlapping ComfyUI context windows; the GUI plans sequential chunks, so use it from the command line only.")
    parser.add_argument("--wan-context-overlap", type=int, default=30, help="Overlap between context windows in context sampling.")
    parser.add_argument("--wan-max-pass-frames", type=int, default=wan.WAN_MAX_PASS_FRAMES, help="Longest span sampled in one context-sampling pass (bounded by RAM).")
    # MiniMax H3. The licence confirmation gates every download and run (see dependency_manager).
    parser.add_argument("--h3-license-confirmed", action="store_true", help="Confirm you are licensed to use MiniMax H3 (outside the EU, UK, South Korea and USA, or licensed by MiniMax).")
    parser.add_argument("--h3-pdd", action="store_true", help="Use Alibaba PAI's PDD 8-step distillation (needs the ComfyUI-MiniMax-H3-PDD-Acc nodes) instead of 20 full H3 steps.")
    parser.add_argument("--h3-steps", type=int, default=20, help="Sampling steps without PDD.")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if uses_h3(args) and not args.h3_license_confirmed:
        raise SystemExit(H3_LICENSE_REQUIRED)
    if uses_masked_pass(args):
        # Wan and H3 take the official explicit-mask input: never Oumoumad's lifted-black
        # canvas, and none of the LTX 2.5 cadence/model switches.
        args.outpaint_lora = DEFAULT_OUTPAINT_LORA
        args.ltx_version = "2.3"
    configure_ltx25_model_args(args)
    source = resolve_path(args.source)
    workflow_path = resolve_path(args.workflow or DEFAULT_WORKFLOW)
    comfy_dir = resolve_path(args.comfy_dir)
    comfy_output_root = resolve_path(args.comfy_output_root) if args.comfy_output_root else comfy_dir / "output"

    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {source}")
    if not workflow_path.exists():
        raise FileNotFoundError(f"Outpainting workflow not found: {workflow_path}")
    workflow_template = json.loads(workflow_path.read_text(encoding="utf-8-sig"))
    args.ltx25_two_stage = bool(
        args.ltx_version == "2.5" and not is_official_outpaint_template(workflow_template)
    )
    # An archive with no frames left in it is the same as none, and keeps signatures unchanged.
    frame_mask_archive = resolve_path(args.frame_masks) if args.frame_masks else None
    args.frame_masks = str(frame_mask_archive) if frame_mask_archive and frame_masks.frame_indices(frame_mask_archive) else None
    if args.frame_masks and (uses_masked_pass(args) or args.ltx25_two_stage):
        raise SystemExit(
            "Frame masks work with the LTX outpaint models (2.3 Oumoumad, 2.3 Official, 2.5), not with "
            "Wan VACE, MiniMax H3 or a legacy two-stage 2.5 workflow. Switch the outpaint model, or clear "
            "the frame masks, and run Outpainting again."
        )
    if not (comfy_dir / "main.py").exists():
        raise FileNotFoundError(f"ComfyUI main.py not found: {comfy_dir / 'main.py'}")
    if args.model_backend == "gguf" and not (comfy_dir / "custom_nodes" / "ComfyUI-GGUF").exists():
        raise FileNotFoundError(f"ComfyUI-GGUF is required for lightweight outpainting. Re-run install_windows.bat, then restart ComfyUI: {comfy_dir / 'custom_nodes' / 'ComfyUI-GGUF'}")

    if uses_masked_pass(args):
        label = masked_pass_settings(args).label
        stripped = wan.wan_prompt(args.prompt)
        if stripped != args.prompt:
            print(f"{label}: removed the LTX trigger word from the prompt: {json.dumps(stripped)}", flush=True)
        if uses_h3(args) and not stripped:
            stripped = h3.H3_DEFAULT_PROMPT
            print(f"{label}: the prompt is empty, so it describes a plain scene continuation: {json.dumps(stripped)}", flush=True)
        args.prompt = stripped
    source_monochrome = not args.allow_color_outpaint and video_is_monochrome(source)
    if source_monochrome:
        args.prompt = combine_prompt(args.prompt, MONOCHROME_PROMPT_SUFFIX)
        args.negative_prompt = combine_prompt(args.negative_prompt, MONOCHROME_NEGATIVE_SUFFIX)
        print("Monochrome source detected: generating neutral grayscale outpaint and removing residual chroma after diffusion.", flush=True)

    output = resolve_path(args.output) if args.output else default_output(source, args.target_aspect, args.target_height, args)
    raw_output = resolve_path(args.raw_output) if args.raw_output else default_raw_output(source, args.target_aspect, args.target_height, args)
    delivery_width, delivery_height = target_size(source, args.target_aspect, args.target_height)
    work_width, work_height = model_safe_size(source, args.target_aspect, args.target_height)
    render_width, render_height = render_size(args, work_width, work_height)
    prepared = prepared_for(source, args.target_aspect, args.target_height, args)

    if not args.dry_run:
        if uses_wan_vace(args):
            ensure_wan_vace_outpaint_models(comfy_dir)
        elif uses_h3(args):
            ensure_h3_outpaint_models(comfy_dir, args.h3_license_confirmed, args.h3_pdd)
        elif args.ltx_version == "2.5":
            ensure_ltx25_outpaint_models(comfy_dir)
        else:
            ensure_outpaint_models(
                comfy_dir,
                include_distilled_lora=args.model_backend != "gguf",
                outpaint_lora=args.outpaint_lora,
            )
        print(f"Checking ComfyUI outpainting nodes at {args.comfy_url}...", flush=True)
        wait_for_comfy(args.comfy_url, timeout_seconds=180, poll_seconds=args.poll_seconds)
        if uses_wan_vace(args):
            required_nodes = dict(wan.WAN_VACE_REQUIRED_NODES)
        elif uses_h3(args):
            required_nodes = dict(h3.H3_REQUIRED_NODES)
            if args.h3_pdd:
                required_nodes["MiniMaxH3PDDAccApply"] = "ComfyUI-MiniMax-H3-PDD-Acc"
        elif args.ltx25_two_stage:
            required_nodes = dict(LTX25_OUTPAINT_REQUIRED_NODES)
        else:
            required_nodes = dict(OUTPAINT_COMMON_NODES)
            required_nodes.update(LEGACY_OUTPAINT_REQUIRED_NODES if uses_legacy_black_outpaint(args.outpaint_lora) else OFFICIAL_OUTPAINT_REQUIRED_NODES)
            if args.model_backend == "gguf":
                required_nodes["UnetLoaderGGUF"] = "ComfyUI-GGUF"
            if args.ltx_version == "2.5":
                required_nodes["CLIPLoaderGGUF"] = "ComfyUI-GGUF"
        ensure_node_types(args.comfy_url, required_nodes, "outpainting workflow", comfy_dir)
        if not args.ltx25_two_stage and not uses_masked_pass(args):
            compatibility = ensure_arp_ltx_compatible(args.comfy_url)
            args.ltx_runtime_adapter = compatibility.get("adapter", "unknown")
            print(f"ComfyUI-ARP LTX adapter ready: {args.ltx_runtime_adapter}", flush=True)
            if args.ltx_version == "2.5":
                # Only a ComfyUI started after this node shipped has it; older ones keep the plain loader.
                args.cached_gguf_text_encode = "ARPLTXCachedGGUFTextEncode" in object_info(args.comfy_url)
        # A full-length chunk needs the whole card; leftovers from upscaling/colorizing push it into shared memory.
        print("Asking ComfyUI to unload models left over from earlier phases...", flush=True)
        free_comfy_models(args.comfy_url)

    prepare_command = [
        sys.executable,
        str(ROOT / "scripts" / "prepare_outpaint_input.py"),
        "--source",
        str(source),
        "--target-aspect",
        args.target_aspect,
        "--output",
        str(prepared),
        "--crop-left",
        str(args.crop_left),
        "--crop-right",
        str(args.crop_right),
        "--crop-top",
        str(args.crop_top),
        "--crop-bottom",
        str(args.crop_bottom),
    ]
    if uses_legacy_black_outpaint(args.outpaint_lora):
        prepare_command.extend(["--legacy-black-mask", "--black-lift", str(LEGACY_BLACK_LIFT), "--gamma", str(LEGACY_GAMMA)])
    if args.outpaint_all_black_regions:
        prepare_command.append("--outpaint-all-black-regions")
    prepare_command += ["--target-height", str(render_height)]
    prepare_command += ["--target-width", str(render_width)]
    prepare_command += ["--delivery-width", str(delivery_width)]
    prepare_command += ["--delivery-height", str(delivery_height)]
    prepare_command += ["--intermediate-profile", args.intermediate_profile]
    if args.force:
        prepare_command.append("--force")
    if args.dry_run:
        prepare_command.append("--dry-run")
    if (render_width, render_height) != (work_width, work_height):
        print(
            f"{masked_pass_settings(args).label} working canvas: {render_width}x{render_height}, fitted inside the "
            f"model's trained canvas. Recomposition will upscale back to delivery {delivery_width}x{delivery_height}.",
            flush=True,
        )
    elif (work_width, work_height) != (delivery_width, delivery_height):
        print(
            f"LTX working canvas: {work_width}x{work_height} (rounded to multiples of {MODEL_SIZE_MULTIPLE} "
            f"from delivery {delivery_width}x{delivery_height}). Recomposition will upscale back to delivery.",
            flush=True,
        )
    mode = "all black regions" if args.outpaint_all_black_regions else "protected source blacks"
    conditioning = (
        "Wan VACE explicit mask" if uses_wan_vace(args)
        else "MiniMax H3 Fun ControlNet inpaint mask" if uses_h3(args)
        else "oumoumad legacy black mask" if uses_legacy_black_outpaint(args.outpaint_lora)
        else "official explicit mask"
    )
    print(f"Preparing expanded outpaint canvas: {render_width}x{render_height}, aspect {args.target_aspect}, mode={mode}, conditioning={conditioning}", flush=True)
    run_command(prepare_command, False)

    generation_prepared = prepared
    if args.ltx_version == "2.5" and not args.dry_run:
        generation_prepared = prepare_ltx25_frame_rate(find_ffmpeg(), prepared, args.generation_fps, args.force, args.intermediate_profile)

    output_prefix = f"arp_outpaint/{safe_stem(source.name)}_{aspect_slug(args.target_aspect)}_{render_width}x{render_height}"
    print(f"Prepared expanded canvas for ComfyUI: {prepared}", flush=True)
    chunk_manifest: Path | None = None
    if not args.dry_run:
        ffmpeg = find_ffmpeg()
        chunk_crop, chunk_black = _crop_black(args)
        chunk_dir = ROOT / ".cache" / "outpaint_chunks" / aid.outpaint_basename(
            source.name, args.target_aspect, work_width, work_height, chunk_crop, chunk_black,
            outpaint_artifact_tag(args, "chunks"),
        )
        shared_chunk_manifest = default_chunk_manifest(
            source, args.target_aspect, work_width, work_height, args
        )
        chunk_manifest = resolve_path(args.chunk_manifest) if args.chunk_manifest else shared_chunk_manifest
        if chunk_manifest.resolve() == shared_chunk_manifest.resolve():
            migrate_legacy_chunk_manifest(
                chunk_manifest, source, args.target_aspect, work_width, work_height, args
            )
        prepared_info = probe_video(generation_prepared)
        chunk_existing = read_chunk_manifest(chunk_manifest)
        chunk_cap = max_chunk_frames(args, render_width, render_height)
        chunk_overlap = chunk_overlap_frames(args)
        ranges = chunk_ranges_from_manifest(int(prepared_info["frames"]), float(prepared_info["fps"]), args.chunk_seconds, chunk_overlap, chunk_existing, chunk_cap)
        chunk_overrides = sync_chunk_manifest(
            chunk_manifest,
            ranges,
            float(prepared_info["fps"]),
            chunk_dir,
            args.seed,
            args.offset_x,
            args.offset_y,
        )
        print(f"Outpaint chunk manifest: {chunk_manifest}", flush=True)
        if args.seed_qwen_guides:
            chunk_overrides = apply_qwen_seed_guides(args, generation_prepared, ranges, chunk_manifest)
        raw_sig = raw_signature(args, workflow_path, generation_prepared, chunk_manifest=chunk_manifest)  # outer whole-run signature
        raw_sig.update(joined_signature(args.intermediate_profile))
        generation_fps = float(prepared_info["fps"] or 24.0)
        source_fps = generation_fps
        if args.frame_masks:
            # Chunks sign only the frames they cover (below), so one patch re-renders one chunk.
            raw_sig["frame_masks_digest"] = frame_masks.digest(Path(args.frame_masks))
            raw_sig["frame_mask_mode"] = FRAME_MASK_MODE
            source_fps = float(probe_video(prepared).get("fps") or generation_fps)
        if args.only_chunk is None and not args.force and resumable_output(raw_output, raw_sig, video_like=generation_prepared):
            print(f"Reuse raw Comfy render: {raw_output}", flush=True)
        else:
            print(f"ComfyUI is ready at {args.comfy_url}.", flush=True)
            cap_note = f", at most {chunk_cap} frames each for {masked_pass_settings(args).label}" if chunk_cap else ""
            print(f"Splitting prepared canvas into {len(ranges)} chunk(s): {args.chunk_seconds:g}s chunks{cap_note}, {chunk_overlap} overlap frame(s)", flush=True)
            if len(ranges) > 1 and chunk_overlap < RECOMMENDED_OVERLAP_FRAMES:
                print(
                    f"Warning: overlap is {args.overlap_frames} frame(s). LTX can return short chunks; "
                    f"{RECOMMENDED_OVERLAP_FRAMES}+ overlap frames is recommended to avoid held-frame seams.",
                    flush=True,
                )
            base_guide_strength = getattr(args, "guide_strength", 0.7)
            raw_chunks: list[Path] = []
            effective_ranges: list[tuple[int, int, int]] = []
            # (raw chunk, its frame-mask video, source frames per chunk frame) for the patch report.
            patch_checks: list[tuple[Path, tuple[Path, Any], list[range]]] = []
            chunk_offsets: dict[int, tuple[int, int]] = {}
            shot_cuts = wan_shot_cuts(generation_prepared, wan_shot_detection_settings(args)) if uses_masked_pass(args) else []
            for range_index, (chunk_index, start_frame, end_frame) in enumerate(ranges):
                chunk_row = chunk_overrides.get(chunk_index, {})
                chunk_offset_x = int(float(chunk_row.get("offset_x", "0") or 0))
                chunk_offset_y = int(float(chunk_row.get("offset_y", "0") or 0))
                chunk_offsets[chunk_index] = (chunk_offset_x, chunk_offset_y)
                chunk_prepared = resolve_path(chunk_row.get("prepared_path", "")) if chunk_row.get("prepared_path") else chunk_dir / f"prepared_{chunk_index:04d}_{start_frame:06d}_{end_frame:06d}.mkv"
                chunk_raw = existing_comfy_render(resolve_path(chunk_row.get("raw_path", "")) if chunk_row.get("raw_path") else chunk_dir / f"raw_{chunk_index:04d}_{start_frame:06d}_{end_frame:06d}.mkv")
                print(f"Outpaint chunk {chunk_index + 1}/{len(ranges)}: frames {start_frame}-{end_frame}", flush=True)
                force_this_split = args.force and (args.only_chunk is None or chunk_index == args.only_chunk)
                split_chunk(ffmpeg, generation_prepared, chunk_prepared, start_frame, end_frame, float(prepared_info["fps"] or 24.0), force_this_split, chunk_offset_x, chunk_offset_y, raw_sig["prepared_fingerprint"], args.intermediate_profile)
                previous_raw = raw_chunks[-1] if raw_chunks else None
                chunk_seed = int(chunk_row.get("seed") or args.seed + chunk_index)
                chunk_prompt_suffix = chunk_row.get("prompt_suffix", "")
                chunk_negative_suffix = chunk_row.get("negative_suffix", "")

                # Parse guide frames list (JSON from manifest, or migrate legacy fields).
                raw_gf = chunk_row.get("guide_frames", "").strip()
                if raw_gf:
                    try:
                        guide_frames_list: list[dict] = json.loads(raw_gf)
                    except (json.JSONDecodeError, ValueError):
                        guide_frames_list = []
                else:
                    # Migrate from legacy guide_image / guide_end_image fields.
                    guide_frames_list = []
                    if chunk_row.get("guide_image"):
                        try:
                            s = float(chunk_row.get("guide_strength", "0.7") or "0.7")
                        except ValueError:
                            s = 0.7
                        guide_frames_list.append({"frame_idx": 0, "strength": s, "image": chunk_row["guide_image"]})
                    if chunk_row.get("guide_end_image"):
                        try:
                            s = float(chunk_row.get("guide_end_strength", "1.0") or "1.0")
                        except ValueError:
                            s = 1.0
                        guide_frames_list.append({"frame_idx": -1, "strength": s, "image": chunk_row["guide_end_image"]})

                # Frame-0 guide → i2v path (explicit_guide); others → LTXVAddGuideAdvanced.
                explicit_guide, explicit_strength, extra_guides = select_chunk_guides(guide_frames_list, chunk_index, end_frame - start_frame)
                # raw_signature and patch_workflow read guide strength off args; reset it each
                # chunk so a frame-0 guide's strength can't leak into later chunks' auto-guides.
                args.guide_strength = explicit_strength if explicit_strength is not None else base_guide_strength

                auto_guide: bool = False
                guide_image: Path | None = None
                use_auto_start_guide = auto_start_guide_enabled(chunk_row)
                if previous_raw is not None and previous_raw.exists() and use_auto_start_guide:
                    try:
                        guide_image = extract_last_frame_as_guide(previous_raw, chunk_dir)
                        auto_guide = True
                        print(f"Chunk {chunk_index + 1}: auto-guide from last frame of chunk {chunk_index}", flush=True)
                        if explicit_guide is not None:
                            print(f"Chunk {chunk_index + 1}: frame-0 guide overridden by previous-chunk start guide", flush=True)
                    except Exception as exc:
                        print(f"Warning: could not extract auto-guide from previous chunk: {exc}", flush=True)
                elif previous_raw is not None and previous_raw.exists() and not use_auto_start_guide:
                    print(f"Chunk {chunk_index + 1}: previous-chunk start guide disabled", flush=True)
                if guide_image is None:
                    guide_image = explicit_guide

                chunk_sig = raw_signature(args, workflow_path, chunk_prepared, chunk_seed, chunk_prompt_suffix, chunk_negative_suffix, guide_image, extra_guides, auto_guide)
                chunk_mask_digest = chunk_frame_mask_digest(args, start_frame, end_frame, generation_fps, source_fps)
                if chunk_mask_digest:
                    chunk_sig["frame_masks_digest"] = chunk_mask_digest
                    chunk_sig["frame_mask_mode"] = FRAME_MASK_MODE
                if args.only_chunk is not None and chunk_index != args.only_chunk:
                    if not chunk_raw.exists():
                        if chunk_index < args.only_chunk:
                            # A chunk before the target is missing — we can't auto-guide or stitch correctly.
                            raise FileNotFoundError(
                                f"Cannot regenerate chunk {args.only_chunk + 1}; "
                                f"earlier chunk {chunk_index + 1} is missing: {chunk_raw}"
                            )
                        # A chunk after the target doesn't exist yet — skip it.
                        # Stitching will only cover frames up to the last available chunk.
                        print(f"Chunk {chunk_index + 1} not yet generated; stitching will stop at chunk {args.only_chunk + 1}.", flush=True)
                        continue
                    raw_chunks.append(chunk_raw)
                    effective_ranges.append((chunk_index, start_frame, end_frame))
                    continue
                # The start guide must show the source frame this chunk starts on: the frame where the
                # overlap with the previous chunk begins, not the previous chunk's last frame (which is
                # overlap-1 frames later). A chunk already rendered with the old last-frame guide is
                # still reused, so fixing this does not re-render every finished chunk; any chunk that
                # renders from now on gets the matching frame.
                if auto_guide and previous_raw is not None and effective_ranges and not uses_masked_pass(args):
                    _, previous_start, previous_end = effective_ranges[-1]
                    handoff_index = start_frame - previous_start
                    if 0 <= handoff_index < (previous_end - previous_start) - 1:
                        legacy_reusable = not args.force and resumable_output(chunk_raw, chunk_sig, video_like=chunk_prepared)
                        if legacy_reusable:
                            print(f"Chunk {chunk_index + 1}: rendered earlier with chunk {chunk_index}'s last frame as its start guide; reusing it", flush=True)
                        else:
                            try:
                                handoff_guide = extract_handoff_frame_as_guide(previous_raw, chunk_dir, handoff_index)
                            except Exception as exc:
                                print(f"Warning: could not extract the hand-off frame from chunk {chunk_index}; using its last frame: {exc}", flush=True)
                            else:
                                guide_image = handoff_guide
                                chunk_sig = raw_signature(args, workflow_path, chunk_prepared, chunk_seed, chunk_prompt_suffix, chunk_negative_suffix, guide_image, extra_guides, auto_guide)
                                chunk_sig["auto_guide_previous_frame"] = handoff_index
                                if chunk_mask_digest:
                                    chunk_sig["frame_masks_digest"] = chunk_mask_digest
                                    chunk_sig["frame_mask_mode"] = FRAME_MASK_MODE
                                print(f"Chunk {chunk_index + 1}: start guide = chunk {chunk_index} frame {handoff_index} (source frame {start_frame}, this chunk's frame 0)", flush=True)
                if not args.force and resumable_output(chunk_raw, chunk_sig, video_like=chunk_prepared):
                    print(f"Reuse raw Comfy chunk: {chunk_raw}", flush=True)
                    check = patch_check_masks(chunk_patch_masks(
                        args, chunk_prepared, start_frame, end_frame, generation_fps, source_fps, render_width, render_height,
                    )) if chunk_mask_digest else None
                    if check:
                        patch_checks.append((chunk_raw, check, chunk_source_frames(start_frame, end_frame, generation_fps, source_fps)))
                    raw_chunks.append(chunk_raw)
                    effective_ranges.append((chunk_index, start_frame, end_frame))
                    continue
                chunk_prefix = f"{output_prefix}_chunk_{chunk_index:04d}"
                prompt_text = combine_prompt(args.prompt, chunk_prompt_suffix)
                negative_text = combine_prompt(args.negative_prompt, chunk_negative_suffix)
                print(f"Chunk {chunk_index + 1} seed: {chunk_seed}", flush=True)
                print(f"Chunk {chunk_index + 1} positive prompt sent to Comfy: {json.dumps(prompt_text, ensure_ascii=False)}", flush=True)
                print(f"Chunk {chunk_index + 1} negative prompt sent to Comfy: {json.dumps(negative_text, ensure_ascii=False)}", flush=True)
                if chunk_prompt_suffix:
                    print(f"Chunk {chunk_index + 1} prompt suffix: {chunk_prompt_suffix}", flush=True)
                if chunk_negative_suffix:
                    print(f"Chunk {chunk_index + 1} negative suffix: {chunk_negative_suffix}", flush=True)
                if guide_image:
                    source = "explicit" if explicit_guide else "auto"
                    print(f"Chunk {chunk_index + 1} start guide ({source}): {guide_image}", flush=True)
                for gf in extra_guides:
                    print(f"Chunk {chunk_index + 1} guide frame_idx={gf['frame_idx']}: {gf['image']}", flush=True)
                superseded = chunk_raw
                if uses_masked_pass(args):
                    previous_context = None
                    if auto_guide and previous_raw is not None and effective_ranges:
                        previous_index, previous_start, previous_end = effective_ranges[-1]
                        shared = previous_end - start_frame
                        if chunk_offsets.get(previous_index) != (chunk_offset_x, chunk_offset_y):
                            print(f"Chunk {chunk_index + 1}: offset differs from chunk {previous_index + 1}; starting {masked_pass_settings(args).label} without its overlap frames.", flush=True)
                        elif shared > 0:
                            previous_context = (previous_raw, start_frame - previous_start, shared)
                    chunk_raw = chunk_raw.with_suffix(".mkv")
                    render_masked_pass_chunk(
                        args, comfy_dir, comfy_output_root, chunk_prepared, chunk_raw, chunk_prefix,
                        prompt_text, negative_text, chunk_seed,
                        None if auto_guide else guide_image, args.guide_strength, extra_guides, previous_context,
                        [cut - start_frame for cut in shot_cuts if start_frame < cut < end_frame],
                    )
                else:
                    # Read by patch_legacy_black_graph / patch_official_masked_graph.
                    args.chunk_frame_mask_videos = chunk_patch_masks(
                        args, chunk_prepared, start_frame, end_frame, generation_fps, source_fps, render_width, render_height,
                    ) if chunk_mask_digest else {}
                    check = patch_check_masks(args.chunk_frame_mask_videos)
                    chunk_has_audio = video_has_audio(ffmpeg, chunk_prepared)

                    def render_ltx(seed: int) -> Path:
                        workflow = json.loads(workflow_path.read_text(encoding="utf-8-sig"))
                        prompt = patch_workflow(args, workflow, chunk_prepared, comfy_dir, chunk_prefix, prompt_text, negative_text, seed, guide_image, extra_guides, auto_guide)
                        prompt = save_chunk_for_profile(
                            prompt, args.output_node_id, args.intermediate_profile, has_audio=chunk_has_audio,
                        )
                        prompt_id = queue_prompt(args.comfy_url, prompt)
                        print(f"Queued ComfyUI prompt: {prompt_id}", flush=True)
                        history = wait_for_prompt(args.comfy_url, prompt_id, args.poll_seconds)
                        return newest_output(extract_output_files(history, comfy_output_root))

                    produced = render_ltx(chunk_seed)
                    chunk_raw = chunk_raw.with_suffix(produced.suffix.lower())
                    chunk_raw.parent.mkdir(parents=True, exist_ok=True)
                    chunk_tmp = chunk_raw.with_suffix(chunk_raw.suffix + ".partial")
                    shutil.copy2(produced, chunk_tmp)
                    replace_with_retry(chunk_tmp, chunk_raw, f"Outpaint chunk {chunk_index + 1}")
                    if check:
                        chunk_raw = retry_unfilled_patches(
                            args, chunk_raw, check, chunk_index, chunk_seed, render_width, render_height, render_ltx,
                        )
                        patch_checks.append((chunk_raw, check, chunk_source_frames(start_frame, end_frame, generation_fps, source_fps)))
                write_signature(chunk_raw, chunk_sig)
                if superseded != chunk_raw:
                    # Lookups fall back between .mkv and .mp4, so a stale sibling must not survive.
                    superseded.unlink(missing_ok=True)
                    signature_path(superseded).unlink(missing_ok=True)
                print(f"Wrote raw Comfy chunk: {chunk_raw}", flush=True)
                warning = black_margin_warning(chunk_raw)
                if warning:
                    print(warning, flush=True)
                raw_chunks.append(chunk_raw)
                effective_ranges.append((chunk_index, start_frame, end_frame))
            restitched = True
            try:
                stitch_chunks(ffmpeg, raw_chunks, effective_ranges, raw_output, float(prepared_info["fps"] or 24.0), True, args.intermediate_profile)
            except PermissionError as exc:
                if args.only_chunk is None:
                    raise
                restitched = False
                print(
                    f"Warning: regenerated chunk {args.only_chunk + 1}, but could not replace the stitched raw outpaint video because it is open in another process: {raw_output}",
                    flush=True,
                )
                print("Close any preview/player using that video, then run Outpainting or regenerate the chunk again to restitch.", flush=True)
            if restitched:
                write_signature(raw_output, raw_sig)
                print(f"Wrote raw Comfy render: {raw_output}", flush=True)
                write_frame_patch_report(args, output, patch_checks, render_width, render_height)
            elif args.only_chunk is not None:
                return 0

    # Finalize applies generated-edge detail recovery and, for Oumoumad, undoes the source
    # tone lift across the whole frame. It does not upscale.
    # The outpainted and colorised layers stay at model-safe dimensions (e.g. 1280×704)
    # all the way through to recomposition, where final_composite.py scales up to delivery.
    finalize_command = [
        sys.executable,
        str(ROOT / "scripts" / "finalize_outpaint_output.py"),
        "--source",
        str(raw_output),
        "--output",
        str(output),
        "--intermediate-profile",
        args.intermediate_profile,
    ]
    if uses_legacy_black_outpaint(args.outpaint_lora):
        finalize_command.extend(["--restore-tone", "--black-lift", str(LEGACY_BLACK_LIFT), "--gamma", str(LEGACY_GAMMA)])
    source_rect = prepared_source_rectangle(prepared, render_width, render_height)
    if source_rect and not args.outpaint_all_black_regions:
        left, top, right, bottom = source_rect
        shift_x, shift_y, moves = finalize_source_shift(args, chunk_manifest, raw_output)
        left += shift_x
        top += shift_y
        left = max(0, min(render_width - 1, left))
        top = max(0, min(render_height - 1, top))
        right = max(left + 1, min(render_width, right + shift_x))
        bottom = max(top + 1, min(render_height, bottom + shift_y))
        finalize_command.extend([
            "--source-x", str(left), "--source-y", str(top),
            "--source-width", str(right - left), "--source-height", str(bottom - top),
        ])
        if moves:
            print(f"Finalize follows the outpaint chunks' source offsets: {moves}", flush=True)
            finalize_command.extend(["--source-moves", json.dumps(moves)])
    if source_monochrome:
        finalize_command.append("--monochrome")
    if args.force:
        finalize_command.append("--force")
    if args.dry_run:
        finalize_command.append("--dry-run")
    run_command(finalize_command, args.dry_run)
    print(f"Wrote outpainted video: {output}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HuggingFaceAccessError as exc:
        print(f"ERROR: {outpaint_access_error_message(exc)}", file=sys.stderr, flush=True)
        raise SystemExit(2)

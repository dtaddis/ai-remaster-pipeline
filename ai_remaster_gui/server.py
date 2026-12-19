from __future__ import annotations

import base64
import binascii
import io
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .config import (
    ASPECT_PREVIEW_DIR,
    CONFIG_FILE,
    DEFAULT_OUTPAINT_LORA,
    OUMOUMAD_OUTPAINT_LORA,
    FILE_PREVIEW_DIR,
    IMAGE_EXTS,
    MEDIA_CLIP_DIR,
    OUTPAINT_PROMPT,
    PREVIEW_DIR,
    QWEN_IMAGE_EDIT_MODEL,
    REFERENCE_PROMPT,
    REFERENCE_PROMPT_SUFFIX,
    ROOT,
    SCRIPTS,
    SETTINGS_FILE,
    STATIC_DIR,
    TEXT_EXTS,
    VIDEO_EXTS,
    comfy_dir_for,
    comfy_output_root_for,
    comfy_url_for,
    current_config,
)
from .manifests import (
    manifest_source_video,
    read_manifest,
    read_manifest_details,
    read_outpaint_chunk_rows,
    update_manifest_row,
    write_manifest_details,
    write_outpaint_chunk_rows,
)
from .models import CLEANUP_NEGATIVE_PROMPT, CLEANUP_PROMPT, COLORIZE_STAGE_KEYS, SHOT_STAGE_KEYS, STAGES, Stage, output_stage
from .paths import even_int, format_timecode, newest, rel, resolve, resolve_served, resolve_video_source, safe_stem
from .power import keep_awake, release_keep_awake
from .naming import manifest_for_outpainted
from .project_io import (
    bind_context as bind_project_io_context,
    last_browse_dir,
    project_default_path,
    project_payload,
    project_save_suggestion,
    read_project_file,
    source_analysis_key,
    source_signature,
    write_project_file,
)
from .process_utils import (
    count_lines_matching,
    delivery_progress,
    download_eta_label,
    download_progress_status,
    first_int_after,
    flashvsr_plus_progress,
    format_duration,
    install_progress_status,
    marker_progress_status,
    outpaint_chunk_progress,
    outpaint_eta_label,
    recomp_progress,
    spatial_tile_grid,
    upscale_chunk_progress,
    terminate_process_tree,
)
from .references import (
    color_reference_for_source,
    color_reference_outputs,
    colorized_output_for_manifest,
    colorized_outputs_for_manifest,
    delete_color_reference,
    extract_reference_frame,
    file_mtime,
    install_custom_color_reference,
    manifest_fps,
    merge_manifest_shots,
    parse_time_seconds,
    preview_reference_frame,
    recomposition_output_for,
    recent_color_references,
    reference_name_for_time,
    openai_reference_regeneration_command,
    previous_reference_count,
    qwen21_reference_args,
    reference_seed_args,
    qwen_reference_count,
    qwen21_reference_regeneration_command,
    reference_edit_prompt,
    reference_regeneration_command,
    accept_reference_edit,
    regenerate_reference_image,
    reference_edit_preview_command,
    revert_reference_edit,
    sam_reference_mask,
    save_reference_paint,
    selected_seconds_from_reference,
    split_manifest_shot,
    shot_rows,
    shot_views,
    update_shot_boundary,
    update_shot_fade,
    shot_colour_methods,
)
from .file_dialogs import (
    applescript_quote,
    browse_initial_path,
    browse_path,
    browse_path_kdialog,
    browse_path_linux,
    browse_path_macos,
    browse_path_windows,
    browse_path_zenity,
    browse_source_paths,
    parse_duration,
    remember_browse_dir,
)
from .console_log import ConsoleLog
from .cpu_limit import cpu_limit_percent, limit_cpu_on_windows
from .cloud import high_memory_gpu_types, stage_uses_runpod, stop_runpod_pod, wrap_runpod_command
from .image_sequences import parse_image_paths, prepare_image_sequence, sequence_state
from .lifecycle import (
    create_server,
    ensure_comfy_available_for_stage,
    install_shutdown_handlers,
    request_quit,
    start_comfy_if_needed,
    stop_started_comfy,
)
from .outpaint_guides import (
    COMFY_GUIDE_EDIT_ENGINES,
    GUIDE_EDIT_ENGINE_LABELS,
    NoEditRegionError,
    _build_guide_frames_view,
    _get_guide_manifest,
    _composite_guide_in_place,
    _guide_source_seconds,
    _parse_guide_frames,
    _save_guide_frames,
    accept_guide_edit,
    add_guide_frame,
    chunk_frame_preview,
    clear_guide_frame_image,
    guide_edit_engine,
    guide_edit_preview_command,
    guide_frame_generation_command,
    import_outside_guide_images,
    normalize_guide_preview_to_source,
    remove_guide_frame,
    outpaint_end_guide_generation_command,
    outpaint_guide_generation_command,
    revert_guide_edit,
    sam_guide_mask,
    save_guide_frame,
    save_guide_paint,
    save_qwen_input_copy,
    upload_guide_frame_image,
    bind_context as bind_outpaint_guides_context,
)
from .cache import cache_state, delete_cache_category, delete_cache_file, human_size
from . import stage_stamps
from .runtime_settings import APP_VERSION, canonical_intermediate_profile, default_qwen_workflow, default_settings, load_settings, qwen_masked_workflow_for, qwen_workflow_for
from .system_status import flashvsr_hardware_warning, system_status
from .media import (
    aspect_preview,
    aspect_preview_at,
    aspect_preview_at_for_settings,
    aspect_preview_cached,
    aspect_preview_for_settings,
    aspect_preview_frame_for_settings,
    aspect_preview_identity,
    auto_crop_for_settings,
    browser_playback_for,
    crop_values_for_settings,
    current_crop_values,
    detect_letterbox_crop,
    draw_source_frame_border,
    extract_video_frame,
    ensure_source_section_clip,
    extract_video_frame_at,
    ffmpeg_aspect_preview,
    ffprobe_basic_info,
    ffprobe_info,
    ffprobe_info_from_data,
    file_preview,
    export_media_file,
    file_preview_cached,
    generate_video_previews,
    human_bitrate,
    local_tool,
    parse_rate,
    patterned_canvas,
    pipeline_source_text,
    preview_pipeline_source_text,
    safe_preview_name,
    section_float,
    section_relative_seconds,
    source_info,
    source_section_is_active,
    source_section_job_state,
    source_section_output_for,
    source_section_state,
    source_info_cached,
    source_monochrome,
    source_monochrome_cached,
    source_previews,
    source_previews_cached,
    source_previews_for_analysis,
    video_dimensions,
    video_metrics,
    media_clip_path,
    outpaint_frame_canvas_previews,
)

MODEL_SIZE_MULTIPLE = 32
STABLE_AUDIO_LICENSE_URL = "https://huggingface.co/stabilityai/stable-audio-open-1.0"
STABLE_AUDIO_DEFAULT_CHECKPOINT = "stable_audio_open_1.0.safetensors"
OUTPAINT_LICENSE_URL = "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting"
OUTPAINT_LORA_DESTINATION = f"models/loras/{DEFAULT_OUTPAINT_LORA}"

# Shared artifact identity/naming/sizing (single source of truth, also imported by the producer
# scripts). Lives under scripts/, so put that on the path before importing.
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import artifact_ids as aid  # noqa: E402
import frame_masks  # noqa: E402
import reference_luminance as reference_luma  # noqa: E402
import chunk_plan  # noqa: E402
from outpaint_geometry import crop_box, source_placement  # noqa: E402
import minimax_h3_outpaint as h3  # noqa: E402
import wan_vace_outpaint as wan  # noqa: E402
from comfy_multi_gpu import ALLOCATION_ENV, parse_allocation  # noqa: E402
from dependency_manager import H3_COLOR_MODELS, H3_LICENSE_REQUIRED  # noqa: E402
from model_paths import resolve_comfy_model_path  # noqa: E402

from . import state  # shared singleton registry; sibling modules read state.APP


def is_true(values: dict[str, str], key: str, default: str = "false") -> bool:
    """Interpret a stored '"true"/"false"' setting string as a bool."""
    return values.get(key, default) == "true"


def cli_flag_name(key: str) -> str:
    """Settings key -> CLI flag name, e.g. 'crop_left' -> '--crop-left'."""
    return "--" + key.replace("_", "-")


def add_value_args(cmd: list[str], values: dict[str, str], keys: tuple[str, ...], default: str = "") -> None:
    """Append a `--kebab-key <value>` pair for each settings key, values passed through verbatim."""
    for key in keys:
        cmd.extend([cli_flag_name(key), values.get(key, default)])


def add_bool_flags(cmd: list[str], values: dict[str, str], keys: tuple[str, ...], default: str = "false") -> None:
    """Append `--kebab-key` when a boolean setting is on, else its `--no-kebab-key` form."""
    for key in keys:
        flag = cli_flag_name(key)
        cmd.append(flag if is_true(values, key, default) else "--no-" + flag[2:])


def stable_audio_checkpoint_path(checkpoint: str) -> Path:
    config = current_config()
    comfy_dir = Path(comfy_dir_for(config))
    return comfy_dir / "models" / "checkpoints" / checkpoint


def stable_audio_handoff_marker_path(checkpoint: str) -> Path:
    digest = hashlib.sha1(checkpoint.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return ROOT / ".cache" / "handoffs" / f"stable_audio_{digest}.json"


def stable_audio_browser_handoff(checkpoint: str) -> tuple[bool, str]:
    target = stable_audio_checkpoint_path(checkpoint)
    if target.exists():
        return True, ""
    marker = stable_audio_handoff_marker_path(checkpoint)
    if marker.exists():
        return True, ""
    opened = False
    if os.environ.get("AI_REMASTER_NO_BROWSER") != "1":
        try:
            opened = bool(webbrowser.open(STABLE_AUDIO_LICENSE_URL))
        except Exception:
            opened = False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"checkpoint": checkpoint, "url": STABLE_AUDIO_LICENSE_URL, "opened": opened}, indent=2) + "\n",
        encoding="utf-8",
    )
    action = "Opened" if opened else "Open"
    return False, (
        f"Stable Audio needs a one-time Hugging Face license acceptance before music generation. "
        f"{action} {STABLE_AUDIO_LICENSE_URL} in your browser, sign in, accept the license, then click Run Create Audio Track again. "
        f"ARP will download the checkpoint to {target}. "
        f"If the download still needs credentials after accepting, run 'hf auth login' or set HF_TOKEN."
    )


def outpaint_handoff_marker_path() -> Path:
    return ROOT / ".cache" / "handoffs" / "ltx_2_3_official_outpaint_approval_v2.json"


def outpaint_browser_handoff(outpaint_lora: str = DEFAULT_OUTPAINT_LORA) -> tuple[bool, str]:
    if Path(str(outpaint_lora).replace("\\", "/")).name == OUMOUMAD_OUTPAINT_LORA:
        return True, ""
    comfy_dir = Path(comfy_dir_for(current_config()))
    target = resolve_comfy_model_path(comfy_dir, OUTPAINT_LORA_DESTINATION)
    if target.exists():
        return True, ""
    marker = outpaint_handoff_marker_path()
    if marker.exists():
        return True, ""
    opened = False
    if os.environ.get("AI_REMASTER_NO_BROWSER") != "1":
        try:
            opened = bool(webbrowser.open(OUTPAINT_LICENSE_URL))
        except Exception:
            opened = False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"url": OUTPAINT_LICENSE_URL, "opened": opened}, indent=2) + "\n", encoding="utf-8")
    if opened:
        return False, (
            "Approve the official LTX outpainting model download on Hugging Face. "
            "ARP opened the approval page in a new browser tab. Browser approval does not sign ARP's local "
            "downloader in; run 'hf auth login --force' from ARP's activated environment (or set HF_TOKEN) "
            "using the same account, then click Run Outpainting again."
        )
    return False, (
        "Approve the official LTX outpainting model download on Hugging Face. "
        f"ARP could not open the browser automatically; open {OUTPAINT_LICENSE_URL} and approve access. "
        "Then run 'hf auth login --force' from ARP's activated environment (or set HF_TOKEN) using the same "
        "account, and click Run Outpainting again."
    )


def combine_outpaint_prompt(prompt: str, suffix: str) -> str:
    base = (prompt or "").strip()
    extra = (suffix or "").strip()
    if not base:
        return extra
    if not extra:
        return base
    separator = " " if base.endswith((".", "!", "?", ":")) else ". "
    return f"{base}{separator}{extra}"


def source_dimensions_from_info(info: dict[str, str]) -> tuple[int, int] | None:
    resolution = str(info.get("resolution", ""))
    if "x" not in resolution:
        return None
    left, right = resolution.lower().split("x", 1)
    try:
        width = int(float(left.strip()))
        height = int(float(right.strip()))
    except ValueError:
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def source_workflow_defaults(info: dict[str, str], monochrome: bool | None = None) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    global_defaults: dict[str, str] = {}
    stage_defaults: dict[str, dict[str, str]] = {}
    dimensions = source_dimensions_from_info(info)
    if dimensions:
        width, height = dimensions
        aspect = width / height
        squareish = aspect <= (4 / 3) + 0.01
        needs_upscale = height < 1080
        global_defaults["expand_outpaint"] = "true" if squareish else "false"
        global_defaults["upscale"] = "true" if needs_upscale else "false"
        if squareish:
            stage_defaults.setdefault("outpaint", {})["target_aspect"] = "16:9"
        # Keep outpainting at native height for 720p-and-under sources. Larger sources
        # default to the established 720p/704p model-safe path.
        stage_defaults.setdefault("outpaint", {})["target_height"] = "source" if height <= 720 else "720"
        stage_defaults.setdefault("outpaint", {})["seed_qwen_guides"] = "false"
        if needs_upscale:
            stage_defaults.setdefault("upscale", {}).update({"target_width": "1920", "target_height": "1080"})
    # Default the soundtrack phase on only when the source has no audio track (a silent film).
    global_defaults["add_soundtrack"] = "false" if str(info.get("audio", "")).strip() else "true"
    if monochrome is not None:
        global_defaults["colorize"] = "true" if monochrome else "false"
    return global_defaults, stage_defaults


def source_defaults_for(source: Path, monochrome: bool | None = None, info: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    metadata = dict(info or {})
    if not metadata:
        try:
            metadata.update(ffprobe_basic_info(source))
        except Exception:
            metadata = {}
    return source_workflow_defaults(metadata, monochrome)


DEFAULT_ANCHOR_PROMPT = "Replace the black bars."
# Tabs with their own page renderer; they never show the generic stage file list.
CUSTOM_PAGE_VIEWS = {"shots", "references", "colour", "recomp", "upscale", "output"}


def project_marker_file() -> Path:
    """Beside the settings file: the project last saved or opened, so a restart keeps saving there."""
    return SETTINGS_FILE.with_name(SETTINGS_FILE.stem + ".project")


def remembered_project_path() -> Path | None:
    """The settings file already holds the open project's settings; this restores which file it was."""
    try:
        text = project_marker_file().read_text(encoding="utf-8").strip()
    except OSError:
        return None
    path = Path(text) if text else None
    return path if path and path.is_file() else None


class PipelineApp:
    def __init__(self) -> None:
        self.settings = load_settings()
        self.project_path: Path | None = remembered_project_path()
        self.log: list[str] = ConsoleLog()
        self.process: subprocess.Popen[str] | None = None
        self.quitting = False
        self.running_stage = ""
        self.running_stage_key = ""
        self.running_reference_manifest = ""
        self.running_reference_index: int | None = None
        self.run_started_at = 0.0
        # The composite's frame count is announced once, before thousands of ffmpeg
        # status lines push it out of the log window the estimator reads, so remember
        # it for the rest of the run.
        self.recomp_total_frames = 0
        self.recomp_progress_run = 0.0
        self.lock = threading.Lock()
        self.source_analysis_lock = threading.Lock()
        self.source_analysis_status: dict[str, dict[str, str | int | bool]] = {}
        self.source_analysis_results: dict[str, dict] = {}
        self.source_analysis_threads: set[str] = set()
        # Tone detection is a convenience default for newly selected material.  A saved
        # project is authoritative: reopening a colour source must not silently turn off a
        # deliberately enabled recolourisation pass.
        self.source_tone_default_keys: set[str] = set()

    def restore_image_sequence_source(self) -> None:
        global_settings = self.settings.setdefault("global", {})
        image_paths = parse_image_paths(global_settings.get("source_images", ""))
        if image_paths and all(path.is_file() for path in image_paths):
            ffmpeg = local_tool("ffmpeg")
            if ffmpeg:
                try:
                    sequence = prepare_image_sequence(
                        image_paths,
                        global_settings.get("source_sequence_fps", "24"),
                        ffmpeg,
                        progress=self.console_progress,
                    )
                    global_settings.update(
                        {
                            "source": sequence["source"],
                            "source_images": sequence["images_json"],
                            "source_sequence_fps": sequence["fps"],
                            "source_sequence_preview": sequence["playback"],
                        }
                    )
                except Exception as exc:
                    self.log.append(f"Could not restore image-sequence source: {exc}")

    def normalize_loaded_source_state(self) -> None:
        self.restore_image_sequence_source()
        source_text = self.settings.get("global", {}).get("source", "")
        if source_text:
            source = resolve_video_source(source_text)
            if source.exists() and str(source) != source_text:
                self.settings.setdefault("global", {})["source"] = str(source)
                self.log.append(f"Resolved source material path to: {source}")
            self.clear_derived_stage_inputs()
            self.hydrate_stage_inputs("global")

    def colorize_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "colorize", "true")

    def cleanup_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "cleanup")

    def stabilize_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "stabilize")

    def outpaint_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "expand_outpaint", "true")

    def upscale_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "upscale")

    def soundtrack_enabled(self) -> bool:
        return is_true(self.settings.get("global", {}), "add_soundtrack")

    def active_stages(self) -> tuple[Stage, ...]:
        by_key = {stage.key: stage for stage in STAGES}
        stages: list[Stage] = []
        if self.cleanup_enabled():
            stages.append(by_key["cleanup"])
        if self.stabilize_enabled():
            stages.append(by_key["stabilize"])
        if self.outpaint_enabled():
            stages.append(by_key["outpaint"])
        if self.colorize_enabled() or self.upscale_enabled():
            stages.append(by_key["shots"])
        if self.colorize_enabled():
            stages.extend(by_key[key] for key in ("references", "colour"))
        if self.outpaint_enabled() or self.colorize_enabled():
            stages.append(by_key["recomp"])
        if self.soundtrack_enabled():
            stages.append(by_key["audio"])
        if self.upscale_enabled():
            stages.append(by_key["upscale"])
        return tuple(stages)

    def soundtrack_source_for(self) -> str:
        """The video the soundtrack phase attaches sound to: the recomposed render when
        earlier processing is enabled, otherwise the selected source section."""
        if self.outpaint_enabled() or self.colorize_enabled():
            recomp = self.settings.get("recomp", {})
            return recomp.get("output") or recomposition_output_for(self.recomposition_base_input(), recomp.get("encoder", "h264"))
        return self.cleaned_source_for_downstream()

    def cleanup_output(self) -> str:
        source = pipeline_source_text(self.settings)
        return cleanup_output_for(source, self.settings.get("cleanup", {})) if source else ""

    def cleaned_source_for_downstream(self) -> str:
        """Expected immediate output of Clean Up, or the selected source when it is disabled."""
        return self.cleanup_output() if self.cleanup_enabled() else pipeline_source_text(self.settings)

    def stabilization_output(self) -> str:
        source = self.cleaned_source_for_downstream()
        return stabilize_output_for(
            source,
            self.settings.get("stabilize", {}),
            self.settings.get("cloud", {}).get("intermediate_format", "high"),
        ) if source else ""

    def stabilized_source_for_downstream(self) -> str:
        """Expected stabilized output, or the cleaned/selected source when stabilization is off."""
        return self.stabilization_output() if self.stabilize_enabled() else self.cleaned_source_for_downstream()

    def outpaint_source_for(self) -> str:
        return outpaint_source_for_settings(self.settings)

    def recomposition_base_input(self) -> str:
        values = self.settings.get("recomp", {})
        return values.get("outpainted_video", "") or values.get("source", "") or self.stabilized_source_for_downstream()

    def save(self) -> None:
        SETTINGS_FILE.write_text(json.dumps(self.settings, indent=2) + "\n", encoding="utf-8")

    def remember_project_path(self) -> None:
        project_marker_file().write_text(f"{self.project_path}\n" if self.project_path else "", encoding="utf-8")

    def console_progress(self, percent: int | float, label: str) -> None:
        reporter = getattr(self.log, "progress", None)
        if reporter:
            reporter(percent, label)

    def child_process_kwargs(self) -> dict:
        """Pipe every worker line back to ARP promptly while keeping one process tree stoppable."""
        child_env = os.environ.copy()
        child_env["PYTHONUNBUFFERED"] = "1"
        allocation = (getattr(self, "settings", None) or {}).get("execution", {}).get("gpu_allocation", "")
        if allocation:
            child_env[ALLOCATION_ENV] = allocation
        # Workers print shot descriptions and file names. Without an agreed encoding the reader
        # decodes with the Windows code page, and one curly quote (UTF-8 E2 80 9D) killed it
        # mid-run: the pipe filled and the worker hung on its next print.
        child_env["PYTHONIOENCODING"] = "utf-8"
        kwargs: dict = {
            "cwd": ROOT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            # No worker reads input, but the ffmpeg they launch polls stdin for keys. Inheriting ARP's
            # console let one stray key ("c") park ffmpeg at its "Enter command:" prompt for 9 hours.
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "env": child_env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        return kwargs

    def files_for(self, stage: Stage) -> list[dict[str, str | int]]:
        exts = VIDEO_EXTS | IMAGE_EXTS | TEXT_EXTS
        scoped_prefixes = self.stage_file_prefixes(stage.key)
        out = []
        for folder_text in stage.folders:
            folder = ROOT / folder_text
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in exts and self.stage_file_matches(stage.key, path, scoped_prefixes):
                    try:
                        stat = path.stat()
                        preview = file_preview(path)
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        self.log.append(f"Skipped unreadable file while refreshing {stage.title}: {rel(path)} ({exc})")
                        continue
                    out.append({"path": rel(path), "size": stat.st_size, "mtime": int(stat.st_mtime), "preview": preview})
        return sorted(out, key=lambda item: str(item["path"]).lower())

    def stage_file_prefixes(self, stage_key: str) -> tuple[str, ...]:
        source = self.settings.get("global", {}).get("source", "")
        if stage_key == "outpaint" and source:
            # Outpaint artifacts are now named <sourceword>_<tag>_<key>.<ext>, so scope the
            # Outpainting tab's file list to the source's first word.
            return (aid.source_word(resolve(source).name),)
        return ()

    def stage_file_matches(self, stage_key: str, path: Path, prefixes: tuple[str, ...]) -> bool:
        if stage_key != "outpaint" or not prefixes:
            return True
        name = path.stem
        return any(name == prefix or name.startswith(prefix + "_") for prefix in prefixes)

    def audio_stems_state(self) -> list[dict[str, str | int | bool]]:
        source_text = self.soundtrack_source_for()
        if not source_text:
            return []
        source = resolve(source_text)
        work_dir = ROOT / ".cache" / "audio" / safe_stem(source.name)
        stems = (
            ("music", "Music stem", "music_stem.wav"),
            ("sfx", "Sound effects stem", "sfx_stem.wav"),
            ("mixed", "Mixed soundtrack", "mixed.wav"),
        )
        rows = []
        for key, label, filename in stems:
            path = work_dir / filename
            exists = path.exists() and path.is_file()
            size = path.stat().st_size if exists else 0
            try:
                path_text = path.resolve().relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                path_text = str(path.resolve())
            rows.append({"key": key, "label": label, "path": path_text, "exists": exists, "size": size})
        return rows

    def progress(self) -> list[dict[str, str]]:
        rows = []
        for stage in self.active_stages():
            expected = [resolve(path) for path in self.expected_outputs(stage.key) if path]
            existing = [path for path in expected if path.exists()]
            ready = bool(expected) and len(existing) == len(expected)
            latest = max(existing, key=lambda path: path.stat().st_mtime_ns) if existing else None
            rows.append({"stage": stage.title, "status": "Ready" if ready else "Waiting", "latest": rel(latest) if latest else ""})
        return rows

    def phase_progress(self) -> dict:
        current = self.estimate_running_progress()
        stages = []
        completed = 0.0
        active_label = ""
        active = self.active_stages()
        for stage in active:
            title = stage.title
            latest = next((item["latest"] for item in self.progress() if item["stage"] == title), "")
            if self.running_stage_key == stage.key and current:
                percent = current["percent"]
                label = current["label"]
                active_label = label
            elif latest:
                percent = 100
                label = "Ready"
            else:
                percent = 0
                label = "Waiting"
            completed += percent / 100
            stages.append({"key": stage.key, "stage": title, "percent": percent, "label": label})
        global_percent = int(round((completed / max(1, len(active))) * 100))
        global_label = f"{global_percent}% complete"
        if active_label:
            global_label = f"{global_label} - {active_label}"
        return {"global": {"percent": global_percent, "label": global_label}, "stages": stages}

    def estimate_running_progress(self) -> dict:
        if not self.running_stage_key:
            return {}
        elapsed = max(0.0, time.time() - self.run_started_at)
        log_text = "\n".join(self.log[-300:])
        lower = log_text.lower()
        download_status = download_progress_status(log_text)
        download_percent = int(download_status["percent"]) if download_status else None
        install_status = install_progress_status(log_text)
        install_percent = int(install_status["percent"]) if install_status else None
        percent = min(90, 5 + int(elapsed / 60 * 20))
        label = "Running"
        if self.running_stage_key == "stabilize":
            label = "Analysing shot motion"
            total = first_int_after(log_text, "detected ")
            current = 0
            for line in log_text.splitlines():
                if not line.startswith("Shot ") or ": stabilizing" not in line:
                    continue
                try:
                    current = max(current, int(line.split("Shot ", 1)[1].split(":", 1)[0]))
                except (IndexError, ValueError):
                    pass
            if total and current:
                percent = max(percent, min(90, 15 + int(((current - 0.5) / total) * 75)))
                label = f"Stabilizing shot {current}/{total}"
            if "joining stabilized shots" in lower:
                percent, label = max(percent, 94), "Joining stabilized shots"
            if "restoring source audio" in lower:
                percent, label = max(percent, 97), "Restoring source audio"
            if "wrote stabilized video" in lower or "reuse stabilized video" in lower:
                percent, label = 100, "Stabilized video ready"
        elif self.running_stage_key == "outpaint":
            chunk = outpaint_chunk_progress(log_text)
            milestones = [
                ("checking model", 8, "Checking models"),
                ("downloading model", 10, "Downloading models"),
                ("downloaded:", 11, "Model download complete"),
                ("preparing expanded outpaint canvas", 12, "Preparing expanded canvas"),
                ("reuse prepared outpaint input", 20, "Prepared input reused"),
                ("wrote prepared outpaint input", 20, "Prepared input written"),
                ("prepared expanded canvas for comfyui", 25, "Prepared for ComfyUI"),
                ("splitting prepared canvas", 28, "Splitting into chunks"),
                ("waiting for comfyui", 30, "Waiting for ComfyUI"),
                ("queued comfyui prompt", 40, "Queued in ComfyUI"),
                ("outpaint chunk", 42, "Outpainting chunks"),
                ("wrote raw comfy render", 82, "Raw outpaint render written"),
                ("reuse raw comfy render", 82, "Raw outpaint render reused"),
                ("wrote outpainted video", 100, "Outpainted video written"),
            ]
            for token, value, text in milestones:
                if token in lower and value >= percent:
                    percent, label = value, text
            if download_percent is not None and download_percent < 100:
                percent = max(percent, min(34, 10 + int(download_percent * 0.24)))
                label = f"Downloading model {download_percent}%{download_eta_label(download_status)}"
            elif install_percent is not None and install_percent < 100:
                percent = max(percent, min(39, 34 + int(install_percent * 0.05)))
                label = f"Installing model {install_percent}%"
            if chunk["total"] and percent < 100:
                rendering = chunk["current"] > chunk["done"] and ("queued comfyui prompt" in lower or "sending prompt nodes" in lower)
                active_fraction = 0.5 if rendering else 0.2 if chunk["current"] > chunk["done"] else 0.0
                chunk_fraction = min(1.0, (chunk["done"] + active_fraction) / chunk["total"])
                percent = max(percent, min(95, 35 + int(chunk_fraction * 55)))
                eta = outpaint_eta_label(elapsed, chunk["done"], chunk["current"], chunk["total"])
                if chunk["done"] >= chunk["total"]:
                    label = f"Chunks complete, finalizing{eta}"
                elif rendering:
                    label = f"Chunk {chunk['current']}/{chunk['total']} rendering in ComfyUI ({chunk['done']} done){eta}"
                else:
                    label = f"Chunk {chunk['current']}/{chunk['total']} ({chunk['done']} done){eta}"
            # Stitching re-encodes each chunk's kept frames and finalizing is one whole-clip
            # encode; their own progress lines replace the chunk label so the bar keeps moving
            # after the last chunk.
            stitched, stitch_total = 0, 0
            for line in log_text.splitlines():
                if line.startswith("Stitch chunk ") and "/" in line:
                    try:
                        left, right = line[len("Stitch chunk "):].split(":", 1)[0].split("/", 1)
                        stitched, stitch_total = int(left), int(right)
                    except ValueError:
                        pass
            if stitch_total and percent < 100:
                percent = max(percent, 90 + (stitched - 1) * 4 // stitch_total)
                label = f"Stitching chunk {stitched}/{stitch_total}"
            for marker, floor, span, text in (
                ("Stitch progress:", 90, 4, "Stitching outpainted video"),
                ("Finalize progress:", 94, 5, "Finalizing outpainted video"),
            ):
                encode = marker_progress_status(log_text, marker)
                if encode and percent < 100:
                    percent = max(percent, floor + int(encode["percent"]) * span // 100)
                    label = f"{text} {encode['percent']}%{download_eta_label(encode)}"
        elif self.running_stage_key == "shots":
            if "detected " in lower:
                percent, label = max(percent, 75), "Shots detected"
            if "wrote manifest" in lower:
                percent, label = 100, "Manifest written"
        elif self.running_stage_key == "references":
            rows = 0
            if self.running_reference_index is not None:
                label = f"Regenerating shot {self.running_reference_index + 1}"
                if "queued comfyui prompt" in lower or "waiting for comfyui" in lower:
                    percent = max(percent, 35)
                    label = f"Shot {self.running_reference_index + 1}: waiting for ComfyUI"
                if "copied comfyui output" in lower or "wrote " in lower:
                    percent = max(percent, 85)
                    label = f"Shot {self.running_reference_index + 1}: saving reference"
                if "regenerated colour reference" in lower or "finished with exit code 0" in lower:
                    percent = 100
                    label = f"Shot {self.running_reference_index + 1}: complete"
            else:
                reference_log = log_text
                for marker in ("scripts\\qwen_colorize_references.py", "scripts/qwen_colorize_references.py"):
                    index = reference_log.rfind(marker)
                    if index >= 0:
                        reference_log = reference_log[index:]
                        break
                rows = first_int_after(reference_log, "Rows:")
                done = min(rows, count_lines_matching(reference_log, ("Reuse ", "Wrote "))) if rows else 0
            if rows:
                percent = min(99, int((done / rows) * 100))
                label = f"{done}/{rows} references"
            elif download_percent is not None and download_percent < 100:
                percent = max(percent, min(30, 5 + int(download_percent * 0.25)))
                label = f"Downloading model {download_percent}%{download_eta_label(download_status)}"
            elif install_percent is not None and install_percent < 100:
                percent = max(percent, min(35, 30 + int(install_percent * 0.05)))
                label = f"Installing model {install_percent}%"
        elif self.running_stage_key == "colour":
            colour_log = log_text
            for marker in ("scripts\\colorize_video.py", "scripts/colorize_video.py"):
                index = colour_log.rfind(marker)
                if index >= 0:
                    colour_log = colour_log[index:]
                    break
            colour_lower = colour_log.lower()
            segment = 0
            total = 0
            for line in colour_log.splitlines():
                marker = "Colorize segment "
                if marker not in line:
                    continue
                tail = line.split(marker, 1)[1].split(" ", 1)[0]
                if "/" not in tail:
                    continue
                try:
                    left, right = tail.split("/", 1)
                    segment = int(left.strip())
                    total = max(total, int(right.strip()))
                except ValueError:
                    pass
            if segment and total:
                percent = max(percent, min(99, int(((segment - 1) / total) * 100)))
                label = f"Colorizing segment {segment}/{total}"
            if "reuse colorized video" in colour_lower:
                percent, label = max(percent, 75), "Existing colorized video reused"
            if "finished with exit code 0" in colour_lower:
                percent, label = 100, "Colorization complete"
            elif download_percent is not None and download_percent < 100:
                percent = max(percent, min(30, 5 + int(download_percent * 0.25)))
                label = f"Downloading model {download_percent}%{download_eta_label(download_status)}"
            elif install_percent is not None and install_percent < 100:
                percent = max(percent, min(35, 30 + int(install_percent * 0.05)))
                label = f"Installing model {install_percent}%"
        elif self.running_stage_key == "recomp":
            label = "Compositing"
            if self.recomp_progress_run != self.run_started_at:
                self.recomp_progress_run = self.run_started_at
                self.recomp_total_frames = 0
            composite = recomp_progress(log_text)
            if composite["total"]:
                self.recomp_total_frames = composite["total"]
            total = self.recomp_total_frames
            if total and composite["current"]:
                current = min(composite["current"], total)
                percent = max(percent, min(99, 5 + int((current / total) * 94)))
                label = f"Compositing frame {current}/{total}"
            if "wrote composite" in lower:
                percent, label = 100, "Composite written"
        elif self.running_stage_key == "audio":
            label = "Creating audio track"
            milestones = [
                ("checking model", 5, "Checking audio models"),
                ("downloading model", 7, "Downloading audio models"),
                ("waiting for comfyui", 9, "Waiting for ComfyUI"),
                ("detecting scenes", 12, "Detecting scenes"),
                ("captioning scene", 18, "Captioning scenes (Qwen-VL)"),
                ("composing music cue", 30, "Composing music"),
                ("wrote music stem", 55, "Music ready"),
                ("preparing sfx proxy", 58, "Preparing SFX proxies"),
                ("generating sfx chunk", 62, "Generating sound effects (MMAudio)"),
                ("wrote sfx stem", 85, "Sound effects ready"),
                ("mixing audio stems", 90, "Mixing stems"),
                ("muxing soundtrack", 96, "Muxing soundtrack"),
                ("wrote soundtrack", 100, "Soundtrack written"),
                ("reuse soundtrack", 100, "Soundtrack ready"),
            ]
            for token, value, text in milestones:
                if token in lower and value >= percent:
                    percent, label = value, text
            if download_percent is not None and download_percent < 100:
                percent = max(percent, min(17, 7 + int(download_percent * 0.1)))
                label = f"Downloading audio model {download_percent}%{download_eta_label(download_status)}"
            elif install_percent is not None and install_percent < 100:
                percent = max(percent, min(22, 17 + int(install_percent * 0.05)))
                label = f"Installing audio model {install_percent}%"
        elif self.running_stage_key == "upscale":
            # Keep the full current upscale run in view. Long FFmpeg/ComfyUI output can push the
            # original chunk plan outside the generic 300-line window, while older upscale runs
            # must not contribute completed chunks to this one.
            upscale_log = "\n".join(self.log)
            start = max(
                upscale_log.rfind("scripts\\upscale_video.py"),
                upscale_log.rfind("scripts/upscale_video.py"),
            )
            if start >= 0:
                upscale_log = upscale_log[start:]
            # The CQ Enhancer runs a whole chunked pass before its finishing upscaler runs
            # another; each pass reports on its own half of the bar.
            cq_phase = ""
            finish_start = upscale_log.lower().rfind("finishing cq-enhanced video with")
            if finish_start >= 0:
                upscale_log = upscale_log[finish_start:]
                cq_phase = "finish"
            elif "enhancing with ltx 2.5 cq" in upscale_log.lower():
                cq_phase = "enhance"
            upscale_lower = upscale_log.lower()
            label = "Upscaling"
            milestones = [
                ("splitting upscaling into", 8, "Splitting into chunks"),
                ("queueing flashvsr", 20, "Queueing FlashVSR in ComfyUI"),
                ("queueing seedvr2", 20, "Queueing SeedVR2 in ComfyUI"),
                ("detecting shot cuts so flashvsr+", 3, "Detecting shot cuts for chunk joins"),
                ("chunk(s) to render", 9, "Loading FlashVSR+"),
                ("queued comfyui prompt", 40, "Queued in ComfyUI"),
                ("sending prompt nodes", 42, "Sending FlashVSR prompt"),
                ("sending seedvr2 prompt nodes", 42, "Sending SeedVR2 prompt"),
                ("sending ltx 2.5 upscale prompt nodes", 42, "Sending LTX 2.5 prompt"),
                ("sending ltx 2.5 cq enhancer prompt nodes", 42, "Sending LTX 2.5 CQ prompt"),
                ("stitching upscaled chunks", 96, "Stitching upscaled chunks"),
                ("muxing original audio", 98, "Muxing original audio"),
                ("wrote upscaled video", 100, "Upscaled video written"),
                ("reuse upscaled video", 100, "Upscaled video ready"),
            ]
            for token, value, text in milestones:
                if token in upscale_lower and value >= percent:
                    percent, label = value, text
            chunk = upscale_chunk_progress(upscale_log)
            if chunk["total"] and percent < 100:
                rendering = chunk["current"] > chunk["done"] and ("queued comfyui prompt" in upscale_lower or "sending prompt nodes" in upscale_lower)
                # A finite chunk plan is more trustworthy than the elapsed-time fallback. The old
                # max() made any run longer than a few minutes jump to 90%, even on its first chunk.
                # Credit completed chunks plus live tile/node progress from ComfyUI. Keep a small
                # active minimum for older servers where that finer-grained signal is unavailable.
                reported_fraction = chunk.get("active_percent", 0) / 100.0
                active_fraction = max(0.08, reported_fraction) if rendering else 0.02 if chunk["current"] > chunk["done"] else 0.0
                chunk_fraction = min(1.0, (chunk["done"] + active_fraction) / chunk["total"])
                percent = min(94, 10 + int(chunk_fraction * 84))
                eta = outpaint_eta_label(elapsed, chunk["done"], chunk["current"], chunk["total"])
                values = self.settings.get("upscale", {})
                active_note = ""
                if chunk.get("active_total", 0):
                    active_note = f"; live pass {chunk['active_value']}/{chunk['active_total']}"
                tile_note = active_note
                try:
                    method = upscale_backend(values)
                    if method == "flashvsr" and is_true(values, "flashvsr_tiled_dit", "true"):
                        columns, rows = spatial_tile_grid(
                            int(values.get("target_width", "0") or 0),
                            int(values.get("target_height", "0") or 0),
                            int(values.get("flashvsr_tile_size", "256") or 256),
                            int(values.get("flashvsr_tile_overlap", "24") or 24),
                        )
                        tile_note += f"; {columns}x{rows} spatial tiles/pass"
                    elif method == "seedvr2" and is_true(values, "seedvr2_tiled_vae", "true"):
                        columns, rows = spatial_tile_grid(
                            int(values.get("target_width", "0") or 0),
                            int(values.get("target_height", "0") or 0),
                            int(values.get("seedvr2_vae_tile_size", "512") or 512),
                            int(values.get("seedvr2_vae_tile_overlap", "64") or 64),
                        )
                        tile_note += f"; {columns}x{rows} VAE tiles/pass"
                except (TypeError, ValueError):
                    tile_note = ""
                if chunk["done"] >= chunk["total"]:
                    percent = 94
                    label = "Upscale chunks complete, preparing stitch"
                    if "stitching upscaled chunks" in upscale_lower:
                        percent, label = 96, "Upscale chunks complete, stitching"
                    if "muxing original audio" in upscale_lower:
                        percent, label = 98, "Muxing original audio"
                elif rendering:
                    label = f"Upscale chunk {chunk['current']}/{chunk['total']} rendering in ComfyUI ({chunk['done']} done{tile_note}){eta}"
                else:
                    label = f"Upscale chunk {chunk['current']}/{chunk['total']} ({chunk['done']} done{tile_note}){eta}"
            plus = flashvsr_plus_progress(upscale_log)
            if plus and percent < 94 and "stitching upscaled chunks" not in upscale_lower:
                # The worker counts frames over the whole film (reused chunks included) and times
                # only this run's rendering, so its ETA holds up after a resume.
                percent = min(94, 10 + int(plus["fraction"] * 84))
                label = (
                    f"FlashVSR+ chunk {plus['chunk']} ({plus['frame']}/{plus['frames']} frames); "
                    f"film {int(plus['done']):,}/{int(plus['total']):,} frames ({plus['percent']}%), "
                    f"{plus['fps']} fps, ETA {plus['eta']}"
                )
            delivery = delivery_progress(upscale_log)
            if delivery and "wrote upscaled video" not in upscale_lower:
                percent = 98 if delivery["fraction"] >= 1 else min(97, 94 + int(delivery["fraction"] * 3))
                label = f"Encoding delivery MP4: {int(delivery['done']):,}/{int(delivery['total']):,} frames" + (f", ETA {delivery['eta']}" if delivery.get("eta") else "")
            if cq_phase == "enhance":
                percent = min(49, percent // 2)
                label = "CQ enhance: " + label.replace("Upscale chunk", "chunk")
            elif cq_phase == "finish" and percent < 100:
                percent = 50 + percent // 2
                label = "Finishing: " + label
        return {"key": self.running_stage_key, "stage": self.running_stage, "percent": percent, "label": label}

    def state(self, view: str = "", retry_section: bool = False) -> dict:
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            settings_snapshot = json.loads(json.dumps(self.settings))
            source_text = settings_snapshot.get("global", {}).get("source", "")
            source_media = self.source_media_state(source_text)
            section = source_section_state(settings_snapshot)
            # The Outpainting page reads the trimmed section clip. Trimming a long section takes
            # minutes, so it runs in the background and the page shows its progress meanwhile.
            section_job = source_section_job_state(settings_snapshot, retry_section) if view == "outpaint" else {"pending": False}
            outpaint_ready = view == "outpaint" and not section_job["pending"] and not section_job.get("error")
            aspect_preview, aspect_preview_frame = aspect_preview_frame_for_settings(settings_snapshot) if outpaint_ready else (source_media["aspect_preview"], 0)
            outpaint_chunks = outpaint_chunks_state(settings_snapshot) if outpaint_ready else {"manifest": "", "rows": []}
            cache = cache_state() if view == "cache" else {}
            payload = {
                "root": str(ROOT),
                "version": APP_VERSION,
                # Only the open tab's generic stage page (drawStage) shows a file list; walking
                # every stage's folders on each poll cost seconds on large projects.
                "stages": [
                    stage.__dict__ | {"files": self.files_for(stage) if stage.key == view and view not in CUSTOM_PAGE_VIEWS else []}
                    for stage in (*self.active_stages(), output_stage())
                ],
                "settings": settings_snapshot,
                "progress": self.progress(),
                "phase_progress": self.phase_progress(),
                "expected_outputs": {stage.key: self.expected_outputs(stage.key) for stage in (*self.active_stages(), output_stage())},
                "existing_outputs": {stage.key: self.existing_outputs(stage.key) for stage in (*self.active_stages(), output_stage())},
                "cleanup_comparison": self.cleanup_comparison_state(),
                "stabilization_comparison": self.stabilization_comparison_state(),
                "reference_luminance": {"enabled": False, "plan": [], "matched_shots": 0},
                "upscale_preview": self.upscale_preview_state(),
                "upscale_auto_target": self.upscale_auto_target_state() if view == "upscale" else "",
                "output_selection": self.output_selection_state(),
                "source_previews": source_media["previews"],
                "source_info": source_media["info"],
                "source_sequence": sequence_state(settings_snapshot),
                "source_playback": settings_snapshot.get("global", {}).get("source_sequence_preview", "") or source_media.get("playback", "") or source_text,
                "source_section": section,
                "source_section_job": section_job,
                "project_path": str(self.project_path) if self.project_path else "",
                "source_monochrome": source_media["monochrome"],
                "source_analysis": source_media["analysis"],
                "aspect_preview": aspect_preview,
                "aspect_preview_frame": aspect_preview_frame,
                "custom_outpaint_mask": custom_outpaint_mask_state(settings_snapshot) if outpaint_ready else {},
                "frame_outpaint_masks": frame_outpaint_masks_state(settings_snapshot) if outpaint_ready else {},
                "outpaint_chunks": outpaint_chunks,
                "shot_views": {"manifest": "", "rows": []},
                "audio_stems": self.audio_stems_state() if view == "audio" else [],
                "cache": cache,
                "system_status": system_status(),
                "running": running,
                "running_stage": self.running_stage,
                "running_reference": {
                    "manifest": self.running_reference_manifest,
                    "index": self.running_reference_index,
                } if self.running_reference_index is not None else None,
                "log": "\n".join(self.log[-800:]),
                "log_count": len(self.log),
            }
        if view in {"shots", "references", "colour", "upscale"}:
            payload["shot_views"] = shot_views(settings_snapshot, view)
        if view == "recomp":
            values = settings_snapshot.get("recomp", {})
            manifest_text = values.get("manifest", "")
            enabled = is_true(values, "reference_luminance_match", "false")
            plan = []
            error = ""
            if enabled and manifest_text:
                try:
                    manifest = resolve(manifest_text)
                    strength = float(values.get("reference_luminance_strength", "70") or 70)
                    plan = reference_luma.reference_luminance_plan(manifest, manifest_fps(manifest), strength)
                except Exception as exc:
                    error = str(exc)
            payload["recomp_layout"] = recomp_preview_layout(settings_snapshot)
            payload["reference_luminance"] = {
                "enabled": enabled,
                "plan": plan,
                "matched_shots": sum(1 for item in plan if item.get("matched")),
                "error": error,
            }
        return payload

    def update_settings(self, stage: str, values: dict[str, str]) -> None:
        if stage == "execution":
            values = dict(values)
            if "cpu_limit_percent" in values:
                values["cpu_limit_percent"] = str(cpu_limit_percent(values["cpu_limit_percent"]))
            if "gpu_allocation" in values:
                _, values["gpu_allocation"] = parse_allocation(str(values["gpu_allocation"]))
        previous_source = self.settings.get("global", {}).get("source", "") if stage == "global" else ""
        if stage == "global" and "source" in values:
            if str(values.get("source", "")) != previous_source and "source_images" not in values:
                values = dict(values)
                values.update({"source_images": "", "source_sequence_preview": ""})
            source = resolve_video_source(str(values.get("source", "")))
            if source.exists() and str(source) != str(values.get("source", "")):
                values = dict(values)
                values["source"] = str(source)
                self.log.append(f"Resolved source material path to: {source}")
            if str(values.get("source", "")) != previous_source:
                values = dict(values)
                values["section_start"] = "0"
                values["section_end"] = source_duration_text(source) if source.exists() else ""
                if source.exists():
                    signature = source_signature(str(source))
                    if signature is not None and "colorize" not in values:
                        tone_default: bool | None = None
                        with self.source_analysis_lock:
                            tone_key = source_analysis_key(signature)
                            cached_analysis = self.source_analysis_results.get(tone_key)
                            if cached_analysis is None:
                                self.source_tone_default_keys.add(tone_key)
                            else:
                                tone_default = bool(cached_analysis.get("monochrome", True))
                                self.source_tone_default_keys.discard(tone_key)
                        if tone_default is not None:
                            values.setdefault("colorize", "true" if tone_default else "false")
                    global_defaults, stage_defaults = source_defaults_for(source)
                    for key, value in global_defaults.items():
                        values.setdefault(key, value)
                    for stage_key, defaults in stage_defaults.items():
                        self.settings.setdefault(stage_key, {}).update(defaults)
                    if global_defaults:
                        labels = [
                            f"Outpainting {'on' if global_defaults.get('expand_outpaint') == 'true' else 'off'}",
                            f"Upscaling {'on' if global_defaults.get('upscale') == 'true' else 'off'}",
                            f"Soundtrack {'on' if global_defaults.get('add_soundtrack') == 'true' else 'off'}",
                        ]
                        self.log.append(f"Applied source-based workflow defaults: {', '.join(labels)}.")
        if stage == "global" and "colorize" in values and str(values.get("source", "")) == previous_source:
            signature = source_signature(previous_source)
            if signature is not None:
                with self.source_analysis_lock:
                    self.source_tone_default_keys.discard(source_analysis_key(signature))
        if stage == "global" and {"section_start", "section_end"} & set(values) and str(values.get("source", previous_source)) == previous_source:
            fps = float(video_metrics(resolve_video_source(previous_source)).get("fps") or 0) if previous_source else 0.0
            values = {key: snap_section_time(value, fps) if key in {"section_start", "section_end"} else value for key, value in values.items()}
        self.settings.setdefault(stage, {}).update({key: str(value) for key, value in values.items()})
        if stage == "global" and {"source", "section_start", "section_end"} & set(values):
            self.log.append(f"Loading source material: {values.get('source')}")
            self.clear_derived_stage_inputs()
            self.hydrate_stage_inputs("global")
        elif stage == "global" and ({"cleanup", "stabilize", "colorize", "expand_outpaint", "upscale"} & set(values)):
            self.hydrate_stage_inputs("global")
        elif stage == "colour" and "method" in values:
            if values.get("method") in {"deepexemplar", "colormnet", "cmnet2", "ltx", "openai", *H3_COLOR_MODELS}:
                self.settings.setdefault("recomp", {})["colorization_method"] = str(values["method"])
            self.hydrate_stage_inputs("colour")
        elif stage == "recomp" and "colorization_method" in values:
            preferred = colorized_output_for_manifest(self.settings.get("colour", {}).get("manifest", ""), str(values.get("colorization_method", "deepexemplar")))
            if preferred:
                self.settings.setdefault("recomp", {})["colorized_video"] = preferred
        if stage == "upscale":
            self.apply_auto_upscale_target()
        if stage == "shots" and "outpainted_video" in values:
            manifest = manifest_for_outpainted(values.get("outpainted_video", ""))
            self.settings.setdefault("references", {}).setdefault("manifest", manifest)
            self.settings.setdefault("colour", {}).setdefault("manifest", manifest)
        self.save()

    def select_source_paths(self, selected: list[str], fps: str = "24") -> dict:
        if not selected:
            return {"path": "", "paths": []}
        paths = [resolve(path) for path in selected]
        videos = [path for path in paths if path.suffix.lower() in VIDEO_EXTS]
        images = [path for path in paths if path.suffix.lower() in IMAGE_EXTS]
        if len(paths) == 1 and len(videos) == 1:
            self.update_settings(
                "global",
                {"source": rel(videos[0]), "source_images": "", "source_sequence_preview": ""},
            )
            return {"path": self.settings["global"]["source"], "paths": [rel(videos[0])], "kind": "video"}
        if len(images) != len(paths):
            raise RuntimeError("Choose one video, or select only image files for an image sequence.")
        ffmpeg = local_tool("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Run install_windows.bat to install local FFmpeg for image-sequence sources.")
        self.log.append(f"Importing {len(images)} selected images as a source sequence at {fps} fps.")
        sequence = prepare_image_sequence(images, fps, ffmpeg, progress=self.console_progress)
        self.update_settings(
            "global",
            {
                "source": sequence["source"],
                "source_images": sequence["images_json"],
                "source_sequence_fps": sequence["fps"],
                "source_sequence_preview": sequence["playback"],
            },
        )
        self.log.append(
            f"Imported {sequence['count']} image frames ({', '.join(sequence['formats'])}) as: {sequence['source']}"
        )
        return {"path": sequence["source"], "paths": sequence["images"], "kind": "images", "sequence": sequence}

    def update_source_sequence_fps(self, fps: str) -> dict:
        images = parse_image_paths(self.settings.get("global", {}).get("source_images", ""))
        if not images:
            raise RuntimeError("The current source is not an image sequence.")
        return self.select_source_paths([str(path) for path in images], fps)

    def source_media_state(self, source_text: str) -> dict:
        signature = source_signature(source_text)
        if signature is None:
            if source_text:
                source = resolve(source_text)
                self.log.append(f"Source analysis skipped; file was not found or is not a supported video: {source}")
            return {"previews": [], "info": {}, "monochrome": True, "aspect_preview": "", "playback": "", "analysis": {}}

        key = source_analysis_key(signature)
        basic_info = {"file": rel(Path(signature[0])), "size": human_size(signature[1])}
        with self.source_analysis_lock:
            result = self.source_analysis_results.get(key)
            status = self.source_analysis_status.get(key)
            if result:
                analysis = dict(status or {})
                analysis.update({"ready": True, "message": "Source analysis complete"})
                return {
                    "previews": result.get("previews", []),
                    "info": result.get("info", basic_info),
                    "monochrome": result.get("monochrome", True),
                    "aspect_preview": result.get("aspect_preview", ""),
                    "playback": result.get("playback", "") or source_text,
                    "analysis": analysis,
                }
            if key not in self.source_analysis_threads:
                self.source_analysis_threads.add(key)
                self.source_analysis_status[key] = {
                    "ready": False,
                    "percent": 1,
                    "message": "Queued source analysis",
                    "source": signature[0],
                }
                thread = threading.Thread(target=self.analyze_source_media, args=(signature, key), daemon=True)
                thread.start()
                status = self.source_analysis_status[key]

        return {
            "previews": [],
            "info": basic_info,
            "monochrome": True,
            "aspect_preview": "",
            "playback": browser_playback_for(source_text, create=False) or source_text,
            "analysis": dict(status or {"ready": False, "percent": 1, "message": "Queued source analysis"}),
        }

    def set_source_analysis_status(self, key: str, percent: int, message: str, ready: bool = False) -> None:
        with self.source_analysis_lock:
            current = dict(self.source_analysis_status.get(key, {}))
            current.update({"ready": ready, "percent": percent, "message": message})
            self.source_analysis_status[key] = current
        if message and not ready:
            self.console_progress(percent, message)

    def analyze_source_media(self, signature: tuple[str, int, int], key: str) -> None:
        source = Path(signature[0])
        info: dict[str, str] = {"file": rel(source), "size": human_size(signature[1])}
        previews: list[str] = []
        monochrome = True
        aspect = ""
        playback = ""
        try:
            self.set_source_analysis_status(key, 8, "Reading basic source metadata")
            info.update(ffprobe_basic_info(source))

            self.set_source_analysis_status(key, 35, "Generating a few source preview frames")
            previews = list(source_previews_for_analysis(signature, info, lambda percent, message: self.set_source_analysis_status(key, percent, message)))

            # Publish metadata/stills immediately. A long archival AVI can take a
            # while to proxy, and that should not hide the screenshots which are
            # already available.
            with self.source_analysis_lock:
                self.source_analysis_results[key] = {
                    "previews": previews,
                    "info": info,
                    "monochrome": monochrome,
                    "aspect_preview": aspect,
                    "playback": "",
                }

            self.set_source_analysis_status(key, 68, "Checking whether the source is black and white")
            monochrome = source_monochrome_cached(*signature)
            with self.source_analysis_lock:
                apply_tone_default = key in self.source_tone_default_keys
                self.source_tone_default_keys.discard(key)
            if apply_tone_default:
                self.apply_detected_source_tone(signature[0], monochrome)

            try:
                playback = browser_playback_for(
                    str(source), create=True,
                    progress=lambda percent, message: self.set_source_analysis_status(key, percent, message),
                )
            except Exception as exc:
                # Playback proxies are a convenience for the embedded browser. A
                # failed proxy must not suppress metadata/tone analysis or make a
                # perfectly usable processing source appear invalid.
                playback = ""
                self.log.append(f"Could not create browser playback proxy for {source}: {exc}")

            with self.source_analysis_lock:
                self.source_analysis_results[key] = {
                    "previews": previews,
                    "info": info,
                    "monochrome": monochrome,
                    "aspect_preview": aspect,
                    "playback": playback,
                }
                self.source_analysis_status[key] = {
                    "ready": True,
                    "percent": 100,
                    "message": "Source analysis complete",
                    "source": signature[0],
                }
                self.source_analysis_threads.discard(key)
            self.log.append(f"Source analysis complete: {source}")
        except Exception as exc:
            with self.source_analysis_lock:
                self.source_analysis_status[key] = {
                    "ready": False,
                    "percent": 100,
                    "message": f"Source analysis failed: {exc}",
                    "source": signature[0],
                }
                self.source_analysis_threads.discard(key)
            self.log.append(f"Source analysis failed for {source}: {exc}")

    def apply_detected_source_tone(self, source_path: str, monochrome: bool) -> None:
        with self.lock:
            selected = self.settings.get("global", {}).get("source", "")
            current = resolve_video_source(selected) if selected else None
            if not current or str(current) != source_path:
                return
            self.settings.setdefault("global", {})["colorize"] = "true" if monochrome else "false"
            self.hydrate_stage_inputs("global")
            self.save()

    def clear_overview(self) -> None:
        last_browse_dir = self.settings.get("global", {}).get("last_browse_dir", "")
        execution = self.settings.get("execution", {})
        self.settings = default_settings(include_newest_source=False)
        self.settings["execution"].update(execution)
        with self.source_analysis_lock:
            self.source_tone_default_keys.clear()
        if last_browse_dir:
            self.settings.setdefault("global", {})["last_browse_dir"] = last_browse_dir
        self.log.append("Cleared project settings from the Overview.")
        self.save()

    def save_project(self, save_as: bool = False) -> dict[str, str]:
        if save_as or not self.project_path:
            suggested = project_save_suggestion(self.settings, self.project_path)
            selected = browse_path("project_save", str(suggested))
            if not selected:
                return {"path": ""}
            path = resolve(selected)
            if path.suffix.lower() != ".arpp":
                path = path.with_suffix(".arpp")
            self.project_path = path
        else:
            path = self.project_path
        self.log.append(f"Saving ARP project: {path}")
        # Record the chunk plan's path so a later rename can carry it (and its guides) over.
        chunk_manifest = outpaint_chunk_manifest_for(self.outpaint_source_for(), self.settings.get("outpaint", {})) if self.outpaint_enabled() else ""
        if chunk_manifest and resolve(chunk_manifest).is_file():
            self.settings.setdefault("outpaint", {})["manifest"] = chunk_manifest
            # Projects only bundle files inside ARP's folder.
            import_outside_guide_images(resolve(chunk_manifest))
        write_project_file(path, self.settings)
        self.remember_project_path()
        self.log.append(f"Saved ARP project: {path}")
        return {"path": str(path)}

    def load_project(self) -> dict[str, str]:
        selected = browse_path("project_open", "")
        if not selected:
            return {"path": ""}
        path = resolve(selected)
        self.log.append(f"Loading ARP project: {path}")
        loaded = read_project_file(path)
        self.settings = loaded
        self.project_path = path
        with self.source_analysis_lock:
            self.source_tone_default_keys.clear()
        self.restore_image_sequence_source()
        self.adopt_saved_project_artifacts()
        self.hydrate_stage_inputs("")
        self.save()
        self.remember_project_path()
        self.log.append(f"Loaded ARP project: {path}")
        return {"path": str(path)}

    def adopt_saved_project_artifacts(self) -> None:
        """Carry a project's saved work over to the names this build derives.

        Artifact names hash their identity, so any identity change (a new geometry version, a
        renamed section clip, a new container) renames everything downstream. A project still
        records the paths it used, so a saved file whose current-name counterpart is missing is
        adopted under the new name instead of the work silently disappearing. Must run before
        hydrate_stage_inputs, which overwrites these saved paths with derived ones.
        """
        if not self.outpaint_enabled():
            return
        source = self.outpaint_source_for()
        if not source:
            return
        settings = self.settings
        outpaint_values = settings.get("outpaint", {})
        saved_outpainted = settings.get("recomp", {}).get("outpainted_video", "") or settings.get("shots", {}).get("outpainted_video", "")
        saved_shots = next((settings.get(key, {}).get("manifest", "") for key in ("references", "recomp", "colour") if settings.get(key, {}).get("manifest", "")), "")
        current_outpainted = outpaint_output_for(source, outpaint_values.get("target_aspect", "16:9"), outpaint_values.get("target_height", "720"))
        current_shots = manifest_for_outpainted(current_outpainted)
        method = settings.get("recomp", {}).get("colorization_method", "") or settings.get("colour", {}).get("method", "deepexemplar")
        saved_chunks = outpaint_values.get("manifest", "")
        if not (saved_chunks and resolve(saved_chunks).is_file()):
            # Projects saved without the plan's path: look under the names it had before.
            older = legacy_outpaint_chunk_manifests(source, outpaint_values)
            saved_chunks = rel(older[0]) if older else saved_chunks
        pairs = [
            (saved_chunks, outpaint_chunk_manifest_for(source, outpaint_values)),
            (saved_outpainted, current_outpainted),
            (saved_shots, current_shots),
            *zip(colorized_outputs_for_manifest(saved_shots, method), colorized_outputs_for_manifest(current_shots, method)),
        ]
        chunk_pair = pairs[0]
        for saved, current in pairs:
            # A default chunk plan generated by an earlier open must not hide the saved one.
            replace_existing = (
                (saved, current) == chunk_pair
                and bool(saved) and resolve(saved).is_file() and resolve(current).is_file()
                and chunk_manifest_has_user_edits(resolve(saved))
                and not chunk_manifest_has_user_edits(resolve(current))
            )
            try:
                adopted = adopt_saved_artifact(saved, current, replace_existing)
            except (OSError, subprocess.CalledProcessError) as exc:
                self.log.append(f"Could not carry {saved} over to {current}: {exc}")
                continue
            if not adopted:
                continue
            self.log.append(f"Carried older project file over to the current name: {saved} -> {adopted}")
            if adopted == current_shots and resolve(current_outpainted).exists():
                _source_video, fieldnames, rows = read_manifest_details(resolve(adopted))
                write_manifest_details(resolve(adopted), current_outpainted, fieldnames, rows)

    def adopt_other_model_shot_list(self, outpainted_text: str) -> str:
        """Carry the shot list over when the outpaint model changes; return the adopted path.

        The shot list is named after the outpainted clip, and each outpaint model names its clip
        differently, so switching model used to start Shot Detection and Reference Generation
        from nothing. The model only repaints the edges, so the shots fall on the same frames:
        the newest shot list of the same outpaint is copied, with its prompts, edits and
        reference images, and pointed at this clip. Its reference folders are copied too, so
        the two models' shot lists never edit or prune each other's images. Shot Detection then
        keeps every shot as long as the clip's length and the detection settings match.

        Moving the section's end renames the clip the same way, so with no other model's list,
        the list of the same section under its previous end is carried over. The shots fall on
        the same frames; Shot Detection then finds the last shot's new length and keeps its edits.
        """
        current_text = manifest_for_outpainted(outpainted_text)
        current = resolve(current_text) if current_text else None
        if not current or current.exists():
            return ""
        def shot_lists(clips: list[str]) -> list[tuple[Path, Path]]:
            return [
                (resolve(other), resolve(manifest))
                for other in clips
                if (manifest := manifest_for_outpainted(other)) and resolve(manifest).is_file()
            ]
        candidates = shot_lists(other_model_outpaints(outpainted_text)) or shot_lists(self.same_start_section_outpaints())
        if not candidates:
            return ""
        other_clip, saved = max(candidates, key=lambda pair: pair[1].stat().st_mtime)
        old_stem, new_stem = other_clip.stem, resolve(outpainted_text).stem
        try:
            for root in ("outpainted_references", "outpainted_references_color"):
                folder = ROOT / "intermediate" / root / old_stem
                if folder.is_dir():
                    shutil.copytree(folder, folder.with_name(new_stem), dirs_exist_ok=True)
            _source_video, fieldnames, rows = read_manifest_details(saved)
            def repoint(value):
                if not isinstance(value, str):
                    return value
                return value.replace(f"/{old_stem}/", f"/{new_stem}/").replace(f"\\{old_stem}\\", f"\\{new_stem}\\")
            rows = [{key: repoint(value) for key, value in row.items()} for row in rows]
            write_manifest_details(current, outpainted_text, fieldnames, rows)
            signature = saved.with_name(saved.name + ".sig.json")
            if signature.is_file():
                # Keeps the detection settings it was made with, so changing those still re-detects.
                shutil.copy2(signature, current.with_name(current.name + ".sig.json"))
        except OSError as exc:
            self.log.append(f"Could not carry the shot list {rel(saved)} over to {current_text}: {exc}")
            return ""
        self.log.append(f"Carried the shot list and its reference images over from the other outpaint: {rel(saved)} -> {current_text}")
        return current_text

    def same_start_section_outpaints(self) -> list[str]:
        """This outpaint as named for the section under another end time, for every model."""
        source = self.outpaint_source_for()
        if not source:
            return []
        values = self.settings.get("outpaint", {})
        clips: list[str] = []
        for section in section_clips_with_same_start(resolve_video_source(source)):
            clip = outpaint_output_for(rel(section), values.get("target_aspect", "16:9"), values.get("target_height", "720"))
            clips.extend((clip, *other_model_outpaints(clip)))
        return clips

    def clear_derived_stage_inputs(self) -> None:
        for stage_key, keys in {
            "cleanup": ("output",),
            "stabilize": ("input_video", "output"),
            "outpaint": ("source", "output", "outpainted_video", "manifest", "colorized_video"),
            "shots": ("outpainted_video", "manifest", "colorized_video"),
            "references": ("manifest", "outpainted_video", "colorized_video"),
            "colour": ("manifest", "outpainted_video", "colorized_video"),
            "recomp": ("outpainted_video", "source", "colorized_video", "output", "manifest"),
            "audio": ("input_video", "output"),
            "upscale": ("input_video", "output"),
            "output": ("output", "outpainted_video", "manifest", "colorized_video"),
        }.items():
            stage_settings = self.settings.setdefault(stage_key, {})
            for key in keys:
                stage_settings[key] = ""

    def hydrate_stage_inputs(self, completed_stage: str = "") -> None:
        clean_expected_text = self.cleanup_output()
        clean_expected = resolve(clean_expected_text) if clean_expected_text else None
        clean_ready = bool(clean_expected and clean_expected.exists())
        self.settings.setdefault("cleanup", {})["output"] = clean_expected_text
        cleaned_text = (
            rel(clean_expected) if self.cleanup_enabled() and clean_ready
            else "" if self.cleanup_enabled()
            else pipeline_source_text(self.settings)
        )
        stabilization_expected_text = self.stabilization_output()
        stabilization_expected = resolve(stabilization_expected_text) if stabilization_expected_text else None
        stabilization_ready = bool(stabilization_expected and stabilization_expected.exists())
        stabilize_settings = self.settings.setdefault("stabilize", {})
        stabilize_settings["input_video"] = cleaned_text
        stabilize_settings["output"] = stabilization_expected_text
        upstream_text = (
            rel(stabilization_expected) if self.stabilize_enabled() and stabilization_ready
            else "" if self.stabilize_enabled()
            else cleaned_text
        )

        if not self.outpaint_enabled():
            outpainted_text = upstream_text
            if outpainted_text:
                self.settings.setdefault("shots", {})["outpainted_video"] = outpainted_text
                self.settings.setdefault("recomp", {})["outpainted_video"] = ""
                manifest = manifest_for_outpainted(outpainted_text)
                self.settings.setdefault("references", {})["manifest"] = manifest
                self.settings.setdefault("colour", {})["manifest"] = manifest
                self.settings.setdefault("recomp", {})["manifest"] = manifest
                self.log.append(f"Updated Shot Detection input: {outpainted_text}")
            outpainted = None
        else:
            expected_outpainted = resolve(self.expected_outputs("outpaint")[0]) if self.expected_outputs("outpaint") else None
            if completed_stage == "global" and not (expected_outpainted and expected_outpainted.exists()):
                outpainted = None
            else:
                outpainted = expected_outpainted if expected_outpainted and expected_outpainted.exists() else None
            if outpainted:
                outpainted_text = rel(outpainted)
                self.settings.setdefault("shots", {})["outpainted_video"] = outpainted_text
                self.settings.setdefault("recomp", {})["outpainted_video"] = outpainted_text
                self.adopt_other_model_shot_list(outpainted_text)
                manifest = manifest_for_outpainted(outpainted_text)
                self.settings.setdefault("references", {})["manifest"] = manifest
                self.settings.setdefault("colour", {})["manifest"] = manifest
                self.settings.setdefault("recomp", {})["manifest"] = manifest
                self.log.append(f"Updated Shot Detection input: {outpainted_text}")
        if self.outpaint_enabled() and not outpainted:
            for stage_key in ("shots", "recomp"):
                self.settings.setdefault(stage_key, {})["outpainted_video"] = ""
            for stage_key in ("references", "colour", "recomp"):
                self.settings.setdefault(stage_key, {})["manifest"] = ""
        elif not self.outpaint_enabled() and not upstream_text:
            self.settings.setdefault("shots", {})["outpainted_video"] = ""
            for stage_key in ("references", "colour", "recomp"):
                self.settings.setdefault(stage_key, {})["manifest"] = ""
        expected_manifest = resolve(self.expected_outputs("shots")[0]) if self.expected_outputs("shots") else None
        manifest = expected_manifest if expected_manifest and expected_manifest.exists() else None
        if manifest:
            manifest_text = rel(manifest)
            self.settings.setdefault("references", {})["manifest"] = manifest_text
            self.settings.setdefault("colour", {})["manifest"] = manifest_text
            self.settings.setdefault("recomp", {})["manifest"] = manifest_text
            self.log.append(f"Updated manifest inputs: {manifest_text}")
        expected_colorized_text = self.expected_outputs("colour")[0] if self.expected_outputs("colour") else ""
        preferred_colorized_text = colorized_output_for_manifest(
            self.settings.get("colour", {}).get("manifest", ""),
            self.settings.get("recomp", {}).get("colorization_method", self.settings.get("colour", {}).get("method", "deepexemplar")),
        )
        if preferred_colorized_text and resolve(preferred_colorized_text).exists():
            expected_colorized_text = preferred_colorized_text
        expected_colorized = resolve(expected_colorized_text) if expected_colorized_text else None
        colorized = expected_colorized if expected_colorized and expected_colorized.exists() else None
        if self.colorize_enabled() and colorized:
            self.settings.setdefault("recomp", {})["colorized_video"] = rel(colorized)
        elif not self.colorize_enabled():
            self.settings.setdefault("recomp", {})["colorized_video"] = ""
        source = self.settings.get("global", {}).get("source")
        if source:
            self.settings.setdefault("recomp", {})["source"] = upstream_text
        output = recomposition_output_for(
            self.recomposition_base_input(), self.settings.get("recomp", {}).get("encoder", "h264")
        )
        if output:
            self.settings.setdefault("recomp", {})["output"] = output
        else:
            self.settings.setdefault("recomp", {})["output"] = ""
        soundtrack_source = self.soundtrack_source_for()
        if soundtrack_source:
            self.settings.setdefault("audio", {})["input_video"] = soundtrack_source
            soundtrack_output = soundtrack_output_for(soundtrack_source, self.settings.get("audio", {}))
            if soundtrack_output:
                self.settings.setdefault("audio", {})["output"] = soundtrack_output
        elif not self.soundtrack_enabled():
            self.settings.setdefault("audio", {})["input_video"] = ""
        upscale_input = self.upscale_input_for()
        if upscale_input:
            self.settings.setdefault("upscale", {})["input_video"] = upscale_input
            # The output name is keyed on the target size, so fill an automatic size first.
            self.apply_auto_upscale_target(upscale_input)
            upscale_output = upscale_output_for(upscale_input, self.settings.get("upscale", {}))
            if upscale_output:
                self.settings.setdefault("upscale", {})["output"] = upscale_output
        selected = self.output_selection_state().get("path", "")
        if selected:
            self.settings.setdefault("output", {})["output"] = selected
        self.save()

    def expected_outputs(self, stage_key: str) -> list[str]:
        values = self.settings.get(stage_key, {})
        if stage_key == "cleanup":
            if not self.cleanup_enabled():
                return []
            output = self.cleanup_output()
            return [output] if output else []
        if stage_key == "stabilize":
            if not self.stabilize_enabled():
                return []
            output = self.stabilization_output()
            return [output] if output else []
        if stage_key == "outpaint":
            if not self.outpaint_enabled():
                return []
            source = self.outpaint_source_for()
            return [outpaint_output_for(source, values.get("target_aspect", "16:9"), values.get("target_height", "720"))] if source else []
        if stage_key == "shots":
            manifest = manifest_for_outpainted(values.get("outpainted_video", ""))
            return [manifest] if manifest else []
        if stage_key == "references":
            return color_reference_outputs(values.get("manifest", ""))
        if stage_key == "colour":
            return colorized_outputs_for_manifest(values.get("manifest", ""), values.get("method", "deepexemplar"))
        if stage_key == "recomp":
            output = recomposition_output_for(
                values.get("outpainted_video", "") or values.get("source", ""), values.get("encoder", "h264")
            )
            return [output] if output else []
        if stage_key == "audio":
            source = self.soundtrack_source_for()
            output = soundtrack_output_for(source, values) if source else ""
            return [output] if output else []
        if stage_key == "upscale":
            source = self.upscale_input_for() or values.get("input_video")
            output = upscale_output_for(source, values) or values.get("output")
            return [output] if output else []
        if stage_key == "output":
            output = self.output_selection_state().get("path", "")
            return [output] if output else []
        return []

    def existing_outputs(self, stage_key: str) -> list[str]:
        return [path for path in self.expected_outputs(stage_key) if path and resolve(path).exists()]

    def existing_shot_list(self) -> str:
        """The shot list Run Whole Remaster would work from, even before Outpainting has rendered
        the clip it is named after (a new outpaint model carries the other model's list over)."""
        existing = self.existing_outputs("shots")
        if existing or not self.outpaint_enabled():
            return existing[0] if existing else ""
        source = self.outpaint_source_for()
        if not source:
            return ""
        values = self.settings.get("outpaint", {})
        clip = outpaint_output_for(source, values.get("target_aspect", "16:9"), values.get("target_height", "720"))
        for candidate in (clip, *other_model_outpaints(clip), *self.same_start_section_outpaints()):
            manifest = manifest_for_outpainted(candidate)
            if manifest and resolve(manifest).is_file():
                return manifest
        return ""

    def stage_stamp(self, stage_key: str) -> str:
        """Digest of what the stage would run with now (see stage_stamps); "" if it has no outputs."""
        outputs = [path for path in self.expected_outputs(stage_key) if path]
        cmd = self.local_command_for(stage_key, run_flags=False) if outputs else []
        if not cmd:
            return ""
        return stage_stamps.compute_stamp(
            cmd, outputs, redact_command_for_log(cmd), stage_stamps.stage_ignored_columns(stage_key),
        )

    def stage_is_current(self, stage_key: str) -> bool:
        """True when every output exists and the stage last finished with exactly today's inputs.

        Run Whole Remaster skips such a stage. Regenerate and Dry run always run."""
        values = self.settings.get(stage_key, {})
        if is_true(values, "force") or is_true(values, "dry_run"):
            return False
        if stage_key in {"audio", "upscale"}:
            self.hydrate_stage_inputs(stage_key)  # run_stage does the same before building these
        outputs = [path for path in self.expected_outputs(stage_key) if path]
        if not outputs or len(self.existing_outputs(stage_key)) != len(outputs):
            return False
        recorded = stage_stamps.read_stamp(stage_key, outputs)
        return bool(recorded) and recorded == self.stage_stamp(stage_key)

    def record_stage_stamp(self, stage_key: str, launch_stamp: str) -> None:
        """Remember a finished stage's inputs, unless they changed while it was running."""
        if not launch_stamp or is_true(self.settings.get(stage_key, {}), "dry_run"):
            return
        if self.stage_stamp(stage_key) != launch_stamp:
            return  # Edited mid-run: the output may predate the edit, so let the next run check.
        stage_stamps.write_stamp(stage_key, [path for path in self.expected_outputs(stage_key) if path], launch_stamp)

    # Per-stage command builders. command_for() dispatches here by stage key; each builder returns
    # the full `python -u <script> …` argv for its stage (or [] to signal "nothing runnable yet").
    # Shared --force/--dry-run handling lives in command_for so it stays in one place.
    def _stage_command_builders(self) -> dict:
        return {
            "cleanup": self._cleanup_command,
            "stabilize": self._stabilize_command,
            "outpaint": self._outpaint_command,
            "shots": self._shots_command,
            "references": self._references_command,
            "colour": self._colour_command,
            "recomp": self._recomp_command,
            "audio": self._audio_command,
            "upscale": self._upscale_stage_command,
        }

    def local_command_for(self, stage_key: str, run_flags: bool = True) -> list[str]:
        """The stage's own script command, before any RunPod wrapping.

        run_flags=False leaves out --force/--dry-run, which change how a run behaves but not
        what its inputs are."""
        values = self.settings[stage_key]
        config = current_config()
        builder = self._stage_command_builders().get(stage_key)
        cmd = builder(config, values) if builder else [sys.executable, "-u"]
        if not cmd:
            return []
        if run_flags and is_true(values, "force"):
            cmd.append("--force")
        if run_flags and is_true(values, "dry_run"):
            cmd.append("--dry-run")
        return [part for part in cmd if part != ""]

    def command_for(self, stage_key: str) -> list[str]:
        values = self.settings[stage_key]
        cmd = self.local_command_for(stage_key)
        if not cmd:
            return []
        if stage_uses_runpod(stage_key, values):
            cloud_values = dict(self.settings.get("cloud", {}))
            if stage_key == "outpaint":
                source_text = self.outpaint_source_for()
                work_w, work_h = outpaint_work_size_for_source(
                    source_text,
                    values.get("target_aspect", "16:9"),
                    values.get("target_height", "720"),
                )
                if values.get("outpaint_model") == "h3":
                    work_w, work_h = aid.h3_render_size(work_w, work_h)
                if work_h >= 1056:
                    cloud_values["runpod_gpu_types"] = high_memory_gpu_types(
                        cloud_values.get("runpod_outpaint_highres_gpu_types", "")
                        or cloud_values.get("runpod_gpu_types", "")
                    )
            cmd = wrap_runpod_command(
                cmd,
                stage_key=stage_key,
                expected_outputs=self.expected_outputs(stage_key),
                cloud=cloud_values,
            )
        return cmd

    def _cleanup_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        source = pipeline_source_text(self.settings)
        output = cleanup_output_for(source, values) if source else ""
        cmd = [sys.executable, "-u", str(SCRIPTS / "cleanup_video.py"), "--source", source, "--output", output]
        cmd.extend(["--intermediate-profile", canonical_intermediate_profile(self.settings.get("cloud", {}).get("intermediate_format"))])
        if is_true(values, "ai_descratch"):
            cmd.append("--ai-descratch")
            if is_true(values, "save_scratch_mask", "true"):
                cmd.append("--save-scratch-mask")
        if is_true(values, "devignette"):
            cmd.append("--devignette")
        if not is_true(values, "dearchive", "true"):
            cmd.append("--no-dearchive")
        add_value_args(
            cmd,
            values,
            (
                "repair_device", "scratch_sensitivity", "scratch_mask_dilate",
                "ai_descratch_height", "ai_chunk_frames", "dearchive_height", "chunk_seconds",
                "overlap_frames", "source_fidelity", "prompt", "negative_prompt",
                "lora_strength", "seed",
            ),
        )
        cmd.extend(["--comfy-dir", comfy_dir_for(config), "--comfy-url", comfy_url_for(config), "--comfy-output-root", comfy_output_root_for(config)])
        return cmd

    def _stabilize_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        source = self.cleaned_source_for_downstream()
        intermediate_profile = canonical_intermediate_profile(self.settings.get("cloud", {}).get("intermediate_format"))
        output = stabilize_output_for(source, values, intermediate_profile) if source else ""
        cmd = [sys.executable, "-u", str(SCRIPTS / "stabilize_video.py"), "--source", source, "--output", output]
        cmd.extend(["--intermediate-profile", intermediate_profile])
        add_value_args(
            cmd,
            values,
            ("smoothing", "max_shift", "max_angle", "zoom", "shot_threshold", "min_shot_seconds"),
        )
        if not is_true(values, "scene_aware", "true"):
            cmd.append("--single-shot")
        # Reference rows are colour anchors, not necessarily camera cuts. In particular a
        # continuous pan may deliberately have several reference sections, so never use that
        # manifest to reset stabilization. The CLI retains --shot-manifest for an explicitly
        # authored cut-only manifest.
        return cmd

    def _outpaint_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        cmd = [sys.executable, "-u", str(SCRIPTS / "outpaint_video.py")]
        add = cmd.extend
        source_text = self.outpaint_source_for()
        add(["--source", source_text])
        add(["--target-aspect", values.get("target_aspect", "16:9")])
        add(["--target-height", str(resolved_outpaint_height(source_text, values.get("target_height", "720")))])
        add(["--offset-x", str(outpaint_offset_value(values.get("offset_x", "0")))])
        add(["--offset-y", str(outpaint_offset_value(values.get("offset_y", "0")))])
        add(["--chunk-seconds", values.get("chunk_seconds", "20")])
        add(["--overlap-frames", values.get("overlap_frames", "8")])
        add(["--intermediate-profile", canonical_intermediate_profile(self.settings.get("cloud", {}).get("intermediate_format"))])
        add(["--generation-mask-overlap", values.get("generation_mask_overlap", "8")])
        add(["--mask-blend-dilation", values.get("mask_blend_dilation", "2")])
        add(["--frame-patch-retries", values.get("frame_patch_retries", "0")])
        add(["--black-mask-threshold", values.get("black_mask_threshold", "12")])
        add(["--prompt", values.get("prompt") or OUTPAINT_PROMPT])
        if values.get("negative_prompt"):
            add(["--negative-prompt", values.get("negative_prompt", "")])
        if values.get("guide_strength"):
            add(["--guide-strength", values.get("guide_strength", "0.7")])
        if values.get("guide_end_strength"):
            add(["--guide-end-strength", values.get("guide_end_strength", "1.0")])
        outpaint_lora = OUMOUMAD_OUTPAINT_LORA if values.get("outpaint_model") == "oumoumad" else DEFAULT_OUTPAINT_LORA
        add(["--outpaint-lora", outpaint_lora])
        if values.get("outpaint_model") == "wanvace":
            add(["--outpaint-backend", "wan-vace"])
        if values.get("outpaint_model") == "h3":
            add(["--outpaint-backend", "h3"])
            if is_true(values, "h3_license_confirmed"):
                add(["--h3-license-confirmed"])
            if is_true(values, "h3_pdd"):
                add(["--h3-pdd"])
        if values.get("outpaint_model") == "ltx25":
            add(["--ltx-version", "2.5"])
            add(["--generation-fps", values.get("generation_fps", "24-fast")])
        if is_true(values, "outpaint_all_black_regions"):
            add(["--outpaint-all-black-regions"])
        if values.get("outpaint_model") not in {"wanvace", "h3"}:
            if is_true(values, "reference_half_res"):
                add(["--reference-half-res"])
            if is_true(values, "frozen_reference"):
                add(["--frozen-reference"])
        if is_true(values, "seed_qwen_guides"):
            ref = self.settings.get("references", {})
            qwen_workflow = qwen_workflow_for(ref, config) or ref.get("workflow", "")
            qwen_masked_workflow = qwen_masked_workflow_for(ref, config) or ref.get("masked_workflow", "")
            add(["--seed-qwen-guides"])
            if qwen_workflow:
                add(["--qwen-workflow", qwen_workflow])
            if qwen_masked_workflow:
                add(["--qwen-masked-workflow", qwen_masked_workflow])
            add(["--qwen-model-backend", ref.get("model_backend", "gguf")])
            add(["--qwen-gguf-model", ref.get("gguf_model", QWEN_IMAGE_EDIT_MODEL)])
            add(["--qwen-prompt", DEFAULT_ANCHOR_PROMPT])
            add(["--qwen-load-image-node-id", ref.get("load_image_node_id", "auto")])
            add(["--qwen-save-node-id", ref.get("save_node_id", "auto")])
            add(["--comfy-output-root", comfy_output_root_for(config)])
            shot_values = self.settings.get("shots", {})
            add(["--seed-sample-seconds", shot_values.get("sample_seconds", "0") or "0"])
            add(["--seed-shot-threshold", shot_values.get("shot_threshold", "0.075") or "0.075"])
            add(["--seed-min-shot-seconds", shot_values.get("min_shot_seconds", "1.0") or "1.0"])
        elif values.get("outpaint_model") in {"wanvace", "h3"}:
            # Masked passes never span a cut; find cuts with the Shot Detection settings.
            shot_values = self.settings.get("shots", {})
            add(["--seed-sample-seconds", shot_values.get("sample_seconds", "0") or "0"])
            add(["--seed-shot-threshold", shot_values.get("shot_threshold", "0.075") or "0.075"])
            add(["--seed-min-shot-seconds", shot_values.get("min_shot_seconds", "1.0") or "1.0"])
        manifest = outpaint_chunk_manifest_for(source_text, values)
        if manifest:
            add(["--chunk-manifest", manifest])
        custom_mask = custom_outpaint_mask_for(source_text, values)
        if custom_mask.is_file():
            add(["--custom-mask", rel(custom_mask)])
        frame_mask_archive = frame_outpaint_masks_for(source_text, values)
        if frame_mask_archive.is_file():
            add(["--frame-masks", rel(frame_mask_archive)])
        crop, _black = _outpaint_crop_black(values)
        for flag, amount in zip(("--crop-left", "--crop-right", "--crop-top", "--crop-bottom"), crop):
            add([flag, str(amount)])
        add(["--comfy-dir", comfy_dir_for(config)])
        add(["--comfy-url", comfy_url_for(config)])
        return cmd

    def _shots_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        cmd = [sys.executable, "-u", str(SCRIPTS / "generate_references.py")]
        add = cmd.extend
        add(["--source-video", values.get("outpainted_video", "")])
        manifest = manifest_for_outpainted(values.get("outpainted_video", ""))
        if manifest:
            add(["--output-manifest", manifest])
        add_value_args(cmd, values, ("sample_seconds", "shot_threshold", "min_shot_seconds"))
        if values.get("limit"):
            add(["--limit", values["limit"]])
        # Extract reference frames at model-safe dimensions (matching the prepared canvas)
        # so thumbnails are consistent with what LTX works with.
        source_text = values.get("outpainted_video", "")
        if self.outpaint_enabled():
            outpaint_values = self.settings.get("outpaint", {})
            aspect = outpaint_values.get("target_aspect", "16:9")
            height_text = outpaint_values.get("target_height", "720")
            ref_w, ref_h = outpaint_work_size_for_source(self.outpaint_source_for(), aspect, height_text)
        else:
            metrics = video_metrics(resolve(source_text)) if source_text else {}
            ref_w = even_int(int(metrics.get("width") or 720))
            ref_h = even_int(int(metrics.get("height") or 720))
        add(["--frame-width", str(ref_w), "--frame-height", str(ref_h)])
        return cmd

    def _references_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        if values.get("method", "qwen") == "openai":
            cmd = [sys.executable, "-u", str(SCRIPTS / "openai_generate_reference.py")]
            add = cmd.extend
            add(["--manifest", values.get("manifest", ""), "--api-key", values.get("openai_api_key", "")])
            add(["--model", values.get("openai_image_model", "gpt-image-2.5-sunburst") or "gpt-image-2.5-sunburst"])
            add(["--prompt", values.get("prompt", ""), "--prompt-suffix", values.get("prompt_suffix", "")])
            add(["--size", values.get("openai_image_size") or "auto", "--quality", values.get("openai_image_quality") or "auto"])
            add(["--no-normalize-to-source-size"])
            if previous_reference_count(values):
                add(["--reference-count", str(previous_reference_count(values))])
        elif values.get("method") == "qwen21":
            cmd = [sys.executable, "-u", str(SCRIPTS / "qwen21_generate_reference.py")]
            add = cmd.extend
            add(["--manifest", values.get("manifest", ""), "--prompt", values.get("prompt", ""), "--prompt-suffix", values.get("prompt_suffix", "")])
            add(["--comfy-url", values.get("comfy_url") or comfy_url_for(config), "--comfy-dir", comfy_dir_for(config), "--comfy-output-root", comfy_output_root_for(config)])
            add(qwen21_reference_args(values))
            add(reference_seed_args(values))
        else:
            cmd = [sys.executable, "-u", str(SCRIPTS / "qwen_colorize_references.py")]
            add = cmd.extend
            workflow = qwen_workflow_for(values, config)
            comfy_url = values.get("comfy_url") or comfy_url_for(config)
            add(["--manifest", values.get("manifest", ""), "--workflow", workflow, "--comfy-url", comfy_url])
            add(["--comfy-dir", comfy_dir_for(config), "--comfy-output-root", comfy_output_root_for(config)])
            add(["--model-backend", values.get("model_backend", "gguf"), "--gguf-model", values.get("gguf_model", QWEN_IMAGE_EDIT_MODEL)])
            add(["--prompt", values.get("prompt", ""), "--prompt-suffix", values.get("prompt_suffix", ""), "--load-image-node-id", values.get("load_image_node_id", "auto"), "--save-node-id", values.get("save_node_id", "auto")])
            add(reference_seed_args(values))
            if qwen_reference_count(values):
                add(["--reference-count", str(qwen_reference_count(values))])
            if values.get("prompt_node_id"):
                add(["--prompt-node-id", values["prompt_node_id"]])
        if values.get("limit"):
            cmd.extend(["--limit", values["limit"]])
        return cmd

    def _colour_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        cmd = [sys.executable, "-u", str(SCRIPTS / "colorize_video.py")]
        add = cmd.extend
        add(["--manifest", values.get("manifest", "")])
        method = values.get("method", "deepexemplar")
        add(["--method", method])
        output = colorized_output_for_manifest(values.get("manifest", ""), method)
        if output:
            add(["--output", output])
        add(["--processing-height", values.get("processing_height", "source")])
        add(["--intermediate-profile", canonical_intermediate_profile(self.settings.get("cloud", {}).get("intermediate_format"))])
        # Shots with their own colour method run that method too, so it needs its settings as well.
        for shot_method in [method, *shot_colour_methods(values.get("manifest", ""), method)]:
            add(self._colour_method_args(config, values, shot_method))
        return cmd

    def _colour_method_args(self, config: dict[str, str], values: dict[str, str], method: str) -> list[str]:
        cmd: list[str] = []
        add = cmd.extend
        if method == "openai":
            reference_settings = self.settings.get("references", {})
            add(["--api-key", reference_settings.get("openai_api_key", "")])
            add(["--openai-model", values.get("openai_image_model") or reference_settings.get("openai_image_model", "gpt-image-2")])
            add(["--openai-previous-frames", values.get("openai_previous_frames", "3")])
            add(["--openai-size", values.get("openai_image_size") or reference_settings.get("openai_image_size", "auto")])
            add(["--openai-quality", values.get("openai_image_quality") or reference_settings.get("openai_image_quality", "auto")])
            if values.get("openai_prompt"):
                add(["--openai-prompt", values["openai_prompt"]])
            return cmd
        if method == "ltx":
            add(["--comfy-dir", comfy_dir_for(config), "--comfy-url", comfy_url_for(config), "--comfy-output-root", comfy_output_root_for(config)])
            add(["--ltx-chunk-seconds", values.get("ltx_chunk_seconds", "15") or "15"])
            add(["--ltx-lora-strength", values.get("ltx_lora_strength", "1") or "1"])
            add(["--ltx-reference-strength", values.get("ltx_reference_strength", "1") or "1"])
            add_bool_flags(cmd, values, ("ltx_describe",), default="true")
            return cmd
        if method in H3_COLOR_MODELS:
            add(["--comfy-dir", comfy_dir_for(config), "--comfy-url", comfy_url_for(config), "--comfy-output-root", comfy_output_root_for(config)])
            if is_true(values, "h3_license_confirmed") or is_true(self.settings.get("outpaint", {}), "h3_license_confirmed"):
                add(["--h3-license-confirmed"])
            return cmd
        if method == "cmnet2":
            add(["--cmnet2-dir", str(ROOT / "vendor" / "cmnet2")])
            add(["--comfy-dir", comfy_dir_for(config)])
            return cmd
        add(["--comfy-dir", comfy_dir_for(config)])
        add(["--comfy-url", comfy_url_for(config)])
        add(["--comfy-output-root", comfy_output_root_for(config)])
        add(["--colormnet-memory-mode", values.get("colormnet_memory_mode", "balanced")])
        add(["--colormnet-feature-encoder", values.get("colormnet_feature_encoder", "resnet50")])
        if values.get("colormnet_text_guidance"):
            add(["--colormnet-text-guidance", values["colormnet_text_guidance"]])
        add_bool_flags(cmd, values, ("frame_propagate", "use_half_resolution", "use_torch_compile", "use_sage_attention"))
        return cmd

    def _recomp_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        cmd = [sys.executable, "-u", str(SCRIPTS / "final_composite.py")]
        add = cmd.extend
        outpainted = values.get("outpainted_video", "")
        output = recomposition_output_for(outpainted or values.get("source", ""), values.get("encoder", "h264"))
        values["output"] = output
        if outpainted:
            add(["--outpainted", outpainted])
        add(["--source", values.get("source", ""), "--output", output])
        if self.colorize_enabled() and values.get("colorized_video"):
            add(["--colorized", values["colorized_video"]])
            if values.get("manifest"):
                add(["--manifest", values["manifest"]])
            add_bool_flags(cmd, values, ("reference_luminance_match",), default="false")
            add(["--reference-luminance-strength", values.get("reference_luminance_strength", "70")])
            add(["--color-luminance", values.get("color_luminance", "0") or "0"])
        if outpainted:
            add(["--feather-pixels", values.get("feather_pixels", "80")])
        add(["--saturation", values.get("saturation", "82"), "--temperature", values.get("temperature", "6500"), "--color-opacity", values.get("color_opacity", "100"), "--encoder", values.get("encoder", "h264")])
        outpaint_values = self.settings.get("outpaint", {})
        crop, _black = _outpaint_crop_black(outpaint_values)
        for flag, amount in zip(("--crop-left", "--crop-right", "--crop-top", "--crop-bottom"), crop):
            add([flag, str(amount)])
        custom_mask = custom_outpaint_mask_for(self.outpaint_source_for(), outpaint_values)
        if outpainted and custom_mask.is_file():
            add(["--custom-mask", rel(custom_mask)])
        frame_mask_archive = frame_outpaint_masks_for(self.outpaint_source_for(), outpaint_values)
        if outpainted and frame_mask_archive.is_file():
            add(["--frame-masks", rel(frame_mask_archive)])
        chunk_manifest = outpaint_chunk_manifest_for(self.outpaint_source_for(), outpaint_values)
        if outpainted and chunk_manifest and resolve(chunk_manifest).is_file():
            add(["--outpaint-chunks", chunk_manifest])
        if outpainted and is_true(outpaint_values, "outpaint_all_black_regions"):
            add(["--source-black-transparent"])
            add(["--source-black-threshold", outpaint_values.get("black_mask_threshold", "12")])
        # Pass delivery dimensions so final_composite upscales from the model-safe LTX output
        # (e.g. 704p) back to the user's intended resolution (e.g. 720p).
        source_text = pipeline_source_text(self.settings)
        aspect = outpaint_values.get("target_aspect", "16:9")
        height_text = outpaint_values.get("target_height", "720")
        delivery_w, delivery_h = outpaint_size_for_source(source_text, aspect, height_text)
        if outpainted:
            add(["--output-width", str(delivery_w), "--output-height", str(delivery_h)])
            if is_true(values, "native_source_resolution"):
                add(["--native-source-resolution"])
        return cmd

    def _audio_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        cmd = [sys.executable, "-u", str(SCRIPTS / "create_audio_track.py")]
        add = cmd.extend
        source = self.soundtrack_source_for() or values.get("input_video", "")
        output = soundtrack_output_for(source, values)
        add(["--input", source, "--output", output])
        add(["--comfy-dir", comfy_dir_for(config)])
        add(["--comfy-url", comfy_url_for(config)])
        add(["--comfy-output-root", comfy_output_root_for(config)])
        if is_true(values, "create_music", "true"):
            add(["--music"])
        if is_true(values, "create_sfx", "true"):
            add(["--sfx"])
        if values.get("music_prompt"):
            add(["--music-prompt", values.get("music_prompt", "")])
        if values.get("music_negative_prompt"):
            add(["--music-negative", values.get("music_negative_prompt", "")])
        add(["--music-cue-seconds", values.get("music_cue_seconds", "30")])
        if values.get("music_checkpoint"):
            add(["--music-checkpoint", values.get("music_checkpoint", "")])
        if values.get("sfx_prompt"):
            add(["--sfx-prompt", values.get("sfx_prompt", "")])
        if values.get("sfx_negative_prompt"):
            add(["--sfx-negative", values.get("sfx_negative_prompt", "")])
        add(["--sfx-chunk-seconds", values.get("sfx_chunk_seconds", "8")])
        add(["--sfx-short-side", values.get("sfx_short_side", "384")])
        add(["--music-gain-db", values.get("music_gain_db", "-9")])
        add(["--sfx-gain-db", values.get("sfx_gain_db", "0")])
        add(["--seed", values.get("seed", "42")])
        if values.get("caption_node"):
            add(["--caption-node", values.get("caption_node", "")])
        add(["--ollama-vision-model", values.get("ollama_vision_model", "auto")])
        return cmd

    def _upscale_stage_command(self, config: dict[str, str], values: dict[str, str]) -> list[str]:
        source = self.upscale_input_for() or values.get("input_video")
        output = upscale_output_for(source, values) or values.get("output")
        if not source or not output:
            return []
        return self.upscale_command(values, source, output)

    def run_stage(self, stage_key: str) -> tuple[bool, str]:
        if self.quitting:
            return False, "ARP is shutting down."
        if stage_key == "cleanup" and not self.cleanup_enabled():
            return False, "Clean Up is disabled on the Overview tab."
        if stage_key == "stabilize" and not self.stabilize_enabled():
            return False, "Stabilization is disabled on the Overview tab."
        if stage_key == "outpaint" and not self.outpaint_enabled():
            return False, "Expand using Outpainting is disabled on the Overview tab."
        if stage_key in SHOT_STAGE_KEYS and not (self.colorize_enabled() or self.upscale_enabled()):
            return False, "Shot Detection is only enabled when Colorize or Upscale is selected."
        if stage_key in COLORIZE_STAGE_KEYS and not self.colorize_enabled():
            return False, "Colorize is disabled on the Overview tab."
        if stage_key == "recomp" and not (self.outpaint_enabled() or self.colorize_enabled()):
            return False, "Recomposition is only needed when Outpainting or Colorize is enabled."
        if stage_key == "audio" and not self.soundtrack_enabled():
            return False, "Create Audio Track is disabled on the Overview tab."
        if stage_key == "upscale" and not self.upscale_enabled():
            return False, "Upscale is disabled on the Overview tab."
        stage = next(item for item in STAGES if item.key == stage_key)
        if stage_key != "cleanup" and self.cleanup_enabled():
            clean_output = self.cleanup_output()
            if not clean_output or not resolve(clean_output).exists():
                return False, "Run Clean Up first so this phase has its upstream video."
        if stage_key not in {"cleanup", "stabilize"} and self.stabilize_enabled():
            stabilized_output = self.stabilization_output()
            if not stabilized_output or not resolve(stabilized_output).exists():
                return False, "Run Stabilization first so this phase has its upstream video."
        # MiniMax H3's licence excludes some territories, so it only runs once the user confirms a licence.
        if (
            stage_key == "outpaint"
            and self.settings.get("outpaint", {}).get("outpaint_model") == "h3"
            and not is_true(self.settings.get("outpaint", {}), "h3_license_confirmed")
        ):
            return False, H3_LICENSE_REQUIRED
        colour_values = self.settings.get("colour", {})
        if (
            stage_key == "colour"
            and colour_values.get("method") in H3_COLOR_MODELS
            and not is_true(colour_values, "h3_license_confirmed")
            and not is_true(self.settings.get("outpaint", {}), "h3_license_confirmed")
        ):
            return False, H3_LICENSE_REQUIRED
        # Only the official LTX LoRA is gated; Oumoumad, Wan VACE and H3 download without approval.
        if (
            stage_key == "outpaint"
            and self.settings.get("outpaint", {}).get("compute", "local") != "runpod"
            and self.settings.get("outpaint", {}).get("outpaint_model") not in {"wanvace", "h3"}
        ):
            selected_lora = OUMOUMAD_OUTPAINT_LORA if self.settings.get("outpaint", {}).get("outpaint_model") == "oumoumad" else DEFAULT_OUTPAINT_LORA
            ok, message = outpaint_browser_handoff(selected_lora)
            if not ok:
                return False, message
        if stage_key == "audio":
            self.hydrate_stage_inputs("audio")
            audio_values = self.settings.get("audio", {})
            if not is_true(audio_values, "create_music", "true") and not is_true(audio_values, "create_sfx", "true"):
                return False, "Enable Create Music and/or Create Sound Effects on the Audio tab."
            source_text = self.soundtrack_source_for()
            if not source_text or not resolve(source_text).exists():
                return False, "No finished video is available to add a soundtrack to yet. Run Recomposition first when earlier phases are enabled."
            if is_true(audio_values, "create_music", "true") and audio_values.get("compute", "local") != "runpod":
                ok, message = stable_audio_browser_handoff(audio_values.get("music_checkpoint", STABLE_AUDIO_DEFAULT_CHECKPOINT))
                if not ok:
                    return False, message
        if stage_key == "upscale":
            self.hydrate_stage_inputs("upscale")
            if not self.upscale_input_for():
                return False, "Upscaling input is not available yet. Choose source material, or run Recomposition first when earlier phases are enabled."
            if (
                upscale_backend(self.settings.get("upscale", {})) == "flashvsr"
                and self.settings.get("upscale", {}).get("compute", "local") != "runpod"
            ):
                warning = flashvsr_hardware_warning()
                if warning:
                    return False, warning
        values = self.settings[stage_key]
        if stage_key == "cleanup" and not (
            is_true(values, "ai_descratch")
            or is_true(values, "devignette")
            or is_true(values, "dearchive", "true")
        ):
            return False, "Select at least one Clean Up operation: AI DeScratch, DeVignette, or Dearchive."
        missing = [key for key in stage.required if not values.get(key)]
        if stage_key in {"cleanup", "stabilize", "outpaint"} and not self.settings.get("global", {}).get("source"):
            missing = ["source material on the Global tab"]
        if stage_key == "recomp":
            if self.outpaint_enabled() and not values.get("outpainted_video"):
                missing.append("outpainted_video")
            if self.colorize_enabled() and not values.get("colorized_video"):
                missing.append("colorized_video")
        if missing:
            return False, "Missing settings: " + ", ".join(missing)
        if stage_key == "references" and values.get("method", "qwen") == "openai" and not values.get("openai_api_key", "").strip():
            return False, "Add your OpenAI API key in Settings before running OpenAI Reference Generation."
        if stage_key == "references" and values.get("method") == "qwen21" and stage_uses_runpod(stage_key, values):
            return False, "Qwen-Image-2.1 Reference Generation runs locally only. Set Qwen compute to local."
        if (
            stage_key == "colour"
            and values.get("method", "deepexemplar") == "openai"
            and not self.settings.get("references", {}).get("openai_api_key", "").strip()
        ):
            return False, "Add your OpenAI API key in Settings before running OpenAI Cloud Colorization."
        try:
            self.ensure_pipeline_source()
        except Exception as exc:
            return False, f"Could not prepare selected source section: {exc}"
        if stage_key == "upscale":
            source_text = self.upscale_input_for()
            if not source_text or not resolve(source_text).exists():
                return False, "Upscaling input is not available yet. Run Recomposition first when earlier phases are enabled."
        uses_runpod = stage_uses_runpod(stage_key, values)
        needs_comfy = not uses_runpod and (
            stage_key in {"outpaint", "audio"}
            or (stage_key == "colour" and values.get("method", "deepexemplar") not in {"openai", "cmnet2"})
            or (stage_key == "cleanup" and is_true(values, "dearchive", "true"))
            or (stage_key == "references" and values.get("method", "qwen") != "openai")
            or stage_key == "upscale"
        )
        if uses_runpod and not self.settings.get("cloud", {}).get("runpod_api_key", "").strip():
            return False, "Add your RunPod API key in Settings before selecting RunPod compute."
        if needs_comfy:
            ok, message = ensure_comfy_available_for_stage(stage.title)
            if not ok:
                return False, message
        try:
            launch_stamp = self.stage_stamp(stage_key)
        except Exception as exc:
            launch_stamp = ""
            self.log.append(f"Could not record {stage.title} inputs; Run Whole Remaster will run it again: {exc}")
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = stage.title
            self.running_stage_key = stage.key
            self.run_started_at = time.time()
            cmd = self.command_for(stage_key)
            # Video-producing stages consume the intermediate profile directly.  Do not
            # add a post-stage transcode here: that would create an avoidable extra lossy
            # generation after the stage has already written the selected codec.
            self.log.append("> " + redact_command_for_log(cmd))
            self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
            keep_awake(stage.title)
            threading.Thread(target=self._collect_output, args=(stage_key, launch_stamp), daemon=True).start()
        return True, "Started " + stage.title

    def run_outpaint_chunk(self, index: int) -> tuple[bool, str]:
        if not self.settings.get("global", {}).get("source"):
            return False, "Choose source material on the Overview tab first."
        try:
            self.ensure_pipeline_source()
        except Exception as exc:
            return False, f"Could not prepare selected source section: {exc}"
        ok, message = ensure_comfy_available_for_stage("Outpainting")
        if not ok:
            return False, message
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = f"Outpainting chunk {index + 1}"
            self.running_stage_key = "outpaint"
            self.run_started_at = time.time()
            cmd = self.command_for("outpaint")
            cmd.extend(["--only-chunk", str(index), "--force"])
            # The outpainted video is rebuilt from this chunk (and only up to it, if later
            # chunks are missing), so it no longer matches the last full run's stamp.
            stage_stamps.clear_stamps("outpaint")
            self.log.append("> " + " ".join(cmd))
            self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
            keep_awake(f"Outpainting chunk {index + 1}")
            threading.Thread(target=self._collect_output, args=("outpaint",), daemon=True).start()
        return True, f"Started outpaint chunk {index + 1}"

    def run_reference_regeneration(self, manifest_text: str, index: int, provider: str = "qwen", reference_index: int = 0) -> tuple[bool, str]:
        method = self.settings.get("references", {}).get("method")
        provider = "openai" if (provider == "openai" or method == "openai") else "qwen21" if method == "qwen21" else "qwen"
        if provider != "openai":
            ok, message = ensure_comfy_available_for_stage("Reference Generation")
            if not ok:
                return False, message
        try:
            if provider == "openai":
                cmd, output = openai_reference_regeneration_command(manifest_text, index, reference_index)
            elif provider == "qwen21":
                cmd, output = qwen21_reference_regeneration_command(manifest_text, index, reference_index)
            else:
                cmd, output = reference_regeneration_command(manifest_text, index, reference_index)
        except Exception as exc:
            return False, str(exc)
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = "Reference Generation"
            self.running_stage_key = "references"
            self.running_reference_manifest = manifest_text
            self.running_reference_index = index
            self.run_started_at = time.time()
            label = {"openai": "OpenAI", "qwen21": "Qwen-Image-2.1"}.get(provider, "Qwen")
            self.log.append(f"Regenerating colour reference {reference_index + 1} with {label} for shot {index + 1}: {output}")
            self.log.append("> " + redact_command_for_log(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Reference Generation")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.running_reference_manifest = ""
                self.running_reference_index = None
                self.run_started_at = 0.0
                self.log.append(f"Could not start reference regeneration: {exc}")
                return False, f"Could not start reference regeneration: {exc}"
            threading.Thread(target=self._collect_output, args=("references",), daemon=True).start()
        return True, f"Started {provider} reference regeneration for shot {index + 1}."

    def run_reference_edit_preview(self, manifest_text: str, index: int, instruction: str, mask_data: str = "", sampled_color: str = "", reference_index: int = 0) -> tuple[bool, str, str]:
        ok, message = ensure_comfy_available_for_stage("Reference Editing")
        if not ok:
            return False, message, ""
        try:
            cmd, output = reference_edit_preview_command(manifest_text, index, instruction, mask_data, sampled_color, reference_index)
        except Exception as exc:
            return False, str(exc), ""
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running.", output
            self.running_stage = "Reference Editing"
            self.running_stage_key = "references"
            self.running_reference_manifest = manifest_text
            self.running_reference_index = index
            self.run_started_at = time.time()
            mode = "masked" if mask_data else "unmasked"
            self.log.append(f"Generating {mode} reference edit preview for shot {index + 1}, reference {reference_index + 1}: {output}")
            self.log.append("> " + redact_command_for_log(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Reference Editing")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.running_reference_manifest = ""
                self.running_reference_index = None
                self.run_started_at = 0.0
                self.log.append(f"Could not start reference edit preview: {exc}")
                return False, f"Could not start reference edit preview: {exc}", output
            threading.Thread(target=self._collect_output, args=("references",), daemon=True).start()
        return True, f"Started reference edit preview for shot {index + 1}.", output

    def run_outpaint_end_guide_generation(self, index: int, prompt: str) -> tuple[bool, str]:
        ok, message = ensure_comfy_available_for_stage("End Guide Frame Generation")
        if not ok:
            return False, message
        try:
            cmd, output_rel, prepared_canvas, source_seconds = outpaint_end_guide_generation_command(index, prompt)
        except Exception as exc:
            return False, str(exc)
        output = resolve(output_rel)
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = f"Generating end guide frame for chunk {index + 1}"
            self.running_stage_key = "outpaint"
            self.run_started_at = time.time()
            self.log.append(f"Generating Qwen end guide frame for chunk {index + 1}: {output_rel}")
            self.log.append("> " + " ".join(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Guide Frame Editing")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.run_started_at = 0.0
                self.log.append(f"Could not start end guide frame generation: {exc}")
                return False, f"Could not start end guide frame generation: {exc}"
            threading.Thread(
                target=self._collect_output_guide,
                args=(output, prepared_canvas),
                kwargs={"source_seconds": source_seconds},
                daemon=True,
            ).start()
        return True, f"Started Qwen end guide frame generation for chunk {index + 1}."

    def run_outpaint_guide_generation(self, index: int, prompt: str) -> tuple[bool, str]:
        ok, message = ensure_comfy_available_for_stage("Guide Frame Generation")
        if not ok:
            return False, message
        try:
            cmd, output_rel, prepared_canvas, source_seconds = outpaint_guide_generation_command(index, prompt)
        except Exception as exc:
            return False, str(exc)
        output = resolve(output_rel)
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = f"Generating guide frame for chunk {index + 1}"
            self.running_stage_key = "outpaint"
            self.run_started_at = time.time()
            self.log.append(f"Generating Qwen guide frame for chunk {index + 1}: {output_rel}")
            self.log.append("> " + " ".join(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Guide Frame Generation")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.run_started_at = 0.0
                self.log.append(f"Could not start guide frame generation: {exc}")
                return False, f"Could not start guide frame generation: {exc}"
            threading.Thread(
                target=self._collect_output_guide,
                args=(output, prepared_canvas),
                kwargs={"source_seconds": source_seconds},
                daemon=True,
            ).start()
        return True, f"Started Qwen guide frame generation for chunk {index + 1}."

    def run_guide_frame_generation(self, chunk_index: int, guide_index: int, frame_idx: int, prompt: str) -> tuple[bool, str]:
        ok, message = ensure_comfy_available_for_stage("Guide Frame Generation")
        if not ok:
            return False, message
        try:
            cmd, output_rel, prepared_canvas, source_seconds = guide_frame_generation_command(chunk_index, guide_index, frame_idx, prompt)
        except Exception as exc:
            return False, str(exc)
        output = resolve(output_rel)
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = f"Generating guide frame {guide_index} for chunk {chunk_index + 1}"
            self.running_stage_key = "outpaint"
            self.run_started_at = time.time()
            self.log.append(f"Generating Qwen guide (chunk {chunk_index + 1}, guide {guide_index}, frame_idx={frame_idx}): {output_rel}")
            self.log.append("> " + " ".join(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("End Guide Generation")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.run_started_at = 0.0
                self.log.append(f"Could not start guide frame generation: {exc}")
                return False, f"Could not start guide frame generation: {exc}"
            threading.Thread(
                target=self._collect_output_guide,
                args=(output, prepared_canvas),
                kwargs={"source_seconds": source_seconds},
                daemon=True,
            ).start()
        return True, f"Started Qwen guide frame generation for chunk {chunk_index + 1}, guide {guide_index}."

    def upscale_input_for(self) -> str:
        if self.soundtrack_enabled():
            soundtrack_source = self.soundtrack_source_for()
            soundtrack_output = soundtrack_output_for(soundtrack_source, self.settings.get("audio", {})) if soundtrack_source else ""
            if soundtrack_output:
                return soundtrack_output
        if self.outpaint_enabled() or self.colorize_enabled():
            recomp = self.settings.get("recomp", {})
            recomposed = recomp.get("output") or recomposition_output_for(self.recomposition_base_input(), recomp.get("encoder", "h264"))
            return recomposed
        return self.stabilized_source_for_downstream()

    def apply_auto_upscale_target(self, source_text: str = "") -> None:
        """Fill Target width/height from the FlashVSR input when Auto target size is on, or CQ's size with no finisher."""
        values = self.settings.setdefault("upscale", {})
        target = auto_upscale_target(values, source_text or self.upscale_input_for() or values.get("input_video", ""))
        if target:
            values["target_width"], values["target_height"] = str(target[0]), str(target[1])

    def upscale_auto_target_state(self) -> str:
        """"WxH" when Auto target size resolves, so the page can lock the fields; "" while pending."""
        values = self.settings.get("upscale", {})
        target = auto_upscale_target(values, self.upscale_input_for() or values.get("input_video", ""))
        return f"{target[0]}x{target[1]}" if target else ""

    def upscale_command(self, values: dict[str, str], source: str, output: str) -> list[str]:
        config = current_config()
        cmd = [sys.executable, "-u", str(SCRIPTS / "upscale_video.py")]
        add = cmd.extend
        add(["--input", source])
        add(["--target-width", str(values.get("target_width", "3840")), "--target-height", str(values.get("target_height", "2160"))])
        add(["--output", output])
        add(["--intermediate-profile", canonical_intermediate_profile(self.settings.get("cloud", {}).get("intermediate_format"))])
        add(["--comfy-dir", comfy_dir_for(config)])
        add(["--comfy-url", comfy_url_for(config)])
        add(["--comfy-output-root", comfy_output_root_for(config)])
        method = upscale_method(values)
        add(["--method", method])
        add(["--flashvsr-model", values.get("flashvsr_model", "FlashVSR-v1.1")])
        add(["--flashvsr-mode", values.get("flashvsr_mode", "tiny")])
        add(["--flashvsr-scale", values.get("flashvsr_scale", "2")])
        add(["--flashvsr-tile-size", values.get("flashvsr_tile_size") or "256"])
        add(["--flashvsr-tile-overlap", values.get("flashvsr_tile_overlap") or "24"])
        add(["--flashvsr-vae-tile-multiplier", values.get("flashvsr_vae_tile_multiplier") or "1"])
        add(["--flashvsr-local-range", values.get("flashvsr_local_range") or "11"])
        add(["--flashvsr-sparse-ratio", values.get("flashvsr_sparse_ratio") or "2.0"])
        add(["--flashvsr-kv-ratio", values.get("flashvsr_kv_ratio") or "3.0"])
        add(["--flashvsr-seed", values.get("flashvsr_seed", "0")])
        add(["--flashvsrplus-mode", "turbo" if values.get("flashvsrplus_mode") == "turbo" else "base"])
        add(["--flashvsrplus-seed", values.get("flashvsrplus_seed") or "1"])
        add(["--flashvsrplus-temporal-compression", values.get("flashvsrplus_temporal_compression") or "4"])
        add(["--flashvsrplus-chunk-seconds", values.get("flashvsrplus_chunk_seconds") or "30"])
        add(["--flashvsrplus-blend-seconds", values.get("flashvsrplus_blend_seconds") or "1"])
        add(["--flashvsrplus-decode-every", values.get("flashvsrplus_decode_every") or "8"])
        add(["--flashvsrplus-cache-offload", values.get("flashvsrplus_cache_offload") or "auto"])
        add_bool_flags(cmd, values, ("flashvsrplus_color_fix", "flashvsrplus_snap_to_cuts"), "true")
        add_bool_flags(cmd, values, ("flashvsrplus_fast_encode",))
        add(["--seedvr2-model", values.get("seedvr2_model", "seedvr2_ema_3b_fp8_e4m3fn.safetensors")])
        add(["--seedvr2-batch-size", values.get("seedvr2_batch_size", "5")])
        add(["--seedvr2-color-correction", values.get("seedvr2_color_correction", "wavelet")])
        add(["--seedvr2-input-noise-scale", values.get("seedvr2_input_noise_scale", "0")])
        add(["--seedvr2-latent-noise-scale", values.get("seedvr2_latent_noise_scale", "0")])
        add(["--seedvr2-vae-tile-size", values.get("seedvr2_vae_tile_size", "512")])
        add(["--seedvr2-vae-tile-overlap", values.get("seedvr2_vae_tile_overlap", "64")])
        add(["--seedvr2-blocks-to-swap", values.get("seedvr2_blocks_to_swap", "16")])
        add(["--seedvr2-seed", values.get("seedvr2_seed", "100")])
        add(["--ltx25-source-fidelity", str(float(values.get("ltx25_source_fidelity", "85") or 85) / 100.0)])
        add(["--ltx25-lora-strength", values.get("ltx25_lora_strength", "1.0")])
        add(["--ltx25-guidance-scale", values.get("ltx25_guidance_scale", "1.0")])
        add(["--ltx25-seed", values.get("ltx25_seed", "42")])
        add(["--ltx25-prompt", values.get("ltx25_prompt", "")])
        add(["--ltx25-negative-prompt", values.get("ltx25_negative_prompt", "")])
        if method == "ltx25cq":
            add(["--cq-finish", upscale_cq_finish(values)])
            add(["--cq-base", "dev" if values.get("cq_base") == "dev" else "distilled"])
            add(["--cq-sampling", "karras" if values.get("cq_sampling") == "karras" else "ancestral"])
            add(["--cq-short-edge", values.get("cq_short_edge") or "720"])
            add(["--cq-frame-rate", "retime" if values.get("cq_frame_rate") == "retime" else "resample"])
            add(["--cq-colour", "source" if values.get("cq_colour") == "source" else "model"])
            add_bool_flags(cmd, values, ("cq_fade_follow",))
            add(["--cq-guide-strength", str(float(values.get("cq_guide_strength", "100") or 100) / 100.0)])
            add(["--cq-lora-strength", values.get("cq_lora_strength") or "1.0"])
            add(["--cq-chunk-seconds", values.get("cq_chunk_seconds") or "15"])
            add(["--cq-continuity", str(float(values.get("cq_continuity", "100") or 100) / 100.0)])
            add(["--cq-seed", values.get("cq_seed") or "42"])
            # Empty arguments are dropped below, which would leave the flag without a value.
            if values.get("cq_prompt", "").strip():
                add(["--cq-prompt", values["cq_prompt"]])
        add(["--blend-strength", values.get("blend_strength", "100")])
        shot_manifest = (
            self.settings.get("colour", {}).get("manifest", "")
            or self.settings.get("references", {}).get("manifest", "")
            or manifest_for_outpainted(self.settings.get("shots", {}).get("outpainted_video", ""))
        )
        if shot_manifest:
            add(["--shot-manifest", shot_manifest])
        add(["--chunk-seconds", values.get("chunk_seconds", "6")])
        add(["--overlap-frames", values.get("overlap_frames", "8")])
        add_bool_flags(cmd, values, ("flashvsr_tiled_vae", "flashvsr_tiled_dit", "flashvsr_color_fix"), "true")
        add_bool_flags(cmd, values, ("flashvsr_pre_downscale",))
        add_bool_flags(cmd, values, ("seedvr2_tiled_vae", "seedvr2_preserve_vram"), "true")
        add_bool_flags(cmd, values, ("seedvr2_cache_model", "seedvr2_offload_io_components"))
        if is_true(values, "flashvsr_unload_dit"):
            add(["--flashvsr-unload-dit"])
        return [part for part in cmd if part != ""]

    def upscale_preview_state(self) -> dict[str, str]:
        """The upscale viewer's videos. With the CQ Enhancer, "cq" is its render of the same input,
        so the viewer can compare input -> CQ and CQ -> finisher separately."""
        values = self.settings.get("upscale", {})
        source = self.upscale_input_for() or values.get("input_video")
        full_output = upscale_output_for(source, values) or values.get("output", "")
        if source and full_output and resolve(full_output).exists():
            return {"source": source, "output": full_output, "exists": "true", "kind": "output", "title": "Upscale Output",
                    "cq": upscale_cq_render_for(source, values)}
        preview_source = values.get("preview_source", "")
        preview_output = values.get("preview_output", "")
        if preview_source and preview_output:
            preview_exists = resolve(preview_output).exists()
            # The CQ pass finishes before the finisher starts, so it can be compared on its own meanwhile.
            preview_cq = upscale_cq_render_for(preview_source, values)
            if preview_exists or preview_cq:
                return {"source": preview_source, "output": preview_output, "exists": "true" if preview_exists else "false",
                        "kind": "preview", "title": "Upscale Preview", "cq": preview_cq}
        output = upscale_preview_output_for(source, values)
        exists = bool(output and resolve(output).exists())
        return {"source": source, "output": output, "exists": "true" if exists else "false", "kind": "preview", "title": "Upscale Preview",
                "cq": upscale_cq_render_for(source, values)}

    def upscale_shot_comparison_frames(self, index: int, seconds: float) -> dict[str, str]:
        """Return cached input/output stills for one shot's upscale comparison card."""
        values = self.settings.get("upscale", {})
        source_text = self.upscale_input_for() or values.get("input_video", "")
        source = resolve(source_text) if source_text else None
        if source is None or not source.is_file():
            return {"before": "", "after": "", "stale": "false"}

        shot_index = max(0, int(index))
        shot_seconds = max(0.0, float(seconds))
        suffix = f"shot_{shot_index:04d}_{int(round(shot_seconds * 1000)):010d}"
        target_dir = PREVIEW_DIR / "upscale_compare"
        before = extract_video_frame_at(source, target_dir, suffix, shot_seconds)

        predicted_output = upscale_output_for(source_text, values)
        output = resolve(predicted_output) if predicted_output else None
        if output is None or not output.is_file():
            return {"before": before, "after": "", "stale": "false"}

        after = extract_video_frame_at(output, target_dir, suffix, shot_seconds)
        manifest_text = (
            self.settings.get("colour", {}).get("manifest", "")
            or self.settings.get("references", {}).get("manifest", "")
            or manifest_for_outpainted(self.settings.get("shots", {}).get("outpainted_video", ""))
        )
        manifest = resolve(manifest_text) if manifest_text else None
        stale = bool(manifest and manifest.is_file() and output.stat().st_mtime_ns < manifest.stat().st_mtime_ns)
        return {"before": before, "after": after, "stale": "true" if stale else "false"}

    def cleanup_comparison_state(self) -> dict[str, str]:
        source = pipeline_source_text(self.settings)
        output = self.cleanup_output() if source else ""
        exists = bool(source and output and resolve(source).exists() and resolve(output).exists())
        return {
            "source": source,
            "output": output,
            "source_exists": "true" if source and resolve(source).exists() else "false",
            "exists": "true" if exists else "false",
            "title": "Clean Up Comparison",
        }

    def stabilization_comparison_state(self) -> dict[str, str]:
        source = self.cleaned_source_for_downstream()
        output = self.stabilization_output() if source else ""
        source_preview = source
        global_settings = self.settings.get("global", {})
        global_source = global_settings.get("source", "")
        source_available = bool(source and resolve(source).exists())

        # A selected source section is created lazily when the stage starts. Before that happens,
        # skipping Clean Up must still leave something useful in the Stabilization viewer. Show
        # the original source (or the browser-friendly image-sequence preview) until the trimmed
        # processing-master section exists. The actual stabilization command targets the section.
        if not source_available and not self.cleanup_enabled() and global_source and resolve(global_source).exists():
            source = global_source
            source_preview = global_settings.get("source_sequence_preview", "") or global_source
            source_available = bool(source_preview and resolve(source_preview).exists())
        elif (
            source_available
            and global_source
            and resolve(source) == resolve(global_source)
            and global_settings.get("source_sequence_preview")
        ):
            candidate = global_settings["source_sequence_preview"]
            if resolve(candidate).exists():
                source_preview = candidate

        preview_available = bool(source_preview and resolve(source_preview).exists())
        exists = bool(preview_available and output and resolve(output).exists())
        preview = stabilization_preview_for(output) if output else ""
        return {
            "source": source_preview,
            "master_source": source,
            "output": preview if preview and resolve(preview).exists() else output,
            "master_output": output,
            "source_exists": "true" if preview_available else "false",
            "exists": "true" if exists and (not preview or resolve(preview).exists()) else "false",
            "title": "Stabilization Comparison",
        }

    def output_selection_state(self) -> dict[str, str]:
        upscale = self.settings.get("upscale", {})
        upscale_output = upscale_output_for(self.upscale_input_for() or upscale.get("input_video"), upscale) or upscale.get("output")
        recomp = self.settings.get("recomp", {})
        recomposed = (
            recomp.get("output") or recomposition_output_for(self.recomposition_base_input(), recomp.get("encoder", "h264"))
        ) if (self.outpaint_enabled() or self.colorize_enabled()) else ""
        soundtrack_source = self.soundtrack_source_for()
        soundtrack_output = soundtrack_output_for(soundtrack_source, self.settings.get("audio", {})) if (self.soundtrack_enabled() and soundtrack_source) else ""
        cleanup_output = self.cleanup_output() if self.cleanup_enabled() else ""
        stabilization_output = self.stabilization_output() if self.stabilize_enabled() else ""
        if upscale_output and resolve(upscale_output).exists():
            return {"path": upscale_output, "kind": "upscaled", "label": "Upscaled output"}
        if soundtrack_output and resolve(soundtrack_output).exists():
            return {"path": soundtrack_output, "kind": "soundtrack", "label": "Soundtrack output"}
        if recomposed and resolve(recomposed).exists():
            return {"path": recomposed, "kind": "recomposed", "label": "Recomposed output"}
        if stabilization_output and resolve(stabilization_output).exists():
            return {"path": stabilization_output, "kind": "stabilized", "label": "Stabilized output"}
        if cleanup_output and resolve(cleanup_output).exists():
            return {"path": cleanup_output, "kind": "cleanup", "label": "Clean Up output"}
        if self.upscale_enabled() and upscale_output:
            return {"path": upscale_output, "kind": "upscaled_pending", "label": "Pending upscaled output"}
        if soundtrack_output:
            return {"path": soundtrack_output, "kind": "soundtrack_pending", "label": "Pending soundtrack output"}
        if recomposed:
            return {"path": recomposed, "kind": "recomposed_pending", "label": "Pending recomposed output"}
        if stabilization_output:
            return {"path": stabilization_output, "kind": "stabilized_pending", "label": "Pending stabilized output"}
        if cleanup_output:
            return {"path": cleanup_output, "kind": "cleanup_pending", "label": "Pending Clean Up output"}
        return {"path": "", "kind": "", "label": ""}

    def run_upscale_preview(self) -> tuple[bool, str]:
        values = self.settings.get("upscale", {})
        source_text = self.upscale_input_for() or values.get("input_video")
        if not source_text:
            return False, "Choose a source and enable Upscale before generating a preview."
        self.apply_auto_upscale_target(source_text)
        if upscale_backend(values) == "flashvsr":
            warning = flashvsr_hardware_warning()
            if warning:
                return False, warning
        seconds = max(0.1, float(values.get("preview_seconds", "6") or 6))
        try:
            source, start, end, key = self.upscale_preview_clip_source(seconds)
            if not source.exists():
                return False, f"Upscale preview input does not exist yet: {rel(source)}"
            clip = media_clip_path(source, start, end, key)
            output = upscale_preview_output_for(rel(clip), values)
            cmd = self.upscale_command(values, rel(clip), output)
        except Exception as exc:
            return False, f"Could not prepare upscale preview: {exc}"
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running."
            self.running_stage = "Upscale Preview"
            self.running_stage_key = "upscale"
            self.run_started_at = time.time()
            values["preview_source"] = rel(clip)
            values["preview_output"] = output
            self.save()
            self.log.append(f"Generating upscale preview: {output}")
            self.log.append("> " + redact_command_for_log(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Upscale Preview")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.run_started_at = 0.0
                self.log.append(f"Could not start upscale preview: {exc}")
                return False, f"Could not start upscale preview: {exc}"
            threading.Thread(target=self._collect_output, args=("upscale_preview",), daemon=True).start()
        return True, "Started upscale preview."

    def upscale_preview_clip_source(self, preview_seconds: float) -> tuple[Path, float, float, str]:
        if not (self.cleanup_enabled() or self.outpaint_enabled() or self.colorize_enabled()):
            global_settings = self.settings.get("global", {})
            source_text = global_settings.get("source", "")
            source = resolve_video_source(source_text)
            if source_section_is_active(self.settings):
                start = section_float(global_settings.get("section_start", "0"), 0.0)
                section_end = section_float(global_settings.get("section_end", ""), start + preview_seconds)
                end = min(section_end, start + preview_seconds) if section_end > start else start + preview_seconds
                return source, start, end, f"upscale_preview_src_{start:.3f}_{end:.3f}"
            return source, 0.0, preview_seconds, f"upscale_preview_src_{preview_seconds:.3f}"

        source_text = self.upscale_input_for() or self.settings.get("upscale", {}).get("input_video", "")
        return resolve(source_text), 0.0, preview_seconds, f"upscale_preview_{preview_seconds:.3f}"

    def run_guide_edit_preview(self, chunk_index: int, guide_index: int, instruction: str, mask_data: str = "", sampled_color: str = "", engine: str = "") -> tuple[bool, str, str]:
        engine = guide_edit_engine(engine)
        if engine != self.settings.get("outpaint", {}).get("guide_edit_method"):
            self.update_settings("outpaint", {"guide_edit_method": engine})
        try:
            cmd, output = guide_edit_preview_command(chunk_index, guide_index, instruction, mask_data, sampled_color, engine)
        except NoEditRegionError:
            raise  # The HTTP layer reports its type so the editor shows it as a popup.
        except Exception as exc:
            return False, str(exc), ""
        if engine in COMFY_GUIDE_EDIT_ENGINES:
            ok, message = ensure_comfy_available_for_stage("Guide Frame Editing")
            if not ok:
                return False, message, ""
        with self.lock:
            if self.process and self.process.poll() is None:
                return False, "A command is already running.", output
            self.running_stage = f"Editing guide frame {guide_index + 1} for chunk {chunk_index + 1}"
            self.running_stage_key = "outpaint"
            self.run_started_at = time.time()
            mode = "masked" if mask_data else "unmasked"
            label = GUIDE_EDIT_ENGINE_LABELS[engine]
            self.log.append(f"Generating {mode} {label} guide edit preview (chunk {chunk_index + 1}, guide {guide_index + 1}): {output}")
            self.log.append("> " + redact_command_for_log(cmd))
            try:
                self.process = subprocess.Popen(cmd, **self.child_process_kwargs())
                keep_awake("Guide Edit Preview")
            except Exception as exc:
                self.running_stage = ""
                self.running_stage_key = ""
                self.run_started_at = 0.0
                self.log.append(f"Could not start guide edit preview: {exc}")
                return False, f"Could not start guide edit preview: {exc}", output
            source = Path("")
            try:
                sidecar = resolve(output).with_suffix(resolve(output).suffix + ".json")
                source_text = json.loads(sidecar.read_text(encoding="utf-8")).get("source_image", "")
                source = resolve(source_text) if source_text else Path("")
            except Exception:
                source = Path("")
            threading.Thread(target=self._collect_output_guide_edit, args=(resolve(output), source), daemon=True).start()
        return True, f"Started guide edit preview for chunk {chunk_index + 1}, guide {guide_index + 1}.", output

    def _collect_output_guide_edit(self, output: Path, source: Path) -> None:
        """Collect a guide edit preview and normalize the Qwen result to the editor image size."""
        assert self.process and self.process.stdout
        stop_progress, reporter = self._start_console_progress_reporter()
        try:
            for line in self.process.stdout:
                with self.lock:
                    message = line.rstrip()
                    self.log.append(message)
                    # The worker persists this to disk as soon as a Pod is allocated. Mirror
                    # it into live state too, otherwise post-stage hydration could save the
                    # older blank value over it before the next cloud phase.
                    if message.startswith("RunPod worker: "):
                        pod_id = message.removeprefix("RunPod worker: ").split(" (", 1)[0].strip()
                        if pod_id:
                            self.settings.setdefault("cloud", {})["runpod_pod_id"] = pod_id
                    elif message.startswith("Created RunPod Pod "):
                        pod_id = message.removeprefix("Created RunPod Pod ").split(";", 1)[0].strip()
                        if pod_id and pod_id != "<unknown>":
                            self.settings.setdefault("cloud", {})["runpod_pod_id"] = pod_id
            code = self.process.wait()
        finally:
            self._stop_console_progress_reporter(stop_progress, reporter)
        with self.lock:
            self.log.append(f"Process finished with exit code {code}.")
            release_keep_awake()
            self.running_stage = ""
            self.running_stage_key = ""
            self.running_reference_manifest = ""
            self.running_reference_index = None
            self.run_started_at = 0.0
            if code == 0 and output.exists() and source.exists():
                try:
                    normalize_guide_preview_to_source(output, source)
                    self.log.append("Guide edit preview resized to the editor image size.")
                except Exception as exc:
                    self.log.append(f"Warning: guide edit preview resize failed (preview used as-is): {exc}")
            if code == 0:
                self.hydrate_stage_inputs("outpaint")

    def _collect_output_guide(self, output: Path, prepared_canvas: Path, source_seconds: float | None = None) -> None:
        """Like _collect_output but composites the guide in-place after a successful Qwen run."""
        assert self.process and self.process.stdout
        stop_progress, reporter = self._start_console_progress_reporter()
        try:
            for line in self.process.stdout:
                with self.lock:
                    self.log.append(line.rstrip())
            code = self.process.wait()
        finally:
            self._stop_console_progress_reporter(stop_progress, reporter)
        with self.lock:
            self.log.append(f"Process finished with exit code {code}.")
            release_keep_awake()
            self.running_stage = ""
            self.running_stage_key = ""
            self.running_reference_manifest = ""
            self.running_reference_index = None
            self.run_started_at = 0.0
            if code == 0 and output.exists() and prepared_canvas.exists():
                try:
                    _composite_guide_in_place(output, prepared_canvas, source_seconds=source_seconds)
                    self.log.append("Guide frame composited with source fill and corner inpaint.")
                except Exception as exc:
                    self.log.append(f"Warning: guide compositing failed (guide used as-is): {exc}")
            if code == 0:
                self.hydrate_stage_inputs("outpaint")

    def run_all(self, keep_shots: bool = False) -> tuple[bool, str]:
        threading.Thread(target=self._run_all_worker, kwargs={"keep_shots": keep_shots}, daemon=True).start()
        return True, "Started whole remaster queue."

    def kept_shot_stage(self, stage_key: str) -> bool:
        """With keep_shots, Shot Detection and Reference Generation stand as they are, even
        though a re-run outpaint changed the clip they were made from. Only a missing shot list
        or missing reference images still run (the reference scripts fill in just those)."""
        if stage_key not in {"shots", "references"}:
            return False
        outputs = [path for path in self.expected_outputs(stage_key) if path]
        return bool(outputs) and len(self.existing_outputs(stage_key)) == len(outputs)

    def _run_all_worker(self, keep_shots: bool = False) -> None:
        for stage in self.active_stages():
            if keep_shots and self.kept_shot_stage(stage.key):
                with self.lock:
                    self.log.append(f"Keeping the existing {stage.title} results, as asked; skipping it.")
                self.hydrate_stage_inputs(stage.key)
                continue
            try:
                current = self.stage_is_current(stage.key)
            except Exception as exc:
                current = False
                with self.lock:
                    self.log.append(f"Could not check whether {stage.title} is up to date, so running it: {exc}")
            if current:
                with self.lock:
                    self.log.append(f"{stage.title} is up to date (same inputs and settings as its last finished run); skipping it.")
                self.hydrate_stage_inputs(stage.key)
                continue
            ok, message = self.run_stage(stage.key)
            if not ok:
                with self.lock:
                    self.log.append(f"Whole remaster stopped before {stage.title}: {message}")
                break
            while self.process and self.process.poll() is None:
                time.sleep(0.5)
            while self.running_stage_key == stage.key:
                time.sleep(0.05)
            if self.process and self.process.returncode:
                break

    def ensure_pipeline_source(self) -> None:
        ensure_source_section_clip(self.settings, progress=self.console_progress)

    def _collect_output(self, stage_key: str, launch_stamp: str = "") -> None:
        assert self.process and self.process.stdout
        stop_progress, reporter = self._start_console_progress_reporter()
        try:
            for line in self.process.stdout:
                with self.lock:
                    self.log.append(line.rstrip())
            code = self.process.wait()
        finally:
            self._stop_console_progress_reporter(stop_progress, reporter)
        if code == 0 and launch_stamp:
            try:
                self.record_stage_stamp(stage_key, launch_stamp)
            except Exception as exc:
                with self.lock:
                    self.log.append(f"Could not record {stage_key} inputs; Run Whole Remaster will run it again: {exc}")
        with self.lock:
            self.log.append(f"Process finished with exit code {code}.")
            release_keep_awake()
            self.running_stage = ""
            self.running_stage_key = ""
            self.running_reference_manifest = ""
            self.running_reference_index = None
            self.run_started_at = 0.0
            if code == 0 and stage_key != "upscale_preview":
                self.hydrate_stage_inputs(stage_key)
            elif code == 0 and stage_key == "upscale_preview":
                self.log.append("Upscale preview ready.")

    def _report_console_progress(self, stop: threading.Event) -> None:
        """Keep one useful status line moving while a child process is otherwise quiet."""
        while not stop.wait(1.0):
            progress = self.estimate_running_progress()
            if progress:
                self.console_progress(progress.get("percent", 0), progress.get("label", "Running"))

    def _start_console_progress_reporter(self) -> tuple[threading.Event, threading.Thread]:
        stop = threading.Event()
        reporter = threading.Thread(target=self._report_console_progress, args=(stop,), daemon=True)
        reporter.start()
        return stop, reporter

    def _stop_console_progress_reporter(self, stop: threading.Event, reporter: threading.Thread) -> None:
        stop.set()
        reporter.join(timeout=1)
        finish = getattr(self.log, "finish_progress", None)
        if finish:
            finish()

    def stop(self) -> None:
        with self.lock:
            if self.process and self.process.poll() is None:
                stage_values = self.settings.get(self.running_stage_key, {})
                cloud = self.settings.get("cloud", {})
                stop_cloud = (
                    stage_uses_runpod(self.running_stage_key, stage_values)
                    and str(cloud.get("runpod_idle_minutes", "0")) in {"", "0"}
                    and bool(cloud.get("runpod_api_key", "").strip())
                    and bool(cloud.get("runpod_pod_id", "").strip())
                )
                terminate_process_tree(self.process)
                if stop_cloud:
                    api_key = cloud["runpod_api_key"]
                    pod_id = cloud["runpod_pod_id"]
                    def stop_cloud_worker() -> None:
                        try:
                            stop_runpod_pod(api_key, pod_id)
                            self.log.append(f"Stopped RunPod {pod_id} to end GPU billing.")
                        except Exception as exc:
                            self.log.append(f"Warning: could not stop RunPod {pod_id}: {exc}")
                    threading.Thread(target=stop_cloud_worker, daemon=True).start()
                release_keep_awake()
                self.log.append("Stop requested.")

    def stop_for_quit(self) -> None:
        # Quitting: refuse new stages (so a Run All queue can't relaunch) and kill the
        # one in flight, so nothing is left running and the launching shell gets its prompt back.
        self.quitting = True
        self.log.append("Quitting ARP.")
        self.stop()


APP = PipelineApp()
state.APP = APP  # register the singleton so sibling modules can reach it without importing server


def _outpaint_crop_black(values: dict[str, str]) -> tuple[list[int], bool]:
    # GUI convention: negative trims, positive extends. Processing convention
    # retains the existing signed crop flags: positive trims, negative extends.
    edges = [int(float(values.get(key, "0") or 0)) for key in ("edge_left", "edge_right", "edge_top", "edge_bottom")]
    legacy = [int(float(values.get(key, "0") or 0)) for key in ("crop_left", "crop_right", "crop_top", "crop_bottom")]
    crop = [-value for value in edges] if any(edges) or not any(legacy) else legacy
    black = is_true(values, "outpaint_all_black_regions")
    return crop, black


def custom_outpaint_mask_for(source_text: str, values: dict[str, str]) -> Path:
    """Return the project-owned additive mask for the current outpaint geometry."""
    return _outpaint_mask_path(source_text, values, "custommask", "png")


def _outpaint_mask_path(source_text: str, values: dict[str, str], tag: str, ext: str) -> Path:
    if not source_text:
        return ROOT / "manifests" / "outpaint_masks" / f"unset_{tag}.{ext}"
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    work_w, work_h = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    return ROOT / "manifests" / "outpaint_masks" / aid.outpaint_name(
        source.name, aspect, work_w, work_h, crop, black, tag, ext
    )


def custom_outpaint_mask_state(settings: dict) -> dict[str, str | int | bool]:
    source_text = outpaint_source_for_settings(settings)
    if not source_text:
        return {"path": "", "exists": False, "width": 0, "height": 0}
    values = settings.get("outpaint", {})
    path = custom_outpaint_mask_for(source_text, values)
    width, height = outpaint_work_size_for_source(
        source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720")
    )
    return {
        "path": rel(path),
        "exists": path.is_file(),
        "width": width,
        "height": height,
        "mtime": path.stat().st_mtime_ns if path.is_file() else 0,
    }


def save_custom_outpaint_mask(image_data: str) -> dict[str, str | int | bool]:
    """Save a browser-painted additive mask at the exact LTX working resolution."""
    source_text = APP.outpaint_source_for()
    if not source_text:
        raise RuntimeError("Choose source material before editing the outpaint mask.")
    if not image_data.startswith("data:image/png;base64,"):
        raise ValueError("Custom outpaint mask must be a PNG image.")
    try:
        payload = base64.b64decode(image_data.split(",", 1)[1], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Custom outpaint mask is not valid base64 PNG data.") from exc
    if len(payload) > 32 * 1024 * 1024:
        raise ValueError("Custom outpaint mask is too large.")

    from PIL import Image

    values = APP.settings.get("outpaint", {})
    target = custom_outpaint_mask_for(source_text, values)
    width, height = outpaint_work_size_for_source(
        source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720")
    )
    with Image.open(io.BytesIO(payload)) as uploaded:
        rgba = uploaded.convert("RGBA")
        # The editor paints a translucent coloured overlay. Its alpha alone is the mask;
        # nearest-neighbour scaling keeps brush edges binary and aligned to LTX pixels.
        mask = rgba.getchannel("A").point(lambda value: 255 if value >= 16 else 0)
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.Resampling.NEAREST)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".partial.png")
        mask.save(temporary)
        temporary.replace(target)
    APP.log.append(f"Saved custom outpaint mask: {rel(target)}")
    return custom_outpaint_mask_state(APP.settings)


def clear_custom_outpaint_mask() -> dict[str, str | int | bool]:
    source_text = APP.outpaint_source_for()
    if source_text:
        target = custom_outpaint_mask_for(source_text, APP.settings.get("outpaint", {}))
        target.unlink(missing_ok=True)
        APP.log.append(f"Cleared custom outpaint mask: {rel(target)}")
    return custom_outpaint_mask_state(APP.settings)


def frame_outpaint_masks_for(source_text: str, values: dict[str, str]) -> Path:
    """Return the project-owned per-frame patch masks (a zip) for the current outpaint geometry.

    Keyed exactly like the global custom mask, so new geometry starts fresh patches too.
    """
    return _outpaint_mask_path(source_text, values, "framemasks", "zip")


def frame_outpaint_masks_state(settings: dict) -> dict:
    source_text = outpaint_source_for_settings(settings)
    values = settings.get("outpaint", {})
    supported = values.get("outpaint_model", "oumoumad") in ("oumoumad", "official", "ltx25")
    if not source_text:
        return {"path": "", "exists": False, "frames": [], "supported": supported}
    path = frame_outpaint_masks_for(source_text, values)
    frames = frame_masks.frame_indices(path)
    return {
        "path": rel(path),
        "exists": bool(frames),
        "frames": frames,
        "supported": supported,
        "mtime": path.stat().st_mtime_ns if path.is_file() else 0,
    }


def _frame_mask_editor_source() -> tuple[str, Path]:
    source_text = APP.outpaint_source_for()
    if not source_text:
        raise RuntimeError("Choose source material before editing frame masks.")
    source = resolve_video_source(source_text)
    if not source.is_file():
        # Cleanup or stabilization changes the pixels (and with stabilization, where they sit),
        # so patches must be painted on the exact video Outpainting will consume.
        raise RuntimeError("The video Outpainting uses has not been made yet. Run Cleanup and/or Stabilization first, then paint frame masks.")
    return source_text, source


def frame_outpaint_mask_editor(first: int, count: int) -> dict:
    """Framed canvas frames for the editor, plus the clip's frame count and rate."""
    _source_text, source = _frame_mask_editor_source()
    values = APP.settings.get("outpaint", {})
    metrics = video_metrics(source)
    previews = outpaint_frame_canvas_previews(
        source, first, count, values.get("target_aspect", "16:9"), crop_values_for_settings(APP.settings),
        int(float(values.get("offset_x", "0") or 0)), int(float(values.get("offset_y", "0") or 0)),
    )
    first = max(0, min(int(first), max(0, int(metrics.get("frames") or 1) - 1)))
    return {
        "first": first,
        "previews": previews,
        "frame_count": int(metrics.get("frames") or 0),
        "fps": float(metrics.get("fps") or 24.0),
    }


def frame_outpaint_mask_image(frame: int) -> dict:
    """One frame's stored patch as a PNG data URL, or an empty string when it has none."""
    source_text, _source = _frame_mask_editor_source()
    png = frame_masks.read_frame(frame_outpaint_masks_for(source_text, APP.settings.get("outpaint", {})), int(frame))
    return {"frame": int(frame), "image": ("data:image/png;base64," + base64.b64encode(png).decode("ascii")) if png else ""}


def save_frame_outpaint_mask(frame: int, image_data: str) -> dict:
    """Store one frame's patch at the working canvas size; an empty painting removes it."""
    source_text, _source = _frame_mask_editor_source()
    frame = int(frame)
    if frame < 0:
        raise ValueError("Frame numbers start at 0.")
    values = APP.settings.get("outpaint", {})
    target = frame_outpaint_masks_for(source_text, values)
    png: bytes | None = None
    if image_data:
        if not image_data.startswith("data:image/png;base64,"):
            raise ValueError("Frame mask must be a PNG image.")
        try:
            payload = base64.b64decode(image_data.split(",", 1)[1], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Frame mask is not valid base64 PNG data.") from exc
        if len(payload) > 32 * 1024 * 1024:
            raise ValueError("Frame mask is too large.")

        from PIL import Image

        width, height = outpaint_work_size_for_source(
            source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720")
        )
        with Image.open(io.BytesIO(payload)) as uploaded:
            # Same rules as the global mask: the painted overlay's alpha is the mask, and
            # nearest-neighbour scaling keeps it binary and aligned to LTX pixels.
            mask = uploaded.convert("RGBA").getchannel("A").point(lambda value: 255 if value >= 16 else 0)
            if mask.size != (width, height):
                mask = mask.resize((width, height), Image.Resampling.NEAREST)
            if mask.getbbox():
                buffer = io.BytesIO()
                mask.save(buffer, format="PNG", optimize=True)
                png = buffer.getvalue()
    frame_masks.write_frames(target, {frame: png})
    APP.log.append(f"{'Saved' if png else 'Cleared'} frame mask {frame}: {rel(target)}")
    return frame_outpaint_masks_state(APP.settings)


def clear_frame_outpaint_masks() -> dict:
    source_text = APP.outpaint_source_for()
    if source_text:
        target = frame_outpaint_masks_for(source_text, APP.settings.get("outpaint", {}))
        target.unlink(missing_ok=True)
        APP.log.append(f"Cleared all frame masks: {rel(target)}")
    return frame_outpaint_masks_state(APP.settings)


def cleanup_output_for(source_text: str, values: dict[str, str]) -> str:
    if not source_text:
        return ""
    source = resolve_video_source(source_text)
    try:
        strength = float(values.get("lora_strength", "1.0") or 1.0)
    except ValueError:
        strength = 1.0
    try:
        source_fidelity = float(values.get("source_fidelity", "1.0") or 1.0)
    except ValueError:
        source_fidelity = 1.0
    try:
        seed = int(float(values.get("seed", "42") or 42))
    except ValueError:
        seed = 42
    try:
        scratch_sensitivity = float(values.get("scratch_sensitivity", "0.65") or 0.65)
    except ValueError:
        scratch_sensitivity = 0.65
    try:
        scratch_mask_dilate = int(float(values.get("scratch_mask_dilate", "3") or 3))
    except ValueError:
        scratch_mask_dilate = 3
    try:
        ai_chunk_frames = int(float(values.get("ai_chunk_frames", "41") or 41))
    except ValueError:
        ai_chunk_frames = 41
    ident = aid.cleanup_identity(
        source.name,
        "ltx-2.3-dearchive-lora.safetensors",
        values.get("prompt", CLEANUP_PROMPT),
        values.get("negative_prompt", CLEANUP_NEGATIVE_PROMPT),
        strength,
        seed,
        source_fidelity=source_fidelity,
        ai_descratch=is_true(values, "ai_descratch"),
        ai_descratch_height=values.get("ai_descratch_height", "720"),
        scratch_sensitivity=scratch_sensitivity,
        scratch_mask_dilate=scratch_mask_dilate,
        ai_chunk_frames=ai_chunk_frames,
        devignette=is_true(values, "devignette"),
        dearchive=is_true(values, "dearchive", "true"),
        dearchive_height=values.get("dearchive_height", "720"),
    )
    return rel(ROOT / "intermediate" / "cleaned" / aid.artifact_name(aid.source_word(source.name), "cleanup", ident, "mkv"))


def stabilize_output_for(source_text: str, values: dict[str, str], intermediate_profile: str = "high") -> str:
    if not source_text:
        return ""
    source = resolve_video_source(source_text)
    try:
        smoothing = int(float(values.get("smoothing", "12") or 12))
        max_shift = int(float(values.get("max_shift", "48") or 48))
        max_angle = float(values.get("max_angle", "3.0") or 3.0)
        zoom = float(values.get("zoom", "3.0") or 3.0)
        shot_threshold = float(values.get("shot_threshold", "0.075") or 0.075)
        min_shot_seconds = float(values.get("min_shot_seconds", "1.0") or 1.0)
    except ValueError:
        smoothing, max_shift, max_angle, zoom = 12, 48, 3.0, 3.0
        shot_threshold, min_shot_seconds = 0.075, 1.0
    scene_aware = is_true(values, "scene_aware", "true")
    identity = aid.stabilize_identity(
        source.name,
        smoothing=smoothing,
        max_shift=max_shift,
        max_angle=max_angle,
        zoom=zoom,
        shot_threshold=shot_threshold,
        min_shot_seconds=min_shot_seconds,
        scene_aware=scene_aware,
        intermediate_profile=intermediate_profile,
    )
    return rel(ROOT / "intermediate" / "stabilized" / aid.artifact_name(aid.source_word(source.name), "stabilized", identity, "mkv"))


def outpaint_source_for_settings(settings: dict) -> str:
    """Return the exact upstream video that Outpainting consumes.

    Keep the chunk browser and the stage command on the same source identity.  In
    particular, a stabilized run has different chunk/output hashes from the
    original source, so previewing the original source's cache makes completed
    chunks appear to be missing.
    """
    source_text = pipeline_source_text(settings)
    global_values = settings.get("global", {})
    if source_text and is_true(global_values, "cleanup"):
        source_text = cleanup_output_for(source_text, settings.get("cleanup", {}))
    if source_text and is_true(global_values, "stabilize"):
        source_text = stabilize_output_for(
            source_text,
            settings.get("stabilize", {}),
            settings.get("cloud", {}).get("intermediate_format", "high"),
        )
    return source_text


def stabilization_preview_for(output_text: str) -> str:
    if not output_text:
        return ""
    output = resolve(output_text)
    return rel(output.with_name(output.stem + "_preview.mp4"))


def chunk_manifest_has_user_edits(path: Path) -> bool:
    """True when any chunk row carries something the user chose rather than a generated default."""
    for row in read_outpaint_chunk_rows(path).values():
        if any(str(row.get(key) or "").strip() for key in (
            "custom_seconds", "prompt_suffix", "negative_suffix",
            "guide_image", "guide_end_image", "guide_frames", "anchor_image",
        )):
            return True
        if str(row.get("offset_mode") or "inherit") != "inherit" or str(row.get("auto_start_guide") or "true").lower() == "false":
            return True
    return False


def adopt_saved_artifact(saved_text: str, current_text: str, replace_existing: bool = False) -> str:
    """Copy a file saved under an older name to its current name; return that name if adopted.

    An existing current-name file wins unless replace_existing is set, in which case it is kept
    beside the adopted file as .bak. A container change (older .mp4 renders, current .mkv
    names) is a lossless stream-copy remux, so the file's contents match its extension.
    """
    if not saved_text or not current_text:
        return ""
    saved, current = resolve(saved_text), resolve(current_text)
    if saved == current or not saved.is_file() or (current.exists() and not replace_existing):
        return ""
    current.parent.mkdir(parents=True, exist_ok=True)
    partial = current.with_name(f"{current.stem}.partial{current.suffix}")
    if saved.suffix.lower() == current.suffix.lower():
        shutil.copy2(saved, partial)
    else:
        ffmpeg = local_tool("ffmpeg")
        if not ffmpeg:
            return ""
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(saved), "-map", "0:v", "-map", "0:a?", "-c", "copy", str(partial)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    if current.exists():
        current.replace(current.with_name(current.name + ".bak"))
    partial.replace(current)
    return rel(current)


OUTPAINT_MODEL_TAG_SUFFIXES = {"ltx25": "25", "wanvace": "wan", "h3": "h3"}


def outpaint_model_tag_suffix(values: dict[str, str]) -> str:
    """Render caches are model-specific; must match outpaint_video.outpaint_artifact_tag."""
    return OUTPAINT_MODEL_TAG_SUFFIXES.get(values.get("outpaint_model", ""), "")


def other_model_outpaints(outpainted_text: str) -> list[str]:
    """The same outpaint as rendered by the other outpaint models: only the name's tag differs."""
    if not outpainted_text:
        return []
    path = resolve(outpainted_text)
    suffixes = ("", *OUTPAINT_MODEL_TAG_SUFFIXES.values())
    match = re.fullmatch(rf"(.+)_outpaint(?:{'|'.join(s for s in suffixes if s)})?_([0-9a-f]+)", path.stem)
    if not match:
        return []
    word, key = match.groups()
    stems = [f"{word}_outpaint{suffix}_{key}" for suffix in suffixes]
    return [rel(path.with_name(stem + path.suffix)) for stem in stems if stem != path.stem]


def outpaint_output_for(source_text: str, aspect: str, target_height_text: str = "720") -> str:
    if not source_text:
        return ""
    source = resolve_video_source(source_text)
    # Name via the shared identity (scripts/artifact_ids.py), the same call the producer
    # (outpaint_video.default_output) makes, so the GUI and the script can never drift apart.
    width, height = outpaint_work_size_for_source(source_text, aspect, target_height_text)
    values = APP.settings.get("outpaint", {}) if "APP" in globals() else {}
    crop, black = _outpaint_crop_black(values)
    tag = f"outpaint{outpaint_model_tag_suffix(values)}"
    return rel(ROOT / "intermediate" / "outpainted" / aid.outpaint_name(source.name, aspect, width, height, crop, black, tag, "mkv"))


def outpaint_render_outputs_for_settings(source_text: str, values: dict[str, str]) -> list[Path]:
    """Finished renders usable when transient per-chunk files were cleared."""
    if not source_text:
        return []
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    width, height = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    folder = ROOT / "intermediate" / "outpainted"
    suffix = outpaint_model_tag_suffix(values)
    return [
        folder / aid.outpaint_name(source.name, aspect, width, height, crop, black, f"outpaint{suffix}", "mkv"),
        folder / aid.outpaint_name(source.name, aspect, width, height, crop, black, f"rawcomfy{suffix}", "mkv"),
    ]


def upscale_target_size(values: dict[str, str]) -> tuple[int, int]:
    try:
        width = even_int(int(float(values.get("target_width", "3840") or 3840)))
    except ValueError:
        width = 3840
    try:
        height = even_int(int(float(values.get("target_height", "2160") or 2160)))
    except ValueError:
        height = 2160
    return max(2, width), max(2, height)


UPSCALE_METHODS = {"flashvsr", "flashvsrplus", "seedvr2", "ltx25", "ltx25cq"}
CQ_FINISH_METHODS = {"flashvsr", "flashvsrplus", "seedvr2", "ltx25", "lanczos", "none"}


def upscale_cq_finish(values: dict[str, str]) -> str:
    finish = values.get("cq_finish", "flashvsr")
    return finish if finish in CQ_FINISH_METHODS else "flashvsr"


def upscale_method(values: dict[str, str]) -> str:
    method = values.get("method", "flashvsr")
    return method if method in UPSCALE_METHODS else "flashvsr"


def upscale_backend(values: dict[str, str]) -> str:
    """The backend that produces the delivery size: the CQ Enhancer hands off to its finisher."""
    method = upscale_method(values)
    return upscale_cq_finish(values) if method == "ltx25cq" else method


def auto_upscale_target(values: dict[str, str], source_text: str) -> tuple[int, int] | None:
    """The FlashVSR input size times its scale, when Auto target size is on and FlashVSR delivers.

    With the CQ Enhancer in front, FlashVSR's input is CQ's output (short edge at the CQ
    working size), not the source; with no finishing upscaler, CQ's output is the target.
    None while the input does not exist yet.
    """
    backend = upscale_backend(values)
    if backend != "none" and (not is_true(values, "auto_target_size") or backend != "flashvsr"):
        return None
    if not source_text:
        return None
    source = resolve(source_text)
    if not source.is_file():
        return None
    metrics = video_metrics(source)
    width, height = int(metrics.get("width") or 0), int(metrics.get("height") or 0)
    if width <= 0 or height <= 0:
        return None
    if upscale_method(values) == "ltx25cq":
        width, height = cq_size_for(values, width, height)
    if backend == "none":
        return width, height
    try:
        scale = max(1, int(float(values.get("flashvsr_scale") or 2)))
    except ValueError:
        scale = 2
    return even_int(width * scale), even_int(height * scale)


def cq_size_for(values: dict[str, str], width: int, height: int) -> tuple[int, int]:
    """The CQ Enhancer's delivered size for a source of this size."""
    from upscale_video import cq_output_size

    try:
        short_edge = int(float(values.get("cq_short_edge") or 720))
    except ValueError:
        short_edge = 720
    return cq_output_size(width, height, short_edge)


def upscale_cq_render_for(source_text: str, values: dict[str, str]) -> str:
    """The CQ Enhancer's cached render of this upscale input, or "" when CQ is off or it is not rendered."""
    if upscale_method(values) != "ltx25cq" or not source_text:
        return ""
    source = resolve(source_text)
    if not source.is_file():
        return ""
    metrics = video_metrics(source)
    width, height = int(metrics.get("width") or 0), int(metrics.get("height") or 0)
    if width <= 0 or height <= 0:
        return ""
    from upscale_video import cq_render_path

    render = cq_render_path(source, *cq_size_for(values, width, height))
    return rel(render) if render.is_file() else ""


def upscale_identity_model(values: dict[str, str]) -> tuple[str, bool, str]:
    """The (model, pre_downscale, scale) an upscale output's name is keyed on.

    A CQ-enhanced upscale is named for its finishing backend too, so switching
    that backend never reuses the other one's output.
    """
    method = upscale_method(values)
    backend = upscale_backend(values)
    model = f"ltx25cq-{backend}" if method == "ltx25cq" else method
    pre_downscale = backend == "flashvsr" and is_true(values, "flashvsr_pre_downscale")
    return model, pre_downscale, values.get("flashvsr_scale", "2") if backend == "flashvsr" else "2"


def upscale_output_for(source_text: str, values: dict[str, str]) -> str:
    if not source_text:
        return ""
    source = resolve(source_text)
    width, height = upscale_target_size(values)
    ident = aid.upscale_identity(source.stem, width, height, *upscale_identity_model(values))
    return rel(ROOT / "output" / "upscaled" / aid.artifact_name(aid.source_word(source.name), "upscale", ident, "mp4"))


def soundtrack_output_for(source_text: str, values: dict[str, str]) -> str:
    if not source_text:
        return ""
    source = resolve(source_text)
    music = is_true(values, "create_music", "true")
    sfx = is_true(values, "create_sfx", "true")
    ident = aid.soundtrack_identity(source.stem, music, sfx)
    # The video stream is copied, so a ProRes recomposition needs a .mov (MP4 cannot hold ProRes).
    extension = "mov" if source.suffix.lower() == ".mov" else "mp4"
    return rel(ROOT / "output" / "with_soundtrack" / aid.artifact_name(aid.source_word(source.name), "audio", ident, extension))


def upscale_preview_output_for(source_text: str, values: dict[str, str]) -> str:
    if not source_text:
        return ""
    source = resolve(source_text)
    width, height = upscale_target_size(values)
    seconds = str(values.get("preview_seconds", "6") or "6")
    model, pre_downscale, scale = upscale_identity_model(values)
    ident = aid.upscale_preview_identity(source.stem, width, height, model, seconds, pre_downscale, scale)
    return rel(ROOT / "output" / "upscaled" / "previews" / aid.artifact_name(aid.source_word(source.name), "upscalepreview", ident, "mp4"))


def source_duration_text(source: Path) -> str:
    try:
        duration = float(video_metrics(source).get("duration") or 0)
    except Exception:
        return ""
    return f"{duration:.3f}" if duration > 0 else ""


def source_video_height(source_text: str) -> int:
    try:
        source = resolve_video_source(source_text)
        metrics = video_metrics(source)
        return even_int(int(metrics.get("height") or 720))
    except Exception:
        return 720


# Size math is centralised in scripts/artifact_ids.py so the GUI and the producer scripts agree.
def resolved_outpaint_height(source_text: str, target_height_text: str = "720") -> int:
    return aid.resolved_height(source_video_height(source_text), target_height_text)


def outpaint_size_for_source(source_text: str, aspect: str, target_height_text: str = "720") -> tuple[int, int]:
    return aid.delivery_size(source_video_height(source_text), aspect, target_height_text)


def recomp_preview_layout(settings: dict) -> dict:
    """Where Recomposition lays the source over the outpainted canvas, for the Recomp preview.

    The same placement final_composite.py uses (trims, extends, each chunk's offset), in
    delivery-canvas pixels, so the preview never has to guess it from aspect ratios.
    """
    values = settings.get("recomp", {})
    outpaint_values = settings.get("outpaint", {})
    source_text = values.get("source", "")
    outpainted_text = values.get("outpainted_video", "")
    if not source_text or not outpainted_text:
        return {}
    source_metrics = video_metrics(resolve(source_text))
    source_w, source_h = int(source_metrics.get("width") or 0), int(source_metrics.get("height") or 0)
    if not (source_w and source_h):
        return {}
    canvas_w, canvas_h = outpaint_size_for_source(pipeline_source_text(settings), outpaint_values.get("target_aspect", "16:9"), outpaint_values.get("target_height", "720"))
    crop, _black = _outpaint_crop_black(outpaint_values)
    placement = source_placement(source_w, source_h, canvas_w, canvas_h, tuple(crop))
    left, _right, top, _bottom, visible_w, visible_h = crop_box(source_w, source_h, *crop)
    offsets = []
    chunk_manifest = outpaint_chunk_manifest_for(outpaint_source_for_settings(settings), outpaint_values)
    spans = chunk_plan.read_offset_spans(resolve(chunk_manifest)) if chunk_manifest else []
    if spans:
        outpainted_metrics = video_metrics(resolve(outpainted_text))
        outpainted_w = int(outpainted_metrics.get("width") or canvas_w)
        outpainted_h = int(outpainted_metrics.get("height") or canvas_h)
        offsets = [
            dict(span, x=round(span["x"] * canvas_w / outpainted_w), y=round(span["y"] * canvas_h / outpainted_h))
            for span in spans
        ]
    return {
        "canvas": [canvas_w, canvas_h],
        "source": [source_w, source_h],
        "visible": [left, top, visible_w, visible_h],
        "placement": [placement.x, placement.y, placement.width, placement.height],
        "offsets": offsets,
    }


def outpaint_work_size_for_source(source_text: str, aspect: str, target_height_text: str = "720") -> tuple[int, int]:
    return aid.work_size(source_video_height(source_text), aspect, target_height_text)


def outpaint_chunk_dir_for(source_text: str, values: dict[str, str]) -> Path:
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    width, height = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    tag = f"chunks{outpaint_model_tag_suffix(values)}"
    return ROOT / ".cache" / "outpaint_chunks" / aid.outpaint_basename(source.name, aspect, width, height, crop, black, tag)


def legacy_ltx25_outpaint_chunk_manifest_for(source_text: str, values: dict[str, str]) -> Path:
    """Return the pre-v1.0 model-specific LTX 2.5 manifest path.

    Render caches remain model-specific, but the CSV is user-authored project data. Older
    ARP builds accidentally gave LTX 2.5 a separate CSV, making settings and guide frames
    appear to vanish whenever the model selector changed.
    """
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    width, height = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    return ROOT / "manifests" / "outpaint_chunks" / aid.outpaint_name(
        source.name, aspect, width, height, crop, black, "chunks25", "csv"
    )


def outpaint_chunk_manifest_for(source_text: str, values: dict[str, str]) -> str:
    if not source_text:
        return ""
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    width, height = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    # Model choice affects generated files, not the user's chunk plan. All engines share this
    # manifest so model comparison cannot discard seeds, prompts, offsets, guide frames, or
    # previous-chunk guide choices.
    return rel(ROOT / "manifests" / "outpaint_chunks" / aid.outpaint_name(source.name, aspect, width, height, crop, black, "chunks", "csv"))


def snap_section_time(value: object, fps: float) -> object:
    """A section edge moved to the exact time of its nearest frame; anything else is left alone."""
    try:
        seconds = float(str(value))
        return f"{round(seconds * fps) / fps:.6f}" if seconds > 0 and fps > 0 else value
    except (ValueError, OverflowError):
        return value


def section_clips_with_same_start(source: Path) -> list[Path]:
    """Other section clips of this source that start at the same time, newest first.

    Only their end differs, so a frame number means the same picture in each of them, and work
    keyed on one clip's name (guide frames, shot lists) still applies to the others.
    """
    pattern = re.compile(r"(.+)_(\d{10})_\d{10}_(?:low|medium|high|lossless)\.mkv")
    match = pattern.fullmatch(source.name)
    if not match or source.parent.name != "source_sections" or not source.parent.is_dir():
        return []
    stem, start = match.group(1), match.group(2)
    clips = []
    for path in source.parent.iterdir():
        other = pattern.fullmatch(path.name)
        if other and path.name != source.name and other.group(1) == stem and other.group(2) == start:
            clips.append(path)
    return sorted(clips, key=lambda path: path.stat().st_mtime, reverse=True)


def legacy_outpaint_chunk_manifests(source_text: str, values: dict[str, str]) -> list[Path]:
    """Chunk plans for this source and geometry that were saved under older names.

    The plan's name hashes its identity, so an identity version bump, the 2026-09-15 rename of
    section clips (``<stem>_<range>.mp4`` became ``<stem>_<range>_<profile>.mkv``) or moving the
    section's end gives the same plan a new name, and its guide frames appear to vanish. Edited
    plans come first, then the newest.
    """
    if not source_text:
        return []
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    width, height = outpaint_work_size_for_source(source_text, aspect, values.get("target_height", "720"))
    crop, black = _outpaint_crop_black(values)
    current = resolve(outpaint_chunk_manifest_for(source_text, values))
    source_names = [source.name]
    section = re.fullmatch(r"(.+_\d{10}_\d{10})_(?:low|medium|high|lossless)\.mkv", source.name)
    if section and source.parent.name == "source_sections":
        source_names.append(f"{section.group(1)}.mp4")
    source_names.extend(clip.name for clip in section_clips_with_same_start(source))
    basenames: list[str] = []
    for name in source_names:
        basenames.append(aid.outpaint_basename(name, aspect, width, height, crop, black, "chunks"))
        basenames.extend(aid.legacy_outpaint_basenames(name, aspect, width, height, crop, black, "chunks"))
    found = [
        path for path in dict.fromkeys(ROOT / "manifests" / "outpaint_chunks" / f"{base}.csv" for base in basenames)
        if path != current and path.is_file()
    ]
    return sorted(found, key=lambda path: (chunk_manifest_has_user_edits(path), path.stat().st_mtime), reverse=True)


def migrate_legacy_outpaint_chunk_manifest(source_text: str, values: dict[str, str], manifest: Path) -> None:
    """Recover a chunk plan saved under an older name when no current-name plan exists yet."""
    if manifest.exists():
        return
    legacy = legacy_ltx25_outpaint_chunk_manifest_for(source_text, values)
    if legacy.exists() and legacy != manifest:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, manifest)
        APP.log.append(
            f"Recovered outpaint chunk settings and guide frames from legacy LTX 2.5 manifest: {rel(legacy)}"
        )
        return
    older = legacy_outpaint_chunk_manifests(source_text, values)
    if older:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(older[0], manifest)
        APP.log.append(f"Recovered outpaint chunk settings and guide frames saved under an older name: {rel(older[0])}")


def outpaint_raw_chunk(path: Path) -> Path:
    """Raw chunks are .mkv (lossless profile) or .mp4 (lossy profiles and older chunks)."""
    other = path.with_suffix(".mp4" if path.suffix.lower() == ".mkv" else ".mkv")
    return other if not path.exists() and other.exists() else path


def outpaint_chunk_offset_slug(row: dict[str, str]) -> str:
    try:
        offset_x = int(float(row.get("offset_x", "0") or 0))
        offset_y = int(float(row.get("offset_y", "0") or 0))
    except ValueError:
        offset_x = offset_y = 0
    return "" if not (offset_x or offset_y) else f"_ox{offset_x:+d}_oy{offset_y:+d}"


def outpaint_offset_value(value: str) -> int:
    try:
        return int(float(value or 0))
    except ValueError:
        return 0


def outpaint_chunk_offset_mode(row: dict[str, str]) -> str:
    mode = str(row.get("offset_mode", "")).strip().lower()
    if mode in {"inherit", "custom"}:
        return mode
    return "custom" if outpaint_offset_value(row.get("offset_x", "0")) or outpaint_offset_value(row.get("offset_y", "0")) else "inherit"


def apply_outpaint_chunk_offsets(row: dict[str, str], default_x: int, default_y: int) -> None:
    mode = outpaint_chunk_offset_mode(row)
    row["offset_mode"] = mode
    if mode == "inherit":
        row["offset_x"] = str(default_x)
        row["offset_y"] = str(default_y)
    else:
        row["offset_x"] = str(outpaint_offset_value(row.get("offset_x", "0")))
        row["offset_y"] = str(outpaint_offset_value(row.get("offset_y", "0")))


def outpaint_prepared_for(source_text: str, values: dict[str, str]) -> Path:
    source = resolve_video_source(source_text)
    aspect = values.get("target_aspect", "16:9")
    height_text = values.get("target_height", "720")
    work_w, work_h = outpaint_work_size_for_source(source_text, aspect, height_text)
    crop, black = _outpaint_crop_black(values)
    return ROOT / "intermediate" / "outpaint_prepared" / aid.outpaint_name(source.name, aspect, work_w, work_h, crop, black, "prepared", "mkv")


def ensure_outpaint_prepared_canvas(source_text: str, values: dict[str, str]) -> Path:
    source = resolve_video_source(source_text)
    prepared = outpaint_prepared_for(source_text, values)
    if prepared.exists():
        return prepared

    crop, _black = _outpaint_crop_black(values)
    cmd = [
        sys.executable,
        str(SCRIPTS / "prepare_outpaint_input.py"),
        "--source",
        str(source),
        "--target-aspect",
        values.get("target_aspect", "16:9"),
        "--output",
        str(prepared),
        "--crop-left",
        str(crop[0]),
        "--crop-right",
        str(crop[1]),
        "--crop-top",
        str(crop[2]),
        "--crop-bottom",
        str(crop[3]),
        "--target-width",
        str(outpaint_work_size_for_source(source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720"))[0]),
        "--target-height",
        str(outpaint_work_size_for_source(source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720"))[1]),
        "--delivery-width",
        str(outpaint_size_for_source(source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720"))[0]),
        "--delivery-height",
        str(outpaint_size_for_source(source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720"))[1]),
        "--intermediate-profile",
        APP.settings.get("cloud", {}).get("intermediate_format", "high"),
    ]
    if is_true(values, "outpaint_all_black_regions"):
        cmd.append("--outpaint-all-black-regions")
    APP.log.append(f"Preparing expanded canvas for guide frame: {rel(prepared)}")
    APP.log.append("> " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, check=False, capture_output=True, text=True)
    for line in (result.stdout or "").splitlines():
        APP.log.append(line)
    for line in (result.stderr or "").splitlines():
        APP.log.append(line)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout or "Could not prepare expanded outpaint canvas.")
    if not prepared.exists():
        raise RuntimeError(f"Prepared expanded canvas was not created: {prepared}")
    return prepared


def outpaint_chunks_state(settings: dict) -> dict:
    try:
        ensure_source_section_clip(settings)
    except Exception as exc:
        return {"manifest": "", "rows": [], "error": f"Could not prepare selected source section: {exc}"}

    source_text = outpaint_source_for_settings(settings)
    if not source_text:
        return {"manifest": "", "rows": []}
    source = resolve_video_source(source_text)
    if not source.exists():
        if is_true(settings.get("global", {}), "stabilize"):
            return {"manifest": "", "rows": [], "error": "Run Stabilization first so Outpainting has its upstream video."}
        if is_true(settings.get("global", {}), "cleanup"):
            return {"manifest": "", "rows": [], "error": "Run Clean Up first so Outpainting has its upstream video."}
        return {"manifest": "", "rows": [], "error": f"Source material is not a readable file: {source}"}
    values = settings.get("outpaint", {})
    metrics = video_metrics(source)
    fps = metrics.get("fps") or 24.0
    total_frames = int(metrics.get("frames") or 0)
    if total_frames <= 0:
        message = f"Outpaint chunk preview skipped; could not count frames in: {source}"
        APP.log.append(message)
        return {"manifest": "", "rows": [], "error": message}
    try:
        chunk_seconds = float(values.get("chunk_seconds", "20") or 20)
    except ValueError:
        chunk_seconds = 20.0
    try:
        overlap_frames = int(float(values.get("overlap_frames", "8") or 8))
    except ValueError:
        overlap_frames = 8
    chunk_dir = outpaint_chunk_dir_for(source_text, values)
    manifest = resolve(outpaint_chunk_manifest_for(source_text, values))
    migrate_legacy_outpaint_chunk_manifest(source_text, values, manifest)
    import_outside_guide_images(manifest)
    values["manifest"] = rel(manifest)
    existing = read_outpaint_chunk_rows(manifest)
    max_frames, overlap_frames = outpaint_chunk_limits(source_text, values, overlap_frames)
    ranges = chunk_plan.chunk_ranges(total_frames, fps, chunk_seconds, overlap_frames, existing, max_frames)
    stored = existing
    existing = chunk_plan.remap_chunk_rows(stored, ranges)
    if existing is not stored:
        APP.log.append("Outpaint chunk layout changed; guide frames were moved to the chunks that now contain them.")
    global_prompt = values.get("prompt") or OUTPAINT_PROMPT
    global_negative = values.get("negative_prompt", "")
    default_offset_x = outpaint_offset_value(values.get("offset_x", "0"))
    default_offset_y = outpaint_offset_value(values.get("offset_y", "0"))
    rows = []
    manifest_needs_write = len(ranges) != len(stored)
    for index, start_frame, end_frame in ranges:
        row = dict(existing.get(index, {}))
        apply_outpaint_chunk_offsets(row, default_offset_x, default_offset_y)
        offset_slug = outpaint_chunk_offset_slug(row)
        prepared = chunk_dir / f"prepared_{index:04d}_{start_frame:06d}_{end_frame:06d}{offset_slug}.mkv"
        raw = outpaint_raw_chunk(chunk_dir / f"raw_{index:04d}_{start_frame:06d}_{end_frame:06d}{offset_slug}.mkv")
        row.update({
            "chunk_index": str(index),
            "start_frame": str(start_frame),
            "end_frame": str(end_frame),
            "start_seconds": f"{start_frame / fps:.6f}",
            "end_seconds": f"{end_frame / fps:.6f}",
            "prepared_path": rel(prepared),
            "raw_path": rel(raw),
        })
        row.setdefault("custom_seconds", "")
        if not row.get("seed"):
            row["seed"] = str(42 + index)
        row.setdefault("prompt_suffix", "")
        row.setdefault("negative_suffix", "")
        row.setdefault("guide_image", "")
        row.setdefault("guide_strength", "0.7")
        row.setdefault("guide_end_image", "")
        row.setdefault("guide_end_strength", "1.0")
        row.setdefault("guide_frames", "")
        row.setdefault("auto_start_guide", "true")
        if row != stored.get(index):
            manifest_needs_write = True
        rows.append(row)
    # State polling is read-only once the chunk structure is current. Rewriting an
    # unchanged snapshot here can race an Accept request and restore its old guide image.
    if manifest_needs_write:
        write_outpaint_chunk_rows(manifest, rows)
    finished_outputs = [path for path in outpaint_render_outputs_for_settings(source_text, values) if path.exists()]
    finished_output = finished_outputs[0] if finished_outputs else None
    view_rows = []
    for row in rows:
        raw = resolve(row["raw_path"])
        prepared = resolve(row["prepared_path"])
        chunk_index = int(row["chunk_index"])
        previous_raw = None
        if chunk_index > 0 and (chunk_index - 1) < len(rows):
            previous_raw = resolve(rows[chunk_index - 1]["raw_path"])
        start_seconds = float(row["start_seconds"])
        end_seconds = float(row["end_seconds"])
        middle_seconds = (start_seconds + end_seconds) / 2
        length_frames = int(row["end_frame"]) - int(row["start_frame"])
        aspect = values.get("target_aspect", "16:9")
        guides = _build_guide_frames_view(row, source_text, aspect, start_seconds, end_seconds, fps, length_frames)
        raw_preview = raw if raw.exists() else finished_output
        view_rows.append(row | {
            "index": chunk_index,
            "start": float(row["start_seconds"]),
            "end": float(row["end_seconds"]),
            "fps": fps,
            "total_frames": total_frames,
            "length_frames": length_frames,
            "max_length_frames": max(1, min(max_frames or total_frames, total_frames - int(row["start_frame"]))),
            "max_chunk_frames": max_frames,
            "start_label": format_timecode(float(row["start_seconds"])),
            "end_label": format_timecode(float(row["end_seconds"])),
            "raw_exists": bool(raw_preview),
            "raw_mtime": int(raw_preview.stat().st_mtime_ns) if raw_preview else 0,
            "prepared_exists": prepared.exists(),
            "guides": guides,
            "auto_start_guide_available": bool(previous_raw and previous_raw.exists()),
            "auto_start_guide_source_index": chunk_index - 1 if previous_raw and previous_raw.exists() else None,
            # The previous chunk's frame that shows this chunk's first source frame (where the
            # overlap starts): the frame outpaint_video.py hands over as the start guide.
            "auto_start_guide_frame": (
                int(row["start_frame"]) - int(rows[chunk_index - 1]["start_frame"])
                if chunk_index > 0 and (chunk_index - 1) < len(rows) else None
            ),
            "source_start_preview": "",
            "source_middle_preview": "",
            "source_end_preview": "",
            "raw_start_preview": "",
            "raw_middle_preview": "",
            "raw_end_preview": "",
            "effective_prompt": combine_outpaint_prompt(global_prompt, row.get("prompt_suffix", "")),
            "effective_negative_prompt": combine_outpaint_prompt(global_negative, row.get("negative_suffix", "")),
        })
    return {"manifest": rel(manifest), "rows": view_rows}


def outpaint_chunk_preview(settings: dict, chunk_index: int, kind: str, position: str) -> str:
    chunks = outpaint_chunks_state(settings)
    row = next((r for r in chunks.get("rows", []) if int(r.get("index", -1)) == chunk_index), None)
    if row is None:
        raise IndexError(f"Outpaint chunk not found: {chunk_index + 1}")

    # "handoff:<n>" = frame n of this chunk's raw render (the start guide the next chunk gets).
    handoff_frame = None
    if kind == "raw" and position.startswith("handoff:"):
        try:
            handoff_frame = max(0, int(position.split(":", 1)[1]))
        except ValueError:
            handoff_frame = None
    position = position if position in {"start", "middle", "end"} else ("end" if handoff_frame is not None else "middle")
    fps = max(1.0, float(row.get("fps", 24) or 24))
    start_seconds = float(row.get("start", 0.0) or 0.0)
    end_seconds = float(row.get("end", start_seconds) or start_seconds)
    duration = max(0.0, end_seconds - start_seconds)

    if position == "start":
        offset = 0.0
    elif position == "end":
        offset = max(0.0, duration - (1.0 / fps))
    else:
        offset = duration / 2

    if kind == "raw":
        raw = outpaint_raw_chunk(resolve(str(row.get("raw_path", ""))))
        raw_is_chunk = raw.exists()
        if not raw_is_chunk:
            source_text = outpaint_source_for_settings(settings)
            raw = next((path for path in outpaint_render_outputs_for_settings(source_text, settings.get("outpaint", {})) if path.exists()), raw)
        if not raw.exists():
            return ""
        raw_fps = fps
        raw_duration = duration
        try:
            raw_metrics = video_metrics(raw)
            raw_fps = max(1.0, float(raw_metrics.get("fps") or fps))
            raw_duration = max(0.0, float(raw_metrics.get("duration") or duration))
        except Exception:
            raw_fps = fps
            raw_duration = duration
        if position == "start":
            raw_offset = 0.0 if raw_is_chunk else start_seconds
        elif position == "end":
            raw_offset = max(0.0, raw_duration - (1.0 / raw_fps)) if raw_is_chunk else start_seconds + offset
        else:
            raw_offset = raw_duration / 2 if raw_is_chunk else start_seconds + offset
        if handoff_frame is not None and raw_is_chunk:
            # Mid-frame time so the seek lands on exactly that frame.
            raw_offset = min(max(0.0, raw_duration - 0.5 / raw_fps), (handoff_frame + 0.5) / raw_fps)
            position = f"handoff{handoff_frame}"
        try:
            raw_identity = f"{raw.stat().st_mtime_ns}_{raw.stat().st_size}"
        except OSError:
            raw_identity = "current"
        return chunk_frame_preview(raw, raw_offset, f"raw_{chunk_index}_{position}_{raw_identity}")

    source_text = outpaint_source_for_settings(settings)
    if not source_text:
        return ""
    aspect = settings.get("outpaint", {}).get("target_aspect", "16:9")
    try:
        offset_x = int(float(row.get("offset_x", "0") or 0))
        offset_y = int(float(row.get("offset_y", "0") or 0))
    except ValueError:
        offset_x = offset_y = 0
    return aspect_preview_at(source_text, aspect, start_seconds + offset, offset_x, offset_y)


def outpaint_chunk_limits(source_text: str, values: dict[str, str], overlap_frames: int) -> tuple[int, int]:
    """(max frames per chunk, overlap) for the chosen model, matching outpaint_video.py.

    Wan VACE and MiniMax H3 render a chunk in one pass, so their chunks are capped by what one
    pass holds at their canvas size, and overlap by at least the finished frames each pass opens with.
    """
    model = values.get("outpaint_model")
    if model not in {"wanvace", "h3"}:
        return 0, overlap_frames
    width, height = outpaint_work_size_for_source(source_text, values.get("target_aspect", "16:9"), values.get("target_height", "720"))
    if model == "h3":
        settings = h3.H3Settings()
        return settings.pass_frames(*aid.h3_render_size(width, height)), max(overlap_frames, settings.context_frames)
    return wan.WanSettings().pass_frames(width, height), max(overlap_frames, wan.WAN_CONTEXT_FRAMES)


def _truthy_payload_value(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def redact_command_for_log(cmd: list[str]) -> str:
    redacted: list[str] = []
    hide_next = False
    for part in cmd:
        if hide_next:
            redacted.append("[redacted]")
            hide_next = False
            continue
        redacted.append(part)
        if part in {"--api-key", "--openai-api-key", "--h3-2k-api-key", "--huggingface-token"}:
            hide_next = True
    return " ".join(redacted)


def update_outpaint_chunk(index: int, seed: str, prompt_suffix: str, custom_seconds: str = "", negative_suffix: str = "", guide_strength: str = "", guide_end_strength: str = "", custom_length=None, offset_x: str = "0", offset_y: str = "0", auto_start_guide=None, offset_override=None) -> None:
    state = outpaint_chunks_state(APP.settings)
    manifest_text = state.get("manifest", "")
    if not manifest_text:
        raise RuntimeError("No outpaint chunk manifest is available yet.")
    rows = read_outpaint_chunk_rows(resolve(str(manifest_text)))
    if index not in rows:
        raise IndexError(f"Outpaint chunk not found: {index + 1}")
    row = rows[index]
    row["seed"] = str(int(float(seed or row.get("seed") or 42 + index)))
    row["prompt_suffix"] = prompt_suffix
    row["negative_suffix"] = negative_suffix
    if offset_override is None:
        offset_override = bool(outpaint_offset_value(offset_x) or outpaint_offset_value(offset_y))
    row["offset_mode"] = "custom" if _truthy_payload_value(offset_override) else "inherit"
    if row["offset_mode"] == "custom":
        row["offset_x"] = str(outpaint_offset_value(offset_x))
        row["offset_y"] = str(outpaint_offset_value(offset_y))
    else:
        values = APP.settings.get("outpaint", {})
        row["offset_x"] = str(outpaint_offset_value(values.get("offset_x", "0")))
        row["offset_y"] = str(outpaint_offset_value(values.get("offset_y", "0")))
    if auto_start_guide is None:
        auto_start_guide = row.get("auto_start_guide", "true")
    row["auto_start_guide"] = "true" if _truthy_payload_value(auto_start_guide) else "false"
    use_custom_length = _truthy_payload_value(custom_length) if custom_length is not None else bool(custom_seconds)
    if use_custom_length and custom_seconds:
        row["custom_seconds"] = f"{max(0.1, float(custom_seconds)):.3f}"
    else:
        row["custom_seconds"] = ""
    if guide_strength:
        try:
            row["guide_strength"] = f"{max(0.0, min(1.0, float(guide_strength))):.3f}"
        except ValueError:
            pass
    if guide_end_strength:
        try:
            row["guide_end_strength"] = f"{max(0.0, min(1.0, float(guide_end_strength))):.3f}"
        except ValueError:
            pass
    ordered = [rows[key] for key in sorted(rows)]
    write_outpaint_chunk_rows(resolve(str(manifest_text)), ordered)
    APP.log.append(f"Saved outpaint chunk {index + 1}: seed {row['seed']}")


def remove_cached_file(path: Path) -> bool:
    removed = False
    for candidate in (path, path.with_suffix(path.suffix + ".sig.json"), path.with_suffix(path.suffix + ".partial")):
        try:
            if candidate.exists() and candidate.is_file():
                candidate.unlink()
                removed = True
        except PermissionError:
            APP.log.append(f"Could not delete cached file because it is open in another process: {rel(candidate)}")
        except OSError as exc:
            APP.log.append(f"Could not delete cached file {rel(candidate)}: {exc}")
    return removed


def clear_cached_guide_frames(manifest: Path, index: int) -> int:
    guide_dir = ROOT / "intermediate" / "outpaint_guides" / manifest.stem
    if not guide_dir.exists():
        # Also check legacy path name used before the anchorâ†’guide rename.
        guide_dir = ROOT / "intermediate" / "outpaint_anchors" / manifest.stem
        if not guide_dir.exists():
            return 0
    removed = 0
    for path in guide_dir.glob(f"chunk_{index:04d}_*"):
        if path.is_file() and remove_cached_file(path):
            removed += 1
    return removed


def install_outpaint_guide(index: int) -> dict[str, str]:
    state = outpaint_chunks_state(APP.settings)
    manifest_text = state.get("manifest", "")
    if not manifest_text:
        raise RuntimeError("No outpaint chunk manifest is available yet.")
    manifest = resolve(str(manifest_text))
    rows = read_outpaint_chunk_rows(manifest)
    if index not in rows:
        raise IndexError(f"Outpaint chunk not found: {index + 1}")

    current = rows[index].get("guide_image", "")
    selected = browse_path("image", current)
    if not selected:
        return {"selected": "", "guide_image": current}

    source = resolve(selected)
    if source.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError("Choose a PNG or JPEG image for the outpaint guide frame.")
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(source)

    target_dir = ROOT / "intermediate" / "outpaint_guides" / manifest.stem
    target = target_dir / f"chunk_{index:04d}_guide{source.suffix.lower()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    rows[index]["guide_image"] = rel(target)
    write_outpaint_chunk_rows(manifest, [rows[key] for key in sorted(rows)])
    APP.log.append(f"Installed outpaint guide frame for chunk {index + 1}: {rel(target)}")
    return {"selected": selected, "guide_image": rel(target)}


def clear_outpaint_guide(index: int) -> dict[str, str]:
    state = outpaint_chunks_state(APP.settings)
    manifest_text = state.get("manifest", "")
    if not manifest_text:
        raise RuntimeError("No outpaint chunk manifest is available yet.")
    manifest = resolve(str(manifest_text))
    rows = read_outpaint_chunk_rows(manifest)
    if index not in rows:
        raise IndexError(f"Outpaint chunk not found: {index + 1}")
    removed = clear_cached_guide_frames(manifest, index)
    rows[index]["guide_image"] = ""
    if "anchor_image" in rows[index]:
        rows[index]["anchor_image"] = ""
    write_outpaint_chunk_rows(manifest, [rows[key] for key in sorted(rows)])
    suffix = f" and deleted {removed} cached file(s)" if removed else ""
    APP.log.append(f"Cleared outpaint guide frame for chunk {index + 1}{suffix}")
    return {"guide_image": ""}


def clear_outpaint_anchor(index: int) -> dict[str, str]:
    return clear_outpaint_guide(index)


def install_outpaint_end_guide(index: int) -> dict[str, str]:
    state = outpaint_chunks_state(APP.settings)
    manifest_text = state.get("manifest", "")
    if not manifest_text:
        raise RuntimeError("No outpaint chunk manifest is available yet.")
    manifest = resolve(str(manifest_text))
    rows = read_outpaint_chunk_rows(manifest)
    if index not in rows:
        raise IndexError(f"Outpaint chunk not found: {index + 1}")

    current = rows[index].get("guide_end_image", "")
    selected = browse_path("image", current)
    if not selected:
        return {"selected": "", "guide_end_image": current}

    source = resolve(selected)
    if source.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError("Choose a PNG or JPEG image for the outpaint end guide frame.")
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(source)

    target_dir = ROOT / "intermediate" / "outpaint_guides" / manifest.stem
    target = target_dir / f"chunk_{index:04d}_guide_end{source.suffix.lower()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    rows[index]["guide_end_image"] = rel(target)
    write_outpaint_chunk_rows(manifest, [rows[key] for key in sorted(rows)])
    APP.log.append(f"Installed outpaint end guide frame for chunk {index + 1}: {rel(target)}")
    return {"selected": selected, "guide_end_image": rel(target)}


def clear_outpaint_end_guide(index: int) -> dict[str, str]:
    state = outpaint_chunks_state(APP.settings)
    manifest_text = state.get("manifest", "")
    if not manifest_text:
        raise RuntimeError("No outpaint chunk manifest is available yet.")
    manifest = resolve(str(manifest_text))
    rows = read_outpaint_chunk_rows(manifest)
    if index not in rows:
        raise IndexError(f"Outpaint chunk not found: {index + 1}")
    # Remove the end guide file if it's in our managed directory.
    current = rows[index].get("guide_end_image", "")
    if current:
        path = resolve(current)
        remove_cached_file(path)
    rows[index]["guide_end_image"] = ""
    write_outpaint_chunk_rows(manifest, [rows[key] for key in sorted(rows)])
    APP.log.append(f"Cleared outpaint end guide frame for chunk {index + 1}")
    return {"guide_end_image": ""}


from .http_handler import Handler, bind_context as bind_http_handler_context

bind_outpaint_guides_context(globals())
bind_project_io_context(globals())
bind_http_handler_context(globals())


APP.normalize_loaded_source_state()


def main() -> int:
    os.chdir(ROOT)
    install_shutdown_handlers()
    autostart_comfy = os.environ.get("AI_REMASTER_NO_COMFY_AUTOSTART") != "1"
    limit = 100
    if os.name == "nt":
        try:
            limit = cpu_limit_percent(APP.settings.get("execution", {}).get("cpu_limit_percent", "100"))
        except ValueError as exc:
            APP.log.append(str(exc))
    if autostart_comfy and limit == 100:
        start_comfy_if_needed()
    host = "127.0.0.1"
    requested_port = int(os.environ.get("AI_REMASTER_GUI_PORT", "8765"))
    server = create_server(host, requested_port)
    url = f"http://{host}:{server.server_port}/"
    print(f"AI Remaster GUI {APP_VERSION} running at {url}")
    if os.environ.get("AI_REMASTER_NO_BROWSER") != "1":
        webbrowser.open(url)
    if limit < 100:
        # Open the browser first so a newly launched browser stays outside ARP's job.
        try:
            limit_cpu_on_windows(limit)
            APP.log.append(f"Windows CPU limit: {limit}% shared by ARP and the workers it starts.")
        except OSError as exc:
            APP.log.append(f"Could not apply the Windows CPU limit of {limit}%. Local processing will run uncapped: {exc}")
        if autostart_comfy:
            start_comfy_if_needed()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        stop_started_comfy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

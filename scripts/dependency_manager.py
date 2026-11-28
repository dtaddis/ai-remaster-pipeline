from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from common import QWEN_IMAGE_EDIT_MODEL, ROOT
from model_paths import huggingface_cache_dir, resolve_comfy_model_path


FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"


@dataclass(frozen=True)
class HfModel:
    repo: str
    file: str
    destination: str


class HuggingFaceAccessError(RuntimeError):
    """A gated Hugging Face model could not be read with the active credentials."""

    def __init__(self, message: str, *, model_url: str = "") -> None:
        super().__init__(message)
        self.model_url = model_url


def huggingface_access_denied(exc: BaseException) -> bool:
    """Recognize Hub access failures without depending on a particular hub/httpx version."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        if getattr(response, "status_code", None) in {401, 403}:
            return True
        text = f"{type(current).__name__}: {current}".lower()
        if any(marker in text for marker in ("gatedrepoerror", "401 unauthorized", "403 forbidden", "access to model", "gated repo")):
            return True
        current = current.__cause__ or current.__context__
    return False


LTX_VIDEO_MODELS = [
    HfModel("QuantStack/LTX-2.3-GGUF", "LTX-2.3-distilled/LTX-2.3-distilled-Q4_K_M.gguf", "models/unet/LTX-2.3-distilled-Q4_K_M.gguf"),
    HfModel("Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors", "models/checkpoints/ltx-2.3-22b-dev-fp8.safetensors"),
    HfModel("Comfy-Org/ltx-2", "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors", "models/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors"),
    HfModel("Kijai/LTX2.3_comfy", "vae/LTX23_video_vae_bf16.safetensors", "models/vae/LTX23_video_vae_bf16.safetensors"),
]

LTX_AUDIO_MODELS = [
    HfModel("Kijai/LTX2.3_comfy", "vae/LTX23_audio_vae_bf16.safetensors", "models/vae/LTX23_audio_vae_bf16.safetensors"),
]

LTX_BASE_MODELS = [*LTX_VIDEO_MODELS, *LTX_AUDIO_MODELS]

# LTX 2.5's full BF16 pair is roughly 68 GB. Q4_K_M leaves materially more
# activation headroom on a 24 GB RTX 4090; the text encoder runs separately and
# can retain Q5_K_M conditioning quality through ComfyUI's offload path.
LTX25_GGUF_MODEL = "ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"
LTX25_TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf"
LTX25_VIDEO_VAE = "ltx-2.5-video-vae-conv-bf16.safetensors"
LTX25_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LTX25_LATENT_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
LTX25_PIXEL_UPSCALER_LORA = "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"
LTX25_CORE_MODELS = [
    HfModel("vantagewithai/LTX-2.5-GGUF", f"distilled/{LTX25_GGUF_MODEL}", f"models/diffusion_models/{LTX25_GGUF_MODEL}"),
    HfModel("elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF", LTX25_TEXT_ENCODER, f"models/text_encoders/{LTX25_TEXT_ENCODER}"),
    HfModel("Lightricks/LTX-2.5", f"vae/{LTX25_VIDEO_VAE}", f"models/vae/{LTX25_VIDEO_VAE}"),
]
LTX25_OUTPAINT_MODELS = [
    *LTX25_CORE_MODELS,
    HfModel("Lightricks/LTX-2.5", f"vae/{LTX25_AUDIO_VAE}", f"models/vae/{LTX25_AUDIO_VAE}"),
    HfModel("Lightricks/LTX-2.5", f"latent_upscale_models/{LTX25_LATENT_UPSCALER}", f"models/latent_upscale_models/{LTX25_LATENT_UPSCALER}"),
]
LTX25_PIXEL_UPSCALE_MODELS = [
    *LTX25_CORE_MODELS,
    HfModel(
        "Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler",
        LTX25_PIXEL_UPSCALER_LORA,
        f"models/loras/{LTX25_PIXEL_UPSCALER_LORA}",
    ),
]
# CQdesign's generative restoration IC-LoRA (V2). It enhances at the input size,
# so ARP runs it as a pre-pass and hands the result to a conventional upscaler.
# The author's recipe samples the dev transformer with the distilled LoRA at 0.5;
# the "dev" base reproduces that, the default reuses the local distilled GGUF.
LTX25_CQ_ENHANCER_LORA = "ltx2.5-CQ-enhancer-lora-V2.safetensors"
LTX25_DEV_GGUF_MODEL = "ltx-2.5-22b-dev-transformer-Q4_K_M.gguf"
LTX25_DISTILLED_LORA = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
LTX25_CQ_ENHANCER_LORA_MODEL = HfModel(
    "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs",
    LTX25_CQ_ENHANCER_LORA,
    f"models/loras/{LTX25_CQ_ENHANCER_LORA}",
)
LTX25_DEV_BASE_MODELS = [
    HfModel("vantagewithai/LTX-2.5-GGUF", f"dev/{LTX25_DEV_GGUF_MODEL}", f"models/diffusion_models/{LTX25_DEV_GGUF_MODEL}"),
    HfModel("Lightricks/LTX-2.5", f"loras/{LTX25_DISTILLED_LORA}", f"models/loras/{LTX25_DISTILLED_LORA}"),
]

# Wan 2.1 VACE 14B outpainting. Q4_K_M keeps the transformer near 12 GB on a 24 GB card; the
# lightx2v step-distill LoRA (VACE is built on the T2V 14B base) lets it sample in a few
# CFG-free steps instead of ~20 guided ones.
WAN_VACE_GGUF_MODEL = "Wan2.1_14B_VACE-Q4_K_M.gguf"
WAN_TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_VAE = "wan_2.1_vae.safetensors"
WAN_DISTILL_LORA = "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors"
WAN_VACE_OUTPAINT_MODELS = [
    HfModel("QuantStack/Wan2.1_14B_VACE-GGUF", WAN_VACE_GGUF_MODEL, f"models/diffusion_models/{WAN_VACE_GGUF_MODEL}"),
    HfModel("Comfy-Org/Wan_2.1_ComfyUI_repackaged", f"split_files/text_encoders/{WAN_TEXT_ENCODER}", f"models/text_encoders/{WAN_TEXT_ENCODER}"),
    HfModel("Comfy-Org/Wan_2.1_ComfyUI_repackaged", f"split_files/vae/{WAN_VAE}", f"models/vae/{WAN_VAE}"),
    HfModel("Kijai/WanVideo_comfy", f"Lightx2v/{WAN_DISTILL_LORA}", f"models/loras/{WAN_DISTILL_LORA}"),
]

# MiniMax H3 outpainting (FL2VA transformer + Fun ControlNet-Union inpaint patch). The pruned
# Q5_K_M transformer (~14 GB) suits 24 GB cards; the 32B Qwen3-VL text encoder runs once per pass
# and is offloaded before sampling. These community GGUFs carry the metadata ComfyUI-GGUF needs
# (Unsloth's H3 GGUFs have none and only load in stable-diffusion.cpp). Open weights under the MiniMax H3
# Community License, which excludes the EU, UK, South Korea and USA: ARP only downloads them
# after the user confirms they are licensed (--h3-license-confirmed).
H3_LICENSE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
H3_LICENSE_APPLICATION_URL = "https://platform.minimax.io/h3-license"
H3_DIFFUSION_GGUF = "MiniMax-H3-FL2VA-Pruned-Q5_K_M.gguf"
H3_TEXT_ENCODER_GGUF = "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"
H3_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_FUN_CONTROLNET = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"
# Alibaba PAI's official 8-step PDD acceleration for FL2VA: a trunk LoRA plus per-step output
# heads, loaded by the ComfyUI-MiniMax-H3-PDD-Acc pack (a plain LoRA loader drops the heads).
H3_PDD_ACC = "MiniMax-H3-FL2VA-Acc-8Step.safetensors"
H3_COLOR_MODELS = {
    "h3-fp8": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
    "h3-int8": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
}
H3_COMMON_MODELS = [
    HfModel("realrebelai/MiniMax-H3_GGUFs", H3_TEXT_ENCODER_GGUF, f"models/text_encoders/{H3_TEXT_ENCODER_GGUF}"),
    HfModel("Comfy-Org/MiniMax-H3", f"vae/{H3_VIDEO_VAE}", f"models/vae/{H3_VIDEO_VAE}"),
    HfModel("Comfy-Org/MiniMax-H3", f"model_patches/{H3_FUN_CONTROLNET}", f"models/model_patches/{H3_FUN_CONTROLNET}"),
]
H3_OUTPAINT_MODELS = [
    HfModel("Abiray/MiniMax-H3-Pruned-GGUF", H3_DIFFUSION_GGUF, f"models/diffusion_models/{H3_DIFFUSION_GGUF}"),
    *H3_COMMON_MODELS,
]
H3_PDD_FILE = HfModel("alibaba-pai/MiniMax-H3-Acc-LoRAs", H3_PDD_ACC, f"models/pdd_acc/{H3_PDD_ACC}")
H3_LICENSE_REQUIRED = (
    "MiniMax H3 needs a licence before ARP downloads or runs it. Its Community License "
    f"({H3_LICENSE_URL}) does not cover the EU, UK, South Korea or USA; users there can apply "
    f"at {H3_LICENSE_APPLICATION_URL}. Once you are licensed, tick 'I am licensed to use "
    "MiniMax H3' on the stage using it (or pass --h3-license-confirmed)."
)

OUTPAINT_LORA_FILES = [
    HfModel("Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting", "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", "models/loras/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"),
    HfModel("oumoumad/LTX-2.3-22b-IC-LoRA-Outpaint", "ltx-2.3-22b-ic-lora-outpaint.safetensors", "models/loras/ltx-2.3-22b-ic-lora-outpaint.safetensors"),
]
OUTPAINT_MODELS = [*LTX_VIDEO_MODELS, *OUTPAINT_LORA_FILES]

DEFAULT_OUTPAINT_LORA = "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"
OUMOUMAD_OUTPAINT_LORA = "ltx-2.3-22b-ic-lora-outpaint.safetensors"

OUTPAINT_DISTILLED_LORA_MODELS = [
    HfModel("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled-lora-384-1.1.safetensors", "models/loras/ltxv/ltx2/ltx-2.3-22b-distilled-lora-384-1.1.safetensors"),
]

CLEANUP_MODELS = [
    *LTX_BASE_MODELS,
    HfModel("oumoumad/ltx-2.3-dearchive-lora", "lora_weights_step_05000.safetensors", "models/loras/ltx-2.3-dearchive-lora.safetensors"),
]

# Lightricks' Colorization IC-LoRA: the grayscale shot is its full-video reference and it redraws
# the whole picture, brightness included. Gated (auto-approved) on Hugging Face.
LTX_COLORIZE_LORA = "ltx-2.3-22b-ic-lora-colorization-0.9.safetensors"
LTX_COLORIZE_MODELS = [
    *LTX_BASE_MODELS,
    HfModel("Lightricks/LTX-2.3-22b-IC-LoRA-Colorization", LTX_COLORIZE_LORA, f"models/loras/{LTX_COLORIZE_LORA}"),
]

QWEN_IMAGE_EDIT_MODELS = [
    HfModel("unsloth/Qwen-Image-Edit-2511-GGUF", QWEN_IMAGE_EDIT_MODEL, f"models/diffusion_models/{QWEN_IMAGE_EDIT_MODEL}"),
    HfModel("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    HfModel("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "models/vae/qwen_image_vae.safetensors"),
    HfModel("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
]

# Qwen-Image-2.1 (unified generate + edit, Sep 2026): an opt-in guide-editor engine and Reference
# Generation method. Its Qwen Research License allows research/evaluation use only, so it is never
# installed up front; these are fetched the first time the user picks it. The text encoder and VAE
# are ComfyUI's own int8 (convrot) / bf16 builds, as in its image_qwen_image_2_1_image_edit
# template. The transformer is Viggle's 6-step turbo distill (2.1's "Lightning", same research
# licence) merged into the same int8 convrot format: ~17 GB in all. The 40-step base transformer
# is fetched only when a script is run with --quality base.
QWEN_IMAGE_21_DIFFUSION = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_IMAGE_21_TURBO_DIFFUSION = "Qwen-Image-2.1-viggle-turbo-v0.3-6step-int8_convrot.safetensors"
QWEN_IMAGE_21_TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
QWEN_IMAGE_21_VAE = "qwen_image_2.1_vae_bf16.safetensors"
QWEN_IMAGE_21_LICENSE_URL = "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE"
QWEN_IMAGE_21_SHARED_MODELS = [
    HfModel("Comfy-Org/Qwen-Image-2.1", f"text_encoders/{QWEN_IMAGE_21_TEXT_ENCODER}", f"models/text_encoders/{QWEN_IMAGE_21_TEXT_ENCODER}"),
    HfModel("Comfy-Org/Qwen-Image-2.1", f"vae/{QWEN_IMAGE_21_VAE}", f"models/vae/{QWEN_IMAGE_21_VAE}"),
]
QWEN_IMAGE_21_TURBO_MODEL = HfModel("Viggle/Qwen-Image-2.1-viggle-turbo", QWEN_IMAGE_21_TURBO_DIFFUSION, f"models/diffusion_models/{QWEN_IMAGE_21_TURBO_DIFFUSION}")
QWEN_IMAGE_21_BASE_MODEL = HfModel("Comfy-Org/Qwen-Image-2.1", f"diffusion_models/{QWEN_IMAGE_21_DIFFUSION}", f"models/diffusion_models/{QWEN_IMAGE_21_DIFFUSION}")

# Music score: Stable Audio Open, loaded by ComfyUI core audio nodes from models/checkpoints.
# NOTE: stable-audio-open-1.0 is a *gated* repo - the user must accept its licence on Hugging
# Face and authenticate (`hf auth login` / HF_TOKEN) for the download to succeed. Audio models
# are therefore fetched in soft mode (see ensure_audio_models): a failure logs guidance and
# continues instead of aborting the run.
MUSIC_MODELS = [
    HfModel("stabilityai/stable-audio-open-1.0", "model.safetensors", "models/checkpoints/stable_audio_open_1.0.safetensors"),
    HfModel("google-t5/t5-base", "model.safetensors", "models/text_encoders/t5_base.safetensors"),
]

# Sound effects: MMAudio (video -> synchronized audio), kijai's ComfyUI-ready safetensors.
# These land in models/mmaudio/, where ComfyUI-MMAudio's loaders look by default.
SFX_MODELS = [
    HfModel("Kijai/MMAudio_safetensors", "mmaudio_large_44k_v2_fp16.safetensors", "models/mmaudio/mmaudio_large_44k_v2_fp16.safetensors"),
    HfModel("Kijai/MMAudio_safetensors", "mmaudio_vae_44k_fp16.safetensors", "models/mmaudio/mmaudio_vae_44k_fp16.safetensors"),
    HfModel("Kijai/MMAudio_safetensors", "mmaudio_synchformer_fp16.safetensors", "models/mmaudio/mmaudio_synchformer_fp16.safetensors"),
    HfModel("Kijai/MMAudio_safetensors", "apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors", "models/mmaudio/apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors"),
]


def ensure_ffmpeg_tools() -> tuple[Path, Path]:
    tool_dir = ROOT / ".cache" / "tools" / "ffmpeg"
    ffmpeg = tool_dir / "ffmpeg.exe"
    ffprobe = tool_dir / "ffprobe.exe"
    if ffmpeg.exists() and ffprobe.exists():
        return ffmpeg, ffprobe
    if os.name != "nt":
        found_ffmpeg = shutil.which("ffmpeg")
        found_ffprobe = shutil.which("ffprobe")
        if found_ffmpeg and found_ffprobe:
            return Path(found_ffmpeg), Path(found_ffprobe)
        raise FileNotFoundError("ffmpeg/ffprobe were not found. Automatic FFmpeg download is currently implemented for Windows.")

    archive = ROOT / ".cache" / "downloads" / "ffmpeg-release-essentials.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    tool_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading FFmpeg essentials from {FFMPEG_URL}")
        urllib.request.urlretrieve(FFMPEG_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            name = Path(member).name.lower()
            if name in {"ffmpeg.exe", "ffprobe.exe"} and "/bin/" in member.replace("\\", "/").lower():
                target = tool_dir / Path(member).name
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    if not ffmpeg.exists() or not ffprobe.exists():
        raise FileNotFoundError("Downloaded FFmpeg archive did not contain ffmpeg.exe and ffprobe.exe.")
    return ffmpeg, ffprobe


def ensure_huggingface_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
        return
    except ImportError:
        pass
    print("Installing huggingface_hub for on-demand model downloads.")
    subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)


def ensure_hf_models(comfy_dir: Path, models: list[HfModel], required: bool = True) -> None:
    """Download each model to comfy_dir/destination if missing.

    When ``required`` is False, a failed download (e.g. a gated repo without an access token)
    logs actionable guidance and continues instead of raising, so an optional/gated model does
    not abort the whole stage.
    """
    ensure_huggingface_hub()

    cache_root = huggingface_cache_dir(ROOT / ".cache" / "huggingface")
    cache_root.mkdir(parents=True, exist_ok=True)
    old_python_utf8 = os.environ.get("PYTHONUTF8")
    old_python_io = os.environ.get("PYTHONIOENCODING")
    old_progress = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    old_symlink_warning = os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING")
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    # Plain resumable HTTP rather than Xet: Xet assembles the file elsewhere and leaves the cache's
    # .incomplete file at 0 bytes, so ARP's progress (which watches that file) shows nothing, and
    # Xet transfers were seen to stall indefinitely (2026-10-08, Qwen-Image-2.1 / Viggle repos).
    # huggingface_hub reads HF_HUB_DISABLE_XET once at import, so set its constant directly.
    from huggingface_hub import constants as hf_constants

    old_disable_xet = hf_constants.HF_HUB_DISABLE_XET
    hf_constants.HF_HUB_DISABLE_XET = True
    try:
        for model in models:
            destination = resolve_comfy_model_path(comfy_dir, model.destination)
            print(f"Checking model: {model.repo}/{model.file}", flush=True)
            if destination.exists():
                print(f"Model already exists: {destination}", flush=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                size = remote_file_size(model.repo, model.file)
                size_text = f" ({format_bytes(size)})" if size else ""
                print(f"Downloading model: {model.repo}/{model.file}{size_text}", flush=True)
                downloaded = download_hf_file(model.repo, model.file, cache_root, size)
                copy_model_file(downloaded, destination, size or downloaded.stat().st_size)
                print(f"Downloaded: {destination}", flush=True)
            except Exception as exc:
                if required:
                    if huggingface_access_denied(exc):
                        model_url = f"https://huggingface.co/{model.repo}"
                        raise HuggingFaceAccessError(
                            f"Access to the required Hugging Face model {model.repo} was denied. "
                            f"Approve access at {model_url}. Browser approval alone does not authenticate "
                            "ARP's local downloader: run `hf auth login --force` from ARP's activated "
                            "environment (or set HF_TOKEN) using the same Hugging Face account, then retry the stage.",
                            model_url=model_url,
                        ) from None
                    raise
                print(f"Warning: could not auto-download {model.repo}/{model.file}: {exc}", flush=True)
                print(
                    f"Warning: place the file manually at {destination}, or accept the model "
                    f"licence on Hugging Face and authenticate (hf auth login / HF_TOKEN), then "
                    f"retry. See docs/installer-model-sources.md. Continuing without it.",
                    flush=True,
                )
    finally:
        restore_env("PYTHONUTF8", old_python_utf8)
        restore_env("PYTHONIOENCODING", old_python_io)
        restore_env("HF_HUB_DISABLE_PROGRESS_BARS", old_progress)
        restore_env("HF_HUB_DISABLE_SYMLINKS_WARNING", old_symlink_warning)
        hf_constants.HF_HUB_DISABLE_XET = old_disable_xet


def restore_env(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def remote_file_size(repo: str, filename: str) -> int:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id=repo, files_metadata=True)
        for sibling in info.siblings or []:
            if sibling.rfilename == filename and sibling.size:
                return int(sibling.size)
    except Exception:
        pass

    try:
        from huggingface_hub import hf_hub_url

        request = urllib.request.Request(hf_hub_url(repo, filename), method="HEAD")
        with urllib.request.urlopen(request, timeout=10) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else 0
    except Exception:
        return 0


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def download_hf_file(repo: str, filename: str, cache_root: Path, total_size: int = 0) -> Path:
    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": repo, "filename": filename, "cache_dir": cache_root}
    stop_progress = threading.Event()
    progress_thread = None
    if total_size > 0:
        baseline = cache_file_sizes(cache_root)
        progress_thread = threading.Thread(
            target=report_hf_download_progress,
            args=(cache_root, total_size, baseline, stop_progress),
            daemon=True,
        )
        progress_thread.start()
    try:
        if total_size > 0:
            downloaded = resumable_hf_download(repo, filename, cache_root, total_size)
        else:
            downloaded = Path(hf_hub_download(**kwargs))
        if total_size > 0:
            print("Download progress: 100%", flush=True)
        return downloaded
    finally:
        stop_progress.set()
        if progress_thread:
            progress_thread.join(timeout=1)


# Attempts in a row that may add no bytes before a download is abandoned.
DOWNLOAD_STALLED_ATTEMPTS = 6


def resumable_hf_download(repo: str, filename: str, cache_root: Path, total_size: int) -> Path:
    """Fetch one Hub file over HTTP, resuming with Range requests when the connection drops.

    hf_hub_download restarts from zero on every attempt and deletes its partial on failure, and
    the Hub's CDN was seen closing connections about 5 GB into multi-GB files (2026-10-08), so a
    large model could never finish on a slower line. The partial is kept as <file>.incomplete in
    ARP's cache, which report_hf_download_progress watches, and survives restarts of ARP too.
    """
    try:
        import httpx
    except ModuleNotFoundError as exc:
        if exc.name != "httpx":
            raise
        print("Installing httpx for resumable model downloads.", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "httpx"], check=True)
        import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    target = cache_root / "arp-downloads" / repo.replace("/", "--") / filename
    if target.is_file() and target.stat().st_size == total_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".incomplete")
    url = hf_hub_url(repo, filename)
    headers = build_hf_headers()
    stalled = 0
    while True:
        have = partial.stat().st_size if partial.exists() else 0
        if have >= total_size:
            break
        try:
            request_headers = {**headers, "Range": f"bytes={have}-"} if have else headers
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0)) as client:
                with client.stream("GET", url, headers=request_headers) as response:
                    response.raise_for_status()
                    # A server that ignores Range sends the whole file again: start over.
                    mode = "ab" if have and response.status_code == 206 else "wb"
                    with partial.open(mode) as handle:
                        for chunk in response.iter_bytes(8 * 1024 * 1024):
                            handle.write(chunk)
        except httpx.HTTPStatusError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            now = partial.stat().st_size if partial.exists() else 0
            stalled = 0 if now > have else stalled + 1
            if stalled >= DOWNLOAD_STALLED_ATTEMPTS:
                raise RuntimeError(f"Download of {repo}/{filename} keeps failing without progress: {exc}") from exc
            print(f"Connection dropped at {format_bytes(now)} of {format_bytes(total_size)} ({type(exc).__name__}); resuming.", flush=True)
            time.sleep(min(30, 2 ** stalled))
    if partial.stat().st_size != total_size:
        partial.unlink()
        raise RuntimeError(f"Download of {repo}/{filename} came back the wrong size; it will restart next time.")
    partial.replace(target)
    return target


def cache_file_sizes(cache_root: Path) -> dict[Path, int]:
    sizes: dict[Path, int] = {}
    if not cache_root.exists():
        return sizes
    for path in cache_root.rglob("*"):
        if path.is_file():
            try:
                sizes[path] = path.stat().st_size
            except OSError:
                pass
    return sizes


def report_hf_download_progress(cache_root: Path, total_size: int, baseline: dict[Path, int], stop: threading.Event) -> None:
    last_percent = -1
    last_downloaded = 0
    last_update_at = time.monotonic()
    last_heartbeat_at = 0.0
    started_at = time.monotonic()
    while not stop.wait(2):
        downloaded = estimate_downloaded_bytes(cache_root, baseline)
        if downloaded <= 0:
            continue
        now = time.monotonic()
        percent = max(0, min(99, int((downloaded / total_size) * 100)))
        moved = downloaded > last_downloaded
        if moved:
            last_update_at = now
            last_downloaded = downloaded
        if percent > last_percent:
            eta = download_eta(started_at, downloaded, total_size)
            eta_text = f", ETA {eta}" if eta else ""
            print(f"Download progress: {percent}%{eta_text}", flush=True)
            last_percent = percent
            last_heartbeat_at = now
        elif now - last_heartbeat_at >= 30:
            note = "still working" if now - last_update_at < 120 else "waiting for network or Hugging Face"
            print(f"Download progress: {percent}%, {note}", flush=True)
            last_heartbeat_at = now


def download_eta(started_at: float, downloaded: int, total_size: int) -> str:
    elapsed = max(0.0, time.monotonic() - started_at)
    if elapsed <= 0 or downloaded <= 0 or downloaded >= total_size:
        return ""
    bytes_per_second = downloaded / elapsed
    if bytes_per_second <= 0:
        return ""
    remaining = max(0.0, (total_size - downloaded) / bytes_per_second)
    return format_duration(remaining)


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


def copy_model_file(source: Path, destination: Path, total_size: int) -> None:
    print(f"Installing model: {destination}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_destination = destination.with_name(destination.name + ".partial")
    copied = 0
    last_percent = -1
    last_heartbeat_at = time.monotonic()
    with source.open("rb") as src, temp_destination.open("wb") as dst:
        while True:
            chunk = src.read(16 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            copied += len(chunk)
            if total_size > 0:
                percent = max(0, min(99, int((copied / total_size) * 100)))
                now = time.monotonic()
                if percent > last_percent or now - last_heartbeat_at >= 30:
                    print(f"Install progress: {percent}%", flush=True)
                    last_percent = percent
                    last_heartbeat_at = now
    shutil.copystat(source, temp_destination)
    if destination.exists():
        destination.unlink()
    temp_destination.replace(destination)
    print("Install progress: 100%", flush=True)


def estimate_downloaded_bytes(cache_root: Path, baseline: dict[Path, int]) -> int:
    best = 0
    newest_incomplete: tuple[float, int] | None = None
    if not cache_root.exists():
        return best
    for path in cache_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            current = path.stat().st_size
            mtime = path.stat().st_mtime
        except OSError:
            continue
        previous = baseline.get(path, 0)
        growth = max(0, current - previous)
        if path.name.endswith(".incomplete"):
            downloaded = max(growth, current)
            if newest_incomplete is None or mtime > newest_incomplete[0]:
                newest_incomplete = (mtime, downloaded)
            continue
        best = max(best, growth)
    if newest_incomplete is not None:
        return newest_incomplete[1]
    return best


def ensure_outpaint_models(comfy_dir: Path, include_distilled_lora: bool = False, outpaint_lora: str = DEFAULT_OUTPAINT_LORA) -> None:
    selected_name = Path(str(outpaint_lora).replace("\\", "/")).name
    selected = next((model for model in OUTPAINT_LORA_FILES if Path(model.destination).name == selected_name), OUTPAINT_LORA_FILES[0])
    models = [*LTX_VIDEO_MODELS, selected]
    if include_distilled_lora:
        models.extend(OUTPAINT_DISTILLED_LORA_MODELS)
    ensure_hf_models(comfy_dir, models)


def ensure_ltx25_outpaint_models(comfy_dir: Path) -> None:
    # The in/outpainting IC-LoRA remains the official 2.3 v0.9 adapter used by
    # Lightricks' 2.5 workflow; do not download a redundant or unrelated LoRA.
    ensure_hf_models(comfy_dir, [*LTX25_OUTPAINT_MODELS, OUTPAINT_LORA_FILES[0]])


def ensure_wan_vace_outpaint_models(comfy_dir: Path) -> None:
    ensure_hf_models(comfy_dir, WAN_VACE_OUTPAINT_MODELS)


def ensure_h3_outpaint_models(comfy_dir: Path, license_confirmed: bool, pdd: bool = False) -> None:
    if not license_confirmed:
        raise RuntimeError(H3_LICENSE_REQUIRED)
    ensure_hf_models(comfy_dir, [*H3_OUTPAINT_MODELS, *([H3_PDD_FILE] if pdd else [])])


def ensure_h3_color_models(comfy_dir: Path, method: str, license_confirmed: bool) -> None:
    if not license_confirmed:
        raise RuntimeError(H3_LICENSE_REQUIRED)
    model = H3_COLOR_MODELS[method]
    subpath = f"diffusion_models/{model}"
    ensure_hf_models(comfy_dir, [HfModel("Comfy-Org/MiniMax-H3", subpath, f"models/{subpath}"), *H3_COMMON_MODELS])


def ensure_ltx25_upscale_models(comfy_dir: Path) -> None:
    ensure_hf_models(comfy_dir, LTX25_PIXEL_UPSCALE_MODELS)


def ensure_ltx25_cq_enhancer_models(comfy_dir: Path, dev_base: bool = False) -> None:
    models = [*LTX25_CORE_MODELS, LTX25_CQ_ENHANCER_LORA_MODEL]
    if dev_base:
        # The dev transformer replaces the distilled one, which is then not needed.
        models = [*LTX25_CORE_MODELS[1:], *LTX25_DEV_BASE_MODELS, LTX25_CQ_ENHANCER_LORA_MODEL]
    ensure_hf_models(comfy_dir, models)


def ensure_cleanup_models(comfy_dir: Path) -> None:
    ensure_hf_models(comfy_dir, CLEANUP_MODELS)


def ensure_ltx_colorize_models(comfy_dir: Path) -> None:
    # The shot describer (on by default) runs Qwen3-VL from Qwen-Image-2.1's text encoder.
    ensure_hf_models(comfy_dir, [*LTX_COLORIZE_MODELS, QWEN_IMAGE_21_SHARED_MODELS[0]])


def ensure_qwen_image_edit_models(comfy_dir: Path) -> None:
    ensure_hf_models(comfy_dir, QWEN_IMAGE_EDIT_MODELS)


def ensure_qwen_image_21_models(comfy_dir: Path, turbo: bool = True) -> None:
    ensure_hf_models(comfy_dir, [QWEN_IMAGE_21_TURBO_MODEL if turbo else QWEN_IMAGE_21_BASE_MODEL, *QWEN_IMAGE_21_SHARED_MODELS])


def ensure_audio_models(comfy_dir: Path, music: bool = True, sfx: bool = True) -> None:
    """Fetch the soundtrack models on first use. Soft mode: failures (e.g. the gated Stable
    Audio repo) log guidance and continue rather than aborting the Create Audio Track phase."""
    models: list[HfModel] = []
    if music:
        models += MUSIC_MODELS
    if sfx:
        models += SFX_MODELS
    if models:
        ensure_hf_models(comfy_dir, models, required=False)

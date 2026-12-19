from __future__ import annotations

from dataclasses import dataclass

from .config import OUTPAINT_PROMPT, REFERENCE_PROMPT, REFERENCE_PROMPT_SUFFIX

SHOT_STAGE_KEYS = {"shots"}
COLORIZE_STAGE_KEYS = {"references", "colour"}

CLEANUP_PROMPT = (
    "A modern, high-resolution video shot in vivid color, sharp detail, clean tonality, "
    "and contemporary cinematography."
)
CLEANUP_NEGATIVE_PROMPT = "monochrome"

LTX25_UPSCALE_PROMPT = (
    "A modern high-resolution live-action video, professionally photographed with a contemporary "
    "cinema camera and a sharp modern lens. Re-render the scene with crisp natural facial features, "
    "realistic skin texture, finely resolved hair and fabric, clean optical detail, rich micro-contrast, "
    "controlled highlights, natural depth, and stable coherent motion. Preserve the original people, "
    "action, composition, timing, clothing, objects, location, lighting intent, and camera movement."
)
LTX25_UPSCALE_NEGATIVE_PROMPT = (
    "soft focus, blurry, smeared detail, waxy faces, plastic skin, painterly, illustration, cartoon, "
    "video game, CGI, oversharpened, halos, ringing, warped faces, changed identity, changed clothing, "
    "changed objects, altered composition, duplicate limbs, temporal inconsistency, flicker, invented "
    "text, compression artifacts, film damage, dust, scratches"
)

OPENAI_COLOUR_PROMPT = (
    "Enhance and colourise the first image while preserving its exact composition, camera framing, "
    "geometry, identities, faces, hands, poses, objects, fine texture, film grain and luminance. "
    "Use its existing colour as evidence rather than removing it. Make the colour vivid, natural, "
    "period-appropriate and consistent with the supplied shot references. Do not add, remove, move, "
    "redesign or sharpen objects. Output one edited version of the first image only."
)


@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    description: str
    folders: tuple[str, ...]
    fields: tuple[tuple[str, str, str, str], ...]
    required: tuple[str, ...]


STAGES = (
    Stage(
        "cleanup",
        "Clean Up",
        "Reconstruct masked scratches with ProPainter, correct vignettes, then optionally restore archive footage with Dearchive at a selectable model-safe resolution.",
        ("intermediate/cleaned",),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("ai_descratch", "AI DeScratch (ProPainter)", "checkbox", "false"),
            ("scratch_sensitivity", "Scratch detection sensitivity", "range:0|1|0.05", "0.65"),
            ("scratch_mask_dilate", "Scratch mask expansion", "range:0|12|1", "3"),
            ("ai_descratch_height", "AI DeScratch resolution", "select:540|720|1080|source", "720"),
            ("ai_chunk_frames", "AI DeScratch chunk frames", "select:25|33|41|49", "41"),
            ("save_scratch_mask", "Save scratch-mask preview", "checkbox", "true"),
            ("devignette", "DeVignette", "checkbox", "false"),
            ("dearchive", "Dearchive (LTX 2.3 LoRA)", "checkbox", "true"),
            ("dearchive_height", "Dearchive resolution", "select:540|720|1080|source", "720"),
            ("repair_device", "DeVignette processor", "select:auto|cuda|cpu", "auto"),
            ("chunk_seconds", "Dearchive chunk length", "range:2|20|0.01", "4.04"),
            ("overlap_frames", "Overlap frames", "number", "8"),
            ("source_fidelity", "Source Fidelity", "range:0|1|0.05", "1.0"),
            ("prompt", "Prompt", "text", CLEANUP_PROMPT),
            ("negative_prompt", "Negative prompt", "text", CLEANUP_NEGATIVE_PROMPT),
            ("lora_strength", "Dearchive LoRA strength", "number", "1.0"),
            ("seed", "Seed", "number", "42"),
        ),
        (),
    ),
    Stage(
        "stabilize",
        "Stabilization",
        "Remove gate weave, frame jitter, and unwanted rotation before framing and colour work. It can reset camera analysis at real cuts or track one continuous camera move.",
        ("intermediate/stabilized",),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("smoothing", "Smoothing radius (frames)", "range:1|60|1", "12"),
            ("max_shift", "Maximum translation (px; 0 = unlimited)", "range:0|200|1", "48"),
            ("max_angle", "Maximum rotation (degrees; 0 = unlimited)", "range:0|10|0.1", "3.0"),
            ("zoom", "Fixed safety zoom (%)", "range:0|10|0.1", "3.0"),
            ("scene_aware", "Reset stabilization at detected cuts", "checkbox", "true"),
            ("shot_threshold", "Shot detection threshold", "range:0.01|0.5|0.005", "0.075"),
            ("min_shot_seconds", "Minimum shot length (seconds)", "number", "1.0"),
        ),
        (),
    ),
    Stage(
        "outpaint",
        "Outpainting",
        "Prepare the source clip chosen on the Global tab for outpainting.",
        ("input", "intermediate/outpaint_prepared", "intermediate/outpainted"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("target_aspect", "Target aspect ratio", "select:16:9|9:16|4:3|3:4|1:1|21:9|2.39:1|2.35:1|1.85:1|3:2|2:3|5:4|4:5", "16:9"),
            ("target_height", "Output height", "select:source|480|544|576|720|768|1080|custom", "source"),
            ("outpaint_model", "Outpaint model", "select:oumoumad|official|ltx25|wanvace|h3", "oumoumad"),
            ("h3_license_confirmed", "I am licensed to use MiniMax H3", "checkbox", "false"),
            ("h3_pdd", "H3 PDD 8-step (distilled)", "checkbox", "false"),
            ("generation_fps", "LTX 2.5 generation FPS", "select:24-fast|24|source", "24-fast"),
            ("offset_x", "Horizontal offset (px)", "number", "0"),
            ("offset_y", "Vertical offset (px)", "number", "0"),
            ("chunk_seconds", "Chunk seconds", "number", "20"),
            ("overlap_frames", "Overlap frames", "range:0|48|1", "8"),
            ("generation_mask_overlap", "Generation mask overlap", "range:0|96|8", "8"),
            ("mask_blend_dilation", "Mask seam blend", "range:0|15|1", "2"),
            ("frame_patch_retries", "Frame patch retries", "range:0|3|1", "0"),
            ("reference_half_res", "Half-res reference (faster)", "checkbox", "false"),
            ("frozen_reference", "Frozen reference (experimental, faster)", "checkbox", "false"),
            ("seed_qwen_guides", "Seed with Qwen guide frames", "checkbox", "false"),
            ("outpaint_all_black_regions", "Outpaint all black regions", "checkbox", "false"),
            ("black_mask_threshold", "Black mask threshold", "range:0|32|1", "12"),
            ("prompt", "Prompt", "text", OUTPAINT_PROMPT),
            ("negative_prompt", "Negative prompt", "text", "cartoon, game, 3d render, still image, static, warped geometry, flicker, smeared details, extra fingers, broken fingers, deformed hands"),
            ("edge_left", "Left (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_right", "Right (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_top", "Top (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_bottom", "Bottom (− trim / + extend)", "range:-960|960|1", "0"),
        ),
        (),
    ),
    Stage(
        "shots",
        "Shot Detection",
        "Detect cuts and divide the video into sections for independent colorization and per-shot upscaling controls.",
        ("intermediate/outpainted", "intermediate/outpainted_references", "manifests/references"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("outpainted_video", "Outpainted video", "file", ""),
            ("sample_seconds", "Sample seconds", "number", "0"),
            ("shot_threshold", "Shot threshold", "number", "0.075"),
            ("min_shot_seconds", "Minimum shot seconds", "number", "1.0"),
            ("limit", "Limit rows", "number", ""),
        ),
        ("outpainted_video",),
    ),
    Stage(
        "references",
        "Reference Generation",
        "Colorize extracted stills through a Qwen Image Edit ComfyUI workflow.",
        ("intermediate/outpainted_references", "intermediate/outpainted_references_color", "manifests/references"),
        (
            ("compute", "Qwen compute", "select:local|runpod", "local"),
            ("method", "Method", "select:qwen|qwen21|openai", "qwen"),
            ("manifest", "Manifest", "file", ""),
            ("prompt", "Prompt", "text", REFERENCE_PROMPT),
            ("prompt_suffix", "Prompt suffix", "text", REFERENCE_PROMPT_SUFFIX),
            ("limit", "Limit rows", "number", ""),
        ),
        ("manifest",),
    ),
    Stage(
        "colour",
        "Colorization",
        "Run reference-guided video colorization over the outpainted video.",
        ("intermediate/outpainted_references_color", "intermediate/outpainted_colorized", "manifests/references"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("manifest", "Manifest", "file", ""),
            ("method", "Method", "select:deepexemplar|colormnet|cmnet2|ltx|h3-fp8|h3-int8|openai|both", "deepexemplar"),
            ("processing_height", "Processing scale", "select:source|2160|1440|1080|720|540", "source"),
            ("h3_license_confirmed", "I am licensed to use MiniMax H3", "checkbox", "false"),
            ("openai_image_model", "OpenAI image model", "select:gpt-image-2|gpt-image-1.5|gpt-image-1|gpt-image-1-mini", "gpt-image-2"),
            ("openai_previous_frames", "Preceding generated frames", "range:0|12|1", "3"),
            ("openai_image_size", "OpenAI output size", "select:auto|1024x1024|1536x1024|1024x1536", "auto"),
            ("openai_image_quality", "OpenAI quality", "select:auto|low|medium|high", "auto"),
            ("openai_prompt", "OpenAI frame prompt", "text", OPENAI_COLOUR_PROMPT),
            ("frame_propagate", "Frame propagation", "select:true|false", "true"),
            ("use_half_resolution", "Half-resolution processing", "checkbox", "true"),
            ("use_torch_compile", "Torch compile", "select:false|true", "false"),
            ("use_sage_attention", "SageAttention", "select:false|true", "false"),
            ("colormnet_memory_mode", "ColorMNet memory", "select:balanced|low_memory|high_quality", "balanced"),
            ("colormnet_feature_encoder", "ColorMNet encoder", "select:resnet50|vgg19|dinov2_vits|dinov2_vitb|dinov2_vitl|clip_vitb", "resnet50"),
            ("colormnet_text_guidance", "ColorMNet text guidance", "text", ""),
            ("ltx_describe", "Describe shots with Qwen3-VL", "checkbox", "true"),
            ("ltx_chunk_seconds", "LTX max chunk length (s)", "range:2|20|0.5", "15"),
            ("ltx_lora_strength", "LTX Colorizer strength", "range:0.5|1|0.05", "1"),
            ("ltx_reference_strength", "Reference guide strength", "range:0|1|0.05", "1"),
        ),
        ("manifest",),
    ),
    Stage(
        "recomp",
        "Recomposition",
        "Composite outpainted video, original centre footage, and optional colorized video.",
        ("input", "intermediate/outpainted", "intermediate/outpainted_colorized", "output/reassembled"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("outpainted_video", "Outpainted video", "file", ""),
            ("source", "Original source", "file", ""),
            ("colorization_method", "Colorization layer", "select:deepexemplar|colormnet|cmnet2|ltx|h3-fp8|h3-int8|openai", "deepexemplar"),
            ("colorized_video", "Colorized video", "file", ""),
            ("feather_pixels", "Feather pixels", "range:0|240|1", "80"),
            ("native_source_resolution", "Recomposite at source resolution", "checkbox", "false"),
            ("saturation", "Saturation", "range:0|200|1", "82"),
            ("temperature", "Temperature", "range:2500|9500|1", "6500"),
            ("color_opacity", "Color opacity", "range:0|100|1", "100"),
            ("color_luminance", "Luminance from colour layer (%)", "range:0|100|1", "0"),
            ("reference_luminance_match", "Match luminance to colour references", "checkbox", "false"),
            ("reference_luminance_strength", "Reference luminance strength (%)", "range:0|100|1", "70"),
            ("encoder", "Encoder", "select:h264|prores", "h264"),
        ),
        ("source",),
    ),
    Stage(
        "audio",
        "Create Audio Track",
        "Generate a musical score and/or synchronized sound effects for a silent film and mux them onto the latest render.",
        ("output/reassembled", "intermediate/audio", "output/with_soundtrack"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("input_video", "Input video", "file", ""),
            ("create_music", "Create Music", "checkbox", "true"),
            ("create_sfx", "Create Sound Effects", "checkbox", "true"),
            ("music_prompt", "Music style hint", "text", ""),
            ("music_negative_prompt", "Music negative", "text", "low quality, distorted, noisy, clipping"),
            ("music_cue_seconds", "Music cue seconds", "number", "30"),
            ("music_checkpoint", "Stable Audio checkpoint", "text", "stable_audio_open_1.0.safetensors"),
            ("sfx_prompt", "Sound effects hint", "text", ""),
            ("sfx_negative_prompt", "Sound effects negative", "text", "music, song, singing, speech, voice"),
            ("sfx_chunk_seconds", "SFX chunk seconds", "number", "8"),
            ("sfx_short_side", "MMAudio analysis short side", "number", "384"),
            ("music_gain_db", "Music level (dB)", "number", "-9"),
            ("sfx_gain_db", "Sound effects level (dB)", "number", "0"),
            ("seed", "Seed", "number", "42"),
            ("caption_node", "Qwen-VL caption node (advanced)", "text", ""),
            ("ollama_vision_model", "Ollama caption model (auto/off/name)", "text", "auto"),
        ),
        (),
    ),
    Stage(
        "upscale",
        "Upscaling",
        "Optionally upscale the composited render or selected source section.",
        ("output/reassembled", "output/upscaled"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("input_video", "Input video", "file", ""),
            ("auto_target_size", "Auto target size", "checkbox", "false"),
            ("target_width", "Target width", "number", "3840"),
            ("target_height", "Target height", "number", "2160"),
            ("output", "Upscaled output", "save", ""),
            ("method", "Upscale method", "select:flashvsr|flashvsrplus|seedvr2|ltx25|ltx25cq", "flashvsr"),
            ("flashvsrplus_mode", "FlashVSR+ model", "select:base|turbo", "base"),
            ("flashvsrplus_color_fix", "Keep source colours (wavelet colour fix)", "checkbox", "true"),
            ("flashvsrplus_temporal_compression", "Frames per latent (2 or 1 for fast motion, slower)", "select:4|2|1", "4"),
            ("flashvsrplus_chunk_seconds", "Longest chunk seconds", "number", "30"),
            ("flashvsrplus_snap_to_cuts", "Join chunks on shot cuts", "checkbox", "true"),
            ("flashvsrplus_blend_seconds", "Mid-shot crossfade seconds", "number", "1"),
            ("flashvsrplus_decode_every", "Latents per decode segment", "select:4|8|12|16|24|28", "8"),
            ("flashvsrplus_cache_offload", "Attention cache offload", "select:auto|never|always", "auto"),
            ("flashvsrplus_fast_encode", "Faster chunk encoding", "checkbox", "false"),
            ("flashvsrplus_seed", "FlashVSR+ seed", "number", "1"),
            ("flashvsr_model", "FlashVSR model", "select:FlashVSR|FlashVSR-v1.1", "FlashVSR-v1.1"),
            ("flashvsr_mode", "FlashVSR mode", "select:tiny|tiny-long|full", "tiny"),
            ("flashvsr_scale", "FlashVSR scale", "select:2|3|4", "2"),
            ("flashvsr_pre_downscale", "Pre-downscale input", "checkbox", "false"),
            ("flashvsr_tiled_dit", "Tiled diffusion (tiled_dit)", "checkbox", "true"),
            ("flashvsr_tile_size", "Tile size (px)", "number", "256"),
            ("flashvsr_tile_overlap", "Tile overlap (px)", "number", "24"),
            ("flashvsr_vae_tile_multiplier", "VAE tile multiplier", "number", "1"),
            ("flashvsr_local_range", "Temporal window (local_range)", "select:9|11", "11"),
            ("flashvsr_sparse_ratio", "Attention density (sparse_ratio)", "number", "2.0"),
            ("flashvsr_kv_ratio", "Attention memory (kv_ratio)", "number", "3.0"),
            ("flashvsr_color_fix", "Wavelet color fix (color_fix)", "checkbox", "true"),
            ("flashvsr_tiled_vae", "Tiled decode (tiled_vae)", "checkbox", "true"),
            ("flashvsr_unload_dit", "Unload before decode (unload_dit)", "checkbox", "false"),
            ("flashvsr_seed", "FlashVSR seed", "number", "0"),
            ("seedvr2_model", "SeedVR2 model", "select:seedvr2_ema_3b_fp8_e4m3fn.safetensors|seedvr2_ema_3b-Q4_K_M.gguf|seedvr2_ema_3b_fp16.safetensors|seedvr2_ema_7b-Q4_K_M.gguf|seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors|seedvr2_ema_7b_fp16.safetensors|seedvr2_ema_7b_sharp-Q4_K_M.gguf|seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors|seedvr2_ema_7b_sharp_fp16.safetensors", "seedvr2_ema_3b_fp8_e4m3fn.safetensors"),
            ("seedvr2_batch_size", "SeedVR2 batch size", "select:1|5|9|13|17|21", "5"),
            ("seedvr2_color_correction", "SeedVR2 color correction", "select:wavelet|adain|none", "wavelet"),
            ("seedvr2_input_noise_scale", "Input noise", "range:0|1|0.01", "0"),
            ("seedvr2_latent_noise_scale", "Latent noise", "range:0|1|0.01", "0"),
            ("seedvr2_tiled_vae", "Tiled VAE", "checkbox", "true"),
            ("seedvr2_vae_tile_size", "VAE tile size (px)", "number", "512"),
            ("seedvr2_vae_tile_overlap", "VAE tile overlap (px)", "number", "64"),
            ("seedvr2_preserve_vram", "Preserve VRAM", "checkbox", "true"),
            ("seedvr2_cache_model", "Cache model between chunks", "checkbox", "false"),
            ("seedvr2_blocks_to_swap", "Transformer blocks to swap", "range:0|36|1", "16"),
            ("seedvr2_offload_io_components", "Offload I/O components", "checkbox", "false"),
            ("seedvr2_seed", "SeedVR2 seed", "number", "100"),
            ("ltx25_source_fidelity", "LTX 2.5 source fidelity", "range:0|100|1", "85"),
            ("ltx25_lora_strength", "LTX 2.5 LoRA strength", "number", "1.0"),
            ("ltx25_guidance_scale", "LTX 2.5 creativity guidance", "range:1|5|0.25", "1.0"),
            ("ltx25_seed", "LTX 2.5 seed", "number", "42"),
            ("ltx25_prompt", "LTX 2.5 upscale prompt", "text", LTX25_UPSCALE_PROMPT),
            ("ltx25_negative_prompt", "LTX 2.5 negative prompt", "text", LTX25_UPSCALE_NEGATIVE_PROMPT),
            ("cq_finish", "Then upscale with", "select:flashvsr|flashvsrplus|seedvr2|ltx25|lanczos|none", "flashvsr"),
            ("cq_base", "CQ base model", "select:distilled|dev", "distilled"),
            ("cq_sampling", "CQ sampling", "select:ancestral|karras", "ancestral"),
            ("cq_short_edge", "CQ working short edge (px)", "number", "720"),
            ("cq_frame_rate", "CQ frame-rate handling", "select:resample|retime", "resample"),
            ("cq_colour", "CQ colour", "select:model|source", "model"),
            ("cq_fade_follow", "CQ follows fades", "checkbox", "false"),
            ("cq_guide_strength", "CQ source fidelity", "range:0|100|1", "100"),
            ("cq_lora_strength", "CQ LoRA strength", "number", "1.0"),
            ("cq_chunk_seconds", "CQ max chunk seconds", "number", "15"),
            ("cq_continuity", "CQ chunk continuity", "range:0|100|1", "100"),
            ("cq_seed", "CQ seed", "number", "42"),
            ("cq_prompt", "CQ prompt (optional)", "text", ""),
            ("blend_strength", "Default AI upscale strength", "range:0|100|1", "100"),
            ("chunk_seconds", "Chunk seconds", "number", "6"),
            ("overlap_frames", "Overlap frames", "number", "8"),
            ("preview_seconds", "Preview seconds", "number", "6"),
        ),
        (),
    ),
    Stage(
        "output",
        "Output",
        "Preview the best available render once processing has finished.",
        ("output/reassembled", "output/upscaled"),
        (("output", "Selected output", "file", ""),),
        (),
    ),
)


def output_stage() -> Stage:
    return next(stage for stage in STAGES if stage.key == "output")

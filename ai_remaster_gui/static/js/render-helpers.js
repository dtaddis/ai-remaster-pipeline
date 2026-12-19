const SOURCE_INFO_LABELS = {
  resolution: 'Resolution',
  aspect: 'Aspect',
  duration: 'Duration',
  frame_rate: 'Frame rate',
  frames: 'Frames',
  video_codec: 'Video codec',
  pixel_format: 'Pixel format',
  colour: 'Color',
  audio: 'Audio',
  container: 'Container',
  overall_bitrate: 'Overall bitrate',
  video_bitrate: 'Video bitrate',
  size: 'File size',
  codec_note: 'Note',
};

const SOURCE_INFO_KEYS = [
  'resolution',
  'aspect',
  'duration',
  'frame_rate',
  'frames',
  'video_codec',
  'pixel_format',
  'colour',
  'audio',
  'container',
  'overall_bitrate',
  'video_bitrate',
  'size',
  'codec_note',
];

function sourceInfoHtml(info) {
  const items = SOURCE_INFO_KEYS
    .filter(key => info[key])
    .map(key => `
      <div>
        <span>${SOURCE_INFO_LABELS[key] || key}</span>
        <strong>${esc(info[key])}</strong>
      </div>
    `)
    .join('');

  return items ? `<div class="source-info">${items}</div>` : '';
}

// Help text shown under stage fields. Keys are "<stage>.<field>" with a bare
// "<field>" fallback for keys that are unique across stages.
const FIELD_DESCRIPTIONS = {
  'cleanup.ai_descratch':
    'Detect only scratch-shaped damage, reconstruct those masked pixels across neighbouring frames with ProPainter, and composite them back over the untouched source. Runs after DeVignette and before Dearchive. ProPainter is licensed for non-commercial use only.',
  'cleanup.scratch_sensitivity':
    'How readily vertical, temporally persistent damage enters the AI repair mask. Higher values catch fainter scratches but can mistake narrow scene detail for damage. The mask preview makes this trade-off visible.',
  'cleanup.scratch_mask_dilate':
    'Expand each detected scratch by this many working-resolution pixels so ProPainter also replaces its damaged edges. Larger values remove wider streaks but reconstruct more source detail.',
  'cleanup.ai_descratch_height':
    'Working height used by ProPainter; the result is composited back at the exact source resolution. 720 is the safe default for a 24 GB GPU. Source and 1080 use substantially more VRAM.',
  'cleanup.ai_chunk_frames':
    'Frames processed together by ProPainter. Longer windows provide more temporal evidence but use more VRAM. 41 is a conservative default for 720p on a 24 GB GPU.',
  'cleanup.save_scratch_mask':
    'Save a companion black-and-white mask video beside the Clean Up output. White shows the detected base mask; Scratch mask expansion adds the chosen safety margin around those marks during repair.',
  'cleanup.devignette':
    'Estimate stationary dark falloff or a pale additive edge veil from samples across the clip, then apply a bounded edge correction. Black presentation bars are excluded and preserved. Runs locally before Dearchive and keeps colour intact.',
  'cleanup.repair_device':
    'Auto uses CUDA through ARP\'s PyTorch installation when an NVIDIA GPU is available, otherwise it falls back to CPU. Dearchive continues to use ComfyUI separately.',
  'cleanup.dearchive':
    'Run the LTX 2.3 Dearchive LoRA after the selected DeVignette and AI DeScratch repairs.',
  'cleanup.dearchive_height':
    'Resolution sent to Dearchive and kept in the finished file. 720p is the 24 GB GPU default and becomes the nearest LTX-safe size (for example 928x704 for a 4096x3112 source). Source can be impractical for 4K footage. Frame timing and source audio are preserved.',
  'cleanup.chunk_seconds':
    'Requested duration, from 2 to 20 seconds. At the source frame rate it is rounded to the nearest frame count where frames % 8 = 1 (8n + 1). For example, 4.04 seconds becomes 97 frames at 24 fps. Longer chunks reduce seams but use more VRAM.',
  'cleanup.overlap_frames':
    'Frames shared by neighbouring LTX chunks. They are trimmed during stitching so the final frame count stays identical to the source.',
  'cleanup.source_fidelity':
    'How strongly the complete input video controls LTX. 1.0 is the safe default and preserves the source most exactly, but can also preserve scratches. Lower values give Dearchive more freedom to repaint damage; very low values can change faces, hands, fine motion, or period detail.',
  'cleanup.lora_strength':
    'How strongly Dearchive rewrites the archive footage. 1.0 is the model author\'s workflow default.',
  'stabilize.smoothing':
    'Radius of the low-pass camera path in frames. 12 removes short gate-weave impulses while retaining deliberate pans; higher values produce a calmer camera path but can over-smooth intentional movement.',
  'stabilize.max_shift':
    'Caps horizontal and vertical correction at this many source pixels. Use 0 for no cap. The default prevents a bad match from making a very large jump.',
  'stabilize.max_angle':
    'Caps rotational correction in degrees. Use 0 for no cap. Three degrees covers strong gate weave in archival scans without allowing extreme rotations.',
  'stabilize.zoom':
    'Fixed safety crop used to hide transformed edges. Larger values reduce edge exposure but discard more of the frame. ARP deliberately avoids automatic zoom so the framing cannot pulse or unexpectedly crop far beyond this value.',
  'stabilize.scene_aware':
    'Restart tracking at detected cuts. Turn this off for one continuous pan or tracking shot; otherwise a false cut can reset the transform and create a visible jump.',
  'stabilize.shot_threshold':
    'Uses the same visual shot detector as Reference Generation. Lower values detect subtler cuts and dissolves; values that are too low can split energetic camera movement into false shots.',
  'stabilize.min_shot_seconds':
    'Prevents closely spaced detections from creating tiny stabilization spans. Tracking and camera smoothing restart at every accepted boundary.',
  'outpaint.offset_x':
    'Shift the source horizontally for the whole video before outpainting. Positive values move it right; negative values move it left. Chunks inherit this unless overridden.',
  'outpaint.outpaint_model':
    'Oumoumad is the default and recommended: on long, full-resolution chunks the official LoRA (with either 2.3 or 2.5) tends to paint static, repeating patterns at the edges. The three LTX choices use the same full-resolution ARP outpainting pass. Official uses Lightricks\' explicit in/outpainting mask; Oumoumad uses its earlier pure-black guide. The LTX 2.5 option uses the newer Q4_K_M transformer, Gemma 4 text encoder, and 2.5 VAE with Lightricks\' official in/outpainting LoRA. Wan 2.1 VACE and MiniMax H3 are experimental: neither produced usable outpaints on real archive footage in testing. Wan 2.1 VACE is a different model family (14B Q4_K_M with the lightx2v few-step LoRA, about 19 GB downloaded on first use). Wan compresses video far less than LTX, so its chunks are capped at 161 frames (6.7s at 24 fps; shorter above 720p to stay within 24 GB of VRAM) and overlap by at least 13 frames, each chunk continuing from the previous chunk\'s finished frames. Switching back to an LTX model restores the full Chunk seconds. Describe the scene in its prompt; the negative prompt has no effect at its CFG-free setting. MiniMax H3 uses its Fun ControlNet inpainting on the same masks, one pass per chunk, as long as fits in 24 GB (about 3.75 s at 1536x640), on a canvas of at most 1344x768 pixels; its open weights need a licence in the EU, UK, South Korea and USA (about 38 GB downloaded once licensed, plus 1.4 GB for the optional PDD 8-step distillation).',
  'outpaint.generation_fps':
    'LTX 2.5 is tuned around 24 fps. 24 fps fast keeps only original frames and retimes them, 24 fps motion-interpolates without changing duration, and Source keeps the original cadence.',
  'outpaint.offset_y':
    'Shift the source vertically for the whole video before outpainting. Positive values move it down; negative values move it up. Chunks inherit this unless overridden.',
  'colour.processing_height':
    'Downscale frames before colourisation. Source keeps the original resolution; 1080p is a practical first stop for 4K material.',
  'colour.openai_image_model':
    'The OpenAI image model used for every frame. The API key is shared with Reference Generation and is configured in Settings.',
  'colour.openai_previous_frames':
    'How many immediately preceding generated frames to send for temporal continuity. History resets at each shot boundary. Three is a practical starting point; more inputs increase API cost.',
  'colour.openai_image_size':
    'Requested OpenAI edit size. Auto lets the image model choose; every result is normalized back to the processing resolution before video assembly.',
  'colour.openai_image_quality':
    'OpenAI image quality for every frame request. Higher quality costs more and takes longer.',
  'colour.openai_prompt':
    'Instructions applied to every current frame. ARP separately labels preceding generated frames and all approved shot references so they influence colour continuity without replacing current-frame geometry.',
  'colour.use_half_resolution':
    'DeepExemplar node option. Keep this separate from Processing scale: Processing scale changes the input video size, while this asks the node to work internally at half resolution.',
  'recomp.temperature':
    'Color temperature in Kelvin. 6500K is neutral; lower values warm the colour layer, higher values cool it.',
  'recomp.saturation':
    'Color layer saturation as a percentage before chroma is blended onto the luminance of the base composite.',
  'recomp.color_opacity':
    'How strongly the colorized chroma layer contributes, as a percentage.',
  'colour.ltx_describe':
    'Qwen3-VL describes each shot\'s grey frame and the colours in its reference; both go into the LTX prompt, which the Colorization LoRA was trained to read. Off uses a generic prompt and relies on the reference guide frame alone.',
  'colour.ltx_chunk_seconds':
    'Longest single LTX pass. A shot up to this long is coloured in one go, which keeps its colour consistent; longer shots are split into overlapping chunks joined by crossfades. The Colorization LoRA was trained on 5-second clips, and longer chunks take more time and memory per pass.',
  'colour.ltx_lora_strength':
    'Colorization LoRA strength. Lightricks suggest 0.8-0.9 if colour bleeds or oversaturates.',
  'colour.ltx_reference_strength':
    'How firmly each colour reference is imposed at its own frame. Any reference frame can have its own strength on its shot\'s card below. Neighbouring chunks of a long shot are then guided by each other\'s overlap frames.',
  'recomp.color_luminance':
    'How much of the colour layer\'s brightness to use. 0% keeps the film\'s own luminance exactly, so a colour can never be darker or lighter than the grey it replaces: near-white shorts coloured red come out pale pink. Raise it for a colouriser that redraws brightness (LTX Colorizer). Only broad brightness comes across; the source keeps its line work and grain.',
  'recomp.reference_luminance_match':
    'Derive one stable tonal curve for each shot by comparing its original black-and-white reference with its approved colour reference. This brings the moving result closer to the reference lighting without frame-by-frame exposure flicker.',
  'recomp.reference_luminance_strength':
    'Blend between the original film luminance and the colour-reference luminance. 70% retains most source shadow detail while giving the references a clear influence; 100% applies the complete bounded curve.',
  'recomp.feather_pixels':
    'Only used when an outpainted video is present. It softens the original source edge over the generated sides.',
  'recomp.native_source_resolution':
    'Off: the composite comes out at the outpainting resolution, which is the usual way to keep working. On: the outpainted canvas is scaled up (or down) around the original source instead, so the source overlays it pixel for pixel at its native resolution, with any trim or extend taken into account. Only the generated sides are resampled; the source loses nothing but the re-encode. The feather width scales with the canvas.',
  'upscale.method':
    'FlashVSR is the fast refiner. SeedVR2 is a higher-quality one-step video restoration model with heavier VRAM requirements. LTX 2.5 uses a creative 2x Pixel Spatial Upscaler IC-LoRA. The CQ Enhancer is a strongly generative restoration pass at 720p, followed by one of the other upscalers; it can redraw faces. Preview identity-critical archival shots before a full run.',
  'upscale.flashvsrplus_mode':
    'FlashVSR+ runs outside ComfyUI in its own environment (tools/flashvsr_plus), untiled at the full target size. ' +
    'Base is the quality model; Turbo swaps some attention layers for faster local attention.',
  'upscale.flashvsrplus_chunk_seconds':
    'Whole shots are grouped into chunks of up to this length, each saved as soon as it is finished. Stopping the stage, ' +
    'or a crash, loses only the chunk in progress: running the stage again carries on from the next unfinished chunk. ' +
    'Longer chunks mean fewer splits inside long shots but more work lost to a stop.',
  'upscale.flashvsrplus_snap_to_cuts':
    'Detect shot cuts once (cached) and join chunks only on cuts, so no shot loses its temporal context at a join. ' +
    'A shot longer than a chunk is split into equal parts, crossfaded where they meet. Off: the film is split evenly, with crossfades.',
  'upscale.flashvsrplus_blend_seconds':
    'Where a long shot is split, both chunks render these frames (the later one after Overlap frames of warm-up) and ' +
    'they are crossfaded, so the hand-over between the two renderings is gradual instead of a jump.',
  'upscale.flashvsrplus_decode_every':
    'Latents (4 frames each) decoded and saved per step. Larger is slightly faster but holds more frames in RAM.',
  'upscale.flashvsrplus_cache_offload':
    'auto keeps the attention cache on the GPU when it fits. Choose always if other programs hold VRAM and FlashVSR+ runs out of memory.',
  'upscale.flashvsrplus_fast_encode':
    'Encode finished frames with the faster working-codec setting. Only worth it if the CPU encoder, not the GPU, sets the pace.',
  'upscale.flashvsr_mode':
    'tiny = fastest, but its distilled decoder can smear fine motion such as lips. ' +
    'full = real VAE decoder with the best fidelity for faces and small movements, slowest. ' +
    'tiny-long = tiny with lower VRAM use on long clips.',
  'upscale.flashvsr_scale':
    'How far the model upscales before the final resize to the target size. 2 stays closest to the source; 3-4 invent more detail (and hallucinate more).',
  'upscale.flashvsr_pre_downscale':
    'Downscale the input to target size divided by FlashVSR scale before processing. Much faster, but asks FlashVSR to reconstruct more detail.',
  'upscale.flashvsr_tiled_dit':
    'Processes the frame as small tiles to save VRAM. Tiles only see their own patch, so small faces can lose identity ' +
    '(the model invents a plausible face). Untick for full-frame context if VRAM allows - the biggest lever against changed faces.',
  'upscale.flashvsr_tile_size':
    'Tile edge in pixels when tiled diffusion is on (multiples of 32, max 1024). Larger tiles give faces more surrounding context at the cost of VRAM. Try 512 if full-frame does not fit.',
  'upscale.flashvsr_tile_overlap':
    'Feathered overlap between tiles that hides seams. Raise it if you can see tile borders.',
  'upscale.flashvsr_vae_tile_multiplier':
    'Multiplies full-model VAE decode tile size. Higher is faster if VRAM allows; try 2 before disabling tiled decode.',
  'upscale.flashvsr_local_range':
    'Temporal attention window. 11 = more stable but can freeze small motion such as mouths; 9 = sharper, livelier detail with slightly more shimmer.',
  'upscale.flashvsr_sparse_ratio':
    'Sparse attention density, 1.5 to 2.0. 2.0 = most stable output; 1.5 = faster.',
  'upscale.flashvsr_kv_ratio':
    'Attention memory budget, 1.0 to 3.0. 3.0 = highest quality; lower it to save VRAM, e.g. when turning tiled diffusion off.',
  'upscale.flashvsr_color_fix':
    'Wavelet transform that matches output colors back to the source. Leave on to prevent color drift on colorized footage.',
  'upscale.flashvsr_tiled_vae':
    'Decode the output in tiles to reduce VRAM at some speed cost. Negligible quality impact.',
  'upscale.flashvsr_unload_dit':
    'Unload the diffusion model before decoding to lower peak VRAM. Slower; only needed if decoding runs out of memory.',
  'upscale.flashvsr_seed':
    'Changes the detail the model invents. If a face renders wrong, re-rolling the seed (with Regenerate) often fixes it.',
  'upscale.seedvr2_model':
    '3B FP8 is the practical default. GGUF variants reduce memory; 7B and 7B Sharp can recover more detail but need considerably more compute and memory. Models download automatically on first use.',
  'upscale.seedvr2_batch_size':
    'Frames processed together. SeedVR2 needs at least 5 frames for temporal consistency and accepts the 4n+1 sequence (1, 5, 9, ...). Larger batches can improve continuity but use more VRAM.',
  'upscale.seedvr2_color_correction':
    'Wavelet is the recommended natural color match. AdaIN matches broader image statistics; None leaves the generated colors untouched.',
  'upscale.seedvr2_input_noise_scale':
    'Adds noise before encoding to suppress high-resolution input artefacts. Leave at 0 unless the result preserves unwanted compression or ringing.',
  'upscale.seedvr2_latent_noise_scale':
    'Adds noise in latent space and can soften detail. Leave at 0 unless input noise alone does not resolve artefacts.',
  'upscale.seedvr2_tiled_vae':
    'Processes VAE encode/decode in tiles to reduce peak VRAM. It is slower and can introduce seams, but is safer on a 24 GB GPU.',
  'upscale.seedvr2_vae_tile_size':
    'VAE tile edge in pixels. Larger tiles are faster and reduce seam risk; smaller tiles use less VRAM.',
  'upscale.seedvr2_vae_tile_overlap':
    'Overlap used to blend neighbouring VAE tiles. It must be smaller than the tile size.',
  'upscale.seedvr2_preserve_vram':
    'Offload components between SeedVR2 phases. Keep enabled below 24 GB or when other models occupy VRAM; disabling it is faster.',
  'upscale.seedvr2_cache_model':
    'Keep SeedVR2 in RAM between ComfyUI prompts. This speeds multi-chunk runs but retains substantial system memory.',
  'upscale.seedvr2_blocks_to_swap':
    'Transformer blocks swapped between GPU and CPU. 16 is a balanced default; increase toward 32-36 after an out-of-memory error, or lower it for speed.',
  'upscale.seedvr2_offload_io_components':
    'Also move embeddings and I/O layers to CPU for additional VRAM savings at a speed cost.',
  'upscale.seedvr2_seed':
    'Controls SeedVR2 reconstruction detail. Keep fixed for reproducible output or change it to try another restoration.',
  'upscale.ltx25_source_fidelity':
    'How strongly the low-resolution reference controls the LTX 2.5 result. 85 is the modern reconstruction default: enough freedom to replace softness while retaining the scene. Raise toward 100 for literal archival fidelity.',
  'upscale.ltx25_lora_strength':
    'Strength of the official LTX 2.5 Pixel Spatial Upscaler IC-LoRA. Lightricks recommends 1.0.',
  'upscale.ltx25_guidance_scale':
    'How strongly the text prompt steers the reconstruction. Keep 1 for the fast distilled path. Values above 1 run both positive and negative passes, are much slower on a 24 GB GPU, and may invent detail.',
  'upscale.ltx25_seed':
    'Controls the detail synthesized by LTX 2.5. Keep it fixed for reproducible output; change it to try another reconstruction.',
  'upscale.ltx25_prompt':
    'Describes the intended high-resolution reconstruction. The default deliberately asks LTX to re-photograph the scene with modern optical clarity while the reference video anchors layout and motion.',
  'upscale.ltx25_negative_prompt':
    'Identity, geometry, temporal, and sharpening failures that the LTX 2.5 reconstruction should avoid.',
  'upscale.auto_target_size':
    'Set the target to exactly what FlashVSR produces: its input size times the FlashVSR scale, so nothing is resized afterwards. With the CQ Enhancer in front, FlashVSR’s input is CQ’s output (for example 1280x720 for a 16:9 source). The size is filled in once the upscale input exists, e.g. after Recomposition.',
  'upscale.cq_finish':
    'The CQ Enhancer restores detail at its working size (720p) without enlarging the picture. This upscaler then takes the restored video to the target size, using its own settings below. Lanczos keeps exactly what CQ produced. None delivers CQ’s render at its working size, ignoring the target size.',
  'upscale.cq_base':
    'Distilled reuses the LTX 2.5 transformer ARP already has. Dev + distilled LoRA at 0.5 is the LoRA author’s own recipe and may look more natural, but downloads about 25 GB on first use.',
  'upscale.cq_sampling':
    'How the CQ Enhancer generates. Euler + Karras is the author’s updated V2 recipe (December 2026), meant to keep colour more neutral and closer to the source, so separately rendered chunks match better. Euler ancestral is the original V2 recipe. Changing this re-renders the CQ pass and the upscale after it.',
  'upscale.cq_short_edge':
    'Short edge of the frame the CQ Enhancer works at, snapped to LTX’s 32 px grid. The LoRA was made for 720; larger sizes take much longer and are untested.',
  'upscale.cq_frame_rate':
    'The LoRA expects 30 fps. Resample repeats frames to reach 30 fps, as the author’s workflow does. Retime plays the original frames at 30 fps, so motion looks faster to the model (25% faster for 24 fps footage). Either way every source frame comes back once, at the source frame rate.',
  'upscale.cq_colour':
    'CQ’s colour usually looks natural, but it can colourise black-and-white film and shift the hues of colour footage. Keep source colour takes only brightness detail from CQ and keeps the source’s colour, leaving colour to the Colorize stage. This is the default for every shot; each shot in Per-shot Upscale can override it. It is applied when the upscale is delivered, so changing it re-encodes the output but never re-renders CQ or the finishing upscaler.',
  'upscale.cq_fade_follow':
    'On near-black frames CQ can invent a fine cross-hatch lattice. With this on, each frame’s brightness is compared with its own shot’s normal brightness, and as a fade heads to black the CQ share eases to nothing (full share above 70% of normal, none below 15%), so fades darken exactly like the film and never show the lattice. Only a dark stretch that reaches near-black counts as a fade: lighting dips, dark moments and night scenes keep their full CQ. It is applied when the upscale is delivered, so changing it re-encodes the output but never re-renders CQ or the finishing upscaler.',
  'upscale.cq_guide_strength':
    'How strongly the source video conditions the CQ render. 100 is the author’s setting; lower values give the model more freedom to invent.',
  'upscale.cq_lora_strength':
    'Strength of the CQ Enhancer LoRA. The author uses 1.0.',
  'upscale.cq_chunk_seconds':
    'Longest span the CQ Enhancer renders in one generation. With a shot list, each shot is rendered whole so all its frames match, and only a shot longer than this is split into equal pieces that dissolve into each other across the Overlap frames; shot changes simply cut. Without a shot list the film is split into equal pieces up to this length. Longer chunks take more VRAM and time (the cost grows faster than the length), and the LoRA author renders about 5 seconds (153 frames at 30 fps).',
  'upscale.cq_continuity':
    'When a long shot is split into several CQ chunks, each chunk after the first starts from the previous chunk’s render of the Overlap frames, so it carries on the same colours, clothing and faces instead of inventing them afresh. 100 locks those frames; 0 renders every chunk independently (the old behaviour). Raise Overlap frames to 16-24 for a longer hand-over. Chunks are then rendered in order, and re-rendering one re-renders the rest of its shot.',
  'upscale.cq_seed':
    'Controls the detail the CQ Enhancer synthesizes. Keep it fixed for reproducible output; change it to try another restoration.',
  'upscale.cq_prompt':
    'Optional. The CQ LoRA needs no prompt; leave empty unless you want to steer the restoration.',
  'upscale.blend_strength':
    'How much of the AI reconstruction is used by default. The remainder is a conventional resize of the source, which restores source-derived motion blur and reduces the stop-motion look. Each shot can override this.',
  'upscale.chunk_seconds':
    'The clip is upscaled in chunks of roughly this many seconds; each chunk restarts the model’s temporal stream. 0 sends the whole clip at once.',
  'upscale.overlap_frames':
    'Warm-up frames repeated before each chunk and trimmed afterwards. Raise to 16-24 if chunk starts look unstable or faces flip identity mid-scene.',
};

// Outpainting help names the selected model: {model} reads "Wan" or "LTX", and entries whose
// advice differs between the two are functions (see outpaintHelpText).
// Wan VACE and MiniMax H3 both render a chunk as masked passes: exact-frame guides, one pass per chunk.
function outpaintUsesMaskedModel() {
  return ['wanvace', 'h3'].includes(settings('outpaint').outpaint_model);
}

function outpaintModelName() {
  return { wanvace: 'Wan', h3: 'H3' }[settings('outpaint').outpaint_model] || 'LTX';
}

function outpaintHelpText(text) {
  if (typeof text === 'function') return text();
  return String(text || '').replace(/\{model\}/g, outpaintModelName());
}

const OUTPAINT_FIELD_TOOLTIPS = {
  target_aspect:
    'Shape of the expanded canvas. The cropped source is fitted inside it and {model} generates the new pillarbox or letterbox regions.',
  target_height:
    'Requested delivery height. Source keeps the source height; numbered choices set a preset height; Custom reveals a numeric field. {model} may render at a nearby model-safe multiple of 32 before Recomposition scales to the requested size.',
  offset_x:
    'Shift the fitted source horizontally before outpainting. Positive values move it right and create more room on the left; negative values move it left. Chunks inherit this unless overridden.',
  offset_y:
    'Shift the fitted source vertically before outpainting. Positive values move it down and create more room above; negative values move it up. Chunks inherit this unless overridden.',
  chunk_seconds:
    'Approximate duration sent to the model in each job. Longer chunks improve continuity and create fewer joins but use more VRAM; 0 sends the whole clip at once. Wan VACE caps chunks at 161 frames (6.7s at 24 fps, fewer above 720p) and uses the full value again when you switch back to LTX. Changing the chunk layout keeps guide frames on the same picture.',
  overlap_frames:
    'Frames repeated between neighbouring chunks to give each join temporal context. They are trimmed during stitching, so they do not lengthen the finished video. Wan VACE always overlaps by at least 13 frames, the finished frames each chunk continues from.',
  generation_mask_overlap:
    'Extend the generation mask this many pixels beneath the protected source edge. A small overlap helps the mask survive {model}\'s spatial compression; too much can make edge objects get regenerated, changed, or omitted. Default: 8.',
  mask_blend_dilation:
    'How far the Laplacian seam blend reaches into the protected source when the generated plate is assembled. Higher values soften a hard join but can create halos or ghosting. Default: 2.',
  frame_patch_retries:
    'When {model} leaves a frame patch unfilled, re-render the chunk with a new seed and take only those patches from the new render. Each retry renders the whole chunk again, so it can add a long wait. At 0, unfilled patches are listed in the log and Recomposition leaves the original picture on those frames. Default: 0.',
  seed_qwen_guides:
    'Generate a Qwen-outpainted guide frame at every detected shot change before {model} renders. Use this when {model} returns the original black bars. It is slower, but helps stubborn shots begin from an already-filled frame.',
  outpaint_all_black_regions:
    'Treat every near-black region as an outpaint target instead of protecting black pixels inside the source. Useful for mixed-size footage or changing bars, but it can also replace genuine shadows, silhouettes, or black objects.',
  black_mask_threshold:
    'Maximum pixel brightness treated as black when Outpaint all black regions is enabled. Raise it only when encoded bars are dark grey rather than true black; higher values risk selecting real picture detail.',
  prompt: () => (outpaintUsesMaskedModel()
    ? `Instruction used for every ${outpaintModelName()} chunk. Describe the scene, period, lighting, or style the generated sides should show. ARP removes the word "outpaint" before sending it, because ${outpaintModelName()} reads it as a request to paint.` +
      (settings('outpaint').outpaint_model === 'h3' ? ' If nothing else is left, ARP asks H3 for a plain continuation of the scene.' : '')
    : 'Instruction used for every LTX outpaint chunk. Keep the word "outpaint" in it so the IC-LoRA activates; add scene, period, lighting, or style guidance when the generated sides need direction.'),
  negative_prompt: () => (outpaintUsesMaskedModel()
    ? `${outpaintModelName()} runs without classifier-free guidance, so negative text has no effect. It is kept for when you switch back to an LTX model.`
    : 'Details and failure modes LTX should avoid in every chunk. Chunk-specific negative text is appended to this global list.'),
  edge_left:
    'Signed left-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_right:
    'Signed right-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_top:
    'Signed top-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_bottom:
    'Signed bottom-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
};

function fieldDescription(stageKey, key) {
  const text = FIELD_DESCRIPTIONS[`${stageKey}.${key}`] || FIELD_DESCRIPTIONS[key] || '';
  return stageKey === 'outpaint' ? outpaintHelpText(text) : text;
}

function fieldTooltip(stageKey, key) {
  return stageKey === 'outpaint' ? outpaintHelpText(OUTPAINT_FIELD_TOOLTIPS[key]) : '';
}

function tooltipTitle(tooltip) {
  return tooltip ? ` title="${esc(tooltip)}"` : '';
}

function fieldHelpHtml(help) {
  return help ? `<small class="field-help">${esc(help)}</small>` : '';
}

function fieldHtml(st, field) {
  const [key, label, kind, defaultValue] = field;
  const value = settings(st.key)[key] ?? defaultValue ?? '';
  const help = fieldDescription(st.key, key);
  const tooltip = fieldTooltip(st.key, key);
  const title = tooltipTitle(tooltip);

  if (st.key === 'outpaint' && key === 'target_height') {
    return outpaintHeightFieldHtml(label, kind, value, tooltip) + fieldHelpHtml(help);
  }
  if (kind.startsWith('select:')) return selectFieldHtml(key, label, kind, value, tooltip) + fieldHelpHtml(help);
  if (kind.startsWith('range:')) return rangeFieldHtml(key, label, kind, value, tooltip) + fieldHelpHtml(help);
  if (kind === 'checkbox') return checkboxFieldHtml(key, label, value, help, tooltip);

  const input = `
    <input data-field="${key}" data-kind="${kind}" type="${kind === 'number' ? 'number' : 'text'}" step="any" value="${esc(value)}"${title}>
  `;

  if (['file', 'folder', 'save'].includes(kind)) {
    return `
      <label${title}>${label}</label>
      <div class="field-row">
        ${input}
        <button type="button" onclick="browseField('${st.key}','${key}','${kind}')">Browse</button>
      </div>
      ${fieldHelpHtml(help)}
    `;
  }

  return `<label${title}>${label}</label>${input}${fieldHelpHtml(help)}`;
}

function outpaintHeightFieldHtml(label, kind, value, tooltip = '') {
  const options = kind.slice(7).split('|');
  const presets = options.filter(option => option !== 'custom');
  const storedHeight = String(value || 'source');
  const isCustom = !presets.includes(storedHeight);
  const selectedMode = isCustom ? 'custom' : storedHeight;
  const remembered = String(settings('outpaint').custom_target_height || '960');
  const customHeight = isCustom && /^\d+$/.test(storedHeight) ? storedHeight : remembered;
  const optionHtml = options
    .map(option => `<option value="${esc(option)}" ${selectedMode === option ? 'selected' : ''}>${esc(selectOptionLabel('target_height', option))}</option>`)
    .join('');
  const title = tooltipTitle(tooltip);
  return `
    <label${title}>${label}</label>
    <select id="outpaintTargetHeightMode"${title} onchange="selectOutpaintHeightMode(this.value)">${optionHtml}</select>
    <input id="outpaintTargetHeightValue" data-field="target_height" type="hidden" value="${esc(storedHeight)}">
    <div id="outpaintCustomHeightField" class="custom-height-field ${isCustom ? '' : 'hidden'}">
      <label for="outpaintCustomHeightInput">Custom output height (px)</label>
      <input
        id="outpaintCustomHeightInput"
        data-field="custom_target_height"
        data-kind="number"
        type="number"
        min="64"
        max="4320"
        step="2"
        value="${esc(customHeight)}"
        onchange="syncCustomOutpaintHeight(this.value)"
      >
      <small class="field-help">${outpaintModelName()} renders at the nearest model-safe multiple of 32, then Recomposition restores this requested delivery height.</small>
    </div>
  `;
}

function normalizedCustomOutpaintHeight(value) {
  const parsed = Math.round(Number(value));
  if (!Number.isFinite(parsed)) return 960;
  return Math.max(64, Math.min(4320, parsed));
}

function syncCustomOutpaintHeight(value) {
  const height = normalizedCustomOutpaintHeight(value);
  const input = document.getElementById('outpaintCustomHeightInput');
  const target = document.getElementById('outpaintTargetHeightValue');
  if (input) input.value = String(height);
  if (target) target.value = String(height);
}

async function selectOutpaintHeightMode(mode) {
  const customField = document.getElementById('outpaintCustomHeightField');
  const customInput = document.getElementById('outpaintCustomHeightInput');
  const target = document.getElementById('outpaintTargetHeightValue');
  if (!target) return;

  if (mode === 'custom') {
    customField?.classList.remove('hidden');
    syncCustomOutpaintHeight(customInput?.value || '960');
    customInput?.focus();
  } else {
    customField?.classList.add('hidden');
    target.value = mode;
  }
  await saveStage('outpaint', false);
}

function selectFieldHtml(key, label, kind, value, tooltip = '') {
  const options = kind.slice(7).split('|')
    .map(option => `<option value="${esc(option)}" ${value === option ? 'selected' : ''}>${esc(selectOptionLabel(key, option))}</option>`)
    .join('');
  const title = tooltipTitle(tooltip);
  return `<label${title}>${label}</label><select data-field="${key}"${title}>${options}</select>`;
}

function selectOptionLabel(key, option) {
  if (key === 'compute' && option === 'local') return 'This computer';
  if (key === 'compute' && option === 'runpod') return 'RunPod cloud worker';
  if (key === 'outpaint_model' && option === 'official') return '2.3 - Official LoRA';
  if (key === 'outpaint_model' && option === 'ltx25') return '2.5 - Official LoRA';
  if (key === 'outpaint_model' && option === 'oumoumad') return '2.3 - Oumoumad LoRA';
  if (key === 'outpaint_model' && option === 'wanvace') return 'Wan 2.1 VACE (14B) - experimental';
  if (key === 'outpaint_model' && option === 'h3') return 'MiniMax H3 - experimental, licence required';
  if (key === 'generation_fps' && option === '24') return '24 fps (recommended)';
  if (key === 'generation_fps' && option === '24-fast') return '24 fps fast (original frames only)';
  if (key === 'generation_fps' && option === 'source') return 'Source frame rate';
  if (key === 'method' && option === 'flashvsr') return 'FlashVSR';
  if (key === 'method' && option === 'flashvsrplus') return 'FlashVSR+';
  if (key === 'cq_finish' && option === 'flashvsrplus') return 'FlashVSR+';
  if (key === 'flashvsrplus_mode' && option === 'base') return 'Base (quality)';
  if (key === 'flashvsrplus_mode' && option === 'turbo') return 'Turbo (faster)';
  if (key === 'method' && option === 'seedvr2') return 'SeedVR2';
  if (key === 'method' && option === 'ltx25') return 'LTX 2.5 Pixel Spatial (2x IC-LoRA)';
  if (key === 'method' && option === 'ltx25cq') return 'LTX 2.5 CQ Enhancer (generative restore)';
  if (key === 'cq_finish' && option === 'flashvsr') return 'FlashVSR';
  if (key === 'cq_finish' && option === 'seedvr2') return 'SeedVR2';
  if (key === 'cq_finish' && option === 'ltx25') return 'LTX 2.5 Pixel Spatial (2x IC-LoRA)';
  if (key === 'cq_finish' && option === 'lanczos') return 'Lanczos resize (no AI)';
  if (key === 'cq_finish' && option === 'none') return 'None (keep CQ size)';
  if (key === 'cq_sampling' && option === 'ancestral') return 'Euler ancestral (original V2 recipe)';
  if (key === 'cq_sampling' && option === 'karras') return 'Euler + Karras, 8 steps (updated V2 recipe)';
  if (key === 'cq_base' && option === 'distilled') return 'Distilled (installed, faster)';
  if (key === 'cq_base' && option === 'dev') return 'Dev + distilled LoRA 0.5 (author recipe, +25 GB)';
  if (key === 'cq_colour' && option === 'model') return 'Use CQ’s colour';
  if (key === 'cq_colour' && option === 'source') return 'Keep source colour (CQ luma only)';
  if (key === 'cq_frame_rate' && option === 'resample') return 'Resample to 30 fps (author recipe)';
  if (key === 'cq_frame_rate' && option === 'retime') return 'Retime original frames to 30 fps';
  if (key === 'repair_device' && option === 'auto') return 'Auto (prefer GPU)';
  if (key === 'repair_device' && option === 'cuda') return 'NVIDIA GPU (CUDA)';
  if (key === 'repair_device' && option === 'cpu') return 'CPU';
  if (key === 'method' && option === 'qwen') return 'Qwen 2511 (local)';
  if (key === 'method' && option === 'qwen21') return 'Qwen-Image-2.1 (local, non-commercial)';
  if (key === 'method' && option === 'openai') return 'OpenAI API (cloud)';
  if ((key === 'method' || key === 'colorization_method') && option === 'cmnet2') return 'CMNET2 (multi-reference)';
  if ((key === 'method' || key === 'colorization_method') && option === 'ltx') return 'LTX Colorizer (redraws brightness)';
  if ((key === 'method' || key === 'colorization_method') && ['h3-fp8', 'h3-int8'].includes(option)) {
    return `MiniMax H3 ${option.slice(3).toUpperCase()} (experimental)`;
  }
  if ((key === 'method' || key === 'colorization_method') && option === 'colormnet') return 'ColorMNet (single reference)';
  if ((key === 'method' || key === 'colorization_method') && option === 'deepexemplar') return 'Deep Exemplar (single reference)';
  if (key === 'colorization_method' && option === 'openai') return 'OpenAI Cloud';
  if (key === 'target_height' && option === 'source') {
    const resolution = (state.source_info && state.source_info.resolution) || '';
    const match = String(resolution).match(/x(\d+)/i);
    return match ? `Source height (${match[1]}p)` : 'Source height';
  }
  if (key === 'target_height' && /^\d+$/.test(option)) return `${option}p`;
  if (key === 'target_height' && option === 'custom') return 'Custom';
  if (key === 'processing_height' && option === 'source') return 'Original / source';
  if (key === 'processing_height' && /^\d+$/.test(option)) return `${option}p max height`;
  return option;
}

const RANGE_FIELD_UNITS = {
  chunk_seconds: ' s',
  edge_left: ' px',
  edge_right: ' px',
  edge_top: ' px',
  edge_bottom: ' px',
  feather_pixels: ' px',
  saturation: '%',
  temperature: ' K',
  color_opacity: '%',
  color_luminance: '%',
  ltx_chunk_seconds: ' s',
};

const RANGE_NUDGE_FIELDS = new Set(['chunk_seconds', 'source_fidelity', 'edge_left', 'edge_right', 'edge_top', 'edge_bottom', 'feather_pixels', 'saturation', 'temperature', 'color_opacity', 'color_luminance']);

function rangeDisplayValue(key, value) {
  const number = Number(value);
  const shown = Number.isFinite(number) && Number.isInteger(number) ? String(number) : String(value);
  return shown + (RANGE_FIELD_UNITS[key] || '');
}

function rangeFieldHtml(key, label, kind, value, tooltip = '') {
  const [min, max, step] = kind.slice(6).split('|');
  const hasNudge = RANGE_NUDGE_FIELDS.has(key);
  const nudgeAmount = step || '1';
  const title = tooltipTitle(tooltip);
  const controls = hasNudge ? `
    <div class="pixel-nudge-row">
      <button type="button" onclick="nudgeRangeField('${key}',-1)">-${esc(nudgeAmount)}</button>
      <input
        id="${key}Input"
        class="pixel-input"
        type="number"
        min="${esc(min)}"
        max="${esc(max)}"
        step="${esc(step || '1')}"
        value="${esc(value)}"
        onchange="setRangeFieldValue('${key}',this.value,true)"
      >
      <button type="button" onclick="nudgeRangeField('${key}',1)">+${esc(nudgeAmount)}</button>
    </div>
  ` : '';
  return `
    <label${title}>${label}: <span id="${key}Value">${esc(rangeDisplayValue(key, value))}</span></label>
    <input
      id="${key}Range"
      data-field="${key}"
      data-kind="${kind}"
      type="range"
      min="${esc(min)}"
      max="${esc(max)}"
      step="${esc(step || '1')}"
      value="${esc(value)}"
      oninput="setRangeFieldValue('${key}',this.value,false)"
      ${title}
    >
    ${controls}
  `;
}

const CHECKBOX_DESCRIPTIONS = {
  h3_license_confirmed:
    'MiniMax H3\'s open-weight licence does not cover the EU, UK, South Korea or USA. Tick this only if you are outside those regions or MiniMax has granted you a licence (platform.minimax.io/h3-license). ARP will not download or run H3 until it is ticked.',
  h3_pdd:
    'Use Alibaba PAI\'s official PDD 8-step distillation (Wan2GP\'s "PDD 8-Step") instead of 20 full steps: about 2.5x faster, with guidance built in. Distillation can loosen how closely the model keeps the original picture, so compare against a full-step render. Adds a 1.4 GB download.',
  seed_qwen_guides:
    'Use this if {model} does not outpaint the source material (it hands back the black bars). ' +
    'Before each chunk renders, a guide frame is generated at every detected shot change with ' +
    'Qwen Image Edit ("Replace the black bars.") and fed to {model} as the anchor for that shot, so ' +
    'it extends from a filled frame instead of copying the bars. Slower, but reliable on stubborn clips.',
  outpaint_all_black_regions:
    "Don't expand the canvas, just paint over all pure black areas. Use this when the region to be extended changes, e.g. you have mixed-size footage in your clip.",
  reference_half_res:
    'LTX sees the source clip as a second video alongside the one it paints, which doubles the work. ' +
    'This feeds that reference at half resolution: about twice as fast. Both outpaint LoRAs were trained ' +
    'on a full-resolution reference, and in testing Oumoumad ignored a half-resolution one and invented a ' +
    'different scene. Only for LoRAs trained on a downscaled reference. Needs a canvas that is a multiple of 64 px.',
  frozen_reference:
    'Experimental. The source reference normally attends to the frames being painted at every step. ' +
    'With this on it attends only to itself, so ARP works it out once and reuses it on later steps ' +
    '(about 40% faster sampling when the cache fits in RAM). In testing the outpaint LoRAs then left ' +
    'the bars black: they need that two-way attention. A 20 s 720p chunk also needs ~21 GB of RAM per prompt for the cache.',
};

function checkboxFieldHtml(key, label, value, help = '', tooltip = '') {
  const description = tooltip || outpaintHelpText(CHECKBOX_DESCRIPTIONS[key]);
  if (description) {
    return `
      <label class="checkbox-feature" title="${esc(description)}">
        <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
        <span class="checkbox-feature-text">
          <strong>${esc(label)}</strong>
        </span>
      </label>
    `;
  }
  if (help) {
    return `
      <label class="checkbox-described">
        <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
        <span class="checkbox-described-text">
          <strong>${esc(label)}</strong>
          <small>${esc(help)}</small>
        </span>
      </label>
    `;
  }
  return `
    <label class="checkbox-field">
      <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
      ${esc(label)}
    </label>
  `;
}

function setRangeFieldValue(key, value, save = false) {
  const range = document.getElementById(`${key}Range`);
  if (!range) return;
  const min = Number(range.min || 0);
  const max = Number(range.max || value);
  const step = Number(range.step || 1);
  let next = Number(value);
  if (!Number.isFinite(next)) next = Number(range.value || 0);
  next = Math.max(min, Math.min(max, Math.round(next / step) * step));
  range.value = String(next);
  const label = document.getElementById(`${key}Value`);
  if (label) label.textContent = rangeDisplayValue(key, range.value);
  const input = document.getElementById(`${key}Input`);
  if (input) input.value = range.value;
  if (save) range.dispatchEvent(new Event('change', { bubbles: true }));
}

function nudgeRangeField(key, delta) {
  const range = document.getElementById(`${key}Range`);
  if (!range) return;
  const step = Number(range.step || 1);
  setRangeFieldValue(key, Number(range.value || 0) + Number(delta || 0) * step, true);
}

function aspectPreviewHtml(st) {
  if (st.key !== 'outpaint') return '';

  const img = state.aspect_preview;
  const mask = state.custom_outpaint_mask || {};
  const outputs = (state.expected_outputs && state.expected_outputs.outpaint) || [];
  const range = aspectPreviewRange();

  return `
    <h3>Target Preview</h3>
    <div class="aspect-preview-frame">
      ${img ? `<img id="aspectPreviewImg" src="${media(img)}" alt="Target aspect preview">` : '<p>Choose source material on the Overview tab to preview the target frame.</p>'}
      ${img && outpaintMaskPreviewSource(mask) ? `<canvas id="outpaintMaskPreviewOverlay" data-mask-src="${esc(outpaintMaskPreviewSource(mask))}" aria-label="Custom outpaint mask overlay"></canvas><span class="outpaint-mask-preview-badge">Custom mask</span>` : ''}
    </div>
    ${range.duration ? aspectPreviewSlider(range) : ''}
    ${shotOutputList(outputs, null)}
  `;
}

// The mask is keyed by outpaint geometry, so its URL changes whenever the trim or
// extend values do. Deriving it in one place keeps a first render and a later in-place
// refresh from disagreeing about which file the overlay is showing.
function outpaintMaskPreviewSource(mask) {
  const current = mask || state.custom_outpaint_mask || {};
  if (!current.exists || !current.path) return '';
  return media(current.path) + '&t=' + (current.mtime || Date.now());
}

// Reconcile the overlay, the badge, and the mask buttons with the current state
// without redrawing the tab. Auto Trim replaces the geometry in place, which can mean
// the painted mask now lives at a different path, at no path at all, or at one the
// page has no canvas for yet.
function syncOutpaintMaskPreview() {
  const mask = state.custom_outpaint_mask || {};
  const source = outpaintMaskPreviewSource(mask);
  const frame = document.querySelector('.aspect-preview-frame');
  const hasPreview = !!document.getElementById('aspectPreviewImg');
  let canvas = document.getElementById('outpaintMaskPreviewOverlay');
  let badge = document.querySelector('.outpaint-mask-preview-badge');

  if (!source || !frame || !hasPreview) {
    canvas?.remove();
    badge?.remove();
  } else {
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.id = 'outpaintMaskPreviewOverlay';
      canvas.setAttribute('aria-label', 'Custom outpaint mask overlay');
      frame.appendChild(canvas);
    }
    if (!badge) {
      badge = document.createElement('span');
      badge.className = 'outpaint-mask-preview-badge';
      badge.textContent = 'Custom mask';
      frame.appendChild(badge);
    }
    canvas.dataset.maskSrc = source;
    hydrateOutpaintMaskPreview();
  }

  const edit = document.getElementById('outpaintMaskEditButton');
  if (edit) edit.textContent = `${mask.exists ? 'Edit' : 'Create'} Mask`;
  const clear = document.getElementById('outpaintMaskClearButton');
  if (clear) clear.disabled = !mask.exists;
}

function hydrateOutpaintMaskPreview() {
  const canvas = document.getElementById('outpaintMaskPreviewOverlay');
  if (!canvas) return;
  const source = canvas.dataset.maskSrc || '';
  if (!source || canvas.dataset.loadedSrc === source) return;
  const image = new Image();
  image.onload = () => {
    const base = document.getElementById('aspectPreviewImg');
    const paint = () => {
      if (!canvas.isConnected || canvas.dataset.maskSrc !== source) return;
      // The saved mask uses LTX's factor-safe working size (for example
      // 1280x704), while the preview uses the requested delivery aspect
      // (1280x720). Stretch back to the preview dimensions exactly as the
      // editor does, so painted corners stay registered with the picture.
      canvas.width = Math.max(1, base?.naturalWidth || image.naturalWidth);
      canvas.height = Math.max(1, base?.naturalHeight || image.naturalHeight);
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
      for (let i = 0; i < pixels.data.length; i += 4) {
        const selected = Math.max(pixels.data[i], pixels.data[i + 1], pixels.data[i + 2]) >= 16;
        pixels.data[i] = 224;
        pixels.data[i + 1] = 92;
        pixels.data[i + 2] = 73;
        pixels.data[i + 3] = selected ? 170 : 0;
      }
      ctx.putImageData(pixels, 0, 0);
      canvas.dataset.loadedSrc = source;
    };
    if (base && !base.complete) base.addEventListener('load', paint, {once: true});
    else paint();
  };
  image.src = source;
}

function aspectPreviewRange() {
  const sourceDuration = parseDuration((state.source_info && state.source_info.duration) || '0');
  const section = state.source_section || {};
  const start = Number(section.enabled ? section.start : 0) || 0;
  const end = Number(section.enabled ? section.end : sourceDuration) || sourceDuration;
  return {
    start,
    end: Math.max(start, end),
    value: section.enabled ? start : Math.min(10, sourceDuration),
    duration: Math.max(0, end - start),
  };
}

function aspectPreviewSlider(range) {
  return `
    <label>Preview time: <span id="aspectPreviewLabel">${formatSeconds(range.value)}</span></label>
    <input id="aspectPreviewTime" type="range" min="${range.start}" max="${range.end}" step="0.041" value="${range.value}" oninput="updateAspectPreview(this.value)">
  `;
}

function outpaintOverlapWarning(s) {
  const warnings = [];
  // Wan and H3 drop the trigger word and continue across a long overlap, so these are LTX-only.
  const wan = ['wanvace', 'h3'].includes(s.outpaint_model);
  if (wan) {
    warnings.push(`${outpaintModelName()} is experimental: on real archive footage it painted unusable surroundings (Wan framed the picture with borders and panels; H3 invented unrelated objects and people). 2.3 - Oumoumad LoRA is recommended.`);
  }
  if (!wan && !String(s.prompt || '').toLowerCase().includes('outpaint')) {
    warnings.push('The global Outpainting prompt does not contain "outpaint". The LTX IC-LoRA usually needs that word to activate.');
  }
  const overlap = Number(s.overlap_frames ?? 8);
  const chunkSeconds = Number(s.chunk_seconds ?? 20);
  if (!wan && Number.isFinite(overlap) && overlap < 8) {
    warnings.push('Overlap below 8 frames can cause held-frame seams if LTX returns short chunks. 8 or 9 frames is recommended.');
  }
  // Wan chunks are capped at 161 frames anyway, so short chunks are expected there.
  if (!wan && Number.isFinite(chunkSeconds) && chunkSeconds > 0 && chunkSeconds < 10) {
    warnings.push('Short chunks create many separate LTX jobs and can make outpainting dramatically slower. Use around 20 seconds unless a shot needs special handling.');
  }
  if (!warnings.length) return '';

  return `<div class="inline-warning">${warnings.map(esc).join('<br>')}</div>`;
}

function shotOutputList(paths, limit) {
  if (!paths.length) return '';

  const shown = limit ? paths.slice(0, limit) : paths;
  const items = shown.map(path => `<li>${esc(path)}</li>`).join('');
  const remainder = limit && paths.length > limit ? `<li>${paths.length - limit} more...</li>` : '';

  return `<h3>Output Path</h3><ul class="output-list">${items}${remainder}</ul>`;
}

function fileRow(st, file) {
  const thumb = file.preview ? `<img class="file-thumb" src="${media(file.preview)}" alt="">` : '';
  const emptyClass = thumb ? '' : 'no-thumb';

  return `
    <div class="file ${emptyClass}" onclick="selected['${st.key}']='${esc(file.path)}';draw()">
      ${thumb}
      <div class="file-path">${esc(file.path)}</div>
    </div>
  `;
}

function drawStage(st) {
  const s = settings(st.key);
  const selectedFile = selected[st.key];
  const expected = (state.expected_outputs && state.expected_outputs[st.key]) || [];
  const sp = stageProgress(st.key);

  if (st.key === 'cleanup') return drawCleanup(st, s, expected, sp);
  if (st.key === 'stabilize') return drawStabilization(st, s, expected, sp);
  if (st.key === 'outpaint') return drawOutpaint(st, s, expected, sp);

  document.getElementById('app').innerHTML = `
    <div class="grid">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${st.fields.map(f => fieldHtml(st, f)).join('')}
        ${st.key === 'audio' ? audioStemLinksHtml() : ''}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button class="primary" onclick="runStage('${st.key}')" ${state.running ? 'disabled' : ''}>Run ${st.title}</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card files">
        <h3>Intermediate Files</h3>
        ${st.files.map(f => fileRow(st, f)).join('') || '<p>No files yet.</p>'}
      </section>
      <section class="card preview">
        ${aspectPreviewHtml(st)}
        <h3>${selectedFile ? esc(selectedFile) : 'Preview'}</h3>
        ${preview(selectedFile)}
      </section>
    </div>
  `;

  bindStageFields(st.key);
  showCommand(st.key);
}

function drawCleanup(st, s, expected, sp) {
  const comparison = state.cleanup_comparison || {};
  document.getElementById('app').innerHTML = `
    <div class="editor-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${cleanupLicenseWarning(s)}
        ${st.fields.map(f => fieldHtml(st, f)).join('')}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button class="primary" onclick="runStage('cleanup')" ${state.running ? 'disabled' : ''}>Run Clean Up</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card editor-viewer">
        <h2>${esc(comparison.title || 'Clean Up Comparison')}</h2>
        ${cleanupComparisonHtml(comparison)}
      </section>
    </div>
  `;

  bindStageFields('cleanup');
  bindCleanupComparison();
  showCommand('cleanup');
}

function drawStabilization(st, s, expected, sp) {
  const comparison = state.stabilization_comparison || {};
  document.getElementById('app').innerHTML = `
    <div class="editor-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${st.fields.map(f => fieldHtml(st, f)).join('')}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button class="primary" onclick="runStage('stabilize')" ${state.running ? 'disabled' : ''}>Run Stabilization</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card editor-viewer">
        <h2>${esc(comparison.title || 'Stabilization Comparison')}</h2>
        ${stabilizationComparisonHtml(comparison)}
      </section>
    </div>
  `;

  bindStageFields('stabilize');
  bindVideoComparison('stabilizationCompareSlider');
  showCommand('stabilize');
}

function stabilizationComparisonHtml(comparison) {
  const before = comparison.source || '';
  const after = comparison.exists === 'true' ? comparison.output : '';
  if (!before || comparison.source_exists !== 'true') {
    return '<p class="shot-empty">Choose available source material on the Overview page. If Clean Up is enabled, run it before Stabilization.</p>';
  }
  if (!after) {
    return `
      <video src="${media(before)}" controls preload="metadata"></video>
      <p class="shot-empty">The synchronized before/after comparison will appear here when Stabilization finishes.</p>
    `;
  }
  return `
    <div class="comparison-player">
      <video class="compare-before" src="${media(before)}" controls preload="metadata"></video>
      <video class="compare-after" src="${media(after)}" muted preload="metadata"></video>
      <div class="compare-after-mask" style="width:50%"></div>
      <div class="compare-handle" style="left:50%"></div>
    </div>
    <input id="stabilizationCompareSlider" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Stabilization before after split">
    <div class="source-info">
      <div><span>Before master</span><strong>${esc(comparison.master_source || before)}</strong></div>
      <div><span>After master</span><strong>${esc(comparison.master_output || after)}</strong></div>
    </div>
  `;
}

function cleanupLicenseWarning(s) {
  if (s.ai_descratch !== 'true') return '';
  return `
    <div class="inline-warning">
      <strong>AI DeScratch is non-commercial only.</strong>
      ProPainter's code and models use the NTU S-Lab License 1.0. Do not use this option for paid,
      monetised, or other commercial work unless you have separate written permission from the authors.
      <a href="https://github.com/sczhou/ProPainter/blob/main/LICENSE" target="_blank" rel="noopener">View licence</a>.
    </div>
  `;
}

function cleanupComparisonHtml(comparison) {
  const before = comparison.source || '';
  const after = comparison.exists === 'true' ? comparison.output : '';
  if (!before || comparison.source_exists !== 'true') {
    return '<p class="shot-empty">Choose source material on the Overview page, then run Clean Up.</p>';
  }
  if (!after) {
    return `
      <video src="${media(before)}" controls preload="metadata"></video>
      <p class="shot-empty">The before/after comparison will appear here when Clean Up finishes.</p>
    `;
  }
  return `
    <div class="comparison-player">
      <video class="compare-before" src="${media(before)}" controls preload="metadata"></video>
      <video class="compare-after" src="${media(after)}" muted preload="metadata"></video>
      <div class="compare-after-mask" style="width:50%"></div>
      <div class="compare-handle" style="left:50%"></div>
    </div>
    <input id="cleanupCompareSlider" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Clean Up before after split">
    <div class="source-info">
      <div><span>Before</span><strong>${esc(before)}</strong></div>
      <div><span>After</span><strong>${esc(after)}</strong></div>
    </div>
  `;
}

function audioStemLinksHtml() {
  const stems = state.audio_stems || [];
  if (!stems.length) return '';
  return `
    <h3>Audio Stems</h3>
    <div class="audio-stems">
      ${stems.map(audioStemItem).join('')}
    </div>
  `;
}

function audioStemItem(stem) {
  const exists = Boolean(stem.exists);
  const path = stem.path || '';
  const size = Number(stem.size || 0);
  const sizeLabel = size ? ` (${formatBytes(size)})` : '';
  const controls = exists ? `
    <audio controls preload="none" src="${media(path)}"></audio>
    <div class="audio-stem-actions">
      <a class="button-like" href="${media(path)}" download>Download WAV</a>
      <button class="icon-button inline" type="button" title="Save this stem as..." onclick="exportMedia(${jsArg(path)})">&#128190;</button>
    </div>
  ` : '<p>Not generated yet.</p>';
  return `
    <div class="layer-item audio-stem-item">
      <span>${esc(stem.label || 'Audio stem')}${esc(sizeLabel)}</span>
      <strong>${esc(path)}</strong>
      ${controls}
    </div>
  `;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value >= 10 || index === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[index]}`;
}

function stageCheckboxes(s) {
  return `
    <div class="checks">
      <label><input data-field="force" type="checkbox" ${s.force === 'true' ? 'checked' : ''}>Regenerate</label>
      <label><input data-field="dry_run" type="checkbox" ${s.dry_run === 'true' ? 'checked' : ''}>Dry run</label>
    </div>
  `;
}

function bindStageFields(key) {
  document.querySelectorAll('[data-field]').forEach(el => {
    el.addEventListener('change', () => saveStage(key, true));
  });
}

function stageProgress(key) {
  return ((state.phase_progress && state.phase_progress.stages) || []).find(p => p.key === key)
    || { percent: 0, label: 'Waiting' };
}

function stageProgressByTitle(title) {
  return ((state.phase_progress && state.phase_progress.stages) || []).find(p => p.stage === title)
    || { percent: 0, label: 'Waiting' };
}

function progressHtml(percent, label) {
  const p = Math.max(0, Math.min(100, Number(percent) || 0));
  return `
    <div class="phase-progress">
      <div><span data-progress-label>${esc(label || 'Waiting')}</span><span data-progress-percent>${p}%</span></div>
      <progress value="${p}" max="100"></progress>
    </div>
  `;
}

function scrollableElements() {
  return [...document.querySelectorAll('.files, pre.log')];
}

function scrollElementKey(el, index) {
  if (el.id) return '#' + el.id;
  if (el.classList.contains('files')) return 'files:' + index;
  if (el.classList.contains('log')) return 'log:' + index;
  return 'scroll:' + index;
}

function captureScrollState() {
  const entries = scrollableElements().map((el, index) => ({
    key: scrollElementKey(el, index),
    top: el.scrollTop,
    left: el.scrollLeft,
    atBottom: el.classList.contains('log') && el.scrollHeight - el.clientHeight - el.scrollTop < 28,
  }));

  return { windowX: window.scrollX, windowY: window.scrollY, entries };
}

function restoreScrollState(snap) {
  if (!snap) return;

  const apply = () => {
    const byKey = new Map(snap.entries.map(item => [item.key, item]));
    scrollableElements().forEach((el, index) => {
      const saved = byKey.get(scrollElementKey(el, index));
      if (!saved) return;
      el.scrollTop = saved.atBottom ? el.scrollHeight : saved.top;
      el.scrollLeft = saved.left;
    });
    window.scrollTo(snap.windowX || 0, snap.windowY || 0);
  };

  apply();
  setTimeout(apply, 80);
}

function isEditingField() {
  const el = document.activeElement;
  return !!(el && ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName));
}

function logHtml(text) {
  return String(text || '')
    .split('\n')
    .map(line => `<span class="${logClass(line)}">${esc(line)}</span>`)
    .join('\n');
}

function logClass(line) {
  const lower = String(line).toLowerCase();
  if (lower.includes('polling temporarily failed')) return 'log-warn';
  // Lines explicitly labelled "Warning:"/"Notice:" stay yellow even if they contain words
  // like "failed" — check this before the error pattern below.
  if (/^\s*(warning|notice):/.test(lower)) return 'log-warn';
  if (/traceback|runtimeerror|exception|error|failed|refused|exit code [1-9]|filenotfound|permissionerror/.test(lower)) return 'log-error';
  if (/warning|skipping|timed out/.test(lower)) return 'log-warn';
  if (/ready|reuse|wrote|finished with exit code 0|started/.test(lower)) return 'log-ok';
  return '';
}

async function copyRunLog() {
  const text = state.log || '';

  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    document.execCommand('copy');
    area.remove();
  }
}

function preview(path) {
  if (!path) return '<p>Select an image, video, manifest, workflow, or log file.</p>';

  const ext = path.split('.').pop().toLowerCase();
  if (['png', 'jpg', 'jpeg', 'webp', 'tif', 'tiff'].includes(ext)) return `<img src="${media(path)}">`;
  if (['mp4', 'mov', 'mkv', 'avi', 'webm', 'm4v'].includes(ext)) return `<video src="${media(path)}" controls></video>`;

  return `
    <pre id="textPreview">Text preview opens via the browser media endpoint.</pre>
    <p><a href="${media(path)}" target="_blank">Open file</a></p>
  `;
}

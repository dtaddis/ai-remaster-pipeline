"""Grayscale-guided MiniMax H3 colourization with timed colour references."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from artifact_ids import H3_SIZE_MULTIPLE, h3_render_size
from cleanup_video import normalize_chunk
from comfy_api import ensure_node_types, extract_output_files, queue_prompt, wait_for_comfy, wait_for_prompt
from common import ROOT, copy_to_comfy_input, file_fingerprint, newest_output, resolve_path, resumable_output, safe_stem, write_signature
from dependency_manager import H3_COLOR_MODELS, ensure_h3_color_models
from intermediate_video import codec_args, container_args
from ltx_colorize import anchor_chunk, assemble_shot, extract_frame, processing_order, shot_chunks
from minimax_h3_outpaint import H3_OUTPUT_NODE_ID, H3_REQUIRED_NODES, H3Settings, build_h3_prompt
from outpaint_video import copy_guide_image_to_comfy_input
from stream_copy import count_video_packets, require_frames

SETTINGS = H3Settings(steps=40, chunk_frames=124, context_frames=0)
OVERLAP = 22
SEED = 42
PROMPT = (
    "A naturally colorized version of this exact archival shot. Follow the grayscale video's "
    "subjects, framing, movement, lighting, and details. Match the colors of the guidance frames "
    "and carry those colors consistently through the shot."
)
REQUIRED_NODES = {
    name: package
    for name, package in H3_REQUIRED_NODES.items()
    if name not in {"UnetLoaderGGUF", "ImageToMask", "ImageFromBatch", "MiniMaxH3SigmaShift"}
} | {"UNETLoader": "ComfyUI core", "LoadImage": "ComfyUI core"}


def dimensions(width: int, height: int) -> tuple[int, int]:
    multiple = H3_SIZE_MULTIPLE
    width = max(multiple, width // multiple * multiple)
    height = max(multiple, height // multiple * multiple)
    return h3_render_size(width, height)


def settings_signature(method: str) -> dict[str, Any]:
    return {
        **SETTINGS.signature(),
        "graph": "grayscale-control-v1",
        "model": H3_COLOR_MODELS[method],
        "overlap": OVERLAP,
        "prompt": PROMPT,
        "seed": SEED,
    }


def build_prompt(
    control: str,
    guides: dict[int, str],
    method: str,
    width: int,
    height: int,
    length: int,
    fps: float,
    seed: int,
    prefix: str,
) -> dict[str, Any]:
    graph = build_h3_prompt(
        control, None, width, height, length, fps, PROMPT, seed, SETTINGS, prefix,
        diffusion_model=H3_COLOR_MODELS[method],
    )
    conditioning = ["16", 0]
    for index, (frame, image) in enumerate(sorted(guides.items())):
        image_id, guide_id = str(100 + index * 2), str(101 + index * 2)
        graph[image_id] = {"class_type": "LoadImage", "inputs": {"image": image}}
        graph[guide_id] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": conditioning, "vae": ["14", 0], "latent": ["16", 1],
                "image": [image_id, 0], "frame_idx": frame,
            },
        }
        conditioning = [guide_id, 0]
    graph["17"]["inputs"]["conditioning"] = conditioning
    return graph


def prepare_control(
    ffmpeg: str, source: Path, output: Path, first: int, last: int, length: int, fps: float,
) -> None:
    filters = (
        f"trim=start_frame={first}:end_frame={last},setpts=N/({fps:.8f}*TB),"
        f"fps={fps:.8f},tpad=stop_mode=clone:stop={length - (last - first)},setsar=1"
    )
    subprocess.run([
        ffmpeg, "-v", "error", "-y", "-i", str(source), "-vf", filters, "-an",
        "-frames:v", str(length), *codec_args("lossless"), *container_args(str(output), "lossless"),
        str(output),
    ], check=True)
    require_frames(ffmpeg, output, length, "MiniMax H3 grayscale control")


def run_colorization(
    args, source: Path, plan: list[dict[str, int]], shot_references: list[list[dict[str, Any]]],
    ffmpeg: str, width: int, height: int, fps: float, shot_segments: dict[int, Path],
) -> list[Path]:
    if len(shot_segments) == len(plan):
        return [shot_segments[index] for index in range(len(plan))]

    comfy_dir = resolve_path(args.comfy_dir)
    output_root = resolve_path(args.comfy_output_root) if args.comfy_output_root else comfy_dir / "output"
    wait_for_comfy(args.comfy_url, poll_seconds=args.poll_seconds)
    ensure_node_types(args.comfy_url, REQUIRED_NODES, "MiniMax H3 colourization", comfy_dir)
    ensure_h3_color_models(comfy_dir, args.method, args.h3_license_confirmed)

    fingerprint = file_fingerprint(source)
    subfolder = f"arp_colorize/{args.method}/{fingerprint['sha256'][:16]}"
    work = ROOT / ".cache" / "colorized_chunks" / args.method / f"{safe_stem(source.name)}_{fingerprint['sha256'][:12]}"
    work.mkdir(parents=True, exist_ok=True)
    settings = settings_signature(args.method)
    chunk_size = SETTINGS.chunk_frames_for(width, height)
    segments = []

    for shot, (item, references) in enumerate(zip(plan, shot_references, strict=True)):
        if shot in shot_segments:
            segments.append(shot_segments[shot])
            continue
        start, end = item["start"], item["end"]
        anchors = {
            ref["selected_frame"]: ref["path"]
            for ref in reversed(references)
            if ref["selected_frame"] is not None and start <= ref["selected_frame"] < end
        }
        if not anchors and references:
            anchors[(start + end) // 2] = references[0]["path"]
        chunks = shot_chunks(start, end, chunk_size, OVERLAP)
        anchor = anchor_chunk(chunks, list(anchors))
        segment = work / f"shot_{shot:04d}_{start:06d}_{end:06d}.mkv"
        renders = [work / f"{segment.stem}_{first:06d}_{last:06d}.mkv" for first, last in chunks]
        print(f"MiniMax H3 shot {shot + 1}/{len(plan)}: frames {start}-{end}, {len(chunks)} chunk(s)", flush=True)

        for index in processing_order(len(chunks), anchor):
            first, last = chunks[index]
            frames = last - first
            local_guides = {frame - first: path for frame, path in anchors.items() if first <= frame < last}
            if not local_guides and index != anchor:
                neighbor = index - 1 if index > anchor else index + 1
                neighbor_first = chunks[neighbor][0]
                overlap_frame = first if index > anchor else last - 1
                local_guides[overlap_frame - first] = extract_frame(
                    ffmpeg, renders[neighbor], overlap_frame - neighbor_first, work / f"{renders[neighbor].stem}_f{overlap_frame}.png",
                )
            render = renders[index]
            seed = SEED + first
            signature = {
                "settings": settings, "source": fingerprint, "range": [first, last],
                "width": width, "height": height, "fps": fps, "seed": seed,
                "profile": args.intermediate_profile,
                "guides": [[frame, file_fingerprint(path)] for frame, path in sorted(local_guides.items())],
            }
            if not args.force and resumable_output(render, signature, width=width, height=height):
                print(f"Reuse MiniMax H3 chunk {index + 1}/{len(chunks)} of shot {shot + 1}: {render.name}", flush=True)
                continue
            length = SETTINGS.valid_length(frames)
            control = work / f"gray_{first:06d}_{last:06d}.mkv"
            prepare_control(ffmpeg, source, control, first, last, length, fps)
            control_name = copy_to_comfy_input(control, comfy_dir, subfolder)
            guides = {
                frame: copy_guide_image_to_comfy_input(path, comfy_dir, width, height)
                for frame, path in local_guides.items()
            }
            prefix = f"{subfolder}/{render.stem}"
            prompt = build_prompt(control_name, guides, args.method, width, height, length, fps, seed, prefix)
            prompt_id = queue_prompt(args.comfy_url, prompt)
            print(f"Queued ComfyUI prompt: {prompt_id}", flush=True)
            history = wait_for_prompt(args.comfy_url, prompt_id, args.poll_seconds)
            saved = {"outputs": {H3_OUTPUT_NODE_ID: history.get("outputs", {}).get(H3_OUTPUT_NODE_ID, {})}}
            produced = newest_output(
                extract_output_files(saved, output_root), {".mkv", ".mp4", ".mov", ".webm"}, "MiniMax H3 colorized video",
            )
            if count_video_packets(ffmpeg, produced) < frames:
                raise RuntimeError(f"MiniMax H3 returned fewer than {frames} frames for shot {shot + 1}.")
            normalize_chunk(ffmpeg, produced, render, width, height, fps, frames, args.intermediate_profile)
            require_frames(ffmpeg, render, frames, "MiniMax H3 colorized chunk")
            write_signature(render, signature)

        segment_signature = {"settings": settings, "ranges": chunks, "chunks": [file_fingerprint(path) for path in renders]}
        if args.force or not resumable_output(segment, segment_signature, width=width, height=height):
            assemble_shot(ffmpeg, chunks, renders, segment, width, height, fps, OVERLAP, args.intermediate_profile)
            require_frames(ffmpeg, segment, end - start, "MiniMax H3 colorized shot")
            write_signature(segment, segment_signature)
        segments.append(segment)

    return segments

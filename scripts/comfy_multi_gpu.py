"""Optional ComfyUI-MultiGPU weight offload for standard diffusion loaders."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

ALLOCATION_ENV = "ARP_COMFY_GPU_ALLOCATION"
NODE_PACK_URL = "https://github.com/pollockjj/ComfyUI-MultiGPU"
DIFFUSION_LOADERS = {
    "UNETLoader": "UNETLoaderDisTorch2MultiGPU",
    "UnetLoaderGGUF": "UnetLoaderGGUFDisTorch2MultiGPU",
    "UnetLoaderGGUFAdvanced": "UnetLoaderGGUFAdvancedDisTorch2MultiGPU",
}


def parse_allocation(value: str) -> tuple[str, str]:
    """Return the first CUDA device and a canonical DisTorch2 weight distribution."""
    text = value.strip().lower()
    if not text:
        return "", ""

    devices: dict[str, Decimal] = {}
    for entry in text.split(";"):
        match = re.fullmatch(r"\s*(cuda:(?:0|[1-9][0-9]*)|cpu)\s*,\s*([0-9]{1,3}(?:\.[0-9]{1,4})?)%\s*", entry)
        if not match:
            raise ValueError("Enter allocations as cuda:0,50%;cuda:1,50% (blank disables multi-GPU).")
        device, percent = match.groups()
        if device in devices or Decimal(percent) <= 0:
            raise ValueError("Give each GPU or CPU entry one positive weight allocation.")
        devices[device] = Decimal(percent)
    gpu_devices = [device for device in devices if device.startswith("cuda:")]
    if len(gpu_devices) < 2 or sum(devices.values()) != 100:
        raise ValueError("Use at least two CUDA GPUs and weight percentages that add to 100.")
    allocation = ";".join(f"{device},{percent:f}%" for device, percent in devices.items())
    return gpu_devices[0], allocation


def apply_weight_allocation(
    prompt: dict[str, Any], compute_device: str, allocation: str,
) -> tuple[dict[str, Any], set[str]]:
    """Rewrite only loader nodes that DisTorch2 supports; leave other workflows alone."""
    patched = dict(prompt)
    required = set()
    for node_id, node in prompt.items():
        loader = DIFFUSION_LOADERS.get(node["class_type"])
        if loader is None:
            continue
        required.add(loader)
        inputs = {
            **node["inputs"],
            "compute_device": compute_device,
            "virtual_vram_gb": 0.0,
            "donor_device": "cpu",
            "expert_mode_allocations": allocation,
            "eject_models": False,
        }
        patched[node_id] = {**node, "class_type": loader, "inputs": inputs}
    return patched, required

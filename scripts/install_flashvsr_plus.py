"""Install FlashVSR+ for the upscale stage into tools/flashvsr_plus.

FlashVSR+ (OpenImagingLab, Apache-2.0) needs torch 2.5-2.7 and Python 3.10, so it gets its own
virtual environment rather than sharing ARP's or ComfyUI's. On Windows its Triton attention
kernel runs on triton-windows; no CUDA compiler is needed.

    .venv\\Scripts\\python.exe scripts\\install_flashvsr_plus.py [--modes base turbo]

Needs git and uv (https://docs.astral.sh/uv/) on PATH; uv fetches Python 3.10 itself.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tools" / "flashvsr_plus"
REPO = "https://github.com/OpenImagingLab/FlashVSR_Plus.git"
# Pinned so an upstream change cannot alter half-rendered films; bump deliberately.
COMMIT = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
WEIGHTS_REPO = "ruchangyao/FlashVSR_plus"
WEIGHTS_REVISION = "46b79520946ac67dec94d1566490690953c7debc"
TORCH = ["torch==2.7.1", "torchvision==0.22.1"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=["base", "turbo"], default=["base", "turbo"], help="Presets whose weights to download (about 6.8 GB each).")
    args = parser.parse_args()
    for tool in ("git", "uv"):
        if not shutil.which(tool):
            print(f"{tool} is not on PATH.", file=sys.stderr)
            return 2
    if not (TARGET / ".git").exists():
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", REPO, str(TARGET)])
    run(["git", "-C", str(TARGET), "checkout", "--quiet", COMMIT])
    python = TARGET / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.exists():
        run(["uv", "venv", "--python", "3.10", str(TARGET / ".venv")])
    pip = ["uv", "pip", "install", "--python", str(python)]
    run([*pip, *TORCH, "--index-url", TORCH_INDEX])
    triton = "triton-windows<3.4" if sys.platform == "win32" else "triton<3.4"
    run([*pip, triton, "-r", str(TARGET / "requirements.txt")])
    run([*pip, "--no-deps", "-e", str(TARGET), "-e", str(TARGET / "operators" / "flashvsr_attn")])
    patterns = ["TCDecoder.ckpt", "config.json", *[f"{mode}/*" for mode in args.modes]]
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        WEIGHTS_REPO, WEIGHTS_REVISION, str(TARGET / "ckpts"), *patterns,
    ])
    run([
        str(python), "-c",
        "import torch, triton, flashvsr_attn, inference; from inference.hardware import detect_hardware, select_kernels; "
        "print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.cuda.is_available()); "
        "print('attention:', select_kernels(detect_hardware()))",
    ], cwd=TARGET)
    print("FlashVSR+ is installed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

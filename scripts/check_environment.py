"""Check the GPU and paths required by the Wan reproduction runner."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.nn.attention.flex_attention import flex_attention  # noqa: F401

try:
    import triton
except ImportError:
    triton = None


ROOT = Path(__file__).resolve().parents[1]
wan_repo = Path(os.environ.get("WAN_REPO", ROOT / "Wan2.1"))
ckpt_dir = Path(os.environ.get("CKPT_DIR", ROOT / "models/Wan2.1-T2V-1.3B"))

print(f"Python/Torch: {torch.__version__}, CUDA runtime: {torch.version.cuda}")
print(f"Triton: {getattr(triton, '__version__', 'unavailable')}")
print(f"TorchInductor compile threads: {os.environ.get('TORCHINDUCTOR_COMPILE_THREADS', 'auto')}")
print(f"Wan generate.py: {wan_repo / 'generate.py'} ({(wan_repo / 'generate.py').is_file()})")
print(f"Model directory: {ckpt_dir} ({ckpt_dir.is_dir()})")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    capability = torch.cuda.get_device_capability(0)
    print(f"Compute capability: {capability}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    if capability[0] >= 12:
        if triton is None or tuple(
                int(part) for part in triton.__version__.split(".")[:2]) < (3, 5):
            raise SystemExit(
                "Blackwell requires Triton >= 3.5; use the dedicated "
                "STA-Blackwell environment.")

if not (wan_repo / "generate.py").is_file():
    raise SystemExit("Missing official Wan2.1/generate.py; set WAN_REPO.")
if not ckpt_dir.is_dir():
    raise SystemExit("Missing model directory; set CKPT_DIR.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("A CUDA GPU with BF16 support is required for generation.")

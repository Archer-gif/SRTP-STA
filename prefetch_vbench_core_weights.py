"""Fetch two official-compatible VBench checkpoints from their authors' HF mirrors.

These mirrors contain the same named RAFT and MUSIQ weights needed by the
pinned VBench implementation. Verify complete SHA256 before installation.
Other VBench dimensions still need their own pretrained weights.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import requests


WEIGHTS = (
    ("raft_model/models/raft-things.pth",
     "https://huggingface.co/RaphaelLiu/EvalCrafter-Models/resolve/main/RAFT/models/raft-things.pth",
     "fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1"),
    ("pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
     "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_spaq_ckpt-358bb6af.pth",
     "358bb6af275e28ea56821d44fb55c6cb83645db11f394d3ad65b2d149965ab50"),
)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/vbench")
    args = parser.parse_args()
    for name, url, expected in WEIGHTS:
        target = args.cache / name
        if target.is_file() and digest(target) == expected:
            print(f"verified existing {target}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        start = part.stat().st_size if part.is_file() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        with requests.get(url, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            resumed = start and response.status_code == 206
            with part.open("ab" if resumed else "wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)
        actual = digest(part)
        if actual != expected:
            raise RuntimeError(f"checkpoint SHA256 mismatch for {name}: {actual}")
        part.replace(target)
        print(f"verified downloaded {target}", flush=True)


if __name__ == "__main__":
    main()

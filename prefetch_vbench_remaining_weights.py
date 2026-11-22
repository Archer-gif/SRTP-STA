"""Resume and verify VBench checkpoint downloads from their HF repositories."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import requests


WEIGHTS = (
    ("amt_model/amt-s.pth", "lalala125/AMT", "amt-s.pth", "models"),
    ("grit_model/grit_b_densecap_objectdet.pth", "OpenGVLab/VBench_Used_Models",
     "grit_b_densecap_objectdet.pth", "models"),
    ("umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth",
     "OpenGVLab/VBench_Used_Models", "l16_ptk710_ftk710_ftk400_f16_res224.pth",
     "models"),
    ("ViCLIP/ViClip-InternVid-10M-FLT.pth", "OpenGVLab/VBench_Used_Models",
     "ViClip-InternVid-10M-FLT.pth", "models"),
    ("caption_model/tag2text_swin_14m.pth", "xinyu1205/recognize-anything",
     "tag2text_swin_14m.pth", "spaces"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_metadata(repo: str, filename: str, kind: str) -> tuple[int, str]:
    url = f"https://huggingface.co/api/{kind}/{repo}/tree/main?expand=true"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    item = next(item for item in response.json() if item.get("path") == filename)
    return item["size"], item["lfs"]["oid"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/vbench")
    parser.add_argument("--only", action="append", help="checkpoint filename to fetch")
    args = parser.parse_args()
    selected = [item for item in WEIGHTS if not args.only or item[2] in args.only]
    for relative, repo, filename, kind in selected:
        size, expected = checkpoint_metadata(repo, filename, kind)
        target = args.cache / relative
        if target.is_file() and target.stat().st_size == size and sha256(target) == expected:
            print(f"verified existing {target}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        prefix = "spaces/" if kind == "spaces" else ""
        url = f"https://huggingface.co/{prefix}{repo}/resolve/main/{filename}"
        for attempt in range(100):
            start = part.stat().st_size if part.is_file() else 0
            if start == size:
                break
            headers = {"Range": f"bytes={start}-"} if start else {}
            print(f"downloading {filename}: {size} bytes, resuming at {start}", flush=True)
            try:
                with requests.get(url, headers=headers, stream=True, timeout=120) as response:
                    response.raise_for_status()
                    resumed = start and response.status_code == 206
                    with part.open("ab" if resumed else "wb") as file:
                        for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                            if chunk:
                                file.write(chunk)
            except requests.RequestException as error:
                print(f"temporary transfer error: {error}; retry {attempt + 1}",
                      flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f"too many transfer interruptions for {filename}")
        if part.stat().st_size != size or sha256(part) != expected:
            raise RuntimeError(f"checkpoint integrity check failed for {filename}")
        part.replace(target)
        print(f"verified downloaded {target}", flush=True)


if __name__ == "__main__":
    main()

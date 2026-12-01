"""Convert Apple SHARP's sharp_2572gikvuh.pt into a stripped safetensors checkpoint.

Drops ~187 MB of unused training-only parameters (ViT ImageNet classification heads and
depth_alignment UNet) and optionally casts to fp16 (~1.31 GB vs 2.81 GB original .pt).

Usage:
    python scripts/convert.py --input sharp_2572gikvuh.pt --output sharp_fp16.safetensors --dtype fp16
"""

from __future__ import annotations

import argparse
import os

import torch
from safetensors.torch import save_file

IGNORED_PREFIXES = ("depth_alignment.",)
IGNORED_SUFFIXES = (".head.weight", ".head.bias")


def main():
    ap = argparse.ArgumentParser(description="Convert sharp_2572gikvuh.pt to stripped safetensors.")
    ap.add_argument("--input", "-i", required=True, help="Path to sharp_2572gikvuh.pt")
    ap.add_argument("--output", "-o", required=True, help="Output .safetensors path")
    ap.add_argument("--dtype", choices=["fp16", "fp32", "bf16"], default="fp16")
    args = ap.parse_args()

    dt = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    sd = torch.load(args.input, map_location="cpu", weights_only=True)

    out: dict[str, torch.Tensor] = {}
    dropped = 0
    for k, v in sd.items():
        if k.startswith(IGNORED_PREFIXES) or k.endswith(IGNORED_SUFFIXES):
            dropped += 1
            continue
        out[k] = v.to(dtype=dt).contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_file(out, args.output, metadata={"format": "pt", "source": "apple-aiml-research/ml-sharp", "dtype": args.dtype})
    sz_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Wrote {args.output} ({len(out)} tensors, dropped {dropped} unused, {sz_mb:.1f} MB, dtype={args.dtype})")


if __name__ == "__main__":
    main()

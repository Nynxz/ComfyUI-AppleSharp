"""Numerical parity test: native ComfyUI-AppleSharp vs Apple's reference ml-sharp.

Run with ComfyUI's Python environment:
    <comfy>/.venv/bin/python tests/parity.py --comfy <ComfyUI> --ref <ml-sharp> --ckpt <sharp_2572gikvuh.pt> --image <image>
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _compare_tensors(name: str, a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    diff = (a.float().cpu() - b.float().cpu()).abs()
    return float(diff.mean()), float(diff.max())


def _compare_quats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    # Quaternions q and -q represent the same rotation, and covariance axes can flip sign
    # so compare reconstructed 3x3 covariance matrices instead of raw quaternion signs.
    return float("nan"), float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(args.ref, "src"))
    sys.path.insert(0, pack_root)
    sys.path.insert(0, args.comfy)

    import types

    # Reference ml-sharp imports plyfile/gsplat/pillow_heif at module top-level even when only running model inference.
    for stub in ("plyfile", "gsplat", "pillow_heif", "click", "imageio", "imageio.v2", "matplotlib", "matplotlib.pyplot"):
        if stub not in sys.modules:
            m = types.ModuleType(stub)
            m.PlyData = m.PlyElement = object  # type: ignore[attr-defined]
            sys.modules[stub] = m

    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.gaussians import compose_covariance_matrices, unproject_gaussians as ref_unproject

    from apple_sharp.loader import _filter_state_dict, focal_length_mm_to_px
    from apple_sharp.model import SharpPredictor, rotation_matrices_from_quaternions, unproject_gaussians

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_np = np.asarray(Image.open(args.image).convert("RGB"))
    H, W = img_np.shape[:2]
    f_px = focal_length_mm_to_px(W, H, 30.0)
    print(f"Image: {W}x{H}, f_px={f_px:.2f}, device={device}")

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)

    # 1. Reference ml-sharp (fp32)
    ref_model = create_predictor(PredictorParams())
    ref_model.load_state_dict(sd)
    ref_model.eval().to(device)
    img_pt = torch.from_numpy(img_np.copy()).float().to(device).permute(2, 0, 1).unsqueeze(0) / 255.0
    img_1536 = F.interpolate(img_pt, size=(1536, 1536), mode="bilinear", align_corners=True)
    disp_factor = torch.tensor([f_px / W], device=device, dtype=torch.float32)
    intrinsics = torch.tensor([[f_px, 0, W / 2, 0], [0, f_px, H / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float32, device=device)
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= 1536 / W
    intrinsics_resized[1] *= 1536 / H

    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.time()
        ref_ndc = ref_model(img_1536, disp_factor)
        torch.cuda.synchronize()
        t_ref_net = time.time() - t0
        t1 = time.time()
        ref_g = ref_unproject(ref_ndc, torch.eye(4, device=device), intrinsics_resized, (1536, 1536))
        torch.cuda.synchronize()
        t_ref_unproj = time.time() - t1
    print(f"Reference (fp32, CPU SVD): net={t_ref_net:.3f}s, unproject={t_ref_unproj:.3f}s, total={t_ref_net + t_ref_unproj:.3f}s, gaussians={ref_g.mean_vectors.shape[1]:,}")

    ref_cov = compose_covariance_matrices(ref_g.quaternions, ref_g.singular_values).float().cpu()
    del ref_model
    torch.cuda.empty_cache()

    # Check opacity distribution of SHARP output
    opa = ref_g.opacities[0].cpu()
    for thr in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1):
        frac = float((opa >= thr).float().mean())
        print(f"  opacity >= {thr:5.3f}: {frac * 100:5.1f}% ({int((opa >= thr).sum()):,})")

    # 2. Native SharpPredictor across fp32, fp16, bf16
    filtered_sd = _filter_state_dict(sd)
    img_pt = torch.from_numpy(img_np.copy()).float().to(device).permute(2, 0, 1).unsqueeze(0) / 255.0
    img_1536 = F.interpolate(img_pt, size=(1536, 1536), mode="bilinear", align_corners=True)
    disp_factor = torch.tensor([f_px / W], device=device, dtype=torch.float32)

    for label, dt in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        nat = SharpPredictor()
        missing, unexpected = nat.load_state_dict(filtered_sd, strict=False)
        assert not missing and not unexpected, f"key mismatch: missing={missing}, unexpected={unexpected}"
        nat.eval().to(device=device, dtype=dt)

        # Warmup + timed run
        with torch.inference_mode():
            _ = nat(img_1536, disp_factor)
            torch.cuda.synchronize()
            t0 = time.time()
            g_ndc, _ = nat(img_1536, disp_factor)
            torch.cuda.synchronize()
            t_net = time.time() - t0
            t1 = time.time()
            nat_g = unproject_gaussians(g_ndc, f_px=f_px, image_width=W, image_height=H)
            torch.cuda.synchronize()
            t_unproj = time.time() - t1

        # Compare reconstructed 3D covariances (invariant to eigenvector sign/ordering)
        R = rotation_matrices_from_quaternions(nat_g.quaternions)
        S = R * nat_g.singular_values[..., None, :]
        nat_cov = (S @ S.transpose(-1, -2)).float().cpu()

        print(f"\nNative ({label}): net={t_net:.3f}s, unproject={t_unproj:.3f}s, total={t_net + t_unproj:.3f}s")
        for name, a, b in [
            ("means     ", nat_g.mean_vectors, ref_g.mean_vectors),
            ("scales    ", nat_g.singular_values, ref_g.singular_values),
            ("cov3d     ", nat_cov, ref_cov),
            ("colors_lin", nat_g.colors, ref_g.colors),
            ("opacities ", nat_g.opacities, ref_g.opacities),
        ]:
            mae, mx = _compare_tensors(name, a, b)
            print(f"  {name}: MAE={mae:.3e}, max={mx:.3e}")

        del nat
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

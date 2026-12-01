"""Headless end-to-end GPU test of ComfyUI-AppleSharp V3 nodes with stock ComfyUI Render Splat.

Usage:
    <comfy>/.venv/bin/python tests/e2e.py --comfy <ComfyUI> --ckpt <sharp_fp16.safetensors> --image <photo.jpg> --out <dir>
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps


def _save_img(t: torch.Tensor, path: str) -> None:
    arr = (t.float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--preset", default="polaroid_shake")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32", "bf16"])
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, args.comfy)
    sys.path.insert(0, os.path.dirname(pack_root))
    sys.argv = [sys.argv[0]]

    import server

    class _DummySrv:
        def __getattr__(self, _n):
            return lambda *a, **k: None

    server.PromptServer.instance = _DummySrv()

    import comfy.model_management
    import comfy_extras.nodes_gaussian_splat as stock_splat

    pack = importlib.import_module(os.path.basename(pack_root))
    ext = asyncio.run(pack.comfy_entrypoint())
    node_list = asyncio.run(ext.get_node_list())
    node_ids = [n.define_schema().node_id for n in node_list]
    print("Registered V3 nodes:", node_ids)
    assert node_ids == ["AppleSharp_LoadModel", "AppleSharp_PredictSplat", "AppleSharp_CameraTrajectory"]

    LoadSharpModel = pack.apple_sharp.nodes.LoadSharpModel
    SharpPredictSplat = pack.apple_sharp.nodes.SharpPredictSplat
    CameraTrajectory = pack.apple_sharp.nodes.CameraTrajectory

    os.makedirs(args.out, exist_ok=True)
    pil = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    image = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)[None]

    with torch.inference_mode():
        t0 = time.time()
        (sharp_model,) = LoadSharpModel.execute(args.ckpt, dtype=args.dtype).args
        print(f"Loaded SHARP model in {time.time() - t0:.2f}s (dtype={sharp_model.dtype})")

        t0 = time.time()
        splat, cam_in, depth_img, rw, rh = SharpPredictSplat.execute(
            sharp_model, image, focal_length_mm=30.0, min_opacity=0.0
        ).args
        torch.cuda.synchronize()
        print(f"Predicted {splat.positions.shape[1]:,} gaussians in {time.time() - t0:.2f}s (render size {rw}x{rh})")
        _save_img(depth_img[0], os.path.join(args.out, "depth.png"))

        # Render input view via stock ComfyUI RenderSplat
        view_imgs, view_masks = stock_splat.RenderSplat.execute(
            splat, rw, rh, 1, 1.0, 1.0, 0.0, 0.0, "#000000", "color", camera_info=cam_in
        ).args
        gt_resized = torch.nn.functional.interpolate(
            image.permute(0, 3, 1, 2), size=(rh, rw), mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)
        mae = float((view_imgs[0].float().cpu() - gt_resized).abs().mean())
        print(f"Stock RenderSplat input view {rw}x{rh}: MAE={mae:.4f}, mask_mean={float(view_masks[0].mean()):.4f}")
        _save_img(torch.cat((gt_resized, view_imgs[0].float().cpu()), dim=0), os.path.join(args.out, "input_vs_render.png"))

        # Test preset mode
        cams, focus_depth = CameraTrajectory.execute(
            mode={"mode": "preset", "preset": args.preset, "amplitude": 1.0, "cycles": 1.0, "zoom": 1.0, "roll_degrees": 0.0},
            frames=args.frames,
            camera_info=cam_in,
            splat=splat,
            reference_image=image,
        ).args
        print(f"Preset '{args.preset}': {len(cams)} cameras, focus_depth={focus_depth:.2f}m")

        # Test custom mode (without saving to disk)
        custom_cams, _ = CameraTrajectory.execute(
            mode={
                "mode": "custom",
                "x_amplitude": 0.8,
                "y_amplitude": 0.2,
                "z_amplitude": 0.3,
                "x_cycles": 1.0,
                "y_cycles": 2.0,
                "z_cycles": 1.0,
                "x_phase_deg": 0.0,
                "y_phase_deg": 45.0,
                "z_phase_deg": -90.0,
                "z_unipolar": True,
                "wave": "sine",
                "roll_amplitude": 1.5,
                "roll_cycles": 1.0,
                "zoom_start": 1.04,
                "zoom_end": 1.10,
                "dolly_compensate": False,
                "loop": True,
                "save_preset_name": "",
            },
            frames=8,
            camera_info=cam_in,
            splat=splat,
            reference_image=image,
        ).args
        assert len(custom_cams) == 8

        # Render full trajectory via stock ComfyUI RenderSplat (frames=1 -> 1 frame per camera in list)
        t0 = time.time()
        anim_imgs, _ = stock_splat.RenderSplat.execute(
            splat, rw, rh, 1, 1.0, 1.0, 0.0, 0.0, "#000000", "color", camera_info=cams
        ).args
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"Stock RenderSplat rendered {anim_imgs.shape[0]} frames at {rw}x{rh} in {dt:.2f}s ({dt / len(cams):.3f}s/frame)")

        pil_frames = [
            Image.fromarray((anim_imgs[i].float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            for i in range(anim_imgs.shape[0])
        ]
        gif_path = os.path.join(args.out, f"{args.preset}.gif")
        pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=42, loop=0)
        print(f"Saved {gif_path}")

        (file_spz,) = stock_splat.SplatToFile3D.execute(splat, "spz").args
        print(f"Stock SplatToFile3D (.spz) OK ({len(file_spz.get_bytes()) / (1024 * 1024):.1f} MB)")

        comfy.model_management.unload_all_models()
        print("E2E PASSED!")


if __name__ == "__main__":
    main()

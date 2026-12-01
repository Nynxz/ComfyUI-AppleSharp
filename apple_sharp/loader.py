"""ComfyUI model loading, ModelPatcher wrapping, and SHARP inference pipeline."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
from comfy_api.latest import Types

from .model import SH_C0, SharpPredictor, linear_to_srgb, unproject_gaussians

logger = logging.getLogger("AppleSharp")

_IGNORED_SUFFIXES = (".head.weight", ".head.bias")
_IGNORED_PREFIXES = ("depth_alignment.",)


def list_sharp_models() -> list[str]:
    """List model files in ComfyUI's built-in models/geometry_estimation folder."""
    return folder_paths.get_filename_list("geometry_estimation")


def resolve_checkpoint_path(model_name: str) -> str:
    """Resolve a geometry_estimation filename (or direct path for CLI/tests)."""
    if os.path.isfile(model_name):
        return model_name
    return folder_paths.get_full_path_or_raise("geometry_estimation", model_name)


def _filter_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop unused training-only weights (depth_alignment UNet and ViT ImageNet classification heads)."""
    return {
        k: v
        for k, v in sd.items()
        if not (k.startswith(_IGNORED_PREFIXES) or k.endswith(_IGNORED_SUFFIXES))
    }


def _resolve_dtype(dtype_choice: str, device: torch.device) -> torch.dtype:
    if dtype_choice == "fp32":
        return torch.float32
    if dtype_choice == "fp16":
        return torch.float16
    if dtype_choice == "bf16":
        return torch.bfloat16
    # auto: fp16 on GPU (10x tighter parity than bf16 at the same speed, ~1.3 GB VRAM), fp32 on CPU
    if comfy.model_management.is_device_cpu(device):
        return torch.float32
    if comfy.model_management.should_use_fp16(device):
        return torch.float16
    return torch.float32


def focal_length_mm_to_px(width: int, height: int, f_mm: float = 30.0) -> float:
    """Convert 35mm-equivalent focal length (mm) to focal length in pixels (SHARP convention)."""
    return float(f_mm) * math.hypot(float(width), float(height)) / math.hypot(36.0, 24.0)


def focal_length_px_to_fov_deg(width: int, height: int, f_px: float) -> float:
    """Convert SHARP pixel focal length to ComfyUI RenderSplat FOV (degrees over the smaller axis)."""
    return math.degrees(2.0 * math.atan((min(width, height) * 0.5) / float(f_px)))


class SharpModel:
    """ComfyUI ModelPatcher-backed wrapper around SharpPredictor."""

    def __init__(self, checkpoint_path: str, dtype: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.load_device = comfy.model_management.get_torch_device()
        self.offload_device = comfy.model_management.unet_offload_device()
        self.dtype = _resolve_dtype(dtype, self.load_device)

        logger.info("Loading Apple SHARP model from %s (dtype=%s)", checkpoint_path, self.dtype)
        raw_sd = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
        sd = _filter_state_dict(raw_sd)
        del raw_sd

        model = SharpPredictor(dtype=self.dtype, device=self.offload_device, operations=comfy.ops.manual_cast)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=False)
        del sd
        if missing:
            raise RuntimeError(f"Apple SHARP checkpoint is missing required keys: {missing[:10]}")
        if unexpected:
            logger.debug("Ignored %d unexpected keys in SHARP checkpoint (e.g. %s)", len(unexpected), unexpected[:5])

        model.eval().to(device=self.offload_device, dtype=self.dtype)
        self.model = model
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.model,
            load_device=self.load_device,
            offload_device=self.offload_device,
        )

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        focal_length_mm: float = 30.0,
        min_opacity: float = 0.0,
    ) -> dict[str, Any]:
        """Run SHARP on a ComfyUI IMAGE tensor (B, H, W, 3) in [0, 1] sRGB.

        Returns dict with:
            splat: Types.SPLAT (native ComfyUI splat, sRGB SH degree-0, OpenCV/3DGS frame)
            depth: (B, H, W, 3) normalized disparity preview IMAGE on CPU
            focal_length_px: float
            fov_deg: float
            width: int
            height: int
        """
        # Reserve headroom for 1536x1536 activations (~3 GB) so ComfyUI's memory manager
        # cleanly evicts upstream diffusion models (Flux / SDXL / Qwen-Image) if needed.
        comfy.model_management.load_models_gpu([self.patcher], memory_required=3 * 1024 * 1024 * 1024)
        device = self.load_device

        B, H, W, _ = image.shape
        f_px = focal_length_mm_to_px(W, H, focal_length_mm)
        fov_deg = focal_length_px_to_fov_deg(W, H, f_px)
        disparity_factor = torch.tensor([f_px / float(W)], device=device, dtype=torch.float32)

        pos_list, scl_list, rot_list, opa_list, sh_list, depth_list = [], [], [], [], [], []
        pbar = comfy.utils.ProgressBar(B) if B > 1 else None

        for i in range(B):
            comfy.model_management.throw_exception_if_processing_interrupted()
            img_chw = image[i, :, :, :3].to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            img_1536 = F.interpolate(
                img_chw,
                size=(SharpPredictor.INTERNAL_RES, SharpPredictor.INTERNAL_RES),
                mode="bilinear",
                align_corners=True,
            )

            gaussians_ndc, monodepth = self.model(img_1536, disparity_factor, compute_dtype=self.dtype)
            gaussians = unproject_gaussians(gaussians_ndc, f_px=f_px, image_width=W, image_height=H)

            pos = gaussians.mean_vectors[0]      # (N, 3)
            scl = gaussians.singular_values[0]   # (N, 3)
            rot = gaussians.quaternions[0]       # (N, 4) wxyz
            opa = gaussians.opacities[0]         # (N,)
            col_srgb = linear_to_srgb(gaussians.colors[0].clamp(0.0, 1.0)).clamp(0.0, 1.0)

            if min_opacity > 0.0:
                keep = opa >= min_opacity
                if bool(keep.any()):
                    pos, scl, rot, opa, col_srgb = pos[keep], scl[keep], rot[keep], opa[keep], col_srgb[keep]

            # Display sRGB -> degree-0 SH (N, 1, 3) matching ComfyUI RenderSplat & SplatToFile3D
            sh = ((col_srgb - 0.5) / SH_C0).unsqueeze(1)

            pos_list.append(pos.cpu())
            scl_list.append(scl.cpu())
            rot_list.append(rot.cpu())
            opa_list.append(opa.unsqueeze(-1).cpu())
            sh_list.append(sh.cpu())

            # Foreground disparity map resized to input resolution for optional preview
            disp_vis = 1.0 / monodepth[0:1, 0:1].clamp_min(1e-4)
            disp_vis = F.interpolate(disp_vis, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            sub = disp_vis.reshape(-1)[:: max(1, disp_vis.numel() // 65536)]
            lo, hi = torch.quantile(sub, 0.01), torch.quantile(sub, 0.99)
            disp_norm = ((disp_vis - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
            depth_list.append(disp_norm[:, :, None].expand(H, W, 3).cpu())

            if pbar is not None:
                pbar.update(1)

        lengths = [p.shape[0] for p in pos_list]
        n_max = max(lengths)
        uniform = len(set(lengths)) == 1

        def _pack(items: list[torch.Tensor]) -> torch.Tensor:
            if uniform:
                return torch.stack(items, dim=0)
            return torch.stack(
                [F.pad(t, (0,) * (2 * (t.ndim - 1)) + (0, n_max - t.shape[0])) for t in items],
                dim=0,
            )

        counts = None if uniform else torch.tensor(lengths, dtype=torch.int64)
        splat = Types.SPLAT(_pack(pos_list), _pack(scl_list), _pack(rot_list), _pack(opa_list), _pack(sh_list), counts=counts)
        depth_img = torch.stack(depth_list, dim=0)

        return {
            "splat": splat,
            "depth": depth_img,
            "focal_length_px": f_px,
            "fov_deg": fov_deg,
            "width": W,
            "height": H,
        }

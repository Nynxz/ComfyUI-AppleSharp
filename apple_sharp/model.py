"""Native pure-PyTorch implementation of Apple SHARP (RGBGaussianPredictor).

Architecture mirrors apple-aiml-research/ml-sharp (Copyright (C) 2025 Apple Inc.)
with exact state_dict compatibility for sharp_2572gikvuh.pt and stripped safetensors
checkpoints, native ComfyUI `comfy.ops.manual_cast` layers for low-VRAM offloading
and weight casting, zero third-party dependencies, and fast GPU covariance unprojection.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import comfy.ops as _comfy_ops
except ImportError:
    _comfy_ops = None

from .vit import VisionTransformer

SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))  # 0.28209479177387814


def _default_ops():
    return _comfy_ops.manual_cast if _comfy_ops is not None else nn


class Gaussians3D(NamedTuple):
    """Metric 3D Gaussians in OpenCV / 3DGS frame (+X right, +Y down, +Z forward)."""

    mean_vectors: torch.Tensor      # (B, N, 3)
    singular_values: torch.Tensor   # (B, N, 3) linear scale
    quaternions: torch.Tensor       # (B, N, 4) unit wxyz
    colors: torch.Tensor            # (B, N, 3) linearRGB (before sRGB conversion)
    opacities: torch.Tensor         # (B, N) in [0, 1]


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    threshold = 0.04045
    safe = torch.where(srgb <= threshold, torch.full_like(srgb, threshold), srgb)
    return torch.where(srgb <= threshold, srgb / 12.92, ((safe + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    threshold = 0.0031308
    safe = torch.where(linear <= threshold, torch.full_like(linear, threshold), linear)
    return torch.where(linear <= threshold, linear * 12.92, 1.055 * (safe ** (1.0 / 2.4)) - 0.055)


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1.0 - x))


def inverse_softplus(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp_min(eps)
    s = torch.sigmoid(-x)
    return x + torch.log(1.0 - s / (1.0 - s))


def rotation_matrices_from_quaternions(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (..., 4) wxyz -> rotation matrices (..., 3, 3)."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).reshape(*q.shape[:-1], 3, 3)


def quaternions_from_rotation_matrices(m: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> unit quaternions (..., 4) wxyz (Shepperd's method)."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    m21, m12 = m[..., 2, 1], m[..., 1, 2]
    m02, m20 = m[..., 0, 2], m[..., 2, 0]
    m10, m01 = m[..., 1, 0], m[..., 0, 1]
    q2 = torch.stack(
        (
            1.0 + m00 + m11 + m22,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ),
        dim=-1,
    )
    cand = torch.stack(
        (
            torch.stack((q2[..., 0], m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, q2[..., 1], m10 + m01, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m10 + m01, q2[..., 2], m12 + m21), dim=-1),
            torch.stack((m10 - m01, m02 + m20, m12 + m21, q2[..., 3]), dim=-1),
        ),
        dim=-2,
    )
    sel = q2.argmax(dim=-1)
    q = torch.gather(cand, -2, sel[..., None, None].expand(*sel.shape, 1, 4))[..., 0, :]
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Reusable building blocks (using ComfyUI manual_cast ops)
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    def __init__(self, residual: nn.Module, shortcut: nn.Module | None = None):
        super().__init__()
        self.residual = residual
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.residual(x)
        if self.shortcut is not None:
            x = self.shortcut(x)
        return x + delta


def _residual_block_2d(
    dim_in: int,
    dim_out: int,
    dim_hidden: int,
    norm_groups: int = 8,
    dtype=None,
    device=None,
    operations=None,
) -> ResidualBlock:
    ops = operations or _default_ops()

    def _conv_unit(c_in: int, c_out: int) -> list[nn.Module]:
        return [
            ops.GroupNorm(num_groups=norm_groups, num_channels=c_in, dtype=dtype, device=device),
            nn.ReLU(),
            ops.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, dtype=dtype, device=device),
        ]

    residual = nn.Sequential(*_conv_unit(dim_in, dim_hidden), *_conv_unit(dim_hidden, dim_out))
    shortcut = ops.Conv2d(dim_in, dim_out, 1, dtype=dtype, device=device) if dim_in != dim_out else None
    return ResidualBlock(residual, shortcut)


class FeatureFusionBlock2d(nn.Module):
    def __init__(self, dim_in: int, dim_out: int | None = None, upsample: bool = False, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        dim_out = dim_in if dim_out is None else dim_out
        self.resnet1 = self._resblock(dim_in, dtype, device, ops)
        self.resnet2 = self._resblock(dim_in, dtype, device, ops)
        if upsample:
            self.deconv = ops.ConvTranspose2d(dim_in, dim_in, kernel_size=2, stride=2, padding=0, bias=False, dtype=dtype, device=device)
        else:
            self.deconv = nn.Sequential()
        self.out_conv = ops.Conv2d(dim_in, dim_out, kernel_size=1, stride=1, padding=0, bias=True, dtype=dtype, device=device)

    @staticmethod
    def _resblock(dim: int, dtype, device, ops) -> ResidualBlock:
        return ResidualBlock(
            nn.Sequential(
                nn.ReLU(False),
                ops.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, dtype=dtype, device=device),
                nn.ReLU(False),
                ops.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, dtype=dtype, device=device),
            )
        )

    def forward(self, x0: torch.Tensor, x1: torch.Tensor | None = None) -> torch.Tensor:
        x = x0 if x1 is None else x0 + self.resnet1(x1)
        x = self.resnet2(x)
        x = self.deconv(x)
        return self.out_conv(x)


def _project_upsample_block(
    dim_in: int,
    dim_out: int,
    upsample_layers: int,
    dim_intermediate: int | None = None,
    dtype=None,
    device=None,
    operations=None,
) -> nn.Sequential:
    ops = operations or _default_ops()
    dim_mid = dim_out if dim_intermediate is None else dim_intermediate
    layers: list[nn.Module] = [ops.Conv2d(dim_in, dim_mid, kernel_size=1, stride=1, padding=0, bias=False, dtype=dtype, device=device)]
    for i in range(upsample_layers):
        layers.append(
            ops.ConvTranspose2d(
                dim_mid if i == 0 else dim_out, dim_out, kernel_size=2, stride=2, padding=0, bias=False, dtype=dtype, device=device
            )
        )
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Sliding Pyramid Network (Depth Pro backbone)
# ---------------------------------------------------------------------------


def _split_patches(image: torch.Tensor, overlap_ratio: float, patch_size: int = 384) -> torch.Tensor:
    stride = int(patch_size * (1.0 - overlap_ratio))
    image_size = image.shape[-1]
    steps = int(math.ceil((image_size - patch_size) / stride)) + 1
    patches = []
    for j in range(steps):
        j0 = j * stride
        for i in range(steps):
            i0 = i * stride
            patches.append(image[..., j0 : j0 + patch_size, i0 : i0 + patch_size])
    return torch.cat(patches, dim=0)


def _merge_patches(patches: torch.Tensor, batch_size: int, padding: int = 3) -> torch.Tensor:
    steps = int(math.sqrt(patches.shape[0] // batch_size))
    idx = 0
    rows = []
    for j in range(steps):
        cols = []
        for i in range(steps):
            tile = patches[batch_size * idx : batch_size * (idx + 1)]
            if padding != 0:
                if j != 0:
                    tile = tile[..., padding:, :]
                if i != 0:
                    tile = tile[..., :, padding:]
                if j != steps - 1:
                    tile = tile[..., :-padding, :]
                if i != steps - 1:
                    tile = tile[..., :, :-padding]
            cols.append(tile)
            idx += 1
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


class SlidingPyramidNetwork(nn.Module):
    def __init__(self, dims_encoder: list[int], use_patch_overlap: bool = True, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        self.dims_encoder = list(dims_encoder)
        self.use_patch_overlap = use_patch_overlap
        self.patch_intermediate_features_ids = [5, 11, 17, 23]

        self.patch_encoder = VisionTransformer(
            intermediate_features_ids=self.patch_intermediate_features_ids, dtype=dtype, device=device, operations=ops
        )
        self.image_encoder = VisionTransformer(intermediate_features_ids=None, dtype=dtype, device=device, operations=ops)
        self.patch_size = self.patch_encoder.internal_resolution()  # 384

        base_dim = self.patch_encoder.embed_dim
        lowres_dim = self.image_encoder.embed_dim

        self.upsample_latent0 = _project_upsample_block(base_dim, self.dims_encoder[0], 3, self.dims_encoder[1], dtype, device, ops)
        self.upsample_latent1 = _project_upsample_block(base_dim, self.dims_encoder[1], 2, None, dtype, device, ops)
        self.upsample0 = _project_upsample_block(base_dim, self.dims_encoder[2], 1, None, dtype, device, ops)
        self.upsample1 = _project_upsample_block(base_dim, self.dims_encoder[3], 1, None, dtype, device, ops)
        self.upsample2 = _project_upsample_block(base_dim, self.dims_encoder[4], 1, None, dtype, device, ops)

        self.upsample_lowres = ops.ConvTranspose2d(
            lowres_dim, self.dims_encoder[4], kernel_size=2, stride=2, padding=0, bias=True, dtype=dtype, device=device
        )
        self.fuse_lowres = ops.Conv2d(
            self.dims_encoder[4] * 2, self.dims_encoder[4], kernel_size=1, stride=1, padding=0, bias=True, dtype=dtype, device=device
        )

    def internal_resolution(self) -> int:
        return self.patch_size * 4  # 1536

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        B = x.shape[0]
        x0 = x
        x1 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x2 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)

        if self.use_patch_overlap:
            x0_p = _split_patches(x0, 0.25, self.patch_size)
            x1_p = _split_patches(x1, 0.5, self.patch_size)
            padding = 3
        else:
            x0_p = _split_patches(x0, 0.0, self.patch_size)
            x1_p = _split_patches(x1, 0.0, self.patch_size)
            padding = 0
        x2_p = x2
        n0 = x0_p.shape[0]

        pyramid = torch.cat((x0_p, x1_p, x2_p), dim=0)
        enc_all, inter = self.patch_encoder(pyramid)

        l0 = _merge_patches(self.patch_encoder.reshape_feature(inter[self.patch_intermediate_features_ids[0]])[:n0], B, padding)
        l1 = _merge_patches(self.patch_encoder.reshape_feature(inter[self.patch_intermediate_features_ids[1]])[:n0], B, padding)

        e0, e1, e2 = torch.split(enc_all, [len(x0_p), len(x1_p), len(x2_p)], dim=0)
        f0 = _merge_patches(e0, B, padding)
        f1 = _merge_patches(e1, B, 2 * padding)
        f2 = e2

        lowres, _ = self.image_encoder(x2_p)

        l0 = self.upsample_latent0(l0)
        l1 = self.upsample_latent1(l1)
        f0 = self.upsample0(f0)
        f1 = self.upsample1(f1)
        f2 = self.upsample2(f2)
        lowres = self.upsample_lowres(lowres)
        lowres = self.fuse_lowres(torch.cat((f2, lowres), dim=1))
        return [l0, l1, f0, f1, lowres]


# ---------------------------------------------------------------------------
# Multi-res DPT decoder, Monodepth, Gaussian Decoder, Heads, Initializer, Composer
# ---------------------------------------------------------------------------


class MultiresConvDecoder(nn.Module):
    def __init__(self, dims_encoder: list[int], dims_decoder: list[int], dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        self.dims_encoder = list(dims_encoder)
        self.dims_decoder = list(dims_decoder)
        self.dim_out = self.dims_decoder[0]

        n = len(self.dims_encoder)
        conv0: nn.Module = (
            ops.Conv2d(self.dims_encoder[0], self.dims_decoder[0], kernel_size=1, bias=False, dtype=dtype, device=device)
            if self.dims_encoder[0] != self.dims_decoder[0]
            else nn.Identity()
        )
        convs: list[nn.Module] = [conv0]
        for i in range(1, n):
            convs.append(
                ops.Conv2d(self.dims_encoder[i], self.dims_decoder[i], kernel_size=3, stride=1, padding=1, bias=False, dtype=dtype, device=device)
            )
        self.convs = nn.ModuleList(convs)

        self.fusions = nn.ModuleList(
            [
                FeatureFusionBlock2d(
                    dim_in=self.dims_decoder[i],
                    dim_out=self.dims_decoder[i - 1] if i != 0 else self.dim_out,
                    upsample=(i != 0),
                    dtype=dtype,
                    device=device,
                    operations=ops,
                )
                for i in range(n)
            ]
        )

    def forward(self, encodings: list[torch.Tensor]) -> torch.Tensor:
        features = self.fusions[-1](self.convs[-1](encodings[-1]))
        for i in range(len(encodings) - 2, -1, -1):
            features = self.fusions[i](features, self.convs[i](encodings[i]))
        return features


class MonodepthDPT(nn.Module):
    def __init__(self, num_layers: int = 2, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        dims_decoder = [256, 256, 256, 256, 256]
        dims_encoder = [256, 256, 512, 1024, 1024]
        self.encoder = SlidingPyramidNetwork(dims_encoder=dims_encoder, use_patch_overlap=True, dtype=dtype, device=device, operations=ops)
        self.decoder = MultiresConvDecoder(dims_encoder=dims_encoder, dims_decoder=dims_decoder, dtype=dtype, device=device, operations=ops)
        dim_d = self.decoder.dim_out
        self.head = nn.Sequential(
            ops.Conv2d(dim_d, dim_d // 2, kernel_size=3, stride=1, padding=1, dtype=dtype, device=device),
            ops.ConvTranspose2d(dim_d // 2, dim_d // 2, kernel_size=2, stride=2, padding=0, bias=True, dtype=dtype, device=device),
            ops.Conv2d(dim_d // 2, 32, kernel_size=3, stride=1, padding=1, dtype=dtype, device=device),
            nn.ReLU(True),
            ops.Conv2d(32, num_layers, kernel_size=1, stride=1, padding=0, dtype=dtype, device=device),
            nn.ReLU(),
        )


class MonodepthAdaptor(nn.Module):
    def __init__(self, num_layers: int = 2, dtype=None, device=None, operations=None):
        super().__init__()
        self.monodepth_predictor = MonodepthDPT(num_layers=num_layers, dtype=dtype, device=device, operations=operations)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = image * 2.0 - 1.0
        enc = self.monodepth_predictor.encoder(x)
        dec = self.monodepth_predictor.decoder(enc)
        disp = self.monodepth_predictor.head(dec)
        return disp, enc


class SkipConvBackbone(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, kernel_size: int = 2, stride_out: int = 2, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        padding = (kernel_size - 1) // 2
        self.conv = ops.Conv2d(dim_in, dim_out, kernel_size=kernel_size, stride=stride_out, padding=padding, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class GaussianDecoder(nn.Module):
    def __init__(self, dims_depth_features: list[int], dim_in: int = 5, dim_out: int = 32, stride_out: int = 2, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        dims_decoder = [128, 128, 128, 128, 128]
        self.decoder = MultiresConvDecoder(dims_depth_features, dims_decoder, dtype=dtype, device=device, operations=ops)
        self.image_encoder = SkipConvBackbone(dim_in, self.decoder.dim_out, kernel_size=stride_out, stride_out=stride_out, dtype=dtype, device=device, operations=ops)
        self.fusion = FeatureFusionBlock2d(self.decoder.dim_out, dtype=dtype, device=device, operations=ops)
        self.upsample = nn.Identity()
        self.texture_head = self._make_head(self.decoder.dim_out, dim_out, dtype, device, ops)
        self.geometry_head = self._make_head(self.decoder.dim_out, dim_out, dtype, device, ops)

    @staticmethod
    def _make_head(dim_dec: int, dim_out: int, dtype, device, ops) -> nn.Sequential:
        return nn.Sequential(
            _residual_block_2d(dim_dec, dim_dec, dim_dec // 2, norm_groups=8, dtype=dtype, device=device, operations=ops),
            _residual_block_2d(dim_dec, dim_dec, dim_dec // 2, norm_groups=8, dtype=dtype, device=device, operations=ops),
            nn.ReLU(),
            ops.Conv2d(dim_dec, dim_out, kernel_size=1, stride=1, dtype=dtype, device=device),
            nn.ReLU(),
        )

    def forward(self, input_features: torch.Tensor, encodings: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.decoder(encodings).contiguous()
        features = self.upsample(features)
        skip = self.image_encoder(input_features)
        features = self.fusion(features, skip)
        return self.texture_head(features), self.geometry_head(features)


class DirectPredictionHead(nn.Module):
    def __init__(self, feature_dim: int = 32, num_layers: int = 2, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        self.num_layers = num_layers
        self.geometry_prediction_head = ops.Conv2d(feature_dim, 3 * num_layers, 1, dtype=dtype, device=device)
        self.texture_prediction_head = ops.Conv2d(feature_dim, 11 * num_layers, 1, dtype=dtype, device=device)

    def forward(self, texture_features: torch.Tensor, geometry_features: torch.Tensor) -> torch.Tensor:
        g = self.geometry_prediction_head(geometry_features).unflatten(1, (3, self.num_layers))
        t = self.texture_prediction_head(texture_features).unflatten(1, (11, self.num_layers))
        return torch.cat((g, t), dim=1)


class _BaseGaussians(NamedTuple):
    mean_x_ndc: torch.Tensor
    mean_y_ndc: torch.Tensor
    mean_inv_z: torch.Tensor
    scales: torch.Tensor
    quaternions: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor


class SharpPredictor(nn.Module):
    """Native SHARP RGBGaussianPredictor matching sharp_2572gikvuh.pt inference path."""

    INTERNAL_RES = 1536
    STRIDE = 2
    NUM_LAYERS = 2
    DELTA_XY = 0.001
    DELTA_Z = 0.001
    DELTA_COLOR = 0.1
    MIN_SCALE = 0.0
    MAX_SCALE = 10.0

    def __init__(self, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or _default_ops()
        self.monodepth_model = MonodepthAdaptor(num_layers=self.NUM_LAYERS, dtype=dtype, device=device, operations=ops)
        dims = self.monodepth_model.monodepth_predictor.encoder.dims_encoder
        self.feature_model = GaussianDecoder(dims_depth_features=dims, dim_in=5, dim_out=32, stride_out=self.STRIDE, dtype=dtype, device=device, operations=ops)
        self.prediction_head = DirectPredictionHead(feature_dim=32, num_layers=self.NUM_LAYERS, dtype=dtype, device=device, operations=ops)

    def _init_gaussians(self, image_f32: torch.Tensor, depth_f32: torch.Tensor) -> tuple[_BaseGaussians, torch.Tensor, torch.Tensor]:
        """MultiLayerInitializer (always run in fp32 for numeric stability)."""
        device = depth_f32.device
        B, _, H, W = depth_f32.shape

        min_d = depth_f32.flatten(depth_f32.ndim - 3).min(dim=-1).values
        depth_factor = 1.0 / (min_d + 1e-6)
        depth_norm = (depth_f32 * depth_factor[..., None, None, None]).clamp(max=100.0)
        global_scale = 1.0 / depth_factor

        disp0 = F.max_pool2d(1.0 / depth_norm[:, 0:1], self.STRIDE, self.STRIDE)[:, :, None]
        disp1 = F.max_pool2d(1.0 / depth_norm[:, 1:2], self.STRIDE, self.STRIDE)[:, :, None]
        disparity = torch.cat((disp0, disp1), dim=2)

        xx = 2.0 * torch.arange(0.5 * self.STRIDE, W, self.STRIDE, device=device, dtype=torch.float32) / W - 1.0
        yy = 2.0 * torch.arange(0.5 * self.STRIDE, H, self.STRIDE, device=device, dtype=torch.float32) / H - 1.0
        gx, gy = torch.meshgrid(xx, yy, indexing="xy")
        base_x = gx[None, None, None].expand(B, 1, self.NUM_LAYERS, -1, -1)
        base_y = gy[None, None, None].expand(B, 1, self.NUM_LAYERS, -1, -1)

        scale_factor = 2.0 * self.STRIDE / float(W)
        base_scales = (1.0 / disparity) * scale_factor
        base_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)[None, :, None, None, None]
        base_opacities = torch.tensor([0.5], device=device, dtype=torch.float32)

        pooled_rgb = F.avg_pool2d(image_f32, self.STRIDE, self.STRIDE)
        base_colors = pooled_rgb[:, :, None].expand(-1, -1, self.NUM_LAYERS, -1, -1)

        features_in = 2.0 * torch.cat((image_f32, 1.0 / depth_norm), dim=1) - 1.0
        base = _BaseGaussians(base_x, base_y, disparity, base_scales, base_quats, base_colors, base_opacities)
        return base, features_in, global_scale

    def _compose_gaussians(self, delta_f32: torch.Tensor, base: _BaseGaussians, global_scale: torch.Tensor) -> Gaussians3D:
        """GaussianComposer (always run in fp32 for numeric stability)."""
        xx = base.mean_x_ndc + self.DELTA_XY * delta_f32[:, 0:1]
        yy = base.mean_y_ndc + self.DELTA_XY * delta_f32[:, 1:2]
        inv_zz = F.softplus(inverse_softplus(base.mean_inv_z) + self.DELTA_Z * delta_f32[:, 2:3])
        zz = 1.0 / (inv_zz + 1e-3)
        means = torch.cat((zz * xx, zz * yy, zz), dim=1)

        base_scales = base.scales * base.mean_inv_z * zz
        const_a = (self.MAX_SCALE - self.MIN_SCALE) / (1.0 - self.MIN_SCALE) / (self.MAX_SCALE - 1.0)
        p = (1.0 - self.MIN_SCALE) / (self.MAX_SCALE - self.MIN_SCALE)
        const_b = math.log(p / (1.0 - p))
        scale_mult = (self.MAX_SCALE - self.MIN_SCALE) * torch.sigmoid(const_a * delta_f32[:, 3:6] + const_b) + self.MIN_SCALE
        scales = base_scales * scale_mult

        quats = base.quaternions + delta_f32[:, 6:10]

        base_c = base.colors.clamp(0.01, 0.99)
        colors_srgb = torch.sigmoid(inverse_sigmoid(base_c) + self.DELTA_COLOR * delta_f32[:, 10:13])
        colors_lin = srgb_to_linear(colors_srgb)

        opacities = torch.sigmoid(inverse_sigmoid(base.opacities) + delta_f32[:, 13])

        means = means.permute(0, 2, 3, 4, 1).flatten(1, 3)
        scales = scales.permute(0, 2, 3, 4, 1).flatten(1, 3)
        quats = quats.permute(0, 2, 3, 4, 1).flatten(1, 3)
        colors_lin = colors_lin.permute(0, 2, 3, 4, 1).flatten(1, 3)
        opacities = opacities.flatten(1, 3)

        means = global_scale[:, None, None] * means
        scales = global_scale[:, None, None] * scales

        return Gaussians3D(means, scales, quats, colors_lin, opacities)

    def forward(self, image_1536: torch.Tensor, disparity_factor: torch.Tensor, compute_dtype: torch.dtype | None = None) -> tuple[Gaussians3D, torch.Tensor]:
        """Forward pass on a (B, 3, 1536, 1536) [0, 1] sRGB tensor."""
        if compute_dtype is None:
            compute_dtype = next(self.monodepth_model.parameters()).dtype
        image_f32 = image_1536.float()

        disp, enc = self.monodepth_model(image_1536.to(dtype=compute_dtype))
        disp_f32 = disp.float()
        monodepth = disparity_factor.float()[:, None, None, None] / disp_f32.clamp(min=1e-4, max=1e4)

        base, features_in, global_scale = self._init_gaussians(image_f32, monodepth)
        tex_f, geo_f = self.feature_model(features_in.to(dtype=compute_dtype), enc)
        delta = self.prediction_head(tex_f, geo_f).float()

        gaussians_ndc = self._compose_gaussians(delta, base, global_scale)
        return gaussians_ndc, monodepth


# ---------------------------------------------------------------------------
# Fast GPU unprojection from NDC space to metric OpenCV / 3DGS Euclidean space
# ---------------------------------------------------------------------------


def unproject_gaussians(
    gaussians_ndc: Gaussians3D,
    f_px: float,
    image_width: int,
    image_height: int,
) -> Gaussians3D:
    """Transform SHARP NDC Gaussians into metric OpenCV / 3DGS Euclidean space.

    When extrinsics = I and intrinsics = [[f_px, 0, W/2], [0, f_px, H/2], [0, 0, 1]],
    the unprojection matrix is simply diag(W / (2 * f_px), H / (2 * f_px), 1.0).
    Uses GPU symmetric eigendecomposition (float64) instead of CPU SVD + scipy.
    """
    device = gaussians_ndc.mean_vectors.device
    sx = float(image_width) / (2.0 * float(f_px))
    sy = float(image_height) / (2.0 * float(f_px))
    diag = torch.tensor([sx, sy, 1.0], device=device, dtype=torch.float32)

    means = gaussians_ndc.mean_vectors * diag

    R = rotation_matrices_from_quaternions(gaussians_ndc.quaternions.to(torch.float64))
    A = R * gaussians_ndc.singular_values.to(torch.float64)[..., None, :]
    A = A * diag.to(torch.float64)[:, None]
    cov = A @ A.transpose(-1, -2)

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.flip(-1).clamp_min(1e-18)
    evecs = evecs.flip(-1)

    det = torch.linalg.det(evecs)
    neg = det < 0
    if bool(neg.any()):
        evecs = evecs.clone()
        evecs[neg, :, -1] *= -1.0

    quats = quaternions_from_rotation_matrices(evecs).to(dtype=torch.float32)
    scales = evals.sqrt().to(dtype=torch.float32)

    return Gaussians3D(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=gaussians_ndc.colors,
        opacities=gaussians_ndc.opacities,
    )

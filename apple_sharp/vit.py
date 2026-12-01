"""Pure-PyTorch Vision Transformer matching timm's dinov2l16_384 state_dict layout,
wired directly into ComfyUI's native ops (`comfy.ops.manual_cast`) and attention
(`comfy.ldm.modules.attention.optimized_attention_for_device`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import comfy.model_management as _mm
    import comfy.ops as _comfy_ops
    from comfy.ldm.modules.attention import optimized_attention_for_device as _opt_attn_for_device
except ImportError:
    _mm = None
    _comfy_ops = None
    _opt_attn_for_device = None


def _cast_param(param: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if _mm is not None:
        return _mm.cast_to_device(param, ref.device, ref.dtype)
    return param.to(device=ref.device, dtype=ref.dtype)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 384,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 1024,
        dtype=None,
        device=None,
        operations=None,
    ):
        super().__init__()
        ops = operations or (_comfy_ops.manual_cast if _comfy_ops is not None else nn)
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = ops.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5, dtype=None, device=None):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * _cast_param(self.gamma, x)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or (_comfy_ops.manual_cast if _comfy_ops is not None else nn)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = ops.Linear(dim, dim * 3, bias=qkv_bias, dtype=dtype, device=device)
        self.proj = ops.Linear(dim, dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, attn_fn=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if attn_fn is not None:
            x = attn_fn(q, k, v, self.num_heads, skip_reshape=True)
        else:
            x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or (_comfy_ops.manual_cast if _comfy_ops is not None else nn)
        self.fc1 = ops.Linear(in_features, hidden_features, dtype=dtype, device=device)
        self.act = nn.GELU()
        self.fc2 = ops.Linear(hidden_features, in_features, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        init_values: float = 1e-5,
        dtype=None,
        device=None,
        operations=None,
    ):
        super().__init__()
        ops = operations or (_comfy_ops.manual_cast if _comfy_ops is not None else nn)
        self.norm1 = ops.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, dtype=dtype, device=device, operations=ops)
        self.ls1 = LayerScale(dim, init_values=init_values, dtype=dtype, device=device)
        self.norm2 = ops.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dtype=dtype, device=device, operations=ops)
        self.ls2 = LayerScale(dim, init_values=init_values, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, attn_fn=None) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), attn_fn=attn_fn))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    """Vanilla ViT-L/16 (dinov2l16_384) with intermediate feature extraction."""

    def __init__(
        self,
        img_size: int = 384,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        init_values: float = 1e-5,
        intermediate_features_ids: list[int] | None = None,
        dtype=None,
        device=None,
        operations=None,
    ):
        super().__init__()
        ops = operations or (_comfy_ops.manual_cast if _comfy_ops is not None else nn)
        self.dim_in = in_chans
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1
        self.intermediate_features_ids = intermediate_features_ids

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            dtype=dtype, device=device, operations=ops,
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, dtype=dtype, device=device))
        self.pos_embed = nn.Parameter(torch.empty(1, self.patch_embed.num_patches + 1, embed_dim, dtype=dtype, device=device))
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                    init_values=init_values, dtype=dtype, device=device, operations=ops,
                )
                for _ in range(depth)
            ]
        )
        self.norm = ops.LayerNorm(embed_dim, eps=1e-6, dtype=dtype, device=device)

    def reshape_feature(self, embeddings: torch.Tensor) -> torch.Tensor:
        B, _, C = embeddings.shape
        H, W = self.patch_embed.grid_size
        embeddings = embeddings[:, self.num_prefix_tokens :, :]
        return embeddings.reshape(B, H, W, C).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        intermediate: dict[int, torch.Tensor] = {}
        x = self.patch_embed(x)
        cls = _cast_param(self.cls_token, x).expand(x.shape[0], -1, -1)
        pos = _cast_param(self.pos_embed, x)
        x = torch.cat((cls, x), dim=1) + pos

        attn_fn = _opt_attn_for_device(x.device, mask=False, small_input=True) if _opt_attn_for_device is not None else None
        capture = set(self.intermediate_features_ids) if self.intermediate_features_ids else None
        for idx, block in enumerate(self.blocks):
            x = block(x, attn_fn=attn_fn)
            if capture is not None and idx in capture:
                intermediate[idx] = x
        x = self.norm(x)
        return self.reshape_feature(x), intermediate

    def internal_resolution(self) -> int:
        return self.patch_embed.img_size[0]

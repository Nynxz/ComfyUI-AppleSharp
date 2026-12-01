"""ComfyUI-AppleSharp: native ComfyUI implementation of Apple SHARP (ml-sharp).

Single-image 3D Gaussian Splatting and preset/custom camera trajectories built directly on
ComfyUI's native SPLAT type, LOAD3D_CAMERA trajectories, ModelPatcher memory management,
comfy.ops, and stock Render Splat — with zero extra dependencies.
"""

from comfy_api.latest import ComfyExtension
from typing_extensions import override

from .apple_sharp.nodes import NODES


class AppleSharpExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return list(NODES)


async def comfy_entrypoint() -> AppleSharpExtension:
    return AppleSharpExtension()


__all__ = ["AppleSharpExtension", "comfy_entrypoint"]

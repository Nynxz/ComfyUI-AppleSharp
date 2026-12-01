"""ComfyUI V3 nodes for Apple SHARP (single-image 3D Gaussian Splatting & camera trajectories).

All nodes operate on ComfyUI's native SPLAT, LOAD3D_CAMERA, and IMAGE types and feed
directly into ComfyUI's stock Render Splat, Create 3D File (from Splat), Save Splat,
and Create Video / Save Video nodes.
"""

from __future__ import annotations

import logging

from comfy_api.latest import IO

from .camera import (
    WAVE_SHAPES,
    build_parametric_trajectory,
    list_presets,
    load_preset,
    make_input_camera,
    save_preset,
)
from .loader import SharpModel, list_sharp_models, resolve_checkpoint_path

logger = logging.getLogger("AppleSharp")

CAT = "3d/sharp"
SharpModelType = IO.Custom("SHARP_MODEL")


def _render_size(width: int, height: int, max_size: int = 2048) -> tuple[int, int]:
    """Round (W, H) to a multiple of 8 (Render Splat's step) and cap longest side to max_size."""
    longest = max(width, height)
    if longest > max_size:
        scale = max_size / float(longest)
        width, height = round(width * scale), round(height * scale)
    snap = lambda v: max(64, min(2048, ((int(v) + 4) // 8) * 8))
    return snap(width), snap(height)


class LoadSharpModel(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AppleSharp_LoadModel",
            display_name="Load Apple SHARP Model",
            category=CAT,
            search_aliases=["sharp loader", "apple sharp", "ml-sharp", "load sharp"],
            description="Load Apple SHARP weights (sharp_fp16.safetensors or sharp_2572gikvuh.pt) from "
                        "ComfyUI's models/geometry_estimation folder, wrapped in ComfyUI's native ModelPatcher "
                        "for automatic VRAM offloading alongside image generation models.",
            inputs=[
                IO.Combo.Input(
                    "model_name",
                    options=list_sharp_models(),
                    tooltip="SHARP checkpoint file placed in models/geometry_estimation/.",
                ),
                IO.Combo.Input(
                    "dtype",
                    options=["auto", "fp16", "fp32", "bf16"],
                    default="auto",
                    tooltip="auto uses fp16 on GPU (~1.3 GB VRAM, <1e-3 error vs fp32) and fp32 on CPU. "
                            "Geometry composition and covariance unprojection always run in fp32.",
                ),
            ],
            outputs=[SharpModelType.Output(display_name="sharp_model")],
        )

    @classmethod
    def execute(cls, model_name: str, dtype: str = "auto") -> IO.NodeOutput:
        ckpt_path = resolve_checkpoint_path(model_name)
        return IO.NodeOutput(SharpModel(ckpt_path, dtype=dtype))


class SharpPredictSplat(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AppleSharp_PredictSplat",
            display_name="Apple SHARP Image to Splat",
            category=CAT,
            search_aliases=["sharp predict", "image to splat", "single image 3dgs", "apple sharp"],
            description="Predict a metric 3D Gaussian Splat from a single image (or batch) in under a second "
                        "using Apple SHARP. Outputs a native ComfyUI SPLAT, the exact input-view LOAD3D_CAMERA, "
                        "a depth preview, and Render Splat-compatible width/height.",
            inputs=[
                SharpModelType.Input("sharp_model"),
                IO.Image.Input("image", tooltip="Input RGB image (single image or batch)."),
                IO.Float.Input(
                    "focal_length_mm",
                    default=30.0,
                    min=10.0,
                    max=300.0,
                    step=0.5,
                    tooltip="Assumed 35mm-equivalent focal length of the input image (30mm = SHARP default, "
                            "24mm = wide, 50mm = standard portrait, 85mm = telephoto).",
                ),
                IO.Float.Input(
                    "min_opacity",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.005,
                    advanced=True,
                    tooltip="Optional opacity threshold to prune near-invisible gaussians (0 = keep all 1.18M).",
                ),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Load3DCamera.Output(
                    display_name="camera_info",
                    tooltip="Exact input-view camera in ComfyUI world space; connect to Camera Trajectory or Render Splat.",
                ),
                IO.Image.Output(
                    display_name="depth",
                    tooltip="Normalized inverse-depth preview from SHARP's internal monodepth network.",
                ),
                IO.Int.Output(
                    display_name="width",
                    tooltip="Input width snapped to Render Splat's multiple-of-8 grid (capped at 2048).",
                ),
                IO.Int.Output(
                    display_name="height",
                    tooltip="Input height snapped to Render Splat's multiple-of-8 grid (capped at 2048).",
                ),
            ],
        )

    @classmethod
    def execute(cls, sharp_model: SharpModel, image, focal_length_mm: float = 30.0, min_opacity: float = 0.0) -> IO.NodeOutput:
        result = sharp_model.predict(image, focal_length_mm=focal_length_mm, min_opacity=min_opacity)
        splat = result["splat"]
        end = int(splat.counts[0]) if splat.counts is not None else splat.positions.shape[1]
        camera_info, _ = make_input_camera(splat.positions[0, :end], fov_deg=result["fov_deg"])
        rw, rh = _render_size(result["width"], result["height"])
        return IO.NodeOutput(splat, camera_info, result["depth"], rw, rh)


class CameraTrajectory(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        presets = list_presets()
        return IO.Schema(
            node_id="AppleSharp_CameraTrajectory",
            display_name="Camera Trajectory",
            category=CAT,
            search_aliases=[
                "camera trajectory",
                "polaroid shake",
                "wigglegram",
                "dolly zoom",
                "splat animation",
                "camera presets",
            ],
            description="Build a smooth LOAD3D_CAMERA trajectory from reusable JSON presets (presets/*.json) "
                        "or custom parametric curves. Feed camera_info straight into ComfyUI's stock Render Splat "
                        "(with frames=1) or Render Mesh. Connect a splat to auto-scale motion to metric scene depth.",
            inputs=[
                IO.DynamicCombo.Input(
                    "mode",
                    options=[
                        IO.DynamicCombo.Option(
                            "preset",
                            [
                                IO.Combo.Input(
                                    "preset",
                                    options=presets,
                                    default=presets[0],
                                    tooltip="Motion preset loaded from presets/*.json. Drop your own JSON files there "
                                            "or create them with custom mode's save_preset_name.",
                                ),
                                IO.Float.Input(
                                    "amplitude",
                                    default=1.0,
                                    min=0.0,
                                    max=5.0,
                                    step=0.05,
                                    tooltip="Multiplier on the preset's X/Y/Z travel.",
                                ),
                                IO.Float.Input(
                                    "cycles",
                                    default=1.0,
                                    min=0.25,
                                    max=10.0,
                                    step=0.25,
                                    tooltip="Multiplier on the preset's oscillation cycles (e.g. 2.0 for a double jiggle).",
                                ),
                                IO.Float.Input(
                                    "zoom",
                                    default=1.0,
                                    min=0.5,
                                    max=3.0,
                                    step=0.01,
                                    tooltip="Multiplier on the preset's zoom (>1 crops slightly to hide border edges).",
                                ),
                                IO.Float.Input(
                                    "roll_degrees",
                                    default=0.0,
                                    min=-15.0,
                                    max=15.0,
                                    step=0.5,
                                    advanced=True,
                                    tooltip="Additive camera roll amplitude (degrees) synced with the motion.",
                                ),
                            ],
                        ),
                        IO.DynamicCombo.Option(
                            "custom",
                            [
                                IO.Float.Input("x_amplitude", default=0.65, min=-5.0, max=5.0, step=0.05, tooltip="Horizontal travel scale."),
                                IO.Float.Input("y_amplitude", default=0.12, min=-5.0, max=5.0, step=0.05, tooltip="Vertical travel scale."),
                                IO.Float.Input("z_amplitude", default=0.10, min=-5.0, max=5.0, step=0.05, tooltip="Forward/back depth travel scale."),
                                IO.Float.Input("x_cycles", default=1.0, min=0.25, max=10.0, step=0.25),
                                IO.Float.Input("y_cycles", default=2.0, min=0.25, max=10.0, step=0.25),
                                IO.Float.Input("z_cycles", default=2.0, min=0.25, max=10.0, step=0.25),
                                IO.Float.Input("x_phase_deg", default=0.0, min=-360.0, max=360.0, step=5.0, advanced=True),
                                IO.Float.Input("y_phase_deg", default=0.0, min=-360.0, max=360.0, step=5.0, advanced=True),
                                IO.Float.Input("z_phase_deg", default=-90.0, min=-360.0, max=360.0, step=5.0, advanced=True),
                                IO.Boolean.Input("z_unipolar", default=True, advanced=True, tooltip="Map Z wave to [0, 1] (push in and return) instead of [-1, 1]."),
                                IO.Combo.Input("wave", options=WAVE_SHAPES, default="sine"),
                                IO.Float.Input("roll_amplitude", default=0.0, min=-30.0, max=30.0, step=0.5),
                                IO.Float.Input("roll_cycles", default=1.0, min=0.25, max=10.0, step=0.25, advanced=True),
                                IO.Float.Input("zoom_start", default=1.06, min=0.5, max=3.0, step=0.01),
                                IO.Float.Input("zoom_end", default=1.06, min=0.5, max=3.0, step=0.01),
                                IO.Boolean.Input("dolly_compensate", default=False, tooltip="Compensate zoom with Z travel for a Hitchcock/Vertigo dolly zoom."),
                                IO.Boolean.Input("loop", default=True, tooltip="Seamless loop (endpoint excluded) vs start-to-end span."),
                                IO.String.Input(
                                    "save_preset_name",
                                    default="",
                                    advanced=True,
                                    tooltip="Optional: enter a name to save these custom settings to presets/<name>.json.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Choose a reusable JSON preset or author a custom parametric trajectory.",
                ),
                IO.Int.Input(
                    "frames",
                    default=48,
                    min=1,
                    max=360,
                    step=1,
                    tooltip="Number of cameras/frames in the trajectory (e.g. 48 at 24 fps = 2s loop).",
                ),
                IO.Load3DCamera.Input(
                    "camera_info",
                    optional=True,
                    tooltip="Base camera pose & FOV (e.g. from Apple SHARP Image to Splat, Create Camera Info, or Preview 3D).",
                ),
                IO.Splat.Input(
                    "splat",
                    optional=True,
                    tooltip="Optional splat used to measure metric near & focus depth automatically so motion scales to any scene.",
                ),
                IO.Image.Input(
                    "reference_image",
                    optional=True,
                    tooltip="Optional image used to match aspect ratio when scaling lateral offsets.",
                ),
                IO.Float.Input(
                    "focus_depth",
                    default=0.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    advanced=True,
                    tooltip="Pivot depth in metres around which the camera rotates (0 = auto from splat or base camera).",
                ),
                IO.Combo.Input(
                    "lookat_mode",
                    options=["auto", "point", "ahead"],
                    default="auto",
                    advanced=True,
                    tooltip="auto: use preset's setting; point: pivot around focus plane (rotational parallax); ahead: pure translation.",
                ),
                IO.Float.Input(
                    "max_disparity",
                    default=0.08,
                    min=0.005,
                    max=0.5,
                    step=0.005,
                    advanced=True,
                    tooltip="Base lateral disparity scale factor (SHARP default: 0.08).",
                ),
                IO.Float.Input(
                    "max_zoom",
                    default=0.15,
                    min=0.0,
                    max=0.6,
                    step=0.01,
                    advanced=True,
                    tooltip="Base forward Z travel fraction of near depth (SHARP default: 0.15).",
                ),
            ],
            outputs=[
                IO.Load3DCamera.Output(display_name="camera_info"),
                IO.Float.Output(display_name="focus_depth"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mode: dict,
        frames: int = 48,
        camera_info=None,
        splat=None,
        reference_image=None,
        focus_depth: float = 0.0,
        lookat_mode: str = "auto",
        max_disparity: float = 0.08,
        max_zoom: float = 0.15,
    ) -> IO.NodeOutput:
        if mode["mode"] == "preset":
            spec = load_preset(mode["preset"])
            amp = float(mode.get("amplitude", 1.0))
            cyc = float(mode.get("cycles", 1.0))
            zm = float(mode.get("zoom", 1.0))
            roll_add = float(mode.get("roll_degrees", 0.0))
            spec["x_amplitude"] = float(spec["x_amplitude"]) * amp
            spec["y_amplitude"] = float(spec["y_amplitude"]) * amp
            spec["z_amplitude"] = float(spec["z_amplitude"]) * amp
            spec["x_cycles"] = float(spec["x_cycles"]) * cyc
            spec["y_cycles"] = float(spec["y_cycles"]) * cyc
            spec["z_cycles"] = float(spec["z_cycles"]) * cyc
            spec["roll_cycles"] = float(spec["roll_cycles"]) * cyc
            spec["zoom_start"] = float(spec["zoom_start"]) * zm
            spec["zoom_end"] = float(spec["zoom_end"]) * zm
            spec["roll_amplitude"] = float(spec["roll_amplitude"]) + roll_add
        else:
            spec = {
                "x_amplitude": float(mode["x_amplitude"]),
                "y_amplitude": float(mode["y_amplitude"]),
                "z_amplitude": float(mode["z_amplitude"]),
                "x_cycles": float(mode["x_cycles"]),
                "y_cycles": float(mode["y_cycles"]),
                "z_cycles": float(mode["z_cycles"]),
                "x_phase_deg": float(mode["x_phase_deg"]),
                "y_phase_deg": float(mode["y_phase_deg"]),
                "z_phase_deg": float(mode["z_phase_deg"]),
                "z_unipolar": bool(mode["z_unipolar"]),
                "wave": str(mode["wave"]),
                "roll_amplitude": float(mode["roll_amplitude"]),
                "roll_cycles": float(mode["roll_cycles"]),
                "roll_phase_deg": 0.0,
                "zoom_start": float(mode["zoom_start"]),
                "zoom_end": float(mode["zoom_end"]),
                "dolly_compensate": bool(mode["dolly_compensate"]),
                "lookat_mode": "point" if lookat_mode == "auto" else lookat_mode,
                "loop": bool(mode["loop"]),
            }
            preset_name = str(mode.get("save_preset_name", "") or "").strip()
            if preset_name:
                saved = save_preset(preset_name, spec)
                logger.info("Saved custom camera trajectory preset to %s", saved)

        pos = None
        if splat is not None:
            end = int(splat.counts[0]) if splat.counts is not None else splat.positions.shape[1]
            pos = splat.positions[0, :end]

        aspect = 1.0
        if reference_image is not None:
            aspect = float(reference_image.shape[2]) / max(float(reference_image.shape[1]), 1.0)

        cams, eff_focus = build_parametric_trajectory(
            spec=spec,
            frames=frames,
            positions=pos,
            base_camera=camera_info,
            focus_depth=focus_depth,
            lookat_mode=lookat_mode,
            max_disparity=max_disparity,
            max_zoom=max_zoom,
            aspect_ratio=aspect,
        )
        return IO.NodeOutput(cams, float(eff_focus))


NODES = [LoadSharpModel, SharpPredictSplat, CameraTrajectory]

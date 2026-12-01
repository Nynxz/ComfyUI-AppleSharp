# ComfyUI-AppleSharp

Native ComfyUI implementation of **[Apple SHARP](https://github.com/apple-aiml-research/ml-sharp)** (*Sharp Monocular View Synthesis in Less Than a Second*): turn any single image into a metric 3D Gaussian Splat in under a second and render smooth looping parallax animations (such as a Polaroid depth-shake jiggle) with ComfyUI's stock **Render Splat** and **Create Video** nodes.

- **Zero extra requirements.** Pure PyTorch & ComfyUI — no `timm`, `gsplat`, `plyfile`, `scipy`, `pillow-heif`, or custom CUDA compilation.
- **Native ComfyUI model & memory management.** Every layer uses `comfy.ops.manual_cast`, ComfyUI's `optimized_attention`, and `ModelPatcher` (`load_models_gpu`), so SHARP cleanly offloads alongside Flux / SDXL / Qwen-Image generation models in the same workflow and respects Cancel interrupts.
- **Stock ComfyUI 3D stack.** Outputs native `SPLAT` and `LOAD3D_CAMERA` trajectories directly into stock **Render Splat**, **Create 3D File (from Splat)** (`.ply` / `.spz` / `.ksplat`), **Save Splat**, **Transform Splat**, **Extract Mesh from Splat**, and **Create Video** / **Save Video**.
- **Fast & exact.** Bit-exact `fp32` parity with Apple's reference `ml-sharp`; default `auto` (`fp16` backbone + `fp32` geometry composition & GPU covariance unprojection) runs in **~0.24 s** on an RTX 5090 (~1.3 GB VRAM).

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI (requires ComfyUI with native `SPLAT` and `LOAD3D_CAMERA` list support, v0.46+):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-AppleSharp
```

## Model Weights

Place a SHARP `.safetensors` (recommended) or `.pt` checkpoint in ComfyUI's built-in `models/geometry_estimation/` folder (the same folder used by MoGe and Depth Anything 3; `extra_model_paths.yaml` is honored automatically). No auto-downloading is performed.

| File | Folder | Size | Download |
|---|---|---|---|
| `sharp_fp16.safetensors` | `models/geometry_estimation` | 1.25 GB | [nynxz/ml-sharp](https://huggingface.co/nynxz/ml-sharp) (recommended, stripped `fp16` via `scripts/convert.py`) |
| `sharp_2572gikvuh.pt` | `models/geometry_estimation` | 2.81 GB | [Apple CDN](https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt) (original `fp32` release) |

### Converting Apple's `.pt` to Stripped `.safetensors`

Apple's original `.pt` contains 160 unused training-only tensors (~187 MB of ViT classification heads and the depth alignment UNet). `scripts/convert.py` strips them and writes a clean safetensors file:

```bash
python scripts/convert.py --input sharp_2572gikvuh.pt --output ComfyUI/models/geometry_estimation/sharp_fp16.safetensors --dtype fp16
```

> **Model license note:** Apple's SHARP weights are licensed under the Apple Machine Learning Research Model License Agreement (Research Purposes only). If redistributing converted weights (e.g. on Hugging Face), include Apple's `LICENSE_MODEL`, the attribution notice, and note the conversion. See [NOTICE](NOTICE).

## Polaroid Shake Workflow

Drag **[example_workflows/sharp_polaroid_shake.json](example_workflows/sharp_polaroid_shake.json)** into ComfyUI (or replace `Load Image` with any image-generation graph):

```
[Generate / Load Image]
   │ IMAGE
   ▼
[Load Apple SHARP Model] ──► [Apple SHARP Image to Splat]
                                 │ SPLAT, camera_info, width, height
                                 ├───────────────────────────────────┐
                                 ▼                                   ▼
                        [Camera Trajectory]                [Create 3D File (from Splat)]
                        (preset: polaroid_shake)                └──► [Save Splat]
                                 │ LOAD3D_CAMERA (48)
                                 ▼
                        [Render Splat] (stock, frames=1, sharpen=1.0)
                                 │ IMAGE (48 frames)
                                 ▼
                        [Create Video (24 fps)] ──► [Save Video]
```

> **Tip:** In ComfyUI's stock **Render Splat**, leave `frames = 1` when passing a `Camera Trajectory` list (it renders one frame per camera in the list) and set `sharpen = 1.0` for SHARP's physically accurate linear-light compositing.

## Nodes (`3d/sharp`)

### Load Apple SHARP Model (`AppleSharp_LoadModel`)
Loads `sharp_fp16.safetensors` (or `sharp_2572gikvuh.pt`) from `models/geometry_estimation/` into a `ModelPatcher`-managed `SHARP_MODEL`.
- `dtype`: `auto` (`fp16` on GPU, `fp32` on CPU), `fp16`, `fp32`, `bf16`. Geometry initialization, Gaussian composition, and covariance unprojection always execute in `fp32`.

### Apple SHARP Image to Splat (`AppleSharp_PredictSplat`)
`SHARP_MODEL` + `IMAGE` → `SPLAT`, `LOAD3D_CAMERA`, `IMAGE` (`depth`), `INT` (`width`), `INT` (`height`)
- Runs SHARP's 1536×1536 Sliding Pyramid Network + Gaussian decoder + GPU covariance unprojection.
- Converts linearRGB predictions to sRGB degree-0 SH so ComfyUI's native linear-light splat renderer and 3D viewers display accurate gamma.
- Outputs the exact matching input-view `camera_info` plus `width`/`height` snapped to **Render Splat**'s multiple-of-8 grid.

### Camera Trajectory (`AppleSharp_CameraTrajectory`)
(`LOAD3D_CAMERA`, optional `SPLAT`, optional `IMAGE`) → `LOAD3D_CAMERA` (list), `FLOAT` (`focus_depth`)
- Works with any splat (SHARP, TripoSplat, Idol, `.ply`/`.spz`) or standalone camera, feeding directly into stock **Render Splat** or **Render Mesh**.
- Automatically scales motion to the scene's metric near depth (`min_depth`) and anchors rotation at the subject's focus depth (`q = 0.25`) so close-ups, portraits, and wide scenes all get natural parallax without border gaps.
- **`preset` mode**: Loads reusable JSON presets from `presets/*.json` with quick `amplitude`, `cycles`, `zoom`, and `roll_degrees` multipliers:
  - `polaroid_shake` — handheld left-right rotational depth jiggle with subtle vertical figure-8 sway
  - `wiggle_x` — classic pure horizontal left-right stereo wiggle
  - `orbit_forward` — SHARP's default horizontal sway + gentle push-in
  - `orbit` — circular 3D parallax orbit around the focus plane
  - `dolly_zoom` — Vertigo push-in/out with compensating zoom
  - `swipe` — linear left-to-right pan
  - `dramatic_reveal` — cinematic ease-in-out push-in + arc
- **`custom` mode**: Full parametric curve author (`x/y/z` amplitudes, independent cycles & phase offsets, `sine`/`ease_in_out`/`triangle`/`linear` waveforms, roll, zoom ramp, dolly-zoom compensation, loop toggle). Enter a name in `save_preset_name` to save your custom trajectory directly to `presets/<name>.json` for reuse in `preset` mode.

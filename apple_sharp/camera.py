"""Metric camera conventions and preset/custom parametric trajectories for ComfyUI LOAD3D_CAMERA.

Coordinate frames:
- SHARP / 3DGS / OpenCV splat frame: +X right, +Y down, +Z forward (scene at z > 0).
- ComfyUI LOAD3D_CAMERA world frame (three.js): +X right, +Y up, -Z forward (scene at z < 0).
- Mapping between frames is a 180-degree rotation about X: (x, y, z) <-> (x, -y, -z).

Outputs standard ComfyUI `LOAD3D_CAMERA` dicts (and lists of dicts) directly consumable by
ComfyUI's stock `Render Splat`, `Render Mesh`, `Create Camera Orbit`, and `Batch Cameras`.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, NamedTuple

import torch

from .model import quaternions_from_rotation_matrices, rotation_matrices_from_quaternions

PRESETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "presets")
WAVE_SHAPES = ["sine", "ease_in_out", "triangle", "linear"]

DEFAULT_SPEC: dict[str, Any] = {
    "x_amplitude": 0.65,
    "y_amplitude": 0.12,
    "z_amplitude": 0.10,
    "x_cycles": 1.0,
    "y_cycles": 2.0,
    "z_cycles": 2.0,
    "x_phase_deg": 0.0,
    "y_phase_deg": 0.0,
    "z_phase_deg": -90.0,
    "z_unipolar": True,
    "wave": "sine",
    "roll_amplitude": 0.0,
    "roll_cycles": 1.0,
    "roll_phase_deg": 0.0,
    "zoom_start": 1.06,
    "zoom_end": 1.06,
    "dolly_compensate": False,
    "lookat_mode": "point",
    "loop": True,
}


class DepthQuantiles(NamedTuple):
    min_depth: float
    focus_depth: float
    max_depth: float


def list_presets() -> list[str]:
    """Return sorted preset names from presets/*.json (with polaroid_shake first if present)."""
    names: list[str] = []
    if os.path.isdir(PRESETS_DIR):
        for fn in sorted(os.listdir(PRESETS_DIR)):
            if fn.endswith(".json"):
                names.append(fn[:-5])
    if "polaroid_shake" in names:
        names.remove("polaroid_shake")
        names.insert(0, "polaroid_shake")
    return names or ["polaroid_shake"]


def load_preset(name: str) -> dict[str, Any]:
    """Load a trajectory preset JSON from presets/<name>.json merged over DEFAULT_SPEC."""
    safe = _sanitize_preset_name(name)
    path = os.path.join(PRESETS_DIR, f"{safe}.json")
    spec = dict(DEFAULT_SPEC)
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            spec.update(data)
    return spec


def save_preset(name: str, spec: dict[str, Any]) -> str:
    """Save a custom trajectory spec to presets/<sanitized_name>.json."""
    safe = _sanitize_preset_name(name)
    if not safe:
        raise ValueError("Preset name must contain at least one letter or digit.")
    os.makedirs(PRESETS_DIR, exist_ok=True)
    path = os.path.join(PRESETS_DIR, f"{safe}.json")
    clean = {k: spec[k] for k in DEFAULT_SPEC if k in spec}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)
        f.write("\n")
    return path


def _sanitize_preset_name(name: str) -> str:
    stem = os.path.basename(name.strip())
    if stem.endswith(".json"):
        stem = stem[:-5]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")


def compute_depth_quantiles(
    positions: torch.Tensor,
    q_near: float = 0.001,
    q_focus: float = 0.25,
    q_far: float = 0.999,
) -> DepthQuantiles:
    """Compute metric depth quantiles from splat positions (N, 3) in OpenCV/3DGS (+Z forward) frame."""
    z = positions[..., 2].reshape(-1).float()
    z = z[torch.isfinite(z) & (z > 1e-4)]
    if z.numel() == 0:
        return DepthQuantiles(min_depth=1.0, focus_depth=2.0, max_depth=10.0)
    lim = 1 << 20
    if z.numel() > lim:
        z = z[:: z.numel() // lim + 1]
    qs = torch.tensor([q_near, q_focus, q_far], device=z.device, dtype=torch.float32)
    vals = torch.quantile(z, qs).tolist()
    return DepthQuantiles(min_depth=max(vals[0], 0.05), focus_depth=max(vals[1], 0.2), max_depth=max(vals[2], 0.5))


def _vec3(d: dict | None, default: tuple[float, float, float]) -> torch.Tensor:
    if not d:
        return torch.tensor(default, dtype=torch.float64)
    return torch.tensor(
        [float(d.get("x", default[0])), float(d.get("y", default[1])), float(d.get("z", default[2]))],
        dtype=torch.float64,
    )


def _xyz_dict(v: torch.Tensor) -> dict[str, float]:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def make_lookat_camera(
    position: torch.Tensor,
    target: torch.Tensor,
    fov: float,
    zoom: float = 1.0,
    roll_deg: float = 0.0,
    up_hint: torch.Tensor | None = None,
    camera_type: str = "perspective",
) -> dict[str, Any]:
    """Build a three.js / ComfyUI LOAD3D_CAMERA dict looking from `position` to `target`."""
    pos = position.to(dtype=torch.float64)
    tgt = target.to(dtype=torch.float64)

    z = pos - tgt
    z = z / z.norm().clamp_min(1e-8)
    up0 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64) if up_hint is None else up_hint.to(dtype=torch.float64)
    up0 = up0 / up0.norm().clamp_min(1e-8)
    if abs(float(torch.dot(z, up0))) > 0.999:
        up0 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    x = torch.linalg.cross(up0, z)
    x = x / x.norm().clamp_min(1e-8)
    y = torch.linalg.cross(z, x)

    R = torch.stack((x, y, z), dim=1)
    q = quaternions_from_rotation_matrices(R)
    if roll_deg != 0.0:
        half = math.radians(roll_deg) * 0.5
        qz = torch.tensor([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=torch.float64)
        q = _quat_mul_wxyz(q, qz)

    out: dict[str, Any] = {
        "position": _xyz_dict(pos),
        "target": _xyz_dict(tgt),
        "quaternion": {"x": float(q[1]), "y": float(q[2]), "z": float(q[3]), "w": float(q[0])},
        "fov": float(fov),
        "cameraType": str(camera_type),
        "zoom": float(zoom),
    }
    if roll_deg != 0.0:
        out["useCustomUp"] = True
    return out


def make_input_camera(
    positions: torch.Tensor,
    fov_deg: float,
    min_depth_focus: float = 0.2,
) -> tuple[dict[str, Any], float]:
    """Create the exact ComfyUI LOAD3D_CAMERA matching SHARP's input photograph view."""
    dq = compute_depth_quantiles(positions)
    focus_depth = max(float(min_depth_focus), dq.focus_depth)
    cam = {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "target": {"x": 0.0, "y": 0.0, "z": -float(focus_depth)},
        "quaternion": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "fov": float(fov_deg),
        "cameraType": "perspective",
        "zoom": 1.0,
    }
    return cam, focus_depth


def _eval_wave(u: float, cycles: float, phase_deg: float, wave: str, unipolar: bool = False, loop: bool = True) -> float:
    """Evaluate a normalized waveform in [-1, 1] (or [0, 1] if unipolar=True)."""
    if wave == "sine":
        val = math.sin(2.0 * math.pi * cycles * u + math.radians(phase_deg))
    elif wave == "triangle":
        p = (cycles * u + phase_deg / 360.0) % 1.0
        val = 4.0 * p if p < 0.25 else (2.0 - 4.0 * p if p < 0.75 else 4.0 * p - 4.0)
    elif wave == "ease_in_out":
        if not loop and cycles == 1.0 and phase_deg == 0.0:
            # Smooth S-curve from -1 to +1 over [0, 1]
            val = -math.cos(math.pi * u)
        else:
            p = (cycles * u + phase_deg / 360.0) % 1.0
            val = -math.cos(2.0 * math.pi * p)
    elif wave == "linear":
        if not loop and cycles == 1.0 and phase_deg == 0.0:
            val = 2.0 * u - 1.0
        else:
            p = (cycles * u + phase_deg / 360.0) % 1.0
            val = 2.0 * p - 1.0
    else:
        raise ValueError(f"Unsupported wave shape: {wave}")
    return (val + 1.0) * 0.5 if unipolar else val


def build_parametric_trajectory(
    spec: dict[str, Any],
    frames: int = 48,
    positions: torch.Tensor | None = None,
    base_camera: dict[str, Any] | None = None,
    focus_depth: float = 0.0,
    lookat_mode: str = "auto",
    max_disparity: float = 0.08,
    max_zoom: float = 0.15,
    aspect_ratio: float = 1.0,
) -> tuple[list[dict[str, Any]], float]:
    """Generate a list of ComfyUI LOAD3D_CAMERA dicts from a parametric trajectory specification.

    When `positions` (from a SPLAT) is provided, offsets automatically scale to the scene's
    metric near depth (`min_depth`) so presets look consistent across close-ups, portraits,
    and wide scenes. Without `positions`, uses the base camera's distance to its target.
    """
    s = {**DEFAULT_SPEC, **spec}
    eff_lookat = s["lookat_mode"] if lookat_mode == "auto" else lookat_mode

    if positions is not None:
        dq = compute_depth_quantiles(positions)
        near_depth = dq.min_depth
        auto_focus = max(0.2, dq.focus_depth)
    else:
        near_depth = None
        auto_focus = 2.0

    # Resolve base camera frame in three.js world space
    if base_camera is not None:
        if isinstance(base_camera, list):
            base_camera = base_camera[0]
        base_pos = _vec3(base_camera.get("position"), (0.0, 0.0, 0.0))
        base_tgt = _vec3(base_camera.get("target"), (0.0, 0.0, -auto_focus))
        fov = float(base_camera.get("fov", 45.0) or 45.0)
        base_zoom = float(base_camera.get("zoom", 1.0) or 1.0)
        q_dict = base_camera.get("quaternion")
        if q_dict:
            qwxyz = torch.tensor(
                [float(q_dict.get("w", 1.0)), float(q_dict.get("x", 0.0)), float(q_dict.get("y", 0.0)), float(q_dict.get("z", 0.0))],
                dtype=torch.float64,
            )
            R_base = rotation_matrices_from_quaternions(qwxyz)
            cam_right = R_base[:, 0]
            cam_up = R_base[:, 1]
            cam_fwd = -R_base[:, 2]
        else:
            cam_fwd = base_tgt - base_pos
            cam_fwd = cam_fwd / cam_fwd.norm().clamp_min(1e-8)
            up_ref = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
            cam_right = torch.linalg.cross(cam_fwd, up_ref)
            cam_right = cam_right / cam_right.norm().clamp_min(1e-8)
            cam_up = torch.linalg.cross(cam_right, cam_fwd)

        if focus_depth > 0.0:
            eff_focus = float(focus_depth)
        else:
            pivot_dist = float((base_tgt - base_pos).norm())
            eff_focus = pivot_dist if pivot_dist > 1e-3 else auto_focus
        pivot = base_pos + cam_fwd * eff_focus
    else:
        fov = 45.0
        base_zoom = 1.0
        base_pos = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        cam_right = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        cam_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        cam_fwd = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        eff_focus = float(focus_depth) if focus_depth > 0.0 else auto_focus
        pivot = base_pos + cam_fwd * eff_focus

    ref_near = near_depth if near_depth is not None else eff_focus * 0.65
    tan_half = math.tan(math.radians(fov) * 0.5)
    ar = max(float(aspect_ratio), 1.0 / max(float(aspect_ratio), 1e-3))
    diagonal = 2.0 * tan_half * math.hypot(1.0, ar)
    max_lat = float(max_disparity) * diagonal * ref_near
    max_fwd = float(max_zoom) * ref_near

    wave = str(s["wave"])
    loop = bool(s["loop"])
    n = max(1, int(frames))
    cams: list[dict[str, Any]] = []

    for k in range(n):
        u = (k / float(n)) if (loop or n == 1) else (k / float(n - 1))

        wx = _eval_wave(u, float(s["x_cycles"]), float(s["x_phase_deg"]), wave, unipolar=False, loop=loop)
        wy = _eval_wave(u, float(s["y_cycles"]), float(s["y_phase_deg"]), wave, unipolar=False, loop=loop)
        wz = _eval_wave(u, float(s["z_cycles"]), float(s["z_phase_deg"]), wave, unipolar=bool(s["z_unipolar"]), loop=loop)
        wr = _eval_wave(u, float(s["roll_cycles"]), float(s["roll_phase_deg"]), wave, unipolar=False, loop=loop)

        dx = float(s["x_amplitude"]) * max_lat * wx
        dy = float(s["y_amplitude"]) * max_lat * wy
        dfwd = float(s["z_amplitude"]) * max_fwd * wz
        frame_roll = float(s["roll_amplitude"]) * wr

        z_start, z_end = float(s["zoom_start"]), float(s["zoom_end"])
        zoom_u = 0.5 * (1.0 - math.cos(2.0 * math.pi * u)) if loop else u
        frame_zoom = base_zoom * (z_start + (z_end - z_start) * zoom_u)
        if bool(s["dolly_compensate"]):
            new_dist = max(eff_focus - dfwd, 0.1 * eff_focus)
            frame_zoom = frame_zoom * (new_dist / eff_focus)

        eye = base_pos + cam_right * dx + cam_up * dy + cam_fwd * dfwd
        tgt = (eye + cam_fwd * eff_focus) if eff_lookat == "ahead" else pivot
        cams.append(
            make_lookat_camera(
                position=eye,
                target=tgt,
                fov=fov,
                zoom=frame_zoom,
                roll_deg=frame_roll,
                up_hint=cam_up,
            )
        )

    return cams, eff_focus

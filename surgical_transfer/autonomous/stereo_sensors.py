"""Fixed orthogonal side endoscope camera and non-privileged 3.5x wrist-FK surgical ROI cropper."""

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from .codec import ROI_CROP_H, ROI_CROP_W, ROI_OUT_H, ROI_OUT_W, project_world_mm_to_pixel_float

WIDTH, HEIGHT = 640, 480
_SIDE_VIEW = None
_SIDE_PROJECTION = None


def _side_matrices():
    global _SIDE_VIEW, _SIDE_PROJECTION
    if _SIDE_VIEW is None or _SIDE_PROJECTION is None:
        import pybullet as p

        # Orthogonal lateral view looking from -Y toward +Y across the needle/ball workspace.
        # Fixed and layout-independent; resolves world X (depth of main scope) and Z at ~3 px/mm.
        _SIDE_VIEW = p.computeViewMatrixFromYawPitchRoll([2.875, 0.0, 3.64], 1.02, 0.0, -25.0, 0.0, 2)
        _SIDE_PROJECTION = p.computeProjectionMatrixFOV(43.0, WIDTH / HEIGHT, 0.04, 20.0)
    return _SIDE_VIEW, _SIDE_PROJECTION


def side_rgb() -> np.ndarray:
    """Render the fixed 640x480 orthogonal side camera via PyBullet TinyRenderer."""
    import pybullet as p

    side_view, side_proj = _side_matrices()
    rgba = p.getCameraImage(
        WIDTH,
        HEIGHT,
        viewMatrix=side_view,
        projectionMatrix=side_proj,
        shadow=1,
        lightDirection=(10, 0, 10),
        renderer=p.ER_TINY_RENDERER,
        flags=p.ER_NO_SEGMENTATION_MASK,
    )[2]
    return np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3])


def side_calibration() -> list[list[float]]:
    """Return 3x4 pixel projection matrix mapping homogeneous world mm -> side-view pixels."""
    side_view, side_proj = _side_matrices()
    view = np.array(side_view, dtype=np.float64).reshape(4, 4, order="F")
    proj = np.array(side_proj, dtype=np.float64).reshape(4, 4, order="F")
    viewport = np.array(
        [[WIDTH / 2.0, 0.0, 0.0, WIDTH / 2.0], [0.0, -HEIGHT / 2.0, 0.0, HEIGHT / 2.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return (viewport @ proj @ view @ np.diag([0.005, 0.005, 0.005, 1.0])).round(8).tolist()


def compute_roi_origin(
    tools: dict[str, Any],
    proj_matrix: list[list[float]] | np.ndarray,
    *,
    view: str = "front",
    crop_w: int = ROI_CROP_W,
    crop_h: int = ROI_CROP_H,
) -> list[int]:
    """Compute deterministic non-privileged ROI crop origin [u0, v0] strictly from measured robot FK."""
    u1, v1 = project_world_mm_to_pixel_float(tools["psm1"]["tip_mm"], proj_matrix)
    u2, v2 = project_world_mm_to_pixel_float(tools["psm2"]["tip_mm"], proj_matrix)
    jaw1_deg = float(tools["psm1"]["jaw_deg"])
    if jaw1_deg > 18.0:
        # Post-release carry: donor opened, center on receiver PSM2 tip with fixed needle-span bias in front view.
        cx, cy = u2, v2
        if view == "front":
            cx -= 24.0
            cy -= 6.0
    else:
        # Donor holds needle: anchor on PSM1 tip, blending slightly toward PSM2 inside the handoff zone.
        if float(np.hypot(u2 - u1, v2 - v1)) <= 100.0:
            cx = 0.65 * u1 + 0.35 * u2
            cy = 0.65 * v1 + 0.35 * v2
        else:
            cx, cy = u1, v1
        if view == "front":
            # Fixed non-privileged front-camera framing offset keeping the full 40 mm needle arc & both jaws centered.
            cx -= 36.0
            cy -= 10.0
    u0 = int(max(0, min(WIDTH - crop_w, round(cx - crop_w / 2.0))))
    v0 = int(max(0, min(HEIGHT - crop_h, round(cy - crop_h / 2.0))))
    return [u0, v0]


def crop_zoom_png_bytes(
    png_bytes: bytes,
    origin_uv: list[int] | tuple[int, int],
    *,
    crop_w: int = ROI_CROP_W,
    crop_h: int = ROI_CROP_H,
    out_w: int = ROI_OUT_W,
    out_h: int = ROI_OUT_H,
) -> bytes:
    """Crop a (crop_w x crop_h) window at origin_uv from a 640x480 PNG and zoom bicubically to (out_w x out_h)."""
    u0, v0 = int(origin_uv[0]), int(origin_uv[1])
    with Image.open(BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        cropped = rgb.crop((u0, v0, u0 + crop_w, v0 + crop_h))
        zoomed = cropped.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
    buf = BytesIO()
    zoomed.save(buf, format="PNG")
    return buf.getvalue()


def build_roi_dual_observation(
    front_png: bytes,
    side_png: bytes,
    state: dict[str, Any],
    side_matrix: list[list[float]],
) -> tuple[list[bytes], dict[str, Any]]:
    """Build non-privileged 3.33x wrist-FK stereo ROI crops and metadata without reading any needle state."""
    front_origin = compute_roi_origin(state["tools"], state["world_mm_to_pixel"], view="front")
    side_origin = compute_roi_origin(state["tools"], side_matrix, view="side")
    front_roi_png = crop_zoom_png_bytes(front_png, front_origin)
    side_roi_png = crop_zoom_png_bytes(side_png, side_origin)
    dual_state = dict(state)
    dual_state["world_mm_to_pixel_side"] = side_matrix
    dual_state["task_version"] = "stereo-handoff-v3"
    dual_state["roi"] = {
        "crop_size_px": [ROI_CROP_W, ROI_CROP_H],
        "out_size_px": [ROI_OUT_W, ROI_OUT_H],
        "front_origin_px": front_origin,
        "side_origin_px": side_origin,
    }
    return [front_roi_png, side_roi_png], dual_state


def observe_dual_view(
    env,
    step: int,
    *,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
) -> tuple[list[bytes], dict[str, Any]]:
    """Capture both the main endoscope RGB view and the fixed orthogonal side RGB view (optionally 3.5x ROI)."""
    from competition_prep.needle_transfer.stock_episode import actor

    front_png, state = actor.observe(env, step)
    buf = BytesIO()
    Image.fromarray(side_rgb()).save(buf, format="PNG")
    side_png = buf.getvalue()
    side_matrix = side_calibration()
    if stereo_v3:
        return build_roi_dual_observation(front_png, side_png, state, side_matrix)
    dual_state = dict(state)
    dual_state["world_mm_to_pixel_side"] = side_matrix
    if stereo_v2:
        dual_state["task_version"] = "stereo-v2"
    return [front_png, side_png], dual_state

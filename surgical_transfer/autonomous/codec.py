"""Sensor-to-action-chunk codec for end-to-end autonomous surgical needle control."""

import json
import re
from typing import Any

import numpy as np

TASK_ID = "needle-handoff-upward-poke-autonomous-v1"
STEREO_V1_TASK_ID = "needle-handoff-upward-poke-stereo-v1"
STEREO_V2_TASK_ID = "needle-handoff-upward-poke-stereo-v2"
STEREO_HANDOFF_V3_TASK_ID = "needle-handoff-carry-stereo-v3"
EPISODE_STEPS = 50
CHUNK_HORIZON = 5
ROI_CROP_W = 192
ROI_CROP_H = 144
ROI_OUT_W = 640
ROI_OUT_H = 480
QUANTIZATION_SCALE = 1000
JAW_INDICES = (4, 9)
MOTION_INDICES = (0, 1, 2, 3, 5, 6, 7, 8)
ASSISTANT_TURN_PREFIX = "<|turn>model\n<|channel>thought\n<channel|>"

SYSTEM_PROMPT = (
    "Control two surgical instruments (PSM1 donor, PSM2 receiver) from a fixed 640x480 endoscope image "
    "and measured tool kinematics. PSM1 starts holding a 40 mm curved needle. Present the needle to PSM2 "
    "for a stable crosswise outward bite near 60% of the arc from the sharp point. Open and clear PSM1 "
    "only after PSM2 clamps securely. Maintaining that receiving grip without regrasping, guide the needle "
    "below the 3 mm-radius red target sphere, align the sharp tip upward along its tangent, advance "
    "point-first 0.5-1.2 mm into the underside while keeping the curved shaft outside the sphere, and hold.\n"
    "Respond with ONLY one JSON object (no commentary):\n"
    '{"vision":{"needle_tip_px":[u,v],"bite_px":[u,v],"ball_px":[u,v],"tip_to_ball_tenth_mm":[dx,dy,dz]},'
    '"actions":[[dx1,dy1,dz1,dpitch1,jaw1,dx2,dy2,dz2,dpitch2,jaw2],...]}\n'
    "Provide the next 1 to 5 commands (up to remaining_steps; 0.2 s per command). "
    "Motion channels dx,dy,dz (units of 0.01 mm, range [-1000,1000] = [-10,10] mm) and "
    "dpitch (units of 0.015 deg, range [-1000,1000] = [-15,15] deg) are integers in [-1000,1000]. "
    "Jaw channels jaw1 and jaw2 must be -1 (close) or 1 (open)."
)

STEREO_SYSTEM_PROMPT = (
    "Control two surgical instruments (PSM1 donor, PSM2 receiver) from two fixed calibrated 640x480 endoscope "
    "images (Image 1: front view; Image 2: orthogonal side view resolving depth X and height Z) and measured "
    "tool kinematics. PSM1 starts holding a 40 mm curved needle. Present the needle to PSM2 for a stable "
    "crosswise outward bite near 60% of the arc from the sharp point. Open and clear PSM1 only after PSM2 "
    "clamps securely. Maintaining that receiving grip without regrasping, triangulate the 3 mm-radius red "
    "target sphere in 3D from BOTH views, guide the needle below it, align the sharp tip upward along its "
    "tangent, advance point-first 0.5-1.2 mm into the underside while keeping the curved shaft outside the "
    "sphere, and hold.\n"
    "Respond with ONLY one JSON object (no commentary):\n"
    '{"vision":{"needle_tip_px":[u1,v1],"bite_px":[u1,v1],"ball_px":[u1,v1],'
    '"needle_tip_side_px":[u2,v2],"ball_side_px":[u2,v2],"tip_to_ball_tenth_mm":[dx,dy,dz]},'
    '"actions":[[dx1,dy1,dz1,dpitch1,jaw1,dx2,dy2,dz2,dpitch2,jaw2],...]}\n'
    "Provide the next 1 to 5 commands (up to remaining_steps; 0.2 s per command). "
    "Motion channels dx,dy,dz (units of 0.01 mm, range [-1000,1000] = [-10,10] mm) and "
    "dpitch (units of 0.015 deg, range [-1000,1000] = [-15,15] deg) are integers in [-1000,1000]. "
    "Jaw channels jaw1 and jaw2 must be -1 (close) or 1 (open)."
)

STEREO_V2_SYSTEM_PROMPT = (
    "Control two surgical instruments (PSM1 donor, PSM2 receiver) from two fixed calibrated 640x480 endoscope "
    "images (Image 1: front view; Image 2: orthogonal side view resolving depth X and height Z) and measured "
    "tool kinematics. PSM1 starts holding a 40 mm curved needle. Present the needle to PSM2 for a stable "
    "crosswise outward bite near 60% of the arc from the sharp point. Open and clear PSM1 only after PSM2 "
    "clamps securely. Maintaining that receiving grip without regrasping, triangulate both the 3 mm-radius "
    "red target sphere and the needle's sharp-tip 3D unit tangent from BOTH views, guide the needle below "
    "the sphere, align the sharp tip upward (>=45 deg) along its tangent, advance point-first into the "
    "underside until 0.6-1.1 mm inside the surface while keeping the curved shaft outside, and hold [0,0,0] "
    "ONLY once inside that target depth window.\n"
    "Respond with ONLY one JSON object (no commentary):\n"
    '{"vision":{"needle_tip_px":[u1,v1],"bite_px":[u1,v1],"ball_px":[u1,v1],'
    '"needle_tip_side_px":[u2,v2],"ball_side_px":[u2,v2],'
    '"tip_to_ball_tenth_mm":[dx,dy,dz],"tip_tangent_hundredths":[tx,ty,tz]},'
    '"actions":[[dx1,dy1,dz1,dpitch1,jaw1,dx2,dy2,dz2,dpitch2,jaw2],...]}\n'
    "Provide the next 5 commands (0.2 s per command), driven strictly by visual and kinematic geometry. "
    "Motion channels dx,dy,dz (units of 0.01 mm, range [-1000,1000] = [-10,10] mm) and "
    "dpitch (units of 0.015 deg, range [-1000,1000] = [-15,15] deg) are integers in [-1000,1000]. "
    "Jaw channels jaw1 and jaw2 must be -1 (close) or 1 (open)."
)


STEREO_HANDOFF_V3_SYSTEM_PROMPT = (
    "Control two surgical instruments (PSM1 donor, PSM2 receiver) from two 3.5x-zoomed calibrated "
    "surgical ROI images cropped around measured instrument tips (Image 1: front surgical ROI; "
    "Image 2: orthogonal side surgical ROI resolving depth X and height Z) and measured tool kinematics. "
    "PSM1 starts holding a 40 mm curved needle. Drive PSM1 smoothly to y=6.2 mm (pitch1=-30 deg, "
    "donor_ready=1) while visually servoing PSM2 to the zero-torque 60% arc insertion point "
    "(psm2_to_insert_tenth_mm -> [0,0,0]) at ideal_pitch2_deg, then clamp cleanly (jaw2=-1). "
    "Verify donor_ready=1 and bilateral_clamp_ready=1 BEFORE opening PSM1 (jaw1=1). If PSM2 "
    "misses or closes off-wire (bilateral_clamp_ready=0), keep PSM1 closed (jaw1=-1), re-open PSM2 "
    "(jaw2=1), re-align onto the 60% bite, and re-clamp. After donor release, clear PSM1, separate PSM2 "
    "smoothly, and hold a stationary zero-torque outward surgical carry.\n"
    "Respond with ONLY one JSON object (no commentary):\n"
    '{"vision":{"bite_front_px":[u1,v1],"bite_side_px":[u2,v2],"tip_front_px":[u1,v1],"tip_side_px":[u2,v2],'
    '"psm2_to_insert_tenth_mm":[dx,dy,dz],"ideal_pitch2_deg":p,"donor_ready":d,"bilateral_clamp_ready":b},'
    '"actions":[[dx1,dy1,dz1,dpitch1,jaw1,dx2,dy2,dz2,dpitch2,jaw2],...]}\n'
    "Provide the next 5 commands (0.2 s per command), driven strictly by visual and kinematic geometry. "
    "Motion channels dx,dy,dz (units of 0.01 mm, range [-1000,1000] = [-10,10] mm) and "
    "dpitch (units of 0.015 deg, range [-1000,1000] = [-15,15] deg) are integers in [-1000,1000]. "
    "Jaw channels jaw1 and jaw2 must be -1 (close) or 1 (open)."
)


def system_prompt_for_state(
    state: dict[str, Any] | None = None,
    *,
    stereo: bool = False,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
) -> str:
    """Return the stereo-handoff-v3, stereo-v2, stereo-v1, or monocular system prompt."""
    if stereo_v3 or (state is not None and state.get("task_version") == "stereo-handoff-v3"):
        return STEREO_HANDOFF_V3_SYSTEM_PROMPT
    if stereo_v2 or (state is not None and state.get("task_version") == "stereo-v2"):
        return STEREO_V2_SYSTEM_PROMPT
    if stereo or (state is not None and "world_mm_to_pixel_side" in state):
        return STEREO_SYSTEM_PROMPT
    return SYSTEM_PROMPT

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class ActionFormatError(ValueError):
    """Raised when a model completion does not decode to bounded native motor commands."""


def project_world_mm_to_pixel_float(
    point_mm: list[float] | np.ndarray, matrix: list[list[float]] | np.ndarray
) -> tuple[float, float]:
    """Project homogeneous world-mm coordinates [x, y, z, 1] onto continuous 640x480 image coordinates."""
    proj = np.asarray(matrix, dtype=np.float64) @ np.array([*point_mm[:3], 1.0], dtype=np.float64)
    denom = float(proj[2]) if abs(float(proj[2])) > 1e-9 else 1e-9
    return float(proj[0]) / denom, float(proj[1]) / denom


def project_world_mm_to_pixel(point_mm: list[float] | np.ndarray, matrix: list[list[float]] | np.ndarray) -> list[int]:
    """Project homogeneous world-mm coordinates [x, y, z, 1] onto 640x480 image pixels."""
    u, v = project_world_mm_to_pixel_float(point_mm, matrix)
    return [int(round(u)), int(round(v))]


def project_world_mm_to_roi_pixel(
    point_mm: list[float] | np.ndarray,
    matrix: list[list[float]] | np.ndarray,
    origin_uv: list[int] | tuple[int, int],
    *,
    crop_w: int = ROI_CROP_W,
    crop_h: int = ROI_CROP_H,
    out_w: int = ROI_OUT_W,
    out_h: int = ROI_OUT_H,
) -> list[int]:
    """Project world-mm coordinates directly into zoomed ROI output pixels without integer-truncation jitter."""
    u_full, v_full = project_world_mm_to_pixel_float(point_mm, matrix)
    u_roi = (u_full - float(origin_uv[0])) * (float(out_w) / float(crop_w))
    v_roi = (v_full - float(origin_uv[1])) * (float(out_h) / float(crop_h))
    return [int(round(u_roi)), int(round(v_roi))]


def build_observation_payload(
    state: dict[str, Any],
    *,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
) -> dict[str, Any]:
    """Format non-privileged robot kinematics and camera projection into a compact user JSON payload."""
    is_v3 = stereo_v3 or (state.get("task_version") == "stereo-handoff-v3")
    is_v2 = (not is_v3) and (stereo_v2 or (state.get("task_version") == "stereo-v2"))
    matrix = [[round(float(v), 6) for v in row] for row in state["world_mm_to_pixel"]]
    side_matrix = (
        [[round(float(v), 6) for v in row] for row in state["world_mm_to_pixel_side"]]
        if "world_mm_to_pixel_side" in state
        else None
    )
    if (is_v2 or is_v3) and side_matrix is None:
        raise ValueError("stereo-v2 / stereo-handoff-v3 observation payload requires world_mm_to_pixel_side")
    roi_meta = state.get("roi") if is_v3 else None
    if is_v3:
        if not isinstance(roi_meta, dict) or "front_origin_px" not in roi_meta or "side_origin_px" not in roi_meta:
            raise ValueError("stereo-handoff-v3 observation payload requires non-privileged ROI crop metadata")
        crop_w, crop_h = int(roi_meta["crop_size_px"][0]), int(roi_meta["crop_size_px"][1])
        out_w, out_h = int(roi_meta["out_size_px"][0]), int(roi_meta["out_size_px"][1])
        front_origin = [int(roi_meta["front_origin_px"][0]), int(roi_meta["front_origin_px"][1])]
        side_origin = [int(roi_meta["side_origin_px"][0]), int(roi_meta["side_origin_px"][1])]

    tools_out = {}
    for arm in ("psm1", "psm2"):
        raw = state["tools"][arm]
        eef = [round(float(x), 2) for x in raw["eef_mm"]]
        tip = [round(float(x), 2) for x in raw["tip_mm"]]
        if is_v3:
            entry = {
                "eef_mm": eef,
                "tip_mm": tip,
                "tip_front_px": project_world_mm_to_roi_pixel(
                    tip, matrix, front_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
                ),
                "tip_side_px": project_world_mm_to_roi_pixel(
                    tip, side_matrix, side_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
                ),
                "euler_deg": [round(float(x), 1) for x in raw["euler_deg"]],
                "jaw_deg": round(float(raw["jaw_deg"]), 1),
            }
        else:
            entry = {
                "eef_mm": eef,
                "tip_mm": tip,
                "tip_px": project_world_mm_to_pixel(tip, matrix),
                "euler_deg": [round(float(x), 1) for x in raw["euler_deg"]],
                "jaw_deg": round(float(raw["jaw_deg"]), 1),
            }
            if side_matrix is not None:
                entry["tip_side_px"] = project_world_mm_to_pixel(tip, side_matrix)
        tools_out[arm] = entry
    tip_gap = [
        round(tools_out["psm2"]["tip_mm"][i] - tools_out["psm1"]["tip_mm"][i], 2)
        for i in range(3)
    ]
    if is_v2:
        # Clock-free stereo-v2 contract: omits step and remaining_steps so control is 100% geometry-driven.
        return {
            "task": STEREO_V2_TASK_ID,
            "tools": tools_out,
            "psm2_minus_psm1_tip_mm": tip_gap,
            "world_mm_to_pixel": matrix,
            "world_mm_to_pixel_side": side_matrix,
        }
    if is_v3:
        # Clock-free Markovian stereo-handoff-v3 contract: omits step and remaining_steps so
        # donor presentation, clamping, and bilateral release are 100% geometry- and vision-driven.
        return {
            "task": STEREO_HANDOFF_V3_TASK_ID,
            "roi": {
                "crop_size_px": [crop_w, crop_h],
                "out_size_px": [out_w, out_h],
                "front_origin_px": front_origin,
                "side_origin_px": side_origin,
            },
            "tools": tools_out,
            "psm2_minus_psm1_tip_mm": tip_gap,
            "world_mm_to_pixel": matrix,
            "world_mm_to_pixel_side": side_matrix,
        }
    step = int(state["step"])
    if not 1 <= step <= EPISODE_STEPS:
        raise ValueError(f"Step {step} outside valid episode horizon 1..{EPISODE_STEPS}")
    payload: dict[str, Any] = {
        "task": TASK_ID if side_matrix is None else STEREO_V1_TASK_ID,
        "step": step,
        "remaining_steps": EPISODE_STEPS - step + 1,
        "tools": tools_out,
        "psm2_minus_psm1_tip_mm": tip_gap,
        "world_mm_to_pixel": matrix,
    }
    if side_matrix is not None:
        payload["world_mm_to_pixel_side"] = side_matrix
    return payload


def build_observation_text(state: dict[str, Any], *, stereo_v2: bool = False, stereo_v3: bool = False) -> str:
    """Serialize the non-privileged user observation payload without whitespace."""
    return json.dumps(
        build_observation_payload(state, stereo_v2=stereo_v2, stereo_v3=stereo_v3),
        allow_nan=False,
        separators=(",", ":"),
    )


def quantize_native_action(action: list[float] | np.ndarray) -> list[int]:
    """Convert one 10-channel native [-1, 1] command into integer permille ticks and {-1, 1} jaws."""
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (10,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected 10 finite native controls, got shape {arr.shape}")
    out: list[int] = []
    for idx in range(10):
        val = float(arr[idx])
        if idx in JAW_INDICES:
            out.append(-1 if val < 0.0 else 1)
        else:
            clipped = max(-1.0, min(1.0, val))
            out.append(int(max(-QUANTIZATION_SCALE, min(QUANTIZATION_SCALE, round(clipped * QUANTIZATION_SCALE)))))
    return out


def dequantize_tick_action(tick_action: list[int | float]) -> np.ndarray:
    """Convert one 10-channel integer-tick command into a native [-1, 1] float64 vector."""
    if not isinstance(tick_action, list) or len(tick_action) != 10:
        raise ActionFormatError("Each action step must be a JSON array of 10 numbers")
    out = np.zeros(10, dtype=np.float64)
    for idx, val in enumerate(tick_action):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
            raise ActionFormatError(f"Channel {idx} must be a finite number")
        if idx in JAW_INDICES:
            if val not in (-1, 1, -1.0, 1.0):
                raise ActionFormatError(f"Jaw channel {idx} must be -1 or 1, got {val}")
            out[idx] = -1.0 if val < 0 else 1.0
        else:
            if not -QUANTIZATION_SCALE <= float(val) <= QUANTIZATION_SCALE:
                raise ActionFormatError(
                    f"Motion channel {idx} value {val} outside [-{QUANTIZATION_SCALE}, {QUANTIZATION_SCALE}]"
                )
            out[idx] = float(val) / float(QUANTIZATION_SCALE)
    return out


def encode_assistant_target(vision: dict[str, Any], native_actions: list[list[float] | np.ndarray]) -> str:
    """Encode grounded visual keypoints and a K-step native action chunk as compact JSON."""
    if not 1 <= len(native_actions) <= CHUNK_HORIZON:
        raise ValueError(f"Action chunk length {len(native_actions)} outside 1..{CHUNK_HORIZON}")
    if "bite_front_px" in vision:
        vision_out: dict[str, Any] = {
            "bite_front_px": [int(x) for x in vision["bite_front_px"]],
            "bite_side_px": [int(x) for x in vision["bite_side_px"]],
            "tip_front_px": [int(x) for x in vision["tip_front_px"]],
            "tip_side_px": [int(x) for x in vision["tip_side_px"]],
            "psm2_to_insert_tenth_mm": [int(x) for x in vision["psm2_to_insert_tenth_mm"]],
            "ideal_pitch2_deg": int(round(float(vision["ideal_pitch2_deg"]))),
            "donor_ready": 1 if bool(vision.get("donor_ready", 0)) else 0,
            "bilateral_clamp_ready": 1 if bool(vision["bilateral_clamp_ready"]) else 0,
        }
    else:
        vision_out = {
            "needle_tip_px": [int(x) for x in vision["needle_tip_px"]],
            "bite_px": [int(x) for x in vision["bite_px"]],
            "ball_px": [int(x) for x in vision["ball_px"]],
        }
        if "needle_tip_side_px" in vision and "ball_side_px" in vision:
            vision_out["needle_tip_side_px"] = [int(x) for x in vision["needle_tip_side_px"]]
            vision_out["ball_side_px"] = [int(x) for x in vision["ball_side_px"]]
        vision_out["tip_to_ball_tenth_mm"] = [int(x) for x in vision["tip_to_ball_tenth_mm"]]
        if "tip_tangent_hundredths" in vision:
            vision_out["tip_tangent_hundredths"] = [int(x) for x in vision["tip_tangent_hundredths"]]
    payload = {
        "vision": vision_out,
        "actions": [quantize_native_action(step) for step in native_actions],
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":"))


def parse_action_chunk(raw_text: str) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Parse a model reply into 1..CHUNK_HORIZON native 10-DoF float64 action vectors and metadata."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ActionFormatError("Empty assistant response")
    text = raw_text.strip()
    fenced = False
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
        fenced = True
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ActionFormatError("Response is not valid JSON") from exc

    vision = None
    if isinstance(parsed, dict):
        if "actions" not in parsed:
            raise ActionFormatError("JSON object response must contain 'actions'")
        raw_actions = parsed["actions"]
        if isinstance(parsed.get("vision"), dict):
            vision = parsed["vision"]
    elif isinstance(parsed, list):
        raw_actions = parsed
    else:
        raise ActionFormatError("Response JSON must be an object with 'actions' or an array")

    if not isinstance(raw_actions, list) or not raw_actions:
        raise ActionFormatError("'actions' must be a non-empty array")

    # Accept either a single 10-number step [dx1,...] or a multi-step chunk [[dx1,...], ...].
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_actions):
        steps_raw = [raw_actions]
    else:
        steps_raw = raw_actions

    if len(steps_raw) > CHUNK_HORIZON:
        steps_raw = steps_raw[:CHUNK_HORIZON]

    actions = [dequantize_tick_action(step) for step in steps_raw]
    return actions, {"fenced_json": fenced, "chunk_length": len(actions), "vision": vision}

"""Privileged Linux trajectory, perturbation-recovery, and preference-fork generator for training only."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .codec import (
    CHUNK_HORIZON,
    EPISODE_STEPS,
    ROI_CROP_H,
    ROI_CROP_W,
    ROI_OUT_H,
    ROI_OUT_W,
    encode_assistant_target,
    project_world_mm_to_pixel,
    project_world_mm_to_roi_pixel,
    quantize_native_action,
    dequantize_tick_action,
)
from .surgeon_rubric import score_surgeon_episode

CANDIDATE_INSERTION_PITCHES = (62.0, 70.0, 56.0, 76.0, 50.0, 82.0)
OPEN_DEV_LAYOUTS = tuple(range(8846101, 8846109))
OPEN_VAL_EXTRA_LAYOUTS = tuple(range(8900001, 8900025))
OPEN_VAL_32_LAYOUTS = OPEN_DEV_LAYOUTS + OPEN_VAL_EXTRA_LAYOUTS
OFFICIAL_COHORT1_SEEDS = (
    7814201, 7814202, 7814203, 7814204,
    7814211, 7814212, 7814213, 7814214,
    7814221, 7814222, 7814223, 7814224,
)
PROSPECTIVE_COHORT2_SEEDS = (
    7914201, 7914202, 7914203, 7914204,
    7914211, 7914212, 7914213, 7914214,
    7914221, 7914222, 7914223, 7914224,
)
PROSPECTIVE_COHORT3_SEEDS = (
    9814201, 9814202, 9814203, 9814204,
    9814211, 9814212, 9814213, 9814214,
    9814221, 9814222, 9814223, 9814224,
)
FRESH_UNSEEN_48_SEEDS = tuple(range(8100001, 8100049))
RING_RESERVED_SEEDS = (821001,)

NOMINAL_SEED_START = 3100001
APPROACH_RECOVERY_SEED_START = 3101001
POKE_RECOVERY_SEED_START = 3102001
SMPO_SEED_START = 3103001
VALIDATION_SEED_START = 3105001
EARLY_RECOVERY_SEED_START = 3201001
LATE_POKE_RECOVERY_SEED_START = 3204001
TARGET_SHIFT_SEED_START = 4100001
POKE3D_SEED_START = 4200001

# Disjoint fresh seed blocks for v8 state-driven stereo-v2 full-episode dataset (5100001+)
V8_NOMINAL_SEED_START = 5100001
V8_EARLY_RECOVERY_SEED_START = 5110001
V8_APPROACH_RECOVERY_SEED_START = 5120001
V8_POKE_RECOVERY_SEED_START = 5130001
V8_LATE_POKE_RECOVERY_SEED_START = 5140001
V8_VALIDATION_SEED_START = 5150001
V8_SMPO_SEED_START = 5160001

# Disjoint fresh seed blocks for v9 hybrid stereo-v1 --state-poke continuation (6100001+)
V9_NOMINAL_SEED_START = 6100001
V9_EARLY_RECOVERY_SEED_START = 6110001
V9_APPROACH_RECOVERY_SEED_START = 6120001
V9_POKE_RECOVERY_SEED_START = 6130001
V9_LATE_POKE_RECOVERY_SEED_START = 6140001
V9_TILTED_POKE_SEED_START = 6150001
V9_VALIDATION_SEED_START = 6160001
V9_SMPO_SEED_START = 6170001

# Disjoint fresh seed blocks for v10 guarded stereo-v1 dataset (7100001..7199999)
V10_NOMINAL_SEED_START = 7100001
V10_MISSED_BITE_SEED_START = 7110001
V10_APPROACH_RECOVERY_SEED_START = 7120001
V10_POKE_RECOVERY_SEED_START = 7130001
V10_LATE_POKE_RECOVERY_SEED_START = 7140001
V10_TILTED_POKE_SEED_START = 7150001
V10_POKE3D_SEED_START = 7160001
V10_VALIDATION_SEED_START = 7170001
V10_SMPO_SEED_START = 7175001
V10_ONPOLICY_MINE_SEED_START = 7180001
V10_REFINEMENT_SEED_START = 7190001

# Disjoint fresh seed blocks for v12 stereo-handoff-v3 dataset (9100001..9199999)
V12_NOMINAL_SEED_START = 9100001
V12_APPROACH_PERTURB_SEED_START = 9120001
V12_MISSED_BITE_SEED_START = 9140001
V12_ONPOLICY_MINE_SEED_START = 9150001
V12_VALIDATION_SEED_START = 9170001
V12_SMPO_SEED_START = 9180001

V12_TEACHER_PITCHES = (72.0, 68.0, 64.0, 76.0, 56.0, 50.0)
V12_TEACHER_BITE_FRACS = (0.60, 0.58, 0.62)
V12_TEACHER_DX_OFFSETS = (0.0, -0.8, 0.8)
V12_TEACHER_CANDIDATES: tuple[tuple[float, float, float], ...] = (
    (72.0, 0.60, 0.0),
    (68.0, 0.60, 0.0),
    (64.0, 0.60, 0.0),
    (76.0, 0.60, 0.0),
    (56.0, 0.60, 0.0),
    (72.0, 0.60, -0.8),
    (72.0, 0.60, 0.8),
    (68.0, 0.60, 0.8),
)


def resolve_protected_seeds(project_root: Path) -> set[int]:
    """Collect every sealed evaluation, prospective cohort, open-val, unseen-48, ring, holdout, and calibration seed."""
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from competition_prep.needle_transfer import submission_eval

    protected: set[int] = {
        0,
        841101,
        841102,
        *OPEN_VAL_32_LAYOUTS,
        *OFFICIAL_COHORT1_SEEDS,
        *PROSPECTIVE_COHORT2_SEEDS,
        *PROSPECTIVE_COHORT3_SEEDS,
        *FRESH_UNSEEN_48_SEEDS,
        *RING_RESERVED_SEEDS,
    }
    protected.update(*submission_eval.SCHEDULE.values())
    try:
        from competition_prep.needle_transfer import replay_benchmark
        from competition_prep.needle_transfer.tip_task import FAMILIES

        protected.update(FAMILIES.values())
        protected.update(replay_benchmark.LAYOUTS)
    except ImportError:
        pass
    for rel in ("competition_prep/needle/holdout.json", "competition_prep/needle_transfer/low-dose-holdout.json"):
        protected.update(json.loads((project_root / rel).read_bytes())["seeds"])
    return protected


def reject_overlapping_seeds(seeds: list[int] | set[int], project_root: Path) -> None:
    """Raise if any requested training or validation seed overlaps a protected seed."""
    overlap = sorted(set(seeds) & resolve_protected_seeds(project_root))
    if overlap:
        raise ValueError(f"Training/validation seeds overlap protected layouts: {overlap[:10]}")


def _needle_keypoints(env, state: dict[str, Any], *, include_tangent: bool = False) -> dict[str, list[int]]:
    """Compute grounded pixel, 0.1 mm vector, and optional 3D tip tangent labels (training only)."""
    from measurements import centerline, p, rotation

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quat)
    tangent = axes[:, 0]
    tip_mm = (np.asarray(origin) + axes @ centerline(0.0)) * (1000.0 / env.SCALING)
    bite_mm = (np.asarray(origin) + axes @ centerline(0.60)) * (1000.0 / env.SCALING)
    ball_mm = np.asarray(env.goal, dtype=np.float64) * (1000.0 / env.SCALING)
    matrix = state["world_mm_to_pixel"]
    tip_to_ball_tenth = [int(round((ball_mm[i] - tip_mm[i]) * 10.0)) for i in range(3)]
    out: dict[str, list[int]] = {
        "needle_tip_px": project_world_mm_to_pixel(tip_mm, matrix),
        "bite_px": project_world_mm_to_pixel(bite_mm, matrix),
        "ball_px": project_world_mm_to_pixel(ball_mm, matrix),
    }
    if "world_mm_to_pixel_side" in state:
        side_matrix = state["world_mm_to_pixel_side"]
        out["needle_tip_side_px"] = project_world_mm_to_pixel(tip_mm, side_matrix)
        out["ball_side_px"] = project_world_mm_to_pixel(ball_mm, side_matrix)
    out["tip_to_ball_tenth_mm"] = tip_to_ball_tenth
    if include_tangent or state.get("task_version") == "stereo-v2":
        out["tip_tangent_hundredths"] = [int(round(float(tangent[i]) * 100.0)) for i in range(3)]
    return out


def _handoff_v3_vision(
    env,
    state: dict[str, Any],
    *,
    pitch_ins: float,
    bite_frac: float = 0.60,
    dx_offset: float = 0.0,
) -> dict[str, Any]:
    """Compute grounded stereo-handoff-v3 ROI keypoints, 3D bite vector, target pitch, and clamp gate (training only)."""
    from measurements import centerline, p, rotation

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quat)
    scale_mm = 1000.0 / env.SCALING
    tip_mm = (np.asarray(origin) + axes @ centerline(0.0)) * scale_mm
    bite_mm = (np.asarray(origin) + axes @ centerline(bite_frac)) * scale_mm
    insert_pt = bite_mm - np.array([6.8 + dx_offset, 0.0, 0.0], dtype=np.float64)
    receiver_eef = np.asarray(state["tools"]["psm2"]["eef_mm"], dtype=np.float64)

    roi = state["roi"]
    crop_w, crop_h = int(roi["crop_size_px"][0]), int(roi["crop_size_px"][1])
    out_w, out_h = int(roi["out_size_px"][0]), int(roi["out_size_px"][1])
    front_origin = roi["front_origin_px"]
    side_origin = roi["side_origin_px"]
    front_mat = state["world_mm_to_pixel"]
    side_mat = state["world_mm_to_pixel_side"]

    contacts = p.getContactPoints(bodyA=env.obj_id)
    psm2_jaw_contacts = {pt[4] for pt in contacts if pt[2] == env.psm2.body and pt[4] in (6, 7)}
    donor_eef = np.asarray(state["tools"]["psm1"]["eef_mm"], dtype=np.float64)
    pitch1_deg = float(state["tools"]["psm1"]["euler_deg"][1])
    jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
    jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))
    dist_to_insert = float(np.linalg.norm(receiver_eef - insert_pt))
    donor_ready = (jaw1_deg > 18.0) or (abs(float(donor_eef[1]) - 6.2) <= 1.2 and abs(pitch1_deg - (-30.0)) <= 6.0)
    bilateral_ready = (
        (jaw2_deg <= 18.0)
        and (psm2_jaw_contacts == {6, 7})
        and ((jaw1_deg > 18.0) or (donor_ready and dist_to_insert <= 2.6))
    )

    return {
        "bite_front_px": project_world_mm_to_roi_pixel(
            bite_mm, front_mat, front_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
        ),
        "bite_side_px": project_world_mm_to_roi_pixel(
            bite_mm, side_mat, side_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
        ),
        "tip_front_px": project_world_mm_to_roi_pixel(
            tip_mm, front_mat, front_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
        ),
        "tip_side_px": project_world_mm_to_roi_pixel(
            tip_mm, side_mat, side_origin, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h
        ),
        "psm2_to_insert_tenth_mm": [int(round((insert_pt[i] - receiver_eef[i]) * 10.0)) for i in range(3)],
        "ideal_pitch2_deg": int(round(pitch_ins)),
        "donor_ready": 1 if donor_ready else 0,
        "bilateral_clamp_ready": 1 if bilateral_ready else 0,
    }


def compute_expert_action(
    env,
    obs: dict[str, Any],
    tick: int,
    targets: dict[str, Any],
    *,
    pitch_ins: float = 62.0,
    bite_frac: float = 0.60,
    mode: str = "nominal",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute one native 10-DoF command and whether this step belongs to supervised trajectory labels."""
    from measurements import centerline, p, rotation

    if tick < 14:
        if mode == "perturb_early" and tick in (4, 5):
            if "pert_early" not in targets:
                assert rng is not None
                targets["pert_early"] = rng.uniform(
                    [-0.30, -0.35, -0.25, -0.45, -0.35, -0.35, -0.35, -0.45],
                    [0.30, 0.35, 0.25, 0.45, 0.35, 0.35, 0.35, 0.45],
                )
            pe = targets["pert_early"]
            act = np.zeros(10, dtype=np.float64)
            act[0:4] = pe[0:4]
            act[4] = -1.0
            act[5:9] = pe[4:8]
            act[9] = 1.0
            return act, False
        act = env.get_oracle_action(obs).copy()
        for jaw in (4, 9):
            act[jaw] = -1.0 if act[jaw] < 0 else 1.0
        supervise_early = (mode == "nominal") or (mode == "perturb_early" and tick >= 6)
        return act, supervise_early

    state = obs["observation"]
    donor, receiver = state[:3] * 200.0, state[7:10] * 200.0
    goal_mm = obs["desired_goal"] * 200.0

    if "donor" not in targets:
        targets["donor"] = donor.copy()
        targets["donor"][1] = 6.2
    d = targets["donor"]

    if mode == "perturb_approach" and tick in (15, 16):
        if "pert_vec" not in targets:
            assert rng is not None
            targets["pert_vec"] = rng.uniform([-0.38, -0.38, -0.38, -0.50], [0.38, 0.38, 0.38, 0.50])
        pv = targets["pert_vec"]
        action = np.zeros(10, dtype=np.float64)
        action[:3] = np.clip((d - donor) / 10.0, -0.55, 0.55)
        action[5:8] = pv[:3]
        action[8] = pv[3]
        action[4], action[9] = -1.0, 1.0
        return action, False

    if mode == "perturb_poke" and tick in (30, 31):
        if "pert_poke" not in targets:
            assert rng is not None
            targets["pert_poke"] = rng.uniform([-0.38, -0.38, -0.30, -0.35], [0.38, 0.38, 0.30, 0.35])
        pv = targets["pert_poke"]
        d_clear = d + [-5.0, 26.0, 5.0]
        action = np.zeros(10, dtype=np.float64)
        action[:3] = np.clip((d_clear - donor) / 10.0, -0.55, 0.55)
        action[5:8] = pv[:3]
        action[8] = pv[3]
        action[4], action[9] = 1.0, -1.0
        return action, False

    if mode == "perturb_late_poke":
        if "pert_late_window" not in targets:
            assert rng is not None
            # 4-quadrant balanced perturbation at ticks (41,42) or (42,43) so steps 44 and 45
            # both get dense +-X and +-Y visual steering examples directly matching 3D probe & poke!
            targets["pert_late_window"] = (41, 42) if int(rng.integers(0, 2)) == 0 else (42, 43)
            quad = int(rng.integers(0, 4))
            if quad == 0:
                # Push needle to -X -> tip_to_ball_x > +5 mm -> strong +dx2 recovery
                targets["pert_late"] = np.array([
                    float(rng.uniform(-0.75, -0.38)),
                    float(rng.uniform(-0.35, 0.35)),
                    float(rng.uniform(-0.20, 0.25)),
                    float(rng.uniform(-0.15, 0.15)),
                ])
            elif quad == 1:
                # Push needle to +X -> tip_to_ball_x < -3 mm -> strong -dx2 recovery
                targets["pert_late"] = np.array([
                    float(rng.uniform(0.38, 0.75)),
                    float(rng.uniform(-0.35, 0.35)),
                    float(rng.uniform(-0.20, 0.25)),
                    float(rng.uniform(-0.15, 0.15)),
                ])
            elif quad == 2:
                # Push needle to -Y -> tip_to_ball_y > +4 mm -> strong +dy2 recovery
                targets["pert_late"] = np.array([
                    float(rng.uniform(-0.35, 0.35)),
                    float(rng.uniform(-0.78, -0.38)),
                    float(rng.uniform(-0.20, 0.25)),
                    float(rng.uniform(-0.15, 0.15)),
                ])
            else:
                # Push needle to +Y (and optionally +Z) -> tip_to_ball_y < -4 mm -> strong -dy2 recovery
                targets["pert_late"] = np.array([
                    float(rng.uniform(-0.35, 0.35)),
                    float(rng.uniform(0.38, 0.78)),
                    float(rng.uniform(-0.15, 0.45)),
                    float(rng.uniform(-0.15, 0.15)),
                ])
        if tick in targets["pert_late_window"]:
            pv = targets["pert_late"]
            d_clear = d + [-5.0, 26.0, 5.0]
            action = np.zeros(10, dtype=np.float64)
            action[:3] = np.clip((d_clear - donor) / 10.0, -0.55, 0.55)
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[4], action[9] = 1.0, -1.0
            return action, False

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    site_mm = (np.asarray(origin) + rotation(quat) @ centerline(bite_frac)) * 200.0

    if tick < 19:
        r = receiver + [-3.0, 0.0, 0.0]
        if mode in ("perturb_approach", "dagger"):
            targets["receiver"] = site_mm - [6.8, 0.0, 0.0]
            r = targets["receiver"] - [8.0, 0.0, 0.0]
    elif tick < 24:
        if tick == 19 or mode in ("perturb_approach", "dagger"):
            targets["receiver"] = site_mm - [6.8, 0.0, 0.0]
        r = targets["receiver"] - [8.0, 0.0, 0.0]
    elif tick == 24:
        if mode in ("perturb_approach", "dagger"):
            targets["receiver"] = site_mm - [6.8, 0.0, 0.0]
        r = targets["receiver"]
    elif tick < 27:
        if tick == 25:
            targets["receiver"] = receiver.copy()
        r = targets["receiver"]
    elif tick < 30:
        r = targets["receiver"]
    else:
        if "receiver" not in targets:
            targets["receiver"] = receiver.copy()
        d = d + [-5.0, 26.0, 5.0]
        r = targets["receiver"] + [1.0, -25.0, 8.0]

    target_pitch_2 = pitch_ins if tick < 30 else 70.0
    if tick >= 34 and goal_mm[2] < 729.0:
        target_pitch_2 = float(np.clip(50.0 + (goal_mm[2] - 720.0) * (20.0 / 9.0), 46.0, 70.0))

    action = np.zeros(10, dtype=np.float64)
    action[:3] = np.clip((d - donor) / 10.0, -0.55, 0.55)
    action[5:8] = np.clip((r - receiver) / 10.0, -0.55, 0.55)
    action[8] = np.clip((target_pitch_2 - np.degrees(state[11])) / 15.0, -1.0, 1.0)
    action[4], action[9] = (-1.0 if tick < 27 else 1.0), (1.0 if tick < 25 else -1.0)

    if tick >= 32:
        t1 = tick + 1
        pos, q = p.getLinkState(env.obj_id, 0)[4:6]
        axes = rotation(q)
        tangent = axes[:, 0]
        tip_mm = (pos - 0.02 * env.SCALING * axes[:, 1]) * 200.0
        rel = tip_mm - goal_mm
        if t1 <= 40:
            target = -8.2 * tangent
            target[1] = -15.0 if (abs(rel[2]) < 5.0 and rel[1] < -4.0) else 15.0
        elif t1 <= 44:
            target = -8.2 * tangent
        else:
            dist = max(2.0, 8.2 - 1.55 * (t1 - 44))
            target = -dist * tangent
        action[5:8] = np.clip((target - rel) / 10.0, -0.7, 0.7)

    supervise = True
    if mode == "perturb_approach" and tick < 17:
        supervise = False
    elif mode == "perturb_poke" and tick < 32:
        supervise = False
    elif mode == "perturb_late_poke" and tick <= targets.get("pert_late_window", (42, 43))[1]:
        supervise = False
    return action, supervise


def compute_expert_action_v2(
    env,
    obs: dict[str, Any],
    tick: int,
    targets: dict[str, Any],
    *,
    pitch_ins: float = 62.0,
    bite_frac: float = 0.60,
    mode: str = "nominal",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool, str]:
    """Pure state/geometry-triggered 10-DoF expert for stereo-v2 (zero step-clock conditioning).

    Returns (action, is_bump_tick, phase_tag). Every control transition is driven strictly by
    observable jaw angles, tool positions, needle 3D tip tangent, and tip-to-ball vector.
    """
    from measurements import centerline, p, rotation

    state = obs["observation"]
    donor = state[:3] * 200.0
    receiver = state[7:10] * 200.0
    pitch1_deg = float(np.degrees(state[4]))
    pitch2_deg = float(np.degrees(state[11]))
    jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
    jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))
    goal_mm = obs["desired_goal"] * 200.0

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quat)
    tangent = axes[:, 0]
    tip_mm = (np.asarray(origin) + axes @ centerline(0.0)) * 200.0
    site_mm = (np.asarray(origin) + axes @ centerline(bite_frac)) * 200.0
    rel = tip_mm - goal_mm
    distance = float(np.linalg.norm(rel))
    depth = 3.0 - distance

    tips = [p.getLinkState(a.body, a.TIP_LINK_INDEX)[4] for a in (env.psm1, env.psm2)]
    tip_gap_mm = float(np.linalg.norm(np.subtract(*tips)) * 200.0)

    # Optional controlled perturbations injected during training episodes (marked is_bump_tick=True).
    if mode == "perturb_early" and tick in (3, 4):
        if "pert_early" not in targets:
            assert rng is not None
            targets["pert_early"] = rng.uniform(
                [-0.28, -0.32, -0.25, -0.40, -0.35, -0.35, -0.35, -0.45],
                [0.28, 0.32, 0.25, 0.40, 0.35, 0.35, 0.35, 0.45],
            )
        pe = targets["pert_early"]
        act = np.zeros(10, dtype=np.float64)
        act[0:4] = pe[0:4]
        act[4] = -1.0
        act[5:9] = pe[4:8]
        act[9] = 1.0
        return act, True, "bump_early"

    insert_pt = site_mm - np.array([6.8, 0.0, 0.0], dtype=np.float64)
    pre_insert_pt = site_mm - np.array([14.8, 0.0, 0.0], dtype=np.float64)

    # --- PHASE 3: Donor open (>18 deg) and receiver closed (<=18 deg) -> Clear donor + Carry/Stage/Strike/Hold ---
    if jaw1_deg > 18.0 and jaw2_deg <= 18.0:
        d_clear_y = 32.2
        action = np.zeros(10, dtype=np.float64)
        if donor[1] < 30.5:
            d_target = np.array([donor[0] - 1.5, d_clear_y, donor[2] + 1.5], dtype=np.float64)
            action[:3] = np.clip((d_target - donor) / 10.0, -0.55, 0.55)
        action[4], action[9] = 1.0, -1.0

        # Wait 1 tick for SurRoL to activate the receiver grasp constraint after donor opens:
        # donor starts clearing (+Y from 6.2 -> ~10.5 mm) while receiver holds stationary (zero state ambiguity!).
        if donor[1] < 9.5:
            return action, False, "activate_hold"

        # Post-handoff carry bump (mode == "perturb_poke")
        if mode == "perturb_poke":
            if "bump_poke_start" not in targets and tip_gap_mm >= 12.0:
                targets["bump_poke_start"] = tick
                assert rng is not None
                targets["pert_poke"] = rng.uniform([-0.42, -0.42, -0.32, -0.30], [0.42, 0.42, 0.32, 0.30])
            b0 = targets.get("bump_poke_start")
            if b0 is not None and tick in (b0, b0 + 1):
                pv = targets["pert_poke"]
                action[5:8] = pv[:3]
                action[8] = pv[3]
                return action, True, "bump_poke"

        # Late-poke 4-quadrant offset or lag pullback bump (mode == "perturb_late_poke")
        stage_pt = -8.2 * tangent
        hold_pt = -2.15 * tangent
        axial = float(rel @ tangent)
        perp_vec = rel - axial * tangent
        perp_err = float(np.linalg.norm(perp_vec))

        if mode == "perturb_late_poke":
            if "bump_late_start" not in targets and tip_gap_mm >= 12.0 and rel[2] <= stage_pt[2] + 3.5 and distance <= 12.0:
                targets["bump_late_start"] = tick
                assert rng is not None
                kind = int(rng.integers(0, 5))
                if kind == 0:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.68, -0.35)), float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 1:
                    targets["pert_late"] = np.array([float(rng.uniform(0.35, 0.68)), float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 2:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.70, -0.35)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 3:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.30, 0.30)), float(rng.uniform(0.35, 0.70)), float(rng.uniform(-0.20, 0.15)), 0.0])
                else:
                    # Pull back along -tangent to create a late-stage lagging recovery (must advance at step 46..49!)
                    back = -float(rng.uniform(0.30, 0.55)) * tangent
                    targets["pert_late"] = np.array([back[0], back[1], back[2], 0.0])
            b0 = targets.get("bump_late_start")
            if b0 is not None and tick in (b0, b0 + 1):
                pv = targets["pert_late"]
                action[5:8] = pv[:3]
                action[8] = pv[3]
                return action, True, "bump_late_poke"

        target_pitch_2 = 70.0
        if goal_mm[2] < 729.0:
            target_pitch_2 = float(np.clip(50.0 + (goal_mm[2] - 720.0) * (20.0 / 9.0), 46.0, 70.0))
        action[8] = np.clip((target_pitch_2 - pitch2_deg) / 15.0, -1.0, 1.0)

        # Immediately after donor release, separate slightly if tips are still close (< 11 mm).
        if tip_gap_mm < 11.0:
            action[5:8] = np.clip(np.array([0.0, -0.45, 0.15], dtype=np.float64), -0.55, 0.55)
            return action, False, "carry_separate"

        # 3a. HOLD: Strictly inside target depth window [0.55, 1.25] mm below the sphere!
        if 0.55 <= depth <= 1.25 and rel[2] <= -1.2 and perp_err <= 1.4:
            action[5:8] = 0.0
            action[8] = 0.0
            return action, False, "poke_hold"

        # 3b. DEEPEN: Entered bottom cap shallowly (0.0 <= depth < 0.55) -> advance strictly along +tangent!
        if 0.0 <= depth < 0.55 and rel[2] <= -1.2:
            step_mm = min(1.1, max(0.25, 0.85 - depth))
            action[5:8] = np.clip((step_mm * tangent) / 10.0, -0.25, 0.25)
            action[8] = 0.0
            return action, False, "poke_deepen"

        # 3c. STRIKE: Tightly aligned on -tangent ray below ball & wrist pitch settled -> advance along +tangent!
        if perp_err <= 0.80 and -9.5 <= axial < -2.15 and abs(pitch2_deg - target_pitch_2) <= 2.5:
            rem = -2.15 - axial
            step_ax = min(1.55, max(0.0, rem))
            lat_gain = 0.75 if distance > 4.2 else 0.0
            delta_mm = step_ax * tangent - lat_gain * perp_vec
            action[5:8] = np.clip(delta_mm / 10.0, -0.35, 0.35)
            if distance <= 5.5:
                action[8] = 0.0
            return action, False, "poke_strike"

        # 3d. STAGE BELOW: Safely below sphere height -> converge directly onto stage_pt = -8.2 * tangent.
        if rel[2] <= stage_pt[2] + 3.5:
            action[5:8] = np.clip((stage_pt - rel) / 10.0, -0.70, 0.70)
            return action, False, "poke_stage"

        # 3e. CLEAR AROUND: Too high near equator -> drop down in Z while staying laterally clear (±15 mm).
        clear_pt = stage_pt.copy()
        clear_pt[1] = -15.0 if (abs(rel[2]) < 5.0 and rel[1] < -4.0) else 15.0
        action[5:8] = np.clip((clear_pt - rel) / 10.0, -0.70, 0.70)
        return action, False, "poke_clear"

    # --- PHASE 2: Both jaws closed AT the needle insertion site -> Hold steady & open donor ---
    if jaw1_deg <= 18.0 and jaw2_deg <= 18.0 and float(np.linalg.norm(receiver - insert_pt)) <= 4.5:
        action = np.zeros(10, dtype=np.float64)
        action[4], action[9] = 1.0, -1.0
        return action, False, "donor_release"

    # --- PHASE 1: Pre-handoff (donor holds needle, receiver open or at t=0 reset) ---
    # 1a. Donor still moving from initial tray pose to center presentation pose.
    if donor[1] > 19.0 or abs(pitch1_deg - (-30.0)) > 6.0 or jaw2_deg <= 18.0:
        act = env.get_oracle_action(obs).copy()
        act[4] = -1.0
        act[9] = 1.0
        return act, False, "present"

    # 1b. Donor holds needle steady at y=6.2 mm while receiver approaches, inserts, and clamps 60% bite.
    action = np.zeros(10, dtype=np.float64)
    action[1] = float(np.clip((6.2 - donor[1]) / 10.0, -0.55, 0.55))
    action[3] = float(np.clip((-30.0 - pitch1_deg) / 15.0, -1.0, 1.0))
    action[4] = -1.0

    # Controlled approach bump (mode == "perturb_approach")
    if mode == "perturb_approach":
        if "bump_app_start" not in targets:
            targets["bump_app_start"] = tick
            assert rng is not None
            targets["pert_vec"] = rng.uniform([-0.38, -0.38, -0.38, -0.45], [0.38, 0.38, 0.38, 0.45])
        b0 = targets["bump_app_start"]
        if tick in (b0, b0 + 1):
            pv = targets["pert_vec"]
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[9] = 1.0
            return action, True, "bump_approach"

    action[8] = float(np.clip((pitch_ins - pitch2_deg) / 15.0, -1.0, 1.0))

    # 1c. CLAMP: Receiver straddling 60% bite at target pitch & donor settled at y~6.2 -> hold & close jaw2!
    if (
        abs(donor[1] - 6.2) <= 1.2
        and float(np.linalg.norm(receiver - insert_pt)) <= 1.6
        and abs(pitch2_deg - pitch_ins) <= 5.0
    ):
        action[5:8] = 0.0
        action[9] = -1.0
        return action, False, "receiver_clamp"

    # 1b-ii. INSERT: Aligned in Y, Z, pitch behind needle & donor settled -> advance +X into insert_pt!
    if (
        abs(donor[1] - 6.2) <= 1.2
        and abs(receiver[1] - insert_pt[1]) <= 2.2
        and abs(receiver[2] - insert_pt[2]) <= 2.2
        and abs(pitch2_deg - pitch_ins) <= 5.0
        and pre_insert_pt[0] - 2.5 <= receiver[0] <= insert_pt[0] + 1.5
    ):
        action[5:8] = np.clip((insert_pt - receiver) / 10.0, -0.55, 0.55)
        action[9] = 1.0
        return action, False, "receiver_insert"

    # 1b-i. PRE-INSERT: Align behind needle at pre_insert_pt and target insertion pitch.
    action[5:8] = np.clip((pre_insert_pt - receiver) / 10.0, -0.55, 0.55)
    action[9] = 1.0
    return action, False, "receiver_pre_insert"


def compute_expert_action_state_poke(
    env,
    obs: dict[str, Any],
    tick: int,
    targets: dict[str, Any],
    *,
    pitch_ins: float = 62.0,
    bite_frac: float = 0.60,
    mode: str = "nominal",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool, bool, str]:
    """Hybrid stereo-v1 teacher: ticks 0..29 use teacher_v1, ticks 30..49 use v2 Phase-3 upward-tangent poke.

    Returns (action, supervise, is_bump_tick, phase_tag). Keeps handoff 100% in-distribution with v4_stereo_smpo
    while eliminating teacher_v1's step-48..49 stall outside the 3.0 mm target sphere.
    """
    if tick < 30:
        if mode == "perturb_tilted_poke" and tick == 29:
            assert rng is not None
            if "pert_tilted" not in targets:
                # Inject realistic post-handoff pitch tilt + lateral/depth grasp offset right after donor release.
                pitch_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
                targets["pert_tilted"] = np.array([
                    float(rng.uniform(-0.45, 0.45)),
                    float(rng.uniform(-0.45, 0.45)),
                    float(rng.uniform(-0.32, 0.32)),
                    float(pitch_sign * rng.uniform(0.45, 0.85)),
                ])
            state = obs["observation"]
            donor = state[:3] * 200.0
            d_base = targets.get("donor", donor.copy())
            d_clear = d_base + np.array([-5.0, 26.0, 5.0], dtype=np.float64)
            pv = targets["pert_tilted"]
            action = np.zeros(10, dtype=np.float64)
            action[:3] = np.clip((d_clear - donor) / 10.0, -0.55, 0.55)
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[4], action[9] = 1.0, -1.0
            return action, False, True, "bump_tilted_poke"

        v1_mode = "nominal" if mode == "perturb_tilted_poke" else mode
        act, sup = compute_expert_action(
            env, obs, tick, targets, pitch_ins=pitch_ins, bite_frac=bite_frac, mode=v1_mode, rng=rng
        )
        is_bump = (
            (v1_mode == "perturb_early" and tick in (4, 5))
            or (v1_mode == "perturb_approach" and tick in (15, 16))
        )
        if mode == "perturb_tilted_poke":
            sup = False
        return act, sup, is_bump, "v1_handoff"

    if mode == "perturb_tilted_poke" and tick == 30:
        assert rng is not None
        if "pert_tilted" not in targets:
            pitch_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            targets["pert_tilted"] = np.array([
                float(rng.uniform(-0.45, 0.45)),
                float(rng.uniform(-0.45, 0.45)),
                float(rng.uniform(-0.32, 0.32)),
                float(pitch_sign * rng.uniform(0.45, 0.85)),
            ])
        state = obs["observation"]
        donor = state[:3] * 200.0
        d_base = targets.get("donor", donor.copy())
        d_clear = d_base + np.array([-5.0, 26.0, 5.0], dtype=np.float64)
        pv = targets["pert_tilted"]
        action = np.zeros(10, dtype=np.float64)
        action[:3] = np.clip((d_clear - donor) / 10.0, -0.55, 0.55)
        action[5:8] = pv[:3]
        action[8] = pv[3]
        action[4], action[9] = 1.0, -1.0
        return action, False, True, "bump_tilted_poke"

    v2_mode = mode if mode in ("perturb_poke", "perturb_late_poke") else "nominal"
    act, is_bump, phase = compute_expert_action_v2(
        env, obs, tick, targets, pitch_ins=pitch_ins, bite_frac=bite_frac, mode=v2_mode, rng=rng
    )
    supervise = not is_bump
    if v2_mode == "perturb_poke" and targets.get("bump_poke_start") is None:
        supervise = False
    elif v2_mode == "perturb_late_poke" and targets.get("bump_late_start") is None:
        supervise = False
    return act, supervise, is_bump, phase


def compute_expert_action_guarded_v1(
    env,
    obs: dict[str, Any],
    tick: int,
    targets: dict[str, Any],
    *,
    pitch_ins: float = 62.0,
    bite_frac: float = 0.60,
    mode: str = "nominal",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool, bool, str]:
    """State-guarded stereo-v1 expert fixing premature donor drops and step-48 poke stall.

    Keeps the exact stereo-v1 observation and JSON contract (step 1..50, 6-key vision), while:
      1. NEVER opening donor jaw1 (+1) unless receiver psm2 has closed ON the 60% needle bite
         (jaw2_deg <= 18, dist_to_insert <= 2.4 mm, and live jaw-needle contact).
      2. If psm2 closes prematurely in empty air or misses the bite, keeping jaw1 = -1 (donor hold),
         re-opening jaw2 = +1, retracting/re-aligning behind site_mm, clamping cleanly, and only
         then opening jaw1 = +1.
      3. Executing continuous state-driven upward +tangent poke (0.55..1.25 mm sphere entry) with
         zero step-48 2.0 mm stall.
    Returns (action, supervise, is_bump_tick, phase_tag).
    """
    from measurements import centerline, p, rotation

    state = obs["observation"]
    donor = state[:3] * 200.0
    receiver = state[7:10] * 200.0
    pitch1_deg = float(np.degrees(state[4]))
    pitch2_deg = float(np.degrees(state[11]))
    jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
    jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))
    goal_mm = obs["desired_goal"] * 200.0

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quat)
    tangent = axes[:, 0]
    tip_mm = (np.asarray(origin) + axes @ centerline(0.0)) * 200.0
    site_mm = (np.asarray(origin) + axes @ centerline(bite_frac)) * 200.0
    rel = tip_mm - goal_mm
    distance = float(np.linalg.norm(rel))
    depth = 3.0 - distance

    tips = [p.getLinkState(a.body, a.TIP_LINK_INDEX)[4] for a in (env.psm1, env.psm2)]
    tip_gap_mm = float(np.linalg.norm(np.subtract(*tips)) * 200.0)

    insert_pt = site_mm - np.array([6.8, 0.0, 0.0], dtype=np.float64)
    pre_insert_pt = site_mm - np.array([14.8, 0.0, 0.0], dtype=np.float64)
    dist_to_insert = float(np.linalg.norm(receiver - insert_pt))

    contacts = p.getContactPoints(bodyA=env.obj_id)
    psm2_jaw_contacts = {pt[4] for pt in contacts if pt[2] == env.psm2.body and pt[4] in (6, 7)}
    receiver_has_bite = (jaw2_deg <= 18.0) and (dist_to_insert <= 2.6) and (len(psm2_jaw_contacts) >= 1)

    # --- Optional early bump ---
    if mode == "perturb_early" and tick in (3, 4):
        if "pert_early" not in targets:
            assert rng is not None
            targets["pert_early"] = rng.uniform(
                [-0.28, -0.32, -0.25, -0.40, -0.35, -0.35, -0.35, -0.45],
                [0.28, 0.32, 0.25, 0.40, 0.35, 0.35, 0.35, 0.45],
            )
        pe = targets["pert_early"]
        act = np.zeros(10, dtype=np.float64)
        act[0:4] = pe[0:4]
        act[4] = -1.0
        act[5:9] = pe[4:8]
        act[9] = 1.0
        return act, False, True, "bump_early"

    # --- PHASE 3: Donor open (>18 deg) and receiver closed (<=18 deg) -> Clear donor + Upward +tangent Poke ---
    if jaw1_deg > 18.0 and jaw2_deg <= 18.0:
        d_clear_y = 32.2
        action = np.zeros(10, dtype=np.float64)
        if donor[1] < 30.5:
            d_target = np.array([donor[0] - 1.5, d_clear_y, donor[2] + 1.5], dtype=np.float64)
            action[:3] = np.clip((d_target - donor) / 10.0, -0.55, 0.55)
        action[4], action[9] = 1.0, -1.0

        if donor[1] < 9.5:
            sup = mode in ("nominal", "dagger", "perturb_early", "perturb_approach", "perturb_missed_bite")
            return action, sup, False, "activate_hold"

        if mode in ("perturb_poke", "perturb_tilted_poke"):
            if "bump_poke_start" not in targets and tip_gap_mm >= 12.0:
                targets["bump_poke_start"] = tick
                assert rng is not None
                if mode == "perturb_tilted_poke":
                    pitch_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
                    targets["pert_poke"] = np.array([
                        float(rng.uniform(-0.48, 0.48)),
                        float(rng.uniform(-0.48, 0.48)),
                        float(rng.uniform(-0.35, 0.35)),
                        float(pitch_sign * rng.uniform(0.45, 0.85)),
                    ])
                else:
                    targets["pert_poke"] = rng.uniform([-0.42, -0.42, -0.32, -0.30], [0.42, 0.42, 0.32, 0.30])
            b0 = targets.get("bump_poke_start")
            if b0 is not None and tick in (b0, b0 + 1):
                pv = targets["pert_poke"]
                action[5:8] = pv[:3]
                action[8] = pv[3]
                return action, False, True, f"bump_{mode}"

        stage_pt = -8.2 * tangent
        axial = float(rel @ tangent)
        perp_vec = rel - axial * tangent
        perp_err = float(np.linalg.norm(perp_vec))

        if mode == "perturb_late_poke":
            if "bump_late_start" not in targets and tip_gap_mm >= 12.0 and rel[2] <= stage_pt[2] + 3.5 and distance <= 12.0:
                targets["bump_late_start"] = tick
                assert rng is not None
                kind = int(rng.integers(0, 5))
                if kind == 0:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.68, -0.35)), float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 1:
                    targets["pert_late"] = np.array([float(rng.uniform(0.35, 0.68)), float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 2:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.30, 0.30)), float(rng.uniform(-0.70, -0.35)), float(rng.uniform(-0.20, 0.15)), 0.0])
                elif kind == 3:
                    targets["pert_late"] = np.array([float(rng.uniform(-0.30, 0.30)), float(rng.uniform(0.35, 0.70)), float(rng.uniform(-0.20, 0.15)), 0.0])
                else:
                    back = -float(rng.uniform(0.30, 0.55)) * tangent
                    targets["pert_late"] = np.array([back[0], back[1], back[2], 0.0])
            b0 = targets.get("bump_late_start")
            if b0 is not None and tick in (b0, b0 + 1):
                pv = targets["pert_late"]
                action[5:8] = pv[:3]
                action[8] = pv[3]
                return action, False, True, "bump_late_poke"

        # Supervise after any scheduled poke/late-poke bump has fired.
        sup_phase3 = True
        if mode in ("perturb_poke", "perturb_tilted_poke") and targets.get("bump_poke_start") is None:
            sup_phase3 = False
        elif mode == "perturb_late_poke" and targets.get("bump_late_start") is None:
            sup_phase3 = False

        target_pitch_2 = 70.0
        if goal_mm[2] < 729.0:
            target_pitch_2 = float(np.clip(50.0 + (goal_mm[2] - 720.0) * (20.0 / 9.0), 46.0, 70.0))
        action[8] = np.clip((target_pitch_2 - pitch2_deg) / 15.0, -1.0, 1.0)

        if tip_gap_mm < 11.0:
            action[5:8] = np.clip(np.array([0.0, -0.45, 0.15], dtype=np.float64), -0.55, 0.55)
            return action, sup_phase3, False, "carry_separate"

        # 3a. HOLD inside [0.55, 1.25] mm below the sphere
        if 0.55 <= depth <= 1.25 and rel[2] <= -1.2 and perp_err <= 1.4:
            action[5:8] = 0.0
            action[8] = 0.0
            return action, sup_phase3, False, "poke_hold"

        # 3b. DEEPEN shallow underside entry strictly along +tangent
        if 0.0 <= depth < 0.55 and rel[2] <= -1.2:
            step_mm = min(1.1, max(0.25, 0.85 - depth))
            action[5:8] = np.clip((step_mm * tangent) / 10.0, -0.25, 0.25)
            action[8] = 0.0
            return action, sup_phase3, False, "poke_deepen"

        # 3c. STRIKE along +tangent once aligned below target
        if perp_err <= 0.80 and -9.5 <= axial < -2.15 and abs(pitch2_deg - target_pitch_2) <= 2.5:
            rem = -2.15 - axial
            step_ax = min(1.55, max(0.0, rem))
            lat_gain = 0.75 if distance > 4.2 else 0.0
            delta_mm = step_ax * tangent - lat_gain * perp_vec
            action[5:8] = np.clip(delta_mm / 10.0, -0.35, 0.35)
            if distance <= 5.5:
                action[8] = 0.0
            return action, sup_phase3, False, "poke_strike"

        # 3d. STAGE BELOW
        if rel[2] <= stage_pt[2] + 3.5:
            action[5:8] = np.clip((stage_pt - rel) / 10.0, -0.70, 0.70)
            return action, sup_phase3, False, "poke_stage"

        # 3e. CLEAR AROUND
        clear_pt = stage_pt.copy()
        clear_pt[1] = -15.0 if (abs(rel[2]) < 5.0 and rel[1] < -4.0) else 15.0
        action[5:8] = np.clip((clear_pt - rel) / 10.0, -0.70, 0.70)
        return action, sup_phase3, False, "poke_clear"

    # --- PHASE 1a: Donor still presenting needle from tray to center ---
    if donor[1] > 19.0 or (donor[1] > 12.0 and abs(pitch1_deg - (-30.0)) > 6.0):
        act = env.get_oracle_action(obs).copy()
        act[4] = -1.0
        act[9] = 1.0
        sup = mode in ("nominal", "dagger") or (mode == "perturb_early" and tick >= 5)
        return act, sup, False, "present"

    # --- PHASE 2: Both jaws closed AFTER donor presentation -> Verify bilateral bite or RE-OPEN & HOLD DONOR! ---
    if jaw1_deg <= 18.0 and jaw2_deg <= 18.0:
        if receiver_has_bite:
            hold_ticks = int(targets.get("bilateral_clamp_ticks", 0))
            if hold_ticks < 2:
                targets["bilateral_clamp_ticks"] = hold_ticks + 1
                action = np.zeros(10, dtype=np.float64)
                action[4], action[9] = -1.0, -1.0
                sup = mode in ("nominal", "dagger", "perturb_early", "perturb_approach", "perturb_missed_bite")
                return action, sup, False, "bilateral_clamp_hold"
            action = np.zeros(10, dtype=np.float64)
            action[4], action[9] = 1.0, -1.0
            sup = mode in ("nominal", "dagger", "perturb_early", "perturb_approach", "perturb_missed_bite")
            return action, sup, False, "donor_release"
        targets["bilateral_clamp_ticks"] = 0
        # Missed bite / empty-air closure: KEEP DONOR CLOSED (jaw1 = -1.0), RE-OPEN receiver (jaw2 = +1.0) & retract!
        action = np.zeros(10, dtype=np.float64)
        action[1] = float(np.clip((6.2 - donor[1]) / 10.0, -0.55, 0.55))
        action[3] = float(np.clip((-30.0 - pitch1_deg) / 15.0, -1.0, 1.0))
        action[4] = -1.0
        action[5:8] = np.clip((pre_insert_pt - receiver) / 10.0, -0.55, 0.55)
        action[8] = float(np.clip((pitch_ins - pitch2_deg) / 15.0, -1.0, 1.0))
        action[9] = 1.0
        sup = mode in ("nominal", "dagger", "perturb_early", "perturb_approach", "perturb_missed_bite")
        return action, sup, False, "missed_bite_reopen"

    # --- PHASE 1b: Donor holding needle steady at y=6.2 while receiver approaches, inserts & clamps ---
    action = np.zeros(10, dtype=np.float64)
    action[1] = float(np.clip((6.2 - donor[1]) / 10.0, -0.55, 0.55))
    action[3] = float(np.clip((-30.0 - pitch1_deg) / 15.0, -1.0, 1.0))
    action[4] = -1.0

    if mode == "perturb_missed_bite":
        if "bump_mb_start" not in targets and abs(donor[1] - 6.2) <= 2.5 and (dist_to_insert <= 12.0 or tick >= 17):
            targets["bump_mb_start"] = tick
            assert rng is not None
            # Realistic 2.5-6.0 mm off-bite receiver miss; 60% also close jaw2 prematurely in empty air!
            y_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            z_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            targets["pert_mb_vec"] = np.array([
                float(rng.uniform(-0.35, 0.28)),
                float(y_sign * rng.uniform(0.28, 0.55)),
                float(z_sign * rng.uniform(0.20, 0.48)),
                float(rng.uniform(-0.40, 0.40)),
            ])
            targets["pert_mb_close_air"] = bool(int(rng.integers(0, 10)) < 6)
        b0 = targets.get("bump_mb_start")
        if b0 is not None and tick in (b0, b0 + 1):
            pv = targets["pert_mb_vec"]
            action[5:8] = pv[:3]
            action[8] = pv[3]
            # On second bump tick, optionally close jaw2 in empty air while keeping jaw1 closed!
            action[9] = -1.0 if (tick == b0 + 1 and targets["pert_mb_close_air"]) else 1.0
            return action, False, True, "bump_missed_bite"

    if mode == "perturb_approach":
        if "bump_app_start" not in targets:
            targets["bump_app_start"] = tick
            assert rng is not None
            targets["pert_vec"] = rng.uniform([-0.38, -0.38, -0.38, -0.45], [0.38, 0.38, 0.38, 0.45])
        b0 = targets["bump_app_start"]
        if b0 is not None and tick in (b0, b0 + 1):
            pv = targets["pert_vec"]
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[9] = 1.0
            return action, False, True, "bump_approach"

    sup_phase1 = mode in ("nominal", "dagger", "perturb_early")
    if mode == "perturb_approach" and targets.get("bump_app_start") is not None:
        sup_phase1 = True
    elif mode == "perturb_missed_bite" and targets.get("bump_mb_start") is not None:
        sup_phase1 = True

    action[8] = float(np.clip((pitch_ins - pitch2_deg) / 15.0, -1.0, 1.0))

    # 1c. CLAMP: Tightly centered on 60% bite -> hold & close jaw2 while keeping jaw1 closed!
    if (
        abs(donor[1] - 6.2) <= 1.2
        and dist_to_insert <= 1.5
        and abs(pitch2_deg - pitch_ins) <= 4.5
    ):
        action[5:8] = 0.0
        action[9] = -1.0
        return action, sup_phase1, False, "receiver_clamp"

    # 1b-ii. INSERT: Aligned in Y, Z, pitch behind needle -> advance +X into insert_pt
    if (
        abs(donor[1] - 6.2) <= 1.2
        and abs(receiver[1] - insert_pt[1]) <= 2.0
        and abs(receiver[2] - insert_pt[2]) <= 2.0
        and abs(pitch2_deg - pitch_ins) <= 4.5
        and pre_insert_pt[0] - 2.5 <= receiver[0] <= insert_pt[0] + 1.5
    ):
        action[5:8] = np.clip((insert_pt - receiver) / 10.0, -0.55, 0.55)
        action[9] = 1.0
        return action, sup_phase1, False, "receiver_insert"

    # 1b-i. PRE-INSERT: Align behind needle at pre_insert_pt
    action[5:8] = np.clip((pre_insert_pt - receiver) / 10.0, -0.55, 0.55)
    action[9] = 1.0
    return action, sup_phase1, False, "receiver_pre_insert"


def compute_expert_action_handoff_v3(
    env,
    obs: dict[str, Any],
    tick: int,
    targets: dict[str, Any],
    *,
    pitch_ins: float = 62.0,
    bite_frac: float = 0.60,
    dx_offset: float = 0.0,
    mode: str = "nominal",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool, bool, str]:
    """Pure bimanual handoff + stationary zero-torque outward carry expert (stereo-handoff-v3, no red-ball poke).

    Returns (action, supervise, is_bump_tick, phase_tag).
    """
    from measurements import centerline, p, rotation

    state = obs["observation"]
    donor = state[:3] * 200.0
    receiver = state[7:10] * 200.0
    pitch1_deg = float(np.degrees(state[4]))
    pitch2_deg = float(np.degrees(state[11]))
    jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
    jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))

    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quat)
    site_mm = (np.asarray(origin) + axes @ centerline(bite_frac)) * (1000.0 / env.SCALING)
    insert_pt = site_mm - np.array([6.8 + dx_offset, 0.0, 0.0], dtype=np.float64)
    pre_insert_pt = insert_pt - np.array([8.0, 0.0, 0.0], dtype=np.float64)
    dist_to_insert = float(np.linalg.norm(receiver - insert_pt))

    contacts = p.getContactPoints(bodyA=env.obj_id)
    psm2_jaw_contacts = {pt[4] for pt in contacts if pt[2] == env.psm2.body and pt[4] in (6, 7)}
    receiver_has_bite = (jaw2_deg <= 18.0) and (dist_to_insert <= 2.6) and (psm2_jaw_contacts == {6, 7})

    # Pre-sample multi-axis approach perturbation window (includes PSM2 XYZ+pitch AND 50% PSM1 donor-Y delay!).
    if mode == "perturb_approach" and "bump_app_start" not in targets:
        assert rng is not None
        targets["bump_app_start"] = int(rng.integers(10, 17))
        signs = rng.choice([-1.0, 1.0], size=4)
        xyz_mag = rng.uniform(0.08, 0.28, size=3)
        primary_axis = int(rng.integers(0, 3))
        xyz_mag[primary_axis] = float(rng.uniform(0.18, 0.30))
        pitch_mag = float(rng.uniform(0.18, 0.45))
        targets["pert_app_vec"] = np.array(
            [signs[0] * xyz_mag[0], signs[1] * xyz_mag[1], signs[2] * xyz_mag[2], signs[3] * pitch_mag],
            dtype=np.float64,
        )
        # In 50% of approach perturbations, also delay/push PSM1 back +5..+11 mm in +Y so VLM learns closed-loop PSM1 arrival!
        targets["pert_donor_y"] = float(rng.uniform(0.25, 0.55)) if int(rng.integers(0, 2)) == 0 else 0.0

    # --- PHASE 3: Donor open (>18 deg) & receiver closed (<=18 deg) -> Clear donor, separate cleanly & zero-torque hold ---
    if jaw1_deg > 18.0 and jaw2_deg <= 18.0:
        if "donor_release_pos" not in targets:
            targets["donor_release_pos"] = donor.copy()
        d_base = targets["donor_release_pos"]
        action = np.zeros(10, dtype=np.float64)
        if donor[1] < 30.5:
            d_target = np.array([d_base[0] - 5.0, 32.2, d_base[2] + 5.0], dtype=np.float64)
            action[:3] = np.clip((d_target - donor) / 10.0, -0.55, 0.55)
        action[4], action[9] = 1.0, -1.0

        # Wait 1 tick for SurRoL receiver constraint activation with zero torque before translating.
        if donor[1] < 9.5:
            return action, True, False, "activate_hold"

        if "carry_target" not in targets:
            targets["carry_target"] = receiver + np.array([0.0, -11.0, 3.5], dtype=np.float64)
        carry_delta = targets["carry_target"] - receiver
        if float(np.linalg.norm(carry_delta)) > 1.0:
            action[5:8] = np.clip(carry_delta / 10.0, -0.45, 0.45)
            action[8] = 0.0  # Zero wrist torque during independent carry separation!
            return action, True, False, "carry_separate"

        # Settled zero-torque stationary surgical carry hold through step 50.
        action[5:9] = 0.0
        return action, True, False, "carry_hold"

    # --- PHASE 2: Both jaws closed -> Verify bilateral contact & donor arrival or RE-OPEN & HOLD DONOR ---
    if jaw1_deg <= 18.0 and jaw2_deg <= 18.0:
        if receiver_has_bite and abs(donor[1] - 6.2) <= 1.5:
            hold_ticks = int(targets.get("bilateral_clamp_ticks", 0))
            if hold_ticks < 1:
                targets["bilateral_clamp_ticks"] = hold_ticks + 1
                action = np.zeros(10, dtype=np.float64)
                action[4], action[9] = -1.0, -1.0
                return action, True, False, "bilateral_clamp_hold"
            action = np.zeros(10, dtype=np.float64)
            action[4], action[9] = 1.0, -1.0
            return action, True, False, "donor_release"
        targets["bilateral_clamp_ticks"] = 0
        # Missed bite / empty-air closure: keep donor closed (jaw1=-1), re-open receiver (jaw2=+1), and re-servo!
        action = np.zeros(10, dtype=np.float64)
        action[1] = float(np.clip((6.2 - donor[1]) / 10.0, -0.55, 0.55))
        action[3] = float(np.clip((-30.0 - pitch1_deg) / 15.0, -1.0, 1.0))
        action[4] = -1.0
        action[5:8] = np.clip((pre_insert_pt - receiver) / 10.0, -0.55, 0.55)
        action[8] = float(np.clip((pitch_ins - pitch2_deg) / 15.0, -1.0, 1.0))
        action[9] = 1.0
        return action, True, False, "missed_bite_reopen"

    # --- UNIFIED SMOOTH PHASE 1 (zero 19 mm discontinuity!): PSM1 straight to y=6.2 & pitch1=-30 ---
    action = np.zeros(10, dtype=np.float64)
    action[1] = float(np.clip((6.2 - donor[1]) / 10.0, -0.55, 0.55))
    action[3] = float(np.clip((-30.0 - pitch1_deg) / 15.0, -1.0, 1.0))
    action[4] = -1.0

    if mode == "perturb_approach":
        b0 = targets["bump_app_start"]
        if tick in (b0, b0 + 1):
            pv = targets["pert_app_vec"]
            if targets["pert_donor_y"] > 0.0:
                action[1] = targets["pert_donor_y"]
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[9] = 1.0
            return action, False, True, "bump_approach"

    if mode == "perturb_missed_bite":
        if "bump_mb_start" not in targets and abs(donor[1] - 6.2) <= 2.5 and (dist_to_insert <= 14.0 or tick >= 13):
            targets["bump_mb_start"] = tick
            assert rng is not None
            y_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            z_sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            targets["pert_mb_vec"] = np.array([
                float(rng.uniform(-0.25, 0.20)),
                float(y_sign * rng.uniform(0.20, 0.42)),
                float(z_sign * rng.uniform(0.15, 0.36)),
                float(rng.uniform(-0.35, 0.35)),
            ])
            targets["pert_mb_close_air"] = bool(int(rng.integers(0, 100)) < 85)
        b0 = targets.get("bump_mb_start")
        if b0 is not None and tick in (b0, b0 + 1):
            pv = targets["pert_mb_vec"]
            action[5:8] = pv[:3]
            action[8] = pv[3]
            action[9] = -1.0 if (tick == b0 + 1 and targets["pert_mb_close_air"]) else 1.0
            return action, False, True, "bump_missed_bite"

    sup_phase1 = mode in ("nominal", "dagger")
    if mode == "perturb_approach" and tick > targets["bump_app_start"] + 1:
        sup_phase1 = True
    elif mode == "perturb_missed_bite" and targets.get("bump_mb_start") is not None and tick > targets["bump_mb_start"] + 1:
        sup_phase1 = True

    action[8] = float(np.clip((pitch_ins - pitch2_deg) / 15.0, -1.0, 1.0))

    # While donor is still arriving (donor[1] > 10.0), stage PSM2 safely at pre_insert X/Z and pre-rotate pitch2!
    if donor[1] > 10.0:
        stage_pt = np.array([pre_insert_pt[0], min(-12.0, pre_insert_pt[1]), pre_insert_pt[2]], dtype=np.float64)
        action[5:8] = np.clip((stage_pt - receiver) / 10.0, -0.55, 0.55)
        action[9] = 1.0
        return action, sup_phase1, False, "present_smooth"

    # 1b-iii. CLAMP: Tightly centered on zero-torque 60% insertion point & pitch -> clamp jaw2=-1 while holding jaw1=-1!
    if abs(donor[1] - 6.2) <= 1.2 and dist_to_insert <= 1.3 and abs(pitch2_deg - pitch_ins) <= 3.5:
        action[5:8] = 0.0 if dist_to_insert <= 0.5 else np.clip((insert_pt - receiver) / 10.0, -0.12, 0.12)
        action[8] = 0.0
        action[9] = -1.0
        return action, sup_phase1, False, "receiver_clamp"

    # 1b-ii. INSERT: Aligned in Y, Z, and pitch behind needle -> advance cleanly into insert_pt
    if (
        abs(donor[1] - 6.2) <= 1.2
        and abs(receiver[1] - insert_pt[1]) <= 1.8
        and abs(receiver[2] - insert_pt[2]) <= 1.8
        and abs(pitch2_deg - pitch_ins) <= 4.0
        and pre_insert_pt[0] - 2.5 <= receiver[0] <= insert_pt[0] + 1.5
    ):
        action[5:8] = np.clip((insert_pt - receiver) / 10.0, -0.55, 0.55)
        action[9] = 1.0
        return action, sup_phase1, False, "receiver_insert"

    # 1b-i. PRE-INSERT: Align behind needle at pre_insert_pt and target insertion pitch
    action[5:8] = np.clip((pre_insert_pt - receiver) / 10.0, -0.55, 0.55)
    action[9] = 1.0
    return action, sup_phase1, False, "receiver_pre_insert"


def is_high_margin_keep_outcome(
    grade_result: dict[str, Any], surgeon_result: dict[str, Any]
) -> tuple[bool, dict[str, float]]:
    """Verify high-margin clinical Keep across settled pre-entry and ending carry (0 drops, zero-torque margin)."""
    nr = grade_result["needle_reward"]
    pre = nr.get("last_clear_pre_entry")
    end = nr.get("ending_grip")
    if not (
        bool(grade_result["physical_handoff"])
        and not bool(grade_result["grip_interrupted_after_acquisition"])
        and not nr["withheld_reasons"]
        and not surgeon_result["structural_failures"]
        and not surgeon_result["regrasp_phases"]
        and pre is not None
        and end is not None
    ):
        return False, {"away_deg": -90.0}

    metrics: dict[str, float] = {}
    for tag, sample in (("pre", pre), ("end", end)):
        m = sample["measurements"]
        arc = float(m["arc_fraction"])
        crossing = float(m["crossing_deg"])
        away = 90.0 - float(m["bite_to_point_vs_jaw_deg"])
        tilt = float(m["plane_tilt_deg"])
        metrics[f"arc_{tag}"] = round(arc, 4)
        metrics[f"crossing_{tag}"] = round(crossing, 2)
        metrics[f"away_{tag}"] = round(away, 2)
        metrics[f"tilt_{tag}"] = round(tilt, 2)
        # Note: for a crosswise planar needle, plane_tilt_deg >= abs(away_deg) geometrically;
        # away in [3, 20] deg (+8 deg safety margin above -5 deg heelward) with tilt <= 22 deg.
        if not (0.57 <= arc <= 0.63 and crossing >= 80.0 and 3.0 <= away <= 20.0 and tilt <= 22.0):
            metrics["away_deg"] = metrics.get("away_pre", away)
            return False, metrics

    metrics["away_deg"] = metrics["away_pre"]
    metrics["away_drift"] = round(abs(metrics["away_end"] - metrics["away_pre"]), 2)
    if metrics["away_drift"] > 2.0:
        return False, metrics
    return True, metrics


def is_strict_gold_outcome(grade_result: dict[str, Any], surgeon_result: dict[str, Any]) -> tuple[bool, float]:
    """Return whether an episode passes physical handoff, outward surgeon grip, and upward point-first poke."""
    pre = grade_result["needle_reward"]["last_clear_pre_entry"]
    away_deg = (90.0 - float(pre["measurements"]["bite_to_point_vs_jaw_deg"])) if pre else -90.0
    passed = (
        bool(grade_result["physical_handoff"])
        and bool(grade_result["tip_to_dot_without_regrasp"])
        and not grade_result["needle_reward"]["withheld_reasons"]
        and not surgeon_result["regrasp_phases"]
        and 3.0 <= away_deg <= 24.0
    )
    return passed, away_deg


def generate_verified_episode(args: tuple[Any, ...]) -> dict[str, Any] | None:
    """Screen candidate receiver pitches in fast physics, then record full camera + quantized labels once."""
    if len(args) == 8:
        project_root_str, seed, mode, stereo, stereo_v2, state_poke, guarded_v1, handoff_v3 = args
    elif len(args) == 7:
        project_root_str, seed, mode, stereo, stereo_v2, state_poke, guarded_v1 = args
        handoff_v3 = False
    elif len(args) == 6:
        project_root_str, seed, mode, stereo, stereo_v2, state_poke = args
        guarded_v1 = False
        handoff_v3 = False
    elif len(args) == 5:
        project_root_str, seed, mode, stereo, stereo_v2 = args
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False
    elif len(args) == 4:
        project_root_str, seed, mode, stereo = args
        stereo_v2 = False
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False
    else:
        project_root_str, seed, mode = args
        stereo = False
        stereo_v2 = False
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False
    if handoff_v3:
        stereo = True
        stereo_v2 = False
        state_poke = False
        guarded_v1 = False
    if guarded_v1:
        stereo = True
        stereo_v2 = False
        state_poke = False
    if stereo_v2:
        stereo = True
    project_root = Path(project_root_str)
    sys.path.insert(0, str(project_root))
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import actor, world
    from scene import layout_hash
    from .stereo_sensors import observe_dual_view

    selected_pitch: float | None = None
    selected_bite_frac = 0.60
    selected_dx_offset = 0.0
    if handoff_v3:
        for pitch_ins, bite_frac, dx_offset in V12_TEACHER_CANDIDATES:
            rng = np.random.default_rng(seed * 97 + int(pitch_ins) * 13 + int(round(bite_frac * 100)) + int(round(dx_offset * 10)))
            grade = GripGrade()
            targets: dict[str, Any] = {}
            early_ok = False
            with world(seed) as (env, obs):
                for tick in range(EPISODE_STEPS):
                    raw_act, _, _, ph = compute_expert_action_handoff_v3(
                        env,
                        obs,
                        tick,
                        targets,
                        pitch_ins=pitch_ins,
                        bite_frac=bite_frac,
                        dx_offset=dx_offset,
                        mode=mode,
                        rng=rng,
                    )
                    q_act = quantize_native_action(raw_act)
                    obs, _, _, _ = grade.step(env, obs, dequantize_tick_action(q_act))
                    if grade.interrupted:
                        break
                    # Fast early-exit once settled in carry_hold (full 50-step verification runs on replay!)
                    if ph == "carry_hold" and grade.handoff_step is not None and grade.pre_entry is not None and tick >= 26:
                        m = grade.pre_entry["measurements"]
                        away = 90.0 - float(m["bite_to_point_vs_jaw_deg"])
                        if (
                            0.57 <= float(m["arc_fraction"]) <= 0.63
                            and float(m["crossing_deg"]) >= 80.0
                            and 3.0 <= away <= 20.0
                            and float(m["plane_tilt_deg"]) <= 22.0
                        ):
                            early_ok = True
                        break
            if early_ok:
                selected_pitch = pitch_ins
                selected_bite_frac = bite_frac
                selected_dx_offset = dx_offset
                break
    else:
        for pitch_ins in CANDIDATE_INSERTION_PITCHES:
            rng = np.random.default_rng(seed * 97 + int(pitch_ins))
            grade = GripGrade()
            targets = {}
            with world(seed) as (env, obs):
                for tick in range(EPISODE_STEPS):
                    if guarded_v1:
                        raw_act, _, _, _ = compute_expert_action_guarded_v1(
                            env, obs, tick, targets, pitch_ins=pitch_ins, mode=mode, rng=rng
                        )
                    elif stereo_v2:
                        raw_act, _, _ = compute_expert_action_v2(
                            env, obs, tick, targets, pitch_ins=pitch_ins, mode=mode, rng=rng
                        )
                    elif state_poke:
                        raw_act, _, _, _ = compute_expert_action_state_poke(
                            env, obs, tick, targets, pitch_ins=pitch_ins, mode=mode, rng=rng
                        )
                    else:
                        raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=pitch_ins, mode=mode, rng=rng)
                    q_act = quantize_native_action(raw_act)
                    obs, _, _, _ = grade.step(env, obs, dequantize_tick_action(q_act))
            res = grade.result()
            surgeon = score_surgeon_episode(res)
            passed, away_deg = is_strict_gold_outcome(res, surgeon)
            if passed:
                selected_pitch = pitch_ins
                break

    if selected_pitch is None:
        return None

    # Replay once with scope RGB capture and exact physics verification.
    if handoff_v3:
        rng = np.random.default_rng(
            seed * 97 + int(selected_pitch) * 13 + int(round(selected_bite_frac * 100)) + int(round(selected_dx_offset * 10))
        )
    else:
        rng = np.random.default_rng(seed * 97 + int(selected_pitch))
    grade = GripGrade()
    targets = {}
    frames: list[dict[str, Any]] = []
    executed_actions: list[list[float]] = []
    bump_ticks: set[int] = set()

    late_anchor_step = (30, 35, 40)[seed % 3]
    nominal_keep_steps = {1, 6, *range(11, 25), 25, late_anchor_step}
    hold_rendered = 0

    with world(seed) as (env, obs):
        initial_sha = layout_hash(obs)
        for tick in range(EPISODE_STEPS):
            step_num = tick + 1
            if handoff_v3:
                raw_act, supervise, is_bump, phase = compute_expert_action_handoff_v3(
                    env,
                    obs,
                    tick,
                    targets,
                    pitch_ins=selected_pitch,
                    bite_frac=selected_bite_frac,
                    dx_offset=selected_dx_offset,
                    mode=mode,
                    rng=rng,
                )
                if is_bump:
                    bump_ticks.add(tick)
                if mode == "nominal":
                    need_render = supervise and (step_num in nominal_keep_steps)
                else:
                    need_render = supervise and (phase != "carry_hold" or hold_rendered < 1)
                    if need_render and phase == "carry_hold":
                        hold_rendered += 1
                if need_render:
                    png_list, state = observe_dual_view(env, step_num, stereo_v2=False, stereo_v3=True)
                    png_bytes, side_png_bytes = png_list[0], png_list[1]
                    vision = _handoff_v3_vision(
                        env,
                        state,
                        pitch_ins=selected_pitch,
                        bite_frac=selected_bite_frac,
                        dx_offset=selected_dx_offset,
                    )
                else:
                    png_bytes, side_png_bytes, state, vision = b"", None, None, {}
                    supervise = False
            else:
                if stereo:
                    png_list, state = observe_dual_view(env, step_num, stereo_v2=stereo_v2, stereo_v3=False)
                    png_bytes, side_png_bytes = png_list[0], png_list[1]
                else:
                    png_bytes, state = actor.observe(env, step_num)
                    side_png_bytes = None
                vision = _needle_keypoints(env, state, include_tangent=stereo_v2)
                if guarded_v1:
                    raw_act, supervise, is_bump, phase = compute_expert_action_guarded_v1(
                        env, obs, tick, targets, pitch_ins=selected_pitch, mode=mode, rng=rng
                    )
                    if is_bump:
                        bump_ticks.add(tick)
                elif stereo_v2:
                    raw_act, is_bump, phase = compute_expert_action_v2(
                        env, obs, tick, targets, pitch_ins=selected_pitch, mode=mode, rng=rng
                    )
                    supervise = not is_bump
                    if is_bump:
                        bump_ticks.add(tick)
                elif state_poke:
                    raw_act, supervise, is_bump, phase = compute_expert_action_state_poke(
                        env, obs, tick, targets, pitch_ins=selected_pitch, mode=mode, rng=rng
                    )
                    if is_bump:
                        bump_ticks.add(tick)
                else:
                    raw_act, supervise = compute_expert_action(
                        env, obs, tick, targets, pitch_ins=selected_pitch, mode=mode, rng=rng
                    )
                    phase = mode
            q_act = quantize_native_action(raw_act)
            exec_act = dequantize_tick_action(q_act)
            obs, _, _, _ = grade.step(env, obs, exec_act)
            executed_actions.append(exec_act.tolist())
            frames.append({
                "step": step_num,
                "tick": tick,
                "phase": phase,
                "supervise": supervise,
                "png": png_bytes,
                "side_png": side_png_bytes,
                "png_sha256": sha256(png_bytes).hexdigest(),
                "state": state,
                "vision": vision,
            })

        res = grade.result()
        surgeon = score_surgeon_episode(res)
        if handoff_v3:
            passed, hm_metrics = is_high_margin_keep_outcome(res, surgeon)
            away_deg = hm_metrics["away_deg"]
        else:
            passed, away_deg = is_strict_gold_outcome(res, surgeon)
            hm_metrics = {}
        if not passed:
            return None

        # For clock-free stereo-v2 and stereo-handoff-v3, pad 4 stationary hold lookahead steps so every chunk has length 5!
        if stereo_v2:
            for extra_tick in range(EPISODE_STEPS, EPISODE_STEPS + CHUNK_HORIZON - 1):
                raw_act, _, _ = compute_expert_action_v2(
                    env, obs, extra_tick, targets, pitch_ins=selected_pitch, mode="nominal", rng=rng
                )
                exec_act = dequantize_tick_action(quantize_native_action(raw_act))
                obs, _, _, _ = env.step(exec_act)
                executed_actions.append(exec_act.tolist())
        elif handoff_v3:
            hold_act = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
            for _ in range(CHUNK_HORIZON - 1):
                executed_actions.append(list(hold_act))

    rows: list[dict[str, Any]] = []
    hold_kept = 0
    late_anchor_step = (30, 35, 40)[seed % 3]
    for idx, frame in enumerate(frames):
        if not frame["supervise"]:
            continue
        # Exclude any frame whose lookahead chunk would contain a random bump action.
        if (stereo_v2 or state_poke or guarded_v1 or handoff_v3) and bump_ticks and any((idx + k) in bump_ticks for k in range(CHUNK_HORIZON)):
            continue
        if handoff_v3:
            step_n = frame["step"]
            if mode == "nominal":
                # Densely cover early presentation (1,6), EVERY critical handoff step (11..24),
                # and post-release carry/hold (25 + rotating 30/35/40 anchor).
                if step_n < 11 and step_n not in (1, 6):
                    continue
                if step_n > 24 and step_n not in (25, late_anchor_step):
                    continue
            else:
                # Perturbation recovery: dense supervision across recovery + release + carry_separate; cap static hold.
                if frame["phase"] == "carry_hold":
                    if hold_kept >= 1:
                        continue
                    hold_kept += 1
        elif guarded_v1:
            if frame["phase"] == "present" and frame["tick"] < 12 and frame["tick"] not in (0, 2, 4, 5, 6, 8, 10):
                continue
            if frame["phase"] == "poke_hold":
                if hold_kept >= 2:
                    continue
                hold_kept += 1
        elif stereo_v2 and frame["phase"] == "poke_hold":
            if hold_kept >= 4:
                continue
            hold_kept += 1
        chunk_actions = executed_actions[idx : idx + CHUNK_HORIZON]
        assistant_json = encode_assistant_target(frame["vision"], chunk_actions)
        rows.append({
            "seed": seed,
            "mode": mode,
            "phase": frame["phase"],
            "step": frame["step"],
            "png": frame["png"],
            "side_png": frame["side_png"],
            "png_sha256": frame["png_sha256"],
            "state": frame["state"],
            "vision": frame["vision"],
            "assistant_text": assistant_json,
        })

    return {
        "seed": seed,
        "mode": mode,
        "stereo": stereo,
        "stereo_v2": stereo_v2,
        "state_poke": state_poke,
        "guarded_v1": guarded_v1,
        "handoff_v3": handoff_v3,
        "pitch_ins": selected_pitch,
        "bite_frac": selected_bite_frac,
        "dx_offset": selected_dx_offset,
        "high_margin_metrics": hm_metrics,
        "initial_layout_sha256": initial_sha,
        "away_deg": round(away_deg, 2),
        "v2_reward": round(float(res["needle_reward"]["total"]), 4),
        "v3_reward": round(float(surgeon["total"]), 4),
        "final_depth_mm": round(float(res["point_first"]["final_depth_below_surface_mm"]), 3),
        "rows": rows,
    }


def generate_smpo_seed_pairs(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Generate physics-contrasted same-state VLM SMPO preference pairs on a clean training layout."""
    if len(args) == 7:
        project_root_str, seed, stereo, stereo_v2, state_poke, guarded_v1, handoff_v3 = args
    elif len(args) == 6:
        project_root_str, seed, stereo, stereo_v2, state_poke, guarded_v1 = args
        handoff_v3 = False
    elif len(args) == 5:
        project_root_str, seed, stereo, stereo_v2, state_poke = args
        guarded_v1 = False
        handoff_v3 = False
    elif len(args) == 4:
        project_root_str, seed, stereo, stereo_v2 = args
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False
    elif len(args) == 3:
        project_root_str, seed, stereo = args
        stereo_v2 = False
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False
    else:
        project_root_str, seed = args
        stereo = False
        stereo_v2 = False
        state_poke = False
        guarded_v1 = False
        handoff_v3 = False

    if handoff_v3:
        pairs: list[dict[str, Any]] = []

        def _add_v3_pair(row: dict[str, Any], kind: str, bad_actions: list[list[int]]) -> None:
            c_obj = json.loads(row["assistant_text"])
            rej_text = json.dumps({"vision": c_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
            if rej_text != row["assistant_text"]:
                pairs.append({
                    "seed": seed,
                    "step": row["step"],
                    "fork_kind": kind,
                    "png": row["png"],
                    "side_png": row.get("side_png"),
                    "png_sha256": row["png_sha256"],
                    "state": row["state"],
                    "chosen_text": row["assistant_text"],
                    "rejected_text": rej_text,
                })

        ep_mb = generate_verified_episode((project_root_str, seed, "perturb_missed_bite", True, False, False, False, True))
        if ep_mb is not None:
            mb_by_phase: dict[str, list[dict[str, Any]]] = {}
            for r in ep_mb["rows"]:
                mb_by_phase.setdefault(r["phase"], []).append(r)

            reopen_rows = mb_by_phase.get("missed_bite_reopen", [])
            if reopen_rows:
                row = reopen_rows[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:4], 1, 0, -350, 120, 0, -1] for a in c_obj["actions"]]
                _add_v3_pair(row, "handoff_v3_drop_on_missed_bite_reopen", bad)

            pre_rows = mb_by_phase.get("receiver_pre_insert", [])
            if pre_rows:
                row = pre_rows[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:4], 1, *a[5:9], -1] for a in c_obj["actions"]]
                _add_v3_pair(row, "handoff_v3_premature_donor_open_off_bite", bad)

        ep_nom = generate_verified_episode((project_root_str, seed, "nominal", True, False, False, False, True))
        if ep_nom is not None:
            nom_by_phase: dict[str, list[dict[str, Any]]] = {}
            for r in ep_nom["rows"]:
                nom_by_phase.setdefault(r["phase"], []).append(r)

            pres_rows = nom_by_phase.get("present_smooth", [])
            if pres_rows:
                row = pres_rows[-1]
                c_obj = json.loads(row["assistant_text"])
                # Rejected: freezing PSM1 short of y=6.2 mm (act1=0) trapping the needle past PSM2's -6 mm wall!
                bad = [[0, 0, 0, 0, -1, *a[5:]] for a in c_obj["actions"]]
                _add_v3_pair(row, "handoff_v3_donor_stop_short", bad)

            ins_rows = nom_by_phase.get("receiver_insert", [])
            if ins_rows:
                row = ins_rows[-1]
                c_obj = json.loads(row["assistant_text"])
                pitch_err = -800 if (seed % 2 == 0) else 800
                bad = [
                    [*a[:5], max(-1000, min(1000, a[5] - 320)), max(-1000, min(1000, a[6] + 180)), a[7], pitch_err, -1]
                    for a in c_obj["actions"]
                ]
                _add_v3_pair(row, "handoff_v3_rotational_foul_wrong_pitch_insert", bad)

            clamp_rows = nom_by_phase.get("receiver_clamp", [])
            if clamp_rows:
                row = clamp_rows[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:4], 1, *a[5:9], 1 if i == 0 else -1] for i, a in enumerate(c_obj["actions"])]
                _add_v3_pair(row, "handoff_v3_premature_donor_release_at_clamp", bad)

            carry_rows = nom_by_phase.get("carry_separate", []) or nom_by_phase.get("carry_hold", [])
            if carry_rows:
                row = carry_rows[0]
                c_obj = json.loads(row["assistant_text"])
                torque_sign = 700 if (seed % 2 == 0) else -700
                bad = [[*a[:5], a[5], a[6], a[7], torque_sign, a[9]] for a in c_obj["actions"]]
                _add_v3_pair(row, "handoff_v3_post_clamp_torque_drift", bad)

        return pairs

    if guarded_v1:
        pairs: list[dict[str, Any]] = []

        def _add_g_pair(row: dict[str, Any], kind: str, bad_actions: list[list[int]]) -> None:
            c_obj = json.loads(row["assistant_text"])
            rej_text = json.dumps({"vision": c_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
            if rej_text != row["assistant_text"]:
                pairs.append({
                    "seed": seed,
                    "step": row["step"],
                    "fork_kind": kind,
                    "png": row["png"],
                    "side_png": row.get("side_png"),
                    "png_sha256": row["png_sha256"],
                    "state": row["state"],
                    "chosen_text": row["assistant_text"],
                    "rejected_text": rej_text,
                })

        # Part A: Guarded Handoff Pairs on missed-bite states (donor hold jaw1=-1 vs premature jaw1=+1 drop!)
        ep_mb = generate_verified_episode((project_root_str, seed, "perturb_missed_bite", True, False, False, True))
        if ep_mb is not None:
            mb_by_phase: dict[str, list[dict[str, Any]]] = {}
            for r in ep_mb["rows"]:
                mb_by_phase.setdefault(r["phase"], []).append(r)

            reopen_rows = mb_by_phase.get("missed_bite_reopen", [])
            if reopen_rows:
                row = reopen_rows[0]
                c_obj = json.loads(row["assistant_text"])
                # Rejected: teacher_v1-style premature donor open jaw1=+1 while receiver closed in empty air -> drop!
                bad = [[*a[:4], 1, 0, -350, 120, 0, -1] for a in c_obj["actions"]]
                _add_g_pair(row, "guarded_drop_on_missed_bite_reopen", bad)

            pre_rows = mb_by_phase.get("receiver_pre_insert", [])
            if pre_rows:
                row = pre_rows[0]
                c_obj = json.loads(row["assistant_text"])
                # Rejected: premature donor release jaw1=+1 before receiver re-aligns onto 60% bite
                bad = [[*a[:4], 1, *a[5:9], -1] for a in c_obj["actions"]]
                _add_g_pair(row, "guarded_premature_donor_open_off_bite", bad)

            ins_rows = mb_by_phase.get("receiver_insert", [])
            if ins_rows:
                row = ins_rows[-1]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:4], 1 if i >= 1 else -1, max(-1000, min(1000, a[5] - 320)), a[6], a[7], -850, -1] for i, a in enumerate(c_obj["actions"])]
                _add_g_pair(row, "guarded_missed_insertion_lunge", bad)

        # Part B: Nominal Guarded Clamp + Upward +tangent Poke Pairs
        ep_nom = generate_verified_episode((project_root_str, seed, "nominal", True, False, False, True))
        if ep_nom is not None:
            nom_by_phase: dict[str, list[dict[str, Any]]] = {}
            for r in ep_nom["rows"]:
                nom_by_phase.setdefault(r["phase"], []).append(r)

            clamp_rows = nom_by_phase.get("receiver_clamp", [])
            if clamp_rows:
                row = clamp_rows[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:4], 1, *a[5:9], 1 if i == 0 else -1] for i, a in enumerate(c_obj["actions"])]
                _add_g_pair(row, "guarded_premature_donor_release_at_clamp", bad)

            clear_rows = nom_by_phase.get("poke_clear", []) or nom_by_phase.get("poke_stage", [])
            if clear_rows:
                row = clear_rows[0]
                c_obj = json.loads(row["assistant_text"])
                tip_to_ball_mm = [v / 10.0 for v in c_obj["vision"]["tip_to_ball_tenth_mm"]]
                bad = [
                    [
                        *a[:5],
                        int(np.clip(round(tip_to_ball_mm[0] * 60.0), -700, 700)),
                        int(np.clip(round(tip_to_ball_mm[1] * 60.0), -700, 700)),
                        int(np.clip(round(tip_to_ball_mm[2] * 30.0), -700, 700)),
                        a[8],
                        a[9],
                    ]
                    for a in c_obj["actions"]
                ]
                _add_g_pair(row, "guarded_equator_collision_vs_underside", bad)

            strike_rows = nom_by_phase.get("poke_strike", [])
            deepen_rows = nom_by_phase.get("poke_deepen", [])
            if strike_rows:
                row = strike_rows[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [
                    [
                        *a[:5],
                        max(-700, min(700, a[5] + 200)),
                        max(-700, min(700, -a[6] + 360)),
                        45,
                        a[8],
                        a[9],
                    ]
                    for a in c_obj["actions"]
                ]
                _add_g_pair(row, "guarded_flat_non_tangent_poke_miss", bad)

            late_push = deepen_rows[-1:] or strike_rows[-1:]
            if late_push:
                row = late_push[0]
                c_obj = json.loads(row["assistant_text"])
                bad = [[*a[:5], 0, 0, 0, 0, a[9]] for a in c_obj["actions"]]
                _add_g_pair(row, "guarded_premature_stall_short_of_sphere", bad)

        return pairs

    ep = generate_verified_episode((project_root_str, seed, "nominal", stereo, stereo_v2, state_poke))
    if ep is None:
        return []

    if state_poke and not stereo_v2:
        # Targeted late-poke SMPO pairs on stereo-v1: upward +tangent penetration vs stall / flat <35 deg / lateral miss.
        pairs: list[dict[str, Any]] = []
        by_phase: dict[str, list[dict[str, Any]]] = {}
        for r in ep["rows"]:
            by_phase.setdefault(r["phase"], []).append(r)

        def _add_sp_pair(row: dict[str, Any], kind: str, bad_actions: list[list[int]]) -> None:
            c_obj = json.loads(row["assistant_text"])
            rej_text = json.dumps({"vision": c_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
            if rej_text != row["assistant_text"]:
                pairs.append({
                    "seed": seed,
                    "step": row["step"],
                    "fork_kind": kind,
                    "png": row["png"],
                    "side_png": row.get("side_png"),
                    "png_sha256": row["png_sha256"],
                    "state": row["state"],
                    "chosen_text": row["assistant_text"],
                    "rejected_text": rej_text,
                })

        # 1. Underside clearance vs direct equator collision
        clear_rows = by_phase.get("poke_clear", []) or by_phase.get("poke_stage", [])
        if clear_rows:
            row = clear_rows[0]
            c_obj = json.loads(row["assistant_text"])
            tip_to_ball_mm = [v / 10.0 for v in c_obj["vision"]["tip_to_ball_tenth_mm"]]
            bad = [
                [
                    *a[:5],
                    int(np.clip(round(tip_to_ball_mm[0] * 60.0), -700, 700)),
                    int(np.clip(round(tip_to_ball_mm[1] * 60.0), -700, 700)),
                    int(np.clip(round(tip_to_ball_mm[2] * 30.0), -700, 700)),
                    a[8],
                    a[9],
                ]
                for a in c_obj["actions"]
            ]
            _add_sp_pair(row, "equator_collision_instead_of_underside_clearance", bad)

        # 2. Flat <35 deg entry instead of >=45 deg upward +tangent strike
        strike_rows = by_phase.get("poke_strike", [])
        deepen_rows = by_phase.get("poke_deepen", [])
        if strike_rows:
            row = strike_rows[0]
            c_obj = json.loads(row["assistant_text"])
            bad = [
                [
                    *a[:5],
                    max(-700, min(700, a[5] + 200)),
                    max(-700, min(700, -a[6] + 360)),
                    45,  # flat <20 deg upward elevation instead of >=45 deg +tangent entry
                    a[8],
                    a[9],
                ]
                for a in c_obj["actions"]
            ]
            _add_sp_pair(row, "flat_non_tangent_poke_miss", bad)

        # 3. Lateral off-axis miss during staging/strike
        lat_candidates = strike_rows[1:2] or by_phase.get("poke_stage", [])[-1:]
        if lat_candidates:
            row = lat_candidates[0]
            c_obj = json.loads(row["assistant_text"])
            sign_x = 1 if (seed % 2 == 0) else -1
            sign_y = -1 if ((seed // 2) % 2 == 0) else 1
            bad = [
                [
                    *a[:5],
                    max(-700, min(700, a[5] + sign_x * 280)),
                    max(-700, min(700, a[6] + sign_y * 320)),
                    max(-700, min(700, a[7] - 90)),
                    a[8],
                    a[9],
                ]
                for a in c_obj["actions"]
            ]
            _add_sp_pair(row, "lateral_poke_miss", bad)

        # 4. Premature [0,0,0] freeze short of surface (direct fix for v4_stereo_smpo step-45..49 stall!)
        late_push = deepen_rows[-1:] or strike_rows[-1:]
        if late_push:
            row = late_push[0]
            c_obj = json.loads(row["assistant_text"])
            bad = [[*a[:5], 0, 0, 0, 0, a[9]] for a in c_obj["actions"]]
            _add_sp_pair(row, "premature_hold_short_of_surface", bad)

        return pairs

    if stereo_v2:
        pairs: list[dict[str, Any]] = []
        by_phase: dict[str, list[dict[str, Any]]] = {}
        for r in ep["rows"]:
            by_phase.setdefault(r["phase"], []).append(r)

        def _add_pair(row: dict[str, Any], kind: str, bad_actions: list[list[int]]) -> None:
            c_obj = json.loads(row["assistant_text"])
            rej_text = json.dumps({"vision": c_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
            if rej_text != row["assistant_text"]:
                pairs.append({
                    "seed": seed,
                    "step": row["step"],
                    "fork_kind": kind,
                    "png": row["png"],
                    "side_png": row.get("side_png"),
                    "png_sha256": row["png_sha256"],
                    "state": row["state"],
                    "chosen_text": row["assistant_text"],
                    "rejected_text": rej_text,
                })

        # 1. Pre-insertion heelward/shallow approach fork
        pre_rows = by_phase.get("receiver_pre_insert", [])
        if pre_rows:
            row = pre_rows[len(pre_rows) // 2]
            c_obj = json.loads(row["assistant_text"])
            bad = [[*a[:5], max(-1000, min(1000, a[5] + 260)), a[6], a[7], -850, a[9]] for a in c_obj["actions"]]
            _add_pair(row, "heelward_or_shallow_approach", bad)

        # 2. Insertion bite alignment fork
        ins_rows = by_phase.get("receiver_insert", [])
        if ins_rows:
            row = ins_rows[-1]
            c_obj = json.loads(row["assistant_text"])
            bad = [[*a[:5], max(-1000, min(1000, a[5] - 380)), a[6], a[7], -900, a[9]] for a in c_obj["actions"]]
            _add_pair(row, "missed_insertion_bite", bad)

        # 3. Premature donor release drop fork
        clamp_rows = by_phase.get("receiver_clamp", [])
        if clamp_rows:
            row = clamp_rows[0]
            c_obj = json.loads(row["assistant_text"])
            bad = []
            for i, a in enumerate(c_obj["actions"]):
                b = list(a)
                b[4] = 1
                if i == 0:
                    b[9] = 1
                bad.append(b)
            _add_pair(row, "premature_donor_release_drop", bad)

        # 4. Equator / shaft collision instead of underside clearance fork
        clear_rows = by_phase.get("poke_clear", []) or by_phase.get("poke_stage", [])
        if clear_rows:
            row = clear_rows[0]
            c_obj = json.loads(row["assistant_text"])
            tip_to_ball_mm = [v / 10.0 for v in c_obj["vision"]["tip_to_ball_tenth_mm"]]
            bad = []
            for a in c_obj["actions"]:
                b = list(a)
                b[5] = int(np.clip(round(tip_to_ball_mm[0] * 60.0), -700, 700))
                b[6] = int(np.clip(round(tip_to_ball_mm[1] * 60.0), -700, 700))
                b[7] = int(np.clip(round(tip_to_ball_mm[2] * 30.0), -700, 700))
                bad.append(b)
            _add_pair(row, "equator_collision_instead_of_underside_clearance", bad)

        # 5. Flat <45 deg / non-tangent entry fork
        strike_rows = by_phase.get("poke_strike", [])
        if strike_rows:
            row = strike_rows[0]
            c_obj = json.loads(row["assistant_text"])
            bad = []
            for a in c_obj["actions"]:
                b = list(a)
                b[5] = max(-700, min(700, b[5] + 220))
                b[6] = max(-700, min(700, -b[6] + 380))
                b[7] = 60  # flat (<20 deg elevation) sideways sweep instead of >=45 deg upward tangent!
                bad.append(b)
            _add_pair(row, "flat_non_tangent_poke_miss", bad)

        # 6. Premature [0,0,0] freeze right outside the sphere surface (the step-49 stall failure!)
        if len(strike_rows) >= 2:
            row = strike_rows[-1]
            c_obj = json.loads(row["assistant_text"])
            bad = [[*a[:5], 0, 0, 0, 0, a[9]] for a in c_obj["actions"]]
            _add_pair(row, "premature_hold_short_of_surface", bad)

        return pairs

    by_step = {r["step"]: r for r in ep["rows"]}
    pairs: list[dict[str, Any]] = []

    # 1. Receiver approach/insertion bite quality fork (step 20 & step 24): outward 60% bite vs missed/shallow offset
    for fork_step, bad_dx, bad_pitch, kind in (
        (20, 260, -850, "heelward_or_shallow_approach"),
        (24, -380, -900, "missed_insertion_bite"),
    ):
        row = by_step[fork_step]
        chosen_obj = json.loads(row["assistant_text"])
        bad_actions = []
        for a in chosen_obj["actions"]:
            b = list(a)
            b[5] = max(-1000, min(1000, b[5] + bad_dx))
            b[8] = bad_pitch
            bad_actions.append(b)
        rejected_text = json.dumps({"vision": chosen_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
        if rejected_text != row["assistant_text"]:
            pairs.append({
                "seed": seed,
                "step": fork_step,
                "fork_kind": kind,
                "png": row["png"],
                "side_png": row.get("side_png"),
                "png_sha256": row["png_sha256"],
                "state": row["state"],
                "chosen_text": row["assistant_text"],
                "rejected_text": rejected_text,
            })

    # 2. Premature donor release fork (step 25): keep donor closed while receiver clamps vs open donor early (drop!)
    row25 = by_step[25]
    c25 = json.loads(row25["assistant_text"])
    early_open_actions = []
    for i, a in enumerate(c25["actions"]):
        b = list(a)
        b[4] = 1  # premature donor jaw opening!
        if i == 0:
            b[9] = 1  # receiver still open -> guaranteed drop!
        early_open_actions.append(b)
    rej25 = json.dumps({"vision": c25["vision"], "actions": early_open_actions}, separators=(",", ":"))
    pairs.append({
        "seed": seed,
        "step": 25,
        "fork_kind": "premature_donor_release_drop",
        "png": row25["png"],
        "side_png": row25.get("side_png"),
        "png_sha256": row25["png_sha256"],
        "state": row25["state"],
        "chosen_text": row25["assistant_text"],
        "rejected_text": rej25,
    })

    # 3. Underside point-first poke forks (step 35 & step 43): route below & upward along tangent vs direct/flat equator miss!
    for fork_step, kind in ((35, "equator_collision_instead_of_underside_clearance"), (43, "flat_non_tangent_poke_miss")):
        row = by_step[fork_step]
        c_obj = json.loads(row["assistant_text"])
        tip_to_ball_mm = [v / 10.0 for v in c_obj["vision"]["tip_to_ball_tenth_mm"]]
        bad_actions = []
        for a in c_obj["actions"]:
            b = list(a)
            if fork_step == 35:
                # Drive straight toward sphere center from current height (hits equator/shaft!)
                b[5] = int(np.clip(round(tip_to_ball_mm[0] * 60.0), -700, 700))
                b[6] = int(np.clip(round(tip_to_ball_mm[1] * 60.0), -700, 700))
                b[7] = int(np.clip(round(tip_to_ball_mm[2] * 30.0), -700, 700))
            else:
                # Sweep sideways/downward instead of upward along sharp tip tangent
                b[6] = max(-700, min(700, -b[6] + 350))
                b[7] = -250
            bad_actions.append(b)
        rej_text = json.dumps({"vision": c_obj["vision"], "actions": bad_actions}, separators=(",", ":"))
        if rej_text != row["assistant_text"]:
            pairs.append({
                "seed": seed,
                "step": fork_step,
                "fork_kind": kind,
                "png": row["png"],
                "side_png": row.get("side_png"),
                "png_sha256": row["png_sha256"],
                "state": row["state"],
                "chosen_text": row["assistant_text"],
                "rejected_text": rej_text,
            })

    return pairs


def collect_episodes_parallel(
    project_root: Path,
    seed_start: int,
    target_count: int,
    mode: str,
    *,
    workers: int = 6,
    forbidden_reset_hashes: set[str] | None = None,
    stereo: bool = False,
    stereo_v2: bool = False,
    state_poke: bool = False,
    guarded_v1: bool = False,
    handoff_v3: bool = False,
) -> list[dict[str, Any]]:
    """Collect `target_count` strictly verified episodes starting from `seed_start`."""
    collected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set(forbidden_reset_hashes or ())
    cursor = seed_start
    batch_size = max(workers * 2, target_count - len(collected) + 4)

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        while len(collected) < target_count:
            needed = target_count - len(collected)
            span = needed + max(4, workers)
            candidate_seeds = list(range(cursor, cursor + span))
            cursor += span
            reject_overlapping_seeds(candidate_seeds, project_root)
            for ep in pool.map(
                generate_verified_episode,
                [(str(project_root), s, mode, stereo, stereo_v2, state_poke, guarded_v1, handoff_v3) for s in candidate_seeds],
            ):
                if ep is None or ep["initial_layout_sha256"] in seen_hashes:
                    continue
                seen_hashes.add(ep["initial_layout_sha256"])
                collected.append(ep)
                if len(collected) >= target_count:
                    break
    return collected


def generate_target_shift_steer_rows(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Generate balanced 4-quadrant (+X/-X/+Y/-Y) 3D target-shift visual steering rows with identical robot telemetry."""
    project_root_str, seed, stereo = args
    project_root = Path(project_root_str)
    sys.path.insert(0, str(project_root))
    import pybullet as p
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import actor, world
    from measurements import rotation
    from .stereo_sensors import observe_dual_view

    selected_pitch: float | None = None
    for pitch_ins in CANDIDATE_INSERTION_PITCHES:
        grade = GripGrade()
        targets: dict[str, Any] = {}
        with world(seed) as (env, obs):
            for tick in range(EPISODE_STEPS):
                raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal")
                obs, _, _, _ = grade.step(env, obs, dequantize_tick_action(quantize_native_action(raw_act)))
        res = grade.result()
        if is_strict_gold_outcome(res, score_surgeon_episode(res))[0]:
            selected_pitch = pitch_ins
            break
    if selected_pitch is None:
        return []

    rng = np.random.default_rng(seed * 131 + 7)
    rows: list[dict[str, Any]] = []
    # Steps 36 (tick 35), 41 (tick 40), 43 (tick 42), 44 (tick 43), 45 (tick 44), 46 (tick 45)
    shift_ticks = {
        35: ((0, -1), (0, 1)),
        40: ((0, -1), (0, 1)),
        42: ((0, -1), (0, 1), (1, -1), (1, 1)),
        43: ((0, -1), (0, 1), (1, -1), (1, 1)),
        44: ((0, -1), (0, 1), (1, -1), (1, 1)),
        45: ((0, -1), (0, 1), (1, -1), (1, 1)),
    }

    with world(seed) as (env, obs):
        orig_goal = np.asarray(env.goal, dtype=np.float64).copy()
        body = env.obj_ids["fixed"][0]
        targets = {}
        for tick in range(EPISODE_STEPS):
            if tick in shift_ticks:
                sid = p.saveState()
                saved_obs = {k: np.array(v, copy=True) for k, v in obs.items()}
                pos, quat = p.getLinkState(env.obj_id, 0)[4:6]
                axes = rotation(quat)
                tip = np.asarray(pos, dtype=np.float64) - 0.02 * env.SCALING * axes[:, 1]
                # For late poised steps (42..45), anchor shifts around ideal poised target tip + 8.2mm*tangent
                # (matching the 3D counterfactual probe geometry); for mid-poke (35, 40), anchor around orig_goal.
                if tick >= 42:
                    anchor = tip + 0.0082 * env.SCALING * axes[:, 0]
                else:
                    anchor = orig_goal.copy()

                for axis_idx, direction in shift_ticks[tick]:
                    p.restoreState(sid)
                    obs_c = {k: np.array(v, copy=True) for k, v in saved_obs.items()}
                    targets_c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in targets.items()}

                    mag_mm = float(rng.uniform(4.0, 8.5)) if tick <= 40 else float(rng.uniform(3.5, 7.0))
                    delta_mm = np.zeros(3, dtype=np.float64)
                    delta_mm[axis_idx] = direction * mag_mm
                    # Small orthogonal jitter keeps vision-to-motor coupling genuinely 3D without drowning primary axis
                    other_axis = 1 - axis_idx
                    delta_mm[other_axis] = float(rng.uniform(-1.5, 1.5))
                    delta_mm[2] = float(rng.uniform(-1.2, 1.2))
                    new_goal_sim = anchor + delta_mm * (env.SCALING / 1000.0)
                    p.resetBasePositionAndOrientation(body, new_goal_sim, (0, 0, 0, 1))
                    env.goal = new_goal_sim.copy()
                    obs_c["desired_goal"] = new_goal_sim.copy()

                    step_num = tick + 1
                    if stereo:
                        png_list, state = observe_dual_view(env, step_num)
                        png_bytes, side_png_bytes = png_list[0], png_list[1]
                    else:
                        png_bytes, state = actor.observe(env, step_num)
                        side_png_bytes = None
                    vision = _needle_keypoints(env, state)

                    chunk_actions: list[list[float]] = []
                    horizon = min(CHUNK_HORIZON, EPISODE_STEPS - tick)
                    for k in range(horizon):
                        raw_a, _ = compute_expert_action(
                            env, obs_c, tick + k, targets_c, pitch_ins=selected_pitch, mode="nominal"
                        )
                        exec_a = dequantize_tick_action(quantize_native_action(raw_a))
                        chunk_actions.append(exec_a.tolist())
                        obs_c, _, _, _ = env.step(exec_a)
                        obs_c["desired_goal"] = new_goal_sim.copy()

                    act_ch = 5 if axis_idx == 0 else 6
                    if chunk_actions and chunk_actions[0][act_ch] * direction >= 0.12:
                        ax_tag = "x" if axis_idx == 0 else "y"
                        sign_tag = "pos" if direction > 0 else "neg"
                        rows.append({
                            "seed": seed,
                            "mode": f"target_shift_{ax_tag}_{sign_tag}",
                            "step": step_num,
                            "png": png_bytes,
                            "side_png": side_png_bytes,
                            "png_sha256": sha256(png_bytes).hexdigest(),
                            "state": state,
                            "vision": vision,
                            "assistant_text": encode_assistant_target(vision, chunk_actions),
                        })

                p.restoreState(sid)
                p.removeState(sid)
                env.goal = orig_goal.copy()
                obs = saved_obs

            raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=selected_pitch, mode="nominal")
            obs, _, _, _ = env.step(dequantize_tick_action(quantize_native_action(raw_act)))

    return rows


def collect_target_shift_rows_parallel(
    project_root: Path,
    seed_start: int,
    seed_count: int,
    *,
    workers: int = 8,
    stereo: bool = True,
) -> list[dict[str, Any]]:
    """Collect balanced 3D target-shift steering rows across `seed_count` clean training seeds."""
    candidate_seeds = list(range(seed_start, seed_start + seed_count))
    reject_overlapping_seeds(candidate_seeds, project_root)
    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for batch in pool.map(
            generate_target_shift_steer_rows,
            [(str(project_root), s, stereo) for s in candidate_seeds],
        ):
            all_rows.extend(batch)
    return all_rows


def generate_poke3d_steer_rows(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Generate balanced 6-axis (-X,+X,-Y,+Y,-Z,+Z) mid- & late-poke steering rows fixing step-36/41 X-delay and Z-height misses."""
    if len(args) == 4:
        project_root_str, seed, stereo, guarded_v1 = args
    else:
        project_root_str, seed, stereo = args
        guarded_v1 = False
    project_root = Path(project_root_str)
    sys.path.insert(0, str(project_root))
    import pybullet as p
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import actor, world
    from measurements import rotation
    from .stereo_sensors import observe_dual_view

    selected_pitch: float | None = None
    for pitch_ins in CANDIDATE_INSERTION_PITCHES:
        grade = GripGrade()
        targets: dict[str, Any] = {}
        with world(seed) as (env, obs):
            for tick in range(EPISODE_STEPS):
                if guarded_v1:
                    raw_act, _, _, _ = compute_expert_action_guarded_v1(env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal")
                else:
                    raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal")
                obs, _, _, _ = grade.step(env, obs, dequantize_tick_action(quantize_native_action(raw_act)))
        res = grade.result()
        if is_strict_gold_outcome(res, score_surgeon_episode(res))[0]:
            selected_pitch = pitch_ins
            break
    if selected_pitch is None:
        return []

    rng = np.random.default_rng(seed * 193 + 17)
    rows: list[dict[str, Any]] = []
    # Dense mid-poke X/Z steering + full 6-axis final-poke closing
    if guarded_v1:
        shift_ticks: dict[int, tuple[tuple[int, int], ...]] = {
            28: ((0, -1), (0, 1), (2, -1), (2, 1)),
            32: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            36: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            40: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            43: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
        }
    else:
        shift_ticks = {
            35: ((0, -1), (0, 1), (2, -1), (2, 1)),
            38: ((0, -1), (0, 1), (2, -1), (2, 1)),
            40: ((0, -1), (0, 1), (2, -1), (2, 1)),
            43: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            44: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            45: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
            46: ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)),
        }

    with world(seed) as (env, obs):
        orig_goal = np.asarray(env.goal, dtype=np.float64).copy()
        body = env.obj_ids["fixed"][0]
        targets = {}
        for tick in range(EPISODE_STEPS):
            if tick in shift_ticks:
                sid = p.saveState()
                saved_obs = {k: np.array(v, copy=True) for k, v in obs.items()}
                pos, quat = p.getLinkState(env.obj_id, 0)[4:6]
                axes = rotation(quat)
                tip = np.asarray(pos, dtype=np.float64) - 0.02 * env.SCALING * axes[:, 1]
                t1 = tick + 1
                dist_nom = 8.2 if (guarded_v1 or t1 <= 44) else max(2.0, 8.2 - 1.55 * (t1 - 44))
                anchor = (tip + (dist_nom / 1000.0) * env.SCALING * axes[:, 0]) if (tick >= 36 if guarded_v1 else tick >= 43) else orig_goal.copy()

                for axis_idx, direction in shift_ticks[tick]:
                    p.restoreState(sid)
                    obs_c = {k: np.array(v, copy=True) for k, v in saved_obs.items()}
                    targets_c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in targets.items()}

                    if tick <= (32 if guarded_v1 else 40):
                        mag_mm = float(rng.uniform(5.0, 12.0)) if axis_idx == 0 else float(rng.uniform(4.0, 9.0))
                    else:
                        mag_mm = float(rng.uniform(2.5, 7.5)) if axis_idx in (0, 1) else float(rng.uniform(3.0, 8.0))
                    delta_mm = np.zeros(3, dtype=np.float64)
                    delta_mm[axis_idx] = direction * mag_mm
                    for other in (0, 1, 2):
                        if other != axis_idx:
                            delta_mm[other] = float(rng.uniform(-1.5, 1.5))
                    new_goal_sim = anchor + delta_mm * (env.SCALING / 1000.0)
                    p.resetBasePositionAndOrientation(body, new_goal_sim, (0, 0, 0, 1))
                    env.goal = new_goal_sim.copy()
                    obs_c["desired_goal"] = new_goal_sim.copy()

                    step_num = tick + 1
                    if stereo:
                        png_list, state = observe_dual_view(env, step_num)
                        png_bytes, side_png_bytes = png_list[0], png_list[1]
                    else:
                        png_bytes, state = actor.observe(env, step_num)
                        side_png_bytes = None
                    vision = _needle_keypoints(env, state)

                    chunk_actions: list[list[float]] = []
                    horizon = min(CHUNK_HORIZON, EPISODE_STEPS - tick)
                    for k in range(horizon):
                        if guarded_v1:
                            raw_a, _, _, _ = compute_expert_action_guarded_v1(
                                env, obs_c, tick + k, targets_c, pitch_ins=selected_pitch, mode="nominal"
                            )
                        else:
                            raw_a, _ = compute_expert_action(
                                env, obs_c, tick + k, targets_c, pitch_ins=selected_pitch, mode="nominal"
                            )
                        exec_a = dequantize_tick_action(quantize_native_action(raw_a))
                        chunk_actions.append(exec_a.tolist())
                        obs_c, _, _, _ = env.step(exec_a)
                        obs_c["desired_goal"] = new_goal_sim.copy()

                    act_ch = 5 + axis_idx
                    if chunk_actions and chunk_actions[0][act_ch] * direction >= 0.12:
                        ax_tag = ("x", "y", "z")[axis_idx]
                        sign_tag = "pos" if direction > 0 else "neg"
                        rows.append({
                            "seed": seed,
                            "mode": f"poke3d_{ax_tag}_{sign_tag}",
                            "step": step_num,
                            "png": png_bytes,
                            "side_png": side_png_bytes,
                            "png_sha256": sha256(png_bytes).hexdigest(),
                            "state": state,
                            "vision": vision,
                            "assistant_text": encode_assistant_target(vision, chunk_actions),
                        })

                p.restoreState(sid)
                p.removeState(sid)
                env.goal = orig_goal.copy()
                obs = saved_obs

            if guarded_v1:
                raw_act, _, _, _ = compute_expert_action_guarded_v1(env, obs, tick, targets, pitch_ins=selected_pitch, mode="nominal")
            else:
                raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=selected_pitch, mode="nominal")
            obs, _, _, _ = env.step(dequantize_tick_action(quantize_native_action(raw_act)))

    return rows


def collect_poke3d_rows_parallel(
    project_root: Path,
    seed_start: int,
    seed_count: int,
    *,
    workers: int = 8,
    stereo: bool = True,
    guarded_v1: bool = False,
) -> list[dict[str, Any]]:
    """Collect balanced 6-axis (-X,+X,-Y,+Y,-Z,+Z) mid- & late-poke steering rows across clean training seeds."""
    candidate_seeds = list(range(seed_start, seed_start + seed_count))
    reject_overlapping_seeds(candidate_seeds, project_root)
    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for batch in pool.map(
            generate_poke3d_steer_rows,
            [(str(project_root), s, stereo, guarded_v1) for s in candidate_seeds],
        ):
            all_rows.extend(batch)
    return all_rows

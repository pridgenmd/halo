#!/usr/bin/env python3
"""Stage 3 on-policy heelward miner, physics-verified anti-heelward pair generator, and balanced SMPO dataset builder."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from typing import Any

import numpy as np
from PIL import Image

WORK = Path("/content/v12_1_work")
HALO_ROOT = WORK / "halo"
ST_DIR = HALO_ROOT / "surgical_transfer"
STAGE = WORK / "sim_stage"
STAGED_PROJ = STAGE / "project"

# Prioritize outward-margin teacher candidates (away_deg in [+6, +20], arc in [0.57, 0.63], cross >= 80)
S3_TEACHER_CANDIDATES: tuple[tuple[float, float, float], ...] = (
    (72.0, 0.60, 0.0),
    (76.0, 0.60, 0.0),
    (68.0, 0.60, 0.0),
    (80.0, 0.60, 0.0),
    (72.0, 0.59, 0.0),
    (72.0, 0.61, 0.0),
    (76.0, 0.59, 0.0),
    (76.0, 0.61, 0.0),
    (68.0, 0.59, 0.0),
    (68.0, 0.61, 0.0),
    (74.0, 0.60, 0.0),
    (70.0, 0.60, 0.0),
    (72.0, 0.60, 1.2),
    (72.0, 0.60, -0.8),
    (72.0, 0.60, 0.8),
    (64.0, 0.60, 0.0),
)


def ensure_sim_light() -> None:
    """Attach staged SurRoL project to sys.path without requiring PyTorch (works on CPU or GPU VM)."""
    for p in (str(HALO_ROOT), str(ST_DIR), str(STAGED_PROJ)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not (STAGE / "surgical_needle_regrasp/upstream/surrol").is_dir():
        import judge
        sibling = STAGE / "surgical_needle_regrasp"
        if STAGE.exists():
            raise FileExistsError(STAGE)
        STAGE.mkdir(parents=True)
        shutil.copytree(judge.PROJECT, STAGED_PROJ, ignore=shutil.ignore_patterns("__pycache__", "*.jsonl"))
        original = judge.HERE / "surgical_needle_regrasp"
        for name in ("scene.py", "paired_grip/rubric.py"):
            target = sibling / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / name, target)
        judge.stage_surrol(sibling, judge.read(STAGED_PROJ / "competition_prep/runtime/files.json"), None)
        print("[sim] Staged SurRoL persistently at", STAGE, flush=True)


def is_outward_margin_keep(
    grade_result: dict[str, Any],
    surgeon_result: dict[str, Any],
    *,
    min_away: float = 6.0,
    max_away: float = 22.0,
    min_arc: float = 0.57,
    max_arc: float = 0.63,
    min_cross: float = 80.0,
    max_tilt: float = 28.0,
) -> tuple[bool, dict[str, float]]:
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
        if not (min_arc <= arc <= max_arc and crossing >= min_cross and min_away <= away <= max_away and tilt <= max_tilt):
            metrics["away_deg"] = metrics.get("away_pre", away)
            return False, metrics

    metrics["away_deg"] = metrics["away_pre"]
    metrics["away_drift"] = round(abs(metrics["away_end"] - metrics["away_pre"]), 2)
    if metrics["away_drift"] > 2.0:
        return False, metrics
    return True, metrics


def _verified_outward_recovery_chunk(
    seed: int,
    prefix_actions: list[np.ndarray],
    start_step: int,
) -> tuple[list[np.ndarray], dict[str, Any], dict[str, Any]] | None:
    """Replay prefix_actions to reach on-policy state at start_step; prioritize outward-margin Keep recovery."""
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world
    from surgical_transfer.autonomous.codec import (
        CHUNK_HORIZON,
        EPISODE_STEPS,
        dequantize_tick_action,
        quantize_native_action,
    )
    from surgical_transfer.autonomous.stereo_sensors import observe_dual_view
    from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode
    from surgical_transfer.autonomous.teacher import (
        _handoff_v3_vision,
        compute_expert_action_handoff_v3,
        is_high_margin_keep_outcome,
    )

    candidates = S3_TEACHER_CANDIDATES[:2] if start_step >= 28 else S3_TEACHER_CANDIDATES
    fallback = None

    for pitch_ins, bite_frac, dx_offset in candidates:
        grade = GripGrade()
        targets: dict[str, Any] = {}
        recovery_actions: list[np.ndarray] = []
        vision_at_fork: dict[str, Any] | None = None
        with world(seed) as (env, obs):
            for act in prefix_actions:
                obs, _, _, _ = grade.step(env, obs, act)
            _, fork_state = observe_dual_view(env, start_step, stereo_v3=True)
            vision_at_fork = _handoff_v3_vision(
                env, fork_state, pitch_ins=pitch_ins, bite_frac=bite_frac, dx_offset=dx_offset
            )
            interrupted = False
            for tick in range(start_step - 1, EPISODE_STEPS):
                raw_act, _, _, _ = compute_expert_action_handoff_v3(
                    env,
                    obs,
                    tick,
                    targets,
                    pitch_ins=pitch_ins,
                    bite_frac=bite_frac,
                    dx_offset=dx_offset,
                    mode="dagger",
                )
                exec_act = dequantize_tick_action(quantize_native_action(raw_act))
                obs, _, _, _ = grade.step(env, obs, exec_act)
                if len(recovery_actions) < CHUNK_HORIZON:
                    recovery_actions.append(exec_act)
                if grade.interrupted:
                    interrupted = True
                    break
            if interrupted:
                continue
            res = grade.result()
            surgeon = score_surgeon_episode(res)
            ok_strict, m_strict = is_outward_margin_keep(res, surgeon)
            if ok_strict and recovery_actions and vision_at_fork is not None:
                return recovery_actions, vision_at_fork, {
                    "tier": "strict_outward",
                    "pitch_ins": pitch_ins,
                    "bite_frac": bite_frac,
                    "dx_offset": dx_offset,
                    **m_strict,
                }
            if fallback is None:
                ok_hm, m_hm = is_high_margin_keep_outcome(res, surgeon)
                if ok_hm and recovery_actions and vision_at_fork is not None:
                    fallback = (
                        recovery_actions,
                        vision_at_fork,
                        {
                            "tier": "high_margin_fallback",
                            "pitch_ins": pitch_ins,
                            "bite_frac": bite_frac,
                            "dx_offset": dx_offset,
                            **m_hm,
                        },
                    )
    return fallback


def cmd_mine_s3(args) -> None:
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")
    import v12_3_diag_mine as dm
    dm.ensure_sim()
    import judge as base_judge
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world
    from surgical_transfer.autonomous.codec import (
        ActionFormatError,
        CHUNK_HORIZON,
        EPISODE_STEPS,
        build_observation_text,
        encode_assistant_target,
        parse_action_chunk,
        system_prompt_for_state,
    )
    from surgical_transfer.autonomous.evaluator import _active_replan_horizon
    from surgical_transfer.autonomous.stereo_sensors import observe_dual_view
    from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode
    from surgical_transfer.autonomous.teacher import reject_overlapping_seeds

    seeds = list(range(args.seed_start, args.seed_start + args.count))
    reject_overlapping_seeds(seeds, STAGED_PROJ)

    out_dir = Path(args.output)
    if out_dir.exists() and not args.append:
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(exist_ok=True)
    pairs_path = out_dir / "mined_pairs.jsonl"
    sft_path = out_dir / "dagger_sft.jsonl"

    model, query_fn = dm.load_vlm_query_fn(Path(args.merged_dir))
    mined_pairs = 0
    dagger_rows = 0
    keep_anchors = 0
    fork_counts: Counter[str] = Counter()
    if args.append and pairs_path.is_file():
        for ln in pairs_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                mined_pairs += 1
                fork_counts[json.loads(ln).get("fork_kind", "unknown")] += 1
    if args.append and sft_path.is_file():
        for ln in sft_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                m = json.loads(ln).get("mode", "")
                if m == "onpolicy_keep_anchor":
                    keep_anchors += 1
                else:
                    dagger_rows += 1
    episode_summaries = []
    t0 = monotonic()
    file_mode = "a" if args.append else "w"

    with pairs_path.open(file_mode, encoding="utf-8") as out_pairs, sft_path.open(file_mode, encoding="utf-8") as out_sft:
        for idx, seed in enumerate(seeds, 1):
            grade = GripGrade()
            trace = []
            executed: list[np.ndarray] = []
            pending: list[np.ndarray] = []
            with world(seed) as (env, obs):
                for tick in range(1, EPISODE_STEPS + 1):
                    if not pending:
                        png_input, state = observe_dual_view(env, tick, stereo_v2=False, stereo_v3=True)
                        obs_text = build_observation_text(state, stereo_v2=False, stereo_v3=True)
                        reply = query_fn(png_input, obs_text)
                        valid = False
                        if reply["complete"]:
                            try:
                                chunk, meta = parse_action_chunk(reply["text"])
                                valid = True
                            except ActionFormatError:
                                chunk = [np.zeros(10)]
                                meta = {"vision": None}
                        else:
                            chunk = [np.zeros(10)]
                            meta = {"vision": None}
                        horizon = min(
                            _active_replan_horizon(
                                tick,
                                replan_every=5,
                                window_replan_every=2,
                                window_replan_start=11,
                                window_replan_end=24,
                            ),
                            len(chunk),
                        )
                        pending = list(chunk[:horizon])
                        trace.append({
                            "step": tick,
                            "prefix_len": len(executed),
                            "png": png_input[0],
                            "side_png": png_input[1],
                            "state": state,
                            "obs_text": obs_text,
                            "model_text": reply["text"],
                            "vision_pred": meta.get("vision"),
                            "valid": valid,
                            "model_chunk": [a.copy() for a in chunk[: min(CHUNK_HORIZON, EPISODE_STEPS - tick + 1)]],
                        })
                    act = pending.pop(0)
                    executed.append(act.copy())
                    obs, _, _, _ = grade.step(env, obs, act)

            res = grade.result()
            surgeon = score_surgeon_episode(res)
            nr = res["needle_reward"]
            pre = nr.get("last_clear_pre_entry")
            pre_away = round(90.0 - float(pre["measurements"]["bite_to_point_vs_jaw_deg"]), 2) if pre else None
            pre_arc = round(float(pre["measurements"]["arc_fraction"]), 4) if pre else None
            pre_cross = round(float(pre["measurements"]["crossing_deg"]), 2) if pre else None
            is_ho = bool(res["physical_handoff"])
            is_keep = bool(is_ho and not surgeon["regrasp_phases"] and not surgeon["structural_failures"])
            strict_outward, hm = is_outward_margin_keep(res, surgeon)

            episode_summaries.append({
                "seed": seed,
                "handoff": is_ho,
                "keep": is_keep,
                "strict_outward_keep": strict_outward,
                "pre_away_deg": pre_away,
                "pre_arc": pre_arc,
                "pre_cross": pre_cross,
                "withheld_reasons": nr["withheld_reasons"],
                "regrasp_phases": surgeon["regrasp_phases"],
                "v3_reward": round(float(surgeon["total"]), 4),
            })

            if is_keep:
                # Save clean on-policy Keep anchor rows on critical steps 13, 15, 17, 19
                if strict_outward or (pre_away is not None and pre_away >= 2.0):
                    for q in trace:
                        if q["valid"] and q["step"] in (13, 15, 17, 19):
                            img_name = f"anchor_{seed}_{q['step']:02d}.png"
                            side_name = f"anchor_{seed}_{q['step']:02d}_side.png"
                            (images_dir / img_name).write_bytes(q["png"])
                            (images_dir / side_name).write_bytes(q["side_png"])
                            sys_prompt = system_prompt_for_state(q["state"], stereo=True, stereo_v3=True)
                            out_sft.write(json.dumps({
                                "prompt": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": q["obs_text"]},
                                    {"role": "assistant", "content": q["model_text"].strip()},
                                ],
                                "images": [f"images/{img_name}", f"images/{side_name}"],
                                "seed": seed,
                                "mode": "onpolicy_keep_anchor",
                                "step": q["step"],
                            }, separators=(",", ":")) + "\n")
                            keep_anchors += 1
                    out_sft.flush()
                print(
                    f"[mine-s3] {idx:02d}/{len(seeds)} seed={seed} KEEP(strict={strict_outward}) "
                    f"away={pre_away} arc={pre_arc} cross={pre_cross} | "
                    f"pairs={mined_pairs} anchors={keep_anchors} kinds={dict(fork_counts)}",
                    flush=True,
                )
                continue

            # Determine episode failure category
            is_heelward = is_ho and (
                "heelward_pre_entry" in nr["withheld_reasons"]
                or "heelward_ending" in nr["withheld_reasons"]
                or (pre_away is not None and pre_away < -3.0)
            )
            ep_fork_kind = (
                "onpolicy_s2b_heelward_to_keep"
                if is_heelward
                else ("onpolicy_s2b_grip_foul_to_keep" if is_ho else "onpolicy_s2b_missed_bite_or_drop")
            )

            # Recover from every pre-release on-policy state on steps 11..24 (skip once donor jaw1 already opened!)
            seed_pairs = 0
            for q in trace:
                step_n = q["step"]
                if step_n < 10 or step_n > 25:
                    continue
                if float(q["state"]["tools"]["psm1"]["jaw_deg"]) > 18.0:
                    continue
                rec = _verified_outward_recovery_chunk(seed, executed[: q["prefix_len"]], step_n)
                if rec is None:
                    continue
                rec_chunk, fork_vision, rec_meta = rec
                chosen_text = encode_assistant_target(fork_vision, rec_chunk)

                img_name = f"dagger_{seed}_{step_n:02d}.png"
                side_name = f"dagger_{seed}_{step_n:02d}_side.png"
                (images_dir / img_name).write_bytes(q["png"])
                (images_dir / side_name).write_bytes(q["side_png"])
                img_rels = [f"images/{img_name}", f"images/{side_name}"]
                sys_prompt = system_prompt_for_state(q["state"], stereo=True, stereo_v3=True)

                out_sft.write(json.dumps({
                    "prompt": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": q["obs_text"]},
                        {"role": "assistant", "content": chosen_text},
                    ],
                    "images": img_rels,
                    "seed": seed,
                    "mode": "dagger_recovery_s3",
                    "step": step_n,
                }, separators=(",", ":")) + "\n")
                dagger_rows += 1

                m_chunk = q["model_chunk"]
                cmp_len = min(len(m_chunk), len(rec_chunk))
                max_diff = max(
                    (float(np.max(np.abs(m_chunk[i] - rec_chunk[i]))) for i in range(cmp_len)),
                    default=1.0,
                )
                jaw_diff = any(
                    (m_chunk[i][4] != rec_chunk[i][4] or m_chunk[i][9] != rec_chunk[i][9])
                    for i in range(cmp_len)
                )
                delta_thresh = 0.035 if 11 <= step_n <= 22 else 0.08
                if (
                    (not q["valid"] or jaw_diff or max_diff >= delta_thresh)
                    and q["model_text"].strip()
                    and chosen_text != q["model_text"].strip()
                ):
                    pair_record = {
                        "prompt": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": q["obs_text"]},
                        ],
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": q["model_text"].strip()}],
                        "images": img_rels,
                        "seed": seed,
                        "step": step_n,
                        "fork_kind": ep_fork_kind,
                        "max_diff": round(max_diff, 4),
                        "jaw_diff": jaw_diff,
                        "rec_meta": rec_meta,
                    }
                    out_pairs.write(json.dumps(pair_record, separators=(",", ":")) + "\n")
                    mined_pairs += 1
                    seed_pairs += 1
                    fork_counts[ep_fork_kind] += 1
            out_sft.flush()
            out_pairs.flush()
            print(
                f"[mine-s3] {idx:02d}/{len(seeds)} seed={seed} HO={int(is_ho)} KEEP=0 ({ep_fork_kind}) "
                f"away={pre_away} arc={pre_arc} cross={pre_cross} +{seed_pairs}pairs | "
                f"total_pairs={mined_pairs} kinds={dict(fork_counts)}",
                flush=True,
            )

    dt = monotonic() - t0
    summary = {
        "seeds_rolled_out": len(seeds),
        "seed_range": [seeds[0], seeds[-1]],
        "elapsed_s": round(dt, 1),
        "handoff_episodes": sum(int(e["handoff"]) for e in episode_summaries),
        "keep_episodes": sum(int(e["keep"]) for e in episode_summaries),
        "strict_outward_keep_episodes": sum(int(e["strict_outward_keep"]) for e in episode_summaries),
        "dagger_sft_rows": dagger_rows,
        "keep_anchor_rows": keep_anchors,
        "mined_pairs": mined_pairs,
        "fork_kind_counts": dict(fork_counts),
        "episodes": episode_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 3 ON-POLICY MINING COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2), flush=True)
    pass  # Outputs stay in local scratch.
    del model
    import torch
    torch.cuda.empty_cache()


def _neutral_finish_action(env, obs, targets: dict[str, Any]) -> np.ndarray:
    """Neutral post-clamp donor release + carry hold to evaluate what settled grip a candidate clamp produces."""
    from measurements import p
    st = obs["observation"]
    donor = st[:3] * 200.0
    receiver = st[7:10] * 200.0
    jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
    jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))

    # Phase 3: donor open & receiver closed -> clear donor & zero-torque carry hold
    if jaw1_deg > 18.0 and jaw2_deg <= 18.0:
        if "donor_release_pos" not in targets:
            targets["donor_release_pos"] = donor.copy()
        d_base = targets["donor_release_pos"]
        act = np.zeros(10, dtype=np.float64)
        if donor[1] < 30.5:
            d_target = np.array([d_base[0] - 5.0, 32.2, d_base[2] + 5.0], dtype=np.float64)
            act[:3] = np.clip((d_target - donor) / 10.0, -0.55, 0.55)
        act[4], act[9] = 1.0, -1.0
        if donor[1] < 9.5:
            return act
        if "carry_target" not in targets:
            targets["carry_target"] = receiver + np.array([0.0, -11.0, 3.5], dtype=np.float64)
        delta = targets["carry_target"] - receiver
        if float(np.linalg.norm(delta)) > 1.0:
            act[5:8] = np.clip(delta / 10.0, -0.45, 0.45)
        return act

    # Phase 2: both jaws closed -> if receiver contacts needle bilaterally, hold 1 tick then open donor!
    if jaw1_deg <= 18.0 and jaw2_deg <= 18.0:
        contacts = p.getContactPoints(bodyA=env.obj_id)
        jaws = {pt[4] for pt in contacts if pt[2] == env.psm2.body and pt[4] in (6, 7)}
        if len(jaws) >= 1:
            ht = int(targets.get("hold_ticks", 0))
            if ht < 1:
                targets["hold_ticks"] = ht + 1
                act = np.zeros(10, dtype=np.float64)
                act[4], act[9] = -1.0, -1.0
                return act
            act = np.zeros(10, dtype=np.float64)
            act[4], act[9] = 1.0, -1.0
            return act

    # Otherwise close receiver at current pose and hold donor until contact
    act = np.zeros(10, dtype=np.float64)
    act[4], act[9] = -1.0, -1.0
    return act


def _synth_anti_heelward_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Generate physics-verified anti-heelward & grip-foul SMPO pairs for one seed."""
    staged_proj_str, st_dir_str, halo_root_str, seed = args
    for p in (halo_root_str, st_dir_str, staged_proj_str):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world
    from surgical_transfer.autonomous.codec import (
        CHUNK_HORIZON,
        EPISODE_STEPS,
        build_observation_text,
        dequantize_tick_action,
        encode_assistant_target,
        quantize_native_action,
        system_prompt_for_state,
    )
    from surgical_transfer.autonomous.stereo_sensors import observe_dual_view
    from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode
    from surgical_transfer.autonomous.teacher import (
        _handoff_v3_vision,
        compute_expert_action_handoff_v3,
        is_high_margin_keep_outcome,
    )

    # 1. Find best outward-margin teacher trajectory on this seed
    best_cfg = None
    best_away = -999.0
    for pitch_ins, bite_frac, dx_offset in S3_TEACHER_CANDIDATES:
        grade = GripGrade()
        targets: dict[str, Any] = {}
        with world(seed) as (env, obs):
            for tick in range(EPISODE_STEPS):
                raw_act, _, _, _ = compute_expert_action_handoff_v3(
                    env, obs, tick, targets, pitch_ins=pitch_ins, bite_frac=bite_frac, dx_offset=dx_offset, mode="nominal"
                )
                exec_act = dequantize_tick_action(quantize_native_action(raw_act))
                obs, _, _, _ = grade.step(env, obs, exec_act)
                if grade.interrupted:
                    break
        res = grade.result()
        surgeon = score_surgeon_episode(res)
        ok, m = is_outward_margin_keep(res, surgeon)
        if ok:
            best_cfg = (pitch_ins, bite_frac, dx_offset, m)
            break
        ok_hm, m_hm = is_high_margin_keep_outcome(res, surgeon)
        if ok_hm and m_hm.get("away_deg", -999.0) > best_away:
            best_away = m_hm["away_deg"]
            best_cfg = (pitch_ins, bite_frac, dx_offset, m_hm)

    if best_cfg is None:
        return []

    pitch_ins, bite_frac, dx_offset, chosen_metrics = best_cfg

    # 2. Replay nominal episode once to capture exact actions, phases, and candidate fork ticks
    grade = GripGrade()
    targets = {}
    exec_actions: list[np.ndarray] = []
    phases: list[str] = []
    with world(seed) as (env, obs):
        for tick in range(EPISODE_STEPS):
            raw_act, _, _, ph = compute_expert_action_handoff_v3(
                env, obs, tick, targets, pitch_ins=pitch_ins, bite_frac=bite_frac, dx_offset=dx_offset, mode="nominal"
            )
            exec_act = dequantize_tick_action(quantize_native_action(raw_act))
            obs, _, _, _ = grade.step(env, obs, exec_act)
            exec_actions.append(exec_act)
            phases.append(ph)

    # Identify target fork ticks: last receiver_pre_insert, last receiver_insert, first receiver_clamp
    fork_ticks: list[tuple[int, str]] = []
    for ph_name, pick in (("receiver_pre_insert", -1), ("receiver_insert", -1), ("receiver_clamp", 0)):
        idxs = [i for i, p_i in enumerate(phases) if p_i == ph_name and 10 <= (i + 1) <= 24]
        if idxs:
            fork_ticks.append((idxs[pick], ph_name))
    if not fork_ticks:
        return []

    # Candidate perturbations that realistically induce heelward / off-site / low-crossing physical handoffs!
    # Calibrated from live PyBullet sensitivity sweep: under-rotated pitch (52..60 deg) and tip-shifted bite_frac (~0.50..0.53)
    # reliably yield HO=1 with away_deg in [-25, -6] deg!
    pert_specs = [
        ("under_pitch_12", -12.0, 0.0, 0.0, 0.0, 0),
        ("under_pitch_18", -18.0, 0.0, 0.0, 0.0, 0),
        ("under_pitch_24", -24.0, 0.0, 0.0, 0.0, 0),
        ("under_pitch_14_early", -14.0, 0.0, 0.0, 0.0, -1),
        ("under_pitch_18_dx_neg", -18.0, -1.2, 0.0, 0.0, 0),
        ("under_pitch_18_dx_pos", -18.0, 1.2, 0.0, 0.0, 0),
        ("site_shift_tip_heel", -8.0, 0.0, -3.2, 0.0, 0),
        ("site_shift_tip_pure", 0.0, 0.0, -3.6, 0.0, 0),
        ("under_pitch_16_dy_pos", -16.0, 0.0, 1.8, 0.0, 0),
        ("site_shift_swage", 0.0, 0.0, 2.8, 0.0, 0),
        ("over_pitch_16", 16.0, 0.0, 0.0, 0.0, 0),
        ("early_clamp_under", -12.0, -1.0, 1.0, 0.0, -2),
    ]

    pairs: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed * 313 + 7)
    # Shuffle specs deterministically per seed for diverse coverage
    spec_order = [pert_specs[i] for i in rng.permutation(len(pert_specs))]

    for t0, ph_name in fork_ticks:
        step_num = t0 + 1
        prefix = exec_actions[:t0]
        chosen_chunk = exec_actions[t0 : t0 + CHUNK_HORIZON]
        if len(chosen_chunk) < CHUNK_HORIZON:
            hold_act = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            chosen_chunk = chosen_chunk + [hold_act] * (CHUNK_HORIZON - len(chosen_chunk))

        # Test perturbations in PyBullet until we find a physically verified heelward (preferred) or grip-foul handoff!
        found_bad = None
        found_foul_fallback = None

        for tag, dp_deg, dx_off, dy_off, dz_off, early_shift in spec_order:
            bad_pitch = float(np.clip(pitch_ins + dp_deg, 15.0, 95.0))
            bad_bite = float(np.clip(bite_frac + (dy_off * 0.025), 0.42, 0.78))
            bad_dx = float(dx_offset + dx_off)

            grade_b = GripGrade()
            targets_b: dict[str, Any] = {}
            bad_chunk: list[np.ndarray] = []

            with world(seed) as (env, obs):
                for act in prefix:
                    obs, _, _, _ = grade_b.step(env, obs, act)
                for k in range(CHUNK_HORIZON):
                    tick = t0 + k
                    if tick >= EPISODE_STEPS:
                        break
                    raw_b, _, _, ph_b = compute_expert_action_handoff_v3(
                        env,
                        obs,
                        tick,
                        targets_b,
                        pitch_ins=bad_pitch,
                        bite_frac=bad_bite,
                        dx_offset=bad_dx,
                        mode="dagger",
                    )
                    # Optional slight Z/Y nudge during pre-clamp ticks
                    if ph_b in ("receiver_pre_insert", "receiver_insert", "receiver_clamp"):
                        raw_b = raw_b.copy()
                        if abs(dz_off) > 0.01:
                            raw_b[7] = float(np.clip(raw_b[7] + dz_off / 10.0, -0.55, 0.55))
                        if early_shift < 0 and k >= max(0, 2 + early_shift) and ph_b == "receiver_insert":
                            raw_b[5:8] = 0.0
                            raw_b[8] = 0.0
                            raw_b[9] = -1.0
                    exec_b = dequantize_tick_action(quantize_native_action(raw_b))
                    obs, _, _, _ = grade_b.step(env, obs, exec_b)
                    bad_chunk.append(exec_b)
                # Finish episode with perturbed teacher / neutral release so we measure settled grip honestly
                for tick in range(t0 + len(bad_chunk), EPISODE_STEPS):
                    raw_f, _, _, _ = compute_expert_action_handoff_v3(
                        env,
                        obs,
                        tick,
                        targets_b,
                        pitch_ins=bad_pitch,
                        bite_frac=bad_bite,
                        dx_offset=bad_dx,
                        mode="dagger",
                    )
                    exec_f = dequantize_tick_action(quantize_native_action(raw_f))
                    obs, _, _, _ = grade_b.step(env, obs, exec_f)
                    if grade_b.interrupted:
                        break

            res_b = grade_b.result()
            surg_b = score_surgeon_episode(res_b)
            nr_b = res_b["needle_reward"]
            pre_b = nr_b.get("last_clear_pre_entry")
            end_b = nr_b.get("ending_grip")
            is_ho_b = bool(res_b["physical_handoff"])
            is_keep_b = bool(is_ho_b and not surg_b["regrasp_phases"] and not surg_b["structural_failures"])

            if not (is_ho_b and not is_keep_b and pre_b is not None):
                continue

            m_pre = pre_b["measurements"]
            away_pre = 90.0 - float(m_pre["bite_to_point_vs_jaw_deg"])
            arc_pre = float(m_pre["arc_fraction"])
            cross_pre = float(m_pre["crossing_deg"])
            away_end = (90.0 - float(end_b["measurements"]["bite_to_point_vs_jaw_deg"])) if end_b else away_pre

            # Check action difference is genuine
            max_d = max(float(np.max(np.abs(chosen_chunk[i] - bad_chunk[i]))) for i in range(len(bad_chunk)))
            if max_d < 0.04:
                continue

            bad_info = {
                "tag": tag,
                "bad_chunk": bad_chunk,
                "away_pre": round(away_pre, 2),
                "away_end": round(away_end, 2),
                "arc_pre": round(arc_pre, 4),
                "cross_pre": round(cross_pre, 2),
                "withheld": nr_b["withheld_reasons"],
            }

            if away_pre < -3.0 or away_end < -3.0:
                found_bad = ("synth_phys_heelward_" + ph_name, bad_info)
                break
            if found_foul_fallback is None and (arc_pre < 0.54 or arc_pre > 0.66 or cross_pre < 74.0 or away_pre > 31.0):
                found_foul_fallback = ("synth_phys_grip_foul_" + ph_name, bad_info)

        chosen_pair = found_bad or found_foul_fallback
        if chosen_pair is None:
            continue

        fork_kind, bad_info = chosen_pair
        # Render dual-view ROI observation ONCE at exact prefix state t0
        with world(seed) as (env, obs):
            for act in prefix:
                obs, _, _, _ = env.step(act)
            png_list, state = observe_dual_view(env, step_num, stereo_v2=False, stereo_v3=True)
            vision_gt = _handoff_v3_vision(env, state, pitch_ins=pitch_ins, bite_frac=bite_frac, dx_offset=dx_offset)
            obs_text = build_observation_text(state, stereo_v2=False, stereo_v3=True)
            sys_prompt = system_prompt_for_state(state, stereo=True, stereo_v3=True)

        chosen_text = encode_assistant_target(vision_gt, chosen_chunk)
        # Keep vision consistent (or slight pitch mismatch? Keep GT vision on chosen, same vision on rejected so SMPO isolates action/pitch preference!)
        rejected_text = encode_assistant_target(vision_gt, bad_info["bad_chunk"])
        if chosen_text == rejected_text:
            continue

        pairs.append({
            "seed": seed,
            "step": step_num,
            "fork_kind": fork_kind,
            "png": png_list[0],
            "side_png": png_list[1],
            "prompt": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": obs_text},
            ],
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "chosen_metrics": chosen_metrics,
            "rejected_metrics": {k: v for k, v in bad_info.items() if k != "bad_chunk"},
        })

    return pairs


def cmd_synth_anti_heelward(args) -> None:
    ensure_sim_light()
    from surgical_transfer.autonomous.teacher import reject_overlapping_seeds

    seeds = list(range(args.seed_start, args.seed_start + args.count))
    reject_overlapping_seeds(seeds, STAGED_PROJ)

    out_dir = Path(args.output)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True)
    images_dir = out_dir / "images"
    images_dir.mkdir()
    pairs_path = out_dir / "synth_anti_heelward_pairs.jsonl"

    workers = min(args.workers, os.cpu_count() or 4)
    print(
        f"[synth] Generating physics-verified anti-heelward SMPO pairs on {len(seeds)} seeds "
        f"({seeds[0]}..{seeds[-1]}) with {workers} CPU workers...",
        flush=True,
    )
    t0 = monotonic()
    total_pairs = 0
    kind_counts: Counter[str] = Counter()
    worker_args = [(str(STAGED_PROJ), str(ST_DIR), str(HALO_ROOT), s) for s in seeds]

    with (
        ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool,
        pairs_path.open("w", encoding="utf-8") as fout,
    ):
        for seed_idx, seed_pairs in enumerate(pool.map(_synth_anti_heelward_worker, worker_args), 1):
            for p_idx, rec in enumerate(seed_pairs):
                img_name = f"synth_{rec['seed']}_{rec['step']:02d}_{p_idx}.png"
                side_name = f"synth_{rec['seed']}_{rec['step']:02d}_{p_idx}_side.png"
                (images_dir / img_name).write_bytes(rec["png"])
                (images_dir / side_name).write_bytes(rec["side_png"])
                out_rec = {
                    "prompt": rec["prompt"],
                    "chosen": rec["chosen"],
                    "rejected": rec["rejected"],
                    "images": [f"images/{img_name}", f"images/{side_name}"],
                    "seed": int(rec["seed"]),
                    "step": int(rec["step"]),
                    "fork_kind": str(rec["fork_kind"]),
                    "chosen_metrics": rec["chosen_metrics"],
                    "rejected_metrics": rec["rejected_metrics"],
                }
                fout.write(json.dumps(out_rec, separators=(",", ":")) + "\n")
                total_pairs += 1
                kind_counts[rec["fork_kind"]] += 1
            if seed_idx % 20 == 0 or seed_idx == len(seeds):
                fout.flush()
                print(
                    f"  [synth] {seed_idx}/{len(seeds)} seeds done ({monotonic() - t0:.1f}s) | "
                    f"pairs={total_pairs} kinds={dict(kind_counts)}",
                    flush=True,
                )

    meta = {
        "seed_range": [seeds[0], seeds[-1]],
        "seeds_processed": len(seeds),
        "total_pairs": total_pairs,
        "kind_counts": dict(kind_counts),
        "elapsed_s": round(monotonic() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\n=== SYNTHETIC ANTI-HEELWARD GENERATION COMPLETE ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    pass  # Outputs stay in local scratch.


def _load_jsonl_pairs(jsonl_path: Path, base_dir: Path) -> list[dict[str, Any]]:
    rows = []
    if not jsonl_path.is_file():
        return rows
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        imgs = [Image.open(base_dir / rel).convert("RGB") for rel in rec["images"]]
        rows.append({
            "prompt": rec["prompt"],
            "chosen": rec["chosen"],
            "rejected": rec["rejected"],
            "images": imgs,
            "seed": int(rec["seed"]),
            "step": int(rec["step"]),
            "fork_kind": str(rec["fork_kind"]),
        })
    return rows


def cmd_build_s3_dataset(args) -> None:
    ensure_sim_light()
    from datasets import Dataset, DatasetDict, Features, Image as ImageFeature, Sequence, Value, concatenate_datasets
    from surgical_transfer.autonomous.teacher import reject_overlapping_seeds

    smpo_features = Features({
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "chosen": [{"role": Value("string"), "content": Value("string")}],
        "rejected": [{"role": Value("string"), "content": Value("string")}],
        "images": Sequence(ImageFeature()),
        "seed": Value("int64"),
        "step": Value("int64"),
        "fork_kind": Value("string"),
    })

    # 1. Load banked synthetic pairs (drop-prevention / missed-bite / donor-stop / torque-drift)
    banked_parquet = WORK / "shards/shard3/smpo_synth_part000.parquet"
    banked_full = Dataset.from_parquet(str(banked_parquet)).cast(smpo_features)
    print(f"[build-s3] Banked synth full: {len(banked_full)} {Counter(banked_full['fork_kind'])}", flush=True)
    # Exclude the unrealistic ±800 rotational foul since we now have physics-verified heelward pairs!
    banked_drop = banked_full.filter(lambda x: x["fork_kind"] != "handoff_v3_rotational_foul_wrong_pitch_insert")
    print(f"[build-s3] Banked drop/carry pool: {len(banked_drop)}", flush=True)

    # 2. Load Stage 1 on-policy pairs
    s1_dir = WORK / "mined/stage1_onpolicy_48"
    s1_rows = _load_jsonl_pairs(s1_dir / "mined_pairs.jsonl", s1_dir)
    s1_miss = [r for r in s1_rows if r["fork_kind"] != "onpolicy_rotational_foul_or_miss"]
    s1_foul = [r for r in s1_rows if r["fork_kind"] == "onpolicy_rotational_foul_or_miss"]
    print(f"[build-s3] Stage 1 mined: miss/drop={len(s1_miss)} foul={len(s1_foul)}", flush=True)

    # 3. Load Stage 2b on-policy mined pairs
    s2b_dir = Path(args.s2b_mined_dir)
    s2b_rows = _load_jsonl_pairs(s2b_dir / "mined_pairs.jsonl", s2b_dir)
    s2b_miss = [r for r in s2b_rows if r["fork_kind"] == "onpolicy_s2b_missed_bite_or_drop"]
    s2b_heel = [r for r in s2b_rows if r["fork_kind"] != "onpolicy_s2b_missed_bite_or_drop"]
    print(f"[build-s3] Stage 2b mined: miss/drop={len(s2b_miss)} heelward/foul={len(s2b_heel)}", flush=True)

    # 4. Load physics-verified synthetic anti-heelward pairs
    synth_dir = Path(args.synth_dir)
    synth_rows = _load_jsonl_pairs(synth_dir / "synth_anti_heelward_pairs.jsonl", synth_dir)
    print(f"[build-s3] Physics-verified synth anti-heelward: {len(synth_rows)} {Counter(r['fork_kind'] for r in synth_rows)}", flush=True)

    # Build seed-disjoint validation split BEFORE upweighting so ZERO val seeds leak into train!
    # Pick ~5% of seeds from EACH pool (banked_drop, s2b_mined, synth_anti_heelward) for a balanced validation set
    def _pick_val_seeds(seed_list: list[int], frac: float = 0.05, min_n: int = 3) -> set[int]:
        uniq = sorted(set(seed_list))
        if len(uniq) <= min_n:
            return set()
        k = max(min_n, int(round(len(uniq) * frac)))
        return set(uniq[-k:])

    val_seeds = (
        _pick_val_seeds(list(banked_drop["seed"]), 0.05, 5)
        | _pick_val_seeds([r["seed"] for r in s2b_rows], 0.08, 3)
        | _pick_val_seeds([r["seed"] for r in synth_rows], 0.05, 5)
    )

    banked_train = banked_drop.filter(lambda x: x["seed"] not in val_seeds)
    banked_val = banked_drop.filter(lambda x: x["seed"] in val_seeds)

    def _split_list(rows_list):
        tr = [r for r in rows_list if r["seed"] not in val_seeds]
        va = [r for r in rows_list if r["seed"] in val_seeds]
        return tr, va

    s1_miss_tr, s1_miss_va = _split_list(s1_miss)
    s1_foul_tr, s1_foul_va = _split_list(s1_foul)
    s2b_miss_tr, s2b_miss_va = _split_list(s2b_miss)
    s2b_heel_tr, s2b_heel_va = _split_list(s2b_heel)
    synth_tr, synth_va = _split_list(synth_rows)

    # Compute exact 50/50 balance between drop-prevention and anti-heelward/outward-grip in TRAIN!
    # Upweight on-policy Stage 2b heelward -> Keep pairs 3x (or args.heelward_upweight)
    heel_up = args.heelward_upweight
    anti_heel_rows_tr = (s2b_heel_tr * heel_up) + (s1_foul_tr * 2) + synth_tr
    n_anti = len(anti_heel_rows_tr)

    # Drop-prevention pool: keep all on-policy s2b_miss (2x) + s1_miss (1x) + subsample banked_train to match ~n_anti!
    onpolicy_drop_tr = (s2b_miss_tr * 2) + s1_miss_tr
    target_banked = max(120, n_anti - len(onpolicy_drop_tr))
    if len(banked_train) > target_banked:
        banked_train_sel = banked_train.shuffle(seed=421).select(range(target_banked))
    else:
        banked_train_sel = banked_train

    train_parts = [banked_train_sel]
    if onpolicy_drop_tr:
        train_parts.append(Dataset.from_list(onpolicy_drop_tr, features=smpo_features))
    if anti_heel_rows_tr:
        train_parts.append(Dataset.from_list(anti_heel_rows_tr, features=smpo_features))
    train_ds = concatenate_datasets(train_parts).shuffle(seed=423)

    val_parts = [banked_val]
    val_extra = s1_miss_va + s1_foul_va + s2b_miss_va + s2b_heel_va + synth_va
    if val_extra:
        val_parts.append(Dataset.from_list(val_extra, features=smpo_features))
    val_ds = concatenate_datasets(val_parts)

    # Integrity checks: 0 protected seed overlap, 0 train/val seed overlap, 0 clock leaks!
    all_seeds = set(train_ds["seed"]) | set(val_ds["seed"])
    reject_overlapping_seeds(all_seeds, STAGED_PROJ)
    assert len(set(train_ds["seed"]) & set(val_ds["seed"])) == 0, "Train/val seed leak!"

    clock_leaks = 0
    for ds in (train_ds, val_ds):
        for pr in ds["prompt"]:
            txt = pr[1]["content"]
            if '"step":' in txt or '"remaining_steps":' in txt:
                clock_leaks += 1
    assert clock_leaks == 0, f"Found {clock_leaks} clock leaks!"

    out_dir = Path(args.output)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    DatasetDict({"train": train_ds, "validation": val_ds}).save_to_disk(str(out_dir))

    tr_kinds = Counter(train_ds["fork_kind"])
    va_kinds = Counter(val_ds["fork_kind"])
    anti_total = sum(v for k, v in tr_kinds.items() if ("heelward" in k or "grip_foul" in k or "rotational_foul" in k))
    drop_total = len(train_ds) - anti_total
    meta = {
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "train_drop_prevention_pairs": drop_total,
        "train_anti_heelward_pairs": anti_total,
        "anti_heelward_fraction": round(anti_total / max(1, len(train_ds)), 4),
        "heelward_upweight": heel_up,
        "train_unique_seeds": len(set(train_ds["seed"])),
        "val_unique_seeds": len(set(val_ds["seed"])),
        "train_fork_kinds": dict(tr_kinds),
        "val_fork_kinds": dict(va_kinds),
        "clock_leaks": clock_leaks,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\n=== STAGE 3 BALANCED SMPO DATASET BUILT ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    pass  # Outputs stay in local scratch.


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    mn = sub.add_parser("mine_s3")
    mn.add_argument("--merged-dir", required=True)
    mn.add_argument("--output", required=True)
    mn.add_argument("--seed-start", type=int, default=9150030)
    mn.add_argument("--count", type=int, default=64)
    mn.add_argument("--append", action="store_true")

    sy = sub.add_parser("synth_anti_heelward")
    sy.add_argument("--output", required=True)
    sy.add_argument("--seed-start", type=int, default=9180201)
    sy.add_argument("--count", type=int, default=130)
    sy.add_argument("--workers", type=int, default=8)

    bd = sub.add_parser("build_s3_dataset")
    bd.add_argument("--s2b-mined-dir", required=True)
    bd.add_argument("--synth-dir", required=True)
    bd.add_argument("--output", required=True)
    bd.add_argument("--heelward-upweight", type=int, default=3)

    args = p.parse_args()
    if args.cmd == "mine_s3":
        cmd_mine_s3(args)
    elif args.cmd == "synth_anti_heelward":
        cmd_synth_anti_heelward(args)
    elif args.cmd == "build_s3_dataset":
        cmd_build_s3_dataset(args)


if __name__ == "__main__":
    main()

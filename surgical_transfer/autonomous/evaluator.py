"""Closed-loop receding-horizon evaluator and on-policy SMPO rollout miner for autonomous needle transfer."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic
from typing import Any
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SURGICAL_DIR = HERE.parent
if str(SURGICAL_DIR) not in sys.path:
    sys.path.insert(0, str(SURGICAL_DIR))

from autonomous.codec import (
    ActionFormatError,
    CHUNK_HORIZON,
    EPISODE_STEPS,
    STEREO_HANDOFF_V3_SYSTEM_PROMPT,
    STEREO_HANDOFF_V3_TASK_ID,
    STEREO_SYSTEM_PROMPT,
    STEREO_V2_SYSTEM_PROMPT,
    STEREO_V2_TASK_ID,
    SYSTEM_PROMPT,
    build_observation_text,
    encode_assistant_target,
    parse_action_chunk,
    quantize_native_action,
    dequantize_tick_action,
    system_prompt_for_state,
)
from autonomous.stereo_sensors import observe_dual_view
from autonomous.surgeon_rubric import score_surgeon_episode
from autonomous.teacher import (
    CANDIDATE_INSERTION_PITCHES,
    OPEN_DEV_LAYOUTS,
    OPEN_VAL_32_LAYOUTS,
    V12_TEACHER_CANDIDATES,
    _handoff_v3_vision,
    _needle_keypoints,
    compute_expert_action,
    compute_expert_action_handoff_v3,
    compute_expert_action_state_poke,
    compute_expert_action_v2,
    is_high_margin_keep_outcome,
    is_strict_gold_outcome,
    reject_overlapping_seeds,
)
import judge as base_judge

CHAT_TEMPLATE_PATH = HERE / "gemma4-vlm-nothink.jinja"
MAX_NEW_TOKENS = 320


def build_vlm_inputs(
    processor,
    png_input: bytes | list[bytes],
    obs_text: str,
    *,
    stereo: bool = False,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
):
    """Build exact VLM model inputs matching the Gemma 4 non-thinking training template."""
    png_list = png_input if isinstance(png_input, (list, tuple)) else [png_input]
    is_v3 = stereo_v3 or (STEREO_HANDOFF_V3_TASK_ID in obs_text)
    is_v2 = (not is_v3) and (stereo_v2 or (STEREO_V2_TASK_ID in obs_text))
    is_stereo = stereo or is_v2 or is_v3 or len(png_list) > 1
    rgbs = []
    for raw in png_list:
        with Image.open(BytesIO(raw)) as img:
            rgbs.append(img.convert("RGB"))
    user_parts: list[dict[str, Any]] = [{"type": "image"} for _ in rgbs]
    user_parts.append({"type": "text", "text": obs_text})
    if is_v3:
        sys_prompt = STEREO_HANDOFF_V3_SYSTEM_PROMPT
    elif is_v2:
        sys_prompt = STEREO_V2_SYSTEM_PROMPT
    elif is_stereo:
        sys_prompt = STEREO_SYSTEM_PROMPT
    else:
        sys_prompt = SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_parts},
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = processor(text=[prompt], images=[rgbs], add_special_tokens=False, return_tensors="pt")
    ids = batch["input_ids"]
    if ids.shape[1] + MAX_NEW_TOKENS > 4096 or "pixel_values" not in batch or not (ids == processor.image_token_id).any():
        raise ValueError("Encoded VLM observation lacks image tokens or exceeds 4096-token context budget")
    return batch


@contextmanager
def loaded_vlm_actor(checkpoint_path: Path, *, device_index: int | None = None):
    """Load a merged Gemma 4 checkpoint (or adapter + base) in BF16 SDPA with aligned chat template."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    template_str = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    adapter_cfg_path = checkpoint_path / "adapter_config.json"
    chain_cfg_path = checkpoint_path / "adapter_chain.json"
    dev_map = {"": device_index} if device_index is not None else {"": 0}
    if adapter_cfg_path.is_file():
        from peft import PeftModel

        if chain_cfg_path.is_file():
            chain_cfg = json.loads(chain_cfg_path.read_text(encoding="utf-8"))
            base_ref = chain_cfg["base_model"]
            parent_adapters = [Path(p) for p in chain_cfg.get("parent_adapters", [])]
        else:
            adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
            base_ref = adapter_cfg["base_model_name_or_path"]
            parent_adapters = []
        base_dir = base_judge.resolve_model(base_ref)
        processor = AutoProcessor.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(
            base_dir,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map=dev_map,
            attn_implementation="sdpa",
        )
        for parent_dir in parent_adapters:
            model = PeftModel.from_pretrained(model, parent_dir, is_trainable=False).merge_and_unload()
        model = PeftModel.from_pretrained(model, checkpoint_path, is_trainable=False).merge_and_unload()
    else:
        processor = AutoProcessor.from_pretrained(checkpoint_path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map=dev_map,
            attn_implementation="sdpa",
        )

    processor.chat_template = template_str
    processor.tokenizer.chat_template = template_str
    model.eval()

    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    stop_ids.discard(None)
    stop_ids.add(processor.tokenizer.convert_tokens_to_ids("<turn|>"))

    def query_chunk(png_bytes: bytes | list[bytes], obs_text: str) -> dict[str, Any]:
        batch = build_vlm_inputs(processor, png_bytes, obs_text).to(model.device)
        prompt_width = batch["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=sorted(stop_ids),
                return_dict_in_generate=False,
            )
        gen_tokens = out_ids[0, prompt_width:].tolist()
        complete = bool(gen_tokens) and gen_tokens[-1] in stop_ids
        body_tokens = gen_tokens[:-1] if complete else gen_tokens
        text = processor.tokenizer.decode(body_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {"complete": complete, "text": text, "token_count": len(gen_tokens)}

    try:
        yield query_chunk
    finally:
        del model
        torch.cuda.empty_cache()


def _active_replan_horizon(
    tick: int,
    *,
    replan_every: int,
    late_replan_every: int | None = None,
    late_replan_start: int = 20,
    window_replan_every: int | None = None,
    window_replan_start: int = 11,
    window_replan_end: int = 24,
) -> int:
    """Compute how many steps to execute from a chunk queried at 1-indexed `tick` under windowed or late replanning."""
    remaining = EPISODE_STEPS - tick + 1
    if window_replan_every is not None:
        if window_replan_start <= tick <= window_replan_end:
            return min(window_replan_every, window_replan_end - tick + 1, remaining)
        if tick < window_replan_start:
            return min(replan_every, window_replan_start - tick, remaining)
        return min(replan_every, remaining)
    if late_replan_every is not None:
        if tick >= late_replan_start:
            return min(late_replan_every, remaining)
        return min(replan_every, late_replan_start - tick, remaining)
    return min(replan_every, remaining)


def run_autonomous_episode(
    seed: int,
    query_fn,
    *,
    replan_every: int = 5,
    late_replan_every: int | None = None,
    late_replan_start: int = 20,
    window_replan_every: int | None = None,
    window_replan_start: int = 11,
    window_replan_end: int = 24,
    attempt_dir: Path | None = None,
    stereo: bool = False,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
    model_label: str | None = None,
    case_index: int | None = None,
) -> dict[str, Any]:
    """Execute one 50-step closed-loop surgical needle episode with receding-horizon VLM replanning."""
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import actor, world
    from scene import layout_hash

    if stereo_v2 or stereo_v3:
        stereo = True
    if not 1 <= replan_every <= CHUNK_HORIZON:
        raise ValueError(f"replan_every must be in 1..{CHUNK_HORIZON}")
    if late_replan_every is not None and not 1 <= late_replan_every <= CHUNK_HORIZON:
        raise ValueError(f"late_replan_every must be in 1..{CHUNK_HORIZON}")
    if window_replan_every is not None and not 1 <= window_replan_every <= CHUNK_HORIZON:
        raise ValueError(f"window_replan_every must be in 1..{CHUNK_HORIZON}")
    if attempt_dir is not None:
        attempt_dir.mkdir(parents=True, exist_ok=False)

    grade = GripGrade()
    step_records: list[dict[str, Any]] = []
    query_records: list[dict[str, Any]] = []
    pending_actions: list[np.ndarray] = []
    fenced_count = 0

    with world(seed) as (env, obs):
        initial_sha = layout_hash(obs)
        for tick in range(1, EPISODE_STEPS + 1):
            if not pending_actions:
                if stereo:
                    png_input, state = observe_dual_view(env, tick, stereo_v2=stereo_v2, stereo_v3=stereo_v3)
                else:
                    png_input, state = actor.observe(env, tick)
                obs_text = build_observation_text(state, stereo_v2=stereo_v2, stereo_v3=stereo_v3)
                reply = query_fn(png_input, obs_text)
                if not reply["complete"]:
                    failure = {
                        "failure_kind": "model_action",
                        "panel": "submission",
                        "seed": seed,
                        "case": case_index,
                        "model": model_label,
                        "initial_layout_sha256": initial_sha,
                        "status": "model_action",
                        "failed_turn": tick,
                        "reason": "Response hit max_new_tokens without turn terminator",
                        "raw_preview": reply["text"][:240],
                        "physical_handoff": False,
                        "tip_to_dot_without_regrasp": False,
                        "surgeon_predicted_keep": False,
                        "joint_usable_grip_and_poke": False,
                        "v2_reward": 0.0,
                        "v3_reward": 0.0,
                    }
                    if attempt_dir is not None:
                        (attempt_dir / "attempt-failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                    return failure
                try:
                    chunk, meta = parse_action_chunk(reply["text"])
                except ActionFormatError as exc:
                    failure = {
                        "failure_kind": "model_action",
                        "panel": "submission",
                        "seed": seed,
                        "case": case_index,
                        "model": model_label,
                        "initial_layout_sha256": initial_sha,
                        "status": "model_action",
                        "failed_turn": tick,
                        "reason": str(exc),
                        "raw_preview": reply["text"][:240],
                        "physical_handoff": False,
                        "tip_to_dot_without_regrasp": False,
                        "surgeon_predicted_keep": False,
                        "joint_usable_grip_and_poke": False,
                        "v2_reward": 0.0,
                        "v3_reward": 0.0,
                    }
                    if attempt_dir is not None:
                        (attempt_dir / "attempt-failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                    return failure

                fenced_count += int(meta["fenced_json"])
                target_horizon = _active_replan_horizon(
                    tick,
                    replan_every=replan_every,
                    late_replan_every=late_replan_every,
                    late_replan_start=late_replan_start,
                    window_replan_every=window_replan_every,
                    window_replan_start=window_replan_start,
                    window_replan_end=window_replan_end,
                )
                horizon = min(target_horizon, len(chunk))
                pending_actions = chunk[:horizon]
                query_records.append({
                    "step": tick,
                    "token_count": reply["token_count"],
                    "chunk_returned": len(chunk),
                    "steps_scheduled": horizon,
                    "fenced_json": meta["fenced_json"],
                    "vision_pred": meta["vision"],
                    "raw_text": reply["text"],
                })

            action = pending_actions.pop(0)
            obs, _, _, info = grade.step(env, obs, action)
            step_records.append({
                "step": tick,
                "action": action.tolist(),
                "observation_sha256": layout_hash(obs),
                "stock_goal": bool(info["is_success"]),
            })

    res = grade.result()
    surgeon = score_surgeon_episode(res)
    surgeon_keep = bool(res["physical_handoff"] and not surgeon["regrasp_phases"] and not surgeon["structural_failures"])
    joint_win = bool(surgeon_keep and res["tip_to_dot_without_regrasp"])

    outcome = {
        "seed": seed,
        "case": case_index,
        "model": model_label,
        "initial_layout_sha256": initial_sha,
        "status": "completed",
        "vlm_queries": len(query_records),
        "fenced_json_queries": fenced_count,
        "physical_handoff": bool(res["physical_handoff"]),
        "tip_to_dot_without_regrasp": bool(res["tip_to_dot_without_regrasp"]),
        "surgeon_predicted_keep": surgeon_keep,
        "joint_usable_grip_and_poke": joint_win,
        "v2_reward": round(float(res["needle_reward"]["total"]), 4),
        "v3_reward": round(float(surgeon["total"]), 4),
        "point_first": res["point_first"],
        "grip_withheld_reasons": res["needle_reward"]["withheld_reasons"],
        "surgeon_regrasp_phases": surgeon["regrasp_phases"],
    }
    if attempt_dir is not None:
        actions_path = attempt_dir / "actions.json"
        queries_path = attempt_dir / "queries.json"
        actions_path.write_text(json.dumps(step_records, indent=2) + "\n")
        queries_path.write_text(json.dumps(query_records, indent=2) + "\n")
        outcome["actions_sha256"] = sha256(actions_path.read_bytes()).hexdigest()
        outcome["queries_sha256"] = sha256(queries_path.read_bytes()).hexdigest()
        (attempt_dir / "grades.json").write_text(json.dumps(outcome, indent=2) + "\n")
    return outcome


def summarize_outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate episode metrics over a schedule."""
    n = len(rows)
    return {
        "attempts": n,
        "malformed": sum(r["status"] == "model_action" for r in rows),
        "physical_handoff": round(sum(bool(r["physical_handoff"]) for r in rows) / n, 6),
        "tip_to_dot_without_regrasp": round(sum(bool(r["tip_to_dot_without_regrasp"]) for r in rows) / n, 6),
        "surgeon_predicted_keep": round(sum(bool(r["surgeon_predicted_keep"]) for r in rows) / n, 6),
        "joint_usable_grip_and_poke": round(sum(bool(r["joint_usable_grip_and_poke"]) for r in rows) / n, 6),
        "mean_v3_reward": round(sum(float(r["v3_reward"]) for r in rows) / n, 4),
    }


def _dp_worker_score(args: tuple[Any, ...]) -> list[tuple[int, dict[str, Any]]]:
    """Run one independent B=1 BF16 model replica on `cuda:{device_index}` over its assigned layout slice."""
    (
        device_index,
        model_path_str,
        surrol_source_str,
        case_slice,
        replan_every,
        late_replan_every,
        late_replan_start,
        window_replan_every,
        window_replan_start,
        window_replan_end,
        stereo,
        stereo_v2,
        stereo_v3,
    ) = args
    surrol_path = Path(surrol_source_str) if surrol_source_str else None
    model_path = Path(model_path_str)
    results_out: list[tuple[int, dict[str, Any]]] = []
    with base_judge.simulator(surrol_path):
        with loaded_vlm_actor(model_path, device_index=device_index) as query_fn:
            for order_idx, group_seed, case_idx, layout, case_dir_str in case_slice:
                res = run_autonomous_episode(
                    layout,
                    query_fn,
                    replan_every=replan_every,
                    late_replan_every=late_replan_every,
                    late_replan_start=late_replan_start,
                    window_replan_every=window_replan_every,
                    window_replan_start=window_replan_start,
                    window_replan_end=window_replan_end,
                    attempt_dir=Path(case_dir_str),
                    stereo=stereo,
                    stereo_v2=stereo_v2,
                    stereo_v3=stereo_v3,
                    model_label=model_path_str,
                    case_index=case_idx,
                )
                res["group_seed"] = group_seed
                results_out.append((order_idx, res))
    return results_out


def score_schedule(
    checkpoint_ref: str,
    schedule: dict[int, tuple[int, ...]],
    output_dir: Path,
    *,
    replan_every: int = 5,
    late_replan_every: int | None = None,
    late_replan_start: int = 20,
    window_replan_every: int | None = None,
    window_replan_start: int = 11,
    window_replan_end: int = 24,
    stereo: bool = False,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
    identity: dict[str, Any] | None = None,
    surrol_source: Path | None = None,
) -> dict[str, Any]:
    """Score one checkpoint across all layout groups in `schedule` (data-parallel across GPUs when >=2 GPUs)."""
    import multiprocessing as mp
    import torch
    from competition_prep.training.study import checkpoint_identity

    if stereo_v2 or stereo_v3:
        stereo = True
    model_path = Path(identity["path"]) if identity is not None else base_judge.resolve_model(checkpoint_ref)
    if identity is None:
        identity = checkpoint_identity(model_path) if not (model_path / "adapter_config.json").is_file() else {
            "path": str(model_path),
            "files": {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(model_path.iterdir()) if f.is_file()},
        }
    output_dir.mkdir(parents=True, exist_ok=False)
    flat_cases: list[tuple[int, int, int, int, str]] = []
    order_idx = 0
    for group_seed, layouts in schedule.items():
        for idx, layout in enumerate(layouts, 1):
            flat_cases.append((order_idx, group_seed, idx, layout, str(output_dir / f"{group_seed}-{idx}")))
            order_idx += 1

    started = monotonic()
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if ngpu >= 2 and len(flat_cases) >= 2:
        n_workers = min(ngpu, len(flat_cases))
        slices: list[list[tuple[int, int, int, int, str]]] = [[] for _ in range(n_workers)]
        for i, item in enumerate(flat_cases):
            slices[i % n_workers].append(item)
        ctx = mp.get_context("spawn")
        worker_args = [
            (
                gpu_i,
                str(model_path),
                str(surrol_source) if surrol_source is not None else "",
                slices[gpu_i],
                replan_every,
                late_replan_every,
                late_replan_start,
                window_replan_every,
                window_replan_start,
                window_replan_end,
                stereo,
                stereo_v2,
                stereo_v3,
            )
            for gpu_i in range(n_workers)
        ]
        with ctx.Pool(processes=n_workers) as pool:
            gathered = pool.map(_dp_worker_score, worker_args)
        ordered = sorted((pair for chunk in gathered for pair in chunk), key=lambda x: x[0])
        attempts = [res for _, res in ordered]
    else:
        attempts = []
        with loaded_vlm_actor(model_path, device_index=0) as query_fn:
            for _, group_seed, idx, layout, case_dir_str in flat_cases:
                res = run_autonomous_episode(
                    layout,
                    query_fn,
                    replan_every=replan_every,
                    late_replan_every=late_replan_every,
                    late_replan_start=late_replan_start,
                    window_replan_every=window_replan_every,
                    window_replan_start=window_replan_start,
                    window_replan_end=window_replan_end,
                    attempt_dir=Path(case_dir_str),
                    stereo=stereo,
                    stereo_v2=stereo_v2,
                    stereo_v3=stereo_v3,
                    model_label=str(model_path),
                    case_index=idx,
                )
                res["group_seed"] = group_seed
                attempts.append(res)

    elapsed_s = round(monotonic() - started, 2)
    report = {
        "checkpoint": identity,
        "replan_every": replan_every,
        "late_replan_every": late_replan_every,
        "late_replan_start": late_replan_start if late_replan_every is not None else None,
        "window_replan_every": window_replan_every,
        "window_replan_start": window_replan_start if window_replan_every is not None else None,
        "window_replan_end": window_replan_end if window_replan_every is not None else None,
        "stereo": stereo,
        "stereo_v2": stereo_v2,
        "stereo_v3": stereo_v3,
        "elapsed_seconds": elapsed_s,
        "schedule": {str(k): list(v) for k, v in schedule.items()},
        "attempts": attempts,
        "results": summarize_outcomes(attempts),
    }
    (output_dir / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare_paired_reports(
    base_report: dict[str, Any],
    trained_report: dict[str, Any],
    *,
    primary_metric: str | None = None,
    secondary_metric: str | None = None,
) -> dict[str, Any]:
    """Verify paired reset parity and compute per-seed-group wins/losses/ties across all metrics."""
    base_rows = base_report["attempts"]
    tr_rows = trained_report["attempts"]
    if len(base_rows) != len(tr_rows):
        raise ValueError("Paired schedules have different attempt counts")
    for b, t in zip(base_rows, tr_rows, strict=True):
        if b["seed"] != t["seed"] or b["initial_layout_sha256"] != t["initial_layout_sha256"]:
            raise ValueError(f"Paired reset mismatch on seed {b['seed']} vs {t['seed']}")

    primary = (
        primary_metric
        or base_report.get("protocol", {}).get("primary")
        or trained_report.get("protocol", {}).get("primary")
        or "physical_handoff"
    )
    secondary = (
        secondary_metric
        or base_report.get("protocol", {}).get("secondary")
        or trained_report.get("protocol", {}).get("secondary")
        or "tip_to_dot_without_regrasp"
    )

    groups = sorted({r["group_seed"] for r in base_rows})
    points = []
    for g in groups:
        b_g = [r for r in base_rows if r["group_seed"] == g]
        t_g = [r for r in tr_rows if r["group_seed"] == g]
        primary_diff = Counter(int(bool(y[primary])) - int(bool(x[primary])) for x, y in zip(b_g, t_g, strict=True))
        keep_diff = Counter(
            int(bool(y["surgeon_predicted_keep"])) - int(bool(x["surgeon_predicted_keep"]))
            for x, y in zip(b_g, t_g, strict=True)
        )
        handoff_diff = Counter(int(y["physical_handoff"]) - int(x["physical_handoff"]) for x, y in zip(b_g, t_g, strict=True))
        poke_diff = Counter(
            int(y["tip_to_dot_without_regrasp"]) - int(x["tip_to_dot_without_regrasp"])
            for x, y in zip(b_g, t_g, strict=True)
        )
        points.append({
            "seed": g,
            "baseline": summarize_outcomes(b_g),
            "trained": summarize_outcomes(t_g),
            "primary_wins": primary_diff[1],
            "primary_losses": primary_diff[-1],
            "primary_ties": primary_diff[0],
            "keep_wins": keep_diff[1],
            "keep_losses": keep_diff[-1],
            "keep_ties": keep_diff[0],
            "handoff_wins": handoff_diff[1],
            "handoff_losses": handoff_diff[-1],
            "handoff_ties": handoff_diff[0],
            "poke_wins": poke_diff[1],
            "poke_losses": poke_diff[-1],
            "poke_ties": poke_diff[0],
        })

    return {
        "metric": primary,
        "secondary_metric": secondary,
        "unit": "fraction of scheduled starts",
        "repeats": len(points),
        "baseline": base_report["results"],
        "trained": trained_report["results"],
        "points": points,
    }


def _verified_expert_recovery_chunk(
    seed: int,
    prefix_actions: list[np.ndarray],
    start_step: int,
    *,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
    state_poke: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any] | None] | None:
    """Replay `prefix_actions` to reach Gemma's exact on-policy state at `start_step`, then verify a full expert recovery."""
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world

    if stereo_v3:
        candidates = V12_TEACHER_CANDIDATES[:1] if start_step >= 28 else V12_TEACHER_CANDIDATES[:12]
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
                res = grade.result()
                surgeon = score_surgeon_episode(res)
                passed, _ = is_high_margin_keep_outcome(res, surgeon)
            if passed and recovery_actions and vision_at_fork is not None:
                return recovery_actions, vision_at_fork
        return None

    pitches = CANDIDATE_INSERTION_PITCHES[:1] if start_step >= 26 else CANDIDATE_INSERTION_PITCHES[:2]
    for pitch_ins in pitches:
        grade = GripGrade()
        targets = {}
        recovery_actions = []
        with world(seed) as (env, obs):
            for act in prefix_actions:
                obs, _, _, _ = grade.step(env, obs, act)
            for tick in range(start_step - 1, EPISODE_STEPS):
                if stereo_v2:
                    raw_act, _, _ = compute_expert_action_v2(
                        env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal"
                    )
                elif state_poke:
                    raw_act, _, _, _ = compute_expert_action_state_poke(
                        env, obs, tick, targets, pitch_ins=pitch_ins, mode="dagger"
                    )
                else:
                    # Use live needle pose tracking ("dagger" refreshes targets["receiver"] from live site_mm)
                    raw_act, _ = compute_expert_action(
                        env, obs, tick, targets, pitch_ins=pitch_ins, mode="dagger"
                    )
                exec_act = dequantize_tick_action(quantize_native_action(raw_act))
                obs, _, _, _ = grade.step(env, obs, exec_act)
                if len(recovery_actions) < CHUNK_HORIZON:
                    recovery_actions.append(exec_act)
            res = grade.result()
            surgeon = score_surgeon_episode(res)
            passed, _ = is_strict_gold_outcome(res, surgeon)
            if passed and stereo_v2 and len(recovery_actions) < CHUNK_HORIZON:
                extra_tick = EPISODE_STEPS
                while len(recovery_actions) < CHUNK_HORIZON:
                    raw_act, _, _ = compute_expert_action_v2(
                        env, obs, extra_tick, targets, pitch_ins=pitch_ins, mode="nominal"
                    )
                    exec_act = dequantize_tick_action(quantize_native_action(raw_act))
                    obs, _, _, _ = env.step(exec_act)
                    recovery_actions.append(exec_act)
                    extra_tick += 1
        if passed and recovery_actions:
            return recovery_actions, None
    return None


def mine_onpolicy_smpo_pairs(
    checkpoint_ref: str,
    seeds: list[int],
    project_root: Path,
    output_dir: Path,
    *,
    replan_every: int = 5,
    window_replan_every: int | None = None,
    window_replan_start: int = 11,
    window_replan_end: int = 24,
    stereo: bool = False,
    stereo_v2: bool = False,
    stereo_v3: bool = False,
    state_poke: bool = False,
) -> dict[str, Any]:
    """Roll out checkpoint on training-only seeds and collect physically verified 5-step DAgger SFT + SMPO pairs."""
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import actor, world

    if stereo_v2 or stereo_v3:
        stereo = True
    reject_overlapping_seeds(seeds, project_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    images_dir = output_dir / "images"
    images_dir.mkdir()
    pairs_path = output_dir / "mined_pairs.jsonl"
    dagger_sft_path = output_dir / "dagger_sft.jsonl"

    model_path = base_judge.resolve_model(checkpoint_ref)
    mined_pairs = 0
    dagger_rows = 0
    keep_anchors = 0
    episode_summaries = []

    with (
        loaded_vlm_actor(model_path) as query_fn,
        pairs_path.open("w", encoding="utf-8") as out_pairs,
        dagger_sft_path.open("w", encoding="utf-8") as out_sft,
    ):
        for seed in seeds:
            grade = GripGrade()
            trace = []
            executed: list[np.ndarray] = []
            pending: list[np.ndarray] = []
            with world(seed) as (env, obs):
                for tick in range(1, EPISODE_STEPS + 1):
                    if not pending:
                        if stereo:
                            png_input, state = observe_dual_view(env, tick, stereo_v2=stereo_v2, stereo_v3=stereo_v3)
                        else:
                            png_input, state = actor.observe(env, tick)
                        obs_text = build_observation_text(state, stereo_v2=stereo_v2, stereo_v3=stereo_v3)
                        vision_gt = None if stereo_v3 else _needle_keypoints(env, state, include_tangent=stereo_v2)

                        reply = query_fn(png_input, obs_text)
                        valid = False
                        if reply["complete"]:
                            try:
                                chunk, _ = parse_action_chunk(reply["text"])
                                valid = True
                            except ActionFormatError:
                                chunk = [np.zeros(10)]
                        else:
                            chunk = [np.zeros(10)]

                        target_h = _active_replan_horizon(
                            tick,
                            replan_every=replan_every,
                            window_replan_every=window_replan_every,
                            window_replan_start=window_replan_start,
                            window_replan_end=window_replan_end,
                        )
                        horizon = min(target_h, len(chunk))
                        pending = list(chunk[:horizon])
                        trace.append({
                            "step": tick,
                            "prefix_len": len(executed),
                            "png": png_input[0] if stereo else png_input,
                            "side_png": png_input[1] if stereo else None,
                            "state": state,
                            "obs_text": obs_text,
                            "vision_gt": vision_gt,
                            "model_text": reply["text"],
                            "valid": valid,
                            "model_chunk": [a.copy() for a in chunk[: min(CHUNK_HORIZON, EPISODE_STEPS - tick + 1)]],
                        })
                    act = pending.pop(0)
                    executed.append(act.copy())
                    obs, _, _, _ = grade.step(env, obs, act)

            res = grade.result()
            surgeon = score_surgeon_episode(res)
            if stereo_v3:
                passed, hm = is_high_margin_keep_outcome(res, surgeon)
            else:
                passed, _ = is_strict_gold_outcome(res, surgeon)
                hm = {}
            is_keep = bool(res["physical_handoff"] and not surgeon["regrasp_phases"] and not surgeon["structural_failures"])
            episode_summaries.append({
                "seed": seed,
                "handoff": bool(res["physical_handoff"]),
                "keep": is_keep,
                "poke": bool(res["tip_to_dot_without_regrasp"]),
                "strict_gold": passed,
                "v3_reward": round(float(surgeon["total"]), 4),
                "high_margin": hm,
            })
            if passed:
                # For stereo-handoff-v3, also save 2 clean on-policy Keep anchor rows (preserving calibration!)
                if stereo_v3:
                    for q in trace:
                        if q["valid"] and q["step"] in (13, 15, 17, 19):
                            img_name = f"anchor_{seed}_{q['step']:02d}.png"
                            (images_dir / img_name).write_bytes(q["png"])
                            img_rels = [f"images/{img_name}"]
                            if q.get("side_png") is not None:
                                side_name = f"anchor_{seed}_{q['step']:02d}_side.png"
                                (images_dir / side_name).write_bytes(q["side_png"])
                                img_rels.append(f"images/{side_name}")
                            sys_prompt = system_prompt_for_state(q["state"], stereo=stereo, stereo_v3=True)
                            sft_record = {
                                "prompt": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": q["obs_text"]},
                                    {"role": "assistant", "content": q["model_text"].strip()},
                                ],
                                "images": img_rels,
                                "seed": seed,
                                "mode": "onpolicy_keep_anchor",
                                "step": q["step"],
                            }
                            out_sft.write(json.dumps(sft_record, separators=(",", ":")) + "\n")
                            keep_anchors += 1
                    out_sft.flush()
                print(
                    f"[mine] seed={seed} GOLD keep={is_keep} handoff={res['physical_handoff']} "
                    f"dagger_rows={dagger_rows} anchors={keep_anchors} pairs={mined_pairs}",
                    flush=True,
                )
                continue

            # For every recoverable on-policy state on a failed/foul episode, verify a full high-margin recovery!
            for q in trace:
                if stereo_v3 and q["step"] < 10:
                    continue
                if (not stereo_v3) and q["step"] < 16 and bool(res["physical_handoff"]):
                    continue
                rec = _verified_expert_recovery_chunk(
                    seed,
                    executed[: q["prefix_len"]],
                    q["step"],
                    stereo_v2=stereo_v2,
                    stereo_v3=stereo_v3,
                    state_poke=state_poke,
                )
                if rec is None:
                    continue
                rec_chunk, fork_vision = rec
                vision_label = fork_vision if fork_vision is not None else q["vision_gt"]
                chosen_text = encode_assistant_target(vision_label, rec_chunk)
                img_name = f"dagger_{seed}_{q['step']:02d}.png"
                (images_dir / img_name).write_bytes(q["png"])
                img_rels = [f"images/{img_name}"]
                if q.get("side_png") is not None:
                    side_name = f"dagger_{seed}_{q['step']:02d}_side.png"
                    (images_dir / side_name).write_bytes(q["side_png"])
                    img_rels.append(f"images/{side_name}")
                sys_prompt = system_prompt_for_state(q["state"], stereo=stereo, stereo_v2=stereo_v2, stereo_v3=stereo_v3)

                sft_record = {
                    "prompt": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": q["obs_text"]},
                        {"role": "assistant", "content": chosen_text},
                    ],
                    "images": img_rels,
                    "seed": seed,
                    "mode": "dagger_recovery",
                    "step": q["step"],
                }
                out_sft.write(json.dumps(sft_record, separators=(",", ":")) + "\n")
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
                if (not q["valid"] or jaw_diff or max_diff >= 0.08) and q["model_text"].strip() and chosen_text != q["model_text"].strip():
                    fork_kind = (
                        "onpolicy_rotational_foul_or_miss"
                        if (stereo_v3 and bool(res["physical_handoff"]) and not is_keep)
                        else "onpolicy_verified_dagger_error"
                    )
                    pair_record = {
                        "prompt": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": q["obs_text"]},
                        ],
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": q["model_text"].strip()}],
                        "images": img_rels,
                        "seed": seed,
                        "step": q["step"],
                        "fork_kind": fork_kind,
                    }
                    out_pairs.write(json.dumps(pair_record, separators=(",", ":")) + "\n")
                    mined_pairs += 1
            out_sft.flush()
            out_pairs.flush()
            print(
                f"[mine] seed={seed} keep={is_keep} handoff={res['physical_handoff']} "
                f"dagger_rows={dagger_rows} anchors={keep_anchors} pairs={mined_pairs}",
                flush=True,
            )

    summary = {
        "seeds_rolled_out": len(seeds),
        "handoff_episodes": sum(int(e["handoff"]) for e in episode_summaries),
        "keep_episodes": sum(int(e["keep"]) for e in episode_summaries),
        "poke_episodes": sum(int(e["poke"]) for e in episode_summaries),
        "strict_gold_episodes": sum(int(e["strict_gold"]) for e in episode_summaries),
        "dagger_sft_rows": dagger_rows,
        "keep_anchor_rows": keep_anchors,
        "mined_pairs": mined_pairs,
        "episodes": episode_summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def score_counterfactual_probe_with_query_fn(packet: Path, query_fn) -> dict[str, Any]:
    """Evaluate 12 frozen same-state counterfactual target-shift images (only pixels differ between -y and +y)."""
    proto_bytes = (packet / "protocol.json").read_bytes()
    protocol = json.loads(proto_bytes)
    archive = packet / "requests.zip"
    if sha256(archive.read_bytes()).hexdigest() != protocol["requests_sha256"]:
        raise ValueError("Counterfactual probe archive differs from frozen protocol.json")

    cases: list[dict[str, Any]] = []
    with ZipFile(archive) as bundle:
        for row in protocol["cases"]:
            rec: dict[str, Any] = {"layout": row["layout"], "usable": bool(row["usable"]), "responses": []}
            cases.append(rec)
            if not row["usable"]:
                continue
            obs_texts_seen: set[str] = set()
            for side in sorted(row["sides"], key=lambda s: s["request"]):
                raw_req = bundle.read(side["request"])
                if sha256(raw_req).hexdigest() != side["request_sha256"]:
                    raise ValueError(f"Probe request {side['request']} hash mismatch")
                req_obj = json.loads(raw_req)
                user_parts = req_obj["messages"][1]["content"]
                state = json.loads(user_parts[0]["text"])
                data_uri = user_parts[1]["image_url"]["url"]
                png_bytes = base64.b64decode(data_uri.split(",", 1)[1])
                if sha256(png_bytes).hexdigest() != side["png_sha256"]:
                    raise ValueError(f"Probe PNG hash mismatch on {side['request']}")

                obs_text = build_observation_text(state)
                obs_texts_seen.add(obs_text)
                reply = query_fn(png_bytes, obs_text)
                first_act: list[float] | None = None
                vision_pred = None
                if reply["complete"]:
                    try:
                        chunk, meta = parse_action_chunk(reply["text"])
                        first_act = chunk[0].tolist()
                        vision_pred = meta["vision"]
                    except ActionFormatError:
                        first_act = None

                rec["responses"].append({
                    "direction": int(side["direction"]),
                    "expected_dy2": float(side["expected_dy2"]),
                    "action": first_act,
                    "vision": vision_pred,
                    "raw_text": reply["text"],
                })

            if len(obs_texts_seen) != 1:
                raise ValueError(f"Non-identical text prompt across counterfactual sides on layout {row['layout']}")
            resps = rec["responses"]
            rec["both_directions"] = all(
                r["action"] is not None and r["action"][6] * (1.0 if r["expected_dy2"] > 0 else -1.0) >= 0.1
                for r in resps
            )
            rec["both_directions_with_jaws"] = bool(
                rec["both_directions"] and all(r["action"][4] == 1.0 and r["action"][9] == -1.0 for r in resps)
            )
            by_dir = {r["direction"]: r for r in resps}
            v_neg = by_dir[-1]["vision"]
            v_pos = by_dir[1]["vision"]
            rec["vision_shift_detected"] = bool(
                isinstance(v_neg, dict)
                and isinstance(v_pos, dict)
                and isinstance(v_neg.get("tip_to_ball_tenth_mm"), list)
                and isinstance(v_pos.get("tip_to_ball_tenth_mm"), list)
                and len(v_neg["tip_to_ball_tenth_mm"]) == 3
                and len(v_pos["tip_to_ball_tenth_mm"]) == 3
                and (v_pos["tip_to_ball_tenth_mm"][1] - v_neg["tip_to_ball_tenth_mm"][1]) >= 40
            )

    eligible = [c for c in cases if c["usable"]]
    return {
        "protocol_sha256": sha256(proto_bytes).hexdigest(),
        "scheduled": len(cases),
        "eligible": len(eligible),
        "responses_requested": 2 * len(eligible),
        "malformed": sum(s["action"] is None for c in eligible for s in c["responses"]),
        "pairs_both_directions": sum(bool(c["both_directions"]) for c in eligible),
        "pairs_both_directions_with_jaws": sum(bool(c["both_directions_with_jaws"]) for c in eligible),
        "pairs_vision_shift_detected": sum(bool(c["vision_shift_detected"]) for c in eligible),
        "cases": cases,
    }


def score_counterfactual_probe(checkpoint_ref: str, packet: Path, output_file: Path) -> dict[str, Any]:
    """Load checkpoint and run the 12-request counterfactual target-shift visual grounding probe."""
    from competition_prep.training.study import checkpoint_identity

    if output_file.exists():
        raise FileExistsError(output_file)
    model_path = base_judge.resolve_model(checkpoint_ref)
    identity = checkpoint_identity(model_path) if not (model_path / "adapter_config.json").is_file() else {
        "path": str(model_path),
    }
    with loaded_vlm_actor(model_path) as query_fn:
        report = score_counterfactual_probe_with_query_fn(packet, query_fn)
    report["checkpoint"] = identity
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def score_stereo_counterfactual_probe(
    checkpoint_ref: str,
    seeds: tuple[int, ...],
    output_file: Path,
    *,
    stereo_v2: bool = False,
) -> dict[str, Any]:
    """Run live 3D dual-view counterfactual probe: identical robot/needle pose, moving only the red ball ±5 mm in Y and ±5 mm in X."""
    import pybullet as p
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world
    from competition_prep.training.study import checkpoint_identity
    from measurements import rotation

    if output_file.exists():
        raise FileExistsError(output_file)
    model_path = base_judge.resolve_model(checkpoint_ref)
    identity = checkpoint_identity(model_path) if not (model_path / "adapter_config.json").is_file() else {
        "path": str(model_path),
    }

    offset_sim = 5.0 * 0.005  # 5 mm in scaled SurRoL units (SCALING = 5)
    cases: list[dict[str, Any]] = []
    with loaded_vlm_actor(model_path) as query_fn:
        for seed in seeds:
            # Find a verified teacher pitch to reach the poised staging instant cleanly below the target.
            selected_pitch = None
            for pitch_ins in CANDIDATE_INSERTION_PITCHES:
                targets: dict[str, Any] = {}
                grade = GripGrade()
                with world(seed) as (env, obs):
                    for tick in range(EPISODE_STEPS):
                        if stereo_v2:
                            raw_act, _, _ = compute_expert_action_v2(
                                env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal"
                            )
                        else:
                            raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=pitch_ins, mode="nominal")
                        obs, _, _, _ = grade.step(env, obs, dequantize_tick_action(quantize_native_action(raw_act)))
                res = grade.result()
                if is_strict_gold_outcome(res, score_surgeon_episode(res))[0]:
                    selected_pitch = pitch_ins
                    break
            if selected_pitch is None:
                continue

            with world(seed) as (env, obs):
                targets = {}
                probe_step = 44
                if stereo_v2:
                    for tick in range(EPISODE_STEPS):
                        raw_act, _, phase = compute_expert_action_v2(
                            env, obs, tick, targets, pitch_ins=selected_pitch, mode="nominal"
                        )
                        if phase == "poke_strike":
                            probe_step = tick + 1
                            break
                        obs, _, _, _ = env.step(dequantize_tick_action(quantize_native_action(raw_act)))
                else:
                    for tick in range(43):
                        raw_act, _ = compute_expert_action(env, obs, tick, targets, pitch_ins=selected_pitch, mode="nominal")
                        obs, _, _, _ = env.step(dequantize_tick_action(quantize_native_action(raw_act)))
                pos, quat = p.getLinkState(env.obj_id, 0)[4:6]
                axes = rotation(quat)
                tip = np.array(pos) - 0.02 * env.SCALING * axes[:, 1]
                centered = tip + 0.0082 * env.SCALING * axes[:, 0]
                body = env.obj_ids["fixed"][0]

                obs_texts: set[str] = set()
                axis_results: dict[str, list[dict[str, Any]]] = {"y": [], "x": []}
                for axis_name, axis_idx, act_idx in (("y", 1, 6), ("x", 0, 5)):
                    for direction in (-1, 1):
                        delta = np.zeros(3, dtype=np.float64)
                        delta[axis_idx] = direction * offset_sim
                        goal = centered + delta
                        p.resetBasePositionAndOrientation(body, goal, (0, 0, 0, 1))
                        pngs, state = observe_dual_view(env, probe_step, stereo_v2=stereo_v2)
                        obs_text = build_observation_text(state, stereo_v2=stereo_v2)
                        obs_texts.add(obs_text)
                        reply = query_fn(pngs, obs_text)
                        first_act = None
                        vision_pred = None
                        if reply["complete"]:
                            try:
                                chunk, meta = parse_action_chunk(reply["text"])
                                first_act = chunk[0].tolist()
                                vision_pred = meta["vision"]
                            except ActionFormatError:
                                first_act = None
                        axis_results[axis_name].append({
                            "direction": direction,
                            "action": first_act,
                            "steer_channel": None if first_act is None else first_act[act_idx],
                            "vision": vision_pred,
                            "raw_text": reply["text"],
                        })

                if len(obs_texts) != 1:
                    raise ValueError(f"Text prompt differed across 3D counterfactual views on seed {seed}")

                def _both(entries):
                    return all(
                        e["action"] is not None and e["steer_channel"] * e["direction"] >= 0.10
                        for e in entries
                    )

                def _vis_shift(entries, idx):
                    by_d = {e["direction"]: e["vision"] for e in entries}
                    vn, vp = by_d[-1], by_d[1]
                    return bool(
                        isinstance(vn, dict)
                        and isinstance(vp, dict)
                        and isinstance(vn.get("tip_to_ball_tenth_mm"), list)
                        and isinstance(vp.get("tip_to_ball_tenth_mm"), list)
                        and len(vn["tip_to_ball_tenth_mm"]) == 3
                        and len(vp["tip_to_ball_tenth_mm"]) == 3
                        and (vp["tip_to_ball_tenth_mm"][idx] - vn["tip_to_ball_tenth_mm"][idx]) >= 40
                    )

                cases.append({
                    "seed": seed,
                    "both_y": _both(axis_results["y"]),
                    "both_x": _both(axis_results["x"]),
                    "vision_shift_y": _vis_shift(axis_results["y"], 1),
                    "vision_shift_x": _vis_shift(axis_results["x"], 0),
                    "y_responses": axis_results["y"],
                    "x_responses": axis_results["x"],
                })

    report = {
        "evaluated": len(cases),
        "malformed": sum(
            e["action"] is None
            for c in cases
            for e in (c["y_responses"] + c["x_responses"])
        ),
        "pairs_both_y": sum(bool(c["both_y"]) for c in cases),
        "pairs_both_x": sum(bool(c["both_x"]) for c in cases),
        "pairs_vision_shift_y": sum(bool(c["vision_shift_y"]) for c in cases),
        "pairs_vision_shift_x": sum(bool(c["vision_shift_x"]) for c in cases),
        "checkpoint": identity,
        "cases": cases,
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("preflight")
    pf.add_argument("--surrol-source", type=Path)

    sc = sub.add_parser("score")
    sc.add_argument("--model", required=True)
    sc.add_argument("--output", type=Path, required=True)
    sc.add_argument("--surrol-source", type=Path)
    sc.add_argument("--replan-every", type=int, default=5)
    sc.add_argument("--late-replan-every", type=int, default=None)
    sc.add_argument("--late-replan-start", type=int, default=20)
    sc.add_argument("--window-replan-every", type=int, default=None)
    sc.add_argument("--window-replan-start", type=int, default=15)
    sc.add_argument("--window-replan-end", type=int, default=28)
    sc.add_argument("--stereo", action="store_true")
    sc.add_argument("--stereo-v2", action="store_true")
    sc.add_argument("--stereo-v3", action="store_true")
    grp = sc.add_mutually_exclusive_group()
    grp.add_argument("--development", action="store_true")
    grp.add_argument("--open-dev", action="store_true")
    grp.add_argument("--open-val32", action="store_true")
    grp.add_argument("--seed", type=int)

    pr = sub.add_parser("pair")
    pr.add_argument("--base", default="base")
    pr.add_argument("--trained", required=True)
    pr.add_argument("--output", type=Path, required=True)
    pr.add_argument("--surrol-source", type=Path)
    pr.add_argument("--replan-every", type=int, default=5)
    pr.add_argument("--late-replan-every", type=int, default=None)
    pr.add_argument("--late-replan-start", type=int, default=20)
    pr.add_argument("--window-replan-every", type=int, default=None)
    pr.add_argument("--window-replan-start", type=int, default=15)
    pr.add_argument("--window-replan-end", type=int, default=28)
    pr.add_argument("--stereo", action="store_true")
    pr.add_argument("--stereo-v2", action="store_true")
    pr.add_argument("--stereo-v3", action="store_true")
    pr.add_argument("--open-dev", action="store_true")

    pb = sub.add_parser("probe")
    pb.add_argument("--model", required=True)
    pb.add_argument("--output", type=Path, required=True)
    pb.add_argument(
        "--packet",
        type=Path,
        default=SURGICAL_DIR.parents[1] / "competition_prep/needle_transfer/encoder_control/target-pairs-linux",
    )

    pbs = sub.add_parser("probe-stereo")
    pbs.add_argument("--model", required=True)
    pbs.add_argument("--output", type=Path, required=True)
    pbs.add_argument("--surrol-source", type=Path)
    pbs.add_argument("--stereo-v2", action="store_true")

    mn = sub.add_parser("mine-smpo")
    mn.add_argument("--model", required=True)
    mn.add_argument("--output", type=Path, required=True)
    mn.add_argument("--surrol-source", type=Path)
    mn.add_argument("--seed-start", type=int, default=3104001)
    mn.add_argument("--count", type=int, default=20)
    mn.add_argument("--replan-every", type=int, default=5)
    mn.add_argument("--window-replan-every", type=int, default=None)
    mn.add_argument("--window-replan-start", type=int, default=15)
    mn.add_argument("--window-replan-end", type=int, default=28)
    mn.add_argument("--stereo", action="store_true")
    mn.add_argument("--stereo-v2", action="store_true")
    mn.add_argument("--stereo-v3", action="store_true")
    mn.add_argument("--state-poke", action="store_true")

    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    if args.command == "probe":
        base_judge.runtime_info(sim_only=False)
        sys.path.insert(0, str(base_judge.PROJECT))
        res = score_counterfactual_probe(args.model, args.packet.resolve(), args.output.resolve())
        print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=2))
        return

    info = base_judge.runtime_info(sim_only=(args.command == "preflight"))
    with base_judge.simulator(args.surrol_source):
        from competition_prep.needle_transfer import evaluate, submission_eval

        evaluate.dev.verify_sources()
        if args.command == "probe-stereo":
            res = score_stereo_counterfactual_probe(
                args.model, OPEN_DEV_LAYOUTS, args.output.resolve(), stereo_v2=args.stereo_v2
            )
            print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=2))
            return

        if args.command == "preflight":
            with evaluate.world(evaluate.FAMILIES["D1"]) as (env, obs):
                png, state = evaluate.actor.observe(env, 1)
                obs_text = build_observation_text(state)
            print(json.dumps({
                "runtime": info,
                "development_layout": evaluate.layout_hash(obs),
                "scope_png_bytes": len(png),
                "obs_chars": len(obs_text),
                "chat_template_exists": CHAT_TEMPLATE_PATH.is_file(),
                "reserved_attempts": 0,
            }))
            return

        if args.command == "score":
            if args.development:
                d1 = evaluate.FAMILIES["D1"]
                sched = {d1: (d1,)}
            elif args.open_dev:
                sched = {OPEN_DEV_LAYOUTS[0]: OPEN_DEV_LAYOUTS[:4], OPEN_DEV_LAYOUTS[4]: OPEN_DEV_LAYOUTS[4:]}
            elif args.open_val32:
                sched = {
                    OPEN_VAL_32_LAYOUTS[i]: OPEN_VAL_32_LAYOUTS[i : i + 4]
                    for i in range(0, len(OPEN_VAL_32_LAYOUTS), 4)
                }
            elif args.seed is not None:
                sched = {args.seed: tuple(range(args.seed, args.seed + 4))}
            else:
                sched = submission_eval.SCHEDULE
            rep = score_schedule(
                args.model,
                sched,
                args.output.resolve(),
                replan_every=args.replan_every,
                late_replan_every=args.late_replan_every,
                late_replan_start=args.late_replan_start,
                window_replan_every=args.window_replan_every,
                window_replan_start=args.window_replan_start,
                window_replan_end=args.window_replan_end,
                stereo=args.stereo,
                stereo_v2=args.stereo_v2,
                stereo_v3=args.stereo_v3,
            )
            print(json.dumps(rep["results"], indent=2))
            return

        if args.command == "pair":
            if args.open_dev:
                sched = {OPEN_DEV_LAYOUTS[0]: OPEN_DEV_LAYOUTS[:4], OPEN_DEV_LAYOUTS[4]: OPEN_DEV_LAYOUTS[4:]}
            else:
                sched = submission_eval.SCHEDULE
            out = args.output.resolve()
            out.mkdir(parents=True, exist_ok=False)
            b_rep = score_schedule(
                args.base,
                sched,
                out / "base",
                replan_every=args.replan_every,
                late_replan_every=args.late_replan_every,
                late_replan_start=args.late_replan_start,
                window_replan_every=args.window_replan_every,
                window_replan_start=args.window_replan_start,
                window_replan_end=args.window_replan_end,
                stereo=args.stereo,
                stereo_v2=args.stereo_v2,
                stereo_v3=args.stereo_v3,
            )
            t_rep = score_schedule(
                args.trained,
                sched,
                out / "trained",
                replan_every=args.replan_every,
                late_replan_every=args.late_replan_every,
                late_replan_start=args.late_replan_start,
                window_replan_every=args.window_replan_every,
                window_replan_start=args.window_replan_start,
                window_replan_end=args.window_replan_end,
                stereo=args.stereo,
                stereo_v2=args.stereo_v2,
                stereo_v3=args.stereo_v3,
            )
            comp = compare_paired_reports(
                b_rep,
                t_rep,
                primary_metric="surgeon_predicted_keep" if args.stereo_v3 else "physical_handoff",
                secondary_metric="physical_handoff" if args.stereo_v3 else "tip_to_dot_without_regrasp",
            )
            (out / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n")
            print(json.dumps(comp, indent=2))
            return

        if args.command == "mine-smpo":
            seeds = list(range(args.seed_start, args.seed_start + args.count))
            res = mine_onpolicy_smpo_pairs(
                args.model,
                seeds,
                base_judge.PROJECT,
                args.output.resolve(),
                replan_every=args.replan_every,
                window_replan_every=args.window_replan_every,
                window_replan_start=args.window_replan_start,
                window_replan_end=args.window_replan_end,
                stereo=args.stereo,
                stereo_v2=args.stereo_v2,
                stereo_v3=args.stereo_v3,
                state_poke=args.state_poke,
            )
            print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

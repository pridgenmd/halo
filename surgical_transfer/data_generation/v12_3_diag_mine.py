#!/usr/bin/env python3
"""Exact grip geometry diagnostic, merge utility, and eval runner for v12.3 Stage 3."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from typing import Any

import numpy as np
import torch

WORK = Path("/content/v12_1_work")
HALO_ROOT = WORK / "halo"
ST_DIR = HALO_ROOT / "surgical_transfer"
STAGE = WORK / "sim_stage"
STAGED_PROJ = STAGE / "project"
BASE_REPO = "google/gemma-4-26B-A4B-it"
BASE_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

DIAG_SEEDS = [
    8846101, 8846102, 8846103, 8846104,
    8846105, 8846106, 8846107, 8846108,
    8900002, 8900003, 8900010, 8900012,
]


def ensure_sim() -> None:
    try:
        import gym, pybullet, roboticstoolbox
        assert pybullet.isNumpyEnabled()
    except Exception:
        print("[sim] Installing pinned PyBullet 3.2.7 + SurRoL deps into current python...", flush=True)
        subprocess.run(
            [
                "uv", "pip", "install", "--python", sys.executable,
                "setuptools==80.9.0", "wheel==0.45.1",
                "gym==0.26.2", "roboticstoolbox-python==1.4.4",
                "spatialmath-python==1.1.19", "spatialgeometry==1.4.2",
                "opencv-python-headless",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "--no-binary", "pybullet", "--no-build-isolation", "pybullet==3.2.7",
            ],
            check=True,
        )

    for p in (str(ST_DIR), str(HALO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import judge

    sibling = STAGE / "surgical_needle_regrasp"
    if not (sibling / "upstream/surrol").is_dir():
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

    if str(STAGED_PROJ) not in sys.path:
        sys.path.insert(0, str(STAGED_PROJ))


def merge_adapter_streaming(
    adapter_dir: Path,
    merged_dir: Path,
    base_dir: Path | None = None,
    *,
    expect_vision_frozen: bool = False,
) -> None:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    if base_dir is None:
        base_dir = Path(
            snapshot_download(
                BASE_REPO,
                revision=BASE_REV,
                local_files_only=True,
                allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            )
        )

    if not (merged_dir / "config.json").is_file():
        print(f"[merge] Streaming-merging {adapter_dir} -> {merged_dir} (base={base_dir})...", flush=True)
        cmd = [
            sys.executable,
            str(HALO_ROOT / "scripts/after_training/merge_peft_adapters.py"),
            "--adapter_dir", str(adapter_dir),
            "--output_dir", str(merged_dir),
            "--streaming",
        ]
        acfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        if acfg.get("base_model_name_or_path") == BASE_REPO:
            cmd.extend(["--base_revision", BASE_REV])
        subprocess.run(cmd, cwd=str(HALO_ROOT), check=True)
        for fname in ("chat_template.jinja", "processor_config.json", "tokenizer_config.json", "tokenizer.json"):
            src = base_dir / fname
            if src.is_file():
                shutil.copyfile(src, merged_dir / fname)
        print(f"[merge] Merged & restored stock processor files at {merged_dir}", flush=True)
    else:
        print(f"[merge] Reusing existing merged checkpoint at {merged_dir}", flush=True)

    base_idx = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    merged_idx = json.loads((merged_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def check_diff(prefix: str, substr: str) -> float:
        for name, shard in base_idx.items():
            if prefix in name and substr in name and name.endswith(".weight"):
                with safe_open(str(base_dir / shard), framework="pt") as fb:
                    tb = fb.get_tensor(name).float()
                with safe_open(str(merged_dir / merged_idx[name]), framework="pt") as fm:
                    tm = fm.get_tensor(name).float()
                diff = float((tm - tb).abs().max().item())
                print(f"[merge-check] {name}: max_abs_diff={diff:.6e}", flush=True)
                return diff
        return 0.0

    lm_diff = check_diff("language_model", "q_proj")
    vis_diff = check_diff("vision_tower", "q_proj")
    assert lm_diff > 0.0, "language_model did not change after merge!"
    if expect_vision_frozen:
        assert vis_diff == 0.0, f"Vision tower changed during merge: {vis_diff}"
    print(f"[merge-check] Verified lm_diff={lm_diff:.6e} vis_diff={vis_diff:.6e}", flush=True)


def load_vlm_query_fn(merged_dir: Path):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from surgical_transfer.autonomous.evaluator import CHAT_TEMPLATE_PATH, MAX_NEW_TOKENS, build_vlm_inputs

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[load] Loading {merged_dir} on GPU ({vram_gb:.1f} GiB VRAM)...", flush=True)
    t0 = monotonic()
    processor = AutoProcessor.from_pretrained(merged_dir, local_files_only=True, trust_remote_code=False)
    tmpl = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    processor.chat_template = tmpl
    processor.tokenizer.chat_template = tmpl

    model = AutoModelForImageTextToText.from_pretrained(
        merged_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    stop_ids.discard(None)
    stop_ids.add(processor.tokenizer.convert_tokens_to_ids("<turn|>"))
    print(f"[load] Loaded in {monotonic() - t0:.1f}s", flush=True)

    def query_fn(png_bytes, obs_text):
        batch = build_vlm_inputs(processor, png_bytes, obs_text, stereo=True, stereo_v3=True)
        batch = {k: v.to(model.device) for k, v in batch.items()}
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

    return model, query_fn


def _extract_phase_diag(sample: dict[str, Any] | None, score: dict[str, Any] | None) -> dict[str, Any] | None:
    if sample is None or score is None:
        return None
    m = sample["measurements"]
    away = float(score["away_deg"])
    return {
        "turn": sample.get("turn"),
        "away_deg": round(away, 2),
        "arc_fraction": round(float(m["arc_fraction"]), 4),
        "crossing_deg": round(float(m["crossing_deg"]), 2),
        "plane_tilt_deg": round(float(m["plane_tilt_deg"]), 2),
        "point_dir_err_deg": round(float(m["point_direction_error_to_G02_deg"]), 2),
        "heelward_v2": bool(sample.get("heelward", away < 0.0)),
        "away_ok": bool(-5.0 <= away <= 30.0),
        "site_ok": bool(score["site_ok"]),
        "cross_ok": bool(score["cross_ok"]),
        "predicted_keep": bool(score["predicted_keep"]),
    }


def run_diagnostic_episode(seed: int, query_fn, *, window_every: int = 2) -> dict[str, Any]:
    from competition_prep.needle_transfer.grip_reward import GripGrade
    from competition_prep.needle_transfer.stock_episode import world
    from measurements import centerline, p, rotation
    from surgical_transfer.autonomous.codec import (
        ActionFormatError,
        EPISODE_STEPS,
        build_observation_text,
        parse_action_chunk,
    )
    from surgical_transfer.autonomous.evaluator import _active_replan_horizon
    from surgical_transfer.autonomous.stereo_sensors import observe_dual_view
    from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode

    grade = GripGrade()
    pending: list[np.ndarray] = []
    last_vision_pred = None
    clamp_cmd_info = None
    clamp_closed_info = None
    donor_open_info = None
    vlm_queries = 0

    with world(seed) as (env, obs):
        for tick in range(1, EPISODE_STEPS + 1):
            if not pending:
                png_input, state = observe_dual_view(env, tick, stereo_v2=False, stereo_v3=True)
                obs_text = build_observation_text(state, stereo_v2=False, stereo_v3=True)
                reply = query_fn(png_input, obs_text)
                vlm_queries += 1
                if not reply["complete"]:
                    return {"seed": seed, "status": "model_action", "failed_turn": tick, "reason": "incomplete"}
                try:
                    chunk, meta = parse_action_chunk(reply["text"])
                except ActionFormatError as exc:
                    return {"seed": seed, "status": "model_action", "failed_turn": tick, "reason": str(exc)}
                last_vision_pred = meta.get("vision")
                horizon = min(
                    _active_replan_horizon(
                        tick,
                        replan_every=5,
                        window_replan_every=window_every,
                        window_replan_start=11,
                        window_replan_end=24,
                    ),
                    len(chunk),
                )
                pending = list(chunk[:horizon])

            action = pending.pop(0)

            # Snapshot pre-step kinematic geometry relative to 60% bite insert_pt
            st = obs["observation"]
            donor = st[:3] * 200.0
            receiver = st[7:10] * 200.0
            pitch1_deg = float(np.degrees(st[4]))
            pitch2_deg = float(np.degrees(st[11]))
            jaw1_deg = float(np.rad2deg(env.psm1.get_current_jaw_position()))
            jaw2_deg = float(np.rad2deg(env.psm2.get_current_jaw_position()))
            origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
            axes = rotation(quat)
            site_mm = (np.asarray(origin) + axes @ centerline(0.60)) * (1000.0 / env.SCALING)
            insert_pt = site_mm - np.array([6.8, 0.0, 0.0], dtype=np.float64)
            rel_ins = receiver - insert_pt
            dist_ins = float(np.linalg.norm(rel_ins))
            contacts = p.getContactPoints(bodyA=env.obj_id)
            psm2_jaws = sorted({int(pt[4]) for pt in contacts if pt[2] == env.psm2.body and pt[4] in (6, 7)})

            snap = {
                "step": tick,
                "donor_y_mm": round(float(donor[1]), 2),
                "pitch1_deg": round(pitch1_deg, 1),
                "pitch2_deg": round(pitch2_deg, 1),
                "jaw1_deg": round(jaw1_deg, 1),
                "jaw2_deg": round(jaw2_deg, 1),
                "eef_minus_insert_mm": [round(float(x), 2) for x in rel_ins],
                "dist_to_insert_mm": round(dist_ins, 2),
                "psm2_jaw_contacts": psm2_jaws,
                "cmd_jaw1": float(action[4]),
                "cmd_jaw2": float(action[9]),
                "cmd_dpitch2": round(float(action[8]) * 15.0, 2),
                "vision_pred": last_vision_pred,
            }

            if clamp_cmd_info is None and tick >= 8 and action[9] < 0.0 and jaw1_deg <= 18.0:
                clamp_cmd_info = snap

            obs, _, _, _ = grade.step(env, obs, action)

            # Check post-step closed bilateral contact & donor release
            jaw1_after = float(np.rad2deg(env.psm1.get_current_jaw_position()))
            jaw2_after = float(np.rad2deg(env.psm2.get_current_jaw_position()))
            if clamp_closed_info is None and tick >= 8 and jaw2_after <= 18.0 and jaw1_after <= 18.0:
                st2 = obs["observation"]
                rec2 = st2[7:10] * 200.0
                p2_after = float(np.degrees(st2[11]))
                o2, q2 = p.getLinkState(env.obj_id, 0)[4:6]
                s2 = (np.asarray(o2) + rotation(q2) @ centerline(0.60)) * (1000.0 / env.SCALING)
                ins2 = s2 - np.array([6.8, 0.0, 0.0], dtype=np.float64)
                rel2 = rec2 - ins2
                c2 = p.getContactPoints(bodyA=env.obj_id)
                j2 = sorted({int(pt[4]) for pt in c2 if pt[2] == env.psm2.body and pt[4] in (6, 7)})
                clamp_closed_info = {
                    "step": tick,
                    "pitch2_deg": round(p2_after, 1),
                    "jaw2_deg": round(jaw2_after, 1),
                    "eef_minus_insert_mm": [round(float(x), 2) for x in rel2],
                    "dist_to_insert_mm": round(float(np.linalg.norm(rel2)), 2),
                    "psm2_jaw_contacts": j2,
                }
            if donor_open_info is None and tick >= 8 and jaw1_after > 18.0:
                donor_open_info = {
                    "step": tick,
                    "jaw1_deg": round(jaw1_after, 1),
                    "jaw2_deg": round(jaw2_after, 1),
                    "pitch2_deg": round(float(np.degrees(obs["observation"][11])), 1),
                }

    res = grade.result()
    surgeon = score_surgeon_episode(res)
    nr = res["needle_reward"]
    ps = surgeon["phase_scores"]
    keep = bool(res["physical_handoff"] and not surgeon["regrasp_phases"] and not surgeon["structural_failures"])

    return {
        "seed": seed,
        "status": "completed",
        "vlm_queries": vlm_queries,
        "physical_handoff": bool(res["physical_handoff"]),
        "surgeon_predicted_keep": keep,
        "v2_reward": round(float(nr["total"]), 4),
        "v3_reward": round(float(surgeon["total"]), 4),
        "withheld_reasons": nr["withheld_reasons"],
        "regrasp_phases": surgeon["regrasp_phases"],
        "clamp_cmd": clamp_cmd_info,
        "clamp_closed": clamp_closed_info,
        "donor_open": donor_open_info,
        "pre_entry": _extract_phase_diag(nr.get("last_clear_pre_entry"), ps.get("pre_entry")),
        "ending": _extract_phase_diag(nr.get("ending_grip"), ps.get("ending")),
    }


def cmd_merge(args) -> None:
    base_dir = Path(args.base_dir) if args.base_dir else None
    merge_adapter_streaming(
        Path(args.adapter_dir),
        Path(args.merged_dir),
        base_dir=base_dir,
        expect_vision_frozen=args.expect_vision_frozen,
    )


def cmd_diag(args) -> None:
    ensure_sim()
    merged_dir = Path(args.merged_dir)
    if args.adapter_dir:
        merge_adapter_streaming(
            Path(args.adapter_dir),
            merged_dir,
            base_dir=Path(args.base_dir) if args.base_dir else None,
            expect_vision_frozen=args.expect_vision_frozen,
        )

    model, query_fn = load_vlm_query_fn(merged_dir)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else list(DIAG_SEEDS)
    rows = []
    t0 = monotonic()
    for idx, seed in enumerate(seeds, 1):
        r = run_diagnostic_episode(seed, query_fn, window_every=args.window_every)
        rows.append(r)
        pre = r.get("pre_entry") or {}
        cc = r.get("clamp_cmd") or {}
        cl = r.get("clamp_closed") or {}
        print(
            f"  [{args.label}] {idx:02d}/{len(seeds)} seed={seed} HO={int(r.get('physical_handoff', False))} "
            f"KEEP={int(r.get('surgeon_predicted_keep', False))} | "
            f"pre(away={pre.get('away_deg')}, arc={pre.get('arc_fraction')}, cross={pre.get('crossing_deg')}, tilt={pre.get('plane_tilt_deg')}) "
            f"gates(away={pre.get('away_ok')}, site={pre.get('site_ok')}, cross={pre.get('cross_ok')}) | "
            f"clamp_cmd(t={cc.get('step')}, p2={cc.get('pitch2_deg')}, rel={cc.get('eef_minus_insert_mm')}, d={cc.get('dist_to_insert_mm')}) "
            f"closed(t={cl.get('step')}, p2={cl.get('pitch2_deg')}, j={cl.get('psm2_jaw_contacts')})",
            flush=True,
        )

    dt = monotonic() - t0
    ho_rows = [r for r in rows if r.get("physical_handoff")]
    keep_rows = [r for r in rows if r.get("surgeon_predicted_keep")]
    ho_fail = [r for r in ho_rows if not r.get("surgeon_predicted_keep")]
    subgate_fails = {
        "away_lt_minus5": sum(1 for r in ho_fail if (r.get("pre_entry") or {}).get("away_deg", 0) < -5.0 or (r.get("ending") or {}).get("away_deg", 0) < -5.0),
        "away_gt_30": sum(1 for r in ho_fail if (r.get("pre_entry") or {}).get("away_deg", 0) > 30.0 or (r.get("ending") or {}).get("away_deg", 0) > 30.0),
        "site_fail": sum(1 for r in ho_fail if (r.get("pre_entry") and not r["pre_entry"]["site_ok"]) or (r.get("ending") and not r["ending"]["site_ok"])),
        "cross_fail": sum(1 for r in ho_fail if (r.get("pre_entry") and not r["pre_entry"]["cross_ok"]) or (r.get("ending") and not r["ending"]["cross_ok"])),
        "lost_carry": sum(1 for r in ho_fail if "no_intact_independent_carry" in r.get("withheld_reasons", [])),
    }
    summary = {
        "label": args.label,
        "n": len(rows),
        "open8_handoff": sum(1 for r in rows[:8] if r.get("physical_handoff")),
        "open8_keep": sum(1 for r in rows[:8] if r.get("surgeon_predicted_keep")),
        "total_handoff": len(ho_rows),
        "total_keep": len(keep_rows),
        "ho_fail_count": len(ho_fail),
        "ho_fail_subgates": subgate_fails,
        "elapsed_s": round(dt, 1),
    }
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / f"diag_{args.label}.json"
    rep_path.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2) + "\n")
    pass  # Outputs stay in local scratch.
    print(f"\n=== DIAG {args.label} SUMMARY ({dt:.1f}s) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    del model
    torch.cuda.empty_cache()
    if args.cleanup_merged and merged_dir.exists():
        print(f"[cleanup] Removing temporary merged dir {merged_dir} to save disk...", flush=True)
        raise FileExistsError(merged_dir)


def cmd_eval(args) -> None:
    ensure_sim()
    from surgical_transfer.autonomous.evaluator import run_autonomous_episode, summarize_outcomes
    from surgical_transfer.autonomous.teacher import OPEN_DEV_LAYOUTS, OPEN_VAL_32_LAYOUTS

    merged_dir = Path(args.merged_dir)
    if args.adapter_dir:
        merge_adapter_streaming(
            Path(args.adapter_dir),
            merged_dir,
            base_dir=Path(args.base_dir) if args.base_dir else None,
            expect_vision_frozen=args.expect_vision_frozen,
        )

    model, query_fn = load_vlm_query_fn(merged_dir)
    seeds = list(OPEN_DEV_LAYOUTS) if args.split == "open8" else list(OPEN_VAL_32_LAYOUTS)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = monotonic()
    for idx, seed in enumerate(seeds, 1):
        r = run_autonomous_episode(
            seed,
            query_fn,
            replan_every=5,
            window_replan_every=args.window_every,
            window_replan_start=11,
            window_replan_end=24,
            stereo=True,
            stereo_v3=True,
            model_label=args.label,
            case_index=idx,
        )
        rows.append(r)
        print(
            f"  [{args.label} {args.split} w={args.window_every}] {idx}/{len(seeds)} seed={seed} "
            f"handoff={r['physical_handoff']} keep={r['surgeon_predicted_keep']} status={r['status']} "
            f"q={r.get('vlm_queries', 0)} v3={r['v3_reward']:.3f} "
            f"regrasp={r.get('surgeon_regrasp_phases', [])} withheld={r.get('grip_withheld_reasons', [])}",
            flush=True,
        )
        if args.split == "open32" and not args.no_early_gate and idx == 8:
            ho8 = sum(int(x["physical_handoff"]) for x in rows)
            if ho8 < 5:
                print(f"[eval] EARLY GATE STOP: {ho8}/8 (<5/8) physical handoffs on Open-Dev subset.", flush=True)
                break

    dt = monotonic() - t0
    summ = summarize_outcomes(rows)
    rep = {
        "label": args.label,
        "split": args.split,
        "n_evaluated": len(rows),
        "window_replan_every": args.window_every,
        "window_replan_start": 11,
        "window_replan_end": 24,
        "elapsed_s": round(dt, 1),
        "summary": summ,
        "attempts": rows,
    }
    rep_path = out_dir / f"{args.label}_{args.split}_w{args.window_every}.json"
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    pass  # Outputs stay in local scratch.
    print(f"\n=== EVAL {args.label} ({args.split}, n={len(rows)}) COMPLETE ({dt:.1f}s) ===", flush=True)
    print(json.dumps(summ, indent=2), flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    mg = sub.add_parser("merge")
    mg.add_argument("--adapter-dir", required=True)
    mg.add_argument("--merged-dir", required=True)
    mg.add_argument("--base-dir", default="")
    mg.add_argument("--expect-vision-frozen", action="store_true")

    dg = sub.add_parser("diag")
    dg.add_argument("--base-dir", default="")
    dg.add_argument("--adapter-dir", default="")
    dg.add_argument("--merged-dir", required=True)
    dg.add_argument("--output", required=True)
    dg.add_argument("--label", required=True)
    dg.add_argument("--seeds", default="")
    dg.add_argument("--window-every", type=int, default=2)
    dg.add_argument("--expect-vision-frozen", action="store_true")
    dg.add_argument("--cleanup-merged", action="store_true")

    ev = sub.add_parser("eval")
    ev.add_argument("--base-dir", default="")
    ev.add_argument("--adapter-dir", default="")
    ev.add_argument("--merged-dir", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--label", required=True)
    ev.add_argument("--split", choices=("open8", "open32"), default="open32")
    ev.add_argument("--window-every", type=int, default=2)
    ev.add_argument("--no-early-gate", action="store_true")
    ev.add_argument("--expect-vision-frozen", action="store_true")

    args = p.parse_args()
    if args.cmd == "merge":
        cmd_merge(args)
    elif args.cmd == "diag":
        cmd_diag(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()

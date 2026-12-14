"""Parallel shard generator for v12.1 clock-free smooth stereo-handoff-v3 on Colab CPU with local outputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import monotonic

ROOT = Path("/content/halo-private")
STAGE = Path("/content/sim_stage")
STAGED_PROJ = STAGE / "project"
ST_DIR = ROOT / "surgical_transfer"


def ensure_env() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/surgical_transfer.tar.gz", "r:gz") as tf:
        tf.extractall(ROOT, filter="data")

    need_install = False
    try:
        import datasets, gym, huggingface_hub, pybullet, roboticstoolbox
        if not pybullet.isNumpyEnabled():
            need_install = True
    except ImportError:
        need_install = True

    if need_install:
        print("[setup] Installing simulator & HF dependencies...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "setuptools==80.9.0", "wheel==0.45.1",
                "gym==0.26.2", "roboticstoolbox-python==1.4.4",
                "spatialmath-python==1.1.19", "spatialgeometry==1.4.2",
                "datasets>=3.0.0", "huggingface_hub>=1.0.0",
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-binary", "pybullet", "--no-build-isolation", "pybullet==3.2.7"],
            check=True,
        )

    for p in (str(ST_DIR), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import judge

    sibling = STAGE / "surgical_needle_regrasp"
    if not (sibling / "upstream" / "surrol").is_dir():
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
        print("[setup] Staged SurRoL persistently at", STAGE, flush=True)

    if str(STAGED_PROJ) not in sys.path:
        sys.path.insert(0, str(STAGED_PROJ))



def run_sft_block(
    shard_name: str,
    split: str,
    mode: str,
    seed_start: int,
    target_episodes: int,
    chunk_size: int,
    workers: int,
    out_dir: Path,
    seen_hashes: set[str],
) -> dict:
    from datasets import Dataset, Features, Image as ImageFeature, Sequence, Value
    from surgical_transfer.autonomous.codec import (
        STEREO_HANDOFF_V3_TASK_ID,
        build_observation_text,
        system_prompt_for_state,
    )
    from surgical_transfer.autonomous.teacher import (
        generate_verified_episode,
        reject_overlapping_seeds,
    )

    sft_features = Features({
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "images": Sequence(ImageFeature()),
        "seed": Value("int64"),
        "mode": Value("string"),
        "step": Value("int64"),
    })

    cursor = seed_start
    total_eps = 0
    total_rows = 0
    part_idx = 0
    used_seeds: list[int] = []
    part_files: list[str] = []
    t_start = monotonic()

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        while total_eps < target_episodes:
            chunk_target = min(chunk_size, target_episodes - total_eps)
            chunk_eps = []
            while len(chunk_eps) < chunk_target:
                need = chunk_target - len(chunk_eps)
                span = max(workers * 2, int(need * 1.45) + 4)
                cands = list(range(cursor, cursor + span))
                cursor += span
                reject_overlapping_seeds(cands, STAGED_PROJ)
                for ep in pool.map(
                    generate_verified_episode,
                    [(str(STAGED_PROJ), s, mode, True, False, False, False, True) for s in cands],
                ):
                    if ep is None or ep["initial_layout_sha256"] in seen_hashes:
                        continue
                    seen_hashes.add(ep["initial_layout_sha256"])
                    chunk_eps.append(ep)
                    if len(chunk_eps) >= chunk_target:
                        break

            rows = []
            for ep in chunk_eps:
                used_seeds.append(int(ep["seed"]))
                for r in ep["rows"]:
                    obs_text = build_observation_text(r["state"])
                    obs_obj = json.loads(obs_text)
                    assert obs_obj["task"] == STEREO_HANDOFF_V3_TASK_ID
                    assert "step" not in obs_obj and "remaining_steps" not in obs_obj
                    obs_no_task = json.dumps({k: v for k, v in obs_obj.items() if k != "task"})
                    assert "ball" not in obs_no_task and "goal" not in obs_no_task and "needle" not in obs_no_task
                    img_list = [
                        {"bytes": r["png"], "path": f"{mode}_{r['seed']}_{r['step']:02d}.png"},
                        {"bytes": r["side_png"], "path": f"{mode}_{r['seed']}_{r['step']:02d}_side.png"},
                    ]
                    rows.append({
                        "prompt": [
                            {"role": "system", "content": system_prompt_for_state(r["state"])},
                            {"role": "user", "content": obs_text},
                            {"role": "assistant", "content": r["assistant_text"]},
                        ],
                        "images": img_list,
                        "seed": int(r["seed"]),
                        "mode": str(r["mode"]),
                        "step": int(r["step"]),
                    })

            ds = Dataset.from_list(rows, features=sft_features)
            part_name = f"sft_{split}_{mode}_part{part_idx:03d}.parquet"
            part_path = out_dir / part_name
            ds.to_parquet(str(part_path))
            pass  # Outputs stay in local scratch.
            part_files.append(part_name)
            total_eps += len(chunk_eps)
            total_rows += len(rows)
            part_idx += 1
            elapsed = monotonic() - t_start
            rate = total_eps / (elapsed / 60.0)
            eta = (target_episodes - total_eps) / max(rate, 1e-6)
            print(
                f"[{shard_name}:{split}:{mode}] {total_eps}/{target_episodes} eps "
                f"({total_rows} rows) rate={rate:.1f} ep/min eta={eta:.1f} min cursor={cursor}",
                flush=True,
            )

    return {
        "split": split,
        "mode": mode,
        "episodes": total_eps,
        "rows": total_rows,
        "seeds": used_seeds,
        "parts": part_files,
        "elapsed_s": round(monotonic() - t_start, 1),
    }


def run_smpo_block(
    shard_name: str,
    seed_start: int,
    target_seeds: int,
    workers: int,
    out_dir: Path,
) -> dict:
    from datasets import Dataset, Features, Image as ImageFeature, Sequence, Value
    from surgical_transfer.autonomous.codec import build_observation_text, system_prompt_for_state
    from surgical_transfer.autonomous.teacher import generate_smpo_seed_pairs, reject_overlapping_seeds

    smpo_features = Features({
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "chosen": [{"role": Value("string"), "content": Value("string")}],
        "rejected": [{"role": Value("string"), "content": Value("string")}],
        "images": Sequence(ImageFeature()),
        "seed": Value("int64"),
        "step": Value("int64"),
        "fork_kind": Value("string"),
    })

    t0 = monotonic()
    cands = list(range(seed_start, seed_start + int(target_seeds * 1.55) + 24))
    reject_overlapping_seeds(cands, STAGED_PROJ)
    rows = []
    used_seeds = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for s, seed_pairs in zip(
            cands,
            pool.map(generate_smpo_seed_pairs, [(str(STAGED_PROJ), s, True, False, False, False, True) for s in cands]),
            strict=True,
        ):
            if not seed_pairs:
                continue
            used_seeds.append(int(s))
            for pair in seed_pairs:
                obs_text = build_observation_text(pair["state"])
                rows.append({
                    "prompt": [
                        {"role": "system", "content": system_prompt_for_state(pair["state"])},
                        {"role": "user", "content": obs_text},
                    ],
                    "chosen": [{"role": "assistant", "content": pair["chosen_text"]}],
                    "rejected": [{"role": "assistant", "content": pair["rejected_text"]}],
                    "images": [
                        {"bytes": pair["png"], "path": f"smpo_{pair['seed']}_{pair['step']:02d}_{pair['fork_kind']}.png"},
                        {"bytes": pair["side_png"], "path": f"smpo_{pair['seed']}_{pair['step']:02d}_{pair['fork_kind']}_side.png"},
                    ],
                    "seed": int(pair["seed"]),
                    "step": int(pair["step"]),
                    "fork_kind": str(pair["fork_kind"]),
                })
            if len(used_seeds) >= target_seeds:
                break

    ds = Dataset.from_list(rows, features=smpo_features)
    part_name = "smpo_synth_part000.parquet"
    part_path = out_dir / part_name
    ds.to_parquet(str(part_path))
    pass  # Outputs stay in local scratch.
    dt = monotonic() - t0
    print(f"[{shard_name}:smpo] seeds={len(used_seeds)} pairs={len(rows)} elapsed={dt:.1f}s", flush=True)
    return {"seeds": used_seeds, "pairs": len(rows), "parts": [part_name], "elapsed_s": round(dt, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True, choices=("shard1", "shard2", "shard3"))
    parser.add_argument("--chunk-size", type=int, default=100)
    args = parser.parse_args()

    ensure_env()
    from surgical_transfer.autonomous.dataset_builder import _known_dev_reset_hashes
    from surgical_transfer.autonomous.teacher import (
        V12_APPROACH_PERTURB_SEED_START,
        V12_MISSED_BITE_SEED_START,
        V12_NOMINAL_SEED_START,
        V12_SMPO_SEED_START,
        V12_VALIDATION_SEED_START,
    )

    workers = os.cpu_count() or 8
    out_dir = Path(f"/content/v12_1_{args.shard}")
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = _known_dev_reset_hashes(STAGED_PROJ)

    print(f"=== Starting v12.1 {args.shard} (workers={workers}, chunk_size={args.chunk_size}) ===", flush=True)
    blocks = []
    smpo_meta = None

    if args.shard == "shard1":
        blocks.append(run_sft_block("shard1", "train", "nominal", V12_NOMINAL_SEED_START, 500, args.chunk_size, workers, out_dir, seen_hashes))
    elif args.shard == "shard2":
        blocks.append(run_sft_block("shard2", "train", "perturb_approach", V12_APPROACH_PERTURB_SEED_START, 450, args.chunk_size, workers, out_dir, seen_hashes))
    elif args.shard == "shard3":
        blocks.append(run_sft_block("shard3", "train", "perturb_missed_bite", V12_MISSED_BITE_SEED_START, 250, args.chunk_size, workers, out_dir, seen_hashes))
        blocks.append(run_sft_block("shard3", "validation", "nominal", V12_VALIDATION_SEED_START, 24, 24, workers, out_dir, seen_hashes))
        blocks.append(run_sft_block("shard3", "validation", "perturb_approach", V12_VALIDATION_SEED_START + 500, 12, 12, workers, out_dir, seen_hashes))
        smpo_meta = run_smpo_block("shard3", V12_SMPO_SEED_START, 150, workers, out_dir)

    manifest = {"shard": args.shard, "blocks": blocks, "smpo": smpo_meta}
    mpath = out_dir / "shard_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pass  # Outputs stay in local scratch.
    print(f"=== v12.1 {args.shard} COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()

"""Build Halo-native VLM SFT and VLM SMPO datasets from Linux-verified autonomous needle trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

from .codec import SYSTEM_PROMPT, build_observation_text, system_prompt_for_state
from .teacher import (
    APPROACH_RECOVERY_SEED_START,
    EARLY_RECOVERY_SEED_START,
    LATE_POKE_RECOVERY_SEED_START,
    NOMINAL_SEED_START,
    POKE_RECOVERY_SEED_START,
    SMPO_SEED_START,
    V8_APPROACH_RECOVERY_SEED_START,
    V8_EARLY_RECOVERY_SEED_START,
    V8_LATE_POKE_RECOVERY_SEED_START,
    V8_NOMINAL_SEED_START,
    V8_POKE_RECOVERY_SEED_START,
    V8_SMPO_SEED_START,
    V8_VALIDATION_SEED_START,
    V9_APPROACH_RECOVERY_SEED_START,
    V9_EARLY_RECOVERY_SEED_START,
    V9_LATE_POKE_RECOVERY_SEED_START,
    V9_NOMINAL_SEED_START,
    V9_POKE_RECOVERY_SEED_START,
    V9_SMPO_SEED_START,
    V9_TILTED_POKE_SEED_START,
    V9_VALIDATION_SEED_START,
    V10_APPROACH_RECOVERY_SEED_START,
    V10_LATE_POKE_RECOVERY_SEED_START,
    V10_MISSED_BITE_SEED_START,
    V10_NOMINAL_SEED_START,
    V10_POKE3D_SEED_START,
    V10_POKE_RECOVERY_SEED_START,
    V10_SMPO_SEED_START,
    V10_TILTED_POKE_SEED_START,
    V10_VALIDATION_SEED_START,
    V12_APPROACH_PERTURB_SEED_START,
    V12_MISSED_BITE_SEED_START,
    V12_NOMINAL_SEED_START,
    V12_SMPO_SEED_START,
    V12_VALIDATION_SEED_START,
    VALIDATION_SEED_START,
    collect_episodes_parallel,
    collect_poke3d_rows_parallel,
    generate_smpo_seed_pairs,
    reject_overlapping_seeds,
)


def _known_dev_reset_hashes(project_root: Path) -> set[str]:
    receipt = project_root / "competition_prep/needle_transfer/replay-benchmark/linux/geometry-teacher.json"
    if not receipt.is_file():
        return set()
    data = json.loads(receipt.read_bytes())
    hashes = {row["initial_layout_sha256"] for row in data.get("calibration", [])}
    hashes.update(row["initial_layout_sha256"] for row in data.get("development", []))
    return hashes


def _write_sft_split(split_dir: Path, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    images_dir = split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = split_dir / "data.jsonl"
    row_count = 0
    unique_frames = 0

    with jsonl_path.open("w", encoding="utf-8") as out:
        for ep in episodes:
            for row in ep["rows"]:
                img_name = f"{row['mode']}_{row['seed']}_{row['step']:02d}.png"
                img_path = images_dir / img_name
                if not img_path.exists():
                    img_path.write_bytes(row["png"])
                    unique_frames += 1
                img_rels = [f"images/{img_name}"]
                if row.get("side_png") is not None:
                    side_name = f"{row['mode']}_{row['seed']}_{row['step']:02d}_side.png"
                    side_path = images_dir / side_name
                    if not side_path.exists():
                        side_path.write_bytes(row["side_png"])
                        unique_frames += 1
                    img_rels.append(f"images/{side_name}")
                obs_text = build_observation_text(row["state"])
                record = {
                    "prompt": [
                        {"role": "system", "content": system_prompt_for_state(row["state"])},
                        {"role": "user", "content": obs_text},
                        {"role": "assistant", "content": row["assistant_text"]},
                    ],
                    "images": img_rels,
                    "seed": row["seed"],
                    "mode": row["mode"],
                    "step": row["step"],
                }
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                row_count += 1

    return {
        "episodes": len(episodes),
        "rows": row_count,
        "unique_pngs": unique_frames,
        "jsonl_sha256": sha256(jsonl_path.read_bytes()).hexdigest(),
    }


def _write_smpo_split(split_dir: Path, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    images_dir = split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = split_dir / "data.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as out:
        for pair in pairs:
            img_name = f"smpo_{pair['seed']}_{pair['step']:02d}_{pair['fork_kind']}.png"
            img_path = images_dir / img_name
            if not img_path.exists():
                img_path.write_bytes(pair["png"])
            img_rels = [f"images/{img_name}"]
            if pair.get("side_png") is not None:
                side_name = f"smpo_{pair['seed']}_{pair['step']:02d}_{pair['fork_kind']}_side.png"
                side_path = images_dir / side_name
                if not side_path.exists():
                    side_path.write_bytes(pair["side_png"])
                img_rels.append(f"images/{side_name}")
            obs_text = build_observation_text(pair["state"])
            record = {
                "prompt": [
                    {"role": "system", "content": system_prompt_for_state(pair["state"])},
                    {"role": "user", "content": obs_text},
                ],
                "chosen": [{"role": "assistant", "content": pair["chosen_text"]}],
                "rejected": [{"role": "assistant", "content": pair["rejected_text"]}],
                "images": img_rels,
                "seed": pair["seed"],
                "step": pair["step"],
                "fork_kind": pair["fork_kind"],
            }
            out.write(json.dumps(record, separators=(",", ":")) + "\n")

    return {
        "pairs": len(pairs),
        "jsonl_sha256": sha256(jsonl_path.read_bytes()).hexdigest(),
    }


def _load_portable_split_rows(split_dir: Path, jsonl_name: str = "data.jsonl") -> list[dict[str, Any]]:
    rows = []
    jsonl_file = split_dir / jsonl_name
    if not jsonl_file.is_file():
        return rows
    for line in jsonl_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["images"] = [
            {"bytes": (split_dir / rel).read_bytes(), "path": Path(rel).name}
            for rel in item["images"]
        ]
        rows.append(item)
    return rows


def materialize_arrow_datasets(
    output_dir: Path,
    extra_smpo_dir: Path | None = None,
    extra_sft_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Materialize portable, path-independent HuggingFace Arrow DatasetDicts with embedded PNG bytes."""
    from datasets import Dataset, DatasetDict, Features, Image as ImageFeature, Sequence, Value

    sft_features = Features({
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "images": Sequence(ImageFeature()),
        "seed": Value("int64"),
        "mode": Value("string"),
        "step": Value("int64"),
    })
    sft_train_rows = _load_portable_split_rows(output_dir / "raw_sft" / "train")
    extra_sft_added = 0
    for extra_dir in extra_sft_dirs or []:
        for cand in ("dagger_sft.jsonl", "data.jsonl"):
            if (extra_dir / cand).is_file():
                extra_rows = _load_portable_split_rows(extra_dir, jsonl_name=cand)
                sft_train_rows.extend(extra_rows)
                extra_sft_added += len(extra_rows)
                break
    def _make_dataset(rows: list[dict[str, Any]], features: Features) -> Dataset:
        if rows:
            return Dataset.from_list(rows, features=features)
        return Dataset.from_dict({k: [] for k in features}, features=features)

    sft_val_rows = _load_portable_split_rows(output_dir / "raw_sft" / "validation")
    sft_arrow_dir = output_dir / "halo_sft_dataset"
    sft_splits: dict[str, int] = {"train": len(sft_train_rows), "validation": len(sft_val_rows)}
    if sft_train_rows and sft_val_rows:
        sft_dict = DatasetDict({
            "train": _make_dataset(sft_train_rows, sft_features),
            "validation": _make_dataset(sft_val_rows, sft_features),
        })
        sft_dict.save_to_disk(str(sft_arrow_dir))

    smpo_features = Features({
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "chosen": [{"role": Value("string"), "content": Value("string")}],
        "rejected": [{"role": Value("string"), "content": Value("string")}],
        "images": Sequence(ImageFeature()),
        "seed": Value("int64"),
        "step": Value("int64"),
        "fork_kind": Value("string"),
    })
    smpo_train_rows = _load_portable_split_rows(output_dir / "raw_smpo" / "train")
    mined_added = 0
    if extra_smpo_dir is not None:
        extra_rows = _load_portable_split_rows(extra_smpo_dir, jsonl_name="mined_pairs.jsonl")
        smpo_train_rows.extend(extra_rows)
        mined_added = len(extra_rows)
    smpo_val_rows = _load_portable_split_rows(output_dir / "raw_smpo" / "validation")
    smpo_arrow_dir = output_dir / "halo_smpo_dataset"
    smpo_splits: dict[str, int] = {"train": len(smpo_train_rows), "validation": len(smpo_val_rows)}
    if smpo_train_rows and smpo_val_rows:
        smpo_dict = DatasetDict({
            "train": _make_dataset(smpo_train_rows, smpo_features),
            "validation": _make_dataset(smpo_val_rows, smpo_features),
        })
        smpo_dict.save_to_disk(str(smpo_arrow_dir))

    return {
        "sft_arrow_dir": "halo_sft_dataset" if (sft_train_rows and sft_val_rows) else None,
        "sft_splits": sft_splits,
        "extra_sft_added": extra_sft_added,
        "smpo_arrow_dir": "halo_smpo_dataset" if (smpo_train_rows and smpo_val_rows) else None,
        "smpo_splits": smpo_splits,
        "mined_smpo_added": mined_added,
    }


def build_datasets(
    project_root: Path,
    output_dir: Path,
    *,
    nominal_count: int = 50,
    early_recovery_count: int = 0,
    missed_bite_recovery_count: int = 0,
    approach_recovery_count: int = 25,
    poke_recovery_count: int = 25,
    late_poke_recovery_count: int = 0,
    tilted_poke_recovery_count: int = 0,
    poke3d_seed_count: int = 0,
    val_nominal_count: int = 6,
    val_recovery_count: int = 2,
    smpo_seed_count: int = 40,
    seed_offset: int = 0,
    workers: int = 6,
    write_arrow: bool = True,
    stereo: bool = False,
    stereo_v2: bool = False,
    state_poke: bool = False,
    guarded_v1: bool = False,
    handoff_v3: bool = False,
) -> dict[str, Any]:
    """Generate verified SFT and SMPO datasets with strict seed/layout isolation."""
    if handoff_v3:
        stereo = True
        if stereo_v2 or state_poke or guarded_v1:
            raise ValueError("Cannot combine --handoff-v3 with --stereo-v2, --state-poke, or --guarded-v1")
    if guarded_v1:
        stereo = True
        if stereo_v2 or state_poke:
            raise ValueError("Cannot combine --guarded-v1 with --stereo-v2 or --state-poke")
    if stereo_v2:
        stereo = True
    if state_poke and stereo_v2:
        raise ValueError("Cannot combine --state-poke (stereo-v1) with --stereo-v2")
    output_dir.mkdir(parents=True, exist_ok=False)
    forbidden_hashes = _known_dev_reset_hashes(project_root)

    if handoff_v3:
        nom_start = V12_NOMINAL_SEED_START
        early_start = EARLY_RECOVERY_SEED_START
        missed_bite_start = V12_MISSED_BITE_SEED_START
        app_start = V12_APPROACH_PERTURB_SEED_START
        poke_start = POKE_RECOVERY_SEED_START
        late_start = LATE_POKE_RECOVERY_SEED_START
        tilted_start = V9_TILTED_POKE_SEED_START
        poke3d_start = V10_POKE3D_SEED_START
        val_start = V12_VALIDATION_SEED_START
        smpo_start = V12_SMPO_SEED_START
    elif guarded_v1:
        nom_start = V10_NOMINAL_SEED_START
        early_start = EARLY_RECOVERY_SEED_START
        missed_bite_start = V10_MISSED_BITE_SEED_START
        app_start = V10_APPROACH_RECOVERY_SEED_START
        poke_start = V10_POKE_RECOVERY_SEED_START
        late_start = V10_LATE_POKE_RECOVERY_SEED_START
        tilted_start = V10_TILTED_POKE_SEED_START
        poke3d_start = V10_POKE3D_SEED_START
        val_start = V10_VALIDATION_SEED_START
        smpo_start = V10_SMPO_SEED_START
    elif state_poke:
        nom_start = V9_NOMINAL_SEED_START
        early_start = V9_EARLY_RECOVERY_SEED_START
        missed_bite_start = V10_MISSED_BITE_SEED_START
        app_start = V9_APPROACH_RECOVERY_SEED_START
        poke_start = V9_POKE_RECOVERY_SEED_START
        late_start = V9_LATE_POKE_RECOVERY_SEED_START
        tilted_start = V9_TILTED_POKE_SEED_START
        poke3d_start = V10_POKE3D_SEED_START
        val_start = V9_VALIDATION_SEED_START
        smpo_start = V9_SMPO_SEED_START
    elif stereo_v2:
        nom_start = V8_NOMINAL_SEED_START
        early_start = V8_EARLY_RECOVERY_SEED_START
        missed_bite_start = V10_MISSED_BITE_SEED_START
        app_start = V8_APPROACH_RECOVERY_SEED_START
        poke_start = V8_POKE_RECOVERY_SEED_START
        late_start = V8_LATE_POKE_RECOVERY_SEED_START
        tilted_start = V9_TILTED_POKE_SEED_START
        poke3d_start = V10_POKE3D_SEED_START
        val_start = V8_VALIDATION_SEED_START
        smpo_start = V8_SMPO_SEED_START
    else:
        nom_start = NOMINAL_SEED_START
        early_start = EARLY_RECOVERY_SEED_START
        missed_bite_start = V10_MISSED_BITE_SEED_START
        app_start = APPROACH_RECOVERY_SEED_START
        poke_start = POKE_RECOVERY_SEED_START
        late_start = LATE_POKE_RECOVERY_SEED_START
        tilted_start = V9_TILTED_POKE_SEED_START
        poke3d_start = V10_POKE3D_SEED_START
        val_start = VALIDATION_SEED_START
        smpo_start = SMPO_SEED_START

    nominal_eps: list[dict[str, Any]] = []
    if nominal_count > 0:
        nominal_eps = collect_episodes_parallel(
            project_root, nom_start + seed_offset, nominal_count, "nominal",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in nominal_eps)

    early_eps: list[dict[str, Any]] = []
    if early_recovery_count > 0:
        early_eps = collect_episodes_parallel(
            project_root, early_start + seed_offset, early_recovery_count, "perturb_early",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in early_eps)

    missed_bite_eps: list[dict[str, Any]] = []
    if missed_bite_recovery_count > 0:
        missed_bite_eps = collect_episodes_parallel(
            project_root, missed_bite_start + seed_offset, missed_bite_recovery_count, "perturb_missed_bite",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in missed_bite_eps)

    app_eps: list[dict[str, Any]] = []
    if approach_recovery_count > 0:
        app_eps = collect_episodes_parallel(
            project_root, app_start + seed_offset, approach_recovery_count, "perturb_approach",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in app_eps)

    poke_eps: list[dict[str, Any]] = []
    if poke_recovery_count > 0:
        poke_eps = collect_episodes_parallel(
            project_root, poke_start + seed_offset, poke_recovery_count, "perturb_poke",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in poke_eps)

    late_poke_eps: list[dict[str, Any]] = []
    if late_poke_recovery_count > 0:
        late_poke_eps = collect_episodes_parallel(
            project_root, late_start + seed_offset, late_poke_recovery_count, "perturb_late_poke",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in late_poke_eps)

    tilted_poke_eps: list[dict[str, Any]] = []
    if tilted_poke_recovery_count > 0:
        tilted_poke_eps = collect_episodes_parallel(
            project_root, tilted_start + seed_offset, tilted_poke_recovery_count, "perturb_tilted_poke",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in tilted_poke_eps)

    poke3d_eps: list[dict[str, Any]] = []
    poke3d_seeds_used: list[int] = []
    if poke3d_seed_count > 0:
        p3d_rows = collect_poke3d_rows_parallel(
            project_root, poke3d_start + seed_offset, poke3d_seed_count,
            workers=workers, stereo=stereo, guarded_v1=guarded_v1,
        )
        if p3d_rows:
            by_seed: dict[int, list[dict[str, Any]]] = {}
            for r in p3d_rows:
                by_seed.setdefault(int(r["seed"]), []).append(r)
            for s, s_rows in sorted(by_seed.items()):
                poke3d_seeds_used.append(s)
                poke3d_eps.append({"seed": s, "v2_reward": 1.0, "v3_reward": 1.0, "rows": s_rows})

    val_nom: list[dict[str, Any]] = []
    if val_nominal_count > 0:
        val_nom = collect_episodes_parallel(
            project_root, val_start + seed_offset, val_nominal_count, "nominal",
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in val_nom)

    val_rec: list[dict[str, Any]] = []
    if val_recovery_count > 0:
        val_rec_mode = (
            "perturb_approach"
            if handoff_v3
            else (
                "perturb_missed_bite"
                if missed_bite_recovery_count > 0
                else (
                    "perturb_tilted_poke"
                    if tilted_poke_recovery_count > 0
                    else ("perturb_late_poke" if late_poke_recovery_count > 0 else "perturb_poke")
                )
            )
        )
        val_rec = collect_episodes_parallel(
            project_root, val_start + seed_offset + 500, val_recovery_count, val_rec_mode,
            workers=workers, forbidden_reset_hashes=forbidden_hashes, stereo=stereo, stereo_v2=stereo_v2, state_poke=state_poke, guarded_v1=guarded_v1, handoff_v3=handoff_v3,
        )
        forbidden_hashes.update(ep["initial_layout_sha256"] for ep in val_rec)

    train_eps = nominal_eps + early_eps + missed_bite_eps + app_eps + poke_eps + late_poke_eps + tilted_poke_eps + poke3d_eps
    val_eps = val_nom + val_rec

    sft_train_meta = _write_sft_split(output_dir / "raw_sft" / "train", train_eps)
    sft_val_meta = _write_sft_split(output_dir / "raw_sft" / "validation", val_eps)

    all_pairs: list[dict[str, Any]] = []
    used_smpo_seeds: list[int] = []
    if smpo_seed_count > 0:
        smpo_candidates = list(range(smpo_start + seed_offset, smpo_start + seed_offset + smpo_seed_count + 48))
        reject_overlapping_seeds(smpo_candidates, project_root)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for s, seed_pairs in zip(
                smpo_candidates,
                pool.map(
                    generate_smpo_seed_pairs,
                    [(str(project_root), s, stereo, stereo_v2, state_poke, guarded_v1, handoff_v3) for s in smpo_candidates],
                ),
                strict=True,
            ):
                if not seed_pairs:
                    continue
                used_smpo_seeds.append(s)
                all_pairs.extend(seed_pairs)
                if len(used_smpo_seeds) >= smpo_seed_count:
                    break

    if len(all_pairs) >= 2:
        val_pair_cutoff = min(max(1, len(all_pairs) // 10), len(all_pairs) - 1)
        smpo_train_pairs = all_pairs[:-val_pair_cutoff]
        smpo_val_pairs = all_pairs[-val_pair_cutoff:]
    else:
        smpo_train_pairs = list(all_pairs)
        smpo_val_pairs = list(all_pairs)
    smpo_train_meta = _write_smpo_split(output_dir / "raw_smpo" / "train", smpo_train_pairs)
    smpo_val_meta = _write_smpo_split(output_dir / "raw_smpo" / "validation", smpo_val_pairs)

    hf_meta: dict[str, Any] = {}
    if write_arrow:
        try:
            hf_meta = materialize_arrow_datasets(output_dir)
        except ImportError:
            hf_meta = {"arrow_deferred_to_halo_container": True}

    manifest = {
        "schema_version": 3 if handoff_v3 else (2 if stereo_v2 else 1),
        "task_version": "stereo-handoff-v3" if handoff_v3 else ("stereo-v2" if stereo_v2 else ("stereo-v1" if stereo else "mono-v1")),
        "state_poke": state_poke,
        "guarded_v1": guarded_v1,
        "handoff_v3": handoff_v3,
        "sft": {"train": sft_train_meta, "validation": sft_val_meta},
        "smpo": {"train": smpo_train_meta, "validation": smpo_val_meta},
        "hf_datasets": hf_meta,
        "train_seeds": {
            "nominal": [ep["seed"] for ep in nominal_eps],
            "perturb_early": [ep["seed"] for ep in early_eps],
            "perturb_missed_bite": [ep["seed"] for ep in missed_bite_eps],
            "perturb_approach": [ep["seed"] for ep in app_eps],
            "perturb_poke": [ep["seed"] for ep in poke_eps],
            "perturb_late_poke": [ep["seed"] for ep in late_poke_eps],
            "perturb_tilted_poke": [ep["seed"] for ep in tilted_poke_eps],
            "poke3d": poke3d_seeds_used,
            "smpo": used_smpo_seeds,
        },
        "validation_seeds": [ep["seed"] for ep in val_eps],
        "mean_train_v2_reward": round(sum(ep["v2_reward"] for ep in train_eps) / len(train_eps), 4) if train_eps else 0.0,
        "mean_train_v3_reward": round(sum(ep["v3_reward"] for ep in train_eps) / len(train_eps), 4) if train_eps else 0.0,
        "reserved_resets": 0,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nominal", type=int, default=50)
    parser.add_argument("--early-recovery", type=int, default=0)
    parser.add_argument("--missed-bite-recovery", type=int, default=0)
    parser.add_argument("--approach-recovery", type=int, default=25)
    parser.add_argument("--poke-recovery", type=int, default=25)
    parser.add_argument("--late-poke-recovery", type=int, default=0)
    parser.add_argument("--tilted-poke-recovery", type=int, default=0)
    parser.add_argument("--poke3d", type=int, default=0)
    parser.add_argument("--val-nominal", type=int, default=6)
    parser.add_argument("--val-recovery", type=int, default=2)
    parser.add_argument("--smpo-seeds", type=int, default=40)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--stereo-v2", action="store_true")
    parser.add_argument("--state-poke", action="store_true")
    parser.add_argument("--guarded-v1", action="store_true")
    parser.add_argument("--handoff-v3", action="store_true")
    parser.add_argument("--materialize-only", action="store_true")
    parser.add_argument("--extra-smpo-dir", type=Path, default=None)
    parser.add_argument("--extra-sft-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.materialize_only:
        extra = args.extra_smpo_dir.resolve() if args.extra_smpo_dir is not None else None
        extra_sfts = [p.resolve() for p in args.extra_sft_dir]
        print(json.dumps(materialize_arrow_datasets(args.output_dir.resolve(), extra_smpo_dir=extra, extra_sft_dirs=extra_sfts), indent=2))
        return
    manifest = build_datasets(
        args.project_root.resolve(),
        args.output_dir.resolve(),
        nominal_count=args.nominal,
        early_recovery_count=args.early_recovery,
        missed_bite_recovery_count=args.missed_bite_recovery,
        approach_recovery_count=args.approach_recovery,
        poke_recovery_count=args.poke_recovery,
        late_poke_recovery_count=args.late_poke_recovery,
        tilted_poke_recovery_count=args.tilted_poke_recovery,
        poke3d_seed_count=args.poke3d,
        val_nominal_count=args.val_nominal,
        val_recovery_count=args.val_recovery,
        smpo_seed_count=args.smpo_seeds,
        seed_offset=args.seed_offset,
        workers=args.workers,
        stereo=args.stereo,
        stereo_v2=args.stereo_v2,
        state_poke=args.state_poke,
        guarded_v1=args.guarded_v1,
        handoff_v3=args.handoff_v3,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

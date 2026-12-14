"""Materialize the local paths and six reviewed release tasks for a one-step Halo smoke run."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
PILOT_REV = "f1f9eda256d48bda61684f0b0694ab0c605908d461763b69bab72be2b1a19dc7"
PILOT = ROOT / "gpu_prep_s960/handoff/first_pilot/staged" / PILOT_REV
GEMMA = "google/gemma-4-26B-A4B-it"
GEMMA_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SPLIT_HASHES = {
    "train": "0bd8e0da6279068c9d046d9299b2f0501b04033454394da6e0e17b3dc70c98a5",
    "development": "71724559aa74122bb020f43d411e9d98675b19aa636c053ae617df7e4fc2bbc7",
}


def check_pilot(path):
    receipt = json.loads((path / "receipt.json").read_text())
    if receipt["selected_ordinary_grade_sha256"] != PILOT_REV or receipt["checkpoint"]["revision"] != GEMMA_REV:
        raise ValueError("Pilot grade or tokenizer revision differs from this recipe")
    for split, expected in SPLIT_HASHES.items():
        name = f"{split}.jsonl"
        if receipt["files"][name] != expected or hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Staged {name} differs from the reviewed pilot")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def configs(target, pilot, sim_python, native_library):
    shared = dict(attn_implementation="sdpa", moe_balancing="none", use_peft=True,
                  lora_r=16, lora_alpha=32, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                  expert_parallel_size=1, bf16=True, gradient_checkpointing=True,
                  per_device_train_batch_size=1, per_device_eval_batch_size=1,
                  max_steps=1, lr_scheduler_type="constant", warmup_steps=0,
                  save_steps=1, logging_steps=1, logging_first_step=True, report_to="none",
                  remove_unused_columns=False, eval_strategy="no", seed=421)
    sft = dict(shared, model_name_or_path=GEMMA, model_revision=GEMMA_REV, dataset=str(pilot.absolute()),
               packing=False, max_length=4096, gradient_accumulation_steps=1, learning_rate=1e-4,
               output_dir=str(target / "sft"), save_only_model=True)
    grpo = dict(shared, model_name_or_path=str(target / "merged-sft"), dataset=str(target / "release.jsonl"),
                output_dir=str(target / "grpo"), environment_type="s960_practice", max_turns=30,
                rewards=[{"source": "environment"}], environment_kwargs={
                    "s960_python": str(sim_python.absolute()), "native_library": str(native_library.absolute())},
                rollout_server_url="http://localhost:8000", rollout_actor_budget=16,
                max_concurrent_rollouts=4, enable_prefetch=False, rollout_thinking=False,
                rollout_temperature=1.0, rollout_top_p=1.0, rollout_max_tokens=128,
                rollout_max_episode_tokens=3840,
                train_on_sampled_tokens=True, use_chunked_grpo_logprobs=True,
                max_prompt_length=None, test_size=None, gradient_accumulation_steps=4, num_generations=4,
                num_generations_eval=1, beta=0.0, scale_rewards="batch", drop_degenerate_groups=True,
                rollout_connection_timeout=180, request_timeout=120, episode_timeout=1200, max_retries=1,
                learning_rate=1e-6)
    grpo.update(eval_strategy="steps", eval_steps=1, eval_on_start=False,
                eval_rollout_batch_size=4, dataloader_drop_last=False, save_completions=True)
    return sft, grpo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory on shared scratch")
    parser.add_argument("--sim-python", required=True, type=Path, help="S960 interpreter on every actor")
    parser.add_argument("--native-library", required=True, type=Path, help="Platform-native S960 geometry library")
    parser.add_argument("--pilot", type=Path, default=PILOT)
    args = parser.parse_args()
    target = args.output.absolute()
    for dep in (args.sim_python, args.native_library):
        if not dep.is_file():
            parser.error(f"Missing {dep}")
    check_pilot(args.pilot)
    if target.exists():
        parser.error(f"Use a new output directory: {target}")
    target.parent.mkdir(exist_ok=True, parents=True)
    sft, grpo = configs(target, args.pilot, args.sim_python, args.native_library)
    cases = json.loads((ROOT / "competition_prep/layouts/release_prefixes.json").read_text())["cases"]
    prompts = ["s960-release-" + row["case"] for row in cases]
    if prompts != [f"s960-release-P{n:02}" for n in range(1, 7)]:
        raise ValueError("Release smoke no longer matches its six audited practice fixtures")
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        # JSON syntax works in Halo's YAML parser and preserves typed nulls, numbers and booleans.
        write(stage / "sft.yaml", sft)
        write(stage / "grpo.yaml", grpo)
        (stage / "release.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))
        stage.rename(target)
    print(target)


if __name__ == "__main__":
    main()

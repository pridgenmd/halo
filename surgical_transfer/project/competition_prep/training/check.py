"""Validate the materialized recipes and actual training tensors, or inspect a funded optimizer witness."""
import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

from competition_prep.training.launch import ActionCollator, check_sdk, load_rows, practice_kwargs, update_witness
from competition_prep.training.recipes import ROOT, SPLIT_HASHES


def check_update(run):
    records = [json.loads(p.read_text()) for p in sorted(run.glob("first-update-rank-*.json"))]
    if not records or len({r["world_size"] for r in records}) != 1:
        raise ValueError("Missing or inconsistent first-update records")
    ranks = records[0]["world_size"]
    if sorted(r["rank"] for r in records) != list(range(ranks)) or any(r["step"] != 1 for r in records):
        raise ValueError("First update missing a trainer rank or contains a later step")
    if not any(r["changed"] and r["before"] != r["after"] and r["local_lora_b_elements"] for r in records):
        raise ValueError("The first optimizer call changed no observed LoRA B weight")
    return {"rank_count": ranks, "ranks_with_observed_change": sum(r["changed"] for r in records)}


def check(directory, full):
    import torch
    import trl
    from datasets import Dataset
    from transformers import AutoTokenizer
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.environments.episodes.messages import task_prompt
    from halo.environments.rollout_config import verify_template_closes_thinking

    check_sdk()
    sft, grpo = (json.loads((directory / f"{kind}.yaml").read_text()) for kind in ("sft", "grpo"))
    # CPU checks exercise the actual parsers for the available classes. Full mode preserves the
    # funded run's BF16/device settings and imports both trainer modules from its installed stack.
    if grpo["max_turns"] != 30 or grpo["rollout_max_episode_tokens"] != 30 * grpo["rollout_max_tokens"]:
        raise ValueError("The six release prefixes require the audited 30-turn episode budget")
    devices = {} if full else {"bf16": False, "use_cpu": True}
    args = HaloArgumentParser((SFTScriptArguments, trl.SFTConfig, ModelArguments, ParallelismArguments))
    parsed_sft = args.parse_dict({**sft, **devices})
    if parsed_sft[1].max_steps != 1 or parsed_sft[1].packing:
        raise ValueError("Unexpected supervised smoke configuration")
    full_grpo = False
    if full:
        from scripts.training import sft as sft_api
        from scripts.training.grpo import environmental as grpo_api
        classes = (grpo_api.EnvironmentalGRPOScriptArguments, grpo_api.EnvironmentConfig,
                   grpo_api.AsyncRolloutConfig, grpo_api.GRPOConfig, ModelArguments, ParallelismArguments)
        parsed = HaloArgumentParser(classes).parse_dict(grpo)
        env_cfg = parsed[1]
        full_grpo = bool(sft_api.DistributedSFTTrainer and grpo_api.DistributedAsyncEnvironmentalGRPOTrainer)
    else:
        # The full Halo async config imports Triton at module load. Exercise its shared TRL
        # configuration on macOS and check the real environment class import and wire format below.
        cfg_fields = {f.name for f in fields(trl.GRPOConfig)}
        common = {k: v for k, v in grpo.items() if k in cfg_fields}
        trl.GRPOConfig(**{**common, **devices})
        env_settings = dict(grpo["environment_kwargs"], reward_terms=grpo["rewards"], max_turns=grpo["max_turns"])
        env_cfg = SimpleNamespace(environment_type=grpo["environment_type"], to_env_config=lambda: env_settings)

    path = ROOT / "gpu_prep_s960/handoff/template_preflight/tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    verify_template_closes_thinking(tokenizer, {})
    collate = ActionCollator(tokenizer)
    sets = load_rows(Path(sft["dataset"]))
    report = {}
    for name, split in sets.items():
        tokens = rows = 0
        for batch in split.iter(batch_size=8):
            data = [dict(zip(batch, values, strict=True)) for values in zip(*batch.values(), strict=True)]
            tensors = collate(data)
            tokens += int((tensors["labels"] != -100).sum())
            rows += len(data)
        report[name] = dict(decisions=rows, supervised_tokens=tokens, source_sha256=SPLIT_HASHES[name])

    # The CPU trainer builds a real TRL dataloader. The small initialized model is only the
    # required trainer constructor argument. No base weights are fetched and no forward pass runs.
    from transformers import GPT2Config, GPT2LMHeadModel
    with tempfile.TemporaryDirectory() as scratch:
        tiny = GPT2LMHeadModel(GPT2Config(vocab_size=512, n_embd=8, n_layer=1, n_head=1,
                                          bos_token_id=2, eos_token_id=106))
        cfg = trl.SFTConfig(output_dir=scratch, use_cpu=True, bf16=False, per_device_train_batch_size=2,
                            max_length=4096, report_to="none", remove_unused_columns=False,
                            dataloader_pin_memory=False, dataset_kwargs={"skip_prepare_dataset": True})
        trainer = trl.SFTTrainer(model=tiny, args=cfg, train_dataset=sets["train"],
                                 processing_class=tokenizer, data_collator=collate)
        batch = next(iter(trainer.get_train_dataloader()))
        batch_shape = list(batch["input_ids"].shape)
        labeled = int((batch["labels"] != -100).sum())

    from ray import cloudpickle
    opts = practice_kwargs(env_cfg)
    names = [task_prompt(row["prompt"]) for row in Dataset.from_json(grpo["dataset"])]
    if names != [f"s960-release-P{i:02d}" for i in range(1, 7)]:
        raise ValueError("Unexpected release prompt rows")
    payload = cloudpickle.dumps(((opts["environment_cls"], opts["environment_kwargs"]), names))
    # Fresh SDK process models the Ray worker's class import; no GPU, Ray cluster or simulator process.
    subprocess.run([sys.executable, "-c", """
import sys
from ray import cloudpickle
from halo.environments.registry import build_environment
constructor, names = cloudpickle.loads(sys.stdin.buffer.read())
env = build_environment(constructor, {})
try:
    for name in names:
        if not env._fixture(name)[2]:
            raise ValueError(f"Missing release tape for {name}")
finally:
    env.close()
"""], input=payload, check=True)
    # Exercise the change witness and zero-change failure without training any policy.
    with tempfile.TemporaryDirectory() as scratch:
        from torch import nn
        demo = nn.Module()
        demo.lora_B = nn.Linear(2, 1, bias=False)
        args = SimpleNamespace(output_dir=scratch)
        state = SimpleNamespace(global_step=0)
        witness = update_witness()
        witness.on_pre_optimizer_step(args, state, None, model=demo)
        witness.on_optimizer_step(args, state, None, model=demo)
        try:
            check_update(Path(scratch))
        except ValueError as e:
            if "changed no observed" not in str(e):
                raise
        else:
            raise ValueError("No-op update passed the change check")
        Path(scratch, "first-update-rank-0.json").unlink()
        witness = update_witness()
        witness.on_pre_optimizer_step(args, state, None, model=demo)
        with torch.no_grad():
            demo.lora_B.weight.add_(1)
        witness.on_optimizer_step(args, state, None, model=demo)
        check_update(Path(scratch))

    return {"pilot": report, "release_prompt_count": len(names), "release_turns": grpo["max_turns"], "padding_and_labels_checked": True,
            "sdk_factory_and_class_serialization_checked": True, "noop_weight_witness_rejected": True,
            "trl_train_dataloader_batch_shape": batch_shape, "trl_train_batch_active_labels": labeled,
            "sft_halo_config_parsed": True, "full_halo_grpo_config_and_trainers_imported": full_grpo,
            "trl": trl.__version__, "torch": torch.__version__, "optimizer_or_model_run": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="Validate both real Halo trainers/configs on the funded stack")
    group.add_argument("--update", action="store_true", help="Verify rank receipts in one trainer output directory")
    cli = parser.parse_args()
    print(json.dumps(check_update(cli.directory) if cli.update else check(cli.directory, cli.full), indent=2))

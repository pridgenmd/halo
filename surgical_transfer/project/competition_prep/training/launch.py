"""Pinned Halo entrypoints with explicit pretokenized labels and an importable S960 worker class."""
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

from competition_prep.training.recipes import GEMMA, GEMMA_REV, check_pilot

SDK_FILES = {
    "scripts/training/sft.py": "531fad4ac1f779dcb44197655dfb1d3922d567c4a1645bd74505b83b4edbfa1d",
    "scripts/training/grpo/environmental.py": "b49a7ff818e6edecf3c80d7129490a7b8bcbbd18924a8ebde6860262cae7791a",
    "halo/trainers/grpo/environmental/trainer.py": "0f7336be5a899db2d409c4055b978996f00b8ac9411edfe88d8774085b31e17d",
    "halo/trainers/sft.py": "8316b4d9a49bf8799f1e8de5605ba7f278d186279ad0f13e91285102ec5af3b5",
    "halo/trainers/grpo/environmental/async_rollouts.py": "3a80953568d8e925e0c70d970dfc57b1a1212fc6cee1d508a0a75a376623deb7",
    "halo/entrypoints/script.py": "177826b162a19aa0901cd299476077fee004cb21d0d8ff09b42ce5dab9d3ea65",
}


def check_sdk():
    spec = importlib.util.find_spec("halo")
    if not spec or not spec.origin:
        raise RuntimeError("Expose pinned Halo source on PYTHONPATH")
    sdk = Path(spec.origin).resolve().parents[1]
    checks = SDK_FILES
    if os.environ.get("S960_HALO_COMPETITION") == "1":
        checks = json.loads(Path(__file__).with_name("competition-sdk.json").read_text())["files"]
    for name, expected in checks.items():
        if hashlib.sha256((sdk / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Halo bridge needs revalidation for {name}")
    return sdk


def load_rows(pilot):
    from datasets import Dataset

    check_pilot(pilot)
    return {name: Dataset.from_json(str(pilot / f"{name}.jsonl")) for name in ("train", "development")}


class ActionCollator:
    """Right-pad each decision. Recheck labels against the source after the actual collator runs."""
    def __init__(self, tokenizer):
        from transformers import DataCollatorForSeq2Seq

        if tokenizer.pad_token_id != 0 or tokenizer.padding_side != "right":
            raise ValueError("Expected the audited Gemma right-padding contract")
        self.pad = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, return_tensors="pt")

    def __call__(self, rows):
        inputs = [(list(row["input_ids"]), list(row["labels"])) for row in rows]
        for ids, labels in inputs:
            if len(ids) > 4096 or len(labels) != len(ids) or -100 not in labels or labels[-1] != 106:
                raise ValueError("Unexpected supervised decision")
            start = next(i for i, x in enumerate(labels) if x != -100)
            if labels[start:] != ids[start:]:
                raise ValueError("Non-contiguous action span")
        batch = self.pad(rows)
        for i, (ids, labels) in enumerate(inputs):
            padding = batch["input_ids"].shape[1] - len(ids)
            if (batch["input_ids"][i].tolist() != ids + [0] * padding or
                    batch["labels"][i].tolist() != labels + [-100] * padding or
                    batch["attention_mask"][i].tolist() != [1] * len(ids) + [0] * padding):
                raise RuntimeError("Actual padded batch changed staged supervision")
        return batch


def update_witness():
    from transformers import TrainerCallback

    class FirstUpdate(TrainerCallback):
        # Probe the actual first optimizer call on every rank, even for sharded LoRA. Scalar global_step
        # can advance on an all-tied group; compare bytes of the local trainable B factors themselves.
        before = None
        saved = False

        @staticmethod
        def signature(model):
            import torch
            digest = hashlib.sha256()
            count = 0
            for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
                if "lora_B" not in name or not param.requires_grad:
                    continue
                tensor = param.detach()
                if hasattr(tensor, "to_local"):
                    tensor = tensor.to_local()
                count += tensor.numel()
                digest.update(name.encode())
                digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return count, digest.hexdigest()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not self.saved:
                self.before = self.signature(model)

        def on_optimizer_step(self, args, state, control, model=None, **kwargs):
            if self.saved or self.before is None:
                return
            count, after = self.signature(model)
            rank = int(os.environ.get("RANK", 0))
            report = dict(rank=rank, world_size=int(os.environ.get("WORLD_SIZE", 1)),
                          step=state.global_step + 1, local_lora_b_elements=count,
                          before=self.before[1], after=after, changed=bool(count and self.before[1] != after))
            with (Path(args.output_dir) / f"first-update-rank-{rank}.json").open("x") as out:
                json.dump(report, out, indent=2)
            self.saved = True

    return FirstUpdate()


def sft(row_loader=load_rows):
    from scripts.training import sft as api

    args, cfg, model, dist = api.parse_script_args(
        api.SFTScriptArguments, api.SFTConfig, api.ModelArguments, api.ParallelismArguments)
    study_file = Path(cfg.output_dir).parent / "study.json"
    study = json.loads(study_file.read_text()) if study_file.exists() else {}
    continued = study.get("stage") in ("continued-sft", "time-control")
    base_ok = (str(model.model_name_or_path) == study["starting_checkpoint"]["path"] if continued else
               model.model_name_or_path == GEMMA and model.model_revision == GEMMA_REV)
    if cfg.packing or cfg.padding_free or cfg.max_length != 4096 or not model.use_peft or not base_ok:
        raise ValueError("This entrypoint expects the pinned Gemma base or the paired study's merged SFT export")
    if continued and study["trainer_gpus"] != int(os.environ.get("WORLD_SIZE", 1)):
        raise ValueError("Trainer GPU count differs from the budgeted continued-SFT control")
    sets = row_loader(Path(args.dataset))
    if "development" not in sets and (cfg.eval_strategy != "no" or cfg.eval_on_start or cfg.do_eval):
        raise ValueError("This training selection has no independent development split")
    context = api.init_training_script(args, cfg, model, dist, script_prefix="s960-sft",
                                       trainer_cls=api.DistributedSFTTrainer)
    policy = api.load_policy_model(context, cfg, model, args, vlm_run=False, attn_default="sdpa")
    tokenizer = api.apply_max_length(cfg, args, policy.model, policy.tokenizer)
    processing = api.install_resolved_tokenizer(policy.processing_class, tokenizer)
    api.apply_text_path_padding_side(tokenizer, False)
    peft = api.configure_adapter_training(args, policy.model, model, "CAUSAL_LM")
    api.apply_vision_options(args, policy.model, model, processing, is_vlm=False)
    callbacks = api.configure_balancing_and_build_callbacks(args, cfg, policy.model, context)
    api.disable_trl_dataset_prep(cfg)
    from competition_prep.training.study import row_key
    counts = Counter()

    class MeasuredSFTTrainer(api.DistributedSFTTrainer):
        def compute_loss(self, model, inputs, *positional, **kwargs):
            if model.training and study:
                for ids, mask in zip(inputs["input_ids"], inputs["attention_mask"], strict=True):
                    counts[row_key(ids[mask.bool()].detach().cpu().tolist())] += 1
            return super().compute_loss(model, inputs, *positional, **kwargs)

    if continued:
        from transformers import AutoTokenizer
        from competition_prep.training.recipes import ROOT
        original = AutoTokenizer.from_pretrained(ROOT / "gpu_prep_s960/handoff/template_preflight/tokenizer",
                                                 local_files_only=True)
        if tokenizer.get_vocab() != original.get_vocab() or tokenizer.chat_template != original.chat_template:
            raise ValueError("Merged checkpoint changed the vocabulary or served template of the approved rows")
    trainer = MeasuredSFTTrainer(
        model=policy.model, args=cfg, train_dataset=sets["train"], eval_dataset=sets.get("development"),
        processing_class=processing, peft_config=peft, data_collator=ActionCollator(tokenizer),
        callbacks=[*callbacks, update_witness()],
        **api.distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False))
    api.run_trainer(trainer, context, method_name="S960 SFT")
    if study:
        rank = int(os.environ.get("RANK", 0))
        with (Path(cfg.output_dir) / f"training-rows-rank-{rank}.json").open("x") as out:
            json.dump(dict(rank=rank, world_size=int(os.environ.get("WORLD_SIZE", 1)),
                           optimizer_steps=trainer.state.global_step, counts=counts), out)



def practice_kwargs(config):
    from competition_prep.layouts.environment import S960PracticeEnvironment
    if config.environment_type != "s960_practice":
        raise ValueError("Only the audited practice environment is configured")
    return dict(environment_cls=S960PracticeEnvironment, environment_kwargs=config.to_env_config())


def grpo():
    from competition_prep.layouts.environment import S960PracticeEnvironment
    from halo.environments.registry import register_environment
    from scripts.training.grpo import environmental as api

    # The official main builds a throwaway registry probe in this process. Worker processes get
    # the importable class itself through the trainer's public environment_cls interface.
    register_environment("s960_practice", lambda config: S960PracticeEnvironment(**config))
    upstream = api.DistributedAsyncEnvironmentalGRPOTrainer

    class PracticeTrainer(upstream):
        def __init__(self, *args, environment_config, callbacks, **kwargs):
            super().__init__(*args, **kwargs, **practice_kwargs(environment_config),
                             callbacks=[*callbacks, update_witness()])

        def evaluate(self, *args, **kwargs):
            before = self._last_pushed_step
            result = super().evaluate(*args, **kwargs)
            step = self.state.global_step
            if step == self.state.max_steps and self.is_world_process_zero():
                if not self._rollout_generation_started or self._last_pushed_step != step:
                    raise RuntimeError("Final practice evaluation returned without a confirmed weight push")
                report = dict(train_step=step, previous_push_step=before, pushed_step=self._last_pushed_step,
                              metrics=result, evaluation_data="engineering replay on practice families")
                with (Path(self.args.output_dir) / "post-update-practice-eval.json").open("x") as out:
                    json.dump(report, out, indent=2)
            return result

    api.DistributedAsyncEnvironmentalGRPOTrainer = PracticeTrainer
    try:
        api.main()
    finally:
        api.DistributedAsyncEnvironmentalGRPOTrainer = upstream


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("sft", "grpo"):
        raise SystemExit("Usage: python -m competition_prep.training.launch {sft,grpo} CONFIG.yaml")
    method = sys.argv.pop(1)
    if method != "sft" and os.environ.get("S960_HALO_COMPETITION") == "1":
        raise RuntimeError("The competition package qualifies the supervised training path only")
    check_sdk()
    from halo.entrypoints.script import with_distributed_teardown
    with_distributed_teardown(sft if method == "sft" else grpo)()


if __name__ == "__main__":
    main()

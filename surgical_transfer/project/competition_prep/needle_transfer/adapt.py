"""Prepare and launch matched one- and two-example image SFT from a merged component checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import os
import sys

from competition_prep.training.recipes import configs, write
from competition_prep.training.study import checkpoint_identity, new_plan

HERE = Path(__file__).resolve().parent


def prepare(out, base, dose, ranks):
    if ranks < 1 or 100 % ranks:
        raise ValueError("Choose a data-parallel world size dividing the 100 scheduled decisions")
    identity = checkpoint_identity(base)
    reference = json.loads((HERE/"cpu-batches.json").read_bytes())["processor_files"]
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json"):
        if identity["files"].get(name) != reference[name]:
            raise ValueError(f"Merged checkpoint must carry the verified Gemma processor and tokenizer: {name}")
    out = out.resolve()
    with new_plan(out) as stage:
        plan = dict(dose=dose, starting_checkpoint=identity, trainer_ranks=ranks,
                    direct_training_decisions=100 if dose else 0, optimizer_steps=100//ranks if dose else 0)
        if dose:
            folder = HERE/"doses"/str(dose)
            sft, _ = configs(out, folder, out, out)
            sft.update(model_name_or_path=identity["path"], model_revision=None, max_steps=-1,
                       num_train_epochs=1, save_strategy="epoch", dataloader_drop_last=False)
            write(stage/"sft.yaml",sft)
        write(stage/"run.json",plan)


def train():
    from datasets import Dataset
    from competition_prep.training.launch import check_sdk, update_witness
    from .batches import ActionBatch, load_rows
    check_sdk()
    from scripts.training import sft as api
    args, cfg, model, dist = api.parse_script_args(
        api.SFTScriptArguments, api.SFTConfig, api.ModelArguments, api.ParallelismArguments)
    plan = json.loads((Path(cfg.output_dir).parent/"run.json").read_bytes())
    dose = plan["dose"]
    if dose not in (1,2) or int(os.environ.get("WORLD_SIZE",1)) != plan["trainer_ranks"]:
        raise ValueError("Unexpected target dose or number of trainer ranks")
    if checkpoint_identity(Path(model.model_name_or_path)) != plan["starting_checkpoint"]:
        raise ValueError("Starting checkpoint changed after preparation")
    folder = Path(args.dataset)
    if folder.resolve() != (HERE/"doses"/str(dose)).resolve():
        raise ValueError("Expected the selected dose dataset")
    unique = load_rows(folder.parent, dose)
    rows = unique * (2 if dose == 1 else 1)
    # Arrow otherwise infers one type for the text system content and the image/text user content.
    ds = Dataset.from_dict({"decision":[json.dumps(row) for row in rows],
                            "source_index":list(range(len(unique))) * (2 if dose == 1 else 1)})
    context = api.init_training_script(args, cfg, model, dist, script_prefix="needle-tip", trainer_cls=api.DistributedSFTTrainer)
    policy = api.load_policy_model(context, cfg, model, args, vlm_run=True, attn_default="sdpa")
    api.mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = api.apply_max_length(cfg, args, policy.model, policy.tokenizer)
    processor = api.install_resolved_tokenizer(policy.processing_class, tokenizer)
    adapter = api.configure_adapter_training(args, policy.model, model, "CAUSAL_LM")
    api.apply_vision_options(args, policy.model, model, processor, is_vlm=True)
    callbacks = api.configure_balancing_and_build_callbacks(args, cfg, policy.model, context, multimodal_rows=True)
    api.disable_trl_dataset_prep(cfg)
    collate = ActionBatch(processor)

    def batch(records):
        result = collate([json.loads(row["decision"]) for row in records])
        result["source_index"] = [row["source_index"] for row in records]
        return result

    counts = Counter()
    supervised = 0

    class CountedTrainer(api.DistributedSFTTrainer):
        def compute_loss(self, model, inputs, *positional, **kwargs):
            nonlocal supervised
            indices = inputs.pop("source_index")
            if model.training:
                counts.update(int(i) for i in indices)
                supervised += int((inputs["labels"] != -100).sum().item())
            return super().compute_loss(model, inputs, *positional, **kwargs)

    trainer = CountedTrainer(
        model=policy.model, args=cfg, train_dataset=ds, processing_class=processor, peft_config=adapter,
        data_collator=batch, callbacks=[*callbacks, update_witness()],
        **api.distributed_trainer_kwargs(args,context.parallelism_config,dataset_presharded=False))
    api.run_trainer(trainer, context, method_name="needle tip-to-dot SFT")
    rank = int(os.environ.get("RANK",0))
    write(Path(cfg.output_dir)/f"direct-exposure-{rank}.json",
          dict(rank=rank, optimizer_steps=trainer.state.global_step, source_counts=counts, loss_tokens=supervised))
    if trainer.state.global_step != plan["optimizer_steps"]:
        raise RuntimeError("Actual optimizer step count differs from the dose plan")


def coverage(plan_dir):
    plan = json.loads((plan_dir/"run.json").read_bytes())
    dose, ranks = plan["dose"], plan["trainer_ranks"]
    if dose not in (1,2):
        raise ValueError("Zero examples use the unchanged component checkpoint")
    reports = [json.loads((plan_dir/"sft"/f"direct-exposure-{i}.json").read_bytes()) for i in range(ranks)]
    counts = Counter()
    for i, report in enumerate(reports):
        if report["rank"] != i or report["optimizer_steps"] != plan["optimizer_steps"]:
            raise ValueError("Incorrect optimizer-step or rank receipt")
        counts.update(report["source_counts"])
    expected = {str(i): 2 if dose == 1 else 1 for i in range(50*dose)}
    if counts != expected:
        raise ValueError("Actual forward decisions differ from the agreed example budget")
    return dict(dose=dose, decisions=sum(counts.values()), unique_decisions=len(counts),
                supervised_tokens=sum(r["loss_tokens"] for r in reports))


if __name__ == "__main__":
    if sys.argv[1:2] == ["coverage"]:
        print(json.dumps(coverage(Path(sys.argv[2])), indent=2))
    elif sys.argv[1:2] == ["train"]:
        sys.argv.pop(1)
        from halo.entrypoints.script import with_distributed_teardown
        with_distributed_teardown(train)()
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("output", type=Path)
        cli.add_argument("--base", type=Path, required=True)
        cli.add_argument("--dose", type=int, required=True, choices=[0,1,2])
        cli.add_argument("--ranks", type=int, required=True)
        args = cli.parse_args()
        prepare(args.output,args.base,args.dose,args.ranks)

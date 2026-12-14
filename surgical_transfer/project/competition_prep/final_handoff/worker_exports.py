"""Merge a verified training checkpoint or freeze the exports used by a needle panel."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from competition_prep.training.recipes import GEMMA, GEMMA_REV
from competition_prep.training.study import checkpoint_identity, digest

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "competition_prep/needle_transfer"
PROCESSING = ("chat_template.jinja", "processor_config.json", "tokenizer_config.json", "tokenizer.json")


def read(path):
    return json.loads(path.read_bytes())


def save(path, report):
    with path.open("x") as dst:
        json.dump(report, dst, indent=2)
        dst.write("\n")


def merge(plan, method, processor, halo):
    cfg = read(plan / f"{method}.yaml")
    trainer = Path(cfg["output_dir"])
    parent = cfg["model_name_or_path"]
    if parent == GEMMA:
        if cfg.get("model_revision") != GEMMA_REV:
            raise ValueError("Unexpected starting revision")
    else:
        manifest = read(plan / ("study.json" if method == "grpo" else "run.json"))
        if checkpoint_identity(Path(parent)) != manifest["starting_checkpoint"]:
            raise ValueError("Parent export changed during training")
    candidates = []
    for checkpoint in trainer.glob("checkpoint-*"):
        state = checkpoint / "trainer_state.json"
        if state.exists():
            step = read(state)["global_step"]
            if checkpoint.name == f"checkpoint-{step}":
                candidates.append((step, checkpoint))
    step, checkpoint = max(candidates)
    end = read(checkpoint / "trainer_state.json")
    if step != end["max_steps"] or step <= 0:
        raise ValueError("Latest saved checkpoint is short of its planned terminal step")
    if (plan / "run.json").is_file() and read(plan / "run.json")["optimizer_steps"] != step:
        raise ValueError("Saved step differs from the curriculum plan")
    if read(checkpoint / "adapter_config.json")["base_model_name_or_path"] != parent:
        raise ValueError("Saved adapter names a different starting model")
    out = plan / "merged"
    if out.exists():
        raise FileExistsError(out)
    expected = read(TARGET / "cpu-batches.json")["processor_files"]
    if any(digest(processor / n) != expected[n] for n in PROCESSING):
        raise ValueError("Processor source differs from the approved training input")
    argv = [sys.executable, str(halo / "scripts/after_training/merge_peft_adapters.py"),
            "--adapter_dir", str(checkpoint), "--output_dir", str(out), "--streaming"]
    if parent == GEMMA:
        argv.extend(["--base_revision", GEMMA_REV])
    subprocess.run(argv, check=True)
    # The upstream saver can serialize equivalent tokenizer settings differently.
    # This new export must serve the exact tokenizer and image settings used for training.
    previous = {}
    for name in PROCESSING:
        p = out / name
        previous[name] = digest(p) if p.is_file() else None
        if previous[name] != expected[name]:
            shutil.copyfile(processor / name, p)
    identity = checkpoint_identity(out)
    if any(identity["files"].get(n) != expected[n] for n in PROCESSING):
        raise ValueError("Export processing files did not reproduce the teaching inputs")
    save(plan / "export.json", dict(parent=parent, checkpoint=str(checkpoint), step=step,
                                     adapter_sha256=digest(checkpoint / "adapter_model.safetensors"),
                                     upstream_processing_files=previous, export=identity))


def panel_assets():
    files = [TARGET / n for n in ("criteria.py", "grip_reward.py", "grip_reward_v1.py", "heel_view.py", "evaluate.py", "poke.py", "review.py", "tip_task.py",
                                    "stock_episode.py", "receiving-grip.md", "low-dose-holdout.json",
                                    "doses/manifest.json", "doses/0/train.jsonl", "doses/1/train.jsonl",
                                    "doses/2/train.jsonl", "teaching_candidates.py", "adapt.py")]
    files += [ROOT / "competition_prep" / n for n in ("stock_needle_actor/actor.py", "stock_needle_actor/sensors.py",
                                                  "stock_needle_actor/development.py", "needle/holdout.json", "needle/measurements.py")]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def freeze(run, panel):
    from competition_prep.components.train import inputs, stage_manifest
    cells = {}
    if read(run / 'solo-psm2/run.json')['starting_checkpoint'] != read(run / 'psm1/export.json')['export']:
        raise ValueError('The common solo-arm parent must be the one-pass SFT export')
    common = read(run / "solo-psm2" / "export.json")["export"]
    pickup_hashes = set()
    for branch in ("exchange", "no-exchange"):
        block = run / branch
        pickup = run / ("pickup-" + branch)
        block_run = read(block / "run.json")
        pickup_run = read(pickup / "run.json")
        for stage, plan in ((branch, block_run), ('shared-pickup', pickup_run)):
            path, _, _ = inputs(stage, plan['trainer_ranks'])
            if plan['messages_sha256'] != digest(path) or plan['manifest_sha256'] != digest(stage_manifest(stage)):
                raise ValueError('Component checkpoint used a different training cohort')
        if (block_run["stage"] != branch or block_run["starting_checkpoint"] != common
                or block_run["unique_decisions"] != 84 or pickup_run["stage"] != "shared-pickup"
                or pickup_run["starting_checkpoint"] != read(block / "export.json")["export"]
                or pickup_run["unique_decisions"] != 254):
            raise ValueError("Component ancestry differs from the matched study")
        pickup_hashes.add(pickup_run["messages_sha256"])
        component = read(pickup / "export.json")["export"]
        for dose in ([0] if panel == "initial-zero" else [0, 1, 2]):
            plan = run / f"{branch}-dose-{dose}"
            meta = read(plan / "run.json")
            if meta["starting_checkpoint"] != component or meta["dose"] != dose:
                raise ValueError("Dose parent or dose assignment differs from the frozen component")
            assigned = component if dose == 0 else read(plan / "export.json")["export"]
            if checkpoint_identity(Path(assigned["path"])) != assigned:
                raise ValueError("Checkpoint differs from its export receipt")
            cells[f"{branch}/{dose}"] = assigned
    if len(pickup_hashes) != 1:
        raise ValueError("Branches received different pickup data")
    if panel == "dose-comparison":
        initial = read(run / "initial-zero-freeze.json")
        if any(cells[k] != v for k,v in initial["cells"].items()) or initial["assets"] != panel_assets():
            raise ValueError("Zero-dose policy or evaluation code changed between panels")
    save(run / f"{panel}-freeze.json", dict(assets=panel_assets(), cells=cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    m = sub.add_parser("merge")
    m.add_argument("plan", type=Path)
    m.add_argument("method", choices=("sft", "grpo"))
    m.add_argument("processor", type=Path)
    m.add_argument("halo", type=Path)
    f = sub.add_parser("freeze")
    f.add_argument("run", type=Path)
    f.add_argument("panel", choices=("initial-zero", "dose-comparison"))
    args = parser.parse_args()
    if args.action == "merge":
        merge(args.plan, args.method, args.processor, args.halo)
    else:
        freeze(args.run, args.panel)

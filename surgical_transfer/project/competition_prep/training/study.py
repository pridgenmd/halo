"""Prepare an isolated one-pass SFT, a timed practice job, or its continued-SFT comparison."""
import argparse
import hashlib
import json
import math
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from competition_prep.training.recipes import GEMMA, GEMMA_REV, PILOT, ROOT, check_pilot, configs, write


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def checkpoint_identity(path):
    path = path.resolve(strict=True)
    config = json.loads((path / "config.json").read_text())
    if config["model_type"] != "gemma4" or "Gemma4ForConditionalGeneration" not in config["architectures"]:
        raise ValueError("Expected a merged Gemma 4 conditional generation checkpoint")
    weight_index = path / "model.safetensors.index.json"
    if weight_index.exists():
        table = json.loads(weight_index.read_text())["weight_map"]
        weights = sorted(set(table.values()))
    else:
        weights = ["model.safetensors"]
    if not weights or any(Path(w).name != w or not w.endswith(".safetensors") for w in weights):
        raise ValueError("Invalid safetensors shard index")
    if (path / "adapter_config.json").exists():
        raise ValueError("Use a merged base-model export, not an adapter directory")
    # Tokenizer files are part of the model identity as well as its weight bytes.
    names = {"config.json", "tokenizer.json", "tokenizer_config.json", *weights}
    if weight_index.exists():
        names.add(weight_index.name)
    for name in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json", "processor_config.json"):
        if (path / name).is_file():
            names.add(name)
    return {"path": str(path), "files": {name: digest(path / name) for name in sorted(names)}}


def row_key(ids):
    # Native input rows come from Arrow and Torch; the JSON integer list has one portable spelling.
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def coverage(directory, pilot):
    check_pilot(pilot)
    return verify_coverage(directory, pilot / "train.jsonl")


def verify_coverage(directory, approved_rows):
    expected = Counter(row_key(json.loads(line)["input_ids"]) for line in approved_rows.read_text().splitlines())
    runs = [json.loads(p.read_text()) for p in sorted(directory.glob("training-rows-rank-*.json"))]
    if not runs or len({row["world_size"] for row in runs}) != 1:
        raise ValueError("Missing or inconsistent rank receipts")
    if sorted(r["rank"] for r in runs) != list(range(runs[0]["world_size"])):
        raise ValueError("Incomplete training coverage receipts")
    actual = sum((Counter(r["counts"]) for r in runs), Counter())
    if (expected - actual) or actual.keys() != expected.keys():
        raise ValueError(f"Expected all {expected.total()} approved rows and no foreign row")
    return {"approved_rows_seen": expected.total(), "actual_forward_rows": actual.total(),
            "sampler_repeats": actual.total() - expected.total(),
            "optimizer_steps": sorted({r["optimizer_steps"] for r in runs})}


@contextmanager
def new_plan(out):
    if out.exists():
        raise ValueError(f"Use a new study directory: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        yield stage
        stage.rename(out)


def prepare(args):
    out = args.output.absolute()
    pilot = args.pilot.absolute()
    check_pilot(pilot)
    metadata = {"stage": args.mode, "data": str(pilot)}
    # Only the live branch serializes the two simulator arguments.
    sft, grpo = configs(out, pilot, getattr(args, "sim_python", out), getattr(args, "native_library", out))
    with new_plan(out) as stage:
        if args.mode == "one-pass":
            sft.update(max_steps=-1, num_train_epochs=1.0, gradient_accumulation_steps=1,
                       save_strategy="epoch", dataloader_drop_last=False)
            metadata.update(base={"repository": GEMMA, "revision": GEMMA_REV}, approved_rows=585)
            write(stage / "sft.yaml", sft)
        elif args.mode == "practice":
            if args.steps < 1 or not all(p.is_file() for p in (args.sim_python, args.native_library)):
                raise ValueError("Practice needs positive steps and existing worker interpreter and library")
            if args.episode_timeout <= 0 or args.request_timeout <= 0 or args.request_timeout * 2 >= args.episode_timeout:
                raise ValueError("The episode deadline must exceed two per-request timeouts for one retry")
            identity = checkpoint_identity(args.base)
            release = args.task == "release"
            name = "release_prefixes.json" if release else "practice.json"
            records = json.loads((ROOT / "competition_prep/layouts" / name).read_text())["cases"]
            names = [f"s960-{args.task}-{r['case']}" for r in records]
            count = 6 if release else 18
            if names != [f"s960-{args.task}-P{i:02d}" for i in range(1, count + 1)]:
                raise ValueError("Unexpected practice roster")
            (stage / "prompts.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in names))
            grpo.update(model_name_or_path=identity["path"], dataset=str(out / "prompts.jsonl"),
                        max_turns=30 if release else 120, max_steps=args.steps,
                        save_steps=args.steps, eval_steps=args.steps, save_total_limit=1,
                        request_timeout=args.request_timeout, episode_timeout=args.episode_timeout,
                        rollout_max_episode_tokens=(30 if release else 120) * 128)
            metadata.update(starting_checkpoint=identity, prompts=count, task=args.task,
                            max_turns=grpo["max_turns"], optimizer_step_limit=args.steps)
            write(stage / "grpo.yaml", grpo)
        elif args.mode in ("continued-sft", "time-control"):
            live = json.loads((args.live_plan / "study.json").read_text())
            if live["stage"] != "practice":
                raise ValueError("Pair this control with a prepared live study")
            identity = checkpoint_identity(Path(live["starting_checkpoint"]["path"]))
            if identity != live["starting_checkpoint"]:
                raise ValueError("Selected live starting checkpoint changed")
            if args.sft_gpus < 1:
                raise ValueError("Specify a positive trainer GPU count")
            if args.mode == "time-control":
                steps = 3
            else:
                numbers = (args.live_gpu_seconds, args.sft_step_seconds)
                if not all(math.isfinite(v) and v > 0 for v in numbers):
                    raise ValueError("Supply positive measured GPU-seconds and step time")
                per_step = args.sft_step_seconds * args.sft_gpus
                steps = math.floor(args.live_gpu_seconds / per_step)
                if steps < 1:
                    raise ValueError("Live budget buys less than one measured SFT step")
                metadata.update(observed_live_gpu_seconds=args.live_gpu_seconds, sft_step_seconds=args.sft_step_seconds,
                                planned_sft_gpu_seconds=steps * per_step)
            matched = json.loads((args.live_plan / "grpo.yaml").read_text())
            sft.update(model_name_or_path=identity["path"], max_steps=steps, save_steps=steps, save_total_limit=1,
                       learning_rate=matched["learning_rate"], gradient_accumulation_steps=matched["gradient_accumulation_steps"])
            del sft["model_revision"]
            metadata.update(starting_checkpoint=identity, paired_plan=str(args.live_plan.resolve()),
                            paired_plan_sha256=digest(args.live_plan / "study.json"),
                            trainer_gpus=args.sft_gpus, optimizer_step_limit=steps)
            write(stage / "sft.yaml", sft)
        write(stage / "study.json", metadata)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="mode", required=True)
    for mode in ("one-pass", "practice", "continued-sft", "time-control", "coverage", "verify-base"):
        p = options.add_parser(mode)
        p.add_argument("output", type=Path, help="New study directory, or the existing run for verification")
        p.add_argument("--pilot", type=Path, default=PILOT)
        if mode == "practice":
            p.add_argument("--task", choices=("release", "ordinary"), required=True)
            p.add_argument("--episode-timeout", type=int, default=1200)
            p.add_argument("--request-timeout", type=int, default=120)
            p.add_argument("--steps", type=int, required=True)
            p.add_argument("--base", type=Path, required=True)
            p.add_argument("--sim-python", type=Path, required=True)
            p.add_argument("--native-library", type=Path, required=True)
        if mode in ("continued-sft", "time-control"):
            p.add_argument("--sft-gpus", type=int, required=True)
            p.add_argument("--live-plan", type=Path, required=True)
        if mode == "continued-sft":
            p.add_argument("--live-gpu-seconds", type=float, required=True)
            p.add_argument("--sft-step-seconds", type=float, required=True)
    args = parser.parse_args()
    if args.mode == "coverage":
        print(json.dumps(coverage(args.output, args.pilot), indent=2))
    elif args.mode == "verify-base":
        study = json.loads((args.output / "study.json").read_text())
        identity = study["starting_checkpoint"]
        if checkpoint_identity(Path(identity["path"])) != identity:
            raise ValueError("Study checkpoint changed")
        print("Pinned merged checkpoint matches")
    else:
        print(prepare(args))


if __name__ == "__main__":
    main()

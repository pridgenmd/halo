"""Check a materialized Halo configuration against the five-stage release recipe."""
import argparse
import json
from pathlib import Path

import sys

from data import HERE, PROJECT, digest
sys.path.insert(0, str(PROJECT))
from competition_prep.training.recipes import GEMMA, GEMMA_REV, check_pilot, PILOT
from competition_prep.training.study import checkpoint_identity, coverage as pilot_coverage
from competition_prep.training.check import check_update
from competition_prep.components import train as components
from competition_prep.bidirectional_blocks import run as solo
from competition_prep.needle_transfer import adapt, review


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def portable(config, project, run):
    result = config.copy()
    for key in ("model_name_or_path","dataset","output_dir"):
        path = Path(result[key])
        if path.is_absolute():
            for base, label in ((run, "{RUN}"),(project, "{PROJECT}")):
                if path.is_relative_to(base):
                    result[key] = str(Path(label)/path.relative_to(base))
                    break
            else:
                raise ValueError(f"Unrecognized {key} path")
    return result


def check(run, stage):
    config = json.loads((run/stage/"sft.yaml").read_bytes())
    expected = json.loads((HERE/"recipe.json").read_bytes())["stages"][stage]
    if portable(config, PROJECT, run) != expected:
        raise ValueError(f"{stage} Halo config differs from release recipe")


def verified_chain(base, run, stages):
    protocol = read(HERE/"protocol.json")
    pin = read(HERE/"base-weights.json")
    first = checkpoint_identity(base)
    require({k:v for k,v in first["files"].items() if k.endswith(".safetensors")} == pin["weights"]
            and (GEMMA, GEMMA_REV) == (pin["repository"], pin["revision"]), "Original Gemma shards differ")
    for fn, expected in read(PROJECT/"competition_prep/needle_transfer/cpu-batches.json")["processor_files"].items():
        require(first["files"].get(fn) == expected, f"Original Gemma processor differs: {fn}")
    parent = None
    chain = []
    check_pilot(PILOT)
    for name in stages:
        folder = run/name
        check(run.resolve(), name)
        export = read(folder/"export.json")
        cfg = read(folder/"sft.yaml")
        require(cfg["seed"] == protocol["training_seed"], "Training seed differs")
        evidence = check_update(folder/"sft")
        require(evidence["rank_count"] == protocol["training_ranks"], "Training rank count differs")
        if parent is None:
            require(name == "psm1" and (export["parent"], cfg["model_revision"]) == (GEMMA, GEMMA_REV)
                    and read(folder/"study.json")["stage"] == "one-pass", "First ancestor differs")
            coverage = pilot_coverage(folder/"sft", PILOT)
        else:
            plan = read(folder/"run.json")
            require(plan["starting_checkpoint"] == parent and export["parent"] == parent["path"],
                    "Checkpoint ancestry differs")
            if name == "solo-psm2":
                require(plan["stage"] == name and plan["messages_sha256"] ==
                        digest(PROJECT/"competition_prep/bidirectional_blocks/solo-psm2/messages.jsonl"), "Solo cohort differs")
                coverage = components.coverage(folder, solo.validate)
            elif name == "exchange-dose-2":
                require(plan["dose"] == 2, "Target dose differs")
                coverage = adapt.coverage(folder)
            else:
                stage = {"exchange":"exchange","pickup-exchange":"shared-pickup"}[name]
                require(plan["stage"] == stage, "Wrong curriculum branch")
                coverage = components.coverage(folder)
        require(read(folder/"update.json") == evidence and read(folder/"coverage.json") == coverage,
                "Saved exposure or update receipt differs")
        require(cfg["model_name_or_path"] == export["parent"], "Config names a different parent")
        parent = export["export"]
        chain.append(dict(stage=name, step=export["step"], adapter_sha256=export["adapter_sha256"],
                          coverage=coverage, update=evidence, files=parent["files"]))
    require(parent == checkpoint_identity(run/stages[-1]/"merged"), "Terminal export changed")
    return first["files"], parent, chain



def pickup_prefix(base, run):
    stages = read(HERE/"protocol.json")["candidate"]
    require(stages[-2:] == ["pickup-exchange", "exchange-dose-2"], "Expected the frozen five-stage curriculum")
    original, pickup, chain = verified_chain(base, run, stages[:-1])
    return {"base": original, "pickup": pickup, "stages": chain,
            "recipe_sha256": digest(HERE/"recipe.json"), "data_lock_sha256": digest(HERE/"data-lock.json")}


def verify_zero_completion(run, pickup):
    frozen = read(run/"initial-zero-freeze.json")["cells"]
    require(frozen["exchange/0"] == pickup, "Zero-dose exchange parent differs from the core pickup export")
    require(frozen["no-exchange/0"] == read(run/"pickup-no-exchange/export.json")["export"],
            "Zero-dose control parent differs from the matched control export")
    roster = review.schedule("initial-zero")
    key = read(run/"packet-initial-zero/private-key.json")
    require(sorted(r["path"] for r in key) == sorted(r["path"] for r in roster),
            "Both zero-dose cells must have complete blinded packets before matched continuation")
    review.before_dose_fit(run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("stage")
    cli.add_argument("--base", type=Path)
    args = cli.parse_args()
    run = args.run.resolve(strict=True)
    if args.stage in ("save-prefix", "check-prefix", "check-zero"):
        if args.base is None:
            cli.error("Provide --base with the original pinned Gemma weights")
        current = pickup_prefix(args.base, run)
        path = run / "pickup-prefix.json"
        if args.stage == "save-prefix":
            with path.open("x") as output:
                json.dump(current, output, indent=2)
                output.write("\n")
        else:
            require(read(path) == current, "Saved pickup prefix changed")
            if args.stage == "check-zero":
                verify_zero_completion(run, current["pickup"])
    else:
        check(run, args.stage)

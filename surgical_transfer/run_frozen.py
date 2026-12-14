"""Run an existing Halo judge on pinned local weights or a released pair of adapters."""

import argparse
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from time import monotonic

import judge
import results
import yaml
from data import HERE, digest
from resources_local import cache_root, materialize, prepare_source
from startup.provision import provision

PIN = "d21183099c5fb7eee07c5fe8c6c976db73ba1c05bfb5f75d96432383b9cffe84"
ADAPTERS = ("sft", "preference")


def verify_adapters(folder, frozen):
    for name, stage in zip(ADAPTERS, frozen["stages"], strict=True):
        for file, key in [
            ("adapter_config.json", "config_sha256"),
            ("adapter_model.safetensors", "adapter_sha256"),
        ]:
            if digest(folder / name / file) != stage[key]:
                raise ValueError("Adapter mismatch")
        if digest(HERE / "configs" / stage["config"]) != stage["training_config_sha256"]:
            raise ValueError("Training provenance mismatch")


def adapter_source(local):
    if local:
        return Path(local).resolve(strict=True)

    manifest = yaml.safe_load((HERE.parent / "competition/submission.yaml").read_text())
    ref = judge.PUBLIC_MODEL_URL.fullmatch(manifest["finetune"]["checkpoint"])
    if not ref:
        raise ValueError("No public adapter revision. Set ADAPTER_ROOT to the local two-adapter bundle.")
    snapshot_download = import_module("huggingface_hub").snapshot_download

    return Path(
        snapshot_download(
            ref[1],
            revision=ref[2],
            token=False,
            allow_patterns=[f"{n}/adapter_{s}" for n in ADAPTERS for s in ("config.json", "model.safetensors")],
        )
    )


def cached_base():
    snapshot_download = import_module("huggingface_hub").snapshot_download

    pin = judge.read(HERE / "base-weights.json")
    # The stock Halo streaming merger expects a complete base snapshot cache.
    return Path(snapshot_download(pin["repository"], revision=pin["revision"], token=False))


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pair", "score", "preflight", "prepare", "check-adapters"))
    parser.add_argument("--model", choices=("base", "trained"))
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int)
    group.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.mode == "score":
        if not args.model or (args.seed is None and not args.development):
            parser.error("score requires --model and exactly one of --seed or --development")
        if args.seed is not None and not 0 <= args.seed <= 2**32 - 4:
            parser.error("Bad seed")
    elif args.model or args.seed is not None or args.development:
        parser.error("Only score takes model, seed and development options")
    if args.mode in ("prepare", "preflight", "check-adapters") and args.output:
        parser.error("--output is only for scoring")
    if sys.flags.optimize or os.getenv("HALO_JUDGE_BOOTSTRAPPED") != "1" or os.getenv("HF_TOKEN"):
        parser.error("Use bash surgical_transfer/run_frozen.sh with assertions enabled")
    freeze = HERE / "freeze.json"
    if digest(freeze) != PIN:
        raise ValueError("Freeze mismatch")
    frozen = judge.read(freeze)
    results.check_freeze(frozen)
    adapters = os.getenv("ADAPTER_ROOT")
    if args.mode == "check-adapters":
        if not adapters:
            parser.error("check-adapters requires ADAPTER_ROOT")
        verify_adapters(Path(adapters), frozen)
        sys.stdout.write("Verified both adapters and their original training configs.\n")
        return
    overlay = provision(PIN)
    cmd = [sys.executable, "-B", str(HERE / "judge.py")]
    # The frozen judge can fetch SurRoL when no mirror is supplied. Prevent that at scoring.
    source = ["--surrol-source", str(prepare_source(PIN))]
    scoring_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if overlay is not None:
        scoring_env["PYTHONPATH"] = os.pathsep.join([str(overlay), scoring_env.get("PYTHONPATH", "")]).rstrip(
            os.pathsep
        )
    receipt = subprocess.check_output(cmd + ["preflight"] + source, text=True, env=scoring_env)
    d1 = json.loads(receipt.splitlines()[-1])
    if (
        d1["reserved_attempts"] != 0
        or d1["scope_png_bytes"] != 11046
        or d1["development_layout"] != "32736be7bf958d6ab144223894ac6c46e3823273c09ef352b82289091750b766"
    ):
        raise ValueError("Unexpected development preflight")
    sys.stderr.write(f"Simulator, source and development preflight took {monotonic() - started:.2f}s" + "\n")
    if args.mode == "preflight":
        sys.stdout.write(receipt.strip() + "\n")
        return
    if args.mode != "prepare":
        output = judge.output_directory(args.output)
        if output.exists():
            raise FileExistsError(output)
    both = args.mode in ("pair", "prepare")
    base = Path(os.environ["BASE_WEIGHTS"]).resolve(strict=True) if os.getenv("BASE_WEIGHTS") else None
    trained = Path(os.environ["TRAINED_WEIGHTS"]).resolve(strict=True) if os.getenv("TRAINED_WEIGHTS") else None
    if (both or args.model == "trained") and trained is None:
        staged = cache_root(PIN) / "candidate"
        if staged.exists():
            # Score and prepare verify below. Pair verifies both before the first start in judge.py.
            trained = staged
        else:
            bundle = adapter_source(adapters)
            verify_adapters(bundle, frozen)
            base = cached_base()
            trained = materialize(PIN, frozen, bundle, base)
    if (both or args.model == "base") and base is None:
        base = cached_base()
    if args.mode == "prepare":
        # Exercise the same retrieval and reconstruction without opening any scoring schedule.
        for name, folder in (("base", base), ("trained", trained)):
            judge.verified_checkpoint(str(folder), frozen[name])
        sys.stdout.write(
            json.dumps(
                {
                    "development_layout": d1["development_layout"],
                    "freeze": PIN,
                    "reserved_attempts": 0,
                    "inference": False,
                    "verified_models": ["base", "trained"],
                    "setup_seconds": round(monotonic() - started, 3),
                }
            )
            + "\n"
        )
        return
    if args.mode == "pair":
        selection = ["--base", base, "--trained", trained, "--freeze", freeze]
    else:
        model = trained if args.model == "trained" else base
        judge.verified_checkpoint(str(model), frozen[args.model])
        selection = ["--model", model] + (["--development"] if args.development else ["--seed", str(args.seed)])
    sys.stderr.write(f"Setup through weight resolution took {monotonic() - started:.2f}s before scoring" + "\n")
    subprocess.run(cmd + [args.mode, "--output", output] + source + selection, check=True, env=scoring_env)


if __name__ == "__main__":
    main()

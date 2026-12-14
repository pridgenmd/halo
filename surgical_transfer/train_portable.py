"""Relocate the frozen training recipe to a new job directory. Default mode is planning only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from data import HERE, digest
from run_frozen import PIN, cached_base

ROOT = HERE.parent


def plan(dataset, out):
    if digest(HERE / "freeze.json") != PIN:
        raise ValueError("Incorrect recipe freeze")
    frozen = json.loads((HERE / "freeze.json").read_bytes())
    dataset = dataset.resolve(strict=True)
    out = out.resolve()
    if out.exists() or out.is_relative_to(dataset) or out.is_relative_to(ROOT):
        raise ValueError("Use a new job directory outside the checkout and inputs")
    files = json.loads((HERE / "data_generation/input_audit.json").read_bytes())["files"]
    selected = {k: v for k, v in files.items() if k.startswith(("shards/", "datasets/v12_3_stage3c_smpo_arrow/"))}
    if len(selected) != 23 or any(digest(dataset / k) != v["sha256"] for k,v in selected.items()):
        raise ValueError("Training archive hash mismatch")
    configs = []
    for stage in frozen["stages"]:
        src = HERE / "configs" / stage["config"]
        if digest(src) != stage["training_config_sha256"]:
            raise ValueError("Training config mismatch")
        configs.append(yaml.safe_load(src.read_bytes()))
    sft, pref = configs
    parent = out / "merged_parent"
    sft.update(dataset=str(out / "sft_arrow"), output_dir=str(out / "sft"))
    pref.update(dataset=str(dataset / "datasets/v12_3_stage3c_smpo_arrow"),
                output_dir=str(out / "smpo"), model_name_or_path=str(parent))
    out.mkdir(mode=0o700, parents=True)
    for cfg, name in zip(configs, ["sft.yaml","smpo.yaml"], strict=True):
        if not (ROOT / cfg["chat_template"]).is_file() or cfg["report_to"] != "none":
            raise ValueError("Missing template or unexpected logging destination")
        text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        if yaml.safe_load(text) != cfg:
            raise ValueError("Training config round-trip mismatch")
        (out / name).write_text(text)
    py = sys.executable
    return [
        [py, "-B", HERE / "audit_dataset.py", dataset],
        [py, "-B", HERE / "data_generation/prepare_sft.py", "--shards", dataset / "shards", "--output", out / "sft_arrow"],
        [py, "-u", ROOT / "scripts/training/sft.py", out / "sft.yaml"],
        [py, "-u", ROOT / "scripts/after_training/merge_peft_adapters.py", "--streaming",
         "--adapter_dir", out / "sft/checkpoint-1292", "--output_dir", parent, "--base_revision", sft["model_revision"]],
        [py, "-u", ROOT / "scripts/training/preference/smpo.py", out / "smpo.yaml"],
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--train", action="store_true", help="Actually retrain both stages on a provisioned GPU")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Assertions are required")
    commands = plan(args.data,args.out)
    for cmd in commands:
        if not Path(cmd[2]).is_file():
            raise FileNotFoundError(cmd[2])
    (args.out / "commands.json").write_text(json.dumps(commands, default=str, indent=2))
    if not args.train:
        return
    for key in ("HF_TOKEN","HF_TOKEN_PATH","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(key,None)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONPATH=str(ROOT)+os.pathsep+os.getenv("PYTHONPATH",""), TOKENIZERS_PARALLELISM="false")
    base = cached_base()
    for i, cmd in enumerate(commands):
        subprocess.run(cmd, check=True, cwd=ROOT)
        if i == 3:
            for file in ("chat_template.jinja","processor_config.json","tokenizer.json","tokenizer_config.json"):
                shutil.copyfile(base / file, args.out / "merged_parent" / file)
    if not (args.out / "smpo/checkpoint-55/adapter_model.safetensors").is_file():
        raise RuntimeError("Missing selected checkpoint")


if __name__ == "__main__":
    main()

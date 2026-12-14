"""Score the frozen task using the judge image's Python, Torch and Transformers."""
import argparse
import base64
from contextlib import contextmanager
from importlib import import_module, metadata
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic
from urllib.request import urlopen

from data import HERE, PROJECT, digest

SIM_MODULES = ("numpy", "PIL", "scipy", "pandas", "gym", "pybullet", "pybullet_data",
               "roboticstoolbox", "cv2")
MODEL_MODULES = ("torch", "transformers", "accelerate", "huggingface_hub", "yaml")
PINS = {"pybullet": "3.2.7", "gym": "0.26.2", "roboticstoolbox-python": "1.4.4"}
PROCESSOR_FILES = ("chat_template.jinja", "processor_config.json", "tokenizer_config.json", "tokenizer.json")
PUBLIC_MODEL = re.compile(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", re.ASCII)
PUBLIC_MODEL_URL = re.compile(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/tree/([0-9a-f]{40})", re.ASCII)


def read(path):
    return json.loads(path.read_bytes())


def runtime_info(sim_only=False):
    failures = {}
    for module in SIM_MODULES + (() if sim_only else MODEL_MODULES):
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            failures[module] = str(exc)
    if failures:
        detail = ", ".join(f"{name}: {error}" for name, error in failures.items())
        raise RuntimeError(f"Preinstalled judge runtime is incomplete: {detail}")
    pybullet = import_module("pybullet")
    if not pybullet.isNumpyEnabled():
        raise RuntimeError("PyBullet must support the NumPy camera interface")
    versions = {}
    for package, expected in PINS.items():
        version = metadata.version(package)
        if version != expected:
            raise RuntimeError(f"{package} must be {expected} for this simulator protocol; found {version}")
        versions[package] = version
    for package in ("numpy", "pillow", "scipy", "pandas", "opencv-python", "opencv-python-headless",
                    "torch", "transformers", "accelerate", "huggingface-hub"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return {"python": sys.version.split()[0], "packages": versions}


def stage_surrol(sibling, lock, source):
    if source is None and Path("/opt/surgical-sim/surrol_upstream").is_dir():
        source = Path("/opt/surgical-sim/surrol_upstream")
    pin = lock["surrol_source_pin"]
    files = {}
    for item in lock["files"]:
        name = Path(item["path"]).relative_to(sibling.name)
        if name == Path("scene.py"):
            if digest(sibling/name) != item["sha256"]:
                raise ValueError("Packaged simulator entrypoint differs from its original")
        else:
            files[name.relative_to("upstream")] = item["sha256"]
    if source is not None:
        for name, expected in files.items():
            target = sibling/"upstream"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/name, target)
            if digest(target) != expected:
                raise ValueError(f"SurRoL source changed at {name}")
        return
    archive = sibling/"surrol.tar.gz"
    url = f"https://codeload.github.com/med-air/SurRoL/tar.gz/{pin}"
    with urlopen(url, timeout=120) as response, archive.open("xb") as out:
        shutil.copyfileobj(response, out)
    with tarfile.open(archive, "r:gz") as tar:
        for name, expected in files.items():
            member = tar.getmember(f"SurRoL-{pin}/{name.as_posix()}")
            if not member.isfile():
                raise ValueError(f"Expected a regular source file at {name}")
            target = sibling/"upstream"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
            if digest(target) != expected:
                raise ValueError(f"SurRoL source changed at {name}")
    archive.unlink()


@contextmanager
def simulator(source=None):
    # Match the established simulator layout in scratch, outside the submitted checkout.
    with TemporaryDirectory(prefix="halo-surgical-sim-") as scratch:
        scratch = Path(scratch)
        staged = scratch/"project"
        shutil.copytree(PROJECT, staged, ignore=shutil.ignore_patterns("__pycache__", "*.jsonl"))
        sibling = scratch/"surgical_needle_regrasp"
        original = HERE/sibling.name
        for name in ("scene.py", "paired_grip/rubric.py"):
            target = sibling/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original/name, target)
        stage_surrol(sibling, read(staged/"competition_prep/runtime/files.json"), source)
        sys.path.insert(0, str(staged))
        try:
            yield
        finally:
            sys.path.remove(str(staged))


def resolve_model(reference):
    if reference == "base":
        pin = read(HERE/"base-weights.json")
        reference = f"{pin['repository']}@{pin['revision']}"
    if reference == "trained":
        import yaml

        manifest = yaml.safe_load((HERE.parent/"competition/submission.yaml").read_text())
        match = PUBLIC_MODEL_URL.fullmatch(manifest["finetune"]["checkpoint"])
        if not match:
            raise ValueError("Set finetune.checkpoint to the public Hugging Face model URL at its full commit")
        reference = "@".join(match.groups())
    match = PUBLIC_MODEL.fullmatch(reference)
    if match:
        from huggingface_hub import snapshot_download

        repository, revision = match.groups()
        return Path(snapshot_download(repository, revision=revision, token=False,
                    allow_patterns=["*.safetensors", "*.json", "*.jinja"]))
    model = Path(reference)
    if not model.is_dir():
        raise ValueError("Use base, trained, a public Hugging Face owner/model@commit, or a local checkpoint directory")
    return model.resolve()


def inputs_for(processor, request):
    from PIL import Image

    png_url = request["messages"][1]["content"][1]["image_url"]["url"]
    prefix = "data:image/png;base64,"
    if not png_url.startswith(prefix):
        raise ValueError("The policy requires an inline PNG scope image")
    with Image.open(BytesIO(base64.b64decode(png_url[len(prefix):], validate=True))) as image:
        pixels = image.convert("RGB")
    # Use the identical template and image expansion as the audited training collator.
    prompt = processor.tokenizer.apply_chat_template(
        request["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = processor(text=[prompt], images=[[pixels]], add_special_tokens=False, return_tensors="pt")
    ids = batch["input_ids"]
    if (ids.shape[1] + request["max_tokens"] > 4096 or "pixel_values" not in batch
            or not (ids == processor.image_token_id).any()):
        raise ValueError("The encoded scope input is missing an image or exceeds the context budget")
    return batch


def action_response(tokenizer, model, tokens, stop_ids):
    complete = bool(tokens) and tokens[-1] in stop_ids
    content = tokens[:-1] if complete else tokens
    # Keep special tokens so an unsolicited reasoning channel cannot turn into a valid action.
    text = tokenizer.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {"model": model, "choices": [{"finish_reason": "stop" if complete else "length",
                                        "message": {"role": "assistant", "content": text}}]}


def generate(model, processor, request, stop_ids):
    import torch

    batch = inputs_for(processor, request).to(model.device)
    width = batch["input_ids"].shape[1]
    with torch.inference_mode():
        answer = model.generate(**batch, do_sample=False, max_new_tokens=request["max_tokens"],
                                eos_token_id=sorted(stop_ids), return_dict_in_generate=False)
    return action_response(processor.tokenizer, request["model"], answer[0, width:].tolist(), stop_ids)


def gpu_inventory(torch):
    if not torch.cuda.is_available() or not 1 <= torch.cuda.device_count() <= 8:
        raise RuntimeError("Expose one to eight CUDA GPUs on the judge node")
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    names = {device.name for device in devices}
    match = re.search(r"RTX\s+(?:PRO\s+6000|6000\s+PRO)|\b(?:H100|H200|B200|B300)\b",
                      devices[0].name.upper())
    if len(names) != 1 or not match:
        raise RuntimeError(f"Expected one supported Halo GPU type, found {sorted(names)}")
    hardware = "RTX 6000 PRO" if match[0].startswith("RTX") else match[0]
    return {"hardware": hardware, "devices": [dict(index=i, name=d.name, memory=d.total_memory,
            uuid=str(getattr(d, "uuid", ""))) for i, d in enumerate(devices)]}


@contextmanager
def loaded_model(path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map="balanced" if torch.cuda.device_count() > 1 else {"": 0}, attn_implementation="sdpa")
    try:
        placement = {str(parameter.device) for parameter in model.parameters()}
        expected = {f"cuda:{i}" for i in range(torch.cuda.device_count())}
        if placement != expected:
            raise RuntimeError(f"Expected Gemma on {sorted(expected)}, found {sorted(placement)}")
        model.eval()
        eos = model.generation_config.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos])
        stop_ids.discard(None)
        stop_ids.add(processor.tokenizer.convert_tokens_to_ids("<turn|>"))

        yield model, processor, stop_ids
    finally:
        del model
        torch.cuda.empty_cache()


@contextmanager
def inference(path):
    with loaded_model(path) as (model, processor, stop_ids):
        def send(body):
            request = json.loads(body)
            if request["model"] != str(path) or request["temperature"] != 0:
                raise ValueError("Model identity or sampling differs from the paired protocol")
            return generate(model, processor, request, stop_ids)

        yield send


def verified_checkpoint(reference, expected=None):
    from competition_prep.training.study import checkpoint_identity

    model = resolve_model(reference)
    identity = checkpoint_identity(model)
    files = identity["files"]
    original = read(HERE/"base-weights.json")["weights"]
    processor = read(PROJECT/"competition_prep/needle_transfer/cpu-batches.json")["processor_files"]
    accepted_templates = {processor["chat_template.jinja"]}
    nothink_tmpl = HERE / "autonomous/gemma4-vlm-nothink.jinja"
    if nothink_tmpl.is_file():
        accepted_templates.add(digest(nothink_tmpl))
    for name in PROCESSOR_FILES:
        actual = files.get(name)
        if name == "chat_template.jinja":
            if actual not in accepted_templates:
                raise ValueError("Checkpoint chat_template.jinja differs from the training contract")
        elif actual != processor[name]:
            raise ValueError("Checkpoint image processor or tokenizer differs from the training contract")
    if reference == "base" and {k: v for k, v in files.items() if k.endswith(".safetensors")} != original:
        raise ValueError("Original Gemma weights differ from their pin")
    if expected is not None and files != expected:
        raise ValueError("Checkpoint files differ from the frozen run")
    return identity


def score(folder, identity, schedule, *, protocol=None, surrol_source=None):
    from competition_prep.needle_transfer.submission_eval import evaluation_assets
    from autonomous.evaluator import score_schedule

    proto_cfg = protocol or read(HERE / "protocol.json")
    report = score_schedule(
        identity["path"],
        schedule,
        folder,
        replan_every=int(proto_cfg.get("replan_every", 5)),
        late_replan_every=proto_cfg.get("late_replan_every"),
        late_replan_start=int(proto_cfg.get("late_replan_start", 30)),
        window_replan_every=proto_cfg.get("window_replan_every"),
        window_replan_start=int(proto_cfg.get("window_replan_start", 11)),
        window_replan_end=int(proto_cfg.get("window_replan_end", 24)),
        stereo=bool(proto_cfg.get("stereo", True)),
        stereo_v2=bool(proto_cfg.get("stereo_v2", False)),
        stereo_v3=bool(proto_cfg.get("stereo_v3", False)),
        identity=identity,
        surrol_source=surrol_source,
    )
    proto_record = {
        "task_id": proto_cfg["task_id"],
        "model": identity["path"],
        "checkpoint": identity,
        "assets": evaluation_assets(make_film=False),
        "schedule": {str(k): list(v) for k, v in schedule.items()},
        "temperature": proto_cfg["temperature"],
        "primary": proto_cfg["primary"],
        "secondary": proto_cfg["secondary"],
        "actions_per_episode": proto_cfg["actions_per_episode"],
        "stereo": bool(proto_cfg.get("stereo", True)),
        "stereo_v2": bool(proto_cfg.get("stereo_v2", False)),
        "stereo_v3": bool(proto_cfg.get("stereo_v3", False)),
        "replan_every": int(proto_cfg.get("replan_every", 5)),
        "window_replan_every": proto_cfg.get("window_replan_every"),
        "window_replan_start": proto_cfg.get("window_replan_start") if proto_cfg.get("window_replan_every") is not None else None,
        "window_replan_end": proto_cfg.get("window_replan_end") if proto_cfg.get("window_replan_every") is not None else None,
        "late_replan_every": proto_cfg.get("late_replan_every"),
        "late_replan_start": proto_cfg.get("late_replan_start") if proto_cfg.get("late_replan_every") is not None else None,
        "make_film": False,
    }
    (folder / "protocol.json").write_text(json.dumps(proto_record, indent=2) + "\n", encoding="utf-8")
    report["protocol"] = proto_record
    (folder / "score.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def output_directory(output):
    if output is None:
        return Path(mkdtemp(prefix="halo-surgical-score-"))/"run"
    target = output.resolve()
    if target.is_relative_to(HERE.parent):
        raise ValueError("Write evaluation outputs outside the submission checkout")
    return target


def seed_group(seed, count, declared):
    if not 0 <= seed <= 2**32 - count:
        raise ValueError("The entire layout group must fit in unsigned 32-bit simulator seeds")
    layouts = tuple(range(seed, seed + count))
    if seed in declared and layouts != declared[seed]:
        raise ValueError("Declared group differs from the frozen competition schedule")
    return {seed: layouts}


def _ensure_sim_runtime():
    """If launched in a clean Halo container without pre-activated pybullet, reuse or bootstrap scratch sim venv."""
    if importlib.util.find_spec("pybullet") is not None or os.environ.get("HALO_JUDGE_BOOTSTRAPPED") == "1":
        return
    scratch_root = Path(os.environ.get("HALO_SCRATCH") or "/tmp")
    candidates = [
        Path("/opt/surgical-sim/runtime/bin/python"),
        scratch_root / "halo-judge-sim/runtime/bin/python",
    ]
    for py in candidates:
        if py.is_file():
            env = dict(os.environ, HALO_JUDGE_BOOTSTRAPPED="1")
            os.execve(str(py), [str(py), "-B", *sys.argv], env)
    target_dir = scratch_root / "halo-judge-sim"
    build_dir = scratch_root / f"halo-judge-sim-build-{os.getpid()}"
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    subprocess.run(["bash", str(HERE / "prepare_judge.sh"), str(build_dir)], check=True)
    if not target_dir.exists():
        try:
            os.replace(build_dir, target_dir)
        except OSError:
            pass
    final_py = (target_dir / "runtime/bin/python") if (target_dir / "runtime/bin/python").is_file() else (build_dir / "runtime/bin/python")
    env = dict(os.environ, HALO_JUDGE_BOOTSTRAPPED="1")
    os.execve(str(final_py), [str(final_py), "-B", *sys.argv], env)


def main():
    _ensure_sim_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "score", "pair"):
        command = sub.add_parser(name)
        command.add_argument("--surrol-source", type=Path, help="Optional local mirror of the pinned source")
        if name == "preflight":
            command.add_argument("--sim-only", action="store_true")
        else:
            command.add_argument("--output", type=Path)
    sub.choices["score"].add_argument("--model", required=True)
    choice = sub.choices["score"].add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, help="First layout of a four-layout group, including fresh judge-selected groups")
    choice.add_argument("--development", action="store_true", help="Score only the known D1 development layout")
    sub.choices["pair"].add_argument("--base", default="base", help="Optional local copy of the pinned original Gemma")
    sub.choices["pair"].add_argument("--trained", default="trained", help="Explicit local checkpoint, or public trained model")
    sub.choices["pair"].add_argument("--freeze", type=Path, help="Local training ancestry and weights receipt")
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with TemporaryDirectory(prefix="halo-surgical-mpl-") as mpl:
        os.environ.setdefault("MPLCONFIGDIR", mpl)
        run(args, parser)


def run(args, parser):
    if args.command == "pair":
        freeze = args.freeze or HERE/"freeze.json"
        if not freeze.is_file():
            parser.error("The paired evaluation requires the candidate's freeze.json before opening any layouts")
        frozen = read(freeze)
    info = runtime_info(getattr(args, "sim_only", False))
    with simulator(args.surrol_source):
        from competition_prep.needle_transfer import evaluate, submission_eval as scoring

        evaluate.dev.verify_sources()
        protocol = read(HERE/"protocol.json")
        if (list(scoring.SCHEDULE) != protocol["evaluation_seeds"]
                or any(len(layouts) != protocol["starts_per_seed"] for layouts in scoring.SCHEDULE.values())):
            raise ValueError("The evaluator schedule differs from protocol.json")
        if args.command == "preflight":
            with evaluate.world(evaluate.FAMILIES["D1"]) as (env, obs):
                image, _ = evaluate.actor.observe(env, 1)
            print(json.dumps({"runtime": info, "development_layout": evaluate.layout_hash(obs),
                              "scope_png_bytes": len(image), "reserved_attempts": 0}))
            return
        import torch

        output = output_directory(args.output)
        inventory = gpu_inventory(torch)
        if args.command == "score":
            schedule = scoring.SCHEDULE
            if args.seed is not None:
                schedule = seed_group(args.seed, protocol["starts_per_seed"], scoring.SCHEDULE)
            if args.development:
                seed = evaluate.FAMILIES["D1"]
                schedule = {seed: (seed,)}
            report = score(output, verified_checkpoint(args.model), schedule,
                           protocol=protocol, surrol_source=args.surrol_source)["results"]
        else:
            from autonomous.evaluator import compare_paired_reports
            from results import check_freeze

            check_freeze(frozen)
            # Both checkpoint downloads and identity checks must succeed before the first attempt.
            started = monotonic()
            trained_identity = verified_checkpoint(args.trained, frozen["trained"])
            base_identity = verified_checkpoint(args.base, frozen["base"])
            output.mkdir(parents=True)
            scoring.write(output/"freeze.json", frozen)
            scoring.write(output/"runtime.json", info | inventory | {"backend": "transformers"})
            baseline = score(output/"base/evaluation", base_identity, scoring.SCHEDULE,
                             protocol=protocol, surrol_source=args.surrol_source)
            trained = score(output/"trained/evaluation", trained_identity, scoring.SCHEDULE,
                            protocol=protocol, surrol_source=args.surrol_source)
            elapsed = max(1, round(monotonic() - started))
            (output/"elapsed-seconds.txt").write_text(f"{elapsed}\n")
            report = compare_paired_reports(
                baseline,
                trained,
                primary_metric=protocol["primary"],
                secondary_metric=protocol["secondary"],
            )
            scoring.write(output/"comparison.json", report)
        print(json.dumps({"output": str(output), "runtime": inventory, "results": report}, indent=2))


if __name__ == "__main__":
    main()

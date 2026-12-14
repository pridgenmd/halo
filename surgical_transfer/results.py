"""Freeze the intended autonomous stereo-v1 model pair, verify first-attempt receipts, and populate measured fields."""
import argparse
import json
from pathlib import Path
import sys

from data import HERE, PROJECT, digest
from recipe import read, require
sys.path.insert(0, str(PROJECT))
from competition_prep.training.study import checkpoint_identity
from competition_prep.needle_transfer import submission_eval as scoring
from autonomous.evaluator import compare_paired_reports, summarize_outcomes

METRICS = ("physical_handoff", "tip_to_dot_without_regrasp", "surgeon_predicted_keep", "joint_usable_grip_and_poke")
CODE_PINS = (
    ("protocol_sha256", "protocol.json"),
    ("judge_sha256", "judge.py"),
    ("evaluator_sha256", "autonomous/evaluator.py"),
    ("codec_sha256", "autonomous/codec.py"),
    ("stereo_sensors_sha256", "autonomous/stereo_sensors.py"),
)


def write_new(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def assets_now():
    return scoring.evaluation_assets(make_film=False)


def check_freeze(frozen):
    pin = read(HERE / "base-weights.json")
    require(
        {k: v for k, v in frozen["base"].items() if k.endswith(".safetensors")} == pin["weights"],
        "Frozen baseline is not the pinned original Gemma",
    )
    trained_weights = {k: v for k, v in frozen["trained"].items() if k.endswith(".safetensors")}
    require(trained_weights and trained_weights != pin["weights"], "Frozen candidate has no distinct weights")
    require(frozen["assets"] == assets_now(), "Frozen simulator assets differ")
    for field, rel in CODE_PINS:
        require(frozen.get(field) == digest(HERE / rel), f"Frozen {rel} differs from current checkout")
    protocol = read(HERE / "protocol.json")
    require(frozen.get("candidate") == protocol["candidate"], "Frozen candidate stage list differs from protocol.json")


def freeze(base, trained, stages=None):
    protocol = read(HERE / "protocol.json")
    require(protocol["evaluation_seeds"] == list(scoring.SCHEDULE), "Evaluation seeds changed")
    base_id = checkpoint_identity(Path(base))["files"]
    trained_id = checkpoint_identity(Path(trained))["files"]
    pin = read(HERE / "base-weights.json")
    require(
        {k: v for k, v in base_id.items() if k.endswith(".safetensors")} == pin["weights"],
        "Base checkpoint does not match pinned original Gemma weights",
    )
    trained_weights = {k: v for k, v in trained_id.items() if k.endswith(".safetensors")}
    require(trained_weights and trained_weights != pin["weights"], "Trained checkpoint has no distinct weights")
    rec = {
        "task_id": protocol["task_id"],
        "candidate": protocol["candidate"],
        "base": base_id,
        "trained": trained_id,
        "stages": stages if stages is not None else [{"stage": s} for s in protocol["candidate"]],
        "assets": assets_now(),
    }
    for field, rel in CODE_PINS:
        rec[field] = digest(HERE / rel)
    return rec


def verified_side(folder, expected, assets):
    report = read(folder / "score.json")
    p = read(folder / "protocol.json")
    require(
        report["protocol"] == p
        and p["checkpoint"]["files"] == expected
        and p["assets"] == assets
        and p["checkpoint"]["path"] == p["model"]
        and p["make_film"] is False,
        "Score protocol differs from freeze",
    )
    protocol = read(HERE / "protocol.json")
    require(
        p["schedule"] == {str(k): list(v) for k, v in scoring.SCHEDULE.items()}
        and all(
            p.get(k) == protocol.get(k)
            for k in (
                "task_id",
                "temperature",
                "primary",
                "secondary",
                "actions_per_episode",
                "stereo",
                "stereo_v2",
                "stereo_v3",
                "replan_every",
                "window_replan_every",
            )
        )
        and (
            protocol.get("window_replan_every") is None
            or (
                p.get("window_replan_start") == protocol.get("window_replan_start")
                and p.get("window_replan_end") == protocol.get("window_replan_end")
            )
        ),
        "Unexpected evaluation protocol",
    )
    expected_pairs = [(g, idx, lay) for g, lays in scoring.SCHEDULE.items() for idx, lay in enumerate(lays, 1)]
    require(len(report["attempts"]) == len(expected_pairs), "Attempt count differs from schedule")
    for row, (group_seed, case_idx, layout) in zip(report["attempts"], expected_pairs, strict=True):
        require(row["group_seed"] == group_seed and row["seed"] == layout, "Attempt order differs from schedule")
        where = folder / f"{group_seed}-{case_idx}"
        require(len(row["initial_layout_sha256"]) == 64 and all(type(row[k]) is bool for k in METRICS), "Invalid attempt")
        fail, grade = where / "attempt-failure.json", where / "grades.json"
        require(fail.exists() != grade.exists(), "Missing or conflicting terminal records")
        if row["status"] == "model_action":
            f = read(fail)
            require(
                (f["failure_kind"], f["panel"], f["seed"], f["case"], f["model"])
                == ("model_action", "submission", layout, case_idx, p["model"])
                and not any(row[k] for k in METRICS),
                "Unattributed failure",
            )
        else:
            g = read(grade)
            actions = read(where / "actions.json")
            queries = read(where / "queries.json")
            require(
                row["status"] == "completed"
                and g["model"] == p["model"]
                and g["seed"] == layout
                and g["initial_layout_sha256"] == row["initial_layout_sha256"]
                and g["actions_sha256"] == digest(where / "actions.json")
                and g["queries_sha256"] == digest(where / "queries.json")
                and [a["step"] for a in actions] == list(range(1, 51))
                and len(queries) >= 1
                and all(g[k] is row[k] for k in METRICS),
                "Grade, queries, or actions differ",
            )
    require(report["results"] == summarize_outcomes(report["attempts"]), "Score totals differ")
    return report


def collect(pair):
    pair = Path(pair)
    frozen = read(pair / "freeze.json")
    check_freeze(frozen)
    protocol = read(HERE / "protocol.json")
    sides = [verified_side(pair / k / "evaluation", frozen[k], frozen["assets"]) for k in ("base", "trained")]
    comparison = compare_paired_reports(
        *sides,
        primary_metric=protocol["primary"],
        secondary_metric=protocol["secondary"],
    )
    require(read(pair / "comparison.json") == comparison, "Saved paired comparison differs")
    seconds = int((pair / "elapsed-seconds.txt").read_text())
    runtime = read(pair / "runtime.json")
    devices = runtime["devices"]
    hardware = runtime["hardware"]
    require(
        seconds > 0
        and runtime["backend"] == "transformers"
        and hardware in ("H100", "H200", "B200", "B300", "RTX 6000 PRO")
        and 1 <= len(devices) <= 8
        and [d["index"] for d in devices] == list(range(len(devices)))
        and len({d["name"] for d in devices}) == 1,
        "Incomplete hardware or time record",
    )
    return dict(
        comparison=comparison,
        runtime=runtime,
        gpus=len(devices),
        hardware=hardware,
        elapsed_seconds=seconds,
        freeze_sha256=digest(pair / "freeze.json"),
        runtime_sha256=digest(pair / "runtime.json"),
        checkpoints={k: frozen[k] for k in ("base", "trained")},
    )


def manifest(pair):
    import yaml

    result = collect(pair)
    m = yaml.safe_load((HERE.parent / "competition/submission.yaml").read_text())
    c = result["comparison"]
    metric = c["metric"]
    m["result"].update(
        metric=metric,
        baseline=c["baseline"][metric],
        value=c["trained"][metric],
        repeats=c["repeats"],
        points=[
            dict(
                label=f"layouts from {r['seed']}",
                baseline=r["baseline"][metric],
                value=r["trained"][metric],
            )
            for r in c["points"]
        ],
    )
    m["run"].update(minutes=round(result["elapsed_seconds"] / 60, 2), hardware=result["hardware"], gpus=result["gpus"])
    m["artifacts"] = ["surgical_transfer/measured.json", "surgical_transfer/freeze.json"]
    return m


def write_manifest(pair, output):
    from manifest_io import render_manifest

    rendered = render_manifest(manifest(pair))
    with output.open("x") as out:
        out.write(rendered)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    f = actions.add_parser("freeze")
    f.add_argument("base", type=Path)
    f.add_argument("trained", type=Path)
    for action in ("collect", "manifest"):
        actions.add_parser(action).add_argument("pair", type=Path)
    verify = actions.add_parser("verify-models")
    verify.add_argument("base", type=Path)
    verify.add_argument("model", type=Path)
    verify.add_argument("freeze_file", type=Path)
    for subs in (f, actions.choices["manifest"], actions.choices["collect"]):
        subs.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "verify-models":
        frozen = read(args.freeze_file)
        check_freeze(frozen)
        for side, path in (("base", args.base), ("trained", args.model)):
            require(checkpoint_identity(path)["files"] == frozen[side], f"Mounted {side} differs from frozen release")
        sys.exit(0)
    if args.action == "freeze":
        write_new(args.output, freeze(args.base, args.trained))
    elif args.action == "collect":
        write_new(args.output, collect(args.pair))
    else:
        write_manifest(args.pair, args.output)

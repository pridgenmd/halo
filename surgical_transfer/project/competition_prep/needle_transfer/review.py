"""Plan scheduled attempts, blind their films, and join physical and surgeon grades."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import secrets
from shutil import copyfile
from tempfile import TemporaryDirectory

PANELS = {"initial-zero": (0,), "dose-comparison": (0, 1, 2)}
BRANCHES = ("exchange", "no-exchange")
TECHNICAL_FAILURES = {"transport", "serving_response", "simulator", "replay", "artifact_io"}


def failure_kind(failure):
    if "schema_version" not in failure and failure.get("status") == "technical failure":
        # This older status included malformed actions as well as worker errors.
        return "legacy_unclassified"
    kind = failure.get("failure_kind")
    if (failure.get("schema_version") != 2 or failure.get("status") != "failed"
            or kind not in TECHNICAL_FAILURES | {"model_action"}):
        raise ValueError("Unknown attempt failure record")
    return kind


def schedule(panel):
    return [dict(branch=b, dose=d, case=i, path=f"{panel}/{b}/{d}/{i:02d}")
            for b in BRANCHES for d in PANELS[panel] for i in range(1,17)]


def before_dose_fit(run):
    """Verify the original-zero first attempts without printing any model outcome."""
    panel = "initial-zero"
    frozen = json.loads((run / "initial-zero-freeze.json").read_bytes())
    seeds = json.loads((Path(__file__).parent.parent / "needle/holdout.json").read_bytes())["seeds"]
    for branch in BRANCHES:
        for dose in (1, 2):
            plan = run / f"{branch}-dose-{dose}"
            if any((plan / artifact).exists() for artifact in ("sft", "update.json", "export.json", "merged")):
                raise ValueError("Positive-dose training artifacts already exist in this run")
    cases = schedule(panel)
    for r in cases:
        folder = run / r["path"]
        files = [p for p in (folder / "grades.json", folder / "attempt-failure.json") if p.is_file()]
        if len(files) != 1:
            raise ValueError("Original-zero panel has an unaccounted or conflicting attempt")
        g = json.loads(files[0].read_bytes())
        if g["model"] != frozen["cells"][r["branch"]+"/0"]["path"] or g["seed"] != seeds[r["case"]-1]:
            raise ValueError("Original-zero case differs from its frozen assignment")
        if files[0].name == "attempt-failure.json":
            failure_kind(g)
            if (g["panel"],g["case"]) != (panel,r["case"]):
                raise ValueError("Failure receipt differs from schedule")
        elif g["physics_samples"] != 2400:
            raise ValueError("Original-zero horizon differs")
    return dict(terminal_receipts=len(cases), cells=2, direct_fitting_artifacts_in_run=0)


def blind(root, panel, new_folder):
    from .criteria import MIN_POKE_DEPTH_MM
    if new_folder.exists():
        raise FileExistsError(new_folder)
    new_folder.parent.mkdir(exist_ok=True, parents=True)
    rows = schedule(panel)
    secrets.SystemRandom().shuffle(rows)
    initial = {}
    panel_file = "low-dose-holdout.json" if panel == "dose-comparison" else "../needle/holdout.json"
    seeds = json.loads((Path(__file__).parent/panel_file).read_bytes())["seeds"]
    prompt_hash = json.loads((Path(__file__).parent/"doses/manifest.json").read_bytes())["prompt_sha256"]
    models = {}
    with TemporaryDirectory(dir=new_folder.parent) as tmp:
        stage = Path(tmp)/"packet"
        share = stage/"reviewer"
        share.mkdir(parents=True)
        copyfile(Path(__file__).with_name("receiving-grip.md"), share/"receiving-grip.md")
        with (share/"judgments.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["clip","receiving_grip_keep_regrasp_or_unclear"])
            for r in rows:
                folder = root/r["path"]
                grade = folder/"grades.json"
                failed = folder/"attempt-failure.json"
                if grade.exists() and failed.exists():
                    raise ValueError(f"Conflicting terminal records: {folder}")
                expected = seeds[r["case"]-1]
                if not grade.exists():
                    # Only explicit attempted failures enter the denominator.
                    if not failed.is_file():
                        raise ValueError(f"Unaccounted scheduled attempt: {folder}")
                    failure = json.loads(failed.read_bytes())
                    if failure["case"] != r["case"] or failure["seed"] != expected or failure["panel"] != panel:
                        raise ValueError("Failure record does not match the scheduled attempt")
                    kind = failure_kind(failure)
                    if kind != "legacy_unclassified" or "model" in failure:
                        if models.setdefault((r["branch"],r["dose"]),failure["model"]) != failure["model"]:
                            raise ValueError("Model ID changed within the scheduled condition")
                    r.update(clip=None, physical_handoff=False, tip_to_dot_without_regrasp=False,
                             failure_kind=kind, technical_failure=kind in TECHNICAL_FAILURES)
                    continue
                g = json.loads(grade.read_bytes())
                if g.get("point_first", {}).get("min_depth_mm") != MIN_POKE_DEPTH_MM:
                    raise ValueError("Scheduled attempt uses a different tip insertion depth rule")
                if (g["prompt_sha256"] != prompt_hash or
                        models.setdefault((r["branch"],r["dose"]),g["model"]) != g["model"]):
                    raise ValueError("Model ID or goal prompt changed within the scheduled condition")
                if (g["seed"] != expected or g["physics_samples"] != 2400 or
                        initial.setdefault(expected,g["initial_layout_sha256"]) != g["initial_layout_sha256"]):
                    raise ValueError("Scheduled seed, paired initial state or horizon differs")
                film = folder/"review.mp4"
                if sha256(film.read_bytes()).hexdigest() != g["clip_sha256"]:
                    raise ValueError("Film digest changed")
                clip = secrets.token_hex(8)
                copyfile(film, share/(clip+".mp4"))
                writer.writerow([clip, ""])
                if "needle_reward" in g:
                    r["needle_reward"] = g["needle_reward"]
                r.update(clip=clip, physical_handoff=g["physical_handoff"],
                         tip_to_dot_without_regrasp=g["tip_to_dot_without_regrasp"], technical_failure=False)
        (stage/"private-key.json").write_text(json.dumps(rows,indent=2)+"\n")
        stage.rename(new_folder)


def score(packet, answers):
    key = json.loads((packet/"private-key.json").read_bytes())
    with answers.open(newline="") as src:
        values = list(csv.reader(src))
    if values[0] != ["clip","receiving_grip_keep_regrasp_or_unclear"]:
        raise ValueError("Unexpected review columns")
    grades = dict(values[1:])
    if (len(grades) != len(values)-1 or set(grades) != {r["clip"] for r in key if r["clip"]}
            or any(g not in ("keep","regrasp","unclear") for g in grades.values())):
        raise ValueError("Every film needs one keep, regrasp, or unclear judgment")
    results = {}
    for r in key:
        kind = r.get("failure_kind")
        if kind is None and r["technical_failure"]:
            # A packet blinded before version 2 contains only this ambiguous boolean.
            kind = "legacy_unclassified"
        r["failure_kind"] = kind
        r["technical_failure"] = kind in TECHNICAL_FAILURES
        verdict = grades.get(r["clip"])
        r["grip_judgment"] = verdict
        r["handoff"] = r["physical_handoff"] and verdict == "keep"
        r["joint"] = r["handoff"] and r["tip_to_dot_without_regrasp"]
        group = results.setdefault(f'{r["branch"]}/{r["dose"]}',
                                   dict(attempts=0, handoff=0, tip=0, joint=0, unclear=0, technical=0,
                                        malformed=0, unclassified=0, failures_by_kind={}))
        if kind is not None:
            counts = group["failures_by_kind"]
            counts[kind] = counts.get(kind, 0) + 1
        for name, value in (("attempts",1),("handoff",r["handoff"]),("tip",r["tip_to_dot_without_regrasp"]),
                            ("joint",r["joint"]),("unclear",verdict=="unclear"),("technical",r["technical_failure"]),
                            ("malformed",kind=="model_action"),("unclassified",kind=="legacy_unclassified")):
            group[name] += int(value)
    paired = {}
    for dose in sorted({r["dose"] for r in key}):
        by_case = {(r["case"],r["branch"]):r for r in key if r["dose"]==dose}
        for metric in ("handoff","tip_to_dot_without_regrasp","joint"):
            diffs = [int(by_case[i,"exchange"][metric])-int(by_case[i,"no-exchange"][metric]) for i in range(1,17)]
            paired[f"{dose}/{metric}"] = dict(wins=diffs.count(1),ties=diffs.count(0),losses=diffs.count(-1))
    return dict(cells=results, paired_exchange_vs_control=paired, attempts=key)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for cmd in ("schedule", "blind"):
        c = commands.add_parser(cmd)
        c.add_argument("panel", choices=PANELS)
        if cmd == "blind":
            c.add_argument("run_root", type=Path)
            c.add_argument("new_packet", type=Path)
    c = commands.add_parser("score")
    c.add_argument("packet", type=Path)
    c.add_argument("answers_csv", type=Path)
    args = cli.parse_args()
    if args.command == "schedule":
        print(json.dumps(schedule(args.panel),indent=2))
    elif args.command == "blind":
        blind(args.run_root,args.panel,args.new_packet)
    else:
        print(json.dumps(score(args.packet,args.answers_csv),indent=2))

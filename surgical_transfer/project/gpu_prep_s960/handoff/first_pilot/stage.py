"""Stage one reviewed first-arm, five-control pilot with precomputed labels."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COHORT = ROOT / "gpu_prep_s960/ordinary_training_cohort"
DEV = ROOT / "gpu_prep_s960/reviewed_development"
REVIEW = ROOT / "release_motion_s960/review"
sys.path[:0] = [str(HERE.parent / "template_preflight"), str(ROOT / "live_cpu_s960")]
import audit
from policy_io import compact, parse_action, request


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def revisions(cohort):
    return sorted(p.name for p in (cohort / "results").glob("*/manifest.json") for p in [p.parent]
                  if re.fullmatch(r"[0-9a-f]{64}", p.name))


def training_selection(cohort, revision):
    require(re.fullmatch(r"[0-9a-f]{64}", revision), "Expected a full lowercase SHA-256 grade revision")
    require(revision in revisions(cohort), "Select an existing imported review by its full grade SHA-256.")
    folder = cohort / "results" / revision
    manifest = read(folder / "manifest.json")
    names = {"original-grades.json", "joined.json", "approved_train/messages.jsonl", "approved_train/provenance.jsonl"}
    require(set(manifest["files"]) == names, "Unexpected import manifest")
    for name, expected in manifest["files"].items():
        require(digest(folder / name) == expected, f"Changed imported file: {name}")
    require(digest(folder / "original-grades.json") == revision, "Grade file/revision mismatch")
    original = read(folder / "original-grades.json")["cases"]
    episodes = {}
    for case in read(folder / "joined.json"):
        if not case["promote_train"]:
            continue
        key, answer = case["source"], case["feedback"]
        require(original[case["case"]] == answer and key["case"] == case["case"]
                and answer["grade"] == "Good" and not answer.get("physics")
                and case["partition"] == "train", "Ineligible training endorsement")
        episodes[key["case"]] = {**key, "rows": case["candidate_rows"]}
    require(sum(e["rows"] for e in episodes.values()) == manifest["approved_train_rows"], "Promotion count mismatch")
    require(manifest["approved_train_rows"] > 0, "This review promotes zero training rows.")
    return folder / "approved_train", episodes


def development_selection():
    summary = read(REVIEW / "results/summary.json")
    grade_file = REVIEW / "ordinary-technique-s960-grades.json"
    require(digest(grade_file) == summary["source_export_sha256"]
            and digest(DEV / "messages.jsonl") == summary["rows_sha256"], "Development export changed")
    grades = read(grade_file)["cases"]
    episodes = {}
    for case in rows(REVIEW / "results/joined_grades.jsonl"):
        if case["use"] != "positive_development_reference":
            continue
        answer = grades[case["case"]]
        require(answer == case["reviewer"] and answer["grade"] == "Good" and not answer.get("physics"),
                "Missing development endorsement")
        episodes[case["case"]] = {**case, "rows": case["exported_action_count"], "sha256": case["reviewed_mp4_sha256"]}
    require(sum(e["rows"] for e in episodes.values()) == summary["positive_development_actions"], "Development count mismatch")
    return episodes, summary["source_export_sha256"]


def native_evidence(episodes):
    steps = {}
    for code, episode in episodes.items():
        folder = ROOT / episode["source"]
        info = read(folder / "assessment.json")
        require(all(info[k] == episode[k] for k in ("seed", "layout", "goal")), f"{code}: reset identity changed")
        tape, = (folder / "results").glob("*.npz")
        with np.load(tape) as data:
            peg = int(np.linalg.norm(data["pegs"][:, :2] - data["trace"][0, 1:3], axis=1).argmin())
        episode["source_peg"] = peg
        steps[code] = list(rows(folder / "steps.jsonl"))
    return steps


def check_split(train, dev):
    for fields in [("seed",), ("layout",), ("source_peg", "goal")]:
        def keys(episodes):
            return {tuple(e[f] for f in fields) for e in episodes.values()}
        overlap = keys(train) & keys(dev)
        require(not overlap, f"Cross-split overlap for {fields}: {sorted(overlap)}")


def write_split(output, split, folder, episodes, steps, revision, tokenizer):
    tally = Counter()
    seen = set()
    longest = 0
    targets = 0
    with (output / f"{split}.jsonl").open("w") as model, (output / f"{split}.sources.jsonl").open("w") as ledger:
        for sample, origin in zip(rows(folder / "messages.jsonl"), rows(folder / "provenance.jsonl"), strict=True):
            code, tick = origin["case"], origin["tick"]
            episode = episodes[code]
            require(isinstance(tick, int) and 0 <= tick < len(steps[code]) and (code, tick) not in seen, "Invalid/duplicate source tick")
            seen.add((code, tick))
            require(origin["seed"] == episode["seed"] and origin["layout"] == episode["layout"]
                    and origin["source"] == episode["source"] + "/steps.jsonl", "Source identity differs")
            if split == "train":
                require(origin["review"] == "expert_good" and origin["review_sha256"] == revision
                        and origin["clip_sha256"] == episode["sha256"] and origin["partition"] == split
                        and origin["source_peg"] == episode["source_peg"] and origin["goal"] == episode["goal"],
                        "Training provenance mismatch")
            else:
                require(origin["split"] == "development", "Development provenance mismatch")
            row = steps[code][tick]
            messages = sample["messages"]
            require(row["stage"] == origin["stage"] and row["stage"] != "terminal_observation"
                    and row["rgb_sha256"] == origin["rgb_sha256"] and row["tick"] == tick
                    and request(row["observation"]) == messages[:-1] and messages[-1]["content"] == compact(row["action"])
                    and parse_action(messages[-1]["content"]) == row["action"], "Message differs from native five-control decision")
            feature = audit.action_features(tokenizer, messages)
            length = len(feature["input_ids"])
            require(length <= 4096, f"{code}, tick {tick} exceeds the 4096-token pilot window")
            model.write(compact(feature) + "\n")
            ledger.write(compact({**origin, "source_peg": episode["source_peg"], "goal": episode["goal"],
                                  "review_sha256": revision, "clip_sha256": episode["sha256"]}) + "\n")
            longest = max(length, longest)
            tally[code] += 1
            targets += sum(y != -100 for y in feature["labels"])
    require(tally == {code: e["rows"] for code, e in episodes.items()}, "Incomplete selected episodes")
    return {"rows": sum(tally.values()), "episodes": len(tally), "rows_by_case": dict(tally),
            "max_tokens": longest, "supervised_tokens": targets,
            "seed_families": sorted(e["seed"] for e in episodes.values()),
            "source_goal_pairs": sorted(set((e["source_peg"], e["goal"]) for e in episodes.values()))}


def build(cohort, revision, tokenizer_dir, destination):
    require(not destination.exists(), "Use a new output directory.")
    train_dir, train = training_selection(cohort, revision)
    dev, dev_revision = development_selection()
    train_steps, dev_steps = native_evidence(train), native_evidence(dev)
    check_split(train, dev)
    tokenizer = audit.load_tokenizer(tokenizer_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "pilot"
        stage.mkdir()
        summary = {split: write_split(stage, split, folder, episodes, steps, grade, tokenizer)
                   for split, folder, episodes, steps, grade in (
                       ("train", train_dir, train, train_steps, revision),
                       ("development", DEV, dev, dev_steps, dev_revision))}
        receipt = {"selected_ordinary_grade_sha256": revision, "development_grade_sha256": dev_revision,
                   "source_files": {name: digest(path) for name, path in (
                       ("train_manifest", train_dir.parent / "manifest.json"),
                       ("development_messages", DEV / "messages.jsonl"), ("development_provenance", DEV / "provenance.jsonl"))},
                   "checkpoint": audit.LOCK, "template_sha256": sha256(audit.TEMPLATE.encode()).hexdigest(),
                   "preflight_code_sha256": digest(Path(audit.__file__)), "staging_code_sha256": digest(Path(__file__)),
                   "libraries": {p: version(p) for p in ("transformers", "tokenizers", "jinja2")},
                   "context_limit": 4096, "splits": summary, "files": {p.name: digest(p) for p in sorted(stage.iterdir())}}
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    stage = sub.add_parser("build")
    stage.add_argument("--revision", required=True)
    stage.add_argument("--tokenizer", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "status":
        print(json.dumps({"imported_revisions": {rev: read(COHORT / "results" / rev / "manifest.json")["approved_train_rows"]
                                                  for rev in revisions(COHORT)},
                          "reviewed_development_rows": read(REVIEW / "results/summary.json")["positive_development_actions"]}))
    else:
        receipt = build(COHORT, args.revision, args.tokenizer, args.output)
        print(json.dumps(receipt["splits"], indent=2))

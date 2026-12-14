"""Verify calibration artifacts and the needle holdout without constructing a simulator."""
import argparse
import hashlib
import json
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE / "archive/v1"
PROJECT = HERE.parents[1]
NEEDLE = PROJECT.parent / "surgical_needle_regrasp"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(grades):
    manifest = read(HERE / "holdout.json")
    reserved = manifest["seeds"]
    if len(set(reserved)) != 16 or reserved != sorted(reserved):
        raise ValueError("Holdout must contain 16 distinct ordered families")
    # The central index mirrors the reservation. Any recorded trajectory, reset,
    # or additional source in this entry changes its evaluation status.
    registry = "gpu_prep_s960/handoff/exposure.json"
    reservation = "competition_prep/needle/holdout.json"
    rows = read(PROJECT / registry)["families"]
    expected = dict(tapes=0, fingerprints=[], physics=[], examples=[],
                    observed_in=[reservation], reserved_evaluation=reservation)
    if any(rows.get(str(seed)) != expected for seed in reserved):
        raise ValueError("A needle reservation is missing or carries an additional exposure")
    exact = r"\b(" + "|".join(map(str, reserved)) + r")\b"
    scan = subprocess.run(
        ["rg", "-l", exact, "--glob", "*.json", "--glob", "*.md", "--glob", "*.py",
         "--glob", "!" + reservation, "--glob", "!" + registry, "--glob", "!**/upstream/**",
         str(NEEDLE), "."], cwd=PROJECT, capture_output=True, text=True)
    if scan.returncode == 0:
        raise ValueError(f"Reserved seed appears in other project material:\n{scan.stdout}")
    if scan.returncode != 1:
        raise RuntimeError(scan.stderr)
    current = subprocess.check_output(["git", "-C", str(NEEDLE / "upstream"), "rev-parse", "HEAD"], text=True).strip()
    if current != manifest["upstream_commit"]:
        raise ValueError("Archived simulator revision changed")
    receipts = read(PACK / "evidence.json")
    page = (PACK / "original-review-page.html.txt").read_text()
    clips = {}
    for r in receipts:
        code = r["case"]
        actual = sha(PACK / (code + ".mp4"))
        if (actual != r["clip_sha256"] or actual not in page or
                sha(NEEDLE / r["source"] / "steps.jsonl") != r["source_sha256"] or
                r["observations_verified"] != 50 or r["seed"] in reserved):
            raise ValueError(f"Archived replay identity changed on {code}")
        clips[code] = actual
    if set(clips) != {"A", "B", "C"} or len(receipts) != 3:
        raise ValueError("Incomplete calibration set")
    report = dict(reserved_seeds=len(reserved), indexed_reservations_only=len(reserved),
                  other_documented_seed_matches=0,
                  holdout_sha256=sha(HERE / "holdout.json"), upstream=current,
                  clips_verified=len(clips), archived_observations_verified_at_render=150)
    if grades:
        result = read(grades)
        if result["set"] != "needle-calibration-v1" or result["clips"] != clips:
            raise ValueError("Returned review identifies different footage")
        answers = result["answers"]
        axes = {"exchange": {"Receiver retains needle", "Transfer fails", "Cannot assess"},
                "bite": {"Acceptable for the next maneuver", "Would regrasp", "No retained bite", "Cannot assess"}}
        fields = {"receiver_zone", "orientation", "task_targets"}
        for code in clips:
            fields.add(f"{code}_reason")
            for axis, allowed in axes.items():
                field = f"{code}_{axis}"
                fields.add(field)
                if answers.get(field) not in allowed:
                    raise ValueError(f"Missing or unknown judgment in {field}")
        if set(answers) != fields or not all(isinstance(v, str) for v in answers.values()):
            raise ValueError("Review fields changed")
        report.update(review_sha256=sha(grades), accepted_for="development rubric discussion",
                      clip_sha256=clips,
                      case_grades={code:{axis:answers[f"{code}_{axis}"] for axis in axes} for code in clips},
                      clinical_notes={k:answers[k] for k in ("receiver_zone","orientation","task_targets")})
    return report


def archive(grades, report):
    reviews = HERE / "reviews"
    reviews.mkdir(exist_ok=True)
    path = reviews / report["review_sha256"]
    data = grades.read_bytes()
    if hashlib.sha256(data).hexdigest() != report["review_sha256"]:
        raise ValueError("Review changed during verification")
    if path.exists():
        if (path / "original.json").read_bytes() != data or read(path / "receipt.json") != report:
            raise ValueError("Existing review archive differs")
        return path
    with TemporaryDirectory(dir=reviews) as temp:
        revision = Path(temp) / "verified"
        revision.mkdir()
        (revision / "original.json").write_bytes(data)
        (revision / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(revision, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--archive", action="store_true", help="Preserve original and receipt by content hash")
    args = parser.parse_args()
    if args.archive and not args.grades:
        parser.error("--archive requires --grades")
    report = check(args.grades)
    if args.archive:
        report = dict(report, archive=str(archive(args.grades, report)))
    print(json.dumps(report, indent=2))

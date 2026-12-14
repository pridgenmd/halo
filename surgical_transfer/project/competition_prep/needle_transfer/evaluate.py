"""Run one first attempt with the tip-to-dot prompt and replay a neutral film for grading."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZipFile

import numpy as np
from PIL import ImageDraw

from . import tip_task
from .grip_reward import GripGrade
from .stock_episode import actor, dev, world
from .tip_task import FAMILIES
from scene import layout_hash

HERE = Path(__file__).resolve().parent


class AttemptFailure(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f"{receipt['failure_kind']} during {receipt['stage']} at turn {receipt['turn']}")


@contextmanager
def at_stage(kind, stage, turn=None, request_hash=None, response=None):
    """Attach the operation that failed. The same ValueError can have different causes."""
    try:
        yield
    except AttemptFailure:
        raise
    except Exception as exc:
        if isinstance(exc, actor.InvalidModelAction):
            kind = "model_action"
        elif kind == "transport" and isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
            kind = "serving_response"
        failure = dict(failure_kind=kind, stage=stage, turn=turn, error_type=type(exc).__name__)
        if request_hash:
            failure["request_sha256"] = request_hash
        if isinstance(exc, HTTPError):
            failure["http_status"] = exc.code
        if stage == "parse_response":
            failure["detail"] = str(exc)[:256]
            if isinstance(response, dict):
                returned = response.get("model")
                if isinstance(returned, str):
                    failure["returned_model"] = returned[:256]
                choices = response.get("choices")
                if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
                    choice = choices[0]
                    reason = choice.get("finish_reason")
                    if isinstance(reason, str):
                        failure["finish_reason"] = reason[:64]
                    message = choice.get("message")
                    content = message.get("content") if isinstance(message, dict) else None
                    if isinstance(content, str):
                        failure["content_chars"] = len(content)
                        failure["content_preview"] = content[:256]
        raise AttemptFailure(failure) from exc


def render(seed, records, output):
    from .teaching_candidates import FONTS, imageio, panel

    with world(seed) as (env, _), imageio.get_writer(output, fps=5, codec="libx264", macro_block_size=1) as film:
        for record in records:
            turn = record["step"]
            with at_stage("replay", "render_frame", turn):
                obs, _, _, _ = env.step(np.array(record["action"]))
                if layout_hash(obs) != record["observation_sha256"]:
                    raise ValueError("Blinded film replay diverged")
                frame = panel(env, turn/5, turn, "reset")
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 879, 42), fill="#f8f9f6")
                draw.text((14, 6), "Needle exchange", font=FONTS[25], fill="#132f37")
                draw.text((780, 8), f'{turn/5:.1f} s', font=FONTS[21], fill="#132f37")
                draw.rectangle((0, 629, 879, 719), fill="#f8f9f6")
                draw.text((14, 650), "Would you keep the receiving grip for the next maneuver?", font=FONTS[21], fill="#132f37")
                film.append_data(np.asarray(frame))


def collect(seed, model, send, records):
    with at_stage("simulator", "initialize_and_close"):
        dev.verify_sources()
        grade = GripGrade()
        with world(seed) as (env, obs):
            initial = layout_hash(obs)
            for tick in range(1, 51):
                with at_stage("simulator", "build_observation", tick):
                    png, state = actor.observe(env, tick)
                    body = tip_task.request(model, png, state)
                    request_hash = sha256(body).hexdigest()
                with at_stage("transport", "request_completion", tick, request_hash):
                    response = send(body)
                with at_stage("serving_response", "parse_response", tick, request_hash, response):
                    action = actor.parse(response, model)
                with at_stage("simulator", "execute_and_grade_action", tick, request_hash):
                    obs, _, _, info = grade.step(env, obs, action)
                    records.append(dict(step=tick, request_sha256=request_hash, action=action.tolist(),
                                        observation_sha256=layout_hash(obs), stock_goal=bool(info["is_success"])))
    return initial, grade


def run(seed, output, model, send, reviewed_prefix=None, *, panel="development", case=1, make_film=True):
    # Only the process that creates the attempt directory may write its terminal outcome.
    output.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        initial, grade = collect(seed, model, send, records)
        with at_stage("artifact_io", "write_actions"):
            actions = json.dumps(records, indent=2)+"\n"
            (output/"actions.json").write_text(actions, encoding="utf-8")
        film_hash = None
        if make_film:
            with at_stage("replay", "render_film"):
                if grade.pre_entry is None:
                    render(seed, records, output/"review.mp4")
                else:
                    from . import heel_view

                    heel_view.render_segment(seed, records, output/"review.mp4",
                        start=max(1, grade.first_carry["turn"] - 10), cutoff=grade.pre_entry["turn"],
                        sample=grade.pre_entry["measurements"])
                film_hash = sha256((output/"review.mp4").read_bytes()).hexdigest()
        with at_stage("simulator", "final_grade"):
            expert_keep = None
            if reviewed_prefix is not None and [r["observation_sha256"] for r in records[:len(reviewed_prefix)]] == reviewed_prefix:
                expert_keep = True
            result = dict(seed=seed, model=model, initial_layout_sha256=initial,
                          prompt_sha256=sha256(tip_task.PROMPT.encode()).hexdigest(), clip_sha256=film_hash,
                          actions_sha256=sha256(actions.encode()).hexdigest(),
                          stock_goal=records[-1]["stock_goal"], **grade.result(expert_keep))
        with at_stage("artifact_io", "write_grades"):
            partial = output/"grades.partial"
            partial.write_text(json.dumps(result, indent=2)+"\n")
            partial.rename(output/"grades.json")
    except AttemptFailure as exc:
        failure = dict(schema_version=2, status="failed", panel=panel, case=case, seed=seed,
                       model=model, completed_decisions=len(records), **exc.receipt)
        partial = output/"attempt-failure.partial"
        partial.write_text(json.dumps(failure, indent=2)+"\n")
        partial.rename(output/"attempt-failure.json")
        if records and not (output/"actions.json").exists():
            (output/"actions.partial.json").write_text(json.dumps(records, indent=2)+"\n")
        raise
    return result


def control(name, output):
    # Fixed training/development families only. Never read controls during served evaluation.
    if name == "drop":
        tape = json.loads((HERE.parent/"needle_handoff_study/tapes/stationary_release-0.json").read_bytes())
        seed, actions = tape["seed"], [row["action"] for row in tape["ticks"]]
        for action in actions:
            for j in (4, 9):
                action[j] = 1 if action[j] > 0 else -1
    else:
        label = name[:2]
        seed = FAMILIES[label]
        archive = "D1-poke" if name == "D1-reopen" else name
        with ZipFile(HERE/"candidates"/archive/"observations.zip") as z:
            actions = [json.loads(line)["action"] for line in z.read("decisions.jsonl").splitlines()]
        if name == "D1-reopen":
            actions[48][9] = 1
    commands = iter(actions)
    model = "scripted-control"
    def send(body):
        assert json.loads(body)["messages"][0]["content"] == tip_task.PROMPT
        return dict(model=model, choices=[dict(finish_reason="stop", message=dict(role="assistant", content=json.dumps(next(commands))))])
    reviewed_prefix = None
    if name in ("D1-tip","D2-tip","D1-marker","D2-marker","D1-poke","D2-poke"):
        reviewed = json.loads((HERE/"candidates"/(name[:2]+"-marker")/"evaluator.json").read_bytes())
        reviewed_prefix = [r["observation_sha256"] for r in reviewed[:32 if name.endswith("-poke") else 38]]
    return run(seed, output, model, send, reviewed_prefix)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_output", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", choices=["D1-poke","D2-poke","D1-tip","D2-tip","D1-marker","D2-marker","drop","D1-reopen"])
    mode.add_argument("--endpoint", help="Private multimodal chat-completions URL")
    cli.add_argument("--model")
    cli.add_argument("--panel", choices=["development", "initial-zero", "dose-comparison"], default="development")
    cli.add_argument("--case", type=int, default=1, help="One-based case number on the selected panel")
    args = cli.parse_args()
    if args.control:
        if args.panel != "development" or args.case != 1 or args.model:
            cli.error("Scripted controls use their own development seeds and model")
        result = control(args.control, args.new_output)
    else:
        if not args.model:
            cli.error("Supply the exact served --model ID")
        panels = {"initial-zero": HERE.parent/"needle/holdout.json", "dose-comparison": HERE/"low-dose-holdout.json"}
        seeds = [0] if args.panel == "development" else json.loads(panels[args.panel].read_bytes())["seeds"]
        if not 1 <= args.case <= len(seeds):
            cli.error("Case outside selected panel")
        if args.new_output.exists():
            cli.error("Attempt directory already exists")
        result = run(seeds[args.case-1], args.new_output, args.model, actor.http_transport(args.endpoint),
                     panel=args.panel, case=args.case)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

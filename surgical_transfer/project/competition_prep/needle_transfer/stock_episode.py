"""Run a full seed-0 development handoff through the stock camera/action interface."""
from contextlib import contextmanager
from unittest.mock import patch
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from competition_prep.stock_needle_actor import actor, development as dev
sys.path.insert(0, str(dev.PROJECT / "competition_prep/needle"))
from measurements import features


@contextmanager
def world(seed):
    # The restored private worker has hash-verified source files without Git metadata.
    np.random.seed(seed)
    with patch.object(dev.surrol_env, "pkgutil"), patch.object(dev.p, "loadPlugin", return_value=-1):
        env = dev.NeedleRegrasp()
    try:
        env.seed(seed)
        np.random.seed(seed)
        yield env, env.reset()
    finally:
        env.close()


def run(output, model, transport, reference=None):
    dev.verify_sources()
    output.mkdir(parents=True, exist_ok=False)
    with dev.development_world() as (env, obs):
        layout = dev.layout_hash(obs)
        if reference and reference["reset_sha256"] != layout:
            raise ValueError("Archived trajectory requires a matching native reset fingerprint")
        records = []
        for tick in range(1, 51):
            folder = output / f"turn-{tick:02d}"
            obs, _, _, info = actor.step(env, model, transport, tick, folder)
            audit = dev.telemetry(env, obs)
            geometry = features(env)
            native_obs = np.concatenate([obs[key] for key in sorted(obs)])
            fingerprint = sha256(native_obs.astype("<f8").tobytes()).hexdigest()
            if reference:
                previous = reference["ticks"][tick-1]
                if (previous["tick"] != tick or audit != previous["audit"] or
                        json.loads(actor.encode(geometry)) != previous["geometry"] or
                        fingerprint != previous["observation_sha256"]):
                    raise ValueError(f"Native replay diverged on tick {tick}")
            records.append(dict(tick=tick, native_goal=bool(info["is_success"]),
                                observation_sha256=fingerprint, geometry=geometry, **audit))
        (output / "evaluator.json").write_text(json.dumps(records, indent=2) + "\n")
        last = records[-1]
        bilateral = last["receiver_only"] and last["receiver_jaw_contacts"] == [6, 7]
        summary = dict(mode="archived scripted control" if reference else "served model", model=model,
                       development_seed=0, layout_sha256=layout, decisions=len(records),
                       initial_png_sha256=sha256((output/"turn-01/input.png").read_bytes()).hexdigest(),
                       final_bilateral_receiver_only=bilateral, final_native_goal=last["native_goal"],
                       dropped_on_surface_any=any(r["dropped_on_surface"] for r in records),
                       final_arc_fraction=last["geometry"]["arc_fraction"], surgeon_endpoint_grade=None)
        if reference:
            summary.update(checked_native_states=len(records))
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def replay(name, out):
    path = dev.PROJECT / "competition_prep/needle_handoff_study/tapes" / f"{name}-0.json"
    tape = json.loads(path.read_bytes())
    if tape["seed"] != 0 or len(tape["ticks"]) != 50:
        raise ValueError("Expected one complete development control")
    model = "archived-control"
    commands = iter(tape["ticks"])

    def respond(body):
        assert json.loads(body)["model"] == model
        values = list(next(commands)["action"])
        # Stock native jaws use the sign; the actor accepts exactly -1 or +1.
        for i in (4, 9):
            values[i] = -1 if values[i] < 0 else 1
        return {"model": model, "choices": [{"finish_reason": "stop", "message":
                {"role": "assistant", "content": json.dumps(values)}}]}
    summary = run(out, model, respond, tape)
    return dict(**summary, tape_sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_output", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", choices=("stock", "present", "stationary_release"))
    mode.add_argument("--endpoint", help="Private multimodal chat-completions URL")
    cli.add_argument("--model")
    args = cli.parse_args()
    if bool(args.model) != bool(args.endpoint):
        cli.error("Supply --endpoint and --model together")
    if args.control:
        result = replay(args.control, args.new_output)
    else:
        result = run(args.new_output, args.model, actor.http_transport(args.endpoint))
    print(json.dumps(result, indent=2))

"""Run the fixed seed-zero stock development step in the checkout or a restored worker."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pybullet as p

from . import actor

PROJECT = Path(__file__).resolve().parents[2]
SIBLING = PROJECT.parent / "surgical_needle_regrasp"
sys.path.insert(0, str(SIBLING))
from scene import layout_hash, telemetry, NeedleRegrasp, PIN, surrol_env

FIXTURE = "offline-motor-fixture"
# Deliberately asymmetric. This exercises both instruments without reading the scene.
COMMAND = [.1, -.2, .15, .25, -1, -.15, .1, -.1, .4, 1]


def verify_sources():
    lock = json.loads((PROJECT / "competition_prep/runtime/files.json").read_bytes())
    if lock["surrol_source_pin"] != PIN:
        raise ValueError("Unexpected SurRoL source pin")
    for row in lock["files"]:
        name = row["path"]
        if name == SIBLING.name + "/scene.py" or name.startswith(SIBLING.name + "/upstream/"):
            if sha256((PROJECT.parent / name).read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Stock runtime input changed: {name}")


@contextmanager
def development_world():
    # Match the historical loader's construction and independent reset. The portable
    # worker has pinned source blobs and a manifest in place of upstream Git metadata.
    np.random.seed(0)
    # The fixed camera explicitly uses Bullet TinyRenderer. Stock constructor
    # otherwise attempts EGL even inside a headless CPU worker with no display.
    with patch.object(surrol_env, "pkgutil"), patch.object(p, "loadPlugin", return_value=-1):
        env = NeedleRegrasp()
    try:
        env.seed(0)
        np.random.seed(0)
        obs = env.reset()
        yield env, obs
    finally:
        env.close()


def mock(body):
    assert json.loads(body)["model"] == FIXTURE
    return {"model": FIXTURE, "choices": [{"finish_reason": "stop", "message":
            {"role": "assistant", "content": json.dumps(COMMAND)}}]}


def run(folder, model, send):
    verify_sources()
    with development_world() as (env, obs):
        if env.ACTION_SIZE != 10 or env.ACTION_MODE != "pitch" or env.SCALING != 5:
            raise ValueError("Stock motor contract changed")
        before = telemetry(env, obs)
        layout = layout_hash(obs)
        with patch.object(p, "stepSimulation", wraps=p.stepSimulation) as ticks:
            post, reward, done, info = actor.step(env, model, send, 1, folder)
        if ticks.call_count != 48:
            raise ValueError("Unexpected number of native substeps")
        receipt = dict(task=actor.TASK, mode="scripted" if send is mock else "served", model=model,
                       seed=0, simulator=PIN, layout_sha256=layout, before=before, after=telemetry(env, post),
                       post_tools=actor.sensors.robot_measurements(env), post_observation_sha256=layout_hash(post),
                       reward=float(reward), native_done=bool(done), native_success=bool(info["is_success"]),
                       physics_substeps=ticks.call_count)
        receipt["files_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(folder.iterdir())}
        (folder / "transition.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_folder", type=Path)
    cli.add_argument("--endpoint", help="Full private multimodal chat-completions URL")
    cli.add_argument("--model", help="Exact served model ID")
    args = cli.parse_args()
    if bool(args.endpoint) != bool(args.model):
        cli.error("Supply --endpoint and --model together")
    result = run(args.new_folder, args.model or FIXTURE, actor.http_transport(args.endpoint) if args.endpoint else mock)
    print(json.dumps({k: result[k] for k in ("task", "mode", "physics_substeps", "native_success")}))

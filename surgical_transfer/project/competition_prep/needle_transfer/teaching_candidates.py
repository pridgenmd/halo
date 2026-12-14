"""Collect two prospective, ungraded stock handoff trajectories for the low-dose study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import imageio.v2 as imageio
import numpy as np

from .stock_episode import actor, dev, features, world
from scene import layout_hash, telemetry

sys.path.insert(0, str(dev.PROJECT / "competition_prep/needle_handoff_study"))
from . import tip_task, poke
from .tip_task import FAMILIES
from unittest.mock import patch
from PIL import ImageDraw
from film import FONTS, panel, view
from handoff import target_site

def teach(env, obs, tick, targets, finish_at_marker):
    """Use the previously studied presentation sequence and true geometry as the teacher."""
    if tick < 14:
        return env.get_oracle_action(obs), "stock approach"
    state = obs["observation"]
    donor, receiver = state[:3]*200, state[7:10]*200
    if tick == 14:
        targets["donor"] = donor.copy()
        targets["donor"][1] = 6.2
    d = targets["donor"]
    if tick < 19:
        r, phase = receiver + [-3,0,0], "present and back receiver away"
    elif tick < 24:
        if tick == 19:
            targets["receiver"] = target_site(env) - [6.8,0,0]
        r, phase = targets["receiver"] - [8,0,0], "align open receiver"
    elif tick == 24:
        r, phase = targets["receiver"], "insert open receiver"
    elif tick < 27:
        if tick == 25:
            targets["receiver"] = receiver.copy()
        r, phase = targets["receiver"], "close receiver"
    elif tick < 30:
        r, phase = targets["receiver"], "open donor without translating"
    else:
        d = d + [-5,26,5]
        r, phase = targets["receiver"] + [1,-25,8], "separate and carry"
        if finish_at_marker and tick >= 38:
            # Demonstrator-only Cartesian servo. The actor sees the target in RGB.
            r = receiver + (obs["desired_goal"] - obs["achieved_goal"]) * 200
    action = np.zeros(10)
    action[:3] = np.clip((d-donor)/10, -.55, .55)
    action[5:8] = np.clip((r-receiver)/10, -.55, .55)
    action[8] = np.clip((70-np.degrees(state[11]))/15, -1, 1)
    action[4], action[9] = (-1 if tick < 27 else 1), (1 if tick < 25 else -1)
    return action, phase


def collect(label, out, finish_at_marker, tip_finish=False, point_first=False):
    seed = FAMILIES[label]
    reserved = json.loads((dev.PROJECT / "competition_prep/needle/holdout.json").read_bytes())["seeds"]
    reserved += json.loads((Path(__file__).parent / "low-dose-holdout.json").read_bytes())["seeds"]
    if seed in reserved:
        raise ValueError("Candidate overlaps a reserved family")
    dev.verify_sources()
    out.mkdir(parents=True, exist_ok=False)
    tape, examples, phases = [], [], []
    targets = {}
    grade = tip_task.Grade(point_first=point_first)
    with world(seed) as (env, obs), ZipFile(out/"observations.zip", "x", ZIP_DEFLATED) as z:
        layout = layout_hash(obs)
        for i in range(50):
            png, state = actor.observe(env, i+1)
            command, phase = teach(env, obs, i, targets, finish_at_marker)
            command = command.copy()
            if point_first and i >= 32:
                poke.command(env, obs, i+1, command)
            elif tip_finish and i >= 38:
                _, point = tip_task.needle_points(env)
                command[5:8] = np.clip((obs["desired_goal"] - point) / (.01 * env.SCALING), -.55, .55)
            for j in (4, 9):
                command[j] = -1 if command[j] < 0 else 1
            if not np.isfinite(command).all() or np.any(abs(command) > 1):
                raise ValueError("Teacher exceeded the motor contract")
            image = f"rgb/{i:02d}.png"
            z.writestr(image, png)
            examples.append(dict(image=image, rgb_png_sha256=sha256(png).hexdigest(), state=state, action=command.tolist()))
            obs, _, _, info = grade.step(env, obs, command) if tip_finish else env.step(command)
            tape.append(dict(tick=i+1, geometry=features(env), physical=telemetry(env, obs),
                             native_goal=bool(info["is_success"]), observation_sha256=layout_hash(obs)))
            if tip_finish:
                tape[-1]["tip_error_mm"] = grade.error_mm
            phases.append(phase)
        z.writestr("decisions.jsonl", b"\n".join(map(actor.encode, examples)) + b"\n")
    # Review lighting in TinyRenderer persists between camera calls. Render the
    # surgeon's close-ups in a separate replay after all policy RGB is recorded.
    with world(seed) as (env, obs), imageio.get_writer(out/"review.mp4", fps=15 if point_first else 5,
                                                       codec="libx264", macro_block_size=1) as film:
        film.append_data(np.asarray(panel(env, 0, 0, "reset")))
        for row, phase, expected in zip(examples, phases, tape, strict=True):
            tick = expected["tick"]
            substep = 0
            native_step = poke.p.stepSimulation

            def render_sample():
                nonlocal substep
                native_step()
                substep += 1
                if substep in (16,32,48):
                    frame = panel(env, (tick-1+substep/48)/5, tick, phase)
                    if tick >= 33:
                        target = np.array(obs["desired_goal"])
                        close, _ = view(env, 880, 319, target+[0,0,-.025], [.62,.06,.035], 23)
                        frame.paste(close,(0,303))
                        draw = ImageDraw.Draw(frame)
                        draw.rectangle((0,0,879,42),fill="#f8f9f6")
                        title = ("Lower the needle beside the ball" if tick <= 40 else
                                 "Line up below the ball" if tick <= 44 else "Poke upward into the underside and hold")
                        draw.text((14,6),title,font=FONTS[25],fill="#132f37")
                        draw.rectangle((0,266,879,301),fill="#f8f9f6")
                        draw.text((14,271),"Fixed side view",font=FONTS[21],fill="#132f37")
                        draw.rectangle((0,665,879,719),fill="#f8f9f6")
                        draw.text((14,678),"The sharp tip leads. The curved shaft stays outside the ball.",font=FONTS[18],fill="#41575b")
                    film.append_data(np.asarray(frame))

            if point_first:
                with patch.object(poke.p,"stepSimulation",render_sample):
                    obs, _, _, _ = env.step(np.array(row["action"]))
            else:
                obs, _, _, _ = env.step(np.array(row["action"]))
                frame = panel(env,tick/5,tick,phase)
                if tip_finish and tick >= 39:
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0,0,879,42),fill="#f8f9f6")
                    draw.text((14,6),"Bring the sharp point to the red dot and hold",font=FONTS[25],fill="#132f37")
                    draw.rectangle((0,669,879,719),fill="#f8f9f6")
                    draw.text((14,677),f"Sharp point to red dot    {expected['tip_error_mm']:.2f} mm",font=FONTS[21],fill="#132f37")
                film.append_data(np.asarray(frame))
            if layout_hash(obs) != expected["observation_sha256"]:
                raise ValueError("Review replay diverged from the teaching trajectory")
    (out/"evaluator.json").write_bytes(actor.encode(tape))
    last = tape[-1]
    receipt = dict(label=label, seed=seed, layout_sha256=layout, task=actor.TASK, demonstration_source="scripted privileged teacher",
                   expert_grade=None, selected_for_imitation=False, decisions=len(tape), finish_at_marker=finish_at_marker,
                   native_goal=last["native_goal"], final_receiver_only=last["physical"]["receiver_only"],
                   final_geometry=last["geometry"], dropped_on_surface_any=any(t["physical"]["dropped_on_surface"] for t in tape),
                   files={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())})
    if tip_finish:
        source = Path(__file__).parent/"candidates"/(label+"-marker")/"evaluator.json"
        reviewed = json.loads(source.read_bytes())
        prefix = 32 if point_first else 38
        matched = all(a["observation_sha256"] == b["observation_sha256"] for a,b in zip(reviewed[:prefix],tape[:prefix],strict=True))
        receipt.update(task=tip_task.TASK if point_first else tip_task.LEGACY_TASK,
                       selected_for_imitation=matched and grade.result(matched)["tip_to_dot_without_regrasp"],
                       target="upward point-first poke" if point_first else "sharp point",
                       reviewed_prefix_decisions=prefix,
                       expert_grade=("Brian approved the original handoff and requested the tip finish on both examples."
                                     if matched else None), reviewed_exchange_prefix_exact=matched,
                       grades=grade.result(expert_keep=True if matched else None))
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", choices=FAMILIES)
    cli.add_argument("new_output", type=Path)
    cli.add_argument("--finish-at-marker", action="store_true")
    cli.add_argument("--tip-to-dot", action="store_true")
    cli.add_argument("--point-first", action="store_true")
    args = cli.parse_args()
    collect(args.label, args.new_output, args.finish_at_marker or args.tip_to_dot or args.point_first,
            args.tip_to_dot or args.point_first, args.point_first)

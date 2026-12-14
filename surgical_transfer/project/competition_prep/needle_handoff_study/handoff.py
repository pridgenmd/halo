"""Native ten-control handoff on three documented SurRoL development resets."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "needle"))
from measurements import centerline, episode, features, layout_hash, measure, NEEDLE, np, p, qualify, rotation, telemetry

SEEDS = (0, 1, 2)


def target_site(env):
    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    return (origin + rotation(quat) @ centerline(.60)) * 200


def relative_frame(env):
    origin, quat = p.getLinkState(env.obj_id, 0)[4:6]
    tool, tool_quat = p.getLinkState(env.psm2.body, 5)[4:6]
    axes = rotation(tool_quat)
    return axes.T @ rotation(quat), axes.T @ (np.asarray(origin) - tool) * 200


def run(seed, mode):
    if seed not in SEEDS or mode not in ("stock", "long_insertion", "immediate_separation", "stationary_release", "present"):
        raise ValueError("Expected named development controls")
    folder = NEEDLE / f"results/development/oracle-{seed}"
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    result = dict(seed=seed, mode=mode, source_sha256=sha256((folder / "steps.jsonl").read_bytes()).hexdigest(), ticks=[])
    with episode(seed) as (env, obs):
        result["reset_sha256"] = layout_hash(obs)
        if result["reset_sha256"] != summary["layout_sha256"] or env._contact_approx:
            raise ValueError("Unexpected reset or approximate contact mode")
        hold_frame = None
        with patch.object(p, "resetBasePositionAndOrientation", side_effect=AssertionError("post-reset teleport")), \
             patch.object(p, "resetBaseVelocity", side_effect=AssertionError("post-reset velocity injection")):
            for i in range(50):
                if mode == "stock" or i < 14:
                    act = np.asarray(rows[i]["action"])
                    phase = "stock" if mode == "stock" else "stock approach"
                else:
                    state = obs["observation"]
                    donor, receiver = state[:3]*200, state[7:10]*200
                    if i == 14:
                        d_target = donor.copy()
                        d_target[1] = 6.2
                    if i < 19:
                        d, r = d_target, receiver + [-3,0,0]
                        phase = "present and back receiver away"
                    elif i < 24:
                        if i == 19:
                            site = target_site(env)
                            r_target = site - [6.8,0,0]
                            result["presented_site_mm"] = site.tolist()
                        d, r = d_target, r_target - [8,0,0]
                        phase = "align open receiver"
                    elif i < (29 if mode == "long_insertion" else 25):
                        d, r = d_target, r_target
                        phase = "insert open receiver"
                    elif i < (32 if mode == "long_insertion" else 27):
                        if mode != "long_insertion" and i == 25:
                            r_target = receiver.copy()
                        d, r = d_target, r_target
                        phase = "close receiver"
                    elif mode in ("present", "stationary_release") and i < 30:
                        d, r = d_target, r_target
                        phase = "open donor without translating"
                    else:
                        d, r = d_target + [-5,26,5], r_target + [1,-25,8]
                        phase = "separate and carry"
                    act = np.zeros(10)
                    act[:3] = np.clip((d-donor)/10, -.55, .55)
                    act[5:8] = np.clip((r-receiver)/10, -.55, .55)
                    if mode == "present":
                        act[8] = np.clip((70-np.degrees(state[11]))/15,-1,1)
                    act[4] = -.8 if i < (32 if mode == "long_insertion" else 27) else .8
                    act[9] = .8 if i < (29 if mode == "long_insertion" else 25) else -.8
                obs, _, _, info = env.step(act)
                audit = telemetry(env, obs)
                if mode == "stock" or i < 14:
                    common = set(rows[i]) & set(audit)
                    if len(common) < 10 or any(rows[i][k] != audit[k] for k in common):
                        raise ValueError(f"Historical source mismatch on seed {seed} step {i+1}")
                geom = features(env)
                retained, usable = qualify(audit, measure(env))
                sample = dict(tick=i+1, phase=phase, action=act.tolist(), audit=audit, geometry=geom,
                              retained=bool(retained), historical_usable=bool(usable), stock_goal=bool(info["is_success"]))
                native_obs = np.concatenate([obs[key] for key in sorted(obs)])
                sample["observation_sha256"] = sha256(native_obs.astype("<f8").tobytes()).hexdigest()
                sample["needle_mesh_origin_mm"] = (np.array(p.getLinkState(env.obj_id, 0)[4])*200).tolist()
                sample["receiver_tip_mm"] = (np.array(p.getLinkState(env.psm2.body, 8)[4])*200).tolist()
                if audit["receiver_constrained"] and not audit["donor_constrained"]:
                    orient, pos = relative_frame(env)
                    if hold_frame is None:
                        hold_frame = (orient, pos)
                    delta = hold_frame[0].T @ orient
                    sample["relative_rotation_from_receiver_attachment_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))))
                    sample["relative_mesh_origin_shift_mm"] = float(np.linalg.norm(pos-hold_frame[1]))
                result["ticks"].append(sample)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("mode", choices=("present", "stationary_release", "immediate_separation", "long_insertion", "stock"))
    args = parser.parse_args()
    record = run(args.seed, args.mode)
    with args.out.open("x") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")

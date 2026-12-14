"""Evaluator-only contact, pointed-end direction and donor clearance on the pinned needle."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from check import HERE, NEEDLE, PACK, check, read, sha

sys.path[:0] = [str(NEEDLE), str(NEEDLE / "paired_grip")]
from rubric import centerline, measure, qualify, rotation
from scene import episode, layout_hash, telemetry

TARGET = 0.60


def unit(vec):
    return np.asarray(vec) / np.linalg.norm(vec)


def elevation(vec):
    return float(np.rad2deg(np.arcsin(np.clip(unit(vec)[2], -1, 1))))


def angle(a, b):
    return float(np.rad2deg(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def point_box_distance(point, center, axes, half_sizes):
    excess = np.abs(axes.T @ (point - center)) - half_sizes
    return float(np.linalg.norm(np.maximum(excess, 0)))


def donor_clearance(env, point):
    distances = []
    for link in (6, 7):
        (shape,) = p.getCollisionShapeData(env.psm1.body, link)
        if shape[2] != p.GEOM_BOX:
            raise ValueError("Expected the pinned donor jaw collision box")
        com, quat = p.getLinkState(env.psm1.body, link)[:2]
        axes = rotation(quat)
        center = com + axes @ shape[5]
        distance = point_box_distance(point, center, axes @ rotation(shape[6]), np.array(shape[3]) / 2)
        distances.append(distance * 1000 / env.SCALING)
    return min(distances)


def target_vectors(fraction):
    theta = np.pi * fraction
    tangent = np.array([-np.cos(theta), np.sin(theta), 0.])
    inward = np.array([np.sin(theta), np.cos(theta), 0.])
    return tangent, inward


def features(env):
    geo = measure(env)
    origin, quaternion = p.getLinkState(env.obj_id, 0)[4:6]
    needle = rotation(quaternion)
    palm = rotation(p.getLinkState(env.psm2.body, env.psm2.EEF_LINK_INDEX)[5])
    jaw = unit(sum(rotation(p.getLinkState(env.psm2.body, j)[5])[:, 1] for j in (6, 7)))
    nominal = origin + needle @ centerline(TARGET)
    result = dict(bilateral=len(geo["finger_arc_fractions"]) == 2, arc_fraction=geo["bite_fraction"],
                  jaw_tangent_acute_deg=geo["tangent_angle_deg"],
                  jaw_plane_normal_acute_deg=geo["plane_normal_angle_deg"],
                  donor_box_to_nominal_centerline_mm=donor_clearance(env, nominal))
    if not result["bilateral"]:
        return result
    f = geo["bite_fraction"]
    tip_tangent = needle[:, 0]  # outward tangent at the pointed (-y) endpoint
    tip_minus_bite = needle @ (centerline(0) - centerline(f))
    result.update(
        finger_median_fractions={j:float(np.median(fs)) for j, fs in geo["finger_arc_fractions"].items()},
        arc_error_percentage_points=100 * (f - TARGET),
        shaft_crosswise_error_deg=90 - geo["tangent_angle_deg"],
        outward_tip_tangent_in_palm=(palm.T @ tip_tangent).tolist(),
        outward_tip_tangent_to_jaw_deg=angle(tip_tangent, jaw),
        outward_tip_tangent_world_elevation_deg=elevation(tip_tangent),
        bite_to_point_in_palm=(palm.T @ unit(tip_minus_bite)).tolist(),
        point_height_above_bite_world_mm=float(tip_minus_bite[2]) * 1000 / env.SCALING,
        bite_to_point_to_jaw_deg=angle(tip_minus_bite, jaw),
    )
    return result


def replay(item):
    source = NEEDLE / item["source"] / "steps.jsonl"
    if sha(source) != item["source_sha256"]:
        raise ValueError("Native action source changed")
    rows = list(map(json.loads, source.read_text().splitlines()))
    samples = []
    with episode(item["seed"]) as (env, obs):
        if layout_hash(obs) != item["reset_sha256"]:
            raise ValueError("Calibration reset changed")
        last_closed = None
        gap_at_reset = features(env)["donor_box_to_nominal_centerline_mm"]
        for row in rows:
            action = np.asarray(row["action"])
            if action[4] >= 0 and last_closed is None and len(samples):
                last_closed = samples[-1].copy()
            obs, _, _, info = env.step(action)
            audit = telemetry(env, obs)
            original = row.get("telemetry", row)
            original_obs = row.get("post_gym", row.get("post_observation"))
            if any(audit[k] != original[k] for k in audit) or any(not np.array_equal(obs[k], original_obs[k]) for k in obs):
                raise ValueError("Historical trajectory failed exact replay")
            geometry = measure(env)
            possession, usable = qualify(audit, geometry)
            samples.append(dict(tick=row["step"], native=bool(info["is_success"]), possession=bool(possession),
                                historical_usable=bool(usable), **features(env)))
    return dict(case=item["case"], source_sha256=item["source_sha256"], clip_sha256=item["clip_sha256"],
                reset_donor_gap_mm=gap_at_reset, last_sample_before_first_open=last_closed, final=samples[-1],
                endpoint_retained=all(r["possession"] for r in samples[-3:]),
                endpoint_historical_usable=all(r["historical_usable"] for r in samples[-3:]),
                observations_verified=len(samples))


def imposed_hold(roll_deg, final_observer=None):
    # Fix the contact point, shaft tangent and 60% arc location. Rotate the needle
    # around its local tangent at the contact site before enabling the native hold.
    tangent, inward = target_vectors(TARGET)
    basis = np.column_stack((tangent, inward, np.cross(tangent, inward)))
    rotated_inward = Rotation.from_rotvec(np.radians(roll_deg) * np.array([0., 0., 1.])).apply([0., 1., 0.])
    target_tangent = np.array([0., 0., 1.])
    mapped = np.column_stack((target_tangent, rotated_inward, np.cross(target_tangent, rotated_inward)))
    with episode(0) as (env, _):
        env._release(0)
        pos, q = p.getLinkState(env.psm2.body, 5)[4:6]
        palm = rotation(q)
        contact = pos + palm @ [0., .032, 0.]
        needle = palm @ mapped @ basis.T
        mesh_origin = contact - needle @ centerline(TARGET)
        inertial = p.getDynamicsInfo(env.obj_id, -1)[3]
        p.resetBasePositionAndOrientation(env.obj_id, mesh_origin + needle @ inertial,
                                          Rotation.from_matrix(needle).as_quat())
        p.resetBaseVelocity(env.obj_id, [0,0,0], [0,0,0])
        p.performCollisionDetection()
        samples = []
        for _ in range(10):
            obs, _, _, _ = env.step(np.array([0.,0,0,0,1, 0,0,0,0,-1]))
            possession, historical = qualify(telemetry(env, obs), measure(env))
            samples.append(dict(possession=bool(possession), historical_usable=bool(historical), **features(env)))
        if final_observer is not None:
            final_observer(env, contact, palm)
    return dict(imposed_roll_difference_deg=roll_deg, final=samples[-1],
                final_three_retained=all(s["possession"] for s in samples[-3:]),
                final_three_historical_usable=all(s["historical_usable"] for s in samples[-3:]))


def make_report(grades):
    verified = check(grades)
    anchors = [replay(r) for r in read(PACK / "evidence.json")]
    for r in anchors:
        human = verified["case_grades"][r["case"]]
        r["human"] = human
        r["historical_exchange_label"] = "Receiver retains needle" if r["endpoint_retained"] else "Transfer fails"
        r["historical_bite_label"] = ("Acceptable for the next maneuver" if r["endpoint_historical_usable"] else
                                      "Would regrasp" if r["endpoint_retained"] else "No retained bite")
    return dict(review_sha256=verified["review_sha256"], calibration=anchors,
                confirmed_judgments=sum(r["human"][k] == r["historical_" + k + "_label"]
                                        for r in anchors for k in ("exchange", "bite")),
                comparisons=2*len(anchors),
                imposed_dev_seed0=[imposed_hold(deg) for deg in (0, 90, 180, 270)],
                meaning="Two judgments per archived calibration film. Roll and donor clearance are diagnostics. "
                        "Imposed development holds measure retention after deliberate placement.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grades", type=Path)
    parser.add_argument("new_report", type=Path)
    args = parser.parse_args()
    report = make_report(args.grades)
    with args.new_report.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")

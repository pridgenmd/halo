"""Pinned SurRoL loader and read-only evaluator. All distances in the audit are unscaled mm."""
import contextlib
import hashlib
import pkgutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
PIN = "a903fa6de40b41e1cad12ddd2d4a6758ec78e817"
sys.path.insert(0, str(UPSTREAM))
from surrol.tasks.needle_regrasp_bimanual import NeedleRegrasp
from surrol.gym import surrol_env
from gym.envs.registration import spec

HORIZON = spec("NeedleRegrasp-v0").max_episode_steps
assert HORIZON == 50 and Path(surrol_env.__file__).is_relative_to(UPSTREAM)

@contextlib.contextmanager
def episode(seed):
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise RuntimeError("Unexpected SurRoL revision")
    # Upstream samples via global numpy, including during construction.
    np.random.seed(seed)
    with contextlib.ExitStack() as stack:
        if pkgutil.get_loader("eglRenderer") is None:
            # Skip only the unavailable graphics plugin. DIRECT falls back to TinyRenderer.
            stack.enter_context(patch.object(surrol_env, "pkgutil"))
            stack.enter_context(patch.object(p, "loadPlugin", return_value=-1))
        env = NeedleRegrasp()
    try:
        # Evaluate a real reset. Restart global RNG for an independent reproducible layout.
        env.seed(seed)
        np.random.seed(seed)
        obs = env.reset()
        yield env, obs
    finally:
        env.close()

def layout_hash(obs):
    numeric = np.concatenate([obs[k] for k in ("observation", "desired_goal")])
    return hashlib.sha256(numeric.astype("<f8").tobytes()).hexdigest()

def telemetry(env, obs):
    needle = env.obj_id
    contacts = p.getContactPoints(bodyA=needle)
    arms = (env.psm1, env.psm2)
    jaw_links = [{pt[4] for pt in contacts if pt[2] == arm.body and pt[4] in (6, 7)} for arm in arms]
    holders = set()
    for i in range(p.getNumConstraints()):
        c = p.getConstraintInfo(p.getConstraintUniqueId(i))
        if c[2] == needle:
            holders.add(c[0])
    tips = [p.getLinkState(a.body, a.TIP_LINK_INDEX)[4] for a in arms]
    mm = 1000 / env.SCALING
    gap = np.linalg.norm(np.subtract(*tips)) * mm
    receiver_only = (env.psm2.body in holders and env.psm1.body not in holders and
                     bool(jaw_links[1]) and not jaw_links[0])
    other_contact = any(pt[2] not in (env.psm1.body, env.psm2.body, needle) for pt in contacts)
    return dict(receiver_only=receiver_only, donor_constrained=env.psm1.body in holders,
                receiver_constrained=env.psm2.body in holders,
                donor_jaw_contacts=sorted(jaw_links[0]), receiver_jaw_contacts=sorted(jaw_links[1]),
                donor_jaw_deg=float(np.rad2deg(arms[0].get_current_jaw_position())),
                receiver_jaw_deg=float(np.rad2deg(arms[1].get_current_jaw_position())),
                tip_gap_mm=float(gap), clash=bool(p.getContactPoints(env.psm1.body,env.psm2.body)),
                unsupported=not holders and not any(jaw_links), surface_contact=other_contact,
                dropped_on_surface=other_contact and not holders and not any(jaw_links),
                goal_error_mm=float(np.linalg.norm(obs["achieved_goal"]-obs["desired_goal"])*mm))


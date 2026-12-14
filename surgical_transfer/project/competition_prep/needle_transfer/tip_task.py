"""Task instruction, native physics measurements and two independent handoff outcomes."""
from unittest.mock import patch
import json

import numpy as np

from .stock_episode import actor
from measurements import centerline, rotation, p
from scene import telemetry

from .poke import Poke

LEGACY_TASK = "needle-handoff-tip-to-dot-v1"
TASK = "needle-handoff-upward-poke-v2"
# Preassigned teaching families, excluded from the competition schedule.
FAMILIES = {"D1": 841101, "D2": 841102}
CONTROL_INSTRUCTION = actor.PROMPT[actor.PROMPT.index("You have a fixed scope view."):]
PROMPT = ("PSM1 starts holding a curved needle. Present it to PSM2 for a stable, crosswise bite "
          "around 60% of the arc from the sharp point. Open and clear PSM1. With that same "
          "receiving grip, move clear of the red ball and line up below it. Aim the sharp tip upward. Advance point-first into the underside along the tip tangent, stop just inside the surface, and hold. Keep the curved shaft outside the ball throughout. "
          + CONTROL_INSTRUCTION)
HZ = 240
DOT_MM = 2.0
DWELL = 48
CARRY_MM = 3.0
CLEAR_MM = 10.0


def request(model, png, state):
    body = json.loads(actor.request(model, png, state))
    system, user = body["messages"]
    system["content"] = PROMPT
    view = json.loads(user["content"][0]["text"])
    view["task"] = TASK
    user["content"][0]["text"] = actor.encode(view).decode()
    return actor.encode(body)


def needle_points(env):
    origin, quaternion = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(quaternion)
    return np.asarray(origin), origin + axes @ centerline(0)


class Grade:
    """Observe every physics step and also check the post-step attachment callback."""

    def __init__(self, point_first=True, min_depth=None):
        self.poke = Poke(min_depth) if point_first else None
        self.steps = 0
        self.acquired = False
        self.interrupted = False
        self.carry_start = None
        self.clear_steps = 0
        self.dot_steps = 0
        self.handoff_step = None
        self.error_mm = None

    def observe(self, env, obs, receiver_open, advance):
        self.steps += int(advance)
        audit = telemetry(env, obs)
        origin, tip = needle_points(env)
        scale = 1000 / env.SCALING
        held = audit["receiver_only"] and audit["receiver_jaw_contacts"] == [6, 7]
        if held:
            self.acquired = True
        if self.acquired and (not audit["receiver_constrained"] or receiver_open
                              or audit["donor_constrained"] or not audit["receiver_jaw_contacts"]
                              or audit["surface_contact"]):
            self.interrupted = True
        clear = (held and not receiver_open and not audit["surface_contact"] and not audit["clash"]
                 and audit["donor_jaw_deg"] > 20 and audit["tip_gap_mm"] >= CLEAR_MM)
        if clear:
            if self.carry_start is None:
                self.carry_start = origin
            self.clear_steps += int(advance)
            travel = np.linalg.norm(origin - self.carry_start) * scale
            if self.handoff_step is None and self.clear_steps >= DWELL and travel >= CARRY_MM:
                self.handoff_step = self.steps
        else:
            self.carry_start = None
            self.clear_steps = 0
        self.error_mm = float(np.linalg.norm(tip - obs["desired_goal"]) * scale)
        at_target = (self.poke.observe(env, obs["desired_goal"], clear and self.handoff_step is not None)
                     if self.poke else self.error_mm <= DOT_MM)
        if clear and self.handoff_step is not None and not self.interrupted and at_target:
            self.dot_steps += int(advance)
        else:
            self.dot_steps = 0

    def step(self, env, obs, action):
        native = p.stepSimulation
        before = self.steps

        def advance():
            native()
            self.observe(env, obs, action[9] > 0, True)

        with patch.object(p, "stepSimulation", advance):
            transition = env.step(action)
        if self.steps - before != 48:
            raise ValueError("Unexpected native step count")
        self.observe(env, transition[0], action[9] > 0, False)
        return transition

    def result(self, expert_keep=None):
        if self.steps != 50 * 48:
            raise ValueError("A full episode is required for the endpoint grade")
        physical = self.handoff_step is not None
        handoff = expert_keep if physical else False
        dot = self.dot_steps >= DWELL
        result = dict(physics_samples=self.steps, physical_handoff=physical, handoff_physics_step=self.handoff_step,
                    expert_keep=expert_keep, handoff_grade=handoff, tip_to_dot_without_regrasp=dot,
                    both_grades=(handoff if dot else False), final_tip_error_mm=self.error_mm,
                    ending_dot_dwell_seconds=self.dot_steps / HZ, grip_interrupted_after_acquisition=self.interrupted)
        if self.poke:
            result["point_first"] = self.poke.report()
        return result

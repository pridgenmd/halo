"""Directional reward for the stock handoff and upward poke, using native receiver geometry."""
from . import grip_reward_v1
from .criteria import GRIP_REWARD_VERSION as VERSION
from .stock_episode import features
from .tip_task import Grade


def measure_grip(geometry):
    sample = grip_reward_v1.measure_grip(geometry)
    # Jaw +Y points from the hinge toward the jaw tips. A chord past 90° to
    # that directed axis puts the sharp point on the receiver-heel side.
    inward = sample["measurements"]["bite_to_point_vs_jaw_deg"] - 90.
    sample["measurements"]["signed_toward_heel_deg"] = inward
    sample["heelward"] = inward > 0.
    sample["ungated_quality"] = sample["quality"]
    if sample["heelward"]:
        sample["quality"] = 0.
    return sample


class GripGrade(Grade):
    def __init__(self):
        super().__init__()
        self.first_carry = None
        self.pre_entry = None
        self.at_entry = None
        self.ending = None

    def sample(self, env):
        if self.handoff_step is None or not self.clear_steps or self.interrupted:
            return None
        geometry = features(env)
        if not geometry["bilateral"]:
            return None
        return dict(turn=(self.steps + 47) // 48, physics_step=self.steps, **measure_grip(geometry))

    def observe(self, env, obs, receiver_open, advance):
        entered = self.poke.entry is not None
        super().observe(env, obs, receiver_open, advance)
        if not entered and self.poke.entry is not None:
            self.at_entry = self.sample(env)

    def step(self, env, obs, action):
        transition = super().step(env, obs, action)
        if self.poke.entry is None or self.steps == 50 * 48:
            sample = self.sample(env)
            if self.poke.entry is None and sample is not None:
                if self.first_carry is None:
                    self.first_carry = sample
                self.pre_entry = sample
            if self.steps == 50 * 48:
                self.ending = sample
        return transition

    def result(self, expert_keep=None):
        result = super().result(expert_keep)
        required = {"pre_entry": self.pre_entry, "ending": self.ending}
        if self.poke.entry is not None:
            required["at_entry"] = self.at_entry
        reasons = []
        if not result["physical_handoff"] or not self.clear_steps or self.interrupted:
            reasons.append("no_intact_independent_carry")
        for phase, sample in required.items():
            if sample is None:
                reasons.append("no_bilateral_sample_" + phase)
            elif sample["heelward"]:
                reasons.append("heelward_" + phase)
        credits = dict(retained_carry=0., settled_geometry=0., point_first_finish=0.)
        if not reasons:
            credits.update(retained_carry=.25, settled_geometry=.35 * self.pre_entry["quality"],
                           point_first_finish=.40 * result["tip_to_dot_without_regrasp"])
        result["needle_reward"] = dict(version=VERSION, first_carry=self.first_carry,
            last_clear_pre_entry=self.pre_entry, at_tip_entry=self.at_entry, ending_grip=self.ending,
            withheld_reasons=reasons, credits=credits, total=sum(credits.values()))
        return result

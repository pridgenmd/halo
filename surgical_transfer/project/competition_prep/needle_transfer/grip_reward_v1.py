"""Private simulator telemetry for the stock simulated handoff and upward poke."""
from math import acos, degrees, dist, isfinite

from .stock_episode import features
from .tip_task import Grade


VERSION = "stock-needle-settled-grip-v1"
# G02, turn 32. Receiver palm frame, unit vector from actual bite toward the sharp point.
G02_POINT = (-0.758418661708828, 0.010852053095157991, 0.6516773484750029)


def proximity(error, half_credit_error):
    """A smooth preference. The scale sets half credit, not a pass threshold."""
    return 1 / (1 + (error / half_credit_error) ** 2)


def measure_grip(geometry):
    if not geometry["bilateral"]:
        raise ValueError("Grading requires both receiving jaws")
    site = geometry["arc_fraction"]
    crossing = geometry["jaw_tangent_acute_deg"]
    tilt = geometry["jaw_plane_normal_acute_deg"]
    chord = geometry["bite_to_point_to_jaw_deg"]
    point = geometry["bite_to_point_in_palm"]
    if len(point) != 3 or not all(isfinite(x) for x in point) or abs(dist(point, (0, 0, 0)) - 1) > 1e-5:
        raise ValueError("Invalid receiver-relative point direction")
    dot = sum(a * b for a, b in zip(point, G02_POINT, strict=True))
    deviation = degrees(acos(max(-1., min(1., dot))))
    values = dict(point_direction_error_to_G02_deg=deviation, arc_fraction=site, crossing_deg=crossing, plane_tilt_deg=tilt,
                  bite_to_point_vs_jaw_deg=chord)
    if not all(isfinite(x) for x in values.values()) or not (
        0 <= site <= 1 and 0 <= crossing <= 90 and 0 <= tilt <= 90 and 0 <= chord <= 180
    ):
        raise ValueError("Invalid native grip measurement")
    terms = dict(site=proximity(site - .60, .10), crossing=proximity(crossing - 90, 15),
                 modest_tilt=proximity(max(0, tilt - 10), 20),
                 point_direction=proximity(deviation, 25))
    return dict(measurements=values, terms=terms, quality=sum(terms.values()) / len(terms))


class GripGrade(Grade):
    """Keep the last clear command boundary before first tip entry, allowing recovery."""

    def __init__(self):
        super().__init__()
        self.first_carry = None
        self.pre_entry = None

    def step(self, env, obs, action):
        transition = super().step(env, obs, action)
        if (self.handoff_step is not None and self.clear_steps and not self.interrupted
                and self.poke.entry is None):
            geometry = features(env)
            sample = dict(turn=self.steps // 48, **measure_grip(geometry))
            if self.first_carry is None:
                self.first_carry = sample
            self.pre_entry = sample
        return transition

    def result(self, expert_keep=None):
        result = super().result(expert_keep)
        intact = bool(result["physical_handoff"] and self.clear_steps and not self.interrupted)
        pose = self.pre_entry["quality"] if intact and self.pre_entry else 0.
        credits = dict(retained_carry=.25 * intact, settled_geometry=.35 * pose,
                       point_first_finish=.40 * result["tip_to_dot_without_regrasp"])
        result["needle_reward"] = dict(version=VERSION, first_carry=self.first_carry,
                                       last_clear_pre_entry=self.pre_entry, credits=credits,
                                       total=sum(credits.values()))
        return result

"""Surgeon-aligned receiving-grip and point-first finish scorer (settled-grip-demo-v3)."""

from math import isfinite
from typing import Any

VERSION = "settled-grip-demo-v3"
WORKING_RANGE = (-5.0, 25.0)
QUALIFIED_OUTWARD_MAX = 30.0


def score_settled_grip(measurements: dict[str, float]) -> dict[str, Any]:
    """Score a settled bilateral grip from native measurements at the reviewed instant."""
    arc = measurements["arc_fraction"]
    crossing = measurements["crossing_deg"]
    tilt = measurements["plane_tilt_deg"]
    chord = measurements["bite_to_point_vs_jaw_deg"]
    deviation = measurements["point_direction_error_to_G02_deg"]
    for value, upper in ((arc, 1.0), (crossing, 90.0), (tilt, 90.0), (chord, 180.0), (deviation, 180.0)):
        if not isfinite(value) or not 0.0 <= value <= upper:
            raise ValueError("Invalid native grip measurement")
    away = 90.0 - chord
    within = WORKING_RANGE[0] <= away <= WORKING_RANGE[1]
    qualified = WORKING_RANGE[1] < away <= QUALIFIED_OUTWARD_MAX
    site_ok = 0.55 <= arc <= 0.65
    cross_ok = crossing >= 75.0
    keep = (within or qualified) and site_ok and cross_ok
    errors = ((arc - 0.60) / 0.10, (crossing - 90.0) / 15.0, max(0.0, tilt - 10.0) / 20.0, deviation / 25.0)
    technique = sum(1.0 / (1.0 + err**2) for err in errors) / len(errors)
    return {
        "away_deg": away,
        "in_working_range": within,
        "qualified_outward": qualified,
        "site_ok": site_ok,
        "cross_ok": cross_ok,
        "predicted_keep": keep,
        "technique_quality": technique,
    }


def score_surgeon_episode(result: dict[str, Any]) -> dict[str, Any]:
    """Overlay surgeon grip judgment on v2 native physics measurements."""
    prior = result["needle_reward"]
    if prior["version"] != "stock-needle-settled-grip-v2":
        raise ValueError("Expected v2 native measurements")
    structural = [reason for reason in prior["withheld_reasons"] if not reason.startswith("heelward_")]
    phases = {
        "pre_entry": prior["last_clear_pre_entry"],
        "ending": prior["ending_grip"],
        "at_entry": prior["at_tip_entry"],
    }
    scores = {name: score_settled_grip(sample["measurements"]) for name, sample in phases.items() if sample}
    score = scores.get("pre_entry")
    rejected = [name for name, value in scores.items() if not value["predicted_keep"]]
    credits = {"retained_carry": 0.0, "settled_geometry": 0.0, "point_first_finish": 0.0}
    if (
        result["physical_handoff"]
        and not result["grip_interrupted_after_acquisition"]
        and not structural
        and score
        and not rejected
    ):
        credits.update(
            retained_carry=0.25,
            settled_geometry=0.35 * score["technique_quality"],
            point_first_finish=0.40 * float(result["tip_to_dot_without_regrasp"]),
        )
    return {
        "version": VERSION,
        "settled": score,
        "phase_scores": scores,
        "regrasp_phases": rejected,
        "structural_failures": structural,
        "credits": credits,
        "total": sum(credits.values()),
    }

"""The text policy boundary shared by saved examples and a live generator."""
import json
import math

INSTRUCTION = (
    "Control the one-arm peg-board instrument for the next 0.2 seconds. "
    "Obtain a centered, stable wall grasp. If a crooked grasp holds the block, "
    "support it before reopening and regrasp before carry. Seat the block on "
    "the requested peg before releasing and withdrawing. Return only "
    "[dx,dy,dz,dyaw,jaw], five normalized numbers from -1 to 1. "
    "Translation scale is 10 mm and yaw scale is 30 degrees. Jaw -1 closes and 1 opens."
)
FIELDS = ("goal", "calibration", "rgb", "robot", "history")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def request(observation):
    if set(observation) != set(FIELDS):
        raise ValueError("Live observation schema changed")
    return [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": compact({k: observation[k] for k in FIELDS})}]


def parse_action(reply):
    action = json.loads(reply)
    if (not isinstance(action, list) or len(action) != 5 or
            any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1 for x in action)):
        raise ValueError("Expected five finite normalized native controls")
    return action


def text_controller(generate):
    """Adapt a stateless chat completion callable to run_episode's coroutine."""
    observation = yield
    while True:
        action = parse_action(generate(request(observation)))
        observation = yield "model", action

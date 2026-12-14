"""One decision in stock NeedleRegrasp from a fixed image and measured instrument state."""
import base64
from io import BytesIO
import json
import urllib.request

import numpy as np
from PIL import Image

from . import sensors

TASK = "stock-needle-regrasp-rgb-pitch-v1"
PROMPT = """PSM1 starts holding a curved needle. Transfer it to PSM2, open PSM1, separate the tools, and bring the grasped end to the visible red goal marker. You have a fixed scope view. Objects behind the tools may be occluded. Tool positions are world mm, orientations and measured jaw opening are degrees. Project homogeneous world mm using world_mm_to_pixel and divide by its third output. Return only a JSON array ordered [dx1,dy1,dz1,dpitch1,jaw1,dx2,dy2,dz2,dpitch2,jaw2]. Each translation is a world-frame increment in units of 10 mm, each pitch increment in units of 15 degrees. Each increment is in [-1,1]. Each jaw must be -1 (close) or 1 (open). One command lasts 0.2 seconds."""


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def observe(env, step):
    buf = BytesIO()
    Image.fromarray(sensors.rgb()).save(buf, format="PNG")
    state = {"step": step, "tools": sensors.robot_measurements(env),
             "world_mm_to_pixel": sensors.calibration()}
    return buf.getvalue(), state


def request(model, png, state):
    # Project onto the allowed schema again when the input comes from a saved record.
    tools = {arm: {k: state["tools"][arm][k] for k in ("eef_mm", "tip_mm", "euler_deg", "jaw_deg")}
             for arm in sensors.ARMS}
    view = dict(task=TASK, step=state["step"], tools=tools, world_mm_to_pixel=state["world_mm_to_pixel"])
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return encode(dict(model=model, temperature=0, max_tokens=256, chat_template_kwargs={"enable_thinking": False},
                       messages=[dict(role="system", content=PROMPT), dict(role="user", content=[
                           dict(type="text", text=encode(view).decode()),
                           dict(type="image_url", image_url=dict(url=image_url))])]))


class InvalidModelAction(ValueError):
    """A reply from the requested model failed the action-only contract."""


def parse(response, model):
    if not isinstance(response, dict) or response.get("model") != model:
        raise ValueError("Response does not identify the requested model")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one response from the requested model")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Serving response has no assistant message")
    finish = choice.get("finish_reason")
    if finish not in ("stop", "length", "tool_calls", "function_call"):
        raise ValueError("Serving response has an unsupported finish reason")
    if finish != "stop" or any(message.get(k) for k in
                               ("tool_calls", "function_call", "reasoning", "reasoning_content", "refusal")):
        raise InvalidModelAction("Expected a complete action-only response within the token budget")
    if "content" not in message or not isinstance(message["content"], str):
        raise ValueError("Serving response has no text content")
    try:
        values = json.loads(message["content"])
    except (ValueError, RecursionError) as exc:
        raise InvalidModelAction("Action text is not valid JSON") from exc
    if (type(values) is not list or len(values) != 10 or
            any(type(v) not in (int, float) or not -1 <= v <= 1 for v in values) or
            any(values[j] not in (-1, 1) for j in (4, 9))):
        raise InvalidModelAction("Expected ten bounded controls with binary jaws")
    return np.array(values, dtype=float)


def step(env, model, transport, step_number, folder):
    folder.mkdir()
    png, state = observe(env, step_number)
    (folder / "input.png").write_bytes(png)
    (folder / "state.json").write_bytes(encode(state))
    body = request(model, png, state)
    (folder / "request.json").write_bytes(body)
    response = transport(body)
    (folder / "response.json").write_bytes(encode(response))
    action = parse(response, model)
    transition = env.step(action)
    (folder / "command.json").write_bytes(encode(action.tolist()))
    return transition


def http_transport(url):
    def send(body):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    return send

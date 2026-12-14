"""Run the fixed 16-item general-capability check on original and trained Gemma."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

import judge
from data import HERE, PROJECT, digest


def correct(item, text, calls, complete):
    if not complete:
        return False
    expected = item["expected"]
    if item["category"] == "tool use":
        return (not text.strip() and len(calls) == 1
                and calls[0].get("type") == "function" and calls[0].get("function") == expected)
    if calls:
        return False
    text = text.strip()
    match = item["match"]
    if match == "JSON value only":
        try:
            return json.loads(text) == expected
        except ValueError:
            return False
    if match == "numeric equality":
        try:
            value = Decimal(text)
            return value.is_finite() and value == Decimal(expected)
        except InvalidOperation:
            return False
    if match == "exact after trimming outer whitespace":
        return text == expected
    if match in ("case insensitive, optional final period", "one accepted name, case insensitive, optional final period"):
        names = expected if isinstance(expected, list) else [expected]
        return text.removesuffix(".").casefold() in {name.casefold() for name in names}
    raise ValueError(f"Unknown panel criterion {match!r}")


def answer(model, tokenizer, item, panel, stops):
    import torch

    tools = panel["tools"] if item["category"] == "tool use" else None
    messages = [{"role": "user", "content": item["prompt"]}]
    decoding = panel["decoding"]
    prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
        add_generation_prompt=True, enable_thinking=decoding["enable_thinking"])
    batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    stop_ids = stops | ({tokenizer.convert_tokens_to_ids("<|tool_response>")} if tools else set())
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=decoding["do_sample"], max_new_tokens=decoding["max_new_tokens"],
                                eos_token_id=sorted(stop_ids), return_dict_in_generate=False)
    tokens = output[0, batch.input_ids.shape[1]:].tolist()
    complete = bool(tokens) and tokens[-1] in stop_ids
    raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    content = tokenizer.decode(tokens[:-1] if complete else tokens,
                               skip_special_tokens=False, clean_up_tokenization_spaces=False)
    calls = []
    parse_error = None
    if tools:
        try:
            parsed = tokenizer.parse_response(raw, prefix=prompt, tools=tools)
            content = parsed.get("content", "")
            calls = parsed.get("tool_calls", [])
        except (TypeError, ValueError, KeyError) as exc:
            parse_error = str(exc)
    return dict(id=item["id"], category=item["category"], raw=raw, token_ids=tokens,
                complete=complete, content=content, calls=calls, parse_error=parse_error,
                passed=parse_error is None and correct(item, content, calls, complete))


def run(base, trained, output):
    import torch
    import transformers

    sys.path.insert(0, str(PROJECT))
    panel_path = HERE / "audit/general-capability-panel.json"
    panel = judge.read(panel_path)
    output = judge.output_directory(output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    rows = {}
    hardware = judge.gpu_inventory(torch)
    weights = judge.read(HERE / "base-weights.json")["weights"]
    for side, reference in (("base", base), ("candidate", trained)):
        checkpoint = judge.verified_checkpoint(reference)
        path = Path(checkpoint["path"])
        identity = checkpoint["files"]
        original = {name: value for name, value in identity.items() if name.endswith(".safetensors")} == weights
        if original != (side == "base"):
            raise ValueError(f"Unexpected original weights identity on {side}")
        checkpoints[side] = identity
        with (judge.loaded_model(path) as (model, processor, stops),
              (output / f"{side}.jsonl").open("x") as stream):
            rows[side] = {}
            for item in panel["items"]:
                row = answer(model, processor.tokenizer, item, panel, stops)
                rows[side][item["id"]] = row
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        del model, processor
    totals = {}
    differences = []
    for item in panel["items"]:
        key = item["id"]
        base, candidate = (rows[side][key]["passed"] for side in ("base", "candidate"))
        count = totals.setdefault(item["category"], Counter())
        count.update({"items": 1, "base_pass": int(base), "candidate_pass": int(candidate)})
        if base != candidate:
            differences.append({"item": key, "base_pass": base, "candidate_pass": candidate})
    summary = dict(panel_sha256=digest(panel_path), hardware=hardware, transformers=transformers.__version__,
                   torch=torch.__version__, checkpoints=checkpoints, decoding=panel["decoding"],
                   categories=totals, changed_items=differences,
                   receipts={side: digest(output / f"{side}.jsonl") for side in rows})
    with (output / "summary.json").open("x") as stream:
        print(json.dumps(summary, indent=2, allow_nan=False), file=stream)
    print(json.dumps({"output": str(output), "categories": totals, "changed_items": differences}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="base", help="Pinned original Gemma, optionally a local copy")
    parser.add_argument("--trained", required=True, help="Merged local candidate or pinned public checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the checkout")
    options = parser.parse_args()
    run(options.base, options.trained, options.output)

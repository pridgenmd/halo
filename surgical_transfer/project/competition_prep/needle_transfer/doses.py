"""Build the training inputs for each direct-demonstration dose, with no held-out resets."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse

from . import tip_task
from .stock_episode import actor

HERE = Path(__file__).resolve().parent


def source(label):
    folder = HERE / "candidates" / (label + "-poke")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt["task"] != tip_task.TASK or not receipt["selected_for_imitation"] or receipt["grades"]["both_grades"] is not True:
        raise ValueError(f"Unqualified teaching example {label}")
    archive = folder / "observations.zip"
    if sha256(archive.read_bytes()).hexdigest() != receipt["files"][archive.name]:
        raise ValueError(f"Teaching archive changed: {label}")
    examples = []
    with ZipFile(archive) as z:
        rows = list(map(json.loads, z.read("decisions.jsonl").splitlines()))
        for tick, row in enumerate(rows, 1):
            image = z.read(row["image"])
            if sha256(image).hexdigest() != row["rgb_png_sha256"] or row["state"]["step"] != tick:
                raise ValueError("Observation identity changed")
            content = actor.encode(row["action"]).decode()
            response = dict(model="source", choices=[dict(finish_reason="stop", message=dict(role="assistant", content=content))])
            actor.parse(response, "source")
            messages = json.loads(tip_task.request("source", image, row["state"]))["messages"]
            messages.append(dict(role="assistant", content=content))
            examples.append(actor.encode(dict(messages=messages)) + b"\n")
    if len(examples) != 50:
        raise ValueError("Expected 50 action labels")
    return receipt, b"".join(examples)


def prepare(out):
    low = json.loads((HERE/"low-dose-holdout.json").read_bytes())
    zero = json.loads((HERE.parent/"needle/holdout.json").read_bytes())
    panel = set(low["seeds"])
    if panel & set(zero["seeds"]) or len(panel) != len(set(zero["seeds"])) or len(panel) != 16:
        raise ValueError("Expected two disjoint 16-family test panels")
    reserved = panel | set(zero["seeds"])
    sources = dict((label, source(label)) for label in ("D1", "D2"))
    seeds = {r["seed"] for r, _ in sources.values()}
    if len(seeds) != 2 or seeds & reserved:
        raise ValueError("Teaching families collide")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"doses"
        stage.mkdir()
        plan = dict(task=tip_task.TASK, prompt_sha256=sha256(tip_task.PROMPT.encode()).hexdigest(),
                    original_zero_attempts=2*len(zero["seeds"]), dose_panel_attempts=low["planned_attempts"],
                    branches=low["branches"], doses=[])
        for dose, labels in enumerate(([], ["D1"], ["D1","D2"])):
            folder = stage / str(dose)
            folder.mkdir()
            data = b"".join(sources[k][1] for k in labels)
            (folder/"train.jsonl").write_bytes(data)
            plan["doses"].append(dict(dose=dose, teaching_clips=labels, decisions=50*dose,
                                      archive_sha256=[sources[k][0]["files"]["observations.zip"] for k in labels],
                                      train_sha256=sha256(data).hexdigest()))
        (stage/"manifest.json").write_text(json.dumps(plan,indent=2)+"\n")
        stage.rename(out)
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_output", type=Path)
    print(json.dumps(prepare(cli.parse_args().new_output), indent=2))

"""Produce real Gemma image tensors and mask every token before the executed motor action."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoProcessor


class ActionBatch:
    def __init__(self, processor):
        self.processor = processor
        processor.tokenizer.padding_side = "right"

    def __call__(self, rows):
        p = self.processor
        prefixes, images, targets = [], [], []
        for row in rows:
            system, user, assistant = row["messages"]
            uri = user["content"][1]["image_url"]["url"]
            image = Image.open(BytesIO(base64.b64decode(uri.removeprefix("data:image/png;base64,"), validate=True)))
            images.append([image.convert("RGB")])
            prefixes.append(p.tokenizer.apply_chat_template([system, user], tokenize=False, add_generation_prompt=True, enable_thinking=False))
            targets.append(p.tokenizer.encode(assistant["content"], add_special_tokens=False) + [p.tokenizer.convert_tokens_to_ids("<turn|>")])
        # Process the actual serving prefix once. Append the supervised completion after
        # all image placeholders have expanded, and give text positions mm type zero.
        batch = p(text=prefixes, images=images, return_tensors="pt", add_special_tokens=False, padding=True)
        mask = batch["attention_mask"]
        lengths = mask.sum(dim=1).tolist()
        width = max(n + len(t) for n, t in zip(lengths, targets, strict=True))
        if width > 4096 or any(len(t) > 256 for t in targets):
            raise ValueError("Decision exceeds the declared context or completion budget")
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        for key, pad in (("input_ids", p.tokenizer.pad_token_id), ("attention_mask", 0), ("mm_token_type_ids", 0)):
            old = batch[key]
            new = old.new_full(labels.shape, pad)
            for i, (n, target) in enumerate(zip(lengths, targets, strict=True)):
                end = n + len(target)
                if not mask[i,:n].all() or mask[i,n:].any():
                    raise ValueError("Expected right-padded inputs")
                new[i,:n] = old[i,:n]
                if key == "input_ids":
                    new[i,n:end] = torch.tensor(target)
                    labels[i,n:end] = new[i,n:end]
                elif key == "attention_mask":
                    new[i,n:end] = 1
            batch[key] = new
        if not torch.all((batch["input_ids"] == p.image_token_id).any(dim=1)) or batch["pixel_values"].shape[0] != len(rows):
            raise ValueError("Missing image expansion or pixels")
        batch["labels"] = labels
        return dict(batch)


def load_rows(root, dose):
    plan = json.loads((root/"manifest.json").read_bytes())["doses"][dose]
    data = (root/str(dose)/"train.jsonl").read_bytes()
    if plan["dose"] != dose or sha256(data).hexdigest() != plan["train_sha256"]:
        raise ValueError("Dose manifest differs from the actual data")
    rows = list(map(json.loads, data.splitlines()))
    if len(rows) != plan["decisions"] or len(rows) != dose*50:
        raise ValueError("Wrong number of direct decisions")
    return rows


def check(processor_dir, doses):
    p = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    collate = ActionBatch(p)
    zero, one, two = [load_rows(doses, dose) for dose in (0, 1, 2)]
    if zero or one != two[:50]:
        raise ValueError("Direct training doses are not nested")
    tokens, shapes = [], Counter()
    for i in range(0, len(two), 2):
        rows = two[i:i+2]
        batch = collate(rows)
        shapes[str(list(batch["pixel_values"].shape))] += 1
        for j, row in enumerate(rows):
            ids = batch["labels"][j]
            target = ids[ids != -100].tolist()
            decoded = p.tokenizer.decode(target[:-1], skip_special_tokens=False)
            if decoded != row["messages"][-1]["content"] or target[-1] != p.tokenizer.convert_tokens_to_ids("<turn|>"):
                raise ValueError("Supervised span differs from actual motor action")
            tokens.append(len(target))
    return dict(decisions=len(tokens), batch_count=sum(shapes.values()), pixel_shapes=dict(shapes),
                min_target_tokens=min(tokens), max_target_tokens=max(tokens),
                unique_decision_loss_tokens=sum(tokens), processor_files={
                    f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(processor_dir.iterdir()) if f.is_file()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("processor", type=Path)
    cli.add_argument("doses", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.processor, args.doses),indent=2))

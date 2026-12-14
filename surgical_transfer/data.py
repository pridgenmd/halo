"""Generate exact Halo input rows from portable decision records and content-addressed images."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"
PREFIX = "data:image/png;base64,"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()


def images(row):
    for msg in row.get("messages", []):
        if isinstance(msg["content"], list):
            for part in msg["content"]:
                if part["type"] == "image_url":
                    yield part["image_url"]


def materialize(dataset, project=PROJECT):
    spec = json.loads((HERE / "data-lock.json").read_bytes())
    with TemporaryDirectory(dir=project) as tmp:
        staged = []
        for item in spec:
            source = dataset / item["records"]
            if digest(source) != item["records_sha256"]:
                raise ValueError(f"Decision records changed: {source.name}")
            dest = project / item["path"]
            pending = Path(tmp) / item["name"]
            count = 0
            with source.open("rb") as records, pending.open("wb") as out:
                for line in records:
                    row = json.loads(line)
                    for image in images(row):
                        name = image["url"]
                        if len(name) != 64 or any(c not in "0123456789abcdef" for c in name):
                            raise ValueError("Invalid frame identifier")
                        png = (dataset / "frames" / (name + ".png")).read_bytes()
                        if hashlib.sha256(png).hexdigest() != name:
                            raise ValueError(f"Frame changed: {name}")
                        image["url"] = PREFIX + base64.b64encode(png).decode()
                    out.write(encode(row))
                    count += 1
            if count != item["rows"] or digest(pending) != item["sha256"]:
                raise ValueError(f"Prepared data differs from the reviewed selection: {item['name']}")
            if dest.exists():
                if digest(dest) != item["sha256"]:
                    raise ValueError(f"Refusing to replace different data: {dest}")
            else:
                staged.append((pending, dest))
        for pending, dest in staged:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending.rename(dest)
    return {r["name"]: r["rows"] for r in spec}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(materialize(parser.parse_args().dataset), indent=2))

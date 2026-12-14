"""Resolve pinned resources once and give the scoring subprocess local paths only."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from data import HERE, PROJECT, digest
import judge


def cache_root(pin):
    override = os.environ.get("HALO_TRANSFER_CACHE")
    parent = Path(override) if override else Path.home() / ".cache" / "halo-transfer"
    root = parent.expanduser().resolve() / pin
    if root.is_relative_to(HERE.parent):
        raise ValueError("HALO_TRANSFER_CACHE must be outside the source tree")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


@contextmanager
def exclusive(root, name):
    with (root / (name + ".lock")).open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def verify_mirror(source, spec):
    for item in spec["files"]:
        rel = Path(item["path"]).relative_to("surgical_needle_regrasp")
        if rel == Path("scene.py"):
            path = HERE / "surgical_needle_regrasp" / rel
        else:
            path = source / rel.relative_to("upstream")
        if digest(path) != item["sha256"]:
            raise ValueError("Wrong simulator source file")
    return source


def prepare_source(pin):
    """Resolve a private mount or stage the pinned upstream tree once before the offline judge."""
    spec = judge.read(PROJECT / "competition_prep/runtime/files.json")
    if digest(HERE / "freeze.json") != pin:
        raise ValueError("Unexpected freeze")
    supplied = os.environ.get("SURROL_SOURCE")
    standard = Path("/opt/surgical-sim/surrol_upstream")
    if supplied or standard.is_dir():
        return verify_mirror(Path(supplied or standard).resolve(strict=True), spec)
    root = cache_root(pin)
    target = root / ("surrol-" + spec["surrol_source_pin"])
    with exclusive(root, "surrol"):
        if target.exists():
            return verify_mirror(target, spec)
        if any(os.environ.get(k,"").upper() in ("1", "YES", "ON", "TRUE")
               for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
            raise RuntimeError("Offline run needs SURROL_SOURCE or a verified cached mirror")
        with tempfile.TemporaryDirectory(dir=root, prefix="stage-surrol-") as td:
            sibling = Path(td) / "surgical_needle_regrasp"
            sibling.mkdir()
            shutil.copyfile(HERE / "surgical_needle_regrasp/scene.py", sibling / "scene.py")
            judge.stage_surrol(sibling, spec, None)
            verify_mirror(sibling / "upstream", spec).rename(target)
    return target


def materialize(pin, frozen, bundle, base):
    root = cache_root(pin)
    target = root / "candidate"
    with exclusive(root, "merge"):
        if target.exists():
            judge.verified_checkpoint(str(target), frozen["trained"])
            return target
        judge.verified_checkpoint(str(base), frozen["base"])
        if shutil.disk_usage(root).free < 105 * 1024**3:
            raise OSError("Need 105 GiB free for the two-stage merge after caching the base")
        # Only the current invocation's private working directory is temporary.
        with tempfile.TemporaryDirectory(prefix="reconstruct-", dir=root) as td:
            scratch = Path(td) / "weights"
            subprocess.run([sys.executable, "-B", str(HERE / "rebuild.py"), "--halo", HERE.parent,
                            "--kit", HERE, "--sft", bundle / "sft", "--preference", bundle / "preference",
                            "--out", scratch], check=True)
            judge.verified_checkpoint(str(scratch / "candidate"), frozen["trained"])
            (scratch / "candidate").rename(target)
    return target

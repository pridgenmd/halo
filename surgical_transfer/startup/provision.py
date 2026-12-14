"""Reuse verified packages or build a separate simulator tree once per environment."""

import json
import platform
import re
import shutil
import sys
import sysconfig
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from resources_local import cache_root, exclusive

from .builder import HERE, LOCK, build, sha


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


IMAGE_SUPPLIED = {
    "contourpy": "1.3.3",
    "cycler": "0.12.1",
    "fonttools": "4.62.1",
    "kiwisolver": "1.5.0",
}


def pins():
    required = dict(
        row.split("==")
        for row in (HERE.parent / "simulator-pins.txt").read_text().splitlines()
        if row and not row.startswith("#")
    )
    available = {r["name"]: r["version"] for r in LOCK if r["kind"] in ("wheel", "sdist")}
    if len(available) != 20 or available | IMAGE_SUPPLIED != required:
        raise ValueError("Simulator pins and artifact lock differ")
    return required


def inventory(folder):
    data = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError("Unexpected entry in the simulator cache")
        if p.is_file():
            data[p.relative_to(folder).as_posix()] = sha(p)
    return data


def check_tree(folder, missing):
    installed = {normalized(d.metadata["Name"]): d.version for d in metadata.distributions(path=[str(folder)])}
    if installed != missing:
        raise ValueError("Unexpected simulator packages in scratch")


def signature(required):
    missing = {}
    existing = {}
    for key, expected in required.items():
        try:
            actual = metadata.version(key)
        except metadata.PackageNotFoundError:
            missing[key] = expected
            continue
        if actual != expected:
            raise RuntimeError(f"Refusing to replace existing {key} {actual}. Expected {expected}.")
        existing[key] = actual
    for pkg, ver in IMAGE_SUPPLIED.items():
        if pkg in missing:
            raise RuntimeError(f"Missing {pkg} {ver} from the pinned image")
    # The runtime pin for Gym and PyBullet includes their source hashes. Build tools live
    # only in the private build subprocess. The image supplies NumPy and its headers.
    info = {
        "python": sys.version,
        "abi": sysconfig.get_config_var("SOABI"),
        "libc": list(platform.libc_ver()),
        "arch": platform.machine(),
        "numpy": metadata.version("numpy"),
        "existing": existing,
        "missing": missing,
        "lock": sha(HERE / "artifacts.json"),
        "builder": sha(HERE / "builder.py"),
        "bootstrap": sha(Path(__file__)),
    }
    return info


def validate(folder, info):
    receipt = folder / "receipt.json"
    tree = folder / "simulation"
    if folder.is_symlink() or receipt.is_symlink() or tree.is_symlink() or not tree.is_dir():
        raise ValueError("Invalid simulator cache layout")
    recorded = json.loads(receipt.read_bytes())
    if recorded["environment"] != info or recorded["files"] != inventory(tree):
        raise ValueError("Cached simulator changed. Use a fresh HALO_TRANSFER_CACHE.")
    check_tree(tree, info["missing"])
    return tree


def provision(pin):
    started = monotonic()
    info = signature(pins())
    if not info["missing"]:
        sys.stderr.write("Existing simulator pins verified. Checking imports and D1 next." + "\n")
        return None
    if sys.platform != "linux" or info["arch"] != "x86_64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Startup requires the Halo Linux x86-64 CPython 3.12 environment")
    if info["numpy"] != "2.4.6":
        raise RuntimeError("Expected the Hopper image's NumPy 2.4.6 to compile PyBullet")
    key = sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    root = cache_root(pin)
    target = root / ("sim-" + key)
    with exclusive(root, "simulator"):
        if target.exists():
            tree = validate(target, info)
            sys.stderr.write(f"Simulator cache verified in {monotonic() - started:.1f}s" + "\n")
            return tree
        if shutil.disk_usage(root).free < 4 * 1024**3:
            raise OSError("Need 4 GiB free for the simulator build")
        with TemporaryDirectory(dir=root, prefix="sim-build-") as tmp:
            work = Path(tmp)
            final = work / "ready"
            final.mkdir(mode=0o700)
            tree = final / "simulation"
            try:
                wheels = build(work, tree, info["missing"])
            except Exception:
                for path in work.glob("*.log"):
                    sys.stderr.write(path.name + " " + path.read_bytes()[-1200:].decode(errors="replace") + "\n")
                raise
            check_tree(tree, info["missing"])
            files = inventory(tree)
            receipt = {
                "environment": info,
                "files": files,
                "wheels": wheels,
                "elapsed_seconds": round(monotonic() - started, 3),
            }
            (final / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            final.rename(target)
        sys.stderr.write(f"Simulator cold setup completed in {monotonic() - started:.1f}s" + "\n")
        return target / "simulation"

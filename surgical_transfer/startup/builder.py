"""Build Gym and NumPy-enabled PyBullet from verified sources, then install to scratch."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "artifacts.json").read_bytes())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def offline():
    return any(
        os.environ.get(k, "").upper() in ("1", "YES", "ON", "TRUE") for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def fetch(record, dest):
    url = record["url"]
    if not url.startswith("https://files.pythonhosted.org/packages/"):
        raise ValueError("Only pinned PyPI artifacts are supported")
    target = dest / url.rsplit("/", 1)[-1]
    mirror = os.getenv("HALO_SIM_ARCHIVES")
    if mirror:
        shutil.copyfile(Path(mirror) / target.name, target)
    elif offline():
        raise RuntimeError("Missing verified runtime in offline mode. Prepare it online or supply HALO_SIM_ARCHIVES.")
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response, target.open("wb") as f:
                    if response.geturl() != url:
                        raise ValueError("Unexpected artifact redirect")
                    shutil.copyfileobj(response, f)
                break
            except OSError:
                if attempt == 2:
                    raise
                sleep(2**attempt)
    if sha(target) != record["sha256"]:
        raise ValueError("Artifact hash mismatch: " + target.name)
    return target


def worker_limit():
    cpus = len(os.sched_getaffinity(0))
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    cap = Path("/sys/fs/cgroup/memory.max")
    if cap.exists() and cap.read_text().strip().isdigit():
        ram = min(ram, int(cap.read_text()))
    return max(1, min(12, cpus // 2, ram // (2 * 1024**3)))


def build(work, target, missing):
    """Use build tools only in child processes. No writes to the host interpreter."""
    started = monotonic()
    downloads, tools, wheels, temp = [work / name for name in ("downloads", "tools", "wheels", "tmp")]
    for path in (downloads, tools, wheels, temp):
        path.mkdir()
    needs_compiler = any(r["kind"] == "sdist" and r["name"] in missing for r in LOCK)
    if needs_compiler and (not shutil.which("g++") or not shutil.which("gcc")):
        raise RuntimeError("Need the image's GCC and G++ toolchain to build from source")
    selected = [r for r in LOCK if r["kind"] == "build" or r["name"] in missing]
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(lambda record: fetch(record, downloads), selected))
    binary = []
    for record, path in zip(selected, files, strict=True):
        if record["kind"] == "build":
            with ZipFile(path) as z:
                z.extractall(tools)
        if record["kind"] == "wheel":
            binary.append(path)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "PATH",
            "LD_LIBRARY_PATH",
            "LANG",
            "LC_ALL",
            "PYTHONPATH",
            "OPENBLAS_CORETYPE",
            "VIRTUAL_ENV",
        )
    }
    env.update(
        PYTHONPATH=os.pathsep.join([str(tools), env.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INDEX="1",
        PYTHONDONTWRITEBYTECODE="1",
        HOME=str(work),
        TMPDIR=str(temp),
        OPENBLAS_NUM_THREADS="1",
        CFLAGS="-g0",
        CXXFLAGS="-g0",
    )
    fetched = monotonic()
    sys.stderr.write(f"Verified {len(files)} public files in {fetched - started:.1f}s" + "\n")
    # PyBullet's setup.py requests twice the reported CPU count. Bound only its build subprocess.
    driver = (
        "import multiprocessing,runpy,sys,numpy,setuptools,wheel;"
        f"multiprocessing.cpu_count=lambda:{worker_limit()};"
        "sys.argv[0]='setup.py';runpy.run_path('setup.py',run_name='__main__')"
    )
    for record, path in zip(selected, files, strict=True):
        if record["kind"] != "sdist":
            continue
        before = monotonic()
        name = record["name"]
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(work, filter="data")
        tree = work / (name + "-" + record["version"])
        with (work / (name + ".log")).open("wb") as log:
            subprocess.run(
                [sys.executable, "-B", "-c", driver, "bdist_wheel", "--dist-dir", str(wheels)],
                cwd=tree,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        (result,) = wheels.glob(name + "-" + record["version"] + "-*.whl")
        binary.append(result)
        sys.stderr.write(f"Built {name} from verified source in {monotonic() - before:.1f}s" + "\n")
    manifest = work / "built.json"
    manifest.write_text(json.dumps({p.name: sha(p) for p in binary}, sort_keys=True))
    with (work / "install.log").open("wb") as log:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pip",
                "--disable-pip-version-check",
                "--isolated",
                "install",
                "--no-deps",
                "--no-index",
                "--no-compile",
                "--no-cache-dir",
                "--ignore-installed",
                "--no-build-isolation",
                "--target",
                target,
                *binary,
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    sys.stderr.write(f"Installed {len(binary)} supplemental distributions in scratch" + "\n")
    return json.loads(manifest.read_text())

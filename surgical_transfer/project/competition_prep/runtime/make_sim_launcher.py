"""Create a private launcher for actors whose trainer and simulator use different Python ABIs."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def create(python, destination):
    # Keep the venv executable path: resolving its symlink can discard the venv.
    python = python.absolute()
    probe = subprocess.run([str(python), '-I', '-c',
        "import sys,pybullet as p; assert sys.version_info[:2]==(3,11) and p.isNumpyEnabled()"], check=False)
    if probe.returncode:
        raise ValueError('Select a working Python 3.11 simulator venv with NumPy-enabled PyBullet')
    launcher = f'''#!/bin/sh
set -eu
unset PYTHONHOME PYTHONUSERBASE PYTHONPATH
export PYTHONNOUSERSITE=1
if [ -n "${{S960_HANDOFF_NATIVE:-}}" ]; then
    : "${{S960_HANDOFF_PROJECT:?missing project for native geometry bootstrap}}"
    export PYTHONPATH="$S960_HANDOFF_PROJECT/gpu_prep_s960/handoff/runtime/bootstrap"
fi
exec {shlex.quote(str(python))} "$@"
'''
    with TemporaryDirectory(dir=destination.parent) as parent:
        source = Path(parent) / 'sim-python'
        source.write_text(launcher)
        source.chmod(0o755)
        os.link(source, destination)
    print(destination)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('simulator_python', type=Path)
    p.add_argument('new_launcher', type=Path)
    args = p.parse_args()
    create(args.simulator_python, args.new_launcher.absolute())

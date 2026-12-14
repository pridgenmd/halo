#!/usr/bin/env bash
# Fail before model resolution if the simulator was not preprovisioned.
set -euo pipefail
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HF_TOKEN_PATH
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HALO_JUDGE_BOOTSTRAPPED=1 PYTHONDONTWRITEBYTECODE=1
kit="$(cd "$(dirname "$0")" && pwd -P)"
python3 -B - "$kit" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from data import digest
import judge
if digest(Path(sys.argv[1])/'freeze.json')!='d21183099c5fb7eee07c5fe8c6c976db73ba1c05bfb5f75d96432383b9cffe84':
    raise SystemExit('Missing or wrong frozen candidate')
judge.runtime_info(False)
PY
exec python3 -B "$kit/judge.py" "$@"

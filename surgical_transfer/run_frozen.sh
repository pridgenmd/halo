#!/usr/bin/env bash
# Reuse a compatible runtime or stage verified simulator dependencies outside the image.
umask 077
set -euo pipefail
unset HF_TOKEN HF_TOKEN_PATH HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 HALO_FLEX_SLIDING=0
export HALO_JUDGE_BOOTSTRAPPED=1 MPLBACKEND=Agg
kit="$(cd "$(dirname "$0")" && pwd -P)"
export PYTHONPATH="$kit/..:${PYTHONPATH:-}"
exec python3 -B "$kit/run_frozen.py" "$@"
